"""Tests for radial envelope files, the 'matched' dose filter and ttsim3d-refilter."""

import mrcfile
import numpy as np
import pytest
import torch
from click.testing import CliRunner
from pydantic import ValidationError
from src.programs.run_refilter import refilter_cli
from src.programs.run_ttsim3d import run_simulation_cli
from torch_fourier_filter.dose_weight import cumulative_dose_filter_3d

from ttsim3d.envelope import (
    RadialEnvelope,
    apply_envelope,
    envelope_grid_3d,
    load_envelope,
    refilter_mrc,
    warn_if_below_nyquist,
)
from ttsim3d.models import Simulator, SimulatorConfig
from ttsim3d.simulate3d import (
    _validate_dose_filter_inputs,
    calculate_simulation_dose_filter_3d,
    simulate3d,
)

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

# A synthetic curve up to 0.5 1/A (Nyquist at 1 A voxels), unevenly sampled
FREQUENCY = np.array([0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5])
VALUES = np.exp(-10.0 * FREQUENCY**2) * (1 + 0.1 * np.sin(20 * FREQUENCY))
SHAPE = (20, 22, 24)


def _write_envelope(path, frequency=FREQUENCY, values=VALUES):
    lines = [
        "# A test envelope",
        "# frames: none, it is synthetic",
        "frequency,envelope",
        *(f"{f:.17g},{v:.17g}" for f, v in zip(frequency, values)),
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def envelope_csv(tmp_path):
    return _write_envelope(tmp_path / "envelope.csv")


@pytest.fixture
def envelope():
    return RadialEnvelope(FREQUENCY, VALUES)


def _reference_grid(shape, pixel, rfft=True):
    """The envelope at every voxel, from numpy's fftfreq and interp."""
    kz = np.fft.fftfreq(shape[0], d=pixel)
    ky = np.fft.fftfreq(shape[1], d=pixel)
    kx = (np.fft.rfftfreq if rfft else np.fft.fftfreq)(shape[2], d=pixel)
    k = np.sqrt(kz[:, None, None] ** 2 + ky[None, :, None] ** 2 + kx**2)
    return torch.from_numpy(np.interp(k, FREQUENCY, VALUES)).float()


def _filter_by_reference(volume, pixel):
    shape = tuple(volume.shape)
    return torch.fft.irfftn(
        torch.fft.rfftn(volume) * _reference_grid(shape, pixel), s=shape
    )


######################
### Reading a file ###
######################


def test_load_envelope_reads_file(tmp_path):
    path = tmp_path / "env.csv"
    path.write_text(
        "# RIPPLE template envelope\n"
        "# exposure 0-40 e/A^2\n"
        "\n"
        " frequency , envelope \n"
        "0,1\n"
        "0.1, 0.5\n"
        "   # an indented comment\n"
        "0.25,0.25\r\n"
    )
    loaded = load_envelope(path)
    assert loaded.source == str(path)
    assert loaded.frequency.dtype == torch.float64
    torch.testing.assert_close(
        loaded.frequency, torch.tensor([0.0, 0.1, 0.25], dtype=torch.float64)
    )
    torch.testing.assert_close(
        loaded.envelope, torch.tensor([1.0, 0.5, 0.25], dtype=torch.float64)
    )
    assert loaded.max_frequency == pytest.approx(0.25)


def test_load_envelope_round_trip(envelope_csv):
    loaded = load_envelope(envelope_csv)
    np.testing.assert_array_equal(loaded.frequency.numpy(), FREQUENCY)
    np.testing.assert_array_equal(loaded.envelope.numpy(), VALUES)


def test_load_envelope_value_at_zero_need_not_be_one(tmp_path):
    path = _write_envelope(tmp_path / "env.csv", values=2.5 * VALUES)
    assert float(load_envelope(path).envelope[0]) == pytest.approx(2.5)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "no 'frequency,envelope' header"),
        ("# only comments\n\n", "no 'frequency,envelope' header"),
        ("0,1\n0.1,0.5\n", "line 1: expected the header 'frequency,envelope'"),
        ("# c\nfreq,env\n0,1\n0.1,0.5\n", "line 2: expected the header"),
        ("frequency,envelope,extra\n0,1,2\n", "line 1: expected the header"),
        ("frequency,envelope\n0,1\n0.1\n", "line 3: expected two comma-separated"),
        ("frequency,envelope\n0,1\n0.1,0.5,9\n", "line 3: expected two comma"),
        ("frequency,envelope\n0,1\n0.1,abc\n", "line 3: could not read two numbers"),
        ("frequency,envelope\n", "needs at least two samples; got 0"),
        ("frequency,envelope\n0,1\n", "needs at least two samples; got 1"),
        ("frequency,envelope\n0.01,1\n0.1,0.5\n", "line 2: the first frequency"),
        (
            "frequency,envelope\n0,1\n0.1,0.5\n0.1,0.4\n",
            "line 4: frequencies must be strictly increasing",
        ),
        (
            "frequency,envelope\n0,1\n0.2,0.5\n# c\n0.1,0.4\n",
            "line 5: frequencies must be strictly increasing",
        ),
        ("frequency,envelope\n0,1\n0.1,-0.5\n", "line 3: envelope values must be"),
        ("frequency,envelope\n0,1\n0.1,nan\n", "line 3: envelope is nan"),
        ("frequency,envelope\n0,1\ninf,0.5\n", "line 3: frequency is inf"),
    ],
)
def test_load_envelope_rejects_bad_files(tmp_path, text, match):
    path = tmp_path / "bad.csv"
    path.write_text(text)
    with pytest.raises(ValueError, match=match) as err:
        load_envelope(path)
    assert str(path) in str(err.value)


def test_load_envelope_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_envelope(tmp_path / "missing.csv")


@pytest.mark.parametrize(
    ("frequency", "values", "match"),
    [
        ([0.0, 0.1], [1.0, -1.0], "sample 1: envelope values must be non-negative"),
        ([0.0, 0.1], [1.0], "2 frequencies but 1 envelope values"),
        ([[0.0, 0.1]], [[1.0, 0.5]], "must be 1D"),
        ([0.0, -0.1], [1.0, 0.5], "sample 1: frequencies must be strictly"),
    ],
)
def test_radial_envelope_checks_samples(frequency, values, match):
    with pytest.raises(ValueError, match=match):
        RadialEnvelope(frequency, values)


#####################
### Interpolation ###
#####################


def test_interpolation_matches_np_interp(envelope):
    k = torch.rand(1000, dtype=torch.float64) * 0.8  # past the last frequency too
    k_before = k.clone()
    expected = np.interp(k.numpy(), FREQUENCY, VALUES)

    values = envelope(k)
    assert values.dtype == torch.float64
    np.testing.assert_allclose(values.numpy(), expected, rtol=0, atol=1e-12)
    torch.testing.assert_close(k, k_before, rtol=0, atol=0)  # input untouched

    values32 = envelope(k.float())
    assert values32.dtype == torch.float32
    np.testing.assert_allclose(values32.numpy(), expected, rtol=0, atol=1e-6)


def test_interpolation_is_linear_and_holds_last_value(envelope):
    at_samples = envelope(torch.from_numpy(FREQUENCY))
    np.testing.assert_allclose(at_samples.numpy(), VALUES, rtol=0, atol=1e-12)

    midpoints = torch.from_numpy((FREQUENCY[1:] + FREQUENCY[:-1]) / 2)
    np.testing.assert_allclose(
        envelope(midpoints).numpy(), (VALUES[1:] + VALUES[:-1]) / 2, atol=1e-12
    )

    beyond = envelope(torch.tensor([0.5, 0.50001, 0.7, 10.0], dtype=torch.float64))
    np.testing.assert_allclose(beyond.numpy(), VALUES[-1], rtol=0, atol=1e-12)

    # Integer frequencies are evaluated in the default dtype
    as_int = envelope(torch.tensor([0, 2]))
    assert as_int.dtype == torch.get_default_dtype()
    np.testing.assert_allclose(as_int.numpy(), [VALUES[0], VALUES[-1]], atol=1e-6)


####################
### Fourier grid ###
####################


@pytest.mark.parametrize("shape", [SHAPE, (15, 17, 19)])
@pytest.mark.parametrize("fftshift", [False, True])
@pytest.mark.parametrize("rfft", [True, False])
def test_envelope_grid_matches_reference(envelope, shape, rfft, fftshift):
    pixel = 1.2
    grid = envelope_grid_3d(envelope, shape, pixel, rfft=rfft, fftshift=fftshift)

    expected = _reference_grid(shape, pixel, rfft=rfft)
    if fftshift:
        expected = torch.fft.fftshift(expected, dim=(0, 1) if rfft else (0, 1, 2))
    last = shape[2] // 2 + 1 if rfft else shape[2]
    assert grid.shape == (shape[0], shape[1], last)
    assert grid.dtype == torch.float32
    assert grid.device.type == "cpu"
    torch.testing.assert_close(grid, expected, rtol=0, atol=1e-6)
    if not fftshift:
        assert grid[0, 0, 0] == pytest.approx(VALUES[0])


def test_envelope_grid_holds_last_value_past_the_file(envelope):
    pixel = 0.5  # Nyquist 1 1/A, twice the file's last frequency
    grid = envelope_grid_3d(envelope, SHAPE, pixel, check_nyquist=False)
    k = _radius(SHAPE, pixel)
    assert (k > 0.5).any()
    torch.testing.assert_close(
        grid[k >= 0.5], torch.full_like(grid[k >= 0.5], VALUES[-1]), rtol=0, atol=1e-6
    )


def _radius(shape, pixel):
    kz = torch.fft.fftfreq(shape[0], d=pixel)
    ky = torch.fft.fftfreq(shape[1], d=pixel)
    kx = torch.fft.rfftfreq(shape[2], d=pixel)
    return (kz[:, None, None] ** 2 + ky[None, :, None] ** 2 + kx**2).sqrt()


def test_nyquist_warning(envelope_csv):
    envelope = load_envelope(envelope_csv)
    pixel = 0.8  # Nyquist 0.625 1/A, past the file's 0.5 1/A
    with pytest.warns(UserWarning, match="below the Nyquist frequency 0.625") as rec:
        warn_if_below_nyquist(envelope, pixel)
    assert str(envelope_csv) in str(rec[0].message)
    with pytest.warns(UserWarning, match="below the Nyquist frequency"):
        envelope_grid_3d(envelope, SHAPE, pixel)
    with pytest.warns(UserWarning, match="below the Nyquist frequency"):
        apply_envelope(torch.randn(SHAPE), envelope, pixel)


def test_no_nyquist_warning_when_covered(tmp_path, envelope):
    # (pytest turns any warning into an error)
    warn_if_below_nyquist(envelope, 1.0)  # Nyquist exactly the last frequency
    warn_if_below_nyquist(envelope, 2.0)
    envelope_grid_3d(envelope, SHAPE, 0.25, check_nyquist=False)

    # A last frequency written with a few digits still covers Nyquist
    pixel = 1.06
    rounded = round(0.5 / pixel, 6)
    assert rounded < 0.5 / pixel
    path = _write_envelope(
        tmp_path / "rounded.csv", frequency=FREQUENCY * rounded / 0.5
    )
    warn_if_below_nyquist(load_envelope(path), pixel)


#################################
### The 'matched' dose filter ###
#################################


def _matched(envelope, shape=SHAPE, pixel=1.0, **kwargs):
    return calculate_simulation_dose_filter_3d(
        shape=shape,
        pixel_spacing=pixel,
        dose_start=kwargs.pop("dose_start", 0.0),
        dose_end=kwargs.pop("dose_end", 30.0),
        critical_bfactor=-1,
        modify_signal="matched",
        envelope=envelope,
        **kwargs,
    )


@pytest.mark.parametrize(("rfft", "fftshift"), [(True, False), (False, True)])
def test_matched_dose_filter_is_the_envelope(envelope_csv, rfft, fftshift):
    expected = envelope_grid_3d(
        load_envelope(envelope_csv), SHAPE, 1.0, rfft=rfft, fftshift=fftshift
    )
    for source in (envelope_csv, str(envelope_csv), load_envelope(envelope_csv)):
        torch.testing.assert_close(
            _matched(source, rfft=rfft, fftshift=fftshift), expected, rtol=0, atol=0
        )
    # The dose range is not used
    unused_doses = _matched(
        envelope_csv, rfft=rfft, fftshift=fftshift, dose_start=5.0, dose_end=5.0
    )
    torch.testing.assert_close(unused_doses, expected, rtol=0, atol=0)


def test_matched_dose_filter_needs_an_envelope():
    with pytest.raises(ValueError, match="Write one with RIPPLE"):
        _matched(None)


def test_matched_dose_filter_does_not_warn_on_an_upsampled_grid(envelope):
    # The simulation evaluates it on a finer grid than the output, whose
    # Nyquist is past the envelope's last frequency
    _matched(envelope, shape=(40, 40, 40), pixel=0.25)


@pytest.mark.parametrize("modify_signal", ["None", "sqrt", "rel_diff"])
@pytest.mark.parametrize("critical_bfactor", [-1, 30.0])
def test_grant_grigorieff_modes_unchanged(modify_signal, critical_bfactor):
    dose_filter = calculate_simulation_dose_filter_3d(
        shape=SHAPE,
        pixel_spacing=0.5,
        dose_start=0.0,
        dose_end=30.0,
        critical_bfactor=critical_bfactor,
        modify_signal=modify_signal,
    )
    gg = cumulative_dose_filter_3d(
        volume_shape=SHAPE,
        pixel_size=0.5,
        start_exposure=0.0,
        end_exposure=30.0,
        crit_exposure_bfactor=critical_bfactor,
        rfft=True,
        fftshift=False,
    )
    expected = {
        "None": gg,
        "sqrt": torch.sqrt(gg),
        "rel_diff": 1 - (1 - gg) / (1 + gg),
    }[modify_signal]
    torch.testing.assert_close(dose_filter, expected, rtol=0, atol=0)


def test_validate_dose_filter_inputs_matched(envelope):
    _validate_dose_filter_inputs("matched", -1, envelope)
    _validate_dose_filter_inputs("matched", -1, "envelope.csv")
    # without dose weighting, nothing is applied and nothing is needed
    _validate_dose_filter_inputs("matched", -1, None, apply_dose_weighting=False)
    with pytest.raises(ValueError, match="needs a radial envelope file"):
        _validate_dose_filter_inputs("matched", -1)
    with pytest.raises(ValueError, match="only used by the 'matched'"):
        _validate_dose_filter_inputs("None", -1, envelope)
    with pytest.raises(ValueError, match="only used by the 'matched'"):
        _validate_dose_filter_inputs("sqrt", -1, "envelope.csv")


##################
### Simulation ###
##################


def _toy_atoms():
    torch.manual_seed(0)
    positions = (torch.rand(12, 3) - 0.5) * 8.0
    ids = ["C", "N", "O", "S"] * 3
    b_factors = torch.full((12,), 5.0)
    return positions, ids, b_factors


def _toy_kwargs(**overrides):
    positions, ids, b_factors = _toy_atoms()
    kwargs = {
        "atom_positions_zyx": positions,
        "atom_ids": ids,
        "atom_b_factors": b_factors,
        "beam_energy_kev": 300.0,
        "sim_pixel_spacing": 1.0,
        "sim_volume_shape": (20, 20, 20),
        "requested_upsampling": 1,
        "apply_dqe": False,
        "device": "cpu",
    }
    kwargs.update(overrides)
    return kwargs


@pytest.mark.parametrize("upsampling", [1, 2])
def test_simulate3d_matched_equals_refilter(envelope_csv, upsampling):
    """'matched' in the simulation equals the envelope applied afterwards.

    The envelope is radial in 1/A, so applying it on the upsampled grid before the
    Fourier crop is the same as applying it to the output. With upsampling the
    upsampled grid's Nyquist is past the file's last frequency, which must not warn:
    the check is against the output voxel size.
    """
    kwargs = _toy_kwargs(requested_upsampling=upsampling)
    plain = simulate3d(apply_dose_weighting=False, **kwargs)
    matched = simulate3d(
        apply_dose_weighting=True,
        dose_filter_modify_signal="matched",
        dose_filter_envelope=envelope_csv,
        **kwargs,
    )
    assert plain.abs().max() > 1e-3  # the toy atoms were simulated
    expected = apply_envelope(plain, load_envelope(envelope_csv), 1.0)
    torch.testing.assert_close(matched, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        matched, _filter_by_reference(plain, 1.0), rtol=1e-4, atol=1e-5
    )
    assert not torch.allclose(matched, plain, atol=1e-4)


def test_simulate3d_matched_needs_an_envelope():
    with pytest.raises(ValueError, match="needs a radial envelope file"):
        simulate3d(dose_filter_modify_signal="matched", **_toy_kwargs())


def test_simulate3d_warns_below_output_nyquist(envelope):
    with pytest.warns(UserWarning, match="below the Nyquist frequency 0.625"):
        simulate3d(
            dose_filter_modify_signal="matched",
            dose_filter_envelope=envelope,
            **_toy_kwargs(sim_pixel_spacing=0.8),
        )


def _write_toy_pdb(path):
    lines = []
    positions, ids, _ = _toy_atoms()
    for i, ((z, y, x), element) in enumerate(zip(positions.tolist(), ids), start=1):
        lines.append(
            f"ATOM  {i:5d}  {element:<3} ALA A{i:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {element:>2}"
        )
    path.write_text("\n".join([*lines, "END", ""]))
    return path


def _simulate_toy(pdb, **config):
    return Simulator(
        simulator_config=SimulatorConfig(
            apply_dqe=False, upsampling=1, store_volume=False, **config
        ),
        pdb_filepath=pdb,
        pixel_spacing=1.0,
        volume_shape=(20, 20, 20),
    ).run()


def test_simulator_matched(tmp_path, envelope_csv):
    pdb = _write_toy_pdb(tmp_path / "toy.pdb")
    plain = _simulate_toy(pdb, apply_dose_weighting=False)
    matched = _simulate_toy(
        pdb, dose_filter_modify_signal="matched", envelope_filepath=str(envelope_csv)
    )
    assert plain.abs().max() > 1e-3
    torch.testing.assert_close(
        matched, _filter_by_reference(plain, 1.0), rtol=1e-4, atol=1e-5
    )


def test_ttsim3d_cli_matched(tmp_path, envelope_csv):
    pdb = _write_toy_pdb(tmp_path / "toy.pdb")
    out = tmp_path / "matched.mrc"
    result = CliRunner().invoke(
        run_simulation_cli,
        [
            "--pdb-filepath", str(pdb),
            "--mrc-filepath", str(out),
            "--pixel-spacing", "1.0",
            "--volume-shape", "20", "20", "20",
            "--upsampling", "1",
            "--dose-filter-modify-signal", "matched",
            "--envelope-filepath", str(envelope_csv),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output

    plain = _simulate_toy(pdb, apply_dose_weighting=False)
    torch.testing.assert_close(
        _read_mrc(out)[0], _filter_by_reference(plain, 1.0), rtol=1e-4, atol=1e-5
    )


def test_ttsim3d_cli_matched_needs_an_envelope(tmp_path):
    args = [
        "--pdb-filepath", str(tmp_path / "toy.pdb"),
        "--mrc-filepath", str(tmp_path / "out.mrc"),
        "--dose-filter-modify-signal", "matched",
    ]  # fmt: skip
    result = CliRunner().invoke(run_simulation_cli, args)
    assert isinstance(result.exception, ValidationError)
    assert "RIPPLE" in str(result.exception)

    missing = ["--envelope-filepath", str(tmp_path / "missing.csv")]
    result = CliRunner().invoke(run_simulation_cli, args + missing)
    assert result.exit_code == 2, result.output


@needs_cuda
def test_simulate3d_matched_cuda(envelope_csv):
    kwargs = _toy_kwargs()
    del kwargs["device"]
    outputs = {
        device: simulate3d(
            dose_filter_modify_signal="matched",
            dose_filter_envelope=envelope_csv,
            device=device,
            **kwargs,
        )
        for device in ("cpu", "cuda:0")
    }
    assert outputs["cuda:0"].device.type == "cuda"
    torch.testing.assert_close(
        outputs["cuda:0"].cpu(), outputs["cpu"], rtol=1e-4, atol=1e-5
    )


###################
### Refiltering ###
###################


def test_apply_envelope_matches_reference(envelope):
    torch.manual_seed(1)
    volume = torch.randn(SHAPE)
    filtered = apply_envelope(volume, envelope, 1.2)
    assert filtered.shape == volume.shape
    torch.testing.assert_close(
        filtered, _filter_by_reference(volume, 1.2), rtol=1e-5, atol=1e-5
    )


def test_apply_envelope_needs_a_volume(envelope):
    with pytest.raises(ValueError, match="Expected a 3D volume"):
        apply_envelope(torch.randn(8, 8), envelope, 1.0)


def _write_toy_mrc(path, voxel_size=1.5, shape=(16, 18, 20)):
    rng = np.random.default_rng(2)
    data = rng.standard_normal(shape).astype(np.float32)
    with mrcfile.new(path, overwrite=True) as mrc:
        mrc.set_data(data)
        if voxel_size is not None:
            mrc.voxel_size = voxel_size
    return torch.from_numpy(data)


def _read_mrc(path):
    with mrcfile.open(path) as mrc:
        return torch.from_numpy(mrc.data.copy()), float(mrc.voxel_size.x)


def test_refilter_cli(tmp_path, envelope_csv):
    volume = _write_toy_mrc(tmp_path / "in.mrc", voxel_size=1.5)
    out = tmp_path / "out.mrc"
    result = CliRunner().invoke(
        refilter_cli,
        [
            "--input-mrc", str(tmp_path / "in.mrc"),
            "--output-mrc", str(out),
            "--envelope-filepath", str(envelope_csv),
        ],
    )  # fmt: skip
    assert result.exit_code == 0, result.output

    filtered, voxel_size = _read_mrc(out)
    assert voxel_size == pytest.approx(1.5)
    torch.testing.assert_close(
        filtered, _filter_by_reference(volume, 1.5), rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("problem", ["bad header", "missing file", "no envelope"])
def test_refilter_cli_rejects_bad_envelopes(tmp_path, problem):
    _write_toy_mrc(tmp_path / "in.mrc")
    out = tmp_path / "out.mrc"
    args = ["--input-mrc", str(tmp_path / "in.mrc"), "--output-mrc", str(out)]
    if problem == "bad header":
        bad = tmp_path / "bad.csv"
        bad.write_text("k,value\n0,1\n0.5,0.5\n")
        args += ["--envelope-filepath", str(bad)]
    elif problem == "missing file":
        args += ["--envelope-filepath", str(tmp_path / "missing.csv")]

    result = CliRunner().invoke(refilter_cli, args)
    assert result.exit_code == 2, result.output
    assert "--envelope-filepath" in result.output
    if problem == "bad header":
        assert "expected the header" in result.output
    assert not out.exists()


def test_refilter_mrc_voxel_size(tmp_path, envelope_csv):
    volume = _write_toy_mrc(tmp_path / "in.mrc", voxel_size=None)
    with pytest.raises(ValueError, match="no voxel size"):
        refilter_mrc(tmp_path / "in.mrc", tmp_path / "out.mrc", envelope_csv)

    filtered = refilter_mrc(
        tmp_path / "in.mrc", tmp_path / "out.mrc", envelope_csv, pixel_spacing=2.0
    )
    torch.testing.assert_close(
        filtered, _filter_by_reference(volume, 2.0), rtol=1e-5, atol=1e-5
    )
    assert _read_mrc(tmp_path / "out.mrc")[1] == pytest.approx(2.0)


@needs_cuda
@pytest.mark.parametrize("device", ["cuda:0", "cuda", "0"])
def test_refilter_cli_cuda_matches_cpu(tmp_path, envelope_csv, device):
    _write_toy_mrc(tmp_path / "in.mrc", voxel_size=1.5)
    outputs = {}
    for dev in ("cpu", device):
        out = tmp_path / f"out_{dev.replace(':', '')}.mrc"
        result = CliRunner().invoke(
            refilter_cli,
            [
                "--input-mrc", str(tmp_path / "in.mrc"),
                "--output-mrc", str(out),
                "--envelope-filepath", str(envelope_csv),
                "--device", dev,
            ],
        )  # fmt: skip
        assert result.exit_code == 0, result.output
        outputs[dev] = _read_mrc(out)[0]
    torch.testing.assert_close(outputs[device], outputs["cpu"], rtol=1e-4, atol=1e-5)


@needs_cuda
def test_envelope_grid_and_apply_on_cuda(envelope):
    grid = envelope_grid_3d(envelope, SHAPE, 1.0, device="cuda")
    assert grid.device.type == "cuda"
    torch.testing.assert_close(
        grid.cpu(), envelope_grid_3d(envelope, SHAPE, 1.0), rtol=1e-6, atol=1e-6
    )

    volume = torch.randn(SHAPE)
    on_gpu = apply_envelope(volume.cuda(), envelope, 1.0)
    assert on_gpu.device.type == "cuda"
    torch.testing.assert_close(
        on_gpu.cpu(), apply_envelope(volume, envelope, 1.0), rtol=1e-4, atol=1e-5
    )


#####################
### Config checks ###
#####################


def test_config_matched_valid(tmp_path, envelope_csv):
    config = SimulatorConfig(
        dose_filter_modify_signal="matched", envelope_filepath=str(envelope_csv)
    )
    assert config.envelope_filepath == str(envelope_csv)

    config.to_yaml(tmp_path / "config.yaml")
    assert SimulatorConfig.from_yaml(tmp_path / "config.yaml") == config


def test_config_matched_without_dose_weighting_needs_no_envelope():
    SimulatorConfig(dose_filter_modify_signal="matched", apply_dose_weighting=False)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        # 'matched' needs an envelope file ...
        ({}, "needs a radial envelope file.*RIPPLE.*Set envelope_filepath"),
        # ... and only 'matched' takes one
        (
            {"dose_filter_modify_signal": "None", "envelope_filepath": "ENV"},
            "only used with dose_filter_modify_signal='matched'",
        ),
        (
            {"dose_filter_modify_signal": "rel_diff", "envelope_filepath": "ENV"},
            "only used with dose_filter_modify_signal='matched'",
        ),
        # the file must exist and parse
        ({"envelope_filepath": "MISSING"}, "Invalid envelope file"),
        ({"envelope_filepath": "BAD"}, "Invalid envelope file: .*expected the header"),
        # an envelope file that would not be applied
        (
            {"envelope_filepath": "ENV", "apply_dose_weighting": False},
            "needs apply_dose_weighting=True",
        ),
        # the G&G critical exposure is not used by 'matched'
        ({"envelope_filepath": "ENV", "crit_exposure_bfactor": 30.0}, "at -1"),
    ],
)
def test_config_matched_invalid(tmp_path, envelope_csv, kwargs, match):
    bad = tmp_path / "bad.csv"
    bad.write_text("frequency;envelope\n0;1\n")
    files = {
        "ENV": str(envelope_csv),
        "MISSING": str(tmp_path / "missing.csv"),
        "BAD": str(bad),
    }
    kwargs = {
        "dose_filter_modify_signal": "matched",
        **{k: files.get(v, v) if isinstance(v, str) else v for k, v in kwargs.items()},
    }
    with pytest.raises(ValidationError, match=match):
        SimulatorConfig(**kwargs)
