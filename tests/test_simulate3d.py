"""Test for functions defined in src/ttsim3d/simulate3d.py"""

import pytest
import torch

from ttsim3d.simulate3d import (
    _validate_dose_filter_inputs,
    _validate_dqe_filter_inputs,
    simulate3d,
)


##################################
### Tests for helper functions ###
##################################
def test_calculate_lead_term():
    pass


def test_validate_dose_filter_inputs():
    """Basic tests for validate_dose_filter_inputs method."""
    # Ensure no errors are raised when inputs are valid
    permitted_modify_signals = ["None", "sqrt", "rel_diff"]
    for mf in permitted_modify_signals:
        _validate_dose_filter_inputs(
            dose_filter_modify_signal=mf,
            dose_filter_critical_bfactor=-1,  # Grant-Grigorieff 2015
        )
        _validate_dose_filter_inputs(
            dose_filter_modify_signal=mf,
            dose_filter_critical_bfactor=30.0,
        )

    # Ensure errors are raised when inputs are invalid
    with pytest.raises(ValueError):
        _validate_dose_filter_inputs(
            dose_filter_modify_signal="invalid",  # bad parameter
            dose_filter_critical_bfactor=-1,
        )

    with pytest.raises(ValueError):
        _validate_dose_filter_inputs(
            dose_filter_modify_signal="None",
            dose_filter_critical_bfactor=-2.5,  # bad parameter
        )


def test_validate_dqe_filter_inputs():
    """Basic tests for validate_dqe_filter_inputs method."""
    _validate_dqe_filter_inputs(
        apply_dqe=False,
        mtf_frequencies=None,
        mtf_amplitudes=None,
    )
    _validate_dqe_filter_inputs(
        apply_dqe=True,
        mtf_frequencies=torch.tensor([0.0, 0.25, 0.5]),
        mtf_amplitudes=torch.tensor([1.0, 0.5, 0.0]),
    )

    # Errors raised when mtf tensors are none
    with pytest.raises(ValueError):
        _validate_dqe_filter_inputs(
            apply_dqe=True,
            mtf_frequencies=None,
            mtf_amplitudes=torch.tensor([1.0, 0.5, 0.0]),
        )
    with pytest.raises(ValueError):
        _validate_dqe_filter_inputs(
            apply_dqe=True,
            mtf_frequencies=torch.tensor([0.0, 0.25, 0.5]),
            mtf_amplitudes=None,
        )

    # Errors raised when mtf tensors are not the same size
    with pytest.raises(ValueError):
        _validate_dqe_filter_inputs(
            apply_dqe=True,
            mtf_frequencies=torch.tensor([0.0, 0.25, 0.5]),
            mtf_amplitudes=torch.tensor([1.0, 0.5]),
        )


def test_setup_sim3d_upsampling():
    pass


def test_setup_upsampling_coords():
    pass


###############################################
### Tests for the core simulation functions ###
###############################################
def test_simulate_atomwise_scattering_potentials():
    pass


def test_place_voxel_neighborhoods_in_volume():
    pass


def test_calculate_simulation_dose_filter_3d():
    pass


def test_apply_simulation_filters():
    pass


def _simulate_single_carbon(box_size: int, upsampling: int) -> torch.Tensor:
    """Simulate one carbon atom at the origin at 2 A/px on the CPU."""
    return simulate3d(
        atom_positions_zyx=torch.zeros(1, 3),
        atom_ids=["C"],
        atom_b_factors=torch.tensor([10.0]),
        beam_energy_kev=300,
        sim_pixel_spacing=2.0,
        sim_volume_shape=(box_size, box_size, box_size),
        requested_upsampling=upsampling,
        apply_dose_weighting=False,
        device="cpu",
    )


@pytest.mark.parametrize("box_size", [32, 33])
@pytest.mark.parametrize("upsampling", [2, 3, 4])
def test_simulate3d_upsampling_consistent(box_size, upsampling):
    """Fourier cropping back from any upsampling factor keeps the atom intact."""
    volume = _simulate_single_carbon(box_size, upsampling=upsampling)
    assert volume.shape == (box_size, box_size, box_size)

    # Integrated potential matches the non-upsampled simulation (up to
    # truncation of the voxel neighborhood around the atom)
    reference = _simulate_single_carbon(box_size, upsampling=1)
    torch.testing.assert_close(volume.sum(), reference.sum(), rtol=0.05, atol=0)

    # Same band-limited atom as upsampling 2. The non-upsampled volume is not
    # used here because for odd boxes the atom sits on a voxel boundary, where
    # voxel integration and Fourier cropping legitimately differ.
    reference = _simulate_single_carbon(box_size, upsampling=2)
    correlation = torch.corrcoef(torch.stack([volume.flatten(), reference.flatten()]))
    assert correlation[0, 1] > 0.99

    # Atom at the origin stays at the central voxel
    if box_size % 2 == 0:
        peak = torch.unravel_index(volume.argmax(), volume.shape)
        assert tuple(int(p) for p in peak) == (box_size // 2,) * 3


def test_simulate3d():
    pass
