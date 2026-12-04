"""Radial envelopes read from a file and applied to simulated maps.

A radial envelope is a multiplicative amplitude factor that depends only on spatial
frequency. It is read from a small CSV file::

    # Lines starting with '#' are comments, e.g. where the curve came from.
    frequency, envelope
    0.0, 1.0
    0.01, 0.998
    ...

``frequency`` is in 1/A, strictly increasing from 0, and ``envelope`` is a
non-negative factor. On a volume, the envelope is evaluated at each Fourier voxel's
spatial frequency ``|k|`` (in 1/A) by linear interpolation, and its last value is held
beyond the last frequency.

RIPPLE writes the matched template envelope of a frame-weighted sum in this format,
but any radial curve works.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import mrcfile
import numpy as np
import torch

from ttsim3d.device_handler import get_device
from ttsim3d.mrc_handler import tensor_to_mrc

if TYPE_CHECKING:
    import os
    from collections.abc import Sequence

ENVELOPE_COLUMNS = ("frequency", "envelope")
MISSING_ENVELOPE_MESSAGE = (
    "The 'matched' dose filter needs a radial envelope file: a CSV with the header "
    "'frequency,envelope' (frequency in 1/A). Write one with RIPPLE, which saves the "
    "matched template envelope of its frame-weighted sums in this format, or give "
    "any radial curve in it."
)
# Relative slack before warning that an envelope stops short of Nyquist, so a last
# frequency written with a few significant digits does not trigger it.
NYQUIST_RTOL = 1e-3


def _check_curve(
    frequency: torch.Tensor,
    envelope: torch.Tensor,
    where: str,
    line_numbers: Sequence[int] | None = None,
) -> None:
    """Raise a ValueError unless the samples make a valid radial envelope."""

    def at(i: int) -> str:
        return f"line {line_numbers[i]}" if line_numbers else f"sample {i}"

    if frequency.ndim != 1 or envelope.ndim != 1:
        raise ValueError(f"{where}: frequency and envelope must be 1D.")
    if frequency.numel() != envelope.numel():
        raise ValueError(
            f"{where}: {frequency.numel()} frequencies but {envelope.numel()} "
            "envelope values."
        )
    if frequency.numel() < 2:
        raise ValueError(
            f"{where}: needs at least two samples; got {frequency.numel()}."
        )
    for name, values in (("frequency", frequency), ("envelope", envelope)):
        bad = (~torch.isfinite(values)).nonzero()
        if bad.numel():
            i = int(bad[0])
            raise ValueError(f"{where}, {at(i)}: {name} is {float(values[i])}.")
    if frequency[0] != 0:
        raise ValueError(
            f"{where}, {at(0)}: the first frequency must be 0; got "
            f"{float(frequency[0]):g}."
        )
    steps = (frequency[1:] <= frequency[:-1]).nonzero()
    if steps.numel():
        i = int(steps[0]) + 1
        raise ValueError(
            f"{where}, {at(i)}: frequencies must be strictly increasing; "
            f"{float(frequency[i]):g} follows {float(frequency[i - 1]):g}."
        )
    negative = (envelope < 0).nonzero()
    if negative.numel():
        i = int(negative[0])
        raise ValueError(
            f"{where}, {at(i)}: envelope values must be non-negative; got "
            f"{float(envelope[i]):g}."
        )


@dataclass(frozen=True, eq=False)
class RadialEnvelope:
    """A radial amplitude envelope sampled at spatial frequencies.

    Calling it evaluates the envelope at spatial frequencies in 1/A by linear
    interpolation, holding the last value beyond the last frequency.

    Attributes
    ----------
    frequency : torch.Tensor
        Spatial frequencies in 1/A: 1D, strictly increasing from 0, at least two.
    envelope : torch.Tensor
        Non-negative multiplicative factor at each frequency.
    source : str | None
        Where the envelope was read from, used in messages.
    """

    frequency: torch.Tensor
    envelope: torch.Tensor
    source: str | None = None
    _slope: torch.Tensor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Store the samples as float64 CPU tensors and check them."""
        frequency = torch.as_tensor(self.frequency, dtype=torch.float64)
        envelope = torch.as_tensor(self.envelope, dtype=torch.float64)
        frequency = frequency.detach().cpu().clone()
        envelope = envelope.detach().cpu().clone()
        _check_curve(frequency, envelope, self.source or "radial envelope")
        object.__setattr__(self, "frequency", frequency)
        object.__setattr__(self, "envelope", envelope)
        object.__setattr__(self, "_slope", envelope.diff() / frequency.diff())

    @property
    def max_frequency(self) -> float:
        """The last frequency in 1/A; the envelope is constant beyond it."""
        return float(self.frequency[-1])

    def __call__(self, frequency: torch.Tensor) -> torch.Tensor:
        """Evaluate the envelope at spatial frequencies.

        Parameters
        ----------
        frequency : torch.Tensor
            Spatial frequencies in 1/A, any shape.

        Returns
        -------
        torch.Tensor
            The envelope, same shape and device as ``frequency`` (float tensors keep
            their dtype).
        """
        k = torch.as_tensor(frequency)
        dtype = k.dtype if k.is_floating_point() else torch.get_default_dtype()
        return self._interpolate_(
            k.to(dtype=dtype).clone(memory_format=torch.contiguous_format)
        )

    def _interpolate_(self, k: torch.Tensor) -> torch.Tensor:
        """Overwrite the spatial frequencies in ``k`` with the envelope at them.

        Works in place, so a large Fourier grid needs only an index tensor on top.
        """
        xp = self.frequency.to(device=k.device, dtype=k.dtype)
        fp = self.envelope.to(device=k.device, dtype=k.dtype)
        slope = self._slope.to(device=k.device, dtype=k.dtype)
        # Hold the end values: frequencies past the last sample use its value
        k.clamp_(min=0.0, max=float(xp[-1]))
        segment = torch.searchsorted(xp, k, right=True, out_int32=True)
        segment.clamp_(min=1, max=xp.numel() - 1).sub_(1)
        k.sub_(xp[segment]).mul_(slope[segment]).add_(fp[segment])
        return k.clamp_(min=0.0)  # rounding only


def load_envelope(path: str | os.PathLike[str]) -> RadialEnvelope:
    """Read a radial envelope file.

    The file is CSV text. Lines starting with ``#`` are comments, the first other
    line is the header ``frequency,envelope``, and each line after it holds a
    spatial frequency in 1/A (strictly increasing, starting at 0) and a
    non-negative envelope value. Blank lines are skipped.

    Parameters
    ----------
    path : str | os.PathLike
        The envelope file, e.g. a template envelope written by RIPPLE.

    Returns
    -------
    RadialEnvelope
        The envelope, with ``source`` set to ``path``.

    Raises
    ------
    ValueError
        If the file is not a valid radial envelope file.
    """
    path = Path(path)
    frequency: list[float] = []
    envelope: list[float] = []
    line_numbers: list[int] = []
    header_seen = False
    for line_number, raw in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = [value.strip() for value in line.split(",")]
        if not header_seen:
            if tuple(fields) != ENVELOPE_COLUMNS:
                raise ValueError(
                    f"{path}, line {line_number}: expected the header "
                    f"'{','.join(ENVELOPE_COLUMNS)}'; got '{line}'."
                )
            header_seen = True
            continue
        if len(fields) != len(ENVELOPE_COLUMNS):
            raise ValueError(
                f"{path}, line {line_number}: expected two comma-separated values "
                f"(frequency,envelope); got '{line}'."
            )
        try:
            values = [float(value) for value in fields]
        except ValueError:
            raise ValueError(
                f"{path}, line {line_number}: could not read two numbers from "
                f"'{line}'."
            ) from None
        frequency.append(values[0])
        envelope.append(values[1])
        line_numbers.append(line_number)

    if not header_seen:
        raise ValueError(
            f"{path}: no '{','.join(ENVELOPE_COLUMNS)}' header; this is not a "
            "radial envelope file."
        )
    frequency_t = torch.tensor(frequency, dtype=torch.float64)
    envelope_t = torch.tensor(envelope, dtype=torch.float64)
    _check_curve(frequency_t, envelope_t, str(path), line_numbers)
    return RadialEnvelope(frequency_t, envelope_t, source=str(path))


def as_envelope(
    envelope: RadialEnvelope | str | os.PathLike[str],
) -> RadialEnvelope:
    """Return ``envelope`` as is, or read it from the file it names."""
    if isinstance(envelope, RadialEnvelope):
        return envelope
    return load_envelope(envelope)


def warn_if_below_nyquist(envelope: RadialEnvelope, pixel_spacing: float) -> None:
    """Warn if an envelope stops short of the Nyquist frequency of a voxel size.

    Past its last frequency the envelope holds its last value, which is fine for
    the corners of a Fourier grid but probably not intended inside Nyquist.

    Parameters
    ----------
    envelope : RadialEnvelope
        The envelope.
    pixel_spacing : float
        Voxel size in Angstroms.
    """
    nyquist = 0.5 / pixel_spacing
    if nyquist > envelope.max_frequency * (1 + NYQUIST_RTOL):
        where = envelope.source or "The radial envelope"
        warnings.warn(
            f"{where} ends at {envelope.max_frequency:.4g} 1/A, below the Nyquist "
            f"frequency {nyquist:.4g} 1/A of {pixel_spacing:g} A voxels; its last "
            f"value ({float(envelope.envelope[-1]):.4g}) is used beyond "
            f"{envelope.max_frequency:.4g} 1/A.",
            UserWarning,
            stacklevel=2,
        )


def _spatial_frequency_grid_3d(
    volume_shape: tuple[int, int, int],
    pixel_spacing: float,
    rfft: bool,
    fftshift: bool,
    device: torch.device | str | None,
) -> torch.Tensor:
    """|k| in 1/A at each voxel of a 3D DFT."""
    d, h, w = volume_shape
    kz = torch.fft.fftfreq(d, d=pixel_spacing, device=device)
    ky = torch.fft.fftfreq(h, d=pixel_spacing, device=device)
    if rfft:
        kx = torch.fft.rfftfreq(w, d=pixel_spacing, device=device)
    else:
        kx = torch.fft.fftfreq(w, d=pixel_spacing, device=device)
    k = (kz[:, None, None] ** 2 + ky[None, :, None] ** 2) + kx[None, None, :] ** 2
    k.sqrt_()
    if fftshift:
        k = torch.fft.fftshift(k, dim=(0, 1) if rfft else (0, 1, 2))
    return k


def envelope_grid_3d(
    envelope: RadialEnvelope,
    volume_shape: tuple[int, int, int],
    pixel_spacing: float,
    rfft: bool = True,
    fftshift: bool = False,
    device: torch.device | str | None = None,
    check_nyquist: bool = True,
) -> torch.Tensor:
    """A radial envelope evaluated on the 3D DFT grid of a volume.

    Parameters
    ----------
    envelope : RadialEnvelope
        The envelope, e.g. from :func:`load_envelope`.
    volume_shape : tuple[int, int, int]
        Real-space shape of the volume, ``(d, h, w)``.
    pixel_spacing : float
        Voxel size in Angstroms.
    rfft : bool
        If True (the default), the grid of ``torch.fft.rfftn``, shape
        ``(d, h, w // 2 + 1)``; otherwise that of ``torch.fft.fftn``.
    fftshift : bool
        If True, the zero frequency is moved to the centre (not along the last
        dimension of an rfft grid). Default is False.
    device : torch.device | str | None
        Device of the returned grid. Default is the CPU.
    check_nyquist : bool
        If True (the default), warn when the envelope stops short of the volume's
        Nyquist frequency (see :func:`warn_if_below_nyquist`).

    Returns
    -------
    torch.Tensor
        The envelope at each Fourier voxel, float32.
    """
    if pixel_spacing <= 0:
        raise ValueError(f"pixel_spacing must be positive; got {pixel_spacing}.")
    if check_nyquist:
        warn_if_below_nyquist(envelope, pixel_spacing)
    shape = (int(volume_shape[0]), int(volume_shape[1]), int(volume_shape[2]))
    k = _spatial_frequency_grid_3d(shape, pixel_spacing, rfft, fftshift, device)
    return envelope._interpolate_(k)


def apply_envelope(
    volume: torch.Tensor,
    envelope: RadialEnvelope,
    pixel_spacing: float,
) -> torch.Tensor:
    """Multiply a real-space volume's spectrum by a radial envelope.

    Parameters
    ----------
    volume : torch.Tensor
        Real-space volume, shape ``(d, h, w)``.
    envelope : RadialEnvelope
        The envelope to apply.
    pixel_spacing : float
        Voxel size of the volume in Angstroms.

    Returns
    -------
    torch.Tensor
        The filtered volume, same shape and device as ``volume``.
    """
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D volume; got shape {tuple(volume.shape)}.")
    shape = (int(volume.shape[0]), int(volume.shape[1]), int(volume.shape[2]))
    envelope_grid = envelope_grid_3d(
        envelope, shape, pixel_spacing, rfft=True, fftshift=False, device=volume.device
    )
    volume_rfft = torch.fft.rfftn(volume, dim=(-3, -2, -1))
    volume_rfft *= envelope_grid
    filtered: torch.Tensor = torch.fft.irfftn(volume_rfft, s=shape, dim=(-3, -2, -1))
    return filtered


def _read_voxel_size(mrc: mrcfile.mrcfile.MrcFile, input_mrc: str) -> float:
    voxel_size = np.array(
        [mrc.voxel_size.x, mrc.voxel_size.y, mrc.voxel_size.z], dtype=float
    )
    if np.any(voxel_size <= 0):
        raise ValueError(
            f"{input_mrc} has no voxel size in its header; pass pixel_spacing."
        )
    if not np.allclose(voxel_size, voxel_size[0], rtol=1e-4):
        raise ValueError(
            f"{input_mrc} has anisotropic voxels {tuple(voxel_size)}; only cubic "
            "voxels are supported."
        )
    return float(voxel_size[0])


def refilter_mrc(
    input_mrc: str | os.PathLike[str],
    output_mrc: str | os.PathLike[str],
    envelope: RadialEnvelope | str | os.PathLike[str],
    pixel_spacing: float | None = None,
    device: int | str = "cpu",
) -> torch.Tensor:
    """Apply a radial envelope to a map on disk and write the result.

    The input map should be simulated without dose weighting (for example
    ``ttsim3d-cli --apply-dose-weighting False``), so that the envelope is the only
    dose filter on the output.

    Parameters
    ----------
    input_mrc : str | os.PathLike
        The map to filter.
    output_mrc : str | os.PathLike
        Where to write the filtered map; it gets the input's voxel size.
    envelope : RadialEnvelope | str | os.PathLike
        The envelope, or the path to a radial envelope file.
    pixel_spacing : float | None
        Voxel size in Angstroms. Default: read from the input header.
    device : int | str
        Device for the FFTs. Default is 'cpu'.

    Returns
    -------
    torch.Tensor
        The filtered volume.
    """
    envelope = as_envelope(envelope)
    with mrcfile.open(input_mrc, permissive=True) as mrc:
        if mrc.data is None or mrc.data.ndim != 3:
            raise ValueError(f"{input_mrc} does not hold a 3D volume.")
        if pixel_spacing is None:
            pixel_spacing = _read_voxel_size(mrc, str(input_mrc))
        data = np.array(mrc.data, dtype=np.float32)

    if pixel_spacing <= 0:
        raise ValueError(f"pixel_spacing must be positive; got {pixel_spacing}.")

    torch_device = get_device(device)[0]
    volume = torch.from_numpy(data).to(torch_device)
    filtered = apply_envelope(volume, envelope, pixel_spacing)
    tensor_to_mrc(
        output_filename=str(output_mrc),
        final_volume=filtered,
        sim_pixel_spacing=pixel_spacing,
    )
    return filtered
