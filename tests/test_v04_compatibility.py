"""Compatibility with ttsim3d 0.4: the same map up to the change of units.

``data/dipeptide_v04_1A_24.npy`` was simulated with ttsim3d 0.4.2 from the
``dipeptide_pdb`` fixture::

    Simulator(
        pdb_filepath=dipeptide_pdb,
        pixel_spacing=1.0,
        volume_shape=(24, 24, 24),
        center_atoms=False,
        remove_hydrogens=True,
        simulator_config=SimulatorConfig(
            voltage=300.0,
            upsampling=1,
            apply_dose_weighting=False,
            apply_dqe=False,
        ),
    ).run(device="cpu")

ttsim3d 0.4 multiplied B-factors by 0.25 and scaled the potential by the cisTEM
lead term. With ``b_factor_scale=0.25`` the two versions agree up to the factor
``1.043 * wavelength * pixel_spacing / PENG_SCATTERING_TO_POTENTIAL`` given in
the changelog.
"""

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch_calculate_electrostatic_potential import PENG_SCATTERING_TO_POTENTIAL

from ttsim3d import Simulator

V04_REFERENCE = Path(__file__).parent / "data" / "dipeptide_v04_1A_24.npy"


def _electron_wavelength(voltage: float) -> float:
    """Relativistic electron wavelength in Angstroms."""
    return 12.2643247 / math.sqrt(voltage * (1 + 0.978466e-6 * voltage))


def test_matches_v04_up_to_units(dipeptide_pdb):
    reference = torch.from_numpy(np.load(V04_REFERENCE)).double()
    volume = (
        Simulator(
            structure={"path": dipeptide_pdb, "center": False, "b_factor_scale": 0.25},
            pixel_spacing=1.0,
            volume_shape=(24, 24, 24),
            potential={"upsampling": 1},
            dose_filter=None,
        )
        .run()
        .double()
    )

    centered_ref = (reference - reference.mean()).flatten()
    centered_new = (volume - volume.mean()).flatten()
    correlation = (
        centered_ref @ centered_new / (centered_ref.norm() * centered_new.norm())
    )
    assert float(correlation) > 0.99999

    scale = float(reference.flatten() @ volume.flatten() / volume.square().sum())
    expected_scale = 1.043 * _electron_wavelength(300e3) / PENG_SCATTERING_TO_POTENTIAL
    assert scale == pytest.approx(expected_scale, rel=1e-3)

    residual = (reference - scale * volume).abs().max() / reference.abs().max()
    assert float(residual) < 5e-3
