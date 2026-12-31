"""Test for functions defined in src/ttsim3d/simulate3d.py"""

import pytest
import torch

from ttsim3d.scattering_potential import get_a_param
from ttsim3d.simulate3d import (
    _calculate_lead_term,
    _validate_dose_filter_inputs,
    _validate_dqe_filter_inputs,
    simulate3d,
)

# Interaction constant 2 * pi * m * e * wavelength / h**2 with the relativistic mass,
# in radians per volt and nanometre (e.g. 0.00653 at 300 kV).
INTERACTION_CONSTANT = {100.0: 9.244e-3, 200.0: 7.288e-3, 300.0: 6.526e-3}
# h**2 / (2 * pi * m0 * e) in V * Angstrom^2: potential integral = this * f_e(0)
VOLT_PER_SCATTERING_LENGTH = 47.878


##################################
### Tests for helper functions ###
##################################
@pytest.mark.parametrize("beam_energy_kev", [100.0, 200.0, 300.0])
def test_calculate_lead_term(beam_energy_kev):
    """The lead term follows the interaction constant with the relativistic mass."""
    pixel_size = 1.3
    # the three erf differences of one Gaussian add up to 2**3 over all voxels
    phase_integral = _calculate_lead_term(beam_energy_kev, pixel_size) * 8
    phase_integral *= pixel_size**2  # radians * Angstrom^2 for f_e(0) = 1 Angstrom

    expected = INTERACTION_CONSTANT[beam_energy_kev] / 10 * VOLT_PER_SCATTERING_LENGTH

    assert phase_integral == pytest.approx(expected, rel=2e-3)


@pytest.mark.parametrize("element", ["C", "O", "P"])
@pytest.mark.parametrize("pixel_size", [0.5, 1.0])
def test_phase_integral_of_one_atom(element, pixel_size):
    """A simulated atom has the phase integral of its scattering factor at k = 0."""
    volume = simulate3d(
        atom_positions_zyx=torch.zeros((1, 3)),
        atom_ids=[element],
        atom_b_factors=torch.tensor([20.0]),
        beam_energy_kev=300.0,
        sim_pixel_spacing=pixel_size,
        sim_volume_shape=(64, 64, 64),
        requested_upsampling=1,
        apply_dose_weighting=False,
        device="cpu",
    )

    f_e0 = float(get_a_param([element]).sum())
    expected = INTERACTION_CONSTANT[300.0] / 10 * VOLT_PER_SCATTERING_LENGTH * f_e0

    assert float(volume.sum()) * pixel_size**2 == pytest.approx(expected, rel=0.02)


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


def test_simulate3d():
    pass
