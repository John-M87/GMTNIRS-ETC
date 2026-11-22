"""Wavelength-dependent slit throughput (GMTNIRS_ETC.slit_throughput)."""

import numpy as np
import pytest

from GMTNIRS_ETC.slit_throughput import calculate_seeing, calculate_slit_throughput


def test_gmtnirs_diffraction_mode_reference_values():
    # Reference numbers for AO-fed GMTNIRS: ~30% at 1.08 um and ~80% at 5.4 um.
    result = calculate_slit_throughput(
        np.array([1.08, 5.4]),
        slit_width_arcsec=0.060,
        telescope_diameter_m=25.4,
        mode="diffraction",
        wavefront_error_nm=185.0,
    )
    assert 0.25 < result["throughput"][0] < 0.35
    assert 0.75 < result["throughput"][1] < 0.85
    assert result["theta_seeing_arcsec"] is None


def test_seeing_mode_limits():
    wl = np.linspace(1.0, 5.0, 5)
    wide = calculate_slit_throughput(wl, slit_width_arcsec=100.0, telescope_diameter_m=6.5)
    narrow = calculate_slit_throughput(wl, slit_width_arcsec=1e-4, telescope_diameter_m=6.5)
    np.testing.assert_allclose(wide["throughput"], 1.0)
    assert np.all(narrow["throughput"] < 1e-6)
    assert wide["strehl"] is None


def test_seeing_kolmogorov_scaling():
    # theta ~ lambda^-0.2: doubling the wavelength shrinks the seeing by 2^-0.2.
    assert calculate_seeing(1.0, 0.7, ref_wl_um=0.5) == pytest.approx(0.7 * 2**-0.2)


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        calculate_slit_throughput([1.0], 0.1, 6.5, mode="bogus")
