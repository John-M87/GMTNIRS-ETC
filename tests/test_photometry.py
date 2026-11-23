"""Magnitude anchoring and flux calculation (GMTNIRS_ETC.photometry_utils)."""

import astropy.units as u
import numpy as np
import pytest

from conftest import make_flat_spectrum
from GMTNIRS_ETC.photometry_utils import (
    build_composite_spectrum,
    calculate_flux_for_magnitudes_array,
    filter_support_um,
    scale_spectrum_to_magnitude,
)

K_BAND = {"K": {"wl_center_angstroms": 22000 * u.angstrom, "wl_center_um": 2.2, "wl_range_um": (1.93, 2.48)}}


def test_k_zero_mag_matches_2mass_zero_point(flat_spectrum):
    # A K = 0 source has f_nu ~ 666.7 Jy at the 2MASS Ks isophotal wavelength (2.159 um).
    flux = calculate_flux_for_magnitudes_array(flat_spectrum, K_BAND, mag_range=np.array([0.0]), anchor_band="K", wavelengths=np.array([2.159]))
    f_nu_jy = (flux[0, 0] * u.erg / u.s / u.cm**2 / u.Hz).to(u.Jy).value
    assert f_nu_jy == pytest.approx(666.7, rel=0.01)


def test_flux_scales_with_magnitude_and_is_nan_outside_bands(flat_spectrum):
    wl = np.array([1.5, 2.2])  # 1.5 um is outside the K band
    flux = calculate_flux_for_magnitudes_array(flat_spectrum, K_BAND, mag_range=np.array([10.0, 15.0]), anchor_band="K", wavelengths=wl)
    assert flux.shape == (2, 2)
    assert np.all(np.isnan(flux[:, 0]))
    assert flux[0, 1] / flux[1, 1] == pytest.approx(100.0)


def test_flat_f_lambda_converts_to_f_nu_as_lambda_squared(flat_spectrum):
    flux = calculate_flux_for_magnitudes_array(flat_spectrum, K_BAND, mag_range=np.array([0.0]), anchor_band="K", wavelengths=np.array([2.0, 2.4]))
    assert flux[0, 1] / flux[0, 0] == pytest.approx((2.4 / 2.0) ** 2, rel=1e-3)


@pytest.mark.parametrize("contrast, factor", [(0.0, 2.0), (2.5, 1.1)])
def test_composite_of_identical_spectra(flat_spectrum, contrast, factor):
    single = build_composite_spectrum([flat_spectrum], [0.0], anchor_band="K")
    pair = build_composite_spectrum([flat_spectrum, flat_spectrum], [0.0, contrast], anchor_band="K")
    np.testing.assert_allclose(pair.flux.value, factor * single.flux.value, rtol=1e-6)
    # Anchoring to K = 0 sets f_lambda to the 2MASS Ks zero point (erg/s/cm^2/um).
    assert np.nanmedian(single.flux.value) == pytest.approx(4.283e-7, rel=1e-3)


# ---------------------------------------------------------------------------
# Filter coverage
# ---------------------------------------------------------------------------
def test_filter_support_um():
    assert filter_support_um("K") == pytest.approx((1.900, 2.432), abs=1e-3)
    assert filter_support_um("K") == filter_support_um("Ks")
    with pytest.raises(ValueError, match="Band 'L1' not recognized"):
        filter_support_um("L1")


@pytest.mark.parametrize(
    ("lo_um", "hi_um", "coverage"),
    [(1.0, 1.8, "0%"), (1.0, 2.15, "")],  # no overlap with Ks at all; about half of the filter
)
def test_scaling_requires_the_filter_to_be_covered(lo_um, hi_um, coverage):
    with pytest.raises(ValueError, match=f"covers {coverage}.*of the Ks filter"):
        scale_spectrum_to_magnitude(make_flat_spectrum(lo_um=lo_um, hi_um=hi_um), band="K", mag=0.0)


def test_scaling_tolerates_missing_filter_edge_tails(flat_spectrum):
    """The instrument K band starts at 1.93 um, inside the filter's faint blue tail; the scaling is unchanged."""
    full = scale_spectrum_to_magnitude(flat_spectrum, band="K", mag=0.0)
    trimmed = scale_spectrum_to_magnitude(make_flat_spectrum(lo_um=1.93, hi_um=6.0), band="K", mag=0.0)
    assert np.nanmedian(trimmed.flux.value) == pytest.approx(np.nanmedian(full.flux.value), rel=1e-3)
