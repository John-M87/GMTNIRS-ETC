"""Signal and noise formulas in GMTNIRS_ETC.utils."""

import astropy.units as u
import numpy as np
import pytest
from astropy.modeling.physical_models import BlackBody

from GMTNIRS_ETC.utils import (
    PLANK_CONST,
    calculate_background_noise,
    calculate_blackbody,
    calculate_dark_current_noise,
    calculate_read_noise,
    calculate_shot_noise,
    calculate_signal,
    calculate_SNR,
)


def test_signal_formula():
    # S = throughput * f_nu * A * t / (h * R)
    signal = calculate_signal(
        band_total=0.5,
        flux=1e-26,
        telescope_area=1e6 * u.cm**2,
        integration_time=100 * u.s,
        resolving_power=1000,
    )
    expected = 0.5 * 1e-26 * 1e6 * 100 / (PLANK_CONST.value * 1000)
    assert signal.value == pytest.approx(expected)


def test_shot_read_dark_variances():
    assert calculate_shot_noise(np.array([4.0, 9.0])) == pytest.approx([4.0, 9.0])
    assert calculate_shot_noise(np.array([4.0, 9.0]), return_squared=False) == pytest.approx([2.0, 3.0])
    assert calculate_read_noise(num_exposures=12, num_pix=15, read_noise_per_pixel_per_exposure=5) == 12 * 15 * 25
    dark = calculate_dark_current_noise(dark_current=0.02, integration_time=3600 * u.s, num_pix=15)
    assert dark.value == pytest.approx(0.02 * 3600 * 15)


def test_blackbody_matches_astropy():
    wl = np.array([1.2, 2.2, 4.8]) * 1e4 * u.angstrom
    ours = calculate_blackbody(wl, 275 * u.K).to(u.erg / u.s / u.cm**2 / u.Hz)
    ref = BlackBody(temperature=275 * u.K)(wl).to(u.erg / u.s / u.cm**2 / u.Hz / u.sr)
    np.testing.assert_allclose(ours.value, ref.value, rtol=1e-3)


def test_background_is_dimensionless_and_linear_in_time():
    kwargs = dict(
        wavelength=np.array([2.2, 4.8]) * 1e4 * u.angstrom,
        telescope_temp=275 * u.K,
        band_total=0.1,
        num_pix=15,
        emissivity=0.3,
        resolving_power=65000,
        etendue=4.15e-8 * u.sr * u.cm**2,
        telescope_area=3.68e6 * u.cm**2,
    )
    bg_1h = calculate_background_noise(integration_time=3600 * u.s, **kwargs)
    bg_2h = calculate_background_noise(integration_time=7200 * u.s, **kwargs)
    assert bg_1h.unit == u.dimensionless_unscaled
    np.testing.assert_allclose(bg_2h.value, 2 * bg_1h.value)
    # Thermal background rises steeply from K to M band.
    assert bg_1h.value[1] > 100 * bg_1h.value[0]


def test_snr():
    assert calculate_SNR(np.array([100.0]), np.array([10.0])) == pytest.approx([10.0])
