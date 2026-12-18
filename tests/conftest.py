"""Shared fixtures for the calculation tests.

The tests use a flat synthetic spectrum so they run offline (no model-grid
downloads and no PSG container).
"""

import astropy.units as u
import numpy as np
import pytest
from gollum.precomputed_spectrum import PrecomputedSpectrum

INSTRUMENTS = ["GMTNIRS", "MagNIFIES", "IGRINS_GeminiSouth", "IGRINS_McDonald"]


def make_flat_spectrum(lo_um=0.9, hi_um=6.0, n=20000, level=1.0):
    """Spectrum with constant f_lambda (erg/s/cm^2/Angstrom) between lo_um and hi_um."""
    wl = np.linspace(lo_um, hi_um, n) * 1e4 * u.angstrom
    flux = np.full(n, level) * (u.erg / u.s / u.cm**2 / u.angstrom)
    return PrecomputedSpectrum(spectral_axis=wl, flux=flux)


@pytest.fixture(scope="session")
def flat_spectrum():
    return make_flat_spectrum()
