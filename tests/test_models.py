"""Unit tests for GMTNIRS_ETC.models (pure model logic, no Streamlit)."""

import astropy.units as u
import numpy as np
import pytest
from gollum.precomputed_spectrum import PrecomputedSpectrum

from conftest import make_flat_spectrum
from GMTNIRS_ETC.models import (
    BASE_GRID_DEFAULTS,
    COMPONENT_GRID_DEFAULTS,
    CUSTOM_MODEL_CHOICE,
    MODEL_CHOICES,
    MODEL_GRIDS,
    Component,
    ModelSpec,
    apply_post_processing,
    composite_component_labels,
    prepare_display_spectrum,
    slice_custom_spectrum,
)

DELTA = "\u0394"
ANGSTROM = "\u00c5"


def make_spectrum(wl_angstrom, flux):
    return PrecomputedSpectrum(
        spectral_axis=np.asarray(wl_angstrom, dtype=float) * u.angstrom,
        flux=np.asarray(flux, dtype=float) * (u.erg / u.s / u.cm**2 / u.angstrom),
    )


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def test_model_choices_list_grids_then_custom():
    assert MODEL_CHOICES == [*MODEL_GRIDS, CUSTOM_MODEL_CHOICE]
    assert MODEL_CHOICES[-1] == CUSTOM_MODEL_CHOICE


@pytest.mark.parametrize("defaults", [BASE_GRID_DEFAULTS, COMPONENT_GRID_DEFAULTS])
def test_grid_defaults_are_grid_points(defaults):
    assert set(defaults) == set(MODEL_GRIDS)
    for name, (teff, logg, metallicity) in defaults.items():
        grid = MODEL_GRIDS[name]
        assert teff in grid.teff_points
        assert np.any(np.isclose(grid.logg_points, logg))
        assert np.any(np.isclose(grid.metallicity_points, metallicity))


# ---------------------------------------------------------------------------
# ModelSpec and labels
# ---------------------------------------------------------------------------
def test_grid_spec_labels():
    spec = ModelSpec(model="PHOENIX", teff=10000, logg=4.5, metallicity=-0.5)
    assert not spec.is_custom
    assert spec.label == "PHOENIX 10000 K"
    assert spec.params_label == "Teff = 10000 K  |  log g = 4.5  |  [M/H] = -0.5"


def test_custom_spec_labels_with_file():
    spec = ModelSpec(model=CUSTOM_MODEL_CHOICE, csv_bytes=b"1,2\n3,4\n", csv_name="star.csv")
    assert spec.is_custom
    assert spec.label == "Custom (star.csv)"
    assert spec.params_label == "File: star.csv"


def test_custom_spec_labels_without_file():
    spec = ModelSpec(model=CUSTOM_MODEL_CHOICE)
    assert spec.label == "Custom model"
    assert spec.params_label == "No file uploaded"


def test_model_spec_is_hashable_cache_key():
    a = ModelSpec(model="PHOENIX", teff=3000, logg=5.0, metallicity=0.0, vsini=10.0)
    b = ModelSpec(model="PHOENIX", teff=3000, logg=5.0, metallicity=0.0, vsini=10.0)
    assert a == b
    assert hash(a) == hash(b)
    assert a != ModelSpec(model="PHOENIX", teff=3000, logg=5.0, metallicity=0.0, vsini=11.0)


def test_composite_component_labels():
    base = ModelSpec(model="PHOENIX", teff=10000, logg=4.5, metallicity=-0.5)
    components = [
        Component(2, ModelSpec(model="Sonora-Bobcat 2021", teff=1000, logg=5.0, metallicity=0.0), 5.0),
        Component(4, ModelSpec(model=CUSTOM_MODEL_CHOICE, csv_name="disk.csv"), -1.25),
    ]
    assert composite_component_labels(base, components) == [
        f"Base: PHOENIX 10000 K  {DELTA}m=0",
        f"Comp 2: Sonora-Bobcat 2021 1000 K  {DELTA}m=+5.00",
        f"Comp 4: Custom (disk.csv)  {DELTA}m=-1.25",
    ]
    assert composite_component_labels(base, []) == [f"Base: PHOENIX 10000 K  {DELTA}m=0"]


# ---------------------------------------------------------------------------
# Custom-CSV slicing
# ---------------------------------------------------------------------------
def test_slice_custom_spectrum_keeps_inclusive_range():
    full = make_spectrum([1000, 2000, 3000, 4000, 5000], [1, 2, 3, 4, 5])
    sliced = slice_custom_spectrum(full, 2000.0, 4000.0)
    np.testing.assert_array_equal(sliced.wavelength.to_value(u.angstrom), [2000, 3000, 4000])
    np.testing.assert_array_equal(sliced.flux.value, [2, 3, 4])


def test_slice_custom_spectrum_without_overlap_raises():
    full = make_spectrum([1000, 2000, 3000], [1, 2, 3])
    with pytest.raises(ValueError, match="does not overlap the requested wavelength range"):
        slice_custom_spectrum(full, 5000.0, 6000.0)


def test_slice_custom_spectrum_with_single_point_raises():
    full = make_spectrum([1000, 2000, 3000], [1, 2, 3])
    with pytest.raises(ValueError) as excinfo:
        slice_custom_spectrum(full, 1500.0, 2500.0)
    assert f"(1000-3000 {ANGSTROM})" in str(excinfo.value)
    assert f"(1500-2500 {ANGSTROM})" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------
class RecordingSpectrum:
    """Stand-in spectrum that records the post-processing calls made on it."""

    def __init__(self, calls=()):
        self.calls = list(calls)

    def rotationally_broaden(self, vsini, u1, u2):
        return RecordingSpectrum([*self.calls, ("broaden", vsini, u1, u2)])

    def rv_shift(self, rv):
        return RecordingSpectrum([*self.calls, ("rv", rv)])


def test_post_processing_without_changes_returns_input():
    spectrum = RecordingSpectrum()
    assert apply_post_processing(spectrum) is spectrum
    assert apply_post_processing(spectrum, vsini=0.0, u1=0.3, u2=0.2, rv=0.0) is spectrum


def test_post_processing_broadens_then_shifts():
    result = apply_post_processing(RecordingSpectrum(), vsini=20.0, u1=0.3, u2=0.2, rv=-30.0)
    assert result.calls == [("broaden", 20.0, 0.3, 0.2), ("rv", -30.0)]


def test_post_processing_rv_only():
    result = apply_post_processing(RecordingSpectrum(), rv=15.0)
    assert result.calls == [("rv", 15.0)]


# ---------------------------------------------------------------------------
# Display spectrum (normalisation, scalar, flux label)
# ---------------------------------------------------------------------------
def test_display_spectrum_defaults_leave_flux_unchanged():
    spectrum = make_flat_spectrum(n=100, level=2.5)
    wavelength, flux, scale, label = prepare_display_spectrum(spectrum, normalize=False, norm_scalar=1.0, composite_active=False, anchor_band="K")
    np.testing.assert_array_equal(wavelength, spectrum.wavelength.value)
    np.testing.assert_array_equal(flux, spectrum.flux.value)
    assert scale == 1.0
    assert label == f"Flux ({spectrum.flux.unit})"


def test_display_spectrum_normalizes_then_scales():
    spectrum = make_spectrum([1000, 2000, 3000], [1.0, 4.0, 2.0])
    _wl, flux, scale, label = prepare_display_spectrum(spectrum, normalize=True, norm_scalar=3.0, composite_active=True, anchor_band="K")
    np.testing.assert_allclose(flux, [0.75, 3.0, 1.5])
    assert scale == pytest.approx(3.0 / 4.0)
    assert label == "Normalized Flux"


def test_display_spectrum_zero_peak_is_not_divided():
    spectrum = make_spectrum([1000, 2000], [0.0, 0.0])
    _wl, flux, scale, _label = prepare_display_spectrum(spectrum, normalize=True, norm_scalar=2.0, composite_active=False, anchor_band="K")
    np.testing.assert_array_equal(flux, [0.0, 0.0])
    assert scale == 2.0


def test_display_spectrum_scalar_only():
    spectrum = make_spectrum([1000, 2000], [1.0, 2.0])
    _wl, flux, scale, _label = prepare_display_spectrum(spectrum, normalize=False, norm_scalar=0.5, composite_active=False, anchor_band="K")
    np.testing.assert_allclose(flux, [0.5, 1.0])
    assert scale == 0.5


def test_display_spectrum_composite_label():
    spectrum = make_spectrum([1000, 2000], [1.0, 2.0])
    *_, label = prepare_display_spectrum(spectrum, normalize=False, norm_scalar=1.0, composite_active=True, anchor_band="H")
    assert label == f"Flux (anchored: H = 0 mag + {DELTA}mag)"
