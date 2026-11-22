"""Spectral-model definitions shared by the dashboard and the notebooks.

This module holds the model grids offered in the model pickers, the hashable
:class:`ModelSpec` that describes one model component, and the pure helpers that
turn loaded spectra into what the dashboard displays. It does not import
Streamlit; the cached wrappers live in the dashboard package.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import astropy.units as u
import numpy as np
from gollum.phoenix import PHOENIXSpectrum
from gollum.precomputed_spectrum import PrecomputedSpectrum
from gollum.sonora import SonoraSpectrum

# ---------------------------------------------------------------------------
# Model grid points
# ---------------------------------------------------------------------------
# Sonora-Bobcat 2021 grid points (must match gollum.sonora.Sonora2021Spectrum).
SONORA_TEFF_POINTS = np.hstack(
    (
        np.arange(500, 600, 25),
        np.arange(600, 1000, 50),
        np.arange(1000, 2401, 100),
    )
).astype(int)
SONORA_LOGG_POINTS = np.round(np.arange(3.0, 5.51, 0.25), 2)
SONORA_METALLICITY_POINTS = np.round(np.arange(-0.5, 0.51, 0.5), 1)

# PHOENIX-ACES-AGSS-COND-2011 grid points.
PHOENIX_TEFF_POINTS = np.hstack(
    (
        np.arange(2300, 7001, 100),
        np.arange(7200, 12001, 200),
    )
).astype(int)
PHOENIX_LOGG_POINTS = np.round(np.arange(0.0, 6.01, 0.5), 2)
PHOENIX_METALLICITY_POINTS = np.array([-4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0])

# Label for the user-supplied CSV model option (base model and components).
CUSTOM_MODEL_CHOICE = "Custom (CSV upload)"
# Display label -> unit key understood by GMTNIRS_ETC.file_handling.parse_custom_model_csv.
CUSTOM_CSV_WL_UNIT_OPTIONS = {
    "Angstrom (\u00c5)": "Angstrom",
    "Micron (\u00b5m)": "micron",
    "Nanometer (nm)": "nm",
}


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
def _load_phoenix(teff, logg, metallicity, wl_lo, wl_hi, download):
    return PHOENIXSpectrum(teff=int(teff), logg=float(logg), Z=float(metallicity), wl_lo=wl_lo, wl_hi=wl_hi, download=download)


def _load_sonora(teff, logg, metallicity, wl_lo, wl_hi, download):
    # SonoraSpectrum loads from local files; it has no download option.
    return SonoraSpectrum(teff=int(teff), logg=float(logg), metallicity=float(metallicity), wl_lo=wl_lo, wl_hi=wl_hi)


@dataclass(frozen=True, eq=False)
class GridModel:
    """A synthetic spectral grid offered in the model pickers."""

    teff_points: np.ndarray
    logg_points: np.ndarray
    metallicity_points: np.ndarray
    load: Callable  # (teff, logg, metallicity, wl_lo, wl_hi, download) -> spectrum


# Grid models by display name. The pickers offer these plus the custom-CSV option;
# adding a grid here makes it available for the base model and every component.
MODEL_GRIDS = {
    "PHOENIX": GridModel(PHOENIX_TEFF_POINTS, PHOENIX_LOGG_POINTS, PHOENIX_METALLICITY_POINTS, _load_phoenix),
    "Sonora-Bobcat 2021": GridModel(SONORA_TEFF_POINTS, SONORA_LOGG_POINTS, SONORA_METALLICITY_POINTS, _load_sonora),
}
MODEL_CHOICES = [*MODEL_GRIDS, CUSTOM_MODEL_CHOICE]

# Default (Teff, log g, [M/H]) per grid, for the base model and for added components.
BASE_GRID_DEFAULTS = {"PHOENIX": (10000, 4.5, -0.5), "Sonora-Bobcat 2021": (1000, 5.0, 0.0)}
COMPONENT_GRID_DEFAULTS = {"PHOENIX": (3000, 5.0, 0.0), "Sonora-Bobcat 2021": (1000, 5.0, 0.0)}
DEFAULT_WL_LO_ANGSTROM, DEFAULT_WL_HI_ANGSTROM = 10750.0, 54000.0


# ---------------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    """Hashable description of one model component (grid model or custom CSV).

    Produced by the model pickers and used as the cache key for the cached
    spectrum, composite and ETC functions, so they recompute only when a model
    input actually changes.
    """

    model: str
    teff: int | None = None
    logg: float | None = None
    metallicity: float | None = None
    csv_bytes: bytes | None = None
    csv_name: str | None = None
    csv_wl_unit: str = "Angstrom"
    download: bool = True
    vsini: float = 0.0
    u1: float = 0.0
    u2: float = 0.0
    rv: float = 0.0

    @property
    def is_custom(self):
        return self.model == CUSTOM_MODEL_CHOICE

    @property
    def label(self):
        """Short description, e.g. ``PHOENIX 10000 K`` or ``Custom (file.csv)``."""
        if self.is_custom:
            return f"Custom ({self.csv_name})" if self.csv_name else "Custom model"
        return f"{self.model} {self.teff} K"

    @property
    def params_label(self):
        """Parameter summary used in plot titles and legends."""
        if self.is_custom:
            return f"File: {self.csv_name}" if self.csv_name else "No file uploaded"
        return f"Teff = {self.teff} K  |  log g = {self.logg}  |  [M/H] = {self.metallicity}"


class Component(NamedTuple):
    """An additional model component: its id, model spec and contrast (delta-mag)."""

    id: int
    spec: ModelSpec
    contrast: float


def composite_component_labels(base: ModelSpec, components: Sequence[Component]) -> list[str]:
    """Legend labels of the anchored components of a composite, base first.

    For example ``Base: PHOENIX 10000 K  (delta)m=0`` and
    ``Comp 2: Sonora-Bobcat 2021 1000 K  (delta)m=+5.00``, where ``(delta)`` is
    the Greek capital delta.
    """
    return [f"Base: {base.label}  \u0394m=0"] + [f"Comp {comp.id}: {comp.spec.label}  \u0394m={comp.contrast:+.2f}" for comp in components]


# ---------------------------------------------------------------------------
# Spectrum helpers
# ---------------------------------------------------------------------------
def slice_custom_spectrum(full_spec, wl_lo_angstrom, wl_hi_angstrom):
    """Return a parsed custom spectrum sliced to the given Angstrom range.

    Raises ``ValueError`` when fewer than two points fall inside the range.
    """
    wl_values = full_spec.wavelength.to_value(u.angstrom)
    mask = (wl_values >= wl_lo_angstrom) & (wl_values <= wl_hi_angstrom)
    if mask.sum() < 2:
        raise ValueError(
            f"The uploaded spectrum ({wl_values.min():.0f}-{wl_values.max():.0f} \u00c5) does "
            f"not overlap the requested wavelength range "
            f"({wl_lo_angstrom:.0f}-{wl_hi_angstrom:.0f} \u00c5)."
        )
    return PrecomputedSpectrum(spectral_axis=full_spec.wavelength[mask], flux=full_spec.flux[mask])


def apply_post_processing(spectrum, *, vsini=0.0, u1=0.0, u2=0.0, rv=0.0):
    """Apply rotational broadening (when ``vsini > 0``) and then an RV shift (when ``rv != 0``).

    Returns ``spectrum`` itself when there is nothing to do. Errors are not
    caught here: a failed step would otherwise leave the spectrum silently
    unprocessed. The caller decides how to report them.
    """
    processed_spec = spectrum
    if vsini > 0.0:
        processed_spec = processed_spec.rotationally_broaden(vsini, u1=u1, u2=u2)
    if rv != 0.0:
        processed_spec = processed_spec.rv_shift(rv)
    return processed_spec


def prepare_display_spectrum(spectrum, *, normalize, norm_scalar, composite_active, anchor_band):
    """Turn a (processed or composite) spectrum into the arrays the Model tab plots.

    When ``normalize`` is set the flux is divided by its peak (unless the peak is
    zero); the result is then multiplied by ``norm_scalar``.

    Returns ``(wavelength, flux, display_flux_scale, flux_label)``: plain arrays,
    the combined factor applied to the flux (reused for the component overlays)
    and the flux-axis label.
    """
    wavelength = spectrum.wavelength.value
    flux = spectrum.flux.value

    display_flux_scale = 1.0
    if normalize:
        peak = np.nanmax(flux)
        if peak != 0:
            flux = flux / peak
            display_flux_scale /= peak

    flux = flux * norm_scalar
    display_flux_scale *= norm_scalar

    if normalize:
        flux_label = "Normalized Flux"
    elif composite_active:
        flux_label = f"Flux (anchored: {anchor_band} = 0 mag + \u0394mag)"
    else:
        flux_label = f"Flux ({spectrum.flux.unit})"
    return wavelength, flux, display_flux_scale, flux_label
