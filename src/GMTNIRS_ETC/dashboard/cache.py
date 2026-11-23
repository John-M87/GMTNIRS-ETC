"""Every Streamlit-cached function used by the dashboard.

The wrappers live at module level so each one is defined once and its cache is
shared by every rerun and session. Cached spectra (``st.cache_resource``) are
shared objects: never mutate them. Spinner texts end with an ellipsis written
as a unicode escape.
"""

from __future__ import annotations

import streamlit as st

from GMTNIRS_ETC.etc_pipeline import (
    query_telluric_curve as _query_telluric_curve,
    run_etc,
    telluric_band_specs,
)
from GMTNIRS_ETC.file_handling import (
    load_instrument_config as _load_instrument_config,
    load_instrument_registry as _load_instrument_registry,
    parse_custom_model_csv,
)
from GMTNIRS_ETC.models import MODEL_GRIDS, apply_post_processing, slice_custom_spectrum
from GMTNIRS_ETC.photometry_utils import build_composite_spectrum

# Errors expected from user input or the environment: a malformed or non-overlapping
# CSV, a band the spectrum does not cover, an invalid ETC configuration (ValueError),
# or a missing model file / failed download (OSError). The dashboard reports these
# with a short message; anything else is a bug and is shown with its full traceback.
EXPECTED_ERRORS = (ValueError, OSError)

# The list of instruments and their per-band / telescope parameters are read from
# the instrumental-config registry and the per-instrument JSON files under
# data/instrumental_configs/ (see GMTNIRS_ETC.file_handling).
load_instrument_registry = st.cache_data(show_spinner=False)(_load_instrument_registry)
load_instrument_config = st.cache_data(show_spinner=False)(_load_instrument_config)

query_telluric_curve = st.cache_data(show_spinner="Querying PSG telluric model\u2026")(_query_telluric_curve)


@st.cache_resource(show_spinner="Loading spectrum\u2026")
def load_spectrum(model_name, teff, logg, metallicity, wl_lo, wl_hi, download):
    """Load a grid model spectrum (cached by Streamlit)."""
    return MODEL_GRIDS[model_name].load(teff, logg, metallicity, wl_lo, wl_hi, download)


@st.cache_resource(show_spinner="Parsing custom model CSV\u2026")
def parse_custom_csv_cached(csv_bytes, wl_unit):
    """Parse an uploaded CSV into a PrecomputedSpectrum (cached on file bytes)."""
    return parse_custom_model_csv(csv_bytes, wl_unit)


def load_raw_spectrum(spec, wl_lo_angstrom, wl_hi_angstrom):
    """Load a component's model (grid or custom CSV) over the given Angstrom range.

    Not cached itself: it combines the cached grid loader and CSV parser.
    """
    if spec.is_custom:
        return slice_custom_spectrum(parse_custom_csv_cached(spec.csv_bytes, spec.csv_wl_unit), float(wl_lo_angstrom), float(wl_hi_angstrom))
    return load_spectrum(spec.model, spec.teff, spec.logg, spec.metallicity, wl_lo_angstrom, wl_hi_angstrom, spec.download)


@st.cache_resource(show_spinner="Post-processing spectrum\u2026", max_entries=32)
def load_processed_spectrum(spec, wl_lo_angstrom, wl_hi_angstrom):
    """Load a component and apply its rotational broadening + RV shift (cached).

    The same processing feeds the Model tab and the ETC pipeline, so the two stay
    consistent. The returned spectrum is shared between reruns; do not mutate it.
    """
    raw = load_raw_spectrum(spec, wl_lo_angstrom, wl_hi_angstrom)
    return apply_post_processing(raw, vsini=spec.vsini, u1=spec.u1, u2=spec.u2, rv=spec.rv)


@st.cache_resource(show_spinner="Building composite spectrum\u2026", max_entries=16)
def build_composite(base_spec, component_specs, wl_lo_angstrom, wl_hi_angstrom, anchor_band):
    """Anchor and sum the base and additional components (cached).

    ``component_specs`` is a tuple of ``(ModelSpec, contrast)`` pairs. Returns
    ``(composite, anchored_components)`` as from :func:`build_composite_spectrum`.
    """
    spectra = [load_processed_spectrum(base_spec, wl_lo_angstrom, wl_hi_angstrom)] + [
        load_processed_spectrum(spec, wl_lo_angstrom, wl_hi_angstrom) for spec, _contrast in component_specs
    ]
    contrasts = [0.0] + [contrast for _spec, contrast in component_specs]
    return build_composite_spectrum(spectra, contrasts, anchor_band=anchor_band, return_components=True)


@st.cache_data(show_spinner="Running ETC\u2026", max_entries=8)
def compute_etc(config, base_spec, component_specs):
    """Load the model spectra over the ETC span and run the ETC pipeline (cached).

    The result is cached on the config and model specs, so reruns caused by
    display-only widgets (log scale, overlays, ...) reuse it. The spectra get the
    same post-processing as the Model tab, and the PSG telluric query goes through
    the Streamlit-cached ``query_telluric_curve``.
    """
    # The selected bands plus the anchor band's filter (also validates the config).
    lo_um, hi_um = config.spectrum_span_um
    base = load_processed_spectrum(base_spec, lo_um * 1e4, hi_um * 1e4)
    components = [(load_processed_spectrum(spec, lo_um * 1e4, hi_um * 1e4), contrast) for spec, contrast in component_specs]
    telluric_curve = None
    if config.telluric.enabled:
        telluric_curve = query_telluric_curve(telluric_band_specs(config), config.telluric.psg_params())
    return run_etc(config, base, components, telluric_curve=telluric_curve)
