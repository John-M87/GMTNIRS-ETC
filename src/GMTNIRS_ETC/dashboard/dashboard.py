from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace

import astropy.units as u
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from GMTNIRS_ETC.dashboard.cache import (
    EXPECTED_ERRORS,
    build_composite,
    compute_etc,
    load_processed_spectrum,
    load_raw_spectrum,
    parse_custom_csv_cached,
)
from GMTNIRS_ETC.dashboard.labels import (
    MSG_ANCHOR_COVERAGE,
    MSG_COMPOSITE_FAILED,
    MSG_EMPTY_SPECTRUM,
    MSG_LOAD_FAILED,
    MSG_UPLOAD_BASE_CSV,
    MSG_WL_RANGE_INVALID,
)
from GMTNIRS_ETC.dashboard.panels.etc_panel import EtcExpanders, render_etc_panel
from GMTNIRS_ETC.dashboard.panels.model_panel import render_model_panel
from GMTNIRS_ETC.dashboard.tabs.common import DashboardContext
from GMTNIRS_ETC.dashboard.tabs.etc_tabs import (
    render_noise_tab,
    render_signal_tab,
    render_slit_tab,
    render_snr_mag_tab,
    render_snr_tab,
    render_telluric_controls,
    render_telluric_tab,
)
from GMTNIRS_ETC.dashboard.tabs.model_tab import DisplaySpectrum, render_model_tab
from GMTNIRS_ETC.dashboard.tabs.readme_tab import render_readme_tab
from GMTNIRS_ETC.models import (
    composite_component_labels,
    prepare_display_spectrum,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Page layout
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Tabs:
    """The dashboard tabs (their order on the page is set in build_page_layout)."""

    snr: DeltaGenerator
    snr_mag: DeltaGenerator
    model: DeltaGenerator
    signal: DeltaGenerator
    noise: DeltaGenerator
    telluric: DeltaGenerator
    slit: DeltaGenerator
    readme: DeltaGenerator


@dataclass(frozen=True)
class PageLayout:
    """Every page-level container, created by build_page_layout in visual order."""

    model_header: DeltaGenerator  # slot in the left box: base-model picker + wavelength row
    postproc_box: DeltaGenerator  # "Post-Processing" expander in the left box
    components_box: DeltaGenerator  # "Additional model components" expander in the left box
    etc_header: DeltaGenerator  # slot in the right box: instrument / bands / reference band
    etc_expanders: EtcExpanders  # magnitude range, telescope & detector, exposure, wavelength grid, PSG telluric, slit throughput
    messages: DeltaGenerator  # page-level errors, warnings and infos, between the control boxes and the tabs
    # Creates the tabs in their reserved slot and returns them. Called only once the
    # page is known to render (after the early st.stop() checks), so a stopped page
    # shows no empty tabs.
    open_tabs: Callable[[], Tabs]


def build_page_layout() -> PageLayout:
    """Create every page-level container in visual order.

    Within a container, elements appear in the order they are created, not the
    order they are filled, so this function fixes the page structure and the
    panels and tabs fill the containers afterwards. Rearranging the page is an
    edit to this function only.
    """
    controls_left, controls_right = st.columns(2)

    model_box = controls_left.container(border=True)
    model_box.subheader("Spectral Model")
    model_header = model_box.container()
    postproc_box = model_box.expander("Post-Processing")
    components_box = model_box.expander("Additional model components")

    etc_box = controls_right.container(border=True)
    etc_box.subheader("ETC (Signal / Noise / SNR)")
    etc_header = etc_box.container()
    expander_row_1 = etc_box.columns(2)
    magnitude = expander_row_1[0].expander("Magnitude range")
    telescope = expander_row_1[1].expander("Telescope & detector")
    expander_row_2 = etc_box.columns(2)
    exposure = expander_row_2[0].expander("Exposure")
    wavelength_grid = expander_row_2[1].expander("Wavelength grid")
    telluric = etc_box.expander("PSG telluric parameters")
    slit = etc_box.expander("Slit throughput")

    messages = st.container()
    tabs_slot = st.container()
    tab_labels = {
        "snr": "SNR",
        "snr_mag": "SNR vs Mag",
        "model": "Model",
        "signal": "Signal",
        "noise": "Noise",
        "telluric": "Telluric",
        "slit": "Slit Throughput",
        "readme": "Readme",
    }

    def open_tabs():
        return Tabs(**dict(zip(tab_labels, tabs_slot.tabs(list(tab_labels.values())), strict=True)))

    return PageLayout(
        model_header=model_header,
        postproc_box=postproc_box,
        components_box=components_box,
        etc_header=etc_header,
        etc_expanders=EtcExpanders(
            magnitude=magnitude,
            telescope=telescope,
            exposure=exposure,
            wavelength_grid=wavelength_grid,
            telluric=telluric,
            slit=slit,
        ),
        messages=messages,
        open_tabs=open_tabs,
    )


def warn_if_missing_anchor_coverage(container, spec, label, band_cfg, anchor_band):
    """Warn when a custom-CSV model does not cover the magnitude reference band.

    Magnitude anchoring (used by composites and the ETC) integrates the spectrum
    over the anchor band's filter curve; a spectrum that does not span the band
    yields NaN or unreliable scaling.
    """
    if not band_cfg:
        return
    try:
        full_spec = parse_custom_csv_cached(spec.csv_bytes, spec.csv_wl_unit)
    except ValueError:
        return  # parse errors are reported at load time
    wl_values = full_spec.wavelength.to_value(u.angstrom)
    band_lo = float(band_cfg["wl_range_lo_um"]) * 1e4
    band_hi = float(band_cfg["wl_range_hi_um"]) * 1e4
    if wl_values.min() > band_lo or wl_values.max() < band_hi:
        container.warning(
            MSG_ANCHOR_COVERAGE.format(
                label=label, wl_min=wl_values.min(), wl_max=wl_values.max(), anchor_band=anchor_band, band_lo=band_lo, band_hi=band_hi
            )
        )


# ---------------------------------------------------------------------------
# Page: layout, control panels, model spectrum
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Gollum Spectrum Explorer", layout="wide")

layout = build_page_layout()
messages = layout.messages
# The ETC panel renders first: the model panel's components use its reference band.
etc_panel = render_etc_panel(layout.etc_header, layout.etc_expanders)
etc_config = etc_panel.config
model_panel = render_model_panel(layout.model_header, layout.postproc_box, layout.components_box, anchor_band=etc_config.anchor_band)
base_model_spec = model_panel.base
extra_components = list(model_panel.components)

if model_panel.wl_lo >= model_panel.wl_hi:
    messages.error(MSG_WL_RANGE_INVALID)
    st.stop()

if base_model_spec.is_custom and base_model_spec.csv_bytes is None:
    messages.info(MSG_UPLOAD_BASE_CSV)
    st.stop()

# Warn early when a custom model cannot cover the magnitude reference band.
anchor_band_cfg = etc_panel.bands_info.get(etc_config.anchor_band)
if base_model_spec.is_custom:
    warn_if_missing_anchor_coverage(messages, base_model_spec, "The custom base model", anchor_band_cfg, etc_config.anchor_band)
for _comp in extra_components:
    if _comp.spec.is_custom:
        warn_if_missing_anchor_coverage(messages, _comp.spec, f"Component {_comp.id}", anchor_band_cfg, etc_config.anchor_band)

# Cache keys for the additional components (the base model's is base_model_spec).
component_specs = tuple((comp.spec, comp.contrast) for comp in extra_components)

try:
    spec = load_raw_spectrum(base_model_spec, model_panel.wl_lo, model_panel.wl_hi)
except EXPECTED_ERRORS as exc:
    messages.error(MSG_LOAD_FAILED.format(exc=exc))
    st.stop()

if spec.flux.value.size == 0:
    messages.error(MSG_EMPTY_SPECTRUM.format(wl_lo=model_panel.wl_lo, wl_hi=model_panel.wl_hi))
    st.stop()

# Post-processing chain (mirrors gollum show_dashboard order). The processed
# spectrum here is reused by the ETC pipeline so the Spectrum tab and the rest
# of the dashboard stay consistent.
processed = load_processed_spectrum(base_model_spec, model_panel.wl_lo, model_panel.wl_hi)

# Composite spectrum: combine the base model with the additional components.
# Each component is anchored in the magnitude reference band (base at delta-mag 0,
# companions at their contrast), so after compositing the flux is in anchored
# zero-point units rather than the raw model units.
composite_active = False
composite_display_components = []
if extra_components:
    try:
        composite, anchored_components = build_composite(
            base_model_spec, component_specs, model_panel.wl_lo, model_panel.wl_hi, etc_config.anchor_band
        )
        composite_display_components = list(zip(composite_component_labels(base_model_spec, extra_components), anchored_components, strict=True))
        processed = composite
        composite_active = True
    except EXPECTED_ERRORS as exc:
        messages.warning(MSG_COMPOSITE_FAILED.format(exc=exc))

wavelength, flux, display_flux_scale, flux_label = prepare_display_spectrum(
    processed,
    normalize=model_panel.normalize,
    norm_scalar=model_panel.norm_scalar,
    composite_active=composite_active,
    anchor_band=etc_config.anchor_band,
)


# ---------------------------------------------------------------------------
# Dashboard tabs
# ---------------------------------------------------------------------------
# Wavelength ranges (in microns) of the selected instrument bands, reused to
# highlight the bands in the Spectrum and Telluric tabs.
selected_band_ranges = {
    bnd: (
        float(etc_panel.bands_info[bnd]["wl_range_lo_um"]),
        float(etc_panel.bands_info[bnd]["wl_range_hi_um"]),
        etc_panel.bands_info[bnd].get("color", "#888888"),
    )
    for bnd in etc_config.bands
}

tabs = layout.open_tabs()


# The Model tab shows the spectrum prepared above.
render_model_tab(
    tabs.model,
    DisplaySpectrum(
        wavelength=wavelength,
        flux=flux,
        flux_label=flux_label,
        display_flux_scale=display_flux_scale,
        band_ranges=selected_band_ranges,
        components=tuple(composite_display_components),
    ),
    model_panel,
)

# The Telluric tab's controls change the ETC computation, so they are drawn first.
include_between_bands = render_telluric_controls(tabs.telluric)

# Run the ETC pipeline once; reuse the result across the Signal/Noise/SNR tabs.
etc_result = None
etc_exception = None
try:
    etc_result = compute_etc(
        replace(etc_config, telluric=replace(etc_config.telluric, include_between_bands=include_between_bands)),
        base_model_spec,
        component_specs,
    )
except Exception as exc:  # reported in every ETC tab; the Model tab keeps working
    etc_exception = exc
    if not isinstance(exc, EXPECTED_ERRORS):
        logger.exception("ETC computation failed")

ctx = DashboardContext(
    instrument_name=etc_panel.instrument_name,
    title_suffix=f"{etc_panel.instrument_name}  |  {base_model_spec.model}  |  {base_model_spec.params_label}",
    # Magnitudes drawn as curves in the per-wavelength plots (display-only down-sampling).
    mags_to_plot=etc_result.magnitude_array[:: max(int(etc_panel.mag_skip), 1)] if etc_result is not None else None,
    slit_info=etc_panel.slit_info,
    slit_params=etc_config.slit,
)
render_signal_tab(tabs.signal, etc_result, etc_exception, ctx)
render_noise_tab(tabs.noise, etc_result, etc_exception, ctx)
render_snr_tab(tabs.snr, etc_result, etc_exception, ctx)
render_snr_mag_tab(tabs.snr_mag, etc_result, etc_exception, ctx)
render_telluric_tab(tabs.telluric, etc_result, etc_exception, ctx)
render_slit_tab(tabs.slit, etc_result, etc_exception, ctx)
render_readme_tab(tabs.readme)
