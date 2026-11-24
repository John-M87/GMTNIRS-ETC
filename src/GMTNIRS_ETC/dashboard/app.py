"""Streamlit entry point of the Gollum Spectrum Explorer / ETC dashboard.

Run with ``streamlit run src/GMTNIRS_ETC/dashboard/app.py``.

The page is built in four stages, with data passed explicitly between them:
``build_page_layout`` creates every page-level container, the panels fill
theirs and return their inputs as dataclasses, the cached functions compute the
spectrum and the ETC result, and the tabs render them.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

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
from GMTNIRS_ETC.dashboard.panels.etc_panel import EtcExpanders, EtcPanel, render_etc_panel
from GMTNIRS_ETC.dashboard.panels.model_panel import ModelPanel, render_model_panel
from GMTNIRS_ETC.dashboard.summary import render_summary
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
from GMTNIRS_ETC.etc_pipeline import reference_config_for_time_solve, solve_total_time
from GMTNIRS_ETC.models import composite_component_labels, prepare_display_spectrum
from GMTNIRS_ETC.photometry_utils import filter_support_um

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

    model_header: DeltaGenerator  # input tab "Target": base-model picker
    reference_band: DeltaGenerator  # input tab "Target": magnitude reference band
    postproc_box: DeltaGenerator  # input tab "Target": "Post-Processing" expander
    components_box: DeltaGenerator  # input tab "Target": "Additional model components" expander
    etc_header: DeltaGenerator  # input tab "Instrument": instrument / bands
    observation: DeltaGenerator  # input tab "Observation": "Calculate" switch (+ target SNR and band), above the Exposure expander
    etc_expanders: EtcExpanders  # magnitude range, exposure, PSG telluric, slit throughput, telescope & detector, wavelength grid
    model_display_box: DeltaGenerator  # input tab "Advanced": model wavelength range + normalise
    messages: DeltaGenerator  # results column: errors, warnings and infos, above the summary
    summary: DeltaGenerator  # results column: run summary and per-band SNR cards, above the plot tabs
    # Creates the plot tabs in their reserved slot and returns them. Called only once the
    # page is known to render (after the early st.stop() checks), so a stopped page shows no empty tabs.
    open_tabs: Callable[[], Tabs]


# Relative widths of the input panel (left) and the results column (right).
INPUT_RESULTS_WIDTHS = (1, 2)


def build_page_layout() -> PageLayout:
    """Create every page-level container in visual order.

    Within a container, elements appear in the order they are created, not the
    order they are filled, so this function fixes the page structure and the
    panels and tabs fill the containers afterwards. Rearranging the page is an
    edit to this function only.

    The page has two columns, like the ESO ETC: every input that changes the
    calculation lives in the input panel on the left, in tabs ordered as a
    user answers the questions (target, instrument, observation, conditions,
    then rarely changed settings); the results column on the right holds the
    messages, the run summary and the plot tabs.
    """
    inputs_col, results_col = st.columns(INPUT_RESULTS_WIDTHS, gap="medium")

    input_panel = inputs_col.container(border=True, key="input_panel")
    target, instrument, observation_tab, conditions, advanced = input_panel.tabs(
        ["Target", "Instrument", "Observation", "Conditions", "Advanced"]
    )

    model_header = target.container()
    reference_band = target.container()
    magnitude = target.expander("Magnitude", expanded=True)
    postproc_box = target.expander("Post-Processing")
    components_box = target.expander("Additional model components")

    etc_header = instrument.container()

    observation = observation_tab.container()
    exposure = observation_tab.expander("Exposure", expanded=True)

    telluric = conditions.expander("PSG telluric parameters", expanded=True)
    slit = conditions.expander("Slit throughput", expanded=True)

    telescope = advanced.expander("Telescope & detector", expanded=True)
    wavelength_grid = advanced.expander("Wavelength grid", expanded=True)
    model_display_box = advanced.expander("Model display range", expanded=True)

    results = results_col.container(key="results_panel")
    messages = results.container()
    summary = results.container()
    tabs_slot = results.container()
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
        reference_band=reference_band,
        postproc_box=postproc_box,
        components_box=components_box,
        etc_header=etc_header,
        observation=observation,
        etc_expanders=EtcExpanders(
            magnitude=magnitude,
            telescope=telescope,
            exposure=exposure,
            wavelength_grid=wavelength_grid,
            telluric=telluric,
            slit=slit,
        ),
        model_display_box=model_display_box,
        messages=messages,
        summary=summary,
        open_tabs=open_tabs,
    )


# ---------------------------------------------------------------------------
# Model spectrum and ETC run
# ---------------------------------------------------------------------------
def _component_cache_keys(model: ModelPanel):
    """``(ModelSpec, contrast)`` pairs of the additional components (cache keys)."""
    return tuple((comp.spec, comp.contrast) for comp in model.components)


def warn_if_missing_anchor_coverage(container, spec, label, anchor_band):
    """Warn when a custom-CSV model does not cover the magnitude reference band's filter.

    Magnitude anchoring (used by composites and the ETC) integrates the spectrum
    over the anchor band's photometric filter, so a spectrum that does not span
    the filter cannot be scaled to the magnitude.
    """
    try:
        filter_lo_um, filter_hi_um = filter_support_um(anchor_band)
        full_spec = parse_custom_csv_cached(spec.csv_bytes, spec.csv_wl_unit)
    except ValueError:
        return  # an unsupported band or a parse error is reported elsewhere
    wl_values = full_spec.wavelength.to_value(u.angstrom)
    band_lo, band_hi = filter_lo_um * 1e4, filter_hi_um * 1e4
    if wl_values.min() > band_lo or wl_values.max() < band_hi:
        container.warning(
            MSG_ANCHOR_COVERAGE.format(
                label=label, wl_min=wl_values.min(), wl_max=wl_values.max(), anchor_band=anchor_band, band_lo=band_lo, band_hi=band_hi
            )
        )


def prepare_model_spectrum(messages: DeltaGenerator, model: ModelPanel, etc: EtcPanel) -> DisplaySpectrum:
    """Validate the model inputs, load the (composite) spectrum and prepare it for display.

    Problems are reported in ``messages``; the ones that leave nothing to show
    stop the script run. A failed composite falls back to the base model.
    """
    base = model.base
    anchor_band = etc.config.anchor_band
    if model.wl_lo >= model.wl_hi:
        messages.error(MSG_WL_RANGE_INVALID)
        st.stop()
    if base.is_custom and base.csv_bytes is None:
        messages.info(MSG_UPLOAD_BASE_CSV)
        st.stop()

    # Warn early when a custom model cannot cover the magnitude reference band.
    if base.is_custom:
        warn_if_missing_anchor_coverage(messages, base, "The custom base model", anchor_band)
    for comp in model.components:
        if comp.spec.is_custom:
            warn_if_missing_anchor_coverage(messages, comp.spec, f"Component {comp.id}", anchor_band)

    try:
        raw = load_raw_spectrum(base, model.wl_lo, model.wl_hi)
    except EXPECTED_ERRORS as exc:
        messages.error(MSG_LOAD_FAILED.format(exc=exc))
        st.stop()
    if raw.flux.value.size == 0:
        messages.error(MSG_EMPTY_SPECTRUM.format(wl_lo=model.wl_lo, wl_hi=model.wl_hi))
        st.stop()

    # The same post-processed spectrum feeds the ETC pipeline (see compute_etc).
    processed = load_processed_spectrum(base, model.wl_lo, model.wl_hi)

    # Composite: each component is anchored in the magnitude reference band (base at
    # delta-mag 0, companions at their contrast), so the composite flux is in anchored
    # zero-point units rather than the raw model units.
    components = ()
    if model.components:
        try:
            composite, anchored = build_composite(base, _component_cache_keys(model), model.wl_lo, model.wl_hi, anchor_band)
            components = tuple(zip(composite_component_labels(base, model.components), anchored, strict=True))
            processed = composite
        except EXPECTED_ERRORS as exc:
            messages.warning(MSG_COMPOSITE_FAILED.format(exc=exc))

    wavelength, flux, display_flux_scale, flux_label = prepare_display_spectrum(
        processed,
        normalize=model.normalize,
        norm_scalar=model.norm_scalar,
        composite_active=bool(components),
        anchor_band=anchor_band,
    )
    # Wavelength ranges (in microns) of the selected bands, highlighted in the plot.
    band_ranges = {
        bnd: (
            float(etc.bands_info[bnd]["wl_range_lo_um"]),
            float(etc.bands_info[bnd]["wl_range_hi_um"]),
            etc.bands_info[bnd].get("color", "#888888"),
        )
        for bnd in etc.config.bands
    }
    return DisplaySpectrum(
        wavelength=wavelength,
        flux=flux,
        flux_label=flux_label,
        display_flux_scale=display_flux_scale,
        band_ranges=band_ranges,
        components=components,
    )


def run_etc_safely(etc: EtcPanel, model: ModelPanel):
    """Run the cached ETC; return ``(result, config, None)`` or ``(None, config, exception)``.

    In the time mode (``etc.time_goal`` set) a single-exposure reference run
    gives the SNR to scale from, the total time is solved, and the ETC is run
    again at that time; the returned config holds the solved time. A failure
    is reported in every ETC tab while the Model tab keeps working; unexpected
    errors are also logged with their traceback.
    """
    config = etc.config
    components = _component_cache_keys(model)
    try:
        if etc.time_goal is not None:
            target_snr, band = etc.time_goal
            reference = compute_etc(reference_config_for_time_solve(config), model.base, components)
            config = solve_total_time(reference, config, target_snr, band)
        return compute_etc(config, model.base, components), config, None
    except Exception as exc:
        if not isinstance(exc, EXPECTED_ERRORS):
            logger.exception("ETC computation failed")
        return None, config, exc


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
def main():
    st.set_page_config(page_title="Gollum Spectrum Explorer", layout="wide")
    layout = build_page_layout()

    # The ETC panel renders first: the model panel's components use its reference band.
    # (Rendering order does not affect placement: the containers already exist.)
    etc = render_etc_panel(layout.etc_header, layout.reference_band, layout.observation, layout.etc_expanders)
    model = render_model_panel(
        layout.model_header,
        layout.postproc_box,
        layout.components_box,
        layout.model_display_box,
        anchor_band=etc.config.anchor_band,
    )
    spectrum = prepare_model_spectrum(layout.messages, model, etc)

    tabs = layout.open_tabs()
    render_model_tab(tabs.model, spectrum, model)

    # The Telluric tab's checkbox changes the ETC computation, so it is drawn before the ETC runs.
    render_telluric_controls(tabs.telluric)
    result, config, error = run_etc_safely(etc, model)
    render_summary(
        layout.summary,
        result,
        config,
        instrument_name=etc.instrument_name,
        model_label=model.base.label,
        n_components=len(model.components),
        time_goal=etc.time_goal,
    )

    ctx = DashboardContext(
        instrument_name=etc.instrument_name,
        title_suffix=f"{etc.instrument_name}  |  {model.base.model}  |  {model.base.params_label}",
        # Magnitudes drawn as curves in the per-wavelength plots (display-only down-sampling).
        mags_to_plot=result.magnitude_array[:: max(etc.mag_skip, 1)] if result is not None else None,
        slit_info=etc.slit_info,
        slit_params=config.slit,
    )
    render_signal_tab(tabs.signal, result, error, ctx)
    render_noise_tab(tabs.noise, result, error, ctx)
    render_snr_tab(tabs.snr, result, error, ctx)
    render_snr_mag_tab(tabs.snr_mag, result, error, ctx)
    render_telluric_tab(tabs.telluric, result, error, ctx)
    render_slit_tab(tabs.slit, result, error, ctx)
    render_readme_tab(tabs.readme)


if __name__ == "__main__":
    main()
