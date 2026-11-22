from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace

import astropy.units as u
import numpy as np
import pandas as pd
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
from GMTNIRS_ETC.dashboard.panels.etc_panel import TELLURIC_ENABLED_KEY, EtcExpanders, render_etc_panel
from GMTNIRS_ETC.dashboard.panels.model_panel import render_model_panel
from GMTNIRS_ETC.export import (
    noise_dataframe,
    signal_flux_dataframe,
    slit_dataframe,
    snr_dataframe,
    snr_vs_mag_dataframe,
    spectrum_csv_filename,
    spectrum_dataframe,
    telluric_dataframe,
)
from GMTNIRS_ETC.models import (
    composite_component_labels,
    prepare_display_spectrum,
)
from GMTNIRS_ETC.plotting import (
    build_etc_figure,
    build_noise_components_figure,
    build_slit_throughput_figure,
    build_snr_vs_mag_figure,
    build_spectrum_figure,
    build_telluric_figure,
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


# ---------------------------------------------------------------------------
# Tab helpers (CSV export, log-scale toggle, charts)
# ---------------------------------------------------------------------------
def log_scale_toggle(name, axis, default=False):
    """The per-tab "Log scale (y-axis)" checkbox (session-state key <name>_log_y)."""
    return st.checkbox(
        "Log scale (y-axis)",
        value=default,
        key=f"{name}_log_y",
        help=f"Plot the {axis} axis on a logarithmic scale.",
    )


def show_chart(fig, key):
    """Render a Plotly figure at full width."""
    st.plotly_chart(fig, width="stretch", key=key)


def csv_download_button(make_df, filename, key, label="Download CSV"):
    """Render a download button that exports ``make_df()`` as a CSV file.

    ``make_df`` is a zero-argument callable returning a DataFrame. Streamlit only
    calls it when the button is clicked, so large exports are not rebuilt on
    every rerun.
    """
    st.download_button(
        label,
        lambda: make_df().to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=key,
    )


@st.fragment
def render_model_tab():
    """Model tab: spectrum plot, summary and export. Display-only widgets here rerun just this fragment, not the whole app."""
    show_between_bands_spectrum = st.checkbox(
        "Show wavelengths between bands",
        value=True,
        key="spectrum_between_bands",
        help=("When unchecked, only the wavelengths inside the selected instrument bands are plotted; the band ranges stay highlighted either way."),
    )

    spectrum_log_y = log_scale_toggle("spectrum", "flux")

    overlays = []
    if composite_active and composite_display_components:
        show_components_overlay = st.checkbox(
            "Show individual components",
            value=False,
            key="spectrum_show_components",
            help="Overlay each anchored model component alongside the composite.",
        )
        if show_components_overlay:
            overlays = [(label, comp.wavelength.value, comp.flux.value * display_flux_scale) for label, comp in composite_display_components]

    fig = build_spectrum_figure(
        wavelength,
        flux,
        selected_band_ranges,
        trace_name=(
            f"Composite ({1 + len(extra_components)} components)"
            if composite_active
            else f"{base_model_spec.params_label}  vsini={base_model_spec.vsini:.0f}  RV={base_model_spec.rv:+.0f} km/s"
        ),
        title=f"{base_model_spec.model}  |  {base_model_spec.params_label}",
        flux_label=flux_label,
        log_y=spectrum_log_y,
        show_between_bands=show_between_bands_spectrum,
        components=overlays,
    )
    show_chart(fig, "spectrum_chart")

    # Parameter summary
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Model", base_model_spec.model)
    col2.metric("Teff", f"{base_model_spec.teff} K" if base_model_spec.teff is not None else "\u2014")
    col3.metric("log g", f"{base_model_spec.logg}" if base_model_spec.logg is not None else "\u2014")
    col4.metric("Metallicity", f"{base_model_spec.metallicity}" if base_model_spec.metallicity is not None else "\u2014")
    col5.metric("v sin i", f"{base_model_spec.vsini:.0f} km/s")

    col6, col7, col8, col9 = st.columns(4)
    col6.metric("RV", f"{base_model_spec.rv:+.0f} km/s")
    col7.metric("\u03bb min", f"{model_panel.wl_lo:.1f} \u00c5")
    col8.metric("\u03bb max", f"{model_panel.wl_hi:.1f} \u00c5")
    col9.metric("Scalar", f"{model_panel.norm_scalar:.4f}")

    # Raw data table (expandable)
    with st.expander("View spectrum data table"):
        df_display = pd.DataFrame({"Wavelength (Å)": wavelength, flux_label: flux})
        st.dataframe(df_display, width="stretch")
    csv_download_button(
        lambda: spectrum_dataframe(wavelength, flux),
        spectrum_csv_filename(base_model_spec),
        "spectrum_csv",
        label="Download spectrum CSV",
    )


with tabs.model:
    render_model_tab()


def _sync_telluric_from_tab():
    st.session_state[TELLURIC_ENABLED_KEY] = st.session_state["use_telluric_tab"]


# The telluric "between bands" toggle lives in the Telluric tab but must be read
# before the ETC pipeline runs so it can drive the PSG query.
with tabs.telluric:
    st.session_state["use_telluric_tab"] = st.session_state[TELLURIC_ENABLED_KEY]
    st.checkbox(
        "Apply PSG telluric model",
        key="use_telluric_tab",
        on_change=_sync_telluric_from_tab,
        help=("Enable/disable the PSG telluric model. Synced with the 'Apply PSG telluric model' toggle in the ETC controls."),
    )
    show_between_bands_telluric = st.checkbox(
        "Show wavelengths between bands",
        value=False,
        key="telluric_between_bands",
        help=(
            "When checked, the PSG telluric model is also queried for the "
            "wavelengths between the selected bands (extra PSG queries). The "
            "band ranges stay highlighted either way."
        ),
    )

# Run the ETC pipeline once; reuse the result across the Signal/Noise/SNR tabs.
etc_result = None
etc_exception = None
try:
    etc_result = compute_etc(
        replace(etc_config, telluric=replace(etc_config.telluric, include_between_bands=bool(show_between_bands_telluric))),
        base_model_spec,
        component_specs,
    )
except Exception as exc:  # reported in every ETC tab; the Model tab keeps working
    etc_exception = exc
    if not isinstance(exc, EXPECTED_ERRORS):
        logger.exception("ETC computation failed")


def show_etc_error():
    """Report a failed ETC run: a short message for expected errors, else the traceback."""
    if isinstance(etc_exception, EXPECTED_ERRORS):
        st.error(f"Could not compute ETC quantities: {etc_exception}")
    else:
        st.error("Unexpected error while computing ETC quantities (details below).")
        st.exception(etc_exception)


# Magnitudes drawn as curves in the per-wavelength plots (display-only down-sampling).
etc_mags_to_plot = etc_result.magnitude_array[:: max(int(etc_panel.mag_skip), 1)] if etc_result is not None else None

etc_title_suffix = f"{etc_panel.instrument_name}  |  {base_model_spec.model}  |  {base_model_spec.params_label}"


# ---------------------------------------------------------------------------
# ETC tab helpers
# ---------------------------------------------------------------------------
def etc_tab(tab, *, requires=None, missing_message=""):
    """Decorator that renders ``body(result)`` in ``tab`` as a Streamlit fragment.

    It handles what every ETC tab shares: if the ETC run failed, the error is
    shown instead of the body; if ``requires`` names an :class:`EtcResult`
    attribute that is ``None`` (optional data such as the telluric curve or the
    slit model), ``missing_message`` is shown with ``st.info``. Widgets inside
    the body rerun only this fragment, not the whole app.
    """

    def decorator(body):
        def fragment():
            if etc_result is None:
                show_etc_error()
            elif requires is not None and getattr(etc_result, requires) is None:
                st.info(missing_message)
            else:
                body(etc_result)

        # A distinct name per tab keeps each fragment's identity unambiguous.
        fragment.__name__ = fragment.__qualname__ = f"{body.__name__}_fragment"
        with tab:
            st.fragment(fragment)()
        return body

    return decorator


def mag_axis_label(result):
    """Magnitude label used in plot legends and titles, e.g. ``K-mag``."""
    return f"{result.anchor_band}-mag"


def per_wavelength_figure(result, values, ylabel, quantity, log_y):
    """Figure of an ``(n_mags, n_wl)`` ETC quantity vs wavelength, one curve per plotted magnitude."""
    return build_etc_figure(
        result.wl_grid_um,
        values,
        result.magnitude_array,
        etc_mags_to_plot,
        result.band_info_dict,
        ylabel,
        f"{quantity} vs Wavelength  |  {etc_title_suffix}",
        mag_label=mag_axis_label(result),
        log_y=log_y,
    )


# ---------------------------------------------------------------------------
# ETC tabs
# ---------------------------------------------------------------------------
@etc_tab(tabs.signal)
def render_signal_tab(result):
    log_y = log_scale_toggle("signal", "signal")
    show_chart(per_wavelength_figure(result, result.signal, "Signal (e⁻)", "Signal", log_y), "signal_chart")
    if not result.telluric_applied:
        st.caption("Telluric model not applied (enable it in the ETC sidebar section).")

    csv_download_button(
        lambda: signal_flux_dataframe(result),
        f"{etc_panel.instrument_name}_signal_flux_vs_wavelength.csv",
        "signal_csv",
        label="Download signal + flux CSV",
    )


@etc_tab(tabs.noise)
def render_noise_tab(result):
    log_y = log_scale_toggle("noise", "noise")
    show_components = st.checkbox(
        "Show individual noise components",
        value=False,
        key="noise_components_toggle",
        help="Overlay shot, background, read, and dark-current noise alongside the total noise for a single magnitude.",
    )
    if show_components:
        mag_array = result.magnitude_array
        sel_mag = st.selectbox(
            "Magnitude for component breakdown",
            options=list(mag_array),
            index=0,
            format_func=lambda m: f"{m:.2f}",
            key="noise_components_mag",
            help="Shot noise depends on magnitude; read, dark-current, and background noise do not.",
        )
        mag_idx = int(np.argmin(np.abs(mag_array - sel_mag)))
        show_chart(
            build_noise_components_figure(
                result.wl_grid_um,
                result.noise[mag_idx],
                {name: arr[mag_idx] for name, arr in result.noise_components.items()},
                result.band_info_dict,
                f"Noise components @ {mag_axis_label(result)} = {mag_array[mag_idx]:.2f}  |  {etc_title_suffix}",
                log_y=log_y,
            ),
            "noise_components_chart",
        )
    else:
        show_chart(per_wavelength_figure(result, result.noise, "Noise (e⁻)", "Noise", log_y), "noise_chart")

    csv_download_button(
        lambda: noise_dataframe(result),
        f"{etc_panel.instrument_name}_noise_vs_wavelength.csv",
        "noise_csv",
        label="Download noise CSV (total + components)",
    )


@etc_tab(tabs.snr)
def render_snr_tab(result):
    log_y = log_scale_toggle("snr", "SNR")
    show_chart(per_wavelength_figure(result, result.snr, "SNR", "SNR", log_y), "snr_chart")
    csv_download_button(
        lambda: snr_dataframe(result),
        f"{etc_panel.instrument_name}_snr_vs_wavelength.csv",
        "snr_csv",
        label="Download SNR CSV",
    )


@etc_tab(tabs.snr_mag)
def render_snr_mag_tab(result):
    log_y = log_scale_toggle("snr_mag", "SNR", default=True)
    show_chart(
        build_snr_vs_mag_figure(
            result.magnitude_array,
            result.snr_per_band,
            result.band_info_dict,
            f"SNR vs Magnitude  |  {etc_title_suffix}",
            mag_label=mag_axis_label(result),
            log_y=log_y,
        ),
        "snr_mag_chart",
    )
    st.caption("Per-band SNR is the median of the per-wavelength SNR within each band's range.")
    csv_download_button(
        lambda: snr_vs_mag_dataframe(result),
        f"{etc_panel.instrument_name}_snr_vs_magnitude.csv",
        "snr_mag_csv",
        label="Download SNR vs magnitude CSV",
    )


@etc_tab(
    tabs.telluric,
    requires="telluric_wave_um",
    missing_message=(
        "Enable 'Apply PSG telluric model' in the ETC controls to query and display the telluric transmittance (requires a running PSG container)."
    ),
)
def render_telluric_tab(result):
    log_y = log_scale_toggle("telluric", "transmittance")
    show_chart(
        build_telluric_figure(
            result.telluric_wave_um,
            result.telluric_trans,
            result.band_info_dict,
            f"PSG Telluric Transmittance  |  {etc_panel.instrument_name}",
            log_y=log_y,
        ),
        "telluric_chart",
    )
    st.caption(
        "Total atmospheric transmittance from the Planetary Spectrum Generator. "
        "Enable 'Show wavelengths between bands' above to also query the gaps "
        "between bands."
    )
    csv_download_button(
        lambda: telluric_dataframe(result),
        f"{etc_panel.instrument_name}_telluric_transmittance.csv",
        "telluric_csv",
        label="Download telluric CSV",
    )


@etc_tab(
    tabs.slit,
    requires="slit_result",
    missing_message=(
        "Wavelength-dependent slit throughput is disabled (or this instrument "
        "has no 'slit_info' config); the static 'Slit' row from the throughput "
        "sheet is being used. Enable it in the 'Slit throughput' ETC expander."
    ),
)
def render_slit_tab(result):
    slit_mode_label = etc_panel.slit_info.get("mode", "seeing") if etc_panel.slit_info else "?"
    log_y = log_scale_toggle("slit", "throughput")
    show_chart(
        build_slit_throughput_figure(
            result.wl_grid_um,
            result.slit_result,
            result.band_info_dict,
            f"Slit Throughput ({slit_mode_label} mode)  |  {etc_panel.instrument_name}",
            log_y=log_y,
        ),
        "slit_chart",
    )
    if etc_panel.slit_info:
        if slit_mode_label == "diffraction":
            st.caption(
                f"Slit width {float(etc_panel.slit_info['slit_width_arcsec']) * 1e3:.0f} mas, "
                f"telescope diameter {float(etc_panel.slit_info['telescope_diameter_m']):.1f} m, "
                f"AO wavefront error \u03c3 = {etc_config.slit.wavefront_error_nm:.0f} nm. "
                "Transmission = 1 - exp(-(θ_slit/θ_diff)²), multiplied by the "
                "Strehl ratio S(λ) = exp(-(2πσ/λ)²)."
            )
        else:
            st.caption(
                f'Slit width {float(etc_panel.slit_info["slit_width_arcsec"]):.2f}", '
                f"telescope diameter {float(etc_panel.slit_info['telescope_diameter_m']):.1f} m, "
                f'seeing {etc_config.slit.seeing_ref_arcsec:.2f}" at {etc_config.slit.seeing_ref_wl_um:.2f} \u00b5m (scaled as \u03bb^-0.2). '
                "Transmission = 1 - exp(-(θ_slit/θ_tot)²) with "
                "θ_tot = √(θ_seeing² + θ_diff²)."
            )
    csv_download_button(
        lambda: slit_dataframe(result),
        f"{etc_panel.instrument_name}_slit_throughput.csv",
        "slit_csv",
        label="Download slit throughput CSV",
    )


with tabs.readme:
    st.markdown(
        """
    ## Readme
    This ETC (Exposure Time Calculator) allows you to simulate the expected signal, noise, and SNR for a given astronomical observation setup.
    - **SNR Tab:** Displays the signal-to-noise ratio across the wavelength range.
    - **SNR vs Mag Tab:** Displays the per-band signal-to-noise ratio as a function of magnitude.
    - **Spectrum Tab:** Displays the synthetic spectrum based on the selected model and parameters. Toggle 'Show wavelengths between bands' to restrict the plot to the selected instrument bands.
    - **Signal Tab:** Shows the expected signal in electrons as a function of wavelength.
    - **Noise Tab:** Shows the total noise, including read noise, dark current, and background noise.
    - **Telluric Tab:** Displays the PSG atmospheric transmittance model (enable 'Apply PSG telluric model' in the ETC controls). Toggle 'Show wavelengths between bands' to also query the gaps between bands.
    - **Slit Throughput Tab:** Displays the wavelength-dependent slit throughput model (diffraction + seeing for natural-seeing instruments; diffraction x Strehl for AO-fed instruments) applied in place of the static 'Slit' row of the throughput sheet.
    - **Readme Tab:** Provides this information.

    Each plot tab has a 'Download ... CSV' button that exports the plotted data
    (e.g. predicted flux, signal, noise components, SNR) as a CSV table.
    """
    )
