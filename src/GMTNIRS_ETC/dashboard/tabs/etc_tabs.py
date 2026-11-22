"""The ETC tabs: Signal, Noise, SNR, SNR vs Mag, Telluric and Slit Throughput.

Each public ``render_*_tab(tab, result, error, ctx)`` fills the given tab
container (see ``PageLayout``) through :func:`etc_tab`, which handles a failed
ETC run and missing optional data. The renderers read only their arguments.
"""

from __future__ import annotations

import numpy as np
import streamlit as st

from GMTNIRS_ETC.dashboard.labels import MSG_SLIT_MISSING, MSG_TELLURIC_MISSING
from GMTNIRS_ETC.dashboard.panels.etc_panel import TELLURIC_ENABLED_KEY
from GMTNIRS_ETC.dashboard.tabs.common import csv_download_button, etc_tab, log_scale_toggle, show_chart
from GMTNIRS_ETC.export import (
    noise_dataframe,
    signal_flux_dataframe,
    slit_dataframe,
    snr_dataframe,
    snr_vs_mag_dataframe,
    telluric_dataframe,
)
from GMTNIRS_ETC.plotting import (
    build_etc_figure,
    build_noise_components_figure,
    build_slit_throughput_figure,
    build_snr_vs_mag_figure,
    build_telluric_figure,
)

_ELECTRONS = "e\u207b"


def mag_axis_label(result):
    """Magnitude label used in plot legends and titles, e.g. ``K-mag``."""
    return f"{result.anchor_band}-mag"


def per_wavelength_figure(result, ctx, values, ylabel, quantity, log_y):
    """Figure of an ``(n_mags, n_wl)`` ETC quantity vs wavelength, one curve per plotted magnitude."""
    return build_etc_figure(
        result.wl_grid_um,
        values,
        result.magnitude_array,
        ctx.mags_to_plot,
        result.band_info_dict,
        ylabel,
        f"{quantity} vs Wavelength  |  {ctx.title_suffix}",
        mag_label=mag_axis_label(result),
        log_y=log_y,
    )


# ---------------------------------------------------------------------------
# Signal
# ---------------------------------------------------------------------------
def render_signal_tab(tab, result, error, ctx):
    etc_tab(tab, _signal_body, result, error, ctx)


def _signal_body(result, ctx):
    log_y = log_scale_toggle("signal", "signal")
    show_chart(per_wavelength_figure(result, ctx, result.signal, f"Signal ({_ELECTRONS})", "Signal", log_y), "signal_chart")
    if not result.telluric_applied:
        st.caption("Telluric model not applied (enable it in the ETC sidebar section).")
    csv_download_button(
        lambda: signal_flux_dataframe(result),
        f"{ctx.instrument_name}_signal_flux_vs_wavelength.csv",
        "signal_csv",
        label="Download signal + flux CSV",
    )


# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------
def render_noise_tab(tab, result, error, ctx):
    etc_tab(tab, _noise_body, result, error, ctx)


def _noise_body(result, ctx):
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
                f"Noise components @ {mag_axis_label(result)} = {mag_array[mag_idx]:.2f}  |  {ctx.title_suffix}",
                log_y=log_y,
            ),
            "noise_components_chart",
        )
    else:
        show_chart(per_wavelength_figure(result, ctx, result.noise, f"Noise ({_ELECTRONS})", "Noise", log_y), "noise_chart")
    csv_download_button(
        lambda: noise_dataframe(result),
        f"{ctx.instrument_name}_noise_vs_wavelength.csv",
        "noise_csv",
        label="Download noise CSV (total + components)",
    )


# ---------------------------------------------------------------------------
# SNR and SNR vs magnitude
# ---------------------------------------------------------------------------
def render_snr_tab(tab, result, error, ctx):
    etc_tab(tab, _snr_body, result, error, ctx)


def _snr_body(result, ctx):
    log_y = log_scale_toggle("snr", "SNR")
    show_chart(per_wavelength_figure(result, ctx, result.snr, "SNR", "SNR", log_y), "snr_chart")
    csv_download_button(
        lambda: snr_dataframe(result),
        f"{ctx.instrument_name}_snr_vs_wavelength.csv",
        "snr_csv",
        label="Download SNR CSV",
    )


def render_snr_mag_tab(tab, result, error, ctx):
    etc_tab(tab, _snr_mag_body, result, error, ctx)


def _snr_mag_body(result, ctx):
    log_y = log_scale_toggle("snr_mag", "SNR", default=True)
    show_chart(
        build_snr_vs_mag_figure(
            result.magnitude_array,
            result.snr_per_band,
            result.band_info_dict,
            f"SNR vs Magnitude  |  {ctx.title_suffix}",
            mag_label=mag_axis_label(result),
            log_y=log_y,
        ),
        "snr_mag_chart",
    )
    st.caption("Per-band SNR is the median of the per-wavelength SNR within each band's range.")
    csv_download_button(
        lambda: snr_vs_mag_dataframe(result),
        f"{ctx.instrument_name}_snr_vs_magnitude.csv",
        "snr_mag_csv",
        label="Download SNR vs magnitude CSV",
    )


# ---------------------------------------------------------------------------
# Telluric
# ---------------------------------------------------------------------------
def _sync_telluric_from_tab():
    st.session_state[TELLURIC_ENABLED_KEY] = st.session_state["use_telluric_tab"]


def render_telluric_controls(tab):
    """Draw the Telluric tab's two controls; return whether to query between the bands.

    These change the ETC computation, so they are drawn before the ETC runs
    (the tab's chart is drawn afterwards by :func:`render_telluric_tab`). The
    "Apply PSG telluric model" checkbox is synced with the one in the PSG
    expander through session state.
    """
    st.session_state["use_telluric_tab"] = st.session_state[TELLURIC_ENABLED_KEY]
    tab.checkbox(
        "Apply PSG telluric model",
        key="use_telluric_tab",
        on_change=_sync_telluric_from_tab,
        help=("Enable/disable the PSG telluric model. Synced with the 'Apply PSG telluric model' toggle in the ETC controls."),
    )
    show_between_bands = tab.checkbox(
        "Show wavelengths between bands",
        value=False,
        key="telluric_between_bands",
        help=(
            "When checked, the PSG telluric model is also queried for the "
            "wavelengths between the selected bands (extra PSG queries). The "
            "band ranges stay highlighted either way."
        ),
    )
    return bool(show_between_bands)


def render_telluric_tab(tab, result, error, ctx):
    etc_tab(tab, _telluric_body, result, error, ctx, requires="telluric_wave_um", missing_message=MSG_TELLURIC_MISSING)


def _telluric_body(result, ctx):
    log_y = log_scale_toggle("telluric", "transmittance")
    show_chart(
        build_telluric_figure(
            result.telluric_wave_um,
            result.telluric_trans,
            result.band_info_dict,
            f"PSG Telluric Transmittance  |  {ctx.instrument_name}",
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
        f"{ctx.instrument_name}_telluric_transmittance.csv",
        "telluric_csv",
        label="Download telluric CSV",
    )


# ---------------------------------------------------------------------------
# Slit throughput
# ---------------------------------------------------------------------------
def render_slit_tab(tab, result, error, ctx):
    etc_tab(tab, _slit_body, result, error, ctx, requires="slit_result", missing_message=MSG_SLIT_MISSING)


def _slit_body(result, ctx):
    slit_info = ctx.slit_info
    slit_mode_label = slit_info.get("mode", "seeing") if slit_info else "?"
    log_y = log_scale_toggle("slit", "throughput")
    show_chart(
        build_slit_throughput_figure(
            result.wl_grid_um,
            result.slit_result,
            result.band_info_dict,
            f"Slit Throughput ({slit_mode_label} mode)  |  {ctx.instrument_name}",
            log_y=log_y,
        ),
        "slit_chart",
    )
    if slit_info:
        if slit_mode_label == "diffraction":
            st.caption(
                f"Slit width {float(slit_info['slit_width_arcsec']) * 1e3:.0f} mas, "
                f"telescope diameter {float(slit_info['telescope_diameter_m']):.1f} m, "
                f"AO wavefront error \u03c3 = {ctx.slit_params.wavefront_error_nm:.0f} nm. "
                "Transmission = 1 - exp(-(\u03b8_slit/\u03b8_diff)\u00b2), multiplied by the "
                "Strehl ratio S(\u03bb) = exp(-(2\u03c0\u03c3/\u03bb)\u00b2)."
            )
        else:
            st.caption(
                f'Slit width {float(slit_info["slit_width_arcsec"]):.2f}", '
                f"telescope diameter {float(slit_info['telescope_diameter_m']):.1f} m, "
                f'seeing {ctx.slit_params.seeing_ref_arcsec:.2f}" at {ctx.slit_params.seeing_ref_wl_um:.2f} \u00b5m (scaled as \u03bb^-0.2). '
                "Transmission = 1 - exp(-(\u03b8_slit/\u03b8_tot)\u00b2) with "
                "\u03b8_tot = \u221a(\u03b8_seeing\u00b2 + \u03b8_diff\u00b2)."
            )
    csv_download_button(
        lambda: slit_dataframe(result),
        f"{ctx.instrument_name}_slit_throughput.csv",
        "slit_csv",
        label="Download slit throughput CSV",
    )
