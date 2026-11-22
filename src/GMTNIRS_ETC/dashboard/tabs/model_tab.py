"""The Model tab: spectrum plot, parameter summary, data table and spectrum CSV export."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from GMTNIRS_ETC.dashboard.panels.model_panel import ModelPanel
from GMTNIRS_ETC.dashboard.tabs.common import csv_download_button, log_scale_toggle, show_chart
from GMTNIRS_ETC.export import spectrum_csv_filename, spectrum_dataframe
from GMTNIRS_ETC.plotting import build_spectrum_figure

_EM_DASH = "\u2014"  # shown for parameters a custom model does not have


@dataclass(frozen=True)
class DisplaySpectrum:
    """The spectrum shown in the Model tab, as prepared by models.prepare_display_spectrum."""

    wavelength: np.ndarray  # Angstrom
    flux: np.ndarray  # normalised and scaled for display
    flux_label: str
    display_flux_scale: float  # factor applied to the flux, reused for the component overlays
    # Selected instrument bands as {band: (lo_um, hi_um, color)}, highlighted in the plot.
    band_ranges: dict
    # (legend label, anchored spectrum) per composite component, base first; empty
    # when the spectrum is the base model alone.
    components: tuple = ()


def render_model_tab(tab, spectrum: DisplaySpectrum, model: ModelPanel):
    """Fill the Model tab. Its display-only widgets rerun only the tab's fragment, not the whole app."""
    with tab:
        _model_tab_fragment(spectrum, model)


@st.fragment
def _model_tab_fragment(spectrum: DisplaySpectrum, model: ModelPanel):
    base = model.base
    show_between_bands = st.checkbox(
        "Show wavelengths between bands",
        value=True,
        key="spectrum_between_bands",
        help=("When unchecked, only the wavelengths inside the selected instrument bands are plotted; the band ranges stay highlighted either way."),
    )
    log_y = log_scale_toggle("spectrum", "flux")

    overlays = []
    if spectrum.components:
        show_components_overlay = st.checkbox(
            "Show individual components",
            value=False,
            key="spectrum_show_components",
            help="Overlay each anchored model component alongside the composite.",
        )
        if show_components_overlay:
            overlays = [(label, comp.wavelength.value, comp.flux.value * spectrum.display_flux_scale) for label, comp in spectrum.components]

    fig = build_spectrum_figure(
        spectrum.wavelength,
        spectrum.flux,
        spectrum.band_ranges,
        trace_name=(
            f"Composite ({len(spectrum.components)} components)"
            if spectrum.components
            else f"{base.params_label}  vsini={base.vsini:.0f}  RV={base.rv:+.0f} km/s"
        ),
        title=f"{base.model}  |  {base.params_label}",
        flux_label=spectrum.flux_label,
        log_y=log_y,
        show_between_bands=show_between_bands,
        components=overlays,
    )
    show_chart(fig, "spectrum_chart")

    # Parameter summary
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Model", base.model)
    col2.metric("Teff", f"{base.teff} K" if base.teff is not None else _EM_DASH)
    col3.metric("log g", f"{base.logg}" if base.logg is not None else _EM_DASH)
    col4.metric("Metallicity", f"{base.metallicity}" if base.metallicity is not None else _EM_DASH)
    col5.metric("v sin i", f"{base.vsini:.0f} km/s")

    col6, col7, col8, col9 = st.columns(4)
    col6.metric("RV", f"{base.rv:+.0f} km/s")
    col7.metric("\u03bb min", f"{model.wl_lo:.1f} \u00c5")
    col8.metric("\u03bb max", f"{model.wl_hi:.1f} \u00c5")
    col9.metric("Scalar", f"{model.norm_scalar:.4f}")

    # Raw data table (expandable)
    with st.expander("View spectrum data table"):
        df_display = pd.DataFrame({"Wavelength (\u00c5)": spectrum.wavelength, spectrum.flux_label: spectrum.flux})
        st.dataframe(df_display, width="stretch")
    csv_download_button(
        lambda: spectrum_dataframe(spectrum.wavelength, spectrum.flux),
        spectrum_csv_filename(base),
        "spectrum_csv",
        label="Download spectrum CSV",
    )
