"""ETC (Signal / Noise / SNR) panel: instrument, bands, reference band and the ETC expanders.

The panel only fills the containers it is given (see ``PageLayout``); it never
creates page-level structure. It builds the :class:`EtcConfig` directly from
its widget values and returns it inside an :class:`EtcPanel`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from GMTNIRS_ETC.dashboard.cache import EXPECTED_ERRORS, load_instrument_config, load_instrument_registry
from GMTNIRS_ETC.dashboard.labels import MSG_INSTRUMENT_CONFIG_FAILED
from GMTNIRS_ETC.etc_pipeline import EtcConfig, SlitConfig, TelluricConfig

# Session-state key shared by the two "Apply PSG telluric model" checkboxes (one in
# the PSG expander, one in the Telluric tab). Each checkbox copies its value here in
# an on_change callback and is re-synced from it before it is drawn.
TELLURIC_ENABLED_KEY = "telluric_enabled"

# Default SNR goal for the summary's required-time estimate.
DEFAULT_TARGET_SNR = 100.0


@dataclass(frozen=True)
class EtcExpanders:
    """The ETC panel's expanders, created by the page layout."""

    magnitude: DeltaGenerator  # "Magnitude range"
    telescope: DeltaGenerator  # "Telescope & detector"
    exposure: DeltaGenerator  # "Exposure"
    wavelength_grid: DeltaGenerator  # "Wavelength grid"
    telluric: DeltaGenerator  # "PSG telluric parameters"
    slit: DeltaGenerator  # "Slit throughput"


@dataclass(frozen=True)
class EtcPanel:
    """Every input of the ETC panel."""

    instrument_name: str
    instrument_config: dict
    config: EtcConfig
    mag_skip: int  # display-only down-sampling of the plotted magnitudes
    slit_info: dict | None
    target_snr: float  # SNR goal for the summary's required-time estimate (not an ETC input)

    @property
    def bands_info(self) -> dict:
        """The instrument's per-band configuration, keyed by band name."""
        return self.instrument_config.get("bands_info", {})


def render_etc_panel(
    etc_header: DeltaGenerator,
    reference_band_box: DeltaGenerator,
    target_snr_box: DeltaGenerator,
    expanders: EtcExpanders,
) -> EtcPanel:
    """Render the ETC panel into its containers.

    Instrument and bands go in ``etc_header``, the reference band in
    ``reference_band_box``, the target SNR in ``target_snr_box``, and the rest
    in the expanders.

    Stops the script run (after an error message) if the instrument
    configuration cannot be loaded.
    """
    instruments = load_instrument_registry()
    if not instruments:
        instruments = ["GMTNIRS"]

    instrument = etc_header.selectbox(
        "Instrument",
        options=instruments,
        index=instruments.index("GMTNIRS") if "GMTNIRS" in instruments else 0,
        help="Instrument whose JSON configuration drives the Signal / Noise / SNR tabs.",
    )
    try:
        instrument_config = load_instrument_config(instrument)
    except EXPECTED_ERRORS as exc:
        etc_header.error(MSG_INSTRUMENT_CONFIG_FAILED.format(instrument=instrument, exc=exc))
        st.stop()

    # Widget defaults come from EtcConfig so the dashboard and notebooks share one
    # source of truth (telescope and slit values are resolved from the instrument JSON).
    defaults = EtcConfig(instrument_config=instrument_config)
    available_bands = list(instrument_config.get("bands_info", {}).keys())

    bands = etc_header.multiselect(
        "Bands",
        options=available_bands,
        default=available_bands,
        help="Photometric bands included in the ETC calculation.",
    )
    # The user supplies a magnitude in a single reference band; the whole spectrum is
    # scaled to that band and the other bands follow from the model SED.
    anchor_band = reference_band_box.selectbox(
        "Magnitude reference band",
        options=available_bands,
        index=available_bands.index("K") if "K" in available_bands else 0,
        help=(
            "The single band whose magnitude you provide. The whole spectrum is scaled so "
            "this band matches the magnitude, and the flux in every other band follows from "
            "the model SED."
        ),
    )

    mag_min, mag_max, mag_step, mag_skip = _render_magnitude_range(expanders.magnitude, defaults, anchor_band)
    telescope = _render_telescope(expanders.telescope, defaults)
    exposure_time, total_time, band_exposures = _render_exposure(expanders.exposure, defaults, bands)
    target_snr = target_snr_box.number_input(
        "Target SNR",
        value=DEFAULT_TARGET_SNR,
        min_value=1.0,
        step=10.0,
        help=(
            "The summary cards show how long each band needs to reach this SNR, keeping the "
            "current exposure time. It does not change the ETC calculation."
        ),
    )
    n_wl_points = expanders.wavelength_grid.number_input(
        "Wavelength grid points", value=defaults.n_wl_points, min_value=500, max_value=40000, step=500
    )
    telluric = _render_telluric(expanders.telluric, defaults)
    slit_info = instrument_config.get("slit_info")
    slit = _render_slit(expanders.slit, defaults, slit_info)

    config = EtcConfig(
        instrument_config=instrument_config,
        bands=tuple(bands),
        anchor_band=anchor_band,
        mag_min=float(mag_min),
        mag_max=float(mag_max),
        mag_step=float(mag_step),
        **telescope,
        exposure_time_s=float(exposure_time),
        total_time_s=float(total_time),
        band_exposures=band_exposures,
        n_wl_points=int(n_wl_points),
        telluric=telluric,
        slit=slit,
    )
    return EtcPanel(
        instrument_name=instrument,
        instrument_config=instrument_config,
        config=config,
        mag_skip=int(mag_skip),
        slit_info=slit_info,
        target_snr=float(target_snr),
    )


def _render_magnitude_range(box, defaults, anchor_band):
    """Magnitude sweep of the anchor band and the plot down-sampling."""
    mag_min = box.number_input(f"Min {anchor_band}-band magnitude", value=defaults.mag_min, step=0.25)
    mag_max = box.number_input(f"Max {anchor_band}-band magnitude", value=defaults.mag_max, step=0.25)
    mag_step = box.number_input("Magnitude step", value=defaults.mag_step, min_value=0.1, step=0.1)
    mag_skip = box.number_input(
        "Plot every Nth magnitude",
        value=1,
        min_value=1,
        step=1,
        help="Down-sample the magnitude array when drawing curves (matches the notebook's SKIP_NUM).",
    )
    return mag_min, mag_max, mag_step, mag_skip


def _render_telescope(box, defaults):
    """Telescope and detector inputs, returned as EtcConfig keyword arguments."""
    telescope_temp = box.number_input(
        "Telescope temperature (K)",
        value=defaults.telescope_temp_K,
        step=5.0,
    )
    telescope_area = box.number_input(
        "Telescope area (cm\u00b2)",
        value=defaults.telescope_area_cm2,
        step=1e5,
        format="%.3e",
    )
    etendue = box.number_input(
        "Etendue A\u00b7\u03a9 (sr\u00b7cm\u00b2)",
        value=defaults.etendue_cm2_sr,
        step=1e-9,
        format="%.3e",
    )
    num_pixels = box.number_input("Number of pixels", value=defaults.num_pixels, min_value=1, step=1)
    read_noise = box.number_input("Read noise (e\u207b/pix/exposure)", value=defaults.read_noise_e, min_value=0.0, step=0.5)
    dark_current = box.number_input("Dark current (e\u207b/s)", value=defaults.dark_current_e_per_s, min_value=0.0, step=0.01, format="%.3f")
    return dict(
        telescope_temp_K=float(telescope_temp),
        telescope_area_cm2=float(telescope_area),
        etendue_cm2_sr=float(etendue),
        num_pixels=int(num_pixels),
        read_noise_e=float(read_noise),
        dark_current_e_per_s=float(dark_current),
    )


def _render_exposure(box, defaults, bands):
    """Global exposure settings, plus optional per-band overrides.

    Returns ``(exposure_time, total_time, band_exposures)``; ``band_exposures``
    maps each selected band to ``(exposure_time_s, num_exposures)`` when "Set
    exposure per band" is checked, else it is None.
    """
    exposure_time = box.number_input("Exposure time (s)", value=defaults.exposure_time_s, min_value=1.0, step=10.0)
    total_time = box.number_input(
        "Total integration time (s)",
        value=defaults.total_time_s,
        min_value=1.0,
        step=60.0,
        help="Total on-sky time; the number of exposures is total / exposure time.",
    )
    per_band_exposure = box.checkbox(
        "Set exposure per band",
        value=False,
        help=(
            "Override the exposure time and number of exposures independently "
            "for each spectral band/channel. When unchecked the global values "
            "above apply to every band."
        ),
    )
    if not per_band_exposure:
        return exposure_time, total_time, None

    band_exposures = {}
    default_n_exp = max(int(round(total_time / exposure_time)), 1)
    for bnd in bands:
        exp_cols = box.columns(2)
        band_exp_time = exp_cols[0].number_input(
            f"{bnd} exp. time (s)",
            value=float(exposure_time),
            min_value=1.0,
            step=10.0,
            key=f"exp_time_{bnd}",
        )
        band_n_exp = exp_cols[1].number_input(
            f"{bnd} # exposures",
            value=default_n_exp,
            min_value=1,
            step=1,
            key=f"n_exp_{bnd}",
        )
        band_exposures[bnd] = (float(band_exp_time), int(band_n_exp))
        box.caption(f"{bnd}: total integration = {band_exp_time * band_n_exp:,.0f} s")
    return exposure_time, total_time, band_exposures


def _sync_telluric_from_controls():
    st.session_state[TELLURIC_ENABLED_KEY] = st.session_state["use_telluric_controls"]


def _render_telluric(box, defaults):
    """PSG telluric expander; returns the TelluricConfig."""
    if TELLURIC_ENABLED_KEY not in st.session_state:
        st.session_state[TELLURIC_ENABLED_KEY] = False
    st.session_state["use_telluric_controls"] = st.session_state[TELLURIC_ENABLED_KEY]
    use_telluric = box.checkbox(
        "Apply PSG telluric model",
        key="use_telluric_controls",
        on_change=_sync_telluric_from_controls,
        help="Query the Planetary Spectrum Generator for atmospheric transmittance (requires network access; may be slow).",
    )
    include_between_bands = box.checkbox(
        "Show wavelengths between bands",
        value=False,
        key="telluric_between_bands",
        help=(
            "When checked, the PSG telluric model is also queried for the "
            "wavelengths between the selected bands (extra PSG queries). The "
            "band ranges stay highlighted either way."
        ),
    )
    box.caption("Atmospheric model parameters sent to the Planetary Spectrum Generator when 'Apply PSG telluric model' is enabled.")
    observatory_altitude = box.number_input(
        "Observatory altitude (km)",
        value=defaults.telluric.observatory_altitude_km,
        min_value=0.0,
        max_value=10.0,
        step=0.01,
        format="%.2f",
        help="Altitude of the observatory above sea level (GEOMETRY-OBS-ALTITUDE).",
    )
    zenith_angle = box.number_input(
        "Zenith angle (deg)",
        value=defaults.telluric.zenith_angle_deg,
        min_value=0.0,
        max_value=85.0,
        step=1.0,
        format="%.1f",
        help="Observation zenith angle. Airmass \u2248 sec(zenith angle); 0\u00b0 = airmass 1.",
    )
    box.caption(f"Airmass \u2248 {1.0 / np.cos(np.radians(zenith_angle)):.3f}")
    water_scale = box.number_input(
        "Water-vapor scale",
        value=defaults.telluric.water_scale,
        min_value=0.0,
        max_value=10.0,
        step=0.05,
        format="%.2f",
        help="Multiplicative factor applied to the H\u2082O abundance (precipitable water vapor).",
    )
    surface_temperature = box.number_input(
        "Surface temperature (K)",
        value=defaults.telluric.surface_temperature_K,
        min_value=150.0,
        max_value=350.0,
        step=1.0,
        format="%.1f",
        help="Surface temperature of the atmospheric model (SURFACE-TEMPERATURE).",
    )
    override_pressure = box.checkbox(
        "Override surface pressure",
        value=False,
        help="Enable to override the template's surface pressure; otherwise the template value is kept.",
    )
    surface_pressure = box.number_input(
        "Surface pressure (mbar)",
        value=1013.25,
        min_value=0.0,
        step=10.0,
        format="%.2f",
        disabled=not override_pressure,
        help="Surface pressure in millibar (ATMOSPHERE-PRESSURE). Only used when override is enabled.",
    )
    return TelluricConfig(
        enabled=bool(use_telluric),
        include_between_bands=bool(include_between_bands),
        observatory_altitude_km=float(observatory_altitude),
        zenith_angle_deg=float(zenith_angle),
        water_scale=float(water_scale),
        surface_temperature_K=float(surface_temperature),
        surface_pressure_mbar=(float(surface_pressure) if override_pressure else None),
    )


def _render_slit(box, defaults, slit_info):
    """Slit-throughput expander; returns the SlitConfig.

    When the slit model is off (or the instrument has no ``slit_info``), its
    parameters are left as None and EtcConfig fills them from the instrument.
    """
    if not slit_info:
        box.caption("This instrument's config has no 'slit_info' block; the static 'Slit' row from the throughput sheet is used instead.")
        return SlitConfig(enabled=False, seeing_ref_arcsec=None, seeing_ref_wl_um=None, wavefront_error_nm=None)

    use_slit_model = box.checkbox(
        "Wavelength-dependent slit throughput",
        value=True,
        help=(
            "Replace the static 'Slit' row of the throughput sheet with a "
            "wavelength-dependent slit-loss model (diffraction + seeing or "
            "diffraction x Strehl, depending on the instrument)."
        ),
    )
    slit_mode = slit_info.get("mode", "seeing")
    box.caption(
        f"Mode: **{slit_mode}**  |  slit width: "
        f'{float(slit_info["slit_width_arcsec"]):.3f}"  |  telescope diameter: '
        f"{float(slit_info['telescope_diameter_m']):.1f} m (from the instrument config)"
    )
    if slit_mode == "seeing":
        seeing_ref = box.number_input(
            "Seeing FWHM at reference \u03bb (arcsec)",
            value=defaults.slit.seeing_ref_arcsec,
            min_value=0.1,
            max_value=3.0,
            step=0.05,
            format="%.2f",
            help="Atmospheric seeing at the reference wavelength; scaled as \u03bb^-0.2 (Kolmogorov).",
        )
        seeing_ref_wl = box.number_input(
            "Seeing reference wavelength (\u00b5m)",
            value=defaults.slit.seeing_ref_wl_um,
            min_value=0.3,
            max_value=5.0,
            step=0.1,
            format="%.2f",
        )
        wavefront_error = defaults.slit.wavefront_error_nm
    else:
        wavefront_error = box.number_input(
            "AO wavefront error \u03c3 (nm)",
            value=defaults.slit.wavefront_error_nm,
            min_value=0.0,
            max_value=1000.0,
            step=5.0,
            format="%.0f",
            help="Residual AO wavefront error RMS; sets the Strehl ratio S(\u03bb) = exp(-(2\u03c0\u03c3/\u03bb)\u00b2).",
        )
        seeing_ref = defaults.slit.seeing_ref_arcsec
        seeing_ref_wl = defaults.slit.seeing_ref_wl_um
    return SlitConfig(
        enabled=bool(use_slit_model),
        seeing_ref_arcsec=float(seeing_ref) if use_slit_model else None,
        seeing_ref_wl_um=float(seeing_ref_wl) if use_slit_model else None,
        wavefront_error_nm=float(wavefront_error) if use_slit_model else None,
    )
