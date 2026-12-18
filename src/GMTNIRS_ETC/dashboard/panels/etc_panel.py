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

# The two calculation directions offered by the "Calculate" switch.
MODE_SNR = "SNR for a given time"
MODE_TIME = "Time for a target SNR"

# Default SNR goal of the time mode.
DEFAULT_TARGET_SNR = 100.0


def _copy_state(source, target):
    st.session_state[target] = st.session_state[source]


def _sticky(name, default):
    """Session-state keys ``(widget_key, store_key)`` of an input that keeps its value while hidden.

    Streamlit drops a widget's state in a run where the widget is not drawn (or
    is drawn with a different label). The value is therefore kept under a
    separate store key: an on_change callback copies the widget into the store,
    and the store is copied back into the widget before it is drawn.
    """
    widget_key, store_key = f"{name}_input", f"{name}_value"
    if store_key not in st.session_state:
        st.session_state[store_key] = default
    st.session_state[widget_key] = st.session_state[store_key]
    return widget_key, store_key


def _sticky_number_input(box, label, name, default, **kwargs):
    """A number input whose value survives the mode switch (see :func:`_sticky`)."""
    widget_key, store_key = _sticky(name, default)
    return box.number_input(label, key=widget_key, on_change=_copy_state, args=(widget_key, store_key), **kwargs)


@dataclass(frozen=True)
class EtcExpanders:
    """The ETC panel's expanders, created by the page layout."""

    magnitude: DeltaGenerator  # "Magnitude"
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
    # Time mode ("Time for a target SNR"): (target SNR, band where it must be reached).
    # None in the SNR mode, where config.total_time_s is the user's total time.
    time_goal: tuple[float, str] | None

    @property
    def bands_info(self) -> dict:
        """The instrument's per-band configuration, keyed by band name."""
        return self.instrument_config.get("bands_info", {})


def render_etc_panel(
    etc_header: DeltaGenerator,
    reference_band_box: DeltaGenerator,
    observation_box: DeltaGenerator,
    expanders: EtcExpanders,
) -> EtcPanel:
    """Render the ETC panel into its containers.

    Instrument and bands go in ``etc_header``, the reference band in
    ``reference_band_box``, the "Calculate" switch (and, in the time mode, the
    target SNR and its band) in ``observation_box``, and the rest in the
    expanders.

    The switch picks the calculation direction. In the SNR mode the user sets
    the total time and a magnitude range. In the time mode the user sets a
    target SNR, the band where it must be reached and a single magnitude; the
    total time is solved by the caller (see ``EtcPanel.time_goal``).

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

    solve_for_time, time_goal = _render_calculation_mode(observation_box, bands, anchor_band)
    mag_min, mag_max, mag_step, mag_skip = _render_magnitude(expanders.magnitude, defaults, anchor_band, solve_for_time)
    telescope = _render_telescope(expanders.telescope, defaults)
    exposure_time, total_time, band_exposures = _render_exposure(expanders.exposure, defaults, bands, solve_for_time)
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
        time_goal=time_goal,
    )


def _render_calculation_mode(box, bands, anchor_band):
    """The "Calculate" switch, plus the target SNR and its band in the time mode.

    Returns ``(solve_for_time, time_goal)`` with ``time_goal = (target_snr, band)``
    in the time mode and None in the SNR mode.
    """
    mode = box.radio(
        "Calculate",
        options=[MODE_SNR, MODE_TIME],
        key="calc_mode",
        help=("SNR for a given time: set the total time and get the SNR. Time for a target SNR: set the SNR you need and get the total time."),
    )
    if mode != MODE_TIME:
        return False, None

    target_snr = _sticky_number_input(
        box,
        "Target SNR",
        "target_snr",
        DEFAULT_TARGET_SNR,
        min_value=1.0,
        step=10.0,
        help="Median SNR per resolution element to reach in the band below.",
    )
    if not bands:
        return True, (float(target_snr), anchor_band)
    default_band = anchor_band if anchor_band in bands else bands[0]
    widget_key, store_key = _sticky("target_band", default_band)
    if st.session_state[store_key] not in bands:
        st.session_state[store_key] = st.session_state[widget_key] = default_band
    target_band = box.selectbox(
        "Reach it in band",
        options=bands,
        key=widget_key,
        on_change=_copy_state,
        args=(widget_key, store_key),
        help="All bands are observed for the solved time; this band sets how long that is.",
    )
    return True, (float(target_snr), target_band)


def _render_magnitude(box, defaults, anchor_band, solve_for_time):
    """The anchor-band magnitude: a sweep (SNR mode) or a single value (time mode).

    Returns ``(mag_min, mag_max, mag_step, mag_skip)``. The values survive
    switching modes; the time mode's magnitude is the sweep's minimum.
    """
    if solve_for_time:
        magnitude = _sticky_number_input(box, f"{anchor_band}-band magnitude", "mag_min", defaults.mag_min, step=0.25)
        # Keep the hidden sweep valid for when the user switches back.
        _widget_key, max_store = _sticky("mag_max", defaults.mag_max)
        st.session_state[max_store] = max(st.session_state[max_store], magnitude)
        return magnitude, magnitude, defaults.mag_step, 1

    mag_min = _sticky_number_input(box, f"Min {anchor_band}-band magnitude", "mag_min", defaults.mag_min, step=0.25)
    mag_max = _sticky_number_input(box, f"Max {anchor_band}-band magnitude", "mag_max", defaults.mag_max, step=0.25)
    mag_step = _sticky_number_input(box, "Magnitude step", "mag_step", defaults.mag_step, min_value=0.1, step=0.1)
    mag_skip = _sticky_number_input(
        box,
        "Plot every Nth magnitude",
        "mag_skip",
        1,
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


def _render_exposure(box, defaults, bands, solve_for_time):
    """Global exposure settings, plus optional per-band overrides.

    Returns ``(exposure_time, total_time, band_exposures)``; ``band_exposures``
    maps each selected band to ``(exposure_time_s, num_exposures)`` when "Set
    exposure per band" is checked, else it is None. In the time mode the total
    time and the per-band overrides are disabled (the total time is solved), and
    ``band_exposures`` is None.
    """
    exposure_time = box.number_input("Exposure time (s)", value=defaults.exposure_time_s, min_value=1.0, step=10.0)
    total_time = box.number_input(
        "Total integration time (s)",
        value=defaults.total_time_s,
        min_value=1.0,
        step=60.0,
        disabled=solve_for_time,
        help=(
            "Solved from the target SNR in the time mode."
            if solve_for_time
            else "Total on-sky time; the number of exposures is total / exposure time."
        ),
    )
    per_band_exposure = box.checkbox(
        "Set exposure per band",
        value=False,
        disabled=solve_for_time,
        help=(
            "Override the exposure time and number of exposures independently "
            "for each spectral band/channel. When unchecked the global values "
            "above apply to every band. Not used in the time mode, where one "
            "solved time applies to every band."
        ),
    )
    if solve_for_time or not per_band_exposure:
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
        "Height above observatory (km)",
        value=defaults.telluric.observatory_altitude_km,
        min_value=0.0,
        max_value=10.0,
        step=0.01,
        format="%.2f",
        help=(
            "Height of the telescope above the observatory site (GEOMETRY-OBS-ALTITUDE). Each instrument uses a PSG "
            "atmosphere that starts at its observatory's altitude above sea level, so 0 places the telescope at the site."
        ),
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
