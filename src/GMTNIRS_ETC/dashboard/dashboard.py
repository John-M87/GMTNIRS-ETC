from __future__ import annotations

import logging
from dataclasses import dataclass

import astropy.units as u
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from gollum.phoenix import PHOENIXSpectrum
from gollum.precomputed_spectrum import PrecomputedSpectrum
from gollum.sonora import SonoraSpectrum

from GMTNIRS_ETC.etc_pipeline import (
    EtcConfig,
    SlitConfig,
    TelluricConfig,
    query_telluric_curve as _query_telluric_curve,
    run_etc,
    telluric_band_specs,
)
from GMTNIRS_ETC.file_handling import (
    load_instrument_config as _load_instrument_config,
    load_instrument_registry as _load_instrument_registry,
    parse_custom_model_csv,
)
from GMTNIRS_ETC.photometry_utils import build_composite_spectrum
from GMTNIRS_ETC.plotting import (
    build_etc_figure,
    build_noise_components_figure,
    build_slit_throughput_figure,
    build_snr_vs_mag_figure,
    build_telluric_figure,
)

# ---------------------------------------------------------------------------
# Model grid definitions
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
# Display label -> unit key understood by parse_custom_model_csv.
CUSTOM_CSV_WL_UNIT_OPTIONS = {
    "Angstrom (\u00c5)": "Angstrom",
    "Micron (\u00b5m)": "micron",
    "Nanometer (nm)": "nm",
}
CUSTOM_CSV_HELP = (
    "CSV with two numeric columns: wavelength and flux (f_\u03bb in erg/s/cm\u00b2/\u00c5). "
    "A header row is optional and lines starting with '#' are ignored. "
    "Matches the format of the 'Download spectrum CSV' export."
)

# ---------------------------------------------------------------------------
# ETC (Signal / Noise / SNR) instrument configuration
# ---------------------------------------------------------------------------
# The list of instruments and their per-band / telescope parameters are read from
# the instrumental-config registry and the per-instrument JSON files under
# data/instrumental_configs/ (see GMTNIRS_ETC.file_handling). The loaders are
# wrapped here with Streamlit caching for the dashboard.
load_instrument_registry = st.cache_data(show_spinner=False)(_load_instrument_registry)
load_instrument_config = st.cache_data(show_spinner=False)(_load_instrument_config)
logger = logging.getLogger(__name__)

# Errors expected from user input or the environment: a malformed or non-overlapping
# CSV, a band the spectrum does not cover, an invalid ETC configuration (ValueError),
# or a missing model file / failed download (OSError). These are reported with a
# short message; anything else is a bug and is shown with its full traceback.
EXPECTED_ERRORS = (ValueError, OSError)

query_telluric_curve = st.cache_data(show_spinner="Querying PSG telluric model…")(_query_telluric_curve)

# Page config
st.set_page_config(page_title="Gollum Spectrum Explorer", layout="wide")
# st.title("Gollum Spectrum Explorer")

# ---------------------------------------------------------------------------
# Main controls - models container (left) and ETC container (right), laid out
# in two columns above the tabs.
# ---------------------------------------------------------------------------
_controls_left, _controls_right = st.columns(2)

model_box = _controls_left.container(border=True)
model_box.subheader("Spectral Model")
_model_cols = model_box.columns([3, 1])

model_choice = _model_cols[0].selectbox(
    "Model grid",
    options=["PHOENIX", "Sonora-Bobcat 2021", CUSTOM_MODEL_CHOICE],
    index=0,
    help="Choose which synthetic spectral grid to load, or upload your own CSV.",
)
if model_choice == CUSTOM_MODEL_CHOICE:
    download = False
else:
    download = _model_cols[1].checkbox(
        "Download from FTP",
        value=True,
        help="Fetch models from the server instead of a local path.",
    )

# ---------------------------------------------------------------------------
# Main controls - model parameters (same container as the model selection)
# ---------------------------------------------------------------------------
params_box = model_box
# params_box.subheader("Model Parameters")

if model_choice == "PHOENIX":
    teff_points = PHOENIX_TEFF_POINTS
    logg_points = PHOENIX_LOGG_POINTS
    metallicity_points = PHOENIX_METALLICITY_POINTS
    default_teff = 10000
    default_logg = 4.5
    default_metallicity = -0.5
    default_wl_lo, default_wl_hi = 10750.0, 54000.0
elif model_choice == CUSTOM_MODEL_CHOICE:
    teff_points = logg_points = metallicity_points = None
    default_teff = default_logg = default_metallicity = None
    default_wl_lo, default_wl_hi = 10750.0, 54000.0
else:
    teff_points = SONORA_TEFF_POINTS
    logg_points = SONORA_LOGG_POINTS
    metallicity_points = SONORA_METALLICITY_POINTS
    default_teff = 1000
    default_logg = 5.0
    default_metallicity = 0.0
    default_wl_lo, default_wl_hi = 10750.0, 54000.0


def _closest_index(points, value):
    """Index of the grid point closest to ``value`` (for default selection)."""
    return int(np.argmin(np.abs(np.asarray(points, dtype=float) - value)))


custom_base_file = None
custom_base_wl_unit = "Angstrom"
if model_choice == CUSTOM_MODEL_CHOICE:
    teff = logg = metallicity = None
    _custom_cols = params_box.columns([3, 1])
    custom_base_file = _custom_cols[0].file_uploader(
        "Custom model CSV",
        type=["csv", "txt"],
        key="custom_base_csv",
        help=CUSTOM_CSV_HELP,
    )
    custom_base_wl_unit = CUSTOM_CSV_WL_UNIT_OPTIONS[
        _custom_cols[1].selectbox(
            "Wavelength unit",
            options=list(CUSTOM_CSV_WL_UNIT_OPTIONS),
            index=0,
            key="custom_base_wl_unit",
            help="Unit of the wavelength column in the uploaded CSV.",
        )
    ]
else:
    _param_cols = params_box.columns(3)

    teff = _param_cols[0].selectbox(
        "Teff (K) - Effective Temperature",
        options=list(teff_points),
        index=_closest_index(teff_points, default_teff),
        help="Effective temperature. Must be a point on the selected model grid.",
    )

    logg = _param_cols[1].selectbox(
        "log g - Surface Gravity",
        options=list(logg_points),
        index=_closest_index(logg_points, default_logg),
        help="Surface gravity. Must be a point on the selected model grid.",
    )

    metallicity = _param_cols[2].selectbox(
        "Metallicity [M/H]",
        options=list(metallicity_points),
        index=_closest_index(metallicity_points, default_metallicity),
        help="Metallicity. Must be a point on the selected model grid.",
    )

# Human-readable descriptions of the base model, reused in labels and titles.
if model_choice == CUSTOM_MODEL_CHOICE:
    base_model_label = f"Custom ({custom_base_file.name})" if custom_base_file else "Custom model"
    base_params_label = f"File: {custom_base_file.name}" if custom_base_file else "No file uploaded"
else:
    base_model_label = f"{model_choice} {teff} K"
    base_params_label = f"Teff = {teff} K  |  log g = {logg}  |  [M/H] = {metallicity}"

_wl_cols = params_box.columns([2, 2, 1])
wl_lo = _wl_cols[0].number_input(
    "Min wavelength (Angstrom)",
    value=default_wl_lo,
    min_value=0.1,
    max_value=60_000.0,
    step=0.1,
    format="%.2f",
)
wl_hi = _wl_cols[1].number_input(
    "Max wavelength (Angstrom)",
    value=default_wl_hi,
    min_value=0.2,
    max_value=60_000.0,
    step=0.1,
    format="%.2f",
)

normalize = _wl_cols[2].checkbox("Normalize spectrum", value=False)

# ---------------------------------------------------------------------------
# Main controls - ETC (Signal / Noise / SNR)
# ---------------------------------------------------------------------------
etc_box = _controls_right.container(border=True)
etc_box.subheader("ETC (Signal / Noise / SNR)")

etc_instruments = load_instrument_registry()
if not etc_instruments:
    etc_instruments = ["GMTNIRS"]

_etc_cols = etc_box.columns(3)
etc_instrument = _etc_cols[0].selectbox(
    "Instrument",
    options=etc_instruments,
    index=etc_instruments.index("GMTNIRS") if "GMTNIRS" in etc_instruments else 0,
    help="Instrument whose JSON configuration drives the Signal / Noise / SNR tabs.",
)

try:
    instrument_config = load_instrument_config(etc_instrument)
except EXPECTED_ERRORS as exc:
    etc_box.error(f"Could not load configuration for {etc_instrument}: {exc}")
    st.stop()

instrument_bands_info = instrument_config.get("bands_info", {})
# Widget defaults come from EtcConfig so the dashboard and notebooks share one
# source of truth (telescope and slit values are resolved from the instrument JSON).
etc_defaults = EtcConfig(instrument_config=instrument_config)
available_bands = list(instrument_bands_info.keys())

etc_bands = _etc_cols[1].multiselect(
    "Bands",
    options=available_bands,
    default=available_bands,
    help="Photometric bands included in the ETC calculation.",
)

# The user supplies a magnitude in a single reference band; the whole spectrum is scaled to that band and the other bands follow from the model SED.
anchor_options = available_bands
etc_anchor_band = _etc_cols[2].selectbox(
    "Magnitude reference band",
    options=anchor_options,
    index=anchor_options.index("K") if "K" in anchor_options else 0,
    help=(
        "The single band whose magnitude you provide. The whole spectrum is scaled so "
        "this band matches the magnitude, and the flux in every other band follows from "
        "the model SED."
    ),
)

_etc_expander_cols = etc_box.columns(2)
with _etc_expander_cols[0].expander("Magnitude range"):
    mag_min = st.number_input(f"Min {etc_anchor_band}-band magnitude", value=etc_defaults.mag_min, step=0.25)
    mag_max = st.number_input(f"Max {etc_anchor_band}-band magnitude", value=etc_defaults.mag_max, step=0.25)
    mag_step = st.number_input("Magnitude step", value=etc_defaults.mag_step, min_value=0.1, step=0.1)
    mag_skip = st.number_input(
        "Plot every Nth magnitude",
        value=1,
        min_value=1,
        step=1,
        help="Down-sample the magnitude array when drawing curves (matches the notebook's SKIP_NUM).",
    )

with _etc_expander_cols[1].expander("Telescope & detector"):
    telescope_temp = st.number_input(
        "Telescope temperature (K)",
        value=etc_defaults.telescope_temp_K,
        step=5.0,
    )
    telescope_area = st.number_input(
        "Telescope area (cm²)",
        value=etc_defaults.telescope_area_cm2,
        step=1e5,
        format="%.3e",
    )
    etendue = st.number_input(
        "Etendue A·Ω (sr·cm²)",
        value=etc_defaults.etendue_cm2_sr,
        step=1e-9,
        format="%.3e",
    )
    num_pixels = st.number_input("Number of pixels", value=etc_defaults.num_pixels, min_value=1, step=1)
    read_noise_per_pixel = st.number_input("Read noise (e⁻/pix/exposure)", value=etc_defaults.read_noise_e, min_value=0.0, step=0.5)
    dark_current = st.number_input("Dark current (e⁻/s)", value=etc_defaults.dark_current_e_per_s, min_value=0.0, step=0.01, format="%.3f")

_etc_expander_cols2 = etc_box.columns(2)
with _etc_expander_cols2[0].expander("Exposure"):
    exposure_time = st.number_input("Exposure time (s)", value=etc_defaults.exposure_time_s, min_value=1.0, step=10.0)
    total_time = st.number_input(
        "Total integration time (s)",
        value=etc_defaults.total_time_s,
        min_value=1.0,
        step=60.0,
        help="Total on-sky time; the number of exposures is total / exposure time.",
    )
    per_band_exposure = st.checkbox(
        "Set exposure per band",
        value=False,
        help=(
            "Override the exposure time and number of exposures independently "
            "for each spectral band/channel. When unchecked the global values "
            "above apply to every band."
        ),
    )
    band_exposure_settings = {}
    if per_band_exposure:
        _default_n_exp = max(int(round(total_time / exposure_time)), 1)
        for _bnd in etc_bands:
            _exp_cols = st.columns(2)
            _band_exp_time = _exp_cols[0].number_input(
                f"{_bnd} exp. time (s)",
                value=float(exposure_time),
                min_value=1.0,
                step=10.0,
                key=f"exp_time_{_bnd}",
            )
            _band_n_exp = _exp_cols[1].number_input(
                f"{_bnd} # exposures",
                value=_default_n_exp,
                min_value=1,
                step=1,
                key=f"n_exp_{_bnd}",
            )
            band_exposure_settings[_bnd] = (float(_band_exp_time), int(_band_n_exp))
            st.caption(f"{_bnd}: total integration = {_band_exp_time * _band_n_exp:,.0f} s")

with _etc_expander_cols2[1].expander("Wavelength grid"):
    n_wl_points = st.number_input("Wavelength grid points", value=etc_defaults.n_wl_points, min_value=500, max_value=40000, step=500)

# Master state shared by the two "Apply PSG telluric model" toggles (one in the ETC controls below, one in the Telluric tab).
# Both widgets read from and write to this key via callbacks so they always stay in sync.
if "telluric_enabled" not in st.session_state:
    st.session_state["telluric_enabled"] = False


def _sync_telluric_from_controls():
    st.session_state["telluric_enabled"] = st.session_state["use_telluric_controls"]


def _sync_telluric_from_tab():
    st.session_state["telluric_enabled"] = st.session_state["use_telluric_tab"]


with etc_box.expander("PSG telluric parameters"):
    st.session_state["use_telluric_controls"] = st.session_state["telluric_enabled"]
    use_telluric = st.checkbox(
        "Apply PSG telluric model",
        key="use_telluric_controls",
        on_change=_sync_telluric_from_controls,
        help="Query the Planetary Spectrum Generator for atmospheric transmittance (requires network access; may be slow).",
    )
    st.caption("Atmospheric model parameters sent to the Planetary Spectrum Generator when 'Apply PSG telluric model' is enabled.")
    psg_observatory_altitude = st.number_input(
        "Observatory altitude (km)",
        value=etc_defaults.telluric.observatory_altitude_km,
        min_value=0.0,
        max_value=10.0,
        step=0.01,
        format="%.2f",
        help="Altitude of the observatory above sea level (GEOMETRY-OBS-ALTITUDE).",
    )
    psg_zenith_angle = st.number_input(
        "Zenith angle (deg)",
        value=etc_defaults.telluric.zenith_angle_deg,
        min_value=0.0,
        max_value=85.0,
        step=1.0,
        format="%.1f",
        help="Observation zenith angle. Airmass ≈ sec(zenith angle); 0° = airmass 1.",
    )
    st.caption(f"Airmass ≈ {1.0 / np.cos(np.radians(psg_zenith_angle)):.3f}")
    psg_water_scale = st.number_input(
        "Water-vapor scale",
        value=etc_defaults.telluric.water_scale,
        min_value=0.0,
        max_value=10.0,
        step=0.05,
        format="%.2f",
        help="Multiplicative factor applied to the H₂O abundance (precipitable water vapor).",
    )
    psg_surface_temperature = st.number_input(
        "Surface temperature (K)",
        value=etc_defaults.telluric.surface_temperature_K,
        min_value=150.0,
        max_value=350.0,
        step=1.0,
        format="%.1f",
        help="Surface temperature of the atmospheric model (SURFACE-TEMPERATURE).",
    )
    psg_override_pressure = st.checkbox(
        "Override surface pressure",
        value=False,
        help="Enable to override the template's surface pressure; otherwise the template value is kept.",
    )
    psg_surface_pressure = st.number_input(
        "Surface pressure (mbar)",
        value=1013.25,
        min_value=0.0,
        step=10.0,
        format="%.2f",
        disabled=not psg_override_pressure,
        help="Surface pressure in millibar (ATMOSPHERE-PRESSURE). Only used when override is enabled.",
    )

with etc_box.expander("Slit throughput"):
    slit_info = instrument_config.get("slit_info")
    if slit_info:
        use_slit_model = st.checkbox(
            "Wavelength-dependent slit throughput",
            value=True,
            help=(
                "Replace the static 'Slit' row of the throughput sheet with a "
                "wavelength-dependent slit-loss model (diffraction + seeing or "
                "diffraction x Strehl, depending on the instrument)."
            ),
        )
        slit_mode = slit_info.get("mode", "seeing")
        st.caption(
            f"Mode: **{slit_mode}**  |  slit width: "
            f'{float(slit_info["slit_width_arcsec"]):.3f}"  |  telescope diameter: '
            f"{float(slit_info['telescope_diameter_m']):.1f} m (from the instrument config)"
        )
        if slit_mode == "seeing":
            slit_seeing_ref = st.number_input(
                "Seeing FWHM at reference λ (arcsec)",
                value=etc_defaults.slit.seeing_ref_arcsec,
                min_value=0.1,
                max_value=3.0,
                step=0.05,
                format="%.2f",
                help="Atmospheric seeing at the reference wavelength; scaled as λ^-0.2 (Kolmogorov).",
            )
            slit_seeing_ref_wl = st.number_input(
                "Seeing reference wavelength (µm)",
                value=etc_defaults.slit.seeing_ref_wl_um,
                min_value=0.3,
                max_value=5.0,
                step=0.1,
                format="%.2f",
            )
            slit_wavefront_error = etc_defaults.slit.wavefront_error_nm
        else:
            slit_wavefront_error = st.number_input(
                "AO wavefront error σ (nm)",
                value=etc_defaults.slit.wavefront_error_nm,
                min_value=0.0,
                max_value=1000.0,
                step=5.0,
                format="%.0f",
                help="Residual AO wavefront error RMS; sets the Strehl ratio S(λ) = exp(-(2πσ/λ)²).",
            )
            slit_seeing_ref = etc_defaults.slit.seeing_ref_arcsec
            slit_seeing_ref_wl = etc_defaults.slit.seeing_ref_wl_um
    else:
        use_slit_model = False
        st.caption("This instrument's config has no 'slit_info' block; the static 'Slit' row from the throughput sheet is used instead.")

# ---------------------------------------------------------------------------
# Main controls - post-processing (collapsible inside the models container)
# ---------------------------------------------------------------------------
postproc_box = model_box.expander("Post-Processing")

vsini = postproc_box.number_input(
    "v sin i (km/s) - Rotational Broadening",
    min_value=0.0,
    max_value=200.0,
    value=0.0,
    step=1.0,
    help="Rotationally broaden the spectrum. Set to 0 to skip.",
)

u1 = postproc_box.number_input(
    "Limb-darkening u₁",
    min_value=0.0,
    max_value=1.0,
    value=0.0,
    step=0.05,
    help="Linear limb-darkening coefficient for rotational broadening kernel.",
)

u2 = postproc_box.number_input(
    "Limb-darkening u₂",
    min_value=0.0,
    max_value=1.0,
    value=0.0,
    step=0.05,
    help="Quadratic limb-darkening coefficient for rotational broadening kernel.",
)

rv = postproc_box.number_input(
    "Radial Velocity (km/s)",
    min_value=-500.0,
    max_value=500.0,
    value=0.0,
    step=1.0,
    help="Doppler-shift the spectrum by this radial velocity.",
)

norm_scalar = postproc_box.number_input(
    "Normalization scalar",
    min_value=0.0,
    value=1.0,
    step=0.1,
    format="%.4f",
    help="Multiply the final flux by this scalar (e.g. to match a data spectrum's flux level).",
)

# ---------------------------------------------------------------------------
# Main controls - additional model components (composite spectrum)
# ---------------------------------------------------------------------------
# The main model above acts as the base component; each additional component is
# offset from it by a contrast (delta-mag) in the ETC magnitude reference band.
if "extra_component_ids" not in st.session_state:
    st.session_state["extra_component_ids"] = []
    st.session_state["next_component_id"] = 2

components_box = model_box.expander("Additional model components")
extra_components = []
with components_box:
    st.caption(
        "Combine multiple model spectra into one composite. The model above is the "
        f"base component: the magnitude range applies to it in the {etc_anchor_band} "
        "band. Each added component is offset by a contrast (\u0394mag) in the same band "
        "(positive = fainter)."
    )
    if st.button("Add component", key="add_component"):
        st.session_state["extra_component_ids"].append(st.session_state["next_component_id"])
        st.session_state["next_component_id"] += 1

    for comp_id in list(st.session_state["extra_component_ids"]):
        st.divider()
        _hdr_cols = st.columns([3, 1])
        _hdr_cols[0].markdown(f"**Component {comp_id}**")
        if _hdr_cols[1].button("Remove", key=f"remove_component_{comp_id}"):
            st.session_state["extra_component_ids"].remove(comp_id)
            st.rerun()

        comp_model = st.selectbox(
            "Model grid",
            options=["PHOENIX", "Sonora-Bobcat 2021", CUSTOM_MODEL_CHOICE],
            index=1,
            key=f"comp_model_{comp_id}",
        )
        comp_csv_bytes = comp_csv_name = None
        comp_wl_unit = "Angstrom"
        comp_teff = comp_logg = comp_z = None
        if comp_model == CUSTOM_MODEL_CHOICE:
            _c_csv_cols = st.columns([3, 1])
            comp_file = _c_csv_cols[0].file_uploader(
                "Custom model CSV",
                type=["csv", "txt"],
                key=f"comp_csv_{comp_id}",
                help=CUSTOM_CSV_HELP,
            )
            comp_wl_unit = CUSTOM_CSV_WL_UNIT_OPTIONS[
                _c_csv_cols[1].selectbox(
                    "Wavelength unit",
                    options=list(CUSTOM_CSV_WL_UNIT_OPTIONS),
                    index=0,
                    key=f"comp_wl_unit_{comp_id}",
                    help="Unit of the wavelength column in the uploaded CSV.",
                )
            ]
            if comp_file is not None:
                comp_csv_bytes = comp_file.getvalue()
                comp_csv_name = comp_file.name
        else:
            if comp_model == "PHOENIX":
                _c_teff_pts, _c_logg_pts, _c_z_pts = (
                    PHOENIX_TEFF_POINTS,
                    PHOENIX_LOGG_POINTS,
                    PHOENIX_METALLICITY_POINTS,
                )
                _c_def_teff, _c_def_logg, _c_def_z = 3000, 5.0, 0.0
            else:
                _c_teff_pts, _c_logg_pts, _c_z_pts = (
                    SONORA_TEFF_POINTS,
                    SONORA_LOGG_POINTS,
                    SONORA_METALLICITY_POINTS,
                )
                _c_def_teff, _c_def_logg, _c_def_z = 1000, 5.0, 0.0

            _c_param_cols = st.columns(3)
            comp_teff = _c_param_cols[0].selectbox(
                "Teff (K)",
                options=list(_c_teff_pts),
                index=_closest_index(_c_teff_pts, _c_def_teff),
                key=f"comp_teff_{comp_id}",
            )
            comp_logg = _c_param_cols[1].selectbox(
                "log g",
                options=list(_c_logg_pts),
                index=_closest_index(_c_logg_pts, _c_def_logg),
                key=f"comp_logg_{comp_id}",
            )
            comp_z = _c_param_cols[2].selectbox(
                "[M/H]",
                options=list(_c_z_pts),
                index=_closest_index(_c_z_pts, _c_def_z),
                key=f"comp_z_{comp_id}",
            )
        comp_contrast = st.number_input(
            f"Contrast \u0394mag ({etc_anchor_band} band)",
            value=5.0,
            step=0.25,
            format="%.2f",
            key=f"comp_contrast_{comp_id}",
            help="Magnitude difference relative to the base component in the magnitude reference band; positive = fainter.",
        )
        _c_pp_cols = st.columns(4)
        comp_vsini = _c_pp_cols[0].number_input(
            "v sin i (km/s)",
            min_value=0.0,
            max_value=200.0,
            value=0.0,
            step=1.0,
            key=f"comp_vsini_{comp_id}",
        )
        comp_u1 = _c_pp_cols[1].number_input(
            "u\u2081",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            key=f"comp_u1_{comp_id}",
        )
        comp_u2 = _c_pp_cols[2].number_input(
            "u\u2082",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            key=f"comp_u2_{comp_id}",
        )
        comp_rv = _c_pp_cols[3].number_input(
            "RV (km/s)",
            min_value=-500.0,
            max_value=500.0,
            value=0.0,
            step=1.0,
            key=f"comp_rv_{comp_id}",
        )
        extra_components.append(
            {
                "id": comp_id,
                "model": comp_model,
                "teff": int(comp_teff) if comp_teff is not None else None,
                "logg": float(comp_logg) if comp_logg is not None else None,
                "metallicity": float(comp_z) if comp_z is not None else None,
                "csv_bytes": comp_csv_bytes,
                "csv_name": comp_csv_name,
                "csv_wl_unit": comp_wl_unit,
                "contrast": float(comp_contrast),
                "vsini": float(comp_vsini),
                "u1": float(comp_u1),
                "u2": float(comp_u2),
                "rv": float(comp_rv),
            }
        )

    _missing_csv_ids = [comp["id"] for comp in extra_components if comp["model"] == CUSTOM_MODEL_CHOICE and comp["csv_bytes"] is None]
    if _missing_csv_ids:
        st.warning("Ignoring component(s) without an uploaded CSV: " + ", ".join(str(cid) for cid in _missing_csv_ids))
        extra_components = [comp for comp in extra_components if not (comp["model"] == CUSTOM_MODEL_CHOICE and comp["csv_bytes"] is None)]


# Load & plot spectrum
@st.cache_resource(show_spinner="Loading spectrum…")
def load_spectrum(model_choice, teff, logg, metallicity, wl_lo, wl_hi, download):
    """Return a model spectrum for the chosen grid (optionally cached by Streamlit)."""
    if model_choice == "PHOENIX":
        return PHOENIXSpectrum(
            teff=int(teff),
            logg=float(logg),
            Z=float(metallicity),
            wl_lo=wl_lo,
            wl_hi=wl_hi,
            download=download,
        )
    return SonoraSpectrum(
        teff=int(teff),
        logg=float(logg),
        metallicity=float(metallicity),
        wl_lo=wl_lo,
        wl_hi=wl_hi,
        # download=download,
    )


@st.cache_resource(show_spinner="Parsing custom model CSV\u2026")
def parse_custom_csv_cached(csv_bytes, wl_unit):
    """Parse an uploaded CSV into a PrecomputedSpectrum (cached on file bytes)."""
    return parse_custom_model_csv(csv_bytes, wl_unit)


def load_custom_spectrum(csv_bytes, wl_unit, wl_lo_angstrom, wl_hi_angstrom):
    """Return the uploaded custom spectrum sliced to the given Angstrom range."""
    full_spec = parse_custom_csv_cached(csv_bytes, wl_unit)
    wl_values = full_spec.wavelength.to_value(u.angstrom)
    mask = (wl_values >= wl_lo_angstrom) & (wl_values <= wl_hi_angstrom)
    if mask.sum() < 2:
        raise ValueError(
            f"The uploaded spectrum ({wl_values.min():.0f}-{wl_values.max():.0f} \u00c5) does "
            f"not overlap the requested wavelength range "
            f"({wl_lo_angstrom:.0f}-{wl_hi_angstrom:.0f} \u00c5)."
        )
    return PrecomputedSpectrum(spectral_axis=full_spec.wavelength[mask], flux=full_spec.flux[mask])


def warn_if_missing_anchor_coverage(csv_bytes, wl_unit, label):
    """Warn when a custom CSV does not cover the magnitude reference band.

    Magnitude anchoring (used by composites and the ETC) integrates the spectrum
    over the anchor band's filter curve; a spectrum that does not span the band
    yields NaN or unreliable scaling.
    """
    band_cfg = instrument_bands_info.get(etc_anchor_band)
    if not band_cfg:
        return
    try:
        full_spec = parse_custom_csv_cached(csv_bytes, wl_unit)
    except ValueError:
        return  # parse errors are reported at load time
    wl_values = full_spec.wavelength.to_value(u.angstrom)
    band_lo = float(band_cfg["wl_range_lo_um"]) * 1e4
    band_hi = float(band_cfg["wl_range_hi_um"]) * 1e4
    if wl_values.min() > band_lo or wl_values.max() < band_hi:
        st.warning(
            f"{label} covers {wl_values.min():.0f}-{wl_values.max():.0f} \u00c5 but the "
            f"{etc_anchor_band} magnitude reference band spans "
            f"{band_lo:.0f}-{band_hi:.0f} \u00c5. Magnitude anchoring (composite "
            "spectra and the ETC) may fail or give unreliable results."
        )


def apply_component_post_processing(spectrum, vsini_val, u1_val, u2_val, rv_val):
    """Apply rotational broadening + RV shift with explicit per-component values.

    Errors are not caught here: a failed step would otherwise leave the spectrum
    silently unprocessed. The caller decides how to report them.
    """
    processed_spec = spectrum
    if vsini_val > 0.0:
        processed_spec = processed_spec.rotationally_broaden(vsini_val, u1=u1_val, u2=u2_val)
    if rv_val != 0.0:
        processed_spec = processed_spec.rv_shift(rv_val)
    return processed_spec


@dataclass(frozen=True)
class ModelSpec:
    """Hashable description of one model component (grid model or custom CSV).

    Used as the cache key for the cached spectrum, composite and ETC functions,
    so they recompute only when a model input actually changes.
    """

    model: str
    teff: int | None = None
    logg: float | None = None
    metallicity: float | None = None
    csv_bytes: bytes | None = None
    csv_wl_unit: str = "Angstrom"
    download: bool = True
    vsini: float = 0.0
    u1: float = 0.0
    u2: float = 0.0
    rv: float = 0.0


def load_raw_spectrum(spec, wl_lo_angstrom, wl_hi_angstrom):
    """Load a component's model (grid or custom CSV) over the given Angstrom range."""
    if spec.model == CUSTOM_MODEL_CHOICE:
        return load_custom_spectrum(spec.csv_bytes, spec.csv_wl_unit, float(wl_lo_angstrom), float(wl_hi_angstrom))
    return load_spectrum(spec.model, spec.teff, spec.logg, spec.metallicity, wl_lo_angstrom, wl_hi_angstrom, spec.download)


@st.cache_resource(show_spinner="Post-processing spectrum…", max_entries=32)
def load_processed_spectrum(spec, wl_lo_angstrom, wl_hi_angstrom):
    """Load a component and apply its rotational broadening + RV shift (cached).

    The same processing feeds the Model tab and the ETC pipeline, so the two stay
    consistent. The returned spectrum is shared between reruns; do not mutate it.
    """
    return apply_component_post_processing(load_raw_spectrum(spec, wl_lo_angstrom, wl_hi_angstrom), spec.vsini, spec.u1, spec.u2, spec.rv)


@st.cache_resource(show_spinner="Building composite spectrum…", max_entries=16)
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


def component_label(comp):
    """Short human-readable description of an additional component's model."""
    if comp["model"] == CUSTOM_MODEL_CHOICE:
        return f"Custom ({comp['csv_name']})"
    return f"{comp['model']} {comp['teff']} K"


if wl_lo >= wl_hi:
    st.error("Min wavelength must be less than Max wavelength.")
    st.stop()

if model_choice == CUSTOM_MODEL_CHOICE and custom_base_file is None:
    st.info("Upload a custom model CSV in the Spectral Model panel to continue.")
    st.stop()

# Warn early when a custom model cannot cover the magnitude reference band.
if model_choice == CUSTOM_MODEL_CHOICE:
    warn_if_missing_anchor_coverage(custom_base_file.getvalue(), custom_base_wl_unit, "The custom base model")
for _comp in extra_components:
    if _comp["model"] == CUSTOM_MODEL_CHOICE:
        warn_if_missing_anchor_coverage(_comp["csv_bytes"], _comp["csv_wl_unit"], f"Component {_comp['id']}")

# Hashable descriptions of the base model and the additional components, used as
# cache keys so spectra, composites and the ETC run recompute only when needed.
base_model_spec = ModelSpec(
    model=model_choice,
    teff=int(teff) if teff is not None else None,
    logg=float(logg) if logg is not None else None,
    metallicity=float(metallicity) if metallicity is not None else None,
    csv_bytes=custom_base_file.getvalue() if model_choice == CUSTOM_MODEL_CHOICE else None,
    csv_wl_unit=custom_base_wl_unit,
    download=download,
    vsini=float(vsini),
    u1=float(u1),
    u2=float(u2),
    rv=float(rv),
)
component_specs = tuple(
    (
        ModelSpec(
            model=comp["model"],
            teff=comp["teff"],
            logg=comp["logg"],
            metallicity=comp["metallicity"],
            csv_bytes=comp["csv_bytes"],
            csv_wl_unit=comp["csv_wl_unit"],
            download=download,
            vsini=comp["vsini"],
            u1=comp["u1"],
            u2=comp["u2"],
            rv=comp["rv"],
        ),
        comp["contrast"],
    )
    for comp in extra_components
)

try:
    spec = load_raw_spectrum(base_model_spec, wl_lo, wl_hi)
except EXPECTED_ERRORS as exc:
    st.error(f"Could not load spectrum: {exc}")
    st.stop()

# Initial extraction for empty-check
wavelength = spec.wavelength.value
flux = spec.flux.value

if flux.size == 0:
    st.error(
        f"The model returned an empty spectrum for the selected wavelength range "
        f"({wl_lo}-{wl_hi} Å). Try widening the range or choosing a different Teff."
    )
    st.stop()

# Post-processing chain (mirrors gollum show_dashboard order). The processed
# spectrum here is reused by the ETC pipeline so the Spectrum tab and the rest
# of the dashboard stay consistent.
processed = load_processed_spectrum(base_model_spec, wl_lo, wl_hi)

# Composite spectrum: combine the base model with the additional components.
# Each component is anchored in the magnitude reference band (base at delta-mag 0,
# companions at their contrast), so after compositing the flux is in anchored
# zero-point units rather than the raw model units.
composite_active = False
composite_display_components = []
if extra_components:
    try:
        composite, anchored_components = build_composite(base_model_spec, component_specs, wl_lo, wl_hi, etc_anchor_band)
        composite_display_components = [
            (
                f"Base: {base_model_label}  \u0394m=0",
                anchored_components[0],
            )
        ] + [
            (
                f"Comp {comp['id']}: {component_label(comp)}  \u0394m={comp['contrast']:+.2f}",
                aspec,
            )
            for comp, aspec in zip(extra_components, anchored_components[1:], strict=True)
        ]
        processed = composite
        composite_active = True
    except EXPECTED_ERRORS as exc:
        st.warning(f"Could not build composite spectrum: {exc}. Showing the base model only.")

wavelength = processed.wavelength.value
flux = processed.flux.value

# 3. Normalize
display_flux_scale = 1.0  # combined normalize/scalar factor, reused by component overlays
if normalize:
    peak = np.nanmax(flux)
    if peak != 0:
        flux = flux / peak
        display_flux_scale /= peak

# 4. Normalization scalar
flux = flux * norm_scalar
display_flux_scale *= norm_scalar

if normalize:
    flux_label = "Normalized Flux"
elif composite_active:
    flux_label = f"Flux (anchored: {etc_anchor_band} = 0 mag + \u0394mag)"
else:
    flux_label = f"Flux ({spec.flux.unit})"


# ---------------------------------------------------------------------------
# ETC pipeline (see GMTNIRS_ETC.etc_pipeline)
# ---------------------------------------------------------------------------
def build_etc_config(include_between_bands=False):
    """Collect the ETC control values into an :class:`EtcConfig`."""
    return EtcConfig(
        instrument_config=instrument_config,
        bands=tuple(etc_bands),
        anchor_band=etc_anchor_band,
        mag_min=float(mag_min),
        mag_max=float(mag_max),
        mag_step=float(mag_step),
        telescope_temp_K=float(telescope_temp),
        telescope_area_cm2=float(telescope_area),
        etendue_cm2_sr=float(etendue),
        num_pixels=int(num_pixels),
        read_noise_e=float(read_noise_per_pixel),
        dark_current_e_per_s=float(dark_current),
        exposure_time_s=float(exposure_time),
        total_time_s=float(total_time),
        band_exposures=dict(band_exposure_settings) if per_band_exposure else None,
        n_wl_points=int(n_wl_points),
        telluric=TelluricConfig(
            enabled=bool(use_telluric),
            include_between_bands=bool(include_between_bands),
            observatory_altitude_km=float(psg_observatory_altitude),
            zenith_angle_deg=float(psg_zenith_angle),
            water_scale=float(psg_water_scale),
            surface_temperature_K=float(psg_surface_temperature),
            surface_pressure_mbar=(float(psg_surface_pressure) if psg_override_pressure else None),
        ),
        slit=SlitConfig(
            enabled=bool(use_slit_model),
            seeing_ref_arcsec=float(slit_seeing_ref) if use_slit_model else None,
            seeing_ref_wl_um=float(slit_seeing_ref_wl) if use_slit_model else None,
            wavefront_error_nm=float(slit_wavefront_error) if use_slit_model else None,
        ),
    )


@st.cache_data(show_spinner="Running ETC…", max_entries=8)
def compute_etc(config, base_spec, component_specs):
    """Load the model spectra over the ETC span and run the ETC pipeline (cached).

    The result is cached on the config and model specs, so reruns caused by
    display-only widgets (log scale, overlays, ...) reuse it. The spectra get the
    same post-processing as the Model tab, and the PSG telluric query goes through
    the Streamlit-cached ``query_telluric_curve``.
    """
    lo_um, hi_um = config.wavelength_span_um  # also validates the config
    base = load_processed_spectrum(base_spec, lo_um * 1e4, hi_um * 1e4)
    components = [(load_processed_spectrum(spec, lo_um * 1e4, hi_um * 1e4), contrast) for spec, contrast in component_specs]
    telluric_curve = None
    if config.telluric.enabled:
        telluric_curve = query_telluric_curve(telluric_band_specs(config), config.telluric.psg_params())
    return run_etc(config, base, components, telluric_curve=telluric_curve)


# ---------------------------------------------------------------------------
# Dashboard tabs
# ---------------------------------------------------------------------------
# Wavelength ranges (in microns) of the selected instrument bands, reused to
# highlight the bands in the Spectrum and Telluric tabs.
selected_band_ranges = {
    bnd: (
        float(instrument_bands_info[bnd]["wl_range_lo_um"]),
        float(instrument_bands_info[bnd]["wl_range_hi_um"]),
        instrument_bands_info[bnd].get("color", "#888888"),
    )
    for bnd in etc_bands
}

tab_snr, tab_snr_mag, tab_model, tab_signal, tab_noise, tab_telluric, tab_slit, tab_readme = st.tabs(
    ["SNR", "SNR vs Mag", "Model", "Signal", "Noise", "Telluric", "Slit Throughput", "Readme"]
)


# ---------------------------------------------------------------------------
# CSV export helpers
# ---------------------------------------------------------------------------
def etc_quantity_dataframe(wl_grid_um, values, magnitude_array, mag_label, value_label):
    """DataFrame with a wavelength column and one column per magnitude.

    ``values`` has shape (n_mags, n_wl) (or (n_wl,), treated as one magnitude).
    """
    values = np.atleast_2d(np.asarray(values, dtype=float))
    data = {"wavelength_um": np.asarray(wl_grid_um, dtype=float)}
    for i, mag in enumerate(magnitude_array):
        data[f"{value_label}[{mag_label}={mag:.2f}]"] = values[i]
    return pd.DataFrame(data)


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

    spectrum_flux = flux
    if not show_between_bands_spectrum and selected_band_ranges:
        in_band = np.zeros_like(wavelength, dtype=bool)
        for lo_um, hi_um, _color in selected_band_ranges.values():
            in_band |= (wavelength >= lo_um * 1e4) & (wavelength <= hi_um * 1e4)
        spectrum_flux = np.where(in_band, flux, np.nan)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=wavelength,
            y=spectrum_flux,
            mode="lines",
            name=(
                f"Composite ({1 + len(extra_components)} components)"
                if composite_active
                else f"{base_params_label}  vsini={vsini:.0f}  RV={rv:+.0f} km/s"
            ),
            line=dict(color="#f77f00", width=1.5),
            hovertemplate="λ = %{x:.4f} Å<br>Flux = %{y:.4g}<extra></extra>",
        )
    )

    # Highlight the selected instrument bands that overlap the spectrum range.
    wl_min, wl_max = float(np.nanmin(wavelength)), float(np.nanmax(wavelength))
    for bnd, (lo_um, hi_um, color) in selected_band_ranges.items():
        lo_a, hi_a = lo_um * 1e4, hi_um * 1e4
        if hi_a < wl_min or lo_a > wl_max:
            continue
        fig.add_vrect(
            x0=max(lo_a, wl_min),
            x1=min(hi_a, wl_max),
            fillcolor=color,
            opacity=0.12,
            line_width=0,
            annotation_text=bnd,
            annotation_position="top",
            annotation=dict(font=dict(color=color, size=14)),
        )

    spectrum_log_y = st.checkbox(
        "Log scale (y-axis)",
        value=False,
        key="spectrum_log_y",
        help="Plot the flux axis on a logarithmic scale.",
    )

    if composite_active and composite_display_components:
        show_components_overlay = st.checkbox(
            "Show individual components",
            value=False,
            key="spectrum_show_components",
            help="Overlay each anchored model component alongside the composite.",
        )
        if show_components_overlay:
            for _label, _comp_spec in composite_display_components:
                fig.add_trace(
                    go.Scatter(
                        x=_comp_spec.wavelength.value,
                        y=_comp_spec.flux.value * display_flux_scale,
                        mode="lines",
                        name=_label,
                        line=dict(width=1),
                        opacity=0.65,
                        hovertemplate="\u03bb = %{x:.4f} \u00c5<br>Flux = %{y:.4g}<extra>" + _label + "</extra>",
                    )
                )

    fig.update_layout(
        title=dict(
            text=f"{model_choice}  |  {base_params_label}",
            font=dict(size=16),
        ),
        xaxis=dict(title="Wavelength (Å)", showgrid=True, gridcolor="#2e2e2e"),
        yaxis=dict(
            title=flux_label,
            type="log" if spectrum_log_y else "linear",
            showgrid=True,
            gridcolor="#2e2e2e",
        ),
        template="plotly_dark",
        hovermode="x unified",
        height=520,
        legend=dict(orientation="h", y=-0.15),
    )

    st.plotly_chart(fig, width="stretch", key="spectrum_chart")

    # Parameter summary
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Model", model_choice)
    col2.metric("Teff", f"{teff} K" if teff is not None else "\u2014")
    col3.metric("log g", f"{logg}" if logg is not None else "\u2014")
    col4.metric("Metallicity", f"{metallicity}" if metallicity is not None else "\u2014")
    col5.metric("v sin i", f"{vsini:.0f} km/s")

    col6, col7, col8, col9 = st.columns(4)
    col6.metric("RV", f"{rv:+.0f} km/s")
    col7.metric("λ min", f"{wl_lo:.1f} Å")
    col8.metric("λ max", f"{wl_hi:.1f} Å")
    col9.metric("Scalar", f"{norm_scalar:.4f}")

    # Raw data table (expandable)
    with st.expander("View spectrum data table"):
        df_display = pd.DataFrame({"Wavelength (Å)": wavelength, flux_label: flux})
        st.dataframe(df_display, width="stretch")
    if model_choice == CUSTOM_MODEL_CHOICE:
        _csv_stem = custom_base_file.name.rsplit(".", 1)[0] if custom_base_file else "model"
        _spectrum_csv_filename = f"Custom_{_csv_stem}_spectrum.csv"
    else:
        _spectrum_csv_filename = f"{model_choice.replace(' ', '_')}_Teff{teff}_logg{logg}_Z{metallicity}_spectrum.csv"
    csv_download_button(
        lambda: pd.DataFrame({"wavelength_angstrom": wavelength, "flux": flux}),
        _spectrum_csv_filename,
        "spectrum_csv",
        label="Download spectrum CSV",
    )


with tab_model:
    render_model_tab()

# The telluric "between bands" toggle lives in the Telluric tab but must be read
# before the ETC pipeline runs so it can drive the PSG query.
with tab_telluric:
    st.session_state["use_telluric_tab"] = st.session_state["telluric_enabled"]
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
        build_etc_config(include_between_bands=show_between_bands_telluric),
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
etc_mags_to_plot = etc_result.magnitude_array[:: max(int(mag_skip), 1)] if etc_result is not None else None

etc_title_suffix = f"{etc_instrument}  |  {model_choice}  |  {base_params_label}"


@st.fragment
def render_signal_tab():
    """Signal tab. Display-only widgets here rerun just this fragment, not the whole app."""
    if etc_result is not None:
        signal_log_y = st.checkbox(
            "Log scale (y-axis)",
            value=False,
            key="signal_log_y",
            help="Plot the signal axis on a logarithmic scale.",
        )
        st.plotly_chart(
            build_etc_figure(
                etc_result.wl_grid_um,
                etc_result.signal,
                etc_result.magnitude_array,
                etc_mags_to_plot,
                etc_result.band_info_dict,
                "Signal (e⁻)",
                f"Signal vs Wavelength  |  {etc_title_suffix}",
                mag_label=f"{etc_result.anchor_band}-mag",
                log_y=signal_log_y,
            ),
            width="stretch",
            key="signal_chart",
        )
        if not etc_result.telluric_applied:
            st.caption("Telluric model not applied (enable it in the ETC sidebar section).")

        def signal_flux_df():
            mag_label = f"{etc_result.anchor_band}mag"
            signal_df = etc_quantity_dataframe(
                etc_result.wl_grid_um,
                etc_result.signal,
                etc_result.magnitude_array,
                mag_label,
                "signal_e-",
            )
            flux_df = etc_quantity_dataframe(
                etc_result.wl_grid_um,
                etc_result.flux,
                etc_result.magnitude_array,
                mag_label,
                "flux_erg_s_cm2_Hz",
            )
            return pd.concat([signal_df, flux_df.drop(columns="wavelength_um")], axis=1)

        csv_download_button(
            signal_flux_df,
            f"{etc_instrument}_signal_flux_vs_wavelength.csv",
            "signal_csv",
            label="Download signal + flux CSV",
        )
    else:
        show_etc_error()


with tab_signal:
    render_signal_tab()


@st.fragment
def render_noise_tab():
    """Noise tab (total or per-component). Display-only widgets here rerun just this fragment, not the whole app."""
    if etc_result is not None:
        noise_log_y = st.checkbox(
            "Log scale (y-axis)",
            value=False,
            key="noise_log_y",
            help="Plot the noise axis on a logarithmic scale.",
        )
        show_noise_components = st.checkbox(
            "Show individual noise components",
            value=False,
            key="noise_components_toggle",
            help="Overlay shot, background, read, and dark-current noise alongside the total noise for a single magnitude.",
        )
        if show_noise_components:
            mag_array = etc_result.magnitude_array
            noise_mag_label = f"{etc_result.anchor_band}-mag"
            sel_mag = st.selectbox(
                "Magnitude for component breakdown",
                options=list(mag_array),
                index=0,
                format_func=lambda m: f"{m:.2f}",
                key="noise_components_mag",
                help="Shot noise depends on magnitude; read, dark-current, and background noise do not.",
            )
            mag_idx = int(np.argmin(np.abs(mag_array - sel_mag)))
            st.plotly_chart(
                build_noise_components_figure(
                    etc_result.wl_grid_um,
                    etc_result.noise[mag_idx],
                    {name: arr[mag_idx] for name, arr in etc_result.noise_components.items()},
                    etc_result.band_info_dict,
                    f"Noise components @ {noise_mag_label} = {mag_array[mag_idx]:.2f}  |  {etc_title_suffix}",
                    log_y=noise_log_y,
                ),
                width="stretch",
                key="noise_components_chart",
            )
        else:
            st.plotly_chart(
                build_etc_figure(
                    etc_result.wl_grid_um,
                    etc_result.noise,
                    etc_result.magnitude_array,
                    etc_mags_to_plot,
                    etc_result.band_info_dict,
                    "Noise (e⁻)",
                    f"Noise vs Wavelength  |  {etc_title_suffix}",
                    mag_label=f"{etc_result.anchor_band}-mag",
                    log_y=noise_log_y,
                ),
                width="stretch",
                key="noise_chart",
            )

        def noise_df():
            mag_label = f"{etc_result.anchor_band}mag"
            df = etc_quantity_dataframe(
                etc_result.wl_grid_um,
                etc_result.noise,
                etc_result.magnitude_array,
                mag_label,
                "total_noise_e-",
            )
            for name, arr in etc_result.noise_components.items():
                comp_df = etc_quantity_dataframe(
                    etc_result.wl_grid_um,
                    arr,
                    etc_result.magnitude_array,
                    mag_label,
                    f"{name.lower().replace(' ', '_')}_noise_e-",
                )
                df = pd.concat([df, comp_df.drop(columns="wavelength_um")], axis=1)
            return df

        csv_download_button(
            noise_df,
            f"{etc_instrument}_noise_vs_wavelength.csv",
            "noise_csv",
            label="Download noise CSV (total + components)",
        )
    else:
        show_etc_error()


with tab_noise:
    render_noise_tab()


@st.fragment
def render_snr_tab():
    """SNR vs wavelength tab. Display-only widgets here rerun just this fragment, not the whole app."""
    if etc_result is not None:
        snr_log_y = st.checkbox(
            "Log scale (y-axis)",
            value=False,
            key="snr_log_y",
            help="Plot the SNR axis on a logarithmic scale.",
        )
        st.plotly_chart(
            build_etc_figure(
                etc_result.wl_grid_um,
                etc_result.snr,
                etc_result.magnitude_array,
                etc_mags_to_plot,
                etc_result.band_info_dict,
                "SNR",
                f"SNR vs Wavelength  |  {etc_title_suffix}",
                mag_label=f"{etc_result.anchor_band}-mag",
                log_y=snr_log_y,
            ),
            width="stretch",
            key="snr_chart",
        )
        csv_download_button(
            lambda: etc_quantity_dataframe(
                etc_result.wl_grid_um,
                etc_result.snr,
                etc_result.magnitude_array,
                f"{etc_result.anchor_band}mag",
                "snr",
            ),
            f"{etc_instrument}_snr_vs_wavelength.csv",
            "snr_csv",
            label="Download SNR CSV",
        )
    else:
        show_etc_error()


with tab_snr:
    render_snr_tab()


@st.fragment
def render_snr_mag_tab():
    """SNR vs magnitude tab. Display-only widgets here rerun just this fragment, not the whole app."""
    if etc_result is not None:
        snr_mag_log_y = st.checkbox(
            "Log scale (y-axis)",
            value=True,
            key="snr_mag_log_y",
            help="Plot the SNR axis on a logarithmic scale.",
        )
        st.plotly_chart(
            build_snr_vs_mag_figure(
                etc_result.magnitude_array,
                etc_result.snr_per_band,
                etc_result.band_info_dict,
                f"SNR vs Magnitude  |  {etc_title_suffix}",
                mag_label=f"{etc_result.anchor_band}-mag",
                log_y=snr_mag_log_y,
            ),
            width="stretch",
            key="snr_mag_chart",
        )
        st.caption("Per-band SNR is the median of the per-wavelength SNR within each band's range.")
        csv_download_button(
            lambda: pd.DataFrame(
                {
                    f"{etc_result.anchor_band}mag": etc_result.magnitude_array,
                    **{f"snr_{bnd}": vals for bnd, vals in etc_result.snr_per_band.items()},
                }
            ),
            f"{etc_instrument}_snr_vs_magnitude.csv",
            "snr_mag_csv",
            label="Download SNR vs magnitude CSV",
        )
    else:
        show_etc_error()


with tab_snr_mag:
    render_snr_mag_tab()


@st.fragment
def render_telluric_tab():
    """Telluric tab: transmittance plot and export. Display-only widgets here rerun just this fragment, not the whole app."""
    if etc_result is not None:
        if etc_result.telluric_wave_um is not None:
            telluric_log_y = st.checkbox(
                "Log scale (y-axis)",
                value=False,
                key="telluric_log_y",
                help="Plot the transmittance axis on a logarithmic scale.",
            )
            st.plotly_chart(
                build_telluric_figure(
                    etc_result.telluric_wave_um,
                    etc_result.telluric_trans,
                    etc_result.band_info_dict,
                    f"PSG Telluric Transmittance  |  {etc_instrument}",
                    log_y=telluric_log_y,
                ),
                width="stretch",
                key="telluric_chart",
            )
            st.caption(
                "Total atmospheric transmittance from the Planetary Spectrum Generator. "
                "Enable 'Show wavelengths between bands' above to also query the gaps "
                "between bands."
            )
            csv_download_button(
                lambda: pd.DataFrame(
                    {
                        "wavelength_um": etc_result.telluric_wave_um,
                        "transmittance": etc_result.telluric_trans,
                    }
                ),
                f"{etc_instrument}_telluric_transmittance.csv",
                "telluric_csv",
                label="Download telluric CSV",
            )
        else:
            st.info(
                "Enable 'Apply PSG telluric model' in the ETC controls to query and "
                "display the telluric transmittance (requires a running PSG container)."
            )
    else:
        show_etc_error()


with tab_telluric:
    render_telluric_tab()


@st.fragment
def render_slit_tab():
    """Slit-throughput tab. Display-only widgets here rerun just this fragment, not the whole app."""
    if etc_result is not None:
        if etc_result.slit_result is not None:
            slit_mode_label = slit_info.get("mode", "seeing") if slit_info else "?"
            slit_log_y = st.checkbox(
                "Log scale (y-axis)",
                value=False,
                key="slit_log_y",
                help="Plot the throughput axis on a logarithmic scale.",
            )
            st.plotly_chart(
                build_slit_throughput_figure(
                    etc_result.wl_grid_um,
                    etc_result.slit_result,
                    etc_result.band_info_dict,
                    f"Slit Throughput ({slit_mode_label} mode)  |  {etc_instrument}",
                    log_y=slit_log_y,
                ),
                width="stretch",
                key="slit_chart",
            )
            if slit_info:
                if slit_mode_label == "diffraction":
                    st.caption(
                        f"Slit width {float(slit_info['slit_width_arcsec']) * 1e3:.0f} mas, "
                        f"telescope diameter {float(slit_info['telescope_diameter_m']):.1f} m, "
                        f"AO wavefront error σ = {slit_wavefront_error:.0f} nm. "
                        "Transmission = 1 - exp(-(θ_slit/θ_diff)²), multiplied by the "
                        "Strehl ratio S(λ) = exp(-(2πσ/λ)²)."
                    )
                else:
                    st.caption(
                        f'Slit width {float(slit_info["slit_width_arcsec"]):.2f}", '
                        f"telescope diameter {float(slit_info['telescope_diameter_m']):.1f} m, "
                        f'seeing {slit_seeing_ref:.2f}" at {slit_seeing_ref_wl:.2f} µm (scaled as λ^-0.2). '
                        "Transmission = 1 - exp(-(θ_slit/θ_tot)²) with "
                        "θ_tot = √(θ_seeing² + θ_diff²)."
                    )
            _slit = etc_result.slit_result
            _slit_export = {
                "wavelength_um": etc_result.wl_grid_um,
                "slit_throughput": _slit["throughput"],
                "slit_transmission": _slit["slit_transmission"],
                "theta_diff_arcsec": _slit["theta_diff_arcsec"],
                "theta_tot_arcsec": _slit["theta_tot_arcsec"],
            }
            if _slit.get("strehl") is not None:
                _slit_export["strehl"] = _slit["strehl"]
            if _slit.get("theta_seeing_arcsec") is not None:
                _slit_export["theta_seeing_arcsec"] = _slit["theta_seeing_arcsec"]
            csv_download_button(
                lambda: pd.DataFrame(_slit_export),
                f"{etc_instrument}_slit_throughput.csv",
                "slit_csv",
                label="Download slit throughput CSV",
            )
        else:
            st.info(
                "Wavelength-dependent slit throughput is disabled (or this instrument "
                "has no 'slit_info' config); the static 'Slit' row from the throughput "
                "sheet is being used. Enable it in the 'Slit throughput' ETC expander."
            )
    else:
        show_etc_error()


with tab_slit:
    render_slit_tab()

with tab_readme:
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
