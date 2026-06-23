from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gollum.sonora import SonoraSpectrum
from gollum.phoenix import PHOENIXSpectrum
import astropy.units as u

from muler.utilities import photometry as Photometry

from gollumstreamlit.photometry_utils import calculate_flux_for_magnitudes_array
from gollumstreamlit.throughput import (
    load_throughput_data,
    format_throughput_data,
    get_throughput_per_band,
)
from gollumstreamlit.psg_interface import query_telluric_model
from gollumstreamlit.utils import (
    calculate_signal,
    calculate_background_noise,
    calculate_read_noise,
    calculate_dark_current_noise,
    calculate_shot_noise,
    calculate_SNR,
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
PHOENIX_METALLICITY_POINTS = np.array(
    [-4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0]
)

# ---------------------------------------------------------------------------
# ETC (Signal / Noise / SNR) instrument configuration
# ---------------------------------------------------------------------------
# The list of instruments and their per-band / telescope parameters are read from
# the instrumental-config registry and the per-instrument JSON files under
# data/instrumental_configs/.
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
THROUGHPUT_DIR = DATA_DIR / "throughput_sheets"
INSTRUMENT_CONFIG_DIR = DATA_DIR / "instrumental_configs"
INSTRUMENT_REGISTRY_PATH = INSTRUMENT_CONFIG_DIR / "registry.json"

@st.cache_data(show_spinner=False)
def load_instrument_registry():
    """Return the list of instrument names declared in the registry file."""
    with open(INSTRUMENT_REGISTRY_PATH) as fh:
        registry = json.load(fh)
    return list(registry.get("instruments", []))


@st.cache_data(show_spinner=False)
def load_instrument_config(instrument_name):
    """Load and return the JSON parameter file for ``instrument_name``."""
    cfg_path = INSTRUMENT_CONFIG_DIR / instrument_name / f"{instrument_name}.json"
    with open(cfg_path) as fh:
        return json.load(fh)

# Page config
st.set_page_config(page_title="Gollum Spectrum Explorer", layout="wide")
#st.title("Gollum Spectrum Explorer")

# ---------------------------------------------------------------------------
# Sidebar - model selection
# ---------------------------------------------------------------------------
st.sidebar.header("Stellar Model")

model_choice = st.sidebar.selectbox(
    "Model grid",
    options=["PHOENIX", "Sonora-Bobcat 2021"],
    index=0,
    help="Choose which synthetic spectral grid to load.",
)
download = st.sidebar.checkbox(
    "Download from FTP",
    value=True,
    help="Fetch models from the server instead of a local path.",
)

# ---------------------------------------------------------------------------
# Sidebar - model parameters
# ---------------------------------------------------------------------------
#st.sidebar.markdown("---")
st.sidebar.subheader("Model Parameters")

if model_choice == "PHOENIX":
    teff_points = PHOENIX_TEFF_POINTS
    logg_points = PHOENIX_LOGG_POINTS
    metallicity_points = PHOENIX_METALLICITY_POINTS
    default_teff = 10000
    default_logg = 4.5
    default_metallicity = -0.5
    default_wl_lo, default_wl_hi = 10828.540, 26017.402
else:
    teff_points = SONORA_TEFF_POINTS
    logg_points = SONORA_LOGG_POINTS
    metallicity_points = SONORA_METALLICITY_POINTS
    default_teff = 1000
    default_logg = 5.0
    default_metallicity = 0.0
    default_wl_lo, default_wl_hi = 12828.540, 13017.402

def _closest_index(points, value):
    """Index of the grid point closest to ``value`` (for default selection)."""
    return int(np.argmin(np.abs(np.asarray(points, dtype=float) - value)))

teff = st.sidebar.selectbox(
    "Teff (K) - Effective Temperature",
    options=list(teff_points),
    index=_closest_index(teff_points, default_teff),
    help="Effective temperature. Must be a point on the selected model grid.",
)

logg = st.sidebar.selectbox(
    "log g - Surface Gravity",
    options=list(logg_points),
    index=_closest_index(logg_points, default_logg),
    help="Surface gravity. Must be a point on the selected model grid.",
)

metallicity = st.sidebar.selectbox(
    "Metallicity [M/H]",
    options=list(metallicity_points),
    index=_closest_index(metallicity_points, default_metallicity),
    help="Metallicity. Must be a point on the selected model grid.",
)

#st.sidebar.markdown("---")
#st.sidebar.subheader("Wavelength Range (Angstrom)")
wl_lo = st.sidebar.number_input(
    "Min wavelength (Angstrom)",
    value=default_wl_lo,
    min_value=0.1,
    max_value=60_000.0,
    step=0.1,
    format="%.2f",
)
wl_hi = st.sidebar.number_input(
    "Max wavelength (Angstrom)",
    value=default_wl_hi,
    min_value=0.2,
    max_value=60_000.0,
    step=0.1,
    format="%.2f",
)

normalize = st.sidebar.checkbox("Normalize spectrum", value=False)

# ---------------------------------------------------------------------------
# Sidebar - ETC (Signal / Noise / SNR)
# ---------------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.header("ETC (Signal / Noise / SNR)")

etc_instruments = load_instrument_registry()
if not etc_instruments:
    etc_instruments = ["GMTNIRS"]

etc_instrument = st.sidebar.selectbox(
    "Instrument",
    options=etc_instruments,
    index=etc_instruments.index("GMTNIRS") if "GMTNIRS" in etc_instruments else 0,
    help="Instrument whose JSON configuration drives the Signal / Noise / SNR tabs.",
)

try:
    instrument_config = load_instrument_config(etc_instrument)
except Exception as exc:
    st.sidebar.error(f"Could not load configuration for {etc_instrument}: {exc}")
    st.stop()

instrument_bands_info = instrument_config.get("bands_info", {})
instrument_telescope_info = instrument_config.get("telescope_info", {})
available_bands = list(instrument_bands_info.keys())

etc_bands = st.sidebar.multiselect(
    "Bands",
    options=available_bands,
    default=available_bands,
    help="Photometric bands included in the ETC calculation.",
)

# The user supplies a magnitude in a single reference band; the whole spectrum is scaled to that band and the other bands follow from the model SED.
anchor_options = available_bands
etc_anchor_band = st.sidebar.selectbox(
    "Magnitude reference band",
    options=anchor_options,
    index=anchor_options.index("K") if "K" in anchor_options else 0,
    help=(
        "The single band whose magnitude you provide. The whole spectrum is scaled so "
        "this band matches the magnitude, and the flux in every other band follows from "
        "the model SED."
    ),
)

with st.sidebar.expander("Magnitude range"):
    mag_min = st.number_input(f"Min {etc_anchor_band}-band magnitude", value=14.0, step=0.25)
    mag_max = st.number_input(f"Max {etc_anchor_band}-band magnitude", value=14.0, step=0.25)
    mag_step = st.number_input("Magnitude step", value=1.0, min_value=0.1, step=0.1)
    mag_skip = st.number_input(
        "Plot every Nth magnitude",
        value=1,
        min_value=1,
        step=1,
        help="Down-sample the magnitude array when drawing curves (matches the notebook's SKIP_NUM).",
    )

with st.sidebar.expander("Telescope & detector"):
    telescope_temp = st.number_input(
        "Telescope temperature (K)",
        value=float(instrument_telescope_info.get("telescope_temp_K", 275.0)),
        step=5.0,
    )
    telescope_area = st.number_input(
        "Telescope area (cm²)",
        value=float(instrument_telescope_info.get("telescope_area_cm2", 3.68e6)),
        step=1e5,
        format="%.3e",
    )
    etendue = st.number_input(
        "Etendue A·Ω (sr·cm²)",
        value=float(instrument_telescope_info.get("telescope_etendue_cm2_sr", 4.15e-8)),
        step=1e-9,
        format="%.3e",
    )
    num_pixels = st.number_input("Number of pixels", value=5, min_value=1, step=1)
    read_noise_per_pixel = st.number_input(
        "Read noise (e⁻/pix/exposure)", value=5.0, min_value=0.0, step=0.5
    )
    dark_current = st.number_input(
        "Dark current (e⁻/s)", value=0.02, min_value=0.0, step=0.01, format="%.3f"
    )

with st.sidebar.expander("Exposure"):
    exposure_time = st.number_input("Exposure time (s)", value=300.0, min_value=1.0, step=10.0)
    total_time = st.number_input(
        "Total integration time (s)", value=3600.0, min_value=1.0, step=60.0,
        help="Total on-sky time; the number of exposures is total / exposure time.",
    )

with st.sidebar.expander("Wavelength grid"):
    n_wl_points = st.number_input(
        "Wavelength grid points", value=4000, min_value=500, max_value=40000, step=500
    )

with st.sidebar.expander("PSG telluric parameters"):
    use_telluric = st.checkbox(
        "Apply PSG telluric model",
        value=False,
        help="Query the Planetary Spectrum Generator for atmospheric transmittance (requires network access; may be slow).",
    )
    st.caption(
        "Atmospheric model parameters sent to the Planetary Spectrum Generator "
        "when 'Apply PSG telluric model' is enabled."
    )
    psg_observatory_altitude = st.number_input(
        "Observatory altitude (km)",
        value=2.514,
        min_value=0.0,
        max_value=10.0,
        step=0.01,
        format="%.2f",
        help="Altitude of the observatory above sea level (GEOMETRY-OBS-ALTITUDE).",
    )
    psg_zenith_angle = st.number_input(
        "Zenith angle (deg)",
        value=35.0,
        min_value=0.0,
        max_value=85.0,
        step=1.0,
        format="%.1f",
        help="Observation zenith angle. Airmass ≈ sec(zenith angle); 0° = airmass 1.",
    )
    st.caption(f"Airmass ≈ {1.0 / np.cos(np.radians(psg_zenith_angle)):.3f}")
    psg_water_scale = st.number_input(
        "Water-vapor scale",
        value=1.0,
        min_value=0.0,
        max_value=10.0,
        step=0.05,
        format="%.2f",
        help="Multiplicative factor applied to the H₂O abundance (precipitable water vapor).",
    )
    psg_surface_temperature = st.number_input(
        "Surface temperature (K)",
        value=275.0,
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

# ---------------------------------------------------------------------------
# Sidebar - post-processing
# ---------------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("Post-Processing")

vsini = st.sidebar.number_input(
    "v sin i (km/s) - Rotational Broadening",
    min_value=0.0,
    max_value=200.0,
    value=0.0,
    step=1.0,
    help="Rotationally broaden the spectrum. Set to 0 to skip.",
)

u1 = st.sidebar.number_input(
    "Limb-darkening u₁",
    min_value=0.0,
    max_value=1.0,
    value=0.0,
    step=0.05,
    help="Linear limb-darkening coefficient for rotational broadening kernel.",
)

u2 = st.sidebar.number_input(
    "Limb-darkening u₂",
    min_value=0.0,
    max_value=1.0,
    value=0.0,
    step=0.05,
    help="Quadratic limb-darkening coefficient for rotational broadening kernel.",
)

rv = st.sidebar.number_input(
    "Radial Velocity (km/s)",
    min_value=-500.0,
    max_value=500.0,
    value=0.0,
    step=1.0,
    help="Doppler-shift the spectrum by this radial velocity.",
)

norm_scalar = st.sidebar.number_input(
    "Normalization scalar",
    min_value=0.0,
    value=1.0,
    step=0.1,
    format="%.4f",
    help="Multiply the final flux by this scalar (e.g. to match a data spectrum's flux level).",
)

# ---------------------------------------------------------------------------
# Sidebar - data & photometry
# ---------------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.subheader("Data & Photometry")

DATA_PATH = st.sidebar.text_input(
    "Data file path",
    value="/Users/johnny/Documents/GitHub/UTREU/Gollum-streamlit/2mass0559_59.dat",
    help="Absolute path to the observed spectrum file (whitespace-separated, columns: wavelength, flux).",
)
show_data = st.sidebar.checkbox("Overplot observed data", value=False)

band = st.sidebar.selectbox(
    "Band",
    options=["U", "B", "V", "R", "I", "J", "H", "K"],
    index=5,
    help="Photometric band used to scale the spectrum.",
)
band_mag = st.sidebar.number_input("Band magnitude", value=0, step=1)
show_scaled_photo = st.sidebar.checkbox("Overplot scaled photometry", value=False)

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
        #download=download,
    )

if wl_lo >= wl_hi:
    st.error("Min wavelength must be less than Max wavelength.")
    st.stop()

try:
    spec = load_spectrum(
        model_choice, teff, logg, metallicity, wl_lo, wl_hi, download
    )
except Exception as exc:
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

# Post-processing chain (mirrors gollum show_dashboard order)
processed = spec

# 1. Rotational broadening
if vsini > 0.0:
    try:
        processed = processed.rotationally_broaden(vsini, u1=u1, u2=u2)
    except Exception as exc:
        st.warning(f"Rotational broadening failed: {exc}")

# 2. RV shift
if rv != 0.0:
    try:
        processed = processed.rv_shift(rv)
    except Exception as exc:
        st.warning(f"RV shift failed: {exc}")

wavelength = processed.wavelength.value
flux = processed.flux.value

# 3. Normalize
if normalize:
    peak = np.nanmax(flux)
    if peak != 0:
        flux = flux / peak

# 4. Normalization scalar
flux = flux * norm_scalar

# Plotly figure
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=wavelength,
        y=flux,
        mode="lines",
        name=f"Teff={teff} K  log g={logg}  [M/H]={metallicity}  vsini={vsini:.0f}  RV={rv:+.0f} km/s",
        line=dict(color="#f77f00", width=1.5),
        hovertemplate="λ = %{x:.4f} Å<br>Flux = %{y:.4g}<extra></extra>",
    )
)

flux_label = "Normalized Flux" if normalize else f"Flux ({spec.flux.unit})"

# Observed data overplot
if show_data and DATA_PATH:
    try:
        df_data = pd.read_csv(
            DATA_PATH, sep=r"\s+", comment="#", names=["wave", "flux"]
        )
        # Convert um → Å to match the model wavelength axis
        data_wave = df_data["wave"].values * 1e4
        data_flux = df_data["flux"].values

        # Normalize by 95th percentile (same as gollum show_dashboard)
        p95 = np.nanpercentile(data_flux, 95)
        if p95 != 0:
            data_flux = data_flux / p95

        # Apply same normalization scalar so the user can scale both together
        data_flux = data_flux * norm_scalar

        fig.add_trace(
            go.Scatter(
                x=data_wave,
                y=data_flux,
                mode="lines",
                name="Observed data",
                line=dict(color="#4cc9f0", width=1.0),
                opacity=0.8,
                hovertemplate="λ = %{x:.4f} Å<br>Flux = %{y:.4g}<extra>Data</extra>",
            )
        )
    except FileNotFoundError:
        st.warning(f"Data file not found: {DATA_PATH}")
    except Exception as exc:
        st.warning(f"Could not load data file: {exc}")

# Photometric magnitude
phot = None
try:
    phot = Photometry()
    phot = phot.scale(synth_spec=spec, band=band, mag=band_mag)
except Exception as exc:
    st.warning(f"Could not compute photometric magnitudes: {exc}")

if phot is not None and show_scaled_photo:
    try:
        phot_wave = phot.wavelength.value
        phot_flux = phot.flux.value

        fig.add_trace(
            go.Scatter(
                x=phot_wave,
                y=phot_flux,
                mode="lines",
                name=f"Scaled {band}-band photometry",
                line=dict(color="#f94144", width=1.5),
                hovertemplate="λ = %{x:.4f} Å<br>Flux = %{y:.4g}<extra>Photometry</extra>",
            )
        )
    except Exception as exc:
        st.warning(f"Could not overplot scaled photometry: {exc}")

fig.update_layout(
    title=dict(
        text=f"{model_choice}  |  Teff = {teff} K  |  log g = {logg}  |  [M/H] = {metallicity}",
        font=dict(size=16),
    ),
    xaxis=dict(title="Wavelength (Å)", showgrid=True, gridcolor="#2e2e2e"),
    yaxis=dict(title=flux_label, showgrid=True, gridcolor="#2e2e2e"),
    template="plotly_dark",
    hovermode="x unified",
    height=520,
    legend=dict(orientation="h", y=-0.15),
)

# ---------------------------------------------------------------------------
# ETC pipeline helpers (Signal / Noise / SNR) - mirrors notebooks/testfive.ipynb
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Querying PSG telluric model…")
def query_telluric_curve(band_specs, psg_params):
    """Query the PSG telluric model per band and stitch into a single curve.

    ``band_specs`` is a tuple of ``(band, lo_um, hi_um, R)`` entries.
    ``psg_params`` is a tuple of ``(keyword, value)`` pairs forwarded to
    :func:`query_telluric_model` (e.g. observatory altitude, zenith angle,
    water-vapor scale). Returns ``(wave_um, transmittance)`` numpy arrays, or
    ``(None, None)`` on failure.
    """
    extra_kwargs = dict(psg_params)
    chunks = []
    for bnd, lo, hi, R in band_specs:
        try:
            telluric = query_telluric_model(
                range_start=lo, range_end=hi, range_unit="um", resolution=R,
                **extra_kwargs,
            )
            wave_col = telluric.columns[0]
            total_col = "Total" if "Total" in telluric.columns else telluric.columns[1]
            chunks.append(
                (
                    telluric[wave_col].to_numpy(dtype=float),
                    telluric[total_col].to_numpy(dtype=float),
                )
            )
        except Exception:
            continue

    if not chunks:
        return None, None

    chunks.sort(key=lambda wt: wt[0].min())
    wave = np.concatenate([wt[0] for wt in chunks])
    trans = np.concatenate([wt[1] for wt in chunks])
    order = np.argsort(wave)
    return wave[order], trans[order]

def build_etc_figure(wl_grid_um, values, magnitude_array, mags_to_plot, band_info_dict, ylabel, title, mag_label="mag"):
    """Build a notebook-style plotly figure of an ETC quantity vs wavelength."""
    etc_fig = go.Figure()
    for mag in mags_to_plot:
        i = int(np.argmin(np.abs(magnitude_array - mag)))
        etc_fig.add_trace(
            go.Scatter(
                x=wl_grid_um,
                y=values[i],
                mode="lines",
                name=f"{mag_label} = {magnitude_array[i]:.1f}",
                hovertemplate="λ = %{x:.4f} μm<br>" + ylabel + " = %{y:.4g}<extra></extra>",
            )
        )

    # Shade each band's wavelength range and label it.
    for bnd, info in band_info_dict.items():
        lo, hi = info["wl_range_um"]
        etc_fig.add_vrect(
            x0=lo, x1=hi,
            fillcolor=info["color"], opacity=0.12, line_width=0,
            annotation_text=bnd, annotation_position="top",
            annotation=dict(font=dict(color=info["color"], size=14)),
        )

    etc_fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis=dict(title="Wavelength (μm)", showgrid=True, gridcolor="#2e2e2e"),
        yaxis=dict(title=ylabel, type="log", showgrid=True, gridcolor="#2e2e2e"),
        template="plotly_dark",
        hovermode="x unified",
        height=560,
        legend=dict(orientation="h", y=-0.18),
    )
    return etc_fig

def build_noise_components_figure(wl_grid_um, total_noise, components, band_info_dict, title):
    """Plot total noise and each individual noise component vs wavelength (one magnitude)."""
    noise_fig = go.Figure()
    noise_fig.add_trace(
        go.Scatter(
            x=wl_grid_um,
            y=total_noise,
            mode="lines",
            name="Total",
            line=dict(color="#ffffff", width=2.5),
            hovertemplate="λ = %{x:.4f} μm<br>Total = %{y:.4g} e⁻<extra></extra>",
        )
    )

    component_colors = {
        "Shot": "#f94144",
        "Background": "#f9c74f",
        "Read": "#90be6d",
        "Dark current": "#577590",
    }
    for name, values in components.items():
        noise_fig.add_trace(
            go.Scatter(
                x=wl_grid_um,
                y=values,
                mode="lines",
                name=name,
                line=dict(color=component_colors.get(name), width=1.5),
                hovertemplate="λ = %{x:.4f} μm<br>" + name + " = %{y:.4g} e⁻<extra></extra>",
            )
        )

    # Shade each band's wavelength range and label it.
    for bnd, info in band_info_dict.items():
        lo, hi = info["wl_range_um"]
        noise_fig.add_vrect(
            x0=lo, x1=hi,
            fillcolor=info["color"], opacity=0.12, line_width=0,
            annotation_text=bnd, annotation_position="top",
            annotation=dict(font=dict(color=info["color"], size=14)),
        )

    noise_fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis=dict(title="Wavelength (μm)", showgrid=True, gridcolor="#2e2e2e"),
        yaxis=dict(title="Noise (e⁻)", type="log", showgrid=True, gridcolor="#2e2e2e"),
        template="plotly_dark",
        hovermode="x unified",
        height=560,
        legend=dict(orientation="h", y=-0.18),
    )
    return noise_fig

def build_snr_vs_mag_figure(magnitude_array, snr_per_band, band_info_dict, title, mag_label="mag"):
    """Plot SNR as a function of magnitude, one curve per band (mirrors testfour.ipynb)."""
    snr_mag_fig = go.Figure()
    for bnd, info in band_info_dict.items():
        if bnd not in snr_per_band:
            continue
        snr_mag_fig.add_trace(
            go.Scatter(
                x=magnitude_array,
                y=snr_per_band[bnd],
                mode="lines+markers",
                name=bnd,
                line=dict(color=info["color"], width=2),
                marker=dict(size=5),
                hovertemplate=mag_label + " = %{x:.2f}<br>SNR = %{y:.4g}<extra>" + bnd + "</extra>",
            )
        )

    snr_mag_fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis=dict(title=mag_label, showgrid=True, gridcolor="#2e2e2e"),
        yaxis=dict(title="SNR", type="log", showgrid=True, gridcolor="#2e2e2e"),
        template="plotly_dark",
        hovermode="x unified",
        height=560,
        legend=dict(orientation="h", y=-0.18),
    )
    return snr_mag_fig

def compute_etc():
    """Run the full ETC pipeline and return a dict of arrays for plotting."""
    if not etc_bands:
        raise ValueError("Select at least one band in the ETC sidebar section.")

    magnitude_array = np.arange(mag_min, mag_max + mag_step / 2.0, mag_step)
    if magnitude_array.size == 0:
        raise ValueError("Magnitude range is empty; check the min/max/step values.")

    # Per-band properties (read from the selected instrument's JSON config).
    band_info_dict = {}
    for bnd in etc_bands:
        bcfg = instrument_bands_info[bnd]
        lo = float(bcfg["wl_range_lo_um"])
        hi = float(bcfg["wl_range_hi_um"])
        band_info_dict[bnd] = {
            "wl_center_angstroms": float(bcfg["wl_center_angstroms"]) * u.angstrom,
            "wl_center_um": float(bcfg["wl_center_um"]),
            "wl_range_um": (lo, hi),
            "color": bcfg.get("color", "#888888"),
            "R": int(bcfg["R"]),
            "emissivity": float(bcfg["emissivity"]),
        }

    # Full wavelength span over which the ETC quantities are evaluated, derived
    # from the selected bands' coverage.
    etc_wl_lo_um = min(info["wl_range_um"][0] for info in band_info_dict.values())
    etc_wl_hi_um = max(info["wl_range_um"][1] for info in band_info_dict.values())

    wl_grid_um = np.linspace(etc_wl_lo_um, etc_wl_hi_um, int(n_wl_points))
    wl_grid_angstroms = wl_grid_um * 1e4 * u.angstrom

    # Instrument throughput.
    csv_path = THROUGHPUT_DIR / etc_instrument / f"{etc_instrument}_Throughput.csv"
    throughput_df = load_throughput_data(csv_path)
    throughput_fmt = format_throughput_data(throughput_df, bands=list(band_info_dict.keys()))

    # Optional telluric transmittance (removes the static atmosphere row to avoid double counting).
    telluric_wave_um = telluric_trans = None
    if use_telluric:
        band_specs = tuple(
            (bnd, info["wl_range_um"][0], info["wl_range_um"][1], info["R"])
            for bnd, info in band_info_dict.items()
        )
        psg_params = (
            ("observatory_altitude", float(psg_observatory_altitude)),
            ("altitude_unit", "km"),
            ("zenith_angle", float(psg_zenith_angle)),
            ("water_scale", float(psg_water_scale)),
            ("surface_temperature", float(psg_surface_temperature)),
        )
        if psg_override_pressure:
            psg_params = psg_params + (("surface_pressure", float(psg_surface_pressure)),)
        telluric_wave_um, telluric_trans = query_telluric_curve(band_specs, psg_params)
        if telluric_wave_um is not None:
            atm_mask = throughput_fmt["Object"] == "Atmosphere"
            throughput_fmt.loc[atm_mask, list(band_info_dict.keys())] = 1.0

    total_throughput = get_throughput_per_band(throughput_fmt, bands=list(band_info_dict.keys()))
    for bnd in band_info_dict:
        band_info_dict[bnd]["total_band_throughput"] = total_throughput.loc["total_band_throughput", bnd]

    # Assign each wavelength point to the band whose range contains it.
    band_of_wl = np.full(int(n_wl_points), None, dtype=object)
    for bnd in band_info_dict:
        lo, hi = band_info_dict[bnd]["wl_range_um"]
        band_of_wl[(wl_grid_um >= lo) & (wl_grid_um <= hi)] = bnd

    def map_prop(key):
        mapped = np.full(int(n_wl_points), np.nan)
        for bnd in band_info_dict:
            mapped[band_of_wl == bnd] = band_info_dict[bnd][key]
        return mapped

    band_total_wl = map_prop("total_band_throughput")
    resolving_power_wl = map_prop("R")
    emissivity_wl = map_prop("emissivity")

    if telluric_wave_um is not None:
        telluric_wl = np.interp(wl_grid_um, telluric_wave_um, telluric_trans, left=1.0, right=1.0)
    else:
        telluric_wl = np.ones_like(wl_grid_um)
    band_total_wl = band_total_wl * telluric_wl

    # Synthetic spectrum spanning the full ETC wavelength range (same stellar params).
    etc_spec = load_spectrum(
        model_choice, teff, logg, metallicity,
        etc_wl_lo_um * 1e4, etc_wl_hi_um * 1e4, download,
    )

    flux_wl = calculate_flux_for_magnitudes_array(
        synth_spec=etc_spec,
        bands=band_info_dict,
        mag_range=magnitude_array,
        anchor_band=etc_anchor_band,
        wavelengths=wl_grid_um,
    )

    # Exposure bookkeeping.
    num_exposures = total_time / exposure_time
    integration_time = total_time * u.s

    signal_wl = calculate_signal(
        band_total=band_total_wl,
        flux=flux_wl,
        telescope_area=telescope_area * u.cm ** 2,
        integration_time=integration_time,
        resolving_power=resolving_power_wl,
    )
    signal_vals = np.asarray(getattr(signal_wl, "value", signal_wl), dtype=float)

    read_noise = calculate_read_noise(
        num_exposures=num_exposures,
        num_pix=num_pixels,
        read_noise_per_pixel_per_exposure=read_noise_per_pixel,
    )
    dark_current_noise = calculate_dark_current_noise(
        dark_current=dark_current,
        integration_time=integration_time,
        num_pix=num_pixels,
    )
    background_noise_wl = calculate_background_noise(
        wavelength=wl_grid_angstroms,
        telescope_temp=telescope_temp * u.K,
        band_total=band_total_wl,
        integration_time=integration_time,
        num_pix=num_pixels,
        emissivity=emissivity_wl,
        resolving_power=resolving_power_wl,
        etendue=etendue * u.sr * u.cm ** 2,
        telescope_area=telescope_area * u.cm ** 2,
    )

    # Individual noise variances (e^-2). The helpers return squared noise, so the
    # total noise is the quadrature sum (sqrt of the sum of these variances).
    shot_var = np.asarray(calculate_shot_noise(signal_wl).value, dtype=float)
    background_var = np.asarray(background_noise_wl.value, dtype=float)
    read_var = float(read_noise)
    dark_var = float(dark_current_noise.value)

    total_noise_wl = np.sqrt(shot_var + background_var + read_var + dark_var)

    # Each noise component (e^-), broadcast to (n_mags, n_wl) so it can be plotted
    # per magnitude alongside the total noise in the Noise tab. Only shot noise is
    # magnitude-dependent; the others are constant across magnitude.
    n_mags = magnitude_array.size
    n_wl = int(n_wl_points)
    noise_components = {
        "Shot": np.sqrt(np.broadcast_to(shot_var, (n_mags, n_wl))),
        "Background": np.sqrt(np.broadcast_to(background_var, (n_mags, n_wl))),
        "Read": np.sqrt(np.broadcast_to(read_var, (n_mags, n_wl))),
        "Dark current": np.sqrt(np.broadcast_to(dark_var, (n_mags, n_wl))),
    }

    snr_wl = calculate_SNR(signal_vals, total_noise_wl)

    # Per-band SNR vs magnitude: aggregate the per-wavelength SNR within each band's
    # wavelength range (mirrors the SNR-vs-magnitude curves in testfour.ipynb).
    snr_per_band = {}
    for bnd in band_info_dict:
        mask = band_of_wl == bnd
        if mask.any():
            snr_per_band[bnd] = np.nanmedian(snr_wl[:, mask], axis=1)
        else:
            snr_per_band[bnd] = np.full(magnitude_array.shape, np.nan)

    mags_to_plot = magnitude_array[:: max(int(mag_skip), 1)]

    return {
        "wl_grid_um": wl_grid_um,
        "magnitude_array": magnitude_array,
        "mags_to_plot": mags_to_plot,
        "band_info_dict": band_info_dict,
        "signal": signal_vals,
        "noise": total_noise_wl,
        "noise_components": noise_components,
        "snr": snr_wl,
        "snr_per_band": snr_per_band,
        "telluric_applied": telluric_wave_um is not None,
        "anchor_band": etc_anchor_band,
    }

# ---------------------------------------------------------------------------
# Dashboard tabs
# ---------------------------------------------------------------------------
tab_spectrum, tab_signal, tab_noise, tab_snr, tab_snr_mag, tab_readme = st.tabs(
    ["Spectrum", "Signal", "Noise", "SNR", "SNR vs Mag", "Readme"]
)

with tab_spectrum:
    st.plotly_chart(fig, width='stretch', key="spectrum_chart")

    # Parameter summary
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Model", model_choice)
    col2.metric("Teff", f"{teff} K")
    col3.metric("log g", f"{logg}")
    col4.metric("Metallicity", f"{metallicity}")
    col5.metric("v sin i", f"{vsini:.0f} km/s")

    col6, col7, col8, col9 = st.columns(4)
    col6.metric("RV", f"{rv:+.0f} km/s")
    col7.metric("λ min", f"{wl_lo:.1f} Å")
    col8.metric("λ max", f"{wl_hi:.1f} Å")
    col9.metric("Scalar", f"{norm_scalar:.4f}")

    col10, col11 = st.columns(2)
    col10.metric("Band", band)
    col11.metric("Band mag", f"{band_mag:.1f}")

    # Raw data table (expandable)
    with st.expander("View spectrum data table"):
        df_display = pd.DataFrame({"Wavelength (Å)": wavelength, flux_label: flux})
        st.dataframe(df_display, width='stretch')

# Run the ETC pipeline once; reuse the result across the Signal/Noise/SNR tabs.
etc_result = None
etc_error = None
try:
    etc_result = compute_etc()
except Exception as exc:
    etc_error = str(exc)

etc_title_suffix = (
    f"{etc_instrument}  |  {model_choice}  |  Teff = {teff} K  |  log g = {logg}  |  [M/H] = {metallicity}"
)

with tab_signal:
    if etc_result is not None:
        st.plotly_chart(
            build_etc_figure(
                etc_result["wl_grid_um"], etc_result["signal"],
                etc_result["magnitude_array"], etc_result["mags_to_plot"],
                etc_result["band_info_dict"], "Signal (e⁻)",
                f"Signal vs Wavelength  |  {etc_title_suffix}",
                mag_label=f"{etc_result['anchor_band']}-mag",
            ),
            width='stretch',
            key="signal_chart",
        )
        if not etc_result["telluric_applied"]:
            st.caption("Telluric model not applied (enable it in the ETC sidebar section).")
    else:
        st.error(f"Could not compute ETC quantities: {etc_error}")

with tab_noise:
    if etc_result is not None:
        show_noise_components = st.checkbox(
            "Show individual noise components",
            value=False,
            key="noise_components_toggle",
            help="Overlay shot, background, read, and dark-current noise alongside the total noise for a single magnitude.",
        )
        if show_noise_components:
            mag_array = etc_result["magnitude_array"]
            noise_mag_label = f"{etc_result['anchor_band']}-mag"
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
                    etc_result["wl_grid_um"],
                    etc_result["noise"][mag_idx],
                    {
                        name: arr[mag_idx]
                        for name, arr in etc_result["noise_components"].items()
                    },
                    etc_result["band_info_dict"],
                    f"Noise components @ {noise_mag_label} = {mag_array[mag_idx]:.2f}  |  {etc_title_suffix}",
                ),
                width='stretch',
                key="noise_components_chart",
            )
        else:
            st.plotly_chart(
                build_etc_figure(
                    etc_result["wl_grid_um"], etc_result["noise"],
                    etc_result["magnitude_array"], etc_result["mags_to_plot"],
                    etc_result["band_info_dict"], "Noise (e⁻)",
                    f"Noise vs Wavelength  |  {etc_title_suffix}",
                    mag_label=f"{etc_result['anchor_band']}-mag",
                ),
                width='stretch',
                key="noise_chart",
            )
    else:
        st.error(f"Could not compute ETC quantities: {etc_error}")

with tab_snr:
    if etc_result is not None:
        st.plotly_chart(
            build_etc_figure(
                etc_result["wl_grid_um"], etc_result["snr"],
                etc_result["magnitude_array"], etc_result["mags_to_plot"],
                etc_result["band_info_dict"], "SNR",
                f"SNR vs Wavelength  |  {etc_title_suffix}",
                mag_label=f"{etc_result['anchor_band']}-mag",
            ),
            width='stretch',
            key="snr_chart",
        )
    else:
        st.error(f"Could not compute ETC quantities: {etc_error}")

with tab_snr_mag:
    if etc_result is not None:
        st.plotly_chart(
            build_snr_vs_mag_figure(
                etc_result["magnitude_array"], etc_result["snr_per_band"],
                etc_result["band_info_dict"],
                f"SNR vs Magnitude  |  {etc_title_suffix}",
                mag_label=f"{etc_result['anchor_band']}-mag",
            ),
            width='stretch',
            key="snr_mag_chart",
        )
        st.caption(
            "Per-band SNR is the median of the per-wavelength SNR within each band's range."
        )
    else:
        st.error(f"Could not compute ETC quantities: {etc_error}")

with tab_readme:
    st.markdown("""
    ## Readme
    This ETC (Exposure Time Calculator) allows you to simulate the expected signal, noise, and SNR for a given astronomical observation setup.
    - **Spectrum Tab:** Displays the synthetic spectrum based on the selected model and parameters.
    - **Signal Tab:** Shows the expected signal in electrons as a function of wavelength.
    - **Noise Tab:** Shows the total noise, including read noise, dark current, and background noise.
    - **SNR Tab:** Displays the signal-to-noise ratio across the wavelength range.
    - **SNR vs Mag Tab:** Displays the per-band signal-to-noise ratio as a function of magnitude.
    - **Readme Tab:** Provides this information.
    """)