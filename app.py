from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gollum.sonora import SonoraSpectrum
import astropy.units as u

from muler.utilities import photometry as Photometry

# Page config
st.set_page_config(page_title="Sonora Spectrum Explorer", layout="wide")
st.title("Sonora-Bobcat Spectrum Explorer")
st.markdown(
    "Interactively explore brown-dwarf model spectra from the "
    "[Sonora-Bobcat 2021](https://zenodo.org/record/5063476) grid using **gollum**."
)

# Sidebar – model parameters
st.sidebar.header("Model Parameters")

MODEL_PATH = st.sidebar.text_input(
    "Sonora-Bobcat model path",
    value="/Users/johnny/Documents/GitHub/UTREU/gollum_models/raw/SonoraBobcat2021/",
    help="Absolute path to the directory containing the Sonora-Bobcat model files.",
)

DATA_PATH = st.sidebar.text_input(
    "Data file path",
    value="/Users/johnny/Documents/GitHub/UTREU/Gollum-streamlit/2mass0559_59.dat",
    help="Absolute path to the observed spectrum file (whitespace-separated, columns: wavelength, flux).",
)
show_data = st.sidebar.checkbox("Overplot observed data", value=True)

band = st.sidebar.selectbox(
    "Band",
    options=["J", "H", "K"],
    help="Choose a band to set the default wavelength range. You can further customize the range with the fields below.",
)

band_mag = st.sidebar.number_input(
    "Band magnitude",
    value=0,
    step=1,
)
show_scaled_photo = st.sidebar.checkbox("Overplot scaled photometry", value=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Wavelength Range (Angstrom)")
wl_lo = st.sidebar.number_input("Min wavelength (Angstrom)", value=12828.540, min_value=0.1, max_value=50000.0, step=0.1, format="%.2f")
wl_hi = st.sidebar.number_input("Max wavelength (Angstrom)", value=13017.402, min_value=0.2, max_value=50000.0, step=0.1, format="%.2f")

normalize = st.sidebar.checkbox("Normalize spectrum", value=True)
st.sidebar.markdown("---")

teff = st.sidebar.number_input(
    "Teff (K) - Effective Temperature",
    min_value=200,
    max_value=2400,
    value=1000,
    step=100,
)

logg = st.sidebar.number_input(
    "log g - Surface Gravity",
    #options=[3.25, 3.50, 3.75, 4.00, 4.25, 4.50, 4.75, 5.00, 5.25, 5.50],
    step=0.25,
    value=5.00,
)

metallicity = st.sidebar.number_input(
    "Metallicity [M/H]",
    #options=[-0.5, 0.0, 0.5],
    min_value=-0.5,
    max_value=0.5,
    step=0.5,
    value=0.0,
)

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

# Load & plot spectrum
@st.cache_resource(show_spinner="Loading Sonora spectrum…")
def load_spectrum(teff, logg, metallicity, wl_lo, wl_hi, path):
    """Return a SonoraSpectrum (optionally cached by Streamlit)."""
    return SonoraSpectrum(
        teff=teff,
        logg=logg,
        metallicity=metallicity,
        wl_lo=wl_lo,
        wl_hi=wl_hi,
        path=path,
    )

if wl_lo >= wl_hi:
    st.error("Min wavelength must be less than Max wavelength.")
    st.stop()

try:
    spec = load_spectrum(teff, logg, metallicity, wl_lo, wl_hi, MODEL_PATH)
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

fig.update_layout(
    title=dict(
        text=f"Sonora-Bobcat Model  |  Teff = {teff} K  |  log g = {logg}  |  [M/H] = {metallicity}",
        font=dict(size=16),
    ),
    xaxis=dict(title="Wavelength (Å)", showgrid=True, gridcolor="#2e2e2e"),
    yaxis=dict(title=flux_label, showgrid=True, gridcolor="#2e2e2e"),
    template="plotly_dark",
    hovermode="x unified",
    height=520,
    legend=dict(orientation="h", y=-0.15),
)

st.plotly_chart(fig, use_container_width=True)

# Photometric magnitude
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
                mode="markers",
                name=f"Scaled {band}-band photometry",
                marker=dict(color="#f94144", size=10, symbol="diamond"),
                hovertemplate="λ = %{x:.4f} Å<br>Flux = %{y:.4g}<extra>Photometry</extra>",
            )
        )
        st.plotly_chart(fig, use_container_width=True)
    except Exception as exc:
        st.warning(f"Could not overplot scaled photometry: {exc}")

# Parameter summary
st.markdown("---")
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Teff", f"{teff} K")
col2.metric("log g", f"{logg}")
col3.metric("Metallicity", f"{metallicity}")
col4.metric("v sin i", f"{vsini:.0f} km/s")
col5.metric("RV", f"{rv:+.0f} km/s")

col6, col7, col8 = st.columns(3)
col6.metric("λ min", f"{wl_lo:.1f} Å")
col7.metric("λ max", f"{wl_hi:.1f} Å")
col8.metric("Scalar", f"{norm_scalar:.4f}")

#col9, col10, col11 = st.columns(3)
col9, col10 = st.columns(2)
col9.metric("Band", band)
col10.metric("Band mag", f"{band_mag:.1f}")
#col11.metric("Scaled Photometry", f"{phot:.4g}")

# Raw data table (expandable)
with st.expander("View spectrum data table"):
    df_display = pd.DataFrame({"Wavelength (Å)": wavelength, flux_label: flux})
    st.dataframe(df_display, use_container_width=True)