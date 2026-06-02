from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from gollum.sonora import SonoraSpectrum
import astropy.units as u

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="Sonora Spectrum Explorer", layout="wide")
st.title("Sonora-Bobcat Spectrum Explorer")
st.markdown(
    "Interactively explore brown-dwarf model spectra from the "
    "[Sonora-Bobcat 2021](https://zenodo.org/record/5063476) grid using **gollum**."
)

# ── Sidebar – model parameters ────────────────────────────────────────────────
st.sidebar.header("Model Parameters")

MODEL_PATH = st.sidebar.text_input(
    "Sonora-Bobcat model path",
    value="/Users/johnny/Documents/GitHub/UTREU/gollum_models/raw/SonoraBobcat2021/",
    help="Absolute path to the directory containing the Sonora-Bobcat model files.",
)

teff = st.sidebar.slider(
    "Teff (K) - Effective Temperature",
    min_value=200,
    max_value=2400,
    value=1000,
    step=100,
)

logg = st.sidebar.select_slider(
    "log g - Surface Gravity",
    options=[3.25, 3.50, 3.75, 4.00, 4.25, 4.50, 4.75, 5.00, 5.25, 5.50],
    value=5.00,
)

metallicity = st.sidebar.select_slider(
    "Metallicity [M/H]",
    options=[-0.5, 0.0, 0.5],
    value=0.0,
)

st.sidebar.markdown("---")
st.sidebar.subheader("Wavelength Range (Angstrom)")
wl_lo = st.sidebar.number_input("Min wavelength (Angstrom)", value=12828.540, min_value=0.1, max_value=50000.0, step=0.1, format="%.2f")
wl_hi = st.sidebar.number_input("Max wavelength (Angstrom)", value=13017.402, min_value=0.2, max_value=50000.0, step=0.1, format="%.2f")

normalize = st.sidebar.checkbox("Normalize spectrum", value=True)

# ── Load & plot spectrum ──────────────────────────────────────────────────────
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

# Extract wavelength and flux
wavelength = spec.wavelength.value   # µm
flux = spec.flux.value

if flux.size == 0:
    st.error(
        f"The model returned an empty spectrum for the selected wavelength range "
        f"({wl_lo}–{wl_hi} µm). Try widening the range or choosing a different Teff."
    )
    st.stop()

# Optionally normalize
if normalize:
    peak = np.nanmax(flux)
    if peak != 0:
        flux = flux / peak

# ── Plotly figure ─────────────────────────────────────────────────────────────
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=wavelength,
        y=flux,
        mode="lines",
        name=f"Teff={teff} K  log g={logg}  [M/H]={metallicity}",
        line=dict(color="#f77f00", width=1.5),
        hovertemplate="λ = %{x:.4f} µm<br>Flux = %{y:.4e}<extra></extra>",
    )
)

flux_label = "Normalized Flux" if normalize else f"Flux ({spec.flux.unit})"

fig.update_layout(
    title=dict(
        text=f"Sonora-Bobcat Model  |  Teff = {teff} K  |  log g = {logg}  |  [M/H] = {metallicity}",
        font=dict(size=16),
    ),
    xaxis=dict(title="Wavelength (µm)", showgrid=True, gridcolor="#2e2e2e"),
    yaxis=dict(title=flux_label, showgrid=True, gridcolor="#2e2e2e"),
    template="plotly_dark",
    hovermode="x unified",
    height=520,
    legend=dict(orientation="h", y=-0.15),
)

st.plotly_chart(fig, use_container_width=True)

# ── Parameter summary ─────────────────────────────────────────────────────────
st.markdown("---")
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Teff", f"{teff} K")
col2.metric("log g", f"{logg}")
col3.metric("Metallicity", f"{metallicity}")
col4.metric("λ min", f"{wl_lo:.2f} µm")
col5.metric("λ max", f"{wl_hi:.2f} µm")

# ── Raw data table (expandable) ───────────────────────────────────────────────
with st.expander("📄 View spectrum data table"):
    import pandas as pd
    df_display = pd.DataFrame({"Wavelength (µm)": wavelength, flux_label: flux})
    st.dataframe(df_display, use_container_width=True)