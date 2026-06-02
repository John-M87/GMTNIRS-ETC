"""
CI Tau MIRI Spectrum Explorer — Streamlit app (Milestone 3)
Johnny McCaskill, CS 4379G Final Project, Spring 2026.

Run: streamlit run app.py
"""
from __future__ import annotations

import re
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import gaussian_kde
import streamlit as st

from iSLAT.Modules.DataTypes import MoleculeDict
from iSLAT.Modules.DataTypes import Intensity
from iSLAT.Modules.DataTypes.MoleculeLineList import MoleculeLineList
from iSLAT.Modules.DataProcessing.LineListMaker import LineListMaker
from iSLAT.Modules.FileHandling import example_data_folder_path, hitran_data_folder_path
from iSLAT.Modules.FileHandling.iSLATFileHandling import (
    read_default_csv,
    read_default_molecule_parameters,
)
from iSLAT.Constants import WAVELENGTH_RANGE as _ISLAT_WAVE_RANGE

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PIXEL_RES = 0.001  # μm — must match global_model_pixel_res

# Colour palette — cycles if more than 10 molecules are active
_PALETTE = [
    "#1f77b4", "#2ca02c", "#d62728", "#ff7f0e", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]

# Per-molecule defaults and display labels are loaded from iSLAT's own config
# files at startup.  The module-level names are populated after par_files are
# discovered (see the "Load static data" section below).
_MOL_DEFAULTS:   dict[str, dict] = {}
_DEFAULT_PARAMS: dict            = {}
_MOL_LABELS:     dict[str, str]  = {}
_DEFAULT_ACTIVE: list[str]       = []

# ---------------------------------------------------------------------------
# iSLAT default config loader
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _load_islat_defaults() -> tuple:
    """Read iSLAT's default.csv and DefaultMoleculeParameters.json.

    Returns
    -------
    mol_defaults : dict[str, dict]
        Per-species slab parameters (T, logN, R, fwhm, broad, rv_shift).
    fallback_params : dict
        Generic fallback for species not listed in default.csv.
    mol_labels : dict[str, str]
        Display labels from iSLAT (e.g. "H$_2$O").
    default_active : list[str]
        Species IDs marked Vis=True in default.csv.
    """
    raw = read_default_csv()               # mol_name -> row dict (values are strings)
    fp  = read_default_molecule_parameters()  # global fallback dict

    mol_defaults:   dict[str, dict] = {}
    mol_labels:     dict[str, str]  = {}
    default_active: list[str]       = []

    for mol_name, row in raw.items():
        try:
            n_mol = float(row.get("N_Mol", 1e17))
            logN  = float(np.log10(n_mol)) if n_mol > 0 else float(fp.get("scale_exponent", 16))
            _vis = row.get("Vis", "False").strip().lower() in ("true", "1", "yes")
            mol_defaults[mol_name] = {
                "T":        float(row.get("Temp",     fp.get("t_kin",       500))),
                "logN":     logN,
                "R":        float(row.get("Rad",      fp.get("radius_init", 0.3))),
                "fwhm":     float(row.get("FWHM",     160.0)),
                "broad":    float(row.get("Broad",    1.0)),
                "rv_shift": float(row.get("RV Shift", 0.0)),
                "vis":      _vis,
            }
            mol_labels[mol_name] = row.get("Molecule Label", mol_name)
            if _vis:
                default_active.append(mol_name)
        except (ValueError, TypeError):
            continue

    fallback_params: dict = {
        "T":        float(fp.get("t_kin",         500)),
        "logN":     float(fp.get("scale_exponent", 16)),
        "R":        float(fp.get("radius_init",    0.3)),
        "fwhm":     160.0,
        "broad":    1.0,
        "rv_shift": 0.0,
    }
    return mol_defaults, fallback_params, mol_labels, default_active


# ---------------------------------------------------------------------------
# Par-file discovery — dynamic, driven by what is actually on disk
# ---------------------------------------------------------------------------
def _mol_id_from_stem(stem: str) -> str | None:
    """Extract a molecule ID from a .par filename stem, or None if ambiguous."""
    last = stem.split("_")[-1]
    # Must start with a letter and contain only letters + digits (no hyphens/dots)
    if not re.match(r"^[A-Za-z][A-Za-z0-9]*$", last):
        return None
    # Skip generic/version tokens that aren't molecule names
    if last.lower() in {"par", "copy", "v1", "v2", "v3", "combined", "um"}:
        return None
    return last


@st.cache_data(show_spinner=False)
def discover_par_files() -> dict[str, str]:
    """Return an ordered dict of mol_id -> absolute file path for every
    recognised .par file in the iSLAT HITRAN data folder."""
    found: dict[str, str] = {}
    for p in sorted(hitran_data_folder_path.glob("*.par")):
        mol_id = _mol_id_from_stem(p.stem)
        if mol_id and mol_id not in found:
            found[mol_id] = str(p)
    return found


# ---------------------------------------------------------------------------
# Cached data loaders
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="Running batch intensity sweep…")
def run_intensity_batch(
    species_id: str,
    file_path: str,
    wmin: float,
    wmax: float,
    T_arr: tuple,
    N_arr: tuple,
    dv: float,
) -> tuple:
    """Load a line list and run calc_intensity_batch for the given 1-D param arrays.

    Returns (wavelengths, batch_result) where batch_result has shape
    (n_conditions, n_lines).  Arrays are passed as tuples so they are
    hashable for st.cache_data.
    """
    ll = MoleculeLineList(molecule_id=species_id, filename=file_path,
                          wavelength_range=(wmin, wmax))
    intens = Intensity(ll)
    T_np = np.asarray(T_arr, dtype=float)
    N_np = np.asarray(N_arr, dtype=float)
    dv_np = np.full_like(T_np, dv)
    result = intens.calc_intensity_batch(T_np, N_np, dv_np)  # (n_cond, n_lines)
    wl = ll.get_wavelengths()
    return wl, result


@st.cache_data(show_spinner="Loading observed spectrum…")
def load_observed() -> pd.DataFrame:
    df = pd.read_csv(example_data_folder_path / "CITau_MIRI_Banzatti+2023b.csv")
    df = df.dropna().drop_duplicates(subset="wave").sort_values("wave").reset_index(drop=True)
    df["snr"] = df["flux"] / df["err"]
    return df


@st.cache_data(show_spinner="Loading line catalog…")
def load_mol_lines(mol_id: str, file_path: str, wmin: float, wmax: float) -> pd.DataFrame:
    """Load and filter a HITRAN/HITEMP line list for the given molecule."""
    ll = MoleculeLineList(molecule_id=mol_id, filename=file_path)
    df = LineListMaker(ll).df.copy()
    df = df[(df["lam"] >= wmin) & (df["lam"] <= wmax) & (df["a_stein"] > 0)].copy()
    if "lev_up" in df.columns:
        df["vib_up"]  = df["lev_up"].str.split("|", n=1).str[0]
        df["vib_low"] = df["lev_low"].str.split("|", n=1).str[0]
        df["band"]    = df["vib_up"] + " → " + df["vib_low"]
    df["log_a_stein"] = np.log10(df["a_stein"])
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Cached model builder — re-runs only when the molecule set or distance changes
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Building iSLAT models…")
def build_models(active_mol_tuple: tuple, wave_range: tuple, distance: float, pixel_res: float) -> MoleculeDict:
    """Build a MoleculeDict for the requested set of molecules.

    active_mol_tuple: tuple of (mol_id, file_path) pairs — used as cache key.
    Per-molecule and global parameters are applied externally after retrieval.
    """
    md = MoleculeDict(
        global_distance=distance, global_stellar_rv=0,
        global_wavelength_range=wave_range, global_model_pixel_res=pixel_res,
    )
    cfg: dict[str, dict] = {}
    molecules_data: list[dict] = []
    for slot_id, species_id, file_path in active_mol_tuple:
        defs = _MOL_DEFAULTS.get(species_id, _DEFAULT_PARAMS)
        entry = {
            "Molecule Name": slot_id,
            "temp":          defs["T"],
            "n_mol":         10 ** defs["logN"],
            "radius":        defs["R"],
            "fwhm":          defs["fwhm"],
            "broad":         defs["broad"],
            "color":         "#888888",
            "displaylabel":  _MOL_LABELS.get(species_id, species_id),
            "File Path":     file_path,
        }
        cfg[slot_id] = entry
        molecules_data.append(entry)
    md.load_molecules(molecules_data=molecules_data, initial_molecule_parameters=cfg)
    return md


# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(page_title="CI Tau MIRI Explorer", layout="wide", page_icon="🔭")
st.title("🔭 CI Tau JWST/MIRI Spectrum Explorer")
st.caption(
    "iSLAT slab-model fitting · Data: Banzatti+2023b · "
    "Models: McCaskill et al. (2026)"
)

# ---------------------------------------------------------------------------
# Load static data
# ---------------------------------------------------------------------------
obs      = load_observed()
WMIN, WMAX = float(obs["wave"].min()), float(obs["wave"].max())
par_files  = discover_par_files()   # mol_id -> file path (dynamic, from disk)

# Populate module-level defaults from iSLAT config files (cached after first load)
(
    _MOL_DEFAULTS,
    _DEFAULT_PARAMS,
    _MOL_LABELS,
    _DEFAULT_ACTIVE,
) = _load_islat_defaults()

# ---------------------------------------------------------------------------
# Session-state initialisation
# ---------------------------------------------------------------------------
if "active_mols" not in st.session_state:
    # Load ALL molecules from default.csv; the "Show in spectrum" checkbox
    # for each one defaults to the Vis column value from default.csv.
    st.session_state.active_mols = [
        (f"{m}#1", m) for m in _MOL_DEFAULTS if m in par_files
    ]
elif st.session_state.active_mols and isinstance(st.session_state.active_mols[0], str):
    # Migrate old format list[str] -> list[(slot_id, species)]
    st.session_state.active_mols = [(f"{m}#1", m) for m in st.session_state.active_mols]

# Drop any molecules whose par file has since disappeared
st.session_state.active_mols = [
    (sid, sp) for sid, sp in st.session_state.active_mols if sp in par_files
]

# ---------------------------------------------------------------------------
# Sidebar — control panel
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Controls")

    # KPI metrics — wave_win is read from session state (set on previous render;
    # falls back to the full range on the very first load before the slider fires)
    _ww   = st.session_state.get("wave_win", (WMIN, WMAX))
    _obsw = obs[(obs["wave"] >= _ww[0]) & (obs["wave"] <= _ww[1])]
    _k1, _k2, _k3 = st.columns(3)
    _k1.metric("In window",   f"{len(_obsw):,}")
    _k2.metric("Median SNR",  f"{_obsw['snr'].median():.1f}")
    _k3.metric("Active mols", str(len(st.session_state.active_mols)))
    st.divider()
    with st.expander("🌐 Global settings", expanded=True):
        dist = st.number_input("Distance (pc)", 50.0, 500.0, 160.0, 10.0, key="dist",
                               help="Distance to the observed target (pc)")
        stellar_rv = st.number_input(
            "Stellar RV (km/s)", -200.0, 200.0, 0.0, 1.0,
            key="stellar_rv", format="%.1f",
            help="Heliocentric radial velocity of the target (km/s)",
        )
        pixel_res = st.number_input(
            "Pixel res. (μm)", 0.0001, 0.05, PIXEL_RES, 0.0001,
            key="pixel_res", format="%.4f",
            help="Model wavelength grid spacing (μm). Smaller = finer but slower.",
        )
        # Default window follows iSLAT's WAVELENGTH_RANGE (4.5–28.0 μm),
        # clamped to the actual data extent.
        _def_wlo = round(max(_ISLAT_WAVE_RANGE[0], WMIN), 2)
        _def_whi = round(min(_ISLAT_WAVE_RANGE[1], WMAX), 2)
        wave_win = st.slider(
            "Wavelength window (μm)",
            round(WMIN, 2), round(WMAX, 2),
            (_def_wlo, _def_whi), 0.1,
            key="wave_win",
        )
        show_resid = st.checkbox("Show residual panel", False, key="show_resid")

    # Add molecule
    st.subheader("🧪 Molecules")
    add_col, btn_col = st.columns([3, 1])
    with add_col:
        mol_to_add = st.selectbox(
            "Select molecule to add", sorted(par_files.keys()),
            label_visibility="collapsed", key="mol_to_add",
        )
    with btn_col:
        st.write("")  # vertical alignment spacer
        if st.button("➕", help="Add selected molecule to the model"):
            _n = sum(1 for _, sp in st.session_state.active_mols if sp == mol_to_add)
            st.session_state.active_mols.append((f"{mol_to_add}#{_n + 1}", mol_to_add))
            st.rerun()

    # Per-molecule parameter controls
    mol_params: dict[str, dict] = {}
    to_remove: str | None = None   # slot_id to remove

    for i, (slot_id, species_id) in enumerate(st.session_state.active_mols):
        default_color = _PALETTE[i % len(_PALETTE)]
        # Pre-read from session state so the expander title and colored label
        # are correct before the widgets inside are rendered this frame.
        current_label = st.session_state.get(f"label_{slot_id}", species_id) or species_id
        color = st.session_state.get(f"color_{slot_id}", default_color)
        defs  = _MOL_DEFAULTS.get(species_id, _DEFAULT_PARAMS)
        with st.expander(f"◼ {current_label}", expanded=True):
            st.markdown(
                f'<span style="color:{color}; font-weight:700; font-size:0.95em;">'
                f"{current_label}</span>",
                unsafe_allow_html=True,
            )
            label = st.text_input(
                "Name", value=species_id, key=f"label_{slot_id}",
                help="Display name — click to edit",
            )
            color = st.color_picker(
                "Color", color, key=f"color_{slot_id}",
                help="Plot color for this molecule (Spectrum tab and Full spectrum view)",
            )
            visible = st.checkbox("Show in spectrum", value=True, key=f"vis_{slot_id}")
            T = st.slider("T (K)",        100,  3000, int(defs["T"]),      25,   key=f"T_{slot_id}",
                          help="Excitation temperature (K)")
            N = st.slider("log₁₀ N",     14.0, 21.0, float(defs["logN"]), 0.1,  key=f"N_{slot_id}",
                          help="Column density log₁₀(N / cm⁻²)")
            R = st.slider("Radius (au)", 0.05,  5.0,  float(defs["R"]),   0.05, key=f"R_{slot_id}",
                          help="Equivalent emitting radius (au)")
            fwhm = st.slider(
                "FWHM (km/s)", 10.0, 500.0, float(defs["fwhm"]), 5.0,
                key=f"fwhm_{slot_id}",
                help="FWHM for Gaussian convolution of the model spectrum (km/s)",
            )
            _c1, _c2 = st.columns(2)
            with _c1:
                broad = st.number_input(
                    "Broadening (km/s)", 0.0, 100.0, float(defs["broad"]), 0.1,
                    key=f"broad_{slot_id}", format="%.2f",
                    help="Thermal/turbulent line broadening FWHM (km/s)",
                )
            with _c2:
                rv_shift = st.number_input(
                    "RV shift (km/s)", -200.0, 200.0, float(defs["rv_shift"]), 0.5,
                    key=f"rv_{slot_id}", format="%.1f",
                    help="Molecule RV offset relative to stellar RV (km/s)",
                )
            if st.button("✖ Remove", key=f"rm_{slot_id}", width='stretch'):
                to_remove = slot_id
            mol_params[slot_id] = {
                "T": T, "N": N, "R": R,
                "fwhm": fwhm, "broad": broad, "rv_shift": rv_shift,
                "color": color, "visible": visible,
                "label": label or species_id,
                "species": species_id,
            }

    if to_remove:
        st.session_state.active_mols = [
            (sid, sp) for sid, sp in st.session_state.active_mols if sid != to_remove
        ]
        st.rerun()

# ---------------------------------------------------------------------------
# Build / update models
# ---------------------------------------------------------------------------
active_mol_key = tuple(
    (slot_id, species_id, par_files[species_id])
    for slot_id, species_id in st.session_state.active_mols
)

if active_mol_key:
    mol_dict = build_models(active_mol_key, (WMIN, WMAX), dist, pixel_res)
    # Propagate stellar RV to the dict (used by get_summed_flux / wavelength axis).
    # This does NOT touch individual molecule spectra so it is safe every render.
    mol_dict.global_stellar_rv = stellar_rv
    # Apply per-molecule parameter values — but ONLY for params that actually
    # changed since the last render.  The fwhm property has a special_setter
    # that does `self.spectrum = None`, and iSLAT's cache-hit path in
    # _calculate_spectrum_with_caching returns without restoring self.spectrum,
    # so calling bulk_update_parameters with an unchanged fwhm would permanently
    # blank the molecule's spectrum every render.  Diffing avoids that entirely.
    for slot_id, params in mol_params.items():
        if slot_id in mol_dict:
            mol = mol_dict[slot_id]
            desired = {
                'temp':     float(params["T"]),
                'n_mol':    10.0 ** params["N"],
                'radius':   float(params["R"]),
                'fwhm':     float(params["fwhm"]),
                'broad':    float(params["broad"]),
                'rv_shift': float(params["rv_shift"]),
            }
            # Build diff: only include params whose value is different from
            # what the molecule object currently holds.
            changed = {k: v for k, v in desired.items()
                       if getattr(mol, k, None) != v}
            # Sync plain attributes — no side-effects on iSLAT caches.
            mol.color       = params["color"]
            mol.displaylabel = params["label"]
            mol.is_visible  = params["visible"]
            if changed:
                # Use MoleculeDict-level bulk update which internally calls
                # Molecule.bulk_update_parameters(skip_notification=True),
                # suppressing class-level callbacks that could affect other
                # molecules in the same dict.
                mol_dict.bulk_update_parameters(changed, molecules=[slot_id])
else:
    mol_dict = None

# Compute per-molecule flux arrays (only for visible molecules).
# get_flux(return_wavelengths=True) returns the molecule's own native
# wavelength grid — already RV-shifted and resampled to pixel_res — so
# there is no need to build a separate model wave array.
mol_fluxes: dict[str, tuple] = {}   # slot_id -> (wave_arr, flux_arr)
if mol_dict:
    for slot_id, params in mol_params.items():
        if params["visible"] and slot_id in mol_dict:
            w, f = mol_dict[slot_id].get_flux(return_wavelengths=True)
            mol_fluxes[slot_id] = (w, f)

mask  = (obs["wave"] >= wave_win[0]) & (obs["wave"] <= wave_win[1])
obs_w = obs[mask]

# Summed model flux on the canonical grid (all visible molecules combined).
# Computed once here so both Tab 1 and Tab 4 can reuse it without a second
# call into iSLAT.  get_summed_flux uses visible_only=True by default.
summed_wf: tuple | None = None
if mol_dict and mol_fluxes:
    try:
        summed_wf = mol_dict.get_summed_flux(obs_w["wave"].values)
    except Exception:
        summed_wf = None
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "1️⃣ Spectrum", "2️⃣ Line catalog", "3️⃣ Population diagram",
    "4️⃣ Full spectrum view", "5️⃣ Batch explorer", "📚 References",
])

# --- Tab 1: Spectrum + optional residual ---
with tab1:
    rows    = 2 if show_resid else 1
    heights = [0.72, 0.28] if show_resid else [1]
    fig = make_subplots(
        rows=rows, cols=1, row_heights=heights,
        shared_xaxes=True, vertical_spacing=0.04,
        specs=[[{}]] * rows,
    )
    # iSLAT zorder=1: summed fill is the bottommost trace (added first).
    if summed_wf is not None:
        sw, sf = summed_wf
        fig.add_trace(
            go.Scatter(x=sw, y=sf, name="Total model",
                       fill="tozeroy",
                       fillcolor="lightgray",
                       line=dict(color="lightgray", width=0)),
            row=1, col=1,
        )
    fig.add_trace(
        go.Scatter(x=obs_w["wave"], y=obs_w["flux"],
                   name="Observed", line=dict(color="black", width=0.9)),
        row=1, col=1,
    )
    for slot_id, (w, f) in mol_fluxes.items():
        _lbl = mol_params[slot_id]["label"]
        fig.add_trace(
            go.Scatter(x=w, y=f,
                       name=f"{_lbl} {mol_params[slot_id]['T']} K",
                       line=dict(color=mol_params[slot_id]["color"], width=1.2)),
            row=1, col=1,
        )
    if show_resid and mol_fluxes:
        # Use MoleculeDict's flux-conserving resampling onto the observed grid
        # (spectres) rather than a plain np.interp loop. visible_only=True
        # so the residual matches what is actually plotted above.
        _, total = mol_dict.get_summed_flux_resampled(
            obs_w["wave"].values, visible_only=True
        )
        fig.add_trace(
            go.Scatter(x=obs_w["wave"], y=obs_w["flux"] - total,
                       name="Residual", line=dict(color="crimson", width=0.7)),
            row=2, col=1,
        )
        fig.add_hline(y=0, line_dash="dash", line_color="grey", row=2, col=1)
    # iSLAT y-axis formula: ymin=-0.005 (fixed), ymax=peak*(1+0.2)
    _obs_w_flux = obs_w["flux"].values
    _t1_peak = float(np.nanmax(_obs_w_flux[np.isfinite(_obs_w_flux)])) if len(_obs_w_flux) else 1.0
    fig.update_layout(
        height=560, template="plotly_white", hovermode="x unified",
        yaxis_range=[-0.005, _t1_peak * 1.2],
        uirevision=str(wave_win),
        legend=dict(orientation="h", y=1.04),
    )
    fig.update_xaxes(range=list(wave_win))
    st.plotly_chart(fig, width='stretch')
    st.divider()
    with st.expander("About this tab", expanded=False):
        st.markdown(
            """
            **Tab 1 — Spectrum** overlays slab-model spectra generated by iSLAT on top of the
            observed JWST/MIRI CI Tau spectrum (Banzatti et al. 2023b).  
            Each molecule loaded in the sidebar is rendered as a coloured filled trace; the grey
            curve is the observed flux.  Use the **wavelength window** slider in the sidebar to
            zoom in on a region of interest.  Enable **Show residual panel** to display a
            second panel with the observation-minus-model residual, making it easy to identify
            lines that are over- or under-predicted.
            """
        )

# --- Tab 2: HITRAN line catalog for any active molecule ---
with tab2:
    if not st.session_state.active_mols:
        st.info("Add at least one molecule to browse its line catalog.")
    else:
        _t2_labels = {sid: (st.session_state.get(f"label_{sid}", sp) or sp)
                      for sid, sp in st.session_state.active_mols}
        cat_slot = st.selectbox(
            "Molecule",
            [sid for sid, _ in st.session_state.active_mols],
            format_func=lambda sid: _t2_labels[sid],
            key="cat_mol",
        )
        cat_species = next(sp for sid, sp in st.session_state.active_mols if sid == cat_slot)
        try:
            lines = load_mol_lines(cat_species, par_files[cat_species], WMIN, WMAX)
            wl    = lines[(lines["lam"] >= wave_win[0]) & (lines["lam"] <= wave_win[1])]
            emax  = st.slider(
                "Max E_up (K)", 0.0, float(lines["e_up"].max()),
                float(lines["e_up"].quantile(0.99)), 500.0, key="emax",
            )
            wl = wl[wl["e_up"] <= emax]
            st.write(f"**{len(wl):,}** transitions for **{_t2_labels[cat_slot]}**")
            hover = ({"band": True, "e_up": ":.0f"} if "band" in wl.columns
                     else {"e_up": ":.0f"})
            f2 = px.scatter(
                wl, x="lam", y="log_a_stein", color="e_up",
                color_continuous_scale="Plasma", opacity=0.5,
                labels={"lam": "Wavelength (μm)", "log_a_stein": "log₁₀ A (s⁻¹)",
                        "e_up": "E_up (K)"},
                hover_data=hover, height=480, template="plotly_white",
            )
            f2.update_traces(marker_size=3)
            st.plotly_chart(f2, width='stretch')

            # --- KDE: E_up distribution by vibrational band ---
            if "band" in wl.columns and not wl.empty:
                top_bands = wl["band"].value_counts().head(5).index.tolist()
                kde_subset = wl[wl["band"].isin(top_bands)]
                _eup_max = float(wl["e_up"].max())
                x_grid = np.linspace(0.0, _eup_max, 600)
                _kde_palette = px.colors.qualitative.Bold
                f_kde = go.Figure()
                for _ki, _band in enumerate(top_bands):
                    _eup_vals = kde_subset[kde_subset["band"] == _band]["e_up"].dropna().values
                    if len(_eup_vals) < 5:
                        continue
                    _dens = gaussian_kde(_eup_vals)(x_grid)
                    _c = _kde_palette[_ki % len(_kde_palette)]
                    # Bold palette returns 'rgb(r,g,b)' strings
                    _rgb_nums = _c[_c.index('(')+1:_c.index(')')]
                    _r, _g, _b = _rgb_nums.split(',')
                    f_kde.add_trace(go.Scatter(
                        x=x_grid, y=_dens,
                        name=_band,
                        mode="lines",
                        fill="tozeroy",
                        line=dict(color=_c, width=1.8),
                        fillcolor=f"rgba({_r},{_g},{_b},0.25)",
                    ))
                f_kde.update_layout(
                    title=f"E_up Distribution by Vibrational Band — {_t2_labels[cat_slot]}",
                    xaxis_title="Upper Energy E_up (K)",
                    yaxis_title="Density",
                    template="plotly_white",
                    height=420,
                    legend_title="Band",
                    hovermode="x unified",
                )
                st.plotly_chart(f_kde, width='stretch')
        except Exception as exc:
            st.error(f"Could not load line catalog for {cat_slot}: {exc}")
    st.divider()
    with st.expander("About this tab", expanded=False):
        st.markdown(
            """
            **Tab 2 — Line catalog** uses the HITRAN molecular database files that come with iSLAT for all
            transitions of the selected molecule that fall inside the current wavelength window.
            The **scatter plot** shows individual line intensities versus wavelength, coloured by
            vibrational band (v-band), so you can see which bands dominate emission in a given
            spectral region.  The **KDE plot** underneath shows the
            distribution of upper-state energies E_up for the five most populated v-bands,
            giving an intuitive picture of the energy-level structure being probed by MIRI.
            Line data are drawn from the HITRAN 2024 database (Gordon et al. 2026).
            """
        )

# --- Tab 3: Population diagram — multi-molecule comparison ---
with tab3:
    if not st.session_state.active_mols or mol_dict is None:
        st.info("Add at least one molecule to view its population diagram.")
    else:
        _t3_labels = {sid: (st.session_state.get(f"label_{sid}", sp) or sp)
                      for sid, sp in st.session_state.active_mols}
        all_sids = [sid for sid, _ in st.session_state.active_mols]

        _t3c1, _t3c2 = st.columns([3, 1])
        with _t3c1:
            pop_slots = st.multiselect(
                "Molecules",
                all_sids,
                default=all_sids[:1],
                format_func=lambda sid: _t3_labels[sid],
                key="pop_mol",
            )
        with _t3c2:
            pop_overlay = st.checkbox(
                "Overlay", value=False, key="pop_overlay",
                help="Plot all selected molecules on a single axes instead of side-by-side panels",
            )

        if not pop_slots:
            st.info("Select at least one molecule above.")
        else:
            # Determine y-label from the first molecule that loads successfully
            yl = "ln(I / (A·g))"

            # Collect a processed dataframe per selected slot
            _pop_frames: list[tuple[str, pd.DataFrame]] = []
            for _ps in pop_slots:
                if _ps not in mol_dict:
                    continue
                try:
                    _idf = mol_dict[_ps].intensity.get_table.copy()
                    if "vib_up" not in _idf.columns and "lev_up" in _idf.columns:
                        _idf["vib_up"] = _idf["lev_up"].str.split("|", n=1).str[0]
                    if {"intens", "a_stein", "g_up"}.issubset(_idf.columns):
                        with np.errstate(divide="ignore", invalid="ignore"):
                            _idf["yb"] = np.log(_idf["intens"] / (_idf["a_stein"] * _idf["g_up"]))
                        yl = "ln(I / (A·g))"
                    else:
                        _idf["yb"] = np.log(_idf["intens"].clip(lower=1e-300))
                        yl = "ln(Intensity)"
                    _idf = _idf.replace([np.inf, -np.inf], np.nan).dropna(subset=["yb", "e_up"])
                    _idf["_mol_label"] = _t3_labels[_ps]
                    _pop_frames.append((_ps, _idf))
                except Exception as exc:
                    st.error(f"Could not build population diagram for {_t3_labels[_ps]}: {exc}")

            if _pop_frames:
                if pop_overlay or len(_pop_frames) == 1:
                    # ── Single overlaid figure ──────────────────────────────
                    f3 = go.Figure()
                    for _ps, _idf in _pop_frames:
                        _mol_color = mol_params[_ps]["color"]
                        _T_val     = mol_params[_ps]["T"]
                        _lbl_base  = _t3_labels[_ps]
                        _has_vib   = "vib_up" in _idf.columns
                        if _has_vib:
                            for _vib, _vdf in _idf.groupby("vib_up"):
                                f3.add_trace(go.Scatter(
                                    x=_vdf["e_up"], y=_vdf["yb"],
                                    mode="markers",
                                    name=f"{_lbl_base} {_vib}",
                                    marker=dict(size=5, color=_mol_color, opacity=0.7),
                                    legendgroup=_ps,
                                    hovertemplate=(
                                        f"<b>{_lbl_base}</b> {_vib}<br>"
                                        "E_up=%{x:.0f} K<br>y=%{y:.2f}<extra></extra>"
                                    ),
                                ))
                        else:
                            f3.add_trace(go.Scatter(
                                x=_idf["e_up"], y=_idf["yb"],
                                mode="markers",
                                name=f"{_lbl_base} ({_T_val} K)",
                                marker=dict(size=5, color=_mol_color, opacity=0.7),
                                legendgroup=_ps,
                                hovertemplate=(
                                    f"<b>{_lbl_base}</b><br>"
                                    "E_up=%{x:.0f} K<br>y=%{y:.2f}<extra></extra>"
                                ),
                            ))
                    _title_mols = ", ".join(_t3_labels[s] for s, _ in _pop_frames)
                    f3.update_layout(
                        title=f"Population Diagram — {_title_mols} (McCaskill et al. 2026)",
                        xaxis_title="E_up (K)",
                        yaxis_title=yl,
                        height=500,
                        template="plotly_white",
                        legend_title="Molecule / Band",
                    )
                    st.plotly_chart(f3, width='stretch')
                    _cap_parts = [f"{_t3_labels[s]} T={mol_params[s]['T']} K"
                                  for s, _ in _pop_frames]
                    st.caption("  ·  ".join(_cap_parts) + "   A single slope = LTE.")

                else:
                    # ── Side-by-side subplots ───────────────────────────────
                    _ncols = min(len(_pop_frames), 3)
                    _nrows = (len(_pop_frames) + _ncols - 1) // _ncols
                    _sub_titles = [
                        f"{_t3_labels[s]}  T={mol_params[s]['T']} K"
                        for s, _ in _pop_frames
                    ]
                    f3 = make_subplots(
                        rows=_nrows, cols=_ncols,
                        subplot_titles=_sub_titles,
                        shared_yaxes=True,
                        horizontal_spacing=0.06,
                        vertical_spacing=0.12,
                    )
                    for _fi, (_ps, _idf) in enumerate(_pop_frames):
                        _row = _fi // _ncols + 1
                        _col = _fi %  _ncols + 1
                        _mol_color = mol_params[_ps]["color"]
                        _has_vib   = "vib_up" in _idf.columns
                        _lbl_base  = _t3_labels[_ps]
                        _show_leg  = (_fi == 0)   # legend entries from first panel only
                        if _has_vib:
                            _vib_palette = px.colors.qualitative.Bold
                            for _vi, (_vib, _vdf) in enumerate(_idf.groupby("vib_up")):
                                _vc = _vib_palette[_vi % len(_vib_palette)]
                                f3.add_trace(go.Scatter(
                                    x=_vdf["e_up"], y=_vdf["yb"],
                                    mode="markers",
                                    name=str(_vib),
                                    marker=dict(size=4, color=_vc, opacity=0.7),
                                    showlegend=_show_leg,
                                    legendgroup=str(_vib),
                                    hovertemplate=(
                                        f"<b>{_lbl_base}</b> {_vib}<br>"
                                        "E_up=%{x:.0f} K<br>y=%{y:.2f}<extra></extra>"
                                    ),
                                ), row=_row, col=_col)
                        else:
                            f3.add_trace(go.Scatter(
                                x=_idf["e_up"], y=_idf["yb"],
                                mode="markers",
                                name=_lbl_base,
                                marker=dict(size=4, color=_mol_color, opacity=0.7),
                                showlegend=_show_leg,
                                legendgroup=_ps,
                                hovertemplate=(
                                    f"<b>{_lbl_base}</b><br>"
                                    "E_up=%{x:.0f} K<br>y=%{y:.2f}<extra></extra>"
                                ),
                            ), row=_row, col=_col)
                        # x-axis label only on bottom row
                        if _row == _nrows:
                            f3.update_xaxes(title_text="E_up (K)", row=_row, col=_col)
                        # y-axis label only on leftmost column
                        if _col == 1:
                            f3.update_yaxes(title_text=yl, row=_row, col=_col)

                    f3.update_layout(
                        height=420 * _nrows,
                        template="plotly_white",
                        legend_title="Upper state",
                        title="Population Diagrams — McCaskill et al. 2026",
                    )
                    st.plotly_chart(f3, width='stretch')
                    _cap_parts = [f"{_t3_labels[s]} T={mol_params[s]['T']} K"
                                  for s, _ in _pop_frames]
                    st.caption("  ·  ".join(_cap_parts) + "   A single slope = LTE.")
        st.divider()
        with st.expander("About this tab", expanded=False):
            st.markdown(
                """
                **Tab 3 — Population diagram** plots ln(I / A·g) versus upper-state energy
                E_up for every transition in the slab model, following the standard
                rotational-diagram (Boltzmann plot) method.  In local thermodynamic equilibrium
                (LTE) the points fall on a straight line whose slope encodes the rotational
                temperature.  Select multiple molecules and use **Overlay** to compare them on a
                single axes, or leave it unchecked to produce side-by-side panels.  Vibrational
                bands are colour-coded within each panel so departures from a single LTE slope
                (indicating non-LTE excitation or optical-depth effects) are immediately visible.
                """
            )

# --- Tab 4: Full spectrum stacked-panel view (Plotly) ---
with tab4:
    if mol_dict is None:
        st.info("Add at least one molecule to generate the full spectrum view.")
    else:
        with st.expander("Plot settings", expanded=False):
            fs_col1, fs_col2, fs_col3 = st.columns(3)
            with fs_col1:
                n_panels = st.slider(
                    "Number of panels", 4, 20, 10, 1, key="fs_n_panels",
                    help="How many horizontal wavelength strips to divide the spectrum into",
                )
            with fs_col2:
                uniform_ylim = st.checkbox(
                    "Uniform y-scale", False, key="fs_uniform_ylim",
                    help="When checked every panel shares the same vertical scale",
                )
            with fs_col3:
                ymax_factor = st.slider(
                    "Y headroom", 0.05, 0.5, 0.2, 0.05, key="fs_ymax",
                    help="Fractional padding above peak flux in each panel",
                )

        # Divide the active wavelength window into n_panels equal strips.
        wlo_g, whi_g = float(wave_win[0]), float(wave_win[1])
        pw = (whi_g - wlo_g) / n_panels
        panel_edges = [(wlo_g + i * pw, wlo_g + (i + 1) * pw) for i in range(n_panels)]

        # Pre-compute residuals on the observed grid for the full window
        # (mirrors iSLAT ResidualSpectrumPlot / ResidualPanel logic).
        _show_fs_resid = show_resid and bool(mol_fluxes)
        _fs_resid_total: np.ndarray | None = None
        _fs_resid_wave:  np.ndarray | None = None
        if _show_fs_resid:
            try:
                _fs_obs_win = obs[(obs["wave"] >= wlo_g) & (obs["wave"] <= whi_g)]
                _, _fs_model_rs = mol_dict.get_summed_flux_resampled(
                    _fs_obs_win["wave"].values, visible_only=True
                )
                _fs_resid_total = _fs_obs_win["flux"].values - _fs_model_rs
                _fs_resid_wave  = _fs_obs_win["wave"].values
            except Exception:
                _show_fs_resid = False

        # Pre-compute global y-limits for the uniform-scale option.
        _ymin_g = _ymax_g = None
        _resid_range_g: list | None = None
        if uniform_ylim:
            _win_obs = obs[(obs["wave"] >= wlo_g) & (obs["wave"] <= whi_g)]["flux"]
            _ymax_g = float(_win_obs.max()) * (1 + ymax_factor) if len(_win_obs) else 1.0
            _ymin_g = -0.005  # iSLAT fixed lower bound (SpectralPanel.compute_ylim)
            if _show_fs_resid and _fs_resid_total is not None:
                _finite_r = _fs_resid_total[np.isfinite(_fs_resid_total)]
                if len(_finite_r):
                    _ra_g = float(np.nanmax(np.abs(_finite_r)))
                    _resid_range_g = [-_ra_g * 1.3, _ra_g * 1.3]

        # Build subplot layout: spectrum-only OR spectrum+residual per strip
        # (iSLAT ResidualSpectrumPlot uses residual_height_ratio=0.3 by default)
        if _show_fs_resid:
            total_rows   = 2 * n_panels
            # Relative heights: spectrum rows=0.7, residual rows=0.3 per strip
            row_heights  = [h for _ in range(n_panels) for h in (0.7, 0.3)]
            subplot_titles = [t for lo, hi in panel_edges
                              for t in (f"{lo:.2f}–{hi:.2f} μm", "")]
        else:
            total_rows     = n_panels
            row_heights    = [1.0] * n_panels
            subplot_titles = [f"{lo:.2f}–{hi:.2f} μm" for lo, hi in panel_edges]

        fig_fs = make_subplots(
            rows=total_rows, cols=1,
            shared_xaxes=False,
            vertical_spacing=0.015,
            row_heights=row_heights,
            subplot_titles=subplot_titles,
        )

        legend_added: set[str] = set()
        for panel_idx, (wlo, whi) in enumerate(panel_edges):
            spec_row  = 2 * panel_idx + 1 if _show_fs_resid else panel_idx + 1
            resid_row = 2 * panel_idx + 2 if _show_fs_resid else None
            panel_obs = obs[(obs["wave"] >= wlo) & (obs["wave"] <= whi)]

            # iSLAT zorder=1: summed fill is the bottommost trace (added first).
            if summed_wf is not None:
                sw, sf = summed_wf
                sum_mask = (sw >= wlo) & (sw <= whi)
                fig_fs.add_trace(
                    go.Scatter(
                        x=sw[sum_mask], y=sf[sum_mask],
                        name="Total model",
                        fill="tozeroy",
                        fillcolor="lightgray",
                        line=dict(color="lightgray", width=0),
                        showlegend=("sum" not in legend_added), legendgroup="sum",
                        hovertemplate="%{x:.4f} μm  %{y:.3e}<extra>Total model</extra>",
                    ),
                    row=spec_row, col=1,
                )
                legend_added.add("sum")

            # Observed spectrum
            fig_fs.add_trace(
                go.Scatter(
                    x=panel_obs["wave"], y=panel_obs["flux"],
                    name="Observed", line=dict(color="black", width=0.8),
                    showlegend=("obs" not in legend_added), legendgroup="obs",
                    hovertemplate="%{x:.4f} μm  %{y:.3e}<extra>Observed</extra>",
                ),
                row=spec_row, col=1,
            )
            legend_added.add("obs")

            # Per-molecule model traces
            for slot_id, (w, f) in mol_fluxes.items():
                _lbl = mol_params[slot_id]["label"]
                mol_mask = (w >= wlo) & (w <= whi)
                fig_fs.add_trace(
                    go.Scatter(
                        x=w[mol_mask], y=f[mol_mask],
                        name=_lbl,
                        line=dict(color=mol_params[slot_id]["color"], width=1.1),
                        showlegend=(slot_id not in legend_added), legendgroup=slot_id,
                        hovertemplate=f"%{{x:.4f}} μm  %{{y:.3e}}<extra>{_lbl}</extra>",
                    ),
                    row=spec_row, col=1,
                )
                legend_added.add(slot_id)

            # Spectrum row x/y axes
            fig_fs.update_xaxes(range=[wlo, whi], showticklabels=True, row=spec_row, col=1)
            if uniform_ylim and _ymin_g is not None:
                fig_fs.update_yaxes(range=[_ymin_g, _ymax_g], row=spec_row, col=1)
            elif len(panel_obs):
                _obs_finite = panel_obs["flux"].values
                _obs_finite = _obs_finite[np.isfinite(_obs_finite)]
                _ymax_p = float(np.nanmax(_obs_finite)) * (1 + ymax_factor) if len(_obs_finite) else 1.0
                fig_fs.update_yaxes(range=[-0.005, _ymax_p], row=spec_row, col=1)

            # Residual sub-panel (iSLAT ResidualPanel style)
            if resid_row is not None and _fs_resid_wave is not None and _fs_resid_total is not None:
                _rm = (_fs_resid_wave >= wlo) & (_fs_resid_wave <= whi)
                _rx, _ry = _fs_resid_wave[_rm], _fs_resid_total[_rm]

                fig_fs.add_trace(
                    go.Scatter(
                        x=_rx, y=_ry,
                        name="Residual",
                        line=dict(color="crimson", width=0.7),
                        showlegend=("resid" not in legend_added), legendgroup="resid",
                        hovertemplate="%{x:.4f} μm  %{y:.3e}<extra>Residual</extra>",
                    ),
                    row=resid_row, col=1,
                )
                legend_added.add("resid")

                # Zero reference line (iSLAT ResidualPanel draws ax.axhline(0))
                fig_fs.add_shape(
                    type="line",
                    x0=wlo, x1=whi, y0=0, y1=0,
                    line=dict(color="grey", width=1, dash="dash"),
                    row=resid_row, col=1,
                )

                fig_fs.update_xaxes(range=[wlo, whi], showticklabels=False,
                                     row=resid_row, col=1)
                if _resid_range_g is not None:
                    fig_fs.update_yaxes(range=_resid_range_g, row=resid_row, col=1)
                elif len(_ry) and np.any(np.isfinite(_ry)):
                    _ra = float(np.nanmax(np.abs(_ry[np.isfinite(_ry)])))
                    fig_fs.update_yaxes(range=[-_ra * 1.3, _ra * 1.3],
                                        row=resid_row, col=1)

        # iSLAT FullSpectrumPlot: 160 px/spectrum panel; residual adds ~55 px/panel
        _px_per_panel = 160 + (55 if _show_fs_resid else 0)
        fig_fs.update_layout(
            height=_px_per_panel * n_panels,
            template="plotly_white",
            hovermode="x unified",
            uirevision=str(wave_win),
            legend=dict(orientation="h", y=1.01, x=0, xanchor="left"),
            margin=dict(l=60, r=20, t=30, b=20),
        )
        st.plotly_chart(fig_fs, width='stretch')
        st.divider()
        with st.expander("About this tab", expanded=False):
            st.markdown(
                """
                **Tab 4 — Full spectrum view** renders the entire MIRI wavelength range as a
                stack of equal-width horizontal strips, similar to the multi-panel layout used
                in iSLAT's `FullSpectrumPlot`.  All active molecules are drawn simultaneously,
                making it straightforward to check which spectral features are modelled across
                the full 5-28 μm range.  Use **Plot settings** to control the number of panels,
                the per-panel y-axis scale, and whether to show per-strip residual sub-panels
                (similar to iSLAT's `ResidualSpectrumPlot` style).  A uniform y-axis option
                makes amplitude comparisons between strips easier.
                """
            )

# --- Tab 5: Batch parameter explorer ---
with tab5:
    st.subheader("Batch Parameter Explorer")
    st.caption(
        "Sweep temperature or column density across a range and visualise "
        "the resulting line intensities using iSLAT's vectorised batch API."
    )

    if not st.session_state.active_mols:
        st.info("Add at least one molecule in the sidebar to use the batch explorer.")
    else:
        _t5_labels = {sid: (st.session_state.get(f"label_{sid}", sp) or sp)
                      for sid, sp in st.session_state.active_mols}

        # ── Controls ──────────────────────────────────────────────────────
        _b_c1, _b_c2 = st.columns([2, 2])
        with _b_c1:
            batch_slot = st.selectbox(
                "Molecule", [sid for sid, _ in st.session_state.active_mols],
                format_func=lambda sid: _t5_labels[sid], key="batch_mol",
            )
            batch_species = next(
                sp for sid, sp in st.session_state.active_mols if sid == batch_slot
            )
            sweep_axis = st.radio(
                "Sweep axis", ["Temperature (K)", "Column density (log₁₀ N)"],
                horizontal=True, key="batch_sweep_axis",
            )

        with _b_c2:
            _b_defs = _MOL_DEFAULTS.get(batch_species, _DEFAULT_PARAMS)
            if sweep_axis == "Temperature (K)":
                T_lo, T_hi = st.slider(
                    "Temperature range (K)", 100, 5000, (300, 2500), 50,
                    key="batch_T_range",
                )
                n_steps = st.slider("Steps", 10, 120, 40, 5, key="batch_steps")
                fixed_logN = st.slider(
                    "Fixed log₁₀ N", 14.0, 21.0, float(_b_defs["logN"]), 0.25,
                    key="batch_fixed_logN",
                )
                fixed_dv = st.number_input(
                    "Line width dv (km/s)", 0.1, 20.0, float(_b_defs["fwhm"] / 100),
                    0.1, format="%.2f", key="batch_dv",
                )
                T_arr  = tuple(np.linspace(T_lo, T_hi, n_steps).tolist())
                N_arr  = tuple(np.full(n_steps, 10.0 ** fixed_logN).tolist())
                x_vals = np.array(T_arr)
                x_label = "Temperature (K)"
                legend_fmt = lambda i: f"T={x_vals[i]:.0f} K"  # noqa: E731
            else:
                logN_lo, logN_hi = st.slider(
                    "log₁₀ N range", 14.0, 21.0, (15.0, 20.0), 0.25,
                    key="batch_logN_range",
                )
                n_steps = st.slider("Steps", 10, 120, 40, 5, key="batch_steps")
                fixed_T = st.slider(
                    "Fixed T (K)", 100, 5000, int(_b_defs["T"]), 50,
                    key="batch_fixed_T",
                )
                fixed_dv = st.number_input(
                    "Line width dv (km/s)", 0.1, 20.0, float(_b_defs["fwhm"] / 100),
                    0.1, format="%.2f", key="batch_dv",
                )
                N_log  = np.linspace(logN_lo, logN_hi, n_steps)
                T_arr  = tuple(np.full(n_steps, fixed_T).tolist())
                N_arr  = tuple((10.0 ** N_log).tolist())
                x_vals = N_log
                x_label = "log₁₀ N (cm⁻²)"
                legend_fmt = lambda i: f"log N={x_vals[i]:.2f}"  # noqa: E731

        # Wavelength window comes from the global sidebar slider
        _b_wmin, _b_wmax = float(wave_win[0]), float(wave_win[1])

        # ── Run batch ─────────────────────────────────────────────────────
        try:
            _b_wl, _b_result = run_intensity_batch(
                batch_species, par_files[batch_species],
                _b_wmin, _b_wmax,
                T_arr, N_arr, float(fixed_dv),
            )
        except Exception as _b_exc:
            st.error(f"Batch calculation failed: {_b_exc}")
            _b_wl = _b_result = None

        if _b_wl is not None and len(_b_wl) > 0:
            n_cond, n_lines = _b_result.shape

            st.write(
                f"**{n_cond}** conditions × **{n_lines}** lines "
                f"({_b_wmin:.2f}–{_b_wmax:.2f} μm)"
            )

            # ── View selector ─────────────────────────────────────────────
            view = st.radio(
                "View", ["2-D intensity map", "Line overlay", "Total emission curve"],
                horizontal=True, key="batch_view",
            )

            if view == "2-D intensity map":
                # pcolormesh-style heatmap: x=wavelength, y=sweep param
                _b_z = np.log10(np.clip(_b_result, 1e-300, None))
                fig_b = go.Figure(go.Heatmap(
                    x=_b_wl.tolist(),
                    y=x_vals.tolist(),
                    z=_b_z.tolist(),
                    colorscale="Inferno",
                    colorbar=dict(title="log₁₀ Intensity"),
                    hovertemplate=(
                        "λ=%{x:.4f} μm<br>"
                        + x_label + "=%{y}<br>"
                        "log₁₀ I=%{z:.2f}<extra></extra>"
                    ),
                ))
                fig_b.update_layout(
                    xaxis_title="Wavelength (μm)",
                    yaxis_title=x_label,
                    title=f"{_t5_labels[batch_slot]} — Intensity Map",
                    height=480, template="plotly_white",
                )
                st.plotly_chart(fig_b, width='stretch')

            elif view == "Line overlay":
                # Overlay up to 8 evenly-spaced conditions as stem/scatter traces
                _max_overlay = 8
                _step_ov = max(1, n_cond // _max_overlay)
                _indices = list(range(0, n_cond, _step_ov))[:_max_overlay]
                _ov_palette = px.colors.qualitative.Bold

                fig_b = go.Figure()
                for _oi, _ci in enumerate(_indices):
                    _col = _ov_palette[_oi % len(_ov_palette)]
                    _iy  = _b_result[_ci]
                    # Vertical stem lines via a scatter with error bars
                    fig_b.add_trace(go.Scatter(
                        x=_b_wl, y=_iy,
                        mode="markers",
                        marker=dict(size=3, color=_col, opacity=0.7),
                        name=legend_fmt(_ci),
                        hovertemplate="λ=%{x:.4f} μm<br>I=%{y:.3e}<extra>"
                                      + legend_fmt(_ci) + "</extra>",
                    ))
                fig_b.update_layout(
                    xaxis_title="Wavelength (μm)",
                    yaxis_title="Intensity (erg s⁻¹ cm⁻² sr⁻¹ Hz⁻¹)",
                    yaxis_type="log",
                    title=f"{_t5_labels[batch_slot]} — Spectra ({len(_indices)} conditions shown)",
                    height=480, template="plotly_white",
                    legend_title=x_label,
                )
                st.plotly_chart(fig_b, width='stretch')

            else:  # Total emission curve
                _b_total = _b_result.sum(axis=1)   # (n_cond,)
                _b_peak  = _b_result.max(axis=1)

                fig_b = make_subplots(
                    rows=2, cols=1, shared_xaxes=True,
                    row_heights=[0.6, 0.4], vertical_spacing=0.06,
                    subplot_titles=["Total emission (Σ lines)", "Peak line intensity"],
                )
                fig_b.add_trace(go.Scatter(
                    x=x_vals, y=_b_total,
                    mode="lines+markers", marker_size=4,
                    line=dict(color="#1f77b4"),
                    name="Total",
                    hovertemplate=x_label + "=%{x}<br>Σ I=%{y:.3e}<extra></extra>",
                ), row=1, col=1)
                fig_b.add_trace(go.Scatter(
                    x=x_vals, y=_b_peak,
                    mode="lines+markers", marker_size=4,
                    line=dict(color="#d62728"),
                    name="Peak line",
                    hovertemplate=x_label + "=%{x}<br>Max I=%{y:.3e}<extra></extra>",
                ), row=2, col=1)
                fig_b.update_yaxes(type="log", row=1, col=1)
                fig_b.update_yaxes(type="log", row=2, col=1)
                fig_b.update_xaxes(title_text=x_label, row=2, col=1)
                fig_b.update_layout(
                    height=460, template="plotly_white",
                    title=f"{_t5_labels[batch_slot]} — Emission vs {x_label}",
                    showlegend=False,
                )
                st.plotly_chart(fig_b, width='stretch')

            # ── Strongest lines table ──────────────────────────────────────
            with st.expander("Strongest lines (median over sweep)", expanded=False):
                _med_intens = np.median(_b_result, axis=0)
                _top_n = min(20, n_lines)
                _top_idx = np.argsort(_med_intens)[::-1][:_top_n]
                _tbl = pd.DataFrame({
                    "Wavelength (μm)": _b_wl[_top_idx],
                    "Median intensity": _med_intens[_top_idx],
                    "log₁₀ (median I)": np.log10(np.clip(_med_intens[_top_idx], 1e-300, None)),
                })
                st.dataframe(_tbl.reset_index(drop=True), width='stretch')
        elif _b_wl is not None:
            st.warning(
                "No lines found in the current wavelength window for this molecule. "
                "Try widening the wavelength window in the sidebar."
            )
    st.divider()
    with st.expander("About this tab", expanded=False):
        st.markdown(
            """
            **Tab 5 — Batch explorer** uses iSLAT's vectorised `calc_intensity_batch` API to
            sweep a molecule's temperature or column density across a user-defined grid and
            compute line intensities for every condition in a single call.  Three view modes are
            available:
            - **2-D intensity map** — a log-scale heatmap of intensity as a function of both
              wavelength and the swept parameter (equivalent to the `pcolormesh` diagrams in
              the iSLAT example Intensity/Intensity_batch notebooks).
            - **Line overlay** — up to eight evenly-spaced conditions plotted as scatter traces
              on a shared log y-axis, showing how individual line strengths evolve.
            - **Total emission curve** — the sum and peak of all line intensities plotted
              against the swept parameter, useful for identifying where emission saturates.
            Results are cached so changing the view mode or plot options does not re-run the
            batch calculation.
            """
        )

# --- Tab 6: References ---
with tab6:
    st.subheader("References")
    st.markdown(
        """
        The following datasets, software packages, and publications underpin the analysis
        presented in this application.

        ---

        #### Slab Model & Software
        - **McCaskill et al. (2026)** — *iSLAT* (software release).
          Zenodo. [doi:10.5281/zenodo.19665632](https://zenodo.org/records/19665632)
          > Citable software record for the iSLAT package.
        
        - **Jellison et al. (2024)** — *iSLAT: the interactive Spectral Line Analysis Tool
          for infrared spectroscopy of molecules.*
          *The Astronomical Journal*, **168**, 99.
          [ADS abstract](https://ui.adsabs.harvard.edu/abs/2024AJ....168...99J/abstract)
          > Original iSLAT paper describing the slab-model fitting methodology and the
          > interactive analysis workflow this app is built on.
          
        ---
        
        #### Observational Data
        - **Banzatti et al. (2023b)** — *A JWST/MIRI Spectroscopic Survey of Rocky and
          Habitable-Zone Planets: Terrestrial Molecular Gas Abundances and Temperatures.*
          *The Astrophysical Journal Letters*, **957**, L22.
          [ADS abstract](https://ui.adsabs.harvard.edu/abs/2023ApJ...957L..22B/abstract)
          > Source of the CI Tau JWST/MIRI spectrum (5-28 μm) used as the observed flux
          > baseline throughout this app.

        ---

        #### Molecular Line Database
        - **Gordon et al. (2022)** — *The HITRAN2020 molecular spectroscopic database.*
          *Journal of Quantitative Spectroscopy & Radiative Transfer*, **277**, 107949.
          [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0022407321004416)
          > The HITRAN 2020 compilation that underpins all molecular line lists used here
          > (wavelengths, Einstein A coefficients, upper-state energies, degeneracies).

        - **Gordon et al. (2026)** — *The HITRAN2024 molecular spectroscopic database.*
          *Journal of Quantitative Spectroscopy & Radiative Transfer* (in press).
          [ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0022407326000014?via%3Dihub)
          > Most recent HITRAN release; line data served via the iSLAT file interface.

        ---

        **Source repositories**

        | Repository | Description |
        |------------|-------------|
        | [spexod/iSLAT](https://github.com/spexod/iSLAT/) | Stable main repository |
        | [John-M87/iSLATDevelopment](https://github.com/John-M87/iSLATDevelopment) | Development repository — **this app requires the latest build of the `main` branch on the dev repo** |

        > The APIs used here (`calc_intensity_batch`, `bulk_parameter_update_vectorized`,
        > `get_summed_flux_resampled`) are only available in the development branch.

        ---

        #### Python Libraries
        | Package | Version used | Purpose |
        |---------|-------------|---------|
        | [Streamlit](https://streamlit.io) | 1.57 | Interactive web-app framework |
        | [Plotly](https://plotly.com/python/) | ≥ 5.x | Interactive plots and heatmaps |
        | [NumPy](https://numpy.org) | ≥ 1.24 | Numerical array operations |
        | [Pandas](https://pandas.pydata.org) | ≥ 2.x | Tabular data handling |
        | [SciPy](https://scipy.org) | ≥ 1.10 | `gaussian_kde` for KDE plots |

        """
    )

st.divider()
st.caption("Data: Banzatti+2023b · HITRAN: Gordon+2026 · Models: McCaskill et al. (2026) · CS 4379G Milestone 3")
