"""Spectral Model panel: base-model picker, wavelength range, post-processing and additional components.

The panel only fills the containers it is given (see ``PageLayout``); it never
creates page-level structure. It returns a :class:`ModelPanel` with every model
input, so no other code reads its widgets.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from GMTNIRS_ETC.dashboard.labels import COMPACT_PICKER_LABELS, CUSTOM_CSV_HELP, FULL_PICKER_LABELS, MSG_COMPONENTS_WITHOUT_CSV
from GMTNIRS_ETC.models import (
    BASE_GRID_DEFAULTS,
    COMPONENT_GRID_DEFAULTS,
    CUSTOM_CSV_WL_UNIT_OPTIONS,
    CUSTOM_MODEL_CHOICE,
    DEFAULT_WL_HI_ANGSTROM,
    DEFAULT_WL_LO_ANGSTROM,
    MODEL_CHOICES,
    MODEL_GRIDS,
    Component,
    ModelSpec,
)

# Session-state keys of the base model's custom-CSV widgets (its other widgets use automatic keys).
_BASE_KEYS = {"csv": "custom_base_csv", "wl_unit": "custom_base_wl_unit"}.get


@dataclass(frozen=True)
class ModelPanel:
    """Every input of the Spectral Model panel."""

    base: ModelSpec  # includes post-processing (vsini, u1, u2, rv) and the download flag
    components: tuple[Component, ...]  # additional components with an uploaded CSV or a grid model
    wl_lo: float  # Angstrom
    wl_hi: float  # Angstrom
    normalize: bool
    norm_scalar: float


def render_model_panel(
    model_header: DeltaGenerator,
    postproc_box: DeltaGenerator,
    components_box: DeltaGenerator,
    display_box: DeltaGenerator,
    *,
    anchor_band: str,
) -> ModelPanel:
    """Render the Spectral Model panel into its four containers.

    ``model_header`` gets the base-model picker, ``postproc_box`` the base
    model's post-processing inputs, ``components_box`` the additional components
    and ``display_box`` the Model tab's wavelength range and normalise checkbox.
    ``anchor_band`` is the ETC magnitude reference band, used in the components' labels.
    """
    base_selection = render_model_selector(model_header, keys=_BASE_KEYS, grid_defaults=BASE_GRID_DEFAULTS, default_model="PHOENIX")
    wl_lo, wl_hi, normalize = _render_wavelength_row(display_box)

    base_post = render_post_processing([postproc_box] * 4, keys=_BASE_KEYS)
    norm_scalar = postproc_box.number_input(
        "Normalization scalar",
        min_value=0.0,
        value=1.0,
        step=0.1,
        format="%.4f",
        help="Multiply the final flux by this scalar (e.g. to match a data spectrum's flux level).",
    )

    # Additional components reuse the base model's download setting.
    components = _render_components(components_box, anchor_band=anchor_band, download=base_selection.download)
    return ModelPanel(
        base=replace(base_selection, **base_post),
        components=tuple(components),
        wl_lo=wl_lo,
        wl_hi=wl_hi,
        normalize=normalize,
        norm_scalar=norm_scalar,
    )


def _render_wavelength_row(container):
    """Min / max wavelength (Angstrom) in one row, with the normalise checkbox below."""
    wl_cols = container.columns(2)
    wl_lo = wl_cols[0].number_input(
        "Min wavelength (Angstrom)",
        value=DEFAULT_WL_LO_ANGSTROM,
        min_value=0.1,
        max_value=60_000.0,
        step=0.1,
        format="%.2f",
    )
    wl_hi = wl_cols[1].number_input(
        "Max wavelength (Angstrom)",
        value=DEFAULT_WL_HI_ANGSTROM,
        min_value=0.2,
        max_value=60_000.0,
        step=0.1,
        format="%.2f",
    )
    normalize = container.checkbox("Normalize spectrum", value=False)
    return wl_lo, wl_hi, normalize


# ---------------------------------------------------------------------------
# Model pickers (shared by the base model and the additional components)
# ---------------------------------------------------------------------------
def _closest_index(points, value):
    """Index of the grid point closest to ``value`` (for default selection)."""
    return int(np.argmin(np.abs(np.asarray(points, dtype=float) - value)))


def render_model_selector(container, *, keys, grid_defaults, default_model, compact=False, download=None):
    """Render a model picker in ``container``: a grid and its parameters, or a CSV upload.

    ``keys(name)`` returns the session-state key for each widget ("model", "csv",
    "wl_unit", "teff", "logg", "z"), or None for an automatic one. When ``download``
    is None the "Download from FTP" checkbox is shown below the grid choice;
    otherwise the given value is used. Returns a :class:`ModelSpec` without
    post-processing (see :func:`render_post_processing`).
    """
    # Inputs are stacked rather than placed in columns: columns are too narrow in the input panel.
    labels = COMPACT_PICKER_LABELS if compact else FULL_PICKER_LABELS
    label, help_ = labels["model"]
    model = container.selectbox(label, options=MODEL_CHOICES, index=MODEL_CHOICES.index(default_model), key=keys("model"), help=help_)
    if download is None:
        if model == CUSTOM_MODEL_CHOICE:
            download = False
        else:
            download = container.checkbox("Download from FTP", value=True, help="Fetch models from the server instead of a local path.")

    if model == CUSTOM_MODEL_CHOICE:
        csv_file = container.file_uploader("Custom model CSV", type=["csv", "txt"], key=keys("csv"), help=CUSTOM_CSV_HELP)
        wl_unit = container.selectbox(
            "Wavelength unit",
            options=list(CUSTOM_CSV_WL_UNIT_OPTIONS),
            index=0,
            key=keys("wl_unit"),
            help="Unit of the wavelength column in the uploaded CSV.",
        )
        return ModelSpec(
            model=model,
            csv_bytes=csv_file.getvalue() if csv_file is not None else None,
            csv_name=csv_file.name if csv_file is not None else None,
            csv_wl_unit=CUSTOM_CSV_WL_UNIT_OPTIONS[wl_unit],
            download=download,
        )

    grid = MODEL_GRIDS[model]
    defaults = grid_defaults[model]
    values = []
    for name, points, default in zip(("teff", "logg", "z"), (grid.teff_points, grid.logg_points, grid.metallicity_points), defaults, strict=True):
        label, help_ = labels[name]
        values.append(container.selectbox(label, options=list(points), index=_closest_index(points, default), key=keys(name), help=help_))
    teff, logg, metallicity = values
    return ModelSpec(model=model, teff=int(teff), logg=float(logg), metallicity=float(metallicity), download=download)


def render_post_processing(containers, *, keys, compact=False):
    """Render the v sin i, u1, u2 and RV inputs, one per container; return them as floats.

    The base model passes the same expander four times (stacked inputs); each
    additional component passes a 2x2 grid of columns.
    """
    labels = COMPACT_PICKER_LABELS if compact else FULL_PICKER_LABELS
    limits = {"vsini": (0.0, 200.0, 1.0), "u1": (0.0, 1.0, 0.05), "u2": (0.0, 1.0, 0.05), "rv": (-500.0, 500.0, 1.0)}
    values = {}
    for container, (name, (lo, hi, step)) in zip(containers, limits.items(), strict=True):
        label, help_ = labels[name]
        values[name] = float(container.number_input(label, min_value=lo, max_value=hi, value=0.0, step=step, key=keys(name), help=help_))
    return values


# ---------------------------------------------------------------------------
# Additional model components (composite spectrum)
# ---------------------------------------------------------------------------
def _render_components(box, *, anchor_band, download):
    """Render the "Additional model components" expander; return the usable components.

    The base model acts as the base component; each additional component is
    offset from it by a contrast (delta-mag) in the ETC magnitude reference band.
    Component ids live in session state so components keep their widgets (keys
    ``comp_<name>_<id>``) across reruns. Custom-CSV components without an
    uploaded file are dropped with a warning.
    """
    if "extra_component_ids" not in st.session_state:
        st.session_state["extra_component_ids"] = []
        st.session_state["next_component_id"] = 2

    box.caption(
        "Combine multiple model spectra into one composite. The model above is the "
        f"base component: the magnitude range applies to it in the {anchor_band} "
        "band. Each added component is offset by a contrast (\u0394mag) in the same band "
        "(positive = fainter)."
    )
    if box.button("Add component", key="add_component"):
        st.session_state["extra_component_ids"].append(st.session_state["next_component_id"])
        st.session_state["next_component_id"] += 1

    components = []
    for comp_id in list(st.session_state["extra_component_ids"]):
        box.divider()
        hdr_cols = box.columns([3, 1])
        hdr_cols[0].markdown(f"**Component {comp_id}**")
        if hdr_cols[1].button("Remove", key=f"remove_component_{comp_id}"):
            st.session_state["extra_component_ids"].remove(comp_id)
            st.rerun()

        def comp_keys(name, comp_id=comp_id):
            return f"comp_{name}_{comp_id}"

        selection = render_model_selector(
            box,
            keys=comp_keys,
            grid_defaults=COMPONENT_GRID_DEFAULTS,
            default_model="Sonora-Bobcat 2021",
            compact=True,
            download=download,
        )
        contrast = box.number_input(
            f"Contrast \u0394mag ({anchor_band} band)",
            value=5.0,
            step=0.25,
            format="%.2f",
            key=f"comp_contrast_{comp_id}",
            help="Magnitude difference relative to the base component in the magnitude reference band; positive = fainter.",
        )
        # Two rows of two columns (vsini, u1 / u2, RV): four columns are too narrow in the input panel.
        post = render_post_processing([*box.columns(2), *box.columns(2)], keys=comp_keys, compact=True)
        components.append(Component(comp_id, replace(selection, **post), float(contrast)))

    missing_csv_ids = [comp.id for comp in components if comp.spec.is_custom and comp.spec.csv_bytes is None]
    if missing_csv_ids:
        box.warning(MSG_COMPONENTS_WITHOUT_CSV.format(ids=", ".join(str(cid) for cid in missing_csv_ids)))
        components = [comp for comp in components if comp.id not in missing_csv_ids]
    return components
