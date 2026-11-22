"""Helpers shared by the dashboard tabs: context, charts, CSV export and ETC error handling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import streamlit as st

from GMTNIRS_ETC.dashboard.cache import EXPECTED_ERRORS
from GMTNIRS_ETC.dashboard.labels import MSG_ETC_FAILED, MSG_ETC_UNEXPECTED
from GMTNIRS_ETC.etc_pipeline import SlitConfig


@dataclass(frozen=True)
class DashboardContext:
    """What the ETC tabs need besides the ETC result (titles, captions, plotted magnitudes)."""

    instrument_name: str
    title_suffix: str  # "<instrument>  |  <model>  |  <params>", appended to the plot titles
    mags_to_plot: np.ndarray | None  # magnitudes drawn as curves (display-only down-sampling)
    slit_info: dict | None  # the instrument's slit_info block, for the slit-tab captions
    slit_params: SlitConfig  # the resolved slit parameters, for the slit-tab captions


def log_scale_toggle(name, axis, default=False):
    """The per-tab "Log scale (y-axis)" checkbox (session-state key <name>_log_y)."""
    return st.checkbox(
        "Log scale (y-axis)",
        value=default,
        key=f"{name}_log_y",
        help=f"Plot the {axis} axis on a logarithmic scale.",
    )


def show_chart(fig, key):
    """Render a Plotly figure at full width."""
    st.plotly_chart(fig, width="stretch", key=key)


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


def show_etc_error(error):
    """Report a failed ETC run: a short message for expected errors, else the traceback."""
    if isinstance(error, EXPECTED_ERRORS):
        st.error(MSG_ETC_FAILED.format(exc=error))
    else:
        st.error(MSG_ETC_UNEXPECTED)
        st.exception(error)


def etc_tab(tab, body, result, error, ctx, *, requires=None, missing_message=""):
    """Render ``body(result, ctx)`` in ``tab`` as a Streamlit fragment.

    It handles what every ETC tab shares: if the ETC run failed (``result`` is
    None), ``error`` is reported instead of the body; if ``requires`` names an
    :class:`EtcResult` attribute that is None (optional data such as the
    telluric curve or the slit model), ``missing_message`` is shown with
    ``st.info``. Widgets inside the body rerun only this fragment, not the
    whole app.
    """

    def fragment():
        if result is None:
            show_etc_error(error)
        elif requires is not None and getattr(result, requires) is None:
            st.info(missing_message)
        else:
            body(result, ctx)

    # A distinct name per tab keeps each fragment's identity unambiguous.
    fragment.__name__ = fragment.__qualname__ = f"{body.__name__}_fragment"
    with tab:
        st.fragment(fragment)()
