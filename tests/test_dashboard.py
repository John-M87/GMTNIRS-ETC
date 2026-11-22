"""End-to-end tests of the Streamlit dashboard with streamlit.testing.v1.AppTest.

The tests run offline: the PHOENIX and Sonora loaders are replaced by a flat
synthetic spectrum (see conftest.make_flat_spectrum), and the PSG telluric model
stays disabled (its default).
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import GMTNIRS_ETC.etc_pipeline
import GMTNIRS_ETC.photometry_utils
from conftest import make_flat_spectrum
from GMTNIRS_ETC import models

DASHBOARD = Path(__file__).resolve().parents[1] / "src" / "GMTNIRS_ETC" / "dashboard" / "dashboard.py"
TIMEOUT = 120

ETC_TAB_COUNT = 6  # SNR, SNR vs Mag, Signal, Noise, Telluric, Slit Throughput
NO_BANDS_ERROR = "Could not compute ETC quantities: Select at least one band for the ETC calculation."
CUSTOM_BASE_INFO = "Upload a custom model CSV in the Spectral Model panel to continue."


def _fake_model(*_args, **_kwargs):
    return make_flat_spectrum(lo_um=0.9, hi_um=6.0)


@pytest.fixture(autouse=True)
def offline_models(monkeypatch):
    """Replace the grid-model loaders with a flat spectrum and start with empty caches."""
    for name, grid in list(models.MODEL_GRIDS.items()):
        monkeypatch.setitem(models.MODEL_GRIDS, name, replace(grid, load=_fake_model))
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()


def run_app():
    return AppTest.from_file(str(DASHBOARD), default_timeout=TIMEOUT).run()


def assert_no_errors(at):
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def chart_specs(at):
    """Plotly specs of every rendered chart, keyed by the chart's element key."""
    return {el.proto.id: json.loads(el.proto.spec) for el in at.get("plotly_chart")}


def spectrum_trace_names(at):
    """Trace names of the Model-tab spectrum chart."""
    for el in at.get("plotly_chart"):
        spec = json.loads(el.proto.spec)
        if "spectrum_chart" in el.proto.id:
            return [trace.get("name") for trace in spec["data"]]
    raise AssertionError("spectrum chart not found")


def add_component(at):
    at.button(key="add_component").click().run()
    return at


def test_default_render():
    at = run_app()
    assert_no_errors(at)
    assert len(at.get("plotly_chart")) == 6
    assert not at.warning


def test_add_component_and_show_components():
    at = add_component(run_app())
    assert_no_errors(at)
    assert len(at.get("plotly_chart")) == 6
    names = spectrum_trace_names(at)
    assert names == ["Composite (2 components)"]

    at.checkbox(key="spectrum_show_components").check().run()
    assert_no_errors(at)
    names = spectrum_trace_names(at)
    assert names[0] == "Composite (2 components)"
    assert len(names) == 3
    assert names[1].startswith("Base: PHOENIX 10000 K")
    assert names[2].startswith("Comp 2: Sonora-Bobcat 2021 1000 K")


def test_no_bands_selected():
    at = run_app()
    bands = next(ms for ms in at.multiselect if ms.label == "Bands")
    bands.set_value([]).run()
    assert not at.exception
    errors = [e.value for e in at.error]
    assert errors == [NO_BANDS_ERROR] * ETC_TAB_COUNT
    # The Model tab still renders its chart.
    assert len(at.get("plotly_chart")) == 1


def test_unexpected_etc_error(monkeypatch):
    def broken_run_etc(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(GMTNIRS_ETC.etc_pipeline, "run_etc", broken_run_etc)
    at = run_app()
    assert len(at.exception) == ETC_TAB_COUNT
    assert len(at.error) == ETC_TAB_COUNT
    charts = at.get("plotly_chart")
    assert len(charts) == 1
    assert "spectrum_chart" in charts[0].proto.id


def test_composite_value_error(monkeypatch):
    def broken_composite(*_args, **_kwargs):
        raise ValueError("bad composite")

    monkeypatch.setattr(GMTNIRS_ETC.photometry_utils, "build_composite_spectrum", broken_composite)
    at = add_component(run_app())
    assert not at.exception
    warnings = [w.value for w in at.warning]
    assert warnings == ["Could not build composite spectrum: bad composite. Showing the base model only."]
    names = spectrum_trace_names(at)
    assert len(names) == 1
    assert not names[0].startswith("Composite")


def test_display_toggles():
    at = add_component(run_app())
    toggles = [
        "spectrum_between_bands",
        "spectrum_log_y",
        "spectrum_show_components",
        "signal_log_y",
        "noise_log_y",
        "snr_log_y",
        "snr_mag_log_y",
        "slit_log_y",
        # Must stay last: re-reading the "Magnitude for component breakdown" select
        # box after it appears fails inside AppTest (it re-applies format_func to an
        # already-formatted string). This is an AppTest bug, not an app bug.
        "noise_components_toggle",
    ]
    for key in toggles:
        box = at.checkbox(key=key)
        box.set_value(not box.value).run()
        assert_no_errors(at)
        assert len(at.get("plotly_chart")) == 6, key


def test_custom_csv_base():
    at = run_app()
    at.selectbox[0].set_value("Custom (CSV upload)").run()
    assert not at.exception
    assert len(at.get("plotly_chart")) == 0
    assert [i.value for i in at.info] == [CUSTOM_BASE_INFO]


def test_component_session_state_keys():
    at = add_component(run_app())
    assert_no_errors(at)
    for name in ("model", "teff", "logg", "z", "contrast", "vsini", "u1", "u2", "rv"):
        assert f"comp_{name}_2" in at.session_state, name
