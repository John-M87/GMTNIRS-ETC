"""End-to-end tests of the Streamlit dashboard with streamlit.testing.v1.AppTest.

The tests run offline: the PHOENIX and Sonora loaders are replaced by a flat
synthetic spectrum (see conftest.make_flat_spectrum), and the PSG telluric model
stays disabled (its default).
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from conftest import make_flat_spectrum
from GMTNIRS_ETC import models
from GMTNIRS_ETC.dashboard import cache

DASHBOARD = Path(__file__).resolve().parents[1] / "src" / "GMTNIRS_ETC" / "dashboard" / "app.py"
TIMEOUT = 120

ETC_TAB_COUNT = 6  # SNR, SNR vs Mag, Signal, Noise, Telluric, Slit Throughput
NO_BANDS_ERROR = "Could not compute ETC quantities: Select at least one band for the ETC calculation."
CUSTOM_BASE_INFO = "Upload a custom model CSV in the Target input tab to continue."


def _fake_model(_teff, _logg, _metallicity, wl_lo, wl_hi, _download):
    """A flat spectrum over the requested range (Angstrom), like the real grid loaders."""
    return make_flat_spectrum(lo_um=wl_lo / 1e4, hi_um=wl_hi / 1e4)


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


def snr_cards(at):
    """The summary's per-band SNR cards (the Model tab has metrics of its own)."""
    return [m for m in at.metric if m.label.endswith(" SNR")]


def card_values(at):
    return [float(m.value.replace(",", "")) for m in snr_cards(at)]


def add_component(at):
    at.button(key="add_component").click().run()
    return at


def test_default_render():
    at = run_app()
    assert_no_errors(at)
    assert len(at.get("plotly_chart")) == 6
    assert not at.warning
    # One SNR card per band; a single magnitude needs no summary slider.
    assert [m.label for m in snr_cards(at)] == [f"{b} SNR" for b in ("J", "H", "K", "L1", "L2", "M")]
    assert not at.select_slider


def card_captions(at, prefix):
    return [c.value for c in results_panel(at).caption if c.value.startswith(prefix)]


def input_panel(at):
    """The left column holding every calculation input (the first column on the page)."""
    return at.main.children[0].children[0]


def results_panel(at):
    """The right column holding the messages, the summary and the plot tabs."""
    return at.main.children[0].children[1]


def panel_number_input(at, label):
    return next(ni for ni in input_panel(at).number_input if ni.label == label)


def switch_to_time_mode(at):
    input_panel(at).radio(key="calc_mode").set_value("Time for a target SNR").run()
    assert_no_errors(at)
    return at


def headline(at):
    return [m.value for m in results_panel(at).markdown if m.value.startswith("### Time for SNR")]


def test_snr_mode_cards_show_noise_regime_only():
    at = run_app()
    assert len([c for c in results_panel(at).caption if c.value.endswith("% of variance)")]) == 6
    assert not card_captions(at, "SNR 100 in ")
    assert not headline(at)
    assert not [ni for ni in input_panel(at).number_input if ni.label == "Target SNR"]
    assert not panel_number_input(at, "Total integration time (s)").disabled


def test_time_mode_solves_for_time():
    at = switch_to_time_mode(run_app())
    assert headline(at)[0].startswith("### Time for SNR 100 in K: ")
    assert len(card_captions(at, "SNR 100 in ")) == 6
    assert len([c for c in results_panel(at).caption if c.value.endswith("% of variance)")]) == 6
    # The run uses the solved time, so the K card reaches the target.
    k_snr = card_values(at)[[m.label for m in snr_cards(at)].index("K SNR")]
    assert k_snr >= 100
    assert panel_number_input(at, "Total integration time (s)").disabled
    # A single magnitude: no sweep inputs and no summary slider.
    assert not [ni for ni in input_panel(at).number_input if ni.label == "Max K-band magnitude"]
    assert not at.select_slider

    panel_number_input(at, "Target SNR").set_value(400.0).run()
    assert_no_errors(at)
    assert headline(at)[0].startswith("### Time for SNR 400 in K: ")
    assert len(card_captions(at, "SNR 400 in ")) == 6

    input_panel(at).selectbox(key="target_band_input").set_value("M").run()
    assert_no_errors(at)
    assert headline(at)[0].startswith("### Time for SNR 400 in M: ")


def test_inputs_keep_their_values_across_mode_switches():
    at = run_app()
    panel_number_input(at, "Min K-band magnitude").set_value(16.0).run()
    panel_number_input(at, "Max K-band magnitude").set_value(18.0).run()
    switch_to_time_mode(at)
    assert panel_number_input(at, "K-band magnitude").value == 16.0
    panel_number_input(at, "Target SNR").set_value(50.0).run()
    panel_number_input(at, "K-band magnitude").set_value(19.0).run()

    input_panel(at).radio(key="calc_mode").set_value("SNR for a given time").run()
    assert_no_errors(at)
    assert panel_number_input(at, "Min K-band magnitude").value == 19.0
    # The hidden sweep's maximum was raised to keep the range valid.
    assert panel_number_input(at, "Max K-band magnitude").value == 19.0

    switch_to_time_mode(at)
    assert panel_number_input(at, "Target SNR").value == 50.0


def test_summary_slider_picks_magnitude_for_cards():
    at = run_app()
    max_mag = next(ni for ni in input_panel(at).number_input if ni.label == "Max K-band magnitude")
    max_mag.set_value(16.0).run()
    assert_no_errors(at)
    slider = at.select_slider[0]
    assert slider.value == "14.00"
    bright = card_values(at)
    slider.set_value("16.00").run()
    assert_no_errors(at)
    faint = card_values(at)
    assert all(f < b for f, b in zip(faint, bright, strict=True))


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
    # The Model tab still renders its chart; the failed run shows no summary cards.
    assert len(at.get("plotly_chart")) == 1
    assert not snr_cards(at)


def test_reference_band_outside_selected_bands():
    """Deselecting the reference band (K) still scales the spectrum to the K magnitude."""
    at = run_app()
    all_bands = dict(zip([m.label for m in snr_cards(at)], card_values(at), strict=True))
    bands = next(ms for ms in at.multiselect if ms.label == "Bands")
    bands.set_value(["J", "H"]).run()
    assert_no_errors(at)
    assert [m.label for m in snr_cards(at)] == ["J SNR", "H SNR"]
    # Same K = 14 normalisation as with every band selected.
    assert card_values(at) == pytest.approx([all_bands["J SNR"], all_bands["H SNR"]], rel=1e-6)


def test_unexpected_etc_error(monkeypatch):
    def broken_run_etc(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(cache, "run_etc", broken_run_etc)
    at = run_app()
    assert len(at.exception) == ETC_TAB_COUNT
    assert len(at.error) == ETC_TAB_COUNT
    charts = at.get("plotly_chart")
    assert len(charts) == 1
    assert "spectrum_chart" in charts[0].proto.id


def test_composite_value_error(monkeypatch):
    def broken_composite(*_args, **_kwargs):
        raise ValueError("bad composite")

    monkeypatch.setattr(cache, "build_composite_spectrum", broken_composite)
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
    base_model = next(sb for sb in input_panel(at).selectbox if sb.label == "Model grid")
    base_model.set_value("Custom (CSV upload)").run()
    assert not at.exception
    assert len(at.get("plotly_chart")) == 0
    assert [i.value for i in at.info] == [CUSTOM_BASE_INFO]


def test_calculation_inputs_are_in_the_input_panel():
    at = run_app()
    assert_no_errors(at)
    assert not at.sidebar.children
    panel = input_panel(at)
    assert [t.label for t in panel.tabs] == ["Target", "Instrument", "Observation", "Conditions", "Advanced"]
    assert {"Model grid", "Instrument", "Magnitude reference band"} <= {sb.label for sb in panel.selectbox}
    assert panel.checkbox(key="use_telluric_controls")
    assert panel.checkbox(key="telluric_between_bands")
    assert "Bands" in {ms.label for ms in panel.multiselect}
    assert not panel.get("plotly_chart")
    # The results column holds the charts and only the tabs' display toggles
    # (plus the synced telluric checkbox).
    results = results_panel(at)
    assert len(results.get("plotly_chart")) == 6
    assert not results.selectbox
    assert not results.multiselect
    assert not results.number_input


def test_component_session_state_keys():
    at = add_component(run_app())
    assert_no_errors(at)
    for name in ("model", "teff", "logg", "z", "contrast", "vsini", "u1", "u2", "rv"):
        assert f"comp_{name}_2" in at.session_state, name


def test_telluric_enabled_from_tab_syncs_and_renders(monkeypatch):
    def fake_telluric_curve(band_specs, _psg_params):
        wave = np.concatenate([np.linspace(lo, hi, 50) for _label, lo, hi, _r in band_specs])
        return wave, np.full(wave.size, 0.8)

    monkeypatch.setattr(cache, "query_telluric_curve", fake_telluric_curve)
    at = run_app()
    at.checkbox(key="use_telluric_tab").check().run()
    assert_no_errors(at)
    assert at.checkbox(key="use_telluric_controls").value
    assert len(at.get("plotly_chart")) == 7
    assert not at.info
