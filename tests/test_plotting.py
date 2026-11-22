"""Unit tests for GMTNIRS_ETC.plotting (trace counts and shared styling)."""

import numpy as np
import pytest

from GMTNIRS_ETC import plotting
from GMTNIRS_ETC.plotting import (
    build_etc_figure,
    build_noise_components_figure,
    build_slit_throughput_figure,
    build_snr_vs_mag_figure,
    build_spectrum_figure,
    build_telluric_figure,
)

WL_UM = np.linspace(1.0, 5.0, 100)
MAGS = np.array([12.0, 13.0, 14.0, 15.0])
BAND_INFO = {
    "J": {"wl_range_um": (1.1, 1.3), "color": "#ff0000"},
    "K": {"wl_range_um": (2.0, 2.4), "color": "#00ff00"},
    "M": {"wl_range_um": (4.5, 4.9), "color": "#0000ff"},
}
BAND_RANGES = {bnd: (*info["wl_range_um"], info["color"]) for bnd, info in BAND_INFO.items()}


def assert_shared_style(fig, height=plotting.FIGURE_HEIGHT, legend_y=plotting.LEGEND_Y):
    layout = fig.layout
    assert layout.height == height
    assert layout.legend.y == legend_y
    assert layout.legend.orientation == "h"
    assert layout.hovermode == "x unified"
    assert layout.xaxis.gridcolor == plotting.GRID_COLOR
    assert layout.yaxis.gridcolor == plotting.GRID_COLOR


def assert_band_shading(fig, expected):
    """``expected`` is a list of (label, x0, x1) in drawing order."""
    assert [(a.text, s.x0, s.x1) for s, a in zip(fig.layout.shapes, fig.layout.annotations, strict=True)] == expected
    assert all(s.opacity == plotting.BAND_OPACITY for s in fig.layout.shapes)


ALL_BANDS = [("J", 1.1, 1.3), ("K", 2.0, 2.4), ("M", 4.5, 4.9)]


@pytest.mark.parametrize("log_y", [False, True])
def test_etc_figure_one_trace_per_plotted_magnitude(log_y):
    values = np.vstack([WL_UM * k for k in range(len(MAGS))])
    fig = build_etc_figure(WL_UM, values, MAGS, MAGS[::2], BAND_INFO, "SNR", "title", mag_label="K-mag", log_y=log_y)
    assert [t.name for t in fig.data] == ["K-mag = 12.0", "K-mag = 14.0"]
    assert fig.layout.yaxis.type == ("log" if log_y else "linear")
    assert fig.layout.title.text == "title"
    assert_shared_style(fig)
    assert_band_shading(fig, ALL_BANDS)


def test_noise_components_figure_traces():
    fig = build_noise_components_figure(WL_UM, WL_UM, {"Shot": WL_UM, "Read": WL_UM}, BAND_INFO, "t")
    assert [t.name for t in fig.data] == ["Total", "Shot", "Read"]
    assert fig.layout.yaxis.title.text == "Noise (e\u207b)"
    assert_shared_style(fig)
    assert_band_shading(fig, ALL_BANDS)


def test_slit_figure_ao_and_seeing_traces():
    common = {"throughput": WL_UM, "slit_transmission": WL_UM, "theta_diff_arcsec": WL_UM, "theta_tot_arcsec": WL_UM}
    ao = build_slit_throughput_figure(WL_UM, {**common, "strehl": WL_UM}, BAND_INFO, "t")
    assert [t.name for t in ao.data] == ["Total slit throughput", "Slit transmission", "Strehl ratio", "Diffraction limit (arcsec)"]
    seeing = build_slit_throughput_figure(WL_UM, {**common, "theta_seeing_arcsec": WL_UM}, BAND_INFO, "t", log_y=True)
    assert [t.name for t in seeing.data] == ["Total slit throughput", "Slit transmission", "Seeing FWHM (arcsec)", "Diffraction limit (arcsec)"]
    assert tuple(ao.layout.yaxis.range) == (0, 1.05)
    assert seeing.layout.yaxis.range is None
    assert ao.layout.yaxis2.side == "right"
    assert_shared_style(ao)


def test_snr_vs_mag_figure_skips_missing_bands():
    fig = build_snr_vs_mag_figure(MAGS, {"J": MAGS, "M": MAGS}, BAND_INFO, "t", mag_label="K-mag")
    assert [t.name for t in fig.data] == ["J", "M"]
    assert fig.layout.yaxis.type == "log"
    assert fig.layout.xaxis.title.text == "K-mag"
    assert not fig.layout.shapes
    assert_shared_style(fig)


def test_telluric_figure_breaks_line_between_bands():
    wave = np.concatenate([np.linspace(1.1, 1.3, 50), np.linspace(2.0, 2.4, 50)])
    fig = build_telluric_figure(wave, np.full(wave.size, 0.9), BAND_INFO, "t")
    assert len(fig.data) == 1
    y = np.asarray(fig.data[0].y, dtype=float)
    assert y.size == wave.size + 1
    assert np.isnan(y).sum() == 1
    assert tuple(fig.layout.yaxis.range) == (0, 1.05)
    assert_shared_style(fig)


def test_spectrum_figure_style_and_clipped_bands():
    wl_a = np.linspace(10750.0, 25000.0, 500)  # covers J and part of K, not M
    fig = build_spectrum_figure(wl_a, np.ones_like(wl_a), BAND_RANGES, trace_name="base", title="t", flux_label="Flux")
    assert [t.name for t in fig.data] == ["base"]
    assert_shared_style(fig, height=plotting.SPECTRUM_FIGURE_HEIGHT, legend_y=plotting.SPECTRUM_LEGEND_Y)
    assert fig.layout.xaxis.title.text == plotting.WAVELENGTH_ANGSTROM_LABEL
    assert fig.layout.yaxis.title.text == "Flux"
    assert_band_shading(fig, [("J", 11000.0, 13000.0), ("K", 20000.0, 24000.0)])

    narrow = np.linspace(12000.0, 21000.0, 100)  # J and K are both clipped
    fig = build_spectrum_figure(narrow, np.ones_like(narrow), BAND_RANGES, trace_name="base", title="t", flux_label="Flux")
    assert_band_shading(fig, [("J", 12000.0, 13000.0), ("K", 20000.0, 21000.0)])


def test_spectrum_figure_hides_flux_between_bands():
    wl_a = np.linspace(10000.0, 30000.0, 2001)
    fig = build_spectrum_figure(
        wl_a, np.ones_like(wl_a), BAND_RANGES, trace_name="base", title="t", flux_label="Flux", show_between_bands=False, log_y=True
    )
    y = np.asarray(fig.data[0].y, dtype=float)
    in_band = ((wl_a >= 11000) & (wl_a <= 13000)) | ((wl_a >= 20000) & (wl_a <= 24000))
    assert np.all(y[in_band] == 1.0)
    assert np.all(np.isnan(y[~in_band]))
    assert fig.layout.yaxis.type == "log"


def test_spectrum_figure_component_overlays():
    wl_a = np.linspace(10000.0, 30000.0, 100)
    components = [("Base", wl_a, np.ones_like(wl_a)), ("Comp 2", wl_a, np.zeros_like(wl_a))]
    fig = build_spectrum_figure(wl_a, np.ones_like(wl_a), {}, trace_name="Composite (2 components)", title="t", flux_label="F", components=components)
    assert [t.name for t in fig.data] == ["Composite (2 components)", "Base", "Comp 2"]
    assert [t.opacity for t in fig.data[1:]] == [0.65, 0.65]
    assert not fig.layout.shapes
