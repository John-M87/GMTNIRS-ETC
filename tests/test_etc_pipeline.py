"""End-to-end ETC pipeline (GMTNIRS_ETC.etc_pipeline), run offline on a flat spectrum."""
import numpy as np
import pytest

from GMTNIRS_ETC.etc_pipeline import EtcConfig, TelluricConfig, SlitConfig, run_etc
from GMTNIRS_ETC.file_handling import get_throughput_csv_path
from GMTNIRS_ETC.throughput import format_throughput_data, load_throughput_data

from conftest import INSTRUMENTS


def make_config(instrument="GMTNIRS", **kwargs):
    kwargs.setdefault("n_wl_points", 2000)
    return EtcConfig.for_instrument(instrument, **kwargs)


def in_band_ratio(a, b):
    """Element-wise a / b restricted to finite (in-band) samples."""
    mask = np.isfinite(a) & np.isfinite(b)
    return a[mask] / b[mask]


def test_config_defaults_resolve_from_instrument_json():
    cfg = EtcConfig.for_instrument("GMTNIRS")
    assert cfg.bands == ("J", "H", "K", "L1", "L2", "M")
    assert cfg.anchor_band == "K"
    assert cfg.telescope_area_cm2 == pytest.approx(3.68e6)
    assert cfg.slit.wavefront_error_nm == pytest.approx(185.0)
    assert cfg.wavelength_span_um == pytest.approx((1.075, 5.4))


@pytest.mark.parametrize(
    "kwargs",
    [dict(bands=()), dict(bands=("Z",)), dict(mag_min=15.0, mag_max=10.0)],
    ids=["no-bands", "unknown-band", "empty-mag-range"],
)
def test_invalid_config_raises(kwargs):
    with pytest.raises(ValueError):
        make_config(**kwargs).validate()


def test_result_shapes_and_internal_consistency(flat_spectrum):
    cfg = make_config(mag_min=10.0, mag_max=16.0, mag_step=2.0)
    res = run_etc(cfg, flat_spectrum)
    assert res.snr.shape == res.signal.shape == res.noise.shape == (4, 2000)
    np.testing.assert_allclose(res.snr, res.signal / res.noise)
    quadrature = np.sqrt(sum(c**2 for c in res.noise_components.values()))
    np.testing.assert_allclose(quadrature, res.noise)
    # Brighter targets give higher SNR in every band.
    for band, snr in res.snr_per_band.items():
        assert np.all(np.diff(snr) < 0), band


def test_signal_scales_with_magnitude(flat_spectrum):
    res = run_etc(make_config(mag_min=10.0, mag_max=12.5, mag_step=2.5), flat_spectrum)
    np.testing.assert_allclose(in_band_ratio(res.signal[0], res.signal[1]), 10.0)


def test_identical_component_at_zero_contrast_doubles_signal(flat_spectrum):
    cfg = make_config()
    single = run_etc(cfg, flat_spectrum)
    double = run_etc(cfg, flat_spectrum, components=[(flat_spectrum, 0.0)])
    np.testing.assert_allclose(in_band_ratio(double.signal, single.signal), 2.0, rtol=1e-6)


def test_telluric_transmission_scales_signal(flat_spectrum):
    cfg = make_config(telluric=TelluricConfig(enabled=True))
    wave = np.linspace(1.0, 5.5, 50)
    clear = run_etc(cfg, flat_spectrum, telluric_curve=(wave, np.ones_like(wave)))
    half = run_etc(cfg, flat_spectrum, telluric_curve=(wave, np.full_like(wave, 0.5)))
    np.testing.assert_allclose(in_band_ratio(half.signal, clear.signal), 0.5)


def _row_product(cfg, name):
    """Per-band product of the throughput-sheet rows whose Object is ``name``."""
    fmt = format_throughput_data(
        load_throughput_data(get_throughput_csv_path(cfg.instrument_config)), bands=list(cfg.bands)
    )
    rows = fmt[fmt["Object"].astype(str).str.strip().str.lower() == name.lower()]
    return {b: float(rows[b].astype(float).prod()) for b in cfg.bands}


@pytest.mark.parametrize("instrument", INSTRUMENTS)
def test_telluric_model_replaces_static_atmosphere_row(flat_spectrum, instrument):
    """With a transmission-1 PSG curve the static 'Atmosphere' row must be divided out."""
    off_cfg = make_config(instrument)
    off = run_etc(off_cfg, flat_spectrum)
    wave = np.linspace(1.0, 5.5, 50)
    on = run_etc(
        make_config(instrument, telluric=TelluricConfig(enabled=True)),
        flat_spectrum, telluric_curve=(wave, np.ones_like(wave)),
    )
    atm = _row_product(off_cfg, "Atmosphere")
    for band in off_cfg.bands:
        lo, hi = on.band_info_dict[band]["wl_range_um"]
        mask = (on.wl_grid_um > lo) & (on.wl_grid_um < hi)
        ratio = on.signal[0, mask] / off.signal[0, mask]
        np.testing.assert_allclose(ratio, 1.0 / atm[band], rtol=1e-6, err_msg=band)


@pytest.mark.parametrize("instrument", INSTRUMENTS)
def test_slit_model_replaces_static_slit_row(flat_spectrum, instrument):
    """Enabling the slit model swaps the static 'Slit' row for the computed curve."""
    off = run_etc(make_config(instrument, slit=SlitConfig(enabled=False)), flat_spectrum)
    on_cfg = make_config(instrument)
    on = run_etc(on_cfg, flat_spectrum)
    slit_row = _row_product(on_cfg, "Slit")
    for band in on_cfg.bands:
        lo, hi = on.band_info_dict[band]["wl_range_um"]
        mask = (on.wl_grid_um > lo) & (on.wl_grid_um < hi)
        expected = on.slit_result["throughput"][mask] / slit_row[band]
        np.testing.assert_allclose(on.signal[0, mask] / off.signal[0, mask], expected, rtol=1e-6, err_msg=band)
