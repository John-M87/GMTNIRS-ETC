"""End-to-end ETC pipeline (GMTNIRS_ETC.etc_pipeline), run offline on a flat spectrum."""

from dataclasses import replace

import numpy as np
import pytest

from conftest import INSTRUMENTS, make_flat_spectrum
from GMTNIRS_ETC.etc_pipeline import (
    EtcConfig,
    SlitConfig,
    TelluricConfig,
    reference_config_for_time_solve,
    run_etc,
    solve_total_time,
)
from GMTNIRS_ETC.file_handling import get_throughput_csv_path, load_instrument_config
from GMTNIRS_ETC.psg_interface import load_psg_config
from GMTNIRS_ETC.throughput import format_throughput_data, load_throughput_data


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


@pytest.mark.parametrize("instrument", INSTRUMENTS)
def test_telluric_template_is_the_instruments_site(instrument):
    """The instrument's PSG template starts at its observatory's altitude."""
    cfg = EtcConfig.for_instrument(instrument)
    site = cfg.instrument_config["observatory_info"]
    template = load_psg_config(cfg.telluric.template)
    assert template["ATMOSPHERE-DESCRIPTION"].startswith(f"Earth at {site['altitude_m']:.0f} m")
    assert template["ATMOSPHERE-PUNIT"] == "bar"
    assert dict(cfg.telluric.psg_params())["template"] == cfg.telluric.template
    assert cfg.telluric.observatory_altitude_km == 0.0


def test_explicit_telluric_template_is_kept():
    cfg = EtcConfig.for_instrument("GMTNIRS", telluric=TelluricConfig(template="custom.txt"))
    assert cfg.telluric.template == "custom.txt"


def test_instrument_without_site_uses_default_template():
    instrument_config = {k: v for k, v in load_instrument_config("GMTNIRS").items() if k != "observatory_info"}
    cfg = EtcConfig(instrument_config=instrument_config)
    assert cfg.telluric.template is None
    assert "template" not in dict(cfg.telluric.psg_params())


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
    fmt = format_throughput_data(load_throughput_data(get_throughput_csv_path(cfg.instrument_config)), bands=list(cfg.bands))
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
        flat_spectrum,
        telluric_curve=(wave, np.ones_like(wave)),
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


# ---------------------------------------------------------------------------
# Solving for the time needed to reach a target SNR
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(("target_snr", "band"), [(100.0, "K"), (100.0, "M"), (1000.0, "J")])
def test_solved_time_reaches_target_and_no_less_would(flat_spectrum, target_snr, band):
    config = make_config(mag_min=14.0, mag_max=14.0, exposure_time_s=120.0)
    reference = run_etc(reference_config_for_time_solve(config), flat_spectrum)
    solved = solve_total_time(reference, config, target_snr, band)

    n_exposures = solved.total_time_s / config.exposure_time_s
    assert n_exposures == int(n_exposures) >= 1
    assert solved.exposure_time_s == config.exposure_time_s
    assert run_etc(solved, flat_spectrum).snr_per_band[band][0] >= target_snr * (1 - 1e-9)
    if n_exposures > 1:
        fewer = replace(solved, total_time_s=solved.total_time_s - config.exposure_time_s)
        assert run_etc(fewer, flat_spectrum).snr_per_band[band][0] < target_snr


def test_time_solve_ignores_per_band_exposures(flat_spectrum):
    config = make_config(mag_min=14.0, mag_max=14.0, band_exposures={"K": (100.0, 5)})
    reference_config = reference_config_for_time_solve(config)
    assert reference_config.band_exposures is None
    assert reference_config.total_time_s == config.exposure_time_s
    solved = solve_total_time(run_etc(reference_config, flat_spectrum), config, 100.0, "K")
    assert solved.band_exposures is None


def test_time_solve_rejects_unselected_band_and_invalid_snr(flat_spectrum):
    config = make_config(bands=("J", "H"), mag_min=14.0, mag_max=14.0)
    reference = run_etc(reference_config_for_time_solve(config), flat_spectrum)
    with pytest.raises(ValueError, match="band K is not selected"):
        solve_total_time(reference, config, 100.0, "K")
    broken = replace(reference, snr_per_band={**reference.snr_per_band, "H": np.array([np.nan])})
    with pytest.raises(ValueError, match="SNR in band H is not a positive number"):
        solve_total_time(broken, config, 100.0, "H")


# ---------------------------------------------------------------------------
# Reference band outside the selected bands
# ---------------------------------------------------------------------------
def test_spectrum_span_covers_bands_and_anchor_filter():
    config = make_config(bands=("J", "H"), anchor_band="K")
    bands_lo, bands_hi = config.wavelength_span_um
    lo, hi = config.spectrum_span_um
    assert lo < bands_lo and hi > 2.432  # the Ks filter's red edge, beyond the H band
    assert bands_hi == pytest.approx(1.826)  # the ETC grid itself still covers only J and H


def test_anchor_band_need_not_be_selected(flat_spectrum):
    """J and H alone, scaled to K = 14, match the same bands from a run with every band selected."""
    all_bands = run_etc(make_config(mag_min=14.0, mag_max=14.0), flat_spectrum)
    config = make_config(bands=("J", "H"), anchor_band="K", mag_min=14.0, mag_max=14.0)
    lo, hi = config.spectrum_span_um
    j_and_h = run_etc(config, make_flat_spectrum(lo_um=lo, hi_um=hi))
    for bnd in ("J", "H"):
        assert np.isfinite(j_and_h.snr_per_band[bnd][0])
        assert j_and_h.snr_per_band[bnd][0] == pytest.approx(all_bands.snr_per_band[bnd][0], rel=1e-3)


def test_spectrum_missing_the_anchor_filter_raises(flat_spectrum):
    config = make_config(bands=("J", "H"), anchor_band="K")
    lo, hi = config.wavelength_span_um
    with pytest.raises(ValueError, match="of the Ks filter"):
        run_etc(config, make_flat_spectrum(lo_um=lo, hi_um=hi))


# ---------------------------------------------------------------------------
# Thermal background throughput
# ---------------------------------------------------------------------------
def _background_variance(result):
    return result.noise_components["Background"] ** 2


@pytest.mark.parametrize("instrument", INSTRUMENTS)
def test_background_ignores_slit_model(flat_spectrum, instrument):
    """Slit loss and Strehl apply to the point source, not to the background filling the slit."""
    on = run_etc(make_config(instrument), flat_spectrum)
    off = run_etc(make_config(instrument, slit=SlitConfig(enabled=False)), flat_spectrum)
    assert on.slit_result is not None
    np.testing.assert_allclose(_background_variance(on), _background_variance(off), rtol=1e-12)


def test_background_ignores_telluric_transmission(flat_spectrum):
    """The telescope's thermal emission is produced below the atmosphere."""
    cfg = make_config(telluric=TelluricConfig(enabled=True))
    wave = np.linspace(1.0, 5.5, 50)
    clear = run_etc(cfg, flat_spectrum, telluric_curve=(wave, np.ones_like(wave)))
    half = run_etc(cfg, flat_spectrum, telluric_curve=(wave, np.full_like(wave, 0.5)))
    static = run_etc(make_config(), flat_spectrum)
    np.testing.assert_allclose(_background_variance(half), _background_variance(clear), rtol=1e-12)
    np.testing.assert_allclose(_background_variance(half), _background_variance(static), rtol=1e-12)
    np.testing.assert_allclose(in_band_ratio(half.signal, clear.signal), 0.5)


@pytest.mark.parametrize("instrument", INSTRUMENTS)
def test_background_throughput_excludes_atmosphere_and_slit_rows(flat_spectrum, instrument):
    """Background throughput = total sheet throughput with the Atmosphere and Slit rows divided out."""
    cfg = make_config(instrument, slit=SlitConfig(enabled=False))
    result = run_etc(cfg, flat_spectrum)
    atm, slit = _row_product(cfg, "Atmosphere"), _row_product(cfg, "Slit")
    for band, info in result.band_info_dict.items():
        expected = info["total_band_throughput"] / (atm[band] * slit[band])
        assert info["background_band_throughput"] == pytest.approx(expected, rel=1e-12), band
