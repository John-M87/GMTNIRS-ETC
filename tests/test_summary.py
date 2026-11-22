"""Tests of the dashboard summary helpers (text and per-band SNR values)."""

from dataclasses import replace

import numpy as np
import pytest

from GMTNIRS_ETC.dashboard.summary import (
    band_snr_at,
    conditions_text,
    exposure_text,
    format_snr,
    observation_text,
)
from GMTNIRS_ETC.etc_pipeline import EtcConfig, SlitConfig, TelluricConfig, run_etc

TIMES = "\u00d7"


@pytest.fixture(scope="module")
def config():
    return EtcConfig.for_instrument("GMTNIRS", mag_min=14.0, mag_max=16.0, mag_step=1.0)


@pytest.fixture(scope="module")
def result(config, flat_spectrum):
    return run_etc(config, flat_spectrum)


def test_exposure_text_global_and_per_band(config):
    assert exposure_text(config) == f"12 {TIMES} 300 s = 3600 s"
    assert exposure_text(replace(config, band_exposures={"K": (100.0, 3)})) == "per-band exposures"


def test_observation_text(config):
    assert observation_text(config, "GMTNIRS", "PHOENIX 3000 K", 0, 14.0) == (
        f"GMTNIRS  |  PHOENIX 3000 K  |  K = 14.00  |  12 {TIMES} 300 s = 3600 s"
    )
    assert "PHOENIX 3000 K + 1 component  |" in observation_text(config, "GMTNIRS", "PHOENIX 3000 K", 1, 14.0)
    assert "PHOENIX 3000 K + 2 components  |" in observation_text(config, "GMTNIRS", "PHOENIX 3000 K", 2, 14.0)


def test_conditions_text_defaults_report_slit_model(config, result):
    text = conditions_text(config, result)
    assert text.startswith("Telluric: off (static atmosphere row)  |  Slit model: diffraction, throughput ")
    lo, hi = (float(v) for v in text.rsplit("throughput ", 1)[1].split(" to "))
    assert 0.0 < lo < hi <= 1.0


def test_conditions_text_static_slit(config, flat_spectrum):
    static = replace(config, slit=SlitConfig(enabled=False))
    assert conditions_text(static, run_etc(static, flat_spectrum)).endswith("Slit: static sheet row")


def test_conditions_text_telluric_applied_and_failed(config, flat_spectrum):
    with_telluric = replace(config, telluric=TelluricConfig(enabled=True))
    wave = np.linspace(1.0, 5.5, 200)
    applied = run_etc(with_telluric, flat_spectrum, telluric_curve=(wave, np.full(wave.size, 0.9)))
    failed = run_etc(with_telluric, flat_spectrum, telluric_curve=(None, None))
    assert conditions_text(with_telluric, applied).startswith("Telluric: PSG model  |")
    assert conditions_text(with_telluric, failed).startswith("Telluric: PSG query failed, static atmosphere row used  |")


def test_band_snr_at_matches_result(result):
    for i in range(result.magnitude_array.size):
        snr = band_snr_at(result, i)
        assert list(snr) == list(result.snr_per_band)
        for bnd, value in snr.items():
            assert value == pytest.approx(result.snr_per_band[bnd][i])
    # Fainter magnitudes give lower SNR in every band.
    assert all(band_snr_at(result, 2)[b] < band_snr_at(result, 0)[b] for b in result.snr_per_band)


def test_format_snr():
    assert format_snr(1234.4) == "1,234"
    assert format_snr(float("nan")) == "n/a"
