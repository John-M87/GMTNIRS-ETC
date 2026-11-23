"""Tests of the dashboard summary helpers (text and per-band SNR values)."""

from dataclasses import replace

import numpy as np
import pytest

from GMTNIRS_ETC.dashboard.summary import (
    band_snr_at,
    conditions_text,
    exposure_text,
    format_duration,
    format_snr,
    noise_regime_text,
    noise_regimes,
    observation_text,
    required_time_text,
    solved_time_text,
)
from GMTNIRS_ETC.etc_pipeline import EtcConfig, SlitConfig, TelluricConfig, required_exposures, run_etc


@pytest.fixture(scope="module")
def config():
    return EtcConfig.for_instrument("GMTNIRS", mag_min=14.0, mag_max=16.0, mag_step=1.0)


@pytest.fixture(scope="module")
def result(config, flat_spectrum):
    return run_etc(config, flat_spectrum)


def test_exposure_text_global_and_per_band(config):
    assert exposure_text(config) == "12 x 300 s = 3600 s"
    assert exposure_text(replace(config, band_exposures={"K": (100.0, 3)})) == "per-band exposures"


def test_observation_text(config):
    assert observation_text(config, "GMTNIRS", "PHOENIX 3000 K", 0, 14.0) == ("GMTNIRS  |  PHOENIX 3000 K  |  K = 14.00  |  12 x 300 s = 3600 s")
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


# ---------------------------------------------------------------------------
# Time to reach a target SNR
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("target_snr", [50.0, 500.0])
def test_required_exposures_reach_the_target_and_no_fewer_would(config, result, flat_spectrum, target_snr):
    """Re-running the ETC with the required number of exposures reaches the target; one fewer does not."""
    required = required_exposures(result, config, target_snr, mag_index=0)
    for bnd, (n_exposures, exposure_time) in required.items():
        assert exposure_time == config.exposure_time_s
        enough = run_etc(replace(config, total_time_s=n_exposures * exposure_time), flat_spectrum)
        assert enough.snr_per_band[bnd][0] >= target_snr * (1 - 1e-9), bnd
        if n_exposures > 1:
            fewer = run_etc(replace(config, total_time_s=(n_exposures - 1) * exposure_time), flat_spectrum)
            assert fewer.snr_per_band[bnd][0] < target_snr, bnd


def test_required_exposures_use_per_band_exposure_time(config, flat_spectrum):
    per_band = replace(config, band_exposures={"K": (100.0, 5)})
    required = required_exposures(run_etc(per_band, flat_spectrum), per_band, 100.0, mag_index=0)
    assert required["K"][1] == 100.0
    # Bands missing from band_exposures fall back to the global exposure time.
    assert required["J"][1] == config.exposure_time_s


def test_required_exposures_at_least_one_and_none_without_snr(config, result):
    assert all(n == 1 for n, _t in required_exposures(result, config, 1.0, mag_index=0).values())
    broken = replace(result, snr_per_band={**result.snr_per_band, "K": np.full(3, np.nan), "H": np.zeros(3)})
    required = required_exposures(broken, config, 100.0, mag_index=0)
    assert required["K"] is None
    assert required["H"] is None
    assert required["J"] is not None


def test_solved_time_text(config):
    solved = replace(config, total_time_s=600.0)
    assert solved_time_text(solved, 100.0, "K") == "Time for SNR 100 in K: 2 x 300 s (10.0 min)"


def test_required_time_text_and_durations():
    assert required_time_text((12, 300.0)) == "12 x 300 s (1.0 h)"
    assert required_time_text((2_000, 300.0)) == "2,000 x 300 s (166.7 h)"
    assert required_time_text(None) == "n/a"
    assert format_duration(90) == "90 s"
    assert format_duration(600) == "10.0 min"
    assert format_duration(5400) == "1.5 h"


# ---------------------------------------------------------------------------
# Dominant noise term
# ---------------------------------------------------------------------------
def test_noise_regimes_bright_target(result):
    """At K = 14 the near-IR bands are source-limited and the thermal M band is background-limited."""
    regimes = noise_regimes(result, mag_index=0)
    assert list(regimes) == list(result.band_info_dict)
    assert {regimes[b][0] for b in ("J", "H", "K")} == {"Shot"}
    assert regimes["M"][0] == "Background"
    assert all(0.25 <= share <= 1.0 for _name, share in regimes.values())


def test_noise_regimes_faint_target_is_read_noise_limited(flat_spectrum):
    faint = EtcConfig.for_instrument("GMTNIRS", mag_min=22.0, mag_max=22.0)
    regimes = noise_regimes(run_etc(faint, flat_spectrum), mag_index=0)
    assert {regimes[b][0] for b in ("J", "H", "K")} == {"Read"}


def test_noise_regimes_do_not_depend_on_total_time(config, result, flat_spectrum):
    longer = run_etc(replace(config, total_time_s=10 * config.total_time_s), flat_spectrum)
    for bnd, (name, share) in noise_regimes(result, mag_index=1).items():
        longer_name, longer_share = noise_regimes(longer, mag_index=1)[bnd]
        assert longer_name == name
        assert longer_share == pytest.approx(share)


def test_noise_regime_text():
    assert noise_regime_text(("Background", 0.784)) == "Background-limited (78% of variance)"
    assert noise_regime_text(("Read", 0.5)) == "Read-noise-limited (50% of variance)"
    assert noise_regime_text(None) == "n/a"
