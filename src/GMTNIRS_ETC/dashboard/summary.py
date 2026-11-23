"""Summary shown above the tabs: the run settings and one SNR card per band."""

from __future__ import annotations

import math

import numpy as np
import streamlit as st

from GMTNIRS_ETC.etc_pipeline import EtcConfig, EtcResult

_TIMES = "\u00d7"


def exposure_text(config: EtcConfig) -> str:
    """Exposure setup, e.g. ``12 x 300 s = 3600 s`` (with a multiplication sign)."""
    if config.band_exposures:
        return "per-band exposures"
    n_exp = config.total_time_s / config.exposure_time_s
    return f"{n_exp:g} {_TIMES} {config.exposure_time_s:g} s = {config.total_time_s:g} s"


def observation_text(config: EtcConfig, instrument_name: str, model_label: str, n_components: int, magnitude: float) -> str:
    """One line describing the run: instrument, model, magnitude and exposure."""
    model = model_label if n_components == 0 else f"{model_label} + {n_components} component{'s' if n_components > 1 else ''}"
    return f"{instrument_name}  |  {model}  |  {config.anchor_band} = {magnitude:.2f}  |  {exposure_text(config)}"


def _band_mask(result: EtcResult) -> np.ndarray:
    """Wavelength-grid points that fall inside any selected band."""
    mask = np.zeros(result.wl_grid_um.shape, dtype=bool)
    for info in result.band_info_dict.values():
        lo, hi = info["wl_range_um"]
        mask |= (result.wl_grid_um >= lo) & (result.wl_grid_um <= hi)
    return mask


def conditions_text(config: EtcConfig, result: EtcResult) -> str:
    """Which telluric and slit models the run used."""
    if not config.telluric.enabled:
        telluric = "Telluric: off (static atmosphere row)"
    elif result.telluric_applied:
        telluric = "Telluric: PSG model"
    else:
        telluric = "Telluric: PSG query failed, static atmosphere row used"

    if result.slit_result is None:
        slit = "Slit: static sheet row"
    else:
        mode = (config.slit_info or {}).get("mode", "seeing")
        throughput = result.slit_result["throughput"][_band_mask(result)]
        slit = f"Slit model: {mode}"
        if throughput.size:
            slit += f", throughput {np.nanmin(throughput):.2f} to {np.nanmax(throughput):.2f}"
    return f"{telluric}  |  {slit}"


def band_snr_at(result: EtcResult, mag_index: int) -> dict[str, float]:
    """Median SNR within each band at ``result.magnitude_array[mag_index]``."""
    return {bnd: float(values[mag_index]) for bnd, values in result.snr_per_band.items()}


def format_snr(value: float) -> str:
    return f"{value:,.0f}" if np.isfinite(value) else "n/a"


# ---------------------------------------------------------------------------
# Time to reach a target SNR
# ---------------------------------------------------------------------------
def required_exposures(result: EtcResult, config: EtcConfig, target_snr: float, mag_index: int) -> dict[str, tuple[int, float] | None]:
    """Whole exposures needed in each band to reach ``target_snr``, as ``(n_exposures, exposure_time_s)``.

    At a fixed exposure (frame) time every noise variance grows linearly with
    the total time: shot, background and dark current with the integration
    time, read noise with the number of exposures. The SNR therefore scales as
    sqrt(total time), so the required time is ``T * (target / SNR)**2``, rounded
    up to whole exposures. Each band uses its own exposure time and total when
    per-band exposures are set. A band whose SNR is not a positive number maps
    to None.
    """
    required = {}
    for bnd, snr in band_snr_at(result, mag_index).items():
        if not (np.isfinite(snr) and snr > 0):
            required[bnd] = None
            continue
        info = result.band_info_dict[bnd]
        exposure_time = float(info.get("exposure_time_s", config.exposure_time_s))
        total_time = float(info.get("integration_time_s", config.total_time_s))
        n_exposures = total_time / exposure_time * (target_snr / snr) ** 2
        # Round before ceil so floating-point noise (e.g. 48.000000001) does not add an exposure.
        required[bnd] = (max(1, math.ceil(round(n_exposures, 9))), exposure_time)
    return required


def format_duration(seconds: float) -> str:
    """A duration in the most readable unit: seconds, minutes or hours."""
    if seconds < 120:
        return f"{seconds:,.0f} s"
    if seconds < 3600:
        return f"{seconds / 60:,.1f} min"
    return f"{seconds / 3600:,.1f} h"


def required_time_text(required: tuple[int, float] | None) -> str:
    """E.g. ``48 x 300 s (4.0 h)`` (with a multiplication sign), or ``n/a``."""
    if required is None:
        return "n/a"
    n_exposures, exposure_time = required
    return f"{n_exposures:,} {_TIMES} {exposure_time:g} s ({format_duration(n_exposures * exposure_time)})"


# ---------------------------------------------------------------------------
# Dominant noise term
# ---------------------------------------------------------------------------
# Noise component name (etc_pipeline.NOISE_COMPONENT_NAMES) -> regime label.
NOISE_REGIMES = {
    "Shot": "Source-limited",
    "Background": "Background-limited",
    "Read": "Read-noise-limited",
    "Dark current": "Dark-current-limited",
}


def noise_regimes(result: EtcResult, mag_index: int) -> dict[str, tuple[str, float] | None]:
    """The dominant noise term in each band, as ``(component_name, variance_fraction)``.

    For every wavelength in the band each component's share of the total noise
    variance is computed; the dominant term is the one with the largest median
    share over the band, and its median share is returned. The shares do not
    depend on the total time (every variance grows linearly with it), only on
    the magnitude, exposure time and instrument. A band without valid noise maps
    to None.
    """
    variances = {name: np.asarray(sigma[mag_index], dtype=float) ** 2 for name, sigma in result.noise_components.items()}
    total = sum(variances.values())
    regimes = {}
    for bnd, info in result.band_info_dict.items():
        lo, hi = info["wl_range_um"]
        mask = (result.wl_grid_um >= lo) & (result.wl_grid_um <= hi) & np.isfinite(total) & (total > 0)
        if not mask.any():
            regimes[bnd] = None
            continue
        shares = {name: float(np.nanmedian(var[mask] / total[mask])) for name, var in variances.items()}
        dominant = max(shares, key=shares.get)
        regimes[bnd] = (dominant, shares[dominant])
    return regimes


def noise_regime_text(regime: tuple[str, float] | None) -> str:
    """E.g. ``Background-limited (78% of variance)``, or ``n/a``."""
    if regime is None:
        return "n/a"
    name, share = regime
    return f"{NOISE_REGIMES.get(name, name)} ({share:.0%} of variance)"


def render_summary(
    container,
    result: EtcResult | None,
    config: EtcConfig,
    *,
    instrument_name: str,
    model_label: str,
    n_components: int,
    target_snr: float,
):
    """Fill ``container`` with the run summary and the per-band SNR cards.

    Each card shows the band's median SNR, the time needed to reach
    ``target_snr`` and the dominant noise term. Draws nothing when the ETC run
    failed (the tabs report the error). When a magnitude range is swept, a
    slider picks the magnitude the cards show; it is display-only and runs as a
    fragment, so moving it does not rerun the app.
    """
    if result is None:
        return

    def fragment():
        mags = result.magnitude_array
        header = st.container()
        mag_index = 0
        if mags.size > 1:
            labels = [f"{m:.2f}" for m in mags]
            chosen = st.select_slider(
                f"{result.anchor_band}-band magnitude shown in the summary",
                options=labels,
                help="Display only: the magnitude whose per-band SNR the cards below show.",
            )
            mag_index = labels.index(chosen)

        header.markdown(f"**{observation_text(config, instrument_name, model_label, n_components, float(mags[mag_index]))}**")
        header.caption(conditions_text(config, result))

        snr = band_snr_at(result, mag_index)
        required = required_exposures(result, config, target_snr, mag_index)
        regimes = noise_regimes(result, mag_index)
        for col, (bnd, value) in zip(st.columns(len(snr)), snr.items(), strict=True):
            col.metric(f"{bnd} SNR", format_snr(value), border=True)
            col.caption(f"SNR {target_snr:g} in {required_time_text(required[bnd])}")
            col.caption(noise_regime_text(regimes[bnd]))
        st.caption(
            "Median SNR per resolution element within each band. The time to reach the target SNR "
            "(set under Observation in the sidebar) keeps the current exposure time and rounds up to "
            "whole exposures; SNR grows as the square root of the total time. The noise regime is the "
            "term with the largest share of the noise variance; it does not change with the total time."
        )

    fragment.__name__ = fragment.__qualname__ = "summary_fragment"
    with container:
        st.fragment(fragment)()
