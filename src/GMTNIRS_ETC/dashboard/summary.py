"""Summary shown above the tabs: the run settings and one SNR card per band."""

from __future__ import annotations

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


def render_summary(container, result: EtcResult | None, config: EtcConfig, *, instrument_name: str, model_label: str, n_components: int):
    """Fill ``container`` with the run summary and the per-band SNR cards.

    Draws nothing when the ETC run failed (the tabs report the error). When a
    magnitude range is swept, a slider picks the magnitude the cards show; it is
    display-only and runs as a fragment, so moving it does not rerun the app.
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
        for col, (bnd, value) in zip(st.columns(len(snr)), snr.items(), strict=True):
            col.metric(f"{bnd} SNR", format_snr(value), border=True)
        st.caption("Median SNR per resolution element within each band.")

    fragment.__name__ = fragment.__qualname__ = "summary_fragment"
    with container:
        st.fragment(fragment)()
