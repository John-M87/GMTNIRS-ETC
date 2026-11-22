"""Plotly figure builders for the ETC dashboard (Signal / Noise / SNR)."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go


def build_etc_figure(wl_grid_um,
                     values,
                     magnitude_array,
                     mags_to_plot,
                     band_info_dict,
                     ylabel,
                     title,
                     mag_label="mag",
                     log_y=False):
    """Build a notebook-style plotly figure of an ETC quantity vs wavelength."""
    etc_fig = go.Figure()
    for mag in mags_to_plot:
        i = int(np.argmin(np.abs(magnitude_array - mag)))
        etc_fig.add_trace(
            go.Scatter(
                x=wl_grid_um,
                y=values[i],
                mode="lines",
                name=f"{mag_label} = {magnitude_array[i]:.1f}",
                hovertemplate="λ = %{x:.4f} μm<br>" + ylabel + " = %{y:.4g}<extra></extra>",
            )
        )

    # Shade each band's wavelength range and label it.
    for bnd, info in band_info_dict.items():
        lo, hi = info["wl_range_um"]
        etc_fig.add_vrect(
            x0=lo, x1=hi,
            fillcolor=info["color"], opacity=0.12, line_width=0,
            annotation_text=bnd, annotation_position="top",
            annotation=dict(font=dict(color=info["color"], size=14)),
        )

    etc_fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis=dict(title="Wavelength (μm)", showgrid=True, gridcolor="#2e2e2e"),
        yaxis=dict(title=ylabel, type="log" if log_y else "linear", showgrid=True, gridcolor="#2e2e2e"),
        template="plotly_dark",
        hovermode="x unified",
        height=560,
        legend=dict(orientation="h", y=-0.18),
    )
    return etc_fig

def build_noise_components_figure(wl_grid_um,
                                  total_noise,
                                  components,
                                  band_info_dict,
                                  title,
                                  log_y=False):
    """Plot total noise and each individual noise component vs wavelength (one magnitude)."""
    noise_fig = go.Figure()
    noise_fig.add_trace(
        go.Scatter(
            x=wl_grid_um,
            y=total_noise,
            mode="lines",
            name="Total",
            line=dict(color="#ffffff", width=2.5),
            hovertemplate="λ = %{x:.4f} μm<br>Total = %{y:.4g} e⁻<extra></extra>",
        )
    )

    component_colors = {
        "Shot": "#f94144",
        "Background": "#f9c74f",
        "Read": "#90be6d",
        "Dark current": "#577590",
    }
    for name, values in components.items():
        noise_fig.add_trace(
            go.Scatter(
                x=wl_grid_um,
                y=values,
                mode="lines",
                name=name,
                line=dict(color=component_colors.get(name), width=1.5),
                hovertemplate="λ = %{x:.4f} μm<br>" + name + " = %{y:.4g} e⁻<extra></extra>",
            )
        )

    # Shade each band's wavelength range and label it.
    for bnd, info in band_info_dict.items():
        lo, hi = info["wl_range_um"]
        noise_fig.add_vrect(
            x0=lo, x1=hi,
            fillcolor=info["color"], opacity=0.12, line_width=0,
            annotation_text=bnd, annotation_position="top",
            annotation=dict(font=dict(color=info["color"], size=14)),
        )

    noise_fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis=dict(title="Wavelength (μm)", showgrid=True, gridcolor="#2e2e2e"),
        yaxis=dict(title="Noise (e⁻)", type="log" if log_y else "linear", showgrid=True, gridcolor="#2e2e2e"),
        template="plotly_dark",
        hovermode="x unified",
        height=560,
        legend=dict(orientation="h", y=-0.18),
    )
    return noise_fig

def build_slit_throughput_figure(wl_grid_um,
                                 slit_result,
                                 band_info_dict,
                                 title,
                                 log_y=False):
    """Plot the wavelength-dependent slit throughput and its components.

    ``slit_result`` is the dict returned by
    :func:`GMTNIRS_ETC.slit_throughput.calculate_slit_throughput`.
    """
    slit_fig = go.Figure()
    slit_fig.add_trace(
        go.Scatter(
            x=wl_grid_um,
            y=slit_result["throughput"],
            mode="lines",
            name="Total slit throughput",
            line=dict(color="#ffffff", width=2.5),
            hovertemplate="λ = %{x:.4f} μm<br>Throughput = %{y:.4f}<extra></extra>",
        )
    )
    slit_fig.add_trace(
        go.Scatter(
            x=wl_grid_um,
            y=slit_result["slit_transmission"],
            mode="lines",
            name="Slit transmission",
            line=dict(color="#f9c74f", width=1.5, dash="dash"),
            hovertemplate="λ = %{x:.4f} μm<br>Transmission = %{y:.4f}<extra></extra>",
        )
    )
    if slit_result.get("strehl") is not None:
        slit_fig.add_trace(
            go.Scatter(
                x=wl_grid_um,
                y=slit_result["strehl"],
                mode="lines",
                name="Strehl ratio",
                line=dict(color="#90be6d", width=1.5, dash="dash"),
                hovertemplate="λ = %{x:.4f} μm<br>Strehl = %{y:.4f}<extra></extra>",
            )
        )
    if slit_result.get("theta_seeing_arcsec") is not None:
        slit_fig.add_trace(
            go.Scatter(
                x=wl_grid_um,
                y=slit_result["theta_seeing_arcsec"],
                mode="lines",
                name="Seeing FWHM (arcsec)",
                line=dict(color="#f94144", width=1.5, dash="dot"),
                yaxis="y2",
                hovertemplate="λ = %{x:.4f} μm<br>Seeing = %{y:.4f}\"<extra></extra>",
            )
        )
    slit_fig.add_trace(
        go.Scatter(
            x=wl_grid_um,
            y=slit_result["theta_diff_arcsec"],
            mode="lines",
            name="Diffraction limit (arcsec)",
            line=dict(color="#577590", width=1.5, dash="dot"),
            yaxis="y2",
            hovertemplate="λ = %{x:.4f} μm<br>Diffraction = %{y:.4f}\"<extra></extra>",
        )
    )

    # Shade each band's wavelength range and label it.
    for bnd, info in band_info_dict.items():
        lo, hi = info["wl_range_um"]
        slit_fig.add_vrect(
            x0=lo, x1=hi,
            fillcolor=info["color"], opacity=0.12, line_width=0,
            annotation_text=bnd, annotation_position="top",
            annotation=dict(font=dict(color=info["color"], size=14)),
        )

    slit_fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis=dict(title="Wavelength (μm)", showgrid=True, gridcolor="#2e2e2e"),
        yaxis=dict(
            title="Throughput fraction",
            type="log" if log_y else "linear",
            range=None if log_y else [0, 1.05],
            showgrid=True,
            gridcolor="#2e2e2e",
        ),
        yaxis2=dict(title="Angular size (arcsec)", overlaying="y", side="right", showgrid=False),
        template="plotly_dark",
        hovermode="x unified",
        height=560,
        legend=dict(orientation="h", y=-0.18),
    )
    return slit_fig

def build_snr_vs_mag_figure(magnitude_array,
                            snr_per_band,
                            band_info_dict,
                            title,
                            mag_label="mag",
                            log_y=True):
    """Plot SNR as a function of magnitude, one curve per band (mirrors testfour.ipynb)."""
    snr_mag_fig = go.Figure()
    for bnd, info in band_info_dict.items():
        if bnd not in snr_per_band:
            continue
        snr_mag_fig.add_trace(
            go.Scatter(
                x=magnitude_array,
                y=snr_per_band[bnd],
                mode="lines+markers",
                name=bnd,
                line=dict(color=info["color"], width=2),
                marker=dict(size=5),
                hovertemplate=mag_label + " = %{x:.2f}<br>SNR = %{y:.4g}<extra>" + bnd + "</extra>",
            )
        )

    snr_mag_fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis=dict(title=mag_label, showgrid=True, gridcolor="#2e2e2e"),
        yaxis=dict(title="SNR", type="log" if log_y else "linear", showgrid=True, gridcolor="#2e2e2e"),
        template="plotly_dark",
        hovermode="x unified",
        height=560,
        legend=dict(orientation="h", y=-0.18),
    )
    return snr_mag_fig

def _break_line_at_gaps(wave, values, gap_factor=20.0):
    """Insert NaNs where the wavelength sampling jumps, so Plotly breaks the line.
    """
    wave = np.asarray(wave, dtype=float)
    values = np.asarray(values, dtype=float)
    if wave.size < 3:
        return wave, values
    frac_step = np.diff(wave) / wave[:-1]
    gaps = np.flatnonzero(frac_step > gap_factor * np.median(frac_step))
    if gaps.size == 0:
        return wave, values
    mid = 0.5 * (wave[gaps] + wave[gaps + 1])
    return np.insert(wave, gaps + 1, mid), np.insert(values, gaps + 1, np.nan)

def build_telluric_figure(wave_um,
                          transmittance,
                          band_info_dict,
                          title,
                          log_y=False):
    """Plot the PSG telluric transmittance model vs wavelength.

    ``wave_um`` and ``transmittance`` are 1-D arrays of the stitched telluric
    model (wavelength in microns and total transmittance on a 0-1 scale). Each
    band's wavelength range from ``band_info_dict`` is shaded and labelled.
    Gaps in coverage (the regions between bands when they are not queried) are
    broken with NaNs so no straight line is drawn across them.
    """
    wave_um, transmittance = _break_line_at_gaps(wave_um, transmittance)
    telluric_fig = go.Figure()
    telluric_fig.add_trace(
        go.Scatter(
            x=wave_um,
            y=transmittance,
            mode="lines",
            name="Total transmittance",
            line=dict(color="#4cc9f0", width=1.5),
            hovertemplate="λ = %{x:.4f} μm<br>Transmittance = %{y:.4f}<extra></extra>",
        )
    )

    # Shade each band's wavelength range and label it.
    for bnd, info in band_info_dict.items():
        lo, hi = info["wl_range_um"]
        telluric_fig.add_vrect(
            x0=lo, x1=hi,
            fillcolor=info["color"], opacity=0.12, line_width=0,
            annotation_text=bnd, annotation_position="top",
            annotation=dict(font=dict(color=info["color"], size=14)),
        )

    telluric_fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        xaxis=dict(title="Wavelength (μm)", showgrid=True, gridcolor="#2e2e2e"),
        yaxis=dict(
            title="Transmittance",
            type="log" if log_y else "linear",
            showgrid=True,
            gridcolor="#2e2e2e",
            range=None if log_y else [0, 1.05],
        ),
        template="plotly_dark",
        hovermode="x unified",
        height=560,
        legend=dict(orientation="h", y=-0.18),
    )
    return telluric_fig