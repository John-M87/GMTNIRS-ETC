"""Plotly figure builders for the ETC dashboard (Model, Signal / Noise / SNR, Telluric, Slit).

Every figure shares one dark style (see :func:`_base_layout`) and shades the
instrument bands the same way (see :func:`_shade_bands`). The styling values are
module constants so notebooks can reuse them.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

# Shared styling.
TEMPLATE = "plotly_dark"
GRID_COLOR = "#2e2e2e"
TITLE_FONT_SIZE = 16
FIGURE_HEIGHT = 560
LEGEND_Y = -0.18
BAND_OPACITY = 0.12
BAND_LABEL_FONT_SIZE = 14
# The Model-tab spectrum figure is slightly shorter, with its legend closer to the plot.
SPECTRUM_FIGURE_HEIGHT = 520
SPECTRUM_LEGEND_Y = -0.15
SPECTRUM_COLOR = "#f77f00"

# Axis labels and hover prefixes (lambda, micron and Angstrom as unicode escapes).
WAVELENGTH_UM_LABEL = "Wavelength (\u03bcm)"
WAVELENGTH_ANGSTROM_LABEL = "Wavelength (\u00c5)"
_HOVER_UM = "\u03bb = %{x:.4f} \u03bcm<br>"
_HOVER_ANGSTROM = "\u03bb = %{x:.4f} \u00c5<br>"
_ELECTRONS = "e\u207b"


def _shade_band(fig, label, x0, x1, color):
    """Shade one band's wavelength range and label it at the top."""
    fig.add_vrect(
        x0=x0,
        x1=x1,
        fillcolor=color,
        opacity=BAND_OPACITY,
        line_width=0,
        annotation_text=label,
        annotation_position="top",
        annotation=dict(font=dict(color=color, size=BAND_LABEL_FONT_SIZE)),
    )


def _shade_bands(fig, band_info_dict):
    """Shade every band of an ETC ``band_info_dict`` (ranges in microns)."""
    for bnd, info in band_info_dict.items():
        lo, hi = info["wl_range_um"]
        _shade_band(fig, bnd, lo, hi, info["color"])


def _base_layout(fig, title, xlabel, ylabel, log_y, y_range=None, height=FIGURE_HEIGHT, legend_y=LEGEND_Y, yaxis2=None):
    """Apply the shared dark layout and return ``fig``.

    ``y_range`` sets the y-axis range and ``yaxis2`` adds a second y-axis
    (a Plotly axis dict), each only when not None.
    """
    yaxis = dict(title=ylabel, type="log" if log_y else "linear", showgrid=True, gridcolor=GRID_COLOR)
    if y_range is not None:
        yaxis["range"] = y_range
    fig.update_layout(
        title=dict(text=title, font=dict(size=TITLE_FONT_SIZE)),
        xaxis=dict(title=xlabel, showgrid=True, gridcolor=GRID_COLOR),
        yaxis=yaxis,
        **({"yaxis2": yaxis2} if yaxis2 is not None else {}),
        template=TEMPLATE,
        hovermode="x unified",
        height=height,
        legend=dict(orientation="h", y=legend_y),
    )
    return fig


def build_spectrum_figure(
    wavelength_angstrom,
    flux,
    band_ranges,
    *,
    trace_name,
    title,
    flux_label,
    log_y=False,
    show_between_bands=True,
    components=(),
):
    """Model-tab figure: the (processed or composite) spectrum vs wavelength in Angstrom.

    ``band_ranges`` maps a band name to ``(lo_um, hi_um, color)``. Bands that
    overlap the spectrum are shaded, clipped to its wavelength range. When
    ``show_between_bands`` is False (and there are bands), the flux outside
    every band is hidden. ``components`` is a sequence of ``(label, wavelength,
    flux)`` overlays drawn after the main trace.
    """
    plotted_flux = flux
    if not show_between_bands and band_ranges:
        in_band = np.zeros_like(wavelength_angstrom, dtype=bool)
        for lo_um, hi_um, _color in band_ranges.values():
            in_band |= (wavelength_angstrom >= lo_um * 1e4) & (wavelength_angstrom <= hi_um * 1e4)
        plotted_flux = np.where(in_band, flux, np.nan)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=wavelength_angstrom,
            y=plotted_flux,
            mode="lines",
            name=trace_name,
            line=dict(color=SPECTRUM_COLOR, width=1.5),
            hovertemplate=_HOVER_ANGSTROM + "Flux = %{y:.4g}<extra></extra>",
        )
    )

    # Highlight the bands that overlap the spectrum range.
    wl_min, wl_max = float(np.nanmin(wavelength_angstrom)), float(np.nanmax(wavelength_angstrom))
    for bnd, (lo_um, hi_um, color) in band_ranges.items():
        lo_a, hi_a = lo_um * 1e4, hi_um * 1e4
        if hi_a < wl_min or lo_a > wl_max:
            continue
        _shade_band(fig, bnd, max(lo_a, wl_min), min(hi_a, wl_max), color)

    for label, comp_wavelength, comp_flux in components:
        fig.add_trace(
            go.Scatter(
                x=comp_wavelength,
                y=comp_flux,
                mode="lines",
                name=label,
                line=dict(width=1),
                opacity=0.65,
                hovertemplate=_HOVER_ANGSTROM + "Flux = %{y:.4g}<extra>" + label + "</extra>",
            )
        )

    return _base_layout(
        fig,
        title,
        WAVELENGTH_ANGSTROM_LABEL,
        flux_label,
        log_y,
        height=SPECTRUM_FIGURE_HEIGHT,
        legend_y=SPECTRUM_LEGEND_Y,
    )


def build_etc_figure(wl_grid_um, values, magnitude_array, mags_to_plot, band_info_dict, ylabel, title, mag_label="mag", log_y=False):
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
                hovertemplate=_HOVER_UM + ylabel + " = %{y:.4g}<extra></extra>",
            )
        )
    _shade_bands(etc_fig, band_info_dict)
    return _base_layout(etc_fig, title, WAVELENGTH_UM_LABEL, ylabel, log_y)


def build_noise_components_figure(wl_grid_um, total_noise, components, band_info_dict, title, log_y=False):
    """Plot total noise and each individual noise component vs wavelength (one magnitude)."""
    noise_fig = go.Figure()
    noise_fig.add_trace(
        go.Scatter(
            x=wl_grid_um,
            y=total_noise,
            mode="lines",
            name="Total",
            line=dict(color="#ffffff", width=2.5),
            hovertemplate=_HOVER_UM + "Total = %{y:.4g} " + _ELECTRONS + "<extra></extra>",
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
                hovertemplate=_HOVER_UM + name + " = %{y:.4g} " + _ELECTRONS + "<extra></extra>",
            )
        )
    _shade_bands(noise_fig, band_info_dict)
    return _base_layout(noise_fig, title, WAVELENGTH_UM_LABEL, f"Noise ({_ELECTRONS})", log_y)


def build_slit_throughput_figure(wl_grid_um, slit_result, band_info_dict, title, log_y=False):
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
            hovertemplate=_HOVER_UM + "Throughput = %{y:.4f}<extra></extra>",
        )
    )
    slit_fig.add_trace(
        go.Scatter(
            x=wl_grid_um,
            y=slit_result["slit_transmission"],
            mode="lines",
            name="Slit transmission",
            line=dict(color="#f9c74f", width=1.5, dash="dash"),
            hovertemplate=_HOVER_UM + "Transmission = %{y:.4f}<extra></extra>",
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
                hovertemplate=_HOVER_UM + "Strehl = %{y:.4f}<extra></extra>",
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
                hovertemplate=_HOVER_UM + 'Seeing = %{y:.4f}"<extra></extra>',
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
            hovertemplate=_HOVER_UM + 'Diffraction = %{y:.4f}"<extra></extra>',
        )
    )
    _shade_bands(slit_fig, band_info_dict)
    return _base_layout(
        slit_fig,
        title,
        WAVELENGTH_UM_LABEL,
        "Throughput fraction",
        log_y,
        y_range=None if log_y else [0, 1.05],
        yaxis2=dict(title="Angular size (arcsec)", overlaying="y", side="right", showgrid=False),
    )


def build_snr_vs_mag_figure(magnitude_array, snr_per_band, band_info_dict, title, mag_label="mag", log_y=True):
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
    return _base_layout(snr_mag_fig, title, mag_label, "SNR", log_y)


def _break_line_at_gaps(wave, values, gap_factor=20.0):
    """Insert NaNs where the wavelength sampling jumps, so Plotly breaks the line."""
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


def build_telluric_figure(wave_um, transmittance, band_info_dict, title, log_y=False):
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
            hovertemplate=_HOVER_UM + "Transmittance = %{y:.4f}<extra></extra>",
        )
    )
    _shade_bands(telluric_fig, band_info_dict)
    return _base_layout(telluric_fig, title, WAVELENGTH_UM_LABEL, "Transmittance", log_y, y_range=None if log_y else [0, 1.05])
