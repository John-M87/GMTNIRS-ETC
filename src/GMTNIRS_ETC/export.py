"""CSV tables exported by the dashboard, one function per table.

Each function returns a pandas DataFrame; the dashboard turns it into CSV bytes
only when a download button is clicked. ETC tables take an
:class:`GMTNIRS_ETC.etc_pipeline.EtcResult`. This module does not import
Streamlit.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def etc_quantity_dataframe(wl_grid_um, values, magnitude_array, mag_label, value_label):
    """DataFrame with a wavelength column and one column per magnitude.

    ``values`` has shape (n_mags, n_wl) (or (n_wl,), treated as one magnitude).
    Columns are ``wavelength_um`` and ``<value_label>[<mag_label>=<mag>]``.
    """
    values = np.atleast_2d(np.asarray(values, dtype=float))
    data = {"wavelength_um": np.asarray(wl_grid_um, dtype=float)}
    for i, mag in enumerate(magnitude_array):
        data[f"{value_label}[{mag_label}={mag:.2f}]"] = values[i]
    return pd.DataFrame(data)


def _mag_column(result):
    """Magnitude label used in ETC column names, e.g. ``Kmag``."""
    return f"{result.anchor_band}mag"


def _quantity_dataframe(result, values, value_label):
    """Table of an ``(n_mags, n_wl)`` ETC quantity: wavelength + one column per magnitude."""
    return etc_quantity_dataframe(result.wl_grid_um, values, result.magnitude_array, _mag_column(result), value_label)


def signal_flux_dataframe(result):
    """Signal (e-) and flux (erg/s/cm^2/Hz) per magnitude vs wavelength."""
    signal_df = _quantity_dataframe(result, result.signal, "signal_e-")
    flux_df = _quantity_dataframe(result, result.flux, "flux_erg_s_cm2_Hz")
    return pd.concat([signal_df, flux_df.drop(columns="wavelength_um")], axis=1)


def noise_dataframe(result):
    """Total noise and every noise component per magnitude vs wavelength."""
    df = _quantity_dataframe(result, result.noise, "total_noise_e-")
    for name, arr in result.noise_components.items():
        comp_df = _quantity_dataframe(result, arr, f"{name.lower().replace(' ', '_')}_noise_e-")
        df = pd.concat([df, comp_df.drop(columns="wavelength_um")], axis=1)
    return df


def snr_dataframe(result):
    """SNR per magnitude vs wavelength."""
    return _quantity_dataframe(result, result.snr, "snr")


def snr_vs_mag_dataframe(result):
    """Per-band SNR vs magnitude: one magnitude column and one ``snr_<band>`` column per band."""
    return pd.DataFrame(
        {
            _mag_column(result): result.magnitude_array,
            **{f"snr_{bnd}": vals for bnd, vals in result.snr_per_band.items()},
        }
    )


def telluric_dataframe(result):
    """PSG telluric transmittance vs wavelength."""
    return pd.DataFrame({"wavelength_um": result.telluric_wave_um, "transmittance": result.telluric_trans})


def slit_dataframe(result):
    """Slit throughput model vs wavelength; the Strehl and seeing columns appear only when present."""
    slit = result.slit_result
    data = {
        "wavelength_um": result.wl_grid_um,
        "slit_throughput": slit["throughput"],
        "slit_transmission": slit["slit_transmission"],
        "theta_diff_arcsec": slit["theta_diff_arcsec"],
        "theta_tot_arcsec": slit["theta_tot_arcsec"],
    }
    if slit.get("strehl") is not None:
        data["strehl"] = slit["strehl"]
    if slit.get("theta_seeing_arcsec") is not None:
        data["theta_seeing_arcsec"] = slit["theta_seeing_arcsec"]
    return pd.DataFrame(data)


def spectrum_dataframe(wavelength_angstrom, flux):
    """The displayed model spectrum (the format a custom-model CSV upload accepts)."""
    return pd.DataFrame({"wavelength_angstrom": wavelength_angstrom, "flux": flux})


def spectrum_csv_filename(spec):
    """File name of the spectrum CSV for a :class:`GMTNIRS_ETC.models.ModelSpec`.

    For example ``PHOENIX_Teff10000_logg4.5_Z-0.5_spectrum.csv`` or
    ``Custom_star_spectrum.csv``.
    """
    if spec.is_custom:
        stem = spec.csv_name.rsplit(".", 1)[0] if spec.csv_name else "model"
        return f"Custom_{stem}_spectrum.csv"
    return f"{spec.model.replace(' ', '_')}_Teff{spec.teff}_logg{spec.logg}_Z{spec.metallicity}_spectrum.csv"
