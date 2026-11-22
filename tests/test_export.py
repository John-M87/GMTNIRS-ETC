"""Unit tests for GMTNIRS_ETC.export (CSV tables, no Streamlit)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from GMTNIRS_ETC.export import (
    etc_quantity_dataframe,
    noise_dataframe,
    signal_flux_dataframe,
    slit_dataframe,
    snr_dataframe,
    snr_vs_mag_dataframe,
    spectrum_csv_filename,
    spectrum_dataframe,
    telluric_dataframe,
)
from GMTNIRS_ETC.models import CUSTOM_MODEL_CHOICE, ModelSpec

N_WL = 5
MAGS = np.array([12.0, 13.5])


def fake_result(**overrides):
    """Minimal stand-in for an EtcResult: two magnitudes, five wavelengths."""
    wl = np.linspace(1.0, 2.0, N_WL)
    grid = np.vstack([wl, 2 * wl])
    attrs = dict(
        anchor_band="K",
        wl_grid_um=wl,
        magnitude_array=MAGS,
        signal=grid,
        flux=grid * 1e-27,
        noise=grid / 10,
        noise_components={"Shot": grid / 20, "Dark current": grid / 30},
        snr=grid * 10,
        snr_per_band={"J": MAGS * 2, "K": MAGS * 3},
        telluric_wave_um=wl,
        telluric_trans=wl / 2,
        slit_result={
            "throughput": wl / 3,
            "slit_transmission": wl / 4,
            "theta_diff_arcsec": wl / 5,
            "theta_tot_arcsec": wl / 6,
            "strehl": None,
            "theta_seeing_arcsec": wl / 7,
        },
    )
    attrs.update(overrides)
    return SimpleNamespace(**attrs)


def test_etc_quantity_dataframe_columns_and_values():
    values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    df = etc_quantity_dataframe([1.0, 1.5, 2.0], values, [14.0, 14.25], "Kmag", "snr")
    assert list(df.columns) == ["wavelength_um", "snr[Kmag=14.00]", "snr[Kmag=14.25]"]
    np.testing.assert_array_equal(df["snr[Kmag=14.25]"], [4.0, 5.0, 6.0])


def test_etc_quantity_dataframe_accepts_1d_values():
    df = etc_quantity_dataframe([1.0, 2.0], [7.0, 8.0], [10.0], "Hmag", "signal_e-")
    assert list(df.columns) == ["wavelength_um", "signal_e-[Hmag=10.00]"]


def test_signal_flux_dataframe_columns():
    df = signal_flux_dataframe(fake_result())
    assert list(df.columns) == [
        "wavelength_um",
        "signal_e-[Kmag=12.00]",
        "signal_e-[Kmag=13.50]",
        "flux_erg_s_cm2_Hz[Kmag=12.00]",
        "flux_erg_s_cm2_Hz[Kmag=13.50]",
    ]
    assert len(df) == N_WL


def test_noise_dataframe_includes_every_component():
    df = noise_dataframe(fake_result())
    assert list(df.columns) == [
        "wavelength_um",
        "total_noise_e-[Kmag=12.00]",
        "total_noise_e-[Kmag=13.50]",
        "shot_noise_e-[Kmag=12.00]",
        "shot_noise_e-[Kmag=13.50]",
        "dark_current_noise_e-[Kmag=12.00]",
        "dark_current_noise_e-[Kmag=13.50]",
    ]


def test_snr_dataframe_columns():
    df = snr_dataframe(fake_result(anchor_band="H"))
    assert list(df.columns) == ["wavelength_um", "snr[Hmag=12.00]", "snr[Hmag=13.50]"]


def test_snr_vs_mag_dataframe_columns():
    df = snr_vs_mag_dataframe(fake_result())
    assert list(df.columns) == ["Kmag", "snr_J", "snr_K"]
    np.testing.assert_array_equal(df["Kmag"], MAGS)


def test_telluric_dataframe_columns():
    df = telluric_dataframe(fake_result())
    assert list(df.columns) == ["wavelength_um", "transmittance"]


@pytest.mark.parametrize(
    ("strehl", "seeing", "extra"),
    [
        (None, "yes", ["theta_seeing_arcsec"]),
        ("yes", None, ["strehl"]),
        (None, None, []),
    ],
)
def test_slit_dataframe_optional_columns(strehl, seeing, extra):
    result = fake_result()
    wl = result.wl_grid_um
    result.slit_result["strehl"] = wl if strehl else None
    result.slit_result["theta_seeing_arcsec"] = wl if seeing else None
    df = slit_dataframe(result)
    base = ["wavelength_um", "slit_throughput", "slit_transmission", "theta_diff_arcsec", "theta_tot_arcsec"]
    assert list(df.columns) == base + extra


def test_spectrum_dataframe_and_csv_round_trip():
    df = spectrum_dataframe(np.array([10000.0, 10001.0]), np.array([1.5, 2.5]))
    assert list(df.columns) == ["wavelength_angstrom", "flux"]
    assert df.to_csv(index=False) == "wavelength_angstrom,flux\n10000.0,1.5\n10001.0,2.5\n"
    assert isinstance(df, pd.DataFrame)


def test_spectrum_csv_filename_grid_model():
    spec = ModelSpec(model="Sonora-Bobcat 2021", teff=1200, logg=5.0, metallicity=0.0)
    assert spectrum_csv_filename(spec) == "Sonora-Bobcat_2021_Teff1200_logg5.0_Z0.0_spectrum.csv"


def test_spectrum_csv_filename_custom_model():
    assert spectrum_csv_filename(ModelSpec(model=CUSTOM_MODEL_CHOICE, csv_name="my.star.csv")) == "Custom_my.star_spectrum.csv"
    assert spectrum_csv_filename(ModelSpec(model=CUSTOM_MODEL_CHOICE)) == "Custom_model_spectrum.csv"
