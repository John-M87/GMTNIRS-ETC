import io
import json
from pathlib import Path

import astropy.units as u
import numpy as np
import pandas as pd
from gollum.precomputed_spectrum import PrecomputedSpectrum

# Wavelength units accepted for custom model CSV uploads, mapped to the factor
# that converts them to Angstrom.
CUSTOM_CSV_WAVELENGTH_UNITS = {
    "Angstrom": 1.0,
    "micron": 1e4,
    "nm": 10.0,
}


def parse_custom_model_csv(csv_bytes, wavelength_unit="Angstrom"):
    """Parse an uploaded custom model CSV into a :class:`PrecomputedSpectrum`.

    The first two numeric columns are interpreted as wavelength and flux
    (f_lambda in erg/s/cm^2/Angstrom). Lines starting with ``#`` are ignored and
    a header row is optional. The wavelength column is converted to Angstrom
    according to ``wavelength_unit`` (one of ``CUSTOM_CSV_WAVELENGTH_UNITS``).

    Returns a gollum ``PrecomputedSpectrum`` so the custom model supports the
    same post-processing (rotational broadening, RV shift) as the grid models.
    """
    if wavelength_unit not in CUSTOM_CSV_WAVELENGTH_UNITS:
        raise ValueError(f"Unsupported wavelength unit '{wavelength_unit}'. Must be one of {list(CUSTOM_CSV_WAVELENGTH_UNITS)}.")
    try:
        df = pd.read_csv(io.BytesIO(csv_bytes), comment="#")
    except Exception as exc:
        raise ValueError(f"Could not read the CSV file: {exc}") from exc

    # Headerless files get their first row consumed as the header; recover it by
    # re-reading without a header if the column names themselves look numeric.
    if all(_is_number(col) for col in df.columns[:2]):
        df = pd.read_csv(io.BytesIO(csv_bytes), comment="#", header=None)

    numeric = df.apply(pd.to_numeric, errors="coerce")
    numeric_cols = [col for col in numeric.columns if numeric[col].notna().any()]
    if len(numeric_cols) < 2:
        raise ValueError("The CSV must contain at least two numeric columns (wavelength and flux).")

    wavelength = numeric[numeric_cols[0]].to_numpy(dtype=float)
    flux = numeric[numeric_cols[1]].to_numpy(dtype=float)
    valid = np.isfinite(wavelength) & np.isfinite(flux)
    wavelength, flux = wavelength[valid], flux[valid]
    if wavelength.size < 2:
        raise ValueError("The CSV has fewer than two valid (wavelength, flux) rows.")

    order = np.argsort(wavelength)
    wavelength, flux = wavelength[order], flux[order]
    # Drop duplicate wavelength samples (keep the first) so resampling stays valid.
    unique = np.concatenate(([True], np.diff(wavelength) > 0))
    wavelength, flux = wavelength[unique], flux[unique]

    wavelength_angstrom = wavelength * CUSTOM_CSV_WAVELENGTH_UNITS[wavelength_unit]
    return PrecomputedSpectrum(
        spectral_axis=wavelength_angstrom * u.angstrom,
        flux=flux * (u.erg / u.s / u.cm**2 / u.angstrom),
    )


def _is_number(value):
    """True if ``value`` (e.g. a CSV column label) parses as a float."""
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


# ---------------------------------------------------------------------------
# ETC (Signal / Noise / SNR) instrument configuration
# ---------------------------------------------------------------------------
# The list of instruments and their per-band / telescope parameters are read from
# the instrumental-config registry and the per-instrument JSON files under
# data/instrumental_configs/.
REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
THROUGHPUT_DIR = DATA_DIR / "throughput_sheets"
INSTRUMENT_CONFIG_DIR = DATA_DIR / "instrumental_configs"
INSTRUMENT_REGISTRY_PATH = INSTRUMENT_CONFIG_DIR / "registry.json"


def load_instrument_registry():
    """Return the list of instrument names declared in the registry file."""
    with open(INSTRUMENT_REGISTRY_PATH) as fh:
        registry = json.load(fh)
    return list(registry.get("instruments", []))


def load_instrument_config(instrument_name):
    """Load and return the JSON parameter file for ``instrument_name``."""
    cfg_path = INSTRUMENT_CONFIG_DIR / instrument_name / f"{instrument_name}.json"
    with open(cfg_path) as fh:
        return json.load(fh)


def get_throughput_csv_path(instrument_config):
    """Return the throughput CSV path declared in ``instrument_config``.

    The ``throughput`` field of an instrument configuration holds the location of
    the throughput sheet relative to the repository root (e.g.
    ``data/throughput_sheets/GMTNIRS/GMTNIRS_Throughput.csv``). The returned path
    is resolved against the repository root.
    """
    throughput_field = instrument_config["throughput"]
    return REPO_ROOT / throughput_field


def get_psg_template_path(instrument_config):
    """
    Return the PSG telluric template for the instrument's observatory.

    Parameters
    ----------
    instrument_config : dict
        Instrument configuration whose ``observatory_info.psg_template`` field,
        if present, is a path relative to the repository root.

    Returns
    -------
    pathlib.Path or None
        Absolute template path, or None if the instrument defines none.
    """
    template_field = (instrument_config.get("observatory_info") or {}).get("psg_template")
    return REPO_ROOT / template_field if template_field else None
