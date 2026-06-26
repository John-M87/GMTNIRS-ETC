from pathlib import Path
import json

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