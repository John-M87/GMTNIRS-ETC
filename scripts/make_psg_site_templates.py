"""Generate a PSG Earth telluric template for each observatory site.

For each registered instrument whose ``observatory_info`` defines a
``psg_template``, the NASA/MERRA-2 profile at the site's coordinates on
``DATE`` is fetched from PSG, cut at the site altitude, and written to that
path. The cut is needed because the MERRA-2 surface lies below the summit.

Requires the online PSG server. Run from the repository root::

    python scripts/make_psg_site_templates.py
"""

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "data" / "instrumental_configs"
BASE_TEMPLATE = REPO_ROOT / "data" / "psg_templates" / "psg_cfg_earth_tell_generic.txt"
PSG_URL = "https://psg.gsfc.nasa.gov/api.php"

DATE = "2017/09/14"  # matches the bundled Maunakea template
LOCAL_HOUR = 2.0  # local solar time of the profile

R_DRY = 287.05  # J/kg/K
G0 = 9.79  # m/s^2


def read_cfg(text):
    """Parse PSG configuration text into an ordered ``{keyword: value}`` dict."""
    return dict(re.findall(r"^<([^>]+)>(.*)$", text, re.M))


def write_cfg(cfg):
    """Serialize a ``{keyword: value}`` dict as PSG configuration text."""
    return "".join(f"<{k}>{v}\n" for k, v in cfg.items())


def layer_keys(cfg):
    """Return the ``ATMOSPHERE-LAYER-n`` keywords of ``cfg`` in layer order."""
    keys = [k for k in cfg if re.fullmatch(r"ATMOSPHERE-LAYER-\d+", k)]
    return sorted(keys, key=lambda k: int(k.rsplit("-", 1)[1]))


def fetch_merra2(lat, lon, date_ut):
    """
    Fetch the MERRA-2 atmosphere at a site from PSG.

    Parameters
    ----------
    lat, lon : float
        Site latitude and longitude in degrees (longitude east-positive).
    date_ut : str
        Observation date, ``"yyyy/mm/dd hh:mm"`` (UT).

    Returns
    -------
    dict
        The configuration returned by PSG, including the layered profile.

    Raises
    ------
    RuntimeError
        If PSG returns no atmospheric profile.
    """
    cfg = read_cfg(BASE_TEMPLATE.read_text())
    for k in [*layer_keys(cfg), "ATMOSPHERE-LAYERS"]:
        cfg.pop(k, None)
    cfg.update({
        "OBJECT-DATE": date_ut,
        "OBJECT-OBS-LATITUDE": f"{lat:.4f}",
        "OBJECT-OBS-LONGITUDE": f"{lon % 360:.4f}",  # PSG expects 0-360 east
        "GEOMETRY-REF": "User",
        "GEOMETRY-OBS-ALTITUDE": "0.0",
    })
    response = requests.post(PSG_URL, data={"file": write_cfg(cfg), "type": "cfg", "watm": "y"}, timeout=300)
    response.raise_for_status()
    out = read_cfg(response.text)
    if not layer_keys(out):
        raise RuntimeError(f"PSG returned no atmospheric profile for ({lat}, {lon}):\n{response.text[:500]}")
    return out


def cut_at_altitude(cfg, site_alt_m):
    """
    Truncate the atmospheric profile at the site altitude, in place.

    Layer heights are derived hypsometrically from the profile's pressures and
    temperatures. A new bottom layer is interpolated at the site altitude, and
    ``ATMOSPHERE-PRESSURE`` and ``SURFACE-TEMPERATURE`` are updated to match.

    Parameters
    ----------
    cfg : dict
        PSG configuration from :func:`fetch_merra2`.
    site_alt_m : float
        Site altitude above sea level (m).

    Returns
    -------
    float
        Altitude of the MERRA-2 model surface (m).

    Raises
    ------
    RuntimeError
        If the model surface altitude cannot be read or lies above the site.
    """
    match = re.search(r"Earth at (-?\d+(?:\.\d+)?) m", cfg.get("ATMOSPHERE-DESCRIPTION", ""))
    if not match:
        raise RuntimeError(f"Cannot read the model surface altitude from {cfg.get('ATMOSPHERE-DESCRIPTION')!r}")
    surface_m = float(match.group(1))
    height = site_alt_m - surface_m
    if height < 0:
        raise RuntimeError(f"Site ({site_alt_m:.0f} m) is below the MERRA-2 surface ({surface_m:.0f} m); cannot cut.")

    keys = layer_keys(cfg)
    rows = np.array([[float(x) for x in cfg[k].split(",")] for k in keys])
    p, t = rows[:, 0], rows[:, 1]
    z = np.r_[0.0, np.cumsum(R_DRY * 0.5 * (t[1:] + t[:-1]) / G0 * np.log(p[:-1] / p[1:]))]

    above = z > height
    new_bottom = np.array([np.interp(height, z, rows[:, j]) for j in range(rows.shape[1])])
    new_bottom[0] = math.exp(np.interp(height, z, np.log(p)))  # pressure is interpolated in log space
    new_rows = np.vstack([new_bottom, rows[above]])

    for k in keys:
        del cfg[k]
    insert_after = "ATMOSPHERE-LAYERS"
    items = list(cfg.items())
    pos = [k for k, _ in items].index(insert_after) + 1
    layers = [(f"ATMOSPHERE-LAYER-{i}", ",".join(f"{v:.4e}" for v in row)) for i, row in enumerate(new_rows, 1)]
    cfg.clear()
    cfg.update(items[:pos] + layers + items[pos:])
    cfg["ATMOSPHERE-LAYERS"] = str(len(new_rows))
    cfg["ATMOSPHERE-PRESSURE"] = f"{new_rows[0, 0]:.4e}"
    cfg["SURFACE-TEMPERATURE"] = f"{new_rows[0, 1]:.2f}"
    return surface_m


def main():
    """Write one template per distinct ``psg_template`` path in the instrument configs."""
    registry = json.loads((CONFIG_DIR / "registry.json").read_text())["instruments"]
    sites = {}
    for name in registry:
        info = json.loads((CONFIG_DIR / name / f"{name}.json").read_text()).get("observatory_info") or {}
        if info.get("psg_template"):
            sites.setdefault(info["psg_template"], info)

    for rel_path, info in sites.items():
        lat, lon, alt_m = float(info["latitude_deg"]), float(info["longitude_deg"]), float(info["altitude_m"])
        hour = (LOCAL_HOUR - lon / 15.0) % 24.0
        date_ut = f"{DATE} {int(hour):02d}:{int(round(hour % 1 * 60)) % 60:02d}"
        print(f"{info['name']}: fetching MERRA-2 for {date_ut} UT ...", flush=True)
        cfg = fetch_merra2(lat, lon, date_ut)
        surface_m = cut_at_altitude(cfg, alt_m)
        cfg["ATMOSPHERE-DESCRIPTION"] = (
            f"Earth at {alt_m:.0f} m ({info['name']}), NASA/MERRA2 {DATE}, "
            f"profile cut from the model surface at {surface_m:.0f} m"
        )
        out = REPO_ROOT / rel_path
        out.write_text(write_cfg(cfg))
        print(f"  model surface {surface_m:.0f} m -> cut at {alt_m:.0f} m; surface pressure "
              f"{float(cfg['ATMOSPHERE-PRESSURE']):.4f} bar, {cfg['ATMOSPHERE-LAYERS']} layers -> {rel_path}")


if __name__ == "__main__":
    sys.exit(main())
