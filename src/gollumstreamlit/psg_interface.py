import io
import os
from collections import OrderedDict
from typing import Optional, Union

import numpy as np
import pandas as pd
import requests

#####################################################################
## PSG (Planetary Spectrum Generator) interface
##
## These helpers query a locally running PSG Docker container
## (https://psg.gsfc.nasa.gov) and make it easy to generate and
## edit Earth telluric transmittance models.
##
## Start the container (once Docker is installed) with, e.g.:
##     docker run -d --name psg -p 3000:80 nasapsg/psg
## then install the desired data packages through the operations
## interface. The API is then reachable at:
##     http://localhost:3000/api.php
#####################################################################

# Default endpoint for a local PSG Docker container.
DEFAULT_PSG_URL = "http://localhost:3000/api.php"

# Path to the bundled Earth telluric configuration template.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TELLURIC_TEMPLATE = os.path.normpath(
    os.path.join(
        _THIS_DIR,
        "..",
        "..",
        "data",
        "psg_templates",
        "psg_cfg_earth_tell_generic.txt",
    )
)

#####################################################################
## Config parsing / serialisation
#####################################################################
def parse_psg_config(config: str) -> "OrderedDict[str, str]":
    """
    Parse a PSG configuration string into an ordered dictionary.

    PSG configuration files are made up of ``<KEYWORD>value`` lines.
    Lines that do not start with ``<`` (e.g. comments) are ignored.

    Parameters
    ----------
    config : str
        The raw PSG configuration text.

    Returns
    -------
    OrderedDict[str, str]
        Mapping of keyword (without the angle brackets) to its value,
        preserving the original ordering of the file.
    """
    parsed: "OrderedDict[str, str]" = OrderedDict()
    for line in config.splitlines():
        line = line.rstrip("\n")
        if not line.startswith("<"):
            continue
        closing = line.find(">")
        if closing == -1:
            continue
        key = line[1:closing]
        value = line[closing + 1:]
        parsed[key] = value
    return parsed

def load_psg_config(file_path: str = DEFAULT_TELLURIC_TEMPLATE) -> "OrderedDict[str, str]":
    """
    Load a PSG configuration file from disk into an ordered dictionary.

    Parameters
    ----------
    file_path : str, optional
        Path to the PSG ``.txt`` configuration file. Defaults to the
        bundled Earth telluric template.

    Returns
    -------
    OrderedDict[str, str]
        Parsed configuration keyword/value pairs.
    """
    with open(file_path, "r") as f:
        return parse_psg_config(f.read())

def format_psg_config(config: Union[str, "OrderedDict[str, str]", dict]) -> str:
    """
    Serialise a PSG configuration mapping back into PSG ``<KEY>value`` text.

    Parameters
    ----------
    config : str or dict
        Either an already-formatted configuration string (returned as-is)
        or a mapping of keyword to value.

    Returns
    -------
    str
        The PSG configuration text, terminated by a trailing newline.
    """
    if isinstance(config, str):
        return config if config.endswith("\n") else config + "\n"
    lines = [f"<{key}>{value}" for key, value in config.items()]
    return "\n".join(lines) + "\n"

#####################################################################
## Editing telluric model parameters
#####################################################################
def set_config_value(
    config: Union["OrderedDict[str, str]", dict],
    key: str,
    value: Union[str, float, int],
) -> "OrderedDict[str, str]":
    """
    Set (or add) a single PSG keyword in a configuration mapping.

    Parameters
    ----------
    config : dict
        Parsed PSG configuration mapping to modify in place.
    key : str
        PSG keyword without angle brackets, e.g. ``"GENERATOR-RANGE1"``.
    value : str, float or int
        Value to assign to the keyword.

    Returns
    -------
    OrderedDict[str, str]
        The same configuration mapping, modified in place.
    """
    config[key] = str(value)
    return config

def set_telluric_parameters(
    config: Union[str, "OrderedDict[str, str]", dict],
    *,
    range_start: Optional[float] = None,
    range_end: Optional[float] = None,
    range_unit: Optional[str] = None,
    resolution: Optional[float] = None,
    resolution_unit: Optional[str] = None,
    observatory_altitude: Optional[float] = None,
    altitude_unit: Optional[str] = None,
    zenith_angle: Optional[float] = None,
    water_scale: Optional[float] = None,
    surface_temperature: Optional[float] = None,
    surface_pressure: Optional[float] = None,
    extra: Optional[dict] = None,
) -> "OrderedDict[str, str]":
    """
    Edit the parameters that control a PSG Earth telluric model.

    Any argument left as ``None`` keeps the value already present in the configuration.
    This is a convenience wrapper around :func:`set_config_value` exposing the keywords most relevant to
    ground-based telluric transmittance modelling.

    Parameters
    ----------
    config : str or dict
        A PSG configuration string or parsed mapping. Strings are parsed
        first; the returned object is always a mapping.
    range_start, range_end : float, optional
        Lower/upper bound of the spectral range
        (``GENERATOR-RANGE1`` / ``GENERATOR-RANGE2``).
    range_unit : str, optional
        Spectral range unit, e.g. ``"um"``, ``"nm"`` or ``"cm"``
        (``GENERATOR-RANGEUNIT``).
    resolution : float, optional
        Spectral resolution (``GENERATOR-RESOLUTION``).
    resolution_unit : str, optional
        Resolution unit, e.g. ``"RP"`` for resolving power
        (``GENERATOR-RESOLUTIONUNIT``).
    observatory_altitude : float, optional
        Altitude of the observatory (``GEOMETRY-OBS-ALTITUDE``).
    altitude_unit : str, optional
        Altitude unit, e.g. ``"km"`` (``GEOMETRY-ALTITUDE-UNIT``).
    zenith_angle : float, optional
        Observation zenith angle in degrees for a ``Lookingup`` geometry
        (``GEOMETRY-USER-PARAM``). An airmass of ``sec(z)`` corresponds to
        this angle.
    water_scale : float, optional
        Multiplicative scale factor applied to the water-vapour (H2O)
        abundance in ``ATMOSPHERE-ABUN``. Useful for tuning precipitable
        water vapour. Requires ``ATMOSPHERE-GAS`` to contain ``H2O``.
    surface_temperature : float, optional
        Surface temperature in Kelvin (``SURFACE-TEMPERATURE``).
    surface_pressure : float, optional
        Surface pressure in the configured unit (``ATMOSPHERE-PRESSURE``).
    extra : dict, optional
        Additional ``{keyword: value}`` overrides applied verbatim.

    Returns
    -------
    OrderedDict[str, str]
        The modified configuration mapping.
    """
    if isinstance(config, str):
        config = parse_psg_config(config)

    if range_start is not None:
        set_config_value(config, "GENERATOR-RANGE1", range_start)
    if range_end is not None:
        set_config_value(config, "GENERATOR-RANGE2", range_end)
    if range_unit is not None:
        set_config_value(config, "GENERATOR-RANGEUNIT", range_unit)
    if resolution is not None:
        set_config_value(config, "GENERATOR-RESOLUTION", resolution)
    if resolution_unit is not None:
        set_config_value(config, "GENERATOR-RESOLUTIONUNIT", resolution_unit)
    if observatory_altitude is not None:
        set_config_value(config, "GEOMETRY-OBS-ALTITUDE", observatory_altitude)
    if altitude_unit is not None:
        set_config_value(config, "GEOMETRY-ALTITUDE-UNIT", altitude_unit)
    if zenith_angle is not None:
        set_config_value(config, "GEOMETRY-USER-PARAM", zenith_angle)
    if surface_temperature is not None:
        set_config_value(config, "SURFACE-TEMPERATURE", surface_temperature)
    if surface_pressure is not None:
        set_config_value(config, "ATMOSPHERE-PRESSURE", surface_pressure)

    if water_scale is not None:
        _scale_gas_abundance(config, "H2O", water_scale)

    if extra:
        for key, value in extra.items():
            set_config_value(config, key, value)

    return config

def _scale_gas_abundance(
    config: Union["OrderedDict[str, str]", dict],
    gas: str,
    scale: float,
) -> None:
    """
    Multiply the abundance of a single gas in ``ATMOSPHERE-ABUN`` by ``scale``.

    Parameters
    ----------
    config : dict
        Parsed PSG configuration mapping, modified in place.
    gas : str
        Gas name as it appears in ``ATMOSPHERE-GAS`` (e.g. ``"H2O"``).
    scale : float
        Multiplicative factor applied to the existing abundance value.

    Raises
    ------
    KeyError
        If the configuration has no ``ATMOSPHERE-GAS``/``ATMOSPHERE-ABUN``.
    ValueError
        If ``gas`` is not listed in ``ATMOSPHERE-GAS``.
    """
    if "ATMOSPHERE-GAS" not in config or "ATMOSPHERE-ABUN" not in config:
        raise KeyError(
            "Configuration is missing ATMOSPHERE-GAS / ATMOSPHERE-ABUN entries."
        )

    gases = [g.strip() for g in config["ATMOSPHERE-GAS"].split(",")]
    if gas not in gases:
        raise ValueError(
            f"Gas {gas!r} not found in ATMOSPHERE-GAS ({config['ATMOSPHERE-GAS']})."
        )

    abundances = [a.strip() for a in config["ATMOSPHERE-ABUN"].split(",")]
    index = gases.index(gas)
    abundances[index] = str(float(abundances[index]) * float(scale))
    config["ATMOSPHERE-ABUN"] = ",".join(abundances)

#####################################################################
## Querying the PSG API
#####################################################################
def run_psg(
    config: Union[str, "OrderedDict[str, str]", dict],
    psg_type: str = "trn",
    psg_url: str = DEFAULT_PSG_URL,
    timeout: float = 120.0,
) -> str:
    """
    Send a configuration to a PSG container and return the raw text response.

    Parameters
    ----------
    config : str or dict
        PSG configuration as a string or parsed mapping.
    psg_type : str, optional
        Type of output requested from PSG. Common values are
        ``"trn"`` (transmittance / telluric model), ``"rad"`` (radiance),
        ``"noi"`` (noise) and ``"cfg"`` (full expanded config).
        Defaults to ``"trn"``.
    psg_url : str, optional
        URL of the PSG ``api.php`` endpoint.
        Defaults to the local Docker container at ``http://localhost:3000/api.php``.
    timeout : float, optional
        Request timeout in seconds.
        Defaults to 120.

    Returns
    -------
    str
        The raw text returned by PSG.

    Raises
    ------
    requests.HTTPError
        If the PSG server returns a non-success status code.
    requests.ConnectionError
        If the PSG container cannot be reached (e.g. not running).
    """
    config_text = format_psg_config(config)
    response = requests.post(
        psg_url,
        data={"file": config_text, "type": psg_type},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.text

def parse_psg_spectrum(psg_output: str) -> pd.DataFrame:
    """
    Parse a PSG spectrum response into a :class:`pandas.DataFrame`.

    PSG returns spectra as whitespace-separated columns, with metadata and column descriptions on lines that start with ``#``.
    The first column is the spectral coordinate (wavelength or wavenumber) and the remaining
    columns are the spectrum components (e.g. ``Total``, ``H2O``, ``CO2``).

    Parameters
    ----------
    psg_output : str
        Raw text returned by :func:`run_psg`.

    Returns
    -------
    pandas.DataFrame
        Spectrum with the spectral coordinate as the first column and one column per returned component.
        Column names are taken from the PSG header when available, otherwise generic names are generated.
    """
    header_columns: Optional[list] = None
    data_lines = []
    for line in psg_output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            # Track the most recent header line; the column legend is the
            # last commented line immediately preceding the data block.
            tokens = stripped.lstrip("#").split()
            if tokens:
                header_columns = tokens
            continue
        data_lines.append(stripped)

    if not data_lines:
        raise ValueError(
            "PSG returned no spectral data. Response was:\n" + psg_output.strip()
        )

    data = np.genfromtxt(io.StringIO("\n".join(data_lines)))
    if data.ndim == 1:
        data = data.reshape(1, -1)

    n_cols = data.shape[1]
    if header_columns and len(header_columns) == n_cols:
        columns = header_columns
    else:
        columns = ["Wave"] + [f"col{i}" for i in range(1, n_cols)]

    return pd.DataFrame(data, columns=columns)

def query_telluric_model(
    template: str = DEFAULT_TELLURIC_TEMPLATE,
    *,
    psg_url: str = DEFAULT_PSG_URL,
    timeout: float = 120.0,
    return_config: bool = False,
    **telluric_kwargs,
) -> Union[pd.DataFrame, "tuple[pd.DataFrame, OrderedDict[str, str]]"]:
    """
    Generate an Earth telluric transmittance model from a PSG container.

    Loads a telluric configuration template, applies any requested parameter
    edits, sends it to PSG as a transmittance (``trn``) request, and returns the resulting spectrum.

    Parameters
    ----------
    template : str, optional
        Path to the PSG telluric configuration template.
        Defaults to the bundled Earth telluric template.
    psg_url : str, optional
        URL of the PSG ``api.php`` endpoint.
    timeout : float, optional
        Request timeout in seconds.
    return_config : bool, optional
        If ``True``, also return the (edited) configuration mapping that was sent to PSG.
        Defaults to ``False``.
    **telluric_kwargs
        Telluric model parameters forwarded to
        :func:`set_telluric_parameters` (e.g. ``range_start``,
        ``range_end``, ``resolution``, ``zenith_angle``, ``water_scale``).

    Returns
    -------
    pandas.DataFrame or tuple
        The transmittance spectrum, or ``(spectrum, config)`` when ``return_config`` is ``True``.
    """
    config = load_psg_config(template)
    if telluric_kwargs:
        set_telluric_parameters(config, **telluric_kwargs)

    psg_output = run_psg(config, psg_type="trn", psg_url=psg_url, timeout=timeout)
    spectrum = parse_psg_spectrum(psg_output)

    if return_config:
        return spectrum, config
    return spectrum