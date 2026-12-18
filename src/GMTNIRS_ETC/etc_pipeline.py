"""Exposure-time-calculator pipeline (signal / noise / SNR vs wavelength).

This module is independent of Streamlit so it can be used from notebooks,
scripts and tests as well as from the dashboard. A typical use is::

    from GMTNIRS_ETC.etc_pipeline import EtcConfig, run_etc

    config = EtcConfig.for_instrument("GMTNIRS", mag_min=10, mag_max=16)
    lo_um, hi_um = config.spectrum_span_um
    spectrum = PHOENIXSpectrum(teff=3000, logg=5.0, Z=0.0,
                               wl_lo=lo_um * 1e4, wl_hi=hi_um * 1e4, download=True)
    result = run_etc(config, spectrum)
    result.snr  # (n_mags, n_wl) array

To solve for the time needed to reach a target SNR instead, run the
single-exposure reference config and scale from it::

    reference = run_etc(reference_config_for_time_solve(config), spectrum)
    solved = solve_total_time(reference, config, target_snr=100, band="K")
    solved.total_time_s  # whole exposures of config.exposure_time_s

The spectra passed to :func:`run_etc` must already be post-processed
(rotational broadening, RV shift) and must cover
:attr:`EtcConfig.spectrum_span_um`: the selected bands plus the anchor band's
photometric filter, which is used to scale them to the requested magnitude.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from itertools import pairwise

import astropy.units as u
import numpy as np

from GMTNIRS_ETC.file_handling import get_psg_template_path, get_throughput_csv_path, load_instrument_config
from GMTNIRS_ETC.photometry_utils import (
    build_composite_spectrum,
    calculate_flux_for_magnitudes_array,
    filter_support_um,
)
from GMTNIRS_ETC.psg_interface import query_telluric_model
from GMTNIRS_ETC.slit_throughput import calculate_slit_throughput
from GMTNIRS_ETC.throughput import (
    format_throughput_data,
    get_throughput_per_band,
    load_throughput_data,
)
from GMTNIRS_ETC.utils import (
    calculate_background_noise,
    calculate_dark_current_noise,
    calculate_read_noise,
    calculate_shot_noise,
    calculate_signal,
    calculate_SNR,
)

# Defaults used when an instrument config omits its telescope_info block.
DEFAULT_TELESCOPE_TEMP_K = 275.0
DEFAULT_TELESCOPE_AREA_CM2 = 3.68e6
DEFAULT_ETENDUE_CM2_SR = 4.15e-8

# Defaults used when an instrument's slit_info block omits a parameter.
DEFAULT_SEEING_REF_ARCSEC = 0.7
DEFAULT_SEEING_REF_WL_UM = 0.5
DEFAULT_WAVEFRONT_ERROR_NM = 185.0

# Margin (microns) added on each side of EtcConfig.spectrum_span_um, so the loaded
# spectrum fully covers the edges of the anchor band's filter.
SPECTRUM_SPAN_MARGIN_UM = 0.01

# Throughput-sheet rows (Object column, matched case-insensitively) that only
# affect light from the target: atmospheric transmission and the point-source
# slit loss. The thermal background is emitted below the atmosphere and fills
# the slit uniformly, so these rows are left out of the background throughput.
ATMOSPHERE_ROW = "atmosphere"
SLIT_ROW = "slit"

# Names of the individual noise terms in EtcResult.noise_components.
NOISE_COMPONENT_NAMES = ("Shot", "Background", "Read", "Dark current")

# (wave_um, transmittance) arrays, or (None, None) when the PSG query failed.
TelluricCurve = tuple[np.ndarray | None, np.ndarray | None]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TelluricConfig:
    """PSG telluric-model settings.

    When ``enabled`` the PSG transmittance replaces the static 'Atmosphere' row
    of the throughput sheet. ``surface_pressure_mbar = None`` keeps the PSG
    template's surface pressure.

    ``template`` is the PSG configuration file; if None, :class:`EtcConfig` uses
    the instrument's site template, else the bundled Maunakea template.
    ``observatory_altitude_km`` is the height above the template's surface
    (the site), not above sea level.
    """

    enabled: bool = False
    include_between_bands: bool = False
    template: str | None = None
    observatory_altitude_km: float = 0.0
    zenith_angle_deg: float = 35.0
    water_scale: float = 1.0
    surface_temperature_K: float = 275.0
    surface_pressure_mbar: float | None = None

    def psg_params(self) -> tuple:
        """``(keyword, value)`` pairs forwarded to :func:`query_telluric_model`.

        Returned as a tuple so it can be used as a cache key.
        """
        params = (
            ("observatory_altitude", float(self.observatory_altitude_km)),
            ("altitude_unit", "km"),
            ("zenith_angle", float(self.zenith_angle_deg)),
            ("water_scale", float(self.water_scale)),
            ("surface_temperature", float(self.surface_temperature_K)),
        )
        if self.surface_pressure_mbar is not None:
            # The PSG telluric template's ATMOSPHERE-PUNIT is bar.
            params = params + (("surface_pressure", float(self.surface_pressure_mbar) / 1000.0),)
        if self.template is not None:
            params = params + (("template", str(self.template)),)
        return params


@dataclass(frozen=True)
class SlitConfig:
    """Wavelength-dependent slit-throughput settings.

    Only used when the instrument config has a ``slit_info`` block; the static
    'Slit' row of the throughput sheet is then replaced by the computed curve.
    Parameters left as ``None`` are filled in by :class:`EtcConfig` from the
    instrument's ``slit_info`` (or the ``DEFAULT_*`` constants).
    """

    enabled: bool = True
    seeing_ref_arcsec: float | None = None
    seeing_ref_wl_um: float | None = None
    wavefront_error_nm: float | None = None


@dataclass(frozen=True)
class EtcConfig:
    """Every input of the ETC calculation apart from the model spectra.

    ``instrument_config`` is the parsed instrument JSON (see
    :func:`GMTNIRS_ETC.file_handling.load_instrument_config`). ``bands = None``
    selects every band of the instrument; ``anchor_band = None`` selects ``"K"``
    when available, otherwise the first band. Telescope parameters left as
    ``None`` are read from the instrument's ``telescope_info``.

    ``band_exposures`` optionally maps a band to ``(exposure_time_s,
    num_exposures)``; when given (non-empty) it overrides the global exposure
    settings, and bands missing from it fall back to the global values.
    """

    instrument_config: dict
    bands: tuple[str, ...] | None = None
    anchor_band: str | None = None

    # Magnitude sweep of the anchor band (inclusive of mag_max).
    mag_min: float = 14.0
    mag_max: float = 14.0
    mag_step: float = 1.0

    # Telescope & detector.
    telescope_temp_K: float | None = None
    telescope_area_cm2: float | None = None
    etendue_cm2_sr: float | None = None
    num_pixels: int = 15
    read_noise_e: float = 5.0
    dark_current_e_per_s: float = 0.02

    # Exposure.
    exposure_time_s: float = 300.0
    total_time_s: float = 3600.0
    band_exposures: Mapping[str, tuple[float, int]] | None = None

    n_wl_points: int = 4000

    telluric: TelluricConfig = field(default_factory=TelluricConfig)
    slit: SlitConfig = field(default_factory=SlitConfig)

    def __post_init__(self):
        all_bands = tuple(self.instrument_config.get("bands_info", {}))
        bands = all_bands if self.bands is None else tuple(self.bands)
        object.__setattr__(self, "bands", bands)
        if self.anchor_band is None and all_bands:
            object.__setattr__(self, "anchor_band", "K" if "K" in all_bands else all_bands[0])

        telescope_info = self.instrument_config.get("telescope_info", {})
        for attr, key, default in (
            ("telescope_temp_K", "telescope_temp_K", DEFAULT_TELESCOPE_TEMP_K),
            ("telescope_area_cm2", "telescope_area_cm2", DEFAULT_TELESCOPE_AREA_CM2),
            ("etendue_cm2_sr", "telescope_etendue_cm2_sr", DEFAULT_ETENDUE_CM2_SR),
        ):
            if getattr(self, attr) is None:
                object.__setattr__(self, attr, float(telescope_info.get(key, default)))

        # Fill unset slit parameters from the instrument's slit_info block.
        slit_info = self.instrument_config.get("slit_info") or {}
        if slit_info:
            resolved = {}
            for attr, default in (
                ("seeing_ref_arcsec", DEFAULT_SEEING_REF_ARCSEC),
                ("seeing_ref_wl_um", DEFAULT_SEEING_REF_WL_UM),
                ("wavefront_error_nm", DEFAULT_WAVEFRONT_ERROR_NM),
            ):
                value = getattr(self.slit, attr)
                resolved[attr] = float(slit_info.get(attr, default) if value is None else value)
            object.__setattr__(self, "slit", replace(self.slit, **resolved))

        # Default to the PSG template of the instrument's observatory.
        if self.telluric.template is None:
            template = get_psg_template_path(self.instrument_config)
            if template is not None:
                object.__setattr__(self, "telluric", replace(self.telluric, template=str(template)))

    @classmethod
    def for_instrument(cls, instrument_name: str, **kwargs) -> EtcConfig:
        """Build a config from the named instrument's JSON file."""
        return cls(instrument_config=load_instrument_config(instrument_name), **kwargs)

    @property
    def slit_info(self) -> dict | None:
        """The instrument's ``slit_info`` block, or None if it has none."""
        return self.instrument_config.get("slit_info") or None

    @property
    def use_slit_model(self) -> bool:
        return bool(self.slit.enabled and self.slit_info)

    @property
    def magnitude_array(self) -> np.ndarray:
        """Anchor-band magnitudes swept by the calculation."""
        return np.arange(self.mag_min, self.mag_max + self.mag_step / 2.0, self.mag_step)

    @property
    def wavelength_span_um(self) -> tuple[float, float]:
        """(lo, hi) wavelength span in microns covered by the selected bands (the ETC wavelength grid)."""
        self.validate()
        return _wavelength_span_um(build_band_info(self))

    @property
    def spectrum_span_um(self) -> tuple[float, float]:
        """(lo, hi) span in microns the spectra passed to :func:`run_etc` must cover.

        It spans the selected bands and the anchor band's photometric filter
        (with a small margin): the spectrum is scaled to the requested
        magnitude in that filter, so the filter must be covered even when the
        anchor band is not one of the selected bands. Raises ValueError for an
        invalid config or an anchor band without a photometric filter.
        """
        bands_lo, bands_hi = self.wavelength_span_um
        filter_lo, filter_hi = filter_support_um(self.anchor_band)
        return min(bands_lo, filter_lo) - SPECTRUM_SPAN_MARGIN_UM, max(bands_hi, filter_hi) + SPECTRUM_SPAN_MARGIN_UM

    def validate(self) -> None:
        """Raise ValueError if the configuration cannot be run."""
        if not self.bands:
            raise ValueError("Select at least one band for the ETC calculation.")
        bands_info = self.instrument_config.get("bands_info", {})
        unknown = [b for b in self.bands if b not in bands_info]
        if unknown:
            raise ValueError(f"Band(s) {unknown} are not defined for instrument {self.instrument_config.get('name', '?')}.")
        if self.magnitude_array.size == 0:
            raise ValueError("Magnitude range is empty; check the min/max/step values.")


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EtcResult:
    """Output of :func:`run_etc`.

    Per-wavelength arrays have shape ``(n_mags, n_wl)`` where ``n_mags =
    magnitude_array.size`` and ``n_wl = wl_grid_um.size``.
    """

    wl_grid_um: np.ndarray
    magnitude_array: np.ndarray
    anchor_band: str
    # Per-band properties (wavelength range, color, R, emissivity, exposure, and the static
    # throughputs: total_band_throughput for the source, background_band_throughput for
    # the thermal background, which excludes the atmosphere and slit rows).
    band_info_dict: dict
    flux: np.ndarray  # erg/s/cm^2/Hz
    signal: np.ndarray  # e-
    noise: np.ndarray  # total noise, e-
    noise_components: dict  # name (NOISE_COMPONENT_NAMES) -> (n_mags, n_wl) array, e-
    snr: np.ndarray
    snr_per_band: dict  # band -> (n_mags,) median SNR within the band
    telluric_wave_um: np.ndarray | None = None
    telluric_trans: np.ndarray | None = None
    slit_result: dict | None = None  # see calculate_slit_throughput

    @property
    def telluric_applied(self) -> bool:
        return self.telluric_wave_um is not None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def build_band_info(config: EtcConfig) -> dict:
    """Per-band properties of the selected bands, read from the instrument config."""
    bands_info = config.instrument_config.get("bands_info", {})
    band_info_dict = {}
    for bnd in config.bands:
        bcfg = bands_info[bnd]
        band_info_dict[bnd] = {
            "wl_center_angstroms": float(bcfg["wl_center_angstroms"]) * u.angstrom,
            "wl_center_um": float(bcfg["wl_center_um"]),
            "wl_range_um": (float(bcfg["wl_range_lo_um"]), float(bcfg["wl_range_hi_um"])),
            "color": bcfg.get("color", "#888888"),
            "R": int(bcfg["R"]),
            "emissivity": float(bcfg["emissivity"]),
        }
    return band_info_dict


def _wavelength_span_um(band_info_dict: dict) -> tuple[float, float]:
    """(lo, hi) wavelength span in microns covered by the bands in ``band_info_dict``."""
    return (
        min(b["wl_range_um"][0] for b in band_info_dict.values()),
        max(b["wl_range_um"][1] for b in band_info_dict.values()),
    )


def telluric_band_specs(config: EtcConfig) -> tuple:
    """``(label, lo_um, hi_um, R)`` wavelength chunks to query from PSG.

    One chunk per selected band, plus the gaps between bands when
    ``config.telluric.include_between_bands`` is set (queried at the lower of
    the two neighbouring resolving powers).
    """
    band_info = build_band_info(config)
    specs = tuple((bnd, info["wl_range_um"][0], info["wl_range_um"][1], info["R"]) for bnd, info in band_info.items())
    if config.telluric.include_between_bands:
        ordered = sorted(band_info.items(), key=lambda kv: kv[1]["wl_range_um"][0])
        gap_specs = []
        for (lbnd, linfo), (rbnd, rinfo) in pairwise(ordered):
            gap_lo = linfo["wl_range_um"][1]
            gap_hi = rinfo["wl_range_um"][0]
            if gap_hi > gap_lo:
                gap_specs.append((f"{lbnd}->{rbnd}", gap_lo, gap_hi, min(linfo["R"], rinfo["R"])))
        specs = specs + tuple(gap_specs)
    return specs


def query_telluric_curve(band_specs, psg_params) -> TelluricCurve:
    """Query the PSG telluric model per chunk and stitch into a single curve.

    ``band_specs`` is a tuple of ``(label, lo_um, hi_um, R)`` entries (see
    :func:`telluric_band_specs`); ``psg_params`` is a tuple of ``(keyword,
    value)`` pairs forwarded to :func:`query_telluric_model`. Chunks whose query
    fails are skipped. Returns ``(wave_um, transmittance)`` sorted by
    wavelength, or ``(None, None)`` if every query failed.
    """
    extra_kwargs = dict(psg_params)
    chunks = []
    for _label, lo, hi, R in band_specs:
        try:
            telluric = query_telluric_model(
                range_start=lo,
                range_end=hi,
                range_unit="um",
                resolution=R,
                **extra_kwargs,
            )
            wave_col = telluric.columns[0]
            total_col = "Total" if "Total" in telluric.columns else telluric.columns[1]
            chunks.append(
                (
                    telluric[wave_col].to_numpy(dtype=float),
                    telluric[total_col].to_numpy(dtype=float),
                )
            )
        except Exception:
            continue

    if not chunks:
        return None, None

    chunks.sort(key=lambda wt: wt[0].min())
    wave = np.concatenate([wt[0] for wt in chunks])
    trans = np.concatenate([wt[1] for wt in chunks])
    order = np.argsort(wave)
    return wave[order], trans[order]


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def run_etc(
    config: EtcConfig,
    base_spectrum,
    components: Sequence[tuple[object, float]] = (),
    telluric_curve: TelluricCurve | None = None,
) -> EtcResult:
    """Run the ETC pipeline and return signal, noise and SNR vs wavelength.

    Parameters
    ----------
    config : EtcConfig
        Instrument, observing and detector settings.
    base_spectrum : Spectrum1D-like
        Post-processed model spectrum covering ``config.spectrum_span_um``.
        The magnitude sweep applies to this spectrum in ``config.anchor_band``.
    components : sequence of (spectrum, contrast), optional
        Additional post-processed spectra combined with the base into a
        composite; ``contrast`` is the anchor-band magnitude offset relative to
        the base (positive = fainter).
    telluric_curve : (wave_um, transmittance), optional
        A precomputed PSG curve (e.g. from a cached
        :func:`query_telluric_curve`). Only used when
        ``config.telluric.enabled``; if omitted, PSG is queried directly.
        ``(None, None)`` means the query failed and no telluric model is applied.
    """
    config.validate()

    magnitude_array = config.magnitude_array
    band_info_dict = build_band_info(config)
    band_names = list(band_info_dict)
    n_wl = int(config.n_wl_points)

    etc_wl_lo_um, etc_wl_hi_um = _wavelength_span_um(band_info_dict)
    wl_grid_um = np.linspace(etc_wl_lo_um, etc_wl_hi_um, n_wl)
    wl_grid_angstroms = wl_grid_um * 1e4 * u.angstrom

    # Instrument throughput.
    throughput_df = load_throughput_data(get_throughput_csv_path(config.instrument_config))
    throughput_fmt = format_throughput_data(throughput_df, bands=band_names)
    row_names = throughput_fmt["Object"].astype(str).str.strip().str.lower()
    atm_mask = row_names == ATMOSPHERE_ROW
    slit_mask = row_names == SLIT_ROW

    # Throughput seen by the thermal background (telescope and instrument only):
    # every row except the atmosphere and the point-source slit loss. Unlike the
    # source throughput below, it is not multiplied by the telluric transmission
    # or the slit-loss model either.
    background_fmt = throughput_fmt.copy()
    background_fmt.loc[atm_mask | slit_mask, band_names] = 1.0
    background_throughput = get_throughput_per_band(background_fmt, bands=band_names)
    for bnd in band_info_dict:
        band_info_dict[bnd]["background_band_throughput"] = background_throughput.loc["total_band_throughput", bnd]

    # Optional telluric transmittance (neutralises the static atmosphere row to
    # avoid double counting).
    telluric_wave_um = telluric_trans = None
    if config.telluric.enabled:
        if telluric_curve is None:
            telluric_curve = query_telluric_curve(telluric_band_specs(config), config.telluric.psg_params())
        telluric_wave_um, telluric_trans = telluric_curve
        if telluric_wave_um is not None:
            throughput_fmt.loc[atm_mask, band_names] = 1.0

    # Wavelength-dependent slit throughput: neutralise the static 'Slit' row of
    # the throughput sheet (to avoid double counting); the computed slit-loss
    # curve is applied to the per-wavelength throughput below.
    if config.use_slit_model:
        throughput_fmt.loc[slit_mask, band_names] = 1.0

    total_throughput = get_throughput_per_band(throughput_fmt, bands=band_names)
    for bnd in band_info_dict:
        band_info_dict[bnd]["total_band_throughput"] = total_throughput.loc["total_band_throughput", bnd]

    # Assign each wavelength point to the band whose range contains it.
    band_of_wl = np.full(n_wl, None, dtype=object)
    for bnd, info in band_info_dict.items():
        lo, hi = info["wl_range_um"]
        band_of_wl[(wl_grid_um >= lo) & (wl_grid_um <= hi)] = bnd

    def map_prop(key):
        mapped = np.full(n_wl, np.nan)
        for bnd, info in band_info_dict.items():
            mapped[band_of_wl == bnd] = info[key]
        return mapped

    band_total_wl = map_prop("total_band_throughput")
    background_total_wl = map_prop("background_band_throughput")
    resolving_power_wl = map_prop("R")
    emissivity_wl = map_prop("emissivity")

    if telluric_wave_um is not None:
        telluric_wl = np.interp(wl_grid_um, telluric_wave_um, telluric_trans, left=1.0, right=1.0)
    else:
        telluric_wl = np.ones_like(wl_grid_um)
    band_total_wl = band_total_wl * telluric_wl

    slit_result = None
    if config.use_slit_model:
        slit_info = config.slit_info
        slit = config.slit  # parameters already resolved in EtcConfig.__post_init__
        slit_result = calculate_slit_throughput(
            wl_grid_um,
            slit_width_arcsec=float(slit_info["slit_width_arcsec"]),
            telescope_diameter_m=float(slit_info["telescope_diameter_m"]),
            mode=slit_info.get("mode", "seeing"),
            seeing_ref_arcsec=slit.seeing_ref_arcsec,
            seeing_ref_wl_um=slit.seeing_ref_wl_um,
            wavefront_error_nm=slit.wavefront_error_nm,
        )
        band_total_wl = band_total_wl * slit_result["throughput"]

    # Composite: combine the base model with the additional components. The
    # composite is already anchored (base at delta-mag 0, companions at their
    # contrasts), so the flux calculation skips re-anchoring and the magnitude
    # range sweeps the base component's magnitude.
    etc_spec = base_spectrum
    pre_anchored = False
    if components:
        spectra = [base_spectrum] + [spec for spec, _contrast in components]
        contrasts = [0.0] + [float(contrast) for _spec, contrast in components]
        etc_spec = build_composite_spectrum(spectra, contrasts, anchor_band=config.anchor_band)
        pre_anchored = True

    flux_wl = calculate_flux_for_magnitudes_array(
        synth_spec=etc_spec,
        bands=band_info_dict,
        mag_range=magnitude_array,
        anchor_band=config.anchor_band,
        wavelengths=wl_grid_um,
        pre_anchored=pre_anchored,
    )

    # Exposure bookkeeping. With per-band exposures every band gets its own
    # exposure time and number of exposures (mapped onto the wavelength grid);
    # otherwise the global exposure/total time applies to all bands.
    exposure_time = float(config.exposure_time_s)
    total_time = float(config.total_time_s)
    if config.band_exposures:
        for bnd in band_info_dict:
            exp_t, n_exp = config.band_exposures.get(bnd, (exposure_time, total_time / exposure_time))
            band_info_dict[bnd]["exposure_time_s"] = float(exp_t)
            band_info_dict[bnd]["num_exposures"] = float(n_exp)
            band_info_dict[bnd]["integration_time_s"] = float(exp_t) * float(n_exp)
        num_exposures = map_prop("num_exposures")
        integration_time = map_prop("integration_time_s") * u.s
    else:
        num_exposures = total_time / exposure_time
        integration_time = total_time * u.s

    telescope_area = config.telescope_area_cm2 * u.cm**2

    signal_wl = calculate_signal(
        band_total=band_total_wl,
        flux=flux_wl,
        telescope_area=telescope_area,
        integration_time=integration_time,
        resolving_power=resolving_power_wl,
    )
    signal_vals = np.asarray(getattr(signal_wl, "value", signal_wl), dtype=float)

    read_noise = calculate_read_noise(
        num_exposures=num_exposures,
        num_pix=config.num_pixels,
        read_noise_per_pixel_per_exposure=config.read_noise_e,
    )
    dark_current_noise = calculate_dark_current_noise(
        dark_current=config.dark_current_e_per_s,
        integration_time=integration_time,
        num_pix=config.num_pixels,
    )
    background_noise_wl = calculate_background_noise(
        wavelength=wl_grid_angstroms,
        telescope_temp=config.telescope_temp_K * u.K,
        band_total=background_total_wl,
        integration_time=integration_time,
        num_pix=config.num_pixels,
        emissivity=emissivity_wl,
        resolving_power=resolving_power_wl,
        etendue=config.etendue_cm2_sr * u.sr * u.cm**2,
        telescope_area=telescope_area,
    )

    # Individual noise variances (e^-2). The helpers return squared noise, so the
    # total noise is the quadrature sum. With per-band exposures the read and
    # dark-current variances are per-wavelength arrays rather than scalars.
    shot_var = np.asarray(calculate_shot_noise(signal_wl).value, dtype=float)
    background_var = np.asarray(background_noise_wl.value, dtype=float)
    read_var = np.asarray(read_noise, dtype=float)
    dark_var = np.asarray(dark_current_noise.value, dtype=float)

    total_noise_wl = np.sqrt(shot_var + background_var + read_var + dark_var)

    # Each noise component (e^-), broadcast to (n_mags, n_wl). Only shot noise is
    # magnitude-dependent; the others are constant across magnitude.
    shape = (magnitude_array.size, n_wl)
    noise_components = {
        name: np.sqrt(np.broadcast_to(var, shape))
        for name, var in zip(NOISE_COMPONENT_NAMES, (shot_var, background_var, read_var, dark_var), strict=True)
    }

    snr_wl = calculate_SNR(signal_vals, total_noise_wl)

    # Per-band SNR vs magnitude: median of the per-wavelength SNR within each band.
    snr_per_band = {}
    for bnd in band_info_dict:
        mask = band_of_wl == bnd
        if mask.any():
            snr_per_band[bnd] = np.nanmedian(snr_wl[:, mask], axis=1)
        else:
            snr_per_band[bnd] = np.full(magnitude_array.shape, np.nan)

    return EtcResult(
        wl_grid_um=wl_grid_um,
        magnitude_array=magnitude_array,
        anchor_band=config.anchor_band,
        band_info_dict=band_info_dict,
        flux=np.asarray(flux_wl, dtype=float),
        signal=signal_vals,
        noise=total_noise_wl,
        noise_components=noise_components,
        snr=snr_wl,
        snr_per_band=snr_per_band,
        telluric_wave_um=telluric_wave_um,
        telluric_trans=telluric_trans,
        slit_result=slit_result,
    )


# ---------------------------------------------------------------------------
# Solving for the time needed to reach a target SNR
# ---------------------------------------------------------------------------
def required_exposures(result: EtcResult, config: EtcConfig, target_snr: float, mag_index: int = 0) -> dict[str, tuple[int, float] | None]:
    """Whole exposures needed in each band to reach ``target_snr``, as ``(n_exposures, exposure_time_s)``.

    ``result`` must come from ``run_etc(config, ...)``. At a fixed exposure
    (frame) time every noise variance grows linearly with the total time: shot,
    background and dark current with the integration time, read noise with the
    number of exposures. The per-band median SNR therefore scales as
    sqrt(total time), so the required time is ``T * (target / SNR)**2``, rounded
    up to whole exposures. Each band uses its own exposure time and total when
    per-band exposures are set. A band whose SNR at
    ``result.magnitude_array[mag_index]`` is not a positive number maps to None.
    """
    required = {}
    for bnd, values in result.snr_per_band.items():
        snr = float(values[mag_index])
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


def reference_config_for_time_solve(config: EtcConfig) -> EtcConfig:
    """The single-exposure run whose SNR :func:`solve_total_time` scales from.

    Per-band exposures are dropped: one total time applies to every band, since
    the bands are observed simultaneously.
    """
    return replace(config, total_time_s=config.exposure_time_s, band_exposures=None)


def solve_total_time(reference: EtcResult, config: EtcConfig, target_snr: float, band: str, mag_index: int = 0) -> EtcConfig:
    """``config`` with the total time set to the whole exposures needed to reach ``target_snr`` in ``band``.

    ``reference`` is the result of ``run_etc(reference_config_for_time_solve(config), ...)``.
    Running the returned config gives a median SNR of at least ``target_snr`` in
    ``band``; the other bands get whatever SNR that time gives them. Raises
    ValueError when ``band`` was not computed or its SNR is not a positive number.
    """
    reference_config = reference_config_for_time_solve(config)
    if band not in reference.snr_per_band:
        raise ValueError(f"Cannot solve for time: band {band} is not selected.")
    required = required_exposures(reference, reference_config, target_snr, mag_index)[band]
    if required is None:
        raise ValueError(f"Cannot solve for time: the SNR in band {band} is not a positive number.")
    n_exposures, exposure_time = required
    return replace(reference_config, total_time_s=n_exposures * exposure_time)
