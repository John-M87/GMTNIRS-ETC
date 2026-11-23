from functools import cache

import astropy.constants as const
import astropy.units as u
import numpy as np
import pandas as pd
from gollum.phoenix import PHOENIXSpectrum
from gollum.sonora import Spectrum1D
from muler.utilities import photometry as Photometry
from scipy.interpolate import interp1d
from specutils.manipulation import LinearInterpolatedResampler
from tynt import FilterGenerator

LinInterpResampler = LinearInterpolatedResampler()


##############################
## Photometry utilities
##############################
TWO_MASS_BANDS = ("J", "H", "Ks")
JOHNSON_BANDS = ("U", "B", "V", "R", "I")

# Smallest fraction of a filter's (photon-weighted) transmission a spectrum must
# cover to be scaled to a magnitude in that filter.
MIN_FILTER_COVERAGE = 0.99


def _filter_band_name(band):
    """Normalise a band name for the filter lookups ("K" means 2MASS Ks)."""
    band = "Ks" if band == "K" else band
    if band not in TWO_MASS_BANDS + JOHNSON_BANDS:
        raise ValueError(f"Band '{band}' not recognized. Must be one of {list(JOHNSON_BANDS + TWO_MASS_BANDS)}.")
    return band


@cache
def filter_curve(band):
    """``(wavelength_um, transmittance)`` of the photometric filter for ``band`` (cached; do not modify)."""
    band = _filter_band_name(band)
    filt = FilterGenerator().reconstruct(("2MASS/2MASS." if band in TWO_MASS_BANDS else "Generic/Johnson.") + band)
    return filt.wavelength.to("um").value, np.asarray(filt.transmittance)


def filter_support_um(band):
    """``(lo, hi)`` wavelength range in microns where the ``band`` filter transmits.

    A spectrum must cover this range to be scaled to a magnitude in ``band``.
    """
    wav, trans = filter_curve(band)
    transmitting = wav[trans > 0]
    return float(transmitting.min()), float(transmitting.max())


def scale_spectrum_to_magnitude(synth_spec, band="V", mag=0.0):
    """
    Scale a synthetic spectrum to a given magnitude in a photometric band.

    Parameters
    ----------
    synth_spec : Spectrum1D-like
        Synthetic spectrum to scale.
    band : str
        Photometric band: 'U', 'B', 'V', 'R', 'I' (Johnson) or 'J', 'H', 'K'/'Ks' (2MASS).
    mag : float
        Target magnitude in the given band.

    Returns
    -------
    Spectrum1D-like of the same class as synth_spec, scaled to the target magnitude.

    Raises
    ------
    ValueError
        If ``band`` is not supported, or the spectrum covers less than
        ``MIN_FILTER_COVERAGE`` of the filter's transmission (see :func:`filter_support_um`).
    """
    band = _filter_band_name(band)

    f0_lambda_map = {
        "U": 3.96526e-9 * 1e4,
        "B": 6.13268e-9 * 1e4,
        "V": 3.62708e-9 * 1e4,
        "R": 2.17037e-9 * 1e4,
        "I": 1.12588e-9 * 1e4,
        "J": 3.129e-13 * 1e7,
        "H": 1.133e-13 * 1e7,
        "Ks": 4.283e-14 * 1e7,
    }

    f0_lambda = f0_lambda_map[band]

    # Filter transmission curve, restricted to the filter's non-zero support
    filt_wav, filt_trans = filter_curve(band)
    x_min, x_max = filter_support_um(band)
    bin = 1e-6
    x = np.arange(x_min, x_max, bin)
    delta_lambda = bin

    tcurve = interp1d(filt_wav, filt_trans, kind="cubic", fill_value=0.0, bounds_error=False)(x)

    # Photon-weighted mean f_lambda over the filter. Wavelengths the spectrum does
    # not cover resample to NaN; they are excluded from both sums, and too little
    # coverage is an error rather than a silently wrong (or NaN) scaling.
    resampled = LinInterpResampler(synth_spec, x * u.um).flux.value
    weights = tcurve * x * delta_lambda
    covered = np.isfinite(resampled)
    coverage = weights[covered].sum() / weights.sum()
    if coverage < MIN_FILTER_COVERAGE:
        spec_um = synth_spec.wavelength.to(u.um).value
        raise ValueError(
            f"The spectrum ({spec_um.min():.3f} to {spec_um.max():.3f} um) covers {coverage:.0%} of the {band} filter "
            f"({x_min:.3f} to {x_max:.3f} um); it must span that filter to be scaled to a {band} magnitude."
        )
    f_lambda = np.sum(resampled[covered] * weights[covered]) / weights[covered].sum()

    magnitude_scale = 10 ** (0.4 * (-mag))
    scaled_synth_spec = synth_spec.__class__(synth_spec * (f0_lambda / f_lambda) * magnitude_scale)
    return scaled_synth_spec


def build_composite_spectrum(spectra, contrasts, anchor_band="K", return_components=False):
    """
    Combine multiple model spectra into a single composite spectrum.

    Each component is anchored to ``anchor_band`` at a magnitude equal to its
    ``contrast`` (the first component is the base and should have contrast 0),
    resampled onto the base component's wavelength grid, and summed. Anchoring
    scales every component into the same zero-point flux units (numerically
    erg/s/cm^2/um), so the flux values can be summed directly even when the
    components come from different model grids. A downstream magnitude sweep
    (multiplying by ``10**(-0.4*m)``) then moves the *base* component's
    magnitude while the contrasts stay fixed.

    Parameters
    ----------
    spectra : list of Spectrum1D-like
        The component spectra (already post-processed). The first entry is the
        base component.
    contrasts : list of float
        Magnitude offset in ``anchor_band`` for each component relative to the
        base (positive = fainter). The first entry should be 0.
    anchor_band : str, optional
        Photometric band used for anchoring (default ``"K"``). Must be a band
        recognised by :func:`scale_spectrum_to_magnitude` (U, B, V, R, I, J, H, K/Ks).
    return_components : bool, optional
        When True, also return the list of anchored components resampled onto
        the composite wavelength grid (default False).

    Returns
    -------
    Spectrum1D
        The composite spectrum on the base component's wavelength grid. When
        ``return_components`` is True, returns ``(composite, components)``.
    """
    if len(spectra) != len(contrasts):
        raise ValueError("`spectra` and `contrasts` must have the same length.")
    if not spectra:
        raise ValueError("At least one component spectrum is required.")

    anchored = []
    for i, (spec, contrast) in enumerate(zip(spectra, contrasts, strict=True)):
        scaled = scale_spectrum_to_magnitude(synth_spec=spec, band=anchor_band, mag=float(contrast))
        if not np.any(np.isfinite(scaled.flux.value)):
            raise ValueError(f"Component {i + 1} could not be anchored to the {anchor_band} band; its wavelength range may not cover that band.")
        anchored.append(scaled)

    base = anchored[0]
    base_axis = base.spectral_axis
    flux_unit = base.flux.unit

    # Sum the *values*: after anchoring, every component is numerically in the
    # same zero-point units regardless of its formal flux unit, so a unit
    # conversion here would be wrong (f_lambda vs f_nu units are not directly
    # convertible without a spectral equivalency anyway).
    component_fluxes = [np.nan_to_num(base.flux.value.astype(float), nan=0.0)]
    for comp in anchored[1:]:
        resampled = LinInterpResampler(comp, base_axis)
        component_fluxes.append(np.nan_to_num(resampled.flux.value.astype(float), nan=0.0))

    total_flux = np.sum(component_fluxes, axis=0)
    composite = Spectrum1D(spectral_axis=base_axis, flux=total_flux * flux_unit)
    if return_components:
        components = [Spectrum1D(spectral_axis=base_axis, flux=f * flux_unit) for f in component_fluxes]
        return composite, components
    return composite


def generate_photometry(synth_spec, bands, mags):
    phot_list = []
    for band, mag in zip(bands, mags, strict=False):
        phot = Photometry()
        phot = phot.scale(synth_spec=synth_spec, band=band, mag=mag)
        phot_list.append(phot)
    return phot_list


def calculate_flux_for_magnitudes(synth_spec: Spectrum1D, bands: dict, mag_range: np.ndarray, verbose: bool = False) -> pd.DataFrame:
    """
    Calculate the flux values for a given spectrum over an array of magnitudes for each band and return it as a dataframe

    Parameters
    ----------
    synth_spec : Spectrum1D-like
        The synthetic spectrum to calculate the flux values for
    bands : dict
        A dictionary containing the information for each band, including the central wavelength in angstroms and microns indexed by the band name
    mag_range : np.ndarray
        A numpy array containing values at which to calculate the flux values for each band, in magnitudes
    verbose : bool, optional
        A boolean indicating whether to print detailed information during the calculation (default value is False)

    Returns
    --------
    pd.DataFrame
        A dataframe with the magnitudes as the index and the bands as the columns, containing the calculated flux values for each band at each magnitude
    """
    flux_df = pd.DataFrame(index=mag_range, columns=bands.keys())
    for band in bands.keys():
        for mag in mag_range:
            # phot = Photometry()
            # phot = phot.scale(synth_spec=synth_spec, band=band, mag=mag)

            phot = scale_spectrum_to_magnitude(synth_spec=synth_spec, band=band, mag=mag)

            # find the index of the wavelength in the photometry wavelengths that is closest to the band wavelength
            # subtract the band wavelength from the photometry wavelengths, take the absolute value, and find the index of the minimum value
            band_wavelength = bands[band]["wl_center_angstroms"]
            idx = (np.abs(phot.wavelength - band_wavelength)).argmin()

            # get the flux value at that index
            band_flux = phot.flux[idx]
            if verbose:
                print(f"Band: {band}, Magnitude: {mag}, Flux value at {band} band wavelength: {band_flux}")
            band_flux = band_flux.value * ((bands[band]["wl_center_um"] ** 2) / (const.c.to(u.micron / u.s).value))
            if verbose:
                print(f"Band: {band}, Magnitude: {mag}, Flux value at {band} band wavelength: {band_flux}")

            flux_df.loc[mag, band] = band_flux
    return flux_df


def calculate_flux_for_magnitudes_array(
    synth_spec: Spectrum1D,
    bands: dict,
    mag_range: np.ndarray,
    anchor_band: str = "K",
    band_centers_only: bool = False,
    wavelengths=None,
    pre_anchored: bool = False,
    verbose: bool = False,
) -> np.ndarray:
    """
    Calculate the flux values for a given spectrum over an array of magnitudes for each band and return it as a numpy array

    The spectrum is anchored to a single band's magnitude (``anchor_band``): the whole
    model SED is scaled by one factor so the anchor band matches the requested magnitude,
    and every other band's flux then follows from the model rather than being independently
    rescaled to the same magnitude. ``mag_range`` is therefore interpreted as a range of
    ``anchor_band`` magnitudes.

    Parameters
    ----------
    synth_spec : Spectrum1D-like
        The synthetic spectrum to calculate the flux values for
    bands : dict
        A dictionary containing the information for each band, including the central wavelength in angstroms and microns indexed by the band name.
        When ``band_centers_only`` is False, each band must also provide its wavelength range under the key ``"wl_range_um"`` as a ``(lo, hi)`` tuple in microns.
    mag_range : np.ndarray
        A numpy array containing values at which to calculate the flux values, interpreted as ``anchor_band`` magnitudes
    anchor_band : str, optional
        The single band whose magnitude the whole spectrum is scaled to (default ``"K"``).
        Must be a band recognised by :func:`scale_spectrum_to_magnitude` (U, B, V, R, I, J, H, K/Ks).
    band_centers_only : bool, optional
        A boolean indicating whether to use only the band center wavelengths for flux calculation.
        If False, each band's wavelength range (``"wl_range_um"``) is used and the flux is sampled at the provided ``wavelengths``.
        (default value is False)
    wavelengths : array-like or astropy.units.Quantity, optional
        The set of wavelengths at which to return the flux when ``band_centers_only`` is False.
        Plain arrays are assumed to be in microns; astropy Quantities are converted automatically.
        Required when ``band_centers_only`` is False.
    pre_anchored : bool, optional
        When True, ``synth_spec`` is assumed to already be anchored to ``anchor_band`` at
        magnitude 0 (e.g. a composite from :func:`build_composite_spectrum`) and the
        internal anchoring step is skipped (default False).
    verbose : bool, optional
        A boolean indicating whether to print detailed information during the calculation (default value is False)

    Returns
    --------
    np.ndarray
        When ``band_centers_only`` is True, an array of shape ``(n_mags, n_bands)`` with the flux for each band at each magnitude.
        When ``band_centers_only`` is False, an array of shape ``(n_mags, n_wavelengths)`` with the flux at each provided wavelength
        (NaN where a wavelength falls outside every band's range).
    """
    if band_centers_only:
        # Scale the whole spectrum once to the anchor band; each band's centre flux
        # then follows from the model SED (not from re-scaling each band to ``mag``).
        mag_arr = np.asarray(mag_range, dtype=float)
        mag_scale = 10.0 ** (-0.4 * mag_arr)  # (n_mags,)
        phot = synth_spec if pre_anchored else scale_spectrum_to_magnitude(synth_spec=synth_spec, band=anchor_band, mag=0.0)

        flux_df = np.zeros((len(mag_range), len(bands)))
        for band in bands.keys():
            # find the index of the wavelength in the photometry wavelengths that is closest to the band wavelength
            # subtract the band wavelength from the photometry wavelengths, take the absolute value, and find the index of the minimum value
            band_wavelength = bands[band]["wl_center_angstroms"]
            idx = (np.abs(phot.wavelength - band_wavelength)).argmin()

            # get the flux value at that index (at the anchor magnitude = 0)
            band_flux = phot.flux[idx]
            band_flux = band_flux.value * ((bands[band]["wl_center_um"] ** 2) / (const.c.to(u.micron / u.s).value))

            col = list(bands.keys()).index(band)
            flux_df[:, col] = mag_scale * band_flux
            if verbose:
                for m, mag in enumerate(mag_arr):
                    print(f"Band: {band}, {anchor_band}-mag: {mag}, Flux value at {band} band wavelength: {flux_df[m, col]}")
        return flux_df

    # band_centers_only is False: use each band's wavelength range and return the flux sampled at the provided set of wavelengths.
    if wavelengths is None:
        raise ValueError("`wavelengths` must be provided when `band_centers_only` is False.")

    # Normalise the provided wavelengths to microns (for band assignment and the
    # f_lambda -> f_nu conversion) and to angstroms (to match the spectrum grid).
    wl_quantity = wavelengths if hasattr(wavelengths, "unit") else np.asarray(wavelengths, dtype=float) * u.micron
    wl_um = wl_quantity.to(u.micron).value
    wl_angstrom = wl_quantity.to(u.angstrom)

    c_um_per_s = const.c.to(u.micron / u.s).value

    # A magnitude only rescales the spectrum by a constant factor (10 ** (-0.4 * mag)),
    # so the spectrum is scaled once (to the anchor band at mag = 0) and the per-magnitude
    # factors are applied by broadcasting.
    mag_range = np.asarray(mag_range, dtype=float)
    mag_scale = 10.0 ** (-0.4 * mag_range)  # (n_mags,)

    # Anchor the entire spectrum to a single band's magnitude. The whole model SED is
    # scaled by one factor (so the anchor band matches the requested magnitude); every
    # other band's flux then follows from the model rather than being independently
    # rescaled to the same magnitude. Pre-anchored composites skip this step.
    phot = synth_spec if pre_anchored else scale_spectrum_to_magnitude(synth_spec=synth_spec, band=anchor_band, mag=0.0)
    spec_wl = phot.wavelength.to(u.angstrom).value
    spec_flux = phot.flux.value

    flux_arr = np.full((len(mag_range), wl_um.size), np.nan)
    for band in bands.keys():
        if "wl_range_um" not in bands[band]:
            raise KeyError(f"Band '{band}' is missing the 'wl_range_um' (lo, hi) key required when band_centers_only is False.")
        lo, hi = bands[band]["wl_range_um"]
        band_mask = (wl_um >= lo) & (wl_um <= hi)
        if not band_mask.any():
            continue

        band_wl_idx = np.where(band_mask)[0]

        # Closest spectrum sample for every band wavelength at once. The spectrum grid
        # is monotonically increasing, so a binary search replaces the per-wavelength argmin.
        target_wl = wl_angstrom.value[band_wl_idx]
        idx = np.clip(np.searchsorted(spec_wl, target_wl), 1, spec_wl.size - 1)
        idx -= (np.abs(target_wl - spec_wl[idx - 1]) < np.abs(target_wl - spec_wl[idx])).astype(int)

        # Flux at the anchor mag = 0, with the f_lambda -> f_nu conversion applied per wavelength.
        base_flux = spec_flux[idx] * ((wl_um[band_wl_idx] ** 2) / c_um_per_s)  # (n_band_wl,)

        # (n_mags, 1) * (1, n_band_wl) -> (n_mags, n_band_wl)
        flux_arr[:, band_wl_idx] = mag_scale[:, None] * base_flux[None, :]

        if verbose:
            for m, mag in enumerate(mag_range):
                for w in band_wl_idx:
                    print(f"Band: {band}, {anchor_band}-mag: {mag}, Wavelength: {wl_um[w]:.4f} um, Flux: {flux_arr[m, w]}")
    return flux_arr


def get_test_spectrum(teff=10000, logg=4.5, metallicity=-0.5, wl_lo=10828.540, wl_hi=26017.402, download=True):
    """
    Get a test spectrum from the Sonora grid with the given parameters
    """
    spectrum = PHOENIXSpectrum(
        teff=teff,
        logg=logg,
        Z=metallicity,
        wl_lo=wl_lo,
        wl_hi=wl_hi,
        download=download,
    )
    return spectrum


if __name__ == "__main__":
    # Example usage
    # Load a synthetic spectrum from the Sonora grid
    spectrum = get_test_spectrum()

    # Define the bands and magnitude range to calculate the flux values for
    bands = {
        "J": {"wl_center_angstroms": 12300 * u.angstrom, "wl_center_um": 1.23},
        "H": {"wl_center_angstroms": 16300 * u.angstrom, "wl_center_um": 1.63},
        "K": {"wl_center_angstroms": 22000 * u.angstrom, "wl_center_um": 2.20},
    }
    mag_range = np.arange(10, 20, 1)

    # Calculate the flux values for the given spectrum, bands, and magnitude range
    flux_df = calculate_flux_for_magnitudes(synth_spec=spectrum, bands=bands, mag_range=mag_range, verbose=True)
    # flux_df.to_csv("flux_values.csv")
    print(flux_df.to_string())
