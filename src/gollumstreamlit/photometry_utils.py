import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from gollum.sonora import SonoraSpectrum, Spectrum1D
from gollum.phoenix import PHOENIXSpectrum, PHOENIXGrid
import astropy.units as u
import astropy.constants as const

from specutils.manipulation import LinearInterpolatedResampler
LinInterpResampler = LinearInterpolatedResampler()

from tynt import FilterGenerator

from muler.utilities import photometry as Photometry

##############################
## Photometry utilities
##############################
def scale_spectrum_to_magnitude(synth_spec, band='V', mag=0.0):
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
    """
    if band == 'K':
        band = 'Ks'

    johnson_bands = ['U', 'B', 'V', 'R', 'I']
    twoMass_bands = ['J', 'H', 'Ks']

    f0_lambda_map = {
        'U':  3.96526e-9 * 1e4,
        'B':  6.13268e-9 * 1e4,
        'V':  3.62708e-9 * 1e4,
        'R':  2.17037e-9 * 1e4,
        'I':  1.12588e-9 * 1e4,
        'J':  3.129e-13  * 1e7,
        'H':  1.133e-13  * 1e7,
        'Ks': 4.283e-14  * 1e7,
    }

    if band not in f0_lambda_map:
        raise ValueError(f"Band '{band}' not recognized. Must be one of {list(f0_lambda_map.keys())}.")

    f0_lambda = f0_lambda_map[band]

    # Build filter transmission curve for just this band
    f = FilterGenerator()
    if band in twoMass_bands:
        filt = f.reconstruct('2MASS/2MASS.' + band)
    else:
        filt = f.reconstruct('Generic/Johnson.' + band)

    filt_wav = filt.wavelength.to('um').value
    filt_trans = filt.transmittance

    # Restrict wavelength grid to the filter's non-zero support
    x_min, x_max = filt_wav[filt_trans > 0].min(), filt_wav[filt_trans > 0].max()
    bin = 1e-6
    x = np.arange(x_min, x_max, bin)
    delta_lambda = bin

    #tcurve_interp = interp1d(filt_wav, filt_trans, kind='cubic', fill_value=0.0, bounds_error=False)
    #tcurve = tcurve_interp(x)

    tcurve = interp1d(filt_wav, filt_trans, kind='cubic', fill_value=0.0, bounds_error=False)(x)

    resampled = LinInterpResampler(synth_spec, x*u.um).flux.value
    f_lambda = np.nansum(resampled * tcurve * x * delta_lambda) / np.nansum(tcurve * x * delta_lambda)

    magnitude_scale = 10 ** (0.4 * (-mag))
    scaled_synth_spec = synth_spec.__class__(synth_spec * (f0_lambda / f_lambda) * magnitude_scale)
    return scaled_synth_spec

def generate_photometry(synth_spec, bands, mags):
    phot_list = []
    for band, mag in zip(bands, mags):
        phot = Photometry()
        phot = phot.scale(synth_spec=synth_spec, band=band, mag=mag)
        phot_list.append(phot)
    return phot_list

def calculate_flux_for_magnitudes(synth_spec: Spectrum1D,
                                  bands: dict,
                                  mag_range: np.ndarray,
                                  verbose: bool=False) -> pd.DataFrame:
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
            #phot = Photometry()
            #phot = phot.scale(synth_spec=synth_spec, band=band, mag=mag)
            
            phot = scale_spectrum_to_magnitude(synth_spec=synth_spec, band=band, mag=mag)
            
            # find the index of the wavelength in the photometry wavelengths that is closest to the band wavelength
            # subtract the band wavelength from the photometry wavelengths, take the absolute value, and find the index of the minimum value
            band_wavelength = (bands[band]["wl_center_angstroms"])
            idx = (np.abs(phot.wavelength - band_wavelength)).argmin()
            
            # get the flux value at that index
            band_flux = phot.flux[idx]
            if verbose:
                print(f"Band: {band}, Magnitude: {mag}, Flux value at {band} band wavelength: {band_flux}")
            band_flux = band_flux.value * ((bands[band]["wl_center_um"]**2) / (const.c.to(u.micron/u.s).value))
            if verbose:
                print(f"Band: {band}, Magnitude: {mag}, Flux value at {band} band wavelength: {band_flux}")
            
            flux_df.loc[mag, band] = band_flux
    return flux_df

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
    #flux_df.to_csv("flux_values.csv")
    print(flux_df.to_string())