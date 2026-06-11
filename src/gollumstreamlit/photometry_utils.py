import numpy as np
import pandas as pd

from gollum.sonora import SonoraSpectrum
from gollum.phoenix import PHOENIXSpectrum, PHOENIXGrid
import astropy.units as u
import astropy.constants as const

from muler.utilities import photometry as Photometry

##############################
## Photometry utilities
##############################

def generate_photometry(synth_spec, bands, mags):
    phot_list = []
    for band, mag in zip(bands, mags):
        phot = Photometry()
        phot = phot.scale(synth_spec=synth_spec, band=band, mag=mag)
        phot_list.append(phot)
    return phot_list

def calculate_flux_for_magnitudes(synth_spec,
                                  bands: dict,
                                  mag_range: np.ndarray,
                                  verbose: bool=False) -> pd.DataFrame:
    """
    Calculate the flux values for a given spectrum over an array of magnitudes for each band and return it as a dataframe
    
    Parameters:
    -----------
    synth_spec: the synthetic spectrum to calculate the flux values for
    bands: a dictionary containing the information for each band, including the central wavelength in angstroms and microns indexed by the band name
    mag_range: a numpy array containing values at which to calculate the flux values for each band, in magnitudes
    verbose: a boolean indicating whether to print detailed information during the calculation (default value is False)
    Returns:
    --------
    A dataframe with the magnitudes as the index and the bands as the columns, containing the calculated flux values for each band at each magnitude
    """
    flux_df = pd.DataFrame(index=mag_range, columns=bands.keys())
    for band in bands.keys():
        for mag in mag_range:
            phot = Photometry()
            phot = phot.scale(synth_spec=synth_spec, band=band, mag=mag)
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