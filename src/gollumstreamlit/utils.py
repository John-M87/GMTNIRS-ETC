import numpy as np
import pandas as pd

#from gollum.sonora import SonoraSpectrum
#from gollum.phoenix import PHOENIXSpectrum, PHOENIXGrid
import astropy.units as u
import astropy.constants as const

from typing import Optional, Union

PLANK_CONST = 6.626e-27 * u.erg * u.s

#############################
## SNR Utilities
#############################

###########
## Signal calculations
###########
def calculate_signal(band_total: np.ndarray,
                    flux: np.ndarray,
                    telescope_area: np.ndarray,
                    integration_time: np.ndarray,
                    resolving_power: np.ndarray,
                    verbose=False) -> np.ndarray:
    """
    Calculate the signal for a given band over an array of flux values using the formula:
    S = 

    Parameters
    ----------
    band_total : np.ndarray
        Total throughput for the band
    flux : np.ndarray
        The flux in each band in erg/s/cm^2/Hz
    telescope_area : np.ndarray
        Area of the telescope
    integration_time : np.ndarray
        Integration time
    resolving_power : np.ndarray
        Resolution of the spectrograph
    """
    if verbose:
        #print(f"Band total: {band_total}", f"Detector total SZM: {detector_total_szm}", f"Telescope area: {A_tel}", f"Exposure time: {t}", f"Resolution: {R}", f"Magnitude: {m}", f"Flux: {flux}")
        print(f"Band total: {band_total}", f"Band flux: {flux}", f"Telescope area: {telescope_area}", f"Integration time: {integration_time}", f"Resolution: {resolving_power}")
    #S = (band_total * (detector_total_szm * 10**(-0.4 * m)) * A_tel * t) / (h * R)
    #S = (band_total * detector_total_szm * A_tel * t) / (h * R)
    #S = (band_total * flux * detector_total_szm * A_tel * t) / (h * R)
    S = (band_total * flux * telescope_area * integration_time) / (PLANK_CONST * resolving_power)
    return S

#####################
## Noise calculations
#####################
def calculate_shot_noise(signal: np.ndarray, 
                         return_squared=True) -> np.ndarray:
    """
    Calculate the shot noise for a given signal using the formula:
    N_shot = sqrt(S)

    Parameters
    ----------
    signal : np.ndarray
        The signal as an array with shape (n_mags, n_bands)
    return_squared : bool, optional
        Whether to return the squared shot noise (default value is True)
    """
    if return_squared:
        return signal
    N_shot = np.sqrt(signal)
    return N_shot

def calculate_blackbody(wavelength: u.Quantity,
                        telescope_temp: u.Quantity,
                        verbose: bool = False) -> u.Quantity:
    """
    Calculate the blackbody radiation for a given wavelength and telescope temperature using the Planck function.

    Parameters
    ----------
    wavelength : u.Quantity
        The wavelength in angstroms
    telescope_temp : u.Quantity
        The temperature of the telescope in Kelvin
    verbose : bool, optional
        Whether to print the calculated blackbody radiation (default is False)
    
    Returns
    -------
    B_nu : u.Quantity
        The Planck function B_nu(T) at the given wavelength and telescope temperature in erg/s/cm^2/Hz/sr
    """
    # Calculate the Planck function B_nu(T) at the given wavelength and telescope temperature
    # B_nu(T) = (2 h nu^3 / c^2) / (exp(h nu / k T) - 1), with nu = c / wavelength
    B_nu = (2 * PLANK_CONST * (const.c.cgs / wavelength)**3 / const.c.cgs**2) / (np.exp((PLANK_CONST * const.c.cgs) / (wavelength * const.k_B.cgs * telescope_temp)) - 1)
    
    if verbose:
        print(f"Planck function B_nu(T) at wavelength {wavelength} and telescope temperature {telescope_temp}: {B_nu}")

    return B_nu

def calculate_background_noise(wavelength,
                               telescope_temp,
                               band_total,
                               integration_time,
                               num_pix,
                               emissivity,
                               resolving_power,
                               etendue,
                               telescope_area,
                               return_squared=True):
    """
    Calculate the background noise for a given band using the formula:
    N_{background} = \sqrt{S_{background}} = \sqrt{\frac{B_{\nu}(T) \times A_{tel} \times \Omega \times t \times \epsilon \times \eta \times n_{pix}}{h \times R}}

    Parameters:
    wavelength: the wavelength of the band in angstroms
    telescope_temp: the temperature of the telescope in Kelvin
    band_total: total throughput for the band
    etendue: the etendue of the system
    integration_time: integration time
    num_pix: number of pixels
    emissivity: emissivity of the telescope
    resolving_power: resolution of the spectrograph
    """
    # Calculate the Planck function B_nu(T) at the given wavelength and telescope temperature
    B_nu = calculate_blackbody(wavelength, telescope_temp)

    # Calculate the background signal S_background using the formula:
    # S_{background} = \frac{B_{\nu}(T) \times A_{tel} \times \Omega \times t \times \epsilon \times \eta \times n_{pix}}{h \times R}
    # etendue == A_tel * Omega already, so do NOT multiply by telescope_area again.
    #S_background = (B_nu * TELESCOPE_AREA * etendue * t * emissivity * detector_total_szm * npix) / (h * R)
    S_background = (B_nu * etendue * integration_time * emissivity * band_total * num_pix) / (PLANK_CONST * resolving_power)

    # Reduce to a dimensionless photon/electron count. B_nu carries the wavelength in
    # angstroms while the etendue is in cm^2, so astropy keeps mixed length units
    # (cm^3 sr / Angstrom^3); without this conversion the raw .value is wrong by ~1e24
    # and the solid-angle (sr -> rad^2) is not reduced either.
    S_background = S_background.to(u.dimensionless_unscaled, equivalencies=u.dimensionless_angles())

    if return_squared:
        return S_background
    
    # Calculate the background noise N_background as the square root of S_background
    N_background = np.sqrt(S_background)
    
    return N_background

def calculate_read_noise(num_exposures, num_pix, read_noise_per_pixel_per_exposure = 5, return_squared=True):
    """
    Calculate the read noise for a given band using the formula:
    N_{read} = \sqrt{n_{pix} \times read\_noise\_per\_pixel^2}

    Parameters
    ----------
    num_exposures : int
        The number of exposures
    num_pix : int
        The number of pixels
    read_noise_per_pixel_per_exposure : float, optional
        The read noise per pixel per exposure in electrons (default value is 5)
    return_squared : bool, optional
        Whether to return the squared read noise (default value is True)
    """
    S_read = num_exposures * num_pix * read_noise_per_pixel_per_exposure**2
    
    if return_squared:
        return S_read
    
    N_read = np.sqrt(S_read)
    
    return N_read

def calculate_dark_current_noise(dark_current, integration_time, num_pix, return_squared=True):
    """
    Calculate the dark current noise for a given band using the formula:
    N_{dark} = \sqrt{S_{dark}} = \sqrt{dark\_current \times integration\_time \times num\_pix}

    Parameters
    ----------
    dark_current : float
        The dark current in electrons per pixel per second
    integration_time : float
        Integration time in seconds
    num_pix : int
        Number of pixels
    return_squared : bool, optional
        Whether to return the squared dark current noise (default value is True)
    """
    S_dark = dark_current * integration_time * num_pix
    
    if return_squared:
        return S_dark
    
    N_dark = np.sqrt(S_dark)
    
    return N_dark

def calculate_total_noise(band_info_dict: dict,
                          num_pixels: int,
                          magnitude_array: np.ndarray,
                          flux: Union[np.ndarray, pd.DataFrame],
                          telescope_area: float,
                          integration_time: float,
                          telescope_temp: float,
                          etendue: float,
                          exposure_time: float,
                          band: Union[str, list[str]] = "all",
                          num_exposures: int = 1,
                          dark_current: float = 0.02,
                          read_noise_per_pixel_per_exposure: float = 5,
                          signal: Optional[np.ndarray] = None,
                          return_dataframe: bool = True) -> pd.DataFrame:
    """
    Calculate the total noise for a given band

    Parameters
    -----------
    band_info_dict : dict
        A dictionary containing the information for each band
    num_pixels : int
        The number of pixels in the band
    magnitude_array : np.ndarray
        A numpy array containing the magnitudes of the source in each band
    flux : Union[np.ndarray, pd.DataFrame]
        The flux in each band in erg/s/cm^2/Hz
    telescope_area : float
        The area of the telescope in cm^2
    integration_time : float
        The total integration time in seconds
    telescope_temp : float
        The temperature of the telescope in Kelvin
    exposure_time : float
        The exposure time in seconds
    band : Union[str, list[str]]
        The band for which to calculate the noise, when set to "all" returns the noise for all bands as a dictionary (default value is "all")
    num_exposures : int, optional
        The number of exposures (default value is 1)
    dark_current : float, optional
        The dark current in electrons per pixel per second (default value is 0.02)
    read_noise_per_pixel_per_exposure : float, optional
        The read noise per pixel per exposure in electrons (default value is 5)
    signal : Optional[np.ndarray], optional
        The signal calculated from the calculate_signal function (default value is None)
    return_dataframe : bool, optional
        Whether to return the result as a pandas DataFrame or as a numpy array (default value is True)
    
    Returns
    --------
    N: a dataframe with the bands as columns and the magnitudes as the index, containing the total noise for each band at each magnitude.
    If band is set to a specific band, returns a dataframe with only that band as the column.
    """
    bands_to_calc = list(band_info_dict.keys()) if band == "all" else ([band] if isinstance(band, str) else list(band))

    # Unpack band-dependent parameters as 1D arrays - shape (n_bands,)
    band_totals = np.array([band_info_dict[b]["total_band_throughput"] for b in bands_to_calc])
    resolving_powers = np.array([band_info_dict[b]["R"] for b in bands_to_calc])
    wavelengths = u.Quantity([band_info_dict[b]["wl_center_angstroms"] for b in bands_to_calc])
    emissivities = np.array([band_info_dict[b]["emissivity"] for b in bands_to_calc])

    # flux_arr shape: (n_mags, n_bands) - vectorized over both magnitudes and bands
    flux_arr = flux[bands_to_calc].values.astype(float) if isinstance(flux, pd.DataFrame) else np.asarray(flux, dtype=float)

    # read and dark current noise are magnitude- and band-independent - compute once
    read_noise = calculate_read_noise(
        num_exposures=num_exposures,
        num_pix=num_pixels,
        read_noise_per_pixel_per_exposure=read_noise_per_pixel_per_exposure,
    )
    dark_current_noise = calculate_dark_current_noise(
        dark_current=dark_current,
        integration_time=integration_time,
        num_pix=num_pixels,
    )

    # signal: (n_mags, n_bands) via broadcasting flux (n_mags, n_bands) with band params (n_bands,)
    if signal is None:
        signal = calculate_signal(
            band_total=band_totals,
            flux=flux_arr,
            telescope_area=telescope_area,
            integration_time=integration_time,
            resolving_power=resolving_powers,
        )

    # background noise: (n_bands,) - broadcasts over magnitudes axis
    background_noise = calculate_background_noise(
        wavelength=wavelengths,
        telescope_temp=telescope_temp,
        band_total=band_totals,
        integration_time=integration_time,
        num_pix=num_pixels,
        emissivity=emissivities,
        resolving_power=resolving_powers,
        etendue=etendue,
        telescope_area=telescope_area,
    )

    noise_arr = np.sqrt(
        calculate_shot_noise(signal).value
        + background_noise.value
        + read_noise
        + dark_current_noise.value
    )

    if return_dataframe:
        return pd.DataFrame(noise_arr, index=magnitude_array, columns=bands_to_calc)
    else:
        return noise_arr

def calculate_SNR(signal: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """
    Calculate the signal-to-noise ratio (SNR) using the formula:
    SNR = S / N

    Parameters
    ----------
    signal : np.ndarray
        The signal as an array with shape (n_mags, n_bands)
    noise : np.ndarray
        The noise as an array with shape (n_mags, n_bands)
    
    Returns
    -------
    np.ndarray
        The signal-to-noise ratio as an array with shape (n_mags, n_bands)
    """
    SNR = signal / noise
    return SNR

if __name__ == "__main__":
    # Example usage
    J_UM = 1.23
    H_UM = 1.63
    K_UM = 2.20
    BAND_UM = {"J": J_UM, "H": H_UM, "K": K_UM}
    BAND_MAG = 14.0

    BAND_INFO_DICT = {
        "J": {"wl_center_angstroms": BAND_UM["J"]*1e4 * u.angstrom, "color": "purple", "wl_center_um": BAND_UM["J"], "R": 65000, "mag": BAND_MAG, "emissivity": 0.27, "SZM": 1.63e-20 * u.erg / (u.s *u.Hz * u.cm**2)}, # convert to erg/s*cm^2*Hz
        "H": {"wl_center_angstroms": BAND_UM["H"]*1e4 * u.angstrom, "color": "blue", "wl_center_um": BAND_UM["H"], "R": 65000, "mag": BAND_MAG, "emissivity": 0.27, "SZM": 1.05e-20 * u.erg / (u.s *u.Hz * u.cm**2)},
        "K": {"wl_center_angstroms": BAND_UM["K"]*1e4 * u.angstrom, "color": "green", "wl_center_um": BAND_UM["K"], "R": 65000, "mag": BAND_MAG, "emissivity": 0.27, "SZM": 6.67e-21 * u.erg / (u.s *u.Hz * u.cm**2)},
    }
    
    from gollumstreamlit.throughput import load_throughput_data, format_throughput_data, get_throughput_per_band
    throughput_data_df = load_throughput_data("/Users/johnny/Documents/GitHub/UTREU/Gollum-streamlit/data/throughput_sheets/GMTNIRS/GMTNIRS_Throughput.csv")
    throughput_data_df_formatted = format_throughput_data(throughput_data_df, bands=list(BAND_INFO_DICT.keys()))
    total_throughput = get_throughput_per_band(throughput_data_df_formatted, bands=list(BAND_INFO_DICT.keys()))
    for band in BAND_INFO_DICT.keys():
        BAND_INFO_DICT[band]["total_band_throughput"] = total_throughput.loc["total_band_throughput", band]
    
    #print(BAND_INFO_DICT)

    band = ["J", "H"]
    num_pixels = 100
    #magnitude = 14
    magnitude_array = np.arange(15, 20, 1)
    
    #flux = 1e-29 * u.erg / (u.s * u.cm**2 * u.Hz) # Example flux value in erg/s/cm^2/Hz
    from gollumstreamlit.photometry_utils import calculate_flux_for_magnitudes, get_test_spectrum
    synth_spec = get_test_spectrum()
    flux = calculate_flux_for_magnitudes(synth_spec, BAND_INFO_DICT, magnitude_array)
    #print(flux.to_string())
    
    TELESCOPE_TEMP = 275 * u.K # K 
    TELESCOPE_AREA = 3680000 * u.cm**2 # cm^2
    AOMEGA = 4.15e-08 * u.sr * u.cm**2 # The etendue, the product of the telescope area and the solid angle of a single pixel.

    exposure_time = 300 * u.s # 5 minute exposure time
    num_exposures = 3600/exposure_time.value # number of exposures in 1 hour
    integration_time = exposure_time * num_exposures

    read_noise_per_pixel_per_exposure = 5 # electrons per pixel per exposure
    dark_current = 0.02 # electrons/s

    total_noise = calculate_total_noise(
        band_info_dict=BAND_INFO_DICT,
        num_pixels=num_pixels,
        magnitude_array=magnitude_array,
        flux=flux,
        telescope_area=TELESCOPE_AREA,
        integration_time=integration_time,
        telescope_temp=TELESCOPE_TEMP,
        exposure_time=exposure_time,
        etendue=AOMEGA,
        band=band,
        num_exposures=num_exposures,
        dark_current=dark_current,
        read_noise_per_pixel_per_exposure=read_noise_per_pixel_per_exposure
    )

    print(f"Total noise for band {band}:\n{total_noise.to_string()}")