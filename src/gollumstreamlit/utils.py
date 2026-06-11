import numpy as np
import pandas as pd

#from gollum.sonora import SonoraSpectrum
#from gollum.phoenix import PHOENIXSpectrum, PHOENIXGrid
import astropy.units as u
import astropy.constants as const

PLANK_CONST = 6.626e-27 * u.erg * u.s

#############################
## SNR Utilities
#############################

###########
## Signal calculations
###########
def calculate_signal(band_total, flux, A_tel, t, R, m, verbose=False):
    """
    Calculate the signal for a given band using the formula:
    S = (band_total * (detector_total_szm * 10**(-0.4 * m)) * A_tel * t) / (h * R)

    Parameters:
    band_total: total throughput for the band
    detector_total_szm: total throughput at the detector for the band
    A_tel: area of the telescope
    t: exposure time
    R: resolution of the spectrograph
    m: magnitude of the source in the band
    h: Planck's constant in erg*s (default value is 6.626e-27)
    """
    if verbose:
        #print(f"Band total: {band_total}", f"Detector total SZM: {detector_total_szm}", f"Telescope area: {A_tel}", f"Exposure time: {t}", f"Resolution: {R}", f"Magnitude: {m}", f"Flux: {flux}")
        print(f"Band total: {band_total}", f"Band flux: {flux}", f"Telescope area: {A_tel}", f"Exposure time: {t}", f"Resolution: {R}", f"Magnitude: {m}")
    #S = (band_total * (detector_total_szm * 10**(-0.4 * m)) * A_tel * t) / (h * R)
    #S = (band_total * detector_total_szm * A_tel * t) / (h * R)
    #S = (band_total * flux * detector_total_szm * A_tel * t) / (h * R)
    S = (band_total * flux * A_tel * t) / (PLANK_CONST * R)
    return S

#####################
## Noise calculations
#####################
def calculate_shot_noise(signal: np.ndarray, return_squared=True) -> np.ndarray:
    """
    Calculate the shot noise for a given signal using the formula:
    N_shot = sqrt(S)

    Parameters:
    signal: the signal calculated from the calculate_signal function
    """
    if return_squared:
        return signal
    N_shot = np.sqrt(signal)
    return N_shot

def calculate_blackbody(wavelength, telescope_temp, verbose=False):
    """
    Calculate the blackbody radiation for a given wavelength and telescope temperature using the Planck function.

    Parameters:
    wavelength: the wavelength in cm
    telescope_temp: the temperature of the telescope in Kelvin
    verbose: whether to print the calculated blackbody radiation (default is False)
    Returns:
    B_nu: the Planck function B_nu(T) at the given wavelength and telescope temperature in erg/s/cm^2/Hz/sr
    """
    # Calculate the Planck function B_nu(T) at the given wavelength and telescope temperature
    B_nu = (2 * PLANK_CONST * (const.c.cgs / wavelength)**3) / (np.exp((PLANK_CONST * const.c.cgs) / (wavelength * const.k_B.cgs * telescope_temp) - 1))
    
    if verbose:
        print(f"Planck function B_nu(T) at wavelength {wavelength} and telescope temperature {telescope_temp}: {B_nu}")

    return B_nu

def calculate_background_noise(wavelength,
                               telescope_temp,
                               band_total,
                               t,
                               num_pix,
                               emissivity,
                               R,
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
    t: exposure time
    num_pix: number of pixels
    emissivity: emissivity of the telescope
    R: resolution of the spectrograph
    h: Planck's constant in erg*s (default value is 6.626e-27)
    """
    # Calculate the Planck function B_nu(T) at the given wavelength and telescope temperature
    B_nu = calculate_blackbody(wavelength, telescope_temp)

    # Calculate the background signal S_background using the formula:
    # S_{background} = \frac{B_{\nu}(T) \times A_{tel} \times \Omega \times t \times \epsilon \times \eta \times n_{pix}}{h \times R}
    #S_background = (B_nu * TELESCOPE_AREA * etendue * t * emissivity * detector_total_szm * npix) / (h * R)
    S_background = (B_nu * telescope_area * etendue * t * emissivity * band_total * num_pix) / (PLANK_CONST * R)
    
    if return_squared:
        return S_background
    
    # Calculate the background noise N_background as the square root of S_background
    N_background = np.sqrt(S_background)
    
    return N_background

def calculate_read_noise(num_exposures, num_pix, read_noise_per_pixel_per_exposure = 5, return_squared=True):
    """
    Calculate the read noise for a given band using the formula:
    N_{read} = \sqrt{n_{pix} \times read\_noise\_per\_pixel^2}

    Parameters:
    num_exposures: the number of exposures
    num_pix: the number of pixels
    read_noise_per_pixel_per_exposure: the read noise per pixel per exposure in electrons (default value is 5)
    return_squared: whether to return the squared read noise (default value is True)
    """
    S_read = num_exposures * num_pix * read_noise_per_pixel_per_exposure**2
    
    if return_squared:
        return S_read
    
    N_read = np.sqrt(S_read)
    
    return N_read

def calculate_dark_current_noise(dark_current, t, num_pix, return_squared=True):
    """
    Calculate the dark current noise for a given band using the formula:
    N_{dark} = \sqrt{S_{dark}} = \sqrt{dark\_current \times t \times num\_pix}

    Parameters:
    dark_current: the dark current in electrons per pixel per second
    t: exposure time
    num_pix: number of pixels
    """
    S_dark = dark_current * t * num_pix
    
    if return_squared:
        return S_dark
    
    N_dark = np.sqrt(S_dark)
    
    return N_dark

def calculate_total_noise(band_info_dict,
                          num_pixels,
                          magnitude,
                          flux,
                          telescope_area,
                          integration_time,
                          telescope_temp,
                          band="all",
                          num_exposures=1,
                          dark_current=0.02,
                          read_noise_per_pixel_per_exposure=5):
    """
    Calculate the total noise for a given band

    Parameters:
    -----------
    band_info_dict: a dictionary containing the information for each band
    num_pixels: the number of pixels in the band
    magnitude: the magnitude of the source in the band
    flux: the flux in each band in erg/s/cm^2/Hz
    telescope_area: the area of the telescope in cm^2
    integration_time: the total integration time in seconds
    telescope_temp: the temperature of the telescope in Kelvin
    band: the band for which to calculate the noise, when set to "all" returns the noise for all bands as a dictionary (default value is "all")
    num_exposures: the number of exposures (default value is 1)
    dark_current: the dark current in electrons per pixel per second (default value is 0.02)
    read_noise_per_pixel_per_exposure: the read noise per pixel per exposure in electrons (default value is 5)
    
    Returns:
    -----------
    N: the total noise for the given band or a dictionary of total noise for all bands if band is set to "all"
    """
    print(f"1) : {band_info_dict[band]['total_band_throughput']}")
    print(f"2) : {flux}")
    print(f"3) : {telescope_area}")
    print(f"4) : {integration_time}")
    print(f"5) : {band_info_dict[band]['R']}")
    print(f"6) : {magnitude}")
    signal = calculate_signal(
        band_total=band_info_dict[band]["total_band_throughput"],
        flux=flux,
        A_tel=telescope_area,
        t=integration_time,
        R=band_info_dict[band]["R"],
        m=magnitude
    )
    print(f"Signal type for band {band}: {type(signal)}")
    print(f"Signal for band {band}: {signal}")
    background_noise = calculate_background_noise(
        wavelength=band_info_dict[band]["wl_center_angstroms"],
        telescope_temp=telescope_temp,
        band_total=band_info_dict[band]["total_band_throughput"],
        t=integration_time,
        num_pix=num_pixels,
        emissivity=band_info_dict[band]["emissivity"],
        R=band_info_dict[band]["R"],
        etendue=AOMEGA,
        telescope_area=telescope_area,
    )
    read_noise = calculate_read_noise(
        num_exposures=num_exposures,
        num_pix=num_pixels,
        read_noise_per_pixel_per_exposure=read_noise_per_pixel_per_exposure,  # Default value
    )
    dark_current = calculate_dark_current_noise(
        dark_current=dark_current, # electrons/s
        t=integration_time,
        num_pix=num_pixels
    )

    N = np.sqrt(calculate_shot_noise(signal).value + background_noise.value + read_noise + dark_current.value)
    return N

def calculate_SNR(signal, noise):
    """
    Calculate the signal-to-noise ratio (SNR) using the formula:
    SNR = S / N

    Parameters:
    signal: the signal calculated from the calculate_signal function
    noise: the noise calculated from the calculate_noise function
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

    band = "J"
    num_pixels = 100
    magnitude = 14
    
    #flux = 1e-29 * u.erg / (u.s * u.cm**2 * u.Hz) # Example flux value in erg/s/cm^2/Hz
    from gollumstreamlit.photometry_utils import calculate_flux_for_magnitudes, get_test_spectrum
    synth_spec = get_test_spectrum()
    flux = calculate_flux_for_magnitudes(synth_spec, BAND_INFO_DICT, np.array([magnitude]))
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
        magnitude=magnitude,
        flux=flux.loc[magnitude, band],
        telescope_area=TELESCOPE_AREA,
        integration_time=integration_time,
        telescope_temp=TELESCOPE_TEMP,
        band=band,
        num_exposures=num_exposures,
        dark_current=dark_current,
        read_noise_per_pixel_per_exposure=read_noise_per_pixel_per_exposure
    )

    print(f"Total noise for band {band}: {total_noise}")