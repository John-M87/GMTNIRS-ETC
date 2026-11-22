"""Wavelength-dependent slit throughput (slit loss) calculations.

Two modes are supported, selected per instrument via the ``slit_info`` block of
the instrumental-config JSON:

- ``"seeing"`` (e.g. MagNIFIES on Magellan): the stellar image size is the
  quadrature sum of the atmospheric seeing (Kolmogorov, ``theta ~ lambda^-0.2``)
  and the telescope diffraction limit.
- ``"diffraction"`` (e.g. AO-fed GMTNIRS on GMT): the image size is the
  diffraction limit alone, and the transmission is further multiplied by the
  Strehl ratio from the Marechal approximation, ``S = exp(-(2 pi sigma / lambda)^2)``.

The transmitted fraction through a slit of full width ``theta_slit`` is
    T(lambda) = 1 - exp(-(theta_slit / theta_tot(lambda))^2)

so that a slit much wider than the image transmits ~everything and a narrow slit transmits ~nothing.
"""

import numpy as np

RAD_TO_ARCSEC = 206264.806


def calculate_seeing(wl_um, seeing_ref_arcsec, ref_wl_um=0.5):
    """Seeing FWHM (arcsec) at ``wl_um``, scaled from a reference wavelength.

    Kolmogorov turbulence: theta(lambda) = theta_0 * (lambda / lambda_0)^-0.2.
    """
    wl_um = np.asarray(wl_um, dtype=float)
    return seeing_ref_arcsec * (wl_um / ref_wl_um) ** -0.2


def calculate_diffraction_limit(wl_um, telescope_diameter_m):
    """Diffraction limit theta ~ lambda / D in arcsec at ``wl_um`` (microns)."""
    wl_um = np.asarray(wl_um, dtype=float)
    return (wl_um * 1e-6 / telescope_diameter_m) * RAD_TO_ARCSEC


def calculate_strehl(wl_um, wavefront_error_nm):
    """Strehl ratio from the Marechal approximation, S = exp(-(2 pi sigma / lambda)^2)."""
    wl_um = np.asarray(wl_um, dtype=float)
    sigma_um = wavefront_error_nm * 1e-3
    return np.exp(-((2.0 * np.pi * sigma_um / wl_um) ** 2))


def calculate_slit_throughput(
    wl_um,
    slit_width_arcsec,
    telescope_diameter_m,
    mode="seeing",
    seeing_ref_arcsec=0.7,
    seeing_ref_wl_um=0.5,
    wavefront_error_nm=185.0,
):
    """Wavelength-dependent slit throughput and its components.

    Parameters
    ----------
    wl_um : array-like
        Wavelengths in microns.
    slit_width_arcsec : float
        Full slit width in arcsec.
    telescope_diameter_m : float
        Telescope aperture diameter in meters (sets the diffraction limit).
    mode : str
        ``"seeing"`` for natural-seeing instruments (image = seeing (+) diffraction)
        or ``"diffraction"`` for AO-fed instruments (image = diffraction only,
        transmission multiplied by the Strehl ratio).
    seeing_ref_arcsec, seeing_ref_wl_um : float
        Seeing FWHM at the reference wavelength (only used in ``"seeing"`` mode).
    wavefront_error_nm : float
        AO residual wavefront error RMS (only used in ``"diffraction"`` mode).

    Returns
    -------
    dict with keys:
        ``"throughput"``   - total slit throughput T(lambda) (times Strehl in AO mode)
        ``"slit_transmission"`` - 1 - exp(-(theta_slit/theta_tot)^2) alone
        ``"theta_diff_arcsec"`` - diffraction limit (arcsec)
        ``"theta_seeing_arcsec"`` - seeing FWHM (arcsec; None in diffraction mode)
        ``"theta_tot_arcsec"`` - total image width (arcsec)
        ``"strehl"``       - Strehl ratio (None in seeing mode)
    """
    wl_um = np.asarray(wl_um, dtype=float)
    theta_diff = calculate_diffraction_limit(wl_um, telescope_diameter_m)

    theta_seeing = None
    strehl = None
    if mode == "seeing":
        theta_seeing = calculate_seeing(wl_um, seeing_ref_arcsec, seeing_ref_wl_um)
        theta_tot = np.sqrt(theta_seeing**2 + theta_diff**2)
    elif mode == "diffraction":
        theta_tot = theta_diff
        strehl = calculate_strehl(wl_um, wavefront_error_nm)
    else:
        raise ValueError(f"Unknown slit-throughput mode '{mode}'; use 'seeing' or 'diffraction'.")

    slit_transmission = 1.0 - np.exp(-((slit_width_arcsec / theta_tot) ** 2))
    throughput = slit_transmission if strehl is None else slit_transmission * strehl

    return {
        "throughput": throughput,
        "slit_transmission": slit_transmission,
        "theta_diff_arcsec": theta_diff,
        "theta_seeing_arcsec": theta_seeing,
        "theta_tot_arcsec": theta_tot,
        "strehl": strehl,
    }


if __name__ == "__main__":
    # GMTNIRS (AO-fed, GMT 25.4 m, 60 mas slit, sigma = 185 nm): the mentor's
    # numbers are ~30% throughput at 1.08 um and ~80% at 5.4 um.
    wl = np.array([1.08, 5.4])
    result = calculate_slit_throughput(
        wl,
        slit_width_arcsec=0.060,
        telescope_diameter_m=25.4,
        mode="diffraction",
        wavefront_error_nm=185.0,
    )
    print("GMTNIRS  wl (um):", wl)
    print("  diffraction limit (mas):", result["theta_diff_arcsec"] * 1e3)
    print("  strehl:", result["strehl"])
    print("  slit transmission:", result["slit_transmission"])
    print("  total throughput:", result["throughput"])
    assert 0.25 < result["throughput"][0] < 0.35, "short-wavelength throughput should be ~30%"
    assert 0.75 < result["throughput"][1] < 0.85, "long-wavelength throughput should be ~80%"

    # MagNIFIES (natural seeing, Magellan 6.5 m, 0.35" slit, 0.7" seeing @ 0.5 um).
    wl = np.linspace(1.075, 5.4, 5)
    result = calculate_slit_throughput(
        wl,
        slit_width_arcsec=0.35,
        telescope_diameter_m=6.5,
        mode="seeing",
        seeing_ref_arcsec=0.7,
        seeing_ref_wl_um=0.5,
    )
    print("MagNIFIES  wl (um):", wl)
    print("  seeing (arcsec):", result["theta_seeing_arcsec"])
    print("  total image width (arcsec):", result["theta_tot_arcsec"])
    print("  total throughput:", result["throughput"])
    print("All checks passed.")
