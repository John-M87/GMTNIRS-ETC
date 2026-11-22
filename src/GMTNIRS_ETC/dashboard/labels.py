"""User-facing strings shared across the dashboard: picker labels, help texts and messages."""

# (label, help) per model-picker widget. The base model uses the descriptive set;
# the additional components use the compact one (their inputs sit several to a row).
FULL_PICKER_LABELS = {
    "model": ("Model grid", "Choose which synthetic spectral grid to load, or upload your own CSV."),
    "teff": ("Teff (K) - Effective Temperature", "Effective temperature. Must be a point on the selected model grid."),
    "logg": ("log g - Surface Gravity", "Surface gravity. Must be a point on the selected model grid."),
    "z": ("Metallicity [M/H]", "Metallicity. Must be a point on the selected model grid."),
    "vsini": ("v sin i (km/s) - Rotational Broadening", "Rotationally broaden the spectrum. Set to 0 to skip."),
    "u1": ("Limb-darkening u\u2081", "Linear limb-darkening coefficient for rotational broadening kernel."),
    "u2": ("Limb-darkening u\u2082", "Quadratic limb-darkening coefficient for rotational broadening kernel."),
    "rv": ("Radial Velocity (km/s)", "Doppler-shift the spectrum by this radial velocity."),
}
COMPACT_PICKER_LABELS = {
    "model": ("Model grid", None),
    "teff": ("Teff (K)", None),
    "logg": ("log g", None),
    "z": ("[M/H]", None),
    "vsini": ("v sin i (km/s)", None),
    "u1": ("u\u2081", None),
    "u2": ("u\u2082", None),
    "rv": ("RV (km/s)", None),
}

CUSTOM_CSV_HELP = (
    "CSV with two numeric columns: wavelength and flux (f_\u03bb in erg/s/cm\u00b2/\u00c5). "
    "A header row is optional and lines starting with '#' are ignored. "
    "Matches the format of the 'Download spectrum CSV' export."
)

# ---------------------------------------------------------------------------
# Page-level messages (shown between the control panels and the tabs)
# ---------------------------------------------------------------------------
MSG_WL_RANGE_INVALID = "Min wavelength must be less than Max wavelength."
MSG_UPLOAD_BASE_CSV = "Upload a custom model CSV under Target in the sidebar to continue."
MSG_LOAD_FAILED = "Could not load spectrum: {exc}"
MSG_EMPTY_SPECTRUM = (
    "The model returned an empty spectrum for the selected wavelength range ({wl_lo}-{wl_hi} \u00c5). "
    "Try widening the range or choosing a different Teff."
)
MSG_COMPOSITE_FAILED = "Could not build composite spectrum: {exc}. Showing the base model only."
MSG_ANCHOR_COVERAGE = (
    "{label} covers {wl_min:.0f}-{wl_max:.0f} \u00c5 but the {anchor_band} magnitude reference band spans "
    "{band_lo:.0f}-{band_hi:.0f} \u00c5. Magnitude anchoring (composite spectra and the ETC) may fail or give unreliable results."
)

# ---------------------------------------------------------------------------
# Panel messages
# ---------------------------------------------------------------------------
MSG_INSTRUMENT_CONFIG_FAILED = "Could not load configuration for {instrument}: {exc}"
MSG_COMPONENTS_WITHOUT_CSV = "Ignoring component(s) without an uploaded CSV: {ids}"

# ---------------------------------------------------------------------------
# Tab messages
# ---------------------------------------------------------------------------
MSG_ETC_FAILED = "Could not compute ETC quantities: {exc}"
MSG_ETC_UNEXPECTED = "Unexpected error while computing ETC quantities (details below)."
MSG_TELLURIC_MISSING = "Enable 'Apply PSG telluric model' (sidebar, under Conditions) to query and display the telluric transmittance (requires a running PSG container)."
MSG_SLIT_MISSING = (
    "Wavelength-dependent slit throughput is disabled (or this instrument "
    "has no 'slit_info' config); the static 'Slit' row from the throughput "
    "sheet is being used. Enable it in 'Slit throughput' under Conditions in the sidebar."
)
