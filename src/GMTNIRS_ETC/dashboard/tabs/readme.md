## Readme
This ETC (Exposure Time Calculator) allows you to simulate the expected signal, noise, and SNR for a given astronomical observation setup.
- **SNR Tab:** Displays the signal-to-noise ratio across the wavelength range.
- **SNR vs Mag Tab:** Displays the per-band signal-to-noise ratio as a function of magnitude.
- **Spectrum Tab:** Displays the synthetic spectrum based on the selected model and parameters. Toggle 'Show wavelengths between bands' to restrict the plot to the selected instrument bands.
- **Signal Tab:** Shows the expected signal in electrons as a function of wavelength.
- **Noise Tab:** Shows the total noise, including read noise, dark current, and background noise.
- **Telluric Tab:** Displays the PSG atmospheric transmittance model (enable 'Apply PSG telluric model' in the ETC controls). Toggle 'Show wavelengths between bands' to also query the gaps between bands.
- **Slit Throughput Tab:** Displays the wavelength-dependent slit throughput model (diffraction + seeing for natural-seeing instruments; diffraction x Strehl for AO-fed instruments) applied in place of the static 'Slit' row of the throughput sheet.
- **Readme Tab:** Provides this information.

Each plot tab has a 'Download ... CSV' button that exports the plotted data
(e.g. predicted flux, signal, noise components, SNR) as a CSV table.
