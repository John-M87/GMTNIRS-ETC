## Readme
This ETC (Exposure Time Calculator) allows you to simulate the expected signal, noise, and SNR for a given astronomical observation setup.

The page has two columns. Every input that changes the calculation is in the input panel on the left, in five tabs: **Target** (model, magnitude and reference band, post-processing, additional components), **Instrument** (instrument and bands), **Observation** (calculation direction and exposure), **Conditions** (PSG telluric model, slit throughput) and **Advanced** (telescope & detector, wavelength grid, Model-tab display range). The results column on the right holds the run summary and the plot tabs; display options such as log scale live in each plot tab.

The **Calculate** switch in the Observation tab picks the direction of the calculation:
- **SNR for a given time:** set the exposure time, the total time and a magnitude range; the ETC gives the SNR.
- **Time for a target SNR:** set the target SNR, the band where it must be reached, the exposure time and a single magnitude; the ETC solves for the total time (whole exposures, rounded up) and every tab shows the result at that time. The bands are observed simultaneously, so the solved time applies to all of them. At a fixed exposure time every noise term grows linearly with the total time, so the SNR grows as the square root of the total time; this is what makes the solve exact. Per-band exposures are not used in this mode.

Inputs hidden by one mode keep their values when you switch back.

Above the plot tabs, a summary line lists the run settings (instrument, model, magnitude, exposure, and which telluric and slit models were used), followed by one card per band with the median SNR per resolution element in that band. In the time mode the summary starts with the solved time, and each card also shows the time its own band would need to reach the target. When a magnitude range is swept, a slider picks the magnitude the cards show.

Each card also shows **the noise regime:** the noise term with the largest share of the noise variance in the band (source, background, read noise or dark current). It depends on the magnitude and exposure time, not on the total time.

- **SNR Tab:** Displays the signal-to-noise ratio across the wavelength range.
- **SNR vs Mag Tab:** Displays the per-band signal-to-noise ratio as a function of magnitude.
- **Spectrum Tab:** Displays the synthetic spectrum based on the selected model and parameters. Toggle 'Show wavelengths between bands' to restrict the plot to the selected instrument bands.
- **Signal Tab:** Shows the expected signal in electrons as a function of wavelength.
- **Noise Tab:** Shows the total noise, including read noise, dark current, and background noise.
- **Telluric Tab:** Displays the PSG atmospheric transmittance model (enable 'Apply PSG telluric model' in the Conditions input tab or in this tab). Check 'Show wavelengths between bands' in the Conditions input tab's PSG telluric parameters to also query the gaps between bands.
- **Slit Throughput Tab:** Displays the wavelength-dependent slit throughput model (diffraction + seeing for natural-seeing instruments; diffraction x Strehl for AO-fed instruments) applied in place of the static 'Slit' row of the throughput sheet.
- **Readme Tab:** Provides this information.

Each plot tab has a 'Download ... CSV' button that exports the plotted data
(e.g. predicted flux, signal, noise components, SNR) as a CSV table.
