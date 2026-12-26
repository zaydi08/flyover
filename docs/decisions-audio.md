# Audio decisions and assumptions

## Reading the file

- **The file's own timestamps win.** Gaps are filled with silence, never closed up, and sound that starts after the
  picture keeps its offset. Sample *i* is *i / rate* seconds after the file starts.
- **Analysis runs at 4 kHz mono.** The tones that matter are below 1 kHz. Cut detection reads the file a second time
  at 16 kHz, a block at a time, because cuts show up best across a wide band.
- **ffmpeg may only open local files**, so a playlist hidden in an upload can't make the app fetch a link.
- **Metadata time and place are suggestions.** Nothing in the audio code uses them.
- The app has to bundle `ffmpeg` and `ffprobe`. `FLYOVER_FFMPEG` and `FLYOVER_FFPROBE` point to them.

## Spectrogram

- **2 s window** by default, which separates tones about 1 Hz apart. Box tracing picks its own window from how fast
  the pitch falls, between 0.5 and 3 s: too long smears a close pass, too short loses a faint one.
- **Noise level comes from medians across nearby pitches** (16 Hz by 4 s tiles), not across time. A median over time
  would erase a distant plane that holds a steady note through a short clip. The price is that mains hum stays
  visible, so steady lines are found separately and ignored by the tracer. That needs at least 2 minutes of sound.

## Box tracing

- The tracer finds the falling path least likely to be noise. **Rising pitch is not allowed**, because a passing plane
  never produces it. A plane that turns towards the listener can, and will be traced badly.
- A path must beat noise-only boxes of the same size by 5 standard deviations. Otherwise the answer is "no clear
  falling tone", with no curve.
- Points are only given where the tone is at least 8 times the noise. The error on each point is
  0.62 / (window x sqrt(SNR - 1)) Hz, with 0.62 set on simulated tuning seeds.
- One box traces one tone. Combining several harmonics of one plane is not done yet, and should help faint planes.

## Cuts

Five independent signs: jumps in the file's timestamps, digital silence, a sudden lasting change in the background,
a skip in mains hum, and a sudden change of picture. Two at the same moment, or one of the hard ones, make a cut
"likely"; a background or picture change alone is "possible".

- **An empty list means "none found", not "unedited".** Joining two similar backgrounds with no hum leaves nothing for
  these checks to see. The app has to ask the user.
- Cuts within 4 s of the start or end of the file, or of each other, can be missed.
- Thresholds were set on simulated tuning seeds, not on real edited recordings.

## Measured so far

Simulated sound only. Reproduce with `make audio-bench`.

### Box tracing (simulated, 100 passes per row)

| Tone above noise in 1 Hz | Traced | Median pitch error | Within 1 sigma | Within 2 sigma | Beyond 5 sigma | Median speed error | Median distance error | Median closest-time error |
|---|---|---|---|---|---|---|---|---|
| 0 dB | 0% | | | | | | | |
| 3 dB | 0% | | | | | | | |
| 6 dB | 0% | | | | | | | |
| 9 dB | 23% | 0.24 Hz | 57% | 88% | 1.1% | 3.8% | 10.5% | 0.29 s |
| 12 dB | 78% | 0.18 Hz | 70% | 95% | 0.3% | 1.8% | 4.4% | 0.20 s |
| 15 dB | 100% | 0.16 Hz | 79% | 98% | 0.1% | 0.6% | 1.6% | 0.07 s |
| 20 dB | 100% | 0.10 Hz | 84% | 99% | 0.0% | 0.2% | 0.5% | 0.01 s |

Boxes drawn on noise alone: 0 of 100 gave a curve.

### Cut detection (simulated backgrounds through AAC, 40 recordings per cell)

| Level change at the cut | Found, no mains hum | Found, with mains hum |
|---|---|---|
| 0 dB | 0% | 75% |
| 3 dB | 2% | 72% |
| 6 dB | 22% | 78% |
| 10 dB | 88% | 100% |

Unedited recordings: 1 false cuts in 2.7 hours.

How to read this: a level change of 0 dB means the background is equally loud on both sides of the cut. Each cut also removes 5 to
30 s. Tones below 9 dB were never traced, so faint planes that an ear might notice are lost for now. The simulated
planes hold one pure note and fly straight, which real ones do not.
