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
- **Tuned on real street recordings.** The first version, tuned on simulated sound, gave 81 false cuts in 6 real hours.
  Most came from the mains hum check: a real grid's frequency drifts, which turns the wave smoothly. The check now
  needs a sudden turn at steady loudness. The background check now needs an 8 dB change instead of 6.5.
- **A steady tone near a mains pitch isn't always mains.** In an unedited-looking video from Washington, DC, a tone at 240.38 Hz
  skipped, and the reported cut made the app drop a real helicopter. Mains holds its pitch closer than that, so tones
  more than 0.07 Hz off (per 50 or 60 Hz) no longer count. With that, 14 unedited hours still gave no false hum cut, and
  the same 10 of 168 artificial cuts set off the hum check as before.
- **Most cuts are missed.** Quiet joins within one place look like ordinary sound. The user's answer to "is this
  recording unedited?" matters more than this check.

## Measured so far

Simulated and real results are kept apart.

## Simulated sound

Reproduce with `make audio-bench`.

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

### Cut detection (simulated backgrounds through AAC, 25 recordings per cell)

| Level change at the cut | Found, no mains hum | Found, with mains hum |
|---|---|---|
| 0 dB | 0% | 56% |
| 3 dB | 0% | 44% |
| 6 dB | 16% | 28% |
| 10 dB | 56% | 56% |

Unedited recordings: 0 false cuts in 1.7 hours.

How to read this: a level change of 0 dB means the background is equally loud on both sides of the cut. Each cut also removes 5 to
30 s. Tones below 9 dB were never traced, so faint planes that an ear might notice are lost for now. The simulated
planes hold one pure note and fly straight, which real ones do not.

## Real sound

From [AeroSonicDB](https://zenodo.org/records/8371595) by Blake Downward: Adelaide, 2022 to 2023, CC BY-NC 4.0. It is used
for testing only. The audio is not in this repository and must not ship with the app.

### Real propeller planes

24 clips were drawn at random from 151. 23 show a clear falling tone; one (clip 7) does not and has no box. Boxes were
drawn by Claude from the spectrogram alone, before looking at aircraft type or height. Nothing in the tracer was changed
afterwards. Reproduce with `python experiments/real_traces.py --data DIR`.

| Clip | Aircraft | Speed, tone A / B | Distance, tone A / B | Height above site |
|---|---|---|---|---|
| 0 | DH8C | 90 / 86 m/s | 916 / 808 m | 1015 m |
| 1 | DA42 | 41 / 39 m/s | 681 / 614 m | 816 m |
| 2 | BE20 | 73 / 67 m/s | 995 / 782 m | 1091 m |
| 3 | PC12 | 99 m/s | 802 m | 900 m |
| 4 | PC12 | 118 / - m/s | 1360 / - m | 961 m |
| 5 | PC12 | 85 / - m/s | 1101 / - m | 984 m |
| 6 | PC12 | 92 / 92 m/s | 807 / 824 m | 1030 m |
| 8 | SF34 | 87 / 75 m/s | 918 / 658 m | 794 m |
| 9 | B350 | 94 / 95 m/s | 603 / 627 m | 580 m |
| 10 | DA42 | - / - m/s | - / - m | 915 m |
| 11 | SF34 | 58 / 60 m/s | 103 / 125 m | 111 m |
| 12 | DH8C | 73 / 72 m/s | 328 / 284 m | -41 m |
| 13 | SF34 | 87 / 85 m/s | 682 / 667 m | 763 m |
| 14 | DH8C | 114 / 95 m/s | 1805 / 1143 m | 885 m |
| 15 | DA40 | - / 37 m/s | - / 432 m | 786 m |
| 16 | SF34 | 78 / 80 m/s | 787 / 834 m | 1030 m |
| 17 | PC12 | 92 / - m/s | 756 / - m | 908 m |
| 18 | PA31 | 40 / 38 m/s | 326 / 300 m | 938 m |
| 19 | DH8D | - / 108 m/s | - / 1047 m | 809 m |
| 20 | DA42 | - m/s | - m | 854 m |
| 21 | DH8C | 84 / - m/s | 957 / - m | 999 m |
| 22 | DH8D | 96 / 86 m/s | 902 / 639 m | 763 m |
| 23 | SF34 | 85 / 87 m/s | 986 / 1038 m | 1060 m |

Boxes: 44. Traced: 43. Speed and distance measured: 35.
Not traced: ['This tone stays level, so it is probably hum or a machine and not a passing plane.']
Pairs of tones from one plane: 14. Median disagreement: speed 4.2%, distance 11.4%, closest time 0.47 s. Worst: speed 19%, distance 45%, time 3.3 s.
Distance divided by reported height: median 0.89, 10th to 90th percentile 0.72 to 1.29, below 1 (impossible if both were exact) in 71%.
Pitch jitter, 100 Hz tone, 1 s points: median 0.24 Hz, 90th percentile 0.44 Hz.

What this does and doesn't show:

- The true speed and distance are unknown. Two tones from one plane agreeing shows the tracing is consistent, not that
  it is right. Reported heights come from the aircraft at the start of the clip and from air pressure, so they are rough too.
- **Distances are probably too short**, by about a tenth. A plane can't be closer than its own height.
- **Clips that end soon after the closest point can be badly wrong with small error bars.** Clip 18 gives 326 and
  300 m for a plane about 940 m up. The locator should trust these far less.
- The pitch jitter is close to the 0.3 Hz that M0 assumed.
- These are clips where the plane was loud enough for a person to hear, so they say nothing about faint planes.

### Real street recordings, artificial cuts

Reproduce with `python experiments/real_audio.py --audio DIR`. Recording 5 was meant to be held out, but it exposed the grid
drift problem and was then used to fix it. Results from recordings 4 and 6 had been seen once before the fix.

| Recording | Used for | False cuts in the unedited hour | Added cuts found |
|---|---|---|---|
| 1 | tuning | 1 | 4 of 30 |
| 2 | tuning | 1 | 4 of 30 |
| 3 | tuning | 1 | 1 of 30 |
| 4 | held out | 1 | 2 of 30 |
| 5 | tuning | 3 | 13 of 30 |
| 6 | held out | 2 | 4 of 30 |

## Finding planes automatically (M5)

- **Method.** On a logarithmic pitch scale, every harmonic of a pass falls along the same curve, and its shape depends
  only on speed and on distance divided by speed. The detector slides 72 such shapes over the whole recording, then
  subtracts whatever a perfectly steady tone would explain, so hum scores low. Tones that bend at the same moment
  become one plane.
- **Every find needs the user's yes.** The app gets boxes labelled "likely" or "possible", and neither goes to the search
  unasked, because a false plane can point the map at the wrong place.
- **Engines.** The first version mistook cars and trucks for planes, because an engine that speeds up and slows down also
  has a falling half. Two checks remove most of them. Rising tones within 30 s count against a find, since a plane passing
  by never rises. And the traced curve must give a speed and distance that agree with the detector's.
- **What that costs.** Finds that cannot be measured are dropped, although some are real planes. The search could not use
  them anyway, but the user is not told a plane was heard.
- **Limits.** "Possible" starts at a score of 150, with rising evidence below 60% of it. "Likely" needs 300 and 40%.
- **Speed.** Scanning a 1-hour recording takes about 25 seconds on 4 cores.

### Real recordings, none used for tuning

Reproduce with `make detect-bench`, after unpacking AeroSonicDB into `$(DATA)/aerosonicdb`; the script says how to add the
other streets. Tuning used Adelaide street recordings 1, 2, 3 and 5, the 40 clips in `detect_tuning_clips.csv`, 2.1 hours of
Barcelona at night (BCN Dataset, CC BY 4.0) and 1.5 hours of Finnish streets (TUT Sound Events 2017, non-commercial).
Recording 5 was held out for the first version and moved to tuning when its mistakes were studied. "Second run" marks
sounds the first version was also scored on. Limits were fixed before this run.

| Clips with one aircraft | Clips | Found, likely | Found, likely or possible |
|---|---|---|---|
| Turboprop, never run before | 52 | 44 (85%) | 49 |
| Piston propeller, never run before | 19 | 6 (32%) | 7 |
| Turboprop, second run | 15 | 14 (93%) | 15 |
| Piston propeller, second run | 7 | 3 (43%) | 5 |
| Jet, second run | 73 | 5 (7%) | 16 |

| Street recording, 1 hour | Labelled aircraft | Of those, found | Right | Wrong | Unclear |
|---|---|---|---|---|---|
| 4, likely | 13 | 5 | 5 | 0 | 0 |
| 6, likely | 11 | 2 | 2 | 1 | 0 |
| All, likely | 24 | 7 | 7 | 1 | 0 |
| 4, likely or possible | 13 | 5 | 5 | 0 | 0 |
| 6, likely or possible | 11 | 3 | 3 | 2 | 0 |
| All, likely or possible | 24 | 8 | 8 | 2 | 0 |

Other streets kept aside, 2.7 hours (Barcelona file 2, TUT 2017 and 2016 evaluation recordings): **no finds at all**. They
have no aircraft labels, so this counts wrong finds only.

First version against this one, on sounds neither was tuned on:

| | First version | This version |
|---|---|---|
| Finds in 2.7 hours of other streets, likely / possible | 9 / 76 | 0 / 0 |
| Turboprop clips found, of 52 | 50 | 49 |
| Piston propeller clips found, of 19 | 17 | 7 |

- **Small piston planes are the weak spot.** They were found by the first version but usually fail the new checks. Ten of
  the 19 were examined afterwards (listed in `detect_viewed_clips.csv`, so they no longer count as unseen). Five of them
  fail. Three of those five are a twin-engine DA42 whose 1-minute clip ends while the plane is still passing. There the
  first version had joined two different tones into one curve, so it was right that a plane was there but had measured
  nothing real. The other two are a curve cut too short to give a distance, and one buried in steady tones.
- On Adelaide streets, 8 of 10 finds were right (7 of 8 "likely"). That is a small sample.
- 8 of 24 labelled aircraft were found there. The labels include jets, so the share of propeller planes missed is unknown.
- The clips were chosen because a person could hear the plane. Faint planes will be found less often.
- Hum, a siren, stepped music, a revving engine, a passing car and noise are also tested, but those are **simulated**.

### Indoor sound (part simulated)

Reproduce with `python experiments/indoor_bench.py --data DIR`. The 40 tuning clips, recorded outdoors, each inside 2 minutes
of simulated room noise and appliance hum. These clips were used for tuning, so real rooms may do worse.

| Extra noise | Planes found | Wrong finds |
|---|---|---|
| 0 dB | 34 of 40 | 0 |
| 6 dB | 32 of 40 | 0 |
| 12 dB | 22 of 40 | 0 |
| 18 dB | 9 of 40 | 0 |
| 24 dB | 1 of 40 | 0 |

## Jets (version 3)

Jets are found two ways: by the falling tone of their engines (best, `audio/tones.py`) and by a ripple their ground echo makes
(`audio/ripple.py`).

**The engine tone.** Broad, about 1 to 2% wide, mostly 550 to 3,200 Hz. It falls like a propeller's tone, so it gives speed and distance
separately. The finder needs short windows and wide pitch steps, and takes out whatever a level or gently sliding tone explains.
Real sound, finds matched to adsb.lol tracks on time, speed and distance / speed, with one clock offset fitted per site:

| | Finds scoring 9 or more | Matched | By luck, mean (most in 100) |
|---|---|---|---|
| 14 sites used for building | 50 | 30 | 8.8 (14) |
| 12 fresh sites, run once | 9 | 4 | 0.2 (1) |
| 7 sites already used to test the ripple, run once | 17 | 5 | 0.8 (3) |

- From 11 up ("likely"): 25 of 33 matched at the building sites, 3 of 5 at the fresh ones.
- Against the tracks, one sigma: 13% in speed and 29% in distance at the building sites. The 4 fresh matches were within 7% and 18%,
  with distances about 14% short on average.
- All 24 finds on three Adelaide streets came during labelled aircraft. Two hours of a Barcelona street gave none.
- Nine finds in 12 hours is few. Most of those places had only two or three aircraft within 4 km in the hour.
- With the true speed and distance given, a falling tone could be told from chance for 11 of 12 jets within 1.5 km, but only for
  about a quarter from 1.5 to 2.5 km. So engine tones are mainly for close jets.

**The ripple.** A jet's roar reaches the microphone directly and off the ground. The two copies cancel at pitches proportional to
slant distance / height, so dark and bright bands sink, turn and climb as the jet passes. `audio/ripple.py` looks for that U shape
across 120 to 3,500 Hz. It gives the closest time and distance / speed as one number, not distance and speed separately. The engine tone gives both,
so it wins when both are found.

**What was tested.** Real sound: one hour from each of 14 US sites of the Eclipse Soundscapes project (Zenodo, April 2024,
CC BY 4.0), compared with adsb.lol tracks. The detector was built while looking at these, so expect new places to do worse.

- Each site's recorder clock was off by an unknown amount, up to about two minutes. With one offset fitted per site, 49 pairs of
  finds and tracked passes agreed in both time and distance / speed. Finds shifted to random times, given the same freedom, gave 19
  on average and never more than 26 in 200 tries. (Early version, score above 3.)
- At the six sites with a clear offset, 33 of 70 tracked jets within 7 km were found: half at a slant distance of about 2,750 m.
  Other aircraft: 12 of 47, half at about 1,650 m. Choosing the best offset flatters these numbers a little.
- At about half the sites almost nothing was found although jets passed. The cause is mostly **loud background**: between 200 and 600 Hz it
  was about 10 dB louder there, so a jet stood out by 2 to 4 dB instead of 9 to 17. Within 3 km, 27 of 41 jets were found where the
  background was below -37 dB and the jet's height was over half its slant distance, and 1 of 24 where it was louder. Jets low
  on the horizon were rarely found too (0 of 17 within 3 km), but 16 of those were also at a loud place, so that part is less sure. These levels only mean something for the recorder used here.
- Distance / speed is within 28% (one sigma) and the closest time within 4 s.
- False finds: on three Adelaide streets (AeroSonicDB, tuning side), 26 of 29 finds fell in time labelled as aircraft, which was 12 to
  21% of the hour. Two hours of a Barcelona street gave 11 finds, the strongest scoring 5.0; it has no aircraft labels.

**Held-out test, run once with the finished detector.** Seven new sites, chosen for having at least four tracked aircraft within 4 km
in the hour, so easier than an average place. Jet and propeller finds together, matched on both time and distance / speed, with one
clock offset fitted per site. "By luck" is the same count with the finds shifted to random times.

| | Finds | Explained by a tracked aircraft within 4.5 km | By luck, mean (most in 200) |
|---|---|---|---|
| 14 sites used for building | 148 | 52 | 20.8 (27) |
| 7 held-out sites | 66 | 15 | 7.3 (10) |

So the finds carry real information at new places too, but most are explained by no tracked aircraft. Some will be aircraft that adsb.lol
doesn't have, others false finds; these data can't tell them apart. Only 6 tracked jets passed within 2,750 m at the
held-out sites, too few for a find rate there.

**"jet" is how it was found, not what it is.** Loud propeller planes leave the ripple too. If both ways find the same plane, the
propeller tones win because they say more.

**What could have been heard.** `AudioSession.audible()` gives the slant distance at which half the passing planes would be found, every
5 s. The base distances are the measured ones above. They shrink in step with the background level (inverse distance), measured
from the quiet part of the three minutes around, so that a plane doesn't hide itself. The test data agree with the direction of that
effect but are too few to measure its size. Because half the sites were nearly deaf, the search should treat silence as weak.

**Loading at 12 kHz.** Needed for the ripple. The propeller code still runs on a 4 kHz copy, so its results and speed don't change.

To redo the finds: `python experiments/eclipse_passes.py SOUND_DIR OUT_DIR`.

## Speed

One hour of real sound, from opening the file to all finds traced, took 63 s and now takes about 32 s on a 4-core Linux
machine; the jet picture went from 10 to 2.7 s. The noise level is measured on many tiles at once, Fourier transforms
use every core, and the signs of a cut are looked for side by side. Rounding differs, so pictures change by one shade in
under 0.01% of pixels and traced pitches by less than 0.0001 Hz. The 17 finds and the cuts in that hour stayed the same.

## All of a plane's tones together (after version 3)

Version 3's search named a place for 1 of 19 held-out recordings, mostly for lack of planes with a clear tone. On the building
recordings about half of the tracked planes that were missed did leave tones, but too faint, too low or too few to trust one at a
time. `audio/together.py` scores each possible pass by adding up every tone from 60 to 5,400 Hz that follows it.

Real sound, the same 14 building sites (one hour each), matched to adsb.lol tracks on time, speed and distance / speed with one clock
offset fitted per site. The settings were chosen while looking at these, so expect new places to do worse.

| | Finds | Matched | By luck, mean (most in 60) |
|---|---|---|---|
| Single engine tones, version 3, from 9 up | 50 | 29 | 7.6 |
| All tones together, from 8 up ("possible") | 80 | 39 | 10.4 (15) |
| All tones together, from 12 up ("likely") | 45 | 30 | 6.8 (10) |

- **Chance finds.** An aircraft only falls in pitch. The same recordings played backwards gave 5 finds from 8 up and 1 from 12 up. So
  most unmatched finds are real things passing: aircraft that adsb.lol doesn't have, or fast road traffic.
- **Streets.** All 22 finds on three Adelaide streets came during labelled aircraft, and covered 22 of the 33 labelled there. Two
  hours of a Barcelona street gave none.
- **Three things are thrown out:** passes slower than 50 m/s, mostly road traffic; tones that a straight slide of up to 0.4% a second
  explains, such as an engine slowing down; and tones that climb again just after, which are a jet's ground echo.
- **It adds to the single-tone finders and doesn't replace them.** A plane with one clear tone is measured more exactly from that tone.
  Used alone, the new finder placed one recording fewer across the whole US.
- Against the tracks, one sigma: 12% in speed, 21% in distance / speed and 4.3 s in the closest time.
- **On seven new sites** it added a second named place out of seven in three hours of sound, and none in single hours:
  `results/real/README.md`.

The finder that adds up all of a plane's tones came later and was sped up the same way, along with tracing. The whole hour
went from 60 s back to 32 s, with the same 19 finds, cuts and traced points to the last digit. The app now also compiles
the listening parts ahead, in the background.

## Tracing for version 3.2

`audio/line.py` starts from a find's straight-pass curve and looks up to 1.5% to either side for where the tones really were.
A turning plane leaves the straight curve by more, so the leftover of the best straight pass widens the errors that the search
is given. A find whose trace lands on another, clearer plane is dropped: in the colsto recording one "third plane" was an
overtone of the first.
