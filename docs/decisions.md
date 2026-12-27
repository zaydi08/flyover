# Decisions and assumptions

## Product

- **Other projects' source may be read, not copied.** Zayd's call on 2026-12-26. Findings: [prior-work.md](prior-work.md).
- **Clickable Mac app, not a web app.** Zayd's call on 2026-12-26: Mac first, Windows later, as light as
  possible, nothing paid. This replaces Docker Compose, FastAPI and Postgres from the original plan. A local
  app needs no server, so jobs run in a background process and state lives in local files.
- **Unsigned app.** Users allow it once with Open Anyway. No paid Apple membership.
- **Processed flight days are small, and published daily.** Approved by Zayd on 2026-12-26: a daily GitHub job turns each
  adsb.lol day into one file on the `flight-days-3` release, jets included (50 to 123 MB on five days measured).
  Points on straight stretches are left out when the line between their neighbours passes within 20 m, 12 m in height.
  Older dates need a manual run. One adsb.lol day is 2.8 to 4.1 GB to download. Keeping only points over
  the contiguous US below 5,500 m above ground leaves 190 to 318 MB.

## Data

- **Vertical datum.** ADS-B geometric altitude is above the WGS84 ellipsoid; terrain is above mean sea level.
  The difference varies from about -8 to -37 m over the contiguous US. One constant (-30 m) is used, so
  heights can be off by about 20 m. Fix with a geoid grid before M2.
- **Terrain** is GLO-90 averaged to 30 arc-seconds (about 900 m) for M0. Fine in flat country, rough in
  mountains. Use finer terrain around candidates from M2 on.
- **Track holes** up to 30 s are interpolated; longer ones stay holes.
- TIS-B and anonymous (`~`) tracks are dropped because they duplicate real aircraft.
- Aircraft of unknown type are kept with weight 0.3. The M0 search leaves helicopters and jets
  out; the version 3 search uses every class.

## Method

- **Two stages.** The straight-pass fit (time, speed, distance) finds candidates. Real passes turn and climb,
  so its errors are far larger than the fit's own error bars: on 400 simulated passes on 23 December 2026 the
  spread was 1.2 s, 3.4 m/s and 14%. Speed and distance errors move together (correlation 0.8), and the
  search uses that. Final scores come from the exact curve along the real path.
- **Bad straight fits get wider error bars.** Passes whose curve strays from a straight pass were behind nearly
  all lost candidates on the calibration days. The systematic error now grows with that misfit, from 0.6 to 6 times
  the typical variance.
- **Passes cut off early get wider error bars.** When less than d/v seconds of the curve are heard on either side of
  closest approach, the systematic variance is doubled. On 700 simulated passes from 24 December, cutting a pass at a
  quarter of d/v doubled its scaled error at the 90th percentile (from 13 to 29). Added after the M0 run.
- **Error bars are widened** by 0.6% of the pitch, for small errors in the published path. On the calibration days
  the 90% region held the truth only about 60% of the time without this, and 92% or more with it.
- **Nuisance terms** solved with each hypothesis: wind, speed of sound, one pitch and one small timing error
  per flyover.
- **Aircraft missing from the data** are allowed at a cost: one unexplained pass per five hours.
- **Silence** (step 7) is not used in M0. It can only help, so M0 leaves some accuracy on the table.
- **Subsampling.** If hints leave more than a few hundred hypotheses, strong ones are always scored and weaker ones
  are sampled with known probability and reweighted.

## Version 3 search (`everywhere.py`)

- **Ask each place, not each pair of planes.** Every plane that passes a grid cell gives one entry there: when its
  closest point is heard, its distance and its speed. For each cell and start time all heard passes are scored
  together, each allowed to be unmatched. Work grows with the planes near a cell, not with combinations of planes, so
  20 heard passes are no harder than 3, and silence can be counted at the same time.
- **Three numbers per pass, not the whole curve, for the first look.** Time, distance over speed, and speed when the sound gives it.
  Jets heard only by the ripple of their roar give the first two. Real errors against flight tracks are much larger
  than a curve fit claims. The exact curve comes second (next section).
- **Silence is soft (Zayd's idea, and step 7 of the plan).** A plane that should have been heard but wasn't costs
  ln(1 - chance of hearing it) in the first look. How well the recording hears is unknown, so the score is averaged over four gains, and
  planes low in the sky aren't counted. Silence can make a place unlikely but never rule it out alone.
- **An unmatched pass is normal.** Its price comes from how many passes the recording has and from the detector's
  confidence in it, not from a fixed rate. On the tuning recordings about two thirds of ripple finds match no plane.
- **Luck is measured with shuffled times.** The same passes are moved to random times in the recording and searched
  again with the same flights, window and area, 20 times. A Gumbel law fitted to those scores says how often luck
  would do as well. This needs no other day's flights. Checked against true wrong dates on real recordings.
- **A place is named** when luck is under 1%, enough planes match with a high enough score (next section), and 80% of the probability lies within 10 km. The radius is always shown. Airliners on one approach path sound alike along it, so a few km is sometimes the
  honest answer.
- **Exact start times are searched ± 2.5 minutes.** Recorder clocks at the public test sites were up to 2 minutes off.
- **Wide searches need more.** On the whole US the one place version 3 named in its test was wrong, so for a while the app
  only called such places possible. Version 3.2 names them if the score is high enough (next section).
- **Known failure.** With several airliners following one path, all matches can fit again a minute or two earlier or
  later at another place. Shuffled times can't catch that. Tuning recording 21764717 does this at ± 5 minutes over the
  whole US. Next idea: refuse when another clock shift at another place keeps a fair share of the probability.
- **Tuning and test are split by site**, in a list fixed before any search result. The search was tuned on 14 sites.
- **Speed without shortcuts.** What a plane says about a pass doesn't depend on when the pass was heard, so the
  shuffled copies share that work. A cell is skipped when the most it could score, all gains minus the least cost of
  silence, can't reach the cells already kept. That never drops a cell that would have counted. On a 4-core Linux machine,
  one real recording with 22 passes and 20 shuffles went from 154 to 21 s (whole US, ± 30 minutes), 77 to 6 s (50 km,
  ± 2 hours) and 4.5 to 2.5 s (50 km, ± 5 minutes). Not timed on a Mac.
- **Ties go to the earlier start.** Two passes score the same whichever of them the start time is lined up with, and
  rounding used to pick one. With that rule added to the old code, old and new gave identical numbers in 28 searches on
  14 building recordings. Against the old code as it was, all 28 kept their verdict and best place; the largest change in
  a shuffled score was 0.76, and in the chance of luck 0.016.
- **Compiled ahead.** The first search on a machine spends about 20 s compiling. The app now does that in the background
  when it starts (`warm.py`), once per build.

## Version 3.2: traced tones and listening for every plane

Version 3.1 checked its 25 best places against the sound along the matched planes' exact curves. Zayd supplied the
hour of sound from the colsto video, and 3.1 could not find it: one of its two clear planes passed 6.1 km away and
5.5 km up, beyond the limits, and with only a date the true place was never among those 25. Version 3.2 replaces that
check. The idea of comparing exact curves with the sound is still the video's; the code and the scoring are our own.
**That recording was used to build 3.2, so finding it is no test.**

- **Propeller planes count out to 10 km**, in distance and in height. On the building recordings one was traced
  from 8.7 km away. Flight-day files made since then keep them up to 10 km; jets still stop at 5.5 km.
- **Tones are traced point by point** (`audio/line.py`), every 2 s, all overtones added up. Finds that turn out to be
  one plane become one, and a find that can't be traced loses confidence.
- **Up to 200,000 candidates are compared with exact curves** (`curves.py`), not 25. Each is moved, with one clock error, to
  where the curves of its planes' recorded paths fit the traces best, about 0.1 ms each. A line that can't be made to fit is left out.
- **What a good fit is worth** was measured. At true places propeller lines fit to 0.3% in pitch and jets to 0.6%. At
  wrong places one line fits nearly as often, because the place can move to suit it, but a second one fits to 0.4% in
  only 0.4% of cases. So the second line says much more than the first.
- **Listening for every recorded plane** (`listen.py`) replaces the cost of silence at the 600 best places. The sound along the
  curve each plane would have made is compared with the same kind of curve at 200 other moments. At nine building sites with a
  known clock, this favoured the true place by e^9 on average, and at eight of nine by more than e^4. At wrong
  times and days its average factor was under 1, as it should be, and 99 of 100 stayed under e^2.
- **Luck is measured with the sound too.** The recording is cut between its planes and the pieces are put in another
  order, so each copy goes through every step. Before, copies had no sound to check.
- **Naming a place** needs luck under 1%, 80% of the probability within 10 km, and a score of 7 with three planes matched,
  9 with two and 10 with one. A search wider than 50 km or ± 5 minutes needs 10. On the building recordings no wrong day
  scored over 5 with a start known to ± 2.5 minutes. With only a date one reached 9.7, but so did its rearranged copies.
- **A long time span keeps more candidates per tile**, up to 150, because more chance matches come before the right one.
  Neighbouring cells that say the same count once.

Building recordings, 14 sites, start known to ± 2.5 minutes. The numbers above come from these, so expect less elsewhere:

| Sound | Place hint | Named, all right | Wrong | Named with a wrong day |
|---|---|---|---|---|
| 1 hour | 50 km | 11 of 14 | 0 | 0 of 26 |
| 15 minutes | 50 km | 8 of 50 | 0 | 0 of 94 |
| 1 hour | contiguous US | 7 of 14 | 0 | 0 of 12 |

With only a date and the whole US, six of these recordings were run: three on the right day, all named (27 to 535 m off), and
three on a wrong day, none named.

The scores needed were set after seeing these runs, so the counts are what the final rule gives on the same results. Errors
were 11 m to 1.2 km.

## A whole day over the whole US

Timed on 4-core Linux, not a Mac, with the 11 passes found in one real hour and all flights of a 24-hour window
(35 million track nodes). The answers are exactly those of the version before, here and in 42 searches on the building
recordings. Those cover up to an hour of start times and hardly got faster (129 to 120 s in all).

| | Before | After |
|---|---|---|
| Search, no shuffled copies (two runs) | 80, 84 s | 43, 44 s |
| Search, 20 shuffled copies | 306 s | 164 s |
| Memory while flights load, at most | 7.4 GB | 3.1 GB |
| Memory while searching, 20 shuffled copies | 4.7 GB | 3.3 GB |

Before and after were timed in turn, because the machine's speed drifts by a quarter between hours. Propeller planes
were heard to 6 km. In one run each, 10 km took 43 s against 35 s for 6 km.

- **A table of what a plane could be.** Whether a plane can be one of the heard passes depends only on its type,
  distance and speed until the clock comes in. A table over those rules out most planes with one look.
- **Only the start times that matter.** A day has about 2,000 steps of start time and a place has few planes, so
  only steps where some plane lines up with some pass are looked at.
- **Flights as stretches.** Each tile lists the aircraft that pass through as first and last node, not every node.

## M0 rules, fixed before the test run

- Test days: 15 and 16 July 2026. Tuning and error model: 23 and 24 December 2026. No test-day result is used
  to change the method.
- A simulated listener sits up to 3 km to the side of a random known propeller flight, so busy airspace is
  sampled more often. Hearing chance is 50% at 3 km. Curves that don't fit a clean pass are redrawn, as a user
  would skip them, and redraws are counted.
- "First" means the top spot is within 1 km of the truth.
- **Works**: first in at least 80% of trials and median 90% region at most 10 km².
  **Shaky**: first in at least 40%. **Fails**: anything else.
- A rough time of ± X is a bell curve with standard deviation X/2, cut off at ± X. The 50 km circle is the
  same. State and country are flat. The truth is drawn from the same curves, so hints are honest.
- 100 recordings per flyover count for windows up to ± 2 h. ± 6 h uses the first 40 of them, because each one
  searches about 20 million aircraft positions.
- Three of the 100 three-flyover recordings (seeds 3, 13 and 25) are missing from the table: their searches ran out
  of memory. If all three had failed, no verdict would change.
- Simulated listeners and the locator share the same flight tracks, so M0 cannot show errors from bad or
  missing tracks except where a run says otherwise. It says whether the idea can work, not how well the
  app does on real audio.

## Memory

The first July runs used up to 8 GB in one search and ran out of memory. The search now stores single-precision
tiles and applies hints in chunks. The 17 recordings finished before the change gave the same ranks and areas after it.

## Fast search for two or more flyovers

`patches.py` replaced the pair search that M0 ran. Unless marked, numbers here are from simulated recordings on
real tracks from 23 and 24 December 2026, not from the test days.

- **Compare the plane with the curve, not with a straight pass.** At each track node the arrival time and pitch
  follow from the published position and velocity, so the measured curve can be looked up directly. A turning plane
  is matched as it flew. The straight-pass fit gave those passes such wide error bars that almost every aircraft fitted.
- **Listener patches.** One node and one flyover pin the listener to a small patch of (start time, place), stored
  with how fast the fit worsens in each direction. Two flyovers agree only where patches meet, which is a table
  lookup. Two patches give more equations than unknowns, so most false pairs fail before any curve is drawn.
- **Time slabs.** Start times are searched ten minutes at a time, on all cores. Memory depends on one slab, not on the
  window.
- **Hints first.** `candidates(..., where)` can skip aircraft too far from the place hint before searching. The app
  already cuts flights to the hints.
- **Time and memory**, one question asked the way the app asks it, 4 cores, two or three flyovers, code already compiled:

  | Question | Old | New |
  |---|---|---|
  | 50 km, +-2 h (2 recordings) | 10.6, 10.6 s | 2.4, 2.2 s |
  | Whole US, +-2 h (same 2) | 94, 68 s; 2.1, 1.9 GB | 20, 14 s; 1.7, 1.6 GB |
  | Whole US, +-6 h (1 of them) | 119 s; 3.4 GB | 26 s; 3.0 GB |

  The memory left is mostly the loaded flights. The first search after installing also compiles the code: 28 s against
  18 s before.
- **The old search dropped candidates silently** at 4 million rows. That happened in 3 of 80 December recordings
  over the US at +-6 h. The new one has no such limit.
- **Not a proof.** The limits in `patches.search` can lose the truth. In 80 recordings, at +-6 h over the whole US, the
  true spot came first in 77 with the new search and 73 with the old one; one recording the old search solved was lost.
- **Check on the July test days**, run after the method was fixed: 40 recordings per flyover count, except that 3 of
  the three-flyover ones were unfinished in both, so 117 in all. True spot first, old search against new:

  | Flyovers | Hints | Old | New |
  |---|---|---|---|
  | 2 | Whole US, +-6 h | 32 of 40 | 35 of 40 |
  | 2 | Whole US, +-30 min | 36 of 40 | 35 of 40 |
  | 2 | 50 km | 38 or 39 of 40 | 37 of 40 |
  | 3 | Every hint | 35 to 37 of 37 | 37 of 37 |

  The 90% region held the truth equally often. The published M0 table is still the old search's: seeds 40 to 99 and the
  runs with missing planes were not repeated.
- **Rejected:** ranking spots by population, which would hide rural users; and stopping early on the approximate
  score, which often ranks the true spot far down.
- **Ideas left to test:** matching mains hum to grid-frequency records to fix the clock, and pitch limits by aircraft type.
