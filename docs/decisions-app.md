# Decisions: the desktop app

- **Shell: pywebview.** It opens a window using the browser engine already in macOS (WebKit) and calls Python
  directly. Electron would ship its own Chromium. Tauri is as light, but adds Rust and still has to
  bundle and talk to a separate Python program. SwiftUI would have to be rewritten for Windows. pywebview also
  runs on Windows, so the screens carry over.
- **Plain HTML, CSS and JavaScript.** No framework and no build step. The one library is MapLibre GL (BSD).
- **Street map: OpenFreeMap.** Free, no key or account, and no request limit. OpenStreetMap's own
  tile server is best-effort and may block apps. Offline, the map falls back to bundled US state outlines.
- **What leaves the computer.** Only street-map requests, which show OpenFreeMap's servers the area being
  viewed. That can include the area around a result. The page's security policy blocks every other address.
- **Recordings are read in place** and never copied, so there is no upload to delete.
- **Permission is enforced in Python**, not only by the checkbox. No file opens without it.
- **Places are searched offline**, in a bundled list of GeoNames cities (over 15,000 people, or over 5,000 in the
  US). Coordinates work too. "Country" means the USA for now; elsewhere, use "Near a place".
- **Time zones.** States use a table of legal zones. Circles use the zones of the listed towns inside them, so a
  circle that only clips a zone with no listed town will not ask. If all zones agree on the date, nothing is asked.
- **"Biggest saving"** compares an exact start time with a 50 km radius, by hours times area. For an unknown place
  it uses the Earth's land area as a stand-in.
- **50% and 90% regions** take cells from most to least likely. Belief spread thinly over the whole area counts
  toward the total, so weak evidence can leave no 90% region. The engine's own area figures win when given.
- **Nothing is invented.** With no engine, aircraft counts, run time and results stay blank and the button is off.
- **The samples use real flights** of 23 December 2026, a day used for tuning and never for testing. `packaging/make_sample.py`
  puts a random listener near them, synthesizes the sound, and handles it like any file: the app's tracing and search
  produce the stored answer, right or wrong. They carry a "Simulated" label. They do not measure accuracy.
  Jets are not synthesized, so the listener is put where none passes within 7 km.
- **Flights are cut to the area and time span before searching** (plus 25 km and 2 minutes). On this project's 4-core
  Linux machine, one simulated recording with 6 planes took 8 s for 50 km and ± 30 minutes, 86 s for the whole
  contiguous US, and 244 s for the whole US and ± 2 hours, with up to 1.8 GB of memory. The first search on a
  computer took 33 s more, because it compiles the search.
- **Each search runs in its own process**, so Cancel works at once and its memory is returned.
- **Flight days are fetched when a search needs them**, after the button says how big the download is. The
  project's own ready-made file (about 0.1 GB) is tried first. For other days the 2 to 4 GB adsb.lol archive is streamed
  through `flyover.ingest` and never saved, which leaves 0.2 to 0.3 GB per day in Application Support. A search
  may touch at most 3 UTC days.
- **"No flight data here" is its own answer**: outside the contiguous US, a day not published, or no low plane
  recorded in the area and time span. It is never reported as weak evidence.
- **Traced points are averaged per second.** They come 0.4 to 0.8 s apart and overlap, and the search assumes one independent
  reading per second. Counting them all made it 99% sure of a wrong spot in one simulated recording.
- **A place is named only when `everywhere.verdict` passes**: at least 3 matched planes, a radius of at most 10 km that
  holds 80% of the probability, and a chance of luck under 1%, from repeating the search with the same sounds at
  shuffled times. The radius is always shown.
- **An exact start time still means ± 2.5 minutes**, because real recorder clocks were up to 2 minutes off.
- **An echo within 15 s of a falling tone is the same plane** and is counted once. That limit is a judgement.
- **Why the old search was replaced.** Its first real tests (three public US recordings, 2026-12-26) never found the
  right place; one answer was 97% sure of a spot 1,376 km away, and wrong dates looked about as convincing as the
  right one.
- **What the new search did on real recordings.** 19 public one-hour recordings from 19 sites were kept aside and run once,
  on frozen commit 35af2a9, with the start known to ± 2.5 minutes. With a 50 km area: 1 right (0.21 km off), 0 wrong,
  18 no answer; with flights from a day earlier or later, 0 of 31 named. Over the whole US: 0 right, 1 wrong
  (3,694 km off, although it passed the chance check), 18 no answer. With the 50 km area and a start known to ± 5
  minutes: the same 1 right, 0 wrong, 18 no answer. At ± 30 minutes and ± 2 hours: 19 no answer each.
- **Since 3.2 a wider search can say "located" too**, with a score of 10 or more (`api.WIDE_SCORE`). The rule before that:
- **So a real file is "located" only with hints like those**: a circle of 50 km or less and a start known to ± 5
  minutes (`api.tested`). A match from a wider search reads "Possible, not confirmed", without percentages.
  The first screen says that most recordings get no answer.
- **The same real hour from the building set, three ways** (it was used for tuning, so this is no test). Whole US,
  ± 5 minutes: 11.6 km off with a stated radius of 8.1 km, which is why wide searches are never called located. The
  radius moved between 8.1 and 12.2 km with one plane more or less. Whole US, ± 2.5 minutes: 0.57 km off, but too
  unsure to say so. 50 km, ± 2.5 minutes: located, 0.57 km off, stated radius 2.7 km.
- **A box is judged when it is drawn**, by the same fit the search uses. A traced line that can't be measured is refused in the
  table with the reason, and the search button, with its download, stays off while no box is usable.
- **Cuts.** Flyovers on two sides of a cut are not combined. The side with more flyovers is used, and the app says so.
- **Suggested planes are never searched unasked.** On real street recordings only 10 of 17 "likely" finds were right.
- **ffmpeg is built from source** by `packaging/build_ffmpeg.sh` and shipped inside the app, so nobody has to install
  it. Ready-made builds usually include GPL parts and are far larger. Ours is LGPL, has no network code, and reads
  every format FFmpeg handles by itself.
- **No forecast before a search.** The M0 table describes the old search, so the app no longer shows it.
- **Known gap:** the packaged app is built for Apple silicon only.

## Data sources

Flights: [adsb.lol](https://www.adsb.lol/), ODbL 1.0; the bundled samples contain a few of its tracks. Aircraft types:
[tar1090-db](https://github.com/wiedehopf/tar1090-db). Elevation: Copernicus GLO-90, © DLR e.V. 2010-2014 and © Airbus
Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA. Cities: [GeoNames](https://www.geonames.org/), CC BY 4.0. State outlines: US Census Bureau, through
[us-atlas](https://github.com/topojson/us-atlas) (ISC). Street map: [OpenFreeMap](https://openfreemap.org/),
© OpenMapTiles, data from OpenStreetMap.
