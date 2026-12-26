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
  produce the stored answer, right or wrong. They carry a "Simulated" label. They do not measure accuracy; M0 does.
- **Flights are cut to the area and time span before searching** (plus 25 km and 2 minutes). On this project's 4-core Linux
  machine, searches of 50 km, one state and the whole contiguous US, within 30 minutes to 2 hours, took 3 to 18 s and
  under 1 GB. Wider ones are not measured yet.
- **Each search runs in its own process**, so Cancel works at once and its memory is returned.
- **Flight days are fetched when a search needs them**, after the button says how big the download is. The
  project's own ready-made file (about 0.1 GB) is tried first. For other days the 2 to 4 GB adsb.lol archive is streamed
  through `flyover.ingest` and never saved, which leaves 0.2 to 0.3 GB per day in Application Support. A search
  may touch at most 3 UTC days.
- **"No flight data here" is its own answer**: outside the contiguous US, a day not published, or no low propeller plane
  recorded in the area and time span. It is never reported as weak evidence.
- **Traced points are averaged per second.** They come 0.4 to 0.8 s apart and overlap, and the search assumes one independent
  reading per second. Counting them all made it 99% sure of a wrong spot in one simulated recording.
- **"Located" needs 50% within 1 km for two or more flyovers, and 95% for one**, which nothing can cross-check. In
  simulated sound files of 23 December flights (50 km, ± 2 h), one flyover passed 50% in 6 of 24, and one of those six was
  wrong, at 91%. With two or three flyovers, 10 of 12 that could be traced were located, all within 100 m. The 95% was chosen
  on these recordings, so it still needs a test on others.
- **A real file is never "located" without a chance check.** The first real tests (three public US recordings,
  2026-12-26) never found the right place; one answer was 97% sure of a spot 1,376 km away, and wrong dates looked
  about as convincing as the right one. Until the search reports a passed comparison (`chance.passed`), real files get "Not
  enough evidence", a warning, and possible places without percentages. The bundled simulated samples are unaffected.
  The check repeats the search with the same sounds at shuffled times, so it needs no extra downloads.
- **A box is judged when it is drawn**, by the same fit the search uses. A traced line that can't be measured is refused in the
  table with the reason, and the search button, with its download, stays off while no box is usable.
- **Cuts.** Flyovers on two sides of a cut are not combined. The side with more flyovers is used, and the app says so.
- **Suggested planes are never searched unasked.** On real street recordings only 10 of 17 "likely" finds were right.
- **ffmpeg is built from source** by `packaging/build_ffmpeg.sh` and shipped inside the app, so nobody has to install
  it. Ready-made builds usually include GPL parts and are far larger. Ours is LGPL, has no network code, and reads
  every format FFmpeg handles by itself.
- **Forecast before a search.** The M0 table (simulated) says how often hints like these were enough. Hints between
  two rows use the wider one, and hints wider than anything tested say so.
- **Known gap:** the packaged app is built for Apple silicon only.

## Data sources

Flights: [adsb.lol](https://www.adsb.lol/), ODbL 1.0; the bundled samples contain a few of its tracks. Aircraft types:
[tar1090-db](https://github.com/wiedehopf/tar1090-db). Elevation: Copernicus GLO-90, © DLR e.V. 2010-2014 and © Airbus
Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA. Cities: [GeoNames](https://www.geonames.org/), CC BY 4.0. State outlines: US Census Bureau, through
[us-atlas](https://github.com/topojson/us-atlas) (ISC). Street map: [OpenFreeMap](https://openfreemap.org/),
© OpenMapTiles, data from OpenStreetMap.
