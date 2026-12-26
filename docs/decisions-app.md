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
- **The samples are simulated** by `packaging/make_sample.py`, with invented aircraft and a small search of its own.
  They carry a "Simulated" label. They are not a measurement of accuracy; M0 is.
- **ffmpeg is built from source** by `packaging/build_ffmpeg.sh` and shipped inside the app, so nobody has to install
  it. Ready-made builds usually include GPL parts and are far larger. Ours is LGPL, has no network code, and reads
  every format FFmpeg handles by itself.
- **Forecast before a search.** The M0 table (simulated) says how often hints like these were enough. Hints between
  two rows use the wider one, and hints wider than anything tested say so.
- **Known gap:** the packaged app is built for Apple silicon only.

## Data sources

Cities: [GeoNames](https://www.geonames.org/), CC BY 4.0. State outlines: US Census Bureau, through
[us-atlas](https://github.com/topojson/us-atlas) (ISC). Street map: [OpenFreeMap](https://openfreemap.org/),
© OpenMapTiles, data from OpenStreetMap.
