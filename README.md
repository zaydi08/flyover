# Flyover

Find where a recording was made from the planes in its background.

Give Flyover a video or audio file, a rough time and a rough place. It looks for faint aircraft,
matches the way their pitch falls against historical flight tracks, and returns a map of the most
likely spots, how confident it is, and which aircraft matched. When the match isn't convincing it
says "not enough evidence".

**Status: early development.** The flight data loader, physics and candidate search exist and are being
tested on simulated listeners (milestone M0). There is no app to download yet, and nothing here has been
tested on a real recording.

## Inspiration

This project was inspired by a video from the YouTube channel colsto, which showed that faint aircraft
sounds in a recording can reveal where it was made. The general approach (Doppler curves matched to ADS-B
tracks, with several flyovers scored together) comes from that video. The code here is my own
implementation, and colsto is not affiliated with this project. Video: https://www.youtube.com/watch?v=UytYrhYLOKI

## What this project adds

- Rough or unknown time and location as real inputs, handled with probabilities
- Confidence that is measured, not made up, plus the ability to say "not enough evidence"
- A benchmark on recordings with known locations

## Can it work? Simulated results (M0)

Real flight tracks from 15 and 16 July 2026, simulated listeners, simulated measurement errors. **No real
recording was used.** Each cell says how often the true spot came first, within 1 km.

| | | 50 km circle | One state | Contiguous US |
|---|---|---|---|---|
| **1 flyover** | ± 1 min | works, 80% | shaky, 64% | fails, 16% |
| | ± 30 min | shaky, 49% | fails, 17% | fails, 0% |
| | ± 2 h | fails, 33% | fails, 5% | fails, 0% |
| | ± 6 h | fails, 15% | fails, 0% | fails, 0% |
| **2 flyovers** | ± 1 min | works, 94% | works, 93% | works, 92% |
| | ± 30 min | works, 95% | works, 93% | works, 89% |
| | ± 2 h | works, 95% | works, 91% | works, 82% |
| | ± 6 h | works, 98% | works, 90% | works, 80% |
| **3 flyovers** | ± 1 min | works, 97% | works, 97% | works, 97% |
| | ± 30 min | works, 97% | works, 97% | works, 97% |
| | ± 2 h | works, 97% | works, 96% | works, 95% |
| | ± 6 h | works, 100% | works, 100% | works, 95% |

Expect real recordings to do worse. These runs assume every plane heard is in the flight data, the curves are
clean, and the listener is within about 3 km of propeller traffic. When each plane had a 20% chance of being absent
from the data (± 30 min), the true spot came first in 56 to 64% of two-flyover recordings and 84% of three-flyover
ones. With two flyovers and one plane absent it was never first, and the 90% region held the truth only 29 to 43% of
the time ([stress checks](results/m0/checks/table.md)). Trials, error ranges and region sizes are in
[results/m0/table.md](results/m0/table.md); the rules are in [docs/decisions.md](docs/decisions.md).

## Use it responsibly

Finding where a recording was made can also find where a person lives. Flyover is only for recordings you
made or have permission to analyze. It takes files, not links; it does not scrape, connect to social media,
or link several recordings to one person.

## How it works

1. Each flyover's falling pitch curve is fitted for speed, closest distance and time.
2. Flight tracks are filtered to propeller aircraft that were low enough and flying at that speed. Each one
   puts the listener in a strip beside its path.
3. With two or more flyovers, only spots where a second aircraft also fits, at the right moment, survive.
4. For the surviving spots, the exact curve the listener would have heard is computed from the real path and
   compared with the recording, with one shared clock, and turned into probabilities.

## For developers

```
pip install -e ".[dev,data]"
make test
```

Python handles audio, fitting and evaluation. The search is compiled with Numba for now and moves to C++ in
M3. Flight data lives outside the repository; see `make data`.

| Path | What it is |
|---|---|
| `src/flyover/physics.py` | What a listener hears, and the flyover fit |
| `src/flyover/ingest.py`, `tracks.py` | adsb.lol daily archive to Parquet, and tracks on a 5 s step |
| `src/flyover/search.py`, `score.py`, `locate.py` | Candidates, exact-curve scoring, probability map |
| `src/flyover/places.py`, `terrain.py` | Time and place hints, ground elevation |
| `src/flyover/sim.py`, `experiments/` | Simulated recordings and the milestone experiments |
| `docs/decisions.md` | Assumptions and tradeoffs |

## Related work

Other people have published open-source versions of this idea. Their source was read to understand their methods; no code
was copied or ported. [docs/prior-work.md](docs/prior-work.md) compares their methods and reported results.

- [Sixteen1-6/Aircraft-Doppler-Geolocation](https://github.com/Sixteen1-6/Aircraft-Doppler-Geolocation)
- [digitalis-p/doppler-locate](https://github.com/digitalis-p/doppler-locate) and
  [benjaminchristie/doppler-locate](https://github.com/benjaminchristie/doppler-locate)
- [D3nFaina/sound-geolocator](https://github.com/D3nFaina/sound-geolocator)
- [dyneresearch/DopplerGPS](https://github.com/dyneresearch/DopplerGPS)
- [EthanJamesLew/audio2loc](https://github.com/EthanJamesLew/audio2loc)

## Data and licenses

Code: MIT. Flight tracks: [adsb.lol](https://adsb.lol) daily history, made available under the
[Open Database License](https://opendatacommons.org/licenses/odbl/1-0/). Aircraft types:
[tar1090-db](https://github.com/wiedehopf/tar1090-db). Terrain: Copernicus DEM GLO-90, © DLR e.V. 2010-2014
and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA; all
rights reserved.
