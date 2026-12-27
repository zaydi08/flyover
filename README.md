# Flyover

Find where a recording was made from the planes in its background.

Give Flyover a video or audio file, a rough time and a rough place. It looks for faint aircraft,
matches the way their pitch falls against historical flight tracks, and returns a map of the most
likely spots, how confident it is, and which aircraft matched. When the match isn't convincing it
says "not enough evidence".

**Status: early, and it usually has no answer.** Version 3 searches with airliners as well as propeller planes. In a
one-time test on 19 real one-hour recordings kept aside, it named a place for one, correctly. The newer search was
tested once on seven new places, three hours each: it named two, both within 100 m, even with only "somewhere in the
US" as a hint, and gave no answer for the other five. See the results below.

## Inspiration

This project was inspired by a video from the YouTube channel colsto, which showed that faint aircraft
sounds in a recording can reveal where it was made. The general approach (Doppler curves matched to ADS-B
tracks, with several flyovers scored together) comes from that video. The code here is my own
implementation, and colsto is not affiliated with this project. Video: https://www.youtube.com/watch?v=UytYrhYLOKI

## What this project adds

- Rough or unknown time and location as real inputs, handled with probabilities
- Confidence that is measured, not made up, plus the ability to say "not enough evidence"
- A benchmark on recordings with known locations

## Does it work? Real recordings

### The newest search, on seven new places

| Sound | Place hint | Named, all right | Wrong | No answer | Named with a wrong day |
|---|---|---|---|---|---|
| 3 hours | 50 km | 2 of 7 | 0 | 5 | 0 of 14 |
| 3 hours | contiguous US | 2 of 7 | 0 | 5 | 0 of 7 |
| 1 hour | 50 km | 1 of 21 | 0 | 20 | 0 of 42 |
| 1 hour | contiguous US | 0 of 21 | 0 | 21 | 0 of 21 |

Start time known to ± 2.5 minutes. "Wrong day" is the same sound with flights from another day. Details and limits:
[results/real/README.md](results/real/README.md).

### Version 3, the search before it

One-hour public recordings at known places (Eclipse Soundscapes on Zenodo, April 2024). The
planes were found in the sound automatically. "Right" means the true place lies inside the radius Flyover stated, or
within 1 km.

| Place hint | Start time | Kept aside (19) | Named with flights from a wrong day | Tuning (14) |
|---|---|---|---|---|
| 50 km | ± 2.5 min | 1 right, 0 wrong, 18 no answer | 0 of 31 | 9 right, 0 wrong, 5 no answer |
| 50 km | ± 5 min | 1 right, 0 wrong, 18 no answer | 0 of 18 | not run |
| 50 km | ± 30 min | 0 right, 0 wrong, 19 no answer | 0 of 18 | 9 right, 0 wrong, 5 no answer |
| 50 km | ± 120 min | 0 right, 0 wrong, 19 no answer | 0 of 18 | not run |
| contiguous US | ± 2.5 min | 0 right, 1 wrong, 18 no answer | not run | 6 right, 0 wrong, 8 no answer |

- **Tuning recordings look much better than the test, so don't expect their numbers.** Their sites were also used to
  build the detector, and they have more clear engine tones: 11 of 14 have four or more, against 5 of the 19 kept aside.
- **Whole-US answers aren't trusted yet.** The only one version 3 named was wrong, 3,694 km off. The newer search got both
  of its whole-US answers right, but two are few, so the app still shows such places as possible, not confirmed.
- **Silence helps, on the tuning recordings only.** Counting planes that should have been heard but weren't gave 9 right
  and 0 wrong. Without it: 8 right and 1 wrong.
- All rows, errors and radii: [results/real/table.md](results/real/table.md).

What helps most: a long recording (three hours did better than one), outdoors in a quiet place near an airport, an area, and an exact
start time.

## Simulated results for the first search (M0)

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

1. Falling engine tones and the ripple of a jet's roar are found in the sound. Each gives the moment a plane was
   closest and its distance divided by its speed; clear tones also give the speed.
2. Every plane in the flight data leaves a mark on each place it passes: when its closest point would be heard there,
   how far away it was and how fast it flew.
3. For every place and start time, all heard planes are compared with those marks together. A heard plane may be missing
   from the flight data. A plane that should have been heard but wasn't counts against the place.
4. Each heard tone is traced point by point. Every good candidate, up to 200,000 of them, is moved to where the exact
   curves of its planes' recorded paths fit those traces best.
5. At the 600 best places Flyover listens for every other recorded plane too, along the curve it would have made there.
   Planes too faint to be noticed on their own add up: at the right place many of them are a bit louder than chance.
6. The recording is cut up between its planes, put in another order and searched again, 20 times (8 for a long time span). If luck does nearly as well as the real
   recording, the answer is "not enough evidence".

## For developers

```
pip install -e ".[dev,data]"
make test
```

Python handles audio, fitting and evaluation. The search is compiled with Numba.
Flight data lives outside the repository; see `make data`.

| Path | What it is |
|---|---|
| `src/flyover/physics.py` | What a listener hears, and the flyover fit |
| `src/flyover/ingest.py`, `tracks.py` | adsb.lol daily archive to Parquet, and tracks on a 5 s step |
| `src/flyover/everywhere.py` | The search: what every place would have heard, and the check against luck |
| `src/flyover/curves.py` | Fitting each plane's exact curve to the traced tones |
| `src/flyover/listen.py`, `along.py` | Listening for every recorded plane around the best places |
| `src/flyover/audio/` | Reading sound, finding and measuring flyovers, finding cuts |
| `src/flyover/api.py`, `app/` | The desktop app and what it calls |
| `src/flyover/search.py`, `score.py`, `locate.py`, `patches.py` | The first search, for propeller planes only |
| `src/flyover/places.py`, `terrain.py` | Time and place hints, ground elevation |
| `src/flyover/sim.py`, `experiments/` | Simulated recordings and the milestone experiments |
| `results/` | Every published result, simulated and real kept apart |
| `docs/` | Assumptions and tradeoffs, for the search, the audio and the app |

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
