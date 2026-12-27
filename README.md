# Flyover

Flyover estimates where a recording was made from the planes in its background.

As a plane passes, its engine tones fall in pitch. How far and how fast they fall depends on the plane's path and on
where the listener stands. Flyover finds these faint tones in a video or audio file, compares them with recorded flight
tracks, and maps the most likely places. If the match could be luck, it says "not enough evidence".

It is a desktop app for Mac and covers the contiguous US.

## Results

**It works on a real video.** Given the one-hour test clip from the [video below](#credits), only its date and "contiguous
US", version 3.2 searched the whole country in about five minutes on a Mac and listed a single place, about 90 m from the
true spot. Four recorded planes matched the sound: two airliners and two propeller planes. The app labels the result
"possible, not confirmed", because a search that wide needs even stronger evidence. The clip was also used while building
3.2, so it shows that the method works, not how often.

![Flyover 3.2 on a Mac: the whole contiguous US searched, one place found on Long Island](results/real/video-clip.png)

**Unseen real recordings, version 3.2.** 24 one-hour recordings from places never used during development, run once with
the code frozen beforehand, the start time given and a 50 km search circle:

| Named correctly | Named wrongly | No answer | Named with flights from the wrong day |
|---|---|---|---|
| 1 of 24 | 1 | 22 | 0 of 24 |

The correct one was 0.56 km off and the wrong one 8.1 km. Both claimed a radius of 0.23 km, so the stated radius can be too
small. A test from the date alone over the whole US was stopped before any search finished.

**Unseen real recordings, version 3.1.** Seven other places never used during development, with the code frozen
beforehand and the start time known to ± 2.5 minutes:

| Sound | Search area | Named correctly | Named wrongly | No answer |
|---|---|---|---|---|
| 3 hours | 50 km circle | 2 of 7 | 0 | 5 |
| 3 hours | contiguous US | 2 of 7 | 0 | 5 |
| 1 hour | 50 km circle | 1 of 21 | 0 | 20 |
| 1 hour | contiguous US | 0 of 21 | 0 | 21 |

The two places named from three hours were 78 to 85 m off. With flight data from the wrong day, where any named place would
be false, 0 of 84 searches named one.

**Development recordings, version 3.2.** The current version named 11 of 14 one-hour recordings in a 50 km circle and
7 of 14 over the whole contiguous US, with none wrong. These recordings were used to build it, so the
unseen tests above are the fair measure.

Every test row, including the misses, is in [results/](results/).

## Hard parts

- **Searching a whole country for a whole day.** 24 hours of US flights is about 35 million track points. The search
  skips only places that provably can't win. It takes 43 s on a 4-core machine, before the check against luck.
- **Using planes too faint to notice.** At each of the 600 best places, Flyover predicts the exact pitch curve of every
  recorded plane nearby and measures the sound along it. One faint airliner proves little, but many together separate
  the true place from the wrong ones.
- **Matching real flight paths.** Up to 200,000 candidate places are fitted to the curves of the planes' recorded paths,
  including the time sound takes to arrive and an error in the recording's clock.
- **Knowing when not to answer.** The recording is cut up between its planes, rearranged and searched again. A place is
  named only if these copies show less than a 1% chance of luck.
- **Making flight data small.** A day of worldwide tracks is 3 to 4 GB. Flyover cuts it to a US file of 70 to 150 MB.

## What failed, and what changed

- **Confident wrong answers.** An early version was 97% sure of a place 1,376 km from the truth. That led to the check
  against luck.
- **A wrong answer over the whole US.** Version 3 named one place 3,694 km off. Wide searches now need stronger evidence.
- **Three numbers per plane weren't enough.** Closest time, distance and speed fit too many places. Flyover now compares
  the whole pitch curve.
- **A real plane beyond the limit.** Version 3.1 missed the video's test clip because one plane passed 6.1 km away and
  the limit was 6 km. Propeller planes now count out to 10 km.

## Limits

- Most recordings get no answer, and a named place can still be wrong. Short clips rarely hold enough planes.
- Planes missing from the flight data can't be matched, and loud places hide the rest.
- Long outdoor recordings in a quiet place near an airport, with an exact start time, work best.

## How it works

1. Find and trace the falling engine tones in the sound.
2. Work out what every place would have heard from the recorded flights, and score all planes together.
3. Fit the best candidates to the planes' exact pitch curves.
4. Listen for every other recorded plane at the best places.
5. Repeat the search on rearranged copies of the sound, then name a place or decline.

The code is Python, with the search compiled by Numba.

## Run it

```
pip install -e ".[dev,data]"
make test
```

| Path | What it is |
|---|---|
| `src/flyover/audio/` | Finding, tracing and measuring planes in sound |
| `src/flyover/everywhere.py` | The search and the check against luck |
| `src/flyover/curves.py`, `listen.py` | Exact curves, and listening for faint planes |
| `src/flyover/ingest.py`, `flights.py` | Flight data |
| `src/flyover/api.py`, `app/` | The desktop app |
| `experiments/`, `results/` | Tests and their results |

## Responsible use

Finding where a recording was made can reveal where someone lives. Use Flyover only on recordings you made or have
permission to analyze. It takes files only, never links.

## Credits

Inspired by [this video by colsto](https://www.youtube.com/watch?v=UytYrhYLOKI), which showed the approach. The code is
an independent implementation, and colsto is not affiliated with it.

Flight tracks: [adsb.lol](https://adsb.lol), [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). Aircraft types:
tar1090-db. Test recordings: Eclipse Soundscapes on Zenodo, CC BY 4.0. Terrain: Copernicus DEM GLO-90, © DLR e.V.
2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA; all
rights reserved. Cities: [GeoNames](https://www.geonames.org/), CC BY 4.0. State outlines: US Census Bureau, through
us-atlas (ISC). Street map: [OpenFreeMap](https://openfreemap.org/), © OpenMapTiles, data from
[OpenStreetMap](https://www.openstreetmap.org/copyright).

Code: [MIT](LICENSE).
