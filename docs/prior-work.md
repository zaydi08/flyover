# What other locators do, and what it means for Flyover

Read on 2026-12-26. Zayd asked for the source of other projects to be studied for their methods, which replaces the
build prompt's "READMEs only" rule. Ideas are described in our own words here. No code was copied or ported, and it
shouldn't be. Nothing below was rerun by us: every result is the other project's own claim.

## Which planes they use

The method in colsto's video removes known jets, and the two matched aircraft were a Pilatus PC-12 and a King Air 350,
both turboprops (as reported by [digitalis-p](https://github.com/digitalis-p/doppler-locate), which reproduced it). We
could not read the video itself. Every project below also locates with propeller planes, turboprops or helicopters.
[digitalis-p](https://github.com/digitalis-p/doppler-locate) let jets in as an experiment: the right pair stayed first,
the flight pairs grew 2.9 times, and the best pair with a jet came eighth.

## What they report on real recordings

| Project | Licence | Result on real recordings |
|---|---|---|
| [Sixteen1-6](https://github.com/Sixteen1-6/Aircraft-Doppler-Geolocation) | MIT | Sealed test, sound and date only: 23 of 67 located, none wrong, all within 750 m. Of 20 ordinary hours, 3. Of 43 recordings by others, 36 of them phones in crowds, none |
| [mojomast](https://github.com/mojomast/hermes-aircraft-doppler-geolocation) | MIT | Held out, ± 30 s and 15 km: 1 of 14 within 3 km from tones; 2 of 18 with the jet method added |
| [dreamiurg/geodoppler](https://github.com/dreamiurg/geodoppler) | MIT | 2 of 22 good answers, later 4 blind ones that checked out and 2 confident wrong ones |
| [oaydas](https://github.com/oaydas/doppler-geolocation) | MIT | 10 blind: 1 located right, 1 located about 70 km wrong |
| [digitalis-p](https://github.com/digitalis-p/doppler-locate) | MIT | The video's recording, 67 m; could not reproduce its single-plane case |
| [LarsArtmann/dopplertrack](https://github.com/LarsArtmann/dopplertrack) | MIT | The video's recording (32 m) and a 12-hour eagle camera (627 m); a railway camera failed |
| [mathpernias](https://github.com/mathpernias/locate-doppler) | none found | Two recordings, 30 to 80 m, also used for tuning |
| [benjaminchristie](https://github.com/benjaminchristie/doppler-locate) | MIT | The video's recording; otherwise simulated |
| [D3nFaina](https://github.com/D3nFaina/sound-geolocator) | MIT | No accuracy figure on real recordings |
| [audio2loc](https://github.com/EthanJamesLew/audio2loc) | none found | Simulated sound only |
| [DopplerGPS](https://github.com/dyneresearch/DopplerGPS) | MIT | Simulated sound only |

A paper, [AircraftWitness](https://arxiv.org/abs/2611.08791), tested three locators blind. The best placed clear-pass
clips within 1 km at 4 of 24 new places. In an exploratory check it found no hit on any of 120 clips whose closest
aircraft was a jet.

## What the best one does that Flyover doesn't

1. **Uses every plane.** Up to 16 passes together; Flyover keeps the 3 clearest. In its sealed test it located 21 of 27
   recordings with four or more explained passes, 2 of 5 with three, and 0 of 35 with two or fewer.
2. **Measures luck in the same search.** The wrong places it finds show how good a chance match gets. "Located" needs a
   score that luck reaches in at most 1 of 50 recordings, a clear lead over any place 2 km away, and two different
   planes. mathpernias instead repeats the search at impossible hours.
3. **Prices each match by how common it is.** It lays 100,000 random planes of that day on each heard line, so a short or
   flat line that anything fits is worth almost nothing.
4. **Follows bent curves.** It traces the line through turns and matches the real path, instead of filtering first by a
   straight-pass fit. benjaminchristie and mathpernias do this too. A turning plane is close to unique.
5. **Uses helicopters and engine type.** Flyover leaves helicopters out. Harmonic spacing separates four-cylinder,
   six-cylinder and turboprop engines, which rules out some matches.
6. **Can read the clock from mains hum** (optional). It raised 23 located to 29, though only 1 of the 6 was from a kind
   of recorder it wasn't developed on.

## Silence as evidence

Flyover doesn't use it yet. Most of the others do, in two forms:

- **Hard rule**, as in the video: drop a place if another plane came close between the two matched ones. D3nFaina uses 3.5 km for
  propellers and 6 km for jets, audio2loc 2 and 4 km. It fails when a plane passes unheard: dedopplicate found it threw
  out 474 of 492 correct-city matches in Las Vegas, and now skips it under busy skies.
- **Soft penalty** (Sixteen1-6): the odds of hearing each plane come from its distance, height angle and speed, measured
  at known places. Each unheard plane costs the logarithm of the chance of missing it, so a near one costs a lot and a
  far one almost nothing. This fits step 7 of the build prompt.

A quiet 15 minutes counts against spots under a busy approach, but only as far as this recording could have heard those
planes. Phones among people heard about a quarter of what a recorder in a quiet place hears.

## Airliners

Atmospheric absorption by our own ISO 9613-1 calculation (20 °C, 50% humidity): 0.3 dB per km at 100 Hz, 10 at 2 kHz, 30
at 4 kHz. Propeller tones carry for kilometres. A fan tone at 2 to 4 kHz loses 100 to 300 dB over the 10 km from
cruising height, so only airliners near an airport can be used by tone.

Ways to use them, none proven to locate a recording by itself:

- **Fan tones** above 1 kHz. Papers follow them in flyover recordings
  ([DAGA 2024](https://pub.dega-akustik.de/DAGA_2024/files/upload/paper/626.pdf)), and geodoppler saw clean curves from
  jets on approach, but skips them because dozens fly the same path.
- **Ground reflection.** The roar and its echo off the ground interfere, and the spacing changes through the pass
  (Lo and Ferguson, 2003). mojomast uses it: two recordings under an approach went to 0.19 and 0.33 km, but those were
  tuning recordings, and the held-out gain was small.
- **Loudness.** Two projects check that the roar rises whenever a jet should pass. They use it only to support a place.

Our inference: planes on one approach path sound alike along it, so airliners alone need a known start time and several
passes. A 33-second clip will rarely hold even one full pass.

## Other free flight records

| Source | Account or cost | Reaches back to | Use to us |
|---|---|---|---|
| adsb.lol `prod` (used now) | none, ODbL | 2023 | About 5 s to 20 s between points |
| adsb.lol `mlatonly` (planes placed by several receivers) | none, ODbL | present for Apr 2024 and Dec 2026, absent on 15 June 2025 | Measured below: almost nothing new |
| adsb.lol `staging` | none, ODbL | same days checked | Measured below: a backup if `prod` is short |
| [ADS-B Exchange samples](https://www.adsbexchange.com/data-products/sample-data/) | free for the 1st of each month only; terms to be read before use | 2020 at full rate, 2016 at one a minute | A second opinion on those days |
| [OpenSky history](https://openskynetwork.github.io/opensky-api/trino.html) | application; universities, governments and aviation authorities only | 2013 | Not open to a private person without a licence |
| Flightradar24 (used in the video) | paid | not checked | Reported to have the plane adsb.lol lacked in the video's single-plane example |

Measured on aircraft that aren't known jets, below 18,000 ft, in a box around the contiguous US:

| Day | `prod` | `mlatonly`, not in `prod` | Extra flying time |
|---|---|---|---|
| 6 April 2024 | 22,538 aircraft | 0 | under 0.01% |
| 14 December 2026 | 16,257 aircraft | 52 | 0.2% |

`staging` on 6 April 2024 had 2 aircraft that `prod` lacked. No free source found fills the gap for small planes that
send no position, so a heard plane with no match has to stay an ordinary outcome.
