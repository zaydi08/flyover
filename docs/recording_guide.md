# How to record test clips

Flyover needs recordings where the true location is known. They show whether it works on real sound, and
they are the only way to check that its confidence is honest.

## In short

1. Go outdoors near a small airport with propeller traffic, on a calm day.
2. Record 10 to 60 minutes in one take, without pausing. Leave the phone still.
3. Write down exactly where you were and when you pressed record.
4. Send the original file, not a copy from a chat app.

## Where and when

- **Pick a small airport** with a busy pattern or a flight school. Stand 1 to 3 km to the side of the runway's
  extended centre line. Directly underneath is less useful, because the left and right sides look the same.
- **Check that planes are being tracked.** Open <https://adsb.lol> and confirm that low planes show up with
  a tail number. If the planes you hear are not on the map, choose another place: Flyover can't match a
  plane that isn't in the data.
- **Go when it is calm.** Wind on the microphone covers the low notes that matter. Aim for a light breeze or less.
- **Stay away from** main roads, generators, air conditioners, running water and music.
- **Stay on public land** or somewhere you have permission to be, outside the airport fence.
- Include some **quiet places with no planes** as well. The right answer for those is "not enough evidence",
  and that needs testing too.

## Before you press record

- Leave the phone's clock on automatic time. Take a screenshot of <https://time.gov> next to the phone's clock if you can,
  because a one-minute search window needs a clock that is right to a few seconds.
- Use the best quality setting. On an iPhone: Settings > Apps > Voice Memos > Audio Quality > Lossless.
- Turn off anything that cleans up the sound, such as voice isolation or "enhance recording". Those tools treat a
  distant plane as noise and remove it.
- Turn on airplane mode, so that a call doesn't interrupt the take.

## While recording

- Put the phone on something soft and still, with the microphone uncovered. Shelter it from wind without covering it.
- Don't walk around. The method assumes a listener who stays in one place.
- Don't pause, trim or join takes. The gap between two planes is the strongest clue there is, and a cut
  destroys it.
- Say the time out loud at the start, for example "recording at three fourteen and twenty seconds".
- For planes you notice, note the time and the direction. This helps check the matches later.

## What to write down

One line for each recording, in `truth.csv`:

| Column | Example | Notes |
|---|---|---|
| `file` | `2026-12-28_field_a.m4a` | the original file name |
| `lat`, `lon` | `41.87811, -87.62980` | drop a pin in a maps app and copy five decimals |
| `start_utc` | `2026-12-28T21:14:20Z` | when recording started, in UTC |
| `clock_error_s` | `2` | how far off the clock might be |
| `place` | `field_a` | same name for every recording made within 5 km |
| `device` | `iPhone 15, Voice Memos` | |
| `planes_heard` | `3` | `0` for a quiet recording |
| `notes` | `light wind, dog barking` | |

**Keep `truth.csv` outside the folder that holds the recordings.** The locator must never read it. Only the
scoring step does, after the answers are written. Don't put these files on GitHub if they show where you live.

## How many

| Purpose | Recordings |
|---|---|
| First real result | 1, with at least 2 clear propeller planes |
| Tuning | about 5, from 2 places |
| Final test | about 10, from at least 3 **other** places on **other** days |
| No aircraft | about 5 |

These are starting points, not proven sample sizes. With 10 test recordings, a 90% region that is right 9 times
out of 10 can't be told apart from one that is right 7 times out of 10, so more is better.

Places and days are split before any tuning, so a test location never influences the settings.

## Short clips

You don't need to record short clips. One-minute inputs are cut out of the long recordings, around a flyover, so
the same plane can be tested with both a short and a long input. Clips inherit the split of the recording they
came from.

## Only your own recordings

Use sound that you recorded, or that you have permission to analyze. If other people can be heard talking, ask
them first.
