# Seven new places

A one-time test of the search that also checks places against the sound (`exact.py`) and of the finder that adds up all of a
plane's tones (`audio/together.py`). Real sound: seven Eclipse Soundscapes sites (Zenodo, April 2024, CC BY 4.0), three hours
each, never used before. All code and limits were frozen in commit c367492 before the first search. Start time known to
± 2.5 minutes, 10 shuffled copies. "Wrong day" means the same sound with flights from 24 hours before or after (50 km) or
after (US). Any place named then is wrong.

| Sound | Place hint | Named, all right | Wrong | No answer | Named with a wrong day |
|---|---|---|---|---|---|
| 3 hours | 50 km | 2 of 7 | 0 | 5 | 0 of 14 |
| 3 hours | contiguous US | 2 of 7 | 0 | 5 | 0 of 7 |
| 1 hour | 50 km | 1 of 21 | 0 | 20 | 0 of 42 |
| 1 hour | contiguous US | 0 of 21 | 0 | 21 | 0 of 21 |

- The two places named from three hours were 78 to 85 m off, over 50 km and over the whole US alike.
- **It is not a big step in how often there is an answer.** Version 3's finder and rules on the same sound named 1 of 7 (3 hours) and
  1 of 21 (1 hour) at 50 km, and 1 of 7 and 0 of 20 over the whole US, also without a wrong one.
- In the other five sites the sound holds too few planes that can be matched. In four single hours, the right place came
  first after the check but luck could not be ruled out (2 to 5%), so nothing was named.
- One hour of one site (24718074) was only listened to after the other searches had been looked at. The code was the same.
- The rows in `new-search-1-hour.jsonl` and `new-search-3-hours.jsonl` come from running the test again with the committed script and
  the frozen search. All 135 searches of the first run came out the same, except the five that now include that late hour,
  which still name nothing. They read as [table.md](table.md) through `experiments/real_table.py`.
- Seven sites are few. These sites are used up now: another change needs new ones.

To run it again: `experiments/eclipse_passes.py` listens to the sound, and `experiments/real.py --sound DIR` searches, with `--join` for
three hours at once. The true places come from each Zenodo record and stay out of this repository.

# Version 3.2 on 24 new places

A one-time test at commit 76bee60: 24 one-hour daytime recordings from Eclipse Soundscapes (Zenodo, 6 to 10 April 2024,
CC BY 4.0), drawn at random from sites no version was built or tested on. The planes were found automatically and nothing
was adjusted by hand. The app was given the start time from the file name and a 50 km circle around a point up to 35 km
from the true place. "Right" means the true place is inside the stated radius or within 1 km.

- **1 right, 1 wrong, 22 no answer.** Right: 0.56 km off, stated radius 0.23 km, 4 planes, score 10.7. Wrong: 8.1 km off,
  stated radius 0.23 km, 2 planes, score 11.6.
- Of the 22, 15 had not enough evidence, 4 no usable plane, 2 lost every find to a suspected cut, and 1 had no flight data.
- With flights from another day, 0 of 24 named a place. Seven of those couldn't be searched, for the same reasons as above.
- Volunteers typed in the places, so one can be mistaken. That wasn't checked for the wrong answer, so it counts as wrong.
- The test from the date alone over the whole US was stopped before any of its 12 searches finished. Version 3.1 was
  stopped early on the same recordings, so the two versions can't be compared on them.
- Rows: `version-3.2-24-places.jsonl`. Test `A` is the right day and `C` another day. These places are used up as a test.

# The video clip

`video-clip.png` is version 3.2 on a Mac with the one-hour test clip from the video in the main README, given only its date
and the contiguous US: one place listed, about 90 m from the true spot, "possible, not confirmed", four planes matched. An
earlier run of the same version on another machine matched three planes and gave the same place and label (score 9.3, 10
needed). The clip was also used while building 3.2.
