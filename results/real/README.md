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
