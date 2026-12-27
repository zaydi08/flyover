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
| 1 hour | contiguous US | 0 of 20 | 0 | 20 | 0 of 20 |

- The two places named from three hours were 78 to 85 m off, over 50 km and over the whole US alike.
- **It is not a big step in how often there is an answer.** Version 3 on the same sound named 1 of 7 (3 hours, 50 km) and 1 of 21
  (1 hour, 50 km), also without a wrong one.
- In the other five sites the sound holds too few planes that can be matched. In four single hours, the right place came
  first after the check but luck could not be ruled out (2 to 5%), so nothing was named.
- One hour of one site was only listened to after the other searches had been looked at. The code was the same. It was
  left out of the one-hour searches of the whole US, and the three-hour search of the whole US used two hours of that site.
- Seven sites are few. These sites are used up now: another change needs new ones.
