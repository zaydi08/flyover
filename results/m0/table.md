Simulated listeners, real flight tracks. Made by `experiments/m0_table.py`.

| Flyovers | Time | Place | True spot first (95% range) | Right plane first | 90% region, km² (median) | Truth inside 90% region | Trials | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | ± 1 min | 50 km | 80% (71% to 87%) | 94% | 0.4 | 93% | 100 | works |
| 1 | ± 1 min | state | 64% (54% to 73%) | 73% | 3.3 | 96% | 100 | shaky |
| 1 | ± 1 min | contiguous US | 16% (10% to 24%) | 18% | 130 | 95% | 100 | fails |
| 1 | ± 30 min | 50 km | 49% (39% to 59%) | 68% | 5.1 | 92% | 100 | shaky |
| 1 | ± 30 min | state | 17% (11% to 26%) | 25% | 94 | 94% | 100 | fails |
| 1 | ± 30 min | contiguous US | 0% (0% to 4%) | 1% | 1,900 | 94% | 100 | fails |
| 1 | ± 2 h | 50 km | 33% (25% to 43%) | 47% | 12 | 92% | 100 | fails |
| 1 | ± 2 h | state | 5% (2% to 11%) | 12% | 305 | 95% | 100 | fails |
| 1 | ± 2 h | contiguous US | 0% (0% to 4%) | 0% | 7,000 | 93% | 100 | fails |
| 1 | ± 6 h | 50 km | 15% (7% to 29%) | 28% | 81 | 95% | 40 | fails |
| 1 | ± 6 h | state | 0% (0% to 9%) | 2% | 743 | 95% | 40 | fails |
| 1 | ± 6 h | contiguous US | 0% (0% to 9%) | 0% | 837,000 | 98% | 40 | fails |
| 2 | ± 1 min | 50 km | 94% (88% to 97%) | 96% | under 0.1 | 91% | 100 | works |
| 2 | ± 1 min | state | 93% (86% to 97%) | 95% | under 0.1 | 93% | 100 | works |
| 2 | ± 1 min | contiguous US | 92% (85% to 96%) | 93% | under 0.1 | 93% | 100 | works |
| 2 | ± 30 min | 50 km | 95% (89% to 98%) | 96% | under 0.1 | 94% | 100 | works |
| 2 | ± 30 min | state | 93% (86% to 97%) | 94% | under 0.1 | 93% | 100 | works |
| 2 | ± 30 min | contiguous US | 89% (81% to 94%) | 90% | under 0.1 | 94% | 100 | works |
| 2 | ± 2 h | 50 km | 95% (89% to 98%) | 97% | under 0.1 | 93% | 100 | works |
| 2 | ± 2 h | state | 91% (84% to 95%) | 94% | under 0.1 | 92% | 100 | works |
| 2 | ± 2 h | contiguous US | 82% (73% to 88%) | 83% | under 0.1 | 93% | 100 | works |
| 2 | ± 6 h | 50 km | 98% (87% to 100%) | 95% | under 0.1 | 95% | 40 | works |
| 2 | ± 6 h | state | 90% (77% to 96%) | 90% | under 0.1 | 92% | 40 | works |
| 2 | ± 6 h | contiguous US | 80% (65% to 90%) | 80% | under 0.1 | 98% | 40 | works |
| 3 | ± 1 min | 50 km | 97% (91% to 99%) | 98% | under 0.1 | 95% | 97 | works |
| 3 | ± 1 min | state | 97% (91% to 99%) | 97% | under 0.1 | 95% | 97 | works |
| 3 | ± 1 min | contiguous US | 97% (91% to 99%) | 97% | under 0.1 | 97% | 97 | works |
| 3 | ± 30 min | 50 km | 97% (91% to 99%) | 97% | under 0.1 | 96% | 97 | works |
| 3 | ± 30 min | state | 97% (91% to 99%) | 97% | under 0.1 | 96% | 97 | works |
| 3 | ± 30 min | contiguous US | 97% (91% to 99%) | 97% | under 0.1 | 96% | 97 | works |
| 3 | ± 2 h | 50 km | 97% (91% to 99%) | 97% | under 0.1 | 97% | 97 | works |
| 3 | ± 2 h | state | 96% (90% to 98%) | 96% | under 0.1 | 97% | 97 | works |
| 3 | ± 2 h | contiguous US | 95% (88% to 98%) | 95% | under 0.1 | 96% | 97 | works |
| 3 | ± 6 h | 50 km | 100% (91% to 100%) | 100% | under 0.1 | 97% | 37 | works |
| 3 | ± 6 h | state | 100% (91% to 100%) | 100% | under 0.1 | 97% | 37 | works |
| 3 | ± 6 h | contiguous US | 95% (82% to 99%) | 95% | under 0.1 | 95% | 37 | works |
