DATA ?= $(HOME)/flyover-data
PY ?= python3

.PHONY: test lint data m0 audio-bench detect-bench
test:
	$(PY) -m pytest -q
lint:
	ruff check . && ruff format --check .
data:
	$(PY) experiments/fetch.py --data $(DATA) --days 2026-07-15 2026-07-16 2026-12-23 2026-12-24
m0:
	$(PY) experiments/m0.py --data $(DATA) --days 2026-07-15 2026-07-16 --trials 40 --out results/m0/typical-a.jsonl
	$(PY) experiments/m0.py --data $(DATA) --days 2026-07-15 2026-07-16 --trials 60 --first 40 --times "1 min" "30 min" "2 h" --out results/m0/typical-b.jsonl
	$(PY) experiments/m0_table.py
audio-bench:
	$(PY) experiments/audio_bench.py -n 100
detect-bench:
	$(PY) experiments/detect_bench.py --data $(DATA)/aerosonicdb
