PYTHON := .venv/bin/python

.PHONY: install test clean e1-pilot e1-full e2-pilot e2-full benchmark

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest -q

e1-pilot:
	$(PYTHON) experiments/e1_ess_comparison.py --reps 50

e1-full:
	$(PYTHON) experiments/e1_ess_comparison.py --reps 500

e2-pilot:
	$(PYTHON) experiments/e2_acf_benchmark.py --quick

e2-full:
	$(PYTHON) experiments/e2_acf_benchmark.py --reps 7

benchmark: e2-full

clean:
	rm -rf results/figures results/tables
	mkdir -p results/figures results/tables
