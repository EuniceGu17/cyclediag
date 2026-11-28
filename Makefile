PYTHON := .venv/bin/python

.PHONY: install test clean e1-pilot e1-full

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest -q

e1-pilot:
	$(PYTHON) experiments/e1_ess_comparison.py --reps 50

e1-full:
	$(PYTHON) experiments/e1_ess_comparison.py --reps 500

clean:
	rm -rf results/figures results/tables
	mkdir -p results/figures results/tables
