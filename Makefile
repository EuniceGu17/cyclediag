PYTHON := .venv/bin/python

.PHONY: install test clean

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	$(PYTHON) -m pytest -q

clean:
	rm -rf results/figures results/tables
	mkdir -p results/figures results/tables