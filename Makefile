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

.PHONY: e3-pilot e3-full

e3-pilot:
	$(PYTHON) experiments/e3_cycle_dose_response.py --quick

e3-full:
	$(PYTHON) experiments/e3_cycle_dose_response.py --reps 50 --cycle-length 500 --phi 0.3

.PHONY: e4-real
# Run: make e4-real TRACE_CSV=/absolute/path/to/dense_trace.csv
e4-real:
	@test -n "$(TRACE_CSV)" || (echo "Provide TRACE_CSV=/actual/path/to/dense_trace.csv"; exit 2)
	$(PYTHON) experiments/e4_real_trace.py --trace-csv "$(TRACE_CSV)" --out-dir results/e4

.PHONY: demo

demo:
	mkdir -p results
	$(PYTHON) -m jupyter nbconvert --to notebook --execute examples/demo.ipynb \
		--output demo_executed.ipynb --output-dir results \
		--ExecutePreprocessor.timeout=600
