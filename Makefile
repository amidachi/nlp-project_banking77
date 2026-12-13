PYTHON ?= python

.PHONY: check report reproduce

check:
	$(PYTHON) -m unittest -v test_robustness
	$(PYTHON) kazakh_pilot.py --evaluation --results results/kazakh_pilot
	$(PYTHON) robustness_summary.py --check

report:
	$(PYTHON) report.py

reproduce:
	$(PYTHON) prepare.py
	$(PYTHON) run_experiment.py
	$(PYTHON) routing_analysis.py
	$(PYTHON) extended_benchmark.py
	$(PYTHON) modern_benchmark.py --model qwen3
	$(PYTHON) modern_benchmark.py --model embeddinggemma
	$(PYTHON) modern_benchmark.py --model jina-v5
	$(PYTHON) routing_analysis.py --results results/modern/qwen3
	$(PYTHON) routing_analysis.py --results results/modern/embeddinggemma
	$(PYTHON) routing_analysis.py --results results/modern/jina-v5
	$(PYTHON) extended_benchmark.py --modern --threads 4
	$(PYTHON) kazakh_benchmark.py --threads 4 --check-encoding
	$(PYTHON) kazakh_benchmark.py --threads 4
	$(PYTHON) diagnostics.py
	$(PYTHON) robustness_inputs.py --threads 4
	$(PYTHON) robustness_benchmark.py --threads 2
	$(PYTHON) robustness_benchmark.py --legacy --threads 2
	$(PYTHON) robustness_summary.py
	$(PYTHON) report.py
