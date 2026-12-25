# SPDX-License-Identifier: MIT
# Copyright (c) 2026 JuniorCloud LLC (cloudcover95).
# BitNet-mlx Local-First Apple Silicon & JuniorOS Gate (zero Docker, model_pull=false).

PYTHON ?= python3

.PHONY: install test lint clean build run gate selftest mlx-pytest

install:
	pip install --upgrade pip
	pip install -e .[dev]

lint:
	ruff check src/ tests/ run_offline_blackbox.py

test:
	pytest tests/ -v --tb=short

selftest:
	OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 $(PYTHON) src/bitnet_mlx/t5f_viability_gate.py --selftest
	PYTHONPATH=src $(PYTHON) src/bitnet_mlx/core/trit_pack_front.py --selftest
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.evaluation.bench_pipe --selftest
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.evaluation.engine_metrics --selftest
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.core.trit_pack_4b --selftest
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.templates.recipe_engine --selftest
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.inference.i2sd_loopback --selftest
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.inference.bitnetd_loopback --selftest
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.templates.swarm_recipe --selftest
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.swarm.coach_runner --selftest

mlx-pytest:
	@if $(PYTHON) -c "import mlx.core, pytest" >/dev/null 2>&1; then \
		PYTHONPATH=src $(PYTHON) -m pytest -q tests/test_core.py; \
	else \
		echo '{"mlx_pytest":"SKIPPED_NO_MLX_IN_ACTIVE_VENV","stdlib_t5f_gate":"ACTIVE"}'; \
	fi

gate: selftest mlx-pytest

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +

build: clean
	$(PYTHON) -m build

run:
	$(PYTHON) run_offline_blackbox.py
