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
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.core.prequant_inference --selftest
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.core.rope_rotary
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.core.sha_trit_tags
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.inference.trit_kv_cache
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.web3node_platform
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.mcp_stdio --selftest
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.core.connectivity_bridges --selftest
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.evaluation.mlx_metal_verify --selftest
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.core.trit256_c11 --selftest
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.evaluation.compute_envelope --selftest
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.package_status --selftest
	PYTHONPATH=src $(PYTHON) -m bitnet_mlx.evaluation.trit256_adversarial --selftest
	PYTHONPATH=src $(PYTHON) -m unittest tests/test_connectivity_tanimoto.py tests/test_gaia_vector_proof.py tests/test_trit256_c11.py tests/test_compute_envelope.py tests/test_v00_lean_package.py tests/test_trit256_adversarial.py tests/test_bitnet_web3node_modern.py -v

mlx-pytest:
	@if PYTHONPATH=src $(PYTHON) -c "from bitnet_mlx.evaluation.mlx_metal_verify import probe_metal_device_ffi; assert probe_metal_device_ffi()['metal_ffi_device_present']; import mlx.core as mx; assert mx.metal.is_available()" >/dev/null 2>&1; then \
		PYTHONPATH=src:. $(PYTHON) -m bitnet_mlx.evaluation.mlx_metal_verify --require-metal; \
	else \
		echo '{"mlx_pytest":"SKIPPED_NO_MLX_OR_METAL_FFI_NULL","stdlib_t5f_gate":"ACTIVE"}'; \
	fi

gate: selftest mlx-pytest

clean:
	rm -rf build/ dist/ *.egg-info .pytest_cache
	find . -type d -name "__pycache__" -exec rm -rf {} +

build: clean
	$(PYTHON) -m build

run:
	$(PYTHON) run_offline_blackbox.py
