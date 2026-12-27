# SPDX-License-Identifier: MIT
# Root Makefile for atome-astro — mirrors atome-core / atome-mc targets.

SHELL := /usr/bin/env bash
.DEFAULT_GOAL := help

CXX ?= c++
CXXFLAGS_STRICT := -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror -pthread
ATOME_REQUIRE_CXX ?= 0

.PHONY: help build test clippy doc-check cuda-check fmt fmt-check rust-style \
        cuda-style faial-drf opgraph check-all clean

help:
	@printf 'atome-astro targets:\n'
	@printf '  make build       - build workspace (Rust)\n'
	@printf '  make test        - run workspace unit and doc tests\n'
	@printf '  make clippy      - strict clippy -D warnings across all targets\n'
	@printf '  make doc-check   - rustdoc with -D warnings\n'
	@printf '  make fmt         - format all Rust sources\n'
	@printf '  make fmt-check   - check rustfmt formatting\n'
	@printf '  make rust-style  - audit 90-col Rust/TOML style and banners\n'
	@printf '  make cuda-style  - audit 79-col CUDA style and SPDX headers\n'
	@printf '  make faial-drf   - run Faial DRF / NVRTC header-free audit on .cu\n'
	@printf '  make opgraph     - C++20 host emulation + 0-ULP CPU<->CUDA parity\n'
	@printf '  make check-all   - fmt-check, style, clippy, doc-check, cuda-check, test, faial-drf, opgraph\n'
	@printf '  make clean       - remove build artifacts\n'

build:
	cargo build --workspace

test:
	cargo test --workspace

clippy:
	cargo clippy --workspace --all-targets -- -D warnings

doc-check:
	RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

cuda-check:
	cargo check --workspace --all-targets --features cuda

fmt:
	cargo fmt --all

fmt-check:
	cargo fmt --all -- --check

rust-style:
	./scripts/check_rust_style.sh

cuda-style:
	./scripts/check_cuda_style.sh

faial-drf:
	./scripts/check_faial_drf.sh

opgraph:
	@if ! command -v $(CXX) >/dev/null 2>&1; then \
		if [ "$(ATOME_REQUIRE_CXX)" = "1" ]; then \
			echo "error: C++20 compiler '$(CXX)' not found and ATOME_REQUIRE_CXX=1" >&2; \
			exit 1; \
		fi; \
		echo "NOTE: $(CXX) not installed; skipping C++20 opgraph host emulation."; \
		exit 0; \
	fi
	@mkdir -p opgraph/build
	@for cu in crates/*/kernels/*.cu; do \
		echo "==> C++20 syntax check $$cu"; \
		$(CXX) -std=c++20 -x c++ -fsyntax-only -Wall -Wextra -Werror "$$cu"; \
	done
	@echo "==> Compiling C++20 GRRT Woodcock host-emulation parity binary"
	$(CXX) $(CXXFLAGS_STRICT) -Iopgraph/cpp -Icrates/atome-astro-rt/kernels \
		-I../atome-mc/crates/atome-mc-cuda/kernels \
		opgraph/cpp/grrt_emulation_test.cpp -o opgraph/build/grrt_emulation_test
	@echo "==> Running C++20 live .cu emulation vs Rust atome-mc-kernel CPU"
	@set -euo pipefail; \
		cu_out="$$(opgraph/build/grrt_emulation_test)"; \
		echo "$$cu_out"; \
		cu_sha="$$(printf '%s\n' "$$cu_out" | awk -F= '/^ASTRO_CUDA_PPM_SHA256=/{print $$2}')"; \
		cu_red="$$(printf '%s\n' "$$cu_out" | awk -F= '/^ASTRO_CUDA_RED_BITS=/{print $$2}')"; \
		rs_out="$$(cargo run -q -p atome-astro-rt -- --mode parity --width 16 --height 12 --spp 2 --max-steps 384 --seed 0xB1AC401E)"; \
		echo "$$rs_out"; \
		rs_sha="$$(printf '%s\n' "$$rs_out" | awk -F= '/^ASTRO_CPU_PPM_SHA256=/{print $$2}')"; \
		rs_red="$$(printf '%s\n' "$$rs_out" | awk -F= '/^ASTRO_CPU_RED_BITS=/{print $$2}')"; \
		if [ -z "$$cu_sha" ] || [ "$$cu_sha" != "$$rs_sha" ]; then \
			echo "FAIL: PPM SHA-256 mismatch: CUDA=$$cu_sha vs CPU=$$rs_sha" >&2; \
			exit 1; \
		fi; \
		if [ -z "$$cu_red" ] || [ "$$cu_red" != "$$rs_red" ]; then \
			echo "FAIL: red_bits mismatch: CUDA=$$cu_red vs CPU=$$rs_red" >&2; \
			exit 1; \
		fi; \
		echo "PASS: 0-ULP pixel-for-pixel identity between live .cu kernels and Rust CPU (SHA-256=$$rs_sha, red_bits=$$rs_red)"
	@echo "==> Compiling C++20 N-body galaxy host-emulation parity binary"
	$(CXX) $(CXXFLAGS_STRICT) -Iopgraph/cpp -Icrates/atome-astro-galaxy/kernels \
		-I../atome-mc/crates/atome-mc-cuda/kernels \
		opgraph/cpp/galaxy_emulation_test.cpp -o opgraph/build/galaxy_emulation_test
	@echo "==> Running C++20 live galaxy .cu emulation vs Rust atome-astro-galaxy CPU"
	@set -euo pipefail; \
		cu_out="$$(opgraph/build/galaxy_emulation_test)"; \
		echo "$$cu_out"; \
		cu_e="$$(printf '%s\n' "$$cu_out" | awk -F= '/^GALAXY_CUDA_ENERGY_BITS=/{print $$2}')"; \
		cu_p="$$(printf '%s\n' "$$cu_out" | awk -F= '/^GALAXY_CUDA_POS_BITS=/{print $$2}')"; \
		rs_out="$$(cargo run -q -p atome-astro-galaxy --bin atome-galaxy -- --mode parity)"; \
		echo "$$rs_out"; \
		rs_e="$$(printf '%s\n' "$$rs_out" | awk -F= '/^GALAXY_CPU_ENERGY_BITS=/{print $$2}')"; \
		rs_p="$$(printf '%s\n' "$$rs_out" | awk -F= '/^GALAXY_CPU_POS_BITS=/{print $$2}')"; \
		if [ -z "$$cu_e" ] || [ "$$cu_e" != "$$rs_e" ]; then \
			echo "FAIL: galaxy energy_bits mismatch: CUDA=$$cu_e vs CPU=$$rs_e" >&2; \
			exit 1; \
		fi; \
		if [ -z "$$cu_p" ] || [ "$$cu_p" != "$$rs_p" ]; then \
			echo "FAIL: galaxy pos_bits mismatch: CUDA=$$cu_p vs CPU=$$rs_p" >&2; \
			exit 1; \
		fi; \
		echo "PASS: 0-ULP bit-for-bit galaxy parity (energy_bits=$$rs_e, pos_bits=$$rs_p)"
	@echo "==> Compiling C++20 Kerr-Schild RK4 host-emulation parity binary"
	$(CXX) $(CXXFLAGS_STRICT) -Iopgraph/cpp -Icrates/atome-astro-rt/kernels \
		-I../atome-mc/crates/atome-mc-cuda/kernels \
		opgraph/cpp/kerr_emulation_test.cpp -o opgraph/build/kerr_emulation_test
	@echo "==> Running C++20 live Kerr .cu emulation vs Rust CPU"
	@set -euo pipefail; \
		cu_out="$$(opgraph/build/kerr_emulation_test)"; \
		echo "$$cu_out"; \
		cu_sha="$$(printf '%s\n' "$$cu_out" | awk -F= '/^KERR_CUDA_PPM_SHA256=/{print $$2}')"; \
		cu_red="$$(printf '%s\n' "$$cu_out" | awk -F= '/^KERR_CUDA_RED_BITS=/{print $$2}')"; \
		rs_out="$$(cargo run -q -p atome-astro-rt -- --mode kerr-parity --width 16 --height 12 --spp 2 --max-steps 512 --seed 0x4E455252)"; \
		echo "$$rs_out"; \
		rs_sha="$$(printf '%s\n' "$$rs_out" | awk -F= '/^KERR_CPU_PPM_SHA256=/{print $$2}')"; \
		rs_red="$$(printf '%s\n' "$$rs_out" | awk -F= '/^KERR_CPU_RED_BITS=/{print $$2}')"; \
		if [ -z "$$cu_sha" ] || [ "$$cu_sha" != "$$rs_sha" ]; then \
			echo "FAIL: Kerr PPM SHA-256 mismatch: CUDA=$$cu_sha vs CPU=$$rs_sha" >&2; \
			exit 1; \
		fi; \
		if [ -z "$$cu_red" ] || [ "$$cu_red" != "$$rs_red" ]; then \
			echo "FAIL: Kerr red_bits mismatch: CUDA=$$cu_red vs CPU=$$rs_red" >&2; \
			exit 1; \
		fi; \
		echo "PASS: 0-ULP pixel-for-pixel Kerr parity (SHA-256=$$rs_sha, red_bits=$$rs_red)"

check-all: fmt-check rust-style cuda-style clippy doc-check cuda-check test faial-drf opgraph

clean:
	cargo clean
	rm -rf opgraph/build export
