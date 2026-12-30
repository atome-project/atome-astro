# SPDX-License-Identifier: MIT
# Root Makefile for atome-astro — mirrors atome-core / atome-mc targets.

SHELL := /usr/bin/env bash
.DEFAULT_GOAL := help

CXX ?=
CXXFLAGS_STRICT := -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror -pthread
ATOME_REQUIRE_CXX ?= 0
ATOME_REQUIRE_CREUSOT ?= 0
ROCQ_SWITCH ?= atome-rocq

.PHONY: help build test clippy doc-check cuda-check fmt fmt-check rust-style \
        cuda-style faial-drf opgraph rocq rocq-clean check-axioms \
        check-axioms-strict check-rocq-style check-rocq-switch \
        check-assumptions check-bridge-map check-trusted \
        check-creusot-warnings check-status-claims creusot-frontend \
        creusot-prove creusot kani deny machete cuda-sanitize verify-oracles \
        proof-all check-all clean

help:
	@printf 'atome-astro targets:\n'
	@printf '  make build               - build workspace (Rust)\n'
	@printf '  make test                - run workspace unit and doc tests\n'
	@printf '  make clippy              - strict clippy -D warnings across all targets\n'
	@printf '  make doc-check           - rustdoc with -D warnings\n'
	@printf '  make fmt                 - format all Rust sources\n'
	@printf '  make fmt-check           - check rustfmt formatting\n'
	@printf '  make rust-style          - audit 90-col Rust/TOML style and banners\n'
	@printf '  make cuda-style          - audit 79-col CUDA style and SPDX headers\n'
	@printf '  make faial-drf           - run Faial DRF / NVRTC header-free audit (10/10 .cu)\n'
	@printf '  make verify-oracles      - run all 11 quantitative external oracles\n'
	@printf '  make cuda-sanitize       - 4-tool compute-sanitizer cert (or dry-run)\n'
	@printf '  make opgraph             - C++20 0-ULP emulation + ExprDag 100%% mutation-kill\n'
	@printf '  make rocq                - compile L1 Rocq theories (switch $(ROCQ_SWITCH))\n'
	@printf '  make check-axioms-strict - fail closed on Admitted/Axiom + require Qed.\n'
	@printf '  make check-rocq-style    - audit 80-col Rocq style and banners\n'
	@printf '  make check-rocq-switch   - verify locked opam packages (10 base / 24 full)\n'
	@printf '  make check-assumptions   - Print Assumptions audit on L1 headline theorems\n'
	@printf '  make check-bridge-map    - verify doc/BRIDGE-MAP.md ASTRO-* bijection\n'
	@printf '  make check-trusted       - verify #[trusted] count lock (0/0)\n'
	@printf '  make check-creusot-warnings - lock Creusot frontend warning census (0/0)\n'
	@printf '  make check-status-claims - verify doc status claims match live counts\n'
	@printf '  make creusot-frontend    - fast Creusot compile check (no prover)\n'
	@printf '  make creusot-prove       - full Creusot prove run on atome-astro-kernel\n'
	@printf '  make creusot             - replay Creusot proofs on atome-astro-kernel\n'
	@printf '  make kani                - run symbolic Kani harnesses across 4 crates\n'
	@printf '  make deny                - cargo-deny policy check\n'
	@printf '  make machete             - unused dependency check\n'
	@printf '  make proof-all           - run all 5 formal proof layers locally\n'
	@printf '  make check-all           - fast deterministic quality + opgraph gates\n'
	@printf '  make clean               - remove build artifacts\n'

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

rocq:
	@if command -v dune >/dev/null 2>&1 && command -v rocq >/dev/null 2>&1; then \
		cd rocq && dune build; \
	elif command -v opam >/dev/null 2>&1 && opam switch list --color=never --short 2>/dev/null | grep -qx "$(ROCQ_SWITCH)"; then \
		cd rocq && opam exec --switch="$(ROCQ_SWITCH)" -- dune build; \
	else \
		echo "error: neither 'dune'+'rocq' in PATH nor opam switch '$(ROCQ_SWITCH)' found." >&2; \
		exit 1; \
	fi

rocq-clean:
	rm -rf rocq/_build
	find rocq -type f \( -name '*.vo' -o -name '*.vok' -o -name '*.vos' -o -name '*.glob' -o -name '.*.aux' \) -delete

check-axioms:
	./scripts/check_rocq_axioms.sh

check-axioms-strict:
	./scripts/check_rocq_axioms.sh --strict

check-rocq-style:
	./scripts/check_rocq_style.sh

check-rocq-switch:
	ROCQ_SWITCH="$(ROCQ_SWITCH)" ./scripts/check_rocq_switch.sh

check-assumptions:
	ROCQ_SWITCH="$(ROCQ_SWITCH)" ./scripts/check_rocq_assumptions.sh

check-bridge-map:
	./scripts/check_bridge_map.sh

check-trusted:
	./scripts/check_trusted_count.sh

check-creusot-warnings:
	ATOME_REQUIRE_CREUSOT="$(ATOME_REQUIRE_CREUSOT)" ./scripts/check_creusot_warnings.sh

check-status-claims:
	./scripts/check_status_claims.sh

creusot-frontend:
	@if command -v cargo-creusot >/dev/null 2>&1; then \
		cargo creusot -p atome-astro-kernel --dry-run-why3find; \
	elif [ "$(ATOME_REQUIRE_CREUSOT)" = "1" ]; then \
		echo "error: cargo-creusot not found and ATOME_REQUIRE_CREUSOT=1" >&2; \
		exit 1; \
	else \
		echo "note: cargo-creusot not installed; skipping Creusot frontend check."; \
	fi

creusot-prove:
	@if command -v cargo-creusot >/dev/null 2>&1; then \
		cargo creusot -p atome-astro-kernel; \
	else \
		echo "error: cargo-creusot not found in PATH" >&2; \
		exit 1; \
	fi

creusot:
	@if command -v cargo-creusot >/dev/null 2>&1; then \
		cargo creusot -p atome-astro-kernel --replay; \
	else \
		echo "error: cargo-creusot not found in PATH" >&2; \
		exit 1; \
	fi

kani:
	cargo +stable kani -p atome-astro-kernel -j --output-format terse
	cargo +stable kani -p atome-astro-rt -j --output-format terse
	cargo +stable kani -p atome-astro-galaxy -j --output-format terse
	cargo +stable kani -p atome-astro-stars -j --output-format terse

deny:
	cargo deny check

machete:
	cargo machete

verify-oracles:
	cargo run --release -p atome-astro-rt --bin atome-astro -- --mode verify-oracles
	cargo run --release -p atome-astro-galaxy --bin atome-galaxy -- --mode verify-oracles
	cargo run --release -p atome-astro-stars --bin atome-stars -- --mode verify-oracles

cuda-sanitize:
	@if command -v nvidia-smi >/dev/null 2>&1 && command -v compute-sanitizer >/dev/null 2>&1; then \
		./scripts/gpu_silicon_cert.sh; \
	else \
		./scripts/gpu_silicon_cert.sh --dry-run; \
	fi

opgraph:
	@cxx=""; \
	if [ -n "$(CXX)" ] && command -v "$(CXX)" >/dev/null 2>&1; then \
		cxx="$(CXX)"; \
	elif command -v clang++ >/dev/null 2>&1; then \
		cxx="clang++"; \
	elif command -v g++ >/dev/null 2>&1; then \
		cxx="g++"; \
	fi; \
	if [ -z "$$cxx" ]; then \
		if [ "$(ATOME_REQUIRE_CXX)" = "1" ]; then \
			echo "error: no C++20 compiler found (tried CXX, clang++, g++; ATOME_REQUIRE_CXX=1)" >&2; \
			exit 1; \
		fi; \
		echo "NOTE: no C++20 compiler installed; skipping C++20 opgraph host emulation."; \
		exit 0; \
	fi; \
	echo "==> Using C++20 compiler: $$cxx"; \
	mkdir -p opgraph/build; \
	for cu in crates/*/kernels/*.cu; do \
		echo "==> C++20 syntax check $$cu"; \
		"$$cxx" -std=c++20 -x c++ -fsyntax-only -Wall -Wextra -Werror "$$cu"; \
	done; \
	echo "==> Compiling C++20 GRRT Woodcock host-emulation parity binary"; \
	"$$cxx" $(CXXFLAGS_STRICT) -Iopgraph/cpp -Icrates/atome-astro-rt/kernels \
		-I../atome-mc/crates/atome-mc-cuda/kernels \
		opgraph/cpp/grrt_emulation_test.cpp -o opgraph/build/grrt_emulation_test; \
	echo "==> Running C++20 live .cu emulation vs Rust atome-mc-kernel CPU"; \
	set -euo pipefail; \
		cu_out="$$(opgraph/build/grrt_emulation_test)"; \
		echo "$$cu_out"; \
		cu_sha="$$(printf '%s\n' "$$cu_out" | awk -F= '/^ASTRO_CUDA_PPM_SHA256=/{print $$2}')"; \
		cu_red="$$(printf '%s\n' "$$cu_out" | awk -F= '/^ASTRO_CUDA_RED_BITS=/{print $$2}')"; \
		rs_out="$$(cargo run -q -p atome-astro-rt -- --mode parity --width 16 --height 12 --spp 2 --max-steps 384 --seed 0xB1AC401E)"; \
		echo "$$rs_out"; \
		rs_sha="$$(printf '%s\n' "$$rs_out" | awk -F= '/^ASTRO_CPU_PPM_SHA256=/{print $$2}')"; \
		rs_red="$$(printf '%s\n' "$$rs_out" | awk -F= '/^ASTRO_CPU_RED_BITS=/{print $$2}')"; \
		test -n "$$cu_sha" && test "$$cu_sha" = "$$rs_sha" || { echo "FAIL: GRRT SHA mismatch" >&2; exit 1; }; \
		test -n "$$cu_red" && test "$$cu_red" = "$$rs_red" || { echo "FAIL: GRRT red_bits mismatch" >&2; exit 1; }; \
		echo "PASS: 0-ULP GRRT parity (SHA-256=$$rs_sha, red_bits=$$rs_red)"; \
	echo "==> Compiling C++20 N-body galaxy host-emulation parity binary"; \
	"$$cxx" $(CXXFLAGS_STRICT) -Iopgraph/cpp -Icrates/atome-astro-galaxy/kernels \
		-I../atome-mc/crates/atome-mc-cuda/kernels \
		opgraph/cpp/galaxy_emulation_test.cpp -o opgraph/build/galaxy_emulation_test; \
	echo "==> Running C++20 live galaxy .cu emulation vs Rust atome-astro-galaxy CPU"; \
		cu_out="$$(opgraph/build/galaxy_emulation_test)"; \
		echo "$$cu_out"; \
		cu_e="$$(printf '%s\n' "$$cu_out" | awk -F= '/^GALAXY_CUDA_ENERGY_BITS=/{print $$2}')"; \
		cu_p="$$(printf '%s\n' "$$cu_out" | awk -F= '/^GALAXY_CUDA_POS_BITS=/{print $$2}')"; \
		rs_out="$$(cargo run -q -p atome-astro-galaxy --bin atome-galaxy -- --mode parity)"; \
		echo "$$rs_out"; \
		rs_e="$$(printf '%s\n' "$$rs_out" | awk -F= '/^GALAXY_CPU_ENERGY_BITS=/{print $$2}')"; \
		rs_p="$$(printf '%s\n' "$$rs_out" | awk -F= '/^GALAXY_CPU_POS_BITS=/{print $$2}')"; \
		test -n "$$cu_e" && test "$$cu_e" = "$$rs_e" || { echo "FAIL: galaxy energy mismatch" >&2; exit 1; }; \
		test -n "$$cu_p" && test "$$cu_p" = "$$rs_p" || { echo "FAIL: galaxy pos mismatch" >&2; exit 1; }; \
		echo "PASS: 0-ULP galaxy parity (energy_bits=$$rs_e, pos_bits=$$rs_p)"; \
	echo "==> Compiling C++20 LBVH+SPH host-emulation parity binary"; \
	"$$cxx" $(CXXFLAGS_STRICT) -Iopgraph/cpp -Icrates/atome-astro-galaxy/kernels \
		-I../atome-mc/crates/atome-mc-cuda/kernels \
		opgraph/cpp/galaxy_tree_sph_emulation_test.cpp -o opgraph/build/galaxy_tree_sph_emulation_test; \
	echo "==> Verifying 0-ULP LBVH+SPH parity (6/6 kernels)"; \
		cu_out="$$(opgraph/build/galaxy_tree_sph_emulation_test)"; \
		echo "$$cu_out"; \
		rs_out="$$(cargo run -q -p atome-astro-galaxy --bin atome-galaxy -- --mode lbvh-sph-parity)"; \
		echo "$$rs_out"; \
		for pair in "GALAXY_TREE_CUDA_AX_BITS:GALAXY_TREE_CPU_AX_BITS" \
		            "GALAXY_TREE_CUDA_QUAD_AX_BITS:GALAXY_TREE_CPU_QUAD_AX_BITS" \
		            "GALAXY_SPH_CUDA_RHO_BITS:GALAXY_SPH_CPU_RHO_BITS" \
		            "GALAXY_SPH_CUDA_H_BITS:GALAXY_SPH_CPU_H_BITS" \
		            "GALAXY_SPH_CUDA_FX_BITS:GALAXY_SPH_CPU_FX_BITS" \
		            "GALAXY_SPH_CUDA_DU_BITS:GALAXY_SPH_CPU_DU_BITS" \
		            "GALAXY_SPH_CUDA_U_BITS:GALAXY_SPH_CPU_U_BITS"; do \
			ck="$${pair%%:*}"; rk="$${pair##*:}"; \
			cv="$$(printf '%s\n' "$$cu_out" | awk -F= -v k="$$ck" '$$1==k{print $$2}')"; \
			rv="$$(printf '%s\n' "$$rs_out" | awk -F= -v k="$$rk" '$$1==k{print $$2}')"; \
			test -n "$$cv" && test "$$cv" = "$$rv" || { echo "FAIL: $$ck=$$cv != $$rk=$$rv" >&2; exit 1; }; \
		done; \
		echo "PASS: 0-ULP LBVH+SPH parity (7/7 keys bit-identical)"; \
	echo "==> Compiling C++20 GPU LBVH build host-emulation parity binary"; \
	"$$cxx" $(CXXFLAGS_STRICT) -Iopgraph/cpp -Icrates/atome-astro-galaxy/kernels \
		opgraph/cpp/galaxy_lbvh_build_emulation_test.cpp \
		-o opgraph/build/galaxy_lbvh_build_emulation_test; \
	echo "==> Verifying 0-ULP GPU LBVH build parity (4/4 kernels)"; \
		cu_out="$$(opgraph/build/galaxy_lbvh_build_emulation_test)"; \
		echo "$$cu_out"; \
		rs_out="$$(cargo run -q -p atome-astro-galaxy --bin atome-galaxy -- --mode lbvh-build-parity)"; \
		echo "$$rs_out"; \
		for pair in "GALAXY_LBVH_BUILD_CUDA_MORTON_BITS:GALAXY_LBVH_BUILD_CPU_MORTON_BITS" \
		            "GALAXY_LBVH_BUILD_CUDA_TOPO_BITS:GALAXY_LBVH_BUILD_CPU_TOPO_BITS" \
		            "GALAXY_LBVH_BUILD_CUDA_AABB_BITS:GALAXY_LBVH_BUILD_CPU_AABB_BITS" \
		            "GALAXY_LBVH_BUILD_CUDA_COM_BITS:GALAXY_LBVH_BUILD_CPU_COM_BITS"; do \
			ck="$${pair%%:*}"; rk="$${pair##*:}"; \
			cv="$$(printf '%s\n' "$$cu_out" | awk -F= -v k="$$ck" '$$1==k{print $$2}')"; \
			rv="$$(printf '%s\n' "$$rs_out" | awk -F= -v k="$$rk" '$$1==k{print $$2}')"; \
			test -n "$$cv" && test "$$cv" = "$$rv" || { echo "FAIL: $$ck=$$cv != $$rk=$$rv" >&2; exit 1; }; \
		done; \
		echo "PASS: 0-ULP GPU LBVH build parity (4/4 keys bit-identical)"; \
	echo "==> Compiling C++20 VolRT host-emulation parity binary"; \
	"$$cxx" $(CXXFLAGS_STRICT) -Iopgraph/cpp -Icrates/atome-astro-galaxy/kernels \
		-I../atome-mc/crates/atome-mc-cuda/kernels \
		opgraph/cpp/galaxy_volrt_emulation_test.cpp -o opgraph/build/galaxy_volrt_emulation_test; \
	echo "==> Verifying 0-ULP VolRT parity (4/4 kernels)"; \
		cu_out="$$(opgraph/build/galaxy_volrt_emulation_test)"; \
		echo "$$cu_out"; \
		rs_out="$$(cargo run -q -p atome-astro-galaxy --bin atome-galaxy -- --mode volrt-parity)"; \
		echo "$$rs_out"; \
		for pair in "GALAXY_VOLRT_CUDA_KAPPA_BITS:GALAXY_VOLRT_CPU_KAPPA_BITS" \
		            "GALAXY_VOLRT_CUDA_JR_BITS:GALAXY_VOLRT_CPU_JR_BITS" \
		            "GALAXY_VOLRT_CUDA_SIGMA_BITS:GALAXY_VOLRT_CPU_SIGMA_BITS" \
		            "GALAXY_VOLRT_CUDA_TR0_BITS:GALAXY_VOLRT_CPU_TR0_BITS" \
		            "GALAXY_VOLRT_CUDA_NESTED_BITS:GALAXY_VOLRT_CPU_NESTED_BITS" \
		            "GALAXY_VOLRT_CUDA_AGN_BITS:GALAXY_VOLRT_CPU_AGN_BITS"; do \
			ck="$${pair%%:*}"; rk="$${pair##*:}"; \
			cv="$$(printf '%s\n' "$$cu_out" | awk -F= -v k="$$ck" '$$1==k{print $$2}')"; \
			rv="$$(printf '%s\n' "$$rs_out" | awk -F= -v k="$$rk" '$$1==k{print $$2}')"; \
			test -n "$$cv" && test "$$cv" = "$$rv" || { echo "FAIL: $$ck=$$cv != $$rk=$$rv" >&2; exit 1; }; \
		done; \
		echo "PASS: 0-ULP VolRT parity (6/6 keys bit-identical)"; \
	echo "==> Compiling C++20 Kerr-Schild RK4 host-emulation parity binary"; \
	"$$cxx" $(CXXFLAGS_STRICT) -Iopgraph/cpp -Icrates/atome-astro-rt/kernels \
		-I../atome-mc/crates/atome-mc-cuda/kernels \
		opgraph/cpp/kerr_emulation_test.cpp -o opgraph/build/kerr_emulation_test; \
	echo "==> Running C++20 live Kerr .cu emulation vs Rust CPU"; \
		cu_out="$$(opgraph/build/kerr_emulation_test)"; \
		echo "$$cu_out"; \
		cu_sha="$$(printf '%s\n' "$$cu_out" | awk -F= '/^KERR_CUDA_PPM_SHA256=/{print $$2}')"; \
		cu_red="$$(printf '%s\n' "$$cu_out" | awk -F= '/^KERR_CUDA_RED_BITS=/{print $$2}')"; \
		rs_out="$$(cargo run -q -p atome-astro-rt -- --mode kerr-parity --width 16 --height 12 --spp 2 --max-steps 512 --seed 0x4E455252)"; \
		echo "$$rs_out"; \
		rs_sha="$$(printf '%s\n' "$$rs_out" | awk -F= '/^KERR_CPU_PPM_SHA256=/{print $$2}')"; \
		rs_red="$$(printf '%s\n' "$$rs_out" | awk -F= '/^KERR_CPU_RED_BITS=/{print $$2}')"; \
		test -n "$$cu_sha" && test "$$cu_sha" = "$$rs_sha" || { echo "FAIL: Kerr SHA mismatch" >&2; exit 1; }; \
		test -n "$$cu_red" && test "$$cu_red" = "$$rs_red" || { echo "FAIL: Kerr red_bits mismatch" >&2; exit 1; }; \
		echo "PASS: 0-ULP Kerr parity (SHA-256=$$rs_sha, red_bits=$$rs_red)"; \
	echo "==> Compiling C++20 Kerr polarized host-emulation parity binary"; \
	"$$cxx" $(CXXFLAGS_STRICT) -Iopgraph/cpp -Icrates/atome-astro-rt/kernels \
		-I../atome-mc/crates/atome-mc-cuda/kernels \
		opgraph/cpp/kerr_pol_emulation_test.cpp -o opgraph/build/kerr_pol_emulation_test; \
	echo "==> Verifying 0-ULP Kerr polarized parity (2/2 kernels)"; \
		cu_out="$$(opgraph/build/kerr_pol_emulation_test)"; \
		echo "$$cu_out"; \
		rs_out="$$(cargo run -q -p atome-astro-rt -- --mode kerr-pol-parity)"; \
		echo "$$rs_out"; \
		for pair in "KERR_POL_CUDA_STOKES_BITS:KERR_POL_CPU_STOKES_BITS" \
		            "KERR_POL_CUDA_F_BITS:KERR_POL_CPU_F_BITS"; do \
			ck="$${pair%%:*}"; rk="$${pair##*:}"; \
			cv="$$(printf '%s\n' "$$cu_out" | awk -F= -v k="$$ck" '$$1==k{print $$2}')"; \
			rv="$$(printf '%s\n' "$$rs_out" | awk -F= -v k="$$rk" '$$1==k{print $$2}')"; \
			test -n "$$cv" && test "$$cv" = "$$rv" || { echo "FAIL: $$ck=$$cv != $$rk=$$rv" >&2; exit 1; }; \
		done; \
		ct="$$(printf '%s\n' "$$cu_out" | awk -F= '$$1=="KERR_POL_CUDA_TRACE_SUM"{print $$2}')"; \
		rt="$$(printf '%s\n' "$$rs_out" | awk -F= '$$1=="KERR_POL_CPU_TRACE_SUM"{print $$2}')"; \
		test -n "$$ct" && test -n "$$rt" || { echo "FAIL: missing KERR_POL_*_TRACE_SUM" >&2; exit 1; }; \
		diff="$$(awk -v a="$$ct" -v b="$$rt" 'BEGIN{d=a-b; if(d<0) d=-d; printf "%.3e", d}')"; \
		awk -v d="$$diff" 'BEGIN{exit (d+0 <= 1e-12 ? 0 : 1)}' \
			|| { echo "FAIL: KERR_POL_TRACE_SUM cu=$$ct rs=$$rt diff=$$diff" >&2; exit 1; }; \
		echo "PASS: Kerr polarized trace EHT parity (diff=$$diff)"; \
		echo "PASS: 0-ULP Kerr polarized parity (2/2 keys bit-identical)"; \
	echo "==> Compiling C++20 GPU bloom/tonemap host-emulation parity binary"; \
	"$$cxx" $(CXXFLAGS_STRICT) -Iopgraph/cpp -Icrates/atome-astro-rt/kernels \
		opgraph/cpp/postproc_emulation_test.cpp \
		-o opgraph/build/postproc_emulation_test; \
	echo "==> Running C++20 GPU postproc emulation (5/5 tonemaps + bloom)"; \
	opgraph/build/postproc_emulation_test; \
	echo "==> Compiling C++20 Track E stars_rt host-emulation parity binary"; \
	"$$cxx" $(CXXFLAGS_STRICT) -Iopgraph/cpp -Icrates/atome-astro-stars/kernels \
		opgraph/cpp/stars_emulation_test.cpp \
		-o opgraph/build/stars_emulation_test; \
	echo "==> Verifying 0-ULP Track E stars_rt parity (7/7 keys)"; \
		cu_out="$$(opgraph/build/stars_emulation_test)"; \
		echo "$$cu_out"; \
		rs_out="$$(cargo run -q -p atome-astro-stars --bin atome-stars -- --mode stars-parity)"; \
		echo "$$rs_out"; \
		for pair in "STARS_CUDA_TDE_BITS:STARS_CPU_TDE_BITS" \
		            "STARS_CUDA_PULSAR_BITS:STARS_CPU_PULSAR_BITS" \
		            "STARS_CUDA_PHOTO_BITS:STARS_CPU_PHOTO_BITS" \
		            "STARS_CUDA_WR_BITS:STARS_CPU_WR_BITS" \
		            "STARS_CUDA_SN_BITS:STARS_CPU_SN_BITS" \
		            "STARS_CUDA_SNW7_BITS:STARS_CPU_SNW7_BITS" \
		            "STARS_CUDA_SNREM_BITS:STARS_CPU_SNREM_BITS"; do \
			ck="$${pair%%:*}"; rk="$${pair##*:}"; \
			cv="$$(printf '%s\n' "$$cu_out" | awk -F= -v k="$$ck" '$$1==k{print $$2}')"; \
			rv="$$(printf '%s\n' "$$rs_out" | awk -F= -v k="$$rk" '$$1==k{print $$2}')"; \
			test -n "$$cv" && test "$$cv" = "$$rv" || { echo "FAIL: $$ck=$$cv != $$rk=$$rv" >&2; exit 1; }; \
		done; \
		echo "PASS: 0-ULP Track E stars_rt parity (7/7 keys bit-identical)"; \
	echo "==> Running symbolic ExprDag + 100% mutation-kill crate"; \
	CXX="$$cxx" cargo test --manifest-path opgraph/Cargo.toml

proof-all: check-rocq-switch rocq check-axioms-strict check-rocq-style check-assumptions check-bridge-map creusot check-creusot-warnings check-trusted kani faial-drf opgraph

check-all: fmt-check rust-style cuda-style check-rocq-style check-axioms-strict check-bridge-map check-trusted check-status-claims clippy doc-check cuda-check test deny machete creusot-frontend check-creusot-warnings faial-drf opgraph

clean:
	cargo clean
	rm -rf opgraph/build opgraph/target rocq/_build export
