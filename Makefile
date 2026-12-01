CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude

# HIP attention object (tools/attention_hip.hip). The tiled kernel is built for
# the Strix Halo iGPU; override HIP_ARCH/HIP_GCC_DIR if the toolchain differs.
HIPCC ?= hipcc
HIP_ARCH ?= gfx1151
HIP_GCC_DIR ?= /usr/lib/gcc/x86_64-linux-gnu/15
HIPFLAGS ?= -O3 --offload-arch=$(HIP_ARCH) --gcc-install-dir=$(HIP_GCC_DIR)
ATTN_OBJ := tools/attention_hip.o

SX_SRC := src/sx/loader.cpp src/sx/kv_cache.cpp
SX_VIEWS_SRC := src/sx/loader.cpp src/sx/views.cpp

all: sx-info sx-views

sx-info: $(SX_SRC) tools/sx-info.cpp include/sx/format.h
	$(CXX) $(CXXFLAGS) -o $@ $(SX_SRC) tools/sx-info.cpp

sx-kv-info: $(SX_SRC) tools/sx-kv-info.cpp include/sx/kv_cache.h
	$(CXX) $(CXXFLAGS) -o $@ $(SX_SRC) tools/sx-kv-info.cpp

sx-first-token: $(SX_SRC) tools/sx-first-token.cpp include/sx/format.h
	$(CXX) $(CXXFLAGS) -o $@ $(SX_SRC) tools/sx-first-token.cpp

sx-embed: $(SX_SRC) tools/sx-embed.cpp include/sx/format.h
	$(CXX) $(CXXFLAGS) -o $@ $(SX_SRC) tools/sx-embed.cpp

sx-views: $(SX_VIEWS_SRC) tools/sx-views.cpp include/sx/format.h include/sx/views.h
	hipcc -std=c++17 -O2 -DSX_WITH_HIP -DSX_WITH_XRT -Iinclude \
		-isystem /opt/xilinx/xrt/include \
		-o $@ $(SX_VIEWS_SRC) tools/sx-views.cpp \
		-L/opt/xilinx/xrt/lib -lxrt_coreutil -luuid

sx-npu-smoke: tools/sx-npu-smoke.cpp src/backends/npu_xrt.cpp include/sx/npu_backend.h
	$(CXX) -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude \
		-isystem /opt/xilinx/xrt/include \
		-o $@ tools/sx-npu-smoke.cpp src/backends/npu_xrt.cpp \
		-L/opt/xilinx/xrt/lib -lxrt_coreutil -luuid

sx-npu-mlp: tools/sx-npu-mlp.cpp src/backends/npu_xrt.cpp $(SX_SRC) include/sx/npu_backend.h include/sx/format.h
	$(CXX) -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude \
		-isystem /opt/xilinx/xrt/include \
		-o $@ tools/sx-npu-mlp.cpp src/backends/npu_xrt.cpp $(SX_SRC) \
		-L/opt/xilinx/xrt/lib -lxrt_coreutil -luuid

sx-npu-prefill: tools/sx-npu-prefill.cpp src/backends/npu_xrt.cpp $(SX_SRC) include/sx/npu_backend.h include/sx/format.h
	$(CXX) -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude \
		-isystem /opt/xilinx/xrt/include \
		-o $@ tools/sx-npu-prefill.cpp src/backends/npu_xrt.cpp $(SX_SRC) \
		-L/opt/xilinx/xrt/lib -lxrt_coreutil -luuid

sx-anchor-cpu: tools/sx-anchor-cpu.cpp src/backends/npu_xrt.cpp $(SX_SRC) include/sx/npu_backend.h include/sx/format.h
	$(CXX) -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude \
		-isystem /opt/xilinx/xrt/include \
		-o $@ tools/sx-anchor-cpu.cpp src/backends/npu_xrt.cpp $(SX_SRC) \
		-L/opt/xilinx/xrt/lib -lxrt_coreutil -luuid

$(ATTN_OBJ): tools/attention_hip.hip
	$(HIPCC) $(HIPFLAGS) -c $< -o $@

sx-npu-all: tools/sx-npu-all.cpp tools/sx-vec.h src/backends/npu_xrt.cpp $(SX_SRC) include/sx/npu_backend.h include/sx/format.h include/sx/kv_cache.h $(ATTN_OBJ)
	$(CXX) -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude -isystem /opt/xilinx/xrt/include \
		-o $@ tools/sx-npu-all.cpp src/backends/npu_xrt.cpp $(SX_SRC) $(ATTN_OBJ) \
		-L/opt/xilinx/xrt/lib -lxrt_coreutil -luuid -L/opt/rocm/lib -lamdhip64
# Measurement tools (host-b only: they link XRT).
callbench: bench/npu/callbench.cpp src/backends/npu_xrt.cpp include/sx/npu_backend.h
	$(CXX) -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude \
		-isystem /opt/xilinx/xrt/include \
		-o $@ bench/npu/callbench.cpp src/backends/npu_xrt.cpp \
		-L/opt/xilinx/xrt/lib -lxrt_coreutil -luuid

call-overhead: bench/npu/call_overhead.cpp src/backends/npu_xrt.cpp include/sx/npu_backend.h
	$(CXX) -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude \
		-isystem /opt/xilinx/xrt/include \
		-o $@ bench/npu/call_overhead.cpp src/backends/npu_xrt.cpp \
		-L/opt/xilinx/xrt/lib -lxrt_coreutil -luuid

sx-npu-layer-runner: tools/sx-npu-layer-runner.cpp src/backends/npu_xrt.cpp $(SX_SRC) include/sx/npu_backend.h include/sx/format.h
	$(CXX) -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude \
		-isystem /opt/xilinx/xrt/include \
		-o $@ tools/sx-npu-layer-runner.cpp src/backends/npu_xrt.cpp $(SX_SRC) \
		-L/opt/xilinx/xrt/lib -lxrt_coreutil -luuid

sx-npu-layer4: tools/sx-npu-layer4.cpp src/backends/npu_xrt.cpp $(SX_SRC) include/sx/npu_backend.h include/sx/format.h
	$(CXX) -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude \
		-isystem /opt/xilinx/xrt/include \
		-o $@ tools/sx-npu-layer4.cpp src/backends/npu_xrt.cpp $(SX_SRC) \
		-L/opt/xilinx/xrt/lib -lxrt_coreutil -luuid

sx-npu-layer3: tools/sx-npu-layer3.cpp src/backends/npu_xrt.cpp $(SX_SRC) include/sx/npu_backend.h include/sx/format.h
	$(CXX) -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude \
		-isystem /opt/xilinx/xrt/include \
		-o $@ tools/sx-npu-layer3.cpp src/backends/npu_xrt.cpp $(SX_SRC) \
		-L/opt/xilinx/xrt/lib -lxrt_coreutil -luuid

sx-npu-layer2: tools/sx-npu-layer2.cpp src/backends/npu_xrt.cpp $(SX_SRC) include/sx/npu_backend.h include/sx/format.h
	$(CXX) -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude \
		-isystem /opt/xilinx/xrt/include \
		-o $@ tools/sx-npu-layer2.cpp src/backends/npu_xrt.cpp $(SX_SRC) \
		-L/opt/xilinx/xrt/lib -lxrt_coreutil -luuid

sx-npu-layer1: tools/sx-npu-layer1.cpp src/backends/npu_xrt.cpp $(SX_SRC) include/sx/npu_backend.h include/sx/format.h
	$(CXX) -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude \
		-isystem /opt/xilinx/xrt/include \
		-o $@ tools/sx-npu-layer1.cpp src/backends/npu_xrt.cpp $(SX_SRC) \
		-L/opt/xilinx/xrt/lib -lxrt_coreutil -luuid

sx-npu-layer0: tools/sx-npu-layer0.cpp src/backends/npu_xrt.cpp $(SX_SRC) include/sx/npu_backend.h include/sx/format.h
	$(CXX) -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude \
		-isystem /opt/xilinx/xrt/include \
		-o $@ tools/sx-npu-layer0.cpp src/backends/npu_xrt.cpp $(SX_SRC) \
		-L/opt/xilinx/xrt/lib -lxrt_coreutil -luuid

sx-layer0: $(SX_VIEWS_SRC) tools/sx-layer0.cpp include/sx/format.h include/sx/views.h
	hipcc -std=c++17 -O2 -DSX_WITH_HIP -Iinclude \
		-o $@ $(SX_VIEWS_SRC) tools/sx-layer0.cpp

test: sx-info
	python3 tools/sx-pack.py /tmp/test.sx
	./sx-info /tmp/test.sx

clean:
	rm -f sx-info sx-views sx-first-token sx-embed sx-npu-smoke sx-npu-layer0 sx-npu-layer1 sx-npu-layer2 sx-npu-layer3 sx-npu-layer4 sx-npu-layer-runner sx-anchor-cpu sx-npu-prefill sx-npu-mlp sx-npu-all $(ATTN_OBJ) callbench call-overhead

.PHONY: all test clean


# ---- engine/ (E0): python-only tooling, no HIP/XRT needed ----
ENGINE_PY ?= python3

engine-test:
	$(ENGINE_PY) -m unittest discover -s engine/tests -t . -v

engine-gate:
	$(ENGINE_PY) -m engine.cli.scan_gguf $(GGUF) --gate-only

engine-plan:
	$(ENGINE_PY) -m engine.cli.scan_gguf $(GGUF) --vram $(VRAM) --ram $(RAM) --json $(OUT)

engine-sim:
	$(ENGINE_PY) -m engine.cli.run_sim $(MOE_A) $(MOE_B) --trace $(TRACE) --md sim.md

# AGENTS.md §5.3 hard gate: identifier scan always; gitleaks layered when installed
security-scan:
	$(ENGINE_PY) tools/security/scan_identifiers.py --staged
	@if command -v gitleaks >/dev/null 2>&1; then gitleaks git . --no-banner --redact; else echo "gitleaks not installed - identifier scan is the mandatory gate"; fi


engine-trace:
	$(ENGINE_PY) -m engine.cli.trace_stats $(TRACE) $(MODEL) --md trace_profile.md

# ---- tools/roce/ (M1): self-contained C++ transport, needs libibverbs ----
# Building here proves the target exists; running the pair needs two machines
# with RoCE ports (see e3/scripts/roce_run.py in the private notes tree).
roce-test:
	$(MAKE) -C tools/roce roce-test
	$(MAKE) -C tools/roce roce-test-asan

roce-bench:
	$(MAKE) -C tools/roce roce-bench

roce-clean:
	$(MAKE) -C tools/roce clean

# ---- tools/runner/ (M2): self-hosted runner + collectives as graph operators ----
# Needs a llama.cpp build tree to link against: set LLAMA_SRC (default
# $(HOME)/src/llama-k1, libs from $(LLAMA_SRC)/build-k1/bin).
# `runner` is the R1 binary (byte-gate vs the CLI); `runner-comm` is the R2
# two-rank driver that runs allreduce/alltoallv as ggml graph nodes.
runner:
	$(MAKE) -C tools/runner runner

runner-comm:
	$(MAKE) -C tools/runner comm_pair

runner-clean:
	$(MAKE) -C tools/runner clean

.PHONY: engine-test engine-gate engine-plan engine-sim engine-trace security-scan \
	roce-test roce-bench roce-clean runner runner-comm runner-clean lib-hash lib-check

# ---- tools/build/: toolchain pin + two-machine artifact check ----
include tools/build/toolchain.mk

lib-hash:
	bash tools/build/lib-hash.sh "$(LLAMA_LIBDIR)"

lib-check:
	bash tools/build/lib-check.sh "$(A_HOST)" "$(B_HOST)" "$(LLAMA_LIBDIR)"
