CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude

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

sx-npu-all: tools/sx-npu-all.cpp tools/sx-vec.h src/backends/npu_xrt.cpp $(SX_SRC) include/sx/npu_backend.h include/sx/format.h include/sx/kv_cache.h
	$(CXX) -std=c++17 -O3 -march=native -Wall -Wextra -Iinclude -isystem /opt/xilinx/xrt/include \
		-o $@ tools/sx-npu-all.cpp src/backends/npu_xrt.cpp $(SX_SRC) tools/attention_hip.o \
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
	rm -f sx-info sx-views sx-first-token sx-embed sx-npu-smoke sx-npu-layer0 sx-npu-layer1 sx-npu-layer2 sx-npu-layer3 sx-npu-layer4 sx-npu-layer-runner sx-anchor-cpu sx-npu-prefill sx-npu-mlp sx-npu-all callbench call-overhead

.PHONY: all test clean
