# tools/runner/Makefile — M2 (self-hosted runner) build.
#
# Two binaries:
#   runner     R1: single-machine inference loop on libllama (byte-gate vs llama-cli)
#   comm_pair  R2: two-rank gated driver that runs a ggml graph containing the
#              comm ops from comm_op.cpp (which call tools/roce underneath)
#
# Both link the fork's build tree in place: libllama/libggml live in
# build-k1/bin for this build (no separate lib/ dir). Override LLAMA_SRC /
# LLAMA_BUILD if the checkout moves.
#
# R3 note: `runner` calls llama_tp_configure(), so it needs the TP-patched
# llama.h — i.e. LLAMA_SRC must point at a tree that has
# tools/runner/tp-r3/apply_tp.py applied (round 22 built against
# ~/src/tp-clean, the `git archive HEAD` export, so the deployed RPC-fallback
# tree stayed untouched):
#   make runner LLAMA_SRC=$HOME/src/tp-clean LLAMA_BUILD=$HOME/src/tp-clean/build \
#               LLAMA_LIBDIR=$HOME/src/tp-clean/build/bin
CXX ?= g++
LLAMA_SRC ?= $(HOME)/src/llama-k1
LLAMA_BUILD ?= $(LLAMA_SRC)/build-k1
LLAMA_LIBDIR ?= $(LLAMA_BUILD)/bin
ROCM_LIB ?= /opt/rocm/lib

CXXFLAGS ?= -std=c++17 -O2 -march=native -Wall -Wextra \
	-I$(LLAMA_SRC)/include -I$(LLAMA_SRC)/ggml/include -I../roce
LDLIBS_LLAMA ?= -L$(LLAMA_LIBDIR) -lllama -lggml-hip -lggml-cpu -lggml -lggml-base \
	-Wl,-rpath,$(LLAMA_LIBDIR) -Wl,-rpath,$(ROCM_LIB)
LDLIBS_ROCE ?= -libverbs

ROCE_SRC := ../roce/verbs.cpp ../roce/mem.cpp ../roce/rail.cpp ../roce/ops.cpp ../roce/lat.cpp
ROCE_HDR := ../roce/verbs.h ../roce/mem.h ../roce/rail.h ../roce/ops.h ../roce/lat.h
COMMON_HDR := comm_op.h

all: runner

runner: runner.cpp comm_op.cpp $(COMMON_HDR) $(ROCE_SRC) $(ROCE_HDR)
	$(CXX) $(CXXFLAGS) -o $@ runner.cpp comm_op.cpp $(ROCE_SRC) \
		$(LDLIBS_LLAMA) $(LDLIBS_ROCE)

# comm_pair is the R2 gate driver: it has to run as two processes (rank 0 and
# rank 1) on the two boxes, so it is built here but driven by
# e3/scripts/r2_gate.py.
comm_pair: comm_pair.cpp comm_op.cpp $(COMMON_HDR) $(ROCE_SRC) $(ROCE_HDR)
	$(CXX) $(CXXFLAGS) -o $@ comm_pair.cpp comm_op.cpp $(ROCE_SRC) \
		$(LDLIBS_LLAMA) $(LDLIBS_ROCE)

clean:
	rm -f runner comm_pair

.PHONY: all clean
