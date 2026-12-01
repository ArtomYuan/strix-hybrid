# tools/roce/Makefile — self-contained build for the M1 transport (C++17 + libibverbs).
#
# The library half (verbs/mem/rail/ops) has no dependency on the rest of the
# repository, so this file builds and tests standalone on the two 395 boxes:
#     make -C tools/roce roce-test
#     make -C tools/roce roce-bench
# Sanitizer build:  make -C tools/roce test-asan
CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -march=native -Wall -Wextra
CPPFLAGS ?=
LDLIBS ?= -libverbs

LIB_SRC := verbs.cpp mem.cpp rail.cpp ops.cpp lat.cpp
HEADERS := verbs.h mem.h rail.h ops.h lat.h

all: roce-test roce-bench

roce-test: test.cpp $(LIB_SRC) $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -o $@ test.cpp $(LIB_SRC) $(LDLIBS)

roce-bench: bench.cpp $(LIB_SRC) $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -o $@ bench.cpp $(LIB_SRC) $(LDLIBS)

# Address + UB sanitizers (host-memory hygiene only; RDMA traffic is unaffected).
roce-test-asan: test.cpp $(LIB_SRC) $(HEADERS)
	$(CXX) $(CPPFLAGS) -std=c++17 -O1 -g -fsanitize=address,undefined \
		-fno-omit-frame-pointer -o $@ test.cpp $(LIB_SRC) $(LDLIBS)

# `test` builds both the plain and the sanitizer binary; running them needs two
# machines and is driven by e3/scripts/roce_run.py.
test: roce-test roce-test-asan

bench: roce-bench

clean:
	rm -f roce-test roce-bench roce-test-asan

.PHONY: all test bench clean
