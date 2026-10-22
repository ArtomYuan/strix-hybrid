CXX ?= g++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Iinclude

SX_SRC := src/sx/loader.cpp

all: sx-info

sx-info: $(SX_SRC) tools/sx-info.cpp include/sx/format.h
	$(CXX) $(CXXFLAGS) -o $@ $(SX_SRC) tools/sx-info.cpp

test: sx-info
	python3 tools/sx-pack.py /tmp/test.sx
	./sx-info /tmp/test.sx

clean:
	rm -f sx-info

.PHONY: all test clean
