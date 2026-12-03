NVCC ?= nvcc
PY ?= python3
ARCH ?= 86
ARGS ?=
PRESET ?= ab
BIN := build/hmab
.PHONY: all run check sweep sweep-all help clean
all: $(BIN)
$(BIN): src/main.cu ../common/hmab_spec.h
	mkdir -p build
	$(NVCC) -std=c++17 -O2 --fmad=false -arch=sm_$(ARCH) -I../common $< -o $@
run: all
	$(BIN) $(ARGS)
check: all
	$(PY) scripts/hmab.py check
sweep: all
	$(PY) scripts/hmab.py sweep $(PRESET)
sweep-all: all
	@for p in ab rounds state recomp dispatches crossover latency; do $(PY) scripts/hmab.py sweep $$p || exit 1; done
help: all
	$(BIN) --help
clean:
	$(RM) build/hmab
