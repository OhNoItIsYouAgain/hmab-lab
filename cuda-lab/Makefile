ARCH ?= 86
ARGS ?=
PRESET ?= ab
FRAMES ?= 60
WARMUP ?= 10
# CPU wait for the GPU in sweeps: block | spin
WAIT ?= block
# diag step: all | build | cpu | mem | gpu | pattern | sched
STEP ?= all
PRESETS := ab rounds state recomp dispatches crossover latency blockfill

.PHONY: all run check sweep sweep-all diag help clean

ifeq ($(OS),Windows_NT)
# Windows: build.ps1 loads the MSVC x64 environment (vcvars) and drives CMake/NMake.
PS := powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1

all:
	$(PS) -Action all
# make run ARGS="--variant dual --upload pages --track mprotect"
run: all
	build/hmab.exe $(ARGS)
check:
	$(PS) -Action check
# make sweep PRESET=crossover [WAIT=spin] [FRAMES=60 WARMUP=10]
sweep:
	$(PS) -Action sweep -Preset $(PRESET) -Frames $(FRAMES) -Warmup $(WARMUP) -Wait $(WAIT)
sweep-all:
	$(PS) -Action sweep-all -Frames $(FRAMES) -Warmup $(WARMUP) -Wait $(WAIT)
# Step 0 diagnosis (CPU phase, memory kinds, zero-copy bandwidth): make diag [STEP=cpu]
diag:
	$(PS) -Action diag -Step $(STEP)
help:
	$(PS) -Action help
clean:
	$(PS) -Action clean

else
NVCC ?= nvcc
PY ?= python3
BIN := build/hmab

all: $(BIN)
$(BIN): src/main.cu ../common/hmab_spec.h
	mkdir -p build
	$(NVCC) -std=c++17 -O2 --fmad=false -arch=sm_$(ARCH) -I../common $< -o $@
run: all
	$(BIN) $(ARGS)
check: all
	$(PY) scripts/hmab.py check
sweep: all
	$(PY) scripts/hmab.py sweep $(PRESET) --frames $(FRAMES) --warmup $(WARMUP) --wait $(WAIT)
sweep-all: all
	@for p in $(PRESETS); do $(PY) scripts/hmab.py sweep $$p --frames $(FRAMES) --warmup $(WARMUP) --wait $(WAIT) || exit 1; done
diag:
	@echo "diag is Windows-only for now (MSVC/clang-cl builds, thread affinity)"; exit 1
help: all
	$(BIN) --help
clean:
	$(RM) -r build
endif
