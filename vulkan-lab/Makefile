ARGS ?=
PRESET ?= crossover
FRAMES ?= 60
WARMUP ?= 10
# CPU wait for the GPU in sweeps: block | spin
WAIT ?= block
PRESETS := ab rounds state recomp dispatches crossover latency blockfill tracking gpureads gather rebar rebar-threads inflight inflight-wide

.PHONY: all run check sweep sweep-all diag profile help clean

ifeq ($(OS),Windows_NT)
# Windows: build.ps1 loads the MSVC x64 environment (vcvars) and drives CMake/NMake with clang-cl.
PS := powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1

all:
	$(PS) -Action all
# make run ARGS="--variant rebar --dirty 0.05"
run: all
	build/hmab.exe $(ARGS)
check:
	$(PS) -Action check
# make sweep PRESET=crossover [WAIT=spin] [FRAMES=60 WARMUP=10]
sweep:
	$(PS) -Action sweep -Preset $(PRESET) -Frames $(FRAMES) -Warmup $(WARMUP) -Wait $(WAIT)
sweep-all:
	$(PS) -Action sweep-all -Frames $(FRAMES) -Warmup $(WARMUP) -Wait $(WAIT)
diag:
	@echo "vulkan-lab has no diag step; the ReBAR diagnostics are in cuda-lab (make diag LAB=cuda-lab STEP=rebar)"; exit 1
profile:
	@echo "vulkan-lab has no profile target yet"; exit 1
help:
	$(PS) -Action help
clean:
	$(PS) -Action clean

else
PY ?= python3
BIN := build/hmab

all:
	cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
	cmake --build build
run: all
	$(BIN) $(ARGS)
check: all
	$(PY) scripts/hmab.py check
sweep: all
	$(PY) scripts/hmab.py sweep $(PRESET) --frames $(FRAMES) --warmup $(WARMUP) --wait $(WAIT)
sweep-all: all
	@for p in $(PRESETS); do $(PY) scripts/hmab.py sweep $$p --frames $(FRAMES) --warmup $(WARMUP) --wait $(WAIT) || exit 1; done
diag:
	@echo "vulkan-lab has no diag step"; exit 1
profile:
	@echo "vulkan-lab has no profile target yet"; exit 1
help: all
	$(BIN) --help
clean:
	$(RM) -r build
endif
