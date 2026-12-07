ARGS ?=
PRESET ?= crossover
FRAMES ?= 60
WARMUP ?= 10
# CPU wait for the GPU in sweeps: block | spin
WAIT ?= block
# make diag: d3d12copy (the CopyBufferRegion cost grid) | info
STEP ?= d3d12copy
PRESETS := ab rounds state recomp dispatches crossover latency blockfill tracking gpureads gather rebar rebar-threads inflight inflight-wide

.PHONY: all run check sweep sweep-all diag profile help clean usecase

ifeq ($(OS),Windows_NT)
# build.ps1 loads the MSVC x64 environment (vcvars) and drives CMake/NMake with clang-cl.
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
# make diag LAB=d3d12-lab [STEP=d3d12copy|info]; the root Makefile's default STEP=all means d3d12copy
diag:
	$(PS) -Action diag -Step $(if $(filter all,$(STEP)),d3d12copy,$(STEP))
help:
	$(PS) -Action help
clean:
	$(PS) -Action clean
else
all run check sweep sweep-all diag help clean:
	@echo "d3d12-lab is Windows-only (D3D12)"; exit 1
endif

profile:
	@echo "d3d12-lab has no profile target yet"; exit 1
usecase:
	@echo "d3d12-lab has no usecase target (metal-lab and cuda-lab only)"; exit 1
