ARCH ?= 86
ARGS ?=
PRESET ?= ab
FRAMES ?= 60
WARMUP ?= 10
# CPU wait for the GPU in sweeps: block | spin
WAIT ?= block
# diag step: all | build | cpu | mem | gpu | pattern | sched | rebar
STEP ?= all
# Host compiler of the CPU phase (Windows): clang = hmab.exe (main), msvc = hmab-msvc.exe (reference)
CPU_BUILD ?= clang
PRESETS := ab rounds state recomp dispatches crossover latency blockfill tracking gpureads

.PHONY: all run check sweep sweep-all diag help clean

ifeq ($(OS),Windows_NT)
# Windows: build.ps1 loads the MSVC x64 environment (vcvars) and drives CMake/NMake.
PS := powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1
EXE := $(if $(filter msvc,$(CPU_BUILD)),hmab-msvc.exe,hmab.exe)

all:
	$(PS) -Action all
# make run ARGS="--variant dual --upload pages --track mprotect" [CPU_BUILD=msvc]
run: all
	build/$(EXE) $(ARGS)
check:
	$(PS) -Action check -CpuBuild $(CPU_BUILD)
# make sweep PRESET=crossover [WAIT=spin] [CPU_BUILD=msvc] [FRAMES=60 WARMUP=10]
sweep:
	$(PS) -Action sweep -Preset $(PRESET) -Frames $(FRAMES) -Warmup $(WARMUP) -Wait $(WAIT) -CpuBuild $(CPU_BUILD)
sweep-all:
	$(PS) -Action sweep-all -Frames $(FRAMES) -Warmup $(WARMUP) -Wait $(WAIT) -CpuBuild $(CPU_BUILD)
# Diagnosis (CPU phase, memory kinds, zero-copy bandwidth, CPU access to ReBAR VRAM): make diag [STEP=cpu]
diag:
	$(PS) -Action diag -Step $(STEP)
help:
	$(PS) -Action help -CpuBuild $(CPU_BUILD)
clean:
	$(PS) -Action clean

else
ifneq ($(CPU_BUILD),clang)
$(error CPU_BUILD=$(CPU_BUILD): only the Windows build has a second CPU-phase compiler)
endif
NVCC ?= nvcc
PY ?= python3
BIN := build/hmab

all: $(BIN)
$(BIN): src/main.cu src/cpu_phase.cpp src/cpu_phase.h src/rebar.cpp src/rebar.h ../common/hmab_spec.h
	mkdir -p build
	$(NVCC) -std=c++17 -O2 --fmad=false -arch=sm_$(ARCH) -I../common -Isrc -isystem ../third_party/vulkan-headers/include src/main.cu src/cpu_phase.cpp src/rebar.cpp -o $@ -lpthread -ldl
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
