ARCH ?= 86
ARGS ?=
PRESET ?= ab
FRAMES ?= 60
WARMUP ?= 10
# CPU wait for the GPU in sweeps: block | spin
WAIT ?= block
# diag step: all | build | cpu | mem | gpu | pattern | sched | rebar | nvapi
# profile: nsys (timeline) | ncu (one kernel, KERNEL=name)
PROFILER ?= nsys
KERNEL ?=
STEP ?= all
# Host compiler of the CPU phase (Windows): clang = hmab.exe (main), msvc = hmab-msvc.exe (reference)
CPU_BUILD ?= clang
# Named workload: scattered (one copy per dirty range on this machine). See ../docs/hmab-protocol.md.
USECASE ?= scattered
PRESETS := ab rounds state recomp dispatches crossover latency blockfill tracking gpureads gather inflight inflight-wide

.PHONY: all run check sweep sweep-all diag profile help clean usecase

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
usecase:
	$(PS) -Action usecase -Usecase $(USECASE) -Frames $(FRAMES) -Warmup $(WARMUP) -Wait $(WAIT) -CpuBuild $(CPU_BUILD)
sweep-all:
	$(PS) -Action sweep-all -Frames $(FRAMES) -Warmup $(WARMUP) -Wait $(WAIT) -CpuBuild $(CPU_BUILD)
# Diagnosis (CPU phase, memory kinds, zero-copy bandwidth, CPU access to ReBAR VRAM): make diag [STEP=cpu]
diag:
	$(PS) -Action diag -Step $(STEP)
# One run under Nsight: make profile ARGS="--variant dual --upload gather --download readback" [PROFILER=nsys|ncu] [KERNEL=integrate]
# The leading space keeps PowerShell from reading "--variant ..." as a parameter name.
profile:
	$(PS) -Action profile -CpuBuild $(CPU_BUILD) -Profiler $(PROFILER) -Kernel "$(KERNEL)" -ProfileArgs " $(ARGS)"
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
$(BIN): src/main.cu src/cpu_phase.cpp src/cpu_phase.h ../common/hmab_spec.h
	mkdir -p build
	$(NVCC) -std=c++17 -O2 --fmad=false -arch=sm_$(ARCH) -I../common -Isrc src/main.cu src/cpu_phase.cpp -o $@ -lpthread
run: all
	$(BIN) $(ARGS)
check: all
	$(PY) scripts/hmab.py check
sweep: all
	$(PY) scripts/hmab.py sweep $(PRESET) --frames $(FRAMES) --warmup $(WARMUP) --wait $(WAIT)
usecase: all
	$(PY) scripts/hmab.py usecase $(USECASE) --frames $(FRAMES) --warmup $(WARMUP) --wait $(WAIT)
sweep-all: all
	@for p in $(PRESETS); do $(PY) scripts/hmab.py sweep $$p --frames $(FRAMES) --warmup $(WARMUP) --wait $(WAIT) || exit 1; done
diag:
	@echo "diag is Windows-only for now (MSVC/clang-cl builds, thread affinity)"; exit 1
profile: all
	$(PY) scripts/hmab.py profile --profiler $(PROFILER) $(if $(KERNEL),--kernel $(KERNEL)) --args="$(ARGS)"
help: all
	$(BIN) --help
clean:
	$(RM) -r build
endif
