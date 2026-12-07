BUILD   := build
COMMON  := ../common
CXX     := clang++
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -fobjc-arc -I$(COMMON)
LDFLAGS := -framework Metal -framework Foundation
METAL   := xcrun -sdk macosx metal
PY      := python3

BIN      := $(BUILD)/hmab
METALLIB := $(BUILD)/hmab.metallib
PRESET   ?= ab
PRESETS  := ab rounds state recomp dispatches crossover latency blockfill tracking gpureads gather inflight inflight-wide
ARGS     ?=
FRAMES   ?= 60
WARMUP   ?= 10
# CPU wait for the GPU in sweeps: block | spin
WAIT     ?= block
# Named workload: scattered (UMA path on this machine). See ../docs/hmab-protocol.md.
USECASE  ?= scattered
# diag step: all | cpu | phase | shared | cache
STEP     ?= all
CPU_BENCH := $(BUILD)/diag/cpu_bench
CPU_BENCH_SRC := ../cuda-lab/diag/cpu_bench.cpp
CPU_PHASE := $(BUILD)/diag/cpu_phase
SHARED_READ := $(BUILD)/diag/shared_read

.PHONY: all run check sweep sweep-all diag profile help clean usecase

all: $(BIN) $(METALLIB)

# make run ARGS="--variant dual --upload pages --track mprotect"
run: all
	$(BIN) $(ARGS)

$(BIN): src/main.mm $(COMMON)/hmab_spec.h $(COMMON)/hmab_pool.h $(COMMON)/hmab_ranges.h | $(BUILD)
	$(CXX) $(CXXFLAGS) src/main.mm -o $@ $(LDFLAGS)

$(METALLIB): shaders/hmab.metal $(COMMON)/hmab_spec.h | $(BUILD)
	$(METAL) -O2 -I$(COMMON) shaders/hmab.metal -o $@

$(BUILD):
	mkdir -p $@

# Checksum invariant: every variant and copy policy ends in the same state.
check: all
	$(PY) scripts/hmab.py check

# make sweep PRESET=ab|rounds|state|recomp|dispatches|crossover|latency|blockfill|tracking|gpureads|gather|inflight|inflight-wide [WAIT=spin] [FRAMES=60 WARMUP=10]
sweep: all
	$(PY) scripts/hmab.py sweep $(PRESET) --frames $(FRAMES) --warmup $(WARMUP) --wait $(WAIT)

# make usecase USECASE=scattered [WAIT=spin] [FRAMES=60 WARMUP=10]
usecase: all
	$(PY) scripts/hmab.py usecase $(USECASE) --frames $(FRAMES) --warmup $(WARMUP) --wait $(WAIT)

sweep-all: all
	@for p in $(PRESETS); do $(PY) scripts/hmab.py sweep $$p --frames $(FRAMES) --warmup $(WARMUP) --wait $(WAIT) || exit 1; done

# Diagnosis: make diag [STEP=cpu|phase|shared|cache]; cpu/phase: steps 0a/0b (CPU phase), shared: shared
# against private GPU reads (diag/shared_read.mm, findings_0412_0845 Q1), cache: CPU cache residence (findings_0712_2010)
diag: all $(CPU_BENCH) $(CPU_PHASE) $(SHARED_READ)
	$(PY) scripts/diag.py $(STEP)

$(CPU_BENCH): $(CPU_BENCH_SRC) $(COMMON)/hmab_spec.h
	mkdir -p $(dir $@)
	$(CXX) -std=c++17 -O2 -Wall -Wextra -I$(COMMON) $(CPU_BENCH_SRC) -o $@

$(CPU_PHASE): diag/cpu_phase.mm $(COMMON)/hmab_spec.h
	mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) diag/cpu_phase.mm -o $@ $(LDFLAGS)

$(SHARED_READ): diag/shared_read.mm
	mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) diag/shared_read.mm -o $@ $(LDFLAGS)

# One run recorded by Instruments (Metal System Trace): make profile ARGS="--variant dual --upload gather --download readback"
profile: all
	$(PY) scripts/hmab.py profile --args="$(ARGS)"

help: all
	$(BIN) --help

clean:
	rm -rf $(BUILD)
