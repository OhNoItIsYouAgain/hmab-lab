# d3d12-lab is one diagnostic, not an HMAB lab (README.md): no workload contract, no
# presets, no sweeps. The common target names exist so that the root Makefile's LAB=
# forwarding fails with a clear message instead of a missing rule.
STEP ?= d3d12copy

.PHONY: all run check sweep sweep-all diag profile help clean

ifeq ($(OS),Windows_NT)
PS := powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1

all:
	$(PS) -Action all
# make diag LAB=d3d12-lab [STEP=d3d12copy|info]
diag:
	$(PS) -Action diag -Step $(STEP)
help:
	$(PS) -Action help
clean:
	$(PS) -Action clean
else
all diag help clean:
	@echo "d3d12-lab is Windows-only (D3D12)"; exit 1
endif

run check sweep sweep-all profile usecase:
	@echo "d3d12-lab is a single diagnostic, not a lab: only make diag LAB=d3d12-lab (README.md)"; exit 1
