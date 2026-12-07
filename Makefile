# Entry point for all labs; each lab owns its own Makefile.
LAB    ?= metal-lab
ARGS   ?=
PRESET ?= ab
STEP   ?= all
WAIT   ?= block
FRAMES ?= 60
WARMUP ?= 10
# One named workload, each lab on its own memory path. See docs/hmab-protocol.md.
USECASE ?= scattered
# make compare: presets to compare two PC labs on (empty: all with results in both); default vulkan-lab against cuda-lab
COMPARE ?=
COMPARE_LAB ?= vulkan-lab
COMPARE_AGAINST ?= cuda-lab
# cuda-lab on Windows: clang = hmab.exe (main), msvc = hmab-msvc.exe (reference CPU phase)
CPU_BUILD ?= clang
SECRET_PATTERNS := tools/secret-patterns.txt
# Python for tools/: on Windows python3 is usually only the Microsoft Store stub.
ifeq ($(OS),Windows_NT)
PY ?= python
else
PY ?= python3
endif

.PHONY: all build run check sweep sweep-all diag profile help clean secrets secrets-all figures tally decide usecase compare

all: build

build run check sweep sweep-all diag profile help clean:
	$(MAKE) -C $(LAB) $(subst build,all,$@) ARGS='$(ARGS)' PRESET=$(PRESET) STEP=$(STEP) WAIT=$(WAIT) FRAMES=$(FRAMES) WARMUP=$(WARMUP) CPU_BUILD=$(CPU_BUILD) $(if $(PROFILER),PROFILER=$(PROFILER)) $(if $(KERNEL),KERNEL=$(KERNEL))

# make usecase USECASE=scattered [LAB=cuda-lab] [FRAMES=60 WARMUP=10] [WAIT=spin]
usecase:
	$(MAKE) -C $(LAB) usecase USECASE=$(USECASE) WAIT=$(WAIT) FRAMES=$(FRAMES) WARMUP=$(WARMUP) CPU_BUILD=$(CPU_BUILD)

# Run before every commit: lines added in staged changes must not match a secret pattern.
# Git is called on its own first: if it fails (not a repository, or Windows "dubious
# ownership"), the scan must fail too instead of reporting an empty diff as clean.
secrets:
	@diff=$$(git diff --cached -U0 --no-color) || { echo "secrets: git diff failed - cannot scan, do not commit" >&2; exit 1; }; \
	if printf '%s\n' "$$diff" | grep -E '^\+' | grep -v -E '^\+\+\+ ' | grep -n -i -E -f $(SECRET_PATTERNS); then \
		echo "secrets: possible secret in staged changes (lines above) - do not commit" >&2; exit 1; \
	else echo "secrets: staged changes clean"; fi

# Same patterns over every tracked file.
secrets-all:
	@files=$$(git ls-files) || { echo "secrets: git ls-files failed - cannot scan" >&2; exit 1; }; \
	if git ls-files -z | xargs -0 grep -n -i -E -f $(SECRET_PATTERNS); then \
		echo "secrets: possible secret in tracked files (lines above)" >&2; exit 1; \
	else echo "secrets: tracked files clean"; fi

# Redraw docs/figures (SVG + data.md) from the newest results of both labs (repeated runs merged by median).
figures:
	$(PY) tools/figures.py

# Count the M1-against-PC comparisons behind the README headline, from the same files as figures.
tally:
	$(PY) tools/tally.py

# Check the PC decision rule of docs/decision-map.md against every PC result, joined across presets.
decide:
	$(PY) tools/decide.py

# Two PC labs on the same presets (default vulkan-lab against cuda-lab): same CPU phase, so rows differ only in the GPU API.
compare:
	$(PY) tools/compare_labs.py $(COMPARE) --wait $(WAIT) --lab $(COMPARE_LAB) --against $(COMPARE_AGAINST)
