# Entry point for all labs; each lab owns its own Makefile.
LAB    ?= metal-lab
ARGS   ?=
PRESET ?= ab

.PHONY: all build run check sweep sweep-all help clean

all: build

build run check sweep sweep-all help clean:
	$(MAKE) -C $(LAB) $(subst build,all,$@) ARGS='$(ARGS)' PRESET=$(PRESET)
