// CPU half of the HMAB contract for cuda-lab. Kept in its own translation unit so
// that it can be built by a different host compiler than nvcc's (cl.exe on Windows):
// the main build uses clang-cl -msse4.2, the reference build MSVC (see CMakeLists.txt
// and docs/work/findings_0312_2350.md). The interface uses plain types only, so the
// two compilers never exchange STL objects.
#pragma once
#include <stdint.h>

struct alignas(16) Particle {
    float pos[4];
    float vel[4];
};

struct CpuShape {
    uint32_t span_particles;  // particles per span
    uint32_t slots;           // span-aligned slots in the state
    uint32_t spans;           // spans written per round
    uint32_t align_slots;     // thread slot ranges start on tracking page boundaries
};

// Initial state (HMAB_INIT_FRAME).
void hmab_cpu_init(Particle* st, uint32_t n);
// Respawn the spans of (frame, round) on `threads` CPU threads (common/hmab_pool.h: each
// thread writes its own page-aligned slot range); slots_out receives the sh.spans slot
// indices. The result does not depend on `threads`.
void hmab_cpu_mutate(Particle* st, const CpuShape& sh, uint32_t frame, uint32_t round, uint32_t* slots_out, uint32_t threads);
// Readback reduction: particles of the prefix [0, n) with pos.x > 0.
uint32_t hmab_cpu_count(const Particle* st, uint32_t n);
// Compiler and flags this translation unit was built with (for result metadata).
const char* hmab_cpu_build();
