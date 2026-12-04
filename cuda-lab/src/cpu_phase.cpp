// CPU half of the HMAB contract, moved from main.cu (see cpu_phase.h).
#include "cpu_phase.h"
#include "hmab_spec.h"

static_assert(sizeof(Particle) == HMAB_PARTICLE_BYTES, "particle layout must match the spec");

void hmab_cpu_init(Particle* st, uint32_t n) {
    for (uint32_t p = 0; p < n; ++p)
        for (uint32_t k = 0; k < 4; ++k) {
            st[p].pos[k] = hmab_spawn(p, HMAB_INIT_FRAME, 0, k);
            st[p].vel[k] = hmab_spawn(p, HMAB_INIT_FRAME, 0, k + 4);
        }
}

void hmab_cpu_mutate(Particle* st, const CpuShape& sh, uint32_t f, uint32_t r, uint32_t* slots) {
    // Spawn seed once per round (step 1a, common/hmab_spec.h); bit-identical to hmab_spawn.
    uint32_t seed[8];
    for (uint32_t k = 0; k < 8; ++k) seed[k] = hmab_spawn_seed(f, r, k);
    // Shape in locals: clang-cl defaults to -fno-strict-aliasing (MSVC compatibility), so
    // with sh.* read inside the loops every store to st / slots forces a reload and blocks
    // vectorization (16.1 vs 11.4 ms in the crossover row; step 1f report in docs/work).
    const uint32_t spans = sh.spans, nslots = sh.slots, span_particles = sh.span_particles;
    for (uint32_t i = 0; i < spans; ++i) {
        uint32_t slot = hmab_slot(f, r, i, nslots);
        slots[i] = slot;
        uint32_t p0 = slot * span_particles;
        for (uint32_t j = 0; j < span_particles; ++j) {
            Particle& q = st[p0 + j];
            for (uint32_t k = 0; k < 4; ++k) {
                q.pos[k] = hmab_spawn_from_seed(p0 + j, seed[k], k);
                q.vel[k] = hmab_spawn_from_seed(p0 + j, seed[k + 4], k + 4);
            }
        }
    }
}

uint32_t hmab_cpu_count(const Particle* st, uint32_t n) {
    uint32_t c = 0;
    for (uint32_t p = 0; p < n; ++p) c += st[p].pos[0] > 0.0f;
    return c;
}

#define HMAB_STR2(x) #x
#define HMAB_STR(x) HMAB_STR2(x)
const char* hmab_cpu_build() {
#if defined(__clang__) && defined(_MSC_VER)
    return "clang-cl " __clang_version__
#elif defined(__clang__)
    return "clang " __clang_version__
#elif defined(_MSC_VER)
    return "msvc " HMAB_STR(_MSC_FULL_VER)
#elif defined(__GNUC__)
    return "gcc " __VERSION__
#else
    return "unknown"
#endif
#if defined(__AVX2__)
        " avx2";
#elif defined(__SSE4_2__)
        " sse4.2";
#elif defined(__aarch64__)
        " arm64";
#else
        " sse2";
#endif
}
