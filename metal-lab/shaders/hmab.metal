#include <metal_stdlib>
#include "hmab_spec.h"
using namespace metal;

struct Particle {
    float4 pos;
    float4 vel;
};
static_assert(sizeof(Particle) == HMAB_PARTICLE_BYTES, "particle layout must match the spec");

// GPU half of a round: integrate every particle toward the CPU-chosen center.
kernel void integrate(device Particle* state [[buffer(0)]],
                      constant uint& count [[buffer(1)]],
                      constant HmabIntegrateParams& prm [[buffer(2)]],
                      uint tid [[thread_position_in_grid]]) {
    if (tid >= prm.count) return;
    uint i = prm.offset + tid;
    float3 cen = float3(hmab_center(count, 0), hmab_center(count, 1), hmab_center(count, 2));
    float3 p = state[i].pos.xyz;
    float3 v = state[i].vel.xyz;
    for (uint k = 0; k < prm.work; ++k) {
        v = fma(cen - p, float3(HMAB_DT), v) * HMAB_DAMP;
        p = fma(v, float3(HMAB_DT), p);
    }
    state[i].pos.xyz = p;
    state[i].vel.xyz = v;
}

// GPU-only variant: the CPU logic (respawn dirty spans) done on the GPU.
kernel void spawn(device Particle* state [[buffer(0)]],
                  constant HmabSpawnParams& prm [[buffer(1)]],
                  uint tid [[thread_position_in_grid]]) {
    if (tid >= prm.spans * prm.span_particles) return;
    uint i = tid / prm.span_particles;
    uint j = tid % prm.span_particles;
    uint p = hmab_slot(prm.frame, prm.round, i, prm.slots) * prm.span_particles + j;
    state[p].pos = float4(hmab_spawn(p, prm.frame, prm.round, 0), hmab_spawn(p, prm.frame, prm.round, 1),
                          hmab_spawn(p, prm.frame, prm.round, 2), hmab_spawn(p, prm.frame, prm.round, 3));
    state[p].vel = float4(hmab_spawn(p, prm.frame, prm.round, 4), hmab_spawn(p, prm.frame, prm.round, 5),
                          hmab_spawn(p, prm.frame, prm.round, 6), hmab_spawn(p, prm.frame, prm.round, 7));
}

// GPU-only variant: the CPU readback reduction done on the GPU.
kernel void count_positive(device const Particle* state [[buffer(0)]],
                           device atomic_uint* out [[buffer(1)]],
                           constant uint& n [[buffer(2)]],
                           uint tid [[thread_position_in_grid]]) {
    uint v = (tid < n && state[tid].pos.x > 0.0f) ? 1u : 0u;
    uint s = simd_sum(v);
    if (simd_is_first() && s > 0) atomic_fetch_add_explicit(out, s, memory_order_relaxed);
}
