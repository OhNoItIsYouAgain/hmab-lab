// HMAB workload contract shared by metal-lab (C++ host + Metal shaders) and
// cuda-lab (C++ host + CUDA), and by vulkan-lab (C++ host + HLSL compiled to
// SPIR-V). Every value the CPU or GPU writes is derived from integer hashes
// through exact float operations, so all variants of one lab must end with a
// bit-identical state (the checksum invariant).
#pragma once

#if defined(__HLSL_VERSION)
// vulkan-lab shaders (dxc -spirv); HLSL has no standard headers.
typedef uint hmab_u32;
#define HMAB_FN static inline
#elif defined(__METAL_VERSION__)
#include <metal_stdlib>
typedef uint hmab_u32;
#define HMAB_FN static inline
#elif defined(__CUDACC__)
#include <stdint.h>
typedef uint32_t hmab_u32;
#define HMAB_FN static inline __host__ __device__
#else
#include <stdint.h>
typedef uint32_t hmab_u32;
#define HMAB_FN static inline
#endif

// One particle: float4 pos + float4 vel.
#define HMAB_PARTICLE_BYTES 32
#define HMAB_INIT_FRAME 0xFFFFFFFFu

// Integration constants: powers of two keep the step reproducible.
#define HMAB_DT 0.015625f
#define HMAB_DAMP 0.998046875f

typedef struct {
    hmab_u32 offset;  // first particle of this dispatch
    hmab_u32 count;   // particles in this dispatch
    hmab_u32 work;    // integration steps per particle (ALU weight)
    hmab_u32 pad;
} HmabIntegrateParams;

typedef struct {
    hmab_u32 frame;
    hmab_u32 round;
    hmab_u32 spans;           // spans written this round (duplicates allowed)
    hmab_u32 span_particles;  // particles per span
    hmab_u32 slots;           // span-aligned slots in the state
    hmab_u32 pad0, pad1, pad2;
} HmabSpawnParams;

HMAB_FN hmab_u32 hmab_hash(hmab_u32 x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Exact value in [-1, 1) with 16-bit resolution.
HMAB_FN float hmab_unit(hmab_u32 h) {
    return (float)(h & 0xffffu) * (1.0f / 32768.0f) - 1.0f;
}

// Slot (span index in the state) written by span i of (frame, round).
HMAB_FN hmab_u32 hmab_slot(hmab_u32 frame, hmab_u32 round, hmab_u32 i, hmab_u32 slots) {
    hmab_u32 seed = hmab_hash(frame * 0x9E3779B1u + round);
    return hmab_hash(seed ^ (i * 0x85EBCA77u)) % slots;
}

// The (frame, round, component) part of hmab_spawn: constant for a whole round.
// CPU loops compute it once per round, so their speed does not depend on the
// compiler hoisting it out of the particle loop (MSVC does not).
HMAB_FN hmab_u32 hmab_spawn_seed(hmab_u32 frame, hmab_u32 round, hmab_u32 c) {
    return hmab_hash(frame * 0x9E3779B1u + round * 0x632BE5ABu + c * 0x27D4EB2Fu);
}

HMAB_FN float hmab_spawn_from_seed(hmab_u32 p, hmab_u32 seed, hmab_u32 c) {
    if (c == 3u) return 1.0f;
    if (c == 7u) return 0.0f;
    float u = hmab_unit(hmab_hash(p ^ seed));
    return c < 3u ? u : u * (1.0f / 128.0f);
}

// Component c (0..3 pos, 4..7 vel) of particle p respawned in (frame, round).
// Depends only on (p, frame, round, c), so duplicate spans write equal values.
HMAB_FN float hmab_spawn(hmab_u32 p, hmab_u32 frame, hmab_u32 round, hmab_u32 c) {
    return hmab_spawn_from_seed(p, hmab_spawn_seed(frame, round, c), c);
}

// CPU decision fed to the next GPU step: an attractor derived from the count of
// readback particles with pos.x > 0 (an order-independent integer reduction).
HMAB_FN float hmab_center(hmab_u32 count, hmab_u32 c) {
    return hmab_unit(hmab_hash(count * 0x9E3779B1u + c)) * 0.5f;
}
