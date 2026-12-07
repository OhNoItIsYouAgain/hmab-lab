// HMAB d3d12-lab compute shaders: the GPU half of the contract (common/hmab_spec.h), the kernels
// of vulkan-lab/shaders/hmab.hlsl (and cuda-lab/src/main.cu). Compiled per entry point to DXIL by
// the Windows SDK's dxc (CMakeLists.txt). Differences from vulkan-lab (docs/work/PLAN_d3d12.md):
// - bindings by register: root UAVs u0-u2, root SRVs t0-t1, 8 root constants at b0;
// - root descriptors have no bounds checks, so every guarded load is an explicit branch (HLSL
//   2018 evaluates both sides of ?: and &&, which vulkan-lab's shaders rely on being harmless);
// - the thread index is (group.y * 65535 + group.x) * 256 + index: D3D12 allows at most 65,535
//   groups per dimension, and the host splits larger dispatches over y.
//
// Exactness: HMAB_DT is 2^-6, so x * DT is exact and a fused or unfused multiply-add gives the
// same bits; `precise` keeps the compiler from reassociating the damping product into it.
#include "hmab_spec.h"

RWByteAddressBuffer state : register(u0);     // particles: float4 pos, float4 vel (32 bytes)
RWByteAddressBuffer counters : register(u1);  // E: one decision per round
RWByteAddressBuffer read_out : register(u2);  // --gpu-reads: XOR of the read passes
ByteAddressBuffer items : register(t0);       // gather: (offset, length) pairs, read in place
ByteAddressBuffer src : register(t1);         // gather: the host copy of the state

struct Push { uint a, b, c, d, e, f, g, h; };
ConstantBuffer<Push> pc : register(b0);

static const uint kGroupsX = 65535u;  // groups per row of a split dispatch (host: kMaxGroupsX)
uint thread_index(uint3 g, uint t) { return (g.y * kGroupsX + g.x) * 256u + t; }

// integrate / integrate_mapped: a = first particle, b = count, c = work steps,
// d = CPU decision, e = 1 if the decision is counters[f] (variant E).
uint decision() { return pc.e != 0 ? counters.Load(pc.f * 4) : pc.d; }

void hmab_step(inout float4 p4, inout float4 v4, uint count, uint work) {
    float3 cen = float3(hmab_center(count, 0u), hmab_center(count, 1u), hmab_center(count, 2u));
    precise float3 p = p4.xyz;
    precise float3 v = v4.xyz;
    for (uint k = 0; k < work; ++k) {
        v = mad(cen - p, HMAB_DT, v) * HMAB_DAMP;
        p = mad(v, HMAB_DT, p);
    }
    p4.xyz = p;
    v4.xyz = v;
}

// VRAM (C, E, F): every thread loads and stores its own particle as two float4.
[numthreads(256, 1, 1)]
void integrate(uint3 g : SV_GroupID, uint t : SV_GroupIndex) {
    uint id = thread_index(g, t);
    if (id >= pc.b) return;
    uint at = (pc.a + id) * 32;
    float4 p4 = asfloat(state.Load4(at)), v4 = asfloat(state.Load4(at + 16));
    hmab_step(p4, v4, decision(), pc.c);
    state.Store4(at, asuint(p4));
    state.Store4(at + 16, asuint(v4));
}

// Host memory over PCIe (D), as cuda-lab's integrate_mapped: a wave of 32 loads and stores its
// 32 particles as one contiguous 1 KiB run (lane l takes float4 l and l + 32) and exchanges the
// halves between lanes. Needs 32 wave lanes (checked on the host); a group of 256 is 8 waves of
// consecutive thread indices.
uint4 lane4(uint4 v, uint src_lane) { return WaveReadLaneAt(v, src_lane); }
// a or b by a lane mask (all ones = b), as bit operations, so no predicated half-wave stores.
uint4 blend4(uint4 a, uint4 b, uint m) { return (a & ~m) | (b & m); }

[numthreads(256, 1, 1)]
void integrate_mapped(uint3 g : SV_GroupID, uint t : SV_GroupIndex) {
    uint lane = WaveGetLaneIndex();
    uint first = thread_index(g, t) - lane;  // first particle of this wave, relative to pc.a
    if (first >= pc.b) return;  // whole wave: the exchanges below need all 32 lanes
    uint n4 = 2 * min(32u, pc.b - first);  // float4 in this wave's run
    uint run = (pc.a + first) * 32;
    uint4 a = uint4(0, 0, 0, 0), b = uint4(0, 0, 0, 0);
    if (lane < n4) a = state.Load4(run + lane * 16);
    if (lane + 32 < n4) b = state.Load4(run + (lane + 32) * 16);
    // Particle `lane` is float4 2*lane (pos) and 2*lane+1 (vel): in a for lanes 0-15, in b above.
    uint upper = 0u - (uint)(lane >= 16);
    float4 p4 = asfloat(blend4(lane4(a, (2 * lane) & 31), lane4(b, (2 * lane) & 31), upper));
    float4 v4 = asfloat(blend4(lane4(a, (2 * lane + 1) & 31), lane4(b, (2 * lane + 1) & 31), upper));
    hmab_step(p4, v4, decision(), pc.c);
    // Back to run order: float4 l is half (l & 1) of particle l / 2, float4 l + 32 of particle 16 + l / 2.
    uint odd = 0u - (lane & 1);
    uint4 lo = blend4(lane4(asuint(p4), lane >> 1), lane4(asuint(v4), lane >> 1), odd);
    uint4 hi = blend4(lane4(asuint(p4), 16 + (lane >> 1)), lane4(asuint(v4), 16 + (lane >> 1)), odd);
    if (lane < n4) state.Store4(run + lane * 16, lo);
    if (lane + 32 < n4) state.Store4(run + (lane + 32) * 16, hi);
}

// E: the CPU's respawn on the GPU. a = frame, b = round, c = spans, d = span particles, e = slots.
// Duplicate spans write equal values; atomic exchanges make the overlapping writes well defined.
[numthreads(256, 1, 1)]
void spawn(uint3 g : SV_GroupID, uint t : SV_GroupIndex) {
    uint id = thread_index(g, t);
    if (id >= pc.c * pc.d) return;
    uint i = id / pc.d, j = id % pc.d;
    uint p = hmab_slot(pc.a, pc.b, i, pc.e) * pc.d + j;
    uint orig;
    for (uint k = 0; k < 4; ++k) {
        state.InterlockedExchange(p * 32 + k * 4, asuint(hmab_spawn(p, pc.a, pc.b, k)), orig);
        state.InterlockedExchange(p * 32 + 16 + k * 4, asuint(hmab_spawn(p, pc.a, pc.b, k + 4)), orig);
    }
}

// E: the CPU's readback count on the GPU. a = prefix particles, b = counter index.
[numthreads(256, 1, 1)]
void count_positive(uint3 g : SV_GroupID, uint t : SV_GroupIndex) {
    uint id = thread_index(g, t);
    bool positive = false;
    if (id < pc.a) positive = asfloat(state.Load(id * 32)) > 0.0f;
    uint n = WaveActiveCountBits(positive);
    if (WaveIsFirstLane() && n != 0) counters.InterlockedAdd(pc.b * 4, n);
}

// --gpu-reads: one read-only pass over the state as 16-byte words. a = words. Every word is
// XORed into read_out: order-independent, and the pass cannot be optimized away.
[numthreads(256, 1, 1)]
void read_pass(uint3 g : SV_GroupID, uint t : SV_GroupIndex) {
    uint id = thread_index(g, t);
    uint4 w = uint4(0, 0, 0, 0);
    if (id < pc.a) w = state.Load4(id * 16);
    uint v = WaveActiveBitXor(w.x ^ w.y ^ w.z ^ w.w);
    if (WaveIsFirstLane() && v != 0) read_out.InterlockedXor(0, v);
}

// --upload gather: one dispatch copies every range of the round. a = items. 32 threads per item
// (offset and length are multiples of 32 bytes, at most 4 KiB) read the host copy and write VRAM.
[numthreads(256, 1, 1)]
void gather(uint3 g : SV_GroupID, uint t : SV_GroupIndex) {
    uint id = thread_index(g, t);
    uint w = id / 32, lane = id % 32;
    if (w >= pc.a) return;
    uint2 it = items.Load2(w * 8);
    for (uint i = it.x / 16 + lane, e = (it.x + it.y) / 16; i < e; i += 32) state.Store4(i * 16, src.Load4(i * 16));
}
