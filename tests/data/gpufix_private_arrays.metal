#include <metal_stdlib>
using namespace metal;
// Thread-private arrays with data-dependent indices; integer-only so results are bit-exact.
kernel void priv_dyn64(const device uint* in [[buffer(0)]], device uint* out [[buffer(1)]]) {
    uint a[64];
    for (uint i = 0; i < 64; ++i) a[i] = in[i] ^ (i * 2654435761u);
    for (uint i = 0; i < 16; ++i) { uint j = in[64 + i] & 63u; a[j] += in[80 + i]; }
    uint acc = 0;
    for (uint i = 0; i < 16; ++i) { uint j = in[96 + i] & 63u; acc = acc * 31u + a[j]; }
    out[0] = acc;
    out[1] = a[in[112] & 63u];
    out[2] = a[63];
    out[3] = a[(in[113] & 31u) + 32u];
}
kernel void priv_dyn100(const device uint* in [[buffer(0)]], device uint* out [[buffer(1)]]) {
    ushort a[100];
    for (uint i = 0; i < 100; ++i) a[i] = ushort(in[i] >> 3);
    for (uint i = 0; i < 12; ++i) { uint j = in[128 + i] % 100u; a[j] = ushort(a[j] * 3u + i); }
    uint acc = 7;
    for (uint i = 0; i < 20; ++i) { uint j = in[160 + i] % 100u; acc = (acc << 1) ^ a[j]; }
    out[0] = acc;
    out[1] = a[99];
}
kernel void priv_dyn24(const device uint* in [[buffer(0)]], device uint* out [[buffer(1)]]) {
    uint a[24];
    for (uint i = 0; i < 24; ++i) a[i] = in[i] + i;
    for (uint i = 0; i < 8; ++i) { uint j = in[32 + i] % 24u; a[j] ^= in[40 + i]; }
    uint acc = 0;
    for (uint i = 0; i < 8; ++i) acc += a[in[48 + i] % 24u];
    out[0] = acc;
}
// The kernel's own thread limit (air.max_work_group_size).
[[max_total_threads_per_threadgroup(16)]]
kernel void priv_mwg16(const device uint* in [[buffer(0)]], device uint* out [[buffer(1)]]) {
    out[0] = in[0] + 16u;
}
// ~976 B of arrays a thread: not in registers; with the kernel's limit of 16 threads it fits in
// 16 KiB of threadgroup memory (without the limit it would need a device buffer).
template <uint N>
static uint mwg_walk(uint seed, uint gid) {
    uint a[N];
    uint s = seed ^ (gid * 2654435761u);
    for (uint i = 0u; i < N; ++i) { s = s * 1664525u + 1013904223u; a[i] = s; }
    uint acc = 0u, idx = gid % N;
    for (uint k = 0u; k < 64u; ++k) { idx = (a[idx] >> 7u) % N; acc += a[idx]; a[(idx * 7u + k) % N] ^= acc; }
    return acc;
}
[[max_total_threads_per_threadgroup(16)]]
kernel void priv_tg_mwg16(const device uint* in [[buffer(0)]], device uint* out [[buffer(1)]],
                          uint gid [[thread_position_in_grid]]) {
    out[gid] = mwg_walk<120u>(in[0], gid) ^ mwg_walk<121u>(in[0] + 1u, gid);
}
