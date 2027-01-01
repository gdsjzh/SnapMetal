#include <metal_stdlib>
using namespace metal;
// A kernel this driver cannot compile today: a 200-element thread-private array indexed with
// run-time values (register-held private arrays stop at 128 scalars). The runtime must refuse
// its pipeline with an error. When private memory makes it compile, replace it with another
// kernel that cannot be built, or drop the test that uses it.
kernel void priv_dyn200(const device uint* in [[buffer(0)]], device uint* out [[buffer(1)]]) {
    uint a[200];
    for (uint i = 0; i < 200; ++i) a[i] = in[i] * 3u + i;
    for (uint i = 0; i < 16; ++i) { uint j = in[200 + i] % 200u; a[j] += in[216 + i]; }
    uint acc = 1;
    for (uint i = 0; i < 16; ++i) { uint j = in[232 + i] % 200u; acc = acc * 33u + a[j]; }
    out[0] = acc;
    out[1] = a[199];
}
// A kernel it can compile, from the same library.
kernel void add_one(const device uint* in [[buffer(0)]], device uint* out [[buffer(1)]],
                    uint3 gid [[thread_position_in_grid]]) {
    out[gid.x] = in[gid.x] + 1u;
}
