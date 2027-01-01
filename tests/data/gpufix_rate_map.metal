#include <metal_stdlib>
using namespace metal;
kernel void rrm_k(constant rasterization_rate_map_data& d [[buffer(0)]], device float2* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    rasterization_rate_map_decoder dec(d);
    float2 p = dec.map_screen_to_physical_coordinates(float2(i, i * 2), 0);
    float2 s = dec.map_physical_to_screen_coordinates(p, 1);
    out[i] = p + s;
}
