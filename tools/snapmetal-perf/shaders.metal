#include <metal_stdlib>
using namespace metal;

struct QuadOut {
    float4 pos [[position]];
    float2 uv;
};

vertex QuadOut perf_vs_fullscreen(uint vid [[vertex_id]]) {
    QuadOut o;
    float2 p[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };
    o.pos = float4(p[vid % 3u], 0.0, 1.0);
    o.uv = float2((p[vid % 3u].x + 1.0) * 0.5, 1.0 - (p[vid % 3u].y + 1.0) * 0.5);
    return o;
}

struct PerfUniforms {
    float time;
    float radius;
    float aspect;
    float mode;
    float4 tint;
};

// Variant 1: vibrant procedural gradient (high-frequency background for Glass/Blur stress)
fragment half4 perf_fs_gradient(QuadOut in [[stage_in]], constant PerfUniforms& u [[buffer(0)]]) {
    float2 uv = in.uv;
    float w1 = 0.5 + 0.5 * sin(uv.x * 14.0 + u.time * 2.5);
    float w2 = 0.5 + 0.5 * cos(uv.y * 18.0 - u.time * 3.1);
    float w3 = 0.5 + 0.5 * sin((uv.x + uv.y) * 10.0 + u.time * 1.9);
    return half4(half(w1), half(w2), half(w3), half(1.0));
}

// Variant 2: 9-tap separable blur fragment shader (tests texture sampling + ALU mix)
fragment half4 perf_fs_blur9(QuadOut in [[stage_in]],
                             texture2d<half> src [[texture(0)]],
                             sampler smp [[sampler(0)]],
                             constant PerfUniforms& u [[buffer(0)]]) {
    float2 texel = float2(1.0 / max(1.0f, float(src.get_width())),
                          1.0 / max(1.0f, float(src.get_height()))) * max(1.0f, u.radius);
    half4 acc = half4(0.0h);
    const half w[5] = { 0.227027h, 0.1945946h, 0.1216216h, 0.054054h, 0.016216h };
    acc += src.sample(smp, in.uv) * w[0];
    for (int i = 1; i < 5; ++i) {
        float2 off = float2(float(i) * texel.x, float(i) * texel.y * 0.35);
        acc += src.sample(smp, in.uv + off) * w[i];
        acc += src.sample(smp, in.uv - off) * w[i];
    }
    return acc * half4(u.tint);
}

// Variant 3: Heavy refraction / Liquid Glass style procedural lens shader
fragment half4 perf_fs_glass_lens(QuadOut in [[stage_in]],
                                  texture2d<half> bg [[texture(0)]],
                                  sampler smp [[sampler(0)]],
                                  constant PerfUniforms& u [[buffer(0)]]) {
    float2 c = in.uv - float2(0.5, 0.5);
    float r = length(c);
    float2 refract_uv = in.uv + c * (0.08 * sin(r * 16.0 - u.time * 4.0));
    half4 col = bg.sample(smp, clamp(refract_uv, float2(0.001), float2(0.999)));
    float rim = smoothstep(0.32, 0.49, r) * (1.0 - smoothstep(0.49, 0.52, r));
    half3 spec = half3(rim * 0.65f);
    return half4(col.rgb * half3(u.tint.rgb) + spec, 1.0h);
}

// Variant 4: Heavy ALU stress (cold pipeline variant A)
fragment half4 perf_fs_alu_waves(QuadOut in [[stage_in]], constant PerfUniforms& u [[buffer(0)]]) {
    float2 p = in.uv * 2.0 - 1.0;
    float v = 0.0;
    for (int i = 1; i <= 6; ++i) {
        float fi = float(i);
        v += sin(p.x * fi * 3.1 + u.time * (0.7 + 0.3 * fi)) *
             cos(p.y * fi * 2.7 - u.time * (0.5 + 0.2 * fi)) / fi;
    }
    float3 c = 0.5 + 0.5 * cos(float3(0.0, 2.1, 4.2) + v * 3.5 + u.time);
    return half4(half3(c), 1.0h);
}

// Variant 5: Function-constant specialized pipeline (tests cold specialization overhead!)
constant uint kPerfStyle [[function_constant(0)]];
fragment half4 perf_fs_specialized(QuadOut in [[stage_in]], constant PerfUniforms& u [[buffer(0)]]) {
    float2 uv = in.uv;
    float a = sin(uv.x * float(4u + kPerfStyle * 3u) + u.time);
    float b = cos(uv.y * float(5u + kPerfStyle * 2u) - u.time);
    float m = 0.5 + 0.5 * (a * b);
    if (kPerfStyle == 1u) return half4(half(m), half(1.0 - m), half(0.4), 1.0h);
    if (kPerfStyle == 2u) return half4(half(0.3), half(m), half(1.0 - m), 1.0h);
    if (kPerfStyle == 3u) return half4(half(1.0 - m), half(0.25), half(m), 1.0h);
    return half4(half(m), half(m * 0.7), half(0.9 - 0.5 * m), 1.0h);
}

// Compute Variant 1: 16x16 box blur compute kernel with threadgroup barrier (tests compute occupancy + UAV write)
kernel void perf_cs_blur16(texture2d<half, access::sample> src [[texture(0)]],
                           texture2d<half, access::write> dst [[texture(1)]],
                           uint2 gid [[thread_position_in_grid]],
                           uint2 tid [[thread_position_in_threadgroup]]) {
    threadgroup half4 tile[16][16];
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    uint w = dst.get_width();
    uint h = dst.get_height();
    float2 uv = (float2(gid) + 0.5) / float2(max(1u, w), max(1u, h));
    tile[tid.y][tid.x] = src.sample(s, uv);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid.x < w && gid.y < h) {
        uint x0 = tid.x > 0u ? tid.x - 1u : tid.x;
        uint x1 = tid.x < 15u ? tid.x + 1u : tid.x;
        uint y0 = tid.y > 0u ? tid.y - 1u : tid.y;
        uint y1 = tid.y < 15u ? tid.y + 1u : tid.y;
        half4 avg = (tile[y0][tid.x] + tile[y1][tid.x] + tile[tid.y][x0] + tile[tid.y][x1] + tile[tid.y][tid.x] * 2.0h) / 6.0h;
        dst.write(avg, gid);
    }
}

// Compute Variant 2: 32x32=1024-thread barrier compute kernel (verifies 1024-thread occupancy!)
kernel void perf_cs_copy_1024(texture2d<half, access::read> src [[texture(0)]],
                              texture2d<half, access::write> dst [[texture(1)]],
                              uint2 gid [[thread_position_in_grid]],
                              uint2 tid [[thread_position_in_threadgroup]]) {
    threadgroup half4 shared_px[32][32];
    uint w = dst.get_width();
    uint h = dst.get_height();
    half4 c = (gid.x < w && gid.y < h) ? src.read(gid) : half4(0.0h);
    shared_px[tid.y][tid.x] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid.x < w && gid.y < h) {
        half4 nb = shared_px[tid.y][tid.x ^ 1u];
        dst.write((c + nb) * 0.5h, gid);
    }
}
