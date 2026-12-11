#include <metal_stdlib>
using namespace metal;

struct VsOut {
    float4 pos [[position]];
    float2 uv;
};

vertex VsOut vs_fullscreen(uint vid [[vertex_id]]) {
    constexpr float2 pos[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0),
    };
    VsOut o;
    o.pos = float4(pos[vid], 0.0, 1.0);
    o.uv = pos[vid] * 0.5 + 0.5;
    return o;
}

fragment float4 fs_solid_color(VsOut in [[stage_in]], constant float4 &col [[buffer(0)]]) {
    return col;
}

fragment float4 fs_gradient(VsOut in [[stage_in]]) {
    float2 uv = clamp(in.uv, 0.0, 1.0);
    return float4(0.2 + 0.7 * uv.x, 0.25 + 0.6 * uv.y, 0.35 + 0.5 * (1.0 - uv.x), 1.0);
}

fragment float4 fs_sample_tex(VsOut in [[stage_in]],
                              texture2d<float> tex [[texture(0)]],
                              sampler smp [[sampler(0)]]) {
    return tex.sample(smp, clamp(in.uv, 0.0, 1.0));
}

fragment float4 fs_sample_lod(VsOut in [[stage_in]],
                              texture2d<float> tex [[texture(0)]],
                              sampler smp [[sampler(0)]],
                              constant float &lod [[buffer(0)]]) {
    return tex.sample(smp, clamp(in.uv, 0.0, 1.0), level(lod));
}

// Framebuffer fetch ([[color(0)]]) — exact GMEM isaml path used by Liquid Glass & fixed_frag
fragment float4 fs_fb_fetch_mul(VsOut in [[stage_in]],
                                float4 dst [[color(0)]],
                                constant float4 &scale [[buffer(0)]]) {
    return float4(dst.rgb * scale.rgb, dst.a * scale.a);
}

// Compute UAV direct write
kernel void cs_write_solid(texture2d<float, access::write> outTex [[texture(0)]],
                           constant float4 &col [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) return;
    outTex.write(col, gid);
}

// Compute sample src -> 3x3 box blur -> write dst
kernel void cs_box_blur_3x3(texture2d<float, access::sample> src [[texture(0)]],
                            texture2d<float, access::write> dst [[texture(1)]],
                            sampler smp [[sampler(0)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint w = dst.get_width(), h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 inv = float2(1.0 / float(w), 1.0 / float(h));
    float2 uv = (float2(gid) + 0.5) * inv;
    float4 acc = float4(0.0);
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            acc += src.sample(smp, uv + float2(dx, dy) * inv);
        }
    }
    dst.write(acc / 9.0, gid);
}

// Compute threadgroup shared memory + barrier (tests ldl/stl + bar)
kernel void cs_threadgroup_bar(texture2d<float, access::read> src [[texture(0)]],
                               texture2d<float, access::write> dst [[texture(1)]],
                               uint2 gid [[thread_position_in_grid]],
                               uint2 tid [[thread_position_in_threadgroup]],
                               uint2 tgSize [[threads_per_threadgroup]]) {
    threadgroup float4 smem[16][16];
    uint w = dst.get_width(), h = dst.get_height();
    uint2 clamped = min(gid, uint2(w - 1, h - 1));
    smem[tid.y][tid.x] = src.read(clamped);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid.x >= w || gid.y >= h) return;
    uint nx = (tid.x + 1u) % tgSize.x;
    uint ny = (tid.y + 1u) % tgSize.y;
    float4 avg = 0.5 * smem[tid.y][tid.x] + 0.5 * smem[ny][nx];
    dst.write(avg, gid);
}

// Compute quad & simd shuffle (tests brcst.active / quad / simd + quadgroup_index)
kernel void cs_quad_simd_test(device float4 *outBuf [[buffer(0)]],
                              uint tid [[thread_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint qlane [[thread_index_in_quadgroup]],
                              uint qidx [[quadgroup_index_in_threadgroup]]) {
    float v = float(qlane + 1u) * 0.1; // 0.1, 0.2, 0.3, 0.4 in each quad
    float x1 = quad_shuffle_xor(v, 1u);
    float x2 = quad_shuffle_xor(v + x1, 2u);
    float qsum = v + x1 + x2; // should be 1.0 for every lane!
    float b0 = quad_broadcast(v, 0u); // should be 0.1
    float ssum = simd_sum(0.03125); // 32 * 0.03125 = 1.0 (or wave_size * 0.03125)
    outBuf[tid] = float4(qsum, b0, ssum, float(qidx));
}

// In-Bin Tile Shader with imageblock (tests ldib/stib + tile average)
struct TileImg {
    half4 color [[color(0)]];
};

kernel void ts_imageblock_scale(imageblock<TileImg, imageblock_layout_implicit> img,
                                device float4 *outAvg [[buffer(0)]],
                                uint2 tid [[thread_position_in_threadgroup]],
                                uint2 tgid [[threadgroup_position_in_grid]],
                                uint2 tgSize [[threads_per_threadgroup]]) {
    ushort2 utid = ushort2(tid);
    TileImg px = img.read(utid);
    half4 c = px.color;
    // Also record average into outAvg via threadgroup reduction
    threadgroup float4 sbuf[64];
    uint lin = tid.y * tgSize.x + tid.x;
    if (lin < 64u) sbuf[lin] = float4(c);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid.x == 0 && tid.y == 0 && tgid.x == 0 && tgid.y == 0) {
        float4 sum = float4(0.0);
        uint cnt = min(tgSize.x * tgSize.y, 64u);
        for (uint i = 0; i < cnt; ++i) sum += sbuf[i];
        outAvg[0] = sum / float(cnt);
    }
    px.color = half4(c.r * half(0.5), c.g * half(1.0), c.b * half(2.0), c.a);
    img.write(px, utid);
}

// P01/P02: Half-precision stib.b.typed.2d.f16.4.imm direct write
kernel void cs_write_f16(texture2d<half, access::write> outTex [[texture(0)]],
                         constant float4 &col [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) return;
    outTex.write(half4(col), gid);
}

// P03: Half-precision read (isam.f16) + write (stib.f16)
kernel void cs_read_write_f16(texture2d<half, access::read> src [[texture(0)]],
                              texture2d<half, access::write> dst [[texture(1)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
    half4 c = src.read(gid);
    dst.write(c, gid);
}

// P05/P06/P07: Half-precision sample (sam.f16) + write (stib.f16) for Private UBWC Tile3
kernel void cs_sample_write_f16(texture2d<half, access::sample> src [[texture(0)]],
                                texture2d<half, access::write> dst [[texture(1)]],
                                sampler smp [[sampler(0)]],
                                uint2 gid [[thread_position_in_grid]]) {
    uint w = dst.get_width(), h = dst.get_height();
    if (gid.x >= w || gid.y >= h) return;
    float2 uv = (float2(gid) + 0.5) / float2(float(w), float(h));
    half4 c = src.sample(smp, uv);
    dst.write(c, gid);
}

// P08: Tile shader raw diagnostics (dumps exact ldib bits + tgSize + tgid, writes constant half4)
kernel void ts_imageblock_raw_dbg(imageblock<TileImg, imageblock_layout_implicit> img,
                                  device uint *dbg [[buffer(0)]],
                                  uint2 tid [[thread_position_in_threadgroup]],
                                  uint2 tgid [[threadgroup_position_in_grid]],
                                  uint2 tgSize [[threads_per_threadgroup]]) {
    ushort2 utid = ushort2(tid);
    TileImg px = img.read(utid);
    if (tid.x == 0 && tid.y == 0 && tgid.x == 0 && tgid.y == 0) {
        dbg[0] = as_type<ushort>(px.color.r) | (uint(as_type<ushort>(px.color.g)) << 16);
        dbg[1] = as_type<ushort>(px.color.b) | (uint(as_type<ushort>(px.color.a)) << 16);
        dbg[2] = tgSize.x;
        dbg[3] = tgSize.y;
        dbg[4] = tgid.x;
        dbg[5] = tgid.y;
        dbg[6] = 0xCAFEBABEu;
        dbg[7] = as_type<uint>(float(px.color.r));
    }
    px.color = half4(half(0.25), half(0.50), half(0.75), half(1.00));
    img.write(px, utid);
}

// P09: Tile shader with float4 imageblock (tests ldib.f32 / stib.f32 on GMEM Tile2)
struct TileImgF32 {
    float4 color [[color(0)]];
};

kernel void ts_imageblock_f32(imageblock<TileImgF32, imageblock_layout_implicit> img,
                              device float4 *outSample [[buffer(0)]],
                              uint2 tid [[thread_position_in_threadgroup]],
                              uint2 tgid [[threadgroup_position_in_grid]]) {
    ushort2 utid = ushort2(tid);
    TileImgF32 px = img.read(utid);
    if (tid.x == 0 && tid.y == 0 && tgid.x == 0 && tgid.y == 0) {
        outSample[0] = px.color;
    }
    px.color = float4(px.color.r * 0.5, px.color.g, px.color.b * 2.0, px.color.a);
    img.write(px, utid);
}

// Q01: DRAM ldib.b.f16 via texture2d<half, access::read_write>
kernel void cs_ldib_dram_f16(texture2d<half, access::read_write> tex [[texture(0)]],
                             device uint *outDbg [[buffer(0)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= tex.get_width() || gid.y >= tex.get_height()) return;
    half4 c = tex.read(gid);
    if (gid.x == 64 && gid.y == 64) {
        outDbg[0] = as_type<ushort>(c.r) | (uint(as_type<ushort>(c.g)) << 16);
        outDbg[1] = as_type<ushort>(c.b) | (uint(as_type<ushort>(c.a)) << 16);
    }
    tex.write(half4(c.r * half(0.5), c.g, c.b * half(2.0), c.a), gid);
}

// Q02: DRAM ldib.b.f32 via texture2d<float, access::read_write>
kernel void cs_ldib_dram_f32(texture2d<float, access::read_write> tex [[texture(0)]],
                             device float4 *outDbg [[buffer(0)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= tex.get_width() || gid.y >= tex.get_height()) return;
    float4 c = tex.read(gid);
    if (gid.x == 64 && gid.y == 64) {
        outDbg[0] = c;
    }
    tex.write(float4(c.r * 0.5, c.g, c.b * 2.0, c.a), gid);
}

// Q03: stl.u16 + bar + ldl.u16 (exact pattern in downsample_8_compute & backdrop_capture!)
kernel void cs_stl_ldl_u16(texture2d<half, access::read> src [[texture(0)]],
                           texture2d<half, access::write> dst [[texture(1)]],
                           uint2 gid [[thread_position_in_grid]],
                           uint2 tid [[thread_position_in_threadgroup]],
                           uint2 tgSize [[threads_per_threadgroup]]) {
    threadgroup half4 smem[16][16];
    uint w = dst.get_width(), h = dst.get_height();
    uint2 clamped = min(gid, uint2(w - 1, h - 1));
    smem[tid.y][tid.x] = src.read(clamped);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gid.x >= w || gid.y >= h) return;
    uint nx = (tid.x + 1u) % tgSize.x;
    uint ny = (tid.y + 1u) % tgSize.y;
    half4 avg = half(0.5) * smem[tid.y][tid.x] + half(0.5) * smem[ny][nx];
    dst.write(avg, gid);
}

// Q04: In-Bin Tile Shader writing to DRAM texture2d<half, access::write> (tests u#8 DRAM vs u#0 GMEM!)
kernel void ts_dram_write_test(imageblock<TileImg, imageblock_layout_implicit> img,
                               texture2d<half, access::write> dramOut [[texture(0)]],
                               uint2 tid [[thread_position_in_threadgroup]],
                               uint2 tgid [[threadgroup_position_in_grid]],
                               uint2 tgSize [[threads_per_threadgroup]]) {
    uint2 gid = tgid * tgSize + tid;
    if (gid.x < dramOut.get_width() && gid.y < dramOut.get_height()) {
        TileImg px = img.read(ushort2(tid));
        // Write constant (0.25, 0.50, 0.75, 1.00) to DRAM texture, AND store px.color to img
        dramOut.write(half4(half(0.25), half(0.50), half(0.75), half(1.00)), gid);
        (void)px;
    }
}

// Q05: In-Bin Tile Shader reading GMEM color via sampled texture? No, test Tile Shader with explicit GMEM clear+write on 32x32 tile
kernel void ts_imageblock_clear_write(imageblock<TileImg, imageblock_layout_implicit> img,
                                      uint2 tid [[thread_position_in_threadgroup]]) {
    TileImg px;
    px.color = half4(half(0.25), half(0.50), half(0.75), half(1.00));
    img.write(px, ushort2(tid));
}

// R06: Fragment shader UAV write (tests SP_GFX_UAV_BASE / CP_LOAD_STATE6 SB6_IBO=0xe like inplace_copy_lph!)
fragment half4 fs_uav_write(VsOut in [[stage_in]],
                            half4 fb [[color(0)]],
                            texture2d<half, access::write> outTex [[texture(0)]]) {
    uint2 p = uint2(in.pos.xy);
    if (p.x < outTex.get_width() && p.y < outTex.get_height()) {
        outTex.write(fb, p);
    }
    return fb;
}

// S01: VOID fragment shader (ZERO color outputs!) writing u#0 (tests S10_FS_ZERO_OUTPUTS on A750!)
fragment void fs_void_uav_u0(VsOut in [[stage_in]],
                             half4 fb [[color(0)]],
                             texture2d<half, access::write> outTex [[texture(0)]]) {
    uint2 p = uint2(in.pos.xy);
    if (p.x < outTex.get_width() && p.y < outTex.get_height()) {
        outTex.write(fb, p);
    }
}

// S02..S04: VOID fragment shader reading [[color(0)]] and writing u#3 (EXACT inplace_copy_lph shape!)
fragment void fs_void_uav_u3(VsOut in [[stage_in]],
                             half4 fb [[color(0)]],
                             texture2d<half, access::write> outTex [[texture(3)]]) {
    uint2 p = uint2(in.pos.xy);
    if (p.x < outTex.get_width() && p.y < outTex.get_height()) {
        outTex.write(fb, p);
    }
}

// S08: Long compute shader (~4000 insns, instrlen ~250) with forward jump >3500 insns
#define S08_OP(x) acc = fma(acc, 0.9999f, float(x) * 1e-6f); acc = sin(acc) * 0.0001f + acc * 0.9999f;
#define S08_8(b)  S08_OP(b+0) S08_OP(b+1) S08_OP(b+2) S08_OP(b+3) S08_OP(b+4) S08_OP(b+5) S08_OP(b+6) S08_OP(b+7)
#define S08_64(b) S08_8(b+0) S08_8(b+8) S08_8(b+16) S08_8(b+24) S08_8(b+32) S08_8(b+40) S08_8(b+48) S08_8(b+56)
#define S08_256(b) S08_64(b+0) S08_64(b+64) S08_64(b+128) S08_64(b+192)
kernel void cs_long_jump_test(texture2d<half, access::write> dst [[texture(0)]],
                              constant uint &skipFlag [[buffer(0)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
    float acc = 0.8f;
    if (skipFlag == 0u) {
        S08_256(0)
        S08_256(256)
    }
    dst.write(half4(half(acc), half(0.4), half(0.2), half(1.0)), gid);
}

// ============================================================================
// D01..D07: Full-Buffer CPU-Reference Regression & Diagnostics Suite
// ============================================================================

struct D01Pixel {
    half4 color;
};

struct D01BlurUniforms {
    ushort2 slice_size;
    short2  axis;
    uint2   tex_size;
    float   weights[11];
};

// D01: Separable X/Y blur using explicit imageblock + dynamic UBO slice_size where
// LocalSize < slice_size (reproduces Opt 4B-2 column-drop vertical-stripe bug!).
kernel void cs_d01_sep_blur_ib(imageblock<D01Pixel, imageblock_layout_explicit> ib,
                               texture2d<half, access::read> src [[texture(0)]],
                               texture2d<half, access::write> dst [[texture(1)]],
                               constant D01BlurUniforms &u [[buffer(0)]],
                               ushort2 tid [[thread_position_in_threadgroup]],
                               ushort2 tgSize [[threads_per_threadgroup]],
                               ushort2 tgPos [[threadgroup_position_in_grid]]) {
    ushort2 origin = tgPos * u.slice_size;
    for (ushort ly = tid.y; ly < u.slice_size.y; ly += tgSize.y) {
        for (ushort lx = tid.x; lx < u.slice_size.x; lx += tgSize.x) {
            int2 p = int2(origin) + int2(lx, ly);
            float4 acc = float4(0.0);
            for (int k = -5; k <= 5; ++k) {
                int2 sp = clamp(p + int2(u.axis) * k, int2(0), int2(u.tex_size) - int2(1));
                acc += u.weights[k + 5] * float4(src.read(uint2(sp)));
            }
            threadgroup_imageblock D01Pixel *slot = ib.data(ushort2(lx, ly));
            slot->color = half4(acc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid.x | tid.y) == 0u) {
        dst.write(ib.slice(ib.data(ushort2(0, 0))->color, u.slice_size), origin);
    }
}

struct D02SimdUniforms {
    short2  src_offset;
    short2  fill_offset;
    ushort  horiz;
    half    gain;
    ushort2 tex_size;
};

// D02 (Compute): Dynamic-delta half4 simd_shuffle_and_fill_down + transposed imageblock write
// (exact shape of QuartzCore compute_simd_blur_23!).
kernel void cs_d02_simd_blur_half4(imageblock<D01Pixel, imageblock_layout_explicit> ib,
                                   texture2d<half, access::read> src [[texture(0)]],
                                   texture2d<half, access::write> dst [[texture(1)]],
                                   constant D02SimdUniforms &u [[buffer(0)]],
                                   constant half *weights [[buffer(1)]],
                                   ushort2 tgPos [[threadgroup_position_in_grid]],
                                   ushort2 tid [[thread_position_in_threadgroup]],
                                   ushort simd_lane [[thread_index_in_simdgroup]],
                                   ushort simd_group [[simdgroup_index_in_threadgroup]]) {
    ushort2 local_xy = (u.horiz != 0u) ? ushort2(simd_lane, simd_group) : ushort2(simd_group, simd_lane);
    ushort2 tile_origin = tgPos * ushort2(32u, 32u);
    short2 p0 = u.src_offset + short2(tile_origin) + short2(local_xy);
    half4 v0 = src.read(ushort2(p0));
    half4 v1 = src.read(ushort2(p0 + u.fill_offset));
    half4 acc = half4(0.0h);
    for (ushort i = 0u; i < 23u; ++i) {
        half4 s = simd_shuffle_and_fill_down(v0, v1, i, 32u);
        acc = fma(half4(weights[i]), s, acc);
    }
    half4 out_c = half4(acc.rgb * u.gain, acc.a);
    threadgroup_imageblock D01Pixel *slot = ib.data(local_xy);
    slot->color = out_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid.x | tid.y) == 0u) {
        dst.write(ib.slice(ib.data(ushort2(0, 0))->color, ushort2(32u, 32u)), tile_origin);
    }
}

// D02 (Tile): Dynamic-delta half4 simd_shuffle_and_fill_down writing implicit GMEM imageblock
// (exact shape of QuartzCore tile_simd_blur_23!).
kernel void ts_d02_simd_blur_half4(imageblock<TileImg, imageblock_layout_implicit> img,
                                   texture2d<half, access::read> src [[texture(0)]],
                                   constant D02SimdUniforms &u [[buffer(0)]],
                                   constant half *weights [[buffer(1)]],
                                   ushort2 tgPos [[threadgroup_position_in_grid]],
                                   ushort2 tgSize [[threads_per_threadgroup]],
                                   ushort simd_lane [[thread_index_in_simdgroup]],
                                   ushort simd_group [[simdgroup_index_in_threadgroup]]) {
    ushort2 local_xy = (u.horiz != 0u) ? ushort2(simd_lane, simd_group) : ushort2(simd_group, simd_lane);
    short2 p0 = u.src_offset + short2(tgPos * tgSize) + short2(local_xy);
    half4 v0 = src.read(ushort2(p0));
    half4 v1 = src.read(ushort2(p0 + u.fill_offset));
    half4 acc = half4(0.0h);
    for (ushort i = 0u; i < 23u; ++i) {
        half4 s = simd_shuffle_and_fill_down(v0, v1, i, 32u);
        acc = fma(half4(weights[i]), s, acc);
    }
    TileImg px;
    px.color = half4(acc.rgb * u.gain, acc.a);
    img.write(px, local_xy);
}

// D03: Spatially varying non-uniform pattern FS + tile_average_luma_quad tile shader.
fragment float4 fs_d03_pattern(VsOut in [[stage_in]],
                               constant uint2 &dims [[buffer(0)]]) {
    uint x = uint(in.pos.x);
    uint y = uint(in.pos.y);
    float fx = float(x) / float(max(dims.x, 1u));
    float fy = float(y) / float(max(dims.y, 1u));
    float chk = (((x >> 2u) ^ (y >> 2u)) & 1u) ? 0.25f : 0.0f;
    float r = clamp(0.15f + 0.60f * fx + chk, 0.0f, 1.0f);
    float g = clamp(0.10f + 0.65f * fy + 0.15f * float((x + y) & 3u) / 3.0f, 0.0f, 1.0f);
    float b = clamp(0.20f + 0.55f * (1.0f - fx) * (0.5f + 0.5f * fy), 0.0f, 1.0f);
    float a = (((x >> 3u) + (y >> 3u)) & 1u) ? 1.0f : 0.0f;
    return float4(r, g, b, a);
}

kernel void ts_d03_avg_luma_quad(imageblock<TileImg, imageblock_layout_implicit> img,
                                 constant uint2 &dims [[buffer(0)]],
                                 device float2 *outQuads [[buffer(1)]],
                                 ushort qlane [[thread_index_in_quadgroup]],
                                 ushort2 tid [[thread_position_in_threadgroup]],
                                 ushort2 tgid [[threadgroup_position_in_grid]],
                                 ushort2 tgSize [[threads_per_threadgroup]]) {
    uint2 gid = uint2(tgid) * uint2(tgSize) + uint2(tid);
    TileImg px = img.read(tid);
    half4 c = px.color;
    float luma = dot(float3(c.rgb), float3(0.2126f, 0.7152f, 0.0722f));
    float alpha = float(c.a);
    float l1 = luma + quad_shuffle_xor(luma, 1u);
    float lsum = l1 + quad_shuffle_xor(l1, 2u);
    float a1 = alpha + quad_shuffle_xor(alpha, 1u);
    float asum = a1 + quad_shuffle_xor(a1, 2u);
    if (qlane == 0u && gid.x < dims.x && gid.y < dims.y) {
        uint qx = gid.x >> 1u;
        uint qy = gid.y >> 1u;
        outQuads[qy * (dims.x >> 1u) + qx] = float2(lsum * 0.25f, asum * 0.25f);
    }
}

// D04: Liquid Glass "More Tinted" (explicit level(lod) mip sampling + blur_fill darken/lighten/normal
//      + 4x4 face_cm color matrix + MTLFunctionConstantValues specialization isolation).
constant bool fc_d04_more_tinted [[function_constant(0)]];
constant bool fc_d04_apply_cm    [[function_constant(1)]];

struct D04GlassUniforms {
    uint2  dims;
    float  base_lod_scale;
    float  blur_fill_lod;
    float  darken_opacity;
    float  lighten_opacity;
    float  normal_opacity;
    float  pad0;
    float4 cm_r;
    float4 cm_g;
    float4 cm_b;
    float4 cm_bias;
};

fragment float4 fs_d04_liquid_glass(VsOut in [[stage_in]],
                                    texture2d<half, access::sample> backdrop [[texture(0)]],
                                    sampler smp [[sampler(0)]],
                                    constant D04GlassUniforms &u [[buffer(0)]]) {
    float2 uv = (floor(in.pos.xy) + 0.5f) / float2(u.dims);
    float base_lod = clamp(uv.x * u.base_lod_scale, 0.0f, 4.0f);
    float4 base_c = float4(backdrop.sample(smp, uv, level(base_lod)));
    float3 rgb = base_c.rgb;
    if (fc_d04_more_tinted) {
        float3 fill = float4(backdrop.sample(smp, uv, level(u.blur_fill_lod))).rgb;
        rgb = mix(rgb, min(rgb, fill), u.darken_opacity);
        rgb = mix(rgb, max(rgb, fill), u.lighten_opacity);
        rgb = mix(rgb, fill, u.normal_opacity);
    }
    if (fc_d04_apply_cm) {
        float4 c4 = float4(rgb, 1.0f);
        rgb = float3(dot(u.cm_r, c4), dot(u.cm_g, c4), dot(u.cm_b, c4)) + u.cm_bias.rgb;
    }
    return float4(clamp(rgb, 0.0f, 1.0f), 1.0f);
}

// D05: Multi-bin GMEM Tile Writeback Seam Test (global pixel-index transform + ColorStore).
fragment float4 fs_d05_seed(VsOut in [[stage_in]],
                            constant uint2 &dims [[buffer(0)]]) {
    uint x = uint(in.pos.x);
    uint y = uint(in.pos.y);
    float r = float(x) / float(dims.x);
    float g = float(y) / float(dims.y);
    float b = float((x ^ y) & 255u) / 255.0f;
    return float4(r, g, b, 1.0f);
}

kernel void ts_d05_multi_bin_wb(imageblock<TileImg, imageblock_layout_implicit> img,
                                constant uint2 &dims [[buffer(0)]],
                                ushort2 tid [[thread_position_in_threadgroup]],
                                ushort2 tgid [[threadgroup_position_in_grid]],
                                ushort2 tgSize [[threads_per_threadgroup]]) {
    uint2 gid = uint2(tgid) * uint2(tgSize) + uint2(tid);
    TileImg px = img.read(tid);
    float3 c = float3(px.color.rgb);
    float tag = float(((gid.x >> 5u) * 7u + (gid.y >> 5u) * 13u) & 31u) / 64.0f;
    px.color = half4(half(c.r * 0.5f + tag),
                     half(c.g * 0.5f + 0.25f),
                     half(1.0f - c.b * 0.5f),
                     half(1.0h));
    img.write(px, tid);
}

// D06: Compute 2x2 mipmap downsample + explicit-LOD variable blur fragment pass.
kernel void cs_d06_mip_downsample(texture2d<half, access::read> src [[texture(0)]],
                                  texture2d<half, access::write> dst [[texture(1)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;
    uint2 p = gid * 2u;
    float4 c00 = float4(src.read(p + uint2(0u, 0u)));
    float4 c10 = float4(src.read(p + uint2(1u, 0u)));
    float4 c01 = float4(src.read(p + uint2(0u, 1u)));
    float4 c11 = float4(src.read(p + uint2(1u, 1u)));
    dst.write(half4((c00 + c10 + c01 + c11) * 0.25f), gid);
}

fragment float4 fs_d06_var_blur_lod(VsOut in [[stage_in]],
                                    texture2d<half, access::sample> mipTex [[texture(0)]],
                                    sampler smp [[sampler(0)]],
                                    constant uint2 &dims [[buffer(0)]]) {
    float2 uv = (floor(in.pos.xy) + 0.5f) / float2(dims);
    float lod = clamp(4.0f * uv.x, 0.0f, 4.0f);
    return float4(mipTex.sample(smp, uv, level(lod)));
}

// D07: ISA BO Slab Stress — 64+ distinct specialized pipelines via function_constant salt.
constant uint fc_d07_salt  [[function_constant(10)]];
constant bool fc_d07_heavy [[function_constant(11)]];

kernel void cs_d07_slab_stress(device uint *outBuf [[buffer(0)]],
                               uint tid [[thread_position_in_grid]]) {
    uint h = (fc_d07_salt * 0x9e3779b1u) ^ (tid * 0x85ebca6bu);
    if (fc_d07_heavy) {
        uint x = h;
        for (uint i = 0u; i < 64u; ++i) {
            x = (x * 1664525u + 1013904223u) ^ (x >> 13u);
        }
        h ^= (x & 0xffu);
    }
    outBuf[fc_d07_salt * 64u + tid] = h;
}


