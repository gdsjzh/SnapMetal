#include "snapmetal/a750_3d.hpp"
#include "snapmetal/a750_context.hpp"
#include "snapmetal/a750_regs.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace snapmetal::a750 {

namespace {

uint32_t float_bits(float v) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

uint32_t xy_pack(uint32_t x, uint32_t y) noexcept {
    return (x & 0x3fffu) | ((y & 0x3fffu) << 16u);
}

uint16_t f32_to_f16(float value) noexcept;

void pack_gmem_clear_dw(const float rgba[4],
                        gmem::PixelFormat fmt,
                        bool srgb,
                        uint32_t out_dw[4]) noexcept {
    auto clamp01 = [](float x) noexcept -> float {
        return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
    };
    auto lin_to_srgb = [&](float x) noexcept -> float {
        const float c = clamp01(x);
        if (!srgb) return c;
        return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    };
    auto to_u8 = [&](float x, bool apply_srgb) noexcept -> uint32_t {
        const float v = apply_srgb ? lin_to_srgb(x) : clamp01(x);
        return static_cast<uint32_t>(v * 255.0f + 0.5f) & 0xffu;
    };
    auto to_s8 = [](float x) noexcept -> uint32_t {
        const float c = x < -1.0f ? -1.0f : (x > 1.0f ? 1.0f : x);
        return static_cast<uint32_t>(static_cast<int8_t>(std::lround(c * 127.0f))) & 0xffu;
    };
    auto to_u16 = [&](float x) noexcept -> uint32_t {
        return static_cast<uint32_t>(clamp01(x) * 65535.0f + 0.5f) & 0xffffu;
    };
    auto to_s16 = [](float x) noexcept -> uint32_t {
        const float c = x < -1.0f ? -1.0f : (x > 1.0f ? 1.0f : x);
        return static_cast<uint32_t>(static_cast<int16_t>(std::lround(c * 32767.0f))) & 0xffffu;
    };
    auto to_u10 = [&](float x) noexcept -> uint32_t {
        return static_cast<uint32_t>(clamp01(x) * 1023.0f + 0.5f) & 0x3ffu;
    };
    auto to_u2 = [&](float x) noexcept -> uint32_t {
        return static_cast<uint32_t>(clamp01(x) * 3.0f + 0.5f) & 0x3u;
    };

    // Adreno A6XX/A7XX GMEM TILE6_2 stores pixels in canonical WZYX (RGBA) channel order,
    // ignoring COLOR_SWAP; BLIT_EVENT_STORE applies COLOR_SWAP when resolving to Linear DRAM.
    // Pack all GMEM clear values in canonical RGBA / R5G6B5 / R5G5B5A1 / R10G10B10A2 order!
    auto f32_to_u11 = [](float x) noexcept -> uint32_t {
        if (!(x > 0.0f)) return 0u;
        const uint32_t f = float_bits(x);
        const int32_t exp = static_cast<int32_t>((f >> 23u) & 0xffu) - 127 + 15;
        const uint32_t mant = f & 0x7fffffu;
        if (exp <= 0) return 0u;
        if (exp >= 31) return 0x7dfu; // max finite 11-bit float
        return (static_cast<uint32_t>(exp) << 6u) | (mant >> 17u);
    };
    auto f32_to_u10 = [](float x) noexcept -> uint32_t {
        if (!(x > 0.0f)) return 0u;
        const uint32_t f = float_bits(x);
        const int32_t exp = static_cast<int32_t>((f >> 23u) & 0xffu) - 127 + 15;
        const uint32_t mant = f & 0x7fffffu;
        if (exp <= 0) return 0u;
        if (exp >= 31) return 0x3dfu; // max finite 10-bit float
        return (static_cast<uint32_t>(exp) << 5u) | (mant >> 18u);
    };
    out_dw[0] = out_dw[1] = out_dw[2] = out_dw[3] = 0u;
    switch (fmt) {
    case gmem::PixelFormat::BGRA8Unorm:
    case gmem::PixelFormat::RGBA8Unorm:
        out_dw[0] = to_u8(rgba[0], true) | (to_u8(rgba[1], true) << 8u) |
                    (to_u8(rgba[2], true) << 16u) | (to_u8(rgba[3], false) << 24u);
        break;
    case gmem::PixelFormat::RGBA8Snorm:
        out_dw[0] = to_s8(rgba[0]) | (to_s8(rgba[1]) << 8u) |
                    (to_s8(rgba[2]) << 16u) | (to_s8(rgba[3]) << 24u);
        break;
    case gmem::PixelFormat::RGBA8Uint:
    case gmem::PixelFormat::RGBA8Sint:
        out_dw[0] = (static_cast<uint32_t>(static_cast<int32_t>(rgba[0])) & 0xffu) |
                    ((static_cast<uint32_t>(static_cast<int32_t>(rgba[1])) & 0xffu) << 8u) |
                    ((static_cast<uint32_t>(static_cast<int32_t>(rgba[2])) & 0xffu) << 16u) |
                    ((static_cast<uint32_t>(static_cast<int32_t>(rgba[3])) & 0xffu) << 24u);
        break;
    case gmem::PixelFormat::RG8Unorm:
        out_dw[0] = to_u8(rgba[0], true) | (to_u8(rgba[1], true) << 8u);
        break;
    case gmem::PixelFormat::RG8Snorm:
        out_dw[0] = to_s8(rgba[0]) | (to_s8(rgba[1]) << 8u);
        break;
    case gmem::PixelFormat::RG8Uint:
    case gmem::PixelFormat::RG8Sint:
        out_dw[0] = (static_cast<uint32_t>(static_cast<int32_t>(rgba[0])) & 0xffu) |
                    ((static_cast<uint32_t>(static_cast<int32_t>(rgba[1])) & 0xffu) << 8u);
        break;
    case gmem::PixelFormat::R8Unorm:
        out_dw[0] = to_u8(rgba[0], true);
        break;
    case gmem::PixelFormat::R8Snorm:
        out_dw[0] = to_s8(rgba[0]);
        break;
    case gmem::PixelFormat::R8Uint:
    case gmem::PixelFormat::R8Sint:
        out_dw[0] = static_cast<uint32_t>(static_cast<int32_t>(rgba[0])) & 0xffu;
        break;
    case gmem::PixelFormat::A8Unorm:
        out_dw[0] = to_u8(rgba[3], false);
        break;
    case gmem::PixelFormat::B5G6R5Unorm: {
        const uint32_t r5 = static_cast<uint32_t>(clamp01(rgba[0]) * 31.0f + 0.5f) & 0x1fu;
        const uint32_t g6 = static_cast<uint32_t>(clamp01(rgba[1]) * 63.0f + 0.5f) & 0x3fu;
        const uint32_t b5 = static_cast<uint32_t>(clamp01(rgba[2]) * 31.0f + 0.5f) & 0x1fu;
        out_dw[0] = r5 | (g6 << 5u) | (b5 << 11u);
        break;
    }
    case gmem::PixelFormat::ABGR4Unorm: {
        const uint32_t r4 = static_cast<uint32_t>(clamp01(rgba[0]) * 15.0f + 0.5f) & 0xfu;
        const uint32_t g4 = static_cast<uint32_t>(clamp01(rgba[1]) * 15.0f + 0.5f) & 0xfu;
        const uint32_t b4 = static_cast<uint32_t>(clamp01(rgba[2]) * 15.0f + 0.5f) & 0xfu;
        const uint32_t a4 = static_cast<uint32_t>(clamp01(rgba[3]) * 15.0f + 0.5f) & 0xfu;
        out_dw[0] = r4 | (g4 << 4u) | (b4 << 8u) | (a4 << 12u);
        break;
    }
    case gmem::PixelFormat::BGR5A1Unorm:
    case gmem::PixelFormat::A1BGR5Unorm: {
        const uint32_t r5 = static_cast<uint32_t>(clamp01(rgba[0]) * 31.0f + 0.5f) & 0x1fu;
        const uint32_t g5 = static_cast<uint32_t>(clamp01(rgba[1]) * 31.0f + 0.5f) & 0x1fu;
        const uint32_t b5 = static_cast<uint32_t>(clamp01(rgba[2]) * 31.0f + 0.5f) & 0x1fu;
        const uint32_t a1 = (clamp01(rgba[3]) >= 0.5f) ? 1u : 0u;
        out_dw[0] = r5 | (g5 << 5u) | (b5 << 10u) | (a1 << 15u);
        break;
    }
    case gmem::PixelFormat::RGB10A2Unorm:
    case gmem::PixelFormat::BGR10A2Unorm:
        out_dw[0] = to_u10(rgba[0]) | (to_u10(rgba[1]) << 10u) | (to_u10(rgba[2]) << 20u) |
                    (to_u2(rgba[3]) << 30u);
        break;
    case gmem::PixelFormat::RGB10A2Uint:
        out_dw[0] = (static_cast<uint32_t>(rgba[0] < 0.0f ? 0.0f : rgba[0]) & 0x3ffu) |
                    ((static_cast<uint32_t>(rgba[1] < 0.0f ? 0.0f : rgba[1]) & 0x3ffu) << 10u) |
                    ((static_cast<uint32_t>(rgba[2] < 0.0f ? 0.0f : rgba[2]) & 0x3ffu) << 20u) |
                    ((static_cast<uint32_t>(rgba[3] < 0.0f ? 0.0f : rgba[3]) & 0x3u) << 30u);
        break;
    case gmem::PixelFormat::RG11B10Float:
        out_dw[0] = f32_to_u11(rgba[0]) | (f32_to_u11(rgba[1]) << 11u) | (f32_to_u10(rgba[2]) << 22u);
        break;
    case gmem::PixelFormat::BGR10XR:
        out_dw[0] = to_u10(rgba[0]) | (to_u10(rgba[1]) << 10u) | (to_u10(rgba[2]) << 20u) |
                    (3u << 30u);
        break;
    case gmem::PixelFormat::RGBA16Float:
        out_dw[0] = static_cast<uint32_t>(f32_to_f16(rgba[0])) |
                    (static_cast<uint32_t>(f32_to_f16(rgba[1])) << 16u);
        out_dw[1] = static_cast<uint32_t>(f32_to_f16(rgba[2])) |
                    (static_cast<uint32_t>(f32_to_f16(rgba[3])) << 16u);
        break;
    case gmem::PixelFormat::RG16Float:
        out_dw[0] = static_cast<uint32_t>(f32_to_f16(rgba[0])) |
                    (static_cast<uint32_t>(f32_to_f16(rgba[1])) << 16u);
        break;
    case gmem::PixelFormat::R16Float:
        out_dw[0] = static_cast<uint32_t>(f32_to_f16(rgba[0]));
        break;
    case gmem::PixelFormat::RGBA16Unorm:
    case gmem::PixelFormat::BGRA10XR:
        out_dw[0] = to_u16(rgba[0]) | (to_u16(rgba[1]) << 16u);
        out_dw[1] = to_u16(rgba[2]) | (to_u16(rgba[3]) << 16u);
        break;
    case gmem::PixelFormat::RGBA16Snorm:
        out_dw[0] = to_s16(rgba[0]) | (to_s16(rgba[1]) << 16u);
        out_dw[1] = to_s16(rgba[2]) | (to_s16(rgba[3]) << 16u);
        break;
    case gmem::PixelFormat::RG16Unorm:
        out_dw[0] = to_u16(rgba[0]) | (to_u16(rgba[1]) << 16u);
        break;
    case gmem::PixelFormat::RG16Snorm:
        out_dw[0] = to_s16(rgba[0]) | (to_s16(rgba[1]) << 16u);
        break;
    case gmem::PixelFormat::R16Unorm:
        out_dw[0] = to_u16(rgba[0]);
        break;
    case gmem::PixelFormat::R16Snorm:
        out_dw[0] = to_s16(rgba[0]);
        break;
    case gmem::PixelFormat::RGBA16Uint:
    case gmem::PixelFormat::RGBA16Sint:
        out_dw[0] = (static_cast<uint32_t>(static_cast<int32_t>(rgba[0])) & 0xffffu) |
                    ((static_cast<uint32_t>(static_cast<int32_t>(rgba[1])) & 0xffffu) << 16u);
        out_dw[1] = (static_cast<uint32_t>(static_cast<int32_t>(rgba[2])) & 0xffffu) |
                    ((static_cast<uint32_t>(static_cast<int32_t>(rgba[3])) & 0xffffu) << 16u);
        break;
    case gmem::PixelFormat::RG16Uint:
    case gmem::PixelFormat::RG16Sint:
        out_dw[0] = (static_cast<uint32_t>(static_cast<int32_t>(rgba[0])) & 0xffffu) |
                    ((static_cast<uint32_t>(static_cast<int32_t>(rgba[1])) & 0xffffu) << 16u);
        break;
    case gmem::PixelFormat::R16Uint:
    case gmem::PixelFormat::R16Sint:
        out_dw[0] = static_cast<uint32_t>(static_cast<int32_t>(rgba[0])) & 0xffffu;
        break;
    case gmem::PixelFormat::RGBA32Uint:
    case gmem::PixelFormat::RGBA32Sint:
    case gmem::PixelFormat::RG32Uint:
    case gmem::PixelFormat::R32Uint:
    case gmem::PixelFormat::RG32Sint:
    case gmem::PixelFormat::R32Sint:
        for (int i = 0; i < 4; ++i) {
            out_dw[i] = static_cast<uint32_t>(static_cast<int64_t>(rgba[i]));
        }
        break;
    default:
        for (int i = 0; i < 4; ++i) {
            out_dw[i] = float_bits(rgba[i]);
        }
        break;
    }
}

A2dIfmt a2d_ifmt_for_pixel_format(gmem::PixelFormat fmt, bool srgb) noexcept {
    (void)srgb;
    switch (fmt) {
    case gmem::PixelFormat::R8Snorm:
    case gmem::PixelFormat::RG8Snorm:
    case gmem::PixelFormat::RGBA8Snorm:
        return A2dIfmt::Snorm8;
    case gmem::PixelFormat::RGBA16Float:
    case gmem::PixelFormat::RG16Float:
    case gmem::PixelFormat::R16Float:
    case gmem::PixelFormat::RG11B10Float:
    case gmem::PixelFormat::RGB9E5Float:
    case gmem::PixelFormat::RGB10A2Unorm:
    case gmem::PixelFormat::BGR10A2Unorm:
    case gmem::PixelFormat::BGR10XR:
        return A2dIfmt::Float16;
    case gmem::PixelFormat::RG32Float:
    case gmem::PixelFormat::R32Float:
    case gmem::PixelFormat::RGBA32Float:
    case gmem::PixelFormat::BGRA10XR:
    case gmem::PixelFormat::R16Unorm:
    case gmem::PixelFormat::R16Snorm:
    case gmem::PixelFormat::RG16Unorm:
    case gmem::PixelFormat::RG16Snorm:
    case gmem::PixelFormat::RGBA16Unorm:
    case gmem::PixelFormat::RGBA16Snorm:
        return A2dIfmt::Float32;
    case gmem::PixelFormat::R8Uint:
    case gmem::PixelFormat::R8Sint:
    case gmem::PixelFormat::RG8Uint:
    case gmem::PixelFormat::RG8Sint:
    case gmem::PixelFormat::RGBA8Uint:
    case gmem::PixelFormat::RGBA8Sint:
        return A2dIfmt::Int8;
    case gmem::PixelFormat::R16Uint:
    case gmem::PixelFormat::R16Sint:
    case gmem::PixelFormat::RG16Uint:
    case gmem::PixelFormat::RG16Sint:
    case gmem::PixelFormat::RGBA16Uint:
    case gmem::PixelFormat::RGBA16Sint:
    case gmem::PixelFormat::RGB10A2Uint:
        return A2dIfmt::Int16;
    case gmem::PixelFormat::R32Uint:
    case gmem::PixelFormat::R32Sint:
    case gmem::PixelFormat::RG32Uint:
    case gmem::PixelFormat::RG32Sint:
    case gmem::PixelFormat::RGBA32Uint:
    case gmem::PixelFormat::RGBA32Sint:
        return A2dIfmt::Int32;
    default:
        // A2D SOLID_COLOR expects pre-encoded sRGB u8 bytes with R2D_UNORM8 (0).
        return A2dIfmt::Unorm8;
    }
}

A2dOutputIfmtType a2d_output_ifmt_type_for_pixel_format(gmem::PixelFormat fmt) noexcept {
    switch (fmt) {
    case gmem::PixelFormat::R8Uint:
    case gmem::PixelFormat::RG8Uint:
    case gmem::PixelFormat::RGBA8Uint:
    case gmem::PixelFormat::R16Uint:
    case gmem::PixelFormat::RG16Uint:
    case gmem::PixelFormat::RGBA16Uint:
    case gmem::PixelFormat::RGB10A2Uint:
    case gmem::PixelFormat::R32Uint:
    case gmem::PixelFormat::RG32Uint:
    case gmem::PixelFormat::RGBA32Uint:
        return A2dOutputIfmtType::Uint;
    case gmem::PixelFormat::R8Sint:
    case gmem::PixelFormat::RG8Sint:
    case gmem::PixelFormat::RGBA8Sint:
    case gmem::PixelFormat::R16Sint:
    case gmem::PixelFormat::RG16Sint:
    case gmem::PixelFormat::RGBA16Sint:
    case gmem::PixelFormat::R32Sint:
    case gmem::PixelFormat::RG32Sint:
    case gmem::PixelFormat::RGBA32Sint:
        return A2dOutputIfmtType::Sint;
    default:
        return A2dOutputIfmtType::Float;
    }
}

uint16_t f32_to_f16(float value) noexcept {
    const uint32_t bits = float_bits(value);
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xffu) - 127 + 15;
    const uint32_t mant = bits & 0x7fffffu;
    if ((bits & 0x7fffffffu) == 0u) return static_cast<uint16_t>(sign);
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | (mant >> 13u));
}

bool map_vertex_format(VertexFormat vf,
                       A7xxFormat* out_fmt,
                       ColorSwap* out_swap,
                       bool* out_float) noexcept {
    if (!out_fmt || !out_swap || !out_float) return false;
    *out_swap = ColorSwap::Wzyx;
    switch (vf) {
    case VertexFormat::Float1:
        *out_fmt = A7xxFormat::Fmt32Float;
        *out_float = true;
        return true;
    case VertexFormat::Float2:
        *out_fmt = A7xxFormat::Fmt3232Float;
        *out_float = true;
        return true;
    case VertexFormat::Float3:
        *out_fmt = static_cast<A7xxFormat>(0x74u); // FMT6_32_32_32_FLOAT
        *out_float = true;
        return true;
    case VertexFormat::Float4:
        *out_fmt = A7xxFormat::Fmt32323232Float;
        *out_float = true;
        return true;
    case VertexFormat::UChar4Norm:
        *out_fmt = A7xxFormat::Fmt8888Unorm;
        *out_float = true;
        return true;
    case VertexFormat::UChar4NormBgra:
        *out_fmt = A7xxFormat::Fmt8888Unorm;
        *out_swap = ColorSwap::Wxyz;
        *out_float = true;
        return true;
    case VertexFormat::Half1:
        *out_fmt = A7xxFormat::Fmt16Float;
        *out_float = true;
        return true;
    case VertexFormat::Half2:
        *out_fmt = A7xxFormat::Fmt1616Float;
        *out_float = true;
        return true;
    case VertexFormat::Half3:
        *out_fmt = A7xxFormat::Fmt161616Float; // 0x5a = FMT6_16_16_16_FLOAT
        *out_float = true;
        return true;
    case VertexFormat::Half4:
        *out_fmt = A7xxFormat::Fmt16161616Float;
        *out_float = true;
        return true;
    case VertexFormat::UShort2Norm:
        *out_fmt = A7xxFormat::Fmt1616Unorm;
        *out_float = true;
        return true;
    case VertexFormat::UShort4Norm:
        *out_fmt = A7xxFormat::Fmt16161616Unorm;
        *out_float = true;
        return true;
    case VertexFormat::Short2Norm:
        *out_fmt = A7xxFormat::Fmt1616Snorm;
        *out_float = true;
        return true;
    case VertexFormat::Short4Norm:
        *out_fmt = A7xxFormat::Fmt16161616Snorm;
        *out_float = true;
        return true;
    case VertexFormat::UChar4:
        *out_fmt = A7xxFormat::Fmt8888Uint;
        *out_float = false;
        return true;
    case VertexFormat::UShort2:
        *out_fmt = A7xxFormat::Fmt1616Uint;
        *out_float = false;
        return true;
    case VertexFormat::UShort4:
        *out_fmt = A7xxFormat::Fmt16161616Uint;
        *out_float = false;
        return true;
    case VertexFormat::UChar1:
        *out_fmt = A7xxFormat::Fmt8Uint;
        *out_float = false;
        return true;
    case VertexFormat::UChar2:
        *out_fmt = A7xxFormat::Fmt88Uint;
        *out_float = false;
        return true;
    case VertexFormat::UChar3:
        *out_fmt = A7xxFormat::Fmt888Uint;
        *out_float = false;
        return true;
    case VertexFormat::UChar1Norm:
        *out_fmt = A7xxFormat::Fmt8Unorm;
        *out_float = true;
        return true;
    case VertexFormat::UChar2Norm:
        *out_fmt = A7xxFormat::Fmt88Unorm;
        *out_float = true;
        return true;
    case VertexFormat::UChar3Norm:
        *out_fmt = A7xxFormat::Fmt888Unorm;
        *out_float = true;
        return true;
    case VertexFormat::Char1:
        *out_fmt = A7xxFormat::Fmt8Sint;
        *out_float = false;
        return true;
    case VertexFormat::Char2:
        *out_fmt = A7xxFormat::Fmt88Sint;
        *out_float = false;
        return true;
    case VertexFormat::Char3:
        *out_fmt = A7xxFormat::Fmt888Sint;
        *out_float = false;
        return true;
    case VertexFormat::Char4:
        *out_fmt = A7xxFormat::Fmt8888Sint;
        *out_float = false;
        return true;
    case VertexFormat::Char1Norm:
        *out_fmt = A7xxFormat::Fmt8Snorm;
        *out_float = true;
        return true;
    case VertexFormat::Char2Norm:
        *out_fmt = A7xxFormat::Fmt88Snorm;
        *out_float = true;
        return true;
    case VertexFormat::Char3Norm:
        *out_fmt = A7xxFormat::Fmt888Snorm;
        *out_float = true;
        return true;
    case VertexFormat::Char4Norm:
        *out_fmt = A7xxFormat::Fmt8888Snorm;
        *out_float = true;
        return true;
    case VertexFormat::UShort1:
        *out_fmt = A7xxFormat::Fmt16Uint;
        *out_float = false;
        return true;
    case VertexFormat::UShort3:
        *out_fmt = A7xxFormat::Fmt161616Uint;
        *out_float = false;
        return true;
    case VertexFormat::UShort1Norm:
        *out_fmt = A7xxFormat::Fmt16Unorm;
        *out_float = true;
        return true;
    case VertexFormat::UShort3Norm:
        *out_fmt = A7xxFormat::Fmt161616Unorm;
        *out_float = true;
        return true;
    case VertexFormat::Short1:
        *out_fmt = A7xxFormat::Fmt16Sint;
        *out_float = false;
        return true;
    case VertexFormat::Short2:
        *out_fmt = A7xxFormat::Fmt1616Sint;
        *out_float = false;
        return true;
    case VertexFormat::Short3:
        *out_fmt = A7xxFormat::Fmt161616Sint;
        *out_float = false;
        return true;
    case VertexFormat::Short4:
        *out_fmt = A7xxFormat::Fmt16161616Sint;
        *out_float = false;
        return true;
    case VertexFormat::Short1Norm:
        *out_fmt = A7xxFormat::Fmt16Snorm;
        *out_float = true;
        return true;
    case VertexFormat::Short3Norm:
        *out_fmt = A7xxFormat::Fmt161616Snorm;
        *out_float = true;
        return true;
    case VertexFormat::UInt1:
        *out_fmt = A7xxFormat::Fmt32Uint;
        *out_float = false;
        return true;
    case VertexFormat::UInt2:
        *out_fmt = A7xxFormat::Fmt3232Uint;
        *out_float = false;
        return true;
    case VertexFormat::UInt3:
        *out_fmt = A7xxFormat::Fmt323232Uint;
        *out_float = false;
        return true;
    case VertexFormat::UInt4:
        *out_fmt = A7xxFormat::Fmt32323232Uint;
        *out_float = false;
        return true;
    case VertexFormat::Int1:
        *out_fmt = A7xxFormat::Fmt32Sint;
        *out_float = false;
        return true;
    case VertexFormat::Int2:
        *out_fmt = A7xxFormat::Fmt3232Sint;
        *out_float = false;
        return true;
    case VertexFormat::Int3:
        *out_fmt = A7xxFormat::Fmt323232Sint;
        *out_float = false;
        return true;
    case VertexFormat::Int4:
        *out_fmt = A7xxFormat::Fmt32323232Sint;
        *out_float = false;
        return true;
    case VertexFormat::UInt1010102Norm:
        *out_fmt = A7xxFormat::Fmt1010102Unorm;
        *out_float = true;
        return true;
    case VertexFormat::Int1010102Norm:
        *out_fmt = A7xxFormat::Fmt1010102Snorm;
        *out_float = true;
        return true;
    }
    return false;
}

uint32_t encode_load_state6_header(uint32_t dst_off,
                                   uint32_t state_type,
                                   uint32_t state_src,
                                   uint32_t state_block,
                                   uint32_t num_unit) noexcept {
    return (dst_off & 0x3fffu) | ((state_type & 0x3u) << 14u) | ((state_src & 0x3u) << 16u) |
           ((state_block & 0xfu) << 18u) | ((num_unit & 0x3ffu) << 22u);
}

bool emit_load_state6(Pm4Stream& s,
                      Pm4Opcode opcode,
                      uint32_t dst_off,
                      uint32_t state_type,
                      uint32_t state_src,
                      uint32_t state_block,
                      uint32_t num_unit,
                      uint64_t src_gpu_va) noexcept {
    if (!s.emit_pkt7(opcode, 3u)) return false;
    if (!s.emit_raw(encode_load_state6_header(dst_off, state_type, state_src, state_block,
                                              num_unit))) {
        return false;
    }
    if (!s.emit_u64(src_gpu_va)) return false;
    return true;
}

uint32_t encode_rb_mrt_buf_info(gmem::PixelFormat fmt,
                                bool srgb,
                                TileMode tile_mode,
                                bool* out_valid,
                                bool ubwc = false) noexcept {
    (void)srgb;
    A7xxFormat hw_fmt = A7xxFormat::Fmt8888Unorm;
    ColorSwap swap = ColorSwap::Wzyx;
    if (!map_render_target_format(fmt, &hw_fmt, &swap)) {
        if (out_valid) *out_valid = false;
        return 0u;
    }
    if (out_valid) *out_valid = true;
    // Adreno A6XX/A7XX CCU/RB ignores COLOR_SWAP on TILE6_2/TILE6_3 (canonical WZYX storage).
    const ColorSwap eff_swap = (tile_mode == TileMode::Linear) ? swap : ColorSwap::Wzyx;
    const uint32_t lossless = (ubwc && tile_mode == TileMode::Tile3) ? (1u << 11u) : 0u;
    return (static_cast<uint32_t>(hw_fmt) & 0xffu) |
           ((static_cast<uint32_t>(tile_mode) & 0x3u) << 8u) |
           lossless |
           ((static_cast<uint32_t>(eff_swap) & 0x3u) << 13u);
}

uint32_t encode_msaa_samples(uint8_t samples) noexcept {
    if (samples >= 4u) return 2u; // MSAA_FOUR
    if (samples >= 2u) return 1u; // MSAA_TWO
    return 0u;                    // MSAA_ONE
}

bool emit_msaa_state(Pm4Stream& s, uint8_t samples) noexcept {
    const uint32_t ms = encode_msaa_samples(samples);
    const uint32_t dest_cntl = (samples <= 1u) ? (1u << 2u) /* MSAA_DISABLE */ : ms;
    return s.emit_reg(regs::kRbRasMsaaCntl, ms) &&
           s.emit_reg(regs::kRbDestMsaaCntl, dest_cntl) &&
           s.emit_reg(regs::kGrasScRasMsaaCntl, ms) &&
           s.emit_reg(regs::kGrasScDestMsaaCntl, dest_cntl) &&
           s.emit_reg(regs::kTpl1RasMsaaCntl, ms) &&
           s.emit_reg(regs::kTpl1DestMsaaCntl, dest_cntl);
}

bool emit_msaa_state_bv(Pm4Stream& s, uint8_t samples) noexcept {
    const uint32_t ms = encode_msaa_samples(samples);
    const uint32_t dest_cntl = (samples <= 1u) ? (1u << 2u) /* MSAA_DISABLE */ : ms;
    // PIPE_BV has no TPL1/RB blocks — emit GRAS_SC MSAA state ONLY (never TPL1_* on BV!).
    return s.emit_reg(regs::kGrasScRasMsaaCntl, ms) &&
           s.emit_reg(regs::kGrasScDestMsaaCntl, dest_cntl);
}

bool fs_uses_any_bary(const compiler::CompiledShader& sh) noexcept {
    return sh.uses_bary || sh.uses_bary_linear ||
           sh.uses_bary_centroid || sh.uses_bary_sample ||
           sh.uses_bary_linear_centroid || sh.uses_bary_linear_sample;
}

bool fs_supports_thread128(const compiler::CompiledShader& sh) noexcept {
    // Metal 32-lane simdgroup operations require THREAD64 (2 x 32-lane subgroups per 64-fiber wave).
    if (sh.uses_simd_ops) {
        return false;
    }
    // On Adreno 750 (FD750, reg_size_vec4=96, wave_granularity=2), THREAD128 doubles
    // register consumption per wave-pair so each fiber is capped at 96 / (2 * 2) = 24 vec4
    // full registers (r0..r23). Any shader with > 24 vec4 footprint MUST use THREAD64 (0)
    // to access the full 48-register file (r0..r47); otherwise r24+ reads/writes corrupt or zero.
    const uint32_t half_fp = std::min<uint32_t>(63u, sh.half_reg_footprint);
    const uint32_t full_fp = std::max<uint32_t>(
        1u, std::min<uint32_t>(63u, std::max(sh.full_reg_footprint, (half_fp + 1u) / 2u)));
    return (full_fp <= 24u) && (half_fp <= 48u);
}

uint32_t encode_sp_xs_cntl0(const compiler::CompiledShader& sh, bool is_vs) noexcept {
    // SnapMetal IR3 codegen allocates in merged register space (rN aliases hr(2N)..hr(2N+1)).
    // Per A6XX/A7XX hardware spec (SP_VS_CNTL_0.MERGEDREGS=bit20, SP_PS_CNTL_0.MERGEDREGS=bit31),
    // HALFREGFOOTPRINT must be 0 when MERGEDREGS is set so the SP allocates a single unified pool
    // of size max(full_fp, ceil(half_fp/2)) instead of summing separate full+half footprints.
    const uint32_t half_fp = std::min<uint32_t>(63u, sh.half_reg_footprint);
    const uint32_t full_fp = std::max<uint32_t>(
        1u, std::min<uint32_t>(63u, std::max(sh.full_reg_footprint, (half_fp + 1u) / 2u)));
    const uint32_t branchstack = std::min<uint32_t>((sh.branchstack + 1u) & ~1u, 62u);
    // `a3xx_threadmode`: MULTI=0 (concurrent multi-wave), SINGLE=1 (1 wave/SP debug mode).
    uint32_t v = 0u /* THREADMODE=MULTI(0) */ | (0u /* HALFREGFOOTPRINT=0 for MERGEDREGS */ << 1u) |
                 (full_fp << 7u) | (branchstack << 13u);
    if (is_vs) {
        v |= (1u << 20u); // SP_VS_CNTL_0.MERGEDREGS
        if (sh.has_early_preamble) {
            v |= (1u << 21u); // SP_VS_CNTL_0.EARLYPREAMBLE
        }
    } else {
        if (fs_supports_thread128(sh)) {
            v |= (1u << 20u); // SP_PS_CNTL_0.THREADSIZE = THREAD128 (<= 24 vec4 regs & !uses_simd_ops)
        }
        if (!sh.vpc_inputs.empty() || fs_uses_any_bary(sh) || sh.uses_point_coord) {
            v |= (1u << 22u); // SP_PS_CNTL_0.VARYING
        }
        v |= (1u << 24u); // INOUTREGOVERLAP
        if (sh.uses_implicit_lod || sh.uses_derivs || sh.uses_quad_ops) {
            v |= (1u << 23u); // SP_PS_CNTL_0.LODPIXMASK (full quad helpers for derivs, quad_ops & implicit-LOD sam)
            v |= (1u << 26u); // SP_PS_CNTL_0.PIXLODENABLE (quad helper lanes)
        }
        if (sh.has_early_preamble) {
            v |= (1u << 28u); // SP_PS_CNTL_0.EARLYPREAMBLE
        }
        v |= (1u << 31u); // SP_PS_CNTL_0.MERGEDREGS
    }
    return v;
}

uint32_t encode_sp_xs_config(const compiler::CompiledShader& sh) noexcept {
    // Program NTEX [16:9] (0..128) and NSAMP [21:17] (0..16, A750 bindful HW limit)
    // independently so shaders with >16 textures and <=16 samplers never overflow sampler RAM.
    const bool any_ts = (sh.tex_count > 0u || sh.sampler_count > 0u);
    const uint32_t ntex = any_ts ? std::min<uint32_t>(std::max<uint32_t>(1u, sh.tex_count), 128u) : 0u;
    const uint32_t nsamp = any_ts ? std::min<uint32_t>(std::max<uint32_t>(1u, sh.sampler_count), 16u) : 0u;
    const uint32_t nuav = std::min(sh.uav_count, 64u);
    uint32_t cfg = (1u << 8u) /* ENABLED */ | ((ntex & 0xffu) << 9u) | ((nsamp & 0x1fu) << 17u) |
                   ((nuav & 0x7fu) << 22u);
    if (sh.uses_bindless_tex)  cfg |= (1u << 0u); // BINDLESS_TEX
    if (sh.uses_bindless_samp) cfg |= (1u << 1u); // BINDLESS_SAMP
    if (sh.uses_bindless_uav || sh.uses_dynamic_uav_mip) cfg |= (1u << 2u); // BINDLESS_UAV
    if (sh.uses_bindless_ubo)  cfg |= (1u << 3u); // BINDLESS_UBO
    return cfg;
}

uint32_t encode_xs_const_config(const compiler::CompiledShader& sh, bool is_fs) noexcept {
    uint32_t needed_dwords = sh.const_dwords_needed;
    for (const auto& b : sh.buffer_bindings) {
        needed_dwords = std::max<uint32_t>(needed_dwords, (b.const_slot + 1u) * 2u);
    }
    const uint32_t vec4s = (needed_dwords + 3u) / 4u;
    // Always keep at least 1 unit (4 vec4s) for FS to avoid A7XX zero-constlen corruption.
    const uint32_t units_of_4vec4 =
        (vec4s > 0u || is_fs)
            ? std::max<uint32_t>(1u, std::min<uint32_t>(255u, (vec4s + 3u) / 4u))
            : 0u;
    return (units_of_4vec4 & 0xffu) | (1u << 8u); // ENABLED
}

bool emit_a2d_clear_color(Pm4Stream& s,
                          uint32_t width,
                          uint32_t height,
                          const ColorAttachmentTarget& rt,
                          bool ccu_is_dirty = true) noexcept {
    if (width == 0u || height == 0u) return true;
    if (rt.ubwc) return false; // A2D solid fill UBWC flag clear needs HW validation; use proven 3D clear.
    const uint32_t cpp = std::max(1u, gmem::pixel_format_cpp(rt.format));
    if (rt.gpu_va == 0u || (rt.gpu_va & 63u) != 0u ||
        rt.pitch_bytes < width * cpp || (rt.pitch_bytes & 63u) != 0u) {
        return false;
    }
    A7xxFormat hw_fmt = A7xxFormat::Fmt8888Unorm;
    ColorSwap swap = ColorSwap::Wzyx;
    if (!map_render_target_format(rt.format, &hw_fmt, &swap)) return false;

    A2dSolidFillDesc fill{};
    fill.dst_iova = rt.gpu_va;
    fill.pitch_bytes = rt.pitch_bytes;
    fill.width = width;
    fill.height = height;
    fill.format = hw_fmt;
    fill.ifmt = a2d_ifmt_for_pixel_format(rt.format, rt.srgb);
    fill.ifmt_type = a2d_output_ifmt_type_for_pixel_format(rt.format);
    fill.tile_mode = rt.tile_mode;
    fill.swap = (rt.tile_mode == TileMode::Linear) ? swap : ColorSwap::Wzyx;
    fill.ccu_is_dirty = ccu_is_dirty;

    float clear_rgba[4] = {rt.clear_rgba[0], rt.clear_rgba[1], rt.clear_rgba[2], rt.clear_rgba[3]};
    if (rt.format == gmem::PixelFormat::BGR10XR) {
        clear_rgba[3] = 1.0f;
    }
    auto clamp01 = [](float x) noexcept -> float {
        return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
    };
    auto lin_to_srgb = [&](float x) noexcept -> float {
        const float c = clamp01(x);
        return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    };
    if (fill.ifmt == A2dIfmt::Float16) {
        for (int i = 0; i < 4; ++i) fill.clear_rgba[i] = f32_to_f16(clear_rgba[i]);
    } else if (fill.ifmt == A2dIfmt::Float32) {
        for (int i = 0; i < 4; ++i) fill.clear_rgba[i] = float_bits(clear_rgba[i]);
    } else if (fill.ifmt == A2dIfmt::Snorm8) {
        for (int i = 0; i < 4; ++i) {
            const float c = clear_rgba[i] < -1.0f ? -1.0f : (clear_rgba[i] > 1.0f ? 1.0f : clear_rgba[i]);
            fill.clear_rgba[i] = static_cast<uint32_t>(static_cast<int8_t>(std::lround(c * 127.0f))) & 0xffu;
        }
    } else if (fill.ifmt == A2dIfmt::Int8 || fill.ifmt == A2dIfmt::Int16 ||
               fill.ifmt == A2dIfmt::Int32) {
        for (int i = 0; i < 4; ++i) {
            fill.clear_rgba[i] = (fill.ifmt_type == A2dOutputIfmtType::Sint)
                                     ? static_cast<uint32_t>(static_cast<int32_t>(clear_rgba[i]))
                                     : static_cast<uint32_t>(clear_rgba[i] < 0.0f ? 0.0f : clear_rgba[i]);
        }
    } else {
        for (int i = 0; i < 4; ++i) {
            const float v = (rt.srgb && i < 3) ? lin_to_srgb(clear_rgba[i]) : clamp01(clear_rgba[i]);
            fill.clear_rgba[i] = static_cast<uint32_t>(v * 255.0f + 0.5f) & 0xffu;
        }
    }
    return A750Context::emit_a2d_solid_fill(s, fill);
}

bool emit_a2d_clear_depth(Pm4Stream& s,
                          uint32_t width,
                          uint32_t height,
                          const DepthAttachmentTarget& depth,
                          bool ccu_is_dirty = true) noexcept {
    if (depth.ubwc) return false; // UBWC depth flag clear uses proven 3D clear path.
    const bool is_d16 = (depth.format == gmem::PixelFormat::Depth16Unorm);
    const uint32_t cpp = is_d16 ? 2u : 4u;
    if (depth.gpu_va == 0u || (depth.gpu_va & 63u) != 0u ||
        depth.pitch_bytes < width * cpp || (depth.pitch_bytes & 63u) != 0u ||
        width == 0u || height == 0u) {
        return true;
    }
    A2dSolidFillDesc fill{};
    fill.dst_iova = depth.gpu_va;
    fill.pitch_bytes = depth.pitch_bytes;
    fill.width = width;
    fill.height = height;
    fill.format = is_d16 ? A7xxFormat::Fmt16Unorm : A7xxFormat::Fmt32Float;
    fill.ifmt = A2dIfmt::Float32;
    fill.ifmt_type = A2dOutputIfmtType::Float;
    fill.swap = ColorSwap::Wzyx;
    fill.tile_mode = TileMode::Tile3;
    fill.ccu_is_dirty = ccu_is_dirty;
    fill.clear_rgba[0] =
        float_bits(is_d16 ? std::clamp(depth.clear_depth, 0.0f, 1.0f) : depth.clear_depth);
    return A750Context::emit_a2d_solid_fill(s, fill);
}

bool emit_a2d_clear_stencil(Pm4Stream& s,
                            uint32_t width,
                            uint32_t height,
                            const StencilAttachmentTarget& stencil,
                            bool ccu_is_dirty = true) noexcept {
    if (stencil.gpu_va == 0u || (stencil.gpu_va & 63u) != 0u ||
        stencil.pitch_bytes < width || (stencil.pitch_bytes & 63u) != 0u ||
        width == 0u || height == 0u) {
        return true;
    }
    A2dSolidFillDesc fill{};
    fill.dst_iova = stencil.gpu_va;
    fill.pitch_bytes = stencil.pitch_bytes;
    fill.width = width;
    fill.height = height;
    fill.format = A7xxFormat::Fmt8Unorm;
    fill.ifmt = A2dIfmt::Unorm8;
    fill.ifmt_type = A2dOutputIfmtType::Float;
    fill.swap = ColorSwap::Wzyx;
    fill.tile_mode = TileMode::Tile3;
    fill.ccu_is_dirty = ccu_is_dirty;
    fill.clear_rgba[0] = static_cast<uint32_t>(stencil.clear_stencil) & 0xffu;
    return A750Context::emit_a2d_solid_fill(s, fill);
}

} // namespace

bool map_pixel_format(gmem::PixelFormat fmt, A7xxFormat* out_fmt, ColorSwap* out_swap) noexcept {
    if (!out_fmt || !out_swap) return false;
    *out_swap = ColorSwap::Wzyx;
    switch (fmt) {
    case gmem::PixelFormat::BGRA8Unorm:
        *out_fmt = A7xxFormat::Fmt8888Unorm;
        *out_swap = ColorSwap::Wxyz;
        return true;
    case gmem::PixelFormat::RGBA8Unorm:
        *out_fmt = A7xxFormat::Fmt8888Unorm;
        return true;
    case gmem::PixelFormat::RGBA8Snorm:
        *out_fmt = A7xxFormat::Fmt8888Snorm;
        return true;
    case gmem::PixelFormat::RGBA8Uint:
        *out_fmt = A7xxFormat::Fmt8888Uint;
        return true;
    case gmem::PixelFormat::RGBA8Sint:
        *out_fmt = A7xxFormat::Fmt8888Sint;
        return true;
    case gmem::PixelFormat::A8Unorm:
        *out_fmt = A7xxFormat::FmtA8Unorm;
        return true;
    case gmem::PixelFormat::R8Unorm:
    case gmem::PixelFormat::Stencil8:
        *out_fmt = A7xxFormat::Fmt8Unorm;
        return true;
    case gmem::PixelFormat::R8Snorm:
        *out_fmt = A7xxFormat::Fmt8Snorm;
        return true;
    case gmem::PixelFormat::R8Uint:
        *out_fmt = A7xxFormat::Fmt8Uint;
        return true;
    case gmem::PixelFormat::R8Sint:
        *out_fmt = A7xxFormat::Fmt8Sint;
        return true;
    case gmem::PixelFormat::RG8Unorm:
        *out_fmt = A7xxFormat::Fmt88Unorm;
        return true;
    case gmem::PixelFormat::RG8Snorm:
        *out_fmt = A7xxFormat::Fmt88Snorm;
        return true;
    case gmem::PixelFormat::RG8Uint:
        *out_fmt = A7xxFormat::Fmt88Uint;
        return true;
    case gmem::PixelFormat::RG8Sint:
        *out_fmt = A7xxFormat::Fmt88Sint;
        return true;
    case gmem::PixelFormat::R16Unorm:
        *out_fmt = A7xxFormat::Fmt16Unorm;
        return true;
    case gmem::PixelFormat::R16Snorm:
        *out_fmt = A7xxFormat::Fmt16Snorm;
        return true;
    case gmem::PixelFormat::R16Float:
        *out_fmt = A7xxFormat::Fmt16Float;
        return true;
    case gmem::PixelFormat::R16Uint:
        *out_fmt = A7xxFormat::Fmt16Uint;
        return true;
    case gmem::PixelFormat::R16Sint:
        *out_fmt = A7xxFormat::Fmt16Sint;
        return true;
    case gmem::PixelFormat::B5G6R5Unorm:
        *out_fmt = A7xxFormat::Fmt565Unorm;
        *out_swap = ColorSwap::Wxyz;
        return true;
    case gmem::PixelFormat::A1BGR5Unorm:
        *out_fmt = A7xxFormat::Fmt5551Unorm;
        *out_swap = ColorSwap::Xyzw;
        return true;
    case gmem::PixelFormat::ABGR4Unorm:
        *out_fmt = A7xxFormat::Fmt4444Unorm;
        *out_swap = ColorSwap::Xyzw;
        return true;
    case gmem::PixelFormat::BGR5A1Unorm:
        *out_fmt = A7xxFormat::Fmt5551Unorm;
        *out_swap = ColorSwap::Wxyz;
        return true;
    case gmem::PixelFormat::R32Uint:
        *out_fmt = A7xxFormat::Fmt32Uint;
        return true;
    case gmem::PixelFormat::R32Sint:
        *out_fmt = A7xxFormat::Fmt32Sint;
        return true;
    case gmem::PixelFormat::R32Float:
    case gmem::PixelFormat::Depth32Float:
    case gmem::PixelFormat::Depth32Float_Stencil8:
        *out_fmt = A7xxFormat::Fmt32Float;
        return true;
    case gmem::PixelFormat::RG16Unorm:
        *out_fmt = A7xxFormat::Fmt1616Unorm;
        return true;
    case gmem::PixelFormat::RG16Snorm:
        *out_fmt = A7xxFormat::Fmt1616Snorm;
        return true;
    case gmem::PixelFormat::RG16Float:
        *out_fmt = A7xxFormat::Fmt1616Float;
        return true;
    case gmem::PixelFormat::RG16Uint:
        *out_fmt = A7xxFormat::Fmt1616Uint;
        return true;
    case gmem::PixelFormat::RG16Sint:
        *out_fmt = A7xxFormat::Fmt1616Sint;
        return true;
    case gmem::PixelFormat::RGB10A2Unorm:
        *out_fmt = A7xxFormat::Fmt1010102Unorm;
        return true;
    case gmem::PixelFormat::RGB10A2Uint:
        *out_fmt = A7xxFormat::Fmt1010102Uint;
        return true;
    case gmem::PixelFormat::RG11B10Float:
        *out_fmt = A7xxFormat::Fmt111110Float;
        return true;
    case gmem::PixelFormat::RGB9E5Float:
        *out_fmt = A7xxFormat::Fmt999E5Float;
        return true;
    case gmem::PixelFormat::BGR10A2Unorm:
    case gmem::PixelFormat::BGR10XR:
        *out_fmt = A7xxFormat::Fmt1010102Unorm;
        *out_swap = ColorSwap::Wxyz;
        return true;
    case gmem::PixelFormat::BGRA10XR:
        *out_fmt = A7xxFormat::Fmt16161616Unorm;
        *out_swap = ColorSwap::Wxyz;
        return true;
    case gmem::PixelFormat::RG32Uint:
        *out_fmt = A7xxFormat::Fmt3232Uint;
        return true;
    case gmem::PixelFormat::RG32Sint:
        *out_fmt = A7xxFormat::Fmt3232Sint;
        return true;
    case gmem::PixelFormat::RG32Float:
        *out_fmt = A7xxFormat::Fmt3232Float;
        return true;
    case gmem::PixelFormat::RGBA16Unorm:
        *out_fmt = A7xxFormat::Fmt16161616Unorm;
        return true;
    case gmem::PixelFormat::RGBA16Snorm:
        *out_fmt = A7xxFormat::Fmt16161616Snorm;
        return true;
    case gmem::PixelFormat::RGBA16Uint:
        *out_fmt = A7xxFormat::Fmt16161616Uint;
        return true;
    case gmem::PixelFormat::RGBA16Sint:
        *out_fmt = A7xxFormat::Fmt16161616Sint;
        return true;
    case gmem::PixelFormat::RGBA16Float:
        *out_fmt = A7xxFormat::Fmt16161616Float;
        return true;
    case gmem::PixelFormat::RGBA32Uint:
        *out_fmt = A7xxFormat::Fmt32323232Uint;
        return true;
    case gmem::PixelFormat::RGBA32Sint:
        *out_fmt = A7xxFormat::Fmt32323232Sint;
        return true;
    case gmem::PixelFormat::RGBA32Float:
        *out_fmt = A7xxFormat::Fmt32323232Float;
        return true;
    case gmem::PixelFormat::Depth16Unorm:
        *out_fmt = A7xxFormat::Fmt16Unorm;
        return true;
    case gmem::PixelFormat::X32_Stencil8:
        *out_fmt = A7xxFormat::Fmt8Uint;
        return true;
    case gmem::PixelFormat::BC1_RGBA:
    case gmem::PixelFormat::BC1_RGBA_sRGB:
        *out_fmt = A7xxFormat::FmtDxt1;
        return true;
    case gmem::PixelFormat::BC2_RGBA:
    case gmem::PixelFormat::BC2_RGBA_sRGB:
        *out_fmt = A7xxFormat::FmtDxt3;
        return true;
    case gmem::PixelFormat::BC3_RGBA:
    case gmem::PixelFormat::BC3_RGBA_sRGB:
        *out_fmt = A7xxFormat::FmtDxt5;
        return true;
    case gmem::PixelFormat::BC4_RUnorm:
        *out_fmt = A7xxFormat::FmtRgtc1Unorm;
        return true;
    case gmem::PixelFormat::BC4_RSnorm:
        *out_fmt = A7xxFormat::FmtRgtc1Snorm;
        return true;
    case gmem::PixelFormat::BC5_RGUnorm:
        *out_fmt = A7xxFormat::FmtRgtc2Unorm;
        return true;
    case gmem::PixelFormat::BC5_RGSnorm:
        *out_fmt = A7xxFormat::FmtRgtc2Snorm;
        return true;
    case gmem::PixelFormat::BC6H_RGBFloat:
        *out_fmt = A7xxFormat::FmtBptcFloat;
        return true;
    case gmem::PixelFormat::BC6H_RGBUfloat:
        *out_fmt = A7xxFormat::FmtBptcUfloat;
        return true;
    case gmem::PixelFormat::BC7_RGBAUnorm:
    case gmem::PixelFormat::BC7_RGBAUnorm_sRGB:
        *out_fmt = A7xxFormat::FmtBptc;
        return true;
    case gmem::PixelFormat::EAC_R11Unorm:
        *out_fmt = A7xxFormat::FmtEtc2R11Unorm;
        return true;
    case gmem::PixelFormat::EAC_R11Snorm:
        *out_fmt = A7xxFormat::FmtEtc2R11Snorm;
        return true;
    case gmem::PixelFormat::EAC_RG11Unorm:
        *out_fmt = A7xxFormat::FmtEtc2Rg11Unorm;
        return true;
    case gmem::PixelFormat::EAC_RG11Snorm:
        *out_fmt = A7xxFormat::FmtEtc2Rg11Snorm;
        return true;
    case gmem::PixelFormat::ETC2_RGB8:
    case gmem::PixelFormat::ETC2_RGB8_sRGB:
        *out_fmt = A7xxFormat::FmtEtc2Rgb8;
        return true;
    case gmem::PixelFormat::ETC2_RGB8A1:
    case gmem::PixelFormat::ETC2_RGB8A1_sRGB:
        *out_fmt = A7xxFormat::FmtEtc2Rgb8A1;
        return true;
    case gmem::PixelFormat::EAC_RGBA8:
    case gmem::PixelFormat::EAC_RGBA8_sRGB:
        *out_fmt = A7xxFormat::FmtEtc2Rgba8;
        return true;
    case gmem::PixelFormat::ASTC_4x4_LDR:
    case gmem::PixelFormat::ASTC_4x4_sRGB:
    case gmem::PixelFormat::ASTC_4x4_HDR:
        *out_fmt = A7xxFormat::FmtAstc4x4;
        return true;
    case gmem::PixelFormat::ASTC_5x4_LDR:
    case gmem::PixelFormat::ASTC_5x4_sRGB:
    case gmem::PixelFormat::ASTC_5x4_HDR:
        *out_fmt = A7xxFormat::FmtAstc5x4;
        return true;
    case gmem::PixelFormat::ASTC_5x5_LDR:
    case gmem::PixelFormat::ASTC_5x5_sRGB:
    case gmem::PixelFormat::ASTC_5x5_HDR:
        *out_fmt = A7xxFormat::FmtAstc5x5;
        return true;
    case gmem::PixelFormat::ASTC_6x5_LDR:
    case gmem::PixelFormat::ASTC_6x5_sRGB:
    case gmem::PixelFormat::ASTC_6x5_HDR:
        *out_fmt = A7xxFormat::FmtAstc6x5;
        return true;
    case gmem::PixelFormat::ASTC_6x6_LDR:
    case gmem::PixelFormat::ASTC_6x6_sRGB:
    case gmem::PixelFormat::ASTC_6x6_HDR:
        *out_fmt = A7xxFormat::FmtAstc6x6;
        return true;
    case gmem::PixelFormat::ASTC_8x5_LDR:
    case gmem::PixelFormat::ASTC_8x5_sRGB:
    case gmem::PixelFormat::ASTC_8x5_HDR:
        *out_fmt = A7xxFormat::FmtAstc8x5;
        return true;
    case gmem::PixelFormat::ASTC_8x6_LDR:
    case gmem::PixelFormat::ASTC_8x6_sRGB:
    case gmem::PixelFormat::ASTC_8x6_HDR:
        *out_fmt = A7xxFormat::FmtAstc8x6;
        return true;
    case gmem::PixelFormat::ASTC_8x8_LDR:
    case gmem::PixelFormat::ASTC_8x8_sRGB:
    case gmem::PixelFormat::ASTC_8x8_HDR:
        *out_fmt = A7xxFormat::FmtAstc8x8;
        return true;
    case gmem::PixelFormat::ASTC_10x5_LDR:
    case gmem::PixelFormat::ASTC_10x5_sRGB:
    case gmem::PixelFormat::ASTC_10x5_HDR:
        *out_fmt = A7xxFormat::FmtAstc10x5;
        return true;
    case gmem::PixelFormat::ASTC_10x6_LDR:
    case gmem::PixelFormat::ASTC_10x6_sRGB:
    case gmem::PixelFormat::ASTC_10x6_HDR:
        *out_fmt = A7xxFormat::FmtAstc10x6;
        return true;
    case gmem::PixelFormat::ASTC_10x8_LDR:
    case gmem::PixelFormat::ASTC_10x8_sRGB:
    case gmem::PixelFormat::ASTC_10x8_HDR:
        *out_fmt = A7xxFormat::FmtAstc10x8;
        return true;
    case gmem::PixelFormat::ASTC_10x10_LDR:
    case gmem::PixelFormat::ASTC_10x10_sRGB:
    case gmem::PixelFormat::ASTC_10x10_HDR:
        *out_fmt = A7xxFormat::FmtAstc10x10;
        return true;
    case gmem::PixelFormat::ASTC_12x10_LDR:
    case gmem::PixelFormat::ASTC_12x10_sRGB:
    case gmem::PixelFormat::ASTC_12x10_HDR:
        *out_fmt = A7xxFormat::FmtAstc12x10;
        return true;
    case gmem::PixelFormat::ASTC_12x12_LDR:
    case gmem::PixelFormat::ASTC_12x12_sRGB:
    case gmem::PixelFormat::ASTC_12x12_HDR:
        *out_fmt = A7xxFormat::FmtAstc12x12;
        return true;
    case gmem::PixelFormat::GBGR422:
        *out_fmt = A7xxFormat::FmtR8G8R8B8_422Unorm; // YUYV (Mesa fd6_format_table: WZYX)
        *out_swap = ColorSwap::Wzyx;
        return true;
    case gmem::PixelFormat::BGRG422:
        *out_fmt = A7xxFormat::FmtG8R8B8R8_422Unorm; // UYVY (Mesa fd6_format_table: WZYX)
        *out_swap = ColorSwap::Wzyx;
        return true;
    default:
        return false;
    }
}

bool map_render_target_format(gmem::PixelFormat fmt,
                              A7xxFormat* out_fmt,
                              ColorSwap* out_swap) noexcept {
    if (fmt == gmem::PixelFormat::GBGR422 || fmt == gmem::PixelFormat::BGRG422) return false;
    if (!map_pixel_format(fmt, out_fmt, out_swap)) return false;
    // Adreno A6xx/A7xx requires FMT6_10_10_10_2_UNORM_DEST (0x37) for RB/SP/A2D outputs.
    if (*out_fmt == A7xxFormat::Fmt1010102Unorm) {
        *out_fmt = A7xxFormat::Fmt1010102UnormDest;
    }
    return true;
}

void encode_tex_descriptor_2d(const Texture2DDesc& desc, uint32_t out_dwords[16]) noexcept {
    std::memset(out_dwords, 0, sizeof(uint32_t) * 16u);
    A7xxFormat hw_fmt = A7xxFormat::Fmt8888Unorm;
    ColorSwap swap = ColorSwap::Wzyx;
    const bool mapped = desc.is_storage_uav
                            ? map_render_target_format(desc.format, &hw_fmt, &swap)
                            : map_pixel_format(desc.format, &hw_fmt, &swap);
    if (!mapped) {
        hw_fmt = A7xxFormat::Fmt8888Unorm;
        swap = ColorSwap::Wzyx;
    }

    auto is_srgb_compressed_fmt = [](gmem::PixelFormat fmt) noexcept -> bool {
        switch (fmt) {
        case gmem::PixelFormat::BC1_RGBA_sRGB:
        case gmem::PixelFormat::BC2_RGBA_sRGB:
        case gmem::PixelFormat::BC3_RGBA_sRGB:
        case gmem::PixelFormat::BC7_RGBAUnorm_sRGB:
        case gmem::PixelFormat::EAC_RGBA8_sRGB:
        case gmem::PixelFormat::ETC2_RGB8_sRGB:
        case gmem::PixelFormat::ETC2_RGB8A1_sRGB:
        case gmem::PixelFormat::ASTC_4x4_sRGB:
        case gmem::PixelFormat::ASTC_5x4_sRGB:
        case gmem::PixelFormat::ASTC_5x5_sRGB:
        case gmem::PixelFormat::ASTC_6x5_sRGB:
        case gmem::PixelFormat::ASTC_6x6_sRGB:
        case gmem::PixelFormat::ASTC_8x5_sRGB:
        case gmem::PixelFormat::ASTC_8x6_sRGB:
        case gmem::PixelFormat::ASTC_8x8_sRGB:
        case gmem::PixelFormat::ASTC_10x5_sRGB:
        case gmem::PixelFormat::ASTC_10x6_sRGB:
        case gmem::PixelFormat::ASTC_10x8_sRGB:
        case gmem::PixelFormat::ASTC_10x10_sRGB:
        case gmem::PixelFormat::ASTC_12x10_sRGB:
        case gmem::PixelFormat::ASTC_12x12_sRGB:
            return true;
        default:
            return false;
        }
    };

    // Format base swizzle (A6XX_TEX_X=0, Y=1, Z=2, W=3, ZERO=4, ONE=5):
    // - A8Unorm uses Fmt8Unorm + (ZERO, ZERO, ZERO, X) for sampling (stib.b UAV keeps FmtA8Unorm!).
    // - R8/R16/R32/BC4/EAC_R11/X32_Stencil8 single-channel formats return (R, 0, 0, 1).
    // - RG8/RG16/RG32/BC5/EAC_RG11 two-channel formats return (R, G, 0, 1).
    uint32_t base_swiz[4] = {0u, 1u, 2u, 3u};
    if (desc.format == gmem::PixelFormat::A8Unorm) {
        if (!desc.is_storage_uav) {
            hw_fmt = A7xxFormat::Fmt8Unorm;
            swap = ColorSwap::Wzyx;
            base_swiz[0] = 4u;
            base_swiz[1] = 4u;
            base_swiz[2] = 4u;
            base_swiz[3] = 0u;
        }
    } else if (desc.format == gmem::PixelFormat::A1BGR5Unorm && !desc.is_storage_uav &&
               desc.tile_mode == TileMode::Linear) {
        // Linear TPL1 sampling of A1BGR5Unorm uses FMT6_1_5_5_5_UNORM + Xyzw (matching Mesa
        // fd6_format_table.c: _TC(A1B5G5R5_UNORM, 5_5_5_1_UNORM, XYZW) / Apple M1 HW A=bit0).
        hw_fmt = A7xxFormat::Fmt1555Unorm;
        swap = ColorSwap::Xyzw;
    } else if (desc.format == gmem::PixelFormat::R8Unorm ||
               desc.format == gmem::PixelFormat::R8Snorm ||
               desc.format == gmem::PixelFormat::R8Uint ||
               desc.format == gmem::PixelFormat::R8Sint ||
               desc.format == gmem::PixelFormat::Stencil8 ||
               desc.format == gmem::PixelFormat::X32_Stencil8 ||
               desc.format == gmem::PixelFormat::Depth16Unorm ||
               desc.format == gmem::PixelFormat::Depth32Float ||
               desc.format == gmem::PixelFormat::Depth32Float_Stencil8 ||
               desc.format == gmem::PixelFormat::R16Unorm ||
               desc.format == gmem::PixelFormat::R16Snorm ||
               desc.format == gmem::PixelFormat::R16Float ||
               desc.format == gmem::PixelFormat::R16Uint ||
               desc.format == gmem::PixelFormat::R16Sint ||
               desc.format == gmem::PixelFormat::R32Float ||
               desc.format == gmem::PixelFormat::R32Uint ||
               desc.format == gmem::PixelFormat::R32Sint ||
               desc.format == gmem::PixelFormat::BC4_RUnorm ||
               desc.format == gmem::PixelFormat::BC4_RSnorm ||
               desc.format == gmem::PixelFormat::EAC_R11Unorm ||
               desc.format == gmem::PixelFormat::EAC_R11Snorm) {
        base_swiz[1] = 4u;
        base_swiz[2] = 4u;
        base_swiz[3] = 5u;
    } else if (desc.format == gmem::PixelFormat::RG8Unorm ||
               desc.format == gmem::PixelFormat::RG8Snorm ||
               desc.format == gmem::PixelFormat::RG8Uint ||
               desc.format == gmem::PixelFormat::RG8Sint ||
               desc.format == gmem::PixelFormat::RG16Unorm ||
               desc.format == gmem::PixelFormat::RG16Snorm ||
               desc.format == gmem::PixelFormat::RG16Float ||
               desc.format == gmem::PixelFormat::RG16Uint ||
               desc.format == gmem::PixelFormat::RG16Sint ||
               desc.format == gmem::PixelFormat::RG32Float ||
               desc.format == gmem::PixelFormat::RG32Uint ||
               desc.format == gmem::PixelFormat::RG32Sint ||
               desc.format == gmem::PixelFormat::BC5_RGUnorm ||
               desc.format == gmem::PixelFormat::BC5_RGSnorm ||
               desc.format == gmem::PixelFormat::EAC_RG11Unorm ||
               desc.format == gmem::PixelFormat::EAC_RG11Snorm) {
        base_swiz[2] = 4u;
        base_swiz[3] = 5u;
    } else if (desc.format == gmem::PixelFormat::BGR10XR ||
               desc.format == gmem::PixelFormat::RG11B10Float ||
               desc.format == gmem::PixelFormat::RGB9E5Float ||
               desc.format == gmem::PixelFormat::BC6H_RGBFloat ||
               desc.format == gmem::PixelFormat::BC6H_RGBUfloat ||
               desc.format == gmem::PixelFormat::ETC2_RGB8 ||
               desc.format == gmem::PixelFormat::ETC2_RGB8_sRGB ||
               desc.format == gmem::PixelFormat::GBGR422 ||
               desc.format == gmem::PixelFormat::BGRG422 ||
               desc.force_opaque_alpha) {
        // Formats without an alpha channel always sample alpha as 1.0 (ONE=5).
        base_swiz[3] = 5u;
    }

    // Adreno A6XX/A7XX hardware rule: CCU/RB ignores COLOR_SWAP on TILE6_2 (on-chip GMEM) and
    // TILE6_3 (macro-tiled/UBWC), always storing canonical WZYX (RGBA) channel order. TPL1 still
    // honors TEX_MEMOBJ_0.SWAP even on tiled layouts, so tiled descriptors MUST force SWAP=WZYX (0)!
    if (desc.tile_mode != TileMode::Linear) {
        swap = ColorSwap::Wzyx;
    }

    // Mesa fdl6_view.c rule (v81): storage UAV descriptors (`stib`/`ldib`) use identity swizzle
    // {0, 1, 2, 3} unless an explicit MTLTextureSwizzle was set, avoiding ZERO/ONE constants on
    // 1/2-channel UAVs such as NV12 CbCr (Fmt88Unorm) and Y (Fmt8Unorm).
    uint32_t swiz[4] = {
        desc.is_storage_uav ? 0u : base_swiz[0],
        desc.is_storage_uav ? 1u : base_swiz[1],
        desc.is_storage_uav ? 2u : base_swiz[2],
        desc.is_storage_uav ? 3u : base_swiz[3],
    };
    if ((desc.swizzle_packed & 0x80000000u) != 0u) {
        // MTLTextureSwizzle: 0=Zero, 1=One, 2=Red, 3=Green, 4=Blue, 5=Alpha.
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t ms = (desc.swizzle_packed >> (c * 4u)) & 0xfu;
            switch (ms) {
            case 0u: swiz[c] = 4u; break;            // ZERO
            case 1u: swiz[c] = 5u; break;            // ONE
            case 2u: swiz[c] = base_swiz[0]; break;  // RED
            case 3u: swiz[c] = base_swiz[1]; break;  // GREEN
            case 4u: swiz[c] = base_swiz[2]; break;  // BLUE
            case 5u: swiz[c] = base_swiz[3]; break;  // ALPHA
            default: swiz[c] = base_swiz[c]; break;
            }
        }
    }
    const uint32_t swiz_x = swiz[0];
    const uint32_t swiz_y = swiz[1];
    const uint32_t swiz_z = swiz[2];
    const uint32_t swiz_w = swiz[3];
    // Storage UAV descriptors (`stib`/`ldib`) require MIPLVLS=0, SAMPLES=0, SRGB=0, and PITCHALIGN=0
    // for Linear (while TILE6_3 macro-tiled UAVs still require hardware TILE6_3 PITCHALIGN=1..4).
    const uint32_t mips = desc.is_storage_uav ? 1u : std::max(1u, std::min(15u, desc.mip_levels));
    const uint32_t msaa_enc = desc.is_storage_uav ? 0u : encode_msaa_samples(desc.samples);
    const bool eff_srgb = !desc.is_storage_uav && (desc.srgb || is_srgb_compressed_fmt(desc.format));

    // Resolve effective texture dimension (preserving backward-compatible `is_3d` flag).
    const TextureDim eff_dim =
        (desc.is_3d && desc.dim == TextureDim::Tex2D) ? TextureDim::Tex3D : desc.dim;

    out_dwords[0] = (static_cast<uint32_t>(desc.tile_mode) & 0x3u) | (eff_srgb ? (1u << 2u) : 0u) |
                    (swiz_x << 4u) | (swiz_y << 7u) | (swiz_z << 10u) | (swiz_w << 13u) |
                    ((mips - 1u) << 16u) | ((msaa_enc & 0x3u) << 20u) |
                    (static_cast<uint32_t>(hw_fmt) << 22u) |
                    (static_cast<uint32_t>(swap) << 30u);

    if (eff_dim == TextureDim::TexBuffer) {
        // A6XX_TEX_MEMOBJ DESC_BUFFER layout (`a6xx_descriptors.xml`).
        out_dwords[1] = desc.width & 0x3fffffffu;
        out_dwords[2] = (1u << 4u) /* STRUCTSIZETEXELS=1 */ |
                        (4u << 29u) /* A6XX_TEX_BUFFER */;
        out_dwords[3] = 0u;
        out_dwords[4] = static_cast<uint32_t>(desc.gpu_va & 0xffffffe0ull);
        out_dwords[5] = static_cast<uint32_t>((desc.gpu_va >> 32u) & 0x1ffffull);
        return;
    }

    const uint32_t eff_height = (eff_dim == TextureDim::Tex1D) ? 1u : std::max(1u, desc.height);
    out_dwords[1] = (desc.width & 0x7fffu) | ((eff_height & 0x7fffu) << 15u);

    // PITCHALIGN [3:0] (log2(pitchalign/64): 0 for Linear/Tile2 64B, 1..4 for Tile3),
    // PITCH at bits [7:28], TYPE at bits [29:31]:
    //   0=A6XX_TEX_1D, 1=A6XX_TEX_2D, 2=A6XX_TEX_CUBE, 3=A6XX_TEX_3D.
    // Cube / CubeArray for storage UAVs (`is_storage_uav`) MUST use TYPE=1 (2D array) with DEPTH=array_layers,
    // while sampled Cube / CubeArray uses TYPE=2 (CUBE) with DEPTH=max(1, array_layers/6).
    const uint32_t tex_cpp = std::max(1u, gmem::pixel_format_cpp(desc.format));
    uint32_t pitchalign = 0u;
    if (desc.tile_mode == TileMode::Tile3) {
        // TILE6_3 macro-tile pitch alignment (128B..1024B) is mandatory for both sampled
        // textures and storage UAVs (`stib.b`/`ldib.b`) on Adreno A6xx/A7xx.
        const bool is_r8g8 = is_r8g8_ubwc_format(desc.format);
        pitchalign = (tex_cpp == 1u || is_r8g8) ? 1u
                   : (tex_cpp <= 4u ? 2u : (tex_cpp == 8u ? 3u : 4u));
    } else if (!desc.is_storage_uav && desc.tile_mode == TileMode::Linear && tex_cpp > 4u) {
        // Adreno A6XX/A7XX hardware formula: `pitch(level) = align(u_minify(pitch0, level), 64 << PITCHALIGN)`.
        // Match `compute_linear_mip_layout`'s `max(64, 16 * cpp)` alignment (128B for RGBA16F -> PITCHALIGN=1,
        // 256B for RGBA32F -> PITCHALIGN=2) unless an imported surface has a non-16*cpp-aligned pitch0.
        const uint32_t want_align = std::max<uint32_t>(64u, 16u * tex_cpp);
        if ((desc.pitch_bytes & (want_align - 1u)) == 0u) {
            pitchalign = (tex_cpp == 8u) ? 1u : 2u;
        }
    }
    uint32_t tex_type = 1u; // A6XX_TEX_2D
    uint32_t depth_or_layers = std::max(1u, desc.array_layers);
    switch (eff_dim) {
    case TextureDim::Tex1D:
        tex_type = 0u; // A6XX_TEX_1D
        depth_or_layers = std::max(1u, desc.array_layers);
        break;
    case TextureDim::TexCube:
        if (desc.is_storage_uav) {
            tex_type = 1u; // A6XX_TEX_2D (storage view over 6*cubes slices)
            depth_or_layers = std::max(1u, desc.array_layers);
        } else {
            tex_type = 2u; // A6XX_TEX_CUBE
            depth_or_layers = std::max(1u, desc.array_layers / 6u);
        }
        break;
    case TextureDim::Tex3D:
        tex_type = 3u; // A6XX_TEX_3D
        depth_or_layers = std::max(1u, desc.depth);
        break;
    case TextureDim::Tex2D:
    default:
        tex_type = 1u; // A6XX_TEX_2D
        depth_or_layers = std::max(1u, desc.array_layers);
        break;
    }
    out_dwords[2] = (pitchalign & 0xfu) | ((desc.pitch_bytes & 0x3fffffu) << 7u) | (tex_type << 29u);
    uint64_t layer_bytes = desc.array_pitch_bytes;
    uint64_t min_layer_bytes = 0u;
    const bool dim_is_3d = (eff_dim == TextureDim::Tex3D);
    if (layer_bytes == 0u || dim_is_3d) {
        const uint32_t cpp = std::max(1u, gmem::pixel_format_cpp(desc.format));
        LinearMipLayout lay{};
        if (gmem::is_compressed_format(desc.format)) {
            uint32_t bw = 1u, bh = 1u;
            gmem::pixel_format_block_dims(desc.format, &bw, &bh);
            lay = compute_compressed_mip_layout(std::max(1u, desc.width), eff_height,
                                                std::max(1u, desc.depth), cpp, bw, bh, mips,
                                                std::max(1u, desc.array_layers), desc.pitch_bytes,
                                                dim_is_3d);
        } else {
            lay = compute_linear_mip_layout(std::max(1u, desc.width), eff_height,
                                            std::max(1u, desc.depth), cpp, mips,
                                            std::max(1u, desc.array_layers), desc.pitch_bytes,
                                            dim_is_3d);
        }
        if (layer_bytes == 0u) {
            layer_bytes = dim_is_3d ? lay.slice_stride[0] : lay.layer_stride;
        }
        if (dim_is_3d) {
            min_layer_bytes = lay.slice_stride[mips > 0u ? (mips - 1u) : 0u];
        }
    }
    const uint32_t min_layersz_enc =
        (dim_is_3d && min_layer_bytes > 0u)
            ? std::clamp<uint32_t>(static_cast<uint32_t>(min_layer_bytes >> 12u), 1u, 0xfu)
            : 0u;
    const bool use_ubwc = (desc.ubwc && desc.tile_mode == TileMode::Tile3 && desc.flag_gpu_va != 0u);
    out_dwords[3] = (static_cast<uint32_t>(layer_bytes >> 12u) & 0x7fffffu) |
                    (min_layersz_enc << 23u) |
                    (desc.tile_mode != TileMode::Linear ? (1u << 27u) : 0u) |
                    (use_ubwc ? (1u << 28u) : 0u);
    out_dwords[4] = static_cast<uint32_t>(desc.gpu_va & 0xffffffe0ull);
    out_dwords[5] = static_cast<uint32_t>((desc.gpu_va >> 32u) & 0x1ffffull) |
                    ((depth_or_layers & 0x1fffu) << 17u);
    if (use_ubwc) {
        out_dwords[7] = static_cast<uint32_t>(desc.flag_gpu_va & 0xffffffe0ull);
        out_dwords[8] = static_cast<uint32_t>((desc.flag_gpu_va >> 32u) & 0x1ffffull);
        out_dwords[9] = static_cast<uint32_t>((desc.flag_array_pitch_bytes >> 4u) & 0x1ffffu);
        out_dwords[10] = static_cast<uint32_t>((desc.flag_pitch_bytes >> 6u) & 0x7fu) |
                         ((static_cast<uint32_t>(desc.flag_logw) & 0xfu) << 8u) |
                         ((static_cast<uint32_t>(desc.flag_logh) & 0xfu) << 12u);
    }
}

UbwcLayout compute_ubwc_layout(uint32_t width,
                               uint32_t height,
                               uint32_t cpp,
                               uint32_t array_layers,
                               bool is_r8g8) noexcept {
    UbwcLayout out{};
    if (width == 0u || height == 0u || (cpp != 1u && cpp != 2u && cpp != 4u && cpp != 8u && cpp != 16u)) {
        return out;
    }
    auto align_up_u32 = [](uint32_t v, uint32_t a) noexcept -> uint32_t {
        return (v + (a - 1u)) & ~(a - 1u);
    };
    auto ceil_log2 = [](uint32_t v) noexcept -> uint8_t {
        uint8_t lg = 0u;
        uint32_t p = 1u;
        while (p < v && lg < 15u) { p <<= 1u; ++lg; }
        return lg;
    };
    // Adreno A750 UBWC 4.0 block dimensions & tile alignments per format class:
    //   1 Bpp (R8/A8):      16x4  blocks, 128B pitch align (PITCHALIGN=1), 32-row macro-tile
    //   2 Bpp RG8*:         16x8  blocks, 128B pitch align (PITCHALIGN=1), 32-row macro-tile
    //   2 Bpp R16* (non-RG8):16x4 blocks, 256B pitch align (PITCHALIGN=2), 16-row macro-tile
    //   4 Bpp (BGRA8/etc):  16x4  blocks, 256B pitch align (PITCHALIGN=2), 16-row macro-tile
    //   8 Bpp (RGBA16F):     8x4  blocks, 512B pitch align (PITCHALIGN=3), 16-row macro-tile
    //  16 Bpp (RGBA32F):     4x4  blocks,1024B pitch align (PITCHALIGN=4), 16-row macro-tile
    const bool r8g8_2bpp = (cpp == 2u && is_r8g8);
    const uint32_t blk_w = (cpp <= 4u) ? 16u : (cpp == 8u ? 8u : 4u);
    const uint32_t blk_h = r8g8_2bpp ? 8u : 4u;
    const uint32_t pitch_align =
        (cpp == 1u || r8g8_2bpp) ? 128u : (cpp <= 4u ? 256u : (cpp == 8u ? 512u : 1024u));
    const uint32_t height_align = (cpp == 1u || r8g8_2bpp) ? 32u : 16u;

    const uint32_t blocks_x = (width + blk_w - 1u) / blk_w;
    const uint32_t blocks_y = (height + blk_h - 1u) / blk_h;
    const uint32_t flag_pitch = align_up_u32(blocks_x, 64u);
    const uint32_t flag_rows = align_up_u32(blocks_y, 16u);
    const uint32_t flag_layer = align_up_u32(flag_pitch * flag_rows, 4096u);
    const uint32_t layers = std::max(1u, array_layers);

    const uint32_t data_pitch = align_up_u32(width * cpp, pitch_align);
    const uint32_t data_rows = align_up_u32(height, height_align);
    const uint32_t data_layer = align_up_u32(data_pitch * data_rows, 4096u);

    out.valid = true;
    out.flag_pitch_bytes = flag_pitch;
    out.flag_array_pitch_bytes = flag_layer;
    out.flag_total_bytes = static_cast<uint64_t>(flag_layer) * layers;
    out.data_pitch_bytes = data_pitch;
    out.data_array_pitch_bytes = data_layer;
    out.total_bytes = out.flag_total_bytes + static_cast<uint64_t>(data_layer) * layers;
    out.flag_logw = ceil_log2(blocks_x);
    out.flag_logh = ceil_log2(blocks_y);
    return out;
}

LinearMipLayout compute_tile3_mip_layout(uint32_t width0,
                                         uint32_t height0,
                                         uint32_t cpp,
                                         uint32_t mip_levels,
                                         uint32_t array_layers,
                                         bool is_r8g8) noexcept {
    LinearMipLayout out{};
    if (width0 == 0u || height0 == 0u ||
        (cpp != 1u && cpp != 2u && cpp != 4u && cpp != 8u && cpp != 16u)) {
        return out;
    }
    auto align_up_u32 = [](uint32_t v, uint32_t a) noexcept -> uint32_t {
        return (v + (a - 1u)) & ~(a - 1u);
    };
    auto align_up_u64 = [](uint64_t v, uint64_t a) noexcept -> uint64_t {
        return (v + (a - 1u)) & ~(a - 1u);
    };
    const bool r8g8_2bpp = (cpp == 2u && is_r8g8);
    const uint32_t pitch_align =
        (cpp == 1u || r8g8_2bpp) ? 128u : (cpp <= 4u ? 256u : (cpp == 8u ? 512u : 1024u));
    const uint32_t height_align = (cpp == 1u || r8g8_2bpp) ? 32u : 16u;

    uint32_t max_mips = 1u;
    for (uint32_t m = std::max(width0, height0); m > 1u && max_mips < LinearMipLayout::kMaxMips;
         m >>= 1u) {
        ++max_mips;
    }
    const uint32_t mips = std::clamp(mip_levels, 1u, max_mips);
    const uint32_t layers = std::max(1u, array_layers);
    out.mip_levels = mips;

    // Exact Mesa `fd6_layout.c` + `fdl_pitch(l)` under `TILE_ALL = 1`:
    // pitch0 = align_up(w0 * cpp, pitch_align), pitch(l) = align_up(max(1, pitch0 >> l), pitch_align),
    // rows(l) = align_up(max(1, h0 >> l), height_align). Because pitch_align * height_align is
    // 4096 (1/2/4 Bpp), 8192 (8 Bpp), or 16384 (16 Bpp), every level starts on a 4 KiB page!
    const uint32_t pitch0 = align_up_u32(width0 * cpp, pitch_align);
    uint64_t cur_off = 0u;
    for (uint32_t l = 0u; l < mips; ++l) {
        const uint32_t w = std::max(1u, width0 >> l);
        const uint32_t h = std::max(1u, height0 >> l);
        const uint32_t p = align_up_u32(std::max(1u, pitch0 >> l), pitch_align);
        const uint32_t rows = align_up_u32(h, height_align);
        const uint64_t lvl_bytes = static_cast<uint64_t>(p) * rows;
        out.width[l] = w;
        out.height[l] = h;
        out.pitch[l] = p;
        out.offset[l] = cur_off;
        out.slice_stride[l] = lvl_bytes;
        out.level_bytes[l] = lvl_bytes;
        cur_off += lvl_bytes;
    }
    out.layer_stride = align_up_u64(cur_off, 4096u);
    out.total_bytes = out.layer_stride * layers;
    return out;
}

LinearMipLayout compute_linear_mip_layout(uint32_t width0,
                                          uint32_t height0,
                                          uint32_t depth0,
                                          uint32_t bpp,
                                          uint32_t mip_levels,
                                          uint32_t array_layers,
                                          uint32_t explicit_pitch0,
                                          bool is_3d) noexcept {
    LinearMipLayout out{};
    const uint32_t w0 = std::max(1u, width0);
    const uint32_t h0 = std::max(1u, height0);
    const uint32_t d0 = std::max(1u, depth0);
    const uint32_t cpp = std::max(1u, bpp);
    const uint32_t layers = std::max(1u, array_layers);
    auto align_up_u64 = [](uint64_t v, uint64_t a) noexcept -> uint64_t {
        return (v + (a - 1u)) & ~(a - 1u);
    };

    uint32_t max_mips = 1u;
    const uint32_t max_dim = is_3d ? std::max({w0, h0, d0}) : std::max(w0, h0);
    for (uint32_t m = max_dim; m > 1u && max_mips < LinearMipLayout::kMaxMips; m >>= 1u) {
        ++max_mips;
    }
    const uint32_t mips = std::clamp(mip_levels, 1u, max_mips);
    out.mip_levels = mips;

    // Adreno A750 GMEM linear BLIT_EVENT_STORE aligns horizontally to 16 pixels (16 * cpp bytes)
    // and TPL1/RB require at least 64-byte pitch alignment -> align linear pitches to max(64, 16*cpp)
    // (matching `encode_tex_descriptor_2d` PITCHALIGN=0/1/2), falling back to 64B if an imported
    // surface passes an explicit_pitch0 that is only 64B-aligned.
    const uint32_t ideal_align = std::max<uint32_t>(64u, 16u * cpp);
    const uint32_t pitch_align =
        (explicit_pitch0 != 0u && (explicit_pitch0 & (ideal_align - 1u)) != 0u) ? 64u : ideal_align;
    const uint32_t pitch0 =
        (explicit_pitch0 != 0u)
            ? explicit_pitch0
            : static_cast<uint32_t>(align_up_u64(static_cast<uint64_t>(w0) * cpp, pitch_align));

    uint64_t cur_off = 0u;
    for (uint32_t l = 0u; l < mips; ++l) {
        const uint32_t lw = std::max(1u, w0 >> l);
        const uint32_t lh = std::max(1u, h0 >> l);
        const uint32_t ld = std::max(1u, d0 >> l);
        // Hardware `TILE6_LINEAR` (`PITCHALIGN=0` -> 64B) derives mip L pitch from pitch0 >> L;
        // enforce `max(64, 16*cpp)` alignment so every mip level is safe for both TPL1 and GMEM store.
        const uint32_t lp =
            (l == 0u) ? pitch0
                      : static_cast<uint32_t>(
                            align_up_u64(std::max<uint64_t>(1u, pitch0 >> l), pitch_align));
        // Pad the last mip level height to 32 rows (kTileAlignH) on 2D targets (4 rows on 3D LUTs)
        // to guard against GMEM BLIT_EVENT_STORE / TILE6_2 vertical over-write.
        const uint64_t alloc_h =
            (l + 1u == mips) ? align_up_u64(lh, is_3d ? 4u : 32u) : static_cast<uint64_t>(lh);
        // Adreno A6XX/A7XX 3D textures require 4 KiB-aligned per-Z-slice stride (`TEX_CONST_3.ARRAY_PITCH`).
        const uint64_t sstride =
            is_3d ? align_up_u64(static_cast<uint64_t>(lp) * alloc_h, 4096u)
                  : (static_cast<uint64_t>(lp) * alloc_h);
        const uint64_t lbytes = sstride * ld;
        out.width[l] = lw;
        out.height[l] = lh;
        out.pitch[l] = lp;
        out.offset[l] = cur_off;
        out.slice_stride[l] = sstride;
        out.level_bytes[l] = lbytes;
        cur_off += lbytes;
    }
    out.layer_stride = align_up_u64(std::max<uint64_t>(cur_off, 64u), 4096u);
    out.total_bytes = out.layer_stride * layers;
    return out;
}

LinearMipLayout compute_compressed_mip_layout(uint32_t width0,
                                              uint32_t height0,
                                              uint32_t depth0,
                                              uint32_t block_bytes,
                                              uint32_t block_w,
                                              uint32_t block_h,
                                              uint32_t mip_levels,
                                              uint32_t array_layers,
                                              uint32_t explicit_pitch0,
                                              bool is_3d) noexcept {
    LinearMipLayout out{};
    const uint32_t w0 = std::max(1u, width0);
    const uint32_t h0 = std::max(1u, height0);
    const uint32_t d0 = std::max(1u, depth0);
    const uint32_t bpp = std::max(1u, block_bytes);
    const uint32_t bw = std::max(1u, block_w);
    const uint32_t bh = std::max(1u, block_h);
    const uint32_t layers = std::max(1u, array_layers);
    auto align_up_u64 = [](uint64_t v, uint64_t a) noexcept -> uint64_t {
        return (v + (a - 1u)) & ~(a - 1u);
    };

    uint32_t max_mips = 1u;
    const uint32_t max_dim = is_3d ? std::max({w0, h0, d0}) : std::max(w0, h0);
    for (uint32_t m = max_dim; m > 1u && max_mips < LinearMipLayout::kMaxMips; m >>= 1u) {
        ++max_mips;
    }
    const uint32_t mips = std::clamp(mip_levels, 1u, max_mips);
    out.mip_levels = mips;

    // Same rule as the descriptor: 8- and 16-byte blocks get PITCHALIGN 1 / 2 (128 B / 256 B) when
    // pitch0 is aligned to it, so every lower level is aligned the same way; with a 64 B pitch the
    // sampler would place levels 1+ elsewhere than a per-level 64 B layout puts them.
    const uint32_t ideal_align = std::max<uint32_t>(64u, 16u * bpp);
    const uint32_t pitch_align =
        (explicit_pitch0 != 0u && (explicit_pitch0 & (ideal_align - 1u)) != 0u) ? 64u : ideal_align;
    const uint32_t bx0 = (w0 + bw - 1u) / bw;
    const uint32_t pitch0 =
        (explicit_pitch0 != 0u)
            ? explicit_pitch0
            : static_cast<uint32_t>(align_up_u64(static_cast<uint64_t>(bx0) * bpp, pitch_align));

    uint64_t cur_off = 0u;
    for (uint32_t l = 0u; l < mips; ++l) {
        const uint32_t lw = std::max(1u, w0 >> l);
        const uint32_t lh = std::max(1u, h0 >> l);
        const uint32_t ld = std::max(1u, d0 >> l);
        const uint32_t rows = (lh + bh - 1u) / bh;
        const uint32_t lp =
            (l == 0u) ? pitch0
                      : static_cast<uint32_t>(
                            align_up_u64(std::max<uint64_t>(1u, pitch0 >> l), pitch_align));
        const uint64_t sstride =
            is_3d ? align_up_u64(static_cast<uint64_t>(lp) * rows, 4096u)
                  : (static_cast<uint64_t>(lp) * rows);
        const uint64_t lbytes = sstride * ld;
        out.width[l] = lw;
        out.height[l] = lh;
        out.pitch[l] = lp;
        out.offset[l] = cur_off;
        out.slice_stride[l] = sstride;
        out.level_bytes[l] = lbytes;
        cur_off += lbytes;
    }
    out.layer_stride = align_up_u64(std::max<uint64_t>(cur_off, 64u), 4096u);
    out.total_bytes = out.layer_stride * layers;
    return out;
}

SamplerDesc decode_air_inline_sampler(uint64_t inline_bits) noexcept {
    SamplerDesc sd{};
    auto decode_addr = [&](uint32_t code, bool* need_zero_border) noexcept -> TexWrap {
        switch (code & 0x7u) {
        case 0u: // address::clamp_to_zero
            *need_zero_border = true;
            return TexWrap::ClampToBorder;
        case 1u: // address::clamp_to_edge
            return TexWrap::ClampToEdge;
        case 2u: // address::repeat
            return TexWrap::Repeat;
        case 3u: // address::mirrored_repeat
            return TexWrap::MirrorRepeat;
        case 4u: // address::clamp_to_border
            return TexWrap::ClampToBorder;
        case 5u: // address::mirrored_clamp_to_edge
            return TexWrap::MirrorClampToEdge;
        default:
            return TexWrap::ClampToEdge;
        }
    };
    auto fp16_to_f32 = [](uint16_t h) noexcept -> float {
        const uint32_t sign = (static_cast<uint32_t>(h) >> 15u) & 1u;
        const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1fu;
        const uint32_t mant = static_cast<uint32_t>(h) & 0x3ffu;
        if (exp == 0u) return 0.0f;
        if (exp == 31u) return sign ? 0.0f : 16.0f;
        const uint32_t fbits =
            (sign << 31u) | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
        float out = 0.0f;
        std::memcpy(&out, &fbits, sizeof(float));
        return out;
    };

    bool zero_border = false;
    sd.wrap_s = decode_addr(static_cast<uint32_t>(inline_bits & 0x7u), &zero_border);
    sd.wrap_t = decode_addr(static_cast<uint32_t>((inline_bits >> 3u) & 0x7u), &zero_border);
    sd.wrap_r = decode_addr(static_cast<uint32_t>((inline_bits >> 6u) & 0x7u), &zero_border);
    sd.mag_filter = (((inline_bits >> 9u) & 0x3u) != 0u) ? TexFilter::Linear : TexFilter::Nearest;
    sd.min_filter = (((inline_bits >> 11u) & 0x3u) != 0u) ? TexFilter::Linear : TexFilter::Nearest;
    const uint32_t mip_mode = static_cast<uint32_t>((inline_bits >> 13u) & 0x3u);
    sd.normalized_coords = ((inline_bits & 0x8000ull) == 0ull);
    if (zero_border) {
        sd.border_color = FastBorderColor::TransparentBlack;
    } else {
        switch (static_cast<uint32_t>((inline_bits >> 20u) & 0x3u)) {
        case 1u:
            sd.border_color = FastBorderColor::OpaqueBlack;
            break;
        case 2u:
            sd.border_color = FastBorderColor::OpaqueWhite;
            break;
        default:
            sd.border_color = FastBorderColor::TransparentBlack;
            break;
        }
    }
    if (mip_mode == 0u || !sd.normalized_coords) {
        sd.mip_linear = false;
        sd.mip_none = true;
        sd.min_lod = 0.0f;
        sd.max_lod = 0.0f;
    } else {
        sd.mip_linear = (mip_mode == 2u);
        sd.mip_none = false;
        const uint16_t min_h = static_cast<uint16_t>((inline_bits >> 24u) & 0xffffu);
        const uint16_t max_h = static_cast<uint16_t>((inline_bits >> 40u) & 0xffffu);
        sd.min_lod = std::clamp(fp16_to_f32(min_h), 0.0f, 15.99609375f);
        sd.max_lod = std::clamp(fp16_to_f32(max_h), sd.min_lod, 15.99609375f);
    }
    return sd;
}

void encode_sampler_descriptor(const SamplerDesc& desc, uint32_t out_dwords[4]) noexcept {
    std::memset(out_dwords, 0, sizeof(uint32_t) * 4u);
    auto to_ufixed_4_8 = [](float v) noexcept -> uint32_t {
        if (!(v > 0.0f)) return 0u;
        if (v >= 15.99609375f) return 0xfffu;
        return static_cast<uint32_t>(v * 256.0f + 0.5f) & 0xfffu;
    };
    auto to_sfixed_5_8 = [](float v) noexcept -> uint32_t {
        const float clamped = std::clamp(v, -16.0f, 15.99609375f);
        const int32_t fixed = static_cast<int32_t>(std::lround(clamped * 256.0f));
        return static_cast<uint32_t>(fixed) & 0x1fffu;
    };
    uint32_t aniso_enc = 0u;
    if (desc.max_anisotropy >= 16u) aniso_enc = 4u;      // A6XX_TEX_ANISO_16
    else if (desc.max_anisotropy >= 8u) aniso_enc = 3u;  // A6XX_TEX_ANISO_8
    else if (desc.max_anisotropy >= 4u) aniso_enc = 2u;  // A6XX_TEX_ANISO_4
    else if (desc.max_anisotropy >= 2u) aniso_enc = 1u;  // A6XX_TEX_ANISO_2

    const uint32_t mag_enc = (aniso_enc > 0u && desc.mag_filter == TexFilter::Linear)
                                 ? 2u /* A6XX_TEX_ANISO */
                                 : (static_cast<uint32_t>(desc.mag_filter) & 0x3u);
    const uint32_t min_enc = (aniso_enc > 0u && desc.min_filter == TexFilter::Linear)
                                 ? 2u /* A6XX_TEX_ANISO */
                                 : (static_cast<uint32_t>(desc.min_filter) & 0x3u);
    const uint32_t lod_bias_fp = (desc.lod_bias != 0.0f) ? to_sfixed_5_8(desc.lod_bias) : 0u;
    const uint32_t min_lod_fp = to_ufixed_4_8(desc.min_lod);
    const uint32_t max_lod_fp = std::max(min_lod_fp, to_ufixed_4_8(desc.max_lod));
    out_dwords[0] = (desc.mip_linear ? 1u : 0u) |
                    (mag_enc << 1u) |
                    (min_enc << 3u) |
                    ((static_cast<uint32_t>(desc.wrap_s) & 0x7u) << 5u) |
                    ((static_cast<uint32_t>(desc.wrap_t) & 0x7u) << 8u) |
                    ((static_cast<uint32_t>(desc.wrap_r) & 0x7u) << 11u) |
                    ((aniso_enc & 0x7u) << 14u) |
                    ((lod_bias_fp & 0x1fffu) << 19u);
    const uint32_t cmp_enc =
        desc.compare_enable ? ((static_cast<uint32_t>(desc.compare_func) & 0x7u) << 1u) : 0u;
    // Adreno A6xx/A7xx TPL1: TEX_SAMP_1 bit 6 (`MIPFILTER_LINEAR_FAR`) DISABLES mipmapping!
    // Must ONLY be set for NotMipmapped / unnormalized coords, NEVER for trilinear (`mip_linear`).
    out_dwords[1] = cmp_enc |
                    (!desc.normalized_coords ? (1u << 5u) : 0u) |
                    ((desc.mip_none || !desc.normalized_coords) ? (1u << 6u) : 0u) |
                    ((max_lod_fp & 0xfffu) << 8u) |
                    ((min_lod_fp & 0xfffu) << 20u);
    const bool uses_border = (desc.wrap_s == TexWrap::ClampToBorder ||
                              desc.wrap_t == TexWrap::ClampToBorder ||
                              desc.wrap_r == TexWrap::ClampToBorder);
    uint32_t dw2 = static_cast<uint32_t>(desc.reduction_mode) & 0x3u;
    if (uses_border) {
        // Use A7XX hardware fast border colors so ClampToZero/ClampToBorder never dereference BCOLOR VA 0.
        dw2 |= ((static_cast<uint32_t>(desc.border_color) & 0x3u) << 2u) | (1u << 4u);
    }
    out_dwords[2] = dw2;
}

bool A750GraphicsEncoder::emit_3d_static_init(Pm4Stream& s) noexcept {
    // Reset any stale pending CP_LOAD_STATE6 loads before 3D state programming.
    if (!s.emit_reg(regs::kSpUpdateCntl, 0x01fffeffu)) return false;
    // SP_MODE_CNTL: CONSTANT_DEMOTION_ENABLE=0, ISAMMODE=ISAMMODE_GL(2), SHARED_CONSTS_ENABLE=0.
    if (!s.emit_reg(regs::kSpModeCntl, 2u << 1u)) return false;
    // TPL1_MODE_CNTL: ISAMMODE=ISAMMODE_GL(2), DESTDATATYPEOVERRIDE=1 (bit 7).
    if (!s.emit_reg(regs::kTpl1ModeCntl, 2u | (1u << 7u))) return false;
    if (!s.emit_reg(regs::kTpl1RasMsaaCntl, 0u)) return false;
    if (!s.emit_reg(regs::kTpl1DestMsaaCntl, 4u)) return false; // MSAA_DISABLE=1
    if (!s.emit_reg(regs::kVfdModeCntl, 0x3u)) return false;        // add VERTEX & INSTANCE offsets
    if (!s.emit_reg(regs::kRbModeCntl, 0x10u)) return false;
    if (!s.emit_reg(regs::kGrasModeCntl, 0x2u)) return false;
    if (!s.emit_reg(regs::kVpcSoOverride, 0x1u)) return false;   // streamout disabled by default
    if (!s.emit_reg(regs::kPcDgenSoOverride, 0x1u)) return false;
    if (!s.emit_reg(regs::kVpcSoCntl, 0x0u)) return false;
    if (!s.emit_reg(regs::kPcDgenSoCntl, 0x0u)) return false;
    if (!s.emit_reg(regs::kVpcGsCntl, 0x0u)) return false;
    if (!s.emit_reg(regs::kVpcDsCntl, 0x0u)) return false;
    if (!s.emit_reg(regs::kPcHsCntl, 0x0u)) return false;
    if (!s.emit_reg(regs::kPcDsCntl, 0x0u)) return false;
    if (!s.emit_reg(regs::kPcGsCntl, 0x0u)) return false;
    if (!s.emit_reg(regs::kVpcRastStreamCntl, 0x0u)) return false;
    if (!emit_fill_mode(s, FillMode::Fill)) return false;
    if (!s.emit_reg(regs::kVpcPcCntl, 0x0u)) return false;
    if (!emit_depth_bias(s, 0.0f, 0.0f, 0.0f)) return false;
    if (!s.emit_reg(regs::kSpHsConfig, 0x0u)) return false;
    if (!s.emit_reg(regs::kSpDsConfig, 0x0u)) return false;
    if (!s.emit_reg(regs::kSpGsConfig, 0x0u)) return false;
    if (!s.emit_reg(regs::kSpHsConstConfig, 0x0u)) return false;
    if (!s.emit_reg(regs::kSpDsConstConfig, 0x0u)) return false;
    if (!s.emit_reg(regs::kSpGsConstConfig, 0x0u)) return false;
    if (!s.emit_reg(regs::kSpVsPvtMemParam, 0x0u)) return false;
    if (!s.emit_reg64(regs::kSpVsPvtMemBaseLo, 0x0ull)) return false;
    if (!s.emit_reg(regs::kSpVsPvtMemSize, 0x0u)) return false;
    if (!s.emit_reg(regs::kSpVsPvtMemStackOffset, 0x0u)) return false;
    if (!s.emit_reg(regs::kSpPsPvtMemParam, 0x0u)) return false;
    if (!s.emit_reg64(regs::kSpPsPvtMemBaseLo, 0x0ull)) return false;
    if (!s.emit_reg(regs::kSpPsPvtMemSize, 0x0u)) return false;
    if (!s.emit_reg(regs::kSpPsPvtMemStackOffset, 0x0u)) return false;
    if (!s.emit_reg(regs::kSpVsVgsCntl, 0x0u)) return false;
    if (!s.emit_reg(regs::kSpHsVgsCntl, 0x0u)) return false;
    if (!s.emit_reg(regs::kSpDsVgsCntl, 0x0u)) return false;
    if (!s.emit_reg(regs::kSpGsVgsCntl, 0x0u)) return false;
    if (!s.emit_reg(regs::kSpPsVgsCntl, 0x0u)) return false;
    if (!s.emit_reg(regs::kTpl1PsRotationCntl, 0x0u)) return false;
    if (!s.emit_reg(regs::kTpl1PsSwizzleCntl, 0x0u)) return false;
    if (!s.emit_reg(regs::kVpcRotationCntl, 0x0u)) return false;
    if (!s.emit_reg(regs::kVpcReplaceModeCntl, 0x0u)) return false;
    if (!s.emit_reg(regs::kRbSampleCounterCntl, 0x1u)) return false; // disable perf counters cleanly
    if (!s.emit_reg(regs::kRbRasMsaaCntl, 0x0u)) return false;
    if (!s.emit_reg(regs::kRbDestMsaaCntl, 0x4u)) return false; // MSAA_DISABLE=1
    if (!s.emit_reg(regs::kGrasScRasMsaaCntl, 0x0u)) return false;
    if (!s.emit_reg(regs::kGrasScDestMsaaCntl, 0x4u)) return false;
    if (!emit_programmable_sample_positions(s, false, nullptr, 0u)) return false;
    if (!s.emit_reg(regs::kGrasClGuardbandClipAdj, 511u | (511u << 10u))) return false;
    // Enable point rasterization (`min = 1/16 px`, `max = 4092.0 px` in ufixed 12.4) and
    // default 1.0 px point size (fixed 12.4 = 0x0010), plus `FRAGCOORD_CENTER` (0) for LRZ.
    if (!s.emit_reg(regs::kGrasSuPointMinmax, 0xffc00001u)) return false;
    if (!s.emit_reg(regs::kGrasSuPointSize, 0x0010u)) return false;
    // Mandatory A750 (a7xx_gen3) context initialization:
    // - Disable VPC clip/cull & SIV varying lookups (0xff = unused; reset 0 collides with loc 0).
    // - Set GRAS_SC_CNTL.CCUSINGLECACHELINESIZE = 2.
    // - Clear LRZ, dither, render, output-const, stereo, foveation, conservative-ras, and UBWC flag regs.
    if (!s.emit_reg(regs::kVpcVsClipCullCntl, 0x00ffff00u)) return false;
    if (!s.emit_reg(regs::kVpcVsClipCullCntlV2, 0x00ffff00u)) return false;
    if (!s.emit_reg(regs::kVpcVsSivCntl, 0x00ffffffu)) return false;
    if (!s.emit_reg(regs::kVpcVsSivCntlV2, 0x00ffffffu)) return false;
    if (!s.emit_reg(regs::kVpcRastStreamCntlV2, 0u)) return false;
    if (!s.emit_reg(regs::kVpcUnknownCntl, 0u)) return false;
    if (!s.emit_reg(regs::kVpcStereoRenderingViewmask, 0u)) return false;
    if (!s.emit_reg(regs::kVpcStereoRenderingCntl, 0u)) return false;
    if (!s.emit_reg(regs::kPcStereoRenderingCntl, 0u)) return false;
    if (!s.emit_reg(regs::kPcStereoRenderingViewmask, 0u)) return false;
    if (!s.emit_reg(regs::kPcDgenSuConservativeRasCntl, 0u)) return false;
    if (!s.emit_reg(regs::kVfdStereoRenderingCntl, 0u)) return false;
    if (!s.emit_reg(regs::kGrasClVsClipCullDistance, 0u)) return false;
    if (!s.emit_reg(regs::kGrasClArraySize, 0u)) return false;
    if (!s.emit_reg(regs::kGrasBinFoveat, 0u)) return false;
    if (!s.emit_reg(regs::kGrasSuConservativeRasCntl, 0u)) return false;
    if (!s.emit_reg(regs::kGrasSuVsSivCntl, 0u)) return false;
    if (!s.emit_reg(regs::kGrasScCntl, 0x202u /* UNK9 | CCUSINGLECACHELINESIZE=2 */)) return false;
    if (!s.emit_reg(regs::kGrasLrzCntl, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzCntl2, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzCbCntl, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzDepthClear, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzDepthBufferInfo, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzPsInputCntl, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzMrtBufferInfo0, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzPsSamplefreqCntl, 0u)) return false;
    if (!s.emit_reg(regs::kRbLrzCntl, 0u)) return false;
    if (!s.emit_reg(regs::kRbLrzCntl2, 0u)) return false;
    if (!s.emit_reg(regs::kRbPsSamplefreqCntl, 0u)) return false;
    if (!s.emit_reg(regs::kRbDitherCntl, 0u)) return false;
    if (!s.emit_reg(regs::kRbUnknown8818, 0u)) return false;
    if (!s.emit_reg(regs::kRbBinFoveat, 0u)) return false;
    if (!s.emit_reg(regs::kRbDepthBoundMin, 0u)) return false;
    if (!s.emit_reg(regs::kRbDepthBoundMax, 0u)) return false;
    if (!s.emit_reg64(regs::kRbDepthFlagBufferBaseLo, 0ull)) return false;
    if (!s.emit_reg(regs::kRbDepthFlagBufferPitch, 0u)) return false;
    for (uint32_t i = 0u; i < gmem::kMaxColorAttachments; ++i) {
        const uint16_t fb_base = static_cast<uint16_t>(regs::kRbColorFlagBufferBase + i * 3u);
        if (!s.emit_reg64(fb_base, 0ull)) return false;
        if (!s.emit_reg(static_cast<uint16_t>(fb_base + 2u), 0u)) return false;
    }
    if (!s.emit_reg(regs::kSpUnknownA9A8, 0u)) return false;
    if (!s.emit_reg(regs::kSpRenderCntl, 0u)) return false;
    if (!s.emit_reg(regs::kSpDitherCntl, 0u)) return false;
    if (!s.emit_reg(regs::kSpPsOutputConstCntl, 0u)) return false;
    if (!s.emit_reg(regs::kSpPsOutputConstMask, 0u)) return false;
    if (!s.emit_reg(regs::kSpWindowOffset, 0u)) return false;
    return true;
}

bool A750GraphicsEncoder::emit_begin_render_pass_sysmem(Pm4Stream& s,
                                                        const RenderPassTargetDesc& pass,
                                                        bool skip_ccu_invalidate,
                                                        bool a2d_ccu_dirty) noexcept {
    if (pass.width == 0 || pass.height == 0) return false;

    // Step 1: Optional fast A2D clears while not in direct render marker yet.
    // Once the first A2D clear runs, it flushes CCU + WFI, so subsequent clears in the same
    // pass can safely skip the entry CCU clean/WFI drain. Loop across all array layers when
    // render_target_array_length > 1 so slices 1..N-1 are never left uninitialized!
    const uint32_t clear_layers = std::max(1u, pass.render_target_array_length);
    bool cur_ccu_dirty = a2d_ccu_dirty;
    bool ran_a2d_clear = false;
    for (uint32_t i = 0; i < gmem::kMaxColorAttachments; ++i) {
        const auto& rt = pass.colors[i];
        if (rt.active && rt.load == gmem::LoadAction::Clear) {
            const uint32_t nl = (clear_layers > 1u && rt.array_pitch_bytes > 0u) ? clear_layers : 1u;
            for (uint32_t l = 0u; l < nl; ++l) {
                ColorAttachmentTarget lrt = rt;
                lrt.gpu_va += static_cast<uint64_t>(l) * rt.array_pitch_bytes;
                if (!emit_a2d_clear_color(s, pass.width, pass.height, lrt, cur_ccu_dirty)) return false;
                cur_ccu_dirty = false;
                ran_a2d_clear = true;
            }
        }
    }
    if (pass.depth.active && pass.depth.load == gmem::LoadAction::Clear) {
        const uint32_t nl =
            (clear_layers > 1u && pass.depth.array_pitch_bytes > 0u) ? clear_layers : 1u;
        for (uint32_t l = 0u; l < nl; ++l) {
            DepthAttachmentTarget ld = pass.depth;
            ld.gpu_va += static_cast<uint64_t>(l) * pass.depth.array_pitch_bytes;
            if (!emit_a2d_clear_depth(s, pass.width, pass.height, ld, cur_ccu_dirty)) return false;
            cur_ccu_dirty = false;
            ran_a2d_clear = true;
        }
    }
    if (pass.stencil.active && pass.stencil.load == gmem::LoadAction::Clear) {
        const uint32_t nl =
            (clear_layers > 1u && pass.stencil.array_pitch_bytes > 0u) ? clear_layers : 1u;
        for (uint32_t l = 0u; l < nl; ++l) {
            StencilAttachmentTarget ls = pass.stencil;
            ls.gpu_va += static_cast<uint64_t>(l) * pass.stencil.array_pitch_bytes;
            if (!emit_a2d_clear_stencil(s, pass.width, pass.height, ls, cur_ccu_dirty)) return false;
            cur_ccu_dirty = false;
            ran_a2d_clear = true;
        }
    }
    if (ran_a2d_clear && pass.uses_fb_fetch) {
        // emit_a2d_solid_fill ends with CcuFlushColor [+ CcuFlushDepth] + WFI while keeping UCHE warm
        // for normal passes. For Sysmem fb_fetch (`SF`) passes, invalidate UCHE + WFI immediately so
        // Draw 0 `isaml` never samples stale UCHE lines over the freshly A2D-cleared attachment!
        if (!s.emit_event_write7(A7xxEvent::CacheInvalidate7)) return false;
        if (!s.emit_wait_for_idle()) return false;
    }

    // Step 2: Configure sysmem target geometry, sysmem flags, and enter RM6_DIRECT_RENDER.
    if (!s.emit_reg(regs::kGrasScWindowScissorTl, xy_pack(0u, 0u))) return false;
    if (!s.emit_reg(regs::kGrasScWindowScissorBr, xy_pack(pass.width - 1u, pass.height - 1u))) {
        return false;
    }
    if (!s.emit_reg(regs::kVfdRenderMode, 0u /* RENDERING_PASS */)) return false;
    if (!s.emit_reg(regs::kRbWindowOffset, 0u)) return false;
    if (!s.emit_reg(regs::kTpl1WindowOffset, 0u)) return false;
    if (!s.emit_reg(regs::kSpWindowOffset, 0u)) return false;
    // Initialize SINGLE_PRIM_MODE = 0 (normal RB pipelining) at pass prologue; per-draw/per-pipeline
    // scoping in emit_bind_pipeline_core (SDS Group 0) and draw-state flush enables FLUSH_PER_OVERLAP
    // (3) / FLUSH_PER_OVERLAP_AND_OVERWRITE (1) ONLY on draws that actually use fb_fetch or ROG!
    if (!s.emit_reg(regs::kGrasScCntl, 0x202u /* UNK9 | CCUSINGLECACHELINESIZE=2 */)) {
        return false;
    }
    if (!emit_msaa_state(s, 1u)) return false;
    // Sysmem direct-render bin control: FORCE_LRZ_WRITE_DIS (bit 21) + BUFFERS_IN_SYSMEM (3<<22)
    // plus FORCE_LRZ_DIS (bit 27) on GRAS_SC_BIN_CNTL so LRZ never activates in sysmem mode.
    constexpr uint32_t kSysmemRbCntl = (1u << 21u) | (3u << 22u);
    constexpr uint32_t kSysmemGrasBinCntl = kSysmemRbCntl | (1u << 27u);
    if (!s.emit_reg(regs::kRbCntl, kSysmemRbCntl)) return false;
    if (!s.emit_reg(regs::kGrasScBinCntl, kSysmemGrasBinCntl)) return false;
    if (!s.emit_reg(regs::kGrasLrzCntl, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzCntl2, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzCbCntl, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzDepthBufferInfo, 0u)) return false;
    if (!s.emit_reg(regs::kRbLrzCntl, 0u)) return false;

    uint32_t active_rt_end = 0u;
    for (uint32_t i = 0; i < gmem::kMaxColorAttachments; ++i) {
        if (pass.colors[i].active) active_rt_end = i + 1u;
    }
    uint32_t rt0_lrz_fmt = 0u;
    for (uint32_t i = 0; i < active_rt_end; ++i) {
        const auto& rt = pass.colors[i];
        const uint16_t mrt_base = static_cast<uint16_t>(regs::kRbMrtBase + i * 8u);
        if (!rt.active) {
            // Clear stale BUF_INFO on inactive lower MRT slots (e.g. path_cubic writing only color(2)).
            if (!s.emit_reg(static_cast<uint16_t>(mrt_base + 2u), 0u)) return false;
            continue;
        }

        bool ok = false;
        const bool use_ubwc = (rt.ubwc && rt.tile_mode == TileMode::Tile3 && rt.flag_gpu_va != 0u);
        const uint32_t buf_info =
            encode_rb_mrt_buf_info(rt.format, rt.srgb, rt.tile_mode, &ok, use_ubwc);
        if (!ok) return false;
        if (i == 0u) {
            A7xxFormat rt0_fmt = A7xxFormat::Fmt8888Unorm;
            ColorSwap dummy_sw = ColorSwap::Wzyx;
            if (map_render_target_format(rt.format, &rt0_fmt, &dummy_sw)) {
                rt0_lrz_fmt = static_cast<uint32_t>(rt0_fmt) & 0xffu;
            }
        }
        if (!s.emit_reg(static_cast<uint16_t>(mrt_base + 2u), buf_info)) return false;
        if (!s.emit_reg(static_cast<uint16_t>(mrt_base + 3u), (rt.pitch_bytes >> 6u) & 0xffffu)) {
            return false;
        }
        const uint32_t apitch =
            rt.array_pitch_bytes != 0 ? rt.array_pitch_bytes : (rt.pitch_bytes * pass.height);
        if (!s.emit_reg(static_cast<uint16_t>(mrt_base + 4u), (apitch >> 6u) & 0x1fffffffu)) {
            return false;
        }
        if (!s.emit_reg64(static_cast<uint16_t>(mrt_base + 5u), rt.gpu_va)) return false;
        if (!s.emit_reg(static_cast<uint16_t>(mrt_base + 7u), 0u)) return false;
        const uint16_t fb_base = static_cast<uint16_t>(regs::kRbColorFlagBufferBase + i * 3u);
        if (use_ubwc) {
            const uint32_t fpitch = ((rt.flag_pitch_bytes >> 6u) & 0x7ffu) |
                                    (((rt.flag_array_pitch_bytes >> 7u) & 0x3ffffu) << 11u);
            if (!s.emit_reg64(fb_base, rt.flag_gpu_va)) return false;
            if (!s.emit_reg(static_cast<uint16_t>(fb_base + 2u), fpitch)) return false;
        } else {
            if (!s.emit_reg64(fb_base, 0ull)) return false;
            if (!s.emit_reg(static_cast<uint16_t>(fb_base + 2u), 0u)) return false;
        }
    }
    if (!s.emit_reg(regs::kGrasLrzMrtBufferInfo0, rt0_lrz_fmt)) return false;
    // Explicitly clear inactive upper MRT BUF_INFO so no stale format/tile state survives
    // from an earlier multi-MRT pass (BASE registers stay at safe_zero_gpu_va from static init).
    for (uint32_t i = active_rt_end; i < gmem::kMaxColorAttachments; ++i) {
        const uint16_t mrt_base = static_cast<uint16_t>(regs::kRbMrtBase + i * 8u);
        if (!s.emit_reg(static_cast<uint16_t>(mrt_base + 2u), 0u)) return false;
    }

    auto align_up_u32 = [](uint32_t v, uint32_t a) noexcept -> uint32_t {
        return (v + (a - 1u)) & ~(a - 1u);
    };

    if (pass.depth.active && pass.depth.gpu_va != 0u) {
        // Adreno A6XX/A7XX hardware requires TILE6_3 (3) for depth buffers (linear D/S is unsupported).
        const uint32_t depth_fmt =
            (pass.depth.format == gmem::PixelFormat::Depth16Unorm) ? 1u /* DEPTH6_16 */ : 4u /* DEPTH6_32 */;
        const bool depth_ubwc = pass.depth.ubwc && pass.depth.flag_gpu_va != 0u;
        const uint32_t depth_tile3 =
            depth_fmt | (3u << 5u) /* TILE6_3 */ | (depth_ubwc ? (1u << 7u) /* LOSSLESSCOMPEN */ : 0u);
        if (!s.emit_reg(regs::kGrasSuDepthBufferInfo, depth_fmt)) return false;
        if (!s.emit_reg(regs::kRbDepthBufferInfo, depth_tile3)) return false;
        if (!s.emit_reg(regs::kRbDepthBufferPitch, (pass.depth.pitch_bytes >> 6u) & 0x3fffu)) {
            return false;
        }
        const uint32_t z_apitch =
            pass.depth.array_pitch_bytes != 0u
                ? pass.depth.array_pitch_bytes
                : align_up_u32(pass.depth.pitch_bytes * align_up_u32(pass.height, 16u), 4096u);
        if (!s.emit_reg(regs::kRbDepthBufferArrayPitch, (z_apitch >> 6u) & 0xfffffffu)) {
            return false;
        }
        if (!s.emit_reg64(regs::kRbDepthBufferBaseLo, pass.depth.gpu_va)) return false;
        if (!s.emit_reg(regs::kRbDepthGmemBase, 0u)) return false;
        if (depth_ubwc) {
            const uint32_t fpitch = ((pass.depth.flag_pitch_bytes >> 6u) & 0x7fu) |
                                    (((pass.depth.flag_array_pitch_bytes >> 7u) & 0x1ffffu) << 11u);
            if (!s.emit_reg64(regs::kRbDepthFlagBufferBaseLo, pass.depth.flag_gpu_va)) return false;
            if (!s.emit_reg(regs::kRbDepthFlagBufferPitch, fpitch)) return false;
        } else {
            if (!s.emit_reg64(regs::kRbDepthFlagBufferBaseLo, 0ull)) return false;
            if (!s.emit_reg(regs::kRbDepthFlagBufferPitch, 0u)) return false;
        }
    } else {
        if (!s.emit_reg(regs::kGrasSuDepthBufferInfo, 0u)) return false;
        if (!s.emit_reg(regs::kRbDepthBufferInfo, 0u)) return false;
        if (!s.emit_reg64(regs::kRbDepthFlagBufferBaseLo, 0ull)) return false;
        if (!s.emit_reg(regs::kRbDepthFlagBufferPitch, 0u)) return false;
    }

    if (pass.stencil.active && pass.stencil.gpu_va != 0u) {
        // Separate S8 stencil buffer (`SEPARATE_STENCIL=1`, `TILEMODE[3:2]=TILE6_3 (3)` on A7XX+).
        constexpr uint32_t kStencilTile3 = 1u /* SEPARATE_STENCIL */ | (3u << 2u) /* TILE6_3 */;
        if (!s.emit_reg(regs::kRbStencilBufferInfo, kStencilTile3)) return false;
        if (!s.emit_reg(regs::kRbStencilBufferPitch, (pass.stencil.pitch_bytes >> 6u) & 0xfffu)) {
            return false;
        }
        const uint32_t s_apitch =
            pass.stencil.array_pitch_bytes != 0u
                ? pass.stencil.array_pitch_bytes
                : align_up_u32(pass.stencil.pitch_bytes * align_up_u32(pass.height, 32u), 4096u);
        if (!s.emit_reg(regs::kRbStencilBufferArrayPitch, (s_apitch >> 6u) & 0xffffffu)) {
            return false;
        }
        if (!s.emit_reg64(regs::kRbStencilBufferBaseLo, pass.stencil.gpu_va)) return false;
        if (!s.emit_reg(regs::kRbStencilGmemBase, 0u)) return false;
    } else {
        if (!s.emit_reg(regs::kRbStencilBufferInfo, 0u)) return false;
    }

    const uint32_t sys_arr_max =
        (pass.render_target_array_length > 1u)
            ? std::min<uint32_t>(2047u, pass.render_target_array_length - 1u)
            : 0u;
    if (!s.emit_reg(regs::kGrasClArraySize, sys_arr_max)) return false;

    if (!s.emit_reg(regs::kRbBufferCntl, 0x3ffu /* All Z/S/RT0..7 in sysmem */)) return false;
    if (!s.emit_reg(regs::kRbClearTarget, 0u /* CLEAR_MODE_SYSMEM */)) return false;
    if (!s.emit_reg(regs::kRbPsMrtCntl, active_rt_end)) return false;
    if (!s.emit_reg(regs::kRbRenderCntl, 0u)) return false;
    if (!s.emit_reg(regs::kGrasSuRenderCntl, 0u)) return false;
    if (!s.emit_reg(regs::kSpRenderCntl, 0u)) return false;

    if (!s.emit_set_marker(RenderMode::RM6_DIRECT_RENDER)) return false;
    if (!s.emit_skip_ib2_enable_global(0u)) return false;
    if (!skip_ccu_invalidate || ran_a2d_clear) {
        if (!s.emit_event_write7(A7xxEvent::CcuInvalidateColor)) return false;
        if (pass.depth.active || pass.stencil.active) {
            if (!s.emit_event_write7(A7xxEvent::CcuInvalidateDepth)) return false;
        }
    }
    if (!s.emit_reg(regs::kRbCcuCacheCntl, 0xc0000000u)) return false;
    // FD750 (a7xx_gen3) has_gmem_vpc_attr_buf: sysmem depth(0x180000) + color(0x60000) = 0x1e0000.
    if (!s.emit_reg(regs::kVpcAttrBufGmemSize, 0x20000u)) return false;
    if (!s.emit_reg(regs::kVpcAttrBufGmemBase, 0x1e0000u)) return false;
    if (!s.emit_reg(regs::kPcAttrBufGmemSize, 0x20000u)) return false;
    if (!s.emit_set_visibility_override(1u)) return false;
    if (!s.emit_set_mode(0u)) return false;
    // Clear stale pending CP_LOAD_STATE6 loads once at pass begin (before per-pass ST6_UBO #15
    // and draw state loads) so emit_bind_pipeline() never cancels ST6_UBO #15.
    if (!s.emit_reg(regs::kSpUpdateCntl, 0x01fffeffu)) return false;
    return true;
}

bool A750GraphicsEncoder::emit_ccu_to_uche_barrier(Pm4Stream& s,
                                                   bool flush_color,
                                                   bool flush_depth,
                                                   bool clean_uche) noexcept {
    if (!flush_color && !flush_depth && !clean_uche) return true;
    if (flush_color && !s.emit_event_write7(A7xxEvent::CcuFlushColor)) return false;
    if (flush_depth && !s.emit_event_write7(A7xxEvent::CcuFlushDepth)) return false;
    if (clean_uche && !s.emit_event_write7(A7xxEvent::CacheClean)) return false;
    if (!s.emit_wait_for_idle()) return false;
    if (!s.emit_event_write7(A7xxEvent::CacheInvalidate7)) return false;
    if (!s.emit_wait_for_idle()) return false;
    return true;
}

bool A750GraphicsEncoder::emit_end_render_pass_sysmem(Pm4Stream& s,
                                                      bool has_depth_stencil,
                                                      bool flush_uche) noexcept {
    // A750: CCU_FLUSH_COLOR / CCU_FLUSH_DEPTH / CACHE_CLEAN execute at RB/backend behind in-flight
    // draws, whereas CACHE_INVALIDATE7 (0x33) fires immediately at CP. Always WFI *before*
    // CACHE_INVALIDATE7 so CCU drains completely into LLCC/DDR before UCHE is invalidated, AND
    // WFI *after* CACHE_INVALIDATE7 so UCHE invalidate completes before subsequent reads!
    if (!s.emit_event_write7(A7xxEvent::CcuFlushColor)) return false;
    if (has_depth_stencil) {
        if (!s.emit_event_write7(A7xxEvent::CcuFlushDepth)) return false;
    }
    if (flush_uche) {
        if (!s.emit_event_write7(A7xxEvent::CacheClean)) return false;
    }
    if (!s.emit_wait_for_idle()) return false;
    if (!s.emit_event_write7(A7xxEvent::CacheInvalidate7)) return false;
    if (!s.emit_wait_for_idle()) return false;
    return true;
}

bool A750GraphicsEncoder::emit_flush_cb_end(Pm4Stream& s) noexcept {
    /* A750 silicon rule: separate async CacheClean from CP-immediate CacheInvalidate7 with WFI. */
    if (!s.emit_event_write7(A7xxEvent::CacheClean)) return false;
    if (!s.emit_wait_for_idle()) return false;
    if (!s.emit_event_write7(A7xxEvent::CacheInvalidate7)) return false;
    if (!s.emit_wait_mem_writes()) return false;
    if (!s.emit_wait_for_idle()) return false;
    return true;
}

LrzBufferLayout compute_lrz_layout(uint32_t width,
                                   uint32_t height,
                                   uint8_t samples) noexcept {
    LrzBufferLayout out{};
    if (width == 0u || height == 0u) return out;
    const uint32_t block_w = (samples >= 4u) ? 4u : 8u;
    const uint32_t block_h = (samples >= 2u) ? 4u : 8u;
    const uint32_t raw_bw = (width + block_w - 1u) / block_w;
    const uint32_t raw_bh = (height + block_h - 1u) / block_h;
    auto align_up_u32 = [](uint32_t v, uint32_t a) noexcept -> uint32_t {
        return (v + (a - 1u)) & ~(a - 1u);
    };
    const uint32_t bw = align_up_u32(std::max(1u, raw_bw), 32u);
    const uint32_t bh = align_up_u32(std::max(1u, raw_bh), 32u);
    const uint32_t pitch = align_up_u32(bw * 2u, 64u);
    const uint64_t bytes =
        (static_cast<uint64_t>(pitch) * static_cast<uint64_t>(bh) + 4095ull) & ~4095ull;
    out.valid = true;
    out.width_blocks = bw;
    out.height_blocks = bh;
    out.pitch_bytes = pitch;
    out.buffer_bytes = std::max<uint64_t>(4096ull, bytes);
    out.fast_clear_bytes = 0x1800u;
    return out;
}

namespace {

/// Encodes A7XX `GRAS_LRZ_BUFFER_PITCH` (0x8105, a6xx.xml:2078-2083):
///   PITCH[7:0]        (shr=6)
///   ARRAY_PITCH[28:10] (shr=8, 19-bit 256B-aligned slice stride)
[[nodiscard]] inline uint32_t encode_lrz_buffer_pitch(const LrzBufferDesc& lrz) noexcept {
    const uint32_t raw_slice =
        (lrz.array_pitch_bytes >= 256u)
            ? lrz.array_pitch_bytes
            : ((lrz.pitch_bytes * std::max(1u, lrz.height_blocks) + 255u) & ~255u);
    return ((lrz.pitch_bytes >> 6u) & 0xffu) | (((raw_slice >> 8u) & 0x7ffffu) << 10u);
}

/// Encodes A7XX `GRAS_LRZ_CB_CNTL` (0x8007, a6xx.xml:2044-2052):
///   DOUBLE_BUFFER_PITCH[31:8] (shr=8, 256B-aligned double-buffer stride for concurrent binning)
[[nodiscard]] inline uint32_t encode_lrz_cb_cntl(const LrzBufferDesc& lrz,
                                                 bool concurrent_binning) noexcept {
    if (!concurrent_binning || lrz.double_buffer_pitch_bytes < 256u) return 0u;
    return ((lrz.double_buffer_pitch_bytes >> 8u) & 0xffffffu) << 8u;
}

} // namespace

bool A750GraphicsEncoder::emit_a2d_clear_lrz(Pm4Stream& s,
                                             const LrzBufferDesc& lrz,
                                             float clear_depth,
                                             bool ccu_is_dirty) noexcept {
    // A7XX GRAS_LRZ_BUFFER_BASE requires 256B alignment (a6xx.xml:2075) and
    // GRAS_LRZ_BUFFER_PITCH.PITCH is an 8-bit shr=6 field (<= 255 -> 16320 B).
    if (!lrz.enabled || lrz.buffer_gpu_va == 0ull || (lrz.buffer_gpu_va & 255ull) != 0ull ||
        lrz.pitch_bytes < 64u || (lrz.pitch_bytes & 63u) != 0u ||
        (lrz.pitch_bytes >> 6u) > 255u || lrz.height_blocks == 0u) {
        return false;
    }
    const float cd = std::clamp(clear_depth, 0.0f, 1.0f);
    const bool has_fc_bo =
        (lrz.fast_clear_gpu_va != 0ull && (lrz.fast_clear_gpu_va & 63ull) == 0ull);
    if (has_fc_bo) {
        // v84 A7XX hardware LRZ_CLEAR sequence (verified against Mesa Turnip tu_lrz.cc:581-596 +
        // a6xx.xml:2044-2152): ENABLE=1, DISABLE_ON_WRONG_DIR=1, FC_ENABLE=(fc_enable?1:0).
        // Initializes `lrz_fc_bo` in silicon (`gras_lrz_depth_view == 1u << 16u`, valid dir_track,
        // clear_depth, and cleared FC bits when fc_enable is true).
        uint32_t cd_bits = 0u;
        std::memcpy(&cd_bits, &cd, sizeof(cd_bits));
        const uint32_t lrz_pitch_reg = encode_lrz_buffer_pitch(lrz);
        const uint32_t lrz_cb_cntl =
            encode_lrz_cb_cntl(lrz, lrz.double_buffer_pitch_bytes >= 256u);
        const uint32_t depth_fmt = (lrz.depth_format == 1u) ? 1u /* DEPTH6_16 */ : 4u /* DEPTH6_32 */;
        const uint32_t fc_bit = lrz.fc_enable ? (1u << 1u) : 0u;
        if (!s.emit_reg64(regs::kGrasLrzBufferBaseLo, lrz.buffer_gpu_va)) return false;
        if (!s.emit_reg(regs::kGrasLrzBufferPitch, lrz_pitch_reg)) return false;
        if (!s.emit_reg64(regs::kGrasLrzFastClearBufferBaseLo, lrz.fast_clear_gpu_va)) return false;
        if (!s.emit_reg(regs::kGrasLrzDepthView, 1u << 16u)) return false;
        if (!s.emit_reg(regs::kGrasLrzDepthBufferInfo, depth_fmt)) return false;
        if (!s.emit_reg(regs::kGrasLrzCbCntl, lrz_cb_cntl)) return false;
        if (!s.emit_reg(regs::kGrasLrzDepthClear, cd_bits)) return false;
        if (!s.emit_reg(regs::kGrasLrzCntl, 1u /* ENABLE */)) return false;
        if (!s.emit_reg(regs::kGrasLrzCntl2, 1u /* DISABLE_ON_WRONG_DIR */ | fc_bit)) return false;
        if (!s.emit_event_write7(A7xxEvent::LrzClear)) return false;
        if (!s.emit_event_write7(A7xxEvent::LrzCacheFlush)) return false;
        if (!s.emit_wait_for_idle()) return false;
        if (!s.emit_event_write7(A7xxEvent::LrzCacheInvalidate)) return false;
        if (!s.emit_wait_for_idle()) return false;
        if (lrz.fc_enable) {
            return true;
        }
    }
    // Fallback A2D full clear of LRZ depth buffer when FC_ENABLE is disabled (e.g. >4096 FC blocks)
    // or when no fast-clear buffer was supplied by a caller.
    // Conservative 16-bit rounding so cleared LRZ never over-culls edge depth values:
    // GREATER/GEQUAL rounds down (floor -> smaller min), LESS/LEQUAL rounds up (ceil -> larger max).
    const float scaled = cd * 65535.0f;
    const uint32_t u16_val =
        static_cast<uint32_t>(lrz.direction_greater ? std::floor(scaled) : std::ceil(scaled)) &
        0xffffu;
    A2dSolidFillDesc fill{};
    fill.dst_iova = lrz.buffer_gpu_va;
    fill.pitch_bytes = lrz.pitch_bytes;
    fill.width = lrz.pitch_bytes / 2u;
    fill.height = lrz.height_blocks;
    fill.format = A7xxFormat::Fmt16Uint;
    fill.ifmt = A2dIfmt::Int16;
    fill.ifmt_type = A2dOutputIfmtType::Uint;
    fill.swap = ColorSwap::Wzyx;
    fill.tile_mode = TileMode::Linear;
    fill.ccu_is_dirty = ccu_is_dirty;
    fill.clear_rgba[0] = u16_val;
    fill.clear_rgba[1] = 0u;
    fill.clear_rgba[2] = 0u;
    fill.clear_rgba[3] = 0u;
    if (!A750Context::emit_a2d_solid_fill(s, fill)) return false;
    if (has_fc_bo) {
        // Dirty fc1 (first 1024 B of A7XX fd_lrzfc_layout) so stale 0 fast-clear bits never
        // mislead subsequent passes (Mesa Turnip tu_lrz.cc:616 / tu6_dirty_lrz_fc).
        A2dSolidFillDesc fc_fill{};
        fc_fill.dst_iova = lrz.fast_clear_gpu_va;
        fc_fill.pitch_bytes = 1024u;
        fc_fill.width = 256u;
        fc_fill.height = 1u;
        fc_fill.format = A7xxFormat::Fmt32Uint;
        fc_fill.ifmt = A2dIfmt::Int32;
        fc_fill.ifmt_type = A2dOutputIfmtType::Uint;
        fc_fill.swap = ColorSwap::Wzyx;
        fc_fill.tile_mode = TileMode::Linear;
        fc_fill.ccu_is_dirty = true;
        fc_fill.clear_rgba[0] = 0xffffffffu;
        fc_fill.clear_rgba[1] = 0u;
        fc_fill.clear_rgba[2] = 0u;
        fc_fill.clear_rgba[3] = 0u;
        if (!A750Context::emit_a2d_solid_fill(s, fc_fill)) return false;
    }
    // Invalidate GRAS LRZ cache after A2D DRAM clear so binning reads fresh cleared tiles.
    return s.emit_event_write7(A7xxEvent::LrzCacheInvalidate) && s.emit_wait_for_idle();
}

bool A750GraphicsEncoder::emit_begin_vsc_binning(Pm4Stream& s,
                                                 const RenderPassTargetDesc& pass,
                                                 const gmem::GmemPlan& plan,
                                                 const VscBinningBuffers& vsc) noexcept {
    if (!plan.valid || !plan.uses_gmem || vsc.draw_stream_iova == 0u ||
        vsc.prim_stream_iova == 0u || vsc.size_iova == 0u || vsc.num_pipes == 0u) {
        return false;
    }
    const bool cb = pass.concurrent_binning;
    if (cb) {
        // A750 BV/BR concurrent binning (matching Mesa Turnip tu_cmd_buffer.cc):
        // Switch directly to BV (cb_dis=false) and wait via PIPE_BV_WAIT_FOR_BR so BV never
        // overwrites an in-flight VSC slot still being read by BR, without stalling on SYNC_THREADS.
        if (!s.emit_thread_control(CpThread::Bv, false, false)) return false;
        if (!s.emit_bv_br_count_ops(PipeCountOp::BvWaitForBr)) return false;
    } else {
        // A750 VSC sequential mode: synchronize BR/BV and disable concurrent binning before VSC pass.
        if (!s.emit_thread_control(CpThread::Br, true, true)) return false;
    }
    if (!s.emit_set_marker(RenderMode::RM6_BIN_VISIBILITY)) return false;
    if (!s.emit_reg(regs::kGrasScWindowScissorTl, xy_pack(0u, 0u))) return false;
    if (!s.emit_reg(regs::kGrasScWindowScissorBr, xy_pack(pass.width - 1u, pass.height - 1u))) {
        return false;
    }
    // A750 VSC Bug Fix #6: visibility override=1, CP_SET_MODE(0) so CP_SET_MARKER(RM6_BIN_VISIBILITY)
    // executes Group 1 BINNING (0x1) SDS draw-state (NOTE: CP_SET_MODE(1) executes ENABLE_MASK & 0x6
    // GMEM|SYSMEM and SKIPS BINNING=0x1 per adreno_pm4.xml!), WFI before BINNING_PASS mode.
    if (!s.emit_set_draw_state(0u, 0u, 0ull, 0u)) return false;
    if (!s.emit_set_visibility_override(1u)) return false;
    if (!s.emit_set_mode(0u)) return false;
    if (!s.emit_wait_for_idle()) return false;
    constexpr uint32_t kGmemVpcAttrSize = 0xc000u;
    constexpr uint32_t kGmemVpcAttrBase = a750::kGmemBytes - 6u * kGmemVpcAttrSize;
    if (!s.emit_reg(regs::kVpcAttrBufGmemSize, kGmemVpcAttrSize)) return false;
    if (!s.emit_reg(regs::kVpcAttrBufGmemBase, kGmemVpcAttrBase)) return false;
    if (!s.emit_reg(regs::kPcAttrBufGmemSize, kGmemVpcAttrSize)) return false;
    if (cb) {
        if (!emit_msaa_state_bv(s, std::max<uint8_t>(1u, pass.msaa_samples))) return false;
    } else {
        if (!emit_msaa_state(s, std::max<uint8_t>(1u, pass.msaa_samples))) return false;
    }
    if (!s.emit_reg(regs::kVfdRenderMode, 1u /* BINNING_PASS */)) return false;
    const bool lrz_active =
        pass.depth.active && pass.lrz.enabled && pass.lrz.buffer_gpu_va != 0ull &&
        (pass.lrz.buffer_gpu_va & 255ull) == 0ull &&
        pass.lrz.pitch_bytes >= 64u && (pass.lrz.pitch_bytes & 63u) == 0u &&
        (pass.lrz.pitch_bytes >> 6u) <= 255u;
    const uint32_t bin_cntl_vsc =
        ((plan.bin_w >> 5u) & 0x3fu) | (((plan.bin_h >> 4u) & 0x7fu) << 8u) |
        (1u << 18u) /* RENDER_MODE=BINNING_PASS */ |
        (lrz_active ? 0u : (1u << 21u) /* FORCE_LRZ_WRITE_DIS */);
    if (!cb) {
        if (!s.emit_reg(regs::kRbCntl, bin_cntl_vsc)) return false;
    }
    if (!s.emit_reg(regs::kGrasScBinCntl,
                    bin_cntl_vsc | (lrz_active ? 0u : (1u << 27u) /* FORCE_LRZ_DIS */))) {
        return false;
    }
    if (lrz_active) {
        const uint32_t lrz_pitch_reg = encode_lrz_buffer_pitch(pass.lrz);
        const uint32_t lrz_cb_cntl = encode_lrz_cb_cntl(pass.lrz, cb);
        const uint32_t lrz_dir = pass.lrz.direction_greater ? 2u /* GE */ : 1u /* LE */;
        const uint32_t lrz_zfunc = static_cast<uint32_t>(
            pass.lrz.direction_greater ? CompareFunc::GreaterEqual : CompareFunc::LessEqual);
        // A7XX GRAS_LRZ_CNTL (0x8100, a6xx.xml:2010-2041):
        // - ENABLE(0), LRZ_WRITE(1), GREATER(2), Z_WRITE_ENABLE(4), DIR[7:6], DIR_WRITE(8),
        //   Z_FUNC[13:11] (REQUIRED on A7XX — 0 encodes FUNC_NEVER!).
        // - Bits 3 (FC_ENABLE) and 9 (DISABLE_ON_WRONG_DIR) are A6XX-only; on A7XX they live in
        //   GRAS_LRZ_CNTL2 (0x810b): bit 0 = DISABLE_ON_WRONG_DIR, bit 1 = FC_ENABLE.
        const uint32_t lrz_cntl =
            (1u << 0u) /* ENABLE */ |
            (pass.lrz.enable_write_in_binning ? (1u << 1u) : 0u) /* LRZ_WRITE */ |
            (pass.lrz.direction_greater ? (1u << 2u) : 0u) /* GREATER */ |
            (1u << 4u) /* Z_WRITE_ENABLE */ |
            (lrz_dir << 6u) /* DIR */ |
            (pass.lrz.enable_write_in_binning ? (1u << 8u) : 0u) /* DIR_WRITE */ |
            ((lrz_zfunc & 0x7u) << 11u) /* Z_FUNC (A7XX-) */;
        const bool fc_on = pass.lrz.fc_enable && pass.lrz.fast_clear_gpu_va != 0ull &&
                           (pass.lrz.fast_clear_gpu_va & 63ull) == 0ull;
        const uint32_t lrz_cntl2 =
            (1u << 0u) /* DISABLE_ON_WRONG_DIR */ |
            (fc_on ? (1u << 1u) : 0u) /* FC_ENABLE */;
        const uint32_t lrz_depth_fmt =
            (pass.depth.format == gmem::PixelFormat::Depth16Unorm) ? 1u /* DEPTH6_16 */ : 4u /* DEPTH6_32 */;
        uint32_t rt0_lrz_fmt = 0u;
        if (pass.colors[0].active) {
            A7xxFormat rt0_fmt = A7xxFormat::Fmt8888Unorm;
            ColorSwap dummy_sw = ColorSwap::Wzyx;
            if (map_render_target_format(pass.colors[0].format, &rt0_fmt, &dummy_sw)) {
                rt0_lrz_fmt = static_cast<uint32_t>(rt0_fmt) & 0xffu;
            }
        }
        if (!s.emit_reg64(regs::kGrasLrzBufferBaseLo, pass.lrz.buffer_gpu_va)) return false;
        if (!s.emit_reg(regs::kGrasLrzBufferPitch, lrz_pitch_reg)) return false;
        if (!s.emit_reg64(regs::kGrasLrzFastClearBufferBaseLo, pass.lrz.fast_clear_gpu_va)) return false;
        // A7XX GRAS_LRZ_VIEW_INFO (0x810a, a6xx.xml): BASE_LAYER[10:0]=0, LAYER_COUNT[26:16]=1.
        // Matches the value initialized into `lrz_fc_bo` by hardware `LRZ_CLEAR` (0x25)!
        if (!s.emit_reg(regs::kGrasLrzDepthView, 1u << 16u)) return false;
        if (!s.emit_reg(regs::kGrasLrzDepthBufferInfo, lrz_depth_fmt)) return false;
        if (!s.emit_reg(regs::kGrasLrzMrtBufferInfo0, rt0_lrz_fmt)) return false;
        if (!s.emit_reg(regs::kGrasLrzCbCntl, lrz_cb_cntl)) return false;
        if (!pass.lrz.reused_from_prev) {
            // v84 (matching Mesa Turnip tu_lrz_tiling_begin tu_lrz.cc:637-677 & 581-596):
            // Execute A7XX LRZ_CLEAR directly on BV before binning draws so dir_track,
            // gras_lrz_depth_view, depth_clear_val, and FC RAM (when fc_enable=1) are cleanly
            // initialized in BV's LRZ cache without needing a BR fast-clear pass.
            const float cd = std::clamp(pass.lrz.clear_depth, 0.0f, 1.0f);
            uint32_t cd_bits = 0u;
            std::memcpy(&cd_bits, &cd, sizeof(cd_bits));
            if (!s.emit_reg(regs::kGrasLrzDepthClear, cd_bits)) return false;
            if (!s.emit_reg(regs::kGrasLrzCntl, 1u /* ENABLE */)) return false;
            if (!s.emit_reg(regs::kGrasLrzCntl2,
                            1u /* DISABLE_ON_WRONG_DIR */ | (fc_on ? (1u << 1u) : 0u))) {
                return false;
            }
            if (!s.emit_event_write7(A7xxEvent::LrzClear)) return false;
            if (!s.emit_event_write7(A7xxEvent::LrzCacheFlush)) return false;
            if (!s.emit_wait_for_idle()) return false;
            if (!s.emit_event_write7(A7xxEvent::LrzCacheInvalidate)) return false;
        }
        if (!s.emit_reg(regs::kGrasLrzCntl, lrz_cntl)) return false;
        if (!s.emit_reg(regs::kGrasLrzCntl2, lrz_cntl2)) return false;
        if (!cb && !s.emit_reg(regs::kRbLrzCntl, 1u /* ENABLE */)) return false;
    } else {
        if (!s.emit_reg(regs::kGrasLrzDepthBufferInfo, 0u)) return false;
        if (!s.emit_reg(regs::kGrasLrzCbCntl, 0u)) return false;
        if (!s.emit_reg(regs::kGrasLrzCntl, 0u)) return false;
        if (!s.emit_reg(regs::kGrasLrzCntl2, 0u)) return false;
        if (!cb && !s.emit_reg(regs::kRbLrzCntl, 0u)) return false;
    }
    // A7XX VSC binning pass runs VS-only geometry binning:
    // - On BV (`cb == true`), emit ZERO RB_*, ZERO SP_PS_*, ZERO SP_RENDER_CNTL, ZERO TPL1_*!
    // - On sequential BR (`cb == false`), disable FS/RB/Depth/Stencil stages once before start.
    if (!cb && !s.emit_reg(regs::kRbRenderCntl, 1u << 7u /* FS_DISABLE */)) return false;
    if (!s.emit_reg(regs::kGrasSuRenderCntl, 1u << 7u /* FS_DISABLE */)) return false;
    if (!cb && !s.emit_reg(regs::kSpRenderCntl, 1u << 0u /* FS_DISABLE */)) return false;
    if (!cb) {
        if (!s.emit_reg(regs::kSpPsCntl0, 0u)) return false;
        if (!s.emit_reg(regs::kSpPsCntl1, (1u << 8u) /* DEFER_WAVE_ALLOC_DIS */ |
                                              (1u << 9u) /* EVICT_BUF_MODE=1 */)) {
            return false;
        }
        if (!s.emit_reg(regs::kPcPsCntl, 0u)) return false;
        if (!s.emit_reg(regs::kSpPsWaveCntl, 0u)) return false;
        if (!s.emit_reg(regs::kSpPsInstrSize, 0u)) return false;
        if (!s.emit_reg(regs::kSpPsTsize, 0u)) return false;
        if (!s.emit_reg(regs::kSpPsConfig, 0u)) return false;
        if (!s.emit_reg(regs::kSpPsConstConfig, 0u)) return false;
        const uint32_t unused_prog_ids[4] = {0xfcfcfcfcu, 0xfcfcfcfcu, 0xfcfcfcfcu, 0xfcfcu};
        if (!s.emit_regs(regs::kSpRegProgId0, unused_prog_ids, 4u)) return false;
        if (!s.emit_reg(regs::kSpPsInitialTexLoadCntl, (1u << 3u) | (0x1ffu << 6u) | (0x1ffu << 16u))) {
            return false;
        }
        if (!s.emit_reg(regs::kSpPsMrtCntl, 0u)) return false;
        if (!s.emit_reg(regs::kRbPsMrtCntl, 0u)) return false;
        if (!s.emit_reg(regs::kSpPsOutputMask, 0u)) return false;
        if (!s.emit_reg(regs::kRbPsOutputMask, 0u)) return false;
        if (!s.emit_reg(regs::kSpPsOutputCntl, (0xfcu << 8u) | (0xfcu << 16u) | (0xfcu << 24u))) {
            return false;
        }
        if (!s.emit_reg(regs::kRbPsOutputCntl, 0u)) return false;
        if (!s.emit_reg(regs::kRbPsInputCntl, 0u)) return false;
        if (!s.emit_reg(regs::kRbInterpCntl, 0u)) return false;
        if (!s.emit_reg(regs::kRbPsSamplefreqCntl, 0u)) return false;
        if (!s.emit_reg(regs::kSpBlendCntl, 0u)) return false;
        if (!s.emit_reg(regs::kRbBlendCntl, 0xffffu << 16u)) return false;
        if (!s.emit_reg(regs::kSpSrgbCntl, 0u)) return false;
        if (!s.emit_reg(regs::kRbSrgbCntl, 0u)) return false;
    }
    if (!s.emit_reg(regs::kGrasClInterpCntl, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzPsSamplefreqCntl, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzPsInputCntl, 0u)) return false;
    if (lrz_active) {
        const uint32_t depth_fmt =
            (pass.depth.format == gmem::PixelFormat::Depth16Unorm) ? 1u /* DEPTH6_16 */ : 4u /* DEPTH6_32 */;
        const uint32_t lrz_cmp =
            static_cast<uint32_t>(pass.lrz.direction_greater ? CompareFunc::GreaterEqual
                                                             : CompareFunc::LessEqual);
        const uint32_t rb_dc = 1u | 2u | ((lrz_cmp & 0x7u) << 2u) | (1u << 5u) | (1u << 6u);
        if (!s.emit_reg(regs::kGrasSuDepthBufferInfo, depth_fmt)) return false;
        if (!s.emit_reg(regs::kGrasSuDepthPlaneCntl, 0u /* EARLY_Z */)) return false;
        if (!cb && !s.emit_reg(regs::kRbDepthPlaneCntl, 0u /* EARLY_Z */)) return false;
        if (!cb && !s.emit_reg(regs::kRbDepthCntl, rb_dc)) return false;
        if (!s.emit_reg(regs::kGrasSuDepthCntl, 1u)) return false;
    } else {
        if (!cb && !s.emit_reg(regs::kRbDepthCntl, 0u)) return false;
        if (!s.emit_reg(regs::kGrasSuDepthCntl, 0u)) return false;
    }
    if (!cb && !s.emit_reg(regs::kRbStencilCntl, 0u)) return false;
    if (!s.emit_reg(regs::kGrasSuStencilCntl, 0u)) return false;
    // v85 (P0): On PIPE_BV (`cb == true`), write ONLY VS_STATE (bit 0) so we never clear
    // FS_STATE/CS_STATE/UAV/CS_BINDLESS in HLSQ while PIPE_BR is actively loading Pass N-1 SDS!
    // (VS bindless draws emit their own GFX_BINDLESS [24:17] SP_UPDATE_CNTL inside the IB2.)
    if (!s.emit_reg(regs::kSpUpdateCntl, cb ? 0x00000001u : 0x01fffeffu)) return false;
    if (!s.emit_reg(regs::kVscBinSize,
                    ((plan.bin_w >> 5u) & 0xffu) | (((plan.bin_h >> 4u) & 0x1ffu) << 8u))) {
        return false;
    }
    // A750 VSC Bug Fix #2: VSC_EXPANDED_BIN_CNTL (`0x0c06`) = (NX << 1) | (NY << 11).
    if (!s.emit_reg(regs::kVscExpandedBinCntl,
                    ((plan.num_bins_x & 0x3ffu) << 1u) | ((plan.num_bins_y & 0x3ffu) << 11u))) {
        return false;
    }
    // A750 VSC Bug Fix #3: initialize A7XX VSC_UNKNOWN_0D08 (`0x0d08`) = 0.
    if (!s.emit_reg(regs::kVscUnknown0D08, 0u)) return false;

    const uint32_t pipes_x = (plan.num_bins_x + vsc.pipe_w - 1u) / std::max(1u, vsc.pipe_w);
    for (uint32_t p = 0u; p < a750::kNumVscPipes; ++p) {
        uint32_t cfg = 0u;
        if (p < vsc.num_pipes) {
            const uint32_t px = (p % std::max(1u, pipes_x)) * vsc.pipe_w;
            const uint32_t py = (p / std::max(1u, pipes_x)) * vsc.pipe_h;
            const uint32_t pw = std::min(vsc.pipe_w, plan.num_bins_x > px ? (plan.num_bins_x - px) : 0u);
            const uint32_t ph = std::min(vsc.pipe_h, plan.num_bins_y > py ? (plan.num_bins_y - py) : 0u);
            cfg = (px & 0x3ffu) | ((py & 0x3ffu) << 10u) |
                  ((pw & 0x3fu) << 20u) | ((ph & 0x3fu) << 26u);
        }
        if (!s.emit_reg(static_cast<uint16_t>(regs::kVscPipeConfigBase + p), cfg)) return false;
    }
    // A750 VSC Bug Fix #4: program VSC stream/size bases via CP_SET_PSEUDO_REG (0x56)
    // IDs 8 (DRAW_BASE), 9 (SIZE_BASE), 10 (PRIM_BASE), plus A7XX IDs 11/12 (UNK_STRM).
    // In concurrent binning mode (`cb`), this executes on BV's private SQE pseudo-regs so BR's
    // live Pass N-1 pseudo-regs remain undisturbed; BR programs its own copy in emit_end_vsc_binning!
    {
        const uint32_t pseudo_ids[5] = {8u, 9u, 10u, 11u, 12u};
        const uint64_t pseudo_addrs[5] = {
            vsc.draw_stream_iova,
            vsc.size_iova,
            vsc.prim_stream_iova,
            vsc.unk_strm_iova,
            vsc.unk_strm_iova,
        };
        const uint32_t pseudo_cnt = (vsc.unk_strm_iova != 0ull) ? 5u : 3u;
        if (!s.emit_set_pseudo_reg(pseudo_ids, pseudo_addrs, pseudo_cnt)) return false;
    }

    // A750 VSC Bug Fix #5: VSC_PIPE_DATA_*_LENGTH = stride - 0x40 (64B overflow safety margin).
    const uint32_t prim_limit =
        (vsc.prim_stream_stride > 0x40u) ? (vsc.prim_stream_stride - 0x40u) : vsc.prim_stream_stride;
    const uint32_t draw_limit =
        (vsc.draw_stream_stride > 0x40u) ? (vsc.draw_stream_stride - 0x40u) : vsc.draw_stream_stride;
    if (!s.emit_reg(regs::kVscPipeDataPrimStride, vsc.prim_stream_stride)) return false;
    if (!s.emit_reg(regs::kVscPipeDataPrimLength, prim_limit)) return false;
    if (!s.emit_reg(regs::kVscPipeDataDrawStride, vsc.draw_stream_stride)) return false;
    if (!s.emit_reg(regs::kVscPipeDataDrawLength, draw_limit)) return false;

    // A750 VSC Bug Fix #6: visibility override MUST be 1 during binning so draws are not culled;
    // RB/SP/TPL1 window offsets are BR-only (never write SP_WINDOW_OFFSET or TPL1_WINDOW_OFFSET on BV!).
    if (!s.emit_set_visibility_override(1u)) return false;
    if (!s.emit_skip_ib2_enable_global(0u)) return false;
    if (!s.emit_event_write7(A7xxEvent::VscBinningStart)) return false;
    if (!cb) {
        if (!s.emit_reg(regs::kRbWindowOffset, xy_pack(0u, 0u))) return false;
        if (!s.emit_reg(regs::kSpWindowOffset, xy_pack(0u, 0u))) return false;
        if (!s.emit_reg(regs::kTpl1WindowOffset, xy_pack(0u, 0u))) return false;
    }
    return true;
}

bool A750GraphicsEncoder::emit_end_vsc_binning(Pm4Stream& s,
                                               uint64_t vis_scratch_iova,
                                               bool concurrent_binning,
                                               bool had_shader_store,
                                               const VscBinningBuffers* vsc_for_br) noexcept {
    // Disarm SDS draw-state groups from binning pass before ending visibility capture.
    if (!s.emit_set_draw_state(0u, 0u, 0ull, 0u)) return false;
    if (concurrent_binning) {
        // A750 BV/BR Concurrent Binning end-of-BV -> start-of-BR handoff (Mesa Turnip exact):
        // 1. On BV: VSC_BINNING_END + LRZ_CACHE_FLUSH + UNCONDITIONAL CACHE_CLEAN + WFI
        //    (VSC_BINNING_END writes hardware VSC visibility streams into UCHE — skipping CacheClean
        //    re-triggers the v55/v85 Bin-0 CP deadlock rbbm_st=0x800005 cp_st=0x8001060e!),
        //    then CP_REG_TO_MEM(VSC_CHANNEL_VISIBILITY) ON BV + WAIT_MEM_WRITES + WAIT_FOR_ME,
        //    BV-only state restores (zero SP_RENDER_CNTL/RB/TPL1 writes on BV!), INC_BV_COUNT, and
        //    RM7_BIN_VISIBILITY_END (15).
        (void)had_shader_store;
        if (!s.emit_event_write7(A7xxEvent::VscBinningEnd)) return false;
        if (!s.emit_event_write7(A7xxEvent::LrzCacheFlush)) return false;
        if (!s.emit_event_write7(A7xxEvent::CacheClean)) return false;
        if (!s.emit_wait_for_idle()) return false;
        if (vis_scratch_iova != 0ull) {
            if (!s.emit_reg_to_mem(regs::kVscChannelVisibilityBase, vis_scratch_iova, 32u)) {
                return false;
            }
        }
        if (!s.emit_wait_mem_writes()) return false;
        if (!s.emit_wait_for_me()) return false;
        if (!s.emit_set_visibility_override(0u)) return false;
        if (!s.emit_set_mode(0u)) return false;
        if (!s.emit_reg(regs::kVfdRenderMode, 0u /* RENDERING_PASS */)) return false;
        if (!s.emit_reg(regs::kGrasScBinCntl,
                        (1u << 21u) | (1u << 27u) /* RENDER_MODE=0 | FORCE_LRZ_DIS */)) {
            return false;
        }
        if (!s.emit_reg(regs::kGrasSuRenderCntl, 0u)) return false;
        if (!s.emit_reg(regs::kGrasLrzCntl, 0u)) return false;
        if (!s.emit_reg(regs::kGrasLrzCntl2, 0u)) return false;
        if (!s.emit_reg(regs::kGrasLrzDepthBufferInfo, 0u)) return false;
        if (!s.emit_event_write7_flags(A7xxEvent::DummyEvent, kEventIncBvCount)) return false;
        if (!s.emit_set_marker(RenderMode::RM7_BIN_VISIBILITY_END)) return false;

        // 2. Switch to BR (sync=false, cb_dis=false): wait via PIPE_BR_WAIT_FOR_BV, program BR's
        //    own CP_SET_PSEUDO_REG (IDs 8..12) for this pass's VSC slot, invalidate BR UCHE,
        //    load VSC_CHANNEL_VISIBILITY into BR's OC scratch RAM, and restore BR-only regs.
        if (!s.emit_thread_control(CpThread::Br, false, false)) return false;
        if (!s.emit_bv_br_count_ops(PipeCountOp::BrWaitForBv)) return false;
        if (vsc_for_br && vsc_for_br->draw_stream_iova != 0ull &&
            vsc_for_br->size_iova != 0ull && vsc_for_br->prim_stream_iova != 0ull) {
            const uint32_t pseudo_ids[5] = {8u, 9u, 10u, 11u, 12u};
            const uint64_t pseudo_addrs[5] = {
                vsc_for_br->draw_stream_iova,
                vsc_for_br->size_iova,
                vsc_for_br->prim_stream_iova,
                vsc_for_br->unk_strm_iova,
                vsc_for_br->unk_strm_iova,
            };
            const uint32_t pseudo_cnt = (vsc_for_br->unk_strm_iova != 0ull) ? 5u : 3u;
            if (!s.emit_set_pseudo_reg(pseudo_ids, pseudo_addrs, pseudo_cnt)) return false;
        }
        if (!s.emit_event_write7(A7xxEvent::CacheInvalidate7)) return false;
        if (!s.emit_wait_for_idle()) return false;
        if (!s.emit_wait_for_me()) return false;
        if (vis_scratch_iova != 0ull) {
            if (!s.emit_mem_to_scratch_mem(32u, 0u, vis_scratch_iova)) return false;
            if (!s.emit_wait_for_me()) return false;
        }
        if (!s.emit_set_visibility_override(0u)) return false;
        if (!s.emit_set_mode(0u)) return false;
        if (!s.emit_reg(regs::kVfdRenderMode, 0u /* RENDERING_PASS */)) return false;
        if (!s.emit_reg(regs::kRbCntl, 1u << 21u /* RENDER_MODE=0 | FORCE_LRZ_WRITE_DIS */)) {
            return false;
        }
        if (!s.emit_reg(regs::kGrasScBinCntl,
                        (1u << 21u) | (1u << 27u) /* RENDER_MODE=0 | FORCE_LRZ_DIS */)) {
            return false;
        }
        if (!s.emit_reg(regs::kRbRenderCntl, 0u)) return false;
        if (!s.emit_reg(regs::kGrasSuRenderCntl, 0u)) return false;
        if (!s.emit_reg(regs::kSpRenderCntl, 0u)) return false;
        if (!s.emit_reg(regs::kGrasLrzCntl, 0u)) return false;
        if (!s.emit_reg(regs::kGrasLrzCntl2, 0u)) return false;
        if (!s.emit_reg(regs::kGrasLrzDepthBufferInfo, 0u)) return false;
        if (!s.emit_reg(regs::kRbLrzCntl, 0u)) return false;
        return true;
    }

    // Sequential BR-only VSC path:
    // A750 VSC Bug Fix #7: VSC_BINNING_END (0x2d) + CacheClean (0x31) + WFI + WAIT_MEM_WRITES
    // + CacheInvalidate7 (0x33) + CP_WAIT_FOR_ME, optional VSC_CHANNEL_VISIBILITY[0..31] -> scratch
    // mem capture, then restore render state.
    if (!s.emit_event_write7(A7xxEvent::VscBinningEnd)) return false;
    if (!s.emit_event_write7(A7xxEvent::LrzCacheFlush)) return false;
    if (!s.emit_event_write7(A7xxEvent::CacheClean)) return false;
    if (!s.emit_wait_for_idle()) return false;
    if (!s.emit_wait_mem_writes()) return false;
    if (!s.emit_event_write7(A7xxEvent::CacheInvalidate7)) return false;
    if (!s.emit_wait_for_idle()) return false;
    if (!s.emit_wait_for_me()) return false;
    if (vis_scratch_iova != 0ull) {
        if (!s.emit_reg_to_mem(regs::kVscChannelVisibilityBase, vis_scratch_iova, 32u)) {
            return false;
        }
        if (!s.emit_wait_mem_writes()) return false;
        if (!s.emit_wait_for_me()) return false;
        if (!s.emit_mem_to_scratch_mem(32u, 0u, vis_scratch_iova)) return false;
        // Wait for ME to finish populating CP scratch RAM before Bin 0's CP_REG_TEST reads it.
        if (!s.emit_wait_for_me()) return false;
    }
    if (!s.emit_set_visibility_override(0u)) return false;
    if (!s.emit_set_mode(0u)) return false;
    if (!s.emit_reg(regs::kVfdRenderMode, 0u /* RENDERING_PASS */)) return false;
    if (!s.emit_reg(regs::kRbCntl, 1u << 21u /* RENDER_MODE=0 | FORCE_LRZ_WRITE_DIS */)) {
        return false;
    }
    if (!s.emit_reg(regs::kGrasScBinCntl,
                    (1u << 21u) | (1u << 27u) /* RENDER_MODE=0 | FORCE_LRZ_DIS */)) {
        return false;
    }
    if (!s.emit_reg(regs::kRbRenderCntl, 0u)) return false;
    if (!s.emit_reg(regs::kGrasSuRenderCntl, 0u)) return false;
    if (!s.emit_reg(regs::kSpRenderCntl, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzCntl, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzCntl2, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzDepthBufferInfo, 0u)) return false;
    if (!s.emit_reg(regs::kRbLrzCntl, 0u)) return false;
    return true;
}

bool A750GraphicsEncoder::emit_vsc_skip_empty_bin_begin(Pm4Stream& s,
                                                        uint32_t pipe,
                                                        uint32_t slot,
                                                        uint32_t body_dwords) noexcept {
    // A750 VSC Bug Fix #9: predicate bin body execution on VSC_CHANNEL_VISIBILITY scratch bit.
    if (pipe >= a750::kNumVscPipes || slot >= 32u) return false;
    return s.emit_reg_test_scratch(pipe, slot, 0u) &&
           s.emit_cond_reg_exec_pred(0u, body_dwords);
}

bool A750GraphicsEncoder::emit_begin_render_pass_gmem(Pm4Stream& s,
                                                      const RenderPassTargetDesc& pass,
                                                      const gmem::GmemPlan& plan,
                                                      bool use_vsc_visibility,
                                                      bool skip_entry_ccu_drain) noexcept {
    if (!plan.valid || !plan.uses_gmem || plan.bin_w == 0 || plan.bin_h == 0) return false;

    // Drain & invalidate any prior Sysmem CCU state BEFORE reprogramming RB_CCU_CACHE_CNTL.
    // Skip when the immediately preceding pass in this CB already ended with emit_end_render_pass_gmem()
    // (which flushed, WFI'd, and invalidated both color and depth CCU caches).
    if (!skip_entry_ccu_drain) {
        if (!s.emit_event_write7(A7xxEvent::CcuFlushColor)) return false;
        if (!s.emit_event_write7(A7xxEvent::CcuFlushDepth)) return false;
        if (!s.emit_wait_for_idle()) return false;
        if (!s.emit_event_write7(A7xxEvent::CcuInvalidateColor)) return false;
        if (!s.emit_event_write7(A7xxEvent::CcuInvalidateDepth)) return false;
    }

    // FD750 (a7xx_gen3) GMEM cache layout (3 MiB GMEM, 6 CCUs):
    //   VPC attr buf:   6 * 0xc000 = 0x48000 at 0x2b8000..0x300000
    //   CCU color cache (EIGHTH = 3):  0xc000  at plan.ccu_color_offset (0x2ac000, HI bit 2 = 1)
    //   CCU depth cache (QUARTER = 2): 0x60000 at plan.ccu_depth_offset (0x24c000, HI bit 0 = 1)
    constexpr uint32_t kGmemVpcAttrSize = 0xc000u;
    constexpr uint32_t kGmemVpcAttrBase = a750::kGmemBytes - 6u * kGmemVpcAttrSize; // 0x2b8000
    const uint32_t color_off_4k = (plan.ccu_color_offset >> 12u) & 0x1ffu;
    const uint32_t color_off_hi = (plan.ccu_color_offset >> 21u) & 0x1u;
    const uint32_t depth_off_4k = (plan.ccu_depth_offset >> 12u) & 0x1ffu;
    const uint32_t depth_off_hi = (plan.ccu_depth_offset >> 21u) & 0x1u;
    const uint32_t ccu_cntl =
        (depth_off_hi << 0u) /* DEPTH_OFFSET_HI */ |
        (color_off_hi << 2u) /* COLOR_OFFSET_HI */ |
        (2u << 10u) /* DEPTH_CACHE_SIZE=QUARTER (0x60000) */ |
        (depth_off_4k << 12u) |
        (3u << 21u) /* COLOR_CACHE_SIZE=EIGHTH (0xc000) */ |
        (color_off_4k << 23u);
    if (!s.emit_reg(regs::kRbCcuCacheCntl, ccu_cntl)) return false;
    if (!s.emit_reg(regs::kVpcAttrBufGmemSize, kGmemVpcAttrSize)) return false;
    if (!s.emit_reg(regs::kVpcAttrBufGmemBase, kGmemVpcAttrBase)) return false;
    if (!s.emit_reg(regs::kPcAttrBufGmemSize, kGmemVpcAttrSize)) return false;
    if (!s.emit_reg(regs::kVfdRenderMode, 0u /* RENDERING_PASS */)) return false;

    // Keep SEQUENCED_THREAD_DISTRIBUTION (bit 8) = 0 (DIST_SCREEN_COORD); bit 8 = 1 forces DIST_ALL_TO_RB0!
    // Initialize SINGLE_PRIM_MODE = 0 (normal RB pipelining) at GMEM pass prologue so 3D unresolve
    // blits and non-fb_fetch draws never stall on FLUSH_PER_OVERLAP; ROG (1) and fb_fetch (3) are
    // scoped strictly per-pipeline/per-draw via emit_bind_pipeline_core (SDS Group 0) & draw flush!
    if (!s.emit_reg(regs::kGrasScCntl, 0x202u /* UNK9 | CCUSINGLECACHELINESIZE=2 */)) {
        return false;
    }
    if (!emit_msaa_state(s, std::max<uint8_t>(1u, pass.msaa_samples))) return false;

    const bool lrz_active =
        use_vsc_visibility && pass.depth.active && pass.lrz.enabled &&
        pass.lrz.buffer_gpu_va != 0ull && (pass.lrz.buffer_gpu_va & 255ull) == 0ull &&
        pass.lrz.pitch_bytes >= 64u && (pass.lrz.pitch_bytes & 63u) == 0u &&
        (pass.lrz.pitch_bytes >> 6u) <= 255u;
    // A7XX a6xx_bin_cntl (a6xx.xml:1787-1808): only allow EARLY_Z LRZ feedback (0x1 << 24)
    // when LRZ writes are permitted for this pass; otherwise set FORCE_LRZ_WRITE_DIS (bit 21) so
    // read-only LRZ passes and late-Z/blend/kill draws never corrupt LRZ feedback on BR.
    const uint32_t lrz_bin_bits =
        !lrz_active ? (1u << 21u) /* FORCE_LRZ_WRITE_DIS */
                    : (pass.lrz.enable_write_in_binning
                           ? (0x1u << 24u) /* LRZ_FEEDBACK_EARLY_Z */
                           : (1u << 21u) /* FORCE_LRZ_WRITE_DIS */);
    const uint32_t bin_cntl =
        ((plan.bin_w >> 5u) & 0x3fu) | (((plan.bin_h >> 4u) & 0x7fu) << 8u) | lrz_bin_bits;
    if (!s.emit_reg(regs::kRbCntl, bin_cntl)) return false;
    if (!s.emit_reg(regs::kGrasScBinCntl,
                    bin_cntl | (lrz_active ? 0u : (1u << 27u) /* FORCE_LRZ_DIS */))) {
        return false;
    }
    if (lrz_active) {
        // Invalidate GRAS LRZ cache before tile render reads VSC-populated LRZ tiles.
        if (!s.emit_event_write7(A7xxEvent::LrzCacheInvalidate)) return false;
        const uint32_t lrz_pitch_reg = encode_lrz_buffer_pitch(pass.lrz);
        const uint32_t lrz_cb_cntl = encode_lrz_cb_cntl(pass.lrz, pass.concurrent_binning);
        const uint32_t lrz_dir = pass.lrz.direction_greater ? 2u /* GE */ : 1u /* LE */;
        const uint32_t lrz_zfunc = static_cast<uint32_t>(
            pass.lrz.direction_greater ? CompareFunc::GreaterEqual : CompareFunc::LessEqual);
        // A7XX GRAS_LRZ_CNTL: read-only LRZ test during VSC GMEM tile render (LRZ_WRITE=0, DIR_WRITE=0);
        // RB_CNTL.LRZ_FEEDBACK_ZMODE_MASK=EARLY_Z refines LRZ only when enable_write_in_binning is true.
        const uint32_t lrz_cntl =
            (1u << 0u) /* ENABLE */ |
            (pass.lrz.direction_greater ? (1u << 2u) : 0u) /* GREATER */ |
            (1u << 4u) /* Z_WRITE_ENABLE */ |
            (lrz_dir << 6u) /* DIR */ |
            ((lrz_zfunc & 0x7u) << 11u) /* Z_FUNC (A7XX-) */;
        const bool fc_on = pass.lrz.fc_enable && pass.lrz.fast_clear_gpu_va != 0ull &&
                           (pass.lrz.fast_clear_gpu_va & 63ull) == 0ull;
        const uint32_t lrz_cntl2 =
            (1u << 0u) /* DISABLE_ON_WRONG_DIR */ |
            (fc_on ? (1u << 1u) : 0u) /* FC_ENABLE */;
        const uint32_t lrz_depth_fmt =
            (pass.depth.format == gmem::PixelFormat::Depth16Unorm) ? 1u /* DEPTH6_16 */ : 4u /* DEPTH6_32 */;
        uint32_t rt0_lrz_fmt = 0u;
        if (pass.colors[0].active) {
            A7xxFormat rt0_fmt = A7xxFormat::Fmt8888Unorm;
            ColorSwap dummy_sw = ColorSwap::Wzyx;
            if (map_render_target_format(pass.colors[0].format, &rt0_fmt, &dummy_sw)) {
                rt0_lrz_fmt = static_cast<uint32_t>(rt0_fmt) & 0xffu;
            }
        }
        const float cd = std::clamp(pass.lrz.clear_depth, 0.0f, 1.0f);
        uint32_t cd_bits = 0u;
        std::memcpy(&cd_bits, &cd, sizeof(cd_bits));
        if (!s.emit_reg64(regs::kGrasLrzBufferBaseLo, pass.lrz.buffer_gpu_va)) return false;
        if (!s.emit_reg(regs::kGrasLrzBufferPitch, lrz_pitch_reg)) return false;
        if (!s.emit_reg64(regs::kGrasLrzFastClearBufferBaseLo, pass.lrz.fast_clear_gpu_va)) return false;
        if (!s.emit_reg(regs::kGrasLrzDepthView, 1u << 16u)) return false;
        // Work around A7XX HW errata (tu_lrz.cc:831-843): BR must also carry GRAS_LRZ_DEPTH_CLEAR.
        if (!s.emit_reg(regs::kGrasLrzDepthClear, cd_bits)) return false;
        if (!s.emit_reg(regs::kGrasLrzDepthBufferInfo, lrz_depth_fmt)) return false;
        if (!s.emit_reg(regs::kGrasLrzMrtBufferInfo0, rt0_lrz_fmt)) return false;
        if (!s.emit_reg(regs::kGrasLrzCbCntl, lrz_cb_cntl)) return false;
        if (!s.emit_reg(regs::kGrasLrzCntl, lrz_cntl)) return false;
        if (!s.emit_reg(regs::kGrasLrzCntl2, lrz_cntl2)) return false;
        if (!s.emit_reg(regs::kRbLrzCntl, 1u /* ENABLE */)) return false;
    } else {
        if (!s.emit_reg(regs::kGrasLrzDepthBufferInfo, 0u)) return false;
        if (!s.emit_reg(regs::kGrasLrzCbCntl, 0u)) return false;
        if (!s.emit_reg(regs::kGrasLrzCntl, 0u)) return false;
        if (!s.emit_reg(regs::kGrasLrzCntl2, 0u)) return false;
        if (!s.emit_reg(regs::kRbLrzCntl, 0u)) return false;
    }
    if (!s.emit_reg(regs::kRbBufferCntl, 0u /* All attachments reside in on-chip GMEM */)) {
        return false;
    }
    if (!s.emit_reg(regs::kRbClearTarget, 1u /* CLEAR_MODE_GMEM */)) return false;
    const uint32_t gmem_arr_max =
        (pass.render_target_array_length > 1u)
            ? std::min<uint32_t>(2047u, pass.render_target_array_length - 1u)
            : 0u;
    if (!s.emit_reg(regs::kGrasClArraySize, gmem_arr_max)) return false;
    if (!s.emit_reg(regs::kRbRenderCntl, 0u)) return false;
    if (!s.emit_reg(regs::kGrasSuRenderCntl, 0u)) return false;
    if (!s.emit_reg(regs::kSpRenderCntl, 0u)) return false;
    // Program non-context PC_DRAWCALL_CNTL_OVERRIDE (0x9e1c) and RB_CCU_CNTL (0x8e07) ONCE for
    // the entire GMEM render pass after GPU is idle (when skip_entry_ccu_drain==true, the prior
    // emit_end_render_pass_gmem already drained GPU idle with WFI).
    const uint32_t ccu_cntl_val =
        (pass.disable_gmem_fast_clear ? 1u /* GMEM_FAST_CLEAR_DISABLE */ : 0u) |
        (pass.concurrent_resolve ? (1u << 2u) /* CONCURRENT_RESOLVE_MODE_1 */ : 0u);
    if (ccu_cntl_val != 0u) {
        // A7XX RB_CCU_CNTL (0x8e07, a6xx.xml:2856-2861):
        // bit 0 = GMEM_FAST_CLEAR_DISABLE (must be 1 when TPL1/UCHE reads GMEM via fb_fetch/tile),
        // bits [3:2] = CONCURRENT_RESOLVE_MODE (1 = CONCURRENT_RESOLVE_MODE_1).
        if (!s.emit_reg(regs::kRbCcuCntl, ccu_cntl_val)) return false;
    }
    if (!s.emit_set_visibility_override(use_vsc_visibility ? 0u : 1u)) return false;
    if (!s.emit_skip_ib2_enable_global(0u)) return false;
    if (!s.emit_skip_ib2_enable_local(0u)) return false;
    if (!s.emit_set_mode(0u)) return false;
    return true;
}

bool A750GraphicsEncoder::emit_gmem_tile_bind_vsc(Pm4Stream& s,
                                                  const gmem::GmemPlan& plan,
                                                  uint32_t bin_x,
                                                  uint32_t bin_y,
                                                  const VscBinningBuffers& vsc,
                                                  bool skip_leading_wfi) noexcept {
    if (!plan.valid || bin_x >= plan.num_bins_x || bin_y >= plan.num_bins_y ||
        vsc.draw_stream_iova == 0u || vsc.num_pipes == 0u) {
        return false;
    }
    const uint32_t pipe_w = std::max(1u, vsc.pipe_w);
    const uint32_t pipe_h = std::max(1u, vsc.pipe_h);
    const uint32_t pipes_x = (plan.num_bins_x + pipe_w - 1u) / pipe_w;
    const uint32_t pipe_x0 = (bin_x / pipe_w) * pipe_w;
    const uint32_t pipe_y0 = (bin_y / pipe_h) * pipe_h;
    const uint32_t pipe_idx = (bin_y / pipe_h) * std::max(1u, pipes_x) + (bin_x / pipe_w);
    const uint32_t actual_pw = std::min(pipe_w, plan.num_bins_x - pipe_x0);
    const uint32_t actual_ph = std::min(pipe_h, plan.num_bins_y - pipe_y0);
    const uint32_t local_bx = bin_x % pipe_w;
    const uint32_t local_by = bin_y % pipe_h;
    const uint32_t slot = local_by * actual_pw + local_bx;
    const uint32_t vsc_size = actual_pw * actual_ph;
    if (pipe_idx >= vsc.num_pipes) return true;
    // CP_SET_BIN_DATA5_OFFSET updates PC_VIS_STREAM_CNTL / PC_{P,D}VIS_STREAM_BIN_BASE via CP ME.
    // On A750 (matching Mesa Turnip tu6_emit_tile_select), a lightweight CP_WAIT_FOR_ME is
    // sufficient without a full-pipeline CP_WAIT_FOR_IDLE stall on every bin!
    if (!skip_leading_wfi) {
        if (!s.emit_wait_for_me()) return false;
    }
    if (!s.emit_set_mode(0u)) return false;
    const uint32_t abs_mask = 1u << (slot & 31u);
    const uint32_t draw_off = pipe_idx * vsc.draw_stream_stride;
    const uint32_t size_off = pipe_idx * 4u;
    const uint32_t prim_off = pipe_idx * vsc.prim_stream_stride;
    return s.emit_set_bin_data5_offset(vsc_size, slot, abs_mask, draw_off, size_off, prim_off);
}

bool A750GraphicsEncoder::emit_gmem_tile_pass_begin(Pm4Stream& s,
                                                    const RenderPassTargetDesc& pass,
                                                    const gmem::GmemPlan& plan,
                                                    uint32_t bin_x,
                                                    uint32_t bin_y,
                                                    const VscBinningBuffers* vsc,
                                                    bool emit_att_state) noexcept {
    if (!plan.valid || bin_x >= plan.num_bins_x || bin_y >= plan.num_bins_y) return false;

    const uint32_t x0 = bin_x * plan.bin_w;
    const uint32_t y0 = bin_y * plan.bin_h;
    const uint32_t x1 = std::min(pass.width, x0 + plan.bin_w) - 1u;
    const uint32_t y1 = std::min(pass.height, y0 + plan.bin_h) - 1u;

    // Always enter RM6_BIN_RENDER_START at the start of every bin (before Load/Clear + draws),
    // matching A750 BR-only sequential mode (where previous bin ended in RM6_BIN_RESOLVE).
    if (!s.emit_set_marker(RenderMode::RM6_BIN_RENDER_START)) return false;

    if (!s.emit_reg(regs::kRbWindowOffset, xy_pack(x0, y0))) return false;
    if (!s.emit_reg(regs::kSpWindowOffset, xy_pack(x0, y0))) return false;
    // Keep TPL1_WINDOW_OFFSET=0 because Fragment ColorFetch subtracts per-bin (bin_x0, bin_y0)
    // explicitly from ST6_UBO #15 before `isaml` against GMEM TILE6_2 descriptors.
    if (!s.emit_reg(regs::kTpl1WindowOffset, 0u)) return false;
    if (!s.emit_reg(regs::kGrasScWindowScissorTl, xy_pack(x0, y0))) return false;
    if (!s.emit_reg(regs::kGrasScWindowScissorBr, xy_pack(x1, y1))) return false;

    if (vsc && vsc->draw_stream_iova != 0u && vsc->num_pipes > 0u) {
        if (!emit_gmem_tile_bind_vsc(s, plan, bin_x, bin_y, *vsc)) return false;
    }

    // Program invariant RB MRT / Depth / Stencil GMEM descriptors ONCE on the first bin of the pass
    // (skipping ~135 redundant register writes on bins 1..N-1). Always refresh RB_PS_MRT_CNTL in
    // case the previous bin ended with a depth-only pipeline (`RB_PS_MRT_CNTL = 0`).
    uint32_t active_rt_end = 0u;
    uint32_t rt0_lrz_fmt = 0u;
    uint32_t total_load_clear_ops = 0u;
    for (uint32_t i = 0; i < gmem::kMaxColorAttachments; ++i) {
        const auto& rt = pass.colors[i];
        const auto& pa = plan.colors[i];
        const uint16_t mrt_base = static_cast<uint16_t>(regs::kRbMrtBase + i * 8u);
        if (!rt.active || !pa.active) {
            if (emit_att_state && !s.emit_reg(static_cast<uint16_t>(mrt_base + 2u), 0u)) return false;
            continue;
        }
        active_rt_end = i + 1u;
        if (emit_att_state) {
            bool ok = false;
            // On-chip GMEM color targets ALWAYS use TILE6_2 (TileMode::Tile2).
            const uint32_t gmem_buf_info = encode_rb_mrt_buf_info(rt.format, rt.srgb, TileMode::Tile2, &ok);
            if (!ok) return false;
            A7xxFormat hw_fmt = A7xxFormat::Fmt8888Unorm;
            ColorSwap swap = ColorSwap::Wzyx;
            if (!map_render_target_format(rt.format, &hw_fmt, &swap)) return false;
            if (i == 0u) rt0_lrz_fmt = static_cast<uint32_t>(hw_fmt) & 0xffu;

            if (!s.emit_reg(static_cast<uint16_t>(mrt_base + 2u), gmem_buf_info)) return false;
            const uint32_t gmem_pitch = plan.bin_w * pa.cpp * std::max<uint8_t>(1u, rt.samples);
            if (!s.emit_reg(static_cast<uint16_t>(mrt_base + 3u), (gmem_pitch >> 6u) & 0xffffu)) {
                return false;
            }
            const uint32_t gmem_layer_sz = (pa.gmem_layer_size != 0u) ? pa.gmem_layer_size : pa.gmem_size;
            if (!s.emit_reg(static_cast<uint16_t>(mrt_base + 4u), (gmem_layer_sz >> 6u) & 0x1fffffffu)) {
                return false;
            }
            // Preserve safe_zero_gpu_va from static_3d_init when Memoryless (rt.gpu_va == 0).
            if (rt.gpu_va != 0u) {
                if (!s.emit_reg64(static_cast<uint16_t>(mrt_base + 5u), rt.gpu_va)) return false;
            }
            if (!s.emit_reg(static_cast<uint16_t>(mrt_base + 7u), (pa.gmem_offset >> 12u) << 12u)) {
                return false;
            }
            const uint16_t fb_base = static_cast<uint16_t>(regs::kRbColorFlagBufferBase + i * 3u);
            if (!s.emit_reg64(fb_base, 0ull)) return false;
            if (!s.emit_reg(static_cast<uint16_t>(fb_base + 2u), 0u)) return false;
        }

        if (rt.load == gmem::LoadAction::Clear) {
            ++total_load_clear_ops;
        }
    }
    if (emit_att_state && !s.emit_reg(regs::kGrasLrzMrtBufferInfo0, rt0_lrz_fmt)) return false;
    if (!s.emit_reg(regs::kRbPsMrtCntl, active_rt_end)) return false;

    if (pass.depth.active && plan.depth.active) {
        if (emit_att_state) {
            const uint32_t depth_fmt =
                (pass.depth.format == gmem::PixelFormat::Depth16Unorm) ? 1u /* DEPTH6_16 */ : 4u /* DEPTH6_32 */;
            const uint32_t depth_tile2 = depth_fmt | (2u << 5u) /* TILE6_2 */;
            const uint32_t d_gmem_pitch = plan.bin_w * plan.depth.cpp * std::max<uint8_t>(1u, pass.depth.samples);
            if (!s.emit_reg(regs::kGrasSuDepthBufferInfo, depth_fmt)) return false;
            if (!s.emit_reg(regs::kRbDepthBufferInfo, depth_tile2)) return false;
            if (!s.emit_reg(regs::kRbDepthBufferPitch, (d_gmem_pitch >> 6u) & 0x3fffu)) return false;
            const uint32_t d_layer_sz =
                (plan.depth.gmem_layer_size != 0u) ? plan.depth.gmem_layer_size : plan.depth.gmem_size;
            if (!s.emit_reg(regs::kRbDepthBufferArrayPitch, (d_layer_sz >> 6u) & 0xfffffffu)) {
                return false;
            }
            if (pass.depth.gpu_va != 0u) {
                if (!s.emit_reg64(regs::kRbDepthBufferBaseLo, pass.depth.gpu_va)) return false;
            }
            if (!s.emit_reg(regs::kRbDepthGmemBase, (plan.depth.gmem_offset >> 12u) << 12u)) {
                return false;
            }
            if (!s.emit_reg64(regs::kRbDepthFlagBufferBaseLo, 0ull)) return false;
            if (!s.emit_reg(regs::kRbDepthFlagBufferPitch, 0u)) return false;
        }
        if (pass.depth.load == gmem::LoadAction::Clear) {
            ++total_load_clear_ops;
        }
    } else if (emit_att_state) {
        if (!s.emit_reg(regs::kGrasSuDepthBufferInfo, 0u)) return false;
        if (!s.emit_reg(regs::kRbDepthBufferInfo, 0u)) return false;
    }

    if (pass.stencil.active && plan.stencil.active) {
        if (emit_att_state) {
            const uint32_t s_gmem_pitch = plan.bin_w * std::max<uint8_t>(1u, pass.stencil.samples);
            if (!s.emit_reg(regs::kRbStencilBufferInfo, 1u /* SEPARATE_STENCIL */ | (2u << 2u) /* TILE6_2 */)) {
                return false;
            }
            if (!s.emit_reg(regs::kRbStencilBufferPitch, (s_gmem_pitch >> 6u) & 0xfffu)) return false;
            const uint32_t s_layer_sz =
                (plan.stencil.gmem_layer_size != 0u) ? plan.stencil.gmem_layer_size : plan.stencil.gmem_size;
            if (!s.emit_reg(regs::kRbStencilBufferArrayPitch, (s_layer_sz >> 6u) & 0xffffffu)) {
                return false;
            }
            if (pass.stencil.gpu_va != 0u) {
                if (!s.emit_reg64(regs::kRbStencilBufferBaseLo, pass.stencil.gpu_va)) return false;
            }
            if (!s.emit_reg(regs::kRbStencilGmemBase, (plan.stencil.gmem_offset >> 12u) << 12u)) {
                return false;
            }
        }
        const bool stencil_needs_gmem_clear =
            (pass.stencil.load == gmem::LoadAction::Clear) ||
            (pass.stencil.load == gmem::LoadAction::Load &&
             pass.stencil.samples <= 1u && pass.stencil.gpu_va != 0u);
        if (stencil_needs_gmem_clear) {
            ++total_load_clear_ops;
        }
    } else if (emit_att_state) {
        if (!s.emit_reg(regs::kRbStencilBufferInfo, 0u)) return false;
    }

    // Execute per-bin hardware GMEM Clears sequentially under RM6_BIN_RENDER_START (RB_CCU_CNTL = 0,
    // BR-only sequential resolve mode: CcuResolve per op, followed by CcuResolveClean — NEVER
    // CcuEndResolveGroup while concurrent resolve is disabled!). Note: GMEM Loads (`LoadAction::Load`)
    // are NEVER issued via `BLIT_EVENT_LOAD(3)` (which deadlocks CCU/UCHE/LRZ on A750); the runtime
    // executes an in-bin 3D unresolve draw instead!
    if (total_load_clear_ops > 0u) {
        auto align_up_u32 = [](uint32_t v, uint32_t a) noexcept -> uint32_t {
            return (v + (a - 1u)) & ~(a - 1u);
        };
        // Adreno A750 GMEM BLIT_EVENT_CLEAR must cover the exact same 16x4-aligned (16x8 for RG8
        // UBWC 2bpp) resolve window that emit_gmem_tile_pass_resolve() stores back to RAM (clamped
        // to the current bin), so right/bottom padding pixels never corrupt UBWC edge blocks!
        uint32_t clr_y_align = 4u;
        for (uint32_t i = 0u; i < gmem::kMaxColorAttachments; ++i) {
            const auto& rt = pass.colors[i];
            if (rt.active && plan.colors[i].active && rt.load == gmem::LoadAction::Clear &&
                rt.ubwc && is_r8g8_ubwc_format(rt.format)) {
                clr_y_align = 8u;
                break;
            }
        }
        const uint32_t clr_x1 = std::min(x0 + plan.bin_w, align_up_u32(x1 + 1u, 16u)) - 1u;
        const uint32_t clr_y1 = std::min(y0 + plan.bin_h, align_up_u32(y1 + 1u, clr_y_align)) - 1u;
        const uint32_t resolve_bin_size =
            ((plan.bin_w >> 5u) & 0x3fu) | (((plan.bin_h >> 4u) & 0x7fu) << 8u);
        if (!s.emit_reg(regs::kRbResolveCntl0, 0u) ||
            !s.emit_reg(regs::kRbResolveCntl1, xy_pack(x0, y0)) ||
            !s.emit_reg(regs::kRbResolveCntl2, xy_pack(clr_x1, clr_y1)) ||
            !s.emit_reg(regs::kRbResolveCntl3, resolve_bin_size) ||
            !s.emit_reg(regs::kRbResolveWindowOffset, xy_pack(x0, y0))) {
            return false;
        }

        uint32_t clear_op_idx = 0u;
        for (uint32_t i = 0; i < gmem::kMaxColorAttachments; ++i) {
            const auto& rt = pass.colors[i];
            const auto& pa = plan.colors[i];
            if (!rt.active || !pa.active || rt.load != gmem::LoadAction::Clear) continue;
            A7xxFormat hw_fmt = A7xxFormat::Fmt8888Unorm;
            ColorSwap swap = ColorSwap::Wzyx;
            if (!map_render_target_format(rt.format, &hw_fmt, &swap)) return false;
            const uint32_t rt_msaa = encode_msaa_samples(rt.samples);

            uint32_t clear_dw[4]{};
            pack_gmem_clear_dw(rt.clear_rgba, rt.format, rt.srgb, clear_dw);
            // Use identity COLOR_SWAP=Wzyx (0) since pack_gmem_clear_dw already packs raw GMEM
            // pixel bytes (preventing double R/B swap on BGRA8Unorm / BGR10A2 / BGR10XR).
            const uint32_t sys_info =
                ((rt_msaa & 0x3u) << 3u) |
                ((static_cast<uint32_t>(hw_fmt) & 0xffu) << 7u);
            const uint32_t last_bit =
                ((clear_op_idx + 1u == total_load_clear_ops) ? (1u << 8u) : 0u);
            ++clear_op_idx;
            if (!s.emit_reg(regs::kRbResolveGmemBufferInfo, (rt_msaa & 0x3u) << 3u)) return false;
            if (!s.emit_reg(regs::kRbResolveGmemBufferBase, (pa.gmem_offset >> 12u) << 12u)) {
                return false;
            }
            if (!s.emit_reg(regs::kRbResolveSystemBufferInfo, sys_info)) return false;
            if (!s.emit_regs(regs::kRbResolveClearColorDw0, clear_dw, 4u)) return false;
            if (!s.emit_reg(regs::kRbClearTarget, 1u /* CLEAR_MODE_GMEM */)) return false;
            if (!s.emit_reg(regs::kRbResolveOperation,
                            2u /* BLIT_EVENT_CLEAR */ | (0xfu << 4u) | last_bit |
                                ((i & 0xfu) << 12u))) {
                return false;
            }
            if (!s.emit_event_write7(A7xxEvent::CcuResolve)) return false;
        }

        if (pass.depth.active && plan.depth.active && pass.depth.load == gmem::LoadAction::Clear) {
            const uint32_t d_msaa = encode_msaa_samples(std::max(pass.depth.samples, pass.msaa_samples));
            const A7xxFormat d_hw_fmt = (pass.depth.format == gmem::PixelFormat::Depth16Unorm)
                                            ? A7xxFormat::Fmt16Unorm
                                            : A7xxFormat::Fmt32Float;
            uint32_t clear_dw[4] = {0u, 0u, 0u, 0u};
            if (pass.depth.format == gmem::PixelFormat::Depth16Unorm) {
                const float cd = std::clamp(pass.depth.clear_depth, 0.0f, 1.0f);
                clear_dw[0] = static_cast<uint32_t>(cd * 65535.0f + 0.5f) & 0xffffu;
            } else {
                clear_dw[0] = float_bits(pass.depth.clear_depth);
            }
            const uint32_t sys_info = ((d_msaa & 0x3u) << 3u) |
                                      ((static_cast<uint32_t>(d_hw_fmt) & 0xffu) << 7u);
            const uint32_t last_bit =
                ((clear_op_idx + 1u == total_load_clear_ops) ? (1u << 8u) : 0u);
            ++clear_op_idx;
            if (!s.emit_reg(regs::kRbResolveGmemBufferInfo, (d_msaa & 0x3u) << 3u)) return false;
            if (!s.emit_reg(regs::kRbResolveGmemBufferBase, (plan.depth.gmem_offset >> 12u) << 12u)) {
                return false;
            }
            if (!s.emit_reg(regs::kRbResolveSystemBufferInfo, sys_info)) return false;
            if (!s.emit_regs(regs::kRbResolveClearColorDw0, clear_dw, 4u)) return false;
            if (!s.emit_reg(regs::kRbClearTarget, 1u /* CLEAR_MODE_GMEM */)) return false;
            if (!s.emit_reg(regs::kRbResolveOperation,
                            2u /* BLIT_EVENT_CLEAR */ | (1u << 3u) /* DEPTH */ |
                                (1u << 4u) /* CLEAR_MASK=depth */ | last_bit | (0x8u << 12u))) {
                return false;
            }
            if (!s.emit_event_write7(A7xxEvent::CcuResolve)) return false;
        }

        const bool do_stencil_clear_op =
            pass.stencil.active && plan.stencil.active &&
            (pass.stencil.load == gmem::LoadAction::Clear ||
             (pass.stencil.load == gmem::LoadAction::Load &&
              pass.stencil.samples <= 1u && pass.stencil.gpu_va != 0u));
        if (do_stencil_clear_op) {
            const uint32_t s_msaa = encode_msaa_samples(std::max(pass.stencil.samples, pass.msaa_samples));
            const uint32_t clear_val =
                (pass.stencil.load == gmem::LoadAction::Clear) ? pass.stencil.clear_stencil : 0u;
            const uint32_t clear_dw[4] = {clear_val, 0u, 0u, 0u};
            const uint32_t sys_info = ((s_msaa & 0x3u) << 3u) |
                                      ((static_cast<uint32_t>(A7xxFormat::Fmt8Uint) & 0xffu) << 7u);
            const uint32_t last_bit =
                ((clear_op_idx + 1u == total_load_clear_ops) ? (1u << 8u) : 0u);
            ++clear_op_idx;
            if (!s.emit_reg(regs::kRbResolveGmemBufferInfo, (s_msaa & 0x3u) << 3u)) return false;
            if (!s.emit_reg(regs::kRbResolveGmemBufferBase, (plan.stencil.gmem_offset >> 12u) << 12u)) {
                return false;
            }
            if (!s.emit_reg(regs::kRbResolveSystemBufferInfo, sys_info)) return false;
            if (!s.emit_regs(regs::kRbResolveClearColorDw0, clear_dw, 4u)) return false;
            if (!s.emit_reg(regs::kRbClearTarget, 1u /* CLEAR_MODE_GMEM */)) return false;
            if (!s.emit_reg(regs::kRbResolveOperation,
                            2u /* BLIT_EVENT_CLEAR */ | (0x1u << 4u) | last_bit | (0x9u << 12u))) {
                return false;
            }
            if (!s.emit_event_write7(A7xxEvent::CcuResolve)) return false;
        }
        // Always drain bin-start BLIT_EVENT_CLEAR cleanly via CcuResolveClean before Draw 0
        // (CcuEndResolveGroup is strictly for bin-end concurrent resolve-to-DRAM stores!).
        if (!s.emit_event_write7(A7xxEvent::CcuResolveClean)) return false;
    }

    // Reset pending CP_LOAD_STATE6 loads once at bin start (BEFORE optional 3D unresolve draws
    // and per-bin ST6_UBO #15 bind) so emit_bind_pipeline() inside IB2 never wipes ST6_UBO #15.
    if (!s.emit_reg(regs::kSpUpdateCntl, 0x01fffeffu)) return false;

    return true;
}

bool A750GraphicsEncoder::emit_gmem_tile_pass_resolve(Pm4Stream& s,
                                                      const RenderPassTargetDesc& pass,
                                                      const gmem::GmemPlan& plan,
                                                      uint32_t bin_x,
                                                      uint32_t bin_y) noexcept {
    if (!plan.valid || bin_x >= plan.num_bins_x || bin_y >= plan.num_bins_y) return false;

    const uint32_t x0 = bin_x * plan.bin_w;
    const uint32_t y0 = bin_y * plan.bin_h;
    const uint32_t x1 = std::min(pass.width, x0 + plan.bin_w) - 1u;
    const uint32_t y1 = std::min(pass.height, y0 + plan.bin_h) - 1u;
    auto align_up_u32 = [](uint32_t v, uint32_t a) noexcept -> uint32_t {
        return (v + (a - 1u)) & ~(a - 1u);
    };

    auto is_integer_color_fmt = [](gmem::PixelFormat pf) noexcept -> bool {
        switch (pf) {
        case gmem::PixelFormat::R8Uint:
        case gmem::PixelFormat::R8Sint:
        case gmem::PixelFormat::R16Uint:
        case gmem::PixelFormat::R16Sint:
        case gmem::PixelFormat::RG8Uint:
        case gmem::PixelFormat::RG8Sint:
        case gmem::PixelFormat::R32Uint:
        case gmem::PixelFormat::R32Sint:
        case gmem::PixelFormat::RG16Uint:
        case gmem::PixelFormat::RG16Sint:
        case gmem::PixelFormat::RGBA8Uint:
        case gmem::PixelFormat::RGBA8Sint:
        case gmem::PixelFormat::RGB10A2Uint:
        case gmem::PixelFormat::RG32Uint:
        case gmem::PixelFormat::RG32Sint:
        case gmem::PixelFormat::RGBA16Uint:
        case gmem::PixelFormat::RGBA16Sint:
        case gmem::PixelFormat::RGBA32Uint:
        case gmem::PixelFormat::RGBA32Sint:
            return true;
        default:
            return false;
        }
    };

    auto color_wants_store_msaa = [](const ColorAttachmentTarget& rt) noexcept -> bool {
        if (rt.gpu_va == 0u) return false;
        if (rt.store == gmem::StoreAction::Store ||
            rt.store == gmem::StoreAction::StoreAndMultisampleResolve) {
            return true;
        }
        return (rt.store == gmem::StoreAction::MultisampleResolve && rt.resolve_gpu_va == 0u);
    };
    auto color_wants_resolve = [](const ColorAttachmentTarget& rt) noexcept -> bool {
        return rt.resolve_gpu_va != 0u &&
               (rt.store == gmem::StoreAction::MultisampleResolve ||
                rt.store == gmem::StoreAction::StoreAndMultisampleResolve);
    };
    auto depth_wants_store_msaa = [&]() noexcept -> bool {
        if (!pass.depth.active || !plan.depth.active || !plan.depth.needs_gmem_store ||
            pass.depth.gpu_va == 0u) {
            return false;
        }
        if (pass.depth.store == gmem::StoreAction::Store ||
            pass.depth.store == gmem::StoreAction::StoreAndMultisampleResolve) {
            return true;
        }
        return (pass.depth.store == gmem::StoreAction::MultisampleResolve &&
                pass.depth.resolve_gpu_va == 0u);
    };
    auto depth_wants_resolve = [&]() noexcept -> bool {
        return pass.depth.active && plan.depth.active && plan.depth.needs_gmem_store &&
               pass.depth.resolve_gpu_va != 0u &&
               (pass.depth.store == gmem::StoreAction::MultisampleResolve ||
                pass.depth.store == gmem::StoreAction::StoreAndMultisampleResolve);
    };
    auto stencil_wants_store_msaa = [&]() noexcept -> bool {
        if (!pass.stencil.active || !plan.stencil.active || !plan.stencil.needs_gmem_store ||
            pass.stencil.gpu_va == 0u) {
            return false;
        }
        if (pass.stencil.store == gmem::StoreAction::Store ||
            pass.stencil.store == gmem::StoreAction::StoreAndMultisampleResolve) {
            return true;
        }
        return (pass.stencil.store == gmem::StoreAction::MultisampleResolve &&
                pass.stencil.resolve_gpu_va == 0u);
    };
    auto stencil_wants_resolve = [&]() noexcept -> bool {
        return pass.stencil.active && plan.stencil.active && plan.stencil.needs_gmem_store &&
               pass.stencil.resolve_gpu_va != 0u &&
               (pass.stencil.store == gmem::StoreAction::MultisampleResolve ||
                pass.stencil.store == gmem::StoreAction::StoreAndMultisampleResolve);
    };

    uint32_t total_store_ops = 0u;
    for (uint32_t i = 0; i < gmem::kMaxColorAttachments; ++i) {
        const auto& rt = pass.colors[i];
        const auto& pa = plan.colors[i];
        if (!rt.active || !pa.active || !pa.needs_gmem_store) continue;
        const bool do_store = color_wants_store_msaa(rt);
        const bool do_resolve = color_wants_resolve(rt);
        auto count_for = [&](bool is_res) noexcept {
            const bool edged = (rt.edge_on_resolve == is_res);
            const bool bottomed = (rt.bottom_on_resolve == is_res);
            const uint32_t xl = edged ? rt.resolve_x_limit : 0u;
            const uint32_t yl = bottomed ? rt.resolve_y_limit : 0u;
            const bool has_direct = (xl == 0u || xl > x0) && (yl == 0u || yl > y0);
            if (has_direct) ++total_store_ops;
            if (edged && rt.edge_shadow_va != 0u && (yl == 0u || yl > y0) &&
                (xl == 0u || xl <= x1)) {
                ++total_store_ops;
            }
            if (bottomed && rt.bottom_shadow_va != 0u && yl != 0u && yl <= y1) {
                ++total_store_ops;
            }
        };
        if (do_store) count_for(false);
        if (do_resolve) count_for(true);
    }
    if (depth_wants_store_msaa()) ++total_store_ops;
    if (depth_wants_resolve()) ++total_store_ops;
    if (stencil_wants_store_msaa()) ++total_store_ops;
    if (stencil_wants_resolve()) ++total_store_ops;

    if (total_store_ops == 0u) {
        return true;
    }

    if (!s.emit_set_marker(RenderMode::RM6_BIN_RESOLVE)) return false;
    if (!s.emit_reg(regs::kRbResolveCntl0, 0u)) return false;
    uint32_t cur_rx0 = UINT32_MAX;
    uint32_t cur_rx1 = UINT32_MAX;
    uint32_t cur_ry0 = UINT32_MAX;
    uint32_t cur_ry1 = UINT32_MAX;
    uint32_t cur_y_shift = UINT32_MAX;
    uint32_t cur_y_align = UINT32_MAX;
    auto emit_resolve_window = [&](uint32_t rx0, uint32_t rx1_incl,
                                   uint32_t ry0, uint32_t ry1_incl,
                                   uint32_t y_shift,
                                   uint32_t y_align = 4u) noexcept -> bool {
        if (rx0 == cur_rx0 && rx1_incl == cur_rx1 &&
            ry0 == cur_ry0 && ry1_incl == cur_ry1 && y_shift == cur_y_shift &&
            y_align == cur_y_align) {
            return true;
        }
        const uint32_t sy0 = ry0 - y_shift;
        const uint32_t sy1 = ry1_incl - y_shift;
        const uint32_t wy0 = y0 - y_shift;
        // Adreno A750 GMEM BLIT_EVENT_STORE requires RB_RESOLVE_CNTL_2 aligned up to 16x4
        // (16x8 for RG8 2bpp UBWC tile blocks)!
        // RB_RESOLVE_WINDOW_OFFSET always stays at the bin origin (x0, y0 - y_shift) so
        // gmem_x = sys_x - x0 and gmem_y = sys_y - (y0 - y_shift) map 1:1 even when CNTL_1 is
        // clipped inward to `edge_x0` (right-edge strip) or `bottom_y0` (bottom <32-row strip)!
        const uint32_t x1_aligned = align_up_u32(rx1_incl + 1u, 16u) - 1u;
        const uint32_t sy1_aligned = align_up_u32(sy1 + 1u, y_align) - 1u;
        if (!s.emit_reg(regs::kRbResolveCntl1, xy_pack(rx0, sy0)) ||
            !s.emit_reg(regs::kRbResolveCntl2, xy_pack(x1_aligned, sy1_aligned)) ||
            !s.emit_reg(regs::kRbResolveWindowOffset, xy_pack(x0, wy0))) {
            return false;
        }
        cur_rx0 = rx0;
        cur_rx1 = rx1_incl;
        cur_ry0 = ry0;
        cur_ry1 = ry1_incl;
        cur_y_shift = y_shift;
        cur_y_align = y_align;
        return true;
    };
    if (!s.emit_reg(regs::kRbResolveCntl3,
                    ((plan.bin_w >> 5u) & 0x3fu) | (((plan.bin_h >> 4u) & 0x7fu) << 8u))) {
        return false;
    }

    uint32_t op_idx = 0u;
    // `shadow_kind`: 0 = direct/normal target, 1 = right-edge shadow strip [edge_x0..x1],
    //                2 = bottom <32-row shadow strip [bottom_y0..y1].
    auto emit_one_color_store = [&](uint32_t i, const ColorAttachmentTarget& rt,
                                    const gmem::PlannedAttachment& pa, bool msaa_resolve,
                                    uint32_t rx0, uint32_t rx1_incl,
                                    uint32_t ry0, uint32_t ry1_incl,
                                    uint32_t want_y_shift,
                                    uint32_t shadow_kind) noexcept -> bool {
        const bool to_shadow = (shadow_kind != 0u);
        const uint64_t dst_va = (shadow_kind == 1u)
                                    ? rt.edge_shadow_va
                                    : ((shadow_kind == 2u)
                                           ? rt.bottom_shadow_va
                                           : (msaa_resolve ? rt.resolve_gpu_va : rt.gpu_va));
        if (dst_va == 0u) return true;
        const uint32_t dst_y_align =
            (!to_shadow && (msaa_resolve ? rt.resolve_ubwc : rt.ubwc) &&
             is_r8g8_ubwc_format(rt.format))
                ? 8u
                : 4u;
        if (!emit_resolve_window(rx0, rx1_incl, ry0, ry1_incl, want_y_shift, dst_y_align)) return false;
        const uint32_t last_bit = (op_idx + 1u == total_store_ops) ? (1u << 8u) : 0u;
        const uint32_t dst_pitch =
            (shadow_kind == 1u)
                ? rt.edge_shadow_pitch_bytes
                : ((shadow_kind == 2u)
                       ? rt.bottom_shadow_pitch_bytes
                       : (msaa_resolve ? rt.resolve_pitch_bytes : rt.pitch_bytes));
        const uint32_t dst_apitch =
            (shadow_kind == 1u)
                ? (rt.edge_shadow_array_pitch_bytes != 0 ? rt.edge_shadow_array_pitch_bytes
                                                         : (dst_pitch * pass.height))
            : (shadow_kind == 2u)
                ? (rt.bottom_shadow_array_pitch_bytes != 0 ? rt.bottom_shadow_array_pitch_bytes
                                                           : (dst_pitch * pass.height))
            : msaa_resolve
                ? (rt.resolve_array_pitch_bytes != 0 ? rt.resolve_array_pitch_bytes : (dst_pitch * pass.height))
                : (rt.array_pitch_bytes != 0 ? rt.array_pitch_bytes : (dst_pitch * pass.height));
        const TileMode dst_tile =
            to_shadow ? TileMode::Linear : (msaa_resolve ? rt.resolve_tile_mode : rt.tile_mode);
        const uint32_t gmem_msaa = encode_msaa_samples(rt.samples);
        const uint32_t sys_msaa = msaa_resolve ? 0u /* 1x resolved output */ : gmem_msaa;
        const uint64_t dst_flag_va = msaa_resolve ? rt.resolve_flag_gpu_va : rt.flag_gpu_va;
        const uint32_t dst_flag_pitch =
            msaa_resolve ? rt.resolve_flag_pitch_bytes : rt.flag_pitch_bytes;
        const uint32_t dst_flag_apitch =
            msaa_resolve ? rt.resolve_flag_array_pitch_bytes : rt.flag_array_pitch_bytes;
        const bool use_ubwc = !to_shadow && ((msaa_resolve ? rt.resolve_ubwc : rt.ubwc) &&
                               dst_tile == TileMode::Tile3 && dst_flag_va != 0u);

        A7xxFormat hw_fmt = A7xxFormat::Fmt8888Unorm;
        ColorSwap swap = ColorSwap::Wzyx;
        if (!map_render_target_format(rt.format, &hw_fmt, &swap)) return false;
        // Linear DRAM destination needs COLOR_SWAP to convert canonical WZYX GMEM -> BGRA/BGR;
        // TILE6_3 destination stores canonical WZYX and must force swap = Wzyx.
        const ColorSwap eff_swap = (dst_tile == TileMode::Linear) ? swap : ColorSwap::Wzyx;
        const uint32_t sys_info =
            (static_cast<uint32_t>(dst_tile) & 0x3u) |
            (use_ubwc ? (1u << 2u) : 0u) |
            ((sys_msaa & 0x3u) << 3u) |
            ((static_cast<uint32_t>(eff_swap) & 0x3u) << 5u) |
            ((static_cast<uint32_t>(hw_fmt) & 0xffu) << 7u);
        if (!s.emit_reg(regs::kRbResolveGmemBufferInfo, (gmem_msaa & 0x3u) << 3u)) return false;
        if (!s.emit_reg(regs::kRbResolveGmemBufferBase, (pa.gmem_offset >> 12u) << 12u)) {
            return false;
        }
        if (!s.emit_reg(regs::kRbResolveSystemBufferInfo, sys_info)) return false;
        if (!s.emit_reg64(regs::kRbResolveSystemBufferBaseLo, dst_va)) return false;
        if (!s.emit_reg(regs::kRbResolveSystemBufferPitch, (dst_pitch >> 6u) & 0xffffu)) {
            return false;
        }
        if (!s.emit_reg(regs::kRbResolveSystemBufferArrayPitch, (dst_apitch >> 6u) & 0x1fffffffu)) {
            return false;
        }
        if (use_ubwc) {
            const uint32_t fpitch = ((dst_flag_pitch >> 6u) & 0x7ffu) |
                                    (((dst_flag_apitch >> 7u) & 0x3ffffu) << 11u);
            if (!s.emit_reg64(regs::kRbResolveSystemFlagBufferBaseLo, dst_flag_va)) return false;
            if (!s.emit_reg(regs::kRbResolveSystemFlagBufferPitch, fpitch)) return false;
        } else {
            if (!s.emit_reg64(regs::kRbResolveSystemFlagBufferBaseLo, 0ull)) return false;
            if (!s.emit_reg(regs::kRbResolveSystemFlagBufferPitch, 0u)) return false;
        }
        // Integer MSAA resolves must pick Sample 0 (bit 2 = SAMPLE_0) rather than averaging bits.
        const uint32_t sample0_bit =
            (msaa_resolve && gmem_msaa > 0u && is_integer_color_fmt(rt.format)) ? (1u << 2u) : 0u;
        if (!s.emit_reg(regs::kRbResolveOperation,
                        0u /* BLIT_EVENT_STORE */ | sample0_bit | last_bit | ((i & 0xfu) << 12u))) {
            return false;
        }
        if (!s.emit_event_write7(A7xxEvent::CcuResolve)) return false;
        ++op_idx;
        return true;
    };

    for (uint32_t i = 0; i < gmem::kMaxColorAttachments; ++i) {
        const auto& rt = pass.colors[i];
        const auto& pa = plan.colors[i];
        if (!rt.active || !pa.active || !pa.needs_gmem_store) continue;
        const bool do_store = color_wants_store_msaa(rt);
        const bool do_resolve = color_wants_resolve(rt);
        auto emit_for = [&](bool is_res, uint32_t y_sh) noexcept -> bool {
            const bool edged = (rt.edge_on_resolve == is_res);
            const bool bottomed = (rt.bottom_on_resolve == is_res);
            const uint32_t xl = edged ? rt.resolve_x_limit : 0u;
            const uint32_t yl = bottomed ? rt.resolve_y_limit : 0u;
            const uint32_t direct_x1 = (xl != 0u && xl > x0 && xl - 1u < x1) ? (xl - 1u) : x1;
            const uint32_t direct_y1 = (yl != 0u && yl > y0 && yl - 1u < y1) ? (yl - 1u) : y1;
            // 1. Direct zero-copy store of [x0, direct_x1] x [y0, direct_y1] (skipped if clipped empty).
            if ((xl == 0u || xl > x0) && (yl == 0u || yl > y0)) {
                if (!emit_one_color_store(i, rt, pa, is_res, x0, direct_x1, y0, direct_y1,
                                          y_sh, 0u)) {
                    return false;
                }
            }
            // 2. Right-edge shadow store: store full bin width [x0, x1] into the padded shadow so
            //    RB_RESOLVE_CNTL_1 == RB_RESOLVE_WINDOW_OFFSET (silicon-verified A750 invariant);
            //    the post-pass 3D copy still copies ONLY columns [edge_x0, width) back.
            if (edged && rt.edge_shadow_va != 0u && (yl == 0u || yl > y0) &&
                (xl == 0u || xl <= x1)) {
                if (!emit_one_color_store(i, rt, pa, is_res, x0, x1, y0, direct_y1,
                                          0u, 1u)) {
                    return false;
                }
            }
            // 3. Bottom shadow store: store full bin [x0, x1] x [y0, y1] so
            //    RB_RESOLVE_CNTL_1.y == RB_RESOLVE_WINDOW_OFFSET.y always holds on A750 silicon.
            if (bottomed && rt.bottom_shadow_va != 0u && yl != 0u && yl <= y1) {
                const uint32_t bot_y_sh =
                    (rt.bottom_shadow_y_offset <= y0) ? rt.bottom_shadow_y_offset : 0u;
                if (!emit_one_color_store(i, rt, pa, is_res, x0, x1, y0, y1,
                                          bot_y_sh, 2u)) {
                    return false;
                }
            }
            return true;
        };
        if (do_store) {
            const uint32_t y_sh = (!do_resolve && rt.resolve_y_offset <= y0) ? rt.resolve_y_offset : 0u;
            if (!emit_for(false, y_sh)) return false;
        }
        if (do_resolve) {
            const uint32_t y_sh = (rt.resolve_y_offset <= y0) ? rt.resolve_y_offset : 0u;
            if (!emit_for(true, y_sh)) return false;
        }
    }

    const bool do_depth_store = depth_wants_store_msaa();
    const bool do_depth_resolve = depth_wants_resolve();
    const bool do_stencil_store = stencil_wants_store_msaa();
    const bool do_stencil_resolve = stencil_wants_resolve();
    if (do_depth_store || do_depth_resolve || do_stencil_store || do_stencil_resolve) {
        if (!emit_resolve_window(x0, x1, y0, y1, 0u)) return false;
    }

    auto emit_one_depth_store = [&](bool msaa_resolve) noexcept -> bool {
        const uint64_t dst_va = msaa_resolve ? pass.depth.resolve_gpu_va : pass.depth.gpu_va;
        if (dst_va == 0u) return true;
        const uint32_t last_bit = (op_idx + 1u == total_store_ops) ? (1u << 8u) : 0u;
        const uint32_t d_msaa = encode_msaa_samples(std::max(pass.depth.samples, pass.msaa_samples));
        const uint32_t sys_msaa = msaa_resolve ? 0u : d_msaa;
        const TileMode dst_tile = msaa_resolve ? pass.depth.resolve_tile_mode : TileMode::Tile3;
        const uint64_t dst_flag_va =
            msaa_resolve ? pass.depth.resolve_flag_gpu_va : pass.depth.flag_gpu_va;
        const uint32_t dst_flag_pitch =
            msaa_resolve ? pass.depth.resolve_flag_pitch_bytes : pass.depth.flag_pitch_bytes;
        const uint32_t dst_flag_apitch =
            msaa_resolve ? pass.depth.resolve_flag_array_pitch_bytes
                         : pass.depth.flag_array_pitch_bytes;
        const bool use_ubwc = (msaa_resolve ? pass.depth.resolve_ubwc : pass.depth.ubwc) &&
                              dst_tile == TileMode::Tile3 && dst_flag_va != 0u;
        const A7xxFormat d_hw_fmt = (pass.depth.format == gmem::PixelFormat::Depth16Unorm)
                                        ? A7xxFormat::Fmt16Unorm
                                        : A7xxFormat::Fmt32Float;
        const uint32_t sys_info = (static_cast<uint32_t>(dst_tile) & 0x3u) |
                                  (use_ubwc ? (1u << 2u) : 0u) |
                                  ((sys_msaa & 0x3u) << 3u) |
                                  ((static_cast<uint32_t>(d_hw_fmt) & 0xffu) << 7u);
        const uint32_t z_pitch =
            msaa_resolve ? pass.depth.resolve_pitch_bytes : pass.depth.pitch_bytes;
        const uint32_t z_apitch_raw =
            msaa_resolve ? pass.depth.resolve_array_pitch_bytes : pass.depth.array_pitch_bytes;
        const uint32_t z_apitch =
            z_apitch_raw != 0u
                ? z_apitch_raw
                : align_up_u32(z_pitch * align_up_u32(pass.height, 16u), 4096u);
        if (!s.emit_reg(regs::kRbResolveGmemBufferInfo, (d_msaa & 0x3u) << 3u)) return false;
        if (!s.emit_reg(regs::kRbResolveGmemBufferBase, (plan.depth.gmem_offset >> 12u) << 12u)) {
            return false;
        }
        if (!s.emit_reg(regs::kRbResolveSystemBufferInfo, sys_info)) return false;
        if (!s.emit_reg64(regs::kRbResolveSystemBufferBaseLo, dst_va)) return false;
        if (!s.emit_reg(regs::kRbResolveSystemBufferPitch, (z_pitch >> 6u) & 0xffffu)) {
            return false;
        }
        if (!s.emit_reg(regs::kRbResolveSystemBufferArrayPitch, (z_apitch >> 6u) & 0x1fffffffu)) {
            return false;
        }
        if (use_ubwc) {
            const uint32_t fpitch = ((dst_flag_pitch >> 6u) & 0x7ffu) |
                                    (((dst_flag_apitch >> 7u) & 0x3ffffu) << 11u);
            if (!s.emit_reg64(regs::kRbResolveSystemFlagBufferBaseLo, dst_flag_va)) return false;
            if (!s.emit_reg(regs::kRbResolveSystemFlagBufferPitch, fpitch)) return false;
        } else {
            if (!s.emit_reg64(regs::kRbResolveSystemFlagBufferBaseLo, 0ull)) return false;
            if (!s.emit_reg(regs::kRbResolveSystemFlagBufferPitch, 0u)) return false;
        }
        const uint32_t sample0_bit = (msaa_resolve && d_msaa > 0u) ? (1u << 2u) : 0u;
        if (!s.emit_reg(regs::kRbResolveOperation,
                        0u /* BLIT_EVENT_STORE */ | sample0_bit | (1u << 3u) /* DEPTH */ |
                            last_bit | (0x8u << 12u))) {
            return false;
        }
        if (!s.emit_event_write7(A7xxEvent::CcuResolve)) return false;
        ++op_idx;
        return true;
    };
    if (do_depth_store && !emit_one_depth_store(false)) return false;
    if (do_depth_resolve && !emit_one_depth_store(true)) return false;

    auto emit_one_stencil_store = [&](bool msaa_resolve) noexcept -> bool {
        const uint64_t dst_va = msaa_resolve ? pass.stencil.resolve_gpu_va : pass.stencil.gpu_va;
        if (dst_va == 0u) return true;
        const uint32_t last_bit = (op_idx + 1u == total_store_ops) ? (1u << 8u) : 0u;
        const uint32_t s_msaa =
            encode_msaa_samples(std::max(pass.stencil.samples, pass.msaa_samples));
        const uint32_t sys_msaa = msaa_resolve ? 0u : s_msaa;
        const TileMode dst_tile = msaa_resolve ? pass.stencil.resolve_tile_mode : TileMode::Tile3;
        const uint32_t sys_info = (static_cast<uint32_t>(dst_tile) & 0x3u) |
                                  ((sys_msaa & 0x3u) << 3u) |
                                  ((static_cast<uint32_t>(A7xxFormat::Fmt8Uint) & 0xffu) << 7u);
        const uint32_t s_pitch =
            msaa_resolve ? pass.stencil.resolve_pitch_bytes : pass.stencil.pitch_bytes;
        const uint32_t s_apitch_raw =
            msaa_resolve ? pass.stencil.resolve_array_pitch_bytes : pass.stencil.array_pitch_bytes;
        const uint32_t s_apitch =
            s_apitch_raw != 0u
                ? s_apitch_raw
                : align_up_u32(s_pitch * align_up_u32(pass.height, 32u), 4096u);
        if (!s.emit_reg(regs::kRbResolveGmemBufferInfo, (s_msaa & 0x3u) << 3u)) return false;
        if (!s.emit_reg(regs::kRbResolveGmemBufferBase, (plan.stencil.gmem_offset >> 12u) << 12u)) {
            return false;
        }
        if (!s.emit_reg(regs::kRbResolveSystemBufferInfo, sys_info)) return false;
        if (!s.emit_reg64(regs::kRbResolveSystemBufferBaseLo, dst_va)) return false;
        if (!s.emit_reg(regs::kRbResolveSystemBufferPitch, (s_pitch >> 6u) & 0xffffu)) {
            return false;
        }
        if (!s.emit_reg(regs::kRbResolveSystemBufferArrayPitch, (s_apitch >> 6u) & 0x1fffffffu)) {
            return false;
        }
        if (!s.emit_reg64(regs::kRbResolveSystemFlagBufferBaseLo, 0ull)) return false;
        if (!s.emit_reg(regs::kRbResolveSystemFlagBufferPitch, 0u)) return false;
        const uint32_t sample0_bit = (msaa_resolve && s_msaa > 0u) ? (1u << 2u) : 0u;
        if (!s.emit_reg(regs::kRbResolveOperation,
                        0u /* BLIT_EVENT_STORE */ | sample0_bit | last_bit | (0x9u << 12u))) {
            return false;
        }
        if (!s.emit_event_write7(A7xxEvent::CcuResolve)) return false;
        ++op_idx;
        return true;
    };
    if (do_stencil_store && !emit_one_stencil_store(false)) return false;
    if (do_stencil_resolve && !emit_one_stencil_store(true)) return false;

    if (pass.concurrent_resolve) {
        if (!s.emit_event_write7(A7xxEvent::CcuEndResolveGroup)) return false;
    } else {
        // Clean BR-only sequential resolve cache for this bin (NEVER CcuEndResolveGroup while RB_CCU_CNTL==0).
        if (!s.emit_event_write7(A7xxEvent::CcuResolveClean)) return false;
    }
    (void)op_idx;
    return true;
}

bool A750GraphicsEncoder::emit_gmem_gfx_to_tile_barrier(Pm4Stream& s,
                                                        bool has_depth_stencil) noexcept {
    // Drain CCU into on-chip GMEM SRAM and invalidate UCHE so an In-Bin Tile Shader
    // immediately reads fresh GMEM pixels via `ldib.b` / `ldg` with ZERO DRAM traffic.
    if (!s.emit_event_write7(A7xxEvent::CcuFlushColor)) return false;
    if (has_depth_stencil && !s.emit_event_write7(A7xxEvent::CcuFlushDepth)) return false;
    if (!s.emit_wait_for_idle()) return false;
    if (!s.emit_event_write7(A7xxEvent::CacheInvalidate7)) return false;
    if (!s.emit_wait_for_idle()) return false;
    return true;
}

bool A750GraphicsEncoder::emit_gmem_tile_to_gfx_barrier(Pm4Stream& s) noexcept {
    // Re-enter bin render mode and reset GFX pending CP_LOAD_STATE6 state before rebinding ST6_UBO #15.
    return s.emit_set_marker(RenderMode::RM6_BIN_RENDER_START) &&
           s.emit_reg(regs::kSpUpdateCntl, 0x01fffeffu);
}

bool A750GraphicsEncoder::emit_end_render_pass_gmem(Pm4Stream& s,
                                                    bool has_depth_stencil,
                                                    bool concurrent_resolve,
                                                    bool concurrent_binning,
                                                    bool had_shader_store,
                                                    bool reset_ccu_cntl,
                                                    bool emit_immediate_inval,
                                                    bool has_lrz,
                                                    bool lrz_fc_enable) noexcept {
    if (!s.emit_set_marker(RenderMode::RM6_BIN_RENDER_END)) return false;
    if (!s.emit_skip_ib2_enable_local(0u)) return false;
    if (!s.emit_skip_ib2_enable_global(0u)) return false;
    if (!emit_msaa_state(s, 1u)) return false;
    if (!s.emit_reg(regs::kGrasScCntl, 0x202u /* UNK9 | CCUSINGLECACHELINESIZE=2 */)) return false;
    // v75 Turnip-model GMEM end:
    // - Concurrent resolve already drained per-bin stores via CcuEndResolveGroup -> CcuResolveClean
    //   suffices without redundant CcuFlushColor/Depth.
    // - v84: Keep GRAS_LRZ_CNTL (ENABLE=1) and GRAS_LRZ_CNTL2 (DISABLE_ON_WRONG_DIR | FC_ENABLE)
    //   active across LrzCacheFlush + WFI (tu_lrz.cc:880-895), then zero all 5 LRZ regs after WFI!
    if (!s.emit_event_write7(A7xxEvent::CcuResolveClean)) return false;
    if (!concurrent_resolve) {
        if (!s.emit_event_write7(A7xxEvent::CcuFlushColor)) return false;
        if (has_depth_stencil && !s.emit_event_write7(A7xxEvent::CcuFlushDepth)) return false;
    }
    if (has_lrz) {
        const uint32_t fc_bit = lrz_fc_enable ? (1u << 1u) : 0u;
        if (!s.emit_reg(regs::kGrasLrzCntl, 1u /* ENABLE */)) return false;
        if (!s.emit_reg(regs::kGrasLrzCntl2, 1u /* DISABLE_ON_WRONG_DIR */ | fc_bit)) return false;
        if (!s.emit_event_write7(A7xxEvent::LrzCacheFlush)) return false;
    }
    if (had_shader_store && !s.emit_event_write7(A7xxEvent::CacheClean)) return false;
    if (!s.emit_wait_for_idle()) return false;
    if (!s.emit_reg(regs::kGrasLrzCntl, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzCntl2, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzDepthBufferInfo, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzCbCntl, 0u)) return false;
    if (!s.emit_reg(regs::kRbLrzCntl, 0u)) return false;
    if (concurrent_resolve || reset_ccu_cntl) {
        if (!s.emit_reg(regs::kRbCcuCntl, 0u)) return false;
    }
    if (concurrent_binning) {
        // Signal BV that BR finished consuming this pass's visibility stream (keeps CB active
        // across consecutive VSC passes without SYNC_THREADS or CONCURRENT_BIN_DISABLE churn!).
        if (!s.emit_event_write7_flags(A7xxEvent::DummyEvent, kEventIncBrCount)) return false;
    }
    // Restore non-context PC_DRAWCALL_CNTL_OVERRIDE (0x9e1c) strictly AFTER WFI so final bin
    // draws are 100% drained before disabling VSC culling.
    if (!s.emit_set_visibility_override(1u)) return false;
    if (emit_immediate_inval || had_shader_store) {
        if (!s.emit_event_write7(A7xxEvent::CacheInvalidate7)) return false;
        if (!s.emit_event_write7(A7xxEvent::CcuInvalidateColor)) return false;
        if (has_depth_stencil && !s.emit_event_write7(A7xxEvent::CcuInvalidateDepth)) return false;
        if (has_lrz && !s.emit_event_write7(A7xxEvent::LrzCacheInvalidate)) return false;
        if (!s.emit_wait_for_idle()) return false;
    } else {
        // Lightweight CCU invalidate without UCHE L2 wipe, drained with WFI before mutating
        // non-context RB_CCU_CACHE_CNTL / VPC_ATTR_BUF_GMEM_* back to Sysmem defaults (GPU is
        // already idle from the pre-invalidate WFI above, so draining the 2-cycle CCU invalidate
        // costs <1 us and prevents RBBM_GPC_ERROR on concurrent CCU geometry changes).
        if (!s.emit_event_write7(A7xxEvent::CcuInvalidateColor)) return false;
        if (has_depth_stencil && !s.emit_event_write7(A7xxEvent::CcuInvalidateDepth)) return false;
        if (!s.emit_wait_for_idle()) return false;
    }
    // Restore FD750 Sysmem CCU / VPC_ATTR_BUF / RB defaults so subsequent Sysmem or A2D passes
    // never execute with GMEM CCU offsets, GMEM RB_CNTL, or CLEAR_MODE_GMEM left active.
    constexpr uint32_t kSysmemRbCntl = (1u << 21u) | (3u << 22u);
    constexpr uint32_t kSysmemGrasBinCntl = kSysmemRbCntl | (1u << 27u);
    if (!s.emit_reg(regs::kRbCntl, kSysmemRbCntl)) return false;
    if (!s.emit_reg(regs::kGrasScBinCntl, kSysmemGrasBinCntl)) return false;
    if (!s.emit_reg(regs::kRbCcuCacheCntl, 0xc0000000u)) return false;
    if (!s.emit_reg(regs::kVpcAttrBufGmemSize, 0x20000u)) return false;
    if (!s.emit_reg(regs::kVpcAttrBufGmemBase, 0x1e0000u)) return false;
    if (!s.emit_reg(regs::kPcAttrBufGmemSize, 0x20000u)) return false;
    if (!s.emit_reg(regs::kRbClearTarget, 0u /* CLEAR_MODE_SYSMEM */)) return false;
    if (!s.emit_reg(regs::kRbBufferCntl, 0x3ffu /* All attachments in sysmem */)) return false;
    if (!s.emit_reg(regs::kRbWindowOffset, 0u)) return false;
    if (!s.emit_reg(regs::kSpWindowOffset, 0u)) return false;
    if (!s.emit_reg(regs::kTpl1WindowOffset, 0u)) return false;
    return true;
}

bool A750GraphicsEncoder::emit_bind_pipeline_core(Pm4Stream& s,
                                                  const GraphicsPipelineDesc& pipe) noexcept {
    if (!pipe.vertex_shader || !pipe.fragment_shader || pipe.vs_gpu_va == 0u ||
        pipe.fs_gpu_va == 0u) {
        return false;
    }
    const auto& vs = *pipe.vertex_shader;
    const auto& fs = *pipe.fragment_shader;

    // Note: Do NOT emit SP_UPDATE_CNTL (0xab1f) here — on A750 SP_UPDATE_CNTL clears pending
    // CP_LOAD_STATE6 loads (including per-bin Fragment ST6_UBO #15 bound right before IB2 replay!).
    // SP_UPDATE_CNTL is emitted cleanly at preamble, 3D init, pass/bin begin, and tile->gfx barrier.

    // 1. VFD fetch & decode instructions matching VS vfd_inputs + pipeline vertex_attrs.
    uint32_t vfd_count = 0u;
    uint32_t vfd_fetch[32u]{};
    uint32_t vfd_dest[16u]{};
    for (const auto& vin : vs.vfd_inputs) {
        if (vfd_count >= 16u) break;
        const VertexAttributeDesc* attr_desc = nullptr;
        for (uint32_t i = 0; i < pipe.vertex_attr_count; ++i) {
            if (pipe.vertex_attrs[i].location == vin.slot) {
                attr_desc = &pipe.vertex_attrs[i];
                break;
            }
        }
        if (!attr_desc) continue;

        A7xxFormat vfmt = A7xxFormat::Fmt32323232Float;
        ColorSwap vswap = ColorSwap::Wzyx;
        bool is_float = true;
        if (!map_vertex_format(attr_desc->format, &vfmt, &vswap, &is_float)) return false;

        const uint32_t instr = (attr_desc->buffer_index & 0x1fu) |
                               ((attr_desc->offset & 0xfffu) << 5u) |
                               (attr_desc->instanced ? (1u << 17u) : 0u) |
                               ((static_cast<uint32_t>(vfmt) & 0xffu) << 20u) |
                               ((static_cast<uint32_t>(vswap) & 0x3u) << 28u) |
                               (1u << 30u) | // A6XX_VFD_DECODE_INSTR_UNK30 (required by A6xx/A7xx VFD)
                               (is_float ? (1u << 31u) : 0u);
        const uint32_t dest = (vin.compmask & 0xfu) | ((static_cast<uint32_t>(vin.reg_id) & 0xffu) << 4u);
        vfd_fetch[vfd_count * 2u] = instr;
        vfd_fetch[vfd_count * 2u + 1u] =
            attr_desc->instanced ? std::max<uint32_t>(1u, attr_desc->step_rate)
                                 : attr_desc->step_rate;
        vfd_dest[vfd_count] = dest;
        ++vfd_count;
    }
    if (vfd_count > 0u) {
        if (!s.emit_regs(regs::kVfdFetchInstrBase, vfd_fetch, vfd_count * 2u)) return false;
        if (!s.emit_regs(regs::kVfdDestCntlBase, vfd_dest, vfd_count)) return false;
    }

    const uint32_t vtx_reg = vs.uses_vertex_id ? vs.vertex_id_reg_id : kUnusedRegId;
    const uint32_t inst_reg = vs.uses_instance_id ? vs.instance_id_reg_id : kUnusedRegId;
    const uint32_t view_reg = pipe.uses_view_id ? pipe.view_id_reg_id : kUnusedRegId;
    const uint32_t vfd_cntl[7] = {
        (vfd_count & 0x3fu) | ((vfd_count & 0x3fu) << 8u),
        (vtx_reg & 0xffu) | ((inst_reg & 0xffu) << 8u) |
            (static_cast<uint32_t>(kUnusedRegId) << 16u) | ((view_reg & 0xffu) << 24u),
        0xfcfcu,
        0xfcfcfcfcu,
        view_reg & 0xffu,
        0xfcfcu,
        0u,
    };
    if (!s.emit_regs(regs::kVfdCntl0, vfd_cntl, 7u)) return false;

    // 2. VS -> VPC -> FS Linkage (slot N occupies scalar locations [4*N .. 4*N+3],
    // matching Ir3Codegen's `bary.f` varying_scalar_slot = slot * 4 + comp).
    // Hardware invariant (A6XX/A7XX): VPC_PS_CNTL.VARYING MUST match SP_PS_CNTL_0.VARYING and
    // SP_PS_WAVE_CNTL.VARYING, and position_loc MUST lie above every varying loc read by FS.
    const bool any_bary = fs_uses_any_bary(fs);
    const bool fs_has_varyings = (!fs.vpc_inputs.empty() || any_bary || fs.uses_point_coord);
    uint32_t varmask[4]{};
    uint32_t replace_mode[8]{};
    bool has_point_coord = fs.uses_point_coord;
    uint32_t fs_max_nonpos_loc = 0u;

    auto set_replace_mode = [&](uint32_t comploc, uint32_t mode) noexcept {
        if (comploc < 128u && mode != 0u) {
            const uint32_t shift = (comploc & 0xfu) * 2u;
            replace_mode[comploc >> 4u] =
                (replace_mode[comploc >> 4u] & ~(0x3u << shift)) | ((mode & 0x3u) << shift);
        }
    };

    if (fs_has_varyings) {
        for (const auto& fin : fs.vpc_inputs) {
            const uint32_t base_loc = fin.slot * 4u;
            uint32_t active_comps = 0u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                if ((fin.compmask & (1u << c)) != 0u) {
                    ++active_comps;
                    const uint32_t comploc = base_loc + c;
                    if (comploc < 128u) {
                        varmask[comploc >> 5u] |= (1u << (comploc & 31u));
                        fs_max_nonpos_loc = std::max<uint32_t>(fs_max_nonpos_loc, base_loc + 4u);
                    }
                }
            }
            if (fin.point_coord_mode != 0u) {
                has_point_coord = true;
                uint32_t comp_idx = 0u;
                for (uint32_t c = 0u; c < 4u; ++c) {
                    if ((fin.compmask & (1u << c)) == 0u) continue;
                    const uint32_t comploc = base_loc + c;
                    uint32_t mode = fin.point_coord_mode;
                    if (fin.point_coord_mode == 1u && active_comps >= 2u) {
                        mode = (comp_idx == 0u) ? 1u /* PS_REPL_S */ : 2u /* PS_REPL_T */;
                    }
                    set_replace_mode(comploc, mode);
                    ++comp_idx;
                }
            }
        }
        if (fs.uses_point_coord && fs.point_coord_vpc_loc != 0xffu) {
            const uint32_t p0 = fs.point_coord_vpc_loc;
            const uint32_t p1 = p0 + 1u;
            if (p0 < 128u) {
                varmask[p0 >> 5u] |= (1u << (p0 & 31u));
                if (((replace_mode[p0 >> 4u] >> ((p0 & 0xfu) * 2u)) & 0x3u) == 0u) {
                    set_replace_mode(p0, 1u /* PS_REPL_S */);
                }
                fs_max_nonpos_loc = std::max<uint32_t>(fs_max_nonpos_loc, (p0 & ~3u) + 4u);
            }
            if (p1 < 128u) {
                varmask[p1 >> 5u] |= (1u << (p1 & 31u));
                if (((replace_mode[p1 >> 4u] >> ((p1 & 0xfu) * 2u)) & 0x3u) == 0u) {
                    set_replace_mode(p1, 2u /* PS_REPL_T */);
                }
                fs_max_nonpos_loc = std::max<uint32_t>(fs_max_nonpos_loc, (p1 & ~3u) + 4u);
            }
        }
        if (fs_max_nonpos_loc == 0u) {
            // FS sets uses_bary without explicit vpc_inputs: reserve slot 0 so VPC/SP stay in sync.
            varmask[0] |= 0xfu;
            fs_max_nonpos_loc = 4u;
        }
    }

    auto popcount4 = [](uint8_t m) noexcept -> uint32_t {
        uint32_t cnt = 0u;
        for (uint32_t c = 0u; c < 4u; ++c) {
            if ((m & (1u << c)) != 0u) ++cnt;
        }
        return cnt;
    };

    struct LinkEntry {
        uint8_t regid;
        uint8_t compmask;
        uint8_t loc;
    };
    LinkEntry links[32]{};
    uint32_t link_cnt = 0u;
    uint32_t max_nonpos_loc = fs_max_nonpos_loc;
    const compiler::IoRegBinding* pos_out = nullptr;
    const compiler::IoRegBinding* psize_out = nullptr;
    const compiler::IoRegBinding* layer_out = nullptr;
    const compiler::IoRegBinding* viewport_out = nullptr;
    const compiler::IoRegBinding* clip_out_03 = nullptr;
    const compiler::IoRegBinding* clip_out_47 = nullptr;
    uint32_t layer_loc = 0xffu;
    uint32_t viewport_loc = 0xffu;

    uint32_t interp_mode[8]{};
    for (const auto& vout : vs.vpc_outputs) {
        if (vout.is_position) {
            pos_out = &vout;
            continue;
        }
        if (vout.is_point_size) {
            psize_out = &vout;
            continue;
        }
        if (vout.is_clip_distance) {
            if (!clip_out_03) clip_out_03 = &vout;
            else if (!clip_out_47) clip_out_47 = &vout;
            continue;
        }
        const uint8_t base_loc = static_cast<uint8_t>(vout.slot * 4u);
        const bool fs_reads_slot =
            fs_has_varyings && base_loc < 128u &&
            ((varmask[base_loc >> 5u] & (0xfu << (base_loc & 31u))) != 0u);
        if (vout.is_layer) {
            layer_out = &vout;
            if (!fs_reads_slot) continue;
            layer_loc = base_loc;
        }
        if (vout.is_viewport) {
            viewport_out = &vout;
            if (!fs_reads_slot) continue;
            viewport_loc = base_loc;
        }
        if (!fs_reads_slot) {
            continue;
        }
        if (link_cnt < 32u) {
            links[link_cnt++] = LinkEntry{vout.reg_id, vout.compmask, base_loc};
        }
        max_nonpos_loc = std::max<uint32_t>(max_nonpos_loc, static_cast<uint32_t>(base_loc) + 4u);

        bool flat = vout.flat;
        for (const auto& fin : fs.vpc_inputs) {
            if (fin.slot == vout.slot) {
                flat = fin.flat;
                break;
            }
        }
        if (flat) {
            for (uint32_t c = 0; c < 4u; ++c) {
                if ((vout.compmask & (1u << c)) != 0u) {
                    const uint32_t loc = static_cast<uint32_t>(base_loc) + c;
                    if (loc < 128u) {
                        interp_mode[loc >> 4u] |= (1u << ((loc & 0xfu) * 2u)); // INTERP_FLAT=1
                    }
                }
            }
        }
    }

    uint32_t position_loc = 0xffu;
    uint32_t psize_loc = 0xffu;
    uint32_t clip_03_loc = 0xffu;
    uint32_t clip_47_loc = 0xffu;
    if (pos_out && link_cnt < 32u) {
        position_loc = max_nonpos_loc;
        links[link_cnt++] = LinkEntry{pos_out->reg_id, pos_out->compmask,
                                      static_cast<uint8_t>(position_loc)};
        max_nonpos_loc += 4u;
    } else if (link_cnt == 0u) {
        links[link_cnt++] = LinkEntry{0u, 0x1u, 0u};
        max_nonpos_loc = 4u;
    }
    if (psize_out && link_cnt < 32u) {
        psize_loc = max_nonpos_loc;
        links[link_cnt++] = LinkEntry{psize_out->reg_id, 0x1u,
                                      static_cast<uint8_t>(psize_loc)};
        max_nonpos_loc += 1u;
    }
    if (layer_out && layer_loc == 0xffu && link_cnt < 32u) {
        layer_loc = max_nonpos_loc;
        links[link_cnt++] = LinkEntry{layer_out->reg_id, 0x1u,
                                      static_cast<uint8_t>(layer_loc)};
        max_nonpos_loc += 1u;
    } else if (layer_loc == 0xffu && vs.writes_layer && vs.layer_vpc_loc != 0xffu) {
        layer_loc = vs.layer_vpc_loc;
    }
    if (viewport_out && viewport_loc == 0xffu && link_cnt < 32u) {
        viewport_loc = max_nonpos_loc;
        links[link_cnt++] = LinkEntry{viewport_out->reg_id, 0x1u,
                                      static_cast<uint8_t>(viewport_loc)};
        max_nonpos_loc += 1u;
    } else if (viewport_loc == 0xffu && vs.writes_viewport && vs.viewport_vpc_loc != 0xffu) {
        viewport_loc = vs.viewport_vpc_loc;
    }
    uint32_t clip_mask = vs.clip_distance_mask;
    if (clip_out_03 && link_cnt < 32u) {
        const uint8_t cm = (clip_out_03->compmask != 0u) ? (clip_out_03->compmask & 0xfu) : 0x1u;
        clip_03_loc = max_nonpos_loc;
        links[link_cnt++] = LinkEntry{clip_out_03->reg_id, cm,
                                      static_cast<uint8_t>(clip_03_loc)};
        max_nonpos_loc += std::max<uint32_t>(1u, popcount4(cm));
        if (vs.clip_distance_mask == 0u) {
            clip_mask |= cm;
        }
    }
    if (clip_out_47 && link_cnt < 32u) {
        const uint8_t cm = (clip_out_47->compmask != 0u) ? (clip_out_47->compmask & 0xfu) : 0x1u;
        clip_47_loc = max_nonpos_loc;
        links[link_cnt++] = LinkEntry{clip_out_47->reg_id, cm,
                                      static_cast<uint8_t>(clip_47_loc)};
        max_nonpos_loc += std::max<uint32_t>(1u, popcount4(cm));
        if (vs.clip_distance_mask == 0u) {
            clip_mask |= (static_cast<uint32_t>(cm) << 4u);
        }
    }

    const uint32_t stride_in_vpc = max_nonpos_loc;
    const uint32_t num_nonpos_var =
        fs_has_varyings ? ((position_loc != 0xffu) ? position_loc : stride_in_vpc) : 0u;

    const uint32_t sp_out_regs = (link_cnt + 1u) / 2u;
    uint32_t sp_out_vals[16u]{};
    for (uint32_t i = 0; i < sp_out_regs; ++i) {
        const auto& a = links[i * 2u];
        uint32_t val = (a.regid) | ((a.compmask & 0xfu) << 8u);
        if (i * 2u + 1u < link_cnt) {
            const auto& b = links[i * 2u + 1u];
            val |= (static_cast<uint32_t>(b.regid) << 16u) |
                   ((static_cast<uint32_t>(b.compmask) & 0xfu) << 24u);
        }
        sp_out_vals[i] = val;
    }
    if (sp_out_regs > 0u && !s.emit_regs(regs::kSpVsOutputBase, sp_out_vals, sp_out_regs)) {
        return false;
    }

    const uint32_t sp_vpc_dst_regs = (link_cnt + 3u) / 4u;
    uint32_t sp_vpc_dst_vals[8u]{};
    for (uint32_t i = 0; i < sp_vpc_dst_regs; ++i) {
        uint32_t val = 0u;
        for (uint32_t j = 0; j < 4u && (i * 4u + j) < link_cnt; ++j) {
            val |= static_cast<uint32_t>(links[i * 4u + j].loc) << (j * 8u);
        }
        sp_vpc_dst_vals[i] = val;
    }
    if (sp_vpc_dst_regs > 0u && !s.emit_regs(regs::kSpVsVpcDestBase, sp_vpc_dst_vals, sp_vpc_dst_regs)) {
        return false;
    }

    if (!s.emit_reg(regs::kSpVsOutputCntl, link_cnt & 0x3fu)) return false;
    if (!s.emit_reg(regs::kVpcVsCntl,
                    (stride_in_vpc & 0xffu) | ((position_loc & 0xffu) << 8u) |
                        ((psize_loc & 0xffu) << 16u))) {
        return false;
    }
    const uint32_t pc_vs_cntl =
        (stride_in_vpc & 0xffu) |
        ((psize_loc != 0xffu) ? (1u << 8u) /* PSIZE */ : 0u) |
        ((layer_loc != 0xffu) ? (1u << 9u) /* LAYER */ : 0u) |
        ((viewport_loc != 0xffu) ? (1u << 10u) /* VIEW */ : 0u) |
        ((clip_mask & 0xffu) << 16u);
    if (!s.emit_reg(regs::kPcVsCntl, pc_vs_cntl)) {
        return false;
    }
    if (!s.emit_reg(regs::kVpcPsCntl,
                    (num_nonpos_var & 0xffu) | (0xffu << 8u) |
                        ((fs_has_varyings ? 1u : 0u) << 16u) | (0xffu << 24u))) {
        return false;
    }
    if (!s.emit_regs(regs::kVpcVaryingInterpModeBase, interp_mode, 8u)) return false;
    if (!s.emit_regs(regs::kVpcVaryingReplaceModeBase, replace_mode, 8u)) return false;
    // Note: VPC_REPLACE_MODE_CNTL (0x9236) is `usage="cmd"` (initialized to 0 in emit_3d_static_init);
    // do NOT emit it inside emit_bind_pipeline_core because this stream is baked into SDS!
    const uint32_t lm_disable[4] = {~varmask[0], ~varmask[1], ~varmask[2], ~varmask[3]};
    if (!s.emit_regs(regs::kVpcVaryingLmTransferCntlBase, lm_disable, 4u)) return false;

    const uint32_t clip_cntl = (clip_mask & 0xffu) |
                               ((clip_03_loc & 0xffu) << 8u) |
                               ((clip_47_loc & 0xffu) << 16u);
    const uint32_t siv_cntl = (layer_loc & 0xffu) |
                              ((viewport_loc & 0xffu) << 8u) |
                              (0xffu << 16u);
    const uint32_t gras_siv_cntl =
        ((layer_loc != 0xffu) ? 1u /* WRITES_LAYER */ : 0u) |
        ((viewport_loc != 0xffu) ? (1u << 1u) /* WRITES_VIEW */ : 0u);
    if (!s.emit_reg(regs::kVpcVsClipCullCntl, clip_cntl)) return false;
    if (!s.emit_reg(regs::kVpcVsClipCullCntlV2, clip_cntl)) return false;
    if (!s.emit_reg(regs::kVpcVsSivCntl, siv_cntl)) return false;
    if (!s.emit_reg(regs::kVpcVsSivCntlV2, siv_cntl)) return false;
    if (!s.emit_reg(regs::kGrasClVsClipCullDistance, clip_mask & 0xffu)) return false;
    if (!s.emit_reg(regs::kGrasSuVsSivCntl, gras_siv_cntl)) return false;

    // 3. SP Vertex & Fragment program registers + cache prefetch.
    if (!s.emit_reg(regs::kSpVsCntl0, encode_sp_xs_cntl0(vs, true))) return false;
    if (!s.emit_reg(regs::kSpVsProgramCounterOffset, 0u)) return false;
    if (!s.emit_reg64(regs::kSpVsBaseLo, pipe.vs_gpu_va)) return false;
    if (!s.emit_reg(regs::kSpVsPvtMemParam, 0u)) return false;
    if (!s.emit_reg64(regs::kSpVsPvtMemBaseLo, pipe.pvt_mem_gpu_va)) return false;
    if (!s.emit_reg(regs::kSpVsPvtMemSize, 0u)) return false;
    if (!s.emit_reg(regs::kSpVsTsize, (vs.tex_count > 0u || vs.sampler_count > 0u)
                                          ? std::max<uint32_t>(1u, vs.tex_count)
                                          : 0u)) return false;
    if (!s.emit_reg(regs::kSpVsInstrSize, vs.instrlen)) return false;
    if (!s.emit_reg(regs::kSpVsConfig, encode_sp_xs_config(vs))) return false;
    if (!s.emit_reg(regs::kSpVsConstConfig, encode_xs_const_config(vs, false))) return false;

    if (!s.emit_reg(regs::kSpPsCntl0, encode_sp_xs_cntl0(fs, false))) return false;
    const uint32_t sysval_regs =
        (fs.uses_bary ? 2u : 0u) +
        (fs.uses_bary_linear ? 2u : 0u) +
        (fs.uses_bary_centroid ? 2u : 0u) +
        (fs.uses_bary_linear_centroid ? 2u : 0u) +
        (fs.uses_bary_sample ? 2u : 0u) +
        (fs.uses_bary_linear_sample ? 2u : 0u) +
        (fs.uses_fragcoord ? 2u : 0u) +
        (fs.uses_fragcoord_zw ? 2u : 0u) +
        (fs.uses_front_facing ? 1u : 0u) +
        (fs.uses_sample_id ? 1u : 0u) +
        (fs.uses_sample_mask_in ? 1u : 0u) +
        (fs.uses_center_rhw ? 1u : 0u);
    if (!s.emit_reg(regs::kSpPsCntl1,
                    (sysval_regs & 0xffu) | (1u << 8u) /* DEFER_WAVE_ALLOC_DIS */ |
                        (1u << 9u) /* EVICT_BUF_MODE=1 */)) {
        return false;
    }
    const uint32_t ps_thrsz = fs_supports_thread128(fs) ? 1u /* THREAD128 */ : 0u /* THREAD64 */;
    if (!s.emit_reg(regs::kSpPsWaveCntl,
                    ps_thrsz | (fs_has_varyings ? 2u : 0u))) {
        return false;
    }
    if (!s.emit_reg(regs::kSpLbParamLimit, 0x7u)) return false;

    const uint32_t face_reg = fs.uses_front_facing ? fs.front_facing_reg_id : kUnusedRegId;
    const uint32_t sample_id_reg = fs.uses_sample_id ? fs.sample_id_reg_id : kUnusedRegId;
    const uint32_t sample_mask_reg = fs.uses_sample_mask_in ? fs.sample_mask_in_reg_id : kUnusedRegId;
    const uint32_t center_rhw_reg = fs.uses_center_rhw ? fs.center_rhw_reg_id : kUnusedRegId;
    const uint32_t ij_persp_pix = fs.uses_bary ? fs.bary_ij_reg_id : kUnusedRegId;
    const uint32_t ij_lin_pix =
        fs.uses_bary_linear ? (fs.bary_ij_linear_reg_id & 0xffu) : kUnusedRegId;
    const uint32_t ij_persp_cent = fs.uses_bary_centroid ? fs.bary_ij_centroid_reg_id : kUnusedRegId;
    const uint32_t ij_lin_cent =
        fs.uses_bary_linear_centroid ? fs.bary_ij_linear_centroid_reg_id : kUnusedRegId;
    const uint32_t ij_persp_samp = fs.uses_bary_sample ? fs.bary_ij_sample_reg_id : kUnusedRegId;
    const uint32_t ij_lin_samp =
        fs.uses_bary_linear_sample ? fs.bary_ij_linear_sample_reg_id : kUnusedRegId;
    const uint32_t xy_coord_reg = fs.uses_fragcoord ? fs.fragcoord_reg_id : kUnusedRegId;
    const uint32_t zw_coord_reg = fs.uses_fragcoord_zw ? fs.fragcoord_zw_reg_id : kUnusedRegId;
    const uint32_t prog_ids[4] = {
        (face_reg & 0xffu) | ((sample_id_reg & 0xffu) << 8u) |
            ((sample_mask_reg & 0xffu) << 16u) | ((center_rhw_reg & 0xffu) << 24u),
        (ij_persp_pix & 0xffu) | ((ij_lin_pix & 0xffu) << 8u) |
            ((ij_persp_cent & 0xffu) << 16u) | ((ij_lin_cent & 0xffu) << 24u),
        (ij_persp_samp & 0xffu) | ((ij_lin_samp & 0xffu) << 8u) |
            ((xy_coord_reg & 0xffu) << 16u) | ((zw_coord_reg & 0xffu) << 24u),
        0xfcfcu,
    };
    if (!s.emit_regs(regs::kSpRegProgId0, prog_ids, 4u)) return false;

    const uint32_t ij_bits =
        (fs.uses_bary ? (1u << 0u) /* IJ_PERSP_PIXEL */ : 0u) |
        (fs.uses_bary_centroid ? (1u << 1u) /* IJ_PERSP_CENTROID */ : 0u) |
        (fs.uses_bary_sample ? (1u << 2u) /* IJ_PERSP_SAMPLE */ : 0u) |
        (fs.uses_bary_linear ? (1u << 3u) /* IJ_LINEAR_PIXEL */ : 0u) |
        (fs.uses_bary_linear_centroid ? (1u << 4u) /* IJ_LINEAR_CENTROID */ : 0u) |
        (fs.uses_bary_linear_sample ? (1u << 5u) /* IJ_LINEAR_SAMPLE */ : 0u);
    const uint32_t coord_mask =
        (fs.uses_fragcoord ? (0x3u << 6u) : 0u) |
        (fs.uses_fragcoord_zw ? (0xcu << 6u) : 0u);
    const uint32_t interp_cntl =
        ij_bits | coord_mask |
        ((any_bary || has_point_coord) ? (1u << 10u) /* INTERP_EN */ : 0u);
    if (!s.emit_reg(regs::kRbInterpCntl, interp_cntl)) return false;
    const uint32_t gras_interp_cntl =
        ij_bits | coord_mask |
        (fs.uses_front_facing ? (1u << 10u) /* A740+ FACENESS */ : 0u) |
        (fs.uses_center_rhw ? (1u << 11u) /* A740+ CENTERRHW */ : 0u);
    if (!s.emit_reg(regs::kGrasClInterpCntl, gras_interp_cntl)) return false;

    const bool per_sample = fs.uses_sample_freq || fs.uses_sample_id ||
                            fs.uses_bary_sample || fs.uses_bary_linear_sample;
    const uint32_t fragcoord_sample_mode =
        per_sample ? 3u /* FRAGCOORD_SAMPLE */ : 0u /* FRAGCOORD_CENTER */;
    const uint32_t rb_ps_in =
        (fs.uses_sample_mask_in ? (1u << 0u) /* SAMPLEMASK */ : 0u) |
        (fs.uses_front_facing ? (1u << 2u) /* FACENESS */ : 0u) |
        (fs.uses_sample_id ? (1u << 3u) /* SAMPLEID */ : 0u) |
        ((fragcoord_sample_mode & 0x3u) << 4u) |
        (fs.uses_center_rhw ? (1u << 6u) /* CENTERRHW */ : 0u);
    if (!s.emit_reg(regs::kRbPsInputCntl, rb_ps_in)) return false;
    const uint32_t samplefreq_val = per_sample ? 1u : 0u;
    if (!s.emit_reg(regs::kRbPsSamplefreqCntl, samplefreq_val)) return false;
    if (!s.emit_reg(regs::kGrasLrzPsSamplefreqCntl, samplefreq_val)) return false;
    const uint32_t lrz_ps_in =
        (fs.uses_sample_id ? 1u /* SAMPLEID */ : 0u) |
        ((fragcoord_sample_mode & 0x3u) << 1u);
    if (!s.emit_reg(regs::kGrasLrzPsInputCntl, lrz_ps_in)) return false;

    if (!s.emit_reg(regs::kSpPsProgramCounterOffset, 0u)) return false;
    if (!s.emit_reg64(regs::kSpPsBaseLo, pipe.fs_gpu_va)) return false;
    if (!s.emit_reg(regs::kSpPsPvtMemParam, 0u)) return false;
    if (!s.emit_reg64(regs::kSpPsPvtMemBaseLo, pipe.pvt_mem_gpu_va)) return false;
    if (!s.emit_reg(regs::kSpPsPvtMemSize, 0u)) return false;
    if (!s.emit_reg(regs::kSpPsInstrSize, fs.instrlen)) return false;
    if (!s.emit_reg(regs::kSpPsTsize, (fs.tex_count > 0u || fs.sampler_count > 0u)
                                          ? std::max<uint32_t>(1u, fs.tex_count)
                                          : 0u)) return false;
    if (!s.emit_reg(regs::kSpPsConfig, encode_sp_xs_config(fs))) return false;
    if (!s.emit_reg(regs::kSpPsConstConfig, encode_xs_const_config(fs, true))) return false;
    // A7XX requires CONSTSLOTID=0x1ff and CONSTSLOTID4COORD=0x1ff when initial tex prefetch is
    // unused, plus IJ_WRITE_DISABLE (bit 3) when neither IJ_PERSP_PIXEL nor IJ_LINEAR_PIXEL is requested.
    const uint32_t init_tex_cntl =
        (!any_bary ? (1u << 3u) : 0u) | (0x1ffu << 6u) | (0x1ffu << 16u);
    if (!s.emit_reg(regs::kSpPsInitialTexLoadCntl, init_tex_cntl)) return false;
    // v71 (C2): Do NOT bake GRAS_SC_CNTL inside emit_bind_pipeline_core() / Group 0 SDS!
    // runtime.cpp emits kGrasScCntl inline in exact draw order so VSC tile replay (where Group 0
    // SDS has LOAD_IMMED stripped) never clobbers promoted SINGLE_PRIM_MODE=3 back to 0!
    if (pipe.uses_hw_rt) {
        // Adreno 750 requires MODE = 0 (0x200 = kCpMarkerShaderUsesRt) so active GMEM/VSC
        // render mode is never clobbered mid-bin.
        if (!emit_shader_uses_rt_marker(s, static_cast<RenderMode>(0u))) return false;
    }
    return true;
}

bool A750GraphicsEncoder::emit_bind_pipeline_core_binning(
    Pm4Stream& s, const GraphicsPipelineDesc& pipe) noexcept {
    if (!pipe.vertex_shader || pipe.vs_gpu_va == 0u) return false;
    const auto& vs = *pipe.vertex_shader;

    // 1. VFD fetch & decode instructions matching VS vfd_inputs + pipeline vertex_attrs.
    uint32_t vfd_count = 0u;
    uint32_t vfd_fetch[32u]{};
    uint32_t vfd_dest[16u]{};
    for (const auto& vin : vs.vfd_inputs) {
        if (vfd_count >= 16u) break;
        const VertexAttributeDesc* attr_desc = nullptr;
        for (uint32_t i = 0; i < pipe.vertex_attr_count; ++i) {
            if (pipe.vertex_attrs[i].location == vin.slot) {
                attr_desc = &pipe.vertex_attrs[i];
                break;
            }
        }
        if (!attr_desc) continue;

        A7xxFormat vfmt = A7xxFormat::Fmt32323232Float;
        ColorSwap vswap = ColorSwap::Wzyx;
        bool is_float = true;
        if (!map_vertex_format(attr_desc->format, &vfmt, &vswap, &is_float)) return false;

        const uint32_t instr = (attr_desc->buffer_index & 0x1fu) |
                               ((attr_desc->offset & 0xfffu) << 5u) |
                               (attr_desc->instanced ? (1u << 17u) : 0u) |
                               ((static_cast<uint32_t>(vfmt) & 0xffu) << 20u) |
                               ((static_cast<uint32_t>(vswap) & 0x3u) << 28u) |
                               (1u << 30u) | // A6XX_VFD_DECODE_INSTR_UNK30 (required by A6xx/A7xx VFD)
                               (is_float ? (1u << 31u) : 0u);
        const uint32_t dest =
            (vin.compmask & 0xfu) | ((static_cast<uint32_t>(vin.reg_id) & 0xffu) << 4u);
        vfd_fetch[vfd_count * 2u] = instr;
        vfd_fetch[vfd_count * 2u + 1u] =
            attr_desc->instanced ? std::max<uint32_t>(1u, attr_desc->step_rate)
                                 : attr_desc->step_rate;
        vfd_dest[vfd_count] = dest;
        ++vfd_count;
    }
    if (vfd_count > 0u) {
        if (!s.emit_regs(regs::kVfdFetchInstrBase, vfd_fetch, vfd_count * 2u)) return false;
        if (!s.emit_regs(regs::kVfdDestCntlBase, vfd_dest, vfd_count)) return false;
    }

    const uint32_t vtx_reg = vs.uses_vertex_id ? vs.vertex_id_reg_id : kUnusedRegId;
    const uint32_t inst_reg = vs.uses_instance_id ? vs.instance_id_reg_id : kUnusedRegId;
    const uint32_t view_reg = pipe.uses_view_id ? pipe.view_id_reg_id : kUnusedRegId;
    const uint32_t vfd_cntl[7] = {
        (vfd_count & 0x3fu) | ((vfd_count & 0x3fu) << 8u),
        (vtx_reg & 0xffu) | ((inst_reg & 0xffu) << 8u) |
            (static_cast<uint32_t>(kUnusedRegId) << 16u) | ((view_reg & 0xffu) << 24u),
        0xfcfcu,
        0xfcfcfcfcu,
        view_reg & 0xffu,
        0xfcfcu,
        0u,
    };
    if (!s.emit_regs(regs::kVfdCntl0, vfd_cntl, 7u)) return false;

    // 2. VS-only VPC linkage: export ONLY position, point_size, layer, viewport, and clip distances
    // (zero non-position FS varyings -> minimal VPC traffic and 0 FS varying state!).
    auto popcount4 = [](uint8_t m) noexcept -> uint32_t {
        uint32_t cnt = 0u;
        for (uint32_t c = 0u; c < 4u; ++c) {
            if ((m & (1u << c)) != 0u) ++cnt;
        }
        return cnt;
    };
    struct LinkEntry {
        uint8_t regid;
        uint8_t compmask;
        uint8_t loc;
    };
    LinkEntry links[8]{};
    uint32_t link_cnt = 0u;
    uint32_t next_loc = 0u;
    const compiler::IoRegBinding* pos_out = nullptr;
    const compiler::IoRegBinding* psize_out = nullptr;
    const compiler::IoRegBinding* layer_out = nullptr;
    const compiler::IoRegBinding* viewport_out = nullptr;
    const compiler::IoRegBinding* clip_out_03 = nullptr;
    const compiler::IoRegBinding* clip_out_47 = nullptr;
    for (const auto& vout : vs.vpc_outputs) {
        if (vout.is_position) pos_out = &vout;
        else if (vout.is_point_size) psize_out = &vout;
        else if (vout.is_layer) layer_out = &vout;
        else if (vout.is_viewport) viewport_out = &vout;
        else if (vout.is_clip_distance) {
            if (!clip_out_03) clip_out_03 = &vout;
            else if (!clip_out_47) clip_out_47 = &vout;
        }
    }
    uint32_t position_loc = 0xffu;
    uint32_t psize_loc = 0xffu;
    uint32_t layer_loc = 0xffu;
    uint32_t viewport_loc = 0xffu;
    uint32_t clip_03_loc = 0xffu;
    uint32_t clip_47_loc = 0xffu;
    if (pos_out) {
        position_loc = next_loc;
        links[link_cnt++] = LinkEntry{pos_out->reg_id, pos_out->compmask,
                                      static_cast<uint8_t>(position_loc)};
        next_loc += 4u;
    } else {
        links[link_cnt++] = LinkEntry{0u, 0x1u, 0u};
        next_loc = 4u;
    }
    if (psize_out && link_cnt < 8u) {
        psize_loc = next_loc;
        links[link_cnt++] = LinkEntry{psize_out->reg_id, 0x1u, static_cast<uint8_t>(psize_loc)};
        next_loc += 1u;
    }
    if (layer_out && link_cnt < 8u) {
        layer_loc = next_loc;
        links[link_cnt++] = LinkEntry{layer_out->reg_id, 0x1u, static_cast<uint8_t>(layer_loc)};
        next_loc += 1u;
    }
    if (viewport_out && link_cnt < 8u) {
        viewport_loc = next_loc;
        links[link_cnt++] = LinkEntry{viewport_out->reg_id, 0x1u, static_cast<uint8_t>(viewport_loc)};
        next_loc += 1u;
    }
    uint32_t clip_mask = vs.clip_distance_mask;
    if (clip_out_03 && link_cnt < 8u) {
        const uint8_t cm = (clip_out_03->compmask != 0u) ? (clip_out_03->compmask & 0xfu) : 0x1u;
        clip_03_loc = next_loc;
        links[link_cnt++] = LinkEntry{clip_out_03->reg_id, cm, static_cast<uint8_t>(clip_03_loc)};
        next_loc += std::max<uint32_t>(1u, popcount4(cm));
        if (vs.clip_distance_mask == 0u) clip_mask |= cm;
    }
    if (clip_out_47 && link_cnt < 8u) {
        const uint8_t cm = (clip_out_47->compmask != 0u) ? (clip_out_47->compmask & 0xfu) : 0x1u;
        clip_47_loc = next_loc;
        links[link_cnt++] = LinkEntry{clip_out_47->reg_id, cm, static_cast<uint8_t>(clip_47_loc)};
        next_loc += std::max<uint32_t>(1u, popcount4(cm));
        if (vs.clip_distance_mask == 0u) clip_mask |= (static_cast<uint32_t>(cm) << 4u);
    }

    const uint32_t sp_out_regs = (link_cnt + 1u) / 2u;
    uint32_t sp_out_vals[4u]{};
    for (uint32_t i = 0u; i < sp_out_regs; ++i) {
        const auto& a = links[i * 2u];
        uint32_t val = (a.regid) | ((a.compmask & 0xfu) << 8u);
        if (i * 2u + 1u < link_cnt) {
            const auto& b = links[i * 2u + 1u];
            val |= (static_cast<uint32_t>(b.regid) << 16u) |
                   ((static_cast<uint32_t>(b.compmask) & 0xfu) << 24u);
        }
        sp_out_vals[i] = val;
    }
    if (!s.emit_regs(regs::kSpVsOutputBase, sp_out_vals, sp_out_regs)) return false;

    const uint32_t sp_vpc_dst_regs = (link_cnt + 3u) / 4u;
    uint32_t sp_vpc_dst_vals[2u]{};
    for (uint32_t i = 0u; i < sp_vpc_dst_regs; ++i) {
        uint32_t val = 0u;
        for (uint32_t j = 0u; j < 4u && (i * 4u + j) < link_cnt; ++j) {
            val |= static_cast<uint32_t>(links[i * 4u + j].loc) << (j * 8u);
        }
        sp_vpc_dst_vals[i] = val;
    }
    if (!s.emit_regs(regs::kSpVsVpcDestBase, sp_vpc_dst_vals, sp_vpc_dst_regs)) return false;

    if (!s.emit_reg(regs::kSpVsOutputCntl, link_cnt & 0x3fu)) return false;
    if (!s.emit_reg(regs::kVpcVsCntl,
                    (next_loc & 0xffu) | ((position_loc & 0xffu) << 8u) |
                        ((psize_loc & 0xffu) << 16u))) {
        return false;
    }
    const uint32_t pc_vs_cntl =
        (next_loc & 0xffu) |
        ((psize_loc != 0xffu) ? (1u << 8u) : 0u) |
        ((layer_loc != 0xffu) ? (1u << 9u) : 0u) |
        ((viewport_loc != 0xffu) ? (1u << 10u) : 0u) |
        ((clip_mask & 0xffu) << 16u);
    if (!s.emit_reg(regs::kPcVsCntl, pc_vs_cntl)) return false;
    if (!s.emit_reg(regs::kVpcPsCntl, (0xffu << 8u) | (0xffu << 24u))) return false;
    const uint32_t lm_all_dis[4] = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
    if (!s.emit_regs(regs::kVpcVaryingLmTransferCntlBase, lm_all_dis, 4u)) return false;

    const uint32_t clip_cntl = (clip_mask & 0xffu) |
                               ((clip_03_loc & 0xffu) << 8u) |
                               ((clip_47_loc & 0xffu) << 16u);
    const uint32_t siv_cntl = (layer_loc & 0xffu) |
                              ((viewport_loc & 0xffu) << 8u) |
                              (0xffu << 16u);
    const uint32_t gras_siv_cntl =
        ((layer_loc != 0xffu) ? 1u : 0u) | ((viewport_loc != 0xffu) ? (1u << 1u) : 0u);
    if (!s.emit_reg(regs::kVpcVsClipCullCntl, clip_cntl)) return false;
    if (!s.emit_reg(regs::kVpcVsClipCullCntlV2, clip_cntl)) return false;
    if (!s.emit_reg(regs::kVpcVsSivCntl, siv_cntl)) return false;
    if (!s.emit_reg(regs::kVpcVsSivCntlV2, siv_cntl)) return false;
    if (!s.emit_reg(regs::kGrasClVsClipCullDistance, clip_mask & 0xffu)) return false;
    if (!s.emit_reg(regs::kGrasSuVsSivCntl, gras_siv_cntl)) return false;

    // 3. SP_VS program registers ONLY (FS/RB/LRZ/Blend/SRGB are disabled ONCE in
    // emit_begin_vsc_binning before VSC_BINNING_START, keeping Group 1 BINNING SDS 100% VS-pure!).
    if (!s.emit_reg(regs::kSpVsCntl0, encode_sp_xs_cntl0(vs, true))) return false;
    if (!s.emit_reg(regs::kSpVsProgramCounterOffset, 0u)) return false;
    if (!s.emit_reg64(regs::kSpVsBaseLo, pipe.vs_gpu_va)) return false;
    if (!s.emit_reg(regs::kSpVsPvtMemParam, 0u)) return false;
    if (!s.emit_reg64(regs::kSpVsPvtMemBaseLo, pipe.pvt_mem_gpu_va)) return false;
    if (!s.emit_reg(regs::kSpVsPvtMemSize, 0u)) return false;
    if (!s.emit_reg(regs::kSpVsTsize, (vs.tex_count > 0u || vs.sampler_count > 0u)
                                          ? std::max<uint32_t>(1u, vs.tex_count)
                                          : 0u)) return false;
    if (!s.emit_reg(regs::kSpVsInstrSize, vs.instrlen)) return false;
    if (!s.emit_reg(regs::kSpVsConfig, encode_sp_xs_config(vs))) return false;
    if (!s.emit_reg(regs::kSpVsConstConfig, encode_xs_const_config(vs, false))) return false;
    if (vs.uses_hw_rt) {
        if (!emit_shader_uses_rt_marker(s, static_cast<RenderMode>(0u))) return false;
    }
    return true;
}

bool A750GraphicsEncoder::filter_vsc_binning_ib2(const uint32_t* src_dwords,
                                                 size_t src_count,
                                                 Pm4Stream& dst,
                                                 StageDwordsFn stage_fn,
                                                 void* stage_ctx,
                                                 VscSdsRewriteState* state) noexcept {
    if (!src_dwords || src_count == 0u) return true;
    VscSdsRewriteState local_state{};
    VscSdsRewriteState& st = state ? *state : local_state;

    auto is_vs_tex_reg = [](uint16_t reg) noexcept -> bool {
        return reg == regs::kSpVsSamplerBaseLo ||
               reg == static_cast<uint16_t>(regs::kSpVsSamplerBaseLo + 1u) ||
               reg == regs::kSpVsTexMemObjBaseLo ||
               reg == static_cast<uint16_t>(regs::kSpVsTexMemObjBaseLo + 1u) ||
               reg == regs::kSpVsTsize;
    };
    auto keep_reg = [](uint16_t reg) noexcept -> bool {
        // GRAS_CL (except GRAS_CL_INTERP_CNTL = 0x8005)
        if (reg >= 0x8000u && reg <= 0x808fu) return reg != regs::kGrasClInterpCntl;
        // GRAS_SU geometry/cull/point/poly_offset/siv (strip depth/stencil/render_cntl)
        if (reg == regs::kGrasSuCntl || reg == regs::kGrasSuPointMinmax ||
            reg == regs::kGrasSuPointSize ||
            (reg >= regs::kGrasSuPolyOffsetScale && reg <= regs::kGrasSuPolyOffsetClamp) ||
            reg == regs::kGrasSuConservativeRasCntl || reg == regs::kGrasSuVsSivCntl) {
            return true;
        }
        // GRAS_SC MSAA + screen/viewport scissors (strip GRAS_SC_CNTL, BIN_CNTL, WINDOW_SCISSOR)
        if ((reg >= regs::kGrasScRasMsaaCntl && reg <= regs::kGrasScProgrammableMsaaPos1) ||
            (reg >= regs::kGrasScScreenScissorCntl && reg <= 0x80efu)) {
            return true;
        }
        // LRZ Phase-2: keep per-draw GRAS_LRZ_CNTL (0x8100) + GRAS_LRZ_CNTL2 (0x810b) in VSC
        // binning so opaque/stencil-tag draws write LRZ + FC_ENABLE while alpha-tested/blended/disabled
        // draws switch LRZ_WRITE / DIR_WRITE / ENABLE per draw!
        if (reg == regs::kGrasLrzCntl || reg == regs::kGrasLrzCntl2) return true;
        // VPC raster/stream/stereo/clip/siv
        if (reg == regs::kVpcVsClipCullCntl || reg == regs::kVpcVsSivCntl ||
            reg == regs::kVpcRastStreamCntl || reg == regs::kVpcRastCntl ||
            reg == regs::kVpcPcCntl || reg == regs::kVpcStereoRenderingViewmask ||
            reg == regs::kVpcStereoRenderingCntl || reg == regs::kVpcPsRastCntl ||
            reg == regs::kVpcVsClipCullCntlV2 || reg == regs::kVpcVsSivCntlV2 ||
            reg == regs::kVpcRastStreamCntlV2) {
            return true;
        }
        // PC geometry/restart/rast/stereo (strip PC_PS_CNTL = 0x9806)
        if (reg >= 0x9800u && reg <= 0x9b0fu) return reg != regs::kPcPsCntl;
        // VFD (strip VFD_RENDER_MODE = 0xa007 owned by emit_begin_vsc_binning)
        if (reg >= 0xa000u && reg <= 0xa0ffu) return reg != regs::kVfdRenderMode;
        // SP_VS (bases/samplers/textures)
        if (reg >= 0xa800u && reg <= 0xa8afu) return true;
        // SP_GFX_BINDLESS_BASE / INVALIDATE (used if VS samples bindless)
        if (reg == regs::kSpGfxBindlessInvalidate ||
            (reg >= regs::kSpGfxBindlessBase && reg <= regs::kSpGfxBindlessBase + 15u)) {
            return true;
        }
        return false;
    };

    auto record_stage_consts = [](VscSdsRewriteState::StageConsts& sc,
                                  const uint32_t* pkt,
                                  uint32_t pkt_dw) noexcept -> bool {
        if (pkt_dw < 2u) return false;
        const uint32_t w0 = pkt[1];
        const uint32_t dst_off = w0 & 0x3fffu;
        const uint32_t stype = (w0 >> 14u) & 0x3u;
        if (stype == 2u /* ST6_UBO */ && dst_off < 16u && pkt_dw <= 12u) {
            auto& slot = sc.ubos[dst_off];
            slot.valid = true;
            slot.dwords = static_cast<uint8_t>(pkt_dw);
            std::memcpy(slot.data, pkt, pkt_dw * sizeof(uint32_t));
        } else {
            if (dst_off == 0u) sc.other_pkts.clear();
            sc.other_pkts.insert(sc.other_pkts.end(), pkt, pkt + pkt_dw);
        }
        sc.dirty = true;
        return true;
    };
    auto record_stage_tex_reg = [](VscSdsRewriteState::StageTex& tx,
                                   uint16_t reg,
                                   uint32_t val,
                                   uint16_t samp_lo_reg,
                                   uint16_t tex_lo_reg,
                                   uint16_t tsize_reg) noexcept {
        if (reg == samp_lo_reg) {
            tx.has_samp_lo = true;
            tx.samp_lo = val;
        } else if (reg == static_cast<uint16_t>(samp_lo_reg + 1u)) {
            tx.has_samp_hi = true;
            tx.samp_hi = val;
        } else if (reg == tex_lo_reg) {
            tx.has_tex_lo = true;
            tx.tex_lo = val;
        } else if (reg == static_cast<uint16_t>(tex_lo_reg + 1u)) {
            tx.has_tex_hi = true;
            tx.tex_hi = val;
        } else if (reg == tsize_reg) {
            tx.has_tsize = true;
            tx.tsize = val;
        }
        tx.dirty = true;
    };
    auto record_stage_tex_pkt = [](VscSdsRewriteState::StageTex& tx,
                                   const uint32_t* pkt,
                                   uint32_t pkt_dw) noexcept -> bool {
        if (pkt_dw < 2u || pkt_dw > 12u) return false;
        const uint32_t stype = (pkt[1] >> 14u) & 0x3u;
        auto& dst_pkt = (stype == 0u /* ST6_SHADER = samplers */) ? tx.samp_pkt : tx.tex_pkt;
        dst_pkt.valid = true;
        dst_pkt.dwords = static_cast<uint8_t>(pkt_dw);
        std::memcpy(dst_pkt.data, pkt, pkt_dw * sizeof(uint32_t));
        tx.dirty = true;
        return true;
    };

    auto flush_bin_sds_groups = [&]() noexcept -> bool {
        if (!stage_fn) return true;
        // Group 2: VS UBO / constants (cumulative across same-pipeline draws)
        if (st.vs_consts.dirty && st.vs_consts.has_any()) {
            uint32_t buf[256];
            Pm4Stream gs(buf, 256u);
            for (const auto& u : st.vs_consts.ubos) {
                if (u.valid && !gs.emit_raw_block(u.data, u.dwords)) return false;
            }
            if (!st.vs_consts.other_pkts.empty() &&
                !gs.emit_raw_block(st.vs_consts.other_pkts.data(), st.vs_consts.other_pkts.size())) {
                return false;
            }
            if (gs.overflowed() || gs.size_dwords() == 0u) return false;
            const uint64_t va = stage_fn(stage_ctx, gs.data(), gs.size_dwords());
            if (va == 0ull) return false;
            if (!dst.emit_set_draw_state(2u, 0x1u /* BINNING */, va,
                                         static_cast<uint16_t>(gs.size_dwords()), false)) {
                return false;
            }
            st.vs_consts.dirty = false;
        } else if (st.pipe_switched && !st.vs_consts.has_any()) {
            if (!dst.emit_set_draw_state(2u, 0x1u, 0ull, 0u, false)) return false;
        }
        // Group 3: VS tex / samplers (cumulative across same-pipeline draws)
        if (st.vs_tex.dirty && st.vs_tex.has_any()) {
            uint32_t buf[256];
            Pm4Stream gs(buf, 256u);
            if (st.vs_tex.has_samp_lo && !gs.emit_reg(regs::kSpVsSamplerBaseLo, st.vs_tex.samp_lo)) {
                return false;
            }
            if (st.vs_tex.has_samp_hi &&
                !gs.emit_reg(static_cast<uint16_t>(regs::kSpVsSamplerBaseLo + 1u), st.vs_tex.samp_hi)) {
                return false;
            }
            if (st.vs_tex.has_tex_lo && !gs.emit_reg(regs::kSpVsTexMemObjBaseLo, st.vs_tex.tex_lo)) {
                return false;
            }
            if (st.vs_tex.has_tex_hi &&
                !gs.emit_reg(static_cast<uint16_t>(regs::kSpVsTexMemObjBaseLo + 1u), st.vs_tex.tex_hi)) {
                return false;
            }
            if (st.vs_tex.has_tsize && !gs.emit_reg(regs::kSpVsTsize, st.vs_tex.tsize)) return false;
            if (st.vs_tex.samp_pkt.valid &&
                !gs.emit_raw_block(st.vs_tex.samp_pkt.data, st.vs_tex.samp_pkt.dwords)) {
                return false;
            }
            if (st.vs_tex.tex_pkt.valid &&
                !gs.emit_raw_block(st.vs_tex.tex_pkt.data, st.vs_tex.tex_pkt.dwords)) {
                return false;
            }
            if (gs.overflowed() || gs.size_dwords() == 0u) return false;
            const uint64_t va = stage_fn(stage_ctx, gs.data(), gs.size_dwords());
            if (va == 0ull) return false;
            if (!dst.emit_set_draw_state(3u, 0x1u /* BINNING */, va,
                                         static_cast<uint16_t>(gs.size_dwords()), false)) {
                return false;
            }
            st.vs_tex.dirty = false;
        } else if (st.pipe_switched && !st.vs_tex.has_any()) {
            if (!dst.emit_set_draw_state(3u, 0x1u, 0ull, 0u, false)) return false;
        }
        st.pipe_switched = false;
        return true;
    };

    for (size_t idx = 0u; idx < src_count;) {
        const uint32_t hdr = src_dwords[idx];
        const uint32_t ptype = hdr >> 28u;
        if (ptype == 4u) {
            const uint32_t cnt = hdr & 0x7fu;
            const uint16_t base_reg = static_cast<uint16_t>((hdr >> 8u) & 0x7ffffu);
            if (idx + 1u + cnt > src_count) return false;
            bool all_inline_keep = true;
            bool any_keep = false;
            for (uint32_t k = 0u; k < cnt; ++k) {
                const uint16_t r = static_cast<uint16_t>(base_reg + k);
                const bool k_keep =
                    keep_reg(r) ||
                    (r == regs::kSpUpdateCntl && ((src_dwords[idx + 1u + k] & ~0x01fe0000u) == 0u));
                if (k_keep) {
                    any_keep = true;
                    if (stage_fn && is_vs_tex_reg(r)) all_inline_keep = false;
                } else {
                    all_inline_keep = false;
                }
            }
            if (all_inline_keep && cnt > 0u) {
                if (!dst.emit_raw_block(src_dwords + idx, 1u + cnt)) return false;
            } else if (any_keep) {
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint16_t r = static_cast<uint16_t>(base_reg + k);
                    const uint32_t val = src_dwords[idx + 1u + k];
                    const bool k_keep =
                        keep_reg(r) || (r == regs::kSpUpdateCntl && ((val & ~0x01fe0000u) == 0u));
                    if (!k_keep) continue;
                    if (stage_fn && is_vs_tex_reg(r)) {
                        record_stage_tex_reg(st.vs_tex, r, val, regs::kSpVsSamplerBaseLo,
                                             regs::kSpVsTexMemObjBaseLo, regs::kSpVsTsize);
                    } else {
                        if (!dst.emit_reg(r, val)) return false;
                    }
                }
            }
            idx += 1u + cnt;
        } else if (ptype == 7u) {
            const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
            const uint32_t cnt = hdr & 0x7fffu;
            if (idx + 1u + cnt > src_count) return false;
            if (opc == static_cast<uint8_t>(Pm4Opcode::CP_LOAD_STATE6_GEOM)) {
                if (stage_fn && cnt >= 1u) {
                    const uint32_t sb = (src_dwords[idx + 1u] >> 18u) & 0xfu;
                    if (sb == 0u /* SB6_VS_TEX */) {
                        if (!record_stage_tex_pkt(st.vs_tex, src_dwords + idx, 1u + cnt)) return false;
                    } else {
                        if (!record_stage_consts(st.vs_consts, src_dwords + idx, 1u + cnt)) return false;
                    }
                } else {
                    if (!dst.emit_raw_block(src_dwords + idx, 1u + cnt)) return false;
                }
            } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_DRAW_STATE)) {
                if (cnt >= 3u) {
                    const uint32_t w0 = src_dwords[idx + 1u];
                    const bool dis_all = (w0 & (1u << 18u)) != 0u;
                    const bool binning_en = (w0 & (1u << 20u)) != 0u;
                    if (dis_all) {
                        if (!dst.emit_raw_block(src_dwords + idx, 1u + cnt)) return false;
                        st.clear_all();
                    } else if (binning_en) {
                        if (!dst.emit_raw(hdr)) return false;
                        const uint32_t w0_clean =
                            stage_fn ? (w0 & ~(1u << 19u))
                                     : (w0 | (1u << 19u) | (0x7u << 20u));
                        if (!dst.emit_raw(w0_clean)) return false;
                        if (!dst.emit_raw_block(src_dwords + idx + 2u, cnt - 1u)) return false;
                        st.vs_consts.clear();
                        st.vs_tex.clear();
                        st.pipe_switched = true;
                    }
                }
            } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET) ||
                       opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDIRECT) ||
                       opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_INDIRECT) ||
                       opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDIRECT_MULTI)) {
                if (!flush_bin_sds_groups()) return false;
                if (!dst.emit_raw(hdr)) return false;
                if (cnt >= 1u) {
                    const uint32_t init = src_dwords[idx + 1u] & ~(0x3u << 8u);
                    if (!dst.emit_raw(init)) return false;
                    if (cnt > 1u && !dst.emit_raw_block(src_dwords + idx + 2u, cnt - 1u)) {
                        return false;
                    }
                }
                ++st.emitted_draws;
            }
            idx += 1u + cnt;
        } else {
            ++idx;
        }
    }
    if (stage_fn && (st.vs_consts.dirty || st.vs_tex.dirty || st.pipe_switched)) {
        if (!flush_bin_sds_groups()) return false;
    }
    return true;
}

bool A750GraphicsEncoder::build_vsc_tile_replay_ib2(const uint32_t* src_dwords,
                                                    size_t src_count,
                                                    Pm4Stream& dst,
                                                    StageDwordsFn stage_fn,
                                                    void* stage_ctx,
                                                    VscSdsRewriteState* state) noexcept {
    if (!src_dwords || src_count == 0u) return true;
    if (!stage_fn) return false;
    VscSdsRewriteState local_state{};
    VscSdsRewriteState& st = state ? *state : local_state;

    auto is_vs_tex_reg = [](uint16_t reg) noexcept -> bool {
        return reg == regs::kSpVsSamplerBaseLo ||
               reg == static_cast<uint16_t>(regs::kSpVsSamplerBaseLo + 1u) ||
               reg == regs::kSpVsTexMemObjBaseLo ||
               reg == static_cast<uint16_t>(regs::kSpVsTexMemObjBaseLo + 1u) ||
               reg == regs::kSpVsTsize;
    };
    auto is_fs_tex_reg = [](uint16_t reg) noexcept -> bool {
        return reg == regs::kSpPsSamplerBaseLo ||
               reg == static_cast<uint16_t>(regs::kSpPsSamplerBaseLo + 1u) ||
               reg == regs::kSpPsTexMemObjBaseLo ||
               reg == static_cast<uint16_t>(regs::kSpPsTexMemObjBaseLo + 1u) ||
               reg == regs::kSpPsTsize;
    };
    auto is_uav_reg = [](uint16_t reg) noexcept -> bool {
        return reg == regs::kSpGfxUavBaseLo ||
               reg == static_cast<uint16_t>(regs::kSpGfxUavBaseLo + 1u) ||
               reg == regs::kSpGfxUsize;
    };
    auto record_stage_consts = [](VscSdsRewriteState::StageConsts& sc,
                                  const uint32_t* pkt,
                                  uint32_t pkt_dw) noexcept -> bool {
        if (pkt_dw < 2u) return false;
        const uint32_t w0 = pkt[1];
        const uint32_t dst_off = w0 & 0x3fffu;
        const uint32_t stype = (w0 >> 14u) & 0x3u;
        if (stype == 2u /* ST6_UBO */ && dst_off < 16u && pkt_dw <= 12u) {
            auto& slot = sc.ubos[dst_off];
            slot.valid = true;
            slot.dwords = static_cast<uint8_t>(pkt_dw);
            std::memcpy(slot.data, pkt, pkt_dw * sizeof(uint32_t));
        } else {
            if (dst_off == 0u) sc.other_pkts.clear();
            sc.other_pkts.insert(sc.other_pkts.end(), pkt, pkt + pkt_dw);
        }
        sc.dirty = true;
        return true;
    };
    auto record_stage_tex_reg = [](VscSdsRewriteState::StageTex& tx,
                                   uint16_t reg,
                                   uint32_t val,
                                   uint16_t samp_lo_reg,
                                   uint16_t tex_lo_reg,
                                   uint16_t tsize_reg) noexcept {
        if (reg == samp_lo_reg) {
            tx.has_samp_lo = true;
            tx.samp_lo = val;
        } else if (reg == static_cast<uint16_t>(samp_lo_reg + 1u)) {
            tx.has_samp_hi = true;
            tx.samp_hi = val;
        } else if (reg == tex_lo_reg) {
            tx.has_tex_lo = true;
            tx.tex_lo = val;
        } else if (reg == static_cast<uint16_t>(tex_lo_reg + 1u)) {
            tx.has_tex_hi = true;
            tx.tex_hi = val;
        } else if (reg == tsize_reg) {
            tx.has_tsize = true;
            tx.tsize = val;
        }
        tx.dirty = true;
    };
    auto record_stage_tex_pkt = [](VscSdsRewriteState::StageTex& tx,
                                   const uint32_t* pkt,
                                   uint32_t pkt_dw) noexcept -> bool {
        if (pkt_dw < 2u || pkt_dw > 12u) return false;
        const uint32_t stype = (pkt[1] >> 14u) & 0x3u;
        auto& dst_pkt = (stype == 0u /* ST6_SHADER = samplers */) ? tx.samp_pkt : tx.tex_pkt;
        dst_pkt.valid = true;
        dst_pkt.dwords = static_cast<uint8_t>(pkt_dw);
        std::memcpy(dst_pkt.data, pkt, pkt_dw * sizeof(uint32_t));
        tx.dirty = true;
        return true;
    };

    auto flush_tile_sds_groups = [&]() noexcept -> bool {
        auto emit_consts_grp = [&](uint32_t gid, VscSdsRewriteState::StageConsts& sc) noexcept -> bool {
            if (sc.dirty && sc.has_any()) {
                uint32_t buf[256];
                Pm4Stream gs(buf, 256u);
                for (const auto& u : sc.ubos) {
                    if (u.valid && !gs.emit_raw_block(u.data, u.dwords)) return false;
                }
                if (!sc.other_pkts.empty() &&
                    !gs.emit_raw_block(sc.other_pkts.data(), sc.other_pkts.size())) {
                    return false;
                }
                if (gs.overflowed() || gs.size_dwords() == 0u) return false;
                const uint64_t va = stage_fn(stage_ctx, gs.data(), gs.size_dwords());
                if (va == 0ull) return false;
                if (!dst.emit_set_draw_state(gid, 0x6u /* GMEM|SYSMEM */, va,
                                             static_cast<uint16_t>(gs.size_dwords()), false)) {
                    return false;
                }
                sc.dirty = false;
            } else if (st.pipe_switched && !sc.has_any()) {
                if (!dst.emit_set_draw_state(gid, 0x6u, 0ull, 0u, false)) return false;
            }
            return true;
        };
        auto emit_tex_grp = [&](uint32_t gid, VscSdsRewriteState::StageTex& tx,
                                uint16_t samp_lo_reg, uint16_t tex_lo_reg,
                                uint16_t tsize_reg) noexcept -> bool {
            if (tx.dirty && tx.has_any()) {
                uint32_t buf[256];
                Pm4Stream gs(buf, 256u);
                if (tx.has_samp_lo && !gs.emit_reg(samp_lo_reg, tx.samp_lo)) return false;
                if (tx.has_samp_hi &&
                    !gs.emit_reg(static_cast<uint16_t>(samp_lo_reg + 1u), tx.samp_hi)) {
                    return false;
                }
                if (tx.has_tex_lo && !gs.emit_reg(tex_lo_reg, tx.tex_lo)) return false;
                if (tx.has_tex_hi &&
                    !gs.emit_reg(static_cast<uint16_t>(tex_lo_reg + 1u), tx.tex_hi)) {
                    return false;
                }
                if (tx.has_tsize && !gs.emit_reg(tsize_reg, tx.tsize)) return false;
                if (tx.samp_pkt.valid && !gs.emit_raw_block(tx.samp_pkt.data, tx.samp_pkt.dwords)) {
                    return false;
                }
                if (tx.tex_pkt.valid && !gs.emit_raw_block(tx.tex_pkt.data, tx.tex_pkt.dwords)) {
                    return false;
                }
                if (gs.overflowed() || gs.size_dwords() == 0u) return false;
                const uint64_t va = stage_fn(stage_ctx, gs.data(), gs.size_dwords());
                if (va == 0ull) return false;
                if (!dst.emit_set_draw_state(gid, 0x6u /* GMEM|SYSMEM */, va,
                                             static_cast<uint16_t>(gs.size_dwords()), false)) {
                    return false;
                }
                tx.dirty = false;
            } else if (st.pipe_switched && !tx.has_any()) {
                if (!dst.emit_set_draw_state(gid, 0x6u, 0ull, 0u, false)) return false;
            }
            return true;
        };
        if (!emit_consts_grp(2u, st.vs_consts) ||
            !emit_tex_grp(3u, st.vs_tex, regs::kSpVsSamplerBaseLo, regs::kSpVsTexMemObjBaseLo,
                          regs::kSpVsTsize) ||
            !emit_consts_grp(4u, st.fs_consts) ||
            !emit_tex_grp(5u, st.fs_tex, regs::kSpPsSamplerBaseLo, regs::kSpPsTexMemObjBaseLo,
                          regs::kSpPsTsize)) {
            return false;
        }
        if (st.uav_dirty && !st.uav_stream.empty()) {
            const uint64_t va = stage_fn(stage_ctx, st.uav_stream.data(), st.uav_stream.size());
            if (va == 0ull) return false;
            if (!dst.emit_set_draw_state(6u, 0x6u /* GMEM|SYSMEM */, va,
                                         static_cast<uint16_t>(st.uav_stream.size()), false)) {
                return false;
            }
            st.uav_dirty = false;
        } else if (st.pipe_switched && st.uav_stream.empty()) {
            if (!dst.emit_set_draw_state(6u, 0x6u, 0ull, 0u, false)) return false;
        }
        st.pipe_switched = false;
        return true;
    };

    auto append_uav_reg = [&](uint16_t reg, uint32_t val) noexcept {
        if (reg == regs::kSpGfxUavBaseLo || (reg == regs::kSpGfxUsize && val == 0u)) {
            st.uav_stream.clear();
        }
        uint32_t tmp[4]{};
        Pm4Stream ts(tmp, 4u);
        (void)ts.emit_reg(reg, val);
        st.uav_stream.insert(st.uav_stream.end(), tmp, tmp + ts.size_dwords());
        st.uav_dirty = true;
    };

    for (size_t idx = 0u; idx < src_count;) {
        const uint32_t hdr = src_dwords[idx];
        const uint32_t ptype = hdr >> 28u;
        if (ptype == 4u) {
            const uint32_t cnt = hdr & 0x7fu;
            const uint16_t base_reg = static_cast<uint16_t>((hdr >> 8u) & 0x7ffffu);
            if (idx + 1u + cnt > src_count) return false;
            bool any_routed = false;
            for (uint32_t k = 0u; k < cnt; ++k) {
                const uint16_t r = static_cast<uint16_t>(base_reg + k);
                if (is_vs_tex_reg(r) || is_fs_tex_reg(r) || is_uav_reg(r) ||
                    (r == regs::kGrasLrzCntl &&
                     ((src_dwords[idx + 1u + k] & ((1u << 1u) | (1u << 8u))) != 0u)) ||
                    (!st.uav_stream.empty() &&
                     (r == regs::kSpGfxBindlessInvalidate ||
                      (r == regs::kSpUpdateCntl && ((src_dwords[idx + 1u + k] & ~0x01fe0000u) == 0u)) ||
                      (r >= static_cast<uint16_t>(regs::kSpGfxBindlessBase + 2u) &&
                       r <= static_cast<uint16_t>(regs::kSpGfxBindlessBase + 3u))))) {
                    any_routed = true;
                    break;
                }
            }
            if (!any_routed) {
                if (!dst.emit_raw_block(src_dwords + idx, 1u + cnt)) return false;
            } else {
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint16_t r = static_cast<uint16_t>(base_reg + k);
                    const uint32_t val = src_dwords[idx + 1u + k];
                    if (is_vs_tex_reg(r)) {
                        record_stage_tex_reg(st.vs_tex, r, val, regs::kSpVsSamplerBaseLo,
                                             regs::kSpVsTexMemObjBaseLo, regs::kSpVsTsize);
                    } else if (is_fs_tex_reg(r)) {
                        record_stage_tex_reg(st.fs_tex, r, val, regs::kSpPsSamplerBaseLo,
                                             regs::kSpPsTexMemObjBaseLo, regs::kSpPsTsize);
                    } else if (is_uav_reg(r) ||
                               (!st.uav_stream.empty() &&
                                (r == regs::kSpGfxBindlessInvalidate ||
                                 (r == regs::kSpUpdateCntl && ((val & ~0x01fe0000u) == 0u)) ||
                                 (r >= static_cast<uint16_t>(regs::kSpGfxBindlessBase + 2u) &&
                                  r <= static_cast<uint16_t>(regs::kSpGfxBindlessBase + 3u))))) {
                        append_uav_reg(r, val);
                    } else if (r == regs::kGrasLrzCntl) {
                        // Tile render reads VSC-populated LRZ strictly read-only (clear bit 1 LRZ_WRITE
                        // and bit 8 DIR_WRITE).
                        if (!dst.emit_reg(r, val & ~((1u << 1u) | (1u << 8u)))) return false;
                    } else {
                        if (!dst.emit_reg(r, val)) return false;
                    }
                }
            }
            idx += 1u + cnt;
        } else if (ptype == 7u) {
            const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
            const uint32_t cnt = hdr & 0x7fffu;
            if (idx + 1u + cnt > src_count) return false;
            if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_DRAW_STATE) && cnt == 3u) {
                const uint32_t w0 = src_dwords[idx + 1u];
                const bool dis_all = (w0 & (1u << 18u)) != 0u;
                const uint32_t emask = (w0 >> 20u) & 0x7u;
                if (dis_all) {
                    if (!dst.emit_raw_block(src_dwords + idx, 1u + cnt)) return false;
                    st.clear_all();
                } else if (emask == 0x1u) {
                    // Strip BINNING-only Group 1 SDS completely from GMEM tile replay IB2.
                } else {
                    if (!dst.emit_raw(hdr)) return false;
                    if (!dst.emit_raw(w0 & ~(1u << 19u))) return false;
                    if (!dst.emit_raw_block(src_dwords + idx + 2u, cnt - 1u)) return false;
                    st.clear_all();
                    st.pipe_switched = true;
                }
            } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_LOAD_STATE6_GEOM) && cnt >= 1u) {
                const uint32_t sb = (src_dwords[idx + 1u] >> 18u) & 0xfu;
                if (sb == 0u /* SB6_VS_TEX */) {
                    if (!record_stage_tex_pkt(st.vs_tex, src_dwords + idx, 1u + cnt)) return false;
                } else {
                    if (!record_stage_consts(st.vs_consts, src_dwords + idx, 1u + cnt)) return false;
                }
            } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_LOAD_STATE6_FRAG) && cnt >= 1u) {
                const uint32_t sb = (src_dwords[idx + 1u] >> 18u) & 0xfu;
                if (sb == 4u /* SB6_FS_TEX */) {
                    if (!record_stage_tex_pkt(st.fs_tex, src_dwords + idx, 1u + cnt)) return false;
                } else {
                    if (!record_stage_consts(st.fs_consts, src_dwords + idx, 1u + cnt)) return false;
                }
            } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_LOAD_STATE6) && cnt >= 1u) {
                st.uav_stream.insert(st.uav_stream.end(), src_dwords + idx, src_dwords + idx + 1u + cnt);
                st.uav_dirty = true;
            } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET) ||
                       opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDIRECT) ||
                       opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_INDIRECT) ||
                       opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDIRECT_MULTI)) {
                if (!flush_tile_sds_groups()) return false;
                if (!dst.emit_raw(hdr)) return false;
                if (cnt >= 1u) {
                    const uint32_t init = (src_dwords[idx + 1u] & ~(0x3u << 8u)) | (1u << 8u);
                    if (!dst.emit_raw(init)) return false;
                    if (cnt > 1u && !dst.emit_raw_block(src_dwords + idx + 2u, cnt - 1u)) {
                        return false;
                    }
                }
                ++st.emitted_draws;
            } else {
                if (!dst.emit_raw_block(src_dwords + idx, 1u + cnt)) return false;
            }
            idx += 1u + cnt;
        } else {
            ++idx;
        }
    }
    if (st.vs_consts.dirty || st.vs_tex.dirty || st.fs_consts.dirty || st.fs_tex.dirty ||
        st.uav_dirty || st.pipe_switched) {
        if (!flush_tile_sds_groups()) return false;
    }
    return true;
}

bool A750GraphicsEncoder::emit_bind_pipeline_mrt_and_state_dyn(Pm4Stream& s,
                                                               const GraphicsPipelineDesc& base,
                                                               const PipelineMrtDynState& dyn) noexcept {
    if (!base.fragment_shader) return false;
    const auto& fs = *base.fragment_shader;

    // 4. Fragment Color MRT Outputs + Blend State + SRGB.
    // Hardware invariant (A6XX/A7XX SP<->RB crossbar):
    // - SP_PS_OUTPUT_MASK & RB_PS_OUTPUT_MASK reflect every MRT slot exported by the fragment
    //   shader (out_reg != 0xfc) so SP<->RB output packing always matches SP_PS_OUTPUT[i].
    // - SP_PS_MRT_CNTL & RB_PS_MRT_CNTL match the render pass attachment count (rt_count) and
    //   SP_PS_MRT[i] matches dyn.color_formats[i] / RB_MRT[i].BUF_INFO.
    // - Color write_mask == 0 (or unexported slot) is enforced strictly via RB_MRT[i].CONTROL=0
    //   with blend & sRGB cleared for inactive slots.
    uint32_t ps_out_mask = 0u;
    uint32_t enable_blend_mask = 0u;
    uint32_t srgb_mask = 0u;
    bool rt0_active = false;
    uint32_t rt0_sp_mrt_val = 0u;
    const uint32_t rt_count = std::min<uint32_t>(gmem::kMaxColorAttachments, dyn.color_target_count);
    uint32_t sp_out_mrt[16]{}; // Contiguous 0xa98e..0xa99d: SP_PS_OUTPUT[0..7] + SP_PS_MRT[0..7]
    for (uint32_t i = 0; i < gmem::kMaxColorAttachments; ++i) {
        sp_out_mrt[i] = kUnusedRegId;
        sp_out_mrt[8u + i] = 0u;
    }
    uint8_t bcast_out_reg = kUnusedRegId;
    bool bcast_half_out = false;
    if (base.broadcast_rt0_to_all_active_mrts) {
        for (const auto& cout : fs.color_outputs) {
            if (cout.slot == 0u) {
                bcast_out_reg = cout.reg_id;
                bcast_half_out = cout.is_half;
                break;
            }
        }
    }
    for (uint32_t i = 0; i < rt_count; ++i) {
        uint8_t out_reg = kUnusedRegId;
        bool half_out = false;
        if (base.broadcast_rt0_to_all_active_mrts && bcast_out_reg != kUnusedRegId) {
            out_reg = bcast_out_reg;
            half_out = bcast_half_out;
        } else {
            for (const auto& cout : fs.color_outputs) {
                if (cout.slot == i) {
                    out_reg = cout.reg_id;
                    half_out = cout.is_half;
                    break;
                }
            }
        }
        const bool att_present = (dyn.active_rt_mask & (1u << i)) != 0u;
        const auto& cb = base.color_blends[i];
        const bool exported = (out_reg != kUnusedRegId);
        const uint32_t eff_wmask = (exported && att_present) ? (cb.write_mask & 0xfu) : 0u;
        const bool slot_active = (eff_wmask != 0u);
        if (exported) {
            ps_out_mask |= (0xfu << (i * 4u));
        }
        if (slot_active && i == 0u) {
            rt0_active = true;
        }

        sp_out_mrt[i] = (static_cast<uint32_t>(out_reg) & 0xffu) | (half_out ? (1u << 8u) : 0u);

        const gmem::PixelFormat cfmt = dyn.color_formats[i];
        A7xxFormat mrt_fmt = A7xxFormat::Fmt8888Unorm;
        ColorSwap dummy_swap = ColorSwap::Wzyx;
        map_render_target_format(cfmt, &mrt_fmt, &dummy_swap);
        uint32_t sp_mrt_val = static_cast<uint32_t>(mrt_fmt) & 0xffu;
        switch (cfmt) {
        case gmem::PixelFormat::R8Sint:
        case gmem::PixelFormat::RG8Sint:
        case gmem::PixelFormat::RGBA8Sint:
        case gmem::PixelFormat::R16Sint:
        case gmem::PixelFormat::RG16Sint:
        case gmem::PixelFormat::RGBA16Sint:
        case gmem::PixelFormat::R32Sint:
        case gmem::PixelFormat::RG32Sint:
        case gmem::PixelFormat::RGBA32Sint:
            sp_mrt_val |= (1u << 8u); // COLOR_SINT
            break;
        case gmem::PixelFormat::R8Uint:
        case gmem::PixelFormat::RG8Uint:
        case gmem::PixelFormat::RGBA8Uint:
        case gmem::PixelFormat::R16Uint:
        case gmem::PixelFormat::RG16Uint:
        case gmem::PixelFormat::RGBA16Uint:
        case gmem::PixelFormat::RGB10A2Uint:
        case gmem::PixelFormat::R32Uint:
        case gmem::PixelFormat::RG32Uint:
        case gmem::PixelFormat::RGBA32Uint:
            sp_mrt_val |= (1u << 9u); // COLOR_UINT
            break;
        default:
            break;
        }
        if (i == 0u) rt0_sp_mrt_val = sp_mrt_val;
        sp_out_mrt[8u + i] = sp_mrt_val;

        const bool eff_blend = slot_active && att_present && cb.blend_enable;
        if (eff_blend) enable_blend_mask |= (1u << i);
        if (slot_active && dyn.color_srgb[i]) srgb_mask |= (1u << i);
        const bool no_alpha_rt =
            cfmt == gmem::PixelFormat::R8Unorm ||
            cfmt == gmem::PixelFormat::R8Snorm ||
            cfmt == gmem::PixelFormat::R16Unorm ||
            cfmt == gmem::PixelFormat::R16Snorm ||
            cfmt == gmem::PixelFormat::R16Float ||
            cfmt == gmem::PixelFormat::R32Float ||
            cfmt == gmem::PixelFormat::RG8Unorm ||
            cfmt == gmem::PixelFormat::RG8Snorm ||
            cfmt == gmem::PixelFormat::RG16Unorm ||
            cfmt == gmem::PixelFormat::RG16Snorm ||
            cfmt == gmem::PixelFormat::RG16Float ||
            cfmt == gmem::PixelFormat::RG32Float ||
            cfmt == gmem::PixelFormat::B5G6R5Unorm ||
            cfmt == gmem::PixelFormat::RG11B10Float ||
            cfmt == gmem::PixelFormat::RGB9E5Float ||
            cfmt == gmem::PixelFormat::BGR10XR;
        auto fix_no_alpha_factor = [no_alpha_rt](BlendFactor f) noexcept -> BlendFactor {
            if (!no_alpha_rt) return f;
            if (f == BlendFactor::DstAlpha) return BlendFactor::One;
            if (f == BlendFactor::OneMinusDstAlpha) return BlendFactor::Zero;
            return f;
        };
        const BlendFactor src_rgb = fix_no_alpha_factor(cb.src_rgb);
        const BlendFactor dst_rgb = fix_no_alpha_factor(cb.dst_rgb);
        const BlendFactor src_alpha = fix_no_alpha_factor(cb.src_alpha);
        const BlendFactor dst_alpha = fix_no_alpha_factor(cb.dst_alpha);
        const uint32_t rb_mrt_ctrl = (eff_blend ? 0x3u : 0x0u) | (eff_wmask << 7u);
        const uint32_t rb_blend_ctrl =
            (static_cast<uint32_t>(src_rgb) & 0x1fu) |
            ((static_cast<uint32_t>(cb.op_rgb) & 0x7u) << 5u) |
            ((static_cast<uint32_t>(dst_rgb) & 0x1fu) << 8u) |
            ((static_cast<uint32_t>(src_alpha) & 0x1fu) << 16u) |
            ((static_cast<uint32_t>(cb.op_alpha) & 0x7u) << 21u) |
            ((static_cast<uint32_t>(dst_alpha) & 0x1fu) << 24u);
        const uint16_t mrt_base = static_cast<uint16_t>(regs::kRbMrtBase + i * 8u);
        const uint32_t rb_mrt_pair[2] = {rb_mrt_ctrl, rb_blend_ctrl};
        if (!s.emit_regs(mrt_base, rb_mrt_pair, 2u)) return false;
    }

    auto is_src1_factor = [](BlendFactor f) noexcept -> bool {
        return f == BlendFactor::Src1Color || f == BlendFactor::OneMinusSrc1Color ||
               f == BlendFactor::Src1Alpha || f == BlendFactor::OneMinusSrc1Alpha;
    };
    const bool dual_src_blend =
        rt_count >= 1u && rt0_active && ((dyn.active_rt_mask & 1u) != 0u) &&
        base.color_blends[0].blend_enable &&
        (is_src1_factor(base.color_blends[0].src_rgb) ||
         is_src1_factor(base.color_blends[0].dst_rgb) ||
         is_src1_factor(base.color_blends[0].src_alpha) ||
         is_src1_factor(base.color_blends[0].dst_alpha));
    if (dual_src_blend && rt_count == 1u) {
        uint8_t src1_reg = kUnusedRegId;
        bool src1_half = false;
        for (const auto& cout : fs.color_outputs) {
            if (cout.slot == 1u) {
                src1_reg = cout.reg_id;
                src1_half = cout.is_half;
                break;
            }
        }
        if (src1_reg != kUnusedRegId) {
            ps_out_mask |= (0xfu << 4u);
            sp_out_mrt[1] = (static_cast<uint32_t>(src1_reg) & 0xffu) | (src1_half ? (1u << 8u) : 0u);
            sp_out_mrt[9] = rt0_sp_mrt_val;
        }
    }
    if (!s.emit_regs(regs::kSpPsOutputBase, sp_out_mrt, 16u)) return false;
    // Clear RB_MRT[i].CONTROL on unused upper MRT slots so stale state cannot survive across passes.
    for (uint32_t i = rt_count; i < gmem::kMaxColorAttachments; ++i) {
        const uint16_t mrt_base = static_cast<uint16_t>(regs::kRbMrtBase + i * 8u);
        if (!s.emit_reg(mrt_base, 0u)) return false;
    }

    const uint32_t depth_reg = fs.writes_depth ? fs.depth_out_reg_id : kUnusedRegId;
    const uint32_t smask_reg = fs.writes_sample_mask ? fs.sample_mask_out_reg_id : kUnusedRegId;
    if (!s.emit_reg(regs::kSpPsOutputMask, ps_out_mask)) return false;
    if (!s.emit_reg(regs::kRbPsOutputMask, ps_out_mask)) return false;
    if (!s.emit_reg(regs::kSpPsOutputCntl,
                    (dual_src_blend ? 1u : 0u) | ((depth_reg & 0xffu) << 8u) |
                        ((smask_reg & 0xffu) << 16u) | (0xfcu << 24u))) {
        return false;
    }
    if (!s.emit_reg(regs::kRbPsOutputCntl,
                    (dual_src_blend ? 1u : 0u) |
                        (fs.writes_depth ? (1u << 1u) : 0u) |
                        (fs.writes_sample_mask ? (1u << 2u) /* FRAG_WRITES_SAMPMASK */ : 0u))) {
        return false;
    }
    // Fix S10_FS_ZERO_OUTPUTS: when the fragment shader exports ZERO color outputs (ps_out_mask==0),
    // SP_PS_MRT_CNTL and RB_PS_MRT_CNTL MUST be 0 so the A750 SP<->RB crossbar never hangs!
    const uint32_t eff_mrt_count = (ps_out_mask == 0u) ? 0u : rt_count;
    if (!s.emit_reg(regs::kSpPsMrtCntl, eff_mrt_count)) return false;
    if (!s.emit_reg(regs::kRbPsMrtCntl, eff_mrt_count)) return false;
    const uint32_t indep_blend = (rt_count > 1u) ? (1u << 8u) : 0u;
    const uint32_t a2c_bit = base.alpha_to_coverage ? (1u << 10u) : 0u;
    const uint32_t a2o_bit = base.alpha_to_one ? (1u << 11u) : 0u;
    if (!s.emit_reg(regs::kSpBlendCntl,
                    enable_blend_mask | indep_blend |
                        (dual_src_blend ? (1u << 9u) : 0u) | a2c_bit)) {
        return false;
    }
    if (!s.emit_reg(regs::kRbBlendCntl,
                    (0xffffu << 16u) /* SAMPLE_MASK */ | enable_blend_mask |
                        indep_blend | (dual_src_blend ? (1u << 9u) : 0u) | a2c_bit | a2o_bit)) {
        return false;
    }
    if (!s.emit_reg(regs::kSpSrgbCntl, srgb_mask)) return false;
    if (!s.emit_reg(regs::kRbSrgbCntl, srgb_mask)) return false;

    // 5. Rasterizer, Fill Mode, Depth Bias, Multiview, Layered Array Size, Bindless, Depth-Stencil.
    if (!emit_depth_stencil_state_fast(s, dyn.ds)) return false;
    const bool poly_offset_en = (dyn.depth_bias != 0.0f || dyn.depth_slope_scale != 0.0f);
    const bool multiview_en = (dyn.multiview_count > 1u) || (dyn.multiview_mask > 1u);
    if (!emit_rasterizer_state(s, dyn.cull_mode, dyn.front_face, dyn.clip_depth_clamp,
                               poly_offset_en, multiview_en, dyn.viewport_transform_enabled,
                               dyn.opengl_mode)) {
        return false;
    }
    if (!emit_depth_bias(s, dyn.depth_bias, dyn.depth_slope_scale, dyn.depth_bias_clamp)) {
        return false;
    }
    if (!emit_fill_mode(s, dyn.fill_mode)) return false;
    if (!emit_multiview_state(s, dyn.multiview_count, dyn.multiview_mask)) return false;
    const uint32_t rast_stream = base.rasterization_enabled ? 0u : (1u << 2u) /* DISCARD */;
    if (!s.emit_reg(regs::kVpcRastStreamCntl, rast_stream)) return false;
    if (!s.emit_reg(regs::kVpcRastStreamCntlV2, rast_stream)) return false;
    const uint32_t arr_max =
        (dyn.render_target_array_length > 1u)
            ? std::min<uint32_t>(2047u, dyn.render_target_array_length - 1u)
            : 0u;
    if (!s.emit_reg(regs::kGrasClArraySize, arr_max)) return false;
    if (dyn.bindless_mask != 0u) {
        if (!emit_bind_gfx_bindless_bases(s, dyn.bindless_bases, dyn.bindless_desc_sizes,
                                          dyn.bindless_mask)) {
            return false;
        }
    }

    return true;
}

bool A750GraphicsEncoder::emit_bind_pipeline_mrt_and_state(Pm4Stream& s,
                                                           const GraphicsPipelineDesc& pipe) noexcept {
    if (!pipe.fragment_shader) return false;
    PipelineMrtDynState dyn{};
    dyn.ds.uses_kill = pipe.fragment_shader->uses_kill;
    dyn.ds.writes_depth = pipe.fragment_shader->writes_depth;
    dyn.ds.writes_sample_mask = pipe.fragment_shader->writes_sample_mask;
    dyn.ds.has_global_store = pipe.fragment_shader->has_global_store;
    dyn.ds.depth_test_enable = pipe.depth_test_enable;
    dyn.ds.depth_write_enable = pipe.depth_write_enable;
    dyn.ds.depth_compare = pipe.depth_compare;
    dyn.ds.stencil_test_enable = pipe.stencil_test_enable;
    dyn.ds.front_stencil = pipe.front_stencil;
    dyn.ds.back_stencil = pipe.back_stencil;
    dyn.ds.stencil_front_ref = pipe.stencil_front_ref;
    dyn.ds.stencil_back_ref = pipe.stencil_back_ref;
    dyn.ds.preserve_pass_lrz = pipe.preserve_pass_lrz;
    dyn.ds.emit_per_draw_lrz = pipe.emit_per_draw_lrz;
    dyn.ds.gras_lrz_cntl = pipe.gras_lrz_cntl;
    dyn.ds.gras_lrz_cntl2 = pipe.gras_lrz_cntl2;
    dyn.ds.rb_lrz_enable = pipe.rb_lrz_enable;
    dyn.cull_mode = pipe.cull_mode;
    dyn.front_face = pipe.front_face;
    dyn.fill_mode = pipe.fill_mode;
    dyn.depth_bias = pipe.depth_bias;
    dyn.depth_slope_scale = pipe.depth_slope_scale;
    dyn.depth_bias_clamp = pipe.depth_bias_clamp;
    dyn.clip_depth_clamp = pipe.clip_depth_clamp;
    dyn.multiview_count = pipe.multiview_count;
    dyn.multiview_mask = pipe.multiview_mask;
    dyn.render_target_array_length = pipe.render_target_array_length;
    dyn.color_target_count = pipe.color_target_count;
    dyn.active_rt_mask = 0xffu;
    for (uint32_t i = 0u; i < gmem::kMaxColorAttachments; ++i) {
        dyn.color_formats[i] = pipe.color_formats[i];
        dyn.color_srgb[i] = pipe.color_srgb[i];
    }
    dyn.bindless_mask = pipe.bindless_mask;
    if (pipe.bindless_mask != 0u) {
        for (uint32_t i = 0u; i < 8u; ++i) {
            dyn.bindless_bases[i] = pipe.bindless_bases[i];
            dyn.bindless_desc_sizes[i] = pipe.bindless_desc_sizes[i];
        }
    }
    return emit_bind_pipeline_mrt_and_state_dyn(s, pipe, dyn);
}

bool A750GraphicsEncoder::emit_bind_pipeline(Pm4Stream& s,
                                             const GraphicsPipelineDesc& pipe) noexcept {
    return emit_bind_pipeline_core(s, pipe) && emit_bind_pipeline_mrt_and_state(s, pipe);
}

bool A750GraphicsEncoder::emit_fill_mode(Pm4Stream& s, FillMode mode) noexcept {
    const uint32_t m = static_cast<uint32_t>(mode) & 0x3u;
    return s.emit_reg(regs::kVpcRastCntl, m) &&
           s.emit_reg(regs::kVpcPsRastCntl, m) &&
           s.emit_reg(regs::kPcDgenRastCntl, m);
}

bool A750GraphicsEncoder::emit_depth_bias(Pm4Stream& s,
                                          float bias,
                                          float slope_scale,
                                          float clamp) noexcept {
    const uint32_t vals[3] = {
        float_bits(slope_scale),
        float_bits(bias),
        float_bits(clamp),
    };
    return s.emit_regs(regs::kGrasSuPolyOffsetScale, vals, 3u);
}

bool A750GraphicsEncoder::emit_rasterizer_state(Pm4Stream& s,
                                                CullMode cull_mode,
                                                FrontFace front_face,
                                                bool clip_depth_clamp,
                                                bool poly_offset_enable,
                                                bool multiview_enable,
                                                bool viewport_transform_enabled,
                                                bool opengl_mode) noexcept {
    // LINEHALFWIDTH [10:3] in fixed 6.2 format: 2 = 0.5 px half-width -> 1.0 px Metal lines.
    uint32_t gras_su_cntl = (2u << 3u);
    if (cull_mode == CullMode::Front) gras_su_cntl |= 1u;
    if (cull_mode == CullMode::Back) gras_su_cntl |= 2u;
    if (front_face == FrontFace::Clockwise) gras_su_cntl |= (1u << 2u);
    if (poly_offset_enable) gras_su_cntl |= (1u << 11u); // POLY_OFFSET
    if (multiview_enable) gras_su_cntl |= (1u << 17u);   // MULTIVIEW_ENABLE
    if (!s.emit_reg(regs::kGrasSuCntl, gras_su_cntl)) return false;
    // A7XX+ clipper: ZERO_GB_SCALE_Z (1 = Metal [0, +w] Z clip, 0 = OpenGL [-w, +w] Z clip when
    // AppleMetalGLRenderer sets openGLModeEnabled=YES), Z_CLAMP_ENABLE, VP_CLIP_CODE_IGNORE;
    // when MTLDepthClipModeClamp is active, disable near/far Z clipping;
    // when setViewportTransformEnabled:NO (AppleMetalGLRenderer pre-transformed window-space
    // coordinates), disable clip, viewport transform, and perspective division.
    const uint32_t gras_cl_cntl =
        (opengl_mode ? 0u : (1u << 6u) /* ZERO_GB_SCALE_Z */) |
        (1u << 5u) /* Z_CLAMP_ENABLE (A7XX+) */ |
        (1u << 7u) /* VP_CLIP_CODE_IGNORE */ |
        (clip_depth_clamp ? ((1u << 1u) | (1u << 2u)) /* ZNEAR/ZFAR_CLIP_DISABLE */ : 0u) |
        (viewport_transform_enabled
             ? 0u
             : ((1u << 0u) /* CLIP_DISABLE */ |
                (1u << 8u) /* VP_XFORM_DISABLE */ |
                (1u << 9u) /* PERSP_DIVISION_DISABLE */));
    return s.emit_reg(regs::kGrasClCntl, gras_cl_cntl);
}

bool A750GraphicsEncoder::emit_programmable_sample_positions(Pm4Stream& s,
                                                             bool enable,
                                                             const SamplePosition* positions,
                                                             uint32_t count) noexcept {
    auto enc_fixed_s0_4 = [](float coord) noexcept -> uint32_t {
        // Signed 4-bit fixed-point (radix=4, 1/16 px units) relative to pixel center (0.5, 0.5).
        const int32_t q = std::clamp<int32_t>(
            static_cast<int32_t>(std::lround((coord - 0.5f) * 16.0f)), -8, 7);
        return static_cast<uint32_t>(q) & 0xfu;
    };
    uint32_t pos0 = 0u;
    uint32_t pos1 = 0u;
    if (enable && positions && count > 0u) {
        const uint32_t n0 = std::min<uint32_t>(count, 4u);
        for (uint32_t i = 0u; i < n0; ++i) {
            pos0 |= (enc_fixed_s0_4(positions[i].x) << (i * 8u)) |
                    (enc_fixed_s0_4(positions[i].y) << (i * 8u + 4u));
        }
        const uint32_t n1 = std::min<uint32_t>(count, 8u);
        for (uint32_t i = 4u; i < n1; ++i) {
            const uint32_t j = i - 4u;
            pos1 |= (enc_fixed_s0_4(positions[i].x) << (j * 8u)) |
                    (enc_fixed_s0_4(positions[i].y) << (j * 8u + 4u));
        }
    }
    const uint32_t cntl = enable ? (1u << 1u) /* LOCATION_ENABLE */ : 0u;
    const uint32_t regs3[3] = {cntl, pos0, pos1};
    return s.emit_regs(regs::kGrasScMsaaSamplePosCntl, regs3, 3u) &&
           s.emit_regs(regs::kRbMsaaSamplePosCntl, regs3, 3u) &&
           s.emit_regs(regs::kTpl1MsaaSamplePosCntl, regs3, 3u);
}

bool A750GraphicsEncoder::emit_multiview_state(Pm4Stream& s,
                                               uint32_t view_count,
                                               uint32_t view_mask) noexcept {
    uint32_t eff_mask = view_mask & 0xffffu;
    uint32_t eff_views = std::min<uint32_t>(view_count, 16u);
    if (eff_mask != 0u && eff_views == 0u) {
        for (uint32_t b = 0u; b < 16u; ++b) {
            if ((eff_mask & (1u << b)) != 0u) ++eff_views;
        }
    } else if (eff_views > 1u && eff_mask == 0u) {
        eff_mask = (eff_views >= 16u) ? 0xffffu : ((1u << eff_views) - 1u);
    }
    const bool enable = (eff_views > 1u) || (eff_mask > 1u);
    uint32_t stereo_cntl = 0u;
    uint32_t hw_mask = 0u;
    if (enable) {
        const uint32_t views_clamped = std::clamp<uint32_t>(eff_views, 1u, 16u);
        // `a6xx_stereo_rendering_cntl`: ENABLE[0] | DISABLEMULTIPOS[1] | VIEWS[6:2].
        stereo_cntl = 1u /* ENABLE */ | (1u << 1u) /* DISABLEMULTIPOS (per-view VS + VIEWID) */ |
                      ((views_clamped & 0x1fu) << 2u);
        hw_mask = eff_mask;
    }
    return s.emit_reg(regs::kVpcStereoRenderingViewmask, hw_mask) &&
           s.emit_reg(regs::kVpcStereoRenderingCntl, stereo_cntl) &&
           s.emit_reg(regs::kPcStereoRenderingCntl, stereo_cntl) &&
           s.emit_reg(regs::kPcStereoRenderingViewmask, hw_mask) &&
           s.emit_reg(regs::kVfdStereoRenderingCntl, stereo_cntl);
}

bool A750GraphicsEncoder::emit_visibility_query_begin(Pm4Stream& s,
                                                      uint64_t dst_iova,
                                                      bool counting_mode) noexcept {
    (void)counting_mode; // Hardware counts passing Z/stencil samples for both Boolean & Counting modes.
    if (dst_iova == 0ull || (dst_iova & 15ull) != 0ull) return false;
    // Enable RB sample counter copy and snapshot 64-bit starting count into `*dst_iova`
    // via A740+/A750 `CP_EVENT_WRITE7(ZPASS_DONE | WRITE_SAMPLE_COUNT)`.
    if (!s.emit_reg(regs::kRbSampleCounterCntl, 1u << 1u /* DISABLE=0 | COPY=1 */)) return false;
    if (!s.emit_reg64(regs::kRbSampleCounterBaseLo, dst_iova)) return false;
    const uint32_t ev_w0 = static_cast<uint32_t>(A7xxEvent::ZpassDone) |
                           (1u << 12u) /* WRITE_SAMPLE_COUNT */;
    return s.emit_pkt7(Pm4Opcode::CP_EVENT_WRITE7, 3u) &&
           s.emit_raw(ev_w0) &&
           s.emit_u64(dst_iova);
}

bool A750GraphicsEncoder::emit_visibility_query_end(Pm4Stream& s, uint64_t dst_iova) noexcept {
    if (dst_iova == 0ull || (dst_iova & 15ull) != 0ull) return false;
    // Snapshot end count to `*(dst_iova + 16)` and accumulate `*(dst_iova + 8) += *(dst + 16) - *dst`
    // in hardware across bins, then disable the RB sample counter.
    if (!s.emit_reg(regs::kRbSampleCounterCntl, 1u << 1u /* DISABLE=0 | COPY=1 */)) return false;
    if (!s.emit_reg64(regs::kRbSampleCounterBaseLo, dst_iova + 16ull)) return false;
    const uint32_t ev_w0 = static_cast<uint32_t>(A7xxEvent::ZpassDone) |
                           (1u << 12u) /* WRITE_SAMPLE_COUNT */ |
                           (1u << 13u) /* SAMPLE_COUNT_END_OFFSET (dst+16) */ |
                           (1u << 14u) /* WRITE_ACCUM_SAMPLE_COUNT_DIFF (*(dst+8) += end - start) */;
    return s.emit_pkt7(Pm4Opcode::CP_EVENT_WRITE7, 3u) &&
           s.emit_raw(ev_w0) &&
           s.emit_u64(dst_iova) &&
           s.emit_reg(regs::kRbSampleCounterCntl, 1u /* DISABLE=1 */);
}

bool A750GraphicsEncoder::emit_set_viewports_scissors(Pm4Stream& s,
                                                      const ViewportDesc* vps,
                                                      uint32_t vp_count,
                                                      const ScissorRect* scs,
                                                      uint32_t sc_count,
                                                      bool opengl_mode) noexcept {
    if (!vps || !scs || vp_count == 0u || sc_count == 0u) return false;
    const uint32_t n_vp = std::min<uint32_t>(16u, vp_count);
    const uint32_t n_sc = std::min<uint32_t>(16u, sc_count);
    const uint32_t n_slots = std::max(n_vp, n_sc);

    uint32_t vp_regs[16u * 6u]{};
    uint32_t zclamp_regs[16u * 2u]{};
    uint32_t sc_regs[16u * 2u]{};
    uint32_t vp_sc_regs[16u * 2u]{};

    const auto clamp_coord = [](float v) noexcept -> uint32_t {
        if (v <= 0.0f) return 0u;
        if (v >= 16383.0f) return 16383u;
        return static_cast<uint32_t>(v);
    };

    // In AppleMetalGLRenderer openGLModeEnabled=YES, vp.znear=(near+far)/2 and vp.zfar=far so
    // z_win = z_ndc * (zfar - znear) + znear maps [-1, +1] -> [2*znear - zfar, zfar].
    const float z0_lo = opengl_mode ? (2.0f * vps[0].znear - vps[0].zfar) : vps[0].znear;
    float rb_zmin = std::min(z0_lo, vps[0].zfar);
    float rb_zmax = std::max(z0_lo, vps[0].zfar);

    for (uint32_t i = 0u; i < n_slots; ++i) {
        const auto& vp = vps[std::min(i, n_vp - 1u)];
        const auto& sc = scs[std::min(i, n_sc - 1u)];
        const float half_w = vp.width * 0.5f;
        const float half_h = vp.height * 0.5f;
        // Metal NDC +Y is up -> viewport Y is top-down: yoffset = origin_y + half_h, yscale = -half_h
        vp_regs[i * 6u + 0u] = float_bits(vp.origin_x + half_w);
        vp_regs[i * 6u + 1u] = float_bits(half_w);
        vp_regs[i * 6u + 2u] = float_bits(vp.origin_y + half_h);
        vp_regs[i * 6u + 3u] = float_bits(-half_h);
        vp_regs[i * 6u + 4u] = float_bits(vp.znear);
        vp_regs[i * 6u + 5u] = float_bits(vp.zfar - vp.znear);

        const float z_lo = opengl_mode ? (2.0f * vp.znear - vp.zfar) : vp.znear;
        const float zmin = std::min(z_lo, vp.zfar);
        const float zmax = std::max(z_lo, vp.zfar);
        zclamp_regs[i * 2u + 0u] = float_bits(zmin);
        zclamp_regs[i * 2u + 1u] = float_bits(zmax);
        rb_zmin = std::min(rb_zmin, zmin);
        rb_zmax = std::max(rb_zmax, zmax);

        uint32_t tl = 0u;
        uint32_t br = 0u;
        if (sc.width == 0u || sc.height == 0u || sc.x >= 16384u || sc.y >= 16384u) {
            tl = xy_pack(1u, 1u);
            br = xy_pack(0u, 0u);
        } else {
            const uint32_t sc_x0 = std::min<uint32_t>(sc.x, 16383u);
            const uint32_t sc_y0 = std::min<uint32_t>(sc.y, 16383u);
            const uint32_t sc_x1 = std::min<uint32_t>(sc.x + sc.width - 1u, 16383u);
            const uint32_t sc_y1 = std::min<uint32_t>(sc.y + sc.height - 1u, 16383u);
            tl = xy_pack(sc_x0, sc_y0);
            br = xy_pack(sc_x1, sc_y1);
        }
        sc_regs[i * 2u + 0u] = tl;
        sc_regs[i * 2u + 1u] = br;

        const float vp_l = std::min(vp.origin_x, vp.origin_x + vp.width);
        const float vp_r = std::max(vp.origin_x, vp.origin_x + vp.width);
        const float vp_t = std::min(vp.origin_y, vp.origin_y + vp.height);
        const float vp_b = std::max(vp.origin_y, vp.origin_y + vp.height);
        uint32_t vp_tl = 0u;
        uint32_t vp_br = 0u;
        if (vp.width == 0.0f || vp.height == 0.0f ||
            vp_r <= 0.0f || vp_b <= 0.0f ||
            vp_l >= 16384.0f || vp_t >= 16384.0f) {
            vp_tl = xy_pack(1u, 1u);
            vp_br = xy_pack(0u, 0u);
        } else {
            const uint32_t vp_x0 = clamp_coord(std::floor(vp_l));
            const uint32_t vp_y0 = clamp_coord(std::floor(vp_t));
            const uint32_t vp_x1 = (vp_r > 1.0f) ? clamp_coord(std::ceil(vp_r) - 1.0f) : 0u;
            const uint32_t vp_y1 = (vp_b > 1.0f) ? clamp_coord(std::ceil(vp_b) - 1.0f) : 0u;
            if (vp_x1 < vp_x0 || vp_y1 < vp_y0) {
                vp_tl = xy_pack(1u, 1u);
                vp_br = xy_pack(0u, 0u);
            } else {
                vp_tl = xy_pack(vp_x0, vp_y0);
                vp_br = xy_pack(vp_x1, vp_y1);
            }
        }
        vp_sc_regs[i * 2u + 0u] = vp_tl;
        vp_sc_regs[i * 2u + 1u] = vp_br;
    }

    if (!s.emit_regs(regs::kGrasClViewportBase, vp_regs, static_cast<uint16_t>(n_slots * 6u))) {
        return false;
    }
    if (!s.emit_regs(regs::kGrasClViewportZClampBase, zclamp_regs,
                     static_cast<uint16_t>(n_slots * 2u))) {
        return false;
    }
    if (!s.emit_reg(regs::kRbViewportZClampMin, float_bits(rb_zmin))) return false;
    if (!s.emit_reg(regs::kRbViewportZClampMax, float_bits(rb_zmax))) return false;
    if (!s.emit_reg(regs::kGrasScScreenScissorCntl, 0u)) return false;
    if (!s.emit_regs(regs::kGrasScScreenScissorBase, sc_regs,
                     static_cast<uint16_t>(n_slots * 2u))) {
        return false;
    }
    if (!s.emit_regs(regs::kGrasScViewportScissorBase, vp_sc_regs,
                     static_cast<uint16_t>(n_slots * 2u))) {
        return false;
    }
    return true;
}

bool A750GraphicsEncoder::emit_set_viewport_scissor(Pm4Stream& s,
                                                    const ViewportDesc& vp,
                                                    const ScissorRect& sc,
                                                    bool opengl_mode) noexcept {
    if (vp.width == 0.0f || vp.height == 0.0f || sc.width == 0u || sc.height == 0u) return false;
    return emit_set_viewports_scissors(s, &vp, 1u, &sc, 1u, opengl_mode);
}

bool A750GraphicsEncoder::emit_set_blend_color(Pm4Stream& s,
                                               float r,
                                               float g,
                                               float b,
                                               float a) noexcept {
    const uint32_t rgba[4] = {float_bits(r), float_bits(g), float_bits(b), float_bits(a)};
    return s.emit_regs(regs::kRbBlendRedF32, rgba, 4u);
}

bool A750GraphicsEncoder::emit_depth_stencil_state_fast(Pm4Stream& s,
                                                        const DepthStencilDrawState& ds) noexcept {
    // A750 ztest_mode (a6xx_ztest_mode): 0=EARLY_Z, 1=LATE_Z, 2=EARLY_Z_LATE_Z.
    // On discard_fragment (uses_kill) without depth/sample_mask/UAV writes or stencil,
    // EARLY_Z (when !depth_write) or EARLY_Z_LATE_Z (when depth_write) rejects occluded
    // fragments before FS execution while still deferring depth writes until after kill.
    const uint32_t ztest_mode =
        (ds.writes_depth || ds.writes_sample_mask || ds.has_global_store)
            ? 1u /* LATE_Z */
            : (ds.uses_kill
                   ? (ds.stencil_test_enable
                          ? 1u /* LATE_Z (conservative when stencil + kill active) */
                          : (ds.depth_write_enable ? 2u /* EARLY_Z_LATE_Z */ : 0u /* EARLY_Z */))
                   : 0u /* EARLY_Z */);
    const bool z_test = ds.depth_test_enable || ds.depth_write_enable;
    const bool z_read =
        z_test && ds.depth_compare != CompareFunc::Always && ds.depth_compare != CompareFunc::Never;
    const uint32_t rb_depth_cntl =
        (z_test ? (1u | (1u << 5u) /* Z_CLAMP_ENABLE (A7XX+) */) : 0u) |
        (ds.depth_write_enable ? 2u : 0u) |
        ((static_cast<uint32_t>(ds.depth_compare) & 0x7u) << 2u) |
        (z_read ? (1u << 6u) /* Z_READ_ENABLE */ : 0u);
    if (!s.emit_reg(regs::kRbDepthCntl, rb_depth_cntl)) return false;
    if (!s.emit_reg(regs::kRbDepthPlaneCntl, ztest_mode)) return false;
    if (!s.emit_reg(regs::kGrasSuDepthPlaneCntl, ztest_mode)) return false;
    if (!s.emit_reg(regs::kGrasSuDepthCntl, z_test ? 1u : 0u)) return false;

    if (ds.stencil_test_enable) {
        const auto& fs_st = ds.front_stencil;
        const auto& bs_st = ds.back_stencil;
        // Enable both front & back explicit stencil programming (matches Metal separate front/back
        // semantics including front-only where back defaults to Always/Keep), and set STENCIL_READ.
        const uint32_t rb_stencil_cntl =
            1u /* STENCIL_ENABLE */ |
            (1u << 1u) /* STENCIL_ENABLE_BF */ |
            (1u << 2u) /* STENCIL_READ */ |
            ((static_cast<uint32_t>(fs_st.compare) & 0x7u) << 8u) |
            ((static_cast<uint32_t>(fs_st.fail_op) & 0x7u) << 11u) |
            ((static_cast<uint32_t>(fs_st.pass_op) & 0x7u) << 14u) |
            ((static_cast<uint32_t>(fs_st.depth_fail_op) & 0x7u) << 17u) |
            ((static_cast<uint32_t>(bs_st.compare) & 0x7u) << 20u) |
            ((static_cast<uint32_t>(bs_st.fail_op) & 0x7u) << 23u) |
            ((static_cast<uint32_t>(bs_st.pass_op) & 0x7u) << 26u) |
            ((static_cast<uint32_t>(bs_st.depth_fail_op) & 0x7u) << 29u);
        const uint32_t rb_stencil_ref =
            static_cast<uint32_t>(ds.stencil_front_ref) |
            (static_cast<uint32_t>(ds.stencil_back_ref) << 8u);
        const uint32_t rb_stencil_mask =
            static_cast<uint32_t>(fs_st.read_mask) |
            (static_cast<uint32_t>(bs_st.read_mask) << 8u);
        const uint32_t rb_stencil_wrmask =
            static_cast<uint32_t>(fs_st.write_mask) |
            (static_cast<uint32_t>(bs_st.write_mask) << 8u);
        if (!s.emit_reg(regs::kRbStencilCntl, rb_stencil_cntl)) return false;
        if (!s.emit_reg(regs::kGrasSuStencilCntl, 1u)) return false;
        if (!s.emit_reg(regs::kRbStencilRefCntl, rb_stencil_ref)) return false;
        if (!s.emit_reg(regs::kRbStencilMask, rb_stencil_mask)) return false;
        if (!s.emit_reg(regs::kRbStencilWriteMask, rb_stencil_wrmask)) return false;
    } else {
        if (!s.emit_reg(regs::kRbStencilCntl, 0u)) return false;
        if (!s.emit_reg(regs::kGrasSuStencilCntl, 0u)) return false;
        if (!s.emit_reg(regs::kRbStencilRefCntl, 0u)) return false;
        if (!s.emit_reg(regs::kRbStencilMask, 0u)) return false;
        if (!s.emit_reg(regs::kRbStencilWriteMask, 0u)) return false;
    }
    if (ds.emit_per_draw_lrz) {
        if (!s.emit_reg(regs::kGrasLrzCntl, ds.gras_lrz_cntl)) return false;
        if (!s.emit_reg(regs::kGrasLrzCntl2, ds.gras_lrz_cntl2)) return false;
        if (!s.emit_reg(regs::kRbLrzCntl, ds.rb_lrz_enable ? 1u : 0u)) return false;
        return s.emit_reg(regs::kRbLrzCntl2, 0u);
    }
    if (ds.preserve_pass_lrz) {
        return true;
    }
    if (!s.emit_reg(regs::kGrasLrzCntl, 0u)) return false;
    if (!s.emit_reg(regs::kGrasLrzCntl2, 0u)) return false;
    if (!s.emit_reg(regs::kRbLrzCntl, 0u)) return false;
    return s.emit_reg(regs::kRbLrzCntl2, 0u);
}

bool A750GraphicsEncoder::emit_depth_stencil_state(Pm4Stream& s,
                                                   const GraphicsPipelineDesc& pipe) noexcept {
    DepthStencilDrawState ds{};
    ds.uses_kill = pipe.fragment_shader ? pipe.fragment_shader->uses_kill : false;
    ds.writes_depth = pipe.fragment_shader ? pipe.fragment_shader->writes_depth : false;
    ds.writes_sample_mask = pipe.fragment_shader ? pipe.fragment_shader->writes_sample_mask : false;
    ds.has_global_store = pipe.fragment_shader ? pipe.fragment_shader->has_global_store : false;
    ds.depth_test_enable = pipe.depth_test_enable;
    ds.depth_write_enable = pipe.depth_write_enable;
    ds.depth_compare = pipe.depth_compare;
    ds.stencil_test_enable = pipe.stencil_test_enable;
    ds.front_stencil = pipe.front_stencil;
    ds.back_stencil = pipe.back_stencil;
    ds.stencil_front_ref = pipe.stencil_front_ref;
    ds.stencil_back_ref = pipe.stencil_back_ref;
    ds.preserve_pass_lrz = pipe.preserve_pass_lrz;
    ds.emit_per_draw_lrz = pipe.emit_per_draw_lrz;
    ds.gras_lrz_cntl = pipe.gras_lrz_cntl;
    ds.gras_lrz_cntl2 = pipe.gras_lrz_cntl2;
    ds.rb_lrz_enable = pipe.rb_lrz_enable;
    return emit_depth_stencil_state_fast(s, ds);
}

bool A750GraphicsEncoder::emit_set_stencil_ref(Pm4Stream& s,
                                               uint8_t front_ref,
                                               uint8_t back_ref) noexcept {
    const uint32_t val = static_cast<uint32_t>(front_ref) |
                         (static_cast<uint32_t>(back_ref) << 8u);
    return s.emit_reg(regs::kRbStencilRefCntl, val);
}

bool A750GraphicsEncoder::emit_bind_vertex_buffers(Pm4Stream& s,
                                                   const VertexBufferBinding* bindings,
                                                   uint32_t count) noexcept {
    if (count > 0u && !bindings) return false;
    for (uint32_t i = 0; i < count; ++i) {
        const auto& b = bindings[i];
        if (b.slot >= 32u) return false;
        const uint16_t base = static_cast<uint16_t>(regs::kVfdVertexBufferBase + b.slot * 4u);
        if (!s.emit_reg64(base, b.gpu_va)) return false;
        if (!s.emit_reg(static_cast<uint16_t>(base + 2u), b.size)) return false;
        if (!s.emit_reg(static_cast<uint16_t>(base + 3u), b.stride & 0xfffu)) return false;
    }
    return true;
}

bool A750GraphicsEncoder::emit_bind_vs_textures_samplers(Pm4Stream& s,
                                                         uint64_t tex_descs_gpu_va,
                                                         uint32_t tex_count,
                                                         uint64_t samp_descs_gpu_va,
                                                         uint32_t samp_count) noexcept {
    if (samp_count > 0u) {
        if (samp_descs_gpu_va == 0u) return false;
        if (!s.emit_reg64(regs::kSpVsSamplerBaseLo, samp_descs_gpu_va)) return false;
    }
    if (tex_count > 0u) {
        if (tex_descs_gpu_va == 0u) return false;
        if (!s.emit_reg64(regs::kSpVsTexMemObjBaseLo, tex_descs_gpu_va)) return false;
        if (!s.emit_reg(regs::kSpVsTsize, tex_count)) return false;
    }
    if (samp_count > 0u) {
        // ST6_SHADER(0) + SS6_INDIRECT(2) + SB6_VS_TEX(0) loads 4-dword samplers.
        if (!emit_load_state6(s, Pm4Opcode::CP_LOAD_STATE6_GEOM, 0u, 0u, 2u, 0u, samp_count,
                              samp_descs_gpu_va)) {
            return false;
        }
    }
    if (tex_count > 0u) {
        // ST6_CONSTANTS(1) + SS6_INDIRECT(2) + SB6_VS_TEX(0) loads 16-dword descriptors.
        if (!emit_load_state6(s, Pm4Opcode::CP_LOAD_STATE6_GEOM, 0u, 1u, 2u, 0u, tex_count,
                              tex_descs_gpu_va)) {
            return false;
        }
    }
    return true;
}

bool A750GraphicsEncoder::emit_bind_fs_textures_samplers(Pm4Stream& s,
                                                         uint64_t tex_descs_gpu_va,
                                                         uint32_t tex_count,
                                                         uint64_t samp_descs_gpu_va,
                                                         uint32_t samp_count) noexcept {
    if (samp_count > 0u) {
        if (samp_descs_gpu_va == 0u) return false;
        if (!s.emit_reg64(regs::kSpPsSamplerBaseLo, samp_descs_gpu_va)) return false;
    }
    if (tex_count > 0u) {
        if (tex_descs_gpu_va == 0u) return false;
        if (!s.emit_reg64(regs::kSpPsTexMemObjBaseLo, tex_descs_gpu_va)) return false;
        if (!s.emit_reg(regs::kSpPsTsize, tex_count)) return false;
    }
    if (samp_count > 0u) {
        // ST6_SHADER(0) + SS6_INDIRECT(2) + SB6_FS_TEX(4) loads 4-dword samplers.
        if (!emit_load_state6(s, Pm4Opcode::CP_LOAD_STATE6_FRAG, 0u, 0u, 2u, 4u, samp_count,
                              samp_descs_gpu_va)) {
            return false;
        }
    }
    if (tex_count > 0u) {
        // ST6_CONSTANTS(1) + SS6_INDIRECT(2) + SB6_FS_TEX(4) loads 16-dword descriptors.
        if (!emit_load_state6(s, Pm4Opcode::CP_LOAD_STATE6_FRAG, 0u, 1u, 2u, 4u, tex_count,
                              tex_descs_gpu_va)) {
            return false;
        }
    }
    return true;
}

bool A750GraphicsEncoder::emit_bind_gfx_uavs(Pm4Stream& s,
                                             uint64_t uav_descs_gpu_va,
                                             uint32_t uav_count) noexcept {
    if (uav_count == 0u) {
        return s.emit_reg(regs::kSpGfxUsize, 0u);
    }
    if (uav_descs_gpu_va == 0u) return false;
    const uint32_t n = std::min<uint32_t>(uav_count, 64u);
    if (!s.emit_reg64(regs::kSpGfxUavBaseLo, uav_descs_gpu_va)) return false;
    if (!s.emit_reg(regs::kSpGfxUsize, n)) return false;
    // Verified A6XX/A7XX GFX IBO/UAV load: CP_LOAD_STATE6 (0x36), ST6_SHADER=0, SS6_INDIRECT=2, SB6_IBO=0xe.
    return emit_load_state6(s, Pm4Opcode::CP_LOAD_STATE6, 0u, 0u /* ST6_SHADER */, 2u,
                            0xeu /* SB6_IBO */, n, uav_descs_gpu_va);
}

bool A750GraphicsEncoder::emit_bind_gfx_bindless_bases(Pm4Stream& s,
                                                       const uint64_t bases[8],
                                                       const uint8_t desc_sizes[8],
                                                       uint8_t mask) noexcept {
    if (mask == 0u) return true;
    if (!bases) return false;
    for (uint32_t i = 0u; i < 8u; ++i) {
        if ((mask & (1u << i)) == 0u) continue;
        const uint32_t dsz = (desc_sizes && desc_sizes[i] != 0u)
                                 ? (static_cast<uint32_t>(desc_sizes[i]) & 0x3u)
                                 : 3u /* BINDLESS_DESCRIPTOR_64B */;
        const uint64_t val = (bases[i] & ~0x3ull) | static_cast<uint64_t>(dsz);
        if (!s.emit_reg64(static_cast<uint16_t>(regs::kSpGfxBindlessBase + i * 2u), val)) {
            return false;
        }
    }
    if (!s.emit_reg(regs::kSpGfxBindlessInvalidate, static_cast<uint32_t>(mask))) return false;
    // Refresh ONLY GFX_BINDLESS [24:17] without clearing pending bindful VS/FS CP_LOAD_STATE6 loads.
    return s.emit_reg(regs::kSpUpdateCntl, static_cast<uint32_t>(mask) << 17u);
}

bool A750GraphicsEncoder::emit_shader_uses_rt_marker(Pm4Stream& s, RenderMode mode) noexcept {
    // Adreno 750 silicon requires MODE = 0 (0x200 = kCpMarkerShaderUsesRt) so active GMEM/VSC
    // or Direct Render state is never clobbered mid-pass.
    (void)mode;
    return s.emit_set_marker_flags(static_cast<RenderMode>(0u), kCpMarkerShaderUsesRt);
}

bool A750GraphicsEncoder::emit_bind_constants(Pm4Stream& s,
                                              compiler::ShaderStage stage,
                                              uint32_t dst_vec4_offset,
                                              uint64_t data_gpu_va,
                                              uint32_t vec4_count) noexcept {
    if (vec4_count == 0u || data_gpu_va == 0u) return false;
    const bool is_vs = (stage == compiler::ShaderStage::Vertex);
    const Pm4Opcode op = is_vs ? Pm4Opcode::CP_LOAD_STATE6_GEOM : Pm4Opcode::CP_LOAD_STATE6_FRAG;
    const uint32_t block = is_vs ? 8u /* SB6_VS_SHADER */ : 0xcu /* SB6_FS_SHADER */;
    return emit_load_state6(s, op, dst_vec4_offset, 1u /* ST6_CONSTANTS */, 2u /* SS6_INDIRECT */,
                            block, vec4_count, data_gpu_va);
}

bool A750GraphicsEncoder::emit_bind_constants_direct(Pm4Stream& s,
                                                     compiler::ShaderStage stage,
                                                     uint32_t dst_vec4_offset,
                                                     const uint32_t* dwords,
                                                     uint32_t vec4_count) noexcept {
    if (vec4_count == 0u || !dwords || vec4_count > 256u) return false;
    const bool is_vs = (stage == compiler::ShaderStage::Vertex);
    const Pm4Opcode op = is_vs ? Pm4Opcode::CP_LOAD_STATE6_GEOM : Pm4Opcode::CP_LOAD_STATE6_FRAG;
    const uint32_t block = is_vs ? 8u /* SB6_VS_SHADER */ : 0xcu /* SB6_FS_SHADER */;
    const uint16_t payload_dwords = static_cast<uint16_t>(3u + vec4_count * 4u);
    if (!s.emit_pkt7(op, payload_dwords)) return false;
    if (!s.emit_raw(encode_load_state6_header(dst_vec4_offset, 1u /* ST6_CONSTANTS */,
                                              0u /* SS6_DIRECT */, block, vec4_count))) {
        return false;
    }
    if (!s.emit_raw(0u)) return false;
    if (!s.emit_raw(0u)) return false;
    for (uint32_t i = 0; i < vec4_count * 4u; ++i) {
        if (!s.emit_raw(dwords[i])) return false;
    }
    return true;
}

bool A750GraphicsEncoder::emit_bind_ubo_direct(Pm4Stream& s,
                                               compiler::ShaderStage stage,
                                               uint32_t ubo_slot,
                                               uint64_t data_gpu_va,
                                               uint32_t vec4_count) noexcept {
    if (vec4_count == 0u || data_gpu_va == 0u || ubo_slot >= 16u) return false;
    const bool is_vs = (stage == compiler::ShaderStage::Vertex);
    const Pm4Opcode op = is_vs ? Pm4Opcode::CP_LOAD_STATE6_GEOM : Pm4Opcode::CP_LOAD_STATE6_FRAG;
    const uint32_t block = is_vs ? 8u /* SB6_VS_SHADER */ : 0xcu /* SB6_FS_SHADER */;
    // A6XX_UBO descriptor: 2 dwords = [BASE_LO, (BASE_HI & 0x1ffff) | (SIZE_VEC4S << 17)].
    if (!s.emit_pkt7(op, 5u)) return false;
    if (!s.emit_raw(encode_load_state6_header(ubo_slot, 2u /* ST6_UBO */,
                                              0u /* SS6_DIRECT */, block, 1u))) {
        return false;
    }
    if (!s.emit_raw(0u)) return false;
    if (!s.emit_raw(0u)) return false;
    if (!s.emit_raw(static_cast<uint32_t>(data_gpu_va & 0xffffffffull))) return false;
    const uint32_t hi_sz = static_cast<uint32_t>((data_gpu_va >> 32u) & 0x1ffffull) |
                           ((vec4_count & 0x7fffu) << 17u);
    return s.emit_raw(hi_sz);
}

bool A750GraphicsEncoder::emit_draw(Pm4Stream& s,
                                    PrimitiveTopology topo,
                                    uint32_t vertex_count,
                                    uint32_t instance_count,
                                    uint32_t first_vertex,
                                    uint32_t first_instance) noexcept {
    if (vertex_count == 0u || instance_count == 0u) return false;
    if (!s.emit_reg(regs::kVfdIndexOffset, first_vertex)) return false;
    if (!s.emit_reg(regs::kVfdInstanceStartOffset, first_instance)) return false;
    if (!s.emit_reg(regs::kPcCntl, 0u)) return false;
    if (!s.emit_reg(regs::kVpcPcCntl, 0u)) return false;
    if (!s.emit_reg(regs::kPcPsCntl, 0u)) return false;
    return s.emit_draw_indx_offset(static_cast<uint32_t>(topo), 2u /* DI_SRC_SEL_AUTO_INDEX */,
                                   instance_count, vertex_count);
}

bool A750GraphicsEncoder::emit_draw_indexed(Pm4Stream& s,
                                            PrimitiveTopology topo,
                                            IndexType index_type,
                                            uint64_t index_buffer_va,
                                            uint32_t index_count,
                                            uint32_t instance_count,
                                            int32_t base_vertex,
                                            uint32_t first_instance) noexcept {
    if (index_buffer_va == 0u || index_count == 0u || instance_count == 0u) return false;
    if (!s.emit_reg(regs::kVfdIndexOffset, static_cast<uint32_t>(base_vertex))) return false;
    if (!s.emit_reg(regs::kVfdInstanceStartOffset, first_instance)) return false;
    const bool use_restart =
        (topo == PrimitiveTopology::TriangleStrip || topo == PrimitiveTopology::TriangleFan ||
         topo == PrimitiveTopology::LineStrip);
    const uint32_t pc_cntl = use_restart ? 1u /* PRIMITIVE_RESTART */ : 0u;
    if (!s.emit_reg(regs::kPcCntl, pc_cntl)) return false;
    if (!s.emit_reg(regs::kVpcPcCntl, pc_cntl)) return false;
    if (use_restart) {
        const uint32_t restart_idx =
            (index_type == IndexType::Uint32) ? 0xffffffffu : 0xffffu;
        if (!s.emit_reg(regs::kPcRestartIndex, restart_idx)) return false;
    }
    if (!s.emit_reg(regs::kPcPsCntl, 0u)) return false;

    const uint32_t draw_initiator = (static_cast<uint32_t>(topo) & 0x3fu) |
                                    (0u /* DI_SRC_SEL_DMA */ << 6u) |
                                    ((static_cast<uint32_t>(index_type) & 0x3u) << 10u);
    if (!s.emit_pkt7(Pm4Opcode::CP_DRAW_INDX_OFFSET, 7u)) return false;
    if (!s.emit_raw(draw_initiator)) return false;
    if (!s.emit_raw(instance_count)) return false;
    if (!s.emit_raw(index_count)) return false;
    if (!s.emit_raw(0u /* FIRST_INDX */)) return false;
    if (!s.emit_u64(index_buffer_va)) return false;
    if (!s.emit_raw(index_count /* MAX_INDICES */)) return false;
    return true;
}

bool A750GraphicsEncoder::emit_draw_indirect(Pm4Stream& s,
                                             PrimitiveTopology topo,
                                             uint64_t indirect_iova,
                                             uint32_t vis_cull) noexcept {
    if (indirect_iova == 0ull) return false;
    if (!s.emit_reg(regs::kPcCntl, 0u)) return false;
    if (!s.emit_reg(regs::kVpcPcCntl, 0u)) return false;
    if (!s.emit_reg(regs::kPcPsCntl, 0u)) return false;
    return s.emit_draw_indirect(static_cast<uint32_t>(topo), indirect_iova, vis_cull);
}

bool A750GraphicsEncoder::emit_draw_indexed_indirect(Pm4Stream& s,
                                                     PrimitiveTopology topo,
                                                     IndexType index_type,
                                                     uint64_t index_buffer_va,
                                                     uint32_t max_indices,
                                                     uint64_t indirect_iova,
                                                     uint32_t vis_cull) noexcept {
    if (index_buffer_va == 0ull || indirect_iova == 0ull) return false;
    const bool use_restart =
        (topo == PrimitiveTopology::TriangleStrip || topo == PrimitiveTopology::TriangleFan ||
         topo == PrimitiveTopology::LineStrip);
    const uint32_t pc_cntl = use_restart ? 1u /* PRIMITIVE_RESTART */ : 0u;
    if (!s.emit_reg(regs::kPcCntl, pc_cntl)) return false;
    if (!s.emit_reg(regs::kVpcPcCntl, pc_cntl)) return false;
    if (use_restart) {
        const uint32_t restart_idx =
            (index_type == IndexType::Uint32) ? 0xffffffffu : 0xffffu;
        if (!s.emit_reg(regs::kPcRestartIndex, restart_idx)) return false;
    }
    if (!s.emit_reg(regs::kPcPsCntl, 0u)) return false;
    return s.emit_draw_indx_indirect(static_cast<uint32_t>(topo),
                                     static_cast<uint32_t>(index_type),
                                     index_buffer_va, max_indices, indirect_iova, vis_cull);
}

bool A750GraphicsEncoder::emit_a2d_clear_texture_zero(Pm4Stream& s,
                                                      uint32_t width,
                                                      uint32_t height,
                                                      uint64_t gpu_va,
                                                      uint32_t pitch_bytes,
                                                      gmem::PixelFormat fmt,
                                                      TileMode tile_mode,
                                                      bool srgb,
                                                      bool ccu_is_dirty) noexcept {
    ColorAttachmentTarget rt{};
    rt.active = true;
    rt.gpu_va = gpu_va;
    rt.pitch_bytes = pitch_bytes;
    rt.format = fmt;
    rt.tile_mode = tile_mode;
    rt.srgb = srgb;
    rt.ubwc = false;
    rt.clear_rgba[0] = 0.0f;
    rt.clear_rgba[1] = 0.0f;
    rt.clear_rgba[2] = 0.0f;
    rt.clear_rgba[3] = 0.0f;
    return emit_a2d_clear_color(s, width, height, rt, ccu_is_dirty);
}

bool A750GraphicsEncoder::emit_draw_indirect_multi(Pm4Stream& s,
                                                   PrimitiveTopology topo,
                                                   uint32_t subop_mode,
                                                   uint32_t draw_count,
                                                   uint64_t indirect_iova,
                                                   uint32_t stride,
                                                   uint64_t index_buffer_va,
                                                   uint32_t max_indices,
                                                   IndexType index_type,
                                                   uint64_t count_iova,
                                                   uint32_t dst_off,
                                                   uint32_t vis_cull) noexcept {
    if (indirect_iova == 0ull || draw_count == 0u) return false;
    const bool is_indexed = (subop_mode == 0x4u || subop_mode == 0x7u);
    if (is_indexed && index_buffer_va == 0ull) return false;
    const bool use_restart =
        is_indexed &&
        (topo == PrimitiveTopology::TriangleStrip || topo == PrimitiveTopology::TriangleFan ||
         topo == PrimitiveTopology::LineStrip);
    const uint32_t pc_cntl = use_restart ? 1u /* PRIMITIVE_RESTART */ : 0u;
    if (!s.emit_reg(regs::kPcCntl, pc_cntl)) return false;
    if (!s.emit_reg(regs::kVpcPcCntl, pc_cntl)) return false;
    if (use_restart) {
        const uint32_t restart_idx =
            (index_type == IndexType::Uint32) ? 0xffffffffu : 0xffffu;
        if (!s.emit_reg(regs::kPcRestartIndex, restart_idx)) return false;
    }
    if (!s.emit_reg(regs::kPcPsCntl, 0u)) return false;
    return s.emit_draw_indirect_multi(static_cast<uint32_t>(topo), subop_mode, draw_count,
                                      indirect_iova, stride, index_buffer_va, max_indices,
                                      static_cast<uint32_t>(index_type), count_iova, dst_off,
                                      vis_cull);
}

} // namespace snapmetal::a750
