#pragma once

#include "snapmetal/a750_hw.hpp"

#include <cstdint>

namespace snapmetal::gmem {

inline constexpr uint32_t kMaxColorAttachments = 8u;

enum class StorageMode : uint8_t {
    Private = 0,
    Shared = 1,
    Memoryless = 2,
};

enum class LoadAction : uint8_t {
    DontCare = 0,
    Load = 1,
    Clear = 2,
};

enum class StoreAction : uint8_t {
    DontCare = 0,
    Store = 1,
    MultisampleResolve = 2,
    StoreAndMultisampleResolve = 3,
};

enum class PixelFormat : uint16_t {
    Invalid = 0,
    A8Unorm = 1,
    R8Unorm = 10,
    R8Snorm = 12,
    R8Uint = 13,
    R8Sint = 14,
    R16Unorm = 20,
    R16Snorm = 22,
    R16Uint = 23,
    R16Sint = 24,
    R16Float = 25,
    RG8Unorm = 30,
    RG8Snorm = 32,
    RG8Uint = 33,
    RG8Sint = 34,
    B5G6R5Unorm = 40,
    A1BGR5Unorm = 41,
    ABGR4Unorm = 42,
    BGR5A1Unorm = 43,
    R32Uint = 53,
    R32Sint = 54,
    R32Float = 55,
    RG16Unorm = 60,
    RG16Snorm = 62,
    RG16Uint = 63,
    RG16Sint = 64,
    RG16Float = 65,
    RGBA8Unorm = 70,
    RGBA8Snorm = 72,
    RGBA8Uint = 73,
    RGBA8Sint = 74,
    BGRA8Unorm = 80,
    RGB10A2Unorm = 90,
    RGB10A2Uint = 91,
    RG11B10Float = 92,
    RGB9E5Float = 93,
    BGR10A2Unorm = 94,
    RG32Uint = 103,
    RG32Sint = 104,
    RG32Float = 105,
    RGBA16Unorm = 110,
    RGBA16Snorm = 112,
    RGBA16Uint = 113,
    RGBA16Sint = 114,
    RGBA16Float = 115,
    RGBA32Uint = 123,
    RGBA32Sint = 124,
    RGBA32Float = 125,
    // BC / S3TC / RGTC / BPTC compressed formats (exact Apple MTLPixelFormat raw values)
    BC1_RGBA = 130,
    BC1_RGBA_sRGB = 131,
    BC2_RGBA = 132,
    BC2_RGBA_sRGB = 133,
    BC3_RGBA = 134,
    BC3_RGBA_sRGB = 135,
    BC4_RUnorm = 140,
    BC4_RSnorm = 141,
    BC5_RGUnorm = 142,
    BC5_RGSnorm = 143,
    BC6H_RGBFloat = 150,
    BC6H_RGBUfloat = 151,
    BC7_RGBAUnorm = 152,
    BC7_RGBAUnorm_sRGB = 153,
    // EAC / ETC2 / ASTC compressed formats (exact Apple MTLPixelFormat raw values)
    EAC_R11Unorm = 170,
    EAC_R11Snorm = 172,
    EAC_RG11Unorm = 174,
    EAC_RG11Snorm = 176,
    EAC_RGBA8 = 178,
    EAC_RGBA8_sRGB = 179,
    ETC2_RGB8 = 180,
    ETC2_RGB8_sRGB = 181,
    ETC2_RGB8A1 = 182,
    ETC2_RGB8A1_sRGB = 183,
    ASTC_4x4_sRGB = 186,
    ASTC_5x4_sRGB = 187,
    ASTC_5x5_sRGB = 188,
    ASTC_6x5_sRGB = 189,
    ASTC_6x6_sRGB = 190,
    ASTC_8x5_sRGB = 192,
    ASTC_8x6_sRGB = 193,
    ASTC_8x8_sRGB = 194,
    ASTC_10x5_sRGB = 195,
    ASTC_10x6_sRGB = 196,
    ASTC_10x8_sRGB = 197,
    ASTC_10x10_sRGB = 198,
    ASTC_12x10_sRGB = 199,
    ASTC_12x12_sRGB = 200,
    ASTC_4x4_LDR = 204,
    ASTC_5x4_LDR = 205,
    ASTC_5x5_LDR = 206,
    ASTC_6x5_LDR = 207,
    ASTC_6x6_LDR = 208,
    ASTC_8x5_LDR = 210,
    ASTC_8x6_LDR = 211,
    ASTC_8x8_LDR = 212,
    ASTC_10x5_LDR = 213,
    ASTC_10x6_LDR = 214,
    ASTC_10x8_LDR = 215,
    ASTC_10x10_LDR = 216,
    ASTC_12x10_LDR = 217,
    ASTC_12x12_LDR = 218,
    ASTC_4x4_HDR = 222,
    ASTC_5x4_HDR = 223,
    ASTC_5x5_HDR = 224,
    ASTC_6x5_HDR = 225,
    ASTC_6x6_HDR = 226,
    ASTC_8x5_HDR = 228,
    ASTC_8x6_HDR = 229,
    ASTC_8x8_HDR = 230,
    ASTC_10x5_HDR = 231,
    ASTC_10x6_HDR = 232,
    ASTC_10x8_HDR = 233,
    ASTC_10x10_HDR = 234,
    ASTC_12x10_HDR = 235,
    ASTC_12x12_HDR = 236,
    GBGR422 = 240,
    BGRG422 = 241,
    Depth16Unorm = 250,
    Depth32Float = 252,
    Stencil8 = 253,
    Depth32Float_Stencil8 = 260,
    X32_Stencil8 = 261,
    BGRA10XR = 552,
    BGR10XR = 554,
};

/// Returns bytes per pixel (or bytes per compressed block for BC/EAC/ETC2/ASTC) (0 if invalid).
[[nodiscard]] constexpr uint32_t pixel_format_cpp(PixelFormat fmt) noexcept {
    switch (fmt) {
    case PixelFormat::A8Unorm:
    case PixelFormat::R8Unorm:
    case PixelFormat::R8Snorm:
    case PixelFormat::R8Uint:
    case PixelFormat::R8Sint:
    case PixelFormat::Stencil8:
    case PixelFormat::X32_Stencil8:
        return 1u;
    case PixelFormat::R16Unorm:
    case PixelFormat::R16Snorm:
    case PixelFormat::R16Uint:
    case PixelFormat::R16Sint:
    case PixelFormat::R16Float:
    case PixelFormat::RG8Unorm:
    case PixelFormat::RG8Snorm:
    case PixelFormat::RG8Uint:
    case PixelFormat::RG8Sint:
    case PixelFormat::B5G6R5Unorm:
    case PixelFormat::A1BGR5Unorm:
    case PixelFormat::ABGR4Unorm:
    case PixelFormat::BGR5A1Unorm:
    case PixelFormat::GBGR422:
    case PixelFormat::BGRG422:
    case PixelFormat::Depth16Unorm:
        return 2u;
    case PixelFormat::R32Uint:
    case PixelFormat::R32Sint:
    case PixelFormat::R32Float:
    case PixelFormat::RG16Unorm:
    case PixelFormat::RG16Snorm:
    case PixelFormat::RG16Uint:
    case PixelFormat::RG16Sint:
    case PixelFormat::RG16Float:
    case PixelFormat::RGBA8Unorm:
    case PixelFormat::RGBA8Snorm:
    case PixelFormat::RGBA8Uint:
    case PixelFormat::RGBA8Sint:
    case PixelFormat::BGRA8Unorm:
    case PixelFormat::RGB10A2Unorm:
    case PixelFormat::RGB10A2Uint:
    case PixelFormat::RG11B10Float:
    case PixelFormat::RGB9E5Float:
    case PixelFormat::BGR10A2Unorm:
    case PixelFormat::BGR10XR:
    case PixelFormat::Depth32Float:
    case PixelFormat::Depth32Float_Stencil8:
        return 4u;
    case PixelFormat::RG32Uint:
    case PixelFormat::RG32Sint:
    case PixelFormat::RG32Float:
    case PixelFormat::RGBA16Unorm:
    case PixelFormat::RGBA16Snorm:
    case PixelFormat::RGBA16Uint:
    case PixelFormat::RGBA16Sint:
    case PixelFormat::RGBA16Float:
    case PixelFormat::BGRA10XR:
    case PixelFormat::BC1_RGBA:
    case PixelFormat::BC1_RGBA_sRGB:
    case PixelFormat::BC4_RUnorm:
    case PixelFormat::BC4_RSnorm:
    case PixelFormat::EAC_R11Unorm:
    case PixelFormat::EAC_R11Snorm:
    case PixelFormat::ETC2_RGB8:
    case PixelFormat::ETC2_RGB8_sRGB:
    case PixelFormat::ETC2_RGB8A1:
    case PixelFormat::ETC2_RGB8A1_sRGB:
        return 8u;
    case PixelFormat::RGBA32Uint:
    case PixelFormat::RGBA32Sint:
    case PixelFormat::RGBA32Float:
    case PixelFormat::BC2_RGBA:
    case PixelFormat::BC2_RGBA_sRGB:
    case PixelFormat::BC3_RGBA:
    case PixelFormat::BC3_RGBA_sRGB:
    case PixelFormat::BC5_RGUnorm:
    case PixelFormat::BC5_RGSnorm:
    case PixelFormat::BC6H_RGBFloat:
    case PixelFormat::BC6H_RGBUfloat:
    case PixelFormat::BC7_RGBAUnorm:
    case PixelFormat::BC7_RGBAUnorm_sRGB:
    case PixelFormat::EAC_RG11Unorm:
    case PixelFormat::EAC_RG11Snorm:
    case PixelFormat::EAC_RGBA8:
    case PixelFormat::EAC_RGBA8_sRGB:
    case PixelFormat::ASTC_4x4_sRGB:
    case PixelFormat::ASTC_5x4_sRGB:
    case PixelFormat::ASTC_5x5_sRGB:
    case PixelFormat::ASTC_6x5_sRGB:
    case PixelFormat::ASTC_6x6_sRGB:
    case PixelFormat::ASTC_8x5_sRGB:
    case PixelFormat::ASTC_8x6_sRGB:
    case PixelFormat::ASTC_8x8_sRGB:
    case PixelFormat::ASTC_10x5_sRGB:
    case PixelFormat::ASTC_10x6_sRGB:
    case PixelFormat::ASTC_10x8_sRGB:
    case PixelFormat::ASTC_10x10_sRGB:
    case PixelFormat::ASTC_12x10_sRGB:
    case PixelFormat::ASTC_12x12_sRGB:
    case PixelFormat::ASTC_4x4_LDR:
    case PixelFormat::ASTC_5x4_LDR:
    case PixelFormat::ASTC_5x5_LDR:
    case PixelFormat::ASTC_6x5_LDR:
    case PixelFormat::ASTC_6x6_LDR:
    case PixelFormat::ASTC_8x5_LDR:
    case PixelFormat::ASTC_8x6_LDR:
    case PixelFormat::ASTC_8x8_LDR:
    case PixelFormat::ASTC_10x5_LDR:
    case PixelFormat::ASTC_10x6_LDR:
    case PixelFormat::ASTC_10x8_LDR:
    case PixelFormat::ASTC_10x10_LDR:
    case PixelFormat::ASTC_12x10_LDR:
    case PixelFormat::ASTC_12x12_LDR:
    case PixelFormat::ASTC_4x4_HDR:
    case PixelFormat::ASTC_5x4_HDR:
    case PixelFormat::ASTC_5x5_HDR:
    case PixelFormat::ASTC_6x5_HDR:
    case PixelFormat::ASTC_6x6_HDR:
    case PixelFormat::ASTC_8x5_HDR:
    case PixelFormat::ASTC_8x6_HDR:
    case PixelFormat::ASTC_8x8_HDR:
    case PixelFormat::ASTC_10x5_HDR:
    case PixelFormat::ASTC_10x6_HDR:
    case PixelFormat::ASTC_10x8_HDR:
    case PixelFormat::ASTC_10x10_HDR:
    case PixelFormat::ASTC_12x10_HDR:
    case PixelFormat::ASTC_12x12_HDR:
        return 16u;
    case PixelFormat::Invalid:
    default:
        return 0u;
    }
}

/// Returns true for block-compressed pixel formats (BC1-BC7, EAC/ETC2, ASTC LDR/sRGB/HDR).
[[nodiscard]] constexpr bool is_compressed_format(PixelFormat fmt) noexcept {
    switch (fmt) {
    case PixelFormat::BC1_RGBA:
    case PixelFormat::BC1_RGBA_sRGB:
    case PixelFormat::BC2_RGBA:
    case PixelFormat::BC2_RGBA_sRGB:
    case PixelFormat::BC3_RGBA:
    case PixelFormat::BC3_RGBA_sRGB:
    case PixelFormat::BC4_RUnorm:
    case PixelFormat::BC4_RSnorm:
    case PixelFormat::BC5_RGUnorm:
    case PixelFormat::BC5_RGSnorm:
    case PixelFormat::BC6H_RGBFloat:
    case PixelFormat::BC6H_RGBUfloat:
    case PixelFormat::BC7_RGBAUnorm:
    case PixelFormat::BC7_RGBAUnorm_sRGB:
    case PixelFormat::EAC_R11Unorm:
    case PixelFormat::EAC_R11Snorm:
    case PixelFormat::EAC_RG11Unorm:
    case PixelFormat::EAC_RG11Snorm:
    case PixelFormat::EAC_RGBA8:
    case PixelFormat::EAC_RGBA8_sRGB:
    case PixelFormat::ETC2_RGB8:
    case PixelFormat::ETC2_RGB8_sRGB:
    case PixelFormat::ETC2_RGB8A1:
    case PixelFormat::ETC2_RGB8A1_sRGB:
    case PixelFormat::ASTC_4x4_sRGB:
    case PixelFormat::ASTC_5x4_sRGB:
    case PixelFormat::ASTC_5x5_sRGB:
    case PixelFormat::ASTC_6x5_sRGB:
    case PixelFormat::ASTC_6x6_sRGB:
    case PixelFormat::ASTC_8x5_sRGB:
    case PixelFormat::ASTC_8x6_sRGB:
    case PixelFormat::ASTC_8x8_sRGB:
    case PixelFormat::ASTC_10x5_sRGB:
    case PixelFormat::ASTC_10x6_sRGB:
    case PixelFormat::ASTC_10x8_sRGB:
    case PixelFormat::ASTC_10x10_sRGB:
    case PixelFormat::ASTC_12x10_sRGB:
    case PixelFormat::ASTC_12x12_sRGB:
    case PixelFormat::ASTC_4x4_LDR:
    case PixelFormat::ASTC_5x4_LDR:
    case PixelFormat::ASTC_5x5_LDR:
    case PixelFormat::ASTC_6x5_LDR:
    case PixelFormat::ASTC_6x6_LDR:
    case PixelFormat::ASTC_8x5_LDR:
    case PixelFormat::ASTC_8x6_LDR:
    case PixelFormat::ASTC_8x8_LDR:
    case PixelFormat::ASTC_10x5_LDR:
    case PixelFormat::ASTC_10x6_LDR:
    case PixelFormat::ASTC_10x8_LDR:
    case PixelFormat::ASTC_10x10_LDR:
    case PixelFormat::ASTC_12x10_LDR:
    case PixelFormat::ASTC_12x12_LDR:
    case PixelFormat::ASTC_4x4_HDR:
    case PixelFormat::ASTC_5x4_HDR:
    case PixelFormat::ASTC_5x5_HDR:
    case PixelFormat::ASTC_6x5_HDR:
    case PixelFormat::ASTC_6x6_HDR:
    case PixelFormat::ASTC_8x5_HDR:
    case PixelFormat::ASTC_8x6_HDR:
    case PixelFormat::ASTC_8x8_HDR:
    case PixelFormat::ASTC_10x5_HDR:
    case PixelFormat::ASTC_10x6_HDR:
    case PixelFormat::ASTC_10x8_HDR:
    case PixelFormat::ASTC_10x10_HDR:
    case PixelFormat::ASTC_12x10_HDR:
    case PixelFormat::ASTC_12x12_HDR:
        return true;
    default:
        return false;
    }
}

/// Returns block dimensions `(bw, bh)` in texels (`1x1` for uncompressed formats).
constexpr bool pixel_format_block_dims(PixelFormat fmt, uint32_t* bw, uint32_t* bh) noexcept {
    uint32_t w = 1u;
    uint32_t h = 1u;
    switch (fmt) {
    case PixelFormat::Invalid:
        if (bw) *bw = 0u;
        if (bh) *bh = 0u;
        return false;
    case PixelFormat::BC1_RGBA:
    case PixelFormat::BC1_RGBA_sRGB:
    case PixelFormat::BC2_RGBA:
    case PixelFormat::BC2_RGBA_sRGB:
    case PixelFormat::BC3_RGBA:
    case PixelFormat::BC3_RGBA_sRGB:
    case PixelFormat::BC4_RUnorm:
    case PixelFormat::BC4_RSnorm:
    case PixelFormat::BC5_RGUnorm:
    case PixelFormat::BC5_RGSnorm:
    case PixelFormat::BC6H_RGBFloat:
    case PixelFormat::BC6H_RGBUfloat:
    case PixelFormat::BC7_RGBAUnorm:
    case PixelFormat::BC7_RGBAUnorm_sRGB:
    case PixelFormat::EAC_R11Unorm:
    case PixelFormat::EAC_R11Snorm:
    case PixelFormat::EAC_RG11Unorm:
    case PixelFormat::EAC_RG11Snorm:
    case PixelFormat::EAC_RGBA8:
    case PixelFormat::EAC_RGBA8_sRGB:
    case PixelFormat::ETC2_RGB8:
    case PixelFormat::ETC2_RGB8_sRGB:
    case PixelFormat::ETC2_RGB8A1:
    case PixelFormat::ETC2_RGB8A1_sRGB:
    case PixelFormat::ASTC_4x4_sRGB:
    case PixelFormat::ASTC_4x4_LDR:
    case PixelFormat::ASTC_4x4_HDR:
        w = 4u; h = 4u; break;
    case PixelFormat::ASTC_5x4_sRGB:
    case PixelFormat::ASTC_5x4_LDR:
    case PixelFormat::ASTC_5x4_HDR:
        w = 5u; h = 4u; break;
    case PixelFormat::ASTC_5x5_sRGB:
    case PixelFormat::ASTC_5x5_LDR:
    case PixelFormat::ASTC_5x5_HDR:
        w = 5u; h = 5u; break;
    case PixelFormat::ASTC_6x5_sRGB:
    case PixelFormat::ASTC_6x5_LDR:
    case PixelFormat::ASTC_6x5_HDR:
        w = 6u; h = 5u; break;
    case PixelFormat::ASTC_6x6_sRGB:
    case PixelFormat::ASTC_6x6_LDR:
    case PixelFormat::ASTC_6x6_HDR:
        w = 6u; h = 6u; break;
    case PixelFormat::ASTC_8x5_sRGB:
    case PixelFormat::ASTC_8x5_LDR:
    case PixelFormat::ASTC_8x5_HDR:
        w = 8u; h = 5u; break;
    case PixelFormat::ASTC_8x6_sRGB:
    case PixelFormat::ASTC_8x6_LDR:
    case PixelFormat::ASTC_8x6_HDR:
        w = 8u; h = 6u; break;
    case PixelFormat::ASTC_8x8_sRGB:
    case PixelFormat::ASTC_8x8_LDR:
    case PixelFormat::ASTC_8x8_HDR:
        w = 8u; h = 8u; break;
    case PixelFormat::ASTC_10x5_sRGB:
    case PixelFormat::ASTC_10x5_LDR:
    case PixelFormat::ASTC_10x5_HDR:
        w = 10u; h = 5u; break;
    case PixelFormat::ASTC_10x6_sRGB:
    case PixelFormat::ASTC_10x6_LDR:
    case PixelFormat::ASTC_10x6_HDR:
        w = 10u; h = 6u; break;
    case PixelFormat::ASTC_10x8_sRGB:
    case PixelFormat::ASTC_10x8_LDR:
    case PixelFormat::ASTC_10x8_HDR:
        w = 10u; h = 8u; break;
    case PixelFormat::ASTC_10x10_sRGB:
    case PixelFormat::ASTC_10x10_LDR:
    case PixelFormat::ASTC_10x10_HDR:
        w = 10u; h = 10u; break;
    case PixelFormat::ASTC_12x10_sRGB:
    case PixelFormat::ASTC_12x10_LDR:
    case PixelFormat::ASTC_12x10_HDR:
        w = 12u; h = 10u; break;
    case PixelFormat::ASTC_12x12_sRGB:
    case PixelFormat::ASTC_12x12_LDR:
    case PixelFormat::ASTC_12x12_HDR:
        w = 12u; h = 12u; break;
    default:
        w = 1u; h = 1u; break;
    }
    if (bw) *bw = w;
    if (bh) *bh = h;
    return true;
}

struct AttachmentDesc {
    bool active = false;
    PixelFormat format = PixelFormat::Invalid;
    StorageMode storage = StorageMode::Private;
    LoadAction load = LoadAction::DontCare;
    StoreAction store = StoreAction::DontCare;
    uint8_t samples = 1;
};

struct RenderPassConfig {
    uint32_t target_width = 0;
    uint32_t target_height = 0;
    AttachmentDesc colors[kMaxColorAttachments]{};
    AttachmentDesc depth{};
    AttachmentDesc stencil{};
    /// Explicit Apple `imageblock<T>` size in bytes per sample (0 when unused or implicit-only).
    uint32_t imageblock_bytes_per_sample = 0;
    uint8_t imageblock_samples = 1;
    /// Optional Apple Tile Shader tile size (`{16,32} x {8,16,32}`); bin dimensions divide cleanly.
    uint32_t tile_w = 0;
    uint32_t tile_h = 0;
    /// Layered rendering slice count (`renderTargetArrayLength`, default 1).
    uint32_t array_layers = 1;
    /// Experiment (no hardware evidence, device A/B only): a pass without depth/stencil also lays
    /// attachments over the 0x60000 bytes at 0x24c000 that the CCU depth cache is given. The depth
    /// cache register keeps pointing there; the assumption under test is that the hardware does not
    /// touch its depth cache while no depth/stencil buffer is bound.
    bool reclaim_depth_cache = false;
};

struct PlannedAttachment {
    bool active = false;
    bool in_gmem = false;
    bool requires_dram_backing = false;
    bool needs_gmem_load = false;
    bool needs_gmem_store = false;
    uint32_t cpp = 0;
    uint32_t gmem_offset = 0;
    uint32_t gmem_size = 0;
    uint32_t gmem_layer_size = 0; ///< Per-layer byte footprint (`gmem_size / array_layers`)
};

struct GmemPlan {
    bool valid = false;
    bool uses_gmem = false;
    bool splits_pass = false; ///< Always false in SnapMetal: Memoryless stays in-tile.
    uint32_t usable_gmem_bytes = 0;
    uint32_t used_gmem_bytes = 0;
    uint32_t bin_w = 0;
    uint32_t bin_h = 0;
    uint32_t num_bins_x = 0;
    uint32_t num_bins_y = 0;
    PlannedAttachment colors[kMaxColorAttachments]{};
    PlannedAttachment depth{};
    PlannedAttachment stencil{};
    PlannedAttachment explicit_imageblock{}; ///< On-chip GMEM arena for explicit `imageblock<T>` (0 B DRAM).
    uint32_t ccu_color_offset = 0x2ac000u;
    uint32_t ccu_depth_offset = 0x2a0000u;
    bool has_depth_stencil = false;
    uint32_t array_layers = 1;
};

/// FlexRender heuristic inputs for selecting GMEM vs Sysmem Direct Render per pass.
struct FlexRenderHint {
    bool has_memoryless = false;
    bool has_tile_shader = false;
    bool has_explicit_imageblock = false;
    bool has_fb_fetch = false;
    bool has_rog = false;
    bool has_frag_uav_store = false;
    bool has_msaa = false;
    uint32_t draw_count = 0;
    uint32_t total_vertices = 0;
    uint32_t active_color_count = 0;
    uint64_t target_bytes = 0;
    bool has_depth_or_stencil = false;
    bool any_clear = false;
    bool any_load = false;
    bool any_dontcare_store = false;
    bool any_uncompressed_linear = false;
    bool any_horiz_unpadded_linear = false;
    bool want_vsc = false;
    /// Optional cached env overrides (`-1` = read getenv dynamically for standalone/host tests).
    int8_t force_sysmem_override = -1;
    /// Optional cached `SNAPMETAL_GMEM_MODE` (`-1`=getenv, `0`=auto, `1`=off/required, `2`=always).
    int8_t gmem_mode_override = -1;
    uint32_t array_layers = 1;
};

/// Geometry of a linear GMEM `BLIT_EVENT_STORE` into one color destination.
/// The A750 resolve engine writes whole 16-pixel blocks horizontally (and at least 64 bytes), so a
/// store window ending at `width` really ends at `align16(width)`. That is harmless while the row
/// pitch covers the padded block (the extra pixels land in row padding), but when the pitch is
/// tighter (`horiz_unpadded`, only possible for cpp >= 8 with a 64B-aligned imported pitch) the
/// last block spills into the start of the next row.
struct LinearStoreGeometry {
    uint32_t horiz_pitch = 0;    ///< Row bytes the padded block store needs.
    bool horiz_unpadded = false; ///< horiz_pitch > pitch_bytes.
    /// First column that cannot be stored directly. Multiple of max(16, 64 / cpp) pixels, so a
    /// store window clipped to `[.., edge_x0)` ends exactly on a 16-pixel / 64-byte boundary.
    /// Equals `width` when nothing needs special handling.
    uint32_t edge_x0 = 0;
};
[[nodiscard]] LinearStoreGeometry linear_store_geometry(uint32_t width, uint32_t pitch_bytes,
                                                        uint32_t cpp) noexcept;

/// How one bin's color store reaches a linear destination that needs protection.
enum class BinStoreRoute : uint8_t {
    Direct = 0,                ///< Normal store straight into the destination.
    ShadowOnly = 1,            ///< Store only into the padded shadow; copied back after the pass.
    DirectClippedPlusEdge = 2, ///< Store `[x0, edge_x0)` directly + whole bin into the shadow;
                               ///< only columns `[edge_x0, width)` are copied back.
};
[[nodiscard]] BinStoreRoute route_bin_store(bool full_height_shadow,
                                            bool bottom_row_shadow,
                                            bool edge_mode,
                                            bool is_bottom_row,
                                            uint32_t bin_x0,
                                            uint32_t bin_w,
                                            uint32_t edge_x0) noexcept;

/// Native Metal-to-Adreno 750 GMEM tile planner.
/// Unlike Vulkan turnip/metal2vulkan translators, `StorageMode::Memoryless`
/// attachments and explicit Apple `imageblock<T>` arenas are placed directly in on-chip GMEM
/// with zero DRAM backing and zero pass splits.
class GmemPlanner {
public:
    [[nodiscard]] static GmemPlan plan(const RenderPassConfig& cfg,
                                       uint32_t total_gmem_bytes = a750::kGmemBytes) noexcept;

    /// Decides whether a pass should execute in on-chip GMEM vs Sysmem Direct Render.
    /// Always returns true when required by Metal semantics (Memoryless, TileShader, Imageblock,
    /// MSAA > 1x, programmable blending `fb_fetch`, or ROG); otherwise balances bandwidth savings
    /// against binning overhead (and respects `SNAPMETAL_FORCE_SYSMEM` / `SNAPMETAL_GMEM_MODE`).
    [[nodiscard]] static bool should_use_gmem(const GmemPlan& plan,
                                              const FlexRenderHint& hint) noexcept;
};

} // namespace snapmetal::gmem
