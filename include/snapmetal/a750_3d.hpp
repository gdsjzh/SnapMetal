#pragma once

#include "snapmetal/a750_hw.hpp"
#include "snapmetal/gmem_planner.hpp"
#include "snapmetal/ir3_codegen.hpp"
#include "snapmetal/pm4_encoder.hpp"

#include <cstdint>
#include <cstddef>
#include <vector>

namespace snapmetal::a750 {

enum class BlendFactor : uint8_t {
    Zero = 0,
    One = 1,
    SrcColor = 4,
    OneMinusSrcColor = 5,
    SrcAlpha = 6,
    OneMinusSrcAlpha = 7,
    DstColor = 8,
    OneMinusDstColor = 9,
    DstAlpha = 10,
    OneMinusDstAlpha = 11,
    ConstantColor = 12,
    OneMinusConstantColor = 13,
    ConstantAlpha = 14,
    OneMinusConstantAlpha = 15,
    SrcAlphaSaturate = 16,
    Src1Color = 20,
    OneMinusSrc1Color = 21,
    Src1Alpha = 22,
    OneMinusSrc1Alpha = 23,
};

enum class BlendOp : uint8_t {
    Add = 0,
    Subtract = 1,
    ReverseSubtract = 2,
    Min = 3,
    Max = 4,
};

struct ColorBlendState {
    bool blend_enable = false;
    uint8_t write_mask = 0xfu;
    BlendFactor src_rgb = BlendFactor::One;
    BlendFactor dst_rgb = BlendFactor::Zero;
    BlendOp op_rgb = BlendOp::Add;
    BlendFactor src_alpha = BlendFactor::One;
    BlendFactor dst_alpha = BlendFactor::Zero;
    BlendOp op_alpha = BlendOp::Add;
};

enum class CompareFunc : uint8_t {
    Never = 0,
    Less = 1,
    Equal = 2,
    LessEqual = 3,
    Greater = 4,
    NotEqual = 5,
    GreaterEqual = 6,
    Always = 7,
};

/// `adreno_stencil_op` values (`adreno_common.xml`), matching `MTLStencilOperation` 1:1.
enum class StencilOp : uint8_t {
    Keep = 0,
    Zero = 1,
    Replace = 2,
    IncrClamp = 3,
    DecrClamp = 4,
    Invert = 5,
    IncrWrap = 6,
    DecrWrap = 7,
};

struct StencilFaceState {
    CompareFunc compare = CompareFunc::Always;
    StencilOp fail_op = StencilOp::Keep;
    StencilOp depth_fail_op = StencilOp::Keep;
    StencilOp pass_op = StencilOp::Keep;
    uint8_t read_mask = 0xffu;
    uint8_t write_mask = 0xffu;
};

enum class CullMode : uint8_t {
    None = 0,
    Front = 1,
    Back = 2,
};

enum class FrontFace : uint8_t {
    CounterClockwise = 0,
    Clockwise = 1,
};

enum class FillMode : uint8_t {
    Fill = 3,   // POLYMODE6_TRIANGLES
    Lines = 2,  // POLYMODE6_LINES
    Points = 1, // POLYMODE6_POINTS
};

enum class TextureDim : uint8_t {
    Tex1D = 0,     // A6XX_TEX_1D
    Tex2D = 1,     // A6XX_TEX_2D
    TexCube = 2,   // A6XX_TEX_CUBE
    Tex3D = 3,     // A6XX_TEX_3D
    TexBuffer = 4, // A6XX_TEX_BUFFER
};

enum class PrimitiveTopology : uint8_t {
    PointList = 9,
    LineList = 2,
    LineStrip = 3,
    TriangleList = 4,
    TriangleFan = 5,
    TriangleStrip = 6,
};

enum class IndexType : uint8_t {
    Uint16 = 1, // a4xx_index_size: INDEX4_SIZE_16_BIT
    Uint32 = 2, // a4xx_index_size: INDEX4_SIZE_32_BIT
};

enum class TexFilter : uint8_t {
    Nearest = 0,
    Linear = 1,
};

enum class TexWrap : uint8_t {
    Repeat = 0,
    ClampToEdge = 1,
    MirrorRepeat = 2,
    ClampToBorder = 3,
    MirrorClampToEdge = 4, // A6XX_TEX_MIRROR_CLAMP
};

enum class VertexFormat : uint8_t {
    Float1 = 1,
    Float2 = 2,
    Float3 = 3,
    Float4 = 4,
    UChar4Norm = 5,
    Half4 = 6,
    UChar4NormBgra = 7,
    Half1 = 8,
    Half2 = 9,
    Half3 = 10,
    UShort2Norm = 11,
    UShort4Norm = 12,
    Short2Norm = 13,
    Short4Norm = 14,
    UChar4 = 15,
    UShort2 = 16,
    UShort4 = 17,
    UChar1 = 18,
    UChar2 = 19,
    UChar3 = 20,
    UChar1Norm = 21,
    UChar2Norm = 22,
    UChar3Norm = 23,
    Char1 = 24,
    Char2 = 25,
    Char3 = 26,
    Char4 = 27,
    Char1Norm = 28,
    Char2Norm = 29,
    Char3Norm = 30,
    Char4Norm = 31,
    UShort1 = 32,
    UShort3 = 33,
    UShort1Norm = 34,
    UShort3Norm = 35,
    Short1 = 36,
    Short2 = 37,
    Short3 = 38,
    Short4 = 39,
    Short1Norm = 40,
    Short3Norm = 41,
    UInt1 = 42,
    UInt2 = 43,
    UInt3 = 44,
    UInt4 = 45,
    Int1 = 46,
    Int2 = 47,
    Int3 = 48,
    Int4 = 49,
    UInt1010102Norm = 50,
    Int1010102Norm = 51,
};

struct VertexAttributeDesc {
    uint32_t location = 0;      ///< Matches IR3 `vfd_inputs[i].location`
    uint32_t buffer_index = 0;  ///< Index into bound vertex buffer slots [0..31]
    uint32_t offset = 0;        ///< Byte offset within vertex element
    VertexFormat format = VertexFormat::Float4;
    bool instanced = false;
    uint32_t step_rate = 0;
};

struct VertexBufferLayoutDesc {
    uint32_t stride = 0;
    bool instanced = false;
    uint32_t step_rate = 0;
};

struct VertexBufferBinding {
    uint32_t slot = 0;
    uint64_t gpu_va = 0;
    uint32_t size = 0;
    uint32_t stride = 0;
};

struct Texture2DDesc {
    uint64_t gpu_va = 0;
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t depth = 1;
    uint32_t pitch_bytes = 64;
    uint32_t mip_levels = 1;
    gmem::PixelFormat format = gmem::PixelFormat::BGRA8Unorm;
    bool srgb = false;
    bool is_3d = false;
    TextureDim dim = TextureDim::Tex2D;
    TileMode tile_mode = TileMode::Linear;
    uint32_t array_layers = 1;
    /// Optional explicit 4 KiB-aligned per-layer (2D/array) or per-Z-slice (3D) stride in bytes.
    uint32_t array_pitch_bytes = 0;
    /// Optional explicit Metal swizzle: bit 31 = enabled; bytes [0..3] = MTLTextureSwizzle (R,G,B,A).
    uint32_t swizzle_packed = 0;
    /// Force sampled alpha = 1.0 even when backed by an alpha-bearing format (e.g. offscreen BGR10_XR -> RGBA16Float).
    bool force_opaque_alpha = false;
    /// True when encoding an image-store UAV descriptor (`stib.b` uses dest/storage format such as FmtA8Unorm / Fmt1010102UnormDest).
    bool is_storage_uav = false;
    /// MSAA sample count (1, 2, or 4).
    uint8_t samples = 1;
    /// UBWC 4.0 lossless compression metadata (for SnapMetal-owned Private TILE6_3 textures only).
    bool ubwc = false;
    uint64_t flag_gpu_va = 0;
    uint32_t flag_pitch_bytes = 0;
    uint32_t flag_array_pitch_bytes = 0;
    uint8_t flag_logw = 0;
    uint8_t flag_logh = 0;
};

enum class FastBorderColor : uint8_t {
    TransparentBlack = 0, // A6XX_BORDER_COLOR_0_0_0_0
    OpaqueBlack = 1,      // A6XX_BORDER_COLOR_0_0_0_1
    OpaqueWhite = 3,      // A6XX_BORDER_COLOR_1_1_1_1
};

struct SamplerDesc {
    TexFilter min_filter = TexFilter::Linear;
    TexFilter mag_filter = TexFilter::Linear;
    bool mip_linear = false;
    /// True for `MTLSamplerMipFilterNotMipmapped` / unnormalized coords (`A6XX_TEX_SAMP_1` bit 6 disables mipmapping!).
    bool mip_none = false;
    TexWrap wrap_s = TexWrap::ClampToEdge;
    TexWrap wrap_t = TexWrap::ClampToEdge;
    TexWrap wrap_r = TexWrap::ClampToEdge;
    bool normalized_coords = true;
    float min_lod = 0.0f;
    float max_lod = 0.0f;
    FastBorderColor border_color = FastBorderColor::TransparentBlack;
    uint8_t max_anisotropy = 1;
    CompareFunc compare_func = CompareFunc::Never;
    bool compare_enable = false;
    uint8_t reduction_mode = 0; ///< 0=average, 1=min, 2=max (`a6xx_reduction_mode`)
    float lod_bias = 0.0f;
};

/// Adreno A6XX/A7XX `TILE6_LINEAR` (`PITCHALIGN=0`, 64B alignment) mipmap layout.
struct LinearMipLayout {
    static constexpr uint32_t kMaxMips = 16u;
    uint32_t mip_levels = 1u;
    uint32_t width[kMaxMips]{};
    uint32_t height[kMaxMips]{};
    uint32_t pitch[kMaxMips]{};
    uint64_t offset[kMaxMips]{};
    uint64_t slice_stride[kMaxMips]{}; ///< Per-Z-slice stride (4 KiB-aligned for 3D textures)
    uint64_t level_bytes[kMaxMips]{};
    uint64_t layer_stride = 0u; ///< 4 KiB-aligned stride per array layer (`TEX_CONST_3.ARRAY_PITCH`)
    uint64_t total_bytes = 0u;  ///< `layer_stride * array_layers`
};

struct ViewportDesc {
    float origin_x = 0.0f;
    float origin_y = 0.0f;
    float width = 1.0f;
    float height = 1.0f;
    float znear = 0.0f;
    float zfar = 1.0f;
};

struct ScissorRect {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t width = 1;
    uint32_t height = 1;
};

struct SamplePosition {
    float x = 0.5f;
    float y = 0.5f;
};

struct ColorAttachmentTarget {
    bool active = false;
    uint64_t gpu_va = 0;
    uint32_t pitch_bytes = 0;
    uint32_t array_pitch_bytes = 0;
    gmem::PixelFormat format = gmem::PixelFormat::BGRA8Unorm;
    bool srgb = false;
    TileMode tile_mode = TileMode::Linear;
    gmem::LoadAction load = gmem::LoadAction::Clear;
    gmem::StoreAction store = gmem::StoreAction::Store;
    float clear_rgba[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    uint8_t samples = 1;
    /// Optional 1x resolve target for `StoreAction::MultisampleResolve` (hardware MSAA resolve!).
    uint64_t resolve_gpu_va = 0;
    uint32_t resolve_pitch_bytes = 0;
    uint32_t resolve_array_pitch_bytes = 0;
    TileMode resolve_tile_mode = TileMode::Linear;
    bool resolve_ubwc = false;
    uint64_t resolve_flag_gpu_va = 0;
    uint32_t resolve_flag_pitch_bytes = 0;
    uint32_t resolve_flag_array_pitch_bytes = 0;
    bool ubwc = false;
    uint64_t flag_gpu_va = 0;
    uint32_t flag_pitch_bytes = 0;
    uint32_t flag_array_pitch_bytes = 0;
    /// Optional vertical destination offset subtracted during `emit_gmem_tile_pass_resolve`
    /// so bottom-strip linear shadow bounces resolve rows `[y0..y1]` into `[0..strip_h-1]`.
    uint32_t resolve_y_offset = 0;
    /// Right-edge protection for linear destinations whose pitch cannot hold the 16-pixel block
    /// store (`gmem::linear_store_geometry().horiz_unpadded`). When non-zero, the bounced store
    /// (MSAA resolve if `edge_on_resolve`, otherwise the plain store) is clipped to columns
    /// `< resolve_x_limit` (a multiple of 16 px / 64 B, so the block store ends exactly there),
    /// and, if `edge_shadow_va != 0`, the same bin is additionally stored UNCLIPPED into a linear
    /// shadow with a padded pitch. The caller copies columns `[resolve_x_limit, width)` back.
    uint32_t resolve_x_limit = 0;
    uint64_t edge_shadow_va = 0;
    uint32_t edge_shadow_pitch_bytes = 0;
    uint32_t edge_shadow_array_pitch_bytes = 0;
    bool edge_on_resolve = false;
    /// Vertical bottom-strip split (`bottom_y0 = height & ~31u`): when non-zero and
    /// `y0 < resolve_y_limit <= y1`, the direct store resolves `[y0, resolve_y_limit)` zero-copy
    /// and ONLY rows `[resolve_y_limit, y1]` bounce into `bottom_shadow_va` (with
    /// `bottom_shadow_y_offset` subtracted while keeping `RB_RESOLVE_WINDOW_OFFSET.y = y0 - y_shift`).
    uint32_t resolve_y_limit = 0;
    uint64_t bottom_shadow_va = 0;
    uint32_t bottom_shadow_pitch_bytes = 0;
    uint32_t bottom_shadow_array_pitch_bytes = 0;
    uint32_t bottom_shadow_y_offset = 0;
    bool bottom_on_resolve = false;
};

struct DepthAttachmentTarget {
    bool active = false;
    uint64_t gpu_va = 0;
    uint32_t pitch_bytes = 0;
    uint32_t array_pitch_bytes = 0;
    gmem::PixelFormat format = gmem::PixelFormat::Depth32Float;
    gmem::LoadAction load = gmem::LoadAction::DontCare;
    gmem::StoreAction store = gmem::StoreAction::DontCare;
    float clear_depth = 1.0f;
    uint8_t samples = 1;
    /// Optional 1x resolve target for MSAA depth resolve (`MultisampleResolve` / `StoreAndMultisampleResolve`).
    uint64_t resolve_gpu_va = 0;
    uint32_t resolve_pitch_bytes = 0;
    uint32_t resolve_array_pitch_bytes = 0;
    TileMode resolve_tile_mode = TileMode::Tile3;
    /// Optional Adreno A750 UBWC 4.0 flag buffer for Private 2D Depth32Float / Depth16Unorm attachments.
    bool ubwc = false;
    uint64_t flag_gpu_va = 0;
    uint32_t flag_pitch_bytes = 0;
    uint32_t flag_array_pitch_bytes = 0;
    bool resolve_ubwc = false;
    uint64_t resolve_flag_gpu_va = 0;
    uint32_t resolve_flag_pitch_bytes = 0;
    uint32_t resolve_flag_array_pitch_bytes = 0;
};

struct StencilAttachmentTarget {
    bool active = false;
    uint64_t gpu_va = 0;
    uint32_t pitch_bytes = 0;
    uint32_t array_pitch_bytes = 0;
    gmem::LoadAction load = gmem::LoadAction::DontCare;
    gmem::StoreAction store = gmem::StoreAction::DontCare;
    uint8_t clear_stencil = 0;
    uint8_t samples = 1;
    /// Optional 1x resolve target for MSAA stencil resolve (`MultisampleResolve` / `StoreAndMultisampleResolve`).
    uint64_t resolve_gpu_va = 0;
    uint32_t resolve_pitch_bytes = 0;
    uint32_t resolve_array_pitch_bytes = 0;
    TileMode resolve_tile_mode = TileMode::Tile3;
};

/// Hardware LRZ (Low-Resolution Z) buffer geometry for Adreno A750 (`a7xx_gen3`).
struct LrzBufferLayout {
    bool valid = false;
    uint32_t width_blocks = 0;   ///< LRZ blocks in X (8px/block for 1x MSAA)
    uint32_t height_blocks = 0;  ///< LRZ blocks in Y (8px/block for 1x MSAA)
    uint32_t pitch_bytes = 0;    ///< 64-byte aligned pitch (`width_blocks * 2`)
    uint64_t buffer_bytes = 0;   ///< 4 KiB-aligned LRZ buffer size
    uint64_t fast_clear_bytes = 0x1800u; ///< A7XX 0x1800B fd_lrzfc_layout fast-clear + metadata
};

/// Active per-pass hardware LRZ state passed into VSC binning & GMEM render encoders.
struct LrzBufferDesc {
    bool enabled = false;
    bool direction_greater = false; ///< false = LESS/LEQUAL, true = GREATER/GEQUAL
    bool enable_write_in_binning = true;
    bool fc_enable = true;          ///< Enables A7XX GRAS_LRZ_CNTL2.FC_ENABLE (bit 1)
    bool reused_from_prev = false;  ///< True when reusing prior pass's LRZ pyramid (LoadAction::Load)
    float clear_depth = 1.0f;       ///< Depth clear value for GRAS_LRZ_DEPTH_CLEAR (0x8111)
    uint64_t buffer_gpu_va = 0;     ///< 256-byte aligned LRZ depth buffer GPU VA
    uint32_t pitch_bytes = 0;       ///< 64-byte aligned LRZ pitch (programmed as pitch >> 6)
    uint32_t height_blocks = 0;
    uint32_t array_pitch_bytes = 0; ///< 256-byte aligned slice stride (`GRAS_LRZ_BUFFER_PITCH.ARRAY_PITCH`)
    uint32_t double_buffer_pitch_bytes = 0; ///< 256-byte aligned CB stride (`GRAS_LRZ_CB_CNTL.DOUBLE_BUFFER_PITCH`)
    uint32_t depth_format = 4u;     ///< `a6xx_depth_format`: 1 = DEPTH6_16, 4 = DEPTH6_32
    uint64_t fast_clear_gpu_va = 0; ///< 64-byte aligned A7XX 0x1800B LRZ fast-clear buffer GPU VA
};

struct RenderPassTargetDesc {
    uint32_t width = 0;
    uint32_t height = 0;
    ColorAttachmentTarget colors[gmem::kMaxColorAttachments]{};
    DepthAttachmentTarget depth{};
    StencilAttachmentTarget stencil{};
    bool uses_fb_fetch = false;  ///< Enables `GRAS_SC_CNTL.SINGLE_PRIM_MODE = FLUSH_PER_OVERLAP (3)`
    bool uses_rog = false;       ///< Enables `GRAS_SC_CNTL.SINGLE_PRIM_MODE = FLUSH_PER_OVERLAP_AND_OVERWRITE (1)`
    uint8_t msaa_samples = 1;    ///< 1, 2, or 4
    uint32_t render_target_array_length = 1; ///< Layered rendering slice count (`GRAS_CL_ARRAY_SIZE`)
    bool concurrent_resolve = false; ///< Enables A750 `RB_CCU_CNTL.CONCURRENT_RESOLVE` + `CcuEndResolveGroup`
    bool disable_gmem_fast_clear = false; ///< Sets `RB_CCU_CNTL.GMEM_FAST_CLEAR_DISABLE` on fb_fetch/tile passes
    bool concurrent_binning = false; ///< Enables A750 BV/BR concurrent binning (`CpThread::Bv` / `CpThread::Br`)
    LrzBufferDesc lrz{};             ///< Hardware LRZ buffer & direction state for GMEM passes
};

/// Adreno A750 UBWC 4.0 flag-buffer + macro-tiled data layout (for SnapMetal-owned Private TILE6_3 textures).
struct UbwcLayout {
    bool valid = false;
    uint32_t flag_pitch_bytes = 0;       ///< 64-byte aligned
    uint32_t flag_array_pitch_bytes = 0; ///< 4 KiB aligned
    uint64_t flag_total_bytes = 0;       ///< 4 KiB aligned; data starts at `base + flag_total_bytes`
    uint32_t data_pitch_bytes = 0;       ///< 256-byte (or 64/128/512) macro-tile aligned
    uint32_t data_array_pitch_bytes = 0; ///< 4 KiB aligned
    uint64_t total_bytes = 0;            ///< flag_total_bytes + data_total_bytes
    uint8_t flag_logw = 0;
    uint8_t flag_logh = 0;
};

/// Hardware VSC 32-pipe visibility stream buffers for heavy-geometry GMEM binning passes.
struct VscBinningBuffers {
    uint64_t draw_stream_iova = 0;
    uint32_t draw_stream_stride = 0; ///< Per-pipe byte stride (e.g. 64 KiB)
    uint64_t prim_stream_iova = 0;
    uint32_t prim_stream_stride = 0; ///< Per-pipe byte stride (e.g. 64 KiB)
    uint64_t size_iova = 0;          ///< 32 * 4B + padding (256B)
    uint32_t pipe_w = 1;             ///< Bins per VSC pipe in X
    uint32_t pipe_h = 1;             ///< Bins per VSC pipe in Y
    uint32_t num_pipes = 0;
    uint64_t vis_scratch_iova = 0;   ///< Optional 128B buffer for VSC_CHANNEL_VISIBILITY[0..31] -> CP_MEM_TO_SCRATCH_MEM
    uint64_t unk_strm_iova = 0;      ///< Optional 4 KiB zero BO for A7XX CP_SET_PSEUDO_REG IDs 11/12 (UNK_STRM)
};

struct GraphicsPipelineDesc {
    const compiler::CompiledShader* vertex_shader = nullptr;
    const compiler::CompiledShader* fragment_shader = nullptr;
    uint64_t vs_gpu_va = 0;
    uint64_t fs_gpu_va = 0;
    uint64_t pvt_mem_gpu_va = 0;

    static constexpr uint32_t kMaxVertexAttrs = 16u;
    VertexAttributeDesc vertex_attrs[kMaxVertexAttrs]{};
    uint32_t vertex_attr_count = 0;

    gmem::PixelFormat color_formats[gmem::kMaxColorAttachments]{};
    bool color_srgb[gmem::kMaxColorAttachments]{};
    ColorBlendState color_blends[gmem::kMaxColorAttachments]{};
    uint32_t color_target_count = 1;

    bool depth_test_enable = false;
    bool depth_write_enable = false;
    CompareFunc depth_compare = CompareFunc::Always;

    bool stencil_test_enable = false;
    StencilFaceState front_stencil{};
    StencilFaceState back_stencil{};
    uint8_t stencil_front_ref = 0u;
    uint8_t stencil_back_ref = 0u;

    CullMode cull_mode = CullMode::None;
    FrontFace front_face = FrontFace::Clockwise;
    bool clip_depth_clamp = false;
    uint8_t raster_sample_count = 1;

    FillMode fill_mode = FillMode::Fill;
    float depth_bias = 0.0f;
    float depth_slope_scale = 0.0f;
    float depth_bias_clamp = 0.0f;
    bool alpha_to_coverage = false;
    bool alpha_to_one = false;
    bool rasterization_enabled = true;
    uint32_t render_target_array_length = 1;
    uint64_t bindless_bases[8]{};
    uint8_t bindless_desc_sizes[8]{};
    uint8_t bindless_mask = 0;
    /// When true, emit_depth_stencil_state() preserves pass-level GRAS_LRZ_CNTL / RB_LRZ_CNTL
    /// programmed by emit_begin_render_pass_gmem() instead of zeroing LRZ on every draw.
    bool preserve_pass_lrz = false;
    /// LRZ Phase-2 per-draw control: when true, emit_depth_stencil_state() programs exact
    /// per-draw `gras_lrz_cntl`, `gras_lrz_cntl2`, and `rb_lrz_enable` directly (overriding `preserve_pass_lrz`).
    bool emit_per_draw_lrz = false;
    uint32_t gras_lrz_cntl = 0u;
    uint32_t gras_lrz_cntl2 = 0u;
    bool rb_lrz_enable = false;
    bool uses_hw_rt = false; ///< Emits `CP_SET_MARKER(... | kCpMarkerShaderUsesRt)` when binding pipeline.
    uint32_t multiview_count = 1; ///< Hardware multiview / vertex amplification view count (1..16).
    uint32_t multiview_mask = 0;  ///< Optional 16-bit multiview mask (`VPC/PC_STEREO_RENDERING_VIEWMASK`).
    bool uses_view_id = false;    ///< Injects `VFD_CNTL_1.REGID4VIEWID` (and `VFD_CNTL_4.REGID_DSVIEWID`).
    /// Broadcast fragment shader `color_outputs` slot 0 to all active MRT slots (`0..color_target_count-1`),
    /// gated per-slot by `color_blends[i].write_mask` (used by Sysmem multi-MRT 3D clear).
    bool broadcast_rt0_to_all_active_mrts = false;
    uint8_t view_id_reg_id = kUnusedRegId;
    bool sysmem_pass = false;     ///< True when encoding for Sysmem Direct Render (`fb_fetch` uses `SINGLE_PRIM_MODE=1`).
};

/// Returns true for 2-byte dual-channel `RG8*` formats, which use Adreno A750 UBWC 4.0
/// `16x8` compression blocks, 128B pitch alignment (`PITCHALIGN=1`), and 32-row macro-tile height
/// (distinct from `R16*` formats which use `16x4` blocks, 256B pitch align, and 16-row height).
[[nodiscard]] inline bool is_r8g8_ubwc_format(gmem::PixelFormat fmt) noexcept {
    return fmt == gmem::PixelFormat::RG8Unorm || fmt == gmem::PixelFormat::RG8Snorm ||
           fmt == gmem::PixelFormat::RG8Uint || fmt == gmem::PixelFormat::RG8Sint;
}

/// Computes Adreno A750 hardware LRZ (8x8 block, 16-bit depth) buffer layout.
[[nodiscard]] LrzBufferLayout compute_lrz_layout(uint32_t width,
                                                 uint32_t height,
                                                 uint8_t samples = 1u) noexcept;

/// Computes Adreno A750 UBWC 4.0 flag-buffer + macro-tiled data layout (Private TILE6_3 textures).
[[nodiscard]] UbwcLayout compute_ubwc_layout(uint32_t width,
                                             uint32_t height,
                                             uint32_t cpp,
                                             uint32_t array_layers = 1u,
                                             bool is_r8g8 = false) noexcept;

/// Computes exact Adreno A750 uncompressed `TILE6_3` (`TILE_ALL=1, FLAG=0`) 2D mipmap layout.
/// Matches Mesa `fd6_layout.c` + `fdl_pitch(l) = align_up(max(1, pitch0 >> l), pitch_align)`
/// with 16/32-row macro-tile height alignment (every mip level is an exact multiple of 4 KiB).
[[nodiscard]] LinearMipLayout compute_tile3_mip_layout(uint32_t width0,
                                                       uint32_t height0,
                                                       uint32_t cpp,
                                                       uint32_t mip_levels,
                                                       uint32_t array_layers = 1u,
                                                       bool is_r8g8 = false) noexcept;

/// Computes exact Adreno A750 `TILE6_LINEAR` (`PITCHALIGN=0`, 64B pitch align) mipmap layout.
/// Matches hardware `fdl_pitch(l) = align_up(max(1, pitch0 >> l), 64)` and 4 KiB `ARRAY_PITCH`.
[[nodiscard]] LinearMipLayout compute_linear_mip_layout(uint32_t width0,
                                                        uint32_t height0,
                                                        uint32_t depth0,
                                                        uint32_t bpp,
                                                        uint32_t mip_levels,
                                                        uint32_t array_layers,
                                                        uint32_t explicit_pitch0 = 0u,
                                                        bool is_3d = false) noexcept;

/// Mipmap layout of a block-compressed `TILE6_LINEAR` texture as the sampler derives it: level L's
/// pitch is `align(max(1, pitch0 >> L), 64 << PITCHALIGN)`, where `encode_tex_descriptor_2d` picks
/// PITCHALIGN from `max(64, 16 * block_bytes)` when pitch0 is aligned to it; levels follow each
/// other with no gap. Widths and heights are in texels; rows are rows of blocks.
[[nodiscard]] LinearMipLayout compute_compressed_mip_layout(uint32_t width0,
                                                            uint32_t height0,
                                                            uint32_t depth0,
                                                            uint32_t block_bytes,
                                                            uint32_t block_w,
                                                            uint32_t block_h,
                                                            uint32_t mip_levels,
                                                            uint32_t array_layers,
                                                            uint32_t explicit_pitch0 = 0u,
                                                            bool is_3d = false) noexcept;

/// Decodes an Apple AIR `@__air_sampler_state.*` 64-bit constexpr sampler word into `SamplerDesc`.
[[nodiscard]] SamplerDesc decode_air_inline_sampler(uint64_t inline_bits) noexcept;

/// Encodes a 16-dword (64B) Adreno A750 `A6XX_TEX_MEMOBJ` 2D texture descriptor.
void encode_tex_descriptor_2d(const Texture2DDesc& desc, uint32_t out_dwords[16]) noexcept;

/// Encodes a 4-dword (16B) Adreno A750 `A6XX_TEX_SAMP` sampler descriptor.
void encode_sampler_descriptor(const SamplerDesc& desc, uint32_t out_dwords[4]) noexcept;

/// Encodes a `gmem::PixelFormat` to `(A7xxFormat, ColorSwap)` for texture sampling / VFD reads.
bool map_pixel_format(gmem::PixelFormat fmt, A7xxFormat* out_fmt, ColorSwap* out_swap) noexcept;

/// Encodes a `gmem::PixelFormat` to `(A7xxFormat, ColorSwap)` for render targets, GMEM resolve,
/// and A2D destination writes (uses `_DEST` hardware variants such as `FMT6_10_10_10_2_UNORM_DEST`).
bool map_render_target_format(gmem::PixelFormat fmt, A7xxFormat* out_fmt, ColorSwap* out_swap) noexcept;

/// Compact dynamic depth/stencil + LRZ draw state (avoids copying full `GraphicsPipelineDesc`).
struct DepthStencilDrawState {
    bool uses_kill = false;
    bool writes_depth = false;
    bool writes_sample_mask = false;
    bool has_global_store = false;
    bool depth_test_enable = false;
    bool depth_write_enable = false;
    CompareFunc depth_compare = CompareFunc::Always;
    bool stencil_test_enable = false;
    StencilFaceState front_stencil{};
    StencilFaceState back_stencil{};
    uint8_t stencil_front_ref = 0u;
    uint8_t stencil_back_ref = 0u;
    bool preserve_pass_lrz = false;
    bool emit_per_draw_lrz = false;
    uint32_t gras_lrz_cntl = 0u;
    uint32_t gras_lrz_cntl2 = 0u;
    bool rb_lrz_enable = false;
};

/// Dynamic per-draw MRT / rasterizer / DS state layered onto an immutable `GraphicsPipelineDesc`
/// without copying the pipeline descriptor by value.
struct PipelineMrtDynState {
    DepthStencilDrawState ds{};
    CullMode cull_mode = CullMode::None;
    FrontFace front_face = FrontFace::Clockwise;
    FillMode fill_mode = FillMode::Fill;
    float depth_bias = 0.0f;
    float depth_slope_scale = 0.0f;
    float depth_bias_clamp = 0.0f;
    bool clip_depth_clamp = false;
    bool viewport_transform_enabled = true;
    bool opengl_mode = false;
    uint32_t multiview_count = 1u;
    uint32_t multiview_mask = 0u;
    uint32_t render_target_array_length = 1u;
    uint32_t color_target_count = 0u;
    uint8_t active_rt_mask = 0xffu;
    gmem::PixelFormat color_formats[gmem::kMaxColorAttachments]{};
    bool color_srgb[gmem::kMaxColorAttachments]{};
    uint64_t bindless_bases[8]{};
    uint8_t bindless_desc_sizes[8]{};
    uint8_t bindless_mask = 0u;
};

/// Native SnapMetal 3D rasterization & render-pass PM4 command encoder for Adreno 750 (`FD750`).
class A750GraphicsEncoder {
public:
    /// Emits 3D block static initialization (`SP_MODE_CNTL`, `TPL1_MODE_CNTL`, `VFD_MODE_CNTL`,
    /// `RB_MODE_CNTL`, `GRAS_MODE_CNTL`, `VPC_SO_OVERRIDE`, `SP_REG_PROG_ID_*`).
    static bool emit_3d_static_init(Pm4Stream& s) noexcept;

    /// Begins a Sysmem Direct Render pass (`RM6_DIRECT_RENDER`) with optional A2D clear.
    static bool emit_begin_render_pass_sysmem(Pm4Stream& s,
                                              const RenderPassTargetDesc& pass,
                                              bool skip_ccu_invalidate = false,
                                              bool a2d_ccu_dirty = true) noexcept;

    /// Ends a Sysmem Direct Render pass cleanly (`CP_EVENT_WRITE7` CCU flush + WFI + invalidate).
    static bool emit_end_render_pass_sysmem(Pm4Stream& s,
                                            bool has_depth_stencil = true,
                                            bool flush_uche = true) noexcept;

    /// Emits a CCU->LLCC/DDR flush + optional UCHE clean + WFI + UCHE invalidate barrier.
    static bool emit_ccu_to_uche_barrier(Pm4Stream& s,
                                         bool flush_color,
                                         bool flush_depth,
                                         bool clean_uche = false) noexcept;

    /// Flushes UCHE to sysmem and waits idle once at command-buffer submission boundary.
    static bool emit_flush_cb_end(Pm4Stream& s) noexcept;

    /// Begins a hardware VSC visibility binning pass (`RM6_BIN_VISIBILITY`, 32 VSC pipes).
    static bool emit_begin_vsc_binning(Pm4Stream& s,
                                       const RenderPassTargetDesc& pass,
                                       const gmem::GmemPlan& plan,
                                       const VscBinningBuffers& vsc) noexcept;

    /// Ends the hardware VSC visibility binning pass (`VSC_BINNING_END` + optional `CacheClean` + WFI +
    /// optional `VSC_CHANNEL_VISIBILITY` capture to scratch mem, then restores render mode state).
    /// When `concurrent_binning` is true, captures `VSC_CHANNEL_VISIBILITY` and emits `INC_BV_COUNT` +
    /// `RM7_BIN_VISIBILITY_END` on BV, switches to BR with `PIPE_BR_WAIT_FOR_BV`, restores BR-side
    /// `CP_SET_PSEUDO_REG` (when `vsc_for_br` is provided), and loads OC scratch mem on BR.
    static bool emit_end_vsc_binning(Pm4Stream& s,
                                     uint64_t vis_scratch_iova = 0,
                                     bool concurrent_binning = false,
                                     bool had_shader_store = true,
                                     const VscBinningBuffers* vsc_for_br = nullptr) noexcept;

    /// Emits `CP_REG_TEST` (scratch mem) + `CP_COND_REG_EXEC` (`PRED_TEST`) to skip an empty bin body.
    static bool emit_vsc_skip_empty_bin_begin(Pm4Stream& s,
                                              uint32_t pipe,
                                              uint32_t slot,
                                              uint32_t body_dwords) noexcept;

    /// Begins a GMEM Tiled Render pass (`RM6_BIN_RENDER_START`) using `GmemPlan`.
    static bool emit_begin_render_pass_gmem(Pm4Stream& s,
                                            const RenderPassTargetDesc& pass,
                                            const gmem::GmemPlan& plan,
                                            bool use_vsc_visibility = false,
                                            bool skip_entry_ccu_drain = false) noexcept;

    /// Sets per-tile window offset / scissor, GMEM MRT/D/S bases, optional VSC bin stream,
    /// and executes hardware `CCU_RESOLVE` GMEM LOAD (`LoadAction::Load`) / CLEAR (`LoadAction::Clear`).
    static bool emit_gmem_tile_bind_vsc(Pm4Stream& s,
                                        const gmem::GmemPlan& plan,
                                        uint32_t bin_x,
                                        uint32_t bin_y,
                                        const VscBinningBuffers& vsc,
                                        bool skip_leading_wfi = false) noexcept;
    static bool emit_gmem_tile_pass_begin(Pm4Stream& s,
                                          const RenderPassTargetDesc& pass,
                                          const gmem::GmemPlan& plan,
                                          uint32_t bin_x,
                                          uint32_t bin_y,
                                          const VscBinningBuffers* vsc = nullptr,
                                          bool emit_att_state = true) noexcept;

    /// Resolves active GMEM attachments (including hardware MSAA 2x/4x->1x resolve & UBWC) to DRAM.
    static bool emit_gmem_tile_pass_resolve(Pm4Stream& s,
                                            const RenderPassTargetDesc& pass,
                                            const gmem::GmemPlan& plan,
                                            uint32_t bin_x,
                                            uint32_t bin_y) noexcept;

    /// Lean on-chip GMEM synchronization between in-bin 3D draws and an In-Bin Tile Shader (`RM6_COMPUTE`).
    static bool emit_gmem_gfx_to_tile_barrier(Pm4Stream& s, bool has_depth_stencil = false) noexcept;

    /// Restores GMEM 3D render marker (`RM6_BIN_RENDER_START`) after an In-Bin Tile Shader completes.
    static bool emit_gmem_tile_to_gfx_barrier(Pm4Stream& s) noexcept;

    /// Ends a GMEM Tiled Render pass (`RM6_BIN_RENDER_END` + CcuResolveClean + optional CacheClean + WFI).
    /// v75 Turnip-model lazy invalidation: `emit_immediate_inval = false` skips the trailing
    /// `CacheInvalidate7 + WFI #2` so read-only textures/VBOs stay hot in UCHE across passes;
    /// callers emit a lightweight `CacheInvalidate7 + CP_WAIT_FOR_ME` lazily when reading a resolved RT.
    static bool emit_end_render_pass_gmem(Pm4Stream& s,
                                          bool has_depth_stencil = true,
                                          bool concurrent_resolve = false,
                                          bool concurrent_binning = false,
                                          bool had_shader_store = true,
                                          bool reset_ccu_cntl = false,
                                          bool emit_immediate_inval = false,
                                          bool has_lrz = false,
                                          bool lrz_fc_enable = false) noexcept;

    /// Clears a hardware LRZ 16-bit depth buffer to `clear_depth` via A2D solid fill.
    static bool emit_a2d_clear_lrz(Pm4Stream& s,
                                   const LrzBufferDesc& lrz,
                                   float clear_depth,
                                   bool ccu_is_dirty = false) noexcept;

    /// Binds Fragment/Graphics UAV/IBO descriptors (`SP_GFX_UAV_BASE`, `SP_GFX_USIZE`, `SB6_UAV=0xe`).
    static bool emit_bind_gfx_uavs(Pm4Stream& s,
                                   uint64_t uav_descs_gpu_va,
                                   uint32_t uav_count) noexcept;

    /// Programs A7XX graphics bindless descriptor table bases (`SP_GFX_BINDLESS_BASE[0..7]`,
    /// `SP_GFX_BINDLESS_INVALIDATE`, and `SP_UPDATE_CNTL` GFX_BINDLESS bits).
    static bool emit_bind_gfx_bindless_bases(Pm4Stream& s,
                                             const uint64_t bases[8],
                                             const uint8_t desc_sizes[8],
                                             uint8_t mask) noexcept;

    /// Emits A750 hardware RT `CP_SET_MARKER(mode | kCpMarkerShaderUsesRt)` for graphics pipelines using `ray_intersection`.
    static bool emit_shader_uses_rt_marker(Pm4Stream& s, RenderMode mode) noexcept;

    /// Programs immutable VS+FS shader state, VFD decode, and VPC/SP linkage (baked into CP_SET_DRAW_STATE).
    static bool emit_bind_pipeline_core(Pm4Stream& s, const GraphicsPipelineDesc& pipe) noexcept;

    /// Programs VS-only immutable VFD + position/clip/layer VPC + SP_VS state with SP_PS/RB_PS
    /// disabled (`SP_PS_CONFIG=0`, `RB_PS_MRT_CNTL=0`) for hardware VSC binning (`CP_SET_DRAW_STATE`
    /// Group 1 `BINNING`).
    static bool emit_bind_pipeline_core_binning(Pm4Stream& s, const GraphicsPipelineDesc& pipe) noexcept;

    /// Callback to stage a small `CP_SET_DRAW_STATE` sub-stream (64B aligned) and return its GPU VA.
    using StageDwordsFn = uint64_t (*)(void* ctx, const uint32_t* dwords, size_t count) noexcept;

    /// Cumulative per-slot `CP_SET_DRAW_STATE` resource state carried across draws and multi-segment
    /// `fb_fetch` IB2s so incremental UBO/constant/texture diffs never lose earlier slots when an
    /// intermediate draw is culled by hardware VSC.
    struct VscSdsRewriteState {
        struct SlotPkt {
            bool valid = false;
            uint8_t dwords = 0;
            uint32_t data[12]{};
        };
        struct StageConsts {
            SlotPkt ubos[16]{};
            std::vector<uint32_t> other_pkts;
            bool dirty = false;
            bool has_any() const noexcept {
                if (!other_pkts.empty()) return true;
                for (const auto& u : ubos) {
                    if (u.valid) return true;
                }
                return false;
            }
            void clear() noexcept {
                for (auto& u : ubos) u.valid = false;
                other_pkts.clear();
                dirty = false;
            }
        };
        struct StageTex {
            bool has_samp_lo = false;
            bool has_samp_hi = false;
            bool has_tex_lo = false;
            bool has_tex_hi = false;
            bool has_tsize = false;
            uint32_t samp_lo = 0;
            uint32_t samp_hi = 0;
            uint32_t tex_lo = 0;
            uint32_t tex_hi = 0;
            uint32_t tsize = 0;
            SlotPkt samp_pkt{};
            SlotPkt tex_pkt{};
            bool dirty = false;
            bool has_any() const noexcept {
                return has_samp_lo || has_samp_hi || has_tex_lo || has_tex_hi || has_tsize ||
                       samp_pkt.valid || tex_pkt.valid;
            }
            void clear() noexcept {
                has_samp_lo = has_samp_hi = has_tex_lo = has_tex_hi = has_tsize = false;
                samp_pkt.valid = false;
                tex_pkt.valid = false;
                dirty = false;
            }
        };
        StageConsts vs_consts;
        StageTex vs_tex;
        StageConsts fs_consts;
        StageTex fs_tex;
        std::vector<uint32_t> uav_stream;
        bool uav_dirty = false;
        bool pipe_switched = false;
        uint32_t emitted_draws = 0;

        void clear_all() noexcept {
            vs_consts.clear();
            vs_tex.clear();
            fs_consts.clear();
            fs_tex.clear();
            uav_stream.clear();
            uav_dirty = false;
            pipe_switched = false;
        }
        void reset_for_pass() noexcept {
            clear_all();
            emitted_draws = 0u;
        }
    };

    /// Filters a recorded GFX IB2 stream into a clean VS-only VSC binning IB2 stream, keeping only
    /// Group 1 (`BINNING`) SDS, VS `CP_LOAD_STATE6_GEOM` (packaged into `BINNING` SDS Groups 2/3
    /// when `stage_fn` is provided so `SP_VS_CONST_CONFIG` always loads strictly before
    /// `CP_LOAD_STATE6_GEOM`), geometry/VS PKT4 registers, and Draw opcodes (`VIS_CULL=0`).
    static bool filter_vsc_binning_ib2(const uint32_t* src_dwords,
                                       size_t src_count,
                                       Pm4Stream& dst,
                                       StageDwordsFn stage_fn = nullptr,
                                       void* stage_ctx = nullptr,
                                       VscSdsRewriteState* state = nullptr) noexcept;

    /// Rewrites a recorded GFX IB2 segment into a VSC-safe tile replay IB2:
    /// - Keeps Group 0 (`GMEM|SYSMEM`) pipeline SDS (native A750 deferred, LOAD_IMMED=0) and strips
    ///   Group 1 (`BINNING`-only) SDS.
    /// - Packages ALL `CP_LOAD_STATE6*` packets (and companion SP tex/samp/UAV base/size regs) into
    ///   dedicated cumulative `CP_SET_DRAW_STATE` groups (`2`=VS UBO, `3`=VS Tex, `4`=FS UBO,
    ///   `5`=FS Tex, `6`=GFX UAV) with `ENABLE_MASK=0x6` (`GMEM|SYSMEM`), disabling unused groups on
    ///   pipeline changes. Culled draws never push stale `CP_LOAD_STATE6` loads into HLSQ, incremental
    ///   diffs never lose earlier slots when a draw is culled, and visible draws always execute
    ///   Group 0 (`SP_VS/PS_CONST_CONFIG`) strictly before Groups 2..6!
    /// - Patches `VIS_CULL=1` (`USE_VISIBILITY`) on all 4 hardware draw opcodes.
    static bool build_vsc_tile_replay_ib2(const uint32_t* src_dwords,
                                          size_t src_count,
                                          Pm4Stream& dst,
                                          StageDwordsFn stage_fn,
                                          void* stage_ctx,
                                          VscSdsRewriteState* state = nullptr) noexcept;

    /// Programs per-pass MRT outputs/blend/sRGB, depth-stencil, and rasterizer state.
    static bool emit_bind_pipeline_mrt_and_state(Pm4Stream& s, const GraphicsPipelineDesc& pipe) noexcept;

    /// Zero-copy variant layering dynamic per-draw state onto an immutable `GraphicsPipelineDesc`.
    static bool emit_bind_pipeline_mrt_and_state_dyn(Pm4Stream& s,
                                                     const GraphicsPipelineDesc& base,
                                                     const PipelineMrtDynState& dyn) noexcept;

    /// Programs full VS+FS shader state, VFD decode, VPC/SP linkage, RB/SP blend & MRT, GRAS cull.
    static bool emit_bind_pipeline(Pm4Stream& s, const GraphicsPipelineDesc& pipe) noexcept;

    /// Sets GRAS viewport + screen/viewport/window scissor rects (and depth z-clamp).
    static bool emit_set_viewport_scissor(Pm4Stream& s,
                                          const ViewportDesc& vp,
                                          const ScissorRect& sc,
                                          bool opengl_mode = false) noexcept;

    /// Programs up to 16 GRAS viewports, Z-clamps, screen scissors, and viewport scissors.
    static bool emit_set_viewports_scissors(Pm4Stream& s,
                                            const ViewportDesc* vps,
                                            uint32_t vp_count,
                                            const ScissorRect* scs,
                                            uint32_t sc_count,
                                            bool opengl_mode = false) noexcept;

    /// Programs RB constant blend color registers (`RB_BLEND_{RED,GREEN,BLUE,ALPHA}_F32`).
    static bool emit_set_blend_color(Pm4Stream& s,
                                     float r,
                                     float g,
                                     float b,
                                     float a) noexcept;

    /// Programs depth & stencil test/write/mask/ref registers cleanly without disturbing SP/TPL1 state.
    static bool emit_depth_stencil_state(Pm4Stream& s, const GraphicsPipelineDesc& pipe) noexcept;

    /// Zero-copy depth & stencil / per-draw LRZ emission directly from `DepthStencilDrawState`.
    static bool emit_depth_stencil_state_fast(Pm4Stream& s, const DepthStencilDrawState& ds) noexcept;

    /// Programs front and back stencil reference values (`RB_STENCIL_REF_CNTL`).
    static bool emit_set_stencil_ref(Pm4Stream& s,
                                     uint8_t front_ref,
                                     uint8_t back_ref) noexcept;

    /// Programs all three A750 polygon fill mode registers (`VPC_RAST_CNTL`, `VPC_PS_RAST_CNTL`, `PC_DGEN_RAST_CNTL`).
    static bool emit_fill_mode(Pm4Stream& s, FillMode mode) noexcept;

    /// Programs GRAS polygon offset / depth bias registers (`GRAS_SU_POLY_OFFSET_{SCALE,OFFSET,CLAMP}`).
    static bool emit_depth_bias(Pm4Stream& s,
                                float bias,
                                float slope_scale,
                                float clamp) noexcept;

    /// Programs dynamic cull mode, front-face winding, depth clip/clamp, polygon offset, multiview, viewport transform, and OpenGL [-w,+w] Z mode.
    static bool emit_rasterizer_state(Pm4Stream& s,
                                      CullMode cull_mode,
                                      FrontFace front_face,
                                      bool clip_depth_clamp,
                                      bool poly_offset_enable = false,
                                      bool multiview_enable = false,
                                      bool viewport_transform_enabled = true,
                                      bool opengl_mode = false) noexcept;

    /// Programs native A750 hardware programmable MSAA sample locations across GRAS, RB, and TPL1.
    static bool emit_programmable_sample_positions(Pm4Stream& s,
                                                   bool enable,
                                                   const SamplePosition* positions,
                                                   uint32_t count) noexcept;

    /// Programs native A750 hardware multiview / vertex amplification (`VPC/PC/VFD_STEREO_RENDERING_*`).
    static bool emit_multiview_state(Pm4Stream& s,
                                     uint32_t view_count,
                                     uint32_t view_mask) noexcept;

    /// Begins a hardware occlusion visibility query (`RB_SAMPLE_COUNTER_CNTL` + `CP_EVENT_WRITE7(ZPASS_DONE)`).
    static bool emit_visibility_query_begin(Pm4Stream& s,
                                            uint64_t dst_iova,
                                            bool counting_mode = true) noexcept;

    /// Ends a hardware occlusion visibility query and accumulates `*(dst+8) += *(dst+16) - *dst`.
    static bool emit_visibility_query_end(Pm4Stream& s, uint64_t dst_iova) noexcept;

    /// Binds VFD vertex buffer bases, byte sizes, and strides.
    static bool emit_bind_vertex_buffers(Pm4Stream& s,
                                         const VertexBufferBinding* bindings,
                                         uint32_t count) noexcept;

    /// Loads vertex shader TPL1 texture & sampler descriptor tables via `CP_LOAD_STATE6_GEOM`.
    static bool emit_bind_vs_textures_samplers(Pm4Stream& s,
                                               uint64_t tex_descs_gpu_va,
                                               uint32_t tex_count,
                                               uint64_t samp_descs_gpu_va,
                                               uint32_t samp_count) noexcept;

    /// Loads fragment shader TPL1 texture & sampler descriptor tables via `CP_LOAD_STATE6_FRAG`.
    static bool emit_bind_fs_textures_samplers(Pm4Stream& s,
                                               uint64_t tex_descs_gpu_va,
                                               uint32_t tex_count,
                                               uint64_t samp_descs_gpu_va,
                                               uint32_t samp_count) noexcept;

    /// Loads shader constant vec4 blocks via `CP_LOAD_STATE6_GEOM` (VS) or `CP_LOAD_STATE6_FRAG` (FS).
    static bool emit_bind_constants(Pm4Stream& s,
                                    compiler::ShaderStage stage,
                                    uint32_t dst_vec4_offset,
                                    uint64_t data_gpu_va,
                                    uint32_t vec4_count) noexcept;

    /// Inline-loads shader constant vec4 blocks (`SS6_DIRECT`) via `CP_LOAD_STATE6_GEOM`/`FRAG`.
    static bool emit_bind_constants_direct(Pm4Stream& s,
                                           compiler::ShaderStage stage,
                                           uint32_t dst_vec4_offset,
                                           const uint32_t* dwords,
                                           uint32_t vec4_count) noexcept;

    /// Binds a bindful UBO descriptor (`ST6_UBO`, `SS6_DIRECT`) for preamble `ldc.k` loading on A750.
    static bool emit_bind_ubo_direct(Pm4Stream& s,
                                     compiler::ShaderStage stage,
                                     uint32_t ubo_slot,
                                     uint64_t data_gpu_va,
                                     uint32_t vec4_count) noexcept;

    /// Issues non-indexed draw (`CP_DRAW_INDX_OFFSET` with `DI_SRC_SEL_AUTO_INDEX`).
    static bool emit_draw(Pm4Stream& s,
                          PrimitiveTopology topo,
                          uint32_t vertex_count,
                          uint32_t instance_count = 1u,
                          uint32_t first_vertex = 0u,
                          uint32_t first_instance = 0u) noexcept;

    /// Issues indexed draw (`CP_DRAW_INDX_OFFSET` with `DI_SRC_SEL_DMA`).
    static bool emit_draw_indexed(Pm4Stream& s,
                                  PrimitiveTopology topo,
                                  IndexType index_type,
                                  uint64_t index_buffer_va,
                                  uint32_t index_count,
                                  uint32_t instance_count = 1u,
                                  int32_t base_vertex = 0,
                                  uint32_t first_instance = 0u) noexcept;

    /// Issues non-indexed indirect draw (`CP_DRAW_INDIRECT`).
    static bool emit_draw_indirect(Pm4Stream& s,
                                   PrimitiveTopology topo,
                                   uint64_t indirect_iova,
                                   uint32_t vis_cull = 0u) noexcept;

    /// Issues indexed indirect draw (`CP_DRAW_INDX_INDIRECT`).
    static bool emit_draw_indexed_indirect(Pm4Stream& s,
                                           PrimitiveTopology topo,
                                           IndexType index_type,
                                           uint64_t index_buffer_va,
                                           uint32_t max_indices,
                                           uint64_t indirect_iova,
                                           uint32_t vis_cull = 0u) noexcept;

    /// Clears a single 2D non-UBWC color/UAV texture to RGBA(0,0,0,0) via A2D solid fill.
    static bool emit_a2d_clear_texture_zero(Pm4Stream& s,
                                            uint32_t width,
                                            uint32_t height,
                                            uint64_t gpu_va,
                                            uint32_t pitch_bytes,
                                            gmem::PixelFormat fmt,
                                            TileMode tile_mode,
                                            bool srgb,
                                            bool ccu_is_dirty = false) noexcept;

    /// Issues multi-draw indirect (`CP_DRAW_INDIRECT_MULTI`, modes 0x2/0x4/0x6/0x7).
    static bool emit_draw_indirect_multi(Pm4Stream& s,
                                         PrimitiveTopology topo,
                                         uint32_t subop_mode,
                                         uint32_t draw_count,
                                         uint64_t indirect_iova,
                                         uint32_t stride,
                                         uint64_t index_buffer_va = 0,
                                         uint32_t max_indices = 0,
                                         IndexType index_type = IndexType::Uint32,
                                         uint64_t count_iova = 0,
                                         uint32_t dst_off = 0,
                                         uint32_t vis_cull = 0) noexcept;
};

} // namespace snapmetal::a750
