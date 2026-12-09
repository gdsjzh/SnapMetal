#pragma once

#include "snapmetal/a750_3d.hpp"
#include "snapmetal/bitcode_air_reader.hpp"
#include "snapmetal/gmem_planner.hpp"
#include "snapmetal/snap_ir.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace snapmetal::runtime {

struct SnapTexture;
struct SnapBuffer;
struct SnapRenderPipeline;
struct SnapComputePipeline;

/// Fine-grained Metal API / feature hit counters for live device forensics (zero lock overhead).
enum class ApiHitKind : uint32_t {
    Iosurface2Plane = 0,
    IosurfacePlane1,
    IosurfacePlaneGetter,
    TexViewTotal,
    TexViewSwizzle,
    TexViewFormatCast,
    TexViewMipSubrange,
    TexViewSliceSubrange,
    ReplaceRegionTotal,
    ReplaceRegionOriginNZ,
    ReplaceRegionMipNZ,
    ReplaceRegion3D,
    BlitTexToTex,
    BlitTexRegion,
    BlitBufToTex,
    BlitTexToBuf,
    BlitGenMips,
    BlitBufToBuf,
    BlitFillBuf,
    ScissorSubRect,
    ScissorMulti,
    ViewportSubRect,
    ViewportMulti,
    CullFront,
    CullBack,
    FrontFaceCW,
    DepthClipClamp,
    DepthBias,
    TriangleFillLines,
    DepthTestActive,
    DepthWriteActive,
    DepthAlwaysWrite,
    StencilTestActive,
    StencilRefNZ,
    StencilRefTwoSided,
    BlendEnabled,
    BlendDualSource,
    BlendConstColor,
    BlendPartialWriteMask,
    BlendNonAddOp,
    AlphaToCoverage,
    MsaaSamplesGt1,
    Tex3D,
    TexArray,
    TexCube,
    DrawIndirect,
    DrawInstanced,
    DrawBaseVertexNZ,
    DrawBaseInstanceNZ,
    DrawTriangleStrip,
    DrawTriangleList,
    DrawLineOrPoint,
    DrawIndexUint32,
    DrawIndexRestart,
    TileShaderCall,
    MemoryOrTexBarrier,
    StoreActionChange,
    ComputeDispatch,
    UnrecognizedSelector,
    Count
};

struct ProbePixelSummary {
    bool valid = false;
    bool is_tiled = false;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t mtl_fmt = 0;
    uint32_t bpr = 0;
    uint32_t plane = 0;
    uint32_t planes = 0;
    uint32_t fourcc = 0;
    uint32_t swizzle = 0;
    uint32_t mips = 1;
    uint32_t top_nz = 0; // out of 16 samples in upper half
    uint32_t bot_nz = 0; // out of 16 samples in lower half
    uint32_t p_top = 0;
    uint32_t p_ctr = 0;
    uint32_t p_bot = 0;
    char grid[36]{}; // 8x4 ASCII silhouette: "......../......../......../........"
};

struct ProbePipeEntry {
    uint32_t pipe_id = 0;
    bool is_compute = false;
    std::string vs_name;
    std::string fs_name; // or cs_name
    std::string fc_summary;
    uint32_t rt0_fmt = 0;
    uint32_t mrt_count = 1;
    uint32_t depth_fmt = 0;
    bool blend_en = false;
    uint8_t src_rgb = 0;
    uint8_t dst_rgb = 0;
    uint8_t op_rgb = 0;
    uint8_t src_a = 0;
    uint8_t dst_a = 0;
    uint8_t op_a = 0;
    uint8_t write_mask = 0xf;
    std::string va_summary;
    uint32_t vs_insns = 0;
    uint32_t fs_insns = 0;
    uint32_t full_regs = 0;
    uint32_t half_regs = 0;
    uint32_t tex_count = 0;
    bool uses_kill = false;
    uint32_t fb_fetch_mask = 0;
    uint64_t draw_count = 0;
};

struct ProbePassEntry {
    uint32_t pass_idx = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t rt0_mtl_fmt = 0;
    uint32_t mrt_count = 0;
    uint32_t load_act = 0;
    uint32_t store_act = 0;
    uint32_t depth_fmt = 0;
    uint32_t depth_load = 0;
    uint32_t stencil_fmt = 0;
    uint32_t stencil_load = 0;
    uint8_t clear_rgba8[4]{};
    uint64_t rt0_va = 0;
    std::shared_ptr<SnapTexture> rt0_tex;
};

struct ProbeDrawEntry {
    uint32_t pass_idx = 0;
    uint32_t draw_idx = 0;
    uint32_t pipe_id = 0;
    std::string fs_name;
    uint8_t topo = 0;
    bool indexed = false;
    bool index_u32 = false;
    uint32_t count = 0;
    uint32_t inst = 1;
    int32_t base_vertex = 0;
    uint32_t base_inst = 0;
    uint32_t sc_x = 0, sc_y = 0, sc_w = 0, sc_h = 0;
    int32_t vp_x = 0, vp_y = 0, vp_w = 0, vp_h = 0;
    uint8_t cull = 0;
    uint8_t front_face = 0;
    bool depth_clip_clamp = false;
    bool z_test = false;
    bool z_write = false;
    uint8_t z_func = 0;
    bool st_test = false;
    uint8_t st_ref = 0;
    uint32_t fst_mask = 0;
    uint32_t fsb_mask = 0;
    uint32_t vsb_mask = 0;
    // Geometry & uniform snapshot for interesting draws
    bool has_geom_dump = false;
    bool has_restart_idx = false;
    std::vector<uint32_t> indices_sample; // up to 16 decoded indices
    std::string vb_summary;               // decoded first vertices + bbox
    std::string vb_hex;                   // first 24 bytes of VB0
    std::string fs_ubo_hex;               // first 24 bytes of FS uniform buffer
};

struct ProbeBlitEntry {
    std::string kind; // COPY, REG, B2T, T2B, MIP, B2B, FILL
    uint32_t sw = 0, sh = 0, sfmt = 0;
    uint32_t dw = 0, dh = 0, dfmt = 0;
    uint32_t sx = 0, sy = 0, dx = 0, dy = 0, w = 0, h = 0;
    uint32_t sl = 0, dl = 0, ss = 0, ds = 0;
};

struct ProbeTexRef {
    uint32_t slot = 0;
    uint64_t key = 0;
    std::shared_ptr<SnapTexture> tex;
};

/// Per-command-buffer capture state (allocated ONLY on periodic snapshot commits).
struct ForensicFrameCapture {
    uint64_t commit_seq = 0;
    std::vector<ProbePassEntry> passes;
    std::vector<ProbeDrawEntry> draws;
    std::vector<ProbeBlitEntry> blits;
    std::vector<ProbeTexRef> bound_textures;
    std::unordered_map<uint64_t, bool> seen_tex_keys;
    uint32_t geom_dumps = 0;
};

/// Safely probes an 8x4 grid over a sub-rectangle `[rx, rx+rw) x [ry, ry+rh)` of a linear texture.
ProbePixelSummary probe_texture_region(const SnapTexture& tex,
                                       uint32_t rx,
                                       uint32_t ry,
                                       uint32_t rw,
                                       uint32_t rh,
                                       uint32_t mip_level = 0u) noexcept;

/// Safely probes an 8x4 grid over the full texture at `mip_level`.
ProbePixelSummary probe_texture_grid(const SnapTexture& tex, uint32_t mip_level = 0u) noexcept;

/// Central multi-page forensic draw-call & pixel probe owned by `SnapDevice`.
class ForensicProbe {
public:
    static constexpr uint32_t kNumPages = 6u;
    static constexpr size_t kRowsPerPage = 41u; // H27-METAL-ROW [04..44] (Row 45 reserved for non-backboard CLI)
    static constexpr size_t kMaxFastPipeCounters = 1024u;

    ForensicProbe() = default;

    void set_detailed_hist_enabled(bool enabled) noexcept {
        detailed_hist_enabled_.store(enabled, std::memory_order_relaxed);
    }
    [[nodiscard]] bool detailed_hist_enabled() const noexcept {
        return detailed_hist_enabled_.load(std::memory_order_relaxed);
    }

    void hit(ApiHitKind kind, uint64_t delta = 1u) noexcept {
        const auto idx = static_cast<size_t>(kind);
        if (idx < api_hits_.size()) {
            api_hits_[idx].fetch_add(delta, std::memory_order_relaxed);
        }
    }
    [[nodiscard]] uint64_t hit_count(ApiHitKind kind) const noexcept {
        const auto idx = static_cast<size_t>(kind);
        return idx < api_hits_.size() ? api_hits_[idx].load(std::memory_order_relaxed) : 0u;
    }

    void record_pixel_format(uint32_t mtl_fmt, uint8_t usage_bit) noexcept;
    void record_iosurface_info(uint32_t fourcc,
                               uint32_t planes,
                               uint32_t plane,
                               uint32_t mtl_fmt,
                               uint32_t w,
                               uint32_t h,
                               uint32_t bpr,
                               size_t alloc_sz) noexcept;
    void record_vertex_format(uint32_t mtl_vtx_fmt) noexcept;
    void record_blend_state(const a750::ColorBlendState& bl) noexcept;
    void record_unrecognized_selector(const char* sel) noexcept;

    void record_render_pipeline(const SnapRenderPipeline& pipe,
                                const std::vector<compiler::FunctionConstantOverride>& vs_fc,
                                const std::vector<compiler::FunctionConstantOverride>& fs_fc,
                                uint32_t depth_fmt) noexcept;
    void record_compute_pipeline(const SnapComputePipeline& pipe) noexcept;
    void count_pipeline_draw(uint32_t pipe_id) noexcept;

    /// Returns true when the current command buffer should attach a `ForensicFrameCapture`.
    [[nodiscard]] bool should_start_capture(uint64_t commit_seq) noexcept;

    /// Finalizes a completed snapshot frame (reads back CPU pixel grids & builds Pages 1..3).
    void finalize_frame_capture(ForensicFrameCapture&& cap) noexcept;

    /// Selects the active page (`0..5`, rotating every `kPageHoldMs` ms) and renders 42 rows.
    uint32_t select_and_render_page(std::array<std::string, kRowsPerPage>* out_rows,
                                    const std::vector<std::string>& error_rows,
                                    const std::array<std::string, 6>& summary_rows,
                                    const std::array<std::string, 16>& commit_rows,
                                    bool force_advance = false) noexcept;

    /// Renders a specific page index (`0..5`) directly (for host unit tests).
    void render_specific_page(uint32_t page,
                              std::array<std::string, kRowsPerPage>* out_rows,
                              const std::vector<std::string>& error_rows,
                              const std::array<std::string, 6>& summary_rows,
                              const std::array<std::string, 16>& commit_rows) const noexcept;

    [[nodiscard]] uint64_t captured_frames() const noexcept {
        return captured_frames_.load(std::memory_order_relaxed);
    }

private:
    std::array<std::atomic<uint64_t>, static_cast<size_t>(ApiHitKind::Count)> api_hits_{};
    std::array<std::atomic<uint64_t>, kMaxFastPipeCounters> pipe_draw_counts_{};
    std::atomic<uint64_t> captured_frames_{0};
    std::atomic<bool> detailed_hist_enabled_{true};

    mutable std::mutex mu_;
    std::unordered_map<uint32_t, ProbePipeEntry> pipes_;
    std::unordered_map<uint32_t, std::pair<uint64_t, uint8_t>> fmt_hist_; // mtl_fmt -> (count, usage_mask)
    std::unordered_map<std::string, uint64_t> iosurf_hist_;
    std::unordered_map<uint32_t, uint64_t> vtx_fmt_hist_;
    std::unordered_map<std::string, uint64_t> blend_hist_;
    std::unordered_map<std::string, uint64_t> unrec_sel_hist_;

    std::vector<std::string> cached_page1_frame_;
    std::vector<std::string> cached_page2_pixels_;
    std::vector<std::string> cached_page3_geom_;
    uint32_t last_cap_draws_ = 0;
    uint32_t last_cap_passes_ = 0;

    std::chrono::steady_clock::time_point last_capture_at_{};
    std::chrono::steady_clock::time_point last_page_flip_at_{};
    uint32_t current_page_ = 0u;
};

/// Decodes first vertices & bounding box from raw VB memory (100% bounds-checked).
void probe_decode_vertices(const void* vb_ptr,
                           size_t vb_avail,
                           uint32_t stride,
                           a750::VertexFormat pos_fmt,
                           uint32_t attr_off,
                           uint32_t count,
                           int32_t base_vertex,
                           std::string* out_summary,
                           std::string* out_hex) noexcept;

/// Formats up to `max_bytes` of raw memory as compact hex (100% bounds-checked).
std::string probe_hex_bytes(const void* ptr, size_t avail, size_t max_bytes) noexcept;

} // namespace snapmetal::runtime
