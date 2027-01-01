#pragma once

#include "snapmetal/a750_hw.hpp"
#include "snapmetal/kmd_houji.hpp"
#include "snapmetal/pm4_encoder.hpp"

#include <algorithm>
#include <cstdint>

namespace snapmetal::a750 {

struct ComputeUboBinding {
    uint32_t ubo_slot = 1;    ///< Hardware ST6_UBO slot (1..14)
    uint64_t gpu_va = 0;      ///< 64-byte aligned GPU VA
    uint32_t vec4_count = 0;  ///< Number of 16-byte vec4s
};

struct ComputeDispatchDesc {
    uint64_t shader_iova = 0;        ///< Must be 128-byte aligned (`SP_CS_BASE`).
    uint32_t shader_instrlen = 1;    ///< Number of 128-byte (16-insn) icache blocks (`>= 1`).
    uint32_t full_reg_footprint = 2; ///< Number of full vec4 registers (`r0..rN-1`).
    uint32_t half_reg_footprint = 0; ///< Number of half vec4 registers (`hr0..hrN-1`).
    uint32_t branchstack = 8;        ///< Hardware branchstack depth (multiple of 2, max 64).
    const uint32_t* const_dwords = nullptr; ///< Optional compute constants (`c0..`).
    uint32_t const_dword_count = 0;  ///< Number of dwords in `const_dwords`.
    uint64_t ubo_gpu_va = 0;         ///< Optional bindful UBO #0 VA for A750 early-preamble `ldc.k`.
    uint32_t ubo_vec4_count = 0;     ///< Number of vec4s in bindful UBO #0.
    uint32_t total_const_vec4s = 0;  ///< Total constant RAM vec4s across UBO #0 + promoted UBOs.
    static constexpr uint32_t kMaxExtraUbos = 14u;
    ComputeUboBinding extra_ubos[kMaxExtraUbos]{};
    uint32_t extra_ubo_count = 0;    ///< Promoted read-only Metal buffers in ST6_UBO #1..#14.
    bool has_early_preamble = false; ///< True when CS starts with A750 `shps..ldc.k..shpe`.
    uint64_t pvt_mem_gpu_va = 0;     ///< Safe non-null backing VA for SP_CS_PVT_MEM_BASE.
    uint64_t border_color_gpu_va = 0;///< 128-byte aligned backing VA for TPL1_CS_BORDER_COLOR_BASE.
    uint64_t tex_descs_gpu_va = 0;   ///< 16-dword texture descriptors base (or safe fallback).
    uint32_t tex_count = 0;
    uint64_t samp_descs_gpu_va = 0;  ///< 4-dword sampler descriptors base (or safe fallback).
    uint32_t sampler_count = 0;
    uint64_t uav_descs_gpu_va = 0;   ///< 16-dword A6XX_TEX_MEMOBJ UAV/IBO descriptors base (for ldib.b/stib.b).
    uint32_t uav_count = 0;          ///< Number of active bindful UAV/IBO slots (`SP_CS_USIZE`).
    uint32_t groups_x = 1;
    uint32_t groups_y = 1;
    uint32_t groups_z = 1;
    uint32_t local_x = 1;
    uint32_t local_y = 1;
    uint32_t local_z = 1;
    uint8_t local_id_reg_id = 0xfcu;    ///< `SP_CS_WIE_CNTL_0.LOCALIDREGID` (e.g. `r0.x` = 0, or 0xfc).
    uint8_t workgroup_id_reg_id = 0xfcu;///< `SP_CS_WIE_CNTL_0.WGIDCONSTID` (e.g. shared `r48.x` = 0xc0, or 0xfc).
    uint32_t shared_mem_bytes = 0;      ///< Workgroup local memory bytes (`SP_CS_CNTL_1.SHARED_SIZE`).
    bool merged_regs = true;
    bool round_robin_mode = false;      ///< `SP_CS_CNTL_0.COMPUTERRMODEEN` (off by default due to FD750 8-wave errata).
    bool in_gmem_bin = false;           ///< True for In-Bin Tile Shaders: keeps GMEM resident with on-chip CCU<->UCHE sync.
    bool force_thread64 = false;        ///< Forces THREAD64 (required for 32-lane Metal simdgroup ops).
    bool force_linear_dispatch = false; ///< Emits WORKITEMRASTORDER_LINEAR (required for SIMD/Quad fiber order).
    bool skip_debug_label_roll = false; ///< Skips redundant SP_PS_INSTR_SIZE+DEBUG_LABEL roll within same CS encoder.
    bool same_pipeline_as_prev = false; ///< Skips invariant SP_MODE_CNTL/TPL1_MODE_CNTL/SP_CS_* pipeline regs when identical to previous CS dispatch.
    bool flush_after_dispatch = true;   ///< Emits CacheClean+WFI+CacheInvalidate7 after dispatch (set false for disjoint CS batches).
    uint64_t bindless_bases[8]{};       ///< A7XX `SP_CS_BINDLESS_BASE[0..7]` table GPU VAs.
    uint8_t bindless_desc_sizes[8]{};   ///< `a6xx_bindless_descriptor_size` (0/3=64B, 1=16B).
    uint8_t bindless_mask = 0;          ///< Bitmask of active CS bindless bases [0..7].
    bool uses_bindless_tex = false;     ///< `SP_CS_CONFIG.BINDLESS_TEX` (bit 0).
    bool uses_bindless_samp = false;    ///< `SP_CS_CONFIG.BINDLESS_SAMP` (bit 1).
    bool uses_bindless_uav = false;     ///< `SP_CS_CONFIG.BINDLESS_UAV` (bit 2).
    bool uses_bindless_ubo = false;     ///< `SP_CS_CONFIG.BINDLESS_UBO` (bit 3).
    uint64_t indirect_dispatch_iova = 0;///< Non-zero -> emit `CP_EXEC_CS_INDIRECT` (0x41) instead of `CP_EXEC_CS` (0x33).
    bool uses_hw_rt = false;            ///< Emits `CP_SET_MARKER(RM6_COMPUTE | kCpMarkerShaderUsesRt)` before dispatch.
};

struct ComputeWavePlan {
    uint32_t cs_full_fp = 1;
    uint32_t cs_branchstack = 8;
    uint32_t wave_size = 64;
    uint32_t waves_per_wg = 1;
    uint32_t max_waves = 16;
    bool use_thread128 = false;
    bool schedulable_for_barrier = true;
};

/// Computes Adreno 750 (`a7xx_gen3`) wave size and workgroup occupancy limits for a compute dispatch.
/// Hardware parameters: reg_size_vec4=96, wave_granularity=2, max_waves=16, branchstack_size=256,
/// cs_shared_mem_size=32 KiB.
[[nodiscard]] inline ComputeWavePlan plan_compute_waves(const ComputeDispatchDesc& desc) noexcept {
    ComputeWavePlan p{};
    p.cs_full_fp =
        desc.merged_regs
            ? std::max(1u, std::min(63u, std::max(desc.full_reg_footprint,
                                                  (desc.half_reg_footprint + 1u) / 2u)))
            : std::max(1u, desc.full_reg_footprint & 0x3fu);
    p.cs_branchstack =
        std::min<uint32_t>(64u, std::max<uint32_t>(2u, (desc.branchstack + 1u) & ~1u));
    const uint64_t local_threads =
        static_cast<uint64_t>(std::max(1u, desc.local_x)) *
        static_cast<uint64_t>(std::max(1u, desc.local_y)) *
        static_cast<uint64_t>(std::max(1u, desc.local_z));
    const uint32_t bs_waves = 256u / p.cs_branchstack;
    const uint32_t reg_waves_128 =
        (p.cs_full_fp <= 48u) ? ((96u / (p.cs_full_fp * 2u)) * 2u) : 0u;
    const uint32_t max_waves_128 = std::min<uint32_t>(16u, std::min(reg_waves_128, bs_waves));
    const uint64_t wg_waves_128 = (local_threads + 127ull) / 128ull;
    const bool t128_ok = !desc.force_thread64 &&
                         (local_threads > 64ull) && (p.cs_full_fp <= 24u) &&
                         (wg_waves_128 <= max_waves_128);
    p.use_thread128 = t128_ok;
    p.wave_size = t128_ok ? 128u : 64u;
    const uint64_t wg_waves = t128_ok ? wg_waves_128 : ((local_threads + 63ull) / 64ull);
    p.waves_per_wg = static_cast<uint32_t>(std::min<uint64_t>(wg_waves, 0xffffffffull));
    const uint32_t reg_waves =
        t128_ok ? reg_waves_128
                : ((p.cs_full_fp <= 96u) ? ((96u / p.cs_full_fp) * 2u) : 0u);
    uint32_t max_w = std::min<uint32_t>(16u, std::min(reg_waves, bs_waves));
    if (desc.round_robin_mode) {
        max_w = std::min<uint32_t>(max_w, 8u);
    }
    p.max_waves = max_w;
    const uint32_t shared_kb =
        (desc.shared_mem_bytes > 0u) ? ((desc.shared_mem_bytes + 1023u) / 1024u) : 0u;
    p.schedulable_for_barrier = (wg_waves <= max_w) && (shared_kb <= 32u);
    return p;
}

struct A2dSolidFillDesc {
    uint64_t dst_iova = 0;           ///< Must be 64-byte aligned.
    uint32_t pitch_bytes = 0;        ///< Must be 64-byte aligned and >= width * 4.
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t clear_rgba[4]{};        ///< R, G, B, A channel clear values (0..255 for Unorm8).
    A7xxFormat format = A7xxFormat::Fmt8888Unorm;
    A2dIfmt ifmt = A2dIfmt::Unorm8;
    A2dOutputIfmtType ifmt_type = A2dOutputIfmtType::Float;
    ColorSwap swap = ColorSwap::Wzyx;
    TileMode tile_mode = TileMode::Linear;
    bool ccu_is_dirty = true;
    bool ubwc = false;
    uint64_t flag_iova = 0;
    uint32_t flag_pitch_bytes = 0;
    uint32_t flag_array_pitch_bytes = 0;
};

/// Adreno 750 hardware context and M1 PM4 command stream builder.
class A750Context {
public:
    /// Emits the FD750 context initialization preamble (magic/chicken regs + UCHE GMEM window).
    /// When `concurrent_binning` is true, initializes BOTH BV and BR threads, resets BV/BR
    /// counters with `br_offset=2` (matching 2 ping-pong VSC slots), and leaves CB enabled on BR.
    static bool emit_preamble(Pm4Stream& stream,
                              const kmd::AbiDeviceInfo& info,
                              bool concurrent_binning = false,
                              bool stay_on_both = false) noexcept;

    /// Emits a GPU memory write loopback probe (`CP_MEM_WRITE` -> `CP_WAIT_MEM_WRITES` -> WFI).
    static bool emit_mem_loopback_test(Pm4Stream& stream,
                                       uint64_t dst_iova,
                                       uint32_t word0,
                                       uint32_t word1) noexcept;

    /// Emits a silicon-accurate A750 (`a7xx_gen3`) 2D A2D solid color fill into sysmem.
    static bool emit_a2d_solid_fill(Pm4Stream& stream,
                                    const A2dSolidFillDesc& desc) noexcept;

    /// Emits a silicon-accurate A750 (`a7xx_gen3`) compute shader dispatch (`RM6_COMPUTE` + `SP_CS_*` + `CP_EXEC_CS`).
    static bool emit_compute_dispatch(Pm4Stream& stream,
                                      const ComputeDispatchDesc& desc) noexcept;

    /// Emits the A750 (`has_rt_workaround`) BVH cache-invalidation critical section after BVH build/update.
    static bool emit_rt_bvh_cache_invalidation_wa(Pm4Stream& stream) noexcept;

    /// Samples the 64-bit A750 hardware always-on GPU counter (`CP_ALWAYS_ON_COUNTER`, 0x0980) to `dst_iova`.
    static bool emit_gpu_timestamp_sample(Pm4Stream& stream, uint64_t dst_iova) noexcept;

    /// Zero-stall 64-bit A750 hardware always-on GPU counter sample (4 dwords, omits CP_WAIT_MEM_WRITES).
    static bool emit_gpu_timestamp_sample_nowait(Pm4Stream& stream, uint64_t dst_iova) noexcept;
};

} // namespace snapmetal::a750
