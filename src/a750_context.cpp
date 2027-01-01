#include "snapmetal/a750_context.hpp"
#include "snapmetal/a750_regs.hpp"
#include <cstdlib>

namespace snapmetal::a750 {

namespace {

/// Returns true for Adreno A750 BR-only registers (`RB_*`, `SP_PS_*`, `SP_RENDER_CNTL`,
/// `SP_WINDOW_OFFSET`, `TPL1_*`) that must NEVER be emitted on `CpThread::Bv` or `CpThread::Both`.
constexpr bool is_br_only_preamble_reg(uint16_t r) noexcept {
    return (r >= 0x8800u && r <= 0x8fffu) ||
           (r >= 0xa980u && r <= 0xaa0fu) ||
           (r >= 0xab03u && r <= 0xab05u) ||
           (r == regs::kSpWindowOffset) ||
           (r >= 0xb000u && r <= 0xbfffu);
}

} // namespace

bool A750Context::emit_preamble(Pm4Stream& stream,
                                const kmd::AbiDeviceInfo& info,
                                bool concurrent_binning,
                                bool stay_on_both) noexcept {
    (void)info;
    (void)stay_on_both;
    // XNU kernel `HoujiAdrenoA750InitNative` already programs and write-locks
    // UCHE_TRAP_BASE / WRITE_THRU_BASE / GMEM_RANGE_{MIN,MAX} (`0x0e07..0x0e0f`)
    // via CP_PROTECT; writing them from user-mode triggers CP_PROTECT_ERROR.
    // KMD ring prologue enters user IBs with THREAD=BOTH + IFPC marker:
    // - When `concurrent_binning` is true, initialize ONLY BV+BR-shared state on CpThread::Both
    //   (reset BV/BR counters with BR_OFFSET=2, LRZ/UCHE invalidate, non-RB/non-PS/non-TPL1 regs),
    //   then transition to CpThread::Br (cb_dis=false) and emit ALL BR-only registers (`RB_*`,
    //   `SP_PS_*`, `TPL1_*`, CCU invalidates) strictly on BR (v85 P0: zero illegal BV writes!).
    // - When `concurrent_binning` is false, synchronize and switch to BR-only with `cb_dis = true`.
    if (concurrent_binning) {
        if (!stream.emit_thread_control(CpThread::Both, true, false) ||
            !stream.emit_bv_br_count_ops(PipeCountOp::ClearBvBr) ||
            !stream.emit_bv_br_count_ops(PipeCountOp::SetBrOffset, 2u) ||
            !stream.emit_event_write7(A7xxEvent::LrzCacheInvalidate) ||
            !stream.emit_event_write7(A7xxEvent::CacheInvalidate7) ||
            !stream.emit_wait_for_idle() ||
            !stream.emit_reg(regs::kSpUpdateCntl, 0x00000001u)) {
            return false;
        }
        for (const auto& pair : regs::kFd750RawMagicRegs) {
            if (is_br_only_preamble_reg(pair.reg)) continue;
            if (!stream.emit_reg(pair.reg, pair.value)) {
                return false;
            }
        }
        if (!stream.emit_reg(regs::kSpNcModeCntl2, 0x00000000u) ||
            !stream.emit_reg(regs::kSpPerfctrShaderMask, 0x0000003fu) ||
            !stream.emit_reg(regs::kSpGfxUsize, 0x00000000u) ||
            !stream.emit_reg(regs::kVpcLbModeCntl, 0x00000000u) ||
            !stream.emit_reg(regs::kPcContextSwitchGfxPreemptionMode, 0x00000000u) ||
            !stream.emit_wait_for_idle() ||
            !stream.emit_thread_control(CpThread::Br, false, false)) {
            return false;
        }
        // Strictly on PIPE_BR: emit CCU/RB/SP_PS/TPL1 initialization registers.
        if (!stream.emit_reg(regs::kRbCcuCntl, 0u) ||
            !stream.emit_event_write7(A7xxEvent::CcuInvalidateColor) ||
            !stream.emit_event_write7(A7xxEvent::CcuInvalidateDepth) ||
            !stream.emit_reg(regs::kSpUpdateCntl, 0x01fffeffu)) {
            return false;
        }
        for (const auto& pair : regs::kFd750RawMagicRegs) {
            if (!is_br_only_preamble_reg(pair.reg)) continue;
            if (!stream.emit_reg(pair.reg, pair.value)) {
                return false;
            }
        }
        if (!stream.emit_reg(regs::kRbDbgEcoCntl, 0x00000001u) ||
            !stream.emit_reg(regs::kRbRbpCntl, 0x00000000u) ||
            !stream.emit_reg(regs::kRbUnknown8E09, 0x00000007u) ||
            !stream.emit_reg(regs::kRbA2dDestBufferArrayPitch, 0x00000000u) ||
            !stream.emit_reg(regs::kSpUnknownA9A8, 0x00000000u) ||
            !stream.emit_reg(regs::kRbUnknown8818, 0x00000000u) ||
            !stream.emit_reg(regs::kRbAlphaTestCntl, 0x00000000u) ||
            !stream.emit_reg(regs::kSpPsCntl0, 0x00000000u) ||
            !stream.emit_wait_for_idle()) {
            return false;
        }
        return true;
    }

    if (!stream.emit_thread_control(CpThread::Br, true, true) ||
        !stream.emit_reg(regs::kRbCcuCntl, 0u) ||
        !stream.emit_event_write7(A7xxEvent::CcuInvalidateColor) ||
        !stream.emit_event_write7(A7xxEvent::CcuInvalidateDepth) ||
        !stream.emit_event_write7(A7xxEvent::CacheInvalidate7) ||
        !stream.emit_wait_for_idle() ||
        !stream.emit_reg(regs::kSpUpdateCntl, 0x01fffeffu)) {
        return false;
    }

    for (const auto& pair : regs::kFd750RawMagicRegs) {
        if (!stream.emit_reg(pair.reg, pair.value)) {
            return false;
        }
    }

    if (!stream.emit_reg(regs::kRbDbgEcoCntl, 0x00000001u) ||
        !stream.emit_reg(regs::kRbRbpCntl, 0x00000000u) ||
        !stream.emit_reg(regs::kRbUnknown8E09, 0x00000007u) ||
        !stream.emit_reg(regs::kRbA2dDestBufferArrayPitch, 0x00000000u) ||
        !stream.emit_reg(regs::kSpNcModeCntl2, 0x00000000u) ||
        !stream.emit_reg(regs::kSpPerfctrShaderMask, 0x0000003fu) ||
        !stream.emit_reg(regs::kSpGfxUsize, 0x00000000u) ||
        !stream.emit_reg(regs::kSpUnknownA9A8, 0x00000000u) ||
        !stream.emit_reg(regs::kRbUnknown8818, 0x00000000u) ||
        !stream.emit_reg(regs::kRbAlphaTestCntl, 0x00000000u) ||
        !stream.emit_reg(regs::kVpcLbModeCntl, 0x00000000u) ||
        !stream.emit_reg(regs::kPcContextSwitchGfxPreemptionMode, 0x00000000u) ||
        !stream.emit_reg(regs::kSpPsCntl0, 0x00000000u)) {
        return false;
    }

    return stream.emit_wait_for_idle();
}

bool A750Context::emit_mem_loopback_test(Pm4Stream& stream,
                                         uint64_t dst_iova,
                                         uint32_t word0,
                                         uint32_t word1) noexcept {
    const uint32_t payload[2] = {word0, word1};
    return stream.emit_mem_write(dst_iova, payload, 2u) &&
           stream.emit_wait_mem_writes() &&
           stream.emit_wait_for_idle();
}

bool A750Context::emit_a2d_solid_fill(Pm4Stream& stream,
                                      const A2dSolidFillDesc& desc) noexcept {
    if (desc.dst_iova == 0 || (desc.dst_iova & 63u) != 0 ||
        desc.pitch_bytes == 0 || (desc.pitch_bytes & 63u) != 0 ||
        desc.width == 0 || desc.height == 0 ||
        desc.pitch_bytes < desc.width) {
        return false;
    }

    const uint32_t fmt = static_cast<uint32_t>(desc.format) & 0xffu;
    const uint32_t ifmt = static_cast<uint32_t>(desc.ifmt) & 0x7u;
    const uint32_t tile_mode = static_cast<uint32_t>(desc.tile_mode) & 0x3u;
    const bool use_ubwc =
        desc.ubwc && desc.tile_mode == TileMode::Tile3 &&
        desc.flag_iova != 0ull && (desc.flag_iova & 63ull) == 0ull &&
        desc.flag_pitch_bytes >= 64u && (desc.flag_pitch_bytes & 63u) == 0u;
    const uint32_t swap = (desc.tile_mode != TileMode::Linear)
                              ? static_cast<uint32_t>(ColorSwap::Wzyx)
                              : (static_cast<uint32_t>(desc.swap) & 0x3u);

    const bool is_tiled_ds = (desc.tile_mode == TileMode::Tile3);

    // 1. Enter RM6_BLIT2DSCALE and configure 6-CCU sysmem cache split (`COLOR_OFFSET=0x180`).
    // When CCU may contain dirty 3D/A2D lines, clean + WFI before invalidating; if the caller
    // proved CCU is already clean, skip the redundant entry clean/WFI drain.
    if (!stream.emit_set_marker(RenderMode::RM6_BLIT2DSCALE)) {
        return false;
    }
    if (desc.ccu_is_dirty) {
        if (!stream.emit_event_write7(A7xxEvent::CcuCleanColor) ||
            (is_tiled_ds && !stream.emit_event_write7(A7xxEvent::CcuCleanDepth)) ||
            !stream.emit_wait_for_idle()) {
            return false;
        }
    }
    if (!stream.emit_event_write7(A7xxEvent::CcuInvalidateColor) ||
        (is_tiled_ds && !stream.emit_event_write7(A7xxEvent::CcuInvalidateDepth)) ||
        !stream.emit_reg(regs::kRbCcuCacheCntl, 0xc0000000u)) {
        return false;
    }

    // 2. Program RB_A2D_*, GRAS_A2D_*, TPL1_A2D_*, SP_A2D_*.
    const uint32_t a2d_blt_cntl =
        (1u << 7) |          // SOLID_COLOR
        (fmt << 8) |         // COLOR_FORMAT
        (0xfu << 20) |       // MASK = 0xf
        (ifmt << 24);        // IFMT

    // On Adreno A6xx/A7xx, SP_A2D_OUTPUT_INFO cannot use FMT6_10_10_10_2_UNORM_DEST (0x37);
    // hardware requires remapping it to FMT6_16_16_16_16_FLOAT (0x62) while RB/GRAS keep 0x37
    // with IFMT = Float16. HALF_PRECISION is only set for genuine FP16 formats.
    const uint32_t sp_out_fmt =
        (desc.format == A7xxFormat::Fmt1010102UnormDest)
            ? static_cast<uint32_t>(A7xxFormat::Fmt16161616Float)
            : fmt;
    const bool sp_half_precision =
        (desc.format == A7xxFormat::Fmt16Float ||
         desc.format == A7xxFormat::Fmt1616Float ||
         desc.format == A7xxFormat::Fmt16161616Float);
    const uint32_t sp_a2d_output_info =
        (sp_half_precision ? 1u : 0u) |
        ((static_cast<uint32_t>(desc.ifmt_type) & 0x3u) << 1) |
        (sp_out_fmt << 3) |
        ((desc.ifmt == A2dIfmt::Unorm8Srgb ? 1u : 0u) << 11) |
        (0xfu << 12);

    const uint32_t dst_buf_info =
        fmt |
        (tile_mode << 8) |
        (swap << 10) |
        (use_ubwc ? (1u << 12) : 0u) |
        ((desc.ifmt == A2dIfmt::Unorm8Srgb ? 1u : 0u) << 13);

    const uint32_t br_xy = ((desc.height - 1u) << 16) | (desc.width - 1u);
    const uint32_t flag_pitch_reg =
        use_ubwc ? (((desc.flag_pitch_bytes >> 6u) & 0x7ffu) |
                    (((desc.flag_array_pitch_bytes >> 7u) & 0x3ffffu) << 11u))
                 : 0u;

    if (!stream.emit_reg(regs::kRbA2dPixelCntl, 0x00000000u) ||
        !stream.emit_reg(regs::kRbA2dBltCntl, a2d_blt_cntl) ||
        !stream.emit_reg(regs::kGrasA2dBltCntl, a2d_blt_cntl) ||
        !stream.emit_reg(regs::kTpl1A2dBltCntl, 1u << 29 /* A6XX_TEX_2D */) ||
        !stream.emit_reg(regs::kSpA2dOutputInfo, sp_a2d_output_info) ||
        !stream.emit_regs(regs::kRbA2dClearColorDw0, desc.clear_rgba, 4u) ||
        !stream.emit_reg(regs::kRbA2dDestBufferInfo, dst_buf_info) ||
        !stream.emit_reg64(regs::kRbA2dDestBufferBaseLo, desc.dst_iova) ||
        !stream.emit_reg(regs::kRbA2dDestBufferPitch, desc.pitch_bytes >> 6) ||
        !stream.emit_reg(regs::kRbA2dDestBufferArrayPitch, 0u) ||
        !stream.emit_reg64(regs::kRbA2dDestFlagBufferBaseLo, use_ubwc ? desc.flag_iova : 0ull) ||
        !stream.emit_reg(regs::kRbA2dDestFlagBufferPitch, flag_pitch_reg) ||
        !stream.emit_reg(regs::kGrasA2dDestTl, 0u) ||
        !stream.emit_reg(regs::kGrasA2dDestBr, br_xy)) {
        return false;
    }

    // 3. Fire 2D scale/clear op, clean A7xx 2D resolve/CCU cache (`CCU_RESOLVE_CLEAN` = 0x1a)
    // and wait for RB idle. Do NOT nuke UCHE here: A2D writes through CCU, so preserving UCHE keeps
    // texture/shader L2 lines hot into the immediately following 3D render pass (pass-end / fb_fetch
    // barriers invalidate UCHE after WFI whenever a texture is subsequently sampled).
    return stream.emit_cp_blit(CpBlitOp::Scale) &&
           stream.emit_event_write7(A7xxEvent::CcuResolveClean) &&
           stream.emit_event_write7(A7xxEvent::CcuFlushColor) &&
           (!is_tiled_ds || stream.emit_event_write7(A7xxEvent::CcuFlushDepth)) &&
           stream.emit_wait_for_idle();
}

bool A750Context::emit_compute_dispatch(Pm4Stream& stream,
                                        const ComputeDispatchDesc& desc) noexcept {
    if (desc.shader_iova == 0 || (desc.shader_iova & 127u) != 0 ||
        desc.shader_instrlen == 0 ||
        (desc.indirect_dispatch_iova == 0ull &&
         (desc.groups_x == 0 || desc.groups_y == 0 || desc.groups_z == 0)) ||
        desc.local_x == 0 || desc.local_y == 0 || desc.local_z == 0) {
        return false;
    }

    // Adreno inactive-context branch-prefetch erratum (Mesa MR !19023): on a CS branch-target
    // icache miss, one register context bounds-checks against SP_PS_INSTR_SIZE from the inactive
    // context. Program SP_PS_INSTR_SIZE across a DEBUG_LABEL context roll so both contexts cover
    // the full CS instrlen, and program compute mode registers so CS is self-contained.
    const uint32_t safe_cs_instrlen = std::max<uint32_t>(desc.shader_instrlen, 1u);
    if (!stream.emit_set_marker(RenderMode::RM6_COMPUTE)) {
        return false;
    }
    if (!desc.skip_debug_label_roll) {
        if (!stream.emit_reg(regs::kSpPsInstrSize, safe_cs_instrlen) ||
            !stream.emit_event_write7(A7xxEvent::DebugLabel) ||
            !stream.emit_reg(regs::kSpPsInstrSize, safe_cs_instrlen)) {
            return false;
        }
    }
    if (!desc.same_pipeline_as_prev) {
        if (!stream.emit_reg(regs::kSpModeCntl, 2u << 1u) ||            // ISAMMODE_GL
            !stream.emit_reg(regs::kTpl1ModeCntl, 2u | (1u << 7u)) ||   // ISAMMODE_GL | DESTDATATYPEOVERRIDE
            !stream.emit_reg(regs::kSpUpdateCntl, 0x0001fe60u) ||       // CS_STATE | CS_UAV | CS_BINDLESS
            !stream.emit_reg(regs::kSpPsWaveCntl, 0u)) {
            return false;
        }
    } else if (!stream.emit_reg(regs::kSpUpdateCntl, 0x0001fe60u)) {
        return false;
    }

    const ComputeWavePlan plan = plan_compute_waves(desc);
    // SP_CS_CNTL_0: THREADMODE[0]=MULTI(0) (1=SINGLE allows only 1 wave/SP -> deadlocks bar.g!),
    // HALFREGFOOTPRINT[6:1] (0 when MERGEDREGS), FULLREGFOOTPRINT[12:7],
    // BRANCHSTACK[19:13] (7-bit field, 2..64), THREADSIZE[20], COMPUTERRMODEEN[22],
    // EARLYPREAMBLE[23], MERGEDREGS[31].
    const uint32_t cs_half_fp = desc.merged_regs ? 0u : (desc.half_reg_footprint & 0x3fu);
    const uint32_t sp_cs_cntl_0 =
        0u /* THREADMODE=MULTI(0) */ |
        (cs_half_fp << 1) |
        (plan.cs_full_fp << 7) |
        ((plan.cs_branchstack & 0x7fu) << 13) |
        (plan.use_thread128 ? (1u << 20) : 0u) |
        (desc.round_robin_mode ? (1u << 22) : 0u) |
        (desc.has_early_preamble ? (1u << 23) : 0u) |
        (desc.merged_regs ? (1u << 31) : 0u);
    const bool any_ts = (desc.tex_count > 0u || desc.sampler_count > 0u);
    const uint32_t ntex = any_ts ? std::min<uint32_t>(std::max<uint32_t>(1u, desc.tex_count), 128u) : 0u;
    const uint32_t nsamp = any_ts ? std::min<uint32_t>(std::max<uint32_t>(1u, desc.sampler_count), 16u) : 0u;
    const uint32_t nuav = std::min<uint32_t>(desc.uav_count, 64u);
    uint32_t sp_cs_config =
        (1u << 8) /* ENABLED */ | ((ntex & 0xffu) << 9u) | ((nsamp & 0x1fu) << 17u) |
        ((nuav & 0x7fu) << 22u);
    if (desc.uses_bindless_tex)  sp_cs_config |= (1u << 0u);
    if (desc.uses_bindless_samp) sp_cs_config |= (1u << 1u);
    if (desc.uses_bindless_uav)  sp_cs_config |= (1u << 2u);
    if (desc.uses_bindless_ubo)  sp_cs_config |= (1u << 3u);
    const uint32_t base_const_vec4s =
        (desc.ubo_gpu_va != 0u && desc.ubo_vec4_count > 0u)
            ? desc.ubo_vec4_count
            : ((desc.const_dword_count + 3u) / 4u);
    const uint32_t const_vec4s = std::max(base_const_vec4s, desc.total_const_vec4s);
    // Always keep at least 1 unit (4 vec4s) when ENABLED to avoid A7XX zero-constlen corruption.
    const uint32_t constlen_units =
        std::max<uint32_t>(1u, std::min<uint32_t>(255u, (const_vec4s + 3u) >> 2));
    const uint32_t sp_cs_const_config = (constlen_units & 0xffu) | (1u << 8); // ENABLED
    // SP_CS_CNTL_1: SHARED_SIZE[4:0] = clamp(ceil(bytes/1024), 2, 32) - 1 (1..31 -> 2..32 KiB),
    // CONSTANTRAMMODE[6:5] matching actual constlen.
    uint32_t shared_size_field = 1u;
    if (desc.shared_mem_bytes > 0u) {
        const uint32_t kb = std::clamp<uint32_t>((desc.shared_mem_bytes + 1023u) / 1024u, 2u, 32u);
        shared_size_field = (kb - 1u) & 0x1fu;
    }
    const uint32_t total_const_vec4s = constlen_units * 4u;
    const uint32_t const_ram_mode =
        (total_const_vec4s > 256u) ? 3u :
        (total_const_vec4s > 192u) ? 2u :
        (total_const_vec4s > 128u) ? 1u : 0u;
    const uint32_t sp_cs_cntl_1 = shared_size_field | (const_ram_mode << 5);

    // Hardware compute system-value register injections (`kUnusedRegId = 0xfc` when unused) and
    // A7XX consistent THREADSIZE programming across SP_CS_CNTL_0, SP_CS_WIE_CNTL_1, SP_CS_WGE_CNTL.
    const uint32_t wie_cntl_0 =
        (static_cast<uint32_t>(desc.workgroup_id_reg_id) & 0xffu) |
        (static_cast<uint32_t>(kUnusedRegId) << 8) |
        (static_cast<uint32_t>(kUnusedRegId) << 16) |
        ((static_cast<uint32_t>(desc.local_id_reg_id) & 0xffu) << 24);
    const uint32_t wie_cntl_1 =
        static_cast<uint32_t>(kUnusedRegId) |
        (plan.use_thread128 ? (1u << 8) : 0u) |
        (desc.force_linear_dispatch ? 0u : (1u << 15)); // WORKITEMRASTORDER_LINEAR vs TILED
    const uint32_t wg_tile_h =
        (desc.local_y % 8u == 0u) ? 3u :
        (desc.local_y % 4u == 0u) ? 5u :
        (desc.local_y % 2u == 0u) ? 9u : 17u;
    const uint32_t wge_cntl =
        static_cast<uint32_t>(kUnusedRegId) |
        (plan.use_thread128 ? (1u << 9) : 0u) |
        (1u << 11) | // WORKGROUPRASTORDERZFIRSTEN
        (4u << 20) | // WGTILEWIDTH = 4
        ((wg_tile_h & 0x3fu) << 26); // WGTILEHEIGHT

    // Program all SP_CS_* registers (including CONFIG, CONST_CONFIG, TSIZE, and descriptor bases)
    // BEFORE CP_LOAD_STATE6_FRAG packets (matching Mesa fd6_compute.cc / A7XX state ordering).
    // When `same_pipeline_as_prev` is set, the caller proved all invariant CS pipeline regs
    // (shader VA/len, footprints, shared mem, constlen, ntex/nsamp/nuav, local dims, border/pvt)
    // match the immediately preceding dispatch in this compute encoder with no intervening reset.
    if (!desc.same_pipeline_as_prev) {
        if (!stream.emit_reg(regs::kSpCsCntl0, sp_cs_cntl_0) ||
            !stream.emit_reg(regs::kSpCsCntl1, sp_cs_cntl_1) ||
            !stream.emit_reg(regs::kSpCsBooleanCfMask, 0u) ||
            !stream.emit_reg(regs::kSpCsProgramCounterOffset, 0u) ||
            !stream.emit_reg64(regs::kSpCsBaseLo, desc.shader_iova) ||
            !stream.emit_reg(regs::kSpCsPvtMemParam, 0u) ||
            !stream.emit_reg64(regs::kSpCsPvtMemBaseLo, desc.pvt_mem_gpu_va) ||
            !stream.emit_reg(regs::kSpCsPvtMemSize, 0u) ||
            !stream.emit_reg(regs::kSpCsTsize, ntex) ||
            !stream.emit_reg(regs::kSpCsConfig, sp_cs_config) ||
            !stream.emit_reg(regs::kSpCsInstrSize, desc.shader_instrlen) ||
            !stream.emit_reg(regs::kSpCsPvtMemStackOffset, 0u) ||
            !stream.emit_reg(regs::kSpCsHysteresis, 0u) ||
            !stream.emit_reg(regs::kSpCsVgsCntl, 0u) ||
            !stream.emit_reg(regs::kSpCsConstConfig, sp_cs_const_config) ||
            !stream.emit_reg(regs::kSpCsUsize, nuav) ||
            !stream.emit_reg(regs::kSpCsWieCntl0, wie_cntl_0) ||
            !stream.emit_reg(regs::kSpCsWieCntl1, wie_cntl_1) ||
            !stream.emit_reg(regs::kSpCsWgeCntl, wge_cntl)) {
            return false;
        }
        if (desc.border_color_gpu_va != 0u &&
            !stream.emit_reg64(regs::kTpl1CsBorderColorBaseLo, desc.border_color_gpu_va)) {
            return false;
        }
    }
    if (desc.samp_descs_gpu_va != 0u &&
        !stream.emit_reg64(regs::kSpCsSamplerBaseLo, desc.samp_descs_gpu_va)) {
        return false;
    }
    if (desc.tex_descs_gpu_va != 0u &&
        !stream.emit_reg64(regs::kSpCsTexMemObjBaseLo, desc.tex_descs_gpu_va)) {
        return false;
    }
    if (nuav > 0u && desc.uav_descs_gpu_va != 0u &&
        !stream.emit_reg64(regs::kSpCsUavBaseLo, desc.uav_descs_gpu_va)) {
        return false;
    }
    if (desc.bindless_mask != 0u) {
        for (uint32_t i = 0u; i < 8u; ++i) {
            if ((desc.bindless_mask & (1u << i)) == 0u) continue;
            const uint32_t dsz = (desc.bindless_desc_sizes[i] != 0u)
                                     ? (static_cast<uint32_t>(desc.bindless_desc_sizes[i]) & 0x3u)
                                     : 3u /* BINDLESS_DESCRIPTOR_64B */;
            const uint64_t val = (desc.bindless_bases[i] & ~0x3ull) | static_cast<uint64_t>(dsz);
            if (!stream.emit_reg64(static_cast<uint16_t>(regs::kSpCsBindlessBase + i * 2u), val)) {
                return false;
            }
        }
        if (!stream.emit_reg(regs::kSpCsBindlessInvalidate,
                             static_cast<uint32_t>(desc.bindless_mask)) ||
            !stream.emit_reg(regs::kSpUpdateCntl,
                             static_cast<uint32_t>(desc.bindless_mask) << 9u)) {
            return false;
        }
    }

    if (desc.ubo_gpu_va != 0u && desc.ubo_vec4_count > 0u) {
        // Adreno 750 (`a7xx_gen3`): bind compute constants via bindful UBO #0 (`ST6_UBO`) so
        // the CS early preamble (`ldc.k`) reliably populates constant RAM across dispatches.
        if (!stream.emit_pkt7(Pm4Opcode::CP_LOAD_STATE6_FRAG, 5u)) {
            return false;
        }
        // DST_OFF=0, STATE_TYPE=ST6_UBO(2), STATE_SRC=SS6_DIRECT(0),
        // STATE_BLOCK=SB6_CS_SHADER(0xd), NUM_UNIT=1
        const uint32_t hdr0 = (2u << 14) | (0xdu << 18) | (1u << 22);
        stream.emit_raw(hdr0);
        stream.emit_raw(0u);
        stream.emit_raw(0u);
        stream.emit_raw(static_cast<uint32_t>(desc.ubo_gpu_va & 0xffffffffull));
        const uint32_t hi_sz = static_cast<uint32_t>((desc.ubo_gpu_va >> 32u) & 0x1ffffull) |
                               ((desc.ubo_vec4_count & 0x7fffu) << 17u);
        stream.emit_raw(hi_sz);
    } else if (base_const_vec4s > 0 && desc.const_dwords != nullptr) {
        const uint16_t padded_dwords = static_cast<uint16_t>(base_const_vec4s * 4u);
        if (!stream.emit_pkt7(Pm4Opcode::CP_LOAD_STATE6_FRAG,
                              static_cast<uint16_t>(3u + padded_dwords))) {
            return false;
        }
        // DST_OFF=0, STATE_TYPE=ST6_CONSTANTS(1), STATE_SRC=SS6_DIRECT(0),
        // STATE_BLOCK=SB6_CS_SHADER(0xd), NUM_UNIT=base_const_vec4s
        const uint32_t hdr0 =
            (1u << 14) |
            (0xdu << 18) |
            ((base_const_vec4s & 0x3ffu) << 22);
        stream.emit_raw(hdr0);
        stream.emit_raw(0u);
        stream.emit_raw(0u);
        for (uint32_t k = 0; k < padded_dwords; ++k) {
            stream.emit_raw(k < desc.const_dword_count ? desc.const_dwords[k] : 0u);
        }
    }

    // Bind promoted read-only Metal buffers into ST6_UBO #1..#14 for early-preamble `ldc.k`.
    const uint32_t n_extra = std::min(desc.extra_ubo_count, ComputeDispatchDesc::kMaxExtraUbos);
    for (uint32_t ui = 0u; ui < n_extra; ++ui) {
        const auto& ubo = desc.extra_ubos[ui];
        if (ubo.gpu_va == 0u || ubo.vec4_count == 0u || ubo.ubo_slot == 0u) continue;
        if (!stream.emit_pkt7(Pm4Opcode::CP_LOAD_STATE6_FRAG, 5u)) {
            return false;
        }
        const uint32_t hdr0 =
            (ubo.ubo_slot & 0x3fffu) | (2u << 14) /* ST6_UBO */ |
            (0xdu << 18) /* SB6_CS_SHADER */ | (1u << 22);
        stream.emit_raw(hdr0);
        stream.emit_raw(0u);
        stream.emit_raw(0u);
        stream.emit_raw(static_cast<uint32_t>(ubo.gpu_va & 0xffffffffull));
        const uint32_t hi_sz = static_cast<uint32_t>((ubo.gpu_va >> 32u) & 0x1ffffull) |
                               ((ubo.vec4_count & 0x7fffu) << 17u);
        stream.emit_raw(hi_sz);
    }

    if (nsamp > 0u && desc.samp_descs_gpu_va != 0u) {
        if (!stream.emit_pkt7(Pm4Opcode::CP_LOAD_STATE6_FRAG, 3u) ||
            !stream.emit_raw((0u << 14u) /* ST6_SHADER */ | (2u << 16u) /* SS6_INDIRECT */ |
                             (5u << 18u) /* SB6_CS_TEX */ | ((nsamp & 0x3ffu) << 22u)) ||
            !stream.emit_u64(desc.samp_descs_gpu_va)) {
            return false;
        }
    }
    if (ntex > 0u && desc.tex_descs_gpu_va != 0u) {
        if (!stream.emit_pkt7(Pm4Opcode::CP_LOAD_STATE6_FRAG, 3u) ||
            !stream.emit_raw((1u << 14u) /* ST6_CONSTANTS */ | (2u << 16u) /* SS6_INDIRECT */ |
                             (5u << 18u) /* SB6_CS_TEX */ | ((ntex & 0x3ffu) << 22u)) ||
            !stream.emit_u64(desc.tex_descs_gpu_va)) {
            return false;
        }
    }
    if (nuav > 0u && desc.uav_descs_gpu_va != 0u) {
        // Verified A6XX/A7XX Compute/Tile IBO/UAV load: CP_LOAD_STATE6_FRAG, ST6_IBO=3, SS6_INDIRECT=2, SB6_CS_SHADER=0xd.
        if (!stream.emit_pkt7(Pm4Opcode::CP_LOAD_STATE6_FRAG, 3u) ||
            !stream.emit_raw((3u << 14u) /* ST6_IBO */ | (2u << 16u) /* SS6_INDIRECT */ |
                             (0xdu << 18u) /* SB6_CS_SHADER */ | ((nuav & 0x3ffu) << 22u)) ||
            !stream.emit_u64(desc.uav_descs_gpu_va)) {
            return false;
        }
    }

    const uint32_t ndrange0 =
        ((desc.local_z - 1u) << 22) | ((desc.local_y - 1u) << 12) | ((desc.local_x - 1u) << 2) | 3u;
    const uint32_t ndrange[7] = {
        ndrange0,
        desc.groups_x * desc.local_x,
        0u,
        desc.groups_y * desc.local_y,
        0u,
        desc.groups_z * desc.local_z,
        0u,
    };
    if (!stream.emit_regs(regs::kSpCsNdrange0, ndrange, 7u) ||
        !stream.emit_reg(regs::kSpCsNdrange7, ndrange0 & ~0x3u)) {
        return false;
    }

    const uint32_t kernel_groups[3] = {desc.groups_x, desc.groups_y, desc.groups_z};
    if (!stream.emit_regs(regs::kSpCsKernelGroupX, kernel_groups, 3u)) {
        return false;
    }

    if (desc.uses_hw_rt) {
        const char* rm = std::getenv("SNAPMETAL_RT_MARKER");
        if (rm && rm[0] == '0' && rm[1] == '\0') {
            // Diagnostic skip: omit RT marker to isolate silicon behavior.
        } else if (rm && rm[0] == '2' && rm[1] == '\0') {
            if (!stream.emit_set_marker_flags(RenderMode::RM6_COMPUTE, kCpMarkerShaderUsesRt)) {
                return false;
            }
        } else {
            // Adreno 750 requires MODE = 0 (0x200 = kCpMarkerShaderUsesRt) right before CS dispatch.
            if (!stream.emit_set_marker_flags(static_cast<RenderMode>(0u), kCpMarkerShaderUsesRt)) {
                return false;
            }
        }
    }

    if (desc.indirect_dispatch_iova != 0ull) {
        if (!stream.emit_exec_cs_indirect(desc.indirect_dispatch_iova,
                                          desc.local_x, desc.local_y, desc.local_z)) {
            return false;
        }
    } else {
        if (!stream.emit_exec_cs(desc.groups_x, desc.groups_y, desc.groups_z)) {
            return false;
        }
    }
    if (desc.in_gmem_bin) {
        // In-Bin Tile Shader: clean UCHE writes, wait idle, invalidate UCHE/TPL1 so subsequent
        // writeback blits or chained Tile Shaders see fresh outputs, and invalidate CCU color.
        return stream.emit_event_write7(A7xxEvent::CacheClean) &&
               stream.emit_wait_for_idle() &&
               stream.emit_event_write7(A7xxEvent::CacheInvalidate7) &&
               stream.emit_wait_for_idle() &&
               stream.emit_event_write7(A7xxEvent::CcuInvalidateColor);
    }
    if (!desc.flush_after_dispatch) {
        return true;
    }
    return stream.emit_event_write7(A7xxEvent::CacheClean) &&
           stream.emit_wait_for_idle() &&
           stream.emit_event_write7(A7xxEvent::CacheInvalidate7) &&
           stream.emit_wait_for_idle();
}

bool A750Context::emit_rt_bvh_cache_invalidation_wa(Pm4Stream& stream) noexcept {
    // Verified Adreno 750 (`has_rt_workaround`) BVH cache-invalidation critical section:
    //   1. CP_SET_MARKER(MODE=0 | RT_WA_START)  [0x400]
    //   2. SP_CS_HYSTERESIS = 0x00010000, SP_PS_HYSTERESIS = 0x00010000
    //   3. 1x CP_EVENT_WRITE7(DUMMY_EVENT)
    //   4. SP_CS_HYSTERESIS = 0x0, SP_PS_HYSTERESIS = 0x0
    //   5. 4x CP_EVENT_WRITE7(DUMMY_EVENT)
    //   6. CP_SET_MARKER(MODE=0 | RT_WA_END)    [0x800]
    return stream.emit_set_marker_flags(static_cast<RenderMode>(0u), kCpMarkerRtWaStart) &&
           stream.emit_reg(regs::kSpCsHysteresis, 0x00010000u) &&
           stream.emit_reg(regs::kSpPsHysteresis, 0x00010000u) &&
           stream.emit_event_write7(A7xxEvent::DummyEvent) &&
           stream.emit_reg(regs::kSpCsHysteresis, 0x0u) &&
           stream.emit_reg(regs::kSpPsHysteresis, 0x0u) &&
           stream.emit_event_write7(A7xxEvent::DummyEvent) &&
           stream.emit_event_write7(A7xxEvent::DummyEvent) &&
           stream.emit_event_write7(A7xxEvent::DummyEvent) &&
           stream.emit_event_write7(A7xxEvent::DummyEvent) &&
           stream.emit_set_marker_flags(static_cast<RenderMode>(0u), kCpMarkerRtWaEnd);
}

bool A750Context::emit_gpu_timestamp_sample(Pm4Stream& stream, uint64_t dst_iova) noexcept {
    return emit_gpu_timestamp_sample_nowait(stream, dst_iova) &&
           stream.emit_wait_mem_writes();
}

bool A750Context::emit_gpu_timestamp_sample_nowait(Pm4Stream& stream, uint64_t dst_iova) noexcept {
    if (dst_iova == 0ull || (dst_iova & 7ull) != 0ull) {
        return false;
    }
    // Atomic 64-bit read (`CNT=2 | 64B(bit 30)`) of A750 `CP_ALWAYS_ON_COUNTER` (0x0980..0x0981).
    const uint32_t ctrl = (static_cast<uint32_t>(regs::kCpAlwaysOnCounterLo) & 0x3ffffu) |
                          (2u << 18u) /* CNT=2 dwords */ |
                          (1u << 30u) /* 64B atomic read */;
    return stream.emit_pkt7(Pm4Opcode::CP_REG_TO_MEM, 3u) &&
           stream.emit_raw(ctrl) &&
           stream.emit_u64(dst_iova);
}

} // namespace snapmetal::a750
