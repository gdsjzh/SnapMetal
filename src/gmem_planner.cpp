#include "snapmetal/gmem_planner.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace snapmetal::gmem {

namespace {

constexpr uint32_t align_up_u32(uint32_t val, uint32_t align) noexcept {
    if (align == 0u) return val;
    return ((val + align - 1u) / align) * align;
}

constexpr uint32_t ceil_div_u32(uint32_t num, uint32_t den) noexcept {
    return (num + den - 1u) / den;
}

uint32_t compute_attachment_gmem(const AttachmentDesc& desc,
                                 uint32_t bin_w,
                                 uint32_t bin_h,
                                 uint32_t array_layers,
                                 uint32_t* cursor,
                                 PlannedAttachment* out) noexcept {
    if (!desc.active) {
        *out = PlannedAttachment{};
        return 0u;
    }
    const uint32_t cpp = pixel_format_cpp(desc.format);
    if (cpp == 0u || desc.samples == 0u || is_compressed_format(desc.format)) {
        return UINT32_MAX;
    }
    const uint32_t layers = std::max<uint32_t>(1u, array_layers);
    const uint64_t layer_raw = static_cast<uint64_t>(bin_w) * bin_h * cpp * desc.samples;
    const uint64_t raw = layer_raw * layers;
    if (raw > UINT32_MAX - a750::kGmemOffsetAlign) {
        return UINT32_MAX;
    }
    const uint32_t off = align_up_u32(*cursor, a750::kGmemOffsetAlign);
    const uint32_t sz = static_cast<uint32_t>(raw);
    *cursor = off + sz;

    out->active = true;
    out->in_gmem = true;
    out->cpp = cpp;
    out->gmem_offset = off;
    out->gmem_size = sz;
    out->gmem_layer_size = static_cast<uint32_t>(layer_raw);

    // Metal native Memoryless contract: never allocates DRAM backing, never loads/stores across passes.
    if (desc.storage == StorageMode::Memoryless) {
        out->requires_dram_backing = false;
        out->needs_gmem_load = false;
        out->needs_gmem_store = (desc.store == StoreAction::MultisampleResolve ||
                                 desc.store == StoreAction::StoreAndMultisampleResolve);
    } else {
        out->requires_dram_backing = true;
        out->needs_gmem_load = (desc.load == LoadAction::Load);
        out->needs_gmem_store = (desc.store == StoreAction::Store ||
                                 desc.store == StoreAction::MultisampleResolve ||
                                 desc.store == StoreAction::StoreAndMultisampleResolve);
    }
    return *cursor;
}

bool try_layout(const RenderPassConfig& cfg,
                uint32_t bin_w,
                uint32_t bin_h,
                uint32_t usable_gmem,
                uint32_t ccu_color_off,
                uint32_t ccu_depth_off,
                bool has_ds,
                GmemPlan* out) noexcept {
    const uint32_t layers = std::max<uint32_t>(1u, cfg.array_layers);
    GmemPlan candidate{};
    candidate.valid = true;
    candidate.uses_gmem = true;
    candidate.splits_pass = false;
    candidate.usable_gmem_bytes = usable_gmem;
    candidate.bin_w = bin_w;
    candidate.bin_h = bin_h;
    candidate.num_bins_x = ceil_div_u32(cfg.target_width, bin_w);
    candidate.num_bins_y = ceil_div_u32(cfg.target_height, bin_h);
    candidate.ccu_color_offset = ccu_color_off;
    candidate.ccu_depth_offset = ccu_depth_off;
    candidate.has_depth_stencil = has_ds;
    candidate.array_layers = layers;

    uint32_t cursor = 0;
    for (uint32_t i = 0; i < kMaxColorAttachments; ++i) {
        if (compute_attachment_gmem(cfg.colors[i], bin_w, bin_h, layers, &cursor,
                                    &candidate.colors[i]) > usable_gmem) {
            return false;
        }
    }
    if (compute_attachment_gmem(cfg.depth, bin_w, bin_h, layers, &cursor, &candidate.depth) >
        usable_gmem) {
        return false;
    }
    if (compute_attachment_gmem(cfg.stencil, bin_w, bin_h, layers, &cursor, &candidate.stencil) >
        usable_gmem) {
        return false;
    }
    if (cfg.imageblock_bytes_per_sample > 0u) {
        const uint32_t ib_samples = std::max<uint32_t>(1u, cfg.imageblock_samples);
        const uint64_t ib_raw =
            static_cast<uint64_t>(bin_w) * bin_h * cfg.imageblock_bytes_per_sample * ib_samples;
        if (ib_raw > UINT32_MAX - a750::kGmemOffsetAlign) return false;
        const uint32_t off = align_up_u32(cursor, a750::kGmemOffsetAlign);
        const uint32_t sz = static_cast<uint32_t>(ib_raw);
        cursor = off + sz;
        if (cursor > usable_gmem) return false;
        candidate.explicit_imageblock.active = true;
        candidate.explicit_imageblock.in_gmem = true;
        candidate.explicit_imageblock.requires_dram_backing = false;
        candidate.explicit_imageblock.needs_gmem_load = false;
        candidate.explicit_imageblock.needs_gmem_store = false;
        candidate.explicit_imageblock.cpp = cfg.imageblock_bytes_per_sample;
        candidate.explicit_imageblock.gmem_offset = off;
        candidate.explicit_imageblock.gmem_size = sz;
        candidate.explicit_imageblock.gmem_layer_size = sz;
    }
    candidate.used_gmem_bytes = cursor;
    *out = candidate;
    return true;
}

void mark_sysmem_fallback(const RenderPassConfig& cfg, uint32_t usable_gmem, GmemPlan* out) noexcept {
    out->valid = true;
    out->uses_gmem = false;
    out->splits_pass = false;
    out->usable_gmem_bytes = usable_gmem;
    out->used_gmem_bytes = 0;
    out->bin_w = 0;
    out->bin_h = 0;
    out->num_bins_x = 0;
    out->num_bins_y = 0;
    out->array_layers = std::max<uint32_t>(1u, cfg.array_layers);
    auto fill_sysmem = [](const AttachmentDesc& src, PlannedAttachment* dst) {
        if (!src.active) {
            *dst = PlannedAttachment{};
            return;
        }
        dst->active = true;
        dst->in_gmem = false;
        dst->cpp = pixel_format_cpp(src.format);
        dst->requires_dram_backing = (src.storage != StorageMode::Memoryless);
        dst->needs_gmem_load = false;
        dst->needs_gmem_store = false;
        dst->gmem_offset = 0;
        dst->gmem_size = 0;
        dst->gmem_layer_size = 0;
    };
    for (uint32_t i = 0; i < kMaxColorAttachments; ++i) {
        fill_sysmem(cfg.colors[i], &out->colors[i]);
    }
    fill_sysmem(cfg.depth, &out->depth);
    fill_sysmem(cfg.stencil, &out->stencil);
    out->explicit_imageblock = PlannedAttachment{};
}

} // namespace

GmemPlan GmemPlanner::plan(const RenderPassConfig& cfg, uint32_t total_gmem_bytes) noexcept {
    GmemPlan result{};
    if (cfg.target_width == 0 || cfg.target_height == 0) {
        return result;
    }

    const bool has_ds = cfg.depth.active || cfg.stencil.active;
    uint32_t usable_gmem = 0u;
    uint32_t ccu_color_off = 0x2ac000u;
    uint32_t ccu_depth_off = 0x24c000u;
    if (total_gmem_bytes == a750::kGmemBytes) {
        // Exact FD750 (3 MiB, 6 CCUs) on-chip GMEM partition:
        //   0x2b8000..0x300000: VPC_ATTR_BUF (6 * 0xc000 = 0x48000)
        //   0x2ac000..0x2b8000: CCU Color Cache (EIGHTH = 3, 6 * 0x2000 = 0xc000)
        //   0x24c000..0x2ac000: CCU Depth Cache (QUARTER = 2, 6 * 0x10000 = 0x60000)
        // Note: A7XX DEPTH_CACHE_SIZE has no "disabled" encoding (0=FULL 0x180000, 3=THREE_QUARTER
        // 0x120000), so QUARTER at 0x24c000 is always reserved above usable attachment GMEM.
        ccu_color_off = 0x2ac000u;
        ccu_depth_off = 0x24c000u;
        usable_gmem = 0x24c000u;
    } else {
        const uint32_t ccu_reserve = total_gmem_bytes / 8u;
        usable_gmem = (total_gmem_bytes > ccu_reserve) ? (total_gmem_bytes - ccu_reserve) : 0u;
        ccu_color_off = usable_gmem;
        ccu_depth_off = usable_gmem;
    }

    bool has_any_attachment = has_ds || (cfg.imageblock_bytes_per_sample > 0u);
    bool need_192_bin_w = false;
    for (uint32_t i = 0; i < kMaxColorAttachments; ++i) {
        if (cfg.colors[i].active) {
            has_any_attachment = true;
        }
        if (cfg.colors[i].active && (pixel_format_cpp(cfg.colors[i].format) == 0u || cfg.colors[i].samples == 0u)) {
            return result;
        }
        if (cfg.colors[i].active &&
            ((a750::kTileAlignW * pixel_format_cpp(cfg.colors[i].format) * cfg.colors[i].samples) & 63u) != 0u) {
            need_192_bin_w = true;
        }
    }
    if (!has_any_attachment) {
        return result;
    }
    if ((cfg.depth.active && pixel_format_cpp(cfg.depth.format) == 0u) ||
        (cfg.stencil.active && pixel_format_cpp(cfg.stencil.format) == 0u)) {
        return result;
    }
    if (cfg.stencil.active &&
        ((a750::kTileAlignW * std::max<uint8_t>(1u, cfg.stencil.samples)) & 63u) != 0u) {
        need_192_bin_w = true;
    }

    // Adreno RB_MRT.PITCH and RB_STENCIL_BUFFER_PITCH are encoded in 64-byte units (shr=6).
    // For 1-Bpp 1x targets (R8/A8/Stencil8), bin_w must be a multiple of lcm(96, 64) = 192 so
    // gmem_pitch = bin_w * cpp * samples is never truncated by (gmem_pitch >> 6)!
    const uint32_t bw_step = need_192_bin_w ? 192u : a750::kTileAlignW;
    const uint32_t max_tile_w = (a750::kTileMaxW / bw_step) * bw_step;
    const uint32_t max_bin_w = std::min(align_up_u32(cfg.target_width, bw_step), max_tile_w);
    const uint32_t max_bin_h = std::min(align_up_u32(cfg.target_height, a750::kTileAlignH), a750::kTileMaxH);
    const uint32_t tw = cfg.tile_w;
    const uint32_t th = cfg.tile_h;

    GmemPlan best{};
    uint32_t best_bins = UINT32_MAX;
    uint32_t best_area = 0;

    for (uint32_t bw = bw_step; bw <= max_bin_w; bw += bw_step) {
        if (tw > 0u && (bw % tw) != 0u) continue;
        for (uint32_t bh = a750::kTileAlignH; bh <= max_bin_h; bh += a750::kTileAlignH) {
            if (th > 0u && (bh % th) != 0u) continue;
            GmemPlan cand{};
            if (!try_layout(cfg, bw, bh, usable_gmem, ccu_color_off, ccu_depth_off, has_ds, &cand)) {
                break; // Larger bh at same bw will only consume more GMEM.
            }
            const uint32_t bins = cand.num_bins_x * cand.num_bins_y;
            const uint32_t area = bw * bh;
            // Minimize total number of bins first; break ties by full-width strips and larger tile area.
            if (bins < best_bins ||
                (bins == best_bins && bw > best.bin_w) ||
                (bins == best_bins && bw == best.bin_w && area > best_area)) {
                best = cand;
                best_bins = bins;
                best_area = area;
            }
        }
    }

    if (best.valid) {
        return best;
    }

    mark_sysmem_fallback(cfg, usable_gmem, &result);
    return result;
}

bool GmemPlanner::should_use_gmem(const GmemPlan& plan, const FlexRenderHint& hint) noexcept {
    if (!plan.valid || !plan.uses_gmem) return false;

    bool force_sysmem_on = false;
    if (hint.force_sysmem_override >= 0) {
        force_sysmem_on = (hint.force_sysmem_override != 0);
    } else {
        const char* force_sysmem = std::getenv("SNAPMETAL_FORCE_SYSMEM");
        force_sysmem_on = (force_sysmem && force_sysmem[0] == '1');
    }
    if (force_sysmem_on) {
        return false;
    }

    // Semantically required Metal TBDR features MUST run in on-chip GMEM.
    const bool strictly_required =
        hint.has_memoryless || hint.has_tile_shader || hint.has_explicit_imageblock ||
        hint.has_msaa;
    if (strictly_required) {
        return true;
    }

    // Fragment RW-texture UAV stores (`stib.b`, e.g. QuartzCore `inplace_copy_lph` with ROG)
    // write directly to DRAM at full RT coordinates; running in Sysmem Direct Render keeps
    // hardware ROG (`FLUSH_PER_OVERLAP_AND_OVERWRITE`) coherent without GMEM resolve overwrite.
    if (hint.has_frag_uav_store) {
        return false;
    }

    if (hint.gmem_mode_override >= 0) {
        if (hint.gmem_mode_override == 1) return false;
        if (hint.gmem_mode_override == 2) return true;
    } else {
        const char* mode = std::getenv("SNAPMETAL_GMEM_MODE");
        if (mode && mode[0] != '\0') {
            if (std::strcmp(mode, "off") == 0) return false;
            if (std::strcmp(mode, "required") == 0) return false;
            if (std::strcmp(mode, "always") == 0) return true;
        }
    }

    if (hint.array_layers > 1u || plan.array_layers > 1u) {
        return false;
    }

    const uint32_t bins = plan.num_bins_x * plan.num_bins_y;
    if (hint.has_fb_fetch || hint.has_rog) {
        // Without hardware VSC binning (`want_vsc=false`), direct bin replay over > 6 bins
        // (or >= 6 bins with very few draws < 3) multiplies unresolve/resolve overhead;
        // for 6-bin full-screen targets (1200x2670) with >= 3 fb_fetch draws, on-chip GMEM
        // avoids expensive Sysmem DRAM fb_fetch barriers (`SF/d4..15` took 5.5-14.5 ms!).
        if (!hint.want_vsc &&
            (bins > 6u || (bins == 6u && (hint.draw_count < 3u || hint.draw_count > 12u)))) {
            return false;
        }
        return true;
    }

    // Avoid expensive full-screen linear shadow BO alloc (13-26 MB) + 6-bin resolve + full-screen
    // 3D copyback on odd-width linear RTs (e.g. 1203x2673 / 1202x2672) when GMEM is not required
    // and draw count is modest (<= 32).
    if (hint.any_horiz_unpadded_linear && hint.draw_count <= 32u) {
        return false;
    }

    // LLCC-aware & A750-unresolve-aware Auto FlexRender policy:
    // - Clear-only passes run directly via A2D/3D Sysmem clear.
    // - A750 LoadAction::Load in GMEM requires a per-bin 3D unresolve draw (~0.5ms); for large
    //   targets (>= 4 MiB, overflowing the 3 MiB LLCC_GPU) with >= 8 draws, on-chip GMEM beats
    //   12-22ms Sysmem DRAM RMW even with unresolve!
    // - Offscreen targets <= 2.5 MiB fit inside the active 3 MiB LLCC_GPU cache slice at near-SRAM
    //   bandwidth with zero bin-loop / WFI / resolve overhead.
    // - ALL large RTs >= 4 MiB (BOTH Private UBWC and Linear, e.g. 1202x2672/1156x2500/1098x2438/
    //   1203x2673/1200x2670 BGRA8 & 12-bin RGBA16F/XR10) overflow the 3 MiB LLCC on every draw;
    //   enter on-chip GMEM at draw_count >= 6!
    if (hint.draw_count == 0u) return false;
    if (hint.any_load) {
        if (hint.target_bytes >= (4ull * 1024ull * 1024ull) &&
            hint.draw_count >= 8u && bins <= 8u) {
            return true;
        }
        return (bins <= 4u && hint.draw_count >= 24u);
    }
    if (hint.target_bytes > 0u && hint.target_bytes <= (2560ull * 1024ull) &&
        !hint.has_depth_or_stencil && hint.draw_count < 16u) {
        return false;
    }
    if (hint.has_depth_or_stencil && hint.draw_count >= 6u && bins <= 12u) return true;
    if (hint.any_dontcare_store && hint.draw_count >= 4u && bins <= 12u) return true;
    if (hint.active_color_count >= 2u && hint.draw_count >= 6u && bins <= 8u) return true;
    if (hint.target_bytes >= (4ull * 1024ull * 1024ull) &&
        hint.draw_count >= 6u && bins <= 12u) {
        return true;
    }
    if (hint.draw_count >= 16u && bins <= 8u) return true;
    return false;
}

} // namespace snapmetal::gmem
