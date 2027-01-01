#pragma once

#include "snapmetal/ir3_isa.hpp"
#include "snapmetal/snap_ir.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace snapmetal::compiler {

struct CodegenStats {
    uint32_t fp16_ops = 0;
    uint32_t fp32_ops = 0;
    uint32_t int_ops = 0;
    uint32_t fma_ops = 0;
    uint32_t efu_ops = 0;
    uint32_t tex_ops = 0;
    uint32_t mem_ops = 0;
    uint32_t cov_ops = 0;
    uint32_t branch_ops = 0;
    uint32_t nop_delay_cycles = 0;
    uint32_t guarded_null_loads = 0;
};

struct IoRegBinding {
    uint32_t slot = 0;
    uint8_t reg_id = 0;      // encoded scalar base reg id ((vec4 << 2) | comp)
    uint8_t compmask = 0xfu; // 4-bit active mask
    bool is_half = false;
    bool flat = false;
    bool is_position = false;
    bool is_point_size = false;
    bool noperspective = false;
    bool is_layer = false;
    bool is_viewport = false;
    bool is_clip_distance = false;
    uint8_t point_coord_mode = 0; ///< 0=none, 1=S (point_coord.x), 2=T (point_coord.y)
};

struct BufferBindingInfo {
    uint32_t metal_index = 0;
    uint32_t const_slot = 0; ///< U64 GPUVA lives at constant vec4/dword `const_slot*2..const_slot*2+1` (in u32 dwords)
    uint32_t addr_space = 1;
};

struct PromotedUboInfo {
    uint32_t metal_index = 0;      ///< Metal buffer slot index [[buffer(N)]]
    uint32_t ubo_slot = 1;         ///< Hardware ST6_UBO slot (1..15)
    uint32_t const_vec4_offset = 0; ///< Destination vec4 offset in constant file (loaded by preamble ldc.k)
    uint32_t vec4_count = 0;       ///< Number of 16-byte vec4s promoted into constant file
};

struct TextureBindingInfo {
    uint32_t metal_index = 0;
    uint32_t hw_slot = 0;
    bool is_write = false;
};

struct SamplerBindingInfo {
    uint32_t metal_index = 0;
    uint32_t hw_slot = 0;
    bool is_inline = false;
    uint64_t inline_bits = 0;
};

struct VaryingSlotName {
    uint32_t slot = 0;
    std::string name;
};

struct CompiledShader {
    std::string name;
    ShaderStage stage = ShaderStage::Compute;
    std::vector<ir3::Insn> code;
    uint32_t instrlen = 0; ///< Number of 128-byte (16 x 64-bit) blocks (`SP_*_INSTR_SIZE`).
    uint32_t full_reg_footprint = 1;
    uint32_t half_reg_footprint = 0;
    uint32_t branchstack = 32; ///< Hardware `SP_*_CNTL_0.BRANCHSTACK` (32..64).
    std::vector<IoRegBinding> vfd_inputs;
    std::vector<IoRegBinding> vpc_outputs;
    std::vector<IoRegBinding> vpc_inputs;
    std::vector<IoRegBinding> color_outputs;
    std::vector<BufferBindingInfo> buffer_bindings;
    std::vector<PromotedUboInfo> promoted_ubos;
    std::vector<TextureBindingInfo> texture_bindings;
    std::vector<TextureBindingInfo> uav_bindings;
    std::vector<SamplerBindingInfo> sampler_bindings;
    uint32_t inline_sampler_mask = 0u; ///< Bit i set iff hw_slot i (0..31) has an inline sampler
    uint64_t inline_sampler_bits[32]{};
    bool inline_sampler_cache_ready = false;

    void rebuild_inline_sampler_cache() noexcept {
        inline_sampler_mask = 0u;
        for (const auto& sb : sampler_bindings) {
            if (sb.is_inline && sb.hw_slot < 32u) {
                inline_sampler_mask |= (1u << sb.hw_slot);
                inline_sampler_bits[sb.hw_slot] = sb.inline_bits;
            }
        }
        inline_sampler_cache_ready = true;
    }

    bool lookup_inline_sampler(uint32_t hw_slot, uint64_t* out_bits) const noexcept {
        if (inline_sampler_cache_ready) {
            if (hw_slot < 32u && (inline_sampler_mask & (1u << hw_slot)) != 0u) {
                if (out_bits) *out_bits = inline_sampler_bits[hw_slot];
                return true;
            }
            if (hw_slot < 32u) return false;
        }
        for (const auto& sb : sampler_bindings) {
            if (sb.hw_slot == hw_slot && sb.is_inline) {
                if (out_bits) *out_bits = sb.inline_bits;
                return true;
            }
        }
        return false;
    }
    std::vector<VaryingSlotName> varying_names;
    uint8_t bary_ij_reg_id = 0;
    bool uses_bary = false;
    bool uses_bary_linear = false;
    uint32_t bary_ij_linear_reg_id = 0xfcu;
    bool uses_bary_centroid = false;
    uint8_t bary_ij_centroid_reg_id = 0xfcu;
    bool uses_bary_sample = false;
    uint8_t bary_ij_sample_reg_id = 0xfcu;
    bool uses_bary_linear_centroid = false;
    uint8_t bary_ij_linear_centroid_reg_id = 0xfcu;
    bool uses_bary_linear_sample = false;
    uint8_t bary_ij_linear_sample_reg_id = 0xfcu;
    bool uses_center_rhw = false;
    uint8_t center_rhw_reg_id = 0xfcu;
    bool uses_kill = false;
    bool uses_derivs = false;
    bool uses_implicit_lod = false;
    bool uses_quad_ops = false;
    bool uses_simd_ops = false; ///< Forces THREAD64 so each 64-fiber wave hosts two 32-lane Metal simdgroups
    bool uses_shared_regs = false;
    bool uses_vertex_id = false;
    uint8_t vertex_id_reg_id = 0xfcu;
    bool uses_instance_id = false;
    uint8_t instance_id_reg_id = 0xfcu;
    bool uses_fragcoord = false;
    uint8_t fragcoord_reg_id = 0xfcu;
    bool uses_fragcoord_zw = false;
    uint8_t fragcoord_zw_reg_id = 0xfcu;
    bool uses_front_facing = false;
    uint8_t front_facing_reg_id = 0xfcu;
    bool uses_sample_id = false;
    uint8_t sample_id_reg_id = 0xfcu;
    bool uses_sample_mask_in = false;
    uint8_t sample_mask_in_reg_id = 0xfcu;
    bool uses_sample_freq = false;
    bool writes_depth = false;
    uint8_t depth_out_reg_id = 0xfcu;
    bool writes_sample_mask = false;
    uint8_t sample_mask_out_reg_id = 0xfcu;
    bool writes_layer = false;
    uint8_t layer_vpc_loc = 0xffu;
    bool writes_viewport = false;
    uint8_t viewport_vpc_loc = 0xffu;
    uint8_t clip_distance_mask = 0u;
    bool uses_point_coord = false;
    uint8_t point_coord_vpc_loc = 0xffu;
    bool uses_bindless_tex = false;
    bool uses_bindless_samp = false;
    bool uses_bindless_uav = false;
    bool uses_argbuf_bindless_uav = false; ///< True for arbitrary argument-buffer bindless UAVs (NOT static dynamic-mip UAVs).
    bool uses_bindless_ubo = false;
    bool uses_dynamic_uav_mip = false; ///< Uses bindless `base1` per-mip UAV descriptor table (`hw_slot * 16 + clamp(mip, 0, 15)`).
    uint32_t dynamic_uav_mip_mask = 0u; ///< Bitmask of HW UAV slots accessed with dynamic/non-zero `mip_level`.
    uint32_t uav_read_mask = 0u; ///< Bitmask of Metal texture indices read by this shader (`sam`/`isam`/`ldib`/`atomic`).
    bool uses_hw_rt = false; ///< Emits A750 Cat6 `ray_intersection` (0x0e); runtime MUST emit `CP_SET_MARKER(SHADER_USES_RT)`
    uint32_t local_mem_bytes = 0u;
    /// Private memory every thread needs, and where (PrivateMemory); 0 when everything is in registers.
    /// In a buffer, the buffer holds a number of group slots: each group claims a free one at its start
    /// (a bitmap the runtime clears per command buffer) and frees it at its end, so a dispatch of any
    /// size runs at once (dispatch consts [2], [3]).
    uint32_t private_mem_bytes = 0u;
    bool private_mem_in_buffer = false;
    /// The kernel's own thread limit (`[[max_total_threads_per_threadgroup(N)]]`); 0 = none.
    uint32_t max_work_group_size = 0u;
    bool uses_mesh_consts = false;
    uint32_t mesh_const_vec4 = 0u; ///< Vec4 base in UBO #0: [verts_lo,hi,prims_lo,hi], [idx_lo,hi,indir_lo,hi], [payload_lo,hi,max_v,max_p]
    bool uses_tess_consts = false;
    uint32_t tess_const_vec4 = 0u; ///< Vec4 base in UBO #0: [patch_verts_lo,hi,patch_stride,patch_cp_count]
    bool uses_const_global_data = false;
    uint32_t const_global_ptr_vec4 = 0u; ///< Vec4 base in UBO #0: [const_global_va_lo,hi,0,0]
    std::vector<uint8_t> const_global_data; ///< Static read-only constant-global payload uploaded to BO
    bool has_early_preamble = false;
    uint32_t tex_count = 0;
    uint32_t sampler_count = 0;
    uint32_t const_dwords_needed = 0;
    uint32_t literal_const_base_dword = 0; ///< Dword offset in UBO 0 where `literal_consts` begin.
    std::vector<uint32_t> literal_consts;  ///< Deduplicated 32-bit literal constants for Cat2 `cN.c`.
    uint8_t fb_fetch_mask = 0; ///< Bitmask of color attachments read via `[[color(N)]]` (`Op::ColorFetch`).
    std::array<uint8_t, 8> fb_fetch_tex_slot = {0xffu, 0xffu, 0xffu, 0xffu,
                                                0xffu, 0xffu, 0xffu, 0xffu};
    bool uses_cs_local_id = false;
    uint8_t cs_local_id_reg_id = 0xfcu;
    bool uses_cs_workgroup_id = false;
    uint8_t cs_workgroup_id_reg_id = 0xfcu;
    bool uses_cs_dispatch_consts = false;
    uint32_t cs_dispatch_const_vec4 = 0u; ///< Vec4 base in CS UBO: [local_xyz,0], [groups_xyz,0].
    bool uses_local_mem = false;
    bool uses_barrier = false;
    bool has_global_store = false;
    bool uses_imageblock = false;
    uint32_t imageblock_bytes_per_sample = 0u;
    uint8_t tile_color_read_mask = 0u;
    uint8_t tile_color_write_mask = 0u;
    bool is_pixel_independent_tile = false;
    bool uses_rog_attachment = false;
    bool uses_rog_buffer = false;
    bool uses_tile_consts = false;
    uint32_t tile_const_vec4 = 0u; ///< Vec4 base in UBO #0: [bin_x0,y0,w,h], [ib_va_lo,hi,stride,samples], [rog_lo,hi,grid_x,grid_y]
    uint32_t uav_count = 0u;
    bool has_unlowered_intrinsic = false;
    /// Names behind `has_unlowered_intrinsic` (see SnapFunction::unlowered_callees). Not serialized
    /// to the disk cache: shaders with unlowered calls are never cached.
    std::vector<std::string> unlowered_callees;
    CodegenStats stats{};

    [[nodiscard]] std::string disassembly() const;
};

/// Compiles `SnapFunction` natively to Adreno 750 (`a7xx_gen3`) `ir3` machine code.
class Ir3Codegen {
public:
    static bool compile(SnapFunction fn,
                        CompiledShader* out_shader,
                        std::string* out_error = nullptr);
    /// One pass of compile()'s fallback tiers with the function's colouring order as given.
    static bool compile_tiers(SnapFunction fn,
                              CompiledShader* out_shader,
                              std::string* out_error = nullptr);

    /// Direct entry point for post-RA IR3 basic-block scheduler hazard unit tests.
    static void schedule_basic_blocks_for_test(std::vector<ir3::Insn>& code);

    /// Direct entry point for post-schedule IR3 `(rptN)` ALU vectorization unit tests.
    static void vectorize_alu_rpt_for_test(std::vector<ir3::Insn>& code);

    /// Runs only the SnapIR full-unroll pass (`compile()` runs it first); for IR-level
    /// equivalence checks of the transformation.
    static void unroll_loops_for_test(SnapFunction& fn);
    static bool spill_for_test(SnapFunction& fn, uint32_t target);
    /// Runs only the group-slot lowering of private memory in a device buffer (compile() runs it
    /// at the start of code generation).
    static void private_slots_for_test(SnapFunction& fn);

    /// Runs only the SnapIR constant-branch folding pass (first pass of `compile()`).
    static void fold_const_branches_for_test(SnapFunction& fn);

    /// Runs only the SnapIR cross-block LICM pass (hoists loop-invariant pure ops to preheader).
    static void licm_for_test(SnapFunction& fn);

    /// Runs only the SnapIR PtrAddImm folding + Dominator-Tree CSE pass.
    static void fold_ptr_add_imm_for_test(SnapFunction& fn);
};

} // namespace snapmetal::compiler
