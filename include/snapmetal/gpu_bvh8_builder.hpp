#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "snapmetal/apple8_engines.hpp"

namespace snapmetal::runtime {
class SnapDevice;
class SnapCommandBuffer;
struct SnapBuffer;
struct SnapComputePipeline;
struct SnapAccelerationStructure;
} // namespace snapmetal::runtime

namespace snapmetal::apple8 {

/// Bottom-up 8-wide quantized HW BVH8 level layout produced by `GpuBvh8Builder`.
///
/// Layout inside the 64-byte `HwBvh8RawNode` array (`hw_bvh_off`):
///   - Node `0`: root internal node (or single empty internal node when `prim_count == 0`).
///   - Higher levels occupy contiguous ranges immediately below their parent level,
///     so each internal node's `id` points to its first contiguous child (`id .. id+cnt-1`).
///   - Leaf nodes sit contiguously at `[leaf_base_node .. leaf_base_node + prim_count - 1]`.
struct GpuBvh8LevelPlan {
    static constexpr uint32_t kMaxLevels = 8u;
    uint32_t prim_count = 0u;
    uint32_t level_count = 0u; ///< Number of internal node levels (`>= 1` when `prim_count > 0`)
    uint32_t level_offsets[kMaxLevels]{}; ///< Bottom-up: `[0]` = lowest internal level, `[level_count-1]` = root (`0`)
    uint32_t level_counts[kMaxLevels]{};  ///< Node count at each internal level
    uint32_t leaf_base_node = 0u;         ///< Index of first `HwBvh8LeafNode`
    uint32_t total_hw_nodes = 0u;         ///< Total 64-byte nodes (`leaf_base_node + prim_count`)
    uint64_t hw_bvh_byte_offset = 128ull; ///< Byte offset from `AccelStructHeader` base (64B aligned)
    uint64_t hw_instances_byte_offset = 0ull; ///< TLAS only: byte offset of `HwBvh8InstanceDesc[]`
    uint64_t total_bytes = 128ull;

    [[nodiscard]] bool valid() const noexcept {
        return prim_count > 0u && level_count >= 1u && total_hw_nodes > prim_count;
    }
};

/// Scratch buffer byte layout for pure-GPU BVH8 build / refit passes.
struct GpuBvh8ScratchLayout {
    uint32_t sort_count = 0u;          ///< Next power of 2 >= prim_count (0 when prim_count <= 8)
    uint64_t staging_leaves_off = 0u;  ///< `prim_count * 64B` unsorted `HwBvh8LeafNode`
    uint64_t aabb_a_off = 0u;          ///< `max(prim_count, total_hw_nodes) * 32B` (`bmin[3],pad,bmax[3],pad`)
    uint64_t aabb_b_off = 0u;          ///< Ping-pong buffer for reduction / scatter
    uint64_t aabb_red_off = 0u;        ///< Dedicated reduction ping-pong buffer (keeps aabb_a intact)
    uint64_t morton_off = 0u;          ///< `sort_count * 8B` (`{morton_code, prim_idx}`)
    uint64_t tlas_inst_off = 0u;       ///< TLAS only: staged `HwBvh8InstanceDesc[]` (`prim_count * 128B`)
    uint64_t total_scratch_bytes = 0u;
};

/// Quantized 8-wide AABB packing shared between the GPU compute kernel and host reference oracle.
void gpu_bvh8_quantize_internal_node(HwBvh8InternalNode* out,
                                     uint32_t first_child_id,
                                     const float child_bmin[8][3],
                                     const float child_bmax[8][3],
                                     uint32_t child_count,
                                     bool is_tlas) noexcept;

/// Pure-GPU Compute BVH8 Builder / Refitter / Compactor (Stage 4b).
///
/// Compiles 10 tiny native compute shaders through SnapMetal's own `SnapIR -> Ir3Codegen`
/// pipeline (zero external compilers, zero atomics, zero dynamic loops, `< 32` vec4 GPRs):
///   - `bvh8_emit_tri_leaves_cs`
///   - `bvh8_emit_aabb_leaves_cs`
///   - `bvh8_emit_tlas_leaves_cs`
///   - `bvh8_bounds_reduce_cs`
///   - `bvh8_morton_cs`
///   - `bvh8_bitonic_step_cs`
///   - `bvh8_scatter_leaves_cs`
///   - `bvh8_build_level_cs`
///   - `bvh8_write_header_cs`
///   - `bvh8_copy_compact_cs`
///
/// Toggle: `SNAPMETAL_GPU_BVH_BUILD=1` (default) / `0` (CPU `RaytracingAccelStructEngine` fallback).
class GpuBvh8Builder {
public:
    static constexpr uint32_t kMaxGpuPrims = 65536u;

    GpuBvh8Builder() = default;
    ~GpuBvh8Builder() = default;

    /// Checks `SNAPMETAL_GPU_BVH_BUILD` (default true; `"0"` disables GPU builder).
    [[nodiscard]] static bool is_enabled() noexcept;

    /// Computes exact bottom-up 8-wide node layout for `prim_count` primitives/instances.
    [[nodiscard]] static GpuBvh8LevelPlan plan_levels(uint32_t prim_count,
                                                       bool is_tlas = false) noexcept;

    /// Computes exact scratch buffer layout for `prim_count` primitives/instances.
    [[nodiscard]] static GpuBvh8ScratchLayout plan_scratch(uint32_t prim_count,
                                                         bool is_tlas = false) noexcept;

    /// Host reference execution of the exact same Morton + bottom-up quantized BVH8 build
    /// algorithm used by the GPU compute kernels (for bit-exact unit test verification).
    static bool build_blas_host_reference_for_test(const BlasBuildDesc& desc,
                                                   void* dst_cpu,
                                                   uint64_t dst_gpu_va,
                                                   uint64_t dst_capacity_bytes);

    static bool build_tlas_host_reference_for_test(const TlasBuildDesc& desc,
                                                   void* dst_cpu,
                                                   uint64_t dst_gpu_va,
                                                   uint64_t dst_capacity_bytes);

    /// Returns the `StoreGlobal` byte offsets emitted by `make_build_level_cs()`.
    [[nodiscard]] static std::vector<int32_t> build_level_store_offsets_for_test();

    /// Lazily compiles all GPU BVH8 compute pipelines through `Ir3Codegen`.
    bool ensure_compiled(runtime::SnapDevice* dev, std::string* out_err = nullptr);

    /// Returns number of compiled compute kernels (`10` once compiled).
    [[nodiscard]] uint32_t compiled_kernel_count() const noexcept;

    /// Returns maximum full-vec4 GPR count across all compiled BVH8 compute kernels.
    [[nodiscard]] uint32_t max_full_vec4_regs() const noexcept;

    /// Checks whether `desc` can be built directly on GPU (all inputs have GPU VAs, supported
    /// geometry formats, `1 <= prim_count <= kMaxGpuPrims`).
    [[nodiscard]] static bool can_build_blas_on_gpu(const runtime::SnapDevice* dev,
                                                    const BlasBuildDesc& desc,
                                                    uint32_t* out_prim_count = nullptr) noexcept;

    [[nodiscard]] static bool can_build_tlas_on_gpu(const runtime::SnapDevice* dev,
                                                    const TlasBuildDesc& desc,
                                                    uint32_t* out_prim_count = nullptr) noexcept;

    /// Encodes pure-GPU BLAS BVH8 build into `cb` (saves/restores active compute/AS state).
    bool encode_build_blas(runtime::SnapDevice* dev,
                           runtime::SnapCommandBuffer* cb,
                           const std::shared_ptr<runtime::SnapAccelerationStructure>& dst_as,
                           const BlasBuildDesc& desc,
                           const std::shared_ptr<runtime::SnapBuffer>& scratch_buf,
                           uint64_t scratch_offset);

    /// Encodes pure-GPU BLAS BVH8 refit (preserves tree topology, refreshes leaf nodes & bounds).
    bool encode_refit_blas(runtime::SnapDevice* dev,
                           runtime::SnapCommandBuffer* cb,
                           const std::shared_ptr<runtime::SnapAccelerationStructure>& src_as,
                           const std::shared_ptr<runtime::SnapAccelerationStructure>& dst_as,
                           const BlasBuildDesc& desc,
                           const std::shared_ptr<runtime::SnapBuffer>& scratch_buf,
                           uint64_t scratch_offset);

    /// Encodes pure-GPU TLAS BVH8 build into `cb`.
    bool encode_build_tlas(runtime::SnapDevice* dev,
                           runtime::SnapCommandBuffer* cb,
                           const std::shared_ptr<runtime::SnapAccelerationStructure>& dst_as,
                           const TlasBuildDesc& desc,
                           const std::shared_ptr<runtime::SnapBuffer>& scratch_buf,
                           uint64_t scratch_offset);

    /// Encodes pure-GPU copy & VA rebase (`src_as -> dst_as`) into `cb`.
    bool encode_copy_compact(runtime::SnapDevice* dev,
                             runtime::SnapCommandBuffer* cb,
                             const std::shared_ptr<runtime::SnapAccelerationStructure>& src_as,
                             const std::shared_ptr<runtime::SnapAccelerationStructure>& dst_as);

private:
    bool compiled_ = false;
    uint32_t max_regs_ = 0u;
    std::shared_ptr<runtime::SnapComputePipeline> emit_tri_leaves_;
    std::shared_ptr<runtime::SnapComputePipeline> emit_aabb_leaves_;
    std::shared_ptr<runtime::SnapComputePipeline> emit_tlas_leaves_;
    std::shared_ptr<runtime::SnapComputePipeline> bounds_reduce_;
    std::shared_ptr<runtime::SnapComputePipeline> morton_;
    std::shared_ptr<runtime::SnapComputePipeline> bitonic_step_;
    std::shared_ptr<runtime::SnapComputePipeline> scatter_leaves_;
    std::shared_ptr<runtime::SnapComputePipeline> build_level_;
    std::shared_ptr<runtime::SnapComputePipeline> write_header_;
    std::shared_ptr<runtime::SnapComputePipeline> copy_compact_;
};

} // namespace snapmetal::apple8
