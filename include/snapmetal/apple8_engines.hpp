#pragma once

#include "snapmetal/gmem_planner.hpp"
#include "snapmetal/metallib_reader.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace snapmetal::apple8 {

/// Deterministic FNV-1a 32-bit function handle ID shared between ObjC++ handles,
/// linked AIR compilation (`BitcodeAirReader`), and GPU VFT/IFT tables.
/// Reserves `0` (null) and `0xfffffff0..0xffffffff` (opaque primitive sentinels).
[[nodiscard]] inline uint32_t function_handle_id(std::string_view name) noexcept {
    if (name.empty()) return 0u;
    uint32_t h = 2166136261u;
    for (unsigned char c : name) {
        h ^= static_cast<uint32_t>(c);
        h *= 16777619u;
    }
    if (h == 0u || h >= 0xfffffff0u) h = (h & 0x0fffffffu) | 1u;
    return h;
}

// ============================================================================
// Common Apple5-Apple8 / Metal 3 Utility Helpers
// ============================================================================

struct Size3D {
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t depth = 1;
};

struct Origin3D {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t z = 0;
};

struct Region3D {
    Origin3D origin{};
    Size3D size{};
};

struct SizeAndAlign {
    uint64_t size = 0;
    uint64_t align = 1;
};

/// Pure C++20 IEEE 754 binary16 (FP16) <-> binary32 (FP32) conversion helpers.
[[nodiscard]] float half_to_float(uint16_t h) noexcept;
[[nodiscard]] uint16_t float_to_half(float f) noexcept;

/// Pure C++20 FIPS 180-4 SHA-256 hash helper for binary archives and shader keys.
[[nodiscard]] std::array<uint8_t, 32> sha256(const void* data, size_t size) noexcept;
[[nodiscard]] std::array<uint8_t, 32> sha256_string(const std::string& s) noexcept;

// ============================================================================
// 1. BindlessDescriptorHeap (Metal 3 Argument Buffer Tier 2 + MTLResourceID)
// ============================================================================

inline constexpr uint32_t kBindlessSlotBytes = 64u;
inline constexpr uint32_t kBindlessSlotDwords = 16u;
inline constexpr uint32_t kBindlessDescSizeCode = 3u; // A750 SP_{GFX,CS}_BINDLESS_BASE DESC_SIZE=3 (64B/slot)
inline constexpr uint32_t kDefaultBindlessSlots = 16384u; // 1 MiB descriptor table

/// Resource tag packed in the high 32 bits of an 8-byte `MTLResourceID`.
enum class ResourceTag : uint32_t {
    Null = 0,
    Texture = 1,
    Sampler = 2,
    Ubo = 3,
    Buffer = 4,
    RenderPipeline = 5,
    ComputePipeline = 6,
    IndirectCommandBuffer = 7,
    VisibleFunctionTable = 8,
    IntersectionFunctionTable = 9,
    AccelerationStructure = 10,
};

/// 8-byte `MTLResourceID` / `gpuResourceID` layout stored inside Argument Buffers.
struct GpuResourceId {
    uint32_t slot_id = 0; ///< 1-based bindless slot index (0 = null)
    uint32_t tag = 0;     ///< `ResourceTag` discriminator
};
static_assert(sizeof(GpuResourceId) == 8u, "GpuResourceId must be 8 bytes");

[[nodiscard]] inline constexpr uint64_t make_resource_id(uint32_t slot_id,
                                                         ResourceTag tag) noexcept {
    return static_cast<uint64_t>(slot_id) |
           (static_cast<uint64_t>(static_cast<uint32_t>(tag)) << 32u);
}

[[nodiscard]] inline constexpr uint32_t resource_id_slot(uint64_t rid) noexcept {
    return static_cast<uint32_t>(rid & 0xffffffffull);
}

[[nodiscard]] inline constexpr ResourceTag resource_id_tag(uint64_t rid) noexcept {
    return static_cast<ResourceTag>(static_cast<uint32_t>(rid >> 32u));
}

/// Encodes `SP_{GFX,CS}_BINDLESS_BASE[0]` register value (`(gpu_va & ~0x3f) | DESC_SIZE`).
[[nodiscard]] inline constexpr uint64_t encode_bindless_base_reg(uint64_t base_gpu_va) noexcept {
    return (base_gpu_va & ~0x3full) | static_cast<uint64_t>(kBindlessDescSizeCode);
}

/// Exact Apple `MTLDataType` numeric values for Argument Buffer ABI layout.
enum class MetalDataType : uint32_t {
    None = 0,
    Struct = 1,
    Array = 2,
    Float = 3,
    Float2 = 4,
    Float3 = 5,
    Float4 = 6,
    Float2x2 = 7,
    Float2x3 = 8,
    Float2x4 = 9,
    Float3x2 = 10,
    Float3x3 = 11,
    Float3x4 = 12,
    Float4x2 = 13,
    Float4x3 = 14,
    Float4x4 = 15,
    Half = 16,
    Half2 = 17,
    Half3 = 18,
    Half4 = 19,
    Half2x2 = 20,
    Half2x3 = 21,
    Half2x4 = 22,
    Half3x2 = 23,
    Half3x3 = 24,
    Half3x4 = 25,
    Half4x2 = 26,
    Half4x3 = 27,
    Half4x4 = 28,
    Int = 29,
    Int2 = 30,
    Int3 = 31,
    Int4 = 32,
    UInt = 33,
    UInt2 = 34,
    UInt3 = 35,
    UInt4 = 36,
    Short = 37,
    Short2 = 38,
    Short3 = 39,
    Short4 = 40,
    UShort = 41,
    UShort2 = 42,
    UShort3 = 43,
    UShort4 = 44,
    Char = 45,
    Char2 = 46,
    Char3 = 47,
    Char4 = 48,
    UChar = 49,
    UChar2 = 50,
    UChar3 = 51,
    UChar4 = 52,
    Bool = 53,
    Bool2 = 54,
    Bool3 = 55,
    Bool4 = 56,
    Texture = 58,
    Sampler = 59,
    Pointer = 60,
    R8Unorm = 62,
    R8Snorm = 63,
    R16Unorm = 64,
    R16Snorm = 65,
    RG8Unorm = 66,
    RG8Snorm = 67,
    RG16Unorm = 68,
    RG16Snorm = 69,
    RGBA8Unorm = 70,
    RGBA8Unorm_sRGB = 71,
    RGBA8Snorm = 72,
    RGBA16Unorm = 73,
    RGBA16Snorm = 74,
    RGB10A2Unorm = 75,
    RG11B10Float = 76,
    RGB9E5Float = 77,
    RenderPipeline = 78,
    ComputePipeline = 79,
    IndirectCommandBuffer = 80,
    Long = 81,
    Long2 = 82,
    Long3 = 83,
    Long4 = 84,
    ULong = 85,
    ULong2 = 86,
    ULong3 = 87,
    ULong4 = 88,
    VisibleFunctionTable = 115,
    IntersectionFunctionTable = 116,
    PrimitiveAccelerationStructure = 117,
    InstanceAccelerationStructure = 118,
    BFloat = 121,
    BFloat2 = 122,
    BFloat3 = 123,
    BFloat4 = 124,
    DepthStencilState = 139,
};

/// Returns Apple MSL Tier-2 Argument Buffer `{size, alignment}` for a `MetalDataType`.
[[nodiscard]] SizeAndAlign metal_data_type_size_and_align(MetalDataType type) noexcept;

/// Input field descriptor mirroring `MTLArgumentDescriptor`.
struct ArgumentFieldDesc {
    uint32_t index = 0;                       ///< `MTLArgumentDescriptor.index`
    MetalDataType data_type = MetalDataType::None;
    uint32_t array_length = 0;                ///< 0 = non-array (1 element); >= 1 = array of N slots
    uint32_t constant_block_alignment = 0;    ///< Optional explicit alignment override (0 = ABI default)
    uint32_t texture_type = 2;                ///< `MTLTextureType` metadata
    uint32_t access = 0;                      ///< `MTLBindingAccess` (0=ReadOnly, 1=ReadWrite, 2=WriteOnly)
    uint64_t explicit_byte_offset = UINT64_MAX; ///< Optional exact AIR struct byte offset override
    uint32_t explicit_element_size = 0;       ///< Optional exact AIR element byte size override
    uint32_t explicit_element_stride = 0;     ///< Optional exact AIR array element stride override
};

/// Resolved Argument Buffer field entry after Apple ABI struct packing.
struct ArgumentFieldLayout {
    uint32_t index = 0;
    uint32_t count = 1;           ///< `max(1, array_length)`
    MetalDataType data_type = MetalDataType::None;
    uint64_t byte_offset = 0;
    uint64_t element_size = 0;
    uint64_t element_stride = 0;  ///< `align_up(element_size, alignment)`
    uint64_t alignment = 1;
};

/// Computes Apple-ABI-aligned Argument Buffer Tier 2 struct layout and encodes fields directly
/// into an Argument Buffer's CPU pointer.
class ArgumentBufferLayout {
public:
    bool build(const std::vector<ArgumentFieldDesc>& descriptors);

    [[nodiscard]] uint64_t encoded_length() const noexcept { return encoded_length_; }
    [[nodiscard]] uint64_t alignment() const noexcept { return alignment_; }
    [[nodiscard]] const std::vector<ArgumentFieldLayout>& fields() const noexcept { return fields_; }

    /// Resolves `index` (including elements inside an array descriptor) to its byte offset and size.
    bool resolve_index(uint32_t index,
                       uint64_t* out_offset,
                       uint64_t* out_size = nullptr,
                       MetalDataType* out_type = nullptr) const noexcept;

    /// Generic field encoder writing raw payload bytes into `arg_buf_cpu + offset(index)`.
    bool encode_argument_field(void* arg_buf_cpu,
                               size_t arg_buf_bytes,
                               uint32_t index,
                               const void* payload,
                               size_t payload_bytes) const noexcept;

    /// Encodes a Buffer GPUVA (`base_gpu_va + offset`) at `index`.
    bool encode_buffer(void* arg_buf_cpu,
                       size_t arg_buf_bytes,
                       uint32_t index,
                       uint64_t gpu_va_plus_offset) const noexcept;

    /// Encodes an 8-byte `MTLResourceID` (`{slot_id, tag}`) at `index`.
    bool encode_resource_id(void* arg_buf_cpu,
                            size_t arg_buf_bytes,
                            uint32_t index,
                            uint32_t slot_id,
                            ResourceTag tag) const noexcept;

    /// Encodes a pre-packed 64-bit `MTLResourceID` at `index`.
    bool encode_resource_id(void* arg_buf_cpu,
                            size_t arg_buf_bytes,
                            uint32_t index,
                            uint64_t raw_resource_id) const noexcept;

    /// Returns writable pointer for inline constant data (`-[MTLArgumentEncoder constantDataAtIndex:]`).
    [[nodiscard]] void* constant_data_ptr(void* arg_buf_cpu,
                                          size_t arg_buf_bytes,
                                          uint32_t index) const noexcept;

private:
    std::vector<ArgumentFieldLayout> fields_;
    uint64_t encoded_length_ = 0;
    uint64_t alignment_ = 1;
};

/// Device-wide 64B-slot bindless descriptor table for A750 `SP_{GFX,CS}_BINDLESS_BASE[0]`.
/// Thread-safe slot allocator with free-list recycling and dirty-range tracking.
class BindlessDescriptorHeap {
public:
    struct DirtyRange {
        uint64_t offset = 0;
        uint64_t size = 0;
        [[nodiscard]] bool empty() const noexcept { return size == 0u; }
    };

    explicit BindlessDescriptorHeap(uint32_t slot_capacity = kDefaultBindlessSlots);

    /// Attaches a CPU-mapped GPU backing BO (64-byte aligned, `slot_capacity * 64` bytes).
    /// Any descriptors previously written while unattached are migrated into `cpu_ptr`.
    void attach_backing(void* cpu_ptr, uint64_t gpu_va, uint32_t slot_capacity = 0u);

    /// Allocates a 1-based slot ID (`0` reserved as null `MTLResourceID`). Returns `0` if full.
    [[nodiscard]] uint32_t allocate_slot();

    /// Frees a previously allocated slot, zeroes its 64B descriptor, and recycles it.
    bool free_slot(uint32_t slot);

    /// Writes a 64B `A6XX_TEX_MEMOBJ` texture/UAV descriptor into `slot`.
    bool write_texture_descriptor(uint32_t slot, const uint32_t dwords[16]);

    /// Writes a 16B `A6XX_TEX_SAMP` sampler descriptor zero-padded to 64B into `slot`.
    bool write_sampler_descriptor(uint32_t slot, const uint32_t dwords[4]);

    /// Writes an 8B `A6XX_UBO` descriptor (`[BASE_LO, (BASE_HI & 0x1ffff) | (VEC4S << 17)]`)
    /// zero-padded to 64B into `slot`.
    bool write_ubo_descriptor(uint32_t slot, uint64_t gpu_va, uint32_t vec4_count);

    /// Writes up to 64 raw bytes (zero-padded to 64B) into `slot`.
    bool write_raw_descriptor(uint32_t slot, const void* bytes, size_t byte_count);

    /// Reads back the 64B descriptor currently stored at `slot`.
    bool read_descriptor(uint32_t slot, uint32_t out_dwords[16]) const;

    /// Returns and clears the dirty byte range needing CPU cache clean / UCHE invalidation.
    [[nodiscard]] DirtyRange consume_dirty_range();
    [[nodiscard]] DirtyRange peek_dirty_range() const;

    [[nodiscard]] uint64_t base_gpu_va() const noexcept;
    [[nodiscard]] uint64_t encoded_bindless_base_reg() const noexcept;
    [[nodiscard]] uint32_t capacity() const noexcept;
    [[nodiscard]] uint32_t allocated_count() const noexcept;
    [[nodiscard]] bool is_slot_allocated(uint32_t slot) const noexcept;

private:
    uint8_t* slot_ptr_locked(uint32_t slot) noexcept;
    const uint8_t* slot_ptr_locked(uint32_t slot) const noexcept;
    void mark_slot_dirty_locked(uint32_t slot) noexcept;

    mutable std::mutex mu_;
    uint32_t capacity_ = kDefaultBindlessSlots;
    uint32_t next_fresh_slot_ = 1u;
    uint32_t allocated_count_ = 0u;
    std::vector<uint32_t> free_list_;
    std::vector<uint8_t> in_use_;
    std::vector<uint8_t> shadow_storage_;
    uint8_t* backing_cpu_ = nullptr;
    uint64_t backing_gpu_va_ = 0u;
    uint64_t dirty_min_ = UINT64_MAX;
    uint64_t dirty_max_ = 0u;
};

// ============================================================================
// 2. IndirectCommandBufferEngine (MTLIndirectCommandBuffer — Render + Compute)
// ============================================================================

inline constexpr uint32_t kIcbMaxBufferBindings = 31u;
inline constexpr uint32_t kIcbGpuInlineRenderBuffers = 24u;
inline constexpr uint32_t kIcbSlotStrideBytes = 512u;

/// Bitmask matching `MTLIndirectCommandType`.
enum IndirectCommandTypeBits : uint32_t {
    kIcbCmdNone = 0u,
    kIcbCmdDraw = 1u << 0,
    kIcbCmdDrawIndexed = 1u << 1,
    kIcbCmdDrawPatches = 1u << 2,
    kIcbCmdDrawIndexedPatches = 1u << 3,
    kIcbCmdConcurrentDispatch = 1u << 4,
    kIcbCmdConcurrentDispatchThreads = 1u << 5,
    kIcbCmdDrawMeshThreadgroups = 1u << 6,
    kIcbCmdDrawMeshThreads = 1u << 7,
};

enum IcbSlotFlags : uint32_t {
    kIcbFlagNone = 0u,
    kIcbFlagHasPipeline = 1u << 0,
    kIcbFlagBarrier = 1u << 1,
    kIcbFlagHasStageInRegion = 1u << 2,
    kIcbFlagIsCompute = 1u << 3,
    kIcbFlagCpuMirrored = 1u << 4,
};

struct IndirectCommandBufferDesc {
    uint32_t command_types = 0u;
    bool inherit_buffers = true;
    bool inherit_pipeline_state = true;
    uint32_t max_vertex_buffer_bind_count = 0u;
    uint32_t max_fragment_buffer_bind_count = 0u;
    uint32_t max_kernel_buffer_bind_count = 0u;
    uint32_t max_object_buffer_bind_count = 0u;
    uint32_t max_mesh_buffer_bind_count = 0u;
    uint32_t max_command_count = 0u;
    bool support_raytracing = false;
    bool support_dynamic_attribute_stride = false;
};

struct IndirectBufferBinding {
    uint64_t gpu_va = 0u;
    uint64_t offset = 0u;
    uint32_t stride = 0u;
    bool bound = false;

    [[nodiscard]] uint64_t effective_va() const noexcept { return gpu_va + offset; }
};

/// Exact recorded Render ICB slot (supports up to 31 vertex + 31 fragment buffer bindings).
struct IndirectRenderCmd {
    uint32_t cmd_kind = kIcbCmdNone; ///< Draw, DrawIndexed, DrawPatches, DrawIndexedPatches, Mesh
    uint64_t pipeline_id = 0u;
    bool has_pipeline = false;

    uint32_t primitive_type = 3u;    ///< MTLPrimitiveType: 0=Point,1=Line,2=LineStrip,3=Tri,4=TriStrip
    uint32_t vertex_count = 0u;      ///< vertexCount / indexCount / patchCount
    uint32_t instance_count = 0u;
    uint32_t vertex_start = 0u;      ///< vertexStart / patchStart
    int32_t base_vertex = 0;
    uint32_t base_instance = 0u;

    uint64_t index_buffer_va = 0u;
    uint64_t index_buffer_offset = 0u;
    uint32_t index_type = 0u;        ///< 0 = Uint16, 1 = Uint32

    // Patch tessellation draw parameters
    uint32_t patch_control_point_count = 0u;
    uint64_t patch_index_buffer_va = 0u;
    uint64_t patch_index_buffer_offset = 0u;
    uint64_t control_point_index_buffer_va = 0u;
    uint64_t control_point_index_buffer_offset = 0u;
    uint64_t tess_factor_buffer_va = 0u;
    uint32_t tess_factor_offset = 0u;
    uint32_t tess_factor_stride = 0u;
    float tess_factor_scale = 1.0f;

    // Mesh shader indirect draw parameters (optional Metal 3 extension)
    uint32_t mesh_grid_x = 0u;
    uint32_t mesh_grid_y = 0u;
    uint32_t mesh_grid_z = 0u;
    uint32_t object_tg_x = 0u;
    uint32_t object_tg_y = 0u;
    uint32_t object_tg_z = 0u;
    uint32_t mesh_tg_x = 0u;
    uint32_t mesh_tg_y = 0u;
    uint32_t mesh_tg_z = 0u;

    // Per-command raster/depth state overrides recorded by MTLIndirectRenderCommand
    bool barrier = false;
    bool has_depth_stencil = false;
    std::shared_ptr<void> depth_stencil_pin{};
    bool has_depth_bias = false;
    float depth_bias = 0.0f;
    float depth_slope_scale = 0.0f;
    float depth_bias_clamp = 0.0f;
    bool has_depth_clip_mode = false;
    bool depth_clip_clamp = false;
    bool has_cull_mode = false;
    uint32_t cull_mode = 0u;         ///< MTLCullMode: 0=None, 1=Front, 2=Back
    bool has_front_facing = false;
    bool front_facing_cw = true;     ///< MTLWinding: 0=Clockwise, 1=CounterClockwise
    bool has_fill_mode = false;
    uint32_t fill_mode = 0u;         ///< MTLTriangleFillMode: 0=Fill, 1=Lines

    std::array<IndirectBufferBinding, kIcbMaxBufferBindings> vertex_buffers{};
    std::array<IndirectBufferBinding, kIcbMaxBufferBindings> fragment_buffers{};
    std::array<IndirectBufferBinding, kIcbMaxBufferBindings> object_buffers{};
    std::array<IndirectBufferBinding, kIcbMaxBufferBindings> mesh_buffers{};
    std::array<uint64_t, kIcbMaxBufferBindings> vertex_buffer_sizes{};
    std::array<uint64_t, kIcbMaxBufferBindings> fragment_buffer_sizes{};
    std::array<uint64_t, kIcbMaxBufferBindings> object_buffer_sizes{};
    std::array<uint64_t, kIcbMaxBufferBindings> mesh_buffer_sizes{};
    std::array<uint32_t, kIcbMaxBufferBindings> object_tg_mem_lengths{};
    std::array<std::shared_ptr<void>, kIcbMaxBufferBindings> vertex_buf_pins{};
    std::array<std::shared_ptr<void>, kIcbMaxBufferBindings> fragment_buf_pins{};
    std::array<std::shared_ptr<void>, kIcbMaxBufferBindings> object_buf_pins{};
    std::array<std::shared_ptr<void>, kIcbMaxBufferBindings> mesh_buf_pins{};
    std::shared_ptr<void> index_buf_pin{};
};

/// Exact recorded Compute ICB slot (supports up to 31 kernel buffers + 31 threadgroup mem lengths).
struct IndirectComputeCmd {
    uint32_t cmd_kind = kIcbCmdNone; ///< ConcurrentDispatch or ConcurrentDispatchThreads
    uint64_t pipeline_id = 0u;
    bool has_pipeline = false;
    bool barrier = false;

    uint32_t grid_x = 0u;
    uint32_t grid_y = 0u;
    uint32_t grid_z = 0u;
    uint32_t tg_x = 0u;
    uint32_t tg_y = 0u;
    uint32_t tg_z = 0u;

    bool has_stage_in_region = false;
    Region3D stage_in_region{};

    bool has_imageblock = false;
    uint32_t imageblock_width = 0u;
    uint32_t imageblock_height = 0u;

    std::array<uint32_t, kIcbMaxBufferBindings> threadgroup_mem_lengths{};
    std::array<IndirectBufferBinding, kIcbMaxBufferBindings> kernel_buffers{};
    std::array<uint64_t, kIcbMaxBufferBindings> kernel_buffer_sizes{};
    std::array<std::shared_ptr<void>, kIcbMaxBufferBindings> kernel_buf_pins{};
};

/// Binary 512-byte GPU-writable ICB slot ABI shared between CPU encoder, GPU shaders
/// (`air.set_*_{render,compute}_command`), and command replay.
struct alignas(64) GpuIcbSlot {
    struct RenderPayload {
        uint64_t vertex_buf_va[kIcbGpuInlineRenderBuffers];
        uint64_t fragment_buf_va[kIcbGpuInlineRenderBuffers];
    };
    struct ComputePayload {
        uint64_t kernel_buf_va[kIcbMaxBufferBindings];
        uint32_t tg_mem_lengths[kIcbMaxBufferBindings];
        uint32_t pad[3];
    };
    union Payload {
        RenderPayload render;
        ComputePayload compute;
        uint8_t raw[384];
    };

    // Bytes 0..63: Common Header (64 bytes)
    uint32_t cmd_kind = 0u;
    uint32_t flags = 0u;
    uint64_t pipeline_id = 0u;
    uint32_t arg0 = 0u;             ///< Render: primitive_type; Compute: grid_x
    uint32_t arg1 = 0u;             ///< Render: vertex/index/patch_count; Compute: grid_y
    uint32_t arg2 = 0u;             ///< Render: instance_count; Compute: grid_z
    uint32_t arg3 = 0u;             ///< Render: vertex_start/patch_start; Compute: tg_x
    uint32_t arg4 = 0u;             ///< Render: base_instance; Compute: tg_y
    uint32_t arg5 = 0u;             ///< Render: base_vertex (i32 bits); Compute: tg_z
    uint64_t primary_va = 0u;       ///< Render: index_buffer_va + offset (or patch_index_va)
    uint64_t secondary_va = 0u;     ///< Render: control_point_index_va + offset
    uint32_t aux0 = 0u;             ///< Render: index_type | (patch_cp_count << 8)
    uint32_t aux1 = 0u;             ///< Render: tess_factor_stride

    // Bytes 64..127: Extended Metadata (64 bytes)
    uint32_t buf_mask_a = 0u;       ///< Render: vertex_buf_mask; Compute: kernel_buf_mask
    uint32_t buf_mask_b = 0u;       ///< Render: fragment_buf_mask; Compute: tg_mem_mask
    uint64_t tess_factor_va = 0u;   ///< Render: tess_factor_buffer_va + offset
    float tess_factor_scale = 1.0f;
    uint32_t stage_in_origin[3] = {0u, 0u, 0u};
    uint32_t stage_in_size[3] = {0u, 0u, 0u};
    uint32_t ext_mesh[5] = {0u, 0u, 0u, 0u, 0u};

    // Bytes 128..511: Payload Union (384 bytes)
    Payload payload{};
};
static_assert(sizeof(GpuIcbSlot) == kIcbSlotStrideBytes,
              "GpuIcbSlot must be exactly 512 bytes");
static_assert(offsetof(GpuIcbSlot, cmd_kind) == 0u, "GpuIcbSlot::cmd_kind must sit at offset 0");
static_assert(offsetof(GpuIcbSlot, flags) == 4u, "GpuIcbSlot::flags must sit at offset 4");
static_assert(offsetof(GpuIcbSlot, pipeline_id) == 8u, "GpuIcbSlot::pipeline_id must sit at offset 8");
static_assert(offsetof(GpuIcbSlot, arg0) == 16u, "GpuIcbSlot::arg0 must sit at offset 16");
static_assert(offsetof(GpuIcbSlot, arg1) == 20u, "GpuIcbSlot::arg1 must sit at offset 20");
static_assert(offsetof(GpuIcbSlot, arg2) == 24u, "GpuIcbSlot::arg2 must sit at offset 24");
static_assert(offsetof(GpuIcbSlot, arg3) == 28u, "GpuIcbSlot::arg3 must sit at offset 28");
static_assert(offsetof(GpuIcbSlot, arg4) == 32u, "GpuIcbSlot::arg4 must sit at offset 32");
static_assert(offsetof(GpuIcbSlot, arg5) == 36u, "GpuIcbSlot::arg5 must sit at offset 36");
static_assert(offsetof(GpuIcbSlot, primary_va) == 40u, "GpuIcbSlot::primary_va must sit at offset 40");
static_assert(offsetof(GpuIcbSlot, buf_mask_a) == 64u, "GpuIcbSlot::buf_mask_a must sit at offset 64");
static_assert(offsetof(GpuIcbSlot, buf_mask_b) == 68u, "GpuIcbSlot::buf_mask_b must sit at offset 68");
static_assert(offsetof(GpuIcbSlot, payload) == 128u, "GpuIcbSlot::payload must sit at offset 128");
static_assert(offsetof(GpuIcbSlot::Payload, render) == 0u,
              "GpuIcbSlot::Payload::render must sit at offset 0");
static_assert(offsetof(GpuIcbSlot::Payload, compute) == 0u,
              "GpuIcbSlot::Payload::compute must sit at offset 0");
static_assert(offsetof(GpuIcbSlot, payload) + offsetof(GpuIcbSlot::RenderPayload, vertex_buf_va) == 128u,
              "GpuIcbSlot::payload.render.vertex_buf_va must sit at offset 128");
static_assert(offsetof(GpuIcbSlot, payload) + offsetof(GpuIcbSlot::RenderPayload, fragment_buf_va) == 320u,
              "GpuIcbSlot::payload.render.fragment_buf_va must sit at offset 320");
static_assert(offsetof(GpuIcbSlot, payload) + offsetof(GpuIcbSlot::ComputePayload, kernel_buf_va) == 128u,
              "GpuIcbSlot::payload.compute.kernel_buf_va must sit at offset 128");
static_assert(offsetof(GpuIcbSlot, payload) + offsetof(GpuIcbSlot::ComputePayload, tg_mem_lengths) == 376u,
              "GpuIcbSlot::payload.compute.tg_mem_lengths must sit at offset 376");

/// Backing store and CPU/GPU serializer for `MTLIndirectCommandBuffer`.
class IndirectCommandBufferStore {
public:
    explicit IndirectCommandBufferStore(const IndirectCommandBufferDesc& desc = {});

    void configure(const IndirectCommandBufferDesc& desc);

    /// Attaches a CPU-mapped GPU backing BO of at least `backing_bytes()` bytes.
    void attach_backing(void* cpu_ptr, uint64_t gpu_va);

    [[nodiscard]] const IndirectCommandBufferDesc& desc() const noexcept { return desc_; }
    [[nodiscard]] uint32_t max_command_count() const noexcept { return desc_.max_command_count; }
    [[nodiscard]] uint64_t backing_bytes() const noexcept {
        return static_cast<uint64_t>(desc_.max_command_count) * kIcbSlotStrideBytes;
    }
    [[nodiscard]] uint64_t gpu_va() const noexcept { return backing_gpu_va_; }
    [[nodiscard]] bool is_compute() const noexcept {
        return (desc_.command_types &
                (kIcbCmdConcurrentDispatch | kIcbCmdConcurrentDispatchThreads)) != 0u;
    }

    void reset_range(uint32_t start, uint32_t count);
    bool copy_range(const IndirectCommandBufferStore& src,
                    uint32_t src_start,
                    uint32_t dst_start,
                    uint32_t count);

    bool set_render_command(uint32_t index, const IndirectRenderCmd& cmd);
    bool set_compute_command(uint32_t index, const IndirectComputeCmd& cmd);

    /// Reads a render slot seamlessly whether encoded by CPU or written directly by a GPU shader.
    bool get_render_command(uint32_t index, IndirectRenderCmd* out_cmd) const;

    /// Reads a compute slot seamlessly whether encoded by CPU or written directly by a GPU shader.
    bool get_compute_command(uint32_t index, IndirectComputeCmd* out_cmd) const;

    /// Direct raw GPU slot access (for GPU shader emulation or verification tests).
    [[nodiscard]] GpuIcbSlot* gpu_slot_ptr(uint32_t index) noexcept;
    [[nodiscard]] const GpuIcbSlot* gpu_slot_ptr(uint32_t index) const noexcept;

    /// Packs a C++ command into a 512B binary GPU slot and unpacks back.
    static void encode_render_slot(const IndirectRenderCmd& cmd,
                                   GpuIcbSlot* out_slot,
                                   bool mark_cpu_mirrored = true) noexcept;
    static void decode_render_slot(const GpuIcbSlot& slot,
                                   IndirectRenderCmd* out_cmd) noexcept;
    static void encode_compute_slot(const IndirectComputeCmd& cmd,
                                    GpuIcbSlot* out_slot,
                                    bool mark_cpu_mirrored = true) noexcept;
    static void decode_compute_slot(const GpuIcbSlot& slot,
                                    IndirectComputeCmd* out_cmd) noexcept;

private:
    IndirectCommandBufferDesc desc_{};
    std::vector<IndirectRenderCmd> cpu_render_cmds_;
    std::vector<IndirectComputeCmd> cpu_compute_cmds_;
    std::vector<GpuIcbSlot> shadow_slots_;
    GpuIcbSlot* backing_slots_ = nullptr;
    uint64_t backing_gpu_va_ = 0u;
};

// ============================================================================
// 3. ComputeTessellationEngine (Full Metal drawPatches / drawIndexedPatches)
// ============================================================================

enum class PatchType : uint8_t {
    None = 0,
    Triangle = 1,
    Quad = 2,
};

enum class PartitionMode : uint8_t {
    Pow2 = 0,
    Integer = 1,
    FractionalOdd = 2,
    FractionalEven = 3,
};

enum class Winding : uint8_t {
    Clockwise = 0,
    CounterClockwise = 1,
};

enum class TessFactorStepFunction : uint8_t {
    Constant = 0,
    PerPatch = 1,
    PerInstance = 2,
    PerPatchAndPerInstance = 3,
};

/// Exact Metal `MTLQuadTessellationFactorsHalf` layout (12 bytes).
struct QuadTessFactorsHalf {
    uint16_t edge[4] = {0, 0, 0, 0};   ///< 0:u=0(left), 1:v=0(bottom), 2:u=1(right), 3:v=1(top)
    uint16_t inside[2] = {0, 0};       ///< 0:horizontal(u), 1:vertical(v)
};
static_assert(sizeof(QuadTessFactorsHalf) == 12u, "QuadTessFactorsHalf must be 12 bytes");

/// Exact Metal `MTLTriangleTessellationFactorsHalf` layout (8 bytes).
struct TriangleTessFactorsHalf {
    uint16_t edge[3] = {0, 0, 0};      ///< 0:u=0, 1:v=0, 2:w=0
    uint16_t inside = 0;
};
static_assert(sizeof(TriangleTessFactorsHalf) == 8u, "TriangleTessFactorsHalf must be 8 bytes");

/// Exact Metal `MTLDrawIndexedPrimitivesIndirectArguments` layout (20 bytes).
struct DrawIndexedIndirectArgs {
    uint32_t index_count = 0u;
    uint32_t instance_count = 0u;
    uint32_t index_start = 0u;
    int32_t base_vertex = 0;
    uint32_t base_instance = 0u;
};
static_assert(sizeof(DrawIndexedIndirectArgs) == 20u, "DrawIndexedIndirectArgs must be 20 bytes");

/// Post-tessellation domain vertex fetched by post-tessellation vertex shader (`[[patch_id]]`, `[[position_in_patch]]`).
struct alignas(16) TessellatedVertex {
    uint32_t patch_id = 0u;
    float u = 0.0f;
    float v = 0.0f;
    float w = 0.0f; ///< For Triangle: `1 - u - v`; for Quad: `0.0f`
};
static_assert(sizeof(TessellatedVertex) == 16u, "TessellatedVertex must be 16 bytes");

struct TessellationRequest {
    PatchType patch_type = PatchType::Quad;
    PartitionMode partition_mode = PartitionMode::Integer;
    Winding winding = Winding::CounterClockwise;
    TessFactorStepFunction factor_step_function = TessFactorStepFunction::Constant;

    uint32_t patch_start = 0u;
    uint32_t patch_count = 0u;
    uint32_t instance_count = 1u;
    uint32_t base_instance = 0u;
    uint32_t control_point_count = 4u;

    float max_tessellation_factor = 64.0f;
    float factor_scale = 1.0f;

    const void* factor_buffer_cpu = nullptr;
    size_t factor_buffer_bytes = 0u;
    size_t factor_buffer_offset = 0u;
    uint32_t factor_instance_stride = 0u; ///< Stride between instances in bytes (0 = tight)
    uint32_t factor_patch_stride = 0u;    ///< Stride between patches in bytes (0 = 12B quad / 8B tri)

    const void* patch_index_buffer_cpu = nullptr;
    size_t patch_index_buffer_bytes = 0u;
    size_t patch_index_buffer_offset = 0u;
    bool patch_index_is_uint32 = true;    ///< false = uint16, true = uint32
};

struct TessellationResult {
    std::vector<TessellatedVertex> vertices;
    std::vector<uint32_t> indices;
    DrawIndexedIndirectArgs draw_args{};
    std::vector<DrawIndexedIndirectArgs> per_instance_draws;
    uint32_t active_patch_count = 0u;
    uint32_t culled_patch_count = 0u;
};

/// GPU-side tessellation dispatch descriptor (for factors generated on GPU).
struct alignas(16) TessellationGpuJobDesc {
    uint64_t factor_buffer_va = 0u;
    uint64_t patch_index_buffer_va = 0u;
    uint64_t out_vertices_va = 0u;
    uint64_t out_indices_va = 0u;
    uint64_t out_indirect_args_va = 0u;
    uint32_t patch_type = 0u;
    uint32_t partition_mode = 0u;
    uint32_t winding = 0u;
    uint32_t factor_step_function = 0u;
    uint32_t patch_start = 0u;
    uint32_t patch_count = 0u;
    uint32_t instance_count = 1u;
    uint32_t base_instance = 0u;
    uint32_t factor_patch_stride = 0u;
    uint32_t factor_instance_stride = 0u;
    float max_tessellation_factor = 64.0f;
    float factor_scale = 1.0f;
    uint32_t max_output_vertices = 0u;
    uint32_t max_output_indices = 0u;
    uint32_t patch_index_is_uint32 = 1u;
    uint32_t reserved = 0u;
};

class ComputeTessellationEngine {
public:
    /// Computes the exact 1D edge subdivision coordinates in `[0, 1]` for a raw factor and mode.
    /// Returns the number of segments (`out_coords->size() == segments + 1`).
    static uint32_t compute_edge_subdivisions(float raw_factor,
                                              float max_factor,
                                              PartitionMode mode,
                                              std::vector<float>* out_coords);

    /// Performs full watertight Metal patch tessellation for Quad and Triangle patches across
    /// all 4 Apple partition modes (`Pow2`, `Integer`, `FractionalOdd`, `FractionalEven`).
    static bool tessellate_patches(const TessellationRequest& req, TessellationResult* out_result);

    /// Builds the 4-dword `tess_const_vec4` UBO #0 payload expected by post-tessellation VS:
    /// `[patch_verts_lo, patch_verts_hi, patch_stride, patch_cp_count]`.
    static void build_tess_const_vec4(uint64_t patch_verts_gpu_va,
                                      uint32_t patch_vertex_stride,
                                      uint32_t patch_cp_count,
                                      uint32_t out_dwords[4]) noexcept;

    /// Builds a GPU-ready job descriptor + worst-case output capacity estimates for GPU-side tessellation.
    static TessellationGpuJobDesc build_gpu_job_desc(const TessellationRequest& req,
                                                     uint64_t factor_buffer_va,
                                                     uint64_t patch_index_buffer_va,
                                                     uint64_t out_vertices_va,
                                                     uint64_t out_indices_va,
                                                     uint64_t out_indirect_args_va) noexcept;

    /// Returns worst-case vertex and index counts for sizing GPU staging buffers.
    static void estimate_max_output(PatchType patch_type,
                                    uint32_t total_patches,
                                    float max_tessellation_factor,
                                    uint32_t* out_max_vertices,
                                    uint32_t* out_max_indices) noexcept;
};

// ============================================================================
// 4. MeshShaderEngine (Apple7/8 / Metal 3 Object + Mesh Staging & Indirect Draw)
// ============================================================================

/// Shared GPU header written by compiled Mesh shaders and consumed by indirect rasterization.
/// Bytes `16..35` (`draw_args`) match `MTLDrawIndexedPrimitivesIndirectArguments` 1-to-1.
struct alignas(64) MeshOutputHeader {
    static constexpr uint32_t kDrawArgsByteOffset = 16u;

    uint32_t primitive_count = 0u;
    uint32_t vertex_count = 0u;
    uint32_t index_count = 0u;
    uint32_t topology = 2u; ///< 0=Point, 1=Line, 2=Triangle
    uint32_t draw_args[5] = {0u, 1u, 0u, 0u, 0u}; ///< {indexCount, instanceCount, indexStart, baseVertex, baseInstance}
    uint32_t reserved[7] = {};
};
static_assert(sizeof(MeshOutputHeader) == 64u, "MeshOutputHeader must be 64 bytes");
static_assert(offsetof(MeshOutputHeader, draw_args) == MeshOutputHeader::kDrawArgsByteOffset,
              "draw_args must start at offset 16");

/// Shared GPU header written by Object shaders; first 3 dwords match
/// `MTLDispatchThreadgroupsIndirectArguments` 1-to-1 for `CP_EXEC_CS_INDIRECT`.
struct alignas(16) ObjectDispatchHeader {
    uint32_t mesh_groups_x = 1u;
    uint32_t mesh_groups_y = 1u;
    uint32_t mesh_groups_z = 1u;
    uint32_t payload_bytes = 0u;
};
static_assert(sizeof(ObjectDispatchHeader) == 16u, "ObjectDispatchHeader must be 16 bytes");

struct MeshStagingSpec {
    uint32_t max_vertices = 256u;          ///< Max vertices per mesh threadgroup
    uint32_t max_primitives = 256u;        ///< Max primitives per mesh threadgroup
    uint32_t vertex_stride = 128u;         ///< Bytes per mesh vertex attribute record (matches bitcode_air_reader)
    uint32_t primitive_stride = 64u;       ///< Bytes per mesh primitive attribute record (matches bitcode_air_reader)
    uint32_t payload_bytes = 0u;           ///< Object -> Mesh payload size in bytes
    uint32_t mesh_group_count = 1u;        ///< Total mesh threadgroups (`gx * gy * gz`)
    uint32_t indices_per_primitive = 3u;   ///< 1=Point, 2=Line, 3=Triangle
};

/// Computes aligned staging buffer layout and builds the 3 constant vec4s (`mesh_const_vec4`)
/// matching `CompiledShader::mesh_const_vec4`.
struct MeshStagingLayout {
    uint64_t object_header_offset = 0u;
    uint64_t object_header_bytes = 0u;
    uint64_t header_offset = 0u;
    uint64_t header_bytes = 0u;
    uint64_t verts_offset = 0u;
    uint64_t verts_bytes = 0u;
    uint64_t prims_offset = 0u;
    uint64_t prims_bytes = 0u;
    uint64_t indices_offset = 0u;
    uint64_t indices_bytes = 0u;
    uint64_t payload_offset = 0u;
    uint64_t payload_bytes = 0u;
    uint64_t total_bytes = 0u;

    uint32_t total_max_vertices = 0u;
    uint32_t total_max_primitives = 0u;
    uint32_t indices_per_primitive = 3u;

    [[nodiscard]] static MeshStagingLayout compute(const MeshStagingSpec& spec) noexcept;

    /// Builds the 3 constant vec4s (12 dwords) for Mesh-stage UBO #0 `mesh_const_vec4`:
    ///   v0: `[verts_lo, verts_hi, prims_lo, prims_hi]`
    ///   v1: `[idx_lo, idx_hi, indir_lo, indir_hi]` (`indir = staging_base + header_offset`, +64)
    ///   v2: `[payload_lo, payload_hi, max_v, max_p]`
    void build_mesh_const_vec4s(uint64_t staging_base_gpu_va,
                                uint32_t out_dwords[12]) const noexcept;

    /// Builds the 3 constant vec4s (12 dwords) for Object-stage UBO #0 `mesh_const_vec4`,
    /// where `MeshOutIndirectPtr` (`v1.zw`) points to `staging_base + object_header_offset` (`+0`)
    /// so `air.set_threadgroups_per_grid_mesh_properties` populates `ObjectDispatchHeader`
    /// directly for the subsequent Mesh-stage `CP_EXEC_CS_INDIRECT`.
    void build_object_const_vec4s(uint64_t staging_base_gpu_va,
                                  uint32_t out_dwords[12]) const noexcept;
    [[nodiscard]] std::array<uint32_t, 12> build_object_const_vec4s(
        uint64_t staging_base_gpu_va) const noexcept;

    /// Initializes `ObjectDispatchHeader` and `MeshOutputHeader` inside a CPU-mapped staging BO.
    void init_staging_headers(void* staging_cpu,
                              uint32_t topology = 2u,
                              uint32_t mesh_groups_x = 1u,
                              uint32_t mesh_groups_y = 1u,
                              uint32_t mesh_groups_z = 1u) const noexcept;

    /// Finalizes `MeshOutputHeader::draw_args` from `primitive_count`.
    static void finalize_draw_args(MeshOutputHeader* hdr,
                                   uint32_t indices_per_prim = 3u) noexcept;

    [[nodiscard]] uint64_t draw_indirect_gpu_va(uint64_t staging_base_gpu_va) const noexcept {
        return staging_base_gpu_va + header_offset + MeshOutputHeader::kDrawArgsByteOffset;
    }

    [[nodiscard]] uint64_t object_dispatch_indirect_gpu_va(
        uint64_t staging_base_gpu_va) const noexcept {
        return staging_base_gpu_va + object_header_offset;
    }
};

// ============================================================================
// 5. RaytracingAccelStructEngine (Apple6-Apple8 HW BVH8 + BVH2 + VFT / IFT)
// ============================================================================

inline constexpr uint32_t kAccelStructMagic = 0x534D4256u; // "SMBV"
inline constexpr uint32_t kBvhLeafFlag = 0x80000000u;

// Adreno 750 Native Hardware Ray Tracing (`ray_intersection`, opcode 0x0e) Flags
inline constexpr uint32_t kHwNodeTypeTlas = 1u << 24;
inline constexpr uint32_t kHwNodeTypeLeaf = 1u << 25;
inline constexpr uint32_t kHwNodeTypeNonOpaque = 1u << 26;
inline constexpr uint32_t kHwNodeTypeAabb = 1u << 27;

inline constexpr uint32_t kHwInstanceAllOpaque = 1u << 2;
inline constexpr uint32_t kHwInstanceAllNonOpaque = 1u << 3;
inline constexpr uint32_t kHwInstanceAllAabb = 1u << 6;

// Intersection result flags packed into `dst[0]` (`status`) of A750 `ray_intersection`:
//   [7:4] = hit count (`0..8` for internal node; `1` on leaf hit, `0` on leaf miss)
//   [8]   = TLAS, [9] = Leaf, [10] = NonOpaque, [11] = AABB, [12] = BackFace
inline constexpr uint32_t kHwIsectCountShift = 4u;
inline constexpr uint32_t kHwIsectCountMask = 0xfu << kHwIsectCountShift;
inline constexpr uint32_t kHwIsectTlas = 1u << 8;
inline constexpr uint32_t kHwIsectLeaf = 1u << 9;
inline constexpr uint32_t kHwIsectNonOpaque = 1u << 10;
inline constexpr uint32_t kHwIsectAabb = 1u << 11;
inline constexpr uint32_t kHwIsectBackFace = 1u << 12;

/// Bit-exact Adreno 750 64-byte Quantized 8-Wide Hardware BVH8 Internal Node.
struct alignas(64) HwBvh8InternalNode {
    uint32_t id = 0u;                    ///< First contiguous child node index (`id .. id + child_count - 1`)
    uint16_t bases[3] = {0u, 0u, 0u};    ///< bfloat16 upper 16 bits of parent AABB min (rounded toward -inf)
    uint8_t mantissas[8][2][3]{};        ///< `[child][0=min,1=max][x,y,z]`; unused slots: min=0xff, max=0x00
    uint8_t exponents[3] = {0u, 0u, 0u}; ///< 8-bit IEEE biased exponent of rounded-up `(max - base)` per axis
    uint8_t child_count = 0u;            ///< Active children count (`1..8`, or `0` for empty root)
    uint16_t type_flags = 0u;            ///< `0` for BLAS, `kHwNodeTypeTlas >> 16` for TLAS
};
static_assert(sizeof(HwBvh8InternalNode) == 64u, "HwBvh8InternalNode must be 64 bytes");
static_assert(offsetof(HwBvh8InternalNode, type_flags) == 62u,
              "HwBvh8InternalNode::type_flags must sit at byte offset 62");

/// Bit-exact Adreno 750 64-byte Hardware BVH8 Leaf Node (Triangle, AABB, or TLAS Instance).
struct alignas(64) HwBvh8LeafNode {
    uint32_t id = 0u;           ///< BLAS: primitive_id; TLAS: instance index into `HwBvh8InstanceDesc[]`
    float coords[3][3]{};       ///< BLAS tri: v0,v1,v2; BLAS AABB: min,max; TLAS: world min,max,bit_cast(mask<<8|flags)
    uint32_t geometry_id = 0u;  ///< Ignored by HW; stashes Metal `geometry_id` (or TLAS custom instance_id)
    uint32_t padding[4] = {0u, 0u, 0u, 0u};
    uint32_t type_flags = 0u;   ///< `kHwNodeTypeLeaf | ...`
};
static_assert(sizeof(HwBvh8LeafNode) == 64u, "HwBvh8LeafNode must be 64 bytes");
static_assert(offsetof(HwBvh8LeafNode, geometry_id) == 40u,
              "HwBvh8LeafNode::geometry_id must sit at byte offset 40");
static_assert(offsetof(HwBvh8LeafNode, type_flags) == 60u,
              "HwBvh8LeafNode::type_flags must sit at byte offset 60");

/// Bit-exact Adreno 750 128-byte TLAS Instance Descriptor (`HwBvh8InstanceDesc` stride = 128B).
struct alignas(64) HwBvh8InstanceDesc {
    uint64_t blas_bvh_gpu_va = 0u;        ///< Direct GPUVA to BLAS root `HwBvh8` node array
    uint32_t custom_instance_index = 0u;  ///< Metal user `instance_id`
    uint32_t sbt_offset_and_flags = 0u;   ///< Low 24b IFT/SBT offset, high 8b instance flags
    float wto_matrix[12] = {1.0f, 0.0f, 0.0f, 0.0f,
                            0.0f, 1.0f, 0.0f, 0.0f,
                            0.0f, 0.0f, 1.0f, 0.0f}; ///< 3x4 row-major world-to-object inverse
    uint32_t bvh_offset = 0u;             ///< Byte offset of HW BVH8 root inside referenced BLAS allocation
    uint32_t reserved[3] = {0u, 0u, 0u};
    float otw_matrix[12] = {1.0f, 0.0f, 0.0f, 0.0f,
                            0.0f, 1.0f, 0.0f, 0.0f,
                            0.0f, 0.0f, 1.0f, 0.0f}; ///< 3x4 row-major object-to-world affine
};
static_assert(sizeof(HwBvh8InstanceDesc) == 128u, "HwBvh8InstanceDesc must be 128 bytes");

enum BvhPrimFlagBits : uint32_t {
    kBvhPrimOpaque = 1u << 8,
    kBvhPrimIsAabb = 1u << 9,
    kBvhPrimAllowDuplicateAnyHit = 1u << 10,
};

/// 32-byte cache-aligned BVH2 node readable via A750 `ldg` in any shader stage (SW fallback).
struct alignas(32) Bvh2Node {
    float bmin[3] = {0.0f, 0.0f, 0.0f};
    uint32_t left_or_first_prim = 0u;
    float bmax[3] = {0.0f, 0.0f, 0.0f};
    uint32_t right_or_prim_count = 0u;

    [[nodiscard]] bool is_leaf() const noexcept {
        return (right_or_prim_count & kBvhLeafFlag) != 0u;
    }
    [[nodiscard]] uint32_t prim_count() const noexcept {
        return right_or_prim_count & ~kBvhLeafFlag;
    }
    [[nodiscard]] uint32_t first_prim() const noexcept { return left_or_first_prim; }
    [[nodiscard]] uint32_t left_child() const noexcept { return left_or_first_prim; }
    [[nodiscard]] uint32_t right_child() const noexcept { return right_or_prim_count; }
};
static_assert(sizeof(Bvh2Node) == 32u, "Bvh2Node must be 32 bytes");

/// 64-byte Möller-Trumbore triangle (or bounding-box AABB when `kBvhPrimIsAabb` is set).
struct alignas(64) BvhTriangle {
    float v0[3] = {0.0f, 0.0f, 0.0f};
    uint32_t geom_index = 0u;
    float e1[3] = {0.0f, 0.0f, 0.0f}; ///< Triangle: `v1 - v0`; AABB: `bmax`
    uint32_t prim_index = 0u;
    float e2[3] = {0.0f, 0.0f, 0.0f}; ///< Triangle: `v2 - v0`; AABB: `0`
    uint32_t mask_and_flags = 0xffu;  ///< bits[0..7]=mask, bit8=opaque, bit9=is_aabb
    uint32_t pad[4] = {0u, 0u, 0u, 0u};
};
static_assert(sizeof(BvhTriangle) == 64u, "BvhTriangle must be 64 bytes");

/// 64-byte TLAS instance record with pre-inverted row-major 3x4 affine matrix.
struct alignas(64) BvhInstance {
    float inv_transform_3x4[12] = {1.0f, 0.0f, 0.0f, 0.0f,
                                   0.0f, 1.0f, 0.0f, 0.0f,
                                   0.0f, 0.0f, 1.0f, 0.0f};
    uint64_t blas_gpu_va = 0u;
    uint32_t instance_id = 0u;
    uint32_t mask_and_options = 0xffu; ///< bits[0..7]=mask, bits[8..15]=options, bits[16..31]=ift_offset
};
static_assert(sizeof(BvhInstance) == 64u, "BvhInstance must be 64 bytes");

/// 128-byte Acceleration Structure header stored at byte 0 of every BLAS and TLAS.
/// Carries both the primary native Adreno 750 HW BVH8 pointers (`hw_bvh_gpu_va`, etc.)
/// and the fallback BVH2 layout (`nodes_gpu_va`, `prims_or_instances_gpu_va`).
struct alignas(64) AccelStructHeader {
    // Bytes 0..63: Core / BVH2 Header
    uint32_t magic = kAccelStructMagic;
    uint32_t is_tlas = 0u;
    uint32_t node_count = 0u;
    uint32_t prim_count = 0u;
    uint64_t nodes_gpu_va = 0u;
    uint64_t prims_or_instances_gpu_va = 0u;
    float root_bmin[3] = {0.0f, 0.0f, 0.0f};
    float root_bmax[3] = {0.0f, 0.0f, 0.0f};
    uint64_t total_bytes = 128u;

    // Bytes 64..127: Native Adreno 750 Hardware BVH8 Metadata
    uint64_t hw_bvh_gpu_va = 0u;            ///< Direct GPUVA of 64B `HwBvh8` node array
    uint64_t hw_instances_gpu_va = 0u;      ///< TLAS: GPUVA of 128B `HwBvh8InstanceDesc[]`
    uint32_t hw_node_count = 0u;            ///< Number of 64B HW BVH8 nodes
    uint32_t hw_instance_count = 0u;        ///< TLAS: number of 128B `HwBvh8InstanceDesc` entries
    uint32_t hw_instance_flags = 0u;        ///< BLAS summary flags (`kHwInstanceAll*`)
    uint32_t has_hw_bvh8 = 0u;              ///< 1 when native A750 HW BVH8 tree is present
    uint64_t hw_bvh_byte_offset = 0u;       ///< Byte offset of HW BVH8 node array from header base
    uint64_t hw_instances_byte_offset = 0u; ///< Byte offset of HW BVH8 instances from header base
    uint32_t hw_reserved[4] = {0u, 0u, 0u, 0u};

    [[nodiscard]] static constexpr uint64_t nodes_byte_offset() noexcept { return 128ull; }
    [[nodiscard]] static constexpr uint64_t prims_byte_offset(uint32_t nodes) noexcept {
        return 128ull + static_cast<uint64_t>((nodes + 1u) & ~1u) * sizeof(Bvh2Node);
    }
};
static_assert(sizeof(AccelStructHeader) == 128u, "AccelStructHeader must be 128 bytes");

enum class BlasGeometryType : uint8_t {
    Triangles = 0,
    BoundingBoxes = 1,
};

enum class BlasVertexFormat : uint8_t {
    Float3 = 0,
    Float2 = 1,
    Half3 = 2,
    Half2 = 3,
    Float4 = 4,
    Half4 = 5,
};

enum class BlasIndexType : uint8_t {
    None = 0,
    Uint16 = 1,
    Uint32 = 2,
};

struct BlasGeometryDesc {
    BlasGeometryType type = BlasGeometryType::Triangles;
    const void* vertex_data = nullptr; ///< Triangles: vertex buffer; BoundingBoxes: `{min[3],max[3]}`
    uint32_t vertex_stride = 12u;
    uint32_t vertex_count = 0u;
    BlasVertexFormat vertex_format = BlasVertexFormat::Float3;
    const void* index_data = nullptr;
    BlasIndexType index_type = BlasIndexType::None;
    uint32_t primitive_count = 0u;
    const float* transform_3x4 = nullptr; ///< Optional 12-float affine transform
    bool transform_column_major = true;   ///< true = Metal `MTLPackedFloat4x3` (4 cols x 3 rows)
    bool opaque = true;
    bool allow_duplicate_anyhit = false;
    uint8_t mask = 0xffu;
    uint64_t vertex_gpu_va = 0u;    ///< Optional explicit GPU VA for GPU compute BVH8 build
    uint64_t index_gpu_va = 0u;     ///< Optional explicit GPU VA for index buffer
    uint64_t transform_gpu_va = 0u; ///< Optional explicit GPU VA for 3x4 transform buffer
};

struct BlasBuildDesc {
    std::vector<BlasGeometryDesc> geometries;
    bool allow_refit = false;
    bool prefer_fast_build = false;
};

struct TlasInstanceDesc {
    /// Affine transform (default column-major `MTLPackedFloat4x3`: identity).
    float transform_4x3[12] = {1.0f, 0.0f, 0.0f,
                               0.0f, 1.0f, 0.0f,
                               0.0f, 0.0f, 1.0f,
                               0.0f, 0.0f, 0.0f};
    bool transform_column_major = true;
    uint64_t blas_gpu_va = 0u;
    const AccelStructHeader* blas_cpu = nullptr; ///< CPU header of referenced BLAS for world AABB
    uint32_t instance_id = 0u;
    uint8_t mask = 0xffu;
    uint8_t options = 0u; ///< `MTLAccelerationStructureInstanceOptions`
    uint16_t intersection_fn_table_offset = 0u;
};

struct TlasBuildDesc {
    std::vector<TlasInstanceDesc> instances;
    bool allow_refit = false;
};

struct AccelStructSizes {
    uint64_t accel_bytes = 0u;
    uint64_t build_scratch_bytes = 0u;
    uint64_t update_scratch_bytes = 0u;
};

struct RayHit {
    bool hit = false;
    float t = 0.0f;
    float u = 0.0f;
    float v = 0.0f;
    uint32_t geom_index = 0u;
    uint32_t prim_index = 0u;
    uint32_t instance_id = 0u;
    bool front_facing = true;
};

/// Result of emulating a single Adreno 750 `ray_intersection` (`0x0e`) instruction on one 64B HW BVH8 node.
struct HwRayIntersectionResult {
    /// Exact A750 `dst[0]` status word: `[7:4] = count`, `[12:8] = kHwIsect*` flags.
    uint32_t flags = 0u;
    bool is_leaf = false;
    bool hit = false;

    /// Exact Adreno 750 `ray_intersection` (OPC 0x0e) 5-dword hardware output registers `r0..r4`:
    ///   - `hw_regs[0]` (`status`): `status[7:4] = count`, `status[12:8] = kHwIsect*`
    ///   - Internal node: `hw_regs[1] = base_child_id`, `hw_regs[3] = packed 3-bit child offsets << (8 + k*3)`
    ///   - Leaf hit: `hw_regs[1] = id`, `hw_regs[2] = bits(t)`, `hw_regs[3] = bits(bary_u)`, `hw_regs[4] = bits(bary_v)`
    uint32_t hw_regs[5] = {};

    // Internal node: up to 8 intersected child node IDs ordered near-to-far
    uint32_t hit_child_count = 0u;
    uint32_t hit_child_ids[8] = {};
    float hit_child_t[8] = {};

    // Leaf node hit payload
    float t = 0.0f;
    float bary_u = 0.0f;
    float bary_v = 0.0f;
    uint32_t id = 0u;          ///< BLAS: primitive_id; TLAS: index into `HwBvh8InstanceDesc[]`
    uint32_t geometry_id = 0u; ///< BLAS: Metal `geometry_id`
    bool front_facing = true;
};

class RaytracingAccelStructEngine {
public:
    using BlasResolver = std::function<const AccelStructHeader*(uint64_t blas_gpu_va)>;

    [[nodiscard]] static AccelStructSizes compute_primitive_sizes(
        const BlasBuildDesc& desc) noexcept;

    [[nodiscard]] static AccelStructSizes compute_instance_sizes(
        const TlasBuildDesc& desc) noexcept;

    /// Builds a SAH-binned BVH2 + native Adreno 750 8-wide quantized HW BVH8 BLAS into `dst_cpu`.
    static bool build_blas(const BlasBuildDesc& desc,
                           void* dst_cpu,
                           uint64_t dst_gpu_va,
                           uint64_t dst_capacity_bytes = UINT64_MAX);

    /// Builds a SAH-binned BVH2 + native Adreno 750 8-wide quantized HW BVH8 TLAS into `dst_cpu`.
    static bool build_tlas(const TlasBuildDesc& desc,
                           void* dst_cpu,
                           uint64_t dst_gpu_va,
                           uint64_t dst_capacity_bytes = UINT64_MAX);

    /// Refits a previously built BLAS (both BVH2 and HW BVH8) bottom-up in `O(node_count)` time.
    static bool refit_blas(const BlasBuildDesc& desc,
                           void* accel_cpu,
                           uint64_t accel_gpu_va);

    /// Returns exact compacted byte size required for `copy_and_compact()`.
    [[nodiscard]] static uint64_t compacted_size(const void* src_cpu) noexcept;

    /// Copies and tightly compacts a BLAS or TLAS (BVH2 + HW BVH8), relocating internal GPUVAs.
    static bool copy_and_compact(const void* src_cpu,
                                 void* dst_cpu,
                                 uint64_t dst_gpu_va,
                                 uint64_t dst_capacity_bytes = UINT64_MAX) noexcept;

    /// Dequantizes a single child AABB from an Adreno 750 `HwBvh8InternalNode`.
    /// Returns false if `child_idx >= 8` or the child slot is empty (`min > max`).
    [[nodiscard]] static bool dequantize_hw_bvh8_child_aabb(
        const HwBvh8InternalNode& node,
        uint32_t child_idx,
        float out_bmin[3],
        float out_bmax[3]) noexcept;

    /// Emulates a single Adreno 750 hardware `ray_intersection` (`0x0e`) instruction on `node_id`.
    [[nodiscard]] static HwRayIntersectionResult emulate_hw_ray_intersection(
        const void* hw_bvh_nodes,
        uint32_t hw_node_count,
        uint32_t node_id,
        const float origin[3],
        const float dir[3],
        float tmin,
        float tmax,
        uint32_t cull_mask = 0xffu) noexcept;

    /// CPU reference ray tracer for exact BLAS/TLAS BVH2 verification (SW fallback layout).
    [[nodiscard]] static RayHit trace_ray(const AccelStructHeader* accel,
                                          const float origin[3],
                                          const float dir[3],
                                          float tmin,
                                          float tmax,
                                          uint32_t mask = 0xffu,
                                          const BlasResolver& blas_resolver = {},
                                          bool accept_any_hit = false) noexcept;

    /// CPU reference ray tracer traversing the native Adreno 750 quantized HW BVH8 via
    /// `emulate_hw_ray_intersection()`. Matches `trace_ray()` on 100% of BLAS & TLAS rays.
    [[nodiscard]] static RayHit trace_ray_hw_bvh8(const AccelStructHeader* accel,
                                                  const float origin[3],
                                                  const float dir[3],
                                                  float tmin,
                                                  float tmax,
                                                  uint32_t mask = 0xffu,
                                                  const BlasResolver& blas_resolver = {},
                                                  bool accept_any_hit = false) noexcept;
};

/// Exact GPU ABI byte offsets for `FunctionTableStore::serialize_full_gpu_table`:
///   [0..15]    header (4 x uint32: count, kind, max_buffers=31, reserved=0)
///   [16..263]  buffers[31] (uint64 GPUVAs)
///   [264..511] vft_bindings[31] (uint64 MTLResourceIDs)
///   [512..]    func_ids[count] (uint32 function handle IDs)
inline constexpr uint32_t kGpuTableHeaderBytes = 16u;
inline constexpr uint32_t kGpuTableBuffersOffset = 16u;
inline constexpr uint32_t kGpuTableVftBindingsOffset = 264u;
inline constexpr uint32_t kGpuTableFuncIdsOffset = 512u;

/// Unified store for `MTLVisibleFunctionTable` (VFT) and `MTLIntersectionFunctionTable` (IFT).
class FunctionTableStore {
public:
    enum class Kind : uint8_t {
        Visible = 0,
        Intersection = 1,
    };

    static constexpr uint32_t kFnHandleNull = 0u;
    static constexpr uint32_t kFnHandleOpaqueTriangle = 0xfffffffeu;
    static constexpr uint32_t kFnHandleOpaqueBoundingBox = 0xfffffffdu;
    static constexpr uint32_t kFnHandleOpaqueCurve = 0xfffffffcu;
    static constexpr uint32_t kMaxBoundBuffers = 31u;
    static constexpr uint32_t kGpuTableHeaderBytes = apple8::kGpuTableHeaderBytes;
    static constexpr uint32_t kGpuTableBuffersOffset = apple8::kGpuTableBuffersOffset;
    static constexpr uint32_t kGpuTableVftBindingsOffset = apple8::kGpuTableVftBindingsOffset;
    static constexpr uint32_t kGpuTableFuncIdsOffset = apple8::kGpuTableFuncIdsOffset;

    struct BufferBinding {
        uint64_t gpu_va = 0u;
        uint64_t offset = 0u;
        bool bound = false;
    };

    FunctionTableStore(Kind kind = Kind::Visible, uint32_t function_count = 0u);

    void resize(uint32_t function_count);
    void set_function(uint32_t index, uint32_t func_handle_id);
    void set_functions(uint32_t start_index, const uint32_t* func_handle_ids, uint32_t count);

    void set_opaque_triangle_intersection_function(uint32_t index);
    void set_opaque_triangle_intersection_function_range(uint32_t start_index, uint32_t count);
    void set_opaque_bounding_box_intersection_function(uint32_t index);
    void set_opaque_curve_intersection_function(uint32_t index);

    void set_buffer(uint32_t slot, uint64_t gpu_va, uint64_t offset = 0u);
    void set_visible_function_table(uint32_t slot, uint64_t vft_resource_id);

    [[nodiscard]] Kind kind() const noexcept { return kind_; }
    [[nodiscard]] uint32_t function_count() const noexcept {
        return static_cast<uint32_t>(func_ids_.size());
    }
    [[nodiscard]] uint32_t function_at(uint32_t index) const noexcept;
    [[nodiscard]] BufferBinding buffer_at(uint32_t slot) const noexcept;
    [[nodiscard]] uint64_t visible_table_at(uint32_t slot) const noexcept;

    /// Returns byte size of the serialized GPU function-ID table (`uint32_t func_ids[]`).
    [[nodiscard]] size_t gpu_func_id_table_bytes() const noexcept {
        return func_ids_.size() * sizeof(uint32_t);
    }

    /// Serializes `uint32_t func_ids[]` directly into a GPU buffer.
    bool serialize_func_ids(void* dst_cpu, size_t dst_bytes) const noexcept;

    /// Full GPU table size:
    ///   `[header(16B) @ 0, buffers[31](248B) @ 16, vft_bindings[31](248B) @ 264, func_ids[count] @ 512]`.
    [[nodiscard]] size_t gpu_full_table_bytes() const noexcept;
    bool serialize_full_gpu_table(void* dst_cpu, size_t dst_bytes) const noexcept;

private:
    Kind kind_ = Kind::Visible;
    std::vector<uint32_t> func_ids_;
    std::array<BufferBinding, kMaxBoundBuffers> buffers_{};
    std::array<uint64_t, kMaxBoundBuffers> vft_bindings_{};
};
static_assert(kGpuTableBuffersOffset == 16u && kGpuTableBuffersOffset == 4u * sizeof(uint32_t),
              "FunctionTableStore GPU buffers[] offset must be 16 bytes");
static_assert(kGpuTableVftBindingsOffset ==
                  kGpuTableBuffersOffset + FunctionTableStore::kMaxBoundBuffers * sizeof(uint64_t),
              "FunctionTableStore GPU vft_bindings[] offset must be 264 bytes");
static_assert(kGpuTableFuncIdsOffset == 512u &&
                  kGpuTableFuncIdsOffset ==
                      kGpuTableVftBindingsOffset + FunctionTableStore::kMaxBoundBuffers * sizeof(uint64_t),
              "FunctionTableStore GPU func_ids[] offset must be 512 bytes");

// ============================================================================
// 6. Metal 3 Support Engines
//    (BinaryArchive, DynamicLibrary, PipelineLibrary, CounterSampleBuffer,
//     RasterizationRateMap, ResidencySet, SparseTextureTable)
// ============================================================================

/// Disk-serializable `SMBA` binary archive keyed by 32-byte SHA-256 digests.
class BinaryArchiveStore {
public:
    static constexpr uint32_t kMagic = 0x41424D53u; // "SMBA"
    static constexpr uint32_t kVersion = 1u;

    enum class EntryKind : uint32_t {
        CompiledShader = 0,
        RenderPipeline = 1,
        ComputePipeline = 2,
        TilePipeline = 3,
        MeshPipeline = 4,
        DynamicLibrary = 5,
    };

    bool add_entry(const std::array<uint8_t, 32>& key,
                   const std::vector<uint8_t>& blob,
                   EntryKind kind = EntryKind::CompiledShader,
                   std::string label = {});

    bool add_entry(const std::string& key_text,
                   const std::vector<uint8_t>& blob,
                   EntryKind kind = EntryKind::CompiledShader,
                   std::string label = {});

    bool find_entry(const std::array<uint8_t, 32>& key,
                    std::vector<uint8_t>* out_blob,
                    EntryKind* out_kind = nullptr,
                    std::string* out_label = nullptr) const;

    bool find_entry(const std::string& key_text,
                    std::vector<uint8_t>* out_blob,
                    EntryKind* out_kind = nullptr,
                    std::string* out_label = nullptr) const;

    [[nodiscard]] bool has_entry(const std::array<uint8_t, 32>& key) const;
    [[nodiscard]] size_t entry_count() const;
    void clear();

    bool serialize_to_bytes(std::vector<uint8_t>* out_bytes) const;
    bool load_from_bytes(const uint8_t* data, size_t size, std::string* out_error = nullptr);

    bool serialize_to_file(const std::string& path, std::string* out_error = nullptr) const;
    bool load_from_file(const std::string& path, std::string* out_error = nullptr);

private:
    struct Record {
        std::array<uint8_t, 32> key{};
        EntryKind kind = EntryKind::CompiledShader;
        std::string label;
        std::vector<uint8_t> blob;
    };

    struct KeyHash {
        size_t operator()(const std::array<uint8_t, 32>& k) const noexcept;
    };

    mutable std::mutex mu_;
    std::unordered_map<std::array<uint8_t, 32>, Record, KeyHash> entries_;
};

/// Metal 3 `MTLDynamicLibrary` store holding `install_name`, exported `MetallibEntry` bitcode,
/// and disk serialization (`SMDL` container).
class DynamicLibraryStore {
public:
    static constexpr uint32_t kMagic = 0x4C444D53u; // "SMDL"
    static constexpr uint32_t kVersion = 1u;

    void set_install_name(std::string install_name);
    [[nodiscard]] const std::string& install_name() const noexcept { return install_name_; }

    void set_label(std::string label) { label_ = std::move(label); }
    [[nodiscard]] const std::string& label() const noexcept { return label_; }

    void add_exported_function(compiler::MetallibEntry entry);
    [[nodiscard]] const compiler::MetallibEntry* find_exported_function(
        const std::string& name) const noexcept;
    [[nodiscard]] std::vector<std::string> exported_function_names() const;
    [[nodiscard]] size_t exported_function_count() const noexcept { return exports_.size(); }

    [[nodiscard]] BinaryArchiveStore& binary_archive() noexcept { return archive_; }
    [[nodiscard]] const BinaryArchiveStore& binary_archive() const noexcept { return archive_; }
    [[nodiscard]] const std::shared_ptr<const compiler::ByteBlob>& backing_blob() const noexcept {
        return backing_blob_;
    }
    [[nodiscard]] const uint8_t* entry_bitcode_data(const compiler::MetallibEntry& e) const noexcept {
        if (!e.bitcode.empty()) return e.bitcode.data();
        if (backing_blob_ && e.backing_size > 0u &&
            e.backing_offset + e.backing_size <= backing_blob_->size()) {
            return backing_blob_->data() + e.backing_offset;
        }
        return nullptr;
    }
    [[nodiscard]] size_t entry_bitcode_size(const compiler::MetallibEntry& e) const noexcept {
        if (!e.bitcode.empty()) return e.bitcode.size();
        if (backing_blob_ && e.backing_size > 0u &&
            e.backing_offset + e.backing_size <= backing_blob_->size()) {
            return e.backing_size;
        }
        return 0u;
    }

    bool serialize_to_file(const std::string& path, std::string* out_error = nullptr) const;
    bool load_from_file(const std::string& path, std::string* out_error = nullptr);

private:
    std::string install_name_;
    std::string label_;
    std::unordered_map<std::string, compiler::MetallibEntry> exports_;
    std::shared_ptr<const compiler::ByteBlob> backing_blob_;
    BinaryArchiveStore archive_;
};

/// Metal `MTLPipelineLibrary` store backed by `BinaryArchiveStore`.
class PipelineLibraryStore {
public:
    void set_label(std::string label) { label_ = std::move(label); }
    [[nodiscard]] const std::string& label() const noexcept { return label_; }

    void set_disable_runtime_compilation(bool v) noexcept { disable_runtime_compilation_ = v; }
    [[nodiscard]] bool disable_runtime_compilation() const noexcept {
        return disable_runtime_compilation_;
    }

    bool add_pipeline_blob(const std::string& pipeline_name,
                           const std::vector<uint8_t>& blob,
                           BinaryArchiveStore::EntryKind kind);
    bool find_pipeline_blob(const std::string& pipeline_name,
                            std::vector<uint8_t>* out_blob,
                            BinaryArchiveStore::EntryKind* out_kind = nullptr) const;
    [[nodiscard]] std::vector<std::string> pipeline_names() const;

    bool serialize_to_file(const std::string& path, std::string* out_error = nullptr) const;
    bool load_from_file(const std::string& path, std::string* out_error = nullptr);

private:
    mutable std::mutex mu_;
    std::string label_;
    bool disable_runtime_compilation_ = false;
    std::vector<std::string> names_;
    BinaryArchiveStore archive_;
};

/// Metal `MTLCounterSampleBuffer` backing store with monotonic `CLOCK_UPTIME_RAW` timestamps
/// and exact iOS 27 `<Metal/MTLCounters.h>` resolved counter output (`Timestamp` 8B,
/// `StageUtilization` 48B, `Statistic` 64B).
class CounterSampleBufferStore {
public:
    static constexpr uint64_t kCounterErrorValue = ~0ull;

    enum class CounterSetKind : uint8_t {
        Timestamp = 0,
        StageUtilization = 1,
        Statistic = 2,
    };

    /// Exact iOS 27 `<Metal/MTLCounters.h>` `MTLCounterResultTimestamp` ABI (8 bytes).
    struct TimestampResult {
        uint64_t timestamp = kCounterErrorValue;
    };
    static_assert(sizeof(TimestampResult) == 8u,
                  "MTLCounterResultTimestamp ABI must be 8 bytes");

    /// Exact iOS 27 `<Metal/MTLCounters.h>` `MTLCounterResultStageUtilization` ABI (48 bytes).
    struct StageUtilizationResult {
        uint64_t totalCycles = kCounterErrorValue;
        uint64_t vertexCycles = kCounterErrorValue;
        uint64_t tessellationCycles = kCounterErrorValue;
        uint64_t postTessellationVertexCycles = kCounterErrorValue;
        uint64_t fragmentCycles = kCounterErrorValue;
        uint64_t renderTargetCycles = kCounterErrorValue;
    };
    static_assert(sizeof(StageUtilizationResult) == 48u,
                  "MTLCounterResultStageUtilization ABI must be 48 bytes");
    static_assert(offsetof(StageUtilizationResult, totalCycles) == 0u,
                  "StageUtilizationResult::totalCycles offset mismatch");
    static_assert(offsetof(StageUtilizationResult, vertexCycles) == 8u,
                  "StageUtilizationResult::vertexCycles offset mismatch");
    static_assert(offsetof(StageUtilizationResult, tessellationCycles) == 16u,
                  "StageUtilizationResult::tessellationCycles offset mismatch");
    static_assert(offsetof(StageUtilizationResult, postTessellationVertexCycles) == 24u,
                  "StageUtilizationResult::postTessellationVertexCycles offset mismatch");
    static_assert(offsetof(StageUtilizationResult, fragmentCycles) == 32u,
                  "StageUtilizationResult::fragmentCycles offset mismatch");
    static_assert(offsetof(StageUtilizationResult, renderTargetCycles) == 40u,
                  "StageUtilizationResult::renderTargetCycles offset mismatch");

    /// Exact iOS 27 `<Metal/MTLCounters.h>` `MTLCounterResultStatistic` ABI (64 bytes).
    struct StatisticResult {
        uint64_t tessellationInputPatches = kCounterErrorValue;
        uint64_t vertexInvocations = kCounterErrorValue;
        uint64_t postTessellationVertexInvocations = kCounterErrorValue;
        uint64_t clipperInvocations = kCounterErrorValue;
        uint64_t clipperPrimitivesOut = kCounterErrorValue;
        uint64_t fragmentInvocations = kCounterErrorValue;
        uint64_t fragmentsPassed = kCounterErrorValue;
        uint64_t computeKernelInvocations = kCounterErrorValue;
    };
    static_assert(sizeof(StatisticResult) == 64u,
                  "MTLCounterResultStatistic ABI must be 64 bytes");
    static_assert(offsetof(StatisticResult, tessellationInputPatches) == 0u,
                  "StatisticResult::tessellationInputPatches offset mismatch");
    static_assert(offsetof(StatisticResult, vertexInvocations) == 8u,
                  "StatisticResult::vertexInvocations offset mismatch");
    static_assert(offsetof(StatisticResult, postTessellationVertexInvocations) == 16u,
                  "StatisticResult::postTessellationVertexInvocations offset mismatch");
    static_assert(offsetof(StatisticResult, clipperInvocations) == 24u,
                  "StatisticResult::clipperInvocations offset mismatch");
    static_assert(offsetof(StatisticResult, clipperPrimitivesOut) == 32u,
                  "StatisticResult::clipperPrimitivesOut offset mismatch");
    static_assert(offsetof(StatisticResult, fragmentInvocations) == 40u,
                  "StatisticResult::fragmentInvocations offset mismatch");
    static_assert(offsetof(StatisticResult, fragmentsPassed) == 48u,
                  "StatisticResult::fragmentsPassed offset mismatch");
    static_assert(offsetof(StatisticResult, computeKernelInvocations) == 56u,
                  "StatisticResult::computeKernelInvocations offset mismatch");

    struct SampleRecord {
        uint64_t timestamp_ns = kCounterErrorValue;
        uint64_t primitives = 0u;
        uint64_t vertex_invocations = 0u;
        uint64_t fragment_invocations = 0u;
        uint64_t compute_invocations = 0u;
        uint64_t clip_invocations = 0u;
        uint64_t clip_primitives = 0u;
        bool valid = false;
    };

    CounterSampleBufferStore() = default;
    CounterSampleBufferStore(uint32_t sample_count,
                             CounterSetKind kind = CounterSetKind::Timestamp,
                             std::string label = {});

    void init(uint32_t sample_count,
              CounterSetKind kind = CounterSetKind::Timestamp,
              std::string label = {});

    /// Captures current monotonic timestamp (`clock_gettime(CLOCK_UPTIME_RAW)`) into `index`.
    bool sample_now(uint32_t index);

    /// Records explicit GPU timestamp and/or pipeline statistics into `index` (and derives
    /// sensible non-zero stage utilization & statistics payloads alongside timestamp).
    bool record_sample(uint32_t index,
                       uint64_t timestamp_ns,
                       uint64_t primitives = 0u,
                       uint64_t vertex_invocations = 0u,
                       uint64_t fragment_invocations = 0u,
                       uint64_t compute_invocations = 0u);

    /// Explicit setters for exact `MTLCounterResultStageUtilization` / `MTLCounterResultStatistic` records.
    bool record_stage_utilization(uint32_t index, const StageUtilizationResult& util);
    bool record_statistic(uint32_t index, const StatisticResult& stat);

    /// Resolves `[start, start + count)` in Apple `MTLCounterResult*` binary ABI into `dst`.
    /// Returns bytes written (0 on error).
    size_t resolve_range(uint32_t start, uint32_t count, void* dst, size_t dst_bytes) const;

    [[nodiscard]] size_t resolved_stride_bytes() const noexcept;
    [[nodiscard]] size_t resolved_bytes_for_count(uint32_t count) const noexcept;
    [[nodiscard]] uint32_t sample_count() const noexcept;
    [[nodiscard]] CounterSetKind kind() const noexcept { return kind_; }
    [[nodiscard]] const std::string& label() const noexcept { return label_; }
    [[nodiscard]] SampleRecord get_record(uint32_t index) const;

    [[nodiscard]] static uint64_t now_monotonic_ns() noexcept;

private:
    mutable std::mutex mu_;
    CounterSetKind kind_ = CounterSetKind::Timestamp;
    std::string label_;
    std::vector<SampleRecord> samples_;
    std::vector<StageUtilizationResult> stage_util_;
    std::vector<StatisticResult> statistics_;
    std::vector<uint8_t> explicit_mask_;
};

/// Metal Variable Rasterization Rate (`MTLRasterizationRateMap`, <= 2 layers).
class RasterizationRateMapEngine {
public:
    static constexpr uint32_t kMaxLayers = 2u;
    static constexpr uint32_t kGranularityX = 16u;
    static constexpr uint32_t kGranularityY = 16u;
    static constexpr float kMinEffectiveRate = 0.0625f; // 1/16x minimum strictly positive rate

    struct LayerDesc {
        std::vector<float> horizontal; ///< Zone rates along X in `(0, 1]`
        std::vector<float> vertical;   ///< Zone rates along Y in `(0, 1]`
    };

    struct MapDesc {
        Size3D screen_size{1u, 1u, 1u};
        std::vector<LayerDesc> layers; ///< 1..2 layers
        std::string label;
    };

    struct Float2 {
        float x = 0.0f;
        float y = 0.0f;
    };

    bool init(const MapDesc& desc);

    [[nodiscard]] Size3D screen_size() const noexcept { return screen_size_; }
    [[nodiscard]] uint32_t layer_count() const noexcept {
        return static_cast<uint32_t>(layers_.size());
    }
    [[nodiscard]] Size3D physical_granularity() const noexcept {
        return Size3D{kGranularityX, kGranularityY, 1u};
    }

    [[nodiscard]] Size3D physical_size_for_layer(uint32_t layer) const noexcept;
    [[nodiscard]] Float2 map_screen_to_physical(uint32_t layer,
                                                float screen_x,
                                                float screen_y) const noexcept;
    [[nodiscard]] Float2 map_physical_to_screen(uint32_t layer,
                                                float physical_x,
                                                float physical_y) const noexcept;

    [[nodiscard]] SizeAndAlign parameter_buffer_size_and_align() const noexcept;
    bool copy_parameter_data_to_buffer(void* dst_cpu, size_t dst_bytes) const noexcept;

    [[nodiscard]] const std::string& label() const noexcept { return label_; }

private:
    struct CompiledAxis {
        std::vector<float> screen_knots;   ///< size N + 1, monotonic `[0, screen_dim]`
        std::vector<float> physical_knots; ///< size N + 1, strictly monotonic `[0, phys_dim]`
        uint32_t physical_dim = 1u;
    };

    struct CompiledLayer {
        CompiledAxis x;
        CompiledAxis y;
    };

    static CompiledAxis build_axis(uint32_t screen_dim, const std::vector<float>& rates);
    static float forward_map(const CompiledAxis& axis, float s) noexcept;
    static float inverse_map(const CompiledAxis& axis, float p) noexcept;

    Size3D screen_size_{1u, 1u, 1u};
    std::vector<CompiledLayer> layers_;
    std::string label_;
};

/// Metal 3.2 `MTLResidencySet` committed/uncommitted allocation tracker.
class ResidencySetEngine {
public:
    explicit ResidencySetEngine(std::string label = {});

    void add_allocation(uint64_t alloc_id, uint64_t byte_size);
    void remove_allocation(uint64_t alloc_id);
    void remove_all_allocations();
    void commit();

    void request_residency() noexcept;
    void end_residency() noexcept;

    [[nodiscard]] uint64_t allocated_size() const noexcept;
    [[nodiscard]] size_t committed_count() const noexcept;
    [[nodiscard]] bool contains_committed(uint64_t alloc_id) const noexcept;
    [[nodiscard]] std::vector<uint64_t> committed_allocations() const;
    [[nodiscard]] bool is_resident() const noexcept;
    [[nodiscard]] const std::string& label() const noexcept { return label_; }

private:
    mutable std::mutex mu_;
    std::string label_;
    std::unordered_map<uint64_t, uint64_t> committed_;
    std::unordered_map<uint64_t, uint64_t> pending_add_;
    std::vector<uint64_t> pending_remove_;
    bool pending_clear_all_ = false;
    uint64_t committed_bytes_ = 0u;
    uint32_t residency_refcount_ = 0u;
};

/// Apple6-Apple8 64 KiB Sparse Texture tile calculator and virtual page mapping table.
class SparseTextureTable {
public:
    static constexpr uint32_t kSparseTileBytes = 65536u; // 64 KiB sparse tile granularity

    struct TileMapping {
        uint64_t heap_id = 0u;
        uint64_t heap_offset = 0u;
        uint64_t gpu_va = 0u;
        bool mapped = false;
    };

    /// Computes 64 KiB sparse tile dimensions for a SnapMetal `PixelFormat` and sample count.
    [[nodiscard]] static Size3D tile_size_for_format(gmem::PixelFormat fmt,
                                                     uint32_t sample_count = 1u,
                                                     bool is_3d = false) noexcept;

    /// Computes 64 KiB sparse tile dimensions from a raw Apple `MTLPixelFormat` enum value.
    [[nodiscard]] static Size3D tile_size_for_mtl_format(uint32_t mtl_pixel_format,
                                                         uint32_t sample_count = 1u,
                                                         bool is_3d = false) noexcept;

    /// Converts a pixel region into covering sparse tile coordinates.
    [[nodiscard]] static Region3D pixel_region_to_tile_region(const Region3D& pixel_region,
                                                              const Size3D& tile_size) noexcept;

    /// Converts a sparse tile region into pixel coordinates clamped to `mip_size`.
    [[nodiscard]] static Region3D tile_region_to_pixel_region(const Region3D& tile_region,
                                                              const Size3D& tile_size,
                                                              const Size3D& mip_size) noexcept;

    void init(uint32_t width,
              uint32_t height,
              uint32_t depth,
              uint32_t mip_levels,
              uint32_t array_layers,
              gmem::PixelFormat format,
              uint32_t sample_count = 1u,
              bool is_3d = false);

    bool map_tile_region(uint32_t mip_level,
                         uint32_t slice,
                         const Region3D& tile_region,
                         uint64_t heap_id,
                         uint64_t heap_base_offset,
                         uint64_t heap_base_gpu_va);

    bool unmap_tile_region(uint32_t mip_level, uint32_t slice, const Region3D& tile_region);

    [[nodiscard]] TileMapping lookup_tile(uint32_t mip_level,
                                          uint32_t slice,
                                          uint32_t tile_x,
                                          uint32_t tile_y,
                                          uint32_t tile_z = 0u) const;

    [[nodiscard]] Size3D tile_size() const noexcept { return tile_size_; }
    [[nodiscard]] uint32_t first_mipmap_in_tail() const noexcept { return first_mip_in_tail_; }
    [[nodiscard]] uint64_t tail_size_in_bytes() const noexcept { return tail_size_bytes_; }
    [[nodiscard]] Size3D tile_grid_for_mip(uint32_t mip_level) const noexcept;
    [[nodiscard]] uint64_t mapped_tile_count() const noexcept;
    [[nodiscard]] uint64_t total_tile_count() const noexcept { return total_tiles_; }

private:
    struct TileKey {
        uint32_t mip = 0u;
        uint32_t slice = 0u;
        uint32_t x = 0u;
        uint32_t y = 0u;
        uint32_t z = 0u;

        bool operator==(const TileKey& o) const noexcept {
            return mip == o.mip && slice == o.slice && x == o.x && y == o.y && z == o.z;
        }
    };

    struct TileKeyHash {
        size_t operator()(const TileKey& k) const noexcept;
    };

    mutable std::mutex mu_;
    Size3D base_size_{1u, 1u, 1u};
    Size3D tile_size_{128u, 128u, 1u};
    uint32_t mip_levels_ = 1u;
    uint32_t array_layers_ = 1u;
    uint32_t sample_count_ = 1u;
    bool is_3d_ = false;
    uint32_t first_mip_in_tail_ = 1u;
    uint64_t tail_size_bytes_ = 0u;
    uint64_t total_tiles_ = 0u;
    std::unordered_map<TileKey, TileMapping, TileKeyHash> mapped_tiles_;
};

} // namespace snapmetal::apple8
