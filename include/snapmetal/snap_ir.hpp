#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace snapmetal::compiler {

enum class ValueType : uint8_t {
    Void = 0,
    F16,
    F32,
    I16,
    I32,
    U16,
    U32,
    Ptr64,
};

enum class ShaderStage : uint8_t {
    Compute = 0,
    Vertex = 1,
    Fragment = 2,
    Tile = 3,
    Mesh = 4,
    Object = 5,
    Intersection = 6,
};

enum class BindingKind : uint8_t {
    Buffer = 0,
    Texture2D = 1,
    Sampler = 2,
    StageIn = 3,
    ColorAttachment = 4,
    Imageblock = 5,
    RwTexture = 6,
    VisibleFunctionTable = 7,
    IntersectionFunctionTable = 8,
    AccelerationStructure = 9,
    MeshPayload = 10,
};

struct BindingInfo {
    uint32_t arg_index = 0;
    BindingKind kind = BindingKind::Buffer;
    uint32_t slot = 0;
    ValueType type = ValueType::Ptr64;
    std::string name;
    bool is_inline = false;
    uint64_t inline_bits = 0;
    uint32_t addr_space = 1;       ///< 1=device, 2=constant, 3=threadgroup, 4=imageblock
    uint32_t byte_stride = 0;      ///< Explicit imageblock bytes per sample
    uint32_t rog_index = 0xffffffffu; ///< Non-0xffffffff when annotated with [[raster_order_group(N)]]
};

enum class CmpPred : uint8_t {
    Lt = 0,
    Le = 1,
    Gt = 2,
    Ge = 3,
    Eq = 4,
    Ne = 5,
};

enum class SysValueKind : uint8_t {
    None = 0,
    VertexId = 1,
    InstanceId = 2,
    FragCoordX = 3,
    FragCoordY = 4,
    ThreadPosX = 5,
    ThreadPosY = 6,
    FrontFacing = 7,
    ThreadPosZ = 8,
    LocalIdX = 9,
    LocalIdY = 10,
    LocalIdZ = 11,
    LocalIndex = 12,
    WorkgroupIdX = 13,
    WorkgroupIdY = 14,
    WorkgroupIdZ = 15,
    LocalSizeX = 16,
    LocalSizeY = 17,
    LocalSizeZ = 18,
    NumWorkgroupsX = 19,
    NumWorkgroupsY = 20,
    NumWorkgroupsZ = 21,
    GridSizeX = 22,
    GridSizeY = 23,
    GridSizeZ = 24,
    TilePosX = 25,
    TilePosY = 26,
    TileIndex = 27,
    TileSizeX = 28,
    TileSizeY = 29,
    ThreadsPerTileX = 30,
    ThreadsPerTileY = 31,
    SampleId = 32,
    SampleMask = 33,
    FragCoordZ = 34,
    FragCoordW = 35,
    PointCoordX = 36,
    PointCoordY = 37,
    RenderTargetArrayIndex = 38,
    ViewportArrayIndex = 39,
    ThreadIndexInSimdgroup = 40,
    ThreadsPerSimdgroup = 41,
    SimdgroupIndexInThreadgroup = 42,
    SimdgroupsPerThreadgroup = 43,
    ThreadIndexInQuadgroup = 44,
    QuadgroupIndexInThreadgroup = 45,
    QuadgroupsPerThreadgroup = 46,
    FiberId = 47,
    BaryCoordX = 48,
    BaryCoordY = 49,
    BaryCoordZ = 50,
    PrimitiveId = 51,
    AmplificationId = 52,
    AmplificationCount = 53,
    PatchId = 54,
    PositionInPatchU = 55,
    PositionInPatchV = 56,
    PositionInPatchW = 57,
    ImageblockWidth = 58,
    ImageblockHeight = 59,
    HelperThread = 60,
    StageInGridSizeX = 61,
    StageInGridSizeY = 62,
    StageInGridSizeZ = 63,
    MeshOutVertsPtr = 64,
    MeshOutPrimsPtr = 65,
    MeshOutIndicesPtr = 66,
    MeshOutIndirectPtr = 67,
    ObjectPayloadPtr = 68,
    // Private memory (CompiledShader::private_mem_bytes): CS dispatch consts [2] = base lo, base hi,
    // threads of this batch, threads per group; [3].xyz = first group of this batch; [4].xy = batch groups.
    PrivateMemBase = 69,     ///< threadgroup-memory offset where private memory starts
    PrivateMemPtr = 70,      ///< GPU address of the dispatch's private memory buffer
    PrivateThreadIndex = 71, ///< this thread's index in the private memory buffer (lowered by private_slot_pass)
    PrivateThreadCount = 72, ///< threads the private memory buffer holds (slots x threads per group)
    PrivateSlotMap = 73,     ///< GPU address of the slot bitmap of the private memory buffer (one bit a group slot)
    PrivateSlotCount = 74,   ///< group slots in the private memory buffer
    PrivateSlotMailbox = 75, ///< threadgroup-memory offset where the group's slot number is passed on
    BaseVertex = 76,         ///< Metal [[base_vertex]] draw constant (VS UBO0 tc+8)
    BaseInstance = 77,       ///< Metal [[base_instance]] draw constant (VS UBO0 tc+9)
    ConstGlobalBase = 78,    ///< GPU address of shader's static read-only const_global_data BO
};

/// Where a kernel's private arrays and spilled values live.
enum class PrivateMemory : uint8_t {
    Registers = 0,
    Threadgroup = 1, ///< threadgroup memory: fast, 32 KiB for all threads of a group
    Device = 2,      ///< a buffer with one block per thread of the dispatch
};

/// Sub-operation selector for `Op::QuadOp` (Apple4-8 quad-group operations).
enum class QuadSubOp : uint8_t {
    Broadcast = 0,
    Shuffle = 1,
    ShuffleXor = 2,
    ShuffleUp = 3,
    ShuffleDown = 4,
    ShuffleRotateUp = 5,
    ShuffleRotateDown = 6,
    BroadcastFirst = 7,
    Sum = 8,
    Product = 9,
    Min = 10,
    Max = 11,
    BitAnd = 12,
    BitOr = 13,
    BitXor = 14,
    All = 15,
    Any = 16,
    Ballot = 17,
    IsFirst = 18,
    ActiveMask = 19,
    PrefixExclSum = 20,
    PrefixInclSum = 21,
    PrefixExclProd = 22,
    PrefixInclProd = 23,
    ShuffleFillUp = 24,
    ShuffleFillDown = 25,
};

/// Sub-operation selector for `Op::SimdOp` (Apple6-8 32-lane SIMD-group operations).
enum class SimdSubOp : uint8_t {
    Barrier = 0,
    Shuffle = 1,
    ShuffleXor = 2,
    ShuffleUp = 3,
    ShuffleDown = 4,
    ShuffleRotateUp = 5,
    ShuffleRotateDown = 6,
    Broadcast = 7,
    BroadcastFirst = 8,
    Sum = 9,
    Product = 10,
    Min = 11,
    Max = 12,
    BitAnd = 13,
    BitOr = 14,
    BitXor = 15,
    All = 16,
    Any = 17,
    Ballot = 18,
    IsFirst = 19,
    PrefixExclSum = 20,
    PrefixInclSum = 21,
    PrefixExclProd = 22,
    PrefixInclProd = 23,
    ShuffleFillUp = 24,
    ShuffleFillDown = 25,
    ActiveMask = 26,
};

/// Bitmask for `Inst::tex_flags` on `TexGather` / `TexSampleEx` / `TexFetchEx` / `TexQueryEx` / `Image*Ex`.
enum TexFlags : uint8_t {
    kTexFlagNone = 0u,
    kTexFlagArray = 1u << 0,    ///< Cat5 `.a` (1DArray, 2DArray, CubeArray)
    kTexFlag3D = 1u << 1,       ///< Cat5 `.3d` (3D, Cube, CubeArray — 3 spatial coords)
    kTexFlagShadow = 1u << 2,   ///< Cat5 `.s` (shadow ref precedes array slice in SRC1!)
    kTexFlagOffset = 1u << 3,   ///< Cat5 `.o` (integer texel offset in SRC2)
    kTexFlagBias = 1u << 4,     ///< Cat5 `samb` (float LOD bias in SRC2)
    kTexFlagLod = 1u << 5,      ///< Cat5 `saml` / `isaml` (explicit LOD in SRC2)
    kTexFlagGrad = 1u << 6,     ///< Cat5 `samgq` (explicit ddx/ddy gradients)
    kTexFlagBindless = 1u << 7, ///< Bindless descriptor index passed as trailing operand
};

/// Interpolation mode for `Op::InterpVarying` (Apple6-8 pull-model interpolation).
enum class InterpMode : uint8_t {
    PerspCenter = 0,
    PerspCentroid = 1,
    PerspSample = 2,
    PerspAtOffset = 3,
    LinearCenter = 4,
    LinearCentroid = 5,
    LinearSample = 6,
    LinearAtOffset = 7,
};

/// Sub-operation selector for `Op::BitOp`.
enum class BitSubOp : uint8_t {
    Popcount = 0,
    Clz = 1,
    Ctz = 2,
    ReverseBits = 3,
    Bswap = 4,
    Fshl = 5,
    ExtractBits = 6,
    InsertBits = 7,
    MulHi = 8,
};

/// Sub-operation selector for `Op::StageOutput`.
enum class StageOutputKind : uint8_t {
    Varying = 0,
    Position = 1,
    PointSize = 2,
    Layer = 3,
    Viewport = 4,
    ClipDistance = 5,
    Depth = 6,
    SampleMask = 7,
};

/// Sub-operation selector for `Op::TexQueryEx`.
enum class TexQuerySubOp : uint8_t {
    GetSize = 0, ///< Cat5 `getsize`: (w, h, d_or_layers, ?)
    GetInfo = 1, ///< Cat5 `getinfo`: (fmt, order, mip_levels, sample_count)
    GetLod = 2,  ///< Cat5 `getlod`: (clamped, unclamped)
    GetBuf = 3,  ///< Cat5 `getbuf`: buffer element count
    ResInfo = 4, ///< Cat6 `resinfo.b`: UAV (w, h, d)
};

/// Sub-operation selector for `Op::AtomicGlobal` / `Op::AtomicLocal` / `Op::AtomicImage` width/type.
enum class AtomicTypeMode : uint8_t {
    U32 = 0,
    S32 = 1,
    U64 = 2, ///< 2 consecutive 32-bit regs (lo, hi); A750 native `u64` atomic!
    F32 = 3, ///< Lowered via `atomic.{g,l}.cmpxchg` CAS loop!
};

enum class Op : uint8_t {
    ConstF16,
    ConstF32,
    ConstU32,
    Param,
    StageInput,
    StageOutput,
    SysValue,
    Mov,

    FAdd,
    FSub,
    FMul,
    FDiv,
    FMad,
    FMin,
    FMax,
    FNeg,
    FAbs,
    FRcp,
    FRsq,
    FExp2,
    FLog2,
    FSqrt,
    FSin,
    FCos,
    FFloor,
    FCeil,
    FTrunc,
    FSat,
    FCmp,

    IAdd,
    ISub,
    IMul,
    UDiv,
    SDiv,
    URem,
    SRem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    AShr,
    ICmp,
    Select,

    FPExt,
    FPTrunc,
    SExt,
    ZExt,
    ITrunc,
    SIToFP,
    UIToFP,
    FPToSI,
    FPToUI,

    PtrAddImm,
    PtrAdd,
    LoadGlobal,
    StoreGlobal,
    LoadLocal,
    StoreLocal,
    Barrier,
    TexSample2D,
    TexSample2DLod,
    TexSample3D,
    TexSample3DLod,
    TexFetch2D,
    TexSize2D,
    TexInfo2D,
    DerivX,
    DerivY,
    ColorFetch,
    ColorStore,
    ImageLoad2D,
    ImageStore2D,
    ImageblockRead,
    ImageblockWrite,
    AtomicGlobal,
    AtomicLocal,
    AtomicImage,
    MemFence,
    QuadOp,
    SimdOp,
    TexGather,
    TexSampleEx,
    TexFetchEx,
    TexQueryEx,
    ImageLoadEx,
    ImageStoreEx,
    InterpVarying,
    BitOp,
    FRndne,
    RayIntersect, ///< Native A750 Cat6 `ray_intersection` (0x0e): ops={bvh_ptr, node_idx, ox,oy,oz,tmin, dx,dy,dz,tmax, flags_mask}; defs={vector_defs[0..3], vector_def4}
    RogLock,
    RogUnlock,
    Discard,
    Label,
    Branch,
    CondBranch,
    Return,
};

/// Compact inline-first operand list for `Inst::operands` (24 B, same size as `std::vector`).
/// Stores up to 4 operands inline with zero heap allocation (covers >99% of SSA ops) and
/// seamlessly grows onto the heap for wide instructions such as `TexSampleEx` / `RayIntersect`.
struct SmallOperands {
    static constexpr uint32_t kInlineCap = 4u;
    uint32_t count_ = 0u;
    uint32_t cap_ = kInlineCap;
    union Storage {
        uint32_t inl[kInlineCap];
        uint32_t* heap;
        constexpr Storage() noexcept : inl{0u, 0u, 0u, 0u} {}
    } storage_;

    SmallOperands() noexcept = default;
    SmallOperands(std::initializer_list<uint32_t> il) { assign_range(il.begin(), il.size()); }
    SmallOperands(const std::vector<uint32_t>& v) { assign_range(v.data(), v.size()); }
    SmallOperands(const SmallOperands& o) { assign_range(o.data(), o.count_); }
    SmallOperands(SmallOperands&& o) noexcept : count_(o.count_), cap_(o.cap_) {
        if (o.is_heap()) {
            storage_.heap = o.storage_.heap;
            o.count_ = 0u;
            o.cap_ = kInlineCap;
        } else {
            for (uint32_t i = 0u; i < count_; ++i) storage_.inl[i] = o.storage_.inl[i];
            o.count_ = 0u;
        }
    }
    ~SmallOperands() {
        if (is_heap()) delete[] storage_.heap;
    }

    SmallOperands& operator=(const SmallOperands& o) {
        if (this == &o) return *this;
        assign_range(o.data(), o.count_);
        return *this;
    }
    SmallOperands& operator=(SmallOperands&& o) noexcept {
        if (this == &o) return *this;
        if (is_heap()) delete[] storage_.heap;
        count_ = o.count_;
        cap_ = o.cap_;
        if (o.is_heap()) {
            storage_.heap = o.storage_.heap;
            o.count_ = 0u;
            o.cap_ = kInlineCap;
        } else {
            for (uint32_t i = 0u; i < count_; ++i) storage_.inl[i] = o.storage_.inl[i];
            o.count_ = 0u;
        }
        return *this;
    }
    SmallOperands& operator=(std::initializer_list<uint32_t> il) {
        assign_range(il.begin(), il.size());
        return *this;
    }
    SmallOperands& operator=(const std::vector<uint32_t>& v) {
        assign_range(v.data(), v.size());
        return *this;
    }

    bool is_heap() const noexcept { return cap_ > kInlineCap; }
    uint32_t* data() noexcept { return is_heap() ? storage_.heap : storage_.inl; }
    const uint32_t* data() const noexcept { return is_heap() ? storage_.heap : storage_.inl; }
    size_t size() const noexcept { return count_; }
    bool empty() const noexcept { return count_ == 0u; }
    void clear() noexcept { count_ = 0u; }
    uint32_t& operator[](size_t i) noexcept { return data()[i]; }
    const uint32_t& operator[](size_t i) const noexcept { return data()[i]; }
    uint32_t& back() noexcept { return data()[count_ - 1u]; }
    const uint32_t& back() const noexcept { return data()[count_ - 1u]; }
    uint32_t* begin() noexcept { return data(); }
    uint32_t* end() noexcept { return data() + count_; }
    const uint32_t* begin() const noexcept { return data(); }
    const uint32_t* end() const noexcept { return data() + count_; }

    void push_back(uint32_t v) {
        if (count_ == cap_) {
            const uint32_t new_cap = cap_ * 2u;
            uint32_t* nb = new uint32_t[new_cap];
            const uint32_t* cur = data();
            for (uint32_t i = 0u; i < count_; ++i) nb[i] = cur[i];
            if (is_heap()) delete[] storage_.heap;
            storage_.heap = nb;
            cap_ = new_cap;
        }
        data()[count_++] = v;
    }

  private:
    void assign_range(const uint32_t* src, size_t n) {
        if (n > cap_) {
            uint32_t new_cap = kInlineCap;
            while (new_cap < n) new_cap *= 2u;
            uint32_t* nb = new uint32_t[new_cap];
            if (is_heap()) delete[] storage_.heap;
            storage_.heap = nb;
            cap_ = new_cap;
        }
        uint32_t* dst = data();
        for (size_t i = 0u; i < n; ++i) dst[i] = src[i];
        count_ = static_cast<uint32_t>(n);
    }
};

struct Inst {
    uint32_t id = 0;
    Op op = Op::Return;
    ValueType type = ValueType::Void;
    SmallOperands operands;
    std::array<uint32_t, 4> vector_defs{};
    uint32_t vector_def4 = 0;  // 5th scalar output vreg (e.g. Op::RayIntersect dst[4] = bary v / child3)
    uint64_t imm_bits = 0;
    int32_t offset_bytes = 0;
    uint32_t param_index = 0;
    uint32_t aux_id = 0;       // label ID or false-target label ID
    uint8_t slot = 0;          // tex/vfd/vpc/mrt slot
    uint8_t comp = 0;          // component (0..3), CmpPred, or AtomicOp code
    uint8_t aux_slot = 0;      // sampler slot or true-target label
    uint8_t subop = 0;         // QuadSubOp / SimdSubOp / BitSubOp / StageOutputKind / TexQuerySubOp / AtomicTypeMode / dim
    uint8_t tex_flags = 0;     // TexFlags bitmask (Array, 3D, Shadow, Offset, Bias, Lod, Grad, Bindless)
    uint8_t interp_mode = 0;   // InterpMode for Op::InterpVarying
    bool flag = false;         // flat varying, position output, unsigned/signed cmp, cmpxchg_weak, or sysval kind
    bool noperspective = false; // linear (air.no_perspective) fragment varying interpolation
    SysValueKind sysval = SysValueKind::None;
    bool fast_math = false;
    bool dead = false;
};

struct SnapFunction {
    std::string name;
    ShaderStage stage = ShaderStage::Compute;
    std::vector<BindingInfo> bindings;
    std::vector<Inst> insts;
    uint32_t num_vfd_inputs = 0;
    uint32_t num_vpc_varyings = 0;
    bool uses_kill = false;
    bool uses_derivs = false;
    bool uses_imageblock = false;
    uint32_t imageblock_bytes_per_sample = 0;
    uint8_t tile_color_read_mask = 0;
    uint8_t tile_color_write_mask = 0;
    bool uses_rog_attachment = false;
    bool uses_rog_buffer = false;
    bool uses_tile_threadgroup_mem = false;
    bool uses_non_uniform_grid = false;
    bool uses_quad_ops = false;
    bool uses_simd_ops = false;
    bool uses_point_coord = false;
    bool uses_sample_freq = false;
    /// Register colouring in definition order instead of widest / highest degree first (set by
    /// Ir3Codegen::compile for a second pass over a private-memory function that failed the first).
    bool ra_definition_order = false;
    /// `[[max_total_threads_per_threadgroup(N)]]` on a kernel (`air.max_work_group_size`); 0 = none.
    uint32_t max_work_group_size = 0u;
    bool uses_bindless = false;
    bool uses_hw_rt = false;
    uint32_t static_local_mem_bytes = 0;
    /// Private memory (BitcodeAirOptions::private_memory): bytes per thread, and the value holding the
    /// address of this thread's block of private arrays. Spilled values follow the blocks of all threads.
    PrivateMemory private_memory = PrivateMemory::Registers;
    uint32_t private_mem_bytes = 0;
    uint32_t private_mem_addr_id = 0;
    /// Static read-only constant globals (addrspace(2) large arrays/LUTs) materialized into a
    /// per-shader CoherentRo BO so dynamic-indexed loads lower directly to O(1) `ldg` instructions.
    std::vector<uint8_t> const_global_data;
    bool has_unlowered_intrinsic = false;
    /// Callee names of every call the AIR reader could not lower (deduplicated, in first-seen
    /// order). Covers `air.*` intrinsics and anything else that reached the pass-through path,
    /// so a failure report can name the missing intrinsic instead of only raising a flag.
    std::vector<std::string> unlowered_callees;

    /// Metadata for low-PC single-copy outlined helper trampolines emitted by the AIR reader,
    /// enabling context-sensitive liveness in IR3 register allocation so distinct call sites
    /// do not leak live sets across unrelated shader stages.
    struct OutlinedHelperMeta {
        uint32_t entry_label = 0;
        std::vector<uint32_t> return_labels;
        std::vector<uint32_t> out_vregs;
    };
    std::vector<OutlinedHelperMeta> outlined_helpers;

    [[nodiscard]] std::string dump() const;
};

struct SnapModule {
    std::string source_name;
    std::vector<SnapFunction> functions;
};

[[nodiscard]] const char* value_type_name(ValueType t) noexcept;
[[nodiscard]] const char* shader_stage_name(ShaderStage s) noexcept;
[[nodiscard]] const char* op_name(Op op) noexcept;
[[nodiscard]] bool is_half_type(ValueType t) noexcept;
[[nodiscard]] bool is_float_type(ValueType t) noexcept;

} // namespace snapmetal::compiler
