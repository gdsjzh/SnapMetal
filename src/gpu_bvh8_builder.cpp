#include "snapmetal/gpu_bvh8_builder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "snapmetal/a750_context.hpp"
#include "snapmetal/ir3_codegen.hpp"
#include "snapmetal/runtime.hpp"
#include "snapmetal/snap_ir.hpp"

namespace snapmetal::apple8 {

static_assert(offsetof(AccelStructHeader, magic) == 0u);
static_assert(offsetof(AccelStructHeader, is_tlas) == 4u);
static_assert(offsetof(AccelStructHeader, node_count) == 8u);
static_assert(offsetof(AccelStructHeader, prim_count) == 12u);
static_assert(offsetof(AccelStructHeader, nodes_gpu_va) == 16u);
static_assert(offsetof(AccelStructHeader, prims_or_instances_gpu_va) == 24u);
static_assert(offsetof(AccelStructHeader, root_bmin) == 32u);
static_assert(offsetof(AccelStructHeader, root_bmax) == 44u);
static_assert(offsetof(AccelStructHeader, total_bytes) == 56u);
static_assert(offsetof(AccelStructHeader, hw_bvh_gpu_va) == 64u);
static_assert(offsetof(AccelStructHeader, hw_instances_gpu_va) == 72u);
static_assert(offsetof(AccelStructHeader, hw_node_count) == 80u);
static_assert(offsetof(AccelStructHeader, hw_instance_count) == 84u);
static_assert(offsetof(AccelStructHeader, hw_instance_flags) == 88u);
static_assert(offsetof(AccelStructHeader, has_hw_bvh8) == 92u);
static_assert(offsetof(AccelStructHeader, hw_bvh_byte_offset) == 96u);
static_assert(offsetof(AccelStructHeader, hw_instances_byte_offset) == 104u);

static_assert(offsetof(HwBvh8InternalNode, id) == 0u);
static_assert(offsetof(HwBvh8InternalNode, bases) == 4u);
static_assert(offsetof(HwBvh8InternalNode, mantissas) == 10u);
static_assert(offsetof(HwBvh8InternalNode, exponents) == 58u);
static_assert(offsetof(HwBvh8InternalNode, child_count) == 61u);
static_assert(offsetof(HwBvh8InternalNode, type_flags) == 62u);

static_assert(offsetof(HwBvh8LeafNode, id) == 0u);
static_assert(offsetof(HwBvh8LeafNode, coords) == 4u);
static_assert(offsetof(HwBvh8LeafNode, geometry_id) == 40u);
static_assert(offsetof(HwBvh8LeafNode, type_flags) == 60u);

static_assert(offsetof(HwBvh8InstanceDesc, blas_bvh_gpu_va) == 0u);
static_assert(offsetof(HwBvh8InstanceDesc, custom_instance_index) == 8u);
static_assert(offsetof(HwBvh8InstanceDesc, sbt_offset_and_flags) == 12u);
static_assert(offsetof(HwBvh8InstanceDesc, wto_matrix) == 16u);
static_assert(offsetof(HwBvh8InstanceDesc, bvh_offset) == 64u);
static_assert(offsetof(HwBvh8InstanceDesc, otw_matrix) == 80u);

namespace {

inline uint64_t align_up_64(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ull) & ~(a - 1ull);
}

inline uint32_t next_pow2_u32(uint32_t v) noexcept {
    if (v <= 1u) return 1u;
    v--;
    v |= v >> 1u;
    v |= v >> 2u;
    v |= v >> 4u;
    v |= v >> 8u;
    v |= v >> 16u;
    return v + 1u;
}

inline uint32_t f32_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bits_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t float_to_bf16_floor(float f) noexcept {
    const uint32_t u = f32_bits(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return static_cast<uint16_t>(u >> 16u);
    const uint32_t low = u & 0xffffu;
    uint32_t top = u >> 16u;
    if (low != 0u && (u >> 31u) != 0u) top += 1u;
    return static_cast<uint16_t>(top);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    return bits_f32(static_cast<uint32_t>(b) << 16u);
}

inline uint32_t expand_bits_10(uint32_t v) noexcept {
    v &= 0x3ffu;
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

inline uint32_t morton_3d_10bit(float x, float y, float z) noexcept {
    const auto q = [](float t) -> uint32_t {
        if (!(t > 0.0f)) return 0u;
        if (t >= 1.0f) return 1023u;
        return static_cast<uint32_t>(t * 1023.0f);
    };
    return (expand_bits_10(q(x)) << 2u) | (expand_bits_10(q(y)) << 1u) | expand_bits_10(q(z));
}

inline void unpack_affine_rowmajor(const float in[12], bool col_major, float out[12]) noexcept {
    if (!col_major) {
        std::memcpy(out, in, sizeof(float) * 12u);
        return;
    }
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            out[r * 4 + c] = in[c * 3 + r];
        }
    }
}

inline void invert_affine_3x4(const float m[12], float inv[12]) noexcept {
    const float a00 = m[0], a01 = m[1], a02 = m[2], tx = m[3];
    const float a10 = m[4], a11 = m[5], a12 = m[6], ty = m[7];
    const float a20 = m[8], a21 = m[9], a22 = m[10], tz = m[11];

    const float c00 = a11 * a22 - a12 * a21;
    const float c01 = a12 * a20 - a10 * a22;
    const float c02 = a10 * a21 - a11 * a20;
    const float det = a00 * c00 + a01 * c01 + a02 * c02;
    if (std::fabs(det) < 1e-12f) {
        inv[0] = 1.0f; inv[1] = 0.0f; inv[2] = 0.0f; inv[3] = 0.0f;
        inv[4] = 0.0f; inv[5] = 1.0f; inv[6] = 0.0f; inv[7] = 0.0f;
        inv[8] = 0.0f; inv[9] = 0.0f; inv[10] = 1.0f; inv[11] = 0.0f;
        return;
    }
    const float idet = 1.0f / det;
    inv[0] = c00 * idet;
    inv[1] = (a02 * a21 - a01 * a22) * idet;
    inv[2] = (a01 * a12 - a02 * a11) * idet;
    inv[4] = c01 * idet;
    inv[5] = (a00 * a22 - a02 * a20) * idet;
    inv[6] = (a02 * a10 - a00 * a12) * idet;
    inv[8] = c02 * idet;
    inv[9] = (a01 * a20 - a00 * a21) * idet;
    inv[10] = (a00 * a11 - a01 * a10) * idet;
    inv[3] = -(inv[0] * tx + inv[1] * ty + inv[2] * tz);
    inv[7] = -(inv[4] * tx + inv[5] * ty + inv[6] * tz);
    inv[11] = -(inv[8] * tx + inv[9] * ty + inv[10] * tz);
}

inline void transform_point(const float m[12], const float p[3], float out[3]) noexcept {
    out[0] = m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3];
    out[1] = m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7];
    out[2] = m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11];
}

// Compact SnapIR builder emitting clean 1D compute kernels for Adreno 750.
struct IrB {
    compiler::SnapFunction fn;
    uint32_t next_id = 1u;
    uint32_t next_lbl = 1u;

    void begin(const char* name, uint32_t buf_count) {
        fn = compiler::SnapFunction{};
        fn.name = name;
        fn.stage = compiler::ShaderStage::Compute;
        for (uint32_t i = 0u; i < buf_count; ++i) {
            compiler::BindingInfo bi{};
            bi.arg_index = i;
            bi.kind = compiler::BindingKind::Buffer;
            bi.slot = i;
            bi.type = compiler::ValueType::Ptr64;
            bi.name = "b" + std::to_string(i);
            bi.addr_space = (i + 1u == buf_count) ? 2u : 1u;
            fn.bindings.push_back(std::move(bi));
        }
    }

    uint32_t param_ptr(uint32_t slot) {
        auto& i = emit(compiler::Op::Param, compiler::ValueType::Ptr64);
        i.param_index = slot;
        i.slot = slot;
        return i.id;
    }

    compiler::Inst& emit(compiler::Op op, compiler::ValueType ty) {
        compiler::Inst ins{};
        ins.id = next_id++;
        ins.op = op;
        ins.type = ty;
        fn.insts.push_back(std::move(ins));
        return fn.insts.back();
    }

    uint32_t new_lbl() noexcept { return next_lbl++; }
    void label(uint32_t l) {
        auto& i = emit(compiler::Op::Label, compiler::ValueType::Void);
        i.aux_id = l;
    }
    void branch(uint32_t l) {
        auto& i = emit(compiler::Op::Branch, compiler::ValueType::Void);
        i.aux_id = l;
    }
    void cbranch(uint32_t cond, uint32_t t_lbl, uint32_t f_lbl) {
        auto& i = emit(compiler::Op::CondBranch, compiler::ValueType::Void);
        i.operands = {cond};
        i.param_index = t_lbl;
        i.aux_id = f_lbl;
    }
    void ret() { emit(compiler::Op::Return, compiler::ValueType::Void); }

    uint32_t tid_x() {
        auto& i = emit(compiler::Op::SysValue, compiler::ValueType::U32);
        i.sysval = compiler::SysValueKind::ThreadPosX;
        return i.id;
    }
    uint32_t u32(uint32_t v) {
        auto& i = emit(compiler::Op::ConstU32, compiler::ValueType::U32);
        i.imm_bits = v;
        return i.id;
    }
    uint32_t f32(float v) {
        auto& i = emit(compiler::Op::ConstF32, compiler::ValueType::F32);
        i.imm_bits = f32_bits(v);
        return i.id;
    }
    uint32_t op1(compiler::Op op, compiler::ValueType ty, uint32_t a) {
        auto& i = emit(op, ty);
        i.operands = {a};
        return i.id;
    }
    uint32_t op2(compiler::Op op, compiler::ValueType ty, uint32_t a, uint32_t b) {
        auto& i = emit(op, ty);
        i.operands = {a, b};
        return i.id;
    }
    uint32_t sel(compiler::ValueType ty, uint32_t c, uint32_t tv, uint32_t fv) {
        auto& i = emit(compiler::Op::Select, ty);
        i.operands = {c, tv, fv};
        return i.id;
    }
    uint32_t icmp(compiler::CmpPred p, uint32_t a, uint32_t b) {
        auto& i = emit(compiler::Op::ICmp, compiler::ValueType::U32);
        i.operands = {a, b};
        i.comp = static_cast<uint8_t>(p);
        i.flag = true;
        return i.id;
    }
    uint32_t fcmp(compiler::CmpPred p, uint32_t a, uint32_t b) {
        auto& i = emit(compiler::Op::FCmp, compiler::ValueType::U32);
        i.operands = {a, b};
        i.comp = static_cast<uint8_t>(p);
        i.flag = false;
        return i.id;
    }
    uint32_t ptr_off(uint32_t base, uint32_t byte_off) {
        return op2(compiler::Op::PtrAdd, compiler::ValueType::Ptr64, base, byte_off);
    }
    uint32_t ptr_imm(uint32_t base, int32_t off) {
        if (off == 0) return base;
        auto& i = emit(compiler::Op::PtrAddImm, compiler::ValueType::Ptr64);
        i.operands = {base};
        i.offset_bytes = off;
        return i.id;
    }
    uint32_t ld_u32(uint32_t ptr, int32_t off = 0) {
        const uint32_t p = ptr_imm(ptr, off);
        auto& i = emit(compiler::Op::LoadGlobal, compiler::ValueType::U32);
        i.operands = {p};
        return i.id;
    }
    uint32_t ld_f32(uint32_t ptr, int32_t off = 0) {
        const uint32_t p = ptr_imm(ptr, off);
        auto& i = emit(compiler::Op::LoadGlobal, compiler::ValueType::F32);
        i.operands = {p};
        return i.id;
    }
    uint32_t ld_ptr64(uint32_t ptr, int32_t off = 0) {
        const uint32_t p = ptr_imm(ptr, off);
        auto& i = emit(compiler::Op::LoadGlobal, compiler::ValueType::Ptr64);
        i.operands = {p};
        return i.id;
    }
    void st_u32(uint32_t ptr, uint32_t val, int32_t off = 0) {
        const uint32_t p = ptr_imm(ptr, off);
        auto& i = emit(compiler::Op::StoreGlobal, compiler::ValueType::Void);
        i.operands = {p, val};
    }
    void st_f32(uint32_t ptr, uint32_t val, int32_t off = 0) {
        const uint32_t p = ptr_imm(ptr, off);
        auto& i = emit(compiler::Op::StoreGlobal, compiler::ValueType::Void);
        i.operands = {p, val};
    }
    uint32_t add_u(uint32_t a, uint32_t b) { return op2(compiler::Op::IAdd, compiler::ValueType::U32, a, b); }
    uint32_t sub_u(uint32_t a, uint32_t b) { return op2(compiler::Op::ISub, compiler::ValueType::U32, a, b); }
    uint32_t mul_u(uint32_t a, uint32_t b) { return op2(compiler::Op::IMul, compiler::ValueType::U32, a, b); }
    uint32_t and_u(uint32_t a, uint32_t b) { return op2(compiler::Op::BitAnd, compiler::ValueType::U32, a, b); }
    uint32_t or_u(uint32_t a, uint32_t b) { return op2(compiler::Op::BitOr, compiler::ValueType::U32, a, b); }
    uint32_t xor_u(uint32_t a, uint32_t b) { return op2(compiler::Op::BitXor, compiler::ValueType::U32, a, b); }
    uint32_t shl_u(uint32_t a, uint32_t b) { return op2(compiler::Op::Shl, compiler::ValueType::U32, a, b); }
    uint32_t shr_u(uint32_t a, uint32_t b) { return op2(compiler::Op::Shr, compiler::ValueType::U32, a, b); }
    uint32_t add_f(uint32_t a, uint32_t b) { return op2(compiler::Op::FAdd, compiler::ValueType::F32, a, b); }
    uint32_t sub_f(uint32_t a, uint32_t b) { return op2(compiler::Op::FSub, compiler::ValueType::F32, a, b); }
    uint32_t mul_f(uint32_t a, uint32_t b) { return op2(compiler::Op::FMul, compiler::ValueType::F32, a, b); }
    uint32_t div_f(uint32_t a, uint32_t b) { return op2(compiler::Op::FDiv, compiler::ValueType::F32, a, b); }
    uint32_t min_f(uint32_t a, uint32_t b) { return op2(compiler::Op::FMin, compiler::ValueType::F32, a, b); }
    uint32_t max_f(uint32_t a, uint32_t b) { return op2(compiler::Op::FMax, compiler::ValueType::F32, a, b); }
    uint32_t clamp_u(uint32_t v, uint32_t lo, uint32_t hi) {
        const uint32_t v_lo = sel(compiler::ValueType::U32, icmp(compiler::CmpPred::Lt, v, lo), lo, v);
        return sel(compiler::ValueType::U32, icmp(compiler::CmpPred::Gt, v_lo, hi), hi, v_lo);
    }
    uint32_t clamp_s(uint32_t v, uint32_t lo, uint32_t hi) {
        // Safe unsigned/signed compare using biased shift for [-2^30, 2^30].
        const uint32_t b = u32(0x80000000u);
        const uint32_t vu = xor_u(v, b);
        const uint32_t lou = xor_u(lo, b);
        const uint32_t hiu = xor_u(hi, b);
        const uint32_t t = sel(compiler::ValueType::U32, icmp(compiler::CmpPred::Lt, vu, lou), lo, v);
        const uint32_t tu = xor_u(t, b);
        return sel(compiler::ValueType::U32, icmp(compiler::CmpPred::Gt, tu, hiu), hi, t);
    }
    uint32_t mov_u(uint32_t v) { return op1(compiler::Op::Mov, compiler::ValueType::U32, v); }
    uint32_t mov_f(uint32_t v) { return op1(compiler::Op::Mov, compiler::ValueType::F32, v); }

    void guard_tid_lt(uint32_t tx, uint32_t count, uint32_t lbl_exit) {
        const uint32_t ok = icmp(compiler::CmpPred::Lt, tx, count);
        const uint32_t lbl_body = new_lbl();
        cbranch(ok, lbl_body, lbl_exit);
        label(lbl_body);
    }

    void store_aabb(uint32_t ptr, const uint32_t bmin[3], const uint32_t bmax[3]) {
        st_f32(ptr, bmin[0], 0);
        st_f32(ptr, bmin[1], 4);
        st_f32(ptr, bmin[2], 8);
        st_u32(ptr, u32(0u), 12);
        st_f32(ptr, bmax[0], 16);
        st_f32(ptr, bmax[1], 20);
        st_f32(ptr, bmax[2], 24);
        st_u32(ptr, u32(0u), 28);
    }

    uint32_t expand_bits10(uint32_t v) {
        uint32_t x = and_u(v, u32(0x3ffu));
        x = and_u(mul_u(x, u32(0x00010001u)), u32(0xFF0000FFu));
        x = and_u(mul_u(x, u32(0x00000101u)), u32(0x0F00F00Fu));
        x = and_u(mul_u(x, u32(0x00000011u)), u32(0xC30C30C3u));
        x = and_u(mul_u(x, u32(0x00000005u)), u32(0x49249249u));
        return x;
    }

    uint32_t f32_to_bf16_floor(uint32_t f_val) {
        const uint32_t u = mov_u(f_val);
        const uint32_t top = shr_u(u, u32(16u));
        const uint32_t low = and_u(u, u32(0xffffu));
        const uint32_t neg = shr_u(u, u32(31u));
        const uint32_t bump = and_u(icmp(compiler::CmpPred::Ne, low, u32(0u)),
                                    icmp(compiler::CmpPred::Ne, neg, u32(0u)));
        const uint32_t is_inf = icmp(compiler::CmpPred::Eq, and_u(u, u32(0x7f800000u)), u32(0x7f800000u));
        const uint32_t floored = sel(compiler::ValueType::U32, bump, add_u(top, u32(1u)), top);
        return sel(compiler::ValueType::U32, is_inf, top, floored);
    }

    void copy_dwords(uint32_t src_p, uint32_t dst_p, uint32_t count) {
        for (uint32_t d = 0u; d < count; ++d) {
            st_u32(dst_p, ld_u32(src_p, static_cast<int32_t>(d * 4u)),
                   static_cast<int32_t>(d * 4u));
        }
    }
};

struct TriEmitParams {
    uint32_t prim_count;
    uint32_t prim_base;
    uint32_t geom_id;
    uint32_t vertex_stride;
    uint32_t index_type; // 0=none, 1=u16, 2=u32
    uint32_t has_transform;
    uint32_t leaf_type_flags;
    uint32_t transform_col_major;
};

struct AabbEmitParams {
    uint32_t prim_count;
    uint32_t prim_base;
    uint32_t geom_id;
    uint32_t aabb_stride;
    uint32_t leaf_type_flags;
    uint32_t pad[3];
};

struct TlasEmitParams {
    uint32_t inst_count;
    uint32_t pad[3];
};

struct ReduceParams {
    uint32_t in_count;
    uint32_t pad[3];
};

struct MortonParams {
    uint32_t prim_count;
    uint32_t sort_count;
    uint32_t pad[2];
};

struct BitonicParams {
    uint32_t sort_count;
    uint32_t k;
    uint32_t j;
    uint32_t pad;
};

struct ScatterParams {
    uint32_t prim_count;
    uint32_t pad[3];
};

struct LevelParams {
    uint32_t child_count;
    uint32_t first_child_node_id;
    uint32_t is_tlas;
    uint32_t node_count;
};

struct HeaderParams {
    uint32_t is_tlas;
    uint32_t prim_count;
    uint32_t dst_va_lo;
    uint32_t dst_va_hi;
    uint32_t hw_bvh_off;
    uint32_t hw_inst_off;
    uint32_t hw_node_count;
    uint32_t hw_inst_count;
    uint32_t hw_inst_flags;
    uint32_t total_bytes_lo;
    uint32_t total_bytes_hi;
    uint32_t pad;
};

struct CopyCompactParams {
    uint32_t total_dwords;
    uint32_t src_va_lo;
    uint32_t src_va_hi;
    uint32_t dst_va_lo;
    uint32_t dst_va_hi;
    uint32_t pad[3];
};

// 1. Triangle leaf emitter (supports indexed u16/u32 & optional 3x4 affine transform).
compiler::SnapFunction make_emit_tri_leaves_cs() {
    IrB b;
    b.begin("bvh8_emit_tri_leaves_cs", 6u);
    const uint32_t vb = b.param_ptr(0u);
    const uint32_t ib = b.param_ptr(1u);
    const uint32_t tb = b.param_ptr(2u);
    const uint32_t out_leaves = b.param_ptr(3u);
    const uint32_t out_aabbs = b.param_ptr(4u);
    const uint32_t params = b.param_ptr(5u);

    const uint32_t prim_count = b.ld_u32(params, 0);
    const uint32_t prim_base = b.ld_u32(params, 4);
    const uint32_t geom_id = b.ld_u32(params, 8);
    const uint32_t vstride = b.ld_u32(params, 12);
    const uint32_t idx_type = b.ld_u32(params, 16);
    const uint32_t has_xform = b.ld_u32(params, 20);
    const uint32_t leaf_tf = b.ld_u32(params, 24);
    const uint32_t col_major = b.ld_u32(params, 28);

    const uint32_t tx = b.tid_x();
    const uint32_t lbl_exit = b.new_lbl();
    b.guard_tid_lt(tx, prim_count, lbl_exit);

    const uint32_t dst_idx = b.add_u(prim_base, tx);
    const uint32_t leaf_ptr = b.ptr_off(out_leaves, b.mul_u(dst_idx, b.u32(64u)));
    const uint32_t aabb_ptr = b.ptr_off(out_aabbs, b.mul_u(dst_idx, b.u32(32u)));
    const uint32_t base_i = b.mul_u(tx, b.u32(3u));
    const uint32_t is_u16 = b.icmp(compiler::CmpPred::Eq, idx_type, b.u32(1u));
    const uint32_t is_u32 = b.icmp(compiler::CmpPred::Eq, idx_type, b.u32(2u));
    const uint32_t xf_on = b.icmp(compiler::CmpPred::Ne, has_xform, b.u32(0u));
    const uint32_t cm_on = b.icmp(compiler::CmpPred::Ne, col_major, b.u32(0u));

    b.st_u32(leaf_ptr, tx, 0);
    uint32_t bmin[3]{}, bmax[3]{};

    for (uint32_t v = 0u; v < 3u; ++v) {
        const uint32_t lin_i = b.add_u(base_i, b.u32(v));
        // Aligned 32-bit load for u16 index: word = lin_i >> 1, shift = (lin_i & 1) * 16.
        const uint32_t u16_w = b.ld_u32(b.ptr_off(ib, b.mul_u(b.shr_u(lin_i, b.u32(1u)), b.u32(4u))));
        const uint32_t u16_sh = b.shl_u(b.and_u(lin_i, b.u32(1u)), b.u32(4u));
        const uint32_t idx16 = b.and_u(b.shr_u(u16_w, u16_sh), b.u32(0xffffu));
        const uint32_t idx32 = b.ld_u32(b.ptr_off(ib, b.mul_u(lin_i, b.u32(4u))));
        const uint32_t vidx = b.sel(compiler::ValueType::U32, is_u32, idx32,
                                    b.sel(compiler::ValueType::U32, is_u16, idx16, lin_i));
        const uint32_t vp = b.ptr_off(vb, b.mul_u(vidx, vstride));
        const uint32_t px = b.ld_f32(vp, 0);
        const uint32_t py = b.ld_f32(vp, 4);
        const uint32_t pz = b.ld_f32(vp, 8);

        uint32_t out_p[3]{};
        for (uint32_t r = 0u; r < 3u; ++r) {
            // Load row r (row-major vs column-major) from tb.
            uint32_t row[4]{};
            for (uint32_t c = 0u; c < 4u; ++c) {
                const int32_t rm_off = static_cast<int32_t>((r * 4u + c) * 4u);
                const int32_t cm_off = static_cast<int32_t>((c * 3u + r) * 4u);
                row[c] = b.sel(compiler::ValueType::F32, cm_on, b.ld_f32(tb, cm_off), b.ld_f32(tb, rm_off));
            }
            const uint32_t tp = b.add_f(b.add_f(b.mul_f(row[0], px), b.mul_f(row[1], py)),
                                        b.add_f(b.mul_f(row[2], pz), row[3]));
            const uint32_t orig_c = (r == 0u) ? px : ((r == 1u) ? py : pz);
            out_p[r] = b.sel(compiler::ValueType::F32, xf_on, tp, orig_c);
            b.st_f32(leaf_ptr, out_p[r], static_cast<int32_t>(4u + (v * 3u + r) * 4u));
            if (v == 0u) {
                bmin[r] = out_p[r];
                bmax[r] = out_p[r];
            } else {
                bmin[r] = b.min_f(bmin[r], out_p[r]);
                bmax[r] = b.max_f(bmax[r], out_p[r]);
            }
        }
    }

    b.st_u32(leaf_ptr, geom_id, 40);
    b.st_u32(leaf_ptr, b.u32(0u), 44);
    b.st_u32(leaf_ptr, b.u32(0u), 48);
    b.st_u32(leaf_ptr, b.u32(0u), 52);
    b.st_u32(leaf_ptr, b.u32(0u), 56);
    b.st_u32(leaf_ptr, leaf_tf, 60);
    b.store_aabb(aabb_ptr, bmin, bmax);

    b.label(lbl_exit);
    b.ret();
    return b.fn;
}

// 2. AABB leaf emitter.
compiler::SnapFunction make_emit_aabb_leaves_cs() {
    IrB b;
    b.begin("bvh8_emit_aabb_leaves_cs", 4u);
    const uint32_t ab = b.param_ptr(0u);
    const uint32_t out_leaves = b.param_ptr(1u);
    const uint32_t out_aabbs = b.param_ptr(2u);
    const uint32_t params = b.param_ptr(3u);

    const uint32_t prim_count = b.ld_u32(params, 0);
    const uint32_t prim_base = b.ld_u32(params, 4);
    const uint32_t geom_id = b.ld_u32(params, 8);
    const uint32_t stride = b.ld_u32(params, 12);
    const uint32_t leaf_tf = b.ld_u32(params, 16);

    const uint32_t tx = b.tid_x();
    const uint32_t lbl_exit = b.new_lbl();
    b.guard_tid_lt(tx, prim_count, lbl_exit);

    const uint32_t dst_idx = b.add_u(prim_base, tx);
    const uint32_t src_p = b.ptr_off(ab, b.mul_u(tx, stride));
    const uint32_t leaf_ptr = b.ptr_off(out_leaves, b.mul_u(dst_idx, b.u32(64u)));
    const uint32_t aabb_ptr = b.ptr_off(out_aabbs, b.mul_u(dst_idx, b.u32(32u)));

    uint32_t bmin[3]{}, bmax[3]{};
    b.st_u32(leaf_ptr, tx, 0);
    for (uint32_t a = 0u; a < 3u; ++a) {
        bmin[a] = b.ld_f32(src_p, static_cast<int32_t>(a * 4u));
        bmax[a] = b.ld_f32(src_p, static_cast<int32_t>(12u + a * 4u));
        b.st_f32(leaf_ptr, bmin[a], static_cast<int32_t>(4u + a * 4u));
        b.st_f32(leaf_ptr, bmax[a], static_cast<int32_t>(16u + a * 4u));
        b.st_f32(leaf_ptr, b.f32(0.0f), static_cast<int32_t>(28u + a * 4u));
    }
    b.st_u32(leaf_ptr, geom_id, 40);
    b.st_u32(leaf_ptr, b.u32(0u), 44);
    b.st_u32(leaf_ptr, b.u32(0u), 48);
    b.st_u32(leaf_ptr, b.u32(0u), 52);
    b.st_u32(leaf_ptr, b.u32(0u), 56);
    b.st_u32(leaf_ptr, leaf_tf, 60);
    b.store_aabb(aabb_ptr, bmin, bmax);

    b.label(lbl_exit);
    b.ret();
    return b.fn;
}

// 3. TLAS instance leaf emitter (reads staged HwBvh8InstanceDesc[128B] and BLAS root AABB on GPU!).
compiler::SnapFunction make_emit_tlas_leaves_cs() {
    IrB b;
    b.begin("bvh8_emit_tlas_leaves_cs", 4u);
    const uint32_t inst_buf = b.param_ptr(0u);
    const uint32_t out_leaves = b.param_ptr(1u);
    const uint32_t out_aabbs = b.param_ptr(2u);
    const uint32_t params = b.param_ptr(3u);

    const uint32_t inst_count = b.ld_u32(params, 0);
    const uint32_t tx = b.tid_x();
    const uint32_t lbl_exit = b.new_lbl();
    b.guard_tid_lt(tx, inst_count, lbl_exit);

    const uint32_t ip = b.ptr_off(inst_buf, b.mul_u(tx, b.u32(128u)));
    const uint32_t leaf_ptr = b.ptr_off(out_leaves, b.mul_u(tx, b.u32(64u)));
    const uint32_t aabb_ptr = b.ptr_off(out_aabbs, b.mul_u(tx, b.u32(32u)));

    const uint32_t blas_bvh_va = b.ld_ptr64(ip, 0);
    const uint32_t user_id = b.ld_u32(ip, 8);
    const uint32_t bvh_off = b.ld_u32(ip, 64);
    const uint32_t neg_off = b.sub_u(b.u32(0u), bvh_off);
    const uint32_t blas_hdr = b.ptr_off(blas_bvh_va, neg_off);

    // Load BLAS root_bmin (offset 32) and root_bmax (offset 44) directly on GPU.
    uint32_t lmin[3]{}, lmax[3]{};
    for (uint32_t a = 0u; a < 3u; ++a) {
        lmin[a] = b.ld_f32(blas_hdr, static_cast<int32_t>(32u + a * 4u));
        lmax[a] = b.ld_f32(blas_hdr, static_cast<int32_t>(44u + a * 4u));
    }

    // Transform local AABB via otw_matrix (offset 80, 3x4 row-major) using min/max interval arithmetic.
    uint32_t wmin[3]{}, wmax[3]{};
    for (uint32_t r = 0u; r < 3u; ++r) {
        const int32_t roff = static_cast<int32_t>(80u + r * 16u);
        const uint32_t t = b.ld_f32(ip, roff + 12);
        uint32_t lo = t;
        uint32_t hi = t;
        for (uint32_t c = 0u; c < 3u; ++c) {
            const uint32_t m = b.ld_f32(ip, roff + static_cast<int32_t>(c * 4u));
            const uint32_t a0 = b.mul_f(m, lmin[c]);
            const uint32_t a1 = b.mul_f(m, lmax[c]);
            lo = b.add_f(lo, b.min_f(a0, a1));
            hi = b.add_f(hi, b.max_f(a0, a1));
        }
        wmin[r] = lo;
        wmax[r] = hi;
    }

    b.st_u32(leaf_ptr, tx, 0);
    for (uint32_t a = 0u; a < 3u; ++a) {
        b.st_f32(leaf_ptr, wmin[a], static_cast<int32_t>(4u + a * 4u));
        b.st_f32(leaf_ptr, wmax[a], static_cast<int32_t>(16u + a * 4u));
    }
    const uint32_t inst_meta = b.ld_u32(ip, 68);
    const uint32_t inst_mask = b.and_u(inst_meta, b.u32(0xffu));
    const uint32_t inst_opts = b.and_u(b.shr_u(inst_meta, b.u32(8u)), b.u32(0xffu));
    const uint32_t blas_flags = b.ld_u32(blas_hdr, 88);
    const uint32_t force_opaque =
        b.icmp(compiler::CmpPred::Ne, b.and_u(inst_opts, b.u32(kHwInstanceAllOpaque)), b.u32(0u));
    const uint32_t force_non_opaque =
        b.icmp(compiler::CmpPred::Ne, b.and_u(inst_opts, b.u32(kHwInstanceAllNonOpaque)), b.u32(0u));
    const uint32_t op_flags =
        b.or_u(b.and_u(blas_flags, b.u32(~kHwInstanceAllNonOpaque)), b.u32(kHwInstanceAllOpaque));
    const uint32_t nonop_flags =
        b.or_u(b.and_u(blas_flags, b.u32(~kHwInstanceAllOpaque)), b.u32(kHwInstanceAllNonOpaque));
    const uint32_t eff_flags = b.sel(compiler::ValueType::U32, force_opaque, op_flags,
                                     b.sel(compiler::ValueType::U32, force_non_opaque, nonop_flags,
                                           blas_flags));
    const uint32_t mask_and_flags = b.or_u(b.shl_u(inst_mask, b.u32(8u)),
                                           b.and_u(eff_flags, b.u32(0xffu)));
    b.st_u32(leaf_ptr, mask_and_flags, 28);
    b.st_u32(leaf_ptr, b.u32(0u), 32);
    b.st_u32(leaf_ptr, b.u32(0u), 36);
    b.st_u32(leaf_ptr, user_id, 40);
    b.st_u32(leaf_ptr, b.u32(0u), 44);
    b.st_u32(leaf_ptr, b.u32(0u), 48);
    b.st_u32(leaf_ptr, b.u32(0u), 52);
    b.st_u32(leaf_ptr, b.u32(0u), 56);
    b.st_u32(leaf_ptr, b.u32(kHwNodeTypeLeaf | kHwNodeTypeTlas), 60);
    b.store_aabb(aabb_ptr, wmin, wmax);

    b.label(lbl_exit);
    b.ret();
    return b.fn;
}

// 4. 8-to-1 global AABB reduction pass.
compiler::SnapFunction make_bounds_reduce_cs() {
    IrB b;
    b.begin("bvh8_bounds_reduce_cs", 3u);
    const uint32_t in_aabbs = b.param_ptr(0u);
    const uint32_t out_aabbs = b.param_ptr(1u);
    const uint32_t params = b.param_ptr(2u);

    const uint32_t in_count = b.ld_u32(params, 0);
    const uint32_t out_count = b.shr_u(b.add_u(in_count, b.u32(7u)), b.u32(3u));
    const uint32_t tx = b.tid_x();
    const uint32_t lbl_exit = b.new_lbl();
    b.guard_tid_lt(tx, out_count, lbl_exit);

    const uint32_t base_i = b.shl_u(tx, b.u32(3u));
    const uint32_t p0 = b.ptr_off(in_aabbs, b.mul_u(base_i, b.u32(32u)));
    uint32_t bmin[3]{}, bmax[3]{};
    for (uint32_t a = 0u; a < 3u; ++a) {
        bmin[a] = b.ld_f32(p0, static_cast<int32_t>(a * 4u));
        bmax[a] = b.ld_f32(p0, static_cast<int32_t>(16u + a * 4u));
    }
    for (uint32_t k = 1u; k < 8u; ++k) {
        const uint32_t idx = b.add_u(base_i, b.u32(k));
        const uint32_t valid = b.icmp(compiler::CmpPred::Lt, idx, in_count);
        const uint32_t safe_idx = b.sel(compiler::ValueType::U32, valid, idx, base_i);
        const uint32_t pk = b.ptr_off(in_aabbs, b.mul_u(safe_idx, b.u32(32u)));
        for (uint32_t a = 0u; a < 3u; ++a) {
            bmin[a] = b.min_f(bmin[a], b.ld_f32(pk, static_cast<int32_t>(a * 4u)));
            bmax[a] = b.max_f(bmax[a], b.ld_f32(pk, static_cast<int32_t>(16u + a * 4u)));
        }
    }
    b.store_aabb(b.ptr_off(out_aabbs, b.mul_u(tx, b.u32(32u))), bmin, bmax);

    b.label(lbl_exit);
    b.ret();
    return b.fn;
}

// 5. 30-bit Morton code generator (pads [prim_count..sort_count-1] with 0xFFFFFFFF).
compiler::SnapFunction make_morton_cs() {
    IrB b;
    b.begin("bvh8_morton_cs", 4u);
    const uint32_t in_aabbs = b.param_ptr(0u);
    const uint32_t scene_b = b.param_ptr(1u);
    const uint32_t out_morton = b.param_ptr(2u);
    const uint32_t params = b.param_ptr(3u);

    const uint32_t prim_count = b.ld_u32(params, 0);
    const uint32_t sort_count = b.ld_u32(params, 4);
    const uint32_t tx = b.tid_x();
    const uint32_t lbl_exit = b.new_lbl();
    b.guard_tid_lt(tx, sort_count, lbl_exit);

    const uint32_t in_range = b.icmp(compiler::CmpPred::Lt, tx, prim_count);
    const uint32_t safe_i = b.sel(compiler::ValueType::U32, in_range, tx, b.u32(0u));
    const uint32_t ap = b.ptr_off(in_aabbs, b.mul_u(safe_i, b.u32(32u)));
    const uint32_t mp = b.ptr_off(out_morton, b.mul_u(tx, b.u32(8u)));

    uint32_t q[3]{};
    for (uint32_t a = 0u; a < 3u; ++a) {
        const uint32_t smin = b.ld_f32(scene_b, static_cast<int32_t>(a * 4u));
        const uint32_t smax = b.ld_f32(scene_b, static_cast<int32_t>(16u + a * 4u));
        const uint32_t span = b.max_f(b.sub_f(smax, smin), b.f32(1e-6f));
        const uint32_t lo = b.ld_f32(ap, static_cast<int32_t>(a * 4u));
        const uint32_t hi = b.ld_f32(ap, static_cast<int32_t>(16u + a * 4u));
        const uint32_t c = b.mul_f(b.add_f(lo, hi), b.f32(0.5f));
        const uint32_t t = b.min_f(b.max_f(b.div_f(b.sub_f(c, smin), span), b.f32(0.0f)), b.f32(1.0f));
        const uint32_t scaled = b.mul_f(t, b.f32(1023.0f));
        q[a] = b.clamp_u(b.op1(compiler::Op::FPToUI, compiler::ValueType::U32, scaled),
                         b.u32(0u), b.u32(1023u));
    }
    const uint32_t code = b.or_u(b.shl_u(b.expand_bits10(q[0]), b.u32(2u)),
                                 b.or_u(b.shl_u(b.expand_bits10(q[1]), b.u32(1u)),
                                        b.expand_bits10(q[2])));
    const uint32_t final_code = b.sel(compiler::ValueType::U32, in_range, code, b.u32(0xffffffffu));
    b.st_u32(mp, final_code, 0);
    b.st_u32(mp, tx, 4);

    b.label(lbl_exit);
    b.ret();
    return b.fn;
}

// 6. Race-free bitonic compare-swap step on `{code, prim_idx}` pairs.
compiler::SnapFunction make_bitonic_step_cs() {
    IrB b;
    b.begin("bvh8_bitonic_step_cs", 2u);
    const uint32_t mbuf = b.param_ptr(0u);
    const uint32_t params = b.param_ptr(1u);

    const uint32_t sort_count = b.ld_u32(params, 0);
    const uint32_t k = b.ld_u32(params, 4);
    const uint32_t j = b.ld_u32(params, 8);
    const uint32_t tx = b.tid_x();
    const uint32_t lbl_exit = b.new_lbl();
    b.guard_tid_lt(tx, sort_count, lbl_exit);

    const uint32_t ixj = b.xor_u(tx, j);
    const uint32_t do_pair = b.icmp(compiler::CmpPred::Gt, ixj, tx);
    const uint32_t lbl_swap = b.new_lbl();
    b.cbranch(do_pair, lbl_swap, lbl_exit);
    b.label(lbl_swap);

    const uint32_t pi = b.ptr_off(mbuf, b.mul_u(tx, b.u32(8u)));
    const uint32_t pj = b.ptr_off(mbuf, b.mul_u(ixj, b.u32(8u)));
    const uint32_t ci = b.ld_u32(pi, 0);
    const uint32_t ii = b.ld_u32(pi, 4);
    const uint32_t cj = b.ld_u32(pj, 0);
    const uint32_t ij = b.ld_u32(pj, 4);
    const uint32_t asc = b.icmp(compiler::CmpPred::Eq, b.and_u(tx, k), b.u32(0u));
    const uint32_t gt = b.icmp(compiler::CmpPred::Gt, ci, cj);
    const uint32_t lt = b.icmp(compiler::CmpPred::Lt, ci, cj);
    const uint32_t swap_it = b.sel(compiler::ValueType::U32, asc, gt, lt);
    b.st_u32(pi, b.sel(compiler::ValueType::U32, swap_it, cj, ci), 0);
    b.st_u32(pi, b.sel(compiler::ValueType::U32, swap_it, ij, ii), 4);
    b.st_u32(pj, b.sel(compiler::ValueType::U32, swap_it, ci, cj), 0);
    b.st_u32(pj, b.sel(compiler::ValueType::U32, swap_it, ii, ij), 4);

    b.label(lbl_exit);
    b.ret();
    return b.fn;
}

// 7. Scatters sorted 64B leaves and 32B AABBs into final contiguous layout.
compiler::SnapFunction make_scatter_leaves_cs() {
    IrB b;
    b.begin("bvh8_scatter_leaves_cs", 6u);
    const uint32_t mbuf = b.param_ptr(0u);
    const uint32_t in_leaves = b.param_ptr(1u);
    const uint32_t in_aabbs = b.param_ptr(2u);
    const uint32_t out_leaves = b.param_ptr(3u);
    const uint32_t out_aabbs = b.param_ptr(4u);
    const uint32_t params = b.param_ptr(5u);

    const uint32_t prim_count = b.ld_u32(params, 0);
    const uint32_t tx = b.tid_x();
    const uint32_t lbl_exit = b.new_lbl();
    b.guard_tid_lt(tx, prim_count, lbl_exit);

    const uint32_t src_idx = b.ld_u32(b.ptr_off(mbuf, b.mul_u(tx, b.u32(8u))), 4);
    b.copy_dwords(b.ptr_off(in_leaves, b.mul_u(src_idx, b.u32(64u))),
                  b.ptr_off(out_leaves, b.mul_u(tx, b.u32(64u))), 16u);
    b.copy_dwords(b.ptr_off(in_aabbs, b.mul_u(src_idx, b.u32(32u))),
                  b.ptr_off(out_aabbs, b.mul_u(tx, b.u32(32u))), 8u);

    b.label(lbl_exit);
    b.ret();
    return b.fn;
}

// 8. Bottom-up 8-wide quantized HwBvh8InternalNode builder (exact byte layout, < 16 vec4s).
compiler::SnapFunction make_build_level_cs() {
    IrB b;
    b.begin("bvh8_build_level_cs", 4u);
    const uint32_t in_aabbs = b.param_ptr(0u);
    const uint32_t out_nodes = b.param_ptr(1u);
    const uint32_t out_aabbs = b.param_ptr(2u);
    const uint32_t params = b.param_ptr(3u);

    const uint32_t child_count = b.ld_u32(params, 0);
    const uint32_t first_child_id = b.ld_u32(params, 4);
    const uint32_t is_tlas = b.ld_u32(params, 8);
    const uint32_t node_count = b.ld_u32(params, 12);

    const uint32_t tx = b.tid_x();
    const uint32_t lbl_exit = b.new_lbl();
    b.guard_tid_lt(tx, node_count, lbl_exit);

    const uint32_t child_base = b.shl_u(tx, b.u32(3u));
    const uint32_t rem = b.sub_u(child_count, child_base);
    const uint32_t cnt = b.sel(compiler::ValueType::U32,
                               b.icmp(compiler::CmpPred::Gt, rem, b.u32(8u)),
                               b.u32(8u), rem);
    const uint32_t p0 = b.ptr_off(in_aabbs, b.mul_u(child_base, b.u32(32u)));
    const uint32_t node_ptr = b.ptr_off(out_nodes, b.mul_u(tx, b.u32(64u)));
    const uint32_t parent_aabb_ptr = b.ptr_off(out_aabbs, b.mul_u(tx, b.u32(32u)));

    // Pass 1: union parent AABB over active children [0..cnt-1].
    uint32_t pmin[3]{}, pmax[3]{};
    for (uint32_t a = 0u; a < 3u; ++a) {
        pmin[a] = b.ld_f32(p0, static_cast<int32_t>(a * 4u));
        pmax[a] = b.ld_f32(p0, static_cast<int32_t>(16u + a * 4u));
    }
    for (uint32_t c = 1u; c < 8u; ++c) {
        const uint32_t active = b.icmp(compiler::CmpPred::Lt, b.u32(c), cnt);
        const uint32_t safe_idx = b.sel(compiler::ValueType::U32, active,
                                        b.add_u(child_base, b.u32(c)), child_base);
        const uint32_t pc = b.ptr_off(in_aabbs, b.mul_u(safe_idx, b.u32(32u)));
        for (uint32_t a = 0u; a < 3u; ++a) {
            pmin[a] = b.min_f(pmin[a], b.ld_f32(pc, static_cast<int32_t>(a * 4u)));
            pmax[a] = b.max_f(pmax[a], b.ld_f32(pc, static_cast<int32_t>(16u + a * 4u)));
        }
    }
    b.store_aabb(parent_aabb_ptr, pmin, pmax);

    // Compute bfloat16 bases (round down) and conservative power-of-2 exponents [8..254].
    uint32_t base_bf16[3]{}, base_f[3]{}, exp_u[3]{}, scale_f[3]{}, inv_scale_f[3]{};
    for (uint32_t a = 0u; a < 3u; ++a) {
        base_bf16[a] = b.f32_to_bf16_floor(pmin[a]);
        base_f[a] = b.mov_f(b.shl_u(base_bf16[a], b.u32(16u)));
        const uint32_t span = b.sub_f(pmax[a], base_f[a]);
        const uint32_t span_pos = b.fcmp(compiler::CmpPred::Gt, span, b.f32(0.0f));
        const uint32_t span_bits = b.mov_u(span);
        const uint32_t biased_e = b.and_u(b.shr_u(span_bits, b.u32(23u)), b.u32(0xffu));
        // frexp(span).exp + 126 == biased_e + 1 for normal positive float32.
        uint32_t ei = b.sel(compiler::ValueType::U32, span_pos,
                            b.clamp_u(b.add_u(biased_e, b.u32(1u)), b.u32(8u), b.u32(254u)),
                            b.u32(8u));
        // Up to 1-step power-of-2 bump if base + 255 * scale < pmax.
        const uint32_t sf0 = b.mov_f(b.shl_u(b.sub_u(ei, b.u32(7u)), b.u32(23u)));
        const uint32_t need_bump = b.and_u(
            b.icmp(compiler::CmpPred::Lt, ei, b.u32(254u)),
            b.fcmp(compiler::CmpPred::Lt, b.add_f(base_f[a], b.mul_f(b.f32(255.0f), sf0)), pmax[a]));
        ei = b.sel(compiler::ValueType::U32, need_bump, b.add_u(ei, b.u32(1u)), ei);
        exp_u[a] = ei;
        scale_f[a] = b.mov_f(b.shl_u(b.sub_u(ei, b.u32(7u)), b.u32(23u)));
        // Exact reciprocal 2^(134 - ei) = float((261 - ei) << 23), clamped when ei==254 -> 2^-120.
        const uint32_t inv_be = b.clamp_u(b.sub_u(b.u32(261u), ei), b.u32(1u), b.u32(254u));
        inv_scale_f[a] = b.mov_f(b.shl_u(inv_be, b.u32(23u)));
    }

    // Helper: quantize one axis [cmin, cmax] -> (qmin, qmax) in [0..255].
    auto quant_axis = [&](uint32_t a, uint32_t cmin, uint32_t cmax, uint32_t active) -> std::pair<uint32_t, uint32_t> {
        const uint32_t dmin = b.mul_f(b.sub_f(cmin, base_f[a]), inv_scale_f[a]);
        const uint32_t qmin_raw = b.op1(compiler::Op::FPToSI, compiler::ValueType::U32,
                                        b.op1(compiler::Op::FFloor, compiler::ValueType::F32, dmin));
        uint32_t qmin = b.clamp_s(qmin_raw, b.u32(0u), b.u32(255u));
        const uint32_t qmin_f = b.op1(compiler::Op::UIToFP, compiler::ValueType::F32, qmin);
        const uint32_t qmin_hi = b.and_u(b.icmp(compiler::CmpPred::Gt, qmin, b.u32(0u)),
                                         b.fcmp(compiler::CmpPred::Gt,
                                                b.add_f(base_f[a], b.mul_f(qmin_f, scale_f[a])), cmin));
        qmin = b.sel(compiler::ValueType::U32, qmin_hi, b.sub_u(qmin, b.u32(1u)), qmin);

        const uint32_t dmax = b.mul_f(b.sub_f(cmax, base_f[a]), inv_scale_f[a]);
        const uint32_t qmax_raw = b.op1(compiler::Op::FPToSI, compiler::ValueType::U32,
                                        b.op1(compiler::Op::FCeil, compiler::ValueType::F32, dmax));
        uint32_t qmax = b.clamp_s(qmax_raw, b.u32(0u), b.u32(255u));
        const uint32_t qmax_f = b.op1(compiler::Op::UIToFP, compiler::ValueType::F32, qmax);
        const uint32_t qmax_lo = b.and_u(b.icmp(compiler::CmpPred::Lt, qmax, b.u32(255u)),
                                         b.fcmp(compiler::CmpPred::Lt,
                                                b.add_f(base_f[a], b.mul_f(qmax_f, scale_f[a])), cmax));
        qmax = b.sel(compiler::ValueType::U32, qmax_lo, b.add_u(qmax, b.u32(1u)), qmax);

        // Unused slots strictly inverted (min=0xff, max=0x00).
        return {
            b.sel(compiler::ValueType::U32, active, qmin, b.u32(0xffu)),
            b.sel(compiler::ValueType::U32, active, qmax, b.u32(0x00u)),
        };
    };

    // Pack all 16 dwords of HwBvh8InternalNode directly into global memory (low live GPRs).
    std::array<uint32_t, 16> dwords{};
    dwords[0] = b.add_u(first_child_id, child_base);
    dwords[1] = b.or_u(base_bf16[0], b.shl_u(base_bf16[1], b.u32(16u)));
    dwords[2] = base_bf16[2];
    for (uint32_t d = 3u; d < 16u; ++d) dwords[d] = b.u32(0u);

    auto or_byte = [&](uint32_t byte_off, uint32_t val_u8) {
        const uint32_t dw = byte_off >> 2u;
        const uint32_t sh = (byte_off & 3u) << 3u;
        const uint32_t shifted = (sh == 0u) ? val_u8 : b.shl_u(val_u8, b.u32(sh));
        dwords[dw] = b.or_u(dwords[dw], shifted);
    };

    // Flush dwords 0..1 immediately before child loop.
    b.st_u32(node_ptr, dwords[0], 0);
    b.st_u32(node_ptr, dwords[1], 4);

    for (uint32_t c = 0u; c < 8u; ++c) {
        const uint32_t active = b.icmp(compiler::CmpPred::Lt, b.u32(c), cnt);
        const uint32_t safe_idx = b.sel(compiler::ValueType::U32, active,
                                        b.add_u(child_base, b.u32(c)), child_base);
        const uint32_t pc = b.ptr_off(in_aabbs, b.mul_u(safe_idx, b.u32(32u)));
        for (uint32_t a = 0u; a < 3u; ++a) {
            const auto [qmin, qmax] = quant_axis(
                a, b.ld_f32(pc, static_cast<int32_t>(a * 4u)),
                b.ld_f32(pc, static_cast<int32_t>(16u + a * 4u)), active);
            or_byte(10u + c * 6u + a, qmin);
            or_byte(10u + c * 6u + 3u + a, qmax);
        }
        // Flush any completed dword immediately so live GPR count stays tiny.
        const uint32_t last_byte = 10u + (c + 1u) * 6u - 1u;
        const uint32_t first_byte = 10u + c * 6u;
        for (uint32_t d = (first_byte >> 2u); d < ((last_byte + 1u) >> 2u); ++d) {
            b.st_u32(node_ptr, dwords[d], static_cast<int32_t>(d * 4u));
        }
    }

    // Tail bytes 58..63: exponents[3], child_count, type_flags(u16).
    or_byte(58u, exp_u[0]);
    or_byte(59u, exp_u[1]);
    or_byte(60u, exp_u[2]);
    or_byte(61u, cnt);
    const uint32_t tf16 = b.sel(compiler::ValueType::U32,
                                b.icmp(compiler::CmpPred::Ne, is_tlas, b.u32(0u)),
                                b.u32(kHwNodeTypeTlas >> 16u), b.u32(0u));
    dwords[15] = b.or_u(dwords[15], b.shl_u(tf16, b.u32(16u)));
    b.st_u32(node_ptr, dwords[14], 56);
    b.st_u32(node_ptr, dwords[15], 60);

    b.label(lbl_exit);
    b.ret();
    return b.fn;
}

// 9. Single-thread AccelStructHeader writer.
compiler::SnapFunction make_write_header_cs() {
    IrB b;
    b.begin("bvh8_write_header_cs", 3u);
    const uint32_t hdr = b.param_ptr(0u);
    const uint32_t root_b = b.param_ptr(1u);
    const uint32_t params = b.param_ptr(2u);

    const uint32_t tx = b.tid_x();
    const uint32_t lbl_exit = b.new_lbl();
    b.guard_tid_lt(tx, b.u32(1u), lbl_exit);

    const uint32_t is_tlas = b.ld_u32(params, 0);
    const uint32_t prim_count = b.ld_u32(params, 4);
    const uint32_t dst_lo = b.ld_u32(params, 8);
    const uint32_t dst_hi = b.ld_u32(params, 12);
    const uint32_t hw_bvh_off = b.ld_u32(params, 16);
    const uint32_t hw_inst_off = b.ld_u32(params, 20);
    const uint32_t hw_node_count = b.ld_u32(params, 24);
    const uint32_t hw_inst_count = b.ld_u32(params, 28);
    const uint32_t hw_inst_flags = b.ld_u32(params, 32);
    const uint32_t tot_lo = b.ld_u32(params, 36);
    const uint32_t tot_hi = b.ld_u32(params, 40);

    // 64-bit add with carry for hw_bvh_gpu_va = dst_va + hw_bvh_off.
    const uint32_t bvh_lo = b.add_u(dst_lo, hw_bvh_off);
    const uint32_t bvh_carry = b.icmp(compiler::CmpPred::Lt, bvh_lo, dst_lo);
    const uint32_t bvh_hi = b.add_u(dst_hi, b.sel(compiler::ValueType::U32, bvh_carry, b.u32(1u), b.u32(0u)));

    const uint32_t has_inst = b.icmp(compiler::CmpPred::Ne, hw_inst_off, b.u32(0u));
    const uint32_t ilo_raw = b.add_u(dst_lo, hw_inst_off);
    const uint32_t icarry = b.icmp(compiler::CmpPred::Lt, ilo_raw, dst_lo);
    const uint32_t ihi_raw = b.add_u(dst_hi, b.sel(compiler::ValueType::U32, icarry, b.u32(1u), b.u32(0u)));
    const uint32_t inst_lo = b.sel(compiler::ValueType::U32, has_inst, ilo_raw, b.u32(0u));
    const uint32_t inst_hi = b.sel(compiler::ValueType::U32, has_inst, ihi_raw, b.u32(0u));

    b.st_u32(hdr, b.u32(kAccelStructMagic), 0);
    b.st_u32(hdr, is_tlas, 4);
    b.st_u32(hdr, b.u32(0u), 8);   // BVH2 fallback node_count = 0 (pure HW BVH8 tree)
    b.st_u32(hdr, prim_count, 12);
    b.st_u32(hdr, b.u32(0u), 16);
    b.st_u32(hdr, b.u32(0u), 20);
    b.st_u32(hdr, b.u32(0u), 24);
    b.st_u32(hdr, b.u32(0u), 28);
    for (uint32_t a = 0u; a < 3u; ++a) {
        b.st_f32(hdr, b.ld_f32(root_b, static_cast<int32_t>(a * 4u)),
                 static_cast<int32_t>(32u + a * 4u));
        b.st_f32(hdr, b.ld_f32(root_b, static_cast<int32_t>(16u + a * 4u)),
                 static_cast<int32_t>(44u + a * 4u));
    }
    b.st_u32(hdr, tot_lo, 56);
    b.st_u32(hdr, tot_hi, 60);
    b.st_u32(hdr, bvh_lo, 64);
    b.st_u32(hdr, bvh_hi, 68);
    b.st_u32(hdr, inst_lo, 72);
    b.st_u32(hdr, inst_hi, 76);
    b.st_u32(hdr, hw_node_count, 80);
    b.st_u32(hdr, hw_inst_count, 84);
    b.st_u32(hdr, hw_inst_flags, 88);
    b.st_u32(hdr, b.u32(1u), 92); // has_hw_bvh8 = 1
    b.st_u32(hdr, hw_bvh_off, 96);
    b.st_u32(hdr, b.u32(0u), 100);
    b.st_u32(hdr, hw_inst_off, 104);
    b.st_u32(hdr, b.u32(0u), 108);
    for (int32_t off = 112; off < 128; off += 4) b.st_u32(hdr, b.u32(0u), off);

    b.label(lbl_exit);
    b.ret();
    return b.fn;
}

// 10. Pure-GPU AS copy & VA rebase (`src_as -> dst_as`).
compiler::SnapFunction make_copy_compact_cs() {
    IrB b;
    b.begin("bvh8_copy_compact_cs", 3u);
    const uint32_t src = b.param_ptr(0u);
    const uint32_t dst = b.param_ptr(1u);
    const uint32_t params = b.param_ptr(2u);

    const uint32_t total_dw = b.ld_u32(params, 0);
    const uint32_t src_lo = b.ld_u32(params, 4);
    const uint32_t src_hi = b.ld_u32(params, 8);
    const uint32_t dst_lo = b.ld_u32(params, 12);
    const uint32_t dst_hi = b.ld_u32(params, 16);

    const uint32_t tx = b.tid_x();
    const uint32_t lbl_exit = b.new_lbl();
    b.guard_tid_lt(tx, total_dw, lbl_exit);

    // Skip raw copy on the 8 header pointer dwords (offsets 16..31 & 64..79) so only thread 0 writes them.
    const uint32_t skip_lo = b.and_u(b.icmp(compiler::CmpPred::Ge, tx, b.u32(4u)),
                                     b.icmp(compiler::CmpPred::Le, tx, b.u32(7u)));
    const uint32_t skip_hi = b.and_u(b.icmp(compiler::CmpPred::Ge, tx, b.u32(16u)),
                                     b.icmp(compiler::CmpPred::Le, tx, b.u32(19u)));
    const uint32_t is_rebased_ptr = b.or_u(skip_lo, skip_hi);
    const uint32_t lbl_copy = b.new_lbl();
    const uint32_t lbl_after_copy = b.new_lbl();
    b.cbranch(is_rebased_ptr, lbl_after_copy, lbl_copy);
    b.label(lbl_copy);

    const uint32_t boff = b.shl_u(tx, b.u32(2u));
    const uint32_t val = b.ld_u32(b.ptr_off(src, boff));
    b.st_u32(b.ptr_off(dst, boff), val);

    b.label(lbl_after_copy);
    const uint32_t is_t0 = b.icmp(compiler::CmpPred::Eq, tx, b.u32(0u));
    const uint32_t lbl_rebase = b.new_lbl();
    b.cbranch(is_t0, lbl_rebase, lbl_exit);
    b.label(lbl_rebase);

    // 64-bit delta = dst_va - src_va.
    const uint32_t dlo = b.sub_u(dst_lo, src_lo);
    const uint32_t borrow = b.icmp(compiler::CmpPred::Lt, dst_lo, src_lo);
    const uint32_t dhi = b.sub_u(b.sub_u(dst_hi, src_hi),
                                 b.sel(compiler::ValueType::U32, borrow, b.u32(1u), b.u32(0u)));
    const int32_t ptr_offs[4] = {16, 24, 64, 72};
    for (int32_t po : ptr_offs) {
        const uint32_t plo = b.ld_u32(src, po);
        const uint32_t phi = b.ld_u32(src, po + 4);
        const uint32_t nz = b.icmp(compiler::CmpPred::Ne, b.or_u(plo, phi), b.u32(0u));
        const uint32_t nlo = b.add_u(plo, dlo);
        const uint32_t cy = b.icmp(compiler::CmpPred::Lt, nlo, plo);
        const uint32_t nhi = b.add_u(b.add_u(phi, dhi),
                                     b.sel(compiler::ValueType::U32, cy, b.u32(1u), b.u32(0u)));
        b.st_u32(dst, b.sel(compiler::ValueType::U32, nz, nlo, b.u32(0u)), po);
        b.st_u32(dst, b.sel(compiler::ValueType::U32, nz, nhi, b.u32(0u)), po + 4);
    }

    b.label(lbl_exit);
    b.ret();
    return b.fn;
}

std::shared_ptr<runtime::SnapBuffer> make_sub_buffer(
    runtime::SnapDevice* dev,
    const std::shared_ptr<runtime::GpuBo>& bo,
    uint64_t off,
    uint64_t len) {
    if (!dev || !bo || off >= bo->bytes) return nullptr;
    auto sb = std::make_shared<runtime::SnapBuffer>();
    sb->device = dev;
    sb->bo = bo;
    sb->offset = off;
    sb->length = std::min<uint64_t>(len, bo->bytes - off);
    return sb;
}

std::shared_ptr<runtime::SnapBuffer> wrap_va_buf(
    runtime::SnapDevice* dev, uint64_t va, uint64_t min_len = 1u) {
    if (!dev || va == 0u) return nullptr;
    auto bo = dev->lookup_bo_containing_va(va);
    if (!bo || va < bo->gpu_va || va >= bo->gpu_va + bo->bytes) return nullptr;
    const uint64_t off = va - bo->gpu_va;
    if (bo->bytes - off < min_len) return nullptr;
    return make_sub_buffer(dev, bo, off, bo->bytes - off);
}

std::shared_ptr<runtime::SnapBuffer> safe_zero_buf(runtime::SnapDevice* dev) {
    if (!dev || !dev->safe_zero_bo()) return nullptr;
    return make_sub_buffer(dev, dev->safe_zero_bo(), 0u, dev->safe_zero_bo()->bytes);
}

uint32_t dispatch_1d_threads(uint32_t count) noexcept {
    return std::max<uint32_t>(1u, count);
}

uint32_t local_1d_threads(uint32_t count) noexcept {
    if (count >= 64u) return 64u;
    if (count >= 32u) return 32u;
    return std::max<uint32_t>(1u, count);
}

} // namespace

void gpu_bvh8_quantize_internal_node(HwBvh8InternalNode* out,
                                     uint32_t first_child_id,
                                     const float child_bmin[8][3],
                                     const float child_bmax[8][3],
                                     uint32_t child_count,
                                     bool is_tlas) noexcept {
    std::memset(static_cast<void*>(out), 0, sizeof(HwBvh8InternalNode));
    out->id = first_child_id;
    out->child_count = static_cast<uint8_t>(std::min<uint32_t>(child_count, 8u));
    out->type_flags = is_tlas ? static_cast<uint16_t>(kHwNodeTypeTlas >> 16u) : 0u;
    for (uint32_t c = out->child_count; c < 8u; ++c) {
        for (int a = 0; a < 3; ++a) {
            out->mantissas[c][0][a] = 0xffu;
            out->mantissas[c][1][a] = 0x00u;
        }
    }
    if (out->child_count == 0u) {
        out->exponents[0] = out->exponents[1] = out->exponents[2] = 8u;
        return;
    }

    float pmin[3] = {child_bmin[0][0], child_bmin[0][1], child_bmin[0][2]};
    float pmax[3] = {child_bmax[0][0], child_bmax[0][1], child_bmax[0][2]};
    for (uint32_t c = 1u; c < out->child_count; ++c) {
        for (int a = 0; a < 3; ++a) {
            pmin[a] = std::min(pmin[a], child_bmin[c][a]);
            pmax[a] = std::max(pmax[a], child_bmax[c][a]);
        }
    }

    for (int a = 0; a < 3; ++a) {
        const uint16_t base_bf16 = float_to_bf16_floor(pmin[a]);
        const float base_f = bf16_to_f32(base_bf16);
        out->bases[a] = base_bf16;

        const float span = pmax[a] - base_f;
        int exp_i = 8;
        if (span > 0.0f) {
            const uint32_t sb = f32_bits(span);
            const int biased_e = static_cast<int>((sb >> 23u) & 0xffu);
            exp_i = std::clamp(biased_e + 1, 8, 254);
            if (exp_i < 254 && (base_f + 255.0f * std::ldexp(1.0f, exp_i - 134)) < pmax[a]) {
                ++exp_i;
            }
        }
        out->exponents[a] = static_cast<uint8_t>(exp_i);

        const float scale_f = std::ldexp(1.0f, exp_i - 134);
        const float inv_scale_f = std::ldexp(1.0f, 134 - exp_i);
        for (uint32_t c = 0u; c < out->child_count; ++c) {
            int qmin = std::clamp(static_cast<int>(std::floor((child_bmin[c][a] - base_f) * inv_scale_f)), 0, 255);
            if (qmin > 0 && (base_f + static_cast<float>(qmin) * scale_f) > child_bmin[c][a]) --qmin;
            int qmax = std::clamp(static_cast<int>(std::ceil((child_bmax[c][a] - base_f) * inv_scale_f)), 0, 255);
            if (qmax < 255 && (base_f + static_cast<float>(qmax) * scale_f) < child_bmax[c][a]) ++qmax;
            out->mantissas[c][0][a] = static_cast<uint8_t>(qmin);
            out->mantissas[c][1][a] = static_cast<uint8_t>(qmax);
        }
    }
}

bool GpuBvh8Builder::is_enabled() noexcept {
    const char* env = std::getenv("SNAPMETAL_GPU_BVH_BUILD");
    if (!env || env[0] == '\0') return true;
    return env[0] != '0';
}

GpuBvh8LevelPlan GpuBvh8Builder::plan_levels(uint32_t prim_count, bool is_tlas) noexcept {
    GpuBvh8LevelPlan p{};
    p.prim_count = prim_count;
    p.hw_bvh_byte_offset = align_up_64(sizeof(AccelStructHeader), 64u);
    if (prim_count == 0u) {
        p.total_hw_nodes = 1u;
        p.total_bytes = align_up_64(p.hw_bvh_byte_offset + 64u, 64u);
        return p;
    }

    // Build level counts bottom-up: level_counts[0] = ceil(prim_count/8), ..., root = 1.
    uint32_t counts[GpuBvh8LevelPlan::kMaxLevels]{};
    uint32_t nlevels = 0u;
    uint32_t cur = prim_count;
    while (nlevels < GpuBvh8LevelPlan::kMaxLevels) {
        const uint32_t parents = (cur + 7u) / 8u;
        counts[nlevels++] = parents;
        if (parents <= 1u) break;
        cur = parents;
    }

    p.level_count = nlevels;
    uint32_t offset = 0u;
    // Assign node indices top-down so root is at index 0 and every level is contiguous.
    for (uint32_t li = 0u; li < nlevels; ++li) {
        const uint32_t bot_idx = nlevels - 1u - li;
        p.level_counts[bot_idx] = counts[bot_idx];
        p.level_offsets[bot_idx] = offset;
        offset += counts[bot_idx];
    }
    p.leaf_base_node = offset;
    p.total_hw_nodes = offset + prim_count;

    uint64_t end_off = p.hw_bvh_byte_offset + static_cast<uint64_t>(p.total_hw_nodes) * 64ull;
    if (is_tlas) {
        p.hw_instances_byte_offset = align_up_64(end_off, 64u);
        end_off = p.hw_instances_byte_offset + static_cast<uint64_t>(prim_count) * sizeof(HwBvh8InstanceDesc);
    }
    p.total_bytes = align_up_64(end_off, 64u);
    return p;
}

GpuBvh8ScratchLayout GpuBvh8Builder::plan_scratch(uint32_t prim_count, bool is_tlas) noexcept {
    GpuBvh8ScratchLayout s{};
    if (prim_count == 0u) return s;
    s.sort_count = (prim_count > 8u) ? next_pow2_u32(prim_count) : 0u;
    const auto plan = plan_levels(prim_count, is_tlas);
    const uint64_t aabb_cap = std::max<uint64_t>(prim_count, plan.total_hw_nodes) * 32ull;
    uint64_t cur = 0u;
    s.staging_leaves_off = cur;
    cur = align_up_64(cur + static_cast<uint64_t>(prim_count) * 64ull, 64u);
    s.aabb_a_off = cur;
    cur = align_up_64(cur + aabb_cap, 64u);
    s.aabb_b_off = cur;
    cur = align_up_64(cur + aabb_cap, 64u);
    if (s.sort_count > 0u) {
        s.aabb_red_off = cur;
        cur = align_up_64(cur + static_cast<uint64_t>((prim_count + 7u) / 8u) * 32ull, 64u);
        s.morton_off = cur;
        cur = align_up_64(cur + static_cast<uint64_t>(s.sort_count) * 8ull, 64u);
    }
    if (is_tlas) {
        s.tlas_inst_off = cur;
        cur = align_up_64(cur + static_cast<uint64_t>(prim_count) * sizeof(HwBvh8InstanceDesc), 64u);
    }
    s.total_scratch_bytes = align_up_64(std::max<uint64_t>(cur, 256u), 64u);
    return s;
}

bool GpuBvh8Builder::build_blas_host_reference_for_test(const BlasBuildDesc& desc,
                                                        void* dst_cpu,
                                                        uint64_t dst_gpu_va,
                                                        uint64_t dst_capacity_bytes) {
    if (!dst_cpu || dst_gpu_va == 0u) return false;
    struct LeafItem {
        HwBvh8LeafNode leaf{};
        float bmin[3]{};
        float bmax[3]{};
        uint32_t morton = 0u;
    };
    std::vector<LeafItem> items;
    bool all_opaque = true, all_non_opaque = true, all_aabb = true;
    for (uint32_t gi = 0u; gi < static_cast<uint32_t>(desc.geometries.size()); ++gi) {
        const auto& g = desc.geometries[gi];
        if (g.opaque) all_non_opaque = false;
        else all_opaque = false;
        if (g.type != BlasGeometryType::BoundingBoxes) all_aabb = false;
        uint32_t tf = kHwNodeTypeLeaf;
        if (!g.opaque) tf |= kHwNodeTypeNonOpaque;
        if (g.type == BlasGeometryType::BoundingBoxes) tf |= kHwNodeTypeAabb;
        float rm[12]{};
        if (g.transform_3x4) unpack_affine_rowmajor(g.transform_3x4, g.transform_column_major, rm);

        for (uint32_t pi = 0u; pi < g.primitive_count; ++pi) {
            LeafItem it{};
            it.leaf.id = pi;
            it.leaf.geometry_id = gi;
            it.leaf.type_flags = tf;
            if (g.type == BlasGeometryType::BoundingBoxes) {
                const auto* p = reinterpret_cast<const float*>(
                    static_cast<const uint8_t*>(g.vertex_data) + static_cast<size_t>(pi) * g.vertex_stride);
                for (int a = 0; a < 3; ++a) {
                    it.bmin[a] = p[a];
                    it.bmax[a] = p[3 + a];
                    it.leaf.coords[0][a] = p[a];
                    it.leaf.coords[1][a] = p[3 + a];
                }
            } else {
                const uint8_t* vb = static_cast<const uint8_t*>(g.vertex_data);
                for (uint32_t v = 0u; v < 3u; ++v) {
                    uint32_t idx = pi * 3u + v;
                    if (g.index_data && g.index_type == BlasIndexType::Uint16) {
                        idx = static_cast<const uint16_t*>(g.index_data)[idx];
                    } else if (g.index_data && g.index_type == BlasIndexType::Uint32) {
                        idx = static_cast<const uint32_t*>(g.index_data)[idx];
                    }
                    const auto* vp = reinterpret_cast<const float*>(vb + static_cast<size_t>(idx) * g.vertex_stride);
                    float pt[3] = {vp[0], vp[1], vp[2]};
                    if (g.transform_3x4) transform_point(rm, pt, pt);
                    for (int a = 0; a < 3; ++a) {
                        it.leaf.coords[v][a] = pt[a];
                        if (v == 0u) it.bmin[a] = it.bmax[a] = pt[a];
                        else {
                            it.bmin[a] = std::min(it.bmin[a], pt[a]);
                            it.bmax[a] = std::max(it.bmax[a], pt[a]);
                        }
                    }
                }
            }
            items.push_back(it);
        }
    }
    const uint32_t prim_count = static_cast<uint32_t>(items.size());
    const auto plan = plan_levels(prim_count, false);
    if (plan.total_bytes > dst_capacity_bytes) return false;
    auto* base = static_cast<uint8_t*>(dst_cpu);
    std::memset(base, 0, static_cast<size_t>(plan.total_bytes));

    float smin[3] = {0.0f, 0.0f, 0.0f}, smax[3] = {0.0f, 0.0f, 0.0f};
    if (prim_count > 0u) {
        for (int a = 0; a < 3; ++a) { smin[a] = items[0].bmin[a]; smax[a] = items[0].bmax[a]; }
        for (uint32_t i = 1u; i < prim_count; ++i) {
            for (int a = 0; a < 3; ++a) {
                smin[a] = std::min(smin[a], items[i].bmin[a]);
                smax[a] = std::max(smax[a], items[i].bmax[a]);
            }
        }
        if (prim_count > 8u) {
            for (auto& it : items) {
                const float cx = (0.5f * (it.bmin[0] + it.bmax[0]) - smin[0]) / std::max(smax[0] - smin[0], 1e-6f);
                const float cy = (0.5f * (it.bmin[1] + it.bmax[1]) - smin[1]) / std::max(smax[1] - smin[1], 1e-6f);
                const float cz = (0.5f * (it.bmin[2] + it.bmax[2]) - smin[2]) / std::max(smax[2] - smin[2], 1e-6f);
                it.morton = morton_3d_10bit(cx, cy, cz);
            }
            std::stable_sort(items.begin(), items.end(),
                             [](const LeafItem& a, const LeafItem& b) { return a.morton < b.morton; });
        }
    }

    auto* nodes = reinterpret_cast<HwBvh8InternalNode*>(base + plan.hw_bvh_byte_offset);
    auto* leaves = reinterpret_cast<HwBvh8LeafNode*>(base + plan.hw_bvh_byte_offset +
                                                     static_cast<size_t>(plan.leaf_base_node) * 64u);
    std::vector<std::array<float, 3>> cur_min(prim_count), cur_max(prim_count);
    for (uint32_t i = 0u; i < prim_count; ++i) {
        leaves[i] = items[i].leaf;
        cur_min[i] = {items[i].bmin[0], items[i].bmin[1], items[i].bmin[2]};
        cur_max[i] = {items[i].bmax[0], items[i].bmax[1], items[i].bmax[2]};
    }

    uint32_t child_count = prim_count;
    uint32_t first_child_id = plan.leaf_base_node;
    for (uint32_t li = 0u; li < plan.level_count; ++li) {
        const uint32_t nc = plan.level_counts[li];
        const uint32_t noff = plan.level_offsets[li];
        std::vector<std::array<float, 3>> next_min(nc), next_max(nc);
        for (uint32_t ni = 0u; ni < nc; ++ni) {
            const uint32_t cb = ni * 8u;
            const uint32_t cnt = std::min(8u, child_count - cb);
            float cbmin[8][3]{}, cbmax[8][3]{};
            for (uint32_t c = 0u; c < cnt; ++c) {
                for (int a = 0; a < 3; ++a) {
                    cbmin[c][a] = cur_min[cb + c][a];
                    cbmax[c][a] = cur_max[cb + c][a];
                }
            }
            gpu_bvh8_quantize_internal_node(&nodes[noff + ni], first_child_id + cb,
                                            cbmin, cbmax, cnt, false);
            for (int a = 0; a < 3; ++a) {
                float lo = cbmin[0][a], hi = cbmax[0][a];
                for (uint32_t c = 1u; c < cnt; ++c) {
                    lo = std::min(lo, cbmin[c][a]);
                    hi = std::max(hi, cbmax[c][a]);
                }
                next_min[ni][a] = lo;
                next_max[ni][a] = hi;
            }
        }
        cur_min = std::move(next_min);
        cur_max = std::move(next_max);
        child_count = nc;
        first_child_id = noff;
    }

    uint32_t inst_flags = 0u;
    if (prim_count > 0u) {
        if (all_opaque) inst_flags |= kHwInstanceAllOpaque;
        else if (all_non_opaque) inst_flags |= kHwInstanceAllNonOpaque;
        if (all_aabb) inst_flags |= kHwInstanceAllAabb;
    }
    AccelStructHeader hdr{};
    hdr.magic = kAccelStructMagic;
    hdr.is_tlas = 0u;
    hdr.prim_count = prim_count;
    hdr.total_bytes = plan.total_bytes;
    hdr.hw_bvh_gpu_va = dst_gpu_va + plan.hw_bvh_byte_offset;
    hdr.hw_node_count = plan.total_hw_nodes;
    hdr.hw_instance_flags = inst_flags;
    hdr.has_hw_bvh8 = 1u;
    hdr.hw_bvh_byte_offset = plan.hw_bvh_byte_offset;
    for (int a = 0; a < 3; ++a) { hdr.root_bmin[a] = smin[a]; hdr.root_bmax[a] = smax[a]; }
    std::memcpy(base, &hdr, sizeof(hdr));
    return true;
}

bool GpuBvh8Builder::build_tlas_host_reference_for_test(const TlasBuildDesc& desc,
                                                        void* dst_cpu,
                                                        uint64_t dst_gpu_va,
                                                        uint64_t dst_capacity_bytes) {
    if (!dst_cpu || dst_gpu_va == 0u) return false;
    struct InstItem {
        HwBvh8InstanceDesc inst{};
        HwBvh8LeafNode leaf{};
        float bmin[3]{};
        float bmax[3]{};
        uint32_t morton = 0u;
    };
    std::vector<InstItem> items;
    for (const auto& d : desc.instances) {
        if (d.mask == 0u || d.blas_gpu_va == 0u || !d.blas_cpu) continue;
        InstItem it{};
        unpack_affine_rowmajor(d.transform_4x3, d.transform_column_major, it.inst.otw_matrix);
        invert_affine_3x4(it.inst.otw_matrix, it.inst.wto_matrix);
        it.inst.blas_bvh_gpu_va = d.blas_cpu->hw_bvh_gpu_va;
        it.inst.bvh_offset = static_cast<uint32_t>(d.blas_cpu->hw_bvh_byte_offset);
        it.inst.custom_instance_index = d.instance_id;
        it.inst.sbt_offset_and_flags =
            (static_cast<uint32_t>(d.intersection_fn_table_offset) & 0xffffffu) |
            (static_cast<uint32_t>(d.options) << 24u);
        for (int r = 0; r < 3; ++r) {
            float lo = it.inst.otw_matrix[r * 4 + 3];
            float hi = lo;
            for (int c = 0; c < 3; ++c) {
                const float m = it.inst.otw_matrix[r * 4 + c];
                const float a0 = m * d.blas_cpu->root_bmin[c];
                const float a1 = m * d.blas_cpu->root_bmax[c];
                lo += std::min(a0, a1);
                hi += std::max(a0, a1);
            }
            it.bmin[r] = lo;
            it.bmax[r] = hi;
            it.leaf.coords[0][r] = lo;
            it.leaf.coords[1][r] = hi;
        }
        uint32_t eff_flags = d.blas_cpu ? d.blas_cpu->hw_instance_flags : 0u;
        if ((d.options & kHwInstanceAllOpaque) != 0u) {
            eff_flags = (eff_flags & ~kHwInstanceAllNonOpaque) | kHwInstanceAllOpaque;
        } else if ((d.options & kHwInstanceAllNonOpaque) != 0u) {
            eff_flags = (eff_flags & ~kHwInstanceAllOpaque) | kHwInstanceAllNonOpaque;
        }
        const uint32_t mf = (static_cast<uint32_t>(d.mask) << 8u) | (eff_flags & 0xffu);
        it.leaf.coords[2][0] = bits_f32(mf);
        it.leaf.geometry_id = d.instance_id;
        it.leaf.type_flags = kHwNodeTypeLeaf | kHwNodeTypeTlas;
        items.push_back(it);
    }
    const uint32_t ic = static_cast<uint32_t>(items.size());
    const auto plan = plan_levels(ic, true);
    if (plan.total_bytes > dst_capacity_bytes) return false;
    auto* base = static_cast<uint8_t*>(dst_cpu);
    std::memset(base, 0, static_cast<size_t>(plan.total_bytes));

    float smin[3] = {0.0f, 0.0f, 0.0f}, smax[3] = {0.0f, 0.0f, 0.0f};
    if (ic > 0u) {
        for (int a = 0; a < 3; ++a) { smin[a] = items[0].bmin[a]; smax[a] = items[0].bmax[a]; }
        for (uint32_t i = 1u; i < ic; ++i) {
            for (int a = 0; a < 3; ++a) {
                smin[a] = std::min(smin[a], items[i].bmin[a]);
                smax[a] = std::max(smax[a], items[i].bmax[a]);
            }
        }
        if (ic > 8u) {
            for (auto& it : items) {
                const float cx = (0.5f * (it.bmin[0] + it.bmax[0]) - smin[0]) / std::max(smax[0] - smin[0], 1e-6f);
                const float cy = (0.5f * (it.bmin[1] + it.bmax[1]) - smin[1]) / std::max(smax[1] - smin[1], 1e-6f);
                const float cz = (0.5f * (it.bmin[2] + it.bmax[2]) - smin[2]) / std::max(smax[2] - smin[2], 1e-6f);
                it.morton = morton_3d_10bit(cx, cy, cz);
            }
            std::stable_sort(items.begin(), items.end(),
                             [](const InstItem& a, const InstItem& b) { return a.morton < b.morton; });
        }
    }

    auto* nodes = reinterpret_cast<HwBvh8InternalNode*>(base + plan.hw_bvh_byte_offset);
    auto* leaves = reinterpret_cast<HwBvh8LeafNode*>(base + plan.hw_bvh_byte_offset +
                                                     static_cast<size_t>(plan.leaf_base_node) * 64u);
    auto* dst_insts = reinterpret_cast<HwBvh8InstanceDesc*>(base + plan.hw_instances_byte_offset);
    std::vector<std::array<float, 3>> cur_min(ic), cur_max(ic);
    for (uint32_t i = 0u; i < ic; ++i) {
        dst_insts[i] = items[i].inst;
        leaves[i] = items[i].leaf;
        leaves[i].id = i;
        cur_min[i] = {items[i].bmin[0], items[i].bmin[1], items[i].bmin[2]};
        cur_max[i] = {items[i].bmax[0], items[i].bmax[1], items[i].bmax[2]};
    }

    uint32_t child_count = ic;
    uint32_t first_child_id = plan.leaf_base_node;
    for (uint32_t li = 0u; li < plan.level_count; ++li) {
        const uint32_t nc = plan.level_counts[li];
        const uint32_t noff = plan.level_offsets[li];
        std::vector<std::array<float, 3>> next_min(nc), next_max(nc);
        for (uint32_t ni = 0u; ni < nc; ++ni) {
            const uint32_t cb = ni * 8u;
            const uint32_t cnt = std::min(8u, child_count - cb);
            float cbmin[8][3]{}, cbmax[8][3]{};
            for (uint32_t c = 0u; c < cnt; ++c) {
                for (int a = 0; a < 3; ++a) {
                    cbmin[c][a] = cur_min[cb + c][a];
                    cbmax[c][a] = cur_max[cb + c][a];
                }
            }
            gpu_bvh8_quantize_internal_node(&nodes[noff + ni], first_child_id + cb,
                                            cbmin, cbmax, cnt, true);
            for (int a = 0; a < 3; ++a) {
                float lo = cbmin[0][a], hi = cbmax[0][a];
                for (uint32_t c = 1u; c < cnt; ++c) {
                    lo = std::min(lo, cbmin[c][a]);
                    hi = std::max(hi, cbmax[c][a]);
                }
                next_min[ni][a] = lo;
                next_max[ni][a] = hi;
            }
        }
        cur_min = std::move(next_min);
        cur_max = std::move(next_max);
        child_count = nc;
        first_child_id = noff;
    }

    AccelStructHeader hdr{};
    hdr.magic = kAccelStructMagic;
    hdr.is_tlas = 1u;
    hdr.prim_count = ic;
    hdr.total_bytes = plan.total_bytes;
    hdr.hw_bvh_gpu_va = dst_gpu_va + plan.hw_bvh_byte_offset;
    hdr.hw_instances_gpu_va = dst_gpu_va + plan.hw_instances_byte_offset;
    hdr.hw_node_count = plan.total_hw_nodes;
    hdr.hw_instance_count = ic;
    hdr.has_hw_bvh8 = 1u;
    hdr.hw_bvh_byte_offset = plan.hw_bvh_byte_offset;
    hdr.hw_instances_byte_offset = plan.hw_instances_byte_offset;
    for (int a = 0; a < 3; ++a) { hdr.root_bmin[a] = smin[a]; hdr.root_bmax[a] = smax[a]; }
    std::memcpy(base, &hdr, sizeof(hdr));
    return true;
}

bool GpuBvh8Builder::ensure_compiled(runtime::SnapDevice* dev, std::string* out_err) {
    if (compiled_) return true;
    if (!dev) return false;

    auto compile_one = [&](compiler::SnapFunction fn) -> std::shared_ptr<runtime::SnapComputePipeline> {
        auto pipe = std::make_shared<runtime::SnapComputePipeline>();
        std::string err;
        if (!compiler::Ir3Codegen::compile(std::move(fn), &pipe->cs, &err) ||
            pipe->cs.code.empty()) {
            if (out_err) *out_err = err;
            return nullptr;
        }
        const size_t bytes = pipe->cs.code.size() * sizeof(uint64_t);
        auto bo = dev->upload_immutable_shader_bo(pipe->cs.code.data(), bytes);
        if (!bo || !bo->cpu() || bo->gpu_va == 0u) {
            if (out_err) *out_err = "failed to allocate BO for BVH8 compute kernel";
            return nullptr;
        }
        pipe->cs_bo = std::move(bo);
        pipe->pipe_id = static_cast<uint32_t>(dev->stat_pipelines.fetch_add(1u, std::memory_order_relaxed) + 1u);
        max_regs_ = std::max<uint32_t>(max_regs_, pipe->cs.full_reg_footprint);
        return pipe;
    };

    emit_tri_leaves_ = compile_one(make_emit_tri_leaves_cs());
    emit_aabb_leaves_ = compile_one(make_emit_aabb_leaves_cs());
    emit_tlas_leaves_ = compile_one(make_emit_tlas_leaves_cs());
    bounds_reduce_ = compile_one(make_bounds_reduce_cs());
    morton_ = compile_one(make_morton_cs());
    bitonic_step_ = compile_one(make_bitonic_step_cs());
    scatter_leaves_ = compile_one(make_scatter_leaves_cs());
    build_level_ = compile_one(make_build_level_cs());
    write_header_ = compile_one(make_write_header_cs());
    copy_compact_ = compile_one(make_copy_compact_cs());

    compiled_ = (emit_tri_leaves_ && emit_aabb_leaves_ && emit_tlas_leaves_ &&
                 bounds_reduce_ && morton_ && bitonic_step_ && scatter_leaves_ &&
                 build_level_ && write_header_ && copy_compact_);
    return compiled_;
}

uint32_t GpuBvh8Builder::compiled_kernel_count() const noexcept {
    return (emit_tri_leaves_ ? 1u : 0u) + (emit_aabb_leaves_ ? 1u : 0u) +
           (emit_tlas_leaves_ ? 1u : 0u) + (bounds_reduce_ ? 1u : 0u) +
           (morton_ ? 1u : 0u) + (bitonic_step_ ? 1u : 0u) +
           (scatter_leaves_ ? 1u : 0u) + (build_level_ ? 1u : 0u) +
           (write_header_ ? 1u : 0u) + (copy_compact_ ? 1u : 0u);
}

uint32_t GpuBvh8Builder::max_full_vec4_regs() const noexcept {
    return max_regs_;
}

std::vector<int32_t> GpuBvh8Builder::build_level_store_offsets_for_test() {
    std::vector<int32_t> offs;
    const compiler::SnapFunction fn = make_build_level_cs();
    std::vector<std::pair<uint32_t, int32_t>> node_ptrs;
    auto find_node_ptr = [&](uint32_t id) -> const int32_t* {
        for (const auto& kv : node_ptrs) {
            if (kv.first == id) return &kv.second;
        }
        return nullptr;
    };
    for (const compiler::Inst& ins : fn.insts) {
        if (ins.dead) continue;
        if (ins.op == compiler::Op::Param && ins.param_index == 1u) {
            node_ptrs.push_back({ins.id, 0});
        } else if (ins.op == compiler::Op::PtrAdd && !ins.operands.empty()) {
            if (const int32_t* base_off = find_node_ptr(ins.operands[0])) {
                node_ptrs.push_back({ins.id, *base_off});
            }
        } else if (ins.op == compiler::Op::PtrAddImm && !ins.operands.empty()) {
            if (const int32_t* base_off = find_node_ptr(ins.operands[0])) {
                node_ptrs.push_back({ins.id, *base_off + ins.offset_bytes});
            }
        } else if (ins.op == compiler::Op::StoreGlobal && !ins.operands.empty()) {
            if (const int32_t* base_off = find_node_ptr(ins.operands[0])) {
                offs.push_back(*base_off + ins.offset_bytes);
            }
        }
    }
    return offs;
}

bool GpuBvh8Builder::can_build_blas_on_gpu(const runtime::SnapDevice* dev,
                                           const BlasBuildDesc& desc,
                                           uint32_t* out_prim_count) noexcept {
    if (!dev || desc.geometries.empty()) return false;
    uint64_t total = 0u;
    for (const auto& g : desc.geometries) {
        if (g.primitive_count == 0u) continue;
        if (g.type == BlasGeometryType::Triangles && g.vertex_format != BlasVertexFormat::Float3) {
            return false;
        }
        const uint64_t vva = g.vertex_gpu_va
                                 ? g.vertex_gpu_va
                                 : (g.vertex_data && dev->lookup_bo_containing_cpu_ptr(g.vertex_data)
                                        ? dev->lookup_bo_containing_cpu_ptr(g.vertex_data)->gpu_va
                                        : 0ull);
        if (vva == 0u) return false;
        if (g.index_data && g.index_type != BlasIndexType::None) {
            const uint64_t iva = g.index_gpu_va
                                     ? g.index_gpu_va
                                     : (dev->lookup_bo_containing_cpu_ptr(g.index_data)
                                            ? dev->lookup_bo_containing_cpu_ptr(g.index_data)->gpu_va
                                            : 0ull);
            if (iva == 0u) return false;
        }
        if (g.transform_3x4) {
            const uint64_t tva = g.transform_gpu_va
                                     ? g.transform_gpu_va
                                     : (dev->lookup_bo_containing_cpu_ptr(g.transform_3x4)
                                            ? dev->lookup_bo_containing_cpu_ptr(g.transform_3x4)->gpu_va
                                            : 0ull);
            if (tva == 0u) return false;
        }
        total += g.primitive_count;
    }
    if (total == 0u || total > kMaxGpuPrims) return false;
    if (out_prim_count) *out_prim_count = static_cast<uint32_t>(total);
    return true;
}

bool GpuBvh8Builder::can_build_tlas_on_gpu(const runtime::SnapDevice* dev,
                                           const TlasBuildDesc& desc,
                                           uint32_t* out_prim_count) noexcept {
    if (!dev || desc.instances.empty()) return false;
    uint32_t active = 0u;
    for (const auto& inst : desc.instances) {
        if (inst.mask == 0u || inst.blas_gpu_va == 0u) continue;
        if (!dev->lookup_bo_containing_va(inst.blas_gpu_va)) return false;
        ++active;
    }
    if (active == 0u || active > kMaxGpuPrims) return false;
    if (out_prim_count) *out_prim_count = active;
    return true;
}

bool GpuBvh8Builder::encode_build_blas(runtime::SnapDevice* dev,
                                       runtime::SnapCommandBuffer* cb,
                                       const std::shared_ptr<runtime::SnapAccelerationStructure>& dst_as,
                                       const BlasBuildDesc& desc,
                                       const std::shared_ptr<runtime::SnapBuffer>& scratch_buf,
                                       uint64_t scratch_offset) {
    uint32_t prim_count = 0u;
    if (!dev || !cb || !dst_as || !dst_as->bo || !can_build_blas_on_gpu(dev, desc, &prim_count)) {
        return false;
    }
    const auto plan = plan_levels(prim_count, false);
    if (plan.total_bytes > dst_as->size) return false;
    if (!ensure_compiled(dev)) return false;

    const auto sl = plan_scratch(prim_count, false);
    std::shared_ptr<runtime::GpuBo> scratch_bo;
    uint64_t scratch_base = 0u;
    if (scratch_buf && scratch_buf->bo &&
        scratch_buf->length >= scratch_offset + sl.total_scratch_bytes) {
        scratch_bo = scratch_buf->bo;
        scratch_base = scratch_buf->offset + scratch_offset;
    } else {
        scratch_bo = dev->alloc_gpu_bo(align_up_64(sl.total_scratch_bytes, 4096u), 4096u, false,
                                       runtime::SnapDevice::AnonMapMode::NonCoherentRw);
        if (!scratch_bo) return false;
    }

    const bool use_sort = (prim_count > 8u);
    auto leaves_out = use_sort
                          ? make_sub_buffer(dev, scratch_bo, scratch_base + sl.staging_leaves_off,
                                            static_cast<uint64_t>(prim_count) * 64ull)
                          : make_sub_buffer(dev, dst_as->bo,
                                            plan.hw_bvh_byte_offset +
                                                static_cast<uint64_t>(plan.leaf_base_node) * 64ull,
                                            static_cast<uint64_t>(prim_count) * 64ull);
    auto aabb_a = make_sub_buffer(dev, scratch_bo, scratch_base + sl.aabb_a_off,
                                  std::max<uint64_t>(prim_count, plan.total_hw_nodes) * 32ull);
    auto aabb_b = make_sub_buffer(dev, scratch_bo, scratch_base + sl.aabb_b_off,
                                  std::max<uint64_t>(prim_count, plan.total_hw_nodes) * 32ull);
    auto zero_b = safe_zero_buf(dev);
    if (!leaves_out || !aabb_a || !aabb_b || !zero_b) return false;

    auto resolve_buf = [&](uint64_t explicit_va, const void* cpu_p) -> std::shared_ptr<runtime::SnapBuffer> {
        if (explicit_va != 0u) return wrap_va_buf(dev, explicit_va);
        if (cpu_p) {
            if (auto bo = dev->lookup_bo_containing_cpu_ptr(cpu_p)) {
                const uintptr_t base = reinterpret_cast<uintptr_t>(bo->cpu_if_mapped());
                const uintptr_t cur = reinterpret_cast<uintptr_t>(cpu_p);
                if (base != 0u && cur >= base && cur - base < bo->bytes) {
                    return make_sub_buffer(dev, bo, cur - base, bo->bytes - (cur - base));
                }
            }
        }
        return nullptr;
    };

    // 1. Emit leaf nodes & leaf AABBs for each geometry.
    uint32_t prim_cursor = 0u;
    bool all_opaque = true, all_non_opaque = true, all_aabb = true;
    for (uint32_t gi = 0u; gi < static_cast<uint32_t>(desc.geometries.size()); ++gi) {
        const auto& g = desc.geometries[gi];
        if (g.primitive_count == 0u) continue;
        if (g.opaque) all_non_opaque = false;
        else all_opaque = false;
        if (g.type != BlasGeometryType::BoundingBoxes) all_aabb = false;
        uint32_t tf = kHwNodeTypeLeaf;
        if (!g.opaque) tf |= kHwNodeTypeNonOpaque;
        if (g.type == BlasGeometryType::BoundingBoxes) tf |= kHwNodeTypeAabb;

        auto vb = resolve_buf(g.vertex_gpu_va, g.vertex_data);
        if (!vb) return false;
        if (g.type == BlasGeometryType::BoundingBoxes) {
            AabbEmitParams ep{g.primitive_count, prim_cursor, gi, g.vertex_stride ? g.vertex_stride : 24u, tf, {}};
            cb->compute_set_pipeline(emit_aabb_leaves_);
            cb->compute_set_buffer(0u, vb, 0u);
            cb->compute_set_buffer(1u, leaves_out, 0u);
            cb->compute_set_buffer(2u, aabb_a, 0u);
            cb->compute_set_bytes(3u, &ep, sizeof(ep));
            cb->compute_dispatch_threads(dispatch_1d_threads(g.primitive_count), 1u, 1u,
                                         local_1d_threads(g.primitive_count), 1u, 1u);
        } else {
            auto ib = (g.index_data && g.index_type != BlasIndexType::None)
                          ? resolve_buf(g.index_gpu_va, g.index_data)
                          : zero_b;
            auto tb = g.transform_3x4 ? resolve_buf(g.transform_gpu_va, g.transform_3x4) : zero_b;
            if (!ib || !tb) return false;
            TriEmitParams ep{
                g.primitive_count,
                prim_cursor,
                gi,
                g.vertex_stride ? g.vertex_stride : 12u,
                static_cast<uint32_t>(g.index_type),
                g.transform_3x4 ? 1u : 0u,
                tf,
                g.transform_column_major ? 1u : 0u,
            };
            cb->compute_set_pipeline(emit_tri_leaves_);
            cb->compute_set_buffer(0u, vb, 0u);
            cb->compute_set_buffer(1u, ib, 0u);
            cb->compute_set_buffer(2u, tb, 0u);
            cb->compute_set_buffer(3u, leaves_out, 0u);
            cb->compute_set_buffer(4u, aabb_a, 0u);
            cb->compute_set_bytes(5u, &ep, sizeof(ep));
            cb->compute_dispatch_threads(dispatch_1d_threads(g.primitive_count), 1u, 1u,
                                         local_1d_threads(g.primitive_count), 1u, 1u);
        }
        prim_cursor += g.primitive_count;
    }
    cb->compute_memory_barrier();

    // 2. For prim_count > 8: reduce scene bounds -> Morton codes -> bitonic sort -> scatter leaves.
    auto cur_aabb = aabb_a;
    auto nxt_aabb = aabb_b;
    if (use_sort) {
        auto aabb_red = make_sub_buffer(dev, scratch_bo, scratch_base + sl.aabb_red_off,
                                        static_cast<uint64_t>((prim_count + 7u) / 8u) * 32ull);
        if (!aabb_red) return false;
        uint32_t red_cnt = prim_count;
        auto red_in = aabb_a;
        auto red_out = aabb_b;
        bool first_red = true;
        while (red_cnt > 1u) {
            const uint32_t out_c = (red_cnt + 7u) / 8u;
            ReduceParams rp{red_cnt, {}};
            cb->compute_set_pipeline(bounds_reduce_);
            cb->compute_set_buffer(0u, red_in, 0u);
            cb->compute_set_buffer(1u, red_out, 0u);
            cb->compute_set_bytes(2u, &rp, sizeof(rp));
            cb->compute_dispatch_threads(dispatch_1d_threads(out_c), 1u, 1u,
                                         local_1d_threads(out_c), 1u, 1u);
            cb->compute_memory_barrier();
            red_cnt = out_c;
            if (first_red) {
                red_in = aabb_b;
                red_out = aabb_red;
                first_red = false;
            } else {
                std::swap(red_in, red_out);
            }
        }
        auto scene_bounds = red_in;
        auto morton_buf = make_sub_buffer(dev, scratch_bo, scratch_base + sl.morton_off,
                                          static_cast<uint64_t>(sl.sort_count) * 8ull);
        if (!morton_buf) return false;
        MortonParams mp{prim_count, sl.sort_count, {}};
        cb->compute_set_pipeline(morton_);
        cb->compute_set_buffer(0u, aabb_a, 0u);
        cb->compute_set_buffer(1u, scene_bounds, 0u);
        cb->compute_set_buffer(2u, morton_buf, 0u);
        cb->compute_set_bytes(3u, &mp, sizeof(mp));
        cb->compute_dispatch_threads(dispatch_1d_threads(sl.sort_count), 1u, 1u,
                                     local_1d_threads(sl.sort_count), 1u, 1u);
        cb->compute_memory_barrier();

        for (uint32_t k = 2u; k <= sl.sort_count; k <<= 1u) {
            for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                BitonicParams bp{sl.sort_count, k, j, 0u};
                cb->compute_set_pipeline(bitonic_step_);
                cb->compute_set_buffer(0u, morton_buf, 0u);
                cb->compute_set_bytes(1u, &bp, sizeof(bp));
                cb->compute_dispatch_threads(dispatch_1d_threads(sl.sort_count), 1u, 1u,
                                             local_1d_threads(sl.sort_count), 1u, 1u);
                cb->compute_memory_barrier();
            }
        }

        auto final_leaves = make_sub_buffer(
            dev, dst_as->bo,
            plan.hw_bvh_byte_offset + static_cast<uint64_t>(plan.leaf_base_node) * 64ull,
            static_cast<uint64_t>(prim_count) * 64ull);
        if (!final_leaves) return false;
        ScatterParams sp{prim_count, {}};
        cb->compute_set_pipeline(scatter_leaves_);
        cb->compute_set_buffer(0u, morton_buf, 0u);
        cb->compute_set_buffer(1u, leaves_out, 0u);
        cb->compute_set_buffer(2u, aabb_a, 0u);
        cb->compute_set_buffer(3u, final_leaves, 0u);
        cb->compute_set_buffer(4u, aabb_b, 0u);
        cb->compute_set_bytes(5u, &sp, sizeof(sp));
        cb->compute_dispatch_threads(dispatch_1d_threads(prim_count), 1u, 1u,
                                     local_1d_threads(prim_count), 1u, 1u);
        cb->compute_memory_barrier();
        cur_aabb = aabb_b;
        nxt_aabb = aabb_a;
    }

    // 3. Bottom-up 8-wide internal node build.
    uint32_t child_cnt = prim_count;
    uint32_t first_child_id = plan.leaf_base_node;
    for (uint32_t li = 0u; li < plan.level_count; ++li) {
        const uint32_t nc = plan.level_counts[li];
        const uint32_t noff = plan.level_offsets[li];
        auto out_nodes = make_sub_buffer(dev, dst_as->bo,
                                         plan.hw_bvh_byte_offset + static_cast<uint64_t>(noff) * 64ull,
                                         static_cast<uint64_t>(nc) * 64ull);
        if (!out_nodes) return false;
        LevelParams lp{child_cnt, first_child_id, 0u, nc};
        cb->compute_set_pipeline(build_level_);
        cb->compute_set_buffer(0u, cur_aabb, 0u);
        cb->compute_set_buffer(1u, out_nodes, 0u);
        cb->compute_set_buffer(2u, nxt_aabb, 0u);
        cb->compute_set_bytes(3u, &lp, sizeof(lp));
        cb->compute_dispatch_threads(dispatch_1d_threads(nc), 1u, 1u,
                                     local_1d_threads(nc), 1u, 1u);
        cb->compute_memory_barrier();
        std::swap(cur_aabb, nxt_aabb);
        child_cnt = nc;
        first_child_id = noff;
    }

    // 4. Write 128B AccelStructHeader (cur_aabb[0] now holds exact root AABB).
    uint32_t inst_flags = 0u;
    if (all_opaque) inst_flags |= kHwInstanceAllOpaque;
    else if (all_non_opaque) inst_flags |= kHwInstanceAllNonOpaque;
    if (all_aabb) inst_flags |= kHwInstanceAllAabb;
    auto hdr_buf = make_sub_buffer(dev, dst_as->bo, 0u, sizeof(AccelStructHeader));
    if (!hdr_buf) return false;
    const uint64_t dst_va = dst_as->gpu_address();
    HeaderParams hp{
        0u,
        prim_count,
        static_cast<uint32_t>(dst_va & 0xffffffffull),
        static_cast<uint32_t>((dst_va >> 32u) & 0xffffffffull),
        static_cast<uint32_t>(plan.hw_bvh_byte_offset),
        0u,
        plan.total_hw_nodes,
        0u,
        inst_flags,
        static_cast<uint32_t>(plan.total_bytes & 0xffffffffull),
        static_cast<uint32_t>((plan.total_bytes >> 32u) & 0xffffffffull),
        0u,
    };
    cb->compute_set_pipeline(write_header_);
    cb->compute_set_buffer(0u, hdr_buf, 0u);
    cb->compute_set_buffer(1u, cur_aabb, 0u);
    cb->compute_set_bytes(2u, &hp, sizeof(hp));
    cb->compute_dispatch_threads(1u, 1u, 1u, 1u, 1u, 1u);
    cb->compute_memory_barrier();

    dst_as->is_tlas = false;
    dst_as->bvh_level_plan = plan;
    return true;
}

bool GpuBvh8Builder::encode_refit_blas(runtime::SnapDevice* dev,
                                       runtime::SnapCommandBuffer* cb,
                                       const std::shared_ptr<runtime::SnapAccelerationStructure>& src_as,
                                       const std::shared_ptr<runtime::SnapAccelerationStructure>& dst_as,
                                       const BlasBuildDesc& desc,
                                       const std::shared_ptr<runtime::SnapBuffer>& scratch_buf,
                                       uint64_t scratch_offset) {
    uint32_t prim_count = 0u;
    if (!dev || !cb || !dst_as || !dst_as->bo || !can_build_blas_on_gpu(dev, desc, &prim_count)) {
        return false;
    }
    const auto plan = (src_as && src_as->bvh_level_plan.prim_count == prim_count &&
                       src_as->bvh_level_plan.valid())
                          ? src_as->bvh_level_plan
                          : plan_levels(prim_count, false);
    if (plan.total_bytes > dst_as->size) return false;
    if (!ensure_compiled(dev)) return false;

    if (src_as && src_as != dst_as) {
        if (!encode_copy_compact(dev, cb, src_as, dst_as)) return false;
    }

    const auto sl = plan_scratch(prim_count, false);
    std::shared_ptr<runtime::GpuBo> scratch_bo;
    uint64_t scratch_base = 0u;
    if (scratch_buf && scratch_buf->bo &&
        scratch_buf->length >= scratch_offset + sl.total_scratch_bytes) {
        scratch_bo = scratch_buf->bo;
        scratch_base = scratch_buf->offset + scratch_offset;
    } else {
        scratch_bo = dev->alloc_gpu_bo(align_up_64(sl.total_scratch_bytes, 4096u), 4096u, false,
                                       runtime::SnapDevice::AnonMapMode::NonCoherentRw);
        if (!scratch_bo) return false;
    }

    auto leaves_dst = make_sub_buffer(
        dev, dst_as->bo,
        plan.hw_bvh_byte_offset + static_cast<uint64_t>(plan.leaf_base_node) * 64ull,
        static_cast<uint64_t>(prim_count) * 64ull);
    auto aabb_a = make_sub_buffer(dev, scratch_bo, scratch_base + sl.aabb_a_off,
                                  std::max<uint64_t>(prim_count, plan.total_hw_nodes) * 32ull);
    auto aabb_b = make_sub_buffer(dev, scratch_bo, scratch_base + sl.aabb_b_off,
                                  std::max<uint64_t>(prim_count, plan.total_hw_nodes) * 32ull);
    auto zero_b = safe_zero_buf(dev);
    if (!leaves_dst || !aabb_a || !aabb_b || !zero_b) return false;

    auto resolve_buf = [&](uint64_t explicit_va, const void* cpu_p) -> std::shared_ptr<runtime::SnapBuffer> {
        if (explicit_va != 0u) return wrap_va_buf(dev, explicit_va);
        if (cpu_p) {
            if (auto bo = dev->lookup_bo_containing_cpu_ptr(cpu_p)) {
                const uintptr_t base = reinterpret_cast<uintptr_t>(bo->cpu_if_mapped());
                const uintptr_t cur = reinterpret_cast<uintptr_t>(cpu_p);
                if (base != 0u && cur >= base && cur - base < bo->bytes) {
                    return make_sub_buffer(dev, bo, cur - base, bo->bytes - (cur - base));
                }
            }
        }
        return nullptr;
    };

    uint32_t prim_cursor = 0u;
    bool all_opaque = true, all_non_opaque = true, all_aabb = true;
    for (uint32_t gi = 0u; gi < static_cast<uint32_t>(desc.geometries.size()); ++gi) {
        const auto& g = desc.geometries[gi];
        if (g.primitive_count == 0u) continue;
        if (g.opaque) all_non_opaque = false;
        else all_opaque = false;
        if (g.type != BlasGeometryType::BoundingBoxes) all_aabb = false;
        uint32_t tf = kHwNodeTypeLeaf;
        if (!g.opaque) tf |= kHwNodeTypeNonOpaque;
        if (g.type == BlasGeometryType::BoundingBoxes) tf |= kHwNodeTypeAabb;

        auto vb = resolve_buf(g.vertex_gpu_va, g.vertex_data);
        if (!vb) return false;
        if (g.type == BlasGeometryType::BoundingBoxes) {
            AabbEmitParams ep{g.primitive_count, prim_cursor, gi, g.vertex_stride ? g.vertex_stride : 24u, tf, {}};
            cb->compute_set_pipeline(emit_aabb_leaves_);
            cb->compute_set_buffer(0u, vb, 0u);
            cb->compute_set_buffer(1u, leaves_dst, 0u);
            cb->compute_set_buffer(2u, aabb_a, 0u);
            cb->compute_set_bytes(3u, &ep, sizeof(ep));
            cb->compute_dispatch_threads(dispatch_1d_threads(g.primitive_count), 1u, 1u,
                                         local_1d_threads(g.primitive_count), 1u, 1u);
        } else {
            auto ib = (g.index_data && g.index_type != BlasIndexType::None)
                          ? resolve_buf(g.index_gpu_va, g.index_data)
                          : zero_b;
            auto tb = g.transform_3x4 ? resolve_buf(g.transform_gpu_va, g.transform_3x4) : zero_b;
            if (!ib || !tb) return false;
            TriEmitParams ep{g.primitive_count, prim_cursor, gi, g.vertex_stride ? g.vertex_stride : 12u,
                             static_cast<uint32_t>(g.index_type), g.transform_3x4 ? 1u : 0u, tf,
                             g.transform_column_major ? 1u : 0u};
            cb->compute_set_pipeline(emit_tri_leaves_);
            cb->compute_set_buffer(0u, vb, 0u);
            cb->compute_set_buffer(1u, ib, 0u);
            cb->compute_set_buffer(2u, tb, 0u);
            cb->compute_set_buffer(3u, leaves_dst, 0u);
            cb->compute_set_buffer(4u, aabb_a, 0u);
            cb->compute_set_bytes(5u, &ep, sizeof(ep));
            cb->compute_dispatch_threads(dispatch_1d_threads(g.primitive_count), 1u, 1u,
                                         local_1d_threads(g.primitive_count), 1u, 1u);
        }
        prim_cursor += g.primitive_count;
    }
    cb->compute_memory_barrier();

    // Bottom-up level refit (reuses exact existing topology, refreshes quantized bounds).
    auto cur_aabb = aabb_a;
    auto nxt_aabb = aabb_b;
    uint32_t child_cnt = prim_count;
    uint32_t first_child_id = plan.leaf_base_node;
    for (uint32_t li = 0u; li < plan.level_count; ++li) {
        const uint32_t nc = plan.level_counts[li];
        const uint32_t noff = plan.level_offsets[li];
        auto out_nodes = make_sub_buffer(dev, dst_as->bo,
                                         plan.hw_bvh_byte_offset + static_cast<uint64_t>(noff) * 64ull,
                                         static_cast<uint64_t>(nc) * 64ull);
        if (!out_nodes) return false;
        LevelParams lp{child_cnt, first_child_id, 0u, nc};
        cb->compute_set_pipeline(build_level_);
        cb->compute_set_buffer(0u, cur_aabb, 0u);
        cb->compute_set_buffer(1u, out_nodes, 0u);
        cb->compute_set_buffer(2u, nxt_aabb, 0u);
        cb->compute_set_bytes(3u, &lp, sizeof(lp));
        cb->compute_dispatch_threads(dispatch_1d_threads(nc), 1u, 1u,
                                     local_1d_threads(nc), 1u, 1u);
        cb->compute_memory_barrier();
        std::swap(cur_aabb, nxt_aabb);
        child_cnt = nc;
        first_child_id = noff;
    }

    uint32_t inst_flags = 0u;
    if (all_opaque) inst_flags |= kHwInstanceAllOpaque;
    else if (all_non_opaque) inst_flags |= kHwInstanceAllNonOpaque;
    if (all_aabb) inst_flags |= kHwInstanceAllAabb;
    auto hdr_buf = make_sub_buffer(dev, dst_as->bo, 0u, sizeof(AccelStructHeader));
    if (!hdr_buf) return false;
    const uint64_t dst_va = dst_as->gpu_address();
    HeaderParams hp{
        0u,
        prim_count,
        static_cast<uint32_t>(dst_va & 0xffffffffull),
        static_cast<uint32_t>((dst_va >> 32u) & 0xffffffffull),
        static_cast<uint32_t>(plan.hw_bvh_byte_offset),
        0u,
        plan.total_hw_nodes,
        0u,
        inst_flags,
        static_cast<uint32_t>(plan.total_bytes & 0xffffffffull),
        static_cast<uint32_t>((plan.total_bytes >> 32u) & 0xffffffffull),
        0u,
    };
    cb->compute_set_pipeline(write_header_);
    cb->compute_set_buffer(0u, hdr_buf, 0u);
    cb->compute_set_buffer(1u, cur_aabb, 0u);
    cb->compute_set_bytes(2u, &hp, sizeof(hp));
    cb->compute_dispatch_threads(1u, 1u, 1u, 1u, 1u, 1u);
    cb->compute_memory_barrier();

    dst_as->is_tlas = false;
    dst_as->bvh_level_plan = plan;
    return true;
}

bool GpuBvh8Builder::encode_build_tlas(runtime::SnapDevice* dev,
                                       runtime::SnapCommandBuffer* cb,
                                       const std::shared_ptr<runtime::SnapAccelerationStructure>& dst_as,
                                       const TlasBuildDesc& desc,
                                       const std::shared_ptr<runtime::SnapBuffer>& scratch_buf,
                                       uint64_t scratch_offset) {
    uint32_t inst_count = 0u;
    if (!dev || !cb || !dst_as || !dst_as->bo || !can_build_tlas_on_gpu(dev, desc, &inst_count)) {
        return false;
    }
    const auto plan = plan_levels(inst_count, true);
    if (plan.total_bytes > dst_as->size) return false;
    if (!ensure_compiled(dev)) return false;

    const auto sl = plan_scratch(inst_count, true);
    std::shared_ptr<runtime::GpuBo> scratch_bo;
    uint64_t scratch_base = 0u;
    if (scratch_buf && scratch_buf->bo &&
        scratch_buf->length >= scratch_offset + sl.total_scratch_bytes) {
        scratch_bo = scratch_buf->bo;
        scratch_base = scratch_buf->offset + scratch_offset;
    } else {
        scratch_bo = dev->alloc_gpu_bo(align_up_64(sl.total_scratch_bytes, 4096u), 4096u, false,
                                       runtime::SnapDevice::AnonMapMode::CoherentRw);
        if (!scratch_bo) return false;
    }

    // Stage 128B HwBvh8InstanceDesc[] directly into dst_as->bo (CPU only writes the tiny descriptor list,
    // while ALL BLAS AABB reads, transforms, Morton sorting, BVH8 node builds, and header writes run on GPU!).
    auto* dst_insts = reinterpret_cast<HwBvh8InstanceDesc*>(
        static_cast<uint8_t*>(dst_as->cpu_ptr()) + plan.hw_instances_byte_offset);
    if (!dst_insts) return false;
    uint32_t wi = 0u;
    for (const auto& d : desc.instances) {
        if (d.mask == 0u || d.blas_gpu_va == 0u) continue;
        HwBvh8InstanceDesc hw{};
        unpack_affine_rowmajor(d.transform_4x3, d.transform_column_major, hw.otw_matrix);
        invert_affine_3x4(hw.otw_matrix, hw.wto_matrix);
        hw.custom_instance_index = d.instance_id;
        hw.sbt_offset_and_flags =
            (static_cast<uint32_t>(d.intersection_fn_table_offset) & 0xffffffu) |
            (static_cast<uint32_t>(d.options) << 24u);
        uint64_t bvh_off = align_up_64(sizeof(AccelStructHeader), 64u);
        uint64_t blas_bvh_va = d.blas_gpu_va + bvh_off;
        if (d.blas_cpu && d.blas_cpu->magic == kAccelStructMagic && d.blas_cpu->hw_bvh_gpu_va != 0u) {
            blas_bvh_va = d.blas_cpu->hw_bvh_gpu_va;
            bvh_off = d.blas_cpu->hw_bvh_byte_offset;
        }
        hw.blas_bvh_gpu_va = blas_bvh_va;
        hw.bvh_offset = static_cast<uint32_t>(bvh_off);
        hw.reserved[0] = (static_cast<uint32_t>(d.mask) & 0xffu) |
                         ((static_cast<uint32_t>(d.options) & 0xffu) << 8u);
        dst_insts[wi++] = hw;
    }
    if (dst_as->bo && dst_as->bo->needs_cpu_cache_maint()) {
        const size_t inst_bytes = static_cast<size_t>(inst_count) * sizeof(HwBvh8InstanceDesc);
        runtime::SnapDevice::dcache_clean_poc(dst_insts, inst_bytes);
        (void)dev->flush_noncoherent_range(dst_as->bo.get(), dst_insts, inst_bytes,
                                           /*invalidate=*/false);
    }

    auto inst_buf = make_sub_buffer(dev, dst_as->bo, plan.hw_instances_byte_offset,
                                    static_cast<uint64_t>(inst_count) * sizeof(HwBvh8InstanceDesc));
    const bool use_sort = (inst_count > 8u);
    auto leaves_out = use_sort
                          ? make_sub_buffer(dev, scratch_bo, scratch_base + sl.staging_leaves_off,
                                            static_cast<uint64_t>(inst_count) * 64ull)
                          : make_sub_buffer(dev, dst_as->bo,
                                            plan.hw_bvh_byte_offset +
                                                static_cast<uint64_t>(plan.leaf_base_node) * 64ull,
                                            static_cast<uint64_t>(inst_count) * 64ull);
    auto aabb_a = make_sub_buffer(dev, scratch_bo, scratch_base + sl.aabb_a_off,
                                  std::max<uint64_t>(inst_count, plan.total_hw_nodes) * 32ull);
    auto aabb_b = make_sub_buffer(dev, scratch_bo, scratch_base + sl.aabb_b_off,
                                  std::max<uint64_t>(inst_count, plan.total_hw_nodes) * 32ull);
    if (!inst_buf || !leaves_out || !aabb_a || !aabb_b) return false;

    TlasEmitParams ep{inst_count, {}};
    cb->compute_set_pipeline(emit_tlas_leaves_);
    cb->compute_set_buffer(0u, inst_buf, 0u);
    cb->compute_set_buffer(1u, leaves_out, 0u);
    cb->compute_set_buffer(2u, aabb_a, 0u);
    cb->compute_set_bytes(3u, &ep, sizeof(ep));
    cb->compute_dispatch_threads(dispatch_1d_threads(inst_count), 1u, 1u,
                                 local_1d_threads(inst_count), 1u, 1u);
    cb->compute_memory_barrier();

    auto cur_aabb = aabb_a;
    auto nxt_aabb = aabb_b;
    if (use_sort) {
        auto aabb_red = make_sub_buffer(dev, scratch_bo, scratch_base + sl.aabb_red_off,
                                        static_cast<uint64_t>((inst_count + 7u) / 8u) * 32ull);
        if (!aabb_red) return false;
        uint32_t red_cnt = inst_count;
        auto red_in = aabb_a;
        auto red_out = aabb_b;
        bool first_red = true;
        while (red_cnt > 1u) {
            const uint32_t out_c = (red_cnt + 7u) / 8u;
            ReduceParams rp{red_cnt, {}};
            cb->compute_set_pipeline(bounds_reduce_);
            cb->compute_set_buffer(0u, red_in, 0u);
            cb->compute_set_buffer(1u, red_out, 0u);
            cb->compute_set_bytes(2u, &rp, sizeof(rp));
            cb->compute_dispatch_threads(dispatch_1d_threads(out_c), 1u, 1u,
                                         local_1d_threads(out_c), 1u, 1u);
            cb->compute_memory_barrier();
            red_cnt = out_c;
            if (first_red) {
                red_in = aabb_b;
                red_out = aabb_red;
                first_red = false;
            } else {
                std::swap(red_in, red_out);
            }
        }
        auto morton_buf = make_sub_buffer(dev, scratch_bo, scratch_base + sl.morton_off,
                                          static_cast<uint64_t>(sl.sort_count) * 8ull);
        if (!morton_buf) return false;
        MortonParams mp{inst_count, sl.sort_count, {}};
        cb->compute_set_pipeline(morton_);
        cb->compute_set_buffer(0u, aabb_a, 0u);
        cb->compute_set_buffer(1u, red_in, 0u);
        cb->compute_set_buffer(2u, morton_buf, 0u);
        cb->compute_set_bytes(3u, &mp, sizeof(mp));
        cb->compute_dispatch_threads(dispatch_1d_threads(sl.sort_count), 1u, 1u,
                                     local_1d_threads(sl.sort_count), 1u, 1u);
        cb->compute_memory_barrier();

        for (uint32_t k = 2u; k <= sl.sort_count; k <<= 1u) {
            for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                BitonicParams bp{sl.sort_count, k, j, 0u};
                cb->compute_set_pipeline(bitonic_step_);
                cb->compute_set_buffer(0u, morton_buf, 0u);
                cb->compute_set_bytes(1u, &bp, sizeof(bp));
                cb->compute_dispatch_threads(dispatch_1d_threads(sl.sort_count), 1u, 1u,
                                             local_1d_threads(sl.sort_count), 1u, 1u);
                cb->compute_memory_barrier();
            }
        }
        auto final_leaves = make_sub_buffer(
            dev, dst_as->bo,
            plan.hw_bvh_byte_offset + static_cast<uint64_t>(plan.leaf_base_node) * 64ull,
            static_cast<uint64_t>(inst_count) * 64ull);
        if (!final_leaves) return false;
        ScatterParams sp{inst_count, {}};
        cb->compute_set_pipeline(scatter_leaves_);
        cb->compute_set_buffer(0u, morton_buf, 0u);
        cb->compute_set_buffer(1u, leaves_out, 0u);
        cb->compute_set_buffer(2u, aabb_a, 0u);
        cb->compute_set_buffer(3u, final_leaves, 0u);
        cb->compute_set_buffer(4u, aabb_b, 0u);
        cb->compute_set_bytes(5u, &sp, sizeof(sp));
        cb->compute_dispatch_threads(dispatch_1d_threads(inst_count), 1u, 1u,
                                     local_1d_threads(inst_count), 1u, 1u);
        cb->compute_memory_barrier();
        cur_aabb = aabb_b;
        nxt_aabb = aabb_a;
    }

    uint32_t child_cnt = inst_count;
    uint32_t first_child_id = plan.leaf_base_node;
    for (uint32_t li = 0u; li < plan.level_count; ++li) {
        const uint32_t nc = plan.level_counts[li];
        const uint32_t noff = plan.level_offsets[li];
        auto out_nodes = make_sub_buffer(dev, dst_as->bo,
                                         plan.hw_bvh_byte_offset + static_cast<uint64_t>(noff) * 64ull,
                                         static_cast<uint64_t>(nc) * 64ull);
        if (!out_nodes) return false;
        LevelParams lp{child_cnt, first_child_id, 1u, nc};
        cb->compute_set_pipeline(build_level_);
        cb->compute_set_buffer(0u, cur_aabb, 0u);
        cb->compute_set_buffer(1u, out_nodes, 0u);
        cb->compute_set_buffer(2u, nxt_aabb, 0u);
        cb->compute_set_bytes(3u, &lp, sizeof(lp));
        cb->compute_dispatch_threads(dispatch_1d_threads(nc), 1u, 1u,
                                     local_1d_threads(nc), 1u, 1u);
        cb->compute_memory_barrier();
        std::swap(cur_aabb, nxt_aabb);
        child_cnt = nc;
        first_child_id = noff;
    }

    auto hdr_buf = make_sub_buffer(dev, dst_as->bo, 0u, sizeof(AccelStructHeader));
    if (!hdr_buf) return false;
    const uint64_t dst_va = dst_as->gpu_address();
    HeaderParams hp{
        1u,
        inst_count,
        static_cast<uint32_t>(dst_va & 0xffffffffull),
        static_cast<uint32_t>((dst_va >> 32u) & 0xffffffffull),
        static_cast<uint32_t>(plan.hw_bvh_byte_offset),
        static_cast<uint32_t>(plan.hw_instances_byte_offset),
        plan.total_hw_nodes,
        inst_count,
        0u,
        static_cast<uint32_t>(plan.total_bytes & 0xffffffffull),
        static_cast<uint32_t>((plan.total_bytes >> 32u) & 0xffffffffull),
        0u,
    };
    cb->compute_set_pipeline(write_header_);
    cb->compute_set_buffer(0u, hdr_buf, 0u);
    cb->compute_set_buffer(1u, cur_aabb, 0u);
    cb->compute_set_bytes(2u, &hp, sizeof(hp));
    cb->compute_dispatch_threads(1u, 1u, 1u, 1u, 1u, 1u);
    cb->compute_memory_barrier();

    dst_as->is_tlas = true;
    dst_as->bvh_level_plan = plan;
    return true;
}

bool GpuBvh8Builder::encode_copy_compact(runtime::SnapDevice* dev,
                                         runtime::SnapCommandBuffer* cb,
                                         const std::shared_ptr<runtime::SnapAccelerationStructure>& src_as,
                                         const std::shared_ptr<runtime::SnapAccelerationStructure>& dst_as) {
    if (!dev || !cb || !src_as || !dst_as || !src_as->bo || !dst_as->bo) return false;
    const uint64_t copy_bytes = std::min<uint64_t>(src_as->size, dst_as->size);
    const uint32_t total_dw = static_cast<uint32_t>(copy_bytes / 4ull);
    if (total_dw < (sizeof(AccelStructHeader) / 4u)) return false;
    if (!ensure_compiled(dev)) return false;

    auto src_buf = make_sub_buffer(dev, src_as->bo, 0u, copy_bytes);
    auto dst_buf = make_sub_buffer(dev, dst_as->bo, 0u, copy_bytes);
    if (!src_buf || !dst_buf) return false;
    const uint64_t sva = src_as->gpu_address();
    const uint64_t dva = dst_as->gpu_address();
    CopyCompactParams cp{
        total_dw,
        static_cast<uint32_t>(sva & 0xffffffffull),
        static_cast<uint32_t>((sva >> 32u) & 0xffffffffull),
        static_cast<uint32_t>(dva & 0xffffffffull),
        static_cast<uint32_t>((dva >> 32u) & 0xffffffffull),
        {},
    };
    cb->compute_set_pipeline(copy_compact_);
    cb->compute_set_buffer(0u, src_buf, 0u);
    cb->compute_set_buffer(1u, dst_buf, 0u);
    cb->compute_set_bytes(2u, &cp, sizeof(cp));
    cb->compute_dispatch_threads(dispatch_1d_threads(total_dw), 1u, 1u,
                                 local_1d_threads(total_dw), 1u, 1u);
    cb->compute_memory_barrier();
    dst_as->is_tlas = src_as->is_tlas;
    dst_as->bvh_level_plan = src_as->bvh_level_plan;
    return true;
}

} // namespace snapmetal::apple8
