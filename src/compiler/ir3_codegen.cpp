#include "snapmetal/ir3_codegen.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <optional>
#include <queue>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace snapmetal::compiler {

namespace {

enum class HazardKind : uint8_t {
    None = 0,
    Ss, // Cat4 EFU result
    Sy, // Cat5/Cat6 memory/texture load result
};

struct RegAlloc {
    ir3::Reg reg{};
    ir3::Reg hi_reg{}; // Valid for Ptr64 (lo=reg, hi=hi_reg)
    bool is_const_imm = false;
    uint64_t imm_bits = 0;
    HazardKind hazard = HazardKind::None;
};

inline constexpr size_t kSchedSlotCount = 484u; // [0..383] MERGEDREGS 16b GPRs, [384..387] p0, [388..451] 64 half-width shared r48..r55, [452..483] r56..r63

template <typename Fn>
void for_each_sched_slot(ir3::Reg r, Fn&& fn) noexcept {
    if (r.is_p0()) {
        fn(static_cast<size_t>(384u + (r.comp & 0x3u)));
        return;
    }
    const uint32_t id = r.encoded_id();
    if (id < 192u) {
        if (r.is_half()) {
            fn(static_cast<size_t>(id));
        } else {
            fn(static_cast<size_t>(id * 2u));
            fn(static_cast<size_t>(id * 2u + 1u));
        }
    } else if (id < 224u) {
        // Adreno 750 shared registers r48..r55 are merged (r48.z = hr49.xy, r49.x = hr50.xy):
        // track as 64 half-width slots [388..451] so full/half shared hazards are detected accurately.
        const uint32_t s_off = id - 192u; // (num - 48) * 4 + comp
        if (r.is_half()) {
            fn(static_cast<size_t>(388u + s_off));
        } else {
            fn(static_cast<size_t>(388u + s_off * 2u));
            fn(static_cast<size_t>(388u + s_off * 2u + 1u));
        }
    } else if (id < 256u) {
        fn(static_cast<size_t>(452u + (id - 224u)));
    }
}

bool is_compute_like_stage(ShaderStage s) noexcept {
    return s == ShaderStage::Compute || s == ShaderStage::Tile ||
           s == ShaderStage::Mesh || s == ShaderStage::Object ||
           s == ShaderStage::Intersection;
}

bool is_tex_vec4_op(Op op) noexcept {
    return op == Op::TexSample2D || op == Op::TexSample2DLod ||
           op == Op::TexSample3D || op == Op::TexSample3DLod ||
           op == Op::TexFetch2D || op == Op::TexSize2D || op == Op::TexInfo2D ||
           op == Op::ColorFetch || op == Op::ImageLoad2D ||
           op == Op::TexGather || op == Op::TexSampleEx ||
           op == Op::TexFetchEx || op == Op::TexQueryEx ||
           op == Op::ImageLoadEx;
}

bool is_atomic_op(Op op) noexcept {
    return op == Op::AtomicGlobal || op == Op::AtomicLocal || op == Op::AtomicImage;
}

bool has_multi_def_lanes(const Inst& ins) noexcept {
    if (is_tex_vec4_op(ins.op) || ins.op == Op::RayIntersect) return true;
    if (ins.vector_def4 != 0u) return true;
    if (is_atomic_op(ins.op)) {
        if (ins.subop == static_cast<uint8_t>(AtomicTypeMode::U64)) return true;
        for (uint32_t lid : ins.vector_defs) {
            if (lid != 0u) return true;
        }
    }
    return false;
}

float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp = (h >> 10u) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x3ffu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t f32_to_f16_bits_exact_pow2(float f, bool* ok) noexcept {
    *ok = false;
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xffu) - 127;
    const uint32_t mant = bits & 0x7fffffu;
    if (mant != 0u || exp < -14 || exp > 15) return 0u;
    *ok = true;
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 15) << 10u));
}

bool is_cat4_efu_op(Op op) noexcept {
    return op == Op::FRcp || op == Op::FRsq || op == Op::FSqrt ||
           op == Op::FExp2 || op == Op::FLog2 || op == Op::FSin || op == Op::FCos;
}

bool is_cse_pure_op(Op op) noexcept {
    switch (op) {
        case Op::FAdd:
        case Op::FSub:
        case Op::FMul:
        case Op::FMad:
        case Op::FMin:
        case Op::FMax:
        case Op::FNeg:
        case Op::FAbs:
        case Op::FRcp:
        case Op::FRsq:
        case Op::FExp2:
        case Op::FLog2:
        case Op::FSqrt:
        case Op::FSin:
        case Op::FCos:
        case Op::FFloor:
        case Op::FCeil:
        case Op::FTrunc:
        case Op::FRndne:
        case Op::FSat:
        case Op::FCmp:
        case Op::IAdd:
        case Op::ISub:
        case Op::IMul:
        case Op::BitAnd:
        case Op::BitOr:
        case Op::BitXor:
        case Op::BitOp:
        case Op::Shl:
        case Op::Shr:
        case Op::AShr:
        case Op::ICmp:
        case Op::Select:
        case Op::FPExt:
        case Op::FPTrunc:
        case Op::SExt:
        case Op::ZExt:
        case Op::ITrunc:
        case Op::SIToFP:
        case Op::UIToFP:
        case Op::FPToSI:
        case Op::FPToUI:
            return true;
        default:
            return false;
    }
}

bool is_commutative_op(Op op) noexcept {
    switch (op) {
        case Op::FAdd:
        case Op::FMul:
        case Op::FMin:
        case Op::FMax:
        case Op::IAdd:
        case Op::IMul:
        case Op::BitAnd:
        case Op::BitOr:
        case Op::BitXor:
            return true;
        default:
            return false;
    }
}

/// Pre-FMA / Pre-Scheduler SnapIR optimization pass:
/// 1. Algebraic identity folding (`x+0 -> x`, `x*1 -> x`, `x*0 -> 0`, `1/y -> rcp(y)`,
///    `x/const -> x*(1/const)`, `FPTrunc(FPExt(h)) -> h`, integer identity ops).
/// 2. Explicit lowering of `FDiv` and F16 Cat4 EFU ops into FP32 `FPExt -> EFU -> FMul -> FPTrunc`
///    so `schedule_snapir_pass` hoists `cov.f16f32` (eliminating 5-cycle `(rpt4)nop`s), batches
///    independent Cat4 SFUs (collapsing `(ss)` stalls), enables CSE across shared divisors/converts,
///    and lets `fuse_fma_pass` fuse `FMul + FAdd` into `mad.f32`!
/// 3. Safe SSA copy propagation + windowed intra-BB CSE (`dist <= 64` to preserve THREAD128!).
void opt_snapir_pass(SnapFunction& fn) {
    static const bool opt_disabled = []() noexcept {
        const char* v = std::getenv("SNAPMETAL_NO_IR_OPT");
        return v && v[0] == '1';
    }();
    if (opt_disabled || fn.insts.empty()) return;

    struct ConstRec {
        uint8_t kind = 0u; // 0=none, 1=ConstF32, 2=ConstF16, 3=ConstU32
        ValueType type = ValueType::Void;
        uint64_t imm_bits = 0ull;
    };
    struct UnaryRec {
        Op op = Op::Return;
        uint32_t src = 0u;
    };
    struct OptMeta {
        uint32_t max_id = 0u;
        bool any_phi_target = false;
        std::vector<uint8_t> is_phi_target;
        std::vector<uint8_t> is_tex_def;
        std::vector<uint8_t> has_vtype;
        std::vector<ValueType> vtypes;
        std::vector<ConstRec> consts;
        std::vector<UnaryRec> unary_def;
    };
    auto collect_meta = [&](bool need_unary) -> OptMeta {
        OptMeta m{};
        uint32_t max_id = 0u;
        for (const Inst& ins : fn.insts) {
            if (ins.id > max_id) max_id = ins.id;
            if (ins.op == Op::Mov && ins.aux_id > max_id) max_id = ins.aux_id;
            for (uint32_t lid : ins.vector_defs) {
                if (lid > max_id) max_id = lid;
            }
            if (ins.vector_def4 > max_id) max_id = ins.vector_def4;
            for (uint32_t op_id : ins.operands) {
                if (op_id > max_id) max_id = op_id;
            }
        }
        m.max_id = max_id;
        const size_t cap = static_cast<size_t>(max_id) + 1u;
        m.is_phi_target.assign(cap, 0u);
        m.is_tex_def.assign(cap, 0u);
        m.has_vtype.assign(cap, 0u);
        m.vtypes.assign(cap, ValueType::Void);
        m.consts.assign(cap, ConstRec{});
        if (need_unary) m.unary_def.assign(cap, UnaryRec{});
        for (const Inst& ins : fn.insts) {
            if (ins.dead) continue;
            if (ins.op == Op::Mov && ins.aux_id != 0u) {
                m.is_phi_target[ins.aux_id] = 1u;
                m.any_phi_target = true;
                m.has_vtype[ins.aux_id] = 1u;
                m.vtypes[ins.aux_id] = ins.type;
            } else if (ins.id != 0u) {
                m.has_vtype[ins.id] = 1u;
                m.vtypes[ins.id] = ins.type;
            }
            if (has_multi_def_lanes(ins)) {
                for (uint32_t lid : ins.vector_defs) {
                    if (lid != 0u) m.is_tex_def[lid] = 1u;
                }
                if (ins.vector_def4 != 0u) m.is_tex_def[ins.vector_def4] = 1u;
            }
            if (ins.op == Op::ConstF32) {
                m.consts[ins.id] = {1u, ins.type, ins.imm_bits};
            } else if (ins.op == Op::ConstF16) {
                m.consts[ins.id] = {2u, ins.type, ins.imm_bits};
            } else if (ins.op == Op::ConstU32) {
                m.consts[ins.id] = {3u, ins.type, ins.imm_bits};
            } else if (need_unary && (ins.op == Op::FPExt || ins.op == Op::FPTrunc) &&
                       ins.operands.size() == 1u) {
                m.unary_def[ins.id] = {ins.op, ins.operands[0]};
            }
        }
        return m;
    };

    auto get_const_f = [&](const std::vector<ConstRec>& cm, uint32_t id,
                           bool* is_f, double* out_val, uint32_t* out_raw) noexcept -> bool {
        if (id >= cm.size() || cm[id].kind == 0u) return false;
        const ConstRec& ci = cm[id];
        if (ci.kind == 1u) {
            uint32_t raw = static_cast<uint32_t>(ci.imm_bits & 0xffffffffull);
            float f = 0.0f;
            std::memcpy(&f, &raw, sizeof(f));
            *is_f = true;
            *out_val = static_cast<double>(f);
            *out_raw = raw;
            return true;
        }
        if (ci.kind == 2u) {
            uint16_t raw = static_cast<uint16_t>(ci.imm_bits & 0xffffull);
            *is_f = true;
            *out_val = static_cast<double>(f16_bits_to_f32(raw));
            *out_raw = raw;
            return true;
        }
        if (ci.kind == 3u && !is_float_type(ci.type) && ci.type != ValueType::Ptr64) {
            *is_f = false;
            *out_val = 0.0;
            *out_raw = static_cast<uint32_t>(ci.imm_bits & 0xffffffffull);
            return true;
        }
        return false;
    };

    // Pass A: Algebraic simplification + FDiv / F16-EFU decomposition.
    {
        OptMeta meta = collect_meta(true);
        auto& const_map = meta.consts;
        uint32_t next_id = meta.max_id + 1u;
        std::vector<Inst> rebuilt;
        rebuilt.reserve(fn.insts.size() + fn.insts.size() / 8u + 16u);

        auto make_const_f32 = [&](float val) -> uint32_t {
            uint32_t bits = 0u;
            std::memcpy(&bits, &val, sizeof(bits));
            Inst c{};
            c.id = next_id++;
            c.op = Op::ConstF32;
            c.type = ValueType::F32;
            c.imm_bits = bits;
            rebuilt.push_back(c);
            return c.id;
        };
        auto make_const_f16 = [&](uint16_t bits) -> uint32_t {
            Inst c{};
            c.id = next_id++;
            c.op = Op::ConstF16;
            c.type = ValueType::F16;
            c.imm_bits = bits;
            rebuilt.push_back(c);
            return c.id;
        };

        for (Inst& ins : fn.insts) {
            if (ins.dead) {
                rebuilt.push_back(std::move(ins));
                continue;
            }
            const bool is_h = is_half_type(ins.type);

            if ((ins.op == Op::FAdd || ins.op == Op::FSub || ins.op == Op::FMul ||
                 ins.op == Op::FDiv) &&
                ins.operands.size() == 2u) {
                bool is_f0 = false, is_f1 = false;
                double v0 = 0.0, v1 = 0.0;
                uint32_t r0 = 0u, r1 = 0u;
                const bool c0 = get_const_f(const_map, ins.operands[0], &is_f0, &v0, &r0) && is_f0;
                const bool c1 = get_const_f(const_map, ins.operands[1], &is_f1, &v1, &r1) && is_f1;

                if (ins.op == Op::FAdd) {
                    if (c0 && v0 == 0.0) {
                        ins.op = Op::Mov;
                        ins.operands = {ins.operands[1]};
                        rebuilt.push_back(std::move(ins));
                        continue;
                    }
                    if (c1 && v1 == 0.0) {
                        ins.op = Op::Mov;
                        ins.operands = {ins.operands[0]};
                        rebuilt.push_back(std::move(ins));
                        continue;
                    }
                } else if (ins.op == Op::FSub) {
                    if (c1 && v1 == 0.0) {
                        ins.op = Op::Mov;
                        ins.operands = {ins.operands[0]};
                        rebuilt.push_back(std::move(ins));
                        continue;
                    }
                } else if (ins.op == Op::FMul) {
                    if ((c0 && v0 == 0.0) || (c1 && v1 == 0.0)) {
                        ins.op = is_h ? Op::ConstF16 : Op::ConstF32;
                        ins.operands.clear();
                        ins.imm_bits = 0u;
                        if (ins.id < const_map.size()) {
                            const_map[ins.id] = {static_cast<uint8_t>(is_h ? 2u : 1u), ins.type, 0ull};
                        }
                        rebuilt.push_back(std::move(ins));
                        continue;
                    }
                    if (c0 && v0 == 1.0) {
                        ins.op = Op::Mov;
                        ins.operands = {ins.operands[1]};
                        rebuilt.push_back(std::move(ins));
                        continue;
                    }
                    if (c1 && v1 == 1.0) {
                        ins.op = Op::Mov;
                        ins.operands = {ins.operands[0]};
                        rebuilt.push_back(std::move(ins));
                        continue;
                    }
                    if (c0 && v0 == -1.0) {
                        ins.op = Op::FNeg;
                        ins.operands = {ins.operands[1]};
                        rebuilt.push_back(std::move(ins));
                        continue;
                    }
                    if (c1 && v1 == -1.0) {
                        ins.op = Op::FNeg;
                        ins.operands = {ins.operands[0]};
                        rebuilt.push_back(std::move(ins));
                        continue;
                    }
                } else if (ins.op == Op::FDiv) {
                    const uint32_t a_id = ins.operands[0];
                    const uint32_t b_id = ins.operands[1];
                    if (c1 && v1 == 1.0) {
                        ins.op = Op::Mov;
                        ins.operands = {a_id};
                        rebuilt.push_back(std::move(ins));
                        continue;
                    }
                    if (c1 && v1 == -1.0) {
                        ins.op = Op::FNeg;
                        ins.operands = {a_id};
                        rebuilt.push_back(std::move(ins));
                        continue;
                    }
                    if (c1 && std::isfinite(v1) && std::abs(v1) > 1e-30) {
                        const float inv_f = static_cast<float>(1.0 / v1);
                        if (std::isfinite(inv_f) && inv_f != 0.0f) {
                            if (!is_h) {
                                const uint32_t cid = make_const_f32(inv_f);
                                ins.op = Op::FMul;
                                ins.operands = {a_id, cid};
                                rebuilt.push_back(std::move(ins));
                                continue;
                            } else {
                                bool exact_p2 = false;
                                const uint16_t inv_h = f32_to_f16_bits_exact_pow2(inv_f, &exact_p2);
                                if (exact_p2) {
                                    const uint32_t cid = make_const_f16(inv_h);
                                    ins.op = Op::FMul;
                                    ins.operands = {a_id, cid};
                                    rebuilt.push_back(std::move(ins));
                                    continue;
                                }
                                // Non-pow2 F16 division by constant: compute in F32 (0 ULP F16 error, 0 SFU!).
                                Inst ext_a{};
                                ext_a.id = next_id++;
                                ext_a.op = Op::FPExt;
                                ext_a.type = ValueType::F32;
                                ext_a.operands = {a_id};
                                rebuilt.push_back(ext_a);
                                const uint32_t cid = make_const_f32(inv_f);
                                Inst mul{};
                                mul.id = next_id++;
                                mul.op = Op::FMul;
                                mul.type = ValueType::F32;
                                mul.operands = {ext_a.id, cid};
                                rebuilt.push_back(mul);
                                ins.op = Op::FPTrunc;
                                ins.type = ValueType::F16;
                                ins.operands = {mul.id};
                                rebuilt.push_back(std::move(ins));
                                continue;
                            }
                        }
                    }
                    // General FDiv -> explicit FRcp + FMul (with F32 promotion for F16 on A750).
                    if (!is_h) {
                        if (c0 && v0 == 1.0) {
                            ins.op = Op::FRcp;
                            ins.operands = {b_id};
                            rebuilt.push_back(std::move(ins));
                            continue;
                        }
                        Inst rcp{};
                        rcp.id = next_id++;
                        rcp.op = Op::FRcp;
                        rcp.type = ValueType::F32;
                        rcp.operands = {b_id};
                        rebuilt.push_back(rcp);
                        ins.op = Op::FMul;
                        ins.type = ValueType::F32;
                        ins.operands = {a_id, rcp.id};
                        rebuilt.push_back(std::move(ins));
                        continue;
                    } else {
                        Inst ext_b{};
                        ext_b.id = next_id++;
                        ext_b.op = Op::FPExt;
                        ext_b.type = ValueType::F32;
                        ext_b.operands = {b_id};
                        rebuilt.push_back(ext_b);
                        Inst rcp{};
                        rcp.id = next_id++;
                        rcp.op = Op::FRcp;
                        rcp.type = ValueType::F32;
                        rcp.operands = {ext_b.id};
                        rebuilt.push_back(rcp);
                        if (c0 && v0 == 1.0) {
                            ins.op = Op::FPTrunc;
                            ins.type = ValueType::F16;
                            ins.operands = {rcp.id};
                            rebuilt.push_back(std::move(ins));
                            continue;
                        }
                        Inst ext_a{};
                        ext_a.id = next_id++;
                        ext_a.op = Op::FPExt;
                        ext_a.type = ValueType::F32;
                        ext_a.operands = {a_id};
                        rebuilt.push_back(ext_a);
                        Inst mul{};
                        mul.id = next_id++;
                        mul.op = Op::FMul;
                        mul.type = ValueType::F32;
                        mul.operands = {ext_a.id, rcp.id};
                        rebuilt.push_back(mul);
                        ins.op = Op::FPTrunc;
                        ins.type = ValueType::F16;
                        ins.operands = {mul.id};
                        rebuilt.push_back(std::move(ins));
                        continue;
                    }
                }
            }

            // Decompose F16 Cat4 EFU ops into explicit FPExt -> F32 EFU -> FPTrunc so scheduler
            // hides the 6-cycle Cat1->Cat4 delay and batches independent SFU ops.
            if (is_cat4_efu_op(ins.op) && is_h && ins.operands.size() == 1u) {
                Inst ext{};
                ext.id = next_id++;
                ext.op = Op::FPExt;
                ext.type = ValueType::F32;
                ext.operands = {ins.operands[0]};
                rebuilt.push_back(ext);
                Inst efu{};
                efu.id = next_id++;
                efu.op = ins.op;
                efu.type = ValueType::F32;
                efu.operands = {ext.id};
                rebuilt.push_back(efu);
                ins.op = Op::FPTrunc;
                ins.type = ValueType::F16;
                ins.operands = {efu.id};
                rebuilt.push_back(std::move(ins));
                continue;
            }

            // Exact FPTrunc(FPExt(x_f16)) -> Mov(x_f16).
            if (ins.op == Op::FPTrunc && ins.type == ValueType::F16 && ins.operands.size() == 1u) {
                const uint32_t op0 = ins.operands[0];
                if (op0 < meta.unary_def.size() && meta.unary_def[op0].op == Op::FPExt) {
                    const uint32_t orig_id = meta.unary_def[op0].src;
                    if (orig_id < meta.is_phi_target.size() && !meta.is_phi_target[orig_id] &&
                        meta.has_vtype[orig_id] && meta.vtypes[orig_id] == ValueType::F16) {
                        ins.op = Op::Mov;
                        ins.operands = {orig_id};
                        rebuilt.push_back(std::move(ins));
                        continue;
                    }
                }
            }

            // Integer algebraic identities.
            if ((ins.op == Op::IAdd || ins.op == Op::ISub || ins.op == Op::IMul ||
                 ins.op == Op::BitAnd || ins.op == Op::BitOr || ins.op == Op::BitXor ||
                 ins.op == Op::Shl || ins.op == Op::Shr || ins.op == Op::AShr) &&
                ins.operands.size() == 2u) {
                bool is_f0 = false, is_f1 = false;
                double v0 = 0.0, v1 = 0.0;
                uint32_t r0 = 0u, r1 = 0u;
                const bool c0 = get_const_f(const_map, ins.operands[0], &is_f0, &v0, &r0) && !is_f0;
                const bool c1 = get_const_f(const_map, ins.operands[1], &is_f1, &v1, &r1) && !is_f1;
                if (ins.op == Op::IAdd || ins.op == Op::BitOr || ins.op == Op::BitXor) {
                    if (c0 && r0 == 0u) {
                        ins.op = Op::Mov;
                        ins.operands = {ins.operands[1]};
                    } else if (c1 && r1 == 0u) {
                        ins.op = Op::Mov;
                        ins.operands = {ins.operands[0]};
                    }
                } else if (ins.op == Op::ISub || ins.op == Op::Shl || ins.op == Op::Shr ||
                           ins.op == Op::AShr) {
                    if (c1 && r1 == 0u) {
                        ins.op = Op::Mov;
                        ins.operands = {ins.operands[0]};
                    }
                } else if (ins.op == Op::IMul) {
                    if (c0 && r0 == 1u) {
                        ins.op = Op::Mov;
                        ins.operands = {ins.operands[1]};
                    } else if (c1 && r1 == 1u) {
                        ins.op = Op::Mov;
                        ins.operands = {ins.operands[0]};
                    } else if ((c0 && r0 == 0u) || (c1 && r1 == 0u)) {
                        ins.op = Op::ConstU32;
                        ins.operands.clear();
                        ins.imm_bits = 0u;
                        if (ins.id < const_map.size()) const_map[ins.id] = {3u, ins.type, 0ull};
                    }
                } else if (ins.op == Op::BitAnd) {
                    if ((c0 && r0 == 0u) || (c1 && r1 == 0u)) {
                        ins.op = Op::ConstU32;
                        ins.operands.clear();
                        ins.imm_bits = 0u;
                        if (ins.id < const_map.size()) const_map[ins.id] = {3u, ins.type, 0ull};
                    }
                }
            }

            // Select with constant condition or identical branches.
            if (ins.op == Op::Select && ins.operands.size() == 3u) {
                const uint32_t c_id = ins.operands[0];
                const uint32_t t_id = ins.operands[1];
                const uint32_t f_id = ins.operands[2];
                bool folded_sel = false;
                if (t_id == f_id) {
                    ins.op = Op::Mov;
                    ins.operands = {t_id};
                    folded_sel = true;
                } else if (t_id < const_map.size() && f_id < const_map.size() &&
                           const_map[t_id].kind != 0u &&
                           const_map[t_id].kind == const_map[f_id].kind &&
                           const_map[t_id].type == const_map[f_id].type &&
                           const_map[t_id].imm_bits == const_map[f_id].imm_bits) {
                    ins.op = Op::Mov;
                    ins.operands = {t_id};
                    folded_sel = true;
                }
                if (!folded_sel) {
                    bool is_fc = false;
                    double vc = 0.0;
                    uint32_t rc = 0u;
                    if (get_const_f(const_map, c_id, &is_fc, &vc, &rc) && !is_fc) {
                        ins.op = Op::Mov;
                        ins.operands = {(rc != 0u) ? t_id : f_id};
                    }
                }
            }

            rebuilt.push_back(std::move(ins));
        }
        fn.insts = std::move(rebuilt);
    }

    // Pass B: Safe non-PHI same-type copy propagation + windowed intra-BB CSE (2 rounds).
    for (int round = 0; round < 2; ++round) {
        OptMeta meta = collect_meta(false);
        const size_t id_cap = static_cast<size_t>(meta.max_id) + 1u;

        // 0. Uniform-constant PHI target collapse: if every live definition of a `phi_target`
        //    slot `T` is `Op::Mov(aux_id=T, const_id)` with the exact same constant bits/type
        //    (e.g. unused dest_0/1/2 +qnan splats across switch cases), treat `T` as that constant
        //    so it never occupies a persistent GPR across the shader.
        std::vector<uint32_t> copy_of(id_cap, 0u);
        bool any_copy = false;
        if (meta.any_phi_target) {
            struct PhiConstInfo {
                uint32_t const_id = 0u;
                uint8_t kind = 0u;
                ValueType type = ValueType::Void;
                uint64_t imm_bits = 0ull;
                bool ok = true;
            };
            std::unordered_map<uint32_t, PhiConstInfo> phi_const;
            for (const Inst& ins : fn.insts) {
                if (ins.dead) continue;
                if (ins.id != 0u && meta.is_phi_target[ins.id]) {
                    phi_const[ins.id].ok = false;
                }
                if (ins.op == Op::Mov && ins.aux_id != 0u && meta.is_phi_target[ins.aux_id]) {
                    auto& pci = phi_const[ins.aux_id];
                    if (!pci.ok) continue;
                    if (ins.operands.size() != 1u || meta.is_tex_def[ins.aux_id]) {
                        pci.ok = false;
                        continue;
                    }
                    const uint32_t op0 = ins.operands[0];
                    if (op0 >= meta.consts.size() || meta.consts[op0].kind == 0u ||
                        meta.consts[op0].type != ins.type) {
                        pci.ok = false;
                        continue;
                    }
                    const ConstRec& cr = meta.consts[op0];
                    if (pci.const_id == 0u) {
                        pci.const_id = op0;
                        pci.kind = cr.kind;
                        pci.type = cr.type;
                        pci.imm_bits = cr.imm_bits;
                    } else if (pci.kind != cr.kind || pci.type != cr.type ||
                               pci.imm_bits != cr.imm_bits) {
                        pci.ok = false;
                    }
                }
            }
            for (const auto& [tid, pci] : phi_const) {
                if (pci.ok && pci.const_id != 0u) {
                    copy_of[tid] = pci.const_id;
                    any_copy = true;
                    meta.is_phi_target[tid] = 0u;
                }
            }
        }

        // 1. Copy-propagate pure SSA Op::Mov (aux_id == 0, non-tex-unpack, non-PHI, same ValueType).
        for (const Inst& ins : fn.insts) {
            if (ins.dead || ins.op != Op::Mov || ins.aux_id != 0u || ins.operands.size() != 1u) {
                continue;
            }
            if (meta.is_tex_def[ins.id] || meta.is_phi_target[ins.id]) continue;
            uint32_t src = ins.operands[0];
            if (src == 0u || src >= id_cap || meta.is_phi_target[src]) continue;
            if (!meta.has_vtype[src] || meta.vtypes[src] != ins.type) continue;
            copy_of[ins.id] = src;
            any_copy = true;
        }
        auto resolve_copy = [&](uint32_t id) noexcept -> uint32_t {
            uint32_t cur = id;
            for (int depth = 0; depth < 16; ++depth) {
                if (cur >= id_cap) break;
                const uint32_t nxt = copy_of[cur];
                if (nxt == 0u || nxt == cur) break;
                cur = nxt;
            }
            return cur;
        };
        if (any_copy) {
            for (Inst& ins : fn.insts) {
                if (ins.dead) continue;
                for (uint32_t& op_id : ins.operands) {
                    op_id = resolve_copy(op_id);
                }
            }
        }

        // 2. Windowed intra-BB CSE (max distance = 64 insts so register pressure & THREAD128 stay flat!).
        struct CseKey {
            uint8_t op = 0;
            uint8_t ty = 0;
            uint8_t comp = 0;
            uint8_t flag = 0;
            uint8_t subop = 0;
            uint32_t a = 0;
            uint32_t b = 0;
            uint32_t c = 0;
            bool operator==(const CseKey& o) const noexcept {
                return op == o.op && ty == o.ty && comp == o.comp && flag == o.flag &&
                       subop == o.subop && a == o.a && b == o.b && c == o.c;
            }
        };
        struct CseKeyHash {
            size_t operator()(const CseKey& k) const noexcept {
                uint64_t h = (static_cast<uint64_t>(k.subop) << 32u) |
                             (static_cast<uint64_t>(k.op) << 24u) |
                             (static_cast<uint64_t>(k.ty) << 16u) |
                             (static_cast<uint64_t>(k.comp) << 8u) | k.flag;
                h = (h * 0x9e3779b97f4a7c15ull) ^ (static_cast<uint64_t>(k.a) << 32u) ^ k.b;
                h = (h * 0x9e3779b97f4a7c15ull) ^ k.c;
                return static_cast<size_t>(h ^ (h >> 33u));
            }
        };
        std::unordered_map<CseKey, std::pair<uint32_t, size_t>, CseKeyHash> cse_tbl;
        cse_tbl.reserve(128u);
        bool cse_changed = false;
        constexpr size_t kMaxCseWindow = 64u;
        for (size_t i = 0u; i < fn.insts.size(); ++i) {
            Inst& ins = fn.insts[i];
            if (ins.dead) continue;
            if (ins.op == Op::Label || ins.op == Op::Branch || ins.op == Op::CondBranch ||
                ins.op == Op::Return || ins.op == Op::Discard || ins.op == Op::Barrier ||
                ins.op == Op::MemFence || ins.op == Op::QuadOp || ins.op == Op::SimdOp ||
                ins.op == Op::RayIntersect || (ins.op == Op::Mov && ins.aux_id != 0u)) {
                cse_tbl.clear();
                continue;
            }
            if (!is_cse_pure_op(ins.op) || ins.id == 0u || meta.is_phi_target[ins.id] ||
                ins.operands.empty() || ins.operands.size() > 3u) {
                continue;
            }
            CseKey key{};
            key.op = static_cast<uint8_t>(ins.op);
            key.ty = static_cast<uint8_t>(ins.type);
            key.comp = ins.comp;
            key.flag = ins.flag ? 1u : 0u;
            key.subop = ins.subop;
            key.a = ins.operands[0];
            key.b = (ins.operands.size() >= 2u) ? ins.operands[1] : 0u;
            key.c = (ins.operands.size() >= 3u) ? ins.operands[2] : 0u;
            if (is_commutative_op(ins.op) && ins.operands.size() == 2u && key.a > key.b) {
                std::swap(key.a, key.b);
            } else if (ins.op == Op::FMad && ins.operands.size() == 3u && key.a > key.b) {
                std::swap(key.a, key.b);
            }
            auto it = cse_tbl.find(key);
            if (it != cse_tbl.end() && (i - it->second.second) <= kMaxCseWindow) {
                ins.op = Op::Mov;
                ins.operands = {it->second.first};
                ins.aux_id = 0u;
                cse_changed = true;
            } else {
                cse_tbl[key] = {ins.id, i};
            }
        }
        if (!cse_changed) break;
    }
}

uint32_t compute_max_inst_id(const SnapFunction& fn) noexcept {
    uint32_t mx = 0u;
    for (const Inst& ins : fn.insts) {
        if (ins.id > mx) mx = ins.id;
        if (ins.aux_id > mx) mx = ins.aux_id;
        for (uint32_t lid : ins.vector_defs) {
            if (lid > mx) mx = lid;
        }
        if (ins.vector_def4 > mx) mx = ins.vector_def4;
        for (uint32_t op_id : ins.operands) {
            if (op_id > mx) mx = op_id;
        }
    }
    return mx;
}

void fuse_fma_pass(SnapFunction& fn) {
    const uint32_t max_id = compute_max_inst_id(fn);
    std::vector<uint32_t> use_count(static_cast<size_t>(max_id) + 1u, 0u);
    std::vector<uint32_t> id_to_idx(static_cast<size_t>(max_id) + 1u, UINT32_MAX);
    bool has_cf = false;
    for (size_t i = 0; i < fn.insts.size(); ++i) {
        const auto& ins = fn.insts[i];
        id_to_idx[ins.id] = static_cast<uint32_t>(i);
        if (ins.dead) continue;
        if (ins.op == Op::Label || ins.op == Op::Branch || ins.op == Op::CondBranch) {
            has_cf = true;
        }
        for (uint32_t op_id : ins.operands) {
            ++use_count[op_id];
        }
    }

    for (size_t i = 0; i < fn.insts.size(); ++i) {
        Inst& ins = fn.insts[i];
        if (ins.dead || ins.op != Op::FAdd || ins.operands.size() != 2u) {
            continue;
        }
        auto try_fuse = [&](uint32_t maybe_mul_id, uint32_t addend_id) -> bool {
            const uint32_t midx = id_to_idx[maybe_mul_id];
            if (midx == UINT32_MAX || midx >= i) return false;
            Inst& mul = fn.insts[midx];
            if (mul.dead || mul.op != Op::FMul || mul.type != ins.type ||
                mul.operands.size() != 2u || use_count[mul.id] != 1u) {
                return false;
            }
            if (has_cf) {
                for (size_t k = static_cast<size_t>(midx) + 1u; k < i; ++k) {
                    const Op op = fn.insts[k].op;
                    if (op == Op::Label || op == Op::Branch || op == Op::CondBranch) {
                        return false;
                    }
                }
            }
            for (size_t k = static_cast<size_t>(midx) + 1u; k < i; ++k) {
                const auto& mid = fn.insts[k];
                if (!mid.dead && mid.op == Op::Mov && mid.aux_id != 0u &&
                    (mid.aux_id == mul.operands[0] || mid.aux_id == mul.operands[1])) {
                    return false;
                }
            }
            ins.op = Op::FMad;
            ins.operands = {mul.operands[0], mul.operands[1], addend_id};
            mul.dead = true;
            return true;
        };

        if (!try_fuse(ins.operands[0], ins.operands[1])) {
            (void)try_fuse(ins.operands[1], ins.operands[0]);
        }
    }
}

void fold_ptr_add_imm_pass(SnapFunction& fn) {
    struct PtrOff {
        uint32_t root = 0u;
        int64_t off = 0;
    };
    const uint32_t max_id = compute_max_inst_id(fn);
    const size_t cap = static_cast<size_t>(max_id) + 1u;
    // Guard against folding through mutated loop-induction PHI / alloca pointer roots:
    // if a pointer vreg is overwritten via `Op::Mov(aux_id = root)`, its value changes across
    // iterations or blocks, so folding a snapshot `PtrAddImm` back to `root` would read the
    // mutated value instead of the snapshot.
    std::vector<uint8_t> mutated(cap, 0u);
    for (const Inst& ins : fn.insts) {
        if (ins.dead) continue;
        if ((ins.op == Op::Mov || ins.op == Op::PtrAddImm) && ins.aux_id != 0u) {
            mutated[ins.aux_id] = 1u;
        }
    }
    struct AddImmEnt {
        uint32_t base = UINT32_MAX;
        int32_t off = 0;
    };
    std::vector<AddImmEnt> add_imm(cap);
    bool any_add_imm = false;
    for (const Inst& ins : fn.insts) {
        if (!ins.dead && ins.op == Op::PtrAddImm && ins.operands.size() >= 1u &&
            ins.aux_id == 0u && !mutated[ins.id] && !mutated[ins.operands[0]]) {
            add_imm[ins.id] = {ins.operands[0], ins.offset_bytes};
            any_add_imm = true;
        }
    }
    if (!any_add_imm) return;

    auto resolve = [&](uint32_t id) -> PtrOff {
        int64_t total = 0;
        uint32_t cur = id;
        for (int depth = 0; depth < 16; ++depth) {
            const AddImmEnt& e = add_imm[cur];
            if (e.base == UINT32_MAX) break;
            if (mutated[e.base]) break;
            total += e.off;
            cur = e.base;
        }
        return PtrOff{cur, total};
    };

    for (Inst& ins : fn.insts) {
        if (ins.dead) continue;
        if (ins.op == Op::LoadGlobal && ins.operands.size() >= 1u) {
            const PtrOff po = resolve(ins.operands[0]);
            const int64_t total = static_cast<int64_t>(ins.offset_bytes) + po.off;
            if (po.root != ins.operands[0] && total >= 0 && total <= 4095) {
                ins.operands[0] = po.root;
                ins.offset_bytes = static_cast<int32_t>(total);
            }
        } else if (ins.op == Op::StoreGlobal && ins.operands.size() >= 2u) {
            const PtrOff po = resolve(ins.operands[0]);
            const int64_t total = static_cast<int64_t>(ins.offset_bytes) + po.off;
            if (po.root != ins.operands[0] && total >= 0 && total <= 127) {
                ins.operands[0] = po.root;
                ins.offset_bytes = static_cast<int32_t>(total);
            }
        } else if (ins.op == Op::PtrAddImm && ins.operands.size() >= 1u) {
            const PtrOff po = resolve(ins.operands[0]);
            const int64_t total = static_cast<int64_t>(ins.offset_bytes) + po.off;
            if (po.root != ins.operands[0] && total >= -2147483648LL && total <= 2147483647LL) {
                ins.operands[0] = po.root;
                ins.offset_bytes = static_cast<int32_t>(total);
            }
        }
    }
}

bool has_side_effect(const Inst& ins,
                     ShaderStage stage,
                     const std::vector<uint8_t>& is_tex_def) noexcept {
    switch (ins.op) {
        case Op::Label:
        case Op::Branch:
        case Op::CondBranch:
        case Op::Return:
        case Op::StageOutput:
        case Op::StoreGlobal:
        case Op::StoreLocal:
        case Op::ColorStore:
        case Op::ImageStore2D:
        case Op::ImageStoreEx:
        case Op::ImageblockWrite:
        case Op::AtomicGlobal:
        case Op::AtomicLocal:
        case Op::AtomicImage:
        case Op::MemFence:
        case Op::QuadOp:
        case Op::SimdOp:
        case Op::RogLock:
        case Op::RogUnlock:
        case Op::Barrier:
        case Op::Discard:
        case Op::TexSample2D:
        case Op::TexSample2DLod:
        case Op::TexSample3D:
        case Op::TexSample3DLod:
        case Op::TexFetch2D:
        case Op::TexSize2D:
        case Op::TexInfo2D:
        case Op::ImageLoad2D:
        case Op::TexGather:
        case Op::TexSampleEx:
        case Op::TexFetchEx:
        case Op::TexQueryEx:
        case Op::ImageLoadEx:
        case Op::RayIntersect:
            return true;
        case Op::StageInput:
            // Vertex StageInputs define VFD attribute reflection even when unused; Fragment
            // StageInputs emit Cat2 `bary.f` instructions, so dead fragment varyings MUST be
            // eliminated to avoid zero-live-range WAW races onto subsequent Cat1 `mov` / `Param`
            // pointer registers (and wasted interpolation cycles).
            return stage != ShaderStage::Fragment;
        case Op::SysValue:
            return (ins.sysval == SysValueKind::VertexId ||
                    ins.sysval == SysValueKind::InstanceId);
        case Op::Param:
            return false; // Pure constant-RAM read; dead buffer params can be DCE'd safely.
        case Op::ColorFetch:
            return true; // Eliminated explicitly in dce_pass when all 4 vector_defs are unused.
        case Op::Mov:
            return ins.id < is_tex_def.size() && is_tex_def[ins.id] != 0u;
        default:
            return ins.type == ValueType::Void;
    }
}

void dce_pass(SnapFunction& fn) {
    const uint32_t max_id = compute_max_inst_id(fn);
    const size_t cap = static_cast<size_t>(max_id) + 1u;
    std::vector<uint8_t> is_tex_def(cap, 0u);
    std::vector<uint32_t> id_to_idx(cap, UINT32_MAX);
    std::vector<uint32_t> use_count(cap, 0u);
    for (size_t i = 0; i < fn.insts.size(); ++i) {
        const Inst& ins = fn.insts[i];
        id_to_idx[ins.id] = static_cast<uint32_t>(i);
        if (!ins.dead) {
            if (has_multi_def_lanes(ins)) {
                for (uint32_t lid : ins.vector_defs) {
                    if (lid != 0u) is_tex_def[lid] = 1u;
                }
                if (ins.vector_def4 != 0u) is_tex_def[ins.vector_def4] = 1u;
            }
            for (uint32_t op_id : ins.operands) {
                ++use_count[op_id];
            }
        }
    }
    auto drop_operands = [&](const Inst& ins) {
        for (uint32_t op_id : ins.operands) {
            if (use_count[op_id] > 0u) --use_count[op_id];
        }
    };
    for (int iter = 0; iter < 64; ++iter) {
        bool changed = false;
        // Walk backwards so arbitrarily deep acyclic dead chains collapse in a single pass
        // (eliminating zero-live-range dead ALU instructions that would otherwise alias live
        // registers and cause Cat2/Cat3 -> Cat1 WAW races on Adreno 750).
        for (size_t i = fn.insts.size(); i-- > 0u;) {
            Inst& ins = fn.insts[i];
            if (ins.dead) continue;
            if (ins.op == Op::ColorFetch) {
                bool any_lane_used = false;
                for (uint32_t lid : ins.vector_defs) {
                    if (lid != 0u && use_count[lid] > 0u) {
                        any_lane_used = true;
                        break;
                    }
                }
                if (!any_lane_used) {
                    ins.dead = true;
                    drop_operands(ins);
                    for (uint32_t lid : ins.vector_defs) {
                        if (lid != 0u) {
                            const uint32_t idx = id_to_idx[lid];
                            if (idx != UINT32_MAX && !fn.insts[idx].dead) {
                                fn.insts[idx].dead = true;
                                drop_operands(fn.insts[idx]);
                            }
                        }
                    }
                    changed = true;
                }
                continue;
            }
            if (has_side_effect(ins, fn.stage, is_tex_def)) continue;
            const uint32_t def_id =
                (ins.op == Op::Mov && ins.aux_id != 0u) ? ins.aux_id : ins.id;
            if (use_count[def_id] == 0u) {
                ins.dead = true;
                drop_operands(ins);
                changed = true;
            }
        }
        if (!changed) break;
    }
}

bool is_sched_barrier(const Inst& ins) noexcept {
    if (ins.op == Op::Mov && ins.aux_id != 0u) return true; // PHI write
    switch (ins.op) {
        case Op::Label:
        case Op::Branch:
        case Op::CondBranch:
        case Op::Return:
        case Op::StageInput:
        case Op::StageOutput:
        case Op::SysValue:
        case Op::StoreGlobal:
        case Op::StoreLocal:
        case Op::ColorStore:
        case Op::ImageStore2D:
        case Op::ImageStoreEx:
        case Op::ImageblockRead:
        case Op::ImageblockWrite:
        case Op::AtomicGlobal:
        case Op::AtomicLocal:
        case Op::AtomicImage:
        case Op::MemFence:
        case Op::QuadOp:
        case Op::SimdOp:
        case Op::InterpVarying:
        case Op::RayIntersect:
        case Op::RogLock:
        case Op::RogUnlock:
        case Op::Barrier:
        case Op::Discard:
        case Op::DerivX:
        case Op::DerivY:
        case Op::ColorFetch:
            return true;
        default:
            return false;
    }
}

uint32_t snapir_op_latency(Op op) noexcept {
    switch (op) {
        case Op::TexSample2D:
        case Op::TexSample2DLod:
        case Op::TexSample3D:
        case Op::TexSample3DLod:
        case Op::TexFetch2D:
        case Op::TexSize2D:
        case Op::TexInfo2D:
        case Op::ImageLoad2D:
        case Op::TexGather:
        case Op::TexSampleEx:
        case Op::TexFetchEx:
        case Op::TexQueryEx:
        case Op::ImageLoadEx:
            return 16u;
        case Op::RayIntersect:
            return 24u;
        case Op::LoadGlobal:
        case Op::LoadLocal:
        case Op::QuadOp:
        case Op::SimdOp:
        case Op::AtomicImage:
            return 12u;
        case Op::FRcp:
        case Op::FRsq:
        case Op::FExp2:
        case Op::FLog2:
        case Op::FSqrt:
        case Op::FSin:
        case Op::FCos:
        case Op::FDiv:
            return 6u;
        case Op::ConstF16:
        case Op::ConstF32:
        case Op::ConstU32:
        case Op::Param:
        case Op::Mov:
        case Op::PtrAddImm:
            return 1u;
        default:
            return 3u;
    }
}

/// Pressure-aware intra-basic-block SSA list scheduler & Cat5 `sam` batcher.
/// Only reorders pure SSA instructions between side-effect/CFG/PHI barriers while keeping
/// texture ops atomically paired with their vector_defs Mov unpackers.
void schedule_snapir_pass(SnapFunction& fn) {
    static const bool sched_disabled = []() noexcept {
        const char* v = std::getenv("SNAPMETAL_NO_SCHED");
        return v && v[0] == '1';
    }();
    if (sched_disabled || fn.insts.size() < 8u) return;

    const uint32_t max_id = compute_max_inst_id(fn);
    const size_t id_cap = static_cast<size_t>(max_id) + 1u;
    std::vector<uint8_t> is_tex_unpack(id_cap, 0u);
    for (const Inst& ins : fn.insts) {
        if (!ins.dead && has_multi_def_lanes(ins)) {
            for (uint32_t lid : ins.vector_defs) {
                if (lid != 0u) is_tex_unpack[lid] = 1u;
            }
            if (ins.vector_def4 != 0u) is_tex_unpack[ins.vector_def4] = 1u;
        }
    }

    struct Node {
        uint32_t inst_indices[5]{};
        uint8_t inst_count = 0u;
        bool is_tex = false;
        bool is_sfu = false;
        bool feeds_async = false;
        bool is_const_or_param = false;
        uint32_t lat = 3u;
        uint32_t height = 0u;
        uint32_t rem_preds = 0u;
        uint32_t earliest_cyc = 0u;
        size_t orig_order = 0u;
        std::vector<uint32_t> succs;
        SmallOperands uses;
    };

    // Reusable per-region scratch tables (zero hash tables or per-node allocations).
    std::vector<uint32_t> def_to_node(id_cap, UINT32_MAX);
    std::vector<uint32_t> touched_defs;
    touched_defs.reserve(512u);
    std::vector<uint32_t> pred_mark;
    uint32_t mark_gen = 0u;

    auto schedule_region = [&](size_t reg_start, size_t reg_end) {
        if (reg_end <= reg_start + 3u) return;
        std::vector<Node> nodes;
        nodes.reserve(reg_end - reg_start);
        touched_defs.clear();
        struct DefResetGuard {
            std::vector<uint32_t>& d2n;
            std::vector<uint32_t>& td;
            ~DefResetGuard() {
                for (uint32_t d : td) d2n[d] = UINT32_MAX;
                td.clear();
            }
        } def_reset{def_to_node, touched_defs};

        std::vector<uint8_t> consumed(reg_end - reg_start, 0u);
        for (size_t i = reg_start; i < reg_end; ++i) {
            if (consumed[i - reg_start] || fn.insts[i].dead) continue;
            const Inst& ins = fn.insts[i];
            if (is_tex_unpack[ins.id]) {
                // Unpack Movs are bundled with their parent tex op; if orphaned, leave region alone.
                return;
            }
            const uint32_t nid = static_cast<uint32_t>(nodes.size());
            Node nd{};
            nd.orig_order = nid;
            nd.inst_indices[nd.inst_count++] = static_cast<uint32_t>(i);
            nd.lat = snapir_op_latency(ins.op);
            nd.is_tex = is_tex_vec4_op(ins.op);
            nd.is_sfu = is_cat4_efu_op(ins.op) || ins.op == Op::FDiv;
            nd.is_const_or_param = (ins.op == Op::ConstF16 || ins.op == Op::ConstF32 ||
                                    ins.op == Op::ConstU32 || ins.op == Op::Param);
            if (ins.id != 0u) {
                if (def_to_node[ins.id] == UINT32_MAX) touched_defs.push_back(ins.id);
                def_to_node[ins.id] = nid;
            }
            nd.uses = ins.operands;
            consumed[i - reg_start] = 1u;

            if (nd.is_tex) {
                uint32_t want_lids[4]{};
                uint32_t want_cnt = 0u;
                for (uint32_t lid : ins.vector_defs) {
                    if (lid != 0u) {
                        bool dup = false;
                        for (uint32_t w = 0u; w < want_cnt; ++w) {
                            if (want_lids[w] == lid) { dup = true; break; }
                        }
                        if (!dup) want_lids[want_cnt++] = lid;
                    }
                }
                for (size_t j = i + 1u; j < reg_end && want_cnt > 0u; ++j) {
                    if (consumed[j - reg_start] || fn.insts[j].dead) continue;
                    const uint32_t jid = fn.insts[j].id;
                    for (uint32_t w = 0u; w < want_cnt; ++w) {
                        if (want_lids[w] == jid) {
                            nd.inst_indices[nd.inst_count++] = static_cast<uint32_t>(j);
                            if (def_to_node[jid] == UINT32_MAX) touched_defs.push_back(jid);
                            def_to_node[jid] = nid;
                            consumed[j - reg_start] = 1u;
                            want_lids[w] = want_lids[--want_cnt];
                            break;
                        }
                    }
                }
                if (want_cnt > 0u) return; // Safety: tex unpack spans across barrier
            }

            nodes.push_back(std::move(nd));
        }

        if (nodes.size() < 4u || nodes.size() > 1536u) return;

        if (pred_mark.size() < nodes.size()) pred_mark.assign(nodes.size(), 0u);

        // Build intra-region SSA dependency DAG.
        std::vector<uint32_t> live_out_uses(nodes.size(), 0u);
        uint32_t region_tex_count = 0u;
        for (uint32_t u = 0u; u < nodes.size(); ++u) {
            if (nodes[u].is_tex) ++region_tex_count;
            if (++mark_gen == 0u) {
                std::fill(pred_mark.begin(), pred_mark.end(), 0u);
                mark_gen = 1u;
            }
            for (uint32_t op_id : nodes[u].uses) {
                const uint32_t pn = def_to_node[op_id];
                if (pn != UINT32_MAX && pn != u && pred_mark[pn] != mark_gen) {
                    pred_mark[pn] = mark_gen;
                    nodes[pn].succs.push_back(u);
                    if (nodes[u].is_tex || nodes[u].is_sfu) {
                        nodes[pn].feeds_async = true;
                    }
                    ++nodes[u].rem_preds;
                }
            }
        }
        // Compute critical-path heights bottom-up.
        for (size_t i = nodes.size(); i-- > 0u;) {
            uint32_t max_h = 0u;
            for (uint32_t s : nodes[i].succs) {
                max_h = std::max(max_h, nodes[s].height);
            }
            nodes[i].height = nodes[i].lat + max_h;
            live_out_uses[i] = static_cast<uint32_t>(nodes[i].succs.size());
        }

        std::vector<uint32_t> ready;
        ready.reserve(nodes.size());
        for (uint32_t i = 0u; i < nodes.size(); ++i) {
            if (nodes[i].rem_preds == 0u) ready.push_back(i);
        }

        std::vector<uint32_t> order;
        order.reserve(nodes.size());
        std::vector<uint32_t> rem_succ_uses = live_out_uses;
        uint32_t cur_cyc = 0u;
        uint32_t inflight_tex = 0u;
        uint32_t inflight_sfu = 0u;
        std::vector<uint32_t> active_tex_nodes;
        std::vector<uint32_t> active_sfu_nodes;
        const uint32_t max_inflight_tex =
            (region_tex_count >= 6u && nodes.size() <= 420u) ? 8u
            : ((fn.insts.size() > 120u) ? 3u : 4u);

        while (!ready.empty()) {
            // Retire inflight tex/sfu nodes whose consumers have all been scheduled.
            active_tex_nodes.erase(
                std::remove_if(active_tex_nodes.begin(), active_tex_nodes.end(),
                               [&](uint32_t tn) { return rem_succ_uses[tn] == 0u; }),
                active_tex_nodes.end());
            inflight_tex = static_cast<uint32_t>(active_tex_nodes.size());
            active_sfu_nodes.erase(
                std::remove_if(active_sfu_nodes.begin(), active_sfu_nodes.end(),
                               [&](uint32_t sn) { return rem_succ_uses[sn] == 0u; }),
                active_sfu_nodes.end());
            inflight_sfu = static_cast<uint32_t>(active_sfu_nodes.size());

            size_t best_pos = 0u;
            int64_t best_score = INT64_MIN;
            for (size_t k = 0u; k < ready.size(); ++k) {
                const uint32_t nid = ready[k];
                const Node& nd = nodes[nid];
                int64_t score = 0;
                // Keep constants/params cheap and close to consumers unless needed immediately.
                if (nd.is_const_or_param) {
                    score -= 40;
                }
                // Strongly prefer instructions whose inputs are already ready (hide ALU/EFU/TEX latency!).
                if (nd.earliest_cyc <= cur_cyc) {
                    score += 200;
                } else {
                    score -= static_cast<int64_t>(nd.earliest_cyc - cur_cyc) * 25;
                }
                // Batch concurrent texture ops to collapse (sy) stalls without blowing RA or THREAD128.
                if (nd.is_tex) {
                    score += (inflight_tex < max_inflight_tex) ? 210 : -120;
                }
                // Batch concurrent Cat4 SFU ops (rcp/rsq/sqrt/exp2/log2) to collapse (ss) stalls!
                if (nd.is_sfu) {
                    score += (inflight_sfu < 4u) ? 140 : -80;
                }
                // Lift Cat1/Cat2 feeders of async Cat4/Cat5 ops early to hide 6-cycle ALU->SFU/TEX latency!
                if (nd.feeds_async && !nd.is_const_or_param) {
                    score += 35;
                }
                // Reward instructions that kill last uses of active nodes (reduces live register pressure!),
                // but avoid pulling tex consumers ahead while still building a blur texture batch.
                const int64_t tex_kill_bonus = (inflight_tex < max_inflight_tex && region_tex_count >= 6u) ? 25 : 90;
                for (uint32_t op_id : nd.uses) {
                    const uint32_t pn = def_to_node[op_id];
                    if (pn != UINT32_MAX && rem_succ_uses[pn] == 1u) {
                        score += nodes[pn].is_tex ? tex_kill_bonus : (nodes[pn].is_sfu ? 55 : 35);
                    }
                }
                // Break ties by critical path height, then original order.
                score += static_cast<int64_t>(nd.height) * 4;
                score -= static_cast<int64_t>(nd.orig_order) / 32;
                if (score > best_score) {
                    best_score = score;
                    best_pos = k;
                }
            }

            const uint32_t pick = ready[best_pos];
            ready.erase(ready.begin() + static_cast<ptrdiff_t>(best_pos));
            order.push_back(pick);
            const Node& pnd = nodes[pick];
            cur_cyc = std::max(cur_cyc, pnd.earliest_cyc) + (pnd.is_const_or_param ? 0u : 1u);
            if (pnd.is_tex) active_tex_nodes.push_back(pick);
            if (pnd.is_sfu) active_sfu_nodes.push_back(pick);

            if (++mark_gen == 0u) {
                std::fill(pred_mark.begin(), pred_mark.end(), 0u);
                mark_gen = 1u;
            }
            for (uint32_t op_id : pnd.uses) {
                const uint32_t pn = def_to_node[op_id];
                if (pn != UINT32_MAX && pred_mark[pn] != mark_gen) {
                    pred_mark[pn] = mark_gen;
                    if (rem_succ_uses[pn] > 0u) --rem_succ_uses[pn];
                }
            }
            for (uint32_t s : pnd.succs) {
                nodes[s].earliest_cyc = std::max(nodes[s].earliest_cyc, cur_cyc + pnd.lat);
                if (--nodes[s].rem_preds == 0u) {
                    ready.push_back(s);
                }
            }
        }

        if (order.size() != nodes.size()) return; // Safety fallback if unexpected cycle

        std::vector<Inst> reordered;
        reordered.reserve(reg_end - reg_start);
        for (uint32_t nid : order) {
            for (uint8_t c = 0u; c < nodes[nid].inst_count; ++c) {
                reordered.push_back(std::move(fn.insts[nodes[nid].inst_indices[c]]));
            }
        }
        // Append any dead instructions from the region so slice length stays identical.
        for (size_t i = reg_start; i < reg_end; ++i) {
            if (!consumed[i - reg_start]) {
                reordered.push_back(std::move(fn.insts[i]));
            }
        }
        for (size_t k = 0u; k < reordered.size(); ++k) {
            fn.insts[reg_start + k] = std::move(reordered[k]);
        }
    };

    size_t reg_start = 0u;
    for (size_t i = 0u; i < fn.insts.size(); ++i) {
        if (!fn.insts[i].dead && is_sched_barrier(fn.insts[i])) {
            schedule_region(reg_start, i);
            reg_start = i + 1u;
        }
    }
    schedule_region(reg_start, fn.insts.size());
}

uint8_t encode_cat1_type(ValueType t) noexcept {
    switch (t) {
        case ValueType::F16: return static_cast<uint8_t>(ir3::DataType::F16);
        case ValueType::F32: return static_cast<uint8_t>(ir3::DataType::F32);
        case ValueType::I16: return static_cast<uint8_t>(ir3::DataType::S16);
        case ValueType::U16: return static_cast<uint8_t>(ir3::DataType::U16);
        case ValueType::I32: return static_cast<uint8_t>(ir3::DataType::S32);
        case ValueType::U32:
        case ValueType::Ptr64:
        case ValueType::Void: return static_cast<uint8_t>(ir3::DataType::U32);
    }
    return static_cast<uint8_t>(ir3::DataType::U32);
}

ir3::DataType to_ir3_type(ValueType t) noexcept {
    return static_cast<ir3::DataType>(encode_cat1_type(t));
}

struct BranchPatch {
    size_t insn_idx = 0;
    uint32_t target_label = 0;
    bool is_cond = false;
    uint8_t pred_comp = 0;
    bool inv = false;
};

struct RegMask {
    uint64_t w[6]{};

    [[nodiscard]] bool test_bit(size_t s) const noexcept {
        return s < 384u && ((w[s >> 6u] >> (s & 63u)) & 1ull) != 0ull;
    }

    [[nodiscard]] bool test_range(uint32_t start, uint32_t len) const noexcept {
        const uint32_t word = start >> 6u;
        const uint32_t shift = start & 63u;
        const uint64_t pat = (len == 64u) ? ~0ull : ((1ull << len) - 1ull);
        return (w[word] & (pat << shift)) != 0ull;
    }

    void set_range(uint32_t start, uint32_t len) noexcept {
        const uint32_t word = start >> 6u;
        const uint32_t shift = start & 63u;
        const uint64_t pat = (len == 64u) ? ~0ull : ((1ull << len) - 1ull);
        w[word] |= (pat << shift);
    }

    void or_with(const RegMask& o) noexcept {
        for (int i = 0; i < 6; ++i) w[i] |= o.w[i];
    }

    [[nodiscard]] bool or_changed(const RegMask& o) noexcept {
        bool ch = false;
        for (int i = 0; i < 6; ++i) {
            const uint64_t nw = w[i] | o.w[i];
            if (nw != w[i]) {
                w[i] = nw;
                ch = true;
            }
        }
        return ch;
    }

    [[nodiscard]] bool intersects(const RegMask& o) const noexcept {
        for (int i = 0; i < 6; ++i) {
            if ((w[i] & o.w[i]) != 0ull) return true;
        }
        return false;
    }

    [[nodiscard]] bool empty() const noexcept {
        for (int i = 0; i < 6; ++i) {
            if (w[i] != 0ull) return false;
        }
        return true;
    }

    [[nodiscard]] RegMask combined(const RegMask& o) const noexcept {
        RegMask out = *this;
        out.or_with(o);
        return out;
    }
};

enum class VarClass : uint8_t {
    HalfScalar = 0,
    FullScalar = 1,
    FullPtr64 = 2,
    HalfVec4 = 3,
    FullVec4 = 4,
};

uint32_t var_class_priority(VarClass vc) noexcept {
    // Under MERGEDREGS=1, half regs (hr0..hr47) are strictly constrained to r0..r23,
    // while full regs can use all of r0..r47. Always color Half classes before Full
    // classes so high-pressure shaders (e.g. RenderBox uber_fragment) never starve hr!
    switch (vc) {
        case VarClass::HalfVec4: return 4u;
        case VarClass::HalfScalar: return 3u;
        case VarClass::FullVec4: return 2u;
        case VarClass::FullPtr64: return 1u;
        case VarClass::FullScalar: return 0u;
    }
    return 0u;
}

RegMask mask_for_reg(ir3::Reg r) noexcept {
    RegMask m{};
    if (r.is_p0()) return m;
    if (r.is_half()) {
        if (r.num < 48u) m.set_range(static_cast<uint32_t>(r.num) * 4u + (r.comp & 0x3u), 1u);
    } else if (r.num < 48u) {
        m.set_range(static_cast<uint32_t>(r.num) * 8u + static_cast<uint32_t>(r.comp & 0x3u) * 2u, 2u);
    }
    return m;
}

RegMask mask_for_ptr(ir3::Reg lo, ir3::Reg hi) noexcept {
    RegMask m = mask_for_reg(lo);
    m.or_with(mask_for_reg(hi));
    return m;
}

RegMask mask_for_vec4(ir3::Reg base) noexcept {
    RegMask m{};
    if (base.is_p0()) return m;
    if (base.is_half()) {
        if (base.num < 48u) m.set_range(static_cast<uint32_t>(base.num) * 4u, 4u);
    } else if (base.num < 48u) {
        m.set_range(static_cast<uint32_t>(base.num) * 8u, 8u);
    }
    return m;
}

std::optional<ir3::Reg> find_half_scalar(const RegMask& busy) noexcept {
    for (uint32_t s = 0u; s < 192u; ++s) {
        if (!busy.test_range(s, 1u)) {
            return ir3::make_half_reg(static_cast<uint8_t>(s >> 2u),
                                      static_cast<uint8_t>(s & 0x3u));
        }
    }
    return std::nullopt;
}

std::optional<ir3::Reg> find_half_vec4(const RegMask& busy) noexcept {
    for (uint32_t hv = 0u; hv < 48u; ++hv) {
        if (!busy.test_range(hv * 4u, 4u)) {
            return ir3::make_half_reg(static_cast<uint8_t>(hv), 0u);
        }
    }
    return std::nullopt;
}

std::optional<ir3::Reg> find_full_scalar(const RegMask& busy, bool prefer_high) noexcept {
    if (prefer_high) {
        // 1. Prefer r12..r23 (stays above low hr regs while keeping footprint <= 24 for THREAD128).
        for (uint32_t f = 48u; f < 96u; ++f) {
            if (!busy.test_range(f * 2u, 2u)) {
                return ir3::make_full_reg(static_cast<uint8_t>(f >> 2u),
                                          static_cast<uint8_t>(f & 0x3u));
            }
        }
        // 2. Pack downward into unused r11..r0 BEFORE spilling to r24..r47 (preserves THREAD128!).
        for (int f = 47; f >= 0; --f) {
            const uint32_t uf = static_cast<uint32_t>(f);
            if (!busy.test_range(uf * 2u, 2u)) {
                return ir3::make_full_reg(static_cast<uint8_t>(uf >> 2u),
                                          static_cast<uint8_t>(uf & 0x3u));
            }
        }
        // 3. Only spill into r24..r47 (THREAD64) when all of r0..r23 are occupied.
        for (uint32_t f = 96u; f < 192u; ++f) {
            if (!busy.test_range(f * 2u, 2u)) {
                return ir3::make_full_reg(static_cast<uint8_t>(f >> 2u),
                                          static_cast<uint8_t>(f & 0x3u));
            }
        }
    } else {
        for (uint32_t f = 0u; f < 192u; ++f) {
            if (!busy.test_range(f * 2u, 2u)) {
                return ir3::make_full_reg(static_cast<uint8_t>(f >> 2u),
                                          static_cast<uint8_t>(f & 0x3u));
            }
        }
    }
    return std::nullopt;
}

std::optional<std::pair<ir3::Reg, ir3::Reg>> find_full_vec2_in_cap(const RegMask& busy,
                                                                   bool prefer_high,
                                                                   uint32_t cap_vec4) noexcept {
    const uint32_t q_cap = std::min<uint32_t>(96u, cap_vec4 * 2u);
    auto make_pair = [](uint32_t q) -> std::pair<ir3::Reg, ir3::Reg> {
        const uint8_t p = static_cast<uint8_t>(q >> 1u);
        const uint8_t c0 = static_cast<uint8_t>((q & 1u) * 2u);
        return {ir3::make_full_reg(p, c0), ir3::make_full_reg(p, static_cast<uint8_t>(c0 + 1u))};
    };
    if (prefer_high) {
        const uint32_t hi_end = std::min<uint32_t>(48u, q_cap);
        for (uint32_t q = 24u; q < hi_end; ++q) {
            if (!busy.test_range(q * 4u, 4u)) return make_pair(q);
        }
        const int lo_start = static_cast<int>(std::min<uint32_t>(24u, q_cap)) - 1;
        for (int q = lo_start; q >= 0; --q) {
            const uint32_t uq = static_cast<uint32_t>(q);
            if (!busy.test_range(uq * 4u, 4u)) return make_pair(uq);
        }
        for (uint32_t q = 48u; q < q_cap; ++q) {
            if (!busy.test_range(q * 4u, 4u)) return make_pair(q);
        }
    } else {
        for (uint32_t q = 0u; q < q_cap; ++q) {
            if (!busy.test_range(q * 4u, 4u)) return make_pair(q);
        }
    }
    return std::nullopt;
}

std::optional<std::pair<ir3::Reg, ir3::Reg>> find_full_vec2(const RegMask& busy,
                                                            bool prefer_high) noexcept {
    return find_full_vec2_in_cap(busy, prefer_high, 48u);
}

std::optional<ir3::Reg> find_full_vec4(const RegMask& busy, bool prefer_high) noexcept {
    if (prefer_high) {
        for (uint32_t p = 12u; p < 24u; ++p) {
            if (!busy.test_range(p * 8u, 8u)) return ir3::make_full_reg(static_cast<uint8_t>(p), 0u);
        }
        for (int p = 11; p >= 0; --p) {
            const uint32_t up = static_cast<uint32_t>(p);
            if (!busy.test_range(up * 8u, 8u)) {
                return ir3::make_full_reg(static_cast<uint8_t>(up), 0u);
            }
        }
        for (uint32_t p = 24u; p < 48u; ++p) {
            if (!busy.test_range(p * 8u, 8u)) return ir3::make_full_reg(static_cast<uint8_t>(p), 0u);
        }
    } else {
        for (uint32_t p = 0u; p < 48u; ++p) {
            if (!busy.test_range(p * 8u, 8u)) return ir3::make_full_reg(static_cast<uint8_t>(p), 0u);
        }
    }
    return std::nullopt;
}

struct SyncInsnMeta {
    RegMask dsts{};
    RegMask srcs{};
    RegMask dsts_half{};
    RegMask dsts_full{};
    RegMask srcs_half{};
    RegMask srcs_full{};
    uint64_t shared_dsts = 0ull; // 64 half-width slots for merged shared GPRs r48..r55 (0xc0..0xdf)
    uint64_t shared_srcs = 0ull;
    bool can_carry_ss = true;
    bool is_sy_prod = false;
    bool is_ss_prod = false;
    bool is_war_ss = false;
    bool is_war_sy = false;
    bool is_war_sy_or_ss = false;
    bool is_store = false;
    bool is_end = false;
    bool is_jump = false;
    bool is_br = false;
    int32_t branch_rel = 0;
};

void add_phys_reg_slots_typed(RegMask& all,
                              RegMask& half_m,
                              RegMask& full_m,
                              uint64_t& shared_m,
                              uint8_t enc_id,
                              bool is_half,
                              uint32_t count = 1u) noexcept {
    if (enc_id >= 192u && enc_id < 224u) {
        for (uint32_t c = 0u; c < count; ++c) {
            const uint32_t id = static_cast<uint32_t>(enc_id) + c;
            if (id >= 224u) break;
            const uint32_t s_off = id - 192u; // (num - 48) * 4 + comp
            if (is_half) {
                shared_m |= (1ull << s_off);
            } else {
                shared_m |= (3ull << (s_off * 2u));
            }
        }
        return;
    }
    if (enc_id >= 192u) return;
    RegMask& typed = is_half ? half_m : full_m;
    for (uint32_t c = 0u; c < count; ++c) {
        const uint32_t id = static_cast<uint32_t>(enc_id) + c;
        if (id >= 192u) break;
        if (is_half) {
            all.set_range(id, 1u);
            typed.set_range(id, 1u);
        } else {
            all.set_range(id * 2u, 2u);
            typed.set_range(id * 2u, 2u);
        }
    }
}

SyncInsnMeta decode_sync_meta(ir3::Insn w) noexcept {
    SyncInsnMeta m{};
    auto add_dst = [&](uint8_t enc, bool half, uint32_t cnt = 1u) noexcept {
        add_phys_reg_slots_typed(m.dsts, m.dsts_half, m.dsts_full, m.shared_dsts, enc, half, cnt);
    };
    auto add_src = [&](uint8_t enc, bool half, uint32_t cnt = 1u) noexcept {
        add_phys_reg_slots_typed(m.srcs, m.srcs_half, m.srcs_full, m.shared_srcs, enc, half, cnt);
    };
    const ir3::Category cat = ir3::decode_category(w);
    switch (cat) {
        case ir3::Category::Cat0: {
            m.can_carry_ss = true;
            const uint32_t opc = static_cast<uint32_t>((w >> 55u) & 0xfu);
            const bool hi = ((w >> 49u) & 1ull) != 0ull;
            if (!hi && opc == 0x6u) {
                m.is_end = true;
            } else if (!hi && opc == 0x2u) {
                m.is_jump = true;
                m.branch_rel = static_cast<int32_t>(static_cast<uint32_t>(w & 0xffffffffull));
            } else if ((!hi && opc == 0x1u) || (hi && (opc == 0x4u || opc == 0x5u))) {
                // br / bany / ball / getlast.w8 / getone
                m.is_br = true;
                m.branch_rel = static_cast<int32_t>(static_cast<uint32_t>(w & 0xffffffffull));
            }
            break;
        }
        case ir3::Category::Cat1: {
            m.can_carry_ss = true;
            const uint32_t opc = static_cast<uint32_t>((w >> 57u) & 0x3u);
            const uint32_t form = static_cast<uint32_t>((w >> 53u) & 0x3u);
            const uint32_t src_dt = static_cast<uint32_t>((w >> 50u) & 0x7u);
            const uint32_t dst_dt = static_cast<uint32_t>((w >> 46u) & 0x7u);
            const uint8_t dst_id = static_cast<uint8_t>((w >> 32u) & 0xffu);
            if (opc == 3u) {
                // movmsk.w{32,64,96,128} shared_dst
                const uint32_t cnt = static_cast<uint32_t>((w >> 40u) & 0x3u) + 1u;
                add_dst(dst_id, false, cnt);
                m.is_ss_prod = true;
            } else {
                add_dst(dst_id, (dst_dt & 1u) == 0u, 1u);
                if (m.shared_dsts != 0u) {
                    // All shared register file writes (r48..r55) are (ss) producers on A750.
                    m.is_ss_prod = true;
                }
                if (form == 0u) {
                    const uint8_t src_id = static_cast<uint8_t>(w & 0xffu);
                    add_src(src_id, (src_dt & 1u) == 0u, 1u);
                    if (((w >> 31u) & 1ull) != 0ull) {
                        // movs (imm or a0)
                        m.is_ss_prod = true;
                        m.is_war_ss = true;
                    }
                }
            }
            break;
        }
        case ir3::Category::Cat2: {
            m.can_carry_ss = true;
            const uint8_t opc = static_cast<uint8_t>((w >> 53u) & 0x3fu);
            const bool full_src = ((w >> 52u) & 1ull) != 0ull;
            const bool dst_conv = ((w >> 46u) & 1ull) != 0ull;
            const bool dst_half = (full_src == dst_conv);
            const uint8_t dst_id = static_cast<uint8_t>((w >> 32u) & 0xffu);
            add_dst(dst_id, dst_half, 1u);
            const uint16_t s1 = static_cast<uint16_t>(w & 0xffffu);
            const uint16_t s2 = static_cast<uint16_t>((w >> 16u) & 0xffffu);
            if (((s1 >> 11u) & 0x7u) == 0u) {
                add_src(static_cast<uint8_t>(s1 & 0xffu), !full_src, 1u);
            }
            const bool one_src = (opc == 0x04u || opc == 0x06u || opc == 0x09u || opc == 0x0au ||
                                  opc == 0x0bu || opc == 0x0cu || opc == 0x0du || opc == 0x1au ||
                                  opc == 0x1eu || opc == 0x33u || opc == 0x34u || opc == 0x35u ||
                                  opc == 0x3cu || opc == 0x3du);
            if (!one_src && ((s2 >> 11u) & 0x7u) == 0u) {
                const uint32_t cnt =
                    (opc == static_cast<uint8_t>(ir3::Cat2Op::BaryF)) ? 2u : 1u;
                add_src(static_cast<uint8_t>(s2 & 0xffu), !full_src, cnt);
            }
            break;
        }
        case ir3::Category::Cat3: {
            m.can_carry_ss = true;
            const uint8_t opc = static_cast<uint8_t>((w >> 55u) & 0xfu);
            const bool src_full =
                (opc == static_cast<uint8_t>(ir3::Cat3Op::MadshM16) ||
                 opc == static_cast<uint8_t>(ir3::Cat3Op::MadU24) ||
                 opc == static_cast<uint8_t>(ir3::Cat3Op::MadS24) ||
                 opc == static_cast<uint8_t>(ir3::Cat3Op::MadF32) ||
                 opc == static_cast<uint8_t>(ir3::Cat3Op::SelB32) ||
                 opc == static_cast<uint8_t>(ir3::Cat3Op::SelS32) ||
                 opc == static_cast<uint8_t>(ir3::Cat3Op::SelF32));
            const bool dst_conv = ((w >> 46u) & 1ull) != 0ull;
            const bool dst_half = (src_full == dst_conv);
            add_dst(static_cast<uint8_t>((w >> 32u) & 0xffu), dst_half, 1u);
            if ((w & (1ull << 12u)) == 0ull) {
                add_src(static_cast<uint8_t>(w & 0xffu), !src_full, 1u);
            }
            add_src(static_cast<uint8_t>((w >> 47u) & 0xffu), !src_full, 1u);
            if (((w >> 16u) & (1ull << 12u)) == 0ull) {
                add_src(static_cast<uint8_t>((w >> 16u) & 0xffu), !src_full, 1u);
            }
            break;
        }
        case ir3::Category::Cat4: {
            m.can_carry_ss = true;
            m.is_ss_prod = true;
            m.is_war_ss = true;
            const bool full_src = ((w >> 52u) & 1ull) != 0ull;
            const bool dst_conv = ((w >> 46u) & 1ull) != 0ull;
            const bool dst_half = (full_src == dst_conv);
            add_dst(static_cast<uint8_t>((w >> 32u) & 0xffu), dst_half, 1u);
            const uint16_t s1 = static_cast<uint16_t>(w & 0xffffu);
            if (((s1 >> 11u) & 0x7u) == 0u) {
                add_src(static_cast<uint8_t>(s1 & 0xffu), !full_src, 1u);
            }
            break;
        }
        case ir3::Category::Cat5: {
            m.can_carry_ss = false;
            m.is_sy_prod = true;
            const uint32_t opc6 = static_cast<uint32_t>((w >> 53u) & 0x3fu);
            const uint32_t opc = static_cast<uint32_t>((w >> 54u) & 0x1fu);
            const uint32_t dst_dt = static_cast<uint32_t>((w >> 44u) & 0x7u);
            const bool dst_half = ((dst_dt & 1u) == 0u);
            const uint32_t wrmask = static_cast<uint32_t>((w >> 40u) & 0xfu);
            const uint8_t dst_id = static_cast<uint8_t>((w >> 32u) & 0xffu);
            for (uint32_t c = 0u; c < 4u; ++c) {
                if ((wrmask & (1u << c)) != 0u) {
                    add_dst(static_cast<uint8_t>(dst_id + c), dst_half, 1u);
                }
            }
            const bool uv_full = (w & 1ull) != 0ull;
            const uint8_t uv_id = static_cast<uint8_t>((w >> 1u) & 0xffu);
            if (opc6 == 0x3eu) {
                // brcst.active: preserves dst on lower cluster lanes, reads src1 & dst
                m.is_war_sy_or_ss = true;
                add_src(uv_id, !uv_full, 1u);
                add_src(dst_id, dst_half, 1u);
                break;
            }
            if (opc6 == 0x3fu) {
                // quad_shuffle.{brcst,horiz,vert,diag}
                m.is_war_sy_or_ss = true;
                add_src(uv_id, !uv_full, 1u);
                if (((w >> 19u) & 0x3ull) == 0ull) {
                    add_src(static_cast<uint8_t>((w >> 9u) & 0xffu), !uv_full, 1u);
                }
                break;
            }
            const bool is_3d_tex = ((w >> 48u) & 1ull) != 0ull;
            const bool is_array_tex = ((w >> 49u) & 1ull) != 0ull;
            const bool is_shadow_tex = ((w >> 50u) & 1ull) != 0ull;
            const bool is_bindless = ((w >> 51u) & 1ull) != 0ull;
            const bool has_offset = ((w >> 52u) & 1ull) != 0ull;
            uint32_t coord_regs = is_3d_tex ? 3u : 2u;
            if (opc == 0x00u && !is_3d_tex && !is_array_tex && ((w >> 18u) & 1ull) != 0ull) {
                coord_regs = 1u; // bit 18 = 1: plain non-array 1D isam.1d (normal 2D isam has bit 18 = 0)
            }
            if (is_array_tex) ++coord_regs;
            if (is_shadow_tex && opc != 0x00u) ++coord_regs;
            if (opc == 0x02u) ++coord_regs; // isamm sample_idx
            if (opc == 0x06u) coord_regs = is_3d_tex ? 10u : 8u; // samgq: 4 + ddx + ddy
            if (opc == 0x0au || opc == 0x0eu || opc == 0x0fu) {
                // getsize (0x0a), dsx (0x0e), dsy (0x0f): 1 scalar source register
                m.is_war_sy_or_ss = true;
                add_src(uv_id, !uv_full, 1u);
            } else if (opc == 0x05u || opc == 0x01u || opc == 0x04u) {
                // saml (0x05) / samb (0x04) / isaml (0x01)
                m.is_war_sy_or_ss = true;
                add_src(uv_id, !uv_full, coord_regs);
                const uint8_t src2_id = static_cast<uint8_t>((w >> 9u) & 0xffu);
                const uint32_t src2_cnt = has_offset ? (is_3d_tex ? 4u : 3u) : 1u;
                add_src(src2_id, !uv_full, src2_cnt);
            } else if (opc != 0x0du && opc != 0x0bu) {
                // sam / isam / isamm / samgq / getlod / gather4*
                m.is_war_sy_or_ss = true;
                add_src(uv_id, !uv_full, coord_regs);
                if (has_offset) {
                    const uint8_t src2_id = static_cast<uint8_t>((w >> 9u) & 0xffu);
                    add_src(src2_id, !uv_full, is_3d_tex ? 3u : 2u);
                }
            }
            if (is_bindless) {
                const uint32_t dmode = static_cast<uint32_t>((w >> 29u) & 0x7u);
                if (dmode == 1u || dmode == 2u || dmode == 3u || dmode == 5u) {
                    // Bindless Cat5 modes 1/2/3/5 read 2 consecutive GPRs (SRC3=tex_idx, SRC3+1=samp_idx).
                    m.is_war_sy_or_ss = true;
                    add_src(static_cast<uint8_t>((w >> 21u) & 0xffu), false, 2u);
                } else if (dmode < 6u) {
                    m.is_war_sy_or_ss = true;
                    add_src(static_cast<uint8_t>((w >> 21u) & 0xffu), false, 1u);
                }
            }
            break;
        }
        case ir3::Category::Cat6: {
            m.can_carry_ss = false;
            const uint32_t sub = static_cast<uint32_t>((w >> 52u) & 0x3u);
            const uint32_t opc = static_cast<uint32_t>((w >> 54u) & 0x1fu);
            if (opc == 0x1bu && sub == 2u) {
                // shfl.{xor,up,down,rup,rdown} — (ss) producer!
                m.is_ss_prod = true;
                m.is_war_ss = true;
                const uint32_t dt = static_cast<uint32_t>((w >> 49u) & 0x7u);
                const bool val_half = ((dt & 1u) == 0u);
                add_dst(static_cast<uint8_t>((w >> 32u) & 0xffu), val_half, 1u);
                add_src(static_cast<uint8_t>((w >> 1u) & 0xffu), val_half, 1u);
                if (((w >> 23u) & 1ull) == 0ull) {
                    add_src(static_cast<uint8_t>((w >> 24u) & 0xffu), false, 1u);
                }
            } else if (opc == 0x00u && sub == 2u && ((w >> 20u) & 0xfu) == 0xcu &&
                       ((w >> 14u) & 0x3fu) == 0x26u) {
                // getfiberid — (ss) producer!
                m.is_ss_prod = true;
                const uint32_t dt = static_cast<uint32_t>((w >> 49u) & 0x7u);
                const bool dst_half = ((dt & 1u) == 0u);
                add_dst(static_cast<uint8_t>((w >> 32u) & 0xffu), dst_half, 1u);
            } else if (opc == 0x00u && sub == 2u && ((w >> 20u) & 0xfu) == 0x6u &&
                       ((w >> 14u) & 0x3fu) == 0x0fu) {
                // resinfo.b — (ss) producer!
                m.is_ss_prod = true;
                m.is_war_ss = true;
                add_dst(static_cast<uint8_t>((w >> 32u) & 0xffu), false, 3u);
                if (((w >> 6u) & 0x3u) != 0u) {
                    add_src(static_cast<uint8_t>((w >> 41u) & 0xffu), false, 1u);
                }
            } else if (sub == 0u && opc == 0x0u) {
                // ldg.imm
                m.is_sy_prod = true;
                m.is_war_sy_or_ss = true;
                const uint32_t dt = static_cast<uint32_t>((w >> 49u) & 0x7u);
                const bool dst_half = ((dt & 1u) == 0u);
                const uint32_t dwords = std::max(1u, static_cast<uint32_t>((w >> 24u) & 0x7u));
                add_dst(static_cast<uint8_t>((w >> 32u) & 0xffu), dst_half, dwords);
                add_src(static_cast<uint8_t>((w >> 14u) & 0xffu), false, 2u);
            } else if (sub == 0u && (opc == 0x1u || opc == 0xau)) {
                // ldl.imm / ldlw.imm (local memory load) — (ss) producer & (ss) WAR on A750.
                m.is_ss_prod = true;
                m.is_war_ss = true;
                const uint32_t dt = static_cast<uint32_t>((w >> 49u) & 0x7u);
                const bool dst_half = ((dt & 1u) == 0u);
                const uint32_t elems = std::max(1u, static_cast<uint32_t>((w >> 24u) & 0xffu));
                add_dst(static_cast<uint8_t>((w >> 32u) & 0xffu), dst_half, elems);
                add_src(static_cast<uint8_t>((w >> 14u) & 0xffu), false, 1u);
            } else if (sub == 0u && (opc == 0x4u || opc == 0xbu)) {
                // stl.imm / stlw.imm (local memory store)
                m.is_store = true;
                m.is_war_ss = true;
                const uint32_t dt = static_cast<uint32_t>((w >> 49u) & 0x7u);
                const bool val_half = ((dt & 1u) == 0u);
                const uint32_t elems = std::max(1u, static_cast<uint32_t>((w >> 24u) & 0xffu));
                add_src(static_cast<uint8_t>((w >> 41u) & 0xffu), false, 1u);
                add_src(static_cast<uint8_t>((w >> 1u) & 0xffu), val_half, elems);
            } else if (sub == 0u && opc == 0x3u) {
                // stg.imm
                m.is_store = true;
                m.is_war_ss = true;
                const uint32_t dt = static_cast<uint32_t>((w >> 49u) & 0x7u);
                const bool val_half = ((dt & 1u) == 0u);
                const uint32_t dwords = std::max(1u, static_cast<uint32_t>((w >> 24u) & 0x7u));
                add_src(static_cast<uint8_t>((w >> 41u) & 0xffu), false, 2u);
                add_src(static_cast<uint8_t>((w >> 1u) & 0xffu), val_half, dwords);
            } else if (sub == 2u && ((w >> 20u) & 0x7u) == 0x6u) {
                // A6xx/A7xx ldib.b (0x06) / stib.b (0x1d)
                const uint32_t ibo_opc = static_cast<uint32_t>((w >> 14u) & 0x3fu);
                const uint32_t dt = static_cast<uint32_t>((w >> 49u) & 0x7u);
                const bool val_half = ((dt & 1u) == 0u);
                const uint32_t comps = static_cast<uint32_t>(((w >> 12u) & 0x3u) + 1u);
                const uint32_t dims = static_cast<uint32_t>(((w >> 9u) & 0x3u) + 1u);
                const bool uav_is_reg = (((w >> 6u) & 0x3u) != 0u);
                if (ibo_opc == 0x06u) {
                    m.is_sy_prod = true;
                    m.is_war_sy_or_ss = true;
                    add_dst(static_cast<uint8_t>((w >> 32u) & 0xffu), val_half, comps);
                    add_src(static_cast<uint8_t>((w >> 24u) & 0xffu), false, dims);
                    if (uav_is_reg) add_src(static_cast<uint8_t>((w >> 41u) & 0xffu), false, 1u);
                } else if (ibo_opc == 0x1du) {
                    m.is_store = true;
                    m.is_war_ss = true;
                    add_src(static_cast<uint8_t>((w >> 32u) & 0xffu), val_half, comps);
                    add_src(static_cast<uint8_t>((w >> 24u) & 0xffu), false, dims);
                    if (uav_is_reg) add_src(static_cast<uint8_t>((w >> 41u) & 0xffu), false, 1u);
                }
            } else if (opc == 0x00u && sub == 3u && ((w >> 20u) & 0xfu) == 0x6u) {
                // A6xx/A7xx atomic.b.* (IBO/UAV image atomic) — (sy) producer!
                const uint32_t ibo_opc = static_cast<uint32_t>((w >> 14u) & 0x3fu);
                if (ibo_opc >= 0x10u && ibo_opc <= 0x1au) {
                    const uint32_t dt = static_cast<uint32_t>((w >> 49u) & 0x7u);
                    const bool is_u64 = (dt == 6u);
                    const bool is_cas = (ibo_opc == 0x15u);
                    const uint32_t dims = static_cast<uint32_t>(((w >> 9u) & 0x3u) + 1u);
                    const uint32_t tied_regs = is_u64 ? (is_cas ? 6u : 4u) : (is_cas ? 3u : 2u);
                    m.is_sy_prod = true;
                    m.is_store = true;
                    m.is_war_sy_or_ss = true;
                    add_dst(static_cast<uint8_t>((w >> 32u) & 0xffu), false, is_u64 ? 2u : 1u);
                    add_src(static_cast<uint8_t>((w >> 32u) & 0xffu), false, tied_regs);
                    add_src(static_cast<uint8_t>((w >> 24u) & 0xffu), false, dims);
                    if (((w >> 6u) & 0x3u) != 0u) {
                        add_src(static_cast<uint8_t>((w >> 41u) & 0xffu), false, 1u);
                    }
                }
            } else if (opc == 0x0eu && (w & 1ull) != 0ull) {
                // A750 native hardware ray-BVH intersection (`ray_intersection`, OPC=0x0e):
                // `(sy)` producer writing 5 consecutive full regs `DST..DST+4`, reading
                // `SRC1` (2 regs unless const), `SRC2` (1 reg), `SRC3` (8 regs), `SRC4` (1 reg)
                // with strict `(sy)` WAR hazard on all source registers!
                m.is_sy_prod = true;
                m.is_war_sy = true;
                const uint8_t rt_dst_id = static_cast<uint8_t>((w >> 32u) & 0xffu);
                add_dst(rt_dst_id, false, 5u);
                // Adreno 750 silicon requires dst[3] pre-zeroed before ray_intersection (packed child offsets).
                add_src(static_cast<uint8_t>(rt_dst_id + 3u), false, 1u);
                if (((w >> 13u) & 1ull) == 0ull) {
                    add_src(static_cast<uint8_t>((w >> 14u) & 0xffu), false, 2u);
                }
                add_src(static_cast<uint8_t>((w >> 1u) & 0xffu), false, 1u);
                add_src(static_cast<uint8_t>((w >> 24u) & 0xffu), false, 8u);
                add_src(static_cast<uint8_t>((w >> 41u) & 0xffu), false, 1u);
            } else if (opc >= 0x10u && opc <= 0x1au && ((w >> 53u) & 1ull) == 0ull && (w & 1ull) != 0ull) {
                // atomic.g.* (sub==1, (sy) producer) / atomic.*.l (sub==0, (ss) producer)
                const bool is_global = (sub == 1u);
                const uint32_t dt = static_cast<uint32_t>((w >> 49u) & 0x7u);
                const bool is_u64 = is_global && (dt == 6u);
                const bool is_cas = (opc == 0x15u);
                const uint32_t elem_regs = is_u64 ? 2u : 1u;
                m.is_store = true;
                if (is_global) {
                    m.is_sy_prod = true;
                    m.is_war_sy_or_ss = true;
                } else {
                    m.is_ss_prod = true;
                    m.is_war_ss = true;
                }
                add_dst(static_cast<uint8_t>((w >> 32u) & 0xffu), false, elem_regs);
                add_src(static_cast<uint8_t>((w >> 14u) & 0xffu), false, is_global ? 2u : 1u);
                add_src(static_cast<uint8_t>((w >> 24u) & 0xffu), false,
                        (is_cas ? 2u : 1u) * elem_regs);
            }
            break;
        }
        case ir3::Category::Cat7: {
            m.can_carry_ss = true;
            m.is_store = true;
            break;
        }
        default:
            break;
    }
    return m;
}

// Post-RA straight-line basic-block machine-IR scheduler for Adreno A750 (MERGEDREGS=1).
// Hoists UV-packing movs, constant-materialization movs, and f16<->f32 conversions ahead of
// Cat4/Cat5/ALU consumers to fill delay slots, batches independent Cat4 SFU and Cat5 texture ops,
// and folds remaining 1..3-cycle delays into Cat2/Cat3 inline NOP fields while preserving 100%
// CFG semantics and unified 384-slot RAW/WAW/WAR dependencies.
void schedule_ir3_basic_blocks(std::vector<ir3::Insn>& code, uint32_t* out_nop_cycles) {
    static const bool disabled = []() noexcept {
        const char* v = std::getenv("SNAPMETAL_DISABLE_IR3_POSTSCHED");
        return v && v[0] == '1';
    }();
    if (disabled) return;
    const size_t n = code.size();
    if (n < 4u) return;

    size_t main_start = 0u;
    for (size_t i = 0u; i < n; ++i) {
        const ir3::Insn w = code[i];
        if (ir3::decode_category(w) == ir3::Category::Cat0 &&
            ((w >> 49u) & 1ull) != 0ull && (((w >> 55u) & 0xfu) == 0x8u)) {
            main_start = i + 1u;
            break;
        }
    }
    if (main_start >= n) return;

    // Mark all branch/jump targets and (jp) join points as fixed block boundaries, and record
    // incoming branch/jump predecessors so target spans seed their scoreboard accurately even
    // when a predecessor block was too short (<2 ops) or non-schedulable to pad before the branch.
    std::vector<uint8_t> is_target(n + 1u, 0u);
    std::vector<std::vector<size_t>> incoming_br_preds(n + 1u);
    is_target[main_start] = 1u;
    for (size_t i = 0u; i < n; ++i) {
        const ir3::Insn w = code[i];
        if (((w >> 59u) & 1ull) != 0ull) is_target[i] = 1u;
        if (ir3::decode_category(w) == ir3::Category::Cat0) {
            const uint32_t opc = static_cast<uint32_t>((w >> 55u) & 0xfu);
            const bool hi = ((w >> 49u) & 1ull) != 0ull;
            const bool has_rel =
                (!hi && (opc == 0x1u || opc == 0x2u)) ||
                (hi && (opc == 0x4u || opc == 0x5u || opc == 0x7u));
            if (has_rel) {
                const int32_t rel = static_cast<int32_t>(static_cast<uint32_t>(w & 0xffffffffull));
                const int64_t tgt = static_cast<int64_t>(i) + rel;
                if (tgt >= 0 && tgt <= static_cast<int64_t>(n)) {
                    const size_t utgt = static_cast<size_t>(tgt);
                    is_target[utgt] = 1u;
                    if (!hi && (opc == 0x1u || opc == 0x2u)) {
                        incoming_br_preds[utgt].push_back(i);
                    }
                }
            }
        }
    }

    auto is_pure_nop = [](ir3::Insn w) noexcept -> bool {
        if (ir3::decode_category(w) != ir3::Category::Cat0) return false;
        if (((w >> 60u) & 1ull) != 0ull) return false; // (sy)
        if (((w >> 59u) & 1ull) != 0ull) return false; // (jp)
        if (((w >> 48u) & 1ull) != 0ull) return false; // (eq)
        if (((w >> 44u) & 1ull) != 0ull) return false; // (ss)
        const bool hi = ((w >> 49u) & 1ull) != 0ull;
        const uint32_t opc = static_cast<uint32_t>((w >> 55u) & 0xfu);
        return !hi && opc == 0x0u;
    };

    auto is_schedulable_op = [](ir3::Insn w) noexcept -> bool {
        if (((w >> 59u) & 1ull) != 0ull) return false; // (jp)
        const ir3::Category cat = ir3::decode_category(w);
        switch (cat) {
            case ir3::Category::Cat1: {
                const uint32_t opc = static_cast<uint32_t>((w >> 57u) & 0x3u);
                const uint32_t form = static_cast<uint32_t>((w >> 53u) & 0x3u);
                const uint8_t dst_id = static_cast<uint8_t>((w >> 32u) & 0xffu);
                const uint32_t rpt = static_cast<uint32_t>((w >> 40u) & 0x3u);
                if (opc != 0u || form == 3u || dst_id >= 192u || rpt != 0u) return false;
                if (form == 0u && (((w >> 31u) & 1ull) != 0ull || static_cast<uint8_t>(w & 0xffu) >= 192u)) {
                    return false;
                }
                return true;
            }
            case ir3::Category::Cat2: {
                const uint8_t opc = static_cast<uint8_t>((w >> 53u) & 0x3fu);
                const uint8_t dst_id = static_cast<uint8_t>((w >> 32u) & 0xffu);
                const uint32_t rpt = static_cast<uint32_t>((w >> 40u) & 0x3u);
                if (opc == static_cast<uint8_t>(ir3::Cat2Op::BaryF) || dst_id >= 192u || rpt != 0u) {
                    return false;
                }
                const uint16_t s1 = static_cast<uint16_t>(w & 0xffffu);
                const uint16_t s2 = static_cast<uint16_t>((w >> 16u) & 0xffffu);
                if (((s1 >> 11u) & 0x7u) == 0u && (s1 & 0xffu) >= 192u) return false;
                if (((s2 >> 11u) & 0x7u) == 0u && (s2 & 0xffu) >= 192u) return false;
                return true;
            }
            case ir3::Category::Cat3: {
                const uint8_t dst_id = static_cast<uint8_t>((w >> 32u) & 0xffu);
                const uint32_t rpt = static_cast<uint32_t>((w >> 40u) & 0x3u);
                if (dst_id >= 192u || rpt != 0u) return false;
                if ((w & (1ull << 12u)) == 0ull && (w & 0xffu) >= 192u) return false;
                if (((w >> 47u) & 0xffu) >= 192u) return false;
                if (((w >> 16u) & (1ull << 12u)) == 0ull && ((w >> 16u) & 0xffu) >= 192u) return false;
                return true;
            }
            case ir3::Category::Cat4: {
                const uint8_t dst_id = static_cast<uint8_t>((w >> 32u) & 0xffu);
                const uint32_t rpt = static_cast<uint32_t>((w >> 40u) & 0x3u);
                if (dst_id >= 192u || rpt != 0u) return false;
                const uint16_t s1 = static_cast<uint16_t>(w & 0xffffu);
                if (((s1 >> 11u) & 0x7u) == 0u && (s1 & 0xffu) >= 192u) return false;
                return true;
            }
            case ir3::Category::Cat5: {
                const uint32_t opc6 = static_cast<uint32_t>((w >> 53u) & 0x3fu);
                if (opc6 == 0x3eu || opc6 == 0x3fu) return false; // brcst.active / quad_shuffle
                if (((w >> 50u) & 0x7ull) != 0ull) return false;  // shadow / bindless / offset
                const uint32_t opc = static_cast<uint32_t>((w >> 54u) & 0x1fu);
                const uint8_t dst_id = static_cast<uint8_t>((w >> 32u) & 0xffu);
                if (dst_id >= 192u) return false;
                // Only reorder pure read-only bindful texture sample/fetch instructions (isam/isaml/sam/samb/saml;
                // exclude dsx/dsy/getsize/getinfo/gather4/samgq/wave ops).
                return (opc == 0x00u || opc == 0x01u || opc == 0x03u || opc == 0x04u || opc == 0x05u);
            }
            default:
                return false;
        }
    };

    auto strip_delay_and_sync = [](ir3::Insn w) noexcept -> ir3::Insn {
        const ir3::Category cat = ir3::decode_category(w);
        w &= ~(1ull << 60u); // clear (sy)
        if (cat != ir3::Category::Cat5) {
            w &= ~(1ull << 44u); // clear (ss)
        }
        if (cat == ir3::Category::Cat2 && ((w >> 40u) & 0x3ull) == 0ull) {
            w &= ~((1ull << 43u) | (1ull << 51u));
        } else if (cat == ir3::Category::Cat3 && ((w >> 40u) & 0x3ull) == 0ull) {
            w &= ~((1ull << 43u) | (1ull << 15u));
        }
        return w;
    };

    std::vector<size_t> old_to_new(n + 1u, 0u);
    std::vector<ir3::Insn> rebuilt;
    rebuilt.reserve(n);
    std::unordered_map<size_t, size_t> rebuilt_cat0_old_pc;

    for (size_t i = 0u; i < main_start; ++i) {
        old_to_new[i] = rebuilt.size();
        if (ir3::decode_category(code[i]) == ir3::Category::Cat0) {
            rebuilt_cat0_old_pc[rebuilt.size()] = i;
        }
        rebuilt.push_back(code[i]);
    }

    auto for_each_slot_in_mask = [](const RegMask& m, auto&& fn) {
        for (int wi = 0; wi < 6; ++wi) {
            uint64_t bits = m.w[wi];
            while (bits != 0ull) {
                const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                bits &= (bits - 1ull);
                fn(static_cast<size_t>(wi) * 64u + b);
            }
        }
    };

    // Hoist per-BB DAG scratch state outside the loop (avoids constructing/destroying 384 vectors per BB!).
    int32_t last_def[384];
    std::vector<uint32_t> readers_since_def[384];
    uint8_t slot_touched[384]{};
    std::vector<uint16_t> touched_slots;
    touched_slots.reserve(64u);
    for (int s = 0; s < 384; ++s) last_def[s] = -1;
    std::vector<ir3::Insn> ops;
    std::vector<SyncInsnMeta> metas;
    std::vector<ir3::Category> cats;
    std::vector<uint32_t> rem_preds;
    std::vector<uint8_t> feeds_async;
    std::vector<uint32_t> height;

    size_t idx = main_start;
    while (idx < n) {
        // Find maximal straight-line schedulable span [span_s, span_e).
        const size_t span_s = idx;
        size_t span_e = idx;
        size_t op_count = 0u;
        while (span_e < n) {
            if (span_e > span_s && is_target[span_e]) break;
            const ir3::Insn w = code[span_e];
            if (is_pure_nop(w)) {
                ++span_e;
            } else if (is_schedulable_op(w)) {
                ++op_count;
                ++span_e;
            } else {
                break;
            }
        }

        if (op_count < 2u || span_e == span_s) {
            old_to_new[idx] = rebuilt.size();
            if (ir3::decode_category(code[idx]) == ir3::Category::Cat0) {
                rebuilt_cat0_old_pc[rebuilt.size()] = idx;
            }
            rebuilt.push_back(code[idx]);
            ++idx;
            continue;
        }

        const size_t span_out_start = rebuilt.size();
        for (size_t p = span_s; p < span_e; ++p) {
            old_to_new[p] = span_out_start;
        }

        // Collect non-nop ops inside [span_s, span_e) and decode metadata.
        ops.clear();
        metas.clear();
        cats.clear();
        ops.reserve(op_count);
        metas.reserve(op_count);
        cats.reserve(op_count);
        for (size_t p = span_s; p < span_e; ++p) {
            if (is_pure_nop(code[p])) continue;
            const ir3::Insn clean = strip_delay_and_sync(code[p]);
            ops.push_back(clean);
            metas.push_back(decode_sync_meta(clean));
            cats.push_back(ir3::decode_category(clean));
        }

        const uint32_t K = static_cast<uint32_t>(ops.size());
        std::vector<std::vector<uint32_t>> succs(K);
        rem_preds.assign(K, 0u);
        feeds_async.assign(K, 0u);

        // Build exact unified 384-slot RAW / WAW / WAR dependency DAG (O(K * avg_slots), fast!).
        auto mark_slot = [&](size_t s) {
            if (!slot_touched[s]) {
                slot_touched[s] = 1u;
                touched_slots.push_back(static_cast<uint16_t>(s));
            }
        };

        auto add_edge = [&](uint32_t a, uint32_t b) {
            if (a >= b) return;
            auto& sv = succs[a];
            if (!sv.empty() && sv.back() == b) return;
            for (uint32_t x : sv) {
                if (x == b) return;
            }
            sv.push_back(b);
            ++rem_preds[b];
        };

        for (uint32_t u = 0u; u < K; ++u) {
            const bool u_async = (cats[u] == ir3::Category::Cat4 || cats[u] == ir3::Category::Cat5);
            // RAW edges: last writer -> u
            for_each_slot_in_mask(metas[u].srcs, [&](size_t s) {
                if (last_def[s] >= 0) {
                    const uint32_t d = static_cast<uint32_t>(last_def[s]);
                    add_edge(d, u);
                    if (u_async) feeds_async[d] = 1u;
                }
            });
            // WAW + WAR edges: last writer & all readers since last writer -> u
            for_each_slot_in_mask(metas[u].dsts, [&](size_t s) {
                if (last_def[s] >= 0) {
                    add_edge(static_cast<uint32_t>(last_def[s]), u);
                }
                for (uint32_t r : readers_since_def[s]) {
                    if (r != u) add_edge(r, u);
                }
            });
            // Update state: record reads first, then writes (for self-read-modify-write).
            for_each_slot_in_mask(metas[u].srcs, [&](size_t s) {
                mark_slot(s);
                readers_since_def[s].push_back(u);
            });
            for_each_slot_in_mask(metas[u].dsts, [&](size_t s) {
                mark_slot(s);
                last_def[s] = static_cast<int32_t>(u);
                readers_since_def[s].clear();
            });
        }
        for (uint16_t s : touched_slots) {
            last_def[s] = -1;
            readers_since_def[s].clear();
            slot_touched[s] = 0u;
        }
        touched_slots.clear();

        // Compute critical-path height backwards for scheduling tie-breaking.
        height.assign(K, 0u);
        for (int64_t u = static_cast<int64_t>(K) - 1; u >= 0; --u) {
            const uint32_t own =
                (cats[u] == ir3::Category::Cat5) ? 12u
                : ((cats[u] == ir3::Category::Cat4) ? 8u : 3u);
            uint32_t h = own;
            for (uint32_t v : succs[u]) {
                h = std::max(h, height[v] + own);
            }
            height[u] = h;
        }

        // Initialize scoreboard from fallthrough predecessor AND all incoming taken branch/jump
        // predecessors targeting span_s (or an immediately preceding (jp)nop). Track full vs half
        // writers separately (`last_wr_full` / `last_wr_half`) so merging multiple predecessor paths
        // preserves worst-case MERGEDREGS=1 6-cycle cross-width RAW latency.
        int32_t last_wr_full[384];
        int32_t last_wr_half[384];
        int32_t last_alu_wr[384];
        for (int s = 0; s < 384; ++s) {
            last_wr_full[s] = -100;
            last_wr_half[s] = -100;
            last_alu_wr[s] = -100;
        }
        int32_t cur_cyc = 100;
        {
            auto scan_pred_stream = [&](const std::vector<ir3::Insn>& stream,
                                        size_t end_idx,
                                        size_t min_idx,
                                        int32_t init_back_cyc,
                                        const RegMask& init_seen_wr) {
                if (cur_cyc - init_back_cyc >= 6) return;
                int32_t back_cyc = init_back_cyc;
                RegMask seen_wr = init_seen_wr;
                for (size_t back = 0u; back < 8u && end_idx > min_idx + back; ++back) {
                    const ir3::Insn pw = stream[end_idx - 1u - back];
                    const ir3::Category pcat = ir3::decode_category(pw);
                    if (pcat == ir3::Category::Cat0) {
                        const bool hi = ((pw >> 49u) & 1ull) != 0ull;
                        const uint32_t opc = static_cast<uint32_t>((pw >> 55u) & 0xfu);
                        if (!hi && opc == 0x0u) {
                            const int32_t rpt = static_cast<int32_t>((pw >> 40u) & 0x7u);
                            back_cyc -= (1 + rpt);
                            if (cur_cyc - back_cyc >= 6) break;
                            continue;
                        }
                        if (!hi && opc == 0x1u) {
                            // Conditional `br` can fall through to the immediately following insn.
                            back_cyc -= 1;
                            if (cur_cyc - back_cyc >= 6) break;
                            continue;
                        }
                        break;
                    }
                    int32_t nop_after = 0;
                    if (pcat == ir3::Category::Cat2 && ((pw >> 40u) & 0x3ull) == 0ull) {
                        nop_after = static_cast<int32_t>(((pw >> 43u) & 1ull) |
                                                         (((pw >> 51u) & 1ull) << 1u));
                    } else if (pcat == ir3::Category::Cat3 && ((pw >> 40u) & 0x3ull) == 0ull) {
                        nop_after = static_cast<int32_t>(((pw >> 43u) & 1ull) |
                                                         (((pw >> 15u) & 1ull) << 1u));
                    }
                    back_cyc -= (1 + nop_after);
                    if (cur_cyc - back_cyc >= 6) break;
                    const SyncInsnMeta pm = decode_sync_meta(pw);
                    const bool p_is_long_alu =
                        (pcat == ir3::Category::Cat2 || pcat == ir3::Category::Cat3);
                    const bool p_is_async = pm.is_sy_prod || pm.is_ss_prod;
                    if (!p_is_async) {
                        for_each_slot_in_mask(pm.dsts_half, [&](size_t s) {
                            if (!seen_wr.test_bit(s)) {
                                last_wr_half[s] = std::max(last_wr_half[s], back_cyc);
                                if (p_is_long_alu) {
                                    last_alu_wr[s] = std::max(last_alu_wr[s], back_cyc);
                                }
                            }
                        });
                        for_each_slot_in_mask(pm.dsts_full, [&](size_t s) {
                            if (!seen_wr.test_bit(s)) {
                                last_wr_full[s] = std::max(last_wr_full[s], back_cyc);
                                if (p_is_long_alu) {
                                    last_alu_wr[s] = std::max(last_alu_wr[s], back_cyc);
                                }
                            }
                        });
                    }
                    seen_wr.or_with(pm.dsts);
                }
            };

            // 1. Fallthrough predecessor path in `rebuilt`.
            scan_pred_stream(rebuilt, rebuilt.size(), main_start, cur_cyc, RegMask{});

            // 2. Incoming taken branches/jumps targeting `span_s` (or any preceding non-branching
            //    instruction such as `(jp)nop`, `(jp)mov`, `(jp)add`, or short span within 6 cycles).
            int32_t lead_cyc = 0;
            size_t probe_tgt = span_s;
            RegMask lead_shadowed{};
            for (int hop = 0; hop < 6 && lead_cyc < 6; ++hop) {
                for (size_t br_pc : incoming_br_preds[probe_tgt]) {
                    if (br_pc < span_s) {
                        scan_pred_stream(rebuilt, old_to_new[br_pc], main_start,
                                         cur_cyc - lead_cyc - 1, lead_shadowed);
                    } else if (br_pc >= span_e) {
                        scan_pred_stream(code, br_pc, main_start,
                                         cur_cyc - lead_cyc - 1, lead_shadowed);
                    }
                }
                if (probe_tgt <= main_start) break;
                size_t next_probe = probe_tgt - 1u;
                while (next_probe > main_start &&
                       old_to_new[next_probe - 1u] == old_to_new[next_probe]) {
                    --next_probe;
                }
                const size_t r_begin = old_to_new[next_probe];
                const size_t r_end = (probe_tgt == span_s) ? span_out_start : old_to_new[probe_tgt];
                bool can_fallthrough = true;
                for (size_t rk = r_end; rk > r_begin; --rk) {
                    const ir3::Insn prev_w = rebuilt[rk - 1u];
                    const ir3::Category prev_cat = ir3::decode_category(prev_w);
                    if (prev_cat == ir3::Category::Cat0) {
                        const bool phi = ((prev_w >> 49u) & 1ull) != 0ull;
                        const uint32_t popc = static_cast<uint32_t>((prev_w >> 55u) & 0xfu);
                        if (!phi && popc == 0x0u) {
                            lead_cyc += 1 + static_cast<int32_t>((prev_w >> 40u) & 0x7u);
                        } else if (!phi && popc == 0x1u) {
                            lead_cyc += 1;
                        } else {
                            can_fallthrough = false;
                            break;
                        }
                    } else {
                        int32_t pnop = 0;
                        if (prev_cat == ir3::Category::Cat2 && ((prev_w >> 40u) & 0x3ull) == 0ull) {
                            pnop = static_cast<int32_t>(((prev_w >> 43u) & 1ull) |
                                                        (((prev_w >> 51u) & 1ull) << 1u));
                        } else if (prev_cat == ir3::Category::Cat3 &&
                                   ((prev_w >> 40u) & 0x3ull) == 0ull) {
                            pnop = static_cast<int32_t>(((prev_w >> 43u) & 1ull) |
                                                        (((prev_w >> 15u) & 1ull) << 1u));
                        }
                        lead_cyc += 1 + pnop;
                        lead_shadowed.or_with(decode_sync_meta(prev_w).dsts);
                    }
                    if (lead_cyc >= 6) break;
                }
                if (!can_fallthrough) break;
                probe_tgt = next_probe;
            }
        }

        RegMask loc_sy{}, loc_ss{}, loc_war_ss{}, loc_war_sy{}, loc_war_sy_or_ss{};
        std::vector<uint32_t> ready;
        ready.reserve(K);
        for (uint32_t u = 0u; u < K; ++u) {
            if (rem_preds[u] == 0u) ready.push_back(u);
        }

        auto calc_deficit = [&](uint32_t u, bool* out_sy, bool* out_ss) noexcept -> uint32_t {
            const SyncInsnMeta& m = metas[u];
            const ir3::Category c = cats[u];
            const bool need_sy =
                loc_sy.intersects(m.srcs) || loc_sy.intersects(m.dsts) ||
                loc_war_sy.intersects(m.dsts) ||
                (!m.can_carry_ss && loc_war_sy_or_ss.intersects(m.dsts));
            const bool need_ss =
                loc_ss.intersects(m.srcs) || loc_ss.intersects(m.dsts) ||
                loc_war_ss.intersects(m.dsts) ||
                (m.can_carry_ss && !need_sy && loc_war_sy_or_ss.intersects(m.dsts));
            if (out_sy) *out_sy = need_sy;
            if (out_ss) *out_ss = need_ss;

            const bool is_456 =
                (c == ir3::Category::Cat4 || c == ir3::Category::Cat5 || c == ir3::Category::Cat6);
            const int32_t same_min = is_456 ? 6 : 3;
            int32_t deficit = 0;
            // Adreno A750 MERGEDREGS=1: same-width ALU RAW = 3 cycles; full<->half cross-width
            // ALU RAW = 6 cycles; Cat4/Cat5/Cat6 RAW = 6 cycles.
            for_each_slot_in_mask(m.srcs_half, [&](size_t s) {
                if (last_wr_half[s] > -100) {
                    const int32_t d = cur_cyc - last_wr_half[s];
                    if (d < same_min) deficit = std::max(deficit, same_min - d);
                }
                if (last_wr_full[s] > -100) {
                    const int32_t d = cur_cyc - last_wr_full[s];
                    if (d < 6) deficit = std::max(deficit, 6 - d);
                }
            });
            for_each_slot_in_mask(m.srcs_full, [&](size_t s) {
                if (last_wr_full[s] > -100) {
                    const int32_t d = cur_cyc - last_wr_full[s];
                    if (d < same_min) deficit = std::max(deficit, same_min - d);
                }
                if (last_wr_half[s] > -100) {
                    const int32_t d = cur_cyc - last_wr_half[s];
                    if (d < 6) deficit = std::max(deficit, 6 - d);
                }
            });
            if (c == ir3::Category::Cat1) {
                for_each_slot_in_mask(m.dsts, [&](size_t s) {
                    const int32_t d = cur_cyc - last_alu_wr[s];
                    if (d < 3) deficit = std::max(deficit, 3 - d);
                });
            } else if (c == ir3::Category::Cat2 || c == ir3::Category::Cat3) {
                for_each_slot_in_mask(m.dsts, [&](size_t s) {
                    const int32_t d = cur_cyc - last_alu_wr[s];
                    if (d < 2) deficit = std::max(deficit, 2 - d);
                });
            }
            return static_cast<uint32_t>(deficit);
        };

        auto emit_span_nops = [&](uint32_t cycles) {
            if (cycles > 0u && rebuilt.size() > span_out_start) {
                ir3::Insn& prev = rebuilt.back();
                const ir3::Category pcat = ir3::decode_category(prev);
                if ((pcat == ir3::Category::Cat2 || pcat == ir3::Category::Cat3) &&
                    ((prev >> 40u) & 0x3ull) == 0ull) {
                    const uint32_t hi_bit = (pcat == ir3::Category::Cat2) ? 51u : 15u;
                    const uint32_t cur_nop = static_cast<uint32_t>(
                        ((prev >> 43u) & 1ull) | (((prev >> hi_bit) & 1ull) << 1u));
                    if (cur_nop < 3u) {
                        const uint32_t take = std::min<uint32_t>(cycles, 3u - cur_nop);
                        const uint32_t new_nop = cur_nop + take;
                        prev &= ~((1ull << 43u) | (1ull << hi_bit));
                        if (new_nop & 1u) prev |= (1ull << 43u);
                        if (new_nop & 2u) prev |= (1ull << hi_bit);
                        cur_cyc += static_cast<int32_t>(take);
                        cycles -= take;
                    }
                }
            }
            while (cycles > 0u) {
                const uint32_t chunk = std::min<uint32_t>(cycles, 6u);
                rebuilt.push_back(
                    ir3::emit_nop(ir3::SyncFlags{.repeat = static_cast<uint8_t>(chunk - 1u)}));
                cur_cyc += static_cast<int32_t>(chunk);
                cycles -= chunk;
            }
        };

        while (!ready.empty()) {
            size_t best_pos = 0u;
            int64_t best_score = INT64_MIN;
            for (size_t k = 0u; k < ready.size(); ++k) {
                const uint32_t u = ready[k];
                bool need_sy = false, need_ss = false;
                const uint32_t def = calc_deficit(u, &need_sy, &need_ss);
                int64_t score = 0;
                if (def == 0u && !need_sy && !need_ss) {
                    score += 340;
                } else {
                    score -= static_cast<int64_t>(def) * 50;
                }
                if (need_sy) score -= 300;
                if (need_ss) score -= 190;
                if (cats[u] == ir3::Category::Cat5 && !need_sy) score += 150;
                if (cats[u] == ir3::Category::Cat4 && !need_ss) score += 120;
                if (feeds_async[u]) score += 95;
                if (cats[u] == ir3::Category::Cat1) score += 20;
                score += static_cast<int64_t>(height[u]) * 3;
                score -= static_cast<int64_t>(u) / 16;
                if (score > best_score) {
                    best_score = score;
                    best_pos = k;
                }
            }

            const uint32_t u = ready[best_pos];
            ready.erase(ready.begin() + static_cast<ptrdiff_t>(best_pos));

            bool need_sy = false, need_ss = false;
            const uint32_t def = calc_deficit(u, &need_sy, &need_ss);
            if (def > 0u) emit_span_nops(def);

            ir3::Insn out_w = ops[u];
            if (need_sy) out_w |= (1ull << 60u);
            if (need_ss) {
                if (metas[u].can_carry_ss) {
                    out_w |= (1ull << 44u);
                } else {
                    rebuilt.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                    ++cur_cyc;
                }
            }
            rebuilt.push_back(out_w);

            const bool is_long_alu = (cats[u] == ir3::Category::Cat2 || cats[u] == ir3::Category::Cat3);
            const bool is_async_wr = metas[u].is_sy_prod || metas[u].is_ss_prod;
            if (is_async_wr) {
                for_each_slot_in_mask(metas[u].dsts, [&](size_t s) {
                    last_wr_full[s] = -100;
                    last_wr_half[s] = -100;
                    last_alu_wr[s] = -100;
                });
            } else {
                for_each_slot_in_mask(metas[u].dsts_half, [&](size_t s) {
                    last_wr_half[s] = cur_cyc;
                    last_wr_full[s] = -100;
                    if (is_long_alu) last_alu_wr[s] = cur_cyc;
                });
                for_each_slot_in_mask(metas[u].dsts_full, [&](size_t s) {
                    last_wr_full[s] = cur_cyc;
                    last_wr_half[s] = -100;
                    if (is_long_alu) last_alu_wr[s] = cur_cyc;
                });
            }
            ++cur_cyc;

            if (need_sy) {
                loc_sy = RegMask{};
                loc_war_sy = RegMask{};
                loc_war_sy_or_ss = RegMask{};
            }
            if (need_ss) {
                loc_ss = RegMask{};
                loc_war_ss = RegMask{};
                loc_war_sy_or_ss = RegMask{};
            }
            if (metas[u].is_sy_prod) loc_sy.or_with(metas[u].dsts);
            if (metas[u].is_ss_prod) loc_ss.or_with(metas[u].dsts);
            if (metas[u].is_war_ss) loc_war_ss.or_with(metas[u].srcs);
            if (metas[u].is_war_sy) loc_war_sy.or_with(metas[u].srcs);
            if (metas[u].is_war_sy_or_ss) loc_war_sy_or_ss.or_with(metas[u].srcs);

            for (uint32_t v : succs[u]) {
                if (--rem_preds[v] == 0u) ready.push_back(v);
            }
        }

        // Preserve exact outgoing RAW/WAW delays across up to 6 cycles past span_e (including
        // cross-width MERGEDREGS=1 6-cycle RAW, through (jp)nop/Cat6/bary, AND cross-branch
        // target blocks whose unscheduled spans may later hoist Cat4/Cat5/Cat6/ALU ops to offset 0!).
        {
            int32_t tail_def = 0;
            auto check_insn_against_tail = [&](ir3::Insn ew, int32_t at_fwd_cyc,
                                               const RegMask& shadowed) {
                const ir3::Category ecat = ir3::decode_category(ew);
                if (ecat == ir3::Category::Cat0) return;
                const SyncInsnMeta em = decode_sync_meta(ew);
                const bool is_456 =
                    (ecat == ir3::Category::Cat4 || ecat == ir3::Category::Cat5 ||
                     ecat == ir3::Category::Cat6);
                const int32_t same_min = is_456 ? 6 : 3;
                for_each_slot_in_mask(em.srcs_half, [&](size_t s) {
                    if (shadowed.test_bit(s)) return;
                    if (last_wr_half[s] > -100) {
                        const int32_t d = (cur_cyc + at_fwd_cyc) - last_wr_half[s];
                        if (d < same_min) tail_def = std::max(tail_def, same_min - d);
                    }
                    if (last_wr_full[s] > -100) {
                        const int32_t d = (cur_cyc + at_fwd_cyc) - last_wr_full[s];
                        if (d < 6) tail_def = std::max(tail_def, 6 - d);
                    }
                });
                for_each_slot_in_mask(em.srcs_full, [&](size_t s) {
                    if (shadowed.test_bit(s)) return;
                    if (last_wr_full[s] > -100) {
                        const int32_t d = (cur_cyc + at_fwd_cyc) - last_wr_full[s];
                        if (d < same_min) tail_def = std::max(tail_def, same_min - d);
                    }
                    if (last_wr_half[s] > -100) {
                        const int32_t d = (cur_cyc + at_fwd_cyc) - last_wr_half[s];
                        if (d < 6) tail_def = std::max(tail_def, 6 - d);
                    }
                });
                if (ecat == ir3::Category::Cat1) {
                    for_each_slot_in_mask(em.dsts, [&](size_t s) {
                        if (shadowed.test_bit(s)) return;
                        const int32_t d = (cur_cyc + at_fwd_cyc) - last_alu_wr[s];
                        if (d < 3) tail_def = std::max(tail_def, 3 - d);
                    });
                } else if (ecat == ir3::Category::Cat2 || ecat == ir3::Category::Cat3) {
                    const bool e_is_bary =
                        (ecat == ir3::Category::Cat2 &&
                         static_cast<uint8_t>((ew >> 53u) & 0x3fu) ==
                             static_cast<uint8_t>(ir3::Cat2Op::BaryF));
                    if (!e_is_bary) {
                        for_each_slot_in_mask(em.dsts, [&](size_t s) {
                            if (shadowed.test_bit(s)) return;
                            const int32_t d = (cur_cyc + at_fwd_cyc) - last_alu_wr[s];
                            if (d < 2) tail_def = std::max(tail_def, 2 - d);
                        });
                    }
                }
            };

            // Check a taken branch target block. Forward targets (`tgt >= span_e`) have not been
            // scheduled yet, so ANY unshadowed op inside their first schedulable span may be
            // hoisted to offset 0 of that span! Backward targets (`tgt < span_s`) are already
            // scheduled in `rebuilt`, so inspect `rebuilt` directly. Follows `jump` and `br`
            // taken/fallthrough edges up to bounded depth 2.
            std::function<void(size_t, int32_t, RegMask, int)> check_branch_target =
                [&](size_t tgt, int32_t init_t_cyc, RegMask shadowed, int depth) {
                if (init_t_cyc >= 6 || depth > 2) return;
                if (tgt < span_s) {
                    // Already scheduled in rebuilt: exact cycle-accurate scan.
                    int32_t t_cyc = init_t_cyc;
                    size_t rp = old_to_new[tgt];
                    while (rp < rebuilt.size() && t_cyc < 6) {
                        const ir3::Insn tw = rebuilt[rp];
                        const ir3::Category tcat = ir3::decode_category(tw);
                        if (tcat == ir3::Category::Cat0) {
                            const bool thi = ((tw >> 49u) & 1ull) != 0ull;
                            const uint32_t topc = static_cast<uint32_t>((tw >> 55u) & 0xfu);
                            if (!thi && topc == 0x0u) {
                                t_cyc += 1 + static_cast<int32_t>((tw >> 40u) & 0x7u);
                                ++rp;
                                continue;
                            }
                            if (!thi && topc == 0x6u) {
                                break; // `end`
                            }
                            const bool is_jump = (!thi && topc == 0x2u);
                            const bool is_br =
                                (!thi && topc == 0x1u) ||
                                (thi && (topc == 0x4u || topc == 0x5u || topc == 0x7u));
                            if (is_jump || is_br) {
                                if (depth < 2) {
                                    if (auto oit = rebuilt_cat0_old_pc.find(rp);
                                        oit != rebuilt_cat0_old_pc.end()) {
                                        const int32_t rel = static_cast<int32_t>(
                                            static_cast<uint32_t>(tw & 0xffffffffull));
                                        const int64_t ntgt =
                                            static_cast<int64_t>(oit->second) + rel;
                                        if (ntgt >= static_cast<int64_t>(main_start) &&
                                            ntgt < static_cast<int64_t>(n)) {
                                            check_branch_target(static_cast<size_t>(ntgt),
                                                                t_cyc + 1, shadowed, depth + 1);
                                        }
                                    }
                                }
                                if (is_jump) break;
                                ++t_cyc;
                                ++rp;
                                continue;
                            }
                            break;
                        }
                        check_insn_against_tail(tw, t_cyc, shadowed);
                        shadowed.or_with(decode_sync_meta(tw).dsts);
                        int32_t tnop = 0;
                        if (tcat == ir3::Category::Cat2 && ((tw >> 40u) & 0x3ull) == 0ull) {
                            tnop = static_cast<int32_t>(((tw >> 43u) & 1ull) |
                                                        (((tw >> 51u) & 1ull) << 1u));
                        } else if (tcat == ir3::Category::Cat3 && ((tw >> 40u) & 0x3ull) == 0ull) {
                            tnop = static_cast<int32_t>(((tw >> 43u) & 1ull) |
                                                        (((tw >> 15u) & 1ull) << 1u));
                        }
                        t_cyc += 1 + tnop;
                        ++rp;
                    }
                    if (rp >= rebuilt.size() && t_cyc < 6 && depth < 2 && span_e < n) {
                        check_branch_target(span_e, t_cyc, shadowed, depth + 1);
                    }
                    return;
                }
                int32_t t_cyc = init_t_cyc;
                size_t tp = tgt;
                while (tp < n && t_cyc < 6) {
                    const ir3::Insn tw = code[tp];
                    const ir3::Category tcat = ir3::decode_category(tw);
                    if (tcat == ir3::Category::Cat0) {
                        const bool thi = ((tw >> 49u) & 1ull) != 0ull;
                        const uint32_t topc = static_cast<uint32_t>((tw >> 55u) & 0xfu);
                        if (!thi && topc == 0x0u) {
                            // Only non-pure NOPs (e.g. (jp)nop) survive scheduling!
                            if (!is_pure_nop(tw)) {
                                t_cyc += 1 + static_cast<int32_t>((tw >> 40u) & 0x7u);
                                ++tp;
                                continue;
                            }
                            // Pure NOP may be stripped if followed by a >=2-op schedulable span.
                            size_t pe = tp;
                            size_t ops_in = 0u;
                            while (pe < n) {
                                if (pe > tp && is_target[pe]) break;
                                if (is_pure_nop(code[pe])) { ++pe; }
                                else if (is_schedulable_op(code[pe])) { ++ops_in; ++pe; }
                                else { break; }
                            }
                            if (ops_in < 2u) {
                                t_cyc += 1 + static_cast<int32_t>((tw >> 40u) & 0x7u);
                                ++tp;
                                continue;
                            }
                            // Span starting at tp will strip pure NOPs and may hoist ANY unshadowed
                            // op in [tp, pe) right to t_cyc!
                            RegMask span_shadow = shadowed;
                            for (size_t q = tp; q < pe; ++q) {
                                if (is_pure_nop(code[q])) continue;
                                check_insn_against_tail(code[q], t_cyc, span_shadow);
                                span_shadow.or_with(decode_sync_meta(code[q]).dsts);
                            }
                            shadowed = span_shadow;
                            t_cyc += static_cast<int32_t>(ops_in);
                            tp = pe;
                            continue;
                        }
                        if (!thi && topc == 0x6u) {
                            break; // `end`
                        }
                        const bool is_jump = (!thi && topc == 0x2u);
                        const bool is_br =
                            (!thi && topc == 0x1u) || (thi && (topc == 0x5u || topc == 0x7u));
                        if (is_jump || is_br) {
                            if (depth < 2) {
                                const int32_t rel = static_cast<int32_t>(
                                    static_cast<uint32_t>(tw & 0xffffffffull));
                                const int64_t ntgt = static_cast<int64_t>(tp) + rel;
                                if (ntgt >= static_cast<int64_t>(main_start) &&
                                    ntgt < static_cast<int64_t>(n)) {
                                    check_branch_target(static_cast<size_t>(ntgt), t_cyc + 1,
                                                        shadowed, depth + 1);
                                }
                            }
                            if (is_jump) break;
                            ++t_cyc;
                            ++tp;
                            continue;
                        }
                        break;
                    }
                    if (is_schedulable_op(tw)) {
                        size_t pe = tp;
                        size_t ops_in = 0u;
                        while (pe < n) {
                            if (pe > tp && is_target[pe]) break;
                            if (is_pure_nop(code[pe])) { ++pe; }
                            else if (is_schedulable_op(code[pe])) { ++ops_in; ++pe; }
                            else { break; }
                        }
                        if (ops_in >= 2u) {
                            // ANY unshadowed op in [tp, pe) can be hoisted to t_cyc when this
                            // target block is scheduled later!
                            RegMask span_shadow = shadowed;
                            for (size_t q = tp; q < pe; ++q) {
                                if (is_pure_nop(code[q])) continue;
                                check_insn_against_tail(code[q], t_cyc, span_shadow);
                                span_shadow.or_with(decode_sync_meta(code[q]).dsts);
                            }
                            shadowed = span_shadow;
                            t_cyc += static_cast<int32_t>(ops_in);
                            tp = pe;
                            continue;
                        }
                    }
                    check_insn_against_tail(tw, t_cyc, shadowed);
                    shadowed.or_with(decode_sync_meta(tw).dsts);
                    int32_t tnop = 0;
                    if (tcat == ir3::Category::Cat2 && ((tw >> 40u) & 0x3ull) == 0ull) {
                        tnop = static_cast<int32_t>(((tw >> 43u) & 1ull) |
                                                    (((tw >> 51u) & 1ull) << 1u));
                    } else if (tcat == ir3::Category::Cat3 && ((tw >> 40u) & 0x3ull) == 0ull) {
                        tnop = static_cast<int32_t>(((tw >> 43u) & 1ull) |
                                                    (((tw >> 15u) & 1ull) << 1u));
                    }
                    t_cyc += 1 + tnop;
                    ++tp;
                }
            };

            auto check_future_path = [&](size_t start_pc, int32_t init_fwd, bool follow_branches) {
                int32_t fwd_cyc = init_fwd;
                size_t p = start_pc;
                RegMask shadowed{};
                while (p < n && fwd_cyc < 6) {
                    const ir3::Insn ew = code[p];
                    const ir3::Category ecat = ir3::decode_category(ew);
                    if (ecat == ir3::Category::Cat0) {
                        const bool hi = ((ew >> 49u) & 1ull) != 0ull;
                        const uint32_t opc = static_cast<uint32_t>((ew >> 55u) & 0xfu);
                        if (!hi && opc == 0x0u) {
                            if (!is_pure_nop(ew)) {
                                fwd_cyc += 1 + static_cast<int32_t>((ew >> 40u) & 0x7u);
                                ++p;
                                continue;
                            }
                            size_t pe = p;
                            size_t ops_in = 0u;
                            while (pe < n) {
                                if (pe > p && is_target[pe]) break;
                                if (is_pure_nop(code[pe])) { ++pe; }
                                else if (is_schedulable_op(code[pe])) { ++ops_in; ++pe; }
                                else { break; }
                            }
                            if (ops_in < 2u) {
                                fwd_cyc += 1 + static_cast<int32_t>((ew >> 40u) & 0x7u);
                                ++p;
                                continue;
                            }
                            RegMask span_shadow = shadowed;
                            for (size_t q = p; q < pe; ++q) {
                                if (is_pure_nop(code[q])) continue;
                                check_insn_against_tail(code[q], fwd_cyc, span_shadow);
                                span_shadow.or_with(decode_sync_meta(code[q]).dsts);
                            }
                            shadowed = span_shadow;
                            fwd_cyc += static_cast<int32_t>(ops_in);
                            p = pe;
                            continue;
                        }
                        if (!hi && opc == 0x6u) {
                            // `end`
                            break;
                        }
                        const bool is_jump = (!hi && opc == 0x2u);
                        const bool is_br =
                            (!hi && opc == 0x1u) ||
                            (hi && (opc == 0x4u || opc == 0x5u || opc == 0x7u));
                        if (is_jump || is_br) {
                            if (follow_branches) {
                                const int32_t rel =
                                    static_cast<int32_t>(static_cast<uint32_t>(ew & 0xffffffffull));
                                const int64_t tgt = static_cast<int64_t>(p) + rel;
                                if (tgt >= static_cast<int64_t>(main_start) &&
                                    tgt < static_cast<int64_t>(n)) {
                                    check_branch_target(static_cast<size_t>(tgt), fwd_cyc + 1,
                                                        shadowed, 0);
                                }
                            }
                            if (is_jump) break;
                        }
                        ++fwd_cyc;
                        ++p;
                        continue;
                    }
                    if (is_schedulable_op(ew)) {
                        size_t pe = p;
                        size_t ops_in = 0u;
                        while (pe < n) {
                            if (pe > p && is_target[pe]) break;
                            if (is_pure_nop(code[pe])) { ++pe; }
                            else if (is_schedulable_op(code[pe])) { ++ops_in; ++pe; }
                            else { break; }
                        }
                        if (ops_in >= 2u) {
                            RegMask span_shadow = shadowed;
                            for (size_t q = p; q < pe; ++q) {
                                if (is_pure_nop(code[q])) continue;
                                check_insn_against_tail(code[q], fwd_cyc, span_shadow);
                                span_shadow.or_with(decode_sync_meta(code[q]).dsts);
                            }
                            shadowed = span_shadow;
                            fwd_cyc += static_cast<int32_t>(ops_in);
                            p = pe;
                            continue;
                        }
                    }
                    check_insn_against_tail(ew, fwd_cyc, shadowed);
                    shadowed.or_with(decode_sync_meta(ew).dsts);
                    int32_t nop_after = 0;
                    if (ecat == ir3::Category::Cat2 && ((ew >> 40u) & 0x3ull) == 0ull) {
                        nop_after = static_cast<int32_t>(((ew >> 43u) & 1ull) |
                                                         (((ew >> 51u) & 1ull) << 1u));
                    } else if (ecat == ir3::Category::Cat3 && ((ew >> 40u) & 0x3ull) == 0ull) {
                        nop_after = static_cast<int32_t>(((ew >> 43u) & 1ull) |
                                                         (((ew >> 15u) & 1ull) << 1u));
                    }
                    fwd_cyc += 1 + nop_after;
                    ++p;
                }
            };
            check_future_path(span_e, 0, true);
            if (tail_def > 0) emit_span_nops(static_cast<uint32_t>(tail_def));
        }

        idx = span_e;
    }

    old_to_new[n] = rebuilt.size();

    // Remap all Cat0 relative branch/jump offsets cleanly.
    for (size_t old_pc = 0u; old_pc < n; ++old_pc) {
        const ir3::Insn ow = code[old_pc];
        if (ir3::decode_category(ow) != ir3::Category::Cat0) continue;
        const uint32_t opc = static_cast<uint32_t>((ow >> 55u) & 0xfu);
        const bool hi = ((ow >> 49u) & 1ull) != 0ull;
        const bool has_rel =
            (!hi && (opc == 0x1u || opc == 0x2u)) ||
            (hi && (opc == 0x4u || opc == 0x5u || opc == 0x7u));
        if (!has_rel) continue;
        const int32_t old_rel = static_cast<int32_t>(static_cast<uint32_t>(ow & 0xffffffffull));
        const int64_t old_tgt = static_cast<int64_t>(old_pc) + old_rel;
        if (old_tgt < 0 || old_tgt > static_cast<int64_t>(n)) continue;
        const size_t new_pc = old_to_new[old_pc];
        const size_t new_tgt = old_to_new[static_cast<size_t>(old_tgt)];
        const int32_t new_rel =
            static_cast<int32_t>(static_cast<int64_t>(new_tgt) - static_cast<int64_t>(new_pc));
        rebuilt[new_pc] =
            (rebuilt[new_pc] & ~0xffffffffull) | static_cast<uint64_t>(static_cast<uint32_t>(new_rel));
    }

    code = std::move(rebuilt);

    if (out_nop_cycles) {
        uint32_t ncyc = 0u;
        for (size_t i = main_start; i < code.size(); ++i) {
            const ir3::Insn w = code[i];
            const ir3::Category c = ir3::decode_category(w);
            if (c == ir3::Category::Cat0 && ((w >> 49u) & 1ull) == 0ull &&
                ((w >> 55u) & 0xfu) == 0x0u) {
                ncyc += 1u + static_cast<uint32_t>((w >> 40u) & 0x7u);
            } else if (c == ir3::Category::Cat2 && ((w >> 40u) & 0x3ull) == 0ull) {
                ncyc += static_cast<uint32_t>(((w >> 43u) & 1ull) | (((w >> 51u) & 1ull) << 1u));
            } else if (c == ir3::Category::Cat3 && ((w >> 40u) & 0x3ull) == 0ull) {
                ncyc += static_cast<uint32_t>(((w >> 43u) & 1ull) | (((w >> 15u) & 1ull) << 1u));
            }
        }
        *out_nop_cycles = ncyc;
    }
}

// Post-codegen CFG fixed-point (sy)/(ss) sync legalizer on unified MERGEDREGS=1 16-bit slots.
// Enforces all Adreno 750 async pipeline hazards across arbitrary branches & loops:
// - RAW & WAW on Cat5 (sam/isam) and Cat6 (ldg) destinations via (sy)
// - RAW & WAW on Cat4 (SFU/EFU) destinations via (ss)
// - WAR on Cat5 (sam/isam) and Cat6 (ldg) sources via (ss) on Cat0..4 or (sy) on Cat5..6
// - WAR on Cat4 (SFU/EFU) and Cat6 (stg) sources via (ss)
// - Drain pending (sy)/(ss)/stg before `end`.
void legalize_sync_hazards(std::vector<ir3::Insn>& code) {
    const size_t n = code.size();
    if (n == 0u) return;

    size_t main_start = 0u;
    for (size_t i = 0u; i < n; ++i) {
        const ir3::Insn w = code[i];
        if (ir3::decode_category(w) == ir3::Category::Cat0 &&
            ((w >> 49u) & 1ull) != 0ull && (((w >> 55u) & 0xfu) == 0x8u)) {
            main_start = i + 1u;
            break;
        }
    }
    if (main_start >= n) return;

    std::vector<SyncInsnMeta> meta(n);
    for (size_t i = main_start; i < n; ++i) {
        meta[i] = decode_sync_meta(code[i]);
    }

    std::vector<RegMask> in_sy(n), in_ss(n), in_war_ss(n), in_war_sy(n), in_war_sy_or_ss(n);
    std::vector<uint64_t> in_ss_shared(n, 0ull), in_war_ss_shared(n, 0ull);
    std::vector<uint8_t> in_stg(n, 0u);
    std::vector<uint8_t> insert_ss_nop(n, 0u);
    std::vector<uint8_t> dirty(n, 1u);

    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t i = main_start; i < n; ++i) {
            if (!dirty[i]) continue;
            dirty[i] = 0u;
            const SyncInsnMeta& m = meta[i];
            bool cur_sy = ((code[i] >> 60u) & 1ull) != 0ull;
            bool cur_ss =
                (m.can_carry_ss && (((code[i] >> 44u) & 1ull) != 0ull)) || (insert_ss_nop[i] != 0u);

            bool add_sy = false;
            bool add_ss = false;
            if (in_sy[i].intersects(m.srcs) || in_sy[i].intersects(m.dsts) ||
                in_war_sy[i].intersects(m.dsts)) {
                add_sy = true;
            }
            if (in_ss[i].intersects(m.srcs) || in_ss[i].intersects(m.dsts) ||
                ((in_ss_shared[i] & (m.shared_srcs | m.shared_dsts)) != 0u)) {
                add_ss = true;
            }
            if (in_war_ss[i].intersects(m.dsts) ||
                ((in_war_ss_shared[i] & m.shared_dsts) != 0u)) {
                add_ss = true;
            }
            if (in_war_sy_or_ss[i].intersects(m.dsts) && !(cur_sy || add_sy)) {
                if (m.can_carry_ss) {
                    add_ss = true;
                } else {
                    add_sy = true;
                }
            }
            if (m.is_end) {
                if (!in_sy[i].empty() || in_stg[i] != 0u) add_sy = true;
                if (!in_ss[i].empty() || in_ss_shared[i] != 0u) add_ss = true;
            }

            if (add_sy && !cur_sy) {
                code[i] |= (1ull << 60u);
                cur_sy = true;
            }
            if (add_ss && !cur_ss) {
                if (m.can_carry_ss) {
                    code[i] |= (1ull << 44u);
                } else {
                    insert_ss_nop[i] = 1u;
                }
                cur_ss = true;
            }

            RegMask out_sy = cur_sy ? RegMask{} : in_sy[i];
            RegMask out_ss = cur_ss ? RegMask{} : in_ss[i];
            RegMask out_war_ss = cur_ss ? RegMask{} : in_war_ss[i];
            RegMask out_war_sy = cur_sy ? RegMask{} : in_war_sy[i];
            RegMask out_war_sy_or_ss = (cur_ss || cur_sy) ? RegMask{} : in_war_sy_or_ss[i];
            uint64_t out_ss_shared = cur_ss ? 0ull : in_ss_shared[i];
            uint64_t out_war_ss_shared = cur_ss ? 0ull : in_war_ss_shared[i];
            uint8_t out_stg = cur_sy ? 0u : in_stg[i];

            if (m.is_sy_prod) out_sy.or_with(m.dsts);
            if (m.is_ss_prod) {
                out_ss.or_with(m.dsts);
                out_ss_shared |= m.shared_dsts;
            }
            if (m.is_war_ss) {
                out_war_ss.or_with(m.srcs);
                out_war_ss_shared |= m.shared_srcs;
            }
            if (m.is_war_sy) out_war_sy.or_with(m.srcs);
            if (m.is_war_sy_or_ss) out_war_sy_or_ss.or_with(m.srcs);
            if (m.is_store) out_stg = 1u;

            auto propagate = [&](int64_t tgt) {
                if (tgt < static_cast<int64_t>(main_start) || tgt >= static_cast<int64_t>(n)) return;
                const size_t d = static_cast<size_t>(tgt);
                bool d_chg = false;
                if (in_sy[d].or_changed(out_sy)) d_chg = true;
                if (in_ss[d].or_changed(out_ss)) d_chg = true;
                if (in_war_ss[d].or_changed(out_war_ss)) d_chg = true;
                if (in_war_sy[d].or_changed(out_war_sy)) d_chg = true;
                if (in_war_sy_or_ss[d].or_changed(out_war_sy_or_ss)) d_chg = true;
                if ((in_ss_shared[d] | out_ss_shared) != in_ss_shared[d]) {
                    in_ss_shared[d] |= out_ss_shared;
                    d_chg = true;
                }
                if ((in_war_ss_shared[d] | out_war_ss_shared) != in_war_ss_shared[d]) {
                    in_war_ss_shared[d] |= out_war_ss_shared;
                    d_chg = true;
                }
                if (out_stg != 0u && in_stg[d] == 0u) {
                    in_stg[d] = 1u;
                    d_chg = true;
                }
                if (d_chg) {
                    dirty[d] = 1u;
                    if (d <= i) changed = true;
                }
            };

            if (m.is_end) {
                continue;
            } else if (m.is_jump) {
                propagate(static_cast<int64_t>(i) + m.branch_rel);
            } else if (m.is_br) {
                propagate(static_cast<int64_t>(i) + m.branch_rel);
                propagate(static_cast<int64_t>(i) + 1);
            } else {
                propagate(static_cast<int64_t>(i) + 1);
            }
        }
    }

    bool any_nop_inserted = false;
    for (size_t i = main_start; i < n; ++i) {
        if (insert_ss_nop[i] != 0u) {
            any_nop_inserted = true;
            break;
        }
    }
    if (!any_nop_inserted) return;

    std::vector<size_t> old_to_new(n + 1u, 0u);
    std::vector<ir3::Insn> rebuilt;
    rebuilt.reserve(n + 16u);
    for (size_t i = 0u; i < n; ++i) {
        old_to_new[i] = rebuilt.size();
        if (i >= main_start && insert_ss_nop[i] != 0u) {
            ir3::Insn ins = code[i];
            const bool had_jp = ((ins >> 59u) & 1ull) != 0ull;
            ins &= ~(1ull << 59u);
            rebuilt.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true, .jp = had_jp}));
            rebuilt.push_back(ins);
        } else {
            rebuilt.push_back(code[i]);
        }
    }
    old_to_new[n] = rebuilt.size();

    for (size_t old_pc = 0u; old_pc < n; ++old_pc) {
        const size_t new_pc =
            old_to_new[old_pc] + ((old_pc >= main_start && insert_ss_nop[old_pc] != 0u) ? 1u : 0u);
        ir3::Insn& w = rebuilt[new_pc];
        if (ir3::decode_category(w) != ir3::Category::Cat0) continue;
        const uint32_t opc = static_cast<uint32_t>((w >> 55u) & 0xfu);
        const bool hi = ((w >> 49u) & 1ull) != 0ull;
        const bool has_rel =
            (!hi && (opc == 0x1u || opc == 0x2u)) ||
            (hi && (opc == 0x4u || opc == 0x5u || opc == 0x7u));
        if (!has_rel) continue;
        const int32_t old_rel = static_cast<int32_t>(static_cast<uint32_t>(w & 0xffffffffull));
        const int64_t old_tgt = static_cast<int64_t>(old_pc) + old_rel;
        if (old_tgt < 0 || old_tgt > static_cast<int64_t>(n)) continue;
        const int32_t new_rel = static_cast<int32_t>(
            static_cast<int64_t>(old_to_new[static_cast<size_t>(old_tgt)]) -
            static_cast<int64_t>(new_pc));
        w = (w & ~0xffffffffull) | static_cast<uint64_t>(static_cast<uint32_t>(new_rel));
    }

    code = std::move(rebuilt);
}

} // namespace

std::string CompiledShader::disassembly() const {
    std::ostringstream os;
    os << "; SnapMetal IR3 Shader: " << name
       << " (instrlen=" << instrlen
       << ", full_vec4=" << full_reg_footprint
       << ", half_vec4=" << half_reg_footprint
       << ", fp16_ops=" << stats.fp16_ops
       << ", fp32_ops=" << stats.fp32_ops
       << ", fma_ops=" << stats.fma_ops
       << ", tex_ops=" << stats.tex_ops
       << ", nop_cycles=" << stats.nop_delay_cycles
       << ", cov_ops=" << stats.cov_ops << ")\n";
    for (size_t i = 0; i < code.size(); ++i) {
        char pfx[24];
        std::snprintf(pfx, sizeof(pfx), "%03zu: ", i);
        os << pfx << ir3::disassemble(code[i]) << "\n";
    }
    return os.str();
}

namespace {

bool compile_ir3_impl(SnapFunction fn,
                      bool allow_sched,
                      bool allow_ubo_promote,
                      bool compact_barrier_regs,
                      CompiledShader* out_shader,
                      std::string* out_error) {
    if (!out_shader) {
        if (out_error) *out_error = "null output shader";
        return false;
    }

    // Pre-passes (`fold_ptr_add_imm_pass`, `opt_snapir_pass`, `fuse_fma_pass`, `dce_pass`) are
    // already executed once in `Ir3Codegen::compile()` before any retry attempt.
    if (allow_sched) {
        schedule_snapir_pass(fn);
    }

    *out_shader = CompiledShader{};
    out_shader->name = fn.name;
    out_shader->stage = fn.stage;
    out_shader->uses_kill = fn.uses_kill;
    out_shader->uses_derivs = fn.uses_derivs;
    out_shader->uses_imageblock = fn.uses_imageblock;
    out_shader->imageblock_bytes_per_sample = fn.imageblock_bytes_per_sample;
    out_shader->tile_color_read_mask = fn.tile_color_read_mask;
    out_shader->tile_color_write_mask = fn.tile_color_write_mask;
    out_shader->uses_rog_attachment = fn.uses_rog_attachment;
    out_shader->uses_rog_buffer = fn.uses_rog_buffer;
    out_shader->local_mem_bytes = fn.static_local_mem_bytes;
    out_shader->uses_quad_ops = fn.uses_quad_ops;
    out_shader->uses_simd_ops = fn.uses_simd_ops;
    out_shader->uses_point_coord = fn.uses_point_coord;
    out_shader->uses_sample_freq = fn.uses_sample_freq;
    out_shader->uses_hw_rt = fn.uses_hw_rt;

    // Pre-RA UBO Preamble `ldc.k` Promotion (`ST6_UBO #1..#14`):
    // Identify read-only Metal buffers with static-offset loads <= 512 B (<= 32 vec4s) so they
    // are bulk-loaded in 4-vec4-aligned chunks ONCE per wave in the A750 early preamble instead
    // of per-pixel scalar `ldg` + `(sy)` (`ir3-cat6.xml` `ldc.k` loads any count, 4-vec4 aligned;
    // e.g. Liquid Glass `GlassBackgroundUniforms` is 288 B -> `ldc.20.k`, proven on A750 silicon).
    constexpr uint32_t kMaxPromotedUboBytes = 512u; // <= 32 vec4s per single ldc.k
    struct PromotedLoadSpec {
        uint32_t promo_idx = 0u;   // index into out_shader->promoted_ubos
        uint32_t byte_offset = 0u; // byte offset within that Metal buffer
        bool direct_c32 = false;   // true: 32-bit 4B-aligned load -> lives directly in c[cid], 0 GPRs
        ValueType val_type = ValueType::F32;
    };
    std::unordered_map<uint32_t, PromotedLoadSpec> promoted_load_specs;
    {
        static const bool no_ubo_promote = []() noexcept {
            const char* v = std::getenv("SNAPMETAL_NO_UBO_PROMOTE");
            return v && v[0] == '1';
        }();
        if (allow_ubo_promote && !no_ubo_promote &&
            (fn.stage == ShaderStage::Vertex || fn.stage == ShaderStage::Fragment ||
             is_compute_like_stage(fn.stage))) {
            std::unordered_map<uint32_t, uint32_t> slot_addr_space;
            for (const auto& b : fn.bindings) {
                if (b.kind == BindingKind::Buffer) {
                    slot_addr_space[b.slot] = b.addr_space;
                }
            }
            std::unordered_map<uint32_t, std::pair<uint32_t, int64_t>> ptr_orig;
            for (const Inst& ins : fn.insts) {
                if (ins.dead) continue;
                if (ins.op == Op::Param && ins.type == ValueType::Ptr64) {
                    ptr_orig[ins.id] = {ins.param_index, 0};
                } else if (ins.op == Op::PtrAddImm && !ins.operands.empty() && ins.aux_id == 0u) {
                    auto it = ptr_orig.find(ins.operands[0]);
                    if (it != ptr_orig.end()) {
                        ptr_orig[ins.id] = {it->second.first,
                                            it->second.second + static_cast<int64_t>(ins.offset_bytes)};
                    }
                } else if (ins.op == Op::Mov && ins.aux_id == 0u && !ins.operands.empty()) {
                    auto it = ptr_orig.find(ins.operands[0]);
                    if (it != ptr_orig.end()) ptr_orig[ins.id] = it->second;
                }
            }
            std::unordered_set<uint32_t> written_slots;
            bool has_unknown_store = false;
            for (const Inst& ins : fn.insts) {
                if (ins.dead) continue;
                if ((ins.op == Op::StoreGlobal || ins.op == Op::AtomicGlobal) &&
                    !ins.operands.empty()) {
                    auto it = ptr_orig.find(ins.operands[0]);
                    if (it != ptr_orig.end()) {
                        written_slots.insert(it->second.first);
                    } else {
                        has_unknown_store = true;
                    }
                }
            }
            struct SlotCand {
                uint32_t metal_slot = 0u;
                uint32_t load_count = 0u;
                uint32_t max_end_byte = 0u;
            };
            std::map<uint32_t, SlotCand> cands;
            for (const Inst& ins : fn.insts) {
                if (ins.dead || ins.op != Op::LoadGlobal || ins.operands.empty()) continue;
                if (ins.type == ValueType::Ptr64) continue;
                auto it = ptr_orig.find(ins.operands[0]);
                if (it == ptr_orig.end()) continue;
                const uint32_t mslot = it->second.first;
                if (written_slots.count(mslot)) continue;
                if (has_unknown_store && slot_addr_space[mslot] != 2u) continue;
                const int64_t off = it->second.second + static_cast<int64_t>(ins.offset_bytes);
                const uint32_t access_sz =
                    ins.flag ? 1u : (is_half_type(ins.type) ? 2u : 4u);
                if (off < 0 || off + access_sz > static_cast<int64_t>(kMaxPromotedUboBytes)) continue;
                if (!ins.flag && (off % access_sz) != 0) continue;
                auto& sc = cands[mslot];
                sc.metal_slot = mslot;
                ++sc.load_count;
                sc.max_end_byte = std::max<uint32_t>(sc.max_end_byte,
                                                     static_cast<uint32_t>(off + access_sz));
            }
            std::vector<SlotCand> ranked;
            ranked.reserve(cands.size());
            for (const auto& [sl, sc] : cands) {
                if (sc.load_count >= 1u) ranked.push_back(sc);
            }
            std::sort(ranked.begin(), ranked.end(), [](const SlotCand& a, const SlotCand& b) {
                if (a.load_count != b.load_count) return a.load_count > b.load_count;
                return a.metal_slot < b.metal_slot;
            });
            // Shared A750 constant RAM invariant: <= 112 (UBO#0) + 92 (UBO#1..14) + 4 (UBO#15) = 208 vec4s
            // per stage -> VS + FS <= 416 <= 512 vec4s ALWAYS, and every ldc.k count is 4-vec4 aligned (<= 32).
            uint32_t promo_budget_v4 = 92u;
            std::unordered_map<uint32_t, uint32_t> slot_to_promo_idx;
            for (const SlotCand& sc : ranked) {
                if (out_shader->promoted_ubos.size() >= 14u) break; // Reserve ST6_UBO #15 for per-bin GMEM tile consts
                const uint32_t raw_v4 = (sc.max_end_byte + 15u) / 16u;
                const uint32_t aligned_v4 = (raw_v4 + 3u) & ~3u; // 4-vec4 aligned for A750 ldc.k
                if (raw_v4 == 0u || aligned_v4 > 32u || aligned_v4 > promo_budget_v4) continue;
                promo_budget_v4 -= aligned_v4;
                const uint32_t pidx = static_cast<uint32_t>(out_shader->promoted_ubos.size());
                PromotedUboInfo pu{};
                pu.metal_index = sc.metal_slot;
                pu.ubo_slot = pidx + 1u; // ST6_UBO #1..#14
                pu.const_vec4_offset = 0u; // Assigned after UBO #0 literal pool size is known
                pu.vec4_count = aligned_v4;
                out_shader->promoted_ubos.push_back(pu);
                slot_to_promo_idx[sc.metal_slot] = pidx;
            }
            if (!slot_to_promo_idx.empty()) {
                for (const Inst& ins : fn.insts) {
                    if (ins.dead || ins.op != Op::LoadGlobal || ins.operands.empty()) continue;
                    if (ins.type == ValueType::Ptr64) continue;
                    auto it = ptr_orig.find(ins.operands[0]);
                    if (it == ptr_orig.end()) continue;
                    auto pit = slot_to_promo_idx.find(it->second.first);
                    if (pit == slot_to_promo_idx.end()) continue;
                    const int64_t off = it->second.second + static_cast<int64_t>(ins.offset_bytes);
                    const uint32_t access_sz =
                        ins.flag ? 1u : (is_half_type(ins.type) ? 2u : 4u);
                    if (off < 0 || off + access_sz > static_cast<int64_t>(kMaxPromotedUboBytes)) continue;
                    if (!ins.flag && (off % access_sz) != 0) continue;
                    const bool direct32 = (!ins.flag && !is_half_type(ins.type) && (off % 4 == 0));
                    promoted_load_specs[ins.id] = PromotedLoadSpec{
                        pit->second, static_cast<uint32_t>(off), direct32, ins.type};
                }
                // Clear pointer operands of promoted loads and kill dead pointer-calc chains (Param/PtrAddImm)
                // so eliminated uniform buffer pointers consume ZERO GPRs!
                std::unordered_map<uint32_t, uint32_t> ptr_uses;
                for (Inst& ins : fn.insts) {
                    if (ins.dead) continue;
                    if (promoted_load_specs.count(ins.id)) {
                        ins.operands.clear();
                        continue;
                    }
                    for (uint32_t op_id : ins.operands) ++ptr_uses[op_id];
                }
                for (int pass = 0; pass < 8; ++pass) {
                    bool killed = false;
                    for (size_t i = fn.insts.size(); i-- > 0u;) {
                        Inst& ins = fn.insts[i];
                        if (ins.dead) continue;
                        if ((ins.op == Op::Param || ins.op == Op::PtrAddImm) &&
                            ins.aux_id == 0u && ptr_uses[ins.id] == 0u) {
                            ins.dead = true;
                            for (uint32_t op_id : ins.operands) {
                                if (ptr_uses[op_id] > 0u) --ptr_uses[op_id];
                            }
                            killed = true;
                        }
                    }
                    if (!killed) break;
                }

                // Sink sub-32b promoted UBO loads (`!direct_c32`, e.g. packed byte/half config
                // struct fields loaded in BB_entry) to their non-loop use blocks so they don't
                // hog dozens of persistent half GPRs across the entire shader.
                {
                    bool has_sub32_promo = false;
                    for (const auto& [id, spec] : promoted_load_specs) {
                        if (!spec.direct_c32) {
                            has_sub32_promo = true;
                            break;
                        }
                    }
                    if (has_sub32_promo && !fn.insts.empty()) {
                        std::vector<size_t> bb_of(fn.insts.size(), 0u);
                        std::vector<size_t> bb_start;
                        std::vector<size_t> bb_end;
                        std::unordered_map<uint32_t, size_t> lbl_bb;
                        bb_start.push_back(0u);
                        bb_end.push_back(0u);
                        uint32_t max_id = 0u;
                        for (size_t i = 0u; i < fn.insts.size(); ++i) {
                            const Inst& ins = fn.insts[i];
                            if (ins.id > max_id) max_id = ins.id;
                            if (ins.op == Op::Mov && ins.aux_id > max_id) max_id = ins.aux_id;
                            for (uint32_t d : ins.vector_defs) {
                                if (d > max_id) max_id = d;
                            }
                            if (ins.vector_def4 > max_id) max_id = ins.vector_def4;
                            for (uint32_t o : ins.operands) {
                                if (o > max_id) max_id = o;
                            }
                            if (!ins.dead && ins.op == Op::Label) {
                                if (i > bb_start.back()) {
                                    bb_end.back() = i - 1u;
                                    bb_start.push_back(i);
                                    bb_end.push_back(i);
                                }
                                lbl_bb[ins.aux_id] = bb_start.size() - 1u;
                            }
                            bb_of[i] = bb_start.size() - 1u;
                            bb_end.back() = i;
                        }
                        const size_t n_bbs = bb_start.size();
                        size_t main_entry_bb = 0u;
                        for (size_t i = bb_end[0] + 1u; i-- > bb_start[0];) {
                            if (fn.insts[i].dead) continue;
                            if (fn.insts[i].op == Op::Branch) {
                                auto lit = lbl_bb.find(fn.insts[i].aux_id);
                                if (lit != lbl_bb.end() && lit->second > 0u) {
                                    main_entry_bb = lit->second;
                                }
                            }
                            break;
                        }
                        std::vector<bool> in_loop(n_bbs, false);
                        for (size_t b = 1u; b < main_entry_bb; ++b) in_loop[b] = true;
                        auto mark_backedge = [&](size_t br_bb, uint32_t target_lbl) {
                            auto lit = lbl_bb.find(target_lbl);
                            if (lit == lbl_bb.end()) return;
                            const size_t t = lit->second;
                            if (t <= br_bb && (t >= main_entry_bb || br_bb < main_entry_bb)) {
                                for (size_t k = t; k <= br_bb; ++k) in_loop[k] = true;
                            }
                        };
                        for (size_t i = 0u; i < fn.insts.size(); ++i) {
                            const Inst& ins = fn.insts[i];
                            if (ins.dead) continue;
                            if (ins.op == Op::Branch) {
                                mark_backedge(bb_of[i], ins.aux_id);
                            } else if (ins.op == Op::CondBranch) {
                                mark_backedge(bb_of[i], ins.param_index);
                                mark_backedge(bb_of[i], ins.aux_id);
                            }
                        }

                        // Map each sub-32b promoted load id -> (def_idx, {use_bb -> first_use_idx}).
                        std::unordered_map<uint32_t, size_t> cand_def_idx;
                        for (size_t i = 0u; i < fn.insts.size(); ++i) {
                            const Inst& ins = fn.insts[i];
                            if (ins.dead || ins.op != Op::LoadGlobal || ins.aux_id != 0u) continue;
                            auto pit = promoted_load_specs.find(ins.id);
                            if (pit != promoted_load_specs.end() && !pit->second.direct_c32) {
                                cand_def_idx[ins.id] = i;
                            }
                        }
                        std::unordered_map<uint32_t, std::map<size_t, size_t>> cand_use_bbs;
                        for (size_t i = 0u; i < fn.insts.size(); ++i) {
                            const Inst& ins = fn.insts[i];
                            if (ins.dead) continue;
                            const size_t ub = bb_of[i];
                            for (uint32_t op_id : ins.operands) {
                                if (cand_def_idx.count(op_id)) {
                                    cand_use_bbs[op_id].emplace(ub, i);
                                }
                            }
                        }
                        std::unordered_map<size_t, std::vector<Inst>> insert_before;
                        for (const auto& [cid, def_idx] : cand_def_idx) {
                            auto uit = cand_use_bbs.find(cid);
                            if (uit == cand_use_bbs.end() || uit->second.empty()) {
                                fn.insts[def_idx].dead = true;
                                promoted_load_specs.erase(cid);
                                continue;
                            }
                            const auto& ub_map = uit->second;
                            if (ub_map.size() > 6u) continue;
                            const size_t def_bb = bb_of[def_idx];
                            bool can_sink = true;
                            for (const auto& [ub, first_idx] : ub_map) {
                                (void)first_idx;
                                if (ub == def_bb || in_loop[ub]) {
                                    can_sink = false;
                                    break;
                                }
                            }
                            if (!can_sink) continue;
                            const PromotedLoadSpec spec = promoted_load_specs.at(cid);
                            const Inst orig_inst = fn.insts[def_idx];
                            for (const auto& [ub, first_idx] : ub_map) {
                                const uint32_t new_id = ++max_id;
                                Inst clone = orig_inst;
                                clone.id = new_id;
                                promoted_load_specs[new_id] = spec;
                                insert_before[first_idx].push_back(std::move(clone));
                                for (size_t j = bb_start[ub]; j <= bb_end[ub]; ++j) {
                                    if (fn.insts[j].dead) continue;
                                    for (uint32_t& op_id : fn.insts[j].operands) {
                                        if (op_id == cid) op_id = new_id;
                                    }
                                }
                            }
                            fn.insts[def_idx].dead = true;
                            promoted_load_specs.erase(cid);
                        }
                        if (!insert_before.empty()) {
                            std::vector<Inst> rebuilt;
                            rebuilt.reserve(fn.insts.size() + insert_before.size() * 2u);
                            for (size_t i = 0u; i < fn.insts.size(); ++i) {
                                if (auto it = insert_before.find(i); it != insert_before.end()) {
                                    for (Inst& cl : it->second) rebuilt.push_back(std::move(cl));
                                }
                                rebuilt.push_back(std::move(fn.insts[i]));
                            }
                            fn.insts = std::move(rebuilt);
                        }
                    }
                }
            }
        }
    }

    bool uses_frag_bary = false;
    bool uses_frag_bary_linear = false;
    bool uses_frag_bary_centroid = false;
    bool uses_frag_bary_sample = false;
    bool uses_frag_bary_linear_centroid = false;
    bool uses_frag_bary_linear_sample = false;
    bool uses_point_coord_sv = false;
    bool uses_point_coord_x = false;
    bool uses_point_coord_y = false;
    bool uses_fs_layer_sv = false;
    bool uses_fs_viewport_sv = false;
    bool uses_fs_prim_id_sv = false;
    uint32_t max_stage_in_slot = 0u;
    bool has_stage_in = false;
    size_t last_frag_stage_in_idx = SIZE_MAX;
    uint32_t max_tex_slot = 0;
    uint32_t max_samp_slot = 0;
    bool has_tex = false;
    bool has_samp = false;
    uint8_t live_fb_fetch_mask = 0u;
    uint32_t max_param_slot = 0;
    bool has_param = false;
    uint32_t half_inst_count = 0u;

    struct ConstDef {
        ValueType type = ValueType::U32;
        uint64_t imm_bits = 0;
    };
    struct BasicBlockInfo {
        size_t start = 0;
        size_t end = 0;
        std::vector<size_t> succs;
        std::vector<uint32_t> use_idx;
        std::vector<uint32_t> def_idx;
    };

    std::unordered_map<uint32_t, ConstDef> const_defs;
    std::unordered_map<uint32_t, ValueType> val_types;
    std::unordered_map<uint32_t, uint32_t> alias_root;
    std::vector<std::pair<uint32_t, uint32_t>> alias_list;
    std::unordered_map<uint32_t, uint32_t> tex_group_of;
    std::unordered_set<uint32_t> multi_def_skip_mov;
    std::unordered_map<uint32_t, VarClass> var_class;
    std::vector<uint32_t> vertex_stage_in_ids;
    std::vector<uint32_t> sysval_ids;
    std::unordered_map<uint32_t, size_t> lbl_to_bb;
    std::vector<BasicBlockInfo> bbs;
    if (!fn.insts.empty()) {
        bbs.push_back(BasicBlockInfo{0u, 0u, {}, {}, {}});
    }

    auto resolve_alias = [&](uint32_t id) -> uint32_t {
        for (int depth = 0; depth < 64; ++depth) {
            auto it = alias_root.find(id);
            if (it == alias_root.end()) break;
            id = it->second;
        }
        return id;
    };

    auto classify_val = [&](ValueType t) noexcept -> VarClass {
        if (t == ValueType::Ptr64) return VarClass::FullPtr64;
        return is_half_type(t) ? VarClass::HalfScalar : VarClass::FullScalar;
    };

    auto is_hw_vfd_sysval = [&](const Inst& ins) noexcept -> bool {
        return ins.op == Op::SysValue && fn.stage == ShaderStage::Vertex &&
               (ins.sysval == SysValueKind::VertexId || ins.sysval == SysValueKind::InstanceId);
    };

    auto is_converted_frag_sysval = [&](const Inst& ins) noexcept -> bool {
        return ins.op == Op::SysValue && ins.sysval != SysValueKind::None && !is_hw_vfd_sysval(ins);
    };

    // In compact_barrier_regs mode, rematerialize read-only 64-bit Op::Param buffer pointers
    // on demand from UBO #0 (`c[slot*2..slot*2+1]`) so multi-buffer compute shaders (like
    // QuartzCore's 9-buffer `backdrop_capture_compute_tile_lpf`) don't pin 16+ persistent GPRs!
    std::unordered_map<uint32_t, uint32_t> remat_param_ptrs;
    if (compact_barrier_regs) {
        std::unordered_set<uint32_t> aux_written_ids;
        for (const Inst& ins : fn.insts) {
            if (!ins.dead && ins.op == Op::Mov && ins.aux_id != 0u) {
                aux_written_ids.insert(ins.aux_id);
            }
        }
        for (const Inst& ins : fn.insts) {
            if (!ins.dead && ins.op == Op::Param && ins.type == ValueType::Ptr64 &&
                ins.aux_id == 0u && !aux_written_ids.count(ins.id)) {
                remat_param_ptrs[ins.id] = ins.param_index;
            }
        }
    }

    // Identify 2D/3D texture samples whose ONLY live result lane is channel 0 (.x):
    // e.g. 1D LUT lookups in 3D textures (`backdrop_capture_compute_tile_lpf`), single-channel
    // alpha/glyph masks, and depth reads. Emitting `wrmask = 0x1` into a single scalar GPR saves
    // 3 GPRs per live sample (critical for Adreno 750's 12-vec4 1024-thread barrier cliff!).
    std::unordered_set<uint32_t> scalar_tex_ids;
    {
        std::unordered_set<uint32_t> live_op_ids;
        live_op_ids.reserve(fn.insts.size() * 2u);
        for (const Inst& u : fn.insts) {
            if (u.dead) continue;
            for (uint32_t oid : u.operands) live_op_ids.insert(oid);
            if (u.op == Op::Mov && u.aux_id != 0u) live_op_ids.insert(u.aux_id);
        }
        for (const Inst& ins : fn.insts) {
            if (ins.dead) continue;
            if (ins.op != Op::TexSample3D && ins.op != Op::TexSample3DLod &&
                ins.op != Op::TexSample2D && ins.op != Op::TexSample2DLod &&
                ins.op != Op::TexFetch2D) {
                continue;
            }
            bool only_ch0 = true;
            for (uint8_t c = 1u; c < 4u; ++c) {
                const uint32_t lid = ins.vector_defs[c];
                if (lid != 0u && live_op_ids.count(lid) != 0u) {
                    only_ch0 = false;
                    break;
                }
            }
            if (only_ch0) scalar_tex_ids.insert(ins.id);
        }
    }

    for (size_t idx = 0; idx < fn.insts.size(); ++idx) {
        const Inst& ins = fn.insts[idx];
        if (!bbs.empty()) bbs.back().end = idx;
        if (ins.dead) continue;
        if (ins.op == Op::Label) {
            if (!bbs.empty() && idx > bbs.back().start) {
                bbs.back().end = idx - 1u;
                bbs.push_back(BasicBlockInfo{idx, idx, {}, {}, {}});
            }
            if (!bbs.empty()) lbl_to_bb[ins.aux_id] = bbs.size() - 1u;
        }
        if (is_half_type(ins.type)) ++half_inst_count;

        if (ins.op == Op::ConstF16 || ins.op == Op::ConstF32 || ins.op == Op::ConstU32) {
            const_defs[ins.id] = ConstDef{ins.type, ins.imm_bits};
            val_types[ins.id] = ins.type;
            continue;
        }
        if (auto plit = promoted_load_specs.find(ins.id);
            plit != promoted_load_specs.end() && plit->second.direct_c32) {
            // 32-bit promoted UBO load lives directly in constant RAM `c[cid]` (0 persistent GPRs).
            val_types[ins.id] = ins.type;
            continue;
        }
        if (ins.op == Op::PtrAddImm && ins.offset_bytes == 0 && !ins.operands.empty()) {
            const uint32_t root = resolve_alias(ins.operands[0]);
            val_types[ins.id] = ins.type;
            if (auto cdit = const_defs.find(root); cdit != const_defs.end()) {
                const_defs[ins.id] = cdit->second;
            } else {
                alias_root[ins.id] = root;
                alias_list.emplace_back(ins.id, root);
            }
            continue;
        }
        if (ins.op == Op::Mov && ins.aux_id != 0u) {
            val_types[ins.aux_id] = ins.type;
            var_class[ins.aux_id] = classify_val(ins.type);
            continue;
        }
        if (is_tex_vec4_op(ins.op)) {
            const bool is_bindless = ((ins.tex_flags & kTexFlagBindless) != 0u);
            const bool is_resinfo = (ins.op == Op::TexQueryEx &&
                                     static_cast<TexQuerySubOp>(ins.subop) == TexQuerySubOp::ResInfo);
            if (ins.op == Op::ColorFetch) {
                if (ins.slot < 8u) {
                    if (fn.stage == ShaderStage::Tile) {
                        out_shader->tile_color_read_mask |= static_cast<uint8_t>(1u << ins.slot);
                    } else {
                        live_fb_fetch_mask |= static_cast<uint8_t>(1u << ins.slot);
                    }
                }
            } else if (ins.op == Op::ImageLoad2D || ins.op == Op::ImageLoadEx || is_resinfo) {
                if (is_bindless) {
                    out_shader->uses_bindless_uav = true;
                    out_shader->uses_argbuf_bindless_uav = true;
                }
            } else {
                const bool needs_samp =
                    (ins.op == Op::TexSample2D || ins.op == Op::TexSample2DLod ||
                     ins.op == Op::TexSample3D || ins.op == Op::TexSample3DLod ||
                     ins.op == Op::TexGather || ins.op == Op::TexSampleEx ||
                     (ins.op == Op::TexQueryEx &&
                      static_cast<TexQuerySubOp>(ins.subop) == TexQuerySubOp::GetLod));
                if (is_bindless) {
                    out_shader->uses_bindless_tex = true;
                    if (needs_samp) out_shader->uses_bindless_samp = true;
                } else {
                    has_tex = true;
                    max_tex_slot = std::max<uint32_t>(max_tex_slot, ins.slot);
                    if (needs_samp) {
                        has_samp = true;
                        max_samp_slot = std::max<uint32_t>(max_samp_slot, ins.aux_slot);
                    }
                }
            }
            const bool is_h = is_half_type(ins.type);
            const bool is_scalar_tex = (scalar_tex_ids.count(ins.id) != 0u);
            var_class[ins.id] = is_scalar_tex
                                    ? (is_h ? VarClass::HalfScalar : VarClass::FullScalar)
                                    : (is_h ? VarClass::HalfVec4 : VarClass::FullVec4);
            val_types[ins.id] = ins.type;
            for (uint8_t c = 0; c < 4u; ++c) {
                const uint32_t lid = ins.vector_defs[c];
                if (lid != 0u) {
                    if (!is_scalar_tex || c == 0u) {
                        tex_group_of[lid] = ins.id;
                    }
                    val_types[lid] = ins.type;
                }
            }
            continue;
        }
        if (ins.op == Op::RayIntersect) {
            out_shader->uses_hw_rt = true;
            const ValueType base_ty = (ins.type != ValueType::Void) ? ins.type : ValueType::U32;
            const std::array<uint32_t, 5> defs = {
                ins.vector_defs[0], ins.vector_defs[1], ins.vector_defs[2],
                ins.vector_defs[3], ins.vector_def4};
            for (uint32_t lid : defs) {
                if (lid != 0u) {
                    multi_def_skip_mov.insert(lid);
                    val_types[lid] = base_ty;
                    var_class[lid] = classify_val(base_ty);
                }
            }
            if (ins.id != 0u && ins.type != ValueType::Void && ins.id != ins.vector_defs[0]) {
                val_types[ins.id] = ins.type;
                var_class[ins.id] = classify_val(ins.type);
            }
            continue;
        }
        if (ins.op == Op::Mov && ins.aux_id == 0u && multi_def_skip_mov.count(ins.id) != 0u) {
            // Dummy unpacker Mov for Op::RayIntersect: adopt its exact scalar ValueType without emitting a copy.
            if (ins.type != ValueType::Void) {
                val_types[ins.id] = ins.type;
                var_class[ins.id] = classify_val(ins.type);
            }
            continue;
        }
        if (is_atomic_op(ins.op) && has_multi_def_lanes(ins)) {
            const bool needs_vec4 = (ins.vector_defs[2] != 0u || ins.vector_defs[3] != 0u);
            var_class[ins.id] = needs_vec4 ? VarClass::FullVec4 : VarClass::FullPtr64;
            val_types[ins.id] = (ins.type == ValueType::Void) ? ValueType::U32 : ins.type;
            for (uint8_t c = 0; c < 4u; ++c) {
                const uint32_t lid = ins.vector_defs[c];
                if (lid != 0u) {
                    tex_group_of[lid] = ins.id;
                    val_types[lid] = (ins.type == ValueType::Void) ? ValueType::U32 : ins.type;
                }
            }
            continue;
        }
        if (ins.type != ValueType::Void) {
            val_types[ins.id] = ins.type;
        }
        if (ins.op == Op::StageInput) {
            if (fn.stage == ShaderStage::Fragment) {
                has_stage_in = true;
                max_stage_in_slot = std::max<uint32_t>(max_stage_in_slot, ins.slot);
                uses_frag_bary = true;
                if (!ins.flag && ins.noperspective) {
                    uses_frag_bary_linear = true;
                }
                last_frag_stage_in_idx = idx;
                var_class[ins.id] = classify_val(ins.type);
            } else if (fn.stage == ShaderStage::Vertex) {
                vertex_stage_in_ids.push_back(ins.id);
            } else {
                var_class[ins.id] = classify_val(ins.type);
            }
        } else if (ins.op == Op::InterpVarying) {
            if (fn.stage == ShaderStage::Fragment) {
                has_stage_in = true;
                max_stage_in_slot = std::max<uint32_t>(max_stage_in_slot, ins.slot);
                last_frag_stage_in_idx = idx;
                switch (static_cast<InterpMode>(ins.interp_mode)) {
                    case InterpMode::PerspCenter:
                        uses_frag_bary = true;
                        break;
                    case InterpMode::PerspCentroid:
                        uses_frag_bary_centroid = true;
                        break;
                    case InterpMode::PerspSample:
                        uses_frag_bary_sample = true;
                        out_shader->uses_sample_freq = true;
                        break;
                    case InterpMode::PerspAtOffset:
                        uses_frag_bary = true;
                        out_shader->uses_derivs = true;
                        break;
                    case InterpMode::LinearCenter:
                        uses_frag_bary_linear = true;
                        break;
                    case InterpMode::LinearCentroid:
                        uses_frag_bary_linear_centroid = true;
                        break;
                    case InterpMode::LinearSample:
                        uses_frag_bary_linear_sample = true;
                        out_shader->uses_sample_freq = true;
                        break;
                    case InterpMode::LinearAtOffset:
                        uses_frag_bary_linear = true;
                        out_shader->uses_derivs = true;
                        break;
                }
            }
            if (ins.type != ValueType::Void) {
                var_class[ins.id] = classify_val(ins.type);
            }
        } else if (ins.op == Op::SysValue) {
            if (fn.stage == ShaderStage::Fragment) {
                if (ins.sysval == SysValueKind::PointCoordX ||
                    ins.sysval == SysValueKind::PointCoordY) {
                    uses_point_coord_sv = true;
                    if (ins.sysval == SysValueKind::PointCoordX) uses_point_coord_x = true;
                    if (ins.sysval == SysValueKind::PointCoordY) uses_point_coord_y = true;
                    uses_frag_bary = true;
                    last_frag_stage_in_idx = idx;
                } else if (ins.sysval == SysValueKind::BaryCoordX ||
                           ins.sysval == SysValueKind::BaryCoordY ||
                           ins.sysval == SysValueKind::BaryCoordZ) {
                    uses_frag_bary = true;
                } else if (ins.sysval == SysValueKind::RenderTargetArrayIndex) {
                    uses_fs_layer_sv = true;
                    uses_frag_bary = true;
                    last_frag_stage_in_idx = idx;
                } else if (ins.sysval == SysValueKind::ViewportArrayIndex) {
                    uses_fs_viewport_sv = true;
                    uses_frag_bary = true;
                    last_frag_stage_in_idx = idx;
                } else if (ins.sysval == SysValueKind::PrimitiveId) {
                    uses_fs_prim_id_sv = true;
                    uses_frag_bary = true;
                    last_frag_stage_in_idx = idx;
                }
            }
            if (is_converted_frag_sysval(ins)) {
                if (ins.type != ValueType::Void) {
                    var_class[ins.id] = classify_val(ins.type);
                }
            } else {
                sysval_ids.push_back(ins.id);
            }
        } else if (ins.op == Op::Param) {
            has_param = true;
            max_param_slot =
                std::max<uint32_t>(max_param_slot,
                                   ins.type == ValueType::Ptr64 ? (ins.param_index * 2u + 2u)
                                                                : (ins.param_index + 1u));
            if (!remat_param_ptrs.count(ins.id)) {
                var_class[ins.id] = classify_val(ins.type);
            }
        } else if (ins.type != ValueType::Void) {
            var_class[ins.id] = classify_val(ins.type);
        }
    }

    // Narrow FCmp/ICmp results from U32 -> U16 (hrN) when every consumer only uses the boolean
    // as a half-precision Select condition (or CondBranch/Discard). Eliminates `cov.u32u16` +
    // standalone 2-cycle NOP before every half-precision `sel.b16`.
    {
        std::unordered_set<uint32_t> has_half_sel_cond;
        std::unordered_set<uint32_t> has_other_use;
        for (const Inst& u : fn.insts) {
            if (u.dead) continue;
            if (u.op == Op::Mov && u.aux_id != 0u) {
                has_other_use.insert(u.aux_id);
            }
            for (size_t oi = 0u; oi < u.operands.size(); ++oi) {
                uint32_t op_id = u.operands[oi];
                if (auto ait = alias_root.find(op_id); ait != alias_root.end()) {
                    op_id = ait->second;
                }
                if (u.op == Op::Select && oi == 0u && is_half_type(u.type)) {
                    has_half_sel_cond.insert(op_id);
                } else if ((u.op == Op::CondBranch || u.op == Op::Discard) && oi == 0u) {
                    // CondBranch and Discard natively accept half-precision conditions.
                } else {
                    has_other_use.insert(op_id);
                }
            }
        }
        for (const Inst& ins : fn.insts) {
            if (ins.dead) continue;
            if ((ins.op == Op::FCmp || ins.op == Op::ICmp) &&
                has_half_sel_cond.count(ins.id) && !has_other_use.count(ins.id)) {
                auto vcit = var_class.find(ins.id);
                if (vcit != var_class.end() && vcit->second == VarClass::FullScalar) {
                    vcit->second = VarClass::HalfScalar;
                    val_types[ins.id] = ValueType::U16;
                    ++half_inst_count;
                }
            }
        }
    }

    std::vector<size_t> inst_to_bb(fn.insts.size(), 0u);
    for (size_t b = 0; b < bbs.size(); ++b) {
        for (size_t i = bbs[b].start; i <= bbs[b].end; ++i) {
            inst_to_bb[i] = b;
        }
    }

    uint32_t max_val_id = 0u;
    for (const Inst& ins : fn.insts) {
        if (ins.id > max_val_id) max_val_id = ins.id;
        if (ins.aux_id > max_val_id) max_val_id = ins.aux_id;
        for (uint32_t op_id : ins.operands) {
            if (op_id > max_val_id) max_val_id = op_id;
        }
        for (uint32_t vd : ins.vector_defs) {
            if (vd > max_val_id) max_val_id = vd;
        }
        if (ins.vector_def4 > max_val_id) max_val_id = ins.vector_def4;
    }
    const size_t dense_cap = (max_val_id < 262144u) ? (static_cast<size_t>(max_val_id) + 1u) : 0u;
    std::vector<uint32_t> canon_dense(dense_cap, 0u);
    for (size_t id = 1u; id < dense_cap; ++id) {
        uint32_t cid = static_cast<uint32_t>(id);
        if (auto ait = alias_root.find(cid); ait != alias_root.end()) cid = ait->second;
        auto plit = promoted_load_specs.find(cid);
        if (const_defs.count(cid) || remat_param_ptrs.count(cid) ||
            (plit != promoted_load_specs.end() && plit->second.direct_c32)) {
            canon_dense[id] = 0u;
        } else if (auto tit = tex_group_of.find(cid); tit != tex_group_of.end()) {
            canon_dense[id] = tit->second;
        } else {
            canon_dense[id] = cid;
        }
    }
    auto canon = [&](uint32_t id) noexcept -> uint32_t {
        if (id == 0u) return 0u;
        if (id < canon_dense.size()) return canon_dense[id];
        if (auto ait = alias_root.find(id); ait != alias_root.end()) id = ait->second;
        if (const_defs.count(id) || remat_param_ptrs.count(id)) return 0u;
        if (auto plit = promoted_load_specs.find(id);
            plit != promoted_load_specs.end() && plit->second.direct_c32) {
            return 0u;
        }
        if (auto tit = tex_group_of.find(id); tit != tex_group_of.end()) return tit->second;
        return id;
    };

    out_shader->uses_bary = uses_frag_bary;
    out_shader->bary_ij_reg_id = 0u; // r0.x / r0.y reserved for fragment perspective IJ barycentrics
    out_shader->uses_bary_linear = uses_frag_bary_linear;
    out_shader->bary_ij_linear_reg_id =
        uses_frag_bary_linear ? 2u : 0xfcu; // r0.z / r0.w reserved for fragment linear IJ barycentrics

    uint32_t next_extra_vpc_slot = has_stage_in ? (max_stage_in_slot + 1u) : 0u;
    uint32_t point_coord_vpc_slot = 0xffu;
    uint32_t fs_layer_vpc_slot = 0xffu;
    uint32_t fs_viewport_vpc_slot = 0xffu;
    uint32_t fs_prim_id_vpc_slot = 0xffu;
    if (fn.stage == ShaderStage::Fragment) {
        if (uses_point_coord_sv) {
            point_coord_vpc_slot = next_extra_vpc_slot++;
            out_shader->uses_point_coord = true;
            out_shader->point_coord_vpc_loc = static_cast<uint8_t>(point_coord_vpc_slot * 4u);
        }
        if (uses_fs_layer_sv) {
            fs_layer_vpc_slot = next_extra_vpc_slot++;
        }
        if (uses_fs_viewport_sv) {
            fs_viewport_vpc_slot = next_extra_vpc_slot++;
        }
        if (uses_fs_prim_id_sv) {
            fs_prim_id_vpc_slot = next_extra_vpc_slot++;
        }
    }

    uint32_t next_hw_tex_slot = has_tex ? (max_tex_slot + 1u) : 0u;
    const uint8_t effective_fb_fetch_mask =
        (fn.stage == ShaderStage::Tile) ? out_shader->tile_color_read_mask : live_fb_fetch_mask;
    out_shader->fb_fetch_mask = live_fb_fetch_mask;
    out_shader->fb_fetch_tex_slot.fill(0xffu);
    if (effective_fb_fetch_mask != 0u) {
        for (uint8_t rt = 0u; rt < 8u; ++rt) {
            if ((effective_fb_fetch_mask & (1u << rt)) != 0u) {
                out_shader->fb_fetch_tex_slot[rt] = static_cast<uint8_t>(next_hw_tex_slot++);
            }
        }
    }
    out_shader->tex_count = next_hw_tex_slot;
    out_shader->sampler_count = has_samp ? (max_samp_slot + 1u) : 0u;
    out_shader->const_dwords_needed = has_param ? max_param_slot : 0u;
    out_shader->has_unlowered_intrinsic = fn.has_unlowered_intrinsic;

    // Detect compute/tile/mesh/object/tess system values, local memory, imageblock, UAV/IBO, ROG, and barriers.
    bool cs_need_local_id = false;
    bool cs_need_local_id_z = false;
    bool cs_need_wgid = false;
    bool cs_need_dispatch_consts = false;
    bool need_tile_consts = fn.uses_imageblock || fn.uses_non_uniform_grid ||
                            (fn.stage == ShaderStage::Tile);
    bool need_mesh_consts = (fn.stage == ShaderStage::Mesh || fn.stage == ShaderStage::Object);
    bool need_tess_consts = false;
    bool need_tess_vertex_id = false;
    uint32_t max_uav_slot = 0u;
    bool has_uav = false;
    for (const Inst& ins : fn.insts) {
        if (ins.dead) continue;
        if (ins.op == Op::LoadLocal || ins.op == Op::StoreLocal || ins.op == Op::AtomicLocal) {
            out_shader->uses_local_mem = true;
        } else if (ins.op == Op::Barrier) {
            out_shader->uses_barrier = true;
        } else if (ins.op == Op::MemFence) {
            if (ins.flag || (ins.subop & 4u) != 0u) {
                out_shader->uses_barrier = true;
            }
        } else if (ins.op == Op::QuadOp) {
            out_shader->uses_quad_ops = true;
        } else if (ins.op == Op::SimdOp) {
            out_shader->uses_simd_ops = true;
            out_shader->uses_shared_regs = true;
        } else if (ins.op == Op::AtomicGlobal) {
            out_shader->has_global_store = true;
        } else if (ins.op == Op::ImageLoad2D || ins.op == Op::ImageStore2D) {
            has_uav = true;
            const uint32_t u_slot =
                (fn.stage == ShaderStage::Tile) ? (8u + ins.slot) : ins.slot;
            max_uav_slot = std::max<uint32_t>(max_uav_slot, u_slot);
            if (ins.op == Op::ImageStore2D) out_shader->has_global_store = true;
        } else if (ins.op == Op::ImageLoadEx || ins.op == Op::ImageStoreEx ||
                   ins.op == Op::AtomicImage ||
                   (ins.op == Op::TexQueryEx &&
                    static_cast<TexQuerySubOp>(ins.subop) == TexQuerySubOp::ResInfo)) {
            if ((ins.tex_flags & kTexFlagBindless) != 0u) {
                out_shader->uses_bindless_uav = true;
                out_shader->uses_argbuf_bindless_uav = true;
            } else {
                has_uav = true;
                const uint32_t u_slot =
                    (fn.stage == ShaderStage::Tile) ? (8u + ins.slot) : ins.slot;
                max_uav_slot = std::max<uint32_t>(max_uav_slot, u_slot);
            }
            if (ins.op == Op::ImageStoreEx || ins.op == Op::AtomicImage) {
                out_shader->has_global_store = true;
            }
        } else if (ins.op == Op::ColorStore) {
            if (ins.slot < 8u) {
                out_shader->tile_color_write_mask |= static_cast<uint8_t>(1u << ins.slot);
                has_uav = true;
                max_uav_slot = std::max<uint32_t>(max_uav_slot, ins.slot);
            }
            if (fn.stage == ShaderStage::Tile) {
                cs_need_wgid = true;
                cs_need_dispatch_consts = true;
                if (ins.operands.size() < 6u) cs_need_local_id = true;
            }
        } else if (ins.op == Op::ColorFetch && fn.stage == ShaderStage::Tile) {
            // Tile Shader ColorFetch reads on-chip GMEM TILE6_2 via TPL1 `isaml` (`fb_fetch_tex_slot`),
            // NOT ST6_IBO `ldib.b` (which is isolated from RB/TPL1 on Adreno 750 silicon).
            cs_need_wgid = true;
            cs_need_dispatch_consts = true;
            if (ins.operands.size() < 2u) cs_need_local_id = true;
        } else if (ins.op == Op::ImageblockRead || ins.op == Op::ImageblockWrite) {
            out_shader->uses_imageblock = true;
            need_tile_consts = true;
            if (fn.stage == ShaderStage::Compute) {
                // Compute-stage explicit imageblock is threadgroup-local on-chip LM SRAM (`ldl`/`stl`).
                out_shader->uses_local_mem = true;
                cs_need_local_id = true;
            } else if (fn.stage == ShaderStage::Tile) {
                cs_need_wgid = true;
                cs_need_dispatch_consts = true;
                const size_t cbase = (ins.op == Op::ImageblockWrite) ? 1u : 0u;
                if (ins.operands.size() < cbase + 2u) cs_need_local_id = true;
            } else if (fn.stage == ShaderStage::Fragment) {
                // Fragment imageblock addressing uses pixel coordinates `(x, y)` from XYCOORDREGID.
                out_shader->uses_fragcoord = true;
            }
        } else if (ins.op == Op::RogLock || ins.op == Op::RogUnlock) {
            out_shader->uses_rog_buffer = true;
            need_tile_consts = true;
            if (fn.stage == ShaderStage::Fragment) {
                out_shader->uses_fragcoord = true;
            }
        }
        if (ins.op == Op::SysValue) {
            switch (ins.sysval) {
                case SysValueKind::ThreadIndexInSimdgroup:
                case SysValueKind::ThreadsPerSimdgroup:
                    out_shader->uses_simd_ops = true;
                    break;
                case SysValueKind::SimdgroupIndexInThreadgroup:
                    out_shader->uses_simd_ops = true;
                    if (is_compute_like_stage(fn.stage)) {
                        cs_need_local_id = true;
                        cs_need_local_id_z = true;
                        cs_need_dispatch_consts = true;
                    }
                    break;
                case SysValueKind::SimdgroupsPerThreadgroup:
                    out_shader->uses_simd_ops = true;
                    if (is_compute_like_stage(fn.stage)) {
                        cs_need_dispatch_consts = true;
                    }
                    break;
                case SysValueKind::ThreadIndexInQuadgroup:
                    out_shader->uses_quad_ops = true;
                    break;
                case SysValueKind::QuadgroupIndexInThreadgroup:
                    out_shader->uses_quad_ops = true;
                    if (is_compute_like_stage(fn.stage)) {
                        cs_need_local_id = true;
                        cs_need_local_id_z = true;
                        cs_need_dispatch_consts = true;
                    }
                    break;
                case SysValueKind::QuadgroupsPerThreadgroup:
                    out_shader->uses_quad_ops = true;
                    if (is_compute_like_stage(fn.stage)) {
                        cs_need_dispatch_consts = true;
                    }
                    break;
                case SysValueKind::ImageblockWidth:
                case SysValueKind::ImageblockHeight:
                case SysValueKind::TileSizeX:
                case SysValueKind::TileSizeY:
                    need_tile_consts = true;
                    if (fn.stage == ShaderStage::Tile) {
                        cs_need_dispatch_consts = true;
                    }
                    break;
                case SysValueKind::MeshOutVertsPtr:
                case SysValueKind::MeshOutPrimsPtr:
                case SysValueKind::MeshOutIndicesPtr:
                case SysValueKind::MeshOutIndirectPtr:
                case SysValueKind::ObjectPayloadPtr:
                    need_mesh_consts = true;
                    break;
                case SysValueKind::AmplificationId:
                case SysValueKind::AmplificationCount:
                    need_tess_consts = true;
                    break;
                case SysValueKind::PatchId:
                case SysValueKind::PositionInPatchU:
                case SysValueKind::PositionInPatchV:
                case SysValueKind::PositionInPatchW:
                    need_tess_consts = true;
                    need_tess_vertex_id = true;
                    break;
                default:
                    break;
            }
            if (is_compute_like_stage(fn.stage)) {
                switch (ins.sysval) {
                    case SysValueKind::LocalIdX:
                    case SysValueKind::LocalIdY:
                        cs_need_local_id = true;
                        break;
                    case SysValueKind::LocalIdZ:
                        cs_need_local_id = true;
                        cs_need_local_id_z = true;
                        break;
                    case SysValueKind::TilePosX:
                    case SysValueKind::TilePosY:
                        cs_need_local_id = true;
                        if (fn.stage != ShaderStage::Tile) {
                            cs_need_wgid = true;
                            cs_need_dispatch_consts = true;
                        }
                        break;
                    case SysValueKind::LocalIndex:
                    case SysValueKind::TileIndex:
                        cs_need_local_id = true;
                        cs_need_local_id_z = true;
                        cs_need_dispatch_consts = true;
                        break;
                    case SysValueKind::WorkgroupIdX:
                    case SysValueKind::WorkgroupIdY:
                        cs_need_wgid = true;
                        if (fn.stage == ShaderStage::Tile) need_tile_consts = true;
                        break;
                    case SysValueKind::WorkgroupIdZ:
                        cs_need_wgid = true;
                        break;
                    case SysValueKind::ThreadPosX:
                    case SysValueKind::ThreadPosY:
                        cs_need_local_id = true;
                        cs_need_wgid = true;
                        cs_need_dispatch_consts = true;
                        if (fn.stage == ShaderStage::Tile) need_tile_consts = true;
                        break;
                    case SysValueKind::ThreadPosZ:
                        cs_need_local_id = true;
                        cs_need_local_id_z = true;
                        cs_need_wgid = true;
                        cs_need_dispatch_consts = true;
                        break;
                    case SysValueKind::LocalSizeX:
                    case SysValueKind::LocalSizeY:
                    case SysValueKind::LocalSizeZ:
                    case SysValueKind::NumWorkgroupsX:
                    case SysValueKind::NumWorkgroupsY:
                    case SysValueKind::NumWorkgroupsZ:
                    case SysValueKind::ThreadsPerTileX:
                    case SysValueKind::ThreadsPerTileY:
                        cs_need_dispatch_consts = true;
                        break;
                    case SysValueKind::GridSizeX:
                    case SysValueKind::GridSizeY:
                    case SysValueKind::GridSizeZ:
                    case SysValueKind::StageInGridSizeX:
                    case SysValueKind::StageInGridSizeY:
                    case SysValueKind::StageInGridSizeZ:
                        need_tile_consts = true;
                        cs_need_dispatch_consts = true;
                        break;
                    default:
                        break;
                }
            }
        }
    }
    if (fn.stage == ShaderStage::Tile) {
        // Tile shaders always map 1 Apple Tile = 1 Compute Workgroup inside a GMEM bin.
        cs_need_local_id = true;
        cs_need_wgid = true;
        cs_need_dispatch_consts = true;
        need_tile_consts = true;
        out_shader->is_pixel_independent_tile =
            !out_shader->uses_local_mem && !out_shader->uses_barrier &&
            !fn.uses_tile_threadgroup_mem && !out_shader->uses_imageblock &&
            !out_shader->has_global_store;
    }
    if (fn.stage == ShaderStage::Fragment && live_fb_fetch_mask != 0u) {
        need_tile_consts = true;
    }
    if (fn.stage == ShaderStage::Compute && fn.uses_non_uniform_grid) {
        cs_need_local_id = true;
        cs_need_local_id_z = true;
        cs_need_wgid = true;
        cs_need_dispatch_consts = true;
        need_tile_consts = true;
    }
    out_shader->uav_count = has_uav ? (max_uav_slot + 1u) : 0u;
    auto alloc_ubo0_vec4s = [&](uint32_t count) -> uint32_t {
        uint32_t base_dw = out_shader->const_dwords_needed;
        for (const auto& b : fn.bindings) {
            if (b.kind == BindingKind::Buffer) {
                base_dw = std::max<uint32_t>(base_dw, (b.slot + 1u) * 2u);
            }
        }
        const uint32_t base_v4 = (base_dw + 3u) / 4u;
        out_shader->const_dwords_needed = std::max<uint32_t>(
            out_shader->const_dwords_needed, (base_v4 + count) * 4u);
        return base_v4;
    };
    if (cs_need_dispatch_consts) {
        out_shader->uses_cs_dispatch_consts = true;
        out_shader->cs_dispatch_const_vec4 = alloc_ubo0_vec4s(2u);
    }
    if (need_tile_consts) {
        out_shader->uses_tile_consts = true;
        if (fn.stage != ShaderStage::Fragment) {
            // Compute & Tile stages carry tile_const_vec4 directly inside UBO #0.
            // Fragment stages load tile_const_vec4 from dedicated per-bin ST6_UBO #15 so
            // multi-bin GMEM IB2 replay always sees each bin's exact (bin_x0, bin_y0, ib_va, rog_va).
            out_shader->tile_const_vec4 = alloc_ubo0_vec4s(3u);
        }
    }
    if (need_mesh_consts) {
        out_shader->uses_mesh_consts = true;
        out_shader->mesh_const_vec4 = alloc_ubo0_vec4s(3u);
    }
    if (need_tess_consts) {
        out_shader->uses_tess_consts = true;
        out_shader->tess_const_vec4 = alloc_ubo0_vec4s(2u);
    }
    if (cs_need_wgid) {
        out_shader->uses_cs_workgroup_id = true;
        out_shader->cs_workgroup_id_reg_id = 0xc0u; // shared r48.xyz (`SP_CS_WIE_CNTL_0.WGIDCONSTID`)
        out_shader->uses_shared_regs = true;
    }

    // Always pack full registers directly from r0 upward in MERGEDREGS=1 space so A750 achieves
    // 2x-8x higher SP wave occupancy across all FP16+FP32 QuartzCore / RenderBox / Tile shaders.
    const bool prefer_high = false;
    (void)half_inst_count;
    uint32_t max_full_vec4 = 0u;
    uint32_t max_half_vec4 = 0u;
    std::string reg_pressure_err;

    auto record_footprint = [&](ir3::Reg r) noexcept {
        if (r.is_p0()) return;
        if (r.num >= 48u) return; // Shared/special GPRs (r48..r63 / hr48..hr63) are outside per-fiber footprint.
        if (r.is_half()) {
            max_half_vec4 = std::max(max_half_vec4, static_cast<uint32_t>(r.num) + 1u);
            max_full_vec4 = std::max(max_full_vec4, static_cast<uint32_t>(r.num / 2u) + 1u);
        } else {
            max_full_vec4 = std::max(max_full_vec4, static_cast<uint32_t>(r.num) + 1u);
        }
    };

    RegMask global_reserved_mask{};
    if (uses_frag_bary || uses_frag_bary_linear) {
        global_reserved_mask.set_range(0u, 8u); // physical vec4 0: r0.xy (persp IJ) + r0.zw (linear IJ)
        max_full_vec4 = std::max(max_full_vec4, 1u);
    }
    if (cs_need_local_id) {
        // SP_CS_WIE_CNTL_0.LOCALIDREGID populates r0.xyz before PC=0 (never r0.w).
        // Reserve only the components actually read by the shader so r0.w (and r0.z in 2D
        // kernels) remain available to RA and keep barrier kernels within the 12-vec4 cliff.
        global_reserved_mask.set_range(0u, cs_need_local_id_z ? 6u : 4u);
        max_full_vec4 = std::max(max_full_vec4, 1u);
        out_shader->uses_cs_local_id = true;
        out_shader->cs_local_id_reg_id = 0u; // r0.x
    }

    auto alloc_reserved_full_pair = [&]() -> std::pair<ir3::Reg, ir3::Reg> {
        std::optional<ir3::Reg> rx;
        for (uint32_t s = 0u; s + 4u <= 192u; s += 2u) {
            const uint32_t comp = (s >> 1u) & 0x3u;
            if (comp <= 2u && !global_reserved_mask.test_range(s, 4u)) {
                rx = ir3::make_full_reg(static_cast<uint8_t>(s >> 3u), static_cast<uint8_t>(comp));
                break;
            }
        }
        if (!rx.has_value() && reg_pressure_err.empty()) {
            reg_pressure_err = "register pressure exceeded 48 full-vec4 limit in " + fn.name;
        }
        const ir3::Reg r0 = rx.value_or(ir3::make_full_reg(1u, 0u));
        const ir3::Reg r1 = ir3::make_full_reg(r0.num, static_cast<uint8_t>(r0.comp + 1u));
        global_reserved_mask.or_with(mask_for_reg(r0));
        global_reserved_mask.or_with(mask_for_reg(r1));
        record_footprint(r0);
        record_footprint(r1);
        return {r0, r1};
    };

    if (fn.stage == ShaderStage::Fragment) {
        if (uses_frag_bary_centroid) {
            const auto [bx, by] = alloc_reserved_full_pair();
            (void)by;
            out_shader->uses_bary_centroid = true;
            out_shader->bary_ij_centroid_reg_id = bx.encoded_id();
        }
        if (uses_frag_bary_sample) {
            const auto [bx, by] = alloc_reserved_full_pair();
            (void)by;
            out_shader->uses_bary_sample = true;
            out_shader->bary_ij_sample_reg_id = bx.encoded_id();
        }
        if (uses_frag_bary_linear_centroid) {
            const auto [bx, by] = alloc_reserved_full_pair();
            (void)by;
            out_shader->uses_bary_linear_centroid = true;
            out_shader->bary_ij_linear_centroid_reg_id = bx.encoded_id();
        }
        if (uses_frag_bary_linear_sample) {
            const auto [bx, by] = alloc_reserved_full_pair();
            (void)by;
            out_shader->uses_bary_linear_sample = true;
            out_shader->bary_ij_linear_sample_reg_id = bx.encoded_id();
        }
    }

    std::unordered_map<uint32_t, RegAlloc> allocs;
    std::unordered_map<uint32_t, RegMask> assigned_mask;

    // Pre-color Vertex VFD inputs & build vfd_inputs table.
    // Adreno VFD_FETCH_INSTR / VFD_DEST_CNTL always unpacks vertex attributes (including Half4 /
    // UChar4Norm) into full 32-bit `r` registers, never `hr`.
    if (fn.stage == ShaderStage::Vertex) {
        std::map<uint32_t, uint8_t> vfd_slots_mask;
        for (const Inst& ins : fn.insts) {
            if (!ins.dead && ins.op == Op::StageInput) {
                if (ins.slot >= 48u && reg_pressure_err.empty()) {
                    reg_pressure_err = "vertex input slot " + std::to_string(ins.slot) +
                                       " exceeded 48 full-vec4 limit in " + fn.name;
                }
                vfd_slots_mask[ins.slot] |= static_cast<uint8_t>(1u << (ins.comp & 0x3u));
                const uint8_t vec4 = ins.slot;
                RegAlloc ra{};
                ra.reg = ir3::make_full_reg(vec4, ins.comp & 0x3u);
                allocs[ins.id] = ra;
                assigned_mask[ins.id] = mask_for_reg(ra.reg);
                record_footprint(ra.reg);
            }
        }
        for (const auto& [slot, mask] : vfd_slots_mask) {
            const ir3::Reg r = ir3::make_full_reg(slot, 0u);
            record_footprint(r);
            out_shader->vfd_inputs.push_back(
                IoRegBinding{slot, r.encoded_id(), mask, false, false, false});
        }
    }

    // Pre-allocate fixed SysValue registers in global_reserved_mask.
    // FragCoordX and FragCoordY MUST occupy a contiguous low full-register pair (rX.x, rX.y)
    // so SP_REG_PROG_ID_2.XYCOORDREGID populates both X and Y cleanly without inflating footprint.
    // Hardware delivers unsigned 16.4 fixed-point pixel coordinates `(x*16+8, y*16+8)`; keep the
    // raw pair intact in global_reserved_mask so both float [[position]].xy and integer ColorFetch
    // can read them cleanly without clobbering.
    std::unordered_map<uint8_t, ir3::Reg> shared_sysval_reg;
    bool has_fragcoord_sv =
        (fn.stage == ShaderStage::Fragment &&
         (live_fb_fetch_mask != 0u || out_shader->uses_imageblock ||
          out_shader->uses_rog_attachment || out_shader->uses_rog_buffer));
    ir3::Reg fragcoord_hw_rx = ir3::make_full_reg(1u, 0u);
    ir3::Reg fragcoord_hw_ry = ir3::make_full_reg(1u, 1u);
    for (const Inst& ins : fn.insts) {
        if (!ins.dead && ins.op == Op::SysValue &&
            (ins.sysval == SysValueKind::FragCoordX || ins.sysval == SysValueKind::FragCoordY)) {
            has_fragcoord_sv = true;
            break;
        }
    }
    if (has_fragcoord_sv) {
        std::optional<ir3::Reg> fc_x;
        for (uint32_t s = 0u; s + 4u <= 192u; s += 2u) {
            // Require X and Y in the same vec4 or contiguous scalar slots (regid_y = regid_x + 1).
            const uint32_t comp = (s >> 1u) & 0x3u;
            if (comp <= 2u && !global_reserved_mask.test_range(s, 4u)) {
                fc_x = ir3::make_full_reg(static_cast<uint8_t>(s >> 3u), static_cast<uint8_t>(comp));
                break;
            }
        }
        if (!fc_x.has_value() && reg_pressure_err.empty()) {
            reg_pressure_err = "register pressure exceeded 48 full-vec4 limit in " + fn.name;
        }
        fragcoord_hw_rx = fc_x.value_or(ir3::make_full_reg(1u, 0u));
        fragcoord_hw_ry =
            ir3::make_full_reg(fragcoord_hw_rx.num, static_cast<uint8_t>(fragcoord_hw_rx.comp + 1u));
        global_reserved_mask.or_with(mask_for_reg(fragcoord_hw_rx));
        global_reserved_mask.or_with(mask_for_reg(fragcoord_hw_ry));
        record_footprint(fragcoord_hw_rx);
        record_footprint(fragcoord_hw_ry);
        if (fn.stage == ShaderStage::Fragment) {
            out_shader->uses_fragcoord = true;
            out_shader->fragcoord_reg_id = fragcoord_hw_rx.encoded_id();
        }
    }
    bool has_front_facing_sv = false;
    ir3::Reg front_facing_hw_reg = ir3::make_half_reg(0u, 0u);
    for (const Inst& ins : fn.insts) {
        if (!ins.dead && ins.op == Op::SysValue && ins.sysval == SysValueKind::FrontFacing &&
            fn.stage == ShaderStage::Fragment) {
            has_front_facing_sv = true;
            break;
        }
    }
    if (has_front_facing_sv) {
        // Adreno SP_REG_PROG_ID_0.FACEREGID loads a half-precision register: 0=front, -1=back.
        const std::optional<ir3::Reg> hr = find_half_scalar(global_reserved_mask);
        if (!hr.has_value() && reg_pressure_err.empty()) {
            reg_pressure_err = "register pressure exceeded 48 half-vec4 limit in " + fn.name;
        }
        front_facing_hw_reg = hr.value_or(ir3::make_half_reg(2u, 0u));
        global_reserved_mask.or_with(mask_for_reg(front_facing_hw_reg));
        record_footprint(front_facing_hw_reg);
        out_shader->uses_front_facing = true;
        out_shader->front_facing_reg_id = front_facing_hw_reg.encoded_id();
    }
    bool has_fragcoord_zw_sv = false;
    ir3::Reg fragcoord_zw_rx = ir3::make_full_reg(1u, 2u);
    ir3::Reg fragcoord_zw_ry = ir3::make_full_reg(1u, 3u);
    bool has_sample_id_sv = false;
    ir3::Reg sample_id_hw_reg = ir3::make_half_reg(2u, 1u);
    bool has_sample_mask_in_sv = false;
    ir3::Reg sample_mask_in_hw_reg = ir3::make_full_reg(2u, 0u);
    if (fn.stage == ShaderStage::Fragment) {
        for (const Inst& ins : fn.insts) {
            if (ins.dead || ins.op != Op::SysValue) continue;
            if (ins.sysval == SysValueKind::FragCoordZ || ins.sysval == SysValueKind::FragCoordW) {
                has_fragcoord_zw_sv = true;
            } else if (ins.sysval == SysValueKind::SampleId) {
                has_sample_id_sv = true;
            } else if (ins.sysval == SysValueKind::SampleMask ||
                       ins.sysval == SysValueKind::HelperThread) {
                has_sample_mask_in_sv = true;
            }
        }
    }
    if (has_fragcoord_zw_sv) {
        const auto [zx, wy] = alloc_reserved_full_pair();
        fragcoord_zw_rx = zx;
        fragcoord_zw_ry = wy;
        out_shader->uses_fragcoord_zw = true;
        out_shader->fragcoord_zw_reg_id = fragcoord_zw_rx.encoded_id();
    }
    if (has_sample_id_sv) {
        // Adreno SP_REG_PROG_ID_0.SAMPLEID loads a half-precision register (0..samples-1).
        const std::optional<ir3::Reg> hr = find_half_scalar(global_reserved_mask);
        if (!hr.has_value() && reg_pressure_err.empty()) {
            reg_pressure_err = "register pressure exceeded 48 half-vec4 limit in " + fn.name;
        }
        sample_id_hw_reg = hr.value_or(ir3::make_half_reg(2u, 1u));
        global_reserved_mask.or_with(mask_for_reg(sample_id_hw_reg));
        record_footprint(sample_id_hw_reg);
        out_shader->uses_sample_id = true;
        out_shader->sample_id_reg_id = sample_id_hw_reg.encoded_id();
        out_shader->uses_sample_freq = true;
    }
    if (has_sample_mask_in_sv) {
        // Adreno SP_REG_PROG_ID_0.COVREGID loads a full 32-bit sample coverage bitmask (0 for helper lanes).
        const std::optional<ir3::Reg> fr = find_full_scalar(global_reserved_mask, false);
        if (!fr.has_value() && reg_pressure_err.empty()) {
            reg_pressure_err = "register pressure exceeded 48 full-vec4 limit in " + fn.name;
        }
        sample_mask_in_hw_reg = fr.value_or(ir3::make_full_reg(2u, 0u));
        global_reserved_mask.or_with(mask_for_reg(sample_mask_in_hw_reg));
        record_footprint(sample_mask_in_hw_reg);
        out_shader->uses_sample_mask_in = true;
        out_shader->sample_mask_in_reg_id = sample_mask_in_hw_reg.encoded_id();
    }
    // Post-tessellation vertex shaders dereference TessellatedVertex[vertex_id] via VFD vertex_id:
    // reserve a dedicated hardware vertex_id register upfront so RA never clobbers it even when
    // the shader does not also emit an explicit SysValueKind::VertexId instruction.
    ir3::Reg tess_vertex_id_hw_reg = ir3::make_full_reg(0u, 0u);
    bool has_tess_vertex_id_hw = false;
    if (need_tess_vertex_id && fn.stage == ShaderStage::Vertex) {
        const std::optional<ir3::Reg> vr = find_full_scalar(global_reserved_mask, false);
        if (!vr.has_value()) {
            if (reg_pressure_err.empty()) {
                reg_pressure_err = "register pressure exceeded 48 full-vec4 limit in " + fn.name;
            }
        } else {
            tess_vertex_id_hw_reg = *vr;
            has_tess_vertex_id_hw = true;
            shared_sysval_reg[static_cast<uint8_t>(SysValueKind::VertexId)] = tess_vertex_id_hw_reg;
            global_reserved_mask.or_with(mask_for_reg(tess_vertex_id_hw_reg));
            record_footprint(tess_vertex_id_hw_reg);
            out_shader->uses_vertex_id = true;
            out_shader->vertex_id_reg_id = tess_vertex_id_hw_reg.encoded_id();
        }
    }
    for (const Inst& ins : fn.insts) {
        if (ins.dead || ins.op != Op::SysValue || is_converted_frag_sysval(ins)) continue;
        const uint32_t sv_id = ins.id;
        const uint8_t kind_key = static_cast<uint8_t>(ins.sysval);
        if (auto sit = shared_sysval_reg.find(kind_key); sit != shared_sysval_reg.end()) {
            RegAlloc ra{};
            ra.reg = sit->second;
            allocs[sv_id] = ra;
            assigned_mask[sv_id] = mask_for_reg(ra.reg);
            continue;
        }
        const ValueType sv_ty = val_types.count(sv_id) ? val_types.at(sv_id) : ValueType::U32;
        const bool is_vfd_sv =
            (fn.stage == ShaderStage::Vertex) &&
            (ins.sysval == SysValueKind::VertexId || ins.sysval == SysValueKind::InstanceId);
        const bool is_h = !is_vfd_sv && is_half_type(sv_ty);
        const std::optional<ir3::Reg> r =
            is_h ? find_half_scalar(global_reserved_mask)
                 : find_full_scalar(global_reserved_mask, false);
        if (!r.has_value()) {
            if (reg_pressure_err.empty()) {
                reg_pressure_err =
                    std::string("register pressure exceeded 48 ") +
                    (is_h ? "half-vec4" : "full-vec4") + " limit in " + fn.name;
            }
            allocs[sv_id] = RegAlloc{ir3::make_full_reg(0u, 0u), ir3::Reg{}, false, 0u, HazardKind::None};
        } else {
            RegAlloc ra{};
            ra.reg = *r;
            allocs[sv_id] = ra;
            shared_sysval_reg[kind_key] = *r;
            const RegMask rm = mask_for_reg(*r);
            global_reserved_mask.or_with(rm);
            assigned_mask[sv_id] = rm;
            record_footprint(*r);
        }
    }

    // Build dense variable index table, CFG edges, per-instruction Return output uses, and per-BB use/def.
    std::vector<uint32_t> id_by_idx;
    std::vector<uint32_t> idx_dense(dense_cap, UINT32_MAX);
    std::unordered_map<uint32_t, uint32_t> idx_of_id;
    id_by_idx.reserve(var_class.size() + 64u);
    if (dense_cap == 0u) idx_of_id.reserve(var_class.size() + 64u);
    auto get_or_add_var_idx = [&](uint32_t vid) -> uint32_t {
        if (vid == 0u) return UINT32_MAX;
        if (vid < idx_dense.size()) {
            if (idx_dense[vid] != UINT32_MAX) return idx_dense[vid];
            const uint32_t idx = static_cast<uint32_t>(id_by_idx.size());
            id_by_idx.push_back(vid);
            idx_dense[vid] = idx;
            return idx;
        }
        auto it = idx_of_id.find(vid);
        if (it != idx_of_id.end()) return it->second;
        const uint32_t idx = static_cast<uint32_t>(id_by_idx.size());
        id_by_idx.push_back(vid);
        idx_of_id.emplace(vid, idx);
        return idx;
    };
    auto find_var_idx = [&](uint32_t vid) noexcept -> uint32_t {
        if (vid == 0u) return UINT32_MAX;
        if (vid < idx_dense.size()) return idx_dense[vid];
        auto it = idx_of_id.find(vid);
        return it != idx_of_id.end() ? it->second : UINT32_MAX;
    };
    for (const auto& [vid, vc] : var_class) {
        (void)vc;
        (void)get_or_add_var_idx(vid);
    }
    for (uint32_t vin : vertex_stage_in_ids) (void)get_or_add_var_idx(vin);
    for (const auto& [vid, rm] : assigned_mask) {
        (void)rm;
        (void)get_or_add_var_idx(vid);
    }

    auto for_each_ray_def = [&](const Inst& ins, auto&& cb) {
        const std::array<uint32_t, 5> defs = {
            ins.vector_defs[0], ins.vector_defs[1], ins.vector_defs[2],
            ins.vector_defs[3], ins.vector_def4};
        for (uint32_t lid : defs) {
            if (lid != 0u) cb(canon(lid));
        }
        if (ins.id != 0u && ins.type != ValueType::Void && ins.id != ins.vector_defs[0]) {
            cb(canon(ins.id));
        }
    };

    std::unordered_map<size_t, std::vector<uint32_t>> return_uses;
    std::vector<uint32_t> bb_def_stamp;
    uint32_t cur_stamp = 0u;
    for (size_t b = 0; b < bbs.size(); ++b) {
        BasicBlockInfo& bb = bbs[b];
        ++cur_stamp;
        bool terminated = false;
        std::vector<uint32_t> pending_stage_out_vals;
        auto mark_use = [&](uint32_t cv) {
            const uint32_t vi = get_or_add_var_idx(cv);
            if (vi == UINT32_MAX) return;
            if (vi >= bb_def_stamp.size()) bb_def_stamp.resize(vi + 1u, 0u);
            if (bb_def_stamp[vi] != cur_stamp) bb.use_idx.push_back(vi);
        };
        for (size_t i = bb.start; i <= bb.end; ++i) {
            const Inst& ins = fn.insts[i];
            if (ins.dead) continue;
            if (ins.op == Op::Mov && ins.aux_id == 0u && multi_def_skip_mov.count(ins.id) != 0u) {
                continue;
            }
            for (uint32_t op_id : ins.operands) {
                const uint32_t cv = canon(op_id);
                if (cv != 0u) mark_use(cv);
            }
            if (ins.op == Op::StageOutput && !ins.operands.empty()) {
                pending_stage_out_vals.push_back(ins.operands[0]);
            } else if (ins.op == Op::Return) {
                auto& rvec = return_uses[i];
                for (uint32_t ov : pending_stage_out_vals) {
                    const uint32_t cv = canon(ov);
                    if (cv == 0u) continue;
                    rvec.push_back(cv);
                    mark_use(cv);
                }
                pending_stage_out_vals.clear();
                terminated = true;
            } else if (ins.op == Op::Branch) {
                if (auto sit = lbl_to_bb.find(ins.aux_id); sit != lbl_to_bb.end()) {
                    bb.succs.push_back(sit->second);
                }
                terminated = true;
            } else if (ins.op == Op::CondBranch) {
                if (auto sit = lbl_to_bb.find(ins.param_index); sit != lbl_to_bb.end()) {
                    bb.succs.push_back(sit->second);
                }
                if (auto fit = lbl_to_bb.find(ins.aux_id); fit != lbl_to_bb.end()) {
                    bb.succs.push_back(fit->second);
                }
                terminated = true;
            }

            if (ins.op == Op::RayIntersect) {
                for_each_ray_def(ins, [&](uint32_t dv) {
                    if (dv == 0u) return;
                    const uint32_t vi = get_or_add_var_idx(dv);
                    if (vi != UINT32_MAX) {
                        if (vi >= bb_def_stamp.size()) bb_def_stamp.resize(vi + 1u, 0u);
                        bb_def_stamp[vi] = cur_stamp;
                        bb.def_idx.push_back(vi);
                    }
                });
                continue;
            }
            uint32_t def_v = 0u;
            if (ins.op == Op::Mov && ins.aux_id != 0u) {
                def_v = canon(ins.aux_id);
            } else if (is_tex_vec4_op(ins.op) || has_multi_def_lanes(ins)) {
                def_v = ins.id;
            } else if ((ins.op == Op::StageInput && fn.stage == ShaderStage::Vertex) ||
                       (ins.op == Op::SysValue && !is_converted_frag_sysval(ins)) ||
                       (ins.op == Op::PtrAddImm && ins.offset_bytes == 0)) {
                def_v = 0u;
            } else if (ins.type != ValueType::Void) {
                def_v = canon(ins.id);
            }
            if (def_v != 0u) {
                const uint32_t vi = get_or_add_var_idx(def_v);
                if (vi != UINT32_MAX) {
                    if (vi >= bb_def_stamp.size()) bb_def_stamp.resize(vi + 1u, 0u);
                    bb_def_stamp[vi] = cur_stamp;
                    bb.def_idx.push_back(vi);
                }
            }
        }
        if (!terminated && b + 1u < bbs.size()) {
            bb.succs.push_back(b + 1u);
        }
    }

    // Backwards iterative CFG dataflow liveness fixed-point using dense bitsets.
    const size_t num_vars = id_by_idx.size();
    const size_t bit_words = (num_vars + 63u) / 64u;
    std::vector<uint64_t> use_bits(bbs.size() * bit_words, 0ull);
    std::vector<uint64_t> def_bits(bbs.size() * bit_words, 0ull);
    std::vector<uint64_t> live_in(bbs.size() * bit_words, 0ull);
    std::vector<uint64_t> live_out(bbs.size() * bit_words, 0ull);
    for (size_t b = 0; b < bbs.size(); ++b) {
        const size_t base = b * bit_words;
        for (uint32_t vi : bbs[b].use_idx) use_bits[base + (vi >> 6u)] |= (1ull << (vi & 63u));
        for (uint32_t vi : bbs[b].def_idx) def_bits[base + (vi >> 6u)] |= (1ull << (vi & 63u));
    }
    // Context-sensitive liveness for low-PC single-copy outlined helper trampolines:
    // prevent caller live sets at call site `j` from leaking backward through a shared
    // helper into unrelated call site `i`, while still ensuring every def and scratch temp
    // inside the helper interferes with every variable live across ANY call site.
    std::vector<size_t> helper_of_bb(bbs.size(), SIZE_MAX);
    std::vector<size_t> helper_entry_bb;
    std::vector<uint64_t> helper_out_bits;
    std::vector<std::pair<size_t, size_t>> call_site_info(bbs.size(), {SIZE_MAX, SIZE_MAX});
    std::vector<std::vector<std::pair<size_t, size_t>>> helper_call_sites;
    bool use_cs_helper_liveness = false;
    if (!fn.outlined_helpers.empty() && bit_words > 0u && !bbs.empty() &&
        bbs[0].succs.size() == 1u && bbs[0].succs[0] > 0u) {
        const size_t main_entry_bb = bbs[0].succs[0];
        const size_t nh = fn.outlined_helpers.size();
        helper_entry_bb.resize(nh, SIZE_MAX);
        std::vector<std::unordered_set<size_t>> helper_ret_bbs(nh);
        bool layout_ok = true;
        for (size_t h = 0u; h < nh; ++h) {
            auto eit = lbl_to_bb.find(fn.outlined_helpers[h].entry_label);
            if (eit == lbl_to_bb.end() || eit->second == 0u || eit->second >= main_entry_bb) {
                layout_ok = false;
                break;
            }
            if (h > 0u && eit->second <= helper_entry_bb[h - 1u]) {
                layout_ok = false;
                break;
            }
            helper_entry_bb[h] = eit->second;
            for (uint32_t rlbl : fn.outlined_helpers[h].return_labels) {
                if (auto rit = lbl_to_bb.find(rlbl); rit != lbl_to_bb.end()) {
                    helper_ret_bbs[h].insert(rit->second);
                }
            }
        }
        if (layout_ok) {
            for (size_t h = 0u; h < nh; ++h) {
                const size_t end_b = (h + 1u < nh) ? helper_entry_bb[h + 1u] : main_entry_bb;
                for (size_t b = helper_entry_bb[h]; b < end_b; ++b) {
                    helper_of_bb[b] = h;
                }
            }
            std::unordered_map<size_t, size_t> entry_bb_to_h;
            for (size_t h = 0u; h < nh; ++h) entry_bb_to_h[helper_entry_bb[h]] = h;
            helper_call_sites.resize(nh);
            for (size_t b = 0u; b < bbs.size(); ++b) {
                for (size_t succ : bbs[b].succs) {
                    auto hit = entry_bb_to_h.find(succ);
                    if (hit == entry_bb_to_h.end()) continue;
                    const size_t h = hit->second;
                    if (helper_of_bb[b] != SIZE_MAX) {
                        layout_ok = false;
                        break;
                    }
                    if (bbs[b].succs.size() == 1u && b + 1u < bbs.size() &&
                        helper_ret_bbs[h].count(b + 1u) != 0u) {
                        call_site_info[b] = {h, b + 1u};
                        helper_call_sites[h].emplace_back(b, b + 1u);
                    } else {
                        layout_ok = false;
                        break;
                    }
                }
                if (!layout_ok) break;
            }
            if (layout_ok) {
                helper_out_bits.assign(nh * bit_words, 0ull);
                for (size_t h = 0u; h < nh; ++h) {
                    for (uint32_t ov : fn.outlined_helpers[h].out_vregs) {
                        const uint32_t vi = find_var_idx(canon(ov));
                        if (vi != UINT32_MAX) {
                            helper_out_bits[h * bit_words + (vi >> 6u)] |= (1ull << (vi & 63u));
                        }
                    }
                }
                use_cs_helper_liveness = true;
            } else {
                std::fill(helper_of_bb.begin(), helper_of_bb.end(), SIZE_MAX);
                std::fill(call_site_info.begin(), call_site_info.end(),
                          std::pair<size_t, size_t>{SIZE_MAX, SIZE_MAX});
            }
        }
    }

    auto solve_cfg_liveness = [&]() {
        bool liveness_changed = (bit_words > 0u);
        while (liveness_changed) {
            liveness_changed = false;
            for (size_t bi = bbs.size(); bi-- > 0u;) {
                const size_t base = bi * bit_words;
                if (use_cs_helper_liveness && helper_of_bb[bi] != SIZE_MAX) {
                    const size_t h = helper_of_bb[bi];
                    const size_t obase = h * bit_words;
                    for (size_t succ : bbs[bi].succs) {
                        const size_t sbase = succ * bit_words;
                        if (helper_of_bb[succ] == h) {
                            for (size_t w = 0u; w < bit_words; ++w) {
                                const uint64_t nw = live_out[base + w] | live_in[sbase + w];
                                if (nw != live_out[base + w]) {
                                    live_out[base + w] = nw;
                                    liveness_changed = true;
                                }
                            }
                        } else {
                            // Return edge from helper dispatch to caller continuation:
                            // only propagate helper output vregs back into the helper body.
                            for (size_t w = 0u; w < bit_words; ++w) {
                                const uint64_t nw =
                                    live_out[base + w] |
                                    (live_in[sbase + w] & helper_out_bits[obase + w]);
                                if (nw != live_out[base + w]) {
                                    live_out[base + w] = nw;
                                    liveness_changed = true;
                                }
                            }
                        }
                    }
                } else if (use_cs_helper_liveness && call_site_info[bi].first != SIZE_MAX) {
                    const size_t h = call_site_info[bi].first;
                    const size_t ret_bb = call_site_info[bi].second;
                    const size_t ebase = helper_entry_bb[h] * bit_words;
                    const size_t rbase = ret_bb * bit_words;
                    const size_t obase = h * bit_words;
                    for (size_t w = 0u; w < bit_words; ++w) {
                        const uint64_t nw =
                            live_out[base + w] | live_in[ebase + w] |
                            (live_in[rbase + w] & ~helper_out_bits[obase + w]);
                        if (nw != live_out[base + w]) {
                            live_out[base + w] = nw;
                            liveness_changed = true;
                        }
                    }
                } else {
                    for (size_t succ : bbs[bi].succs) {
                        const size_t sbase = succ * bit_words;
                        for (size_t w = 0u; w < bit_words; ++w) {
                            const uint64_t nw = live_out[base + w] | live_in[sbase + w];
                            if (nw != live_out[base + w]) {
                                live_out[base + w] = nw;
                                liveness_changed = true;
                            }
                        }
                    }
                }
                for (size_t w = 0u; w < bit_words; ++w) {
                    const uint64_t nw = use_bits[base + w] | (live_out[base + w] & ~def_bits[base + w]);
                    if (nw != live_in[base + w]) {
                        live_in[base + w] = nw;
                        liveness_changed = true;
                    }
                }
            }
        }
    };
    solve_cfg_liveness();

    // Dead PHI-store elimination (including dead helper-return / scalarized-alloca zero-inits
    // immediately overwritten before any read, e.g. 4 dead `mov 0x0` before `sam (xyzw)`!).
    // An `Op::Mov` with `aux_id != 0` whose canonical target is NOT live immediately after it
    // (and whose own `ins.id` is never read directly) is 100% provably dead across the whole CFG.
    if (bit_words > 0u) {
        std::unordered_set<uint32_t> direct_id_uses;
        for (const Inst& ins : fn.insts) {
            if (ins.dead) continue;
            for (uint32_t op_id : ins.operands) direct_id_uses.insert(op_id);
        }
        for (int dse_pass = 0; dse_pass < 4; ++dse_pass) {
            bool killed_any = false;
            std::vector<uint64_t> dse_live(bit_words, 0ull);
            for (size_t b = 0u; b < bbs.size(); ++b) {
                const BasicBlockInfo& bb = bbs[b];
                std::memcpy(dse_live.data(), &live_out[b * bit_words], bit_words * sizeof(uint64_t));
                for (size_t i = bb.end + 1u; i-- > bb.start;) {
                    Inst& ins = fn.insts[i];
                    if (ins.dead) continue;
                    if (ins.op == Op::Mov && ins.aux_id != 0u && direct_id_uses.count(ins.id) == 0u) {
                        const uint32_t def_i = find_var_idx(canon(ins.aux_id));
                        if (def_i != UINT32_MAX &&
                            ((dse_live[def_i >> 6u] >> (def_i & 63u)) & 1ull) == 0ull) {
                            ins.dead = true;
                            killed_any = true;
                            continue;
                        }
                    }
                    if (ins.op == Op::Mov && ins.aux_id == 0u && multi_def_skip_mov.count(ins.id) != 0u) {
                        continue;
                    }
                    if (ins.op == Op::RayIntersect) {
                        for_each_ray_def(ins, [&](uint32_t dv) {
                            const uint32_t def_i = find_var_idx(dv);
                            if (def_i != UINT32_MAX) {
                                dse_live[def_i >> 6u] &= ~(1ull << (def_i & 63u));
                            }
                        });
                    } else {
                        uint32_t dv = 0u;
                        if (ins.op == Op::Mov && ins.aux_id != 0u) {
                            dv = canon(ins.aux_id);
                        } else if (is_tex_vec4_op(ins.op) || has_multi_def_lanes(ins)) {
                            dv = ins.id;
                        } else if ((ins.op == Op::StageInput && fn.stage == ShaderStage::Vertex) ||
                                   (ins.op == Op::SysValue && !is_converted_frag_sysval(ins)) ||
                                   (ins.op == Op::PtrAddImm && ins.offset_bytes == 0)) {
                            dv = 0u;
                        } else if (ins.type != ValueType::Void) {
                            dv = canon(ins.id);
                        }
                        const uint32_t def_i = find_var_idx(dv);
                        if (def_i != UINT32_MAX) {
                            dse_live[def_i >> 6u] &= ~(1ull << (def_i & 63u));
                        }
                    }
                    for (uint32_t op_id : ins.operands) {
                        const uint32_t ui = find_var_idx(canon(op_id));
                        if (ui != UINT32_MAX) dse_live[ui >> 6u] |= (1ull << (ui & 63u));
                    }
                    if (ins.op == Op::Return) {
                        if (auto rit = return_uses.find(i); rit != return_uses.end()) {
                            for (uint32_t cv : rit->second) {
                                const uint32_t ui = find_var_idx(cv);
                                if (ui != UINT32_MAX) dse_live[ui >> 6u] |= (1ull << (ui & 63u));
                            }
                        }
                    }
                }
            }
            if (!killed_any) break;
            // Rebuild per-BB use/def bitsets and re-solve CFG liveness so killed operands stop
            // interfering with live registers.
            std::fill(use_bits.begin(), use_bits.end(), 0ull);
            std::fill(def_bits.begin(), def_bits.end(), 0ull);
            std::fill(live_in.begin(), live_in.end(), 0ull);
            std::fill(live_out.begin(), live_out.end(), 0ull);
            for (size_t b = 0u; b < bbs.size(); ++b) {
                const BasicBlockInfo& bb = bbs[b];
                const size_t base = b * bit_words;
                for (size_t i = bb.start; i <= bb.end; ++i) {
                    const Inst& ins = fn.insts[i];
                    if (ins.dead) continue;
                    auto mark_u = [&](uint32_t cv) {
                        const uint32_t vi = find_var_idx(cv);
                        if (vi != UINT32_MAX &&
                            ((def_bits[base + (vi >> 6u)] >> (vi & 63u)) & 1ull) == 0ull) {
                            use_bits[base + (vi >> 6u)] |= (1ull << (vi & 63u));
                        }
                    };
                    if (ins.op == Op::Mov && ins.aux_id == 0u && multi_def_skip_mov.count(ins.id) != 0u) {
                        continue;
                    }
                    for (uint32_t op_id : ins.operands) mark_u(canon(op_id));
                    if (ins.op == Op::Return) {
                        if (auto rit = return_uses.find(i); rit != return_uses.end()) {
                            for (uint32_t cv : rit->second) mark_u(cv);
                        }
                    }
                    if (ins.op == Op::RayIntersect) {
                        for_each_ray_def(ins, [&](uint32_t dv) {
                            const uint32_t di = find_var_idx(dv);
                            if (di != UINT32_MAX) def_bits[base + (di >> 6u)] |= (1ull << (di & 63u));
                        });
                    } else {
                        uint32_t dv = 0u;
                        if (ins.op == Op::Mov && ins.aux_id != 0u) {
                            dv = canon(ins.aux_id);
                        } else if (is_tex_vec4_op(ins.op) || has_multi_def_lanes(ins)) {
                            dv = ins.id;
                        } else if ((ins.op == Op::StageInput && fn.stage == ShaderStage::Vertex) ||
                                   (ins.op == Op::SysValue && !is_converted_frag_sysval(ins)) ||
                                   (ins.op == Op::PtrAddImm && ins.offset_bytes == 0)) {
                            dv = 0u;
                        } else if (ins.type != ValueType::Void) {
                            dv = canon(ins.id);
                        }
                        const uint32_t di = find_var_idx(dv);
                        if (di != UINT32_MAX) def_bits[base + (di >> 6u)] |= (1ull << (di & 63u));
                    }
                }
            }
            solve_cfg_liveness();
        }
    }

    // Pass 2A/2B/2C: Exact bitset-deduplicated graph coloring for <= 4096 vars, and
    // O(N log N) 2-pass linear-scan interval RA fallback for > 4096 vars (eliminating
    // O(N^2 log N) duplicate-edge blowup and >2.4 GB RAM spikes on huge shaders!).
    auto get_insn_def_uses = [&](size_t idx, std::vector<uint32_t>& defs, std::vector<uint32_t>& uses) {
        uses.clear();
        defs.clear();
        const Inst& ins = fn.insts[idx];
        if (ins.dead) return;
        if (ins.op == Op::Mov && ins.aux_id == 0u && multi_def_skip_mov.count(ins.id) != 0u) {
            return;
        }
        for (uint32_t op_id : ins.operands) {
            const uint32_t cv = canon(op_id);
            if (cv != 0u) uses.push_back(cv);
        }
        if (ins.op == Op::Return) {
            if (auto rit = return_uses.find(idx); rit != return_uses.end()) {
                for (uint32_t cv : rit->second) uses.push_back(cv);
            }
        }
        if (ins.op == Op::RayIntersect) {
            for_each_ray_def(ins, [&](uint32_t dv) {
                if (dv != 0u) defs.push_back(dv);
            });
            return;
        }
        uint32_t def_v = 0u;
        if (ins.op == Op::Mov && ins.aux_id != 0u) {
            def_v = canon(ins.aux_id);
        } else if (is_tex_vec4_op(ins.op) || has_multi_def_lanes(ins)) {
            def_v = ins.id;
        } else if ((ins.op == Op::StageInput && fn.stage == ShaderStage::Vertex) ||
                   (ins.op == Op::SysValue && !is_converted_frag_sysval(ins)) ||
                   (ins.op == Op::PtrAddImm && ins.offset_bytes == 0)) {
            def_v = 0u;
        } else if (ins.type != ValueType::Void) {
            def_v = canon(ins.id);
        }
        if (def_v != 0u) defs.push_back(def_v);
    };

    std::vector<uint32_t> tmp_defs;
    std::vector<uint32_t> tmp_uses;
    std::vector<uint64_t> live(bit_words, 0ull);
    std::vector<uint32_t> vin_indices;
    vin_indices.reserve(vertex_stage_in_ids.size());
    for (uint32_t vin : vertex_stage_in_ids) {
        const uint32_t vi = find_var_idx(vin);
        if (vi != UINT32_MAX) vin_indices.push_back(vi);
    }

    // Compute exact union of caller passthrough variables per outlined helper:
    // any variable live across ANY call site `i` of helper `h` (`live_out[C_i] & live_in[R_i] & ~out_vregs[h]`)
    // must interfere with every def and scratch temp inside `h`, WITHOUT interfering with variables
    // that are only live at OTHER call sites `j != i`.
    std::vector<uint64_t> helper_passthrough;
    if (use_cs_helper_liveness && bit_words > 0u) {
        const size_t nh = fn.outlined_helpers.size();
        helper_passthrough.assign(nh * bit_words, 0ull);
        for (size_t h = 0u; h < nh; ++h) {
            const size_t pbase = h * bit_words;
            for (const auto& [call_bb, ret_bb] : helper_call_sites[h]) {
                const size_t cbase = call_bb * bit_words;
                const size_t rbase = ret_bb * bit_words;
                for (size_t w = 0u; w < bit_words; ++w) {
                    helper_passthrough[pbase + w] |=
                        (live_out[cbase + w] & live_in[rbase + w] & ~helper_out_bits[pbase + w]);
                }
            }
        }
    }

    std::vector<RegMask> assigned_mask_by_idx(num_vars);
    std::vector<uint8_t> has_assigned_by_idx(num_vars, 0u);
    for (const auto& [vid, rm] : assigned_mask) {
        const uint32_t vi = find_var_idx(vid);
        if (vi != UINT32_MAX) {
            assigned_mask_by_idx[vi] = rm;
            has_assigned_by_idx[vi] = 1u;
        }
    }

    auto alloc_var_from_busy = [&](uint32_t vid, uint32_t vi, VarClass vc, const RegMask& busy) {
        RegAlloc ra{};
        RegMask used{};
        bool ok = false;
        switch (vc) {
            case VarClass::HalfScalar: {
                if (auto r = find_half_scalar(busy); r.has_value()) {
                    ra.reg = *r;
                    used = mask_for_reg(*r);
                    record_footprint(*r);
                    ok = true;
                }
                break;
            }
            case VarClass::FullScalar: {
                if (auto r = find_full_scalar(busy, prefer_high); r.has_value()) {
                    ra.reg = *r;
                    used = mask_for_reg(*r);
                    record_footprint(*r);
                    ok = true;
                }
                break;
            }
            case VarClass::FullPtr64: {
                if (auto p = find_full_vec2(busy, prefer_high); p.has_value()) {
                    ra.reg = p->first;
                    ra.hi_reg = p->second;
                    used = mask_for_ptr(p->first, p->second);
                    record_footprint(p->first);
                    record_footprint(p->second);
                    ok = true;
                }
                break;
            }
            case VarClass::HalfVec4: {
                if (auto r = find_half_vec4(busy); r.has_value()) {
                    ra.reg = *r;
                    used = mask_for_vec4(*r);
                    record_footprint(*r);
                    ok = true;
                }
                break;
            }
            case VarClass::FullVec4: {
                if (auto r = find_full_vec4(busy, prefer_high); r.has_value()) {
                    ra.reg = *r;
                    used = mask_for_vec4(*r);
                    record_footprint(*r);
                    ok = true;
                }
                break;
            }
        }
        if (!ok) {
            const bool is_h = (vc == VarClass::HalfScalar || vc == VarClass::HalfVec4);
            if (reg_pressure_err.empty()) {
                reg_pressure_err =
                    std::string("register pressure exceeded 48 ") +
                    (is_h ? "half-vec4" : "full-vec4") + " limit in " + fn.name;
            }
            ra.reg = is_h ? ir3::make_half_reg(0u, 0u) : ir3::make_full_reg(0u, 0u);
            if (vc == VarClass::FullPtr64) ra.hi_reg = ir3::make_full_reg(0u, 1u);
        }
        allocs[vid] = ra;
        assigned_mask[vid] = used;
        if (vi != UINT32_MAX) {
            assigned_mask_by_idx[vi] = used;
            has_assigned_by_idx[vi] = 1u;
        }
    };

    const bool use_linear_scan_ra = (num_vars > 16384u);
    std::vector<uint32_t> ls_iv_start;
    std::vector<uint32_t> ls_iv_end;

    if (!use_linear_scan_ra) {
        std::vector<uint64_t> adj_bits;
        if (bit_words > 0u) {
            adj_bits.assign(num_vars * bit_words, 0ull);
        }
        auto add_edge_bit = [&](uint32_t a, uint32_t b) noexcept {
            if (a == UINT32_MAX || b == UINT32_MAX || a == b || adj_bits.empty()) return;
            adj_bits[static_cast<size_t>(a) * bit_words + (b >> 6u)] |= (1ull << (b & 63u));
        };

        for (size_t b = 0; b < bbs.size(); ++b) {
            const BasicBlockInfo& bb = bbs[b];
            const size_t bh = use_cs_helper_liveness ? helper_of_bb[b] : SIZE_MAX;
            const uint64_t* pt_ptr =
                (bh != SIZE_MAX && !helper_passthrough.empty()) ? &helper_passthrough[bh * bit_words]
                                                                : nullptr;
            if (bit_words > 0u) {
                std::memcpy(live.data(), &live_out[b * bit_words], bit_words * sizeof(uint64_t));
            }
            for (size_t i = bb.end + 1u; i-- > bb.start;) {
                get_insn_def_uses(i, tmp_defs, tmp_uses);
                const Inst& ins = fn.insts[i];
                if (ins.dead) continue;
                const bool early_clobber =
                    ((ins.type == ValueType::Ptr64 &&
                      (ins.op == Op::Mov || ins.op == Op::Select || ins.op == Op::PtrAdd ||
                       ins.op == Op::PtrAddImm)) ||
                     ins.op == Op::LoadGlobal || ins.op == Op::LoadLocal ||
                     ins.op == Op::AtomicGlobal || ins.op == Op::AtomicLocal ||
                     ins.op == Op::AtomicImage || ins.op == Op::RayIntersect);
                for (size_t di_a = 0u; di_a < tmp_defs.size(); ++di_a) {
                    const uint32_t def_i = find_var_idx(tmp_defs[di_a]);
                    if (def_i == UINT32_MAX) continue;
                    for (size_t di_b = di_a + 1u; di_b < tmp_defs.size(); ++di_b) {
                        add_edge_bit(def_i, find_var_idx(tmp_defs[di_b]));
                    }
                    if (early_clobber) {
                        for (uint32_t u : tmp_uses) add_edge_bit(def_i, find_var_idx(u));
                    }
                    if (bit_words > 0u) {
                        uint64_t* row = &adj_bits[static_cast<size_t>(def_i) * bit_words];
                        if (pt_ptr) {
                            for (size_t w = 0u; w < bit_words; ++w) row[w] |= (live[w] | pt_ptr[w]);
                        } else {
                            for (size_t w = 0u; w < bit_words; ++w) row[w] |= live[w];
                        }
                    }
                }
                for (uint32_t dv : tmp_defs) {
                    const uint32_t def_i = find_var_idx(dv);
                    if (def_i != UINT32_MAX) live[def_i >> 6u] &= ~(1ull << (def_i & 63u));
                }
                for (uint32_t u : tmp_uses) {
                    const uint32_t ui = find_var_idx(u);
                    if (ui != UINT32_MAX) live[ui >> 6u] |= (1ull << (ui & 63u));
                }
            }
            if (b == 0u && bit_words > 0u) {
                for (uint32_t vin_i : vin_indices) {
                    if (vin_i == UINT32_MAX) continue;
                    uint64_t* row = &adj_bits[static_cast<size_t>(vin_i) * bit_words];
                    for (size_t w = 0u; w < bit_words; ++w) row[w] |= live[w];
                }
                for (size_t w = 0u; w < bit_words; ++w) {
                    uint64_t bits = live[w];
                    while (bits != 0ull) {
                        const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
                        bits &= (bits - 1ull);
                        const uint32_t p = static_cast<uint32_t>(w * 64u + bit);
                        uint64_t* row = &adj_bits[static_cast<size_t>(p) * bit_words];
                        for (size_t w2 = w; w2 < bit_words; ++w2) row[w2] |= live[w2];
                    }
                }
            }
        }

        // Symmetrize `adj_bits` once and clear self-loops so every row holds exact degree + neighbors.
        if (bit_words > 0u) {
            for (uint32_t a = 0u; a < num_vars; ++a) {
                uint64_t* row = &adj_bits[static_cast<size_t>(a) * bit_words];
                row[a >> 6u] &= ~(1ull << (a & 63u));
                const uint64_t ma = 1ull << (a & 63u);
                const size_t aw = a >> 6u;
                for (size_t w = 0u; w < bit_words; ++w) {
                    uint64_t bits = row[w];
                    while (bits != 0ull) {
                        const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
                        bits &= (bits - 1ull);
                        const uint32_t nb = static_cast<uint32_t>(w * 64u + bit);
                        uint64_t& dst = adj_bits[static_cast<size_t>(nb) * bit_words + aw];
                        if ((dst & ma) == 0ull) dst |= ma;
                    }
                }
            }
        }

        // Pass 2B: Greedy widest-first, highest-degree-first MERGEDREGS=1 graph coloring.
        struct ColorItem {
            uint32_t vid = 0u;
            uint32_t idx = UINT32_MAX;
            uint32_t prio = 0u;
            size_t deg = 0u;
            VarClass vc = VarClass::FullScalar;
        };
        std::vector<uint64_t> assigned_bits(bit_words, 0ull);
        for (uint32_t vi = 0u; vi < num_vars; ++vi) {
            if (has_assigned_by_idx[vi]) assigned_bits[vi >> 6u] |= (1ull << (vi & 63u));
        }
        std::vector<ColorItem> vars_to_color;
        vars_to_color.reserve(var_class.size());
        for (const auto& [vid, vc] : var_class) {
            const uint32_t vi = find_var_idx(vid);
            if (vi == UINT32_MAX || !has_assigned_by_idx[vi]) {
                size_t deg = 0u;
                if (vi != UINT32_MAX && bit_words > 0u) {
                    const uint64_t* row = &adj_bits[static_cast<size_t>(vi) * bit_words];
                    for (size_t w = 0u; w < bit_words; ++w) {
                        deg += static_cast<size_t>(__builtin_popcountll(row[w]));
                    }
                }
                vars_to_color.push_back(ColorItem{vid, vi, var_class_priority(vc), deg, vc});
            }
        }
        std::sort(vars_to_color.begin(), vars_to_color.end(), [](const ColorItem& a, const ColorItem& b) {
            if (a.prio != b.prio) return a.prio > b.prio;
            if (a.deg != b.deg) return a.deg > b.deg;
            return a.vid < b.vid;
        });

        for (const ColorItem& item : vars_to_color) {
            RegMask busy = global_reserved_mask;
            if (item.idx != UINT32_MAX && bit_words > 0u) {
                const uint64_t* row = &adj_bits[static_cast<size_t>(item.idx) * bit_words];
                for (size_t w = 0u; w < bit_words; ++w) {
                    uint64_t bits = row[w] & assigned_bits[w];
                    while (bits != 0ull) {
                        const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
                        bits &= (bits - 1ull);
                        busy.or_with(assigned_mask_by_idx[w * 64u + bit]);
                    }
                }
            }
            alloc_var_from_busy(item.vid, item.idx, item.vc, busy);
            if (item.idx != UINT32_MAX && has_assigned_by_idx[item.idx]) {
                assigned_bits[item.idx >> 6u] |= (1ull << (item.idx & 63u));
            }
        }
    } else {
        // O(N log N) 2-pass Linear-Scan Interval Register Allocator for large shaders (> 4096 vars).
        // Half-step coordinates: `2*i` = instruction use / early-clobber def, `2*i + 1` = normal def.
        ls_iv_start.assign(num_vars, UINT32_MAX);
        ls_iv_end.assign(num_vars, 0u);
        auto extend_iv = [&](uint32_t vi, uint32_t lo, uint32_t hi) noexcept {
            if (vi >= num_vars) return;
            if (lo < ls_iv_start[vi]) ls_iv_start[vi] = lo;
            if (hi > ls_iv_end[vi]) ls_iv_end[vi] = hi;
        };

        for (uint32_t vin_i : vin_indices) {
            extend_iv(vin_i, 0u, 0u);
        }
        for (size_t b = 0u; b < bbs.size(); ++b) {
            const uint32_t bb_lo = static_cast<uint32_t>(2u * bbs[b].start);
            const uint32_t bb_hi = static_cast<uint32_t>(2u * bbs[b].end + 1u);
            const size_t base = b * bit_words;
            for (size_t w = 0u; w < bit_words; ++w) {
                uint64_t in_bits = live_in[base + w];
                while (in_bits != 0ull) {
                    const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(in_bits));
                    in_bits &= (in_bits - 1ull);
                    extend_iv(static_cast<uint32_t>(w * 64u + bit), bb_lo, bb_lo);
                }
                uint64_t out_bits = live_out[base + w];
                while (out_bits != 0ull) {
                    const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(out_bits));
                    out_bits &= (out_bits - 1ull);
                    extend_iv(static_cast<uint32_t>(w * 64u + bit), bb_hi, bb_hi);
                }
            }
            const size_t bh = use_cs_helper_liveness ? helper_of_bb[b] : SIZE_MAX;
            if (bh != SIZE_MAX && !helper_passthrough.empty()) {
                const size_t pbase = bh * bit_words;
                for (size_t w = 0u; w < bit_words; ++w) {
                    uint64_t pt_bits = helper_passthrough[pbase + w];
                    while (pt_bits != 0ull) {
                        const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(pt_bits));
                        pt_bits &= (pt_bits - 1ull);
                        extend_iv(static_cast<uint32_t>(w * 64u + bit), bb_lo, bb_hi);
                    }
                }
            }
        }
        for (size_t i = 0u; i < fn.insts.size(); ++i) {
            get_insn_def_uses(i, tmp_defs, tmp_uses);
            const Inst& ins = fn.insts[i];
            if (ins.dead) continue;
            const uint32_t use_pos = static_cast<uint32_t>(2u * i);
            const uint32_t def_pos_normal = static_cast<uint32_t>(2u * i + 1u);
            const bool early_clobber =
                ((ins.type == ValueType::Ptr64 &&
                  (ins.op == Op::Mov || ins.op == Op::Select || ins.op == Op::PtrAdd ||
                   ins.op == Op::PtrAddImm)) ||
                 ins.op == Op::LoadGlobal || ins.op == Op::LoadLocal ||
                 ins.op == Op::AtomicGlobal || ins.op == Op::AtomicLocal ||
                 ins.op == Op::AtomicImage || ins.op == Op::RayIntersect);
            for (uint32_t dv : tmp_defs) {
                const uint32_t def_i = find_var_idx(dv);
                if (def_i != UINT32_MAX) {
                    extend_iv(def_i, early_clobber ? use_pos : def_pos_normal, def_pos_normal);
                }
            }
            for (uint32_t u : tmp_uses) {
                const uint32_t ui = find_var_idx(u);
                if (ui != UINT32_MAX) extend_iv(ui, use_pos, use_pos);
            }
        }

        auto run_linear_scan_pass = [&](bool half_pass) {
            struct LsItem {
                uint32_t start = 0u;
                uint32_t end = 0u;
                uint32_t vid = 0u;
                uint32_t vi = UINT32_MAX;
                uint32_t prio = 0u;
                VarClass vc = VarClass::FullScalar;
                bool fixed = false;
            };
            std::vector<LsItem> items;
            items.reserve(num_vars);
            for (uint32_t vi = 0u; vi < num_vars; ++vi) {
                if (has_assigned_by_idx[vi] && ls_iv_start[vi] <= ls_iv_end[vi]) {
                    items.push_back(LsItem{ls_iv_start[vi], ls_iv_end[vi], id_by_idx[vi], vi,
                                           100u, VarClass::FullScalar, true});
                }
            }
            for (const auto& [vid, vc] : var_class) {
                const bool is_h = (vc == VarClass::HalfScalar || vc == VarClass::HalfVec4);
                if (is_h != half_pass) continue;
                const uint32_t vi = find_var_idx(vid);
                if (vi != UINT32_MAX && has_assigned_by_idx[vi]) continue;
                const uint32_t st = (vi != UINT32_MAX && ls_iv_start[vi] <= ls_iv_end[vi])
                                        ? ls_iv_start[vi]
                                        : 0u;
                const uint32_t en = (vi != UINT32_MAX && ls_iv_start[vi] <= ls_iv_end[vi])
                                        ? ls_iv_end[vi]
                                        : 0u;
                items.push_back(LsItem{st, en, vid, vi, var_class_priority(vc), vc, false});
            }
            std::sort(items.begin(), items.end(), [](const LsItem& a, const LsItem& b) {
                if (a.start != b.start) return a.start < b.start;
                if (a.fixed != b.fixed) return a.fixed > b.fixed;
                if (a.prio != b.prio) return a.prio > b.prio;
                return a.vid < b.vid;
            });

            std::array<uint32_t, 384u> slot_ref{};
            RegMask active_mask = global_reserved_mask;
            auto mask_acquire = [&](const RegMask& m) noexcept {
                for (int wi = 0; wi < 6; ++wi) {
                    uint64_t bits = m.w[wi];
                    while (bits != 0ull) {
                        const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                        bits &= (bits - 1ull);
                        const uint32_t s = static_cast<uint32_t>(wi) * 64u + b;
                        ++slot_ref[s];
                        active_mask.w[wi] |= (1ull << b);
                    }
                }
            };
            auto mask_release = [&](const RegMask& m) noexcept {
                for (int wi = 0; wi < 6; ++wi) {
                    uint64_t bits = m.w[wi];
                    while (bits != 0ull) {
                        const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                        bits &= (bits - 1ull);
                        const uint32_t s = static_cast<uint32_t>(wi) * 64u + b;
                        if (slot_ref[s] > 0u && --slot_ref[s] == 0u) {
                            if (((global_reserved_mask.w[wi] >> b) & 1ull) == 0ull) {
                                active_mask.w[wi] &= ~(1ull << b);
                            }
                        }
                    }
                }
            };

            using HeapEntry = std::pair<uint32_t, uint32_t>; // (end_pos, var_idx)
            std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>> active_pq;

            for (const LsItem& it : items) {
                while (!active_pq.empty() && active_pq.top().first < it.start) {
                    const uint32_t exp_vi = active_pq.top().second;
                    active_pq.pop();
                    if (exp_vi < num_vars && has_assigned_by_idx[exp_vi]) {
                        mask_release(assigned_mask_by_idx[exp_vi]);
                    }
                }
                if (!it.fixed) {
                    alloc_var_from_busy(it.vid, it.vi, it.vc, active_mask);
                }
                if (it.vi != UINT32_MAX && has_assigned_by_idx[it.vi]) {
                    mask_acquire(assigned_mask_by_idx[it.vi]);
                    active_pq.emplace(it.end, it.vi);
                }
            }
        };

        // Pass 1: Color Half intervals (r0..r23) first so they never starve against Full intervals.
        run_linear_scan_pass(true);
        // Pass 2: Color Full intervals against pre-colored + Pass-1 Half intervals.
        run_linear_scan_pass(false);
    }

    // Populate individual texture/multi-def atomic lane registers & zero-offset Ptr64 aliases.
    // (Op::RayIntersect allocates each of its 5 outputs as an independent scalar register.)
    for (const Inst& ins : fn.insts) {
        if (ins.dead || ins.op == Op::RayIntersect) continue;
        if (is_tex_vec4_op(ins.op) || has_multi_def_lanes(ins)) {
            auto bit = allocs.find(ins.id);
            if (bit == allocs.end()) continue;
            const ir3::Reg base = bit->second.reg;
            const bool is_h = base.is_half();
            const bool is_ptr2 = (var_class.count(ins.id) &&
                                  var_class.at(ins.id) == VarClass::FullPtr64);
            const bool is_scalar_tex = (scalar_tex_ids.count(ins.id) != 0u);
            for (uint8_t c = 0; c < 4u; ++c) {
                const uint32_t lid = ins.vector_defs[c];
                if (lid == 0u) continue;
                RegAlloc ra{};
                if (is_ptr2) {
                    ra.reg = (c == 0u) ? bit->second.reg : bit->second.hi_reg;
                } else if (is_scalar_tex) {
                    if (c != 0u) continue;
                    ra.reg = base;
                } else {
                    ra.reg = is_h ? ir3::make_half_reg(base.num, c)
                                  : ir3::make_full_reg(base.num, c);
                }
                allocs[lid] = ra;
            }
        }
    }
    for (const auto& [alias_id, root_id] : alias_list) {
        if (auto rit = allocs.find(root_id); rit != allocs.end()) {
            allocs[alias_id] = rit->second;
        }
    }

    // Pass 2C: Build exact per-instruction and per-BB live register masks for scratch & constants.
    std::vector<RegMask> helper_passthrough_mask;
    if (use_cs_helper_liveness && !helper_passthrough.empty()) {
        const size_t nh = fn.outlined_helpers.size();
        helper_passthrough_mask.resize(nh);
        for (size_t h = 0u; h < nh; ++h) {
            const size_t pbase = h * bit_words;
            for (size_t w = 0u; w < bit_words; ++w) {
                uint64_t bits = helper_passthrough[pbase + w];
                while (bits != 0ull) {
                    const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= (bits - 1ull);
                    const uint32_t xi = static_cast<uint32_t>(w * 64u + bit);
                    if (has_assigned_by_idx[xi]) {
                        helper_passthrough_mask[h].or_with(assigned_mask_by_idx[xi]);
                    }
                }
            }
        }
    }
    std::vector<RegMask> inst_live_mask(fn.insts.size(), global_reserved_mask);
    std::vector<RegMask> bb_live_mask(bbs.size(), global_reserved_mask);
    RegMask all_fn_used_mask = global_reserved_mask;
    if (!use_linear_scan_ra) {
        std::array<uint32_t, 384u> slot_ref{};
        auto add_var_slots = [&](uint32_t vi, RegMask& cur_mask) noexcept {
            if (!has_assigned_by_idx[vi]) return;
            const RegMask& rm = assigned_mask_by_idx[vi];
            for (int wi = 0; wi < 6; ++wi) {
                uint64_t bits = rm.w[wi];
                while (bits != 0ull) {
                    const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= (bits - 1ull);
                    const uint32_t s = static_cast<uint32_t>(wi) * 64u + b;
                    if (++slot_ref[s] == 1u) cur_mask.w[wi] |= (1ull << b);
                }
            }
        };
        auto rem_var_slots = [&](uint32_t vi, RegMask& cur_mask) noexcept {
            if (!has_assigned_by_idx[vi]) return;
            const RegMask& rm = assigned_mask_by_idx[vi];
            for (int wi = 0; wi < 6; ++wi) {
                uint64_t bits = rm.w[wi];
                while (bits != 0ull) {
                    const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= (bits - 1ull);
                    const uint32_t s = static_cast<uint32_t>(wi) * 64u + b;
                    if (slot_ref[s] > 0u && --slot_ref[s] == 0u) cur_mask.w[wi] &= ~(1ull << b);
                }
            }
        };
        for (size_t b = 0; b < bbs.size(); ++b) {
            const BasicBlockInfo& bb = bbs[b];
            const size_t bh = use_cs_helper_liveness ? helper_of_bb[b] : SIZE_MAX;
            slot_ref.fill(0u);
            RegMask cur_live_mask{};
            if (bit_words > 0u) {
                std::memcpy(live.data(), &live_out[b * bit_words], bit_words * sizeof(uint64_t));
                for (size_t w = 0u; w < bit_words; ++w) {
                    uint64_t bits = live[w];
                    while (bits != 0ull) {
                        const uint32_t bit = static_cast<uint32_t>(__builtin_ctzll(bits));
                        bits &= (bits - 1ull);
                        add_var_slots(static_cast<uint32_t>(w * 64u + bit), cur_live_mask);
                    }
                }
            }
            for (size_t i = bb.end + 1u; i-- > bb.start;) {
                get_insn_def_uses(i, tmp_defs, tmp_uses);
                RegMask m = global_reserved_mask;
                if (bh != SIZE_MAX && bh < helper_passthrough_mask.size()) {
                    m.or_with(helper_passthrough_mask[bh]);
                }
                m.or_with(cur_live_mask);
                for (uint32_t dv : tmp_defs) {
                    const uint32_t def_i = find_var_idx(dv);
                    if (def_i != UINT32_MAX && has_assigned_by_idx[def_i]) {
                        m.or_with(assigned_mask_by_idx[def_i]);
                    }
                }
                for (uint32_t u : tmp_uses) {
                    const uint32_t ui = find_var_idx(u);
                    if (ui != UINT32_MAX && has_assigned_by_idx[ui]) {
                        m.or_with(assigned_mask_by_idx[ui]);
                    }
                }
                inst_live_mask[i] = m;
                bb_live_mask[b].or_with(m);
                all_fn_used_mask.or_with(m);
                if (!fn.insts[i].dead) {
                    for (uint32_t dv : tmp_defs) {
                        const uint32_t def_i = find_var_idx(dv);
                        if (def_i != UINT32_MAX) {
                            const uint64_t mask = 1ull << (def_i & 63u);
                            uint64_t& word = live[def_i >> 6u];
                            if ((word & mask) != 0ull) {
                                word &= ~mask;
                                rem_var_slots(def_i, cur_live_mask);
                            }
                        }
                    }
                    for (uint32_t u : tmp_uses) {
                        const uint32_t ui = find_var_idx(u);
                        if (ui != UINT32_MAX) {
                            const uint64_t mask = 1ull << (ui & 63u);
                            uint64_t& word = live[ui >> 6u];
                            if ((word & mask) == 0ull) {
                                word |= mask;
                                add_var_slots(ui, cur_live_mask);
                            }
                        }
                    }
                }
            }
        }
    } else if (!fn.insts.empty()) {
        // O(N) sweep over linear-scan live intervals to compute conservative per-inst/per-BB masks.
        const size_t n_insts = fn.insts.size();
        std::vector<std::vector<uint32_t>> ev_add(n_insts);
        std::vector<std::vector<uint32_t>> ev_rem(n_insts + 1u);
        for (uint32_t vi = 0u; vi < num_vars; ++vi) {
            if (!has_assigned_by_idx[vi] || ls_iv_start[vi] > ls_iv_end[vi]) continue;
            const size_t s_i = std::min<size_t>(ls_iv_start[vi] / 2u, n_insts - 1u);
            const size_t e_i = std::min<size_t>(ls_iv_end[vi] / 2u, n_insts - 1u);
            ev_add[s_i].push_back(vi);
            ev_rem[e_i + 1u].push_back(vi);
        }
        std::array<uint32_t, 384u> slot_ref{};
        RegMask cur_mask = global_reserved_mask;
        for (size_t i = 0u; i < n_insts; ++i) {
            for (uint32_t vi : ev_rem[i]) {
                const RegMask& rm = assigned_mask_by_idx[vi];
                for (int wi = 0; wi < 6; ++wi) {
                    uint64_t bits = rm.w[wi];
                    while (bits != 0ull) {
                        const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                        bits &= (bits - 1ull);
                        const uint32_t s = static_cast<uint32_t>(wi) * 64u + b;
                        if (slot_ref[s] > 0u && --slot_ref[s] == 0u) {
                            if (((global_reserved_mask.w[wi] >> b) & 1ull) == 0ull) {
                                cur_mask.w[wi] &= ~(1ull << b);
                            }
                        }
                    }
                }
            }
            for (uint32_t vi : ev_add[i]) {
                const RegMask& rm = assigned_mask_by_idx[vi];
                for (int wi = 0; wi < 6; ++wi) {
                    uint64_t bits = rm.w[wi];
                    while (bits != 0ull) {
                        const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                        bits &= (bits - 1ull);
                        const uint32_t s = static_cast<uint32_t>(wi) * 64u + b;
                        ++slot_ref[s];
                        cur_mask.w[wi] |= (1ull << b);
                    }
                }
            }
            RegMask m = cur_mask;
            const size_t bi = inst_to_bb[i];
            const size_t bh = use_cs_helper_liveness ? helper_of_bb[bi] : SIZE_MAX;
            if (bh != SIZE_MAX && bh < helper_passthrough_mask.size()) {
                m.or_with(helper_passthrough_mask[bh]);
            }
            inst_live_mask[i] = m;
            bb_live_mask[bi].or_with(m);
            all_fn_used_mask.or_with(m);
        }
    }

    // Track exact CFG predecessors per basic block so fallthrough-only labels can preserve
    // intra-block known-constant registers without crossing merge points.
    std::vector<std::vector<size_t>> bb_preds(bbs.size());
    for (size_t b = 0; b < bbs.size(); ++b) {
        for (size_t s : bbs[b].succs) {
            if (s < bbs.size()) bb_preds[s].push_back(b);
        }
    }

    // Function-wide constant hoisting: identify frequently used scalar constants (>= 3 uses)
    // and place them into globally unused lanes within the current THREAD128 register budget
    // (<= 24 full vec4s, keeping >= 8 full + >= 8 half scratch lanes free everywhere).
    // Hoisted registers are initialized ONCE at function entry and reserved across all masks.
    // Fold exact non-negative 10-bit integer constants (`0..1023`, identical in both signed and
    // unsigned 11-bit immediate encodings on Adreno Cat2) directly into Cat2 `#multisrc`.
    auto try_const_imm11 = [&](uint32_t vid, bool half, int32_t* out_imm) -> bool {
        uint32_t root = vid;
        if (auto ait = alias_root.find(root); ait != alias_root.end()) root = ait->second;
        auto it = const_defs.find(root);
        if (it == const_defs.end()) return false;
        if (it->second.type == ValueType::Ptr64 || is_float_type(it->second.type)) return false;
        const bool src_half = is_half_type(it->second.type);
        const uint32_t val =
            (half || src_half) ? static_cast<uint32_t>(it->second.imm_bits & 0xffffull)
                               : static_cast<uint32_t>(it->second.imm_bits & 0xffffffffull);
        if (val > 1023u) return false;
        *out_imm = static_cast<int32_t>(val);
        return true;
    };

    auto is_zero_or_nan_bias_const = [&](uint32_t vid) -> bool {
        uint32_t root = vid;
        if (auto ait = alias_root.find(root); ait != alias_root.end()) root = ait->second;
        auto it = const_defs.find(root);
        if (it == const_defs.end()) return false;
        if (it->second.type == ValueType::F32) {
            const uint32_t bits = static_cast<uint32_t>(it->second.imm_bits & 0xffffffffull);
            return (bits & 0x7fffffffu) == 0u ||
                   (((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u));
        }
        if (it->second.type == ValueType::F16) {
            const uint16_t bits = static_cast<uint16_t>(it->second.imm_bits & 0xffffull);
            return (bits & 0x7fffu) == 0u ||
                   (((bits & 0x7c00u) == 0x7c00u) && ((bits & 0x03ffu) != 0u));
        }
        return false;
    };

    // Fold exact IEEE binary power-of-two float constants (`+0.0, ±0.5, ±1.0, ±2.0, ±4.0`)
    // into Adreno Cat2 `#multisrc` `flut` immediates (eliminating Cat1 `mov_imm` + 2-cycle NOP).
    auto try_const_flut = [&](uint32_t vid, bool half, ir3::FlutImm* out_flut,
                              bool* out_neg) -> bool {
        uint32_t root = vid;
        if (auto ait = alias_root.find(root); ait != alias_root.end()) root = ait->second;
        auto it = const_defs.find(root);
        if (it == const_defs.end()) return false;
        if (!is_float_type(it->second.type) || is_half_type(it->second.type) != half) return false;
        if (half) {
            const uint16_t raw = static_cast<uint16_t>(it->second.imm_bits & 0xffffull);
            const bool neg = (raw & 0x8000u) != 0u;
            const uint16_t mag = static_cast<uint16_t>(raw & 0x7fffu);
            if (mag == 0x0000u && !neg) { *out_flut = ir3::FlutImm::Zero; *out_neg = false; return true; }
            if (mag == 0x3800u) { *out_flut = ir3::FlutImm::Half; *out_neg = neg; return true; }
            if (mag == 0x3c00u) { *out_flut = ir3::FlutImm::One;  *out_neg = neg; return true; }
            if (mag == 0x4000u) { *out_flut = ir3::FlutImm::Two;  *out_neg = neg; return true; }
            if (mag == 0x4400u) { *out_flut = ir3::FlutImm::Four; *out_neg = neg; return true; }
            return false;
        }
        const uint32_t raw = static_cast<uint32_t>(it->second.imm_bits & 0xffffffffull);
        const bool neg = (raw & 0x80000000u) != 0u;
        const uint32_t mag = raw & 0x7fffffffu;
        if (mag == 0x00000000u && !neg) { *out_flut = ir3::FlutImm::Zero; *out_neg = false; return true; }
        if (mag == 0x3f000000u) { *out_flut = ir3::FlutImm::Half; *out_neg = neg; return true; }
        if (mag == 0x3f800000u) { *out_flut = ir3::FlutImm::One;  *out_neg = neg; return true; }
        if (mag == 0x40000000u) { *out_flut = ir3::FlutImm::Two;  *out_neg = neg; return true; }
        if (mag == 0x40800000u) { *out_flut = ir3::FlutImm::Four; *out_neg = neg; return true; }
        return false;
    };

    // Build a deduplicated 32-bit literal constant pool in bindful UBO #0 (loaded by `ldc.k` in
    // the A750 early preamble) BEFORE `hoisted_consts` so constant hoisting never wastes GPRs
    // (nor breaks A750's 12-vec4 occupancy cliff) on constants already covered by `flut`/`imm11`/`cN.c`!
    std::unordered_map<uint32_t, uint16_t> lit_const_slot;
    if (fn.stage == ShaderStage::Vertex || fn.stage == ShaderStage::Fragment ||
        is_compute_like_stage(fn.stage)) {
        uint32_t lit_base_dw = out_shader->const_dwords_needed;
        for (const auto& b : fn.bindings) {
            if (b.kind == BindingKind::Buffer) {
                lit_base_dw = std::max<uint32_t>(lit_base_dw, (b.slot + 1u) * 2u);
            }
        }
        lit_base_dw = (lit_base_dw + 3u) & ~3u;
        constexpr uint32_t kMaxTotalConstDwords = 448u; // <= 112 vec4s UBO#0 (+ <=92 promoted + <=4 tile <= 208/stage)
        if (lit_base_dw < kMaxTotalConstDwords) {
            std::unordered_map<uint32_t, uint32_t> cand_freq;
            std::vector<uint32_t> cand_order;
            auto note_cand = [&](uint32_t bits) {
                auto [it, inserted] = cand_freq.emplace(bits, 0u);
                if (inserted) cand_order.push_back(bits);
                ++it->second;
            };
            auto maybe_collect_f32 = [&](uint32_t vid, bool skip_flut = true) {
                if (skip_flut) {
                    ir3::FlutImm fl = ir3::FlutImm::Zero;
                    bool fl_neg = false;
                    if (try_const_flut(vid, false, &fl, &fl_neg)) return;
                }
                uint32_t root = vid;
                if (auto ait = alias_root.find(root); ait != alias_root.end()) root = ait->second;
                auto it = const_defs.find(root);
                if (it == const_defs.end()) return;
                if (!is_float_type(it->second.type) || is_half_type(it->second.type)) return;
                const uint32_t raw = static_cast<uint32_t>(it->second.imm_bits & 0xffffffffull);
                const uint32_t mag = raw & 0x7fffffffu;
                // Canonicalize finite non-NaN floats to positive magnitude (reused via SrcMod::Neg).
                const uint32_t key = (mag < 0x7f800000u) ? mag : raw;
                note_cand(key);
            };
            auto maybe_collect_u32 = [&](uint32_t vid, bool skip_imm11 = true) {
                if (skip_imm11) {
                    int32_t imm = 0;
                    if (try_const_imm11(vid, false, &imm)) return;
                }
                uint32_t root = vid;
                if (auto ait = alias_root.find(root); ait != alias_root.end()) root = ait->second;
                auto it = const_defs.find(root);
                if (it == const_defs.end()) return;
                if (it->second.type == ValueType::Ptr64 || is_float_type(it->second.type) ||
                    is_half_type(it->second.type)) {
                    return;
                }
                note_cand(static_cast<uint32_t>(it->second.imm_bits & 0xffffffffull));
            };
            for (const Inst& ins : fn.insts) {
                if (ins.dead || ins.operands.size() < 2u) continue;
                switch (ins.op) {
                    case Op::FAdd:
                    case Op::FMul:
                    case Op::FMin:
                    case Op::FMax:
                    case Op::FSub:
                        if (!is_half_type(ins.type)) {
                            maybe_collect_f32(ins.operands[1]);
                            maybe_collect_f32(ins.operands[0]);
                        }
                        break;
                    case Op::FMad:
                        if (!is_half_type(ins.type) && ins.operands.size() >= 3u) {
                            // Cat3 mad.f32 cannot take flut immediates — only GPR or c[cid].
                            maybe_collect_f32(ins.operands[0], false);
                            maybe_collect_f32(ins.operands[1], false);
                            maybe_collect_f32(ins.operands[2], false);
                        }
                        break;
                    case Op::Select:
                        if (!is_half_type(ins.type) && ins.type != ValueType::Ptr64 &&
                            ins.operands.size() >= 3u) {
                            // Cat3 sel.b32 cannot take flut/imm11 — only GPR or c[cid].
                            if (is_float_type(ins.type)) {
                                maybe_collect_f32(ins.operands[1], false);
                                maybe_collect_f32(ins.operands[2], false);
                            } else {
                                maybe_collect_u32(ins.operands[1], false);
                                maybe_collect_u32(ins.operands[2], false);
                            }
                        }
                        break;
                    case Op::FCmp:
                        if (!ins.flag) {
                            maybe_collect_f32(ins.operands[1]);
                            maybe_collect_f32(ins.operands[0]);
                        }
                        break;
                    case Op::ICmp: {
                        const ValueType op0_ty = val_types.count(ins.operands[0])
                                                     ? val_types.at(ins.operands[0])
                                                     : ins.type;
                        const ValueType op1_ty = val_types.count(ins.operands[1])
                                                     ? val_types.at(ins.operands[1])
                                                     : op0_ty;
                        if (!(is_half_type(op0_ty) && is_half_type(op1_ty))) {
                            maybe_collect_u32(ins.operands[1]);
                            maybe_collect_u32(ins.operands[0]);
                        }
                        break;
                    }
                    case Op::IAdd:
                    case Op::ISub:
                    case Op::BitAnd:
                    case Op::BitOr:
                    case Op::BitXor:
                    case Op::Shl:
                    case Op::Shr:
                    case Op::AShr:
                        if (!is_half_type(ins.type)) {
                            maybe_collect_u32(ins.operands[1]);
                            maybe_collect_u32(ins.operands[0]);
                        }
                        break;
                    default:
                        break;
                }
            }
            if (!cand_order.empty()) {
                const uint32_t max_slots = kMaxTotalConstDwords - lit_base_dw;
                if (cand_order.size() > max_slots) {
                    std::stable_sort(cand_order.begin(), cand_order.end(),
                                     [&](uint32_t a, uint32_t b) {
                                         return cand_freq[a] > cand_freq[b];
                                     });
                    cand_order.resize(max_slots);
                }
                out_shader->literal_const_base_dword = lit_base_dw;
                out_shader->literal_consts = std::move(cand_order);
                for (size_t i = 0; i < out_shader->literal_consts.size(); ++i) {
                    lit_const_slot[out_shader->literal_consts[i]] =
                        static_cast<uint16_t>(lit_base_dw + i);
                }
                out_shader->const_dwords_needed = std::max<uint32_t>(
                    out_shader->const_dwords_needed,
                    lit_base_dw + static_cast<uint32_t>(out_shader->literal_consts.size()));
            }
        }
    }

    auto has_lit_f32 = [&](uint32_t vid) -> bool {
        if (lit_const_slot.empty()) return false;
        uint32_t root = vid;
        if (auto ait = alias_root.find(root); ait != alias_root.end()) root = ait->second;
        auto it = const_defs.find(root);
        if (it == const_defs.end()) return false;
        if (!is_float_type(it->second.type) || is_half_type(it->second.type)) return false;
        const uint32_t raw = static_cast<uint32_t>(it->second.imm_bits & 0xffffffffull);
        const uint32_t mag = raw & 0x7fffffffu;
        return (mag < 0x7f800000u && lit_const_slot.count(mag) != 0u) ||
               (lit_const_slot.count(raw) != 0u);
    };
    auto has_lit_u32 = [&](uint32_t vid) -> bool {
        if (lit_const_slot.empty()) return false;
        uint32_t root = vid;
        if (auto ait = alias_root.find(root); ait != alias_root.end()) root = ait->second;
        auto it = const_defs.find(root);
        if (it == const_defs.end()) return false;
        if (it->second.type == ValueType::Ptr64 || is_float_type(it->second.type) ||
            is_half_type(it->second.type)) {
            return false;
        }
        const uint32_t raw = static_cast<uint32_t>(it->second.imm_bits & 0xffffffffull);
        return lit_const_slot.count(raw) != 0u;
    };

    struct HoistedConst {
        uint64_t key = 0ull;
        bool is_half = false;
        uint32_t imm_bits = 0u;
        ir3::DataType dt = ir3::DataType::U32;
        ir3::Reg reg{};
    };
    std::unordered_map<uint64_t, ir3::Reg> fn_const_reg;
    std::vector<HoistedConst> hoisted_consts;
    if (fn.insts.size() >= 64u && !compact_barrier_regs) {
        std::unordered_map<uint64_t, std::pair<uint32_t, ValueType>> const_freq;
        auto const_use_avoids_gpr = [&](const Inst& ins, size_t op_idx, uint32_t op_id) -> bool {
            const bool is_h = is_half_type(ins.type);
            ir3::FlutImm fl = ir3::FlutImm::Zero;
            bool fl_neg = false;
            int32_t imm = 0;
            switch (ins.op) {
                case Op::FAdd:
                case Op::FMul:
                case Op::FMin:
                case Op::FMax:
                case Op::FSub:
                    if (try_const_flut(op_id, is_h, &fl, &fl_neg)) return true;
                    return !is_h && has_lit_f32(op_id);
                case Op::FCmp:
                    if (try_const_flut(op_id, ins.flag, &fl, &fl_neg)) return true;
                    return !ins.flag && has_lit_f32(op_id);
                case Op::FMad:
                    if (is_h || ins.operands.size() < 3u) return false;
                    if (op_idx == 0u || op_idx == 2u) return has_lit_f32(op_id);
                    if (op_idx == 1u) return has_lit_f32(op_id) && !has_lit_f32(ins.operands[0]);
                    return false;
                case Op::Select:
                    if (is_h || ins.type == ValueType::Ptr64 || op_idx == 0u) return false;
                    return is_float_type(ins.type) ? has_lit_f32(op_id) : has_lit_u32(op_id);
                case Op::IAdd:
                case Op::ISub:
                case Op::BitAnd:
                case Op::BitOr:
                case Op::BitXor:
                case Op::Shl:
                case Op::Shr:
                case Op::AShr:
                    if (try_const_imm11(op_id, is_h, &imm)) return true;
                    return !is_h && has_lit_u32(op_id);
                case Op::ICmp: {
                    const ValueType op0_ty = val_types.count(ins.operands[0])
                                                 ? val_types.at(ins.operands[0])
                                                 : ins.type;
                    const ValueType op1_ty =
                        (ins.operands.size() >= 2u && val_types.count(ins.operands[1]))
                            ? val_types.at(ins.operands[1])
                            : op0_ty;
                    const bool cmp_h = is_half_type(op0_ty) && is_half_type(op1_ty);
                    if (try_const_imm11(op_id, cmp_h, &imm)) return true;
                    return !cmp_h && has_lit_u32(op_id);
                }
                default:
                    return false;
            }
        };
        for (const Inst& ins : fn.insts) {
            if (ins.dead) continue;
            if (ins.op == Op::ConstF16 || ins.op == Op::ConstF32 || ins.op == Op::ConstU32) continue;
            for (size_t oi = 0u; oi < ins.operands.size(); ++oi) {
                const uint32_t op_id = ins.operands[oi];
                auto cdit = const_defs.find(op_id);
                if (cdit == const_defs.end() || cdit->second.type == ValueType::Ptr64) continue;
                if (const_use_avoids_gpr(ins, oi, op_id)) continue;
                const bool is_h = is_half_type(cdit->second.type);
                const uint32_t bits = static_cast<uint32_t>(cdit->second.imm_bits & 0xffffffffull);
                const uint64_t ckey = (static_cast<uint64_t>(is_h ? 1u : 0u) << 32u) | bits;
                auto& entry = const_freq[ckey];
                entry.first += 1u;
                entry.second = cdit->second.type;
            }
        }
        std::vector<std::pair<uint32_t, std::pair<uint64_t, ValueType>>> ranked;
        ranked.reserve(const_freq.size());
        for (const auto& kv : const_freq) {
            if (kv.second.first >= 3u) {
                ranked.push_back({kv.second.first, {kv.first, kv.second.second}});
            }
        }
        std::sort(ranked.begin(), ranked.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        // Cap hoisted constants strictly at the current FD750 THREAD128 occupancy cliff
        // ({3->16w, 4->12w, 6->8w, 8->6w, 12->4w, 24->2w} vec4s) so hoisting NEVER reduces waves/SP!
        const uint32_t cur_eff_v4 = std::max(max_full_vec4, (max_half_vec4 + 1u) / 2u);
        uint32_t cliff_v4 = 0u;
        if (cur_eff_v4 <= 3u) cliff_v4 = 3u;
        else if (cur_eff_v4 <= 4u) cliff_v4 = 4u;
        else if (cur_eff_v4 <= 6u) cliff_v4 = 6u;
        else if (cur_eff_v4 <= 8u) cliff_v4 = 8u;
        else if (cur_eff_v4 <= 12u) cliff_v4 = 12u;
        else if (cur_eff_v4 <= 24u) cliff_v4 = is_compute_like_stage(fn.stage) ? 12u : 24u;
        const uint32_t full_budget_v4 = cliff_v4;
        const uint32_t half_limit_cap = std::min<uint32_t>(
            std::max<uint32_t>(max_half_vec4, cliff_v4 * 2u) * 4u, 192u);
        auto count_free_full = [&](const RegMask& m) -> uint32_t {
            uint32_t cnt = 0u;
            for (uint32_t f = 0u; f < full_budget_v4 * 4u; ++f) {
                if (!m.test_range(f * 2u, 2u)) ++cnt;
            }
            return cnt;
        };
        auto count_free_half = [&](const RegMask& m) -> uint32_t {
            uint32_t cnt = 0u;
            for (uint32_t s = 0u; s < half_limit_cap; ++s) {
                if (!m.test_range(s, 1u)) ++cnt;
            }
            return cnt;
        };
        RegMask hoist_busy = all_fn_used_mask;
        for (const auto& item : ranked) {
            if (full_budget_v4 == 0u) break;
            const uint64_t ckey = item.second.first;
            const ValueType vty = item.second.second;
            const bool is_h = is_half_type(vty);
            if (is_h) {
                if (count_free_half(hoist_busy) <= 10u) continue;
                std::optional<ir3::Reg> cand;
                for (uint32_t s = 0u; s < half_limit_cap; ++s) {
                    if (!hoist_busy.test_range(s, 1u)) {
                        cand = ir3::make_half_reg(static_cast<uint8_t>(s >> 2u),
                                                  static_cast<uint8_t>(s & 0x3u));
                        break;
                    }
                }
                if (!cand.has_value()) continue;
                const RegMask rm = mask_for_reg(*cand);
                hoist_busy.or_with(rm);
                global_reserved_mask.or_with(rm);
                record_footprint(*cand);
                fn_const_reg[ckey] = *cand;
                hoisted_consts.push_back(HoistedConst{
                    ckey, true, static_cast<uint32_t>(ckey & 0xffffffffull), to_ir3_type(vty), *cand});
            } else {
                if (count_free_full(hoist_busy) <= 10u) continue;
                std::optional<ir3::Reg> cand;
                const uint32_t full_limit = full_budget_v4 * 4u;
                if (prefer_high) {
                    for (uint32_t f = 48u; f < full_limit; ++f) {
                        if (!hoist_busy.test_range(f * 2u, 2u)) {
                            cand = ir3::make_full_reg(static_cast<uint8_t>(f >> 2u),
                                                      static_cast<uint8_t>(f & 0x3u));
                            break;
                        }
                    }
                    if (!cand.has_value()) {
                        for (int f = static_cast<int>(std::min<uint32_t>(48u, full_limit)) - 1;
                             f >= 0; --f) {
                            const uint32_t uf = static_cast<uint32_t>(f);
                            if (!hoist_busy.test_range(uf * 2u, 2u)) {
                                cand = ir3::make_full_reg(static_cast<uint8_t>(uf >> 2u),
                                                          static_cast<uint8_t>(uf & 0x3u));
                                break;
                            }
                        }
                    }
                } else {
                    for (uint32_t f = 0u; f < full_limit; ++f) {
                        if (!hoist_busy.test_range(f * 2u, 2u)) {
                            cand = ir3::make_full_reg(static_cast<uint8_t>(f >> 2u),
                                                      static_cast<uint8_t>(f & 0x3u));
                            break;
                        }
                    }
                }
                if (!cand.has_value()) continue;
                const RegMask rm = mask_for_reg(*cand);
                hoist_busy.or_with(rm);
                global_reserved_mask.or_with(rm);
                record_footprint(*cand);
                fn_const_reg[ckey] = *cand;
                hoisted_consts.push_back(HoistedConst{
                    ckey, false, static_cast<uint32_t>(ckey & 0xffffffffull), to_ir3_type(vty), *cand});
            }
        }
        if (!hoisted_consts.empty()) {
            for (RegMask& m : inst_live_mask) m.or_with(global_reserved_mask);
            for (RegMask& m : bb_live_mask) m.or_with(global_reserved_mask);
        }
    }

    // Opt 4A (V35.7): Hoist `getfiberid() & 31` ONCE into a globally reserved full scalar at
    // function entry whenever the shader uses SIMD ops (eliminates up to 108 redundant
    // `getfiberid` + `(ss)and.b` pairs in SIMD blur kernels!), strictly without crossing the
    // current FD750 occupancy cliff (or the 12-vec4 1024-thread barrier cliff).
    bool has_hoisted_simd_lane = false;
    ir3::Reg hoisted_simd_lane_reg{};
    const uint32_t hard_barrier_cap_v4 =
        (compact_barrier_regs && out_shader->uses_barrier && is_compute_like_stage(fn.stage))
            ? 12u
            : 48u;
    if (out_shader->uses_simd_ops) {
        const uint32_t pre_eff = std::max(max_full_vec4, (max_half_vec4 + 1u) / 2u);
        uint32_t simd_cliff = 48u;
        if (pre_eff <= 3u) simd_cliff = 3u;
        else if (pre_eff <= 4u) simd_cliff = 4u;
        else if (pre_eff <= 6u) simd_cliff = 6u;
        else if (pre_eff <= 8u) simd_cliff = 8u;
        else if (pre_eff <= 12u) simd_cliff = 12u;
        else if (pre_eff <= 24u) simd_cliff = 24u;
        simd_cliff = std::min(simd_cliff, hard_barrier_cap_v4);
        const RegMask busy = all_fn_used_mask.combined(global_reserved_mask);
        if (const std::optional<ir3::Reg> cand = find_full_scalar(busy, false);
            cand.has_value() && static_cast<uint32_t>(cand->num) < simd_cliff) {
            has_hoisted_simd_lane = true;
            hoisted_simd_lane_reg = *cand;
            const RegMask rm = mask_for_reg(hoisted_simd_lane_reg);
            global_reserved_mask.or_with(rm);
            all_fn_used_mask.or_with(rm);
            record_footprint(hoisted_simd_lane_reg);
            for (RegMask& m : inst_live_mask) m.or_with(rm);
            for (RegMask& m : bb_live_mask) m.or_with(rm);
        }
    }

    // Cycle-accurate Adreno 750 scheduler state & per-BB/per-inst constant/scratch state.
    uint64_t cycle = 100u;
    std::array<uint64_t, kSchedSlotCount> last_write_cycle{};
    std::array<uint8_t, kSchedSlotCount> last_write_is_half{};
    std::array<uint64_t, kSchedSlotCount> last_bary_write_cycle{};
    std::array<uint64_t, kSchedSlotCount> last_cat23_write_cycle{};
    std::array<std::pair<uint16_t, uint64_t>, 16u> recent_cat23_writes{};
    size_t recent_cat23_head = 0u;
    std::array<HazardKind, kSchedSlotCount> pending_hazard{};
    RegMask pending_tex_war_mask{};
    auto current_occ_cliff_v4 = [&]() noexcept -> uint32_t {
        const uint32_t eff = std::max(max_full_vec4, (max_half_vec4 + 1u) / 2u);
        uint32_t cliff = 48u;
        if (eff <= 3u) cliff = 3u;
        else if (eff <= 4u) cliff = 4u;
        else if (eff <= 6u) cliff = 6u;
        else if (eff <= 8u) cliff = 8u;
        else if (eff <= 12u) cliff = 12u;
        else if (eff <= 24u) cliff = 24u;
        return std::min(cliff, hard_barrier_cap_v4);
    };
    struct KnownConstSlot {
        bool valid = false;
        bool is_half = false;
        ir3::Reg reg{};
        uint32_t imm_bits = 0u;
        uint64_t last_use_cycle = 0u;
    };
    std::array<KnownConstSlot, kSchedSlotCount> known_const{};
    RegMask known_const_mask{};
    std::unordered_map<uint64_t, ir3::Reg> bb_const_reg;
    std::unordered_map<uint64_t, std::pair<ir3::Reg, ir3::Reg>> bb_const_ptr_reg;
    RegMask bb_const_active_mask{};
    RegMask cur_inst_const_mask{};
    RegMask cur_inst_temp_mask{};
    size_t cur_idx = 0u;
    size_t cur_bb_idx = 0u;
    bool pending_stg_sync = false;

    std::unordered_set<uint32_t> known_null_ptrs;
    std::unordered_set<uint32_t> known_valid_ptrs;
    bool fn_has_any_global_store = false;
    std::unordered_map<uint32_t, uint32_t> param_buf_addr_space;
    for (const BindingInfo& b : fn.bindings) {
        if (b.kind == BindingKind::Buffer) {
            param_buf_addr_space[b.slot] = b.addr_space;
        }
    }
    for (const Inst& ins : fn.insts) {
        if (ins.dead) continue;
        if (ins.op == Op::StoreGlobal || ins.op == Op::AtomicGlobal) {
            fn_has_any_global_store = true;
        }
        if (ins.op == Op::ConstU32 &&
            ((ins.type == ValueType::Ptr64 && (ins.imm_bits >> 32u) == 0ull) ||
             ins.imm_bits == 0ull)) {
            known_null_ptrs.insert(ins.id);
        }
    }
    auto is_param_guaranteed_nonnull = [&](uint32_t param_slot) -> bool {
        // Runtime binds `safe_zero_bo` (`>= 0x100000000`, read-only) for unbound constant buffers
        // (`addr_space == 2`) and for unbound buffers in shaders without global stores.
        // Unbound writable `device` buffers (`addr_space != 2` in shaders with global stores) are
        // left 0 so null-pointer checks and hardware `ptr_hi == 0` guards safely skip them.
        if (!fn_has_any_global_store) return true;
        const auto it = param_buf_addr_space.find(param_slot);
        return it != param_buf_addr_space.end() && it->second == 2u;
    };
    // Sound fixed-point proof of non-null buffer pointers (including loop-carried Ptr64 PHIs):
    // Since PtrAddImm/PtrAdd/Mov/Select never alter hi_reg, any Ptr64 value reachable from a
    // guaranteed non-null Op::Param whose every incoming definition is solely
    // Param/Mov/PtrAddImm(>=0)/PtrAdd(>=0)/Select is guaranteed to carry hi_reg != 0.
    {
        std::unordered_set<uint32_t> all_ptr64;
        std::unordered_set<uint32_t> bad_ptrs;
        std::unordered_set<uint32_t> reach_param;
        struct PtrEdge {
            uint32_t dst = 0u;
            uint32_t src = 0u;
        };
        std::vector<PtrEdge> edges;
        for (const Inst& ins : fn.insts) {
            if (ins.dead) continue;
            if (ins.type != ValueType::Ptr64 &&
                !(ins.op == Op::PtrAddImm || ins.op == Op::PtrAdd)) {
                continue;
            }
            const uint32_t dst_id =
                (ins.op == Op::Mov && ins.aux_id != 0u) ? ins.aux_id : ins.id;
            all_ptr64.insert(dst_id);
            if (ins.op == Op::Param) {
                if (is_param_guaranteed_nonnull(ins.param_index)) {
                    reach_param.insert(dst_id);
                } else {
                    bad_ptrs.insert(dst_id);
                }
            } else if (ins.op == Op::Mov && !ins.operands.empty()) {
                edges.push_back(PtrEdge{dst_id, ins.operands[0]});
            } else if ((ins.op == Op::PtrAddImm || ins.op == Op::PtrAdd) &&
                       !ins.operands.empty() && ins.offset_bytes >= 0) {
                edges.push_back(PtrEdge{dst_id, ins.operands[0]});
            } else if (ins.op == Op::Select && ins.operands.size() >= 3u) {
                edges.push_back(PtrEdge{dst_id, ins.operands[1]});
                edges.push_back(PtrEdge{dst_id, ins.operands[2]});
            } else {
                bad_ptrs.insert(dst_id);
            }
        }
        bool changed = true;
        while (changed) {
            changed = false;
            for (const PtrEdge& e : edges) {
                if (reach_param.count(e.src) && reach_param.insert(e.dst).second) {
                    changed = true;
                }
                if ((bad_ptrs.count(e.src) || !all_ptr64.count(e.src)) &&
                    bad_ptrs.insert(e.dst).second) {
                    changed = true;
                }
            }
        }
        for (uint32_t pid : reach_param) {
            if (!bad_ptrs.count(pid)) {
                known_valid_ptrs.insert(pid);
            }
        }
    }

    size_t block_code_start = 0u;
    auto mark_block_boundary = [&]() {
        block_code_start = out_shader->code.size();
    };

    auto emit_nop_cycles = [&](uint32_t cycles) {
        // Adreno A6XX/A7XX (`ir3-common.xml` `#cat2-cat3-nop-encoding`): fold 1..3 delay cycles
        // directly into an immediately preceding same-block Cat2/Cat3 instruction with REPEAT==0
        // using SRC1_R (bit 43) | (SRC2_R << 1) (Cat2 bit 51, Cat3 bit 15), or coalesce into a
        // preceding same-block Cat0 `nop` (up to hardware max repeat=5, i.e. 6 cycles).
        if (cycles > 0u && out_shader->code.size() > block_code_start) {
            uint64_t& prev = out_shader->code.back();
            const ir3::Category pcat = ir3::decode_category(prev);
            if ((pcat == ir3::Category::Cat2 || pcat == ir3::Category::Cat3) &&
                ((prev >> 40u) & 0x3ull) == 0ull) {
                const uint32_t hi_bit = (pcat == ir3::Category::Cat2) ? 51u : 15u;
                const uint32_t cur_nop = static_cast<uint32_t>(
                    ((prev >> 43u) & 1ull) | (((prev >> hi_bit) & 1ull) << 1u));
                if (cur_nop < 3u) {
                    const uint32_t take = std::min<uint32_t>(cycles, 3u - cur_nop);
                    const uint32_t new_nop = cur_nop + take;
                    prev &= ~((1ull << 43u) | (1ull << hi_bit));
                    if (new_nop & 1u) prev |= (1ull << 43u);
                    if (new_nop & 2u) prev |= (1ull << hi_bit);
                    cycle += take;
                    out_shader->stats.nop_delay_cycles += take;
                    cycles -= take;
                }
            } else if (pcat == ir3::Category::Cat0 && ((prev >> 49u) & 1ull) == 0ull &&
                       ((prev >> 55u) & 0xfu) == 0x0u) {
                const uint32_t cur_rpt = static_cast<uint32_t>((prev >> 40u) & 0x7ull);
                if (cur_rpt < 5u) {
                    const uint32_t take = std::min<uint32_t>(cycles, 5u - cur_rpt);
                    const uint32_t new_rpt = cur_rpt + take;
                    prev = (prev & ~(0x7ull << 40u)) | (static_cast<uint64_t>(new_rpt) << 40u);
                    cycle += take;
                    out_shader->stats.nop_delay_cycles += take;
                    cycles -= take;
                }
            }
        }
        while (cycles > 0u) {
            const uint32_t chunk = std::min<uint32_t>(cycles, 6u);
            out_shader->code.push_back(
                ir3::emit_nop(ir3::SyncFlags{.repeat = static_cast<uint8_t>(chunk - 1u)}));
            cycle += chunk;
            out_shader->stats.nop_delay_cycles += chunk;
            cycles -= chunk;
        }
    };

    auto prepare_reads = [&](const std::vector<ir3::Reg>& srcs, uint32_t min_alu_delay) -> ir3::SyncFlags {
        ir3::SyncFlags flags{};
        uint32_t max_deficit = 0u;
        for (const ir3::Reg r : srcs) {
            for_each_sched_slot(r, [&](size_t s) {
                bool synced = false;
                if (pending_hazard[s] == HazardKind::Ss) {
                    flags.ss = true;
                    pending_hazard[s] = HazardKind::None;
                    synced = true;
                } else if (pending_hazard[s] == HazardKind::Sy) {
                    flags.sy = true;
                    pending_hazard[s] = HazardKind::None;
                    synced = true;
                }
                if (!synced && last_write_cycle[s] != 0u) {
                    // Adreno A750 MERGEDREGS=1: full<->half cross-width ALU RAW requires 6 cycles.
                    const uint32_t eff_delay =
                        (s < 384u && last_write_is_half[s] != (r.is_half() ? 1u : 0u))
                            ? std::max(min_alu_delay, 6u)
                            : min_alu_delay;
                    const uint64_t diff = cycle - last_write_cycle[s];
                    if (diff < eff_delay) {
                        max_deficit = std::max(max_deficit,
                                               static_cast<uint32_t>(eff_delay - diff));
                    }
                }
            });
        }
        if (flags.sy) {
            for (HazardKind& pv : pending_hazard) {
                if (pv == HazardKind::Sy) pv = HazardKind::None;
            }
            pending_tex_war_mask = RegMask{};
        }
        if (flags.ss) {
            for (HazardKind& pv : pending_hazard) {
                if (pv == HazardKind::Ss) pv = HazardKind::None;
            }
            pending_tex_war_mask = RegMask{};
        }
        if (max_deficit > 0u) emit_nop_cycles(max_deficit);
        return flags;
    };

    auto clear_known_const_slot = [&](size_t s) noexcept {
        if (s < 384u && known_const[s].valid) {
            known_const[s].valid = false;
            known_const_mask.w[s >> 6u] &= ~(1ull << (s & 63u));
        }
    };
    auto clear_known_consts = [&]() noexcept {
        for (int wi = 0; wi < 6; ++wi) {
            uint64_t bits = known_const_mask.w[wi];
            while (bits != 0ull) {
                const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                bits &= (bits - 1ull);
                known_const[static_cast<size_t>(wi) * 64u + b].valid = false;
            }
            known_const_mask.w[wi] = 0ull;
        }
    };
    auto invalidate_known_const_reg = [&](ir3::Reg r) noexcept {
        for_each_sched_slot(r, [&](size_t s) {
            if (s < 384u) {
                clear_known_const_slot(s);
                const size_t partner = s ^ 1u;
                if (known_const[partner].valid && !known_const[partner].is_half) {
                    clear_known_const_slot(partner);
                }
            }
        });
    };
    auto invalidate_known_const_mask = [&](const RegMask& m) noexcept {
        for (int wi = 0; wi < 6; ++wi) {
            const uint64_t km = known_const_mask.w[wi];
            if (km == 0ull) continue;
            uint64_t bits = m.w[wi];
            if (bits == 0ull) continue;
            // Only bits that touch a valid slot or its even/odd partner in this 64-bit word matter.
            const uint64_t km_paired = km | ((km & 0x5555555555555555ull) << 1u) |
                                       ((km & 0xaaaaaaaaaaaaaaaaull) >> 1u);
            bits &= km_paired;
            while (bits != 0ull) {
                const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                bits &= (bits - 1ull);
                const size_t s = static_cast<size_t>(wi) * 64u + b;
                clear_known_const_slot(s);
                const size_t partner = s ^ 1u;
                if (known_const[partner].valid && !known_const[partner].is_half) {
                    clear_known_const_slot(partner);
                }
            }
        }
    };
    auto build_waw_avoid = [&]() noexcept -> RegMask {
        RegMask waw{};
        for (const auto& [slot, wc] : recent_cat23_writes) {
            if (wc != 0u && cycle - wc < 3u && slot < 384u) {
                waw.set_range(slot, 1u);
            }
        }
        return waw;
    };
    auto is_cat23_waw_hot = [&](ir3::Reg r) noexcept -> bool {
        bool hot = false;
        for_each_sched_slot(r, [&](size_t s) {
            if (last_cat23_write_cycle[s] != 0u && cycle - last_cat23_write_cycle[s] < 3u) {
                hot = true;
            }
        });
        return hot;
    };
    auto guard_cat1_waw = [&](ir3::Reg dst) {
        uint32_t max_deficit = 0u;
        for_each_sched_slot(dst, [&](size_t s) {
            if (last_cat23_write_cycle[s] != 0u) {
                const uint64_t diff = cycle - last_cat23_write_cycle[s];
                if (diff < 3u) {
                    max_deficit = std::max(max_deficit, static_cast<uint32_t>(3u - diff));
                }
            }
        });
        if (max_deficit > 0u) emit_nop_cycles(max_deficit);
    };

    auto record_alu_write = [&](ir3::Reg dst, HazardKind hk = HazardKind::None) {
        bool is_cat23 = false;
        if (!out_shader->code.empty()) {
            const ir3::Category last_cat = ir3::decode_category(out_shader->code.back());
            is_cat23 = (last_cat == ir3::Category::Cat2 || last_cat == ir3::Category::Cat3);
        }
        invalidate_known_const_reg(dst);
        for_each_sched_slot(dst, [&](size_t s) {
            last_write_cycle[s] = cycle;
            last_write_is_half[s] = dst.is_half() ? 1u : 0u;
            if (is_cat23) {
                last_cat23_write_cycle[s] = cycle;
                if (s < 384u) {
                    recent_cat23_writes[recent_cat23_head] = {static_cast<uint16_t>(s), cycle};
                    recent_cat23_head = (recent_cat23_head + 1u) & 15u;
                }
            }
            pending_hazard[s] = hk;
        });
        // Per Adreno IR3 hardware pipeline rules, Cat5/Cat6 instructions (HazardKind::Sy)
        // execute asynchronously and do NOT advance the ALU delay slot counter.
        if (hk != HazardKind::Sy) {
            ++cycle;
        }
    };

    std::string missing_err;
    auto find_alloc = [&](uint32_t id) -> const RegAlloc* {
        auto it = allocs.find(id);
        if (it == allocs.end()) {
            if (missing_err.empty()) {
                missing_err = "missing RegAlloc for value %" + std::to_string(id) +
                              " in shader " + fn.name;
            }
            return nullptr;
        }
        return &it->second;
    };

    auto reset_bb_const_cache = [&]() {
        bb_const_reg.clear();
        bb_const_ptr_reg.clear();
        bb_const_active_mask = cur_inst_const_mask;
    };

    auto alloc_temp_scalar = [&](bool is_h) -> ir3::Reg {
        const RegMask waw_avoid = build_waw_avoid();
        const RegMask& known_avoid = known_const_mask;
        const RegMask bb_busy =
            inst_live_mask[cur_idx].combined(bb_const_active_mask).combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
        const RegMask bb_pref = bb_busy.combined(waw_avoid).combined(known_avoid);
        const uint32_t occ_cliff = current_occ_cliff_v4();
        auto reg_exceeds_cliff = [&](const std::optional<ir3::Reg>& cand) noexcept -> bool {
            if (!cand.has_value()) return false;
            return is_h ? (static_cast<uint32_t>(cand->num) >= occ_cliff * 2u)
                        : (static_cast<uint32_t>(cand->num) >= occ_cliff);
        };
        std::optional<ir3::Reg> r =
            is_h ? find_half_scalar(bb_pref) : find_full_scalar(bb_pref, prefer_high);
        if (!r.has_value() || reg_exceeds_cliff(r)) {
            const RegMask bb_cool = bb_busy.combined(waw_avoid);
            r = is_h ? find_half_scalar(bb_cool) : find_full_scalar(bb_cool, prefer_high);
        }
        if (!r.has_value() || reg_exceeds_cliff(r)) {
            r = is_h ? find_half_scalar(bb_busy) : find_full_scalar(bb_busy, prefer_high);
        }
        if (!r.has_value() || reg_exceeds_cliff(r)) {
            reset_bb_const_cache();
            const RegMask inst_busy =
                inst_live_mask[cur_idx].combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
            const RegMask inst_cool = inst_busy.combined(waw_avoid);
            r = is_h ? find_half_scalar(inst_cool) : find_full_scalar(inst_cool, prefer_high);
            if (!r.has_value() || reg_exceeds_cliff(r)) {
                r = is_h ? find_half_scalar(inst_busy) : find_full_scalar(inst_busy, prefer_high);
            }
        }
        if (!r.has_value()) {
            if (reg_pressure_err.empty()) {
                reg_pressure_err =
                    std::string("register pressure exceeded 48 ") +
                    (is_h ? "half-vec4" : "full-vec4") + " limit in " + fn.name;
            }
            return is_h ? ir3::make_half_reg(0u, 0u) : ir3::make_full_reg(0u, 0u);
        }
        cur_inst_temp_mask.or_with(mask_for_reg(*r));
        record_footprint(*r);
        return *r;
    };

    auto alloc_temp_vec2 = [&]() -> std::pair<ir3::Reg, ir3::Reg> {
        const RegMask waw_avoid = build_waw_avoid();
        // Avoid colliding with destination registers of the next few instructions (especially
        // back-to-back `saml` outputs) so a UV temp pair never triggers a false `(sy)` WAR stall!
        RegMask upcoming_dst_avoid{};
        for (size_t look = cur_idx + 1u, seen = 0u; look < fn.insts.size() && seen < 8u; ++look) {
            const Inst& fut = fn.insts[look];
            if (fut.dead) continue;
            if (fut.op == Op::Label || fut.op == Op::Branch || fut.op == Op::CondBranch ||
                fut.op == Op::Return) {
                break;
            }
            ++seen;
            auto fit = allocs.find(fut.id);
            if (fit != allocs.end()) {
                const bool is_v4 = is_tex_vec4_op(fut.op) && (scalar_tex_ids.count(fut.id) == 0u);
                upcoming_dst_avoid.or_with(is_v4 ? mask_for_vec4(fit->second.reg)
                                                 : mask_for_reg(fit->second.reg));
            }
        }
        const RegMask bb_busy =
            inst_live_mask[cur_idx].combined(bb_const_active_mask).combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
        const uint32_t cliff_cap = current_occ_cliff_v4();
        // Rotate temp UV pairs away from in-flight Cat5/Cat6 WAR source registers & upcoming dsts
        // strictly within the current FD750 occupancy cliff at 0 occupancy cost!
        std::optional<std::pair<ir3::Reg, ir3::Reg>> p;
        if (!pending_tex_war_mask.empty() || !upcoming_dst_avoid.empty()) {
            const RegMask avoid_all = bb_busy.combined(pending_tex_war_mask).combined(upcoming_dst_avoid).combined(waw_avoid);
            p = find_full_vec2_in_cap(avoid_all, prefer_high, cliff_cap);
            if (!p.has_value()) {
                p = find_full_vec2_in_cap(bb_busy.combined(pending_tex_war_mask).combined(upcoming_dst_avoid), prefer_high, cliff_cap);
            }
            if (!p.has_value() && !pending_tex_war_mask.empty()) {
                p = find_full_vec2_in_cap(bb_busy.combined(pending_tex_war_mask).combined(waw_avoid), prefer_high, cliff_cap);
            }
            if (!p.has_value() && !pending_tex_war_mask.empty()) {
                p = find_full_vec2_in_cap(bb_busy.combined(pending_tex_war_mask), prefer_high, cliff_cap);
            }
        }
        if (!p.has_value()) {
            p = find_full_vec2_in_cap(bb_busy.combined(waw_avoid), prefer_high, cliff_cap);
        }
        if (!p.has_value()) {
            p = find_full_vec2_in_cap(bb_busy, prefer_high, cliff_cap);
        }
        if (!p.has_value()) {
            reset_bb_const_cache();
            const RegMask inst_busy =
                inst_live_mask[cur_idx].combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
            p = find_full_vec2_in_cap(inst_busy, prefer_high, cliff_cap);
            if (!p.has_value()) {
                p = find_full_vec2(inst_busy, prefer_high);
            }
        }
        if (!p.has_value()) {
            if (reg_pressure_err.empty()) {
                reg_pressure_err = "register pressure exceeded 48 full-vec4 limit in " + fn.name;
            }
            return {ir3::make_full_reg(0u, 0u), ir3::make_full_reg(0u, 1u)};
        }
        cur_inst_temp_mask.or_with(mask_for_ptr(p->first, p->second));
        record_footprint(p->first);
        record_footprint(p->second);
        return *p;
    };

    auto alloc_temp_vec3 = [&]() -> std::array<ir3::Reg, 3> {
        const uint32_t cliff_cap = current_occ_cliff_v4();
        auto find_run3 = [&](const RegMask& busy, uint32_t cap_v4) -> std::optional<uint32_t> {
            const uint32_t f_lim = std::min<uint32_t>(192u, cap_v4 * 4u);
            for (uint32_t f = 0u; f + 3u <= f_lim; ++f) {
                if (!busy.test_range(f * 2u, 6u)) return f;
            }
            return std::nullopt;
        };
        const RegMask bb_busy =
            inst_live_mask[cur_idx].combined(bb_const_active_mask).combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
        std::optional<uint32_t> base_f = find_run3(bb_busy, cliff_cap);
        if (!base_f.has_value()) {
            reset_bb_const_cache();
            const RegMask inst_busy =
                inst_live_mask[cur_idx].combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
            base_f = find_run3(inst_busy, cliff_cap);
            if (!base_f.has_value()) {
                base_f = find_run3(inst_busy, 48u);
            }
        }
        const uint32_t bf = base_f.value_or(0u);
        if (!base_f.has_value() && reg_pressure_err.empty()) {
            reg_pressure_err = "register pressure exceeded 48 full-vec4 limit in " + fn.name;
        }
        const ir3::Reg r0 = ir3::make_full_reg(static_cast<uint8_t>((bf + 0u) >> 2u),
                                               static_cast<uint8_t>((bf + 0u) & 0x3u));
        const ir3::Reg r1 = ir3::make_full_reg(static_cast<uint8_t>((bf + 1u) >> 2u),
                                               static_cast<uint8_t>((bf + 1u) & 0x3u));
        const ir3::Reg r2 = ir3::make_full_reg(static_cast<uint8_t>((bf + 2u) >> 2u),
                                               static_cast<uint8_t>((bf + 2u) & 0x3u));
        cur_inst_temp_mask.or_with(mask_for_reg(r0));
        cur_inst_temp_mask.or_with(mask_for_reg(r1));
        cur_inst_temp_mask.or_with(mask_for_reg(r2));
        record_footprint(r0);
        record_footprint(r1);
        record_footprint(r2);
        return {r0, r1, r2};
    };

    auto alloc_temp_vec4 = [&](bool is_h) -> ir3::Reg {
        const uint32_t cliff_cap = current_occ_cliff_v4();
        auto v4_exceeds_cliff = [&](const std::optional<ir3::Reg>& cand) noexcept -> bool {
            if (!cand.has_value()) return false;
            return is_h ? (static_cast<uint32_t>(cand->num) >= cliff_cap * 2u)
                        : (static_cast<uint32_t>(cand->num) >= cliff_cap);
        };
        const RegMask bb_busy =
            inst_live_mask[cur_idx].combined(bb_const_active_mask).combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
        std::optional<ir3::Reg> p = is_h ? find_half_vec4(bb_busy) : find_full_vec4(bb_busy, prefer_high);
        if (!p.has_value() || v4_exceeds_cliff(p)) {
            reset_bb_const_cache();
            const RegMask inst_busy =
                inst_live_mask[cur_idx].combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
            p = is_h ? find_half_vec4(inst_busy) : find_full_vec4(inst_busy, prefer_high);
        }
        const ir3::Reg base = p.value_or(is_h ? ir3::make_half_reg(0u, 0u) : ir3::make_full_reg(0u, 0u));
        if (!p.has_value() && reg_pressure_err.empty()) {
            reg_pressure_err = std::string("register pressure exceeded 48 ") +
                               (is_h ? "half-vec4" : "full-vec4") + " limit in " + fn.name;
        }
        cur_inst_temp_mask.or_with(mask_for_vec4(base));
        record_footprint(base);
        return base;
    };

    auto alloc_temp_vecN = [&](uint8_t count) -> std::vector<ir3::Reg> {
        const uint32_t n = std::max<uint32_t>(1u, std::min<uint32_t>(count, 12u));
        const uint32_t cliff_cap = current_occ_cliff_v4();
        auto find_run = [&](const RegMask& busy, uint32_t cap_v4) -> std::optional<uint32_t> {
            const uint32_t f_lim = std::min<uint32_t>(192u, cap_v4 * 4u);
            for (uint32_t f = 0u; f + n <= f_lim; ++f) {
                if (!busy.test_range(f * 2u, n * 2u)) return f;
            }
            return std::nullopt;
        };
        const RegMask bb_busy =
            inst_live_mask[cur_idx].combined(bb_const_active_mask).combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
        std::optional<uint32_t> base_f = find_run(bb_busy, cliff_cap);
        if (!base_f.has_value()) {
            reset_bb_const_cache();
            const RegMask inst_busy =
                inst_live_mask[cur_idx].combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
            base_f = find_run(inst_busy, cliff_cap);
            if (!base_f.has_value()) {
                base_f = find_run(inst_busy, 48u);
            }
        }
        const uint32_t bf = base_f.value_or(0u);
        if (!base_f.has_value() && reg_pressure_err.empty()) {
            reg_pressure_err = "register pressure exceeded 48 full-vec4 limit in " + fn.name;
        }
        std::vector<ir3::Reg> regs;
        regs.reserve(n);
        for (uint32_t k = 0u; k < n; ++k) {
            const uint32_t f = bf + k;
            const ir3::Reg r = ir3::make_full_reg(static_cast<uint8_t>(f >> 2u),
                                                  static_cast<uint8_t>(f & 0x3u));
            cur_inst_temp_mask.or_with(mask_for_reg(r));
            record_footprint(r);
            regs.push_back(r);
        }
        return regs;
    };

    auto prepare_cat56_reads = [&](const std::vector<ir3::Reg>& srcs) -> ir3::SyncFlags {
        ir3::SyncFlags sync = prepare_reads(srcs, 6u);
        if (sync.ss) {
            out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
            ++cycle;
            sync.ss = false;
        }
        return sync;
    };

    auto materialize_const_ptr = [&](uint64_t imm_bits) -> RegAlloc {
        if (auto hit = bb_const_ptr_reg.find(imm_bits); hit != bb_const_ptr_reg.end()) {
            cur_inst_const_mask.or_with(mask_for_ptr(hit->second.first, hit->second.second));
            return RegAlloc{hit->second.first, hit->second.second, true, imm_bits, HazardKind::None};
        }
        const uint32_t cliff_cap = current_occ_cliff_v4();
        const RegMask bb_busy =
            bb_live_mask[cur_bb_idx].combined(bb_const_active_mask).combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
        bool cacheable = true;
        auto p = find_full_vec2_in_cap(bb_busy, prefer_high, cliff_cap);
        if (!p.has_value()) {
            reset_bb_const_cache();
            cacheable = false;
            const RegMask inst_busy =
                inst_live_mask[cur_idx].combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
            p = find_full_vec2_in_cap(inst_busy, prefer_high, cliff_cap);
            if (!p.has_value()) {
                p = find_full_vec2(inst_busy, prefer_high);
            }
        }
        if (!p.has_value()) {
            if (reg_pressure_err.empty()) {
                reg_pressure_err = "register pressure exceeded 48 full-vec4 limit in " + fn.name;
            }
            return RegAlloc{ir3::make_full_reg(0u, 0u), ir3::make_full_reg(0u, 1u), true, imm_bits, HazardKind::None};
        }
        out_shader->code.push_back(
            ir3::emit_mov_imm(p->first, ir3::DataType::U32, static_cast<uint32_t>(imm_bits)));
        record_alu_write(p->first);
        out_shader->code.push_back(ir3::emit_mov_imm(
            p->second, ir3::DataType::U32, static_cast<uint32_t>(imm_bits >> 32u)));
        record_alu_write(p->second);
        const RegMask pm = mask_for_ptr(p->first, p->second);
        cur_inst_const_mask.or_with(pm);
        record_footprint(p->first);
        record_footprint(p->second);
        if (cacheable) {
            bb_const_ptr_reg[imm_bits] = *p;
            bb_const_active_mask.or_with(pm);
        }
        return RegAlloc{p->first, p->second, true, imm_bits, HazardKind::None};
    };

    auto materialize_param_ptr = [&](uint32_t param_index) -> RegAlloc {
        const uint64_t pkey = 0x8000000000000000ull | static_cast<uint64_t>(param_index);
        if (auto hit = bb_const_ptr_reg.find(pkey); hit != bb_const_ptr_reg.end()) {
            cur_inst_const_mask.or_with(mask_for_ptr(hit->second.first, hit->second.second));
            return RegAlloc{hit->second.first, hit->second.second, false, 0ull, HazardKind::None};
        }
        const uint32_t cliff_cap = current_occ_cliff_v4();
        const RegMask bb_busy =
            bb_live_mask[cur_bb_idx].combined(bb_const_active_mask).combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
        bool cacheable = true;
        auto p = find_full_vec2_in_cap(bb_busy, prefer_high, cliff_cap);
        if (!p.has_value()) {
            reset_bb_const_cache();
            cacheable = false;
            const RegMask inst_busy =
                inst_live_mask[cur_idx].combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
            p = find_full_vec2_in_cap(inst_busy, prefer_high, cliff_cap);
            if (!p.has_value()) {
                p = find_full_vec2(inst_busy, prefer_high);
            }
        }
        if (!p.has_value()) {
            if (reg_pressure_err.empty()) {
                reg_pressure_err = "register pressure exceeded 48 full-vec4 limit in " + fn.name;
            }
            return RegAlloc{ir3::make_full_reg(0u, 0u), ir3::make_full_reg(0u, 1u), false, 0ull, HazardKind::None};
        }
        const uint16_t c_lo = static_cast<uint16_t>(param_index * 2u);
        const uint16_t c_hi = static_cast<uint16_t>(param_index * 2u + 1u);
        out_shader->code.push_back(ir3::emit_mov_const(p->first, ir3::DataType::U32, c_lo));
        record_alu_write(p->first);
        out_shader->code.push_back(ir3::emit_mov_const(p->second, ir3::DataType::U32, c_hi));
        record_alu_write(p->second);
        const RegMask pm = mask_for_ptr(p->first, p->second);
        cur_inst_const_mask.or_with(pm);
        record_footprint(p->first);
        record_footprint(p->second);
        if (cacheable) {
            bb_const_ptr_reg[pkey] = *p;
            bb_const_active_mask.or_with(pm);
        }
        return RegAlloc{p->first, p->second, false, 0ull, HazardKind::None};
    };

    auto ensure_ptr_val = [&](uint32_t id, bool* out_ok = nullptr) -> RegAlloc {
        uint32_t proot = id;
        if (auto ait = alias_root.find(proot); ait != alias_root.end()) proot = ait->second;
        if (auto rpit = remat_param_ptrs.find(proot); rpit != remat_param_ptrs.end()) {
            if (out_ok) *out_ok = true;
            return materialize_param_ptr(rpit->second);
        }
        if (auto cdit = const_defs.find(proot); cdit != const_defs.end()) {
            if (out_ok) *out_ok = true;
            return materialize_const_ptr(cdit->second.imm_bits);
        }
        const uint32_t cv = canon(id);
        auto vcit = var_class.find(cv);
        if (vcit == var_class.end() || vcit->second != VarClass::FullPtr64) {
            // Never reinterpret a 16/32-bit scalar as a 64-bit pointer (hi_reg would be uninitialized).
            if (out_ok) *out_ok = true;
            return materialize_const_ptr(0ull);
        }
        const RegAlloc* rap = find_alloc(id);
        if (!rap) {
            if (out_ok) *out_ok = false;
            return {};
        }
        if (out_ok) *out_ok = true;
        return *rap;
    };

    // Populated once UBO #0 + promoted UBOs #1..#15 constant-file offsets are finalized before Pass 3.
    std::unordered_map<uint32_t, std::pair<uint16_t, ValueType>> promoted_const_cids;

    auto ensure_gpr = [&](uint32_t id, ValueType expected_type) -> ir3::Reg {
        {
            uint32_t proot = id;
            if (auto ait = alias_root.find(proot); ait != alias_root.end()) proot = ait->second;
            if (auto rpit = remat_param_ptrs.find(proot); rpit != remat_param_ptrs.end()) {
                return materialize_param_ptr(rpit->second).reg;
            }
            if (auto pcit = promoted_const_cids.find(proot); pcit != promoted_const_cids.end()) {
                const uint16_t cid = pcit->second.first;
                const ValueType pty = pcit->second.second;
                const uint64_t ckey = (2ull << 32u) | cid;
                if (auto hit = bb_const_reg.find(ckey); hit != bb_const_reg.end()) {
                    cur_inst_const_mask.or_with(mask_for_reg(hit->second));
                    return hit->second;
                }
                const RegMask waw_avoid = build_waw_avoid();
                const RegMask bb_busy =
                    bb_live_mask[cur_bb_idx].combined(bb_const_active_mask).combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
                bool cacheable = true;
                std::optional<ir3::Reg> r = find_full_scalar(bb_busy.combined(waw_avoid), false);
                if (!r.has_value()) r = find_full_scalar(bb_busy, false);
                if (!r.has_value()) {
                    reset_bb_const_cache();
                    cacheable = false;
                    const RegMask inst_busy =
                        inst_live_mask[cur_idx].combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
                    r = find_full_scalar(inst_busy.combined(waw_avoid), false);
                    if (!r.has_value()) r = find_full_scalar(inst_busy, false);
                }
                if (!r.has_value()) {
                    if (reg_pressure_err.empty()) {
                        reg_pressure_err = "register pressure exceeded 48 full-vec4 limit in " + fn.name;
                    }
                    return ir3::make_full_reg(0u, 0u);
                }
                if (is_cat23_waw_hot(*r)) guard_cat1_waw(*r);
                out_shader->code.push_back(ir3::emit_mov_const(*r, to_ir3_type(pty), cid));
                record_alu_write(*r);
                const RegMask rm = mask_for_reg(*r);
                cur_inst_const_mask.or_with(rm);
                record_footprint(*r);
                if (cacheable) {
                    bb_const_reg[ckey] = *r;
                    bb_const_active_mask.or_with(rm);
                }
                return *r;
            }
        }
        if (auto cdit = const_defs.find(id); cdit != const_defs.end()) {
            if (cdit->second.type == ValueType::Ptr64 && expected_type == ValueType::Ptr64) {
                return materialize_const_ptr(cdit->second.imm_bits).reg;
            }
            const ValueType actual_ty =
                (cdit->second.type == ValueType::Ptr64) ? expected_type : cdit->second.type;
            const bool is_h = is_half_type(actual_ty);
            const uint32_t imm_u32 = static_cast<uint32_t>(cdit->second.imm_bits & 0xffffffffull);
            const uint64_t ckey = (static_cast<uint64_t>(is_h ? 1u : 0u) << 32u) | imm_u32;
            if (auto fhit = fn_const_reg.find(ckey); fhit != fn_const_reg.end()) {
                return fhit->second;
            }
            if (auto hit = bb_const_reg.find(ckey); hit != bb_const_reg.end()) {
                cur_inst_const_mask.or_with(mask_for_reg(hit->second));
                return hit->second;
            }
            // Check intra-block per-register known-constant cache (works even when bb_live_mask
            // is saturated, while staying strictly inside free lanes of inst_live_mask[cur_idx]).
            const RegMask cur_blocked =
                inst_live_mask[cur_idx].combined(cur_inst_temp_mask);
            for (int wi = 0; wi < 6; ++wi) {
                uint64_t bits = known_const_mask.w[wi];
                while (bits != 0ull) {
                    const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                    bits &= (bits - 1ull);
                    const size_t s = static_cast<size_t>(wi) * 64u + b;
                    const auto& kc = known_const[s];
                    if (!kc.valid || kc.is_half != is_h || kc.imm_bits != imm_u32) continue;
                    const RegMask km = mask_for_reg(kc.reg);
                    if (cur_blocked.intersects(km)) continue;
                    cur_inst_const_mask.or_with(km);
                    known_const[s].last_use_cycle = cycle;
                    return kc.reg;
                }
            }
            const RegMask waw_avoid = build_waw_avoid();
            const RegMask& known_avoid = known_const_mask;
            const RegMask bb_busy =
                bb_live_mask[cur_bb_idx].combined(bb_const_active_mask).combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
            const uint32_t occ_cliff = current_occ_cliff_v4();
            auto exceeds_cliff = [&](const std::optional<ir3::Reg>& cand) noexcept -> bool {
                if (!cand.has_value()) return false;
                return is_h ? (static_cast<uint32_t>(cand->num) >= occ_cliff * 2u)
                            : (static_cast<uint32_t>(cand->num) >= occ_cliff);
            };
            bool cacheable = true;
            std::optional<ir3::Reg> r =
                is_h ? find_half_scalar(bb_busy.combined(waw_avoid))
                     : find_full_scalar(bb_busy.combined(waw_avoid), prefer_high);
            if (!r.has_value() || exceeds_cliff(r)) {
                r = is_h ? find_half_scalar(bb_busy) : find_full_scalar(bb_busy, prefer_high);
            }
            if (exceeds_cliff(r)) {
                // Never cross an FD750 wave-occupancy cliff just to keep a BB-cached constant.
                r.reset();
            }
            if (!r.has_value()) {
                reset_bb_const_cache();
                cacheable = false;
                const RegMask inst_busy =
                    inst_live_mask[cur_idx].combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
                const RegMask inst_pref = inst_busy.combined(waw_avoid).combined(known_avoid);
                r = is_h ? find_half_scalar(inst_pref) : find_full_scalar(inst_pref, prefer_high);
                if (!r.has_value() || exceeds_cliff(r)) {
                    const RegMask inst_cool = inst_busy.combined(waw_avoid);
                    r = is_h ? find_half_scalar(inst_cool)
                             : find_full_scalar(inst_cool, prefer_high);
                }
                if (!r.has_value() || exceeds_cliff(r)) {
                    r = is_h ? find_half_scalar(inst_busy)
                             : find_full_scalar(inst_busy, prefer_high);
                }
            }
            if (!r.has_value()) {
                if (reg_pressure_err.empty()) {
                    reg_pressure_err =
                        std::string("register pressure exceeded 48 ") +
                        (is_h ? "half-vec4" : "full-vec4") + " limit in " + fn.name;
                }
                return is_h ? ir3::make_half_reg(0u, 0u) : ir3::make_full_reg(0u, 0u);
            }
            if (is_cat23_waw_hot(*r)) {
                guard_cat1_waw(*r);
            }
            const ir3::DataType dt = to_ir3_type(actual_ty);
            out_shader->code.push_back(
                ir3::emit_mov_imm(*r, dt, imm_u32));
            record_alu_write(*r);
            const RegMask rm = mask_for_reg(*r);
            cur_inst_const_mask.or_with(rm);
            record_footprint(*r);
            if (cacheable) {
                bb_const_reg[ckey] = *r;
                bb_const_active_mask.or_with(rm);
            } else {
                const uint32_t enc = r->encoded_id();
                if (enc < 192u) {
                    const size_t primary = is_h ? static_cast<size_t>(enc) : static_cast<size_t>(enc * 2u);
                    known_const[primary] = KnownConstSlot{true, is_h, *r, imm_u32, cycle};
                    known_const_mask.set_range(static_cast<uint32_t>(primary), 1u);
                }
            }
            return *r;
        }
        const RegAlloc* rap = find_alloc(id);
        return rap ? rap->reg : ir3::make_full_reg(0u, 0u);
    };

    auto get_dst_alloc = [&](uint32_t id) -> const RegAlloc* {
        return find_alloc(id);
    };

    auto flush_alu_delay_for_branch = [&]() {
        uint32_t max_deficit = 0u;
        for (uint64_t wc : last_write_cycle) {
            if (wc == 0u) continue;
            const uint64_t diff = cycle - wc;
            if (diff < 6u) {
                max_deficit = std::max(max_deficit, static_cast<uint32_t>(6u - diff));
            }
        }
        if (max_deficit > 0u) emit_nop_cycles(max_deficit);
    };

    auto dt_matching_reg = [](ir3::Reg r, ValueType hint_ty, bool force_signed = false) noexcept -> ir3::DataType {
        const bool h = r.is_half();
        if (is_float_type(hint_ty)) return h ? ir3::DataType::F16 : ir3::DataType::F32;
        if (force_signed || hint_ty == ValueType::I16 || hint_ty == ValueType::I32) {
            return h ? ir3::DataType::S16 : ir3::DataType::S32;
        }
        return h ? ir3::DataType::U16 : ir3::DataType::U32;
    };

    auto coerce_reg_width = [&](ir3::Reg r, ValueType target_ty) -> ir3::Reg {
        const bool want_half = is_half_type(target_ty);
        if (r.is_p0() || r.is_half() == want_half) return r;
        const ir3::Reg conv = alloc_temp_scalar(want_half);
        const ir3::SyncFlags sync_cov = prepare_reads({r}, 3u);
        const ir3::DataType src_dt = dt_matching_reg(r, target_ty);
        const ir3::DataType dst_dt = dt_matching_reg(conv, target_ty);
        out_shader->code.push_back(ir3::emit_mov_gpr(conv, dst_dt, r, src_dt, sync_cov));
        record_alu_write(conv);
        return conv;
    };

    struct PendingOutput {
        uint8_t slot = 0;
        uint8_t comp = 0;
        StageOutputKind kind = StageOutputKind::Varying;
        uint32_t src_id = 0;
        ValueType type = ValueType::F32;
    };
    std::vector<PendingOutput> pending_outputs;

    std::unordered_map<uint32_t, size_t> label_insn_idx;
    std::vector<BranchPatch> patches;
    struct CondBranchPair {
        size_t cmp_idx = 0; // cmps.* p0.x, ...
        size_t br_idx = 0;  // br p0.x, #hi_pc
        uint32_t true_label = 0;
        uint32_t false_label = 0;
        uint8_t pred_comp = 0;
        ir3::Cond swap_cond = ir3::Cond::Eq;
    };
    std::vector<CondBranchPair> cond_pairs;
    std::vector<size_t> kill_br_indices;
    std::vector<size_t> non_uniform_exit_br_indices;
    std::vector<size_t> jp_insn_indices;
    size_t prev_bb_idx = 0u;

    // Finalize 4-vec4-aligned constant-file offsets for promoted UBOs #1..#14 (and Fragment per-bin
    // tile consts in ST6_UBO #15) right after UBO #0.
    // Hardware contract (`ir3-cat6.xml` `ldc.k`): `a1.x` is in scalar dwords (`const_vec4_offset * 4`)
    // and MUST be a multiple of 4 vec4s (16 dwords).
    uint32_t ubo0_needed_dw = out_shader->const_dwords_needed;
    for (const auto& b : fn.bindings) {
        if (b.kind == BindingKind::Buffer) {
            ubo0_needed_dw = std::max<uint32_t>(ubo0_needed_dw, (b.slot + 1u) * 2u);
        }
    }
    const uint8_t ubo0_vec4s = (ubo0_needed_dw > 0u)
        ? static_cast<uint8_t>(std::min<uint32_t>(255u, std::max<uint32_t>(4u, ((ubo0_needed_dw + 15u) / 16u) * 4u)))
        : 0u;
    uint32_t cursor_v4 = ubo0_vec4s; // Always a multiple of 4 vec4s
    if (!out_shader->promoted_ubos.empty()) {
        for (PromotedUboInfo& pu : out_shader->promoted_ubos) {
            cursor_v4 = (cursor_v4 + 3u) & ~3u;
            pu.const_vec4_offset = cursor_v4;
            cursor_v4 += (pu.vec4_count + 3u) & ~3u;
        }
        out_shader->const_dwords_needed = std::max<uint32_t>(
            out_shader->const_dwords_needed, cursor_v4 * 4u);
        for (const auto& [vid, spec] : promoted_load_specs) {
            if (spec.direct_c32 && spec.promo_idx < out_shader->promoted_ubos.size()) {
                const uint16_t cid = static_cast<uint16_t>(
                    out_shader->promoted_ubos[spec.promo_idx].const_vec4_offset * 4u +
                    (spec.byte_offset / 4u));
                promoted_const_cids[vid] = {cid, spec.val_type};
            }
        }
    }
    const bool frag_ubo15_tile_consts =
        (fn.stage == ShaderStage::Fragment && out_shader->uses_tile_consts);
    if (frag_ubo15_tile_consts) {
        cursor_v4 = (cursor_v4 + 3u) & ~3u;
        out_shader->tile_const_vec4 = cursor_v4;
        cursor_v4 += 4u; // 4 vec4s (64B) loaded via `ldc.4.k` from ST6_UBO #15
        out_shader->const_dwords_needed = std::max<uint32_t>(
            out_shader->const_dwords_needed, cursor_v4 * 4u);
    }

    auto try_const_pool_f32 = [&](uint32_t vid, uint16_t* out_cid, bool* out_neg) -> bool {
        uint32_t root = vid;
        if (auto ait = alias_root.find(root); ait != alias_root.end()) root = ait->second;
        if (auto pcit = promoted_const_cids.find(root); pcit != promoted_const_cids.end()) {
            *out_cid = pcit->second.first;
            *out_neg = false;
            return true;
        }
        if (lit_const_slot.empty()) return false;
        auto it = const_defs.find(root);
        if (it == const_defs.end()) return false;
        if (!is_float_type(it->second.type) || is_half_type(it->second.type)) return false;
        const uint32_t raw = static_cast<uint32_t>(it->second.imm_bits & 0xffffffffull);
        const bool neg = (raw & 0x80000000u) != 0u;
        const uint32_t mag = raw & 0x7fffffffu;
        if (mag < 0x7f800000u) {
            if (auto sit = lit_const_slot.find(mag); sit != lit_const_slot.end()) {
                *out_cid = sit->second;
                *out_neg = neg;
                return true;
            }
        }
        if (auto sit = lit_const_slot.find(raw); sit != lit_const_slot.end()) {
            *out_cid = sit->second;
            *out_neg = false;
            return true;
        }
        return false;
    };

    auto try_const_pool_u32 = [&](uint32_t vid, uint16_t* out_cid) -> bool {
        uint32_t root = vid;
        if (auto ait = alias_root.find(root); ait != alias_root.end()) root = ait->second;
        if (auto pcit = promoted_const_cids.find(root); pcit != promoted_const_cids.end()) {
            *out_cid = pcit->second.first;
            return true;
        }
        if (lit_const_slot.empty()) return false;
        auto it = const_defs.find(root);
        if (it == const_defs.end()) return false;
        if (it->second.type == ValueType::Ptr64 || is_float_type(it->second.type) ||
            is_half_type(it->second.type)) {
            return false;
        }
        const uint32_t raw = static_cast<uint32_t>(it->second.imm_bits & 0xffffffffull);
        if (auto sit = lit_const_slot.find(raw); sit != lit_const_slot.end()) {
            *out_cid = sit->second;
            return true;
        }
        return false;
    };

    // Adreno 750 (`a7xx_gen3`, `load_shader_consts_via_preamble = True`): load UBO #0, all promoted
    // UBOs #1..#14, and optional Fragment per-bin GMEM tile consts (UBO #15) via `ldc.k` in preamble.
    if (fn.stage == ShaderStage::Vertex || fn.stage == ShaderStage::Fragment ||
        is_compute_like_stage(fn.stage)) {
        const uint32_t num_ubo_loads =
            (ubo0_vec4s > 0u ? 1u : 0u) +
            static_cast<uint32_t>(out_shader->promoted_ubos.size()) +
            (frag_ubo15_tile_consts ? 1u : 0u);
        if (num_ubo_loads > 0u) {
            const int32_t shps_rel = static_cast<int32_t>(2u + num_ubo_loads * 3u + 1u);
            const int32_t getone_rel = shps_rel - 1;
            out_shader->code.push_back(ir3::emit_shps(shps_rel));
            out_shader->code.push_back(ir3::emit_getone(getone_rel));
            // Batch all preamble `ldc.k` loads in flight before the single `(sy)(ss)shpe`:
            // `(ss)` on subsequent `mova1.u a1.x` resolves the `a1.x` WAR hazard once the prior
            // `ldc.k` has consumed `a1.x` without waiting for DRAM completion (`(sy)`).
            bool issued_ldc = false;
            auto emit_preamble_ldc = [&](uint16_t a1_dwords, uint8_t cnt, uint8_t ubo_slot) {
                const ir3::SyncFlags mov_sync = issued_ldc ? ir3::SyncFlags{.ss = true} : ir3::SyncFlags{};
                out_shader->code.push_back(ir3::emit_mova1_imm(a1_dwords, mov_sync, true));
                out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true, .repeat = 5u}));
                out_shader->code.push_back(ir3::emit_ldc_k(cnt, 0u, ubo_slot));
                issued_ldc = true;
            };
            if (ubo0_vec4s > 0u) {
                emit_preamble_ldc(0u, ubo0_vec4s, 0u);
            }
            for (const PromotedUboInfo& pu : out_shader->promoted_ubos) {
                const uint16_t a1_dwords = static_cast<uint16_t>(pu.const_vec4_offset * 4u);
                const uint8_t cnt = static_cast<uint8_t>(std::min<uint32_t>(255u, pu.vec4_count));
                emit_preamble_ldc(a1_dwords, cnt, static_cast<uint8_t>(pu.ubo_slot));
            }
            if (frag_ubo15_tile_consts) {
                const uint16_t a1_dwords = static_cast<uint16_t>(out_shader->tile_const_vec4 * 4u);
                emit_preamble_ldc(a1_dwords, 4u, 15u);
            }
            out_shader->code.push_back(ir3::emit_shpe(ir3::SyncFlags{.sy = true, .ss = true}));
            jp_insn_indices.push_back(out_shader->code.size());
            mark_block_boundary();
            out_shader->has_early_preamble = true;
            cycle += 12u;
        }
    }

    // Materialize function-wide hoisted constants ONCE at function entry (dominating every BB).
    for (const HoistedConst& hc : hoisted_consts) {
        out_shader->code.push_back(ir3::emit_mov_imm(hc.reg, hc.dt, hc.imm_bits));
        record_alu_write(hc.reg);
    }
    if (has_hoisted_simd_lane) {
        out_shader->code.push_back(ir3::emit_getfiberid(hoisted_simd_lane_reg, ir3::DataType::U32));
        record_alu_write(hoisted_simd_lane_reg, HazardKind::Ss);
        const ir3::SyncFlags sf = prepare_reads({hoisted_simd_lane_reg}, 3u);
        out_shader->code.push_back(ir3::emit_cat2(
            ir3::Cat2Op::AndB, hoisted_simd_lane_reg,
            ir3::MultiSrc::from_gpr(hoisted_simd_lane_reg),
            ir3::MultiSrc::from_imm11(31), true, false, ir3::Cond::Lt, sf));
        record_alu_write(hoisted_simd_lane_reg);
    }

    // Non-uniform compute grid guard (`dispatchThreads:threadsPerThreadgroup:`): early-exit any
    // out-of-bounds thread when the kernel has no workgroup barrier (`bar.g` requires uniform entry).
    if (fn.stage == ShaderStage::Compute && fn.uses_non_uniform_grid && !out_shader->uses_barrier &&
        out_shader->uses_tile_consts && out_shader->uses_cs_dispatch_consts && !fn.insts.empty()) {
        cur_idx = 0u;
        cur_bb_idx = 0u;
        cur_inst_const_mask = RegMask{};
        cur_inst_temp_mask = RegMask{};
        const uint16_t sz_cbase = static_cast<uint16_t>(out_shader->cs_dispatch_const_vec4 * 4u);
        const uint16_t tile_cbase = static_cast<uint16_t>(out_shader->tile_const_vec4 * 4u);
        const ir3::Reg wg_r = alloc_temp_scalar(false);
        const ir3::Reg sz_r = alloc_temp_scalar(false);
        const ir3::Reg oob = alloc_temp_scalar(false);
        const ir3::Reg cmp_r = alloc_temp_scalar(false);
        const std::array<uint16_t, 3> grid_cids = {
            static_cast<uint16_t>(tile_cbase + 10u), // grid_x
            static_cast<uint16_t>(tile_cbase + 11u), // grid_y
            static_cast<uint16_t>(tile_cbase + 0u),  // grid_z (Compute tile_const_vec4+0.x)
        };
        for (uint8_t c = 0u; c < 3u; ++c) {
            out_shader->code.push_back(ir3::emit_mov_gpr(
                wg_r, ir3::DataType::U32, ir3::make_full_reg(48u, c), ir3::DataType::U32));
            record_alu_write(wg_r);
            out_shader->code.push_back(ir3::emit_mov_const(
                sz_r, ir3::DataType::U32, static_cast<uint16_t>(sz_cbase + c)));
            record_alu_write(sz_r);
            const ir3::SyncFlags sy1 = prepare_reads({wg_r, sz_r}, 3u);
            out_shader->code.push_back(ir3::emit_cat3(
                ir3::Cat3Op::MadU24, wg_r, wg_r, sz_r, ir3::make_full_reg(0u, c), false, sy1));
            record_alu_write(wg_r);
            const ir3::SyncFlags sy2 = prepare_reads({wg_r}, 3u);
            const ir3::Reg dst_c = (c == 0u) ? oob : cmp_r;
            out_shader->code.push_back(ir3::emit_cat2(
                ir3::Cat2Op::CmpsU, dst_c, ir3::MultiSrc::from_gpr(wg_r),
                ir3::MultiSrc::from_const(grid_cids[c]), true, false, ir3::Cond::Ge, sy2));
            record_alu_write(dst_c);
            if (c > 0u) {
                const ir3::SyncFlags sy3 = prepare_reads({oob, cmp_r}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::OrB, oob, ir3::MultiSrc::from_gpr(oob),
                    ir3::MultiSrc::from_gpr(cmp_r), true, false, ir3::Cond::Lt, sy3));
                record_alu_write(oob);
            }
        }
        const ir3::Reg p0x = ir3::make_p0_reg(0u);
        const ir3::SyncFlags sy4 = prepare_reads({oob}, 3u);
        out_shader->code.push_back(ir3::emit_cat2(
            ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(oob),
            ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Ne, sy4));
        record_alu_write(p0x);
        (void)prepare_reads({p0x}, 6u);
        flush_alu_delay_for_branch();
        non_uniform_exit_br_indices.push_back(out_shader->code.size());
        out_shader->code.push_back(ir3::emit_br(0u, 0, false));
        ++cycle;
        mark_block_boundary();
    }

    // Identify single-use Op::ICmp or NaN-safe Op::FCmp immediately feeding Op::CondBranch in
    // the same BB so we fuse them directly into `cmps.{s,u,f}.<cond> p0.x, lhs, rhs` (saving
    // 1 insn + 2..3-cycle stall per branch while keeping `br p0.x, #hi` INV1=0 + `jump #lo`).
    std::unordered_set<size_t> fused_icmp_skip;
    std::unordered_map<size_t, size_t> fused_br_icmp;
    std::unordered_set<size_t> fused_fcmp_skip;
    std::unordered_map<size_t, size_t> fused_br_fcmp;
    {
        std::unordered_map<uint32_t, uint32_t> use_cnt;
        std::unordered_set<uint32_t> phi_tgts;
        for (const Inst& ins : fn.insts) {
            if (ins.dead) continue;
            if (ins.op == Op::Mov && ins.aux_id != 0u) phi_tgts.insert(ins.aux_id);
            for (uint32_t op_id : ins.operands) ++use_cnt[op_id];
        }
        for (size_t i = 0u; i < fn.insts.size(); ++i) {
            const Inst& ic = fn.insts[i];
            if (ic.dead || (ic.op != Op::ICmp && ic.op != Op::FCmp) || ic.operands.size() < 2u ||
                use_cnt[ic.id] != 1u || phi_tgts.count(ic.id)) {
                continue;
            }
            size_t nxt = i + 1u;
            while (nxt < fn.insts.size() && fn.insts[nxt].dead) ++nxt;
            if (nxt < fn.insts.size() && fn.insts[nxt].op == Op::CondBranch &&
                !fn.insts[nxt].operands.empty() && fn.insts[nxt].operands[0] == ic.id &&
                inst_to_bb[nxt] == inst_to_bb[i]) {
                if (ic.op == Op::ICmp) {
                    fused_icmp_skip.insert(i);
                    fused_br_icmp[nxt] = i;
                } else {
                    const CmpPred pred = static_cast<CmpPred>(ic.comp);
                    const bool eq_or_ne = (pred == CmpPred::Eq || pred == CmpPred::Ne);
                    bool may_swap = true;
                    const auto tit = lbl_to_bb.find(fn.insts[nxt].param_index);
                    const auto fit = lbl_to_bb.find(fn.insts[nxt].aux_id);
                    if (tit != lbl_to_bb.end() && fit != lbl_to_bb.end()) {
                        may_swap = (fit->second > tit->second) && (fit->second > inst_to_bb[nxt]);
                    }
                    // IEEE-754 NaN safety: Eq<->Ne inversion is always bit-exact; ordered
                    // Lt/Le/Gt/Ge fuse when `nnan`/`fast` is set OR when `CondBranch` won't swap.
                    if (eq_or_ne || ic.fast_math || !may_swap) {
                        fused_fcmp_skip.insert(i);
                        fused_br_fcmp[nxt] = i;
                    }
                }
            }
        }
    }
    auto invert_ir3_cond = [](ir3::Cond c) noexcept -> ir3::Cond {
        switch (c) {
            case ir3::Cond::Lt: return ir3::Cond::Ge;
            case ir3::Cond::Le: return ir3::Cond::Gt;
            case ir3::Cond::Gt: return ir3::Cond::Le;
            case ir3::Cond::Ge: return ir3::Cond::Lt;
            case ir3::Cond::Eq: return ir3::Cond::Ne;
            case ir3::Cond::Ne: return ir3::Cond::Eq;
        }
        return ir3::Cond::Eq;
    };

    auto emit_frag_bary_or_flat = [&](ir3::Reg dst_r, uint32_t varying_scalar_slot,
                                      ir3::Reg ij, bool is_last, bool flat, ValueType ty,
                                      ir3::SyncFlags extra_sync = {}) {
        auto guard_bary = [&](ir3::Reg r) {
            uint32_t max_def = 0u;
            for_each_sched_slot(r, [&](size_t s) {
                if (last_bary_write_cycle[s] != 0u) {
                    const uint64_t diff = cycle - last_bary_write_cycle[s];
                    if (diff <= 4u) {
                        max_def = std::max(max_def, static_cast<uint32_t>(5u - diff));
                    }
                }
            });
            if (max_def > 0u) emit_nop_cycles(max_def);
        };
        auto mark_bary = [&](ir3::Reg r) {
            const uint64_t wcyc = cycle;
            record_alu_write(r);
            for_each_sched_slot(r, [&](size_t s) { last_bary_write_cycle[s] = wcyc; });
        };
        if (flat && dst_r.is_half()) {
            const ir3::Reg rtmp = alloc_temp_scalar(false);
            guard_bary(rtmp);
            out_shader->code.push_back(
                ir3::emit_bary_f(rtmp, varying_scalar_slot, ij, false, true, extra_sync));
            mark_bary(rtmp);
            if (is_last) {
                out_shader->code.push_back(ir3::emit_bary_f(
                    ir3::make_full_reg(63u, 0u), 0u, ij, true, false,
                    ir3::SyncFlags{.ss = true}));
                ++cycle;
            }
            const ir3::SyncFlags sync_cov = prepare_reads({rtmp}, 3u);
            const ir3::DataType src_dt = is_float_type(ty) ? ir3::DataType::F32 : ir3::DataType::U32;
            const ir3::DataType dst_dt = is_float_type(ty) ? ir3::DataType::F16 : ir3::DataType::U16;
            out_shader->code.push_back(ir3::emit_mov_gpr(dst_r, dst_dt, rtmp, src_dt, sync_cov));
            record_alu_write(dst_r);
        } else if (is_last && flat) {
            // FD750 erratum QCTDD10204462: never place (ei) directly on a flat.b;
            // emit flat.b without (ei) followed by dummy `(ss)bary.f (ei)r63.x, 0, ij`.
            guard_bary(dst_r);
            out_shader->code.push_back(
                ir3::emit_bary_f(dst_r, varying_scalar_slot, ij, false, true, extra_sync));
            mark_bary(dst_r);
            out_shader->code.push_back(ir3::emit_bary_f(
                ir3::make_full_reg(63u, 0u), 0u, ij, true, false,
                ir3::SyncFlags{.ss = true}));
            ++cycle;
        } else {
            guard_bary(dst_r);
            out_shader->code.push_back(
                ir3::emit_bary_f(dst_r, varying_scalar_slot, ij, is_last, flat, extra_sync));
            mark_bary(dst_r);
        }
    };

    auto try_const_u32_imm = [&](uint32_t vid, uint32_t* out_val) -> bool {
        uint32_t root = vid;
        if (auto ait = alias_root.find(root); ait != alias_root.end()) root = ait->second;
        auto it = const_defs.find(root);
        if (it == const_defs.end() || it->second.type == ValueType::Ptr64 ||
            is_float_type(it->second.type)) {
            return false;
        }
        *out_val = static_cast<uint32_t>(it->second.imm_bits & 0xffffffffull);
        return true;
    };

    // Identity element bit pattern for wave reductions / prefix scans (kind: 0=Sum,1=Prod,2=Min,3=Max,4=And,5=Or,6=Xor).
    auto wave_reduce_identity_bits = [](ValueType ty, uint8_t kind, bool is_h) noexcept -> uint32_t {
        const bool is_f = is_float_type(ty);
        const bool is_s = (ty == ValueType::I16 || ty == ValueType::I32);
        switch (kind) {
            case 0u: // Sum: 0 / 0.0
                return 0u;
            case 1u: // Product: 1 / 1.0
                return is_f ? (is_h ? 0x3c00u : 0x3f800000u) : 1u;
            case 2u: // Min: +INF / INT_MAX / UINT_MAX
                if (is_f) return is_h ? 0x7c00u : 0x7f800000u;
                if (is_s) return is_h ? 0x7fffu : 0x7fffffffu;
                return is_h ? 0xffffu : 0xffffffffu;
            case 3u: // Max: -INF / INT_MIN / 0
                if (is_f) return is_h ? 0xfc00u : 0xff800000u;
                if (is_s) return is_h ? 0x8000u : 0x80000000u;
                return 0u;
            case 4u: // BitAnd: ~0
                return is_h ? 0xffffu : 0xffffffffu;
            case 5u: // BitOr: 0
            case 6u: // BitXor: 0
            default:
                return 0u;
        }
    };

    // Binary reduction helper used by QuadOp & SimdOp (kind: 0=Sum,1=Prod,2=Min,3=Max,4=And,5=Or,6=Xor).
    auto emit_wave_reduce_binop = [&](ir3::Reg dst, ir3::Reg a, ir3::Reg b, ValueType ty, uint8_t kind) {
        const bool is_h = dst.is_half();
        const bool full = !is_h;
        const bool is_f = is_float_type(ty);
        const bool is_s = (ty == ValueType::I16 || ty == ValueType::I32);
        if (kind == 1u && !is_f) {
            if (is_h) {
                const ir3::SyncFlags sy = prepare_reads({a, b}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::MulS24, dst, ir3::MultiSrc::from_gpr(a),
                    ir3::MultiSrc::from_gpr(b), false, false, ir3::Cond::Lt, sy));
                record_alu_write(dst);
                ++out_shader->stats.int_ops;
            } else {
                const ir3::Reg t0 = alloc_temp_scalar(false);
                const ir3::Reg t1 = alloc_temp_scalar(false);
                const ir3::SyncFlags sy0 = prepare_reads({a, b}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::MullU, t0, ir3::MultiSrc::from_gpr(a),
                    ir3::MultiSrc::from_gpr(b), true, false, ir3::Cond::Lt, sy0));
                record_alu_write(t0);
                const ir3::SyncFlags sy1 = prepare_reads({a, b, t0}, 3u);
                out_shader->code.push_back(ir3::emit_cat3(
                    ir3::Cat3Op::MadshM16, t1, a, b, t0, false, sy1));
                record_alu_write(t1);
                const ir3::SyncFlags sy2 = prepare_reads({b, a, t1}, 3u);
                out_shader->code.push_back(ir3::emit_cat3(
                    ir3::Cat3Op::MadshM16, dst, b, a, t1, false, sy2));
                record_alu_write(dst);
                out_shader->stats.int_ops += 3u;
            }
            return;
        }
        ir3::Cat2Op c2 = ir3::Cat2Op::AddU;
        switch (kind) {
            case 0u: c2 = is_f ? ir3::Cat2Op::AddF : ir3::Cat2Op::AddU; break;
            case 1u: c2 = ir3::Cat2Op::MulF; break;
            case 2u: c2 = is_f ? ir3::Cat2Op::MinF : (is_s ? ir3::Cat2Op::MinS : ir3::Cat2Op::MinU); break;
            case 3u: c2 = is_f ? ir3::Cat2Op::MaxF : (is_s ? ir3::Cat2Op::MaxS : ir3::Cat2Op::MaxU); break;
            case 4u: c2 = ir3::Cat2Op::AndB; break;
            case 5u: c2 = ir3::Cat2Op::OrB; break;
            case 6u: c2 = ir3::Cat2Op::XorB; break;
            default: break;
        }
        const ir3::SyncFlags sy = prepare_reads({a, b}, 3u);
        out_shader->code.push_back(ir3::emit_cat2(
            c2, dst, ir3::MultiSrc::from_gpr(a), ir3::MultiSrc::from_gpr(b),
            full, false, ir3::Cond::Lt, sy));
        record_alu_write(dst);
        if (is_f) {
            if (is_h) ++out_shader->stats.fp16_ops;
            else ++out_shader->stats.fp32_ops;
        } else {
            ++out_shader->stats.int_ops;
        }
    };

    // Pass 3: Lower SnapIR instructions into Adreno 750 ir3 machine words.
    for (size_t idx = 0; idx < fn.insts.size(); ++idx) {
        cur_idx = idx;
        cur_bb_idx = inst_to_bb[idx];
        cur_inst_const_mask = RegMask{};
        cur_inst_temp_mask = RegMask{};
        if (cur_bb_idx != prev_bb_idx) {
            const bool pure_fallthrough =
                (bb_preds[cur_bb_idx].size() == 1u && bb_preds[cur_bb_idx][0] == prev_bb_idx);
            bb_const_reg.clear();
            bb_const_ptr_reg.clear();
            bb_const_active_mask = RegMask{};
            if (!pure_fallthrough) {
                clear_known_consts();
            }
            prev_bb_idx = cur_bb_idx;
        }

        const Inst& ins = fn.insts[idx];
        if (!ins.dead) {
        auto need_ops = [&](size_t n) -> bool {
            if (ins.operands.size() < n) {
                if (missing_err.empty()) {
                    missing_err = std::string("insufficient operands for ") + op_name(ins.op) +
                                  " in shader " + fn.name;
                }
                return false;
            }
            return true;
        };

        switch (ins.op) {
            case Op::ConstF16:
            case Op::ConstF32:
            case Op::ConstU32:
                break;

            case Op::Label: {
                label_insn_idx[ins.aux_id] = out_shader->code.size();
                mark_block_boundary();
                pending_tex_war_mask = RegMask{};
                bb_const_reg.clear();
                bb_const_ptr_reg.clear();
                bb_const_active_mask = RegMask{};
                const bool single_fallthrough =
                    (cur_bb_idx > 0u && bb_preds[cur_bb_idx].size() == 1u &&
                     bb_preds[cur_bb_idx][0] == cur_bb_idx - 1u);
                if (!single_fallthrough) {
                    clear_known_consts();
                }
                break;
            }

            case Op::Param: {
                if (remat_param_ptrs.count(ins.id)) {
                    if (is_param_guaranteed_nonnull(ins.param_index)) {
                        known_valid_ptrs.insert(ins.id);
                    }
                    break;
                }
                const RegAlloc* dst = get_dst_alloc(ins.id);
                if (!dst) break;
                if (ins.type == ValueType::Ptr64) {
                    if (is_param_guaranteed_nonnull(ins.param_index)) {
                        known_valid_ptrs.insert(ins.id);
                    }
                    const uint16_t c_lo = static_cast<uint16_t>(ins.param_index * 2u);
                    const uint16_t c_hi = static_cast<uint16_t>(ins.param_index * 2u + 1u);
                    out_shader->code.push_back(ir3::emit_mov_const(dst->reg, ir3::DataType::U32, c_lo));
                    record_alu_write(dst->reg);
                    out_shader->code.push_back(ir3::emit_mov_const(dst->hi_reg, ir3::DataType::U32, c_hi));
                    record_alu_write(dst->hi_reg);
                } else {
                    const uint16_t c_id = static_cast<uint16_t>(ins.param_index);
                    if (dst->reg.is_half()) {
                        // Raw low-16-bit extract from constant slot (cov.u32u16), NOT integer-to-float conversion!
                        out_shader->code.push_back(ir3::emit_cov_const(
                            dst->reg, ir3::DataType::U16, c_id, ir3::DataType::U32));
                    } else {
                        out_shader->code.push_back(
                            ir3::emit_mov_const(dst->reg, to_ir3_type(ins.type), c_id));
                    }
                    record_alu_write(dst->reg);
                }
                break;
            }

            case Op::SysValue: {
                // Hardware injects VertexId / InstanceId directly via VFD_CNTL_1.
                if (is_hw_vfd_sysval(ins)) break;
                const RegAlloc* dst = get_dst_alloc(ins.id);
                if (!dst) break;

                const ir3::DataType dst_u_dt = dst->reg.is_half() ? ir3::DataType::U16 : ir3::DataType::U32;
                const ir3::DataType dst_f_dt = dst->reg.is_half() ? ir3::DataType::F16 : ir3::DataType::F32;
                auto copy_u32_to_dst = [&](ir3::Reg src_u32) {
                    const ir3::SyncFlags sy = prepare_reads({src_u32}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(
                        dst->reg, dst_u_dt, src_u32, ir3::DataType::U32, sy));
                    record_alu_write(dst->reg);
                };
                auto copy_f32_to_dst = [&](ir3::Reg src_f32) {
                    const ir3::SyncFlags sy = prepare_reads({src_f32}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(
                        dst->reg, dst_f_dt, src_f32, ir3::DataType::F32, sy));
                    record_alu_write(dst->reg);
                };
                auto load_const_u32_to_dst = [&](uint16_t cid) {
                    if (dst->reg.is_half()) {
                        const ir3::Reg tmp = alloc_temp_scalar(false);
                        out_shader->code.push_back(ir3::emit_mov_const(tmp, ir3::DataType::U32, cid));
                        record_alu_write(tmp);
                        copy_u32_to_dst(tmp);
                    } else {
                        out_shader->code.push_back(ir3::emit_mov_const(dst->reg, ir3::DataType::U32, cid));
                        record_alu_write(dst->reg);
                    }
                };

                // Stage-independent wave / subgroup / mesh / tessellation / imageblock SysValues.
                if (ins.sysval == SysValueKind::FiberId) {
                    const ir3::Reg fid = dst->reg.is_half() ? alloc_temp_scalar(false) : dst->reg;
                    out_shader->code.push_back(ir3::emit_getfiberid(fid, ir3::DataType::U32));
                    record_alu_write(fid, HazardKind::Ss);
                    if (dst->reg.is_half()) copy_u32_to_dst(fid);
                    ++out_shader->stats.int_ops;
                    break;
                }
                if (ins.sysval == SysValueKind::ThreadIndexInSimdgroup ||
                    ins.sysval == SysValueKind::ThreadIndexInQuadgroup) {
                    const uint32_t mask = (ins.sysval == SysValueKind::ThreadIndexInSimdgroup) ? 31u : 3u;
                    if (ins.sysval == SysValueKind::ThreadIndexInSimdgroup) {
                        out_shader->uses_simd_ops = true;
                        if (has_hoisted_simd_lane) {
                            copy_u32_to_dst(hoisted_simd_lane_reg);
                            break;
                        }
                    } else if (has_hoisted_simd_lane) {
                        const ir3::SyncFlags sy = prepare_reads({hoisted_simd_lane_reg}, 3u);
                        const ir3::Reg out_u = dst->reg.is_half() ? alloc_temp_scalar(false) : dst->reg;
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AndB, out_u, ir3::MultiSrc::from_gpr(hoisted_simd_lane_reg),
                            ir3::MultiSrc::from_imm11(3), true, false, ir3::Cond::Lt, sy));
                        record_alu_write(out_u);
                        if (dst->reg.is_half()) copy_u32_to_dst(out_u);
                        ++out_shader->stats.int_ops;
                        break;
                    }
                    const ir3::Reg fid = alloc_temp_scalar(false);
                    out_shader->code.push_back(ir3::emit_getfiberid(fid, ir3::DataType::U32));
                    record_alu_write(fid, HazardKind::Ss);
                    const ir3::SyncFlags sy = prepare_reads({fid}, 3u);
                    const ir3::Reg out_u = dst->reg.is_half() ? fid : dst->reg;
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::AndB, out_u, ir3::MultiSrc::from_gpr(fid),
                        ir3::MultiSrc::from_imm11(static_cast<int32_t>(mask)), true, false,
                        ir3::Cond::Lt, sy));
                    record_alu_write(out_u);
                    if (dst->reg.is_half()) copy_u32_to_dst(out_u);
                    ++out_shader->stats.int_ops;
                    break;
                }
                if (ins.sysval == SysValueKind::ThreadsPerSimdgroup) {
                    out_shader->uses_simd_ops = true;
                    out_shader->code.push_back(ir3::emit_mov_imm(dst->reg, dst_u_dt, 32u));
                    record_alu_write(dst->reg);
                    break;
                }
                if ((ins.sysval == SysValueKind::ImageblockWidth ||
                     ins.sysval == SysValueKind::ImageblockHeight ||
                     ins.sysval == SysValueKind::TileSizeX ||
                     ins.sysval == SysValueKind::TileSizeY) &&
                    (out_shader->uses_tile_consts ||
                     (fn.stage == ShaderStage::Tile && out_shader->uses_cs_dispatch_consts))) {
                    const bool is_w = (ins.sysval == SysValueKind::ImageblockWidth ||
                                       ins.sysval == SysValueKind::TileSizeX);
                    if (fn.stage == ShaderStage::Tile && out_shader->uses_cs_dispatch_consts) {
                        // Tile stage stores Metal tile dimensions (`metal_tile_w`, `metal_tile_h`,
                        // default 32x32) in `cs_dispatch_const_vec4` slots `+3` and `+7`.
                        const uint16_t cs_c =
                            static_cast<uint16_t>(out_shader->cs_dispatch_const_vec4 * 4u);
                        load_const_u32_to_dst(static_cast<uint16_t>(cs_c + (is_w ? 3u : 7u)));
                    } else {
                        const uint16_t tc = static_cast<uint16_t>(out_shader->tile_const_vec4 * 4u);
                        load_const_u32_to_dst(static_cast<uint16_t>(tc + (is_w ? 2u : 3u)));
                    }
                    break;
                }
                if ((ins.sysval == SysValueKind::MeshOutVertsPtr ||
                     ins.sysval == SysValueKind::MeshOutPrimsPtr ||
                     ins.sysval == SysValueKind::MeshOutIndicesPtr ||
                     ins.sysval == SysValueKind::MeshOutIndirectPtr ||
                     ins.sysval == SysValueKind::ObjectPayloadPtr) &&
                    out_shader->uses_mesh_consts) {
                    const uint16_t mc = static_cast<uint16_t>(out_shader->mesh_const_vec4 * 4u);
                    const uint16_t off = static_cast<uint16_t>(
                        (static_cast<uint8_t>(ins.sysval) -
                         static_cast<uint8_t>(SysValueKind::MeshOutVertsPtr)) * 2u);
                    out_shader->code.push_back(
                        ir3::emit_mov_const(dst->reg, ir3::DataType::U32, static_cast<uint16_t>(mc + off)));
                    record_alu_write(dst->reg);
                    if (ins.type == ValueType::Ptr64) {
                        out_shader->code.push_back(ir3::emit_mov_const(
                            dst->hi_reg, ir3::DataType::U32, static_cast<uint16_t>(mc + off + 1u)));
                        record_alu_write(dst->hi_reg);
                    }
                    break;
                }
                if ((ins.sysval == SysValueKind::PatchId ||
                     ins.sysval == SysValueKind::AmplificationId ||
                     ins.sysval == SysValueKind::AmplificationCount ||
                     ins.sysval == SysValueKind::PositionInPatchU ||
                     ins.sysval == SysValueKind::PositionInPatchV ||
                     ins.sysval == SysValueKind::PositionInPatchW) &&
                    out_shader->uses_tess_consts) {
                    const uint16_t tc = static_cast<uint16_t>(out_shader->tess_const_vec4 * 4u);
                    if (ins.sysval == SysValueKind::AmplificationId) {
                        load_const_u32_to_dst(static_cast<uint16_t>(tc + 4u));
                    } else if (ins.sysval == SysValueKind::AmplificationCount) {
                        load_const_u32_to_dst(static_cast<uint16_t>(tc + 5u));
                    } else {
                        // ComputeTessellationEngine lays out tess_const_vec4[0] as:
                        //   c[tc+0] = patch_verts_gpu_va lo, c[tc+1] = patch_verts_gpu_va hi,
                        //   c[tc+2] = patch_vertex_stride (16B for TessellatedVertex), c[tc+3] = cp_count.
                        // Compute v_ptr = uint64(c[tc+0], c[tc+1]) + vertex_id * c[tc+2] and dereference
                        // TessellatedVertex { +0: u32 patch_id, +4: f32 u, +8: f32 v, +12: f32 w }.
                        const auto [addr_lo, addr_hi] = alloc_temp_vec2();
                        const ir3::Reg stride_r = alloc_temp_scalar(false);
                        const ir3::Reg off_t0 = alloc_temp_scalar(false);
                        const ir3::Reg off_t1 = alloc_temp_scalar(false);
                        const ir3::Reg off_r = alloc_temp_scalar(false);
                        const ir3::Reg base_lo = alloc_temp_scalar(false);
                        const ir3::Reg carry_r = alloc_temp_scalar(false);
                        ir3::Reg vid_r{};
                        if (has_tess_vertex_id_hw) {
                            vid_r = tess_vertex_id_hw_reg;
                        } else {
                            vid_r = alloc_temp_scalar(false);
                            out_shader->code.push_back(ir3::emit_mov_imm(vid_r, ir3::DataType::U32, 0u));
                            record_alu_write(vid_r);
                        }
                        out_shader->code.push_back(ir3::emit_mov_const(
                            stride_r, ir3::DataType::U32, static_cast<uint16_t>(tc + 2u)));
                        record_alu_write(stride_r);
                        out_shader->code.push_back(
                            ir3::emit_mov_const(base_lo, ir3::DataType::U32, tc));
                        record_alu_write(base_lo);
                        // Full 32-bit unsigned product: off_r = vertex_id * stride.
                        const ir3::SyncFlags sm0 = prepare_reads({vid_r, stride_r}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::MullU, off_t0, ir3::MultiSrc::from_gpr(vid_r),
                            ir3::MultiSrc::from_gpr(stride_r), true, false, ir3::Cond::Lt, sm0));
                        record_alu_write(off_t0);
                        const ir3::SyncFlags sm1 = prepare_reads({vid_r, stride_r, off_t0}, 3u);
                        out_shader->code.push_back(ir3::emit_cat3(
                            ir3::Cat3Op::MadshM16, off_t1, vid_r, stride_r, off_t0, false, sm1));
                        record_alu_write(off_t1);
                        const ir3::SyncFlags sm2 = prepare_reads({stride_r, vid_r, off_t1}, 3u);
                        out_shader->code.push_back(ir3::emit_cat3(
                            ir3::Cat3Op::MadshM16, off_r, stride_r, vid_r, off_t1, false, sm2));
                        record_alu_write(off_r);
                        // 64-bit add with carry into addr_hi.
                        const ir3::SyncFlags sa0 = prepare_reads({base_lo, off_r}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AddU, addr_lo, ir3::MultiSrc::from_gpr(base_lo),
                            ir3::MultiSrc::from_gpr(off_r), true, false, ir3::Cond::Lt, sa0));
                        record_alu_write(addr_lo);
                        const ir3::SyncFlags sc0 = prepare_reads({addr_lo, base_lo}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::CmpsU, carry_r, ir3::MultiSrc::from_gpr(addr_lo),
                            ir3::MultiSrc::from_gpr(base_lo), true, false, ir3::Cond::Lt, sc0));
                        record_alu_write(carry_r);
                        const ir3::SyncFlags sh0 = prepare_reads({carry_r}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AddU, addr_hi, ir3::MultiSrc::from_gpr(carry_r),
                            ir3::MultiSrc::from_const(static_cast<uint16_t>(tc + 1u)), true, false,
                            ir3::Cond::Lt, sh0));
                        record_alu_write(addr_hi);
                        const int32_t field_off =
                            (ins.sysval == SysValueKind::PatchId)          ? 0
                            : (ins.sysval == SysValueKind::PositionInPatchU) ? 4
                            : (ins.sysval == SysValueKind::PositionInPatchV) ? 8
                                                                             : 12;
                        const bool is_f = (ins.sysval != SysValueKind::PatchId);
                        const ir3::DataType ldg_dt = is_f ? ir3::DataType::F32 : ir3::DataType::U32;
                        const ir3::Reg ld_dst = dst->reg.is_half() ? alloc_temp_scalar(false) : dst->reg;
                        const ir3::SyncFlags s_ld = prepare_cat56_reads({addr_lo, addr_hi});
                        out_shader->code.push_back(
                            ir3::emit_ldg_imm(ld_dst, addr_lo, field_off, ldg_dt, 1u, s_ld));
                        pending_tex_war_mask.or_with(mask_for_ptr(addr_lo, addr_hi));
                        record_alu_write(ld_dst, HazardKind::Sy);
                        if (dst->reg.is_half()) {
                            if (is_f) copy_f32_to_dst(ld_dst);
                            else copy_u32_to_dst(ld_dst);
                        }
                        out_shader->stats.int_ops += 6u;
                        ++out_shader->stats.mem_ops;
                    }
                    break;
                }

                // Fragment-specific SysValues.
                if (fn.stage == ShaderStage::Fragment) {
                    if (ins.sysval == SysValueKind::FrontFacing && has_front_facing_sv) {
                        // Adreno FACEREGID is half-precision: 0=front-facing, -1=back-facing.
                        const ir3::Reg hr_tmp = alloc_temp_scalar(true);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::CmpsS, hr_tmp,
                            ir3::MultiSrc::from_gpr(front_facing_hw_reg),
                            ir3::MultiSrc::from_imm11(0, true), false, false, ir3::Cond::Eq));
                        record_alu_write(hr_tmp);
                        const ir3::SyncFlags sync_w = prepare_reads({hr_tmp}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(
                            dst->reg, dst_u_dt, hr_tmp, ir3::DataType::U16, sync_w));
                        record_alu_write(dst->reg);
                        ++out_shader->stats.int_ops;
                        break;
                    }
                    if ((ins.sysval == SysValueKind::FragCoordX ||
                         ins.sysval == SysValueKind::FragCoordY) && has_fragcoord_sv) {
                        // Adreno SP_REG_PROG_ID_2.XYCOORDREGID: unsigned 16.4 fixed-point `(x*16+8, y*16+8)`.
                        const ir3::Reg raw_r = (ins.sysval == SysValueKind::FragCoordX)
                                                   ? fragcoord_hw_rx
                                                   : fragcoord_hw_ry;
                        const ir3::Reg ftmp = dst->reg.is_half() ? alloc_temp_scalar(false) : dst->reg;
                        const ir3::Reg scale_r = alloc_temp_scalar(false);
                        out_shader->code.push_back(ir3::emit_mov_gpr(
                            ftmp, ir3::DataType::F32, raw_r, ir3::DataType::U32));
                        record_alu_write(ftmp);
                        out_shader->code.push_back(
                            ir3::emit_mov_imm(scale_r, ir3::DataType::F32, 0x3d800000u));
                        record_alu_write(scale_r);
                        const ir3::SyncFlags sync_fc = prepare_reads({ftmp, scale_r}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::MulF, ftmp, ir3::MultiSrc::from_gpr(ftmp),
                            ir3::MultiSrc::from_gpr(scale_r), true, false, ir3::Cond::Lt, sync_fc));
                        record_alu_write(ftmp);
                        if (dst->reg.is_half()) copy_f32_to_dst(ftmp);
                        ++out_shader->stats.fp32_ops;
                        break;
                    }
                    if ((ins.sysval == SysValueKind::FragCoordZ ||
                         ins.sysval == SysValueKind::FragCoordW) && has_fragcoord_zw_sv) {
                        const ir3::Reg zw_r = (ins.sysval == SysValueKind::FragCoordZ)
                                                  ? fragcoord_zw_rx
                                                  : fragcoord_zw_ry;
                        copy_f32_to_dst(zw_r);
                        break;
                    }
                    if (ins.sysval == SysValueKind::SampleId && has_sample_id_sv) {
                        out_shader->code.push_back(ir3::emit_mov_gpr(
                            dst->reg, dst_u_dt, sample_id_hw_reg, ir3::DataType::U16));
                        record_alu_write(dst->reg);
                        break;
                    }
                    if (ins.sysval == SysValueKind::SampleMask && has_sample_mask_in_sv) {
                        copy_u32_to_dst(sample_mask_in_hw_reg);
                        break;
                    }
                    if (ins.sysval == SysValueKind::HelperThread && has_sample_mask_in_sv) {
                        // A750 SP_REG_PROG_ID_0.COVREGID is 0 iff the invocation is a helper pixel.
                        const ir3::Reg out_u = dst->reg.is_half() ? alloc_temp_scalar(false) : dst->reg;
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::CmpsU, out_u, ir3::MultiSrc::from_gpr(sample_mask_in_hw_reg),
                            ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Eq));
                        record_alu_write(out_u);
                        if (dst->reg.is_half()) copy_u32_to_dst(out_u);
                        ++out_shader->stats.int_ops;
                        break;
                    }
                    if (ins.sysval == SysValueKind::BaryCoordX ||
                        ins.sysval == SysValueKind::BaryCoordY ||
                        ins.sysval == SysValueKind::BaryCoordZ) {
                        const uint8_t b0 = out_shader->bary_ij_reg_id;
                        const ir3::Reg ij_x = ir3::make_full_reg(static_cast<uint8_t>(b0 >> 2u),
                                                                 static_cast<uint8_t>(b0 & 3u));
                        const ir3::Reg ij_y = ir3::make_full_reg(static_cast<uint8_t>((b0 + 1u) >> 2u),
                                                                 static_cast<uint8_t>((b0 + 1u) & 3u));
                        if (ins.sysval == SysValueKind::BaryCoordX) {
                            copy_f32_to_dst(ij_x);
                        } else if (ins.sysval == SysValueKind::BaryCoordY) {
                            copy_f32_to_dst(ij_y);
                        } else {
                            // BaryCoordZ = 1.0 - (I + J)
                            const ir3::Reg sum_r = alloc_temp_scalar(false);
                            const ir3::Reg out_f = dst->reg.is_half() ? sum_r : dst->reg;
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AddF, sum_r, ir3::MultiSrc::from_gpr(ij_x),
                                ir3::MultiSrc::from_gpr(ij_y), true));
                            record_alu_write(sum_r);
                            const ir3::SyncFlags sy = prepare_reads({sum_r}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AddF, out_f,
                                ir3::MultiSrc::from_flut(ir3::FlutImm::One, false),
                                ir3::MultiSrc::from_gpr(sum_r, ir3::SrcMod::Neg), true, false,
                                ir3::Cond::Lt, sy));
                            record_alu_write(out_f);
                            if (dst->reg.is_half()) copy_f32_to_dst(out_f);
                            out_shader->stats.fp32_ops += 2u;
                        }
                        break;
                    }
                    if ((ins.sysval == SysValueKind::PointCoordX ||
                         ins.sysval == SysValueKind::PointCoordY) &&
                        point_coord_vpc_slot != 0xffu) {
                        const uint32_t vslot = point_coord_vpc_slot * 4u +
                                               (ins.sysval == SysValueKind::PointCoordX ? 0u : 1u);
                        const ir3::Reg ij = ir3::make_full_reg(
                            static_cast<uint8_t>(out_shader->bary_ij_reg_id >> 2u),
                            static_cast<uint8_t>(out_shader->bary_ij_reg_id & 3u));
                        emit_frag_bary_or_flat(dst->reg, vslot, ij, idx == last_frag_stage_in_idx,
                                               false, ins.type);
                        break;
                    }
                    if ((ins.sysval == SysValueKind::RenderTargetArrayIndex && fs_layer_vpc_slot != 0xffu) ||
                        (ins.sysval == SysValueKind::ViewportArrayIndex && fs_viewport_vpc_slot != 0xffu) ||
                        (ins.sysval == SysValueKind::PrimitiveId && fs_prim_id_vpc_slot != 0xffu)) {
                        const uint32_t fslot =
                            (ins.sysval == SysValueKind::RenderTargetArrayIndex) ? fs_layer_vpc_slot
                            : (ins.sysval == SysValueKind::ViewportArrayIndex) ? fs_viewport_vpc_slot
                                                                               : fs_prim_id_vpc_slot;
                        const ir3::Reg ij = ir3::make_full_reg(
                            static_cast<uint8_t>(out_shader->bary_ij_reg_id >> 2u),
                            static_cast<uint8_t>(out_shader->bary_ij_reg_id & 3u));
                        emit_frag_bary_or_flat(dst->reg, fslot * 4u, ij,
                                               idx == last_frag_stage_in_idx, true, ins.type);
                        break;
                    }
                }

                // Compute / Tile / Mesh / Object / Intersection dispatch SysValues.
                if (is_compute_like_stage(fn.stage)) {
                    const uint16_t sz_cbase =
                        static_cast<uint16_t>(out_shader->cs_dispatch_const_vec4 * 4u);
                    const uint16_t ng_cbase =
                        static_cast<uint16_t>((out_shader->cs_dispatch_const_vec4 + 1u) * 4u);
                    const uint16_t tile_cbase =
                        static_cast<uint16_t>(out_shader->tile_const_vec4 * 4u);
                    auto emit_linear_local_index = [&](ir3::Reg out_u32) {
                        const ir3::Reg sz_x = alloc_temp_scalar(false);
                        const ir3::Reg sz_y = alloc_temp_scalar(false);
                        const ir3::Reg acc = alloc_temp_scalar(false);
                        out_shader->code.push_back(
                            ir3::emit_mov_const(sz_x, ir3::DataType::U32, sz_cbase));
                        record_alu_write(sz_x);
                        out_shader->code.push_back(ir3::emit_mov_const(
                            sz_y, ir3::DataType::U32, static_cast<uint16_t>(sz_cbase + 1u)));
                        record_alu_write(sz_y);
                        const ir3::SyncFlags sy1 = prepare_reads({sz_y}, 3u);
                        out_shader->code.push_back(ir3::emit_cat3(
                            ir3::Cat3Op::MadU24, acc, ir3::make_full_reg(0u, 2u), sz_y,
                            ir3::make_full_reg(0u, 1u), false, sy1));
                        record_alu_write(acc);
                        const ir3::SyncFlags sy2 = prepare_reads({acc, sz_x}, 3u);
                        out_shader->code.push_back(ir3::emit_cat3(
                            ir3::Cat3Op::MadU24, out_u32, acc, sz_x,
                            ir3::make_full_reg(0u, 0u), false, sy2));
                        record_alu_write(out_u32);
                        out_shader->stats.int_ops += 2u;
                    };
                    switch (ins.sysval) {
                        case SysValueKind::LocalIdX:
                        case SysValueKind::LocalIdY:
                        case SysValueKind::LocalIdZ: {
                            const uint8_t comp = static_cast<uint8_t>(
                                static_cast<uint8_t>(ins.sysval) -
                                static_cast<uint8_t>(SysValueKind::LocalIdX));
                            copy_u32_to_dst(ir3::make_full_reg(0u, comp));
                            break;
                        }
                        case SysValueKind::TilePosX:
                        case SysValueKind::TilePosY: {
                            const uint8_t comp =
                                (ins.sysval == SysValueKind::TilePosX) ? 0u : 1u;
                            if (fn.stage == ShaderStage::Tile) {
                                // Metal `[[thread_position_in_tile]]` is Metal-tile-local (0..tile_wh-1).
                                // ColorFetch/ColorStore/Imageblock ops add `r48.xy * metal_tile_wh` for GMEM bin coords.
                                copy_u32_to_dst(ir3::make_full_reg(0u, comp));
                            } else {
                                const ir3::Reg wg_r = alloc_temp_scalar(false);
                                const ir3::Reg sz_r = alloc_temp_scalar(false);
                                out_shader->code.push_back(ir3::emit_mov_gpr(
                                    wg_r, ir3::DataType::U32, ir3::make_full_reg(48u, comp),
                                    ir3::DataType::U32));
                                record_alu_write(wg_r);
                                out_shader->code.push_back(ir3::emit_mov_const(
                                    sz_r, ir3::DataType::U32, static_cast<uint16_t>(sz_cbase + comp)));
                                record_alu_write(sz_r);
                                const ir3::SyncFlags sy = prepare_reads({wg_r, sz_r}, 3u);
                                const ir3::Reg out_u32 = dst->reg.is_half() ? wg_r : dst->reg;
                                out_shader->code.push_back(ir3::emit_cat3(
                                    ir3::Cat3Op::MadU24, out_u32, wg_r, sz_r,
                                    ir3::make_full_reg(0u, comp), false, sy));
                                record_alu_write(out_u32);
                                if (dst->reg.is_half()) copy_u32_to_dst(out_u32);
                                ++out_shader->stats.int_ops;
                            }
                            break;
                        }
                        case SysValueKind::WorkgroupIdX:
                        case SysValueKind::WorkgroupIdY:
                        case SysValueKind::WorkgroupIdZ: {
                            const uint8_t comp = static_cast<uint8_t>(
                                static_cast<uint8_t>(ins.sysval) -
                                static_cast<uint8_t>(SysValueKind::WorkgroupIdX));
                            if (fn.stage == ShaderStage::Tile && comp < 2u && out_shader->uses_tile_consts) {
                                // Global Metal tile index = bin_tile_0.xy (c[tile_cbase+comp]) + bin-local r48.xy.
                                const ir3::Reg wg_r = alloc_temp_scalar(false);
                                out_shader->code.push_back(ir3::emit_mov_gpr(
                                    wg_r, ir3::DataType::U32, ir3::make_full_reg(48u, comp),
                                    ir3::DataType::U32));
                                record_alu_write(wg_r);
                                const ir3::SyncFlags sy = prepare_reads({wg_r}, 3u);
                                const ir3::Reg out_u32 = dst->reg.is_half() ? wg_r : dst->reg;
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::AddU, out_u32, ir3::MultiSrc::from_gpr(wg_r),
                                    ir3::MultiSrc::from_const(static_cast<uint16_t>(tile_cbase + comp)),
                                    true, false, ir3::Cond::Lt, sy));
                                record_alu_write(out_u32);
                                if (dst->reg.is_half()) copy_u32_to_dst(out_u32);
                                ++out_shader->stats.int_ops;
                            } else {
                                copy_u32_to_dst(ir3::make_full_reg(48u, comp));
                            }
                            break;
                        }
                        case SysValueKind::LocalSizeX:
                        case SysValueKind::LocalSizeY:
                        case SysValueKind::LocalSizeZ:
                        case SysValueKind::ThreadsPerTileX:
                        case SysValueKind::ThreadsPerTileY: {
                            uint16_t comp = 0u;
                            if (ins.sysval == SysValueKind::LocalSizeY ||
                                ins.sysval == SysValueKind::ThreadsPerTileY) {
                                comp = 1u;
                            } else if (ins.sysval == SysValueKind::LocalSizeZ) {
                                comp = 2u;
                            }
                            load_const_u32_to_dst(static_cast<uint16_t>(sz_cbase + comp));
                            break;
                        }
                        case SysValueKind::NumWorkgroupsX:
                        case SysValueKind::NumWorkgroupsY:
                        case SysValueKind::NumWorkgroupsZ: {
                            const uint16_t comp = static_cast<uint16_t>(
                                static_cast<uint8_t>(ins.sysval) -
                                static_cast<uint8_t>(SysValueKind::NumWorkgroupsX));
                            load_const_u32_to_dst(static_cast<uint16_t>(ng_cbase + comp));
                            break;
                        }
                        case SysValueKind::GridSizeX:
                        case SysValueKind::GridSizeY:
                        case SysValueKind::GridSizeZ:
                        case SysValueKind::StageInGridSizeX:
                        case SysValueKind::StageInGridSizeY:
                        case SysValueKind::StageInGridSizeZ: {
                            const bool is_x = (ins.sysval == SysValueKind::GridSizeX ||
                                               ins.sysval == SysValueKind::StageInGridSizeX);
                            const bool is_y = (ins.sysval == SysValueKind::GridSizeY ||
                                               ins.sysval == SysValueKind::StageInGridSizeY);
                            const uint16_t cid =
                                is_x ? static_cast<uint16_t>(tile_cbase + 10u)
                                : is_y ? static_cast<uint16_t>(tile_cbase + 11u)
                                       : ((fn.stage != ShaderStage::Tile && out_shader->uses_tile_consts)
                                              ? static_cast<uint16_t>(tile_cbase + 0u)
                                              : static_cast<uint16_t>(ng_cbase + 2u));
                            load_const_u32_to_dst(cid);
                            break;
                        }
                        case SysValueKind::LocalIndex:
                        case SysValueKind::TileIndex: {
                            const ir3::Reg out_u32 = dst->reg.is_half() ? alloc_temp_scalar(false) : dst->reg;
                            emit_linear_local_index(out_u32);
                            if (dst->reg.is_half()) copy_u32_to_dst(out_u32);
                            break;
                        }
                        case SysValueKind::SimdgroupIndexInThreadgroup:
                        case SysValueKind::QuadgroupIndexInThreadgroup: {
                            const bool is_simd = (ins.sysval == SysValueKind::SimdgroupIndexInThreadgroup);
                            // Match runtime.cpp dispatch mode: WORKITEMRASTORDER_LINEAR only when
                            // uses_simd_ops && !uses_quad_ops; otherwise WORKITEMRASTORDER_TILED
                            // (2x2 spatial quads in 2D threadgroups where local_y > 1).
                            const bool runs_linear = out_shader->uses_simd_ops && !out_shader->uses_quad_ops;
                            if (runs_linear) {
                                const uint32_t sh = is_simd ? 5u : 2u;
                                const ir3::Reg lin = alloc_temp_scalar(false);
                                emit_linear_local_index(lin);
                                const ir3::SyncFlags sy = prepare_reads({lin}, 3u);
                                const ir3::Reg out_u32 = dst->reg.is_half() ? lin : dst->reg;
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::ShrB, out_u32, ir3::MultiSrc::from_gpr(lin),
                                    ir3::MultiSrc::from_imm11(static_cast<int32_t>(sh)), true, false,
                                    ir3::Cond::Lt, sy));
                                record_alu_write(out_u32);
                                if (dst->reg.is_half()) copy_u32_to_dst(out_u32);
                                ++out_shader->stats.int_ops;
                            } else {
                                // WORKITEMRASTORDER_TILED: in 2D/3D (local_y > 1), fibers form 2x2 spatial
                                // quads with quad_idx = ((lz * quads_y + (ly >> 1)) * quads_x) + (lx >> 1).
                                // In 1D (local_y <= 1), fall back to linear (lin >> 2).
                                const ir3::Reg sz_x = alloc_temp_scalar(false);
                                const ir3::Reg sz_y = alloc_temp_scalar(false);
                                const ir3::Reg qx_cnt = alloc_temp_scalar(false);
                                const ir3::Reg qy_cnt = alloc_temp_scalar(false);
                                const ir3::Reg lx_q = alloc_temp_scalar(false);
                                const ir3::Reg ly_q = alloc_temp_scalar(false);
                                const ir3::Reg tiled_qid = alloc_temp_scalar(false);
                                const ir3::Reg lin_qid = alloc_temp_scalar(false);
                                const ir3::Reg is_2d = alloc_temp_scalar(false);
                                out_shader->code.push_back(
                                    ir3::emit_mov_const(sz_x, ir3::DataType::U32, sz_cbase));
                                record_alu_write(sz_x);
                                out_shader->code.push_back(ir3::emit_mov_const(
                                    sz_y, ir3::DataType::U32, static_cast<uint16_t>(sz_cbase + 1u)));
                                record_alu_write(sz_y);
                                // qx_cnt = (sz_x + 1) >> 1; qy_cnt = (sz_y + 1) >> 1
                                {
                                    const ir3::SyncFlags s1 = prepare_reads({sz_x}, 3u);
                                    out_shader->code.push_back(ir3::emit_cat2(
                                        ir3::Cat2Op::AddU, qx_cnt, ir3::MultiSrc::from_gpr(sz_x),
                                        ir3::MultiSrc::from_imm11(1), true, false, ir3::Cond::Lt, s1));
                                    record_alu_write(qx_cnt);
                                    const ir3::SyncFlags s2 = prepare_reads({qx_cnt}, 3u);
                                    out_shader->code.push_back(ir3::emit_cat2(
                                        ir3::Cat2Op::ShrB, qx_cnt, ir3::MultiSrc::from_gpr(qx_cnt),
                                        ir3::MultiSrc::from_imm11(1), true, false, ir3::Cond::Lt, s2));
                                    record_alu_write(qx_cnt);
                                    const ir3::SyncFlags s3 = prepare_reads({sz_y}, 3u);
                                    out_shader->code.push_back(ir3::emit_cat2(
                                        ir3::Cat2Op::AddU, qy_cnt, ir3::MultiSrc::from_gpr(sz_y),
                                        ir3::MultiSrc::from_imm11(1), true, false, ir3::Cond::Lt, s3));
                                    record_alu_write(qy_cnt);
                                    const ir3::SyncFlags s4 = prepare_reads({qy_cnt}, 3u);
                                    out_shader->code.push_back(ir3::emit_cat2(
                                        ir3::Cat2Op::ShrB, qy_cnt, ir3::MultiSrc::from_gpr(qy_cnt),
                                        ir3::MultiSrc::from_imm11(1), true, false, ir3::Cond::Lt, s4));
                                    record_alu_write(qy_cnt);
                                }
                                // lx_q = r0.x >> 1; ly_q = r0.y >> 1
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::ShrB, lx_q, ir3::MultiSrc::from_gpr(ir3::make_full_reg(0u, 0u)),
                                    ir3::MultiSrc::from_imm11(1), true, false, ir3::Cond::Lt));
                                record_alu_write(lx_q);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::ShrB, ly_q, ir3::MultiSrc::from_gpr(ir3::make_full_reg(0u, 1u)),
                                    ir3::MultiSrc::from_imm11(1), true, false, ir3::Cond::Lt));
                                record_alu_write(ly_q);
                                // tiled_qid = ((r0.z * qy_cnt) + ly_q) * qx_cnt + lx_q
                                {
                                    const ir3::SyncFlags s1 = prepare_reads({qy_cnt, ly_q}, 3u);
                                    out_shader->code.push_back(ir3::emit_cat3(
                                        ir3::Cat3Op::MadU24, tiled_qid, ir3::make_full_reg(0u, 2u), qy_cnt,
                                        ly_q, false, s1));
                                    record_alu_write(tiled_qid);
                                    const ir3::SyncFlags s2 = prepare_reads({tiled_qid, qx_cnt, lx_q}, 3u);
                                    out_shader->code.push_back(ir3::emit_cat3(
                                        ir3::Cat3Op::MadU24, tiled_qid, tiled_qid, qx_cnt, lx_q, false, s2));
                                    record_alu_write(tiled_qid);
                                }
                                // lin_qid = linear_local_index >> 2
                                emit_linear_local_index(lin_qid);
                                {
                                    const ir3::SyncFlags s1 = prepare_reads({lin_qid}, 3u);
                                    out_shader->code.push_back(ir3::emit_cat2(
                                        ir3::Cat2Op::ShrB, lin_qid, ir3::MultiSrc::from_gpr(lin_qid),
                                        ir3::MultiSrc::from_imm11(2), true, false, ir3::Cond::Lt, s1));
                                    record_alu_write(lin_qid);
                                }
                                // is_2d = (sz_y > 1)
                                {
                                    const ir3::SyncFlags s1 = prepare_reads({sz_y}, 3u);
                                    out_shader->code.push_back(ir3::emit_cat2(
                                        ir3::Cat2Op::CmpsU, is_2d, ir3::MultiSrc::from_gpr(sz_y),
                                        ir3::MultiSrc::from_imm11(1), true, false, ir3::Cond::Gt, s1));
                                    record_alu_write(is_2d);
                                }
                                const ir3::Reg out_u32 = dst->reg.is_half() ? tiled_qid : dst->reg;
                                const ir3::Reg qid_reg = is_simd ? tiled_qid : out_u32;
                                {
                                    const ir3::SyncFlags s1 = prepare_reads({tiled_qid, is_2d, lin_qid}, 3u);
                                    out_shader->code.push_back(ir3::emit_cat3(
                                        ir3::Cat3Op::SelB32, qid_reg, tiled_qid, is_2d, lin_qid, false, s1));
                                    record_alu_write(qid_reg);
                                }
                                if (is_simd) {
                                    const ir3::SyncFlags s2 = prepare_reads({qid_reg}, 3u);
                                    out_shader->code.push_back(ir3::emit_cat2(
                                        ir3::Cat2Op::ShrB, out_u32, ir3::MultiSrc::from_gpr(qid_reg),
                                        ir3::MultiSrc::from_imm11(3), true, false, ir3::Cond::Lt, s2));
                                    record_alu_write(out_u32);
                                }
                                if (dst->reg.is_half()) copy_u32_to_dst(out_u32);
                                out_shader->stats.int_ops += 10u;
                            }
                            break;
                        }
                        case SysValueKind::SimdgroupsPerThreadgroup:
                        case SysValueKind::QuadgroupsPerThreadgroup: {
                            const bool is_simd = (ins.sysval == SysValueKind::SimdgroupsPerThreadgroup);
                            const uint32_t sh = is_simd ? 5u : 2u;
                            const uint32_t bias = is_simd ? 31u : 3u;
                            const ir3::Reg sx = alloc_temp_scalar(false);
                            const ir3::Reg sy_r = alloc_temp_scalar(false);
                            const ir3::Reg sz = alloc_temp_scalar(false);
                            const ir3::Reg p = alloc_temp_scalar(false);
                            out_shader->code.push_back(ir3::emit_mov_const(sx, ir3::DataType::U32, sz_cbase));
                            record_alu_write(sx);
                            out_shader->code.push_back(ir3::emit_mov_const(
                                sy_r, ir3::DataType::U32, static_cast<uint16_t>(sz_cbase + 1u)));
                            record_alu_write(sy_r);
                            out_shader->code.push_back(ir3::emit_mov_const(
                                sz, ir3::DataType::U32, static_cast<uint16_t>(sz_cbase + 2u)));
                            record_alu_write(sz);
                            const ir3::SyncFlags s1 = prepare_reads({sx, sy_r}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::MulU24, p, ir3::MultiSrc::from_gpr(sx),
                                ir3::MultiSrc::from_gpr(sy_r), true, false, ir3::Cond::Lt, s1));
                            record_alu_write(p);
                            const ir3::SyncFlags s2 = prepare_reads({p, sz}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::MulU24, p, ir3::MultiSrc::from_gpr(p),
                                ir3::MultiSrc::from_gpr(sz), true, false, ir3::Cond::Lt, s2));
                            record_alu_write(p);
                            const ir3::SyncFlags s3 = prepare_reads({p}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AddU, p, ir3::MultiSrc::from_gpr(p),
                                ir3::MultiSrc::from_imm11(static_cast<int32_t>(bias)), true, false,
                                ir3::Cond::Lt, s3));
                            record_alu_write(p);
                            const ir3::SyncFlags s4 = prepare_reads({p}, 3u);
                            const ir3::Reg out_u32 = dst->reg.is_half() ? p : dst->reg;
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShrB, out_u32, ir3::MultiSrc::from_gpr(p),
                                ir3::MultiSrc::from_imm11(static_cast<int32_t>(sh)), true, false,
                                ir3::Cond::Lt, s4));
                            record_alu_write(out_u32);
                            if (dst->reg.is_half()) copy_u32_to_dst(out_u32);
                            out_shader->stats.int_ops += 4u;
                            break;
                        }
                        case SysValueKind::ThreadPosX:
                        case SysValueKind::ThreadPosY:
                        case SysValueKind::ThreadPosZ: {
                            const uint8_t comp =
                                (ins.sysval == SysValueKind::ThreadPosX) ? 0u
                                : (ins.sysval == SysValueKind::ThreadPosY) ? 1u
                                                                           : 2u;
                            const ir3::Reg wg_r = alloc_temp_scalar(false);
                            const ir3::Reg sz_r = alloc_temp_scalar(false);
                            out_shader->code.push_back(ir3::emit_mov_gpr(
                                wg_r, ir3::DataType::U32, ir3::make_full_reg(48u, comp),
                                ir3::DataType::U32));
                            record_alu_write(wg_r);
                            if (fn.stage == ShaderStage::Tile && comp < 2u && out_shader->uses_tile_consts) {
                                // Global Metal thread position = (r48.xy + bin_tile_0.xy) * local_size.xy + r0.xy.
                                // Matches Metal spec even when local_size != metal_tile_size (e.g. tile_downsample_2/4/8)!
                                const ir3::SyncFlags sy_wg = prepare_reads({wg_r}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::AddU, wg_r, ir3::MultiSrc::from_gpr(wg_r),
                                    ir3::MultiSrc::from_const(static_cast<uint16_t>(tile_cbase + comp)),
                                    true, false, ir3::Cond::Lt, sy_wg));
                                record_alu_write(wg_r);
                                ++out_shader->stats.int_ops;
                            }
                            out_shader->code.push_back(ir3::emit_mov_const(
                                sz_r, ir3::DataType::U32, static_cast<uint16_t>(sz_cbase + comp)));
                            record_alu_write(sz_r);
                            const ir3::SyncFlags sy = prepare_reads({wg_r, sz_r}, 3u);
                            const ir3::Reg out_u32 = dst->reg.is_half() ? wg_r : dst->reg;
                            out_shader->code.push_back(ir3::emit_cat3(
                                ir3::Cat3Op::MadU24, out_u32, wg_r, sz_r,
                                ir3::make_full_reg(0u, comp), false, sy));
                            record_alu_write(out_u32);
                            if (dst->reg.is_half()) {
                                copy_u32_to_dst(out_u32);
                            }
                            ++out_shader->stats.int_ops;
                            break;
                        }
                        default: {
                            out_shader->code.push_back(ir3::emit_mov_imm(dst->reg, dst_u_dt, 0u));
                            record_alu_write(dst->reg);
                            break;
                        }
                    }
                    break;
                }

                // Fallback for any unhandled SysValue in other stages.
                const uint32_t imm = (ins.sysval == SysValueKind::SampleMask) ? 1u : 0u;
                out_shader->code.push_back(ir3::emit_mov_imm(dst->reg, dst_u_dt, imm));
                record_alu_write(dst->reg);
                break;
            }

            case Op::StageInput: {
                if (fn.stage == ShaderStage::Vertex) break;
                const RegAlloc* dst = get_dst_alloc(ins.id);
                if (!dst) break;
                const uint32_t varying_scalar_slot =
                    static_cast<uint32_t>(ins.slot) * 4u + static_cast<uint32_t>(ins.comp & 0x3u);
                const uint32_t ij_id =
                    (!ins.flag && ins.noperspective && out_shader->uses_bary_linear)
                        ? out_shader->bary_ij_linear_reg_id
                        : static_cast<uint32_t>(out_shader->bary_ij_reg_id);
                const ir3::Reg ij = ir3::make_full_reg(static_cast<uint8_t>(ij_id >> 2u),
                                                       static_cast<uint8_t>(ij_id & 3u));
                emit_frag_bary_or_flat(dst->reg, varying_scalar_slot, ij,
                                       idx == last_frag_stage_in_idx, ins.flag, ins.type);
                break;
            }

            case Op::InterpVarying: {
                if (fn.stage != ShaderStage::Fragment) break;
                const RegAlloc* dst = get_dst_alloc(ins.id);
                if (!dst) break;
                const uint32_t varying_scalar_slot =
                    static_cast<uint32_t>(ins.slot) * 4u + static_cast<uint32_t>(ins.comp & 0x3u);
                const InterpMode mode = static_cast<InterpMode>(ins.interp_mode);
                uint32_t ij_id = out_shader->bary_ij_reg_id;
                switch (mode) {
                    case InterpMode::PerspCenter:
                    case InterpMode::PerspAtOffset:
                        ij_id = out_shader->bary_ij_reg_id;
                        break;
                    case InterpMode::PerspCentroid:
                        ij_id = out_shader->uses_bary_centroid ? out_shader->bary_ij_centroid_reg_id
                                                               : out_shader->bary_ij_reg_id;
                        break;
                    case InterpMode::PerspSample:
                        ij_id = out_shader->uses_bary_sample ? out_shader->bary_ij_sample_reg_id
                                                             : out_shader->bary_ij_reg_id;
                        break;
                    case InterpMode::LinearCenter:
                    case InterpMode::LinearAtOffset:
                        ij_id = out_shader->uses_bary_linear ? out_shader->bary_ij_linear_reg_id
                                                             : out_shader->bary_ij_reg_id;
                        break;
                    case InterpMode::LinearCentroid:
                        ij_id = out_shader->uses_bary_linear_centroid
                                    ? out_shader->bary_ij_linear_centroid_reg_id
                                    : out_shader->bary_ij_reg_id;
                        break;
                    case InterpMode::LinearSample:
                        ij_id = out_shader->uses_bary_linear_sample
                                    ? out_shader->bary_ij_linear_sample_reg_id
                                    : out_shader->bary_ij_reg_id;
                        break;
                }
                ir3::Reg ij = ir3::make_full_reg(static_cast<uint8_t>(ij_id >> 2u),
                                                 static_cast<uint8_t>(ij_id & 3u));
                ir3::SyncFlags bary_sync{};
                if ((mode == InterpMode::PerspAtOffset || mode == InterpMode::LinearAtOffset) &&
                    ins.operands.size() >= 2u) {
                    const ir3::Reg dx = coerce_reg_width(ensure_gpr(ins.operands[0], ValueType::F32), ValueType::F32);
                    const ir3::Reg dy = coerce_reg_width(ensure_gpr(ins.operands[1], ValueType::F32), ValueType::F32);
                    const auto [off_i, off_j] = alloc_temp_vec2();
                    const ir3::Reg base_i = ir3::make_full_reg(static_cast<uint8_t>(ij_id >> 2u),
                                                               static_cast<uint8_t>(ij_id & 3u));
                    const ir3::Reg base_j = ir3::make_full_reg(static_cast<uint8_t>((ij_id + 1u) >> 2u),
                                                               static_cast<uint8_t>((ij_id + 1u) & 3u));
                    const ir3::Reg d_ix = alloc_temp_scalar(false);
                    const ir3::Reg d_iy = alloc_temp_scalar(false);
                    const ir3::Reg d_jx = alloc_temp_scalar(false);
                    const ir3::Reg d_jy = alloc_temp_scalar(false);
                    out_shader->code.push_back(ir3::emit_dsx(d_ix, base_i, ir3::DataType::F32));
                    out_shader->code.push_back(ir3::emit_dsy(d_iy, base_i, ir3::DataType::F32));
                    out_shader->code.push_back(ir3::emit_dsx(d_jx, base_j, ir3::DataType::F32));
                    out_shader->code.push_back(ir3::emit_dsy(d_jy, base_j, ir3::DataType::F32));
                    record_alu_write(d_ix, HazardKind::Sy);
                    record_alu_write(d_iy, HazardKind::Sy);
                    record_alu_write(d_jx, HazardKind::Sy);
                    record_alu_write(d_jy, HazardKind::Sy);
                    const ir3::SyncFlags s_i1 = prepare_reads({d_ix, dx}, 3u);
                    out_shader->code.push_back(ir3::emit_cat3(
                        ir3::Cat3Op::MadF32, off_i, d_ix, dx, base_i, false, s_i1));
                    record_alu_write(off_i);
                    const ir3::SyncFlags s_i2 = prepare_reads({d_iy, dy, off_i}, 3u);
                    out_shader->code.push_back(ir3::emit_cat3(
                        ir3::Cat3Op::MadF32, off_i, d_iy, dy, off_i, false, s_i2));
                    record_alu_write(off_i);
                    const ir3::SyncFlags s_j1 = prepare_reads({d_jx, dx}, 3u);
                    out_shader->code.push_back(ir3::emit_cat3(
                        ir3::Cat3Op::MadF32, off_j, d_jx, dx, base_j, false, s_j1));
                    record_alu_write(off_j);
                    const ir3::SyncFlags s_j2 = prepare_reads({d_jy, dy, off_j}, 3u);
                    out_shader->code.push_back(ir3::emit_cat3(
                        ir3::Cat3Op::MadF32, off_j, d_jy, dy, off_j, false, s_j2));
                    record_alu_write(off_j);
                    bary_sync = prepare_reads({off_i, off_j}, 3u);
                    ij = off_i;
                    out_shader->uses_derivs = true;
                    out_shader->stats.tex_ops += 4u;
                    out_shader->stats.fma_ops += 4u;
                }
                emit_frag_bary_or_flat(dst->reg, varying_scalar_slot, ij,
                                       idx == last_frag_stage_in_idx, false, ins.type, bary_sync);
                break;
            }

            case Op::StageOutput: {
                if (!need_ops(1u)) break;
                StageOutputKind kind = static_cast<StageOutputKind>(ins.subop);
                if (kind == StageOutputKind::Varying) {
                    if (fn.stage == ShaderStage::Vertex) {
                        if (ins.flag) kind = StageOutputKind::Position;
                        else if (ins.aux_slot == 1u) kind = StageOutputKind::PointSize;
                    } else if (fn.stage == ShaderStage::Fragment) {
                        if (ins.flag) kind = StageOutputKind::Depth;
                    }
                }
                pending_outputs.push_back(
                    PendingOutput{ins.slot, ins.comp, kind, ins.operands[0], ins.type});
                break;
            }

            case Op::Mov: {
                if (!need_ops(1u)) break;
                if (ins.aux_id == 0u &&
                    (tex_group_of.count(ins.id) != 0u || multi_def_skip_mov.count(ins.id) != 0u)) {
                    // TexSample2D / TexFetch2D / RayIntersect already wrote all output lanes directly
                    // into allocs[ins.id] and recorded HazardKind::Sy.
                    break;
                }
                const uint32_t dst_id = (ins.aux_id != 0u) ? ins.aux_id : ins.id;
                if (ins.type == ValueType::Ptr64 && ins.aux_id == 0u &&
                    known_null_ptrs.count(ins.operands[0])) {
                    known_null_ptrs.insert(dst_id);
                }
                if (ins.type == ValueType::Ptr64 && ins.aux_id == 0u &&
                    known_valid_ptrs.count(ins.operands[0])) {
                    known_valid_ptrs.insert(dst_id);
                }
                if (ins.type == ValueType::Ptr64) {
                    const RegAlloc* dst = get_dst_alloc(dst_id);
                    if (!dst) break;
                    uint32_t src_root = ins.operands[0];
                    if (auto ait = alias_root.find(src_root); ait != alias_root.end()) {
                        src_root = ait->second;
                    }
                    if (auto cdit = const_defs.find(src_root); cdit != const_defs.end()) {
                        const uint32_t lo = static_cast<uint32_t>(cdit->second.imm_bits & 0xffffffffull);
                        const uint32_t hi = static_cast<uint32_t>((cdit->second.imm_bits >> 32u) & 0xffffffffull);
                        out_shader->code.push_back(ir3::emit_mov_imm(dst->reg, ir3::DataType::U32, lo));
                        record_alu_write(dst->reg);
                        out_shader->code.push_back(ir3::emit_mov_imm(dst->hi_reg, ir3::DataType::U32, hi));
                        record_alu_write(dst->hi_reg);
                        break;
                    }
                    bool ptr_ok = false;
                    const RegAlloc src_ptr = ensure_ptr_val(ins.operands[0], &ptr_ok);
                    if (!ptr_ok) break;
                    const ir3::SyncFlags sync = prepare_reads({src_ptr.reg, src_ptr.hi_reg}, 3u);
                    if (dst->reg.encoded_id() != src_ptr.reg.encoded_id() ||
                        dst->hi_reg.encoded_id() != src_ptr.hi_reg.encoded_id()) {
                        out_shader->code.push_back(ir3::emit_mov_gpr(
                            dst->reg, ir3::DataType::U32, src_ptr.reg, ir3::DataType::U32, sync));
                        record_alu_write(dst->reg);
                        out_shader->code.push_back(ir3::emit_mov_gpr(
                            dst->hi_reg, ir3::DataType::U32, src_ptr.hi_reg, ir3::DataType::U32));
                        record_alu_write(dst->hi_reg);
                    } else if (sync.ss || sync.sy) {
                        out_shader->code.push_back(ir3::emit_nop(sync));
                        ++cycle;
                    }
                    break;
                }
                const RegAlloc* dst_p = get_dst_alloc(dst_id);
                if (!dst_p) break;
                {
                    uint32_t src_root = ins.operands[0];
                    if (auto ait = alias_root.find(src_root); ait != alias_root.end()) {
                        src_root = ait->second;
                    }
                    if (auto cdit = const_defs.find(src_root);
                        cdit != const_defs.end() && cdit->second.type != ValueType::Ptr64 &&
                        is_half_type(cdit->second.type) == dst_p->reg.is_half()) {
                        const ir3::DataType dst_dt = dt_matching_reg(dst_p->reg, ins.type);
                        out_shader->code.push_back(ir3::emit_mov_imm(
                            dst_p->reg, dst_dt, static_cast<uint32_t>(cdit->second.imm_bits)));
                        record_alu_write(dst_p->reg);
                        break;
                    }
                }
                const ValueType src_ty = val_types.count(ins.operands[0])
                                             ? val_types.at(ins.operands[0])
                                             : ins.type;
                const ir3::Reg s = ensure_gpr(ins.operands[0], src_ty);
                const ir3::SyncFlags sync = prepare_reads({s}, 3u);
                if (dst_p->reg.encoded_id() != s.encoded_id() ||
                    dst_p->reg.is_half() != s.is_half()) {
                    const ir3::DataType dst_dt = dt_matching_reg(dst_p->reg, ins.type);
                    // Op::Mov is bitwise when source and destination have the same register width
                    // (e.g. LLVM bitcast float<->i32 / half<->i16); only convert when width differs.
                    const ir3::DataType src_dt =
                        (dst_p->reg.is_half() == s.is_half()) ? dst_dt
                                                              : dt_matching_reg(s, src_ty);
                    out_shader->code.push_back(ir3::emit_mov_gpr(dst_p->reg, dst_dt, s, src_dt, sync));
                    record_alu_write(dst_p->reg);
                } else if (sync.ss || sync.sy) {
                    out_shader->code.push_back(ir3::emit_nop(sync));
                    ++cycle;
                }
                break;
            }

            case Op::FAdd:
            case Op::FMul:
            case Op::FMin:
            case Op::FMax: {
                if (!need_ops(2u)) break;
                const bool half = is_half_type(ins.type);
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                ir3::FlutImm fl = ir3::FlutImm::Zero;
                bool fl_neg = false;
                uint16_t cid = 0u;
                ir3::MultiSrc ms0{}, ms1{};
                std::vector<ir3::Reg> gpr_srcs;
                if (try_const_flut(ins.operands[1], half, &fl, &fl_neg)) {
                    const ir3::Reg s0 =
                        coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                    ms0 = ir3::MultiSrc::from_gpr(s0);
                    ms1 = ir3::MultiSrc::from_flut(fl, half,
                                                   fl_neg ? ir3::SrcMod::Neg : ir3::SrcMod::None);
                    gpr_srcs.push_back(s0);
                } else if (try_const_flut(ins.operands[0], half, &fl, &fl_neg)) {
                    const ir3::Reg s1 =
                        coerce_reg_width(ensure_gpr(ins.operands[1], ins.type), ins.type);
                    ms0 = ir3::MultiSrc::from_flut(fl, half,
                                                   fl_neg ? ir3::SrcMod::Neg : ir3::SrcMod::None);
                    ms1 = ir3::MultiSrc::from_gpr(s1);
                    gpr_srcs.push_back(s1);
                } else if (!half && try_const_pool_f32(ins.operands[1], &cid, &fl_neg)) {
                    const ir3::Reg s0 =
                        coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                    ms0 = ir3::MultiSrc::from_gpr(s0);
                    ms1 = ir3::MultiSrc::from_const(cid, false,
                                                    fl_neg ? ir3::SrcMod::Neg : ir3::SrcMod::None);
                    gpr_srcs.push_back(s0);
                } else if (!half && try_const_pool_f32(ins.operands[0], &cid, &fl_neg)) {
                    const ir3::Reg s1 =
                        coerce_reg_width(ensure_gpr(ins.operands[1], ins.type), ins.type);
                    ms0 = ir3::MultiSrc::from_const(cid, false,
                                                    fl_neg ? ir3::SrcMod::Neg : ir3::SrcMod::None);
                    ms1 = ir3::MultiSrc::from_gpr(s1);
                    gpr_srcs.push_back(s1);
                } else {
                    const ir3::Reg s0 =
                        coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                    const ir3::Reg s1 =
                        coerce_reg_width(ensure_gpr(ins.operands[1], ins.type), ins.type);
                    ms0 = ir3::MultiSrc::from_gpr(s0);
                    ms1 = ir3::MultiSrc::from_gpr(s1);
                    gpr_srcs = {s0, s1};
                }
                const ir3::SyncFlags sync = prepare_reads(gpr_srcs, 3u);
                ir3::Cat2Op op = ir3::Cat2Op::AddF;
                if (ins.op == Op::FMul) op = ir3::Cat2Op::MulF;
                else if (ins.op == Op::FMin) op = ir3::Cat2Op::MinF;
                else if (ins.op == Op::FMax) op = ir3::Cat2Op::MaxF;
                out_shader->code.push_back(
                    ir3::emit_cat2(op, dst_p->reg, ms0, ms1, !half, false, ir3::Cond::Lt, sync));
                record_alu_write(dst_p->reg);
                if (half) ++out_shader->stats.fp16_ops;
                else ++out_shader->stats.fp32_ops;
                break;
            }

            case Op::FSub: {
                if (!need_ops(2u)) break;
                const bool half = is_half_type(ins.type);
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                ir3::FlutImm fl = ir3::FlutImm::Zero;
                bool fl_neg = false;
                uint16_t cid = 0u;
                ir3::MultiSrc ms0{}, ms1{};
                std::vector<ir3::Reg> gpr_srcs;
                if (try_const_flut(ins.operands[1], half, &fl, &fl_neg)) {
                    const ir3::Reg s0 =
                        coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                    ms0 = ir3::MultiSrc::from_gpr(s0);
                    ms1 = ir3::MultiSrc::from_flut(fl, half,
                                                   fl_neg ? ir3::SrcMod::None : ir3::SrcMod::Neg);
                    gpr_srcs.push_back(s0);
                } else if (try_const_flut(ins.operands[0], half, &fl, &fl_neg)) {
                    const ir3::Reg s1 =
                        coerce_reg_width(ensure_gpr(ins.operands[1], ins.type), ins.type);
                    ms0 = ir3::MultiSrc::from_flut(fl, half,
                                                   fl_neg ? ir3::SrcMod::Neg : ir3::SrcMod::None);
                    ms1 = ir3::MultiSrc::from_gpr(s1, ir3::SrcMod::Neg);
                    gpr_srcs.push_back(s1);
                } else if (!half && try_const_pool_f32(ins.operands[1], &cid, &fl_neg)) {
                    const ir3::Reg s0 =
                        coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                    ms0 = ir3::MultiSrc::from_gpr(s0);
                    ms1 = ir3::MultiSrc::from_const(cid, false,
                                                    fl_neg ? ir3::SrcMod::None : ir3::SrcMod::Neg);
                    gpr_srcs.push_back(s0);
                } else if (!half && try_const_pool_f32(ins.operands[0], &cid, &fl_neg)) {
                    const ir3::Reg s1 =
                        coerce_reg_width(ensure_gpr(ins.operands[1], ins.type), ins.type);
                    ms0 = ir3::MultiSrc::from_const(cid, false,
                                                    fl_neg ? ir3::SrcMod::Neg : ir3::SrcMod::None);
                    ms1 = ir3::MultiSrc::from_gpr(s1, ir3::SrcMod::Neg);
                    gpr_srcs.push_back(s1);
                } else {
                    const ir3::Reg s0 =
                        coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                    const ir3::Reg s1 =
                        coerce_reg_width(ensure_gpr(ins.operands[1], ins.type), ins.type);
                    ms0 = ir3::MultiSrc::from_gpr(s0);
                    ms1 = ir3::MultiSrc::from_gpr(s1, ir3::SrcMod::Neg);
                    gpr_srcs = {s0, s1};
                }
                const ir3::SyncFlags sync = prepare_reads(gpr_srcs, 3u);
                out_shader->code.push_back(
                    ir3::emit_cat2(ir3::Cat2Op::AddF, dst_p->reg, ms0, ms1, !half, false,
                                   ir3::Cond::Lt, sync));
                record_alu_write(dst_p->reg);
                if (half) ++out_shader->stats.fp16_ops;
                else ++out_shader->stats.fp32_ops;
                break;
            }

            case Op::FDiv: {
                if (!need_ops(2u)) break;
                const bool half = is_half_type(ins.type);
                const ir3::Reg s0 = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                const ir3::Reg s1 = coerce_reg_width(ensure_gpr(ins.operands[1], ins.type), ins.type);
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                if (half) {
                    // Promote F16 Cat4 EFU reciprocal to full FP32 on Adreno 750.
                    const ir3::Reg f0 = alloc_temp_scalar(false);
                    const ir3::Reg f1 = alloc_temp_scalar(false);
                    const ir3::Reg tmp = alloc_temp_scalar(false);
                    const ir3::SyncFlags sync0 = prepare_reads({s0}, 3u);
                    out_shader->code.push_back(
                        ir3::emit_mov_gpr(f0, ir3::DataType::F32, s0, ir3::DataType::F16, sync0));
                    record_alu_write(f0);
                    const ir3::SyncFlags sync1 = prepare_reads({s1}, 3u);
                    out_shader->code.push_back(
                        ir3::emit_mov_gpr(f1, ir3::DataType::F32, s1, ir3::DataType::F16, sync1));
                    record_alu_write(f1);
                    const ir3::SyncFlags sync_rcp = prepare_reads({f1}, 6u);
                    out_shader->code.push_back(ir3::emit_cat4(
                        ir3::Cat4Op::Rcp, tmp, ir3::MultiSrc::from_gpr(f1), true, false, sync_rcp));
                    record_alu_write(tmp, HazardKind::Ss);
                    ++out_shader->stats.efu_ops;
                    const ir3::SyncFlags sync_mul = prepare_reads({f0, tmp}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::MulF, f0, ir3::MultiSrc::from_gpr(f0),
                        ir3::MultiSrc::from_gpr(tmp), true, false, ir3::Cond::Lt, sync_mul));
                    record_alu_write(f0);
                    const ir3::SyncFlags sync_out = prepare_reads({f0}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(
                        dst_p->reg, ir3::DataType::F16, f0, ir3::DataType::F32, sync_out));
                    record_alu_write(dst_p->reg);
                    ++out_shader->stats.fp16_ops;
                    break;
                }
                const ir3::Reg tmp = alloc_temp_scalar(false);
                const ir3::SyncFlags sync_rcp = prepare_reads({s1}, 6u);
                out_shader->code.push_back(
                    ir3::emit_cat4(ir3::Cat4Op::Rcp, tmp, ir3::MultiSrc::from_gpr(s1), true, false,
                                   sync_rcp));
                record_alu_write(tmp, HazardKind::Ss);
                ++out_shader->stats.efu_ops;
                const ir3::SyncFlags sync_mul = prepare_reads({s0, tmp}, 3u);
                out_shader->code.push_back(
                    ir3::emit_cat2(ir3::Cat2Op::MulF, dst_p->reg, ir3::MultiSrc::from_gpr(s0),
                                   ir3::MultiSrc::from_gpr(tmp), true, false, ir3::Cond::Lt,
                                   sync_mul));
                record_alu_write(dst_p->reg);
                ++out_shader->stats.fp32_ops;
                break;
            }

            case Op::FNeg:
            case Op::FAbs:
            case Op::FFloor:
            case Op::FCeil:
            case Op::FTrunc:
            case Op::FRndne:
            case Op::FSat: {
                if (!need_ops(1u)) break;
                const bool half = is_half_type(ins.type);
                const ir3::Reg s0 = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                const ir3::SyncFlags sync = prepare_reads({s0}, 3u);
                ir3::Cat2Op op = ir3::Cat2Op::AbsNegF;
                ir3::SrcMod mod = ir3::SrcMod::None;
                bool sat = false;
                if (ins.op == Op::FNeg) mod = ir3::SrcMod::Neg;
                else if (ins.op == Op::FAbs) mod = ir3::SrcMod::Abs;
                else if (ins.op == Op::FSat) sat = true;
                else if (ins.op == Op::FFloor) op = ir3::Cat2Op::FloorF;
                else if (ins.op == Op::FCeil) op = ir3::Cat2Op::CeilF;
                else if (ins.op == Op::FTrunc) op = ir3::Cat2Op::TruncF;
                else if (ins.op == Op::FRndne) op = ir3::Cat2Op::RndneF;
                out_shader->code.push_back(
                    ir3::emit_cat2(op, dst_p->reg, ir3::MultiSrc::from_gpr(s0, mod),
                                   ir3::MultiSrc::from_gpr(s0), !half, sat, ir3::Cond::Lt, sync));
                record_alu_write(dst_p->reg);
                if (half) ++out_shader->stats.fp16_ops;
                else ++out_shader->stats.fp32_ops;
                break;
            }

            case Op::BitOp: {
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                const bool half = dst_p->reg.is_half();
                const bool full = !half;
                const uint32_t W = half ? 16u : 32u;
                const ValueType op_ty = half
                    ? ((ins.type == ValueType::I16) ? ValueType::I16 : ValueType::U16)
                    : ((ins.type == ValueType::I32) ? ValueType::I32 : ValueType::U32);
                const ir3::Cat3Op sel_op = half ? ir3::Cat3Op::SelB16 : ir3::Cat3Op::SelB32;
                const BitSubOp bop = static_cast<BitSubOp>(ins.subop);
                switch (bop) {
                    case BitSubOp::Popcount: {
                        if (!need_ops(1u)) break;
                        const ir3::Reg s0 = coerce_reg_width(ensure_gpr(ins.operands[0], op_ty), op_ty);
                        if (half) {
                            const ir3::SyncFlags sy = prepare_reads({s0}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::CbitsB, dst_p->reg, ir3::MultiSrc::from_gpr(s0),
                                ir3::MultiSrc::from_gpr(s0), false, false, ir3::Cond::Lt, sy));
                            record_alu_write(dst_p->reg);
                            ++out_shader->stats.int_ops;
                        } else {
                            // On A5xx-A7xx hardware, `cbits.b` only supports 16-bit half operands (`FULL=0`).
                            // Split 32-bit input into low 16 bits and high 16 bits, run two 16-bit `cbits.b`,
                            // zero-extend both counts to 32-bit, and add with `add.u`.
                            const ir3::Reg h_lo = alloc_temp_scalar(true);
                            const ir3::Reg hi_u32 = alloc_temp_scalar(false);
                            const ir3::Reg h_hi = alloc_temp_scalar(true);
                            const ir3::Reg c_lo_h = alloc_temp_scalar(true);
                            const ir3::Reg c_hi_h = alloc_temp_scalar(true);
                            const ir3::Reg c_lo_u = alloc_temp_scalar(false);
                            const ir3::Reg c_hi_u = alloc_temp_scalar(false);

                            const ir3::SyncFlags s_in = prepare_reads({s0}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(
                                h_lo, ir3::DataType::U16, s0, ir3::DataType::U32, s_in));
                            record_alu_write(h_lo);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShrB, hi_u32, ir3::MultiSrc::from_gpr(s0),
                                ir3::MultiSrc::from_imm11(16), true));
                            record_alu_write(hi_u32);
                            const ir3::SyncFlags s_hi = prepare_reads({hi_u32}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(
                                h_hi, ir3::DataType::U16, hi_u32, ir3::DataType::U32, s_hi));
                            record_alu_write(h_hi);

                            const ir3::SyncFlags s_clo = prepare_reads({h_lo}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::CbitsB, c_lo_h, ir3::MultiSrc::from_gpr(h_lo),
                                ir3::MultiSrc::from_gpr(h_lo), false, false, ir3::Cond::Lt, s_clo));
                            record_alu_write(c_lo_h);
                            const ir3::SyncFlags s_chi = prepare_reads({h_hi}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::CbitsB, c_hi_h, ir3::MultiSrc::from_gpr(h_hi),
                                ir3::MultiSrc::from_gpr(h_hi), false, false, ir3::Cond::Lt, s_chi));
                            record_alu_write(c_hi_h);

                            const ir3::SyncFlags s_ext0 = prepare_reads({c_lo_h}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(
                                c_lo_u, ir3::DataType::U32, c_lo_h, ir3::DataType::U16, s_ext0));
                            record_alu_write(c_lo_u);
                            const ir3::SyncFlags s_ext1 = prepare_reads({c_hi_h}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(
                                c_hi_u, ir3::DataType::U32, c_hi_h, ir3::DataType::U16, s_ext1));
                            record_alu_write(c_hi_u);

                            const ir3::SyncFlags s_add = prepare_reads({c_lo_u, c_hi_u}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AddU, dst_p->reg, ir3::MultiSrc::from_gpr(c_lo_u),
                                ir3::MultiSrc::from_gpr(c_hi_u), true, false, ir3::Cond::Lt, s_add));
                            record_alu_write(dst_p->reg);
                            out_shader->stats.int_ops += 4u;
                            out_shader->stats.cov_ops += 4u;
                        }
                        break;
                    }
                    case BitSubOp::Clz:
                    case BitSubOp::ReverseBits: {
                        if (!need_ops(1u)) break;
                        const ir3::Reg s0 = coerce_reg_width(ensure_gpr(ins.operands[0], op_ty), op_ty);
                        const ir3::SyncFlags sy = prepare_reads({s0}, 3u);
                        const ir3::Cat2Op c2 =
                            (bop == BitSubOp::Clz) ? ir3::Cat2Op::ClzB : ir3::Cat2Op::BfrevB;
                        out_shader->code.push_back(ir3::emit_cat2(
                            c2, dst_p->reg, ir3::MultiSrc::from_gpr(s0),
                            ir3::MultiSrc::from_gpr(s0), full, false, ir3::Cond::Lt, sy));
                        record_alu_write(dst_p->reg);
                        ++out_shader->stats.int_ops;
                        break;
                    }
                    case BitSubOp::Ctz: {
                        if (!need_ops(1u)) break;
                        const ir3::Reg s0 = coerce_reg_width(ensure_gpr(ins.operands[0], op_ty), op_ty);
                        const ir3::Reg rev = alloc_temp_scalar(half);
                        const ir3::SyncFlags sy0 = prepare_reads({s0}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::BfrevB, rev, ir3::MultiSrc::from_gpr(s0),
                            ir3::MultiSrc::from_gpr(s0), full, false, ir3::Cond::Lt, sy0));
                        record_alu_write(rev);
                        const ir3::SyncFlags sy1 = prepare_reads({rev}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::ClzB, dst_p->reg, ir3::MultiSrc::from_gpr(rev),
                            ir3::MultiSrc::from_gpr(rev), full, false, ir3::Cond::Lt, sy1));
                        record_alu_write(dst_p->reg);
                        out_shader->stats.int_ops += 2u;
                        break;
                    }
                    case BitSubOp::Bswap: {
                        if (!need_ops(1u)) break;
                        const ir3::Reg s0 = coerce_reg_width(ensure_gpr(ins.operands[0], op_ty), op_ty);
                        if (half) {
                            const ir3::Reg t0 = alloc_temp_scalar(true);
                            const ir3::Reg t1 = alloc_temp_scalar(true);
                            const ir3::SyncFlags sy0 = prepare_reads({s0}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShlB, t0, ir3::MultiSrc::from_gpr(s0),
                                ir3::MultiSrc::from_imm11(8, true), false, false, ir3::Cond::Lt, sy0));
                            record_alu_write(t0);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShrB, t1, ir3::MultiSrc::from_gpr(s0),
                                ir3::MultiSrc::from_imm11(8, true), false));
                            record_alu_write(t1);
                            const ir3::SyncFlags sy1 = prepare_reads({t0, t1}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::OrB, dst_p->reg, ir3::MultiSrc::from_gpr(t0),
                                ir3::MultiSrc::from_gpr(t1), false, false, ir3::Cond::Lt, sy1));
                            record_alu_write(dst_p->reg);
                            out_shader->stats.int_ops += 3u;
                        } else {
                            const ir3::Reg t0 = alloc_temp_scalar(false);
                            const ir3::Reg t1 = alloc_temp_scalar(false);
                            const ir3::Reg t2 = alloc_temp_scalar(false);
                            const ir3::Reg t3 = alloc_temp_scalar(false);
                            const ir3::Reg msk = alloc_temp_scalar(false);
                            out_shader->code.push_back(ir3::emit_mov_imm(msk, ir3::DataType::U32, 0x0000ff00u));
                            record_alu_write(msk);
                            const ir3::SyncFlags sy0 = prepare_reads({s0, msk}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShlB, t0, ir3::MultiSrc::from_gpr(s0),
                                ir3::MultiSrc::from_imm11(24), true, false, ir3::Cond::Lt, sy0));
                            record_alu_write(t0);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, t1, ir3::MultiSrc::from_gpr(s0),
                                ir3::MultiSrc::from_gpr(msk), true));
                            record_alu_write(t1);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShrB, t2, ir3::MultiSrc::from_gpr(s0),
                                ir3::MultiSrc::from_imm11(8), true));
                            record_alu_write(t2);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShrB, t3, ir3::MultiSrc::from_gpr(s0),
                                ir3::MultiSrc::from_imm11(24), true));
                            record_alu_write(t3);
                            const ir3::SyncFlags sy1 = prepare_reads({t1, t2, msk}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShlB, t1, ir3::MultiSrc::from_gpr(t1),
                                ir3::MultiSrc::from_imm11(8), true, false, ir3::Cond::Lt, sy1));
                            record_alu_write(t1);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, t2, ir3::MultiSrc::from_gpr(t2),
                                ir3::MultiSrc::from_gpr(msk), true));
                            record_alu_write(t2);
                            const ir3::SyncFlags sy2 = prepare_reads({t0, t1, t2, t3}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::OrB, t0, ir3::MultiSrc::from_gpr(t0),
                                ir3::MultiSrc::from_gpr(t1), true, false, ir3::Cond::Lt, sy2));
                            record_alu_write(t0);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::OrB, t2, ir3::MultiSrc::from_gpr(t2),
                                ir3::MultiSrc::from_gpr(t3), true));
                            record_alu_write(t2);
                            const ir3::SyncFlags sy3 = prepare_reads({t0, t2}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::OrB, dst_p->reg, ir3::MultiSrc::from_gpr(t0),
                                ir3::MultiSrc::from_gpr(t2), true, false, ir3::Cond::Lt, sy3));
                            record_alu_write(dst_p->reg);
                            out_shader->stats.int_ops += 9u;
                        }
                        break;
                    }
                    case BitSubOp::Fshl: {
                        if (!need_ops(3u)) break;
                        const ir3::Reg hi = coerce_reg_width(ensure_gpr(ins.operands[0], op_ty), op_ty);
                        const ir3::Reg lo = coerce_reg_width(ensure_gpr(ins.operands[1], op_ty), op_ty);
                        const ir3::Reg sh = coerce_reg_width(ensure_gpr(ins.operands[2], op_ty), op_ty);
                        const ir3::Reg s = alloc_temp_scalar(half);
                        const ir3::Reg inv = alloc_temp_scalar(half);
                        const ir3::Reg t_hi = alloc_temp_scalar(half);
                        const ir3::Reg t_lo = alloc_temp_scalar(half);
                        const ir3::SyncFlags sy0 = prepare_reads({sh}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AndB, s, ir3::MultiSrc::from_gpr(sh),
                            ir3::MultiSrc::from_imm11(static_cast<int32_t>(W - 1u), half),
                            full, false, ir3::Cond::Lt, sy0));
                        record_alu_write(s);
                        const ir3::SyncFlags sy1 = prepare_reads({s, hi}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::SubU, inv,
                            ir3::MultiSrc::from_imm11(static_cast<int32_t>(W), half),
                            ir3::MultiSrc::from_gpr(s), full, false, ir3::Cond::Lt, sy1));
                        record_alu_write(inv);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::ShlB, t_hi, ir3::MultiSrc::from_gpr(hi),
                            ir3::MultiSrc::from_gpr(s), full));
                        record_alu_write(t_hi);
                        const ir3::SyncFlags sy2 = prepare_reads({lo, inv}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::ShrB, t_lo, ir3::MultiSrc::from_gpr(lo),
                            ir3::MultiSrc::from_gpr(inv), full, false, ir3::Cond::Lt, sy2));
                        record_alu_write(t_lo);
                        const ir3::SyncFlags sy3 = prepare_reads({t_hi, t_lo}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::OrB, t_hi, ir3::MultiSrc::from_gpr(t_hi),
                            ir3::MultiSrc::from_gpr(t_lo), full, false, ir3::Cond::Lt, sy3));
                        record_alu_write(t_hi);
                        const ir3::SyncFlags sy4 = prepare_reads({t_hi, s, hi}, 3u);
                        out_shader->code.push_back(ir3::emit_cat3(
                            sel_op, dst_p->reg, t_hi, s, hi, false, sy4));
                        record_alu_write(dst_p->reg);
                        out_shader->stats.int_ops += 6u;
                        break;
                    }
                    case BitSubOp::ExtractBits: {
                        if (!need_ops(3u)) break;
                        const ir3::Reg val = coerce_reg_width(ensure_gpr(ins.operands[0], op_ty), op_ty);
                        const ir3::Reg off = coerce_reg_width(ensure_gpr(ins.operands[1], op_ty), op_ty);
                        const ir3::Reg cnt = coerce_reg_width(ensure_gpr(ins.operands[2], op_ty), op_ty);
                        const bool is_signed = (ins.type == ValueType::I32 || ins.type == ValueType::I16);
                        const ir3::Reg sum = alloc_temp_scalar(half);
                        const ir3::Reg lsh = alloc_temp_scalar(half);
                        const ir3::Reg rsh = alloc_temp_scalar(half);
                        const ir3::Reg tmp = alloc_temp_scalar(half);
                        const ir3::Reg zero = alloc_temp_scalar(half);
                        out_shader->code.push_back(ir3::emit_mov_imm(
                            zero, half ? ir3::DataType::U16 : ir3::DataType::U32, 0u));
                        record_alu_write(zero);
                        const ir3::SyncFlags sy0 = prepare_reads({off, cnt}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AddU, sum, ir3::MultiSrc::from_gpr(off),
                            ir3::MultiSrc::from_gpr(cnt), full, false, ir3::Cond::Lt, sy0));
                        record_alu_write(sum);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::SubU, rsh,
                            ir3::MultiSrc::from_imm11(static_cast<int32_t>(W), half),
                            ir3::MultiSrc::from_gpr(cnt), full));
                        record_alu_write(rsh);
                        const ir3::SyncFlags sy1 = prepare_reads({sum}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::SubU, lsh,
                            ir3::MultiSrc::from_imm11(static_cast<int32_t>(W), half),
                            ir3::MultiSrc::from_gpr(sum), full, false, ir3::Cond::Lt, sy1));
                        record_alu_write(lsh);
                        const ir3::SyncFlags sy2 = prepare_reads({val, lsh}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::ShlB, tmp, ir3::MultiSrc::from_gpr(val),
                            ir3::MultiSrc::from_gpr(lsh), full, false, ir3::Cond::Lt, sy2));
                        record_alu_write(tmp);
                        const ir3::SyncFlags sy3 = prepare_reads({tmp, rsh}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            is_signed ? ir3::Cat2Op::AshrB : ir3::Cat2Op::ShrB,
                            tmp, ir3::MultiSrc::from_gpr(tmp), ir3::MultiSrc::from_gpr(rsh),
                            full, false, ir3::Cond::Lt, sy3));
                        record_alu_write(tmp);
                        const ir3::SyncFlags sy4 = prepare_reads({tmp, cnt, zero}, 3u);
                        out_shader->code.push_back(ir3::emit_cat3(
                            sel_op, dst_p->reg, tmp, cnt, zero, false, sy4));
                        record_alu_write(dst_p->reg);
                        out_shader->stats.int_ops += 6u;
                        break;
                    }
                    case BitSubOp::InsertBits: {
                        if (!need_ops(4u)) break;
                        const ir3::Reg base = coerce_reg_width(ensure_gpr(ins.operands[0], op_ty), op_ty);
                        const ir3::Reg ins_v = coerce_reg_width(ensure_gpr(ins.operands[1], op_ty), op_ty);
                        const ir3::Reg off = coerce_reg_width(ensure_gpr(ins.operands[2], op_ty), op_ty);
                        const ir3::Reg cnt = coerce_reg_width(ensure_gpr(ins.operands[3], op_ty), op_ty);
                        const ir3::Reg all1 = alloc_temp_scalar(half);
                        const ir3::Reg rsh = alloc_temp_scalar(half);
                        const ir3::Reg msk = alloc_temp_scalar(half);
                        const ir3::Reg nmsk = alloc_temp_scalar(half);
                        const ir3::Reg ins_s = alloc_temp_scalar(half);
                        const ir3::Reg comb = alloc_temp_scalar(half);
                        out_shader->code.push_back(ir3::emit_mov_imm(
                            all1, half ? ir3::DataType::U16 : ir3::DataType::U32,
                            half ? 0xffffu : 0xffffffffu));
                        record_alu_write(all1);
                        const ir3::SyncFlags sy0 = prepare_reads({cnt}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::SubU, rsh,
                            ir3::MultiSrc::from_imm11(static_cast<int32_t>(W), half),
                            ir3::MultiSrc::from_gpr(cnt), full, false, ir3::Cond::Lt, sy0));
                        record_alu_write(rsh);
                        const ir3::SyncFlags sy1 = prepare_reads({all1, rsh}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::ShrB, msk, ir3::MultiSrc::from_gpr(all1),
                            ir3::MultiSrc::from_gpr(rsh), full, false, ir3::Cond::Lt, sy1));
                        record_alu_write(msk);
                        const ir3::SyncFlags sy2 = prepare_reads({msk, off, ins_v}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::ShlB, msk, ir3::MultiSrc::from_gpr(msk),
                            ir3::MultiSrc::from_gpr(off), full, false, ir3::Cond::Lt, sy2));
                        record_alu_write(msk);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::ShlB, ins_s, ir3::MultiSrc::from_gpr(ins_v),
                            ir3::MultiSrc::from_gpr(off), full));
                        record_alu_write(ins_s);
                        const ir3::SyncFlags sy3 = prepare_reads({msk, ins_s}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::NotB, nmsk, ir3::MultiSrc::from_gpr(msk),
                            ir3::MultiSrc::from_gpr(msk), full, false, ir3::Cond::Lt, sy3));
                        record_alu_write(nmsk);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AndB, ins_s, ir3::MultiSrc::from_gpr(ins_s),
                            ir3::MultiSrc::from_gpr(msk), full));
                        record_alu_write(ins_s);
                        const ir3::SyncFlags sy4 = prepare_reads({base, nmsk}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AndB, comb, ir3::MultiSrc::from_gpr(base),
                            ir3::MultiSrc::from_gpr(nmsk), full, false, ir3::Cond::Lt, sy4));
                        record_alu_write(comb);
                        const ir3::SyncFlags sy5 = prepare_reads({comb, ins_s}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::OrB, comb, ir3::MultiSrc::from_gpr(comb),
                            ir3::MultiSrc::from_gpr(ins_s), full, false, ir3::Cond::Lt, sy5));
                        record_alu_write(comb);
                        const ir3::SyncFlags sy6 = prepare_reads({comb, cnt, base}, 3u);
                        out_shader->code.push_back(ir3::emit_cat3(
                            sel_op, dst_p->reg, comb, cnt, base, false, sy6));
                        record_alu_write(dst_p->reg);
                        out_shader->stats.int_ops += 9u;
                        break;
                    }
                    case BitSubOp::MulHi: {
                        if (!need_ops(2u)) break;
                        const bool is_signed = (ins.type == ValueType::I32 || ins.type == ValueType::I16);
                        if (half) {
                            const ir3::Reg a16 = coerce_reg_width(ensure_gpr(ins.operands[0], op_ty), op_ty);
                            const ir3::Reg b16 = coerce_reg_width(ensure_gpr(ins.operands[1], op_ty), op_ty);
                            const ir3::Reg a32 = alloc_temp_scalar(false);
                            const ir3::Reg b32 = alloc_temp_scalar(false);
                            const ir3::Reg p32 = alloc_temp_scalar(false);
                            const ir3::DataType s16_dt = is_signed ? ir3::DataType::S16 : ir3::DataType::U16;
                            const ir3::DataType s32_dt = is_signed ? ir3::DataType::S32 : ir3::DataType::U32;
                            const ir3::SyncFlags sy0 = prepare_reads({a16, b16}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(a32, s32_dt, a16, s16_dt, sy0));
                            record_alu_write(a32);
                            out_shader->code.push_back(ir3::emit_mov_gpr(b32, s32_dt, b16, s16_dt));
                            record_alu_write(b32);
                            const ir3::SyncFlags sy1 = prepare_reads({a32, b32}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                is_signed ? ir3::Cat2Op::MulS24 : ir3::Cat2Op::MulU24, p32,
                                ir3::MultiSrc::from_gpr(a32), ir3::MultiSrc::from_gpr(b32),
                                true, false, ir3::Cond::Lt, sy1));
                            record_alu_write(p32);
                            const ir3::SyncFlags sy2 = prepare_reads({p32}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShrB, p32, ir3::MultiSrc::from_gpr(p32),
                                ir3::MultiSrc::from_imm11(16), true, false, ir3::Cond::Lt, sy2));
                            record_alu_write(p32);
                            const ir3::SyncFlags sy3 = prepare_reads({p32}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(
                                dst_p->reg, ir3::DataType::U16, p32, ir3::DataType::U32, sy3));
                            record_alu_write(dst_p->reg);
                            out_shader->stats.int_ops += 2u;
                        } else {
                            // Exact 32x32 -> upper 32 bits via 16x16 `mull.u` partial products.
                            const ir3::Reg a = coerce_reg_width(ensure_gpr(ins.operands[0], op_ty), op_ty);
                            const ir3::Reg b = coerce_reg_width(ensure_gpr(ins.operands[1], op_ty), op_ty);
                            const ir3::Reg ah = alloc_temp_scalar(false);
                            const ir3::Reg bh = alloc_temp_scalar(false);
                            const ir3::Reg p0 = alloc_temp_scalar(false);
                            const ir3::Reg p1 = alloc_temp_scalar(false);
                            const ir3::Reg p2 = alloc_temp_scalar(false);
                            const ir3::Reg p3 = alloc_temp_scalar(false);
                            const ir3::Reg m16 = alloc_temp_scalar(false);
                            out_shader->code.push_back(ir3::emit_mov_imm(m16, ir3::DataType::U32, 0xffffu));
                            record_alu_write(m16);
                            const ir3::SyncFlags sy0 = prepare_reads({a, b}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShrB, ah, ir3::MultiSrc::from_gpr(a),
                                ir3::MultiSrc::from_imm11(16), true, false, ir3::Cond::Lt, sy0));
                            record_alu_write(ah);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShrB, bh, ir3::MultiSrc::from_gpr(b),
                                ir3::MultiSrc::from_imm11(16), true));
                            record_alu_write(bh);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::MullU, p0, ir3::MultiSrc::from_gpr(a),
                                ir3::MultiSrc::from_gpr(b), true));
                            record_alu_write(p0);
                            const ir3::SyncFlags sy1 = prepare_reads({a, b, ah, bh}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::MullU, p1, ir3::MultiSrc::from_gpr(a),
                                ir3::MultiSrc::from_gpr(bh), true, false, ir3::Cond::Lt, sy1));
                            record_alu_write(p1);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::MullU, p2, ir3::MultiSrc::from_gpr(ah),
                                ir3::MultiSrc::from_gpr(b), true));
                            record_alu_write(p2);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::MullU, p3, ir3::MultiSrc::from_gpr(ah),
                                ir3::MultiSrc::from_gpr(bh), true));
                            record_alu_write(p3);
                            // mid = (p0 >> 16) + (p1 & 0xffff) + (p2 & 0xffff)
                            // hi  = p3 + (p1 >> 16) + (p2 >> 16) + (mid >> 16)
                            const ir3::Reg mid = alloc_temp_scalar(false);
                            const ir3::Reg t = alloc_temp_scalar(false);
                            const ir3::SyncFlags sy2 = prepare_reads({p0, p1, p2, m16}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShrB, mid, ir3::MultiSrc::from_gpr(p0),
                                ir3::MultiSrc::from_imm11(16), true, false, ir3::Cond::Lt, sy2));
                            record_alu_write(mid);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, t, ir3::MultiSrc::from_gpr(p1),
                                ir3::MultiSrc::from_gpr(m16), true));
                            record_alu_write(t);
                            const ir3::SyncFlags sy3 = prepare_reads({mid, t}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AddU, mid, ir3::MultiSrc::from_gpr(mid),
                                ir3::MultiSrc::from_gpr(t), true, false, ir3::Cond::Lt, sy3));
                            record_alu_write(mid);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, t, ir3::MultiSrc::from_gpr(p2),
                                ir3::MultiSrc::from_gpr(m16), true));
                            record_alu_write(t);
                            const ir3::SyncFlags sy4 = prepare_reads({mid, t}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AddU, mid, ir3::MultiSrc::from_gpr(mid),
                                ir3::MultiSrc::from_gpr(t), true, false, ir3::Cond::Lt, sy4));
                            record_alu_write(mid);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShrB, t, ir3::MultiSrc::from_gpr(p1),
                                ir3::MultiSrc::from_imm11(16), true));
                            record_alu_write(t);
                            const ir3::SyncFlags sy5 = prepare_reads({p3, t, mid}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AddU, p3, ir3::MultiSrc::from_gpr(p3),
                                ir3::MultiSrc::from_gpr(t), true, false, ir3::Cond::Lt, sy5));
                            record_alu_write(p3);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShrB, t, ir3::MultiSrc::from_gpr(p2),
                                ir3::MultiSrc::from_imm11(16), true));
                            record_alu_write(t);
                            const ir3::SyncFlags sy6 = prepare_reads({p3, t}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AddU, p3, ir3::MultiSrc::from_gpr(p3),
                                ir3::MultiSrc::from_gpr(t), true, false, ir3::Cond::Lt, sy6));
                            record_alu_write(p3);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShrB, t, ir3::MultiSrc::from_gpr(mid),
                                ir3::MultiSrc::from_imm11(16), true));
                            record_alu_write(t);
                            const ir3::SyncFlags sy7 = prepare_reads({p3, t}, 3u);
                            const ir3::Reg hi_out = is_signed ? p3 : dst_p->reg;
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AddU, hi_out, ir3::MultiSrc::from_gpr(p3),
                                ir3::MultiSrc::from_gpr(t), true, false, ir3::Cond::Lt, sy7));
                            record_alu_write(hi_out);
                            if (is_signed) {
                                // Signed correction: hi_s = hi_u - ((a < 0) ? b : 0) - ((b < 0) ? a : 0)
                                const ir3::Reg sgn = alloc_temp_scalar(false);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::AshrB, sgn, ir3::MultiSrc::from_gpr(a),
                                    ir3::MultiSrc::from_imm11(31), true));
                                record_alu_write(sgn);
                                const ir3::SyncFlags ss1 = prepare_reads({sgn, b}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::AndB, sgn, ir3::MultiSrc::from_gpr(sgn),
                                    ir3::MultiSrc::from_gpr(b), true, false, ir3::Cond::Lt, ss1));
                                record_alu_write(sgn);
                                const ir3::SyncFlags ss2 = prepare_reads({hi_out, sgn}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::SubU, hi_out, ir3::MultiSrc::from_gpr(hi_out),
                                    ir3::MultiSrc::from_gpr(sgn), true, false, ir3::Cond::Lt, ss2));
                                record_alu_write(hi_out);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::AshrB, sgn, ir3::MultiSrc::from_gpr(b),
                                    ir3::MultiSrc::from_imm11(31), true));
                                record_alu_write(sgn);
                                const ir3::SyncFlags ss3 = prepare_reads({sgn, a}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::AndB, sgn, ir3::MultiSrc::from_gpr(sgn),
                                    ir3::MultiSrc::from_gpr(a), true, false, ir3::Cond::Lt, ss3));
                                record_alu_write(sgn);
                                const ir3::SyncFlags ss4 = prepare_reads({hi_out, sgn}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::SubU, dst_p->reg, ir3::MultiSrc::from_gpr(hi_out),
                                    ir3::MultiSrc::from_gpr(sgn), true, false, ir3::Cond::Lt, ss4));
                                record_alu_write(dst_p->reg);
                                out_shader->stats.int_ops += 6u;
                            }
                            out_shader->stats.int_ops += 17u;
                        }
                        break;
                    }
                }
                break;
            }

            case Op::FMad: {
                if (!need_ops(3u)) break;
                const bool half = is_half_type(ins.type);
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                uint16_t cid = 0u;
                bool cneg = false;
                ir3::Cat3Src cs0{};
                ir3::Reg s1{};
                ir3::Cat3Src cs2{};
                std::vector<ir3::Reg> gpr_srcs;
                if (!half && try_const_pool_f32(ins.operands[0], &cid, &cneg)) {
                    cs0 = ir3::Cat3Src::from_const(cid, cneg);
                    s1 = coerce_reg_width(ensure_gpr(ins.operands[1], ins.type), ins.type);
                    const ir3::Reg s2 = coerce_reg_width(ensure_gpr(ins.operands[2], ins.type), ins.type);
                    cs2 = ir3::Cat3Src::from_gpr(s2);
                    gpr_srcs = {s1, s2};
                } else if (!half && try_const_pool_f32(ins.operands[1], &cid, &cneg)) {
                    // Commute mul operands: a * const + c -> const * a + c (keeps src2 as GPR!).
                    cs0 = ir3::Cat3Src::from_const(cid, cneg);
                    s1 = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                    const ir3::Reg s2 = coerce_reg_width(ensure_gpr(ins.operands[2], ins.type), ins.type);
                    cs2 = ir3::Cat3Src::from_gpr(s2);
                    gpr_srcs = {s1, s2};
                } else if (!half && try_const_pool_f32(ins.operands[2], &cid, &cneg)) {
                    const ir3::Reg s0 = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                    s1 = coerce_reg_width(ensure_gpr(ins.operands[1], ins.type), ins.type);
                    cs0 = ir3::Cat3Src::from_gpr(s0);
                    cs2 = ir3::Cat3Src::from_const(cid, cneg);
                    gpr_srcs = {s0, s1};
                } else {
                    const ir3::Reg s0 = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                    s1 = coerce_reg_width(ensure_gpr(ins.operands[1], ins.type), ins.type);
                    const ir3::Reg s2 = coerce_reg_width(ensure_gpr(ins.operands[2], ins.type), ins.type);
                    cs0 = ir3::Cat3Src::from_gpr(s0);
                    cs2 = ir3::Cat3Src::from_gpr(s2);
                    gpr_srcs = {s0, s1, s2};
                }
                const ir3::SyncFlags sync = prepare_reads(gpr_srcs, 3u);
                const ir3::Cat3Op op = half ? ir3::Cat3Op::MadF16 : ir3::Cat3Op::MadF32;
                out_shader->code.push_back(ir3::emit_cat3_ex(op, dst_p->reg, cs0, s1, cs2, false, sync));
                record_alu_write(dst_p->reg);
                if (half) ++out_shader->stats.fp16_ops;
                else ++out_shader->stats.fp32_ops;
                ++out_shader->stats.fma_ops;
                break;
            }

            case Op::FRcp:
            case Op::FRsq:
            case Op::FExp2:
            case Op::FLog2:
            case Op::FSqrt:
            case Op::FSin:
            case Op::FCos: {
                if (!need_ops(1u)) break;
                const bool half = is_half_type(ins.type);
                const ir3::Reg s0 = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                ir3::Cat4Op op = ir3::Cat4Op::Rcp;
                if (ins.op == Op::FRsq) op = ir3::Cat4Op::Rsq;
                else if (ins.op == Op::FExp2) op = ir3::Cat4Op::Exp2;
                else if (ins.op == Op::FLog2) op = ir3::Cat4Op::Log2;
                else if (ins.op == Op::FSqrt) op = ir3::Cat4Op::Sqrt;
                else if (ins.op == Op::FSin) op = ir3::Cat4Op::Sin;
                else if (ins.op == Op::FCos) op = ir3::Cat4Op::Cos;
                if (half) {
                    // Promote F16 Cat4 EFU ops to full FP32 on Adreno 750 (avoids hrsq/hlog2/hexp2/hsqrt).
                    const ir3::Reg f0 = alloc_temp_scalar(false);
                    const ir3::SyncFlags sync_in = prepare_reads({s0}, 3u);
                    out_shader->code.push_back(
                        ir3::emit_mov_gpr(f0, ir3::DataType::F32, s0, ir3::DataType::F16, sync_in));
                    record_alu_write(f0);
                    const ir3::SyncFlags sync_efu = prepare_reads({f0}, 6u);
                    out_shader->code.push_back(
                        ir3::emit_cat4(op, f0, ir3::MultiSrc::from_gpr(f0), true, false, sync_efu));
                    record_alu_write(f0, HazardKind::Ss);
                    const ir3::SyncFlags sync_out = prepare_reads({f0}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(
                        dst_p->reg, ir3::DataType::F16, f0, ir3::DataType::F32, sync_out));
                    record_alu_write(dst_p->reg);
                    ++out_shader->stats.fp16_ops;
                    ++out_shader->stats.efu_ops;
                    break;
                }
                const ir3::SyncFlags sync = prepare_reads({s0}, 6u);
                out_shader->code.push_back(
                    ir3::emit_cat4(op, dst_p->reg, ir3::MultiSrc::from_gpr(s0), true, false, sync));
                record_alu_write(dst_p->reg, HazardKind::Ss);
                ++out_shader->stats.fp32_ops;
                ++out_shader->stats.efu_ops;
                break;
            }

            case Op::FCmp: {
                if (fused_fcmp_skip.count(idx)) break;
                if (!need_ops(2u)) break;
                const bool half = ins.flag;
                const ValueType op_ty = half ? ValueType::F16 : ValueType::F32;
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                ir3::FlutImm fl = ir3::FlutImm::Zero;
                bool fl_neg = false;
                uint16_t cid = 0u;
                ir3::MultiSrc ms0{}, ms1{};
                std::vector<ir3::Reg> gpr_srcs;
                if (try_const_flut(ins.operands[1], half, &fl, &fl_neg)) {
                    const ir3::Reg s0 =
                        coerce_reg_width(ensure_gpr(ins.operands[0], op_ty), op_ty);
                    ms0 = ir3::MultiSrc::from_gpr(s0);
                    ms1 = ir3::MultiSrc::from_flut(fl, half,
                                                   fl_neg ? ir3::SrcMod::Neg : ir3::SrcMod::None);
                    gpr_srcs.push_back(s0);
                } else if (try_const_flut(ins.operands[0], half, &fl, &fl_neg)) {
                    const ir3::Reg s1 =
                        coerce_reg_width(ensure_gpr(ins.operands[1], op_ty), op_ty);
                    ms0 = ir3::MultiSrc::from_flut(fl, half,
                                                   fl_neg ? ir3::SrcMod::Neg : ir3::SrcMod::None);
                    ms1 = ir3::MultiSrc::from_gpr(s1);
                    gpr_srcs.push_back(s1);
                } else if (!half && try_const_pool_f32(ins.operands[1], &cid, &fl_neg)) {
                    const ir3::Reg s0 =
                        coerce_reg_width(ensure_gpr(ins.operands[0], op_ty), op_ty);
                    ms0 = ir3::MultiSrc::from_gpr(s0);
                    ms1 = ir3::MultiSrc::from_const(cid, false,
                                                    fl_neg ? ir3::SrcMod::Neg : ir3::SrcMod::None);
                    gpr_srcs.push_back(s0);
                } else if (!half && try_const_pool_f32(ins.operands[0], &cid, &fl_neg)) {
                    const ir3::Reg s1 =
                        coerce_reg_width(ensure_gpr(ins.operands[1], op_ty), op_ty);
                    ms0 = ir3::MultiSrc::from_const(cid, false,
                                                    fl_neg ? ir3::SrcMod::Neg : ir3::SrcMod::None);
                    ms1 = ir3::MultiSrc::from_gpr(s1);
                    gpr_srcs.push_back(s1);
                } else {
                    const ir3::Reg s0 =
                        coerce_reg_width(ensure_gpr(ins.operands[0], op_ty), op_ty);
                    const ir3::Reg s1 =
                        coerce_reg_width(ensure_gpr(ins.operands[1], op_ty), op_ty);
                    ms0 = ir3::MultiSrc::from_gpr(s0);
                    ms1 = ir3::MultiSrc::from_gpr(s1);
                    gpr_srcs = {s0, s1};
                }
                const ir3::SyncFlags sync = prepare_reads(gpr_srcs, 3u);
                out_shader->code.push_back(
                    ir3::emit_cat2(ir3::Cat2Op::CmpsF, dst_p->reg, ms0, ms1, !half, false,
                                   static_cast<ir3::Cond>(ins.comp), sync));
                record_alu_write(dst_p->reg);
                if (half) ++out_shader->stats.fp16_ops;
                else ++out_shader->stats.fp32_ops;
                break;
            }

            case Op::ICmp: {
                if (fused_icmp_skip.count(idx)) break;
                if (!need_ops(2u)) break;
                const ValueType op0_ty = val_types.count(ins.operands[0])
                                             ? val_types.at(ins.operands[0])
                                             : ins.type;
                const ValueType op1_ty = val_types.count(ins.operands[1])
                                             ? val_types.at(ins.operands[1])
                                             : op0_ty;
                const bool half = is_half_type(op0_ty) && is_half_type(op1_ty);
                const ValueType cmp_ty =
                    half ? (ins.flag ? ValueType::U16 : ValueType::I16)
                         : (ins.flag ? ValueType::U32 : ValueType::I32);
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                int32_t imm = 0;
                uint16_t cid = 0u;
                ir3::MultiSrc ms0{}, ms1{};
                std::vector<ir3::Reg> gpr_srcs;
                if (try_const_imm11(ins.operands[1], half, &imm)) {
                    const ir3::Reg s0 =
                        coerce_reg_width(ensure_gpr(ins.operands[0], cmp_ty), cmp_ty);
                    ms0 = ir3::MultiSrc::from_gpr(s0);
                    ms1 = ir3::MultiSrc::from_imm11(imm, half);
                    gpr_srcs.push_back(s0);
                } else if (try_const_imm11(ins.operands[0], half, &imm)) {
                    const ir3::Reg s1 =
                        coerce_reg_width(ensure_gpr(ins.operands[1], cmp_ty), cmp_ty);
                    ms0 = ir3::MultiSrc::from_imm11(imm, half);
                    ms1 = ir3::MultiSrc::from_gpr(s1);
                    gpr_srcs.push_back(s1);
                } else if (!half && try_const_pool_u32(ins.operands[1], &cid)) {
                    const ir3::Reg s0 =
                        coerce_reg_width(ensure_gpr(ins.operands[0], cmp_ty), cmp_ty);
                    ms0 = ir3::MultiSrc::from_gpr(s0);
                    ms1 = ir3::MultiSrc::from_const(cid, false);
                    gpr_srcs.push_back(s0);
                } else if (!half && try_const_pool_u32(ins.operands[0], &cid)) {
                    const ir3::Reg s1 =
                        coerce_reg_width(ensure_gpr(ins.operands[1], cmp_ty), cmp_ty);
                    ms0 = ir3::MultiSrc::from_const(cid, false);
                    ms1 = ir3::MultiSrc::from_gpr(s1);
                    gpr_srcs.push_back(s1);
                } else {
                    const ir3::Reg s0 =
                        coerce_reg_width(ensure_gpr(ins.operands[0], cmp_ty), cmp_ty);
                    const ir3::Reg s1 =
                        coerce_reg_width(ensure_gpr(ins.operands[1], cmp_ty), cmp_ty);
                    ms0 = ir3::MultiSrc::from_gpr(s0);
                    ms1 = ir3::MultiSrc::from_gpr(s1);
                    gpr_srcs = {s0, s1};
                }
                const ir3::SyncFlags sync = prepare_reads(gpr_srcs, 3u);
                const ir3::Cat2Op op = ins.flag ? ir3::Cat2Op::CmpsU : ir3::Cat2Op::CmpsS;
                out_shader->code.push_back(
                    ir3::emit_cat2(op, dst_p->reg, ms0, ms1, !half, false,
                                   static_cast<ir3::Cond>(ins.comp), sync));
                record_alu_write(dst_p->reg);
                ++out_shader->stats.int_ops;
                break;
            }

            case Op::Select: {
                if (!need_ops(3u)) break;
                const ValueType cond_ty = val_types.count(ins.operands[0])
                                              ? val_types.at(ins.operands[0])
                                              : ValueType::U32;
                ir3::Reg c_reg = ensure_gpr(ins.operands[0], cond_ty);
                if (ins.type == ValueType::Ptr64) {
                    bool t_ok = false, f_ok = false;
                    const RegAlloc t_val = ensure_ptr_val(ins.operands[1], &t_ok);
                    const RegAlloc f_val = ensure_ptr_val(ins.operands[2], &f_ok);
                    const RegAlloc* dst_p = get_dst_alloc(ins.id);
                    if (!t_ok || !f_ok || !dst_p) break;
                    c_reg = coerce_reg_width(c_reg, ValueType::U32);
                    const ir3::SyncFlags sync =
                        prepare_reads({t_val.reg, t_val.hi_reg, c_reg, f_val.reg, f_val.hi_reg}, 3u);
                    out_shader->code.push_back(ir3::emit_cat3(
                        ir3::Cat3Op::SelB32, dst_p->reg, t_val.reg, c_reg, f_val.reg, false, sync));
                    record_alu_write(dst_p->reg);
                    out_shader->code.push_back(ir3::emit_cat3(
                        ir3::Cat3Op::SelB32, dst_p->hi_reg, t_val.hi_reg, c_reg, f_val.hi_reg, false));
                    record_alu_write(dst_p->hi_reg);
                    if (known_null_ptrs.count(ins.operands[1]) &&
                        known_null_ptrs.count(ins.operands[2])) {
                        known_null_ptrs.insert(ins.id);
                    }
                    if (known_valid_ptrs.count(ins.operands[1]) &&
                        known_valid_ptrs.count(ins.operands[2])) {
                        known_valid_ptrs.insert(ins.id);
                    }
                    ++out_shader->stats.int_ops;
                    break;
                }
                const bool half = is_half_type(ins.type);
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                c_reg = coerce_reg_width(c_reg, half ? ValueType::U16 : ValueType::U32);
                uint16_t cid = 0u;
                bool cneg = false;
                auto try_sel_c32 = [&](uint32_t vid, uint16_t* out_c) -> bool {
                    if (half) return false;
                    if (is_float_type(ins.type)) {
                        // Only fold non-negated floats into sel.b32 (bitwise select cannot negate!).
                        return try_const_pool_f32(vid, out_c, &cneg) && !cneg;
                    }
                    return try_const_pool_u32(vid, out_c);
                };
                ir3::Cat3Src t_src{};
                ir3::Cat3Src f_src{};
                std::vector<ir3::Reg> gpr_srcs;
                if (try_sel_c32(ins.operands[1], &cid)) {
                    t_src = ir3::Cat3Src::from_const(cid);
                    const ir3::Reg f_reg = coerce_reg_width(ensure_gpr(ins.operands[2], ins.type), ins.type);
                    f_src = ir3::Cat3Src::from_gpr(f_reg);
                    gpr_srcs = {c_reg, f_reg};
                } else if (try_sel_c32(ins.operands[2], &cid)) {
                    const ir3::Reg t_reg = coerce_reg_width(ensure_gpr(ins.operands[1], ins.type), ins.type);
                    t_src = ir3::Cat3Src::from_gpr(t_reg);
                    f_src = ir3::Cat3Src::from_const(cid);
                    gpr_srcs = {t_reg, c_reg};
                } else {
                    const ir3::Reg t_reg = coerce_reg_width(ensure_gpr(ins.operands[1], ins.type), ins.type);
                    const ir3::Reg f_reg = coerce_reg_width(ensure_gpr(ins.operands[2], ins.type), ins.type);
                    t_src = ir3::Cat3Src::from_gpr(t_reg);
                    f_src = ir3::Cat3Src::from_gpr(f_reg);
                    gpr_srcs = {t_reg, c_reg, f_reg};
                }
                const ir3::SyncFlags sync = prepare_reads(gpr_srcs, 3u);
                // Always use bitwise `sel.b16`/`sel.b32`: LLVM/AIR `select i1` feeds integer 0/1
                // into src1 (`cmps.*` output), whereas `sel.f16`/`sel.f32` compares float `>= 0.0`
                // and treats subnormal `0x1` as `0.0` under FTZ.
                const ir3::Cat3Op op = half ? ir3::Cat3Op::SelB16 : ir3::Cat3Op::SelB32;
                out_shader->code.push_back(
                    ir3::emit_cat3_ex(op, dst_p->reg, t_src, c_reg, f_src, false, sync));
                record_alu_write(dst_p->reg);
                if (is_float_type(ins.type)) {
                    if (half) ++out_shader->stats.fp16_ops;
                    else ++out_shader->stats.fp32_ops;
                } else {
                    ++out_shader->stats.int_ops;
                }
                break;
            }

            case Op::IMul: {
                if (!need_ops(2u)) break;
                const bool half = is_half_type(ins.type);
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;

                // Fast exact power-of-two constant multiplier -> single-cycle shl.b.
                auto try_const_u32 = [&](uint32_t vid, uint32_t* out_val) -> bool {
                    uint32_t root = vid;
                    if (auto ait = alias_root.find(root); ait != alias_root.end()) root = ait->second;
                    auto it = const_defs.find(root);
                    if (it == const_defs.end()) return false;
                    *out_val = half ? static_cast<uint32_t>(it->second.imm_bits & 0xffffull)
                                    : static_cast<uint32_t>(it->second.imm_bits & 0xffffffffull);
                    return true;
                };
                uint32_t c0 = 0u, c1 = 0u;
                const bool k0 = try_const_u32(ins.operands[0], &c0);
                const bool k1 = try_const_u32(ins.operands[1], &c1);
                const uint32_t pow_c = k1 ? c1 : (k0 ? c0 : 0u);
                const bool pow_ok = (k1 || k0) && pow_c != 0u && (pow_c & (pow_c - 1u)) == 0u;
                if (pow_ok) {
                    const uint32_t var_op = k1 ? ins.operands[0] : ins.operands[1];
                    const ir3::Reg sv = coerce_reg_width(ensure_gpr(var_op, ins.type), ins.type);
                    uint32_t sh = 0u;
                    for (uint32_t v = pow_c; v > 1u; v >>= 1u) ++sh;
                    const ir3::SyncFlags sync = prepare_reads({sv}, 3u);
                    if (sh == 0u) {
                        const ir3::DataType dt = half ? ir3::DataType::U16 : ir3::DataType::U32;
                        out_shader->code.push_back(ir3::emit_mov_gpr(dst_p->reg, dt, sv, dt, sync));
                    } else {
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::ShlB, dst_p->reg, ir3::MultiSrc::from_gpr(sv),
                            ir3::MultiSrc::from_imm11(static_cast<int32_t>(sh), half), !half, false,
                            ir3::Cond::Lt, sync));
                    }
                    record_alu_write(dst_p->reg);
                    ++out_shader->stats.int_ops;
                    break;
                }

                const ir3::Reg s0 = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                const ir3::Reg s1 = coerce_reg_width(ensure_gpr(ins.operands[1], ins.type), ins.type);
                if (half) {
                    const ir3::SyncFlags sync = prepare_reads({s0, s1}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::MulS24, dst_p->reg, ir3::MultiSrc::from_gpr(s0),
                        ir3::MultiSrc::from_gpr(s1), false, false, ir3::Cond::Lt, sync));
                    record_alu_write(dst_p->reg);
                } else {
                    // Exact 32x32 -> 32 two's-complement multiply (handles negative & >= 2^24 values!):
                    // lo  = mull.u(s0, s1)                     [s0_lo * s1_lo]
                    // m1  = madsh.m16(s0, s1, lo)              [+ ((s0_lo * s1_hi) << 16)]
                    // dst = madsh.m16(s1, s0, m1)              [+ ((s1_lo * s0_hi) << 16)]
                    const bool need_hi1 = !(k1 && (c1 >> 16u) == 0u);
                    const bool need_hi0 = !(k0 && (c0 >> 16u) == 0u);
                    const ir3::Reg t0 = (need_hi1 || need_hi0) ? alloc_temp_scalar(false) : dst_p->reg;
                    const ir3::SyncFlags sync0 = prepare_reads({s0, s1}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::MullU, t0, ir3::MultiSrc::from_gpr(s0),
                        ir3::MultiSrc::from_gpr(s1), true, false, ir3::Cond::Lt, sync0));
                    record_alu_write(t0);
                    ir3::Reg acc = t0;
                    if (need_hi1) {
                        const ir3::Reg out1 = need_hi0 ? alloc_temp_scalar(false) : dst_p->reg;
                        const ir3::SyncFlags sync1 = prepare_reads({s0, s1, acc}, 3u);
                        out_shader->code.push_back(ir3::emit_cat3(
                            ir3::Cat3Op::MadshM16, out1, s0, s1, acc, false, sync1));
                        record_alu_write(out1);
                        acc = out1;
                    }
                    if (need_hi0) {
                        const ir3::SyncFlags sync2 = prepare_reads({s1, s0, acc}, 3u);
                        out_shader->code.push_back(ir3::emit_cat3(
                            ir3::Cat3Op::MadshM16, dst_p->reg, s1, s0, acc, false, sync2));
                        record_alu_write(dst_p->reg);
                    }
                }
                ++out_shader->stats.int_ops;
                break;
            }

            case Op::IAdd:
            case Op::ISub:
            case Op::BitAnd:
            case Op::BitOr:
            case Op::BitXor:
            case Op::Shl:
            case Op::Shr:
            case Op::AShr: {
                if (!need_ops(2u)) break;
                const bool half = is_half_type(ins.type);
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                int32_t imm = 0;
                uint16_t cid = 0u;
                ir3::MultiSrc ms0{}, ms1{};
                std::vector<ir3::Reg> gpr_srcs;
                if (try_const_imm11(ins.operands[1], half, &imm)) {
                    const ir3::Reg s0 =
                        coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                    ms0 = ir3::MultiSrc::from_gpr(s0);
                    ms1 = ir3::MultiSrc::from_imm11(imm, half);
                    gpr_srcs.push_back(s0);
                } else if (try_const_imm11(ins.operands[0], half, &imm)) {
                    const ir3::Reg s1 =
                        coerce_reg_width(ensure_gpr(ins.operands[1], ins.type), ins.type);
                    ms0 = ir3::MultiSrc::from_imm11(imm, half);
                    ms1 = ir3::MultiSrc::from_gpr(s1);
                    gpr_srcs.push_back(s1);
                } else if (!half && try_const_pool_u32(ins.operands[1], &cid)) {
                    const ir3::Reg s0 =
                        coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                    ms0 = ir3::MultiSrc::from_gpr(s0);
                    ms1 = ir3::MultiSrc::from_const(cid, false);
                    gpr_srcs.push_back(s0);
                } else if (!half && try_const_pool_u32(ins.operands[0], &cid)) {
                    const ir3::Reg s1 =
                        coerce_reg_width(ensure_gpr(ins.operands[1], ins.type), ins.type);
                    ms0 = ir3::MultiSrc::from_const(cid, false);
                    ms1 = ir3::MultiSrc::from_gpr(s1);
                    gpr_srcs.push_back(s1);
                } else {
                    const ir3::Reg s0 =
                        coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                    const ir3::Reg s1 =
                        coerce_reg_width(ensure_gpr(ins.operands[1], ins.type), ins.type);
                    ms0 = ir3::MultiSrc::from_gpr(s0);
                    ms1 = ir3::MultiSrc::from_gpr(s1);
                    gpr_srcs = {s0, s1};
                }
                const ir3::SyncFlags sync = prepare_reads(gpr_srcs, 3u);
                ir3::Cat2Op op = ir3::Cat2Op::AddU;
                if (ins.op == Op::ISub) op = ir3::Cat2Op::SubU;
                else if (ins.op == Op::BitAnd) op = ir3::Cat2Op::AndB;
                else if (ins.op == Op::BitOr) op = ir3::Cat2Op::OrB;
                else if (ins.op == Op::BitXor) op = ir3::Cat2Op::XorB;
                else if (ins.op == Op::Shl) op = ir3::Cat2Op::ShlB;
                else if (ins.op == Op::Shr) op = ir3::Cat2Op::ShrB;
                else if (ins.op == Op::AShr) op = ir3::Cat2Op::AshrB;
                out_shader->code.push_back(
                    ir3::emit_cat2(op, dst_p->reg, ms0, ms1, !half, false, ir3::Cond::Lt, sync));
                record_alu_write(dst_p->reg);
                ++out_shader->stats.int_ops;
                break;
            }

            case Op::UDiv:
            case Op::SDiv:
            case Op::URem:
            case Op::SRem: {
                if (!need_ops(2u)) break;
                const bool half = is_half_type(ins.type);
                const bool is_signed = (ins.op == Op::SDiv || ins.op == Op::SRem);
                const bool is_rem = (ins.op == Op::URem || ins.op == Op::SRem);
                const ir3::Reg s0 = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;

                // Fast exact power-of-two constant divisor path (common in binary searches & strides).
                uint32_t rhs_root = ins.operands[1];
                if (auto ait = alias_root.find(rhs_root); ait != alias_root.end()) rhs_root = ait->second;
                if (auto cdit = const_defs.find(rhs_root); cdit != const_defs.end()) {
                    const uint32_t raw_d =
                        half ? static_cast<uint32_t>(cdit->second.imm_bits & 0xffffull)
                             : static_cast<uint32_t>(cdit->second.imm_bits & 0xffffffffull);
                    const int32_t sd =
                        half ? static_cast<int32_t>(static_cast<int16_t>(raw_d))
                             : static_cast<int32_t>(raw_d);
                    const uint32_t ud = is_signed ? (sd > 0 ? static_cast<uint32_t>(sd) : 0u) : raw_d;
                    if (ud != 0u && (ud & (ud - 1u)) == 0u) {
                        uint32_t shift = 0u;
                        for (uint32_t v = ud; v > 1u; v >>= 1u) ++shift;
                        const ir3::DataType dt = half ? ir3::DataType::U16 : ir3::DataType::U32;
                        if (shift == 0u) {
                            if (is_rem) {
                                out_shader->code.push_back(ir3::emit_mov_imm(dst_p->reg, dt, 0u));
                                record_alu_write(dst_p->reg);
                            } else {
                                const ir3::SyncFlags sync = prepare_reads({s0}, 3u);
                                out_shader->code.push_back(
                                    ir3::emit_mov_gpr(dst_p->reg, dt, s0, dt, sync));
                                record_alu_write(dst_p->reg);
                            }
                            ++out_shader->stats.int_ops;
                            break;
                        }
                        if (!is_signed) {
                            if (!is_rem) {
                                const ir3::SyncFlags sync = prepare_reads({s0}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::ShrB, dst_p->reg, ir3::MultiSrc::from_gpr(s0),
                                    ir3::MultiSrc::from_imm11(static_cast<int32_t>(shift), half),
                                    !half, false, ir3::Cond::Lt, sync));
                                record_alu_write(dst_p->reg);
                            } else {
                                const uint32_t mask = ud - 1u;
                                if (mask <= 1023u) {
                                    const ir3::SyncFlags sync = prepare_reads({s0}, 3u);
                                    out_shader->code.push_back(ir3::emit_cat2(
                                        ir3::Cat2Op::AndB, dst_p->reg, ir3::MultiSrc::from_gpr(s0),
                                        ir3::MultiSrc::from_imm11(static_cast<int32_t>(mask), half),
                                        !half, false, ir3::Cond::Lt, sync));
                                    record_alu_write(dst_p->reg);
                                } else {
                                    const ir3::Reg mreg = alloc_temp_scalar(half);
                                    out_shader->code.push_back(ir3::emit_mov_imm(mreg, dt, mask));
                                    record_alu_write(mreg);
                                    const ir3::SyncFlags sync = prepare_reads({s0, mreg}, 3u);
                                    out_shader->code.push_back(ir3::emit_cat2(
                                        ir3::Cat2Op::AndB, dst_p->reg, ir3::MultiSrc::from_gpr(s0),
                                        ir3::MultiSrc::from_gpr(mreg), !half, false, ir3::Cond::Lt,
                                        sync));
                                    record_alu_write(dst_p->reg);
                                }
                            }
                            ++out_shader->stats.int_ops;
                            break;
                        } else {
                            // Exact signed truncating division toward zero by 2^shift:
                            // q = (s0 + ((s0 >>a (W-1)) >>u (W-shift))) >>a shift
                            const uint32_t W = half ? 16u : 32u;
                            const ir3::Reg sign_r = alloc_temp_scalar(half);
                            const ir3::Reg bias_r = alloc_temp_scalar(half);
                            const ir3::Reg adj_r = alloc_temp_scalar(half);
                            const ir3::SyncFlags s_sync = prepare_reads({s0}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AshrB, sign_r, ir3::MultiSrc::from_gpr(s0),
                                ir3::MultiSrc::from_imm11(static_cast<int32_t>(W - 1u), half),
                                !half, false, ir3::Cond::Lt, s_sync));
                            record_alu_write(sign_r);
                            const ir3::SyncFlags b_sync = prepare_reads({sign_r}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShrB, bias_r, ir3::MultiSrc::from_gpr(sign_r),
                                ir3::MultiSrc::from_imm11(static_cast<int32_t>(W - shift), half),
                                !half, false, ir3::Cond::Lt, b_sync));
                            record_alu_write(bias_r);
                            const ir3::SyncFlags a_sync = prepare_reads({s0, bias_r}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AddU, adj_r, ir3::MultiSrc::from_gpr(s0),
                                ir3::MultiSrc::from_gpr(bias_r), !half, false, ir3::Cond::Lt,
                                a_sync));
                            record_alu_write(adj_r);
                            if (!is_rem) {
                                const ir3::SyncFlags q_sync = prepare_reads({adj_r}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::AshrB, dst_p->reg, ir3::MultiSrc::from_gpr(adj_r),
                                    ir3::MultiSrc::from_imm11(static_cast<int32_t>(shift), half),
                                    !half, false, ir3::Cond::Lt, q_sync));
                                record_alu_write(dst_p->reg);
                            } else {
                                const ir3::Reg q_r = sign_r;
                                const ir3::Reg p_r = bias_r;
                                const ir3::SyncFlags q_sync = prepare_reads({adj_r}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::AshrB, q_r, ir3::MultiSrc::from_gpr(adj_r),
                                    ir3::MultiSrc::from_imm11(static_cast<int32_t>(shift), half),
                                    !half, false, ir3::Cond::Lt, q_sync));
                                record_alu_write(q_r);
                                const ir3::SyncFlags p_sync = prepare_reads({q_r}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::ShlB, p_r, ir3::MultiSrc::from_gpr(q_r),
                                    ir3::MultiSrc::from_imm11(static_cast<int32_t>(shift), half),
                                    !half, false, ir3::Cond::Lt, p_sync));
                                record_alu_write(p_r);
                                const ir3::SyncFlags r_sync = prepare_reads({s0, p_r}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::SubU, dst_p->reg, ir3::MultiSrc::from_gpr(s0),
                                    ir3::MultiSrc::from_gpr(p_r), !half, false, ir3::Cond::Lt,
                                    r_sync));
                                record_alu_write(dst_p->reg);
                            }
                            ++out_shader->stats.int_ops;
                            break;
                        }
                    }
                }

                // General integer div/rem: FP32 reciprocal estimate + exact integer +/-1 correction.
                const ir3::Reg s1 = coerce_reg_width(ensure_gpr(ins.operands[1], ins.type), ins.type);
                ir3::Reg a32 = s0;
                ir3::Reg b32 = s1;
                if (half) {
                    a32 = alloc_temp_scalar(false);
                    b32 = alloc_temp_scalar(false);
                    const ir3::DataType src_dt = is_signed ? ir3::DataType::S16 : ir3::DataType::U16;
                    const ir3::DataType dst_dt = is_signed ? ir3::DataType::S32 : ir3::DataType::U32;
                    const ir3::SyncFlags sa_sync = prepare_reads({s0}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(a32, dst_dt, s0, src_dt, sa_sync));
                    record_alu_write(a32);
                    const ir3::SyncFlags sb_sync = prepare_reads({s1}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(b32, dst_dt, s1, src_dt, sb_sync));
                    record_alu_write(b32);
                }

                ir3::Reg ua = a32;
                ir3::Reg ub = b32;
                ir3::Reg neg_out{};
                if (is_signed) {
                    const ir3::Reg sign_a = alloc_temp_scalar(false);
                    const ir3::Reg sign_b = alloc_temp_scalar(false);
                    ua = alloc_temp_scalar(false);
                    ub = alloc_temp_scalar(false);
                    const ir3::SyncFlags sa_sync = prepare_reads({a32}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::AshrB, sign_a, ir3::MultiSrc::from_gpr(a32),
                        ir3::MultiSrc::from_imm11(31), true, false, ir3::Cond::Lt, sa_sync));
                    record_alu_write(sign_a);
                    const ir3::SyncFlags sb_sync = prepare_reads({b32}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::AshrB, sign_b, ir3::MultiSrc::from_gpr(b32),
                        ir3::MultiSrc::from_imm11(31), true, false, ir3::Cond::Lt, sb_sync));
                    record_alu_write(sign_b);
                    const ir3::SyncFlags xa_sync = prepare_reads({a32, sign_a}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::XorB, ua, ir3::MultiSrc::from_gpr(a32),
                        ir3::MultiSrc::from_gpr(sign_a), true, false, ir3::Cond::Lt, xa_sync));
                    record_alu_write(ua);
                    const ir3::SyncFlags na_sync = prepare_reads({ua, sign_a}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::SubU, ua, ir3::MultiSrc::from_gpr(ua),
                        ir3::MultiSrc::from_gpr(sign_a), true, false, ir3::Cond::Lt, na_sync));
                    record_alu_write(ua);
                    const ir3::SyncFlags xb_sync = prepare_reads({b32, sign_b}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::XorB, ub, ir3::MultiSrc::from_gpr(b32),
                        ir3::MultiSrc::from_gpr(sign_b), true, false, ir3::Cond::Lt, xb_sync));
                    record_alu_write(ub);
                    const ir3::SyncFlags nb_sync = prepare_reads({ub, sign_b}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::SubU, ub, ir3::MultiSrc::from_gpr(ub),
                        ir3::MultiSrc::from_gpr(sign_b), true, false, ir3::Cond::Lt, nb_sync));
                    record_alu_write(ub);
                    if (is_rem) {
                        neg_out = sign_a;
                    } else {
                        neg_out = sign_a;
                        const ir3::SyncFlags xo_sync = prepare_reads({sign_a, sign_b}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::XorB, neg_out, ir3::MultiSrc::from_gpr(sign_a),
                            ir3::MultiSrc::from_gpr(sign_b), true, false, ir3::Cond::Lt, xo_sync));
                        record_alu_write(neg_out);
                    }
                }

                const ir3::Reg ub_safe = alloc_temp_scalar(false);
                const ir3::Reg t0 = alloc_temp_scalar(false);
                const ir3::Reg t1 = alloc_temp_scalar(false);
                const ir3::Reg t2 = alloc_temp_scalar(false);
                const ir3::Reg t3 = alloc_temp_scalar(false);
                const ir3::Reg q = alloc_temp_scalar(false);

                const ir3::SyncFlags ms_sync = prepare_reads({ub}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::MaxU, ub_safe, ir3::MultiSrc::from_gpr(ub),
                    ir3::MultiSrc::from_imm11(1), true, false, ir3::Cond::Lt, ms_sync));
                record_alu_write(ub_safe);

                const ir3::SyncFlags fa_sync = prepare_reads({ua}, 3u);
                out_shader->code.push_back(
                    ir3::emit_mov_gpr(t0, ir3::DataType::F32, ua, ir3::DataType::U32, fa_sync));
                record_alu_write(t0);
                const ir3::SyncFlags fb_sync = prepare_reads({ub_safe}, 3u);
                out_shader->code.push_back(
                    ir3::emit_mov_gpr(t1, ir3::DataType::F32, ub_safe, ir3::DataType::U32, fb_sync));
                record_alu_write(t1);
                const ir3::SyncFlags rcp_sync = prepare_reads({t1}, 6u);
                out_shader->code.push_back(ir3::emit_cat4(
                    ir3::Cat4Op::Rcp, t2, ir3::MultiSrc::from_gpr(t1), true, false, rcp_sync));
                record_alu_write(t2, HazardKind::Ss);
                ++out_shader->stats.efu_ops;
                const ir3::SyncFlags fq_sync = prepare_reads({t0, t2}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::MulF, t3, ir3::MultiSrc::from_gpr(t0),
                    ir3::MultiSrc::from_gpr(t2), true, false, ir3::Cond::Lt, fq_sync));
                record_alu_write(t3);
                const ir3::SyncFlags cq_sync = prepare_reads({t3}, 3u);
                out_shader->code.push_back(
                    ir3::emit_mov_gpr(q, ir3::DataType::U32, t3, ir3::DataType::F32, cq_sync));
                record_alu_write(q);

                // Exact integer +/-1 correction: if q*b > a -> q-=1; then rem = a - q*b; if rem >= b -> q+=1, rem-=b.
                const ir3::SyncFlags qb_sync = prepare_reads({q, ub_safe}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::MulU24, t0, ir3::MultiSrc::from_gpr(q),
                    ir3::MultiSrc::from_gpr(ub_safe), true, false, ir3::Cond::Lt, qb_sync));
                record_alu_write(t0); // t0 = qb
                const ir3::SyncFlags gt_sync = prepare_reads({t0, ua}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::CmpsU, t1, ir3::MultiSrc::from_gpr(t0),
                    ir3::MultiSrc::from_gpr(ua), true, false, ir3::Cond::Gt, gt_sync));
                record_alu_write(t1); // t1 = (qb > ua)
                const ir3::SyncFlags qm1_sync = prepare_reads({q}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::SubU, t2, ir3::MultiSrc::from_gpr(q),
                    ir3::MultiSrc::from_imm11(1), true, false, ir3::Cond::Lt, qm1_sync));
                record_alu_write(t2);
                const ir3::SyncFlags sq1_sync = prepare_reads({t2, t1, q}, 3u);
                out_shader->code.push_back(
                    ir3::emit_cat3(ir3::Cat3Op::SelB32, q, t2, t1, q, false, sq1_sync));
                record_alu_write(q);
                const ir3::SyncFlags qbm_sync = prepare_reads({t0, ub_safe}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::SubU, t3, ir3::MultiSrc::from_gpr(t0),
                    ir3::MultiSrc::from_gpr(ub_safe), true, false, ir3::Cond::Lt, qbm_sync));
                record_alu_write(t3);
                const ir3::SyncFlags sqb_sync = prepare_reads({t3, t1, t0}, 3u);
                out_shader->code.push_back(
                    ir3::emit_cat3(ir3::Cat3Op::SelB32, t0, t3, t1, t0, false, sqb_sync));
                record_alu_write(t0); // t0 = adjusted qb

                const ir3::SyncFlags rem_sync = prepare_reads({ua, t0}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::SubU, t2, ir3::MultiSrc::from_gpr(ua),
                    ir3::MultiSrc::from_gpr(t0), true, false, ir3::Cond::Lt, rem_sync));
                record_alu_write(t2); // t2 = rem
                const ir3::SyncFlags ge_sync = prepare_reads({t2, ub_safe}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::CmpsU, t1, ir3::MultiSrc::from_gpr(t2),
                    ir3::MultiSrc::from_gpr(ub_safe), true, false, ir3::Cond::Ge, ge_sync));
                record_alu_write(t1); // t1 = (rem >= ub_safe)

                ir3::Reg res_u = is_rem ? t2 : q;
                if (!is_rem) {
                    const ir3::SyncFlags qp1_sync = prepare_reads({q}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::AddU, t3, ir3::MultiSrc::from_gpr(q),
                        ir3::MultiSrc::from_imm11(1), true, false, ir3::Cond::Lt, qp1_sync));
                    record_alu_write(t3);
                    const ir3::SyncFlags sq2_sync = prepare_reads({t3, t1, q}, 3u);
                    out_shader->code.push_back(
                        ir3::emit_cat3(ir3::Cat3Op::SelB32, q, t3, t1, q, false, sq2_sync));
                    record_alu_write(q);
                } else {
                    const ir3::SyncFlags rmb_sync = prepare_reads({t2, ub_safe}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::SubU, t3, ir3::MultiSrc::from_gpr(t2),
                        ir3::MultiSrc::from_gpr(ub_safe), true, false, ir3::Cond::Lt, rmb_sync));
                    record_alu_write(t3);
                    const ir3::SyncFlags sr2_sync = prepare_reads({t3, t1, t2}, 3u);
                    out_shader->code.push_back(
                        ir3::emit_cat3(ir3::Cat3Op::SelB32, t2, t3, t1, t2, false, sr2_sync));
                    record_alu_write(t2);
                }

                // Zero-constant temp for negation and divide-by-zero guard.
                out_shader->code.push_back(ir3::emit_mov_imm(t0, ir3::DataType::U32, 0u));
                record_alu_write(t0);
                if (is_signed) {
                    const ir3::SyncFlags nr_sync = prepare_reads({t0, res_u}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::SubU, t3, ir3::MultiSrc::from_gpr(t0),
                        ir3::MultiSrc::from_gpr(res_u), true, false, ir3::Cond::Lt, nr_sync));
                    record_alu_write(t3);
                    const ir3::SyncFlags sn_sync = prepare_reads({t3, neg_out, res_u}, 3u);
                    out_shader->code.push_back(ir3::emit_cat3(
                        ir3::Cat3Op::SelB32, res_u, t3, neg_out, res_u, false, sn_sync));
                    record_alu_write(res_u);
                }
                const ir3::SyncFlags nz_sync = prepare_reads({ub}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::CmpsU, t1, ir3::MultiSrc::from_gpr(ub),
                    ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Ne, nz_sync));
                record_alu_write(t1);
                if (half) {
                    const ir3::SyncFlags gz_sync = prepare_reads({res_u, t1, t0}, 3u);
                    out_shader->code.push_back(
                        ir3::emit_cat3(ir3::Cat3Op::SelB32, t3, res_u, t1, t0, false, gz_sync));
                    record_alu_write(t3);
                    const ir3::SyncFlags cv_sync = prepare_reads({t3}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(
                        dst_p->reg, ir3::DataType::U16, t3, ir3::DataType::U32, cv_sync));
                    record_alu_write(dst_p->reg);
                } else {
                    const ir3::SyncFlags gz_sync = prepare_reads({res_u, t1, t0}, 3u);
                    out_shader->code.push_back(ir3::emit_cat3(
                        ir3::Cat3Op::SelB32, dst_p->reg, res_u, t1, t0, false, gz_sync));
                    record_alu_write(dst_p->reg);
                }
                ++out_shader->stats.int_ops;
                break;
            }

            case Op::FPExt:
            case Op::FPTrunc:
            case Op::SExt:
            case Op::ZExt:
            case Op::ITrunc:
            case Op::SIToFP:
            case Op::UIToFP:
            case Op::FPToSI:
            case Op::FPToUI: {
                if (!need_ops(1u)) break;
                const ValueType src_ty = val_types.count(ins.operands[0])
                                             ? val_types.at(ins.operands[0])
                                             : ValueType::U32;
                const ir3::Reg s0 = ensure_gpr(ins.operands[0], src_ty);
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                const ir3::SyncFlags sync = prepare_reads({s0}, 3u);
                ir3::DataType src_dt = ir3::DataType::U32;
                ir3::DataType dst_dt = ir3::DataType::U32;
                if (ins.op == Op::FPExt || ins.op == Op::FPTrunc) {
                    src_dt = s0.is_half() ? ir3::DataType::F16 : ir3::DataType::F32;
                    dst_dt = dst_p->reg.is_half() ? ir3::DataType::F16 : ir3::DataType::F32;
                } else if (ins.op == Op::SExt) {
                    // Signed->signed conversion: Adreno cov.s16u32/cov.s32u32 clamps negatives to 0!
                    src_dt = s0.is_half() ? ir3::DataType::S16 : ir3::DataType::S32;
                    dst_dt = dst_p->reg.is_half() ? ir3::DataType::S16 : ir3::DataType::S32;
                } else if (ins.op == Op::ZExt || ins.op == Op::ITrunc) {
                    // Unsigned->unsigned bit-preserving zero-extend / truncate.
                    src_dt = s0.is_half() ? ir3::DataType::U16 : ir3::DataType::U32;
                    dst_dt = dst_p->reg.is_half() ? ir3::DataType::U16 : ir3::DataType::U32;
                } else if (ins.op == Op::SIToFP) {
                    src_dt = s0.is_half() ? ir3::DataType::S16 : ir3::DataType::S32;
                    dst_dt = dst_p->reg.is_half() ? ir3::DataType::F16 : ir3::DataType::F32;
                } else if (ins.op == Op::UIToFP) {
                    src_dt = s0.is_half() ? ir3::DataType::U16 : ir3::DataType::U32;
                    dst_dt = dst_p->reg.is_half() ? ir3::DataType::F16 : ir3::DataType::F32;
                } else if (ins.op == Op::FPToSI) {
                    src_dt = s0.is_half() ? ir3::DataType::F16 : ir3::DataType::F32;
                    dst_dt = dst_p->reg.is_half() ? ir3::DataType::S16 : ir3::DataType::S32;
                } else { // Op::FPToUI
                    src_dt = s0.is_half() ? ir3::DataType::F16 : ir3::DataType::F32;
                    dst_dt = dst_p->reg.is_half() ? ir3::DataType::U16 : ir3::DataType::U32;
                }
                if (src_dt == dst_dt && dst_p->reg.encoded_id() == s0.encoded_id() &&
                    dst_p->reg.is_half() == s0.is_half() && !sync.ss && !sync.sy) {
                    break;
                }
                // Adreno A750 erratum (I1_COV_F16_TO_U32/S32): widen f16 -> f32 first before
                // converting to 32-bit integer (avoids QuartzCore brim_jump_lph / simple_rim_lph hazard).
                if (src_dt == ir3::DataType::F16 &&
                    (dst_dt == ir3::DataType::U32 || dst_dt == ir3::DataType::S32)) {
                    const ir3::Reg ftmp = alloc_temp_scalar(false);
                    out_shader->code.push_back(
                        ir3::emit_mov_gpr(ftmp, ir3::DataType::F32, s0, ir3::DataType::F16, sync));
                    record_alu_write(ftmp);
                    const ir3::SyncFlags sync2 = prepare_reads({ftmp}, 3u);
                    out_shader->code.push_back(
                        ir3::emit_mov_gpr(dst_p->reg, dst_dt, ftmp, ir3::DataType::F32, sync2));
                    record_alu_write(dst_p->reg);
                    out_shader->stats.cov_ops += 2u;
                    break;
                }
                out_shader->code.push_back(
                    ir3::emit_mov_gpr(dst_p->reg, dst_dt, s0, src_dt, sync));
                record_alu_write(dst_p->reg);
                ++out_shader->stats.cov_ops;
                break;
            }

            case Op::PtrAddImm: {
                if (!need_ops(1u)) break;
                if (known_null_ptrs.count(ins.operands[0])) {
                    known_null_ptrs.insert(ins.id);
                }
                if (known_valid_ptrs.count(ins.operands[0]) && ins.offset_bytes >= 0) {
                    known_valid_ptrs.insert(ins.id);
                }
                if (ins.offset_bytes == 0) {
                    // Alias already shares root register allocation in Pass 2.
                    break;
                }
                bool base_ok = false;
                const RegAlloc base = ensure_ptr_val(ins.operands[0], &base_ok);
                const RegAlloc* dst = get_dst_alloc(ins.id);
                if (!base_ok || !dst) break;
                if (ins.offset_bytes > 0) {
                    const uint32_t mag = static_cast<uint32_t>(ins.offset_bytes);
                    const bool reuse_hi_for_carry =
                        (dst->hi_reg.encoded_id() != base.hi_reg.encoded_id()) &&
                        (dst->hi_reg.encoded_id() != dst->reg.encoded_id());
                    if (mag <= 1023u) {
                        const ir3::SyncFlags sync = prepare_reads({base.reg}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AddU, dst->reg, ir3::MultiSrc::from_gpr(base.reg),
                            ir3::MultiSrc::from_imm11(static_cast<int32_t>(mag)), true, false,
                            ir3::Cond::Lt, sync));
                        record_alu_write(dst->reg);
                        const ir3::Reg carry =
                            reuse_hi_for_carry ? dst->hi_reg : alloc_temp_scalar(false);
                        const ir3::SyncFlags sc = prepare_reads({dst->reg}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::CmpsU, carry, ir3::MultiSrc::from_gpr(dst->reg),
                            ir3::MultiSrc::from_imm11(static_cast<int32_t>(mag)), true, false,
                            ir3::Cond::Lt, sc));
                        record_alu_write(carry);
                        const ir3::SyncFlags sh = prepare_reads({base.hi_reg, carry}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AddU, dst->hi_reg, ir3::MultiSrc::from_gpr(base.hi_reg),
                            ir3::MultiSrc::from_gpr(carry), true, false, ir3::Cond::Lt, sh));
                        record_alu_write(dst->hi_reg);
                    } else {
                        const ir3::Reg tmp = alloc_temp_scalar(false);
                        out_shader->code.push_back(ir3::emit_mov_imm(tmp, ir3::DataType::U32, mag));
                        record_alu_write(tmp);
                        const ir3::SyncFlags sync = prepare_reads({base.reg, tmp}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AddU, dst->reg, ir3::MultiSrc::from_gpr(base.reg),
                            ir3::MultiSrc::from_gpr(tmp), true, false, ir3::Cond::Lt, sync));
                        record_alu_write(dst->reg);
                        const ir3::Reg carry =
                            (reuse_hi_for_carry && dst->hi_reg.encoded_id() != tmp.encoded_id())
                                ? dst->hi_reg
                                : alloc_temp_scalar(false);
                        const ir3::SyncFlags sc = prepare_reads({dst->reg, tmp}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::CmpsU, carry, ir3::MultiSrc::from_gpr(dst->reg),
                            ir3::MultiSrc::from_gpr(tmp), true, false, ir3::Cond::Lt, sc));
                        record_alu_write(carry);
                        const ir3::SyncFlags sh = prepare_reads({base.hi_reg, carry}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AddU, dst->hi_reg, ir3::MultiSrc::from_gpr(base.hi_reg),
                            ir3::MultiSrc::from_gpr(carry), true, false, ir3::Cond::Lt, sh));
                        record_alu_write(dst->hi_reg);
                    }
                } else {
                    // Negative signed offset: subtract magnitude from low word and propagate
                    // unsigned borrow (`base_lo < mag`) into high word.
                    const uint32_t mag =
                        static_cast<uint32_t>(-static_cast<int64_t>(ins.offset_bytes));
                    const bool reuse_hi_for_borrow =
                        (dst->hi_reg.encoded_id() != base.hi_reg.encoded_id()) &&
                        (dst->hi_reg.encoded_id() != base.reg.encoded_id()) &&
                        (dst->hi_reg.encoded_id() != dst->reg.encoded_id());
                    if (mag <= 1023u) {
                        const ir3::Reg borrow =
                            reuse_hi_for_borrow ? dst->hi_reg : alloc_temp_scalar(false);
                        const ir3::SyncFlags sync = prepare_reads({base.reg}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::SubU, dst->reg, ir3::MultiSrc::from_gpr(base.reg),
                            ir3::MultiSrc::from_imm11(static_cast<int32_t>(mag)), true, false,
                            ir3::Cond::Lt, sync));
                        record_alu_write(dst->reg);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::CmpsU, borrow, ir3::MultiSrc::from_gpr(base.reg),
                            ir3::MultiSrc::from_imm11(static_cast<int32_t>(mag)), true, false,
                            ir3::Cond::Lt));
                        record_alu_write(borrow);
                        const ir3::SyncFlags sh = prepare_reads({base.hi_reg, borrow}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::SubU, dst->hi_reg, ir3::MultiSrc::from_gpr(base.hi_reg),
                            ir3::MultiSrc::from_gpr(borrow), true, false, ir3::Cond::Lt, sh));
                        record_alu_write(dst->hi_reg);
                    } else {
                        const ir3::Reg tmp = alloc_temp_scalar(false);
                        const ir3::Reg borrow =
                            (reuse_hi_for_borrow && dst->hi_reg.encoded_id() != tmp.encoded_id())
                                ? dst->hi_reg
                                : alloc_temp_scalar(false);
                        out_shader->code.push_back(ir3::emit_mov_imm(tmp, ir3::DataType::U32, mag));
                        record_alu_write(tmp);
                        const ir3::SyncFlags sync = prepare_reads({base.reg, tmp}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::SubU, dst->reg, ir3::MultiSrc::from_gpr(base.reg),
                            ir3::MultiSrc::from_gpr(tmp), true, false, ir3::Cond::Lt, sync));
                        record_alu_write(dst->reg);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::CmpsU, borrow, ir3::MultiSrc::from_gpr(base.reg),
                            ir3::MultiSrc::from_gpr(tmp), true, false, ir3::Cond::Lt));
                        record_alu_write(borrow);
                        const ir3::SyncFlags sh = prepare_reads({base.hi_reg, borrow}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::SubU, dst->hi_reg, ir3::MultiSrc::from_gpr(base.hi_reg),
                            ir3::MultiSrc::from_gpr(borrow), true, false, ir3::Cond::Lt, sh));
                        record_alu_write(dst->hi_reg);
                    }
                }
                break;
            }

            case Op::PtrAdd: {
                if (!need_ops(2u)) break;
                if (known_null_ptrs.count(ins.operands[0])) {
                    known_null_ptrs.insert(ins.id);
                }
                if (known_valid_ptrs.count(ins.operands[0]) && ins.offset_bytes >= 0) {
                    known_valid_ptrs.insert(ins.id);
                }
                bool base_ok = false;
                const RegAlloc base = ensure_ptr_val(ins.operands[0], &base_ok);
                ir3::Reg off = ensure_gpr(ins.operands[1], ValueType::U32);
                off = coerce_reg_width(off, ValueType::U32);
                const RegAlloc* dst = get_dst_alloc(ins.id);
                if (!base_ok || !dst) break;
                const bool reuse_hi_for_carry =
                    (dst->hi_reg.encoded_id() != base.reg.encoded_id()) &&
                    (dst->hi_reg.encoded_id() != base.hi_reg.encoded_id()) &&
                    (dst->hi_reg.encoded_id() != off.encoded_id()) &&
                    (dst->hi_reg.encoded_id() != dst->reg.encoded_id());
                const ir3::Reg carry =
                    reuse_hi_for_carry ? dst->hi_reg : alloc_temp_scalar(false);
                const ir3::Reg off_hi = alloc_temp_scalar(false);
                const ir3::SyncFlags sync = prepare_reads({base.reg, off}, 3u);
                out_shader->code.push_back(
                    ir3::emit_cat2(ir3::Cat2Op::AddU, dst->reg, ir3::MultiSrc::from_gpr(base.reg),
                                   ir3::MultiSrc::from_gpr(off), true, false, ir3::Cond::Lt, sync));
                record_alu_write(dst->reg);
                out_shader->code.push_back(
                    ir3::emit_cat2(ir3::Cat2Op::AshrB, off_hi, ir3::MultiSrc::from_gpr(off),
                                   ir3::MultiSrc::from_imm11(31), true, false, ir3::Cond::Lt));
                record_alu_write(off_hi);
                const ir3::SyncFlags sc = prepare_reads({dst->reg, base.reg}, 3u);
                out_shader->code.push_back(
                    ir3::emit_cat2(ir3::Cat2Op::CmpsU, carry, ir3::MultiSrc::from_gpr(dst->reg),
                                   ir3::MultiSrc::from_gpr(base.reg), true, false, ir3::Cond::Lt,
                                   sc));
                record_alu_write(carry);
                const ir3::SyncFlags sh1 = prepare_reads({off_hi, carry}, 3u);
                out_shader->code.push_back(
                    ir3::emit_cat2(ir3::Cat2Op::AddU, carry, ir3::MultiSrc::from_gpr(off_hi),
                                   ir3::MultiSrc::from_gpr(carry), true, false, ir3::Cond::Lt,
                                   sh1));
                record_alu_write(carry);
                const ir3::SyncFlags sh2 = prepare_reads({base.hi_reg, carry}, 3u);
                out_shader->code.push_back(
                    ir3::emit_cat2(ir3::Cat2Op::AddU, dst->hi_reg,
                                   ir3::MultiSrc::from_gpr(base.hi_reg),
                                   ir3::MultiSrc::from_gpr(carry), true, false, ir3::Cond::Lt,
                                   sh2));
                record_alu_write(dst->hi_reg);
                break;
            }

            case Op::LoadGlobal: {
                if (auto plit = promoted_load_specs.find(ins.id);
                    plit != promoted_load_specs.end()) {
                    const PromotedLoadSpec& spec = plit->second;
                    if (spec.direct_c32) {
                        // Value resides directly in constant RAM `c[cid]` (0 instructions, 0 GPRs).
                        break;
                    }
                    const RegAlloc* dst_p = get_dst_alloc(ins.id);
                    if (!dst_p || spec.promo_idx >= out_shader->promoted_ubos.size()) break;
                    const uint16_t dw_cid = static_cast<uint16_t>(
                        out_shader->promoted_ubos[spec.promo_idx].const_vec4_offset * 4u +
                        (spec.byte_offset / 4u));
                    const uint32_t byte_in_dw = spec.byte_offset & 3u;
                    if (!ins.flag) {
                        // 16-bit promoted UBO load (avoid dst_conv on bitwise shr.b).
                        if (byte_in_dw == 0u) {
                            out_shader->code.push_back(ir3::emit_cov_const(
                                dst_p->reg, ir3::DataType::U16, dw_cid, ir3::DataType::U32));
                            record_alu_write(dst_p->reg);
                        } else {
                            const ir3::Reg tmp = alloc_temp_scalar(false);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShrB, tmp, ir3::MultiSrc::from_const(dw_cid),
                                ir3::MultiSrc::from_imm11(16), true));
                            record_alu_write(tmp);
                            const ir3::SyncFlags sy = prepare_reads({tmp}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(
                                dst_p->reg, dst_p->reg.is_half() ? ir3::DataType::U16 : ir3::DataType::U32,
                                tmp, ir3::DataType::U32, sy));
                            record_alu_write(dst_p->reg);
                        }
                    } else {
                        // 8-bit promoted UBO load: extract byte in 32-bit GPR, then narrow if half.
                        const ir3::Reg tmp = alloc_temp_scalar(false);
                        if (byte_in_dw == 0u) {
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, tmp, ir3::MultiSrc::from_const(dw_cid),
                                ir3::MultiSrc::from_imm11(0xff), true));
                            record_alu_write(tmp);
                        } else {
                            const ir3::Reg sh_tmp = alloc_temp_scalar(false);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShrB, sh_tmp, ir3::MultiSrc::from_const(dw_cid),
                                ir3::MultiSrc::from_imm11(static_cast<int32_t>(byte_in_dw * 8u)),
                                true));
                            record_alu_write(sh_tmp);
                            const ir3::SyncFlags sy = prepare_reads({sh_tmp}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, tmp, ir3::MultiSrc::from_gpr(sh_tmp),
                                ir3::MultiSrc::from_imm11(0xff), true, false, ir3::Cond::Lt, sy));
                            record_alu_write(tmp);
                        }
                        const ir3::SyncFlags sm = prepare_reads({tmp}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(
                            dst_p->reg, dst_p->reg.is_half() ? ir3::DataType::U16 : ir3::DataType::U32,
                            tmp, ir3::DataType::U32, sm));
                        record_alu_write(dst_p->reg);
                    }
                    ++out_shader->stats.int_ops;
                    break;
                }
                if (!need_ops(1u)) break;
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                if (known_null_ptrs.count(ins.operands[0])) {
                    if (ins.type == ValueType::Ptr64) {
                        known_null_ptrs.insert(ins.id);
                        out_shader->code.push_back(
                            ir3::emit_mov_imm(dst_p->reg, ir3::DataType::U32, 0u));
                        record_alu_write(dst_p->reg);
                        out_shader->code.push_back(
                            ir3::emit_mov_imm(dst_p->hi_reg, ir3::DataType::U32, 0u));
                        record_alu_write(dst_p->hi_reg);
                    } else {
                        out_shader->code.push_back(
                            ir3::emit_mov_imm(dst_p->reg, to_ir3_type(ins.type), 0u));
                        record_alu_write(dst_p->reg);
                    }
                    ++out_shader->stats.guarded_null_loads;
                    break;
                }
                bool base_ok = false;
                const RegAlloc base = ensure_ptr_val(ins.operands[0], &base_ok);
                if (!base_ok) break;
                const uint8_t ld_dwords = (ins.type == ValueType::Ptr64) ? 2u : 1u;
                const ir3::DataType ld_dt =
                    (ins.type == ValueType::Ptr64)
                        ? ir3::DataType::U32
                        : (ins.flag ? (is_half_type(ins.type) ? ir3::DataType::U8 : ir3::DataType::U8_32)
                                    : to_ir3_type(ins.type));
                if (known_valid_ptrs.count(ins.operands[0]) != 0u) {
                    // Pointer is proven derived from a non-null Op::Param buffer slot (runtime
                    // always populates UBO #0 with valid GPUVA >= 0x100000000 or safe_zero_bo):
                    // emit direct unguarded Cat6 `ldg` without redundant 5-insn branch/NOP guard.
                    const ir3::SyncFlags sync = prepare_reads({base.reg, base.hi_reg}, 6u);
                    out_shader->code.push_back(ir3::emit_ldg_imm(
                        dst_p->reg, base.reg, ins.offset_bytes, ld_dt, ld_dwords, sync));
                    record_alu_write(dst_p->reg, HazardKind::Sy);
                    if (ins.type == ValueType::Ptr64) {
                        record_alu_write(dst_p->hi_reg, HazardKind::Sy);
                    }
                    ++out_shader->stats.mem_ops;
                    break;
                }
                // Pre-zero destination and guard against runtime null/sub-4GiB (hi == 0) addresses
                // across ALL stages (VS, FS, and CS). On Adreno 750 (va_start >= 0x01_0000_0000),
                // every valid GPU VA has ptr_hi != 0, so a single `cmps.u.eq p0.x, base.hi_reg, (0)`
                // blocks both null and truncated 32-bit VAs.
                out_shader->code.push_back(
                    ir3::emit_mov_imm(dst_p->reg, to_ir3_type(ins.type), 0u));
                record_alu_write(dst_p->reg);
                if (ins.type == ValueType::Ptr64) {
                    out_shader->code.push_back(
                        ir3::emit_mov_imm(dst_p->hi_reg, ir3::DataType::U32, 0u));
                    record_alu_write(dst_p->hi_reg);
                }
                const ir3::Reg p0x = ir3::make_p0_reg(0u);
                const ir3::SyncFlags sync_hi = prepare_reads({base.hi_reg}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(base.hi_reg),
                    ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Eq, sync_hi));
                record_alu_write(p0x);
                (void)prepare_reads({p0x}, 6u);
                const size_t br_idx = out_shader->code.size();
                out_shader->code.push_back(ir3::emit_br(0u, 0, false));
                ++cycle;
                mark_block_boundary();
                const ir3::SyncFlags sync = prepare_reads({base.reg, base.hi_reg}, 6u);
                out_shader->code.push_back(ir3::emit_ldg_imm(
                    dst_p->reg, base.reg, ins.offset_bytes, ld_dt, ld_dwords, sync));
                record_alu_write(dst_p->reg, HazardKind::Sy);
                if (ins.type == ValueType::Ptr64) {
                    record_alu_write(dst_p->hi_reg, HazardKind::Sy);
                }
                const int32_t rel = static_cast<int32_t>(out_shader->code.size() - br_idx);
                out_shader->code[br_idx] = ir3::emit_br(0u, rel, false);
                jp_insn_indices.push_back(out_shader->code.size());
                mark_block_boundary();
                ++out_shader->stats.mem_ops;
                break;
            }

            case Op::StoreGlobal: {
                if (!need_ops(2u)) break;
                if (known_null_ptrs.count(ins.operands[0])) {
                    ++out_shader->stats.guarded_null_loads;
                    break;
                }
                out_shader->has_global_store = true;
                const ValueType val_ty =
                    val_types.count(ins.operands[1]) ? val_types.at(ins.operands[1]) : ins.type;
                if (val_ty == ValueType::Ptr64) {
                    bool val_ok = false;
                    const RegAlloc val_ptr = ensure_ptr_val(ins.operands[1], &val_ok);
                    if (!val_ok) break;
                    bool base_ok = false;
                    const RegAlloc base = ensure_ptr_val(ins.operands[0], &base_ok);
                    if (!base_ok) break;
                    ir3::Reg v_lo = val_ptr.reg;
                    ir3::Reg v_hi = val_ptr.hi_reg;
                    if (v_lo.is_half() || v_hi.is_half() || v_lo.num >= 48u ||
                        v_hi.encoded_id() != static_cast<uint8_t>(v_lo.encoded_id() + 1u)) {
                        const auto [p0, p1] = alloc_temp_vec2();
                        const ir3::SyncFlags s0 = prepare_reads({v_lo}, 3u);
                        out_shader->code.push_back(
                            ir3::emit_mov_gpr(p0, ir3::DataType::U32, v_lo, ir3::DataType::U32, s0));
                        record_alu_write(p0);
                        const ir3::SyncFlags s1 = prepare_reads({v_hi}, 3u);
                        out_shader->code.push_back(
                            ir3::emit_mov_gpr(p1, ir3::DataType::U32, v_hi, ir3::DataType::U32, s1));
                        record_alu_write(p1);
                        v_lo = p0;
                        v_hi = p1;
                    }
                    const ir3::Reg p0x = ir3::make_p0_reg(0u);
                    const ir3::SyncFlags sync_hi = prepare_reads({base.hi_reg}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(base.hi_reg),
                        ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Eq, sync_hi));
                    record_alu_write(p0x);
                    (void)prepare_reads({p0x}, 6u);
                    const size_t br_idx = out_shader->code.size();
                    out_shader->code.push_back(ir3::emit_br(0u, 0, false));
                    ++cycle;
                    mark_block_boundary();
                    const ir3::SyncFlags sync =
                        prepare_reads({base.reg, base.hi_reg, v_lo, v_hi}, 6u);
                    out_shader->code.push_back(ir3::emit_stg_imm(
                        base.reg, ins.offset_bytes, v_lo, ir3::DataType::U32, 2u, sync));
                    const int32_t rel = static_cast<int32_t>(out_shader->code.size() - br_idx);
                    out_shader->code[br_idx] = ir3::emit_br(0u, rel, false);
                    jp_insn_indices.push_back(out_shader->code.size());
                    mark_block_boundary();
                    pending_stg_sync = true;
                    ++out_shader->stats.mem_ops;
                    break;
                }
                const ir3::Reg val = ensure_gpr(ins.operands[1], val_ty);
                bool base_ok = false;
                const RegAlloc base = ensure_ptr_val(ins.operands[0], &base_ok);
                if (!base_ok) break;
                const ir3::DataType st_ty =
                    ins.flag ? (is_half_type(val_ty) ? ir3::DataType::U8 : ir3::DataType::U8_32)
                             : (is_half_type(val_ty) ? ir3::DataType::U16 : ir3::DataType::U32);
                const ir3::Reg p0x = ir3::make_p0_reg(0u);
                const ir3::SyncFlags sync_hi = prepare_reads({base.hi_reg}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(base.hi_reg),
                    ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Eq, sync_hi));
                record_alu_write(p0x);
                (void)prepare_reads({p0x}, 6u);
                const size_t br_idx = out_shader->code.size();
                out_shader->code.push_back(ir3::emit_br(0u, 0, false));
                ++cycle;
                mark_block_boundary();
                const ir3::SyncFlags sync = prepare_reads({base.reg, base.hi_reg, val}, 6u);
                out_shader->code.push_back(
                    ir3::emit_stg_imm(base.reg, ins.offset_bytes, val, st_ty, 1u, sync));
                const int32_t rel = static_cast<int32_t>(out_shader->code.size() - br_idx);
                out_shader->code[br_idx] = ir3::emit_br(0u, rel, false);
                jp_insn_indices.push_back(out_shader->code.size());
                mark_block_boundary();
                pending_stg_sync = true;
                ++out_shader->stats.mem_ops;
                break;
            }

            case Op::LoadLocal: {
                if (!need_ops(1u)) break;
                const RegAlloc* dst = get_dst_alloc(ins.id);
                if (!dst) break;
                const ValueType off_ty = val_types.count(ins.operands[0])
                                             ? val_types.at(ins.operands[0])
                                             : ValueType::U32;
                const bool is_h = dst->reg.is_half();
                const int32_t elem_b = is_h ? 2 : 4;
                uint32_t vec_n = 1u;
                std::array<const Inst*, 4> v_ins{};
                std::array<ir3::Reg, 4> v_dst{};
                v_ins[0] = &ins;
                v_dst[0] = dst->reg;
                RegMask v_dst_mask = mask_for_reg(dst->reg);
                if (!ins.flag) {
                    uint32_t run = 1u;
                    for (uint32_t b = 1u; b < 4u && (idx + b) < fn.insts.size(); ++b) {
                        if (inst_to_bb[idx + b] != cur_bb_idx) break;
                        const Inst& cand = fn.insts[idx + b];
                        if (cand.dead || cand.op != Op::LoadLocal || cand.flag) break;
                        if (cand.operands.size() != 1u || cand.operands[0] != ins.operands[0]) break;
                        if (cand.offset_bytes != ins.offset_bytes + static_cast<int32_t>(b) * elem_b) break;
                        const RegAlloc* cdp = get_dst_alloc(cand.id);
                        if (!cdp || cdp->reg.is_half() != is_h) break;
                        const RegMask cdm = mask_for_reg(cdp->reg);
                        if (v_dst_mask.intersects(cdm)) break;
                        bool dep = false;
                        for (uint32_t a = 0u; a < run; ++a) {
                            if (cand.operands[0] == v_ins[a]->id) dep = true;
                        }
                        if (dep) break;
                        v_ins[run] = &cand;
                        v_dst[run] = cdp->reg;
                        v_dst_mask.or_with(cdm);
                        ++run;
                    }
                    if (run >= 2u) {
                        bool direct_contig = true;
                        for (uint32_t b = 1u; b < run; ++b) {
                            if (v_dst[b].encoded_id() != v_dst[0].encoded_id() + b) {
                                direct_contig = false;
                                break;
                            }
                        }
                        const RegMask check_busy = inst_live_mask[cur_idx]
                                                       .combined(cur_inst_const_mask)
                                                       .combined(cur_inst_temp_mask)
                                                       .combined(v_dst_mask);
                        const bool can_alloc_v4 =
                            is_h ? find_half_vec4(check_busy).has_value()
                                 : find_full_vec4(check_busy, prefer_high).has_value();
                        if (direct_contig || can_alloc_v4) {
                            vec_n = run;
                            cur_inst_temp_mask.or_with(v_dst_mask);
                        }
                    }
                }
                const ir3::Reg off_src = ensure_gpr(ins.operands[0], off_ty);
                ir3::Reg off_r = off_src;
                if (off_src.is_half() || v_dst_mask.intersects(mask_for_reg(off_src))) {
                    off_r = alloc_temp_scalar(false);
                    const ir3::SyncFlags sy0 = prepare_reads({off_src}, 3u);
                    const ir3::DataType off_src_dt =
                        off_src.is_half() ? ir3::DataType::U16 : ir3::DataType::U32;
                    out_shader->code.push_back(ir3::emit_mov_gpr(
                        off_r, ir3::DataType::U32, off_src, off_src_dt, sy0));
                    record_alu_write(off_r);
                }
                const ir3::DataType ld_ty =
                    ins.flag ? (is_h ? ir3::DataType::U8 : ir3::DataType::U8_32)
                             : (is_h ? ir3::DataType::U16 : ir3::DataType::U32);
                bool direct_contig = (vec_n == 1u);
                if (vec_n > 1u) {
                    direct_contig = true;
                    for (uint32_t b = 1u; b < vec_n; ++b) {
                        if (v_dst[b].encoded_id() != v_dst[0].encoded_id() + b) {
                            direct_contig = false;
                            break;
                        }
                    }
                }
                const ir3::Reg ld_base = direct_contig ? v_dst[0] : alloc_temp_vec4(is_h);
                const ir3::SyncFlags sync = prepare_cat56_reads({off_r});
                // Adreno A750 compute/tile threadgroup LM (`SP_CS_CNTL_1`, 32 KiB) uses `ldl` (`(ss)` producer).
                out_shader->code.push_back(ir3::emit_ldl_imm(
                    ld_base, off_r, ins.offset_bytes, ld_ty, static_cast<uint8_t>(vec_n), sync));
                for (uint32_t b = 0u; b < vec_n; ++b) {
                    const uint8_t eid = static_cast<uint8_t>(ld_base.encoded_id() + b);
                    const ir3::Reg rb = is_h ? ir3::make_half_reg(eid >> 2u, eid & 3u)
                                             : ir3::make_full_reg(eid >> 2u, eid & 3u);
                    record_alu_write(rb, HazardKind::Ss);
                }
                if (!direct_contig) {
                    for (uint32_t b = 0u; b < vec_n; ++b) {
                        const uint8_t eid = static_cast<uint8_t>(ld_base.encoded_id() + b);
                        const ir3::Reg rb = is_h ? ir3::make_half_reg(eid >> 2u, eid & 3u)
                                                 : ir3::make_full_reg(eid >> 2u, eid & 3u);
                        const ir3::SyncFlags sm = prepare_reads({rb}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(v_dst[b], ld_ty, rb, ld_ty, sm));
                        record_alu_write(v_dst[b]);
                    }
                }
                if (vec_n > 1u) {
                    idx += static_cast<size_t>(vec_n - 1u);
                }
                ++out_shader->stats.mem_ops;
                break;
            }

            case Op::StoreLocal: {
                if (!need_ops(2u)) break;
                const ValueType off_ty = val_types.count(ins.operands[0])
                                             ? val_types.at(ins.operands[0])
                                             : ValueType::U32;
                const ValueType val_ty0 = val_types.count(ins.operands[1])
                                              ? val_types.at(ins.operands[1])
                                              : ValueType::U32;
                const ir3::Reg off_src = ensure_gpr(ins.operands[0], off_ty);
                ir3::Reg off_r = off_src;
                if (off_src.is_half()) {
                    off_r = alloc_temp_scalar(false);
                    const ir3::SyncFlags sy0 = prepare_reads({off_src}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(
                        off_r, ir3::DataType::U32, off_src, ir3::DataType::U16, sy0));
                    record_alu_write(off_r);
                }
                const ir3::Reg val0 = ensure_gpr(ins.operands[1], val_ty0);
                const bool is_h = val0.is_half();
                const int32_t elem_b = is_h ? 2 : 4;
                uint32_t vec_n = 1u;
                std::array<ir3::Reg, 4> vrs{};
                vrs[0] = val0;
                if (!ins.flag) {
                    uint32_t run = 1u;
                    for (uint32_t b = 1u; b < 4u && (idx + b) < fn.insts.size(); ++b) {
                        if (inst_to_bb[idx + b] != cur_bb_idx) break;
                        const Inst& cand = fn.insts[idx + b];
                        if (cand.dead || cand.op != Op::StoreLocal || cand.flag) break;
                        if (cand.operands.size() != 2u || cand.operands[0] != ins.operands[0]) break;
                        if (cand.offset_bytes != ins.offset_bytes + static_cast<int32_t>(b) * elem_b) break;
                        const ValueType cvty = val_types.count(cand.operands[1])
                                                   ? val_types.at(cand.operands[1])
                                                   : ValueType::U32;
                        if (is_half_type(cvty) != is_h) break;
                        ++run;
                    }
                    if (run >= 2u) {
                        bool pre_compat = true;
                        for (uint32_t b = 1u; b < run; ++b) {
                            const uint32_t op_id = fn.insts[idx + b].operands[1];
                            uint32_t proot = op_id;
                            if (auto ait = alias_root.find(proot); ait != alias_root.end()) proot = ait->second;
                            if (promoted_const_cids.count(proot)) {
                                if (is_h) { pre_compat = false; break; }
                                continue;
                            }
                            if (auto cdit = const_defs.find(op_id); cdit != const_defs.end()) {
                                const ValueType cvty = val_types.count(op_id) ? val_types.at(op_id) : ValueType::U32;
                                const ValueType actual_ty =
                                    (cdit->second.type == ValueType::Ptr64) ? cvty : cdit->second.type;
                                if (is_half_type(actual_ty) != is_h) { pre_compat = false; break; }
                                continue;
                            }
                            const RegAlloc* rap = find_alloc(op_id);
                            if (rap && rap->reg.is_half() != is_h) {
                                pre_compat = false;
                                break;
                            }
                        }
                        if (pre_compat) {
                            bool all_match = true;
                            for (uint32_t b = 1u; b < run; ++b) {
                                const Inst& cand = fn.insts[idx + b];
                                const ValueType cvty = val_types.count(cand.operands[1])
                                                           ? val_types.at(cand.operands[1])
                                                           : ValueType::U32;
                                vrs[b] = ensure_gpr(cand.operands[1], cvty);
                                if (vrs[b].is_half() != is_h) {
                                    all_match = false;
                                    break;
                                }
                            }
                            if (all_match) {
                                bool direct_contig = true;
                                for (uint32_t b = 1u; b < run; ++b) {
                                    if (vrs[b].encoded_id() != vrs[0].encoded_id() + b) {
                                        direct_contig = false;
                                        break;
                                    }
                                }
                                // Compute register availability AFTER ensure_gpr() so cur_inst_const_mask /
                                // cur_inst_temp_mask include all newly materialized operand registers.
                                const RegMask check_busy = inst_live_mask[cur_idx]
                                                               .combined(cur_inst_const_mask)
                                                               .combined(cur_inst_temp_mask);
                                const bool can_alloc_v4 =
                                    is_h ? find_half_vec4(check_busy).has_value()
                                         : find_full_vec4(check_busy, prefer_high).has_value();
                                if (direct_contig || can_alloc_v4) {
                                    vec_n = run;
                                }
                            }
                        }
                    }
                }
                const ir3::DataType st_ty =
                    ins.flag ? (is_h ? ir3::DataType::U8 : ir3::DataType::U8_32)
                             : (is_h ? ir3::DataType::U16 : ir3::DataType::U32);
                bool direct_contig = true;
                for (uint32_t b = 1u; b < vec_n; ++b) {
                    if (vrs[b].encoded_id() != vrs[0].encoded_id() + b) {
                        direct_contig = false;
                        break;
                    }
                }
                ir3::Reg st_base = vrs[0];
                std::vector<ir3::Reg> st_srcs;
                st_srcs.reserve(1u + vec_n);
                st_srcs.push_back(off_r);
                if (!direct_contig) {
                    st_base = alloc_temp_vec4(is_h);
                    for (uint32_t b = 0u; b < vec_n; ++b) {
                        const uint8_t eid = static_cast<uint8_t>(st_base.encoded_id() + b);
                        const ir3::Reg rb = is_h ? ir3::make_half_reg(eid >> 2u, eid & 3u)
                                                 : ir3::make_full_reg(eid >> 2u, eid & 3u);
                        const ir3::SyncFlags sm = prepare_reads({vrs[b]}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(rb, st_ty, vrs[b], st_ty, sm));
                        record_alu_write(rb);
                        st_srcs.push_back(rb);
                    }
                } else {
                    for (uint32_t b = 0u; b < vec_n; ++b) st_srcs.push_back(vrs[b]);
                }
                const ir3::SyncFlags sync = prepare_cat56_reads(st_srcs);
                // Adreno A750 compute/tile threadgroup LM (`SP_CS_CNTL_1`, 32 KiB) uses `stl`.
                out_shader->code.push_back(ir3::emit_stl_imm(
                    off_r, ins.offset_bytes, st_base, st_ty, static_cast<uint8_t>(vec_n), sync));
                if (vec_n > 1u) {
                    idx += static_cast<size_t>(vec_n - 1u);
                }
                pending_stg_sync = true;
                ++out_shader->stats.mem_ops;
                break;
            }

            case Op::Barrier: {
                // Leading Cat0 `nop` so any branch reconvergence `(jp)` lands on `nop`, never Cat7.
                out_shader->code.push_back(ir3::emit_nop());
                ++cycle;
                const bool global_scope = (ins.slot != 1u);
                out_shader->code.push_back(ir3::emit_fence(
                    global_scope, true, true, true,
                    ir3::SyncFlags{.sy = pending_stg_sync, .ss = true}));
                ++cycle;
                if (ins.flag) {
                    out_shader->code.push_back(ir3::emit_bar(
                        global_scope, true, true, true, ir3::SyncFlags{.sy = true, .ss = true}));
                    ++cycle;
                    out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.sy = true, .ss = true}));
                    ++cycle;
                }
                pending_stg_sync = false;
                pending_hazard.fill(HazardKind::None);
                pending_tex_war_mask = RegMask{};
                break;
            }

            case Op::MemFence: {
                const bool want_exec_bar = ins.flag || ((ins.subop & 4u) != 0u);
                const bool scope_l = (ins.subop == 0u) || ((ins.subop & 1u) != 0u);
                const bool scope_g = (ins.subop == 0u) || ((ins.subop & 2u) != 0u);
                if (want_exec_bar) {
                    out_shader->code.push_back(ir3::emit_nop());
                    ++cycle;
                }
                out_shader->code.push_back(ir3::emit_fence(
                    scope_g, scope_l, true, true,
                    ir3::SyncFlags{.sy = pending_stg_sync || scope_g, .ss = true}));
                ++cycle;
                if (want_exec_bar) {
                    out_shader->code.push_back(ir3::emit_bar(
                        scope_g, scope_l, true, true, ir3::SyncFlags{.sy = true, .ss = true}));
                    ++cycle;
                    out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.sy = true, .ss = true}));
                    ++cycle;
                    pending_hazard.fill(HazardKind::None);
                    pending_tex_war_mask = RegMask{};
                }
                pending_stg_sync = false;
                ++out_shader->stats.mem_ops;
                break;
            }

            case Op::QuadOp: {
                out_shader->uses_quad_ops = true;
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                const QuadSubOp qop = static_cast<QuadSubOp>(ins.subop);
                const bool dst_h = dst_p->reg.is_half();
                const ir3::DataType val_dt = to_ir3_type(ins.type);
                const ir3::DataType dst_u_dt = dst_h ? ir3::DataType::U16 : ir3::DataType::U32;
                const ir3::Cat3Op sel_val_op = dst_h ? ir3::Cat3Op::SelB16 : ir3::Cat3Op::SelB32;

                auto emit_qshfl = [&](uint8_t variant, ir3::Reg out_r, ir3::Reg src_r, ir3::Reg lane_r,
                                      ir3::DataType dt) {
                    const bool src_h = src_r.is_half();
                    ir3::Reg lane_use = lane_r;
                    if (variant == 0u && lane_use.is_half() != src_h) {
                        lane_use = alloc_temp_scalar(src_h);
                        const ir3::SyncFlags sc = prepare_reads({lane_r}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(
                            lane_use, src_h ? ir3::DataType::U16 : ir3::DataType::U32,
                            lane_r, lane_r.is_half() ? ir3::DataType::U16 : ir3::DataType::U32, sc));
                        record_alu_write(lane_use);
                    }
                    RegMask avoid = mask_for_reg(src_r);
                    if (variant == 0u) avoid.or_with(mask_for_reg(lane_use));
                    const bool need_tmp = mask_for_reg(out_r).intersects(avoid);
                    const ir3::Reg qd = need_tmp ? alloc_temp_scalar(out_r.is_half()) : out_r;
                    std::vector<ir3::Reg> srcs = {src_r};
                    if (variant == 0u) srcs.push_back(lane_use);
                    const ir3::SyncFlags sq = prepare_cat56_reads(srcs);
                    out_shader->code.push_back(ir3::emit_quad_shuffle(
                        variant, qd, src_r, (variant == 0u) ? lane_use : ir3::Reg{}, dt, 1u, sq));
                    pending_tex_war_mask.or_with(avoid);
                    record_alu_write(qd, HazardKind::Sy);
                    ++out_shader->stats.tex_ops;
                    if (need_tmp) {
                        const ir3::SyncFlags sm = prepare_reads({qd}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(out_r, dt, qd, dt, sm));
                        record_alu_write(out_r);
                    }
                };

                auto emit_get_fid = [&]() -> ir3::Reg {
                    const ir3::Reg fid = alloc_temp_scalar(false);
                    out_shader->code.push_back(ir3::emit_getfiberid(fid, ir3::DataType::U32));
                    record_alu_write(fid, HazardKind::Ss);
                    return fid;
                };

                auto emit_quad_mask_from_shared = [&](ir3::Reg fid, ir3::Reg r49x, ir3::Reg r49y) -> ir3::Reg {
                    const ir3::Reg half_r = alloc_temp_scalar(false);
                    const ir3::Reg qsh = alloc_temp_scalar(false);
                    const ir3::Reg mlo = alloc_temp_scalar(false);
                    const ir3::Reg mhi = alloc_temp_scalar(false);
                    const ir3::Reg wm = alloc_temp_scalar(false);
                    const ir3::SyncFlags s0 = prepare_reads({fid, r49x, r49y}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::ShrB, half_r, ir3::MultiSrc::from_gpr(fid),
                        ir3::MultiSrc::from_imm11(5), true, false, ir3::Cond::Lt, s0));
                    record_alu_write(half_r);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::AndB, qsh, ir3::MultiSrc::from_gpr(fid),
                        ir3::MultiSrc::from_imm11(28), true));
                    record_alu_write(qsh);
                    out_shader->code.push_back(ir3::emit_mov_gpr(
                        mlo, ir3::DataType::U32, r49x, ir3::DataType::U32));
                    record_alu_write(mlo);
                    out_shader->code.push_back(ir3::emit_mov_gpr(
                        mhi, ir3::DataType::U32, r49y, ir3::DataType::U32));
                    record_alu_write(mhi);
                    const ir3::SyncFlags s1 = prepare_reads({mhi, half_r, mlo}, 3u);
                    out_shader->code.push_back(ir3::emit_cat3(
                        ir3::Cat3Op::SelB32, wm, mhi, half_r, mlo, false, s1));
                    record_alu_write(wm);
                    const ir3::SyncFlags s2 = prepare_reads({wm, qsh}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::ShrB, wm, ir3::MultiSrc::from_gpr(wm),
                        ir3::MultiSrc::from_gpr(qsh), true, false, ir3::Cond::Lt, s2));
                    record_alu_write(wm);
                    const ir3::SyncFlags s3 = prepare_reads({wm}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::AndB, wm, ir3::MultiSrc::from_gpr(wm),
                        ir3::MultiSrc::from_imm11(0xf), true, false, ir3::Cond::Lt, s3));
                    record_alu_write(wm);
                    return wm;
                };

                auto emit_quad_active_mask = [&](ir3::Reg fid) -> ir3::Reg {
                    out_shader->uses_shared_regs = true;
                    const ir3::Reg r49x = ir3::make_shared_reg(1u, 0u);
                    const ir3::Reg r49y = ir3::make_shared_reg(1u, 1u);
                    out_shader->code.push_back(ir3::emit_movmsk(r49x, 64u));
                    record_alu_write(r49x, HazardKind::Ss);
                    record_alu_write(r49y, HazardKind::Ss);
                    return emit_quad_mask_from_shared(fid, r49x, r49y);
                };

                auto emit_quad_ballot_mask = [&](ir3::Reg fid, ir3::Reg pred_r) -> ir3::Reg {
                    out_shader->uses_shared_regs = true;
                    const ir3::Reg r49x = ir3::make_shared_reg(1u, 0u);
                    const ir3::Reg r49y = ir3::make_shared_reg(1u, 1u);
                    out_shader->code.push_back(ir3::emit_mov_imm(r49x, ir3::DataType::U32, 0u));
                    record_alu_write(r49x, HazardKind::Ss);
                    out_shader->code.push_back(ir3::emit_mov_imm(r49y, ir3::DataType::U32, 0u));
                    record_alu_write(r49y, HazardKind::Ss);
                    const ir3::Reg p0x = ir3::make_p0_reg(0u);
                    const ir3::SyncFlags sp = prepare_reads({pred_r, r49x, r49y}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(pred_r),
                        ir3::MultiSrc::from_imm11(0, pred_r.is_half()), !pred_r.is_half(), false,
                        ir3::Cond::Eq, sp));
                    record_alu_write(p0x);
                    (void)prepare_reads({p0x}, 6u);
                    flush_alu_delay_for_branch();
                    const size_t br_pc = out_shader->code.size();
                    out_shader->code.push_back(ir3::emit_br(0u, 0, false));
                    ++cycle;
                    mark_block_boundary();
                    out_shader->code.push_back(ir3::emit_movmsk(r49x, 64u));
                    record_alu_write(r49x, HazardKind::Ss);
                    record_alu_write(r49y, HazardKind::Ss);
                    const size_t after_pc = out_shader->code.size();
                    out_shader->code[br_pc] = ir3::emit_br(0u, static_cast<int32_t>(after_pc - br_pc), false);
                    jp_insn_indices.push_back(after_pc);
                    out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                    ++cycle;
                    mark_block_boundary();
                    for_each_sched_slot(r49x, [&](size_t s) { pending_hazard[s] = HazardKind::None; });
                    for_each_sched_slot(r49y, [&](size_t s) { pending_hazard[s] = HazardKind::None; });
                    return emit_quad_mask_from_shared(fid, r49x, r49y);
                };

                auto copy_u32_qdst = [&](ir3::Reg r) {
                    if (r.encoded_id() == dst_p->reg.encoded_id() && r.is_half() == dst_p->reg.is_half()) return;
                    const ir3::SyncFlags s = prepare_reads({r}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(
                        dst_p->reg, dst_u_dt, r, ir3::DataType::U32, s));
                    record_alu_write(dst_p->reg);
                };

                switch (qop) {
                    case QuadSubOp::Broadcast:
                    case QuadSubOp::Shuffle: {
                        if (!need_ops(2u)) break;
                        const ir3::Reg val = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                        const ir3::Reg lane = coerce_reg_width(ensure_gpr(ins.operands[1], ValueType::U32), ValueType::U32);
                        emit_qshfl(0u, dst_p->reg, val, lane, val_dt);
                        break;
                    }
                    case QuadSubOp::ShuffleXor: {
                        if (!need_ops(2u)) break;
                        const ir3::Reg val = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                        uint32_t km = 0u;
                        if (try_const_u32_imm(ins.operands[1], &km)) {
                            const uint32_t m = km & 3u;
                            if (m == 0u) {
                                const ir3::SyncFlags s = prepare_reads({val}, 3u);
                                out_shader->code.push_back(ir3::emit_mov_gpr(dst_p->reg, val_dt, val, val_dt, s));
                                record_alu_write(dst_p->reg);
                            } else {
                                emit_qshfl(static_cast<uint8_t>(m), dst_p->reg, val, ir3::Reg{}, val_dt);
                            }
                        } else {
                            const ir3::Reg fid = emit_get_fid();
                            const ir3::Reg mask_r = coerce_reg_width(ensure_gpr(ins.operands[1], ValueType::U32), ValueType::U32);
                            const ir3::Reg ql = alloc_temp_scalar(false);
                            const ir3::SyncFlags s0 = prepare_reads({fid, mask_r}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::XorB, ql, ir3::MultiSrc::from_gpr(fid),
                                ir3::MultiSrc::from_gpr(mask_r), true, false, ir3::Cond::Lt, s0));
                            record_alu_write(ql);
                            const ir3::SyncFlags s1 = prepare_reads({ql}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, ql, ir3::MultiSrc::from_gpr(ql),
                                ir3::MultiSrc::from_imm11(3), true, false, ir3::Cond::Lt, s1));
                            record_alu_write(ql);
                            emit_qshfl(0u, dst_p->reg, val, ql, val_dt);
                        }
                        break;
                    }
                    case QuadSubOp::ShuffleUp:
                    case QuadSubOp::ShuffleDown:
                    case QuadSubOp::ShuffleRotateUp:
                    case QuadSubOp::ShuffleRotateDown:
                    case QuadSubOp::ShuffleFillUp:
                    case QuadSubOp::ShuffleFillDown: {
                        if (!need_ops(2u)) break;
                        const bool is_fill = (qop == QuadSubOp::ShuffleFillUp || qop == QuadSubOp::ShuffleFillDown);
                        const bool has_fill_op = is_fill && (ins.operands.size() >= 3u);
                        const bool is_up = (qop == QuadSubOp::ShuffleUp || qop == QuadSubOp::ShuffleRotateUp ||
                                            qop == QuadSubOp::ShuffleFillUp);
                        const bool is_rot = (qop == QuadSubOp::ShuffleRotateUp || qop == QuadSubOp::ShuffleRotateDown);
                        const ir3::Reg val = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                        const ir3::Reg delta = coerce_reg_width(
                            ensure_gpr(ins.operands[has_fill_op ? 2u : 1u], ValueType::U32), ValueType::U32);
                        const ir3::Reg fid = emit_get_fid();
                        const ir3::Reg ql = alloc_temp_scalar(false);
                        const ir3::Reg target = alloc_temp_scalar(false);
                        const ir3::SyncFlags s0 = prepare_reads({fid}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AndB, ql, ir3::MultiSrc::from_gpr(fid),
                            ir3::MultiSrc::from_imm11(3), true, false, ir3::Cond::Lt, s0));
                        record_alu_write(ql);
                        const ir3::SyncFlags s1 = prepare_reads({ql, delta}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            is_up ? ir3::Cat2Op::SubU : ir3::Cat2Op::AddU, target,
                            ir3::MultiSrc::from_gpr(ql), ir3::MultiSrc::from_gpr(delta),
                            true, false, ir3::Cond::Lt, s1));
                        record_alu_write(target);
                        if (is_rot) {
                            const ir3::SyncFlags s2 = prepare_reads({target}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, target, ir3::MultiSrc::from_gpr(target),
                                ir3::MultiSrc::from_imm11(3), true, false, ir3::Cond::Lt, s2));
                            record_alu_write(target);
                            emit_qshfl(0u, dst_p->reg, val, target, val_dt);
                        } else {
                            const ir3::Reg in_range = alloc_temp_scalar(false);
                            const ir3::SyncFlags s2 = prepare_reads({ql, delta, target}, 3u);
                            if (is_up) {
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::CmpsU, in_range, ir3::MultiSrc::from_gpr(ql),
                                    ir3::MultiSrc::from_gpr(delta), true, false, ir3::Cond::Ge, s2));
                            } else {
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::CmpsU, in_range, ir3::MultiSrc::from_gpr(target),
                                    ir3::MultiSrc::from_imm11(4), true, false, ir3::Cond::Lt, s2));
                            }
                            record_alu_write(in_range);
                            const ir3::Reg wrap_l = alloc_temp_scalar(false);
                            const ir3::SyncFlags s3 = prepare_reads({target, in_range, ql}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, wrap_l, ir3::MultiSrc::from_gpr(target),
                                ir3::MultiSrc::from_imm11(3), true, false, ir3::Cond::Lt, s3));
                            record_alu_write(wrap_l);
                            if (has_fill_op) {
                                const ir3::Reg fill_v = coerce_reg_width(ensure_gpr(ins.operands[1], ins.type), ins.type);
                                const ir3::Reg v_main = alloc_temp_scalar(dst_h);
                                const ir3::Reg v_fill = alloc_temp_scalar(dst_h);
                                emit_qshfl(0u, v_main, val, wrap_l, val_dt);
                                emit_qshfl(0u, v_fill, fill_v, wrap_l, val_dt);
                                const ir3::Reg cond_w = dst_h ? coerce_reg_width(in_range, ValueType::U16) : in_range;
                                const ir3::SyncFlags s4 = prepare_reads({v_main, cond_w, v_fill}, 3u);
                                out_shader->code.push_back(ir3::emit_cat3(
                                    sel_val_op, dst_p->reg, v_main, cond_w, v_fill, false, s4));
                                record_alu_write(dst_p->reg);
                            } else {
                                const ir3::Reg clamped = alloc_temp_scalar(false);
                                const ir3::SyncFlags s4 = prepare_reads({wrap_l, in_range, ql}, 3u);
                                out_shader->code.push_back(ir3::emit_cat3(
                                    ir3::Cat3Op::SelB32, clamped, wrap_l, in_range, ql, false, s4));
                                record_alu_write(clamped);
                                emit_qshfl(0u, dst_p->reg, val, clamped, val_dt);
                            }
                        }
                        break;
                    }
                    case QuadSubOp::BroadcastFirst: {
                        if (!need_ops(1u)) break;
                        const ir3::Reg val = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                        const ir3::Reg fid = emit_get_fid();
                        const ir3::Reg qact = emit_quad_active_mask(fid);
                        const ir3::Reg rev = alloc_temp_scalar(false);
                        const ir3::Reg first = alloc_temp_scalar(false);
                        const ir3::SyncFlags s0 = prepare_reads({qact}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::BfrevB, rev, ir3::MultiSrc::from_gpr(qact),
                            ir3::MultiSrc::from_gpr(qact), true, false, ir3::Cond::Lt, s0));
                        record_alu_write(rev);
                        const ir3::SyncFlags s1 = prepare_reads({rev}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::ClzB, first, ir3::MultiSrc::from_gpr(rev),
                            ir3::MultiSrc::from_gpr(rev), true, false, ir3::Cond::Lt, s1));
                        record_alu_write(first);
                        emit_qshfl(0u, dst_p->reg, val, first, val_dt);
                        break;
                    }
                    case QuadSubOp::Sum:
                    case QuadSubOp::Product:
                    case QuadSubOp::Min:
                    case QuadSubOp::Max:
                    case QuadSubOp::BitAnd:
                    case QuadSubOp::BitOr:
                    case QuadSubOp::BitXor: {
                        if (!need_ops(1u)) break;
                        const uint8_t rkind = static_cast<uint8_t>(
                            static_cast<uint8_t>(qop) - static_cast<uint8_t>(QuadSubOp::Sum));
                        const ir3::Reg val = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                        // Capture 4-bit quad active mask via movmsk.w64 r49.xy and read all 3 peer lanes
                        // directly from `val` (horiz/vert/diag), substituting the identity element for any
                        // inactive peer so arbitrary divergent quad masks (e.g. {0, 3}) reduce accurately.
                        const ir3::Reg fid = emit_get_fid();
                        const ir3::Reg qact = emit_quad_active_mask(fid);
                        const ir3::Reg ql = alloc_temp_scalar(false);
                        const ir3::SyncFlags s_ql = prepare_reads({fid}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AndB, ql, ir3::MultiSrc::from_gpr(fid),
                            ir3::MultiSrc::from_imm11(3), true, false, ir3::Cond::Lt, s_ql));
                        record_alu_write(ql);
                        const ir3::Reg id_r = alloc_temp_scalar(dst_h);
                        out_shader->code.push_back(ir3::emit_mov_imm(
                            id_r, dst_u_dt, wave_reduce_identity_bits(ins.type, rkind, dst_h)));
                        record_alu_write(id_r);
                        const ir3::Reg acc = alloc_temp_scalar(dst_h);
                        const ir3::SyncFlags sm0 = prepare_reads({val}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(acc, dst_u_dt, val, dst_u_dt, sm0));
                        record_alu_write(acc);
                        const ir3::Reg p_lane = alloc_temp_scalar(false);
                        const ir3::Reg p_act = alloc_temp_scalar(false);
                        const ir3::Reg sh_v = alloc_temp_scalar(dst_h);
                        const ir3::Reg mv_v = alloc_temp_scalar(dst_h);
                        for (uint8_t var : {1u, 2u, 3u}) {
                            emit_qshfl(var, sh_v, val, ir3::Reg{}, val_dt);
                            const ir3::SyncFlags sx = prepare_reads({ql}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::XorB, p_lane, ir3::MultiSrc::from_gpr(ql),
                                ir3::MultiSrc::from_imm11(static_cast<int32_t>(var)), true, false,
                                ir3::Cond::Lt, sx));
                            record_alu_write(p_lane);
                            const ir3::SyncFlags ss = prepare_reads({qact, p_lane}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShrB, p_act, ir3::MultiSrc::from_gpr(qact),
                                ir3::MultiSrc::from_gpr(p_lane), true, false, ir3::Cond::Lt, ss));
                            record_alu_write(p_act);
                            const ir3::SyncFlags sa = prepare_reads({p_act}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, p_act, ir3::MultiSrc::from_gpr(p_act),
                                ir3::MultiSrc::from_imm11(1), true, false, ir3::Cond::Lt, sa));
                            record_alu_write(p_act);
                            const ir3::Reg cond_w = dst_h ? coerce_reg_width(p_act, ValueType::U16) : p_act;
                            const ir3::SyncFlags sl = prepare_reads({sh_v, cond_w, id_r}, 3u);
                            out_shader->code.push_back(ir3::emit_cat3(
                                sel_val_op, mv_v, sh_v, cond_w, id_r, false, sl));
                            record_alu_write(mv_v);
                            const ir3::Reg out_r = (var == 3u) ? dst_p->reg : acc;
                            emit_wave_reduce_binop(out_r, acc, mv_v, ins.type, rkind);
                        }
                        break;
                    }
                    case QuadSubOp::ActiveMask: {
                        const ir3::Reg fid = emit_get_fid();
                        const ir3::Reg qact = emit_quad_active_mask(fid);
                        copy_u32_qdst(qact);
                        break;
                    }
                    case QuadSubOp::Ballot: {
                        if (!need_ops(1u)) break;
                        const ValueType pty = val_types.count(ins.operands[0]) ? val_types.at(ins.operands[0]) : ValueType::U32;
                        const ir3::Reg pred = ensure_gpr(ins.operands[0], pty);
                        const ir3::Reg fid = emit_get_fid();
                        const ir3::Reg qb = emit_quad_ballot_mask(fid, pred);
                        copy_u32_qdst(qb);
                        break;
                    }
                    case QuadSubOp::All:
                    case QuadSubOp::Any: {
                        if (!need_ops(1u)) break;
                        const ValueType pty = val_types.count(ins.operands[0]) ? val_types.at(ins.operands[0]) : ValueType::U32;
                        const ir3::Reg pred = ensure_gpr(ins.operands[0], pty);
                        const ir3::Reg fid = emit_get_fid();
                        const ir3::Reg qb = emit_quad_ballot_mask(fid, pred);
                        const ir3::Reg out_u = dst_h ? alloc_temp_scalar(false) : dst_p->reg;
                        if (qop == QuadSubOp::Any) {
                            const ir3::SyncFlags s0 = prepare_reads({qb}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::CmpsU, out_u, ir3::MultiSrc::from_gpr(qb),
                                ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Ne, s0));
                            record_alu_write(out_u);
                        } else {
                            const ir3::Reg qact = emit_quad_active_mask(fid);
                            const ir3::SyncFlags s0 = prepare_reads({qb, qact}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::CmpsU, out_u, ir3::MultiSrc::from_gpr(qb),
                                ir3::MultiSrc::from_gpr(qact), true, false, ir3::Cond::Eq, s0));
                            record_alu_write(out_u);
                        }
                        if (dst_h) copy_u32_qdst(out_u);
                        ++out_shader->stats.int_ops;
                        break;
                    }
                    case QuadSubOp::IsFirst: {
                        const ir3::Reg fid = emit_get_fid();
                        const ir3::Reg qact = emit_quad_active_mask(fid);
                        const ir3::Reg ql = alloc_temp_scalar(false);
                        const ir3::Reg one = alloc_temp_scalar(false);
                        const ir3::Reg below = alloc_temp_scalar(false);
                        out_shader->code.push_back(ir3::emit_mov_imm(one, ir3::DataType::U32, 1u));
                        record_alu_write(one);
                        const ir3::SyncFlags s0 = prepare_reads({fid}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AndB, ql, ir3::MultiSrc::from_gpr(fid),
                            ir3::MultiSrc::from_imm11(3), true, false, ir3::Cond::Lt, s0));
                        record_alu_write(ql);
                        const ir3::SyncFlags s1 = prepare_reads({one, ql}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::ShlB, below, ir3::MultiSrc::from_gpr(one),
                            ir3::MultiSrc::from_gpr(ql), true, false, ir3::Cond::Lt, s1));
                        record_alu_write(below);
                        const ir3::SyncFlags s2 = prepare_reads({below}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::SubU, below, ir3::MultiSrc::from_gpr(below),
                            ir3::MultiSrc::from_imm11(1), true, false, ir3::Cond::Lt, s2));
                        record_alu_write(below);
                        const ir3::SyncFlags s3 = prepare_reads({qact, below}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AndB, below, ir3::MultiSrc::from_gpr(qact),
                            ir3::MultiSrc::from_gpr(below), true, false, ir3::Cond::Lt, s3));
                        record_alu_write(below);
                        const ir3::Reg out_u = dst_h ? alloc_temp_scalar(false) : dst_p->reg;
                        const ir3::SyncFlags s4 = prepare_reads({below}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::CmpsU, out_u, ir3::MultiSrc::from_gpr(below),
                            ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Eq, s4));
                        record_alu_write(out_u);
                        if (dst_h) copy_u32_qdst(out_u);
                        out_shader->stats.int_ops += 5u;
                        break;
                    }
                    case QuadSubOp::PrefixExclSum:
                    case QuadSubOp::PrefixInclSum:
                    case QuadSubOp::PrefixExclProd:
                    case QuadSubOp::PrefixInclProd: {
                        if (!need_ops(1u)) break;
                        const bool is_prod = (qop == QuadSubOp::PrefixExclProd || qop == QuadSubOp::PrefixInclProd);
                        const bool is_excl = (qop == QuadSubOp::PrefixExclSum || qop == QuadSubOp::PrefixExclProd);
                        const uint8_t rkind = is_prod ? 1u : 0u;
                        const ir3::Reg val = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                        const ir3::Reg fid = emit_get_fid();
                        const ir3::Reg qact = emit_quad_active_mask(fid);
                        const ir3::Reg ql = alloc_temp_scalar(false);
                        const ir3::SyncFlags s0 = prepare_reads({fid}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AndB, ql, ir3::MultiSrc::from_gpr(fid),
                            ir3::MultiSrc::from_imm11(3), true, false, ir3::Cond::Lt, s0));
                        record_alu_write(ql);
                        const ir3::Reg id_r = alloc_temp_scalar(dst_h);
                        out_shader->code.push_back(ir3::emit_mov_imm(
                            id_r, dst_u_dt, wave_reduce_identity_bits(ins.type, rkind, dst_h)));
                        record_alu_write(id_r);
                        const ir3::Reg acc = alloc_temp_scalar(dst_h);
                        if (is_excl) {
                            const ir3::SyncFlags si = prepare_reads({id_r}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(acc, dst_u_dt, id_r, dst_u_dt, si));
                        } else {
                            const ir3::SyncFlags sm0 = prepare_reads({val}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(acc, dst_u_dt, val, dst_u_dt, sm0));
                        }
                        record_alu_write(acc);
                        const ir3::Reg sl = alloc_temp_scalar(false);
                        const ir3::Reg ok32 = alloc_temp_scalar(false);
                        const ir3::Reg p_act = alloc_temp_scalar(false);
                        const ir3::Reg tmp = alloc_temp_scalar(dst_h);
                        const ir3::Reg mv_v = alloc_temp_scalar(dst_h);
                        // Read each lower peer directly from `val` (never stale inactive `acc`),
                        // substituting `id_r` whenever OOB (`ql < d`) or partner inactive in `qact`.
                        for (uint32_t d : {1u, 2u, 3u}) {
                            const ir3::SyncFlags sd = prepare_reads({ql}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::CmpsU, ok32, ir3::MultiSrc::from_gpr(ql),
                                ir3::MultiSrc::from_imm11(static_cast<int32_t>(d)), true, false,
                                ir3::Cond::Ge, sd));
                            record_alu_write(ok32);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::SubU, sl, ir3::MultiSrc::from_gpr(ql),
                                ir3::MultiSrc::from_imm11(static_cast<int32_t>(d)), true));
                            record_alu_write(sl);
                            const ir3::SyncFlags s_and = prepare_reads({sl}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, sl, ir3::MultiSrc::from_gpr(sl),
                                ir3::MultiSrc::from_imm11(3), true, false, ir3::Cond::Lt, s_and));
                            record_alu_write(sl);
                            emit_qshfl(0u, tmp, val, sl, val_dt);
                            const ir3::SyncFlags s_sh = prepare_reads({qact, sl}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShrB, p_act, ir3::MultiSrc::from_gpr(qact),
                                ir3::MultiSrc::from_gpr(sl), true, false, ir3::Cond::Lt, s_sh));
                            record_alu_write(p_act);
                            const ir3::SyncFlags s_b = prepare_reads({p_act, ok32}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, p_act, ir3::MultiSrc::from_gpr(p_act),
                                ir3::MultiSrc::from_gpr(ok32), true, false, ir3::Cond::Lt, s_b));
                            record_alu_write(p_act);
                            const ir3::Reg cond_w = dst_h ? coerce_reg_width(p_act, ValueType::U16) : p_act;
                            const ir3::SyncFlags s_sel = prepare_reads({tmp, cond_w, id_r}, 3u);
                            out_shader->code.push_back(ir3::emit_cat3(
                                sel_val_op, mv_v, tmp, cond_w, id_r, false, s_sel));
                            record_alu_write(mv_v);
                            const ir3::Reg out_r = (d == 3u) ? dst_p->reg : acc;
                            emit_wave_reduce_binop(out_r, acc, mv_v, ins.type, rkind);
                        }
                        break;
                    }
                }
                break;
            }

            case Op::SimdOp: {
                // Adreno A750 THREAD64 (64-fiber wave) = two independent 32-lane Metal simdgroups:
                // half 0 = fibers 0..31, half 1 = fibers 32..63. Shared scratch uses r49.xy (never r48.xyz WGID!).
                out_shader->uses_simd_ops = true;
                out_shader->uses_shared_regs = true;
                const SimdSubOp sop = static_cast<SimdSubOp>(ins.subop);
                if (sop == SimdSubOp::Barrier) {
                    out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.sy = true, .ss = true}));
                    ++cycle;
                    break;
                }
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                const bool dst_h = dst_p->reg.is_half();
                const ir3::DataType shfl_dt = dst_h ? ir3::DataType::U16 : ir3::DataType::U32;
                const ir3::DataType dst_u_dt = dst_h ? ir3::DataType::U16 : ir3::DataType::U32;
                const ir3::Cat3Op sel_val_op = dst_h ? ir3::Cat3Op::SelB16 : ir3::Cat3Op::SelB32;
                const ir3::Reg r49x = ir3::make_shared_reg(1u, 0u);
                const ir3::Reg r49y = ir3::make_shared_reg(1u, 1u);

                auto prepare_shfl_reads = [&](const std::vector<ir3::Reg>& srcs,
                                              bool has_dyn_src2,
                                              ir3::Reg dyn_src2) -> ir3::SyncFlags {
                    bool src2_recent = false;
                    if (has_dyn_src2) {
                        for_each_sched_slot(dyn_src2, [&](size_t s) {
                            if (pending_hazard[s] == HazardKind::Ss ||
                                (last_write_cycle[s] != 0u && (cycle - last_write_cycle[s]) < 6u)) {
                                src2_recent = true;
                            }
                        });
                    }
                    bool had_ss_hazard = false;
                    for (const ir3::Reg r : srcs) {
                        for_each_sched_slot(r, [&](size_t s) {
                            if (pending_hazard[s] == HazardKind::Ss) had_ss_hazard = true;
                        });
                    }
                    const ir3::SyncFlags s_sh = prepare_cat56_reads(srcs);
                    if (src2_recent && !had_ss_hazard) {
                        out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                        ++cycle;
                    }
                    return s_sh;
                };

                auto emit_shfl_safe = [&](uint8_t mode, ir3::Reg out_r, ir3::Reg src1,
                                          uint8_t src2_imm_or_reg, bool is_imm, ir3::Reg src2_gpr) {
                    if (shfl_dt == ir3::DataType::U16 && !is_imm) {
                        // Adreno A750 Cat6 `shfl` has a single DataType field covering dst, src1,
                        // and register src2: `shfl.*.u16` interprets register src2 in the half
                        // register file (`hr*`) instead of full `r*`! Widen dynamic-delta U16
                        // shuffles cleanly to 32-bit `shfl.*.u32` via cov.u16u32 / cov.u32u16.
                        const ir3::Reg s1_u32 = alloc_temp_scalar(false);
                        const ir3::Reg d_u32 = alloc_temp_scalar(false);
                        const ir3::SyncFlags s_w = prepare_reads({src1}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(
                            s1_u32, ir3::DataType::U32, src1, ir3::DataType::U16, s_w));
                        record_alu_write(s1_u32);
                        const ir3::SyncFlags s_sh =
                            prepare_shfl_reads({s1_u32, src2_gpr}, true, src2_gpr);
                        out_shader->code.push_back(ir3::emit_shfl(
                            mode, d_u32, s1_u32, src2_gpr.encoded_id(), false,
                            ir3::DataType::U32, s_sh));
                        record_alu_write(d_u32, HazardKind::Ss);
                        ++out_shader->stats.int_ops;
                        const ir3::SyncFlags s_n = prepare_reads({d_u32}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(
                            out_r, ir3::DataType::U16, d_u32, ir3::DataType::U32, s_n));
                        record_alu_write(out_r);
                        return;
                    }
                    RegMask avoid = mask_for_reg(src1);
                    if (!is_imm) avoid.or_with(mask_for_reg(src2_gpr));
                    const bool need_tmp = mask_for_reg(out_r).intersects(avoid);
                    const ir3::Reg sd = need_tmp ? alloc_temp_scalar(out_r.is_half()) : out_r;
                    std::vector<ir3::Reg> srcs = {src1};
                    if (!is_imm) srcs.push_back(src2_gpr);
                    const ir3::SyncFlags s_sh = prepare_shfl_reads(srcs, !is_imm, src2_gpr);
                    out_shader->code.push_back(ir3::emit_shfl(
                        mode, sd, src1, is_imm ? src2_imm_or_reg : src2_gpr.encoded_id(),
                        is_imm, shfl_dt, s_sh));
                    record_alu_write(sd, HazardKind::Ss);
                    ++out_shader->stats.int_ops;
                    if (need_tmp) {
                        const ir3::SyncFlags sm = prepare_reads({sd}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(out_r, shfl_dt, sd, shfl_dt, sm));
                        record_alu_write(out_r);
                    }
                };

                auto emit_fid_lane_half = [&](ir3::Reg* out_lane, ir3::Reg* out_half) -> ir3::Reg {
                    if (out_lane && !out_half && has_hoisted_simd_lane) {
                        *out_lane = hoisted_simd_lane_reg;
                        return hoisted_simd_lane_reg;
                    }
                    const ir3::Reg fid = alloc_temp_scalar(false);
                    out_shader->code.push_back(ir3::emit_getfiberid(fid, ir3::DataType::U32));
                    record_alu_write(fid, HazardKind::Ss);
                    const ir3::SyncFlags s0 = prepare_reads({fid}, 3u);
                    if (out_lane) {
                        if (has_hoisted_simd_lane) {
                            *out_lane = hoisted_simd_lane_reg;
                        } else {
                            *out_lane = alloc_temp_scalar(false);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, *out_lane, ir3::MultiSrc::from_gpr(fid),
                                ir3::MultiSrc::from_imm11(31), true, false, ir3::Cond::Lt, s0));
                            record_alu_write(*out_lane);
                        }
                    }
                    if (out_half) {
                        *out_half = alloc_temp_scalar(false);
                        const ir3::SyncFlags sh = (out_lane && !has_hoisted_simd_lane) ? ir3::SyncFlags{} : s0;
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::ShrB, *out_half, ir3::MultiSrc::from_gpr(fid),
                            ir3::MultiSrc::from_imm11(5), true, false, ir3::Cond::Lt, sh));
                        record_alu_write(*out_half);
                    }
                    return fid;
                };

                auto emit_simd_active_mask = [&](ir3::Reg half_r) -> ir3::Reg {
                    out_shader->code.push_back(ir3::emit_movmsk(r49x, 64u));
                    record_alu_write(r49x, HazardKind::Ss);
                    record_alu_write(r49y, HazardKind::Ss);
                    const ir3::Reg mlo = alloc_temp_scalar(false);
                    const ir3::Reg mhi = alloc_temp_scalar(false);
                    const ir3::Reg wm = alloc_temp_scalar(false);
                    const ir3::SyncFlags s0 = prepare_reads({r49x, r49y}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(mlo, ir3::DataType::U32, r49x, ir3::DataType::U32, s0));
                    record_alu_write(mlo);
                    out_shader->code.push_back(ir3::emit_mov_gpr(mhi, ir3::DataType::U32, r49y, ir3::DataType::U32));
                    record_alu_write(mhi);
                    const ir3::SyncFlags s1 = prepare_reads({mhi, half_r, mlo}, 3u);
                    out_shader->code.push_back(ir3::emit_cat3(
                        ir3::Cat3Op::SelB32, wm, mhi, half_r, mlo, false, s1));
                    record_alu_write(wm);
                    return wm;
                };

                auto emit_simd_ballot_mask = [&](ir3::Reg half_r, ir3::Reg pred_r) -> ir3::Reg {
                    out_shader->code.push_back(ir3::emit_mov_imm(r49x, ir3::DataType::U32, 0u));
                    record_alu_write(r49x, HazardKind::Ss);
                    out_shader->code.push_back(ir3::emit_mov_imm(r49y, ir3::DataType::U32, 0u));
                    record_alu_write(r49y, HazardKind::Ss);
                    const ir3::Reg p0x = ir3::make_p0_reg(0u);
                    const ir3::SyncFlags sp = prepare_reads({pred_r, r49x, r49y}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(pred_r),
                        ir3::MultiSrc::from_imm11(0, pred_r.is_half()), !pred_r.is_half(), false,
                        ir3::Cond::Eq, sp));
                    record_alu_write(p0x);
                    (void)prepare_reads({p0x}, 6u);
                    flush_alu_delay_for_branch();
                    const size_t br_pc = out_shader->code.size();
                    out_shader->code.push_back(ir3::emit_br(0u, 0, false));
                    ++cycle;
                    mark_block_boundary();
                    out_shader->code.push_back(ir3::emit_movmsk(r49x, 64u));
                    record_alu_write(r49x, HazardKind::Ss);
                    record_alu_write(r49y, HazardKind::Ss);
                    const size_t after_pc = out_shader->code.size();
                    out_shader->code[br_pc] = ir3::emit_br(0u, static_cast<int32_t>(after_pc - br_pc), false);
                    jp_insn_indices.push_back(after_pc);
                    out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                    ++cycle;
                    mark_block_boundary();
                    for_each_sched_slot(r49x, [&](size_t s) { pending_hazard[s] = HazardKind::None; });
                    for_each_sched_slot(r49y, [&](size_t s) { pending_hazard[s] = HazardKind::None; });
                    const ir3::Reg mlo = alloc_temp_scalar(false);
                    const ir3::Reg mhi = alloc_temp_scalar(false);
                    const ir3::Reg bm = alloc_temp_scalar(false);
                    out_shader->code.push_back(ir3::emit_mov_gpr(mlo, ir3::DataType::U32, r49x, ir3::DataType::U32));
                    record_alu_write(mlo);
                    out_shader->code.push_back(ir3::emit_mov_gpr(mhi, ir3::DataType::U32, r49y, ir3::DataType::U32));
                    record_alu_write(mhi);
                    const ir3::SyncFlags s1 = prepare_reads({mhi, half_r, mlo}, 3u);
                    out_shader->code.push_back(ir3::emit_cat3(
                        ir3::Cat3Op::SelB32, bm, mhi, half_r, mlo, false, s1));
                    record_alu_write(bm);
                    return bm;
                };

                auto copy_u32_sdst = [&](ir3::Reg r) {
                    if (r.encoded_id() == dst_p->reg.encoded_id() && r.is_half() == dst_p->reg.is_half()) return;
                    const ir3::SyncFlags s = prepare_reads({r}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(
                        dst_p->reg, dst_u_dt, r, ir3::DataType::U32, s));
                    record_alu_write(dst_p->reg);
                };

                switch (sop) {
                    case SimdSubOp::Barrier:
                        break;
                    case SimdSubOp::ShuffleXor: {
                        if (!need_ops(2u)) break;
                        const ir3::Reg val = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                        uint32_t km = 0u;
                        if (try_const_u32_imm(ins.operands[1], &km)) {
                            emit_shfl_safe(1u /* xor */, dst_p->reg, val, static_cast<uint8_t>(km & 31u), true, ir3::Reg{});
                        } else {
                            const ir3::Reg mr = coerce_reg_width(ensure_gpr(ins.operands[1], ValueType::U32), ValueType::U32);
                            const ir3::Reg m31 = alloc_temp_scalar(false);
                            const ir3::SyncFlags s0 = prepare_reads({mr}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, m31, ir3::MultiSrc::from_gpr(mr),
                                ir3::MultiSrc::from_imm11(31), true, false, ir3::Cond::Lt, s0));
                            record_alu_write(m31);
                            emit_shfl_safe(1u /* xor */, dst_p->reg, val, 0u, false, m31);
                        }
                        break;
                    }
                    case SimdSubOp::ShuffleUp:
                    case SimdSubOp::ShuffleDown:
                    case SimdSubOp::ShuffleFillUp:
                    case SimdSubOp::ShuffleFillDown: {
                        if (!need_ops(2u)) break;
                        const bool is_up = (sop == SimdSubOp::ShuffleUp || sop == SimdSubOp::ShuffleFillUp);
                        const bool is_fill = (sop == SimdSubOp::ShuffleFillUp || sop == SimdSubOp::ShuffleFillDown);
                        const bool has_fill_op = is_fill && (ins.operands.size() >= 3u);
                        const size_t d_op_pos = has_fill_op ? 2u : 1u;
                        const uint32_t d_op_id = ins.operands[d_op_pos];
                        uint32_t kd = 0u;
                        const bool is_k = try_const_u32_imm(d_op_id, &kd);

                        // Opt 4A (V35.7): Batch 2..4 consecutive channels sharing identical
                        // (subop, dst_h, has_fill_op, delta) to share lane/ok32/comp_r/cond_w
                        // control ALU once and issue all shfl back-to-back with a single (ss)!
                        std::array<const Inst*, 4> b_ins{};
                        std::array<ir3::Reg, 4> b_dst{};
                        std::array<uint32_t, 4> b_ids{};
                        uint32_t batch_n = 1u;
                        b_ins[0] = &ins;
                        b_dst[0] = dst_p->reg;
                        b_ids[0] = ins.id;
                        RegMask batch_dst_mask = mask_for_reg(dst_p->reg);
                        auto count_free_scalars = [&](const RegMask& busy, bool half) -> uint32_t {
                            uint32_t cnt = 0u;
                            if (half) {
                                for (uint32_t s = 0u; s < 192u; ++s) {
                                    if (!busy.test_range(s, 1u)) ++cnt;
                                }
                            } else {
                                for (uint32_t f = 0u; f < 192u; ++f) {
                                    if (!busy.test_range(f * 2u, 2u)) ++cnt;
                                }
                            }
                            return cnt;
                        };
                        const RegMask base_busy =
                            inst_live_mask[cur_idx].combined(cur_inst_const_mask).combined(cur_inst_temp_mask);
                        const uint32_t free_w = count_free_scalars(base_busy.combined(batch_dst_mask), dst_h);
                        const uint32_t free_full =
                            (!is_k && dst_h) ? count_free_scalars(base_busy.combined(batch_dst_mask), false) : 192u;
                        const uint32_t per_ch_temps = has_fill_op ? 2u : 1u;
                        for (uint32_t b = 1u; b < 4u && (idx + b) < fn.insts.size(); ++b) {
                            if (inst_to_bb[idx + b] != cur_bb_idx) break;
                            const Inst& cand = fn.insts[idx + b];
                            if (cand.dead || cand.op != Op::SimdOp ||
                                static_cast<SimdSubOp>(cand.subop) != sop) {
                                break;
                            }
                            const bool cand_fill = is_fill && (cand.operands.size() >= 3u);
                            if (cand_fill != has_fill_op || cand.operands.size() <= d_op_pos) break;
                            const RegAlloc* cdp = get_dst_alloc(cand.id);
                            if (!cdp || cdp->reg.is_half() != dst_h) break;
                            bool same_d = (cand.operands[d_op_pos] == d_op_id);
                            if (!same_d && is_k) {
                                uint32_t ckd = 0u;
                                if (try_const_u32_imm(cand.operands[d_op_pos], &ckd) &&
                                    (ckd & 31u) == (kd & 31u)) {
                                    same_d = true;
                                }
                            }
                            if (!same_d) break;
                            bool dep = false;
                            for (uint32_t op_id : cand.operands) {
                                for (uint32_t a = 0u; a < batch_n; ++a) {
                                    if (op_id == b_ids[a]) dep = true;
                                }
                            }
                            if (dep) break;
                            const RegMask cdm = mask_for_reg(cdp->reg);
                            if (batch_dst_mask.intersects(cdm)) break;
                            if (free_w < (batch_n + 1u) * per_ch_temps + 8u) break;
                            if (!is_k && dst_h && free_full < (batch_n + 1u) * 2u + 8u) break;
                            b_ins[batch_n] = &cand;
                            b_dst[batch_n] = cdp->reg;
                            b_ids[batch_n] = cand.id;
                            batch_dst_mask.or_with(cdm);
                            ++batch_n;
                        }
                        if (batch_n > 1u) {
                            cur_inst_temp_mask.or_with(batch_dst_mask);
                        }

                        std::array<ir3::Reg, 4> vals{};
                        std::array<ir3::Reg, 4> fills{};
                        std::array<ir3::Reg, 4> sh_res{};
                        std::array<ir3::Reg, 4> fallback_v{};
                        for (uint32_t b = 0u; b < batch_n; ++b) {
                            vals[b] = coerce_reg_width(
                                ensure_gpr(b_ins[b]->operands[0], b_ins[b]->type), b_ins[b]->type);
                            if (has_fill_op) {
                                fills[b] = coerce_reg_width(
                                    ensure_gpr(b_ins[b]->operands[1], b_ins[b]->type), b_ins[b]->type);
                            }
                        }

                        ir3::Reg lane_r{};
                        (void)emit_fid_lane_half(&lane_r, nullptr);
                        const ir3::Reg ok32 = alloc_temp_scalar(false);
                        ir3::Reg d31{};
                        ir3::Reg comp_r{};
                        if (is_k) {
                            const uint8_t d = static_cast<uint8_t>(kd & 31u);
                            const uint8_t comp_d = static_cast<uint8_t>((32u - d) & 31u);
                            const ir3::SyncFlags s0 = prepare_reads({lane_r}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::CmpsU, ok32, ir3::MultiSrc::from_gpr(lane_r),
                                ir3::MultiSrc::from_imm11(static_cast<int32_t>(is_up ? d : (32u - d))),
                                true, false, is_up ? ir3::Cond::Ge : ir3::Cond::Lt, s0));
                            record_alu_write(ok32);
                            const ir3::Reg cond_w = dst_h ? coerce_reg_width(ok32, ValueType::U16) : ok32;
                            for (uint32_t b = 0u; b < batch_n; ++b) {
                                sh_res[b] = alloc_temp_scalar(dst_h);
                                emit_shfl_safe(is_up ? 2u : 3u, sh_res[b], vals[b], d, true, ir3::Reg{});
                            }
                            if (has_fill_op) {
                                for (uint32_t b = 0u; b < batch_n; ++b) {
                                    fallback_v[b] = alloc_temp_scalar(dst_h);
                                    emit_shfl_safe(is_up ? 3u : 2u, fallback_v[b], fills[b], comp_d, true, ir3::Reg{});
                                }
                            } else {
                                for (uint32_t b = 0u; b < batch_n; ++b) fallback_v[b] = vals[b];
                            }
                            for (uint32_t b = 0u; b < batch_n; ++b) {
                                const ir3::SyncFlags s_sel = prepare_reads({sh_res[b], cond_w, fallback_v[b]}, 3u);
                                out_shader->code.push_back(ir3::emit_cat3(
                                    sel_val_op, b_dst[b], sh_res[b], cond_w, fallback_v[b], false, s_sel));
                                record_alu_write(b_dst[b]);
                            }
                        } else {
                            const ir3::Reg dr = coerce_reg_width(ensure_gpr(d_op_id, ValueType::U32), ValueType::U32);
                            d31 = alloc_temp_scalar(false);
                            const ir3::SyncFlags s0 = prepare_reads({dr}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, d31, ir3::MultiSrc::from_gpr(dr),
                                ir3::MultiSrc::from_imm11(31), true, false, ir3::Cond::Lt, s0));
                            record_alu_write(d31);
                            if (has_fill_op) {
                                comp_r = alloc_temp_scalar(false);
                                const ir3::SyncFlags sc0 = prepare_reads({d31}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::SubU, comp_r, ir3::MultiSrc::from_imm11(32),
                                    ir3::MultiSrc::from_gpr(d31), true, false, ir3::Cond::Lt, sc0));
                                record_alu_write(comp_r);
                                const ir3::SyncFlags sc1 = prepare_reads({comp_r}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::AndB, comp_r, ir3::MultiSrc::from_gpr(comp_r),
                                    ir3::MultiSrc::from_imm11(31), true, false, ir3::Cond::Lt, sc1));
                                record_alu_write(comp_r);
                            }
                            if (is_up) {
                                const ir3::SyncFlags s1 = prepare_reads({lane_r, d31}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::CmpsU, ok32, ir3::MultiSrc::from_gpr(lane_r),
                                    ir3::MultiSrc::from_gpr(d31), true, false, ir3::Cond::Ge, s1));
                                record_alu_write(ok32);
                            } else {
                                const ir3::Reg sum_l = alloc_temp_scalar(false);
                                const ir3::SyncFlags s1 = prepare_reads({lane_r, d31}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::AddU, sum_l, ir3::MultiSrc::from_gpr(lane_r),
                                    ir3::MultiSrc::from_gpr(d31), true, false, ir3::Cond::Lt, s1));
                                record_alu_write(sum_l);
                                const ir3::SyncFlags s2 = prepare_reads({sum_l}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::CmpsU, ok32, ir3::MultiSrc::from_gpr(sum_l),
                                    ir3::MultiSrc::from_imm11(32), true, false, ir3::Cond::Lt, s2));
                                record_alu_write(ok32);
                            }
                            const ir3::Reg cond_w = dst_h ? coerce_reg_width(ok32, ValueType::U16) : ok32;
                            if (dst_h && batch_n > 1u) {
                                // Batched dynamic-delta U16 -> U32 shuffle: widen all batch_n
                                // channels upfront, issue shfl.*.u32 back-to-back, and narrow with
                                // a single (ss) barrier, reusing the same 2*batch_n full temps for
                                // both main and fill phases to stay well inside FD750 occupancy.
                                std::array<ir3::Reg, 4> w_in{};
                                std::array<ir3::Reg, 4> w_out{};
                                for (uint32_t b = 0u; b < batch_n; ++b) {
                                    w_in[b] = alloc_temp_scalar(false);
                                    w_out[b] = alloc_temp_scalar(false);
                                }
                                auto run_u16_dyn_batch = [&](uint8_t mode,
                                                             const std::array<ir3::Reg, 4>& src_h,
                                                             ir3::Reg delta_r,
                                                             std::array<ir3::Reg, 4>& dst_h_arr) {
                                    for (uint32_t b = 0u; b < batch_n; ++b) {
                                        const ir3::SyncFlags s_w = prepare_reads({src_h[b]}, 3u);
                                        out_shader->code.push_back(ir3::emit_mov_gpr(
                                            w_in[b], ir3::DataType::U32, src_h[b], ir3::DataType::U16, s_w));
                                        record_alu_write(w_in[b]);
                                    }
                                    for (uint32_t b = 0u; b < batch_n; ++b) {
                                        const ir3::SyncFlags s_sh =
                                            prepare_shfl_reads({w_in[b], delta_r}, (b == 0u), delta_r);
                                        out_shader->code.push_back(ir3::emit_shfl(
                                            mode, w_out[b], w_in[b], delta_r.encoded_id(), false,
                                            ir3::DataType::U32, s_sh));
                                        record_alu_write(w_out[b], HazardKind::Ss);
                                        ++out_shader->stats.int_ops;
                                    }
                                    for (uint32_t b = 0u; b < batch_n; ++b) {
                                        dst_h_arr[b] = alloc_temp_scalar(true);
                                        const ir3::SyncFlags s_n = prepare_reads({w_out[b]}, 3u);
                                        out_shader->code.push_back(ir3::emit_mov_gpr(
                                            dst_h_arr[b], ir3::DataType::U16, w_out[b], ir3::DataType::U32, s_n));
                                        record_alu_write(dst_h_arr[b]);
                                    }
                                };
                                run_u16_dyn_batch(is_up ? 2u : 3u, vals, d31, sh_res);
                                if (has_fill_op) {
                                    run_u16_dyn_batch(is_up ? 3u : 2u, fills, comp_r, fallback_v);
                                } else {
                                    for (uint32_t b = 0u; b < batch_n; ++b) fallback_v[b] = vals[b];
                                }
                            } else {
                                for (uint32_t b = 0u; b < batch_n; ++b) {
                                    sh_res[b] = alloc_temp_scalar(dst_h);
                                    emit_shfl_safe(is_up ? 2u : 3u, sh_res[b], vals[b], 0u, false, d31);
                                }
                                if (has_fill_op) {
                                    for (uint32_t b = 0u; b < batch_n; ++b) {
                                        fallback_v[b] = alloc_temp_scalar(dst_h);
                                        emit_shfl_safe(is_up ? 3u : 2u, fallback_v[b], fills[b], 0u, false, comp_r);
                                    }
                                } else {
                                    for (uint32_t b = 0u; b < batch_n; ++b) fallback_v[b] = vals[b];
                                }
                            }
                            for (uint32_t b = 0u; b < batch_n; ++b) {
                                const ir3::SyncFlags s_sel = prepare_reads({sh_res[b], cond_w, fallback_v[b]}, 3u);
                                out_shader->code.push_back(ir3::emit_cat3(
                                    sel_val_op, b_dst[b], sh_res[b], cond_w, fallback_v[b], false, s_sel));
                                record_alu_write(b_dst[b]);
                            }
                        }
                        if (batch_n > 1u) {
                            idx += static_cast<size_t>(batch_n - 1u);
                        }
                        break;
                    }
                    case SimdSubOp::ShuffleRotateUp:
                    case SimdSubOp::ShuffleRotateDown: {
                        if (!need_ops(2u)) break;
                        const bool is_up = (sop == SimdSubOp::ShuffleRotateUp);
                        const ir3::Reg val = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                        ir3::Reg lane_r{};
                        (void)emit_fid_lane_half(&lane_r, nullptr);
                        const ir3::Reg t_main = alloc_temp_scalar(dst_h);
                        const ir3::Reg t_wrap = alloc_temp_scalar(dst_h);
                        const ir3::Reg ok32 = alloc_temp_scalar(false);
                        uint32_t kd = 0u;
                        if (try_const_u32_imm(ins.operands[1], &kd)) {
                            const uint8_t d = static_cast<uint8_t>(kd & 31u);
                            const uint8_t comp_d = static_cast<uint8_t>((32u - d) & 31u);
                            emit_shfl_safe(is_up ? 2u : 3u, t_main, val, d, true, ir3::Reg{});
                            emit_shfl_safe(is_up ? 3u : 2u, t_wrap, val, comp_d, true, ir3::Reg{});
                            const ir3::SyncFlags s0 = prepare_reads({lane_r}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::CmpsU, ok32, ir3::MultiSrc::from_gpr(lane_r),
                                ir3::MultiSrc::from_imm11(static_cast<int32_t>(is_up ? d : (32u - d))),
                                true, false, is_up ? ir3::Cond::Ge : ir3::Cond::Lt, s0));
                            record_alu_write(ok32);
                        } else {
                            const ir3::Reg dr = coerce_reg_width(ensure_gpr(ins.operands[1], ValueType::U32), ValueType::U32);
                            const ir3::Reg d31 = alloc_temp_scalar(false);
                            const ir3::Reg comp_r = alloc_temp_scalar(false);
                            const ir3::SyncFlags s0 = prepare_reads({dr}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, d31, ir3::MultiSrc::from_gpr(dr),
                                ir3::MultiSrc::from_imm11(31), true, false, ir3::Cond::Lt, s0));
                            record_alu_write(d31);
                            const ir3::SyncFlags s1 = prepare_reads({d31}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::SubU, comp_r, ir3::MultiSrc::from_imm11(32),
                                ir3::MultiSrc::from_gpr(d31), true, false, ir3::Cond::Lt, s1));
                            record_alu_write(comp_r);
                            const ir3::SyncFlags s2 = prepare_reads({comp_r}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, comp_r, ir3::MultiSrc::from_gpr(comp_r),
                                ir3::MultiSrc::from_imm11(31), true, false, ir3::Cond::Lt, s2));
                            record_alu_write(comp_r);
                            emit_shfl_safe(is_up ? 2u : 3u, t_main, val, 0u, false, d31);
                            emit_shfl_safe(is_up ? 3u : 2u, t_wrap, val, 0u, false, comp_r);
                            if (is_up) {
                                const ir3::SyncFlags s3 = prepare_reads({lane_r, d31}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::CmpsU, ok32, ir3::MultiSrc::from_gpr(lane_r),
                                    ir3::MultiSrc::from_gpr(d31), true, false, ir3::Cond::Ge, s3));
                                record_alu_write(ok32);
                            } else {
                                const ir3::Reg sum_l = alloc_temp_scalar(false);
                                const ir3::SyncFlags s3 = prepare_reads({lane_r, d31}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::AddU, sum_l, ir3::MultiSrc::from_gpr(lane_r),
                                    ir3::MultiSrc::from_gpr(d31), true, false, ir3::Cond::Lt, s3));
                                record_alu_write(sum_l);
                                const ir3::SyncFlags s4 = prepare_reads({sum_l}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::CmpsU, ok32, ir3::MultiSrc::from_gpr(sum_l),
                                    ir3::MultiSrc::from_imm11(32), true, false, ir3::Cond::Lt, s4));
                                record_alu_write(ok32);
                            }
                        }
                        const ir3::Reg cond_w = dst_h ? coerce_reg_width(ok32, ValueType::U16) : ok32;
                        const ir3::SyncFlags s_sel = prepare_reads({t_main, cond_w, t_wrap}, 3u);
                        out_shader->code.push_back(ir3::emit_cat3(
                            sel_val_op, dst_p->reg, t_main, cond_w, t_wrap, false, s_sel));
                        record_alu_write(dst_p->reg);
                        break;
                    }
                    case SimdSubOp::Broadcast: {
                        if (!need_ops(2u)) break;
                        const ir3::Reg val = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                        ir3::Reg half_r{};
                        (void)emit_fid_lane_half(nullptr, &half_r);
                        const ir3::Reg v0 = alloc_temp_scalar(dst_h);
                        const ir3::Reg v1 = alloc_temp_scalar(dst_h);
                        const ir3::Reg sh0 = dst_h ? ir3::Reg{ir3::RegFile::Half, 50u, 0u} : r49x;
                        const ir3::Reg sh1 = dst_h ? ir3::Reg{ir3::RegFile::Half, 50u, 1u} : r49y;
                        uint32_t kl = 0u;
                        if (try_const_u32_imm(ins.operands[1], &kl)) {
                            const uint8_t l0 = static_cast<uint8_t>(kl & 31u);
                            const ir3::SyncFlags s0 = prepare_reads({val}, 3u);
                            out_shader->code.push_back(ir3::emit_movs_imm(sh0, val, shfl_dt, l0, s0));
                            record_alu_write(sh0, HazardKind::Ss);
                            out_shader->code.push_back(ir3::emit_movs_imm(sh1, val, shfl_dt, static_cast<uint8_t>(l0 + 32u)));
                            record_alu_write(sh1, HazardKind::Ss);
                        } else {
                            const ir3::Reg lr = coerce_reg_width(ensure_gpr(ins.operands[1], ValueType::U32), ValueType::U32);
                            const ir3::Reg l31 = alloc_temp_scalar(false);
                            const ir3::Reg hsh = alloc_temp_scalar(false);
                            const ir3::Reg abs_l = alloc_temp_scalar(false);
                            const ir3::Reg hr_a0 = alloc_temp_scalar(true);
                            const ir3::SyncFlags s0 = prepare_reads({lr, half_r}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, l31, ir3::MultiSrc::from_gpr(lr),
                                ir3::MultiSrc::from_imm11(31), true, false, ir3::Cond::Lt, s0));
                            record_alu_write(l31);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ShlB, hsh, ir3::MultiSrc::from_gpr(half_r),
                                ir3::MultiSrc::from_imm11(5), true));
                            record_alu_write(hsh);
                            const ir3::SyncFlags s1 = prepare_reads({l31, hsh}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::OrB, abs_l, ir3::MultiSrc::from_gpr(l31),
                                ir3::MultiSrc::from_gpr(hsh), true, false, ir3::Cond::Lt, s1));
                            record_alu_write(abs_l);
                            const ir3::SyncFlags s2 = prepare_reads({abs_l}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(
                                hr_a0, ir3::DataType::U16, abs_l, ir3::DataType::U32, s2));
                            record_alu_write(hr_a0);
                            const ir3::Reg p0x = ir3::make_p0_reg(0u);
                            const ir3::Reg a0x = ir3::make_a0_reg(0u);
                            // Half 0 write -> sh0
                            const ir3::SyncFlags sh0_s = prepare_reads({half_r, hr_a0, val}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(half_r),
                                ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Ne, sh0_s));
                            record_alu_write(p0x);
                            (void)prepare_reads({p0x}, 6u);
                            flush_alu_delay_for_branch();
                            const size_t br0 = out_shader->code.size();
                            out_shader->code.push_back(ir3::emit_br(0u, 0, false));
                            ++cycle;
                            mark_block_boundary();
                            out_shader->code.push_back(ir3::emit_mova_gpr(hr_a0));
                            record_alu_write(a0x);
                            (void)prepare_reads({a0x}, 6u);
                            out_shader->code.push_back(ir3::emit_movs_a0(sh0, val, shfl_dt));
                            record_alu_write(sh0, HazardKind::Ss);
                            const size_t after0 = out_shader->code.size();
                            out_shader->code[br0] = ir3::emit_br(0u, static_cast<int32_t>(after0 - br0), false);
                            jp_insn_indices.push_back(after0);
                            mark_block_boundary();
                            // Half 1 write -> sh1
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(half_r),
                                ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Eq));
                            record_alu_write(p0x);
                            (void)prepare_reads({p0x}, 6u);
                            flush_alu_delay_for_branch();
                            const size_t br1 = out_shader->code.size();
                            out_shader->code.push_back(ir3::emit_br(0u, 0, false));
                            ++cycle;
                            mark_block_boundary();
                            out_shader->code.push_back(ir3::emit_mova_gpr(hr_a0));
                            record_alu_write(a0x);
                            (void)prepare_reads({a0x}, 6u);
                            out_shader->code.push_back(ir3::emit_movs_a0(sh1, val, shfl_dt));
                            record_alu_write(sh1, HazardKind::Ss);
                            const size_t after1 = out_shader->code.size();
                            out_shader->code[br1] = ir3::emit_br(0u, static_cast<int32_t>(after1 - br1), false);
                            jp_insn_indices.push_back(after1);
                            out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                            ++cycle;
                            mark_block_boundary();
                            for_each_sched_slot(sh0, [&](size_t s) { pending_hazard[s] = HazardKind::None; });
                            for_each_sched_slot(sh1, [&](size_t s) { pending_hazard[s] = HazardKind::None; });
                        }
                        const ir3::SyncFlags sr = prepare_reads({sh0, sh1}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(v0, shfl_dt, sh0, shfl_dt, sr));
                        record_alu_write(v0);
                        out_shader->code.push_back(ir3::emit_mov_gpr(v1, shfl_dt, sh1, shfl_dt));
                        record_alu_write(v1);
                        const ir3::Reg cond_w = dst_h ? coerce_reg_width(half_r, ValueType::U16) : half_r;
                        const ir3::SyncFlags s_sel = prepare_reads({v1, cond_w, v0}, 3u);
                        out_shader->code.push_back(ir3::emit_cat3(
                            sel_val_op, dst_p->reg, v1, cond_w, v0, false, s_sel));
                        record_alu_write(dst_p->reg);
                        break;
                    }
                    case SimdSubOp::Shuffle: {
                        // Divergent arbitrary lane shuffle via guaranteed-terminating `movmsk`+`movs_a0`+`bany` waterfall.
                        if (!need_ops(2u)) break;
                        const ir3::Reg val = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                        const ir3::Reg lr = coerce_reg_width(ensure_gpr(ins.operands[1], ValueType::U32), ValueType::U32);
                        ir3::Reg half_r{};
                        (void)emit_fid_lane_half(nullptr, &half_r);
                        const ir3::Reg abs_l = alloc_temp_scalar(false);
                        const ir3::Reg hsh = alloc_temp_scalar(false);
                        const ir3::Reg done = alloc_temp_scalar(false);
                        const ir3::Reg res = alloc_temp_scalar(dst_h);
                        const ir3::Reg one = alloc_temp_scalar(false);
                        const ir3::Reg mlo = alloc_temp_scalar(false);
                        const ir3::Reg mhi = alloc_temp_scalar(false);
                        const ir3::Reg fl0 = alloc_temp_scalar(false);
                        const ir3::Reg fl1 = alloc_temp_scalar(false);
                        const ir3::Reg picked = alloc_temp_scalar(false);
                        const ir3::Reg hr_a0 = alloc_temp_scalar(true);
                        const ir3::Reg tgt_l = alloc_temp_scalar(false);
                        const ir3::Reg bval = alloc_temp_scalar(dst_h);
                        const ir3::Reg match = alloc_temp_scalar(false);
                        const ir3::Reg sh_v = dst_h ? ir3::Reg{ir3::RegFile::Half, 50u, 1u} : r49y;
                        const ir3::Reg p0x = ir3::make_p0_reg(0u);
                        const ir3::Reg a0x = ir3::make_a0_reg(0u);

                        const ir3::SyncFlags si0 = prepare_reads({lr, half_r, val}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AndB, abs_l, ir3::MultiSrc::from_gpr(lr),
                            ir3::MultiSrc::from_imm11(31), true, false, ir3::Cond::Lt, si0));
                        record_alu_write(abs_l);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::ShlB, hsh, ir3::MultiSrc::from_gpr(half_r),
                            ir3::MultiSrc::from_imm11(5), true));
                        record_alu_write(hsh);
                        out_shader->code.push_back(ir3::emit_mov_imm(done, ir3::DataType::U32, 0u));
                        record_alu_write(done);
                        out_shader->code.push_back(ir3::emit_mov_imm(one, ir3::DataType::U32, 1u));
                        record_alu_write(one);
                        out_shader->code.push_back(ir3::emit_mov_gpr(res, shfl_dt, val, shfl_dt));
                        record_alu_write(res);
                        const ir3::SyncFlags si1 = prepare_reads({abs_l, hsh}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::OrB, abs_l, ir3::MultiSrc::from_gpr(abs_l),
                            ir3::MultiSrc::from_gpr(hsh), true, false, ir3::Cond::Lt, si1));
                        record_alu_write(abs_l);
                        flush_alu_delay_for_branch();

                        const size_t loop_pc = out_shader->code.size();
                        jp_insn_indices.push_back(loop_pc);
                        mark_block_boundary();
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(done),
                            ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Ne));
                        record_alu_write(p0x);
                        (void)prepare_reads({p0x}, 6u);
                        flush_alu_delay_for_branch();
                        const size_t br_skip = out_shader->code.size();
                        out_shader->code.push_back(ir3::emit_br(0u, 0, false));
                        ++cycle;
                        mark_block_boundary();
                        // Inside `!done`: pick lowest active !done fiber across 64 fibers.
                        out_shader->code.push_back(ir3::emit_movmsk(r49x, 64u));
                        record_alu_write(r49x, HazardKind::Ss);
                        record_alu_write(r49y, HazardKind::Ss);
                        const ir3::SyncFlags sl0 = prepare_reads({r49x, r49y}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(mlo, ir3::DataType::U32, r49x, ir3::DataType::U32, sl0));
                        record_alu_write(mlo);
                        out_shader->code.push_back(ir3::emit_mov_gpr(mhi, ir3::DataType::U32, r49y, ir3::DataType::U32));
                        record_alu_write(mhi);
                        const ir3::SyncFlags sl1 = prepare_reads({mlo, mhi}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::BfrevB, fl0, ir3::MultiSrc::from_gpr(mlo),
                            ir3::MultiSrc::from_gpr(mlo), true, false, ir3::Cond::Lt, sl1));
                        record_alu_write(fl0);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::BfrevB, fl1, ir3::MultiSrc::from_gpr(mhi),
                            ir3::MultiSrc::from_gpr(mhi), true));
                        record_alu_write(fl1);
                        const ir3::SyncFlags sl2 = prepare_reads({fl0, fl1}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::ClzB, fl0, ir3::MultiSrc::from_gpr(fl0),
                            ir3::MultiSrc::from_gpr(fl0), true, false, ir3::Cond::Lt, sl2));
                        record_alu_write(fl0);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::ClzB, fl1, ir3::MultiSrc::from_gpr(fl1),
                            ir3::MultiSrc::from_gpr(fl1), true));
                        record_alu_write(fl1);
                        const ir3::SyncFlags sl3 = prepare_reads({fl1}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AddU, fl1, ir3::MultiSrc::from_gpr(fl1),
                            ir3::MultiSrc::from_imm11(32), true, false, ir3::Cond::Lt, sl3));
                        record_alu_write(fl1);
                        const ir3::SyncFlags sl4 = prepare_reads({fl0, mlo, fl1}, 3u);
                        out_shader->code.push_back(ir3::emit_cat3(
                            ir3::Cat3Op::SelB32, picked, fl0, mlo, fl1, false, sl4));
                        record_alu_write(picked);
                        const ir3::SyncFlags sl5 = prepare_reads({picked}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(
                            hr_a0, ir3::DataType::U16, picked, ir3::DataType::U32, sl5));
                        record_alu_write(hr_a0);
                        const ir3::SyncFlags sl6 = prepare_reads({hr_a0}, 3u);
                        out_shader->code.push_back(ir3::emit_mova_gpr(hr_a0, sl6));
                        record_alu_write(a0x);
                        (void)prepare_reads({a0x}, 6u);
                        out_shader->code.push_back(ir3::emit_movs_a0(r49x, abs_l, ir3::DataType::U32));
                        record_alu_write(r49x, HazardKind::Ss);
                        const ir3::SyncFlags sl7 = prepare_reads({r49x}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(tgt_l, ir3::DataType::U32, r49x, ir3::DataType::U32, sl7));
                        record_alu_write(tgt_l);
                        const ir3::SyncFlags sl8 = prepare_reads({tgt_l}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(
                            hr_a0, ir3::DataType::U16, tgt_l, ir3::DataType::U32, sl8));
                        record_alu_write(hr_a0);
                        const ir3::SyncFlags sl9 = prepare_reads({hr_a0}, 3u);
                        out_shader->code.push_back(ir3::emit_mova_gpr(hr_a0, sl9));
                        record_alu_write(a0x);
                        (void)prepare_reads({a0x}, 6u);
                        out_shader->code.push_back(ir3::emit_movs_a0(sh_v, val, shfl_dt));
                        record_alu_write(sh_v, HazardKind::Ss);
                        const ir3::SyncFlags sl10 = prepare_reads({sh_v, abs_l, tgt_l}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(bval, shfl_dt, sh_v, shfl_dt, sl10));
                        record_alu_write(bval);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::CmpsU, match, ir3::MultiSrc::from_gpr(abs_l),
                            ir3::MultiSrc::from_gpr(tgt_l), true, false, ir3::Cond::Eq));
                        record_alu_write(match);
                        const ir3::Reg match_w = dst_h ? coerce_reg_width(match, ValueType::U16) : match;
                        const ir3::SyncFlags sl11 = prepare_reads({bval, match_w, res, match, one, done}, 3u);
                        out_shader->code.push_back(ir3::emit_cat3(
                            sel_val_op, res, bval, match_w, res, false, sl11));
                        record_alu_write(res);
                        out_shader->code.push_back(ir3::emit_cat3(
                            ir3::Cat3Op::SelB32, done, one, match, done));
                        record_alu_write(done);
                        flush_alu_delay_for_branch();
                        const size_t after_iter = out_shader->code.size();
                        out_shader->code[br_skip] =
                            ir3::emit_br(0u, static_cast<int32_t>(after_iter - br_skip), false);
                        jp_insn_indices.push_back(after_iter);
                        mark_block_boundary();
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(done),
                            ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Eq));
                        record_alu_write(p0x);
                        (void)prepare_reads({p0x}, 6u);
                        flush_alu_delay_for_branch();
                        const size_t bany_pc = out_shader->code.size();
                        out_shader->code.push_back(ir3::emit_bany(
                            0u, static_cast<int32_t>(loop_pc) - static_cast<int32_t>(bany_pc), false));
                        ++cycle;
                        mark_block_boundary();
                        const ir3::SyncFlags s_fin = prepare_reads({res}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(dst_p->reg, shfl_dt, res, shfl_dt, s_fin));
                        record_alu_write(dst_p->reg);
                        break;
                    }
                    case SimdSubOp::BroadcastFirst: {
                        if (!need_ops(1u)) break;
                        const ir3::Reg val = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                        ir3::Reg half_r{};
                        (void)emit_fid_lane_half(nullptr, &half_r);
                        out_shader->code.push_back(ir3::emit_movmsk(r49x, 64u));
                        record_alu_write(r49x, HazardKind::Ss);
                        record_alu_write(r49y, HazardKind::Ss);
                        const ir3::Reg mlo = alloc_temp_scalar(false);
                        const ir3::Reg mhi = alloc_temp_scalar(false);
                        const ir3::Reg f0 = alloc_temp_scalar(false);
                        const ir3::Reg f1 = alloc_temp_scalar(false);
                        const ir3::Reg hr_a0 = alloc_temp_scalar(true);
                        const ir3::Reg v0 = alloc_temp_scalar(dst_h);
                        const ir3::Reg v1 = alloc_temp_scalar(dst_h);
                        const ir3::Reg sh0 = dst_h ? ir3::Reg{ir3::RegFile::Half, 50u, 0u} : r49x;
                        const ir3::Reg sh1 = dst_h ? ir3::Reg{ir3::RegFile::Half, 50u, 1u} : r49y;
                        const ir3::Reg a0x = ir3::make_a0_reg(0u);
                        const ir3::SyncFlags s0 = prepare_reads({r49x, r49y}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(mlo, ir3::DataType::U32, r49x, ir3::DataType::U32, s0));
                        record_alu_write(mlo);
                        out_shader->code.push_back(ir3::emit_mov_gpr(mhi, ir3::DataType::U32, r49y, ir3::DataType::U32));
                        record_alu_write(mhi);
                        const ir3::SyncFlags s1 = prepare_reads({mlo, mhi}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::BfrevB, f0, ir3::MultiSrc::from_gpr(mlo),
                            ir3::MultiSrc::from_gpr(mlo), true, false, ir3::Cond::Lt, s1));
                        record_alu_write(f0);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::BfrevB, f1, ir3::MultiSrc::from_gpr(mhi),
                            ir3::MultiSrc::from_gpr(mhi), true));
                        record_alu_write(f1);
                        const ir3::SyncFlags s2 = prepare_reads({f0, f1}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::ClzB, f0, ir3::MultiSrc::from_gpr(f0),
                            ir3::MultiSrc::from_gpr(f0), true, false, ir3::Cond::Lt, s2));
                        record_alu_write(f0);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::ClzB, f1, ir3::MultiSrc::from_gpr(f1),
                            ir3::MultiSrc::from_gpr(f1), true));
                        record_alu_write(f1);
                        const ir3::SyncFlags s3 = prepare_reads({f0, f1}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AndB, f0, ir3::MultiSrc::from_gpr(f0),
                            ir3::MultiSrc::from_imm11(31), true, false, ir3::Cond::Lt, s3));
                        record_alu_write(f0);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AndB, f1, ir3::MultiSrc::from_gpr(f1),
                            ir3::MultiSrc::from_imm11(31), true));
                        record_alu_write(f1);
                        const ir3::SyncFlags s4 = prepare_reads({f0, f1}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(
                            hr_a0, ir3::DataType::U16, f0, ir3::DataType::U32, s4));
                        record_alu_write(hr_a0);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::OrB, f1, ir3::MultiSrc::from_gpr(f1),
                            ir3::MultiSrc::from_imm11(32), true));
                        record_alu_write(f1);
                        const ir3::SyncFlags s5 = prepare_reads({hr_a0, val}, 3u);
                        out_shader->code.push_back(ir3::emit_mova_gpr(hr_a0, s5));
                        record_alu_write(a0x);
                        (void)prepare_reads({a0x}, 6u);
                        out_shader->code.push_back(ir3::emit_movs_a0(sh0, val, shfl_dt));
                        record_alu_write(sh0, HazardKind::Ss);
                        const ir3::SyncFlags s6 = prepare_reads({f1, sh0}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(
                            hr_a0, ir3::DataType::U16, f1, ir3::DataType::U32, s6));
                        record_alu_write(hr_a0);
                        out_shader->code.push_back(ir3::emit_mov_gpr(v0, shfl_dt, sh0, shfl_dt));
                        record_alu_write(v0);
                        const ir3::SyncFlags s7 = prepare_reads({hr_a0}, 3u);
                        out_shader->code.push_back(ir3::emit_mova_gpr(hr_a0, s7));
                        record_alu_write(a0x);
                        (void)prepare_reads({a0x}, 6u);
                        out_shader->code.push_back(ir3::emit_movs_a0(sh1, val, shfl_dt));
                        record_alu_write(sh1, HazardKind::Ss);
                        const ir3::SyncFlags s8 = prepare_reads({sh1}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(v1, shfl_dt, sh1, shfl_dt, s8));
                        record_alu_write(v1);
                        const ir3::Reg cond_w = dst_h ? coerce_reg_width(half_r, ValueType::U16) : half_r;
                        const ir3::SyncFlags s9 = prepare_reads({v1, cond_w, v0}, 3u);
                        out_shader->code.push_back(ir3::emit_cat3(
                            sel_val_op, dst_p->reg, v1, cond_w, v0, false, s9));
                        record_alu_write(dst_p->reg);
                        break;
                    }
                    case SimdSubOp::Sum:
                    case SimdSubOp::Product:
                    case SimdSubOp::Min:
                    case SimdSubOp::Max:
                    case SimdSubOp::BitAnd:
                    case SimdSubOp::BitOr:
                    case SimdSubOp::BitXor:
                    case SimdSubOp::PrefixExclSum:
                    case SimdSubOp::PrefixInclSum:
                    case SimdSubOp::PrefixExclProd:
                    case SimdSubOp::PrefixInclProd: {
                        if (!need_ops(1u)) break;
                        const bool is_scan = (sop == SimdSubOp::PrefixExclSum ||
                                              sop == SimdSubOp::PrefixInclSum ||
                                              sop == SimdSubOp::PrefixExclProd ||
                                              sop == SimdSubOp::PrefixInclProd);
                        const bool is_excl = (sop == SimdSubOp::PrefixExclSum ||
                                              sop == SimdSubOp::PrefixExclProd);
                        const uint8_t rkind = is_scan
                            ? ((sop == SimdSubOp::PrefixExclProd || sop == SimdSubOp::PrefixInclProd) ? 1u : 0u)
                            : static_cast<uint8_t>(static_cast<uint8_t>(sop) -
                                                   static_cast<uint8_t>(SimdSubOp::Sum));
                        const ir3::Reg val = coerce_reg_width(ensure_gpr(ins.operands[0], ins.type), ins.type);
                        ir3::Reg lane_r{}, half_r{};
                        (void)emit_fid_lane_half(&lane_r, &half_r);
                        const ir3::Reg am = emit_simd_active_mask(half_r);
                        const ir3::Reg all_ones = alloc_temp_scalar(false);
                        const ir3::Reg id_r = alloc_temp_scalar(dst_h);
                        const ir3::Reg acc = alloc_temp_scalar(dst_h);
                        const ir3::Reg tmp = alloc_temp_scalar(dst_h);
                        const ir3::Reg comb = alloc_temp_scalar(dst_h);
                        const ir3::Reg ok32 = alloc_temp_scalar(false);
                        const ir3::Reg p0x = ir3::make_p0_reg(0u);
                        const ir3::Reg a0x = ir3::make_a0_reg(0u);
                        const ir3::Reg sh_v = dst_h ? ir3::Reg{ir3::RegFile::Half, 50u, 0u} : r49x;

                        out_shader->code.push_back(
                            ir3::emit_mov_imm(all_ones, ir3::DataType::U32, 0xffffffffu));
                        record_alu_write(all_ones);
                        out_shader->code.push_back(ir3::emit_mov_imm(
                            id_r, dst_u_dt, wave_reduce_identity_bits(ins.type, rkind, dst_h)));
                        record_alu_write(id_r);

                        // Fast path when all 32 lanes of this simdgroup half are active (`am == 0xffffffff`):
                        // 5-step butterfly (`shfl.xor`) for reductions or 5-step Hillis-Steele (`shfl.up`) for scans.
                        const ir3::SyncFlags sf0 = prepare_reads({am, all_ones, val, id_r}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(am),
                            ir3::MultiSrc::from_gpr(all_ones), true, false, ir3::Cond::Ne, sf0));
                        record_alu_write(p0x);
                        (void)prepare_reads({p0x}, 6u);
                        flush_alu_delay_for_branch();
                        const size_t br_skip_fast = out_shader->code.size();
                        out_shader->code.push_back(ir3::emit_br(0u, 0, false));
                        ++cycle;
                        mark_block_boundary();

                        const ir3::SyncFlags sm0 = prepare_reads({val}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(acc, dst_u_dt, val, dst_u_dt, sm0));
                        record_alu_write(acc);
                        if (!is_scan) {
                            for (uint8_t m : {1u, 2u, 4u, 8u, 16u}) {
                                emit_shfl_safe(1u /* xor */, tmp, acc, m, true, ir3::Reg{});
                                emit_wave_reduce_binop(acc, acc, tmp, ins.type, rkind);
                            }
                        } else {
                            for (uint8_t d : {1u, 2u, 4u, 8u, 16u}) {
                                emit_shfl_safe(2u /* up */, tmp, acc, d, true, ir3::Reg{});
                                emit_wave_reduce_binop(comb, acc, tmp, ins.type, rkind);
                                const ir3::SyncFlags sc = prepare_reads({lane_r}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::CmpsU, ok32, ir3::MultiSrc::from_gpr(lane_r),
                                    ir3::MultiSrc::from_imm11(static_cast<int32_t>(d)), true, false,
                                    ir3::Cond::Ge, sc));
                                record_alu_write(ok32);
                                const ir3::Reg cond_w = dst_h ? coerce_reg_width(ok32, ValueType::U16) : ok32;
                                const ir3::SyncFlags ss = prepare_reads({comb, cond_w, acc}, 3u);
                                out_shader->code.push_back(ir3::emit_cat3(
                                    sel_val_op, acc, comb, cond_w, acc, false, ss));
                                record_alu_write(acc);
                            }
                            if (is_excl) {
                                emit_shfl_safe(2u /* up */, tmp, acc, 1u, true, ir3::Reg{});
                                const ir3::SyncFlags se0 = prepare_reads({lane_r}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::CmpsU, ok32, ir3::MultiSrc::from_gpr(lane_r),
                                    ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Ne, se0));
                                record_alu_write(ok32);
                                const ir3::Reg cond_w = dst_h ? coerce_reg_width(ok32, ValueType::U16) : ok32;
                                const ir3::SyncFlags se1 = prepare_reads({tmp, cond_w, id_r}, 3u);
                                out_shader->code.push_back(ir3::emit_cat3(
                                    sel_val_op, acc, tmp, cond_w, id_r, false, se1));
                                record_alu_write(acc);
                            }
                        }
                        flush_alu_delay_for_branch();
                        const size_t after_fast = out_shader->code.size();
                        out_shader->code[br_skip_fast] =
                            ir3::emit_br(0u, static_cast<int32_t>(after_fast - br_skip_fast), false);
                        jp_insn_indices.push_back(after_fast);
                        mark_block_boundary();

                        // Exact divergent / partial-wave path (`am != 0xffffffff`): iterate strictly over
                        // set bits of `am` per simdgroup half so inactive fibers are never read and every
                        // arbitrary active mask (including non-contiguous masks & partial tail waves) is exact.
                        const ir3::SyncFlags ss0 = prepare_reads({am, all_ones}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(am),
                            ir3::MultiSrc::from_gpr(all_ones), true, false, ir3::Cond::Eq, ss0));
                        record_alu_write(p0x);
                        (void)prepare_reads({p0x}, 6u);
                        flush_alu_delay_for_branch();
                        const size_t br_skip_slow = out_shader->code.size();
                        out_shader->code.push_back(ir3::emit_br(0u, 0, false));
                        ++cycle;
                        mark_block_boundary();

                        const ir3::SyncFlags s_id = prepare_reads({id_r}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(acc, dst_u_dt, id_r, dst_u_dt, s_id));
                        record_alu_write(acc);
                        const ir3::Reg rem = alloc_temp_scalar(false);
                        const ir3::Reg rem_m1 = alloc_temp_scalar(false);
                        const ir3::Reg kl = alloc_temp_scalar(false);
                        const ir3::Reg abs_k = alloc_temp_scalar(false);
                        const ir3::Reg hr_a0 = alloc_temp_scalar(true);
                        auto emit_active_half_loop = [&](uint8_t h_idx) {
                            const ir3::SyncFlags sh_g = prepare_reads({half_r}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(half_r),
                                ir3::MultiSrc::from_imm11(0), true, false,
                                (h_idx == 0u) ? ir3::Cond::Ne : ir3::Cond::Eq, sh_g));
                            record_alu_write(p0x);
                            (void)prepare_reads({p0x}, 6u);
                            flush_alu_delay_for_branch();
                            const size_t br_half = out_shader->code.size();
                            out_shader->code.push_back(ir3::emit_br(0u, 0, false));
                            ++cycle;
                            mark_block_boundary();

                            const ir3::SyncFlags s_rm = prepare_reads({am}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(
                                rem, ir3::DataType::U32, am, ir3::DataType::U32, s_rm));
                            record_alu_write(rem);
                            flush_alu_delay_for_branch();

                            const size_t loop_pc = out_shader->code.size();
                            jp_insn_indices.push_back(loop_pc);
                            mark_block_boundary();

                            const ir3::SyncFlags s_bf = prepare_reads({rem}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::BfrevB, kl, ir3::MultiSrc::from_gpr(rem),
                                ir3::MultiSrc::from_gpr(rem), true, false, ir3::Cond::Lt, s_bf));
                            record_alu_write(kl);
                            const ir3::SyncFlags s_clz = prepare_reads({kl}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::ClzB, kl, ir3::MultiSrc::from_gpr(kl),
                                ir3::MultiSrc::from_gpr(kl), true, false, ir3::Cond::Lt, s_clz));
                            record_alu_write(kl);

                            ir3::Reg src_k = kl;
                            if (h_idx == 1u) {
                                const ir3::SyncFlags s_or = prepare_reads({kl}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::OrB, abs_k, ir3::MultiSrc::from_gpr(kl),
                                    ir3::MultiSrc::from_imm11(32), true, false, ir3::Cond::Lt, s_or));
                                record_alu_write(abs_k);
                                src_k = abs_k;
                            }
                            const ir3::SyncFlags s_h = prepare_reads({src_k}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(
                                hr_a0, ir3::DataType::U16, src_k, ir3::DataType::U32, s_h));
                            record_alu_write(hr_a0);
                            const ir3::SyncFlags s_a0 = prepare_reads({hr_a0, val}, 3u);
                            out_shader->code.push_back(ir3::emit_mova_gpr(hr_a0, s_a0));
                            record_alu_write(a0x);
                            (void)prepare_reads({a0x}, 6u);
                            out_shader->code.push_back(ir3::emit_movs_a0(sh_v, val, shfl_dt));
                            record_alu_write(sh_v, HazardKind::Ss);

                            const ir3::SyncFlags s_sv = prepare_reads({sh_v}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(tmp, shfl_dt, sh_v, shfl_dt, s_sv));
                            record_alu_write(tmp);

                            if (!is_scan) {
                                emit_wave_reduce_binop(acc, acc, tmp, ins.type, rkind);
                            } else {
                                emit_wave_reduce_binop(comb, acc, tmp, ins.type, rkind);
                                const ir3::SyncFlags s_cmp = prepare_reads({kl, lane_r}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::CmpsU, ok32, ir3::MultiSrc::from_gpr(kl),
                                    ir3::MultiSrc::from_gpr(lane_r), true, false,
                                    is_excl ? ir3::Cond::Lt : ir3::Cond::Le, s_cmp));
                                record_alu_write(ok32);
                                const ir3::Reg cond_w = dst_h ? coerce_reg_width(ok32, ValueType::U16) : ok32;
                                const ir3::SyncFlags s_sel = prepare_reads({comb, cond_w, acc}, 3u);
                                out_shader->code.push_back(ir3::emit_cat3(
                                    sel_val_op, acc, comb, cond_w, acc, false, s_sel));
                                record_alu_write(acc);
                            }

                            const ir3::SyncFlags s_sub = prepare_reads({rem}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::SubU, rem_m1, ir3::MultiSrc::from_gpr(rem),
                                ir3::MultiSrc::from_imm11(1), true, false, ir3::Cond::Lt, s_sub));
                            record_alu_write(rem_m1);
                            const ir3::SyncFlags s_and = prepare_reads({rem, rem_m1}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, rem, ir3::MultiSrc::from_gpr(rem),
                                ir3::MultiSrc::from_gpr(rem_m1), true, false, ir3::Cond::Lt, s_and));
                            record_alu_write(rem);

                            const ir3::SyncFlags s_lp = prepare_reads({rem}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(rem),
                                ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Ne, s_lp));
                            record_alu_write(p0x);
                            (void)prepare_reads({p0x}, 6u);
                            flush_alu_delay_for_branch();
                            const size_t bany_pc = out_shader->code.size();
                            out_shader->code.push_back(ir3::emit_bany(
                                0u, static_cast<int32_t>(loop_pc) - static_cast<int32_t>(bany_pc), false));
                            ++cycle;
                            mark_block_boundary();

                            const size_t after_half = out_shader->code.size();
                            out_shader->code[br_half] =
                                ir3::emit_br(0u, static_cast<int32_t>(after_half - br_half), false);
                            jp_insn_indices.push_back(after_half);
                            mark_block_boundary();
                        };
                        emit_active_half_loop(0u);
                        emit_active_half_loop(1u);
                        flush_alu_delay_for_branch();

                        const size_t after_slow = out_shader->code.size();
                        out_shader->code[br_skip_slow] =
                            ir3::emit_br(0u, static_cast<int32_t>(after_slow - br_skip_slow), false);
                        jp_insn_indices.push_back(after_slow);
                        mark_block_boundary();

                        const ir3::SyncFlags s_fin = prepare_reads({acc}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(dst_p->reg, dst_u_dt, acc, dst_u_dt, s_fin));
                        record_alu_write(dst_p->reg);
                        break;
                    }
                    case SimdSubOp::ActiveMask: {
                        ir3::Reg half_r{};
                        (void)emit_fid_lane_half(nullptr, &half_r);
                        const ir3::Reg am = emit_simd_active_mask(half_r);
                        copy_u32_sdst(am);
                        break;
                    }
                    case SimdSubOp::Ballot: {
                        if (!need_ops(1u)) break;
                        const ValueType pty = val_types.count(ins.operands[0]) ? val_types.at(ins.operands[0]) : ValueType::U32;
                        const ir3::Reg pred = ensure_gpr(ins.operands[0], pty);
                        ir3::Reg half_r{};
                        (void)emit_fid_lane_half(nullptr, &half_r);
                        const ir3::Reg bm = emit_simd_ballot_mask(half_r, pred);
                        copy_u32_sdst(bm);
                        break;
                    }
                    case SimdSubOp::All:
                    case SimdSubOp::Any: {
                        if (!need_ops(1u)) break;
                        const ValueType pty = val_types.count(ins.operands[0]) ? val_types.at(ins.operands[0]) : ValueType::U32;
                        const ir3::Reg pred = ensure_gpr(ins.operands[0], pty);
                        ir3::Reg half_r{};
                        (void)emit_fid_lane_half(nullptr, &half_r);
                        const ir3::Reg bm = emit_simd_ballot_mask(half_r, pred);
                        const ir3::Reg out_u = dst_h ? alloc_temp_scalar(false) : dst_p->reg;
                        if (sop == SimdSubOp::Any) {
                            const ir3::SyncFlags s0 = prepare_reads({bm}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::CmpsU, out_u, ir3::MultiSrc::from_gpr(bm),
                                ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Ne, s0));
                            record_alu_write(out_u);
                        } else {
                            const ir3::Reg am = emit_simd_active_mask(half_r);
                            const ir3::SyncFlags s0 = prepare_reads({bm, am}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::CmpsU, out_u, ir3::MultiSrc::from_gpr(bm),
                                ir3::MultiSrc::from_gpr(am), true, false, ir3::Cond::Eq, s0));
                            record_alu_write(out_u);
                        }
                        if (dst_h) copy_u32_sdst(out_u);
                        ++out_shader->stats.int_ops;
                        break;
                    }
                    case SimdSubOp::IsFirst: {
                        ir3::Reg lane_r{}, half_r{};
                        (void)emit_fid_lane_half(&lane_r, &half_r);
                        const ir3::Reg am = emit_simd_active_mask(half_r);
                        const ir3::Reg one = alloc_temp_scalar(false);
                        const ir3::Reg below = alloc_temp_scalar(false);
                        out_shader->code.push_back(ir3::emit_mov_imm(one, ir3::DataType::U32, 1u));
                        record_alu_write(one);
                        const ir3::SyncFlags s0 = prepare_reads({one, lane_r}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::ShlB, below, ir3::MultiSrc::from_gpr(one),
                            ir3::MultiSrc::from_gpr(lane_r), true, false, ir3::Cond::Lt, s0));
                        record_alu_write(below);
                        const ir3::SyncFlags s1 = prepare_reads({below}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::SubU, below, ir3::MultiSrc::from_gpr(below),
                            ir3::MultiSrc::from_imm11(1), true, false, ir3::Cond::Lt, s1));
                        record_alu_write(below);
                        const ir3::SyncFlags s2 = prepare_reads({am, below}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AndB, below, ir3::MultiSrc::from_gpr(am),
                            ir3::MultiSrc::from_gpr(below), true, false, ir3::Cond::Lt, s2));
                        record_alu_write(below);
                        const ir3::Reg out_u = dst_h ? alloc_temp_scalar(false) : dst_p->reg;
                        const ir3::SyncFlags s3 = prepare_reads({below}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::CmpsU, out_u, ir3::MultiSrc::from_gpr(below),
                            ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Eq, s3));
                        record_alu_write(out_u);
                        if (dst_h) copy_u32_sdst(out_u);
                        out_shader->stats.int_ops += 4u;
                        break;
                    }
                }
                break;
            }

            case Op::TexSample3D:
            case Op::TexSample3DLod: {
                const bool is_lod = (ins.op == Op::TexSample3DLod);
                if (!need_ops(is_lod ? 4u : 3u)) break;
                if (!is_lod) out_shader->uses_implicit_lod = true;
                auto try_f32_imm_bits = [&](uint32_t vid, uint32_t* out_bits) -> bool {
                    uint32_t root = vid;
                    if (auto ait = alias_root.find(root); ait != alias_root.end()) root = ait->second;
                    auto cdit = const_defs.find(root);
                    if (cdit == const_defs.end() || cdit->second.type == ValueType::Ptr64) return false;
                    if (cdit->second.type == ValueType::F32) {
                        *out_bits = static_cast<uint32_t>(cdit->second.imm_bits & 0xffffffffull);
                        return true;
                    }
                    return false;
                };
                uint32_t u_imm = 0u, v_imm = 0u, w_imm = 0u;
                const bool u_is_imm = try_f32_imm_bits(ins.operands[0], &u_imm);
                const bool v_is_imm = try_f32_imm_bits(ins.operands[1], &v_imm);
                const bool w_is_imm = try_f32_imm_bits(ins.operands[2], &w_imm);
                const ValueType u_ty = val_types.count(ins.operands[0]) ? val_types.at(ins.operands[0]) : ValueType::F32;
                const ValueType v_ty = val_types.count(ins.operands[1]) ? val_types.at(ins.operands[1]) : ValueType::F32;
                const ValueType w_ty = val_types.count(ins.operands[2]) ? val_types.at(ins.operands[2]) : ValueType::F32;
                const ir3::Reg u_src = u_is_imm ? ir3::Reg{} : ensure_gpr(ins.operands[0], u_ty);
                const ir3::Reg v_src = v_is_imm ? ir3::Reg{} : ensure_gpr(ins.operands[1], v_ty);
                const ir3::Reg w_src = w_is_imm ? ir3::Reg{} : ensure_gpr(ins.operands[2], w_ty);
                const auto uvw = alloc_temp_vec3();
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                const ir3::Reg dst_base = dst_p->reg;
                auto load_coord = [&](ir3::Reg dst_c, bool is_imm, uint32_t imm_bits,
                                      ir3::Reg src_r, ValueType src_ty) {
                    if (is_imm) {
                        out_shader->code.push_back(ir3::emit_mov_imm(dst_c, ir3::DataType::F32, imm_bits));
                        record_alu_write(dst_c);
                    } else {
                        const ir3::DataType src_dt = dt_matching_reg(src_r, src_ty, false);
                        const ir3::SyncFlags sync_c = prepare_reads({src_r}, 3u);
                        out_shader->code.push_back(
                            ir3::emit_mov_gpr(dst_c, ir3::DataType::F32, src_r, src_dt, sync_c));
                        record_alu_write(dst_c);
                    }
                };
                load_coord(uvw[0], u_is_imm, u_imm, u_src, u_ty);
                load_coord(uvw[1], v_is_imm, v_imm, v_src, v_ty);
                load_coord(uvw[2], w_is_imm, w_imm, w_src, w_ty);

                const ir3::DataType dst_dt = to_ir3_type(ins.type);
                const bool is_scalar_tex = (scalar_tex_ids.count(ins.id) != 0u);
                const uint8_t wrmask = is_scalar_tex ? 0x1u : 0xfu;
                const RegMask dst_mask = is_scalar_tex ? mask_for_reg(dst_base) : mask_for_vec4(dst_base);
                if (is_lod) {
                    const ValueType lod_ty =
                        val_types.count(ins.operands[3]) ? val_types.at(ins.operands[3]) : ValueType::F32;
                    const ir3::Reg lod_src = ensure_gpr(ins.operands[3], lod_ty);
                    const ir3::DataType lod_src_dt = dt_matching_reg(lod_src, lod_ty, false);
                    ir3::Reg lod_r = lod_src;
                    if (lod_src.is_half() || lod_src_dt != ir3::DataType::F32 || lod_src.num >= 48u ||
                        dst_mask.intersects(mask_for_reg(lod_src))) {
                        lod_r = alloc_temp_scalar(false);
                        const ir3::SyncFlags sync_l = prepare_reads({lod_src}, 3u);
                        out_shader->code.push_back(
                            ir3::emit_mov_gpr(lod_r, ir3::DataType::F32, lod_src, lod_src_dt, sync_l));
                        record_alu_write(lod_r);
                    }

                    ir3::SyncFlags sync_sam = prepare_reads({uvw[0], uvw[1], uvw[2], lod_r}, 6u);
                    if (sync_sam.ss) {
                        out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                        ++cycle;
                        sync_sam.ss = false;
                    }
                    out_shader->code.push_back(ir3::emit_saml_3d(
                        dst_base, uvw[0], lod_r, ins.slot, ins.aux_slot, dst_dt, wrmask, true, sync_sam));
                    pending_tex_war_mask.or_with(mask_for_reg(lod_r));
                } else {
                    ir3::SyncFlags sync_sam = prepare_reads({uvw[0], uvw[1], uvw[2]}, 6u);
                    if (sync_sam.ss) {
                        out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                        ++cycle;
                        sync_sam.ss = false;
                    }
                    out_shader->code.push_back(ir3::emit_sam_3d(
                        dst_base, uvw[0], ins.slot, ins.aux_slot, dst_dt, wrmask, true, sync_sam));
                }
                pending_tex_war_mask.or_with(mask_for_reg(uvw[0]));
                pending_tex_war_mask.or_with(mask_for_reg(uvw[1]));
                pending_tex_war_mask.or_with(mask_for_reg(uvw[2]));
                if (is_scalar_tex) {
                    record_alu_write(dst_base, HazardKind::Sy);
                } else {
                    const bool dst_h = dst_base.is_half();
                    for (uint8_t c = 0; c < 4u; ++c) {
                        const ir3::Reg lane_r =
                            dst_h ? ir3::make_half_reg(dst_base.num, c) : ir3::make_full_reg(dst_base.num, c);
                        record_alu_write(lane_r, HazardKind::Sy);
                    }
                }
                ++out_shader->stats.tex_ops;
                break;
            }

            case Op::TexSample2D:
            case Op::TexSample2DLod:
            case Op::TexFetch2D: {
                const bool is_fetch = (ins.op == Op::TexFetch2D);
                const bool is_lod = (ins.op == Op::TexSample2DLod);
                if (!need_ops(is_lod ? 3u : 2u)) break;
                if (ins.op == Op::TexSample2D || (is_lod && ins.flag)) {
                    out_shader->uses_implicit_lod = true;
                }
                const ValueType default_uv_ty = is_fetch ? ValueType::U32 : ValueType::F32;
                const ValueType u_ty =
                    val_types.count(ins.operands[0]) ? val_types.at(ins.operands[0]) : default_uv_ty;
                const ValueType v_ty =
                    val_types.count(ins.operands[1]) ? val_types.at(ins.operands[1]) : default_uv_ty;
                const ir3::Reg u_src = ensure_gpr(ins.operands[0], u_ty);
                const ir3::Reg v_src = ensure_gpr(ins.operands[1], v_ty);
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                const ir3::Reg dst_base = dst_p->reg;
                const ir3::DataType uv_dt = is_fetch ? ir3::DataType::U32 : ir3::DataType::F32;
                const ir3::DataType u_src_dt = dt_matching_reg(u_src, u_ty, false);
                const ir3::DataType v_src_dt = dt_matching_reg(v_src, v_ty, false);

                const bool is_scalar_tex = (scalar_tex_ids.count(ins.id) != 0u);
                const uint8_t wrmask = is_scalar_tex ? 0x1u : 0xfu;
                const RegMask dst_mask = is_scalar_tex ? mask_for_reg(dst_base) : mask_for_vec4(dst_base);
                ir3::Reg uv_x{};
                ir3::Reg uv_y{};
                const bool reuse_uv =
                    (!u_src.is_half() && !v_src.is_half() && u_src.num < 48u && v_src.num < 48u &&
                     u_src_dt == uv_dt && v_src_dt == uv_dt &&
                     v_src.encoded_id() == static_cast<uint8_t>(u_src.encoded_id() + 1u) &&
                     !dst_mask.intersects(mask_for_ptr(u_src, v_src)));
                if (reuse_uv) {
                    uv_x = u_src;
                    uv_y = v_src;
                } else {
                    const auto uv_pair = alloc_temp_vec2();
                    uv_x = uv_pair.first;
                    uv_y = uv_pair.second;
                    const ir3::SyncFlags sync_u = prepare_reads({u_src}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(uv_x, uv_dt, u_src, u_src_dt, sync_u));
                    record_alu_write(uv_x);

                    const ir3::SyncFlags sync_v = prepare_reads({v_src}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(uv_y, uv_dt, v_src, v_src_dt, sync_v));
                    record_alu_write(uv_y);
                }

                const ir3::DataType dst_dt = to_ir3_type(ins.type);
                if (is_lod && ins.flag && is_zero_or_nan_bias_const(ins.operands[2])) {
                    // Apple AGX treats +-0.0 and quiet-NaN LOD bias (e.g. QuartzCore fixed_frag
                    // when fc_has_lod_bias == 0) as zero bias; downgrade to plain `sam` so Adreno
                    // A750 never sees a NaN bias operand.
                    ir3::SyncFlags sync_sam = prepare_reads({uv_x, uv_y}, 6u);
                    if (sync_sam.ss) {
                        out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                        ++cycle;
                        sync_sam.ss = false;
                    }
                    out_shader->code.push_back(ir3::emit_sam_2d(
                        dst_base, uv_x, ins.slot, ins.aux_slot, dst_dt, wrmask, true, sync_sam));
                } else if (is_lod) {
                    const ValueType lod_ty = val_types.count(ins.operands[2])
                                                 ? val_types.at(ins.operands[2])
                                                 : ValueType::F32;
                    const ir3::Reg lod_src = ensure_gpr(ins.operands[2], lod_ty);
                    const ir3::DataType lod_src_dt = dt_matching_reg(lod_src, lod_ty, false);
                    ir3::Reg lod_r = lod_src;
                    if (lod_src.is_half() || lod_src_dt != ir3::DataType::F32 || lod_src.num >= 48u ||
                        dst_mask.intersects(mask_for_reg(lod_src))) {
                        lod_r = alloc_temp_scalar(false);
                        const ir3::SyncFlags sync_l = prepare_reads({lod_src}, 3u);
                        out_shader->code.push_back(
                            ir3::emit_mov_gpr(lod_r, ir3::DataType::F32, lod_src, lod_src_dt, sync_l));
                        record_alu_write(lod_r);
                    }

                    ir3::SyncFlags sync_sam = prepare_reads({uv_x, uv_y, lod_r}, 6u);
                    if (sync_sam.ss) {
                        out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                        ++cycle;
                        sync_sam.ss = false;
                    }
                    out_shader->code.push_back(
                        ins.flag ? ir3::emit_samb_2d(dst_base, uv_x, lod_r, ins.slot, ins.aux_slot, dst_dt, wrmask,
                                                     true, sync_sam)
                                 : ir3::emit_saml_2d(dst_base, uv_x, lod_r, ins.slot, ins.aux_slot, dst_dt, wrmask,
                                                     true, sync_sam));
                    pending_tex_war_mask.or_with(mask_for_reg(lod_r));
                } else if (is_fetch) {
                    int32_t const_lod = -1;
                    const bool lod_is_zero =
                        (ins.operands.size() < 3u) ||
                        (try_const_imm11(ins.operands[2], false, &const_lod) && const_lod == 0);
                    if (lod_is_zero) {
                        ir3::SyncFlags sync_sam = prepare_reads({uv_x, uv_y}, 6u);
                        if (sync_sam.ss) {
                            out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                            ++cycle;
                            sync_sam.ss = false;
                        }
                        out_shader->code.push_back(ir3::emit_isam_2d(
                            dst_base, uv_x, ins.slot, ins.aux_slot, dst_dt, wrmask, true, sync_sam));
                    } else {
                        const ValueType lod_ty = val_types.count(ins.operands[2])
                                                     ? val_types.at(ins.operands[2])
                                                     : ValueType::U32;
                        const ir3::Reg lod_src = ensure_gpr(ins.operands[2], lod_ty);
                        const ir3::DataType lod_src_dt = dt_matching_reg(lod_src, lod_ty, false);
                        ir3::Reg lod_r = lod_src;
                        if (lod_src.is_half() || lod_src_dt != ir3::DataType::U32 || lod_src.num >= 48u ||
                            dst_mask.intersects(mask_for_reg(lod_src))) {
                            lod_r = alloc_temp_scalar(false);
                            const ir3::SyncFlags sync_l = prepare_reads({lod_src}, 3u);
                            out_shader->code.push_back(
                                ir3::emit_mov_gpr(lod_r, ir3::DataType::U32, lod_src, lod_src_dt, sync_l));
                            record_alu_write(lod_r);
                        }
                        ir3::SyncFlags sync_sam = prepare_reads({uv_x, uv_y, lod_r}, 6u);
                        if (sync_sam.ss) {
                            out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                            ++cycle;
                            sync_sam.ss = false;
                        }
                        out_shader->code.push_back(ir3::emit_isaml_2d(
                            dst_base, uv_x, lod_r, ins.slot, ins.aux_slot, dst_dt, wrmask, true, sync_sam));
                        pending_tex_war_mask.or_with(mask_for_reg(lod_r));
                    }
                } else {
                    ir3::SyncFlags sync_sam = prepare_reads({uv_x, uv_y}, 6u);
                    if (sync_sam.ss) {
                        out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                        ++cycle;
                        sync_sam.ss = false;
                    }
                    out_shader->code.push_back(ir3::emit_sam_2d(
                        dst_base, uv_x, ins.slot, ins.aux_slot, dst_dt, wrmask, true, sync_sam));
                }
                pending_tex_war_mask.or_with(mask_for_ptr(uv_x, uv_y));

                if (is_scalar_tex) {
                    record_alu_write(dst_base, HazardKind::Sy);
                } else {
                    const bool dst_h = dst_base.is_half();
                    for (uint8_t c = 0; c < 4u; ++c) {
                        const ir3::Reg lane_r =
                            dst_h ? ir3::make_half_reg(dst_base.num, c)
                                  : ir3::make_full_reg(dst_base.num, c);
                        record_alu_write(lane_r, HazardKind::Sy);
                    }
                }
                ++out_shader->stats.tex_ops;
                break;
            }

            case Op::TexSize2D: {
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                const ir3::Reg dst_base = dst_p->reg;
                const RegMask dst_mask = mask_for_vec4(dst_base);
                ir3::Reg lod_r{};
                if (!ins.operands.empty()) {
                    const ValueType lod_ty = val_types.count(ins.operands[0])
                                                 ? val_types.at(ins.operands[0])
                                                 : ValueType::U32;
                    const ir3::Reg lod_src = ensure_gpr(ins.operands[0], lod_ty);
                    const ir3::DataType lod_src_dt = dt_matching_reg(lod_src, lod_ty, false);
                    if (!lod_src.is_half() && lod_src_dt == ir3::DataType::U32 && lod_src.num < 48u &&
                        !dst_mask.intersects(mask_for_reg(lod_src))) {
                        lod_r = lod_src;
                    } else {
                        lod_r = alloc_temp_scalar(false);
                        const ir3::SyncFlags sync_l = prepare_reads({lod_src}, 3u);
                        out_shader->code.push_back(
                            ir3::emit_mov_gpr(lod_r, ir3::DataType::U32, lod_src, lod_src_dt, sync_l));
                        record_alu_write(lod_r);
                    }
                } else {
                    lod_r = alloc_temp_scalar(false);
                    out_shader->code.push_back(ir3::emit_mov_imm(lod_r, ir3::DataType::U32, 0u));
                    record_alu_write(lod_r);
                }
                ir3::SyncFlags sync_sz = prepare_reads({lod_r}, 6u);
                if (sync_sz.ss) {
                    out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                    ++cycle;
                    sync_sz.ss = false;
                }
                const ir3::DataType sz_dt = dst_base.is_half() ? ir3::DataType::U16 : ir3::DataType::U32;
                out_shader->code.push_back(
                    ir3::emit_getsize_2d(dst_base, lod_r, ins.slot, sz_dt, 0xfu, sync_sz));
                pending_tex_war_mask.or_with(mask_for_reg(lod_r));
                const bool dst_h = dst_base.is_half();
                for (uint8_t c = 0; c < 4u; ++c) {
                    const ir3::Reg lane_r =
                        dst_h ? ir3::make_half_reg(dst_base.num, c)
                              : ir3::make_full_reg(dst_base.num, c);
                    record_alu_write(lane_r, HazardKind::Sy);
                }
                ++out_shader->stats.tex_ops;
                break;
            }

            case Op::ColorFetch: {
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p || ins.slot >= 8u) break;
                const ir3::Reg dst_base = dst_p->reg;
                if (fn.stage == ShaderStage::Tile) {
                    // Tile Shader implicit color attachment read (`[[color(n)]]`):
                    // Explicit or default (r0.xy) coords are Metal-tile-local (0..metal_tile_wh-1).
                    // Convert to GMEM bin-local `(lx, ly) = r48.xy * metal_tile_wh + tile_local_xy`
                    // where `metal_tile_w = c[sz_cbase + 3]` and `metal_tile_h = c[sz_cbase + 7]`.
                    // Read directly from on-chip GMEM SRAM (`TileMode::Tile2`) via TPL1 `isaml`
                    // (identical to Fragment `fb_fetch`, 100% silicon-coherent with RB/CCU!).
                    if (out_shader->fb_fetch_tex_slot[ins.slot] == 0xffu) break;
                    const uint8_t hw_tex_slot = out_shader->fb_fetch_tex_slot[ins.slot];
                    const uint16_t sz_cbase =
                        static_cast<uint16_t>(out_shader->cs_dispatch_const_vec4 * 4u);
                    const auto [cx, cy] = alloc_temp_vec2();
                    const bool has_explicit_xy = (ins.operands.size() >= 2u);
                    const ir3::Reg loc_x = has_explicit_xy
                                               ? coerce_reg_width(ensure_gpr(ins.operands[0], ValueType::U32), ValueType::U32)
                                               : ir3::make_full_reg(0u, 0u);
                    const ir3::Reg loc_y = has_explicit_xy
                                               ? coerce_reg_width(ensure_gpr(ins.operands[1], ValueType::U32), ValueType::U32)
                                               : ir3::make_full_reg(0u, 1u);
                    const ir3::Reg wg_t = alloc_temp_scalar(false);
                    const ir3::Reg tw_t = alloc_temp_scalar(false);
                    auto compute_bin_coord = [&](uint8_t comp, ir3::Reg loc_r, ir3::Reg out_r) {
                        const uint16_t mt_c = static_cast<uint16_t>(sz_cbase + (comp == 0u ? 3u : 7u));
                        out_shader->code.push_back(ir3::emit_mov_gpr(
                            wg_t, ir3::DataType::U32, ir3::make_full_reg(48u, comp), ir3::DataType::U32));
                        record_alu_write(wg_t);
                        out_shader->code.push_back(ir3::emit_mov_const(tw_t, ir3::DataType::U32, mt_c));
                        record_alu_write(tw_t);
                        const ir3::SyncFlags sy = prepare_reads({wg_t, tw_t, loc_r}, 3u);
                        out_shader->code.push_back(ir3::emit_cat3(
                            ir3::Cat3Op::MadU24, out_r, wg_t, tw_t, loc_r, false, sy));
                        record_alu_write(out_r);
                    };
                    compute_bin_coord(0u, loc_x, cx);
                    compute_bin_coord(1u, loc_y, cy);
                    const ir3::Reg lod_r = wg_t;
                    out_shader->code.push_back(ir3::emit_mov_imm(lod_r, ir3::DataType::U32, 0u));
                    record_alu_write(lod_r);
                    ir3::SyncFlags sync_ib = prepare_reads({cx, cy, lod_r}, 6u);
                    if (sync_ib.ss) {
                        out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                        ++cycle;
                        sync_ib.ss = false;
                    }
                    const ir3::DataType dst_dt = to_ir3_type(ins.type);
                    out_shader->code.push_back(ir3::emit_isaml_2d(
                        dst_base, cx, lod_r, hw_tex_slot, 0u, dst_dt, 0xfu, true, sync_ib));
                    pending_tex_war_mask.or_with(mask_for_ptr(cx, cy));
                    pending_tex_war_mask.or_with(mask_for_reg(lod_r));
                    const bool dst_h = dst_base.is_half();
                    for (uint8_t c = 0; c < 4u; ++c) {
                        const ir3::Reg lane_r =
                            dst_h ? ir3::make_half_reg(dst_base.num, c)
                                  : ir3::make_full_reg(dst_base.num, c);
                        record_alu_write(lane_r, HazardKind::Sy);
                    }
                    ++out_shader->stats.tex_ops;
                    break;
                }
                if (out_shader->fb_fetch_tex_slot[ins.slot] == 0xffu) break;
                const uint8_t hw_tex_slot = out_shader->fb_fetch_tex_slot[ins.slot];
                // Extract integer pixel coordinates `(x, y)` from 16.4 fixed-point `XYCOORDREGID`
                // via `shr.b rx, raw_x, 4`, subtract per-bin `(bin_x0, bin_y0)` from ST6_UBO #15
                // (0,0 in Sysmem; bin origin in GMEM), then fetch RT texel via `isaml` at LOD=0.
                const auto [px_r, py_r] = alloc_temp_vec2();
                const ir3::Reg lod_r = alloc_temp_scalar(false);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::ShrB, px_r, ir3::MultiSrc::from_gpr(fragcoord_hw_rx),
                    ir3::MultiSrc::from_imm11(4), true));
                record_alu_write(px_r);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::ShrB, py_r, ir3::MultiSrc::from_gpr(fragcoord_hw_ry),
                    ir3::MultiSrc::from_imm11(4), true));
                record_alu_write(py_r);
                if (out_shader->uses_tile_consts) {
                    const uint16_t tc = static_cast<uint16_t>(out_shader->tile_const_vec4 * 4u);
                    const ir3::SyncFlags ssub_x = prepare_reads({px_r}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::SubU, px_r, ir3::MultiSrc::from_gpr(px_r),
                        ir3::MultiSrc::from_const(tc), true, false, ir3::Cond::Lt, ssub_x));
                    record_alu_write(px_r);
                    const ir3::SyncFlags ssub_y = prepare_reads({py_r}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::SubU, py_r, ir3::MultiSrc::from_gpr(py_r),
                        ir3::MultiSrc::from_const(static_cast<uint16_t>(tc + 1u)), true, false,
                        ir3::Cond::Lt, ssub_y));
                    record_alu_write(py_r);
                }
                out_shader->code.push_back(ir3::emit_mov_imm(lod_r, ir3::DataType::U32, 0u));
                record_alu_write(lod_r);
                ir3::SyncFlags sync_cf = prepare_reads({px_r, py_r, lod_r}, 6u);
                if (sync_cf.ss) {
                    out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                    ++cycle;
                    sync_cf.ss = false;
                }
                const ir3::DataType dst_dt = to_ir3_type(ins.type);
                out_shader->code.push_back(ir3::emit_isaml_2d(
                    dst_base, px_r, lod_r, hw_tex_slot, 0u, dst_dt, 0xfu, true, sync_cf));
                const bool dst_h = dst_base.is_half();
                for (uint8_t c = 0; c < 4u; ++c) {
                    const ir3::Reg lane_r =
                        dst_h ? ir3::make_half_reg(dst_base.num, c)
                              : ir3::make_full_reg(dst_base.num, c);
                    record_alu_write(lane_r, HazardKind::Sy);
                }
                ++out_shader->stats.tex_ops;
                break;
            }

            case Op::ColorStore: {
                if (ins.operands.empty() || ins.slot >= 8u) break;
                const uint16_t sz_cbase =
                    static_cast<uint16_t>(out_shader->cs_dispatch_const_vec4 * 4u);
                const bool val_h = is_half_type(ins.type);
                const ir3::DataType val_dt = to_ir3_type(ins.type);
                const uint8_t ncomp =
                    static_cast<uint8_t>(std::min<size_t>(4u, ins.operands.size() >= 6u ? 4u : ins.operands.size()));
                const ir3::Reg val_base = (ncomp == 1u) ? alloc_temp_scalar(val_h) : alloc_temp_vec4(val_h);
                std::vector<ir3::Reg> st_srcs;
                for (uint8_t c = 0u; c < ncomp; ++c) {
                    const ValueType oty = val_types.count(ins.operands[c])
                                              ? val_types.at(ins.operands[c])
                                              : ins.type;
                    const ir3::Reg sr = coerce_reg_width(ensure_gpr(ins.operands[c], oty), ins.type);
                    const ir3::Reg dr = (ncomp == 1u)
                                            ? val_base
                                            : (val_h ? ir3::make_half_reg(val_base.num, c)
                                                     : ir3::make_full_reg(val_base.num, c));
                    const ir3::SyncFlags sm = prepare_reads({sr}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(dr, val_dt, sr, val_dt, sm));
                    record_alu_write(dr);
                    st_srcs.push_back(dr);
                }
                const auto [cx, cy] = alloc_temp_vec2();
                const bool has_explicit_xy = (ins.operands.size() >= 6u);
                const ir3::Reg loc_x = has_explicit_xy
                                           ? coerce_reg_width(ensure_gpr(ins.operands[4], ValueType::U32), ValueType::U32)
                                           : ir3::make_full_reg(0u, 0u);
                const ir3::Reg loc_y = has_explicit_xy
                                           ? coerce_reg_width(ensure_gpr(ins.operands[5], ValueType::U32), ValueType::U32)
                                           : ir3::make_full_reg(0u, 1u);
                const ir3::Reg wg_t = alloc_temp_scalar(false);
                const ir3::Reg tw_t = alloc_temp_scalar(false);
                auto compute_bin_coord = [&](uint8_t comp, ir3::Reg loc_r, ir3::Reg out_r) {
                    const uint16_t mt_c = static_cast<uint16_t>(sz_cbase + (comp == 0u ? 3u : 7u));
                    out_shader->code.push_back(ir3::emit_mov_gpr(
                        wg_t, ir3::DataType::U32, ir3::make_full_reg(48u, comp), ir3::DataType::U32));
                    record_alu_write(wg_t);
                    out_shader->code.push_back(ir3::emit_mov_const(tw_t, ir3::DataType::U32, mt_c));
                    record_alu_write(tw_t);
                    const ir3::SyncFlags sy = prepare_reads({wg_t, tw_t, loc_r}, 3u);
                    out_shader->code.push_back(ir3::emit_cat3(
                        ir3::Cat3Op::MadU24, out_r, wg_t, tw_t, loc_r, false, sy));
                    record_alu_write(out_r);
                };
                compute_bin_coord(0u, loc_x, cx);
                compute_bin_coord(1u, loc_y, cy);
                st_srcs.push_back(cx);
                st_srcs.push_back(cy);
                ir3::SyncFlags sync_st = prepare_reads(st_srcs, 6u);
                if (sync_st.ss) {
                    out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                    ++cycle;
                    sync_st.ss = false;
                }
                out_shader->code.push_back(ir3::emit_stib_b(
                    val_base, cx, ins.slot, val_dt, 2u, ncomp, true, sync_st));
                ++cycle;
                pending_stg_sync = true;
                out_shader->has_global_store = true;
                ++out_shader->stats.mem_ops;
                break;
            }

            case Op::ImageLoad2D: {
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p || !need_ops(2u)) break;
                const uint8_t hw_uav = static_cast<uint8_t>(
                    (fn.stage == ShaderStage::Tile) ? (8u + ins.slot) : ins.slot);
                const ir3::Reg x_src = coerce_reg_width(ensure_gpr(ins.operands[0], ValueType::U32), ValueType::U32);
                const ir3::Reg y_src = coerce_reg_width(ensure_gpr(ins.operands[1], ValueType::U32), ValueType::U32);
                const auto [cx, cy] = alloc_temp_vec2();
                const ir3::SyncFlags sx = prepare_reads({x_src}, 3u);
                out_shader->code.push_back(ir3::emit_mov_gpr(cx, ir3::DataType::U32, x_src, ir3::DataType::U32, sx));
                record_alu_write(cx);
                const ir3::SyncFlags sy = prepare_reads({y_src}, 3u);
                out_shader->code.push_back(ir3::emit_mov_gpr(cy, ir3::DataType::U32, y_src, ir3::DataType::U32, sy));
                record_alu_write(cy);
                ir3::SyncFlags sync_ld = prepare_reads({cx, cy}, 6u);
                if (sync_ld.ss) {
                    out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                    ++cycle;
                    sync_ld.ss = false;
                }
                const ir3::Reg dst_base = dst_p->reg;
                const ir3::DataType dst_dt = to_ir3_type(ins.type);
                out_shader->code.push_back(ir3::emit_ldib_b(
                    dst_base, cx, hw_uav, dst_dt, 2u, 4u, true, sync_ld));
                const bool dst_h = dst_base.is_half();
                for (uint8_t c = 0u; c < 4u; ++c) {
                    const ir3::Reg lane_r =
                        dst_h ? ir3::make_half_reg(dst_base.num, c)
                              : ir3::make_full_reg(dst_base.num, c);
                    record_alu_write(lane_r, HazardKind::Sy);
                }
                ++out_shader->stats.mem_ops;
                break;
            }

            case Op::ImageStore2D: {
                if (!need_ops(3u)) break;
                const uint8_t hw_uav = static_cast<uint8_t>(
                    (fn.stage == ShaderStage::Tile) ? (8u + ins.slot) : ins.slot);
                const ir3::Reg x_src = coerce_reg_width(ensure_gpr(ins.operands[0], ValueType::U32), ValueType::U32);
                const ir3::Reg y_src = coerce_reg_width(ensure_gpr(ins.operands[1], ValueType::U32), ValueType::U32);
                const auto [cx, cy] = alloc_temp_vec2();
                const ir3::SyncFlags sx = prepare_reads({x_src}, 3u);
                out_shader->code.push_back(ir3::emit_mov_gpr(cx, ir3::DataType::U32, x_src, ir3::DataType::U32, sx));
                record_alu_write(cx);
                const ir3::SyncFlags sy = prepare_reads({y_src}, 3u);
                out_shader->code.push_back(ir3::emit_mov_gpr(cy, ir3::DataType::U32, y_src, ir3::DataType::U32, sy));
                record_alu_write(cy);
                const bool val_h = is_half_type(ins.type);
                const ir3::DataType val_dt = to_ir3_type(ins.type);
                const uint8_t ncomp = static_cast<uint8_t>(std::min<size_t>(4u, ins.operands.size() - 2u));
                const ir3::Reg val_base = (ncomp == 1u) ? alloc_temp_scalar(val_h) : alloc_temp_vec4(val_h);
                std::vector<ir3::Reg> st_srcs = {cx, cy};
                for (uint8_t c = 0u; c < ncomp; ++c) {
                    const uint32_t vid = ins.operands[2u + c];
                    const ValueType oty = val_types.count(vid) ? val_types.at(vid) : ins.type;
                    const ir3::Reg sr = coerce_reg_width(ensure_gpr(vid, oty), ins.type);
                    const ir3::Reg dr = (ncomp == 1u)
                                            ? val_base
                                            : (val_h ? ir3::make_half_reg(val_base.num, c)
                                                     : ir3::make_full_reg(val_base.num, c));
                    const ir3::SyncFlags sm = prepare_reads({sr}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(dr, val_dt, sr, val_dt, sm));
                    record_alu_write(dr);
                    st_srcs.push_back(dr);
                }
                ir3::SyncFlags sync_st = prepare_reads(st_srcs, 6u);
                if (sync_st.ss) {
                    out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                    ++cycle;
                    sync_st.ss = false;
                }
                out_shader->code.push_back(ir3::emit_stib_b(
                    val_base, cx, hw_uav, val_dt, 2u, ncomp, true, sync_st));
                ++cycle;
                pending_stg_sync = true;
                out_shader->has_global_store = true;
                ++out_shader->stats.mem_ops;
                break;
            }

            case Op::ImageblockRead:
            case Op::ImageblockWrite: {
                // Stage-appropriate explicit `imageblock<T>` backing:
                // - Compute stage (`ShaderStage::Compute`): per-workgroup on-chip Adreno 750
                //   Local Memory SRAM (`ldl`/`stl`, 32 KiB) — zero DRAM traffic, zero workgroup
                //   concurrency race, zero SMMU exposure.
                //     tile_const_vec4 + 0: [stage_d, orig_x, ib_w, ib_h]
                //     tile_const_vec4 + 1: [lm_ib_base, lm_ib_sink, ib_stride, samples]
                // - Tile / Fragment stages (RenderPass shared explicit imageblock): on-chip GMEM
                //   SRAM (`0x01000000 + ib_gmem_offset`) or Sysmem fallback BO via `ldg`/`stg`,
                //   guarded on `(ib_va_lo | ib_va_hi) == 0` so unmapped VA=0 can never fault SMMU.
                //     tile_const_vec4 + 0: [bin_x0, bin_y0, bin_w, bin_h]
                //     tile_const_vec4 + 1: [ib_va_lo, ib_va_hi, ib_stride, samples]
                // Byte offset = ((ly * ib_w + lx) * samples + sample_id) * ib_stride + offset_bytes.
                const bool is_write = (ins.op == Op::ImageblockWrite);
                const bool is_compute_lm = (fn.stage == ShaderStage::Compute);
                const RegAlloc* dst_p = is_write ? nullptr : get_dst_alloc(ins.id);
                if (!is_write && !dst_p) break;
                if (is_write && ins.operands.empty()) break;
                const uint16_t tc = static_cast<uint16_t>(out_shader->tile_const_vec4 * 4u);
                const ir3::Reg lx = alloc_temp_scalar(false);
                const ir3::Reg ly = alloc_temp_scalar(false);
                const ir3::Reg tmp = alloc_temp_scalar(false);
                if (fn.stage == ShaderStage::Fragment) {
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::ShrB, lx, ir3::MultiSrc::from_gpr(fragcoord_hw_rx),
                        ir3::MultiSrc::from_imm11(4), true));
                    record_alu_write(lx);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::ShrB, ly, ir3::MultiSrc::from_gpr(fragcoord_hw_ry),
                        ir3::MultiSrc::from_imm11(4), true));
                    record_alu_write(ly);
                    const ir3::SyncFlags sfx = prepare_reads({lx}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::SubU, lx, ir3::MultiSrc::from_gpr(lx),
                        ir3::MultiSrc::from_const(tc), true, false, ir3::Cond::Lt, sfx));
                    record_alu_write(lx);
                    const ir3::SyncFlags sfy = prepare_reads({ly}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::SubU, ly, ir3::MultiSrc::from_gpr(ly),
                        ir3::MultiSrc::from_const(static_cast<uint16_t>(tc + 1u)), true, false,
                        ir3::Cond::Lt, sfy));
                    record_alu_write(ly);
                } else {
                    const uint16_t sz_cbase =
                        static_cast<uint16_t>(out_shader->cs_dispatch_const_vec4 * 4u);
                    const size_t coord_base = is_write ? 1u : 0u;
                    const bool has_explicit_xy = ins.operands.size() >= (coord_base + 2u);
                    if (is_compute_lm) {
                        if (has_explicit_xy) {
                            const ir3::Reg ex = coerce_reg_width(ensure_gpr(ins.operands[coord_base + 0u], ValueType::U32), ValueType::U32);
                            const ir3::Reg ey = coerce_reg_width(ensure_gpr(ins.operands[coord_base + 1u], ValueType::U32), ValueType::U32);
                            const ir3::SyncFlags sx = prepare_reads({ex}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(lx, ir3::DataType::U32, ex, ir3::DataType::U32, sx));
                            record_alu_write(lx);
                            const ir3::SyncFlags sy = prepare_reads({ey}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(ly, ir3::DataType::U32, ey, ir3::DataType::U32, sy));
                            record_alu_write(ly);
                        } else {
                            // Compute-stage imageblock is threadgroup-local: default coords are LocalId.xy (r0.xy).
                            out_shader->code.push_back(ir3::emit_mov_gpr(
                                lx, ir3::DataType::U32, ir3::make_full_reg(0u, 0u), ir3::DataType::U32));
                            record_alu_write(lx);
                            out_shader->code.push_back(ir3::emit_mov_gpr(
                                ly, ir3::DataType::U32, ir3::make_full_reg(0u, 1u), ir3::DataType::U32));
                            record_alu_write(ly);
                        }
                    } else {
                        // Tile-stage explicit imageblock is GMEM-bin sized (`bin_w x bin_h`):
                        // add `r48.xy * metal_tile_wh` to Metal-tile-local coords (explicit or r0.xy).
                        const ir3::Reg loc_x = has_explicit_xy
                                                   ? coerce_reg_width(ensure_gpr(ins.operands[coord_base + 0u], ValueType::U32), ValueType::U32)
                                                   : ir3::make_full_reg(0u, 0u);
                        const ir3::Reg loc_y = has_explicit_xy
                                                   ? coerce_reg_width(ensure_gpr(ins.operands[coord_base + 1u], ValueType::U32), ValueType::U32)
                                                   : ir3::make_full_reg(0u, 1u);
                        const ir3::Reg tw_t = alloc_temp_scalar(false);
                        auto calc_tc = [&](uint8_t comp, ir3::Reg loc_r, ir3::Reg out_r) {
                            const uint16_t mt_c = static_cast<uint16_t>(sz_cbase + (comp == 0u ? 3u : 7u));
                            out_shader->code.push_back(ir3::emit_mov_gpr(
                                tmp, ir3::DataType::U32, ir3::make_full_reg(48u, comp), ir3::DataType::U32));
                            record_alu_write(tmp);
                            out_shader->code.push_back(ir3::emit_mov_const(tw_t, ir3::DataType::U32, mt_c));
                            record_alu_write(tw_t);
                            const ir3::SyncFlags sy = prepare_reads({tmp, tw_t, loc_r}, 3u);
                            out_shader->code.push_back(ir3::emit_cat3(
                                ir3::Cat3Op::MadU24, out_r, tmp, tw_t, loc_r, false, sy));
                            record_alu_write(out_r);
                        };
                        calc_tc(0u, loc_x, lx);
                        calc_tc(1u, loc_y, ly);
                    }
                }
                // pixel_idx = ly * ib_w + lx
                out_shader->code.push_back(ir3::emit_mov_const(
                    tmp, ir3::DataType::U32, static_cast<uint16_t>(tc + 2u))); // ib_w / bin_w
                record_alu_write(tmp);
                const ir3::SyncFlags s_pix = prepare_reads({ly, tmp, lx}, 3u);
                out_shader->code.push_back(ir3::emit_cat3(
                    ir3::Cat3Op::MadU24, lx, ly, tmp, lx, false, s_pix));
                record_alu_write(lx);
                // sample_idx = pixel_idx * samples + sample_id
                const size_t samp_op_idx = is_write ? 3u : 2u;
                ir3::Reg samp_r = ly;
                if (ins.operands.size() > samp_op_idx) {
                    samp_r = coerce_reg_width(ensure_gpr(ins.operands[samp_op_idx], ValueType::U32), ValueType::U32);
                } else {
                    out_shader->code.push_back(ir3::emit_mov_imm(ly, ir3::DataType::U32, 0u));
                    record_alu_write(ly);
                }
                out_shader->code.push_back(ir3::emit_mov_const(
                    tmp, ir3::DataType::U32, static_cast<uint16_t>(tc + 7u))); // samples
                record_alu_write(tmp);
                const ir3::SyncFlags s_smp = prepare_reads({lx, tmp, samp_r}, 3u);
                out_shader->code.push_back(ir3::emit_cat3(
                    ir3::Cat3Op::MadU24, lx, lx, tmp, samp_r, false, s_smp));
                record_alu_write(lx);
                // byte_off = sample_idx * ib_stride + ins.offset_bytes
                out_shader->code.push_back(ir3::emit_mov_const(
                    tmp, ir3::DataType::U32, static_cast<uint16_t>(tc + 6u))); // ib_stride
                record_alu_write(tmp);
                const ir3::Reg off_r = ly;
                out_shader->code.push_back(ir3::emit_mov_imm(
                    off_r, ir3::DataType::U32, static_cast<uint32_t>(ins.offset_bytes)));
                record_alu_write(off_r);
                const ir3::SyncFlags s_boff = prepare_reads({lx, tmp, off_r}, 3u);
                out_shader->code.push_back(ir3::emit_cat3(
                    ir3::Cat3Op::MadU24, lx, lx, tmp, off_r, false, s_boff));
                record_alu_write(lx);

                if (is_compute_lm) {
                    // On-chip Local Memory (`ldl`/`stl`): lm_off = min(byte_off + lm_ib_base, lm_ib_sink).
                    // Runtime reserves a 16-byte scratch sink at `c[tc+5]` inside 32 KiB LM so OOB
                    // accesses clamp branchlessly without branchstack pressure or SMMU faults.
                    // Opt 4B-1 (V35.7): Vectorize contiguous 2/4-element f16/u16/f32/u32 imageblock
                    // reads/writes at the same pixel coord into a single `ldl/stl ..., 2/4`!
                    uint32_t vec_n = 1u;
                    std::array<const Inst*, 4> v_ins{};
                    std::array<ir3::Reg, 4> v_dst{};
                    v_ins[0] = &ins;
                    if (!is_write) v_dst[0] = dst_p->reg;
                    if (!ins.flag) {
                        const bool is_h = is_write ? is_half_type(ins.type) : dst_p->reg.is_half();
                        const int32_t elem_b = is_h ? 2 : 4;
                        const size_t coord_base = is_write ? 1u : 0u;
                        RegMask v_dst_mask = is_write ? RegMask{} : mask_for_reg(dst_p->reg);
                        uint32_t run = 1u;
                        for (uint32_t b = 1u; b < 4u && (idx + b) < fn.insts.size(); ++b) {
                            if (inst_to_bb[idx + b] != cur_bb_idx) break;
                            const Inst& cand = fn.insts[idx + b];
                            if (cand.dead || cand.op != ins.op || cand.flag) break;
                            if (cand.offset_bytes != ins.offset_bytes + static_cast<int32_t>(b) * elem_b) break;
                            if (cand.operands.size() != ins.operands.size()) break;
                            bool same_coords = true;
                            for (size_t oi = coord_base; oi < ins.operands.size(); ++oi) {
                                if (cand.operands[oi] != ins.operands[oi]) {
                                    same_coords = false;
                                    break;
                                }
                            }
                            if (!same_coords) break;
                            if (!is_write) {
                                const RegAlloc* cdp = get_dst_alloc(cand.id);
                                if (!cdp || cdp->reg.is_half() != is_h) break;
                                const RegMask cdm = mask_for_reg(cdp->reg);
                                if (v_dst_mask.intersects(cdm)) break;
                                bool coord_dep = false;
                                for (size_t oi = coord_base; oi < cand.operands.size(); ++oi) {
                                    for (uint32_t a = 0u; a < run; ++a) {
                                        if (cand.operands[oi] == v_ins[a]->id) coord_dep = true;
                                    }
                                }
                                if (coord_dep) break;
                                v_dst[run] = cdp->reg;
                                v_dst_mask.or_with(cdm);
                            } else {
                                if (cand.operands.empty() || is_half_type(cand.type) != is_h) break;
                            }
                            v_ins[run] = &cand;
                            ++run;
                        }
                        // A750 ldl/stl support 1, 2, 3, or 4 elements; coalesce 4 or 2 (or 3).
                        if (run >= 2u) {
                            bool direct_contig = false;
                            if (!is_write) {
                                direct_contig = true;
                                for (uint32_t b = 1u; b < run; ++b) {
                                    if (v_dst[b].encoded_id() != v_dst[0].encoded_id() + b) {
                                        direct_contig = false;
                                        break;
                                    }
                                }
                            }
                            const RegMask check_busy = inst_live_mask[cur_idx]
                                                           .combined(cur_inst_const_mask)
                                                           .combined(cur_inst_temp_mask)
                                                           .combined(v_dst_mask);
                            const bool can_alloc_v4 =
                                is_h ? find_half_vec4(check_busy).has_value()
                                     : find_full_vec4(check_busy, prefer_high).has_value();
                            if (direct_contig || can_alloc_v4) {
                                vec_n = run;
                                if (!is_write) cur_inst_temp_mask.or_with(v_dst_mask);
                            }
                        }
                    }

                    const ir3::SyncFlags s_base = prepare_reads({lx}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::AddU, lx, ir3::MultiSrc::from_gpr(lx),
                        ir3::MultiSrc::from_const(static_cast<uint16_t>(tc + 4u)), true, false,
                        ir3::Cond::Lt, s_base));
                    record_alu_write(lx);
                    const ir3::SyncFlags s_lim = prepare_reads({lx}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::MinU, lx, ir3::MultiSrc::from_gpr(lx),
                        ir3::MultiSrc::from_const(static_cast<uint16_t>(tc + 5u)), true, false,
                        ir3::Cond::Lt, s_lim));
                    record_alu_write(lx);
                    if (!is_write) {
                        const bool is_h = dst_p->reg.is_half();
                        const ir3::DataType lm_dt =
                            ins.flag ? (is_h ? ir3::DataType::U8 : ir3::DataType::U8_32)
                                     : (is_h ? ir3::DataType::U16 : ir3::DataType::U32);
                        bool direct_contig = (vec_n == 1u);
                        if (vec_n > 1u) {
                            direct_contig = true;
                            for (uint32_t b = 1u; b < vec_n; ++b) {
                                if (v_dst[b].encoded_id() != v_dst[0].encoded_id() + b) {
                                    direct_contig = false;
                                    break;
                                }
                            }
                        }
                        const ir3::Reg ld_base = direct_contig ? v_dst[0] : alloc_temp_vec4(is_h);
                        // MERGEDREGS=1 hardware rule: Cat6 `ldl` destination range MUST NOT overlap
                        // its own 32-bit LM address source register (e.g. `hr2.x..w` overlaps `r1.y`
                        // = half slots 10..11!). Copy `lx` to a non-overlapping full register first.
                        RegMask ld_dst_mask{};
                        for (uint32_t b = 0u; b < vec_n; ++b) {
                            const uint8_t eid = static_cast<uint8_t>(ld_base.encoded_id() + b);
                            const ir3::Reg rb = is_h ? ir3::make_half_reg(eid >> 2u, eid & 3u)
                                                     : ir3::make_full_reg(eid >> 2u, eid & 3u);
                            ld_dst_mask.or_with(mask_for_reg(rb));
                        }
                        ir3::Reg ld_addr = lx;
                        if (ld_dst_mask.intersects(mask_for_reg(lx))) {
                            cur_inst_temp_mask.or_with(ld_dst_mask);
                            ld_addr = alloc_temp_scalar(false);
                            const ir3::SyncFlags sm_addr = prepare_reads({lx}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(
                                ld_addr, ir3::DataType::U32, lx, ir3::DataType::U32, sm_addr));
                            record_alu_write(ld_addr);
                        }
                        const ir3::SyncFlags sync_ld = prepare_cat56_reads({ld_addr});
                        out_shader->code.push_back(
                            ir3::emit_ldl_imm(ld_base, ld_addr, 0, lm_dt, static_cast<uint8_t>(vec_n), sync_ld));
                        for (uint32_t b = 0u; b < vec_n; ++b) {
                            const uint8_t eid = static_cast<uint8_t>(ld_base.encoded_id() + b);
                            const ir3::Reg rb = is_h ? ir3::make_half_reg(eid >> 2u, eid & 3u)
                                                     : ir3::make_full_reg(eid >> 2u, eid & 3u);
                            record_alu_write(rb, HazardKind::Ss);
                        }
                        if (!direct_contig) {
                            for (uint32_t b = 0u; b < vec_n; ++b) {
                                const uint8_t eid = static_cast<uint8_t>(ld_base.encoded_id() + b);
                                const ir3::Reg rb = is_h ? ir3::make_half_reg(eid >> 2u, eid & 3u)
                                                         : ir3::make_full_reg(eid >> 2u, eid & 3u);
                                const ir3::SyncFlags sm = prepare_reads({rb}, 3u);
                                out_shader->code.push_back(ir3::emit_mov_gpr(v_dst[b], lm_dt, rb, lm_dt, sm));
                                record_alu_write(v_dst[b]);
                            }
                        }
                    } else {
                        std::array<ir3::Reg, 4> vrs{};
                        for (uint32_t b = 0u; b < vec_n; ++b) {
                            const uint32_t op0 = v_ins[b]->operands[0];
                            const ValueType vty = val_types.count(op0) ? val_types.at(op0) : v_ins[b]->type;
                            vrs[b] = coerce_reg_width(ensure_gpr(op0, vty), v_ins[b]->type);
                        }
                        const bool is_h = vrs[0].is_half();
                        const ir3::DataType lm_dt =
                            ins.flag ? (is_h ? ir3::DataType::U8 : ir3::DataType::U8_32)
                                     : (is_h ? ir3::DataType::U16 : ir3::DataType::U32);
                        bool direct_contig = true;
                        for (uint32_t b = 1u; b < vec_n; ++b) {
                            if (vrs[b].is_half() != is_h ||
                                vrs[b].encoded_id() != vrs[0].encoded_id() + b) {
                                direct_contig = false;
                                break;
                            }
                        }
                        ir3::Reg st_base = vrs[0];
                        std::vector<ir3::Reg> st_srcs;
                        st_srcs.reserve(1u + vec_n);
                        st_srcs.push_back(lx);
                        if (!direct_contig) {
                            st_base = alloc_temp_vec4(is_h);
                            for (uint32_t b = 0u; b < vec_n; ++b) {
                                const uint8_t eid = static_cast<uint8_t>(st_base.encoded_id() + b);
                                const ir3::Reg rb = is_h ? ir3::make_half_reg(eid >> 2u, eid & 3u)
                                                         : ir3::make_full_reg(eid >> 2u, eid & 3u);
                                const ir3::SyncFlags sm = prepare_reads({vrs[b]}, 3u);
                                out_shader->code.push_back(ir3::emit_mov_gpr(rb, lm_dt, vrs[b], lm_dt, sm));
                                record_alu_write(rb);
                                st_srcs.push_back(rb);
                            }
                        } else {
                            for (uint32_t b = 0u; b < vec_n; ++b) st_srcs.push_back(vrs[b]);
                        }
                        const ir3::SyncFlags sync_st = prepare_cat56_reads(st_srcs);
                        out_shader->code.push_back(
                            ir3::emit_stl_imm(lx, 0, st_base, lm_dt, static_cast<uint8_t>(vec_n), sync_st));
                        pending_stg_sync = true;
                    }
                    if (vec_n > 1u) {
                        idx += static_cast<size_t>(vec_n - 1u);
                    }
                    ++out_shader->stats.mem_ops;
                    break;
                }

                // Tile / Fragment GMEM/Sysmem path:
                // (addr_lo, addr_hi) = uint64(ib_va_lo, ib_va_hi) + byte_off (with 64-bit carry!)
                const auto [addr_lo, addr_hi] = alloc_temp_vec2();
                const ir3::SyncFlags s_va = prepare_reads({lx}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::AddU, addr_lo, ir3::MultiSrc::from_gpr(lx),
                    ir3::MultiSrc::from_const(static_cast<uint16_t>(tc + 4u)), true, false,
                    ir3::Cond::Lt, s_va));
                record_alu_write(addr_lo);
                const ir3::SyncFlags s_car = prepare_reads({addr_lo, lx}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::CmpsU, tmp, ir3::MultiSrc::from_gpr(addr_lo),
                    ir3::MultiSrc::from_gpr(lx), true, false, ir3::Cond::Lt, s_car));
                record_alu_write(tmp);
                const ir3::SyncFlags s_hi = prepare_reads({tmp}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::AddU, addr_hi, ir3::MultiSrc::from_gpr(tmp),
                    ir3::MultiSrc::from_const(static_cast<uint16_t>(tc + 5u)), true, false,
                    ir3::Cond::Lt, s_hi));
                record_alu_write(addr_hi);
                const ir3::DataType dt = ins.flag ? ir3::DataType::U8 : to_ir3_type(ins.type);
                // Hardware null-base guard (`(ib_va_lo | ib_va_hi) == 0`): accepts both on-chip
                // GMEM (`0x01000000`, hi==0 && lo!=0) and Sysmem BOs (`>= 0x100000000`) while
                // guaranteeing unmapped `ib_va == 0` can never fault SMMU at `far=0x0`.
                if (!is_write) {
                    out_shader->code.push_back(ir3::emit_mov_imm(dst_p->reg, to_ir3_type(ins.type), 0u));
                    record_alu_write(dst_p->reg);
                }
                out_shader->code.push_back(ir3::emit_mov_const(
                    tmp, ir3::DataType::U32, static_cast<uint16_t>(tc + 4u)));
                record_alu_write(tmp);
                const ir3::SyncFlags s_or = prepare_reads({tmp}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::OrB, tmp, ir3::MultiSrc::from_gpr(tmp),
                    ir3::MultiSrc::from_const(static_cast<uint16_t>(tc + 5u)), true, false,
                    ir3::Cond::Lt, s_or));
                record_alu_write(tmp);
                const ir3::Reg p0x = ir3::make_p0_reg(0u);
                const ir3::SyncFlags s_nz = prepare_reads({tmp}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(tmp),
                    ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Eq, s_nz));
                record_alu_write(p0x);
                (void)prepare_reads({p0x}, 6u);
                const size_t ib_br_idx = out_shader->code.size();
                out_shader->code.push_back(ir3::emit_br(0u, 0, false));
                ++cycle;
                mark_block_boundary();
                if (!is_write) {
                    ir3::SyncFlags sync_ld = prepare_reads({addr_lo, addr_hi}, 6u);
                    if (sync_ld.ss) {
                        out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                        ++cycle;
                        sync_ld.ss = false;
                    }
                    out_shader->code.push_back(ir3::emit_ldg_imm(dst_p->reg, addr_lo, 0, dt, 1u, sync_ld));
                    record_alu_write(dst_p->reg, HazardKind::Sy);
                } else {
                    const ValueType vty = val_types.count(ins.operands[0]) ? val_types.at(ins.operands[0]) : ins.type;
                    const ir3::Reg vr = coerce_reg_width(ensure_gpr(ins.operands[0], vty), ins.type);
                    ir3::SyncFlags sync_st = prepare_reads({addr_lo, addr_hi, vr}, 6u);
                    if (sync_st.ss) {
                        out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                        ++cycle;
                        sync_st.ss = false;
                    }
                    out_shader->code.push_back(ir3::emit_stg_imm(addr_lo, 0, vr, dt, 1u, sync_st));
                    ++cycle;
                    pending_stg_sync = true;
                }
                const int32_t ib_rel = static_cast<int32_t>(out_shader->code.size() - ib_br_idx);
                out_shader->code[ib_br_idx] = ir3::emit_br(0u, ib_rel, false);
                jp_insn_indices.push_back(out_shader->code.size());
                mark_block_boundary();
                ++out_shader->stats.mem_ops;
                break;
            }

            case Op::AtomicGlobal:
            case Op::AtomicLocal: {
                const bool is_global = (ins.op == Op::AtomicGlobal);
                const ir3::AtomicOp aop =
                    (ins.comp >= 0x10u && ins.comp <= 0x1au)
                        ? static_cast<ir3::AtomicOp>(ins.comp)
                        : ir3::AtomicOp::Add;
                const bool is_cas = (aop == ir3::AtomicOp::CmpXchg);
                if (!need_ops(is_cas ? 3u : 2u)) break;

                AtomicTypeMode tmode = static_cast<AtomicTypeMode>(ins.subop & 0x3u);
                if (ins.subop == 0u) {
                    if (ins.type == ValueType::I32) tmode = AtomicTypeMode::S32;
                    else if (ins.type == ValueType::F32) tmode = AtomicTypeMode::F32;
                    else if (ins.type == ValueType::Ptr64) tmode = AtomicTypeMode::U64;
                }
                const bool is_u64 = (tmode == AtomicTypeMode::U64);
                if (!is_global && is_u64) {
                    // Adreno `atomic.*.l` uses `#type` where code 6 is `u8` (NOT `u64`), and Metal 3.2
                    // does not support 64-bit threadgroup atomics — fail cleanly instead of silently
                    // emitting a corrupt 8-bit local atomic.
                    if (missing_err.empty()) {
                        missing_err =
                            "unsupported 64-bit threadgroup atomic (Op::AtomicLocal U64) in shader " +
                            fn.name + " (Adreno atomic.*.l has no hardware u64 mode)";
                    }
                    break;
                }
                const bool is_f32_cas_loop =
                    (tmode == AtomicTypeMode::F32) &&
                    (aop == ir3::AtomicOp::Add || aop == ir3::AtomicOp::Sub ||
                     aop == ir3::AtomicOp::Min || aop == ir3::AtomicOp::Max);
                const uint8_t type_code =
                    (tmode == AtomicTypeMode::S32) ? 5u
                    : is_u64                       ? 6u
                                                   : 3u;
                const HazardKind atomic_hk = is_global ? HazardKind::Sy : HazardKind::Ss;

                const RegAlloc* dst_p = (ins.type != ValueType::Void || has_multi_def_lanes(ins))
                                            ? get_dst_alloc(ins.id)
                                            : nullptr;
                const bool dst_is_v4 = (dst_p && var_class.count(ins.id) &&
                                        var_class.at(ins.id) == VarClass::FullVec4);
                ir3::Reg dst_lo = dst_p ? dst_p->reg : alloc_temp_scalar(false);
                ir3::Reg dst_hi{};
                bool has_dst_hi = false;
                if (is_u64) {
                    if (dst_p && ins.vector_defs[1] != 0u && allocs.count(ins.vector_defs[1])) {
                        dst_hi = allocs.at(ins.vector_defs[1]).reg;
                        has_dst_hi = true;
                    } else if (dst_is_v4) {
                        dst_hi = ir3::make_full_reg(dst_p->reg.num, static_cast<uint8_t>((dst_p->reg.comp + 1u) & 3u));
                        has_dst_hi = true;
                    } else if (dst_p && dst_p->hi_reg.encoded_id() == static_cast<uint8_t>(dst_p->reg.encoded_id() + 1u)) {
                        dst_hi = dst_p->hi_reg;
                        has_dst_hi = true;
                    } else {
                        dst_hi = alloc_temp_scalar(false);
                    }
                }
                RegMask dst_mask = is_u64 ? mask_for_ptr(dst_lo, dst_hi) : mask_for_reg(dst_lo);
                if (is_cas && ins.flag) {
                    const uint32_t ok_vid_pre = is_u64 ? ins.vector_defs[2] : ins.vector_defs[1];
                    if (ok_vid_pre != 0u && allocs.count(ok_vid_pre)) {
                        dst_mask.or_with(mask_for_reg(allocs.at(ok_vid_pre).reg));
                    }
                }
                // Prevent any packed address/data temp from overlapping destination registers.
                cur_inst_temp_mask.or_with(dst_mask);

                // Prepare address register(s) (64-bit pointer for global, 32-bit LM offset for local).
                std::vector<ir3::Reg> a_srcs;
                ir3::Reg addr_base{};
                ir3::Reg addr_hi{};
                if (is_global) {
                    bool ptr_ok = false;
                    const RegAlloc ptr = ensure_ptr_val(ins.operands[0], &ptr_ok);
                    if (!ptr_ok) break;
                    if (ptr.hi_reg.encoded_id() == static_cast<uint8_t>(ptr.reg.encoded_id() + 1u) &&
                        !dst_mask.intersects(mask_for_ptr(ptr.reg, ptr.hi_reg))) {
                        addr_base = ptr.reg;
                        addr_hi = ptr.hi_reg;
                    } else {
                        const auto [alo, ahi] = alloc_temp_vec2();
                        const ir3::SyncFlags s0 = prepare_reads({ptr.reg}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(alo, ir3::DataType::U32, ptr.reg, ir3::DataType::U32, s0));
                        record_alu_write(alo);
                        const ir3::SyncFlags s1 = prepare_reads({ptr.hi_reg}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(ahi, ir3::DataType::U32, ptr.hi_reg, ir3::DataType::U32, s1));
                        record_alu_write(ahi);
                        addr_base = alo;
                        addr_hi = ahi;
                    }
                    a_srcs.push_back(addr_base);
                    a_srcs.push_back(addr_hi);
                } else {
                    addr_base = coerce_reg_width(ensure_gpr(ins.operands[0], ValueType::U32), ValueType::U32);
                    if (dst_mask.intersects(mask_for_reg(addr_base))) {
                        const ir3::Reg atmp = alloc_temp_scalar(false);
                        const ir3::SyncFlags sa = prepare_reads({addr_base}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(atmp, ir3::DataType::U32, addr_base, ir3::DataType::U32, sa));
                        record_alu_write(atmp);
                        addr_base = atmp;
                    }
                    a_srcs.push_back(addr_base);
                }

                // Float32 Add/Sub/Min/Max lowered via hardware CAS loop (`atomic.{g,l}.cmpxchg` + FP32 ALU).
                if (is_f32_cas_loop) {
                    const ir3::Reg val_f = coerce_reg_width(ensure_gpr(ins.operands[1], ValueType::F32), ValueType::F32);
                    const ir3::Reg cur = alloc_temp_scalar(false);
                    const ir3::Reg next_f = alloc_temp_scalar(false);
                    const ir3::Reg old_r = alloc_temp_scalar(false);
                    const ir3::Reg done = alloc_temp_scalar(false);
                    const ir3::Reg one = alloc_temp_scalar(false);
                    const ir3::Reg ok_r = alloc_temp_scalar(false);
                    const auto [cas_des, cas_exp] = alloc_temp_vec2();
                    const ir3::Reg p0x = ir3::make_p0_reg(0u);

                    out_shader->code.push_back(ir3::emit_mov_imm(cur, ir3::DataType::U32, 0u));
                    record_alu_write(cur);
                    out_shader->code.push_back(ir3::emit_mov_imm(done, ir3::DataType::U32, 0u));
                    record_alu_write(done);
                    out_shader->code.push_back(ir3::emit_mov_imm(one, ir3::DataType::U32, 1u));
                    record_alu_write(one);
                    size_t null_br_idx = 0u;
                    if (is_global) {
                        const ir3::SyncFlags s_nhi = prepare_reads({addr_hi}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(addr_hi),
                            ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Eq, s_nhi));
                        record_alu_write(p0x);
                        (void)prepare_reads({p0x}, 6u);
                        flush_alu_delay_for_branch();
                        null_br_idx = out_shader->code.size();
                        out_shader->code.push_back(ir3::emit_br(0u, 0, false));
                        ++cycle;
                        mark_block_boundary();
                    }
                    const ir3::SyncFlags s_ld = prepare_cat56_reads(a_srcs);
                    if (is_global) {
                        out_shader->code.push_back(ir3::emit_ldg_imm(cur, addr_base, 0, ir3::DataType::U32, 1u, s_ld));
                        record_alu_write(cur, HazardKind::Sy);
                    } else {
                        out_shader->code.push_back(ir3::emit_ldl_imm(cur, addr_base, 0, ir3::DataType::U32, 1u, s_ld));
                        record_alu_write(cur, HazardKind::Ss);
                    }
                    const ir3::SyncFlags s_sync_init = prepare_reads({cur}, 3u);
                    if (s_sync_init.sy || s_sync_init.ss) {
                        out_shader->code.push_back(ir3::emit_nop(s_sync_init));
                        ++cycle;
                    }
                    flush_alu_delay_for_branch();

                    const size_t loop_pc = out_shader->code.size();
                    jp_insn_indices.push_back(loop_pc);
                    mark_block_boundary();
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(done),
                        ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Ne));
                    record_alu_write(p0x);
                    (void)prepare_reads({p0x}, 6u);
                    flush_alu_delay_for_branch();
                    const size_t br_skip = out_shader->code.size();
                    out_shader->code.push_back(ir3::emit_br(0u, 0, false));
                    ++cycle;
                    mark_block_boundary();

                    const ir3::SyncFlags s_alu = prepare_reads({cur, val_f}, 3u);
                    if (aop == ir3::AtomicOp::Add) {
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AddF, next_f, ir3::MultiSrc::from_gpr(cur),
                            ir3::MultiSrc::from_gpr(val_f), true, false, ir3::Cond::Lt, s_alu));
                    } else if (aop == ir3::AtomicOp::Sub) {
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AddF, next_f, ir3::MultiSrc::from_gpr(cur),
                            ir3::MultiSrc::from_gpr(val_f, ir3::SrcMod::Neg), true, false, ir3::Cond::Lt, s_alu));
                    } else if (aop == ir3::AtomicOp::Min) {
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::MinF, next_f, ir3::MultiSrc::from_gpr(cur),
                            ir3::MultiSrc::from_gpr(val_f), true, false, ir3::Cond::Lt, s_alu));
                    } else {
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::MaxF, next_f, ir3::MultiSrc::from_gpr(cur),
                            ir3::MultiSrc::from_gpr(val_f), true, false, ir3::Cond::Lt, s_alu));
                    }
                    record_alu_write(next_f);
                    // Hardware `cmpxchg` expects `(desired/new_value, expected_compare)` in `data_reg`!
                    const ir3::SyncFlags s_pack = prepare_reads({next_f, cur}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(cas_des, ir3::DataType::U32, next_f, ir3::DataType::U32, s_pack));
                    record_alu_write(cas_des);
                    out_shader->code.push_back(ir3::emit_mov_gpr(cas_exp, ir3::DataType::U32, cur, ir3::DataType::U32));
                    record_alu_write(cas_exp);
                    std::vector<ir3::Reg> cas_srcs = a_srcs;
                    cas_srcs.push_back(cas_des);
                    cas_srcs.push_back(cas_exp);
                    const ir3::SyncFlags s_cas = prepare_cat56_reads(cas_srcs);
                    if (is_global) {
                        out_shader->code.push_back(ir3::emit_atomic_g(
                            ir3::AtomicOp::CmpXchg, old_r, addr_base, cas_des, 3u, s_cas));
                    } else {
                        out_shader->code.push_back(ir3::emit_atomic_l(
                            ir3::AtomicOp::CmpXchg, old_r, addr_base, cas_des, 3u, s_cas));
                    }
                    record_alu_write(old_r, atomic_hk);
                    const ir3::SyncFlags s_cmp = prepare_reads({old_r, cur}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::CmpsU, ok_r, ir3::MultiSrc::from_gpr(old_r),
                        ir3::MultiSrc::from_gpr(cur), true, false, ir3::Cond::Eq, s_cmp));
                    record_alu_write(ok_r);
                    out_shader->code.push_back(ir3::emit_mov_gpr(cur, ir3::DataType::U32, old_r, ir3::DataType::U32));
                    record_alu_write(cur);
                    const ir3::SyncFlags s_dn = prepare_reads({one, ok_r, done}, 3u);
                    out_shader->code.push_back(ir3::emit_cat3(
                        ir3::Cat3Op::SelB32, done, one, ok_r, done, false, s_dn));
                    record_alu_write(done);
                    flush_alu_delay_for_branch();
                    const size_t after_try = out_shader->code.size();
                    out_shader->code[br_skip] =
                        ir3::emit_br(0u, static_cast<int32_t>(after_try - br_skip), false);
                    jp_insn_indices.push_back(after_try);
                    mark_block_boundary();
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(done),
                        ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Eq));
                    record_alu_write(p0x);
                    (void)prepare_reads({p0x}, 6u);
                    flush_alu_delay_for_branch();
                    const size_t bany_pc = out_shader->code.size();
                    out_shader->code.push_back(ir3::emit_bany(
                        0u, static_cast<int32_t>(loop_pc) - static_cast<int32_t>(bany_pc), false));
                    ++cycle;
                    mark_block_boundary();
                    if (is_global) {
                        const size_t after_null = out_shader->code.size();
                        out_shader->code[null_br_idx] =
                            ir3::emit_br(0u, static_cast<int32_t>(after_null - null_br_idx), false);
                        jp_insn_indices.push_back(after_null);
                        mark_block_boundary();
                    }
                    if (dst_p) {
                        const ir3::SyncFlags sf = prepare_reads({cur}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(
                            dst_lo, ir3::DataType::U32, cur, ir3::DataType::U32, sf));
                        record_alu_write(dst_lo);
                    }
                    pending_stg_sync = true;
                    out_shader->stats.mem_ops += 2u;
                    ++out_shader->stats.fp32_ops;
                    break;
                }

                // Pack data operand(s):
                // CRITICAL A750 hardware contract: `cmpxchg` `data_reg` holds `(desired, expected)`
                // (or `(des_lo, des_hi, exp_lo, exp_hi)` for u64), NOT `(expected, desired)`!
                ir3::Reg data_base{};
                ir3::Reg saved_exp_lo{}, saved_exp_hi{};
                if (is_u64) {
                    auto read_u64_pair = [&](size_t op_idx, ir3::Reg& lo_out, ir3::Reg& hi_out) -> bool {
                        if (op_idx >= ins.operands.size()) return false;
                        const uint32_t vid = ins.operands[op_idx];
                        const bool is_ptr_op = (val_types.count(vid) && val_types.at(vid) == ValueType::Ptr64);
                        if (is_ptr_op) {
                            bool ok = false;
                            const RegAlloc p = ensure_ptr_val(vid, &ok);
                            if (!ok) return false;
                            lo_out = p.reg;
                            hi_out = p.hi_reg;
                            return true;
                        }
                        if (op_idx + 1u >= ins.operands.size()) return false;
                        lo_out = coerce_reg_width(ensure_gpr(ins.operands[op_idx], ValueType::U32), ValueType::U32);
                        hi_out = coerce_reg_width(ensure_gpr(ins.operands[op_idx + 1u], ValueType::U32), ValueType::U32);
                        return true;
                    };
                    if (is_cas) {
                        const bool split_ops = (ins.operands.size() >= 5u);
                        ir3::Reg exp_lo{}, exp_hi{}, des_lo{}, des_hi{};
                        if (!read_u64_pair(1u, exp_lo, exp_hi) ||
                            !read_u64_pair(split_ops ? 3u : 2u, des_lo, des_hi)) {
                            break;
                        }
                        const auto dvec = alloc_temp_vecN(4u);
                        const std::array<ir3::Reg, 4> vals = {des_lo, des_hi, exp_lo, exp_hi};
                        for (size_t k = 0u; k < 4u; ++k) {
                            const ir3::SyncFlags sk = prepare_reads({vals[k]}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(
                                dvec[k], ir3::DataType::U32, vals[k], ir3::DataType::U32, sk));
                            record_alu_write(dvec[k]);
                            a_srcs.push_back(dvec[k]);
                        }
                        // Use copied dvec[2..3] so cmpxchg.weak compare never reads a clobbered exp_lo/exp_hi.
                        saved_exp_lo = dvec[2];
                        saved_exp_hi = dvec[3];
                        data_base = dvec[0];
                    } else {
                        ir3::Reg val_lo{}, val_hi{};
                        if (!read_u64_pair(1u, val_lo, val_hi)) break;
                        const auto [d0, d1] = alloc_temp_vec2();
                        const ir3::SyncFlags s0 = prepare_reads({val_lo}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(d0, ir3::DataType::U32, val_lo, ir3::DataType::U32, s0));
                        record_alu_write(d0);
                        const ir3::SyncFlags s1 = prepare_reads({val_hi}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(d1, ir3::DataType::U32, val_hi, ir3::DataType::U32, s1));
                        record_alu_write(d1);
                        data_base = d0;
                        a_srcs.push_back(d0);
                        a_srcs.push_back(d1);
                    }
                } else if (is_cas) {
                    const ir3::Reg exp_r = coerce_reg_width(ensure_gpr(ins.operands[1], ValueType::U32), ValueType::U32);
                    const ir3::Reg des_r = coerce_reg_width(ensure_gpr(ins.operands[2], ValueType::U32), ValueType::U32);
                    const auto [d0, d1] = alloc_temp_vec2();
                    const ir3::SyncFlags sd0 = prepare_reads({des_r}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(d0, ir3::DataType::U32, des_r, ir3::DataType::U32, sd0));
                    record_alu_write(d0);
                    const ir3::SyncFlags sd1 = prepare_reads({exp_r}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(d1, ir3::DataType::U32, exp_r, ir3::DataType::U32, sd1));
                    record_alu_write(d1);
                    saved_exp_lo = d1;
                    data_base = d0;
                    a_srcs.push_back(d0);
                    a_srcs.push_back(d1);
                } else {
                    data_base = coerce_reg_width(ensure_gpr(ins.operands[1], ValueType::U32), ValueType::U32);
                    if (dst_mask.intersects(mask_for_reg(data_base))) {
                        const ir3::Reg dtmp = alloc_temp_scalar(false);
                        const ir3::SyncFlags sd = prepare_reads({data_base}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(dtmp, ir3::DataType::U32, data_base, ir3::DataType::U32, sd));
                        record_alu_write(dtmp);
                        data_base = dtmp;
                    }
                    a_srcs.push_back(data_base);
                }

                // Ensure atomic destination is 2 consecutive full regs for U64.
                const bool need_u64_dst_copy =
                    is_u64 && (dst_hi.encoded_id() != static_cast<uint8_t>(dst_lo.encoded_id() + 1u) ||
                               dst_lo.is_half() || dst_hi.is_half());
                ir3::Reg hw_dst_lo = dst_lo;
                ir3::Reg hw_dst_hi = dst_hi;
                if (need_u64_dst_copy) {
                    const auto [p0, p1] = alloc_temp_vec2();
                    hw_dst_lo = p0;
                    hw_dst_hi = p1;
                }

                if (is_global) {
                    // Hardware `ptr_hi == 0` guard: pre-zero destination and skip `atomic.g` when
                    // an optional writable `device atomic*` buffer is unbound (`va == 0`).
                    out_shader->code.push_back(ir3::emit_mov_imm(hw_dst_lo, ir3::DataType::U32, 0u));
                    record_alu_write(hw_dst_lo);
                    if (is_u64) {
                        out_shader->code.push_back(ir3::emit_mov_imm(hw_dst_hi, ir3::DataType::U32, 0u));
                        record_alu_write(hw_dst_hi);
                    }
                    const ir3::Reg p0x = ir3::make_p0_reg(0u);
                    const ir3::SyncFlags s_ahi = prepare_reads({addr_hi}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(addr_hi),
                        ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Eq, s_ahi));
                    record_alu_write(p0x);
                    (void)prepare_reads({p0x}, 6u);
                    const size_t ag_br_idx = out_shader->code.size();
                    out_shader->code.push_back(ir3::emit_br(0u, 0, false));
                    ++cycle;
                    mark_block_boundary();
                    const ir3::SyncFlags sync_a = prepare_cat56_reads(a_srcs);
                    out_shader->code.push_back(ir3::emit_atomic_g(aop, hw_dst_lo, addr_base, data_base, type_code, sync_a));
                    for (const ir3::Reg r : a_srcs) {
                        pending_tex_war_mask.or_with(mask_for_reg(r));
                    }
                    record_alu_write(hw_dst_lo, atomic_hk);
                    if (is_u64) {
                        record_alu_write(hw_dst_hi, atomic_hk);
                    }
                    const int32_t ag_rel = static_cast<int32_t>(out_shader->code.size() - ag_br_idx);
                    out_shader->code[ag_br_idx] = ir3::emit_br(0u, ag_rel, false);
                    jp_insn_indices.push_back(out_shader->code.size());
                    mark_block_boundary();
                } else {
                    const ir3::SyncFlags sync_a = prepare_cat56_reads(a_srcs);
                    out_shader->code.push_back(ir3::emit_atomic_l(aop, hw_dst_lo, addr_base, data_base, type_code, sync_a));
                    record_alu_write(hw_dst_lo, atomic_hk);
                    if (is_u64) {
                        record_alu_write(hw_dst_hi, atomic_hk);
                    }
                }
                if (need_u64_dst_copy) {
                    const ir3::SyncFlags sc = prepare_reads({hw_dst_lo, hw_dst_hi}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(dst_lo, ir3::DataType::U32, hw_dst_lo, ir3::DataType::U32, sc));
                    record_alu_write(dst_lo);
                    if (has_dst_hi) {
                        out_shader->code.push_back(ir3::emit_mov_gpr(dst_hi, ir3::DataType::U32, hw_dst_hi, ir3::DataType::U32));
                        record_alu_write(dst_hi);
                    }
                }
                // `cmpxchg.weak` (`ins.flag == true`): also produce success boolean in vector_defs[1] (32b) or [2] (u64).
                if (is_cas && ins.flag) {
                    const uint32_t ok_vid = is_u64 ? ins.vector_defs[2] : ins.vector_defs[1];
                    if (ok_vid != 0u && allocs.count(ok_vid)) {
                        const ir3::Reg ok_dst = allocs.at(ok_vid).reg;
                        const ir3::Reg out_u = ok_dst.is_half() ? alloc_temp_scalar(false) : ok_dst;
                        if (is_u64) {
                            const ir3::Reg eq_lo = alloc_temp_scalar(false);
                            const ir3::Reg eq_hi = alloc_temp_scalar(false);
                            const ir3::SyncFlags s0 = prepare_reads({hw_dst_lo, hw_dst_hi, saved_exp_lo, saved_exp_hi}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::CmpsU, eq_lo, ir3::MultiSrc::from_gpr(hw_dst_lo),
                                ir3::MultiSrc::from_gpr(saved_exp_lo), true, false, ir3::Cond::Eq, s0));
                            record_alu_write(eq_lo);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::CmpsU, eq_hi, ir3::MultiSrc::from_gpr(hw_dst_hi),
                                ir3::MultiSrc::from_gpr(saved_exp_hi), true, false, ir3::Cond::Eq));
                            record_alu_write(eq_hi);
                            const ir3::SyncFlags s1 = prepare_reads({eq_lo, eq_hi}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::AndB, out_u, ir3::MultiSrc::from_gpr(eq_lo),
                                ir3::MultiSrc::from_gpr(eq_hi), true, false, ir3::Cond::Lt, s1));
                            record_alu_write(out_u);
                        } else {
                            const ir3::SyncFlags s0 = prepare_reads({hw_dst_lo, saved_exp_lo}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::CmpsU, out_u, ir3::MultiSrc::from_gpr(hw_dst_lo),
                                ir3::MultiSrc::from_gpr(saved_exp_lo), true, false, ir3::Cond::Eq, s0));
                            record_alu_write(out_u);
                        }
                        if (ok_dst.is_half()) {
                            const ir3::SyncFlags sc = prepare_reads({out_u}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(
                                ok_dst, ir3::DataType::U16, out_u, ir3::DataType::U32, sc));
                            record_alu_write(ok_dst);
                        }
                    }
                }
                pending_stg_sync = true;
                ++out_shader->stats.mem_ops;
                break;
            }

            case Op::TexGather:
            case Op::TexSampleEx:
            case Op::TexFetchEx:
            case Op::TexQueryEx: {
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                const ir3::Reg dst_base = dst_p->reg;
                const bool dst_h = dst_base.is_half();
                const uint8_t tf = ins.tex_flags;
                const bool is_array = (tf & kTexFlagArray) != 0u;
                const bool is_3d = (tf & kTexFlag3D) != 0u;
                const bool is_shadow = (tf & kTexFlagShadow) != 0u;
                const bool has_offset = (tf & kTexFlagOffset) != 0u;
                const bool has_bias = (tf & kTexFlagBias) != 0u;
                const bool has_lod = (tf & kTexFlagLod) != 0u;
                const bool has_grad = (tf & kTexFlagGrad) != 0u;
                const bool is_bindless = (tf & kTexFlagBindless) != 0u;

                // Handle Cat6 `resinfo.b` UAV dimension query separately (`(ss)` producer).
                if (ins.op == Op::TexQueryEx &&
                    static_cast<TexQuerySubOp>(ins.subop) == TexQuerySubOp::ResInfo) {
                    const uint8_t dims = is_3d ? 3u : (is_array ? 3u : 2u);
                    uint8_t uav_slot_or_reg = static_cast<uint8_t>(
                        (fn.stage == ShaderStage::Tile) ? (8u + ins.slot) : ins.slot);
                    uint8_t mode = 0u;
                    uint8_t base = 0u;
                    std::vector<ir3::Reg> rsrcs;
                    if (is_bindless) {
                        base = ins.slot & 7u;
                        if (!ins.operands.empty()) {
                            const ir3::Reg ureg = coerce_reg_width(ensure_gpr(ins.operands.back(), ValueType::U32), ValueType::U32);
                            uav_slot_or_reg = ureg.encoded_id();
                            mode = 1u; // uniform GPR
                            rsrcs.push_back(ureg);
                        } else {
                            uav_slot_or_reg = ins.aux_slot;
                            mode = 0u; // imm
                        }
                    }
                    const ir3::SyncFlags s_ri = prepare_cat56_reads(rsrcs);
                    const ir3::Reg hw_dst = dst_h ? alloc_temp_vec4(false) : dst_base;
                    out_shader->code.push_back(ir3::emit_resinfo_b(
                        hw_dst, uav_slot_or_reg, dims, is_bindless, mode, base, s_ri));
                    for (uint8_t c = 0u; c < 4u; ++c) {
                        record_alu_write(ir3::make_full_reg(hw_dst.num, c), HazardKind::Ss);
                    }
                    if (dst_h) {
                        for (uint8_t c = 0u; c < 4u; ++c) {
                            const ir3::Reg s = ir3::make_full_reg(hw_dst.num, c);
                            const ir3::Reg d = ir3::make_half_reg(dst_base.num, c);
                            const ir3::SyncFlags sc = prepare_reads({s}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(d, ir3::DataType::U16, s, ir3::DataType::U32, sc));
                            record_alu_write(d);
                        }
                    }
                    ++out_shader->stats.mem_ops;
                    break;
                }

                const uint8_t dim = (ins.subop >= 1u && ins.subop <= 3u && ins.op != Op::TexQueryEx)
                                        ? ins.subop
                                        : (is_3d ? 3u : 2u);
                ir3::Cat5TexDesc desc{};
                desc.dst = dst_base;
                desc.dst_type = to_ir3_type(ins.type);
                desc.wrmask = 0xfu;
                desc.tex_idx = ins.slot;
                desc.samp_idx = ins.aux_slot;
                desc.is_3d = is_3d;
                desc.is_array = is_array;
                desc.is_shadow = is_shadow;
                desc.has_offset = has_offset;
                desc.bindless = is_bindless;
                desc.src_full = true;

                std::vector<ir3::Reg> all_srcs;
                size_t op_limit = ins.operands.size();
                if (is_bindless) {
                    // Determine expected non-bindless operand count so trailing bindless index operand(s)
                    // (1 packed/tex-only operand OR 2 separate (tex_idx, samp_idx) operands) are cleanly
                    // distinguished from immediate bindless mode (DESC_MODE=6, 0 trailing operands).
                    size_t base_ops = 0u;
                    if (ins.op == Op::TexQueryEx) {
                        const TexQuerySubOp qsub_b = static_cast<TexQuerySubOp>(ins.subop);
                        if (qsub_b == TexQuerySubOp::GetSize) base_ops = 1u;
                        else if (qsub_b == TexQuerySubOp::GetLod) base_ops = is_3d ? 3u : 2u;
                        else base_ops = 0u;
                    } else if (ins.op == Op::TexFetchEx) {
                        base_ops = static_cast<size_t>(dim) + (is_array ? 1u : 0u) +
                                   ((ins.flag || has_lod) ? 1u : 0u);
                    } else {
                        base_ops = static_cast<size_t>(dim) + (is_array ? 1u : 0u) +
                                   (is_shadow ? 1u : 0u);
                        if (ins.op == Op::TexSampleEx) {
                            if ((has_lod || has_bias) && !has_grad) base_ops += 1u;
                            if (has_grad) base_ops += static_cast<size_t>(dim) * 2u;
                        }
                        if (has_offset) base_ops += static_cast<size_t>(dim);
                    }
                    const size_t extra_ops = (op_limit > base_ops) ? (op_limit - base_ops) : 0u;
                    if (extra_ops >= 1u) {
                        desc.base = ins.slot & 7u;
                        desc.desc_mode = (ins.op != Op::TexFetchEx && ins.flag) ? 2u : 5u; // 2=nonuniform, 5=uniform
                        const auto [b_tex, b_samp] = alloc_temp_vec2();
                        if (extra_ops >= 2u) {
                            const ir3::Reg t_src = coerce_reg_width(
                                ensure_gpr(ins.operands[op_limit - 2u], ValueType::U32), ValueType::U32);
                            const ir3::Reg s_src = coerce_reg_width(
                                ensure_gpr(ins.operands[op_limit - 1u], ValueType::U32), ValueType::U32);
                            const ir3::SyncFlags st = prepare_reads({t_src}, 3u);
                            out_shader->code.push_back(
                                ir3::emit_mov_gpr(b_tex, ir3::DataType::U32, t_src, ir3::DataType::U32, st));
                            record_alu_write(b_tex);
                            const ir3::SyncFlags ss = prepare_reads({s_src}, 3u);
                            out_shader->code.push_back(
                                ir3::emit_mov_gpr(b_samp, ir3::DataType::U32, s_src, ir3::DataType::U32, ss));
                            record_alu_write(b_samp);
                            op_limit -= 2u;
                        } else {
                            const ir3::Reg breg = coerce_reg_width(
                                ensure_gpr(ins.operands[op_limit - 1u], ValueType::U32), ValueType::U32);
                            if (ins.aux_slot != 0u) {
                                const ir3::SyncFlags st = prepare_reads({breg}, 3u);
                                out_shader->code.push_back(
                                    ir3::emit_mov_gpr(b_tex, ir3::DataType::U32, breg, ir3::DataType::U32, st));
                                record_alu_write(b_tex);
                                out_shader->code.push_back(ir3::emit_mov_imm(
                                    b_samp, ir3::DataType::U32, static_cast<uint32_t>(ins.aux_slot)));
                                record_alu_write(b_samp);
                            } else {
                                // Unpack (lo16 = tex_idx, hi16 = samp_idx): works for both plain tex_idx and packed pairs.
                                const ir3::Reg h_lo = alloc_temp_scalar(true);
                                const ir3::SyncFlags sb = prepare_reads({breg}, 3u);
                                out_shader->code.push_back(
                                    ir3::emit_mov_gpr(h_lo, ir3::DataType::U16, breg, ir3::DataType::U32, sb));
                                record_alu_write(h_lo);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::ShrB, b_samp, ir3::MultiSrc::from_gpr(breg),
                                    ir3::MultiSrc::from_imm11(16), true));
                                record_alu_write(b_samp);
                                const ir3::SyncFlags sh = prepare_reads({h_lo}, 3u);
                                out_shader->code.push_back(
                                    ir3::emit_mov_gpr(b_tex, ir3::DataType::U32, h_lo, ir3::DataType::U16, sh));
                                record_alu_write(b_tex);
                            }
                            --op_limit;
                        }
                        desc.src3 = b_tex.encoded_id();
                        all_srcs.push_back(b_tex);
                        all_srcs.push_back(b_samp);
                        pending_tex_war_mask.or_with(mask_for_ptr(b_tex, b_samp));
                    } else {
                        // Immediate bindless mode (DESC_MODE=6): ins.slot carries imm tex_idx [0..15]
                        // and ins.aux_slot carries imm samp_idx [0..15] inside descriptor set base 0.
                        desc.base = 0u;
                        desc.desc_mode = 6u;
                        desc.src3 = static_cast<uint8_t>(((ins.slot & 0xfu) << 4u) | (ins.aux_slot & 0xfu));
                    }
                }

                auto load_as_f32 = [&](uint32_t vid) -> ir3::Reg {
                    const ValueType oty = val_types.count(vid) ? val_types.at(vid) : ValueType::F32;
                    const ir3::Reg r = ensure_gpr(vid, oty);
                    const ir3::DataType sdt = dt_matching_reg(r, oty, false);
                    if (!r.is_half() && sdt == ir3::DataType::F32 && r.num < 48u) return r;
                    const ir3::Reg t = alloc_temp_scalar(false);
                    const ir3::SyncFlags sy = prepare_reads({r}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(t, ir3::DataType::F32, r, sdt, sy));
                    record_alu_write(t);
                    return t;
                };
                auto load_as_u32 = [&](uint32_t vid) -> ir3::Reg {
                    const ValueType oty = val_types.count(vid) ? val_types.at(vid) : ValueType::U32;
                    const ir3::Reg r = ensure_gpr(vid, oty);
                    const ir3::DataType sdt = dt_matching_reg(r, oty, false);
                    if (!r.is_half() && sdt == ir3::DataType::U32 && r.num < 48u) return r;
                    const ir3::Reg t = alloc_temp_scalar(false);
                    const ir3::SyncFlags sy = prepare_reads({r}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(t, ir3::DataType::U32, r, sdt, sy));
                    record_alu_write(t);
                    return t;
                };
                auto load_as_s32_offset = [&](uint32_t vid) -> ir3::Reg {
                    // Signed two's-complement texel offsets for Cat5 `.o`: never emit cov.s32u32/cov.s16u32
                    // (which clamp negative offsets to 0 on Adreno!); bit-copy 32-bit or sign-extend 16-bit.
                    const ValueType oty = val_types.count(vid) ? val_types.at(vid) : ValueType::I32;
                    const ir3::Reg r = ensure_gpr(vid, oty);
                    if (!r.is_half() && r.num < 48u &&
                        (oty == ValueType::I32 || oty == ValueType::U32 || oty == ValueType::Ptr64)) {
                        return r;
                    }
                    const ir3::Reg t = alloc_temp_scalar(false);
                    const ir3::SyncFlags sy = prepare_reads({r}, 3u);
                    if (r.is_half()) {
                        const ir3::DataType src_dt =
                            is_float_type(oty) ? ir3::DataType::F16 : ir3::DataType::S16;
                        out_shader->code.push_back(
                            ir3::emit_mov_gpr(t, ir3::DataType::S32, r, src_dt, sy));
                    } else if (is_float_type(oty)) {
                        out_shader->code.push_back(
                            ir3::emit_mov_gpr(t, ir3::DataType::S32, r, ir3::DataType::F32, sy));
                    } else {
                        out_shader->code.push_back(
                            ir3::emit_mov_gpr(t, ir3::DataType::U32, r, ir3::DataType::U32, sy));
                    }
                    record_alu_write(t);
                    return t;
                };
                auto pack_full_vec = [&](const std::vector<ir3::Reg>& vals, ir3::DataType dt) -> ir3::Reg {
                    const auto vec = alloc_temp_vecN(static_cast<uint8_t>(vals.size()));
                    for (size_t k = 0u; k < vals.size(); ++k) {
                        const ir3::SyncFlags sk = prepare_reads({vals[k]}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(vec[k], dt, vals[k], dt, sk));
                        record_alu_write(vec[k]);
                        all_srcs.push_back(vec[k]);
                        pending_tex_war_mask.or_with(mask_for_reg(vec[k]));
                    }
                    return vec[0];
                };

                if (ins.op == Op::TexQueryEx) {
                    const TexQuerySubOp qsub = static_cast<TexQuerySubOp>(ins.subop);
                    desc.dst_type = dst_h ? ir3::DataType::U16 : ir3::DataType::U32;
                    if (qsub == TexQuerySubOp::GetSize) {
                        desc.opc = 0x0au;
                        desc.has_src1 = true;
                        ir3::Reg lod_r{};
                        if (op_limit > 0u) {
                            lod_r = load_as_u32(ins.operands[0]);
                        } else {
                            lod_r = alloc_temp_scalar(false);
                            out_shader->code.push_back(ir3::emit_mov_imm(lod_r, ir3::DataType::U32, 0u));
                            record_alu_write(lod_r);
                        }
                        desc.src1 = lod_r;
                        all_srcs.push_back(lod_r);
                        pending_tex_war_mask.or_with(mask_for_reg(lod_r));
                    } else if (qsub == TexQuerySubOp::GetInfo) {
                        desc.opc = 0x0du;
                        desc.has_src1 = false;
                    } else if (qsub == TexQuerySubOp::GetBuf) {
                        desc.opc = 0x0bu;
                        desc.has_src1 = false;
                    } else if (qsub == TexQuerySubOp::GetLod) {
                        // A750 Cat5 `getlod` (0x07) writes signed 4.8 fixed-point s32 (clamped, unclamped)
                        // into .xy; emit into full temp vec2 as S32, then cov.s32f32 + mul.f by 1/256 (0x3b800000).
                        desc.opc = 0x07u;
                        desc.dst_type = ir3::DataType::S32;
                        desc.wrmask = 0x3u;
                        out_shader->uses_implicit_lod = true;
                        std::vector<ir3::Reg> s1;
                        const size_t ncoord = std::min<size_t>(op_limit, is_3d ? 3u : 2u);
                        for (size_t k = 0u; k < ncoord; ++k) s1.push_back(load_as_f32(ins.operands[k]));
                        if (s1.size() == 1u) {
                            const ir3::Reg half_f = alloc_temp_scalar(false);
                            out_shader->code.push_back(ir3::emit_mov_imm(half_f, ir3::DataType::F32, 0x3f000000u));
                            record_alu_write(half_f);
                            s1.push_back(half_f);
                        }
                        desc.has_src1 = !s1.empty();
                        if (!s1.empty()) desc.src1 = pack_full_vec(s1, ir3::DataType::F32);
                        const auto [lod_s0, lod_s1] = alloc_temp_vec2();
                        const ir3::Reg scale_r = alloc_temp_scalar(false);
                        out_shader->code.push_back(
                            ir3::emit_mov_imm(scale_r, ir3::DataType::F32, 0x3b800000u)); // 1.0f / 256.0f
                        record_alu_write(scale_r);
                        desc.dst = lod_s0;
                        desc.flags = prepare_cat56_reads(all_srcs);
                        out_shader->code.push_back(ir3::emit_cat5_tex(desc));
                        record_alu_write(lod_s0, HazardKind::Sy);
                        record_alu_write(lod_s1, HazardKind::Sy);
                        for (uint8_t c = 0u; c < 2u; ++c) {
                            const ir3::Reg src_s32 = (c == 0u) ? lod_s0 : lod_s1;
                            const ir3::Reg dst_lane =
                                dst_h ? ir3::make_half_reg(dst_base.num, c)
                                      : ir3::make_full_reg(dst_base.num, c);
                            const ir3::Reg ftmp = dst_h ? alloc_temp_scalar(false) : dst_lane;
                            const ir3::SyncFlags s_cov = prepare_reads({src_s32}, 3u);
                            out_shader->code.push_back(
                                ir3::emit_mov_gpr(ftmp, ir3::DataType::F32, src_s32, ir3::DataType::S32, s_cov));
                            record_alu_write(ftmp);
                            const ir3::SyncFlags s_mul = prepare_reads({ftmp, scale_r}, 3u);
                            out_shader->code.push_back(ir3::emit_cat2(
                                ir3::Cat2Op::MulF, ftmp, ir3::MultiSrc::from_gpr(ftmp),
                                ir3::MultiSrc::from_gpr(scale_r), true, false, ir3::Cond::Lt, s_mul));
                            record_alu_write(ftmp);
                            if (dst_h) {
                                const ir3::SyncFlags s_h = prepare_reads({ftmp}, 3u);
                                out_shader->code.push_back(
                                    ir3::emit_mov_gpr(dst_lane, ir3::DataType::F16, ftmp, ir3::DataType::F32, s_h));
                                record_alu_write(dst_lane);
                            }
                        }
                        for (uint8_t c = 2u; c < 4u; ++c) {
                            if (ins.vector_defs[c] != 0u) {
                                const ir3::Reg dst_lane =
                                    dst_h ? ir3::make_half_reg(dst_base.num, c)
                                          : ir3::make_full_reg(dst_base.num, c);
                                out_shader->code.push_back(ir3::emit_mov_imm(
                                    dst_lane, dst_h ? ir3::DataType::F16 : ir3::DataType::F32, 0u));
                                record_alu_write(dst_lane);
                            }
                        }
                        ++out_shader->stats.tex_ops;
                        out_shader->stats.cov_ops += 2u;
                        out_shader->stats.fp32_ops += 2u;
                        break;
                    }
                } else if (ins.op == Op::TexFetchEx) {
                    const bool is_msaa = ins.flag;
                    size_t pos = 0u;
                    std::vector<ir3::Reg> s1;
                    for (uint8_t k = 0u; k < dim && pos < op_limit; ++k) {
                        s1.push_back(load_as_u32(ins.operands[pos++]));
                    }
                    // A750 hardware requires y = 0 immediately after x and BEFORE array_slice for all 1D
                    // isam/isaml (always emit normal bit 18 = 0 `isam` with padded y = 0, matching Mesa
                    // `ir3_compiler_nir.c:3894`).
                    if (dim == 1u) {
                        if (!is_bindless && !is_array && !is_msaa && has_lod && op_limit == 3u) {
                            ++pos; // Skip pre-padded zero operand emitted by legacy 1D reader path.
                        }
                        const ir3::Reg y0 = alloc_temp_scalar(false);
                        out_shader->code.push_back(ir3::emit_mov_imm(y0, ir3::DataType::U32, 0u));
                        record_alu_write(y0);
                        s1.push_back(y0);
                    }
                    if (is_array && pos < op_limit) {
                        s1.push_back(load_as_u32(ins.operands[pos++]));
                    }
                    if (is_msaa) {
                        desc.opc = 0x02u; // isamm
                        if (pos < op_limit) s1.push_back(load_as_u32(ins.operands[pos++]));
                    } else if (has_lod && pos < op_limit) {
                        desc.opc = 0x01u; // isaml
                        desc.has_src2 = true;
                        const ir3::Reg lod_r = load_as_u32(ins.operands[pos++]);
                        desc.src2 = pack_full_vec({lod_r}, ir3::DataType::U32);
                    } else {
                        desc.opc = 0x00u; // isam
                        desc.is_1d_isam = false;
                    }
                    desc.has_src1 = !s1.empty();
                    if (!s1.empty()) desc.src1 = pack_full_vec(s1, ir3::DataType::U32);
                } else {
                    // Op::TexGather or Op::TexSampleEx:
                    // Strict A750 SRC1 order: spatial coords (pad 1D with 0.5f), shadow_ref BEFORE array_slice,
                    // then for `samgq`: pad to 4 + ddx[>=2] + ddy[>=2].
                    // SRC2 order: integer offsets (if kTexFlagOffset), then lod/bias (if saml/samb).
                    if (ins.op == Op::TexGather) {
                        desc.opc = static_cast<uint8_t>(0x10u + (ins.comp & 0x3u));
                    } else if (has_grad) {
                        desc.opc = 0x06u; // samgq
                    } else if (has_lod) {
                        desc.opc = 0x05u; // saml
                    } else if (has_bias) {
                        desc.opc = 0x04u; // samb
                        out_shader->uses_implicit_lod = true;
                    } else {
                        desc.opc = 0x03u; // sam
                        out_shader->uses_implicit_lod = true;
                    }

                    size_t pos = 0u;
                    std::vector<ir3::Reg> s1;
                    for (uint8_t k = 0u; k < dim && pos < op_limit; ++k) {
                        s1.push_back(load_as_f32(ins.operands[pos++]));
                    }
                    if (dim == 1u) {
                        const ir3::Reg half_f = alloc_temp_scalar(false);
                        out_shader->code.push_back(ir3::emit_mov_imm(half_f, ir3::DataType::F32, 0x3f000000u));
                        record_alu_write(half_f);
                        s1.push_back(half_f);
                    }
                    ir3::Reg array_r{};
                    bool has_array_r = false;
                    if (is_array && pos < op_limit) {
                        array_r = load_as_f32(ins.operands[pos++]);
                        has_array_r = true;
                    }
                    if (is_shadow && pos < op_limit) {
                        // A750 hardware places shadow comparison ref BEFORE array slice in SRC1!
                        s1.push_back(load_as_f32(ins.operands[pos++]));
                    }
                    if (has_array_r) {
                        s1.push_back(array_r);
                    }

                    ir3::Reg lod_or_bias_r{};
                    bool has_lb_r = false;
                    if ((has_lod || has_bias) && !has_grad && ins.op == Op::TexSampleEx && pos < op_limit) {
                        lod_or_bias_r = load_as_f32(ins.operands[pos++]);
                        has_lb_r = true;
                    }

                    if (has_grad && ins.op == Op::TexSampleEx) {
                        const uint8_t gdim = std::max<uint8_t>(2u, dim);
                        while (s1.size() < 4u) {
                            const ir3::Reg zf = alloc_temp_scalar(false);
                            out_shader->code.push_back(ir3::emit_mov_imm(zf, ir3::DataType::F32, 0u));
                            record_alu_write(zf);
                            s1.push_back(zf);
                        }
                        for (uint8_t g = 0u; g < 2u; ++g) {
                            for (uint8_t k = 0u; k < dim && pos < op_limit; ++k) {
                                s1.push_back(load_as_f32(ins.operands[pos++]));
                            }
                            if (dim < gdim) {
                                const ir3::Reg zf = alloc_temp_scalar(false);
                                out_shader->code.push_back(ir3::emit_mov_imm(zf, ir3::DataType::F32, 0u));
                                record_alu_write(zf);
                                s1.push_back(zf);
                            }
                        }
                    }

                    std::vector<ir3::Reg> s2;
                    if (has_offset) {
                        const uint8_t odim = is_3d ? 3u : 2u;
                        for (uint8_t k = 0u; k < odim && pos < op_limit; ++k) {
                            s2.push_back(load_as_s32_offset(ins.operands[pos++]));
                        }
                        while (s2.size() < odim) {
                            const ir3::Reg zu = alloc_temp_scalar(false);
                            out_shader->code.push_back(ir3::emit_mov_imm(zu, ir3::DataType::U32, 0u));
                            record_alu_write(zu);
                            s2.push_back(zu);
                        }
                    }
                    if (has_lb_r) {
                        s2.push_back(lod_or_bias_r);
                    }

                    desc.has_src1 = !s1.empty();
                    if (!s1.empty()) desc.src1 = pack_full_vec(s1, ir3::DataType::F32);
                    desc.has_src2 = !s2.empty();
                    if (!s2.empty()) desc.src2 = pack_full_vec(s2, ir3::DataType::U32);
                }

                desc.flags = prepare_cat56_reads(all_srcs);
                out_shader->code.push_back(ir3::emit_cat5_tex(desc));
                for (uint8_t c = 0u; c < 4u; ++c) {
                    const ir3::Reg lane_r =
                        dst_h ? ir3::make_half_reg(dst_base.num, c)
                              : ir3::make_full_reg(dst_base.num, c);
                    record_alu_write(lane_r, HazardKind::Sy);
                }
                ++out_shader->stats.tex_ops;
                break;
            }

            case Op::ImageLoadEx: {
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p || !need_ops(1u)) break;
                const uint8_t tf = ins.tex_flags;
                const bool is_array = (tf & kTexFlagArray) != 0u;
                const bool is_3d = (tf & kTexFlag3D) != 0u;
                const bool is_bindless = (tf & kTexFlagBindless) != 0u;
                const uint8_t base_dims = (ins.subop >= 1u && ins.subop <= 3u)
                                              ? ins.subop
                                              : (is_3d ? 3u : 2u);
                const bool is_1d_array = (base_dims == 1u && is_array);
                const uint8_t in_coord_cnt = std::min<uint8_t>(3u, static_cast<uint8_t>(base_dims + (is_array ? 1u : 0u)));
                const uint8_t hw_coord_cnt = is_1d_array ? 3u : in_coord_cnt;
                size_t op_limit = ins.operands.size();
                uint8_t uav_slot_or_reg = static_cast<uint8_t>(
                    (fn.stage == ShaderStage::Tile) ? (8u + ins.slot) : ins.slot);
                uint8_t mode = 0u;
                uint8_t base = 0u;
                std::vector<ir3::Reg> srcs;
                if (is_bindless) {
                    base = ins.slot & 7u;
                    if (op_limit > in_coord_cnt) {
                        const ir3::Reg ureg = coerce_reg_width(
                            ensure_gpr(ins.operands[op_limit - 1u], ValueType::U32), ValueType::U32);
                        uav_slot_or_reg = ureg.encoded_id();
                        mode = 1u;
                        srcs.push_back(ureg);
                        --op_limit;
                    } else {
                        uav_slot_or_reg = ins.aux_slot;
                        mode = 0u;
                    }
                }
                const auto coords = alloc_temp_vecN(hw_coord_cnt);
                if (is_1d_array) {
                    // 1DArray on A750 requires (x, y=0, array_slice) with dims=3.
                    auto emit_c = [&](uint8_t dst_idx, size_t src_op_idx) {
                        if (src_op_idx < op_limit) {
                            const ir3::Reg cs = coerce_reg_width(ensure_gpr(ins.operands[src_op_idx], ValueType::U32), ValueType::U32);
                            const ir3::SyncFlags sk = prepare_reads({cs}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(coords[dst_idx], ir3::DataType::U32, cs, ir3::DataType::U32, sk));
                        } else {
                            out_shader->code.push_back(ir3::emit_mov_imm(coords[dst_idx], ir3::DataType::U32, 0u));
                        }
                        record_alu_write(coords[dst_idx]);
                    };
                    emit_c(0u, 0u);
                    out_shader->code.push_back(ir3::emit_mov_imm(coords[1u], ir3::DataType::U32, 0u));
                    record_alu_write(coords[1u]);
                    emit_c(2u, 1u);
                } else {
                    for (uint8_t k = 0u; k < hw_coord_cnt; ++k) {
                        if (k < op_limit) {
                            const ir3::Reg cs = coerce_reg_width(ensure_gpr(ins.operands[k], ValueType::U32), ValueType::U32);
                            const ir3::SyncFlags sk = prepare_reads({cs}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(coords[k], ir3::DataType::U32, cs, ir3::DataType::U32, sk));
                        } else {
                            out_shader->code.push_back(ir3::emit_mov_imm(coords[k], ir3::DataType::U32, 0u));
                        }
                        record_alu_write(coords[k]);
                    }
                }
                for (uint8_t k = 0u; k < hw_coord_cnt; ++k) {
                    srcs.push_back(coords[k]);
                    pending_tex_war_mask.or_with(mask_for_reg(coords[k]));
                }
                const ir3::SyncFlags sync_ld = prepare_cat56_reads(srcs);
                const ir3::Reg dst_base = dst_p->reg;
                out_shader->code.push_back(ir3::emit_ldib_b_ex(
                    dst_base, coords[0], uav_slot_or_reg, to_ir3_type(ins.type),
                    hw_coord_cnt, 4u, true, is_bindless, mode, base, sync_ld));
                const bool dst_h = dst_base.is_half();
                for (uint8_t c = 0u; c < 4u; ++c) {
                    record_alu_write(dst_h ? ir3::make_half_reg(dst_base.num, c)
                                           : ir3::make_full_reg(dst_base.num, c),
                                     HazardKind::Sy);
                }
                ++out_shader->stats.mem_ops;
                break;
            }

            case Op::ImageStoreEx: {
                if (!need_ops(2u)) break;
                const uint8_t tf = ins.tex_flags;
                const bool is_array = (tf & kTexFlagArray) != 0u;
                const bool is_3d = (tf & kTexFlag3D) != 0u;
                bool is_bindless = (tf & kTexFlagBindless) != 0u;
                const bool has_mip = !is_bindless && ((tf & kTexFlagLod) != 0u);
                const uint8_t base_dims = (ins.subop >= 1u && ins.subop <= 3u)
                                              ? ins.subop
                                              : (is_3d ? 3u : 2u);
                const bool is_1d_array = (base_dims == 1u && is_array);
                const uint8_t in_coord_cnt = std::min<uint8_t>(3u, static_cast<uint8_t>(base_dims + (is_array ? 1u : 0u)));
                const uint8_t hw_coord_cnt = is_1d_array ? 3u : in_coord_cnt;
                size_t op_limit = ins.operands.size();
                const uint8_t hw_uav = static_cast<uint8_t>(
                    (fn.stage == ShaderStage::Tile) ? (8u + ins.slot) : ins.slot);
                uint8_t uav_slot_or_reg = hw_uav;
                uint8_t mode = 0u;
                uint8_t base = 0u;
                std::vector<ir3::Reg> st_srcs;
                if (is_bindless) {
                    base = ins.slot & 7u;
                    if (op_limit > static_cast<size_t>(in_coord_cnt) + 1u) {
                        const ir3::Reg ureg = coerce_reg_width(
                            ensure_gpr(ins.operands[op_limit - 1u], ValueType::U32), ValueType::U32);
                        uav_slot_or_reg = ureg.encoded_id();
                        mode = 1u;
                        st_srcs.push_back(ureg);
                        --op_limit;
                    } else {
                        uav_slot_or_reg = ins.aux_slot;
                        mode = 0u;
                    }
                } else if (has_mip && op_limit > static_cast<size_t>(in_coord_cnt) + 1u) {
                    // Dynamic / non-zero `mip_level` UAV store: index bindless base 1 table
                    // (`hw_uav * 16 + min(mip_level, 15)`), where runtime stages 16 per-mip 64B
                    // descriptors for every slot in `out_shader->dynamic_uav_mip_mask`.
                    const uint32_t mip_vid = ins.operands[op_limit - 1u];
                    --op_limit;
                    const ValueType mty = val_types.count(mip_vid) ? val_types.at(mip_vid) : ValueType::U32;
                    const ir3::Reg mip_r = coerce_reg_width(ensure_gpr(mip_vid, mty), ValueType::U32);
                    const ir3::Reg idx_r = alloc_temp_scalar(false);
                    const ir3::SyncFlags sm0 = prepare_reads({mip_r}, 3u);
                    out_shader->code.push_back(ir3::emit_cat2(
                        ir3::Cat2Op::MinU, idx_r, ir3::MultiSrc::from_gpr(mip_r),
                        ir3::MultiSrc::from_imm11(15), true, false, ir3::Cond::Lt, sm0));
                    record_alu_write(idx_r);
                    if (hw_uav != 0u) {
                        const ir3::SyncFlags sm1 = prepare_reads({idx_r}, 3u);
                        out_shader->code.push_back(ir3::emit_cat2(
                            ir3::Cat2Op::AddU, idx_r, ir3::MultiSrc::from_gpr(idx_r),
                            ir3::MultiSrc::from_imm11(static_cast<int32_t>(hw_uav * 16u)),
                            true, false, ir3::Cond::Lt, sm1));
                        record_alu_write(idx_r);
                    }
                    is_bindless = true;
                    base = 1u;
                    mode = 2u; // nonuniform: safe for both workgroup-uniform and per-lane mip_level
                    uav_slot_or_reg = idx_r.encoded_id();
                    st_srcs.push_back(idx_r);
                    out_shader->uses_dynamic_uav_mip = true;
                    out_shader->uses_bindless_uav = true;
                    if (hw_uav < 32u) {
                        out_shader->dynamic_uav_mip_mask |= (1u << hw_uav);
                    }
                }
                const auto coords = alloc_temp_vecN(hw_coord_cnt);
                if (is_1d_array) {
                    // 1DArray on A750 requires (x, y=0, array_slice) with dims=3.
                    auto emit_c = [&](uint8_t dst_idx, size_t src_op_idx) {
                        if (src_op_idx < op_limit) {
                            const ir3::Reg cs = coerce_reg_width(ensure_gpr(ins.operands[src_op_idx], ValueType::U32), ValueType::U32);
                            const ir3::SyncFlags sk = prepare_reads({cs}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(coords[dst_idx], ir3::DataType::U32, cs, ir3::DataType::U32, sk));
                        } else {
                            out_shader->code.push_back(ir3::emit_mov_imm(coords[dst_idx], ir3::DataType::U32, 0u));
                        }
                        record_alu_write(coords[dst_idx]);
                    };
                    emit_c(0u, 0u);
                    out_shader->code.push_back(ir3::emit_mov_imm(coords[1u], ir3::DataType::U32, 0u));
                    record_alu_write(coords[1u]);
                    emit_c(2u, 1u);
                } else {
                    for (uint8_t k = 0u; k < hw_coord_cnt; ++k) {
                        if (k < op_limit) {
                            const ir3::Reg cs = coerce_reg_width(ensure_gpr(ins.operands[k], ValueType::U32), ValueType::U32);
                            const ir3::SyncFlags sk = prepare_reads({cs}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(coords[k], ir3::DataType::U32, cs, ir3::DataType::U32, sk));
                        } else {
                            out_shader->code.push_back(ir3::emit_mov_imm(coords[k], ir3::DataType::U32, 0u));
                        }
                        record_alu_write(coords[k]);
                    }
                }
                for (uint8_t k = 0u; k < hw_coord_cnt; ++k) {
                    st_srcs.push_back(coords[k]);
                }
                const size_t val_avail = (op_limit > in_coord_cnt) ? (op_limit - in_coord_cnt) : 0u;
                const uint8_t ncomp = static_cast<uint8_t>(std::max<size_t>(1u, std::min<size_t>(4u, val_avail)));
                const bool val_h = is_half_type(ins.type);
                const ir3::DataType val_dt = to_ir3_type(ins.type);
                const ir3::Reg val_base = (ncomp == 1u) ? alloc_temp_scalar(val_h) : alloc_temp_vec4(val_h);
                for (uint8_t c = 0u; c < ncomp; ++c) {
                    const ir3::Reg dr = (ncomp == 1u)
                                            ? val_base
                                            : (val_h ? ir3::make_half_reg(val_base.num, c)
                                                     : ir3::make_full_reg(val_base.num, c));
                    if (in_coord_cnt + c < op_limit) {
                        const uint32_t vid = ins.operands[in_coord_cnt + c];
                        const ValueType oty = val_types.count(vid) ? val_types.at(vid) : ins.type;
                        const ir3::Reg sr = coerce_reg_width(ensure_gpr(vid, oty), ins.type);
                        const ir3::SyncFlags sm = prepare_reads({sr}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(dr, val_dt, sr, val_dt, sm));
                    } else {
                        out_shader->code.push_back(ir3::emit_mov_imm(dr, val_dt, 0u));
                    }
                    record_alu_write(dr);
                    st_srcs.push_back(dr);
                }
                const ir3::SyncFlags sync_st = prepare_cat56_reads(st_srcs);
                out_shader->code.push_back(ir3::emit_stib_b_ex(
                    val_base, coords[0], uav_slot_or_reg, val_dt, hw_coord_cnt, ncomp,
                    true, is_bindless, mode, base, sync_st));
                ++cycle;
                pending_stg_sync = true;
                out_shader->has_global_store = true;
                ++out_shader->stats.mem_ops;
                break;
            }

            case Op::AtomicImage: {
                const ir3::AtomicOp aop =
                    (ins.comp >= 0x10u && ins.comp <= 0x1au)
                        ? static_cast<ir3::AtomicOp>(ins.comp)
                        : ir3::AtomicOp::Add;
                const bool is_cas = (aop == ir3::AtomicOp::CmpXchg);
                const AtomicTypeMode tmode = static_cast<AtomicTypeMode>(ins.subop & 0x3u);
                const bool is_u64 = (tmode == AtomicTypeMode::U64);
                const uint8_t type_code =
                    (tmode == AtomicTypeMode::S32) ? 5u
                    : is_u64                       ? 6u
                                                   : 3u;
                const uint8_t tf = ins.tex_flags;
                const bool is_array = (tf & kTexFlagArray) != 0u;
                const bool is_3d = (tf & kTexFlag3D) != 0u;
                const bool is_bindless = (tf & kTexFlagBindless) != 0u;

                size_t op_limit = ins.operands.size();
                uint8_t uav_slot_or_reg = static_cast<uint8_t>(
                    (fn.stage == ShaderStage::Tile) ? (8u + ins.slot) : ins.slot);
                uint8_t mode = 0u;
                uint8_t base = 0u;
                std::vector<ir3::Reg> srcs;
                const size_t min_val_ops = is_u64 ? (is_cas ? 2u : 1u) : (is_cas ? 2u : 1u);
                if (is_bindless) {
                    base = ins.slot & 7u;
                    if (op_limit > min_val_ops + 1u) {
                        const ir3::Reg ureg = coerce_reg_width(
                            ensure_gpr(ins.operands[op_limit - 1u], ValueType::U32), ValueType::U32);
                        uav_slot_or_reg = ureg.encoded_id();
                        mode = 1u;
                        srcs.push_back(ureg);
                        --op_limit;
                    } else {
                        uav_slot_or_reg = ins.aux_slot;
                        mode = 0u;
                    }
                }
                const size_t expect_val_ops = is_u64
                    ? ((op_limit >= (is_cas ? 5u : 3u) &&
                        !(val_types.count(ins.operands[op_limit - 1u]) &&
                          val_types.at(ins.operands[op_limit - 1u]) == ValueType::Ptr64))
                           ? (is_cas ? 4u : 2u)
                           : (is_cas ? 2u : 1u))
                    : (is_cas ? 2u : 1u);
                const uint8_t in_coord_cnt =
                    (op_limit > expect_val_ops)
                        ? static_cast<uint8_t>(std::clamp<size_t>(op_limit - expect_val_ops, 1u, 3u))
                        : static_cast<uint8_t>((is_3d || is_array) ? 3u : 2u);
                const bool is_1d_array = (is_array && !is_3d && in_coord_cnt == 2u);
                const uint8_t hw_coord_cnt = is_1d_array ? 3u : in_coord_cnt;
                const auto coords = alloc_temp_vecN(hw_coord_cnt);
                if (is_1d_array) {
                    // 1DArray on A750 requires (x, y=0, array_slice) with dims=3.
                    auto emit_c = [&](uint8_t dst_idx, size_t src_op_idx) {
                        if (src_op_idx < op_limit) {
                            const ir3::Reg cs = coerce_reg_width(ensure_gpr(ins.operands[src_op_idx], ValueType::U32), ValueType::U32);
                            const ir3::SyncFlags sk = prepare_reads({cs}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(coords[dst_idx], ir3::DataType::U32, cs, ir3::DataType::U32, sk));
                        } else {
                            out_shader->code.push_back(ir3::emit_mov_imm(coords[dst_idx], ir3::DataType::U32, 0u));
                        }
                        record_alu_write(coords[dst_idx]);
                    };
                    emit_c(0u, 0u);
                    out_shader->code.push_back(ir3::emit_mov_imm(coords[1u], ir3::DataType::U32, 0u));
                    record_alu_write(coords[1u]);
                    emit_c(2u, 1u);
                } else {
                    for (uint8_t k = 0u; k < hw_coord_cnt; ++k) {
                        if (k < op_limit) {
                            const ir3::Reg cs = coerce_reg_width(ensure_gpr(ins.operands[k], ValueType::U32), ValueType::U32);
                            const ir3::SyncFlags sk = prepare_reads({cs}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(coords[k], ir3::DataType::U32, cs, ir3::DataType::U32, sk));
                        } else {
                            out_shader->code.push_back(ir3::emit_mov_imm(coords[k], ir3::DataType::U32, 0u));
                        }
                        record_alu_write(coords[k]);
                    }
                }
                for (uint8_t k = 0u; k < hw_coord_cnt; ++k) {
                    srcs.push_back(coords[k]);
                    pending_tex_war_mask.or_with(mask_for_reg(coords[k]));
                }

                // Pack tied SRC1 vector per A750 `atomic.b`:
                // 32b: [0, val] (2 regs) or [0, desired, expected] (3 regs)
                // 64b: [0, 0, val_lo, val_hi] (4 regs) or [0, 0, des_lo, des_hi, exp_lo, exp_hi] (6 regs)
                const uint8_t tied_n = is_u64 ? (is_cas ? 6u : 4u) : (is_cas ? 3u : 2u);
                const auto tied = alloc_temp_vecN(tied_n);
                const uint8_t dummy_n = is_u64 ? 2u : 1u;
                for (uint8_t k = 0u; k < dummy_n; ++k) {
                    out_shader->code.push_back(ir3::emit_mov_imm(tied[k], ir3::DataType::U32, 0u));
                    record_alu_write(tied[k]);
                }
                ir3::Reg saved_exp_lo{}, saved_exp_hi{};
                auto read_img_u64 = [&](size_t idx_op, ir3::Reg& lo, ir3::Reg& hi) {
                    if (idx_op >= op_limit) {
                        lo = alloc_temp_scalar(false);
                        hi = alloc_temp_scalar(false);
                        out_shader->code.push_back(ir3::emit_mov_imm(lo, ir3::DataType::U32, 0u));
                        out_shader->code.push_back(ir3::emit_mov_imm(hi, ir3::DataType::U32, 0u));
                        record_alu_write(lo);
                        record_alu_write(hi);
                        return;
                    }
                    const uint32_t vid = ins.operands[idx_op];
                    if (val_types.count(vid) && val_types.at(vid) == ValueType::Ptr64) {
                        bool ok = false;
                        const RegAlloc p = ensure_ptr_val(vid, &ok);
                        lo = p.reg;
                        hi = p.hi_reg;
                    } else {
                        lo = coerce_reg_width(ensure_gpr(vid, ValueType::U32), ValueType::U32);
                        hi = (idx_op + 1u < op_limit)
                                 ? coerce_reg_width(ensure_gpr(ins.operands[idx_op + 1u], ValueType::U32), ValueType::U32)
                                 : alloc_temp_scalar(false);
                    }
                };
                if (is_u64) {
                    if (is_cas) {
                        const bool split = (expect_val_ops >= 4u);
                        ir3::Reg elo{}, ehi{}, dlo{}, dhi{};
                        read_img_u64(in_coord_cnt, elo, ehi);
                        read_img_u64(in_coord_cnt + (split ? 2u : 1u), dlo, dhi);
                        const std::array<ir3::Reg, 4> vs = {dlo, dhi, elo, ehi};
                        for (size_t k = 0u; k < 4u; ++k) {
                            const ir3::SyncFlags sk = prepare_reads({vs[k]}, 3u);
                            out_shader->code.push_back(ir3::emit_mov_gpr(tied[2u + k], ir3::DataType::U32, vs[k], ir3::DataType::U32, sk));
                            record_alu_write(tied[2u + k]);
                        }
                        saved_exp_lo = tied[4u];
                        saved_exp_hi = tied[5u];
                    } else {
                        ir3::Reg vlo{}, vhi{};
                        read_img_u64(in_coord_cnt, vlo, vhi);
                        const ir3::SyncFlags s0 = prepare_reads({vlo}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(tied[2u], ir3::DataType::U32, vlo, ir3::DataType::U32, s0));
                        record_alu_write(tied[2u]);
                        const ir3::SyncFlags s1 = prepare_reads({vhi}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(tied[3u], ir3::DataType::U32, vhi, ir3::DataType::U32, s1));
                        record_alu_write(tied[3u]);
                    }
                } else if (is_cas && in_coord_cnt + 1u < op_limit) {
                    const ir3::Reg exp_r = coerce_reg_width(ensure_gpr(ins.operands[in_coord_cnt], ValueType::U32), ValueType::U32);
                    const ir3::Reg des_r = coerce_reg_width(ensure_gpr(ins.operands[in_coord_cnt + 1u], ValueType::U32), ValueType::U32);
                    const ir3::SyncFlags s0 = prepare_reads({des_r}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(tied[1u], ir3::DataType::U32, des_r, ir3::DataType::U32, s0));
                    record_alu_write(tied[1u]);
                    const ir3::SyncFlags s1 = prepare_reads({exp_r}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(tied[2u], ir3::DataType::U32, exp_r, ir3::DataType::U32, s1));
                    record_alu_write(tied[2u]);
                    saved_exp_lo = tied[2u];
                } else if (in_coord_cnt < op_limit) {
                    const ir3::Reg vr = coerce_reg_width(ensure_gpr(ins.operands[in_coord_cnt], ValueType::U32), ValueType::U32);
                    const ir3::SyncFlags s0 = prepare_reads({vr}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(tied[1u], ir3::DataType::U32, vr, ir3::DataType::U32, s0));
                    record_alu_write(tied[1u]);
                }
                for (const ir3::Reg r : tied) srcs.push_back(r);

                const ir3::SyncFlags sync_ab = prepare_cat56_reads(srcs);
                out_shader->code.push_back(ir3::emit_atomic_b(
                    aop, tied[0], coords[0], uav_slot_or_reg, type_code, hw_coord_cnt,
                    true, is_bindless, mode, base, sync_ab));
                record_alu_write(tied[0], HazardKind::Sy);
                if (is_u64) record_alu_write(tied[1], HazardKind::Sy);

                const RegAlloc* dst_p = (ins.type != ValueType::Void || has_multi_def_lanes(ins))
                                            ? get_dst_alloc(ins.id)
                                            : nullptr;
                if (dst_p) {
                    const ir3::SyncFlags sr = prepare_reads(
                        is_u64 ? std::vector<ir3::Reg>{tied[0], tied[1]} : std::vector<ir3::Reg>{tied[0]}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(
                        dst_p->reg, dst_p->reg.is_half() ? ir3::DataType::U16 : ir3::DataType::U32,
                        tied[0], ir3::DataType::U32, sr));
                    record_alu_write(dst_p->reg);
                    if (is_u64) {
                        const ir3::Reg dhi = (ins.vector_defs[1] != 0u && allocs.count(ins.vector_defs[1]))
                                                 ? allocs.at(ins.vector_defs[1]).reg
                                                 : dst_p->hi_reg;
                        out_shader->code.push_back(ir3::emit_mov_gpr(dhi, ir3::DataType::U32, tied[1], ir3::DataType::U32));
                        record_alu_write(dhi);
                    }
                    if (is_cas && ins.flag) {
                        const uint32_t ok_vid = is_u64 ? ins.vector_defs[2] : ins.vector_defs[1];
                        if (ok_vid != 0u && allocs.count(ok_vid)) {
                            const ir3::Reg ok_dst = allocs.at(ok_vid).reg;
                            const ir3::Reg out_u = ok_dst.is_half() ? alloc_temp_scalar(false) : ok_dst;
                            if (is_u64) {
                                const ir3::Reg eq_lo = alloc_temp_scalar(false);
                                const ir3::Reg eq_hi = alloc_temp_scalar(false);
                                const ir3::SyncFlags s0 = prepare_reads({tied[0], tied[1], saved_exp_lo, saved_exp_hi}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::CmpsU, eq_lo, ir3::MultiSrc::from_gpr(tied[0]),
                                    ir3::MultiSrc::from_gpr(saved_exp_lo), true, false, ir3::Cond::Eq, s0));
                                record_alu_write(eq_lo);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::CmpsU, eq_hi, ir3::MultiSrc::from_gpr(tied[1]),
                                    ir3::MultiSrc::from_gpr(saved_exp_hi), true, false, ir3::Cond::Eq));
                                record_alu_write(eq_hi);
                                const ir3::SyncFlags s1 = prepare_reads({eq_lo, eq_hi}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::AndB, out_u, ir3::MultiSrc::from_gpr(eq_lo),
                                    ir3::MultiSrc::from_gpr(eq_hi), true, false, ir3::Cond::Lt, s1));
                                record_alu_write(out_u);
                            } else {
                                const ir3::SyncFlags s0 = prepare_reads({tied[0], saved_exp_lo}, 3u);
                                out_shader->code.push_back(ir3::emit_cat2(
                                    ir3::Cat2Op::CmpsU, out_u, ir3::MultiSrc::from_gpr(tied[0]),
                                    ir3::MultiSrc::from_gpr(saved_exp_lo), true, false, ir3::Cond::Eq, s0));
                                record_alu_write(out_u);
                            }
                            if (ok_dst.is_half()) {
                                const ir3::SyncFlags sc = prepare_reads({out_u}, 3u);
                                out_shader->code.push_back(ir3::emit_mov_gpr(
                                    ok_dst, ir3::DataType::U16, out_u, ir3::DataType::U32, sc));
                                record_alu_write(ok_dst);
                            }
                        }
                    }
                }
                pending_stg_sync = true;
                out_shader->has_global_store = true;
                ++out_shader->stats.mem_ops;
                break;
            }

            case Op::RayIntersect: {
                // Adreno 750 native hardware ray-BVH intersection (`Cat6 ray_intersection`, OPC=0x0e):
                // Operands (11): {bvh_ptr_ptr64, node_idx_u32, ox,oy,oz,tmin, dx,dy,dz,tmax, flags_mask_u32}
                // Outputs  (5):  {vector_defs[0..3], vector_def4} = {status_flags, r1, r2, r3, r4}
                if (!need_ops(11u)) break;
                out_shader->uses_hw_rt = true;

                // 1. Pack SRC1: 64-bit BVH pointer in 2 consecutive full GPRs.
                bool ptr_ok = false;
                const RegAlloc bvh_ptr = ensure_ptr_val(ins.operands[0], &ptr_ok);
                if (!ptr_ok) break;
                ir3::Reg bvh_lo{}, bvh_hi{};
                if (!bvh_ptr.reg.is_half() && !bvh_ptr.hi_reg.is_half() &&
                    bvh_ptr.reg.num < 48u && bvh_ptr.hi_reg.num < 48u &&
                    bvh_ptr.hi_reg.encoded_id() == static_cast<uint8_t>(bvh_ptr.reg.encoded_id() + 1u)) {
                    bvh_lo = bvh_ptr.reg;
                    bvh_hi = bvh_ptr.hi_reg;
                    cur_inst_temp_mask.or_with(mask_for_ptr(bvh_lo, bvh_hi));
                } else {
                    const auto [p0, p1] = alloc_temp_vec2();
                    const ir3::SyncFlags s0 = prepare_reads({bvh_ptr.reg}, 3u);
                    out_shader->code.push_back(
                        ir3::emit_mov_gpr(p0, ir3::DataType::U32, bvh_ptr.reg, ir3::DataType::U32, s0));
                    record_alu_write(p0);
                    const ir3::SyncFlags s1 = prepare_reads({bvh_ptr.hi_reg}, 3u);
                    out_shader->code.push_back(
                        ir3::emit_mov_gpr(p1, ir3::DataType::U32, bvh_ptr.hi_reg, ir3::DataType::U32, s1));
                    record_alu_write(p1);
                    bvh_lo = p0;
                    bvh_hi = p1;
                }

                // 2. Prepare SRC2: node_idx (1 full 32-bit GPR).
                ir3::Reg node_idx = coerce_reg_width(ensure_gpr(ins.operands[1], ValueType::U32), ValueType::U32);
                if (node_idx.num >= 48u) {
                    const ir3::Reg nt = alloc_temp_scalar(false);
                    const ir3::SyncFlags sn = prepare_reads({node_idx}, 3u);
                    out_shader->code.push_back(
                        ir3::emit_mov_gpr(nt, ir3::DataType::U32, node_idx, ir3::DataType::U32, sn));
                    record_alu_write(nt);
                    node_idx = nt;
                }
                cur_inst_temp_mask.or_with(mask_for_reg(node_idx));

                // 3. Pack SRC3: 8 consecutive full F32 GPRs `{ox, oy, oz, tmin, dx, dy, dz, tmax}`.
                const auto ray8 = alloc_temp_vecN(8u);
                for (uint8_t k = 0u; k < 8u; ++k) {
                    const uint32_t vid = ins.operands[2u + k];
                    const ValueType oty = val_types.count(vid) ? val_types.at(vid) : ValueType::F32;
                    const ir3::Reg sr = ensure_gpr(vid, oty);
                    const ir3::DataType sdt = dt_matching_reg(sr, oty, false);
                    const ir3::SyncFlags sk = prepare_reads({sr}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(ray8[k], ir3::DataType::F32, sr, sdt, sk));
                    record_alu_write(ray8[k]);
                }

                // 4. Prepare SRC4: flags & cull mask (1 full 32-bit GPR).
                ir3::Reg flags_reg = coerce_reg_width(ensure_gpr(ins.operands[10], ValueType::U32), ValueType::U32);
                if (flags_reg.num >= 48u) {
                    const ir3::Reg ft = alloc_temp_scalar(false);
                    const ir3::SyncFlags sf = prepare_reads({flags_reg}, 3u);
                    out_shader->code.push_back(
                        ir3::emit_mov_gpr(ft, ir3::DataType::U32, flags_reg, ir3::DataType::U32, sf));
                    record_alu_write(ft);
                    flags_reg = ft;
                }
                cur_inst_temp_mask.or_with(mask_for_reg(flags_reg));

                // 5. Allocate DST: 5 consecutive full GPRs strictly disjoint from SRC1..SRC4 & live regs.
                const auto dst5 = alloc_temp_vecN(5u);

                // Adreno 750 silicon requires dst5[3] (packed child offsets) to be pre-zeroed before
                // issuing `ray_intersection` (0x0e). Pre-zero all 5 outputs and guard on `bvh_hi == 0`
                // so an unbound acceleration structure can never fault SMMU.
                for (uint8_t k = 0u; k < 5u; ++k) {
                    out_shader->code.push_back(ir3::emit_mov_imm(dst5[k], ir3::DataType::U32, 0u));
                    record_alu_write(dst5[k]);
                }
                const ir3::Reg rt_p0x = ir3::make_p0_reg(0u);
                const ir3::SyncFlags s_bvh_hi = prepare_reads({bvh_hi}, 3u);
                out_shader->code.push_back(ir3::emit_cat2(
                    ir3::Cat2Op::CmpsU, rt_p0x, ir3::MultiSrc::from_gpr(bvh_hi),
                    ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Eq, s_bvh_hi));
                record_alu_write(rt_p0x);
                (void)prepare_reads({rt_p0x}, 6u);
                const size_t rt_br_idx = out_shader->code.size();
                out_shader->code.push_back(ir3::emit_br(0u, 0, false));
                ++cycle;
                mark_block_boundary();

                std::vector<ir3::Reg> rt_srcs;
                rt_srcs.reserve(13u);
                rt_srcs.push_back(bvh_lo);
                rt_srcs.push_back(bvh_hi);
                rt_srcs.push_back(node_idx);
                for (const ir3::Reg r : ray8) rt_srcs.push_back(r);
                rt_srcs.push_back(flags_reg);
                rt_srcs.push_back(dst5[3]);

                const ir3::SyncFlags sync_rt = prepare_cat56_reads(rt_srcs);
                out_shader->code.push_back(ir3::emit_ray_intersection(
                    dst5[0], bvh_lo, node_idx, ray8[0], flags_reg, sync_rt, false));
                for (const ir3::Reg r : rt_srcs) {
                    pending_tex_war_mask.or_with(mask_for_reg(r));
                }
                for (uint8_t k = 0u; k < 5u; ++k) {
                    record_alu_write(dst5[k], HazardKind::Sy);
                }
                const int32_t rt_rel = static_cast<int32_t>(out_shader->code.size() - rt_br_idx);
                out_shader->code[rt_br_idx] = ir3::emit_br(0u, rt_rel, false);
                jp_insn_indices.push_back(out_shader->code.size());
                mark_block_boundary();

                // 6. Copy 5 scalar results out to `vector_defs[0..3]` and `vector_def4` (emitting `(sy)`).
                const std::array<uint32_t, 5> out_vids = {
                    ins.vector_defs[0], ins.vector_defs[1], ins.vector_defs[2],
                    ins.vector_defs[3], ins.vector_def4};
                auto copy_rt_lane = [&](uint32_t vid, ir3::Reg src_r) {
                    if (vid == 0u) return;
                    auto it = allocs.find(vid);
                    if (it == allocs.end()) return;
                    const ir3::Reg dst_r = it->second.reg;
                    const ValueType oty = val_types.count(vid) ? val_types.at(vid) : ValueType::U32;
                    const ir3::DataType src_dt =
                        (dst_r.is_half() && is_float_type(oty)) ? ir3::DataType::F32 : ir3::DataType::U32;
                    const ir3::DataType dst_dt =
                        dst_r.is_half() ? (is_float_type(oty) ? ir3::DataType::F16 : ir3::DataType::U16)
                                        : ir3::DataType::U32;
                    const ir3::SyncFlags sc = prepare_reads({src_r}, 3u);
                    out_shader->code.push_back(ir3::emit_mov_gpr(dst_r, dst_dt, src_r, src_dt, sc));
                    record_alu_write(dst_r);
                };
                for (uint8_t k = 0u; k < 5u; ++k) {
                    copy_rt_lane(out_vids[k], dst5[k]);
                }
                if (ins.id != 0u && ins.type != ValueType::Void && ins.id != ins.vector_defs[0]) {
                    copy_rt_lane(ins.id, dst5[0]);
                }
                ++out_shader->stats.mem_ops;
                break;
            }

            case Op::RogLock:
            case Op::RogUnlock: {
                // Adreno A750 hardware Raster Order Group (`[[raster_order_group(n)]]`):
                // `GRAS_SC_CNTL.SINGLE_PRIM_MODE = FLUSH_PER_OVERLAP_AND_OVERWRITE` (enabled by
                // the runtime whenever `uses_rog_attachment || uses_rog_buffer`) serializes
                // overlapping same-pixel primitives at the rasterizer with CCU/UCHE coherency.
                // NEVER emit an in-wave global `atomic.g.xchg` spinlock: on SIMT waves, two
                // fibers hashing to the same lock slot deadlock permanently (lock holder stalls
                // at reconvergence waiting for spinner; spinner waits for holder to unlock).
                // Emit a global memory fence around the ROG critical section so `stib.b`/`stg`
                // writes are ordered and visible before subsequent overlapping fragments execute.
                out_shader->code.push_back(ir3::emit_fence(
                    true, false, true, true, ir3::SyncFlags{.sy = true}));
                ++cycle;
                if (ins.op == Op::RogUnlock) {
                    pending_stg_sync = true;
                }
                ++out_shader->stats.mem_ops;
                break;
            }

            case Op::TexInfo2D: {
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p) break;
                const ir3::Reg dst_base = dst_p->reg;
                const ir3::DataType info_dt = dst_base.is_half() ? ir3::DataType::U16 : ir3::DataType::U32;
                out_shader->code.push_back(
                    ir3::emit_getinfo_2d(dst_base, ins.slot, info_dt, 0xfu));
                const bool dst_h = dst_base.is_half();
                for (uint8_t c = 0; c < 4u; ++c) {
                    const ir3::Reg lane_r =
                        dst_h ? ir3::make_half_reg(dst_base.num, c)
                              : ir3::make_full_reg(dst_base.num, c);
                    record_alu_write(lane_r, HazardKind::Sy);
                }
                ++out_shader->stats.tex_ops;
                break;
            }

            case Op::DerivX:
            case Op::DerivY: {
                const RegAlloc* dst_p = get_dst_alloc(ins.id);
                if (!dst_p || ins.operands.empty()) break;
                const ir3::Reg dst = dst_p->reg;

                // Batch consecutive independent Op::DerivX / Op::DerivY in the same BB so both
                // Cat5 derivatives issue back-to-back before a single `(sy)` sync (and share the
                // promoted FP32 input when both differentiate the same source value!).
                size_t nxt_deriv = idx + 1u;
                while (nxt_deriv < fn.insts.size() && fn.insts[nxt_deriv].dead) ++nxt_deriv;
                bool can_batch = false;
                const RegAlloc* dst2_p = nullptr;
                if (nxt_deriv < fn.insts.size() && inst_to_bb[nxt_deriv] == cur_bb_idx) {
                    const Inst& ins2 = fn.insts[nxt_deriv];
                    if ((ins2.op == Op::DerivX || ins2.op == Op::DerivY) &&
                        !ins2.operands.empty() &&
                        canon(ins2.operands[0]) != canon(ins.id)) {
                        dst2_p = get_dst_alloc(ins2.id);
                        if (dst2_p &&
                            !mask_for_reg(dst).intersects(mask_for_reg(dst2_p->reg))) {
                            can_batch = true;
                        }
                    }
                }

                if (can_batch) {
                    const Inst& ins2 = fn.insts[nxt_deriv];
                    const ir3::Reg dst2 = dst2_p->reg;
                    cur_inst_temp_mask.or_with(inst_live_mask[nxt_deriv]);
                    cur_inst_temp_mask.or_with(mask_for_reg(dst));
                    cur_inst_temp_mask.or_with(mask_for_reg(dst2));

                    const ValueType in_ty1 = val_types.count(ins.operands[0])
                                                 ? val_types.at(ins.operands[0])
                                                 : (dst.is_half() ? ValueType::F16 : ValueType::F32);
                    ir3::Reg src1 = coerce_reg_width(ensure_gpr(ins.operands[0], in_ty1), ValueType::F32);
                    cur_inst_temp_mask.or_with(mask_for_reg(src1));

                    ir3::Reg src2 = src1;
                    const bool same_src = (canon(ins.operands[0]) == canon(ins2.operands[0]));
                    if (!same_src) {
                        const ValueType in_ty2 = val_types.count(ins2.operands[0])
                                                     ? val_types.at(ins2.operands[0])
                                                     : (dst2.is_half() ? ValueType::F16 : ValueType::F32);
                        src2 = coerce_reg_width(ensure_gpr(ins2.operands[0], in_ty2), ValueType::F32);
                        cur_inst_temp_mask.or_with(mask_for_reg(src2));
                    }

                    const RegMask src_union = mask_for_reg(src1).combined(mask_for_reg(src2));
                    ir3::Reg f32_dst1 =
                        (dst.is_half() || mask_for_reg(dst).intersects(src_union))
                            ? alloc_temp_scalar(false)
                            : dst;
                    cur_inst_temp_mask.or_with(mask_for_reg(f32_dst1));
                    ir3::Reg f32_dst2 =
                        (dst2.is_half() ||
                         mask_for_reg(dst2).intersects(src_union) ||
                         mask_for_reg(dst2).intersects(mask_for_reg(f32_dst1)))
                            ? alloc_temp_scalar(false)
                            : dst2;
                    cur_inst_temp_mask.or_with(mask_for_reg(f32_dst2));

                    std::vector<ir3::Reg> dsrcs = same_src ? std::vector<ir3::Reg>{src1}
                                                           : std::vector<ir3::Reg>{src1, src2};
                    ir3::SyncFlags sync_d = prepare_reads(dsrcs, 6u);
                    if (sync_d.ss) {
                        out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                        ++cycle;
                        sync_d.ss = false;
                    }
                    out_shader->code.push_back(
                        ins.op == Op::DerivX
                            ? ir3::emit_dsx(f32_dst1, src1, ir3::DataType::F32, sync_d)
                            : ir3::emit_dsy(f32_dst1, src1, ir3::DataType::F32, sync_d));
                    out_shader->code.push_back(
                        ins2.op == Op::DerivX
                            ? ir3::emit_dsx(f32_dst2, src2, ir3::DataType::F32, ir3::SyncFlags{})
                            : ir3::emit_dsy(f32_dst2, src2, ir3::DataType::F32, ir3::SyncFlags{}));
                    pending_tex_war_mask.or_with(src_union);
                    record_alu_write(f32_dst1, HazardKind::Sy);
                    record_alu_write(f32_dst2, HazardKind::Sy);

                    if (dst.is_half() || f32_dst1.encoded_id() != dst.encoded_id()) {
                        const ir3::SyncFlags sc1 = prepare_reads({f32_dst1}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(
                            dst, dst.is_half() ? ir3::DataType::F16 : ir3::DataType::F32,
                            f32_dst1, ir3::DataType::F32, sc1));
                        record_alu_write(dst);
                    }
                    if (dst2.is_half() || f32_dst2.encoded_id() != dst2.encoded_id()) {
                        const ir3::SyncFlags sc2 = prepare_reads({f32_dst2}, 3u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(
                            dst2, dst2.is_half() ? ir3::DataType::F16 : ir3::DataType::F32,
                            f32_dst2, ir3::DataType::F32, sc2));
                        record_alu_write(dst2);
                    }
                    out_shader->uses_derivs = true;
                    out_shader->stats.tex_ops += 2u;
                    idx = nxt_deriv;
                    break;
                }

                // Adreno A6xx/A7xx Cat5 dsx/dsy always run in FP32 (matching Freedreno);
                // promote half inputs to full FP32 and convert back to F16 when dst is half.
                const ValueType in_ty = val_types.count(ins.operands[0])
                                            ? val_types.at(ins.operands[0])
                                            : (dst.is_half() ? ValueType::F16 : ValueType::F32);
                ir3::Reg src = ensure_gpr(ins.operands[0], in_ty);
                src = coerce_reg_width(src, ValueType::F32);
                ir3::Reg f32_dst = dst.is_half() ? alloc_temp_scalar(false) : dst;
                if (mask_for_reg(f32_dst).intersects(mask_for_reg(src))) {
                    const ir3::Reg tmp = alloc_temp_scalar(false);
                    const ir3::SyncFlags sc = prepare_reads({src}, 3u);
                    out_shader->code.push_back(
                        ir3::emit_mov_gpr(tmp, ir3::DataType::F32, src, ir3::DataType::F32, sc));
                    record_alu_write(tmp);
                    src = tmp;
                }
                ir3::SyncFlags sync_d = prepare_reads({src}, 6u);
                if (sync_d.ss) {
                    out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.ss = true}));
                    ++cycle;
                    sync_d.ss = false;
                }
                out_shader->code.push_back(ins.op == Op::DerivX
                                               ? ir3::emit_dsx(f32_dst, src, ir3::DataType::F32, sync_d)
                                               : ir3::emit_dsy(f32_dst, src, ir3::DataType::F32, sync_d));
                pending_tex_war_mask.or_with(mask_for_reg(src));
                record_alu_write(f32_dst, HazardKind::Sy);
                if (dst.is_half()) {
                    const ir3::SyncFlags sync_cov = prepare_reads({f32_dst}, 3u);
                    out_shader->code.push_back(
                        ir3::emit_mov_gpr(dst, ir3::DataType::F16, f32_dst, ir3::DataType::F32, sync_cov));
                    record_alu_write(dst);
                }
                out_shader->uses_derivs = true;
                ++out_shader->stats.tex_ops;
                break;
            }

            case Op::Discard: {
                const ir3::Reg p0x = ir3::make_p0_reg(0u);
                if (ins.operands.empty()) {
                    const ir3::Reg tmp = alloc_temp_scalar(false);
                    out_shader->code.push_back(ir3::emit_mov_imm(tmp, ir3::DataType::U32, 1u));
                    record_alu_write(tmp);
                    const ir3::SyncFlags sync = prepare_reads({tmp}, 3u);
                    out_shader->code.push_back(
                        ir3::emit_cat2(ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(tmp),
                                       ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Ne,
                                       sync));
                    record_alu_write(p0x);
                } else {
                    const ValueType cty = val_types.count(ins.operands[0])
                                              ? val_types.at(ins.operands[0])
                                              : ValueType::U32;
                    const ir3::Reg cond = ensure_gpr(ins.operands[0], cty);
                    const ir3::SyncFlags sync = prepare_reads({cond}, 3u);
                    out_shader->code.push_back(
                        ir3::emit_cat2(ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(cond),
                                       ir3::MultiSrc::from_imm11(0), !cond.is_half(), false,
                                       ir3::Cond::Ne, sync));
                    record_alu_write(p0x);
                }
                (void)prepare_reads({p0x}, 6u);
                flush_alu_delay_for_branch();
                out_shader->code.push_back(ir3::emit_kill(0u, false));
                ++cycle;
                // Legalize kill (matching Mesa ir3_legalize.c kill_sched): reserve a slot to branch
                // killed lanes to `end` if a backward jump (loop) can execute after this `kill`.
                kill_br_indices.push_back(out_shader->code.size());
                out_shader->code.push_back(ir3::emit_br(0u, 0, false));
                ++cycle;
                mark_block_boundary();
                ++out_shader->stats.branch_ops;
                out_shader->uses_kill = true;
                break;
            }

            case Op::Branch: {
                // Elide pure fallthrough jumps to the immediately following live Label
                // (avoids emitting `jump #1` and a 5-cycle `flush_alu_delay_for_branch()` stall).
                size_t next_live = idx + 1u;
                while (next_live < fn.insts.size() && fn.insts[next_live].dead) {
                    ++next_live;
                }
                if (next_live < fn.insts.size() && fn.insts[next_live].op == Op::Label &&
                    fn.insts[next_live].aux_id == ins.aux_id) {
                    break;
                }
                flush_alu_delay_for_branch();
                patches.push_back(BranchPatch{out_shader->code.size(), ins.aux_id, false, 0u, false});
                out_shader->code.push_back(ir3::emit_jump(0));
                ++cycle;
                mark_block_boundary();
                ++out_shader->stats.branch_ops;
                break;
            }

            case Op::CondBranch: {
                if (!need_ops(1u)) break;
                const ir3::Reg p0x = ir3::make_p0_reg(0u);
                size_t cmp_idx = out_shader->code.size();
                ir3::Cond swap_cond = ir3::Cond::Eq;
                if (auto fit = fused_br_icmp.find(idx); fit != fused_br_icmp.end()) {
                    const Inst& ic = fn.insts[fit->second];
                    const ValueType op0_ty = val_types.count(ic.operands[0])
                                                 ? val_types.at(ic.operands[0])
                                                 : ic.type;
                    const ValueType op1_ty = val_types.count(ic.operands[1])
                                                 ? val_types.at(ic.operands[1])
                                                 : op0_ty;
                    const bool half = is_half_type(op0_ty) && is_half_type(op1_ty);
                    const ValueType cmp_ty =
                        half ? (ic.flag ? ValueType::U16 : ValueType::I16)
                             : (ic.flag ? ValueType::U32 : ValueType::I32);
                    int32_t imm = 0;
                    uint16_t cid = 0u;
                    ir3::MultiSrc ms0{}, ms1{};
                    std::vector<ir3::Reg> gpr_srcs;
                    if (try_const_imm11(ic.operands[1], half, &imm)) {
                        const ir3::Reg s0 =
                            coerce_reg_width(ensure_gpr(ic.operands[0], cmp_ty), cmp_ty);
                        ms0 = ir3::MultiSrc::from_gpr(s0);
                        ms1 = ir3::MultiSrc::from_imm11(imm, half);
                        gpr_srcs.push_back(s0);
                    } else if (try_const_imm11(ic.operands[0], half, &imm)) {
                        const ir3::Reg s1 =
                            coerce_reg_width(ensure_gpr(ic.operands[1], cmp_ty), cmp_ty);
                        ms0 = ir3::MultiSrc::from_imm11(imm, half);
                        ms1 = ir3::MultiSrc::from_gpr(s1);
                        gpr_srcs.push_back(s1);
                    } else if (!half && try_const_pool_u32(ic.operands[1], &cid)) {
                        const ir3::Reg s0 =
                            coerce_reg_width(ensure_gpr(ic.operands[0], cmp_ty), cmp_ty);
                        ms0 = ir3::MultiSrc::from_gpr(s0);
                        ms1 = ir3::MultiSrc::from_const(cid, false);
                        gpr_srcs.push_back(s0);
                    } else if (!half && try_const_pool_u32(ic.operands[0], &cid)) {
                        const ir3::Reg s1 =
                            coerce_reg_width(ensure_gpr(ic.operands[1], cmp_ty), cmp_ty);
                        ms0 = ir3::MultiSrc::from_const(cid, false);
                        ms1 = ir3::MultiSrc::from_gpr(s1);
                        gpr_srcs.push_back(s1);
                    } else {
                        const ir3::Reg s0 =
                            coerce_reg_width(ensure_gpr(ic.operands[0], cmp_ty), cmp_ty);
                        const ir3::Reg s1 =
                            coerce_reg_width(ensure_gpr(ic.operands[1], cmp_ty), cmp_ty);
                        ms0 = ir3::MultiSrc::from_gpr(s0);
                        ms1 = ir3::MultiSrc::from_gpr(s1);
                        gpr_srcs = {s0, s1};
                    }
                    const ir3::SyncFlags sync = prepare_reads(gpr_srcs, 3u);
                    const ir3::Cat2Op op = ic.flag ? ir3::Cat2Op::CmpsU : ir3::Cat2Op::CmpsS;
                    const ir3::Cond pred = static_cast<ir3::Cond>(ic.comp);
                    swap_cond = invert_ir3_cond(pred);
                    cmp_idx = out_shader->code.size();
                    out_shader->code.push_back(
                        ir3::emit_cat2(op, p0x, ms0, ms1, !half, false, pred, sync));
                    record_alu_write(p0x);
                    ++out_shader->stats.int_ops;
                } else if (auto ffit = fused_br_fcmp.find(idx); ffit != fused_br_fcmp.end()) {
                    const Inst& fc = fn.insts[ffit->second];
                    const bool half = fc.flag;
                    const ValueType op_ty = half ? ValueType::F16 : ValueType::F32;
                    ir3::FlutImm fl = ir3::FlutImm::Zero;
                    bool fl_neg = false;
                    uint16_t cid = 0u;
                    ir3::MultiSrc ms0{}, ms1{};
                    std::vector<ir3::Reg> gpr_srcs;
                    if (try_const_flut(fc.operands[1], half, &fl, &fl_neg)) {
                        const ir3::Reg s0 =
                            coerce_reg_width(ensure_gpr(fc.operands[0], op_ty), op_ty);
                        ms0 = ir3::MultiSrc::from_gpr(s0);
                        ms1 = ir3::MultiSrc::from_flut(
                            fl, half, fl_neg ? ir3::SrcMod::Neg : ir3::SrcMod::None);
                        gpr_srcs.push_back(s0);
                    } else if (try_const_flut(fc.operands[0], half, &fl, &fl_neg)) {
                        const ir3::Reg s1 =
                            coerce_reg_width(ensure_gpr(fc.operands[1], op_ty), op_ty);
                        ms0 = ir3::MultiSrc::from_flut(
                            fl, half, fl_neg ? ir3::SrcMod::Neg : ir3::SrcMod::None);
                        ms1 = ir3::MultiSrc::from_gpr(s1);
                        gpr_srcs.push_back(s1);
                    } else if (!half && try_const_pool_f32(fc.operands[1], &cid, &fl_neg)) {
                        const ir3::Reg s0 =
                            coerce_reg_width(ensure_gpr(fc.operands[0], op_ty), op_ty);
                        ms0 = ir3::MultiSrc::from_gpr(s0);
                        ms1 = ir3::MultiSrc::from_const(
                            cid, false, fl_neg ? ir3::SrcMod::Neg : ir3::SrcMod::None);
                        gpr_srcs.push_back(s0);
                    } else if (!half && try_const_pool_f32(fc.operands[0], &cid, &fl_neg)) {
                        const ir3::Reg s1 =
                            coerce_reg_width(ensure_gpr(fc.operands[1], op_ty), op_ty);
                        ms0 = ir3::MultiSrc::from_const(
                            cid, false, fl_neg ? ir3::SrcMod::Neg : ir3::SrcMod::None);
                        ms1 = ir3::MultiSrc::from_gpr(s1);
                        gpr_srcs.push_back(s1);
                    } else {
                        const ir3::Reg s0 =
                            coerce_reg_width(ensure_gpr(fc.operands[0], op_ty), op_ty);
                        const ir3::Reg s1 =
                            coerce_reg_width(ensure_gpr(fc.operands[1], op_ty), op_ty);
                        ms0 = ir3::MultiSrc::from_gpr(s0);
                        ms1 = ir3::MultiSrc::from_gpr(s1);
                        gpr_srcs = {s0, s1};
                    }
                    const ir3::SyncFlags sync = prepare_reads(gpr_srcs, 3u);
                    const ir3::Cond pred = static_cast<ir3::Cond>(fc.comp);
                    swap_cond = invert_ir3_cond(pred);
                    cmp_idx = out_shader->code.size();
                    out_shader->code.push_back(
                        ir3::emit_cat2(ir3::Cat2Op::CmpsF, p0x, ms0, ms1, !half, false, pred, sync));
                    record_alu_write(p0x);
                    if (half) ++out_shader->stats.fp16_ops;
                    else ++out_shader->stats.fp32_ops;
                } else {
                    const ValueType cty = val_types.count(ins.operands[0])
                                              ? val_types.at(ins.operands[0])
                                              : ValueType::U32;
                    const ir3::Reg cond = ensure_gpr(ins.operands[0], cty);
                    const ir3::SyncFlags sync = prepare_reads({cond}, 3u);
                    cmp_idx = out_shader->code.size();
                    out_shader->code.push_back(
                        ir3::emit_cat2(ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(cond),
                                       ir3::MultiSrc::from_imm11(0), !cond.is_half(), false,
                                       ir3::Cond::Ne, sync));
                    record_alu_write(p0x);
                }
                (void)prepare_reads({p0x}, 6u);
                flush_alu_delay_for_branch();
                cond_pairs.push_back(CondBranchPair{cmp_idx, out_shader->code.size(),
                                                    ins.param_index, ins.aux_id, 0u, swap_cond});
                out_shader->code.push_back(ir3::emit_br(0u, 0, false));
                ++cycle;
                out_shader->code.push_back(ir3::emit_jump(0));
                ++cycle;
                mark_block_boundary();
                out_shader->stats.branch_ops += 2u;
                break;
            }

            case Op::Return: {
                if (is_compute_like_stage(fn.stage)) {
                    if (!ins.operands.empty()) {
                        const uint32_t ret_id = ins.operands[0];
                        const ValueType ret_ty =
                            val_types.count(ret_id) ? val_types.at(ret_id) : ValueType::F32;
                        const ir3::Reg rv = ensure_gpr(ret_id, ret_ty);
                        const ir3::Reg out_reg = rv.is_half() ? ir3::make_half_reg(0u, 0u)
                                                              : ir3::make_full_reg(0u, 0u);
                        if (rv.encoded_id() != out_reg.encoded_id() ||
                            rv.is_half() != out_reg.is_half()) {
                            guard_cat1_waw(out_reg);
                            const ir3::SyncFlags sync = prepare_reads({rv}, 3u);
                            const ir3::DataType dt = to_ir3_type(ret_ty);
                            out_shader->code.push_back(ir3::emit_mov_gpr(out_reg, dt, rv, dt, sync));
                            record_alu_write(out_reg);
                        } else {
                            const ir3::SyncFlags sync = prepare_reads({rv}, 3u);
                            if (sync.ss || sync.sy) {
                                out_shader->code.push_back(ir3::emit_nop(sync));
                                ++cycle;
                            }
                        }
                        record_footprint(out_reg);
                    }
                } else {
                    struct GroupKey {
                        StageOutputKind kind;
                        uint8_t slot;
                        bool operator<(const GroupKey& o) const noexcept {
                            const bool ap = (kind == StageOutputKind::Position);
                            const bool bp = (o.kind == StageOutputKind::Position);
                            if (ap != bp) return ap > bp;
                            if (kind != o.kind) return static_cast<uint8_t>(kind) < static_cast<uint8_t>(o.kind);
                            return slot < o.slot;
                        }
                    };
                    struct RetGprCopy {
                        ir3::Reg dst{};
                        ir3::DataType dst_dt = ir3::DataType::F32;
                        ir3::Reg src{};
                        ir3::DataType src_dt = ir3::DataType::F32;
                        bool active = true;
                    };
                    struct RetConstAssign {
                        bool is_const_pool = false;
                        ir3::Reg dst{};
                        ir3::DataType dst_dt = ir3::DataType::F32;
                        uint16_t const_cid = 0;
                        ir3::DataType src_dt = ir3::DataType::F32;
                        uint32_t imm_bits = 0;
                    };

                    std::map<GroupKey, std::vector<PendingOutput>> grouped;
                    RegMask ret_busy =
                        global_reserved_mask.combined(inst_live_mask[cur_idx]).combined(bb_const_active_mask);
                    auto& io_vec = (fn.stage == ShaderStage::Vertex)
                                       ? out_shader->vpc_outputs
                                       : out_shader->color_outputs;
                    uint32_t next_vs_special_slot = 0u;
                    for (const auto& prev_io : io_vec) {
                        const uint8_t reg_num = static_cast<uint8_t>(prev_io.reg_id >> 2u);
                        const ir3::Reg prev_base = prev_io.is_half
                                                       ? ir3::make_half_reg(reg_num, 0u)
                                                       : ir3::make_full_reg(reg_num, 0u);
                        ret_busy.or_with(mask_for_vec4(prev_base));
                        if (!prev_io.is_position && !prev_io.is_point_size && prev_io.slot < 32u) {
                            next_vs_special_slot = std::max<uint32_t>(next_vs_special_slot, prev_io.slot + 1u);
                        }
                    }
                    if (fn.stage == ShaderStage::Fragment && out_shader->writes_depth) {
                        const ir3::Reg prev_d = ir3::make_full_reg(
                            static_cast<uint8_t>(out_shader->depth_out_reg_id >> 2u),
                            static_cast<uint8_t>(out_shader->depth_out_reg_id & 3u));
                        ret_busy.or_with(mask_for_reg(prev_d));
                    }
                    if (fn.stage == ShaderStage::Fragment && out_shader->writes_sample_mask) {
                        const ir3::Reg prev_sm = ir3::make_full_reg(
                            static_cast<uint8_t>(out_shader->sample_mask_out_reg_id >> 2u),
                            static_cast<uint8_t>(out_shader->sample_mask_out_reg_id & 3u));
                        ret_busy.or_with(mask_for_reg(prev_sm));
                    }
                    for (const auto& po : pending_outputs) {
                        grouped[GroupKey{po.kind, po.slot}].push_back(po);
                        if (fn.stage == ShaderStage::Vertex && po.kind == StageOutputKind::Varying &&
                            po.slot < 32u) {
                            next_vs_special_slot = std::max<uint32_t>(
                                next_vs_special_slot, static_cast<uint32_t>(po.slot) + 1u);
                        }
                        const uint32_t cv = canon(po.src_id);
                        if (cv != 0u) {
                            if (auto mit = assigned_mask.find(cv); mit != assigned_mask.end()) {
                                ret_busy.or_with(mit->second);
                            }
                        }
                    }
                    cur_inst_temp_mask.or_with(ret_busy);

                    auto is_promoted_c32 = [&](uint32_t vid) -> bool {
                        uint32_t r = vid;
                        if (auto ait = alias_root.find(r); ait != alias_root.end()) r = ait->second;
                        return promoted_const_cids.count(r) != 0u;
                    };

                    // Phase 1: Choose output base registers for all groups and record/union IO bindings.
                    std::map<GroupKey, ir3::Reg> group_out_base;
                    RegMask all_out_masks{};
                    for (const auto& [key, items] : grouped) {
                        if (items.empty()) continue;
                        if (fn.stage == ShaderStage::Fragment &&
                            (key.kind == StageOutputKind::Depth ||
                             key.kind == StageOutputKind::SampleMask)) {
                            const bool is_depth = (key.kind == StageOutputKind::Depth);
                            bool& writes_flag = is_depth ? out_shader->writes_depth
                                                         : out_shader->writes_sample_mask;
                            uint8_t& out_reg_id = is_depth ? out_shader->depth_out_reg_id
                                                           : out_shader->sample_mask_out_reg_id;
                            ir3::Reg scalar_r{};
                            if (writes_flag) {
                                scalar_r = ir3::make_full_reg(
                                    static_cast<uint8_t>(out_reg_id >> 2u),
                                    static_cast<uint8_t>(out_reg_id & 3u));
                            } else {
                                const auto& it = items[0];
                                const RegAlloc* rp =
                                    (!const_defs.count(it.src_id) && !is_promoted_c32(it.src_id))
                                        ? find_alloc(it.src_id)
                                        : nullptr;
                                if (rp && !rp->reg.is_half() &&
                                    !all_out_masks.intersects(mask_for_reg(rp->reg))) {
                                    scalar_r = rp->reg;
                                } else {
                                    std::optional<ir3::Reg> cand =
                                        find_full_scalar(ret_busy, prefer_high);
                                    if (!cand.has_value()) {
                                        reset_bb_const_cache();
                                        cand = find_full_scalar(ret_busy, prefer_high);
                                    }
                                    if (!cand.has_value() && reg_pressure_err.empty()) {
                                        reg_pressure_err =
                                            "register pressure exceeded 48 full-vec4 limit in " + fn.name;
                                    }
                                    scalar_r = cand.value_or(ir3::make_full_reg(0u, 0u));
                                }
                                writes_flag = true;
                                out_reg_id = scalar_r.encoded_id();
                            }
                            const RegMask sm = mask_for_reg(scalar_r);
                            ret_busy.or_with(sm);
                            all_out_masks.or_with(sm);
                            cur_inst_temp_mask.or_with(sm);
                            record_footprint(scalar_r);
                            group_out_base[key] = scalar_r;
                            continue;
                        }
                        // Adreno SP_VS_OUTPUT always reads full-precision 32-bit `r` registers
                        // (no HALF bit); only SP_PS_OUTPUT (Fragment color MRTs) supports `hr`.
                        const bool is_h =
                            (fn.stage == ShaderStage::Fragment) && is_half_type(items[0].type);
                        bool already_contiguous = true;
                        const RegAlloc* first_p = nullptr;
                        if (const_defs.count(items[0].src_id) || is_promoted_c32(items[0].src_id)) {
                            already_contiguous = false;
                        } else {
                            first_p = find_alloc(items[0].src_id);
                        }
                        if (!first_p) {
                            already_contiguous = false;
                        } else {
                            const ir3::Reg first_reg = first_p->reg;
                            const ir3::Reg cand_base =
                                is_h ? ir3::make_half_reg(first_reg.num, 0u)
                                     : ir3::make_full_reg(first_reg.num, 0u);
                            if (all_out_masks.intersects(mask_for_vec4(cand_base))) {
                                already_contiguous = false;
                            } else {
                                for (const auto& it : items) {
                                    if (const_defs.count(it.src_id) || is_promoted_c32(it.src_id)) {
                                        already_contiguous = false;
                                        break;
                                    }
                                    const RegAlloc* rp = find_alloc(it.src_id);
                                    if (!rp) {
                                        already_contiguous = false;
                                        break;
                                    }
                                    const ir3::Reg r = rp->reg;
                                    if (r.is_half() != is_h || r.num != first_reg.num ||
                                        r.comp != (it.comp & 0x3u)) {
                                        already_contiguous = false;
                                        break;
                                    }
                                }
                            }
                        }
                        const bool is_pos = (key.kind == StageOutputKind::Position);
                        const bool is_psize = (key.kind == StageOutputKind::PointSize);
                        const bool is_layer = (key.kind == StageOutputKind::Layer);
                        const bool is_viewport = (key.kind == StageOutputKind::Viewport);
                        const bool is_clip = (key.kind == StageOutputKind::ClipDistance);
                        ir3::Reg out_base{};
                        IoRegBinding* existing_io = nullptr;
                        for (auto& prev_io : io_vec) {
                            const bool kind_match =
                                (prev_io.is_position == is_pos) &&
                                (prev_io.is_point_size == is_psize) &&
                                (prev_io.is_layer == is_layer) &&
                                (prev_io.is_viewport == is_viewport) &&
                                (prev_io.is_clip_distance == is_clip);
                            if (kind_match &&
                                (is_layer || is_viewport || is_pos || is_psize ||
                                 prev_io.slot == key.slot)) {
                                if (!is_clip || prev_io.slot == key.slot) {
                                    existing_io = &prev_io;
                                    break;
                                }
                            }
                        }
                        if (existing_io) {
                            const uint8_t reg_num = static_cast<uint8_t>(existing_io->reg_id >> 2u);
                            out_base = existing_io->is_half ? ir3::make_half_reg(reg_num, 0u)
                                                            : ir3::make_full_reg(reg_num, 0u);
                        } else if (already_contiguous) {
                            out_base = is_h ? ir3::make_half_reg(first_p->reg.num, 0u)
                                            : ir3::make_full_reg(first_p->reg.num, 0u);
                        } else {
                            std::optional<ir3::Reg> cand =
                                is_h ? find_half_vec4(ret_busy)
                                     : find_full_vec4(ret_busy, prefer_high);
                            if (!cand.has_value()) {
                                reset_bb_const_cache();
                                cand = is_h ? find_half_vec4(ret_busy)
                                            : find_full_vec4(ret_busy, prefer_high);
                            }
                            if (!cand.has_value()) {
                                if (reg_pressure_err.empty()) {
                                    reg_pressure_err =
                                        std::string("register pressure exceeded 48 ") +
                                        (is_h ? "half-vec4" : "full-vec4") + " limit in " + fn.name;
                                }
                                out_base = is_h ? ir3::make_half_reg(0u, 0u)
                                                : ir3::make_full_reg(0u, 0u);
                            } else {
                                out_base = *cand;
                            }
                        }
                        const bool use_h = out_base.is_half();
                        const RegMask om = mask_for_vec4(out_base);
                        ret_busy.or_with(om);
                        all_out_masks.or_with(om);
                        cur_inst_temp_mask.or_with(om);
                        record_footprint(out_base);
                        group_out_base[key] = out_base;

                        uint8_t mask = 0u;
                        for (const auto& it : items) {
                            mask |= static_cast<uint8_t>(1u << (it.comp & 0x3u));
                        }
                        const uint8_t final_mask =
                            (is_psize || is_layer || is_viewport) ? static_cast<uint8_t>(0x1u) : mask;
                        if (is_clip) {
                            const uint8_t cvec = (key.slot >= 250u && key.slot <= 251u)
                                                     ? static_cast<uint8_t>(251u - key.slot)
                                                     : static_cast<uint8_t>(key.slot & 1u);
                            for (const auto& it : items) {
                                const uint8_t cidx = static_cast<uint8_t>(cvec * 4u + (it.comp & 3u));
                                if (cidx < 8u) {
                                    out_shader->clip_distance_mask |= static_cast<uint8_t>(1u << cidx);
                                }
                            }
                        }
                        if (existing_io) {
                            existing_io->compmask |= final_mask;
                        } else {
                            uint32_t vpc_slot = key.slot;
                            if (fn.stage == ShaderStage::Vertex && (is_layer || is_viewport || is_clip)) {
                                vpc_slot = (key.slot < 32u) ? key.slot : next_vs_special_slot++;
                                if (is_layer) {
                                    out_shader->writes_layer = true;
                                    out_shader->layer_vpc_loc = static_cast<uint8_t>(vpc_slot * 4u);
                                } else if (is_viewport) {
                                    out_shader->writes_viewport = true;
                                    out_shader->viewport_vpc_loc = static_cast<uint8_t>(vpc_slot * 4u);
                                }
                            }
                            IoRegBinding io{};
                            io.slot = vpc_slot;
                            io.reg_id = out_base.encoded_id();
                            io.compmask = final_mask;
                            io.is_half = use_h;
                            io.flat = (is_layer || is_viewport);
                            io.is_position = is_pos;
                            io.is_point_size = is_psize;
                            io.is_layer = is_layer;
                            io.is_viewport = is_viewport;
                            io.is_clip_distance = is_clip;
                            io_vec.push_back(io);
                        }
                    }

                    // Phase 2: Materialize all source operands before writing any output register.
                    std::vector<RetGprCopy> gpr_copies;
                    std::vector<RetConstAssign> const_assigns;
                    std::vector<ir3::Reg> noop_sync_regs;
                    for (const auto& [key, items] : grouped) {
                        if (items.empty()) continue;
                        const ir3::Reg out_base = group_out_base[key];
                        if (fn.stage == ShaderStage::Fragment &&
                            (key.kind == StageOutputKind::Depth ||
                             key.kind == StageOutputKind::SampleMask)) {
                            const bool is_depth = (key.kind == StageOutputKind::Depth);
                            const ValueType want_ty = is_depth ? ValueType::F32 : ValueType::U32;
                            const ir3::DataType want_dt = is_depth ? ir3::DataType::F32 : ir3::DataType::U32;
                            const auto& it = items[0];
                            const ir3::Reg src_r = ensure_gpr(it.src_id, want_ty);
                            const RegMask sm = mask_for_reg(src_r);
                            ret_busy.or_with(sm);
                            cur_inst_temp_mask.or_with(sm);
                            const ir3::DataType src_dt = dt_matching_reg(src_r, it.type);
                            if (src_r.encoded_id() == out_base.encoded_id() &&
                                src_r.is_half() == out_base.is_half() &&
                                src_dt == want_dt) {
                                noop_sync_regs.push_back(src_r);
                            } else {
                                gpr_copies.push_back(
                                    RetGprCopy{out_base, want_dt, src_r, src_dt, true});
                            }
                            continue;
                        }
                        const bool use_h = out_base.is_half();
                        for (const auto& it : items) {
                            const ir3::Reg dst_r =
                                use_h ? ir3::make_half_reg(out_base.num, it.comp & 0x3u)
                                      : ir3::make_full_reg(out_base.num, it.comp & 0x3u);
                            uint32_t src_root = it.src_id;
                            if (auto ait = alias_root.find(src_root); ait != alias_root.end()) {
                                src_root = ait->second;
                            }
                            if (auto pcit = promoted_const_cids.find(src_root);
                                pcit != promoted_const_cids.end()) {
                                const_assigns.push_back(RetConstAssign{
                                    true, dst_r, dt_matching_reg(dst_r, it.type),
                                    pcit->second.first, to_ir3_type(pcit->second.second), 0u});
                                continue;
                            }
                            if (auto cdit = const_defs.find(src_root);
                                cdit != const_defs.end() &&
                                cdit->second.type != ValueType::Ptr64 &&
                                is_half_type(cdit->second.type) == use_h) {
                                const_assigns.push_back(RetConstAssign{
                                    false, dst_r, dt_matching_reg(dst_r, it.type), 0u,
                                    ir3::DataType::U32,
                                    static_cast<uint32_t>(cdit->second.imm_bits)});
                                continue;
                            }
                            const ir3::Reg src_r = ensure_gpr(it.src_id, it.type);
                            const RegMask sm = mask_for_reg(src_r);
                            ret_busy.or_with(sm);
                            cur_inst_temp_mask.or_with(sm);
                            const ir3::DataType src_dt = dt_matching_reg(src_r, it.type);
                            const ir3::DataType dst_dt = dt_matching_reg(dst_r, it.type);
                            if (src_r.encoded_id() == dst_r.encoded_id() &&
                                src_r.is_half() == dst_r.is_half() && src_dt == dst_dt) {
                                noop_sync_regs.push_back(src_r);
                            } else {
                                gpr_copies.push_back(
                                    RetGprCopy{dst_r, dst_dt, src_r, src_dt, true});
                            }
                        }
                    }

                    // Phase 3: Cycle-safe & MERGEDREGS-overlap-safe parallel-copy resolver.
                    // Emit all GPR->GPR moves before constant/imm fills so no fill clobbers a src.
                    while (true) {
                        bool any_active = false;
                        bool progressed = false;
                        for (size_t i = 0u; i < gpr_copies.size(); ++i) {
                            if (!gpr_copies[i].active) continue;
                            any_active = true;
                            const RegMask dm = mask_for_reg(gpr_copies[i].dst);
                            bool blocked = false;
                            for (size_t j = 0u; j < gpr_copies.size(); ++j) {
                                if (i == j || !gpr_copies[j].active) continue;
                                if (dm.intersects(mask_for_reg(gpr_copies[j].src))) {
                                    blocked = true;
                                    break;
                                }
                            }
                            if (!blocked) {
                                const auto& cp = gpr_copies[i];
                                guard_cat1_waw(cp.dst);
                                const ir3::SyncFlags sync = prepare_reads({cp.src}, 3u);
                                out_shader->code.push_back(
                                    ir3::emit_mov_gpr(cp.dst, cp.dst_dt, cp.src, cp.src_dt, sync));
                                record_alu_write(cp.dst);
                                gpr_copies[i].active = false;
                                progressed = true;
                            }
                        }
                        if (!any_active) break;
                        if (progressed) continue;

                        // All remaining copies participate in a cycle or cross-width overlap:
                        // break by saving one blocking source into a disjoint scratch register.
                        size_t break_idx = SIZE_MAX;
                        for (size_t i = 0u; i < gpr_copies.size(); ++i) {
                            if (!gpr_copies[i].active) continue;
                            const RegMask sm = mask_for_reg(gpr_copies[i].src);
                            for (size_t j = 0u; j < gpr_copies.size(); ++j) {
                                if (i == j || !gpr_copies[j].active) continue;
                                if (sm.intersects(mask_for_reg(gpr_copies[j].dst))) {
                                    break_idx = i;
                                    break;
                                }
                            }
                            if (break_idx != SIZE_MAX) break;
                        }
                        if (break_idx == SIZE_MAX) break;

                        const ir3::Reg old_src = gpr_copies[break_idx].src;
                        const bool tmp_h = old_src.is_half();
                        RegMask live_ret_busy = global_reserved_mask.combined(all_out_masks);
                        for (const auto& cp : gpr_copies) {
                            if (!cp.active) continue;
                            live_ret_busy.or_with(mask_for_reg(cp.src));
                            live_ret_busy.or_with(mask_for_reg(cp.dst));
                        }
                        const RegMask pref_busy =
                            ret_busy.combined(live_ret_busy).combined(cur_inst_temp_mask);
                        std::optional<ir3::Reg> cand =
                            tmp_h ? find_half_scalar(pref_busy)
                                  : find_full_scalar(pref_busy, prefer_high);
                        if (!cand.has_value()) {
                            reset_bb_const_cache();
                            cand = tmp_h ? find_half_scalar(live_ret_busy)
                                         : find_full_scalar(live_ret_busy, prefer_high);
                        }
                        if (!cand.has_value()) {
                            if (reg_pressure_err.empty()) {
                                reg_pressure_err =
                                    std::string("register pressure exceeded 48 ") +
                                    (tmp_h ? "half-vec4" : "full-vec4") +
                                    " limit during return copy in " + fn.name;
                            }
                            break;
                        }
                        const ir3::Reg tmp = *cand;
                        const ir3::DataType tmp_dt =
                            tmp_h ? ir3::DataType::U16 : ir3::DataType::U32;
                        guard_cat1_waw(tmp);
                        const ir3::SyncFlags sync = prepare_reads({old_src}, 3u);
                        out_shader->code.push_back(
                            ir3::emit_mov_gpr(tmp, tmp_dt, old_src, tmp_dt, sync));
                        record_alu_write(tmp);
                        record_footprint(tmp);
                        const RegMask tm = mask_for_reg(tmp);
                        ret_busy.or_with(tm);
                        cur_inst_temp_mask.or_with(tm);
                        for (auto& cp : gpr_copies) {
                            if (cp.active && cp.src.encoded_id() == old_src.encoded_id() &&
                                cp.src.is_half() == old_src.is_half()) {
                                cp.src = tmp;
                            }
                        }
                    }

                    // Phase 4: Emit constant-pool / immediate output fills after all GPR reads.
                    for (const auto& ca : const_assigns) {
                        guard_cat1_waw(ca.dst);
                        if (ca.is_const_pool) {
                            out_shader->code.push_back(ir3::emit_cov_const(
                                ca.dst, ca.dst_dt, ca.const_cid, ca.src_dt));
                        } else {
                            out_shader->code.push_back(
                                ir3::emit_mov_imm(ca.dst, ca.dst_dt, ca.imm_bits));
                        }
                        record_alu_write(ca.dst);
                    }

                    // Phase 5: Drain async (sy)/(ss) hazards on in-place no-op output lanes.
                    if (!noop_sync_regs.empty()) {
                        const ir3::SyncFlags sync = prepare_reads(noop_sync_regs, 3u);
                        if (sync.ss || sync.sy) {
                            out_shader->code.push_back(ir3::emit_nop(sync));
                            ++cycle;
                        }
                    }
                }

                if (pending_stg_sync) {
                    out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.sy = true}));
                    ++cycle;
                    pending_stg_sync = false;
                }
                // FD750 (`a7xx_gen3`) erratum QCTDD13523866: if the main shader body has only 1 ALU
                // instruction and reads from the constant file, insert a dummy ALU `mov`.
                {
                    size_t main_start = 0u;
                    for (size_t k = 0u; k < out_shader->code.size(); ++k) {
                        const uint64_t w = out_shader->code[k];
                        if (ir3::decode_category(w) == ir3::Category::Cat0 &&
                            ((w >> 49u) & 1ull) != 0ull && (((w >> 55u) & 0xfu) == 0x8u)) {
                            main_start = k + 1u;
                            break;
                        }
                    }
                    uint32_t main_alu = 0u;
                    bool main_const = false;
                    for (size_t k = main_start; k < out_shader->code.size(); ++k) {
                        const uint64_t w = out_shader->code[k];
                        const ir3::Category cat = ir3::decode_category(w);
                        if (cat == ir3::Category::Cat1 || cat == ir3::Category::Cat2 ||
                            cat == ir3::Category::Cat3 || cat == ir3::Category::Cat4) {
                            ++main_alu;
                            if (cat == ir3::Category::Cat1 && (((w >> 53u) & 0x3u) == 0x1u)) {
                                main_const = true;
                            } else if ((cat == ir3::Category::Cat2 || cat == ir3::Category::Cat4) &&
                                       (((w >> 52u) & 1ull) != 0ull || ((w >> 44u) & 1ull) != 0ull)) {
                                main_const = true;
                            } else if (cat == ir3::Category::Cat3 &&
                                       (((w >> 45u) & 1ull) != 0ull || ((w >> 46u) & 1ull) != 0ull)) {
                                main_const = true;
                            }
                        }
                    }
                    if (main_alu == 1u && main_const) {
                        const ir3::Reg sink = ir3::make_full_reg(63u, 0u);
                        const ir3::Reg r0x = ir3::make_full_reg(0u, 0u);
                        out_shader->code.push_back(ir3::emit_mov_gpr(
                            sink, ir3::DataType::F32, r0x, ir3::DataType::F32));
                        ++cycle;
                    }
                }
                pending_outputs.clear();
                // Fragment shaders always terminate with `end` (even when `uses_kill` is set);
                // `chmask`/`chsh` are VS/TES->GS shader-chaining opcodes and hang A750 SP in FS.
                out_shader->code.push_back(ir3::emit_end());
                ++cycle;
                break;
            }

            default:
                if (out_error) {
                    *out_error = std::string("unhandled SnapIR op: ") + op_name(ins.op);
                }
                return false;
        }
        } // end if (!ins.dead)

        invalidate_known_const_mask(cur_inst_temp_mask);
        if (!missing_err.empty()) {
            if (out_error) *out_error = missing_err;
            return false;
        }
    }

    // Ensure shader terminates with an actual Cat0 `end` instruction (not merely any Cat0
    // like `jump`/`nop`) BEFORE patching branches so trailing labels resolve onto `end`.
    const auto is_end_insn = [](uint64_t w) noexcept -> bool {
        return ir3::decode_category(w) == ir3::Category::Cat0 &&
               ((w >> 49u) & 1ull) == 0ull &&
               ((w >> 55u) & 0xfu) == 0x6u;
    };
    if (out_shader->code.empty() || !is_end_insn(out_shader->code.back())) {
        if (pending_stg_sync) {
            out_shader->code.push_back(ir3::emit_nop(ir3::SyncFlags{.sy = true}));
        }
        out_shader->code.push_back(ir3::emit_end());
    }

    // Patch all relative control-flow branch/jump offsets (`target->ip - instr->ip`)
    // and mark convergence targets with `(jp)` (bit 59).
    constexpr uint64_t kKeepSyncMask = (1ull << 60) | (1ull << 44);
    for (const BranchPatch& p : patches) {
        auto it = label_insn_idx.find(p.target_label);
        if (it == label_insn_idx.end()) {
            if (out_error) *out_error = "branch target label missing";
            return false;
        }
        const int32_t rel = static_cast<int32_t>(it->second) - static_cast<int32_t>(p.insn_idx);
        const uint64_t sync_bits = out_shader->code[p.insn_idx] & kKeepSyncMask;
        if (p.is_cond) {
            out_shader->code[p.insn_idx] = ir3::emit_br(p.pred_comp, rel, p.inv) | sync_bits;
        } else {
            out_shader->code[p.insn_idx] = ir3::emit_jump(rel) | sync_bits;
        }
        if (it->second < out_shader->code.size()) {
            jp_insn_indices.push_back(it->second);
        }
    }
    // For every conditional branch pair `(br, fallthrough_jump)`, branch (`br`) to the
    // HIGHER PC target and jump to the LOWER PC target (matching Adreno 750's PC-ordered
    // hardware branchstack). To avoid Cat0 `INV1 = 1` (`br !p0.x`) and `jump #1 -> nop`
    // rewrites (isolated in live bisection E4-AB vs E4-A), invert the preceding
    // `cmps.u.ne p0.x, cond, (0)` to `cmps.u.eq` when `f_pc > t_pc`, keeping every `br`
    // in the proven `br p0.x, #hi` (`INV1 = 0`) + `jump #lo` form.
    for (const CondBranchPair& cp : cond_pairs) {
        auto tit = label_insn_idx.find(cp.true_label);
        auto fit = label_insn_idx.find(cp.false_label);
        if (tit == label_insn_idx.end() || fit == label_insn_idx.end()) {
            if (out_error) *out_error = "conditional branch target label missing";
            return false;
        }
        const size_t t_pc = tit->second;
        const size_t f_pc = fit->second;
        const uint64_t br_sync = out_shader->code[cp.br_idx] & kKeepSyncMask;
        const size_t ft_idx = cp.br_idx + 1u;
        if (t_pc == f_pc) {
            const int32_t rel = static_cast<int32_t>(t_pc) - static_cast<int32_t>(ft_idx);
            out_shader->code[cp.br_idx] = ir3::emit_nop() | br_sync;
            out_shader->code[ft_idx] = ir3::emit_jump(rel);
            if (t_pc < out_shader->code.size()) {
                jp_insn_indices.push_back(t_pc);
            }
            continue;
        }
        const bool swap = (f_pc > t_pc) && (f_pc > cp.br_idx);
        if (swap) {
            uint64_t& cmp_w = out_shader->code[cp.cmp_idx];
            cmp_w = (cmp_w & ~(0x7ull << 48u)) |
                    (static_cast<uint64_t>(cp.swap_cond) << 48u);
        }
        const size_t br_tgt = swap ? f_pc : t_pc;
        const size_t ft_tgt = swap ? t_pc : f_pc;
        const int32_t br_rel = static_cast<int32_t>(br_tgt) - static_cast<int32_t>(cp.br_idx);
        const int32_t ft_rel = static_cast<int32_t>(ft_tgt) - static_cast<int32_t>(ft_idx);
        out_shader->code[cp.br_idx] = ir3::emit_br(cp.pred_comp, br_rel, false) | br_sync;
        out_shader->code[ft_idx] = ir3::emit_jump(ft_rel);
        if (br_tgt < out_shader->code.size()) {
            jp_insn_indices.push_back(br_tgt);
        }
        if (ft_tgt < out_shader->code.size()) {
            jp_insn_indices.push_back(ft_tgt);
        }
    }

    if (!kill_br_indices.empty()) {
        size_t end_pc = out_shader->code.size() - 1u;
        size_t last_back_jump_pc = 0u;
        bool has_back_jump = false;
        for (size_t i = 0u; i < out_shader->code.size(); ++i) {
            const uint64_t w = out_shader->code[i];
            if (ir3::decode_category(w) != ir3::Category::Cat0) continue;
            const uint32_t opc = static_cast<uint32_t>((w >> 55u) & 0xfu);
            const bool hi = ((w >> 49u) & 1ull) != 0ull;
            if (!hi && opc == 0x6u) {
                end_pc = i;
            } else if (!hi && opc == 0x2u) {
                const int32_t rel = static_cast<int32_t>(static_cast<uint32_t>(w & 0xffffffffull));
                if (rel <= 0) {
                    has_back_jump = true;
                    last_back_jump_pc = i;
                }
            }
        }
        for (size_t br_pc : kill_br_indices) {
            if (has_back_jump && br_pc < last_back_jump_pc && end_pc > br_pc) {
                const int32_t rel = static_cast<int32_t>(end_pc) - static_cast<int32_t>(br_pc);
                out_shader->code[br_pc] = ir3::emit_br(0u, rel, false);
                jp_insn_indices.push_back(end_pc);
            } else {
                out_shader->code[br_pc] = ir3::emit_nop();
            }
        }
    }

    if (!non_uniform_exit_br_indices.empty()) {
        size_t end_pc = out_shader->code.size() - 1u;
        for (size_t i = 0u; i < out_shader->code.size(); ++i) {
            const uint64_t w = out_shader->code[i];
            if (ir3::decode_category(w) == ir3::Category::Cat0 &&
                ((w >> 49u) & 1ull) == 0ull && (((w >> 55u) & 0xfu) == 0x6u)) {
                end_pc = i;
            }
        }
        for (size_t br_pc : non_uniform_exit_br_indices) {
            if (end_pc > br_pc) {
                const int32_t rel = static_cast<int32_t>(end_pc) - static_cast<int32_t>(br_pc);
                out_shader->code[br_pc] = ir3::emit_br(0u, rel, false);
                jp_insn_indices.push_back(end_pc);
            } else {
                out_shader->code[br_pc] = ir3::emit_nop();
            }
        }
    }

    for (size_t jp_idx : jp_insn_indices) {
        if (jp_idx < out_shader->code.size()) {
            out_shader->code[jp_idx] |= (1ull << 59);
        }
    }

    // V28: Compact redundant unconditional fallthrough `jump #1` instructions (no sync/jp, not a
    // branch target) before post-RA scheduling, eliminating unnecessary branch fetch bubbles and
    // shrinking shader code size without changing CFG semantics.
    {
        auto& code = out_shader->code;
        const size_t n = code.size();
        std::vector<uint8_t> is_branch_tgt(n, 0u);
        for (size_t i = 0u; i < n; ++i) {
            const uint64_t w = code[i];
            if (ir3::decode_category(w) != ir3::Category::Cat0) continue;
            const uint32_t opc = static_cast<uint32_t>((w >> 55u) & 0xfu);
            const bool hi = ((w >> 49u) & 1ull) != 0ull;
            const bool has_rel =
                (!hi && (opc == 0x1u || opc == 0x2u)) ||
                (hi && (opc == 0x4u || opc == 0x5u || opc == 0x7u));
            if (!has_rel) continue;
            const int32_t rel = static_cast<int32_t>(static_cast<uint32_t>(w & 0xffffffffull));
            const int64_t tgt = static_cast<int64_t>(i) + rel;
            if (tgt >= 0 && tgt < static_cast<int64_t>(n)) {
                is_branch_tgt[static_cast<size_t>(tgt)] = 1u;
            }
        }
        std::vector<uint8_t> drop(n, 0u);
        size_t dropped = 0u;
        constexpr uint64_t kDropGuardFlags =
            (1ull << 60u) | (1ull << 59u) | (1ull << 48u) | (1ull << 44u); // sy|jp|eq|ss
        for (size_t i = 0u; i < n; ++i) {
            if (is_branch_tgt[i]) continue;
            const uint64_t w = code[i];
            if ((w & kDropGuardFlags) != 0ull) continue;
            if (ir3::decode_category(w) != ir3::Category::Cat0) continue;
            const uint32_t opc = static_cast<uint32_t>((w >> 55u) & 0xfu);
            const bool hi = ((w >> 49u) & 1ull) != 0ull;
            if (!hi && opc == 0x2u) {
                const int32_t rel = static_cast<int32_t>(static_cast<uint32_t>(w & 0xffffffffull));
                if (rel == 1 && i + 1u < n &&
                    ir3::decode_category(code[i + 1u]) != ir3::Category::Cat0) {
                    drop[i] = 1u;
                    ++dropped;
                }
            }
        }
        if (dropped > 0u) {
            std::vector<size_t> old_to_new(n + 1u, 0u);
            std::vector<ir3::Insn> rebuilt;
            rebuilt.reserve(n - dropped);
            for (size_t i = 0u; i < n; ++i) {
                old_to_new[i] = rebuilt.size();
                if (!drop[i]) {
                    rebuilt.push_back(code[i]);
                }
            }
            old_to_new[n] = rebuilt.size();
            for (size_t old_pc = 0u; old_pc < n; ++old_pc) {
                if (drop[old_pc]) continue;
                const size_t new_pc = old_to_new[old_pc];
                ir3::Insn& w = rebuilt[new_pc];
                if (ir3::decode_category(w) != ir3::Category::Cat0) continue;
                const uint32_t opc = static_cast<uint32_t>((w >> 55u) & 0xfu);
                const bool hi = ((w >> 49u) & 1ull) != 0ull;
                const bool has_rel =
                    (!hi && (opc == 0x1u || opc == 0x2u)) ||
                    (hi && (opc == 0x4u || opc == 0x5u || opc == 0x7u));
                if (!has_rel) continue;
                const int32_t old_rel =
                    static_cast<int32_t>(static_cast<uint32_t>(w & 0xffffffffull));
                const int64_t old_tgt = static_cast<int64_t>(old_pc) + old_rel;
                if (old_tgt < 0 || old_tgt > static_cast<int64_t>(n)) continue;
                const int32_t new_rel = static_cast<int32_t>(
                    static_cast<int64_t>(old_to_new[static_cast<size_t>(old_tgt)]) -
                    static_cast<int64_t>(new_pc));
                w = (w & ~0xffffffffull) | static_cast<uint64_t>(static_cast<uint32_t>(new_rel));
            }
            code = std::move(rebuilt);
        }
    }

    schedule_ir3_basic_blocks(out_shader->code, &out_shader->stats.nop_delay_cycles);
    legalize_sync_hazards(out_shader->code);

    // Compute conservative upper bound on nested divergent `br` and forward `jump` reconvergence
    // points so `SP_*_CNTL_0.BRANCHSTACK` never under-allocates on if/else or deep switch CFGs
    // (floor 32 on VS/FS whenever divergent branches exist, A750 cap 64 -> 62 even-rounded).
    {
        std::vector<std::pair<size_t, size_t>> br_spans;
        std::vector<std::pair<size_t, size_t>> cond_br_spans;
        bool has_any_br = false;
        const size_t code_sz = out_shader->code.size();
        for (size_t i = 0u; i < code_sz; ++i) {
            const uint64_t w = out_shader->code[i];
            if (ir3::decode_category(w) != ir3::Category::Cat0) {
                continue;
            }
            const bool hi = ((w >> 49u) & 1ull) != 0ull;
            const uint32_t opc = static_cast<uint32_t>((w >> 55u) & 0xfu);
            if ((!hi && opc == 0x1u) || (hi && (opc == 0x4u || opc == 0x7u))) {
                has_any_br = true;
                const int32_t rel =
                    static_cast<int32_t>(static_cast<uint32_t>(w & 0xffffffffull));
                if (rel > 0) {
                    const size_t tgt = std::min(code_sz, i + static_cast<size_t>(rel));
                    br_spans.emplace_back(i, tgt);
                    cond_br_spans.emplace_back(i, tgt);
                } else if (rel < 0) {
                    const size_t back_dist = static_cast<size_t>(-static_cast<int64_t>(rel));
                    const size_t target = (back_dist <= i) ? (i - back_dist) : 0u;
                    br_spans.emplace_back(target, i + 1u);
                    cond_br_spans.emplace_back(target, i + 1u);
                }
            } else if (!hi && opc == 0x2u) {
                const int32_t rel =
                    static_cast<int32_t>(static_cast<uint32_t>(w & 0xffffffffull));
                if (rel > 0) {
                    const size_t tgt = std::min(code_sz, i + static_cast<size_t>(rel));
                    // Skip the immediate fallthrough `jump` of a `(br, jump)` pair whose target
                    // is already strictly covered by the preceding `br`'s forward span.
                    bool covered_by_prev_br = false;
                    if (i > 0u) {
                        const uint64_t pw = out_shader->code[i - 1u];
                        if (ir3::decode_category(pw) == ir3::Category::Cat0 &&
                            ((pw >> 49u) & 1ull) == 0ull && (((pw >> 55u) & 0xfu) == 0x1u)) {
                            const int32_t prel =
                                static_cast<int32_t>(static_cast<uint32_t>(pw & 0xffffffffull));
                            if (prel > 0 && (i - 1u) + static_cast<size_t>(prel) >= tgt) {
                                covered_by_prev_br = true;
                            }
                        }
                    }
                    if (!covered_by_prev_br) {
                        br_spans.emplace_back(i, tgt);
                    }
                }
            }
        }
        auto calc_max_overlap = [](const std::vector<std::pair<size_t, size_t>>& spans) -> uint32_t {
            if (spans.empty()) return 0u;
            std::vector<std::pair<size_t, int32_t>> events;
            events.reserve(spans.size() * 2u);
            for (const auto& [s, t] : spans) {
                events.emplace_back(s, +1);
                events.emplace_back(t, -1);
            }
            std::sort(events.begin(), events.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) return a.first < b.first;
                          return a.second < b.second; // close ended spans before opening new ones
                      });
            int32_t cur = 0;
            uint32_t mx = 0u;
            for (const auto& [pos, delta] : events) {
                (void)pos;
                cur += delta;
                if (cur > static_cast<int32_t>(mx)) {
                    mx = static_cast<uint32_t>(cur);
                }
            }
            return mx;
        };
        const uint32_t max_br_depth = has_any_br ? calc_max_overlap(br_spans) : 0u;
        const uint32_t cond_br_depth = has_any_br ? calc_max_overlap(cond_br_spans) : 0u;
        if (is_compute_like_stage(fn.stage)) {
            // Keep compute/tile branchstack compact so FD750's 256-slot branchstack never caps
            // 8-wave THREAD128 barrier workgroup occupancy (bs<=32 => >=8 waves = 1024 threads).
            // Unconditional forward `jump`s from multi-way switches do not push branchstack slots,
            // so barrier compute kernels use the true conditional-branch depth when <= 28.
            uint32_t cs_bs = std::max<uint32_t>(8u, (max_br_depth * 2u + 4u + 1u) & ~1u);
            if (out_shader->uses_barrier && cond_br_depth <= 28u) {
                cs_bs = std::min<uint32_t>(
                    cs_bs, std::clamp<uint32_t>((cond_br_depth + 4u + 1u) & ~1u, 8u, 32u));
            }
            out_shader->branchstack = std::clamp<uint32_t>(cs_bs, 8u, 62u);
        } else {
            // Unconditional forward `jump`s from multi-way switches do not push Adreno 750's
            // branchstack. Sizing to true conditional branch nesting depth (min 8 instead of 32)
            // unlocks up to 16 waves/SP (2x occupancy) on Fragment shaders with shallow branches!
            const uint32_t eff_depth = std::min(max_br_depth, cond_br_depth + 2u);
            out_shader->branchstack =
                (max_br_depth == 0u)
                    ? 0u
                    : std::clamp<uint32_t>((eff_depth * 2u + 4u + 1u) & ~1u, 8u, 62u);
        }
    }

    // Populate Vertex/Fragment/Compute/Tile reflection metadata for NativeAdrenoMetal runtime.
    for (const auto& b : fn.bindings) {
        if (b.kind == BindingKind::Buffer) {
            out_shader->buffer_bindings.push_back(
                BufferBindingInfo{b.slot, b.slot, b.addr_space});
        } else if (b.kind == BindingKind::Texture2D) {
            out_shader->texture_bindings.push_back(TextureBindingInfo{b.slot, b.slot, false});
        } else if (b.kind == BindingKind::RwTexture) {
            const uint32_t hw_uav = (fn.stage == ShaderStage::Tile) ? (8u + b.slot) : b.slot;
            out_shader->uav_bindings.push_back(TextureBindingInfo{b.slot, hw_uav, true});
        } else if (b.kind == BindingKind::Sampler) {
            out_shader->sampler_bindings.push_back(
                SamplerBindingInfo{b.slot, b.slot, b.is_inline, b.inline_bits});
        } else if (b.kind == BindingKind::StageIn) {
            out_shader->varying_names.push_back(VaryingSlotName{b.slot, b.name});
        }
    }
    for (const Inst& ins : fn.insts) {
        if (ins.dead) continue;
        if ((ins.op == Op::TexSample2D || ins.op == Op::TexSample2DLod ||
             ins.op == Op::TexSample3D || ins.op == Op::TexSample3DLod ||
             ins.op == Op::TexFetch2D || ins.op == Op::TexSampleEx ||
             ins.op == Op::TexFetchEx || ins.op == Op::TexGather ||
             ins.op == Op::ImageLoad2D || ins.op == Op::ImageLoadEx ||
             ins.op == Op::AtomicImage) &&
            (ins.tex_flags & kTexFlagBindless) == 0u && ins.slot < 32u) {
            out_shader->uav_read_mask |= (1u << ins.slot);
        }
        if (ins.op == Op::SysValue) {
            auto it = allocs.find(ins.id);
            if (it == allocs.end()) continue;
            if (ins.sysval == SysValueKind::VertexId) {
                out_shader->uses_vertex_id = true;
                out_shader->vertex_id_reg_id = it->second.reg.encoded_id();
            } else if (ins.sysval == SysValueKind::InstanceId) {
                out_shader->uses_instance_id = true;
                out_shader->instance_id_reg_id = it->second.reg.encoded_id();
            }
        }
    }
    if (fn.stage == ShaderStage::Fragment) {
        std::map<uint32_t, IoRegBinding> vpc_map;
        for (const Inst& ins : fn.insts) {
            if (ins.dead || (ins.op != Op::StageInput && ins.op != Op::InterpVarying)) continue;
            auto it = allocs.find(ins.id);
            if (it == allocs.end()) continue;
            const ir3::Reg r = it->second.reg;
            const bool is_nopersp =
                (ins.op == Op::StageInput)
                    ? ins.noperspective
                    : (static_cast<uint8_t>(ins.interp_mode) >=
                       static_cast<uint8_t>(InterpMode::LinearCenter));
            const bool is_flat = (ins.op == Op::StageInput) ? ins.flag : false;
            if (vpc_map.find(ins.slot) == vpc_map.end()) {
                IoRegBinding io{};
                io.slot = ins.slot;
                io.reg_id = r.encoded_id();
                io.compmask = 0u;
                io.is_half = r.is_half();
                io.flat = is_flat;
                io.is_position = false;
                io.is_point_size = false;
                io.noperspective = is_nopersp;
                vpc_map[ins.slot] = io;
            } else if (is_nopersp) {
                vpc_map[ins.slot].noperspective = true;
            }
            vpc_map[ins.slot].compmask |= static_cast<uint8_t>(1u << (ins.comp & 0x3u));
        }
        for (const auto& [slot, io] : vpc_map) {
            (void)slot;
            out_shader->vpc_inputs.push_back(io);
        }
        if (point_coord_vpc_slot != 0xffu) {
            if (uses_point_coord_x) {
                IoRegBinding io{};
                io.slot = point_coord_vpc_slot;
                io.compmask = 0x1u;
                io.point_coord_mode = 1u; // S (point_coord.x)
                out_shader->vpc_inputs.push_back(io);
            }
            if (uses_point_coord_y) {
                IoRegBinding io{};
                io.slot = point_coord_vpc_slot;
                io.compmask = 0x2u;
                io.point_coord_mode = 2u; // T (point_coord.y)
                out_shader->vpc_inputs.push_back(io);
            }
        }
        if (fs_layer_vpc_slot != 0xffu) {
            IoRegBinding io{};
            io.slot = fs_layer_vpc_slot;
            io.compmask = 0x1u;
            io.flat = true;
            io.is_layer = true;
            out_shader->vpc_inputs.push_back(io);
        }
        if (fs_viewport_vpc_slot != 0xffu) {
            IoRegBinding io{};
            io.slot = fs_viewport_vpc_slot;
            io.compmask = 0x1u;
            io.flat = true;
            io.is_viewport = true;
            out_shader->vpc_inputs.push_back(io);
        }
        if (fs_prim_id_vpc_slot != 0xffu) {
            IoRegBinding io{};
            io.slot = fs_prim_id_vpc_slot;
            io.compmask = 0x1u;
            io.flat = true;
            out_shader->vpc_inputs.push_back(io);
        }
    }

    // Pad shader binary to 128-byte (16-instruction) instrlen granularity.
    while ((out_shader->code.size() % 16u) != 0u) {
        out_shader->code.push_back(ir3::emit_nop());
    }
    out_shader->instrlen = static_cast<uint32_t>(out_shader->code.size() / 16u);
    const uint32_t eff_full = std::max({1u, max_full_vec4, (max_half_vec4 + 1u) / 2u});
    if (eff_full > 48u || max_half_vec4 > 48u) {
        if (reg_pressure_err.empty()) {
            reg_pressure_err = "register pressure exceeded 48-vec4 hardware limit (full=" +
                               std::to_string(eff_full) + ", half=" +
                               std::to_string(max_half_vec4) + ") in " + fn.name;
        }
    }
    if (!reg_pressure_err.empty()) {
        if (out_error) *out_error = reg_pressure_err;
        return false;
    }
    out_shader->full_reg_footprint = eff_full;
    out_shader->half_reg_footprint = max_half_vec4;
    return true;
}

} // namespace

bool Ir3Codegen::compile(SnapFunction fn,
                         CompiledShader* out_shader,
                         std::string* out_error) {
    if (!out_shader) {
        if (out_error) *out_error = "null output shader";
        return false;
    }

    // Run target-independent SnapIR optimization passes ONCE before any register-pressure retry.
    fold_ptr_add_imm_pass(fn);
    opt_snapir_pass(fn);
    fuse_fma_pass(fn);
    dce_pass(fn);

    // Heuristic: heavy multi-buffer barrier compute shaders (>= 6 Ptr64 params, e.g. QuartzCore
    // `backdrop_capture_compute_tile_lph`/`lpf`) always exceed A750's 12-vec4 1024-thread barrier
    // cliff with aggressive scheduling + pinned pointers; compile directly in compact mode so cold
    // `cpipe` stalls don't pay for a guaranteed-discarded first attempt.
    bool has_barrier_inst = false;
    uint32_t ptr_param_cnt = 0u;
    if (is_compute_like_stage(fn.stage)) {
        for (const Inst& ins : fn.insts) {
            if (ins.dead) continue;
            if (ins.op == Op::Barrier) has_barrier_inst = true;
            if (ins.op == Op::Param && ins.type == ValueType::Ptr64) ++ptr_param_cnt;
        }
    }
    const bool start_compact_barrier =
        has_barrier_inst && (fn.stage == ShaderStage::Tile || ptr_param_cnt >= 6u);

    std::string err;
    if (compile_ir3_impl(fn, !start_compact_barrier, true, start_compact_barrier, out_shader, &err)) {
        // Adreno 750 1024-thread workgroups (e.g. QuartzCore 32x32 imageblock/blur kernels)
        // with barriers require eff_full <= 12 (8 waves x 128 fibers x 12 vec4 = 96 vec4 RF).
        // If aggressive scheduling pushed a barrier compute/tile shader past the 12-vec4 cliff,
        // automatically retry in compact register mode and keep the tightest valid compilation.
        if (out_shader->uses_barrier && is_compute_like_stage(out_shader->stage) &&
            out_shader->full_reg_footprint > 12u) {
            if (!start_compact_barrier) {
                CompiledShader compact_sh;
                std::string compact_err;
                if (compile_ir3_impl(fn, false, true, true, &compact_sh, &compact_err) &&
                    compact_sh.full_reg_footprint < out_shader->full_reg_footprint) {
                    *out_shader = std::move(compact_sh);
                }
            }
            if (out_shader->full_reg_footprint > 12u) {
                CompiledShader compact_sh2;
                std::string compact_err2;
                if (compile_ir3_impl(fn, false, false, true, &compact_sh2, &compact_err2) &&
                    compact_sh2.full_reg_footprint < out_shader->full_reg_footprint) {
                    *out_shader = std::move(compact_sh2);
                }
            }
        }
        return true;
    }
    const bool ra_err = (err.find("register") != std::string::npos) ||
                        (err.find("48") != std::string::npos);
    if (ra_err) {
        std::string err2;
        if (!start_compact_barrier && compile_ir3_impl(fn, false, true, true, out_shader, &err2)) {
            return true;
        }
        std::string err3;
        if (compile_ir3_impl(fn, false, false, true, out_shader, &err3)) {
            return true;
        }
        if (out_error) *out_error = err3;
        return false;
    }
    if (out_error) *out_error = err;
    return false;
}

void Ir3Codegen::schedule_basic_blocks_for_test(std::vector<ir3::Insn>& code) {
    uint32_t dummy_nops = 0u;
    schedule_ir3_basic_blocks(code, &dummy_nops);
}

} // namespace snapmetal::compiler
