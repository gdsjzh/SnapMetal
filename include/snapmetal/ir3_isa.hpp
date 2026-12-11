#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace snapmetal::ir3 {

/// 64-bit Adreno `a7xx_gen3` (Adreno 750) `ir3` instruction word.
using Insn = uint64_t;

enum class Category : uint8_t {
    Cat0 = 0, // Control flow / sync (nop, end, jump, shpe, predt)
    Cat1 = 1, // mov / cov
    Cat2 = 2, // 2-src scalar ALU (add.f, mul.f, min.f, max.f, cmps)
    Cat3 = 3, // 3-src FMA / select (mad.f16, mad.f32, sel)
    Cat4 = 4, // EFU / transcendental (rcp, rsq, exp2, log2, sin, cos, sqrt)
    Cat5 = 5, // Texture sample / gather (sam, sam.b, isam)
    Cat6 = 6, // Memory / ldc / stg / ldg / shared atomics
    Cat7 = 7, // Barriers
};

enum class RegFile : uint8_t {
    Full = 0,   // r0..r47 (32-bit)
    Half = 1,   // hr0..hr47 (16-bit, 2x ALU rate on Adreno 750)
    Const = 2,  // c0.. (uniform constant file)
    Shared = 3, // s0.. (A7xx shared register file)
};

/// Hardware `#type` enum matching `ir3-common.xml`.
enum class DataType : uint8_t {
    F16 = 0,
    F32 = 1,
    U16 = 2,
    U32 = 3,
    S16 = 4,
    S32 = 5,
    U8 = 6,
    U8_32 = 7,
};

/// Hardware `#type-atomic` enum matching `ir3-common.xml` (`6 = u64`).
enum class AtomicDataType : uint8_t {
    F16 = 0,
    F32 = 1,
    U16 = 2,
    U32 = 3,
    S16 = 4,
    S32 = 5,
    U64 = 6,
    U8_32 = 7,
};

/// Condition code `#cond` for Cat2 `cmps.*` / `cmpv.*`.
enum class Cond : uint8_t {
    Lt = 0,
    Le = 1,
    Gt = 2,
    Ge = 3,
    Eq = 4,
    Ne = 5,
};

/// Source modifier `#absneg` for Cat2 / Cat4 multisrc operands.
enum class SrcMod : uint8_t {
    None = 0,
    Neg = 1,
    Abs = 2,
    AbsNeg = 3,
};

/// Predefined float lookup table `#flut` immediates.
enum class FlutImm : uint8_t {
    Zero = 0,     // 0.0
    Half = 1,     // 0.5
    One = 2,      // 1.0
    Two = 3,      // 2.0
    E = 4,        // e
    Pi = 5,       // pi
    InvPi = 6,    // 1/pi
    InvLog2E = 7, // 1/log2(e)
    Log2E = 8,    // log2(e)
    InvLog2_10 = 9,
    Log2_10 = 10,
    Four = 11, // 4.0
};

struct Reg {
    RegFile file = RegFile::Full;
    uint8_t num = 0;  // vec4 index (0..47, 61=a0, 62=p0)
    uint8_t comp = 0; // 0..3 (.x .y .z .w)

    [[nodiscard]] constexpr uint8_t encoded_id() const noexcept {
        return static_cast<uint8_t>((num << 2) | (comp & 0x3u));
    }

    [[nodiscard]] constexpr uint16_t encoded_const_id() const noexcept {
        return static_cast<uint16_t>((static_cast<uint16_t>(num) << 2) | (comp & 0x3u));
    }

    [[nodiscard]] constexpr bool is_half() const noexcept {
        return file == RegFile::Half;
    }

    [[nodiscard]] constexpr bool is_p0() const noexcept {
        return num == 62u;
    }

    [[nodiscard]] constexpr bool is_shared() const noexcept {
        return file == RegFile::Shared || (num >= 48u && num <= 55u);
    }
};

inline constexpr Reg make_full_reg(uint8_t vec4, uint8_t comp) noexcept {
    return Reg{RegFile::Full, vec4, comp};
}

inline constexpr Reg make_half_reg(uint8_t vec4, uint8_t comp) noexcept {
    return Reg{RegFile::Half, vec4, comp};
}

inline constexpr Reg make_const_reg(uint8_t vec4, uint8_t comp) noexcept {
    return Reg{RegFile::Const, vec4, comp};
}

inline constexpr Reg make_shared_reg(uint8_t vec4_0_to_7, uint8_t comp) noexcept {
    return Reg{RegFile::Shared, static_cast<uint8_t>(48u + (vec4_0_to_7 & 0x7u)),
               static_cast<uint8_t>(comp & 0x3u)};
}

inline constexpr Reg make_a0_reg(uint8_t comp = 0) noexcept {
    return Reg{RegFile::Full, 61u, comp};
}

inline constexpr Reg make_p0_reg(uint8_t comp = 0) noexcept {
    return Reg{RegFile::Full, 62u, comp};
}

/// Cat2 / Cat4 multi-source operand descriptor (`ir3-common.xml` `#multisrc`).
struct MultiSrc {
    enum class Kind : uint8_t {
        Gpr = 0,
        Const = 1,
        Imm11 = 2,
        Flut = 3,
    };

    Kind kind = Kind::Gpr;
    Reg reg{};
    int32_t imm = 0;
    FlutImm flut = FlutImm::Zero;
    SrcMod mod = SrcMod::None;
    bool last_use = false;
    bool half = false;

    static constexpr MultiSrc from_gpr(Reg r, SrcMod mod = SrcMod::None, bool last = false) noexcept {
        MultiSrc s{};
        s.kind = Kind::Gpr;
        s.reg = r;
        s.mod = mod;
        s.last_use = last;
        s.half = (r.file == RegFile::Half);
        return s;
    }

    static constexpr MultiSrc from_const(uint16_t const_id, bool is_half = false,
                                         SrcMod mod = SrcMod::None) noexcept {
        MultiSrc s{};
        s.kind = Kind::Const;
        s.reg = Reg{RegFile::Const, static_cast<uint8_t>(const_id >> 2),
                    static_cast<uint8_t>(const_id & 0x3u)};
        s.imm = const_id;
        s.mod = mod;
        s.half = is_half;
        return s;
    }

    static constexpr MultiSrc from_imm11(int32_t v, bool is_half = false,
                                         SrcMod mod = SrcMod::None) noexcept {
        MultiSrc s{};
        s.kind = Kind::Imm11;
        s.imm = v;
        s.mod = mod;
        s.half = is_half;
        return s;
    }

    static constexpr MultiSrc from_flut(FlutImm f, bool is_half = false,
                                        SrcMod mod = SrcMod::None) noexcept {
        MultiSrc s{};
        s.kind = Kind::Flut;
        s.flut = f;
        s.mod = mod;
        s.half = is_half;
        return s;
    }

    [[nodiscard]] constexpr uint16_t encode() const noexcept {
        uint16_t v = static_cast<uint16_t>(static_cast<uint16_t>(mod) & 0x3u) << 14;
        switch (kind) {
            case Kind::Gpr:
                // [13:11]=000, [10]=LAST, [9:8]=00, [7:0]=regid
                v |= static_cast<uint16_t>(reg.encoded_id());
                if (last_use) {
                    v |= (1u << 10);
                }
                break;
            case Kind::Const:
                // [12:11]=10, [10:0]=const_id
                v |= (2u << 11) | static_cast<uint16_t>(imm & 0x7ff);
                break;
            case Kind::Imm11:
                // [13:11]=100, [10:0]=imm11
                v |= (4u << 11) | static_cast<uint16_t>(imm & 0x7ff);
                break;
            case Kind::Flut:
                // [13:11]=101, [10]=is_half, [9:0]=flut_id
                v |= (5u << 11) | (half ? (1u << 10) : 0u) |
                     static_cast<uint16_t>(static_cast<uint8_t>(flut) & 0xfu);
                break;
        }
        return v;
    }
};

struct SyncFlags {
    bool sy = false; // bit 60: wait for cat5/cat6 (texture/memory)
    bool ss = false; // bit 44: wait for cat4 (SFU/EFU)
    bool jp = false; // bit 59: convergence point
    bool eq = false; // bit 48: equal-rate execution (cat0)
    bool ul = false; // bit 45: unlock (cat1..cat4)
    uint8_t repeat = 0; // bits 42:40 (cat0) or 41:40 (cat1..cat4)
};

enum class Cat2Op : uint8_t {
    AddF = 0x00,
    MinF = 0x01,
    MaxF = 0x02,
    MulF = 0x03,
    SignF = 0x04,
    CmpsF = 0x05,
    AbsNegF = 0x06,
    CmpvF = 0x07,
    FloorF = 0x09,
    CeilF = 0x0a,
    RndneF = 0x0b,
    RndazF = 0x0c,
    TruncF = 0x0d,
    AddU = 0x10,
    AddS = 0x11,
    SubU = 0x12,
    SubS = 0x13,
    CmpsU = 0x14,
    CmpsS = 0x15,
    MinU = 0x16,
    MinS = 0x17,
    MaxU = 0x18,
    MaxS = 0x19,
    AbsNegS = 0x1a,
    AndB = 0x1c,
    OrB = 0x1d,
    NotB = 0x1e,
    XorB = 0x1f,
    MulU24 = 0x30,
    MulS24 = 0x31,
    MullU = 0x32,
    BfrevB = 0x33,
    ClzS = 0x34,
    ClzB = 0x35,
    ShlB = 0x36,
    ShrB = 0x37,
    AshrB = 0x38,
    BaryF = 0x39,
    MgenB = 0x3a,
    GetbitB = 0x3b,
    CbitsB = 0x3d,
    CbitB = 0x3d,
};

enum class Cat3Op : uint8_t {
    MadU16 = 0x0,
    MadS16 = 0x2,
    MadshM16 = 0x3,
    MadU24 = 0x4,
    MadS24 = 0x5,
    MadF16 = 0x6,
    MadF32 = 0x7,
    SelB16 = 0x8,
    SelB32 = 0x9,
    SelS16 = 0xa,
    SelS32 = 0xb,
    SelF16 = 0xc,
    SelF32 = 0xd,
};

enum class Cat4Op : uint8_t {
    Rcp = 0x00,
    Rsq = 0x01,
    Log2 = 0x02,
    Exp2 = 0x03,
    Sin = 0x04,
    Cos = 0x05,
    Sqrt = 0x06,
    HRsq = 0x09,
    HLog2 = 0x0a,
    HExp2 = 0x0b,
};

/// Encodes cat0 common header bits (`ir3-cat0.xml`).
[[nodiscard]] constexpr Insn encode_cat0(uint8_t opc, SyncFlags flags = {}) noexcept {
    Insn word = 0; // Category::Cat0 == 000 at [63:61]
    word |= static_cast<Insn>(opc & 0xfu) << 55;
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    if (flags.eq) word |= (1ull << 48);
    if (flags.ss) word |= (1ull << 44);
    word |= static_cast<Insn>(flags.repeat & 0x7u) << 40;
    return word;
}

/// Verified `ir3-cat0.xml` encodings: `nop` (OPC=0000), `end` (OPC=0110), `shpe` (OPC=1000, bit49=1).
[[nodiscard]] constexpr Insn emit_nop(SyncFlags flags = {}) noexcept {
    return encode_cat0(0x0u, flags);
}

[[nodiscard]] constexpr Insn emit_end(SyncFlags flags = {}) noexcept {
    return encode_cat0(0x6u, flags);
}

[[nodiscard]] constexpr Insn emit_getone(int32_t rel_offset,
                                         SyncFlags flags = {}) noexcept {
    return encode_cat0(0x5u, flags) | (1ull << 49) |
           static_cast<Insn>(static_cast<uint32_t>(rel_offset));
}

[[nodiscard]] constexpr Insn emit_shps(int32_t rel_offset,
                                       SyncFlags flags = {}) noexcept {
    return encode_cat0(0x7u, flags) | (1ull << 49) |
           static_cast<Insn>(static_cast<uint32_t>(rel_offset));
}

[[nodiscard]] constexpr Insn emit_shpe(SyncFlags flags = {}) noexcept {
    return encode_cat0(0x8u, flags) | (1ull << 49);
}

/// Cat1 `mova1[.u] a1.x, imm16` (`ir3-cat1.xml`: DST=0xf5, SRC_TYPE=u16, DST_TYPE=u16, form=imm).
[[nodiscard]] constexpr Insn emit_mova1_imm(uint16_t imm16,
                                            SyncFlags flags = {},
                                            bool uniform = false) noexcept {
    Insn word = (1ull << 61); // cat1
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (2ull << 53);     // mov-immed form
    word |= (2ull << 50);     // SRC_TYPE = u16
    word |= (2ull << 46);     // DST_TYPE = u16
    if (flags.ss) word |= (1ull << 44);
    if (uniform) word |= (1ull << 43); // mova1.u (required inside A7XX early preamble)
    word |= (0xf5ull << 32);  // DST = a1.x (a0.y)
    word |= static_cast<Insn>(imm16);
    return word;
}

[[nodiscard]] constexpr Insn emit_chmask(SyncFlags flags = {}) noexcept {
    return encode_cat0(0x9u, flags);
}

[[nodiscard]] constexpr Insn emit_chsh(SyncFlags flags = {}) noexcept {
    return encode_cat0(0xau, flags);
}

[[nodiscard]] constexpr Insn emit_kill(uint8_t pred_comp = 0u,
                                       bool invert = false,
                                       SyncFlags flags = {}) noexcept {
    Insn word = encode_cat0(0x5u, flags);
    word |= static_cast<Insn>(pred_comp & 0x3u) << 53;
    if (invert) word |= (1ull << 52);
    return word;
}

[[nodiscard]] constexpr Insn emit_jump(int32_t rel_offset,
                                       SyncFlags flags = {}) noexcept {
    return encode_cat0(0x2u, flags) | static_cast<Insn>(static_cast<uint32_t>(rel_offset));
}

[[nodiscard]] constexpr Insn emit_br(uint8_t pred_comp,
                                     int32_t rel_offset,
                                     bool invert = false,
                                     SyncFlags flags = {}) noexcept {
    Insn word = encode_cat0(0x1u, flags); // BRTYPE=000
    word |= static_cast<Insn>(pred_comp & 0x3u) << 53;
    if (invert) word |= (1ull << 52);
    word |= static_cast<Insn>(static_cast<uint32_t>(rel_offset));
    return word;
}

/// Cat0 `getlast.w8 #rel_offset` (`ir3-cat0.xml`, OPC=0100, W=010 (cluster=8), OPC_HI=001).
[[nodiscard]] constexpr Insn emit_getlast_w8(int32_t rel_offset,
                                             SyncFlags flags = {}) noexcept {
    Insn word = encode_cat0(0x4u, flags);
    word |= (2ull << 52); // W = 010 (cluster size 2 << 2 = 8)
    word |= (1ull << 49); // OPC_HI = 001
    word |= static_cast<Insn>(static_cast<uint32_t>(rel_offset));
    return word;
}

/// Cat0 `bany [!]p0.<pred_comp>, #rel_offset` (`ir3-cat0.xml`, OPC=0001, BRTYPE=100).
[[nodiscard]] constexpr Insn emit_bany(uint8_t pred_comp,
                                       int32_t rel_offset,
                                       bool invert = false,
                                       SyncFlags flags = {}) noexcept {
    Insn word = encode_cat0(0x1u, flags);
    word |= static_cast<Insn>(pred_comp & 0x3u) << 53;
    if (invert) word |= (1ull << 52);
    word |= (4ull << 37); // BRTYPE = 100 (bany)
    word |= static_cast<Insn>(static_cast<uint32_t>(rel_offset));
    return word;
}

/// Cat0 `ball [!]p0.<pred_comp>, #rel_offset` (`ir3-cat0.xml`, OPC=0001, BRTYPE=101).
[[nodiscard]] constexpr Insn emit_ball(uint8_t pred_comp,
                                       int32_t rel_offset,
                                       bool invert = false,
                                       SyncFlags flags = {}) noexcept {
    Insn word = encode_cat0(0x1u, flags);
    word |= static_cast<Insn>(pred_comp & 0x3u) << 53;
    if (invert) word |= (1ull << 52);
    word |= (5ull << 37); // BRTYPE = 101 (ball)
    word |= static_cast<Insn>(static_cast<uint32_t>(rel_offset));
    return word;
}

/// Cat1 `mov.<type><type> dst, imm32` (`ir3-cat1.xml` `mov-immed`, `bits[54:53]=10`).
[[nodiscard]] constexpr Insn emit_mov_imm(Reg dst,
                                          DataType type,
                                          uint32_t imm32,
                                          SyncFlags flags = {}) noexcept {
    const bool is_16b = (type == DataType::F16 || type == DataType::U16 ||
                         type == DataType::S16 || type == DataType::U8);
    if (is_16b) imm32 &= 0xffffu;
    Insn word = (1ull << 61); // cat1
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    // OPC [58:57] = 00, ROUND [56:55] = 00
    word |= (2ull << 53); // mov-immed form [54:53]=10
    word |= static_cast<Insn>(static_cast<uint8_t>(type) & 0x7u) << 50; // SRC_TYPE
    word |= static_cast<Insn>(static_cast<uint8_t>(type) & 0x7u) << 46; // DST_TYPE
    if (flags.ul) word |= (1ull << 45);
    if (flags.ss) word |= (1ull << 44);
    word |= static_cast<Insn>(flags.repeat & 0x3u) << 40;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= static_cast<Insn>(imm32);
    return word;
}

/// Cat1 `mov`/`cov dst, src` (`ir3-cat1.xml` `mov-gpr`, `bits[54:53]=00`).
[[nodiscard]] constexpr Insn emit_mov_gpr(Reg dst,
                                          DataType dst_type,
                                          Reg src,
                                          DataType src_type,
                                          SyncFlags flags = {},
                                          bool last_use = false,
                                          bool sat = false) noexcept {
    Insn word = (1ull << 61); // cat1
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    // [54:53]=00 for mov-gpr
    word |= static_cast<Insn>(static_cast<uint8_t>(src_type) & 0x7u) << 50;
    word |= static_cast<Insn>(static_cast<uint8_t>(dst_type) & 0x7u) << 46;
    if (flags.ul) word |= (1ull << 45);
    if (flags.ss) word |= (1ull << 44);
    if (sat) word |= (1ull << 42);
    word |= static_cast<Insn>(flags.repeat & 0x3u) << 40;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    if (last_use) word |= (1ull << 10);
    word |= static_cast<Insn>(src.encoded_id());
    return word;
}

/// Cat1 `mov`/`cov dst, cN.c` (`ir3-cat1.xml` `mov-const`, `bits[54:53]=01`) with explicit src/dst types.
[[nodiscard]] constexpr Insn emit_cov_const(Reg dst,
                                            DataType dst_type,
                                            uint16_t const_id,
                                            DataType src_type,
                                            SyncFlags flags = {}) noexcept {
    Insn word = (1ull << 61); // cat1
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (1ull << 53); // mov-const [54:53]=01
    word |= static_cast<Insn>(static_cast<uint8_t>(src_type) & 0x7u) << 50;
    word |= static_cast<Insn>(static_cast<uint8_t>(dst_type) & 0x7u) << 46;
    if (flags.ul) word |= (1ull << 45);
    if (flags.ss) word |= (1ull << 44);
    word |= static_cast<Insn>(flags.repeat & 0x3u) << 40;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= static_cast<Insn>(const_id & 0x7ffu);
    return word;
}

/// Cat1 `mov dst, cN.c` (`ir3-cat1.xml` `mov-const`, `bits[54:53]=01`).
[[nodiscard]] constexpr Insn emit_mov_const(Reg dst,
                                            DataType type,
                                            uint16_t const_id,
                                            SyncFlags flags = {}) noexcept {
    return emit_cov_const(dst, type, const_id, type, flags);
}

/// Cat1 `movmsk.w{32,64,96,128} shared_dst` (`ir3-cat1.xml`, OPC=11, u32/u32).
/// `width_32_64_96_128` accepts 32/64/96/128 (or repeat 0..3).
[[nodiscard]] constexpr Insn emit_movmsk(Reg shared_dst,
                                         uint8_t width_32_64_96_128,
                                         SyncFlags flags = {}) noexcept {
    const uint8_t rpt = (width_32_64_96_128 <= 3u)
                            ? width_32_64_96_128
                            : static_cast<uint8_t>(((width_32_64_96_128 / 32u) - 1u) & 0x3u);
    Insn word = (1ull << 61); // cat1
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (3ull << 57);     // OPC = 11 (movmsk)
    word |= (3ull << 50);     // SRC_TYPE = u32 (011)
    word |= (3ull << 46);     // DST_TYPE = u32 (011)
    if (flags.ul) word |= (1ull << 45);
    if (flags.ss) word |= (1ull << 44);
    word |= static_cast<Insn>(rpt & 0x3u) << 40;
    word |= static_cast<Insn>(shared_dst.encoded_id()) << 32;
    return word;
}

/// Cat1 `movs.<type><type> shared_dst, src, lane` (`ir3-cat1.xml` `movs-immed`).
[[nodiscard]] constexpr Insn emit_movs_imm(Reg shared_dst,
                                           Reg src,
                                           DataType type,
                                           uint8_t lane_0_127,
                                           SyncFlags flags = {}) noexcept {
    Insn word = (1ull << 61); // cat1
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    // [58:57]=00, [54:53]=00
    word |= static_cast<Insn>(static_cast<uint8_t>(type) & 0x7u) << 50;
    word |= static_cast<Insn>(static_cast<uint8_t>(type) & 0x7u) << 46;
    if (flags.ul) word |= (1ull << 45);
    if (flags.ss) word |= (1ull << 44);
    word |= static_cast<Insn>(flags.repeat & 0x3u) << 40;
    word |= static_cast<Insn>(shared_dst.encoded_id()) << 32;
    word |= (1ull << 31); // MOVS = 1
    // [30]=0 (immediate invocation)
    word |= static_cast<Insn>(lane_0_127 & 0x7fu) << 23;
    word |= static_cast<Insn>(src.encoded_id());
    return word;
}

/// Cat1 `movs.<type><type> shared_dst, src, a0.x` (`ir3-cat1.xml` `movs-a0`).
[[nodiscard]] constexpr Insn emit_movs_a0(Reg shared_dst,
                                          Reg src,
                                          DataType type,
                                          SyncFlags flags = {}) noexcept {
    Insn word = (1ull << 61); // cat1
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= static_cast<Insn>(static_cast<uint8_t>(type) & 0x7u) << 50;
    word |= static_cast<Insn>(static_cast<uint8_t>(type) & 0x7u) << 46;
    if (flags.ul) word |= (1ull << 45);
    if (flags.ss) word |= (1ull << 44);
    word |= static_cast<Insn>(flags.repeat & 0x3u) << 40;
    word |= static_cast<Insn>(shared_dst.encoded_id()) << 32;
    word |= (1ull << 31); // MOVS = 1
    word |= (1ull << 30); // USE_A0 = 1
    word |= static_cast<Insn>(src.encoded_id());
    return word;
}

/// Cat1 `mova a0.x, src` (`ir3-cat1.xml`: DST=0xf4, SRC_TYPE=s16 (4), DST_TYPE=s16 (4), form=gpr).
[[nodiscard]] constexpr Insn emit_mova_gpr(Reg src,
                                           SyncFlags flags = {}) noexcept {
    Insn word = (1ull << 61); // cat1
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    // [58:57]=00, [54:53]=00 (mov-gpr)
    word |= (4ull << 50); // SRC_TYPE = s16
    word |= (4ull << 46); // DST_TYPE = s16
    if (flags.ul) word |= (1ull << 45);
    if (flags.ss) word |= (1ull << 44);
    word |= static_cast<Insn>(flags.repeat & 0x3u) << 40;
    word |= (0xf4ull << 32); // DST = a0.x
    word |= static_cast<Insn>(src.encoded_id());
    return word;
}

/// Cat2 1-src or 2-src ALU (`ir3-cat2.xml`).
[[nodiscard]] constexpr Insn emit_cat2(Cat2Op op,
                                       Reg dst,
                                       MultiSrc src1,
                                       MultiSrc src2,
                                       bool full_src,
                                       bool sat = false,
                                       Cond cond = Cond::Lt,
                                       SyncFlags flags = {}) noexcept {
    Insn word = (2ull << 61); // cat2
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= static_cast<Insn>(static_cast<uint8_t>(op) & 0x3fu) << 53;
    if (full_src) word |= (1ull << 52);
    word |= static_cast<Insn>(static_cast<uint8_t>(cond) & 0x7u) << 48;
    const bool dst_half = (dst.file == RegFile::Half) && !dst.is_p0();
    const bool dst_conv = !dst.is_p0() && (dst_half == full_src);
    if (dst_conv) word |= (1ull << 46);
    if (flags.ul) word |= (1ull << 45);
    if (flags.ss) word |= (1ull << 44);
    if (sat) word |= (1ull << 42);
    word |= static_cast<Insn>(flags.repeat & 0x3u) << 40;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= static_cast<Insn>(src2.encode()) << 16;
    word |= static_cast<Insn>(src1.encode());
    return word;
}

/// Cat2 `bary.f` / `flat.b` fragment varying interpolation (`ir3-cat2.xml`).
[[nodiscard]] constexpr Insn emit_bary_f(Reg dst,
                                         uint32_t varying_slot,
                                         Reg ij_reg,
                                         bool end_interp = false,
                                         bool flat = false,
                                         SyncFlags flags = {}) noexcept {
    Insn word = emit_cat2(Cat2Op::BaryF, dst, MultiSrc::from_imm11(static_cast<int32_t>(varying_slot)),
                          MultiSrc::from_gpr(ij_reg), true, false, Cond::Lt, flags);
    if (flat) word |= (1ull << 50);
    if (end_interp) word |= (1ull << 47);
    return word;
}

[[nodiscard]] constexpr Insn emit_flat_b(Reg dst,
                                         uint32_t varying_slot,
                                         Reg ij_reg,
                                         bool end_interp = false,
                                         SyncFlags flags = {}) noexcept {
    return emit_bary_f(dst, varying_slot, ij_reg, end_interp, true, flags);
}

/// Cat5 `sam (type)(wrmask) dst, uv, s#samp, t#tex` (`ir3-cat5.xml`).
[[nodiscard]] constexpr Insn emit_sam_2d(Reg dst,
                                         Reg uv_reg,
                                         uint8_t tex_idx,
                                         uint8_t samp_idx,
                                         DataType dst_type,
                                         uint8_t wrmask = 0xfu,
                                         bool uv_full = true,
                                         SyncFlags flags = {}) noexcept {
    Insn word = (5ull << 61); // cat5
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (0x03ull << 54); // OPC=00011 (sam)
    word |= static_cast<Insn>(static_cast<uint8_t>(dst_type) & 0x7u) << 44;
    word |= static_cast<Insn>(wrmask & 0xfu) << 40;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= static_cast<Insn>(tex_idx & 0x7fu) << 25;
    word |= static_cast<Insn>(samp_idx & 0xfu) << 21;
    word |= static_cast<Insn>(uv_reg.encoded_id()) << 1;
    if (uv_full) word |= 1ull;
    return word;
}

/// Cat5 `sam.3d (type)(wrmask) dst, uvw, s#samp, t#tex` (`ir3-cat5.xml`: bit 48 = 3D).
[[nodiscard]] constexpr Insn emit_sam_3d(Reg dst,
                                         Reg uvw_reg,
                                         uint8_t tex_idx,
                                         uint8_t samp_idx,
                                         DataType dst_type,
                                         uint8_t wrmask = 0xfu,
                                         bool uvw_full = true,
                                         SyncFlags flags = {}) noexcept {
    return emit_sam_2d(dst, uvw_reg, tex_idx, samp_idx, dst_type, wrmask, uvw_full, flags) |
           (1ull << 48);
}

/// Cat5 `isam (type)(wrmask) dst, coord, s#samp, t#tex` (`ir3-cat5.xml`, OPC=00000).
/// Bit 18 is `.1d` (`IR3_INSTR_1D`, used for 1D `isam.v` SSBO loads): MUST be 0 for normal 2D `isam`
/// (setting bit 18 encodes `isam.1d`, which ignores the Y coordinate on Adreno 750 silicon!).
[[nodiscard]] constexpr Insn emit_isam_2d(Reg dst,
                                          Reg coord_reg,
                                          uint8_t tex_idx,
                                          uint8_t samp_idx,
                                          DataType dst_type,
                                          uint8_t wrmask = 0xfu,
                                          bool coord_full = true,
                                          SyncFlags flags = {}) noexcept {
    Insn word = (5ull << 61); // cat5
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    // OPC=00000 (isam), [18]=0 (2D+ integer fetch; bit 18=1 is `.1d`).
    word |= static_cast<Insn>(static_cast<uint8_t>(dst_type) & 0x7u) << 44;
    word |= static_cast<Insn>(wrmask & 0xfu) << 40;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= static_cast<Insn>(tex_idx & 0x7fu) << 25;
    word |= static_cast<Insn>(samp_idx & 0xfu) << 21;
    word |= static_cast<Insn>(coord_reg.encoded_id()) << 1;
    if (coord_full) word |= 1ull;
    return word;
}

/// Cat5 `isaml (type)(wrmask) dst, coord_reg, lod_reg, s#samp, t#tex` (`ir3-cat5.xml`, OPC=00001).
/// Integer texel fetch at `(x, y)` in `coord_reg` (SRC1) with explicit integer mip level in
/// `lod_reg` (SRC2 [16:9]); extends `#instruction-cat5-tex` with no `.1d` quirk bit.
[[nodiscard]] constexpr Insn emit_isaml_2d(Reg dst,
                                           Reg coord_reg,
                                           Reg lod_reg,
                                           uint8_t tex_idx,
                                           uint8_t samp_idx,
                                           DataType dst_type,
                                           uint8_t wrmask = 0xfu,
                                           bool coord_full = true,
                                           SyncFlags flags = {}) noexcept {
    Insn word = (5ull << 61); // cat5
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (0x01ull << 54); // OPC=00001 (isaml)
    word |= static_cast<Insn>(static_cast<uint8_t>(dst_type) & 0x7u) << 44;
    word |= static_cast<Insn>(wrmask & 0xfu) << 40;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= static_cast<Insn>(tex_idx & 0x7fu) << 25;
    word |= static_cast<Insn>(samp_idx & 0xfu) << 21;
    word |= static_cast<Insn>(lod_reg.encoded_id()) << 9;
    word |= static_cast<Insn>(coord_reg.encoded_id()) << 1;
    if (coord_full) word |= 1ull;
    return word;
}

/// Cat5 `samb (type)(wrmask) dst, coord_reg, bias_reg, s#samp, t#tex` (`ir3-cat5.xml`, OPC=00100).
/// Samples 2D texture with float LOD bias in `bias_reg` (SRC2 [16:9]); `coord_reg` holds `(u, v)`.
[[nodiscard]] constexpr Insn emit_samb_2d(Reg dst,
                                          Reg coord_reg,
                                          Reg bias_reg,
                                          uint8_t tex_idx,
                                          uint8_t samp_idx,
                                          DataType dst_type = DataType::F32,
                                          uint8_t wrmask = 0xfu,
                                          bool coord_full = true,
                                          SyncFlags flags = {}) noexcept {
    Insn word = (5ull << 61); // cat5
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (0x04ull << 54); // OPC=00100 (samb)
    word |= static_cast<Insn>(static_cast<uint8_t>(dst_type) & 0x7u) << 44;
    word |= static_cast<Insn>(wrmask & 0xfu) << 40;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= static_cast<Insn>(tex_idx & 0x7fu) << 25;
    word |= static_cast<Insn>(samp_idx & 0xfu) << 21;
    word |= static_cast<Insn>(bias_reg.encoded_id()) << 9;
    word |= static_cast<Insn>(coord_reg.encoded_id()) << 1;
    if (coord_full) word |= 1ull;
    return word;
}

/// Cat5 `saml (type)(wrmask) dst, coord_reg, lod_reg, s#samp, t#tex` (`ir3-cat5.xml`, OPC=00101).
/// Samples 2D texture with explicit float LOD in `lod_reg` (SRC2 [16:9]); `coord_reg` holds `(u, v)`.
[[nodiscard]] constexpr Insn emit_saml_2d(Reg dst,
                                          Reg coord_reg,
                                          Reg lod_reg,
                                          uint8_t tex_idx,
                                          uint8_t samp_idx,
                                          DataType dst_type = DataType::F32,
                                          uint8_t wrmask = 0xfu,
                                          bool coord_full = true,
                                          SyncFlags flags = {}) noexcept {
    Insn word = (5ull << 61); // cat5
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (0x05ull << 54); // OPC=00101 (saml)
    word |= static_cast<Insn>(static_cast<uint8_t>(dst_type) & 0x7u) << 44;
    word |= static_cast<Insn>(wrmask & 0xfu) << 40;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= static_cast<Insn>(tex_idx & 0x7fu) << 25;
    word |= static_cast<Insn>(samp_idx & 0xfu) << 21;
    word |= static_cast<Insn>(lod_reg.encoded_id()) << 9;
    word |= static_cast<Insn>(coord_reg.encoded_id()) << 1;
    if (coord_full) word |= 1ull;
    return word;
}

/// Cat5 `saml.3d (type)(wrmask) dst, uvw_reg, lod_reg, s#samp, t#tex` (`ir3-cat5.xml`: bit 48 = 3D).
[[nodiscard]] constexpr Insn emit_saml_3d(Reg dst,
                                          Reg uvw_reg,
                                          Reg lod_reg,
                                          uint8_t tex_idx,
                                          uint8_t samp_idx,
                                          DataType dst_type = DataType::F32,
                                          uint8_t wrmask = 0xfu,
                                          bool uvw_full = true,
                                          SyncFlags flags = {}) noexcept {
    return emit_saml_2d(dst, uvw_reg, lod_reg, tex_idx, samp_idx, dst_type, wrmask, uvw_full,
                        flags) |
           (1ull << 48);
}

/// Cat5 `getsize (type)(wrmask) dst, lod_reg, t#tex` (`ir3-cat5.xml`, OPC=01010).
/// Returns `(width, height, depth, ?)` at mip level `lod_reg` into `dst.xyzw`.
[[nodiscard]] constexpr Insn emit_getsize_2d(Reg dst,
                                             Reg lod_reg,
                                             uint8_t tex_idx,
                                             DataType dst_type = DataType::U32,
                                             uint8_t wrmask = 0xfu,
                                             SyncFlags flags = {}) noexcept {
    Insn word = (5ull << 61); // cat5
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (0x0aull << 54); // OPC=01010 (getsize)
    word |= static_cast<Insn>(static_cast<uint8_t>(dst_type) & 0x7u) << 44;
    word |= static_cast<Insn>(wrmask & 0xfu) << 40;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= static_cast<Insn>(tex_idx & 0x7fu) << 25;
    word |= static_cast<Insn>(lod_reg.encoded_id()) << 1;
    word |= 1ull; // FULL=1 (u32 lod)
    return word;
}

/// Cat5 `getinfo (type)(wrmask) dst, t#tex` (`ir3-cat5.xml`, OPC=01101).
/// Returns `(fmt, order, levels-1, samples)` into `dst.xyzw` (A6XX/A7XX `levels` is 0-based).
[[nodiscard]] constexpr Insn emit_getinfo_2d(Reg dst,
                                             uint8_t tex_idx,
                                             DataType dst_type = DataType::U32,
                                             uint8_t wrmask = 0xfu,
                                             SyncFlags flags = {}) noexcept {
    Insn word = (5ull << 61); // cat5
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (0x0dull << 54); // OPC=01101 (getinfo)
    word |= static_cast<Insn>(static_cast<uint8_t>(dst_type) & 0x7u) << 44;
    word |= static_cast<Insn>(wrmask & 0xfu) << 40;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= static_cast<Insn>(tex_idx & 0x7fu) << 25;
    return word;
}

/// Cat5 screen-space partial derivative `dsx` (OPC=01110) / `dsy` (OPC=01111) (`ir3-cat5.xml`).
/// Scalar 1-src Cat5 `(sy)` producer; `dst_type` must be `F16` (`hrN`) or `F32` (`rN`).
[[nodiscard]] constexpr Insn emit_cat5_deriv(uint8_t opc,
                                             Reg dst,
                                             Reg src,
                                             DataType dst_type,
                                             SyncFlags flags = {}) noexcept {
    Insn word = (5ull << 61); // cat5
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (static_cast<Insn>(opc & 0x1fu) << 54);
    word |= static_cast<Insn>(static_cast<uint8_t>(dst_type) & 0x7u) << 44;
    word |= (0x1ull << 40); // WRMASK = 0x1 (.x scalar)
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= static_cast<Insn>(src.encoded_id()) << 1;
    if (!src.is_half()) word |= 1ull; // FULL=1 for rN, 0 for hrN
    return word;
}

[[nodiscard]] constexpr Insn emit_dsx(Reg dst,
                                      Reg src,
                                      DataType dst_type,
                                      SyncFlags flags = {}) noexcept {
    return emit_cat5_deriv(0x0eu, dst, src, dst_type, flags);
}

[[nodiscard]] constexpr Insn emit_dsy(Reg dst,
                                      Reg src,
                                      DataType dst_type,
                                      SyncFlags flags = {}) noexcept {
    return emit_cat5_deriv(0x0fu, dst, src, dst_type, flags);
}

/// Cat5 `brcst.active.w{2,4,8,16} (type)(wrmask) dst, src` (`ir3-cat5.xml`, [58:53]=0x3e).
[[nodiscard]] constexpr Insn emit_brcst_active(Reg dst,
                                               Reg src,
                                               uint8_t cluster_log2_minus1,
                                               DataType type,
                                               uint8_t wrmask = 1u,
                                               SyncFlags flags = {}) noexcept {
    Insn word = (5ull << 61); // cat5
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (0x3eull << 53); // [58:53] = 111110 (brcst.active)
    word |= static_cast<Insn>(static_cast<uint8_t>(type) & 0x7u) << 44;
    word |= static_cast<Insn>(wrmask & 0xfu) << 40;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= static_cast<Insn>(cluster_log2_minus1 & 0x3u) << 19; // 0=w2,1=w4,2=w8,3=w16
    word |= static_cast<Insn>(src.encoded_id()) << 1;
    if (!src.is_half()) word |= 1ull;
    return word;
}

/// Cat5 `quad_shuffle.{brcst,horiz,vert,diag} (type)(wrmask) dst, src[, lane_reg]` (`ir3-cat5.xml`, [58:53]=0x3f).
/// `variant_0_3`: 0=brcst, 1=horiz, 2=vert, 3=diag.
[[nodiscard]] constexpr Insn emit_quad_shuffle(uint8_t variant_0_3,
                                               Reg dst,
                                               Reg src,
                                               Reg lane_reg,
                                               DataType type,
                                               uint8_t wrmask = 1u,
                                               SyncFlags flags = {}) noexcept {
    const uint8_t var = variant_0_3 & 0x3u;
    Insn word = (5ull << 61); // cat5
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (0x3full << 53); // [58:53] = 111111 (quad_shuffle)
    word |= static_cast<Insn>(static_cast<uint8_t>(type) & 0x7u) << 44;
    word |= static_cast<Insn>(wrmask & 0xfu) << 40;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= static_cast<Insn>(var) << 19;
    if (var == 0u) {
        word |= static_cast<Insn>(lane_reg.encoded_id()) << 9;
    }
    word |= static_cast<Insn>(src.encoded_id()) << 1;
    if (!src.is_half()) word |= 1ull;
    return word;
}

/// Unified Cat5 texture/gather/query instruction descriptor (`ir3-cat5.xml`, bindful & bindless).
struct Cat5TexDesc {
    uint8_t opc = 0x03u; // 0x00=isam,0x01=isaml,0x02=isamm,0x03=sam,0x04=samb,0x05=saml,0x06=samgq,
                         // 0x07=getlod,0x0a=getsize,0x0b=getbuf,0x0d=getinfo,0x10..0x13=gather4{r,g,b,a}
    Reg dst{};
    Reg src1{};
    Reg src2{};
    bool has_src1 = true;
    bool has_src2 = false;
    bool src_full = true;
    DataType dst_type = DataType::F32;
    uint8_t wrmask = 0xfu;
    uint8_t tex_idx = 0u;
    uint8_t samp_idx = 0u;
    bool is_3d = false;       // bit 48 (.3d)
    bool is_array = false;    // bit 49 (.a)
    bool is_shadow = false;   // bit 50 (.s)
    bool has_offset = false;  // bit 52 (.o)
    bool is_1d_isam = false;  // bit 18=1 for .1d (isam.v SSBO loads) vs bit 18=0 for normal 1D/2D/3D/Array isam (opc==0x00 ONLY)
    bool bindless = false;    // bit 51 (S2EN_BINDLESS)
    uint8_t base = 0u;        // 0..7 -> BASE_LO bit 47, BASE_HI [20:19]
    uint8_t desc_mode = 5u;   // [31:29]: 5=uniform, 2=nonuniform, 6=imm
    uint8_t src3 = 0u;        // [28:21]: GPR encoded_id (modes 2/5) or (tex<<4)|samp (mode 6)
    SyncFlags flags{};
};

/// Unified Cat5 texture/gather/query emitter supporting bindful and bindless modes (`ir3-cat5.xml`).
[[nodiscard]] constexpr Insn emit_cat5_tex(const Cat5TexDesc& d) noexcept {
    Insn word = (5ull << 61); // cat5
    if (d.flags.sy) word |= (1ull << 60);
    if (d.flags.jp) word |= (1ull << 59);
    word |= static_cast<Insn>(d.opc & 0x1fu) << 54;
    if (d.has_offset) word |= (1ull << 52);
    if (d.bindless) word |= (1ull << 51);
    if (d.is_shadow) word |= (1ull << 50);
    if (d.is_array) word |= (1ull << 49);
    if (d.is_3d) word |= (1ull << 48);
    word |= static_cast<Insn>(static_cast<uint8_t>(d.dst_type) & 0x7u) << 44;
    word |= static_cast<Insn>(d.wrmask & 0xfu) << 40;
    word |= static_cast<Insn>(d.dst.encoded_id()) << 32;
    if (d.bindless) {
        word |= static_cast<Insn>(d.base & 0x1u) << 47;        // BASE_LO
        word |= static_cast<Insn>((d.base >> 1u) & 0x3u) << 19; // BASE_HI
        word |= static_cast<Insn>(d.desc_mode & 0x7u) << 29;    // DESC_MODE
        word |= static_cast<Insn>(d.src3) << 21;                // SRC3
    } else {
        word |= static_cast<Insn>(d.tex_idx & 0x7fu) << 25;
        word |= static_cast<Insn>(d.samp_idx & 0xfu) << 21;
    }
    if (d.opc == 0x00u && d.is_1d_isam) {
        word |= (1ull << 18); // bit 18 = 1 is .1d flag (normal 1D/2D/3D/Array isam leaves bit 18 = 0)
    }
    if (d.has_src2 || d.has_offset) {
        word |= static_cast<Insn>(d.src2.encoded_id()) << 9;
    }
    if (d.has_src1) {
        word |= static_cast<Insn>(d.src1.encoded_id()) << 1;
        if (d.src_full) word |= 1ull;
    }
    return word;
}

/// Cat3 src1/src3 operand descriptor (`ir3-cat3.xml` `#cat3-src`, 13 bits).
struct Cat3Src {
    bool is_const = false;
    Reg reg{};
    uint16_t const_id = 0;
    bool neg = false;
    bool last_use = false;

    static constexpr Cat3Src from_gpr(Reg r, bool neg = false, bool last = false) noexcept {
        return Cat3Src{false, r, 0u, neg, last};
    }

    static constexpr Cat3Src from_const(uint16_t cid, bool neg = false) noexcept {
        return Cat3Src{true, Reg{RegFile::Const, static_cast<uint8_t>(cid >> 2),
                                 static_cast<uint8_t>(cid & 0x3u)},
                       static_cast<uint16_t>(cid & 0x7ffu), neg, false};
    }

    [[nodiscard]] constexpr uint16_t encode() const noexcept {
        if (is_const) {
            // [12]=1, [11]=0, [10:0]=const_id (`#cat3-src-const-or-immed`)
            return static_cast<uint16_t>((1u << 12) | (const_id & 0x7ffu));
        }
        // [12:11]=00, [10]=LAST, [9:8]=00, [7:0]=regid (`#cat3-src-gpr`)
        uint16_t v = static_cast<uint16_t>(reg.encoded_id());
        if (last_use) v |= (1u << 10);
        return v;
    }
};

/// Cat3 3-src FMA / select with optional constant-file src1 or src3 (`ir3-cat3.xml`).
[[nodiscard]] constexpr Insn emit_cat3_ex(Cat3Op op,
                                          Reg dst,
                                          Cat3Src src1,
                                          Reg src2,
                                          Cat3Src src3,
                                          bool sat = false,
                                          SyncFlags flags = {},
                                          bool src2_neg = false) noexcept {
    Insn word = (3ull << 61); // cat3
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= static_cast<Insn>(static_cast<uint8_t>(op) & 0xfu) << 55;
    word |= static_cast<Insn>(src2.encoded_id()) << 47;
    const bool src_full = (op == Cat3Op::MadshM16 || op == Cat3Op::MadU24 ||
                           op == Cat3Op::MadS24 || op == Cat3Op::MadF32 ||
                           op == Cat3Op::SelB32 || op == Cat3Op::SelS32 ||
                           op == Cat3Op::SelF32);
    const bool dst_half = (dst.file == RegFile::Half) && !dst.is_p0();
    const bool dst_conv = !dst.is_p0() && (dst_half == src_full);
    if (dst_conv) word |= (1ull << 46);
    if (flags.ul) word |= (1ull << 45);
    if (flags.ss) word |= (1ull << 44);
    if (sat) word |= (1ull << 42);
    word |= static_cast<Insn>(flags.repeat & 0x3u) << 40;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    if (src3.neg) word |= (1ull << 31);
    if (src2_neg) word |= (1ull << 30);
    word |= static_cast<Insn>(src3.encode() & 0x1fffu) << 16;
    if (src1.neg) word |= (1ull << 14);
    // [13]=0 (AL_OP=0)
    word |= static_cast<Insn>(src1.encode() & 0x1fffu);
    return word;
}

/// Cat3 3-src FMA / select (`ir3-cat3.xml`, GPR operands; supports `mad.f16` on `hrN` and `mad.f32` on `rN`).
[[nodiscard]] constexpr Insn emit_cat3(Cat3Op op,
                                       Reg dst,
                                       Reg src1,
                                       Reg src2,
                                       Reg src3,
                                       bool sat = false,
                                       SyncFlags flags = {},
                                       bool src1_neg = false,
                                       bool src2_neg = false,
                                       bool src3_neg = false) noexcept {
    return emit_cat3_ex(op, dst, Cat3Src::from_gpr(src1, src1_neg), src2,
                        Cat3Src::from_gpr(src3, src3_neg), sat, flags, src2_neg);
}

/// Cat4 EFU / transcendental (`ir3-cat4.xml`).
[[nodiscard]] constexpr Insn emit_cat4(Cat4Op op,
                                       Reg dst,
                                       MultiSrc src,
                                       bool full_src,
                                       bool sat = false,
                                       SyncFlags flags = {}) noexcept {
    Insn word = (4ull << 61); // cat4
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= static_cast<Insn>(static_cast<uint8_t>(op) & 0x3fu) << 53;
    if (full_src) word |= (1ull << 52);
    const bool dst_half = (dst.file == RegFile::Half) && !dst.is_p0();
    const bool dst_conv = !dst.is_p0() && (dst_half == full_src);
    if (dst_conv) word |= (1ull << 46);
    if (flags.ul) word |= (1ull << 45);
    if (flags.ss) word |= (1ull << 44);
    if (sat) word |= (1ull << 42);
    word |= static_cast<Insn>(flags.repeat & 0x3u) << 40;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= static_cast<Insn>(src.encode());
    return word;
}

/// Cat6 `ldg.<type> dst, g[addr_base + byte_offset], dwords` (`ir3-cat6.xml` imm-offset form).
/// `addr_base` is a 64-bit pointer stored in `(addr_base, addr_base + 1)`. `dwords` is 1..4.
[[nodiscard]] constexpr Insn emit_ldg_imm(Reg dst,
                                          Reg addr_base,
                                          int32_t byte_offset,
                                          DataType type,
                                          uint8_t dwords = 1u,
                                          SyncFlags flags = {}) noexcept {
    Insn word = (6ull << 61); // cat6
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    // OPC=00000 [58:54], [53:52]=00
    word |= static_cast<Insn>(static_cast<uint8_t>(type) & 0x7u) << 49;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= static_cast<Insn>(dwords & 0x7u) << 24;
    word |= (1ull << 23);
    // [22]=0 (imm offset ldg)
    word |= static_cast<Insn>(addr_base.encoded_id()) << 14;
    word |= static_cast<Insn>(byte_offset & 0x1fff) << 1;
    word |= 1ull; // bit0=1
    return word;
}

/// Cat6 `stg.<type> g[addr_base + byte_offset], src_val, dwords` (`ir3-cat6.xml` imm-offset form).
/// `addr_base` is a 64-bit pointer stored in `(addr_base, addr_base + 1)`. `dwords` is 1..4.
[[nodiscard]] constexpr Insn emit_stg_imm(Reg addr_base,
                                          int32_t byte_offset,
                                          Reg src_val,
                                          DataType type,
                                          uint8_t dwords = 1u,
                                          SyncFlags flags = {}) noexcept {
    Insn word = (6ull << 61); // cat6
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (0x3ull << 54); // OPC=00011 (stg)
    // [53]=0, [52]=0 (imm offset stg form)
    word |= static_cast<Insn>(static_cast<uint8_t>(type) & 0x7u) << 49;
    word |= static_cast<Insn>(addr_base.encoded_id()) << 41;
    word |= (1ull << 40); // DST_OFF=1
    word |= static_cast<Insn>(byte_offset & 0xff) << 32;
    word |= static_cast<Insn>(dwords & 0x7u) << 24;
    word |= (1ull << 23); // SIZE_IMM=1 (bit 23, matching ldg/ldl/stl/ldlw/stlw)
    word |= static_cast<Insn>((byte_offset >> 8) & 0x1f) << 9;
    word |= static_cast<Insn>(src_val.encoded_id()) << 1;
    return word;
}

/// Cat6 `ldl.<type> dst, l[offset_reg + byte_offset], elems` (`ir3-cat6.xml`, OPC=00001).
/// `offset_reg` is a single 32-bit GPR holding byte offset into workgroup local memory (LM).
[[nodiscard]] constexpr Insn emit_ldl_imm(Reg dst,
                                          Reg offset_reg,
                                          int32_t byte_offset,
                                          DataType type,
                                          uint8_t elems = 1u,
                                          SyncFlags flags = {}) noexcept {
    Insn word = (6ull << 61); // cat6
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (0x1ull << 54); // OPC=00001 (ldl)
    word |= static_cast<Insn>(static_cast<uint8_t>(type) & 0x7u) << 49;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= static_cast<Insn>(elems) << 24;
    word |= (1ull << 23);
    word |= static_cast<Insn>(offset_reg.encoded_id()) << 14;
    word |= static_cast<Insn>(byte_offset & 0x1fff) << 1;
    word |= 1ull; // bit0=1
    return word;
}

/// Cat6 `stl.<type> l[offset_reg + byte_offset], src_val, elems` (`ir3-cat6.xml`, OPC=00100).
/// `offset_reg` is a single 32-bit GPR holding byte offset into workgroup local memory (LM).
[[nodiscard]] constexpr Insn emit_stl_imm(Reg offset_reg,
                                          int32_t byte_offset,
                                          Reg src_val,
                                          DataType type,
                                          uint8_t elems = 1u,
                                          SyncFlags flags = {}) noexcept {
    Insn word = (6ull << 61); // cat6
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (0x4ull << 54); // OPC=00100 (stl)
    word |= static_cast<Insn>(static_cast<uint8_t>(type) & 0x7u) << 49;
    word |= static_cast<Insn>(offset_reg.encoded_id()) << 41;
    word |= (1ull << 40); // DST_OFF=1
    word |= static_cast<Insn>(byte_offset & 0xff) << 32;
    word |= static_cast<Insn>(elems) << 24;
    word |= (1ull << 23);
    word |= static_cast<Insn>((byte_offset >> 8) & 0x1f) << 9;
    word |= static_cast<Insn>(src_val.encoded_id()) << 1;
    return word;
}

/// Cat6 `ldlw.<type> dst, l[offset_reg + byte_offset], elems` (`ir3-cat6.xml`, OPC=01010).
/// A6XX/A7XX compute workgroup shared-memory load (`offset_reg` holds byte offset in LM).
[[nodiscard]] constexpr Insn emit_ldlw_imm(Reg dst,
                                           Reg offset_reg,
                                           int32_t byte_offset,
                                           DataType type,
                                           uint8_t elems = 1u,
                                           SyncFlags flags = {}) noexcept {
    Insn word = (6ull << 61); // cat6
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (0x0aull << 54); // OPC=01010 (ldlw)
    word |= static_cast<Insn>(static_cast<uint8_t>(type) & 0x7u) << 49;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= static_cast<Insn>(elems) << 24;
    word |= (1ull << 23);
    word |= static_cast<Insn>(offset_reg.encoded_id()) << 14;
    word |= static_cast<Insn>(byte_offset & 0x1fff) << 1;
    word |= 1ull; // bit0=1
    return word;
}

/// Cat6 `stlw.<type> l[offset_reg + byte_offset], src_val, elems` (`ir3-cat6.xml`, OPC=01011).
/// A6XX/A7XX compute workgroup shared-memory store (`offset_reg` holds byte offset in LM).
[[nodiscard]] constexpr Insn emit_stlw_imm(Reg offset_reg,
                                           int32_t byte_offset,
                                           Reg src_val,
                                           DataType type,
                                           uint8_t elems = 1u,
                                           SyncFlags flags = {}) noexcept {
    Insn word = (6ull << 61); // cat6
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (0x0bull << 54); // OPC=01011 (stlw)
    word |= static_cast<Insn>(static_cast<uint8_t>(type) & 0x7u) << 49;
    word |= static_cast<Insn>(offset_reg.encoded_id()) << 41;
    word |= (1ull << 40); // DST_OFF=1
    word |= static_cast<Insn>(byte_offset & 0xff) << 32;
    word |= static_cast<Insn>(elems) << 24;
    word |= (1ull << 23);
    word |= static_cast<Insn>((byte_offset >> 8) & 0x1f) << 9;
    word |= static_cast<Insn>(src_val.encoded_id()) << 1;
    return word;
}

/// Cat7 `bar` workgroup execution barrier (`ir3-cat7.xml`, OPC=0000).
/// On A6xx/A7xx, control barrier uses `g=true, l=false` with `(sy)(ss)` to drain async pipes.
[[nodiscard]] constexpr Insn emit_bar(bool g = true,
                                      bool l = false,
                                      bool r = false,
                                      bool w = false,
                                      SyncFlags flags = SyncFlags{.sy = true, .ss = true}) noexcept {
    Insn word = (7ull << 61); // cat7
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    // OPC=0000 [58:55]
    if (g) word |= (1ull << 54);
    if (l) word |= (1ull << 53);
    if (r) word |= (1ull << 52);
    if (w) word |= (1ull << 51);
    word |= (1ull << 49); // cat7-barrier fixed bit [49]=1
    if (flags.ss) word |= (1ull << 44);
    return word;
}

/// Cat7 `fence` memory ordering fence (`ir3-cat7.xml`, OPC=0001).
[[nodiscard]] constexpr Insn emit_fence(bool g = false,
                                        bool l = false,
                                        bool r = true,
                                        bool w = true,
                                        SyncFlags flags = {}) noexcept {
    Insn word = (7ull << 61); // cat7
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (0x1ull << 55); // OPC=0001 (fence)
    if (g) word |= (1ull << 54);
    if (l) word |= (1ull << 53);
    if (r) word |= (1ull << 52);
    if (w) word |= (1ull << 51);
    word |= (1ull << 49); // cat7-barrier fixed bit [49]=1
    if (flags.ss) word |= (1ull << 44);
    return word;
}

/// Cat6 `ldc.<vec4_count>.k.imm c[a1.x], ubo_vec4_off, ubo_idx` (`ir3-cat6.xml` bindful `ldc.k`).
/// Copies `vec4_count` (1..255) vec4 constants from bindful UBO slot `ubo_idx` at vec4 offset
/// `ubo_vec4_off` directly into constant file starting at `c[a1.x]`.
[[nodiscard]] constexpr Insn emit_ldc_k(uint8_t vec4_count,
                                        uint8_t ubo_vec4_off = 0u,
                                        uint8_t ubo_idx = 0u,
                                        SyncFlags flags = {}) noexcept {
    const uint8_t n_m1 = (vec4_count > 0u) ? static_cast<uint8_t>(vec4_count - 1u) : 0u;
    Insn word = (6ull << 61); // cat6
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (3ull << 52);     // [53:52]=11 (ldc.k)
    word |= (3ull << 49);     // TYPE=u32 (011)
    word |= static_cast<Insn>(ubo_idx) << 41;
    word |= static_cast<Insn>(n_m1) << 32;
    word |= static_cast<Insn>(ubo_vec4_off) << 24;
    word |= (1ull << 23);     // SRC1_IM=1 (immediate vec4 offset)
    word |= (1ull << 22);     // cat6-ldc-common bit 22
    word |= (0x1eull << 14);  // OPC=011110 (ldc)
    // BINDLESS=0 (bit 8=0), MODE=00 (imm), BASE=0
    return word;
}

/// Cat6 A6xx/A7xx typed/untyped Image/Buffer load (`ldib.b`, `ir3-cat6.xml` `#instruction-cat6-a6xx-ibo-load-store`).
/// Supports both bindful (`bindless=false, mode=0, base=0`) and bindless (`bindless=true, mode=0..2, base=0..7`).
[[nodiscard]] constexpr Insn emit_ldib_b_ex(Reg dst_reg,
                                            Reg coord_reg,
                                            uint8_t uav_slot_or_reg,
                                            DataType type,
                                            uint8_t dims = 2u,
                                            uint8_t num_comps = 4u,
                                            bool typed = true,
                                            bool bindless = false,
                                            uint8_t mode = 0u,
                                            uint8_t base = 0u,
                                            SyncFlags flags = {}) noexcept {
    const uint8_t d_m1 = (dims >= 1u && dims <= 4u) ? static_cast<uint8_t>(dims - 1u) : 1u;
    const uint8_t c_m1 = (num_comps >= 1u && num_comps <= 4u) ? static_cast<uint8_t>(num_comps - 1u) : 3u;
    Insn word = (6ull << 61); // cat6
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    // [58:54]=0 (OFFSET_LO=0), [53:52]=10 (`ldib.b`)
    word |= (2ull << 52);
    word |= static_cast<Insn>(static_cast<uint8_t>(type) & 0x7u) << 49;
    word |= static_cast<Insn>(uav_slot_or_reg) << 41;
    // [40]=0 (RCK=0)
    word |= static_cast<Insn>(dst_reg.encoded_id()) << 32;   // SRC1 = dst
    word |= static_cast<Insn>(coord_reg.encoded_id()) << 24; // SRC2 = coord
    // [23]=0 (HAS_OFFSET=0), [22:20]=110
    word |= (6ull << 20);
    word |= (0x06ull << 14); // [19:14]=000110 (`ldib.b`)
    word |= static_cast<Insn>(c_m1 & 0x3u) << 12;
    if (typed) word |= (1ull << 11);
    word |= static_cast<Insn>(d_m1 & 0x3u) << 9;
    if (bindless) word |= (1ull << 8);
    word |= static_cast<Insn>(mode & 0x3u) << 6;
    word |= static_cast<Insn>(base & 0x7u) << 1;
    return word;
}

/// Cat6 A6xx/A7xx typed/untyped Image/Buffer load (`ldib.b`, bindful shorthand).
[[nodiscard]] constexpr Insn emit_ldib_b(Reg dst_reg,
                                         Reg coord_reg,
                                         uint8_t uav_slot,
                                         DataType type,
                                         uint8_t dims = 2u,
                                         uint8_t num_comps = 4u,
                                         bool typed = true,
                                         SyncFlags flags = {}) noexcept {
    return emit_ldib_b_ex(dst_reg, coord_reg, uav_slot, type, dims, num_comps, typed,
                          false, 0u, 0u, flags);
}

/// Cat6 A6xx/A7xx typed/untyped Image/Buffer store (`stib.b`, `ir3-cat6.xml` `#instruction-cat6-a6xx-ibo-load-store`).
/// Supports both bindful (`bindless=false, mode=0, base=0`) and bindless (`bindless=true, mode=0..2, base=0..7`).
[[nodiscard]] constexpr Insn emit_stib_b_ex(Reg val_reg,
                                            Reg coord_reg,
                                            uint8_t uav_slot_or_reg,
                                            DataType type,
                                            uint8_t dims = 2u,
                                            uint8_t num_comps = 4u,
                                            bool typed = true,
                                            bool bindless = false,
                                            uint8_t mode = 0u,
                                            uint8_t base = 0u,
                                            SyncFlags flags = {}) noexcept {
    const uint8_t d_m1 = (dims >= 1u && dims <= 4u) ? static_cast<uint8_t>(dims - 1u) : 1u;
    const uint8_t c_m1 = (num_comps >= 1u && num_comps <= 4u) ? static_cast<uint8_t>(num_comps - 1u) : 3u;
    Insn word = (6ull << 61); // cat6
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    // [58:54]=0 (OFFSET_LO=0), [53:52]=10 (`stib.b`)
    word |= (2ull << 52);
    word |= static_cast<Insn>(static_cast<uint8_t>(type) & 0x7u) << 49;
    word |= static_cast<Insn>(uav_slot_or_reg) << 41;
    // [40]=0 (RCK=0)
    word |= static_cast<Insn>(val_reg.encoded_id()) << 32;   // SRC1 = value
    word |= static_cast<Insn>(coord_reg.encoded_id()) << 24; // SRC2 = coord
    // [23]=0 (HAS_OFFSET=0), [22:20]=110
    word |= (6ull << 20);
    word |= (0x1dull << 14); // [19:14]=011101 (`stib.b`)
    word |= static_cast<Insn>(c_m1 & 0x3u) << 12;
    if (typed) word |= (1ull << 11);
    word |= static_cast<Insn>(d_m1 & 0x3u) << 9;
    if (bindless) word |= (1ull << 8);
    word |= static_cast<Insn>(mode & 0x3u) << 6;
    word |= static_cast<Insn>(base & 0x7u) << 1;
    return word;
}

/// Cat6 A6xx/A7xx typed/untyped Image/Buffer store (`stib.b`, bindful shorthand).
[[nodiscard]] constexpr Insn emit_stib_b(Reg val_reg,
                                         Reg coord_reg,
                                         uint8_t uav_slot,
                                         DataType type,
                                         uint8_t dims = 2u,
                                         uint8_t num_comps = 4u,
                                         bool typed = true,
                                         SyncFlags flags = {}) noexcept {
    return emit_stib_b_ex(val_reg, coord_reg, uav_slot, type, dims, num_comps, typed,
                          false, 0u, 0u, flags);
}

/// Cat6 `shfl.{xor,up,down,rup,rdown}.<type> dst, src1, src2` (`ir3-cat6.xml`, OPC=0x1b, [53:52]=10).
/// `mode`: 1=xor, 2=up, 3=down, 6=rup, 7=rdown.
[[nodiscard]] constexpr Insn emit_shfl(uint8_t mode,
                                       Reg dst,
                                       Reg src1,
                                       uint8_t src2_val_or_reg,
                                       bool src2_imm,
                                       DataType type,
                                       SyncFlags flags = {}) noexcept {
    Insn word = (6ull << 61); // cat6
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (0x1bull << 54); // [58:54] = 11011 (shfl)
    word |= (2ull << 52);    // [53:52] = 10
    word |= static_cast<Insn>(static_cast<uint8_t>(type) & 0x7u) << 49;
    word |= static_cast<Insn>(mode & 0x7u) << 45;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= static_cast<Insn>(src2_val_or_reg) << 24;
    if (src2_imm) word |= (1ull << 23);
    word |= static_cast<Insn>(src1.encoded_id()) << 1;
    return word;
}

/// Cat6 `getfiberid.<type> dst` (`ir3-cat6.xml`, [58:54]=0, [53:52]=10, [23:20]=1100, [19:14]=0x26).
[[nodiscard]] constexpr Insn emit_getfiberid(Reg dst,
                                             DataType type = DataType::U32,
                                             SyncFlags flags = {}) noexcept {
    Insn word = (6ull << 61); // cat6
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (2ull << 52);    // [53:52] = 10
    word |= static_cast<Insn>(static_cast<uint8_t>(type) & 0x7u) << 49;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= (0xcull << 20);  // [23:20] = 1100
    word |= (0x26ull << 14); // [19:14] = 100110 (getfiberid)
    return word;
}

/// Cat6 `resinfo.b.<dims>d.u32.<mode> dst, uav` (`ir3-cat6.xml`, [53:52]=10, [23:20]=0110, [19:14]=0x0f).
[[nodiscard]] constexpr Insn emit_resinfo_b(Reg dst,
                                            uint8_t uav_slot_or_reg,
                                            uint8_t dims,
                                            bool bindless = false,
                                            uint8_t mode = 0u,
                                            uint8_t base = 0u,
                                            SyncFlags flags = {}) noexcept {
    const uint8_t d_m1 = (dims >= 1u && dims <= 4u) ? static_cast<uint8_t>(dims - 1u) : 1u;
    Insn word = (6ull << 61); // cat6
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (2ull << 52);    // [53:52] = 10
    word |= (3ull << 49);    // TYPE = u32 (011)
    word |= static_cast<Insn>(uav_slot_or_reg) << 41;
    word |= static_cast<Insn>(dst.encoded_id()) << 32;
    word |= (6ull << 20);    // [23:20] = 0110
    word |= (0x0full << 14); // [19:14] = 001111 (resinfo.b)
    word |= static_cast<Insn>(d_m1 & 0x3u) << 9;
    if (bindless) word |= (1ull << 8);
    word |= static_cast<Insn>(mode & 0x3u) << 6;
    word |= static_cast<Insn>(base & 0x7u) << 1;
    return word;
}

/// Cat6 atomic opcodes (`ir3-cat6.xml` bits [58:54] for global/local, [19:14] for IBO `atomic.b`).
enum class AtomicOp : uint8_t {
    Add = 0x10,
    Sub = 0x11,
    Xchg = 0x12,
    Inc = 0x13,
    Dec = 0x14,
    CmpXchg = 0x15,
    Min = 0x16,
    Max = 0x17,
    And = 0x18,
    Or = 0x19,
    Xor = 0x1a,
};

/// Cat6 A6xx/A7xx UAV/IBO atomic (`atomic.b.<op>`, `ir3-cat6.xml` `#instruction-cat6-a6xx-ibo-atomic`).
/// `tied_src1_reg` is the tied input/output register vector:
/// - non-CmpXchg: `(dummy_out, value)` (2 regs for 32b, 4 regs for u64)
/// - CmpXchg: `(dummy_out, new_value, expected_compare)` (3 regs for 32b, 6 regs for u64)
/// Hardware writes the old value into `tied_src1_reg` (`.x` for 32b, `.xy` for u64).
/// `type_code`: `3=u32`, `5=s32`, `6=u64`.
[[nodiscard]] constexpr Insn emit_atomic_b(AtomicOp op,
                                           Reg tied_src1_reg,
                                           Reg coord_reg,
                                           uint8_t uav_slot_or_reg,
                                           uint8_t type_code,
                                           uint8_t dims,
                                           bool typed,
                                           bool bindless = false,
                                           uint8_t mode = 0u,
                                           uint8_t base = 0u,
                                           SyncFlags flags = {}) noexcept {
    const uint8_t d_m1 = (dims >= 1u && dims <= 4u) ? static_cast<uint8_t>(dims - 1u) : 1u;
    const uint8_t sz_m1 = (type_code == 6u && typed) ? 1u : 0u;
    Insn word = (6ull << 61); // cat6
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= (3ull << 52);    // [53:52] = 11 (`atomic.b`)
    word |= static_cast<Insn>(type_code & 0x7u) << 49;
    word |= static_cast<Insn>(uav_slot_or_reg) << 41;
    word |= static_cast<Insn>(tied_src1_reg.encoded_id()) << 32;
    word |= static_cast<Insn>(coord_reg.encoded_id()) << 24;
    word |= (6ull << 20);    // [23:20] = 0110
    word |= static_cast<Insn>(static_cast<uint8_t>(op) & 0x3fu) << 14;
    word |= static_cast<Insn>(sz_m1 & 0x3u) << 12;
    if (typed) word |= (1ull << 11);
    word |= static_cast<Insn>(d_m1 & 0x3u) << 9;
    if (bindless) word |= (1ull << 8);
    word |= static_cast<Insn>(mode & 0x3u) << 6;
    word |= static_cast<Insn>(base & 0x7u) << 1;
    return word;
}

/// Cat6 A6xx/A7xx 64-bit pointer global atomic (`atomic.g.<op>`, `ir3-cat6.xml` `#instruction-cat6-a6xx-atomic-global`).
/// `addr_reg` holds 64-bit GPUVA in `(addr_reg, addr_reg+1)`; `data_reg` holds operand.
/// IMPORTANT (A750 hardware): for `CmpXchg`, `data_reg` holds **`(new_value, expected_compare)`**
/// (and for `u64`, `(new_lo, new_hi, expected_lo, expected_hi)`), NOT `(expected, desired)`!
/// `atomic_type_code`: `3=u32`, `5=s32`, `6=u64`. Returns old value in `dst_reg` (2 regs for `u64`).
[[nodiscard]] constexpr Insn emit_atomic_g(AtomicOp op,
                                           Reg dst_reg,
                                           Reg addr_reg,
                                           Reg data_reg,
                                           uint8_t atomic_type_code,
                                           SyncFlags flags = {}) noexcept {
    Insn word = (6ull << 61); // cat6
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= static_cast<Insn>(static_cast<uint8_t>(op) & 0x1fu) << 54;
    // [53]=0, [52]=1 (global)
    word |= (1ull << 52);
    word |= static_cast<Insn>(atomic_type_code & 0x7u) << 49;
    // [48:41]=0
    word |= static_cast<Insn>(dst_reg.encoded_id()) << 32;
    word |= static_cast<Insn>(data_reg.encoded_id()) << 24;
    // [23:22]=00 (SRC2_IM=0, SRC1_IM=0)
    word |= static_cast<Insn>(addr_reg.encoded_id()) << 14;
    // [13:12]=00 (TYPE_SIZE=1), [11]=0 (untyped), [10:9]=00 (1d), [8:1]=0, [0]=1
    word |= 1ull;
    return word;
}

/// Cat6 A6xx/A7xx 64-bit pointer global atomic (`DataType` overload; preserves existing API).
/// For `CmpXchg`, `data_reg` holds **`(new_value, expected_compare)`**.
[[nodiscard]] constexpr Insn emit_atomic_g(AtomicOp op,
                                           Reg dst_reg,
                                           Reg addr_reg,
                                           Reg data_reg,
                                           DataType type = DataType::U32,
                                           SyncFlags flags = {}) noexcept {
    return emit_atomic_g(op, dst_reg, addr_reg, data_reg, static_cast<uint8_t>(type), flags);
}

/// Cat6 local/workgroup-memory atomic (`atomic.<op>.l`, `ir3-cat6.xml` `#instruction-cat6-a3xx-atomic-local`).
/// `offset_reg` holds 32-bit LM byte offset; `data_reg` holds operand.
/// IMPORTANT (A750 hardware): for `CmpXchg`, `data_reg` holds **`(new_value, expected_compare)`**!
/// `atomic_type_code`: `3=u32`, `5=s32`, `6=u64`.
[[nodiscard]] constexpr Insn emit_atomic_l(AtomicOp op,
                                           Reg dst_reg,
                                           Reg offset_reg,
                                           Reg data_reg,
                                           uint8_t atomic_type_code,
                                           SyncFlags flags = {}) noexcept {
    Insn word = (6ull << 61); // cat6
    if (flags.sy) word |= (1ull << 60);
    if (flags.jp) word |= (1ull << 59);
    word |= static_cast<Insn>(static_cast<uint8_t>(op) & 0x1fu) << 54;
    // [53:52]=00 (local)
    word |= static_cast<Insn>(atomic_type_code & 0x7u) << 49;
    word |= static_cast<Insn>(dst_reg.encoded_id()) << 32;
    word |= static_cast<Insn>(data_reg.encoded_id()) << 24;
    word |= static_cast<Insn>(offset_reg.encoded_id()) << 14;
    word |= 1ull;
    return word;
}

/// Cat6 local/workgroup-memory atomic (`DataType` overload; preserves existing API).
/// For `CmpXchg`, `data_reg` holds **`(new_value, expected_compare)`**.
[[nodiscard]] constexpr Insn emit_atomic_l(AtomicOp op,
                                           Reg dst_reg,
                                           Reg offset_reg,
                                           Reg data_reg,
                                           DataType type = DataType::U32,
                                           SyncFlags flags = {}) noexcept {
    return emit_atomic_l(op, dst_reg, offset_reg, data_reg, static_cast<uint8_t>(type), flags);
}

/// Cat6 A7xx (`gen >= 700`) native hardware ray-BVH intersection (`ray_intersection`, `ir3-cat6.xml`, OPC=0x0e).
/// - `dst5`: 5 consecutive 32-bit GPRs (`rD..rD+4`) receiving `{status_flags, r1, r2, r3, r4}`.
/// - `bvh_ptr2`: 2 consecutive 32-bit GPRs (or const when `bvh_ptr_const=true`) holding 64-bit BVH descriptor GPUVA.
/// - `node_idx`: 1 32-bit GPR holding current BVH node index.
/// - `ray8`: 8 consecutive 32-bit GPRs holding `{ox, oy, oz, tmin, dx, dy, dz, tmax}`.
/// - `flags_reg`: 1 32-bit GPR holding ray flags & cull mask.
[[nodiscard]] constexpr Insn emit_ray_intersection(Reg dst5,
                                                   Reg bvh_ptr2,
                                                   Reg node_idx,
                                                   Reg ray8,
                                                   Reg flags_reg,
                                                   SyncFlags sync = {},
                                                   bool bvh_ptr_const = false) noexcept {
    Insn word = (6ull << 61); // cat6
    if (sync.sy) word |= (1ull << 60);
    if (sync.jp) word |= (1ull << 59);
    word |= (0x0eull << 54); // [58:54] = 01110 (ray_intersection)
    word |= static_cast<Insn>(flags_reg.encoded_id()) << 41; // [48:41] = SRC4
    word |= static_cast<Insn>(dst5.encoded_id()) << 32;      // [39:32] = DST (5 regs)
    word |= static_cast<Insn>(ray8.encoded_id()) << 24;      // [31:24] = SRC3 (8 regs)
    word |= static_cast<Insn>(bvh_ptr2.encoded_id()) << 14;  // [21:14] = SRC1 (2 regs)
    if (bvh_ptr_const) word |= (1ull << 13);                 // [13]    = SRC1_CONST
    word |= static_cast<Insn>(node_idx.encoded_id()) << 1;   // [8:1]   = SRC2 (1 reg)
    word |= 1ull;                                            // [0]     = 1
    return word;
}

[[nodiscard]] constexpr Category decode_category(Insn word) noexcept {
    return static_cast<Category>((word >> 61) & 0x7u);
}

/// Disassembles one 64-bit `ir3` instruction word into human-readable mnemonic form.
std::string disassemble(Insn word);

/// Generates a minimal verified Adreno 750 compute shader writing `(word0, word1)` to `dst_iova`,
/// padded to a 16-instruction (128-byte) `instrlen` icache block boundary.
std::vector<Insn> build_compute_write_u32_shader(uint64_t dst_iova,
                                                 uint32_t word0,
                                                 uint32_t word1);

} // namespace snapmetal::ir3
