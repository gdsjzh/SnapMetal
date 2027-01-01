#include "snapmetal/ir3_isa.hpp"

#include <cstdio>
#include <sstream>

namespace snapmetal::ir3 {

namespace {

const char* type_name(uint8_t t) noexcept {
    switch (t & 0x7u) {
        case 0: return "f16";
        case 1: return "f32";
        case 2: return "u16";
        case 3: return "u32";
        case 4: return "s16";
        case 5: return "s32";
        case 6: return "u8";
        case 7: return "u8_32";
        default: return "?";
    }
}

const char* atomic_type_name(uint8_t t) noexcept {
    if ((t & 0x7u) == 6u) return "u64";
    return type_name(t);
}

const char* cat6_mode_name(uint8_t mode) noexcept {
    switch (mode & 0x3u) {
        case 0: return "imm";
        case 1: return "uniform";
        case 2: return "nonuniform";
        default: return "?";
    }
}

char swiz_char(uint8_t id) noexcept {
    static constexpr char kSwiz[4] = {'x', 'y', 'z', 'w'};
    return kSwiz[id & 0x3u];
}

std::string fmt_gpr(uint8_t id, bool half) {
    const uint8_t num = id >> 2;
    if (num == 61u) {
        return std::string("a0.") + swiz_char(id);
    }
    if (num == 62u) {
        return std::string("p0.") + swiz_char(id);
    }
    char buf[24];
    std::snprintf(buf, sizeof(buf), "%sr%u.%c", half ? "h" : "", num, swiz_char(id));
    return buf;
}

std::string fmt_mod(uint8_t mod) {
    switch (mod & 0x3u) {
        case 1: return "(neg)";
        case 2: return "(abs)";
        case 3: return "(absneg)";
        default: return "";
    }
}

std::string fmt_multisrc(uint16_t bits, bool full) {
    const uint8_t mod = static_cast<uint8_t>((bits >> 14) & 0x3u);
    const uint8_t tag = static_cast<uint8_t>((bits >> 11) & 0x7u);
    const char* hp = full ? "" : "h";
    if (tag == 0u) {
        const bool last = (bits & (1u << 10)) != 0;
        return std::string(last ? "(last)" : "") + fmt_mod(mod) +
               fmt_gpr(static_cast<uint8_t>(bits & 0xffu), !full);
    }
    if (tag == 2u || tag == 3u) {
        const uint16_t cid = bits & 0x7ffu;
        char buf[24];
        std::snprintf(buf, sizeof(buf), "%sc%u.%c", hp, cid >> 2, swiz_char(cid & 0x3u));
        return fmt_mod(mod) + buf;
    }
    if (tag == 4u) {
        int32_t simm = static_cast<int32_t>(bits & 0x7ffu);
        if (simm & 0x400) {
            simm |= ~0x7ff;
        }
        char buf[24];
        std::snprintf(buf, sizeof(buf), "%s(%d)", hp, simm);
        return fmt_mod(mod) + buf;
    }
    if (tag == 5u) {
        char buf[24];
        std::snprintf(buf, sizeof(buf), "%sflut(%u)", hp, bits & 0x3ffu);
        return fmt_mod(mod) + buf;
    }
    char buf[24];
    std::snprintf(buf, sizeof(buf), "msrc(0x%04x)", bits);
    return buf;
}

std::string fmt_sync(Insn w, bool has_ss = true) {
    std::string out;
    if (w & (1ull << 60)) out += "(sy)";
    if (has_ss && (w & (1ull << 44))) out += "(ss)";
    if (w & (1ull << 59)) out += "(jp)";
    const uint8_t rpt = static_cast<uint8_t>((w >> 40) & 0x3u);
    if (rpt != 0u) {
        char buf[16];
        std::snprintf(buf, sizeof(buf), "(rpt%u)", rpt);
        out += buf;
    }
    return out;
}

const char* cat2_name(uint8_t opc) noexcept {
    switch (opc) {
        case 0x00: return "add.f";
        case 0x01: return "min.f";
        case 0x02: return "max.f";
        case 0x03: return "mul.f";
        case 0x04: return "sign.f";
        case 0x05: return "cmps.f";
        case 0x06: return "absneg.f";
        case 0x07: return "cmpv.f";
        case 0x09: return "floor.f";
        case 0x0a: return "ceil.f";
        case 0x0b: return "rndne.f";
        case 0x0c: return "rndaz.f";
        case 0x0d: return "trunc.f";
        case 0x10: return "add.u";
        case 0x11: return "add.s";
        case 0x12: return "sub.u";
        case 0x13: return "sub.s";
        case 0x14: return "cmps.u";
        case 0x15: return "cmps.s";
        case 0x16: return "min.u";
        case 0x17: return "min.s";
        case 0x18: return "max.u";
        case 0x19: return "max.s";
        case 0x1a: return "absneg.s";
        case 0x1c: return "and.b";
        case 0x1d: return "or.b";
        case 0x1e: return "not.b";
        case 0x1f: return "xor.b";
        case 0x30: return "mul.u24";
        case 0x31: return "mul.s24";
        case 0x32: return "mull.u";
        case 0x33: return "bfrev.b";
        case 0x34: return "clz.s";
        case 0x35: return "clz.b";
        case 0x36: return "shl.b";
        case 0x37: return "shr.b";
        case 0x38: return "ashr.b";
        case 0x39: return "bary.f";
        case 0x3a: return "mgen.b";
        case 0x3b: return "getbit.b";
        case 0x3c: return "setrm";
        case 0x3d: return "cbits.b";
        default: return nullptr;
    }
}

const char* cond_name(uint8_t c) noexcept {
    switch (c & 0x7u) {
        case 0: return ".lt";
        case 1: return ".le";
        case 2: return ".gt";
        case 3: return ".ge";
        case 4: return ".eq";
        case 5: return ".ne";
        default: return "";
    }
}

const char* cat4_name(uint8_t opc) noexcept {
    switch (opc) {
        case 0x00: return "rcp";
        case 0x01: return "rsq";
        case 0x02: return "log2";
        case 0x03: return "exp2";
        case 0x04: return "sin";
        case 0x05: return "cos";
        case 0x06: return "sqrt";
        case 0x09: return "hrsq";
        case 0x0a: return "hlog2";
        case 0x0b: return "hexp2";
        default: return nullptr;
    }
}

} // namespace

std::string disassemble(Insn word) {
    std::ostringstream os;
    const Category cat = decode_category(word);

    if (cat == Category::Cat0) {
        const uint8_t opc = static_cast<uint8_t>((word >> 55) & 0xfu);
        std::string pfx;
        if (word & (1ull << 60)) pfx += "(sy)";
        if (word & (1ull << 44)) pfx += "(ss)";
        if (word & (1ull << 59)) pfx += "(jp)";
        const uint8_t rpt = static_cast<uint8_t>((word >> 40) & 0x7u);
        if (rpt != 0u) {
            pfx += "(rpt" + std::to_string(rpt) + ")";
        }
        if (opc == 0x0u) {
            os << pfx << "nop";
        } else if (opc == 0x1u) {
            const uint8_t brtype = static_cast<uint8_t>((word >> 37) & 0x7u);
            const bool inv1 = (word & (1ull << 52)) != 0;
            const uint8_t comp1 = static_cast<uint8_t>((word >> 53) & 0x3u);
            const int32_t imm = static_cast<int32_t>(word & 0xffffffffu);
            if (brtype == 0u || brtype == 4u || brtype == 5u) {
                const char* bmnem = (brtype == 0u) ? "br" : ((brtype == 4u) ? "bany" : "ball");
                os << pfx << bmnem << " " << (inv1 ? "!" : "") << "p0." << swiz_char(comp1) << ", #"
                   << imm;
            } else {
                os << pfx << "cat0.br(" << static_cast<unsigned>(brtype) << ") #" << imm;
            }
        } else if (opc == 0x2u) {
            const int32_t imm = static_cast<int32_t>(word & 0xffffffffu);
            os << pfx << "jump #" << imm;
        } else if (opc == 0x4u && (word & (1ull << 49)) != 0) {
            const uint32_t w_fld = static_cast<uint32_t>((word >> 52) & 0x7u);
            const uint32_t csz = 2u << w_fld;
            const int32_t imm = static_cast<int32_t>(word & 0xffffffffu);
            os << pfx << "getlast.w" << csz << " #" << imm;
        } else if (opc == 0x5u && (word & (1ull << 49)) != 0) {
            const int32_t imm = static_cast<int32_t>(word & 0xffffffffu);
            os << pfx << "getone #" << imm;
        } else if (opc == 0x5u) {
            const bool inv1 = (word & (1ull << 52)) != 0;
            const uint8_t comp1 = static_cast<uint8_t>((word >> 53) & 0x3u);
            os << pfx << "kill " << (inv1 ? "!" : "") << "p0." << swiz_char(comp1);
        } else if (opc == 0x6u) {
            os << pfx << "end";
        } else if (opc == 0x9u) {
            os << pfx << "chmask";
        } else if (opc == 0xau) {
            os << pfx << "chsh";
        } else if (opc == 0x7u && (word & (1ull << 49)) != 0) {
            const int32_t imm = static_cast<int32_t>(word & 0xffffffffu);
            os << pfx << "shps #" << imm;
        } else if (opc == 0x8u && (word & (1ull << 49)) != 0) {
            os << pfx << "shpe";
        } else {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "cat0.opc(0x%x)", opc);
            os << pfx << buf;
        }
        return os.str();
    }

    if (cat == Category::Cat1) {
        const uint8_t opc = static_cast<uint8_t>((word >> 57) & 0x3u);
        const uint8_t dst = static_cast<uint8_t>((word >> 32) & 0xffu);
        const uint8_t src_type = static_cast<uint8_t>((word >> 50) & 0x7u);
        const uint8_t dst_type = static_cast<uint8_t>((word >> 46) & 0x7u);
        const uint8_t form = static_cast<uint8_t>((word >> 53) & 0x3u);
        const bool dst_half = (dst_type == 0 || dst_type == 2 || dst_type == 4 || dst_type == 6);
        const bool src_half = (src_type == 0 || src_type == 2 || src_type == 4 || src_type == 6);
        if (opc == 3u) {
            std::string pfx;
            if (word & (1ull << 60)) pfx += "(sy)";
            if (word & (1ull << 44)) pfx += "(ss)";
            if (word & (1ull << 59)) pfx += "(jp)";
            const uint32_t width = (static_cast<uint32_t>((word >> 40) & 0x3u) + 1u) * 32u;
            os << pfx << "movmsk.w" << width << " " << fmt_gpr(dst, false);
            return os.str();
        }
        if (opc == 0u && dst == 0xf5u && src_type == 2u && dst_type == 2u && form == 2u) {
            const bool is_u = (word & (1ull << 43)) != 0;
            os << fmt_sync(word) << (is_u ? "mova1.u a1.x, " : "mova1 a1.x, ")
               << static_cast<uint32_t>(word & 0xffffu);
            return os.str();
        }
        if (opc == 0u && dst == 0xf4u && src_type == 4u && dst_type == 4u && form == 0u) {
            os << fmt_sync(word) << "mova a0.x, "
               << fmt_gpr(static_cast<uint8_t>(word & 0xffu), true);
            return os.str();
        }
        if (opc == 0u && form == 0u && ((word >> 31) & 1ull) != 0ull) {
            const bool use_a0 = ((word >> 30) & 1ull) != 0ull;
            os << fmt_sync(word) << "movs." << type_name(src_type) << type_name(dst_type) << " "
               << fmt_gpr(dst, dst_half) << ", "
               << fmt_gpr(static_cast<uint8_t>(word & 0xffu), src_half) << ", ";
            if (use_a0) {
                os << "a0.x";
            } else {
                os << static_cast<unsigned>((word >> 23) & 0x7fu);
            }
            return os.str();
        }
        const char* mnem = (src_type == dst_type) ? "mov." : "cov.";
        const bool src_r = (((word >> 40) & 0x3ull) != 0ull) && ((word & (1ull << 43)) != 0ull);
        os << fmt_sync(word) << mnem << type_name(src_type) << type_name(dst_type) << " "
           << fmt_gpr(dst, dst_half) << ", ";
        if (form == 2u) {
            char buf[24];
            std::snprintf(buf, sizeof(buf), "0x%08x", static_cast<uint32_t>(word & 0xffffffffu));
            os << buf;
        } else if (form == 1u) {
            const uint16_t cid = static_cast<uint16_t>(word & 0x7ffu);
            char buf[24];
            std::snprintf(buf, sizeof(buf), "%sc%u.%c", src_half ? "h" : "", cid >> 2,
                          swiz_char(cid & 0x3u));
            os << (src_r ? "(r)" : "") << buf;
        } else {
            os << (src_r ? "(r)" : "") << fmt_gpr(static_cast<uint8_t>(word & 0xffu), src_half);
        }
        return os.str();
    }

    if (cat == Category::Cat2) {
        const uint8_t opc = static_cast<uint8_t>((word >> 53) & 0x3fu);
        const bool full = (word & (1ull << 52)) != 0;
        const bool dst_conv = (word & (1ull << 46)) != 0;
        const uint8_t dst = static_cast<uint8_t>((word >> 32) & 0xffu);
        const bool dst_half = ((dst >> 2) != 62u) && (full == dst_conv);
        const uint16_t s1 = static_cast<uint16_t>(word & 0xffffu);
        const uint16_t s2 = static_cast<uint16_t>((word >> 16) & 0xffffu);
        os << fmt_sync(word);
        if (((word >> 40) & 0x3ull) == 0ull) {
            const uint8_t nop_n = static_cast<uint8_t>(((word >> 43) & 1ull) |
                                                       (((word >> 51) & 1ull) << 1));
            if (nop_n != 0u) {
                os << "(nop" << static_cast<unsigned>(nop_n) << ")";
            }
        }
        if (opc == 0x39u) {
            const bool flat = (word & (1ull << 50)) != 0;
            const bool ei = (word & (1ull << 47)) != 0;
            os << (flat ? "flat.b " : "bary.f ");
            if (ei) os << "(ei)";
            os << fmt_gpr(dst, dst_half) << ", " << (s1 & 0x7ffu) << ", "
               << fmt_multisrc(s2, full);
            return os.str();
        }
        const char* name = cat2_name(opc);
        if (name) {
            os << name;
            if (opc == 0x05u || opc == 0x14u || opc == 0x15u) {
                os << cond_name(static_cast<uint8_t>((word >> 48) & 0x7u));
            }
        } else {
            char buf[24];
            std::snprintf(buf, sizeof(buf), "cat2.0x%02x", opc);
            os << buf;
        }
        const bool has_rpt = ((word >> 40) & 0x3ull) != 0ull;
        const bool src1_r = has_rpt && ((word & (1ull << 43)) != 0ull);
        const bool src2_r = has_rpt && ((word & (1ull << 51)) != 0ull);
        os << " " << fmt_gpr(dst, dst_half) << ", " << (src1_r ? "(r)" : "")
           << fmt_multisrc(s1, full);
        const bool one_src = (opc == 0x04 || opc == 0x06 || opc == 0x09 || opc == 0x0a ||
                              opc == 0x0b || opc == 0x0c || opc == 0x0d || opc == 0x1a ||
                              opc == 0x1e || opc == 0x33 || opc == 0x34 || opc == 0x35 ||
                              opc == 0x3c || opc == 0x3d);
        if (!one_src) {
            os << ", " << (src2_r ? "(r)" : "") << fmt_multisrc(s2, full);
        }
        return os.str();
    }

    if (cat == Category::Cat3) {
        const uint8_t opc = static_cast<uint8_t>((word >> 55) & 0xfu);
        const uint8_t dst = static_cast<uint8_t>((word >> 32) & 0xffu);
        const uint16_t src1_raw = static_cast<uint16_t>(word & 0x1fffu);
        const uint8_t src2 = static_cast<uint8_t>((word >> 47) & 0xffu);
        const uint16_t src3_raw = static_cast<uint16_t>((word >> 16) & 0x1fffu);
        const bool full =
            (opc == 3 || opc == 4 || opc == 5 || opc == 7 || opc == 9 || opc == 11 || opc == 13);
        const bool dst_conv = (word & (1ull << 46)) != 0;
        const bool dst_half = ((dst >> 2) != 62u) && (full == dst_conv);
        const char* mnem = "cat3";
        if (opc == 0x6) mnem = "mad.f16";
        else if (opc == 0x7) mnem = "mad.f32";
        else if (opc == 0xc) mnem = "sel.f16";
        else if (opc == 0xd) mnem = "sel.f32";
        else if (opc == 0x0) mnem = "mad.u16";
        else if (opc == 0x3) mnem = "madsh.m16";
        else if (opc == 0x4) mnem = "mad.u24";
        else if (opc == 0x5) mnem = "mad.s24";
        else if (opc == 0x8) mnem = "sel.b16";
        else if (opc == 0x9) mnem = "sel.b32";
        else if (opc == 0xb) mnem = "sel.s32";
        auto fmt_cat3_src = [&](uint16_t raw, bool neg) -> std::string {
            std::string s = neg ? "(neg)" : "";
            if ((raw & (1u << 12)) != 0u) {
                const uint16_t cid = raw & 0x7ffu;
                char buf[24];
                std::snprintf(buf, sizeof(buf), "%sc%u.%c", full ? "" : "h", cid >> 2,
                              swiz_char(cid & 0x3u));
                return s + buf;
            }
            return s + fmt_gpr(static_cast<uint8_t>(raw & 0xffu), !full);
        };
        os << fmt_sync(word);
        if (((word >> 40) & 0x3ull) == 0ull) {
            const uint8_t nop_n = static_cast<uint8_t>(((word >> 43) & 1ull) |
                                                       (((word >> 15) & 1ull) << 1));
            if (nop_n != 0u) {
                os << "(nop" << static_cast<unsigned>(nop_n) << ")";
            }
        }
        const bool has_rpt = ((word >> 40) & 0x3ull) != 0ull;
        const bool src1_r = has_rpt && ((word & (1ull << 43)) != 0ull);
        const bool src2_r = has_rpt && ((word & (1ull << 15)) != 0ull);
        const bool src3_r = has_rpt && ((word & (1ull << 29)) != 0ull);
        os << mnem << " " << fmt_gpr(dst, dst_half) << ", "
           << (src1_r ? "(r)" : "") << fmt_cat3_src(src1_raw, (word & (1ull << 14)) != 0) << ", "
           << (((word & (1ull << 30)) != 0) ? "(neg)" : "") << (src2_r ? "(r)" : "")
           << fmt_gpr(src2, !full) << ", "
           << (src3_r ? "(r)" : "") << fmt_cat3_src(src3_raw, (word & (1ull << 31)) != 0);
        return os.str();
    }

    if (cat == Category::Cat4) {
        const uint8_t opc = static_cast<uint8_t>((word >> 53) & 0x3fu);
        const bool full = (word & (1ull << 52)) != 0;
        const bool dst_conv = (word & (1ull << 46)) != 0;
        const uint8_t dst = static_cast<uint8_t>((word >> 32) & 0xffu);
        const bool dst_half = ((dst >> 2) != 62u) && (full == dst_conv);
        const uint16_t s1 = static_cast<uint16_t>(word & 0xffffu);
        const char* name = cat4_name(opc);
        os << fmt_sync(word) << (name ? name : "cat4") << " " << fmt_gpr(dst, dst_half) << ", "
           << fmt_multisrc(s1, full);
        return os.str();
    }

    if (cat == Category::Cat5) {
        const uint8_t opc6 = static_cast<uint8_t>((word >> 53) & 0x3fu);
        const uint8_t opc = static_cast<uint8_t>((word >> 54) & 0x1fu);
        const uint8_t dst = static_cast<uint8_t>((word >> 32) & 0xffu);
        const uint8_t wrmask = static_cast<uint8_t>((word >> 40) & 0xfu);
        const uint8_t dtype = static_cast<uint8_t>((word >> 44) & 0x7u);
        const bool dst_half = (dtype == 0 || dtype == 2 || dtype == 4 || dtype == 6);
        const bool src_full = (word & 1ull) != 0;
        const uint8_t src1 = static_cast<uint8_t>((word >> 1) & 0xffu);
        const uint8_t src2 = static_cast<uint8_t>((word >> 9) & 0xffu);
        std::string pfx;
        if (word & (1ull << 60)) pfx += "(sy)";
        if (word & (1ull << 59)) pfx += "(jp)";

        auto write_wrmask = [&]() {
            os << " (" << type_name(dtype) << ")(";
            if (wrmask & 1u) os << 'x';
            if (wrmask & 2u) os << 'y';
            if (wrmask & 4u) os << 'z';
            if (wrmask & 8u) os << 'w';
            os << ")" << fmt_gpr(dst, dst_half);
        };

        if (opc6 == 0x3eu) {
            const uint32_t csz = 2u << static_cast<uint32_t>((word >> 19) & 0x3u);
            os << pfx << "brcst.active.w" << csz;
            write_wrmask();
            os << ", " << fmt_gpr(src1, !src_full);
            return os.str();
        }
        if (opc6 == 0x3fu) {
            static constexpr const char* kQuadNames[4] = {
                "quad_shuffle.brcst", "quad_shuffle.horiz", "quad_shuffle.vert", "quad_shuffle.diag"};
            const uint8_t var = static_cast<uint8_t>((word >> 19) & 0x3u);
            os << pfx << kQuadNames[var];
            write_wrmask();
            os << ", " << fmt_gpr(src1, !src_full);
            if (var == 0u) {
                os << ", " << fmt_gpr(src2, !src_full);
            }
            return os.str();
        }

        const bool is_3d = (word & (1ull << 48)) != 0;
        const bool is_arr = (word & (1ull << 49)) != 0;
        const bool is_shadow = (word & (1ull << 50)) != 0;
        const bool is_bindless = (word & (1ull << 51)) != 0;
        const bool has_off = (word & (1ull << 52)) != 0;
        const bool is_1d_isam = (opc == 0x00u) && ((word & (1ull << 18)) != 0);
        const char* base_mnem = nullptr;
        switch (opc) {
            case 0x00u: base_mnem = "isam"; break;
            case 0x01u: base_mnem = "isaml"; break;
            case 0x02u: base_mnem = "isamm"; break;
            case 0x03u: base_mnem = "sam"; break;
            case 0x04u: base_mnem = "samb"; break;
            case 0x05u: base_mnem = "saml"; break;
            case 0x06u: base_mnem = "samgq"; break;
            case 0x07u: base_mnem = "getlod"; break;
            case 0x0au: base_mnem = "getsize"; break;
            case 0x0bu: base_mnem = "getbuf"; break;
            case 0x0du: base_mnem = "getinfo"; break;
            case 0x0eu: base_mnem = "dsx"; break;
            case 0x0fu: base_mnem = "dsy"; break;
            case 0x10u: base_mnem = "gather4r"; break;
            case 0x11u: base_mnem = "gather4g"; break;
            case 0x12u: base_mnem = "gather4b"; break;
            case 0x13u: base_mnem = "gather4a"; break;
            default: base_mnem = "cat5"; break;
        }
        os << pfx << base_mnem;
        if (is_3d) os << ".3d";
        if (is_arr) os << ".a";
        if (has_off) os << ".o";
        if (is_shadow && opc != 0x00u) os << ".s";
        if (is_1d_isam) os << ".1d";
        if (is_bindless) {
            const uint8_t dmode = static_cast<uint8_t>((word >> 29) & 0x7u);
            const uint8_t bbase = static_cast<uint8_t>((((word >> 19) & 0x3u) << 1u) |
                                                       ((word >> 47) & 0x1u));
            if (dmode == 5u || dmode == 1u) os << ".uniform";
            else if (dmode == 2u || dmode == 3u) os << ".nonuniform";
            os << ".base" << static_cast<unsigned>(bbase);
        }
        write_wrmask();

        const bool has_src1 = (opc != 0x0bu && opc != 0x0du);
        const bool has_src2 = (opc == 0x01u || opc == 0x04u || opc == 0x05u || has_off);
        const bool is_deriv = (opc == 0x0eu || opc == 0x0fu);
        const bool has_samp =
            (!is_deriv && opc != 0x0au && opc != 0x0bu && opc != 0x0du);
        if (has_src1) {
            os << ", " << fmt_gpr(src1, !src_full);
        }
        if (has_src2) {
            os << ", " << fmt_gpr(src2, !src_full);
        }
        if (!is_deriv) {
            if (is_bindless) {
                const uint8_t dmode = static_cast<uint8_t>((word >> 29) & 0x7u);
                const uint8_t src3 = static_cast<uint8_t>((word >> 21) & 0xffu);
                if (dmode < 6u) {
                    os << ", " << fmt_gpr(src3, false);
                } else {
                    if (has_samp) os << ", s#" << static_cast<unsigned>(src3 & 0xfu);
                    os << ", t#" << static_cast<unsigned>((src3 >> 4u) & 0xfu);
                }
            } else {
                const uint8_t tex = static_cast<uint8_t>((word >> 25) & 0x7fu);
                const uint8_t samp = static_cast<uint8_t>((word >> 21) & 0xfu);
                if (has_samp) {
                    os << ", s#" << static_cast<unsigned>(samp);
                }
                os << ", t#" << static_cast<unsigned>(tex);
            }
        }
        return os.str();
    }

    if (cat == Category::Cat6) {
        const uint8_t opc = static_cast<uint8_t>((word >> 54) & 0x1fu);
        const uint8_t sub = static_cast<uint8_t>((word >> 52) & 0x3u);
        const uint8_t t = static_cast<uint8_t>((word >> 49) & 0x7u);
        const bool half_val = (t == 0 || t == 2 || t == 4 || t == 6);
        std::string pfx;
        if (word & (1ull << 60)) pfx += "(sy)";
        if (word & (1ull << 59)) pfx += "(jp)";
        if (opc == 0x1bu && sub == 2u) {
            const uint8_t smode = static_cast<uint8_t>((word >> 45) & 0x7u);
            const char* mstr = (smode == 1u) ? "xor"
                             : (smode == 2u) ? "up"
                             : (smode == 3u) ? "down"
                             : (smode == 6u) ? "rup"
                             : (smode == 7u) ? "rdown"
                                             : "?";
            const uint8_t dst = static_cast<uint8_t>((word >> 32) & 0xffu);
            const uint8_t s1 = static_cast<uint8_t>((word >> 1) & 0xffu);
            const uint8_t s2 = static_cast<uint8_t>((word >> 24) & 0xffu);
            const bool s2_im = ((word >> 23) & 1ull) != 0ull;
            os << pfx << "shfl." << mstr << "." << type_name(t) << " "
               << fmt_gpr(dst, half_val) << ", " << fmt_gpr(s1, half_val) << ", ";
            if (s2_im) os << static_cast<unsigned>(s2);
            else os << fmt_gpr(s2, false);
            return os.str();
        }
        if (opc == 0x00u && sub == 2u && ((word >> 20) & 0xfu) == 0xcu &&
            ((word >> 14) & 0x3fu) == 0x26u) {
            const uint8_t dst = static_cast<uint8_t>((word >> 32) & 0xffu);
            os << pfx << "getfiberid." << type_name(t) << " " << fmt_gpr(dst, half_val);
            return os.str();
        }
        if (opc == 0x00u && sub == 0x3u && ((word >> 14) & 0x3fu) == 0x1eu) {
            const uint32_t load_sz = static_cast<uint32_t>((word >> 32) & 0xffu) + 1u;
            const uint32_t ubo_off = static_cast<uint32_t>((word >> 24) & 0xffu);
            const uint32_t ubo_idx = static_cast<uint32_t>((word >> 41) & 0xffu);
            os << pfx << "ldc." << load_sz << ".k.imm c[a1.x], " << ubo_off << ", " << ubo_idx;
            return os.str();
        }
        if (opc == 0x00u && sub == 2u && ((word >> 20) & 0xfu) == 0x6u &&
            ((word >> 14) & 0x3fu) == 0x0fu) {
            const uint8_t dst = static_cast<uint8_t>((word >> 32) & 0xffu);
            const uint8_t uav = static_cast<uint8_t>((word >> 41) & 0xffu);
            const uint8_t dims = static_cast<uint8_t>(((word >> 9) & 0x3u) + 1u);
            const bool bindless = ((word >> 8) & 1ull) != 0ull;
            const uint8_t mode = static_cast<uint8_t>((word >> 6) & 0x3u);
            const uint8_t base = static_cast<uint8_t>((word >> 1) & 0x7u);
            os << pfx << "resinfo.b." << static_cast<unsigned>(dims) << "d." << type_name(t)
               << "." << cat6_mode_name(mode);
            if (bindless) os << ".base" << static_cast<unsigned>(base);
            os << " " << fmt_gpr(dst, false) << ", ";
            if (mode == 0u) os << "u#" << static_cast<unsigned>(uav);
            else os << fmt_gpr(uav, false);
            return os.str();
        }
        if (sub == 0x2u && ((word >> 20) & 0x7u) == 0x6u) {
            const uint8_t ibo_opc = static_cast<uint8_t>((word >> 14) & 0x3fu);
            if (ibo_opc == 0x06u || ibo_opc == 0x1du) {
                const uint8_t s1 = static_cast<uint8_t>((word >> 32) & 0xffu);
                const uint8_t s2 = static_cast<uint8_t>((word >> 24) & 0xffu);
                const uint8_t uav = static_cast<uint8_t>((word >> 41) & 0xffu);
                const uint8_t dims = static_cast<uint8_t>(((word >> 9) & 0x3u) + 1u);
                const uint8_t comps = static_cast<uint8_t>(((word >> 12) & 0x3u) + 1u);
                const bool typed = ((word >> 11) & 1u) != 0u;
                const bool bindless = ((word >> 8) & 1ull) != 0ull;
                const uint8_t mode = static_cast<uint8_t>((word >> 6) & 0x3u);
                const uint8_t base = static_cast<uint8_t>((word >> 1) & 0x7u);
                os << pfx << (ibo_opc == 0x06u ? "ldib.b." : "stib.b.")
                   << (typed ? "typed." : "untyped.") << static_cast<unsigned>(dims) << "d."
                   << type_name(t) << "." << static_cast<unsigned>(comps) << "."
                   << cat6_mode_name(mode);
                if (bindless) os << ".base" << static_cast<unsigned>(base);
                os << " " << fmt_gpr(s1, half_val) << ", " << fmt_gpr(s2, false) << ", ";
                if (mode == 0u) os << "u#" << static_cast<unsigned>(uav);
                else os << fmt_gpr(uav, false);
                return os.str();
            }
        }
        if (opc == 0x00u && sub == 0x3u && ((word >> 20) & 0xfu) == 0x6u) {
            const uint8_t ibo_opc = static_cast<uint8_t>((word >> 14) & 0x3fu);
            if (ibo_opc >= 0x10u && ibo_opc <= 0x1au) {
                static constexpr const char* kAtomNames[11] = {
                    "add", "sub", "xchg", "inc", "dec", "cmpxchg", "min", "max", "and", "or", "xor"};
                const uint8_t s1 = static_cast<uint8_t>((word >> 32) & 0xffu);
                const uint8_t s2 = static_cast<uint8_t>((word >> 24) & 0xffu);
                const uint8_t uav = static_cast<uint8_t>((word >> 41) & 0xffu);
                const uint8_t dims = static_cast<uint8_t>(((word >> 9) & 0x3u) + 1u);
                const uint8_t sz = static_cast<uint8_t>(((word >> 12) & 0x3u) + 1u);
                const bool typed = ((word >> 11) & 1u) != 0u;
                const bool bindless = ((word >> 8) & 1ull) != 0ull;
                const uint8_t mode = static_cast<uint8_t>((word >> 6) & 0x3u);
                const uint8_t base = static_cast<uint8_t>((word >> 1) & 0x7u);
                os << pfx << "atomic.b." << kAtomNames[ibo_opc - 0x10u] << "."
                   << (typed ? "typed." : "untyped.") << static_cast<unsigned>(dims) << "d."
                   << atomic_type_name(t) << "." << static_cast<unsigned>(sz) << "."
                   << cat6_mode_name(mode);
                if (bindless) os << ".base" << static_cast<unsigned>(base);
                os << " " << fmt_gpr(s1, false) << ", " << fmt_gpr(s2, false) << ", ";
                if (mode == 0u) os << "u#" << static_cast<unsigned>(uav);
                else os << fmt_gpr(uav, false);
                return os.str();
            }
        }
        if (opc == 0x0eu && (word & 1ull) != 0ull) {
            const uint8_t dst = static_cast<uint8_t>((word >> 32) & 0xffu);
            const uint8_t src1 = static_cast<uint8_t>((word >> 14) & 0xffu);
            const bool src1_const = ((word >> 13) & 1ull) != 0ull;
            const uint8_t src2 = static_cast<uint8_t>((word >> 1) & 0xffu);
            const uint8_t src3 = static_cast<uint8_t>((word >> 24) & 0xffu);
            const uint8_t src4 = static_cast<uint8_t>((word >> 41) & 0xffu);
            os << pfx << "ray_intersection " << fmt_gpr(dst, false) << ", [";
            if (src1_const) {
                os << "c" << static_cast<unsigned>(src1 >> 2) << "." << swiz_char(src1);
            } else {
                os << fmt_gpr(src1, false);
            }
            os << "], " << fmt_gpr(src2, false) << ", " << fmt_gpr(src3, false)
               << ", " << fmt_gpr(src4, false);
            return os.str();
        }
        if (opc >= 0x10u && opc <= 0x1au && ((word >> 53) & 1u) == 0u && (word & 1ull) != 0ull) {
            static constexpr const char* kAtomNames[11] = {
                "add", "sub", "xchg", "inc", "dec", "cmpxchg", "min", "max", "and", "or", "xor"};
            const bool is_global = ((word >> 52) & 1u) != 0u;
            const uint8_t dst = static_cast<uint8_t>((word >> 32) & 0xffu);
            const uint8_t src2 = static_cast<uint8_t>((word >> 24) & 0xffu);
            const uint8_t src1 = static_cast<uint8_t>((word >> 14) & 0xffu);
            os << pfx << (is_global ? "atomic.g." : "atomic.") << kAtomNames[opc - 0x10u]
               << "." << atomic_type_name(t) << (is_global ? ".g " : ".l ")
               << fmt_gpr(dst, false) << ", " << (is_global ? "g[" : "l[")
               << fmt_gpr(src1, false) << "], " << fmt_gpr(src2, false);
            return os.str();
        }
        if (opc == 0x00u && (word & (1ull << 22)) == 0) {
            const uint8_t dst = static_cast<uint8_t>((word >> 32) & 0xffu);
            const uint8_t src1 = static_cast<uint8_t>((word >> 14) & 0xffu);
            const uint8_t sz = static_cast<uint8_t>((word >> 24) & 0x7u);
            int32_t off = static_cast<int32_t>((word >> 1) & 0x1fffu);
            if (off & 0x1000) off |= ~0x1fff;
            os << pfx << "ldg." << type_name(t) << " " << fmt_gpr(dst, half_val) << ", g["
               << fmt_gpr(src1, false) << "+" << off << "], " << static_cast<unsigned>(sz);
            return os.str();
        }
        if (opc == 0x01u || opc == 0x0au) {
            const uint8_t dst = static_cast<uint8_t>((word >> 32) & 0xffu);
            const uint8_t src1 = static_cast<uint8_t>((word >> 14) & 0xffu);
            const uint8_t sz = static_cast<uint8_t>((word >> 24) & 0xffu);
            int32_t off = static_cast<int32_t>((word >> 1) & 0x1fffu);
            if (off & 0x1000) off |= ~0x1fff;
            os << pfx << (opc == 0x0au ? "ldlw." : "ldl.") << type_name(t) << " "
               << fmt_gpr(dst, half_val) << ", l[" << fmt_gpr(src1, false) << "+" << off << "], "
               << static_cast<unsigned>(sz);
            return os.str();
        }
        if (opc == 0x04u || opc == 0x0bu) {
            const uint8_t dst = static_cast<uint8_t>((word >> 41) & 0xffu);
            const uint8_t src = static_cast<uint8_t>((word >> 1) & 0xffu);
            const uint8_t sz = static_cast<uint8_t>((word >> 24) & 0xffu);
            int32_t off = static_cast<int32_t>(((word >> 32) & 0xffu) | (((word >> 9) & 0x1fu) << 8));
            if (off & 0x1000) off |= ~0x1fff;
            os << pfx << (opc == 0x0bu ? "stlw." : "stl.") << type_name(t) << " l["
               << fmt_gpr(dst, false) << "+" << off << "], " << fmt_gpr(src, half_val) << ", "
               << static_cast<unsigned>(sz);
            return os.str();
        }
        if (opc == 0x03u && (word & (1ull << 52)) == 0) {
            const uint8_t src1 = static_cast<uint8_t>((word >> 41) & 0xffu);
            const uint8_t src3 = static_cast<uint8_t>((word >> 1) & 0xffu);
            const uint8_t sz = static_cast<uint8_t>((word >> 24) & 0x7u);
            int32_t off = static_cast<int32_t>(((word >> 32) & 0xffu) | (((word >> 9) & 0x1fu) << 8));
            if (off & 0x1000) off |= ~0x1fff;
            os << pfx << "stg." << type_name(t) << " g[" << fmt_gpr(src1, false) << "+" << off
               << "], " << fmt_gpr(src3, half_val) << ", " << static_cast<unsigned>(sz);
            return os.str();
        }
    }

    if (cat == Category::Cat7) {
        const uint8_t opc = static_cast<uint8_t>((word >> 55) & 0xfu);
        std::string pfx;
        if (word & (1ull << 60)) pfx += "(sy)";
        if (word & (1ull << 44)) pfx += "(ss)";
        if (word & (1ull << 59)) pfx += "(jp)";
        if (opc == 0x0u || opc == 0x1u) {
            os << pfx << (opc == 0x0u ? "bar" : "fence");
            if (word & (1ull << 54)) os << ".g";
            if (word & (1ull << 53)) os << ".l";
            if (word & (1ull << 52)) os << ".r";
            if (word & (1ull << 51)) os << ".w";
            return os.str();
        }
    }

    char raw[32];
    std::snprintf(raw, sizeof(raw), "raw(0x%016llx)", static_cast<unsigned long long>(word));
    return raw;
}

std::vector<Insn> build_compute_write_u32_shader(uint64_t dst_iova,
                                                 uint32_t word0,
                                                 uint32_t word1) {
    const Reg r0x = make_full_reg(0, 0);
    const Reg r0y = make_full_reg(0, 1);
    const Reg r1x = make_full_reg(1, 0);
    const Reg r1y = make_full_reg(1, 1);

    std::vector<Insn> code;
    code.reserve(16);
    code.push_back(emit_mov_imm(r0x, DataType::U32, static_cast<uint32_t>(dst_iova & 0xffffffffull)));
    code.push_back(emit_mov_imm(r0y, DataType::U32, static_cast<uint32_t>(dst_iova >> 32)));
    code.push_back(emit_mov_imm(r1x, DataType::U32, word0));
    code.push_back(emit_mov_imm(r1y, DataType::U32, word1));
    code.push_back(emit_nop(SyncFlags{.repeat = 5u}));
    code.push_back(emit_stg_imm(r0x, 0, r1x, DataType::U32, 2u));
    code.push_back(emit_nop(SyncFlags{.sy = true}));
    code.push_back(emit_end());

    // Align shader size to 128-byte (16 x 64-bit instructions) Adreno icache instrlen blocks.
    while ((code.size() % 16u) != 0u) {
        code.push_back(emit_nop());
    }
    return code;
}

} // namespace snapmetal::ir3
