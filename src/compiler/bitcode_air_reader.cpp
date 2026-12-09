#include "snapmetal/bitcode_air_reader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <queue>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace snapmetal::compiler {

namespace {

// ---- Bitstream Reader (LLVM Bitstream format) ----

struct AbbrevOp {
    bool is_literal = false;
    uint8_t encoding = 0; // 1=Fixed, 2=VBR, 3=Array, 4=Char6, 5=Blob
    uint64_t data = 0;
};

struct Abbrev {
    std::vector<AbbrevOp> ops;
};

uint32_t read_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

char decode_char6(uint32_t v) noexcept {
    static constexpr const char kTable[65] =
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._";
    return kTable[v & 63u];
}

class BitstreamCursor {
public:
    BitstreamCursor(const uint8_t* bytes, size_t size) noexcept
        : bytes_(bytes), total_bits_(size * 8u) {}

    [[nodiscard]] size_t bit_pos() const noexcept { return bit_pos_; }
    [[nodiscard]] size_t total_bits() const noexcept { return total_bits_; }
    [[nodiscard]] bool at_end() const noexcept { return bit_pos_ >= total_bits_; }

    [[nodiscard]] uint64_t read_bits(uint32_t n) noexcept {
        if (n == 0u) return 0ull;
        uint64_t out = 0ull;
        uint32_t filled = 0u;
        while (filled < n && bit_pos_ < total_bits_) {
            const size_t byte_idx = bit_pos_ >> 3u;
            const uint32_t bit_off = static_cast<uint32_t>(bit_pos_ & 7u);
            const uint32_t take = std::min(n - filled, 8u - bit_off);
            const uint64_t chunk = (bytes_[byte_idx] >> bit_off) & ((1u << take) - 1u);
            out |= (chunk << filled);
            filled += take;
            bit_pos_ += take;
        }
        return out;
    }

    [[nodiscard]] uint64_t read_vbr64(uint32_t width) noexcept {
        if (width <= 1u) return 0ull;
        const uint64_t mask = (1ull << (width - 1u)) - 1ull;
        const uint64_t cont = 1ull << (width - 1u);
        uint64_t val = 0ull;
        uint32_t shift = 0u;
        for (uint32_t iter = 0; iter < 16u; ++iter) {
            const uint64_t piece = read_bits(width);
            val |= ((piece & mask) << shift);
            if ((piece & cont) == 0ull) break;
            shift += (width - 1u);
        }
        return val;
    }

    [[nodiscard]] uint32_t read_vbr32(uint32_t width) noexcept {
        return static_cast<uint32_t>(read_vbr64(width));
    }

    void align32() noexcept {
        const size_t rem = bit_pos_ & 31u;
        if (rem != 0u) {
            bit_pos_ = std::min(total_bits_, bit_pos_ + (32u - rem));
        }
    }

    void skip_words(uint64_t words) noexcept {
        align32();
        const size_t add_bits = static_cast<size_t>(words) * 32u;
        bit_pos_ = (add_bits <= total_bits_ - bit_pos_) ? (bit_pos_ + add_bits) : total_bits_;
    }

    [[nodiscard]] const uint8_t* bytes() const noexcept { return bytes_; }

private:
    const uint8_t* bytes_ = nullptr;
    size_t total_bits_ = 0;
    size_t bit_pos_ = 0;
};

struct BlockFrame {
    uint32_t block_id = 0;
    uint32_t prev_code_len = 2;
    uint32_t code_len = 2;
    size_t end_bit = 0;
    std::vector<Abbrev> abbrevs;
};

class BitstreamParser {
public:
    BitstreamParser(const uint8_t* bytes, size_t size) : cur_(bytes, size) {
        if (size >= 4 && bytes[0] == 'B' && bytes[1] == 'C' && bytes[2] == 0xc0u &&
            bytes[3] == 0xdeu) {
            (void)cur_.read_bits(32);
            valid_ = true;
        }
    }

    [[nodiscard]] bool valid() const noexcept { return valid_; }

    struct BlockInfoEntry {
        std::vector<Abbrev> abbrevs;
    };

    enum class EntryKind { EndBlock, SubBlock, Record, Error };

    struct Entry {
        EntryKind kind = EntryKind::Error;
        uint32_t id = 0; // block_id or record code
        std::vector<uint64_t> ops;
        const uint8_t* blob = nullptr;
        size_t blob_len = 0;
    };

    void enter_root_context() {
        stack_.clear();
        BlockFrame root{};
        root.block_id = 0;
        root.code_len = 2;
        root.end_bit = cur_.total_bits();
        stack_.push_back(std::move(root));
    }

    bool read_next(Entry* out) {
        while (!stack_.empty()) {
            BlockFrame& top = stack_.back();
            if (cur_.bit_pos() >= top.end_bit || cur_.at_end()) {
                stack_.pop_back();
                out->kind = EntryKind::EndBlock;
                return true;
            }
            const uint32_t abbrev_id = static_cast<uint32_t>(cur_.read_bits(top.code_len));
            if (abbrev_id == 0u) { // END_BLOCK
                cur_.align32();
                stack_.pop_back();
                out->kind = EntryKind::EndBlock;
                return true;
            }
            if (abbrev_id == 1u) { // ENTER_SUBBLOCK
                const uint32_t bid = cur_.read_vbr32(8);
                const uint32_t new_len = cur_.read_vbr32(4);
                cur_.align32();
                const uint64_t num_words = cur_.read_bits(32);
                const size_t end_b = std::min(cur_.total_bits(),
                                              cur_.bit_pos() + static_cast<size_t>(num_words) * 32u);
                if (bid == 0u) {
                    // BLOCKINFO_BLOCK_ID handled internally so all readers see its abbrevs.
                    parse_blockinfo(new_len, end_b);
                    continue;
                }
                BlockFrame child{};
                child.block_id = bid;
                child.prev_code_len = top.code_len;
                child.code_len = new_len;
                child.end_bit = end_b;
                auto bi = blockinfo_.find(bid);
                if (bi != blockinfo_.end()) {
                    child.abbrevs = bi->second.abbrevs;
                }
                stack_.push_back(std::move(child));
                out->kind = EntryKind::SubBlock;
                out->id = bid;
                return true;
            }
            if (abbrev_id == 2u) { // DEFINE_ABBREV
                Abbrev a = read_abbrev();
                stack_.back().abbrevs.push_back(std::move(a));
                continue;
            }
            if (abbrev_id == 3u) { // UNABBREV_RECORD
                out->kind = EntryKind::Record;
                out->id = cur_.read_vbr32(6);
                const uint32_t n = cur_.read_vbr32(6);
                out->ops.resize(n);
                out->blob = nullptr;
                out->blob_len = 0;
                for (uint32_t i = 0; i < n; ++i) {
                    out->ops[i] = cur_.read_vbr64(6);
                }
                return true;
            }
            // Application abbreviation
            const uint32_t idx = abbrev_id - 4u;
            if (idx >= top.abbrevs.size()) {
                out->kind = EntryKind::Error;
                return false;
            }
            out->kind = EntryKind::Record;
            out->ops.clear();
            out->blob = nullptr;
            out->blob_len = 0;
            const Abbrev& ab = top.abbrevs[idx];
            if (!decode_abbrev_record(ab, out)) {
                out->kind = EntryKind::Error;
                return false;
            }
            return true;
        }
        return false;
    }

    void skip_current_subblock() {
        if (stack_.size() <= 1u) return;
        const size_t target = stack_.back().end_bit;
        while (cur_.bit_pos() < target && !cur_.at_end()) {
            const size_t rem = target - cur_.bit_pos();
            (void)cur_.read_bits(static_cast<uint32_t>(std::min<size_t>(rem, 32u)));
        }
        stack_.pop_back();
    }

private:
    Abbrev read_abbrev() {
        Abbrev a;
        const uint32_t n = cur_.read_vbr32(5);
        a.ops.reserve(n);
        for (uint32_t i = 0; i < n; ++i) {
            AbbrevOp op{};
            op.is_literal = cur_.read_bits(1) != 0u;
            if (op.is_literal) {
                op.data = cur_.read_vbr64(8);
            } else {
                op.encoding = static_cast<uint8_t>(cur_.read_bits(3));
                if (op.encoding == 1u || op.encoding == 2u) {
                    op.data = cur_.read_vbr64(5);
                }
            }
            a.ops.push_back(op);
        }
        return a;
    }

    uint64_t read_abbrev_scalar(const AbbrevOp& op) {
        if (op.is_literal) return op.data;
        switch (op.encoding) {
        case 1:
            return cur_.read_bits(static_cast<uint32_t>(op.data));
        case 2:
            return cur_.read_vbr64(static_cast<uint32_t>(op.data));
        case 4:
            return static_cast<uint64_t>(decode_char6(static_cast<uint32_t>(cur_.read_bits(6))));
        default:
            return 0ull;
        }
    }

    bool decode_abbrev_record(const Abbrev& ab, Entry* out) {
        if (ab.ops.empty()) return false;
        out->id = static_cast<uint32_t>(read_abbrev_scalar(ab.ops[0]));
        for (size_t i = 1; i < ab.ops.size(); ++i) {
            const AbbrevOp& op = ab.ops[i];
            if (!op.is_literal && op.encoding == 3u) { // Array
                if (i + 1 >= ab.ops.size()) return false;
                const AbbrevOp& elt_op = ab.ops[++i];
                const uint32_t n = cur_.read_vbr32(6);
                for (uint32_t k = 0; k < n; ++k) {
                    out->ops.push_back(read_abbrev_scalar(elt_op));
                }
            } else if (!op.is_literal && op.encoding == 5u) { // Blob
                const uint32_t len = cur_.read_vbr32(6);
                cur_.align32();
                const size_t byte_off = cur_.bit_pos() >> 3u;
                const size_t avail_bytes = (cur_.total_bits() >> 3u);
                if (byte_off + len > avail_bytes) return false;
                out->blob = cur_.bytes() + byte_off;
                out->blob_len = len;
                const size_t skip_bytes = (static_cast<size_t>(len) + 3u) & ~size_t(3u);
                for (size_t b = 0; b < skip_bytes; ++b) {
                    (void)cur_.read_bits(8);
                }
            } else {
                out->ops.push_back(read_abbrev_scalar(op));
            }
        }
        return true;
    }

    void parse_blockinfo(uint32_t code_len, size_t end_bit) {
        uint32_t cur_bid = 0;
        while (cur_.bit_pos() < end_bit && !cur_.at_end()) {
            const uint32_t aid = static_cast<uint32_t>(cur_.read_bits(code_len));
            if (aid == 0u) {
                cur_.align32();
                break;
            }
            if (aid == 2u) {
                blockinfo_[cur_bid].abbrevs.push_back(read_abbrev());
            } else if (aid == 3u) {
                const uint32_t code = cur_.read_vbr32(6);
                const uint32_t n = cur_.read_vbr32(6);
                std::vector<uint64_t> ops(n);
                for (uint32_t i = 0; i < n; ++i) ops[i] = cur_.read_vbr64(6);
                if (code == 1u && !ops.empty()) { // SETBID
                    cur_bid = static_cast<uint32_t>(ops[0]);
                }
            } else if (aid == 1u) {
                (void)cur_.read_vbr32(8);
                (void)cur_.read_vbr32(4);
                cur_.align32();
                const uint64_t w = cur_.read_bits(32);
                cur_.skip_words(w);
            }
        }
    }

    BitstreamCursor cur_;
    bool valid_ = false;
    std::vector<BlockFrame> stack_;
    std::unordered_map<uint32_t, BlockInfoEntry> blockinfo_;
};

// ---- Decoded IR Model ----

struct TypeDesc {
    enum class Kind { Void, Half, BFloat, Float, Double, Integer, Pointer, Vector, Array, Struct, Function, Metadata, Other };
    Kind kind = Kind::Other;
    uint32_t bit_width = 0;
    uint32_t num_elts = 0;
    uint32_t addrspace = 0;
    uint32_t pointee_or_elem = 0;
    bool opaque_ptr = false;
    bool packed = false;
    std::vector<uint32_t> members;
    std::string struct_name;
};

struct BcConst {
    uint32_t type_id = 0;
    enum class Kind { Zero, Undef, Int, Float32, Half16, Aggregate, Data, GEP, CeCast } kind = Kind::Zero;
    uint64_t int_val = 0;
    uint32_t gep_src_ty = 0;
    uint32_t cast_op = 0;
    std::vector<uint64_t> elems; // value IDs (Aggregate/CeCast) or raw elements (Data) or [base_id, idx...]
};

struct BcGlobal {
    std::string name;
    uint32_t ptr_type_id = 0;
    uint32_t value_type_id = 0;
    uint32_t addrspace = 0;
    bool is_const = false;
    bool explicit_type = true;
    uint32_t init_id = 0; // value_id + 1 (0 if none)
    uint32_t value_id = 0;
};

struct BcFuncDecl {
    std::string name;
    uint32_t func_type_id = 0;
    bool is_proto = false;
    uint32_t value_id = 0;
    std::vector<uint64_t> param_attrs;
};

struct MdItem {
    enum class Kind { None, String, Value, Node };
    Kind kind = Kind::None;
    std::string str;
    uint32_t val_type_id = 0;
    uint32_t val_id = 0;
    std::vector<uint32_t> ops; // 1-based refs into md_items (0 = null)
};

struct BcInst {
    enum class Opcode {
        BinOp, UnOp, Cast, GEP, Load, Store, ExtractElt, InsertElt, ShuffleVec,
        ExtractVal, InsertVal, Cmp, Select, Branch, Switch, Unreachable, Ret, Phi, Call, Alloca
    } op = Opcode::Ret;
    uint32_t val_id = 0;
    uint32_t type_id = 0;
    uint32_t subop = 0;
    uint32_t pred = 0;
    bool fast_math = false;
    std::vector<uint64_t> ops;
};

struct BcBasicBlock {
    uint32_t id = 0;
    std::vector<BcInst> insts;
};

struct BcModuleShared {
    enum class ValKind { Global, Function, Const };
    struct ValSlot {
        ValKind kind = ValKind::Const;
        uint32_t index = 0;
        uint32_t type_id = 0;
    };
    std::vector<BcGlobal> globals;
    std::vector<BcFuncDecl> functions;
    std::vector<ValSlot> module_values;
    std::vector<MdItem> md_items;
    std::unordered_map<std::string, std::vector<uint32_t>> named_md;
};

struct BcModule {
    using ValKind = BcModuleShared::ValKind;
    using ValSlot = BcModuleShared::ValSlot;

    std::shared_ptr<BcModuleShared> shared;
    std::string strtab;
    std::vector<TypeDesc> types;
    std::vector<BcConst> constants;

    // Reference aliases into `shared` so shallow copies share all read-only module tables
    // (`globals`, `functions`, `module_values`, `md_items`, `named_md`) in O(1) without deep copies.
    std::vector<BcGlobal>& globals;
    std::vector<BcFuncDecl>& functions;
    std::vector<ValSlot>& module_values;
    std::vector<MdItem>& md_items;
    std::unordered_map<std::string, std::vector<uint32_t>>& named_md;

    BcModule()
        : shared(std::make_shared<BcModuleShared>()),
          globals(shared->globals),
          functions(shared->functions),
          module_values(shared->module_values),
          md_items(shared->md_items),
          named_md(shared->named_md) {}

    BcModule(const BcModule& o)
        : shared(o.shared),
          types(o.types),
          constants(o.constants),
          globals(shared->globals),
          functions(shared->functions),
          module_values(shared->module_values),
          md_items(shared->md_items),
          named_md(shared->named_md) {}

    BcModule& operator=(const BcModule&) = delete;

    [[nodiscard]] const TypeDesc* get_type(uint32_t id) const noexcept {
        return id < types.size() ? &types[id] : nullptr;
    }

    [[nodiscard]] uint32_t flat_lanes(uint32_t ty_id) const noexcept {
        const TypeDesc* t = get_type(ty_id);
        if (!t) return 1u;
        if (t->kind == TypeDesc::Kind::Vector || t->kind == TypeDesc::Kind::Array) {
            return std::max(1u, t->num_elts) * flat_lanes(t->pointee_or_elem);
        }
        if (t->kind == TypeDesc::Kind::Struct) {
            uint32_t s = 0;
            for (uint32_t m : t->members) s += flat_lanes(m);
            return std::max(1u, s);
        }
        return 1u;
    }

    [[nodiscard]] ValueType scalar_snap_type(uint32_t ty_id) const noexcept {
        const TypeDesc* t = get_type(ty_id);
        if (!t) return ValueType::U32;
        if (t->kind == TypeDesc::Kind::Vector || t->kind == TypeDesc::Kind::Array) {
            return scalar_snap_type(t->pointee_or_elem);
        }
        switch (t->kind) {
        case TypeDesc::Kind::Void:
            return ValueType::Void;
        case TypeDesc::Kind::Half:
            return ValueType::F16;
        case TypeDesc::Kind::BFloat:
            return ValueType::U16;
        case TypeDesc::Kind::Float:
            return ValueType::F32;
        case TypeDesc::Kind::Integer:
            return t->bit_width <= 16u ? ValueType::U16 : ValueType::U32;
        case TypeDesc::Kind::Pointer:
            return ValueType::Ptr64;
        default:
            return ValueType::U32;
        }
    }

    void collect_flat_lane_types(uint32_t ty_id,
                                 std::vector<ValueType>& out,
                                 uint32_t depth = 0u) const {
        if (depth > 16u) {
            out.push_back(ValueType::U32);
            return;
        }
        const TypeDesc* t = get_type(ty_id);
        if (!t) {
            out.push_back(ValueType::U32);
            return;
        }
        if (t->kind == TypeDesc::Kind::Void) return;
        if (t->kind == TypeDesc::Kind::Vector) {
            const uint32_t n = std::max(1u, t->num_elts);
            const ValueType st = scalar_snap_type(t->pointee_or_elem);
            for (uint32_t i = 0u; i < n; ++i) out.push_back(st);
            return;
        }
        if (t->kind == TypeDesc::Kind::Array) {
            const uint32_t n = std::max(1u, t->num_elts);
            for (uint32_t i = 0u; i < n; ++i) {
                collect_flat_lane_types(t->pointee_or_elem, out, depth + 1u);
            }
            return;
        }
        if (t->kind == TypeDesc::Kind::Struct) {
            for (uint32_t m : t->members) {
                collect_flat_lane_types(m, out, depth + 1u);
            }
            return;
        }
        out.push_back(scalar_snap_type(ty_id));
    }

    std::vector<ValueType> flat_lane_types(uint32_t ty_id) const {
        std::vector<ValueType> out;
        collect_flat_lane_types(ty_id, out, 0u);
        return out;
    }
};

int64_t decode_signed_vbr_int(uint64_t raw) noexcept {
    if ((raw & 1ull) != 0ull) {
        return -static_cast<int64_t>(raw >> 1u);
    }
    return static_cast<int64_t>(raw >> 1u);
}

std::pair<uint32_t, uint32_t> type_size_align(const BcModule& mod, uint32_t ty_id, uint32_t depth = 0u) noexcept {
    if (depth > 16u) return {4u, 4u};
    const TypeDesc* t = mod.get_type(ty_id);
    if (!t) return {4u, 4u};
    switch (t->kind) {
    case TypeDesc::Kind::Void:
        return {0u, 1u};
    case TypeDesc::Kind::Half:
    case TypeDesc::Kind::BFloat:
        return {2u, 2u};
    case TypeDesc::Kind::Float:
        return {4u, 4u};
    case TypeDesc::Kind::Integer: {
        const uint32_t bytes = t->bit_width <= 8u ? 1u : (t->bit_width <= 16u ? 2u : (t->bit_width <= 32u ? 4u : 8u));
        return {bytes, bytes};
    }
    case TypeDesc::Kind::Pointer:
        return {8u, 8u};
    case TypeDesc::Kind::Vector: {
        const auto [es, ea] = type_size_align(mod, t->pointee_or_elem, depth + 1u);
        const uint32_t n = std::max(1u, t->num_elts);
        const uint32_t padded = (n == 3u) ? 4u : n;
        const uint32_t al = std::min(16u, std::max(1u, ea * padded));
        return {std::max(1u, es) * padded, al};
    }
    case TypeDesc::Kind::Array: {
        const auto [es, ea] = type_size_align(mod, t->pointee_or_elem, depth + 1u);
        const uint32_t al = std::max(1u, ea);
        const uint32_t stride = (es + al - 1u) & ~(al - 1u);
        return {std::max(1u, t->num_elts) * stride, al};
    }
    case TypeDesc::Kind::Struct: {
        uint32_t off = 0u;
        uint32_t max_al = 1u;
        for (uint32_t m : t->members) {
            const auto [ms, ma] = type_size_align(mod, m, depth + 1u);
            const uint32_t mal = std::max(1u, ma);
            if (!t->packed) {
                off = (off + mal - 1u) & ~(mal - 1u);
                max_al = std::max(max_al, mal);
            }
            off += ms;
        }
        if (!t->packed) {
            off = (off + max_al - 1u) & ~(max_al - 1u);
        }
        return {off, max_al};
    }
    default:
        return {4u, 4u};
    }
}

uint32_t struct_member_offset(const BcModule& mod, uint32_t struct_ty_id, uint32_t field_idx) noexcept {
    const TypeDesc* t = mod.get_type(struct_ty_id);
    if (!t || t->kind != TypeDesc::Kind::Struct) return 0u;
    uint32_t off = 0u;
    const uint32_t limit = std::min<uint32_t>(field_idx, static_cast<uint32_t>(t->members.size()));
    for (uint32_t m = 0; m < limit; ++m) {
        const auto [ms, ma] = type_size_align(mod, t->members[m]);
        const uint32_t mal = std::max(1u, ma);
        if (!t->packed) {
            off = (off + mal - 1u) & ~(mal - 1u);
        }
        off += ms;
    }
    if (field_idx < t->members.size() && !t->packed) {
        const uint32_t ma = std::max(1u, type_size_align(mod, t->members[field_idx]).second);
        off = (off + ma - 1u) & ~(ma - 1u);
    }
    return off;
}

struct FlatLaneLayout {
    uint32_t off_bytes = 0;
    uint32_t byte_width = 4;
    ValueType snap_type = ValueType::U32;
    uint32_t llvm_type_id = 0;
};

uint32_t scalar_byte_width(const BcModule& mod, uint32_t ty_id) noexcept {
    const TypeDesc* t = mod.get_type(ty_id);
    if (!t) return 4u;
    if (t->kind == TypeDesc::Kind::Vector) return scalar_byte_width(mod, t->pointee_or_elem);
    switch (t->kind) {
    case TypeDesc::Kind::Half:
    case TypeDesc::Kind::BFloat: return 2u;
    case TypeDesc::Kind::Float: return 4u;
    case TypeDesc::Kind::Double: return 8u;
    case TypeDesc::Kind::Pointer: return 8u;
    case TypeDesc::Kind::Integer:
        return t->bit_width <= 8u ? 1u : (t->bit_width <= 16u ? 2u : (t->bit_width <= 32u ? 4u : 8u));
    default:
        return 4u;
    }
}

uint32_t scalar_bit_width(const BcModule& mod, uint32_t ty_id) noexcept {
    const TypeDesc* t = mod.get_type(ty_id);
    if (!t) return 32u;
    if (t->kind == TypeDesc::Kind::Vector) return scalar_bit_width(mod, t->pointee_or_elem);
    switch (t->kind) {
    case TypeDesc::Kind::Integer: return std::max(1u, std::min(64u, t->bit_width));
    case TypeDesc::Kind::Half:
    case TypeDesc::Kind::BFloat: return 16u;
    case TypeDesc::Kind::Float: return 32u;
    case TypeDesc::Kind::Double:
    case TypeDesc::Kind::Pointer: return 64u;
    default: return 32u;
    }
}

bool is_int_or_int_vec_type(const BcModule& mod, uint32_t ty_id) noexcept {
    const TypeDesc* t = mod.get_type(ty_id);
    if (!t) return false;
    if (t->kind == TypeDesc::Kind::Vector) t = mod.get_type(t->pointee_or_elem);
    return t && t->kind == TypeDesc::Kind::Integer;
}

bool is_int_aggregate_type(const BcModule& mod, uint32_t ty_id, int depth = 0) noexcept {
    if (depth > 8) return false;
    if (is_int_or_int_vec_type(mod, ty_id)) return true;
    const TypeDesc* t = mod.get_type(ty_id);
    if (!t || mod.flat_lanes(ty_id) > 16u) return false;
    if (t->kind == TypeDesc::Kind::Array) {
        return is_int_aggregate_type(mod, t->pointee_or_elem, depth + 1);
    }
    if (t->kind == TypeDesc::Kind::Struct) {
        if (t->members.empty()) return false;
        for (uint32_t m : t->members) {
            if (!is_int_aggregate_type(mod, m, depth + 1)) return false;
        }
        return true;
    }
    return false;
}

uint64_t mask_for_bits(uint32_t bw) noexcept {
    return (bw == 0u || bw >= 64u) ? ~0ull : ((1ull << bw) - 1ull);
}

int64_t sext_from_bits(uint64_t v, uint32_t bw) noexcept {
    const uint64_t m = mask_for_bits(bw);
    v &= m;
    if (bw > 0u && bw < 64u && (v & (1ull << (bw - 1u))) != 0ull) {
        v |= ~m;
    }
    return static_cast<int64_t>(v);
}

uint32_t global_pointee_type(const BcModule& mod, const BcGlobal& g) noexcept {
    if (g.explicit_type) return g.value_type_id;
    const TypeDesc* t = mod.get_type(g.value_type_id);
    if (t && t->kind == TypeDesc::Kind::Pointer && !t->opaque_ptr) return t->pointee_or_elem;
    return g.value_type_id;
}

void collect_flat_lane_offsets(const BcModule& mod,
                               uint32_t ty_id,
                               uint32_t base_off,
                               std::vector<FlatLaneLayout>& out,
                               uint32_t depth = 0u) {
    if (depth > 16u) {
        out.push_back(FlatLaneLayout{base_off, scalar_byte_width(mod, ty_id), mod.scalar_snap_type(ty_id), ty_id});
        return;
    }
    const TypeDesc* t = mod.get_type(ty_id);
    if (!t) {
        out.push_back(FlatLaneLayout{base_off, 4u, ValueType::U32, ty_id});
        return;
    }
    if (t->kind == TypeDesc::Kind::Vector) {
        const auto [es, _] = type_size_align(mod, t->pointee_or_elem, depth + 1u);
        const uint32_t n = std::max(1u, t->num_elts);
        const ValueType est = mod.scalar_snap_type(t->pointee_or_elem);
        const uint32_t bw = scalar_byte_width(mod, t->pointee_or_elem);
        for (uint32_t i = 0; i < n; ++i) {
            out.push_back(FlatLaneLayout{base_off + i * std::max(1u, es), bw, est, t->pointee_or_elem});
        }
        return;
    }
    if (t->kind == TypeDesc::Kind::Array) {
        const auto [es, ea] = type_size_align(mod, t->pointee_or_elem, depth + 1u);
        const uint32_t al = std::max(1u, ea);
        const uint32_t stride = (es + al - 1u) & ~(al - 1u);
        const uint32_t n = std::max(1u, t->num_elts);
        for (uint32_t i = 0; i < n; ++i) {
            collect_flat_lane_offsets(mod, t->pointee_or_elem, base_off + i * stride, out, depth + 1u);
        }
        return;
    }
    if (t->kind == TypeDesc::Kind::Struct) {
        for (size_t m = 0; m < t->members.size(); ++m) {
            const uint32_t m_off = struct_member_offset(mod, ty_id, static_cast<uint32_t>(m));
            collect_flat_lane_offsets(mod, t->members[m], base_off + m_off, out, depth + 1u);
        }
        return;
    }
    out.push_back(FlatLaneLayout{base_off, scalar_byte_width(mod, ty_id), mod.scalar_snap_type(ty_id), ty_id});
}

std::string ops_to_string(const std::vector<uint64_t>& ops, size_t start = 0) {
    std::string s;
    for (size_t i = start; i < ops.size(); ++i) {
        s.push_back(static_cast<char>(ops[i] & 0xffu));
    }
    return s;
}

bool parse_constants_records(const std::vector<BitstreamParser::Entry>& entries,
                             size_t* io_idx,
                             BcModule& mod,
                             std::vector<BcModule::ValSlot>& values) {
    uint32_t cur_ty = 0;
    while (*io_idx < entries.size()) {
        const auto& e = entries[*io_idx];
        ++(*io_idx);
        if (e.kind == BitstreamParser::EntryKind::EndBlock) return true;
        if (e.kind != BitstreamParser::EntryKind::Record) continue;

        auto push_const = [&](BcConst c) {
            const uint32_t cid = static_cast<uint32_t>(mod.constants.size());
            const uint32_t tid = c.type_id;
            mod.constants.push_back(std::move(c));
            values.push_back(BcModule::ValSlot{BcModule::ValKind::Const, cid, tid});
        };

        switch (e.id) {
        case 1: // CST_CODE_SETTYPE
            if (!e.ops.empty()) cur_ty = static_cast<uint32_t>(e.ops[0]);
            break;
        case 2: // CST_CODE_NULL
        case 3: // CST_CODE_UNDEF
        case 26: { // CST_CODE_POISON
            BcConst c{};
            c.type_id = cur_ty;
            c.kind = (e.id == 2u) ? BcConst::Kind::Zero : BcConst::Kind::Undef;
            push_const(std::move(c));
            break;
        }
        case 4: // CST_CODE_INTEGER
        case 35: { // CST_CODE_BYTE
            BcConst c{};
            c.type_id = cur_ty;
            c.kind = BcConst::Kind::Int;
            c.int_val = e.ops.empty() ? 0ull : static_cast<uint64_t>(decode_signed_vbr_int(e.ops[0]));
            push_const(std::move(c));
            break;
        }
        case 6: { // CST_CODE_FLOAT
            BcConst c{};
            c.type_id = cur_ty;
            const TypeDesc* t = mod.get_type(cur_ty);
            const TypeDesc* scalar = (t && t->kind == TypeDesc::Kind::Vector) ? mod.get_type(t->pointee_or_elem) : t;
            if (scalar && scalar->kind == TypeDesc::Kind::BFloat) {
                c.kind = BcConst::Kind::Int;
            } else {
                c.kind = (scalar && scalar->kind == TypeDesc::Kind::Half) ? BcConst::Kind::Half16
                                                                           : BcConst::Kind::Float32;
            }
            c.int_val = e.ops.empty() ? 0ull : e.ops[0];
            push_const(std::move(c));
            break;
        }
        case 7: { // CST_CODE_AGGREGATE
            BcConst c{};
            c.type_id = cur_ty;
            c.kind = BcConst::Kind::Aggregate;
            c.elems = e.ops;
            push_const(std::move(c));
            break;
        }
        case 11: { // CST_CODE_CE_CAST: [cast_opc, opty, opval]
            BcConst c{};
            c.type_id = cur_ty;
            c.kind = BcConst::Kind::CeCast;
            if (e.ops.size() >= 3u) {
                c.cast_op = static_cast<uint32_t>(e.ops[0]);
                c.elems.push_back(e.ops[2]);
            }
            push_const(std::move(c));
            break;
        }
        case 12:   // CST_CODE_CE_GEP: [ty?, base_ty, base_val, idx0_ty, idx0_val, ...]
        case 20: { // CST_CODE_CE_INBOUNDS_GEP
            BcConst c{};
            c.type_id = cur_ty;
            c.kind = BcConst::Kind::GEP;
            size_t p = 0u;
            if ((e.ops.size() & 1u) != 0u && !e.ops.empty()) {
                c.gep_src_ty = static_cast<uint32_t>(e.ops[0]);
                p = 1u;
            }
            for (; p + 1u < e.ops.size(); p += 2u) {
                c.elems.push_back(e.ops[p + 1u]);
            }
            push_const(std::move(c));
            break;
        }
        case 22: { // CST_CODE_DATA
            BcConst c{};
            c.type_id = cur_ty;
            c.kind = BcConst::Kind::Data;
            c.elems = e.ops;
            push_const(std::move(c));
            break;
        }
        case 24: { // CST_CODE_CE_GEP_WITH_INRANGE_INDEX: [inrange_op, ty?, (ty, val)...]
            BcConst c{};
            c.type_id = cur_ty;
            c.kind = BcConst::Kind::GEP;
            size_t p = 1u;
            if (e.ops.size() > 1u && ((e.ops.size() - 1u) & 1u) != 0u) {
                c.gep_src_ty = static_cast<uint32_t>(e.ops[1]);
                p = 2u;
            }
            for (; p + 1u < e.ops.size(); p += 2u) {
                c.elems.push_back(e.ops[p + 1u]);
            }
            push_const(std::move(c));
            break;
        }
        default: {
            BcConst c{};
            c.type_id = cur_ty;
            c.kind = BcConst::Kind::Zero;
            push_const(std::move(c));
            break;
        }
        }
    }
    return true;
}

bool parse_metadata_records(const std::vector<BitstreamParser::Entry>& entries,
                            size_t* io_idx,
                            BcModule& mod) {
    std::string pending_name;
    while (*io_idx < entries.size()) {
        const auto& e = entries[*io_idx];
        ++(*io_idx);
        if (e.kind == BitstreamParser::EntryKind::EndBlock) return true;
        if (e.kind != BitstreamParser::EntryKind::Record) continue;

        switch (e.id) {
        case 35: { // METADATA_STRINGS
            if (!e.blob || e.ops.empty()) break;
            const uint32_t count = static_cast<uint32_t>(e.ops[0]);
            const size_t char_off = e.ops.size() > 1 ? static_cast<size_t>(e.ops[1]) : 0u;
            if (char_off > e.blob_len) break;
            BitstreamCursor cur(e.blob, char_off);
            size_t s_pos = char_off;
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t slen = cur.read_vbr32(6);
                MdItem item{};
                item.kind = MdItem::Kind::String;
                if (s_pos + slen <= e.blob_len) {
                    item.str.assign(reinterpret_cast<const char*>(e.blob + s_pos), slen);
                    s_pos += slen;
                }
                mod.md_items.push_back(std::move(item));
            }
            break;
        }
        case 1: { // METADATA_STRING_OLD
            MdItem item{};
            item.kind = MdItem::Kind::String;
            if (e.blob && e.blob_len > 0) {
                item.str.assign(reinterpret_cast<const char*>(e.blob), e.blob_len);
            } else {
                item.str = ops_to_string(e.ops);
            }
            mod.md_items.push_back(std::move(item));
            break;
        }
        case 2: { // METADATA_VALUE
            MdItem item{};
            item.kind = MdItem::Kind::Value;
            item.val_type_id = e.ops.size() > 0 ? static_cast<uint32_t>(e.ops[0]) : 0u;
            item.val_id = e.ops.size() > 1 ? static_cast<uint32_t>(e.ops[1]) : 0u;
            mod.md_items.push_back(std::move(item));
            break;
        }
        case 3:   // METADATA_NODE
        case 5: { // METADATA_DISTINCT_NODE
            MdItem item{};
            item.kind = MdItem::Kind::Node;
            for (uint64_t v : e.ops) item.ops.push_back(static_cast<uint32_t>(v));
            mod.md_items.push_back(std::move(item));
            break;
        }
        case 4: // METADATA_NAME
            pending_name = ops_to_string(e.ops);
            break;
        case 10: { // METADATA_NAMED_NODE
            std::vector<uint32_t> refs;
            for (uint64_t v : e.ops) refs.push_back(static_cast<uint32_t>(v));
            if (!pending_name.empty()) {
                mod.named_md[pending_name] = std::move(refs);
                pending_name.clear();
            }
            break;
        }
        case 6:  // METADATA_KIND
        case 11: // METADATA_ATTACHMENT
        case 36: // METADATA_GLOBAL_DECL_ATTACHMENT
        case 38: // METADATA_INDEX_OFFSET
        case 39: // METADATA_INDEX
            break;
        default: {
            // Debug / DI records (LOCATION=7, GENERIC_DEBUG=12..49) occupy MD slot.
            MdItem placeholder{};
            placeholder.kind = MdItem::Kind::Node;
            mod.md_items.push_back(std::move(placeholder));
            break;
        }
        }
    }
    return true;
}

std::vector<uint32_t> decode_air_node_ops(const BcModule& mod, const MdItem& node) {
    // Handles both exact LLVM index encoding (N == md[N] vs 1-based N == md[N-1]).
    std::vector<uint32_t> out;
    out.reserve(node.ops.size());
    for (uint32_t ref : node.ops) {
        if (ref == 0u || ref > mod.md_items.size()) continue;
        out.push_back(ref - 1u);
    }
    return out;
}

std::vector<std::string> md_node_tokens(const BcModule& mod, uint32_t md_idx) {
    std::vector<std::string> out;
    if (md_idx >= mod.md_items.size()) return out;
    const auto& n = mod.md_items[md_idx];
    for (uint32_t op_idx : decode_air_node_ops(mod, n)) {
        if (mod.md_items[op_idx].kind == MdItem::Kind::String) {
            out.push_back(mod.md_items[op_idx].str);
        }
    }
    return out;
}

struct OptU32 {
    bool has = false;
    uint32_t val = 0;
};

OptU32 md_item_u32(const BcModule& mod, uint32_t md_idx) {
    if (md_idx >= mod.md_items.size()) return {};
    const auto& m = mod.md_items[md_idx];
    if (m.kind == MdItem::Kind::Value && m.val_id < mod.module_values.size()) {
        const auto& vs = mod.module_values[m.val_id];
        if (vs.kind == BcModule::ValKind::Const && vs.index < mod.constants.size()) {
            const auto& c = mod.constants[vs.index];
            if (c.kind == BcConst::Kind::Int) return {true, static_cast<uint32_t>(c.int_val)};
            if (c.kind == BcConst::Kind::Zero) return {true, 0u};
        }
    }
    return {};
}

struct GlobalPtr {
    uint32_t gvid = 0;
    int64_t off = 0;
};

uint32_t global_addrspace(const BcModule& mod, const BcGlobal& g) noexcept {
    if (g.addrspace != 0u) return g.addrspace;
    const TypeDesc* td = mod.get_type(g.value_type_id);
    if (td && td->kind == TypeDesc::Kind::Pointer) return td->addrspace;
    return 0u;
}

struct StaticGlobalState {
    std::unordered_map<uint32_t, std::vector<uint8_t>> global_mem;
    std::unordered_map<uint32_t, bool> fc_defined;
    bool has_unprovided_required_fc = false;
};

bool compute_gep_const_offset(const BcModule& mod,
                              const std::vector<BcModule::ValSlot>& values,
                              uint32_t init_cur_ty,
                              uint32_t base_ptr_vid,
                              const uint64_t* idx_vids,
                              size_t num_idxs,
                              const std::function<bool(uint32_t, int64_t*)>& get_i64,
                              int64_t* out_off) {
    uint32_t cur_ty = init_cur_ty;
    if (cur_ty == 0u && base_ptr_vid < values.size()) {
        const TypeDesc* pt = mod.get_type(values[base_ptr_vid].type_id);
        if (pt && pt->kind == TypeDesc::Kind::Pointer && !pt->opaque_ptr) {
            cur_ty = pt->pointee_or_elem;
        } else if (values[base_ptr_vid].kind == BcModule::ValKind::Global &&
                   values[base_ptr_vid].index < mod.globals.size()) {
            cur_ty = global_pointee_type(mod, mod.globals[values[base_ptr_vid].index]);
        }
    }
    int64_t const_off = 0;
    for (size_t k = 0u; k < num_idxs; ++k) {
        const uint32_t idx_vid = static_cast<uint32_t>(idx_vids[k]);
        int64_t c_idx = 0;
        if (!get_i64(idx_vid, &c_idx)) return false;
        if (k == 0u) {
            const uint32_t elem_stride = std::max(1u, type_size_align(mod, cur_ty).first);
            const_off += c_idx * static_cast<int64_t>(elem_stride);
            continue;
        }
        const TypeDesc* ctd = mod.get_type(cur_ty);
        if (ctd && ctd->kind == TypeDesc::Kind::Struct) {
            const uint32_t fi = c_idx >= 0 ? static_cast<uint32_t>(c_idx) : 0u;
            const_off += static_cast<int64_t>(struct_member_offset(mod, cur_ty, fi));
            cur_ty = (fi < ctd->members.size()) ? ctd->members[fi] : 0u;
        } else if (ctd && ctd->kind == TypeDesc::Kind::Array) {
            const auto [es, ea] = type_size_align(mod, ctd->pointee_or_elem);
            const uint32_t al = std::max(1u, ea);
            const uint32_t stride = std::max(1u, (es + al - 1u) & ~(al - 1u));
            const_off += c_idx * static_cast<int64_t>(stride);
            cur_ty = ctd->pointee_or_elem;
        } else if (ctd && ctd->kind == TypeDesc::Kind::Vector) {
            const uint32_t es = std::max(1u, type_size_align(mod, ctd->pointee_or_elem).first);
            const_off += c_idx * static_cast<int64_t>(es);
            cur_ty = ctd->pointee_or_elem;
        } else {
            return false;
        }
    }
    *out_off = const_off;
    return true;
}

bool resolve_global_ptr_const(const BcModule& mod,
                              const std::vector<BcModule::ValSlot>& values,
                              const std::unordered_map<uint32_t, GlobalPtr>& dyn_ptrs,
                              uint32_t vid,
                              GlobalPtr* out,
                              int depth = 0) {
    if (depth > 16) return false;
    if (auto it = dyn_ptrs.find(vid); it != dyn_ptrs.end()) {
        *out = it->second;
        return true;
    }
    if (vid >= values.size()) return false;
    const auto& vs = values[vid];
    if (vs.kind == BcModule::ValKind::Global) {
        *out = GlobalPtr{vid, 0};
        return true;
    }
    if (vs.kind == BcModule::ValKind::Const && vs.index < mod.constants.size()) {
        const BcConst& c = mod.constants[vs.index];
        if (c.kind == BcConst::Kind::CeCast && !c.elems.empty()) {
            return resolve_global_ptr_const(mod, values, dyn_ptrs, static_cast<uint32_t>(c.elems[0]),
                                            out, depth + 1);
        }
        if (c.kind == BcConst::Kind::GEP && !c.elems.empty()) {
            GlobalPtr base{};
            const uint32_t base_vid = static_cast<uint32_t>(c.elems[0]);
            if (!resolve_global_ptr_const(mod, values, dyn_ptrs, base_vid, &base, depth + 1)) {
                return false;
            }
            auto get_mod_i64 = [&](uint32_t ivid, int64_t* ov) -> bool {
                if (ivid >= values.size() || values[ivid].kind != BcModule::ValKind::Const) return false;
                const size_t ci = values[ivid].index;
                if (ci >= mod.constants.size()) return false;
                const BcConst& ic = mod.constants[ci];
                if (ic.kind == BcConst::Kind::Zero || ic.kind == BcConst::Kind::Undef) {
                    *ov = 0;
                    return true;
                }
                if (ic.kind == BcConst::Kind::Int) {
                    const uint32_t bw = scalar_bit_width(mod, ic.type_id);
                    *ov = sext_from_bits(ic.int_val, bw);
                    return true;
                }
                return false;
            };
            int64_t gep_off = 0;
            if (!compute_gep_const_offset(mod, values, c.gep_src_ty, base_vid,
                                          c.elems.size() > 1u ? &c.elems[1] : nullptr,
                                          c.elems.size() > 1u ? (c.elems.size() - 1u) : 0u,
                                          get_mod_i64, &gep_off)) {
                return false;
            }
            *out = GlobalPtr{base.gvid, base.off + gep_off};
            return true;
        }
    }
    return false;
}

void write_le_bytes(std::vector<uint8_t>& buf, int64_t off, uint32_t bw, uint64_t val) noexcept {
    if (off < 0) return;
    const size_t uoff = static_cast<size_t>(off);
    for (uint32_t b = 0; b < bw && uoff + b < buf.size(); ++b) {
        buf[uoff + b] = static_cast<uint8_t>((val >> (b * 8u)) & 0xffu);
    }
}

uint64_t read_le_bytes(const std::vector<uint8_t>& buf, int64_t off, uint32_t bw) noexcept {
    if (off < 0) return 0ull;
    const size_t uoff = static_cast<size_t>(off);
    uint64_t val = 0ull;
    for (uint32_t b = 0; b < bw && uoff + b < buf.size(); ++b) {
        val |= static_cast<uint64_t>(buf[uoff + b]) << (b * 8u);
    }
    return val;
}

void write_const_to_bytes(const BcModule& mod,
                          uint32_t val_id,
                          std::vector<uint8_t>& buf,
                          uint32_t base_off,
                          uint32_t ty_id,
                          int depth = 0) {
    if (depth > 16 || val_id >= mod.module_values.size()) return;
    const auto& vs = mod.module_values[val_id];
    if (vs.kind != BcModule::ValKind::Const || vs.index >= mod.constants.size()) return;
    const BcConst& c = mod.constants[vs.index];
    const uint32_t eff_ty = (c.type_id != 0u) ? c.type_id : ty_id;
    if (c.kind == BcConst::Kind::Zero || c.kind == BcConst::Kind::Undef) return;
    if (c.kind == BcConst::Kind::Int || c.kind == BcConst::Kind::Half16 ||
        c.kind == BcConst::Kind::Float32) {
        const uint32_t n = mod.flat_lanes(eff_ty);
        const uint32_t bw = scalar_byte_width(mod, eff_ty);
        for (uint32_t i = 0; i < n; ++i) {
            write_le_bytes(buf, static_cast<int64_t>(base_off + i * bw), bw, c.int_val);
        }
        return;
    }
    const TypeDesc* td = mod.get_type(eff_ty);
    if (c.kind == BcConst::Kind::Data && td) {
        const uint32_t el_ty = td->pointee_or_elem;
        const auto [es, ea] = type_size_align(mod, el_ty);
        const uint32_t al = std::max(1u, ea);
        const uint32_t stride = (td->kind == TypeDesc::Kind::Array) ? ((es + al - 1u) & ~(al - 1u))
                                                                    : std::max(1u, es);
        const uint32_t bw = scalar_byte_width(mod, el_ty);
        for (size_t i = 0; i < c.elems.size(); ++i) {
            write_le_bytes(buf, static_cast<int64_t>(base_off + i * stride), bw, c.elems[i]);
        }
        return;
    }
    if (c.kind == BcConst::Kind::Aggregate && td) {
        if (td->kind == TypeDesc::Kind::Struct) {
            for (size_t m = 0; m < c.elems.size() && m < td->members.size(); ++m) {
                const uint32_t m_off = struct_member_offset(mod, eff_ty, static_cast<uint32_t>(m));
                write_const_to_bytes(mod, static_cast<uint32_t>(c.elems[m]), buf, base_off + m_off,
                                     td->members[m], depth + 1);
            }
        } else {
            const uint32_t el_ty = td->pointee_or_elem;
            const auto [es, ea] = type_size_align(mod, el_ty);
            const uint32_t al = std::max(1u, ea);
            const uint32_t stride =
                (td->kind == TypeDesc::Kind::Array) ? ((es + al - 1u) & ~(al - 1u))
                                                    : std::max(1u, es);
            for (size_t i = 0; i < c.elems.size(); ++i) {
                write_const_to_bytes(mod, static_cast<uint32_t>(c.elems[i]), buf,
                                     base_off + static_cast<uint32_t>(i) * stride, el_ty,
                                     depth + 1);
            }
        }
    }
}

bool parse_function_block(BcModule& local_mod,
                          const BcFuncDecl& fn_decl,
                          const std::vector<BitstreamParser::Entry>& fn_entries,
                          std::vector<BcModule::ValSlot>& values,
                          std::vector<BcBasicBlock>& bbs,
                          uint32_t* out_ret_type_id,
                          size_t* out_num_args,
                          uint32_t* out_arg_base_val,
                          std::string* out_error) {
    const TypeDesc* fn_ty = local_mod.get_type(fn_decl.func_type_id);
    if (fn_ty && fn_ty->kind == TypeDesc::Kind::Pointer) {
        fn_ty = local_mod.get_type(fn_ty->pointee_or_elem);
    }
    if (!fn_ty || fn_ty->kind != TypeDesc::Kind::Function || fn_ty->members.empty()) {
        if (out_error) *out_error = "invalid function signature for " + fn_decl.name;
        return false;
    }
    *out_ret_type_id = fn_ty->members[0];
    *out_num_args = fn_ty->members.size() - 1u;
    *out_arg_base_val = static_cast<uint32_t>(values.size());
    for (size_t a = 0; a < *out_num_args; ++a) {
        values.push_back(BcModule::ValSlot{BcModule::ValKind::Const, UINT32_MAX, fn_ty->members[1u + a]});
    }

    bbs.assign(1, BcBasicBlock{0u, {}});
    size_t cur_bb = 0;
    size_t i = 0;
    while (i < fn_entries.size()) {
        const auto& e = fn_entries[i++];
        if (e.kind == BitstreamParser::EntryKind::EndBlock) break;
        if (e.kind == BitstreamParser::EntryKind::SubBlock) {
            if (e.id == 11u) { // CONSTANTS_BLOCK_ID
                parse_constants_records(fn_entries, &i, local_mod, values);
            } else {
                // Skip function-local metadata (debug/TBAA/loop attachments) and other subblocks:
                // AIR shader metadata (`!air.vertex`, `!air.fragment`, etc.) is module-scoped only,
                // so skipping function-local MD keeps `shared->md_items` strictly immutable & race-free.
                int depth = 1;
                while (i < fn_entries.size() && depth > 0) {
                    if (fn_entries[i].kind == BitstreamParser::EntryKind::SubBlock) ++depth;
                    else if (fn_entries[i].kind == BitstreamParser::EntryKind::EndBlock) --depth;
                    ++i;
                }
            }
            continue;
        }
        if (e.kind != BitstreamParser::EntryKind::Record) continue;
        if (e.id == 1u) { // FUNC_CODE_DECLAREBLOCKS
            const uint32_t nb = e.ops.empty() ? 1u : std::max<uint32_t>(1u, static_cast<uint32_t>(e.ops[0]));
            bbs.resize(nb);
            for (uint32_t bi = 0; bi < nb; ++bi) bbs[bi].id = bi;
            cur_bb = 0;
            continue;
        }
        if (cur_bb >= bbs.size()) break;

        const uint32_t next_val_id = static_cast<uint32_t>(values.size());
        auto rel_id = [&](uint64_t op) -> uint32_t {
            // LLVM bitcode encodes relative value IDs modulo 2^32:
            // backward refs have op <= next_val_id; forward refs wrap around 2^32 so
            // uint32_t(next_val_id - uint32_t(op)) recovers the true forward value ID (>= next_val_id).
            return static_cast<uint32_t>(next_val_id - static_cast<uint32_t>(op));
        };
        auto read_val_type = [&](size_t& p, uint32_t* out_vid, uint32_t* out_ty) -> bool {
            if (p >= e.ops.size()) return false;
            const uint32_t vid = rel_id(e.ops[p++]);
            *out_vid = vid;
            if (vid >= next_val_id) {
                // LLVM getValueTypePair emits an explicit type_id immediately after forward-ref value IDs.
                *out_ty = (p < e.ops.size()) ? static_cast<uint32_t>(e.ops[p++]) : 0u;
            } else {
                *out_ty = (vid < values.size()) ? values[vid].type_id : 0u;
            }
            return true;
        };
        auto is_terminated_after = [&]() {
            if (cur_bb + 1u < bbs.size()) ++cur_bb;
        };
        auto push_val_inst = [&](BcInst inst) {
            inst.val_id = next_val_id;
            values.push_back(BcModule::ValSlot{BcModule::ValKind::Const, UINT32_MAX, inst.type_id});
            bbs[cur_bb].insts.push_back(std::move(inst));
        };

        switch (e.id) {
        case 2: { // FUNC_CODE_INST_BINOP
            size_t p = 0;
            uint32_t op0_id = 0, op0_ty = 0;
            if (!read_val_type(p, &op0_id, &op0_ty) || p + 2u > e.ops.size()) break;
            BcInst inst{};
            inst.op = BcInst::Opcode::BinOp;
            inst.type_id = op0_ty;
            inst.ops.push_back(op0_id);
            inst.ops.push_back(rel_id(e.ops[p++]));
            inst.subop = static_cast<uint32_t>(e.ops[p++]);
            if (p < e.ops.size()) inst.fast_math = e.ops[p++] != 0u;
            push_val_inst(std::move(inst));
            break;
        }
        case 56: { // FUNC_CODE_INST_UNOP
            size_t p = 0;
            uint32_t op0_id = 0, op0_ty = 0;
            if (!read_val_type(p, &op0_id, &op0_ty) || p >= e.ops.size()) break;
            BcInst inst{};
            inst.op = BcInst::Opcode::UnOp;
            inst.type_id = op0_ty;
            inst.ops.push_back(op0_id);
            inst.subop = static_cast<uint32_t>(e.ops[p++]);
            if (p < e.ops.size()) inst.fast_math = e.ops[p++] != 0u;
            push_val_inst(std::move(inst));
            break;
        }
        case 3: { // FUNC_CODE_INST_CAST
            size_t p = 0;
            uint32_t op0_id = 0, src_ty = 0;
            if (!read_val_type(p, &op0_id, &src_ty) || p + 2u > e.ops.size()) break;
            BcInst inst{};
            inst.op = BcInst::Opcode::Cast;
            inst.ops.push_back(op0_id);
            inst.type_id = static_cast<uint32_t>(e.ops[p++]);
            inst.subop = static_cast<uint32_t>(e.ops[p++]);
            push_val_inst(std::move(inst));
            break;
        }
        case 43:
        case 4:
        case 30: { // GEP
            size_t p = 0;
            uint64_t gep_src_ty = 0u;
            if (e.id == 43u) {
                if (e.ops.size() < 3u) break;
                ++p; // inbounds flag
                gep_src_ty = e.ops[p++];
            }
            uint32_t ptr_id = 0, ptr_ty = 0;
            if (!read_val_type(p, &ptr_id, &ptr_ty)) break;
            BcInst inst{};
            inst.op = BcInst::Opcode::GEP;
            inst.type_id = ptr_ty;
            inst.ops.push_back(gep_src_ty);
            inst.ops.push_back(ptr_id);
            while (p < e.ops.size()) {
                uint32_t idx_id = 0, idx_ty = 0;
                if (!read_val_type(p, &idx_id, &idx_ty)) break;
                inst.ops.push_back(idx_id);
            }
            push_val_inst(std::move(inst));
            break;
        }
        case 19: { // ALLOCA
            BcInst inst{};
            inst.op = BcInst::Opcode::Alloca;
            inst.subop = 1u; // Real alloca (distinguished from atomic placeholder subop=0).
            uint32_t elem_ty = !e.ops.empty() ? static_cast<uint32_t>(e.ops[0]) : 0u;
            const bool explicit_type = (e.ops.size() >= 4u) && ((e.ops[3] & (1ull << 6u)) != 0ull);
            if (!explicit_type) {
                const TypeDesc* etd = local_mod.get_type(elem_ty);
                if (etd && etd->kind == TypeDesc::Kind::Pointer && !etd->opaque_ptr) {
                    elem_ty = etd->pointee_or_elem;
                }
            }
            inst.ops.push_back(elem_ty);
            uint32_t ptr_ty = 0u;
            for (size_t ti = 0; ti < local_mod.types.size(); ++ti) {
                const auto& td = local_mod.types[ti];
                if (td.kind == TypeDesc::Kind::Pointer && td.addrspace == 0u &&
                    td.pointee_or_elem == elem_ty) {
                    ptr_ty = static_cast<uint32_t>(ti);
                    break;
                }
            }
            if (ptr_ty == 0u) {
                for (size_t ti = 0; ti < local_mod.types.size(); ++ti) {
                    if (local_mod.types[ti].kind == TypeDesc::Kind::Pointer &&
                        local_mod.types[ti].addrspace == 0u) {
                        ptr_ty = static_cast<uint32_t>(ti);
                        break;
                    }
                }
            }
            if (ptr_ty == 0u) {
                for (size_t ti = 0; ti < local_mod.types.size(); ++ti) {
                    if (local_mod.types[ti].kind == TypeDesc::Kind::Pointer) {
                        ptr_ty = static_cast<uint32_t>(ti);
                        break;
                    }
                }
            }
            inst.type_id = ptr_ty;
            push_val_inst(std::move(inst));
            break;
        }
        case 41:
        case 20: { // LOAD
            size_t p = 0;
            uint32_t ptr_id = 0, ptr_ty = 0;
            if (!read_val_type(p, &ptr_id, &ptr_ty) || p >= e.ops.size()) break;
            BcInst inst{};
            inst.op = BcInst::Opcode::Load;
            inst.ops.push_back(ptr_id);
            inst.type_id = static_cast<uint32_t>(e.ops[p++]);
            push_val_inst(std::move(inst));
            break;
        }
        case 24:
        case 44: { // STORE
            size_t p = 0;
            uint32_t ptr_id = 0, ptr_ty = 0, val_id = 0, val_ty = 0;
            if (!read_val_type(p, &ptr_id, &ptr_ty) || !read_val_type(p, &val_id, &val_ty)) break;
            BcInst inst{};
            inst.op = BcInst::Opcode::Store;
            inst.type_id = val_ty;
            inst.ops.push_back(ptr_id);
            inst.ops.push_back(val_id);
            bbs[cur_bb].insts.push_back(std::move(inst));
            break;
        }
        case 58: { // FREEZE (LLVM bitcode FUNC_CODE_INST_FREEZE = 58; 57 = CALLBR)
            size_t p = 0;
            uint32_t op0 = 0, op0_ty = 0;
            if (!read_val_type(p, &op0, &op0_ty)) break;
            BcInst inst{};
            inst.op = BcInst::Opcode::Cast;
            inst.subop = 11u;
            inst.type_id = op0_ty;
            inst.ops.push_back(op0);
            push_val_inst(std::move(inst));
            break;
        }
        case 38:
        case 59:
        case 37:
        case 46: { // ATOMICRMW / CMPXCHG placeholder
            BcInst inst{};
            inst.op = BcInst::Opcode::Alloca;
            uint32_t ty = 0u;
            if (e.ops.size() >= 2u) {
                const uint32_t op1 = rel_id(e.ops[1]);
                if (op1 < values.size() && values[op1].type_id != 0u) ty = values[op1].type_id;
            }
            if (ty == 0u && !e.ops.empty()) {
                const uint32_t op0 = rel_id(e.ops[0]);
                if (op0 < values.size()) {
                    const TypeDesc* pt = local_mod.get_type(values[op0].type_id);
                    if (pt && pt->kind == TypeDesc::Kind::Pointer) ty = pt->pointee_or_elem;
                }
            }
            inst.type_id = ty;
            push_val_inst(std::move(inst));
            break;
        }
        case 6: { // EXTRACTELT
            size_t p = 0;
            uint32_t vec_id = 0, vec_ty = 0, idx_id = 0, idx_ty = 0;
            if (!read_val_type(p, &vec_id, &vec_ty) || !read_val_type(p, &idx_id, &idx_ty)) break;
            BcInst inst{};
            inst.op = BcInst::Opcode::ExtractElt;
            const TypeDesc* vt = local_mod.get_type(vec_ty);
            inst.type_id = vt ? vt->pointee_or_elem : 0u;
            inst.ops.push_back(vec_id);
            inst.ops.push_back(idx_id);
            push_val_inst(std::move(inst));
            break;
        }
        case 7: { // INSERTELT
            size_t p = 0;
            uint32_t vec_id = 0, vec_ty = 0, idx_id = 0, idx_ty = 0;
            if (!read_val_type(p, &vec_id, &vec_ty) || p >= e.ops.size()) break;
            const uint32_t elt_id = rel_id(e.ops[p++]);
            if (!read_val_type(p, &idx_id, &idx_ty)) break;
            BcInst inst{};
            inst.op = BcInst::Opcode::InsertElt;
            inst.type_id = vec_ty;
            inst.ops.push_back(vec_id);
            inst.ops.push_back(elt_id);
            inst.ops.push_back(idx_id);
            push_val_inst(std::move(inst));
            break;
        }
        case 8: { // SHUFFLEVEC
            size_t p = 0;
            uint32_t v0_id = 0, v0_ty = 0, mask_id = 0, mask_ty = 0;
            if (!read_val_type(p, &v0_id, &v0_ty) || p >= e.ops.size()) break;
            const uint32_t v1_id = rel_id(e.ops[p++]);
            if (!read_val_type(p, &mask_id, &mask_ty)) break;
            BcInst inst{};
            inst.op = BcInst::Opcode::ShuffleVec;
            const TypeDesc* mt = local_mod.get_type(mask_ty);
            const TypeDesc* v0t = local_mod.get_type(v0_ty);
            const uint32_t elem_ty = v0t ? v0t->pointee_or_elem : 0u;
            const uint32_t mlen = mt ? mt->num_elts : (v0t ? v0t->num_elts : 1u);
            uint32_t res_ty = v0_ty;
            for (size_t ti = 0; ti < local_mod.types.size(); ++ti) {
                const auto& td = local_mod.types[ti];
                if (td.kind == TypeDesc::Kind::Vector && td.num_elts == mlen &&
                    td.pointee_or_elem == elem_ty) {
                    res_ty = static_cast<uint32_t>(ti);
                    break;
                }
            }
            inst.type_id = res_ty;
            inst.ops.push_back(v0_id);
            inst.ops.push_back(v1_id);
            inst.ops.push_back(mask_id);
            push_val_inst(std::move(inst));
            break;
        }
        case 26: { // EXTRACTVAL
            size_t p = 0;
            uint32_t agg_id = 0, ty = 0;
            if (!read_val_type(p, &agg_id, &ty) || p >= e.ops.size()) break;
            BcInst inst{};
            inst.op = BcInst::Opcode::ExtractVal;
            inst.ops.push_back(agg_id);
            while (p < e.ops.size()) {
                const uint32_t m_idx = static_cast<uint32_t>(e.ops[p++]);
                inst.ops.push_back(m_idx);
                const TypeDesc* st = local_mod.get_type(ty);
                if (st && st->kind == TypeDesc::Kind::Struct && m_idx < st->members.size()) {
                    ty = st->members[m_idx];
                } else if (st && st->kind == TypeDesc::Kind::Array) {
                    ty = st->pointee_or_elem;
                }
            }
            inst.type_id = ty;
            push_val_inst(std::move(inst));
            break;
        }
        case 27: { // INSERTVAL
            size_t p = 0;
            uint32_t agg_id = 0, agg_ty = 0, val_id = 0, val_ty = 0;
            if (!read_val_type(p, &agg_id, &agg_ty) || !read_val_type(p, &val_id, &val_ty)) break;
            BcInst inst{};
            inst.op = BcInst::Opcode::InsertVal;
            inst.type_id = agg_ty;
            inst.ops.push_back(agg_id);
            inst.ops.push_back(val_id);
            while (p < e.ops.size()) inst.ops.push_back(e.ops[p++]);
            push_val_inst(std::move(inst));
            break;
        }
        case 9:
        case 28: { // CMP / CMP2
            size_t p = 0;
            uint32_t lhs_id = 0, lhs_ty = 0;
            if (!read_val_type(p, &lhs_id, &lhs_ty) || p + 2u > e.ops.size()) break;
            BcInst inst{};
            inst.op = BcInst::Opcode::Cmp;
            inst.ops.push_back(lhs_id);
            inst.ops.push_back(rel_id(e.ops[p++]));
            inst.pred = static_cast<uint32_t>(e.ops[p++]);
            if (p < e.ops.size() && inst.pred < 32u) {
                // LLVM CMP2 trailing FastMathFlags: bit 0 = UnsafeAlgebra (fast), bit 1 = NoNaNs (nnan).
                inst.fast_math = ((e.ops[p] & 0x3u) != 0u);
            }
            uint32_t i1_ty = UINT32_MAX;
            for (size_t ti = 0; ti < local_mod.types.size(); ++ti) {
                if (local_mod.types[ti].kind == TypeDesc::Kind::Integer &&
                    local_mod.types[ti].bit_width == 1u) {
                    i1_ty = static_cast<uint32_t>(ti);
                    break;
                }
            }
            if (i1_ty == UINT32_MAX) {
                TypeDesc td{};
                td.kind = TypeDesc::Kind::Integer;
                td.bit_width = 1u;
                i1_ty = static_cast<uint32_t>(local_mod.types.size());
                local_mod.types.push_back(td);
            }
            inst.type_id = i1_ty;
            const TypeDesc* ltd = local_mod.get_type(lhs_ty);
            if (ltd && ltd->kind == TypeDesc::Kind::Vector && ltd->num_elts > 0u) {
                const uint32_t n_elts = ltd->num_elts;
                uint32_t vec_i1_ty = UINT32_MAX;
                for (size_t ti = 0; ti < local_mod.types.size(); ++ti) {
                    const auto& t = local_mod.types[ti];
                    if (t.kind == TypeDesc::Kind::Vector && t.num_elts == n_elts) {
                        const TypeDesc* et = local_mod.get_type(t.pointee_or_elem);
                        if (et && et->kind == TypeDesc::Kind::Integer && et->bit_width == 1u) {
                            vec_i1_ty = static_cast<uint32_t>(ti);
                            break;
                        }
                    }
                }
                if (vec_i1_ty == UINT32_MAX) {
                    TypeDesc vtd{};
                    vtd.kind = TypeDesc::Kind::Vector;
                    vtd.num_elts = n_elts;
                    vtd.pointee_or_elem = i1_ty;
                    vec_i1_ty = static_cast<uint32_t>(local_mod.types.size());
                    local_mod.types.push_back(vtd);
                }
                inst.type_id = vec_i1_ty;
            }
            push_val_inst(std::move(inst));
            break;
        }
        case 5:
        case 29: { // SELECT / VSELECT
            size_t p = 0;
            uint32_t tv = 0, tv_ty = 0;
            if (!read_val_type(p, &tv, &tv_ty) || p + 2u > e.ops.size()) break;
            const uint32_t fv = rel_id(e.ops[p++]);
            uint32_t cond_id = 0, cond_ty = 0;
            if (e.id == 29u) {
                if (!read_val_type(p, &cond_id, &cond_ty)) break;
            } else {
                cond_id = rel_id(e.ops[p++]);
            }
            BcInst inst{};
            inst.op = BcInst::Opcode::Select;
            inst.type_id = tv_ty;
            inst.ops.push_back(tv);
            inst.ops.push_back(fv);
            inst.ops.push_back(cond_id);
            push_val_inst(std::move(inst));
            break;
        }
        case 10: { // RET
            BcInst inst{};
            inst.op = BcInst::Opcode::Ret;
            if (!e.ops.empty()) {
                size_t p = 0;
                uint32_t rv = 0, rv_ty = 0;
                if (read_val_type(p, &rv, &rv_ty)) inst.ops.push_back(rv);
            }
            bbs[cur_bb].insts.push_back(std::move(inst));
            is_terminated_after();
            break;
        }
        case 11: { // BR
            BcInst inst{};
            inst.op = BcInst::Opcode::Branch;
            if (e.ops.size() >= 3u) {
                inst.ops.push_back(e.ops[0]);
                inst.ops.push_back(e.ops[1]);
                inst.ops.push_back(rel_id(e.ops[2]));
            } else if (!e.ops.empty()) {
                inst.ops.push_back(e.ops[0]);
            }
            bbs[cur_bb].insts.push_back(std::move(inst));
            is_terminated_after();
            break;
        }
        case 12: { // SWITCH
            if (e.ops.size() >= 3u) {
                BcInst inst{};
                inst.op = BcInst::Opcode::Switch;
                inst.type_id = static_cast<uint32_t>(e.ops[0]);
                inst.ops.push_back(rel_id(e.ops[1]));
                inst.ops.push_back(e.ops[2]);
                for (size_t k = 3u; k + 1u < e.ops.size(); k += 2u) {
                    inst.ops.push_back(e.ops[k]);
                    inst.ops.push_back(e.ops[k + 1u]);
                }
                bbs[cur_bb].insts.push_back(std::move(inst));
            }
            is_terminated_after();
            break;
        }
        case 15: { // UNREACHABLE
            BcInst inst{};
            inst.op = BcInst::Opcode::Unreachable;
            bbs[cur_bb].insts.push_back(std::move(inst));
            is_terminated_after();
            break;
        }
        case 16: { // PHI
            if (e.ops.size() < 3) break;
            BcInst inst{};
            inst.op = BcInst::Opcode::Phi;
            inst.type_id = static_cast<uint32_t>(e.ops[0]);
            for (size_t k = 1; k + 1 < e.ops.size(); k += 2) {
                const int64_t signed_val = decode_signed_vbr_int(e.ops[k]);
                const int64_t raw_id = static_cast<int64_t>(next_val_id) - signed_val;
                const uint32_t abs_id = raw_id >= 0 ? static_cast<uint32_t>(raw_id) : 0u;
                inst.ops.push_back(abs_id);
                inst.ops.push_back(e.ops[k + 1]);
            }
            push_val_inst(std::move(inst));
            break;
        }
        case 34: { // CALL
            if (e.ops.size() < 3) break;
            size_t p = 0;
            (void)e.ops[p++];
            const uint64_t cc = e.ops[p++];
            const bool has_fmf = (cc & (1ull << 17u)) != 0ull;
            const bool has_fnty = (cc & (1ull << 15u)) != 0ull;
            if (has_fmf && p < e.ops.size()) ++p;
            uint32_t call_fnty = 0;
            if (has_fnty && p < e.ops.size()) call_fnty = static_cast<uint32_t>(e.ops[p++]);
            if (p >= e.ops.size()) break;
            uint32_t callee_id = 0u;
            if (!has_fnty) {
                if (!read_val_type(p, &callee_id, &call_fnty)) break;
            } else {
                callee_id = rel_id(e.ops[p++]);
            }
            uint32_t ret_ty = 0;
            const TypeDesc* cft = local_mod.get_type(call_fnty);
            if (cft && cft->kind == TypeDesc::Kind::Pointer) cft = local_mod.get_type(cft->pointee_or_elem);
            if (cft && cft->kind == TypeDesc::Kind::Function && !cft->members.empty()) {
                ret_ty = cft->members[0];
            }
            BcInst inst{};
            inst.op = BcInst::Opcode::Call;
            inst.type_id = ret_ty;
            inst.fast_math = has_fmf;
            inst.ops.push_back(callee_id);
            while (p < e.ops.size()) inst.ops.push_back(rel_id(e.ops[p++]));
            const TypeDesc* rtd = local_mod.get_type(ret_ty);
            if (rtd && rtd->kind == TypeDesc::Kind::Void) {
                bbs[cur_bb].insts.push_back(std::move(inst));
            } else {
                push_val_inst(std::move(inst));
            }
            break;
        }
        default:
            break;
        }
    }
    return true;
}

uint64_t eval_int_binop(uint32_t subop, uint64_t a, uint64_t b, uint32_t bw) noexcept {
    const uint64_t m = mask_for_bits(bw);
    a &= m;
    b &= m;
    switch (subop) {
    case 0: return (a + b) & m;
    case 1: return (a - b) & m;
    case 2: return (a * b) & m;
    case 3: return (b != 0ull) ? ((a / b) & m) : 0ull;
    case 4: {
        const int64_t sa = sext_from_bits(a, bw);
        const int64_t sb = sext_from_bits(b, bw);
        if (sb == 0) return 0ull;
        if (bw == 64u && sa == INT64_MIN && sb == -1) return static_cast<uint64_t>(sa);
        return static_cast<uint64_t>(sa / sb) & m;
    }
    case 5: return (b != 0ull) ? ((a % b) & m) : 0ull;
    case 6: {
        const int64_t sa = sext_from_bits(a, bw);
        const int64_t sb = sext_from_bits(b, bw);
        if (sb == 0) return 0ull;
        if (bw == 64u && sa == INT64_MIN && sb == -1) return 0ull;
        return static_cast<uint64_t>(sa % sb) & m;
    }
    case 7: return (b < bw) ? ((a << b) & m) : 0ull;
    case 8: return (b < bw) ? (a >> b) : 0ull;
    case 9: {
        const int64_t sa = sext_from_bits(a, bw);
        return (b < bw) ? (static_cast<uint64_t>(sa >> b) & m) : (sa < 0 ? m : 0ull);
    }
    case 10: return (a & b) & m;
    case 11: return (a | b) & m;
    case 12: return (a ^ b) & m;
    default: return 0ull;
    }
}

uint64_t eval_icmp(uint32_t pred, uint64_t raw_a, uint64_t raw_b, uint32_t bw) noexcept {
    const uint64_t m = mask_for_bits(bw);
    const uint64_t a = raw_a & m;
    const uint64_t b = raw_b & m;
    const int64_t sa = sext_from_bits(a, bw);
    const int64_t sb = sext_from_bits(b, bw);
    switch (pred) {
    case 0: return 0ull;
    case 15: return 1ull;
    case 32: return a == b ? 1ull : 0ull;
    case 33: return a != b ? 1ull : 0ull;
    case 34: return a > b ? 1ull : 0ull;
    case 35: return a >= b ? 1ull : 0ull;
    case 36: return a < b ? 1ull : 0ull;
    case 37: return a <= b ? 1ull : 0ull;
    case 38: return sa > sb ? 1ull : 0ull;
    case 39: return sa >= sb ? 1ull : 0ull;
    case 40: return sa < sb ? 1ull : 0ull;
    case 41: return sa <= sb ? 1ull : 0ull;
    default: return 0ull;
    }
}

std::unordered_map<uint32_t, std::vector<uint8_t>> build_initial_global_mem(const BcModule& mod) {
    std::unordered_map<uint32_t, std::vector<uint8_t>> global_mem;
    // Allocate & populate initial bytes for all globals up to 256 KiB.
    // Skip mutable addrspace(3) threadgroup shared-memory globals so loads aren't folded to 0.
    for (const auto& g : mod.globals) {
        if (global_addrspace(mod, g) == 3u) continue;
        const uint32_t vty = global_pointee_type(mod, g);
        const auto [sz, al] = type_size_align(mod, vty);
        (void)al;
        if (sz == 0u || sz > 262144u) continue;
        std::vector<uint8_t> buf(sz, 0u);
        if (g.init_id > 0u) {
            write_const_to_bytes(mod, g.init_id - 1u, buf, 0u, vty);
        }
        global_mem[g.value_id] = std::move(buf);
    }
    return global_mem;
}

StaticGlobalState evaluate_static_initializers(
    const BcModule& mod,
    const std::vector<std::vector<BitstreamParser::Entry>>& function_bodies,
    const BitcodeAirOptions& opts,
    const std::unordered_map<uint32_t, std::vector<uint8_t>>* prebuilt_global_mem = nullptr) {
    StaticGlobalState state{};

    // 1. Reuse pre-decoded initial global bytes when available, else populate fresh.
    if (prebuilt_global_mem) {
        state.global_mem = *prebuilt_global_mem;
    } else {
        state.global_mem = build_initial_global_mem(mod);
    }

    // 2. Apply opts.function_constants via !air.function_constants metadata and .MTL_FC_INIT_<idx>_ names.
    auto apply_override = [&](uint32_t gvid, const FunctionConstantOverride* ov) {
        state.fc_defined[gvid] = (ov != nullptr);
        if (ov && !ov->bytes.empty()) {
            auto git = state.global_mem.find(gvid);
            if (git != state.global_mem.end()) {
                const size_t n = std::min(git->second.size(), ov->bytes.size());
                std::memcpy(git->second.data(), ov->bytes.data(), n);
            }
        }
    };

    const std::unordered_map<uint32_t, GlobalPtr> empty_ptrs{};
    if (auto it = mod.named_md.find("air.function_constants"); it != mod.named_md.end()) {
        for (uint32_t entry_idx : it->second) {
            if (entry_idx >= mod.md_items.size()) continue;
            const auto ops = decode_air_node_ops(mod, mod.md_items[entry_idx]);
            if (ops.size() < 4u) continue;
            const auto& g_ref = mod.md_items[ops[0]];
            if (g_ref.kind != MdItem::Kind::Value) continue;
            GlobalPtr gp{};
            if (!resolve_global_ptr_const(mod, mod.module_values, empty_ptrs, g_ref.val_id, &gp)) {
                continue;
            }
            std::string fc_name;
            if (ops[2] < mod.md_items.size() && mod.md_items[ops[2]].kind == MdItem::Kind::String) {
                fc_name = mod.md_items[ops[2]].str;
            }
            const OptU32 fc_idx = md_item_u32(mod, ops[3]);
            const FunctionConstantOverride* matched = nullptr;
            for (const auto& ov : opts.function_constants) {
                if (ov.by_index) {
                    if (fc_idx.has && ov.index == fc_idx.val) {
                        matched = &ov;
                        break;
                    }
                } else {
                    if (!fc_name.empty() && ov.name == fc_name) {
                        matched = &ov;
                        break;
                    }
                }
            }
            if (!matched && ops.size() >= 5u) {
                const OptU32 req = md_item_u32(mod, ops[4]);
                if (req.has && req.val != 0u) {
                    state.has_unprovided_required_fc = true;
                }
            }
            apply_override(gp.gvid, matched);
        }
    }

    for (const auto& g : mod.globals) {
        if (state.fc_defined.count(g.value_id)) continue;
        const size_t pos = g.name.find(".MTL_FC_INIT_");
        if (pos == std::string::npos) continue;
        const size_t num_start = pos + 13u;
        size_t num_end = num_start;
        while (num_end < g.name.size() && g.name[num_end] >= '0' && g.name[num_end] <= '9') ++num_end;
        if (num_end == num_start) continue;
        const uint32_t fc_idx = static_cast<uint32_t>(std::strtoul(
            g.name.substr(num_start, num_end - num_start).c_str(), nullptr, 10));
        const FunctionConstantOverride* matched = nullptr;
        for (const auto& ov : opts.function_constants) {
            if (ov.by_index && ov.index == fc_idx) {
                matched = &ov;
                break;
            }
        }
        apply_override(g.value_id, matched);
    }

    // 3. Execute @_GLOBAL__sub_I_* constructors into state.global_mem.
    struct EvalVal {
        bool is_ptr = false;
        GlobalPtr ptr{};
        std::vector<uint64_t> lanes;
        uint32_t bit_width = 32u;
    };

    size_t body_idx = 0u;
    for (const auto& fn_decl : mod.functions) {
        if (fn_decl.is_proto) continue;
        if (body_idx >= function_bodies.size()) break;
        const auto& body = function_bodies[body_idx++];
        if (fn_decl.name.rfind("_GLOBAL__sub_I_", 0) != 0) continue;

        BcModule local_mod = mod;
        std::vector<BcModule::ValSlot> values = local_mod.module_values;
        std::vector<BcBasicBlock> bbs;
        uint32_t ret_ty = 0, arg_base = 0;
        size_t num_args = 0;
        if (!parse_function_block(local_mod, fn_decl, body, values, bbs, &ret_ty, &num_args,
                                  &arg_base, nullptr) ||
            bbs.empty()) {
            continue;
        }

        std::unordered_map<uint32_t, EvalVal> eval_env;
        std::function<bool(uint32_t, EvalVal*)> resolve_val = [&](uint32_t vid, EvalVal* out) -> bool {
            if (auto it = eval_env.find(vid); it != eval_env.end()) {
                *out = it->second;
                return true;
            }
            if (vid >= values.size()) return false;
            const auto& vs = values[vid];
            if (vs.kind == BcModule::ValKind::Global) {
                *out = EvalVal{true, GlobalPtr{vid, 0}, {}, 64u};
                return true;
            }
            if (vs.kind == BcModule::ValKind::Const && vs.index < local_mod.constants.size()) {
                const BcConst& c = local_mod.constants[vs.index];
                const uint32_t bw = scalar_bit_width(local_mod, c.type_id);
                const uint32_t n = local_mod.flat_lanes(c.type_id);
                if (c.kind == BcConst::Kind::CeCast && !c.elems.empty()) {
                    EvalVal src{};
                    if (!resolve_val(static_cast<uint32_t>(c.elems[0]), &src)) return false;
                    *out = src;
                    return true;
                }
                if (c.kind == BcConst::Kind::GEP && !c.elems.empty()) {
                    std::unordered_map<uint32_t, GlobalPtr> tmp_ptrs;
                    GlobalPtr gp{};
                    if (resolve_global_ptr_const(local_mod, values, tmp_ptrs, vid, &gp)) {
                        *out = EvalVal{true, gp, {}, 64u};
                        return true;
                    }
                    return false;
                }
                EvalVal res{};
                res.bit_width = bw;
                if (c.kind == BcConst::Kind::Zero || c.kind == BcConst::Kind::Undef) {
                    res.lanes.assign(n, 0ull);
                } else if (c.kind == BcConst::Kind::Int || c.kind == BcConst::Kind::Half16 ||
                           c.kind == BcConst::Kind::Float32) {
                    res.lanes.assign(n, c.int_val & mask_for_bits(bw));
                } else if (c.kind == BcConst::Kind::Data) {
                    for (uint64_t ev : c.elems) res.lanes.push_back(ev & mask_for_bits(bw));
                } else if (c.kind == BcConst::Kind::Aggregate) {
                    for (uint64_t ev : c.elems) {
                        EvalVal sub{};
                        if (resolve_val(static_cast<uint32_t>(ev), &sub)) {
                            res.lanes.insert(res.lanes.end(), sub.lanes.begin(), sub.lanes.end());
                        }
                    }
                }
                *out = std::move(res);
                return true;
            }
            return false;
        };

        auto get_i64 = [&](uint32_t vid, int64_t* ov) -> bool {
            EvalVal v{};
            if (!resolve_val(vid, &v) || v.is_ptr || v.lanes.empty()) return false;
            *ov = sext_from_bits(v.lanes[0], v.bit_width);
            return true;
        };

        std::unordered_map<uint32_t, size_t> bb_idx_by_id;
        for (size_t b = 0; b < bbs.size(); ++b) bb_idx_by_id[bbs[b].id] = b;

        uint32_t cur_bb_id = bbs[0].id;
        uint32_t prev_bb_id = UINT32_MAX;
        bool done = false;
        for (uint32_t steps = 0; !done && steps < 32768u; ++steps) {
            auto bit = bb_idx_by_id.find(cur_bb_id);
            if (bit == bb_idx_by_id.end()) break;
            const BcBasicBlock& bb = bbs[bit->second];
            bool jumped = false;

            for (const BcInst& bi : bb.insts) {
                switch (bi.op) {
                case BcInst::Opcode::Phi: {
                    EvalVal chosen{};
                    chosen.bit_width = scalar_bit_width(local_mod, bi.type_id);
                    chosen.lanes.assign(std::max(1u, local_mod.flat_lanes(bi.type_id)), 0ull);
                    for (size_t k = 0; k + 1 < bi.ops.size(); k += 2) {
                        if (static_cast<uint32_t>(bi.ops[k + 1]) == prev_bb_id) {
                            (void)resolve_val(static_cast<uint32_t>(bi.ops[k]), &chosen);
                            break;
                        }
                    }
                    eval_env[bi.val_id] = std::move(chosen);
                    break;
                }
                case BcInst::Opcode::GEP: {
                    if (bi.ops.size() < 2u) break;
                    EvalVal base{};
                    if (!resolve_val(static_cast<uint32_t>(bi.ops[1]), &base) || !base.is_ptr) break;
                    int64_t goff = 0;
                    if (compute_gep_const_offset(local_mod, values, static_cast<uint32_t>(bi.ops[0]),
                                                 static_cast<uint32_t>(bi.ops[1]),
                                                 bi.ops.size() > 2u ? &bi.ops[2] : nullptr,
                                                 bi.ops.size() > 2u ? (bi.ops.size() - 2u) : 0u,
                                                 get_i64, &goff)) {
                        eval_env[bi.val_id] = EvalVal{true, GlobalPtr{base.ptr.gvid, base.ptr.off + goff}, {}, 64u};
                    }
                    break;
                }
                case BcInst::Opcode::Load: {
                    if (bi.ops.empty()) break;
                    EvalVal pv{};
                    if (!resolve_val(static_cast<uint32_t>(bi.ops[0]), &pv) || !pv.is_ptr) break;
                    auto git = state.global_mem.find(pv.ptr.gvid);
                    if (git == state.global_mem.end()) break;
                    std::vector<FlatLaneLayout> layout;
                    collect_flat_lane_offsets(local_mod, bi.type_id, 0u, layout);
                    EvalVal out{};
                    out.bit_width = scalar_bit_width(local_mod, bi.type_id);
                    for (const auto& l : layout) {
                        const uint32_t lbw = scalar_bit_width(local_mod, l.llvm_type_id);
                        const uint64_t raw = read_le_bytes(git->second, pv.ptr.off + l.off_bytes, l.byte_width);
                        out.lanes.push_back(raw & mask_for_bits(lbw));
                    }
                    eval_env[bi.val_id] = std::move(out);
                    break;
                }
                case BcInst::Opcode::Store: {
                    if (bi.ops.size() < 2u) break;
                    EvalVal pv{}, vv{};
                    if (!resolve_val(static_cast<uint32_t>(bi.ops[0]), &pv) || !pv.is_ptr) break;
                    if (!resolve_val(static_cast<uint32_t>(bi.ops[1]), &vv) || vv.is_ptr) break;
                    auto git = state.global_mem.find(pv.ptr.gvid);
                    if (git == state.global_mem.end()) break;
                    std::vector<FlatLaneLayout> layout;
                    collect_flat_lane_offsets(local_mod, bi.type_id, 0u, layout);
                    for (size_t l = 0; l < layout.size() && l < vv.lanes.size(); ++l) {
                        write_le_bytes(git->second, pv.ptr.off + layout[l].off_bytes, layout[l].byte_width,
                                       vv.lanes[l]);
                    }
                    break;
                }
                case BcInst::Opcode::BinOp: {
                    if (bi.ops.size() < 2u) break;
                    EvalVal a{}, b{};
                    if (!resolve_val(static_cast<uint32_t>(bi.ops[0]), &a) ||
                        !resolve_val(static_cast<uint32_t>(bi.ops[1]), &b)) {
                        break;
                    }
                    EvalVal out{};
                    out.bit_width = scalar_bit_width(local_mod, bi.type_id);
                    const size_t n = std::min(a.lanes.size(), b.lanes.size());
                    for (size_t k = 0; k < n; ++k) {
                        out.lanes.push_back(eval_int_binop(bi.subop, a.lanes[k], b.lanes[k], out.bit_width));
                    }
                    eval_env[bi.val_id] = std::move(out);
                    break;
                }
                case BcInst::Opcode::Cast: {
                    if (bi.ops.empty()) break;
                    EvalVal s{};
                    if (!resolve_val(static_cast<uint32_t>(bi.ops[0]), &s)) break;
                    if (s.is_ptr && bi.subop == 11u) {
                        eval_env[bi.val_id] = s;
                        break;
                    }
                    EvalVal out{};
                    out.bit_width = scalar_bit_width(local_mod, bi.type_id);
                    const uint64_t dm = mask_for_bits(out.bit_width);
                    for (uint64_t v : s.lanes) {
                        if (bi.subop == 2u) {
                            out.lanes.push_back(static_cast<uint64_t>(sext_from_bits(v, s.bit_width)) & dm);
                        } else {
                            out.lanes.push_back((v & mask_for_bits(s.bit_width)) & dm);
                        }
                    }
                    eval_env[bi.val_id] = std::move(out);
                    break;
                }
                case BcInst::Opcode::Cmp: {
                    if (bi.ops.size() < 2u) break;
                    EvalVal a{}, b{};
                    if (!resolve_val(static_cast<uint32_t>(bi.ops[0]), &a) ||
                        !resolve_val(static_cast<uint32_t>(bi.ops[1]), &b)) {
                        break;
                    }
                    EvalVal out{};
                    out.bit_width = 1u;
                    const size_t n = std::min(a.lanes.size(), b.lanes.size());
                    for (size_t k = 0; k < n; ++k) {
                        out.lanes.push_back(eval_icmp(bi.pred, a.lanes[k], b.lanes[k], a.bit_width));
                    }
                    eval_env[bi.val_id] = std::move(out);
                    break;
                }
                case BcInst::Opcode::Select: {
                    if (bi.ops.size() < 3u) break;
                    EvalVal tv{}, fv{}, cv{};
                    if (!resolve_val(static_cast<uint32_t>(bi.ops[2]), &cv) || cv.lanes.empty()) break;
                    const bool take_t = (cv.lanes[0] != 0ull);
                    (void)resolve_val(static_cast<uint32_t>(bi.ops[0]), &tv);
                    (void)resolve_val(static_cast<uint32_t>(bi.ops[1]), &fv);
                    if (tv.is_ptr || fv.is_ptr) {
                        eval_env[bi.val_id] = take_t ? tv : fv;
                    } else {
                        EvalVal out{};
                        out.bit_width = scalar_bit_width(local_mod, bi.type_id);
                        const size_t n = std::max(tv.lanes.size(), fv.lanes.size());
                        for (size_t k = 0; k < n; ++k) {
                            const bool c = ((k < cv.lanes.size() ? cv.lanes[k] : cv.lanes[0]) != 0ull);
                            const uint64_t t_lane = (k < tv.lanes.size()) ? tv.lanes[k] : 0ull;
                            const uint64_t f_lane = (k < fv.lanes.size()) ? fv.lanes[k] : 0ull;
                            out.lanes.push_back((c ? t_lane : f_lane) & mask_for_bits(out.bit_width));
                        }
                        eval_env[bi.val_id] = std::move(out);
                    }
                    break;
                }
                case BcInst::Opcode::ExtractElt: {
                    if (bi.ops.size() < 2u) break;
                    EvalVal vv{};
                    int64_t idx = 0;
                    if (!resolve_val(static_cast<uint32_t>(bi.ops[0]), &vv) ||
                        !get_i64(static_cast<uint32_t>(bi.ops[1]), &idx)) {
                        break;
                    }
                    EvalVal out{};
                    out.bit_width = scalar_bit_width(local_mod, bi.type_id);
                    if (idx >= 0 && static_cast<size_t>(idx) < vv.lanes.size()) {
                        out.lanes.push_back(vv.lanes[static_cast<size_t>(idx)]);
                    }
                    eval_env[bi.val_id] = std::move(out);
                    break;
                }
                case BcInst::Opcode::InsertElt: {
                    if (bi.ops.size() < 3u) break;
                    EvalVal vv{}, ev{};
                    int64_t idx = 0;
                    (void)resolve_val(static_cast<uint32_t>(bi.ops[0]), &vv);
                    if (!resolve_val(static_cast<uint32_t>(bi.ops[1]), &ev) || ev.lanes.empty() ||
                        !get_i64(static_cast<uint32_t>(bi.ops[2]), &idx)) {
                        break;
                    }
                    const uint32_t n = local_mod.flat_lanes(bi.type_id);
                    if (vv.lanes.size() < n) vv.lanes.resize(n, 0ull);
                    vv.bit_width = ev.bit_width;
                    if (idx >= 0 && static_cast<size_t>(idx) < vv.lanes.size()) {
                        vv.lanes[static_cast<size_t>(idx)] = ev.lanes[0];
                    }
                    eval_env[bi.val_id] = std::move(vv);
                    break;
                }
                case BcInst::Opcode::Call: {
                    if (bi.ops.empty()) break;
                    const uint32_t callee_vid = static_cast<uint32_t>(bi.ops[0]);
                    std::string cname;
                    if (callee_vid < values.size() &&
                        values[callee_vid].kind == BcModule::ValKind::Function &&
                        values[callee_vid].index < local_mod.functions.size()) {
                        cname = local_mod.functions[values[callee_vid].index].name;
                    }
                    if (cname.rfind("air.is_function_constant_defined", 0) == 0 && bi.ops.size() >= 2u) {
                        EvalVal pv{};
                        bool def = false;
                        if (resolve_val(static_cast<uint32_t>(bi.ops[1]), &pv) && pv.is_ptr) {
                            auto fit = state.fc_defined.find(pv.ptr.gvid);
                            if (fit != state.fc_defined.end()) def = fit->second;
                        }
                        eval_env[bi.val_id] = EvalVal{false, {}, {def ? 1ull : 0ull}, 1u};
                    } else if (cname.rfind("air.normalize_function_constant_predicate", 0) == 0 &&
                               bi.ops.size() >= 2u) {
                        EvalVal av{};
                        uint64_t norm = 0ull;
                        if (resolve_val(static_cast<uint32_t>(bi.ops[1]), &av) && !av.lanes.empty()) {
                            norm = (av.lanes[0] != 0ull) ? 1ull : 0ull;
                        }
                        eval_env[bi.val_id] =
                            EvalVal{false, {}, {norm}, scalar_bit_width(local_mod, bi.type_id)};
                    }
                    break;
                }
                case BcInst::Opcode::Branch: {
                    prev_bb_id = cur_bb_id;
                    if (bi.ops.size() >= 3u) {
                        EvalVal cv{};
                        bool cond_t = false;
                        if (resolve_val(static_cast<uint32_t>(bi.ops[2]), &cv) && !cv.lanes.empty()) {
                            cond_t = (cv.lanes[0] != 0ull);
                        }
                        cur_bb_id = static_cast<uint32_t>(cond_t ? bi.ops[0] : bi.ops[1]);
                    } else if (!bi.ops.empty()) {
                        cur_bb_id = static_cast<uint32_t>(bi.ops[0]);
                    }
                    jumped = true;
                    break;
                }
                case BcInst::Opcode::Switch: {
                    if (bi.ops.size() < 2u) break;
                    EvalVal cv{};
                    const uint32_t sw_bw = scalar_bit_width(local_mod, bi.type_id);
                    const uint64_t val =
                        (resolve_val(static_cast<uint32_t>(bi.ops[0]), &cv) && !cv.lanes.empty())
                            ? (cv.lanes[0] & mask_for_bits(sw_bw))
                            : 0ull;
                    uint32_t target = static_cast<uint32_t>(bi.ops[1]);
                    for (size_t k = 2u; k + 1u < bi.ops.size(); k += 2u) {
                        int64_t kv = 0;
                        if (get_i64(static_cast<uint32_t>(bi.ops[k]), &kv) &&
                            (static_cast<uint64_t>(kv) & mask_for_bits(sw_bw)) == val) {
                            target = static_cast<uint32_t>(bi.ops[k + 1u]);
                            break;
                        }
                    }
                    prev_bb_id = cur_bb_id;
                    cur_bb_id = target;
                    jumped = true;
                    break;
                }
                case BcInst::Opcode::Ret:
                case BcInst::Opcode::Unreachable:
                    done = true;
                    break;
                default:
                    break;
                }
                if (done || jumped) break;
            }
            if (!jumped && !done) break;
        }
    }
    return state;
}

using DefinedFuncMap =
    std::unordered_map<std::string,
                       std::pair<const BcFuncDecl*, const std::vector<BitstreamParser::Entry>*>>;

struct ParsedAirModule {
    std::vector<uint8_t> owned_bc;
    BcModule mod;
    std::vector<std::vector<BitstreamParser::Entry>> function_bodies;
    DefinedFuncMap defined_funcs;
    std::unordered_map<uint32_t, std::vector<uint8_t>> base_global_mem;
    mutable std::once_flag default_globals_once;
    mutable StaticGlobalState default_static_globals;

    [[nodiscard]] const StaticGlobalState& get_default_static_globals() const {
        std::call_once(default_globals_once, [&]() {
            BitcodeAirOptions empty_opts{};
            default_static_globals = evaluate_static_initializers(
                mod, function_bodies, empty_opts, &base_global_mem);
        });
        return default_static_globals;
    }
};

struct ParsedCacheKey {
    uint64_t h1 = 0;
    uint64_t h2 = 0;
    size_t size = 0;
    bool operator==(const ParsedCacheKey& o) const noexcept {
        return h1 == o.h1 && h2 == o.h2 && size == o.size;
    }
};

struct ParsedCacheKeyHash {
    size_t operator()(const ParsedCacheKey& k) const noexcept {
        return static_cast<size_t>(k.h1 ^ (k.h2 * 0x9e3779b97f4a7c15ull) ^ k.size);
    }
};

std::shared_ptr<const ParsedAirModule> get_or_parse_air_module(const uint8_t* data,
                                                               size_t size,
                                                               std::string* out_error) {
    if (!data || size < 4u) {
        if (out_error) *out_error = "null AIR bitcode input";
        return nullptr;
    }
    const uint8_t* bc_ptr = data;
    size_t bc_size = size;
    if (size >= 20u && read_le32(data) == 0x0b17c0deu) {
        const uint32_t off = read_le32(data + 8u);
        const uint32_t sz = read_le32(data + 12u);
        if (off > size || sz > size - off) {
            if (out_error) *out_error = "invalid Darwin bitcode wrapper bounds";
            return nullptr;
        }
        bc_ptr = data + off;
        bc_size = sz;
    }

    auto compute_bc_key = [](const uint8_t* ptr, size_t sz) noexcept -> ParsedCacheKey {
        uint64_t h1 = 14695981039346656037ull;
        uint64_t h2 = 0x517cc1b727220a95ull ^ static_cast<uint64_t>(sz);
        size_t i = 0u;
        for (; i + 8u <= sz; i += 8u) {
            uint64_t w = 0u;
            std::memcpy(&w, ptr + i, 8u);
            h1 = (h1 ^ w) * 1099511628211ull;
            h2 = ((h2 << 13u) | (h2 >> 51u)) ^ (w * 0xbf58476d1ce4e5b9ull);
        }
        for (; i < sz; ++i) {
            h1 = (h1 ^ ptr[i]) * 1099511628211ull;
            h2 = ((h2 << 7u) | (h2 >> 57u)) ^ static_cast<uint64_t>(ptr[i]);
        }
        return ParsedCacheKey{h1, h2, sz};
    };

    struct ParsedCacheEntry {
        std::shared_ptr<const ParsedAirModule> mod;
        std::list<ParsedCacheKey>::iterator lru_it;
    };
    static std::mutex g_parsed_cache_mu;
    static std::unordered_map<ParsedCacheKey, ParsedCacheEntry, ParsedCacheKeyHash> g_parsed_cache;
    static std::list<ParsedCacheKey> g_parsed_cache_lru;

    const ParsedCacheKey cache_key = compute_bc_key(bc_ptr, bc_size);
    {
        std::lock_guard<std::mutex> lock(g_parsed_cache_mu);
        if (auto it = g_parsed_cache.find(cache_key); it != g_parsed_cache.end()) {
            g_parsed_cache_lru.splice(g_parsed_cache_lru.end(), g_parsed_cache_lru,
                                      it->second.lru_it);
            return it->second.mod;
        }
    }

    auto built = std::make_shared<ParsedAirModule>();
    built->owned_bc.assign(bc_ptr, bc_ptr + bc_size);

    BitstreamParser p1(built->owned_bc.data(), built->owned_bc.size());
    if (!p1.valid()) {
        if (out_error) *out_error = "invalid LLVM bitcode magic";
        return nullptr;
    }
    p1.enter_root_context();

    BcModule& mod = built->mod;
    auto& function_bodies = built->function_bodies;
    std::vector<BitstreamParser::Entry> all_entries;
    all_entries.reserve(bc_size / 8u);

    BitstreamParser::Entry e{};
    int depth = 0;
    while (p1.read_next(&e)) {
        if (e.kind == BitstreamParser::EntryKind::SubBlock) {
            ++depth;
            if (depth == 1 && e.id == 23u) { // STRTAB_BLOCK_ID
                BitstreamParser::Entry se{};
                while (p1.read_next(&se)) {
                    if (se.kind == BitstreamParser::EntryKind::EndBlock) {
                        --depth;
                        break;
                    }
                    if (se.kind == BitstreamParser::EntryKind::Record && se.id == 1u && se.blob) {
                        mod.strtab.assign(reinterpret_cast<const char*>(se.blob), se.blob_len);
                    }
                }
                continue;
            }
            if (depth == 1 && e.id != 8u) {
                p1.skip_current_subblock();
                --depth;
                continue;
            }
            all_entries.push_back(std::move(e));
        } else if (e.kind == BitstreamParser::EntryKind::EndBlock) {
            if (depth > 0) --depth;
            all_entries.push_back(std::move(e));
        } else {
            all_entries.push_back(std::move(e));
        }
    }

    const bool use_strtab = !mod.strtab.empty();
    size_t idx = 0;
    while (idx < all_entries.size()) {
        const auto& me = all_entries[idx++];
        if (me.kind == BitstreamParser::EntryKind::SubBlock) {
            if (me.id == 8u) continue;
            if (me.id == 17u) {
                std::string struct_name;
                while (idx < all_entries.size()) {
                    const auto& te = all_entries[idx++];
                    if (te.kind == BitstreamParser::EntryKind::EndBlock) break;
                    if (te.kind != BitstreamParser::EntryKind::Record) continue;
                    if (te.id == 1u && !te.ops.empty()) {
                        mod.types.reserve(static_cast<size_t>(te.ops[0]));
                        continue;
                    }
                    if (te.id == 19u) {
                        struct_name = ops_to_string(te.ops);
                        continue;
                    }
                    TypeDesc td{};
                    switch (te.id) {
                    case 2: td.kind = TypeDesc::Kind::Void; break;
                    case 3: td.kind = TypeDesc::Kind::Float; td.bit_width = 32; break;
                    case 4: td.kind = TypeDesc::Kind::Double; td.bit_width = 64; break;
                    case 7:
                        td.kind = TypeDesc::Kind::Integer;
                        td.bit_width = te.ops.empty() ? 32u : static_cast<uint32_t>(te.ops[0]);
                        break;
                    case 8:
                        td.kind = TypeDesc::Kind::Pointer;
                        td.pointee_or_elem = te.ops.size() > 0 ? static_cast<uint32_t>(te.ops[0]) : 0u;
                        td.addrspace = te.ops.size() > 1 ? static_cast<uint32_t>(te.ops[1]) : 0u;
                        break;
                    case 10: td.kind = TypeDesc::Kind::Half; td.bit_width = 16; break;
                    case 23: td.kind = TypeDesc::Kind::BFloat; td.bit_width = 16; break;
                    case 11:
                        td.kind = TypeDesc::Kind::Array;
                        td.num_elts = te.ops.size() > 0 ? static_cast<uint32_t>(te.ops[0]) : 0u;
                        td.pointee_or_elem = te.ops.size() > 1 ? static_cast<uint32_t>(te.ops[1]) : 0u;
                        break;
                    case 12:
                        td.kind = TypeDesc::Kind::Vector;
                        td.num_elts = te.ops.size() > 0 ? static_cast<uint32_t>(te.ops[0]) : 0u;
                        td.pointee_or_elem = te.ops.size() > 1 ? static_cast<uint32_t>(te.ops[1]) : 0u;
                        break;
                    case 16: td.kind = TypeDesc::Kind::Metadata; break;
                    case 18:
                    case 20:
                        td.kind = TypeDesc::Kind::Struct;
                        td.packed = !te.ops.empty() && te.ops[0] != 0u;
                        td.struct_name = (te.id == 20u) ? struct_name : std::string();
                        struct_name.clear();
                        for (size_t k = 1u; k < te.ops.size(); ++k) {
                            td.members.push_back(static_cast<uint32_t>(te.ops[k]));
                        }
                        break;
                    case 21:
                        td.kind = TypeDesc::Kind::Function;
                        for (size_t k = 1u; k < te.ops.size(); ++k) {
                            td.members.push_back(static_cast<uint32_t>(te.ops[k]));
                        }
                        break;
                    case 25:
                        td.kind = TypeDesc::Kind::Pointer;
                        td.opaque_ptr = true;
                        td.addrspace = te.ops.empty() ? 0u : static_cast<uint32_t>(te.ops[0]);
                        break;
                    default: break;
                    }
                    mod.types.push_back(std::move(td));
                }
            } else if (me.id == 11u) {
                parse_constants_records(all_entries, &idx, mod, mod.module_values);
            } else if (me.id == 15u) {
                parse_metadata_records(all_entries, &idx, mod);
            } else if (me.id == 14u) {
                while (idx < all_entries.size()) {
                    const auto& ve = all_entries[idx++];
                    if (ve.kind == BitstreamParser::EntryKind::EndBlock) break;
                    if (ve.kind == BitstreamParser::EntryKind::Record && ve.id == 1u && ve.ops.size() >= 2) {
                        const uint32_t vid = static_cast<uint32_t>(ve.ops[0]);
                        const std::string name = ops_to_string(ve.ops, 1u);
                        if (vid < mod.module_values.size()) {
                            const auto& slot = mod.module_values[vid];
                            if (slot.kind == BcModule::ValKind::Function && mod.functions[slot.index].name.empty()) {
                                mod.functions[slot.index].name = name;
                            } else if (slot.kind == BcModule::ValKind::Global && mod.globals[slot.index].name.empty()) {
                                mod.globals[slot.index].name = name;
                            }
                        }
                    }
                }
            } else if (me.id == 12u) {
                std::vector<BitstreamParser::Entry> body;
                int fdepth = 1;
                while (idx < all_entries.size() && fdepth > 0) {
                    auto& fe = all_entries[idx++];
                    if (fe.kind == BitstreamParser::EntryKind::SubBlock) ++fdepth;
                    else if (fe.kind == BitstreamParser::EntryKind::EndBlock) --fdepth;
                    body.push_back(std::move(fe));
                }
                function_bodies.push_back(std::move(body));
            } else {
                int sdepth = 1;
                while (idx < all_entries.size() && sdepth > 0) {
                    const auto& se = all_entries[idx++];
                    if (se.kind == BitstreamParser::EntryKind::SubBlock) ++sdepth;
                    else if (se.kind == BitstreamParser::EntryKind::EndBlock) --sdepth;
                }
            }
        } else if (me.kind == BitstreamParser::EntryKind::Record) {
            if (me.id == 7u && me.ops.size() >= 4u) {
                BcGlobal g{};
                size_t p = 0;
                if (use_strtab && me.ops.size() >= 6u) {
                    const size_t soff = static_cast<size_t>(me.ops[p++]);
                    const size_t slen = static_cast<size_t>(me.ops[p++]);
                    if (soff + slen <= mod.strtab.size()) g.name = mod.strtab.substr(soff, slen);
                }
                g.value_type_id = static_cast<uint32_t>(me.ops[p++]);
                const uint64_t raw_flags = me.ops[p++];
                g.is_const = (raw_flags & 1u) != 0u;
                g.explicit_type = (raw_flags & 2u) != 0u;
                g.addrspace = static_cast<uint32_t>(raw_flags >> 2u);
                g.init_id = static_cast<uint32_t>(me.ops[p++]);
                g.value_id = static_cast<uint32_t>(mod.module_values.size());
                uint32_t slot_ty = g.value_type_id;
                if (g.explicit_type) {
                    uint32_t ptr_ty = UINT32_MAX;
                    for (size_t ti = 0u; ti < mod.types.size(); ++ti) {
                        const auto& td = mod.types[ti];
                        if (td.kind == TypeDesc::Kind::Pointer &&
                            td.addrspace == g.addrspace &&
                            !td.opaque_ptr &&
                            td.pointee_or_elem == g.value_type_id) {
                            ptr_ty = static_cast<uint32_t>(ti);
                            break;
                        }
                    }
                    if (ptr_ty == UINT32_MAX) {
                        TypeDesc ptd{};
                        ptd.kind = TypeDesc::Kind::Pointer;
                        ptd.addrspace = g.addrspace;
                        ptd.pointee_or_elem = g.value_type_id;
                        ptd.opaque_ptr = false;
                        ptr_ty = static_cast<uint32_t>(mod.types.size());
                        mod.types.push_back(ptd);
                    }
                    slot_ty = ptr_ty;
                }
                const uint32_t gi = static_cast<uint32_t>(mod.globals.size());
                mod.globals.push_back(std::move(g));
                mod.module_values.push_back(BcModule::ValSlot{BcModule::ValKind::Global, gi, slot_ty});
            } else if (me.id == 8u && me.ops.size() >= 3u) {
                BcFuncDecl fn{};
                size_t p = 0;
                if (use_strtab && me.ops.size() >= 5u) {
                    const size_t soff = static_cast<size_t>(me.ops[p++]);
                    const size_t slen = static_cast<size_t>(me.ops[p++]);
                    if (soff + slen <= mod.strtab.size()) fn.name = mod.strtab.substr(soff, slen);
                }
                fn.func_type_id = static_cast<uint32_t>(me.ops[p++]);
                if (p < me.ops.size()) ++p;
                if (p < me.ops.size()) fn.is_proto = me.ops[p++] != 0u;
                fn.value_id = static_cast<uint32_t>(mod.module_values.size());
                const uint32_t fi = static_cast<uint32_t>(mod.functions.size());
                mod.functions.push_back(std::move(fn));
                mod.module_values.push_back(BcModule::ValSlot{BcModule::ValKind::Function, fi, mod.functions.back().func_type_id});
            }
        }
    }

    {
        size_t b_idx = 0;
        for (const auto& fn_decl : mod.functions) {
            if (fn_decl.is_proto) continue;
            if (b_idx >= function_bodies.size()) break;
            if (!fn_decl.name.empty()) {
                built->defined_funcs[fn_decl.name] = {&fn_decl, &function_bodies[b_idx]};
            }
            ++b_idx;
        }
    }

    // Release temporary module string table now that all global/function names are extracted,
    // and pre-decode initial global memory once so repeated FC compilations skip Step 1.
    mod.strtab.clear();
    mod.strtab.shrink_to_fit();
    built->base_global_mem = build_initial_global_mem(mod);

    std::shared_ptr<const ParsedAirModule> result = built;
    std::lock_guard<std::mutex> lock(g_parsed_cache_mu);
    if (g_parsed_cache.find(cache_key) == g_parsed_cache.end()) {
        constexpr size_t kMaxParsedCacheEntries = 512u;
        while (g_parsed_cache.size() >= kMaxParsedCacheEntries && !g_parsed_cache_lru.empty()) {
            g_parsed_cache.erase(g_parsed_cache_lru.front());
            g_parsed_cache_lru.pop_front();
        }
        g_parsed_cache_lru.push_back(cache_key);
        auto lru_it = std::prev(g_parsed_cache_lru.end());
        g_parsed_cache.emplace(cache_key, ParsedCacheEntry{result, lru_it});
    }
    return result;
}

struct AllocaSlot {
    uint32_t off_bytes = 0u;
    uint32_t byte_width = 4u;
    ValueType snap_type = ValueType::U32;
    uint32_t vreg_id = 0u;
    int32_t tex_slot = -1;
    int32_t samp_slot = -1;
    int32_t inline_samp_slot = -1;
    bool has_const_gp = false;
    GlobalPtr const_gp{};
};

struct AllocaObj {
    uint32_t total_bytes = 0u;
    std::vector<AllocaSlot> slots;
};

struct AllocaPtr {
    uint32_t alloca_id = 0u;
    int64_t byte_off = 0;
    uint32_t dyn_idx_id = 0u;
    uint32_t dyn_stride = 0u;
    uint32_t dyn_count = 0u;
};

struct ImageblockPtr {
    uint32_t coord_x_id = 0u;
    uint32_t coord_y_id = 0u;
    uint32_t sample_id = 0u;
    int32_t byte_off = 0;
};

struct SliceWriteLoopMeta {
    uint32_t y_init_id = 0u;
    uint32_t x_init_id = 0u;
    uint32_t x_step_id = 0u;
    uint32_t y_step_id = 0u;
    uint32_t y_done_label = 0u;
    uint32_t tex_slot = 0u;
    bool is_arr = false;
    ValueType vst = ValueType::F32;
    uint32_t nch = 4u;
    uint32_t elem_b = 4u;
    int32_t base_off = 0;
    uint32_t ib_sample_id = 0u;
    uint32_t ib_base_x = 0u;
    uint32_t ib_base_y = 0u;
    uint32_t tex_x = 0u;
    uint32_t tex_y = 0u;
    uint32_t slice_id = 0u;
    uint32_t mip_id = 0u;
    uint32_t sz_x = 0u;
    uint32_t sz_y = 0u;
    uint32_t dst_x_add_id = 0u;
    uint32_t dst_y_add_id = 0u;
};

struct InlineCallContext {
    using AggSlotSubMap = std::unordered_map<uint32_t, uint32_t>;
    uint32_t* next_id = nullptr;
    uint32_t* next_label = nullptr;
    uint32_t depth = 0u;
    uint32_t after_call_label = 0u;
    std::vector<uint32_t> ret_slots;
    std::vector<ValueType> ret_slot_types;
    std::vector<std::vector<uint32_t>> arg_lanes;
    std::unordered_map<uint32_t, uint32_t> arg_tex_slots;
    std::unordered_map<uint32_t, uint32_t> arg_samp_slots;
    std::unordered_map<uint32_t, uint32_t> arg_inline_samp_slots;
    std::unordered_map<uint32_t, AggSlotSubMap> arg_agg_tex_slots;
    std::unordered_map<uint32_t, AggSlotSubMap> arg_agg_samp_slots;
    std::unordered_map<uint32_t, AggSlotSubMap> arg_agg_isamp_slots;
    std::unordered_map<uint32_t, GlobalPtr> arg_const_ptrs;
    std::unordered_map<uint32_t, std::vector<uint64_t>> arg_const_ints;
    std::unordered_map<uint32_t, AllocaPtr> arg_alloca_ptrs;
    std::unordered_map<uint32_t, ImageblockPtr> arg_imageblock_ptrs;
    std::unordered_map<uint32_t, uint32_t> arg_interp_slots;
    std::unordered_map<uint32_t, std::string> arg_func_names;
    std::vector<AllocaObj>* alloca_objs = nullptr;
    std::vector<SliceWriteLoopMeta>* slice_write_loops = nullptr;
    std::unordered_set<std::string>* active_inline_stack = nullptr;
    std::unordered_map<uint32_t, uint32_t>* local_mem_offsets = nullptr;
    uint32_t* next_local_mem_offset = nullptr;
    std::unordered_map<uint32_t, uint32_t> inherited_inline_samplers;
    uint32_t next_samp_slot = 0u;
    uint32_t* next_samp_slot_ptr = nullptr;
    int32_t ret_tex_slot = -1;
    int32_t ret_samp_slot = -1;
    int32_t ret_isamp_slot = -1;
    bool is_cross_module = false;
    bool in_outlined_body = false;
};

// Lower one parsed function body to SnapFunction using BitcodeAirOptions.
bool lower_function_body(BcModule& local_mod,
                         const BcFuncDecl& fn_decl,
                         const std::vector<BitstreamParser::Entry>& fn_entries,
                         const BitcodeAirOptions& opts,
                         const StaticGlobalState& static_globals,
                         const DefinedFuncMap& defined_funcs,
                         AirModuleReflection* out_reflection,
                         SnapFunction* out_fn,
                         std::string* out_error,
                         InlineCallContext* inline_ctx = nullptr) {
    struct ScopedModRestore {
        BcModule& m;
        size_t saved_consts;
        size_t saved_types;
        ~ScopedModRestore() {
            m.constants.resize(saved_consts);
            m.types.resize(saved_types);
        }
    } mod_restore{local_mod, local_mod.constants.size(), local_mod.types.size()};

    std::unordered_set<std::string> owned_inline_stack;
    std::unordered_set<std::string>& active_inline_stack =
        (inline_ctx && inline_ctx->active_inline_stack) ? *inline_ctx->active_inline_stack
                                                        : owned_inline_stack;
    const bool pushed_inline_name =
        !fn_decl.name.empty() && active_inline_stack.insert(fn_decl.name).second;
    struct ScopedInlineStackGuard {
        std::unordered_set<std::string>& stk;
        std::string name;
        bool active;
        ~ScopedInlineStackGuard() {
            if (active) stk.erase(name);
        }
    } inline_stack_guard{active_inline_stack, fn_decl.name, pushed_inline_name};

    std::unordered_map<uint32_t, uint32_t> owned_local_mem_offsets;
    uint32_t owned_next_local_mem_offset = 0u;
    std::unordered_map<uint32_t, uint32_t>& local_mem_offsets =
        (inline_ctx && !inline_ctx->is_cross_module && inline_ctx->local_mem_offsets)
            ? *inline_ctx->local_mem_offsets
            : owned_local_mem_offsets;
    uint32_t& next_local_mem_offset =
        (inline_ctx && !inline_ctx->is_cross_module && inline_ctx->next_local_mem_offset)
            ? *inline_ctx->next_local_mem_offset
            : owned_next_local_mem_offset;
    std::vector<BcModule::ValSlot> values = local_mod.module_values;
    std::vector<BcBasicBlock> bbs;
    uint32_t ret_type_id = 0u;
    size_t num_args = 0u;
    uint32_t arg_base_val = 0u;
    if (!parse_function_block(local_mod, fn_decl, fn_entries, values, bbs, &ret_type_id, &num_args,
                              &arg_base_val, out_error)) {
        return false;
    }

    // Parse stage & signature metadata (!air.vertex, !air.fragment, !air.kernel)
    if (!inline_ctx) {
        out_fn->name = fn_decl.name;
        out_fn->stage = ShaderStage::Compute;
    }

    std::unordered_map<uint32_t, std::vector<std::string>> arg_tags;
    std::unordered_map<uint32_t, uint32_t> arg_loc_idx;
    std::unordered_map<uint32_t, uint32_t> arg_rt_idx;
    std::unordered_map<uint32_t, bool> arg_flat;
    std::unordered_map<uint32_t, bool> arg_noperspective;
    std::unordered_map<uint32_t, bool> arg_disabled;
    std::unordered_map<uint32_t, uint32_t> arg_addr_space;
    std::unordered_map<uint32_t, uint32_t> arg_rog_idx;
    std::unordered_map<uint32_t, bool> arg_is_imageblock;
    std::unordered_map<uint32_t, bool> arg_imageblock_explicit;
    std::unordered_map<uint32_t, uint32_t> arg_type_size;
    std::unordered_map<uint32_t, bool> arg_is_rw_tex;
    bool fn_has_imageblock_arg = false;
    bool fn_has_implicit_imageblock_arg = false;
    uint32_t mesh_verts_per_prim = 3u;
    std::vector<std::vector<std::string>> output_tags;
    std::vector<uint32_t> output_rt_slot;
    std::vector<bool> output_is_depth;
    std::vector<bool> output_is_stencil;
    std::vector<bool> output_is_sample_mask;
    std::vector<bool> output_is_active;
    std::vector<std::string> stage_var_names;

    auto resolve_md_u32 = [&](uint32_t md_id) -> OptU32 {
        const OptU32 direct = md_item_u32(local_mod, md_id);
        if (direct.has) return direct;
        if (md_id < local_mod.md_items.size() &&
            local_mod.md_items[md_id].kind == MdItem::Kind::Value) {
            const std::unordered_map<uint32_t, GlobalPtr> empty_ptrs{};
            GlobalPtr gp{};
            if (resolve_global_ptr_const(local_mod, local_mod.module_values, empty_ptrs,
                                         local_mod.md_items[md_id].val_id, &gp)) {
                auto git = static_globals.global_mem.find(gp.gvid);
                if (git != static_globals.global_mem.end() && !git->second.empty()) {
                    const uint32_t bw = static_cast<uint32_t>(std::min<size_t>(4u, git->second.size()));
                    return OptU32{true, static_cast<uint32_t>(read_le_bytes(git->second, gp.off, bw))};
                }
            }
        }
        return OptU32{false, 0u};
    };

    // Evaluates `!"air.function_constant", !pred` predicates attached to AIR input/output
    // metadata entries (e.g. `RB::Shader::Constant::depth_feedback`). Returns false ONLY when
    // the predicate global was definitively evaluated to 0 by `air.static_init`.
    // When a caller compiles a required-FC shader completely unspecialized (empty overrides),
    // keep predicated I/O active so offline audits & unspecialized tests still exercise full I/O.
    auto eval_md_fc_predicate = [&](const std::vector<uint32_t>& sub) -> bool {
        if (static_globals.has_unprovided_required_fc && opts.function_constants.empty()) {
            return true;
        }
        for (size_t k = 0; k + 1u < sub.size(); ++k) {
            if (sub[k] < local_mod.md_items.size() &&
                local_mod.md_items[sub[k]].kind == MdItem::Kind::String &&
                local_mod.md_items[sub[k]].str == "air.function_constant") {
                const uint32_t pred_md = sub[k + 1u];
                if (pred_md < local_mod.md_items.size()) {
                    const auto pred_ops = decode_air_node_ops(local_mod, local_mod.md_items[pred_md]);
                    if (!pred_ops.empty()) {
                        const OptU32 pv = resolve_md_u32(pred_ops[0]);
                        if (pv.has && pv.val == 0u) return false;
                    }
                }
            }
        }
        return true;
    };

    auto scan_named = [&](const char* md_name, ShaderStage st) {
        auto it = local_mod.named_md.find(md_name);
        if (it == local_mod.named_md.end()) return false;
        for (uint32_t entry_idx : it->second) {
            if (entry_idx >= local_mod.md_items.size()) continue;
            const auto ops = decode_air_node_ops(local_mod, local_mod.md_items[entry_idx]);
            if (ops.empty()) continue;
            const auto& fn_ref = local_mod.md_items[ops[0]];
            if (fn_ref.kind != MdItem::Kind::Value || fn_ref.val_id >= values.size()) continue;
            if (values[fn_ref.val_id].kind != BcModule::ValKind::Function ||
                values[fn_ref.val_id].index != (fn_decl.value_id - 0u)) {
                // Match function pointer via globals/functions vector index
                const auto& slot = local_mod.module_values[fn_ref.val_id];
                if (slot.kind != BcModule::ValKind::Function ||
                    local_mod.functions[slot.index].name != fn_decl.name) {
                    continue;
                }
            }
            out_fn->stage = st;
            if (ops.size() >= 2 && ops[1] < local_mod.md_items.size()) {
                for (uint32_t oi : decode_air_node_ops(local_mod, local_mod.md_items[ops[1]])) {
                    output_tags.push_back(md_node_tokens(local_mod, oi));
                    uint32_t rt_slot = static_cast<uint32_t>(output_rt_slot.size());
                    bool is_depth = false;
                    bool is_stencil = false;
                    bool is_sample_mask = false;
                    const auto sub = decode_air_node_ops(local_mod, local_mod.md_items[oi]);
                    const bool is_active = eval_md_fc_predicate(sub);
                    for (size_t k = 0; k < sub.size(); ++k) {
                        if (local_mod.md_items[sub[k]].kind == MdItem::Kind::String) {
                            const std::string& tok = local_mod.md_items[sub[k]].str;
                            if (tok == "air.render_target" && k + 1u < sub.size()) {
                                const OptU32 rt = resolve_md_u32(sub[k + 1u]);
                                if (rt.has) rt_slot = rt.val;
                                if (k + 2u < sub.size()) {
                                    const OptU32 dual_idx = resolve_md_u32(sub[k + 2u]);
                                    if (dual_idx.has && dual_idx.val == 1u && rt_slot == 0u) {
                                        // Dual-source blend secondary output [[color(0), index(1)]] -> SP_PS_OUTPUT[1].
                                        rt_slot = 1u;
                                    }
                                }
                            } else if (tok == "air.depth") {
                                is_depth = true;
                            } else if (tok == "air.stencil") {
                                is_stencil = true;
                            } else if (tok == "air.sample_mask" || tok == "air.sample_mask_out") {
                                is_sample_mask = true;
                            }
                        }
                    }
                    output_rt_slot.push_back(rt_slot);
                    output_is_depth.push_back(is_depth);
                    output_is_stencil.push_back(is_stencil);
                    output_is_sample_mask.push_back(is_sample_mask);
                    output_is_active.push_back(is_active);
                }
            }
            if (ops.size() >= 3 && ops[2] < local_mod.md_items.size()) {
                for (uint32_t ai : decode_air_node_ops(local_mod, local_mod.md_items[ops[2]])) {
                    const auto sub = decode_air_node_ops(local_mod, local_mod.md_items[ai]);
                    if (sub.empty()) continue;
                    const OptU32 arg_no = md_item_u32(local_mod, sub[0]);
                    if (!arg_no.has) continue;
                    if (!eval_md_fc_predicate(sub)) {
                        arg_disabled[arg_no.val] = true;
                        continue;
                    }
                    auto toks = md_node_tokens(local_mod, ai);
                    arg_tags[arg_no.val] = toks;
                    for (size_t k = 0; k < sub.size(); ++k) {
                        if (local_mod.md_items[sub[k]].kind == MdItem::Kind::String) {
                            const std::string& tok = local_mod.md_items[sub[k]].str;
                            if (tok == "air.location_index" && k + 1 < sub.size()) {
                                const OptU32 loc = resolve_md_u32(sub[k + 1]);
                                if (loc.has) arg_loc_idx[arg_no.val] = loc.val;
                            } else if (tok == "air.render_target" && k + 1 < sub.size()) {
                                const OptU32 rt = resolve_md_u32(sub[k + 1]);
                                if (rt.has) arg_rt_idx[arg_no.val] = rt.val;
                            } else if (tok == "air.flat") {
                                arg_flat[arg_no.val] = true;
                            } else if (tok == "air.no_perspective" || tok == "air.noperspective" ||
                                       tok == "air.center_no_perspective" ||
                                       tok == "air.centroid_no_perspective" ||
                                       tok == "air.sample_no_perspective") {
                                arg_noperspective[arg_no.val] = true;
                            } else if (tok == "air.address_space" && k + 1 < sub.size()) {
                                const OptU32 as = resolve_md_u32(sub[k + 1]);
                                if (as.has) arg_addr_space[arg_no.val] = as.val;
                            } else if (tok == "air.raster_order_group" && k + 1 < sub.size()) {
                                const OptU32 rog = resolve_md_u32(sub[k + 1]);
                                if (rog.has) arg_rog_idx[arg_no.val] = rog.val;
                            } else if (tok == "air.arg_type_size" && k + 1 < sub.size()) {
                                const OptU32 sz = resolve_md_u32(sub[k + 1]);
                                if (sz.has) arg_type_size[arg_no.val] = sz.val;
                            } else if (tok == "air.imageblock_data_size" && k + 1 < sub.size()) {
                                const OptU32 sz = resolve_md_u32(sub[k + 1]);
                                if (sz.has) arg_type_size[arg_no.val] = sz.val;
                            } else if (tok == "air.arg_type_align_size" && k + 1 < sub.size()) {
                                const OptU32 sz = resolve_md_u32(sub[k + 1]);
                                if (sz.has && !arg_type_size.count(arg_no.val)) {
                                    arg_type_size[arg_no.val] = sz.val;
                                }
                            } else if (tok == "air.imageblock" || tok == "air.imageblock_data" ||
                                       tok == "air.imageblock_master") {
                                arg_is_imageblock[arg_no.val] = true;
                                fn_has_imageblock_arg = true;
                                const bool is_exp =
                                    (tok != "air.imageblock") ||
                                    (k + 1 < sub.size() &&
                                     local_mod.md_items[sub[k + 1]].kind == MdItem::Kind::String &&
                                     local_mod.md_items[sub[k + 1]].str == "explicit");
                                if (is_exp) {
                                    arg_imageblock_explicit[arg_no.val] = true;
                                } else {
                                    fn_has_implicit_imageblock_arg = true;
                                }
                            } else if (tok == "air.sample" || tok == "air.sample_perspective" ||
                                       tok == "air.sample_no_perspective") {
                                out_fn->uses_sample_freq = true;
                            } else if (tok == "air.write" || tok == "air.read_write") {
                                arg_is_rw_tex[arg_no.val] = true;
                            }
                        }
                    }
                }
            }
            if (st == ShaderStage::Mesh) {
                // Parse primitive topology from `!air.mesh` metadata (Point=1, Line=2, Triangle=3; default 3).
                auto scan_topo_md = [&](const std::vector<uint32_t>& mops) {
                    for (size_t k = 0u; k < mops.size(); ++k) {
                        if (mops[k] >= local_mod.md_items.size()) continue;
                        const MdItem& item = local_mod.md_items[mops[k]];
                        if (item.kind != MdItem::Kind::String) continue;
                        const std::string& tok = item.str;
                        if ((tok == "air.mesh_topology" || tok == "air.topology" ||
                             tok == "air.primitive_topology" || tok == "air.primitive_type") &&
                            k + 1u < mops.size() && mops[k + 1u] < local_mod.md_items.size()) {
                            const MdItem& nxt = local_mod.md_items[mops[k + 1u]];
                            if (nxt.kind == MdItem::Kind::String) {
                                if (nxt.str == "point" || nxt.str == "air.point") mesh_verts_per_prim = 1u;
                                else if (nxt.str == "line" || nxt.str == "air.line") mesh_verts_per_prim = 2u;
                                else if (nxt.str == "triangle" || nxt.str == "air.triangle") mesh_verts_per_prim = 3u;
                            } else {
                                const OptU32 tv = resolve_md_u32(mops[k + 1u]);
                                if (tv.has) {
                                    if (tv.val == 0u) mesh_verts_per_prim = 1u;
                                    else if (tv.val == 1u) mesh_verts_per_prim = 2u;
                                    else if (tv.val == 2u) mesh_verts_per_prim = 3u;
                                }
                            }
                        } else if (tok == "air.point" || tok == "point") {
                            mesh_verts_per_prim = 1u;
                        } else if (tok == "air.line" || tok == "line") {
                            mesh_verts_per_prim = 2u;
                        } else if (tok == "air.triangle" || tok == "triangle") {
                            mesh_verts_per_prim = 3u;
                        }
                    }
                };
                scan_topo_md(ops);
                for (size_t oi_idx = 1u; oi_idx < ops.size(); ++oi_idx) {
                    if (ops[oi_idx] >= local_mod.md_items.size()) continue;
                    const auto sub = decode_air_node_ops(local_mod, local_mod.md_items[ops[oi_idx]]);
                    scan_topo_md(sub);
                    for (uint32_t s_id : sub) {
                        if (s_id >= local_mod.md_items.size()) continue;
                        scan_topo_md(decode_air_node_ops(local_mod, local_mod.md_items[s_id]));
                    }
                }
            }
            return true;
        }
        return false;
    };

    if (!inline_ctx) {
        if (!scan_named("air.vertex", ShaderStage::Vertex)) {
            if (!scan_named("air.fragment", ShaderStage::Fragment)) {
                if (!scan_named("air.tile", ShaderStage::Tile)) {
                    if (!scan_named("air.mesh", ShaderStage::Mesh)) {
                        if (!scan_named("air.object", ShaderStage::Object)) {
                            if (!scan_named("air.intersection", ShaderStage::Intersection)) {
                                scan_named("air.kernel", ShaderStage::Compute);
                            }
                        }
                    }
                }
            }
        }
        // Apple iOS 27 Metal compiler encodes BOTH RenderPass Tile Shaders (implicit/explicit
        // imageblock) AND Compute Kernels with explicit `imageblock<T>` under `!air.kernel`.
        // Auto-promote `!air.kernel` to `ShaderStage::Tile` ONLY when an IMPLICIT imageblock
        // argument is present (`tile_downsample_*`, `tile_simd_blur_*`, `tile_average_luma*`),
        // because implicit imageblocks only exist on RenderPass color attachments.
        // Explicit-imageblock `!air.kernel` functions remain `ShaderStage::Compute` by default;
        // `SnapDevice::new_tile_pipeline` explicitly sets `stage = ShaderStage::Tile` when a
        // kernel is compiled as a RenderPass Tile Pipeline.
        (void)fn_has_imageblock_arg;
        if (out_fn->stage == ShaderStage::Compute && fn_has_implicit_imageblock_arg) {
            out_fn->stage = ShaderStage::Tile;
        }
    }

    // Build SnapIR lowering structures
    uint32_t local_next_id = 1u;
    uint32_t& next_id = inline_ctx ? *inline_ctx->next_id : local_next_id;
    // Flat value-ID indexed lane table (replaces hash map for zero per-SSA-val heap allocs).
    struct DenseValLanes {
        std::vector<std::vector<uint32_t>> slots;
        std::vector<uint8_t> present;
        explicit DenseValLanes(size_t n) : slots(n), present(n, 0u) {}
        std::vector<uint32_t>& operator[](uint32_t vid) {
            if (vid >= slots.size()) {
                slots.resize(static_cast<size_t>(vid) + 1u);
                present.resize(static_cast<size_t>(vid) + 1u, 0u);
            }
            present[vid] = 1u;
            return slots[vid];
        }
        bool count(uint32_t vid) const noexcept {
            return vid < present.size() && present[vid] != 0u;
        }
        const std::vector<uint32_t>* find_ptr(uint32_t vid) const noexcept {
            return (vid < present.size() && present[vid] != 0u) ? &slots[vid] : nullptr;
        }
    };
    DenseValLanes val_lanes(values.size());
    std::unordered_map<uint32_t, GlobalPtr> const_global_ptr;

    auto alloc_local_mem_global = [&](uint32_t gvid, const BcGlobal& g) -> uint32_t {
        if (auto it = local_mem_offsets.find(gvid); it != local_mem_offsets.end()) {
            return it->second;
        }
        const uint32_t vty = global_pointee_type(local_mod, g);
        const auto [sz, al] = type_size_align(local_mod, vty);
        const uint32_t align = std::max<uint32_t>(16u, al);
        const uint32_t base = (next_local_mem_offset + align - 1u) & ~(align - 1u);
        local_mem_offsets[gvid] = base;
        next_local_mem_offset = base + std::max<uint32_t>(16u, sz);
        out_fn->static_local_mem_bytes =
            std::max(out_fn->static_local_mem_bytes, next_local_mem_offset);
        if (out_fn->stage == ShaderStage::Tile) {
            out_fn->uses_tile_threadgroup_mem = true;
        }
        return base;
    };

    auto is_addrspace3_ptr = [&](uint32_t vid) -> bool {
        if (vid >= values.size()) return false;
        const auto& vs = values[vid];
        if (vs.kind == BcModule::ValKind::Global && vs.index < local_mod.globals.size()) {
            return global_addrspace(local_mod, local_mod.globals[vs.index]) == 3u;
        }
        const TypeDesc* td = local_mod.get_type(vs.type_id);
        if (td && td->kind == TypeDesc::Kind::Pointer && td->addrspace == 3u) return true;
        GlobalPtr gp{};
        if (resolve_global_ptr_const(local_mod, values, const_global_ptr, vid, &gp)) {
            if (gp.gvid < values.size() &&
                values[gp.gvid].kind == BcModule::ValKind::Global &&
                values[gp.gvid].index < local_mod.globals.size()) {
                return global_addrspace(local_mod, local_mod.globals[values[gp.gvid].index]) == 3u;
            }
        }
        return false;
    };

    auto emit_inst = [&](Op op, ValueType ty) -> Inst& {
        Inst ins{};
        ins.id = next_id++;
        ins.op = op;
        ins.type = ty;
        out_fn->insts.push_back(std::move(ins));
        return out_fn->insts.back();
    };

    auto zero_const = [&](ValueType st) -> uint32_t {
        Inst& ci = emit_inst(st == ValueType::F16 ? Op::ConstF16
                             : (st == ValueType::F32 ? Op::ConstF32 : Op::ConstU32),
                             st);
        ci.imm_bits = 0ull;
        return ci.id;
    };

    auto make_u32_const = [&](uint32_t uv) -> uint32_t {
        Inst& c = emit_inst(Op::ConstU32, ValueType::U32);
        c.imm_bits = uv;
        return c.id;
    };

    auto make_f32_const = [&](float fv) -> uint32_t {
        uint32_t fb = 0u;
        std::memcpy(&fb, &fv, sizeof(float));
        Inst& c = emit_inst(Op::ConstF32, ValueType::F32);
        c.imm_bits = fb;
        return c.id;
    };

    auto make_fp_const = [&](ValueType fty, float fv) -> uint32_t {
        if (fty == ValueType::F16) {
            uint32_t fbits = 0u;
            std::memcpy(&fbits, &fv, sizeof(float));
            const uint32_t sign = (fbits >> 16u) & 0x8000u;
            const int exp = static_cast<int>((fbits >> 23u) & 0xffu) - 127 + 15;
            const uint32_t mant = (fbits >> 13u) & 0x03ffu;
            uint16_t hbits = static_cast<uint16_t>(sign);
            if (exp >= 31) {
                hbits = static_cast<uint16_t>(sign | 0x7c00u);
            } else if (exp > 0) {
                hbits = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | mant);
            }
            Inst& c = emit_inst(Op::ConstF16, ValueType::F16);
            c.imm_bits = hbits;
            return c.id;
        }
        return make_f32_const(fv);
    };

    auto is_bfloat_type = [&](uint32_t ty_id) -> bool {
        const TypeDesc* t = local_mod.get_type(ty_id);
        if (t && (t->kind == TypeDesc::Kind::Vector || t->kind == TypeDesc::Kind::Array)) {
            t = local_mod.get_type(t->pointee_or_elem);
        }
        return t && t->kind == TypeDesc::Kind::BFloat;
    };

    auto emit_bf16_to_f32 = [&](uint32_t bf16_id, ValueType cur_ty) -> uint32_t {
        uint32_t u32_id = bf16_id;
        if (is_half_type(cur_ty)) {
            Inst& z = emit_inst(Op::ZExt, ValueType::U32);
            z.operands = {bf16_id};
            u32_id = z.id;
        }
        const uint32_t sh16 = make_u32_const(16u);
        uint32_t shifted = 0u;
        {
            Inst& sh = emit_inst(Op::Shl, ValueType::U32);
            sh.operands = {u32_id, sh16};
            shifted = sh.id;
        }
        Inst& mv = emit_inst(Op::Mov, ValueType::F32);
        mv.operands = {shifted};
        return mv.id;
    };

    auto emit_f32_to_bf16 = [&](uint32_t f32_id) -> uint32_t {
        uint32_t bits_id = 0u;
        {
            Inst& mv = emit_inst(Op::Mov, ValueType::U32);
            mv.operands = {f32_id};
            bits_id = mv.id;
        }
        const uint32_t sh16 = make_u32_const(16u);
        const uint32_t one_c = make_u32_const(1u);
        const uint32_t bias_c = make_u32_const(0x7fffu);
        uint32_t hi16 = 0u, lsb = 0u, rbias = 0u, rounded = 0u, shifted = 0u;
        {
            Inst& sr = emit_inst(Op::Shr, ValueType::U32);
            sr.operands = {bits_id, sh16};
            hi16 = sr.id;
        }
        {
            Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
            an.operands = {hi16, one_c};
            lsb = an.id;
        }
        {
            Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
            ad.operands = {bias_c, lsb};
            rbias = ad.id;
        }
        {
            Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
            ad.operands = {bits_id, rbias};
            rounded = ad.id;
        }
        {
            Inst& sr = emit_inst(Op::Shr, ValueType::U32);
            sr.operands = {rounded, sh16};
            shifted = sr.id;
        }
        Inst& tr = emit_inst(Op::ITrunc, ValueType::U16);
        tr.operands = {shifted};
        return tr.id;
    };

    std::function<std::vector<uint32_t>(uint32_t)> get_lanes = [&](uint32_t vid) -> std::vector<uint32_t> {
        if (const auto* hit = val_lanes.find_ptr(vid)) return *hit;
        if (vid >= values.size()) return {};
        // Materialize addrspace(3) threadgroup shared-memory global pointers (and constant GEPs/casts
        // derived from them) as U32 byte offsets into Adreno on-chip local memory.
        {
            GlobalPtr gp{};
            if (resolve_global_ptr_const(local_mod, values, const_global_ptr, vid, &gp) &&
                gp.gvid < values.size() &&
                values[gp.gvid].kind == BcModule::ValKind::Global &&
                values[gp.gvid].index < local_mod.globals.size() &&
                global_addrspace(local_mod, local_mod.globals[values[gp.gvid].index]) == 3u) {
                const uint32_t base_off =
                    alloc_local_mem_global(gp.gvid, local_mod.globals[values[gp.gvid].index]);
                Inst& ci = emit_inst(Op::ConstU32, ValueType::U32);
                ci.imm_bits = static_cast<uint32_t>(static_cast<int64_t>(base_off) + gp.off);
                val_lanes[vid] = {ci.id};
                return {ci.id};
            }
        }
        const auto& vs = values[vid];
        if (vs.kind == BcModule::ValKind::Const && vs.index < local_mod.constants.size()) {
            const BcConst& c = local_mod.constants[vs.index];
            const TypeDesc* td = local_mod.get_type(c.type_id);
            const ValueType st = local_mod.scalar_snap_type(c.type_id);
            const uint32_t lanes = local_mod.flat_lanes(c.type_id);
            std::vector<uint32_t> res;
            if (c.kind == BcConst::Kind::Zero || c.kind == BcConst::Kind::Undef) {
                const auto ltypes = local_mod.flat_lane_types(c.type_id);
                if (!ltypes.empty()) {
                    for (ValueType lt : ltypes) res.push_back(zero_const(lt));
                } else {
                    for (uint32_t l = 0; l < lanes; ++l) res.push_back(zero_const(st));
                }
            } else if (c.kind == BcConst::Kind::Int) {
                const uint32_t bw = scalar_bit_width(local_mod, c.type_id);
                const uint64_t masked = c.int_val & mask_for_bits(bw);
                for (uint32_t l = 0; l < lanes; ++l) {
                    Inst& ci = emit_inst(Op::ConstU32, st);
                    ci.imm_bits = masked;
                    res.push_back(ci.id);
                }
            } else if (c.kind == BcConst::Kind::Float32) {
                for (uint32_t l = 0; l < lanes; ++l) {
                    Inst& ci = emit_inst(Op::ConstF32, ValueType::F32);
                    ci.imm_bits = c.int_val;
                    res.push_back(ci.id);
                }
            } else if (c.kind == BcConst::Kind::Half16) {
                for (uint32_t l = 0; l < lanes; ++l) {
                    Inst& ci = emit_inst(Op::ConstF16, ValueType::F16);
                    ci.imm_bits = c.int_val;
                    res.push_back(ci.id);
                }
            } else if (c.kind == BcConst::Kind::Data) {
                const TypeDesc* el = td ? local_mod.get_type(td->pointee_or_elem) : nullptr;
                const ValueType est = el ? local_mod.scalar_snap_type(td->pointee_or_elem) : st;
                for (uint64_t ev : c.elems) {
                    Inst& ci = emit_inst(est == ValueType::F16 ? Op::ConstF16
                                         : (est == ValueType::F32 ? Op::ConstF32 : Op::ConstU32),
                                         est);
                    ci.imm_bits = ev;
                    res.push_back(ci.id);
                }
            } else if (c.kind == BcConst::Kind::Aggregate) {
                for (uint64_t ev : c.elems) {
                    const auto sub = get_lanes(static_cast<uint32_t>(ev));
                    for (uint32_t id : sub) res.push_back(id);
                }
                while (res.size() < lanes) res.push_back(zero_const(st));
            }
            val_lanes[vid] = res;
            return res;
        }
        return {};
    };

    // Track resource slot counters; inline sampler states are assigned AFTER explicit
    // function sampler arguments so they never collide with `[[sampler(0..N)]]`.
    std::unordered_map<uint32_t, uint32_t> inline_sampler_slots;
    std::unordered_map<uint32_t, ImageblockPtr> imageblock_ptrs;
    std::vector<SliceWriteLoopMeta> local_slice_write_loops;
    std::vector<SliceWriteLoopMeta>& slice_write_loops =
        (inline_ctx && inline_ctx->slice_write_loops) ? *inline_ctx->slice_write_loops
                                                      : local_slice_write_loops;
    std::unordered_map<uint32_t, uint32_t> interpolant_slot_of;
    std::unordered_map<uint32_t, uint32_t> vft_fn_id_of;
    uint32_t next_tex_slot = 0u;
    uint32_t next_samp_slot = 0u;
    uint32_t next_vfd_slot = 0u;
    uint32_t next_vpc_in_slot = 0u;
    uint32_t next_const_slot = 0u;

    // Bind function arguments
    if (inline_ctx) {
        if (!inline_ctx->is_cross_module) {
            inline_sampler_slots = inline_ctx->inherited_inline_samplers;
        }
        next_samp_slot = inline_ctx->next_samp_slot_ptr ? *inline_ctx->next_samp_slot_ptr
                                                        : inline_ctx->next_samp_slot;
        for (uint32_t ai = 0; ai < num_args; ++ai) {
            const uint32_t arg_vid = arg_base_val + ai;
            if (ai < inline_ctx->arg_lanes.size()) {
                val_lanes[arg_vid] = inline_ctx->arg_lanes[ai];
            }
        }
        if (inline_ctx->is_cross_module) {
            // Register this linked/stitched module's own inline `@__air_sampler_state*` globals,
            // deduplicating by 64-bit sampler descriptor against existing `out_fn->bindings`.
            std::unordered_map<uint64_t, uint32_t> inline_bits_to_slot;
            for (const auto& b : out_fn->bindings) {
                if (b.kind == BindingKind::Sampler && b.is_inline) {
                    inline_bits_to_slot[b.inline_bits] = b.slot;
                }
            }
            uint32_t& samp_counter =
                inline_ctx->next_samp_slot_ptr ? *inline_ctx->next_samp_slot_ptr : next_samp_slot;
            for (const auto& g : local_mod.globals) {
                if (g.name.find("sampler_state") != std::string::npos) {
                    uint64_t bits = 0ull;
                    if (auto git = static_globals.global_mem.find(g.value_id);
                        git != static_globals.global_mem.end() && git->second.size() >= 8u) {
                        std::memcpy(&bits, git->second.data(), sizeof(uint64_t));
                    }
                    if (auto dit = inline_bits_to_slot.find(bits); dit != inline_bits_to_slot.end()) {
                        inline_sampler_slots[g.value_id] = dit->second;
                    } else {
                        const uint32_t slot = samp_counter++;
                        next_samp_slot = samp_counter;
                        inline_bits_to_slot[bits] = slot;
                        inline_sampler_slots[g.value_id] = slot;
                        BindingInfo sb{};
                        sb.arg_index = 0xffffffffu;
                        sb.kind = BindingKind::Sampler;
                        sb.slot = slot;
                        sb.type = ValueType::Ptr64;
                        sb.name = g.name;
                        sb.is_inline = true;
                        sb.inline_bits = bits;
                        out_fn->bindings.push_back(std::move(sb));
                    }
                }
            }
        }
    } else {
    for (uint32_t ai = 0; ai < num_args; ++ai) {
        const uint32_t arg_vid = arg_base_val + ai;
        const uint32_t arg_ty = values[arg_vid].type_id;
        const ValueType st = local_mod.scalar_snap_type(arg_ty);
        const uint32_t lanes = local_mod.flat_lanes(arg_ty);
        if (arg_disabled.count(ai)) {
            const auto ltypes = local_mod.flat_lane_types(arg_ty);
            std::vector<uint32_t> ls;
            if (!ltypes.empty()) {
                ls.reserve(ltypes.size());
                for (ValueType lt : ltypes) ls.push_back(zero_const(lt));
            } else {
                for (uint32_t l = 0; l < std::max(1u, lanes); ++l) ls.push_back(zero_const(st));
            }
            val_lanes[arg_vid] = std::move(ls);
            continue;
        }
        const auto& tags = arg_tags[ai];

        auto has_tag = [&](const char* t) {
            return std::find(tags.begin(), tags.end(), t) != tags.end();
        };

        std::string generated_name;
        for (const std::string& t : tags) {
            if (t.rfind("generated(", 0) == 0 || t.find("air.fragment_input") != std::string::npos) {
                if (t.rfind("generated(", 0) == 0) generated_name = t;
            }
        }

        if (has_tag("air.vertex_id") || has_tag("air.instance_id")) {
            Inst& sv = emit_inst(Op::SysValue, ValueType::U32);
            sv.sysval = has_tag("air.vertex_id") ? SysValueKind::VertexId : SysValueKind::InstanceId;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.thread_position_in_grid")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            std::vector<uint32_t> ls;
            for (uint32_t l = 0; l < lanes; ++l) {
                Inst& sv = emit_inst(Op::SysValue, sv_ty);
                sv.sysval = (l == 0) ? SysValueKind::ThreadPosX
                          : (l == 1) ? SysValueKind::ThreadPosY
                                     : SysValueKind::ThreadPosZ;
                ls.push_back(sv.id);
            }
            val_lanes[arg_vid] = std::move(ls);
        } else if (has_tag("air.thread_position_in_threadgroup")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            std::vector<uint32_t> ls;
            for (uint32_t l = 0; l < lanes; ++l) {
                Inst& sv = emit_inst(Op::SysValue, sv_ty);
                sv.sysval = (l == 0) ? SysValueKind::LocalIdX
                          : (l == 1) ? SysValueKind::LocalIdY
                                     : SysValueKind::LocalIdZ;
                ls.push_back(sv.id);
            }
            val_lanes[arg_vid] = std::move(ls);
        } else if (has_tag("air.thread_index_in_threadgroup")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            Inst& sv = emit_inst(Op::SysValue, sv_ty);
            sv.sysval = SysValueKind::LocalIndex;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.threadgroup_position_in_grid")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            std::vector<uint32_t> ls;
            for (uint32_t l = 0; l < lanes; ++l) {
                Inst& sv = emit_inst(Op::SysValue, sv_ty);
                sv.sysval = (l == 0) ? SysValueKind::WorkgroupIdX
                          : (l == 1) ? SysValueKind::WorkgroupIdY
                                     : SysValueKind::WorkgroupIdZ;
                ls.push_back(sv.id);
            }
            val_lanes[arg_vid] = std::move(ls);
        } else if (has_tag("air.threads_per_threadgroup")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            std::vector<uint32_t> ls;
            for (uint32_t l = 0; l < lanes; ++l) {
                Inst& sv = emit_inst(Op::SysValue, sv_ty);
                sv.sysval = (l == 0) ? SysValueKind::LocalSizeX
                          : (l == 1) ? SysValueKind::LocalSizeY
                                     : SysValueKind::LocalSizeZ;
                ls.push_back(sv.id);
            }
            val_lanes[arg_vid] = std::move(ls);
        } else if (has_tag("air.threadgroups_per_grid")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            std::vector<uint32_t> ls;
            for (uint32_t l = 0; l < lanes; ++l) {
                Inst& sv = emit_inst(Op::SysValue, sv_ty);
                sv.sysval = (l == 0) ? SysValueKind::NumWorkgroupsX
                          : (l == 1) ? SysValueKind::NumWorkgroupsY
                                     : SysValueKind::NumWorkgroupsZ;
                ls.push_back(sv.id);
            }
            val_lanes[arg_vid] = std::move(ls);
        } else if (has_tag("air.threads_per_grid")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            if (out_fn->stage == ShaderStage::Compute) out_fn->uses_non_uniform_grid = true;
            std::vector<uint32_t> ls;
            for (uint32_t l = 0; l < lanes; ++l) {
                Inst& sv = emit_inst(Op::SysValue, sv_ty);
                sv.sysval = (l == 0) ? SysValueKind::GridSizeX
                          : (l == 1) ? SysValueKind::GridSizeY
                                     : SysValueKind::GridSizeZ;
                ls.push_back(sv.id);
            }
            val_lanes[arg_vid] = std::move(ls);
        } else if (has_tag("air.thread_position_in_tile")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            std::vector<uint32_t> ls;
            for (uint32_t l = 0; l < lanes; ++l) {
                Inst& sv = emit_inst(Op::SysValue, sv_ty);
                sv.sysval = (l == 0) ? SysValueKind::TilePosX : SysValueKind::TilePosY;
                ls.push_back(sv.id);
            }
            val_lanes[arg_vid] = std::move(ls);
        } else if (has_tag("air.thread_index_in_tile")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            Inst& sv = emit_inst(Op::SysValue, sv_ty);
            sv.sysval = SysValueKind::TileIndex;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.threads_per_tile") || has_tag("air.tile_size")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            const bool is_ts = has_tag("air.tile_size");
            std::vector<uint32_t> ls;
            for (uint32_t l = 0; l < lanes; ++l) {
                Inst& sv = emit_inst(Op::SysValue, sv_ty);
                sv.sysval = is_ts ? ((l == 0) ? SysValueKind::TileSizeX : SysValueKind::TileSizeY)
                                  : ((l == 0) ? SysValueKind::ThreadsPerTileX : SysValueKind::ThreadsPerTileY);
                ls.push_back(sv.id);
            }
            val_lanes[arg_vid] = std::move(ls);
        } else if (has_tag("air.sample_id")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            out_fn->uses_sample_freq = true;
            Inst& sv = emit_inst(Op::SysValue, sv_ty);
            sv.sysval = SysValueKind::SampleId;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.sample_mask_in")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            Inst& sv = emit_inst(Op::SysValue, sv_ty);
            sv.sysval = SysValueKind::SampleMask;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.thread_index_in_simdgroup")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            out_fn->uses_simd_ops = true;
            Inst& sv = emit_inst(Op::SysValue, sv_ty);
            sv.sysval = SysValueKind::ThreadIndexInSimdgroup;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.threads_per_simdgroup")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            out_fn->uses_simd_ops = true;
            Inst& sv = emit_inst(Op::SysValue, sv_ty);
            sv.sysval = SysValueKind::ThreadsPerSimdgroup;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.simdgroup_index_in_threadgroup")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            out_fn->uses_simd_ops = true;
            Inst& sv = emit_inst(Op::SysValue, sv_ty);
            sv.sysval = SysValueKind::SimdgroupIndexInThreadgroup;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.simdgroups_per_threadgroup")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            out_fn->uses_simd_ops = true;
            Inst& sv = emit_inst(Op::SysValue, sv_ty);
            sv.sysval = SysValueKind::SimdgroupsPerThreadgroup;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.thread_index_in_quadgroup")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            out_fn->uses_quad_ops = true;
            Inst& sv = emit_inst(Op::SysValue, sv_ty);
            sv.sysval = SysValueKind::ThreadIndexInQuadgroup;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.quadgroup_index_in_threadgroup")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            out_fn->uses_quad_ops = true;
            Inst& sv = emit_inst(Op::SysValue, sv_ty);
            sv.sysval = SysValueKind::QuadgroupIndexInThreadgroup;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.quadgroups_per_threadgroup")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            out_fn->uses_quad_ops = true;
            Inst& sv = emit_inst(Op::SysValue, sv_ty);
            sv.sysval = SysValueKind::QuadgroupsPerThreadgroup;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.dispatch_threads_per_threadgroup")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            std::vector<uint32_t> ls;
            for (uint32_t l = 0; l < lanes; ++l) {
                Inst& sv = emit_inst(Op::SysValue, sv_ty);
                sv.sysval = (l == 0) ? SysValueKind::LocalSizeX
                          : (l == 1) ? SysValueKind::LocalSizeY
                                     : SysValueKind::LocalSizeZ;
                ls.push_back(sv.id);
            }
            val_lanes[arg_vid] = std::move(ls);
        } else if (has_tag("air.position_in_patch")) {
            const ValueType sv_ty = is_float_type(st) ? st : ValueType::F32;
            std::vector<uint32_t> ls;
            for (uint32_t l = 0; l < lanes; ++l) {
                Inst& sv = emit_inst(Op::SysValue, sv_ty);
                sv.sysval = (l == 0) ? SysValueKind::PositionInPatchU
                          : (l == 1) ? SysValueKind::PositionInPatchV
                                     : SysValueKind::PositionInPatchW;
                ls.push_back(sv.id);
            }
            val_lanes[arg_vid] = std::move(ls);
        } else if (has_tag("air.patch_id")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            Inst& sv = emit_inst(Op::SysValue, sv_ty);
            sv.sysval = SysValueKind::PatchId;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.viewport_array_index")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            Inst& sv = emit_inst(Op::SysValue, sv_ty);
            sv.sysval = SysValueKind::ViewportArrayIndex;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.render_target_array_index")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            Inst& sv = emit_inst(Op::SysValue, sv_ty);
            sv.sysval = SysValueKind::RenderTargetArrayIndex;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.amplification_id")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            Inst& sv = emit_inst(Op::SysValue, sv_ty);
            sv.sysval = SysValueKind::AmplificationId;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.amplification_count")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            Inst& sv = emit_inst(Op::SysValue, sv_ty);
            sv.sysval = SysValueKind::AmplificationCount;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.barycentric_coord")) {
            const ValueType sv_ty = is_float_type(st) ? st : ValueType::F32;
            std::vector<uint32_t> ls;
            for (uint32_t l = 0; l < lanes; ++l) {
                Inst& sv = emit_inst(Op::SysValue, sv_ty);
                sv.sysval = (l == 0) ? SysValueKind::BaryCoordX
                          : (l == 1) ? SysValueKind::BaryCoordY
                                     : SysValueKind::BaryCoordZ;
                ls.push_back(sv.id);
            }
            val_lanes[arg_vid] = std::move(ls);
        } else if (has_tag("air.primitive_id")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            Inst& sv = emit_inst(Op::SysValue, sv_ty);
            sv.sysval = SysValueKind::PrimitiveId;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.stage_in_grid_size")) {
            const ValueType sv_ty = is_half_type(st) ? ValueType::U16 : ValueType::U32;
            std::vector<uint32_t> ls;
            for (uint32_t l = 0; l < lanes; ++l) {
                Inst& sv = emit_inst(Op::SysValue, sv_ty);
                sv.sysval = (l == 0) ? SysValueKind::StageInGridSizeX
                          : (l == 1) ? SysValueKind::StageInGridSizeY
                                     : SysValueKind::StageInGridSizeZ;
                ls.push_back(sv.id);
            }
            val_lanes[arg_vid] = std::move(ls);
        } else if (has_tag("air.object_payload") || has_tag("air.payload")) {
            BindingInfo pb{};
            pb.arg_index = ai;
            pb.kind = BindingKind::MeshPayload;
            pb.slot = 0u;
            pb.type = ValueType::Ptr64;
            out_fn->bindings.push_back(std::move(pb));
            Inst& sv = emit_inst(Op::SysValue, ValueType::Ptr64);
            sv.sysval = SysValueKind::ObjectPayloadPtr;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.visible_function_table")) {
            const uint32_t loc = arg_loc_idx.count(ai) ? arg_loc_idx[ai] : next_const_slot++;
            next_const_slot = std::max(next_const_slot, loc + 1u);
            BindingInfo bb{};
            bb.arg_index = ai;
            bb.kind = BindingKind::VisibleFunctionTable;
            bb.slot = loc;
            bb.type = ValueType::Ptr64;
            out_fn->bindings.push_back(std::move(bb));
            Inst& pm = emit_inst(Op::Param, ValueType::Ptr64);
            pm.param_index = loc;
            val_lanes[arg_vid] = {pm.id};
        } else if (has_tag("air.intersection_function_table")) {
            const uint32_t loc = arg_loc_idx.count(ai) ? arg_loc_idx[ai] : next_const_slot++;
            next_const_slot = std::max(next_const_slot, loc + 1u);
            BindingInfo bb{};
            bb.arg_index = ai;
            bb.kind = BindingKind::IntersectionFunctionTable;
            bb.slot = loc;
            bb.type = ValueType::Ptr64;
            out_fn->bindings.push_back(std::move(bb));
            Inst& pm = emit_inst(Op::Param, ValueType::Ptr64);
            pm.param_index = loc;
            val_lanes[arg_vid] = {pm.id};
        } else if (has_tag("air.acceleration_structure") ||
                   has_tag("air.primitive_acceleration_structure") ||
                   has_tag("air.instance_acceleration_structure")) {
            const uint32_t loc = arg_loc_idx.count(ai) ? arg_loc_idx[ai] : next_const_slot++;
            next_const_slot = std::max(next_const_slot, loc + 1u);
            BindingInfo bb{};
            bb.arg_index = ai;
            bb.kind = BindingKind::AccelerationStructure;
            bb.slot = loc;
            bb.type = ValueType::Ptr64;
            out_fn->bindings.push_back(std::move(bb));
            Inst& pm = emit_inst(Op::Param, ValueType::Ptr64);
            pm.param_index = loc;
            val_lanes[arg_vid] = {pm.id};
        } else if (arg_is_imageblock.count(ai) || has_tag("air.imageblock_data") ||
                   has_tag("air.imageblock_master")) {
            const bool is_exp = arg_imageblock_explicit.count(ai) != 0u ||
                                has_tag("air.imageblock_data") || has_tag("air.imageblock_master");
            const uint32_t ib_sz = arg_type_size.count(ai) ? arg_type_size[ai] : (is_exp ? 16u : 0u);
            if (is_exp) {
                out_fn->uses_imageblock = true;
                out_fn->imageblock_bytes_per_sample =
                    std::max(out_fn->imageblock_bytes_per_sample, ib_sz);
            }
            BindingInfo ibb{};
            ibb.arg_index = ai;
            ibb.kind = BindingKind::Imageblock;
            ibb.slot = 0u;
            ibb.type = ValueType::Ptr64;
            ibb.byte_stride = ib_sz;
            if (arg_rog_idx.count(ai)) {
                ibb.rog_index = static_cast<int32_t>(arg_rog_idx[ai]);
                out_fn->uses_rog_attachment = true;
            }
            out_fn->bindings.push_back(std::move(ibb));
            imageblock_ptrs[arg_vid] = ImageblockPtr{};
            std::vector<uint32_t> ls(std::max(1u, lanes), zero_const(ValueType::Ptr64));
            val_lanes[arg_vid] = std::move(ls);
        } else if (has_tag("air.position") && out_fn->stage == ShaderStage::Fragment) {
            std::vector<uint32_t> ls;
            for (uint32_t l = 0; l < lanes; ++l) {
                Inst& sv = emit_inst(Op::SysValue, ValueType::F32);
                sv.sysval = (l == 0u) ? SysValueKind::FragCoordX
                          : (l == 1u) ? SysValueKind::FragCoordY
                          : (l == 2u) ? SysValueKind::FragCoordZ
                                      : SysValueKind::FragCoordW;
                ls.push_back(sv.id);
            }
            val_lanes[arg_vid] = std::move(ls);
        } else if (has_tag("air.point_coord") && out_fn->stage == ShaderStage::Fragment) {
            out_fn->uses_point_coord = true;
            std::vector<uint32_t> ls;
            for (uint32_t l = 0; l < lanes; ++l) {
                Inst& sv = emit_inst(Op::SysValue, ValueType::F32);
                sv.sysval = (l == 0u) ? SysValueKind::PointCoordX : SysValueKind::PointCoordY;
                ls.push_back(sv.id);
            }
            val_lanes[arg_vid] = std::move(ls);
        } else if (has_tag("air.front_facing") && out_fn->stage == ShaderStage::Fragment) {
            Inst& sv = emit_inst(Op::SysValue, ValueType::U32);
            sv.sysval = SysValueKind::FrontFacing;
            val_lanes[arg_vid] = {sv.id};
        } else if (has_tag("air.render_target") && out_fn->stage == ShaderStage::Fragment) {
            const uint32_t rt_slot = arg_rt_idx.count(ai) ? arg_rt_idx[ai] : 0u;
            if (arg_rog_idx.count(ai)) {
                out_fn->uses_rog_attachment = true;
            }
            const size_t cf_idx = out_fn->insts.size();
            const uint32_t cf_id = emit_inst(Op::ColorFetch, st).id;
            out_fn->insts[cf_idx].slot = static_cast<uint8_t>(rt_slot & 0x7u);
            std::vector<uint32_t> ls;
            std::array<uint32_t, 4> defs{};
            const uint32_t emit_lanes = std::min<uint32_t>(4u, std::max<uint32_t>(1u, lanes));
            for (uint32_t c = 0u; c < 4u; ++c) {
                Inst& mv = emit_inst(Op::Mov, st);
                mv.operands = {cf_id};
                defs[c] = mv.id;
                if (c < emit_lanes) ls.push_back(mv.id);
            }
            while (ls.size() < lanes) ls.push_back(zero_const(st));
            if (cf_idx < out_fn->insts.size() && out_fn->insts[cf_idx].id == cf_id) {
                out_fn->insts[cf_idx].vector_defs = defs;
            }
            val_lanes[arg_vid] = std::move(ls);
        } else if (has_tag("air.texture")) {
            const uint32_t loc = arg_loc_idx.count(ai) ? arg_loc_idx[ai] : next_tex_slot++;
            next_tex_slot = std::max(next_tex_slot, loc + 1u);
            const bool is_rw = arg_is_rw_tex.count(ai) != 0u;
            BindingInfo tb{};
            tb.arg_index = ai;
            tb.kind = is_rw ? BindingKind::RwTexture : BindingKind::Texture2D;
            tb.slot = loc;
            tb.type = ValueType::Ptr64;
            if (arg_rog_idx.count(ai)) {
                tb.rog_index = static_cast<int32_t>(arg_rog_idx[ai]);
                out_fn->uses_rog_buffer = true;
            }
            out_fn->bindings.push_back(std::move(tb));
            Inst& p = emit_inst(Op::ConstU32, ValueType::Ptr64);
            p.imm_bits = loc;
            val_lanes[arg_vid] = {p.id};
        } else if (has_tag("air.sampler")) {
            const uint32_t loc = arg_loc_idx.count(ai) ? arg_loc_idx[ai] : next_samp_slot++;
            next_samp_slot = std::max(next_samp_slot, loc + 1u);
            out_fn->bindings.push_back(BindingInfo{ai, BindingKind::Sampler, loc, ValueType::Ptr64, ""});
            Inst& p = emit_inst(Op::ConstU32, ValueType::Ptr64);
            p.imm_bits = loc;
            val_lanes[arg_vid] = {p.id};
        } else if (has_tag("air.patch_input")) {
            if (st == ValueType::Ptr64) {
                const uint32_t loc = arg_loc_idx.count(ai) ? arg_loc_idx[ai] : next_const_slot++;
                next_const_slot = std::max(next_const_slot, loc + 1u);
                BindingInfo bb{};
                bb.arg_index = ai;
                bb.kind = BindingKind::Buffer;
                bb.slot = loc;
                bb.type = ValueType::Ptr64;
                bb.name = generated_name;
                out_fn->bindings.push_back(std::move(bb));
                Inst& pm = emit_inst(Op::Param, ValueType::Ptr64);
                pm.param_index = loc;
                val_lanes[arg_vid] = {pm.id};
            } else {
                const uint32_t num_vslots = std::max<uint32_t>(1u, (lanes + 3u) >> 2u);
                const uint32_t vslot = arg_loc_idx.count(ai) ? arg_loc_idx[ai] : next_vfd_slot;
                if (!arg_loc_idx.count(ai)) next_vfd_slot += num_vslots;
                next_vfd_slot = std::max(next_vfd_slot, vslot + num_vslots);
                out_fn->bindings.push_back(BindingInfo{ai, BindingKind::StageIn, vslot, st, generated_name});
                std::vector<uint32_t> ls;
                for (uint32_t l = 0; l < lanes; ++l) {
                    Inst& si = emit_inst(Op::StageInput, st);
                    si.slot = static_cast<uint8_t>(vslot + (l >> 2u));
                    si.comp = static_cast<uint8_t>(l & 3u);
                    ls.push_back(si.id);
                }
                out_fn->num_vfd_inputs = std::max(out_fn->num_vfd_inputs, vslot + num_vslots);
                val_lanes[arg_vid] = std::move(ls);
            }
        } else if (has_tag("air.stage_in") && out_fn->stage != ShaderStage::Vertex &&
                   out_fn->stage != ShaderStage::Fragment) {
            // Compute / Tile [[stage_in]] attribute: record BindingKind::StageIn and bind via Op::Param.
            const uint32_t pslot = arg_loc_idx.count(ai) ? arg_loc_idx[ai] : next_const_slot++;
            next_const_slot = std::max(next_const_slot, pslot + 1u);
            out_fn->bindings.push_back(BindingInfo{ai, BindingKind::StageIn, pslot, st, generated_name});
            std::vector<uint32_t> ls;
            for (uint32_t l = 0; l < lanes; ++l) {
                Inst& pm = emit_inst(Op::Param, st);
                pm.param_index = (st == ValueType::Ptr64) ? pslot : (pslot * 4u + l);
                ls.push_back(pm.id);
            }
            val_lanes[arg_vid] = std::move(ls);
        } else if (out_fn->stage == ShaderStage::Fragment &&
                   (has_tag("air.interpolant") ||
                    (st == ValueType::Ptr64 && has_tag("air.fragment_input") &&
                     !has_tag("air.buffer")))) {
            uint32_t slot = next_vpc_in_slot;
            if (!generated_name.empty()) {
                auto rit = opts.varying_name_to_slot.find(generated_name);
                if (rit != opts.varying_name_to_slot.end()) {
                    slot = rit->second;
                } else {
                    next_vpc_in_slot += 1u;
                }
            } else if (arg_loc_idx.count(ai)) {
                slot = arg_loc_idx[ai];
            } else {
                next_vpc_in_slot += 1u;
            }
            out_fn->bindings.push_back(BindingInfo{ai, BindingKind::StageIn, slot, ValueType::F32, generated_name});
            interpolant_slot_of[arg_vid] = slot;
            Inst& p = emit_inst(Op::ConstU32, ValueType::Ptr64);
            p.imm_bits = slot;
            val_lanes[arg_vid] = {p.id};
        } else if (has_tag("air.buffer") || st == ValueType::Ptr64) {
            const TypeDesc* arg_pt = local_mod.get_type(arg_ty);
            const uint32_t md_as = arg_addr_space.count(ai)
                                       ? arg_addr_space[ai]
                                       : ((arg_pt && arg_pt->kind == TypeDesc::Kind::Pointer) ? arg_pt->addrspace : 1u);
            if (md_as == 3u) {
                // Metal `threadgroup` (LLVM addrspace 3) resides in Adreno on-chip local memory
                // (offset 0, addressed via Cat6 `ldl`/`stl`), never a global device buffer binding.
                if (out_fn->stage == ShaderStage::Tile) {
                    out_fn->uses_tile_threadgroup_mem = true;
                }
                Inst& lm0 = emit_inst(Op::ConstU32, ValueType::U32);
                lm0.imm_bits = 0u;
                val_lanes[arg_vid] = {lm0.id};
            } else {
                const uint32_t loc = arg_loc_idx.count(ai) ? arg_loc_idx[ai] : next_const_slot++;
                next_const_slot = std::max(next_const_slot, loc + 1u);
                BindingInfo bb{};
                bb.arg_index = ai;
                bb.kind = BindingKind::Buffer;
                bb.slot = loc;
                bb.type = ValueType::Ptr64;
                bb.addr_space = md_as;
                if (arg_rog_idx.count(ai)) {
                    bb.rog_index = static_cast<int32_t>(arg_rog_idx[ai]);
                    out_fn->uses_rog_buffer = true;
                }
                out_fn->bindings.push_back(std::move(bb));
                Inst& pm = emit_inst(Op::Param, ValueType::Ptr64);
                pm.param_index = loc;
                val_lanes[arg_vid] = {pm.id};
            }
        } else if (out_fn->stage == ShaderStage::Vertex) {
            const uint32_t num_vslots = std::max<uint32_t>(1u, (lanes + 3u) >> 2u);
            const uint32_t vslot = arg_loc_idx.count(ai) ? arg_loc_idx[ai] : next_vfd_slot;
            if (!arg_loc_idx.count(ai)) next_vfd_slot += num_vslots;
            next_vfd_slot = std::max(next_vfd_slot, vslot + num_vslots);
            out_fn->bindings.push_back(BindingInfo{ai, BindingKind::StageIn, vslot, st, generated_name});
            std::vector<uint32_t> ls;
            for (uint32_t l = 0; l < lanes; ++l) {
                Inst& si = emit_inst(Op::StageInput, st);
                si.slot = static_cast<uint8_t>(vslot + (l >> 2u));
                si.comp = static_cast<uint8_t>(l & 3u);
                ls.push_back(si.id);
            }
            out_fn->num_vfd_inputs = std::max(out_fn->num_vfd_inputs, vslot + num_vslots);
            val_lanes[arg_vid] = std::move(ls);
        } else if (out_fn->stage == ShaderStage::Fragment &&
                   (has_tag("air.fragment_input") || !has_tag("air.buffer"))) {
            const uint32_t num_slots = std::max<uint32_t>(1u, (lanes + 3u) >> 2u);
            uint32_t slot = next_vpc_in_slot;
            if (!generated_name.empty()) {
                auto rit = opts.varying_name_to_slot.find(generated_name);
                if (rit != opts.varying_name_to_slot.end()) {
                    slot = rit->second;
                } else {
                    next_vpc_in_slot += num_slots;
                }
            } else if (arg_loc_idx.count(ai)) {
                slot = arg_loc_idx[ai];
            } else {
                next_vpc_in_slot += num_slots;
            }
            out_fn->bindings.push_back(BindingInfo{ai, BindingKind::StageIn, slot, st, generated_name});
            std::vector<uint32_t> ls;
            for (uint32_t l = 0; l < lanes; ++l) {
                Inst& si = emit_inst(Op::StageInput, st);
                si.slot = static_cast<uint8_t>(slot + (l >> 2u));
                si.comp = static_cast<uint8_t>(l & 3u);
                si.flag = arg_flat[ai];
                si.noperspective = arg_noperspective[ai];
                ls.push_back(si.id);
            }
            val_lanes[arg_vid] = std::move(ls);
        } else {
            const uint32_t pslot = next_const_slot++;
            std::vector<uint32_t> ls;
            for (uint32_t l = 0; l < lanes; ++l) {
                Inst& pm = emit_inst(Op::Param, st);
                pm.param_index = pslot * 4u + l;
                ls.push_back(pm.id);
            }
            val_lanes[arg_vid] = std::move(ls);
        }
    }

    // Assign inline `@__air_sampler_state*` globals after explicit argument samplers,
    // deduplicating identical 64-bit sampler descriptors so shaders with many constexpr
    // samplers stay well inside Adreno's 16-slot hardware sampler limit.
    std::unordered_map<uint64_t, uint32_t> inline_bits_to_slot;
    for (const auto& g : local_mod.globals) {
        if (g.name.find("sampler_state") != std::string::npos) {
            uint64_t bits = 0ull;
            if (auto git = static_globals.global_mem.find(g.value_id);
                git != static_globals.global_mem.end() && git->second.size() >= 8u) {
                std::memcpy(&bits, git->second.data(), sizeof(uint64_t));
            }
            if (auto dit = inline_bits_to_slot.find(bits); dit != inline_bits_to_slot.end()) {
                inline_sampler_slots[g.value_id] = dit->second;
            } else {
                const uint32_t slot = next_samp_slot++;
                inline_bits_to_slot[bits] = slot;
                inline_sampler_slots[g.value_id] = slot;
                BindingInfo sb{};
                sb.arg_index = 0xffffffffu;
                sb.kind = BindingKind::Sampler;
                sb.slot = slot;
                sb.type = ValueType::Ptr64;
                sb.name = g.name;
                sb.is_inline = true;
                sb.inline_bits = bits;
                out_fn->bindings.push_back(std::move(sb));
            }
        }
    }
    } // end if (!inline_ctx)

    // Track sampler-id constants / read-samplers / function pointers and propagate through Phi / Cast / Select.
    std::unordered_map<uint32_t, uint32_t> texture_slot_of;
    std::unordered_set<uint32_t> rw_texture_vids;
    std::unordered_map<uint32_t, uint32_t> sampler_slot_of;
    std::unordered_map<uint32_t, std::string> func_name_of;
    using AggSlotMap = std::unordered_map<uint32_t, std::unordered_map<uint32_t, uint32_t>>;
    AggSlotMap agg_tex_slots;
    AggSlotMap agg_samp_slots;
    AggSlotMap agg_isamp_slots;
    if (inline_ctx) {
        for (const auto& [ai, slot] : inline_ctx->arg_tex_slots) {
            texture_slot_of[arg_base_val + ai] = slot;
        }
        for (const auto& [ai, slot] : inline_ctx->arg_samp_slots) {
            sampler_slot_of[arg_base_val + ai] = slot;
        }
        for (const auto& [ai, slot] : inline_ctx->arg_inline_samp_slots) {
            inline_sampler_slots[arg_base_val + ai] = slot;
        }
        for (const auto& [ai, sub] : inline_ctx->arg_agg_tex_slots) {
            agg_tex_slots[arg_base_val + ai] = sub;
        }
        for (const auto& [ai, sub] : inline_ctx->arg_agg_samp_slots) {
            agg_samp_slots[arg_base_val + ai] = sub;
        }
        for (const auto& [ai, sub] : inline_ctx->arg_agg_isamp_slots) {
            agg_isamp_slots[arg_base_val + ai] = sub;
        }
        for (const auto& [ai, fname] : inline_ctx->arg_func_names) {
            func_name_of[arg_base_val + ai] = fname;
        }
        for (const auto& [ai, ibp] : inline_ctx->arg_imageblock_ptrs) {
            imageblock_ptrs[arg_base_val + ai] = ibp;
        }
        for (const auto& [ai, islot] : inline_ctx->arg_interp_slots) {
            interpolant_slot_of[arg_base_val + ai] = islot;
        }
    } else {
        for (const auto& b : out_fn->bindings) {
            if (b.kind == BindingKind::Texture2D || b.kind == BindingKind::RwTexture) {
                texture_slot_of[arg_base_val + b.arg_index] = b.slot;
                if (b.kind == BindingKind::RwTexture) {
                    rw_texture_vids.insert(arg_base_val + b.arg_index);
                }
            }
            if (b.kind == BindingKind::Sampler && !b.is_inline && b.arg_index != 0xffffffffu) {
                sampler_slot_of[arg_base_val + b.arg_index] = b.slot;
            }
        }
        if (out_fn->stage == ShaderStage::Fragment && out_fn->uses_rog_buffer) {
            emit_inst(Op::RogLock, ValueType::Void);
        }
    }
    // Unwrap CE_CAST / CE_GEP constant expressions wrapping `@__air_sampler_state*` globals
    // (Apple AIR bitcode wraps `[2 x i64] addrspace(2)*` inline samplers in `CST_CODE_CE_CAST`
    // before passing them to `@air.sample_texture_2d/3d` or helper functions).
    if (!inline_sampler_slots.empty()) {
        const std::unordered_map<uint32_t, GlobalPtr> empty_ptrs{};
        for (uint32_t vid = 0; vid < values.size(); ++vid) {
            if (values[vid].kind == BcModule::ValKind::Const && !inline_sampler_slots.count(vid)) {
                GlobalPtr gp{};
                if (resolve_global_ptr_const(local_mod, values, empty_ptrs, vid, &gp)) {
                    if (auto it = inline_sampler_slots.find(gp.gvid); it != inline_sampler_slots.end()) {
                        inline_sampler_slots[vid] = it->second;
                    }
                }
            }
        }
    }
    // Fixed-point propagation of texture/sampler argument slots across PHI / Cast / Select / Aggregate ops
    // (including per-flat-lane aggregate tracking for structs with textures/samplers at index > 0).
    auto compute_agg_flat_off = [&](uint32_t start_ty, const uint64_t* idxs, size_t count) -> uint32_t {
        uint32_t ty = start_ty;
        uint32_t flat_off = 0u;
        for (size_t k = 0u; k < count; ++k) {
            const uint32_t idx = static_cast<uint32_t>(idxs[k]);
            const TypeDesc* st = local_mod.get_type(ty);
            if (st && st->kind == TypeDesc::Kind::Struct) {
                for (uint32_t m = 0u; m < idx && m < st->members.size(); ++m) {
                    flat_off += local_mod.flat_lanes(st->members[m]);
                }
                if (idx < st->members.size()) ty = st->members[idx];
            } else if (st && st->kind == TypeDesc::Kind::Array) {
                flat_off += idx * local_mod.flat_lanes(st->pointee_or_elem);
                ty = st->pointee_or_elem;
            }
        }
        return flat_off;
    };
    auto copy_agg_submap = [](AggSlotMap& m, uint32_t dst_vid, uint32_t src_vid,
                              uint32_t shift) -> bool {
        auto sit = m.find(src_vid);
        if (sit == m.end() || sit->second.empty()) return false;
        // Copy snapshot in case insertion into `m` rehashes `sit`.
        const auto entries = sit->second;
        auto& dst = m[dst_vid];
        bool ch = false;
        for (const auto& [off, slot] : entries) {
            if (dst.emplace(off + shift, slot).second) ch = true;
        }
        return ch;
    };
    for (int pass = 0; pass < 6; ++pass) {
        bool changed = false;
        for (const BcBasicBlock& bb : bbs) {
            for (const BcInst& bi : bb.insts) {
                if (bi.op == BcInst::Opcode::Phi) {
                    if (!texture_slot_of.count(bi.val_id)) {
                        for (size_t k = 0; k + 1 < bi.ops.size(); k += 2) {
                            const uint32_t in_vid = static_cast<uint32_t>(bi.ops[k]);
                            auto it = texture_slot_of.find(in_vid);
                            if (it != texture_slot_of.end()) {
                                texture_slot_of[bi.val_id] = it->second;
                                changed = true;
                                break;
                            }
                        }
                    }
                    if (!sampler_slot_of.count(bi.val_id)) {
                        for (size_t k = 0; k + 1 < bi.ops.size(); k += 2) {
                            const uint32_t in_vid = static_cast<uint32_t>(bi.ops[k]);
                            auto it = sampler_slot_of.find(in_vid);
                            if (it != sampler_slot_of.end()) {
                                sampler_slot_of[bi.val_id] = it->second;
                                changed = true;
                                break;
                            }
                        }
                    }
                    if (!sampler_slot_of.count(bi.val_id) && !inline_sampler_slots.count(bi.val_id)) {
                        for (size_t k = 0; k + 1 < bi.ops.size(); k += 2) {
                            const uint32_t in_vid = static_cast<uint32_t>(bi.ops[k]);
                            auto it = inline_sampler_slots.find(in_vid);
                            if (it != inline_sampler_slots.end()) {
                                inline_sampler_slots[bi.val_id] = it->second;
                                changed = true;
                                break;
                            }
                        }
                    }
                    for (size_t k = 0; k + 1 < bi.ops.size(); k += 2) {
                        const uint32_t in_vid = static_cast<uint32_t>(bi.ops[k]);
                        if (copy_agg_submap(agg_tex_slots, bi.val_id, in_vid, 0u)) changed = true;
                        if (copy_agg_submap(agg_samp_slots, bi.val_id, in_vid, 0u)) changed = true;
                        if (copy_agg_submap(agg_isamp_slots, bi.val_id, in_vid, 0u)) changed = true;
                    }
                    if (!func_name_of.count(bi.val_id)) {
                        for (size_t k = 0; k + 1 < bi.ops.size(); k += 2) {
                            const uint32_t in_vid = static_cast<uint32_t>(bi.ops[k]);
                            if (in_vid < values.size() &&
                                values[in_vid].kind == BcModule::ValKind::Function &&
                                values[in_vid].index < local_mod.functions.size()) {
                                func_name_of[bi.val_id] =
                                    local_mod.functions[values[in_vid].index].name;
                                changed = true;
                                break;
                            }
                            if (auto it = func_name_of.find(in_vid); it != func_name_of.end()) {
                                func_name_of[bi.val_id] = it->second;
                                changed = true;
                                break;
                            }
                        }
                    }
                } else if (bi.op == BcInst::Opcode::Cast && !bi.ops.empty()) {
                    const uint32_t src_vid = static_cast<uint32_t>(bi.ops[0]);
                    if (!texture_slot_of.count(bi.val_id) && texture_slot_of.count(src_vid)) {
                        texture_slot_of[bi.val_id] = texture_slot_of[src_vid];
                        changed = true;
                    }
                    if (!sampler_slot_of.count(bi.val_id) && sampler_slot_of.count(src_vid)) {
                        sampler_slot_of[bi.val_id] = sampler_slot_of[src_vid];
                        changed = true;
                    }
                    if (!sampler_slot_of.count(bi.val_id) && !inline_sampler_slots.count(bi.val_id) &&
                        inline_sampler_slots.count(src_vid)) {
                        inline_sampler_slots[bi.val_id] = inline_sampler_slots[src_vid];
                        changed = true;
                    }
                    if (copy_agg_submap(agg_tex_slots, bi.val_id, src_vid, 0u)) changed = true;
                    if (copy_agg_submap(agg_samp_slots, bi.val_id, src_vid, 0u)) changed = true;
                    if (copy_agg_submap(agg_isamp_slots, bi.val_id, src_vid, 0u)) changed = true;
                    if (!func_name_of.count(bi.val_id)) {
                        if (src_vid < values.size() &&
                            values[src_vid].kind == BcModule::ValKind::Function &&
                            values[src_vid].index < local_mod.functions.size()) {
                            func_name_of[bi.val_id] =
                                local_mod.functions[values[src_vid].index].name;
                            changed = true;
                        } else if (auto it = func_name_of.find(src_vid); it != func_name_of.end()) {
                            func_name_of[bi.val_id] = it->second;
                            changed = true;
                        }
                    }
                } else if (bi.op == BcInst::Opcode::Select && bi.ops.size() >= 3u) {
                    const uint32_t tv = static_cast<uint32_t>(bi.ops[0]);
                    const uint32_t fv = static_cast<uint32_t>(bi.ops[1]);
                    if (!texture_slot_of.count(bi.val_id)) {
                        if (texture_slot_of.count(tv)) {
                            texture_slot_of[bi.val_id] = texture_slot_of[tv];
                            changed = true;
                        } else if (texture_slot_of.count(fv)) {
                            texture_slot_of[bi.val_id] = texture_slot_of[fv];
                            changed = true;
                        }
                    }
                    if (!sampler_slot_of.count(bi.val_id)) {
                        if (sampler_slot_of.count(tv)) {
                            sampler_slot_of[bi.val_id] = sampler_slot_of[tv];
                            changed = true;
                        } else if (sampler_slot_of.count(fv)) {
                            sampler_slot_of[bi.val_id] = sampler_slot_of[fv];
                            changed = true;
                        } else if (!inline_sampler_slots.count(bi.val_id)) {
                            if (inline_sampler_slots.count(tv)) {
                                inline_sampler_slots[bi.val_id] = inline_sampler_slots[tv];
                                changed = true;
                            } else if (inline_sampler_slots.count(fv)) {
                                inline_sampler_slots[bi.val_id] = inline_sampler_slots[fv];
                                changed = true;
                            }
                        }
                    }
                    for (uint32_t sv : {tv, fv}) {
                        if (copy_agg_submap(agg_tex_slots, bi.val_id, sv, 0u)) changed = true;
                        if (copy_agg_submap(agg_samp_slots, bi.val_id, sv, 0u)) changed = true;
                        if (copy_agg_submap(agg_isamp_slots, bi.val_id, sv, 0u)) changed = true;
                    }
                    if (!func_name_of.count(bi.val_id)) {
                        for (uint32_t sv : {tv, fv}) {
                            if (sv < values.size() &&
                                values[sv].kind == BcModule::ValKind::Function &&
                                values[sv].index < local_mod.functions.size()) {
                                func_name_of[bi.val_id] =
                                    local_mod.functions[values[sv].index].name;
                                changed = true;
                                break;
                            }
                            if (auto it = func_name_of.find(sv); it != func_name_of.end()) {
                                func_name_of[bi.val_id] = it->second;
                                changed = true;
                                break;
                            }
                        }
                    }
                } else if (bi.op == BcInst::Opcode::InsertVal && bi.ops.size() >= 2u) {
                    const uint32_t agg_vid = static_cast<uint32_t>(bi.ops[0]);
                    const uint32_t elt_vid = static_cast<uint32_t>(bi.ops[1]);
                    const uint32_t flat_off =
                        (bi.ops.size() > 2u)
                            ? compute_agg_flat_off(bi.type_id, &bi.ops[2], bi.ops.size() - 2u)
                            : 0u;
                    if (copy_agg_submap(agg_tex_slots, bi.val_id, agg_vid, 0u)) changed = true;
                    if (copy_agg_submap(agg_samp_slots, bi.val_id, agg_vid, 0u)) changed = true;
                    if (copy_agg_submap(agg_isamp_slots, bi.val_id, agg_vid, 0u)) changed = true;
                    if (copy_agg_submap(agg_tex_slots, bi.val_id, elt_vid, flat_off)) changed = true;
                    if (copy_agg_submap(agg_samp_slots, bi.val_id, elt_vid, flat_off)) changed = true;
                    if (copy_agg_submap(agg_isamp_slots, bi.val_id, elt_vid, flat_off)) changed = true;
                    if (auto it = texture_slot_of.find(elt_vid); it != texture_slot_of.end()) {
                        auto& m = agg_tex_slots[bi.val_id];
                        if (!m.count(flat_off) || m[flat_off] != it->second) {
                            m[flat_off] = it->second;
                            changed = true;
                        }
                    }
                    if (auto it = sampler_slot_of.find(elt_vid); it != sampler_slot_of.end()) {
                        auto& m = agg_samp_slots[bi.val_id];
                        if (!m.count(flat_off) || m[flat_off] != it->second) {
                            m[flat_off] = it->second;
                            changed = true;
                        }
                    } else if (auto it = inline_sampler_slots.find(elt_vid);
                               it != inline_sampler_slots.end()) {
                        auto& m = agg_isamp_slots[bi.val_id];
                        if (!m.count(flat_off) || m[flat_off] != it->second) {
                            m[flat_off] = it->second;
                            changed = true;
                        }
                    }
                    if (!texture_slot_of.count(bi.val_id)) {
                        if (texture_slot_of.count(elt_vid)) {
                            texture_slot_of[bi.val_id] = texture_slot_of[elt_vid];
                            changed = true;
                        } else if (texture_slot_of.count(agg_vid)) {
                            texture_slot_of[bi.val_id] = texture_slot_of[agg_vid];
                            changed = true;
                        }
                    }
                    if (!sampler_slot_of.count(bi.val_id)) {
                        if (sampler_slot_of.count(elt_vid)) {
                            sampler_slot_of[bi.val_id] = sampler_slot_of[elt_vid];
                            changed = true;
                        } else if (sampler_slot_of.count(agg_vid)) {
                            sampler_slot_of[bi.val_id] = sampler_slot_of[agg_vid];
                            changed = true;
                        } else if (!inline_sampler_slots.count(bi.val_id)) {
                            if (inline_sampler_slots.count(elt_vid)) {
                                inline_sampler_slots[bi.val_id] = inline_sampler_slots[elt_vid];
                                changed = true;
                            } else if (inline_sampler_slots.count(agg_vid)) {
                                inline_sampler_slots[bi.val_id] = inline_sampler_slots[agg_vid];
                                changed = true;
                            }
                        }
                    }
                } else if (bi.op == BcInst::Opcode::ExtractVal && bi.ops.size() >= 2u) {
                    const uint32_t agg_vid = static_cast<uint32_t>(bi.ops[0]);
                    const uint32_t agg_ty =
                        (agg_vid < values.size()) ? values[agg_vid].type_id : 0u;
                    const uint32_t flat_off =
                        compute_agg_flat_off(agg_ty, &bi.ops[1], bi.ops.size() - 1u);
                    const uint32_t take = std::max(1u, local_mod.flat_lanes(bi.type_id));
                    auto extract_agg_slice = [&](AggSlotMap& amap,
                                                 std::unordered_map<uint32_t, uint32_t>& direct_map,
                                                 bool allow_fallback_zero) {
                        if (auto ait = amap.find(agg_vid); ait != amap.end()) {
                            const auto entries = ait->second;
                            for (const auto& [off, slot] : entries) {
                                if (off >= flat_off && off < flat_off + take) {
                                    if (off == flat_off && !direct_map.count(bi.val_id)) {
                                        direct_map[bi.val_id] = slot;
                                        changed = true;
                                    }
                                    if (amap[bi.val_id].emplace(off - flat_off, slot).second) {
                                        changed = true;
                                    }
                                }
                            }
                        } else if (allow_fallback_zero && flat_off == 0u &&
                                   !direct_map.count(bi.val_id) && direct_map.count(agg_vid)) {
                            direct_map[bi.val_id] = direct_map[agg_vid];
                            changed = true;
                        }
                    };
                    extract_agg_slice(agg_tex_slots, texture_slot_of, true);
                    extract_agg_slice(agg_samp_slots, sampler_slot_of, true);
                    if (!sampler_slot_of.count(bi.val_id)) {
                        extract_agg_slice(agg_isamp_slots, inline_sampler_slots, true);
                    }
                }
            }
        }
        if (!changed) break;
    }

    // Compile-time constant-global pointers & folded integer constants for FC specialization.
    if (inline_ctx) {
        for (const auto& [ai, gp] : inline_ctx->arg_const_ptrs) {
            const_global_ptr[arg_base_val + ai] = gp;
        }
    }
    std::unordered_map<uint32_t, std::vector<uint64_t>> const_int_vals;
    if (inline_ctx) {
        for (const auto& [ai, ci] : inline_ctx->arg_const_ints) {
            const_int_vals[arg_base_val + ai] = ci;
        }
    }

    // Thread-local `alloca` (addrspace 0) scalarized register backing shared across inlined calls.
    std::vector<AllocaObj> owned_alloca_objs;
    std::vector<AllocaObj>& alloca_objs =
        (inline_ctx && inline_ctx->alloca_objs) ? *inline_ctx->alloca_objs : owned_alloca_objs;
    std::unordered_map<uint32_t, AllocaPtr> alloca_ptrs;
    if (inline_ctx) {
        for (const auto& [ai, ap] : inline_ctx->arg_alloca_ptrs) {
            alloca_ptrs[arg_base_val + ai] = ap;
        }
    }
    auto find_alloca_slot = [](AllocaObj& obj, int64_t off) noexcept -> AllocaSlot* {
        if (off < 0) return nullptr;
        const uint32_t uoff = static_cast<uint32_t>(off);
        for (auto& sl : obj.slots) {
            if (sl.off_bytes == uoff) return &sl;
        }
        return nullptr;
    };
    struct AllocaSlotRef {
        AllocaSlot* slot = nullptr;
        uint32_t sub_off = 0u;
    };
    auto find_alloca_slot_containing = [](AllocaObj& obj, int64_t off,
                                          uint32_t access_bw) noexcept -> AllocaSlotRef {
        if (off < 0) return {};
        const uint32_t uoff = static_cast<uint32_t>(off);
        for (auto& sl : obj.slots) {
            if (uoff >= sl.off_bytes && uoff + access_bw <= sl.off_bytes + sl.byte_width) {
                return AllocaSlotRef{&sl, uoff - sl.off_bytes};
            }
        }
        for (auto& sl : obj.slots) {
            if (sl.off_bytes == uoff) {
                return AllocaSlotRef{&sl, 0u};
            }
        }
        return {};
    };

    std::function<bool(uint32_t, std::vector<uint64_t>*, int)> resolve_const_ints_rec =
        [&](uint32_t vid, std::vector<uint64_t>* out_vals, int depth) -> bool {
        if (depth > 16) return false;
        if (auto it = const_int_vals.find(vid); it != const_int_vals.end()) {
            *out_vals = it->second;
            return true;
        }
        if (vid >= values.size() || values[vid].kind != BcModule::ValKind::Const) return false;
        const size_t ci = values[vid].index;
        if (ci >= local_mod.constants.size()) return false;
        const BcConst& bc = local_mod.constants[ci];
        if (!is_int_aggregate_type(local_mod, bc.type_id)) return false;
        const uint32_t bw = scalar_bit_width(local_mod, bc.type_id);
        const uint32_t n = local_mod.flat_lanes(bc.type_id);
        if (bc.kind == BcConst::Kind::Zero || bc.kind == BcConst::Kind::Undef) {
            out_vals->assign(n, 0ull);
            return true;
        }
        if (bc.kind == BcConst::Kind::Int) {
            out_vals->assign(n, bc.int_val & mask_for_bits(bw));
            return true;
        }
        if (bc.kind == BcConst::Kind::Data) {
            out_vals->clear();
            for (uint64_t ev : bc.elems) out_vals->push_back(ev & mask_for_bits(bw));
            return !out_vals->empty();
        }
        if (bc.kind == BcConst::Kind::Aggregate) {
            out_vals->clear();
            for (uint64_t ev : bc.elems) {
                std::vector<uint64_t> sub;
                if (!resolve_const_ints_rec(static_cast<uint32_t>(ev), &sub, depth + 1)) return false;
                out_vals->insert(out_vals->end(), sub.begin(), sub.end());
            }
            return !out_vals->empty();
        }
        return false;
    };

    auto resolve_const_ints = [&](uint32_t vid, std::vector<uint64_t>* out_vals) -> bool {
        return resolve_const_ints_rec(vid, out_vals, 0);
    };

    // Sign-extend i8 lanes (stored zero-extended in U16 half registers) from bit 7 to 16 bits
    // before signed comparisons, signed division/remainder, arithmetic right shift, and sitofp.
    auto sext_i8_lanes = [&](uint32_t vid, const std::vector<uint32_t>& raw_lanes,
                             uint32_t llvm_ty_id) -> std::vector<uint32_t> {
        if (scalar_bit_width(local_mod, llvm_ty_id) != 8u || raw_lanes.empty()) return raw_lanes;
        std::vector<uint64_t> ci;
        if (resolve_const_ints(vid, &ci) && ci.size() >= raw_lanes.size()) {
            std::vector<uint32_t> out(raw_lanes.size());
            for (size_t k = 0; k < raw_lanes.size(); ++k) {
                const uint16_t sx = static_cast<uint16_t>(
                    static_cast<int16_t>(static_cast<int8_t>(ci[k] & 0xffull)));
                Inst& c = emit_inst(Op::ConstU32, ValueType::U16);
                c.imm_bits = sx;
                out[k] = c.id;
            }
            return out;
        }
        uint32_t sh8_id = 0u;
        {
            Inst& sc = emit_inst(Op::ConstU32, ValueType::U16);
            sc.imm_bits = 8u;
            sh8_id = sc.id;
        }
        std::vector<uint32_t> out(raw_lanes.size());
        for (size_t k = 0; k < raw_lanes.size(); ++k) {
            uint32_t sl_id = 0u;
            {
                Inst& sl = emit_inst(Op::Shl, ValueType::U16);
                sl.operands = {raw_lanes[k], sh8_id};
                sl_id = sl.id;
            }
            Inst& sr = emit_inst(Op::AShr, ValueType::U16);
            sr.operands = {sl_id, sh8_id};
            out[k] = sr.id;
        }
        return out;
    };

    auto record_const_int_lanes = [&](uint32_t vid, uint32_t ty_id, const std::vector<uint64_t>& vals) {
        const uint32_t bw = scalar_bit_width(local_mod, ty_id);
        const uint64_t m = mask_for_bits(bw);
        std::vector<uint32_t> lane_ids;
        std::vector<uint64_t> masked;
        lane_ids.reserve(vals.size());
        masked.reserve(vals.size());
        for (uint64_t v : vals) {
            const uint64_t mv = v & m;
            Inst& ci = emit_inst(Op::ConstU32, local_mod.scalar_snap_type(ty_id));
            ci.imm_bits = mv;
            lane_ids.push_back(ci.id);
            masked.push_back(mv);
        }
        val_lanes[vid] = std::move(lane_ids);
        const_int_vals[vid] = std::move(masked);
    };

    // Helper to extract scalar integer constant values for GEP offset folding.
    auto get_const_i64 = [&](uint32_t vid, int64_t* out_val) -> bool {
        std::vector<uint64_t> iv;
        if (!resolve_const_ints(vid, &iv) || iv.empty()) return false;
        const uint32_t ty = (vid < values.size()) ? values[vid].type_id : 0u;
        const uint32_t bw = scalar_bit_width(local_mod, ty);
        *out_val = sext_from_bits(iv[0], bw);
        return true;
    };

    // Pre-lowering SCCP / CFG reachability pass:
    // Fold compile-time constants (function constants, constant globals, constant inline args)
    // and mark only reachable basic blocks BEFORE PHI setup and lowering. This avoids lowering
    // and inlining dead FC branches (e.g. QuartzCore's 12x `apply_color_opcode_noinline` blocks
    // when `fc_generic == 0`) and reduces per-pipeline compile time by >20x.
    std::vector<bool> bb_pre_reachable(bbs.size(), false);
    std::unordered_map<uint32_t, GlobalPtr> pre_const_ptr = const_global_ptr;
    std::unordered_map<uint32_t, std::vector<uint64_t>> pre_const_int = const_int_vals;
    std::unordered_set<uint32_t> pre_int_overdefined;
    std::unordered_set<uint32_t> pre_ptr_overdefined;
    if (!bbs.empty()) {
        std::function<bool(uint32_t, std::vector<uint64_t>*, int)> pre_resolve_ints_rec =
            [&](uint32_t vid, std::vector<uint64_t>* out_vals, int depth) -> bool {
            if (depth > 16 || pre_int_overdefined.count(vid)) return false;
            if (auto it = pre_const_int.find(vid); it != pre_const_int.end()) {
                *out_vals = it->second;
                return true;
            }
            if (vid >= values.size() || values[vid].kind != BcModule::ValKind::Const) return false;
            const size_t ci = values[vid].index;
            if (ci >= local_mod.constants.size()) return false;
            const BcConst& bc = local_mod.constants[ci];
            if (!is_int_aggregate_type(local_mod, bc.type_id)) return false;
            const uint32_t bw = scalar_bit_width(local_mod, bc.type_id);
            const uint32_t n = local_mod.flat_lanes(bc.type_id);
            if (bc.kind == BcConst::Kind::Zero || bc.kind == BcConst::Kind::Undef) {
                out_vals->assign(n, 0ull);
                return true;
            }
            if (bc.kind == BcConst::Kind::Int) {
                out_vals->assign(n, bc.int_val & mask_for_bits(bw));
                return true;
            }
            if (bc.kind == BcConst::Kind::Data) {
                out_vals->clear();
                for (uint64_t ev : bc.elems) out_vals->push_back(ev & mask_for_bits(bw));
                return !out_vals->empty();
            }
            if (bc.kind == BcConst::Kind::Aggregate) {
                out_vals->clear();
                for (uint64_t ev : bc.elems) {
                    std::vector<uint64_t> sub;
                    if (!pre_resolve_ints_rec(static_cast<uint32_t>(ev), &sub, depth + 1)) return false;
                    out_vals->insert(out_vals->end(), sub.begin(), sub.end());
                }
                return !out_vals->empty();
            }
            return false;
        };
        auto pre_resolve_ints = [&](uint32_t vid, std::vector<uint64_t>* out_vals) -> bool {
            return pre_resolve_ints_rec(vid, out_vals, 0);
        };
        auto pre_get_i64 = [&](uint32_t vid, int64_t* out_val) -> bool {
            std::vector<uint64_t> iv;
            if (!pre_resolve_ints(vid, &iv) || iv.empty()) return false;
            const uint32_t ty = (vid < values.size()) ? values[vid].type_id : 0u;
            const uint32_t bw = scalar_bit_width(local_mod, ty);
            *out_val = sext_from_bits(iv[0], bw);
            return true;
        };
        auto pre_resolve_ptr = [&](uint32_t vid, GlobalPtr* out_gp) -> bool {
            if (pre_ptr_overdefined.count(vid)) return false;
            return resolve_global_ptr_const(local_mod, values, pre_const_ptr, vid, out_gp);
        };

        bb_pre_reachable[0] = true;
        bool converged = false;
        for (int iter = 0; iter < 64; ++iter) {
            bool changed = false;
            auto set_pre_int = [&](uint32_t vid, uint32_t ty_id, std::vector<uint64_t> vals) {
                if (pre_int_overdefined.count(vid)) return;
                if (is_int_or_int_vec_type(local_mod, ty_id)) {
                    const uint64_t m = mask_for_bits(scalar_bit_width(local_mod, ty_id));
                    for (uint64_t& v : vals) v &= m;
                }
                auto it = pre_const_int.find(vid);
                if (it == pre_const_int.end()) {
                    pre_const_int.emplace(vid, std::move(vals));
                    changed = true;
                } else if (it->second != vals) {
                    pre_const_int.erase(it);
                    pre_int_overdefined.insert(vid);
                    changed = true;
                }
            };
            auto clear_pre_int = [&](uint32_t vid) {
                if (pre_const_int.erase(vid) > 0u) {
                    pre_int_overdefined.insert(vid);
                    changed = true;
                } else if (pre_int_overdefined.insert(vid).second) {
                    changed = true;
                }
            };
            auto set_pre_ptr = [&](uint32_t vid, GlobalPtr gp) {
                if (pre_ptr_overdefined.count(vid)) return;
                auto it = pre_const_ptr.find(vid);
                if (it == pre_const_ptr.end()) {
                    pre_const_ptr.emplace(vid, gp);
                    changed = true;
                } else if (it->second.gvid != gp.gvid || it->second.off != gp.off) {
                    pre_const_ptr.erase(it);
                    pre_ptr_overdefined.insert(vid);
                    changed = true;
                }
            };
            auto clear_pre_ptr = [&](uint32_t vid) {
                if (pre_const_ptr.erase(vid) > 0u) {
                    pre_ptr_overdefined.insert(vid);
                    changed = true;
                } else if (pre_ptr_overdefined.insert(vid).second) {
                    changed = true;
                }
            };
            auto mark_bb = [&](uint32_t target_bb) {
                if (target_bb < bb_pre_reachable.size() && !bb_pre_reachable[target_bb]) {
                    bb_pre_reachable[target_bb] = true;
                    changed = true;
                }
            };

            for (size_t b_idx = 0; b_idx < bbs.size(); ++b_idx) {
                if (!bb_pre_reachable[b_idx]) continue;
                for (const BcInst& bi : bbs[b_idx].insts) {
                    switch (bi.op) {
                    case BcInst::Opcode::Phi: {
                        const bool is_int_ty = is_int_or_int_vec_type(local_mod, bi.type_id);
                        const TypeDesc* ptd = local_mod.get_type(bi.type_id);
                        const bool is_ptr_ty = (ptd && ptd->kind == TypeDesc::Kind::Pointer);
                        if (is_int_ty && !pre_int_overdefined.count(bi.val_id)) {
                            bool have = false;
                            bool conflict = false;
                            std::vector<uint64_t> common;
                            for (size_t k = 0; k + 1 < bi.ops.size(); k += 2) {
                                const uint32_t pred_bb = static_cast<uint32_t>(bi.ops[k + 1]);
                                if (pred_bb >= bb_pre_reachable.size() || !bb_pre_reachable[pred_bb]) {
                                    continue;
                                }
                                std::vector<uint64_t> iv;
                                if (!pre_resolve_ints(static_cast<uint32_t>(bi.ops[k]), &iv)) {
                                    conflict = true;
                                    break;
                                }
                                if (!have) {
                                    common = std::move(iv);
                                    have = true;
                                } else if (common != iv) {
                                    conflict = true;
                                    break;
                                }
                            }
                            if (conflict) clear_pre_int(bi.val_id);
                            else if (have) set_pre_int(bi.val_id, bi.type_id, std::move(common));
                        } else if (is_ptr_ty && !pre_ptr_overdefined.count(bi.val_id)) {
                            bool have = false;
                            bool conflict = false;
                            GlobalPtr common{};
                            for (size_t k = 0; k + 1 < bi.ops.size(); k += 2) {
                                const uint32_t pred_bb = static_cast<uint32_t>(bi.ops[k + 1]);
                                if (pred_bb >= bb_pre_reachable.size() || !bb_pre_reachable[pred_bb]) {
                                    continue;
                                }
                                GlobalPtr gp{};
                                if (!pre_resolve_ptr(static_cast<uint32_t>(bi.ops[k]), &gp)) {
                                    conflict = true;
                                    break;
                                }
                                if (!have) {
                                    common = gp;
                                    have = true;
                                } else if (common.gvid != gp.gvid || common.off != gp.off) {
                                    conflict = true;
                                    break;
                                }
                            }
                            if (conflict) clear_pre_ptr(bi.val_id);
                            else if (have) set_pre_ptr(bi.val_id, common);
                        }
                        break;
                    }
                    case BcInst::Opcode::BinOp: {
                        if (bi.ops.size() < 2u || !is_int_or_int_vec_type(local_mod, bi.type_id) ||
                            bi.subop > 12u) {
                            break;
                        }
                        std::vector<uint64_t> ci0, ci1;
                        const bool has0 = pre_resolve_ints(static_cast<uint32_t>(bi.ops[0]), &ci0);
                        const bool has1 = pre_resolve_ints(static_cast<uint32_t>(bi.ops[1]), &ci1);
                        const uint32_t bw = scalar_bit_width(local_mod, bi.type_id);
                        const uint64_t all_ones = mask_for_bits(bw);
                        if (has0 && has1) {
                            const size_t n = std::min(ci0.size(), ci1.size());
                            std::vector<uint64_t> folded(n);
                            for (size_t k = 0; k < n; ++k) {
                                folded[k] = eval_int_binop(bi.subop, ci0[k], ci1[k], bw);
                            }
                            set_pre_int(bi.val_id, bi.type_id, std::move(folded));
                        } else if (has0 || has1) {
                            // Short-circuit constant-FC algebraic identities even when the other
                            // operand is a runtime value: `and(0, x) -> 0`, `or(all1, x) -> all1`,
                            // `mul(0, x) -> 0`. Prunes dead FC-guarded blocks before inlining.
                            const std::vector<uint64_t>& known = has0 ? ci0 : ci1;
                            const bool is_all_zero =
                                !known.empty() &&
                                std::all_of(known.begin(), known.end(),
                                            [](uint64_t v) { return v == 0ull; });
                            const bool is_all_ones =
                                !known.empty() &&
                                std::all_of(known.begin(), known.end(),
                                            [&](uint64_t v) { return (v & all_ones) == all_ones; });
                            if ((bi.subop == 10u || bi.subop == 2u) && is_all_zero) {
                                set_pre_int(bi.val_id, bi.type_id,
                                            std::vector<uint64_t>(known.size(), 0ull));
                            } else if (bi.subop == 11u && is_all_ones) {
                                set_pre_int(bi.val_id, bi.type_id,
                                            std::vector<uint64_t>(known.size(), all_ones));
                            } else if (pre_const_int.count(bi.val_id)) {
                                clear_pre_int(bi.val_id);
                            }
                        } else if (pre_const_int.count(bi.val_id)) {
                            clear_pre_int(bi.val_id);
                        }
                        break;
                    }
                    case BcInst::Opcode::Cast: {
                        if (bi.ops.empty()) break;
                        const uint32_t src_vid = static_cast<uint32_t>(bi.ops[0]);
                        if (bi.subop == 11u) {
                            GlobalPtr gp{};
                            if (pre_resolve_ptr(src_vid, &gp)) set_pre_ptr(bi.val_id, gp);
                            else if (pre_const_ptr.count(bi.val_id)) clear_pre_ptr(bi.val_id);
                        }
                        if (is_int_or_int_vec_type(local_mod, bi.type_id) &&
                            (bi.subop <= 2u || bi.subop == 11u)) {
                            std::vector<uint64_t> src_ints;
                            if (pre_resolve_ints(src_vid, &src_ints)) {
                                const uint32_t src_ty = (src_vid < values.size()) ? values[src_vid].type_id : 0u;
                                const uint32_t src_bw = scalar_bit_width(local_mod, src_ty);
                                const uint32_t dst_bw = scalar_bit_width(local_mod, bi.type_id);
                                const uint64_t dm = mask_for_bits(dst_bw);
                                std::vector<uint64_t> folded(src_ints.size());
                                for (size_t k = 0; k < src_ints.size(); ++k) {
                                    if (bi.subop == 2u) {
                                        folded[k] = static_cast<uint64_t>(sext_from_bits(src_ints[k], src_bw)) & dm;
                                    } else {
                                        folded[k] = (src_ints[k] & mask_for_bits(src_bw)) & dm;
                                    }
                                }
                                set_pre_int(bi.val_id, bi.type_id, std::move(folded));
                            } else if (pre_const_int.count(bi.val_id)) {
                                clear_pre_int(bi.val_id);
                            }
                        }
                        break;
                    }
                    case BcInst::Opcode::GEP: {
                        if (bi.ops.size() < 3u) break;
                        const uint32_t cur_ty = static_cast<uint32_t>(bi.ops[0]);
                        const uint32_t base_ptr_vid = static_cast<uint32_t>(bi.ops[1]);
                        GlobalPtr gp{};
                        int64_t goff = 0;
                        if (pre_resolve_ptr(base_ptr_vid, &gp) &&
                            compute_gep_const_offset(local_mod, values, cur_ty, base_ptr_vid,
                                                     &bi.ops[2], bi.ops.size() - 2u, pre_get_i64, &goff)) {
                            set_pre_ptr(bi.val_id, GlobalPtr{gp.gvid, gp.off + goff});
                        } else if (pre_const_ptr.count(bi.val_id)) {
                            clear_pre_ptr(bi.val_id);
                        }
                        break;
                    }
                    case BcInst::Opcode::Load: {
                        if (bi.ops.empty() || !is_int_or_int_vec_type(local_mod, bi.type_id)) break;
                        const uint32_t ptr_vid = static_cast<uint32_t>(bi.ops[0]);
                        GlobalPtr gp{};
                        if (pre_resolve_ptr(ptr_vid, &gp)) {
                            auto git = static_globals.global_mem.find(gp.gvid);
                            if (git != static_globals.global_mem.end()) {
                                std::vector<FlatLaneLayout> lane_info;
                                collect_flat_lane_offsets(local_mod, bi.type_id, 0u, lane_info);
                                if (lane_info.empty()) {
                                    lane_info.push_back(FlatLaneLayout{0u, scalar_byte_width(local_mod, bi.type_id),
                                                                       local_mod.scalar_snap_type(bi.type_id),
                                                                       bi.type_id});
                                }
                                std::vector<uint64_t> int_vals;
                                int_vals.reserve(lane_info.size());
                                for (const auto& l : lane_info) {
                                    const uint64_t raw = read_le_bytes(git->second, gp.off + l.off_bytes, l.byte_width);
                                    const uint32_t lbw = scalar_bit_width(local_mod, l.llvm_type_id);
                                    int_vals.push_back(raw & mask_for_bits(lbw));
                                }
                                set_pre_int(bi.val_id, bi.type_id, std::move(int_vals));
                                break;
                            }
                        }
                        if (pre_const_int.count(bi.val_id)) clear_pre_int(bi.val_id);
                        break;
                    }
                    case BcInst::Opcode::ExtractElt: {
                        if (bi.ops.size() < 2u || !is_int_or_int_vec_type(local_mod, bi.type_id)) break;
                        int64_t elem_s = 0;
                        std::vector<uint64_t> ci;
                        if (pre_get_i64(static_cast<uint32_t>(bi.ops[1]), &elem_s) && elem_s >= 0 &&
                            pre_resolve_ints(static_cast<uint32_t>(bi.ops[0]), &ci) &&
                            static_cast<size_t>(elem_s) < ci.size()) {
                            set_pre_int(bi.val_id, bi.type_id, {ci[static_cast<size_t>(elem_s)]});
                        } else if (pre_const_int.count(bi.val_id)) {
                            clear_pre_int(bi.val_id);
                        }
                        break;
                    }
                    case BcInst::Opcode::InsertElt: {
                        if (bi.ops.size() < 3u || !is_int_or_int_vec_type(local_mod, bi.type_id)) break;
                        int64_t elem_s = 0;
                        std::vector<uint64_t> v_ci, e_ci;
                        if (pre_get_i64(static_cast<uint32_t>(bi.ops[2]), &elem_s) && elem_s >= 0 &&
                            pre_resolve_ints(static_cast<uint32_t>(bi.ops[0]), &v_ci) &&
                            pre_resolve_ints(static_cast<uint32_t>(bi.ops[1]), &e_ci) && !e_ci.empty()) {
                            const uint32_t dst_lanes = local_mod.flat_lanes(bi.type_id);
                            if (v_ci.size() < dst_lanes) v_ci.resize(dst_lanes, 0ull);
                            if (static_cast<size_t>(elem_s) < v_ci.size()) {
                                v_ci[static_cast<size_t>(elem_s)] = e_ci[0];
                            }
                            set_pre_int(bi.val_id, bi.type_id, std::move(v_ci));
                        } else if (pre_const_int.count(bi.val_id)) {
                            clear_pre_int(bi.val_id);
                        }
                        break;
                    }
                    case BcInst::Opcode::ShuffleVec: {
                        if (bi.ops.size() < 3u || !is_int_or_int_vec_type(local_mod, bi.type_id)) break;
                        const uint32_t v0_vid = static_cast<uint32_t>(bi.ops[0]);
                        const uint32_t v1_vid = static_cast<uint32_t>(bi.ops[1]);
                        const uint32_t mask_vid = static_cast<uint32_t>(bi.ops[2]);
                        std::vector<uint64_t> ci0, ci1;
                        if (pre_resolve_ints(v0_vid, &ci0) && pre_resolve_ints(v1_vid, &ci1)) {
                            const TypeDesc* v0t =
                                v0_vid < values.size() ? local_mod.get_type(values[v0_vid].type_id) : nullptr;
                            const uint32_t res_lanes = local_mod.flat_lanes(bi.type_id);
                            std::vector<uint32_t> mask_indices(res_lanes, 0u);
                            if (mask_vid < values.size() && values[mask_vid].index < local_mod.constants.size()) {
                                const BcConst& mc = local_mod.constants[values[mask_vid].index];
                                if (mc.kind == BcConst::Kind::Data) {
                                    for (size_t k = 0; k < std::min(mask_indices.size(), mc.elems.size()); ++k) {
                                        mask_indices[k] = static_cast<uint32_t>(mc.elems[k]);
                                    }
                                } else if (mc.kind == BcConst::Kind::Aggregate) {
                                    for (size_t k = 0; k < std::min(mask_indices.size(), mc.elems.size()); ++k) {
                                        const uint32_t ev = static_cast<uint32_t>(mc.elems[k]);
                                        if (ev < values.size() &&
                                            values[ev].kind == BcModule::ValKind::Const &&
                                            values[ev].index < local_mod.constants.size()) {
                                            const auto& ec = local_mod.constants[values[ev].index];
                                            if (ec.kind == BcConst::Kind::Int) {
                                                mask_indices[k] = static_cast<uint32_t>(ec.int_val);
                                            } else if (ec.kind == BcConst::Kind::Zero) {
                                                mask_indices[k] = 0u;
                                            } else {
                                                mask_indices[k] = UINT32_MAX;
                                            }
                                        }
                                    }
                                }
                            }
                            const uint32_t vlen = v0t ? v0t->num_elts : static_cast<uint32_t>(ci0.size());
                            std::vector<uint64_t> folded(res_lanes, 0ull);
                            for (uint32_t l = 0; l < res_lanes; ++l) {
                                const uint32_t src_i = mask_indices[l];
                                if (src_i < vlen && src_i < ci0.size()) folded[l] = ci0[src_i];
                                else if (src_i >= vlen && (src_i - vlen) < ci1.size()) {
                                    folded[l] = ci1[src_i - vlen];
                                }
                            }
                            set_pre_int(bi.val_id, bi.type_id, std::move(folded));
                        } else if (pre_const_int.count(bi.val_id)) {
                            clear_pre_int(bi.val_id);
                        }
                        break;
                    }
                    case BcInst::Opcode::ExtractVal: {
                        if (bi.ops.empty()) break;
                        const uint32_t agg_vid = static_cast<uint32_t>(bi.ops[0]);
                        std::vector<uint64_t> agg_ints;
                        if (is_int_aggregate_type(local_mod, bi.type_id) && pre_resolve_ints(agg_vid, &agg_ints)) {
                            uint32_t ty = agg_vid < values.size() ? values[agg_vid].type_id : 0u;
                            uint32_t flat_off = 0u;
                            for (size_t k = 1u; k < bi.ops.size(); ++k) {
                                const uint32_t idx = static_cast<uint32_t>(bi.ops[k]);
                                const TypeDesc* st = local_mod.get_type(ty);
                                if (st && st->kind == TypeDesc::Kind::Struct) {
                                    for (uint32_t m = 0; m < idx && m < st->members.size(); ++m) {
                                        flat_off += local_mod.flat_lanes(st->members[m]);
                                    }
                                    if (idx < st->members.size()) ty = st->members[idx];
                                } else if (st && st->kind == TypeDesc::Kind::Array) {
                                    flat_off += idx * local_mod.flat_lanes(st->pointee_or_elem);
                                    ty = st->pointee_or_elem;
                                }
                            }
                            const uint32_t take = local_mod.flat_lanes(bi.type_id);
                            if (flat_off + take <= agg_ints.size()) {
                                std::vector<uint64_t> out(agg_ints.begin() + flat_off,
                                                          agg_ints.begin() + flat_off + take);
                                set_pre_int(bi.val_id, bi.type_id, std::move(out));
                                break;
                            }
                        }
                        if (pre_const_int.count(bi.val_id)) clear_pre_int(bi.val_id);
                        break;
                    }
                    case BcInst::Opcode::InsertVal: {
                        if (bi.ops.size() < 2u) break;
                        const uint32_t agg_vid = static_cast<uint32_t>(bi.ops[0]);
                        const uint32_t elt_vid = static_cast<uint32_t>(bi.ops[1]);
                        if (is_int_aggregate_type(local_mod, bi.type_id)) {
                            const uint32_t total = local_mod.flat_lanes(bi.type_id);
                            uint32_t ty = bi.type_id;
                            uint32_t flat_off = 0u;
                            for (size_t k = 2u; k < bi.ops.size(); ++k) {
                                const uint32_t idx = static_cast<uint32_t>(bi.ops[k]);
                                const TypeDesc* st = local_mod.get_type(ty);
                                if (st && st->kind == TypeDesc::Kind::Struct) {
                                    for (uint32_t m = 0; m < idx && m < st->members.size(); ++m) {
                                        flat_off += local_mod.flat_lanes(st->members[m]);
                                    }
                                    if (idx < st->members.size()) ty = st->members[idx];
                                } else if (st && st->kind == TypeDesc::Kind::Array) {
                                    flat_off += idx * local_mod.flat_lanes(st->pointee_or_elem);
                                    ty = st->pointee_or_elem;
                                }
                            }
                            std::vector<uint64_t> elt_ints;
                            if (pre_resolve_ints(elt_vid, &elt_ints)) {
                                std::vector<uint64_t> agg_ints;
                                const bool has_agg = pre_resolve_ints(agg_vid, &agg_ints);
                                if (has_agg || (flat_off == 0u && elt_ints.size() == total)) {
                                    if (agg_ints.size() < total) agg_ints.resize(total, 0ull);
                                    for (size_t l = 0; l < elt_ints.size() && flat_off + l < agg_ints.size(); ++l) {
                                        agg_ints[flat_off + l] = elt_ints[l];
                                    }
                                    set_pre_int(bi.val_id, bi.type_id, std::move(agg_ints));
                                    break;
                                }
                            }
                        }
                        if (pre_const_int.count(bi.val_id)) clear_pre_int(bi.val_id);
                        break;
                    }
                    case BcInst::Opcode::Cmp: {
                        if (bi.ops.size() < 2u) break;
                        const uint32_t p = bi.pred;
                        if (p == 0u || p == 15u) {
                            const uint32_t lanes = std::max(1u, local_mod.flat_lanes(bi.type_id));
                            set_pre_int(bi.val_id, bi.type_id,
                                        std::vector<uint64_t>(lanes, p == 15u ? 1ull : 0ull));
                        } else if (p >= 32u) {
                            const uint32_t lhs_vid = static_cast<uint32_t>(bi.ops[0]);
                            const uint32_t rhs_vid = static_cast<uint32_t>(bi.ops[1]);
                            std::vector<uint64_t> ci0, ci1;
                            if (pre_resolve_ints(lhs_vid, &ci0) && pre_resolve_ints(rhs_vid, &ci1)) {
                                const uint32_t lhs_ty = (lhs_vid < values.size()) ? values[lhs_vid].type_id : 0u;
                                const uint32_t op_bw = scalar_bit_width(local_mod, lhs_ty);
                                const size_t n = std::min(ci0.size(), ci1.size());
                                std::vector<uint64_t> folded(n);
                                for (size_t k = 0; k < n; ++k) {
                                    folded[k] = eval_icmp(p, ci0[k], ci1[k], op_bw);
                                }
                                set_pre_int(bi.val_id, bi.type_id, std::move(folded));
                            } else if (pre_const_int.count(bi.val_id)) {
                                clear_pre_int(bi.val_id);
                            }
                        }
                        break;
                    }
                    case BcInst::Opcode::Select: {
                        if (bi.ops.size() < 3u) break;
                        const uint32_t t_vid = static_cast<uint32_t>(bi.ops[0]);
                        const uint32_t f_vid = static_cast<uint32_t>(bi.ops[1]);
                        const uint32_t c_vid = static_cast<uint32_t>(bi.ops[2]);
                        std::vector<uint64_t> c_ints;
                        if (pre_resolve_ints(c_vid, &c_ints) && !c_ints.empty()) {
                            const bool first_t = (c_ints[0] != 0ull);
                            bool all_same = true;
                            for (uint64_t cv : c_ints) {
                                if ((cv != 0ull) != first_t) {
                                    all_same = false;
                                    break;
                                }
                            }
                            if (all_same) {
                                const uint32_t chosen_vid = first_t ? t_vid : f_vid;
                                GlobalPtr gp{};
                                if (pre_resolve_ptr(chosen_vid, &gp)) set_pre_ptr(bi.val_id, gp);
                                else if (pre_const_ptr.count(bi.val_id)) clear_pre_ptr(bi.val_id);
                                std::vector<uint64_t> chosen_ints;
                                if (pre_resolve_ints(chosen_vid, &chosen_ints)) {
                                    set_pre_int(bi.val_id, bi.type_id, std::move(chosen_ints));
                                } else if (pre_const_int.count(bi.val_id)) {
                                    clear_pre_int(bi.val_id);
                                }
                                break;
                            }
                        }
                        if (pre_const_ptr.count(bi.val_id)) clear_pre_ptr(bi.val_id);
                        if (pre_const_int.count(bi.val_id)) clear_pre_int(bi.val_id);
                        break;
                    }
                    case BcInst::Opcode::Call: {
                        if (bi.ops.size() < 2u) break;
                        const uint32_t cv = static_cast<uint32_t>(bi.ops[0]);
                        if (cv >= values.size() || values[cv].kind != BcModule::ValKind::Function ||
                            values[cv].index >= local_mod.functions.size()) {
                            break;
                        }
                        const std::string& cn = local_mod.functions[values[cv].index].name;
                        if (cn.rfind("air.is_function_constant_defined", 0) == 0) {
                            bool def = false;
                            GlobalPtr gp{};
                            if (pre_resolve_ptr(static_cast<uint32_t>(bi.ops[1]), &gp)) {
                                auto fit = static_globals.fc_defined.find(gp.gvid);
                                if (fit != static_globals.fc_defined.end()) def = fit->second;
                            }
                            set_pre_int(bi.val_id, bi.type_id, {def ? 1ull : 0ull});
                        } else if (cn.rfind("air.normalize_function_constant_predicate", 0) == 0) {
                            std::vector<uint64_t> ci;
                            if (pre_resolve_ints(static_cast<uint32_t>(bi.ops[1]), &ci) && !ci.empty()) {
                                set_pre_int(bi.val_id, bi.type_id, {ci[0] != 0ull ? 1ull : 0ull});
                            } else if (pre_const_int.count(bi.val_id)) {
                                clear_pre_int(bi.val_id);
                            }
                        }
                        break;
                    }
                    case BcInst::Opcode::Branch: {
                        if (bi.ops.size() >= 3u) {
                            std::vector<uint64_t> cond_ints;
                            if (pre_resolve_ints(static_cast<uint32_t>(bi.ops[2]), &cond_ints) &&
                                !cond_ints.empty()) {
                                mark_bb(static_cast<uint32_t>(cond_ints[0] != 0ull ? bi.ops[0] : bi.ops[1]));
                            } else {
                                mark_bb(static_cast<uint32_t>(bi.ops[0]));
                                mark_bb(static_cast<uint32_t>(bi.ops[1]));
                            }
                        } else if (!bi.ops.empty()) {
                            mark_bb(static_cast<uint32_t>(bi.ops[0]));
                        }
                        break;
                    }
                    case BcInst::Opcode::Switch: {
                        if (bi.ops.size() < 2u) break;
                        std::vector<uint64_t> cond_ints;
                        if (pre_resolve_ints(static_cast<uint32_t>(bi.ops[0]), &cond_ints) &&
                            !cond_ints.empty()) {
                            const uint32_t sw_bw = scalar_bit_width(local_mod, bi.type_id);
                            const uint64_t cv = cond_ints[0] & mask_for_bits(sw_bw);
                            uint32_t taken_bb = static_cast<uint32_t>(bi.ops[1]);
                            for (size_t k = 2u; k + 1u < bi.ops.size(); k += 2u) {
                                std::vector<uint64_t> case_ints;
                                if (pre_resolve_ints(static_cast<uint32_t>(bi.ops[k]), &case_ints) &&
                                    !case_ints.empty() &&
                                    (case_ints[0] & mask_for_bits(sw_bw)) == cv) {
                                    taken_bb = static_cast<uint32_t>(bi.ops[k + 1u]);
                                    break;
                                }
                            }
                            mark_bb(taken_bb);
                        } else {
                            mark_bb(static_cast<uint32_t>(bi.ops[1]));
                            for (size_t k = 2u; k + 1u < bi.ops.size(); k += 2u) {
                                mark_bb(static_cast<uint32_t>(bi.ops[k + 1u]));
                            }
                        }
                        break;
                    }
                    default:
                        break;
                    }
                }
            }
            if (!changed) {
                converged = true;
                break;
            }
        }
        if (!converged) {
            bb_pre_reachable.assign(bbs.size(), true);
            pre_const_int.clear();
            pre_const_ptr.clear();
        }
    }
    auto is_bb_live = [&](uint32_t bid) noexcept -> bool {
        return bid < bb_pre_reachable.size() && bb_pre_reachable[bid];
    };

    // Pre-allocate PHI lane IDs so references across loop backedges resolve directly,
    // and collect edge copy descriptors for SSA deconstruction.
    struct PhiEdgeCopy {
        uint32_t phi_lane_id = 0;
        ValueType type = ValueType::U32;
        uint32_t incoming_vid = 0;
        size_t incoming_lane = 0;
    };
    struct PendingEdgeTrampoline {
        uint32_t pred_bb = 0;
        uint32_t succ_bb = 0;
        uint32_t tramp_label = 0;
    };
    auto edge_key = [](uint32_t pred_bb, uint32_t succ_bb) noexcept -> uint64_t {
        return (static_cast<uint64_t>(pred_bb) << 32u) | static_cast<uint64_t>(succ_bb);
    };
    std::unordered_map<uint64_t, std::vector<PhiEdgeCopy>> edge_phi_copies;
    std::vector<PendingEdgeTrampoline> pending_trampolines;
    uint32_t local_next_label = static_cast<uint32_t>(bbs.size());
    uint32_t& next_tramp_label = inline_ctx ? *inline_ctx->next_label : local_next_label;
    uint32_t bb_label_base = 0u;
    if (inline_ctx) {
        bb_label_base = next_tramp_label;
        next_tramp_label += static_cast<uint32_t>(bbs.size());
    }
    auto map_bb_lbl = [&](uint32_t b) noexcept -> uint32_t { return bb_label_base + b; };

    for (const BcBasicBlock& bb : bbs) {
        if (!is_bb_live(bb.id)) continue;
        for (const BcInst& bi : bb.insts) {
            if (bi.op != BcInst::Opcode::Phi) continue;
            std::vector<ValueType> lane_types = local_mod.flat_lane_types(bi.type_id);
            if (lane_types.empty()) {
                lane_types.assign(std::max(1u, local_mod.flat_lanes(bi.type_id)),
                                  local_mod.scalar_snap_type(bi.type_id));
            }
            const uint32_t lanes = static_cast<uint32_t>(lane_types.size());
            std::vector<uint32_t> phi_ids(lanes);
            for (uint32_t l = 0; l < lanes; ++l) {
                phi_ids[l] = next_id++;
            }
            val_lanes[bi.val_id] = phi_ids;
            if (!pre_int_overdefined.count(bi.val_id)) {
                auto pit = pre_const_int.find(bi.val_id);
                if (pit != pre_const_int.end()) const_int_vals[bi.val_id] = pit->second;
            }
            if (!pre_ptr_overdefined.count(bi.val_id)) {
                auto ppt = pre_const_ptr.find(bi.val_id);
                if (ppt != pre_const_ptr.end()) const_global_ptr[bi.val_id] = ppt->second;
            }
            for (size_t k = 0; k + 1 < bi.ops.size(); k += 2) {
                const uint32_t in_vid = static_cast<uint32_t>(bi.ops[k]);
                const uint32_t pred_bb = static_cast<uint32_t>(bi.ops[k + 1]);
                if (!is_bb_live(pred_bb)) continue;
                auto& copies = edge_phi_copies[edge_key(pred_bb, bb.id)];
                for (uint32_t l = 0; l < lanes; ++l) {
                    copies.push_back(PhiEdgeCopy{phi_ids[l], lane_types[l], in_vid, l});
                }
            }
        }
    }

    auto emit_edge_phi_copies = [&](uint32_t pred_bb, uint32_t succ_bb) {
        auto it = edge_phi_copies.find(edge_key(pred_bb, succ_bb));
        if (it == edge_phi_copies.end() || it->second.empty()) return;
        const auto& copies = it->second;
        std::vector<uint32_t> resolved_srcs;
        resolved_srcs.reserve(copies.size());
        std::unordered_map<uint32_t, bool> phi_target_set;
        for (const auto& cp : copies) {
            phi_target_set[cp.phi_lane_id] = true;
            const auto in_l = get_lanes(cp.incoming_vid);
            uint32_t src_id = 0u;
            if (cp.incoming_lane < in_l.size()) src_id = in_l[cp.incoming_lane];
            else if (!in_l.empty()) src_id = in_l[0];
            else src_id = zero_const(cp.type);
            resolved_srcs.push_back(src_id);
        }
        // Break parallel-copy cycles / overwrites via temporaries when a source is also a PHI dest.
        if (copies.size() > 1u) {
            for (size_t c = 0; c < copies.size(); ++c) {
                if (phi_target_set.count(resolved_srcs[c])) {
                    Inst& tmp = emit_inst(Op::Mov, copies[c].type);
                    tmp.operands = {resolved_srcs[c]};
                    resolved_srcs[c] = tmp.id;
                }
            }
        }
        for (size_t c = 0; c < copies.size(); ++c) {
            Inst& mv = emit_inst(Op::Mov, copies[c].type);
            mv.aux_id = copies[c].phi_lane_id;
            mv.operands = {resolved_srcs[c]};
        }
    };

    bool has_inlinable_call = false;
    uint32_t live_bb_count = 0u;
    for (const BcBasicBlock& bb : bbs) {
        if (!is_bb_live(bb.id)) continue;
        ++live_bb_count;
        if (has_inlinable_call || !opts.enable_helper_inline) continue;
        for (const BcInst& bi : bb.insts) {
            if (bi.op == BcInst::Opcode::Call && !bi.ops.empty()) {
                const uint32_t cv = static_cast<uint32_t>(bi.ops[0]);
                if (cv < values.size() && values[cv].kind == BcModule::ValKind::Function &&
                    values[cv].index < local_mod.functions.size()) {
                    const std::string& cn = local_mod.functions[values[cv].index].name;
                    if (cn.rfind("air.", 0) != 0 && cn.rfind("llvm.", 0) != 0 &&
                        (defined_funcs.count(cn) || !opts.linked_functions.empty())) {
                        has_inlinable_call = true;
                        break;
                    }
                }
            }
        }
    }
    const bool multi_bb = (live_bb_count > 1u) || (inline_ctx != nullptr) || has_inlinable_call;

    // Emit live basic blocks in Reverse Post-Order (RPO) so every dominator precedes its
    // dominated blocks, every if/else precedes its merge block, and every loop body precedes
    // its exit block (preventing non-loop backward branches that corrupt A750 SIMT branchstack).
    std::vector<uint32_t> bb_emit_order;
    bb_emit_order.reserve(bbs.size());
    if (bbs.size() <= 1u) {
        for (const BcBasicBlock& bb : bbs) {
            if (is_bb_live(bb.id)) bb_emit_order.push_back(bb.id);
        }
    } else {
        std::vector<uint8_t> visited(bbs.size(), 0u);
        std::vector<uint32_t> postorder;
        postorder.reserve(bbs.size());
        auto gather_succs = [&](uint32_t bid, std::vector<uint32_t>& out) {
            out.clear();
            if (bid >= bbs.size() || bbs[bid].insts.empty()) return;
            const BcInst& term = bbs[bid].insts.back();
            auto push_live = [&](uint32_t succ) {
                if (succ < bbs.size() && is_bb_live(succ)) out.push_back(succ);
            };
            if (term.op == BcInst::Opcode::Branch) {
                if (term.ops.size() >= 3u) {
                    push_live(static_cast<uint32_t>(term.ops[0]));
                    push_live(static_cast<uint32_t>(term.ops[1]));
                } else if (!term.ops.empty()) {
                    push_live(static_cast<uint32_t>(term.ops[0]));
                }
            } else if (term.op == BcInst::Opcode::Switch && term.ops.size() >= 2u) {
                push_live(static_cast<uint32_t>(term.ops[1]));
                for (size_t k = 2u; k + 1u < term.ops.size(); k += 2u) {
                    push_live(static_cast<uint32_t>(term.ops[k + 1u]));
                }
            }
        };
        if (is_bb_live(0u)) {
            struct DfsFrame {
                uint32_t bid = 0;
                size_t next_child = 0;
                std::vector<uint32_t> succs;
            };
            std::vector<DfsFrame> stack;
            visited[0u] = 1u;
            DfsFrame root{0u, 0u, {}};
            gather_succs(0u, root.succs);
            stack.push_back(std::move(root));
            while (!stack.empty()) {
                auto& top = stack.back();
                if (top.next_child < top.succs.size()) {
                    const uint32_t child = top.succs[top.next_child++];
                    if (!visited[child]) {
                        visited[child] = 1u;
                        DfsFrame cf{child, 0u, {}};
                        gather_succs(child, cf.succs);
                        stack.push_back(std::move(cf));
                    }
                } else {
                    postorder.push_back(top.bid);
                    stack.pop_back();
                }
            }
        }
        for (size_t i = postorder.size(); i-- > 0u;) {
            bb_emit_order.push_back(postorder[i]);
        }
        for (const BcBasicBlock& bb : bbs) {
            if (is_bb_live(bb.id) && bb.id < visited.size() && !visited[bb.id]) {
                bb_emit_order.push_back(bb.id);
            }
        }
    }
    std::vector<uint32_t> bb_rpo_pos(bbs.size(), UINT32_MAX);
    for (uint32_t pos = 0; pos < bb_emit_order.size(); ++pos) {
        if (bb_emit_order[pos] < bb_rpo_pos.size()) bb_rpo_pos[bb_emit_order[pos]] = pos;
    }

    // Identify large / `noinline` same-module helpers called >= 3 times in reachable BBs of a
    // top-level entry shader (e.g. QuartzCore `apply_color_opcode_noinline` called 12x in
    // `fixed_frag_lph_{cph,cpf}`): outline into ONE shared low-PC trampoline copy so code size
    // stays compact, kMaxInlineSnapInsts never overflows, and wave occupancy stays high.
    struct OutlinedAllocaCopy {
        uint32_t arg_index = 0u;
        uint32_t helper_alloca_id = 0u;
        uint32_t helper_vreg = 0u;
        ValueType snap_type = ValueType::U32;
    };
    struct OutlinedHelper {
        std::string spec_key;
        const BcFuncDecl* callee_decl = nullptr;
        const std::vector<BitstreamParser::Entry>* callee_body = nullptr;
        uint32_t entry_label = 0u;
        uint32_t dispatch_label = 0u;
        uint32_t ret_site_vreg = 0u;
        std::vector<std::vector<uint32_t>> param_vregs;
        std::vector<std::vector<ValueType>> param_types;
        std::vector<bool> param_is_runtime;
        std::vector<uint32_t> ret_vregs;
        std::vector<ValueType> ret_types;
        std::unordered_map<uint32_t, uint32_t> arg_tex_slots;
        std::unordered_map<uint32_t, uint32_t> arg_samp_slots;
        std::unordered_map<uint32_t, uint32_t> arg_inline_samp_slots;
        AggSlotMap arg_agg_tex_slots;
        AggSlotMap arg_agg_samp_slots;
        AggSlotMap arg_agg_isamp_slots;
        std::unordered_map<uint32_t, AllocaPtr> arg_alloca_ptrs;
        std::unordered_map<uint32_t, OutlinedAllocaCopy> scalar_alloca_copies;
        std::unordered_map<uint32_t, GlobalPtr> arg_const_ptrs;
        std::unordered_map<uint32_t, std::string> arg_func_names;
        std::vector<uint32_t> return_labels;
    };
    std::unordered_set<std::string> outline_candidates;
    std::unordered_map<std::string, std::vector<uint32_t>> outline_uniform_arg_vid;
    std::vector<OutlinedHelper> outlined_helpers;
    std::unordered_map<std::string, size_t> outlined_helper_by_key;
    const size_t prologue_end_idx = out_fn->insts.size();
    std::unordered_set<uint32_t> prologue_param_ids;
    if (!inline_ctx && opts.enable_helper_inline) {
        for (size_t pi = 0u; pi < prologue_end_idx; ++pi) {
            if (out_fn->insts[pi].op == Op::Param && out_fn->insts[pi].id != 0u) {
                prologue_param_ids.insert(out_fn->insts[pi].id);
            }
        }
        std::unordered_map<std::string, uint32_t> helper_call_counts;
        for (const uint32_t bb_idx : bb_emit_order) {
            if (bb_idx >= bbs.size() || !is_bb_live(bbs[bb_idx].id)) continue;
            for (const BcInst& bi : bbs[bb_idx].insts) {
                if (bi.op != BcInst::Opcode::Call || bi.ops.empty()) continue;
                const uint32_t cv = static_cast<uint32_t>(bi.ops[0]);
                std::string cn;
                if (cv < values.size() && values[cv].kind == BcModule::ValKind::Function &&
                    values[cv].index < local_mod.functions.size()) {
                    cn = local_mod.functions[values[cv].index].name;
                } else if (auto fnit = func_name_of.find(cv); fnit != func_name_of.end()) {
                    cn = fnit->second;
                }
                if (cn.empty() || cn == fn_decl.name || cn.rfind("air.", 0) == 0 ||
                    cn.rfind("llvm.", 0) == 0) {
                    continue;
                }
                if (defined_funcs.count(cn)) {
                    ++helper_call_counts[cn];
                    auto& uargs = outline_uniform_arg_vid[cn];
                    const size_t nargs = (bi.ops.size() > 1u) ? (bi.ops.size() - 1u) : 0u;
                    if (uargs.empty()) {
                        uargs.resize(nargs, UINT32_MAX);
                        for (size_t a = 0u; a < nargs; ++a) {
                            uargs[a] = static_cast<uint32_t>(bi.ops[a + 1u]);
                        }
                    } else if (uargs.size() == nargs) {
                        for (size_t a = 0u; a < nargs; ++a) {
                            if (uargs[a] != static_cast<uint32_t>(bi.ops[a + 1u])) {
                                uargs[a] = UINT32_MAX;
                            }
                        }
                    } else {
                        std::fill(uargs.begin(), uargs.end(), UINT32_MAX);
                    }
                }
            }
        }
        size_t est_inlined_entries = 0u;
        for (const uint32_t bb_idx : bb_emit_order) {
            if (bb_idx >= bbs.size() || !is_bb_live(bbs[bb_idx].id)) continue;
            est_inlined_entries += bbs[bb_idx].insts.size();
        }
        for (const auto& [cn, cnt] : helper_call_counts) {
            auto it = defined_funcs.find(cn);
            if (it == defined_funcs.end() || !it->second.second) continue;
            est_inlined_entries += static_cast<size_t>(cnt) * it->second.second->size();
        }
        const bool uber_shader_outlining = (est_inlined_entries > 6000u);
        for (const auto& [cn, cnt] : helper_call_counts) {
            if (cnt < 3u) continue;
            auto it = defined_funcs.find(cn);
            if (it == defined_funcs.end() || !it->second.first || !it->second.second) continue;
            const size_t body_sz = it->second.second->size();
            const bool is_noinline = (cn.find("noinline") != std::string::npos);
            const bool is_huge = (body_sz >= 512u);
            const bool is_uber_repeat =
                uber_shader_outlining && (static_cast<size_t>(cnt - 1u) * body_sz >= 200u);
            if (is_noinline || is_huge || is_uber_repeat) {
                outline_candidates.insert(cn);
            }
        }
    }

    for (const uint32_t bb_idx : bb_emit_order) {
        const BcBasicBlock& bb = bbs[bb_idx];
        if (!is_bb_live(bb.id)) continue;
        std::unordered_map<uint64_t, std::array<uint32_t, 4>> bb_tex_size_cache;
        std::unordered_map<uint32_t, std::array<uint32_t, 2>> bb_tex_inv_size_cache;
        if (multi_bb) {
            Inst& lbl = emit_inst(Op::Label, ValueType::Void);
            lbl.aux_id = map_bb_lbl(bb.id);
        }
        for (const BcInst& bi : bb.insts) {
            switch (bi.op) {
            case BcInst::Opcode::BinOp: {
                if (bi.ops.size() < 2u) break;
                const uint32_t op0_vid = static_cast<uint32_t>(bi.ops[0]);
                const uint32_t op1_vid = static_cast<uint32_t>(bi.ops[1]);
                std::vector<uint64_t> ci0, ci1;
                if (is_int_or_int_vec_type(local_mod, bi.type_id) && bi.subop <= 12u) {
                    const bool has0 = resolve_const_ints(op0_vid, &ci0);
                    const bool has1 = resolve_const_ints(op1_vid, &ci1);
                    const uint32_t bw = scalar_bit_width(local_mod, bi.type_id);
                    const uint64_t all_ones = mask_for_bits(bw);
                    if (has0 && has1) {
                        const size_t n = std::min(ci0.size(), ci1.size());
                        std::vector<uint64_t> folded(n);
                        for (size_t k = 0; k < n; ++k) {
                            folded[k] = eval_int_binop(bi.subop, ci0[k], ci1[k], bw);
                        }
                        record_const_int_lanes(bi.val_id, bi.type_id, folded);
                        break;
                    }
                    if (has0 || has1) {
                        const std::vector<uint64_t>& known = has0 ? ci0 : ci1;
                        const bool is_all_zero =
                            !known.empty() &&
                            std::all_of(known.begin(), known.end(),
                                        [](uint64_t v) { return v == 0ull; });
                        const bool is_all_ones =
                            !known.empty() &&
                            std::all_of(known.begin(), known.end(),
                                        [&](uint64_t v) { return (v & all_ones) == all_ones; });
                        if ((bi.subop == 10u || bi.subop == 2u) && is_all_zero) {
                            record_const_int_lanes(bi.val_id, bi.type_id,
                                                   std::vector<uint64_t>(known.size(), 0ull));
                            break;
                        }
                        if (bi.subop == 11u && is_all_ones) {
                            record_const_int_lanes(bi.val_id, bi.type_id,
                                                   std::vector<uint64_t>(known.size(), all_ones));
                            break;
                        }
                    }
                }
                auto l = get_lanes(op0_vid);
                auto r = get_lanes(op1_vid);
                const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                const bool fp = is_float_type(st);
                if (fp && bi.subop == 6u) {
                    // IEEE-754 FRem: a - trunc(a / b) * b (never integer SRem).
                    const size_t n = std::min(l.size(), r.size());
                    std::vector<uint32_t> res(n);
                    for (size_t k = 0; k < n; ++k) {
                        uint32_t q_id = 0u, t_id = 0u, p_id = 0u;
                        {
                            Inst& dv = emit_inst(Op::FDiv, st);
                            dv.operands = {l[k], r[k]};
                            dv.fast_math = bi.fast_math;
                            q_id = dv.id;
                        }
                        {
                            Inst& tr = emit_inst(Op::FTrunc, st);
                            tr.operands = {q_id};
                            tr.fast_math = bi.fast_math;
                            t_id = tr.id;
                        }
                        {
                            Inst& ml = emit_inst(Op::FMul, st);
                            ml.operands = {t_id, r[k]};
                            ml.fast_math = bi.fast_math;
                            p_id = ml.id;
                        }
                        Inst& sb = emit_inst(Op::FSub, st);
                        sb.operands = {l[k], p_id};
                        sb.fast_math = bi.fast_math;
                        res[k] = sb.id;
                    }
                    val_lanes[bi.val_id] = std::move(res);
                    break;
                }
                Op op = Op::IAdd;
                switch (bi.subop) {
                case 0: op = fp ? Op::FAdd : Op::IAdd; break;
                case 1: op = fp ? Op::FSub : Op::ISub; break;
                case 2: op = fp ? Op::FMul : Op::IMul; break;
                case 3: op = Op::UDiv; break;
                case 4: op = fp ? Op::FDiv : Op::SDiv; break;
                case 5: op = Op::URem; break;
                case 6: op = Op::SRem; break;
                case 7: op = Op::Shl; break;
                case 8: op = Op::Shr; break;
                case 9: op = Op::AShr; break;
                case 10: op = Op::BitAnd; break;
                case 11: op = Op::BitOr; break;
                case 12: op = Op::BitXor; break;
                default: break;
                }
                const bool is_signed_i8_binop =
                    !fp && scalar_bit_width(local_mod, bi.type_id) == 8u &&
                    (op == Op::SDiv || op == Op::SRem || op == Op::AShr);
                if (is_signed_i8_binop) {
                    l = sext_i8_lanes(op0_vid, l, bi.type_id);
                    if (op == Op::SDiv || op == Op::SRem) {
                        r = sext_i8_lanes(op1_vid, r, bi.type_id);
                    }
                }
                const size_t n = std::min(l.size(), r.size());
                uint32_t mask_ff_id = 0u;
                if (is_signed_i8_binop) {
                    Inst& mc = emit_inst(Op::ConstU32, st);
                    mc.imm_bits = 0xffu;
                    mask_ff_id = mc.id;
                }
                std::vector<uint32_t> res(n);
                for (size_t k = 0; k < n; ++k) {
                    uint32_t cur_id = 0u;
                    {
                        Inst& s = emit_inst(op, st);
                        s.operands = {l[k], r[k]};
                        s.fast_math = bi.fast_math;
                        cur_id = s.id;
                    }
                    if (is_signed_i8_binop) {
                        Inst& m = emit_inst(Op::BitAnd, st);
                        m.operands = {cur_id, mask_ff_id};
                        cur_id = m.id;
                    }
                    res[k] = cur_id;
                }
                val_lanes[bi.val_id] = std::move(res);
                break;
            }
            case BcInst::Opcode::UnOp: {
                const auto s = get_lanes(static_cast<uint32_t>(bi.ops[0]));
                const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                std::vector<uint32_t> res(s.size());
                for (size_t k = 0; k < s.size(); ++k) {
                    Inst& ins = emit_inst(Op::FNeg, st);
                    ins.operands = {s[k]};
                    res[k] = ins.id;
                }
                val_lanes[bi.val_id] = std::move(res);
                break;
            }
            case BcInst::Opcode::Cast: {
                const uint32_t src_vid = static_cast<uint32_t>(bi.ops[0]);
                if (bi.subop == 11u) { // BitCast / AddrSpaceCast / Freeze pointer pass-through
                    if (auto ait = alloca_ptrs.find(src_vid); ait != alloca_ptrs.end()) {
                        alloca_ptrs[bi.val_id] = ait->second;
                        break;
                    }
                    if (auto ibit = imageblock_ptrs.find(src_vid); ibit != imageblock_ptrs.end()) {
                        imageblock_ptrs[bi.val_id] = ibit->second;
                        val_lanes[bi.val_id] = {zero_const(ValueType::Ptr64)};
                        break;
                    }
                    if (auto iit = interpolant_slot_of.find(src_vid); iit != interpolant_slot_of.end()) {
                        interpolant_slot_of[bi.val_id] = iit->second;
                    }
                    if (auto vit = vft_fn_id_of.find(src_vid); vit != vft_fn_id_of.end()) {
                        vft_fn_id_of[bi.val_id] = vit->second;
                    }
                    GlobalPtr gp{};
                    if (resolve_global_ptr_const(local_mod, values, const_global_ptr, src_vid, &gp)) {
                        const_global_ptr[bi.val_id] = gp;
                    }
                    // Identity bitcast / LLVM `freeze` preserves exact per-lane types (critical
                    // for heterogeneous aggregates like `{ <4 x half>, i8 }` from `read_texture_2d`
                    // where `scalar_snap_type(struct_ty)` would otherwise collapse every lane to U32!).
                    const uint32_t src_ty_ident = (src_vid < values.size()) ? values[src_vid].type_id : 0u;
                    if (bi.type_id != 0u && bi.type_id == src_ty_ident) {
                        val_lanes[bi.val_id] = get_lanes(src_vid);
                        break;
                    }
                }
                {
                    const uint32_t src_ty_bf = (src_vid < values.size()) ? values[src_vid].type_id : 0u;
                    const bool src_bf = is_bfloat_type(src_ty_bf);
                    const bool dst_bf = is_bfloat_type(bi.type_id);
                    if ((bi.subop == 7u || bi.subop == 8u) && (src_bf || dst_bf)) {
                        const auto bf_src = get_lanes(src_vid);
                        const ValueType src_st_bf = local_mod.scalar_snap_type(src_ty_bf);
                        const ValueType dst_st_bf = local_mod.scalar_snap_type(bi.type_id);
                        std::vector<uint32_t> res(bf_src.size());
                        for (size_t k = 0; k < bf_src.size(); ++k) {
                            uint32_t f32v = bf_src[k];
                            if (src_bf) {
                                f32v = emit_bf16_to_f32(f32v, src_st_bf);
                            } else if (src_st_bf == ValueType::F16) {
                                Inst& ex = emit_inst(Op::FPExt, ValueType::F32);
                                ex.operands = {f32v};
                                f32v = ex.id;
                            }
                            if (dst_bf) {
                                res[k] = emit_f32_to_bf16(f32v);
                            } else if (dst_st_bf == ValueType::F16) {
                                Inst& tr = emit_inst(Op::FPTrunc, ValueType::F16);
                                tr.operands = {f32v};
                                res[k] = tr.id;
                            } else {
                                res[k] = f32v;
                            }
                        }
                        val_lanes[bi.val_id] = std::move(res);
                        break;
                    }
                }
                std::vector<uint64_t> src_ints;
                if (is_int_or_int_vec_type(local_mod, bi.type_id) &&
                    (bi.subop <= 2u || bi.subop == 11u) &&
                    resolve_const_ints(src_vid, &src_ints)) {
                    const uint32_t src_ty = (src_vid < values.size()) ? values[src_vid].type_id : 0u;
                    const uint32_t src_bw = scalar_bit_width(local_mod, src_ty);
                    const uint32_t dst_bw = scalar_bit_width(local_mod, bi.type_id);
                    const uint32_t dst_lanes = std::max(1u, local_mod.flat_lanes(bi.type_id));
                    if (src_ints.size() == dst_lanes) {
                        const uint64_t dm = mask_for_bits(dst_bw);
                        std::vector<uint64_t> folded(src_ints.size());
                        for (size_t k = 0; k < src_ints.size(); ++k) {
                            if (bi.subop == 2u) {
                                folded[k] = static_cast<uint64_t>(sext_from_bits(src_ints[k], src_bw)) & dm;
                            } else {
                                folded[k] = (src_ints[k] & mask_for_bits(src_bw)) & dm;
                            }
                        }
                        record_const_int_lanes(bi.val_id, bi.type_id, folded);
                        break;
                    }
                }
                const auto src = get_lanes(src_vid);
                const ValueType dst_st = local_mod.scalar_snap_type(bi.type_id);
                const uint32_t src_ty_id = (src_vid < values.size()) ? values[src_vid].type_id : 0u;
                const ValueType src_st = local_mod.scalar_snap_type(src_ty_id);
                if (dst_st == ValueType::Ptr64) {
                    const TypeDesc* dst_pt = local_mod.get_type(bi.type_id);
                    if (dst_pt && dst_pt->kind == TypeDesc::Kind::Pointer && dst_pt->addrspace == 3u) {
                        // Threadgroup local memory pointer cast preserves its U32 LM byte offset.
                        val_lanes[bi.val_id] = src.empty() ? std::vector<uint32_t>{zero_const(ValueType::U32)} : src;
                        break;
                    }
                    if (dst_pt && dst_pt->kind == TypeDesc::Kind::Pointer &&
                        (dst_pt->addrspace == 4u || dst_pt->addrspace == 5u)) {
                        val_lanes[bi.val_id] = {zero_const(ValueType::Ptr64)};
                        break;
                    }
                }
                if (dst_st == ValueType::Ptr64 && src_st != ValueType::Ptr64) {
                    // Never synthesize a 64-bit global GPU VA from a 16/32-bit scalar (e.g. IntToPtr
                    // or imageblock index casts).
                    val_lanes[bi.val_id] = {zero_const(ValueType::Ptr64)};
                    break;
                }
                if (bi.subop == 11u && src_st != ValueType::Ptr64 && dst_st != ValueType::Ptr64) {
                    const uint32_t dst_lanes = std::max(1u, local_mod.flat_lanes(bi.type_id));
                    const bool src_is_16 = is_half_type(src_st);
                    const bool dst_is_16 = is_half_type(dst_st);
                    if (!src_is_16 && dst_is_16 && dst_lanes == src.size() * 2u) {
                        // BitCast <N x 32b> -> <2N x 16b> (e.g. <2 x float> -> <4 x half>)
                        uint32_t sh16_id = 0u;
                        {
                            Inst& c = emit_inst(Op::ConstU32, ValueType::U32);
                            c.imm_bits = 16u;
                            sh16_id = c.id;
                        }
                        std::vector<uint32_t> res;
                        res.reserve(dst_lanes);
                        for (uint32_t s32 : src) {
                            uint32_t u32_id = s32;
                            if (src_st != ValueType::U32) {
                                Inst& bc = emit_inst(Op::Mov, ValueType::U32);
                                bc.operands = {s32};
                                u32_id = bc.id;
                            }
                            uint32_t lo_u16 = 0u;
                            {
                                Inst& tr = emit_inst(Op::ITrunc, ValueType::U16);
                                tr.operands = {u32_id};
                                lo_u16 = tr.id;
                            }
                            uint32_t hi_u32 = 0u;
                            {
                                Inst& sh = emit_inst(Op::Shr, ValueType::U32);
                                sh.operands = {u32_id, sh16_id};
                                hi_u32 = sh.id;
                            }
                            uint32_t hi_u16 = 0u;
                            {
                                Inst& tr = emit_inst(Op::ITrunc, ValueType::U16);
                                tr.operands = {hi_u32};
                                hi_u16 = tr.id;
                            }
                            if (dst_st == ValueType::U16) {
                                res.push_back(lo_u16);
                                res.push_back(hi_u16);
                            } else {
                                Inst& mlo = emit_inst(Op::Mov, dst_st);
                                mlo.operands = {lo_u16};
                                res.push_back(mlo.id);
                                Inst& mhi = emit_inst(Op::Mov, dst_st);
                                mhi.operands = {hi_u16};
                                res.push_back(mhi.id);
                            }
                        }
                        val_lanes[bi.val_id] = std::move(res);
                        break;
                    }
                    if (src_is_16 && !dst_is_16 && src.size() == dst_lanes * 2u) {
                        // BitCast <2N x 16b> -> <N x 32b> (e.g. <4 x half> -> <2 x float>)
                        uint32_t sh16_id = 0u;
                        {
                            Inst& c = emit_inst(Op::ConstU32, ValueType::U32);
                            c.imm_bits = 16u;
                            sh16_id = c.id;
                        }
                        std::vector<uint32_t> res;
                        res.reserve(dst_lanes);
                        for (uint32_t k = 0u; k < dst_lanes; ++k) {
                            uint32_t lo16 = src[k * 2u];
                            uint32_t hi16 = src[k * 2u + 1u];
                            if (src_st != ValueType::U16) {
                                Inst& ml = emit_inst(Op::Mov, ValueType::U16);
                                ml.operands = {lo16};
                                lo16 = ml.id;
                                Inst& mh = emit_inst(Op::Mov, ValueType::U16);
                                mh.operands = {hi16};
                                hi16 = mh.id;
                            }
                            uint32_t lo32 = 0u, hi32 = 0u, hi_sh = 0u, pk = 0u;
                            {
                                Inst& zl = emit_inst(Op::ZExt, ValueType::U32);
                                zl.operands = {lo16};
                                lo32 = zl.id;
                            }
                            {
                                Inst& zh = emit_inst(Op::ZExt, ValueType::U32);
                                zh.operands = {hi16};
                                hi32 = zh.id;
                            }
                            {
                                Inst& sh = emit_inst(Op::Shl, ValueType::U32);
                                sh.operands = {hi32, sh16_id};
                                hi_sh = sh.id;
                            }
                            {
                                Inst& bor = emit_inst(Op::BitOr, ValueType::U32);
                                bor.operands = {lo32, hi_sh};
                                pk = bor.id;
                            }
                            if (dst_st == ValueType::U32) {
                                res.push_back(pk);
                            } else {
                                Inst& mf = emit_inst(Op::Mov, dst_st);
                                mf.operands = {pk};
                                res.push_back(mf.id);
                            }
                        }
                        val_lanes[bi.val_id] = std::move(res);
                        break;
                    }
                }
                const uint32_t src_bw = scalar_bit_width(local_mod, src_ty_id);
                const uint32_t dst_bw = scalar_bit_width(local_mod, bi.type_id);
                if (bi.subop == 0u && (dst_bw == 1u || dst_bw == 8u)) {
                    // Trunc to i1 or i8: mask low bits after narrowing to dst_st (U16).
                    uint32_t mask_id = 0u;
                    {
                        Inst& mc = emit_inst(Op::ConstU32, dst_st);
                        mc.imm_bits = mask_for_bits(dst_bw);
                        mask_id = mc.id;
                    }
                    std::vector<uint32_t> res(src.size());
                    for (size_t k = 0; k < src.size(); ++k) {
                        uint32_t cur = src[k];
                        if (src_st != dst_st) {
                            Inst& tr = emit_inst(Op::ITrunc, dst_st);
                            tr.operands = {cur};
                            cur = tr.id;
                        }
                        Inst& an = emit_inst(Op::BitAnd, dst_st);
                        an.operands = {cur, mask_id};
                        res[k] = an.id;
                    }
                    val_lanes[bi.val_id] = std::move(res);
                    break;
                }
                if (bi.subop == 2u && src_bw == 1u && dst_bw > 1u) {
                    // SExt i1 -> iN: 0 -> 0, 1 -> -1 (all-ones in dst_st).
                    const uint32_t z_id = zero_const(dst_st);
                    uint32_t one_id = 0u;
                    {
                        Inst& oc = emit_inst(Op::ConstU32, dst_st);
                        oc.imm_bits = 1u;
                        one_id = oc.id;
                    }
                    std::vector<uint32_t> res(src.size());
                    for (size_t k = 0; k < src.size(); ++k) {
                        uint32_t cur = src[k];
                        if (src_st != dst_st) {
                            Inst& ze = emit_inst(Op::ZExt, dst_st);
                            ze.operands = {cur};
                            cur = ze.id;
                        }
                        uint32_t b0 = 0u;
                        {
                            Inst& an = emit_inst(Op::BitAnd, dst_st);
                            an.operands = {cur, one_id};
                            b0 = an.id;
                        }
                        Inst& sb = emit_inst(Op::ISub, dst_st);
                        sb.operands = {z_id, b0};
                        res[k] = sb.id;
                    }
                    val_lanes[bi.val_id] = std::move(res);
                    break;
                }
                if (bi.subop == 2u && src_bw == 8u && dst_bw > 8u) {
                    // SExt i8 -> i16/i32: shift left then arithmetic shift right in dst_st.
                    const uint32_t reg_bits = is_half_type(dst_st) ? 16u : 32u;
                    uint32_t sh_id = 0u;
                    {
                        Inst& sc = emit_inst(Op::ConstU32, dst_st);
                        sc.imm_bits = reg_bits - 8u;
                        sh_id = sc.id;
                    }
                    std::vector<uint32_t> res(src.size());
                    for (size_t k = 0; k < src.size(); ++k) {
                        uint32_t cur = src[k];
                        if (src_st != dst_st) {
                            Inst& ze = emit_inst(Op::ZExt, dst_st);
                            ze.operands = {cur};
                            cur = ze.id;
                        }
                        uint32_t sl_id = 0u;
                        {
                            Inst& sl = emit_inst(Op::Shl, dst_st);
                            sl.operands = {cur, sh_id};
                            sl_id = sl.id;
                        }
                        Inst& sr = emit_inst(Op::AShr, dst_st);
                        sr.operands = {sl_id, sh_id};
                        res[k] = sr.id;
                    }
                    val_lanes[bi.val_id] = std::move(res);
                    break;
                }
                if (bi.subop == 11u) {
                    const uint32_t dst_lanes = std::max(1u, local_mod.flat_lanes(bi.type_id));
                    const uint32_t src_bw = scalar_bit_width(local_mod, src_ty_id);
                    if (src.size() == 4u && dst_lanes == 1u && src_bw == 8u &&
                        (dst_st == ValueType::U32 || dst_st == ValueType::I32)) {
                        // Pack `bitcast <4 x i8> -> i32` preserving all 4 bytes.
                        uint32_t mask_ff = 0u;
                        {
                            Inst& c = emit_inst(Op::ConstU32, ValueType::U32);
                            c.imm_bits = 0xffu;
                            mask_ff = c.id;
                        }
                        uint32_t acc = 0u;
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            uint32_t lane32 = src[k];
                            if (src_st == ValueType::U16 || src_st == ValueType::I16) {
                                Inst& ze = emit_inst(Op::ZExt, ValueType::U32);
                                ze.operands = {lane32};
                                lane32 = ze.id;
                            }
                            uint32_t b = 0u;
                            {
                                Inst& m = emit_inst(Op::BitAnd, ValueType::U32);
                                m.operands = {lane32, mask_ff};
                                b = m.id;
                            }
                            if (k > 0u) {
                                uint32_t shc = 0u;
                                {
                                    Inst& c = emit_inst(Op::ConstU32, ValueType::U32);
                                    c.imm_bits = k * 8u;
                                    shc = c.id;
                                }
                                Inst& sh = emit_inst(Op::Shl, ValueType::U32);
                                sh.operands = {b, shc};
                                b = sh.id;
                            }
                            if (k == 0u) {
                                acc = b;
                            } else {
                                Inst& o = emit_inst(Op::BitOr, ValueType::U32);
                                o.operands = {acc, b};
                                acc = o.id;
                            }
                        }
                        val_lanes[bi.val_id] = {acc};
                        break;
                    }
                }
                Op op = Op::Mov;
                switch (bi.subop) {
                case 0: op = Op::ITrunc; break;
                case 1: op = Op::ZExt; break;
                case 2: op = Op::SExt; break;
                case 3: op = Op::FPToUI; break;
                case 4: op = Op::FPToSI; break;
                case 5: op = Op::UIToFP; break;
                case 6: op = Op::SIToFP; break;
                case 7: op = Op::FPTrunc; break;
                case 8: op = Op::FPExt; break;
                default: op = Op::Mov; break;
                }
                std::vector<uint32_t> cast_src =
                    (op == Op::SIToFP && src_bw == 8u) ? sext_i8_lanes(src_vid, src, src_ty_id)
                                                       : src;
                std::vector<uint32_t> res(cast_src.size());
                for (size_t k = 0; k < cast_src.size(); ++k) {
                    Inst& ins = emit_inst(op, dst_st);
                    ins.operands = {cast_src[k]};
                    res[k] = ins.id;
                }
                val_lanes[bi.val_id] = std::move(res);
                break;
            }
            case BcInst::Opcode::GEP: {
                if (bi.ops.size() < 3u) break;
                uint32_t cur_ty = static_cast<uint32_t>(bi.ops[0]);
                const uint32_t base_ptr_vid = static_cast<uint32_t>(bi.ops[1]);
                if (auto ait = alloca_ptrs.find(base_ptr_vid); ait != alloca_ptrs.end()) {
                    AllocaPtr ap = ait->second;
                    if (cur_ty == 0u && base_ptr_vid < values.size()) {
                        const TypeDesc* pt = local_mod.get_type(values[base_ptr_vid].type_id);
                        if (pt && pt->kind == TypeDesc::Kind::Pointer) cur_ty = pt->pointee_or_elem;
                    }
                    for (size_t k = 2u; k < bi.ops.size(); ++k) {
                        const uint32_t idx_vid = static_cast<uint32_t>(bi.ops[k]);
                        uint32_t elem_stride = 0u;
                        uint32_t arr_count = 0u;
                        uint32_t next_ty = cur_ty;
                        if (k == 2u) {
                            elem_stride = std::max(1u, type_size_align(local_mod, cur_ty).first);
                        } else {
                            const TypeDesc* ctd = local_mod.get_type(cur_ty);
                            if (ctd && ctd->kind == TypeDesc::Kind::Struct) {
                                int64_t f_idx = 0;
                                (void)get_const_i64(idx_vid, &f_idx);
                                const uint32_t fi = f_idx >= 0 ? static_cast<uint32_t>(f_idx) : 0u;
                                ap.byte_off += static_cast<int64_t>(struct_member_offset(local_mod, cur_ty, fi));
                                cur_ty = (fi < ctd->members.size()) ? ctd->members[fi] : 0u;
                                continue;
                            } else if (ctd && ctd->kind == TypeDesc::Kind::Array) {
                                const auto [es, ea] = type_size_align(local_mod, ctd->pointee_or_elem);
                                const uint32_t al = std::max(1u, ea);
                                elem_stride = std::max(1u, (es + al - 1u) & ~(al - 1u));
                                arr_count = std::max(1u, ctd->num_elts);
                                next_ty = ctd->pointee_or_elem;
                            } else if (ctd && ctd->kind == TypeDesc::Kind::Vector) {
                                elem_stride = std::max(1u, type_size_align(local_mod, ctd->pointee_or_elem).first);
                                arr_count = std::max(1u, ctd->num_elts);
                                next_ty = ctd->pointee_or_elem;
                            }
                        }
                        int64_t c_idx = 0;
                        if (get_const_i64(idx_vid, &c_idx)) {
                            ap.byte_off += c_idx * static_cast<int64_t>(elem_stride);
                        } else if (elem_stride > 0u) {
                            const auto idx_l = get_lanes(idx_vid);
                            if (!idx_l.empty() && ap.dyn_idx_id == 0u) {
                                ap.dyn_idx_id = idx_l[0];
                                ap.dyn_stride = elem_stride;
                                if (arr_count > 0u) {
                                    ap.dyn_count = std::min(arr_count, 32u);
                                } else if (ap.alloca_id < alloca_objs.size() &&
                                           alloca_objs[ap.alloca_id].total_bytes > 0u) {
                                    const uint32_t rem =
                                        (ap.byte_off >= 0 &&
                                         static_cast<uint32_t>(ap.byte_off) <
                                             alloca_objs[ap.alloca_id].total_bytes)
                                            ? (alloca_objs[ap.alloca_id].total_bytes -
                                               static_cast<uint32_t>(ap.byte_off))
                                            : elem_stride;
                                    ap.dyn_count = std::clamp(rem / elem_stride, 1u, 32u);
                                } else {
                                    ap.dyn_count = 1u;
                                }
                            }
                        }
                        cur_ty = next_ty;
                    }
                    alloca_ptrs[bi.val_id] = ap;
                    break;
                }
                if (auto ibit = imageblock_ptrs.find(base_ptr_vid); ibit != imageblock_ptrs.end()) {
                    ImageblockPtr ibp = ibit->second;
                    int64_t goff = 0;
                    if (compute_gep_const_offset(local_mod, values, cur_ty, base_ptr_vid,
                                                 bi.ops.size() > 2u ? &bi.ops[2] : nullptr,
                                                 bi.ops.size() > 2u ? (bi.ops.size() - 2u) : 0u,
                                                 get_const_i64, &goff)) {
                        ibp.byte_off += static_cast<int32_t>(goff);
                    }
                    imageblock_ptrs[bi.val_id] = ibp;
                    val_lanes[bi.val_id] = {zero_const(ValueType::Ptr64)};
                    break;
                }
                GlobalPtr gp{};
                if (resolve_global_ptr_const(local_mod, values, const_global_ptr, base_ptr_vid, &gp)) {
                    int64_t goff = 0;
                    if (compute_gep_const_offset(local_mod, values, cur_ty, base_ptr_vid,
                                                 bi.ops.size() > 2u ? &bi.ops[2] : nullptr,
                                                 bi.ops.size() > 2u ? (bi.ops.size() - 2u) : 0u,
                                                 get_const_i64, &goff)) {
                        const_global_ptr[bi.val_id] = GlobalPtr{gp.gvid, gp.off + goff};
                        break;
                    }
                }
                bool is_local_as = false;
                {
                    const uint32_t pty_id = (base_ptr_vid < values.size()) ? values[base_ptr_vid].type_id : 0u;
                    const TypeDesc* ptd = local_mod.get_type(pty_id);
                    const TypeDesc* rtd = local_mod.get_type(bi.type_id);
                    is_local_as =
                        is_addrspace3_ptr(base_ptr_vid) ||
                        (rtd && rtd->kind == TypeDesc::Kind::Pointer && rtd->addrspace == 3u);
                    const bool unsupported_as =
                        (ptd && ptd->kind == TypeDesc::Kind::Pointer &&
                         (ptd->addrspace == 4u || ptd->addrspace == 5u)) ||
                        (rtd && rtd->kind == TypeDesc::Kind::Pointer &&
                         (rtd->addrspace == 4u || rtd->addrspace == 5u));
                    const bool is_global_val =
                        (base_ptr_vid < values.size() &&
                         values[base_ptr_vid].kind == BcModule::ValKind::Global);
                    if (unsupported_as || texture_slot_of.count(base_ptr_vid) ||
                        sampler_slot_of.count(base_ptr_vid) ||
                        (!is_local_as && !is_global_val && ptd && ptd->kind != TypeDesc::Kind::Pointer)) {
                        val_lanes[bi.val_id] = {zero_const(ValueType::Ptr64)};
                        break;
                    }
                }
                const auto ptr_l = get_lanes(base_ptr_vid);
                if (ptr_l.empty()) break;
                if (cur_ty == 0u && base_ptr_vid < values.size()) {
                    const TypeDesc* pt = local_mod.get_type(values[base_ptr_vid].type_id);
                    if (pt && pt->kind == TypeDesc::Kind::Pointer && !pt->opaque_ptr) {
                        cur_ty = pt->pointee_or_elem;
                    } else if (values[base_ptr_vid].kind == BcModule::ValKind::Global &&
                               values[base_ptr_vid].index < local_mod.globals.size()) {
                        cur_ty = global_pointee_type(local_mod, local_mod.globals[values[base_ptr_vid].index]);
                    }
                }
                int64_t const_off = 0;
                uint32_t dyn_off_id = 0u;
                for (size_t k = 2u; k < bi.ops.size(); ++k) {
                    const uint32_t idx_vid = static_cast<uint32_t>(bi.ops[k]);
                    uint32_t elem_stride = 0u;
                    uint32_t next_ty = cur_ty;
                    if (k == 2u) {
                        elem_stride = std::max(1u, type_size_align(local_mod, cur_ty).first);
                    } else {
                        const TypeDesc* ctd = local_mod.get_type(cur_ty);
                        if (ctd && ctd->kind == TypeDesc::Kind::Struct) {
                            int64_t f_idx = 0;
                            (void)get_const_i64(idx_vid, &f_idx);
                            const uint32_t fi = f_idx >= 0 ? static_cast<uint32_t>(f_idx) : 0u;
                            const_off += static_cast<int64_t>(struct_member_offset(local_mod, cur_ty, fi));
                            cur_ty = (fi < ctd->members.size()) ? ctd->members[fi] : 0u;
                            continue;
                        } else if (ctd && ctd->kind == TypeDesc::Kind::Array) {
                            const auto [es, ea] = type_size_align(local_mod, ctd->pointee_or_elem);
                            const uint32_t al = std::max(1u, ea);
                            elem_stride = std::max(1u, (es + al - 1u) & ~(al - 1u));
                            next_ty = ctd->pointee_or_elem;
                        } else if (ctd && ctd->kind == TypeDesc::Kind::Vector) {
                            elem_stride = std::max(1u, type_size_align(local_mod, ctd->pointee_or_elem).first);
                            next_ty = ctd->pointee_or_elem;
                        }
                    }
                    int64_t c_idx = 0;
                    if (get_const_i64(idx_vid, &c_idx)) {
                        const_off += c_idx * static_cast<int64_t>(elem_stride);
                    } else if (elem_stride > 0u) {
                        const auto idx_l = get_lanes(idx_vid);
                        if (!idx_l.empty()) {
                            uint32_t term_id = idx_l[0];
                            if (elem_stride != 1u) {
                                uint32_t sc_id = 0u;
                                {
                                    Inst& sc = emit_inst(Op::ConstU32, ValueType::U32);
                                    sc.imm_bits = elem_stride;
                                    sc_id = sc.id;
                                }
                                Inst& mul = emit_inst(Op::IMul, ValueType::U32);
                                mul.operands = {idx_l[0], sc_id};
                                term_id = mul.id;
                            }
                            if (dyn_off_id == 0u) {
                                dyn_off_id = term_id;
                            } else {
                                Inst& add = emit_inst(Op::IAdd, ValueType::U32);
                                add.operands = {dyn_off_id, term_id};
                                dyn_off_id = add.id;
                            }
                        }
                    }
                    cur_ty = next_ty;
                }
                uint32_t res_ptr = ptr_l[0];
                if (is_local_as) {
                    if (const_off != 0) {
                        uint32_t cid = 0u;
                        {
                            Inst& c = emit_inst(Op::ConstU32, ValueType::U32);
                            c.imm_bits = static_cast<uint32_t>(const_off);
                            cid = c.id;
                        }
                        Inst& add = emit_inst(Op::IAdd, ValueType::U32);
                        add.operands = {res_ptr, cid};
                        res_ptr = add.id;
                    }
                    if (dyn_off_id != 0u) {
                        Inst& add = emit_inst(Op::IAdd, ValueType::U32);
                        add.operands = {res_ptr, dyn_off_id};
                        res_ptr = add.id;
                    }
                } else {
                    if (const_off != 0) {
                        Inst& pai = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                        pai.operands = {res_ptr};
                        pai.offset_bytes = static_cast<int32_t>(const_off);
                        res_ptr = pai.id;
                    }
                    if (dyn_off_id != 0u) {
                        Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                        pa.operands = {res_ptr, dyn_off_id};
                        res_ptr = pa.id;
                    }
                }
                val_lanes[bi.val_id] = {res_ptr};
                break;
            }
            case BcInst::Opcode::Load: {
                if (bi.ops.empty()) break;
                const uint32_t ptr_vid = static_cast<uint32_t>(bi.ops[0]);
                std::vector<FlatLaneLayout> lane_info;
                collect_flat_lane_offsets(local_mod, bi.type_id, 0u, lane_info);
                if (lane_info.empty()) {
                    lane_info.push_back(FlatLaneLayout{0u, scalar_byte_width(local_mod, bi.type_id),
                                                       local_mod.scalar_snap_type(bi.type_id), bi.type_id});
                }
                if (auto ait = alloca_ptrs.find(ptr_vid);
                    ait != alloca_ptrs.end() && ait->second.alloca_id < alloca_objs.size()) {
                    const AllocaPtr ap = ait->second;
                    AllocaObj& obj = alloca_objs[ap.alloca_id];
                    auto read_slot_snapshot = [&](int64_t off, const FlatLaneLayout& l,
                                                  AllocaSlot** out_exact_sl = nullptr) -> uint32_t {
                        const AllocaSlotRef ref =
                            find_alloca_slot_containing(obj, off, l.byte_width);
                        AllocaSlot* sl = ref.slot;
                        if (out_exact_sl) *out_exact_sl = (ref.sub_off == 0u) ? sl : nullptr;
                        if (!sl) return zero_const(l.snap_type);
                        if (sl->snap_type == ValueType::Ptr64 && l.snap_type == ValueType::Ptr64) {
                            Inst& mv = emit_inst(Op::Mov, ValueType::Ptr64);
                            mv.operands = {sl->vreg_id};
                            return mv.id;
                        }
                        if (sl->snap_type == ValueType::Ptr64 || l.snap_type == ValueType::Ptr64) {
                            return zero_const(l.snap_type);
                        }
                        // Wide 4-byte union load spanning two adjacent 2-byte slots (e.g. half2 -> float).
                        if (l.byte_width == 4u && sl->byte_width == 2u && ref.sub_off == 0u) {
                            if (AllocaSlot* sl_hi = find_alloca_slot(obj, off + 2);
                                sl_hi && sl_hi->byte_width == 2u &&
                                sl_hi->snap_type != ValueType::Ptr64) {
                                uint32_t lo_id = 0u, hi_id = 0u, sh16_id = 0u, hi_sh_id = 0u,
                                         or_id = 0u;
                                {
                                    Inst& z0 = emit_inst(Op::ZExt, ValueType::U32);
                                    z0.operands = {sl->vreg_id};
                                    lo_id = z0.id;
                                }
                                {
                                    Inst& z1 = emit_inst(Op::ZExt, ValueType::U32);
                                    z1.operands = {sl_hi->vreg_id};
                                    hi_id = z1.id;
                                }
                                {
                                    Inst& c16 = emit_inst(Op::ConstU32, ValueType::U32);
                                    c16.imm_bits = 16u;
                                    sh16_id = c16.id;
                                }
                                {
                                    Inst& sh = emit_inst(Op::Shl, ValueType::U32);
                                    sh.operands = {hi_id, sh16_id};
                                    hi_sh_id = sh.id;
                                }
                                {
                                    Inst& bo = emit_inst(Op::BitOr, ValueType::U32);
                                    bo.operands = {lo_id, hi_sh_id};
                                    or_id = bo.id;
                                }
                                if (l.snap_type == ValueType::U32) return or_id;
                                Inst& mv = emit_inst(Op::Mov, l.snap_type);
                                mv.operands = {or_id};
                                return mv.id;
                            }
                        }
                        // Sub-word union load (16-bit at off+0/2 or 8-bit at off+0..3 from 32-bit slot,
                        // or 8-bit at off+0/1 from 16-bit slot).
                        if (l.byte_width < sl->byte_width &&
                            (sl->byte_width == 4u || sl->byte_width == 2u)) {
                            const bool slot32 = (sl->byte_width == 4u);
                            const ValueType u_ty = slot32 ? ValueType::U32 : ValueType::U16;
                            uint32_t raw_id = 0u;
                            {
                                Inst& mv = emit_inst(Op::Mov, u_ty);
                                mv.operands = {sl->vreg_id};
                                raw_id = mv.id;
                            }
                            if (ref.sub_off > 0u) {
                                uint32_t shc_id = 0u;
                                {
                                    Inst& sc = emit_inst(Op::ConstU32, u_ty);
                                    sc.imm_bits = ref.sub_off * 8u;
                                    shc_id = sc.id;
                                }
                                Inst& sr = emit_inst(Op::Shr, u_ty);
                                sr.operands = {raw_id, shc_id};
                                raw_id = sr.id;
                            }
                            if (l.byte_width == 1u) {
                                uint32_t mc_id = 0u;
                                {
                                    Inst& mc = emit_inst(Op::ConstU32, u_ty);
                                    mc.imm_bits = 0xffu;
                                    mc_id = mc.id;
                                }
                                Inst& an = emit_inst(Op::BitAnd, u_ty);
                                an.operands = {raw_id, mc_id};
                                raw_id = an.id;
                            } else if (slot32 && l.byte_width == 2u && !is_half_type(l.snap_type)) {
                                uint32_t mc_id = 0u;
                                {
                                    Inst& mc = emit_inst(Op::ConstU32, ValueType::U32);
                                    mc.imm_bits = 0xffffu;
                                    mc_id = mc.id;
                                }
                                Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                an.operands = {raw_id, mc_id};
                                raw_id = an.id;
                            }
                            const bool s_h = !slot32;
                            const bool d_h = is_half_type(l.snap_type);
                            if (s_h != d_h) {
                                Inst& cv = emit_inst(s_h ? Op::ZExt : Op::ITrunc, l.snap_type);
                                cv.operands = {raw_id};
                                return cv.id;
                            }
                            if (l.snap_type == u_ty) return raw_id;
                            Inst& mv = emit_inst(Op::Mov, l.snap_type);
                            mv.operands = {raw_id};
                            return mv.id;
                        }
                        const bool s_h = is_half_type(sl->snap_type);
                        const bool d_h = is_half_type(l.snap_type);
                        if (s_h == d_h) {
                            Inst& mv = emit_inst(Op::Mov, l.snap_type);
                            mv.operands = {sl->vreg_id};
                            return mv.id;
                        }
                        Inst& mv = emit_inst(s_h ? Op::ZExt : Op::ITrunc, l.snap_type);
                        mv.operands = {sl->vreg_id};
                        return mv.id;
                    };
                    std::vector<uint32_t> res;
                    res.reserve(lane_info.size());
                    if (ap.dyn_idx_id == 0u || ap.dyn_count <= 1u) {
                        for (size_t li = 0u; li < lane_info.size(); ++li) {
                            const auto& l = lane_info[li];
                            const int64_t off = ap.byte_off + static_cast<int64_t>(l.off_bytes);
                            AllocaSlot* sl = nullptr;
                            const uint32_t loaded_id = read_slot_snapshot(off, l, &sl);
                            if (sl && lane_info.size() == 1u) {
                                if (sl->tex_slot >= 0) texture_slot_of[bi.val_id] = static_cast<uint32_t>(sl->tex_slot);
                                if (sl->samp_slot >= 0) sampler_slot_of[bi.val_id] = static_cast<uint32_t>(sl->samp_slot);
                                if (sl->inline_samp_slot >= 0) {
                                    inline_sampler_slots[bi.val_id] = static_cast<uint32_t>(sl->inline_samp_slot);
                                }
                                if (sl->has_const_gp) const_global_ptr[bi.val_id] = sl->const_gp;
                            }
                            res.push_back(loaded_id);
                        }
                    } else {
                        for (const auto& l : lane_info) {
                            uint32_t acc = zero_const(l.snap_type);
                            bool has_first = false;
                            for (uint32_t k = 0u; k < ap.dyn_count; ++k) {
                                const int64_t off =
                                    ap.byte_off + static_cast<int64_t>(k) * static_cast<int64_t>(ap.dyn_stride) +
                                    static_cast<int64_t>(l.off_bytes);
                                if (!find_alloca_slot_containing(obj, off, l.byte_width).slot) continue;
                                const uint32_t snap = read_slot_snapshot(off, l);
                                if (!has_first) {
                                    acc = snap;
                                    has_first = true;
                                } else {
                                    uint32_t kc_id = 0u, eq_id = 0u;
                                    {
                                        Inst& kc = emit_inst(Op::ConstU32, ValueType::U32);
                                        kc.imm_bits = k;
                                        kc_id = kc.id;
                                    }
                                    {
                                        Inst& eq = emit_inst(Op::ICmp, ValueType::U32);
                                        eq.comp = static_cast<uint8_t>(CmpPred::Eq);
                                        eq.flag = true;
                                        eq.operands = {ap.dyn_idx_id, kc_id};
                                        eq_id = eq.id;
                                    }
                                    Inst& sel = emit_inst(Op::Select, l.snap_type);
                                    sel.operands = {eq_id, snap, acc};
                                    acc = sel.id;
                                }
                            }
                            res.push_back(acc);
                        }
                    }
                    val_lanes[bi.val_id] = std::move(res);
                    break;
                }
                if (auto ibit = imageblock_ptrs.find(ptr_vid); ibit != imageblock_ptrs.end()) {
                    const ImageblockPtr& ibp = ibit->second;
                    out_fn->uses_imageblock = true;
                    std::vector<uint32_t> res;
                    res.reserve(lane_info.size());
                    uint32_t max_end = 0u;
                    for (const auto& l : lane_info) {
                        Inst& r = emit_inst(Op::ImageblockRead, l.snap_type);
                        const int32_t boff = ibp.byte_off + static_cast<int32_t>(l.off_bytes);
                        r.offset_bytes = boff;
                        r.flag = (l.byte_width == 1u);
                        if (ibp.coord_x_id != 0u && ibp.coord_y_id != 0u) {
                            r.operands.push_back(ibp.coord_x_id);
                            r.operands.push_back(ibp.coord_y_id);
                            if (ibp.sample_id != 0u) r.operands.push_back(ibp.sample_id);
                        }
                        if (boff >= 0) {
                            max_end = std::max(max_end, static_cast<uint32_t>(boff) + l.byte_width);
                        }
                        res.push_back(r.id);
                    }
                    out_fn->imageblock_bytes_per_sample =
                        std::max(out_fn->imageblock_bytes_per_sample, max_end);
                    val_lanes[bi.val_id] = std::move(res);
                    break;
                }
                GlobalPtr gp{};
                if (resolve_global_ptr_const(local_mod, values, const_global_ptr, ptr_vid, &gp)) {
                    auto git = static_globals.global_mem.find(gp.gvid);
                    if (git != static_globals.global_mem.end()) {
                        std::vector<uint32_t> res;
                        std::vector<uint64_t> int_vals;
                        const bool all_int = is_int_or_int_vec_type(local_mod, bi.type_id);
                        for (const auto& l : lane_info) {
                            const uint64_t raw = read_le_bytes(git->second, gp.off + l.off_bytes, l.byte_width);
                            const uint32_t lbw = scalar_bit_width(local_mod, l.llvm_type_id);
                            const uint64_t val = raw & mask_for_bits(lbw);
                            const Op cop = (l.snap_type == ValueType::F16) ? Op::ConstF16
                                         : (l.snap_type == ValueType::F32 ? Op::ConstF32 : Op::ConstU32);
                            Inst& ci = emit_inst(cop, l.snap_type);
                            ci.imm_bits = val;
                            res.push_back(ci.id);
                            if (all_int) int_vals.push_back(val);
                        }
                        val_lanes[bi.val_id] = std::move(res);
                        if (all_int) const_int_vals[bi.val_id] = std::move(int_vals);
                        break;
                    }
                }
                const uint32_t ptr_ty_id = (ptr_vid < values.size()) ? values[ptr_vid].type_id : 0u;
                const TypeDesc* ptr_td = local_mod.get_type(ptr_ty_id);
                const bool is_local_ptr = is_addrspace3_ptr(ptr_vid);
                if ((ptr_td && ptr_td->kind == TypeDesc::Kind::Pointer &&
                     (ptr_td->addrspace == 4u || ptr_td->addrspace == 5u)) ||
                    (!is_local_ptr && ptr_td && ptr_td->kind != TypeDesc::Kind::Pointer) ||
                    texture_slot_of.count(ptr_vid) || sampler_slot_of.count(ptr_vid)) {
                    std::vector<uint32_t> res;
                    res.reserve(lane_info.size());
                    for (const auto& l : lane_info) res.push_back(zero_const(l.snap_type));
                    val_lanes[bi.val_id] = std::move(res);
                    break;
                }
                const auto ptr_l = get_lanes(ptr_vid);
                if (ptr_l.empty()) break;
                std::vector<uint32_t> res;
                res.reserve(lane_info.size());
                for (const auto& l : lane_info) {
                    if (is_local_ptr) {
                        Inst& ld = emit_inst(Op::LoadLocal, l.snap_type);
                        ld.operands = {ptr_l[0]};
                        ld.offset_bytes = static_cast<int32_t>(l.off_bytes);
                        ld.flag = (l.byte_width == 1u);
                        res.push_back(ld.id);
                    } else {
                        uint32_t addr_id = ptr_l[0];
                        if (l.off_bytes > 0u) {
                            Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                            pa.operands = {ptr_l[0]};
                            pa.offset_bytes = static_cast<int32_t>(l.off_bytes);
                            addr_id = pa.id;
                        }
                        Inst& ld = emit_inst(Op::LoadGlobal, l.snap_type);
                        ld.operands = {addr_id};
                        ld.flag = (l.byte_width == 1u);
                        res.push_back(ld.id);
                    }
                }
                val_lanes[bi.val_id] = std::move(res);
                break;
            }
            case BcInst::Opcode::Store: {
                if (bi.ops.size() < 2u) break;
                const uint32_t st_ptr_vid = static_cast<uint32_t>(bi.ops[0]);
                const uint32_t st_val_vid = static_cast<uint32_t>(bi.ops[1]);
                if (auto ait = alloca_ptrs.find(st_ptr_vid);
                    ait != alloca_ptrs.end() && ait->second.alloca_id < alloca_objs.size()) {
                    const AllocaPtr ap = ait->second;
                    AllocaObj& obj = alloca_objs[ap.alloca_id];
                    std::vector<FlatLaneLayout> lane_info;
                    collect_flat_lane_offsets(local_mod, bi.type_id, 0u, lane_info);
                    if (lane_info.empty()) {
                        lane_info.push_back(FlatLaneLayout{0u, scalar_byte_width(local_mod, bi.type_id),
                                                           local_mod.scalar_snap_type(bi.type_id), bi.type_id});
                    }
                    const auto val_l = get_lanes(st_val_vid);
                    auto commit_slot = [&](AllocaSlot* target, uint32_t new_val, uint32_t cond_eq_id) {
                        uint32_t wr_val = new_val;
                        if (cond_eq_id != 0u) {
                            uint32_t old_id = 0u;
                            {
                                Inst& old_mv = emit_inst(Op::Mov, target->snap_type);
                                old_mv.operands = {target->vreg_id};
                                old_id = old_mv.id;
                            }
                            Inst& sel = emit_inst(Op::Select, target->snap_type);
                            sel.operands = {cond_eq_id, new_val, old_id};
                            wr_val = sel.id;
                        }
                        Inst& wr = emit_inst(Op::Mov, target->snap_type);
                        wr.aux_id = target->vreg_id;
                        wr.operands = {wr_val};
                    };
                    auto write_alloca_lane = [&](int64_t off, const FlatLaneLayout& l,
                                                 uint32_t raw_src_id, uint32_t cond_eq_id,
                                                 bool propagate_meta) {
                        const AllocaSlotRef ref =
                            find_alloca_slot_containing(obj, off, l.byte_width);
                        AllocaSlot* sl = ref.slot;
                        if (!sl) return;
                        if (propagate_meta && ref.sub_off == 0u) {
                            if (auto tit = texture_slot_of.find(st_val_vid); tit != texture_slot_of.end()) {
                                sl->tex_slot = static_cast<int32_t>(tit->second);
                            }
                            if (auto sit = sampler_slot_of.find(st_val_vid); sit != sampler_slot_of.end()) {
                                sl->samp_slot = static_cast<int32_t>(sit->second);
                            }
                            if (auto isit = inline_sampler_slots.find(st_val_vid);
                                isit != inline_sampler_slots.end()) {
                                sl->inline_samp_slot = static_cast<int32_t>(isit->second);
                            }
                            GlobalPtr sgp{};
                            if (resolve_global_ptr_const(local_mod, values, const_global_ptr, st_val_vid,
                                                         &sgp)) {
                                sl->has_const_gp = true;
                                sl->const_gp = sgp;
                            }
                        }
                        if (raw_src_id == 0u) return;
                        if (sl->snap_type == ValueType::Ptr64 || l.snap_type == ValueType::Ptr64) {
                            if (sl->snap_type == l.snap_type) {
                                commit_slot(sl, raw_src_id, cond_eq_id);
                            }
                            return;
                        }
                        // Wide 4-byte union store spanning two adjacent 2-byte slots (e.g. float -> half2).
                        if (l.byte_width == 4u && sl->byte_width == 2u && ref.sub_off == 0u) {
                            if (AllocaSlot* sl_hi = find_alloca_slot(obj, off + 2);
                                sl_hi && sl_hi->byte_width == 2u &&
                                sl_hi->snap_type != ValueType::Ptr64) {
                                uint32_t src_u32 = raw_src_id;
                                if (l.snap_type != ValueType::U32) {
                                    Inst& mv = emit_inst(Op::Mov, ValueType::U32);
                                    mv.operands = {raw_src_id};
                                    src_u32 = mv.id;
                                }
                                uint32_t lo_id = 0u, sh16_id = 0u, hi32_id = 0u, hi_id = 0u;
                                {
                                    Inst& t0 = emit_inst(Op::ITrunc, sl->snap_type);
                                    t0.operands = {src_u32};
                                    lo_id = t0.id;
                                }
                                {
                                    Inst& c16 = emit_inst(Op::ConstU32, ValueType::U32);
                                    c16.imm_bits = 16u;
                                    sh16_id = c16.id;
                                }
                                {
                                    Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                                    sr.operands = {src_u32, sh16_id};
                                    hi32_id = sr.id;
                                }
                                {
                                    Inst& t1 = emit_inst(Op::ITrunc, sl_hi->snap_type);
                                    t1.operands = {hi32_id};
                                    hi_id = t1.id;
                                }
                                commit_slot(sl, lo_id, cond_eq_id);
                                commit_slot(sl_hi, hi_id, cond_eq_id);
                                return;
                            }
                        }
                        // Sub-word read-modify-write union store (e.g. half at off+0/off+2 into
                        // `alloca float`, or i8 at off+0..3 into 32-bit/16-bit slot).
                        if (l.byte_width < sl->byte_width &&
                            (sl->byte_width == 4u || sl->byte_width == 2u)) {
                            const bool slot32 = (sl->byte_width == 4u);
                            const ValueType u_ty = slot32 ? ValueType::U32 : ValueType::U16;
                            const bool s_h = is_half_type(l.snap_type);
                            uint32_t w_id = raw_src_id;
                            if (slot32) {
                                if (s_h) {
                                    Inst& ze = emit_inst(Op::ZExt, ValueType::U32);
                                    ze.operands = {raw_src_id};
                                    w_id = ze.id;
                                } else if (l.snap_type != ValueType::U32) {
                                    Inst& mv = emit_inst(Op::Mov, ValueType::U32);
                                    mv.operands = {raw_src_id};
                                    w_id = mv.id;
                                }
                            } else {
                                if (!s_h) {
                                    Inst& tr = emit_inst(Op::ITrunc, ValueType::U16);
                                    tr.operands = {raw_src_id};
                                    w_id = tr.id;
                                } else if (l.snap_type != ValueType::U16) {
                                    Inst& mv = emit_inst(Op::Mov, ValueType::U16);
                                    mv.operands = {raw_src_id};
                                    w_id = mv.id;
                                }
                            }
                            const uint32_t val_mask = (l.byte_width == 1u) ? 0xffu : 0xffffu;
                            if (l.byte_width == 1u || (!s_h && slot32)) {
                                uint32_t vm_id = 0u;
                                {
                                    Inst& mc = emit_inst(Op::ConstU32, u_ty);
                                    mc.imm_bits = val_mask;
                                    vm_id = mc.id;
                                }
                                Inst& an = emit_inst(Op::BitAnd, u_ty);
                                an.operands = {w_id, vm_id};
                                w_id = an.id;
                            }
                            if (ref.sub_off > 0u) {
                                uint32_t shc_id = 0u;
                                {
                                    Inst& sc = emit_inst(Op::ConstU32, u_ty);
                                    sc.imm_bits = ref.sub_off * 8u;
                                    shc_id = sc.id;
                                }
                                Inst& sh = emit_inst(Op::Shl, u_ty);
                                sh.operands = {w_id, shc_id};
                                w_id = sh.id;
                            }
                            uint32_t old_u_id = 0u, keep_id = 0u, clr_id = 0u, pack_id = 0u;
                            {
                                Inst& om = emit_inst(Op::Mov, u_ty);
                                om.operands = {sl->vreg_id};
                                old_u_id = om.id;
                            }
                            const uint32_t keep_mask =
                                slot32 ? ~(val_mask << (ref.sub_off * 8u))
                                       : (static_cast<uint32_t>(~(val_mask << (ref.sub_off * 8u))) &
                                          0xffffu);
                            {
                                Inst& km = emit_inst(Op::ConstU32, u_ty);
                                km.imm_bits = keep_mask;
                                keep_id = km.id;
                            }
                            {
                                Inst& cl = emit_inst(Op::BitAnd, u_ty);
                                cl.operands = {old_u_id, keep_id};
                                clr_id = cl.id;
                            }
                            {
                                Inst& pk = emit_inst(Op::BitOr, u_ty);
                                pk.operands = {clr_id, w_id};
                                pack_id = pk.id;
                            }
                            uint32_t new_val = pack_id;
                            if (sl->snap_type != u_ty) {
                                Inst& mv = emit_inst(Op::Mov, sl->snap_type);
                                mv.operands = {pack_id};
                                new_val = mv.id;
                            }
                            commit_slot(sl, new_val, cond_eq_id);
                            return;
                        }
                        uint32_t src_id = raw_src_id;
                        const bool s_h = is_half_type(l.snap_type);
                        const bool d_h = is_half_type(sl->snap_type);
                        if (s_h != d_h) {
                            Inst& cv = emit_inst(s_h ? Op::ZExt : Op::ITrunc, sl->snap_type);
                            cv.operands = {src_id};
                            src_id = cv.id;
                        }
                        commit_slot(sl, src_id, cond_eq_id);
                    };
                    if (ap.dyn_idx_id == 0u || ap.dyn_count <= 1u) {
                        for (size_t li = 0u; li < lane_info.size(); ++li) {
                            const auto& l = lane_info[li];
                            const int64_t off = ap.byte_off + static_cast<int64_t>(l.off_bytes);
                            const uint32_t raw_src = (li < val_l.size()) ? val_l[li] : 0u;
                            write_alloca_lane(off, l, raw_src, 0u, lane_info.size() == 1u);
                        }
                    } else if (!val_l.empty()) {
                        for (uint32_t k = 0u; k < ap.dyn_count; ++k) {
                            uint32_t kc_id = 0u, eq_id = 0u;
                            {
                                Inst& kc = emit_inst(Op::ConstU32, ValueType::U32);
                                kc.imm_bits = k;
                                kc_id = kc.id;
                            }
                            {
                                Inst& eq = emit_inst(Op::ICmp, ValueType::U32);
                                eq.comp = static_cast<uint8_t>(CmpPred::Eq);
                                eq.flag = true;
                                eq.operands = {ap.dyn_idx_id, kc_id};
                                eq_id = eq.id;
                            }
                            for (size_t li = 0u; li < lane_info.size() && li < val_l.size(); ++li) {
                                const auto& l = lane_info[li];
                                const int64_t off =
                                    ap.byte_off + static_cast<int64_t>(k) * static_cast<int64_t>(ap.dyn_stride) +
                                    static_cast<int64_t>(l.off_bytes);
                                write_alloca_lane(off, l, val_l[li], eq_id, false);
                            }
                        }
                    }
                    break;
                }
                if (auto ibit = imageblock_ptrs.find(st_ptr_vid); ibit != imageblock_ptrs.end()) {
                    const ImageblockPtr& ibp = ibit->second;
                    out_fn->uses_imageblock = true;
                    const auto val_l = get_lanes(st_val_vid);
                    std::vector<FlatLaneLayout> lane_info;
                    collect_flat_lane_offsets(local_mod, bi.type_id, 0u, lane_info);
                    if (lane_info.empty()) {
                        lane_info.push_back(FlatLaneLayout{0u, scalar_byte_width(local_mod, bi.type_id),
                                                           local_mod.scalar_snap_type(bi.type_id), bi.type_id});
                    }
                    uint32_t max_end = 0u;
                    for (size_t li = 0u; li < lane_info.size() && li < val_l.size(); ++li) {
                        const auto& l = lane_info[li];
                        Inst& w = emit_inst(Op::ImageblockWrite, l.snap_type);
                        const int32_t boff = ibp.byte_off + static_cast<int32_t>(l.off_bytes);
                        w.offset_bytes = boff;
                        w.flag = (l.byte_width == 1u);
                        w.operands.push_back(val_l[li]);
                        if (ibp.coord_x_id != 0u && ibp.coord_y_id != 0u) {
                            w.operands.push_back(ibp.coord_x_id);
                            w.operands.push_back(ibp.coord_y_id);
                            if (ibp.sample_id != 0u) w.operands.push_back(ibp.sample_id);
                        }
                        if (boff >= 0) {
                            max_end = std::max(max_end, static_cast<uint32_t>(boff) + l.byte_width);
                        }
                    }
                    out_fn->imageblock_bytes_per_sample =
                        std::max(out_fn->imageblock_bytes_per_sample, max_end);
                    break;
                }
                const uint32_t st_ptr_ty_id = (st_ptr_vid < values.size()) ? values[st_ptr_vid].type_id : 0u;
                const TypeDesc* st_ptr_td = local_mod.get_type(st_ptr_ty_id);
                const bool is_local_st = is_addrspace3_ptr(st_ptr_vid);
                if ((st_ptr_td && st_ptr_td->kind == TypeDesc::Kind::Pointer &&
                     (st_ptr_td->addrspace == 4u || st_ptr_td->addrspace == 5u)) ||
                    (!is_local_st && st_ptr_td && st_ptr_td->kind != TypeDesc::Kind::Pointer) ||
                    texture_slot_of.count(st_ptr_vid) || sampler_slot_of.count(st_ptr_vid)) {
                    break;
                }
                const auto ptr_l = get_lanes(st_ptr_vid);
                const auto val_l = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                if (ptr_l.empty() || val_l.empty()) break;
                std::vector<FlatLaneLayout> lane_info;
                collect_flat_lane_offsets(local_mod, bi.type_id, 0u, lane_info);
                for (size_t l = 0; l < val_l.size(); ++l) {
                    const uint32_t off_bytes = (l < lane_info.size())
                                                   ? lane_info[l].off_bytes
                                                   : static_cast<uint32_t>(l * 4u);
                    const uint32_t bw = (l < lane_info.size()) ? lane_info[l].byte_width : 4u;
                    if (is_local_st) {
                        Inst& st_ins = emit_inst(Op::StoreLocal, ValueType::Void);
                        st_ins.operands = {ptr_l[0], val_l[l]};
                        st_ins.offset_bytes = static_cast<int32_t>(off_bytes);
                        st_ins.flag = (bw == 1u);
                    } else {
                        uint32_t addr_id = ptr_l[0];
                        if (off_bytes > 0u) {
                            Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                            pa.operands = {ptr_l[0]};
                            pa.offset_bytes = static_cast<int32_t>(off_bytes);
                            addr_id = pa.id;
                        }
                        Inst& st_ins = emit_inst(Op::StoreGlobal, ValueType::Void);
                        st_ins.operands = {addr_id, val_l[l]};
                        st_ins.flag = (bw == 1u);
                    }
                }
                break;
            }
            case BcInst::Opcode::ExtractElt: {
                const uint32_t vec_vid = static_cast<uint32_t>(bi.ops[0]);
                const uint32_t idx_vid = static_cast<uint32_t>(bi.ops[1]);
                int64_t elem_s = 0;
                const bool is_const_idx = get_const_i64(idx_vid, &elem_s);
                if (is_const_idx) {
                    const uint32_t elem_i = elem_s >= 0 ? static_cast<uint32_t>(elem_s) : 0u;
                    std::vector<uint64_t> ci;
                    if (is_int_or_int_vec_type(local_mod, bi.type_id) &&
                        resolve_const_ints(vec_vid, &ci) && elem_i < ci.size()) {
                        record_const_int_lanes(bi.val_id, bi.type_id, {ci[elem_i]});
                        break;
                    }
                    const auto vec_l = get_lanes(vec_vid);
                    if (elem_i < vec_l.size()) val_lanes[bi.val_id] = {vec_l[elem_i]};
                } else {
                    const auto vec_l = get_lanes(vec_vid);
                    const auto idx_l = get_lanes(idx_vid);
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    if (vec_l.empty()) {
                        val_lanes[bi.val_id] = {zero_const(st)};
                    } else if (idx_l.empty() || vec_l.size() == 1u) {
                        val_lanes[bi.val_id] = {vec_l[0]};
                    } else {
                        const ValueType idx_ty =
                            (idx_vid < values.size()) ? local_mod.scalar_snap_type(values[idx_vid].type_id)
                                                      : ValueType::U32;
                        const ValueType cmp_ty = (idx_ty == ValueType::U16 || idx_ty == ValueType::I16)
                                                     ? ValueType::U16
                                                     : ValueType::U32;
                        uint32_t cur = vec_l[0];
                        for (size_t k = 1u; k < vec_l.size(); ++k) {
                            Inst& ck = emit_inst(Op::ConstU32, cmp_ty);
                            ck.imm_bits = static_cast<uint64_t>(k);
                            const uint32_t ck_id = ck.id;
                            Inst& cmp = emit_inst(Op::ICmp, cmp_ty);
                            cmp.comp = static_cast<uint8_t>(CmpPred::Eq);
                            cmp.operands = {idx_l[0], ck_id};
                            const uint32_t cmp_id = cmp.id;
                            Inst& sel = emit_inst(Op::Select, st);
                            sel.operands = {cmp_id, vec_l[k], cur};
                            cur = sel.id;
                        }
                        val_lanes[bi.val_id] = {cur};
                    }
                }
                break;
            }
            case BcInst::Opcode::InsertElt: {
                const uint32_t vec_vid = static_cast<uint32_t>(bi.ops[0]);
                const uint32_t elt_vid = static_cast<uint32_t>(bi.ops[1]);
                const uint32_t idx_vid = static_cast<uint32_t>(bi.ops[2]);
                int64_t elem_s = 0;
                const bool is_const_idx = get_const_i64(idx_vid, &elem_s);
                if (is_const_idx) {
                    const uint32_t elem_i = elem_s >= 0 ? static_cast<uint32_t>(elem_s) : 0u;
                    std::vector<uint64_t> v_ci, e_ci;
                    if (is_int_or_int_vec_type(local_mod, bi.type_id) &&
                        resolve_const_ints(vec_vid, &v_ci) && resolve_const_ints(elt_vid, &e_ci) &&
                        !e_ci.empty()) {
                        const uint32_t dst_lanes = local_mod.flat_lanes(bi.type_id);
                        if (v_ci.size() < dst_lanes) v_ci.resize(dst_lanes, 0ull);
                        if (elem_i < v_ci.size()) v_ci[elem_i] = e_ci[0];
                        record_const_int_lanes(bi.val_id, bi.type_id, v_ci);
                        break;
                    }
                    auto vec_l = get_lanes(vec_vid);
                    const auto elt_l = get_lanes(elt_vid);
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    const uint32_t dst_lanes = local_mod.flat_lanes(bi.type_id);
                    while (vec_l.size() < dst_lanes) vec_l.push_back(zero_const(st));
                    if (elem_i < vec_l.size() && !elt_l.empty()) vec_l[elem_i] = elt_l[0];
                    val_lanes[bi.val_id] = std::move(vec_l);
                } else {
                    auto vec_l = get_lanes(vec_vid);
                    const auto elt_l = get_lanes(elt_vid);
                    const auto idx_l = get_lanes(idx_vid);
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    const uint32_t dst_lanes = local_mod.flat_lanes(bi.type_id);
                    while (vec_l.size() < dst_lanes) vec_l.push_back(zero_const(st));
                    if (!elt_l.empty() && !idx_l.empty()) {
                        const ValueType idx_ty =
                            (idx_vid < values.size()) ? local_mod.scalar_snap_type(values[idx_vid].type_id)
                                                      : ValueType::U32;
                        const ValueType cmp_ty = (idx_ty == ValueType::U16 || idx_ty == ValueType::I16)
                                                     ? ValueType::U16
                                                     : ValueType::U32;
                        for (uint32_t k = 0u; k < dst_lanes; ++k) {
                            Inst& ck = emit_inst(Op::ConstU32, cmp_ty);
                            ck.imm_bits = static_cast<uint64_t>(k);
                            const uint32_t ck_id = ck.id;
                            Inst& cmp = emit_inst(Op::ICmp, cmp_ty);
                            cmp.comp = static_cast<uint8_t>(CmpPred::Eq);
                            cmp.operands = {idx_l[0], ck_id};
                            const uint32_t cmp_id = cmp.id;
                            Inst& sel = emit_inst(Op::Select, st);
                            sel.operands = {cmp_id, elt_l[0], vec_l[k]};
                            vec_l[k] = sel.id;
                        }
                    }
                    val_lanes[bi.val_id] = std::move(vec_l);
                }
                break;
            }
            case BcInst::Opcode::ShuffleVec: {
                if (bi.ops.size() < 3u) break;
                const uint32_t v0_vid = static_cast<uint32_t>(bi.ops[0]);
                const uint32_t v1_vid = static_cast<uint32_t>(bi.ops[1]);
                const uint32_t mask_vid = static_cast<uint32_t>(bi.ops[2]);
                const TypeDesc* v0t =
                    v0_vid < values.size() ? local_mod.get_type(values[v0_vid].type_id) : nullptr;
                const uint32_t res_lanes = local_mod.flat_lanes(bi.type_id);
                std::vector<uint32_t> mask_indices(res_lanes, 0u);
                if (mask_vid < values.size() && values[mask_vid].index < local_mod.constants.size()) {
                    const BcConst& mc = local_mod.constants[values[mask_vid].index];
                    if (mc.kind == BcConst::Kind::Data) {
                        for (size_t k = 0; k < std::min(mask_indices.size(), mc.elems.size()); ++k) {
                            mask_indices[k] = static_cast<uint32_t>(mc.elems[k]);
                        }
                    } else if (mc.kind == BcConst::Kind::Aggregate) {
                        for (size_t k = 0; k < std::min(mask_indices.size(), mc.elems.size()); ++k) {
                            const uint32_t ev = static_cast<uint32_t>(mc.elems[k]);
                            if (ev < values.size() &&
                                values[ev].kind == BcModule::ValKind::Const &&
                                values[ev].index < local_mod.constants.size()) {
                                const auto& ec = local_mod.constants[values[ev].index];
                                if (ec.kind == BcConst::Kind::Int) {
                                    mask_indices[k] = static_cast<uint32_t>(ec.int_val);
                                } else if (ec.kind == BcConst::Kind::Zero) {
                                    mask_indices[k] = 0u; // CST_CODE_NULL encodes i32 0 in aggregate masks!
                                } else {
                                    mask_indices[k] = UINT32_MAX; // undef/poison lane
                                }
                            }
                        }
                    }
                }
                std::vector<uint64_t> ci0, ci1;
                if (is_int_or_int_vec_type(local_mod, bi.type_id) &&
                    resolve_const_ints(v0_vid, &ci0) && resolve_const_ints(v1_vid, &ci1)) {
                    const uint32_t vlen = v0t ? v0t->num_elts : static_cast<uint32_t>(ci0.size());
                    std::vector<uint64_t> folded(res_lanes, 0ull);
                    for (uint32_t l = 0; l < res_lanes; ++l) {
                        const uint32_t src_i = mask_indices[l];
                        if (src_i < vlen && src_i < ci0.size()) folded[l] = ci0[src_i];
                        else if (src_i >= vlen && (src_i - vlen) < ci1.size()) folded[l] = ci1[src_i - vlen];
                    }
                    record_const_int_lanes(bi.val_id, bi.type_id, folded);
                    break;
                }
                const auto v0_l = get_lanes(v0_vid);
                const auto v1_l = get_lanes(v1_vid);
                const uint32_t vlen = v0t ? v0t->num_elts : static_cast<uint32_t>(v0_l.size());
                const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                std::vector<uint32_t> res(res_lanes, 0u);
                for (uint32_t l = 0; l < res_lanes; ++l) {
                    const uint32_t src_i = mask_indices[l];
                    if (src_i < vlen && src_i < v0_l.size() && v0_l[src_i] != 0u) res[l] = v0_l[src_i];
                    else if (src_i >= vlen && (src_i - vlen) < v1_l.size() && v1_l[src_i - vlen] != 0u) {
                        res[l] = v1_l[src_i - vlen];
                    } else {
                        res[l] = zero_const(st);
                    }
                }
                val_lanes[bi.val_id] = std::move(res);
                break;
            }
            case BcInst::Opcode::ExtractVal: {
                if (bi.ops.empty()) break;
                const uint32_t agg_vid = static_cast<uint32_t>(bi.ops[0]);
                uint32_t ty = agg_vid < values.size() ? values[agg_vid].type_id : 0u;
                uint32_t flat_off = 0u;
                for (size_t k = 1u; k < bi.ops.size(); ++k) {
                    const uint32_t idx = static_cast<uint32_t>(bi.ops[k]);
                    const TypeDesc* st = local_mod.get_type(ty);
                    if (st && st->kind == TypeDesc::Kind::Struct) {
                        for (uint32_t m = 0; m < idx && m < st->members.size(); ++m) {
                            flat_off += local_mod.flat_lanes(st->members[m]);
                        }
                        if (idx < st->members.size()) ty = st->members[idx];
                    } else if (st && st->kind == TypeDesc::Kind::Array) {
                        flat_off += idx * local_mod.flat_lanes(st->pointee_or_elem);
                        ty = st->pointee_or_elem;
                    }
                }
                const uint32_t take = local_mod.flat_lanes(bi.type_id);
                std::vector<uint64_t> agg_ints;
                if (is_int_aggregate_type(local_mod, bi.type_id) && resolve_const_ints(agg_vid, &agg_ints) &&
                    flat_off + take <= agg_ints.size()) {
                    std::vector<uint64_t> sliced(agg_ints.begin() + flat_off,
                                                 agg_ints.begin() + flat_off + take);
                    if (is_int_or_int_vec_type(local_mod, bi.type_id)) {
                        record_const_int_lanes(bi.val_id, bi.type_id, sliced);
                        break;
                    }
                    const_int_vals[bi.val_id] = std::move(sliced);
                }
                const auto agg_l = get_lanes(agg_vid);
                std::vector<uint32_t> res;
                for (uint32_t l = 0; l < take && flat_off + l < agg_l.size(); ++l) {
                    res.push_back(agg_l[flat_off + l]);
                }
                auto propagate_extract_agg = [&](AggSlotMap& amap,
                                                 std::unordered_map<uint32_t, uint32_t>& direct_map,
                                                 bool allow_fallback_zero) {
                    if (auto ait = amap.find(agg_vid); ait != amap.end()) {
                        const auto entries = ait->second;
                        for (const auto& [off, slot] : entries) {
                            if (off >= flat_off && off < flat_off + take) {
                                if (off == flat_off && !direct_map.count(bi.val_id)) {
                                    direct_map[bi.val_id] = slot;
                                }
                                amap[bi.val_id][off - flat_off] = slot;
                            }
                        }
                    } else if (allow_fallback_zero && flat_off == 0u &&
                               !direct_map.count(bi.val_id) && direct_map.count(agg_vid)) {
                        direct_map[bi.val_id] = direct_map[agg_vid];
                    }
                };
                propagate_extract_agg(agg_tex_slots, texture_slot_of, true);
                propagate_extract_agg(agg_samp_slots, sampler_slot_of, true);
                if (!sampler_slot_of.count(bi.val_id)) {
                    propagate_extract_agg(agg_isamp_slots, inline_sampler_slots, true);
                }
                val_lanes[bi.val_id] = std::move(res);
                break;
            }
            case BcInst::Opcode::InsertVal: {
                const uint32_t agg_vid = static_cast<uint32_t>(bi.ops[0]);
                const uint32_t elt_vid = static_cast<uint32_t>(bi.ops[1]);
                const uint32_t total = local_mod.flat_lanes(bi.type_id);
                uint32_t ty = bi.type_id;
                uint32_t flat_off = 0u;
                for (size_t k = 2u; k < bi.ops.size(); ++k) {
                    const uint32_t idx = static_cast<uint32_t>(bi.ops[k]);
                    const TypeDesc* st = local_mod.get_type(ty);
                    if (st && st->kind == TypeDesc::Kind::Struct) {
                        for (uint32_t m = 0; m < idx && m < st->members.size(); ++m) {
                            flat_off += local_mod.flat_lanes(st->members[m]);
                        }
                        if (idx < st->members.size()) ty = st->members[idx];
                    } else if (st && st->kind == TypeDesc::Kind::Array) {
                        flat_off += idx * local_mod.flat_lanes(st->pointee_or_elem);
                        ty = st->pointee_or_elem;
                    }
                }
                if (is_int_aggregate_type(local_mod, bi.type_id)) {
                    std::vector<uint64_t> elt_ints;
                    if (resolve_const_ints(elt_vid, &elt_ints)) {
                        std::vector<uint64_t> agg_ints;
                        const bool has_agg = resolve_const_ints(agg_vid, &agg_ints);
                        if (has_agg || (flat_off == 0u && elt_ints.size() == total)) {
                            if (agg_ints.size() < total) agg_ints.resize(total, 0ull);
                            for (size_t l = 0; l < elt_ints.size() && flat_off + l < agg_ints.size(); ++l) {
                                agg_ints[flat_off + l] = elt_ints[l];
                            }
                            const_int_vals[bi.val_id] = std::move(agg_ints);
                        }
                    }
                }
                std::vector<uint32_t> res = get_lanes(agg_vid);
                if (res.size() < total) res.resize(total, 0u);
                const auto elt_l = get_lanes(elt_vid);
                for (size_t l = 0; l < elt_l.size() && flat_off + l < res.size(); ++l) {
                    res[flat_off + l] = elt_l[l];
                }
                (void)copy_agg_submap(agg_tex_slots, bi.val_id, agg_vid, 0u);
                (void)copy_agg_submap(agg_samp_slots, bi.val_id, agg_vid, 0u);
                (void)copy_agg_submap(agg_isamp_slots, bi.val_id, agg_vid, 0u);
                (void)copy_agg_submap(agg_tex_slots, bi.val_id, elt_vid, flat_off);
                (void)copy_agg_submap(agg_samp_slots, bi.val_id, elt_vid, flat_off);
                (void)copy_agg_submap(agg_isamp_slots, bi.val_id, elt_vid, flat_off);
                if (texture_slot_of.count(elt_vid)) {
                    agg_tex_slots[bi.val_id][flat_off] = texture_slot_of[elt_vid];
                    texture_slot_of[bi.val_id] = texture_slot_of[elt_vid];
                } else if (texture_slot_of.count(agg_vid)) {
                    texture_slot_of[bi.val_id] = texture_slot_of[agg_vid];
                }
                if (sampler_slot_of.count(elt_vid)) {
                    agg_samp_slots[bi.val_id][flat_off] = sampler_slot_of[elt_vid];
                    sampler_slot_of[bi.val_id] = sampler_slot_of[elt_vid];
                } else if (sampler_slot_of.count(agg_vid)) {
                    sampler_slot_of[bi.val_id] = sampler_slot_of[agg_vid];
                } else if (inline_sampler_slots.count(elt_vid)) {
                    agg_isamp_slots[bi.val_id][flat_off] = inline_sampler_slots[elt_vid];
                    inline_sampler_slots[bi.val_id] = inline_sampler_slots[elt_vid];
                } else if (inline_sampler_slots.count(agg_vid)) {
                    inline_sampler_slots[bi.val_id] = inline_sampler_slots[agg_vid];
                }
                val_lanes[bi.val_id] = std::move(res);
                break;
            }
            case BcInst::Opcode::Call: {
                if (bi.ops.empty()) break;
                const uint32_t callee_vid = static_cast<uint32_t>(bi.ops[0]);
                std::string cname;
                if (callee_vid < values.size() && values[callee_vid].kind == BcModule::ValKind::Function &&
                    values[callee_vid].index < local_mod.functions.size()) {
                    cname = local_mod.functions[values[callee_vid].index].name;
                } else if (auto fnit = func_name_of.find(callee_vid); fnit != func_name_of.end()) {
                    cname = fnit->second;
                }
                auto df_it = defined_funcs.find(cname);
                const bool is_recursive = !cname.empty() && active_inline_stack.count(cname) != 0u;
                constexpr size_t kMaxInlineSnapInsts = 131072u;
                const bool under_budget = out_fn->insts.size() < kMaxInlineSnapInsts;

                const LinkedAirFunction* linked_match = nullptr;
                if (cname.empty() && opts.enable_helper_inline && !opts.linked_functions.empty() &&
                    vft_fn_id_of.count(callee_vid) && under_budget &&
                    (!inline_ctx || inline_ctx->depth < 8u)) {
                    // Indirect call through a VisibleFunctionTable pointer (`air.get_function_pointer_visible_function_table`):
                    // emit a clean switch/branch dispatch across `opts.linked_functions` indexed by runtime function ID.
                    const uint32_t fn_id_vreg = vft_fn_id_of[callee_vid];
                    const std::vector<ValueType> expected_rtypes = local_mod.flat_lane_types(bi.type_id);
                    std::vector<uint32_t> disp_ret_slots(expected_rtypes.size(), 0u);
                    for (size_t l = 0u; l < expected_rtypes.size(); ++l) {
                        disp_ret_slots[l] = next_id++;
                        const uint32_t z = zero_const(expected_rtypes[l]);
                        Inst& init_mv = emit_inst(Op::Mov, expected_rtypes[l]);
                        init_mv.aux_id = disp_ret_slots[l];
                        init_mv.operands = {z};
                    }
                    std::vector<std::vector<uint32_t>> call_arg_lanes;
                    std::unordered_map<uint32_t, uint32_t> call_tex_slots, call_samp_slots, call_isamp_slots;
                    std::unordered_map<uint32_t, AllocaPtr> call_alloca_ptrs;
                    std::unordered_map<uint32_t, ImageblockPtr> call_ib_ptrs;
                    std::unordered_map<uint32_t, uint32_t> call_interp_slots;
                    for (size_t a = 1u; a < bi.ops.size(); ++a) {
                        const uint32_t av = static_cast<uint32_t>(bi.ops[a]);
                        const uint32_t ai = static_cast<uint32_t>(a - 1u);
                        call_arg_lanes.push_back(get_lanes(av));
                        if (texture_slot_of.count(av)) call_tex_slots[ai] = texture_slot_of[av];
                        if (sampler_slot_of.count(av)) call_samp_slots[ai] = sampler_slot_of[av];
                        else if (inline_sampler_slots.count(av)) call_isamp_slots[ai] = inline_sampler_slots[av];
                        if (alloca_ptrs.count(av)) call_alloca_ptrs[ai] = alloca_ptrs[av];
                        if (imageblock_ptrs.count(av)) call_ib_ptrs[ai] = imageblock_ptrs[av];
                        if (interpolant_slot_of.count(av)) call_interp_slots[ai] = interpolant_slot_of[av];
                    }
                    const uint32_t done_lbl = next_tramp_label++;
                    const size_t n_cases = std::min<size_t>(opts.linked_functions.size(), 16u);
                    for (size_t ci = 0u; ci < n_cases; ++ci) {
                        const LinkedAirFunction& target_lf = opts.linked_functions[ci];
                        if (!target_lf.bitcode_data || target_lf.bitcode_size < 4u) continue;
                        auto callee_parsed =
                            get_or_parse_air_module(target_lf.bitcode_data, target_lf.bitcode_size, out_error);
                        if (!callee_parsed) continue;
                        const BcFuncDecl* callee_decl = nullptr;
                        const std::vector<BitstreamParser::Entry>* callee_body = nullptr;
                        if (!target_lf.entry_name.empty()) {
                            auto cit = callee_parsed->defined_funcs.find(target_lf.entry_name);
                            if (cit != callee_parsed->defined_funcs.end()) {
                                callee_decl = cit->second.first;
                                callee_body = cit->second.second;
                            }
                        }
                        if (!callee_decl) {
                            for (const auto& [fn_name, pair_val] : callee_parsed->defined_funcs) {
                                if (fn_name.rfind("_GLOBAL__sub_I_", 0) != 0 &&
                                    fn_name.find("_stitching_traits") == std::string::npos) {
                                    callee_decl = pair_val.first;
                                    callee_body = pair_val.second;
                                    break;
                                }
                            }
                        }
                        if (!callee_decl || !callee_body) continue;
                        const uint32_t case_lbl = next_tramp_label++;
                        const uint32_t next_lbl = (ci + 1u < n_cases) ? next_tramp_label++ : done_lbl;
                        const uint32_t idx_c = make_u32_const(static_cast<uint32_t>(ci));
                        uint32_t eq_id = 0u;
                        {
                            Inst& eq = emit_inst(Op::ICmp, ValueType::U32);
                            eq.comp = static_cast<uint8_t>(CmpPred::Eq);
                            eq.flag = true;
                            eq.operands = {fn_id_vreg, idx_c};
                            eq_id = eq.id;
                        }
                        {
                            Inst& cbr = emit_inst(Op::CondBranch, ValueType::Void);
                            cbr.operands = {eq_id};
                            cbr.param_index = case_lbl;
                            cbr.aux_id = next_lbl;
                        }
                        {
                            Inst& cl = emit_inst(Op::Label, ValueType::Void);
                            cl.aux_id = case_lbl;
                        }
                        BitcodeAirOptions callee_opts{};
                        callee_opts.function_constants = target_lf.function_constants;
                        callee_opts.enable_helper_inline = opts.enable_helper_inline;
                        callee_opts.linked_functions = opts.linked_functions;
                        StaticGlobalState custom_cg{};
                        const StaticGlobalState& callee_globals =
                            callee_opts.function_constants.empty()
                                ? callee_parsed->get_default_static_globals()
                                : (custom_cg = evaluate_static_initializers(
                                       callee_parsed->mod, callee_parsed->function_bodies,
                                       callee_opts, &callee_parsed->base_global_mem));
                        BcModule callee_work_mod = callee_parsed->mod;
                        InlineCallContext sub_ctx{};
                        sub_ctx.next_id = &next_id;
                        sub_ctx.next_label = &next_tramp_label;
                        sub_ctx.depth = inline_ctx ? (inline_ctx->depth + 1u) : 1u;
                        sub_ctx.after_call_label = done_lbl;
                        sub_ctx.next_samp_slot = next_samp_slot;
                        sub_ctx.next_samp_slot_ptr =
                            (inline_ctx && inline_ctx->next_samp_slot_ptr)
                                ? inline_ctx->next_samp_slot_ptr
                                : &next_samp_slot;
                        sub_ctx.is_cross_module = true;
                        sub_ctx.alloca_objs = &alloca_objs; sub_ctx.slice_write_loops = &slice_write_loops;
                        sub_ctx.active_inline_stack = &active_inline_stack;
                        sub_ctx.ret_slots = disp_ret_slots;
                        sub_ctx.ret_slot_types = expected_rtypes;
                        sub_ctx.arg_lanes = call_arg_lanes;
                        sub_ctx.arg_tex_slots = call_tex_slots;
                        sub_ctx.arg_samp_slots = call_samp_slots;
                        sub_ctx.arg_inline_samp_slots = call_isamp_slots;
                        sub_ctx.arg_alloca_ptrs = call_alloca_ptrs;
                        sub_ctx.arg_imageblock_ptrs = call_ib_ptrs;
                        sub_ctx.arg_interp_slots = call_interp_slots;
                        (void)lower_function_body(callee_work_mod, *callee_decl, *callee_body,
                                                  callee_opts, callee_globals,
                                                  callee_parsed->defined_funcs, nullptr, out_fn,
                                                  out_error, &sub_ctx);
                        if (next_lbl != done_lbl) {
                            Inst& nl = emit_inst(Op::Label, ValueType::Void);
                            nl.aux_id = next_lbl;
                        }
                    }
                    {
                        Inst& dl = emit_inst(Op::Label, ValueType::Void);
                        dl.aux_id = done_lbl;
                    }
                    bb_tex_size_cache.clear();
                    bb_tex_inv_size_cache.clear();
                    if (!disp_ret_slots.empty()) {
                        val_lanes[bi.val_id] = std::move(disp_ret_slots);
                    }
                    break;
                }
                if (df_it == defined_funcs.end() && opts.enable_helper_inline &&
                    !opts.linked_functions.empty() &&
                    cname.rfind("air.", 0) != 0 && cname.rfind("llvm.", 0) != 0 && !is_recursive) {
                    std::string ref_base = cname;
                    const std::string suffix = ".MTL_VISIBLE_FN_REF";
                    if (ref_base.size() > suffix.size() &&
                        ref_base.compare(ref_base.size() - suffix.size(), suffix.size(), suffix) == 0) {
                        ref_base.erase(ref_base.size() - suffix.size());
                    }
                    for (const auto& lf : opts.linked_functions) {
                        if (!lf.ref_name.empty() && (lf.ref_name == ref_base || lf.ref_name == cname)) {
                            linked_match = &lf;
                            break;
                        }
                    }
                    if (!linked_match) {
                        for (const auto& lf : opts.linked_functions) {
                            if (!lf.entry_name.empty() &&
                                (lf.entry_name == ref_base || lf.entry_name == cname)) {
                                linked_match = &lf;
                                break;
                            }
                        }
                    }
                    if (!linked_match && ref_base == "custom_fn" && opts.linked_functions.size() == 1u &&
                        opts.linked_functions[0].ref_name.empty()) {
                        linked_match = &opts.linked_functions[0];
                    }
                }

                if (linked_match && under_budget && (!inline_ctx || inline_ctx->depth < 8u)) {
                    auto init_ret_slots = [&](InlineCallContext& ctx, const std::vector<ValueType>& rtypes) {
                        ctx.ret_slots.resize(rtypes.size());
                        ctx.ret_slot_types = rtypes;
                        for (size_t l = 0u; l < rtypes.size(); ++l) {
                            ctx.ret_slots[l] = next_id++;
                            const uint32_t z = zero_const(rtypes[l]);
                            Inst& init_mv = emit_inst(Op::Mov, rtypes[l]);
                            init_mv.aux_id = ctx.ret_slots[l];
                            init_mv.operands = {z};
                        }
                    };
                    auto inline_external_fn = [&](const LinkedAirFunction& target_lf,
                                                  const std::vector<std::vector<uint32_t>>& call_arg_lanes,
                                                  const std::unordered_map<uint32_t, uint32_t>& call_tex_slots,
                                                  const std::unordered_map<uint32_t, uint32_t>& call_samp_slots,
                                                  const std::unordered_map<uint32_t, uint32_t>& call_isamp_slots,
                                                  const AggSlotMap& call_agg_tex,
                                                  const AggSlotMap& call_agg_samp,
                                                  const AggSlotMap& call_agg_isamp,
                                                  const std::unordered_map<uint32_t, AllocaPtr>& call_alloca_ptrs,
                                                  const std::unordered_map<uint32_t, std::string>& call_fn_names,
                                                  const std::vector<ValueType>& expected_rtypes,
                                                  std::vector<uint32_t>* out_res,
                                                  int32_t* out_ret_tex = nullptr,
                                                  int32_t* out_ret_samp = nullptr,
                                                  int32_t* out_ret_isamp = nullptr) -> bool {
                        if (!target_lf.bitcode_data || target_lf.bitcode_size < 4u) return false;
                        auto callee_parsed =
                            get_or_parse_air_module(target_lf.bitcode_data, target_lf.bitcode_size, out_error);
                        if (!callee_parsed) return false;
                        const BcFuncDecl* callee_decl = nullptr;
                        const std::vector<BitstreamParser::Entry>* callee_body = nullptr;
                        if (!target_lf.entry_name.empty()) {
                            auto cit = callee_parsed->defined_funcs.find(target_lf.entry_name);
                            if (cit != callee_parsed->defined_funcs.end()) {
                                callee_decl = cit->second.first;
                                callee_body = cit->second.second;
                            }
                        }
                        if (!callee_decl) {
                            for (const auto& [fn_name, pair_val] : callee_parsed->defined_funcs) {
                                if (fn_name.rfind("_GLOBAL__sub_I_", 0) != 0 &&
                                    fn_name.find("_stitching_traits") == std::string::npos) {
                                    callee_decl = pair_val.first;
                                    callee_body = pair_val.second;
                                    break;
                                }
                            }
                        }
                        if (!callee_decl || !callee_body) return false;
                        BitcodeAirOptions callee_opts{};
                        callee_opts.function_constants = target_lf.function_constants;
                        callee_opts.enable_helper_inline = opts.enable_helper_inline;
                        callee_opts.linked_functions = opts.linked_functions;
                        StaticGlobalState custom_callee_globals{};
                        const StaticGlobalState& callee_globals =
                            callee_opts.function_constants.empty()
                                ? callee_parsed->get_default_static_globals()
                                : (custom_callee_globals = evaluate_static_initializers(
                                       callee_parsed->mod, callee_parsed->function_bodies,
                                       callee_opts, &callee_parsed->base_global_mem));
                        BcModule callee_work_mod = callee_parsed->mod;

                        const TypeDesc* fty = callee_work_mod.get_type(callee_decl->func_type_id);
                        std::vector<ValueType> rtypes = expected_rtypes;
                        if (rtypes.empty()) {
                            if (fty && fty->kind == TypeDesc::Kind::Function && !fty->members.empty()) {
                                rtypes = callee_work_mod.flat_lane_types(fty->members[0]);
                            }
                        }

                        InlineCallContext sub_ctx{};
                        sub_ctx.next_id = &next_id;
                        sub_ctx.next_label = &next_tramp_label;
                        sub_ctx.depth = inline_ctx ? (inline_ctx->depth + 1u) : 1u;
                        sub_ctx.after_call_label = next_tramp_label++;
                        sub_ctx.next_samp_slot = next_samp_slot;
                        sub_ctx.next_samp_slot_ptr =
                            (inline_ctx && inline_ctx->next_samp_slot_ptr)
                                ? inline_ctx->next_samp_slot_ptr
                                : &next_samp_slot;
                        sub_ctx.is_cross_module = true;
                        sub_ctx.alloca_objs = &alloca_objs; sub_ctx.slice_write_loops = &slice_write_loops;
                        sub_ctx.active_inline_stack = &active_inline_stack;
                        init_ret_slots(sub_ctx, rtypes);

                        // Clang/Metal-FE splits struct parameters (e.g. `RB::Layer = {texture2d, [5 x float2]}`)
                        // across consecutive LLVM arguments in stitchable callees (`RB::stitch::Slayer`,
                        // `IconRendering::clampToEdges`). Unpack flattened logical args to match LLVM params.
                        const size_t llvm_param_count =
                            (fty && fty->kind == TypeDesc::Kind::Function && fty->members.size() > 1u)
                                ? (fty->members.size() - 1u)
                                : call_arg_lanes.size();
                        if (call_arg_lanes.size() < llvm_param_count && fty &&
                            fty->kind == TypeDesc::Kind::Function) {
                            sub_ctx.arg_lanes.reserve(llvm_param_count);
                            size_t pi = 0u;
                            for (uint32_t ai = 0u; ai < call_arg_lanes.size() && pi < llvm_param_count;
                                 ++ai) {
                                const auto& src = call_arg_lanes[ai];
                                const uint32_t first_pl = std::max<uint32_t>(
                                    1u, callee_work_mod.flat_lanes(fty->members[1u + pi]));
                                if (src.size() > first_pl &&
                                    (llvm_param_count - pi) > (call_arg_lanes.size() - ai)) {
                                    size_t off = 0u;
                                    const size_t max_take =
                                        (llvm_param_count - pi) - (call_arg_lanes.size() - 1u - ai);
                                    size_t taken = 0u;
                                    while (off < src.size() && pi < llvm_param_count &&
                                           taken < max_take) {
                                        const uint32_t pl = std::max<uint32_t>(
                                            1u, callee_work_mod.flat_lanes(fty->members[1u + pi]));
                                        const size_t end = std::min(src.size(), off + pl);
                                        const uint32_t dst_pi = static_cast<uint32_t>(pi);
                                        sub_ctx.arg_lanes.emplace_back(src.begin() + off,
                                                                       src.begin() + end);
                                        auto slice_agg_to_param =
                                            [&](const AggSlotMap& src_agg,
                                                std::unordered_map<uint32_t, uint32_t>& dst_direct,
                                                AggSlotMap& dst_agg) -> bool {
                                            auto ait = src_agg.find(ai);
                                            if (ait == src_agg.end()) return false;
                                            bool matched = false;
                                            for (const auto& [slot_off, slot] : ait->second) {
                                                if (slot_off >= off && slot_off < end) {
                                                    if (slot_off == off) dst_direct[dst_pi] = slot;
                                                    dst_agg[dst_pi][slot_off - static_cast<uint32_t>(off)] = slot;
                                                    matched = true;
                                                }
                                            }
                                            return matched;
                                        };
                                        const bool has_slice_tex = slice_agg_to_param(
                                            call_agg_tex, sub_ctx.arg_tex_slots, sub_ctx.arg_agg_tex_slots);
                                        const bool has_slice_samp = slice_agg_to_param(
                                            call_agg_samp, sub_ctx.arg_samp_slots, sub_ctx.arg_agg_samp_slots);
                                        const bool has_slice_isamp = slice_agg_to_param(
                                            call_agg_isamp, sub_ctx.arg_inline_samp_slots,
                                            sub_ctx.arg_agg_isamp_slots);
                                        if (taken == 0u) {
                                            if (!has_slice_tex) {
                                                if (auto it = call_tex_slots.find(ai);
                                                    it != call_tex_slots.end())
                                                    sub_ctx.arg_tex_slots[dst_pi] = it->second;
                                            }
                                            if (!has_slice_samp) {
                                                if (auto it = call_samp_slots.find(ai);
                                                    it != call_samp_slots.end())
                                                    sub_ctx.arg_samp_slots[dst_pi] = it->second;
                                            }
                                            if (!has_slice_isamp && !has_slice_samp) {
                                                if (auto it = call_isamp_slots.find(ai);
                                                    it != call_isamp_slots.end())
                                                    sub_ctx.arg_inline_samp_slots[dst_pi] = it->second;
                                            }
                                            if (auto it = call_alloca_ptrs.find(ai);
                                                it != call_alloca_ptrs.end())
                                                sub_ctx.arg_alloca_ptrs[dst_pi] = it->second;
                                            if (auto it = call_fn_names.find(ai);
                                                it != call_fn_names.end())
                                                sub_ctx.arg_func_names[dst_pi] = it->second;
                                        }
                                        off = end;
                                        ++pi;
                                        ++taken;
                                    }
                                } else {
                                    const uint32_t dst_pi = static_cast<uint32_t>(pi);
                                    sub_ctx.arg_lanes.push_back(src);
                                    if (auto it = call_tex_slots.find(ai); it != call_tex_slots.end())
                                        sub_ctx.arg_tex_slots[dst_pi] = it->second;
                                    if (auto it = call_samp_slots.find(ai); it != call_samp_slots.end())
                                        sub_ctx.arg_samp_slots[dst_pi] = it->second;
                                    if (auto it = call_isamp_slots.find(ai);
                                        it != call_isamp_slots.end())
                                        sub_ctx.arg_inline_samp_slots[dst_pi] = it->second;
                                    if (auto it = call_agg_tex.find(ai); it != call_agg_tex.end())
                                        sub_ctx.arg_agg_tex_slots[dst_pi] = it->second;
                                    if (auto it = call_agg_samp.find(ai); it != call_agg_samp.end())
                                        sub_ctx.arg_agg_samp_slots[dst_pi] = it->second;
                                    if (auto it = call_agg_isamp.find(ai); it != call_agg_isamp.end())
                                        sub_ctx.arg_agg_isamp_slots[dst_pi] = it->second;
                                    if (auto it = call_alloca_ptrs.find(ai);
                                        it != call_alloca_ptrs.end())
                                        sub_ctx.arg_alloca_ptrs[dst_pi] = it->second;
                                    if (auto it = call_fn_names.find(ai); it != call_fn_names.end())
                                        sub_ctx.arg_func_names[dst_pi] = it->second;
                                    ++pi;
                                }
                            }
                        } else {
                            sub_ctx.arg_lanes = call_arg_lanes;
                            sub_ctx.arg_tex_slots = call_tex_slots;
                            sub_ctx.arg_samp_slots = call_samp_slots;
                            sub_ctx.arg_inline_samp_slots = call_isamp_slots;
                            sub_ctx.arg_agg_tex_slots = call_agg_tex;
                            sub_ctx.arg_agg_samp_slots = call_agg_samp;
                            sub_ctx.arg_agg_isamp_slots = call_agg_isamp;
                            sub_ctx.arg_alloca_ptrs = call_alloca_ptrs;
                            sub_ctx.arg_func_names = call_fn_names;
                        }

                        if (!lower_function_body(callee_work_mod, *callee_decl, *callee_body, callee_opts,
                                                 callee_globals, callee_parsed->defined_funcs, nullptr,
                                                 out_fn, out_error, &sub_ctx)) {
                            return false;
                        }
                        Inst& after_lbl = emit_inst(Op::Label, ValueType::Void);
                        after_lbl.aux_id = sub_ctx.after_call_label;
                        bb_tex_size_cache.clear();
                        bb_tex_inv_size_cache.clear();
                        if (out_res) *out_res = std::move(sub_ctx.ret_slots);
                        if (out_ret_tex) *out_ret_tex = sub_ctx.ret_tex_slot;
                        if (out_ret_samp) *out_ret_samp = sub_ctx.ret_samp_slot;
                        if (out_ret_isamp) *out_ret_isamp = sub_ctx.ret_isamp_slot;
                        return true;
                    };

                    std::vector<std::vector<uint32_t>> call_arg_lanes;
                    std::unordered_map<uint32_t, uint32_t> call_tex_slots;
                    std::unordered_map<uint32_t, uint32_t> call_samp_slots;
                    std::unordered_map<uint32_t, uint32_t> call_isamp_slots;
                    AggSlotMap call_agg_tex, call_agg_samp, call_agg_isamp;
                    std::unordered_map<uint32_t, AllocaPtr> call_alloca_ptrs;
                    std::unordered_map<uint32_t, std::string> call_fn_names;
                    call_arg_lanes.reserve(bi.ops.size() > 1u ? bi.ops.size() - 1u : 0u);
                    for (size_t a = 1u; a < bi.ops.size(); ++a) {
                        const uint32_t av = static_cast<uint32_t>(bi.ops[a]);
                        const uint32_t ai = static_cast<uint32_t>(a - 1u);
                        call_arg_lanes.push_back(get_lanes(av));
                        if (texture_slot_of.count(av)) call_tex_slots[ai] = texture_slot_of[av];
                        if (sampler_slot_of.count(av)) call_samp_slots[ai] = sampler_slot_of[av];
                        else if (inline_sampler_slots.count(av)) call_isamp_slots[ai] = inline_sampler_slots[av];
                        if (auto ait = agg_tex_slots.find(av); ait != agg_tex_slots.end())
                            call_agg_tex[ai] = ait->second;
                        if (auto ait = agg_samp_slots.find(av); ait != agg_samp_slots.end())
                            call_agg_samp[ai] = ait->second;
                        if (auto ait = agg_isamp_slots.find(av); ait != agg_isamp_slots.end())
                            call_agg_isamp[ai] = ait->second;
                        if (auto ait = alloca_ptrs.find(av); ait != alloca_ptrs.end()) {
                            call_alloca_ptrs[ai] = ait->second;
                        }
                        if (av < values.size() && values[av].kind == BcModule::ValKind::Function &&
                            values[av].index < local_mod.functions.size()) {
                            call_fn_names[ai] = local_mod.functions[values[av].index].name;
                        } else if (auto fnit = func_name_of.find(av); fnit != func_name_of.end()) {
                            call_fn_names[ai] = fnit->second;
                        }
                    }

                    const std::vector<ValueType> expected_rtypes = local_mod.flat_lane_types(bi.type_id);
                    std::vector<uint32_t> linked_res;
                    int32_t linked_ret_tex = -1;
                    int32_t linked_ret_samp = -1;
                    int32_t linked_ret_isamp = -1;
                    if (!linked_match->is_stitched) {
                        if (!inline_external_fn(*linked_match, call_arg_lanes, call_tex_slots,
                                                call_samp_slots, call_isamp_slots, call_agg_tex,
                                                call_agg_samp, call_agg_isamp, call_alloca_ptrs,
                                                call_fn_names, expected_rtypes, &linked_res,
                                                &linked_ret_tex, &linked_ret_samp, &linked_ret_isamp)) {
                            return false;
                        }
                    } else if (linked_match->stitch_root < linked_match->stitch_nodes.size()) {
                        struct StitchEval {
                            std::vector<uint32_t> lanes;
                            int32_t tex_slot = -1;
                            int32_t samp_slot = -1;
                            int32_t isamp_slot = -1;
                            InlineCallContext::AggSlotSubMap agg_tex;
                            InlineCallContext::AggSlotSubMap agg_samp;
                            InlineCallContext::AggSlotSubMap agg_isamp;
                            bool has_alloca = false;
                            AllocaPtr alloca_ptr{};
                        };
                        std::unordered_map<uint32_t, StitchEval> memo;
                        std::function<bool(uint32_t, uint32_t, StitchEval*)> eval_stitch =
                            [&](uint32_t nid, uint32_t sdepth, StitchEval* out_ev) -> bool {
                            if (sdepth > 32u || nid >= linked_match->stitch_nodes.size()) return false;
                            if (auto mit = memo.find(nid); mit != memo.end()) {
                                *out_ev = mit->second;
                                return true;
                            }
                            const auto& sn = linked_match->stitch_nodes[nid];
                            StitchEval ev{};
                            if (sn.is_input) {
                                if (sn.input_index < call_arg_lanes.size()) {
                                    ev.lanes = call_arg_lanes[sn.input_index];
                                }
                                if (auto it = call_tex_slots.find(sn.input_index); it != call_tex_slots.end())
                                    ev.tex_slot = static_cast<int32_t>(it->second);
                                if (auto it = call_samp_slots.find(sn.input_index); it != call_samp_slots.end())
                                    ev.samp_slot = static_cast<int32_t>(it->second);
                                if (auto it = call_isamp_slots.find(sn.input_index); it != call_isamp_slots.end())
                                    ev.isamp_slot = static_cast<int32_t>(it->second);
                                if (auto it = call_agg_tex.find(sn.input_index); it != call_agg_tex.end())
                                    ev.agg_tex = it->second;
                                if (auto it = call_agg_samp.find(sn.input_index); it != call_agg_samp.end())
                                    ev.agg_samp = it->second;
                                if (auto it = call_agg_isamp.find(sn.input_index); it != call_agg_isamp.end())
                                    ev.agg_isamp = it->second;
                                if (auto it = call_alloca_ptrs.find(sn.input_index); it != call_alloca_ptrs.end()) {
                                    ev.has_alloca = true;
                                    ev.alloca_ptr = it->second;
                                }
                                memo[nid] = ev;
                                *out_ev = std::move(ev);
                                return true;
                            }
                            const LinkedAirFunction* block_fn = nullptr;
                            for (const auto& blk : linked_match->stitch_blocks) {
                                if (blk.entry_name == sn.func_name || blk.ref_name == sn.func_name) {
                                    block_fn = &blk;
                                    break;
                                }
                            }
                            if (!block_fn) return false;
                            std::vector<std::vector<uint32_t>> sub_args;
                            std::unordered_map<uint32_t, uint32_t> sub_tex, sub_samp, sub_isamp;
                            AggSlotMap sub_agg_tex, sub_agg_samp, sub_agg_isamp;
                            std::unordered_map<uint32_t, AllocaPtr> sub_alloca;
                            std::unordered_map<uint32_t, std::string> sub_fn_names;
                            sub_args.reserve(sn.arg_nodes.size());
                            for (uint32_t ai = 0u; ai < sn.arg_nodes.size(); ++ai) {
                                StitchEval cev{};
                                if (!eval_stitch(sn.arg_nodes[ai], sdepth + 1u, &cev)) return false;
                                sub_args.push_back(std::move(cev.lanes));
                                if (cev.tex_slot >= 0) sub_tex[ai] = static_cast<uint32_t>(cev.tex_slot);
                                if (cev.samp_slot >= 0) sub_samp[ai] = static_cast<uint32_t>(cev.samp_slot);
                                if (cev.isamp_slot >= 0) sub_isamp[ai] = static_cast<uint32_t>(cev.isamp_slot);
                                if (!cev.agg_tex.empty()) sub_agg_tex[ai] = std::move(cev.agg_tex);
                                if (!cev.agg_samp.empty()) sub_agg_samp[ai] = std::move(cev.agg_samp);
                                if (!cev.agg_isamp.empty()) sub_agg_isamp[ai] = std::move(cev.agg_isamp);
                                if (cev.has_alloca) sub_alloca[ai] = cev.alloca_ptr;
                            }
                            const std::vector<ValueType> empty_rt{};
                            const std::vector<ValueType>& use_rt =
                                (nid == linked_match->stitch_root) ? expected_rtypes : empty_rt;
                            if (!inline_external_fn(*block_fn, sub_args, sub_tex, sub_samp, sub_isamp,
                                                    sub_agg_tex, sub_agg_samp, sub_agg_isamp,
                                                    sub_alloca, sub_fn_names, use_rt, &ev.lanes,
                                                    &ev.tex_slot, &ev.samp_slot, &ev.isamp_slot)) {
                                return false;
                            }
                            memo[nid] = ev;
                            *out_ev = std::move(ev);
                            return true;
                        };
                        StitchEval root_ev{};
                        if (eval_stitch(linked_match->stitch_root, 0u, &root_ev)) {
                            linked_res = std::move(root_ev.lanes);
                            linked_ret_tex = root_ev.tex_slot;
                            linked_ret_samp = root_ev.samp_slot;
                            linked_ret_isamp = root_ev.isamp_slot;
                        }
                    }
                    if (linked_ret_tex >= 0) texture_slot_of[bi.val_id] = static_cast<uint32_t>(linked_ret_tex);
                    if (linked_ret_samp >= 0) sampler_slot_of[bi.val_id] = static_cast<uint32_t>(linked_ret_samp);
                    else if (linked_ret_isamp >= 0) {
                        inline_sampler_slots[bi.val_id] = static_cast<uint32_t>(linked_ret_isamp);
                    }
                    if (!linked_res.empty()) {
                        val_lanes[bi.val_id] = std::move(linked_res);
                    }
                } else if (!inline_ctx && opts.enable_helper_inline &&
                           df_it != defined_funcs.end() && !is_recursive && under_budget &&
                           outline_candidates.count(cname) != 0u) {
                    // Attempt 1-copy low-PC outlined trampoline lowering for repeated large/noinline helpers.
                    const BcFuncDecl* o_decl = df_it->second.first;
                    const TypeDesc* o_fty = local_mod.get_type(o_decl->func_type_id);
                    if (o_fty && o_fty->kind == TypeDesc::Kind::Pointer) {
                        o_fty = local_mod.get_type(o_fty->pointee_or_elem);
                    }
                    const size_t n_call_args = (bi.ops.size() > 1u) ? (bi.ops.size() - 1u) : 0u;
                    bool can_outline =
                        (o_fty && o_fty->kind == TypeDesc::Kind::Function &&
                         o_fty->members.size() == n_call_args + 1u);
                    std::unordered_map<uint32_t, uint32_t> o_tex, o_samp, o_isamp;
                    AggSlotMap o_agg_tex, o_agg_samp, o_agg_isamp;
                    std::unordered_map<uint32_t, AllocaPtr> o_alloca;
                    std::unordered_map<uint32_t, AllocaPtr> o_scalar_alloca_caller;
                    std::unordered_map<uint32_t, GlobalPtr> o_cptr;
                    std::unordered_map<uint32_t, std::string> o_fnames;
                    std::vector<std::vector<uint32_t>> o_arg_lanes;
                    std::vector<bool> o_arg_is_compile_only(n_call_args, false);
                    std::vector<bool> o_arg_is_prologue_param(n_call_args, false);
                    const auto* uniform_vids =
                        outline_uniform_arg_vid.count(cname) ? &outline_uniform_arg_vid[cname] : nullptr;
                    if (can_outline) {
                        o_arg_lanes.reserve(n_call_args);
                        for (size_t a = 1u; a < bi.ops.size(); ++a) {
                            const uint32_t av = static_cast<uint32_t>(bi.ops[a]);
                            const uint32_t ai = static_cast<uint32_t>(a - 1u);
                            std::vector<uint32_t> lanes = get_lanes(av);
                            bool compile_only = false;
                            if (texture_slot_of.count(av)) {
                                o_tex[ai] = texture_slot_of[av];
                                compile_only = true;
                            }
                            if (sampler_slot_of.count(av)) {
                                o_samp[ai] = sampler_slot_of[av];
                                compile_only = true;
                            } else if (inline_sampler_slots.count(av)) {
                                o_isamp[ai] = inline_sampler_slots[av];
                                compile_only = true;
                            }
                            if (auto ait = agg_tex_slots.find(av); ait != agg_tex_slots.end()) {
                                o_agg_tex[ai] = ait->second;
                            }
                            if (auto ait = agg_samp_slots.find(av); ait != agg_samp_slots.end()) {
                                o_agg_samp[ai] = ait->second;
                            }
                            if (auto ait = agg_isamp_slots.find(av); ait != agg_isamp_slots.end()) {
                                o_agg_isamp[ai] = ait->second;
                            }
                            const bool arg_is_uniform_across_calls =
                                (uniform_vids && ai < uniform_vids->size() &&
                                 (*uniform_vids)[ai] == av);
                            GlobalPtr gp{};
                            if (!compile_only &&
                                resolve_global_ptr_const(local_mod, values, const_global_ptr, av, &gp)) {
                                // Only specialize on compile-time static global pointers when the
                                // exact same pointer is passed uniformly across all call sites;
                                // per-call GEP offsets into sentinel/unused globals (e.g.
                                // `@_ZL23unused_color_params_cph + 0/56/112/...`) pass as runtime
                                // Ptr64 so all call sites share ONE outlined copy!
                                if (arg_is_uniform_across_calls) {
                                    o_cptr[ai] = gp;
                                    compile_only = true;
                                } else if (lanes.empty()) {
                                    lanes = {zero_const(ValueType::Ptr64)};
                                }
                            }
                            if (auto ait = alloca_ptrs.find(av); ait != alloca_ptrs.end()) {
                                if (ait->second.dyn_idx_id != 0u ||
                                    ait->second.alloca_id >= alloca_objs.size()) {
                                    can_outline = false;
                                    break;
                                }
                                const AllocaObj& aobj = alloca_objs[ait->second.alloca_id];
                                if (aobj.slots.size() == 1u && ait->second.byte_off == 0 &&
                                    aobj.slots[0].snap_type != ValueType::Ptr64) {
                                    // Scalar by-ref alloca (e.g. `thread int& offset`): share 1 helper
                                    // alloca across different caller allocas via copy-in / copy-out!
                                    o_scalar_alloca_caller[ai] = ait->second;
                                } else {
                                    o_alloca[ai] = ait->second;
                                }
                                compile_only = true;
                            }
                            if (av < values.size() && values[av].kind == BcModule::ValKind::Function &&
                                values[av].index < local_mod.functions.size()) {
                                o_fnames[ai] = local_mod.functions[values[av].index].name;
                                compile_only = true;
                            } else if (auto fnit = func_name_of.find(av); fnit != func_name_of.end()) {
                                o_fnames[ai] = fnit->second;
                                compile_only = true;
                            }
                            bool is_prol_param =
                                !compile_only && arg_is_uniform_across_calls && !lanes.empty();
                            if (is_prol_param) {
                                for (uint32_t lid : lanes) {
                                    if (!prologue_param_ids.count(lid)) {
                                        is_prol_param = false;
                                        break;
                                    }
                                }
                            }
                            o_arg_is_compile_only[ai] = compile_only;
                            o_arg_is_prologue_param[ai] = is_prol_param;
                            o_arg_lanes.push_back(std::move(lanes));
                        }
                    }
                    if (can_outline) {
                        // Build deterministic specialization key matching compile-time & uniform prologue bindings.
                        std::ostringstream ks;
                        ks << cname;
                        for (uint32_t ai = 0u; ai < n_call_args; ++ai) {
                            ks << "|a" << ai << ':';
                            if (auto it = o_tex.find(ai); it != o_tex.end()) ks << "T" << it->second << ',';
                            if (auto it = o_samp.find(ai); it != o_samp.end()) ks << "S" << it->second << ',';
                            if (auto it = o_isamp.find(ai); it != o_isamp.end()) ks << "I" << it->second << ',';
                            if (auto it = o_scalar_alloca_caller.find(ai);
                                it != o_scalar_alloca_caller.end()) {
                                const AllocaSlot& sl = alloca_objs[it->second.alloca_id].slots[0];
                                ks << "R" << sl.byte_width << ':'
                                   << static_cast<unsigned>(sl.snap_type) << ',';
                            } else if (auto it = o_alloca.find(ai); it != o_alloca.end()) {
                                ks << "A" << it->second.alloca_id << ':' << it->second.byte_off << ',';
                            }
                            if (auto it = o_cptr.find(ai); it != o_cptr.end()) {
                                ks << "G" << it->second.gvid << ':' << it->second.off << ',';
                            }
                            if (auto it = o_fnames.find(ai); it != o_fnames.end()) {
                                ks << "F" << it->second << ',';
                            }
                            if (o_arg_is_prologue_param[ai]) {
                                ks << "P";
                                for (uint32_t lid : o_arg_lanes[ai]) ks << lid << '.';
                            }
                            auto append_agg_key = [&](char tag, const AggSlotMap& am) {
                                auto it = am.find(ai);
                                if (it == am.end() || it->second.empty()) return;
                                std::vector<std::pair<uint32_t, uint32_t>> kv(it->second.begin(),
                                                                              it->second.end());
                                std::sort(kv.begin(), kv.end());
                                ks << tag;
                                for (const auto& [off, sl] : kv) ks << off << '=' << sl << ';';
                            };
                            append_agg_key('t', o_agg_tex);
                            append_agg_key('s', o_agg_samp);
                            append_agg_key('i', o_agg_isamp);
                        }
                        const std::string spec_key = ks.str();
                        size_t h_idx = 0u;
                        auto hit = outlined_helper_by_key.find(spec_key);
                        if (hit == outlined_helper_by_key.end()) {
                            h_idx = outlined_helpers.size();
                            outlined_helper_by_key[spec_key] = h_idx;
                            OutlinedHelper oh{};
                            oh.spec_key = spec_key;
                            oh.callee_decl = o_decl;
                            oh.callee_body = df_it->second.second;
                            oh.entry_label = next_tramp_label++;
                            oh.dispatch_label = next_tramp_label++;
                            oh.ret_site_vreg = next_id++;
                            oh.param_vregs.resize(n_call_args);
                            oh.param_types.resize(n_call_args);
                            oh.param_is_runtime.resize(n_call_args, false);
                            for (uint32_t ai = 0u; ai < n_call_args; ++ai) {
                                if (o_arg_is_compile_only[ai]) {
                                    oh.param_is_runtime[ai] = false;
                                } else if (o_arg_is_prologue_param[ai]) {
                                    oh.param_is_runtime[ai] = false;
                                    oh.param_vregs[ai] = o_arg_lanes[ai];
                                } else {
                                    oh.param_is_runtime[ai] = true;
                                    std::vector<ValueType> ptys =
                                        local_mod.flat_lane_types(o_fty->members[1u + ai]);
                                    if (ptys.empty() && !o_arg_lanes[ai].empty()) {
                                        ptys.assign(o_arg_lanes[ai].size(), ValueType::U32);
                                    }
                                    oh.param_types[ai] = ptys;
                                    oh.param_vregs[ai].resize(ptys.size());
                                    for (size_t l = 0u; l < ptys.size(); ++l) {
                                        oh.param_vregs[ai][l] = next_id++;
                                    }
                                }
                            }
                            oh.ret_types = local_mod.flat_lane_types(bi.type_id);
                            oh.ret_vregs.resize(oh.ret_types.size());
                            for (size_t l = 0u; l < oh.ret_types.size(); ++l) {
                                oh.ret_vregs[l] = next_id++;
                            }
                            oh.arg_tex_slots = std::move(o_tex);
                            oh.arg_samp_slots = std::move(o_samp);
                            oh.arg_inline_samp_slots = std::move(o_isamp);
                            oh.arg_agg_tex_slots = std::move(o_agg_tex);
                            oh.arg_agg_samp_slots = std::move(o_agg_samp);
                            oh.arg_agg_isamp_slots = std::move(o_agg_isamp);
                            oh.arg_alloca_ptrs = std::move(o_alloca);
                            for (const auto& [ai, cap] : o_scalar_alloca_caller) {
                                const AllocaSlot& csl = alloca_objs[cap.alloca_id].slots[0];
                                const uint32_t hvreg = next_id++;
                                AllocaObj hobj{};
                                hobj.total_bytes = csl.byte_width;
                                AllocaSlot hsl{};
                                hsl.off_bytes = 0u;
                                hsl.byte_width = csl.byte_width;
                                hsl.snap_type = csl.snap_type;
                                hsl.vreg_id = hvreg;
                                hobj.slots.push_back(hsl);
                                const uint32_t haid = static_cast<uint32_t>(alloca_objs.size());
                                alloca_objs.push_back(std::move(hobj));
                                oh.arg_alloca_ptrs[ai] = AllocaPtr{haid, 0, 0u, 0u, 0u};
                                oh.scalar_alloca_copies[ai] =
                                    OutlinedAllocaCopy{ai, haid, hvreg, csl.snap_type};
                            }
                            oh.arg_const_ptrs = std::move(o_cptr);
                            oh.arg_func_names = std::move(o_fnames);
                            outlined_helpers.push_back(std::move(oh));
                        } else {
                            h_idx = hit->second;
                        }
                        OutlinedHelper& oh = outlined_helpers[h_idx];
                        const uint32_t site_idx = static_cast<uint32_t>(oh.return_labels.size());
                        const uint32_t after_lbl_id = next_tramp_label++;
                        oh.return_labels.push_back(after_lbl_id);

                        // Marshal runtime varying arguments + copy-in scalar by-ref allocas.
                        for (uint32_t ai = 0u; ai < n_call_args; ++ai) {
                            if (auto scit = oh.scalar_alloca_copies.find(ai);
                                scit != oh.scalar_alloca_copies.end()) {
                                const AllocaPtr& cap = o_scalar_alloca_caller.at(ai);
                                const AllocaSlot& csl = alloca_objs[cap.alloca_id].slots[0];
                                Inst& cin = emit_inst(Op::Mov, scit->second.snap_type);
                                cin.aux_id = scit->second.helper_vreg;
                                cin.operands = {csl.vreg_id};
                                continue;
                            }
                            if (!oh.param_is_runtime[ai]) continue;
                            const auto& src_lanes = o_arg_lanes[ai];
                            for (size_t l = 0u; l < oh.param_vregs[ai].size(); ++l) {
                                const ValueType pt = oh.param_types[ai][l];
                                const uint32_t src_id =
                                    (l < src_lanes.size() && src_lanes[l] != 0u) ? src_lanes[l]
                                                                                 : zero_const(pt);
                                Inst& mv = emit_inst(Op::Mov, pt);
                                mv.aux_id = oh.param_vregs[ai][l];
                                mv.operands = {src_id};
                            }
                        }
                        uint32_t site_cid = 0u;
                        {
                            Inst& sc = emit_inst(Op::ConstU32, ValueType::U32);
                            sc.imm_bits = site_idx;
                            site_cid = sc.id;
                        }
                        {
                            Inst& set_site = emit_inst(Op::Mov, ValueType::U32);
                            set_site.aux_id = oh.ret_site_vreg;
                            set_site.operands = {site_cid};
                        }
                        {
                            Inst& br = emit_inst(Op::Branch, ValueType::Void);
                            br.aux_id = oh.entry_label;
                        }
                        {
                            Inst& cont = emit_inst(Op::Label, ValueType::Void);
                            cont.aux_id = after_lbl_id;
                        }
                        // Copy-out scalar by-ref allocas back into the caller's alloca slot.
                        for (const auto& [ai, sc] : oh.scalar_alloca_copies) {
                            const AllocaPtr& cap = o_scalar_alloca_caller.at(ai);
                            const AllocaSlot& csl = alloca_objs[cap.alloca_id].slots[0];
                            Inst& cout = emit_inst(Op::Mov, csl.snap_type);
                            cout.aux_id = csl.vreg_id;
                            cout.operands = {sc.helper_vreg};
                        }
                        bb_tex_size_cache.clear();
                        bb_tex_inv_size_cache.clear();
                        if (!oh.ret_vregs.empty()) {
                            std::vector<uint32_t> snap(oh.ret_vregs.size());
                            for (size_t l = 0u; l < oh.ret_vregs.size(); ++l) {
                                Inst& smv = emit_inst(Op::Mov, oh.ret_types[l]);
                                smv.operands = {oh.ret_vregs[l]};
                                snap[l] = smv.id;
                            }
                            val_lanes[bi.val_id] = std::move(snap);
                        }
                    } else {
                        // Fallback to standard inlining when call has dynamic alloca or signature mismatch.
                        InlineCallContext sub_ctx{};
                        sub_ctx.next_id = &next_id;
                        sub_ctx.next_label = &next_tramp_label;
                        sub_ctx.depth = 1u;
                        sub_ctx.after_call_label = next_tramp_label++;
                        sub_ctx.inherited_inline_samplers = inline_sampler_slots;
                        sub_ctx.next_samp_slot = next_samp_slot;
                        sub_ctx.next_samp_slot_ptr = &next_samp_slot;
                        sub_ctx.alloca_objs = &alloca_objs; sub_ctx.slice_write_loops = &slice_write_loops;
                        sub_ctx.active_inline_stack = &active_inline_stack;
                        sub_ctx.local_mem_offsets = &local_mem_offsets;
                        sub_ctx.next_local_mem_offset = &next_local_mem_offset;
                        const std::vector<ValueType> ret_ltypes = local_mod.flat_lane_types(bi.type_id);
                        if (!ret_ltypes.empty()) {
                            sub_ctx.ret_slots.resize(ret_ltypes.size());
                            sub_ctx.ret_slot_types = ret_ltypes;
                            for (size_t l = 0u; l < ret_ltypes.size(); ++l) {
                                sub_ctx.ret_slots[l] = next_id++;
                                const uint32_t z = zero_const(ret_ltypes[l]);
                                Inst& init_mv = emit_inst(Op::Mov, ret_ltypes[l]);
                                init_mv.aux_id = sub_ctx.ret_slots[l];
                                init_mv.operands = {z};
                            }
                        }
                        sub_ctx.arg_lanes.reserve(n_call_args);
                        for (size_t a = 1u; a < bi.ops.size(); ++a) {
                            const uint32_t av = static_cast<uint32_t>(bi.ops[a]);
                            const uint32_t ai = static_cast<uint32_t>(a - 1u);
                            sub_ctx.arg_lanes.push_back(get_lanes(av));
                            if (texture_slot_of.count(av)) sub_ctx.arg_tex_slots[ai] = texture_slot_of[av];
                            if (sampler_slot_of.count(av)) sub_ctx.arg_samp_slots[ai] = sampler_slot_of[av];
                            else if (inline_sampler_slots.count(av)) {
                                sub_ctx.arg_inline_samp_slots[ai] = inline_sampler_slots[av];
                            }
                            if (auto ait = agg_tex_slots.find(av); ait != agg_tex_slots.end()) {
                                sub_ctx.arg_agg_tex_slots[ai] = ait->second;
                            }
                            if (auto ait = agg_samp_slots.find(av); ait != agg_samp_slots.end()) {
                                sub_ctx.arg_agg_samp_slots[ai] = ait->second;
                            }
                            if (auto ait = agg_isamp_slots.find(av); ait != agg_isamp_slots.end()) {
                                sub_ctx.arg_agg_isamp_slots[ai] = ait->second;
                            }
                            GlobalPtr gp{};
                            if (resolve_global_ptr_const(local_mod, values, const_global_ptr, av, &gp)) {
                                sub_ctx.arg_const_ptrs[ai] = gp;
                            }
                            std::vector<uint64_t> ci;
                            if (resolve_const_ints(av, &ci) && !ci.empty()) {
                                sub_ctx.arg_const_ints[ai] = std::move(ci);
                            }
                            if (auto ait = alloca_ptrs.find(av); ait != alloca_ptrs.end()) {
                                sub_ctx.arg_alloca_ptrs[ai] = ait->second;
                            }
                            if (auto ibit = imageblock_ptrs.find(av); ibit != imageblock_ptrs.end()) {
                                sub_ctx.arg_imageblock_ptrs[ai] = ibit->second;
                            }
                            if (auto iit = interpolant_slot_of.find(av); iit != interpolant_slot_of.end()) {
                                sub_ctx.arg_interp_slots[ai] = iit->second;
                            }
                            if (av < values.size() && values[av].kind == BcModule::ValKind::Function &&
                                values[av].index < local_mod.functions.size()) {
                                sub_ctx.arg_func_names[ai] = local_mod.functions[values[av].index].name;
                            } else if (auto fnit = func_name_of.find(av); fnit != func_name_of.end()) {
                                sub_ctx.arg_func_names[ai] = fnit->second;
                            }
                        }
                        if (!lower_function_body(local_mod, *df_it->second.first, *df_it->second.second,
                                                 opts, static_globals, defined_funcs, nullptr, out_fn,
                                                 out_error, &sub_ctx)) {
                            return false;
                        }
                        Inst& after_lbl = emit_inst(Op::Label, ValueType::Void);
                        after_lbl.aux_id = sub_ctx.after_call_label;
                        bb_tex_size_cache.clear();
                        bb_tex_inv_size_cache.clear();
                        if (!sub_ctx.ret_slots.empty()) {
                            val_lanes[bi.val_id] = std::move(sub_ctx.ret_slots);
                        }
                    }
                } else if (opts.enable_helper_inline && df_it != defined_funcs.end() &&
                    cname.rfind("air.", 0) != 0 && cname.rfind("llvm.", 0) != 0 && !is_recursive &&
                    under_budget && (!inline_ctx || inline_ctx->depth < 8u)) {
                    InlineCallContext sub_ctx{};
                    sub_ctx.next_id = &next_id;
                    sub_ctx.next_label = &next_tramp_label;
                    sub_ctx.depth = inline_ctx ? (inline_ctx->depth + 1u) : 1u;
                    sub_ctx.after_call_label = next_tramp_label++;
                    sub_ctx.inherited_inline_samplers = inline_sampler_slots;
                    sub_ctx.next_samp_slot = next_samp_slot;
                    sub_ctx.next_samp_slot_ptr =
                        (inline_ctx && inline_ctx->next_samp_slot_ptr)
                            ? inline_ctx->next_samp_slot_ptr
                            : &next_samp_slot;
                    sub_ctx.alloca_objs = &alloca_objs; sub_ctx.slice_write_loops = &slice_write_loops;
                    sub_ctx.active_inline_stack = &active_inline_stack;
                    sub_ctx.local_mem_offsets = &local_mem_offsets;
                    sub_ctx.next_local_mem_offset = &next_local_mem_offset;

                    const std::vector<ValueType> ret_ltypes = local_mod.flat_lane_types(bi.type_id);
                    if (!ret_ltypes.empty()) {
                        sub_ctx.ret_slots.resize(ret_ltypes.size());
                        sub_ctx.ret_slot_types = ret_ltypes;
                        for (size_t l = 0u; l < ret_ltypes.size(); ++l) {
                            sub_ctx.ret_slots[l] = next_id++;
                        }
                    }
                    // Pre-initialize return slots so every lane has a valid RegAlloc even if
                    // a callee path ends in unreachable or is dead-code pruned.
                    for (size_t l = 0u; l < sub_ctx.ret_slots.size(); ++l) {
                        const uint32_t z = zero_const(sub_ctx.ret_slot_types[l]);
                        Inst& init_mv = emit_inst(Op::Mov, sub_ctx.ret_slot_types[l]);
                        init_mv.aux_id = sub_ctx.ret_slots[l];
                        init_mv.operands = {z};
                    }
                    sub_ctx.arg_lanes.reserve(bi.ops.size() > 1u ? bi.ops.size() - 1u : 0u);
                    for (size_t a = 1u; a < bi.ops.size(); ++a) {
                        const uint32_t av = static_cast<uint32_t>(bi.ops[a]);
                        const uint32_t ai = static_cast<uint32_t>(a - 1u);
                        sub_ctx.arg_lanes.push_back(get_lanes(av));
                        if (texture_slot_of.count(av)) sub_ctx.arg_tex_slots[ai] = texture_slot_of[av];
                        if (sampler_slot_of.count(av)) sub_ctx.arg_samp_slots[ai] = sampler_slot_of[av];
                        else if (inline_sampler_slots.count(av)) {
                            sub_ctx.arg_inline_samp_slots[ai] = inline_sampler_slots[av];
                        }
                        if (auto ait = agg_tex_slots.find(av); ait != agg_tex_slots.end()) {
                            sub_ctx.arg_agg_tex_slots[ai] = ait->second;
                        }
                        if (auto ait = agg_samp_slots.find(av); ait != agg_samp_slots.end()) {
                            sub_ctx.arg_agg_samp_slots[ai] = ait->second;
                        }
                        if (auto ait = agg_isamp_slots.find(av); ait != agg_isamp_slots.end()) {
                            sub_ctx.arg_agg_isamp_slots[ai] = ait->second;
                        }
                        GlobalPtr gp{};
                        if (resolve_global_ptr_const(local_mod, values, const_global_ptr, av, &gp)) {
                            sub_ctx.arg_const_ptrs[ai] = gp;
                        }
                        std::vector<uint64_t> ci;
                        if (resolve_const_ints(av, &ci) && !ci.empty()) {
                            sub_ctx.arg_const_ints[ai] = std::move(ci);
                        }
                        if (auto ait = alloca_ptrs.find(av); ait != alloca_ptrs.end()) {
                            sub_ctx.arg_alloca_ptrs[ai] = ait->second;
                        }
                        if (auto ibit = imageblock_ptrs.find(av); ibit != imageblock_ptrs.end()) {
                            sub_ctx.arg_imageblock_ptrs[ai] = ibit->second;
                        }
                        if (auto iit = interpolant_slot_of.find(av); iit != interpolant_slot_of.end()) {
                            sub_ctx.arg_interp_slots[ai] = iit->second;
                        }
                        if (av < values.size() && values[av].kind == BcModule::ValKind::Function &&
                            values[av].index < local_mod.functions.size()) {
                            sub_ctx.arg_func_names[ai] = local_mod.functions[values[av].index].name;
                        } else if (auto fnit = func_name_of.find(av); fnit != func_name_of.end()) {
                            sub_ctx.arg_func_names[ai] = fnit->second;
                        }
                    }
                    if (!lower_function_body(local_mod, *df_it->second.first, *df_it->second.second, opts,
                                             static_globals, defined_funcs, nullptr, out_fn,
                                             out_error, &sub_ctx)) {
                        return false;
                    }
                    Inst& after_lbl = emit_inst(Op::Label, ValueType::Void);
                    after_lbl.aux_id = sub_ctx.after_call_label;
                    bb_tex_size_cache.clear();
                    bb_tex_inv_size_cache.clear();
                    if (sub_ctx.ret_tex_slot >= 0) {
                        texture_slot_of[bi.val_id] = static_cast<uint32_t>(sub_ctx.ret_tex_slot);
                    }
                    if (sub_ctx.ret_samp_slot >= 0) {
                        sampler_slot_of[bi.val_id] = static_cast<uint32_t>(sub_ctx.ret_samp_slot);
                    } else if (sub_ctx.ret_isamp_slot >= 0) {
                        inline_sampler_slots[bi.val_id] =
                            static_cast<uint32_t>(sub_ctx.ret_isamp_slot);
                    }
                    if (!sub_ctx.ret_slots.empty()) {
                        val_lanes[bi.val_id] = std::move(sub_ctx.ret_slots);
                    }
                } else if (df_it != defined_funcs.end() && cname.rfind("air.", 0) != 0 &&
                           cname.rfind("llvm.", 0) != 0) {
                    // Skipped defined helper (e.g. inline budget cap or recursion): log clearly
                    // if skipped due to instruction budget, then preserve input color for
                    // apply_color_opcode* or synthesize zeroed return lanes of the expected type.
                    if (!under_budget) {
                        std::fprintf(stderr,
                                     "[snapmetal] warning: inline SnapIR budget (%zu insts) exceeded "
                                     "calling %s in %s\n",
                                     kMaxInlineSnapInsts, cname.c_str(), out_fn->name.c_str());
                    }
                    if (cname.find("apply_color_opcode") != std::string::npos && bi.ops.size() >= 3u) {
                        val_lanes[bi.val_id] = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                    } else {
                        const std::vector<ValueType> ztypes = local_mod.flat_lane_types(bi.type_id);
                        if (!ztypes.empty()) {
                            std::vector<uint32_t> zs(ztypes.size());
                            for (size_t l = 0u; l < ztypes.size(); ++l) zs[l] = zero_const(ztypes[l]);
                            val_lanes[bi.val_id] = std::move(zs);
                        }
                    }
                } else if (cname.rfind("air.wg.barrier", 0) == 0 ||
                           cname.rfind("air.mem_barrier", 0) == 0) {
                    Inst& bar = emit_inst(Op::Barrier, ValueType::Void);
                    bar.flag = (cname.rfind("air.wg.barrier", 0) == 0);
                } else if (cname.rfind("air.convert.", 0) == 0 && bi.ops.size() >= 2u) {
                    const uint32_t src_vid = static_cast<uint32_t>(bi.ops[1]);
                    auto arg0 = get_lanes(src_vid);
                    const uint32_t src_ty_id = src_vid < values.size() ? values[src_vid].type_id : 0u;
                    const ValueType src_st = local_mod.scalar_snap_type(src_ty_id);
                    const ValueType dst_st = local_mod.scalar_snap_type(bi.type_id);
                    const bool dst_f = is_float_type(dst_st);
                    const bool src_f = is_float_type(src_st);
                    const bool dst_u = cname.rfind("air.convert.u.", 0) == 0;
                    const bool dst_s = cname.rfind("air.convert.s.", 0) == 0;
                    // Search for source signedness/type token AFTER `<dst_kind>.<dst_type>` (index 14+)
                    // so destination `.s.` / `.u.` / `.bf16` is never misread as source.
                    const size_t src_dot =
                        (cname.size() > 14u) ? cname.find('.', 14u) : std::string::npos;
                    const bool src_u = !src_f && src_dot != std::string::npos &&
                                       cname.find(".u.", src_dot) != std::string::npos;
                    const bool src_s = !src_f && src_dot != std::string::npos &&
                                       cname.find(".s.", src_dot) != std::string::npos;
                    const bool dst_bf16 =
                        is_bfloat_type(bi.type_id) ||
                        (src_dot != std::string::npos && cname.substr(0u, src_dot).find("bf16") != std::string::npos);
                    const bool src_bf16 =
                        is_bfloat_type(src_ty_id) ||
                        (src_dot != std::string::npos && cname.find("bf16", src_dot) != std::string::npos);
                    const bool src_fp8_e4m3 =
                        (src_dot != std::string::npos && cname.find("f8e4m3", src_dot) != std::string::npos);
                    const bool src_fp8_e5m2 =
                        (src_dot != std::string::npos && cname.find("f8e5m2", src_dot) != std::string::npos);
                    const bool dst_fp8_e4m3 =
                        (src_dot != std::string::npos && cname.substr(0u, src_dot).find("f8e4m3") != std::string::npos);
                    const bool dst_fp8_e5m2 =
                        (src_dot != std::string::npos && cname.substr(0u, src_dot).find("f8e5m2") != std::string::npos);
                    if (src_s && !src_bf16 && scalar_bit_width(local_mod, src_ty_id) == 8u) {
                        arg0 = sext_i8_lanes(src_vid, arg0, src_ty_id);
                    }
                    const bool dst_is_i1 = (scalar_bit_width(local_mod, bi.type_id) == 1u);
                    std::vector<uint32_t> res;
                    res.reserve(arg0.size());
                    for (uint32_t id : arg0) {
                        if (src_bf16 || dst_bf16) {
                            // Exact IEEE BF16 <-> F32/F16/Int conversion via bit shifts & RNE rounding.
                            uint32_t f32_id = id;
                            if (src_bf16) {
                                f32_id = emit_bf16_to_f32(id, src_st);
                            } else if (src_st == ValueType::F16) {
                                Inst& ex = emit_inst(Op::FPExt, ValueType::F32);
                                ex.operands = {id};
                                f32_id = ex.id;
                            } else if (!src_f) {
                                Inst& cv = emit_inst(src_s ? Op::SIToFP : Op::UIToFP, ValueType::F32);
                                cv.operands = {id};
                                f32_id = cv.id;
                            }
                            if (dst_bf16) {
                                res.push_back(emit_f32_to_bf16(f32_id));
                            } else if (dst_st == ValueType::F32) {
                                res.push_back(f32_id);
                            } else if (dst_st == ValueType::F16) {
                                Inst& tr = emit_inst(Op::FPTrunc, ValueType::F16);
                                tr.operands = {f32_id};
                                res.push_back(tr.id);
                            } else if (dst_u && dst_is_i1) {
                                const uint32_t zf = zero_const(ValueType::F32);
                                Inst& cmp = emit_inst(Op::FCmp, ValueType::U32);
                                cmp.comp = static_cast<uint8_t>(CmpPred::Ne);
                                cmp.flag = false;
                                cmp.operands = {f32_id, zf};
                                res.push_back(cmp.id);
                            } else {
                                Inst& cv = emit_inst(dst_s ? Op::FPToSI : Op::FPToUI, dst_st);
                                cv.operands = {f32_id};
                                res.push_back(cv.id);
                            }
                            continue;
                        }
                        if (src_fp8_e4m3 || src_fp8_e5m2 || dst_fp8_e4m3 || dst_fp8_e5m2) {
                            // FP8 (E4M3 bias=7 / E5M2 bias=15) <-> F32/F16 clean bit conversion.
                            uint32_t f32_id = id;
                            if (src_fp8_e4m3 || src_fp8_e5m2) {
                                uint32_t u32 = id;
                                if (is_half_type(src_st)) {
                                    Inst& ze = emit_inst(Op::ZExt, ValueType::U32);
                                    ze.operands = {id};
                                    u32 = ze.id;
                                }
                                const uint32_t mbits = src_fp8_e4m3 ? 3u : 2u;
                                const uint32_t ebias = src_fp8_e4m3 ? 7u : 15u;
                                const uint32_t emask = src_fp8_e4m3 ? 0xfu : 0x1fu;
                                const uint32_t mmask = (1u << mbits) - 1u;
                                const uint32_t c_s7 = make_u32_const(7u);
                                const uint32_t c_s31 = make_u32_const(31u);
                                const uint32_t c_mb = make_u32_const(mbits);
                                const uint32_t c_em = make_u32_const(emask);
                                const uint32_t c_mm = make_u32_const(mmask);
                                const uint32_t c_eb = make_u32_const(127u - ebias);
                                const uint32_t c_23 = make_u32_const(23u);
                                const uint32_t c_ms = make_u32_const(23u - mbits);
                                const uint32_t c_0 = zero_const(ValueType::U32);
                                uint32_t sgn = 0u, exp = 0u, mant = 0u, e32 = 0u, m32 = 0u, norm = 0u,
                                         is_z = 0u, bits = 0u;
                                {
                                    Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                                    sr.operands = {u32, c_s7};
                                    const uint32_t sb = sr.id;
                                    Inst& sl = emit_inst(Op::Shl, ValueType::U32);
                                    sl.operands = {sb, c_s31};
                                    sgn = sl.id;
                                }
                                {
                                    Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                                    sr.operands = {u32, c_mb};
                                    const uint32_t t = sr.id;
                                    Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                    an.operands = {t, c_em};
                                    exp = an.id;
                                }
                                {
                                    Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                    an.operands = {u32, c_mm};
                                    mant = an.id;
                                }
                                {
                                    Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                                    ad.operands = {exp, c_eb};
                                    const uint32_t t = ad.id;
                                    Inst& sl = emit_inst(Op::Shl, ValueType::U32);
                                    sl.operands = {t, c_23};
                                    e32 = sl.id;
                                }
                                {
                                    Inst& sl = emit_inst(Op::Shl, ValueType::U32);
                                    sl.operands = {mant, c_ms};
                                    m32 = sl.id;
                                }
                                {
                                    Inst& o1 = emit_inst(Op::BitOr, ValueType::U32);
                                    o1.operands = {sgn, e32};
                                    const uint32_t t = o1.id;
                                    Inst& o2 = emit_inst(Op::BitOr, ValueType::U32);
                                    o2.operands = {t, m32};
                                    norm = o2.id;
                                }
                                {
                                    Inst& eq = emit_inst(Op::ICmp, ValueType::U32);
                                    eq.comp = static_cast<uint8_t>(CmpPred::Eq);
                                    eq.flag = true;
                                    eq.operands = {exp, c_0};
                                    is_z = eq.id;
                                }
                                {
                                    Inst& sl = emit_inst(Op::Select, ValueType::U32);
                                    sl.operands = {is_z, sgn, norm};
                                    bits = sl.id;
                                }
                                Inst& mv = emit_inst(Op::Mov, ValueType::F32);
                                mv.operands = {bits};
                                f32_id = mv.id;
                            } else if (src_st == ValueType::F16) {
                                Inst& ex = emit_inst(Op::FPExt, ValueType::F32);
                                ex.operands = {id};
                                f32_id = ex.id;
                            }
                            if (dst_fp8_e4m3 || dst_fp8_e5m2) {
                                const uint32_t mbits = dst_fp8_e4m3 ? 3u : 2u;
                                const uint32_t ebias = dst_fp8_e4m3 ? 7u : 15u;
                                const uint32_t emax = dst_fp8_e4m3 ? 15u : 30u;
                                uint32_t bits = 0u;
                                {
                                    Inst& mv = emit_inst(Op::Mov, ValueType::U32);
                                    mv.operands = {f32_id};
                                    bits = mv.id;
                                }
                                const uint32_t c_24 = make_u32_const(24u);
                                const uint32_t c_80 = make_u32_const(0x80u);
                                const uint32_t c_23 = make_u32_const(23u);
                                const uint32_t c_ff = make_u32_const(0xffu);
                                const uint32_t c_sub = make_u32_const(127u - ebias);
                                const uint32_t c_ms = make_u32_const(23u - mbits);
                                const uint32_t c_mm = make_u32_const((1u << mbits) - 1u);
                                const uint32_t c_mb = make_u32_const(mbits);
                                const uint32_t c_em = make_u32_const(emax);
                                const uint32_t c_0 = zero_const(ValueType::U32);
                                uint32_t sgn = 0u, exp = 0u, m8 = 0u, pk = 0u;
                                {
                                    Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                                    sr.operands = {bits, c_24};
                                    const uint32_t t = sr.id;
                                    Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                    an.operands = {t, c_80};
                                    sgn = an.id;
                                }
                                {
                                    Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                                    sr.operands = {bits, c_23};
                                    const uint32_t t = sr.id;
                                    Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                    an.operands = {t, c_ff};
                                    const uint32_t raw_e = an.id;
                                    Inst& ge = emit_inst(Op::ICmp, ValueType::U32);
                                    ge.comp = static_cast<uint8_t>(CmpPred::Ge);
                                    ge.flag = true;
                                    ge.operands = {raw_e, c_sub};
                                    const uint32_t is_ge = ge.id;
                                    Inst& sb = emit_inst(Op::ISub, ValueType::U32);
                                    sb.operands = {raw_e, c_sub};
                                    const uint32_t e_sub = sb.id;
                                    Inst& s1 = emit_inst(Op::Select, ValueType::U32);
                                    s1.operands = {is_ge, e_sub, c_0};
                                    const uint32_t e_lo = s1.id;
                                    Inst& gt = emit_inst(Op::ICmp, ValueType::U32);
                                    gt.comp = static_cast<uint8_t>(CmpPred::Gt);
                                    gt.flag = true;
                                    gt.operands = {e_lo, c_em};
                                    const uint32_t is_hi = gt.id;
                                    Inst& s2 = emit_inst(Op::Select, ValueType::U32);
                                    s2.operands = {is_hi, c_em, e_lo};
                                    exp = s2.id;
                                }
                                {
                                    Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                                    sr.operands = {bits, c_ms};
                                    const uint32_t t = sr.id;
                                    Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                    an.operands = {t, c_mm};
                                    m8 = an.id;
                                }
                                {
                                    Inst& sl = emit_inst(Op::Shl, ValueType::U32);
                                    sl.operands = {exp, c_mb};
                                    const uint32_t es = sl.id;
                                    Inst& o1 = emit_inst(Op::BitOr, ValueType::U32);
                                    o1.operands = {sgn, es};
                                    const uint32_t t = o1.id;
                                    Inst& o2 = emit_inst(Op::BitOr, ValueType::U32);
                                    o2.operands = {t, m8};
                                    pk = o2.id;
                                }
                                if (is_half_type(dst_st)) {
                                    Inst& tr = emit_inst(Op::ITrunc, dst_st);
                                    tr.operands = {pk};
                                    res.push_back(tr.id);
                                } else {
                                    res.push_back(pk);
                                }
                            } else if (dst_st == ValueType::F16) {
                                Inst& tr = emit_inst(Op::FPTrunc, ValueType::F16);
                                tr.operands = {f32_id};
                                res.push_back(tr.id);
                            } else {
                                res.push_back(f32_id);
                            }
                            continue;
                        }
                        if (src_f && dst_u && dst_is_i1) {
                            // Metal `(bool)float_val` is `x != 0.0`, NOT integer truncation.
                            const uint32_t zf = zero_const(src_st);
                            Inst& cmp = emit_inst(Op::FCmp, ValueType::U32);
                            cmp.comp = static_cast<uint8_t>(CmpPred::Ne);
                            cmp.flag = is_half_type(src_st);
                            cmp.operands = {id, zf};
                            res.push_back(cmp.id);
                            continue;
                        }
                        Op op = Op::Mov;
                        if (dst_f && src_f) {
                            if (src_st == ValueType::F16 && dst_st == ValueType::F32) op = Op::FPExt;
                            else if (src_st == ValueType::F32 && dst_st == ValueType::F16) op = Op::FPTrunc;
                        } else if (dst_f && src_u) {
                            op = Op::UIToFP;
                        } else if (dst_f && src_s) {
                            op = Op::SIToFP;
                        } else if (src_f && dst_u) {
                            op = Op::FPToUI;
                        } else if (src_f && dst_s) {
                            op = Op::FPToSI;
                        } else if (!dst_f && !src_f) {
                            if (src_st == ValueType::U16 && dst_st == ValueType::U32) {
                                op = src_s ? Op::SExt : Op::ZExt;
                            } else if (src_st == ValueType::U32 && dst_st == ValueType::U16) {
                                op = Op::ITrunc;
                            }
                        }
                        Inst& ins = emit_inst(op, dst_st);
                        ins.operands = {id};
                        res.push_back(ins.id);
                    }
                    val_lanes[bi.val_id] = std::move(res);
                } else if (cname == "air.get_read_sampler" ||
                           cname.rfind("air.get_null_texture", 0) == 0 ||
                           cname.rfind("air.get_null_depth", 0) == 0 ||
                           cname == "air.get_null_intersection_function_table" ||
                           cname == "air.get_null_simdgroup_event" ||
                           cname == "air.get_private_data") {
                    const uint32_t slot = (cname == "air.get_read_sampler") ? next_samp_slot : 0u;
                    Inst& cs = emit_inst(Op::ConstU32, ValueType::Ptr64);
                    cs.imm_bits = slot;
                    val_lanes[bi.val_id] = {cs.id};
                } else if (cname.rfind("air.is_null_texture", 0) == 0 ||
                           cname.rfind("air.is_null_depth", 0) == 0) {
                    const uint32_t tv = (bi.ops.size() >= 2u) ? static_cast<uint32_t>(bi.ops[1]) : 0u;
                    if (texture_slot_of.count(tv)) {
                        val_lanes[bi.val_id] = {zero_const(ValueType::U32)};
                    } else {
                        const auto tl = (bi.ops.size() >= 2u) ? get_lanes(tv) : std::vector<uint32_t>{};
                        if (!tl.empty()) {
                            const uint32_t z0 = zero_const(ValueType::U32);
                            Inst& eq = emit_inst(Op::ICmp, ValueType::U32);
                            eq.comp = static_cast<uint8_t>(CmpPred::Eq);
                            eq.flag = true;
                            eq.operands = {tl[0], z0};
                            val_lanes[bi.val_id] = {eq.id};
                        } else {
                            val_lanes[bi.val_id] = {zero_const(ValueType::U32)};
                        }
                    }
                } else if (cname == "air.is_null_visible_function_table" ||
                           cname == "air.is_null_simdgroup_event") {
                    const auto pl = (bi.ops.size() >= 2u)
                                        ? get_lanes(static_cast<uint32_t>(bi.ops[1]))
                                        : std::vector<uint32_t>{};
                    if (!pl.empty()) {
                        const uint32_t z0 = zero_const(ValueType::Ptr64);
                        Inst& eq = emit_inst(Op::ICmp, ValueType::U32);
                        eq.comp = static_cast<uint8_t>(CmpPred::Eq);
                        eq.flag = true;
                        eq.operands = {pl[0], z0};
                        val_lanes[bi.val_id] = {eq.id};
                    } else {
                        val_lanes[bi.val_id] = {make_u32_const(1u)};
                    }
                } else if (cname.rfind("llvm.lifetime.", 0) == 0 ||
                           cname == "llvm.assume" ||
                           cname == "llvm.experimental.noalias.scope.decl" ||
                           cname == "llvm.va_start" ||
                           cname == "llvm.va_end" ||
                           cname.rfind("llvm.dbg.", 0) == 0 ||
                           cname == "llvm.agx3.yield") {
                    // Metadata / lifetime / hint intrinsics require no SnapIR ops.
                } else if ((cname.rfind("llvm.memcpy.", 0) == 0 ||
                            cname.rfind("llvm.memmove.", 0) == 0) &&
                           bi.ops.size() >= 4u) {
                    const uint32_t dst_vid = static_cast<uint32_t>(bi.ops[1]);
                    const uint32_t src_vid = static_cast<uint32_t>(bi.ops[2]);
                    const uint32_t len_vid = static_cast<uint32_t>(bi.ops[3]);
                    int64_t len_bytes = 0;
                    const bool has_const_len = get_const_i64(len_vid, &len_bytes);
                    auto d_ait = alloca_ptrs.find(dst_vid);
                    auto s_ait = alloca_ptrs.find(src_vid);
                    const bool dst_is_static_alloca =
                        (d_ait != alloca_ptrs.end() && d_ait->second.alloca_id < alloca_objs.size() &&
                         d_ait->second.dyn_idx_id == 0u);
                    const bool src_is_static_alloca =
                        (s_ait != alloca_ptrs.end() && s_ait->second.alloca_id < alloca_objs.size() &&
                         s_ait->second.dyn_idx_id == 0u);
                    GlobalPtr src_gp{};
                    const bool src_is_const_global =
                        !src_is_static_alloca &&
                        resolve_global_ptr_const(local_mod, values, const_global_ptr, src_vid, &src_gp) &&
                        static_globals.global_mem.count(src_gp.gvid) != 0u;
                    const bool dst_is_local = is_addrspace3_ptr(dst_vid);
                    const bool src_is_local = is_addrspace3_ptr(src_vid);
                    if (has_const_len && len_bytes > 0 && dst_is_static_alloca) {
                        const AllocaPtr dst_ap = d_ait->second;
                        AllocaObj& dst_obj = alloca_objs[dst_ap.alloca_id];
                        const auto src_ptr_l =
                            (!src_is_static_alloca && !src_is_const_global)
                                ? get_lanes(src_vid)
                                : std::vector<uint32_t>{};
                        for (auto& dsl : dst_obj.slots) {
                            const int64_t rel = static_cast<int64_t>(dsl.off_bytes) - dst_ap.byte_off;
                            if (rel < 0 || rel >= len_bytes) continue;
                            if (src_is_static_alloca) {
                                AllocaObj& src_obj = alloca_objs[s_ait->second.alloca_id];
                                AllocaSlot* ssl = find_alloca_slot(src_obj, s_ait->second.byte_off + rel);
                                if (!ssl) continue;
                                dsl.tex_slot = ssl->tex_slot;
                                dsl.samp_slot = ssl->samp_slot;
                                dsl.inline_samp_slot = ssl->inline_samp_slot;
                                dsl.has_const_gp = ssl->has_const_gp;
                                dsl.const_gp = ssl->const_gp;
                                if (dsl.snap_type == ssl->snap_type ||
                                    (dsl.snap_type != ValueType::Ptr64 && ssl->snap_type != ValueType::Ptr64 &&
                                     is_half_type(dsl.snap_type) == is_half_type(ssl->snap_type))) {
                                    Inst& mv = emit_inst(Op::Mov, dsl.snap_type);
                                    mv.aux_id = dsl.vreg_id;
                                    mv.operands = {ssl->vreg_id};
                                }
                            } else if (src_is_const_global) {
                                const auto& gmem = static_globals.global_mem.at(src_gp.gvid);
                                const uint64_t raw = read_le_bytes(gmem, src_gp.off + rel, dsl.byte_width);
                                const Op cop = (dsl.snap_type == ValueType::F16) ? Op::ConstF16
                                             : (dsl.snap_type == ValueType::F32 ? Op::ConstF32 : Op::ConstU32);
                                uint32_t cid = 0u;
                                {
                                    Inst& ci = emit_inst(cop, dsl.snap_type);
                                    ci.imm_bits = raw;
                                    cid = ci.id;
                                }
                                Inst& mv = emit_inst(Op::Mov, dsl.snap_type);
                                mv.aux_id = dsl.vreg_id;
                                mv.operands = {cid};
                            } else if (!src_ptr_l.empty() && dsl.snap_type != ValueType::Ptr64) {
                                uint32_t ld_id = 0u;
                                if (src_is_local) {
                                    Inst& ld = emit_inst(Op::LoadLocal, dsl.snap_type);
                                    ld.operands = {src_ptr_l[0]};
                                    ld.offset_bytes = static_cast<int32_t>(rel);
                                    ld.flag = (dsl.byte_width == 1u);
                                    ld_id = ld.id;
                                } else {
                                    uint32_t addr_id = src_ptr_l[0];
                                    if (rel > 0) {
                                        Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                        pa.operands = {src_ptr_l[0]};
                                        pa.offset_bytes = static_cast<int32_t>(rel);
                                        addr_id = pa.id;
                                    }
                                    Inst& ld = emit_inst(Op::LoadGlobal, dsl.snap_type);
                                    ld.operands = {addr_id};
                                    ld.flag = (dsl.byte_width == 1u);
                                    ld_id = ld.id;
                                }
                                Inst& mv = emit_inst(Op::Mov, dsl.snap_type);
                                mv.aux_id = dsl.vreg_id;
                                mv.operands = {ld_id};
                            }
                        }
                    } else if (!dst_is_static_alloca) {
                        // Non-alloca global/local destination: unrolled copy for small static lengths,
                        // or counted byte loop for large / dynamic lengths.
                        const auto dst_ptr_l = get_lanes(dst_vid);
                        if (!dst_ptr_l.empty()) {
                            auto emit_store_at = [&](uint32_t base_ptr, int64_t off, uint32_t val_id,
                                                     uint32_t bw) {
                                if (dst_is_local) {
                                    Inst& st_i = emit_inst(Op::StoreLocal, ValueType::Void);
                                    st_i.operands = {base_ptr, val_id};
                                    st_i.offset_bytes = static_cast<int32_t>(off);
                                    st_i.flag = (bw == 1u);
                                } else {
                                    uint32_t a_id = base_ptr;
                                    if (off > 0) {
                                        Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                        pa.operands = {base_ptr};
                                        pa.offset_bytes = static_cast<int32_t>(off);
                                        a_id = pa.id;
                                    }
                                    Inst& st_i = emit_inst(Op::StoreGlobal, ValueType::Void);
                                    st_i.operands = {a_id, val_id};
                                    st_i.flag = (bw == 1u);
                                }
                            };
                            if (has_const_len && len_bytes > 0 && src_is_static_alloca) {
                                AllocaObj& src_obj = alloca_objs[s_ait->second.alloca_id];
                                for (const auto& ssl : src_obj.slots) {
                                    const int64_t rel =
                                        static_cast<int64_t>(ssl.off_bytes) - s_ait->second.byte_off;
                                    if (rel < 0 || rel >= len_bytes) continue;
                                    uint32_t snap_id = 0u;
                                    {
                                        Inst& mv = emit_inst(Op::Mov, ssl.snap_type);
                                        mv.operands = {ssl.vreg_id};
                                        snap_id = mv.id;
                                    }
                                    emit_store_at(dst_ptr_l[0], rel, snap_id, ssl.byte_width);
                                }
                            } else if (has_const_len && len_bytes > 0 && len_bytes <= 256 &&
                                       src_is_const_global) {
                                const auto& gmem = static_globals.global_mem.at(src_gp.gvid);
                                int64_t off = 0;
                                while (off < len_bytes) {
                                    const uint32_t step = (len_bytes - off >= 4) ? 4u
                                                        : (len_bytes - off >= 2) ? 2u : 1u;
                                    const ValueType ety = (step == 4u) ? ValueType::U32 : ValueType::U16;
                                    const uint64_t raw = read_le_bytes(gmem, src_gp.off + off, step);
                                    Inst& ci = emit_inst(Op::ConstU32, ety);
                                    ci.imm_bits = raw;
                                    emit_store_at(dst_ptr_l[0], off, ci.id, step);
                                    off += step;
                                }
                            } else {
                                const auto src_ptr_l = get_lanes(src_vid);
                                if (!src_ptr_l.empty()) {
                                    if (has_const_len && len_bytes > 0 && len_bytes <= 256) {
                                        int64_t off = 0;
                                        while (off < len_bytes) {
                                            const uint32_t step = (len_bytes - off >= 4) ? 4u
                                                                : (len_bytes - off >= 2) ? 2u : 1u;
                                            const ValueType ety = (step == 4u) ? ValueType::U32 : ValueType::U16;
                                            uint32_t ld_id = 0u;
                                            if (src_is_local) {
                                                Inst& ld = emit_inst(Op::LoadLocal, ety);
                                                ld.operands = {src_ptr_l[0]};
                                                ld.offset_bytes = static_cast<int32_t>(off);
                                                ld.flag = (step == 1u);
                                                ld_id = ld.id;
                                            } else {
                                                uint32_t sa = src_ptr_l[0];
                                                if (off > 0) {
                                                    Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                                    pa.operands = {src_ptr_l[0]};
                                                    pa.offset_bytes = static_cast<int32_t>(off);
                                                    sa = pa.id;
                                                }
                                                Inst& ld = emit_inst(Op::LoadGlobal, ety);
                                                ld.operands = {sa};
                                                ld.flag = (step == 1u);
                                                ld_id = ld.id;
                                            }
                                            emit_store_at(dst_ptr_l[0], off, ld_id, step);
                                            off += step;
                                        }
                                    } else {
                                        // Counted byte-copy loop for dynamic or >256B length.
                                        const auto len_l = get_lanes(len_vid);
                                        uint32_t n_id = len_l.empty()
                                                            ? make_u32_const(static_cast<uint32_t>(std::max<int64_t>(0, len_bytes)))
                                                            : len_l[0];
                                        const uint32_t idx_vreg = next_id++;
                                        const uint32_t z0 = zero_const(ValueType::U32);
                                        {
                                            Inst& im = emit_inst(Op::Mov, ValueType::U32);
                                            im.aux_id = idx_vreg;
                                            im.operands = {z0};
                                        }
                                        const uint32_t hdr_lbl = next_tramp_label++;
                                        const uint32_t body_lbl = next_tramp_label++;
                                        const uint32_t done_lbl = next_tramp_label++;
                                        {
                                            Inst& br = emit_inst(Op::Branch, ValueType::Void);
                                            br.aux_id = hdr_lbl;
                                        }
                                        {
                                            Inst& hl = emit_inst(Op::Label, ValueType::Void);
                                            hl.aux_id = hdr_lbl;
                                        }
                                        uint32_t cmp_id = 0u;
                                        {
                                            Inst& cm = emit_inst(Op::ICmp, ValueType::U32);
                                            cm.comp = static_cast<uint8_t>(CmpPred::Lt);
                                            cm.flag = true;
                                            cm.operands = {idx_vreg, n_id};
                                            cmp_id = cm.id;
                                        }
                                        {
                                            Inst& cbr = emit_inst(Op::CondBranch, ValueType::Void);
                                            cbr.operands = {cmp_id};
                                            cbr.param_index = body_lbl;
                                            cbr.aux_id = done_lbl;
                                        }
                                        {
                                            Inst& bl = emit_inst(Op::Label, ValueType::Void);
                                            bl.aux_id = body_lbl;
                                        }
                                        uint32_t byte_val = 0u;
                                        if (src_is_local) {
                                            uint32_t sa = 0u;
                                            {
                                                Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                                                ad.operands = {src_ptr_l[0], idx_vreg};
                                                sa = ad.id;
                                            }
                                            Inst& ld = emit_inst(Op::LoadLocal, ValueType::U16);
                                            ld.operands = {sa};
                                            ld.flag = true;
                                            byte_val = ld.id;
                                        } else {
                                            uint32_t sa = 0u;
                                            {
                                                Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                                                pa.operands = {src_ptr_l[0], idx_vreg};
                                                sa = pa.id;
                                            }
                                            Inst& ld = emit_inst(Op::LoadGlobal, ValueType::U16);
                                            ld.operands = {sa};
                                            ld.flag = true;
                                            byte_val = ld.id;
                                        }
                                        if (dst_is_local) {
                                            uint32_t da = 0u;
                                            {
                                                Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                                                ad.operands = {dst_ptr_l[0], idx_vreg};
                                                da = ad.id;
                                            }
                                            Inst& st_i = emit_inst(Op::StoreLocal, ValueType::Void);
                                            st_i.operands = {da, byte_val};
                                            st_i.flag = true;
                                        } else {
                                            uint32_t da = 0u;
                                            {
                                                Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                                                pa.operands = {dst_ptr_l[0], idx_vreg};
                                                da = pa.id;
                                            }
                                            Inst& st_i = emit_inst(Op::StoreGlobal, ValueType::Void);
                                            st_i.operands = {da, byte_val};
                                            st_i.flag = true;
                                        }
                                        const uint32_t one_c = make_u32_const(1u);
                                        uint32_t nxt_i = 0u;
                                        {
                                            Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                                            ad.operands = {idx_vreg, one_c};
                                            nxt_i = ad.id;
                                        }
                                        {
                                            Inst& um = emit_inst(Op::Mov, ValueType::U32);
                                            um.aux_id = idx_vreg;
                                            um.operands = {nxt_i};
                                        }
                                        {
                                            Inst& back = emit_inst(Op::Branch, ValueType::Void);
                                            back.aux_id = hdr_lbl;
                                        }
                                        {
                                            Inst& dl = emit_inst(Op::Label, ValueType::Void);
                                            dl.aux_id = done_lbl;
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if (cname.rfind("llvm.memset.", 0) == 0 && bi.ops.size() >= 4u) {
                    const uint32_t dst_vid = static_cast<uint32_t>(bi.ops[1]);
                    const uint32_t fill_vid = static_cast<uint32_t>(bi.ops[2]);
                    const uint32_t len_vid = static_cast<uint32_t>(bi.ops[3]);
                    int64_t fill_b = 0;
                    const bool has_const_fill = get_const_i64(fill_vid, &fill_b);
                    int64_t len_bytes = 0;
                    const bool has_const_len = get_const_i64(len_vid, &len_bytes);
                    auto d_ait = alloca_ptrs.find(dst_vid);
                    if (has_const_len && len_bytes > 0 && d_ait != alloca_ptrs.end() &&
                        d_ait->second.alloca_id < alloca_objs.size() &&
                        d_ait->second.dyn_idx_id == 0u) {
                        const AllocaPtr dst_ap = d_ait->second;
                        AllocaObj& dst_obj = alloca_objs[dst_ap.alloca_id];
                        const uint64_t bval = static_cast<uint64_t>(fill_b) & 0xffull;
                        const uint64_t rep = bval * 0x0101010101010101ull;
                        for (auto& dsl : dst_obj.slots) {
                            const int64_t rel = static_cast<int64_t>(dsl.off_bytes) - dst_ap.byte_off;
                            if (rel < 0 || rel >= len_bytes) continue;
                            dsl.tex_slot = -1;
                            dsl.samp_slot = -1;
                            dsl.inline_samp_slot = -1;
                            dsl.has_const_gp = false;
                            uint32_t cid = zero_const(dsl.snap_type);
                            if (bval != 0ull && dsl.snap_type != ValueType::Ptr64) {
                                const uint32_t bits = std::min(32u, dsl.byte_width * 8u);
                                const Op cop = (dsl.snap_type == ValueType::F16) ? Op::ConstF16
                                             : (dsl.snap_type == ValueType::F32 ? Op::ConstF32 : Op::ConstU32);
                                Inst& ci = emit_inst(cop, dsl.snap_type);
                                ci.imm_bits = rep & mask_for_bits(bits);
                                cid = ci.id;
                            }
                            Inst& mv = emit_inst(Op::Mov, dsl.snap_type);
                            mv.aux_id = dsl.vreg_id;
                            mv.operands = {cid};
                        }
                    } else if (d_ait == alloca_ptrs.end()) {
                        // Non-alloca global/local memset (unrolled <= 256B or counted loop).
                        const auto dst_ptr_l = get_lanes(dst_vid);
                        const bool dst_is_local = is_addrspace3_ptr(dst_vid);
                        if (!dst_ptr_l.empty()) {
                            if (has_const_len && len_bytes > 0 && len_bytes <= 256 && has_const_fill) {
                                const uint64_t bval = static_cast<uint64_t>(fill_b) & 0xffull;
                                const uint32_t rep32 = static_cast<uint32_t>(bval * 0x01010101ull);
                                const uint32_t c32 = make_u32_const(rep32);
                                uint32_t c16 = 0u;
                                {
                                    Inst& ci = emit_inst(Op::ConstU32, ValueType::U16);
                                    ci.imm_bits = rep32 & 0xffffu;
                                    c16 = ci.id;
                                }
                                int64_t off = 0;
                                while (off < len_bytes) {
                                    const uint32_t step = (len_bytes - off >= 4) ? 4u
                                                        : (len_bytes - off >= 2) ? 2u : 1u;
                                    const uint32_t cv = (step == 4u) ? c32 : c16;
                                    if (dst_is_local) {
                                        Inst& st_i = emit_inst(Op::StoreLocal, ValueType::Void);
                                        st_i.operands = {dst_ptr_l[0], cv};
                                        st_i.offset_bytes = static_cast<int32_t>(off);
                                        st_i.flag = (step == 1u);
                                    } else {
                                        uint32_t da = dst_ptr_l[0];
                                        if (off > 0) {
                                            Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                            pa.operands = {dst_ptr_l[0]};
                                            pa.offset_bytes = static_cast<int32_t>(off);
                                            da = pa.id;
                                        }
                                        Inst& st_i = emit_inst(Op::StoreGlobal, ValueType::Void);
                                        st_i.operands = {da, cv};
                                        st_i.flag = (step == 1u);
                                    }
                                    off += step;
                                }
                            } else {
                                const auto len_l = get_lanes(len_vid);
                                const auto fv_l = get_lanes(fill_vid);
                                uint32_t n_id = len_l.empty()
                                                    ? make_u32_const(static_cast<uint32_t>(std::max<int64_t>(0, len_bytes)))
                                                    : len_l[0];
                                uint32_t bv_id = fv_l.empty() ? zero_const(ValueType::U16) : fv_l[0];
                                const uint32_t idx_vreg = next_id++;
                                const uint32_t z0 = zero_const(ValueType::U32);
                                {
                                    Inst& im = emit_inst(Op::Mov, ValueType::U32);
                                    im.aux_id = idx_vreg;
                                    im.operands = {z0};
                                }
                                const uint32_t hdr_lbl = next_tramp_label++;
                                const uint32_t body_lbl = next_tramp_label++;
                                const uint32_t done_lbl = next_tramp_label++;
                                {
                                    Inst& br = emit_inst(Op::Branch, ValueType::Void);
                                    br.aux_id = hdr_lbl;
                                }
                                {
                                    Inst& hl = emit_inst(Op::Label, ValueType::Void);
                                    hl.aux_id = hdr_lbl;
                                }
                                uint32_t cmp_id = 0u;
                                {
                                    Inst& cm = emit_inst(Op::ICmp, ValueType::U32);
                                    cm.comp = static_cast<uint8_t>(CmpPred::Lt);
                                    cm.flag = true;
                                    cm.operands = {idx_vreg, n_id};
                                    cmp_id = cm.id;
                                }
                                {
                                    Inst& cbr = emit_inst(Op::CondBranch, ValueType::Void);
                                    cbr.operands = {cmp_id};
                                    cbr.param_index = body_lbl;
                                    cbr.aux_id = done_lbl;
                                }
                                {
                                    Inst& bl = emit_inst(Op::Label, ValueType::Void);
                                    bl.aux_id = body_lbl;
                                }
                                if (dst_is_local) {
                                    uint32_t da = 0u;
                                    {
                                        Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                                        ad.operands = {dst_ptr_l[0], idx_vreg};
                                        da = ad.id;
                                    }
                                    Inst& st_i = emit_inst(Op::StoreLocal, ValueType::Void);
                                    st_i.operands = {da, bv_id};
                                    st_i.flag = true;
                                } else {
                                    uint32_t da = 0u;
                                    {
                                        Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                                        pa.operands = {dst_ptr_l[0], idx_vreg};
                                        da = pa.id;
                                    }
                                    Inst& st_i = emit_inst(Op::StoreGlobal, ValueType::Void);
                                    st_i.operands = {da, bv_id};
                                    st_i.flag = true;
                                }
                                const uint32_t one_c = make_u32_const(1u);
                                uint32_t nxt_i = 0u;
                                {
                                    Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                                    ad.operands = {idx_vreg, one_c};
                                    nxt_i = ad.id;
                                }
                                {
                                    Inst& um = emit_inst(Op::Mov, ValueType::U32);
                                    um.aux_id = idx_vreg;
                                    um.operands = {nxt_i};
                                }
                                {
                                    Inst& back = emit_inst(Op::Branch, ValueType::Void);
                                    back.aux_id = hdr_lbl;
                                }
                                {
                                    Inst& dl = emit_inst(Op::Label, ValueType::Void);
                                    dl.aux_id = done_lbl;
                                }
                            }
                        }
                    }
                } else if (cname.rfind("air.is_function_constant_defined", 0) == 0) {
                    bool def = false;
                    if (bi.ops.size() >= 2u) {
                        GlobalPtr gp{};
                        if (resolve_global_ptr_const(local_mod, values, const_global_ptr,
                                                     static_cast<uint32_t>(bi.ops[1]), &gp)) {
                            auto fit = static_globals.fc_defined.find(gp.gvid);
                            if (fit != static_globals.fc_defined.end()) def = fit->second;
                        }
                    }
                    record_const_int_lanes(bi.val_id, bi.type_id, {def ? 1ull : 0ull});
                } else if (cname.rfind("air.normalize_function_constant_predicate", 0) == 0) {
                    if (bi.ops.size() >= 2u) {
                        std::vector<uint64_t> ci;
                        if (resolve_const_ints(static_cast<uint32_t>(bi.ops[1]), &ci) && !ci.empty()) {
                            record_const_int_lanes(bi.val_id, bi.type_id, {ci[0] != 0ull ? 1ull : 0ull});
                        } else {
                            const auto p_l = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                            val_lanes[bi.val_id] =
                                p_l.empty() ? std::vector<uint32_t>{zero_const(ValueType::U32)} : p_l;
                        }
                    } else {
                        val_lanes[bi.val_id] = {zero_const(ValueType::U32)};
                    }
                } else if (cname == "air.get_width_texture_2d" ||
                           cname == "air.get_height_texture_2d" ||
                           cname == "air.get_num_mip_levels_texture_2d") {
                    const uint32_t tex_vid = (bi.ops.size() >= 2u) ? static_cast<uint32_t>(bi.ops[1]) : 0u;
                    const uint32_t tex_slot = texture_slot_of.count(tex_vid) ? texture_slot_of[tex_vid] : 0u;
                    const ValueType ret_st = local_mod.scalar_snap_type(bi.type_id);
                    const bool is_levels = (cname == "air.get_num_mip_levels_texture_2d");
                    const bool is_height = (cname == "air.get_height_texture_2d");
                    uint32_t res_id = 0u;
                    if (is_levels) {
                        const size_t info_idx = out_fn->insts.size();
                        const uint32_t info_id = emit_inst(Op::TexInfo2D, ValueType::U32).id;
                        out_fn->insts[info_idx].slot = static_cast<uint8_t>(tex_slot);
                        std::array<uint32_t, 4> defs{};
                        for (uint8_t c = 0; c < 4u; ++c) {
                            Inst& mv = emit_inst(Op::Mov, ValueType::U32);
                            mv.operands = {info_id};
                            defs[c] = mv.id;
                        }
                        if (info_idx < out_fn->insts.size() && out_fn->insts[info_idx].id == info_id) {
                            out_fn->insts[info_idx].vector_defs = defs;
                        }
                        // A6XX/A7XX `getinfo.z` returns 0-based TEX_CONST_0.MIPLVLS; add 1.
                        const uint32_t one_id = make_u32_const(1u);
                        Inst& add1 = emit_inst(Op::IAdd, ValueType::U32);
                        add1.operands = {defs[2], one_id};
                        res_id = add1.id;
                    } else {
                        uint32_t lod_id = zero_const(ValueType::U32);
                        uint32_t lod_key = 0x80000000u; // constant lod 0
                        if (bi.ops.size() >= 3u) {
                            const uint32_t lod_vid = static_cast<uint32_t>(bi.ops[2]);
                            std::vector<uint64_t> lod_ci;
                            if (resolve_const_ints(lod_vid, &lod_ci) && !lod_ci.empty()) {
                                const uint32_t lv = static_cast<uint32_t>(lod_ci[0] & 0x7fffffffu);
                                lod_key = 0x80000000u | lv;
                                if (lv != 0u) lod_id = make_u32_const(lv);
                            } else {
                                const auto lod_l = get_lanes(lod_vid);
                                if (!lod_l.empty()) {
                                    lod_id = lod_l[0];
                                    lod_key = lod_id & 0x7fffffffu;
                                }
                            }
                        }
                        const uint64_t sz_key =
                            (static_cast<uint64_t>(tex_slot) << 32u) | static_cast<uint64_t>(lod_key);
                        std::array<uint32_t, 4> defs{};
                        if (auto sit = bb_tex_size_cache.find(sz_key);
                            sit != bb_tex_size_cache.end()) {
                            defs = sit->second;
                        } else {
                            const size_t sz_idx = out_fn->insts.size();
                            const uint32_t sz_id = emit_inst(Op::TexSize2D, ValueType::U32).id;
                            out_fn->insts[sz_idx].slot = static_cast<uint8_t>(tex_slot);
                            out_fn->insts[sz_idx].operands = {lod_id};
                            for (uint8_t c = 0; c < 4u; ++c) {
                                Inst& mv = emit_inst(Op::Mov, ValueType::U32);
                                mv.operands = {sz_id};
                                defs[c] = mv.id;
                            }
                            if (sz_idx < out_fn->insts.size() && out_fn->insts[sz_idx].id == sz_id) {
                                out_fn->insts[sz_idx].vector_defs = defs;
                            }
                            bb_tex_size_cache[sz_key] = defs;
                        }
                        res_id = is_height ? defs[1] : defs[0];
                    }
                    if (ret_st == ValueType::U16) {
                        Inst& tr = emit_inst(Op::ITrunc, ValueType::U16);
                        tr.operands = {res_id};
                        res_id = tr.id;
                    }
                    val_lanes[bi.val_id] = {res_id};
                } else if (cname.rfind("air.get_width_", 0) == 0 ||
                           cname.rfind("air.get_height_", 0) == 0 ||
                           cname.rfind("air.get_depth_", 0) == 0 ||
                           cname.rfind("air.get_array_size_", 0) == 0 ||
                           cname.rfind("air.get_num_mip_levels_", 0) == 0 ||
                           cname.rfind("air.get_num_samples", 0) == 0 ||
                           cname.rfind("air.calculate_clamped_lod_", 0) == 0 ||
                           cname.rfind("air.calculate_unclamped_lod_", 0) == 0) {
                    const ValueType ret_st = local_mod.scalar_snap_type(bi.type_id);
                    if (cname.rfind("air.get_num_samples.", 0) == 0 || cname == "air.get_num_samples") {
                        Inst& cs = emit_inst(Op::ConstU32, is_half_type(ret_st) ? ValueType::U16 : ValueType::U32);
                        cs.imm_bits = 1u;
                        val_lanes[bi.val_id] = {cs.id};
                    } else {
                        const uint32_t tex_vid = (bi.ops.size() >= 2u) ? static_cast<uint32_t>(bi.ops[1]) : 0u;
                        const uint32_t tex_slot = texture_slot_of.count(tex_vid) ? texture_slot_of[tex_vid] : 0u;
                        uint8_t tflags = kTexFlagNone;
                        if (cname.find("_array") != std::string::npos) tflags |= kTexFlagArray;
                        if (cname.find("_3d") != std::string::npos || cname.find("_cube") != std::string::npos) {
                            tflags |= kTexFlag3D;
                        }
                        uint32_t res_id = 0u;
                        if (cname.rfind("air.calculate_", 0) == 0) {
                            uint32_t samp_slot = 0u;
                            if (bi.ops.size() >= 3u) {
                                const uint32_t sv = static_cast<uint32_t>(bi.ops[2]);
                                if (sampler_slot_of.count(sv)) samp_slot = sampler_slot_of[sv];
                                else if (inline_sampler_slots.count(sv)) samp_slot = inline_sampler_slots[sv];
                                else {
                                    GlobalPtr sgp{};
                                    if (resolve_global_ptr_const(local_mod, values, const_global_ptr, sv, &sgp) &&
                                        inline_sampler_slots.count(sgp.gvid)) {
                                        samp_slot = inline_sampler_slots[sgp.gvid];
                                    }
                                }
                            }
                            auto uv_l = (bi.ops.size() >= 4u)
                                            ? get_lanes(static_cast<uint32_t>(bi.ops[3]))
                                            : std::vector<uint32_t>{};
                            while (uv_l.size() < 2u) uv_l.push_back(zero_const(ValueType::F32));
                            const size_t q_idx = out_fn->insts.size();
                            const uint32_t q_id = emit_inst(Op::TexQueryEx, ValueType::F32).id;
                            out_fn->insts[q_idx].slot = static_cast<uint8_t>(tex_slot);
                            out_fn->insts[q_idx].aux_slot = static_cast<uint8_t>(samp_slot);
                            out_fn->insts[q_idx].subop = static_cast<uint8_t>(TexQuerySubOp::GetLod);
                            out_fn->insts[q_idx].tex_flags = tflags;
                            out_fn->insts[q_idx].operands = {uv_l[0], uv_l[1]};
                            std::array<uint32_t, 4> defs{};
                            for (uint8_t c = 0u; c < 4u; ++c) {
                                Inst& mv = emit_inst(Op::Mov, ValueType::F32);
                                mv.operands = {q_id};
                                defs[c] = mv.id;
                            }
                            out_fn->insts[q_idx].vector_defs = defs;
                            const bool is_unclamped =
                                (cname.rfind("air.calculate_unclamped_lod_", 0) == 0);
                            res_id = is_unclamped ? defs[1] : defs[0];
                            if (ret_st == ValueType::F16) {
                                Inst& tr = emit_inst(Op::FPTrunc, ValueType::F16);
                                tr.operands = {res_id};
                                res_id = tr.id;
                            }
                        } else if (cname.rfind("air.get_num_mip_levels_", 0) == 0 ||
                                   cname.rfind("air.get_num_samples_", 0) == 0) {
                            const size_t q_idx = out_fn->insts.size();
                            const uint32_t q_id = emit_inst(Op::TexQueryEx, ValueType::U32).id;
                            out_fn->insts[q_idx].slot = static_cast<uint8_t>(tex_slot);
                            out_fn->insts[q_idx].subop = static_cast<uint8_t>(TexQuerySubOp::GetInfo);
                            out_fn->insts[q_idx].tex_flags = tflags;
                            std::array<uint32_t, 4> defs{};
                            for (uint8_t c = 0u; c < 4u; ++c) {
                                Inst& mv = emit_inst(Op::Mov, ValueType::U32);
                                mv.operands = {q_id};
                                defs[c] = mv.id;
                            }
                            out_fn->insts[q_idx].vector_defs = defs;
                            if (cname.rfind("air.get_num_samples_", 0) == 0) {
                                res_id = defs[3];
                            } else {
                                const uint32_t one_id = make_u32_const(1u);
                                Inst& add1 = emit_inst(Op::IAdd, ValueType::U32);
                                add1.operands = {defs[2], one_id};
                                res_id = add1.id;
                            }
                            if (ret_st == ValueType::U16) {
                                Inst& tr = emit_inst(Op::ITrunc, ValueType::U16);
                                tr.operands = {res_id};
                                res_id = tr.id;
                            }
                        } else {
                            uint32_t lod_id = zero_const(ValueType::U32);
                            if (bi.ops.size() >= 3u && cname.rfind("air.get_array_size_", 0) != 0) {
                                const auto ll = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                                if (!ll.empty()) lod_id = ll[0];
                            }
                            const size_t q_idx = out_fn->insts.size();
                            const uint32_t q_id = emit_inst(Op::TexQueryEx, ValueType::U32).id;
                            out_fn->insts[q_idx].slot = static_cast<uint8_t>(tex_slot);
                            out_fn->insts[q_idx].subop = static_cast<uint8_t>(TexQuerySubOp::GetSize);
                            out_fn->insts[q_idx].tex_flags = tflags;
                            out_fn->insts[q_idx].operands = {lod_id};
                            std::array<uint32_t, 4> defs{};
                            for (uint8_t c = 0u; c < 4u; ++c) {
                                Inst& mv = emit_inst(Op::Mov, ValueType::U32);
                                mv.operands = {q_id};
                                defs[c] = mv.id;
                            }
                            out_fn->insts[q_idx].vector_defs = defs;
                            if (cname.rfind("air.get_height_", 0) == 0) res_id = defs[1];
                            else if (cname.rfind("air.get_depth_", 0) == 0 ||
                                     cname.rfind("air.get_array_size_", 0) == 0) res_id = defs[2];
                            else res_id = defs[0];
                            if (ret_st == ValueType::U16) {
                                Inst& tr = emit_inst(Op::ITrunc, ValueType::U16);
                                tr.operands = {res_id};
                                res_id = tr.id;
                            }
                        }
                        val_lanes[bi.val_id] = {res_id};
                    }
                } else if (cname.rfind("air.fence_texture", 0) == 0) {
                    Inst& mf = emit_inst(Op::MemFence, ValueType::Void);
                    mf.subop = 2u; // texture/image fence
                } else if ((cname.rfind("air.gather_texture_", 0) == 0 ||
                            cname.rfind("air.gather_depth_", 0) == 0) &&
                           bi.ops.size() >= 4u) {
                    // `air.gather_texture_2d`:       (tex[1], samp[2], uv[3], clamp[4], off[5], comp[6], ...)
                    // `air.gather_texture_2d_array`: (tex[1], samp[2], uv[3], slice[4], clamp[5], off[6], comp[7], ...)
                    // `air.gather_texture_cube`:     (tex[1], samp[2], uvw[3], comp[4], ...)
                    // `air.gather_depth_2d`:         (tex[1], samp[2], depth_mode[3], uv[4], clamp[5], off[6], ...)
                    const bool is_depth = (cname.rfind("air.gather_depth_", 0) == 0);
                    const bool is_arr = (cname.find("_array") != std::string::npos);
                    const bool is_cube = (cname.find("_cube") != std::string::npos);
                    const uint32_t tex_vid = static_cast<uint32_t>(bi.ops[1]);
                    const uint32_t samp_vid = static_cast<uint32_t>(bi.ops[2]);
                    const uint32_t tex_slot = texture_slot_of.count(tex_vid) ? texture_slot_of[tex_vid] : 0u;
                    uint32_t samp_slot = 0u;
                    if (sampler_slot_of.count(samp_vid)) samp_slot = sampler_slot_of[samp_vid];
                    else if (inline_sampler_slots.count(samp_vid)) samp_slot = inline_sampler_slots[samp_vid];
                    else {
                        GlobalPtr sgp{};
                        if (resolve_global_ptr_const(local_mod, values, const_global_ptr, samp_vid, &sgp) &&
                            inline_sampler_slots.count(sgp.gvid)) {
                            samp_slot = inline_sampler_slots[sgp.gvid];
                        }
                    }
                    const size_t coord_idx = is_depth ? 4u : 3u;
                    auto uv_l = (coord_idx < bi.ops.size())
                                    ? get_lanes(static_cast<uint32_t>(bi.ops[coord_idx]))
                                    : std::vector<uint32_t>{};
                    const size_t ncoords = is_cube ? 3u : 2u;
                    while (uv_l.size() < ncoords) uv_l.push_back(zero_const(ValueType::F32));
                    uint8_t tflags = kTexFlagNone;
                    if (is_arr) tflags |= kTexFlagArray;
                    if (is_cube) tflags |= kTexFlag3D;
                    if (is_depth && cname.find("compare") != std::string::npos) tflags |= kTexFlagShadow;
                    uint32_t slice_id = 0u;
                    if (is_arr && coord_idx + 1u < bi.ops.size()) {
                        const auto sl = get_lanes(static_cast<uint32_t>(bi.ops[coord_idx + 1u]));
                        slice_id = sl.empty() ? zero_const(ValueType::U32) : sl[0];
                    }
                    uint8_t comp = 0u;
                    if (!is_depth) {
                        const size_t comp_idx = is_cube ? (is_arr ? 5u : 4u) : (is_arr ? 7u : 6u);
                        if (comp_idx < bi.ops.size()) {
                            std::vector<uint64_t> ci;
                            if (resolve_const_ints(static_cast<uint32_t>(bi.ops[comp_idx]), &ci) && !ci.empty()) {
                                comp = static_cast<uint8_t>(ci[0] & 3u);
                            }
                        }
                    }
                    std::vector<uint32_t> off_l;
                    if (!is_cube) {
                        const size_t off_idx = coord_idx + (is_arr ? 3u : 2u);
                        if (off_idx < bi.ops.size()) {
                            const uint32_t off_vid = static_cast<uint32_t>(bi.ops[off_idx]);
                            std::vector<uint64_t> off_ci;
                            const bool is_zero_off =
                                resolve_const_ints(off_vid, &off_ci) &&
                                std::all_of(off_ci.begin(), off_ci.end(), [](uint64_t v) { return v == 0ull; });
                            if (!is_zero_off) {
                                off_l = get_lanes(off_vid);
                                if (off_l.size() >= 2u) tflags |= kTexFlagOffset;
                            }
                        }
                    }
                    ValueType st = ValueType::F32;
                    if (cname.find("v4f16") != std::string::npos) st = ValueType::F16;
                    else if (cname.find("v4i16") != std::string::npos) st = ValueType::U16;
                    else if (cname.find("v4i32") != std::string::npos) st = ValueType::U32;
                    const size_t tx_idx = out_fn->insts.size();
                    const uint32_t tx_id = emit_inst(Op::TexGather, st).id;
                    auto* tx_ptr = &out_fn->insts[tx_idx];
                    tx_ptr->slot = static_cast<uint8_t>(tex_slot);
                    tx_ptr->aux_slot = static_cast<uint8_t>(samp_slot);
                    tx_ptr->comp = comp;
                    tx_ptr->tex_flags = tflags;
                    for (size_t k = 0u; k < ncoords; ++k) tx_ptr->operands.push_back(uv_l[k]);
                    if (is_arr) tx_ptr->operands.push_back(slice_id);
                    if ((tflags & kTexFlagOffset) != 0u) {
                        tx_ptr->operands.push_back(off_l[0]);
                        tx_ptr->operands.push_back(off_l[1]);
                    }
                    std::array<uint32_t, 4> defs{};
                    for (uint8_t c = 0u; c < 4u; ++c) {
                        Inst& mv = emit_inst(Op::Mov, st);
                        mv.operands = {tx_id};
                        defs[c] = mv.id;
                    }
                    out_fn->insts[tx_idx].vector_defs = defs;
                    std::vector<uint32_t> res = {defs[0], defs[1], defs[2], defs[3], zero_const(ValueType::U32)};
                    val_lanes[bi.val_id] = std::move(res);
                } else if ((cname.rfind("air.sample_texture_1d", 0) == 0 ||
                            cname.rfind("air.sample_texture_2d_array", 0) == 0 ||
                            cname.rfind("air.sample_texture_2d_grad", 0) == 0 ||
                            cname.rfind("air.sample_texture_2d_compare", 0) == 0 ||
                            cname.rfind("air.sample_texture_cube", 0) == 0 ||
                            cname.rfind("air.sample_texture_3d_grad", 0) == 0 ||
                            cname.rfind("air.sample_compare_depth_", 0) == 0 ||
                            cname.rfind("air.sample_depth_", 0) == 0) &&
                           bi.ops.size() >= 4u) {
                    const bool is_depth = (cname.rfind("air.sample_depth_", 0) == 0 ||
                                           cname.rfind("air.sample_compare_depth_", 0) == 0);
                    const bool is_cmp = (cname.rfind("air.sample_compare_depth_", 0) == 0 ||
                                         cname.rfind("air.sample_texture_2d_compare", 0) == 0);
                    const bool is_1d = (cname.rfind("air.sample_texture_1d", 0) == 0);
                    const bool is_cube = (cname.find("_cube") != std::string::npos);
                    const bool is_3d = (cname.find("_3d") != std::string::npos);
                    const bool is_arr = (cname.find("_array") != std::string::npos);
                    const bool is_grad = (cname.find("_grad") != std::string::npos);
                    const uint32_t tex_vid = static_cast<uint32_t>(bi.ops[1]);
                    const uint32_t samp_vid = static_cast<uint32_t>(bi.ops[2]);
                    const uint32_t tex_slot = texture_slot_of.count(tex_vid) ? texture_slot_of[tex_vid] : 0u;
                    uint32_t samp_slot = 0u;
                    if (sampler_slot_of.count(samp_vid)) samp_slot = sampler_slot_of[samp_vid];
                    else if (inline_sampler_slots.count(samp_vid)) samp_slot = inline_sampler_slots[samp_vid];
                    else {
                        GlobalPtr sgp{};
                        if (resolve_global_ptr_const(local_mod, values, const_global_ptr, samp_vid, &sgp) &&
                            inline_sampler_slots.count(sgp.gvid)) {
                            samp_slot = inline_sampler_slots[sgp.gvid];
                        }
                    }
                    // Depth intrinsics insert an i32 depth-mode operand at ops[3], shifting coords to ops[4].
                    size_t idx = is_depth ? 4u : 3u;
                    auto coord_l = (idx < bi.ops.size())
                                       ? get_lanes(static_cast<uint32_t>(bi.ops[idx]))
                                       : std::vector<uint32_t>{};
                    ++idx;
                    const size_t ncoords = (is_cube || is_3d) ? 3u : 2u;
                    while (coord_l.size() < ncoords) coord_l.push_back(zero_const(ValueType::F32));
                    uint8_t tflags = kTexFlagNone;
                    if (is_arr) tflags |= kTexFlagArray;
                    if (is_cube || is_3d) tflags |= kTexFlag3D;
                    if (is_cmp) tflags |= kTexFlagShadow;
                    uint32_t slice_id = 0u;
                    if (is_arr && idx < bi.ops.size()) {
                        const auto sl = get_lanes(static_cast<uint32_t>(bi.ops[idx++]));
                        slice_id = sl.empty() ? zero_const(ValueType::U32) : sl[0];
                    }
                    uint32_t ref_id = 0u;
                    if (is_cmp && idx < bi.ops.size()) {
                        const auto rl = get_lanes(static_cast<uint32_t>(bi.ops[idx++]));
                        ref_id = rl.empty() ? zero_const(ValueType::F32) : rl[0];
                    }
                    std::vector<uint32_t> ddx_l, ddy_l, off_l;
                    uint32_t lod_or_bias_id = 0u;
                    if (is_grad) {
                        tflags |= kTexFlagGrad;
                        if (idx < bi.ops.size()) ddx_l = get_lanes(static_cast<uint32_t>(bi.ops[idx++]));
                        if (idx < bi.ops.size()) ddy_l = get_lanes(static_cast<uint32_t>(bi.ops[idx++]));
                        while (ddx_l.size() < ncoords) ddx_l.push_back(zero_const(ValueType::F32));
                        while (ddy_l.size() < ncoords) ddy_l.push_back(zero_const(ValueType::F32));
                        // Skip min_lod (float) and clamp (i1), then optional offset
                        if (!is_cube && idx + 2u < bi.ops.size()) {
                            const uint32_t off_vid = static_cast<uint32_t>(bi.ops[idx + 2u]);
                            std::vector<uint64_t> off_ci;
                            const bool z_off = resolve_const_ints(off_vid, &off_ci) &&
                                               std::all_of(off_ci.begin(), off_ci.end(), [](uint64_t v) { return v == 0ull; });
                            if (!z_off) {
                                off_l = get_lanes(off_vid);
                                if (off_l.size() >= ncoords) tflags |= kTexFlagOffset;
                            }
                        }
                    } else {
                        if (!is_cube && idx + 1u < bi.ops.size()) {
                            // (clamp_i1 [idx], offset [idx+1])
                            const uint32_t off_vid = static_cast<uint32_t>(bi.ops[idx + 1u]);
                            std::vector<uint64_t> off_ci;
                            const bool z_off = resolve_const_ints(off_vid, &off_ci) &&
                                               std::all_of(off_ci.begin(), off_ci.end(), [](uint64_t v) { return v == 0ull; });
                            if (!z_off) {
                                off_l = get_lanes(off_vid);
                                if (!off_l.empty()) {
                                    while (off_l.size() < ncoords) off_l.push_back(zero_const(ValueType::U32));
                                    tflags |= kTexFlagOffset;
                                }
                            }
                            idx += 2u;
                        }
                        if (idx + 1u < bi.ops.size()) {
                            std::vector<uint64_t> lf_ci;
                            if (resolve_const_ints(static_cast<uint32_t>(bi.ops[idx]), &lf_ci) &&
                                !lf_ci.empty() && lf_ci[0] != 0ull) {
                                tflags |= kTexFlagLod;
                                const auto ll = get_lanes(static_cast<uint32_t>(bi.ops[idx + 1u]));
                                lod_or_bias_id = ll.empty() ? zero_const(ValueType::F32) : ll[0];
                            } else if (out_fn->stage == ShaderStage::Fragment) {
                                const uint32_t bvid = static_cast<uint32_t>(bi.ops[idx + 1u]);
                                auto is_zero_or_nan_f32 = [](uint32_t bits) -> bool {
                                    return (bits & 0x7fffffffu) == 0u ||
                                           (((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u));
                                };
                                bool z_bias = false;
                                if (bvid < values.size() && values[bvid].kind == BcModule::ValKind::Const &&
                                    values[bvid].index < local_mod.constants.size()) {
                                    const auto& bc = local_mod.constants[values[bvid].index];
                                    if (bc.kind == BcConst::Kind::Zero || bc.kind == BcConst::Kind::Undef ||
                                        (bc.kind == BcConst::Kind::Float32 &&
                                         is_zero_or_nan_f32(static_cast<uint32_t>(bc.int_val)))) {
                                        z_bias = true;
                                    }
                                }
                                if (!z_bias) {
                                    const auto bl = get_lanes(bvid);
                                    if (!bl.empty()) {
                                        // Also catch constant-folded SnapIR ConstF32 (0.0 or quiet NaN).
                                        bool folded_z = false;
                                        for (auto it = out_fn->insts.rbegin(); it != out_fn->insts.rend(); ++it) {
                                            if (it->id == bl[0]) {
                                                if (it->op == Op::ConstF32 &&
                                                    is_zero_or_nan_f32(static_cast<uint32_t>(it->imm_bits))) {
                                                    folded_z = true;
                                                }
                                                break;
                                            }
                                        }
                                        if (!folded_z) {
                                            tflags |= kTexFlagBias;
                                            lod_or_bias_id = bl[0];
                                        }
                                    }
                                }
                            }
                        }
                        if ((tflags & (kTexFlagLod | kTexFlagBias)) == 0u &&
                            out_fn->stage != ShaderStage::Fragment) {
                            tflags |= kTexFlagLod;
                            lod_or_bias_id = zero_const(ValueType::F32);
                        }
                    }
                    ValueType st = ValueType::F32;
                    if (cname.find("v4f16") != std::string::npos) st = ValueType::F16;
                    else if (cname.find("v4i16") != std::string::npos) st = ValueType::U16;
                    else if (cname.find("v4i32") != std::string::npos) st = ValueType::U32;
                    const size_t tx_idx = out_fn->insts.size();
                    const uint32_t tx_id = emit_inst(Op::TexSampleEx, st).id;
                    auto* tx_ptr = &out_fn->insts[tx_idx];
                    tx_ptr->slot = static_cast<uint8_t>(tex_slot);
                    tx_ptr->aux_slot = static_cast<uint8_t>(samp_slot);
                    tx_ptr->subop = is_1d ? 1u : static_cast<uint8_t>(ncoords);
                    tx_ptr->tex_flags = tflags;
                    for (size_t k = 0u; k < ncoords; ++k) tx_ptr->operands.push_back(coord_l[k]);
                    // Per snap_ir.hpp: shadow ref precedes array slice in SRC1!
                    if ((tflags & kTexFlagShadow) != 0u) tx_ptr->operands.push_back(ref_id);
                    if ((tflags & kTexFlagArray) != 0u) tx_ptr->operands.push_back(slice_id);
                    if ((tflags & (kTexFlagLod | kTexFlagBias)) != 0u) {
                        tx_ptr->operands.push_back(lod_or_bias_id);
                    }
                    if ((tflags & kTexFlagGrad) != 0u) {
                        for (size_t k = 0u; k < ncoords; ++k) tx_ptr->operands.push_back(ddx_l[k]);
                        for (size_t k = 0u; k < ncoords; ++k) tx_ptr->operands.push_back(ddy_l[k]);
                    }
                    if ((tflags & kTexFlagOffset) != 0u) {
                        for (size_t k = 0u; k < ncoords; ++k) tx_ptr->operands.push_back(off_l[k]);
                    }
                    std::array<uint32_t, 4> defs{};
                    for (uint8_t c = 0u; c < 4u; ++c) {
                        Inst& mv = emit_inst(Op::Mov, st);
                        mv.operands = {tx_id};
                        defs[c] = mv.id;
                    }
                    out_fn->insts[tx_idx].vector_defs = defs;
                    if (is_depth || is_cmp) {
                        const uint32_t out_lanes = std::max<uint32_t>(1u, local_mod.flat_lanes(bi.type_id));
                        std::vector<uint32_t> res;
                        res.push_back(defs[0]);
                        while (res.size() < out_lanes) res.push_back(zero_const(ValueType::U32));
                        val_lanes[bi.val_id] = std::move(res);
                    } else {
                        std::vector<uint32_t> res = {defs[0], defs[1], defs[2], defs[3], zero_const(ValueType::U32)};
                        val_lanes[bi.val_id] = std::move(res);
                    }
                } else if ((cname.rfind("air.read_texture_1d", 0) == 0 ||
                            cname.rfind("air.read_texture_2d_array", 0) == 0 ||
                            cname.rfind("air.read_texture_2d_ms", 0) == 0 ||
                            cname.rfind("air.sample_texture_2d_ms", 0) == 0 ||
                            cname.rfind("air.read_texture_3d", 0) == 0 ||
                            cname.rfind("air.read_texture_cube", 0) == 0 ||
                            cname.rfind("air.read_depth_", 0) == 0) &&
                           bi.ops.size() >= 4u) {
                    const bool is_depth = (cname.rfind("air.read_depth_", 0) == 0);
                    const bool is_1d = (cname.rfind("air.read_texture_1d", 0) == 0);
                    const bool is_ms = (cname.find("_ms") != std::string::npos);
                    const bool is_arr = (cname.find("_array") != std::string::npos);
                    const bool is_3d = (cname.find("_3d") != std::string::npos);
                    const bool is_cube = (cname.find("_cube") != std::string::npos);
                    const uint32_t tex_vid = static_cast<uint32_t>(bi.ops[1]);
                    const uint32_t tex_slot = texture_slot_of.count(tex_vid) ? texture_slot_of[tex_vid] : 0u;
                    // Real Apple AIR: read_depth_* has i32 depth_mode at ops[3], coords at ops[4];
                    // all read_texture_* have (tex[1], samp[2], coords[3], ...).
                    size_t idx = is_depth ? 4u : 3u;
                    auto coord_l = (idx < bi.ops.size())
                                       ? get_lanes(static_cast<uint32_t>(bi.ops[idx++]))
                                       : std::vector<uint32_t>{};
                    const size_t ncoords = is_3d ? 3u : (is_1d ? 1u : 2u);
                    while (coord_l.size() < ncoords) coord_l.push_back(zero_const(ValueType::U32));
                    uint32_t slice_or_face_id = 0u;
                    if ((is_arr || is_cube) && idx < bi.ops.size()) {
                        const auto sl = get_lanes(static_cast<uint32_t>(bi.ops[idx++]));
                        slice_or_face_id = sl.empty() ? zero_const(ValueType::U32) : sl[0];
                    }
                    uint32_t sample_id = 0u;
                    uint32_t lod_id = zero_const(ValueType::U32);
                    if (is_ms) {
                        if (idx < bi.ops.size()) {
                            const auto sl = get_lanes(static_cast<uint32_t>(bi.ops[idx++]));
                            sample_id = sl.empty() ? zero_const(ValueType::U32) : sl[0];
                        } else {
                            sample_id = zero_const(ValueType::U32);
                        }
                    } else {
                        // Add non-zero offset for 2D/2DArray/3D (1D and Cube have no offset arg before lod).
                        if (!is_1d && !is_cube && idx < bi.ops.size()) {
                            const uint32_t off_vid = static_cast<uint32_t>(bi.ops[idx++]);
                            std::vector<uint64_t> off_ci;
                            const bool z_off = resolve_const_ints(off_vid, &off_ci) &&
                                               std::all_of(off_ci.begin(), off_ci.end(), [](uint64_t v) { return v == 0ull; });
                            if (!z_off) {
                                const auto off_l = get_lanes(off_vid);
                                const ValueType cty =
                                    (cname.find(".i16.") != std::string::npos) ? ValueType::U16 : ValueType::U32;
                                for (size_t k = 0u; k < ncoords && k < off_l.size(); ++k) {
                                    Inst& ad = emit_inst(Op::IAdd, cty);
                                    ad.operands = {coord_l[k], off_l[k]};
                                    coord_l[k] = ad.id;
                                }
                            }
                        }
                        if (idx < bi.ops.size()) {
                            const auto ll = get_lanes(static_cast<uint32_t>(bi.ops[idx++]));
                            if (!ll.empty()) lod_id = ll[0];
                        }
                    }
                    ValueType st = ValueType::F32;
                    if (cname.find("v4f16") != std::string::npos) st = ValueType::F16;
                    else if (cname.find("v4i16") != std::string::npos) st = ValueType::U16;
                    else if (cname.find("v4i32") != std::string::npos) st = ValueType::U32;
                    uint8_t tflags = kTexFlagNone;
                    if (is_arr || is_cube) tflags |= kTexFlagArray;
                    if (is_3d) tflags |= kTexFlag3D;
                    if (!is_ms) tflags |= kTexFlagLod;
                    const bool is_rw_load = !is_ms && !is_depth && (rw_texture_vids.count(tex_vid) != 0u);
                    const Op tx_op = is_rw_load ? Op::ImageLoadEx : Op::TexFetchEx;
                    const size_t tx_idx = out_fn->insts.size();
                    const uint32_t tx_id = emit_inst(tx_op, st).id;
                    auto* tx_ptr = &out_fn->insts[tx_idx];
                    tx_ptr->slot = static_cast<uint8_t>(tex_slot);
                    tx_ptr->tex_flags = tflags;
                    tx_ptr->flag = is_ms;
                    if (is_rw_load) {
                        tx_ptr->subop = is_1d ? 1u : ((is_arr || is_3d || is_cube) ? 3u : 2u);
                        for (size_t k = 0u; k < ncoords; ++k) tx_ptr->operands.push_back(coord_l[k]);
                        if (is_arr || is_cube) tx_ptr->operands.push_back(slice_or_face_id);
                    } else if (is_ms) {
                        tx_ptr->subop = 4u; // MSAA isamm
                        tx_ptr->operands = {coord_l[0], coord_l[1], sample_id};
                    } else {
                        tx_ptr->subop = is_1d ? 1u : ((is_arr || is_3d || is_cube) ? 3u : 2u);
                        if (is_1d) {
                            tx_ptr->operands = {coord_l[0], zero_const(ValueType::U32), lod_id};
                        } else {
                            for (size_t k = 0u; k < ncoords; ++k) tx_ptr->operands.push_back(coord_l[k]);
                            if (is_arr || is_cube) tx_ptr->operands.push_back(slice_or_face_id);
                            tx_ptr->operands.push_back(lod_id);
                        }
                    }
                    std::array<uint32_t, 4> defs{};
                    for (uint8_t c = 0u; c < 4u; ++c) {
                        Inst& mv = emit_inst(Op::Mov, st);
                        mv.operands = {tx_id};
                        defs[c] = mv.id;
                    }
                    out_fn->insts[tx_idx].vector_defs = defs;
                    if (is_depth) {
                        const uint32_t out_lanes = std::max<uint32_t>(1u, local_mod.flat_lanes(bi.type_id));
                        std::vector<uint32_t> res;
                        res.push_back(defs[0]);
                        while (res.size() < out_lanes) res.push_back(zero_const(ValueType::U32));
                        val_lanes[bi.val_id] = std::move(res);
                    } else {
                        std::vector<uint32_t> res = {defs[0], defs[1], defs[2], defs[3], zero_const(ValueType::U32)};
                        val_lanes[bi.val_id] = std::move(res);
                    }
                } else if ((cname.rfind("air.block_read_texture_2d", 0) == 0) && bi.ops.size() >= 8u) {
                    // `air.block_read_texture_2d.*`:       (tex[1], samp[2], xy[3], off[4], lod[5], ..., dst_ptr[7], ..., dims[9])
                    // `air.block_read_texture_2d_array.*`: (tex[1], samp[2], xy[3], slice[4], off[5], lod[6], ..., dst_ptr[8], ..., dims[10])
                    const bool is_arr = (cname.find("_array") != std::string::npos);
                    const uint32_t tex_vid = static_cast<uint32_t>(bi.ops[1]);
                    const uint32_t tex_slot = texture_slot_of.count(tex_vid) ? texture_slot_of[tex_vid] : 0u;
                    auto xy_l = get_lanes(static_cast<uint32_t>(bi.ops[3]));
                    while (xy_l.size() < 2u) xy_l.push_back(zero_const(ValueType::U32));
                    size_t idx = 4u;
                    uint32_t slice_id = 0u;
                    if (is_arr && idx < bi.ops.size()) {
                        const auto sl = get_lanes(static_cast<uint32_t>(bi.ops[idx++]));
                        slice_id = sl.empty() ? zero_const(ValueType::U32) : sl[0];
                    }
                    if (idx < bi.ops.size()) {
                        const auto off_l = get_lanes(static_cast<uint32_t>(bi.ops[idx++]));
                        for (size_t k = 0u; k < 2u && k < off_l.size(); ++k) {
                            Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                            ad.operands = {xy_l[k], off_l[k]};
                            xy_l[k] = ad.id;
                        }
                    }
                    uint32_t lod_id = zero_const(ValueType::U32);
                    if (idx < bi.ops.size()) {
                        const auto ll = get_lanes(static_cast<uint32_t>(bi.ops[idx++]));
                        if (!ll.empty()) lod_id = ll[0];
                    }
                    ++idx; // skip flags i32
                    const uint32_t dst_ptr_vid = (idx < bi.ops.size()) ? static_cast<uint32_t>(bi.ops[idx]) : 0u;
                    uint32_t bw = 2u, bh = 2u;
                    if (idx + 2u < bi.ops.size()) {
                        std::vector<uint64_t> dci;
                        if (resolve_const_ints(static_cast<uint32_t>(bi.ops[idx + 2u]), &dci) && dci.size() >= 2u) {
                            bw = std::clamp<uint32_t>(static_cast<uint32_t>(dci[0]), 1u, 4u);
                            bh = std::clamp<uint32_t>(static_cast<uint32_t>(dci[1]), 1u, 4u);
                        }
                    }
                    ValueType st = ValueType::F32;
                    if (cname.find("v4f16") != std::string::npos) st = ValueType::F16;
                    else if (cname.find("v4i16") != std::string::npos) st = ValueType::U16;
                    else if (cname.find("v4i32") != std::string::npos) st = ValueType::U32;
                    const uint32_t elem_b = is_half_type(st) ? 2u : 4u;
                    auto d_ait = alloca_ptrs.find(dst_ptr_vid);
                    const auto dst_global_l = (d_ait == alloca_ptrs.end()) ? get_lanes(dst_ptr_vid) : std::vector<uint32_t>{};
                    for (uint32_t dy = 0u; dy < bh; ++dy) {
                        for (uint32_t dx = 0u; dx < bw; ++dx) {
                            uint32_t px = xy_l[0], py = xy_l[1];
                            if (dx > 0u) {
                                const uint32_t c = make_u32_const(dx);
                                Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                                ad.operands = {px, c};
                                px = ad.id;
                            }
                            if (dy > 0u) {
                                const uint32_t c = make_u32_const(dy);
                                Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                                ad.operands = {py, c};
                                py = ad.id;
                            }
                            const size_t tx_idx = out_fn->insts.size();
                            const uint32_t tx_id = emit_inst(Op::TexFetchEx, st).id;
                            out_fn->insts[tx_idx].slot = static_cast<uint8_t>(tex_slot);
                            out_fn->insts[tx_idx].subop = is_arr ? 3u : 2u;
                            out_fn->insts[tx_idx].tex_flags =
                                static_cast<uint8_t>(kTexFlagLod | (is_arr ? kTexFlagArray : 0u));
                            if (is_arr) out_fn->insts[tx_idx].operands = {px, py, slice_id, lod_id};
                            else out_fn->insts[tx_idx].operands = {px, py, lod_id};
                            std::array<uint32_t, 4> defs{};
                            for (uint8_t c = 0u; c < 4u; ++c) {
                                Inst& mv = emit_inst(Op::Mov, st);
                                mv.operands = {tx_id};
                                defs[c] = mv.id;
                            }
                            out_fn->insts[tx_idx].vector_defs = defs;
                            const uint32_t pix_off = (dy * bw + dx) * 4u * elem_b;
                            if (d_ait != alloca_ptrs.end() && d_ait->second.alloca_id < alloca_objs.size()) {
                                AllocaObj& dst_obj = alloca_objs[d_ait->second.alloca_id];
                                for (uint32_t c = 0u; c < 4u; ++c) {
                                    if (AllocaSlot* sl = find_alloca_slot(
                                            dst_obj, d_ait->second.byte_off + static_cast<int64_t>(pix_off + c * elem_b))) {
                                        Inst& mv = emit_inst(Op::Mov, sl->snap_type);
                                        mv.aux_id = sl->vreg_id;
                                        mv.operands = {defs[c]};
                                    }
                                }
                            } else if (!dst_global_l.empty()) {
                                for (uint32_t c = 0u; c < 4u; ++c) {
                                    uint32_t da = dst_global_l[0];
                                    const uint32_t boff = pix_off + c * elem_b;
                                    if (boff > 0u) {
                                        Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                        pa.operands = {da};
                                        pa.offset_bytes = static_cast<int32_t>(boff);
                                        da = pa.id;
                                    }
                                    Inst& sg = emit_inst(Op::StoreGlobal, ValueType::Void);
                                    sg.operands = {da, defs[c]};
                                }
                            }
                        }
                    }
                } else if (((cname == "air.sample_texture_2d" ||
                             cname.rfind("air.sample_texture_2d.", 0) == 0) ||
                            (cname == "air.sample_texture_3d" ||
                             cname.rfind("air.sample_texture_3d.", 0) == 0) ||
                            (cname == "air.read_texture_2d" ||
                             cname.rfind("air.read_texture_2d.", 0) == 0)) &&
                           bi.ops.size() >= 4u) {
                    const uint32_t tex_vid = static_cast<uint32_t>(bi.ops[1]);
                    const uint32_t samp_vid = static_cast<uint32_t>(bi.ops[2]);
                    std::vector<uint32_t> uv_l = get_lanes(static_cast<uint32_t>(bi.ops[3]));
                    const bool is_3d = cname.rfind("air.sample_texture_3d", 0) == 0;
                    const bool is_fetch = cname.rfind("air.read_texture_2d", 0) == 0;
                    const ValueType uv_zero_ty = is_fetch ? ValueType::U32 : ValueType::F32;
                    const size_t need_coords = is_3d ? 3u : 2u;
                    while (uv_l.size() < need_coords) {
                        uv_l.push_back(zero_const(uv_zero_ty));
                    }
                    uint32_t tex_slot = texture_slot_of.count(tex_vid) ? texture_slot_of[tex_vid] : 0u;
                    uint32_t samp_slot = 0u;
                    if (sampler_slot_of.count(samp_vid)) {
                        samp_slot = sampler_slot_of[samp_vid];
                    } else if (inline_sampler_slots.count(samp_vid)) {
                        samp_slot = inline_sampler_slots[samp_vid];
                    } else {
                        GlobalPtr sgp{};
                        if (resolve_global_ptr_const(local_mod, values, const_global_ptr, samp_vid, &sgp)) {
                            if (auto isit = inline_sampler_slots.find(sgp.gvid);
                                isit != inline_sampler_slots.end()) {
                                samp_slot = isit->second;
                            }
                        }
                    }
                    if (is_fetch && bi.ops.size() >= 5u) {
                        const uint32_t off_vid = static_cast<uint32_t>(bi.ops[4]);
                        std::vector<uint64_t> off_ci;
                        const bool is_zero_off =
                            resolve_const_ints(off_vid, &off_ci) &&
                            std::all_of(off_ci.begin(), off_ci.end(), [](uint64_t v) { return v == 0ull; });
                        if (!is_zero_off) {
                            const auto off_l = get_lanes(off_vid);
                            const ValueType coord_ty =
                                (cname.find(".i16.") != std::string::npos) ? ValueType::U16 : ValueType::U32;
                            for (size_t k = 0; k < 2u && k < off_l.size(); ++k) {
                                Inst& add_o = emit_inst(Op::IAdd, coord_ty);
                                add_o.operands = {uv_l[k], off_l[k]};
                                uv_l[k] = add_o.id;
                            }
                        }
                    } else if (!is_fetch && !is_3d && bi.ops.size() >= 6u) {
                        // Honor constant integer texel offset (`air.sample_texture_2d(..., <2 x i32> offset, ...)`):
                        // normalize by TexSize2D(0) and add to (u, v).
                        const uint32_t off_vid = static_cast<uint32_t>(bi.ops[5]);
                        std::vector<uint64_t> off_ci;
                        if (resolve_const_ints(off_vid, &off_ci) && off_ci.size() >= 2u &&
                            (static_cast<int32_t>(off_ci[0]) != 0 || static_cast<int32_t>(off_ci[1]) != 0)) {
                            const uint64_t sz_key =
                                (static_cast<uint64_t>(tex_slot) << 32u) | 0x80000000ull;
                            std::array<uint32_t, 4> sz_defs{};
                            if (auto sit = bb_tex_size_cache.find(sz_key);
                                sit != bb_tex_size_cache.end()) {
                                sz_defs = sit->second;
                            } else {
                                const uint32_t lod0 = zero_const(ValueType::U32);
                                const size_t tsz_idx = out_fn->insts.size();
                                const uint32_t tsz_id = emit_inst(Op::TexSize2D, ValueType::U32).id;
                                out_fn->insts[tsz_idx].slot = static_cast<uint8_t>(tex_slot);
                                out_fn->insts[tsz_idx].operands = {lod0};
                                for (uint8_t c = 0u; c < 4u; ++c) {
                                    Inst& mv = emit_inst(Op::Mov, ValueType::U32);
                                    mv.operands = {tsz_id};
                                    sz_defs[c] = mv.id;
                                }
                                if (tsz_idx < out_fn->insts.size() && out_fn->insts[tsz_idx].id == tsz_id) {
                                    out_fn->insts[tsz_idx].vector_defs = sz_defs;
                                }
                                bb_tex_size_cache[sz_key] = sz_defs;
                            }
                            auto& inv_dims = bb_tex_inv_size_cache[tex_slot];
                            for (size_t k = 0u; k < 2u; ++k) {
                                const int32_t so = static_cast<int32_t>(off_ci[k]);
                                if (so == 0) continue;
                                if (inv_dims[k] == 0u) {
                                    uint32_t dim_f = 0u;
                                    {
                                        Inst& cv = emit_inst(Op::UIToFP, ValueType::F32);
                                        cv.operands = {sz_defs[k]};
                                        dim_f = cv.id;
                                    }
                                    const uint32_t one_f = make_f32_const(1.0f);
                                    Inst& inv = emit_inst(Op::FDiv, ValueType::F32);
                                    inv.operands = {one_f, dim_f};
                                    inv_dims[k] = inv.id;
                                }
                                if (so == 1) {
                                    Inst& ad = emit_inst(Op::FAdd, ValueType::F32);
                                    ad.operands = {uv_l[k], inv_dims[k]};
                                    uv_l[k] = ad.id;
                                } else if (so == -1) {
                                    Inst& sb = emit_inst(Op::FSub, ValueType::F32);
                                    sb.operands = {uv_l[k], inv_dims[k]};
                                    uv_l[k] = sb.id;
                                } else {
                                    const uint32_t off_f = make_f32_const(static_cast<float>(so));
                                    uint32_t duv = 0u;
                                    {
                                        Inst& ml = emit_inst(Op::FMul, ValueType::F32);
                                        ml.operands = {off_f, inv_dims[k]};
                                        duv = ml.id;
                                    }
                                    Inst& ad = emit_inst(Op::FAdd, ValueType::F32);
                                    ad.operands = {uv_l[k], duv};
                                    uv_l[k] = ad.id;
                                }
                            }
                        }
                    }
                    ValueType st = ValueType::F32;
                    if (cname.find("v4f16") != std::string::npos) st = ValueType::F16;
                    else if (cname.find("v4i16") != std::string::npos) st = ValueType::U16;
                    else if (cname.find("v4i32") != std::string::npos) st = ValueType::U32;

                    // Detect explicit LOD (`is_explicit_lod == true`), LOD bias (`is_explicit_lod == false`
                    // with non-zero bias in `ops[7]`), or explicit integer `lod` in `air.read_texture_2d` (`ops[5]`).
                    bool use_explicit_lod = false;
                    bool use_lod_bias = false;
                    uint32_t lod_id = 0u;
                    if (is_fetch) {
                        if (bi.ops.size() >= 6u) {
                            const uint32_t fetch_lod_vid = static_cast<uint32_t>(bi.ops[5]);
                            std::vector<uint64_t> fl_ci;
                            const bool is_zero_lod =
                                resolve_const_ints(fetch_lod_vid, &fl_ci) &&
                                !fl_ci.empty() && fl_ci[0] == 0ull;
                            if (!is_zero_lod) {
                                const auto fl_l = get_lanes(fetch_lod_vid);
                                if (!fl_l.empty()) {
                                    use_explicit_lod = true;
                                    lod_id = fl_l[0];
                                }
                            }
                        }
                    } else {
                        if (bi.ops.size() >= 8u) {
                            std::vector<uint64_t> lod_flag_ci;
                            if (resolve_const_ints(static_cast<uint32_t>(bi.ops[6]), &lod_flag_ci) &&
                                !lod_flag_ci.empty() && lod_flag_ci[0] != 0ull) {
                                use_explicit_lod = true;
                                const auto lod_l = get_lanes(static_cast<uint32_t>(bi.ops[7]));
                                lod_id = lod_l.empty() ? zero_const(ValueType::F32) : lod_l[0];
                            } else if (!is_3d && out_fn->stage == ShaderStage::Fragment) {
                                const uint32_t bias_vid = static_cast<uint32_t>(bi.ops[7]);
                                auto is_zero_or_nan_f32 = [](uint32_t bits) -> bool {
                                    return (bits & 0x7fffffffu) == 0u ||
                                           (((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u));
                                };
                                bool is_zero_bias = false;
                                if (bias_vid < values.size() &&
                                    values[bias_vid].kind == BcModule::ValKind::Const &&
                                    values[bias_vid].index < local_mod.constants.size()) {
                                    const auto& bc = local_mod.constants[values[bias_vid].index];
                                    if (bc.kind == BcConst::Kind::Zero || bc.kind == BcConst::Kind::Undef ||
                                        (bc.kind == BcConst::Kind::Float32 &&
                                         is_zero_or_nan_f32(static_cast<uint32_t>(bc.int_val)))) {
                                        is_zero_bias = true;
                                    }
                                }
                                if (!is_zero_bias) {
                                    const auto bias_l = get_lanes(bias_vid);
                                    if (!bias_l.empty()) {
                                        bool folded_z = false;
                                        for (auto it = out_fn->insts.rbegin(); it != out_fn->insts.rend(); ++it) {
                                            if (it->id == bias_l[0]) {
                                                if (it->op == Op::ConstF32 &&
                                                    is_zero_or_nan_f32(static_cast<uint32_t>(it->imm_bits))) {
                                                    folded_z = true;
                                                }
                                                break;
                                            }
                                        }
                                        if (!folded_z) {
                                            use_lod_bias = true;
                                            lod_id = bias_l[0];
                                        }
                                    }
                                }
                            }
                        }
                        if (!use_explicit_lod && !use_lod_bias && out_fn->stage != ShaderStage::Fragment) {
                            use_explicit_lod = true;
                            lod_id = zero_const(ValueType::F32);
                        }
                    }

                    const bool is_rw_load = is_fetch && (rw_texture_vids.count(tex_vid) != 0u);
                    const Op tx_op = is_rw_load
                                         ? Op::ImageLoad2D
                                         : (is_fetch
                                                ? Op::TexFetch2D
                                                : (is_3d ? (use_explicit_lod ? Op::TexSample3DLod : Op::TexSample3D)
                                                         : ((use_explicit_lod || use_lod_bias) ? Op::TexSample2DLod
                                                                                               : Op::TexSample2D)));
                    const size_t tx_idx = out_fn->insts.size();
                    const uint32_t tx_id = emit_inst(tx_op, st).id;
                    auto* tx_ptr = &out_fn->insts[tx_idx];
                    tx_ptr->slot = static_cast<uint8_t>(tex_slot);
                    tx_ptr->aux_slot = static_cast<uint8_t>(samp_slot);
                    tx_ptr->flag = use_lod_bias; // true -> Cat5 `samb` (LOD bias)
                    if (is_rw_load) {
                        tx_ptr->operands = {uv_l[0], uv_l[1]};
                    } else if (is_3d) {
                        if (use_explicit_lod) {
                            tx_ptr->operands = {uv_l[0], uv_l[1], uv_l[2], lod_id};
                        } else {
                            tx_ptr->operands = {uv_l[0], uv_l[1], uv_l[2]};
                        }
                    } else if (use_explicit_lod || use_lod_bias) {
                        tx_ptr->operands = {uv_l[0], uv_l[1], lod_id};
                    } else {
                        tx_ptr->operands = {uv_l[0], uv_l[1]};
                    }
                    std::vector<uint32_t> res(5, 0u);
                    std::array<uint32_t, 4> defs{};
                    for (uint8_t c = 0; c < 4u; ++c) {
                        Inst& mv = emit_inst(Op::Mov, st);
                        mv.operands = {tx_id};
                        defs[c] = mv.id;
                        res[c] = mv.id;
                    }
                    // Direct O(1) index update after vector reallocations.
                    if (tx_idx < out_fn->insts.size() && out_fn->insts[tx_idx].id == tx_id) {
                        out_fn->insts[tx_idx].vector_defs = defs;
                    }
                    res[4] = zero_const(ValueType::U32);
                    val_lanes[bi.val_id] = std::move(res);
                } else if ((cname.rfind("air.write_texture_2d_array", 0) == 0 ||
                            cname.rfind("air.write_texture_3d", 0) == 0 ||
                            cname.rfind("air.write_texture_cube", 0) == 0 ||
                            cname.rfind("air.write_texture_1d", 0) == 0) &&
                           bi.ops.size() >= 4u) {
                    // MUST precede `air.write_texture_2d` so `_2d_array` never misreads slice index as color!
                    const bool is_1d = (cname.rfind("air.write_texture_1d", 0) == 0);
                    const bool is_arr = (cname.rfind("air.write_texture_2d_array", 0) == 0);
                    const bool is_cube = (cname.rfind("air.write_texture_cube", 0) == 0);
                    const bool is_3d = (cname.rfind("air.write_texture_3d", 0) == 0);
                    const uint32_t tex_vid = static_cast<uint32_t>(bi.ops[1]);
                    const uint32_t tex_slot = texture_slot_of.count(tex_vid) ? texture_slot_of[tex_vid] : 0u;
                    auto coord_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                    uint32_t slice_id = 0u;
                    size_t val_op_idx = 3u;
                    if (is_arr || is_cube) {
                        const auto sl = get_lanes(static_cast<uint32_t>(bi.ops[3]));
                        slice_id = sl.empty() ? zero_const(ValueType::U32) : sl[0];
                        val_op_idx = 4u;
                    }
                    auto val_l = (val_op_idx < bi.ops.size())
                                     ? get_lanes(static_cast<uint32_t>(bi.ops[val_op_idx]))
                                     : std::vector<uint32_t>{};
                    const size_t ncoords = is_1d ? 1u : (is_3d ? 3u : 2u);
                    while (coord_l.size() < ncoords) coord_l.push_back(zero_const(ValueType::U32));
                    const size_t last_dot = cname.rfind('.');
                    const std::string vtok = (last_dot != std::string::npos) ? cname.substr(last_dot + 1u) : "";
                    ValueType vst = ValueType::F32;
                    if (vtok.find("f16") != std::string::npos) vst = ValueType::F16;
                    else if (vtok.find("i16") != std::string::npos || vtok.find("u16") != std::string::npos) vst = ValueType::U16;
                    else if (vtok.find("i32") != std::string::npos || vtok.find("u32") != std::string::npos) vst = ValueType::U32;
                    const size_t lod_op_idx = val_op_idx + 1u;
                    uint32_t mip_id = 0u;
                    if (lod_op_idx < bi.ops.size()) {
                        const uint32_t lod_vid = static_cast<uint32_t>(bi.ops[lod_op_idx]);
                        std::vector<uint64_t> lci;
                        const bool is_const_zero =
                            resolve_const_ints(lod_vid, &lci) && !lci.empty() && lci[0] == 0ull;
                        if (!is_const_zero) {
                            const auto ml = get_lanes(lod_vid);
                            if (!ml.empty()) {
                                const uint32_t mty = (lod_vid < values.size()) ? values[lod_vid].type_id : 0u;
                                if (is_half_type(local_mod.scalar_snap_type(mty))) {
                                    Inst& ze = emit_inst(Op::ZExt, ValueType::U32);
                                    ze.operands = {ml[0]};
                                    mip_id = ze.id;
                                } else {
                                    mip_id = ml[0];
                                }
                            }
                        }
                    }
                    if (val_l.empty()) val_l.push_back(zero_const(vst));
                    Inst& st_ins = emit_inst(Op::ImageStoreEx, vst);
                    st_ins.slot = static_cast<uint8_t>(tex_slot);
                    st_ins.subop = is_1d ? 1u : (is_3d ? 3u : 2u);
                    st_ins.tex_flags = static_cast<uint8_t>(
                        ((is_arr || is_cube) ? kTexFlagArray : (is_3d ? kTexFlag3D : 0u)) |
                        (mip_id != 0u ? kTexFlagLod : 0u));
                    for (size_t k = 0u; k < ncoords; ++k) st_ins.operands.push_back(coord_l[k]);
                    if (is_arr || is_cube) st_ins.operands.push_back(slice_id);
                    for (size_t c = 0u; c < std::min<size_t>(4u, val_l.size()); ++c) {
                        st_ins.operands.push_back(val_l[c]);
                    }
                    if (mip_id != 0u) st_ins.operands.push_back(mip_id);
                } else if (cname.rfind("air.write_texture_2d", 0) == 0 && bi.ops.size() >= 4u) {
                    // `@air.write_texture_2d.<coord>.<val>(ptr tex, <2 x coord> xy, <4 x T> val, i16/i32 lod, ...)`
                    const uint32_t tex_vid = static_cast<uint32_t>(bi.ops[1]);
                    const uint32_t tex_slot = texture_slot_of.count(tex_vid) ? texture_slot_of[tex_vid] : 0u;
                    std::vector<uint32_t> xy_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                    std::vector<uint32_t> val_l = get_lanes(static_cast<uint32_t>(bi.ops[3]));
                    while (xy_l.size() < 2u) xy_l.push_back(zero_const(ValueType::U32));
                    const size_t last_dot = cname.rfind('.');
                    const std::string vtok = (last_dot != std::string::npos) ? cname.substr(last_dot + 1u) : "";
                    ValueType vst = ValueType::F32;
                    if (vtok.find("f16") != std::string::npos) vst = ValueType::F16;
                    else if (vtok.find("i16") != std::string::npos || vtok.find("u16") != std::string::npos) vst = ValueType::U16;
                    else if (vtok.find("i32") != std::string::npos || vtok.find("u32") != std::string::npos) vst = ValueType::U32;
                    if (val_l.empty()) val_l.push_back(zero_const(vst));
                    uint32_t mip_id = 0u;
                    if (bi.ops.size() >= 5u) {
                        const uint32_t lod_vid = static_cast<uint32_t>(bi.ops[4]);
                        std::vector<uint64_t> lci;
                        const bool is_const_zero =
                            resolve_const_ints(lod_vid, &lci) && !lci.empty() && lci[0] == 0ull;
                        if (!is_const_zero) {
                            const auto ml = get_lanes(lod_vid);
                            if (!ml.empty()) {
                                const uint32_t mty = (lod_vid < values.size()) ? values[lod_vid].type_id : 0u;
                                if (is_half_type(local_mod.scalar_snap_type(mty))) {
                                    Inst& ze = emit_inst(Op::ZExt, ValueType::U32);
                                    ze.operands = {ml[0]};
                                    mip_id = ze.id;
                                } else {
                                    mip_id = ml[0];
                                }
                            }
                        }
                    }
                    if (mip_id != 0u) {
                        Inst& st_ins = emit_inst(Op::ImageStoreEx, vst);
                        st_ins.slot = static_cast<uint8_t>(tex_slot);
                        st_ins.subop = 2u;
                        st_ins.tex_flags = static_cast<uint8_t>(kTexFlagLod);
                        st_ins.operands.push_back(xy_l[0]);
                        st_ins.operands.push_back(xy_l[1]);
                        for (size_t c = 0u; c < std::min<size_t>(4u, val_l.size()); ++c) {
                            st_ins.operands.push_back(val_l[c]);
                        }
                        st_ins.operands.push_back(mip_id);
                    } else {
                        Inst& st_ins = emit_inst(Op::ImageStore2D, vst);
                        st_ins.slot = static_cast<uint8_t>(tex_slot);
                        st_ins.operands.push_back(xy_l[0]);
                        st_ins.operands.push_back(xy_l[1]);
                        for (size_t c = 0u; c < std::min<size_t>(4u, val_l.size()); ++c) {
                            st_ins.operands.push_back(val_l[c]);
                        }
                    }
                } else if (cname.rfind("air.load.implicit_imageblock", 0) == 0 && bi.ops.size() >= 3u) {
                    // `@air.load.implicit_imageblock.<v4T>(i32 rt_idx, <2 x i16/i32> tile_xy, ...)`
                    std::vector<uint64_t> rt_ci;
                    const uint32_t rt_idx =
                        (resolve_const_ints(static_cast<uint32_t>(bi.ops[1]), &rt_ci) && !rt_ci.empty())
                            ? static_cast<uint32_t>(rt_ci[0] & 7u)
                            : 0u;
                    std::vector<uint32_t> xy_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                    while (xy_l.size() < 2u) xy_l.push_back(zero_const(ValueType::U32));
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    const uint32_t out_lanes = std::max(1u, local_mod.flat_lanes(bi.type_id));
                    out_fn->tile_color_read_mask |= static_cast<uint8_t>(1u << rt_idx);
                    const size_t cf_idx = out_fn->insts.size();
                    const uint32_t cf_id = emit_inst(Op::ColorFetch, st).id;
                    out_fn->insts[cf_idx].slot = static_cast<uint8_t>(rt_idx);
                    out_fn->insts[cf_idx].operands = {xy_l[0], xy_l[1]};
                    std::vector<uint32_t> res;
                    std::array<uint32_t, 4> defs{};
                    for (uint8_t c = 0u; c < 4u; ++c) {
                        Inst& mv = emit_inst(Op::Mov, st);
                        mv.operands = {cf_id};
                        defs[c] = mv.id;
                        if (c < out_lanes) res.push_back(mv.id);
                    }
                    if (cf_idx < out_fn->insts.size() && out_fn->insts[cf_idx].id == cf_id) {
                        out_fn->insts[cf_idx].vector_defs = defs;
                    }
                    while (res.size() < out_lanes) res.push_back(zero_const(st));
                    val_lanes[bi.val_id] = std::move(res);
                } else if (cname.rfind("air.store.implicit_imageblock", 0) == 0 && bi.ops.size() >= 4u) {
                    // `@air.store.implicit_imageblock.<v4T>(<4 x T> val, i32 rt_idx, <2 x i16/i32> tile_xy, ...)`
                    std::vector<uint32_t> val_l = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                    std::vector<uint64_t> rt_ci;
                    const uint32_t rt_idx =
                        (resolve_const_ints(static_cast<uint32_t>(bi.ops[2]), &rt_ci) && !rt_ci.empty())
                            ? static_cast<uint32_t>(rt_ci[0] & 7u)
                            : 0u;
                    std::vector<uint32_t> xy_l = get_lanes(static_cast<uint32_t>(bi.ops[3]));
                    while (xy_l.size() < 2u) xy_l.push_back(zero_const(ValueType::U32));
                    ValueType vst = ValueType::F32;
                    if (cname.find("f16") != std::string::npos) vst = ValueType::F16;
                    else if (cname.find("i16") != std::string::npos || cname.find("u16") != std::string::npos) vst = ValueType::U16;
                    else if (cname.find("i32") != std::string::npos || cname.find("u32") != std::string::npos) vst = ValueType::U32;
                    while (val_l.size() < 4u) val_l.push_back(zero_const(vst));
                    out_fn->tile_color_write_mask |= static_cast<uint8_t>(1u << rt_idx);
                    Inst& cs_ins = emit_inst(Op::ColorStore, vst);
                    cs_ins.slot = static_cast<uint8_t>(rt_idx);
                    cs_ins.operands = {val_l[0], val_l[1], val_l[2], val_l[3], xy_l[0], xy_l[1]};
                } else if (cname.rfind("air.load.explicit_imageblock", 0) == 0 ||
                           cname.rfind("air.read_imageblock", 0) == 0) {
                    out_fn->uses_imageblock = true;
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    const uint32_t out_lanes = std::max(1u, local_mod.flat_lanes(bi.type_id));
                    const uint32_t elem_bytes = is_half_type(st) ? 2u : 4u;
                    std::vector<uint32_t> xy_l = (bi.ops.size() >= 3u) ? get_lanes(static_cast<uint32_t>(bi.ops[2])) : std::vector<uint32_t>{};
                    std::vector<uint32_t> res;
                    res.reserve(out_lanes);
                    for (uint32_t k = 0u; k < out_lanes; ++k) {
                        Inst& r = emit_inst(Op::ImageblockRead, st);
                        r.offset_bytes = static_cast<int32_t>(k * elem_bytes);
                        if (xy_l.size() >= 2u) r.operands = {xy_l[0], xy_l[1]};
                        res.push_back(r.id);
                    }
                    out_fn->imageblock_bytes_per_sample = std::max(
                        out_fn->imageblock_bytes_per_sample, out_lanes * elem_bytes);
                    val_lanes[bi.val_id] = std::move(res);
                } else if (cname.rfind("air.imageblock_data", 0) == 0) {
                    // `air.imageblock_data(<2 x i16/i32> xy, i32 slice_off, i16 sample_id)` -> addrspace(4) ptr
                    out_fn->uses_imageblock = true;
                    ImageblockPtr ibp{};
                    if (bi.ops.size() >= 2u) {
                        const uint32_t xy_vid = static_cast<uint32_t>(bi.ops[1]);
                        const auto xy_l = get_lanes(xy_vid);
                        const uint32_t xy_ty = (xy_vid < values.size()) ? values[xy_vid].type_id : 0u;
                        const bool xy_half = is_half_type(local_mod.scalar_snap_type(xy_ty));
                        if (xy_l.size() >= 2u) {
                            if (xy_half) {
                                Inst& zx = emit_inst(Op::ZExt, ValueType::U32);
                                zx.operands = {xy_l[0]};
                                ibp.coord_x_id = zx.id;
                                Inst& zy = emit_inst(Op::ZExt, ValueType::U32);
                                zy.operands = {xy_l[1]};
                                ibp.coord_y_id = zy.id;
                            } else {
                                ibp.coord_x_id = xy_l[0];
                                ibp.coord_y_id = xy_l[1];
                            }
                        }
                    }
                    if (bi.ops.size() >= 3u) {
                        int64_t soff = 0;
                        if (get_const_i64(static_cast<uint32_t>(bi.ops[2]), &soff)) {
                            ibp.byte_off = static_cast<int32_t>(soff);
                        }
                    }
                    if (bi.ops.size() >= 4u) {
                        std::vector<uint64_t> sci;
                        if (!resolve_const_ints(static_cast<uint32_t>(bi.ops[3]), &sci) ||
                            (!sci.empty() && sci[0] != 0ull)) {
                            const auto sl = get_lanes(static_cast<uint32_t>(bi.ops[3]));
                            if (!sl.empty()) ibp.sample_id = sl[0];
                        }
                    }
                    imageblock_ptrs[bi.val_id] = ibp;
                    val_lanes[bi.val_id] = {zero_const(ValueType::Ptr64)};
                } else if (cname.rfind("air.write_imageblock_slice_to_texture_2d", 0) == 0 &&
                           bi.ops.size() >= 7u) {
                    // Verified Apple AIR signature (`llvm-dis` across QuartzCore / CMImaging / CinematicFraming):
                    //   @air.write_imageblock_slice_to_texture_2d[_array].<coord>.<val>(
                    //       tex[1], ib_ptr[2], i1 has_explicit_size[3],
                    //       <2 x coord> ib_off_xy[4], <2 x coord> slice_size_xy[5],
                    //       <2 x coord> tex_xy[6], [array_slice[7],] mip, ...)
                    // Apple kernels invoke this inside `if ((tid.x | tid.y) == 0)` after a
                    // threadgroup barrier (single-thread DMA trigger on AGX), so lower as a
                    // complete 2D copy loop over `slice_size_xy` (or `(ImageblockWidth, ImageblockHeight)`
                    // when `has_explicit_size == false`, where `slice_size_xy` is `undef`).
                    out_fn->uses_imageblock = true;
                    const bool is_arr = (cname.find("_array") != std::string::npos);
                    const uint32_t tex_vid = static_cast<uint32_t>(bi.ops[1]);
                    const uint32_t ib_vid = static_cast<uint32_t>(bi.ops[2]);
                    const uint32_t has_sz_vid = static_cast<uint32_t>(bi.ops[3]);
                    const uint32_t ib_off_vid = static_cast<uint32_t>(bi.ops[4]);
                    const uint32_t sz_vid = static_cast<uint32_t>(bi.ops[5]);
                    const uint32_t tex_xy_vid = static_cast<uint32_t>(bi.ops[6]);
                    const uint32_t tex_slot = texture_slot_of.count(tex_vid) ? texture_slot_of[tex_vid] : 0u;
                    auto ensure_u32_lane = [&](uint32_t vid, uint32_t lane_id) -> uint32_t {
                        const uint32_t ty = (vid < values.size()) ? values[vid].type_id : 0u;
                        if (is_half_type(local_mod.scalar_snap_type(ty))) {
                            Inst& ze = emit_inst(Op::ZExt, ValueType::U32);
                            ze.operands = {lane_id};
                            return ze.id;
                        }
                        return lane_id;
                    };
                    bool has_explicit_size = true;
                    {
                        std::vector<uint64_t> hci;
                        if (resolve_const_ints(has_sz_vid, &hci) && !hci.empty()) {
                            has_explicit_size = (hci[0] != 0ull);
                        }
                    }
                    const auto ib_off_xy = get_lanes(ib_off_vid);
                    const auto tex_xy = get_lanes(tex_xy_vid);
                    const uint32_t ib_off_x =
                        ib_off_xy.size() >= 1u ? ensure_u32_lane(ib_off_vid, ib_off_xy[0]) : zero_const(ValueType::U32);
                    const uint32_t ib_off_y =
                        ib_off_xy.size() >= 2u ? ensure_u32_lane(ib_off_vid, ib_off_xy[1]) : zero_const(ValueType::U32);
                    const uint32_t tex_x =
                        tex_xy.size() >= 1u ? ensure_u32_lane(tex_xy_vid, tex_xy[0]) : zero_const(ValueType::U32);
                    const uint32_t tex_y =
                        tex_xy.size() >= 2u ? ensure_u32_lane(tex_xy_vid, tex_xy[1]) : zero_const(ValueType::U32);
                    uint32_t slice_id = 0u;
                    if (is_arr && bi.ops.size() >= 8u) {
                        const uint32_t sl_vid = static_cast<uint32_t>(bi.ops[7]);
                        const auto sl = get_lanes(sl_vid);
                        slice_id = sl.empty() ? zero_const(ValueType::U32) : ensure_u32_lane(sl_vid, sl[0]);
                    }
                    uint32_t mip_id = 0u;
                    const size_t mip_op_idx = is_arr ? 8u : 7u;
                    if (bi.ops.size() > mip_op_idx) {
                        const uint32_t mip_vid = static_cast<uint32_t>(bi.ops[mip_op_idx]);
                        std::vector<uint64_t> mci;
                        const bool is_const_zero =
                            resolve_const_ints(mip_vid, &mci) && !mci.empty() && mci[0] == 0ull;
                        if (!is_const_zero) {
                            const auto ml = get_lanes(mip_vid);
                            if (!ml.empty()) {
                                mip_id = ensure_u32_lane(mip_vid, ml[0]);
                            }
                        }
                    }
                    const size_t last_dot = cname.rfind('.');
                    const std::string vtok = (last_dot != std::string::npos) ? cname.substr(last_dot + 1u) : "";
                    ValueType vst = ValueType::F32;
                    uint32_t nch = 4u;
                    if (vtok.find("f16") != std::string::npos) vst = ValueType::F16;
                    else if (vtok.find("i16") != std::string::npos || vtok.find("u16") != std::string::npos) vst = ValueType::U16;
                    else if (vtok.find("i32") != std::string::npos || vtok.find("u32") != std::string::npos) vst = ValueType::U32;
                    if (vtok.find("v2") != std::string::npos) nch = 2u;
                    else if (vtok.find("v4") == std::string::npos && vtok.find("v3") == std::string::npos) nch = 1u;
                    const uint32_t elem_b = is_half_type(vst) ? 2u : 4u;
                    int32_t base_off = 0;
                    uint32_t ib_sample_id = 0u;
                    uint32_t ib_base_x = ib_off_x;
                    uint32_t ib_base_y = ib_off_y;
                    if (auto ibit = imageblock_ptrs.find(ib_vid); ibit != imageblock_ptrs.end()) {
                        base_off = ibit->second.byte_off;
                        ib_sample_id = ibit->second.sample_id;
                        if (ibit->second.coord_x_id != 0u) {
                            Inst& ax = emit_inst(Op::IAdd, ValueType::U32);
                            ax.operands = {ibit->second.coord_x_id, ib_off_x};
                            ib_base_x = ax.id;
                        }
                        if (ibit->second.coord_y_id != 0u) {
                            Inst& ay = emit_inst(Op::IAdd, ValueType::U32);
                            ay.operands = {ibit->second.coord_y_id, ib_off_y};
                            ib_base_y = ay.id;
                        }
                    }
                    const uint32_t zero_u32 = zero_const(ValueType::U32);
                    // Per Metal spec, texture2d::write(imageblock_slice) ALWAYS clamps slice_size
                    // to the remaining runtime imageblock bounds (ImageblockWidth - ib_base_x,
                    // ImageblockHeight - ib_base_y) even when slice_size is a compile-time constant
                    // (e.g. QuartzCore backdrop_capture_compute_tile_{lph,lpf} passes ushort2(32,32)
                    // on 16x16 and partial-edge imageblocks).
                    uint32_t rem_x = 0u, rem_y = 0u;
                    {
                        uint32_t ib_w_id = 0u, ib_h_id = 0u;
                        {
                            Inst& sw = emit_inst(Op::SysValue, ValueType::U32);
                            sw.sysval = SysValueKind::ImageblockWidth;
                            ib_w_id = sw.id;
                        }
                        {
                            Inst& sh = emit_inst(Op::SysValue, ValueType::U32);
                            sh.sysval = SysValueKind::ImageblockHeight;
                            ib_h_id = sh.id;
                        }
                        uint32_t in_x_id = 0u, diff_x_id = 0u;
                        {
                            Inst& cx = emit_inst(Op::ICmp, ValueType::U32);
                            cx.comp = static_cast<uint8_t>(CmpPred::Lt);
                            cx.flag = true;
                            cx.operands = {ib_base_x, ib_w_id};
                            in_x_id = cx.id;
                        }
                        {
                            Inst& dx = emit_inst(Op::ISub, ValueType::U32);
                            dx.operands = {ib_w_id, ib_base_x};
                            diff_x_id = dx.id;
                        }
                        {
                            Inst& rx = emit_inst(Op::Select, ValueType::U32);
                            rx.operands = {in_x_id, diff_x_id, zero_u32};
                            rem_x = rx.id;
                        }
                        uint32_t in_y_id = 0u, diff_y_id = 0u;
                        {
                            Inst& cy = emit_inst(Op::ICmp, ValueType::U32);
                            cy.comp = static_cast<uint8_t>(CmpPred::Lt);
                            cy.flag = true;
                            cy.operands = {ib_base_y, ib_h_id};
                            in_y_id = cy.id;
                        }
                        {
                            Inst& dy = emit_inst(Op::ISub, ValueType::U32);
                            dy.operands = {ib_h_id, ib_base_y};
                            diff_y_id = dy.id;
                        }
                        {
                            Inst& ry = emit_inst(Op::Select, ValueType::U32);
                            ry.operands = {in_y_id, diff_y_id, zero_u32};
                            rem_y = ry.id;
                        }
                    }
                    uint32_t sz_x = rem_x, sz_y = rem_y;
                    if (has_explicit_size) {
                        const auto sz_xy = get_lanes(sz_vid);
                        const uint32_t req_x = sz_xy.size() >= 1u ? ensure_u32_lane(sz_vid, sz_xy[0]) : zero_u32;
                        const uint32_t req_y = sz_xy.size() >= 2u ? ensure_u32_lane(sz_vid, sz_xy[1]) : zero_u32;
                        uint32_t cx_id = 0u, cy_id = 0u;
                        {
                            Inst& cx = emit_inst(Op::ICmp, ValueType::U32);
                            cx.comp = static_cast<uint8_t>(CmpPred::Lt);
                            cx.flag = true;
                            cx.operands = {req_x, rem_x};
                            cx_id = cx.id;
                        }
                        {
                            Inst& sx = emit_inst(Op::Select, ValueType::U32);
                            sx.operands = {cx_id, req_x, rem_x};
                            sz_x = sx.id;
                        }
                        {
                            Inst& cy = emit_inst(Op::ICmp, ValueType::U32);
                            cy.comp = static_cast<uint8_t>(CmpPred::Lt);
                            cy.flag = true;
                            cy.operands = {req_y, rem_y};
                            cy_id = cy.id;
                        }
                        {
                            Inst& sy = emit_inst(Op::Select, ValueType::U32);
                            sy.operands = {cy_id, req_y, rem_y};
                            sz_y = sy.id;
                        }
                    }
                    // Safety upper bound (64x64) so a malformed/uninitialized slice size can never hang.
                    {
                        const uint32_t max_dim = make_u32_const(64u);
                        uint32_t cx_id = 0u, cy_id = 0u;
                        {
                            Inst& cx = emit_inst(Op::ICmp, ValueType::U32);
                            cx.comp = static_cast<uint8_t>(CmpPred::Lt);
                            cx.flag = true;
                            cx.operands = {sz_x, max_dim};
                            cx_id = cx.id;
                        }
                        {
                            Inst& sx = emit_inst(Op::Select, ValueType::U32);
                            sx.operands = {cx_id, sz_x, max_dim};
                            sz_x = sx.id;
                        }
                        {
                            Inst& cy = emit_inst(Op::ICmp, ValueType::U32);
                            cy.comp = static_cast<uint8_t>(CmpPred::Lt);
                            cy.flag = true;
                            cy.operands = {sz_y, max_dim};
                            cy_id = cy.id;
                        }
                        {
                            Inst& sy = emit_inst(Op::Select, ValueType::U32);
                            sy.operands = {cy_id, sz_y, max_dim};
                            sz_y = sy.id;
                        }
                    }
                    const uint32_t one_u32 = make_u32_const(1u);
                    const uint32_t y_vreg = next_id++;
                    const uint32_t x_vreg = next_id++;
                    uint32_t sw_y_init_id = 0u;
                    uint32_t sw_x_init_id = 0u;
                    uint32_t sw_x_step_id = 0u;
                    uint32_t sw_y_step_id = 0u;
                    {
                        Inst& iy = emit_inst(Op::Mov, ValueType::U32);
                        iy.aux_id = y_vreg;
                        iy.operands = {zero_u32};
                        sw_y_init_id = iy.id;
                    }
                    const uint32_t y_hdr = next_tramp_label++;
                    const uint32_t y_body = next_tramp_label++;
                    const uint32_t x_hdr = next_tramp_label++;
                    const uint32_t x_body = next_tramp_label++;
                    const uint32_t x_done = next_tramp_label++;
                    const uint32_t y_done = next_tramp_label++;
                    {
                        Inst& b = emit_inst(Op::Branch, ValueType::Void);
                        b.aux_id = y_hdr;
                    }
                    {
                        Inst& l = emit_inst(Op::Label, ValueType::Void);
                        l.aux_id = y_hdr;
                    }
                    uint32_t y_lt = 0u;
                    {
                        Inst& cm = emit_inst(Op::ICmp, ValueType::U32);
                        cm.comp = static_cast<uint8_t>(CmpPred::Lt);
                        cm.flag = true;
                        cm.operands = {y_vreg, sz_y};
                        y_lt = cm.id;
                    }
                    {
                        Inst& cbr = emit_inst(Op::CondBranch, ValueType::Void);
                        cbr.operands = {y_lt};
                        cbr.param_index = y_body;
                        cbr.aux_id = y_done;
                    }
                    {
                        Inst& l = emit_inst(Op::Label, ValueType::Void);
                        l.aux_id = y_body;
                    }
                    uint32_t src_y = 0u, dst_y = 0u;
                    {
                        Inst& sy = emit_inst(Op::IAdd, ValueType::U32);
                        sy.operands = {ib_base_y, y_vreg};
                        src_y = sy.id;
                        Inst& dy = emit_inst(Op::IAdd, ValueType::U32);
                        dy.operands = {tex_y, y_vreg};
                        dst_y = dy.id;
                    }
                    {
                        Inst& ix = emit_inst(Op::Mov, ValueType::U32);
                        ix.aux_id = x_vreg;
                        ix.operands = {zero_u32};
                        sw_x_init_id = ix.id;
                    }
                    {
                        Inst& b = emit_inst(Op::Branch, ValueType::Void);
                        b.aux_id = x_hdr;
                    }
                    {
                        Inst& l = emit_inst(Op::Label, ValueType::Void);
                        l.aux_id = x_hdr;
                    }
                    uint32_t x_lt = 0u;
                    {
                        Inst& cm = emit_inst(Op::ICmp, ValueType::U32);
                        cm.comp = static_cast<uint8_t>(CmpPred::Lt);
                        cm.flag = true;
                        cm.operands = {x_vreg, sz_x};
                        x_lt = cm.id;
                    }
                    {
                        Inst& cbr = emit_inst(Op::CondBranch, ValueType::Void);
                        cbr.operands = {x_lt};
                        cbr.param_index = x_body;
                        cbr.aux_id = x_done;
                    }
                    {
                        Inst& l = emit_inst(Op::Label, ValueType::Void);
                        l.aux_id = x_body;
                    }
                    uint32_t src_x = 0u, dst_x = 0u;
                    {
                        Inst& sx = emit_inst(Op::IAdd, ValueType::U32);
                        sx.operands = {ib_base_x, x_vreg};
                        src_x = sx.id;
                        Inst& dx = emit_inst(Op::IAdd, ValueType::U32);
                        dx.operands = {tex_x, x_vreg};
                        dst_x = dx.id;
                    }
                    std::vector<uint32_t> vals;
                    vals.reserve(nch);
                    for (uint32_t c = 0u; c < nch; ++c) {
                        Inst& rd = emit_inst(Op::ImageblockRead, vst);
                        rd.offset_bytes = base_off + static_cast<int32_t>(c * elem_b);
                        rd.operands.push_back(src_x);
                        rd.operands.push_back(src_y);
                        if (ib_sample_id != 0u) rd.operands.push_back(ib_sample_id);
                        vals.push_back(rd.id);
                    }
                    out_fn->imageblock_bytes_per_sample = std::max<uint32_t>(
                        out_fn->imageblock_bytes_per_sample,
                        static_cast<uint32_t>(std::max<int32_t>(0, base_off)) + nch * elem_b);
                    {
                        Inst& st_ins = emit_inst(Op::ImageStoreEx, vst);
                        st_ins.slot = static_cast<uint8_t>(tex_slot);
                        st_ins.subop = 2u;
                        st_ins.tex_flags = static_cast<uint8_t>(
                            (is_arr ? kTexFlagArray : 0u) | (mip_id != 0u ? kTexFlagLod : 0u));
                        st_ins.operands.push_back(dst_x);
                        st_ins.operands.push_back(dst_y);
                        if (is_arr) st_ins.operands.push_back(slice_id);
                        for (uint32_t v : vals) st_ins.operands.push_back(v);
                        if (mip_id != 0u) st_ins.operands.push_back(mip_id);
                    }
                    uint32_t x_nxt = 0u;
                    {
                        Inst& ax = emit_inst(Op::IAdd, ValueType::U32);
                        ax.operands = {x_vreg, one_u32};
                        x_nxt = ax.id;
                        sw_x_step_id = ax.id;
                    }
                    {
                        Inst& ux = emit_inst(Op::Mov, ValueType::U32);
                        ux.aux_id = x_vreg;
                        ux.operands = {x_nxt};
                    }
                    {
                        Inst& b = emit_inst(Op::Branch, ValueType::Void);
                        b.aux_id = x_hdr;
                    }
                    {
                        Inst& l = emit_inst(Op::Label, ValueType::Void);
                        l.aux_id = x_done;
                    }
                    uint32_t y_nxt = 0u;
                    {
                        Inst& ay = emit_inst(Op::IAdd, ValueType::U32);
                        ay.operands = {y_vreg, one_u32};
                        y_nxt = ay.id;
                        sw_y_step_id = ay.id;
                    }
                    {
                        Inst& uy = emit_inst(Op::Mov, ValueType::U32);
                        uy.aux_id = y_vreg;
                        uy.operands = {y_nxt};
                    }
                    {
                        Inst& b = emit_inst(Op::Branch, ValueType::Void);
                        b.aux_id = y_hdr;
                    }
                    {
                        Inst& l = emit_inst(Op::Label, ValueType::Void);
                        l.aux_id = y_done;
                    }
                    slice_write_loops.push_back(SliceWriteLoopMeta{
                        sw_y_init_id, sw_x_init_id, sw_x_step_id, sw_y_step_id, y_done,
                        tex_slot, is_arr, vst, nch, elem_b, base_off, ib_sample_id,
                        ib_base_x, ib_base_y, tex_x, tex_y, slice_id, mip_id, sz_x, sz_y,
                        dst_x, dst_y});
                } else if (cname.rfind("air.get_imageblock_width", 0) == 0 ||
                           cname.rfind("air.get_imageblock_height", 0) == 0) {
                    out_fn->uses_imageblock = true;
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    Inst& sv = emit_inst(Op::SysValue, is_half_type(st) ? ValueType::U16 : ValueType::U32);
                    sv.sysval = (cname.rfind("air.get_imageblock_width", 0) == 0)
                                    ? SysValueKind::ImageblockWidth
                                    : SysValueKind::ImageblockHeight;
                    val_lanes[bi.val_id] = {sv.id};
                } else if (cname.rfind("air.get_imageblock_num_colors", 0) == 0) {
                    out_fn->uses_imageblock = true;
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    Inst& c = emit_inst(Op::ConstU32, is_half_type(st) ? ValueType::U16 : ValueType::U32);
                    c.imm_bits = 1u;
                    val_lanes[bi.val_id] = {c.id};
                } else if (cname.rfind("air.get_color_coverage_mask", 0) == 0) {
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    Inst& sv = emit_inst(Op::SysValue, is_half_type(st) ? ValueType::U16 : ValueType::U32);
                    sv.sysval = SysValueKind::SampleMask;
                    val_lanes[bi.val_id] = {sv.id};
                } else if (cname.rfind("air.store.explicit_imageblock", 0) == 0 ||
                           cname.rfind("air.write_imageblock", 0) == 0) {
                    out_fn->uses_imageblock = true;
                    std::vector<uint32_t> val_l = (bi.ops.size() >= 2u) ? get_lanes(static_cast<uint32_t>(bi.ops[1])) : std::vector<uint32_t>{};
                    std::vector<uint32_t> xy_l = (bi.ops.size() >= 4u) ? get_lanes(static_cast<uint32_t>(bi.ops[3])) : std::vector<uint32_t>{};
                    ValueType vst = ValueType::F32;
                    if (cname.find("f16") != std::string::npos) vst = ValueType::F16;
                    else if (cname.find("i16") != std::string::npos) vst = ValueType::U16;
                    const uint32_t elem_bytes = is_half_type(vst) ? 2u : 4u;
                    for (size_t k = 0u; k < val_l.size(); ++k) {
                        Inst& w = emit_inst(Op::ImageblockWrite, vst);
                        w.offset_bytes = static_cast<int32_t>(k * elem_bytes);
                        w.operands.push_back(val_l[k]);
                        if (xy_l.size() >= 2u) {
                            w.operands.push_back(xy_l[0]);
                            w.operands.push_back(xy_l[1]);
                        }
                    }
                    out_fn->imageblock_bytes_per_sample = std::max<uint32_t>(
                        out_fn->imageblock_bytes_per_sample, static_cast<uint32_t>(val_l.size()) * elem_bytes);
                } else if (cname == "air.simd_is_helper_thread" || cname == "air.quad_is_helper_thread") {
                    if (cname == "air.simd_is_helper_thread") out_fn->uses_simd_ops = true;
                    else out_fn->uses_quad_ops = true;
                    Inst& sv = emit_inst(Op::SysValue, ValueType::U32);
                    sv.sysval = SysValueKind::HelperThread;
                    val_lanes[bi.val_id] = {sv.id};
                } else if (cname.rfind("air.quad_", 0) == 0) {
                    out_fn->uses_quad_ops = true;
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    const uint32_t out_lanes = std::max(1u, local_mod.flat_lanes(bi.type_id));
                    QuadSubOp qop = QuadSubOp::Broadcast;
                    uint32_t nargs = 1u;
                    if (cname.rfind("air.quad_broadcast_first", 0) == 0) { qop = QuadSubOp::BroadcastFirst; nargs = 1u; }
                    else if (cname.rfind("air.quad_broadcast", 0) == 0) { qop = QuadSubOp::Broadcast; nargs = 2u; }
                    else if (cname.rfind("air.quad_shuffle_and_fill_up", 0) == 0) { qop = QuadSubOp::ShuffleFillUp; nargs = 3u; }
                    else if (cname.rfind("air.quad_shuffle_and_fill_down", 0) == 0) { qop = QuadSubOp::ShuffleFillDown; nargs = 3u; }
                    else if (cname.rfind("air.quad_shuffle_rotate_up", 0) == 0) { qop = QuadSubOp::ShuffleRotateUp; nargs = 2u; }
                    else if (cname.rfind("air.quad_shuffle_rotate_down", 0) == 0) { qop = QuadSubOp::ShuffleRotateDown; nargs = 2u; }
                    else if (cname.rfind("air.quad_shuffle_xor", 0) == 0) { qop = QuadSubOp::ShuffleXor; nargs = 2u; }
                    else if (cname.rfind("air.quad_shuffle_up", 0) == 0) { qop = QuadSubOp::ShuffleUp; nargs = 2u; }
                    else if (cname.rfind("air.quad_shuffle_down", 0) == 0) { qop = QuadSubOp::ShuffleDown; nargs = 2u; }
                    else if (cname.rfind("air.quad_shuffle", 0) == 0) { qop = QuadSubOp::Shuffle; nargs = 2u; }
                    else if (cname.rfind("air.quad_prefix_exclusive_sum", 0) == 0) { qop = QuadSubOp::PrefixExclSum; nargs = 1u; }
                    else if (cname.rfind("air.quad_prefix_inclusive_sum", 0) == 0) { qop = QuadSubOp::PrefixInclSum; nargs = 1u; }
                    else if (cname.rfind("air.quad_prefix_exclusive_product", 0) == 0) { qop = QuadSubOp::PrefixExclProd; nargs = 1u; }
                    else if (cname.rfind("air.quad_prefix_inclusive_product", 0) == 0) { qop = QuadSubOp::PrefixInclProd; nargs = 1u; }
                    else if (cname.rfind("air.quad_sum", 0) == 0) { qop = QuadSubOp::Sum; nargs = 1u; }
                    else if (cname.rfind("air.quad_product", 0) == 0) { qop = QuadSubOp::Product; nargs = 1u; }
                    else if (cname.rfind("air.quad_min", 0) == 0) { qop = QuadSubOp::Min; nargs = 1u; }
                    else if (cname.rfind("air.quad_max", 0) == 0) { qop = QuadSubOp::Max; nargs = 1u; }
                    else if (cname.rfind("air.quad_and", 0) == 0) { qop = QuadSubOp::BitAnd; nargs = 1u; }
                    else if (cname.rfind("air.quad_or", 0) == 0) { qop = QuadSubOp::BitOr; nargs = 1u; }
                    else if (cname.rfind("air.quad_xor", 0) == 0) { qop = QuadSubOp::BitXor; nargs = 1u; }
                    else if (cname.rfind("air.quad_all", 0) == 0) { qop = QuadSubOp::All; nargs = 1u; }
                    else if (cname.rfind("air.quad_any", 0) == 0) { qop = QuadSubOp::Any; nargs = 1u; }
                    else if (cname.rfind("air.quad_ballot", 0) == 0) { qop = QuadSubOp::Ballot; nargs = 1u; }
                    else if (cname.rfind("air.quad_is_first", 0) == 0) { qop = QuadSubOp::IsFirst; nargs = 0u; }
                    else if (cname.rfind("air.quad_active_threads_mask", 0) == 0) { qop = QuadSubOp::ActiveMask; nargs = 0u; }
                    const bool is_signed_int = !is_float_type(st) && (cname.find(".s.") != std::string::npos);
                    if (nargs == 0u) {
                        Inst& qi = emit_inst(Op::QuadOp, st == ValueType::Void ? ValueType::U32 : st);
                        qi.subop = static_cast<uint8_t>(qop);
                        val_lanes[bi.val_id] = {qi.id};
                    } else {
                        auto v0 = (bi.ops.size() > 1u) ? get_lanes(static_cast<uint32_t>(bi.ops[1])) : std::vector<uint32_t>{};
                        auto v1 = (bi.ops.size() > 2u) ? get_lanes(static_cast<uint32_t>(bi.ops[2])) : std::vector<uint32_t>{};
                        auto v2 = (bi.ops.size() > 3u) ? get_lanes(static_cast<uint32_t>(bi.ops[3])) : std::vector<uint32_t>{};
                        const uint32_t nlanes = std::max<uint32_t>(out_lanes, static_cast<uint32_t>(v0.size()));
                        std::vector<uint32_t> res(out_lanes);
                        for (uint32_t k = 0u; k < out_lanes; ++k) {
                            const uint32_t xk = (k < v0.size()) ? v0[k] : zero_const(st);
                            Inst& qi = emit_inst(Op::QuadOp, st == ValueType::Void ? ValueType::U32 : st);
                            qi.subop = static_cast<uint8_t>(qop);
                            qi.flag = is_signed_int;
                            qi.operands.push_back(xk);
                            if (nargs == 2u) {
                                qi.operands.push_back(!v1.empty() ? v1[0] : zero_const(ValueType::U32));
                            } else if (nargs == 3u) {
                                const uint32_t fk = (k < v1.size()) ? v1[k] : (!v1.empty() ? v1.back() : zero_const(st));
                                qi.operands.push_back(fk);
                                qi.operands.push_back(!v2.empty() ? v2[0] : zero_const(ValueType::U32));
                            }
                            res[k] = qi.id;
                        }
                        (void)nlanes;
                        val_lanes[bi.val_id] = std::move(res);
                    }
                } else if (cname == "air.simdgroup.barrier" ||
                           cname.rfind("air.simdgroup.barrier.", 0) == 0) {
                    out_fn->uses_simd_ops = true;
                    Inst& si = emit_inst(Op::SimdOp, ValueType::Void);
                    si.subop = static_cast<uint8_t>(SimdSubOp::Barrier);
                } else if (cname.rfind("air.simd_", 0) == 0) {
                    out_fn->uses_simd_ops = true;
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    const uint32_t out_lanes = std::max(1u, local_mod.flat_lanes(bi.type_id));
                    SimdSubOp sop = SimdSubOp::Broadcast;
                    uint32_t nargs = 1u;
                    if (cname.rfind("air.simd_broadcast_first", 0) == 0) { sop = SimdSubOp::BroadcastFirst; nargs = 1u; }
                    else if (cname.rfind("air.simd_broadcast", 0) == 0) { sop = SimdSubOp::Broadcast; nargs = 2u; }
                    else if (cname.rfind("air.simd_shuffle_and_fill_up", 0) == 0) { sop = SimdSubOp::ShuffleFillUp; nargs = 3u; }
                    else if (cname.rfind("air.simd_shuffle_and_fill_down", 0) == 0) { sop = SimdSubOp::ShuffleFillDown; nargs = 3u; }
                    else if (cname.rfind("air.simd_shuffle_rotate_up", 0) == 0) { sop = SimdSubOp::ShuffleRotateUp; nargs = 2u; }
                    else if (cname.rfind("air.simd_shuffle_rotate_down", 0) == 0) { sop = SimdSubOp::ShuffleRotateDown; nargs = 2u; }
                    else if (cname.rfind("air.simd_shuffle_xor", 0) == 0) { sop = SimdSubOp::ShuffleXor; nargs = 2u; }
                    else if (cname.rfind("air.simd_shuffle_up", 0) == 0) { sop = SimdSubOp::ShuffleUp; nargs = 2u; }
                    else if (cname.rfind("air.simd_shuffle_down", 0) == 0) { sop = SimdSubOp::ShuffleDown; nargs = 2u; }
                    else if (cname.rfind("air.simd_shuffle", 0) == 0) { sop = SimdSubOp::Shuffle; nargs = 2u; }
                    else if (cname.rfind("air.simd_prefix_exclusive_sum", 0) == 0) { sop = SimdSubOp::PrefixExclSum; nargs = 1u; }
                    else if (cname.rfind("air.simd_prefix_inclusive_sum", 0) == 0) { sop = SimdSubOp::PrefixInclSum; nargs = 1u; }
                    else if (cname.rfind("air.simd_prefix_exclusive_product", 0) == 0) { sop = SimdSubOp::PrefixExclProd; nargs = 1u; }
                    else if (cname.rfind("air.simd_prefix_inclusive_product", 0) == 0) { sop = SimdSubOp::PrefixInclProd; nargs = 1u; }
                    else if (cname.rfind("air.simd_sum", 0) == 0) { sop = SimdSubOp::Sum; nargs = 1u; }
                    else if (cname.rfind("air.simd_product", 0) == 0) { sop = SimdSubOp::Product; nargs = 1u; }
                    else if (cname.rfind("air.simd_min", 0) == 0) { sop = SimdSubOp::Min; nargs = 1u; }
                    else if (cname.rfind("air.simd_max", 0) == 0) { sop = SimdSubOp::Max; nargs = 1u; }
                    else if (cname.rfind("air.simd_and", 0) == 0) { sop = SimdSubOp::BitAnd; nargs = 1u; }
                    else if (cname.rfind("air.simd_or", 0) == 0) { sop = SimdSubOp::BitOr; nargs = 1u; }
                    else if (cname.rfind("air.simd_xor", 0) == 0) { sop = SimdSubOp::BitXor; nargs = 1u; }
                    else if (cname.rfind("air.simd_all", 0) == 0) { sop = SimdSubOp::All; nargs = 1u; }
                    else if (cname.rfind("air.simd_any", 0) == 0) { sop = SimdSubOp::Any; nargs = 1u; }
                    else if (cname.rfind("air.simd_ballot", 0) == 0) { sop = SimdSubOp::Ballot; nargs = 1u; }
                    else if (cname.rfind("air.simd_is_first", 0) == 0) { sop = SimdSubOp::IsFirst; nargs = 0u; }
                    else if (cname.rfind("air.simd_active_threads_mask", 0) == 0) { sop = SimdSubOp::ActiveMask; nargs = 0u; }
                    const bool is_signed_int = !is_float_type(st) && (cname.find(".s.") != std::string::npos);
                    if (nargs == 0u) {
                        Inst& si = emit_inst(Op::SimdOp, st == ValueType::Void ? ValueType::U32 : st);
                        si.subop = static_cast<uint8_t>(sop);
                        val_lanes[bi.val_id] = {si.id};
                    } else {
                        auto v0 = (bi.ops.size() > 1u) ? get_lanes(static_cast<uint32_t>(bi.ops[1])) : std::vector<uint32_t>{};
                        auto v1 = (bi.ops.size() > 2u) ? get_lanes(static_cast<uint32_t>(bi.ops[2])) : std::vector<uint32_t>{};
                        auto v2 = (bi.ops.size() > 3u) ? get_lanes(static_cast<uint32_t>(bi.ops[3])) : std::vector<uint32_t>{};
                        std::vector<uint32_t> res(out_lanes);
                        for (uint32_t k = 0u; k < out_lanes; ++k) {
                            const uint32_t xk = (k < v0.size()) ? v0[k] : zero_const(st);
                            Inst& si = emit_inst(Op::SimdOp, st == ValueType::Void ? ValueType::U32 : st);
                            si.subop = static_cast<uint8_t>(sop);
                            si.flag = is_signed_int;
                            si.operands.push_back(xk);
                            if (nargs == 2u) {
                                si.operands.push_back(!v1.empty() ? v1[0] : zero_const(ValueType::U32));
                            } else if (nargs == 3u) {
                                const uint32_t fk = (k < v1.size()) ? v1[k] : (!v1.empty() ? v1.back() : zero_const(st));
                                si.operands.push_back(fk);
                                si.operands.push_back(!v2.empty() ? v2[0] : zero_const(ValueType::U32));
                            }
                            res[k] = si.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    }
                } else if (cname.rfind("air.get_thread_index_in_simdgroup", 0) == 0 ||
                           cname.rfind("air.get_simdgroup_size", 0) == 0 ||
                           cname.rfind("air.get_simdgroup_index_in_threadgroup", 0) == 0 ||
                           cname.rfind("air.get_simdgroups_per_threadgroup", 0) == 0 ||
                           cname.rfind("air.get_dispatch_simdgroups_per_threadgroup", 0) == 0) {
                    out_fn->uses_simd_ops = true;
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    Inst& sv = emit_inst(Op::SysValue, is_half_type(st) ? ValueType::U16 : ValueType::U32);
                    if (cname.rfind("air.get_thread_index_in_simdgroup", 0) == 0) {
                        sv.sysval = SysValueKind::ThreadIndexInSimdgroup;
                    } else if (cname.rfind("air.get_simdgroup_size", 0) == 0) {
                        sv.sysval = SysValueKind::ThreadsPerSimdgroup;
                    } else if (cname.rfind("air.get_simdgroup_index_in_threadgroup", 0) == 0) {
                        sv.sysval = SysValueKind::SimdgroupIndexInThreadgroup;
                    } else {
                        sv.sysval = SysValueKind::SimdgroupsPerThreadgroup;
                    }
                    val_lanes[bi.val_id] = {sv.id};
                } else if (cname.rfind("air.simdgroup_matrix_8x8_init_diag", 0) == 0) {
                    out_fn->uses_simd_ops = true;
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    const uint32_t out_lanes = std::max(2u, local_mod.flat_lanes(bi.type_id));
                    const auto v0 = (bi.ops.size() >= 2u) ? get_lanes(static_cast<uint32_t>(bi.ops[1])) : std::vector<uint32_t>{};
                    const uint32_t dval = v0.empty() ? zero_const(st) : v0[0];
                    const uint32_t zval = zero_const(st);
                    uint32_t tid = 0u, row = 0u, col0 = 0u, col1 = 0u, eq0 = 0u, eq1 = 0u;
                    {
                        Inst& sv = emit_inst(Op::SysValue, ValueType::U32);
                        sv.sysval = SysValueKind::ThreadIndexInSimdgroup;
                        tid = sv.id;
                    }
                    const uint32_t c2 = make_u32_const(2u);
                    const uint32_t c3 = make_u32_const(3u);
                    const uint32_t c1 = make_u32_const(1u);
                    {
                        Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                        sr.operands = {tid, c2};
                        row = sr.id;
                    }
                    {
                        Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                        an.operands = {tid, c3};
                        const uint32_t t = an.id;
                        Inst& sl = emit_inst(Op::Shl, ValueType::U32);
                        sl.operands = {t, c1};
                        col0 = sl.id;
                    }
                    {
                        Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                        ad.operands = {col0, c1};
                        col1 = ad.id;
                    }
                    {
                        Inst& cm = emit_inst(Op::ICmp, ValueType::U32);
                        cm.comp = static_cast<uint8_t>(CmpPred::Eq);
                        cm.flag = true;
                        cm.operands = {row, col0};
                        eq0 = cm.id;
                    }
                    {
                        Inst& cm = emit_inst(Op::ICmp, ValueType::U32);
                        cm.comp = static_cast<uint8_t>(CmpPred::Eq);
                        cm.flag = true;
                        cm.operands = {row, col1};
                        eq1 = cm.id;
                    }
                    std::vector<uint32_t> res(out_lanes, zval);
                    {
                        Inst& s0 = emit_inst(Op::Select, st);
                        s0.operands = {eq0, dval, zval};
                        res[0] = s0.id;
                    }
                    {
                        Inst& s1 = emit_inst(Op::Select, st);
                        s1.operands = {eq1, dval, zval};
                        res[1] = s1.id;
                    }
                    val_lanes[bi.val_id] = std::move(res);
                } else if (cname.rfind("air.simdgroup_matrix_8x8_load", 0) == 0 && bi.ops.size() >= 3u) {
                    out_fn->uses_simd_ops = true;
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    const uint32_t out_lanes = std::max(2u, local_mod.flat_lanes(bi.type_id));
                    const bool is_local = (cname.find(".p3") != std::string::npos) ||
                                          is_addrspace3_ptr(static_cast<uint32_t>(bi.ops[1]));
                    const auto ptr_l = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                    const auto str_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                    const uint32_t base_ptr =
                        ptr_l.empty() ? zero_const(is_local ? ValueType::U32 : ValueType::Ptr64) : ptr_l[0];
                    const uint32_t stride_el = str_l.empty() ? make_u32_const(8u) : str_l[0];
                    const uint32_t elem_b = is_half_type(st) ? 2u : 4u;
                    uint32_t tid = 0u, row = 0u, col0 = 0u, byte_off0 = 0u, byte_off1 = 0u;
                    {
                        Inst& sv = emit_inst(Op::SysValue, ValueType::U32);
                        sv.sysval = SysValueKind::ThreadIndexInSimdgroup;
                        tid = sv.id;
                    }
                    const uint32_t c2 = make_u32_const(2u);
                    const uint32_t c3 = make_u32_const(3u);
                    const uint32_t c1 = make_u32_const(1u);
                    const uint32_t eb_c = make_u32_const(elem_b);
                    {
                        Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                        sr.operands = {tid, c2};
                        row = sr.id;
                    }
                    {
                        Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                        an.operands = {tid, c3};
                        const uint32_t t = an.id;
                        Inst& sl = emit_inst(Op::Shl, ValueType::U32);
                        sl.operands = {t, c1};
                        col0 = sl.id;
                    }
                    {
                        Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                        ml.operands = {row, stride_el};
                        const uint32_t ro = ml.id;
                        Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                        ad.operands = {ro, col0};
                        const uint32_t eo = ad.id;
                        Inst& bm = emit_inst(Op::IMul, ValueType::U32);
                        bm.operands = {eo, eb_c};
                        byte_off0 = bm.id;
                        Inst& b1 = emit_inst(Op::IAdd, ValueType::U32);
                        b1.operands = {byte_off0, eb_c};
                        byte_off1 = b1.id;
                    }
                    const uint32_t zval = zero_const(st);
                    std::vector<uint32_t> res(out_lanes, zval);
                    for (uint32_t e = 0u; e < 2u; ++e) {
                        const uint32_t boff = (e == 0u) ? byte_off0 : byte_off1;
                        if (is_local) {
                            Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                            ad.operands = {base_ptr, boff};
                            const uint32_t la = ad.id;
                            Inst& ld = emit_inst(Op::LoadLocal, st);
                            ld.operands = {la};
                            res[e] = ld.id;
                        } else {
                            Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                            pa.operands = {base_ptr, boff};
                            const uint32_t ga = pa.id;
                            Inst& ld = emit_inst(Op::LoadGlobal, st);
                            ld.operands = {ga};
                            res[e] = ld.id;
                        }
                    }
                    val_lanes[bi.val_id] = std::move(res);
                } else if (cname.rfind("air.simdgroup_matrix_8x8_store", 0) == 0 && bi.ops.size() >= 4u) {
                    out_fn->uses_simd_ops = true;
                    const auto mat_l = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                    const bool is_local = (cname.find(".p3") != std::string::npos) ||
                                          is_addrspace3_ptr(static_cast<uint32_t>(bi.ops[2]));
                    const auto ptr_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                    const auto str_l = get_lanes(static_cast<uint32_t>(bi.ops[3]));
                    const uint32_t mat_ty = (static_cast<uint32_t>(bi.ops[1]) < values.size())
                                                ? values[static_cast<uint32_t>(bi.ops[1])].type_id
                                                : 0u;
                    const ValueType mst = local_mod.scalar_snap_type(mat_ty);
                    const uint32_t elem_b = is_half_type(mst) ? 2u : 4u;
                    const uint32_t base_ptr =
                        ptr_l.empty() ? zero_const(is_local ? ValueType::U32 : ValueType::Ptr64) : ptr_l[0];
                    const uint32_t stride_el = str_l.empty() ? make_u32_const(8u) : str_l[0];
                    uint32_t tid = 0u, row = 0u, col0 = 0u, byte_off0 = 0u, byte_off1 = 0u;
                    {
                        Inst& sv = emit_inst(Op::SysValue, ValueType::U32);
                        sv.sysval = SysValueKind::ThreadIndexInSimdgroup;
                        tid = sv.id;
                    }
                    const uint32_t c2 = make_u32_const(2u);
                    const uint32_t c3 = make_u32_const(3u);
                    const uint32_t c1 = make_u32_const(1u);
                    const uint32_t eb_c = make_u32_const(elem_b);
                    {
                        Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                        sr.operands = {tid, c2};
                        row = sr.id;
                    }
                    {
                        Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                        an.operands = {tid, c3};
                        const uint32_t t = an.id;
                        Inst& sl = emit_inst(Op::Shl, ValueType::U32);
                        sl.operands = {t, c1};
                        col0 = sl.id;
                    }
                    {
                        Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                        ml.operands = {row, stride_el};
                        const uint32_t ro = ml.id;
                        Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                        ad.operands = {ro, col0};
                        const uint32_t eo = ad.id;
                        Inst& bm = emit_inst(Op::IMul, ValueType::U32);
                        bm.operands = {eo, eb_c};
                        byte_off0 = bm.id;
                        Inst& b1 = emit_inst(Op::IAdd, ValueType::U32);
                        b1.operands = {byte_off0, eb_c};
                        byte_off1 = b1.id;
                    }
                    for (uint32_t e = 0u; e < 2u; ++e) {
                        const uint32_t val_e = (e < mat_l.size()) ? mat_l[e] : zero_const(mst);
                        const uint32_t boff = (e == 0u) ? byte_off0 : byte_off1;
                        if (is_local) {
                            Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                            ad.operands = {base_ptr, boff};
                            const uint32_t la = ad.id;
                            Inst& st_i = emit_inst(Op::StoreLocal, ValueType::Void);
                            st_i.operands = {la, val_e};
                        } else {
                            Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                            pa.operands = {base_ptr, boff};
                            const uint32_t ga = pa.id;
                            Inst& st_i = emit_inst(Op::StoreGlobal, ValueType::Void);
                            st_i.operands = {ga, val_e};
                        }
                    }
                } else if (cname.rfind("air.simdgroup_matrix_", 0) == 0 &&
                           cname.find("multiply_accumulate") != std::string::npos &&
                           bi.ops.size() >= 4u) {
                    // Lower `simdgroup_matrix_8x8_multiply_accumulate` (2 owned elems/lane across 32-lane simdgroup)
                    // and `16x16x16` / `8x16x16` / `16x8x16` variants via `SimdOp::Shuffle` + `FMad`/`IMul`.
                    out_fn->uses_simd_ops = true;
                    const ValueType dst_st = local_mod.scalar_snap_type(bi.type_id);
                    const uint32_t out_lanes = std::max(2u, local_mod.flat_lanes(bi.type_id));
                    const auto a_l = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                    const auto b_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                    const auto c_l = get_lanes(static_cast<uint32_t>(bi.ops[3]));
                    const uint32_t a_ty = (static_cast<uint32_t>(bi.ops[1]) < values.size()) ? values[static_cast<uint32_t>(bi.ops[1])].type_id : 0u;
                    const uint32_t b_ty = (static_cast<uint32_t>(bi.ops[2]) < values.size()) ? values[static_cast<uint32_t>(bi.ops[2])].type_id : 0u;
                    const ValueType a_st = local_mod.scalar_snap_type(a_ty);
                    const ValueType b_st = local_mod.scalar_snap_type(b_ty);
                    const bool a_bf16 = is_bfloat_type(a_ty);
                    const bool b_bf16 = is_bfloat_type(b_ty);
                    auto to_acc_type = [&](uint32_t vid, ValueType src_ty, bool src_bf) -> uint32_t {
                        if (src_bf && is_float_type(dst_st)) {
                            uint32_t f32 = emit_bf16_to_f32(vid, src_ty);
                            if (dst_st == ValueType::F16) {
                                Inst& tr = emit_inst(Op::FPTrunc, ValueType::F16);
                                tr.operands = {f32};
                                return tr.id;
                            }
                            return f32;
                        }
                        if (src_ty == dst_st) return vid;
                        if (dst_st == ValueType::F32 && src_ty == ValueType::F16) {
                            Inst& ex = emit_inst(Op::FPExt, ValueType::F32);
                            ex.operands = {vid};
                            return ex.id;
                        }
                        if (dst_st == ValueType::F16 && src_ty == ValueType::F32) {
                            Inst& tr = emit_inst(Op::FPTrunc, ValueType::F16);
                            tr.operands = {vid};
                            return tr.id;
                        }
                        if (is_float_type(dst_st) && !is_float_type(src_ty)) {
                            Inst& cv = emit_inst(Op::SIToFP, dst_st);
                            cv.operands = {vid};
                            return cv.id;
                        }
                        if (!is_float_type(dst_st) && is_half_type(src_ty) && !is_half_type(dst_st)) {
                            Inst& se = emit_inst(Op::SExt, dst_st);
                            se.operands = {vid};
                            return se.id;
                        }
                        return vid;
                    };
                    const uint32_t zval = zero_const(dst_st);
                    std::vector<uint32_t> res(out_lanes, zval);
                    uint32_t tid = 0u;
                    {
                        Inst& sv = emit_inst(Op::SysValue, ValueType::U32);
                        sv.sysval = SysValueKind::ThreadIndexInSimdgroup;
                        tid = sv.id;
                    }
                    if (cname.find("_8x8_") != std::string::npos) {
                        const uint32_t c_rowmask = make_u32_const(0x1cu); // (tid & ~3) = row * 4
                        const uint32_t c_colmask = make_u32_const(3u);
                        uint32_t row_base = 0u, col_pair = 0u;
                        {
                            Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                            an.operands = {tid, c_rowmask};
                            row_base = an.id;
                        }
                        {
                            Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                            an.operands = {tid, c_colmask};
                            col_pair = an.id;
                        }
                        const uint32_t a0 = a_l.size() > 0u ? to_acc_type(a_l[0], a_st, a_bf16) : zval;
                        const uint32_t a1 = a_l.size() > 1u ? to_acc_type(a_l[1], a_st, a_bf16) : zval;
                        const uint32_t b0 = b_l.size() > 0u ? to_acc_type(b_l[0], b_st, b_bf16) : zval;
                        const uint32_t b1 = b_l.size() > 1u ? to_acc_type(b_l[1], b_st, b_bf16) : zval;
                        uint32_t acc0 = c_l.size() > 0u ? c_l[0] : zval;
                        uint32_t acc1 = c_l.size() > 1u ? c_l[1] : zval;
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            const uint32_t kh_c = make_u32_const(k >> 1u);
                            const uint32_t kr_c = make_u32_const(k << 2u);
                            uint32_t a_lane = 0u, b_lane = 0u, a_ik = 0u, b_kj0 = 0u, b_kj1 = 0u;
                            {
                                Inst& ad = emit_inst(Op::BitOr, ValueType::U32);
                                ad.operands = {row_base, kh_c};
                                a_lane = ad.id;
                            }
                            {
                                Inst& ad = emit_inst(Op::BitOr, ValueType::U32);
                                ad.operands = {kr_c, col_pair};
                                b_lane = ad.id;
                            }
                            {
                                Inst& sh = emit_inst(Op::SimdOp, dst_st);
                                sh.subop = static_cast<uint8_t>(SimdSubOp::Shuffle);
                                sh.operands = {(k & 1u) ? a1 : a0, a_lane};
                                a_ik = sh.id;
                            }
                            {
                                Inst& sh = emit_inst(Op::SimdOp, dst_st);
                                sh.subop = static_cast<uint8_t>(SimdSubOp::Shuffle);
                                sh.operands = {b0, b_lane};
                                b_kj0 = sh.id;
                            }
                            {
                                Inst& sh = emit_inst(Op::SimdOp, dst_st);
                                sh.subop = static_cast<uint8_t>(SimdSubOp::Shuffle);
                                sh.operands = {b1, b_lane};
                                b_kj1 = sh.id;
                            }
                            {
                                Inst& fm = emit_inst(Op::FMad, dst_st);
                                fm.operands = {a_ik, b_kj0, acc0};
                                acc0 = fm.id;
                            }
                            {
                                Inst& fm = emit_inst(Op::FMad, dst_st);
                                fm.operands = {a_ik, b_kj1, acc1};
                                acc1 = fm.id;
                            }
                        }
                        res[0] = acc0;
                        res[1] = acc1;
                    } else {
                        // 16x16x16 / 8x16x16 / 16x8x16 cooperative tile MAC across per-thread register slices.
                        const uint32_t nactive = std::min<uint32_t>(out_lanes, 8u);
                        const bool is_int_acc = !is_float_type(dst_st);
                        for (uint32_t l = 0u; l < nactive; ++l) {
                            uint32_t acc = (l < c_l.size()) ? c_l[l] : zval;
                            const uint32_t av = (l < a_l.size()) ? to_acc_type(a_l[l], a_st, a_bf16) : zval;
                            const uint32_t bv = (l < b_l.size()) ? to_acc_type(b_l[l], b_st, b_bf16) : zval;
                            for (uint32_t k = 0u; k < 4u; ++k) {
                                const uint32_t kc = make_u32_const(k);
                                uint32_t as = 0u, bs = 0u;
                                {
                                    Inst& sh = emit_inst(Op::SimdOp, dst_st);
                                    sh.subop = static_cast<uint8_t>(SimdSubOp::ShuffleXor);
                                    sh.operands = {av, kc};
                                    as = sh.id;
                                }
                                {
                                    Inst& sh = emit_inst(Op::SimdOp, dst_st);
                                    sh.subop = static_cast<uint8_t>(SimdSubOp::ShuffleXor);
                                    sh.operands = {bv, kc};
                                    bs = sh.id;
                                }
                                if (is_int_acc) {
                                    Inst& ml = emit_inst(Op::IMul, dst_st);
                                    ml.operands = {as, bs};
                                    const uint32_t p = ml.id;
                                    Inst& ad = emit_inst(Op::IAdd, dst_st);
                                    ad.operands = {acc, p};
                                    acc = ad.id;
                                } else {
                                    Inst& fm = emit_inst(Op::FMad, dst_st);
                                    fm.operands = {as, bs, acc};
                                    acc = fm.id;
                                }
                            }
                            res[l] = acc;
                        }
                    }
                    val_lanes[bi.val_id] = std::move(res);
                } else if (cname.rfind("air.simdgroup_async_copy_2d", 0) == 0 && bi.ops.size() >= 11u) {
                    // Synchronous cooperative copy across the 32-lane simdgroup + SimdOp::Barrier.
                    out_fn->uses_simd_ops = true;
                    const uint32_t dst_vid = static_cast<uint32_t>(bi.ops[3]);
                    const uint32_t src_vid = static_cast<uint32_t>(bi.ops[7]);
                    const bool dst_local = is_addrspace3_ptr(dst_vid);
                    const bool src_local = is_addrspace3_ptr(src_vid);
                    const auto dst_l = get_lanes(dst_vid);
                    const auto src_l = get_lanes(src_vid);
                    const auto tile_l = get_lanes(static_cast<uint32_t>(bi.ops[10]));
                    if (!dst_l.empty() && !src_l.empty()) {
                        uint32_t tid = 0u;
                        {
                            Inst& sv = emit_inst(Op::SysValue, ValueType::U32);
                            sv.sysval = SysValueKind::ThreadIndexInSimdgroup;
                            tid = sv.id;
                        }
                        const uint32_t c4 = make_u32_const(4u);
                        uint32_t boff = 0u;
                        {
                            Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                            ml.operands = {tid, c4};
                            boff = ml.id;
                        }
                        uint32_t ld_val = 0u;
                        if (src_local) {
                            Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                            ad.operands = {src_l[0], boff};
                            const uint32_t sa = ad.id;
                            Inst& ld = emit_inst(Op::LoadLocal, ValueType::U32);
                            ld.operands = {sa};
                            ld_val = ld.id;
                        } else {
                            Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                            pa.operands = {src_l[0], boff};
                            const uint32_t sa = pa.id;
                            Inst& ld = emit_inst(Op::LoadGlobal, ValueType::U32);
                            ld.operands = {sa};
                            ld_val = ld.id;
                        }
                        if (dst_local) {
                            Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                            ad.operands = {dst_l[0], boff};
                            const uint32_t da = ad.id;
                            Inst& st_i = emit_inst(Op::StoreLocal, ValueType::Void);
                            st_i.operands = {da, ld_val};
                        } else {
                            Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                            pa.operands = {dst_l[0], boff};
                            const uint32_t da = pa.id;
                            Inst& st_i = emit_inst(Op::StoreGlobal, ValueType::Void);
                            st_i.operands = {da, ld_val};
                        }
                        (void)tile_l;
                    }
                    {
                        Inst& bar = emit_inst(Op::SimdOp, ValueType::Void);
                        bar.subop = static_cast<uint8_t>(SimdSubOp::Barrier);
                    }
                    val_lanes[bi.val_id] = {zero_const(ValueType::Ptr64)};
                } else if (cname == "air.wait_simdgroup_events") {
                    out_fn->uses_simd_ops = true;
                    {
                        Inst& mf = emit_inst(Op::MemFence, ValueType::Void);
                        mf.subop = 1u;
                    }
                    Inst& bar = emit_inst(Op::SimdOp, ValueType::Void);
                    bar.subop = static_cast<uint8_t>(SimdSubOp::Barrier);
                } else if (cname.rfind("air.interpolate_", 0) == 0 && bi.ops.size() >= 2u) {
                    const uint32_t interp_vid = static_cast<uint32_t>(bi.ops[1]);
                    const uint32_t vslot =
                        interpolant_slot_of.count(interp_vid) ? interpolant_slot_of[interp_vid] : 0u;
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    const uint32_t out_lanes = std::max(1u, local_mod.flat_lanes(bi.type_id));
                    const bool is_nopersp = (cname.find("no_perspective") != std::string::npos);
                    InterpMode imode = is_nopersp ? InterpMode::LinearCenter : InterpMode::PerspCenter;
                    std::vector<uint32_t> extra_ops;
                    if (cname.find("centroid") != std::string::npos) {
                        imode = is_nopersp ? InterpMode::LinearCentroid : InterpMode::PerspCentroid;
                    } else if (cname.find("sample") != std::string::npos) {
                        imode = is_nopersp ? InterpMode::LinearSample : InterpMode::PerspSample;
                        out_fn->uses_sample_freq = true;
                        if (bi.ops.size() >= 3u) {
                            const auto sl = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                            extra_ops.push_back(sl.empty() ? zero_const(ValueType::U32) : sl[0]);
                        }
                    } else if (cname.find("at_offset") != std::string::npos) {
                        imode = is_nopersp ? InterpMode::LinearAtOffset : InterpMode::PerspAtOffset;
                        if (bi.ops.size() >= 3u) {
                            auto ol = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                            while (ol.size() < 2u) ol.push_back(zero_const(ValueType::F32));
                            extra_ops.push_back(ol[0]);
                            extra_ops.push_back(ol[1]);
                        }
                    }
                    std::vector<uint32_t> res(out_lanes);
                    for (uint32_t k = 0u; k < out_lanes; ++k) {
                        Inst& iv = emit_inst(Op::InterpVarying, is_float_type(st) ? st : ValueType::F32);
                        iv.slot = static_cast<uint8_t>(vslot + (k >> 2u));
                        iv.comp = static_cast<uint8_t>(k & 3u);
                        iv.interp_mode = static_cast<uint8_t>(imode);
                        iv.noperspective = is_nopersp;
                        iv.operands = extra_ops;
                        res[k] = iv.id;
                    }
                    val_lanes[bi.val_id] = std::move(res);
                } else if ((cname.rfind("air.store.device_coherent", 0) == 0 ||
                            cname.rfind("air.store.system_coherent", 0) == 0) &&
                           bi.ops.size() >= 3u) {
                    // `air.store.{device,system}_coherent.*(val[1], ptr[2])`
                    const auto val_l = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                    const auto ptr_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                    if (!val_l.empty() && !ptr_l.empty()) {
                        const bool is_sys = (cname.find("system_coherent") != std::string::npos);
                        const bool is_i8 = (cname.find(".i8.") != std::string::npos);
                        {
                            Inst& mf0 = emit_inst(Op::MemFence, ValueType::Void);
                            mf0.subop = is_sys ? 3u : 0u;
                        }
                        {
                            Inst& sg = emit_inst(Op::StoreGlobal, ValueType::Void);
                            sg.operands = {ptr_l[0], val_l[0]};
                            sg.flag = is_i8;
                        }
                        Inst& mf1 = emit_inst(Op::MemFence, ValueType::Void);
                        mf1.subop = is_sys ? 3u : 0u;
                    }
                } else if ((cname.rfind("air.load.device_coherent", 0) == 0 ||
                            cname.rfind("air.load.system_coherent", 0) == 0) &&
                           bi.ops.size() >= 2u) {
                    // `air.load.{device,system}_coherent.*(ptr[1])`
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    const auto ptr_l = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                    const bool is_sys = (cname.find("system_coherent") != std::string::npos);
                    const bool is_i8 = (cname.find(".i8.") != std::string::npos);
                    {
                        Inst& mf0 = emit_inst(Op::MemFence, ValueType::Void);
                        mf0.subop = is_sys ? 3u : 0u;
                    }
                    uint32_t ld_id = zero_const(st);
                    if (!ptr_l.empty()) {
                        Inst& lg = emit_inst(Op::LoadGlobal, st);
                        lg.operands = {ptr_l[0]};
                        lg.flag = is_i8;
                        ld_id = lg.id;
                    }
                    {
                        Inst& mf1 = emit_inst(Op::MemFence, ValueType::Void);
                        mf1.subop = is_sys ? 3u : 0u;
                    }
                    val_lanes[bi.val_id] = {ld_id};
                } else if (cname == "air.atomic.fence" || cname.rfind("air.atomic.fence.", 0) == 0) {
                    // MUST precede `air.atomic.` so fence flags are never dereferenced as a GPU VA!
                    Inst& mf = emit_inst(Op::MemFence, ValueType::Void);
                    mf.subop = 3u;
                } else if (cname.rfind("air.atomic.global.notify.one.simdgroup", 0) == 0 ||
                           cname.rfind("air.atomic.global.wait.simdgroup", 0) == 0) {
                    out_fn->uses_simd_ops = true;
                    {
                        Inst& mf = emit_inst(Op::MemFence, ValueType::Void);
                        mf.subop = 0u;
                    }
                    {
                        Inst& bar = emit_inst(Op::SimdOp, ValueType::Void);
                        bar.subop = static_cast<uint8_t>(SimdSubOp::Barrier);
                    }
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    if (st != ValueType::Void && bi.ops.size() >= 2u) {
                        const auto ptr_l = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                        if (!ptr_l.empty()) {
                            Inst& ld = emit_inst(Op::LoadGlobal, st);
                            ld.operands = {ptr_l[0]};
                            val_lanes[bi.val_id] = {ld.id};
                        } else {
                            val_lanes[bi.val_id] = {zero_const(st)};
                        }
                    }
                } else if (cname.rfind("air.atomic_fetch_", 0) == 0 &&
                           cname.find("_texture_") != std::string::npos && bi.ops.size() >= 5u) {
                    // `air.atomic_fetch_<op>_explicit_texture_2d.*(tex[1], xy[2], off[3], data[4], ...)`
                    const uint32_t tex_vid = static_cast<uint32_t>(bi.ops[1]);
                    const uint32_t tex_slot = texture_slot_of.count(tex_vid) ? texture_slot_of[tex_vid] : 0u;
                    const bool is_arr = (cname.find("_array") != std::string::npos);
                    const bool is_3d = (cname.find("_3d") != std::string::npos);
                    auto coord_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                    const size_t ncoords = is_3d ? 3u : 2u;
                    while (coord_l.size() < ncoords) coord_l.push_back(zero_const(ValueType::U32));
                    size_t idx = 3u;
                    uint32_t slice_id = 0u;
                    if (is_arr && idx < bi.ops.size()) {
                        const auto sl = get_lanes(static_cast<uint32_t>(bi.ops[idx++]));
                        slice_id = sl.empty() ? zero_const(ValueType::U32) : sl[0];
                    }
                    if (idx < bi.ops.size()) {
                        const uint32_t off_vid = static_cast<uint32_t>(bi.ops[idx++]);
                        std::vector<uint64_t> off_ci;
                        const bool z_off = resolve_const_ints(off_vid, &off_ci) &&
                                           std::all_of(off_ci.begin(), off_ci.end(), [](uint64_t v) { return v == 0ull; });
                        if (!z_off) {
                            const auto ol = get_lanes(off_vid);
                            for (size_t k = 0u; k < ncoords && k < ol.size(); ++k) {
                                Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                                ad.operands = {coord_l[k], ol[k]};
                                coord_l[k] = ad.id;
                            }
                        }
                    }
                    const auto data_l = (idx < bi.ops.size()) ? get_lanes(static_cast<uint32_t>(bi.ops[idx])) : std::vector<uint32_t>{};
                    uint8_t aop = 0x10u;
                    if (cname.find("_sub_") != std::string::npos) aop = 0x11u;
                    else if (cname.find("_xchg_") != std::string::npos || cname.find("_exchange_") != std::string::npos) aop = 0x12u;
                    else if (cname.find("_min_") != std::string::npos) aop = 0x16u;
                    else if (cname.find("_max_") != std::string::npos) aop = 0x17u;
                    else if (cname.find("_and_") != std::string::npos) aop = 0x18u;
                    else if (cname.find("_or_") != std::string::npos) aop = 0x19u;
                    else if (cname.find("_xor_") != std::string::npos) aop = 0x1au;
                    const bool is_signed = (cname.find(".s.") != std::string::npos);
                    const ValueType aty = is_signed ? ValueType::I32 : ValueType::U32;
                    Inst& ai = emit_inst(Op::AtomicImage, aty);
                    ai.slot = static_cast<uint8_t>(tex_slot);
                    ai.comp = aop;
                    ai.subop = static_cast<uint8_t>(is_signed ? AtomicTypeMode::S32 : AtomicTypeMode::U32);
                    ai.tex_flags = static_cast<uint8_t>((is_arr ? kTexFlagArray : 0u) | (is_3d ? kTexFlag3D : 0u));
                    for (size_t k = 0u; k < ncoords; ++k) ai.operands.push_back(coord_l[k]);
                    if (is_arr) ai.operands.push_back(slice_id);
                    ai.operands.push_back(!data_l.empty() ? data_l[0] : zero_const(aty));
                    const uint32_t out_lanes = std::max(1u, local_mod.flat_lanes(bi.type_id));
                    std::vector<uint32_t> res(out_lanes, zero_const(aty));
                    res[0] = ai.id;
                    val_lanes[bi.val_id] = std::move(res);
                } else if (cname.rfind("air.atomic.", 0) == 0 && bi.ops.size() >= 2u) {
                    // Lower `air.atomic.global.*` / `air.atomic.local.*` to native Adreno Cat6 loads/stores/atomics,
                    // supporting U32, S32, U64, F32 (`AtomicTypeMode`), and `cmpxchg.weak.*`.
                    const bool is_local = (cname.find(".local.") != std::string::npos);
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    const auto ptr_l = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                    const uint32_t ptr_id =
                        !ptr_l.empty() ? ptr_l[0]
                                       : zero_const(is_local ? ValueType::U32 : ValueType::Ptr64);
                    if (cname.find(".load") != std::string::npos) {
                        const ValueType ld_ty = (st == ValueType::Void) ? ValueType::U32 : st;
                        Inst& ld = emit_inst(is_local ? Op::LoadLocal : Op::LoadGlobal, ld_ty);
                        ld.operands = {ptr_id};
                        if (st != ValueType::Void) {
                            val_lanes[bi.val_id] = {ld.id};
                        }
                    } else if (cname.find(".store") != std::string::npos && bi.ops.size() >= 3u) {
                        const auto val_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                        const uint32_t val_id =
                            !val_l.empty() ? val_l[0] : zero_const(ValueType::U32);
                        Inst& st_ins =
                            emit_inst(is_local ? Op::StoreLocal : Op::StoreGlobal, ValueType::Void);
                        st_ins.operands = {ptr_id, val_id};
                    } else if (bi.ops.size() >= 3u) {
                        uint8_t aop = 0x10u; // Add
                        if (cname.find(".sub") != std::string::npos) aop = 0x11u;
                        else if (cname.find(".xchg") != std::string::npos) aop = 0x12u;
                        else if (cname.find(".cmpxchg") != std::string::npos) aop = 0x15u;
                        else if (cname.find(".min") != std::string::npos) aop = 0x16u;
                        else if (cname.find(".max") != std::string::npos) aop = 0x17u;
                        else if (cname.find(".and") != std::string::npos) aop = 0x18u;
                        else if (cname.find(".or") != std::string::npos) aop = 0x19u;
                        else if (cname.find(".xor") != std::string::npos) aop = 0x1au;
                        const bool is_f32 = (cname.find(".f32") != std::string::npos) || (st == ValueType::F32);
                        const bool is_u64 = (cname.find(".i64") != std::string::npos) ||
                                            (cname.find(".u64") != std::string::npos);
                        const bool is_signed =
                            (cname.find(".min.s") != std::string::npos ||
                             cname.find(".max.s") != std::string::npos ||
                             cname.find(".s.i32") != std::string::npos);
                        AtomicTypeMode tmode = AtomicTypeMode::U32;
                        ValueType aty = ValueType::U32;
                        if (is_f32) {
                            tmode = AtomicTypeMode::F32;
                            aty = ValueType::F32;
                        } else if (is_u64) {
                            tmode = AtomicTypeMode::U64;
                            aty = ValueType::U32;
                        } else if (is_signed) {
                            tmode = AtomicTypeMode::S32;
                            aty = ValueType::I32;
                        } else if (st != ValueType::Void) {
                            aty = st;
                        }
                        const bool is_cmpxchg = (aop == 0x15u);
                        const bool is_cmpxchg_weak =
                            is_cmpxchg && (cname.find(".weak") != std::string::npos);
                        auto read_u64_val = [&](uint32_t vid) -> std::pair<uint32_t, uint32_t> {
                            if (vid == 0u) {
                                return {zero_const(ValueType::U32), zero_const(ValueType::U32)};
                            }
                            int64_t cv = 0;
                            if (get_const_i64(vid, &cv)) {
                                const uint64_t uv = static_cast<uint64_t>(cv);
                                return {make_u32_const(static_cast<uint32_t>(uv & 0xffffffffull)),
                                        make_u32_const(static_cast<uint32_t>(uv >> 32u))};
                            }
                            const auto vl = get_lanes(vid);
                            if (vl.size() >= 2u) {
                                return {vl[0], vl[1]};
                            }
                            if (!vl.empty()) {
                                return {vl[0], zero_const(ValueType::U32)};
                            }
                            return {zero_const(ValueType::U32), zero_const(ValueType::U32)};
                        };
                        if (is_cmpxchg) {
                            const uint32_t exp_vid = static_cast<uint32_t>(bi.ops[2]);
                            const uint32_t des_vid = (bi.ops.size() >= 4u) ? static_cast<uint32_t>(bi.ops[3]) : 0u;
                            const TypeDesc* exp_td =
                                (exp_vid < values.size()) ? local_mod.get_type(values[exp_vid].type_id) : nullptr;
                            auto exp_ait = alloca_ptrs.find(exp_vid);
                            const bool exp_is_ptr =
                                (exp_ait != alloca_ptrs.end()) ||
                                (exp_td && exp_td->kind == TypeDesc::Kind::Pointer);
                            uint32_t exp_lo = zero_const(aty);
                            uint32_t exp_hi = zero_const(ValueType::U32);
                            if (exp_ait != alloca_ptrs.end() &&
                                exp_ait->second.alloca_id < alloca_objs.size()) {
                                AllocaObj& eobj = alloca_objs[exp_ait->second.alloca_id];
                                if (AllocaSlot* esl = find_alloca_slot(eobj, exp_ait->second.byte_off)) {
                                    Inst& mv = emit_inst(Op::Mov, esl->snap_type);
                                    mv.operands = {esl->vreg_id};
                                    exp_lo = mv.id;
                                }
                                if (tmode == AtomicTypeMode::U64) {
                                    if (AllocaSlot* esl_hi = find_alloca_slot(eobj, exp_ait->second.byte_off + 4)) {
                                        Inst& mv_hi = emit_inst(Op::Mov, esl_hi->snap_type);
                                        mv_hi.operands = {esl_hi->vreg_id};
                                        exp_hi = mv_hi.id;
                                    }
                                }
                            } else if (exp_is_ptr) {
                                const auto epl = get_lanes(exp_vid);
                                if (!epl.empty()) {
                                    const bool exp_local = is_addrspace3_ptr(exp_vid);
                                    {
                                        Inst& ld = emit_inst(exp_local ? Op::LoadLocal : Op::LoadGlobal, aty);
                                        ld.operands = {epl[0]};
                                        exp_lo = ld.id;
                                    }
                                    if (tmode == AtomicTypeMode::U64) {
                                        if (exp_local) {
                                            Inst& ld_hi = emit_inst(Op::LoadLocal, ValueType::U32);
                                            ld_hi.operands = {epl[0]};
                                            ld_hi.offset_bytes = 4;
                                            exp_hi = ld_hi.id;
                                        } else {
                                            uint32_t p_hi = 0u;
                                            {
                                                Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                                pa.operands = {epl[0]};
                                                pa.offset_bytes = 4;
                                                p_hi = pa.id;
                                            }
                                            Inst& ld_hi = emit_inst(Op::LoadGlobal, ValueType::U32);
                                            ld_hi.operands = {p_hi};
                                            exp_hi = ld_hi.id;
                                        }
                                    }
                                }
                            } else if (tmode == AtomicTypeMode::U64) {
                                std::tie(exp_lo, exp_hi) = read_u64_val(exp_vid);
                            } else {
                                const auto v1_l = get_lanes(exp_vid);
                                if (!v1_l.empty()) exp_lo = v1_l[0];
                            }
                            uint32_t des_lo = zero_const(aty);
                            uint32_t des_hi = zero_const(ValueType::U32);
                            if (tmode == AtomicTypeMode::U64) {
                                std::tie(des_lo, des_hi) = read_u64_val(des_vid);
                            } else {
                                const auto v2_l = (des_vid != 0u) ? get_lanes(des_vid) : std::vector<uint32_t>{};
                                if (!v2_l.empty()) des_lo = v2_l[0];
                            }
                            const size_t at_idx = out_fn->insts.size();
                            const uint32_t at_id =
                                emit_inst(is_local ? Op::AtomicLocal : Op::AtomicGlobal, aty).id;
                            out_fn->insts[at_idx].comp = aop;
                            out_fn->insts[at_idx].subop = static_cast<uint8_t>(tmode);
                            // Always set `flag = true` on CAS so `ir3_codegen.cpp` produces the exact
                            // 32b/64b success boolean directly in `vector_defs[1]` (32b) or `vector_defs[2]` (u64).
                            out_fn->insts[at_idx].flag = true;
                            if (tmode == AtomicTypeMode::U64) {
                                out_fn->insts[at_idx].operands = {ptr_id, exp_lo, exp_hi, des_lo, des_hi};
                            } else {
                                out_fn->insts[at_idx].operands = {ptr_id, exp_lo, des_lo};
                            }
                            // Dummy unpacker Movs matching `ir3_codegen.cpp` multi-def ABI:
                            //   32-bit: vector_defs = {old_lo, succ_id, 0, 0}
                            //   64-bit: vector_defs = {old_lo, old_hi, succ_id, 0}
                            uint32_t old_lo = 0u, old_hi = 0u, succ_id = 0u;
                            {
                                Inst& omv = emit_inst(Op::Mov, aty);
                                omv.operands = {at_id};
                                old_lo = omv.id;
                            }
                            if (tmode == AtomicTypeMode::U64) {
                                Inst& hmv = emit_inst(Op::Mov, ValueType::U32);
                                hmv.operands = {at_id};
                                old_hi = hmv.id;
                            }
                            {
                                Inst& smv = emit_inst(Op::Mov, ValueType::U32);
                                smv.operands = {at_id};
                                succ_id = smv.id;
                            }
                            if (tmode == AtomicTypeMode::U64) {
                                out_fn->insts[at_idx].vector_defs = {old_lo, old_hi, succ_id, 0u};
                            } else {
                                out_fn->insts[at_idx].vector_defs = {old_lo, succ_id, 0u, 0u};
                            }
                            // Write `{old_lo[, old_hi]}` back to `*expected` pointer when CAS fails.
                            if (exp_ait != alloca_ptrs.end() &&
                                exp_ait->second.alloca_id < alloca_objs.size()) {
                                AllocaObj& eobj = alloca_objs[exp_ait->second.alloca_id];
                                if (AllocaSlot* esl = find_alloca_slot(eobj, exp_ait->second.byte_off)) {
                                    uint32_t wb_lo_val = old_lo;
                                    if (is_cmpxchg_weak) {
                                        Inst& sel = emit_inst(Op::Select, esl->snap_type);
                                        sel.operands = {succ_id, exp_lo, old_lo};
                                        wb_lo_val = sel.id;
                                    }
                                    Inst& wb = emit_inst(Op::Mov, esl->snap_type);
                                    wb.aux_id = esl->vreg_id;
                                    wb.operands = {wb_lo_val};
                                }
                                if (tmode == AtomicTypeMode::U64) {
                                    if (AllocaSlot* esl_hi = find_alloca_slot(eobj, exp_ait->second.byte_off + 4)) {
                                        uint32_t wb_hi_val = old_hi;
                                        if (is_cmpxchg_weak) {
                                            Inst& sel = emit_inst(Op::Select, esl_hi->snap_type);
                                            sel.operands = {succ_id, exp_hi, old_hi};
                                            wb_hi_val = sel.id;
                                        }
                                        Inst& wb_hi = emit_inst(Op::Mov, esl_hi->snap_type);
                                        wb_hi.aux_id = esl_hi->vreg_id;
                                        wb_hi.operands = {wb_hi_val};
                                    }
                                }
                            } else if (exp_is_ptr) {
                                const auto epl = get_lanes(exp_vid);
                                if (!epl.empty()) {
                                    const bool exp_local = is_addrspace3_ptr(exp_vid);
                                    uint32_t wb_done_lbl = 0u;
                                    if (is_cmpxchg_weak) {
                                        const uint32_t wb_fail_lbl = next_tramp_label++;
                                        wb_done_lbl = next_tramp_label++;
                                        Inst& cbr = emit_inst(Op::CondBranch, ValueType::Void);
                                        cbr.operands = {succ_id};
                                        cbr.param_index = wb_done_lbl;
                                        cbr.aux_id = wb_fail_lbl;
                                        Inst& fl = emit_inst(Op::Label, ValueType::Void);
                                        fl.aux_id = wb_fail_lbl;
                                    }
                                    if (exp_local) {
                                        Inst& wb = emit_inst(Op::StoreLocal, ValueType::Void);
                                        wb.operands = {epl[0], old_lo};
                                        wb.offset_bytes = 0;
                                        if (tmode == AtomicTypeMode::U64) {
                                            Inst& wb_hi = emit_inst(Op::StoreLocal, ValueType::Void);
                                            wb_hi.operands = {epl[0], old_hi};
                                            wb_hi.offset_bytes = 4;
                                        }
                                    } else {
                                        Inst& wb = emit_inst(Op::StoreGlobal, ValueType::Void);
                                        wb.operands = {epl[0], old_lo};
                                        if (tmode == AtomicTypeMode::U64) {
                                            uint32_t p_hi = 0u;
                                            {
                                                Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                                pa.operands = {epl[0]};
                                                pa.offset_bytes = 4;
                                                p_hi = pa.id;
                                            }
                                            Inst& wb_hi = emit_inst(Op::StoreGlobal, ValueType::Void);
                                            wb_hi.operands = {p_hi, old_hi};
                                        }
                                    }
                                    if (wb_done_lbl != 0u) {
                                        Inst& dl = emit_inst(Op::Label, ValueType::Void);
                                        dl.aux_id = wb_done_lbl;
                                    }
                                }
                            }
                            const uint32_t ret_lanes = local_mod.flat_lanes(bi.type_id);
                            if (ret_lanes >= 2u) {
                                val_lanes[bi.val_id] = {old_lo, succ_id};
                            } else if (st != ValueType::Void) {
                                if (exp_is_ptr) {
                                    val_lanes[bi.val_id] = {succ_id};
                                } else if (tmode == AtomicTypeMode::U64) {
                                    val_lanes[bi.val_id] = {old_lo, old_hi};
                                } else {
                                    val_lanes[bi.val_id] = {old_lo};
                                }
                            }
                        } else if (tmode == AtomicTypeMode::U64) {
                            const auto [v1_lo, v1_hi] = read_u64_val(static_cast<uint32_t>(bi.ops[2]));
                            const size_t ai_idx = out_fn->insts.size();
                            const uint32_t ai_id =
                                emit_inst(is_local ? Op::AtomicLocal : Op::AtomicGlobal, aty).id;
                            out_fn->insts[ai_idx].comp = aop;
                            out_fn->insts[ai_idx].subop = static_cast<uint8_t>(tmode);
                            out_fn->insts[ai_idx].operands = {ptr_id, v1_lo, v1_hi};
                            uint32_t r_lo = 0u, r_hi = 0u;
                            {
                                Inst& ml = emit_inst(Op::Mov, ValueType::U32);
                                ml.operands = {ai_id};
                                r_lo = ml.id;
                            }
                            {
                                Inst& mh = emit_inst(Op::Mov, ValueType::U32);
                                mh.operands = {ai_id};
                                r_hi = mh.id;
                            }
                            out_fn->insts[ai_idx].vector_defs = {r_lo, r_hi, 0u, 0u};
                            if (st != ValueType::Void) {
                                val_lanes[bi.val_id] = {r_lo, r_hi};
                            }
                        } else {
                            const auto v1_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                            const uint32_t v1 = !v1_l.empty() ? v1_l[0] : zero_const(aty);
                            Inst& ai = emit_inst(is_local ? Op::AtomicLocal : Op::AtomicGlobal, aty);
                            ai.comp = aop;
                            ai.subop = static_cast<uint8_t>(tmode);
                            ai.operands.push_back(ptr_id);
                            ai.operands.push_back(v1);
                            if (st != ValueType::Void) {
                                val_lanes[bi.val_id] = {ai.id};
                            }
                        }
                    }
                } else if (cname == "air.get_function_pointer_visible_function_table" &&
                           bi.ops.size() >= 3u) {
                    // FunctionTableStore full GPU table layout (apple8_engines.cpp):
                    //   @0..15: header[4], @16..263: buffers[31] (u64), @264..511: vft_bindings[31] (u64),
                    //   @512+: func_ids[count] (u32) -> kGpuTableFuncIdsOffset = 512.
                    constexpr int32_t kGpuTableFuncIdsOffset = 512;
                    const auto vft_l = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                    const auto idx_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                    uint32_t fn_id = zero_const(ValueType::U32);
                    if (!vft_l.empty()) {
                        uint32_t addr = vft_l[0];
                        {
                            Inst& pa0 = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                            pa0.operands = {addr};
                            pa0.offset_bytes = kGpuTableFuncIdsOffset;
                            addr = pa0.id;
                        }
                        if (!idx_l.empty()) {
                            const uint32_t c4 = make_u32_const(4u);
                            uint32_t boff = 0u;
                            {
                                Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                                ml.operands = {idx_l[0], c4};
                                boff = ml.id;
                            }
                            Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                            pa.operands = {addr, boff};
                            addr = pa.id;
                        }
                        Inst& ld = emit_inst(Op::LoadGlobal, ValueType::U32);
                        ld.operands = {addr};
                        fn_id = ld.id;
                    }
                    vft_fn_id_of[bi.val_id] = fn_id;
                    val_lanes[bi.val_id] = {zero_const(ValueType::Ptr64)};
                } else if ((cname.rfind("air.set_kernel_buffer_compute_command", 0) == 0 ||
                            cname.rfind("air.set_vertex_buffer_render_command", 0) == 0 ||
                            cname.rfind("air.set_fragment_buffer_render_command", 0) == 0 ||
                            cname.rfind("air.set_threadgroup_memory_length_compute_command", 0) == 0 ||
                            cname.rfind("air.set_pipeline_state_compute_command", 0) == 0 ||
                            cname.rfind("air.set_pipeline_state_render_command", 0) == 0 ||
                            cname.rfind("air.set_barrier_compute_command", 0) == 0 ||
                            cname.rfind("air.concurrent_dispatch_threadgroups_compute_command", 0) == 0 ||
                            cname.rfind("air.concurrent_dispatch_threads_compute_command", 0) == 0 ||
                            cname.rfind("air.draw_primitives_render_command", 0) == 0 ||
                            cname.rfind("air.draw_indexed_primitives_render_command", 0) == 0 ||
                            cname.rfind("air.draw_patches_render_command", 0) == 0 ||
                            cname.rfind("air.draw_indexed_patches_render_command", 0) == 0) &&
                           bi.ops.size() >= 3u) {
                    // IndirectCommandBuffer 512B-strided `GpuIcbSlot` ABI (apple8_engines.hpp:460-499):
                    //   @0:  cmd_kind (1=Draw, 2=DrawIndexed, 4=DrawPatches, 8=DrawIndexedPatches,
                    //                  16=ConcurrentDispatch, 32=ConcurrentDispatchThreads)
                    //   @4:  flags (1<<0=HasPipeline, 1<<1=Barrier)
                    //   @8:  pipeline_id (u64)
                    //   @16..36: arg0..arg5 (Compute: grid_xyz, tg_xyz;
                    //                        Render: prim_type, v/idx/patch_count, instance_count,
                    //                                first_v/idx/patch, base_instance, base_vertex)
                    //   @40: primary_va (u64: index_buffer_va or patch_index_va)
                    //   @48: secondary_va (u64: control_point_index_va)
                    //   @56: aux0 (index_type | (patch_cp_count << 8))
                    //   @60: aux1 (tess_factor_stride)
                    //   @64: buf_mask_a (vertex/kernel buf mask), @68: buf_mask_b (fragment buf / tg_mem mask)
                    //   @72: tess_factor_va (u64), @80: tess_factor_scale (f32)
                    //   @128 + slot*8: vertex_buf_va[24] / kernel_buf_va[31]
                    //   @320 + slot*8: fragment_buf_va[24]
                    //   @376 + slot*4: tg_mem_lengths[31]
                    const auto icb_l = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                    const auto idx_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                    if (!icb_l.empty()) {
                        uint32_t slot_ptr = icb_l[0];
                        if (!idx_l.empty()) {
                            const uint32_t c512 = make_u32_const(512u);
                            uint32_t soff = 0u;
                            {
                                Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                                ml.operands = {idx_l[0], c512};
                                soff = ml.id;
                            }
                            Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                            pa.operands = {slot_ptr, soff};
                            slot_ptr = pa.id;
                        }
                        auto slot_addr = [&](int32_t off) -> uint32_t {
                            if (off == 0) return slot_ptr;
                            Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                            pa.operands = {slot_ptr};
                            pa.offset_bytes = off;
                            return pa.id;
                        };
                        auto store_slot_u32 = [&](int32_t off, uint32_t val_id) {
                            const uint32_t a = slot_addr(off);
                            Inst& sg = emit_inst(Op::StoreGlobal, ValueType::Void);
                            sg.operands = {a, val_id};
                        };
                        auto store_slot_u64 = [&](int32_t off, uint32_t src_vid) {
                            const auto vl = get_lanes(src_vid);
                            const uint32_t ty_id = (src_vid < values.size()) ? values[src_vid].type_id : 0u;
                            const bool is_ptr_ty = (local_mod.scalar_snap_type(ty_id) == ValueType::Ptr64);
                            if (is_ptr_ty && !vl.empty()) {
                                const uint32_t a = slot_addr(off);
                                Inst& sg = emit_inst(Op::StoreGlobal, ValueType::Void);
                                sg.operands = {a, vl[0]};
                                return;
                            }
                            int64_t cv = 0;
                            if (get_const_i64(src_vid, &cv)) {
                                const uint64_t uv = static_cast<uint64_t>(cv);
                                store_slot_u32(off, make_u32_const(static_cast<uint32_t>(uv & 0xffffffffull)));
                                store_slot_u32(off + 4, make_u32_const(static_cast<uint32_t>(uv >> 32u)));
                            } else if (vl.size() >= 2u) {
                                store_slot_u32(off, vl[0]);
                                store_slot_u32(off + 4, vl[1]);
                            } else {
                                store_slot_u32(off, vl.empty() ? zero_const(ValueType::U32) : vl[0]);
                                store_slot_u32(off + 4, zero_const(ValueType::U32));
                            }
                        };
                        auto or_slot_u32 = [&](int32_t off, uint32_t mask_id) {
                            const uint32_t a = slot_addr(off);
                            uint32_t cur_v = 0u, next_v = 0u;
                            {
                                Inst& ld = emit_inst(Op::LoadGlobal, ValueType::U32);
                                ld.operands = {a};
                                cur_v = ld.id;
                            }
                            {
                                Inst& bo = emit_inst(Op::BitOr, ValueType::U32);
                                bo.operands = {cur_v, mask_id};
                                next_v = bo.id;
                            }
                            Inst& sg = emit_inst(Op::StoreGlobal, ValueType::Void);
                            sg.operands = {a, next_v};
                        };
                        auto get_arg_u32 = [&](size_t op_i, uint32_t def_val) -> uint32_t {
                            if (op_i >= bi.ops.size()) return make_u32_const(def_val);
                            const uint32_t vid = static_cast<uint32_t>(bi.ops[op_i]);
                            const auto vl = get_lanes(vid);
                            if (vl.empty()) return make_u32_const(def_val);
                            const uint32_t ty = (vid < values.size()) ? values[vid].type_id : 0u;
                            if (is_half_type(local_mod.scalar_snap_type(ty))) {
                                Inst& ze = emit_inst(Op::ZExt, ValueType::U32);
                                ze.operands = {vl[0]};
                                return ze.id;
                            }
                            return vl[0];
                        };
                        auto infer_idx_type = [&](size_t ptr_op_i) -> uint32_t {
                            if (cname.find("i16") != std::string::npos ||
                                cname.find("u16") != std::string::npos) {
                                return 0u; // Uint16
                            }
                            if (cname.find("i32") != std::string::npos ||
                                cname.find("u32") != std::string::npos) {
                                return 1u; // Uint32
                            }
                            if (ptr_op_i < bi.ops.size()) {
                                const uint32_t pvid = static_cast<uint32_t>(bi.ops[ptr_op_i]);
                                if (pvid < values.size()) {
                                    const TypeDesc* ptd = local_mod.get_type(values[pvid].type_id);
                                    if (ptd && ptd->kind == TypeDesc::Kind::Pointer && !ptd->opaque_ptr) {
                                        return (scalar_bit_width(local_mod, ptd->pointee_or_elem) <= 16u) ? 0u : 1u;
                                    }
                                }
                            }
                            return 1u; // Default Uint32
                        };

                        if (cname.rfind("air.set_kernel_buffer_compute_command", 0) == 0 ||
                            cname.rfind("air.set_vertex_buffer_render_command", 0) == 0 ||
                            cname.rfind("air.set_fragment_buffer_render_command", 0) == 0) {
                            const bool is_frag =
                                (cname.rfind("air.set_fragment_buffer_render_command", 0) == 0);
                            const auto buf_l =
                                (bi.ops.size() >= 4u) ? get_lanes(static_cast<uint32_t>(bi.ops[3]))
                                                      : std::vector<uint32_t>{};
                            uint32_t buf_va = buf_l.empty() ? zero_const(ValueType::Ptr64) : buf_l[0];
                            uint32_t bslot_vid = 0u;
                            if (bi.ops.size() >= 6u) {
                                const auto off_l = get_lanes(static_cast<uint32_t>(bi.ops[4]));
                                if (!off_l.empty()) {
                                    Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                                    pa.operands = {buf_va, off_l[0]};
                                    buf_va = pa.id;
                                }
                                bslot_vid = static_cast<uint32_t>(bi.ops[5]);
                            } else if (bi.ops.size() >= 5u) {
                                bslot_vid = static_cast<uint32_t>(bi.ops[4]);
                            }
                            // vertex_buf_va / kernel_buf_va start at @128; fragment_buf_va starts at @320.
                            const int32_t base_off = is_frag ? 320 : 128;
                            uint32_t dst_addr = slot_addr(base_off);
                            uint32_t slot_bit = make_u32_const(1u);
                            if (bslot_vid != 0u) {
                                const auto bsl = get_lanes(bslot_vid);
                                if (!bsl.empty()) {
                                    uint32_t bslot_u32 = bsl[0];
                                    const uint32_t bty =
                                        (bslot_vid < values.size()) ? values[bslot_vid].type_id : 0u;
                                    if (is_half_type(local_mod.scalar_snap_type(bty))) {
                                        Inst& ze = emit_inst(Op::ZExt, ValueType::U32);
                                        ze.operands = {bslot_u32};
                                        bslot_u32 = ze.id;
                                    }
                                    const uint32_t c8 = make_u32_const(8u);
                                    uint32_t boff = 0u;
                                    {
                                        Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                                        ml.operands = {bslot_u32, c8};
                                        boff = ml.id;
                                    }
                                    {
                                        Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                                        pa.operands = {dst_addr, boff};
                                        dst_addr = pa.id;
                                    }
                                    {
                                        const uint32_t one = make_u32_const(1u);
                                        Inst& sh = emit_inst(Op::Shl, ValueType::U32);
                                        sh.operands = {one, bslot_u32};
                                        slot_bit = sh.id;
                                    }
                                }
                            }
                            {
                                Inst& sg = emit_inst(Op::StoreGlobal, ValueType::Void);
                                sg.operands = {dst_addr, buf_va};
                            }
                            // OR (1u << slot) into buf_mask_a (@64) or buf_mask_b (@68).
                            or_slot_u32(is_frag ? 68 : 64, slot_bit);
                        } else if (cname.rfind("air.set_threadgroup_memory_length_compute_command", 0) == 0 &&
                                   bi.ops.size() >= 4u) {
                            const uint32_t len_v = get_arg_u32(3u, 0u);
                            uint32_t dst_addr = slot_addr(376); // payload.compute.tg_mem_lengths[31] @376
                            uint32_t slot_bit = make_u32_const(1u);
                            if (bi.ops.size() >= 5u) {
                                const uint32_t tgi = get_arg_u32(4u, 0u);
                                const uint32_t c4 = make_u32_const(4u);
                                uint32_t toff = 0u;
                                {
                                    Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                                    ml.operands = {tgi, c4};
                                    toff = ml.id;
                                }
                                {
                                    Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                                    pa.operands = {dst_addr, toff};
                                    dst_addr = pa.id;
                                }
                                {
                                    const uint32_t one = make_u32_const(1u);
                                    Inst& sh = emit_inst(Op::Shl, ValueType::U32);
                                    sh.operands = {one, tgi};
                                    slot_bit = sh.id;
                                }
                            }
                            {
                                Inst& sg = emit_inst(Op::StoreGlobal, ValueType::Void);
                                sg.operands = {dst_addr, len_v};
                            }
                            // OR (1u << idx) into buf_mask_b (@68).
                            or_slot_u32(68, slot_bit);
                        } else if ((cname.rfind("air.set_pipeline_state_compute_command", 0) == 0 ||
                                    cname.rfind("air.set_pipeline_state_render_command", 0) == 0) &&
                                   bi.ops.size() >= 4u) {
                            // Store 64-bit pipeline_id at @8 AND OR kIcbFlagHasPipeline (1u) into flags (@4).
                            store_slot_u64(8, static_cast<uint32_t>(bi.ops[3]));
                            or_slot_u32(4, make_u32_const(1u));
                        } else if (cname.rfind("air.set_barrier_compute_command", 0) == 0) {
                            // OR kIcbFlagBarrier (2u) into flags (@4), NOT cmd_kind (@0)!
                            or_slot_u32(4, make_u32_const(2u));
                        } else if ((cname.rfind("air.concurrent_dispatch_threadgroups_compute_command", 0) == 0 ||
                                    cname.rfind("air.concurrent_dispatch_threads_compute_command", 0) == 0) &&
                                   bi.ops.size() >= 5u) {
                            const bool is_threads =
                                (cname.rfind("air.concurrent_dispatch_threads_compute_command", 0) == 0);
                            // kIcbCmdConcurrentDispatch = 16u, kIcbCmdConcurrentDispatchThreads = 32u
                            store_slot_u32(0, make_u32_const(is_threads ? 32u : 16u));
                            auto g_l = get_lanes(static_cast<uint32_t>(bi.ops[3]));
                            auto t_l = get_lanes(static_cast<uint32_t>(bi.ops[4]));
                            if (g_l.size() == 1u && bi.ops.size() >= 9u) {
                                g_l = {get_arg_u32(3u, 1u), get_arg_u32(4u, 1u), get_arg_u32(5u, 1u)};
                                t_l = {get_arg_u32(6u, 1u), get_arg_u32(7u, 1u), get_arg_u32(8u, 1u)};
                            } else {
                                while (g_l.size() < 3u) g_l.push_back(make_u32_const(1u));
                                while (t_l.size() < 3u) t_l.push_back(make_u32_const(1u));
                            }
                            store_slot_u32(16, g_l[0]);
                            store_slot_u32(20, g_l[1]);
                            store_slot_u32(24, g_l[2]);
                            store_slot_u32(28, t_l[0]);
                            store_slot_u32(32, t_l[1]);
                            store_slot_u32(36, t_l[2]);
                        } else if (cname.rfind("air.draw_primitives_render_command", 0) == 0 &&
                                   bi.ops.size() >= 6u) {
                            // (icb[1], cmd_idx[2], prim_type[3], vertex_start[4], vertex_count[5],
                            //  [instance_count[6]=1, base_instance[7]=0])
                            store_slot_u32(0, make_u32_const(1u)); // kIcbCmdDraw = 1u
                            store_slot_u32(16, get_arg_u32(3u, 3u)); // arg0 = prim_type
                            store_slot_u32(20, get_arg_u32(5u, 0u)); // arg1 = vertex_count
                            store_slot_u32(24, get_arg_u32(6u, 1u)); // arg2 = instance_count
                            store_slot_u32(28, get_arg_u32(4u, 0u)); // arg3 = vertex_start
                            store_slot_u32(32, get_arg_u32(7u, 0u)); // arg4 = base_instance
                            store_slot_u32(36, zero_const(ValueType::U32)); // arg5 = base_vertex
                        } else if (cname.rfind("air.draw_indexed_primitives_render_command", 0) == 0 &&
                                   bi.ops.size() >= 6u) {
                            // (icb[1], cmd_idx[2], prim_type[3], index_count[4], index_buffer[5],
                            //  [instance_count[6]=1, base_vertex[7]=0, base_instance[8]=0])
                            store_slot_u32(0, make_u32_const(2u)); // kIcbCmdDrawIndexed = 2u
                            store_slot_u32(16, get_arg_u32(3u, 3u)); // arg0 = prim_type
                            store_slot_u32(20, get_arg_u32(4u, 0u)); // arg1 = index_count
                            store_slot_u32(24, get_arg_u32(6u, 1u)); // arg2 = instance_count
                            store_slot_u32(28, zero_const(ValueType::U32)); // arg3 = index_start
                            store_slot_u32(32, get_arg_u32(8u, 0u)); // arg4 = base_instance
                            store_slot_u32(36, get_arg_u32(7u, 0u)); // arg5 = base_vertex
                            store_slot_u64(40, static_cast<uint32_t>(bi.ops[5])); // primary_va = index_buffer_va
                            store_slot_u32(56, make_u32_const(infer_idx_type(5u))); // aux0 = index_type
                        } else if (cname.rfind("air.draw_patches_render_command", 0) == 0 &&
                                   bi.ops.size() >= 7u) {
                            // (icb[1], cmd_idx[2], cp_count[3], patch_start[4], patch_count[5],
                            //  patch_index_buf[6], [instance_count[7]=1, base_instance[8]=0,
                            //  tess_factor_buf[9], tess_factor_stride[10]=0])
                            store_slot_u32(0, make_u32_const(4u)); // kIcbCmdDrawPatches = 4u
                            store_slot_u32(20, get_arg_u32(5u, 0u)); // arg1 = patch_count
                            store_slot_u32(24, get_arg_u32(7u, 1u)); // arg2 = instance_count
                            store_slot_u32(28, get_arg_u32(4u, 0u)); // arg3 = patch_start
                            store_slot_u32(32, get_arg_u32(8u, 0u)); // arg4 = base_instance
                            store_slot_u64(40, static_cast<uint32_t>(bi.ops[6])); // primary_va = patch_index_va
                            {
                                const uint32_t cp_cnt = get_arg_u32(3u, 0u);
                                const uint32_t c8 = make_u32_const(8u);
                                Inst& sh = emit_inst(Op::Shl, ValueType::U32);
                                sh.operands = {cp_cnt, c8};
                                const uint32_t aux0_v = sh.id;
                                store_slot_u32(56, aux0_v); // aux0 = (patch_cp_count << 8)
                            }
                            store_slot_u32(60, get_arg_u32(10u, 0u)); // aux1 = tess_factor_stride
                            if (bi.ops.size() >= 10u) {
                                store_slot_u64(72, static_cast<uint32_t>(bi.ops[9])); // tess_factor_va
                            }
                            store_slot_u32(80, make_f32_const(1.0f)); // tess_factor_scale = 1.0f
                        } else if (cname.rfind("air.draw_indexed_patches_render_command", 0) == 0 &&
                                   bi.ops.size() >= 8u) {
                            // (icb[1], cmd_idx[2], cp_count[3], patch_start[4], patch_count[5],
                            //  patch_index_buf[6], cp_index_buf[7], [instance_count[8]=1, base_instance[9]=0,
                            //  tess_factor_buf[10], tess_factor_stride[11]=0])
                            store_slot_u32(0, make_u32_const(8u)); // kIcbCmdDrawIndexedPatches = 8u
                            store_slot_u32(20, get_arg_u32(5u, 0u)); // arg1 = patch_count
                            store_slot_u32(24, get_arg_u32(8u, 1u)); // arg2 = instance_count
                            store_slot_u32(28, get_arg_u32(4u, 0u)); // arg3 = patch_start
                            store_slot_u32(32, get_arg_u32(9u, 0u)); // arg4 = base_instance
                            store_slot_u64(40, static_cast<uint32_t>(bi.ops[6])); // primary_va = patch_index_va
                            store_slot_u64(48, static_cast<uint32_t>(bi.ops[7])); // secondary_va = cp_index_va
                            {
                                const uint32_t cp_cnt = get_arg_u32(3u, 0u);
                                const uint32_t c8 = make_u32_const(8u);
                                const uint32_t ity = make_u32_const(infer_idx_type(7u));
                                uint32_t cp_sh = 0u;
                                {
                                    Inst& sh = emit_inst(Op::Shl, ValueType::U32);
                                    sh.operands = {cp_cnt, c8};
                                    cp_sh = sh.id;
                                }
                                Inst& bo = emit_inst(Op::BitOr, ValueType::U32);
                                bo.operands = {cp_sh, ity};
                                const uint32_t aux0_v = bo.id;
                                store_slot_u32(56, aux0_v); // aux0 = idx_type | (patch_cp_count << 8)
                            }
                            store_slot_u32(60, get_arg_u32(11u, 0u)); // aux1 = tess_factor_stride
                            if (bi.ops.size() >= 11u) {
                                store_slot_u64(72, static_cast<uint32_t>(bi.ops[10])); // tess_factor_va
                            }
                            store_slot_u32(80, make_f32_const(1.0f)); // tess_factor_scale = 1.0f
                        }
                    }
                } else if (cname == "air.set_primitive_count_mesh" ||
                           cname == "air.set_index_mesh" ||
                           cname == "air.set_position_mesh" ||
                           cname.rfind("air.set_vertex_data_mesh", 0) == 0 ||
                           cname.rfind("air.set_primitive_data_mesh", 0) == 0 ||
                           cname.rfind("air.set_viewport_array_index_mesh", 0) == 0 ||
                           cname.rfind("air.set_render_target_array_index_mesh", 0) == 0 ||
                           cname == "air.set_clip_distance_mesh" ||
                           cname == "air.set_threadgroups_per_grid_mesh_properties") {
                    auto get_mesh_ptr = [&](SysValueKind svk) -> uint32_t {
                        Inst& sv = emit_inst(Op::SysValue, ValueType::Ptr64);
                        sv.sysval = svk;
                        return sv.id;
                    };
                    if (cname == "air.set_primitive_count_mesh" && bi.ops.size() >= 3u) {
                        // `MeshOutIndirectPtr` points to `MeshOutputHeader` (64B, apple8_engines.hpp:728):
                        //   @0:  primitive_count
                        //   @8:  index_count
                        //   @16: draw_args[0] = indexCount  (`MTLDrawIndexedPrimitivesIndirectArguments`)
                        //   @20: draw_args[1] = instanceCount = 1
                        //   @24: draw_args[2] = indexStart = 0
                        //   @28: draw_args[3] = baseVertex = 0
                        //   @32: draw_args[4] = baseInstance = 0
                        uint32_t verts_per_prim = mesh_verts_per_prim;
                        if (verts_per_prim == 3u) {
                            const uint32_t mesh_vid = static_cast<uint32_t>(bi.ops[1]);
                            if (mesh_vid < values.size()) {
                                const TypeDesc* mtd = local_mod.get_type(values[mesh_vid].type_id);
                                if (mtd && mtd->kind == TypeDesc::Kind::Pointer && !mtd->opaque_ptr) {
                                    mtd = local_mod.get_type(mtd->pointee_or_elem);
                                }
                                if (mtd && !mtd->struct_name.empty()) {
                                    if (mtd->struct_name.find("topology::point") != std::string::npos ||
                                        mtd->struct_name.find(".point") != std::string::npos) {
                                        verts_per_prim = 1u;
                                    } else if (mtd->struct_name.find("topology::line") != std::string::npos ||
                                               mtd->struct_name.find(".line") != std::string::npos) {
                                        verts_per_prim = 2u;
                                    }
                                }
                            }
                        }
                        const auto cnt_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                        const uint32_t cnt = cnt_l.empty() ? zero_const(ValueType::U32) : cnt_l[0];
                        const uint32_t ind_ptr = get_mesh_ptr(SysValueKind::MeshOutIndirectPtr);
                        uint32_t icnt = cnt;
                        if (verts_per_prim != 1u) {
                            const uint32_t cvpp = make_u32_const(verts_per_prim);
                            Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                            ml.operands = {cnt, cvpp};
                            icnt = ml.id;
                        }
                        auto atomic_add_ind = [&](int32_t off, uint32_t v) {
                            uint32_t a = ind_ptr;
                            if (off > 0) {
                                Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                pa.operands = {ind_ptr};
                                pa.offset_bytes = off;
                                a = pa.id;
                            }
                            Inst& ag = emit_inst(Op::AtomicGlobal, ValueType::Void);
                            ag.comp = 0x10u; // ir3::AtomicOp::Add
                            ag.subop = static_cast<uint8_t>(AtomicTypeMode::U32);
                            ag.operands = {a, v};
                        };
                        auto st_ind = [&](int32_t off, uint32_t v) {
                            uint32_t a = ind_ptr;
                            if (off > 0) {
                                Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                pa.operands = {ind_ptr};
                                pa.offset_bytes = off;
                                a = pa.id;
                            }
                            Inst& sg = emit_inst(Op::StoreGlobal, ValueType::Void);
                            sg.operands = {a, v};
                        };
                        // Accumulate atomically across multi-threadgroup mesh dispatches!
                        atomic_add_ind(0, cnt);                    // primitive_count (@0)
                        atomic_add_ind(8, icnt);                   // index_count (@8)
                        atomic_add_ind(16, icnt);                  // draw_args[0] = indexCount (@16)
                        st_ind(20, make_u32_const(1u));            // draw_args[1] = instanceCount (@20)
                        st_ind(24, zero_const(ValueType::U32));    // draw_args[2] = indexStart (@24)
                        st_ind(28, zero_const(ValueType::U32));    // draw_args[3] = baseVertex (@28)
                        st_ind(32, zero_const(ValueType::U32));    // draw_args[4] = baseInstance (@32)
                    } else if (cname == "air.set_threadgroups_per_grid_mesh_properties" &&
                               bi.ops.size() >= 3u) {
                        // Object stage: `MeshOutIndirectPtr` points directly to `ObjectDispatchHeader` (+0)
                        // matching `CP_EXEC_CS_INDIRECT` (`{gx, gy, gz}` at +0/+4/+8).
                        auto g_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                        if (g_l.size() == 1u && bi.ops.size() >= 4u) {
                            const auto gy = get_lanes(static_cast<uint32_t>(bi.ops[3]));
                            if (!gy.empty()) g_l.push_back(gy[0]);
                            if (bi.ops.size() >= 5u) {
                                const auto gz = get_lanes(static_cast<uint32_t>(bi.ops[4]));
                                if (!gz.empty()) g_l.push_back(gz[0]);
                            }
                        }
                        while (g_l.size() < 3u) g_l.push_back(make_u32_const(1u));
                        const uint32_t ind_ptr = get_mesh_ptr(SysValueKind::MeshOutIndirectPtr);
                        for (uint32_t k = 0u; k < 3u; ++k) {
                            uint32_t a = ind_ptr;
                            if (k > 0u) {
                                Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                pa.operands = {ind_ptr};
                                pa.offset_bytes = static_cast<int32_t>(k * 4u);
                                a = pa.id;
                            }
                            Inst& sg = emit_inst(Op::StoreGlobal, ValueType::Void);
                            sg.operands = {a, g_l[k]};
                        }
                    } else if (cname == "air.set_index_mesh" && bi.ops.size() >= 4u) {
                        const auto ip_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                        const auto vi_l = get_lanes(static_cast<uint32_t>(bi.ops[3]));
                        if (!ip_l.empty() && !vi_l.empty()) {
                            const uint32_t idx_ptr = get_mesh_ptr(SysValueKind::MeshOutIndicesPtr);
                            const uint32_t c4 = make_u32_const(4u);
                            uint32_t off = 0u, dst = 0u;
                            {
                                Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                                ml.operands = {ip_l[0], c4};
                                off = ml.id;
                            }
                            {
                                Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                                pa.operands = {idx_ptr, off};
                                dst = pa.id;
                            }
                            uint32_t v32 = vi_l[0];
                            const uint32_t vty = (static_cast<uint32_t>(bi.ops[3]) < values.size())
                                                     ? values[static_cast<uint32_t>(bi.ops[3])].type_id
                                                     : 0u;
                            if (is_half_type(local_mod.scalar_snap_type(vty))) {
                                Inst& ze = emit_inst(Op::ZExt, ValueType::U32);
                                ze.operands = {v32};
                                v32 = ze.id;
                            }
                            Inst& sg = emit_inst(Op::StoreGlobal, ValueType::Void);
                            sg.operands = {dst, v32};
                        }
                    } else if (cname == "air.set_position_mesh" && bi.ops.size() >= 4u) {
                        const auto vi_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                        auto pos_l = get_lanes(static_cast<uint32_t>(bi.ops[3]));
                        while (pos_l.size() < 4u) pos_l.push_back(zero_const(ValueType::F32));
                        if (!vi_l.empty()) {
                            const uint32_t v_ptr = get_mesh_ptr(SysValueKind::MeshOutVertsPtr);
                            const uint32_t c128 = make_u32_const(128u);
                            uint32_t base = 0u;
                            {
                                Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                                ml.operands = {vi_l[0], c128};
                                const uint32_t off = ml.id;
                                Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                                pa.operands = {v_ptr, off};
                                base = pa.id;
                            }
                            for (uint32_t c = 0u; c < 4u; ++c) {
                                uint32_t a = base;
                                if (c > 0u) {
                                    Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                    pa.operands = {base};
                                    pa.offset_bytes = static_cast<int32_t>(c * 4u);
                                    a = pa.id;
                                }
                                Inst& sg = emit_inst(Op::StoreGlobal, ValueType::Void);
                                sg.operands = {a, pos_l[c]};
                            }
                        }
                    } else if ((cname.rfind("air.set_vertex_data_mesh", 0) == 0 ||
                                cname == "air.set_clip_distance_mesh") &&
                               bi.ops.size() >= 5u) {
                        const bool is_clip = (cname == "air.set_clip_distance_mesh");
                        const auto vi_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                        const auto ai_l = get_lanes(static_cast<uint32_t>(bi.ops[3]));
                        const auto val_l = get_lanes(static_cast<uint32_t>(bi.ops[4]));
                        if (!vi_l.empty() && !val_l.empty()) {
                            const uint32_t v_ptr = get_mesh_ptr(SysValueKind::MeshOutVertsPtr);
                            const uint32_t c128 = make_u32_const(128u);
                            uint32_t base = 0u;
                            {
                                Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                                ml.operands = {vi_l[0], c128};
                                const uint32_t off = ml.id;
                                Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                                pa.operands = {v_ptr, off};
                                base = pa.id;
                            }
                            {
                                Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                pa.operands = {base};
                                pa.offset_bytes = is_clip ? 112 : 16;
                                base = pa.id;
                            }
                            if (!ai_l.empty()) {
                                const uint32_t stride_c = make_u32_const(is_clip ? 4u : 16u);
                                Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                                ml.operands = {ai_l[0], stride_c};
                                const uint32_t aoff = ml.id;
                                Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                                pa.operands = {base, aoff};
                                base = pa.id;
                            }
                            const uint32_t vty = (static_cast<uint32_t>(bi.ops[4]) < values.size())
                                                     ? values[static_cast<uint32_t>(bi.ops[4])].type_id
                                                     : 0u;
                            const uint32_t elem_b = is_half_type(local_mod.scalar_snap_type(vty)) ? 2u : 4u;
                            for (size_t c = 0u; c < val_l.size(); ++c) {
                                uint32_t a = base;
                                if (c > 0u) {
                                    Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                    pa.operands = {base};
                                    pa.offset_bytes = static_cast<int32_t>(c * elem_b);
                                    a = pa.id;
                                }
                                Inst& sg = emit_inst(Op::StoreGlobal, ValueType::Void);
                                sg.operands = {a, val_l[c]};
                            }
                        }
                    } else if (cname.rfind("air.set_primitive_data_mesh", 0) == 0 && bi.ops.size() >= 5u) {
                        const auto pi_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                        const auto ai_l = get_lanes(static_cast<uint32_t>(bi.ops[3]));
                        const auto val_l = get_lanes(static_cast<uint32_t>(bi.ops[4]));
                        if (!pi_l.empty() && !val_l.empty()) {
                            const uint32_t p_ptr = get_mesh_ptr(SysValueKind::MeshOutPrimsPtr);
                            const uint32_t c64 = make_u32_const(64u);
                            uint32_t base = 0u;
                            {
                                Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                                ml.operands = {pi_l[0], c64};
                                const uint32_t off = ml.id;
                                Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                                pa.operands = {p_ptr, off};
                                base = pa.id;
                            }
                            {
                                Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                pa.operands = {base};
                                pa.offset_bytes = 8;
                                base = pa.id;
                            }
                            if (!ai_l.empty()) {
                                const uint32_t c16 = make_u32_const(16u);
                                Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                                ml.operands = {ai_l[0], c16};
                                const uint32_t aoff = ml.id;
                                Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                                pa.operands = {base, aoff};
                                base = pa.id;
                            }
                            const uint32_t vty = (static_cast<uint32_t>(bi.ops[4]) < values.size())
                                                     ? values[static_cast<uint32_t>(bi.ops[4])].type_id
                                                     : 0u;
                            const uint32_t elem_b = is_half_type(local_mod.scalar_snap_type(vty)) ? 2u : 4u;
                            for (size_t c = 0u; c < val_l.size(); ++c) {
                                uint32_t a = base;
                                if (c > 0u) {
                                    Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                    pa.operands = {base};
                                    pa.offset_bytes = static_cast<int32_t>(c * elem_b);
                                    a = pa.id;
                                }
                                Inst& sg = emit_inst(Op::StoreGlobal, ValueType::Void);
                                sg.operands = {a, val_l[c]};
                            }
                        }
                    } else if ((cname.rfind("air.set_viewport_array_index_mesh", 0) == 0 ||
                                cname.rfind("air.set_render_target_array_index_mesh", 0) == 0) &&
                               bi.ops.size() >= 4u) {
                        const bool is_vp = (cname.rfind("air.set_viewport_array_index_mesh", 0) == 0);
                        const auto pi_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                        const auto vl = get_lanes(static_cast<uint32_t>(bi.ops[3]));
                        if (!pi_l.empty() && !vl.empty()) {
                            const uint32_t p_ptr = get_mesh_ptr(SysValueKind::MeshOutPrimsPtr);
                            const uint32_t c64 = make_u32_const(64u);
                            uint32_t dst = 0u;
                            {
                                Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                                ml.operands = {pi_l[0], c64};
                                const uint32_t off = ml.id;
                                Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                                pa.operands = {p_ptr, off};
                                dst = pa.id;
                            }
                            if (is_vp) {
                                Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                pa.operands = {dst};
                                pa.offset_bytes = 4;
                                dst = pa.id;
                            }
                            uint32_t v32 = vl[0];
                            const uint32_t vty = (static_cast<uint32_t>(bi.ops[3]) < values.size())
                                                     ? values[static_cast<uint32_t>(bi.ops[3])].type_id
                                                     : 0u;
                            if (is_half_type(local_mod.scalar_snap_type(vty))) {
                                Inst& ze = emit_inst(Op::ZExt, ValueType::U32);
                                ze.operands = {v32};
                                v32 = ze.id;
                            }
                            Inst& sg = emit_inst(Op::StoreGlobal, ValueType::Void);
                            sg.operands = {dst, v32};
                        }
                    }
                } else if (cname == "air.get_data_pointer_instance_acceleration_structure" &&
                           bi.ops.size() >= 2u) {
                    const auto as_l = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                    if (!as_l.empty()) {
                        Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                        pa.operands = {as_l[0]};
                        pa.offset_bytes = 72; // AccelStructHeader::hw_instances_gpu_va
                        const uint32_t a = pa.id;
                        Inst& ld = emit_inst(Op::LoadGlobal, ValueType::Ptr64);
                        ld.operands = {a};
                        val_lanes[bi.val_id] = {ld.id};
                    } else {
                        val_lanes[bi.val_id] = {zero_const(ValueType::Ptr64)};
                    }
                } else if (cname == "air.get_instance_count_instance_acceleration_structure" &&
                           bi.ops.size() >= 2u) {
                    const auto as_l = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                    if (!as_l.empty()) {
                        Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                        pa.operands = {as_l[0]};
                        pa.offset_bytes = 12;
                        const uint32_t a = pa.id;
                        Inst& ld = emit_inst(Op::LoadGlobal, ValueType::U32);
                        ld.operands = {a};
                        val_lanes[bi.val_id] = {ld.id};
                    } else {
                        val_lanes[bi.val_id] = {zero_const(ValueType::U32)};
                    }
                } else if (cname == "air.get_primitive_acceleration_structure_instance_acceleration_structure" &&
                           bi.ops.size() >= 3u) {
                    const auto as_l = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                    const auto idx_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                    if (!as_l.empty()) {
                        Inst& pa0 = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                        pa0.operands = {as_l[0]};
                        pa0.offset_bytes = 24;
                        const uint32_t pva_addr = pa0.id;
                        Inst& ld0 = emit_inst(Op::LoadGlobal, ValueType::Ptr64);
                        ld0.operands = {pva_addr};
                        uint32_t inst_ptr = ld0.id;
                        if (!idx_l.empty()) {
                            const uint32_t c64 = make_u32_const(64u);
                            Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                            ml.operands = {idx_l[0], c64};
                            const uint32_t ioff = ml.id;
                            Inst& pa1 = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                            pa1.operands = {inst_ptr, ioff};
                            inst_ptr = pa1.id;
                        }
                        Inst& pa2 = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                        pa2.operands = {inst_ptr};
                        pa2.offset_bytes = 48; // BvhInstance::blas_header_va
                        const uint32_t ba = pa2.id;
                        Inst& ld1 = emit_inst(Op::LoadGlobal, ValueType::Ptr64);
                        ld1.operands = {ba};
                        val_lanes[bi.val_id] = {ld1.id};
                    } else {
                        val_lanes[bi.val_id] = {zero_const(ValueType::Ptr64)};
                    }
                } else if (cname.rfind("air.set_buffer_intersection_function_table", 0) == 0 &&
                           bi.ops.size() >= 4u) {
                    // FunctionTableStore full GPU table layout (apple8_engines.cpp):
                    //   @0..15: header[4], @16..263: buffers[31] (u64) -> kGpuTableBuffersOffset = 16.
                    constexpr int32_t kGpuTableBuffersOffset = 16;
                    const auto ift_l = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                    const auto buf_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                    uint32_t buf_va = buf_l.empty() ? zero_const(ValueType::Ptr64) : buf_l[0];
                    uint32_t idx_vid = static_cast<uint32_t>(bi.ops[3]);
                    if (bi.ops.size() >= 5u) {
                        const auto off_l = get_lanes(static_cast<uint32_t>(bi.ops[3]));
                        if (!off_l.empty()) {
                            Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                            pa.operands = {buf_va, off_l[0]};
                            buf_va = pa.id;
                        }
                        idx_vid = static_cast<uint32_t>(bi.ops[4]);
                    }
                    const auto idx_l = get_lanes(idx_vid);
                    if (!ift_l.empty() && !buf_l.empty()) {
                        uint32_t dst = ift_l[0];
                        {
                            Inst& pa0 = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                            pa0.operands = {dst};
                            pa0.offset_bytes = kGpuTableBuffersOffset;
                            dst = pa0.id;
                        }
                        if (!idx_l.empty()) {
                            const uint32_t c8 = make_u32_const(8u);
                            Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                            ml.operands = {idx_l[0], c8};
                            const uint32_t off = ml.id;
                            Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                            pa.operands = {dst, off};
                            dst = pa.id;
                        }
                        Inst& sg = emit_inst(Op::StoreGlobal, ValueType::Void);
                        sg.operands = {dst, buf_va};
                    }
                } else if (cname.rfind("air.intersect.", 0) == 0 && bi.ops.size() >= 6u) {
                    // Primary native Adreno 750 Hardware Ray Tracing (`Op::RayIntersect`, `ray_intersection` 0x0e)
                    // 8-wide quantized HW BVH8 traversal loop over `AccelStructHeader` (128B):
                    //   @4: is_tlas (u32), @64: hw_bvh_gpu_va (ptr64), @72: hw_instances_gpu_va (ptr64),
                    //   @80: hw_node_count (u32), @92: has_hw_bvh8 (u32)
                    //   HwBvh8LeafNode (64B): @0=id, @40=geometry_id, @60=type_flags
                    //   HwBvh8InstanceDesc (128B): @0=blas_bvh_gpu_va, @8=custom_instance_index,
                    //                              @12=sbt_offset_and_flags, @16..60=wto_matrix[12] (3x4 row-major)
                    out_fn->uses_hw_rt = true;

                    auto orig_l = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                    auto dir_l = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                    auto tmin_l = get_lanes(static_cast<uint32_t>(bi.ops[3]));
                    auto tmax_l = get_lanes(static_cast<uint32_t>(bi.ops[4]));
                    auto as_l = get_lanes(static_cast<uint32_t>(bi.ops[5]));
                    while (orig_l.size() < 3u) orig_l.push_back(zero_const(ValueType::F32));
                    while (dir_l.size() < 3u) dir_l.push_back(zero_const(ValueType::F32));
                    const uint32_t tmin_id = tmin_l.empty() ? zero_const(ValueType::F32) : tmin_l[0];
                    const uint32_t tmax_id = tmax_l.empty() ? make_f32_const(1e30f) : tmax_l[0];
                    const uint32_t as_ptr = as_l.empty() ? zero_const(ValueType::Ptr64) : as_l[0];

                    const bool has_inst = (cname.find("instancing") != std::string::npos);
                    const bool has_tri = (cname.find("triangle_data") != std::string::npos);

                    // Compute HW `flags_and_mask = (ray_flags << 4) | ((cull_mask & 0xff) << 16) | 0xf`.
                    uint32_t cull_mask_id = make_u32_const(0xffu);
                    if (has_inst && bi.ops.size() > 6u) {
                        const uint32_t m_vid = static_cast<uint32_t>(bi.ops[6]);
                        const TypeDesc* m_td =
                            (m_vid < values.size()) ? local_mod.get_type(values[m_vid].type_id) : nullptr;
                        if (m_td && m_td->kind == TypeDesc::Kind::Integer) {
                            const auto ml = get_lanes(m_vid);
                            if (!ml.empty()) {
                                const uint32_t m255 = make_u32_const(0xffu);
                                uint32_t m32 = ml[0];
                                if (is_half_type(local_mod.scalar_snap_type(values[m_vid].type_id))) {
                                    Inst& ze = emit_inst(Op::ZExt, ValueType::U32);
                                    ze.operands = {m32};
                                    m32 = ze.id;
                                }
                                Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                an.operands = {m32, m255};
                                cull_mask_id = an.id;
                            }
                        }
                    }
                    uint32_t flags_mask_id = 0u;
                    {
                        const uint32_t c16 = make_u32_const(16u);
                        const uint32_t c0f = make_u32_const(0xfu);
                        Inst& sh = emit_inst(Op::Shl, ValueType::U32);
                        sh.operands = {cull_mask_id, c16};
                        const uint32_t msh = sh.id;
                        Inst& bo = emit_inst(Op::BitOr, ValueType::U32);
                        bo.operands = {msh, c0f};
                        flags_mask_id = bo.id;
                    }

                    // Mutable best-hit accumulators (all initialized for clean miss: type=0, dist=tmax).
                    const uint32_t best_type = next_id++;
                    const uint32_t best_t = next_id++;
                    const uint32_t best_prim = next_id++;
                    const uint32_t best_geom = next_id++;
                    const uint32_t best_inst_idx = next_id++;
                    const uint32_t best_user_inst = next_id++;
                    const uint32_t best_u = next_id++;
                    const uint32_t best_v = next_id++;
                    const uint32_t best_ff = next_id++;
                    auto init_vreg = [&](uint32_t vr, ValueType ty, uint32_t init_val) {
                        Inst& mv = emit_inst(Op::Mov, ty);
                        mv.aux_id = vr;
                        mv.operands = {init_val};
                    };
                    const uint32_t zero_u = zero_const(ValueType::U32);
                    const uint32_t one_u = make_u32_const(1u);
                    const uint32_t two_u = make_u32_const(2u);
                    init_vreg(best_type, ValueType::U32, zero_u);
                    init_vreg(best_t, ValueType::F32, tmax_id);
                    init_vreg(best_prim, ValueType::U32, zero_u);
                    init_vreg(best_geom, ValueType::U32, zero_u);
                    init_vreg(best_inst_idx, ValueType::U32, zero_u);
                    init_vreg(best_user_inst, ValueType::U32, zero_u);
                    init_vreg(best_u, ValueType::F32, zero_const(ValueType::F32));
                    init_vreg(best_v, ValueType::F32, zero_const(ValueType::F32));
                    init_vreg(best_ff, ValueType::U32, zero_u);

                    const uint32_t rt_done_lbl = next_tramp_label++;
                    const uint32_t rt_hdr_chk_lbl = next_tramp_label++;
                    const uint32_t rt_loop_setup_lbl = next_tramp_label++;
                    const uint32_t rt_loop_hdr_lbl = next_tramp_label++;
                    const uint32_t rt_loop_body_lbl = next_tramp_label++;
                    const uint32_t rt_dispatch_lbl = next_tramp_label++;
                    const uint32_t rt_internal_lbl = next_tramp_label++;
                    const uint32_t rt_push_hdr_lbl = next_tramp_label++;
                    const uint32_t rt_push_body_lbl = next_tramp_label++;
                    const uint32_t rt_leaf_lbl = next_tramp_label++;
                    const uint32_t rt_blas_leaf_lbl = next_tramp_label++;
                    const uint32_t rt_tlas_leaf_lbl = next_tramp_label++;
                    const uint32_t rt_tlas_descend_lbl = next_tramp_label++;
                    const uint32_t rt_loop_cont_lbl = next_tramp_label++;

                    // Guard null acceleration structure pointer before dereferencing header.
                    {
                        const uint32_t zptr = zero_const(ValueType::Ptr64);
                        Inst& ne = emit_inst(Op::ICmp, ValueType::U32);
                        ne.comp = static_cast<uint8_t>(CmpPred::Ne);
                        ne.flag = true;
                        ne.operands = {as_ptr, zptr};
                        const uint32_t non_null = ne.id;
                        Inst& cbr = emit_inst(Op::CondBranch, ValueType::Void);
                        cbr.operands = {non_null};
                        cbr.param_index = rt_hdr_chk_lbl;
                        cbr.aux_id = rt_done_lbl;
                    }
                    {
                        Inst& hl = emit_inst(Op::Label, ValueType::Void);
                        hl.aux_id = rt_hdr_chk_lbl;
                    }
                    auto load_hdr = [&](uint32_t hdr_p, int32_t off, ValueType ty) -> uint32_t {
                        uint32_t a = hdr_p;
                        if (off != 0) {
                            Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                            pa.operands = {hdr_p};
                            pa.offset_bytes = off;
                            a = pa.id;
                        }
                        Inst& ld = emit_inst(Op::LoadGlobal, ty);
                        ld.operands = {a};
                        return ld.id;
                    };
                    // Load AccelStructHeader HW BVH8 fields and verify hw_bvh_gpu_va != 0 && hw_node_count != 0.
                    const uint32_t top_hw_bvh_va = load_hdr(as_ptr, 64, ValueType::Ptr64);
                    const uint32_t top_bvh_lo = load_hdr(as_ptr, 64, ValueType::U32);
                    const uint32_t top_bvh_hi = load_hdr(as_ptr, 68, ValueType::U32);
                    const uint32_t top_hw_inst_va = load_hdr(as_ptr, 72, ValueType::Ptr64);
                    const uint32_t top_inst_lo = load_hdr(as_ptr, 72, ValueType::U32);
                    const uint32_t top_inst_hi = load_hdr(as_ptr, 76, ValueType::U32);
                    const uint32_t top_hw_ncnt = load_hdr(as_ptr, 80, ValueType::U32);
                    const uint32_t top_has_hw = load_hdr(as_ptr, 92, ValueType::U32);
                    {
                        Inst& or_va = emit_inst(Op::BitOr, ValueType::U32);
                        or_va.operands = {top_bvh_lo, top_bvh_hi};
                        const uint32_t va_nz_v = or_va.id;
                        Inst& c_va = emit_inst(Op::ICmp, ValueType::U32);
                        c_va.comp = static_cast<uint8_t>(CmpPred::Ne);
                        c_va.flag = true;
                        c_va.operands = {va_nz_v, zero_u};
                        const uint32_t va_ok = c_va.id;
                        Inst& c_nc = emit_inst(Op::ICmp, ValueType::U32);
                        c_nc.comp = static_cast<uint8_t>(CmpPred::Ne);
                        c_nc.flag = true;
                        c_nc.operands = {top_hw_ncnt, zero_u};
                        const uint32_t nc_ok = c_nc.id;
                        Inst& c_hw = emit_inst(Op::ICmp, ValueType::U32);
                        c_hw.comp = static_cast<uint8_t>(CmpPred::Ne);
                        c_hw.flag = true;
                        c_hw.operands = {top_has_hw, zero_u};
                        const uint32_t hw_ok = c_hw.id;
                        Inst& a01 = emit_inst(Op::BitAnd, ValueType::U32);
                        a01.operands = {va_ok, nc_ok};
                        const uint32_t ok01 = a01.id;
                        Inst& a02 = emit_inst(Op::BitAnd, ValueType::U32);
                        a02.operands = {ok01, hw_ok};
                        const uint32_t ready = a02.id;
                        Inst& cbr = emit_inst(Op::CondBranch, ValueType::Void);
                        cbr.operands = {ready};
                        cbr.param_index = rt_loop_setup_lbl;
                        cbr.aux_id = rt_done_lbl;
                    }
                    {
                        Inst& sl = emit_inst(Op::Label, ValueType::Void);
                        sl.aux_id = rt_loop_setup_lbl;
                    }
                    // Unified TLAS + BLAS traversal state (12-entry register-backed HW BVH8 stack).
                    constexpr uint32_t kHwStkCap = 12u;
                    std::array<uint32_t, kHwStkCap> stk_vr{};
                    for (uint32_t s = 0u; s < kHwStkCap; ++s) {
                        stk_vr[s] = next_id++;
                        init_vreg(stk_vr[s], ValueType::U32, zero_u);
                    }
                    const uint32_t sp_vr = next_id++;
                    const uint32_t iter_vr = next_id++;
                    const uint32_t push_k_vr = next_id++;
                    const uint32_t cur_bvh_vr = next_id++;
                    const uint32_t cur_iidx_vr = next_id++;
                    const uint32_t cur_uiid_vr = next_id++;
                    const uint32_t in_blas_vr = next_id++;
                    const uint32_t tlas_mark_vr = next_id++;
                    std::array<uint32_t, 3> ro_vr = {next_id++, next_id++, next_id++};
                    std::array<uint32_t, 3> rd_vr = {next_id++, next_id++, next_id++};
                    init_vreg(sp_vr, ValueType::U32, one_u); // root node 0 pre-pushed in stk_vr[0]
                    init_vreg(iter_vr, ValueType::U32, zero_u);
                    init_vreg(push_k_vr, ValueType::U32, zero_u);
                    init_vreg(cur_bvh_vr, ValueType::Ptr64, top_hw_bvh_va);
                    init_vreg(cur_iidx_vr, ValueType::U32, zero_u);
                    init_vreg(cur_uiid_vr, ValueType::U32, zero_u);
                    init_vreg(in_blas_vr, ValueType::U32, zero_u);
                    init_vreg(tlas_mark_vr, ValueType::U32, zero_u);
                    for (uint32_t k = 0u; k < 3u; ++k) {
                        init_vreg(ro_vr[k], ValueType::F32, orig_l[k]);
                        init_vreg(rd_vr[k], ValueType::F32, dir_l[k]);
                    }
                    auto cond_push_child = [&](uint32_t child_id, uint32_t cond_id) {
                        const uint32_t ccap = make_u32_const(kHwStkCap);
                        Inst& lt = emit_inst(Op::ICmp, ValueType::U32);
                        lt.comp = static_cast<uint8_t>(CmpPred::Lt);
                        lt.flag = true;
                        lt.operands = {sp_vr, ccap};
                        const uint32_t room = lt.id;
                        uint32_t push_ok = room;
                        if (cond_id != 0u) {
                            Inst& ok_i = emit_inst(Op::BitAnd, ValueType::U32);
                            ok_i.operands = {cond_id, room};
                            push_ok = ok_i.id;
                        }
                        for (uint32_t s = 0u; s < kHwStkCap; ++s) {
                            const uint32_t sc = make_u32_const(s);
                            Inst& eq = emit_inst(Op::ICmp, ValueType::U32);
                            eq.comp = static_cast<uint8_t>(CmpPred::Eq);
                            eq.flag = true;
                            eq.operands = {sp_vr, sc};
                            const uint32_t m0 = eq.id;
                            Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                            an.operands = {m0, push_ok};
                            const uint32_t m = an.id;
                            Inst& old_m = emit_inst(Op::Mov, ValueType::U32);
                            old_m.operands = {stk_vr[s]};
                            const uint32_t ov = old_m.id;
                            Inst& sl = emit_inst(Op::Select, ValueType::U32);
                            sl.operands = {m, child_id, ov};
                            init_vreg(stk_vr[s], ValueType::U32, sl.id);
                        }
                        Inst& sp1 = emit_inst(Op::IAdd, ValueType::U32);
                        sp1.operands = {sp_vr, one_u};
                        const uint32_t sp_inc = sp1.id;
                        Inst& old_sp = emit_inst(Op::Mov, ValueType::U32);
                        old_sp.operands = {sp_vr};
                        const uint32_t ov_sp = old_sp.id;
                        Inst& sps = emit_inst(Op::Select, ValueType::U32);
                        sps.operands = {push_ok, sp_inc, ov_sp};
                        init_vreg(sp_vr, ValueType::U32, sps.id);
                    };
                    {
                        Inst& br = emit_inst(Op::Branch, ValueType::Void);
                        br.aux_id = rt_loop_hdr_lbl;
                    }
                    // Traversal loop header: while (sp > 0 && iter < 512)
                    {
                        Inst& hl = emit_inst(Op::Label, ValueType::Void);
                        hl.aux_id = rt_loop_hdr_lbl;
                    }
                    {
                        const uint32_t lim512 = make_u32_const(512u);
                        Inst& c1 = emit_inst(Op::ICmp, ValueType::U32);
                        c1.comp = static_cast<uint8_t>(CmpPred::Gt);
                        c1.flag = true;
                        c1.operands = {sp_vr, zero_u};
                        const uint32_t sp_ok = c1.id;
                        Inst& c2 = emit_inst(Op::ICmp, ValueType::U32);
                        c2.comp = static_cast<uint8_t>(CmpPred::Lt);
                        c2.flag = true;
                        c2.operands = {iter_vr, lim512};
                        const uint32_t it_ok = c2.id;
                        Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                        an.operands = {sp_ok, it_ok};
                        const uint32_t go = an.id;
                        Inst& cbr = emit_inst(Op::CondBranch, ValueType::Void);
                        cbr.operands = {go};
                        cbr.param_index = rt_loop_body_lbl;
                        cbr.aux_id = rt_done_lbl;
                    }
                    // Traversal loop body
                    {
                        Inst& bl = emit_inst(Op::Label, ValueType::Void);
                        bl.aux_id = rt_loop_body_lbl;
                    }
                    {
                        Inst& ni = emit_inst(Op::IAdd, ValueType::U32);
                        ni.operands = {iter_vr, one_u};
                        init_vreg(iter_vr, ValueType::U32, ni.id);
                    }
                    // If we finished a BLAS subtree (in_blas != 0 && sp <= tlas_mark), restore TLAS + world ray.
                    {
                        Inst& ib = emit_inst(Op::ICmp, ValueType::U32);
                        ib.comp = static_cast<uint8_t>(CmpPred::Ne);
                        ib.flag = true;
                        ib.operands = {in_blas_vr, zero_u};
                        const uint32_t is_ib = ib.id;
                        Inst& le = emit_inst(Op::ICmp, ValueType::U32);
                        le.comp = static_cast<uint8_t>(CmpPred::Le);
                        le.flag = true;
                        le.operands = {sp_vr, tlas_mark_vr};
                        const uint32_t at_mark = le.id;
                        Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                        an.operands = {is_ib, at_mark};
                        const uint32_t restore = an.id;

                        auto cond_restore = [&](uint32_t vr, ValueType ty, uint32_t rest_val) {
                            Inst& om = emit_inst(Op::Mov, ty);
                            om.operands = {vr};
                            const uint32_t ov = om.id;
                            Inst& sl = emit_inst(Op::Select, ty);
                            sl.operands = {restore, rest_val, ov};
                            init_vreg(vr, ty, sl.id);
                        };
                        cond_restore(cur_bvh_vr, ValueType::Ptr64, top_hw_bvh_va);
                        cond_restore(in_blas_vr, ValueType::U32, zero_u);
                        for (uint32_t k = 0u; k < 3u; ++k) {
                            cond_restore(ro_vr[k], ValueType::F32, orig_l[k]);
                            cond_restore(rd_vr[k], ValueType::F32, dir_l[k]);
                        }
                    }
                    // Pop cur_node = stk_vr[--sp]
                    uint32_t new_sp = 0u;
                    {
                        Inst& sb = emit_inst(Op::ISub, ValueType::U32);
                        sb.operands = {sp_vr, one_u};
                        new_sp = sb.id;
                        init_vreg(sp_vr, ValueType::U32, new_sp);
                    }
                    uint32_t cur_node = stk_vr[0];
                    for (uint32_t s = 1u; s < kHwStkCap; ++s) {
                        const uint32_t sc = make_u32_const(s);
                        Inst& eq = emit_inst(Op::ICmp, ValueType::U32);
                        eq.comp = static_cast<uint8_t>(CmpPred::Eq);
                        eq.flag = true;
                        eq.operands = {new_sp, sc};
                        const uint32_t m = eq.id;
                        Inst& sl = emit_inst(Op::Select, ValueType::U32);
                        sl.operands = {m, stk_vr[s], cur_node};
                        cur_node = sl.id;
                    }
                    // Emit native Adreno 750 `Op::RayIntersect` (`ray_intersection`, 0x0e)!
                    const size_t ri_idx = out_fn->insts.size();
                    const uint32_t ri_id = emit_inst(Op::RayIntersect, ValueType::U32).id;
                    out_fn->insts[ri_idx].operands = {
                        cur_bvh_vr, cur_node,
                        ro_vr[0], ro_vr[1], ro_vr[2], tmin_id,
                        rd_vr[0], rd_vr[1], rd_vr[2], best_t,
                        flags_mask_id};
                    std::array<uint32_t, 5> rdefs{};
                    for (uint8_t c = 0u; c < 5u; ++c) {
                        Inst& mv = emit_inst(Op::Mov, ValueType::U32);
                        mv.operands = {ri_id};
                        rdefs[c] = mv.id;
                    }
                    out_fn->insts[ri_idx].vector_defs = {rdefs[0], rdefs[1], rdefs[2], rdefs[3]};
                    out_fn->insts[ri_idx].vector_def4 = rdefs[4];
                    const uint32_t status_v = rdefs[0];

                    // Adreno 750 `ray_intersection` (`0x0e`) hardware status decoding:
                    //   intersection_count = (status >> 4) & 0xfu (0..8)
                    //   bit 9 = LEAF (`kHwIsectLeaf`): HW still sets bit 9 on a leaf MISS with count == 0!
                    // Guard BOTH internal-node child pushing and BLAS/TLAS leaf handling with `intersection_count != 0`.
                    uint32_t isect_cnt = 0u;
                    {
                        const uint32_t c4 = make_u32_const(4u);
                        const uint32_t c0f = make_u32_const(0xfu);
                        Inst& sh = emit_inst(Op::Shr, ValueType::U32);
                        sh.operands = {status_v, c4};
                        const uint32_t shifted = sh.id;
                        Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                        an.operands = {shifted, c0f};
                        isect_cnt = an.id;
                    }
                    {
                        Inst& nz = emit_inst(Op::ICmp, ValueType::U32);
                        nz.comp = static_cast<uint8_t>(CmpPred::Ne);
                        nz.flag = true;
                        nz.operands = {isect_cnt, zero_u};
                        const uint32_t has_isect = nz.id;
                        Inst& cbr = emit_inst(Op::CondBranch, ValueType::Void);
                        cbr.operands = {has_isect};
                        cbr.param_index = rt_dispatch_lbl;
                        cbr.aux_id = rt_loop_cont_lbl;
                    }
                    {
                        Inst& dl = emit_inst(Op::Label, ValueType::Void);
                        dl.aux_id = rt_dispatch_lbl;
                    }
                    // Dispatch (`isect_cnt != 0`): leaf hit (`status & (1<<9)`) vs internal node (`1..8` children).
                    {
                        const uint32_t leaf_bit = make_u32_const(1u << 9);
                        Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                        an.operands = {status_v, leaf_bit};
                        const uint32_t lb = an.id;
                        Inst& ne = emit_inst(Op::ICmp, ValueType::U32);
                        ne.comp = static_cast<uint8_t>(CmpPred::Ne);
                        ne.flag = true;
                        ne.operands = {lb, zero_u};
                        const uint32_t is_leaf = ne.id;
                        Inst& cbr = emit_inst(Op::CondBranch, ValueType::Void);
                        cbr.operands = {is_leaf};
                        cbr.param_index = rt_leaf_lbl;
                        cbr.aux_id = rt_internal_lbl;
                    }
                    // Internal node (`(status & (1<<9)) == 0`, `isect_cnt` in `1..8`):
                    //   base_child_id  = rdefs[1]
                    //   packed_offsets = rdefs[3] (bits [31:8] hold up to 8 packed 3-bit offsets, front-to-back)
                    // Push `k = min(isect_cnt, 8) - 1` down to `0` so nearest child (`k = 0`) sits on top of stack!
                    {
                        Inst& il = emit_inst(Op::Label, ValueType::Void);
                        il.aux_id = rt_internal_lbl;
                    }
                    {
                        const uint32_t c8 = make_u32_const(8u);
                        Inst& gt8 = emit_inst(Op::ICmp, ValueType::U32);
                        gt8.comp = static_cast<uint8_t>(CmpPred::Gt);
                        gt8.flag = true;
                        gt8.operands = {isect_cnt, c8};
                        const uint32_t clamp_c = gt8.id;
                        Inst& sel8 = emit_inst(Op::Select, ValueType::U32);
                        sel8.operands = {clamp_c, c8, isect_cnt};
                        init_vreg(push_k_vr, ValueType::U32, sel8.id);
                        Inst& br = emit_inst(Op::Branch, ValueType::Void);
                        br.aux_id = rt_push_hdr_lbl;
                    }
                    {
                        Inst& ph = emit_inst(Op::Label, ValueType::Void);
                        ph.aux_id = rt_push_hdr_lbl;
                    }
                    {
                        Inst& gt0 = emit_inst(Op::ICmp, ValueType::U32);
                        gt0.comp = static_cast<uint8_t>(CmpPred::Gt);
                        gt0.flag = true;
                        gt0.operands = {push_k_vr, zero_u};
                        const uint32_t more = gt0.id;
                        Inst& cbr = emit_inst(Op::CondBranch, ValueType::Void);
                        cbr.operands = {more};
                        cbr.param_index = rt_push_body_lbl;
                        cbr.aux_id = rt_loop_cont_lbl;
                    }
                    {
                        Inst& pb = emit_inst(Op::Label, ValueType::Void);
                        pb.aux_id = rt_push_body_lbl;
                    }
                    {
                        Inst& sub1 = emit_inst(Op::ISub, ValueType::U32);
                        sub1.operands = {push_k_vr, one_u};
                        const uint32_t k_cur = sub1.id;
                        init_vreg(push_k_vr, ValueType::U32, k_cur);

                        const uint32_t c3 = make_u32_const(3u);
                        const uint32_t c8 = make_u32_const(8u);
                        const uint32_t c7 = make_u32_const(7u);
                        Inst& mul3 = emit_inst(Op::IMul, ValueType::U32);
                        mul3.operands = {k_cur, c3};
                        const uint32_t k3 = mul3.id;
                        Inst& add8 = emit_inst(Op::IAdd, ValueType::U32);
                        add8.operands = {k3, c8};
                        const uint32_t shift_id = add8.id;

                        Inst& sh = emit_inst(Op::Shr, ValueType::U32);
                        sh.operands = {rdefs[3], shift_id};
                        const uint32_t shifted = sh.id;
                        Inst& m7 = emit_inst(Op::BitAnd, ValueType::U32);
                        m7.operands = {shifted, c7};
                        const uint32_t off3 = m7.id;
                        Inst& cid = emit_inst(Op::IAdd, ValueType::U32);
                        cid.operands = {rdefs[1], off3};
                        const uint32_t child_id = cid.id;

                        cond_push_child(child_id, 0u);

                        Inst& br = emit_inst(Op::Branch, ValueType::Void);
                        br.aux_id = rt_push_hdr_lbl;
                    }
                    // Leaf hit: distinguish TLAS instance leaf (`status & (1<<8)`) vs BLAS geometry leaf.
                    {
                        Inst& ll = emit_inst(Op::Label, ValueType::Void);
                        ll.aux_id = rt_leaf_lbl;
                    }
                    {
                        const uint32_t tlas_bit = make_u32_const(1u << 8);
                        Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                        an.operands = {status_v, tlas_bit};
                        const uint32_t tb = an.id;
                        Inst& ne = emit_inst(Op::ICmp, ValueType::U32);
                        ne.comp = static_cast<uint8_t>(CmpPred::Ne);
                        ne.flag = true;
                        ne.operands = {tb, zero_u};
                        const uint32_t is_tlas_leaf = ne.id;
                        Inst& cbr = emit_inst(Op::CondBranch, ValueType::Void);
                        cbr.operands = {is_tlas_leaf};
                        cbr.param_index = rt_tlas_leaf_lbl;
                        cbr.aux_id = rt_blas_leaf_lbl;
                    }
                    // BLAS leaf hit: r1=primitive_id, r2=hit_t(f32), r3=bary_u(f32), r4=bary_v(f32),
                    // geometry_id loaded from `cur_bvh_vr + cur_node * 64 + 40`.
                    {
                        Inst& bl = emit_inst(Op::Label, ValueType::Void);
                        bl.aux_id = rt_blas_leaf_lbl;
                    }
                    {
                        uint32_t hit_t = 0u, hit_u = 0u, hit_v = 0u;
                        {
                            Inst& m = emit_inst(Op::Mov, ValueType::F32);
                            m.operands = {rdefs[2]};
                            hit_t = m.id;
                        }
                        {
                            Inst& m = emit_inst(Op::Mov, ValueType::F32);
                            m.operands = {rdefs[3]};
                            hit_u = m.id;
                        }
                        {
                            Inst& m = emit_inst(Op::Mov, ValueType::F32);
                            m.operands = {rdefs[4]};
                            hit_v = m.id;
                        }
                        // Guard tmin <= hit_t < best_t
                        uint32_t closer = 0u;
                        {
                            Inst& ge = emit_inst(Op::FCmp, ValueType::U32);
                            ge.comp = static_cast<uint8_t>(CmpPred::Ge);
                            ge.operands = {hit_t, tmin_id};
                            const uint32_t ge_min = ge.id;
                            Inst& lt = emit_inst(Op::FCmp, ValueType::U32);
                            lt.comp = static_cast<uint8_t>(CmpPred::Lt);
                            lt.operands = {hit_t, best_t};
                            const uint32_t lt_max = lt.id;
                            Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                            an.operands = {ge_min, lt_max};
                            closer = an.id;
                        }
                        // Load geometry_id from HwBvh8LeafNode::geometry_id (offset 40 inside 64B node).
                        uint32_t geom_id = zero_u;
                        {
                            const uint32_t c64 = make_u32_const(64u);
                            Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                            ml.operands = {cur_node, c64};
                            const uint32_t noff = ml.id;
                            Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                            pa.operands = {cur_bvh_vr, noff};
                            const uint32_t nptr = pa.id;
                            geom_id = load_hdr(nptr, 40, ValueType::U32);
                        }
                        // hit_type = (status & kHwIsectAabb) ? 2 (bounding_box) : 1 (triangle)
                        uint32_t hit_type = one_u;
                        {
                            const uint32_t aabb_bit = make_u32_const(1u << 11);
                            Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                            an.operands = {status_v, aabb_bit};
                            const uint32_t ab = an.id;
                            Inst& ne = emit_inst(Op::ICmp, ValueType::U32);
                            ne.comp = static_cast<uint8_t>(CmpPred::Ne);
                            ne.flag = true;
                            ne.operands = {ab, zero_u};
                            const uint32_t is_aabb = ne.id;
                            Inst& sl = emit_inst(Op::Select, ValueType::U32);
                            sl.operands = {is_aabb, two_u, one_u};
                            hit_type = sl.id;
                        }
                        // front_facing = !(status & kHwIsectBackFace)
                        uint32_t ff_b = one_u;
                        {
                            const uint32_t bf_bit = make_u32_const(1u << 12);
                            Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                            an.operands = {status_v, bf_bit};
                            const uint32_t bf = an.id;
                            Inst& eq = emit_inst(Op::ICmp, ValueType::U32);
                            eq.comp = static_cast<uint8_t>(CmpPred::Eq);
                            eq.flag = true;
                            eq.operands = {bf, zero_u};
                            ff_b = eq.id;
                        }
                        auto cond_upd = [&](uint32_t vr, ValueType ty, uint32_t new_v) {
                            Inst& om = emit_inst(Op::Mov, ty);
                            om.operands = {vr};
                            const uint32_t ov = om.id;
                            Inst& sl = emit_inst(Op::Select, ty);
                            sl.operands = {closer, new_v, ov};
                            init_vreg(vr, ty, sl.id);
                        };
                        cond_upd(best_type, ValueType::U32, hit_type);
                        cond_upd(best_t, ValueType::F32, hit_t);
                        cond_upd(best_prim, ValueType::U32, rdefs[1]);
                        cond_upd(best_geom, ValueType::U32, geom_id);
                        cond_upd(best_inst_idx, ValueType::U32, cur_iidx_vr);
                        cond_upd(best_user_inst, ValueType::U32, cur_uiid_vr);
                        cond_upd(best_u, ValueType::F32, hit_u);
                        cond_upd(best_v, ValueType::F32, hit_v);
                        cond_upd(best_ff, ValueType::U32, ff_b);

                        Inst& br = emit_inst(Op::Branch, ValueType::Void);
                        br.aux_id = rt_loop_cont_lbl;
                    }
                    // TLAS instance leaf: r1 = instance_index into HwBvh8InstanceDesc[] (stride 128B).
                    {
                        Inst& tl = emit_inst(Op::Label, ValueType::Void);
                        tl.aux_id = rt_tlas_leaf_lbl;
                    }
                    uint32_t tlas_iptr = zero_const(ValueType::Ptr64);
                    uint32_t blas_bvh_va = zero_const(ValueType::Ptr64);
                    {
                        const uint32_t c128 = make_u32_const(128u);
                        const uint32_t ccap = make_u32_const(kHwStkCap);
                        Inst& or_iv = emit_inst(Op::BitOr, ValueType::U32);
                        or_iv.operands = {top_inst_lo, top_inst_hi};
                        const uint32_t iv_nz = or_iv.id;
                        Inst& c_iv = emit_inst(Op::ICmp, ValueType::U32);
                        c_iv.comp = static_cast<uint8_t>(CmpPred::Ne);
                        c_iv.flag = true;
                        c_iv.operands = {iv_nz, zero_u};
                        const uint32_t iv_ok = c_iv.id;
                        Inst& c_sp = emit_inst(Op::ICmp, ValueType::U32);
                        c_sp.comp = static_cast<uint8_t>(CmpPred::Lt);
                        c_sp.flag = true;
                        c_sp.operands = {sp_vr, ccap};
                        const uint32_t sp_room = c_sp.id;
                        Inst& ml = emit_inst(Op::IMul, ValueType::U32);
                        ml.operands = {rdefs[1], c128};
                        const uint32_t ioff = ml.id;
                        Inst& pa = emit_inst(Op::PtrAdd, ValueType::Ptr64);
                        pa.operands = {top_hw_inst_va, ioff};
                        tlas_iptr = pa.id;
                        Inst& can0 = emit_inst(Op::BitAnd, ValueType::U32);
                        can0.operands = {iv_ok, sp_room};
                        const uint32_t can_read = can0.id;
                        Inst& cbr = emit_inst(Op::CondBranch, ValueType::Void);
                        cbr.operands = {can_read};
                        cbr.param_index = rt_tlas_descend_lbl;
                        cbr.aux_id = rt_loop_cont_lbl;
                    }
                    {
                        Inst& dl = emit_inst(Op::Label, ValueType::Void);
                        dl.aux_id = rt_tlas_descend_lbl;
                    }
                    {
                        blas_bvh_va = load_hdr(tlas_iptr, 0, ValueType::Ptr64);
                        const uint32_t b_lo = load_hdr(tlas_iptr, 0, ValueType::U32);
                        const uint32_t b_hi = load_hdr(tlas_iptr, 4, ValueType::U32);
                        const uint32_t user_iid = load_hdr(tlas_iptr, 8, ValueType::U32);
                        Inst& bor = emit_inst(Op::BitOr, ValueType::U32);
                        bor.operands = {b_lo, b_hi};
                        const uint32_t b_nz = bor.id;
                        Inst& c_bv = emit_inst(Op::ICmp, ValueType::U32);
                        c_bv.comp = static_cast<uint8_t>(CmpPred::Ne);
                        c_bv.flag = true;
                        c_bv.operands = {b_nz, zero_u};
                        const uint32_t blas_ok = c_bv.id;

                        // Transform world ray (orig_l, dir_l) by wto_matrix[12] at offsets 16..60 (3x4 row-major).
                        std::array<uint32_t, 3> obj_o{}, obj_d{};
                        for (uint32_t r = 0u; r < 3u; ++r) {
                            const int32_t row_off = 16 + static_cast<int32_t>(r * 16u);
                            const uint32_t m0 = load_hdr(tlas_iptr, row_off + 0, ValueType::F32);
                            const uint32_t m1 = load_hdr(tlas_iptr, row_off + 4, ValueType::F32);
                            const uint32_t m2 = load_hdr(tlas_iptr, row_off + 8, ValueType::F32);
                            const uint32_t m3 = load_hdr(tlas_iptr, row_off + 12, ValueType::F32);
                            Inst& o0 = emit_inst(Op::FMad, ValueType::F32);
                            o0.operands = {m0, orig_l[0], m3};
                            const uint32_t to0 = o0.id;
                            Inst& o1 = emit_inst(Op::FMad, ValueType::F32);
                            o1.operands = {m1, orig_l[1], to0};
                            const uint32_t to1 = o1.id;
                            Inst& o2 = emit_inst(Op::FMad, ValueType::F32);
                            o2.operands = {m2, orig_l[2], to1};
                            obj_o[r] = o2.id;

                            Inst& d0 = emit_inst(Op::FMul, ValueType::F32);
                            d0.operands = {m0, dir_l[0]};
                            const uint32_t td0 = d0.id;
                            Inst& d1 = emit_inst(Op::FMad, ValueType::F32);
                            d1.operands = {m1, dir_l[1], td0};
                            const uint32_t td1 = d1.id;
                            Inst& d2 = emit_inst(Op::FMad, ValueType::F32);
                            d2.operands = {m2, dir_l[2], td1};
                            obj_d[r] = d2.id;
                        }
                        auto cond_descend = [&](uint32_t vr, ValueType ty, uint32_t new_v) {
                            Inst& om = emit_inst(Op::Mov, ty);
                            om.operands = {vr};
                            const uint32_t ov = om.id;
                            Inst& sl = emit_inst(Op::Select, ty);
                            sl.operands = {blas_ok, new_v, ov};
                            init_vreg(vr, ty, sl.id);
                        };
                        cond_descend(tlas_mark_vr, ValueType::U32, sp_vr);
                        cond_descend(in_blas_vr, ValueType::U32, one_u);
                        cond_descend(cur_bvh_vr, ValueType::Ptr64, blas_bvh_va);
                        cond_descend(cur_iidx_vr, ValueType::U32, rdefs[1]);
                        cond_descend(cur_uiid_vr, ValueType::U32, user_iid);
                        for (uint32_t r = 0u; r < 3u; ++r) {
                            cond_descend(ro_vr[r], ValueType::F32, obj_o[r]);
                            cond_descend(rd_vr[r], ValueType::F32, obj_d[r]);
                        }
                        // Push BLAS root node 0 iff blas_ok != 0.
                        cond_push_child(zero_u, blas_ok);

                        Inst& br = emit_inst(Op::Branch, ValueType::Void);
                        br.aux_id = rt_loop_cont_lbl;
                    }
                    {
                        Inst& cl = emit_inst(Op::Label, ValueType::Void);
                        cl.aux_id = rt_loop_cont_lbl;
                        Inst& br = emit_inst(Op::Branch, ValueType::Void);
                        br.aux_id = rt_loop_hdr_lbl;
                    }
                    {
                        Inst& dl = emit_inst(Op::Label, ValueType::Void);
                        dl.aux_id = rt_done_lbl;
                    }
                    // Map traversal outputs onto the exact struct lanes of this `air.intersect.*` permutation!
                    const std::vector<ValueType> rtypes = local_mod.flat_lane_types(bi.type_id);
                    std::vector<uint32_t> res(rtypes.size(), 0u);
                    for (size_t l = 0u; l < rtypes.size(); ++l) res[l] = zero_const(rtypes[l]);
                    // Standard Apple AIR intersect result layout:
                    // [0]=type(i32), [1]=distance(f32), [2]=primitive_id(i32), [3]=geometry_id(i32),
                    // [4]=prim_data(ptr64), [if inst: 5=inst_id, 6=user_inst_id],
                    // [if tri: +0=bary_u(f32), +1=bary_v(f32), +2=front_facing(i1)]
                    if (res.size() > 0u) res[0] = best_type;
                    if (res.size() > 1u) res[1] = best_t;
                    if (res.size() > 2u) res[2] = best_prim;
                    if (res.size() > 3u) res[3] = best_geom;
                    size_t off = 5u;
                    if (has_inst) {
                        if (off < res.size()) res[off] = best_inst_idx;
                        if (off + 1u < res.size()) res[off + 1u] = best_user_inst;
                        off += 2u;
                    }
                    if (has_tri) {
                        if (off < res.size() && rtypes[off] == ValueType::F32) res[off] = best_u;
                        if (off + 1u < res.size() && rtypes[off + 1u] == ValueType::F32) res[off + 1u] = best_v;
                        if (off + 2u < res.size()) res[off + 2u] = best_ff;
                    }
                    val_lanes[bi.val_id] = std::move(res);
                } else if (cname == "llvm.agx2.cluster.num") {
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    val_lanes[bi.val_id] = {zero_const(st)};
                } else if (cname == "llvm.agx3.edgecheck") {
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    Inst& c = emit_inst(Op::ConstU32, is_half_type(st) ? ValueType::U16 : ValueType::U32);
                    c.imm_bits = 1u;
                    val_lanes[bi.val_id] = {c.id};
                } else if ((cname.rfind("llvm.agx2.device.load", 0) == 0 ||
                            cname.rfind("llvm.agx3.load.with.emask.global", 0) == 0) &&
                           bi.ops.size() >= 2u) {
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    const uint32_t out_lanes = std::max(1u, local_mod.flat_lanes(bi.type_id));
                    const auto pl = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                    const uint32_t eb = is_half_type(st) ? 2u : 4u;
                    std::vector<uint32_t> res(out_lanes, zero_const(st));
                    if (!pl.empty()) {
                        for (uint32_t k = 0u; k < out_lanes; ++k) {
                            uint32_t a = pl[0];
                            if (k > 0u) {
                                Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                pa.operands = {pl[0]};
                                pa.offset_bytes = static_cast<int32_t>(k * eb);
                                a = pa.id;
                            }
                            Inst& ld = emit_inst(Op::LoadGlobal, st);
                            ld.operands = {a};
                            res[k] = ld.id;
                        }
                    }
                    val_lanes[bi.val_id] = std::move(res);
                } else if (cname.rfind("llvm.agx3.store.with.emask.global", 0) == 0 && bi.ops.size() >= 3u) {
                    const auto vl = get_lanes(static_cast<uint32_t>(bi.ops[1]));
                    const auto pl = get_lanes(static_cast<uint32_t>(bi.ops[2]));
                    if (!vl.empty() && !pl.empty()) {
                        const uint32_t vty = (static_cast<uint32_t>(bi.ops[1]) < values.size())
                                                 ? values[static_cast<uint32_t>(bi.ops[1])].type_id
                                                 : 0u;
                        const uint32_t eb = is_half_type(local_mod.scalar_snap_type(vty)) ? 2u : 4u;
                        for (size_t k = 0u; k < vl.size(); ++k) {
                            uint32_t a = pl[0];
                            if (k > 0u) {
                                Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                pa.operands = {pl[0]};
                                pa.offset_bytes = static_cast<int32_t>(k * eb);
                                a = pa.id;
                            }
                            Inst& sg = emit_inst(Op::StoreGlobal, ValueType::Void);
                            sg.operands = {a, vl[k]};
                        }
                    }
                } else if (cname == "air.discard_fragment") {
                    emit_inst(Op::Discard, ValueType::Void);
                    out_fn->uses_kill = true;
                } else {
                    const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                    const uint32_t out_lanes = std::max(1u, local_mod.flat_lanes(bi.type_id));
                    const auto a0 = bi.ops.size() > 1 ? get_lanes(static_cast<uint32_t>(bi.ops[1])) : std::vector<uint32_t>{};
                    const auto a1 = bi.ops.size() > 2 ? get_lanes(static_cast<uint32_t>(bi.ops[2])) : std::vector<uint32_t>{};
                    const auto a2 = bi.ops.size() > 3 ? get_lanes(static_cast<uint32_t>(bi.ops[3])) : std::vector<uint32_t>{};
                    auto lane_or_zero = [&](const std::vector<uint32_t>& v, size_t k) -> uint32_t {
                        if (k < v.size()) return v[k];
                        if (!v.empty()) return v.back();
                        return zero_const(st);
                    };
                    auto make_fconst = [&](float fv) -> uint32_t {
                        return make_fp_const(st, fv);
                    };
                    auto emit_imin_imax = [&](uint32_t lhs, uint32_t rhs, bool is_max, bool is_u, ValueType ity) -> uint32_t {
                        uint32_t cmp_id = 0u;
                        {
                            Inst& cmp = emit_inst(Op::ICmp, ity);
                            cmp.comp = static_cast<uint8_t>(is_max ? CmpPred::Gt : CmpPred::Lt);
                            cmp.flag = is_u;
                            cmp.operands = {lhs, rhs};
                            cmp_id = cmp.id;
                        }
                        Inst& sel = emit_inst(Op::Select, ity);
                        sel.operands = {cmp_id, lhs, rhs};
                        return sel.id;
                    };
                    auto to_f32 = [&](uint32_t v, ValueType vty) -> uint32_t {
                        if (vty == ValueType::F16) {
                            Inst& ex = emit_inst(Op::FPExt, ValueType::F32);
                            ex.operands = {v};
                            return ex.id;
                        }
                        return v;
                    };
                    auto from_f32 = [&](uint32_t v, ValueType dty) -> uint32_t {
                        if (dty == ValueType::F16) {
                            Inst& tr = emit_inst(Op::FPTrunc, ValueType::F16);
                            tr.operands = {v};
                            return tr.id;
                        }
                        return v;
                    };

                    const bool is_fmax3 = cname.find("fmax3") != std::string::npos;
                    const bool is_fmin3 = cname.find("fmin3") != std::string::npos;
                    const bool is_fmedian3 = cname.find("fmedian3") != std::string::npos;
                    const bool is_int_3way =
                        (cname.rfind("air.min3.", 0) == 0 || cname.rfind("air.max3.", 0) == 0 ||
                         cname.rfind("air.median3.", 0) == 0) &&
                        !is_float_type(st);
                    const bool is_fma =
                        cname.find(".fma.") != std::string::npos || cname == "air.fma" ||
                        cname.find("fast_fma.") != std::string::npos || cname == "air.fast_fma" ||
                        cname.find("fmuladd") != std::string::npos;

                    if (cname == "air.is_uniform" || cname.rfind("air.is_uniform.", 0) == 0) {
                        // Conservative runtime-safe uniform query (1 iff operand is statically constant).
                        bool is_const = false;
                        if (bi.ops.size() >= 2u) {
                            std::vector<uint64_t> ci;
                            if (resolve_const_ints(static_cast<uint32_t>(bi.ops[1]), &ci) && !ci.empty()) {
                                is_const = true;
                            }
                        }
                        const uint32_t uval = is_const ? 1u : 0u;
                        Inst& ci = emit_inst(Op::ConstU32, is_half_type(st) ? ValueType::U16 : ValueType::U32);
                        ci.imm_bits = uval;
                        val_lanes[bi.val_id] = {ci.id};
                        record_const_int_lanes(bi.val_id, bi.type_id, {static_cast<uint64_t>(uval)});
                    } else if (cname == "air.get_local_linear_id" ||
                               cname.rfind("air.get_local_linear_id.", 0) == 0) {
                        Inst& sv = emit_inst(Op::SysValue, ValueType::U32);
                        sv.sysval = SysValueKind::LocalIndex;
                        uint32_t r = sv.id;
                        if (is_half_type(st)) {
                            Inst& tr = emit_inst(Op::ITrunc, st);
                            tr.operands = {r};
                            r = tr.id;
                        }
                        val_lanes[bi.val_id] = {r};
                    } else if (cname == "air.get_local_size" || cname.rfind("air.get_local_size.", 0) == 0 ||
                               cname == "air.get_group_id" || cname.rfind("air.get_group_id.", 0) == 0 ||
                               cname == "air.get_global_id" || cname.rfind("air.get_global_id.", 0) == 0 ||
                               cname == "air.get_local_id" || cname.rfind("air.get_local_id.", 0) == 0 ||
                               cname == "air.get_global_size" || cname.rfind("air.get_global_size.", 0) == 0) {
                        SysValueKind svx = SysValueKind::LocalSizeX;
                        SysValueKind svy = SysValueKind::LocalSizeY;
                        SysValueKind svz = SysValueKind::LocalSizeZ;
                        if (cname.rfind("air.get_group_id", 0) == 0) {
                            svx = SysValueKind::WorkgroupIdX;
                            svy = SysValueKind::WorkgroupIdY;
                            svz = SysValueKind::WorkgroupIdZ;
                        } else if (cname.rfind("air.get_global_id", 0) == 0) {
                            svx = SysValueKind::ThreadPosX;
                            svy = SysValueKind::ThreadPosY;
                            svz = SysValueKind::ThreadPosZ;
                        } else if (cname.rfind("air.get_local_id", 0) == 0) {
                            svx = SysValueKind::LocalIdX;
                            svy = SysValueKind::LocalIdY;
                            svz = SysValueKind::LocalIdZ;
                        } else if (cname.rfind("air.get_global_size", 0) == 0) {
                            svx = SysValueKind::GridSizeX;
                            svy = SysValueKind::GridSizeY;
                            svz = SysValueKind::GridSizeZ;
                        }
                        std::vector<uint64_t> dim_c;
                        uint32_t r = 0u;
                        if (bi.ops.size() >= 2u &&
                            resolve_const_ints(static_cast<uint32_t>(bi.ops[1]), &dim_c) && !dim_c.empty()) {
                            const uint64_t d = dim_c[0];
                            if (d == 0u || d == 1u || d == 2u) {
                                Inst& sv = emit_inst(Op::SysValue, ValueType::U32);
                                sv.sysval = (d == 0u) ? svx : ((d == 1u) ? svy : svz);
                                r = sv.id;
                            } else {
                                r = make_u32_const(
                                    (cname.rfind("air.get_local_size", 0) == 0 ||
                                     cname.rfind("air.get_global_size", 0) == 0)
                                        ? 1u
                                        : 0u);
                            }
                        } else {
                            uint32_t vx = 0u, vy = 0u, vz = 0u;
                            {
                                Inst& sv = emit_inst(Op::SysValue, ValueType::U32);
                                sv.sysval = svx;
                                vx = sv.id;
                            }
                            {
                                Inst& sv = emit_inst(Op::SysValue, ValueType::U32);
                                sv.sysval = svy;
                                vy = sv.id;
                            }
                            {
                                Inst& sv = emit_inst(Op::SysValue, ValueType::U32);
                                sv.sysval = svz;
                                vz = sv.id;
                            }
                            const uint32_t dim_v = !a0.empty() ? a0[0] : zero_const(ValueType::U32);
                            const uint32_t c0 = make_u32_const(0u);
                            const uint32_t c1 = make_u32_const(1u);
                            uint32_t is1 = 0u, yz = 0u, is0 = 0u;
                            {
                                Inst& cp = emit_inst(Op::ICmp, ValueType::U32);
                                cp.comp = static_cast<uint8_t>(CmpPred::Eq);
                                cp.operands = {dim_v, c1};
                                is1 = cp.id;
                            }
                            {
                                Inst& sl = emit_inst(Op::Select, ValueType::U32);
                                sl.operands = {is1, vy, vz};
                                yz = sl.id;
                            }
                            {
                                Inst& cp = emit_inst(Op::ICmp, ValueType::U32);
                                cp.comp = static_cast<uint8_t>(CmpPred::Eq);
                                cp.operands = {dim_v, c0};
                                is0 = cp.id;
                            }
                            Inst& sl = emit_inst(Op::Select, ValueType::U32);
                            sl.operands = {is0, vx, yz};
                            r = sl.id;
                        }
                        if (is_half_type(st)) {
                            Inst& tr = emit_inst(Op::ITrunc, st);
                            tr.operands = {r};
                            r = tr.id;
                        }
                        val_lanes[bi.val_id] = {r};
                    } else if (cname.rfind("air.map_screen_to_physical_coordinates", 0) == 0) {
                        std::vector<uint32_t> res(out_lanes);
                        for (uint32_t k = 0u; k < out_lanes; ++k) {
                            res[k] = lane_or_zero(a0, k);
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("llvm.fshl.", 0) == 0 ||
                               cname.rfind("air.reverse_bits.", 0) == 0 || cname.rfind("llvm.bitreverse.", 0) == 0 ||
                               cname.rfind("air.popcount.", 0) == 0 || cname.rfind("llvm.ctpop.", 0) == 0 ||
                               cname.rfind("air.clz.", 0) == 0 || cname.rfind("llvm.ctlz.", 0) == 0 ||
                               cname.rfind("air.ctz.", 0) == 0 || cname.rfind("llvm.cttz.", 0) == 0 ||
                               cname.rfind("llvm.bswap.", 0) == 0 ||
                               cname.rfind("air.extract_bits.", 0) == 0 ||
                               cname.rfind("air.insert_bits.", 0) == 0 ||
                               cname.rfind("air.mul_hi.", 0) == 0) {
                        BitSubOp bsub = BitSubOp::Popcount;
                        uint32_t nargs = 1u;
                        bool signed_flag = false;
                        if (cname.rfind("llvm.fshl.", 0) == 0) {
                            bsub = BitSubOp::Fshl;
                            nargs = 3u;
                        } else if (cname.rfind("air.reverse_bits.", 0) == 0 || cname.rfind("llvm.bitreverse.", 0) == 0) {
                            bsub = BitSubOp::ReverseBits;
                        } else if (cname.rfind("air.popcount.", 0) == 0 || cname.rfind("llvm.ctpop.", 0) == 0) {
                            bsub = BitSubOp::Popcount;
                        } else if (cname.rfind("air.clz.", 0) == 0 || cname.rfind("llvm.ctlz.", 0) == 0) {
                            bsub = BitSubOp::Clz;
                        } else if (cname.rfind("air.ctz.", 0) == 0 || cname.rfind("llvm.cttz.", 0) == 0) {
                            bsub = BitSubOp::Ctz;
                        } else if (cname.rfind("llvm.bswap.", 0) == 0) {
                            bsub = BitSubOp::Bswap;
                        } else if (cname.rfind("air.extract_bits.", 0) == 0) {
                            bsub = BitSubOp::ExtractBits;
                            nargs = 3u;
                            signed_flag = (cname.find(".s.") != std::string::npos);
                        } else if (cname.rfind("air.insert_bits.", 0) == 0) {
                            bsub = BitSubOp::InsertBits;
                            nargs = 4u;
                        } else {
                            bsub = BitSubOp::MulHi;
                            nargs = 2u;
                            signed_flag = (cname.find(".s.") != std::string::npos);
                        }
                        const auto a3 = (nargs == 4u && bi.ops.size() > 4u)
                                            ? get_lanes(static_cast<uint32_t>(bi.ops[4]))
                                            : std::vector<uint32_t>{};
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0u; k < n; ++k) {
                            Inst& ins = emit_inst(Op::BitOp, st);
                            ins.subop = static_cast<uint8_t>(bsub);
                            ins.flag = signed_flag;
                            ins.operands.push_back(lane_or_zero(a0, k));
                            if (nargs >= 2u) ins.operands.push_back(lane_or_zero(a1, k));
                            if (nargs >= 3u) ins.operands.push_back(lane_or_zero(a2, k));
                            if (nargs >= 4u) ins.operands.push_back(lane_or_zero(a3, k));
                            res[k] = ins.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (is_fmax3 || is_fmin3 || is_fmedian3) {
                        // MUST precede `fast_fma` so `air.fast_fmax3` never matches `fast_fma`!
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0u; k < n; ++k) {
                            const uint32_t va = lane_or_zero(a0, k);
                            const uint32_t vb = lane_or_zero(a1, k);
                            const uint32_t vc = lane_or_zero(a2, k);
                            if (is_fmedian3) {
                                uint32_t mn_ab = 0u, mx_ab = 0u, mn_mc = 0u;
                                {
                                    Inst& i1 = emit_inst(Op::FMin, st);
                                    i1.operands = {va, vb};
                                    mn_ab = i1.id;
                                }
                                {
                                    Inst& i2 = emit_inst(Op::FMax, st);
                                    i2.operands = {va, vb};
                                    mx_ab = i2.id;
                                }
                                {
                                    Inst& i3 = emit_inst(Op::FMin, st);
                                    i3.operands = {mx_ab, vc};
                                    mn_mc = i3.id;
                                }
                                Inst& i4 = emit_inst(Op::FMax, st);
                                i4.operands = {mn_ab, mn_mc};
                                res[k] = i4.id;
                            } else {
                                const Op mop = is_fmax3 ? Op::FMax : Op::FMin;
                                uint32_t m1_id = 0u;
                                {
                                    Inst& m1 = emit_inst(mop, st);
                                    m1.operands = {va, vb};
                                    m1_id = m1.id;
                                }
                                Inst& m2 = emit_inst(mop, st);
                                m2.operands = {m1_id, vc};
                                res[k] = m2.id;
                            }
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (is_int_3way) {
                        const bool is_u = (cname.find(".u.") != std::string::npos);
                        const bool is_med = (cname.rfind("air.median3.", 0) == 0);
                        const bool is_mx = (cname.rfind("air.max3.", 0) == 0);
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0u; k < n; ++k) {
                            const uint32_t va = lane_or_zero(a0, k);
                            const uint32_t vb = lane_or_zero(a1, k);
                            const uint32_t vc = lane_or_zero(a2, k);
                            if (is_med) {
                                const uint32_t mn_ab = emit_imin_imax(va, vb, false, is_u, st);
                                const uint32_t mx_ab = emit_imin_imax(va, vb, true, is_u, st);
                                const uint32_t mn_mc = emit_imin_imax(mx_ab, vc, false, is_u, st);
                                res[k] = emit_imin_imax(mn_ab, mn_mc, true, is_u, st);
                            } else {
                                const uint32_t m1 = emit_imin_imax(va, vb, is_mx, is_u, st);
                                res[k] = emit_imin_imax(m1, vc, is_mx, is_u, st);
                            }
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.sincos.", 0) == 0 || cname.rfind("air.fast_sincos.", 0) == 0) {
                        // MUST precede `fast_sin`/`fast_cos`: computes sin(x) and stores cos(x) to `ops[2]`.
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> sres(n), cres(n);
                        for (size_t k = 0u; k < n; ++k) {
                            const uint32_t x = lane_or_zero(a0, k);
                            {
                                Inst& si = emit_inst(Op::FSin, st);
                                si.operands = {x};
                                sres[k] = si.id;
                            }
                            {
                                Inst& ci = emit_inst(Op::FCos, st);
                                ci.operands = {x};
                                cres[k] = ci.id;
                            }
                        }
                        if (bi.ops.size() >= 3u) {
                            const uint32_t cptr_vid = static_cast<uint32_t>(bi.ops[2]);
                            const int32_t eb = is_half_type(st) ? 2 : 4;
                            const auto ait = alloca_ptrs.find(cptr_vid);
                            if (ait != alloca_ptrs.end() && ait->second.alloca_id < alloca_objs.size()) {
                                AllocaObj& obj = alloca_objs[ait->second.alloca_id];
                                for (size_t k = 0u; k < n; ++k) {
                                    const int32_t off = ait->second.byte_off + static_cast<int32_t>(k) * eb;
                                    if (AllocaSlot* sl = find_alloca_slot(obj, off)) {
                                        Inst& mv = emit_inst(Op::Mov, sl->snap_type);
                                        mv.aux_id = sl->vreg_id;
                                        mv.operands = {cres[k]};
                                    }
                                }
                            } else if (!a1.empty()) {
                                const bool is_loc = is_addrspace3_ptr(cptr_vid);
                                for (size_t k = 0u; k < n; ++k) {
                                    uint32_t dst_a = a1[0];
                                    if (k > 0u) {
                                        if (is_loc) {
                                            const uint32_t oc = make_u32_const(static_cast<uint32_t>(k) * static_cast<uint32_t>(eb));
                                            Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                                            ad.operands = {a1[0], oc};
                                            dst_a = ad.id;
                                        } else {
                                            Inst& pa = emit_inst(Op::PtrAddImm, ValueType::Ptr64);
                                            pa.operands = {a1[0]};
                                            pa.offset_bytes = static_cast<int32_t>(k) * eb;
                                            dst_a = pa.id;
                                        }
                                    }
                                    Inst& st_i = emit_inst(is_loc ? Op::StoreLocal : Op::StoreGlobal, ValueType::Void);
                                    st_i.operands = {dst_a, cres[k]};
                                }
                            }
                        }
                        val_lanes[bi.val_id] = std::move(sres);
                    } else if (cname.rfind("air.sinpi.", 0) == 0 || cname.rfind("air.fast_sinpi.", 0) == 0 ||
                               cname.rfind("air.cospi.", 0) == 0 || cname.rfind("air.fast_cospi.", 0) == 0 ||
                               cname.rfind("air.tanpi.", 0) == 0 || cname.rfind("air.fast_tanpi.", 0) == 0) {
                        const bool is_cos = cname.find("cospi") != std::string::npos;
                        const bool is_tan = cname.find("tanpi") != std::string::npos;
                        const uint32_t pi_c = make_fconst(3.14159265359f);
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0u; k < n; ++k) {
                            uint32_t xpi = 0u;
                            {
                                Inst& ml = emit_inst(Op::FMul, st);
                                ml.operands = {lane_or_zero(a0, k), pi_c};
                                xpi = ml.id;
                            }
                            if (is_tan) {
                                uint32_t sv = 0u, cv = 0u;
                                {
                                    Inst& s = emit_inst(Op::FSin, st);
                                    s.operands = {xpi};
                                    sv = s.id;
                                }
                                {
                                    Inst& c = emit_inst(Op::FCos, st);
                                    c.operands = {xpi};
                                    cv = c.id;
                                }
                                Inst& dv = emit_inst(Op::FDiv, st);
                                dv.operands = {sv, cv};
                                res[k] = dv.id;
                            } else {
                                Inst& tr = emit_inst(is_cos ? Op::FCos : Op::FSin, st);
                                tr.operands = {xpi};
                                res[k] = tr.id;
                            }
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.sinh.", 0) == 0 || cname.rfind("air.fast_sinh.", 0) == 0 ||
                               cname.rfind("air.cosh.", 0) == 0 || cname.rfind("air.fast_cosh.", 0) == 0 ||
                               cname.rfind("air.tanh.", 0) == 0 || cname.rfind("air.fast_tanh.", 0) == 0) {
                        const bool is_tanh = cname.find("tanh") != std::string::npos;
                        const bool is_cosh = cname.find("cosh") != std::string::npos;
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        if (is_tanh) {
                            // Clamp |x| <= 10 so exp2(2*x*log2e) never overflows to Inf/Inf = NaN.
                            const uint32_t c_lo = make_f32_const(-10.0f);
                            const uint32_t c_hi = make_f32_const(10.0f);
                            const uint32_t c_2l2e = make_f32_const(2.88539008f);
                            const uint32_t c_one = make_f32_const(1.0f);
                            for (size_t k = 0u; k < n; ++k) {
                                const uint32_t xf = to_f32(lane_or_zero(a0, k), st);
                                uint32_t cl1 = 0u, xc = 0u, ex_arg = 0u, e2x = 0u, num = 0u, den = 0u, q = 0u;
                                {
                                    Inst& i = emit_inst(Op::FMax, ValueType::F32);
                                    i.operands = {xf, c_lo};
                                    cl1 = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FMin, ValueType::F32);
                                    i.operands = {cl1, c_hi};
                                    xc = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FMul, ValueType::F32);
                                    i.operands = {xc, c_2l2e};
                                    ex_arg = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FExp2, ValueType::F32);
                                    i.operands = {ex_arg};
                                    e2x = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FSub, ValueType::F32);
                                    i.operands = {e2x, c_one};
                                    num = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FAdd, ValueType::F32);
                                    i.operands = {e2x, c_one};
                                    den = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FDiv, ValueType::F32);
                                    i.operands = {num, den};
                                    q = i.id;
                                }
                                res[k] = from_f32(q, st);
                            }
                        } else {
                            const uint32_t c_l2e = make_f32_const(1.44269504f);
                            const uint32_t c_half = make_f32_const(0.5f);
                            const uint32_t c_lo = make_f32_const(-80.0f);
                            const uint32_t c_hi = make_f32_const(80.0f);
                            for (size_t k = 0u; k < n; ++k) {
                                const uint32_t xf = to_f32(lane_or_zero(a0, k), st);
                                uint32_t cl1 = 0u, xc = 0u, xp = 0u, xm = 0u, ep = 0u, em = 0u, comb = 0u, out = 0u;
                                {
                                    Inst& i = emit_inst(Op::FMax, ValueType::F32);
                                    i.operands = {xf, c_lo};
                                    cl1 = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FMin, ValueType::F32);
                                    i.operands = {cl1, c_hi};
                                    xc = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FMul, ValueType::F32);
                                    i.operands = {xc, c_l2e};
                                    xp = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FNeg, ValueType::F32);
                                    i.operands = {xp};
                                    xm = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FExp2, ValueType::F32);
                                    i.operands = {xp};
                                    ep = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FExp2, ValueType::F32);
                                    i.operands = {xm};
                                    em = i.id;
                                }
                                {
                                    Inst& i = emit_inst(is_cosh ? Op::FAdd : Op::FSub, ValueType::F32);
                                    i.operands = {ep, em};
                                    comb = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FMul, ValueType::F32);
                                    i.operands = {comb, c_half};
                                    out = i.id;
                                }
                                res[k] = from_f32(out, st);
                            }
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.asinh.", 0) == 0 || cname.rfind("air.fast_asinh.", 0) == 0 ||
                               cname.rfind("air.acosh.", 0) == 0 || cname.rfind("air.fast_acosh.", 0) == 0 ||
                               cname.rfind("air.atanh.", 0) == 0 || cname.rfind("air.fast_atanh.", 0) == 0) {
                        const bool is_asinh = cname.find("asinh") != std::string::npos;
                        const bool is_acosh = cname.find("acosh") != std::string::npos;
                        const uint32_t c_one = make_f32_const(1.0f);
                        const uint32_t c_zero = zero_const(ValueType::F32);
                        const uint32_t c_ln2 = make_f32_const(0.69314718f);
                        const uint32_t c_hln2 = make_f32_const(0.34657359f);
                        const uint32_t c_neg1 = make_f32_const(-1.0f);
                        const uint32_t c_eps = make_f32_const(1e-20f);
                        const uint32_t c_at_lo = make_f32_const(-0.999999f);
                        const uint32_t c_at_hi = make_f32_const(0.999999f);
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0u; k < n; ++k) {
                            const uint32_t xf = to_f32(lane_or_zero(a0, k), st);
                            uint32_t out = c_zero;
                            if (is_asinh) {
                                uint32_t ax = 0u, sq_arg = 0u, sq = 0u, sm = 0u, lg = 0u, rv = 0u, nr = 0u, neg = 0u;
                                {
                                    Inst& i = emit_inst(Op::FAbs, ValueType::F32);
                                    i.operands = {xf};
                                    ax = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FMad, ValueType::F32);
                                    i.operands = {ax, ax, c_one};
                                    sq_arg = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FSqrt, ValueType::F32);
                                    i.operands = {sq_arg};
                                    sq = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FAdd, ValueType::F32);
                                    i.operands = {ax, sq};
                                    sm = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FLog2, ValueType::F32);
                                    i.operands = {sm};
                                    lg = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FMul, ValueType::F32);
                                    i.operands = {lg, c_ln2};
                                    rv = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FNeg, ValueType::F32);
                                    i.operands = {rv};
                                    nr = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FCmp, ValueType::U32);
                                    i.comp = static_cast<uint8_t>(CmpPred::Lt);
                                    i.operands = {xf, c_zero};
                                    neg = i.id;
                                }
                                Inst& sl = emit_inst(Op::Select, ValueType::F32);
                                sl.operands = {neg, nr, rv};
                                out = sl.id;
                            } else if (is_acosh) {
                                uint32_t xc = 0u, d = 0u, dc = 0u, sq = 0u, sm = 0u, lg = 0u;
                                {
                                    Inst& i = emit_inst(Op::FMax, ValueType::F32);
                                    i.operands = {xf, c_one};
                                    xc = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FMad, ValueType::F32);
                                    i.operands = {xc, xc, c_neg1};
                                    d = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FMax, ValueType::F32);
                                    i.operands = {d, c_zero};
                                    dc = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FSqrt, ValueType::F32);
                                    i.operands = {dc};
                                    sq = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FAdd, ValueType::F32);
                                    i.operands = {xc, sq};
                                    sm = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FLog2, ValueType::F32);
                                    i.operands = {sm};
                                    lg = i.id;
                                }
                                Inst& ml = emit_inst(Op::FMul, ValueType::F32);
                                ml.operands = {lg, c_ln2};
                                out = ml.id;
                            } else {
                                uint32_t cl1 = 0u, xc = 0u, num = 0u, den = 0u, q = 0u, qc = 0u, lg = 0u;
                                {
                                    Inst& i = emit_inst(Op::FMax, ValueType::F32);
                                    i.operands = {xf, c_at_lo};
                                    cl1 = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FMin, ValueType::F32);
                                    i.operands = {cl1, c_at_hi};
                                    xc = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FAdd, ValueType::F32);
                                    i.operands = {c_one, xc};
                                    num = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FSub, ValueType::F32);
                                    i.operands = {c_one, xc};
                                    den = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FDiv, ValueType::F32);
                                    i.operands = {num, den};
                                    q = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FMax, ValueType::F32);
                                    i.operands = {q, c_eps};
                                    qc = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FLog2, ValueType::F32);
                                    i.operands = {qc};
                                    lg = i.id;
                                }
                                Inst& ml = emit_inst(Op::FMul, ValueType::F32);
                                ml.operands = {lg, c_hln2};
                                out = ml.id;
                            }
                            res[k] = from_f32(out, st);
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.asin.", 0) == 0 || cname.rfind("air.fast_asin.", 0) == 0 ||
                               cname.rfind("air.acos.", 0) == 0 || cname.rfind("air.fast_acos.", 0) == 0) {
                        // Abramowitz & Stegun 4.4.45 minimax polynomial in F32 (max error < 6.8e-5 rad).
                        const bool is_acos = cname.find("acos") != std::string::npos;
                        const uint32_t c_one = make_f32_const(1.0f);
                        const uint32_t c_zero = zero_const(ValueType::F32);
                        const uint32_t c_pi = make_f32_const(3.14159265f);
                        const uint32_t c_hpi = make_f32_const(1.57079633f);
                        const uint32_t p0 = make_f32_const(1.5707288f);
                        const uint32_t p1 = make_f32_const(-0.2121144f);
                        const uint32_t p2 = make_f32_const(0.0742610f);
                        const uint32_t p3 = make_f32_const(-0.0187293f);
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0u; k < n; ++k) {
                            const uint32_t xf = to_f32(lane_or_zero(a0, k), st);
                            uint32_t ax0 = 0u, ax = 0u, d1 = 0u, d1c = 0u, rt = 0u, poly = p3;
                            {
                                Inst& i = emit_inst(Op::FAbs, ValueType::F32);
                                i.operands = {xf};
                                ax0 = i.id;
                            }
                            {
                                Inst& i = emit_inst(Op::FMin, ValueType::F32);
                                i.operands = {ax0, c_one};
                                ax = i.id;
                            }
                            {
                                Inst& i = emit_inst(Op::FSub, ValueType::F32);
                                i.operands = {c_one, ax};
                                d1 = i.id;
                            }
                            {
                                Inst& i = emit_inst(Op::FMax, ValueType::F32);
                                i.operands = {d1, c_zero};
                                d1c = i.id;
                            }
                            {
                                Inst& i = emit_inst(Op::FSqrt, ValueType::F32);
                                i.operands = {d1c};
                                rt = i.id;
                            }
                            for (uint32_t ck : {p2, p1, p0}) {
                                Inst& m = emit_inst(Op::FMad, ValueType::F32);
                                m.operands = {poly, ax, ck};
                                poly = m.id;
                            }
                            uint32_t pv = 0u, neg = 0u, out = 0u;
                            {
                                Inst& m = emit_inst(Op::FMul, ValueType::F32);
                                m.operands = {poly, rt};
                                pv = m.id;
                            }
                            {
                                Inst& cp = emit_inst(Op::FCmp, ValueType::U32);
                                cp.comp = static_cast<uint8_t>(CmpPred::Lt);
                                cp.operands = {xf, c_zero};
                                neg = cp.id;
                            }
                            if (is_acos) {
                                uint32_t pm = 0u;
                                {
                                    Inst& s = emit_inst(Op::FSub, ValueType::F32);
                                    s.operands = {c_pi, pv};
                                    pm = s.id;
                                }
                                Inst& sl = emit_inst(Op::Select, ValueType::F32);
                                sl.operands = {neg, pm, pv};
                                out = sl.id;
                            } else {
                                uint32_t ap = 0u, an = 0u;
                                {
                                    Inst& s = emit_inst(Op::FSub, ValueType::F32);
                                    s.operands = {c_hpi, pv};
                                    ap = s.id;
                                }
                                {
                                    Inst& ng = emit_inst(Op::FNeg, ValueType::F32);
                                    ng.operands = {ap};
                                    an = ng.id;
                                }
                                Inst& sl = emit_inst(Op::Select, ValueType::F32);
                                sl.operands = {neg, an, ap};
                                out = sl.id;
                            }
                            res[k] = from_f32(out, st);
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.tan.", 0) == 0 || cname.rfind("air.fast_tan.", 0) == 0) {
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0u; k < n; ++k) {
                            const uint32_t x = lane_or_zero(a0, k);
                            uint32_t sv = 0u, cv = 0u;
                            {
                                Inst& s = emit_inst(Op::FSin, st);
                                s.operands = {x};
                                sv = s.id;
                            }
                            {
                                Inst& c = emit_inst(Op::FCos, st);
                                c.operands = {x};
                                cv = c.id;
                            }
                            Inst& dv = emit_inst(Op::FDiv, st);
                            dv.operands = {sv, cv};
                            res[k] = dv.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.rint.", 0) == 0 || cname.rfind("air.fast_rint.", 0) == 0 ||
                               cname.rfind("llvm.rint.", 0) == 0 || cname.rfind("llvm.nearbyint.", 0) == 0) {
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0u; k < n; ++k) {
                            Inst& ins = emit_inst(Op::FRndne, st);
                            ins.operands = {lane_or_zero(a0, k)};
                            res[k] = ins.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.log10.", 0) == 0 || cname.rfind("air.fast_log10.", 0) == 0 ||
                               cname.rfind("llvm.log10.", 0) == 0) {
                        const uint32_t log10_2 = make_fconst(0.3010299957f);
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0u; k < n; ++k) {
                            uint32_t lg = 0u;
                            {
                                Inst& i = emit_inst(Op::FLog2, st);
                                i.operands = {lane_or_zero(a0, k)};
                                lg = i.id;
                            }
                            Inst& ml = emit_inst(Op::FMul, st);
                            ml.operands = {lg, log10_2};
                            res[k] = ml.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.exp10.", 0) == 0 || cname.rfind("air.fast_exp10.", 0) == 0) {
                        const uint32_t log2_10 = make_fconst(3.3219280949f);
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0u; k < n; ++k) {
                            uint32_t ml = 0u;
                            {
                                Inst& i = emit_inst(Op::FMul, st);
                                i.operands = {lane_or_zero(a0, k), log2_10};
                                ml = i.id;
                            }
                            Inst& ex = emit_inst(Op::FExp2, st);
                            ex.operands = {ml};
                            res[k] = ex.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("llvm.copysign.", 0) == 0) {
                        const bool is_h = is_half_type(st);
                        const ValueType uty = is_h ? ValueType::U16 : ValueType::U32;
                        uint32_t mag_mask = 0u, sgn_mask = 0u;
                        {
                            Inst& c = emit_inst(Op::ConstU32, uty);
                            c.imm_bits = is_h ? 0x7fffu : 0x7fffffffu;
                            mag_mask = c.id;
                        }
                        {
                            Inst& c = emit_inst(Op::ConstU32, uty);
                            c.imm_bits = is_h ? 0x8000u : 0x80000000u;
                            sgn_mask = c.id;
                        }
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0u; k < n; ++k) {
                            uint32_t ba = 0u, bb = 0u, ma = 0u, sb = 0u, bo = 0u;
                            {
                                Inst& m = emit_inst(Op::Mov, uty);
                                m.operands = {lane_or_zero(a0, k)};
                                ba = m.id;
                            }
                            {
                                Inst& m = emit_inst(Op::Mov, uty);
                                m.operands = {lane_or_zero(a1, k)};
                                bb = m.id;
                            }
                            {
                                Inst& an = emit_inst(Op::BitAnd, uty);
                                an.operands = {ba, mag_mask};
                                ma = an.id;
                            }
                            {
                                Inst& an = emit_inst(Op::BitAnd, uty);
                                an.operands = {bb, sgn_mask};
                                sb = an.id;
                            }
                            {
                                Inst& or_i = emit_inst(Op::BitOr, uty);
                                or_i.operands = {ma, sb};
                                bo = or_i.id;
                            }
                            Inst& mv = emit_inst(Op::Mov, st);
                            mv.operands = {bo};
                            res[k] = mv.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.abs_diff.", 0) == 0) {
                        const bool is_u = (cname.find(".u.") != std::string::npos);
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0u; k < n; ++k) {
                            const uint32_t va = lane_or_zero(a0, k);
                            const uint32_t vb = lane_or_zero(a1, k);
                            if (is_float_type(st)) {
                                uint32_t df = 0u;
                                {
                                    Inst& s = emit_inst(Op::FSub, st);
                                    s.operands = {va, vb};
                                    df = s.id;
                                }
                                Inst& ab = emit_inst(Op::FAbs, st);
                                ab.operands = {df};
                                res[k] = ab.id;
                            } else {
                                uint32_t gt = 0u, d1 = 0u, d2 = 0u;
                                {
                                    Inst& cp = emit_inst(Op::ICmp, st);
                                    cp.comp = static_cast<uint8_t>(CmpPred::Gt);
                                    cp.flag = is_u;
                                    cp.operands = {va, vb};
                                    gt = cp.id;
                                }
                                {
                                    Inst& s = emit_inst(Op::ISub, st);
                                    s.operands = {va, vb};
                                    d1 = s.id;
                                }
                                {
                                    Inst& s = emit_inst(Op::ISub, st);
                                    s.operands = {vb, va};
                                    d2 = s.id;
                                }
                                Inst& sl = emit_inst(Op::Select, st);
                                sl.operands = {gt, d1, d2};
                                res[k] = sl.id;
                            }
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("llvm.usub.sat.", 0) == 0 || cname.rfind("air.sub_sat.", 0) == 0) {
                        const bool is_u =
                            (cname.rfind("llvm.usub.sat.", 0) == 0 || cname.find(".u.") != std::string::npos);
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        const uint32_t z = zero_const(st);
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0u; k < n; ++k) {
                            const uint32_t va = lane_or_zero(a0, k);
                            const uint32_t vb = lane_or_zero(a1, k);
                            if (is_u) {
                                uint32_t gt = 0u, df = 0u;
                                {
                                    Inst& cp = emit_inst(Op::ICmp, st);
                                    cp.comp = static_cast<uint8_t>(CmpPred::Gt);
                                    cp.flag = true;
                                    cp.operands = {va, vb};
                                    gt = cp.id;
                                }
                                {
                                    Inst& s = emit_inst(Op::ISub, st);
                                    s.operands = {va, vb};
                                    df = s.id;
                                }
                                Inst& sl = emit_inst(Op::Select, st);
                                sl.operands = {gt, df, z};
                                res[k] = sl.id;
                            } else if (is_half_type(st)) {
                                uint32_t sa = 0u, sb = 0u, df = 0u;
                                {
                                    Inst& e = emit_inst(Op::SExt, ValueType::I32);
                                    e.operands = {va};
                                    sa = e.id;
                                }
                                {
                                    Inst& e = emit_inst(Op::SExt, ValueType::I32);
                                    e.operands = {vb};
                                    sb = e.id;
                                }
                                {
                                    Inst& s = emit_inst(Op::ISub, ValueType::I32);
                                    s.operands = {sa, sb};
                                    df = s.id;
                                }
                                const uint32_t c_min = make_u32_const(static_cast<uint32_t>(-32768));
                                const uint32_t c_max = make_u32_const(32767u);
                                const uint32_t cl = emit_imin_imax(
                                    emit_imin_imax(df, c_min, true, false, ValueType::I32),
                                    c_max, false, false, ValueType::I32);
                                Inst& tr = emit_inst(Op::ITrunc, st);
                                tr.operands = {cl};
                                res[k] = tr.id;
                            } else {
                                uint32_t df = 0u, xab = 0u, xad = 0u, ov = 0u, ov_neg = 0u, a_neg = 0u, sat_v = 0u;
                                const uint32_t imin_c = make_u32_const(0x80000000u);
                                const uint32_t imax_c = make_u32_const(0x7fffffffu);
                                {
                                    Inst& s = emit_inst(Op::ISub, st);
                                    s.operands = {va, vb};
                                    df = s.id;
                                }
                                {
                                    Inst& x = emit_inst(Op::BitXor, st);
                                    x.operands = {va, vb};
                                    xab = x.id;
                                }
                                {
                                    Inst& x = emit_inst(Op::BitXor, st);
                                    x.operands = {va, df};
                                    xad = x.id;
                                }
                                {
                                    Inst& an = emit_inst(Op::BitAnd, st);
                                    an.operands = {xab, xad};
                                    ov = an.id;
                                }
                                {
                                    Inst& cp = emit_inst(Op::ICmp, st);
                                    cp.comp = static_cast<uint8_t>(CmpPred::Lt);
                                    cp.flag = false;
                                    cp.operands = {ov, z};
                                    ov_neg = cp.id;
                                }
                                {
                                    Inst& cp = emit_inst(Op::ICmp, st);
                                    cp.comp = static_cast<uint8_t>(CmpPred::Lt);
                                    cp.flag = false;
                                    cp.operands = {va, z};
                                    a_neg = cp.id;
                                }
                                {
                                    Inst& sl = emit_inst(Op::Select, st);
                                    sl.operands = {a_neg, imin_c, imax_c};
                                    sat_v = sl.id;
                                }
                                Inst& sl2 = emit_inst(Op::Select, st);
                                sl2.operands = {ov_neg, sat_v, df};
                                res[k] = sl2.id;
                            }
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.mad_sat.", 0) == 0) {
                        const bool is_u = (cname.find(".u.") != std::string::npos);
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0u; k < n; ++k) {
                            const uint32_t va = lane_or_zero(a0, k);
                            const uint32_t vb = lane_or_zero(a1, k);
                            const uint32_t vc = lane_or_zero(a2, k);
                            if (is_half_type(st)) {
                                const Op ext_op = is_u ? Op::ZExt : Op::SExt;
                                const ValueType wty = is_u ? ValueType::U32 : ValueType::I32;
                                uint32_t ea = 0u, eb = 0u, ec = 0u, pr = 0u, sm = 0u;
                                {
                                    Inst& i = emit_inst(ext_op, wty);
                                    i.operands = {va};
                                    ea = i.id;
                                }
                                {
                                    Inst& i = emit_inst(ext_op, wty);
                                    i.operands = {vb};
                                    eb = i.id;
                                }
                                {
                                    Inst& i = emit_inst(ext_op, wty);
                                    i.operands = {vc};
                                    ec = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::IMul, wty);
                                    i.operands = {ea, eb};
                                    pr = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::IAdd, wty);
                                    i.operands = {pr, ec};
                                    sm = i.id;
                                }
                                uint32_t cl = sm;
                                if (is_u) {
                                    const uint32_t c_hi = make_u32_const(0xffffu);
                                    cl = emit_imin_imax(sm, c_hi, false, true, wty);
                                } else {
                                    const uint32_t c_lo = make_u32_const(static_cast<uint32_t>(-32768));
                                    const uint32_t c_hi = make_u32_const(32767u);
                                    cl = emit_imin_imax(
                                        emit_imin_imax(sm, c_lo, true, false, wty),
                                        c_hi, false, false, wty);
                                }
                                Inst& tr = emit_inst(Op::ITrunc, st);
                                tr.operands = {cl};
                                res[k] = tr.id;
                            } else {
                                uint32_t pr = 0u, sm = 0u;
                                {
                                    Inst& i = emit_inst(Op::IMul, st);
                                    i.operands = {va, vb};
                                    pr = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::IAdd, st);
                                    i.operands = {pr, vc};
                                    sm = i.id;
                                }
                                if (is_u) {
                                    uint32_t ov = 0u;
                                    {
                                        Inst& cp = emit_inst(Op::ICmp, st);
                                        cp.comp = static_cast<uint8_t>(CmpPred::Lt);
                                        cp.flag = true;
                                        cp.operands = {sm, pr};
                                        ov = cp.id;
                                    }
                                    const uint32_t umax_c = make_u32_const(0xffffffffu);
                                    Inst& sl = emit_inst(Op::Select, st);
                                    sl.operands = {ov, umax_c, sm};
                                    res[k] = sl.id;
                                } else {
                                    res[k] = sm;
                                }
                            }
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.rhadd.", 0) == 0) {
                        // Overflow-free exact rounding half-add: (a | b) - ((a ^ b) >> 1).
                        const bool is_s = (cname.find(".s.") != std::string::npos);
                        uint32_t one_c = 0u;
                        {
                            Inst& c = emit_inst(Op::ConstU32, st);
                            c.imm_bits = 1u;
                            one_c = c.id;
                        }
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0u; k < n; ++k) {
                            const uint32_t va = lane_or_zero(a0, k);
                            const uint32_t vb = lane_or_zero(a1, k);
                            uint32_t bo = 0u, bx = 0u, hs = 0u;
                            {
                                Inst& i = emit_inst(Op::BitOr, st);
                                i.operands = {va, vb};
                                bo = i.id;
                            }
                            {
                                Inst& i = emit_inst(Op::BitXor, st);
                                i.operands = {va, vb};
                                bx = i.id;
                            }
                            {
                                Inst& i = emit_inst(is_s ? Op::AShr : Op::Shr, st);
                                i.operands = {bx, one_c};
                                hs = i.id;
                            }
                            Inst& sb = emit_inst(Op::ISub, st);
                            sb.operands = {bo, hs};
                            res[k] = sb.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.mul24.", 0) == 0 || cname.rfind("air.mad24.", 0) == 0) {
                        const bool is_mad = (cname.rfind("air.mad24.", 0) == 0);
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0u; k < n; ++k) {
                            uint32_t pr = 0u;
                            {
                                Inst& m = emit_inst(Op::IMul, st);
                                m.operands = {lane_or_zero(a0, k), lane_or_zero(a1, k)};
                                pr = m.id;
                            }
                            if (is_mad) {
                                Inst& ad = emit_inst(Op::IAdd, st);
                                ad.operands = {pr, lane_or_zero(a2, k)};
                                res[k] = ad.id;
                            } else {
                                res[k] = pr;
                            }
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (is_fma) {
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0; k < n; ++k) {
                            Inst& ins = emit_inst(Op::FMad, st);
                            ins.operands = {lane_or_zero(a0, k), lane_or_zero(a1, k), lane_or_zero(a2, k)};
                            res[k] = ins.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.find("mix") != std::string::npos) {
                        const size_t n = std::max<size_t>({static_cast<size_t>(out_lanes), a0.size(), a1.size()});
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0; k < n; ++k) {
                            const uint32_t va = lane_or_zero(a0, k);
                            const uint32_t vb = lane_or_zero(a1, k);
                            const uint32_t vt = lane_or_zero(a2, k);
                            uint32_t diff_id = 0u;
                            {
                                Inst& diff = emit_inst(Op::FSub, st);
                                diff.operands = {vb, va};
                                diff_id = diff.id;
                            }
                            Inst& fma = emit_inst(Op::FMad, st);
                            fma.operands = {diff_id, vt, va};
                            res[k] = fma.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.find(".dot.") != std::string::npos) {
                        const size_t n = std::max<size_t>(1u, std::min(a0.size(), a1.size()));
                        uint32_t acc = 0u;
                        {
                            Inst& p0 = emit_inst(Op::FMul, st);
                            p0.operands = {lane_or_zero(a0, 0u), lane_or_zero(a1, 0u)};
                            acc = p0.id;
                        }
                        for (size_t k = 1u; k < n; ++k) {
                            Inst& fma = emit_inst(Op::FMad, st);
                            fma.operands = {lane_or_zero(a0, k), lane_or_zero(a1, k), acc};
                            acc = fma.id;
                        }
                        val_lanes[bi.val_id] = {acc};
                    } else if (cname.find("clamp") != std::string::npos) {
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        if (is_float_type(st)) {
                            for (size_t k = 0; k < n; ++k) {
                                uint32_t mx_id = 0u;
                                {
                                    Inst& mx = emit_inst(Op::FMax, st);
                                    mx.operands = {lane_or_zero(a0, k), lane_or_zero(a1, k)};
                                    mx_id = mx.id;
                                }
                                Inst& mn = emit_inst(Op::FMin, st);
                                mn.operands = {mx_id, lane_or_zero(a2, k)};
                                res[k] = mn.id;
                            }
                        } else {
                            const bool u = cname.find(".u.") != std::string::npos;
                            for (size_t k = 0; k < n; ++k) {
                                const uint32_t x = lane_or_zero(a0, k);
                                const uint32_t lo = lane_or_zero(a1, k);
                                const uint32_t hi = lane_or_zero(a2, k);
                                const uint32_t s_lo = emit_imin_imax(x, lo, true, u, st);
                                res[k] = emit_imin_imax(s_lo, hi, false, u, st);
                            }
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.find("fract") != std::string::npos) {
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0; k < n; ++k) {
                            const uint32_t x = lane_or_zero(a0, k);
                            uint32_t fl_id = 0u;
                            {
                                Inst& fl = emit_inst(Op::FFloor, st);
                                fl.operands = {x};
                                fl_id = fl.id;
                            }
                            Inst& sub = emit_inst(Op::FSub, st);
                            sub.operands = {x, fl_id};
                            res[k] = sub.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.find("powr") != std::string::npos || cname.find(".pow.") != std::string::npos ||
                               cname.find("fast_pow") != std::string::npos || cname == "air.pow") {
                        // Guard x <= 0 so log2(x) never generates NaN/-Inf that spreads through
                        // FP16 blur/SDF passes (e.g. negative Display P3 channels or 0^0).
                        // Keep intermediate log2(x) * y -> exp2 in FP32 even for FP16 powr: Adreno
                        // EFU log2/exp2 already run in FP32, so avoiding intermediate FP16 truncation
                        // both matches Apple AGX HDR PQ/HLG precision and removes 2 redundant covs.
                        const uint32_t zero_f = make_fconst(0.0f);
                        const uint32_t one_f = make_fconst(1.0f);
                        uint32_t min_pos_f32 = 0u;
                        {
                            Inst& mp = emit_inst(Op::ConstF32, ValueType::F32);
                            const float mv = is_half_type(st) ? 6.103515625e-5f : 1e-20f;
                            uint32_t mb = 0u;
                            std::memcpy(&mb, &mv, sizeof(mb));
                            mp.imm_bits = mb;
                            min_pos_f32 = mp.id;
                        }
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0; k < n; ++k) {
                            const uint32_t xk = lane_or_zero(a0, k);
                            const uint32_t yk = lane_or_zero(a1, k);
                            uint32_t x32 = xk;
                            uint32_t y32 = yk;
                            if (is_half_type(st)) {
                                {
                                    Inst& ex = emit_inst(Op::FPExt, ValueType::F32);
                                    ex.operands = {xk};
                                    x32 = ex.id;
                                }
                                {
                                    Inst& ey = emit_inst(Op::FPExt, ValueType::F32);
                                    ey.operands = {yk};
                                    y32 = ey.id;
                                }
                            }
                            uint32_t x_safe_id = 0u;
                            {
                                Inst& xm = emit_inst(Op::FMax, ValueType::F32);
                                xm.operands = {x32, min_pos_f32};
                                x_safe_id = xm.id;
                            }
                            uint32_t lg_id = 0u;
                            {
                                Inst& lg = emit_inst(Op::FLog2, ValueType::F32);
                                lg.operands = {x_safe_id};
                                lg_id = lg.id;
                            }
                            uint32_t mul_id = 0u;
                            {
                                Inst& mul = emit_inst(Op::FMul, ValueType::F32);
                                mul.operands = {lg_id, y32};
                                mul_id = mul.id;
                            }
                            uint32_t ex_id = 0u;
                            {
                                Inst& ex = emit_inst(Op::FExp2, ValueType::F32);
                                ex.operands = {mul_id};
                                ex_id = ex.id;
                            }
                            if (is_half_type(st)) {
                                Inst& tr = emit_inst(Op::FPTrunc, st);
                                tr.operands = {ex_id};
                                ex_id = tr.id;
                            }
                            uint32_t y_is_zero_id = 0u;
                            {
                                Inst& cy = emit_inst(Op::FCmp, ValueType::U32);
                                cy.comp = static_cast<uint8_t>(CmpPred::Eq);
                                cy.flag = is_half_type(st);
                                cy.operands = {yk, zero_f};
                                y_is_zero_id = cy.id;
                            }
                            uint32_t fallback_id = 0u;
                            {
                                Inst& fb = emit_inst(Op::Select, st);
                                fb.operands = {y_is_zero_id, one_f, zero_f};
                                fallback_id = fb.id;
                            }
                            uint32_t x_pos_id = 0u;
                            {
                                Inst& cx = emit_inst(Op::FCmp, ValueType::U32);
                                cx.comp = static_cast<uint8_t>(CmpPred::Gt);
                                cx.flag = is_half_type(st);
                                cx.operands = {xk, zero_f};
                                x_pos_id = cx.id;
                            }
                            Inst& sel = emit_inst(Op::Select, st);
                            sel.operands = {x_pos_id, ex_id, fallback_id};
                            res[k] = sel.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.find(".exp.") != std::string::npos || cname.find("fast_exp.") != std::string::npos ||
                               cname.find("llvm.exp.") != std::string::npos) {
                        const uint32_t log2e_id = make_fconst(1.44269504f);
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0; k < n; ++k) {
                            uint32_t mul_id = 0u;
                            {
                                Inst& mul = emit_inst(Op::FMul, st);
                                mul.operands = {lane_or_zero(a0, k), log2e_id};
                                mul_id = mul.id;
                            }
                            Inst& ex = emit_inst(Op::FExp2, st);
                            ex.operands = {mul_id};
                            res[k] = ex.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.find(".log.") != std::string::npos || cname.find("fast_log.") != std::string::npos ||
                               cname.find("llvm.log.") != std::string::npos) {
                        const uint32_t ln2_id = make_fconst(0.69314718f);
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0; k < n; ++k) {
                            uint32_t lg_id = 0u;
                            {
                                Inst& lg = emit_inst(Op::FLog2, st);
                                lg.operands = {lane_or_zero(a0, k)};
                                lg_id = lg.id;
                            }
                            Inst& mul = emit_inst(Op::FMul, st);
                            mul.operands = {lg_id, ln2_id};
                            res[k] = mul.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.all", 0) == 0 || cname.rfind("air.any", 0) == 0) {
                        const Op rop = (cname.rfind("air.all", 0) == 0) ? Op::BitAnd : Op::BitOr;
                        uint32_t acc = !a0.empty() ? a0[0] : zero_const(ValueType::U32);
                        for (size_t k = 1u; k < a0.size(); ++k) {
                            Inst& r = emit_inst(rop, ValueType::U32);
                            r.operands = {acc, a0[k]};
                            acc = r.id;
                        }
                        val_lanes[bi.val_id] = {acc};
                    } else if ((cname.find("dfdx") != std::string::npos || cname.find("dfdy") != std::string::npos ||
                                cname.find("fwidth") != std::string::npos) &&
                               st != ValueType::Void) {
                        std::vector<uint32_t> res(out_lanes);
                        const bool is_fs = (out_fn->stage == ShaderStage::Fragment);
                        const bool is_dx = (cname.find("dfdx") != std::string::npos);
                        const bool is_dy = (cname.find("dfdy") != std::string::npos);
                        const ValueType dt = is_half_type(st) ? ValueType::F16 : ValueType::F32;
                        for (uint32_t k = 0; k < out_lanes; ++k) {
                            if (!is_fs || a0.empty()) {
                                res[k] = zero_const(dt);
                            } else if (is_dx || is_dy) {
                                Inst& d = emit_inst(is_dx ? Op::DerivX : Op::DerivY, dt);
                                d.operands = {lane_or_zero(a0, k)};
                                res[k] = d.id;
                                out_fn->uses_derivs = true;
                            } else {
                                // fwidth(x) = abs(dfdx(x)) + abs(dfdy(x))
                                const uint32_t v = lane_or_zero(a0, k);
                                Inst& dx = emit_inst(Op::DerivX, dt);
                                dx.operands = {v};
                                const uint32_t dx_id = dx.id;
                                Inst& dy = emit_inst(Op::DerivY, dt);
                                dy.operands = {v};
                                const uint32_t dy_id = dy.id;
                                Inst& ax = emit_inst(Op::FAbs, dt);
                                ax.operands = {dx_id};
                                const uint32_t ax_id = ax.id;
                                Inst& ay = emit_inst(Op::FAbs, dt);
                                ay.operands = {dy_id};
                                const uint32_t ay_id = ay.id;
                                Inst& sum = emit_inst(Op::FAdd, dt);
                                sum.operands = {ax_id, ay_id};
                                res[k] = sum.id;
                                out_fn->uses_derivs = true;
                            }
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.unpack.unorm.rgb10a2", 0) == 0 ||
                               cname.rfind("air.unpack.snorm.rgb10a2", 0) == 0) {
                        // Exact RGB10A2 unpack BEFORE generic `air.unpack.`!
                        const uint32_t packed = !a0.empty() ? a0[0] : zero_const(ValueType::U32);
                        const bool is_sn = (cname.rfind("air.unpack.snorm.rgb10a2", 0) == 0);
                        const uint32_t neg1_id = is_sn ? make_f32_const(-1.0f) : 0u;
                        const uint32_t m10 = make_u32_const(0x3ffu);
                        const uint32_t m2 = make_u32_const(0x3u);
                        const uint32_t inv10 = make_f32_const(is_sn ? (1.0f / 511.0f) : (1.0f / 1023.0f));
                        const uint32_t inv2 = make_f32_const(is_sn ? 1.0f : (1.0f / 3.0f));
                        const uint32_t lsh[4] = {22u, 12u, 2u, 0u};
                        const uint32_t rsh[4] = {22u, 22u, 22u, 30u};
                        const uint32_t ush[4] = {0u, 10u, 20u, 30u};
                        std::vector<uint32_t> res(4u);
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            uint32_t flt_id = 0u;
                            if (is_sn) {
                                uint32_t cur = packed;
                                if (lsh[c] != 0u) {
                                    const uint32_t ls = make_u32_const(lsh[c]);
                                    Inst& sh = emit_inst(Op::Shl, ValueType::U32);
                                    sh.operands = {cur, ls};
                                    cur = sh.id;
                                }
                                const uint32_t rs = make_u32_const(rsh[c]);
                                uint32_t sx = 0u;
                                {
                                    Inst& sh = emit_inst(Op::AShr, ValueType::U32);
                                    sh.operands = {cur, rs};
                                    sx = sh.id;
                                }
                                Inst& cv = emit_inst(Op::SIToFP, ValueType::F32);
                                cv.operands = {sx};
                                flt_id = cv.id;
                            } else {
                                uint32_t cur = packed;
                                if (ush[c] != 0u) {
                                    const uint32_t rs = make_u32_const(ush[c]);
                                    Inst& sh = emit_inst(Op::Shr, ValueType::U32);
                                    sh.operands = {cur, rs};
                                    cur = sh.id;
                                }
                                if (c < 3u) {
                                    Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                    an.operands = {cur, m10};
                                    cur = an.id;
                                } else {
                                    Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                    an.operands = {cur, m2};
                                    cur = an.id;
                                }
                                Inst& cv = emit_inst(Op::UIToFP, ValueType::F32);
                                cv.operands = {cur};
                                flt_id = cv.id;
                            }
                            uint32_t val = 0u;
                            {
                                Inst& ml = emit_inst(Op::FMul, ValueType::F32);
                                ml.operands = {flt_id, (c < 3u) ? inv10 : inv2};
                                val = ml.id;
                            }
                            if (is_sn) {
                                Inst& mx = emit_inst(Op::FMax, ValueType::F32);
                                mx.operands = {val, neg1_id};
                                val = mx.id;
                            }
                            res[c] = from_f32(val, st);
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.unpack.unorm.rg11b10f", 0) == 0) {
                        // Exact 11/11/10 unsigned floating-point decode (5-bit exp bias 15, 6/6/5-bit mant).
                        const uint32_t packed = !a0.empty() ? a0[0] : zero_const(ValueType::U32);
                        const uint32_t c_zero = make_u32_const(0u);
                        const uint32_t c_31 = make_u32_const(31u);
                        const uint32_t c_112 = make_u32_const(112u);
                        const uint32_t c_255 = make_u32_const(255u);
                        const uint32_t c_23 = make_u32_const(23u);
                        const uint32_t shifts[3] = {0u, 11u, 22u};
                        const uint32_t mbits[3] = {6u, 6u, 5u};
                        std::vector<uint32_t> res(std::max<uint32_t>(3u, out_lanes), make_fconst(1.0f));
                        for (uint32_t c = 0u; c < 3u; ++c) {
                            const uint32_t mb = mbits[c];
                            const uint32_t mmask = make_u32_const((1u << mb) - 1u);
                            const uint32_t c_mb = make_u32_const(mb);
                            const uint32_t c_msh = make_u32_const(23u - mb);
                            const uint32_t sub_sc = make_f32_const(mb == 6u ? (1.0f / 1048576.0f) : (1.0f / 524288.0f));
                            uint32_t cur = packed;
                            if (shifts[c] != 0u) {
                                const uint32_t sh = make_u32_const(shifts[c]);
                                Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                                sr.operands = {cur, sh};
                                cur = sr.id;
                            }
                            uint32_t e0 = 0u, e = 0u, m = 0u, e_is0 = 0u, e_is31 = 0u;
                            uint32_t e_plus = 0u, e32 = 0u, esh = 0u, msh = 0u, bits = 0u, nf = 0u, mf = 0u, sf = 0u, vf = 0u;
                            {
                                Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                                sr.operands = {cur, c_mb};
                                e0 = sr.id;
                            }
                            {
                                Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                an.operands = {e0, c_31};
                                e = an.id;
                            }
                            {
                                Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                an.operands = {cur, mmask};
                                m = an.id;
                            }
                            {
                                Inst& cp = emit_inst(Op::ICmp, ValueType::U32);
                                cp.comp = static_cast<uint8_t>(CmpPred::Eq);
                                cp.operands = {e, c_zero};
                                e_is0 = cp.id;
                            }
                            {
                                Inst& cp = emit_inst(Op::ICmp, ValueType::U32);
                                cp.comp = static_cast<uint8_t>(CmpPred::Eq);
                                cp.operands = {e, c_31};
                                e_is31 = cp.id;
                            }
                            {
                                Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                                ad.operands = {e, c_112};
                                e_plus = ad.id;
                            }
                            {
                                Inst& sl = emit_inst(Op::Select, ValueType::U32);
                                sl.operands = {e_is31, c_255, e_plus};
                                e32 = sl.id;
                            }
                            {
                                Inst& sh = emit_inst(Op::Shl, ValueType::U32);
                                sh.operands = {e32, c_23};
                                esh = sh.id;
                            }
                            {
                                Inst& sh = emit_inst(Op::Shl, ValueType::U32);
                                sh.operands = {m, c_msh};
                                msh = sh.id;
                            }
                            {
                                Inst& bo = emit_inst(Op::BitOr, ValueType::U32);
                                bo.operands = {esh, msh};
                                bits = bo.id;
                            }
                            {
                                Inst& mv = emit_inst(Op::Mov, ValueType::F32);
                                mv.operands = {bits};
                                nf = mv.id;
                            }
                            {
                                Inst& cv = emit_inst(Op::UIToFP, ValueType::F32);
                                cv.operands = {m};
                                mf = cv.id;
                            }
                            {
                                Inst& ml = emit_inst(Op::FMul, ValueType::F32);
                                ml.operands = {mf, sub_sc};
                                sf = ml.id;
                            }
                            {
                                Inst& sl = emit_inst(Op::Select, ValueType::F32);
                                sl.operands = {e_is0, sf, nf};
                                vf = sl.id;
                            }
                            res[c] = from_f32(vf, st);
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.unpack.unorm.rgb9e5", 0) == 0) {
                        // Exact RGB9E5 shared-exponent decode: ch * 2^(E - 24).
                        const uint32_t packed = !a0.empty() ? a0[0] : zero_const(ValueType::U32);
                        const uint32_t c_27 = make_u32_const(27u);
                        const uint32_t c_31 = make_u32_const(31u);
                        const uint32_t c_m9 = make_u32_const(0x1ffu);
                        const uint32_t c_24f = make_f32_const(24.0f);
                        uint32_t e0 = 0u, eu = 0u, ef = 0u, esub = 0u, scale = 0u;
                        {
                            Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                            sr.operands = {packed, c_27};
                            e0 = sr.id;
                        }
                        {
                            Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                            an.operands = {e0, c_31};
                            eu = an.id;
                        }
                        {
                            Inst& cv = emit_inst(Op::UIToFP, ValueType::F32);
                            cv.operands = {eu};
                            ef = cv.id;
                        }
                        {
                            Inst& sb = emit_inst(Op::FSub, ValueType::F32);
                            sb.operands = {ef, c_24f};
                            esub = sb.id;
                        }
                        {
                            Inst& ex = emit_inst(Op::FExp2, ValueType::F32);
                            ex.operands = {esub};
                            scale = ex.id;
                        }
                        std::vector<uint32_t> res(std::max<uint32_t>(3u, out_lanes), make_fconst(1.0f));
                        for (uint32_t c = 0u; c < 3u; ++c) {
                            uint32_t cur = packed;
                            if (c > 0u) {
                                const uint32_t sh = make_u32_const(c * 9u);
                                Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                                sr.operands = {cur, sh};
                                cur = sr.id;
                            }
                            uint32_t mu = 0u, mf = 0u, vf = 0u;
                            {
                                Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                an.operands = {cur, c_m9};
                                mu = an.id;
                            }
                            {
                                Inst& cv = emit_inst(Op::UIToFP, ValueType::F32);
                                cv.operands = {mu};
                                mf = cv.id;
                            }
                            {
                                Inst& ml = emit_inst(Op::FMul, ValueType::F32);
                                ml.operands = {mf, scale};
                                vf = ml.id;
                            }
                            res[c] = from_f32(vf, st);
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.unpack.unorm.rgb565", 0) == 0) {
                        const uint32_t packed = !a0.empty() ? a0[0] : zero_const(ValueType::U32);
                        const uint32_t masks[3] = {0x1fu, 0x3fu, 0x1fu};
                        const uint32_t shifts[3] = {0u, 5u, 11u};
                        const float invs[3] = {1.0f / 31.0f, 1.0f / 63.0f, 1.0f / 31.0f};
                        std::vector<uint32_t> res(std::max<uint32_t>(3u, out_lanes), make_fconst(1.0f));
                        for (uint32_t c = 0u; c < 3u; ++c) {
                            uint32_t cur = packed;
                            if (shifts[c] != 0u) {
                                const uint32_t sh = make_u32_const(shifts[c]);
                                Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                                sr.operands = {cur, sh};
                                cur = sr.id;
                            }
                            uint32_t mu = 0u, mf = 0u, vf = 0u;
                            {
                                const uint32_t mk = make_u32_const(masks[c]);
                                Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                an.operands = {cur, mk};
                                mu = an.id;
                            }
                            {
                                Inst& cv = emit_inst(Op::UIToFP, ValueType::F32);
                                cv.operands = {mu};
                                mf = cv.id;
                            }
                            {
                                const uint32_t iv = make_f32_const(invs[c]);
                                Inst& ml = emit_inst(Op::FMul, ValueType::F32);
                                ml.operands = {mf, iv};
                                vf = ml.id;
                            }
                            res[c] = from_f32(vf, st);
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.unpack.unorm4x8.srgb", 0) == 0) {
                        // Unpack 4x8 unorm with IEC 61966-2-1 sRGB -> linear on RGB (alpha stays linear).
                        const uint32_t packed = !a0.empty() ? a0[0] : zero_const(ValueType::U32);
                        const uint32_t m8 = make_u32_const(0xffu);
                        const uint32_t inv255 = make_f32_const(1.0f / 255.0f);
                        const uint32_t c_th = make_f32_const(0.04045f);
                        const uint32_t c_inv1292 = make_f32_const(1.0f / 12.92f);
                        const uint32_t c_055 = make_f32_const(0.055f);
                        const uint32_t c_inv1055 = make_f32_const(1.0f / 1.055f);
                        const uint32_t c_24 = make_f32_const(2.4f);
                        const uint32_t c_eps = make_f32_const(1e-20f);
                        std::vector<uint32_t> res(4u);
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            uint32_t cur = packed;
                            if (c > 0u) {
                                const uint32_t sh = make_u32_const(c * 8u);
                                Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                                sr.operands = {cur, sh};
                                cur = sr.id;
                            }
                            if (c < 3u) {
                                Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                an.operands = {cur, m8};
                                cur = an.id;
                            }
                            uint32_t uf = 0u, x = 0u;
                            {
                                Inst& cv = emit_inst(Op::UIToFP, ValueType::F32);
                                cv.operands = {cur};
                                uf = cv.id;
                            }
                            {
                                Inst& ml = emit_inst(Op::FMul, ValueType::F32);
                                ml.operands = {uf, inv255};
                                x = ml.id;
                            }
                            uint32_t out_f = x;
                            if (c < 3u) {
                                uint32_t lo = 0u, a055 = 0u, base = 0u, bsafe = 0u, lg = 0u, pw = 0u, hi = 0u, is_lo = 0u;
                                {
                                    Inst& i = emit_inst(Op::FMul, ValueType::F32);
                                    i.operands = {x, c_inv1292};
                                    lo = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FAdd, ValueType::F32);
                                    i.operands = {x, c_055};
                                    a055 = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FMul, ValueType::F32);
                                    i.operands = {a055, c_inv1055};
                                    base = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FMax, ValueType::F32);
                                    i.operands = {base, c_eps};
                                    bsafe = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FLog2, ValueType::F32);
                                    i.operands = {bsafe};
                                    lg = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FMul, ValueType::F32);
                                    i.operands = {lg, c_24};
                                    pw = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FExp2, ValueType::F32);
                                    i.operands = {pw};
                                    hi = i.id;
                                }
                                {
                                    Inst& cp = emit_inst(Op::FCmp, ValueType::U32);
                                    cp.comp = static_cast<uint8_t>(CmpPred::Le);
                                    cp.operands = {x, c_th};
                                    is_lo = cp.id;
                                }
                                Inst& sl = emit_inst(Op::Select, ValueType::F32);
                                sl.operands = {is_lo, lo, hi};
                                out_f = sl.id;
                            }
                            res[c] = from_f32(out_f, st);
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.unpack.uint4x4", 0) == 0 ||
                               cname.rfind("air.unpack.sint4x4", 0) == 0) {
                        const uint32_t packed = !a0.empty() ? a0[0] : zero_const(ValueType::U32);
                        const bool is_sn = (cname.rfind("air.unpack.sint4x4", 0) == 0);
                        const uint32_t m4 = make_u32_const(0xfu);
                        const uint32_t c_28 = make_u32_const(28u);
                        std::vector<uint32_t> res(4u);
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            uint32_t cur = packed;
                            if (is_sn) {
                                const uint32_t ls = make_u32_const(28u - c * 4u);
                                Inst& sh = emit_inst(Op::Shl, ValueType::U32);
                                sh.operands = {cur, ls};
                                const uint32_t t = sh.id;
                                Inst& sr = emit_inst(Op::AShr, ValueType::U32);
                                sr.operands = {t, c_28};
                                cur = sr.id;
                            } else {
                                if (c > 0u) {
                                    const uint32_t rs = make_u32_const(c * 4u);
                                    Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                                    sr.operands = {cur, rs};
                                    cur = sr.id;
                                }
                                Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                an.operands = {cur, m4};
                                cur = an.id;
                            }
                            if (is_float_type(st)) {
                                Inst& cv = emit_inst(is_sn ? Op::SIToFP : Op::UIToFP, st);
                                cv.operands = {cur};
                                res[c] = cv.id;
                            } else if (is_half_type(st)) {
                                Inst& tr = emit_inst(Op::ITrunc, st);
                                tr.operands = {cur};
                                res[c] = tr.id;
                            } else {
                                res[c] = cur;
                            }
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.unpack.f.pn4e4m3", 0) == 0) {
                        // Unpack 4 packed FP8 E4M3 bytes (bias 7, 4-bit exp, 3-bit mant) to F16/F32.
                        const uint32_t packed = !a0.empty() ? a0[0] : zero_const(ValueType::U32);
                        const uint32_t c_m3 = make_u32_const(0x7u);
                        const uint32_t c_m4 = make_u32_const(0xfu);
                        const uint32_t c_3 = make_u32_const(3u);
                        const uint32_t c_7 = make_u32_const(7u);
                        const uint32_t c_1 = make_u32_const(1u);
                        const uint32_t c_120 = make_u32_const(120u);
                        const uint32_t c_20 = make_u32_const(20u);
                        const uint32_t c_23 = make_u32_const(23u);
                        const uint32_t c_31 = make_u32_const(31u);
                        const uint32_t c_0 = make_u32_const(0u);
                        const uint32_t c_sub = make_f32_const(1.0f / 512.0f);
                        std::vector<uint32_t> res(std::max<uint32_t>(4u, out_lanes), zero_const(st));
                        for (uint32_t c = 0u; c < 4u; ++c) {
                            uint32_t b = packed;
                            if (c > 0u) {
                                const uint32_t sh = make_u32_const(c * 8u);
                                Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                                sr.operands = {b, sh};
                                b = sr.id;
                            }
                            uint32_t sgn = 0u, e0 = 0u, e = 0u, m = 0u, e0p = 0u;
                            uint32_t esh = 0u, msh = 0u, ssh = 0u, fb1 = 0u, fb2 = 0u, nf = 0u, mf = 0u, sf = 0u, nsf = 0u, s_nz = 0u, sf2 = 0u, vf = 0u;
                            {
                                Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                                sr.operands = {b, c_7};
                                const uint32_t t = sr.id;
                                Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                an.operands = {t, c_1};
                                sgn = an.id;
                            }
                            {
                                Inst& sr = emit_inst(Op::Shr, ValueType::U32);
                                sr.operands = {b, c_3};
                                e0 = sr.id;
                            }
                            {
                                Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                an.operands = {e0, c_m4};
                                e = an.id;
                            }
                            {
                                Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                an.operands = {b, c_m3};
                                m = an.id;
                            }
                            {
                                Inst& cp = emit_inst(Op::ICmp, ValueType::U32);
                                cp.comp = static_cast<uint8_t>(CmpPred::Eq);
                                cp.operands = {e, c_0};
                                e0p = cp.id;
                            }
                            {
                                Inst& ad = emit_inst(Op::IAdd, ValueType::U32);
                                ad.operands = {e, c_120};
                                const uint32_t e32 = ad.id;
                                Inst& sh = emit_inst(Op::Shl, ValueType::U32);
                                sh.operands = {e32, c_23};
                                esh = sh.id;
                            }
                            {
                                Inst& sh = emit_inst(Op::Shl, ValueType::U32);
                                sh.operands = {m, c_20};
                                msh = sh.id;
                            }
                            {
                                Inst& sh = emit_inst(Op::Shl, ValueType::U32);
                                sh.operands = {sgn, c_31};
                                ssh = sh.id;
                            }
                            {
                                Inst& bo = emit_inst(Op::BitOr, ValueType::U32);
                                bo.operands = {esh, msh};
                                fb1 = bo.id;
                            }
                            {
                                Inst& bo = emit_inst(Op::BitOr, ValueType::U32);
                                bo.operands = {fb1, ssh};
                                fb2 = bo.id;
                            }
                            {
                                Inst& mv = emit_inst(Op::Mov, ValueType::F32);
                                mv.operands = {fb2};
                                nf = mv.id;
                            }
                            {
                                Inst& cv = emit_inst(Op::UIToFP, ValueType::F32);
                                cv.operands = {m};
                                mf = cv.id;
                            }
                            {
                                Inst& ml = emit_inst(Op::FMul, ValueType::F32);
                                ml.operands = {mf, c_sub};
                                sf = ml.id;
                            }
                            {
                                Inst& ng = emit_inst(Op::FNeg, ValueType::F32);
                                ng.operands = {sf};
                                nsf = ng.id;
                            }
                            {
                                Inst& cp = emit_inst(Op::ICmp, ValueType::U32);
                                cp.comp = static_cast<uint8_t>(CmpPred::Ne);
                                cp.operands = {sgn, c_0};
                                s_nz = cp.id;
                            }
                            {
                                Inst& sl = emit_inst(Op::Select, ValueType::F32);
                                sl.operands = {s_nz, nsf, sf};
                                sf2 = sl.id;
                            }
                            {
                                Inst& sl = emit_inst(Op::Select, ValueType::F32);
                                sl.operands = {e0p, sf2, nf};
                                vf = sl.id;
                            }
                            res[c] = from_f32(vf, st);
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.unpack.", 0) == 0 && is_float_type(st)) {
                        const uint32_t packed = !a0.empty() ? a0[0] : zero_const(ValueType::U32);
                        const bool is_4x8 = (cname.find("4x8") != std::string::npos);
                        const bool is_2x16 = (cname.find("2x16") != std::string::npos);
                        const bool is_snorm = (cname.find("snorm") != std::string::npos);
                        const uint32_t lanes_n = is_4x8 ? 4u : (is_2x16 ? 2u : out_lanes);
                        const uint32_t bits_per = is_2x16 ? 16u : 8u;
                        const uint32_t mask_val = (bits_per == 16u) ? 0xffffu : 0xffu;
                        const float inv_scale =
                            is_2x16 ? (is_snorm ? (1.0f / 32767.0f) : (1.0f / 65535.0f))
                                    : (is_snorm ? (1.0f / 127.0f) : (1.0f / 255.0f));
                        const uint32_t inv_id = make_f32_const(inv_scale);
                        const uint32_t mask_id = make_u32_const(mask_val);
                        const uint32_t neg1_id = is_snorm ? make_f32_const(-1.0f) : 0u;
                        std::vector<uint32_t> res(lanes_n);
                        for (uint32_t c = 0u; c < lanes_n; ++c) {
                            uint32_t flt_id = 0u;
                            if (is_snorm) {
                                const uint32_t lshift = 32u - (c + 1u) * bits_per;
                                const uint32_t rshift = 32u - bits_per;
                                uint32_t cur = packed;
                                if (lshift != 0u) {
                                    const uint32_t ls_id = make_u32_const(lshift);
                                    Inst& shl = emit_inst(Op::Shl, ValueType::U32);
                                    shl.operands = {cur, ls_id};
                                    cur = shl.id;
                                }
                                const uint32_t rs_id = make_u32_const(rshift);
                                uint32_t sext_id = 0u;
                                {
                                    Inst& ashr = emit_inst(Op::AShr, ValueType::U32);
                                    ashr.operands = {cur, rs_id};
                                    sext_id = ashr.id;
                                }
                                Inst& cvt = emit_inst(Op::SIToFP, ValueType::F32);
                                cvt.operands = {sext_id};
                                flt_id = cvt.id;
                            } else {
                                uint32_t cur = packed;
                                const uint32_t rshift = c * bits_per;
                                if (rshift != 0u) {
                                    const uint32_t rs_id = make_u32_const(rshift);
                                    Inst& lshr = emit_inst(Op::Shr, ValueType::U32);
                                    lshr.operands = {cur, rs_id};
                                    cur = lshr.id;
                                }
                                if (c + 1u < lanes_n) {
                                    Inst& masked = emit_inst(Op::BitAnd, ValueType::U32);
                                    masked.operands = {cur, mask_id};
                                    cur = masked.id;
                                }
                                Inst& cvt = emit_inst(Op::UIToFP, ValueType::F32);
                                cvt.operands = {cur};
                                flt_id = cvt.id;
                            }
                            uint32_t val_f32 = 0u;
                            {
                                Inst& mul = emit_inst(Op::FMul, ValueType::F32);
                                mul.operands = {flt_id, inv_id};
                                val_f32 = mul.id;
                            }
                            if (is_snorm) {
                                Inst& cl = emit_inst(Op::FMax, ValueType::F32);
                                cl.operands = {val_f32, neg1_id};
                                val_f32 = cl.id;
                            }
                            res[c] = from_f32(val_f32, st);
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.pack.unorm.rgb10a2", 0) == 0 ||
                               cname.rfind("air.pack.unorm4x8.srgb", 0) == 0 ||
                               cname.rfind("air.pack.unorm2x16", 0) == 0 ||
                               cname.rfind("air.pack.snorm2x16", 0) == 0 ||
                               cname.rfind("air.pack.snorm4x8", 0) == 0 ||
                               cname.rfind("air.pack.unorm.rgb565", 0) == 0 ||
                               cname.rfind("air.pack.unorm4x8", 0) == 0) {
                        const uint32_t src_vid = (bi.ops.size() > 1u) ? static_cast<uint32_t>(bi.ops[1]) : 0u;
                        const ValueType src_st =
                            (src_vid < values.size())
                                ? local_mod.scalar_snap_type(values[src_vid].type_id)
                                : ValueType::F32;
                        const bool is_10a2 = (cname.rfind("air.pack.unorm.rgb10a2", 0) == 0);
                        const bool is_srgb = (cname.rfind("air.pack.unorm4x8.srgb", 0) == 0);
                        const bool is_u2x16 = (cname.rfind("air.pack.unorm2x16", 0) == 0);
                        const bool is_s2x16 = (cname.rfind("air.pack.snorm2x16", 0) == 0);
                        const bool is_s4x8 = (cname.rfind("air.pack.snorm4x8", 0) == 0);
                        const bool is_565 = (cname.rfind("air.pack.unorm.rgb565", 0) == 0);
                        const bool is_sn = is_s2x16 || is_s4x8;
                        const uint32_t ncomp = is_565 ? 3u : ((is_u2x16 || is_s2x16) ? 2u : 4u);
                        const uint32_t half_c = make_f32_const(0.5f);
                        const uint32_t neg_half_c = make_f32_const(-0.5f);
                        const uint32_t zero_f = zero_const(ValueType::F32);
                        const uint32_t neg1_c = make_f32_const(-1.0f);
                        const uint32_t pos1_c = make_f32_const(1.0f);
                        const float scales_565[3] = {31.0f, 63.0f, 31.0f};
                        const uint32_t shifts_565[3] = {0u, 5u, 11u};
                        const float scales_10a2[4] = {1023.0f, 1023.0f, 1023.0f, 3.0f};
                        const uint32_t shifts_10a2[4] = {0u, 10u, 20u, 30u};
                        uint32_t acc = zero_const(ValueType::U32);
                        for (uint32_t c = 0u; c < ncomp; ++c) {
                            uint32_t fv = (c < a0.size()) ? a0[c] : zero_const(src_st);
                            fv = to_f32(fv, src_st);
                            uint32_t ui_id = 0u;
                            if (is_sn) {
                                const float sc = is_s2x16 ? 32767.0f : 127.0f;
                                const uint32_t mask_v = make_u32_const(is_s2x16 ? 0xffffu : 0xffu);
                                const uint32_t sc_c = make_f32_const(sc);
                                uint32_t c1 = 0u, cl = 0u, scaled = 0u, is_neg = 0u, bias = 0u, rnd = 0u, si = 0u;
                                {
                                    Inst& i = emit_inst(Op::FMax, ValueType::F32);
                                    i.operands = {fv, neg1_c};
                                    c1 = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FMin, ValueType::F32);
                                    i.operands = {c1, pos1_c};
                                    cl = i.id;
                                }
                                {
                                    Inst& i = emit_inst(Op::FMul, ValueType::F32);
                                    i.operands = {cl, sc_c};
                                    scaled = i.id;
                                }
                                {
                                    Inst& cp = emit_inst(Op::FCmp, ValueType::U32);
                                    cp.comp = static_cast<uint8_t>(CmpPred::Lt);
                                    cp.operands = {scaled, zero_f};
                                    is_neg = cp.id;
                                }
                                {
                                    Inst& sl = emit_inst(Op::Select, ValueType::F32);
                                    sl.operands = {is_neg, neg_half_c, half_c};
                                    bias = sl.id;
                                }
                                {
                                    Inst& ad = emit_inst(Op::FAdd, ValueType::F32);
                                    ad.operands = {scaled, bias};
                                    rnd = ad.id;
                                }
                                {
                                    Inst& cv = emit_inst(Op::FPToSI, ValueType::U32);
                                    cv.operands = {rnd};
                                    si = cv.id;
                                }
                                Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                an.operands = {si, mask_v};
                                ui_id = an.id;
                            } else {
                                uint32_t sat_id = 0u;
                                {
                                    Inst& sat = emit_inst(Op::FSat, ValueType::F32);
                                    sat.operands = {fv};
                                    sat_id = sat.id;
                                }
                                if (is_srgb && c < 3u) {
                                    // Linear -> sRGB transfer on RGB channels (alpha stays linear).
                                    const uint32_t c_th = make_f32_const(0.0031308f);
                                    const uint32_t c_1292 = make_f32_const(12.92f);
                                    const uint32_t c_1055 = make_f32_const(1.055f);
                                    const uint32_t c_m055 = make_f32_const(-0.055f);
                                    const uint32_t c_inv24 = make_f32_const(1.0f / 2.4f);
                                    const uint32_t c_eps = make_f32_const(1e-20f);
                                    uint32_t lo = 0u, bs = 0u, lg = 0u, pw = 0u, ex = 0u, hi = 0u, is_lo = 0u, sr = 0u;
                                    {
                                        Inst& i = emit_inst(Op::FMul, ValueType::F32);
                                        i.operands = {sat_id, c_1292};
                                        lo = i.id;
                                    }
                                    {
                                        Inst& i = emit_inst(Op::FMax, ValueType::F32);
                                        i.operands = {sat_id, c_eps};
                                        bs = i.id;
                                    }
                                    {
                                        Inst& i = emit_inst(Op::FLog2, ValueType::F32);
                                        i.operands = {bs};
                                        lg = i.id;
                                    }
                                    {
                                        Inst& i = emit_inst(Op::FMul, ValueType::F32);
                                        i.operands = {lg, c_inv24};
                                        pw = i.id;
                                    }
                                    {
                                        Inst& i = emit_inst(Op::FExp2, ValueType::F32);
                                        i.operands = {pw};
                                        ex = i.id;
                                    }
                                    {
                                        Inst& i = emit_inst(Op::FMad, ValueType::F32);
                                        i.operands = {ex, c_1055, c_m055};
                                        hi = i.id;
                                    }
                                    {
                                        Inst& cp = emit_inst(Op::FCmp, ValueType::U32);
                                        cp.comp = static_cast<uint8_t>(CmpPred::Le);
                                        cp.operands = {sat_id, c_th};
                                        is_lo = cp.id;
                                    }
                                    {
                                        Inst& sl = emit_inst(Op::Select, ValueType::F32);
                                        sl.operands = {is_lo, lo, hi};
                                        sr = sl.id;
                                    }
                                    Inst& st2 = emit_inst(Op::FSat, ValueType::F32);
                                    st2.operands = {sr};
                                    sat_id = st2.id;
                                }
                                const float sc = is_565 ? scales_565[c]
                                                        : (is_10a2 ? scales_10a2[c]
                                                                   : (is_u2x16 ? 65535.0f : 255.0f));
                                const uint32_t scale_id = make_f32_const(sc);
                                uint32_t mad_id = 0u;
                                {
                                    Inst& mad = emit_inst(Op::FMad, ValueType::F32);
                                    mad.operands = {sat_id, scale_id, half_c};
                                    mad_id = mad.id;
                                }
                                Inst& cvt = emit_inst(Op::FPToUI, ValueType::U32);
                                cvt.operands = {mad_id};
                                ui_id = cvt.id;
                            }
                            const uint32_t sh = is_565 ? shifts_565[c]
                                                       : (is_10a2 ? shifts_10a2[c]
                                                                  : ((is_u2x16 || is_s2x16) ? (c * 16u) : (c * 8u)));
                            if (sh != 0u) {
                                const uint32_t sh_id = make_u32_const(sh);
                                Inst& shl = emit_inst(Op::Shl, ValueType::U32);
                                shl.operands = {ui_id, sh_id};
                                ui_id = shl.id;
                            }
                            if (c == 0u) {
                                acc = ui_id;
                            } else {
                                Inst& bor = emit_inst(Op::BitOr, ValueType::U32);
                                bor.operands = {acc, ui_id};
                                acc = bor.id;
                            }
                        }
                        if (st == ValueType::U16 || st == ValueType::I16) {
                            Inst& tr = emit_inst(Op::ITrunc, st);
                            tr.operands = {acc};
                            acc = tr.id;
                        }
                        val_lanes[bi.val_id] = {acc};
                    } else if (cname.rfind("air.pack.sint2x8", 0) == 0 ||
                               cname.rfind("air.pack.s.v4i8", 0) == 0 ||
                               cname.rfind("air.pack.u.v4i8", 0) == 0) {
                        const uint32_t ncomp = (cname.rfind("air.pack.sint2x8", 0) == 0) ? 2u : 4u;
                        const uint32_t m8 = make_u32_const(0xffu);
                        uint32_t acc = zero_const(ValueType::U32);
                        for (uint32_t c = 0u; c < ncomp; ++c) {
                            uint32_t v = (c < a0.size()) ? a0[c] : zero_const(ValueType::U32);
                            const uint32_t src_vid = (bi.ops.size() > 1u) ? static_cast<uint32_t>(bi.ops[1]) : 0u;
                            if (src_vid < values.size() &&
                                is_half_type(local_mod.scalar_snap_type(values[src_vid].type_id))) {
                                Inst& z = emit_inst(Op::ZExt, ValueType::U32);
                                z.operands = {v};
                                v = z.id;
                            }
                            uint32_t b = 0u;
                            {
                                Inst& an = emit_inst(Op::BitAnd, ValueType::U32);
                                an.operands = {v, m8};
                                b = an.id;
                            }
                            if (c > 0u) {
                                const uint32_t sh = make_u32_const(c * 8u);
                                Inst& sl = emit_inst(Op::Shl, ValueType::U32);
                                sl.operands = {b, sh};
                                b = sl.id;
                            }
                            if (c == 0u) {
                                acc = b;
                            } else {
                                Inst& bo = emit_inst(Op::BitOr, ValueType::U32);
                                bo.operands = {acc, b};
                                acc = bo.id;
                            }
                        }
                        if (is_half_type(st)) {
                            Inst& tr = emit_inst(Op::ITrunc, st);
                            tr.operands = {acc};
                            acc = tr.id;
                        }
                        val_lanes[bi.val_id] = {acc};
                    } else if (cname.rfind("air.sign.", 0) == 0 && is_float_type(st)) {
                        const uint32_t z_id = zero_const(st);
                        const uint32_t pos1_id = make_fconst(1.0f);
                        const uint32_t neg1_id = make_fconst(-1.0f);
                        const bool is_h = is_half_type(st);
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0; k < n; ++k) {
                            const uint32_t x = lane_or_zero(a0, k);
                            uint32_t gt_id = 0u;
                            {
                                Inst& cmp = emit_inst(Op::FCmp, ValueType::U32);
                                cmp.comp = static_cast<uint8_t>(CmpPred::Gt);
                                cmp.flag = is_h;
                                cmp.operands = {x, z_id};
                                gt_id = cmp.id;
                            }
                            uint32_t lt_id = 0u;
                            {
                                Inst& cmp = emit_inst(Op::FCmp, ValueType::U32);
                                cmp.comp = static_cast<uint8_t>(CmpPred::Lt);
                                cmp.flag = is_h;
                                cmp.operands = {x, z_id};
                                lt_id = cmp.id;
                            }
                            uint32_t nz_id = 0u;
                            {
                                Inst& sel = emit_inst(Op::Select, st);
                                sel.operands = {lt_id, neg1_id, z_id};
                                nz_id = sel.id;
                            }
                            Inst& sel2 = emit_inst(Op::Select, st);
                            sel2.operands = {gt_id, pos1_id, nz_id};
                            res[k] = sel2.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if ((cname.find("atan2") != std::string::npos ||
                                cname.find(".atan.") != std::string::npos ||
                                cname.find("fast_atan.") != std::string::npos) &&
                               is_float_type(st)) {
                        const bool is_atan2 = (cname.find("atan2") != std::string::npos);
                        // Abramowitz & Stegun 4.4.49 5-term minimax polynomial on [0, 1]
                        // (max error < 1.15e-5 rad), evaluated in F32 for full dynamic range.
                        const uint32_t c0_id = make_f32_const(0.9998660f);
                        const uint32_t c1_id = make_f32_const(-0.3302995f);
                        const uint32_t c2_id = make_f32_const(0.1801410f);
                        const uint32_t c3_id = make_f32_const(-0.0851330f);
                        const uint32_t c4_id = make_f32_const(0.0208351f);
                        const uint32_t eps_id = make_f32_const(1e-20f);
                        const uint32_t pi_id = make_f32_const(3.14159265f);
                        const uint32_t half_pi_id = make_f32_const(1.57079633f);
                        const uint32_t one_id = make_f32_const(1.0f);
                        const uint32_t z32_id = zero_const(ValueType::F32);
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0; k < n; ++k) {
                            const uint32_t y_id = to_f32(lane_or_zero(a0, k), st);
                            const uint32_t x_id = is_atan2 ? to_f32(lane_or_zero(a1, k), st) : one_id;
                            uint32_t ax_id = 0u, ay_id = 0u;
                            {
                                Inst& ax = emit_inst(Op::FAbs, ValueType::F32);
                                ax.operands = {x_id};
                                ax_id = ax.id;
                            }
                            {
                                Inst& ay = emit_inst(Op::FAbs, ValueType::F32);
                                ay.operands = {y_id};
                                ay_id = ay.id;
                            }
                            uint32_t mn_id = 0u, mx_id = 0u, den_id = 0u, rcp_id = 0u, t_id = 0u, t2_id = 0u;
                            {
                                Inst& mn = emit_inst(Op::FMin, ValueType::F32);
                                mn.operands = {ax_id, ay_id};
                                mn_id = mn.id;
                            }
                            {
                                Inst& mx = emit_inst(Op::FMax, ValueType::F32);
                                mx.operands = {ax_id, ay_id};
                                mx_id = mx.id;
                            }
                            {
                                Inst& dn = emit_inst(Op::FMax, ValueType::F32);
                                dn.operands = {mx_id, eps_id};
                                den_id = dn.id;
                            }
                            {
                                Inst& rc = emit_inst(Op::FRcp, ValueType::F32);
                                rc.operands = {den_id};
                                rcp_id = rc.id;
                            }
                            {
                                Inst& tv = emit_inst(Op::FMul, ValueType::F32);
                                tv.operands = {mn_id, rcp_id};
                                t_id = tv.id;
                            }
                            {
                                Inst& t2 = emit_inst(Op::FMul, ValueType::F32);
                                t2.operands = {t_id, t_id};
                                t2_id = t2.id;
                            }
                            uint32_t p_id = c4_id;
                            for (uint32_t ck : {c3_id, c2_id, c1_id, c0_id}) {
                                Inst& m = emit_inst(Op::FMad, ValueType::F32);
                                m.operands = {p_id, t2_id, ck};
                                p_id = m.id;
                            }
                            {
                                Inst& pm = emit_inst(Op::FMul, ValueType::F32);
                                pm.operands = {p_id, t_id};
                                p_id = pm.id;
                            }
                            uint32_t cmp_yx = 0u, sub_hp = 0u, r_id = 0u;
                            {
                                Inst& c = emit_inst(Op::FCmp, ValueType::U32);
                                c.comp = static_cast<uint8_t>(CmpPred::Gt);
                                c.flag = false;
                                c.operands = {ay_id, ax_id};
                                cmp_yx = c.id;
                            }
                            {
                                Inst& s = emit_inst(Op::FSub, ValueType::F32);
                                s.operands = {half_pi_id, p_id};
                                sub_hp = s.id;
                            }
                            {
                                Inst& sel = emit_inst(Op::Select, ValueType::F32);
                                sel.operands = {cmp_yx, sub_hp, p_id};
                                r_id = sel.id;
                            }
                            if (is_atan2) {
                                uint32_t cmp_xn = 0u, sub_pi = 0u;
                                {
                                    Inst& c = emit_inst(Op::FCmp, ValueType::U32);
                                    c.comp = static_cast<uint8_t>(CmpPred::Lt);
                                    c.flag = false;
                                    c.operands = {x_id, z32_id};
                                    cmp_xn = c.id;
                                }
                                {
                                    Inst& s = emit_inst(Op::FSub, ValueType::F32);
                                    s.operands = {pi_id, r_id};
                                    sub_pi = s.id;
                                }
                                {
                                    Inst& sel = emit_inst(Op::Select, ValueType::F32);
                                    sel.operands = {cmp_xn, sub_pi, r_id};
                                    r_id = sel.id;
                                }
                            }
                            uint32_t cmp_yn = 0u, neg_r = 0u;
                            {
                                Inst& c = emit_inst(Op::FCmp, ValueType::U32);
                                c.comp = static_cast<uint8_t>(CmpPred::Lt);
                                c.flag = false;
                                c.operands = {y_id, z32_id};
                                cmp_yn = c.id;
                            }
                            {
                                Inst& ng = emit_inst(Op::FNeg, ValueType::F32);
                                ng.operands = {r_id};
                                neg_r = ng.id;
                            }
                            {
                                Inst& sel = emit_inst(Op::Select, ValueType::F32);
                                sel.operands = {cmp_yn, neg_r, r_id};
                                r_id = sel.id;
                            }
                            res[k] = from_f32(r_id, st);
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if ((cname.find("air.min.") != std::string::npos || cname.find("air.max.") != std::string::npos ||
                                cname.find("llvm.smin") != std::string::npos || cname.find("llvm.smax") != std::string::npos ||
                                cname.find("llvm.umin") != std::string::npos || cname.find("llvm.umax") != std::string::npos) &&
                               !is_float_type(st)) {
                        const bool is_max = cname.find("max") != std::string::npos;
                        const bool is_u = cname.find(".u.") != std::string::npos || cname.find("llvm.u") != std::string::npos;
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0; k < n; ++k) {
                            res[k] = emit_imin_imax(lane_or_zero(a0, k), lane_or_zero(a1, k), is_max, is_u, st);
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if ((cname.rfind("llvm.abs.", 0) == 0 || cname.rfind("air.abs.", 0) == 0) &&
                               !is_float_type(st)) {
                        // Integer abs (MUST precede float `.abs.` / `Op::FAbs`!).
                        const bool is_u = (cname.find(".u.") != std::string::npos);
                        const uint32_t z = zero_const(st);
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0; k < n; ++k) {
                            const uint32_t x = lane_or_zero(a0, k);
                            if (is_u) {
                                res[k] = x;
                            } else {
                                uint32_t cmp_id = 0u, neg_id = 0u;
                                {
                                    Inst& cmp = emit_inst(Op::ICmp, st);
                                    cmp.comp = static_cast<uint8_t>(CmpPred::Lt);
                                    cmp.flag = false;
                                    cmp.operands = {x, z};
                                    cmp_id = cmp.id;
                                }
                                {
                                    Inst& neg = emit_inst(Op::ISub, st);
                                    neg.operands = {z, x};
                                    neg_id = neg.id;
                                }
                                Inst& sel = emit_inst(Op::Select, st);
                                sel.operands = {cmp_id, neg_id, x};
                                res[k] = sel.id;
                            }
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if ((cname.rfind("air.round.", 0) == 0 || cname.rfind("air.fast_round.", 0) == 0 ||
                                cname.rfind("llvm.round.", 0) == 0) &&
                               is_float_type(st)) {
                        const bool is_h = (st == ValueType::F16);
                        uint32_t half_c = 0u, neg_half_c = 0u;
                        {
                            Inst& ci = emit_inst(is_h ? Op::ConstF16 : Op::ConstF32, st);
                            ci.imm_bits = is_h ? 0x3800ull : 0x3f000000ull; // +0.5
                            half_c = ci.id;
                        }
                        {
                            Inst& ci = emit_inst(is_h ? Op::ConstF16 : Op::ConstF32, st);
                            ci.imm_bits = is_h ? 0xb800ull : 0xbf000000ull; // -0.5
                            neg_half_c = ci.id;
                        }
                        const uint32_t zero_f = zero_const(st);
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0; k < n; ++k) {
                            const uint32_t x = lane_or_zero(a0, k);
                            uint32_t is_neg = 0u, bias = 0u, sum = 0u;
                            {
                                Inst& cmp = emit_inst(Op::FCmp, ValueType::U32);
                                cmp.comp = static_cast<uint8_t>(CmpPred::Lt);
                                cmp.flag = is_half_type(st);
                                cmp.operands = {x, zero_f};
                                is_neg = cmp.id;
                            }
                            {
                                Inst& sel = emit_inst(Op::Select, st);
                                sel.operands = {is_neg, neg_half_c, half_c};
                                bias = sel.id;
                            }
                            {
                                Inst& ad = emit_inst(Op::FAdd, st);
                                ad.operands = {x, bias};
                                sum = ad.id;
                            }
                            Inst& tr = emit_inst(Op::FTrunc, st);
                            tr.operands = {sum};
                            res[k] = tr.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if ((cname.rfind("air.fmod.", 0) == 0 || cname.rfind("air.fast_fmod.", 0) == 0) &&
                               is_float_type(st)) {
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0; k < n; ++k) {
                            const uint32_t a = lane_or_zero(a0, k);
                            const uint32_t b = lane_or_zero(a1, k);
                            uint32_t q = 0u, tq = 0u, prod = 0u;
                            {
                                Inst& dv = emit_inst(Op::FDiv, st);
                                dv.operands = {a, b};
                                q = dv.id;
                            }
                            {
                                Inst& tr = emit_inst(Op::FTrunc, st);
                                tr.operands = {q};
                                tq = tr.id;
                            }
                            {
                                Inst& ml = emit_inst(Op::FMul, st);
                                ml.operands = {tq, b};
                                prod = ml.id;
                            }
                            Inst& sb = emit_inst(Op::FSub, st);
                            sb.operands = {a, prod};
                            res[k] = sb.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if ((cname.rfind("air.ldexp.", 0) == 0 || cname.rfind("air.fast_ldexp.", 0) == 0) &&
                               is_float_type(st)) {
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0; k < n; ++k) {
                            uint32_t ef = 0u, sc = 0u;
                            {
                                Inst& cv = emit_inst(Op::SIToFP, st);
                                cv.operands = {lane_or_zero(a1, k)};
                                ef = cv.id;
                            }
                            {
                                Inst& ex = emit_inst(Op::FExp2, st);
                                ex.operands = {ef};
                                sc = ex.id;
                            }
                            Inst& ml = emit_inst(Op::FMul, st);
                            ml.operands = {lane_or_zero(a0, k), sc};
                            res[k] = ml.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else if (cname.rfind("air.rotate.", 0) == 0) {
                        const uint32_t bits = is_half_type(st) ? 16u : 32u;
                        uint32_t mask_c = 0u, bits_c = 0u;
                        {
                            Inst& c = emit_inst(Op::ConstU32, st);
                            c.imm_bits = bits - 1u;
                            mask_c = c.id;
                        }
                        {
                            Inst& c = emit_inst(Op::ConstU32, st);
                            c.imm_bits = bits;
                            bits_c = c.id;
                        }
                        const size_t n = std::max<size_t>(out_lanes, a0.size());
                        std::vector<uint32_t> res(n);
                        for (size_t k = 0; k < n; ++k) {
                            const uint32_t x = lane_or_zero(a0, k);
                            uint32_t r = 0u, inv_r = 0u, inv_m = 0u, lo = 0u, hi = 0u;
                            {
                                Inst& m = emit_inst(Op::BitAnd, st);
                                m.operands = {lane_or_zero(a1, k), mask_c};
                                r = m.id;
                            }
                            {
                                Inst& sb = emit_inst(Op::ISub, st);
                                sb.operands = {bits_c, r};
                                inv_r = sb.id;
                            }
                            {
                                Inst& m = emit_inst(Op::BitAnd, st);
                                m.operands = {inv_r, mask_c};
                                inv_m = m.id;
                            }
                            {
                                Inst& sh = emit_inst(Op::Shl, st);
                                sh.operands = {x, r};
                                lo = sh.id;
                            }
                            {
                                Inst& sh = emit_inst(Op::Shr, st);
                                sh.operands = {x, inv_m};
                                hi = sh.id;
                            }
                            Inst& or_i = emit_inst(Op::BitOr, st);
                            or_i.operands = {lo, hi};
                            res[k] = or_i.id;
                        }
                        val_lanes[bi.val_id] = std::move(res);
                    } else {
                        Op mop = Op::Mov;
                        bool binary = false;
                        if (cname.find("sqrt") != std::string::npos) mop = cname.find("rsqrt") != std::string::npos ? Op::FRsq : Op::FSqrt;
                        else if (cname.find(".sin.") != std::string::npos || cname.find("fast_sin.") != std::string::npos || cname == "air.fast_sin" || cname.find("llvm.sin.") != std::string::npos) mop = Op::FSin;
                        else if (cname.find(".cos.") != std::string::npos || cname.find("fast_cos.") != std::string::npos || cname == "air.fast_cos" || cname.find("llvm.cos.") != std::string::npos) mop = Op::FCos;
                        else if (cname.find("floor") != std::string::npos) mop = Op::FFloor;
                        else if (cname.find("ceil") != std::string::npos) mop = Op::FCeil;
                        else if (cname.find("trunc") != std::string::npos) mop = Op::FTrunc;
                        else if (cname.find("exp2") != std::string::npos) mop = Op::FExp2;
                        else if (cname.find("log2") != std::string::npos) mop = Op::FLog2;
                        else if (is_float_type(st) && (cname.find("fabs") != std::string::npos || cname.find(".abs.") != std::string::npos)) mop = Op::FAbs;
                        else if (cname.find("saturate") != std::string::npos) mop = Op::FSat;
                        else if (cname.find("fmin") != std::string::npos || cname.find("minnum") != std::string::npos) {
                            mop = Op::FMin;
                            binary = true;
                        } else if (cname.find("fmax") != std::string::npos || cname.find("maxnum") != std::string::npos) {
                            mop = Op::FMax;
                            binary = true;
                        }
                        std::vector<uint32_t> res;
                        if (mop != Op::Mov) {
                            const size_t n = std::max<size_t>(out_lanes, a0.size());
                            res.resize(n);
                            for (size_t k = 0; k < n; ++k) {
                                Inst& ins = emit_inst(mop, st);
                                ins.operands = binary
                                                   ? std::vector<uint32_t>{lane_or_zero(a0, k), lane_or_zero(a1, k)}
                                                   : std::vector<uint32_t>{lane_or_zero(a0, k)};
                                res[k] = ins.id;
                            }
                        } else {
                            // Honest unlowered intrinsic reporting across ALL shader stages.
                            if (cname.rfind("air.", 0) == 0) {
                                out_fn->has_unlowered_intrinsic = true;
                            }
                            if (st != ValueType::Void) {
                                res.resize(out_lanes);
                                for (uint32_t k = 0; k < out_lanes; ++k) {
                                    res[k] = lane_or_zero(a0, k);
                                }
                            }
                        }
                        if (!res.empty()) val_lanes[bi.val_id] = std::move(res);
                    }
                }
                break;
            }
            case BcInst::Opcode::Ret: {
                if (inline_ctx) {
                    if (!bi.ops.empty()) {
                        const uint32_t ret_vid = static_cast<uint32_t>(bi.ops[0]);
                        if (texture_slot_of.count(ret_vid)) {
                            inline_ctx->ret_tex_slot =
                                static_cast<int32_t>(texture_slot_of[ret_vid]);
                        }
                        if (sampler_slot_of.count(ret_vid)) {
                            inline_ctx->ret_samp_slot =
                                static_cast<int32_t>(sampler_slot_of[ret_vid]);
                        } else if (inline_sampler_slots.count(ret_vid)) {
                            inline_ctx->ret_isamp_slot =
                                static_cast<int32_t>(inline_sampler_slots[ret_vid]);
                        }
                        if (!inline_ctx->ret_slots.empty()) {
                            const auto ret_l = get_lanes(ret_vid);
                            for (size_t c = 0; c < inline_ctx->ret_slots.size(); ++c) {
                                const ValueType rt = inline_ctx->ret_slot_types[c];
                                const uint32_t src_id =
                                    (c < ret_l.size()) ? ret_l[c] : zero_const(rt);
                                Inst& mv = emit_inst(Op::Mov, rt);
                                mv.aux_id = inline_ctx->ret_slots[c];
                                mv.operands = {src_id};
                            }
                        }
                    }
                    Inst& br = emit_inst(Op::Branch, ValueType::Void);
                    br.aux_id = inline_ctx->after_call_label;
                    break;
                }
                if (!bi.ops.empty()) {
                    const auto ret_l = get_lanes(static_cast<uint32_t>(bi.ops[0]));
                    if (out_fn->stage == ShaderStage::Vertex) {
                        const TypeDesc* rt = local_mod.get_type(ret_type_id);
                        if (rt && rt->kind == TypeDesc::Kind::Struct) {
                            uint32_t flat_pos = 0u;
                            uint32_t var_slot = 0u;
                            for (size_t m = 0; m < rt->members.size(); ++m) {
                                const uint32_t ml = local_mod.flat_lanes(rt->members[m]);
                                const ValueType mst = local_mod.scalar_snap_type(rt->members[m]);
                                bool is_pos = (m == 0);
                                bool is_psize = false;
                                bool is_layer = false;
                                bool is_viewport = false;
                                bool is_clip_dist = false;
                                std::string vname;
                                if (m < output_tags.size()) {
                                    for (const auto& t : output_tags[m]) {
                                        if (t == "air.position") is_pos = true;
                                        if (t == "air.point_size") is_psize = true;
                                        if (t == "air.render_target_array_index") is_layer = true;
                                        if (t == "air.viewport_array_index") is_viewport = true;
                                        if (t == "air.clip_distance") is_clip_dist = true;
                                        if (t.rfind("generated(", 0) == 0) vname = t;
                                    }
                                }
                                if (is_layer && !is_pos) {
                                    if (flat_pos < ret_l.size()) {
                                        Inst& so = emit_inst(Op::StageOutput, ValueType::U32);
                                        so.operands = {ret_l[flat_pos]};
                                        so.slot = 253u;
                                        so.comp = 0u;
                                        so.subop = static_cast<uint8_t>(StageOutputKind::Layer);
                                        so.flag = false;
                                    }
                                    flat_pos += ml;
                                    continue;
                                }
                                if (is_viewport && !is_pos) {
                                    if (flat_pos < ret_l.size()) {
                                        Inst& so = emit_inst(Op::StageOutput, ValueType::U32);
                                        so.operands = {ret_l[flat_pos]};
                                        so.slot = 252u;
                                        so.comp = 0u;
                                        so.subop = static_cast<uint8_t>(StageOutputKind::Viewport);
                                        so.flag = false;
                                    }
                                    flat_pos += ml;
                                    continue;
                                }
                                if (is_clip_dist && !is_pos) {
                                    for (uint32_t c = 0u; c < ml && flat_pos + c < ret_l.size(); ++c) {
                                        Inst& so = emit_inst(Op::StageOutput, ValueType::F32);
                                        so.operands = {ret_l[flat_pos + c]};
                                        so.slot = static_cast<uint8_t>(251u - (c >> 2u));
                                        so.comp = static_cast<uint8_t>(c & 3u);
                                        so.subop = static_cast<uint8_t>(StageOutputKind::ClipDistance);
                                        so.flag = false;
                                    }
                                    flat_pos += ml;
                                    continue;
                                }
                                if (is_psize && !is_pos) {
                                    if (flat_pos < ret_l.size()) {
                                        Inst& so = emit_inst(Op::StageOutput, ValueType::F32);
                                        so.operands = {ret_l[flat_pos]};
                                        so.slot = 254u;
                                        so.comp = 0u;
                                        so.subop = static_cast<uint8_t>(StageOutputKind::PointSize);
                                        so.flag = false;
                                        so.aux_slot = 1u; // sentinel: air.point_size
                                    }
                                    flat_pos += ml;
                                    continue;
                                }
                                const uint32_t num_slots =
                                    is_pos ? 1u : std::max<uint32_t>(1u, (ml + 3u) >> 2u);
                                uint32_t slot = is_pos ? 255u : var_slot;
                                if (!is_pos) {
                                    if (!vname.empty() && opts.varying_name_to_slot.count(vname)) {
                                        slot = opts.varying_name_to_slot.at(vname);
                                    } else {
                                        slot = var_slot;
                                        var_slot += num_slots;
                                    }
                                    if (stage_var_names.size() < slot + num_slots) {
                                        stage_var_names.resize(slot + num_slots);
                                    }
                                    if (stage_var_names[slot].empty()) {
                                        stage_var_names[slot] = vname;
                                    }
                                }
                                for (uint32_t c = 0; c < ml && flat_pos + c < ret_l.size(); ++c) {
                                    Inst& so = emit_inst(Op::StageOutput, mst);
                                    so.operands = {ret_l[flat_pos + c]};
                                    so.slot = static_cast<uint8_t>(is_pos ? 0u : (slot + (c >> 2u)));
                                    so.comp = static_cast<uint8_t>(c & 3u);
                                    so.subop = static_cast<uint8_t>(
                                        is_pos ? StageOutputKind::Position : StageOutputKind::Varying);
                                    so.flag = is_pos;
                                }
                                flat_pos += ml;
                            }
                        } else {
                            const ValueType st = local_mod.scalar_snap_type(ret_type_id);
                            for (uint32_t c = 0; c < ret_l.size(); ++c) {
                                Inst& so = emit_inst(Op::StageOutput, st);
                                so.operands = {ret_l[c]};
                                so.slot = 0u;
                                so.comp = static_cast<uint8_t>(c & 3u);
                                so.subop = static_cast<uint8_t>(StageOutputKind::Position);
                                so.flag = true;
                            }
                        }
                    } else if (out_fn->stage == ShaderStage::Fragment) {
                        const TypeDesc* rt = local_mod.get_type(ret_type_id);
                        if (rt && rt->kind == TypeDesc::Kind::Struct) {
                            uint32_t flat_pos = 0u;
                            for (size_t m = 0; m < rt->members.size(); ++m) {
                                const uint32_t ml = local_mod.flat_lanes(rt->members[m]);
                                const ValueType mst = local_mod.scalar_snap_type(rt->members[m]);
                                const uint32_t slot =
                                    (m < output_rt_slot.size()) ? output_rt_slot[m]
                                                                : static_cast<uint32_t>(m);
                                const bool is_depth = (m < output_is_depth.size()) && output_is_depth[m];
                                const bool is_stencil = (m < output_is_stencil.size()) && output_is_stencil[m];
                                const bool is_sample_mask =
                                    (m < output_is_sample_mask.size()) && output_is_sample_mask[m];
                                const bool is_active =
                                    (m >= output_is_active.size()) || output_is_active[m];
                                if (!is_active) {
                                    flat_pos += ml;
                                    continue;
                                }
                                if (is_depth && flat_pos < ret_l.size()) {
                                    Inst& so = emit_inst(Op::StageOutput, ValueType::F32);
                                    so.operands = {ret_l[flat_pos]};
                                    so.slot = 254u;
                                    so.comp = 0u;
                                    so.subop = static_cast<uint8_t>(StageOutputKind::Depth);
                                    so.flag = true; // Fragment depth output (SP_PS_OUTPUT_CNTL.DEPTH_REGID)
                                } else if (is_sample_mask && flat_pos < ret_l.size()) {
                                    Inst& so = emit_inst(Op::StageOutput, ValueType::U32);
                                    so.operands = {ret_l[flat_pos]};
                                    so.slot = 253u;
                                    so.comp = 0u;
                                    so.subop = static_cast<uint8_t>(StageOutputKind::SampleMask);
                                    so.flag = false;
                                } else if (!is_depth && !is_stencil) {
                                    for (uint32_t c = 0; c < ml && flat_pos + c < ret_l.size(); ++c) {
                                        Inst& so = emit_inst(Op::StageOutput, mst);
                                        so.operands = {ret_l[flat_pos + c]};
                                        so.slot = static_cast<uint8_t>(slot);
                                        so.comp = static_cast<uint8_t>(c & 3u);
                                        so.subop = static_cast<uint8_t>(StageOutputKind::Varying);
                                    }
                                }
                                flat_pos += ml;
                            }
                        } else {
                            const ValueType st = local_mod.scalar_snap_type(ret_type_id);
                            for (uint32_t c = 0; c < ret_l.size(); ++c) {
                                Inst& so = emit_inst(Op::StageOutput, st);
                                so.operands = {ret_l[c]};
                                so.slot = 0u;
                                so.comp = static_cast<uint8_t>(c & 3u);
                                so.subop = static_cast<uint8_t>(StageOutputKind::Varying);
                            }
                        }
                    }
                }
                if (out_fn->stage == ShaderStage::Fragment && out_fn->uses_rog_buffer) {
                    emit_inst(Op::RogUnlock, ValueType::Void);
                }
                emit_inst(Op::Return, ValueType::Void);
                break;
            }
            case BcInst::Opcode::Cmp: {
                if (bi.ops.size() < 2u) break;
                const uint32_t lhs_vid = static_cast<uint32_t>(bi.ops[0]);
                const uint32_t rhs_vid = static_cast<uint32_t>(bi.ops[1]);
                const uint32_t p = bi.pred;
                if (p == 0u || p == 15u) {
                    const uint32_t lanes = std::max(1u, local_mod.flat_lanes(bi.type_id));
                    std::vector<uint64_t> vals(lanes, p == 15u ? 1ull : 0ull);
                    record_const_int_lanes(bi.val_id, bi.type_id, vals);
                    break;
                }
                if (p >= 32u) {
                    std::vector<uint64_t> ci0, ci1;
                    if (resolve_const_ints(lhs_vid, &ci0) && resolve_const_ints(rhs_vid, &ci1)) {
                        const uint32_t lhs_ty = (lhs_vid < values.size()) ? values[lhs_vid].type_id : 0u;
                        const uint32_t op_bw = scalar_bit_width(local_mod, lhs_ty);
                        const size_t n = std::min(ci0.size(), ci1.size());
                        std::vector<uint64_t> folded(n);
                        for (size_t k = 0; k < n; ++k) {
                            folded[k] = eval_icmp(p, ci0[k], ci1[k], op_bw);
                        }
                        record_const_int_lanes(bi.val_id, bi.type_id, folded);
                        break;
                    }
                }
                auto lhs_l = get_lanes(lhs_vid);
                auto rhs_l = get_lanes(rhs_vid);
                const uint32_t lhs_ty = (lhs_vid < values.size()) ? values[lhs_vid].type_id : 0u;
                const ValueType op_st = local_mod.scalar_snap_type(lhs_ty);
                if (lhs_l.empty()) lhs_l = {zero_const(op_st)};
                if (rhs_l.empty()) rhs_l = {zero_const(op_st)};
                const size_t n = std::min(lhs_l.size(), rhs_l.size());
                std::vector<uint32_t> res(n);
                if (p < 32u) {
                    if (p == 0u || p == 15u) {
                        for (size_t k = 0; k < n; ++k) {
                            Inst& c = emit_inst(Op::ConstU32, ValueType::U32);
                            c.imm_bits = (p == 15u) ? 1u : 0u;
                            res[k] = c.id;
                        }
                    } else if (p == 7u /* FCMP_ORD */ || p == 8u /* FCMP_UNO */) {
                        const bool uno = (p == 8u);
                        const CmpPred cp = uno ? CmpPred::Ne : CmpPred::Eq;
                        const Op comb_op = uno ? Op::BitOr : Op::BitAnd;
                        for (size_t k = 0; k < n; ++k) {
                            uint32_t ca_id = 0u;
                            {
                                Inst& ca = emit_inst(Op::FCmp, ValueType::U32);
                                ca.comp = static_cast<uint8_t>(cp);
                                ca.flag = is_half_type(op_st);
                                ca.operands = {lhs_l[k], lhs_l[k]};
                                ca_id = ca.id;
                            }
                            uint32_t cb_id = 0u;
                            {
                                Inst& cb = emit_inst(Op::FCmp, ValueType::U32);
                                cb.comp = static_cast<uint8_t>(cp);
                                cb.flag = is_half_type(op_st);
                                cb.operands = {rhs_l[k], rhs_l[k]};
                                cb_id = cb.id;
                            }
                            Inst& comb = emit_inst(comb_op, ValueType::U32);
                            comb.operands = {ca_id, cb_id};
                            res[k] = comb.id;
                        }
                    } else if (!bi.fast_math && p >= 9u && p <= 14u) {
                        // Strict IEEE-754 unordered FCmp (`ueq/ugt/uge/ult/ule/une`) returns true
                        // on NaN: lower as negated inverse ordered compare `!(a inv_ord b)`.
                        uint32_t one_id = 0u;
                        {
                            Inst& oc = emit_inst(Op::ConstU32, ValueType::U32);
                            oc.imm_bits = 1u;
                            one_id = oc.id;
                        }
                        if (p == 9u /* FCMP_UEQ */) {
                            // `!(a ONE b)` == `!((a < b) | (a > b))`
                            for (size_t k = 0; k < n; ++k) {
                                uint32_t lt_id = 0u, gt_id = 0u, ne_id = 0u;
                                {
                                    Inst& cl = emit_inst(Op::FCmp, ValueType::U32);
                                    cl.comp = static_cast<uint8_t>(CmpPred::Lt);
                                    cl.flag = is_half_type(op_st);
                                    cl.operands = {lhs_l[k], rhs_l[k]};
                                    lt_id = cl.id;
                                }
                                {
                                    Inst& cg = emit_inst(Op::FCmp, ValueType::U32);
                                    cg.comp = static_cast<uint8_t>(CmpPred::Gt);
                                    cg.flag = is_half_type(op_st);
                                    cg.operands = {lhs_l[k], rhs_l[k]};
                                    gt_id = cg.id;
                                }
                                {
                                    Inst& bor = emit_inst(Op::BitOr, ValueType::U32);
                                    bor.operands = {lt_id, gt_id};
                                    ne_id = bor.id;
                                }
                                Inst& inv = emit_inst(Op::BitXor, ValueType::U32);
                                inv.operands = {ne_id, one_id};
                                res[k] = inv.id;
                            }
                        } else {
                            CmpPred inv_pred = CmpPred::Eq;
                            switch (p) {
                            case 10: inv_pred = CmpPred::Le; break; // UGT == !(OLE)
                            case 11: inv_pred = CmpPred::Lt; break; // UGE == !(OLT)
                            case 12: inv_pred = CmpPred::Ge; break; // ULT == !(OGE)
                            case 13: inv_pred = CmpPred::Gt; break; // ULE == !(OGT)
                            case 14: inv_pred = CmpPred::Eq; break; // UNE == !(OEQ)
                            default: inv_pred = CmpPred::Eq; break;
                            }
                            for (size_t k = 0; k < n; ++k) {
                                uint32_t cmp_id = 0u;
                                {
                                    Inst& cmp = emit_inst(Op::FCmp, ValueType::U32);
                                    cmp.comp = static_cast<uint8_t>(inv_pred);
                                    cmp.flag = is_half_type(op_st);
                                    cmp.fast_math = false;
                                    cmp.operands = {lhs_l[k], rhs_l[k]};
                                    cmp_id = cmp.id;
                                }
                                Inst& inv = emit_inst(Op::BitXor, ValueType::U32);
                                inv.operands = {cmp_id, one_id};
                                res[k] = inv.id;
                            }
                        }
                    } else {
                        CmpPred pred = CmpPred::Eq;
                        switch (p) {
                        case 1: case 9: pred = CmpPred::Eq; break;
                        case 2: case 10: pred = CmpPred::Gt; break;
                        case 3: case 11: pred = CmpPred::Ge; break;
                        case 4: case 12: pred = CmpPred::Lt; break;
                        case 5: case 13: pred = CmpPred::Le; break;
                        case 6: case 14: pred = CmpPred::Ne; break;
                        default: pred = CmpPred::Eq; break;
                        }
                        for (size_t k = 0; k < n; ++k) {
                            Inst& cmp = emit_inst(Op::FCmp, ValueType::U32);
                            cmp.comp = static_cast<uint8_t>(pred);
                            cmp.flag = is_half_type(op_st);
                            cmp.fast_math = bi.fast_math;
                            cmp.operands = {lhs_l[k], rhs_l[k]};
                            res[k] = cmp.id;
                        }
                    }
                } else {
                    CmpPred pred = CmpPred::Eq;
                    bool is_unsigned = false;
                    switch (p) {
                    case 32: pred = CmpPred::Eq; break;
                    case 33: pred = CmpPred::Ne; break;
                    case 34: pred = CmpPred::Gt; is_unsigned = true; break;
                    case 35: pred = CmpPred::Ge; is_unsigned = true; break;
                    case 36: pred = CmpPred::Lt; is_unsigned = true; break;
                    case 37: pred = CmpPred::Le; is_unsigned = true; break;
                    case 38: pred = CmpPred::Gt; break;
                    case 39: pred = CmpPred::Ge; break;
                    case 40: pred = CmpPred::Lt; break;
                    case 41: pred = CmpPred::Le; break;
                    default: pred = CmpPred::Eq; break;
                    }
                    const bool is_signed_icmp = (p >= 38u && p <= 41u);
                    if (is_signed_icmp && scalar_bit_width(local_mod, lhs_ty) == 8u) {
                        const uint32_t rhs_ty =
                            (rhs_vid < values.size()) ? values[rhs_vid].type_id : lhs_ty;
                        lhs_l = sext_i8_lanes(lhs_vid, lhs_l, lhs_ty);
                        rhs_l = sext_i8_lanes(rhs_vid, rhs_l, rhs_ty);
                    }
                    const ValueType cmp_ty = is_half_type(op_st) ? ValueType::U16 : ValueType::U32;
                    for (size_t k = 0; k < n; ++k) {
                        Inst& cmp = emit_inst(Op::ICmp, cmp_ty);
                        cmp.comp = static_cast<uint8_t>(pred);
                        cmp.flag = is_unsigned;
                        cmp.operands = {lhs_l[k], rhs_l[k]};
                        res[k] = cmp.id;
                    }
                }
                val_lanes[bi.val_id] = std::move(res);
                break;
            }
            case BcInst::Opcode::Select: {
                if (bi.ops.size() < 3u) break;
                const uint32_t t_vid = static_cast<uint32_t>(bi.ops[0]);
                const uint32_t f_vid = static_cast<uint32_t>(bi.ops[1]);
                const uint32_t c_vid = static_cast<uint32_t>(bi.ops[2]);
                std::vector<uint64_t> c_ints;
                if (resolve_const_ints(c_vid, &c_ints) && !c_ints.empty()) {
                    const bool first_t = (c_ints[0] != 0ull);
                    bool all_same = true;
                    for (uint64_t cv : c_ints) {
                        if ((cv != 0ull) != first_t) {
                            all_same = false;
                            break;
                        }
                    }
                    if (all_same) {
                        const uint32_t chosen_vid = first_t ? t_vid : f_vid;
                        if (texture_slot_of.count(chosen_vid)) {
                            texture_slot_of[bi.val_id] = texture_slot_of[chosen_vid];
                        }
                        if (sampler_slot_of.count(chosen_vid)) {
                            sampler_slot_of[bi.val_id] = sampler_slot_of[chosen_vid];
                        } else if (inline_sampler_slots.count(chosen_vid)) {
                            inline_sampler_slots[bi.val_id] = inline_sampler_slots[chosen_vid];
                        }
                        GlobalPtr gp{};
                        if (resolve_global_ptr_const(local_mod, values, const_global_ptr, chosen_vid, &gp)) {
                            const_global_ptr[bi.val_id] = gp;
                        }
                        std::vector<uint64_t> chosen_ints;
                        if (resolve_const_ints(chosen_vid, &chosen_ints)) {
                            const_int_vals[bi.val_id] = std::move(chosen_ints);
                        }
                        const auto chosen_l = get_lanes(chosen_vid);
                        if (!chosen_l.empty()) val_lanes[bi.val_id] = chosen_l;
                        break;
                    }
                }
                if (texture_slot_of.count(t_vid)) {
                    texture_slot_of[bi.val_id] = texture_slot_of[t_vid];
                } else if (texture_slot_of.count(f_vid)) {
                    texture_slot_of[bi.val_id] = texture_slot_of[f_vid];
                }
                if (sampler_slot_of.count(t_vid)) {
                    sampler_slot_of[bi.val_id] = sampler_slot_of[t_vid];
                } else if (sampler_slot_of.count(f_vid)) {
                    sampler_slot_of[bi.val_id] = sampler_slot_of[f_vid];
                } else if (inline_sampler_slots.count(t_vid)) {
                    inline_sampler_slots[bi.val_id] = inline_sampler_slots[t_vid];
                } else if (inline_sampler_slots.count(f_vid)) {
                    inline_sampler_slots[bi.val_id] = inline_sampler_slots[f_vid];
                }
                if (auto ibit = imageblock_ptrs.find(t_vid); ibit != imageblock_ptrs.end()) {
                    imageblock_ptrs[bi.val_id] = ibit->second;
                } else if (auto ibit2 = imageblock_ptrs.find(f_vid); ibit2 != imageblock_ptrs.end()) {
                    imageblock_ptrs[bi.val_id] = ibit2->second;
                }
                if (auto iit = interpolant_slot_of.find(t_vid); iit != interpolant_slot_of.end()) {
                    interpolant_slot_of[bi.val_id] = iit->second;
                } else if (auto iit2 = interpolant_slot_of.find(f_vid); iit2 != interpolant_slot_of.end()) {
                    interpolant_slot_of[bi.val_id] = iit2->second;
                }
                const auto t_l = get_lanes(t_vid);
                const auto f_l = get_lanes(f_vid);
                const auto c_l = get_lanes(c_vid);
                if (t_l.empty() && !f_l.empty()) {
                    val_lanes[bi.val_id] = f_l;
                    break;
                }
                if (f_l.empty() && !t_l.empty()) {
                    val_lanes[bi.val_id] = t_l;
                    break;
                }
                if (t_l.empty() || f_l.empty() || c_l.empty()) break;
                const ValueType st = local_mod.scalar_snap_type(bi.type_id);
                const size_t n = std::min(t_l.size(), f_l.size());
                std::vector<uint32_t> res(n);
                for (size_t k = 0; k < n; ++k) {
                    const uint32_t cv = (k < c_l.size()) ? c_l[k] : c_l[0];
                    Inst& sel = emit_inst(Op::Select, st);
                    sel.operands = {cv, t_l[k], f_l[k]};
                    res[k] = sel.id;
                }
                val_lanes[bi.val_id] = std::move(res);
                break;
            }
            case BcInst::Opcode::Alloca: {
                if (bi.subop != 1u || bi.ops.empty()) break;
                const uint32_t alloc_ty = static_cast<uint32_t>(bi.ops[0]);
                std::vector<FlatLaneLayout> layout;
                collect_flat_lane_offsets(local_mod, alloc_ty, 0u, layout);
                if (layout.empty()) {
                    layout.push_back(FlatLaneLayout{0u, scalar_byte_width(local_mod, alloc_ty),
                                                    local_mod.scalar_snap_type(alloc_ty), alloc_ty});
                }
                if (layout.size() > 128u) break;
                AllocaObj obj{};
                obj.total_bytes = std::max(1u, type_size_align(local_mod, alloc_ty).first);
                obj.slots.reserve(layout.size());
                for (const auto& l : layout) {
                    const uint32_t vreg = next_id++;
                    const uint32_t z = zero_const(l.snap_type);
                    Inst& init_mv = emit_inst(Op::Mov, l.snap_type);
                    init_mv.aux_id = vreg;
                    init_mv.operands = {z};
                    AllocaSlot sl{};
                    sl.off_bytes = l.off_bytes;
                    sl.byte_width = l.byte_width;
                    sl.snap_type = l.snap_type;
                    sl.vreg_id = vreg;
                    obj.slots.push_back(sl);
                }
                const uint32_t aid = static_cast<uint32_t>(alloca_objs.size());
                alloca_objs.push_back(std::move(obj));
                alloca_ptrs[bi.val_id] = AllocaPtr{aid, 0, 0u, 0u, 0u};
                break;
            }
            case BcInst::Opcode::Phi:
                // Pre-allocated and lowered via edge copies on incoming branches.
                break;
            case BcInst::Opcode::Branch: {
                auto edge_can_inline = [&](uint32_t pred_bb, uint32_t succ_bb) -> bool {
                    auto eit = edge_phi_copies.find(edge_key(pred_bb, succ_bb));
                    if (eit == edge_phi_copies.end()) return true;
                    for (const auto& cp : eit->second) {
                        const bool is_const = cp.incoming_vid < values.size() &&
                                              values[cp.incoming_vid].kind == BcModule::ValKind::Const;
                        if (!is_const && !val_lanes.count(cp.incoming_vid)) return false;
                    }
                    return true;
                };
                auto emit_uncond = [&](uint32_t raw_dst_bb) {
                    uint32_t dst_lbl = map_bb_lbl(raw_dst_bb);
                    auto eit = edge_phi_copies.find(edge_key(bb.id, raw_dst_bb));
                    if (eit != edge_phi_copies.end()) {
                        if (edge_can_inline(bb.id, raw_dst_bb)) {
                            emit_edge_phi_copies(bb.id, raw_dst_bb);
                        } else {
                            const uint32_t tramp = next_tramp_label++;
                            pending_trampolines.push_back(PendingEdgeTrampoline{bb.id, raw_dst_bb, tramp});
                            dst_lbl = tramp;
                        }
                    }
                    Inst& br = emit_inst(Op::Branch, ValueType::Void);
                    br.aux_id = dst_lbl;
                };
                if (bi.ops.size() >= 3u) {
                    const uint32_t cond_vid = static_cast<uint32_t>(bi.ops[2]);
                    std::vector<uint64_t> cond_ints;
                    if (resolve_const_ints(cond_vid, &cond_ints) && !cond_ints.empty()) {
                        const uint32_t taken_bb = (cond_ints[0] != 0ull)
                                                      ? static_cast<uint32_t>(bi.ops[0])
                                                      : static_cast<uint32_t>(bi.ops[1]);
                        emit_uncond(taken_bb);
                        break;
                    }
                    const uint32_t raw_t = static_cast<uint32_t>(bi.ops[0]);
                    const uint32_t raw_f = static_cast<uint32_t>(bi.ops[1]);
                    if (!is_bb_live(raw_t) && is_bb_live(raw_f)) {
                        emit_uncond(raw_f);
                        break;
                    }
                    if (!is_bb_live(raw_f) && is_bb_live(raw_t)) {
                        emit_uncond(raw_t);
                        break;
                    }
                    const auto c = get_lanes(cond_vid);
                    uint32_t true_lbl = map_bb_lbl(raw_t);
                    uint32_t false_lbl = map_bb_lbl(raw_f);
                    std::vector<PendingEdgeTrampoline> inline_tramps;
                    if (edge_phi_copies.count(edge_key(bb.id, raw_t))) {
                        const uint32_t tramp = next_tramp_label++;
                        if (edge_can_inline(bb.id, raw_t)) {
                            inline_tramps.push_back(PendingEdgeTrampoline{bb.id, raw_t, tramp});
                        } else {
                            pending_trampolines.push_back(PendingEdgeTrampoline{bb.id, raw_t, tramp});
                        }
                        true_lbl = tramp;
                    }
                    if (edge_phi_copies.count(edge_key(bb.id, raw_f))) {
                        const uint32_t tramp = next_tramp_label++;
                        if (edge_can_inline(bb.id, raw_f)) {
                            inline_tramps.push_back(PendingEdgeTrampoline{bb.id, raw_f, tramp});
                        } else {
                            pending_trampolines.push_back(PendingEdgeTrampoline{bb.id, raw_f, tramp});
                        }
                        false_lbl = tramp;
                    }
                    if (!c.empty()) {
                        Inst& br = emit_inst(Op::CondBranch, ValueType::Void);
                        br.operands = {c[0]};
                        br.param_index = true_lbl;
                        br.aux_id = false_lbl;
                    } else {
                        Inst& br = emit_inst(Op::Branch, ValueType::Void);
                        br.aux_id = false_lbl;
                    }
                    // Emit edge PHI copy trampolines IMMEDIATELY inline right after the branch,
                    // ordered by ascending destination RPO index so loop back-edge continuations
                    // always precede loop exits in PC order (required by Adreno A750's PC-ordered
                    // hardware branchstack / (jp) reconvergence engine).
                    std::sort(inline_tramps.begin(), inline_tramps.end(),
                              [&](const PendingEdgeTrampoline& a, const PendingEdgeTrampoline& b) {
                                  const uint32_t pa =
                                      a.succ_bb < bb_rpo_pos.size() ? bb_rpo_pos[a.succ_bb] : UINT32_MAX;
                                  const uint32_t pb =
                                      b.succ_bb < bb_rpo_pos.size() ? bb_rpo_pos[b.succ_bb] : UINT32_MAX;
                                  return pa < pb;
                              });
                    for (const auto& tr : inline_tramps) {
                        Inst& lbl = emit_inst(Op::Label, ValueType::Void);
                        lbl.aux_id = tr.tramp_label;
                        emit_edge_phi_copies(tr.pred_bb, tr.succ_bb);
                        Inst& br = emit_inst(Op::Branch, ValueType::Void);
                        br.aux_id = map_bb_lbl(tr.succ_bb);
                    }
                } else if (!bi.ops.empty()) {
                    emit_uncond(static_cast<uint32_t>(bi.ops[0]));
                }
                break;
            }
            case BcInst::Opcode::Switch: {
                if (bi.ops.size() < 2u) break;
                auto edge_can_inline = [&](uint32_t pred_bb, uint32_t succ_bb) -> bool {
                    auto eit = edge_phi_copies.find(edge_key(pred_bb, succ_bb));
                    if (eit == edge_phi_copies.end()) return true;
                    for (const auto& cp : eit->second) {
                        const bool is_const = cp.incoming_vid < values.size() &&
                                              values[cp.incoming_vid].kind == BcModule::ValKind::Const;
                        if (!is_const && !val_lanes.count(cp.incoming_vid)) return false;
                    }
                    return true;
                };
                {
                    std::vector<uint64_t> cond_ints;
                    if (resolve_const_ints(static_cast<uint32_t>(bi.ops[0]), &cond_ints) &&
                        !cond_ints.empty()) {
                        const uint32_t sw_bw = scalar_bit_width(local_mod, bi.type_id);
                        const uint64_t cv = cond_ints[0] & mask_for_bits(sw_bw);
                        uint32_t taken_bb = static_cast<uint32_t>(bi.ops[1]);
                        for (size_t k = 2u; k + 1u < bi.ops.size(); k += 2u) {
                            std::vector<uint64_t> case_ints;
                            if (resolve_const_ints(static_cast<uint32_t>(bi.ops[k]), &case_ints) &&
                                !case_ints.empty() &&
                                (case_ints[0] & mask_for_bits(sw_bw)) == cv) {
                                taken_bb = static_cast<uint32_t>(bi.ops[k + 1u]);
                                break;
                            }
                        }
                        uint32_t dst_lbl = map_bb_lbl(taken_bb);
                        auto eit = edge_phi_copies.find(edge_key(bb.id, taken_bb));
                        if (eit != edge_phi_copies.end()) {
                            if (edge_can_inline(bb.id, taken_bb)) {
                                emit_edge_phi_copies(bb.id, taken_bb);
                            } else {
                                const uint32_t tramp = next_tramp_label++;
                                pending_trampolines.push_back(PendingEdgeTrampoline{bb.id, taken_bb, tramp});
                                dst_lbl = tramp;
                            }
                        }
                        Inst& br = emit_inst(Op::Branch, ValueType::Void);
                        br.aux_id = dst_lbl;
                        break;
                    }
                }
                std::unordered_map<uint32_t, uint32_t> target_cache;
                std::vector<PendingEdgeTrampoline> inline_tramps;
                auto resolve_target = [&](uint32_t succ_bb) -> uint32_t {
                    auto it = target_cache.find(succ_bb);
                    if (it != target_cache.end()) return it->second;
                    uint32_t dst = map_bb_lbl(succ_bb);
                    if (edge_phi_copies.count(edge_key(bb.id, succ_bb))) {
                        const uint32_t tramp = next_tramp_label++;
                        if (edge_can_inline(bb.id, succ_bb)) {
                            inline_tramps.push_back(PendingEdgeTrampoline{bb.id, succ_bb, tramp});
                        } else {
                            pending_trampolines.push_back(PendingEdgeTrampoline{bb.id, succ_bb, tramp});
                        }
                        dst = tramp;
                    }
                    target_cache[succ_bb] = dst;
                    return dst;
                };
                const auto cond_l = get_lanes(static_cast<uint32_t>(bi.ops[0]));
                const uint32_t raw_default_bb = static_cast<uint32_t>(bi.ops[1]);
                const bool default_live = is_bb_live(raw_default_bb);
                const ValueType cmp_ty =
                    is_half_type(local_mod.scalar_snap_type(bi.type_id)) ? ValueType::U16 : ValueType::U32;
                std::vector<std::pair<uint32_t, uint32_t>> cases;
                for (size_t k = 2u; k + 1u < bi.ops.size(); k += 2u) {
                    const uint32_t raw_case_bb = static_cast<uint32_t>(bi.ops[k + 1u]);
                    if (!is_bb_live(raw_case_bb)) continue;
                    const uint32_t cv_id = static_cast<uint32_t>(bi.ops[k]);
                    const uint32_t case_bb = resolve_target(raw_case_bb);
                    cases.emplace_back(cv_id, case_bb);
                }
                uint32_t default_target = 0u;
                if (default_live) {
                    default_target = resolve_target(raw_default_bb);
                } else if (!cases.empty()) {
                    default_target = cases.back().second;
                    cases.pop_back();
                } else {
                    default_target = resolve_target(raw_default_bb);
                }
                if (cases.empty() || cond_l.empty()) {
                    Inst& br = emit_inst(Op::Branch, ValueType::Void);
                    br.aux_id = default_target;
                } else {
                    for (size_t c = 0; c < cases.size(); ++c) {
                        const auto cv_l = get_lanes(cases[c].first);
                        const uint32_t rhs = cv_l.empty() ? zero_const(cmp_ty) : cv_l[0];
                        uint32_t cmp_id = 0u;
                        {
                            Inst& cmp = emit_inst(Op::ICmp, cmp_ty);
                            cmp.comp = static_cast<uint8_t>(CmpPred::Eq);
                            cmp.flag = false;
                            cmp.operands = {cond_l[0], rhs};
                            cmp_id = cmp.id;
                        }
                        const bool has_more = (c + 1u < cases.size());
                        const uint32_t next_lbl = has_more ? next_tramp_label++ : default_target;
                        {
                            Inst& cbr = emit_inst(Op::CondBranch, ValueType::Void);
                            cbr.operands = {cmp_id};
                            cbr.param_index = cases[c].second;
                            cbr.aux_id = next_lbl;
                        }
                        if (has_more) {
                            Inst& lbl = emit_inst(Op::Label, ValueType::Void);
                            lbl.aux_id = next_lbl;
                        }
                    }
                }
                std::sort(inline_tramps.begin(), inline_tramps.end(),
                          [&](const PendingEdgeTrampoline& a, const PendingEdgeTrampoline& b) {
                              const uint32_t pa =
                                  a.succ_bb < bb_rpo_pos.size() ? bb_rpo_pos[a.succ_bb] : UINT32_MAX;
                              const uint32_t pb =
                                  b.succ_bb < bb_rpo_pos.size() ? bb_rpo_pos[b.succ_bb] : UINT32_MAX;
                              return pa < pb;
                          });
                for (const auto& tr : inline_tramps) {
                    Inst& lbl = emit_inst(Op::Label, ValueType::Void);
                    lbl.aux_id = tr.tramp_label;
                    emit_edge_phi_copies(tr.pred_bb, tr.succ_bb);
                    Inst& br = emit_inst(Op::Branch, ValueType::Void);
                    br.aux_id = map_bb_lbl(tr.succ_bb);
                }
                break;
            }
            case BcInst::Opcode::Unreachable:
                if (inline_ctx) {
                    Inst& br = emit_inst(Op::Branch, ValueType::Void);
                    br.aux_id = inline_ctx->after_call_label;
                } else {
                    if (out_fn->stage == ShaderStage::Fragment && out_fn->uses_rog_buffer) {
                    emit_inst(Op::RogUnlock, ValueType::Void);
                }
                emit_inst(Op::Return, ValueType::Void);
                }
                break;
            default:
                break;
            }
        }
    }

    if (!pending_trampolines.empty()) {
        if (out_fn->insts.empty() ||
            (out_fn->insts.back().op != Op::Return &&
             out_fn->insts.back().op != Op::Branch &&
             out_fn->insts.back().op != Op::CondBranch)) {
            if (inline_ctx) {
                Inst& br = emit_inst(Op::Branch, ValueType::Void);
                br.aux_id = inline_ctx->after_call_label;
            } else {
                if (out_fn->stage == ShaderStage::Fragment && out_fn->uses_rog_buffer) {
                    emit_inst(Op::RogUnlock, ValueType::Void);
                }
                emit_inst(Op::Return, ValueType::Void);
            }
        }
        for (const auto& tr : pending_trampolines) {
            Inst& lbl = emit_inst(Op::Label, ValueType::Void);
            lbl.aux_id = tr.tramp_label;
            emit_edge_phi_copies(tr.pred_bb, tr.succ_bb);
            Inst& br = emit_inst(Op::Branch, ValueType::Void);
            br.aux_id = map_bb_lbl(tr.succ_bb);
        }
    }

    if (inline_ctx) {
        return true;
    }

    // Emit all outlined helpers ONCE and rotate them immediately after the function prologue
    // (at lower PC than every caller BB) so every call site jumps backward (`PC < enclosing_jp`)
    // and every return-site dispatch jumps forward cleanly on Adreno 750's PC-ordered branchstack.
    if (!outlined_helpers.empty() && !bb_emit_order.empty()) {
        const size_t helpers_start_idx = out_fn->insts.size();
        {
            Inst& jmp_main = emit_inst(Op::Branch, ValueType::Void);
            jmp_main.aux_id = map_bb_lbl(bb_emit_order[0]);
        }
        for (const OutlinedHelper& oh : outlined_helpers) {
            if (oh.return_labels.empty()) continue;
            {
                Inst& elbl = emit_inst(Op::Label, ValueType::Void);
                elbl.aux_id = oh.entry_label;
            }
            for (size_t l = 0u; l < oh.ret_vregs.size(); ++l) {
                const uint32_t z = zero_const(oh.ret_types[l]);
                Inst& init_mv = emit_inst(Op::Mov, oh.ret_types[l]);
                init_mv.aux_id = oh.ret_vregs[l];
                init_mv.operands = {z};
            }
            InlineCallContext sub_ctx{};
            sub_ctx.next_id = &next_id;
            sub_ctx.next_label = &next_tramp_label;
            sub_ctx.depth = 1u;
            sub_ctx.after_call_label = oh.dispatch_label;
            sub_ctx.inherited_inline_samplers = inline_sampler_slots;
            sub_ctx.next_samp_slot = next_samp_slot;
            sub_ctx.next_samp_slot_ptr = &next_samp_slot;
            sub_ctx.alloca_objs = &alloca_objs; sub_ctx.slice_write_loops = &slice_write_loops;
            sub_ctx.active_inline_stack = &active_inline_stack;
            sub_ctx.local_mem_offsets = &local_mem_offsets;
            sub_ctx.next_local_mem_offset = &next_local_mem_offset;
            sub_ctx.in_outlined_body = true;
            sub_ctx.arg_lanes = oh.param_vregs;
            sub_ctx.ret_slots = oh.ret_vregs;
            sub_ctx.ret_slot_types = oh.ret_types;
            sub_ctx.arg_tex_slots = oh.arg_tex_slots;
            sub_ctx.arg_samp_slots = oh.arg_samp_slots;
            sub_ctx.arg_inline_samp_slots = oh.arg_inline_samp_slots;
            sub_ctx.arg_agg_tex_slots = oh.arg_agg_tex_slots;
            sub_ctx.arg_agg_samp_slots = oh.arg_agg_samp_slots;
            sub_ctx.arg_agg_isamp_slots = oh.arg_agg_isamp_slots;
            sub_ctx.arg_alloca_ptrs = oh.arg_alloca_ptrs;
            sub_ctx.arg_const_ptrs = oh.arg_const_ptrs;
            sub_ctx.arg_func_names = oh.arg_func_names;
            if (!lower_function_body(local_mod, *oh.callee_decl, *oh.callee_body, opts,
                                     static_globals, defined_funcs, nullptr, out_fn, out_error,
                                     &sub_ctx)) {
                return false;
            }
            {
                Inst& dlbl = emit_inst(Op::Label, ValueType::Void);
                dlbl.aux_id = oh.dispatch_label;
            }
            // Balanced binary-search return dispatch over `ret_site_vreg` (O(log K) dynamic tests).
            std::function<void(size_t, size_t)> emit_ret_dispatch = [&](size_t lo, size_t hi) {
                if (lo + 1u >= hi) {
                    Inst& br = emit_inst(Op::Branch, ValueType::Void);
                    br.aux_id = oh.return_labels[lo];
                    return;
                }
                const size_t mid = lo + (hi - lo) / 2u;
                uint32_t mid_cid = 0u, cmp_id = 0u;
                {
                    Inst& mc = emit_inst(Op::ConstU32, ValueType::U32);
                    mc.imm_bits = static_cast<uint64_t>(mid);
                    mid_cid = mc.id;
                }
                {
                    Inst& cmp = emit_inst(Op::ICmp, ValueType::U32);
                    cmp.comp = static_cast<uint8_t>(CmpPred::Lt);
                    cmp.flag = true;
                    cmp.operands = {oh.ret_site_vreg, mid_cid};
                    cmp_id = cmp.id;
                }
                const bool left_leaf = (lo + 1u == mid);
                const bool right_leaf = (mid + 1u == hi);
                const uint32_t left_lbl = left_leaf ? oh.return_labels[lo] : next_tramp_label++;
                const uint32_t right_lbl = right_leaf ? oh.return_labels[mid] : next_tramp_label++;
                {
                    Inst& cbr = emit_inst(Op::CondBranch, ValueType::Void);
                    cbr.operands = {cmp_id};
                    cbr.param_index = left_lbl;
                    cbr.aux_id = right_lbl;
                }
                if (!left_leaf) {
                    Inst& ll = emit_inst(Op::Label, ValueType::Void);
                    ll.aux_id = left_lbl;
                    emit_ret_dispatch(lo, mid);
                }
                if (!right_leaf) {
                    Inst& rl = emit_inst(Op::Label, ValueType::Void);
                    rl.aux_id = right_lbl;
                    emit_ret_dispatch(mid, hi);
                }
            };
            emit_ret_dispatch(0u, oh.return_labels.size());
            SnapFunction::OutlinedHelperMeta meta{};
            meta.entry_label = oh.entry_label;
            meta.return_labels = oh.return_labels;
            meta.out_vregs = oh.ret_vregs;
            for (const auto& [ai, sc] : oh.scalar_alloca_copies) {
                (void)ai;
                meta.out_vregs.push_back(sc.helper_vreg);
            }
            for (const auto& [ai, ap] : oh.arg_alloca_ptrs) {
                (void)ai;
                if (ap.alloca_id < alloca_objs.size()) {
                    for (const auto& sl : alloca_objs[ap.alloca_id].slots) {
                        if (sl.vreg_id != 0u) meta.out_vregs.push_back(sl.vreg_id);
                    }
                }
            }
            out_fn->outlined_helpers.push_back(std::move(meta));
        }
        std::rotate(out_fn->insts.begin() + static_cast<std::ptrdiff_t>(prologue_end_idx),
                    out_fn->insts.begin() + static_cast<std::ptrdiff_t>(helpers_start_idx),
                    out_fn->insts.end());
    }

    if (multi_bb && !out_fn->insts.empty()) {
        std::vector<Inst> preamble;
        struct LblBlock {
            uint32_t id = 0;
            std::vector<Inst> insts;
        };
        std::vector<LblBlock> lbl_blocks;
        std::unordered_map<uint32_t, size_t> lbl_to_idx;
        for (Inst& ins : out_fn->insts) {
            if (ins.op == Op::Label) {
                lbl_to_idx[ins.aux_id] = lbl_blocks.size();
                lbl_blocks.push_back(LblBlock{ins.aux_id, {}});
                lbl_blocks.back().insts.push_back(std::move(ins));
            } else if (lbl_blocks.empty()) {
                preamble.push_back(std::move(ins));
            } else {
                lbl_blocks.back().insts.push_back(std::move(ins));
            }
        }
        if (!lbl_blocks.empty()) {
            std::unordered_set<uint32_t> reachable;
            std::queue<uint32_t> q;
            uint32_t entry_lbl = lbl_blocks[0].id;
            for (const Inst& ins : preamble) {
                if (ins.op == Op::Branch) {
                    entry_lbl = ins.aux_id;
                    break;
                }
            }
            reachable.insert(entry_lbl);
            q.push(entry_lbl);
            while (!q.empty()) {
                const uint32_t lid = q.front();
                q.pop();
                auto lit = lbl_to_idx.find(lid);
                if (lit == lbl_to_idx.end()) continue;
                const auto& binsts = lbl_blocks[lit->second].insts;
                bool terminated = false;
                for (const Inst& ins : binsts) {
                    if (ins.op == Op::Branch) {
                        if (reachable.insert(ins.aux_id).second) q.push(ins.aux_id);
                        terminated = true;
                        break;
                    }
                    if (ins.op == Op::CondBranch) {
                        if (reachable.insert(ins.param_index).second) q.push(ins.param_index);
                        if (reachable.insert(ins.aux_id).second) q.push(ins.aux_id);
                        terminated = true;
                        break;
                    }
                    if (ins.op == Op::Return) {
                        terminated = true;
                        break;
                    }
                }
                if (!terminated && lit->second + 1u < lbl_blocks.size()) {
                    const uint32_t fall = lbl_blocks[lit->second + 1u].id;
                    if (reachable.insert(fall).second) q.push(fall);
                }
            }

            std::vector<Inst> kept;
            kept.reserve(out_fn->insts.size());
            for (Inst& ins : preamble) kept.push_back(std::move(ins));
            for (auto& blk : lbl_blocks) {
                if (reachable.count(blk.id)) {
                    for (Inst& ins : blk.insts) kept.push_back(std::move(ins));
                }
            }
            std::unordered_set<uint32_t> used_ids;
            std::unordered_set<uint32_t> defined_ids;
            for (const Inst& ins : kept) {
                if (ins.id != 0u) defined_ids.insert(ins.id);
                if (ins.aux_id != 0u && ins.op == Op::Mov) defined_ids.insert(ins.aux_id);
                for (uint32_t u : ins.operands) used_ids.insert(u);
            }
            std::vector<Inst> hoisted;
            for (auto& blk : lbl_blocks) {
                if (reachable.count(blk.id)) continue;
                for (Inst& ins : blk.insts) {
                    if ((ins.op == Op::ConstF16 || ins.op == Op::ConstF32 ||
                         ins.op == Op::ConstU32) &&
                        used_ids.count(ins.id) && !defined_ids.count(ins.id)) {
                        defined_ids.insert(ins.id);
                        hoisted.push_back(std::move(ins));
                    }
                }
            }
            if (!hoisted.empty()) {
                std::vector<Inst> final_insts;
                final_insts.reserve(hoisted.size() + kept.size());
                for (Inst& ins : hoisted) final_insts.push_back(std::move(ins));
                for (Inst& ins : kept) final_insts.push_back(std::move(ins));
                out_fn->insts = std::move(final_insts);
            } else {
                out_fn->insts = std::move(kept);
            }
        }
    }

    // Cooperative workgroup-parallel lowering for single-thread guarded
    // `air.write_imageblock_slice_to_texture_2d[_array]` calls:
    // Apple AGX shaders emit `if ((tid.x | tid.y) == 0) { write_imageblock_slice_to_texture_2d(...); }`
    // because AGX triggers a hardware DMA from one thread. On Adreno 750, executing the lowered
    // 32x32 (1024-pixel) copy loop serially on thread (0,0) leaves 1023 threads idle and inflates
    // full-screen blur/backdrop passes by ~1024x. When the `tid==(0,0)` guard contains strictly
    // workgroup-uniform address math plus our lowered slice-write loop (no other side effects and
    // no escaped SSA defs), hoist all threads into the block and stride `(y, x)` by
    // `(LocalIdY/X, LocalSizeY/X)`.
    if (!inline_ctx && out_fn->stage == ShaderStage::Compute && !slice_write_loops.empty()) {
        auto& insts = out_fn->insts;
        for (const SliceWriteLoopMeta& sw : slice_write_loops) {
            std::unordered_map<uint32_t, size_t> id_to_idx;
            std::unordered_map<uint32_t, size_t> lbl_to_idx;
            std::unordered_map<uint32_t, uint32_t> lbl_preds;
            id_to_idx.reserve(insts.size());
            for (size_t idx = 0u; idx < insts.size(); ++idx) {
                const Inst& ins = insts[idx];
                if (ins.id != 0u) id_to_idx[ins.id] = idx;
                if (ins.op == Op::Label) {
                    lbl_to_idx[ins.aux_id] = idx;
                } else if (ins.op == Op::Branch) {
                    ++lbl_preds[ins.aux_id];
                } else if (ins.op == Op::CondBranch) {
                    ++lbl_preds[ins.param_index];
                    ++lbl_preds[ins.aux_id];
                }
            }
            auto it_yi = id_to_idx.find(sw.y_init_id);
            auto it_xi = id_to_idx.find(sw.x_init_id);
            auto it_xs = id_to_idx.find(sw.x_step_id);
            auto it_ys = id_to_idx.find(sw.y_step_id);
            auto it_yd = lbl_to_idx.find(sw.y_done_label);
            if (it_yi == id_to_idx.end() || it_xi == id_to_idx.end() ||
                it_xs == id_to_idx.end() || it_ys == id_to_idx.end() ||
                it_yd == lbl_to_idx.end()) {
                continue;
            }
            size_t y_init_idx = it_yi->second;
            size_t x_init_idx = it_xi->second;
            size_t x_step_idx = it_xs->second;
            size_t y_step_idx = it_ys->second;
            size_t y_done_idx = it_yd->second;
            if (!(y_init_idx < x_init_idx && x_init_idx < x_step_idx &&
                  x_step_idx < y_step_idx && y_step_idx < y_done_idx)) {
                continue;
            }

            // 1. Find immediately enclosing block Label(L_true) preceded by CondBranch(cond, L_true, L_false).
            size_t true_lbl_idx = SIZE_MAX;
            for (size_t j = y_init_idx; j > 0u; --j) {
                const Inst& prev = insts[j - 1u];
                if (prev.op == Op::Label) {
                    true_lbl_idx = j - 1u;
                    break;
                }
                if (prev.op == Op::Branch || prev.op == Op::CondBranch ||
                    prev.op == Op::Return || prev.op == Op::Barrier) {
                    break;
                }
            }
            if (true_lbl_idx == SIZE_MAX || true_lbl_idx == 0u) continue;
            const uint32_t l_true = insts[true_lbl_idx].aux_id;
            const Inst& guard_cbr = insts[true_lbl_idx - 1u];
            if (guard_cbr.op != Op::CondBranch || guard_cbr.param_index != l_true ||
                guard_cbr.operands.empty() || lbl_preds[l_true] != 1u) {
                continue;
            }
            const uint32_t l_false = guard_cbr.aux_id;

            // 2. Verify guard condition strictly tests threadgroup leader (tid.x|tid.y [|tid.z] == 0,
            //    (simd_lane|simd_group) == 0, or linearized lid.y * stride + lid.x == 0).
            std::function<bool(uint32_t, int)> is_pos_const = [&](uint32_t vid, int depth) -> bool {
                if (depth > 4) return false;
                auto it = id_to_idx.find(vid);
                if (it == id_to_idx.end()) return false;
                const Inst& ins = insts[it->second];
                if (ins.op == Op::ConstU32 && ins.imm_bits > 0u) return true;
                if ((ins.op == Op::ZExt || ins.op == Op::ITrunc || ins.op == Op::Mov) &&
                    !ins.operands.empty()) {
                    return is_pos_const(ins.operands[0], depth + 1);
                }
                return false;
            };
            std::function<bool(uint32_t, int)> is_local_id_expr = [&](uint32_t vid, int depth) -> bool {
                if (depth > 8) return false;
                auto it = id_to_idx.find(vid);
                if (it == id_to_idx.end()) return false;
                const Inst& ins = insts[it->second];
                if (ins.op == Op::SysValue) {
                    return ins.sysval == SysValueKind::LocalIdX ||
                           ins.sysval == SysValueKind::LocalIdY ||
                           ins.sysval == SysValueKind::LocalIdZ ||
                           ins.sysval == SysValueKind::LocalIndex ||
                           ins.sysval == SysValueKind::ThreadIndexInSimdgroup ||
                           ins.sysval == SysValueKind::SimdgroupIndexInThreadgroup;
                }
                if ((ins.op == Op::ZExt || ins.op == Op::SExt || ins.op == Op::ITrunc ||
                     ins.op == Op::Mov) && !ins.operands.empty()) {
                    return is_local_id_expr(ins.operands[0], depth + 1);
                }
                if ((ins.op == Op::BitOr || ins.op == Op::IAdd) && ins.operands.size() >= 2u) {
                    return is_local_id_expr(ins.operands[0], depth + 1) &&
                           is_local_id_expr(ins.operands[1], depth + 1);
                }
                if (ins.op == Op::IMul && ins.operands.size() >= 2u) {
                    return (is_local_id_expr(ins.operands[0], depth + 1) &&
                            is_pos_const(ins.operands[1], 0)) ||
                           (is_local_id_expr(ins.operands[1], depth + 1) &&
                            is_pos_const(ins.operands[0], 0));
                }
                return false;
            };
            std::function<bool(uint32_t, int)> is_zero_val = [&](uint32_t vid, int depth) -> bool {
                if (depth > 6) return false;
                auto it = id_to_idx.find(vid);
                if (it == id_to_idx.end()) return false;
                const Inst& ins = insts[it->second];
                if (ins.op == Op::ConstU32 && ins.imm_bits == 0u) return true;
                if ((ins.op == Op::ZExt || ins.op == Op::ITrunc || ins.op == Op::Mov) &&
                    !ins.operands.empty()) {
                    return is_zero_val(ins.operands[0], depth + 1);
                }
                if ((ins.op == Op::IAdd || ins.op == Op::BitOr) && ins.operands.size() >= 2u) {
                    return is_zero_val(ins.operands[0], depth + 1) &&
                           is_zero_val(ins.operands[1], depth + 1);
                }
                return false;
            };
            std::function<bool(uint32_t, int)> is_tid0_cond = [&](uint32_t vid, int depth) -> bool {
                if (depth > 6) return false;
                auto it = id_to_idx.find(vid);
                if (it == id_to_idx.end()) return false;
                const Inst& ins = insts[it->second];
                if (ins.op == Op::ICmp && ins.comp == static_cast<uint8_t>(CmpPred::Eq) &&
                    ins.operands.size() >= 2u) {
                    return (is_local_id_expr(ins.operands[0], 0) && is_zero_val(ins.operands[1], 0)) ||
                           (is_local_id_expr(ins.operands[1], 0) && is_zero_val(ins.operands[0], 0));
                }
                if (ins.op == Op::BitAnd && ins.operands.size() >= 2u) {
                    return is_tid0_cond(ins.operands[0], depth + 1) &&
                           is_tid0_cond(ins.operands[1], depth + 1);
                }
                if ((ins.op == Op::ZExt || ins.op == Op::ITrunc || ins.op == Op::Mov) &&
                    !ins.operands.empty()) {
                    return is_tid0_cond(ins.operands[0], depth + 1);
                }
                return false;
            };
            if (!is_tid0_cond(guard_cbr.operands[0], 0)) continue;

            // 3. Find block terminator `Branch(l_false)` after `y_done_idx`.
            size_t end_br_idx = SIZE_MAX;
            for (size_t k = y_done_idx + 1u; k < insts.size(); ++k) {
                const Inst& ins = insts[k];
                if (ins.op == Op::Branch && ins.aux_id == l_false) {
                    end_br_idx = k;
                    break;
                }
                if (ins.op == Op::Label || ins.op == Op::Branch || ins.op == Op::CondBranch ||
                    ins.op == Op::Return) {
                    break;
                }
            }
            if (end_br_idx == SIZE_MAX) continue;

            // 4. Verify zero non-loop side effects and zero thread-varying dependencies inside the block.
            std::function<bool(uint32_t, int)> is_thread_varying_expr = [&](uint32_t vid, int depth) -> bool {
                if (vid == 0u) return false;
                if (depth > 12) return true;
                auto it = id_to_idx.find(vid);
                if (it == id_to_idx.end()) return false;
                const Inst& ins = insts[it->second];
                if (ins.op == Op::SysValue) {
                    return ins.sysval == SysValueKind::LocalIdX ||
                           ins.sysval == SysValueKind::LocalIdY ||
                           ins.sysval == SysValueKind::LocalIdZ ||
                           ins.sysval == SysValueKind::LocalIndex ||
                           ins.sysval == SysValueKind::ThreadPosX ||
                           ins.sysval == SysValueKind::ThreadPosY ||
                           ins.sysval == SysValueKind::ThreadPosZ ||
                           ins.sysval == SysValueKind::ThreadIndexInSimdgroup ||
                           ins.sysval == SysValueKind::SimdgroupIndexInThreadgroup;
                }
                if (ins.op == Op::SimdOp || ins.op == Op::QuadOp) return true;
                for (uint32_t dep : ins.operands) {
                    if (is_thread_varying_expr(dep, depth + 1)) return true;
                }
                return false;
            };
            std::function<bool(uint32_t, SysValueKind, int)> resolves_to_thread_pos =
                [&](uint32_t vid, SysValueKind axis, int depth) -> bool {
                if (vid == 0u || depth > 8) return false;
                auto it = id_to_idx.find(vid);
                if (it == id_to_idx.end()) return false;
                const Inst& ins = insts[it->second];
                if (ins.op == Op::SysValue) return ins.sysval == axis;
                if ((ins.op == Op::ZExt || ins.op == Op::SExt || ins.op == Op::ITrunc ||
                     ins.op == Op::Mov) && !ins.operands.empty()) {
                    return resolves_to_thread_pos(ins.operands[0], axis, depth + 1);
                }
                return false;
            };
            // Apple AGX idiom (e.g. QuartzCore `variable_blur_downsample_compute`):
            // Under `if ((tid.x | tid.y) == 0)`, `gid` (`ThreadPosX/Y`) equals `WorkgroupId * LocalSize`.
            // When we parallelize across all threads, `gid + tid` would double `tid` (`tgPos*tgSize + 2*tid`)!
            // Rewrite `ThreadPosX/Y` tile origins into workgroup-uniform `WorkgroupId * LocalSize`.
            const bool rewrite_tex_x_gid = resolves_to_thread_pos(sw.tex_x, SysValueKind::ThreadPosX, 0);
            const bool rewrite_tex_y_gid = resolves_to_thread_pos(sw.tex_y, SysValueKind::ThreadPosY, 0);
            const auto it_dst_x = id_to_idx.find(sw.dst_x_add_id);
            const auto it_dst_y = id_to_idx.find(sw.dst_y_add_id);
            if ((rewrite_tex_x_gid && it_dst_x == id_to_idx.end()) ||
                (rewrite_tex_y_gid && it_dst_y == id_to_idx.end())) {
                continue;
            }
            size_t dst_x_idx = (it_dst_x != id_to_idx.end()) ? it_dst_x->second : SIZE_MAX;
            size_t dst_y_idx = (it_dst_y != id_to_idx.end()) ? it_dst_y->second : SIZE_MAX;
            if ((!rewrite_tex_x_gid && is_thread_varying_expr(sw.tex_x, 0)) ||
                (!rewrite_tex_y_gid && is_thread_varying_expr(sw.tex_y, 0)) ||
                is_thread_varying_expr(sw.sz_x, 0) ||
                is_thread_varying_expr(sw.sz_y, 0) ||
                is_thread_varying_expr(sw.ib_base_x, 0) ||
                is_thread_varying_expr(sw.ib_base_y, 0) ||
                (sw.is_arr && is_thread_varying_expr(sw.slice_id, 0)) ||
                (sw.mip_id != 0u && is_thread_varying_expr(sw.mip_id, 0))) {
                continue;
            }

            bool block_clean = true;
            std::unordered_set<uint32_t> block_defs;
            std::unordered_set<uint32_t> block_const_ids;
            auto is_pure_const_op = [](Op op) noexcept -> bool {
                return op == Op::ConstF16 || op == Op::ConstF32 || op == Op::ConstU32;
            };
            auto check_non_loop_inst = [&](const Inst& ins) -> bool {
                if (ins.op == Op::StoreGlobal || ins.op == Op::StoreLocal ||
                    ins.op == Op::ImageblockWrite || ins.op == Op::ImageStore2D ||
                    ins.op == Op::ImageStoreEx || ins.op == Op::ColorStore ||
                    ins.op == Op::AtomicGlobal || ins.op == Op::AtomicLocal ||
                    ins.op == Op::AtomicImage || ins.op == Op::Barrier ||
                    ins.op == Op::MemFence || ins.op == Op::RogLock ||
                    ins.op == Op::RogUnlock || ins.op == Op::Discard ||
                    ins.op == Op::Return || ins.op == Op::Branch ||
                    ins.op == Op::CondBranch || ins.op == Op::Label) {
                    return false;
                }
                if (ins.op == Op::SysValue &&
                    (ins.sysval == SysValueKind::LocalIdX || ins.sysval == SysValueKind::LocalIdY ||
                     ins.sysval == SysValueKind::LocalIdZ || ins.sysval == SysValueKind::LocalIndex ||
                     ins.sysval == SysValueKind::ThreadPosX || ins.sysval == SysValueKind::ThreadPosY ||
                     ins.sysval == SysValueKind::ThreadPosZ ||
                     ins.sysval == SysValueKind::ThreadIndexInSimdgroup ||
                     ins.sysval == SysValueKind::SimdgroupIndexInThreadgroup)) {
                    return false;
                }
                for (uint32_t op_id : ins.operands) {
                    if (is_thread_varying_expr(op_id, 0)) return false;
                }
                return true;
            };
            for (size_t k = true_lbl_idx + 1u; k < end_br_idx; ++k) {
                const Inst& ins = insts[k];
                if (ins.id != 0u) {
                    if (is_pure_const_op(ins.op)) {
                        block_const_ids.insert(ins.id);
                    } else {
                        block_defs.insert(ins.id);
                    }
                }
                if (ins.op == Op::Mov && ins.aux_id != 0u) block_defs.insert(ins.aux_id);
                if (k < y_init_idx || k > y_done_idx) {
                    if ((rewrite_tex_x_gid && ins.id == sw.tex_x) ||
                        (rewrite_tex_y_gid && ins.id == sw.tex_y)) {
                        continue;
                    }
                    if (!check_non_loop_inst(ins)) {
                        block_clean = false;
                        break;
                    }
                }
            }
            if (!block_clean) continue;

            // 5. Verify no non-constant value defined inside the guarded block escapes outside
            //    `[true_lbl_idx, end_br_idx]`. Pure compile-time constants (`ConstU32`/`ConstF16`/`ConstF32`)
            //    materialized inside `L_true` and reused by later blocks (e.g. QuartzCore
            //    `variable_blur_copy_base_mip_compute` & `variable_blur_downsample_compute_agx2` Loop #1!)
            //    are hoisted to function entry so SSA dominance holds and cooperative parallelization succeeds!
            bool has_escape = false;
            std::unordered_set<uint32_t> escaping_const_ids;
            for (size_t k = 0u; k < insts.size() && !has_escape; ++k) {
                if (k >= true_lbl_idx && k <= end_br_idx) continue;
                for (uint32_t op_id : insts[k].operands) {
                    if (block_defs.count(op_id)) {
                        has_escape = true;
                        break;
                    }
                    if (block_const_ids.count(op_id)) {
                        escaping_const_ids.insert(op_id);
                    }
                }
            }
            if (has_escape) continue;
            if (!escaping_const_ids.empty()) {
                std::vector<Inst> hoisted_consts;
                std::vector<Inst> remaining;
                hoisted_consts.reserve(escaping_const_ids.size());
                remaining.reserve(insts.size());
                for (size_t k = 0u; k < insts.size(); ++k) {
                    if (k > true_lbl_idx && k < end_br_idx &&
                        is_pure_const_op(insts[k].op) && escaping_const_ids.count(insts[k].id)) {
                        hoisted_consts.push_back(std::move(insts[k]));
                    } else {
                        remaining.push_back(std::move(insts[k]));
                    }
                }
                std::vector<Inst> combined;
                combined.reserve(hoisted_consts.size() + remaining.size());
                for (Inst& hc : hoisted_consts) combined.push_back(std::move(hc));
                for (Inst& ri : remaining) combined.push_back(std::move(ri));
                insts = std::move(combined);
                id_to_idx.clear();
                lbl_to_idx.clear();
                for (size_t idx = 0u; idx < insts.size(); ++idx) {
                    const Inst& ins = insts[idx];
                    if (ins.id != 0u) id_to_idx[ins.id] = idx;
                    if (ins.op == Op::Label) lbl_to_idx[ins.aux_id] = idx;
                }
                y_init_idx = id_to_idx[sw.y_init_id];
                x_init_idx = id_to_idx[sw.x_init_id];
                x_step_idx = id_to_idx[sw.x_step_id];
                y_step_idx = id_to_idx[sw.y_step_id];
                y_done_idx = lbl_to_idx[sw.y_done_label];
                true_lbl_idx = lbl_to_idx[l_true];
                if (rewrite_tex_x_gid) dst_x_idx = id_to_idx[sw.dst_x_add_id];
                if (rewrite_tex_y_gid) dst_y_idx = id_to_idx[sw.dst_y_add_id];
                end_br_idx = SIZE_MAX;
                for (size_t k = y_done_idx + 1u; k < insts.size(); ++k) {
                    if (insts[k].op == Op::Branch && insts[k].aux_id == l_false) {
                        end_br_idx = k;
                        break;
                    }
                }
                if (end_br_idx == SIZE_MAX) continue;
            }

            // 5b. Direct-Write LM & Barrier Elimination (V35.7):
            // When this is the sole slice-write loop in the compute kernel, has zero cross-thread
            // imageblock/LM reads, zero reads of `sw.tex_slot` (write-only output texture, so
            // direct stores cannot race with neighbor reads in in-place blurs!), and every
            // ImageblockWrite is a complete contiguous `sw.nch`-channel store preceding the guard
            // with no intervening barrier, rewrite each ImageblockWrite group directly into a
            // bounds-guarded `ImageStoreEx(tex_slot, tex_x + wx, tex_y + wy, vals)`, remove the
            // slice-write loop & redundant workgroup barrier, and clear `uses_imageblock`!
            if (slice_write_loops.size() == 1u && sw.base_off == 0 && sw.ib_sample_id == 0u &&
                sw.nch >= 1u && sw.nch <= 4u &&
                is_zero_val(sw.ib_base_x, 0) && is_zero_val(sw.ib_base_y, 0)) {
                bool direct_ok = true;
                bool has_any_global_store = false;
                bool has_any_atomic_or_other_uav_rw = false;
                size_t first_ibw_idx = SIZE_MAX;
                struct IbwGroup {
                    size_t start_idx = 0u;
                    bool has_xy = false;
                    uint32_t wx = 0u;
                    uint32_t wy = 0u;
                    std::array<uint32_t, 4> vals{};
                };
                std::vector<IbwGroup> ibw_groups;

                for (size_t k = 0u; k < insts.size() && direct_ok; ++k) {
                    const Inst& ins = insts[k];
                    const bool in_loop_body = (k >= y_init_idx && k <= y_done_idx);
                    if (ins.op == Op::LoadLocal || ins.op == Op::StoreLocal ||
                        ins.op == Op::AtomicLocal) {
                        direct_ok = false;
                        break;
                    }
                    if (!in_loop_body && ins.op == Op::ImageblockRead) {
                        direct_ok = false;
                        break;
                    }
                    if (ins.op == Op::StoreGlobal || ins.op == Op::AtomicGlobal) {
                        has_any_global_store = true;
                        has_any_atomic_or_other_uav_rw = true;
                    }
                    if (ins.op == Op::AtomicImage) {
                        has_any_atomic_or_other_uav_rw = true;
                        if (ins.slot == sw.tex_slot) {
                            direct_ok = false;
                            break;
                        }
                    }
                    if (ins.op == Op::ImageLoad2D || ins.op == Op::ImageLoadEx ||
                        ins.op == Op::TexFetch2D || ins.op == Op::TexSample2D ||
                        ins.op == Op::TexSampleEx || ins.op == Op::TexGather) {
                        if (ins.slot == sw.tex_slot) {
                            // Output texture is also read (e.g. in-place blur) — keep LM double buffer!
                            direct_ok = false;
                            break;
                        }
                    }
                    if (ins.op == Op::ImageStore2D || ins.op == Op::ImageStoreEx) {
                        if (!in_loop_body) {
                            has_any_atomic_or_other_uav_rw = true;
                        }
                    }
                    if (ins.op == Op::ImageblockWrite) {
                        if (k >= true_lbl_idx - 1u || k + sw.nch > true_lbl_idx - 1u) {
                            direct_ok = false;
                            break;
                        }
                        const bool has_xy = (ins.operands.size() == 3u);
                        if (!(ins.operands.size() == 1u || has_xy)) {
                            direct_ok = false;
                            break;
                        }
                        IbwGroup grp{};
                        grp.start_idx = k;
                        grp.has_xy = has_xy;
                        if (has_xy) {
                            grp.wx = ins.operands[1];
                            grp.wy = ins.operands[2];
                        }
                        for (uint32_t c = 0u; c < sw.nch; ++c) {
                            const Inst& wc = insts[k + c];
                            if (wc.op != Op::ImageblockWrite || wc.flag ||
                                is_half_type(wc.type) != is_half_type(sw.vst) ||
                                wc.offset_bytes != static_cast<int32_t>(c * sw.elem_b) ||
                                wc.operands.size() != ins.operands.size() ||
                                (has_xy && (wc.operands[1] != grp.wx || wc.operands[2] != grp.wy))) {
                                direct_ok = false;
                                break;
                            }
                            grp.vals[c] = wc.operands[0];
                        }
                        if (!direct_ok) break;
                        if (first_ibw_idx == SIZE_MAX) first_ibw_idx = k;
                        ibw_groups.push_back(grp);
                        k += sw.nch - 1u;
                    }
                }
                if (ibw_groups.empty()) direct_ok = false;
                // Ensure every Barrier in the function leads straight (fallthrough or 1 unconditional
                // Branch) to the `guard_cbr` block with zero intervening ImageblockWrite/side-effect
                // instructions — proving no execution path can write the imageblock after a Barrier!
                if (direct_ok) {
                    auto leads_directly_to_guard = [&](size_t start_k) -> bool {
                        size_t cur = start_k;
                        int hops = 0;
                        while (cur < insts.size() && hops < 4) {
                            if (cur == true_lbl_idx - 1u) return true;
                            const Inst& ci = insts[cur];
                            if (ci.op == Op::Branch) {
                                auto lit = lbl_to_idx.find(ci.aux_id);
                                if (lit == lbl_to_idx.end()) return false;
                                cur = lit->second + 1u;
                                ++hops;
                                continue;
                            }
                            if (ci.op == Op::Label) {
                                ++cur;
                                continue;
                            }
                            if (ci.op == Op::CondBranch || ci.op == Op::Return ||
                                ci.op == Op::Barrier || ci.op == Op::ImageblockWrite ||
                                ci.op == Op::ImageStore2D || ci.op == Op::ImageStoreEx ||
                                ci.op == Op::StoreGlobal || ci.op == Op::AtomicGlobal ||
                                ci.op == Op::AtomicImage) {
                                return false;
                            }
                            ++cur;
                        }
                        return false;
                    };
                    for (size_t k = 0u; k < insts.size(); ++k) {
                        if (insts[k].op == Op::Barrier && !leads_directly_to_guard(k + 1u)) {
                            direct_ok = false;
                            break;
                        }
                    }
                }
                if (direct_ok) {
                    for (size_t k = true_lbl_idx; k < insts.size(); ++k) {
                        if (k >= true_lbl_idx && k <= end_br_idx) continue;
                        const Inst& ins = insts[k];
                        if (ins.op == Op::Branch) {
                            auto lit = lbl_to_idx.find(ins.aux_id);
                            if (lit != lbl_to_idx.end() && lit->second < true_lbl_idx) {
                                direct_ok = false;
                                break;
                            }
                        } else if (ins.op == Op::CondBranch) {
                            auto l1 = lbl_to_idx.find(ins.param_index);
                            auto l2 = lbl_to_idx.find(ins.aux_id);
                            if ((l1 != lbl_to_idx.end() && l1->second < true_lbl_idx) ||
                                (l2 != lbl_to_idx.end() && l2->second < true_lbl_idx)) {
                                direct_ok = false;
                                break;
                            }
                        }
                    }
                }

                // Compute pure workgroup-uniform hoist slice for (tex_x, tex_y, sz_x, sz_y[, slice_id])
                // into BB0 (before the first control-flow instruction or first ImageblockWrite).
                size_t hoist_pos = first_ibw_idx;
                if (direct_ok) {
                    for (size_t k = 0u; k < first_ibw_idx; ++k) {
                        const Op op = insts[k].op;
                        if (op == Op::Label || op == Op::Branch || op == Op::CondBranch ||
                            op == Op::Return) {
                            hoist_pos = k;
                            break;
                        }
                    }
                }
                std::unordered_set<size_t> hoist_idx_set;
                std::vector<size_t> hoist_indices;
                if (direct_ok) {
                    std::vector<uint32_t> wl = {sw.sz_x, sw.sz_y};
                    if (!rewrite_tex_x_gid) wl.push_back(sw.tex_x);
                    if (!rewrite_tex_y_gid) wl.push_back(sw.tex_y);
                    if (sw.is_arr && sw.slice_id != 0u) wl.push_back(sw.slice_id);
                    if (sw.mip_id != 0u) wl.push_back(sw.mip_id);
                    while (!wl.empty() && direct_ok) {
                        const uint32_t vid = wl.back();
                        wl.pop_back();
                        if (vid == 0u) continue;
                        if (is_thread_varying_expr(vid, 0)) {
                            direct_ok = false;
                            break;
                        }
                        auto it = id_to_idx.find(vid);
                        if (it == id_to_idx.end()) {
                            direct_ok = false;
                            break;
                        }
                        const size_t pos = it->second;
                        if (pos < hoist_pos) continue; // Already dominates function entry (and proven uniform above)!
                        if (pos >= y_init_idx) {
                            direct_ok = false;
                            break;
                        }
                        if (!hoist_idx_set.insert(pos).second) continue;
                        const Inst& hi = insts[pos];
                        if (!check_non_loop_inst(hi) ||
                            (hi.op == Op::Mov && hi.aux_id != 0u) ||
                            hi.op == Op::ImageblockRead || hi.op == Op::LoadLocal ||
                            hi.op == Op::ImageLoad2D || hi.op == Op::ImageLoadEx ||
                            hi.op == Op::TexSample2D || hi.op == Op::TexSampleEx ||
                            hi.op == Op::TexFetch2D || hi.op == Op::TexGather ||
                            hi.op == Op::ColorFetch || hi.op == Op::SimdOp || hi.op == Op::QuadOp ||
                            (hi.op == Op::LoadGlobal && has_any_global_store) ||
                            (hi.op == Op::SysValue &&
                             (hi.sysval == SysValueKind::ThreadPosX ||
                              hi.sysval == SysValueKind::ThreadPosY ||
                              hi.sysval == SysValueKind::ThreadPosZ))) {
                            direct_ok = false;
                            break;
                        }
                        for (uint32_t dep : hi.operands) wl.push_back(dep);
                    }
                    if (direct_ok) {
                        hoist_indices.assign(hoist_idx_set.begin(), hoist_idx_set.end());
                        std::sort(hoist_indices.begin(), hoist_indices.end());
                    }
                }

                if (direct_ok) {
                    const bool drop_barriers = !has_any_global_store && !has_any_atomic_or_other_uav_rw;
                    std::unordered_map<uint32_t, uint32_t> remap;
                    auto map_id = [&](uint32_t id) -> uint32_t {
                        auto it = remap.find(id);
                        return (it != remap.end()) ? it->second : id;
                    };
                    std::vector<Inst> hoisted_clones;
                    hoisted_clones.reserve(hoist_indices.size());
                    for (size_t pos : hoist_indices) {
                        Inst c = insts[pos];
                        const uint32_t old_id = c.id;
                        c.id = next_id++;
                        for (uint32_t& op_id : c.operands) op_id = map_id(op_id);
                        if (old_id != 0u) remap[old_id] = c.id;
                        hoisted_clones.push_back(std::move(c));
                    }
                    auto emit_hoisted_wg_origin = [&](SysValueKind wg_k, SysValueKind ls_k) -> uint32_t {
                        Inst wg{};
                        wg.id = next_id++;
                        wg.op = Op::SysValue;
                        wg.type = ValueType::U32;
                        wg.sysval = wg_k;
                        const uint32_t wg_id = wg.id;
                        hoisted_clones.push_back(std::move(wg));
                        Inst ls{};
                        ls.id = next_id++;
                        ls.op = Op::SysValue;
                        ls.type = ValueType::U32;
                        ls.sysval = ls_k;
                        const uint32_t ls_id = ls.id;
                        hoisted_clones.push_back(std::move(ls));
                        Inst mul{};
                        mul.id = next_id++;
                        mul.op = Op::IMul;
                        mul.type = ValueType::U32;
                        mul.operands = {wg_id, ls_id};
                        const uint32_t mul_id = mul.id;
                        hoisted_clones.push_back(std::move(mul));
                        return mul_id;
                    };
                    const uint32_t h_tex_x = rewrite_tex_x_gid
                                                 ? emit_hoisted_wg_origin(SysValueKind::WorkgroupIdX,
                                                                          SysValueKind::LocalSizeX)
                                                 : map_id(sw.tex_x);
                    const uint32_t h_tex_y = rewrite_tex_y_gid
                                                 ? emit_hoisted_wg_origin(SysValueKind::WorkgroupIdY,
                                                                          SysValueKind::LocalSizeY)
                                                 : map_id(sw.tex_y);
                    const uint32_t h_sz_x = map_id(sw.sz_x);
                    const uint32_t h_sz_y = map_id(sw.sz_y);
                    const uint32_t h_slice_id = sw.is_arr ? map_id(sw.slice_id) : 0u;
                    const uint32_t h_mip_id = (sw.mip_id != 0u) ? map_id(sw.mip_id) : 0u;

                    std::unordered_map<size_t, size_t> grp_by_start;
                    for (size_t gi = 0u; gi < ibw_groups.size(); ++gi) {
                        grp_by_start[ibw_groups[gi].start_idx] = gi;
                    }

                    std::vector<Inst> rebuilt;
                    rebuilt.reserve(insts.size() + hoisted_clones.size() + ibw_groups.size() * 14u);
                    for (size_t k = 0u; k < insts.size(); ++k) {
                        if (k == hoist_pos) {
                            for (Inst& hc : hoisted_clones) rebuilt.push_back(std::move(hc));
                        }
                        if (k == true_lbl_idx - 1u) {
                            Inst br{};
                            br.id = next_id++;
                            br.op = Op::Branch;
                            br.type = ValueType::Void;
                            br.aux_id = l_false;
                            rebuilt.push_back(std::move(br));
                            k = end_br_idx; // Skip the entire slice-write block!
                            continue;
                        }
                        if (drop_barriers && insts[k].op == Op::Barrier) {
                            continue;
                        }
                        auto git = grp_by_start.find(k);
                        if (git != grp_by_start.end()) {
                            const IbwGroup& grp = ibw_groups[git->second];
                            uint32_t wx = grp.wx;
                            uint32_t wy = grp.wy;
                            if (!grp.has_xy) {
                                Inst lx{};
                                lx.id = next_id++;
                                lx.op = Op::SysValue;
                                lx.type = ValueType::U32;
                                lx.sysval = SysValueKind::LocalIdX;
                                wx = lx.id;
                                rebuilt.push_back(std::move(lx));
                                Inst ly{};
                                ly.id = next_id++;
                                ly.op = Op::SysValue;
                                ly.type = ValueType::U32;
                                ly.sysval = SysValueKind::LocalIdY;
                                wy = ly.id;
                                rebuilt.push_back(std::move(ly));
                            } else {
                                auto ensure_u32 = [&](uint32_t v) -> uint32_t {
                                    auto it = id_to_idx.find(v);
                                    if (it != id_to_idx.end() && is_half_type(insts[it->second].type)) {
                                        Inst ze{};
                                        ze.id = next_id++;
                                        ze.op = Op::ZExt;
                                        ze.type = ValueType::U32;
                                        ze.operands = {v};
                                        const uint32_t zid = ze.id;
                                        rebuilt.push_back(std::move(ze));
                                        return zid;
                                    }
                                    return v;
                                };
                                wx = ensure_u32(wx);
                                wy = ensure_u32(wy);
                            }
                            Inst cx{};
                            cx.id = next_id++;
                            cx.op = Op::ICmp;
                            cx.type = ValueType::U32;
                            cx.comp = static_cast<uint8_t>(CmpPred::Lt);
                            cx.flag = true;
                            cx.operands = {wx, h_sz_x};
                            const uint32_t cx_id = cx.id;
                            rebuilt.push_back(std::move(cx));

                            Inst cy{};
                            cy.id = next_id++;
                            cy.op = Op::ICmp;
                            cy.type = ValueType::U32;
                            cy.comp = static_cast<uint8_t>(CmpPred::Lt);
                            cy.flag = true;
                            cy.operands = {wy, h_sz_y};
                            const uint32_t cy_id = cy.id;
                            rebuilt.push_back(std::move(cy));

                            Inst inb{};
                            inb.id = next_id++;
                            inb.op = Op::BitAnd;
                            inb.type = ValueType::U32;
                            inb.operands = {cx_id, cy_id};
                            const uint32_t inb_id = inb.id;
                            rebuilt.push_back(std::move(inb));

                            const uint32_t l_store = next_tramp_label++;
                            const uint32_t l_skip = next_tramp_label++;
                            Inst cbr{};
                            cbr.id = next_id++;
                            cbr.op = Op::CondBranch;
                            cbr.type = ValueType::Void;
                            cbr.operands = {inb_id};
                            cbr.param_index = l_store;
                            cbr.aux_id = l_skip;
                            rebuilt.push_back(std::move(cbr));

                            Inst ls{};
                            ls.id = next_id++;
                            ls.op = Op::Label;
                            ls.type = ValueType::Void;
                            ls.aux_id = l_store;
                            rebuilt.push_back(std::move(ls));

                            Inst dx{};
                            dx.id = next_id++;
                            dx.op = Op::IAdd;
                            dx.type = ValueType::U32;
                            dx.operands = {h_tex_x, wx};
                            const uint32_t dx_id = dx.id;
                            rebuilt.push_back(std::move(dx));

                            Inst dy{};
                            dy.id = next_id++;
                            dy.op = Op::IAdd;
                            dy.type = ValueType::U32;
                            dy.operands = {h_tex_y, wy};
                            const uint32_t dy_id = dy.id;
                            rebuilt.push_back(std::move(dy));

                            Inst st{};
                            st.id = next_id++;
                            st.op = Op::ImageStoreEx;
                            st.type = sw.vst;
                            st.slot = static_cast<uint8_t>(sw.tex_slot);
                            st.subop = 2u;
                            st.tex_flags = static_cast<uint8_t>(
                                (sw.is_arr ? kTexFlagArray : 0u) |
                                (h_mip_id != 0u ? kTexFlagLod : 0u));
                            st.operands.push_back(dx_id);
                            st.operands.push_back(dy_id);
                            if (sw.is_arr) st.operands.push_back(h_slice_id);
                            for (uint32_t c = 0u; c < sw.nch; ++c) st.operands.push_back(grp.vals[c]);
                            if (h_mip_id != 0u) st.operands.push_back(h_mip_id);
                            rebuilt.push_back(std::move(st));

                            Inst bskip{};
                            bskip.id = next_id++;
                            bskip.op = Op::Branch;
                            bskip.type = ValueType::Void;
                            bskip.aux_id = l_skip;
                            rebuilt.push_back(std::move(bskip));

                            Inst lsk{};
                            lsk.id = next_id++;
                            lsk.op = Op::Label;
                            lsk.type = ValueType::Void;
                            lsk.aux_id = l_skip;
                            rebuilt.push_back(std::move(lsk));

                            k += sw.nch - 1u;
                            continue;
                        }
                        rebuilt.push_back(std::move(insts[k]));
                    }
                    for (auto& ins : rebuilt) {
                        if (ins.op == Op::SysValue) {
                            if (ins.sysval == SysValueKind::ImageblockWidth) {
                                ins.sysval = SysValueKind::LocalSizeX;
                            } else if (ins.sysval == SysValueKind::ImageblockHeight) {
                                ins.sysval = SysValueKind::LocalSizeY;
                            }
                        }
                    }
                    insts = std::move(rebuilt);
                    out_fn->uses_imageblock = false;
                    out_fn->imageblock_bytes_per_sample = 0u;
                    break;
                }
            }

            // 6. Determine whether a trailing Barrier is needed after cooperative read of LM.
            bool needs_trailing_barrier = true;
            if (auto fl_it = lbl_to_idx.find(l_false); fl_it != lbl_to_idx.end()) {
                const size_t next_after = fl_it->second + 1u;
                if (next_after < insts.size()) {
                    const Op aop = insts[next_after].op;
                    if (aop == Op::Return || aop == Op::Barrier) {
                        needs_trailing_barrier = false;
                    } else if (aop == Op::Branch) {
                        if (auto bl_it = lbl_to_idx.find(insts[next_after].aux_id);
                            bl_it != lbl_to_idx.end() && bl_it->second + 1u < insts.size() &&
                            insts[bl_it->second + 1u].op == Op::Return) {
                            needs_trailing_barrier = false;
                        }
                    }
                }
            }

            // 7. Apply transformation: remove leader-only branch and stride loop across all threads!
            insts[true_lbl_idx - 1u].op = Op::Branch;
            insts[true_lbl_idx - 1u].operands.clear();
            insts[true_lbl_idx - 1u].param_index = 0u;
            insts[true_lbl_idx - 1u].aux_id = l_true;

            Inst lid_x{};
            lid_x.id = next_id++;
            lid_x.op = Op::SysValue;
            lid_x.type = ValueType::U32;
            lid_x.sysval = SysValueKind::LocalIdX;
            Inst lid_y{};
            lid_y.id = next_id++;
            lid_y.op = Op::SysValue;
            lid_y.type = ValueType::U32;
            lid_y.sysval = SysValueKind::LocalIdY;
            Inst lsz_x{};
            lsz_x.id = next_id++;
            lsz_x.op = Op::SysValue;
            lsz_x.type = ValueType::U32;
            lsz_x.sysval = SysValueKind::LocalSizeX;
            Inst lsz_y{};
            lsz_y.id = next_id++;
            lsz_y.op = Op::SysValue;
            lsz_y.type = ValueType::U32;
            lsz_y.sysval = SysValueKind::LocalSizeY;

            insts[y_init_idx].operands[0] = lid_y.id;
            insts[x_init_idx].operands[0] = lid_x.id;
            insts[x_step_idx].operands[1] = lsz_x.id;
            insts[y_step_idx].operands[1] = lsz_y.id;

            std::vector<Inst> prep = {lid_x, lid_y, lsz_x, lsz_y};
            if (rewrite_tex_x_gid) {
                Inst wgx{};
                wgx.id = next_id++;
                wgx.op = Op::SysValue;
                wgx.type = ValueType::U32;
                wgx.sysval = SysValueKind::WorkgroupIdX;
                Inst ox{};
                ox.id = next_id++;
                ox.op = Op::IMul;
                ox.type = ValueType::U32;
                ox.operands = {wgx.id, lsz_x.id};
                insts[dst_x_idx].operands[0] = ox.id;
                prep.push_back(wgx);
                prep.push_back(ox);
            }
            if (rewrite_tex_y_gid) {
                Inst wgy{};
                wgy.id = next_id++;
                wgy.op = Op::SysValue;
                wgy.type = ValueType::U32;
                wgy.sysval = SysValueKind::WorkgroupIdY;
                Inst oy{};
                oy.id = next_id++;
                oy.op = Op::IMul;
                oy.type = ValueType::U32;
                oy.operands = {wgy.id, lsz_y.id};
                insts[dst_y_idx].operands[0] = oy.id;
                prep.push_back(wgy);
                prep.push_back(oy);
            }
            const size_t prep_n = prep.size();
            insts.insert(insts.begin() + static_cast<std::ptrdiff_t>(y_init_idx),
                         prep.begin(), prep.end());
            if (needs_trailing_barrier) {
                Inst bar{};
                bar.id = next_id++;
                bar.op = Op::Barrier;
                bar.type = ValueType::Void;
                insts.insert(insts.begin() + static_cast<std::ptrdiff_t>(end_br_idx + prep_n), bar);
            }
        }
    }

    if (out_reflection && !stage_var_names.empty()) {
        out_reflection->stage_varying_names[fn_decl.name] = std::move(stage_var_names);
    }
    return true;
}

} // namespace

bool BitcodeAirReader::load_from_memory(const uint8_t* data,
                                        size_t size,
                                        const BitcodeAirOptions& opts,
                                        SnapModule* out_module,
                                        AirModuleReflection* out_reflection,
                                        std::string* out_error) {
    if (!data || size < 4 || !out_module) {
        if (out_error) *out_error = "null AIR bitcode input";
        return false;
    }
    out_module->functions.clear();

    std::shared_ptr<const ParsedAirModule> parsed = get_or_parse_air_module(data, size, out_error);
    if (!parsed) {
        return false;
    }

    StaticGlobalState custom_static_globals{};
    const StaticGlobalState& static_globals =
        opts.function_constants.empty()
            ? parsed->get_default_static_globals()
            : (custom_static_globals = evaluate_static_initializers(
                   parsed->mod, parsed->function_bodies, opts, &parsed->base_global_mem));

    BcModule work_mod = parsed->mod;
    size_t body_idx = 0;
    for (const auto& fn_decl : parsed->mod.functions) {
        if (fn_decl.is_proto) continue;
        if (body_idx >= parsed->function_bodies.size()) break;
        const auto& body = parsed->function_bodies[body_idx++];
        if (!opts.target_function.empty()) {
            if (fn_decl.name != opts.target_function) continue;
        } else if (fn_decl.name.rfind("_GLOBAL__sub_I_", 0) == 0) {
            continue;
        }
        SnapFunction sfn{};
        if (!lower_function_body(work_mod, fn_decl, body, opts, static_globals,
                                 parsed->defined_funcs, out_reflection, &sfn, out_error)) {
            return false;
        }
        out_module->functions.push_back(std::move(sfn));
    }

    if (out_module->functions.empty()) {
        if (out_error) *out_error = "no matching shader functions decoded from AIR bitcode";
        return false;
    }
    return true;
}

bool BitcodeAirReader::inspect_function_constants(const uint8_t* data,
                                                  size_t size,
                                                  std::vector<FunctionConstantInfo>* out_constants,
                                                  std::string* out_error) {
    if (!data || size < 4u || !out_constants) {
        if (out_error) *out_error = "null AIR bitcode input";
        return false;
    }
    out_constants->clear();

    std::shared_ptr<const ParsedAirModule> parsed = get_or_parse_air_module(data, size, out_error);
    if (!parsed) return false;

    const BcModule& mod = parsed->mod;
    auto mtl_type_from_str = [](const std::string& s) noexcept -> uint32_t {
        if (s == "bool") return 53u;
        if (s == "bool2") return 54u;
        if (s == "bool3") return 55u;
        if (s == "bool4") return 56u;
        if (s == "char" || s == "int8_t") return 45u;
        if (s == "char2") return 46u;
        if (s == "char3") return 47u;
        if (s == "char4") return 48u;
        if (s == "uchar" || s == "uint8_t") return 49u;
        if (s == "uchar2") return 50u;
        if (s == "uchar3") return 51u;
        if (s == "uchar4") return 52u;
        if (s == "short" || s == "int16_t") return 37u;
        if (s == "short2") return 38u;
        if (s == "short3") return 39u;
        if (s == "short4") return 40u;
        if (s == "ushort" || s == "uint16_t") return 41u;
        if (s == "ushort2") return 42u;
        if (s == "ushort3") return 43u;
        if (s == "ushort4") return 44u;
        if (s == "int" || s == "int32_t") return 29u;
        if (s == "int2") return 30u;
        if (s == "int3") return 31u;
        if (s == "int4") return 32u;
        if (s == "uint" || s == "uint32_t") return 33u;
        if (s == "uint2") return 34u;
        if (s == "uint3") return 35u;
        if (s == "uint4") return 36u;
        if (s == "half") return 16u;
        if (s == "half2") return 17u;
        if (s == "half3") return 18u;
        if (s == "half4") return 19u;
        if (s == "float") return 3u;
        if (s == "float2") return 4u;
        if (s == "float3") return 5u;
        if (s == "float4") return 6u;
        if (s == "long" || s == "int64_t") return 121u;
        if (s == "ulong" || s == "uint64_t") return 125u;
        return 0u;
    };
    auto mtl_type_from_bc = [&](uint32_t ty_id) noexcept -> uint32_t {
        if (ty_id >= mod.types.size()) return 33u;
        const TypeDesc& t = mod.types[ty_id];
        if (t.kind == TypeDesc::Kind::Float) return 3u;
        if (t.kind == TypeDesc::Kind::Half) return 16u;
        if (t.kind == TypeDesc::Kind::Integer) {
            if (t.bit_width == 1u) return 53u;
            if (t.bit_width <= 8u) return 49u;
            if (t.bit_width <= 16u) return 41u;
            if (t.bit_width <= 32u) return 33u;
            return 125u;
        }
        if (t.kind == TypeDesc::Kind::Vector && t.pointee_or_elem < mod.types.size()) {
            const uint32_t n = std::clamp<uint32_t>(t.num_elts, 2u, 4u) - 1u;
            const TypeDesc& e = mod.types[t.pointee_or_elem];
            if (e.kind == TypeDesc::Kind::Float) return 3u + n;
            if (e.kind == TypeDesc::Kind::Half) return 16u + n;
            if (e.kind == TypeDesc::Kind::Integer) {
                if (e.bit_width == 1u) return 53u + n;
                if (e.bit_width <= 8u) return 49u + n;
                if (e.bit_width <= 16u) return 41u + n;
                return 33u + n;
            }
        }
        return 33u;
    };

    std::unordered_set<uint32_t> seen_indices;
    const std::unordered_map<uint32_t, GlobalPtr> empty_ptrs{};
    if (auto it = mod.named_md.find("air.function_constants"); it != mod.named_md.end()) {
        for (uint32_t entry_idx : it->second) {
            if (entry_idx >= mod.md_items.size()) continue;
            const auto ops = decode_air_node_ops(mod, mod.md_items[entry_idx]);
            if (ops.size() < 4u) continue;
            const OptU32 fc_idx = md_item_u32(mod, ops[3]);
            if (!fc_idx.has) continue;
            FunctionConstantInfo info{};
            info.index = fc_idx.val;
            if (ops[2] < mod.md_items.size() && mod.md_items[ops[2]].kind == MdItem::Kind::String) {
                info.name = mod.md_items[ops[2]].str;
            }
            if (ops[1] < mod.md_items.size() && mod.md_items[ops[1]].kind == MdItem::Kind::String) {
                info.mtl_data_type = mtl_type_from_str(mod.md_items[ops[1]].str);
            }
            if (info.mtl_data_type == 0u && ops[0] < mod.md_items.size() &&
                mod.md_items[ops[0]].kind == MdItem::Kind::Value) {
                GlobalPtr gp{};
                if (resolve_global_ptr_const(mod, mod.module_values, empty_ptrs,
                                             mod.md_items[ops[0]].val_id, &gp)) {
                    for (const auto& g : mod.globals) {
                        if (g.value_id == gp.gvid) {
                            info.mtl_data_type = mtl_type_from_bc(g.value_type_id);
                            break;
                        }
                    }
                }
            }
            if (info.mtl_data_type == 0u) info.mtl_data_type = 53u; // Bool fallback
            if (ops.size() >= 5u) {
                const OptU32 req = md_item_u32(mod, ops[4]);
                info.required = (req.has && req.val != 0u);
            }
            if (info.name.empty()) {
                info.name = "function_constant_" + std::to_string(info.index);
            }
            seen_indices.insert(info.index);
            out_constants->push_back(std::move(info));
        }
    }

    for (const auto& g : mod.globals) {
        const size_t pos = g.name.find(".MTL_FC_INIT_");
        if (pos == std::string::npos) continue;
        const size_t num_start = pos + 13u;
        size_t num_end = num_start;
        while (num_end < g.name.size() && g.name[num_end] >= '0' && g.name[num_end] <= '9') ++num_end;
        if (num_end == num_start) continue;
        const uint32_t fc_idx = static_cast<uint32_t>(std::strtoul(
            g.name.substr(num_start, num_end - num_start).c_str(), nullptr, 10));
        if (seen_indices.count(fc_idx)) continue;
        FunctionConstantInfo info{};
        info.index = fc_idx;
        info.name = "function_constant_" + std::to_string(fc_idx);
        info.mtl_data_type = mtl_type_from_bc(g.value_type_id);
        info.required = false;
        seen_indices.insert(fc_idx);
        out_constants->push_back(std::move(info));
    }
    return true;
}

} // namespace snapmetal::compiler
