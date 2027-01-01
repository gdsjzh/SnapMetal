#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace snapmetal::mtl4 {

constexpr size_t kMaxTensorRank = 16u;

/// Returns element size in bytes for standard byte-addressed MTLTensorDataType values.
/// Sub-byte packed types (int4/uint4/int2/uint2/fp4) return 0 and are rejected honestly.
inline size_t tensor_element_bytes(int64_t data_type) noexcept {
    switch (data_type) {
    case 33: // MTLDataTypeChar (Int8)
    case 37: // MTLDataTypeUChar (UInt8)
    case 141: // MetalFloat8E5M2
    case 142: // MetalFloat8E4M3
    case 145: // MetalFloat8UE8M0
        return 1u;
    case 16: // MTLDataTypeHalf (Float16)
    case 29: // MTLDataTypeShort (Int16)
    case 30: // MTLDataTypeUShort (UInt16)
    case 121: // MTLDataTypeBFloat (BFloat16)
        return 2u;
    case 3:  // MTLDataTypeFloat (Float32)
    case 25: // MTLDataTypeInt (Int32)
    case 26: // MTLDataTypeUInt (UInt32)
        return 4u;
    default:
        return 0u;
    }
}

/// Computes compact row-major (innermost dim 0 contiguous) strides, total byte size, and alignment
/// for a tensor descriptor. Returns false on invalid rank, zero dim, unsupported type, or overflow.
inline bool compute_tensor_layout(const int64_t* dims,
                                  size_t rank,
                                  int64_t data_type,
                                  uint64_t* out_size,
                                  uint64_t* out_align,
                                  int64_t* out_strides /* optional, rank elems */) noexcept {
    if (!out_size || !out_align || rank > kMaxTensorRank) return false;
    const size_t elem_sz = tensor_element_bytes(data_type);
    if (elem_sz == 0u) return false;
    if (rank == 0u) {
        *out_size = static_cast<uint64_t>(elem_sz);
        *out_align = 64u;
        return true;
    }
    if (!dims) return false;
    uint64_t elems = 1u;
    for (size_t i = 0u; i < rank; ++i) {
        if (dims[i] <= 0) return false;
        if (out_strides) out_strides[i] = static_cast<int64_t>(elems);
        const uint64_t d = static_cast<uint64_t>(dims[i]);
        if (elems > (std::numeric_limits<uint64_t>::max() / d)) return false;
        elems *= d;
    }
    if (elems > (std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(elem_sz))) {
        return false;
    }
    const uint64_t raw_bytes = elems * static_cast<uint64_t>(elem_sz);
    *out_size = (raw_bytes + 63ull) & ~63ull;
    *out_align = 64u;
    return true;
}

/// Strided N-dimensional CPU tensor slice copy (handles rank 0..16 safely without recursion overflow).
/// Strides are in *elements* per Metal MTLTensor contract.
inline bool copy_tensor_slice_cpu(const uint8_t* src,
                                  size_t src_byte_len,
                                  const int64_t* src_origin,
                                  const int64_t* src_strides,
                                  uint8_t* dst,
                                  size_t dst_byte_len,
                                  const int64_t* dst_origin,
                                  const int64_t* dst_strides,
                                  const int64_t* slice_dims,
                                  size_t rank,
                                  size_t elem_bytes) noexcept {
    if (!src || !dst || elem_bytes == 0u || rank > kMaxTensorRank) return false;
    if (rank == 0u) {
        if (elem_bytes > src_byte_len || elem_bytes > dst_byte_len) return false;
        std::memcpy(dst, src, elem_bytes);
        return true;
    }
    if (!src_strides || !dst_strides || !slice_dims) return false;
    for (size_t i = 0u; i < rank; ++i) {
        if (slice_dims[i] < 0 || src_strides[i] < 0 || dst_strides[i] < 0) return false;
        if (slice_dims[i] == 0) return true;
        if (src_origin && src_origin[i] < 0) return false;
        if (dst_origin && dst_origin[i] < 0) return false;
    }

    // Compute base offsets safely
    uint64_t src_base = 0u;
    uint64_t dst_base = 0u;
    uint64_t src_max_end = 0u;
    uint64_t dst_max_end = 0u;
    for (size_t i = 0u; i < rank; ++i) {
        const uint64_t so = src_origin ? static_cast<uint64_t>(src_origin[i]) : 0u;
        const uint64_t do_ = dst_origin ? static_cast<uint64_t>(dst_origin[i]) : 0u;
        const uint64_t ss = static_cast<uint64_t>(src_strides[i]);
        const uint64_t ds = static_cast<uint64_t>(dst_strides[i]);
        const uint64_t len = static_cast<uint64_t>(slice_dims[i]);
        src_base += so * ss;
        dst_base += do_ * ds;
        if (len > 0u) {
            src_max_end += (so + len - 1u) * ss;
            dst_max_end += (do_ + len - 1u) * ds;
        }
    }
    if ((src_max_end + 1u) > (src_byte_len / elem_bytes)) return false;
    if ((dst_max_end + 1u) > (dst_byte_len / elem_bytes)) return false;

    const bool inner_contig = (src_strides[0] == 1 && dst_strides[0] == 1);
    const size_t inner_len = static_cast<size_t>(slice_dims[0]);
    const size_t inner_bytes = inner_len * elem_bytes;

    std::array<int64_t, kMaxTensorRank> coord{};
    for (;;) {
        uint64_t s_off = src_base;
        uint64_t d_off = dst_base;
        for (size_t i = (inner_contig ? 1u : 0u); i < rank; ++i) {
            s_off += static_cast<uint64_t>(coord[i]) * static_cast<uint64_t>(src_strides[i]);
            d_off += static_cast<uint64_t>(coord[i]) * static_cast<uint64_t>(dst_strides[i]);
        }
        if (inner_contig) {
            std::memcpy(dst + d_off * elem_bytes, src + s_off * elem_bytes, inner_bytes);
        } else {
            std::memcpy(dst + d_off * elem_bytes, src + s_off * elem_bytes, elem_bytes);
        }
        size_t dim = inner_contig ? 1u : 0u;
        while (dim < rank) {
            ++coord[dim];
            if (coord[dim] < slice_dims[dim]) break;
            coord[dim] = 0;
            ++dim;
        }
        if (dim >= rank) break;
    }
    return true;
}

/// CPU backing store for MTL4CounterHeap (timestamp entries = uint64_t).
struct TimestampCounterHeap {
    int64_t type = 0; // 0=Invalid, 1=Timestamp
    std::vector<uint64_t> entries;

    explicit TimestampCounterHeap(int64_t t, size_t count) : type(t), entries(count, 0ull) {}

    void write(size_t index, uint64_t value) noexcept {
        if (type == 1 && index < entries.size()) {
            entries[index] = value;
        }
    }

    void invalidate_range(size_t location, size_t length) noexcept {
        if (location >= entries.size() || length == 0u) return;
        const size_t end = std::min(entries.size(), location + length);
        for (size_t i = location; i < end; ++i) entries[i] = 0ull;
    }

    bool resolve_range(size_t location, size_t length, std::vector<uint64_t>* out) const {
        if (!out || location > entries.size() || length > entries.size() - location) return false;
        out->assign(entries.begin() + static_cast<std::ptrdiff_t>(location),
                    entries.begin() + static_cast<std::ptrdiff_t>(location + length));
        return true;
    }
};

} // namespace snapmetal::mtl4
