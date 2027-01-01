#include "snapmetal/metallib_reader.hpp"

#include <algorithm>
#include <cstring>

namespace snapmetal::compiler {

namespace {

uint16_t read_u16(const uint8_t* p) noexcept {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

uint32_t read_u32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

uint64_t read_u64(const uint8_t* p) noexcept {
    return static_cast<uint64_t>(read_u32(p)) | (static_cast<uint64_t>(read_u32(p + 4)) << 32u);
}

uint32_t read_be32(const uint8_t* p) noexcept {
    return (static_cast<uint32_t>(p[0]) << 24u) | (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u) | static_cast<uint32_t>(p[3]);
}

uint64_t read_be64(const uint8_t* p) noexcept {
    return (static_cast<uint64_t>(read_be32(p)) << 32u) | static_cast<uint64_t>(read_be32(p + 4));
}

bool fourcc_eq(const uint8_t* p, const char* cc) noexcept {
    return p[0] == static_cast<uint8_t>(cc[0]) && p[1] == static_cast<uint8_t>(cc[1]) &&
           p[2] == static_cast<uint8_t>(cc[2]) && p[3] == static_cast<uint8_t>(cc[3]);
}

bool is_raw_bitcode(const uint8_t* p, size_t size) noexcept {
    return size >= 4 && p[0] == 'B' && p[1] == 'C' && p[2] == 0xc0u && p[3] == 0xdeu;
}

bool is_darwin_bitcode_wrapper(const uint8_t* p, size_t size) noexcept {
    return size >= 20 && read_u32(p) == 0x0b17c0deu;
}

bool is_macho_64(const uint8_t* p, size_t size) noexcept {
    return size >= 32 && read_u32(p) == 0xfeedfacfu;
}

bool extract_air_slice(const uint8_t* data,
                       size_t size,
                       const uint8_t** out_ptr,
                       size_t* out_size,
                       std::string* out_error) {
    if (!data || size < 8) return false;
    const uint32_t magic_be = read_be32(data);
    if (magic_be != 0xcafebabeu && magic_be != 0xcafebabfu) {
        *out_ptr = data;
        *out_size = size;
        return true;
    }

    const bool fat64 = (magic_be == 0xcafebabfu);
    const size_t arch_stride = fat64 ? 32u : 20u;
    const uint32_t nfat = read_be32(data + 4);
    const uint32_t max_scan = std::min<uint32_t>(nfat, 64u);
    if (8u + static_cast<size_t>(max_scan) * arch_stride > size) {
        if (out_error) *out_error = "truncated universal metallib fat header";
        return false;
    }

    static constexpr uint32_t kCpuTypeAir64 = 0x01000017u;
    const uint8_t* fallback_ptr = nullptr;
    size_t fallback_sz = 0;

    for (uint32_t i = 0; i < max_scan; ++i) {
        const uint8_t* rec = data + 8u + static_cast<size_t>(i) * arch_stride;
        const uint32_t cputype = read_be32(rec);
        const uint64_t off = fat64 ? read_be64(rec + 8) : static_cast<uint64_t>(read_be32(rec + 8));
        const uint64_t sz = fat64 ? read_be64(rec + 16) : static_cast<uint64_t>(read_be32(rec + 12));
        if (off > size || sz > size - off || sz < 4) continue;

        const uint8_t* slice = data + off;
        if (cputype == kCpuTypeAir64) {
            *out_ptr = slice;
            *out_size = static_cast<size_t>(sz);
            return true;
        }
        if (!fallback_ptr &&
            (fourcc_eq(slice, "MTLB") || is_raw_bitcode(slice, static_cast<size_t>(sz)) ||
             is_darwin_bitcode_wrapper(slice, static_cast<size_t>(sz)) ||
             is_macho_64(slice, static_cast<size_t>(sz)))) {
            fallback_ptr = slice;
            fallback_sz = static_cast<size_t>(sz);
        }
    }

    if (fallback_ptr) {
        *out_ptr = fallback_ptr;
        *out_size = fallback_sz;
        return true;
    }
    if (out_error) *out_error = "universal metallib contains no AIR64 or MTLB slice";
    return false;
}

ShaderStage stage_from_metallib_type(uint8_t t) noexcept {
    switch (t) {
    case 0:
        return ShaderStage::Vertex;
    case 1:
        return ShaderStage::Fragment;
    case 2:
        return ShaderStage::Compute;
    case 6:
        return ShaderStage::Intersection;
    case 7:
        return ShaderStage::Mesh;
    case 8:
        return ShaderStage::Object;
    case 3: // Helper / Dynamic library function
    case 4: // Visible function
    case 5: // Stitchable / CoreImage function
    default:
        return ShaderStage::Compute;
    }
}

bool parse_mtlb_container(const uint8_t* data,
                          size_t size,
                          const uint8_t* backing_base,
                          bool zero_copy,
                          std::vector<MetallibEntry>* out_entries,
                          std::string* out_error,
                          uint8_t* out_library_type = nullptr,
                          std::string* out_install_name = nullptr) {
    if (size < 88 || !fourcc_eq(data, "MTLB")) {
        if (out_error) *out_error = "unsupported shader library header (expected MTLB or AIR bitcode)";
        return false;
    }

    if (out_library_type) {
        *out_library_type = data[0x0Au];
    }

    const uint64_t func_off = read_u64(data + 0x18);
    const uint64_t func_sz = read_u64(data + 0x20);
    const uint64_t bitcode_off = read_u64(data + 0x48);
    const uint64_t bitcode_sz = read_u64(data + 0x50);

    if (func_off >= size || func_sz > size - func_off || func_off + 4 > size) {
        if (out_error) *out_error = "MTLB function list out of bounds";
        return false;
    }
    if (bitcode_off >= size || bitcode_sz > size - bitcode_off) {
        if (out_error) *out_error = "MTLB bitcode section out of bounds";
        return false;
    }

    if (out_install_name && out_install_name->empty()) {
        auto scan_install_name_tags = [&](size_t start_off, size_t end_off) {
            size_t tpos = start_off;
            while (tpos + 4u <= end_off) {
                const uint8_t* tag = data + tpos;
                tpos += 4u;
                if (fourcc_eq(tag, "ENDT")) break;
                if (tpos + 2u > end_off) break;
                const uint16_t tlen = read_u16(data + tpos);
                tpos += 2u;
                if (tlen > end_off - tpos) break;
                if ((fourcc_eq(tag, "NAME") || fourcc_eq(tag, "INSN")) && tlen > 0u) {
                    size_t slen = tlen;
                    while (slen > 0u && data[tpos + slen - 1u] == 0u) --slen;
                    if (slen > 0u) {
                        out_install_name->assign(reinterpret_cast<const char*>(data + tpos), slen);
                        return;
                    }
                }
                tpos += tlen;
            }
        };
        // Apple dynamic MTLB (type == 2, e.g. CoreImage.metallib) appends a tagged tail
        // `NAME <u16 len> <installName\0> ENDT` immediately after the bitcode section;
        // also check any extended header tags between 0x58 and func_off.
        const size_t tail_off = static_cast<size_t>(bitcode_off + bitcode_sz);
        if (tail_off < size) {
            scan_install_name_tags(tail_off, size);
        }
        if (out_install_name->empty() && func_off > 0x58u) {
            scan_install_name_tags(0x58u, static_cast<size_t>(func_off));
        }
    }

    size_t pos = static_cast<size_t>(func_off);
    const size_t func_end = std::min<size_t>(size, static_cast<size_t>(func_off + 4u + func_sz));
    if (pos + 4 > func_end) {
        if (out_error) *out_error = "MTLB truncated function table";
        return false;
    }
    const uint32_t num_funcs = read_u32(data + pos);
    pos += 4;

    const size_t before_count = out_entries->size();
    if (num_funcs > 0u && num_funcs <= 65536u) {
        out_entries->reserve(before_count + num_funcs);
    }

    for (uint32_t fi = 0; fi < num_funcs; ++fi) {
        if (pos + 4 > func_end) break;
        const size_t entry_start = pos;
        const uint32_t entry_bytes = read_u32(data + pos);
        if (entry_bytes < 8u || entry_bytes > func_end - entry_start) break;
        const size_t entry_end = entry_start + entry_bytes;
        pos += 4;

        MetallibEntry entry{};
        uint64_t entry_bc_off = 0;
        uint64_t entry_bc_size = 0;
        bool has_off = false;

        while (pos + 4 <= entry_end) {
            const uint8_t* tag = data + pos;
            pos += 4;
            if (fourcc_eq(tag, "ENDT")) {
                break;
            }
            if (pos + 2 > entry_end) break;
            const uint16_t tag_len = read_u16(data + pos);
            pos += 2;
            if (tag_len > entry_end - pos) break;

            if (fourcc_eq(tag, "NAME") && tag_len > 0) {
                size_t slen = tag_len;
                while (slen > 0 && data[pos + slen - 1] == 0) --slen;
                entry.name.assign(reinterpret_cast<const char*>(data + pos), slen);
            } else if (fourcc_eq(tag, "TYPE") && tag_len >= 1) {
                entry.raw_type = data[pos];
                entry.stage = stage_from_metallib_type(data[pos]);
            } else if (fourcc_eq(tag, "OFFT") && tag_len >= 24) {
                entry_bc_off = read_u64(data + pos + 16);
                has_off = true;
            } else if (fourcc_eq(tag, "HASH") && tag_len >= 32) {
                std::memcpy(entry.hash.data(), data + pos, 32);
            } else if (fourcc_eq(tag, "MDSZ") && tag_len >= 8) {
                entry_bc_size = read_u64(data + pos);
            }
            pos += tag_len;
        }
        pos = entry_end;

        const uint8_t* bc_ptr = nullptr;
        size_t bc_len = 0u;
        if (has_off && entry_bc_size > 0 && entry_bc_off <= bitcode_sz &&
            entry_bc_size <= bitcode_sz - entry_bc_off) {
            bc_ptr = data + bitcode_off + entry_bc_off;
            bc_len = static_cast<size_t>(entry_bc_size);
        } else if (!has_off && bitcode_sz >= 4) {
            bc_ptr = data + bitcode_off;
            bc_len = static_cast<size_t>(bitcode_sz);
        }
        if (bc_ptr && bc_len > 0u) {
            if (zero_copy && backing_base) {
                entry.backing_offset = static_cast<size_t>(bc_ptr - backing_base);
                entry.backing_size = bc_len;
            } else {
                entry.bitcode.assign(bc_ptr, bc_ptr + bc_len);
            }
        }
        if (!entry.name.empty() && (!entry.bitcode.empty() || entry.backing_size > 0u)) {
            out_entries->push_back(std::move(entry));
        }
    }

    if (out_entries->size() == before_count && bitcode_sz >= 4 &&
        (is_raw_bitcode(data + bitcode_off, static_cast<size_t>(bitcode_sz)) ||
         is_darwin_bitcode_wrapper(data + bitcode_off, static_cast<size_t>(bitcode_sz)))) {
        MetallibEntry fallback{};
        fallback.name = "__raw_air_module__";
        if (zero_copy && backing_base) {
            fallback.backing_offset = static_cast<size_t>((data + bitcode_off) - backing_base);
            fallback.backing_size = static_cast<size_t>(bitcode_sz);
        } else {
            fallback.bitcode.assign(data + bitcode_off, data + bitcode_off + bitcode_sz);
        }
        out_entries->push_back(std::move(fallback));
    }

    return out_entries->size() > before_count;
}

bool parse_macho_binary_archive(const uint8_t* data,
                                size_t size,
                                const uint8_t* backing_base,
                                bool zero_copy,
                                std::vector<MetallibEntry>* out_entries,
                                std::string* out_error) {
    if (!is_macho_64(data, size)) return false;
    const uint32_t ncmds = read_u32(data + 16);
    const uint32_t sizeofcmds = read_u32(data + 20);
    if (32u + static_cast<size_t>(sizeofcmds) > size) {
        if (out_error) *out_error = "truncated Mach-O binary archive load commands";
        return false;
    }

    size_t cmd_off = 32u;
    const size_t cmds_end = 32u + static_cast<size_t>(sizeofcmds);
    for (uint32_t ci = 0; ci < ncmds && cmd_off + 8u <= cmds_end; ++ci) {
        const uint32_t cmd = read_u32(data + cmd_off);
        const uint32_t cmdsize = read_u32(data + cmd_off + 4u);
        if (cmdsize < 8u || cmdsize > cmds_end - cmd_off) break;

        // LC_SEGMENT_64 (0x19): scan sections for `__metallib` containing 1+ packed MTLB blobs.
        if (cmd == 0x19u && cmdsize >= 72u) {
            const uint32_t nsects = read_u32(data + cmd_off + 64u);
            size_t sect_off = cmd_off + 72u;
            for (uint32_t si = 0; si < nsects && sect_off + 80u <= cmd_off + cmdsize; ++si) {
                const char* sectname = reinterpret_cast<const char*>(data + sect_off);
                if (std::strncmp(sectname, "__metallib", 10) == 0) {
                    const uint64_t sec_size = read_u64(data + sect_off + 40u);
                    const uint32_t sec_offset = read_u32(data + sect_off + 48u);
                    if (sec_offset <= size && sec_size <= size - sec_offset && sec_size >= 88u) {
                        const uint8_t* sec_ptr = data + sec_offset;
                        const size_t sec_len = static_cast<size_t>(sec_size);
                        size_t pos = 0u;
                        while (pos + 88u <= sec_len) {
                            if (!fourcc_eq(sec_ptr + pos, "MTLB")) {
                                size_t next = pos + 1u;
                                while (next + 4u <= sec_len && !fourcc_eq(sec_ptr + next, "MTLB")) {
                                    ++next;
                                }
                                if (next + 88u > sec_len) break;
                                pos = next;
                            }
                            const uint64_t mtlb_file_sz = read_u64(sec_ptr + pos + 0x10u);
                            const size_t blob_sz =
                                (mtlb_file_sz >= 88u && mtlb_file_sz <= sec_len - pos)
                                    ? static_cast<size_t>(mtlb_file_sz)
                                    : (sec_len - pos);
                            (void)parse_mtlb_container(sec_ptr + pos, blob_sz, backing_base,
                                                       zero_copy, out_entries, nullptr);
                            const size_t adv = (blob_sz + 15u) & ~static_cast<size_t>(15u);
                            if (adv == 0u || adv > sec_len - pos) break;
                            pos += adv;
                        }
                    }
                }
                sect_off += 80u;
            }
        }
        cmd_off += cmdsize;
    }

    if (out_entries->empty()) {
        if (out_error) *out_error = "Mach-O binary archive contains no decodable AIR functions";
        return false;
    }
    return true;
}

bool parse_impl(const uint8_t* data,
                size_t size,
                bool zero_copy,
                MetallibArchive* out_archive,
                std::string* out_error,
                std::shared_ptr<const void> borrow_owner = nullptr) {
    if (!data || size < 4 || !out_archive) {
        if (out_error) *out_error = "null or empty shader library buffer";
        return false;
    }
    out_archive->entries.clear();
    out_archive->backing_blob.reset();
    out_archive->name_index.clear();
    out_archive->library_type = 0u;
    out_archive->install_name.clear();

    const uint8_t* slice_data = nullptr;
    size_t slice_size = 0;
    if (!extract_air_slice(data, size, &slice_data, &slice_size, out_error)) {
        return false;
    }

    if (zero_copy) {
        std::shared_ptr<const ByteBlob> backing =
            borrow_owner ? std::make_shared<const ByteBlob>(slice_data, slice_size, std::move(borrow_owner))
                         : std::make_shared<const ByteBlob>(
                               std::vector<uint8_t>(slice_data, slice_data + slice_size));
        data = backing->data();
        size = backing->size();
        out_archive->backing_blob = std::move(backing);
    } else {
        data = slice_data;
        size = slice_size;
    }

    // Case 1: Raw LLVM Bitcode (`BC\xc0\xde`) or Darwin Wrapper (`0x0B17C0DE`)
    if (is_raw_bitcode(data, size) || is_darwin_bitcode_wrapper(data, size)) {
        MetallibEntry entry{};
        entry.name = "__raw_air_module__";
        if (zero_copy) {
            entry.backing_offset = 0u;
            entry.backing_size = size;
        } else {
            entry.bitcode.assign(data, data + size);
        }
        out_archive->entries.push_back(std::move(entry));
        out_archive->rebuild_index();
        return true;
    }

    // Case 2: Mach-O 64-bit Binary Archive (`0xFEEDFACF`) with embedded `__TEXT,__metallib`
    if (is_macho_64(data, size)) {
        if (!parse_macho_binary_archive(data, size, zero_copy ? data : nullptr, zero_copy,
                                        &out_archive->entries, out_error)) {
            out_archive->backing_blob.reset();
            return false;
        }
        out_archive->rebuild_index();
        return true;
    }

    // Case 3: Apple Metal Library (`MTLB`) container
    if (!parse_mtlb_container(data, size, zero_copy ? data : nullptr, zero_copy,
                              &out_archive->entries, out_error,
                              &out_archive->library_type, &out_archive->install_name)) {
        if (out_archive->entries.empty() && out_error && out_error->empty()) {
            if (out_archive->library_type == 128u) {
                *out_error = "MTLB archive contains Apple-GPU-only binary (library_type=128, no AIR bitcode)";
            } else {
                *out_error = "MTLB archive contains no decodable AIR functions";
            }
        }
        out_archive->backing_blob.reset();
        return false;
    }
    out_archive->rebuild_index();
    return true;
}

} // namespace

bool MetallibReader::parse(const uint8_t* data,
                           size_t size,
                           MetallibArchive* out_archive,
                           std::string* out_error) {
    return parse_impl(data, size, /*zero_copy=*/false, out_archive, out_error);
}

bool MetallibReader::parse_zero_copy(const uint8_t* data,
                                     size_t size,
                                     MetallibArchive* out_archive,
                                     std::string* out_error) {
    return parse_impl(data, size, /*zero_copy=*/true, out_archive, out_error);
}

bool MetallibReader::parse_borrowed(const uint8_t* data,
                                    size_t size,
                                    std::shared_ptr<const void> owner,
                                    MetallibArchive* out_archive,
                                    std::string* out_error) {
    if (!owner) return parse_impl(data, size, /*zero_copy=*/true, out_archive, out_error);
    return parse_impl(data, size, /*zero_copy=*/true, out_archive, out_error, std::move(owner));
}

} // namespace snapmetal::compiler
