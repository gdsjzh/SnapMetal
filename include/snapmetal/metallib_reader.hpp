#pragma once

#include "snapmetal/snap_ir.hpp"

#include <cstdint>
#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace snapmetal::compiler {

struct MetallibArchive;

struct MetallibEntry {
    std::string name;
    ShaderStage stage = ShaderStage::Compute;
    uint8_t raw_type = 0u; // MTLB TYPE byte: 0=Vert, 1=Frag, 2=Kernel, 3=Helper/Dyn, 4=Visible, 5=Stitchable, 6=Intersection, 7=Mesh, 8=Object
    std::vector<uint8_t> bitcode;
    size_t backing_offset = 0u; ///< Offset into `MetallibArchive::backing_blob` when parsed zero-copy.
    size_t backing_size = 0u;   ///< Byte length inside `MetallibArchive::backing_blob`.
    std::array<uint8_t, 32> hash{};
};

struct MetallibArchive {
    std::vector<MetallibEntry> entries;
    std::shared_ptr<const std::vector<uint8_t>> backing_blob;
    std::unordered_map<std::string, size_t> name_index;
    uint8_t library_type = 0u; ///< MTLB header byte 0x0A: 0=Executable, 1=CoreImage, 2=Dynamic, 3=SymbolCompanion
    std::string install_name;  ///< MTLB dynamic library installName (from trailing/header NAME/INSN tag)

    void rebuild_index() {
        name_index.clear();
        name_index.reserve(entries.size());
        for (size_t i = 0u; i < entries.size(); ++i) {
            if (!entries[i].name.empty()) {
                name_index.emplace(entries[i].name, i);
            }
        }
    }

    [[nodiscard]] const MetallibEntry* find(const std::string& name) const noexcept {
        if (!name_index.empty()) {
            const auto it = name_index.find(name);
            if (it != name_index.end() && it->second < entries.size()) {
                return &entries[it->second];
            }
            return nullptr;
        }
        for (const auto& e : entries) {
            if (e.name == name) return &e;
        }
        return nullptr;
    }

    [[nodiscard]] const uint8_t* entry_bitcode_data(const MetallibEntry& e) const noexcept {
        if (!e.bitcode.empty()) return e.bitcode.data();
        if (backing_blob && e.backing_size > 0u &&
            e.backing_offset + e.backing_size <= backing_blob->size()) {
            return backing_blob->data() + e.backing_offset;
        }
        return nullptr;
    }

    [[nodiscard]] size_t entry_bitcode_size(const MetallibEntry& e) const noexcept {
        if (!e.bitcode.empty()) return e.bitcode.size();
        if (backing_blob && e.backing_size > 0u &&
            e.backing_offset + e.backing_size <= backing_blob->size()) {
            return e.backing_size;
        }
        return 0u;
    }
};

/// Pure C++20 zero-dependency Apple `.metallib` (`MTLB`), Mach-O Binary Archive (`0xFEEDFACF`),
/// Darwin Bitcode Wrapper (`0x0B17C0DE`), and raw LLVM Bitcode (`BC\xc0\xde`) container parser
/// for iOS 27 on-device execution.
class MetallibReader {
public:
    static bool parse(const uint8_t* data,
                      size_t size,
                      MetallibArchive* out_archive,
                      std::string* out_error = nullptr);

    /// Zero-copy parser: copies the AIR slice ONCE into `out_archive->backing_blob` and records
    /// per-entry `(backing_offset, backing_size)` with zero per-function heap allocations/copies.
    static bool parse_zero_copy(const uint8_t* data,
                                size_t size,
                                MetallibArchive* out_archive,
                                std::string* out_error = nullptr);
};

} // namespace snapmetal::compiler
