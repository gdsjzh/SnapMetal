#pragma once

#include "snapmetal/snap_ir.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace snapmetal::compiler {

/// Loads Apple Metal AIR (`.air` / `.bc`), LLVM IR text (`.ll`), or `.metallib` containers
/// directly into `SnapModule` using LLVM 23 Bitcode/IR readers, preserving native FP16 (`half`).
class AirFrontend {
public:
    static bool load_from_memory(const uint8_t* data,
                                 size_t size,
                                 const std::string& label,
                                 SnapModule* out_module,
                                 std::string* out_error = nullptr);

    static bool load_from_file(const std::string& path,
                               SnapModule* out_module,
                               std::string* out_error = nullptr);
};

} // namespace snapmetal::compiler
