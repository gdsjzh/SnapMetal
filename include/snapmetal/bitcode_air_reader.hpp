#pragma once

#include "snapmetal/snap_ir.hpp"

#include <cstdint>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

namespace snapmetal::compiler {

struct FunctionConstantOverride {
    bool by_index = true;
    uint32_t index = 0;
    std::string name;
    std::vector<uint8_t> bytes;
};

struct FunctionConstantInfo {
    std::string name;
    uint32_t index = 0u;
    uint32_t mtl_data_type = 0u; // Exact Apple MTLDataType enum value (e.g. Bool=53, UInt=33, Float=3)
    bool required = false;
};

struct StitchGraphNodeSpec {
    bool is_input = false;
    uint32_t input_index = 0;
    std::string func_name;
    std::vector<uint32_t> arg_nodes;
};

struct LinkedAirFunction {
    std::string ref_name;   ///< Visible ref/specialized/group name (e.g. "custom_fn", "custom_blend").
    std::string entry_name; ///< Actual AIR function symbol name (e.g. "clampToEdges_v1").
    const uint8_t* bitcode_data = nullptr;
    size_t bitcode_size = 0;
    std::vector<FunctionConstantOverride> function_constants;
    bool is_stitched = false;
    std::vector<StitchGraphNodeSpec> stitch_nodes;
    uint32_t stitch_root = 0;
    std::vector<LinkedAirFunction> stitch_blocks;
};

struct BitcodeAirOptions {
    std::string target_function; ///< Optional: only lower named entry function if non-empty.
    std::vector<FunctionConstantOverride> function_constants;
    /// Optional varying remap table (e.g. VS `generated(...)` output name -> slot index).
    std::unordered_map<std::string, uint32_t> varying_name_to_slot;
    /// Optional linked visible / stitched functions (from MTLLinkedFunctions / MTLStitchedLibraryDescriptor).
    std::vector<LinkedAirFunction> linked_functions;
    /// Whether to inline module-local helper functions (disabled in r39 baseline).
    bool enable_helper_inline = true;
};

struct AirModuleReflection {
    std::unordered_map<std::string, std::vector<std::string>> stage_varying_names;
};

/// Pure C++20 zero-LLVM-dependency Apple AIR Bitcode (`BC\xc0\xde` & `0x0B17C0DE`) reader
/// that lowers directly to `SnapModule` for on-device iOS 27 Adreno 750 compilation.
class BitcodeAirReader {
public:
    static bool load_from_memory(const uint8_t* data,
                                 size_t size,
                                 const BitcodeAirOptions& opts,
                                 SnapModule* out_module,
                                 AirModuleReflection* out_reflection = nullptr,
                                 std::string* out_error = nullptr);

    /// Extracts Apple Metal `MTLFunctionConstant` reflection entries from `!air.function_constants`
    /// metadata and `.MTL_FC_INIT_<idx>_` globals (uses the same parsed AIR module LRU cache).
    static bool inspect_function_constants(const uint8_t* data,
                                           size_t size,
                                           std::vector<FunctionConstantInfo>* out_constants,
                                           std::string* out_error = nullptr);
};

} // namespace snapmetal::compiler
