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

/// One `[[stage_in]]` / `[[attribute(n)]]` input of a vertex, post-tessellation vertex or
/// compute function, as declared in the function's `!air.vertex` / `!air.kernel` metadata.
struct StageInputInfo {
    std::string name;
    uint32_t attribute_index = 0u;
    uint32_t mtl_data_type = 0u; ///< Apple MTLDataType enum value; 0 when the AIR type name is unknown.
    bool active = true;          ///< false when the compiler tagged the input `air.arg_unused`.
    bool patch_data = false;               ///< `air.patch_input`
    bool patch_control_point_data = false; ///< `air.patch_control_point_input`
};

/// One flattened field of a shader's Argument Buffer struct (`[[buffer(n)]]`), extracted directly
/// from the function's AIR LLVM `StructType` so `-[MTLFunction newArgumentEncoderWithBufferIndex:]`
/// encodes pointers, textures, samplers, and inline scalars at the exact byte offsets the shader loads.
struct ArgBufferFieldInfo {
    uint32_t index = 0u;
    uint32_t array_length = 0u;   ///< 0 = non-array; >= 1 = array of N elements
    uint32_t mtl_data_type = 0u;  ///< Apple MTLDataType enum (60=Pointer, 58=Texture, 59=Sampler, scalars...)
    uint64_t byte_offset = 0u;
    uint32_t element_size = 0u;
    uint32_t element_stride = 0u;
    uint32_t alignment = 1u;
};

struct StitchGraphNodeSpec {
    bool is_input = false;
    uint32_t input_index = 0;
    std::string func_name;
    std::vector<uint32_t> arg_nodes;
    std::vector<uint32_t> control_deps;
    /// Kernel graphs (inputs are bound resources and built-ins, entered through the stitched-kernel
    /// wrapper whose arguments `input_index` names): a built-in passes as many lanes as the
    /// parameter it feeds has (thread positions are uint3 in the wrapper, uint2 in Core Image).
    bool trim_to_param = false;
    /// A buffer's address plus `byte_offset`; with `deref`, the value of the fed parameter's type
    /// stored there instead.
    bool buffer_address = false;
    bool deref = false;
    uint32_t byte_offset = 0;
    /// Leaves the kernel when node `cond_node`'s (bool) value is true.
    bool early_return = false;
    uint32_t cond_node = UINT32_MAX;
};

/// The stitched-kernel wrapper (`src/compiler/stitch_kernel.metal`): a kernel taking every resource
/// a kernel graph can name and passing them, in this order, to the graph linked in as
/// `kStitchKernelGraphRef`. A kernel graph's input node for bound resource `bindIndex` is the
/// wrapper argument `base + bindIndex`.
namespace stitch_kernel {
inline constexpr const char* kEntry = "__snap_stitch_kernel";
inline constexpr const char* kGraphRef = "__snap_stitch_graph";
inline constexpr uint32_t kBufferBase = 0u, kBufferCount = 8u;
inline constexpr uint32_t kTextureBase = 8u, kTextureCount = 16u; ///< texture 0 is written, 1..15 sampled
inline constexpr uint32_t kSamplerBase = 24u, kSamplerCount = 16u;
inline constexpr uint32_t kThreadgroupBase = 40u, kThreadgroupCount = 2u;
inline constexpr uint32_t kThreadPositionInGrid = 42u;
inline constexpr uint32_t kThreadPositionInThreadgroup = 43u;
/// The wrapper's AIR bitcode.
[[nodiscard]] const uint8_t* wrapper_air(size_t* out_size) noexcept;
} // namespace stitch_kernel

struct LinkedAirFunction {
    std::string ref_name;   ///< Visible ref/specialized/group name (e.g. "custom_fn", "custom_blend").
    std::string entry_name; ///< Actual AIR function symbol name (e.g. "clampToEdges_v1").
    const uint8_t* bitcode_data = nullptr;
    size_t bitcode_size = 0;
    uint32_t handle_id = 0u; ///< Deterministic handle ID matching VFT/IFT table entries.
    std::vector<FunctionConstantOverride> function_constants;
    bool is_stitched = false;
    std::vector<StitchGraphNodeSpec> stitch_nodes;
    uint32_t stitch_root = 0;
    std::vector<uint32_t> stitch_roots;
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
    /// Compute kernels only: keep private arrays that are indexed at run time, or too large for
    /// registers, in memory instead of registers and select chains, and give the code generator a
    /// place to spill to. The caller asks for it when the register form does not compile.
    PrivateMemory private_memory = PrivateMemory::Registers;
    /// Bytes per thread those arrays take; found by load_from_memory(), callers leave it 0.
    uint32_t private_frame_bytes = 0u;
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

    /// Lists the stage-in inputs of entry function `function_name` (MTLFunction.vertexAttributes /
    /// stageInputAttributes), sorted by attribute index. Returns true with an empty list for an
    /// entry function without stage-in inputs; false when the bitcode cannot be parsed or has no
    /// such entry function.
    static bool inspect_stage_inputs(const uint8_t* data,
                                     size_t size,
                                     const std::string& function_name,
                                     std::vector<StageInputInfo>* out_inputs,
                                     std::string* out_error = nullptr);

    /// Inspects the primary entry function name in a raw LLVM AIR bitcode module (used by
    /// GLESIR/GLIR shaders translated via libGLVMPlugin). Prefers the AIR stage metadata matching
    /// `preferred_stage`, then any AIR entry metadata, then the first defined non-ctor function.
    static bool inspect_entry_name(const uint8_t* data,
                                   size_t size,
                                   ShaderStage preferred_stage,
                                   std::string* out_name,
                                   std::string* out_error = nullptr);

    /// Extracts exact LLVM StructType field byte offsets & types for `[[buffer(buffer_index)]]`
    /// of entry function `function_name` so ArgumentEncoders never misalign mixed scalar+pointer
    /// argument buffers (fixes ZZZ/Unity 0x00000001_3f800000 Ptr64 reads).
    static bool inspect_argument_buffer_fields(const uint8_t* data,
                                               size_t size,
                                               const std::string& function_name,
                                               uint32_t buffer_index,
                                               std::vector<ArgBufferFieldInfo>* out_fields,
                                               uint64_t* out_struct_size = nullptr,
                                               uint64_t* out_struct_align = nullptr,
                                               std::string* out_error = nullptr);
};

} // namespace snapmetal::compiler
