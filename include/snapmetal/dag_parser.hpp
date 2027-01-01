#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "snapmetal/bitcode_air_reader.hpp"

namespace snapmetal::compiler {

struct ParsedDagFunction {
    std::string name;
    bool always_inline = false;
    std::vector<StitchGraphNodeSpec> nodes;
    uint32_t root = 0u;
};

/// Parses Apple Metal `DAGS { <name> { ... } ... }` text (used by MPSCore /
/// `-[MTLDevice newLibraryWithDAG:functions:error:]`) into stitched node graphs.
bool parse_mtl_dag_source(const std::string& source,
                          std::vector<ParsedDagFunction>* out_graphs,
                          std::string* out_error = nullptr);

} // namespace snapmetal::compiler
