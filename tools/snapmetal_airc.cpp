#include "snapmetal/air_frontend.hpp"
#include "snapmetal/ir3_codegen.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: snapmetal-airc [--dump-ir] <shader.air|shader.ll|lib.metallib>\n");
        return EXIT_FAILURE;
    }

    bool dump_ir = false;
    const char* input_path = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-ir") == 0) {
            dump_ir = true;
        } else {
            input_path = argv[i];
        }
    }
    if (!input_path) {
        std::fprintf(stderr, "snapmetal-airc: missing input file.\n");
        return EXIT_FAILURE;
    }

    snapmetal::compiler::SnapModule mod;
    std::string err;
    if (!snapmetal::compiler::AirFrontend::load_from_file(input_path, &mod, &err)) {
        std::fprintf(stderr, "snapmetal-airc: frontend error: %s\n", err.c_str());
        return EXIT_FAILURE;
    }

    for (const auto& fn : mod.functions) {
        if (dump_ir) {
            std::printf("=== SnapIR: %s ===\n%s\n", fn.name.c_str(), fn.dump().c_str());
        }
        snapmetal::compiler::CompiledShader compiled;
        if (!snapmetal::compiler::Ir3Codegen::compile(fn, &compiled, &err)) {
            std::fprintf(stderr, "snapmetal-airc: codegen error in %s: %s\n",
                         fn.name.c_str(), err.c_str());
            return EXIT_FAILURE;
        }
        std::printf("%s\n", compiled.disassembly().c_str());
    }
    return EXIT_SUCCESS;
}
