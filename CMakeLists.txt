cmake_minimum_required(VERSION 3.20)
project(snapmetal LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Default build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SNAPMETAL_WITH_IOKIT "Enable Darwin IOKit NativeAdreno KMD backend" OFF)
option(SNAPMETAL_BUILD_COMPILER "Build native LLVM-23 AIR->SnapIR->IR3 compiler" ON)

add_library(snapmetal_core STATIC
    src/a750_3d.cpp
    src/a750_context.cpp
    src/apple8_engines.cpp
    src/compiler/bitcode_air_reader.cpp
    src/compiler/dag_parser.cpp
    src/compiler/ir3_codegen.cpp
    src/compiler/metallib_reader.cpp
    src/compiler/snap_ir.cpp
    src/forensic_probe.cpp
    src/gmem_planner.cpp
    src/gpu_bvh8_builder.cpp
    src/ir3_isa.cpp
    src/kmd_houji.cpp
    src/m1_probe_runner.cpp
    src/pm4_encoder.cpp
    src/runtime.cpp
)

target_include_directories(snapmetal_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(UNIX AND NOT APPLE)
    find_package(Threads REQUIRED)
    target_link_libraries(snapmetal_core PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
endif()

target_compile_options(snapmetal_core PRIVATE
    -Wall
    -Wextra
    -Werror
    -Wpedantic
)

# ir3_codegen.cpp (>22k LOC) triggers quadratic optimization blowup in Apple Clang 21 at -O2/-O3;
# cap non-Debug builds at -O1 so Release builds finish quickly while keeping all other TUs at -O3.
set_source_files_properties(src/compiler/ir3_codegen.cpp PROPERTIES
    COMPILE_OPTIONS "$<$<NOT:$<CONFIG:Debug>>:-O1>"
)

if(SNAPMETAL_WITH_IOKIT)
    target_compile_definitions(snapmetal_core PUBLIC SNAPMETAL_WITH_IOKIT=1)
    if(NOT DEFINED SNAPMETAL_COMPILER_FINGERPRINT)
        file(GLOB _sm_fp_files CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/src/compiler/*.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/compiler/*.inc"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/ir3_isa.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/include/snapmetal/ir3_*.hpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/include/snapmetal/snap_ir.hpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/include/snapmetal/bitcode_air_reader.hpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/include/snapmetal/metallib_reader.hpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/include/snapmetal/dag_parser.hpp"
        )
        list(SORT _sm_fp_files)
        set(_sm_fp_acc "")
        foreach(_f IN LISTS _sm_fp_files)
            file(SHA256 "${_f}" _h)
            string(APPEND _sm_fp_acc "${_h}")
        endforeach()
        string(SHA256 _sm_fp_digest "${_sm_fp_acc}")
        string(SUBSTRING "${_sm_fp_digest}" 0 8 _sm_fp_hex)
        set(SNAPMETAL_COMPILER_FINGERPRINT "(0x${_sm_fp_hex}u | 1u)")
    endif()
    target_compile_definitions(snapmetal_core PUBLIC
        "SNAPMETAL_COMPILER_FINGERPRINT=${SNAPMETAL_COMPILER_FINGERPRINT}"
    )
endif()

add_executable(snapmetal-probe
    tools/snapmetal_probe.cpp
)
set_target_properties(snapmetal-probe PROPERTIES MACOSX_BUNDLE FALSE)
target_link_libraries(snapmetal-probe PRIVATE snapmetal_core)
target_compile_options(snapmetal-probe PRIVATE
    -Wall
    -Wextra
    -Werror
    -Wpedantic
)

enable_testing()

add_executable(snapmetal_m0_tests tests/test_snapmetal_m0.cpp)
target_link_libraries(snapmetal_m0_tests PRIVATE snapmetal_core)
target_compile_options(snapmetal_m0_tests PRIVATE -Wall -Wextra -Werror -Wpedantic)
add_test(NAME snapmetal_m0_tests COMMAND snapmetal_m0_tests)

add_executable(snapmetal_m1_tests tests/test_snapmetal_m1.cpp)
target_link_libraries(snapmetal_m1_tests PRIVATE snapmetal_core)
target_compile_options(snapmetal_m1_tests PRIVATE -Wall -Wextra -Werror -Wpedantic)
add_test(NAME snapmetal_m1_tests COMMAND snapmetal_m1_tests)

add_executable(snapmetal_m4_bitcode_tests tests/test_snapmetal_m4_bitcode.cpp)
target_link_libraries(snapmetal_m4_bitcode_tests PRIVATE snapmetal_core)
target_compile_options(snapmetal_m4_bitcode_tests PRIVATE -Wall -Wextra -Werror -Wpedantic)
target_compile_definitions(snapmetal_m4_bitcode_tests PRIVATE
    SNAPMETAL_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
add_test(NAME snapmetal_m4_bitcode_tests COMMAND snapmetal_m4_bitcode_tests)

add_executable(snapmetal_m5_runtime_tests tests/test_snapmetal_m5_runtime.cpp)
target_link_libraries(snapmetal_m5_runtime_tests PRIVATE snapmetal_core)
target_compile_options(snapmetal_m5_runtime_tests PRIVATE -Wall -Wextra -Werror -Wpedantic)
target_compile_definitions(snapmetal_m5_runtime_tests PRIVATE
    SNAPMETAL_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
add_test(NAME snapmetal_m5_runtime_tests COMMAND snapmetal_m5_runtime_tests)

add_executable(snapmetal_encode_bench tests/bench_encode_cpu.cpp)
target_link_libraries(snapmetal_encode_bench PRIVATE snapmetal_core)
target_compile_options(snapmetal_encode_bench PRIVATE -Wall -Wextra -Werror -Wpedantic)

add_executable(snapmetal_apple8_tests tests/test_snapmetal_apple8.cpp)
target_link_libraries(snapmetal_apple8_tests PRIVATE snapmetal_core)
target_compile_options(snapmetal_apple8_tests PRIVATE -Wall -Wextra -Werror -Wpedantic)
add_test(NAME snapmetal_apple8_tests COMMAND snapmetal_apple8_tests)

add_test(NAME snapmetal_probe_mock COMMAND snapmetal-probe --mock)

if(APPLE AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS" AND NOT SNAPMETAL_WITH_IOKIT)
    enable_language(OBJCXX)
    add_executable(snapmetal_bundle_host_tests
        src/ios/snapmetal_metal_bundle.mm
        tests/test_snapmetal_bundle_host.mm
    )
    target_include_directories(snapmetal_bundle_host_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/ios)
    target_compile_definitions(snapmetal_bundle_host_tests PRIVATE SNAPMETAL_HOST_HARNESS=1)
    target_compile_options(snapmetal_bundle_host_tests PRIVATE -fobjc-arc -Wall -Wextra -Wno-deprecated-declarations
        -Wno-protocol -Wno-objc-protocol-property-synthesis)
    target_link_libraries(snapmetal_bundle_host_tests PRIVATE snapmetal_core
        "-framework Foundation" "-framework CoreFoundation" "-framework Metal" "-framework IOSurface"
        "-framework MetalPerformanceShaders" "-framework CoreImage" "-framework CoreGraphics")
    add_test(NAME snapmetal_bundle_host_tests COMMAND snapmetal_bundle_host_tests)
endif()

if(SNAPMETAL_BUILD_COMPILER AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
    find_program(LLVM_CONFIG_EXECUTABLE
        NAMES llvm-config
        PATHS /opt/homebrew/opt/llvm/bin /usr/local/opt/llvm/bin
        NO_DEFAULT_PATH
    )
    if(NOT LLVM_CONFIG_EXECUTABLE)
        find_program(LLVM_CONFIG_EXECUTABLE NAMES llvm-config)
    endif()
    if(NOT LLVM_CONFIG_EXECUTABLE)
        message(FATAL_ERROR "SNAPMETAL_BUILD_COMPILER=ON requires llvm-config (LLVM 23).")
    endif()

    execute_process(
        COMMAND "${LLVM_CONFIG_EXECUTABLE}" --includedir
        OUTPUT_VARIABLE SNAPMETAL_LLVM_INCLUDEDIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE LLVM_INC_RES
    )
    execute_process(
        COMMAND "${LLVM_CONFIG_EXECUTABLE}" --libdir
        OUTPUT_VARIABLE SNAPMETAL_LLVM_LIBDIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE LLVM_LIB_RES
    )
    execute_process(
        COMMAND "${LLVM_CONFIG_EXECUTABLE}" --libs bitreader core irreader support asmparser bitwriter
        OUTPUT_VARIABLE SNAPMETAL_LLVM_LIBS_RAW
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE LLVM_LIBS_RES
    )
    if(NOT LLVM_INC_RES EQUAL 0 OR NOT LLVM_LIB_RES EQUAL 0 OR NOT LLVM_LIBS_RES EQUAL 0)
        message(FATAL_ERROR "Failed to query LLVM configuration from ${LLVM_CONFIG_EXECUTABLE}")
    endif()
    separate_arguments(SNAPMETAL_LLVM_LIBS NATIVE_COMMAND "${SNAPMETAL_LLVM_LIBS_RAW}")

    add_library(snapmetal_compiler STATIC
        src/compiler/air_frontend.cpp
    )
    target_include_directories(snapmetal_compiler SYSTEM PUBLIC
        ${SNAPMETAL_LLVM_INCLUDEDIR}
    )
    target_include_directories(snapmetal_compiler PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    )
    target_link_directories(snapmetal_compiler PUBLIC
        ${SNAPMETAL_LLVM_LIBDIR}
    )
    target_link_libraries(snapmetal_compiler PUBLIC
        snapmetal_core
        ${SNAPMETAL_LLVM_LIBS}
    )
    target_compile_options(snapmetal_compiler PRIVATE
        -Wall
        -Wextra
        -Werror
        -Wpedantic
    )

    add_executable(snapmetal-airc tools/snapmetal_airc.cpp)
    target_link_libraries(snapmetal-airc PRIVATE snapmetal_compiler)
    target_compile_options(snapmetal-airc PRIVATE -Wall -Wextra -Werror -Wpedantic)

    add_executable(snapmetal_m2_tests tests/test_snapmetal_m2.cpp)
    target_link_libraries(snapmetal_m2_tests PRIVATE snapmetal_compiler)
    target_compile_options(snapmetal_m2_tests PRIVATE -Wall -Wextra -Werror -Wpedantic)
    add_test(NAME snapmetal_m2_tests COMMAND snapmetal_m2_tests)

    add_executable(snapmetal_m3_3d_tests tests/test_snapmetal_m3_3d.cpp)
    target_link_libraries(snapmetal_m3_3d_tests PRIVATE snapmetal_compiler)
    target_compile_options(snapmetal_m3_3d_tests PRIVATE -Wall -Wextra -Werror -Wpedantic)
    add_test(NAME snapmetal_m3_3d_tests COMMAND snapmetal_m3_3d_tests)
endif()
