#include "snapmetal/a750_context.hpp"
#include "snapmetal/air_frontend.hpp"
#include "snapmetal/ir3_codegen.hpp"
#include "snapmetal/kmd_houji.hpp"
#include "snapmetal/pm4_encoder.hpp"

#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/AsmParser/Parser.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

void test_native_fp16_liquid_glass_lowering() {
    // Models Apple Control Center / Liquid Glass half-precision math:
    // result = air.fast_exp2.f16(a * b + c)
    static constexpr const char* kAirLl = R"ll(
target triple = "air64-apple-ios26.0.0"

declare half @air.fast_exp2.f16(half)

define half @glass_sdf_lph(half %a, half %b, half %c) {
entry:
  %mul = fmul fast half %a, %b
  %add = fadd fast half %mul, %c
  %exp = call fast half @air.fast_exp2.f16(half %add)
  ret half %exp
}

!air.fragment = !{!0}
!0 = !{ptr @glass_sdf_lph}
)ll";

    snapmetal::compiler::SnapModule mod;
    std::string err;
    const bool ok = snapmetal::compiler::AirFrontend::load_from_memory(
        reinterpret_cast<const uint8_t*>(kAirLl), std::strlen(kAirLl), "glass_sdf.ll", &mod, &err);
    if (!ok) {
        std::fprintf(stderr, "AirFrontend failed: %s\n", err.c_str());
    }
    CHECK(ok);
    CHECK(mod.functions.size() == 1u);
    CHECK(mod.functions[0].stage == snapmetal::compiler::ShaderStage::Fragment);

    snapmetal::compiler::CompiledShader compiled;
    CHECK(snapmetal::compiler::Ir3Codegen::compile(mod.functions[0], &compiled, &err));
    CHECK(compiled.instrlen >= 1u);
    CHECK((compiled.code.size() % 16u) == 0u);
    CHECK(compiled.half_reg_footprint >= 1u);
    CHECK(compiled.stats.fma_ops == 1u);
    CHECK(compiled.stats.efu_ops == 1u);

    const std::string asm_text = compiled.disassembly();
    std::printf("%s\n", asm_text.c_str());
    CHECK(asm_text.find("mad.f16") != std::string::npos);
    CHECK(asm_text.find("exp2 ") != std::string::npos);
    CHECK(asm_text.find("hexp2") == std::string::npos);
    CHECK(asm_text.find("(ss)") != std::string::npos);
}

void test_air_compute_kernel_end_to_end_on_mock_kmd() {
    // Metal compute kernel: out[0] = (0x12340000 + 0x00005678), out[1] = out[0] xor 0xFFFFFFFF
    static constexpr const char* kComputeLl = R"ll(
target triple = "air64-apple-ios26.0.0"

define void @compute_write_pair(ptr addrspace(1) %out) {
entry:
  %v0 = add i32 305397760, 22136
  store i32 %v0, ptr addrspace(1) %out, align 4
  %p1 = getelementptr inbounds i32, ptr addrspace(1) %out, i64 1
  %v1 = xor i32 %v0, -1
  store i32 %v1, ptr addrspace(1) %p1, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @compute_write_pair}
)ll";

    snapmetal::compiler::SnapModule mod;
    std::string err;
    CHECK(snapmetal::compiler::AirFrontend::load_from_memory(
        reinterpret_cast<const uint8_t*>(kComputeLl), std::strlen(kComputeLl),
        "compute_pair.ll", &mod, &err));
    CHECK(mod.functions.size() == 1u);

    snapmetal::compiler::CompiledShader compiled;
    CHECK(snapmetal::compiler::Ir3Codegen::compile(mod.functions[0], &compiled, &err));
    const std::string disasm_pair = compiled.disassembly();
    std::printf("%s\n", disasm_pair.c_str());
    // Contiguous pair of i32 stores coalesces into a single vectorized `stg.u32 ..., 2`!
    CHECK(compiled.stats.mem_ops == 1u);
    CHECK(disasm_pair.find("stg.u32") != std::string::npos &&
          disasm_pair.find(", 2") != std::string::npos);

    // Execute the compiled IR3 binary directly through A750 PM4 + MockKmdTransport!
    snapmetal::kmd::MockKmdTransport kmd;
    snapmetal::kmd::AbiDeviceInfo info{};
    CHECK(kmd.get_device_info(&info));

    snapmetal::kmd::GpuVaAllocator va(info.va_start, info.va_size);
    const uint64_t bo_va = va.alloc(65536u, 4096u);
    snapmetal::kmd::AbiBoAllocReply bo{};
    snapmetal::kmd::AbiBoMapReply mapped{};
    CHECK(kmd.bo_alloc({65536u, 12u, 0u}, &bo));
    CHECK(kmd.bo_map({bo.handle, bo_va, 3u, 1u, 3u, 0u}, &mapped));

    void* ptr = nullptr;
    uint64_t bytes = 0;
    uint32_t token = 0;
    CHECK(kmd.bo_cpu_map(bo.handle, &ptr, &bytes, &token));
    std::memset(ptr, 0, 65536u);

    const uint64_t shader_va = bo_va + 0x2000u; // 128-byte aligned
    const uint64_t out_va = bo_va + 0x4000u;
    std::memcpy(static_cast<uint8_t*>(ptr) + 0x2000u, compiled.code.data(),
                compiled.code.size() * sizeof(snapmetal::ir3::Insn));

    const uint32_t needed_dw = std::max<uint32_t>(4u, compiled.const_dwords_needed);
    const uint32_t padded_dw = ((needed_dw + 15u) / 16u) * 16u;
    std::vector<uint32_t> consts(padded_dw, 0u);
    consts[0] = static_cast<uint32_t>(out_va & 0xffffffffull);
    consts[1] = static_cast<uint32_t>(out_va >> 32);
    if (!compiled.literal_consts.empty() &&
        compiled.literal_const_base_dword + compiled.literal_consts.size() <= consts.size()) {
        std::memcpy(consts.data() + compiled.literal_const_base_dword,
                    compiled.literal_consts.data(),
                    compiled.literal_consts.size() * sizeof(uint32_t));
    }

    snapmetal::Pm4Stream stream(static_cast<uint32_t*>(ptr), 2048u);
    snapmetal::a750::ComputeDispatchDesc desc{};
    desc.shader_iova = shader_va;
    desc.shader_instrlen = compiled.instrlen;
    desc.full_reg_footprint = compiled.full_reg_footprint;
    desc.half_reg_footprint = compiled.half_reg_footprint;
    desc.const_dwords = consts.data();
    desc.const_dword_count = static_cast<uint32_t>(consts.size());

    CHECK(snapmetal::a750::A750Context::emit_preamble(stream, info));
    CHECK(snapmetal::a750::A750Context::emit_compute_dispatch(stream, desc));

    snapmetal::kmd::AbiSubmit sub{};
    sub.buffer_count = 1u;
    sub.buffers[0] = {bo.handle, bo_va, stream.size_bytes()};
    snapmetal::kmd::AbiSubmitReply rep{};
    CHECK(kmd.submit(sub, &rep));
    CHECK(kmd.wait_fence({rep.fence, 0u}));

    const auto* out_words =
        reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(ptr) + 0x4000u);
    CHECK(out_words[0] == 0x12345678u);
    CHECK(out_words[1] == (0x12345678u ^ 0xffffffffu));

    CHECK(kmd.bo_cpu_unmap(bo.handle, token, ptr));
    CHECK(kmd.bo_free(bo.handle));
}

void test_metallib_bitcode_container_parsing() {
    // Build real LLVM 23 bitcode in memory and wrap inside an Apple MTLB container.
    static constexpr const char* kLl = R"ll(
define float @tone_curve(float %x, float %k) {
entry:
  %m = fmul fast float %x, %k
  %y = fadd fast float %m, 1.000000e+00
  ret float %y
}
)ll";

    llvm::LLVMContext ctx;
    llvm::SMDiagnostic diag;
    auto mod = llvm::parseAssemblyString(kLl, diag, ctx);
    CHECK(mod != nullptr);

    std::string bc_bytes;
    llvm::raw_string_ostream os(bc_bytes);
    llvm::WriteBitcodeToFile(*mod, os);
    os.flush();
    CHECK(bc_bytes.size() > 8u);

    // Minimal MTLB header (16 bytes) + embedded BC\xC0\xDE bitcode section
    std::vector<uint8_t> metallib = {'M', 'T', 'L', 'B', 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    metallib.insert(metallib.end(), bc_bytes.begin(), bc_bytes.end());

    snapmetal::compiler::SnapModule snap_mod;
    std::string err;
    CHECK(snapmetal::compiler::AirFrontend::load_from_memory(
        metallib.data(), metallib.size(), "shader.metallib", &snap_mod, &err));
    CHECK(snap_mod.functions.size() == 1u);
    CHECK(snap_mod.functions[0].name == "tone_curve");

    snapmetal::compiler::CompiledShader compiled;
    CHECK(snapmetal::compiler::Ir3Codegen::compile(snap_mod.functions[0], &compiled, &err));
    CHECK(compiled.stats.fma_ops == 1u);
    CHECK(compiled.disassembly().find("mad.f32") != std::string::npos);
}

void assert_valid_raw_delays(const std::vector<snapmetal::ir3::Insn>& code) {
    using namespace snapmetal::ir3;
    auto reg_key = [](uint8_t id, bool half) -> uint16_t {
        return static_cast<uint16_t>((half ? 0x100u : 0u) | id);
    };
    uint64_t cycle = 100u;
    std::unordered_map<uint16_t, uint64_t> last_write;

    for (const Insn w : code) {
        const Category cat = decode_category(w);
        if (cat == Category::Cat0) {
            const uint8_t opc = static_cast<uint8_t>((w >> 55) & 0xfu);
            if (opc == 0x0u) {
                const uint8_t rpt = static_cast<uint8_t>((w >> 40) & 0x7u);
                cycle += (rpt + 1u);
                continue;
            }
            if (opc == 0x6u) break; // end
            // Reset block-local write tracking after jump/branch
            if (opc == 0x1u || opc == 0x2u) {
                last_write.clear();
            }
            ++cycle;
            continue;
        }
        const bool sy = (w & (1ull << 60)) != 0;
        const bool ss = (w & (1ull << 44)) != 0;

        auto check_read = [&](uint8_t id, bool half, uint32_t need) {
            const uint16_t k = reg_key(id, half);
            auto it = last_write.find(k);
            if (it != last_write.end() && !sy && !ss) {
                CHECK((cycle - it->second) >= need);
            }
        };

        if (cat == Category::Cat1) {
            const uint8_t dst = static_cast<uint8_t>((w >> 32) & 0xffu);
            const uint8_t st = static_cast<uint8_t>((w >> 50) & 0x7u);
            const uint8_t dt = static_cast<uint8_t>((w >> 46) & 0x7u);
            const uint8_t form = static_cast<uint8_t>((w >> 53) & 0x3u);
            const uint32_t rpt = static_cast<uint32_t>((w >> 40) & 0x3u);
            const bool src_r = (rpt > 0u) && (((w >> 43) & 1ull) != 0ull);
            const bool src_half = (st == 0 || st == 2 || st == 4 || st == 6);
            const bool dst_half = (dt == 0 || dt == 2 || dt == 4 || dt == 6);
            for (uint32_t lane = 0u; lane <= rpt; ++lane) {
                if (form == 0u) {
                    check_read(static_cast<uint8_t>((w & 0xffu) + (src_r ? lane : 0u)), src_half, 3u);
                }
                last_write[reg_key(static_cast<uint8_t>(dst + lane), dst_half)] = cycle;
                ++cycle;
            }
        } else if (cat == Category::Cat2) {
            const uint8_t opc = static_cast<uint8_t>((w >> 53) & 0x3fu);
            const bool full = (w & (1ull << 52)) != 0;
            const bool dst_conv = (w & (1ull << 46)) != 0;
            const uint8_t dst = static_cast<uint8_t>((w >> 32) & 0xffu);
            const bool dst_half = ((dst >> 2) != 62u) && (full == dst_conv);
            const uint32_t rpt = static_cast<uint32_t>((w >> 40) & 0x3u);
            const bool src1_r = (rpt > 0u) && (((w >> 43) & 1ull) != 0ull);
            const bool src2_r = (rpt > 0u) && (((w >> 51) & 1ull) != 0ull);
            const uint16_t s1 = static_cast<uint16_t>(w & 0xffffu);
            const uint16_t s2 = static_cast<uint16_t>((w >> 16) & 0xffffu);
            for (uint32_t lane = 0u; lane <= rpt; ++lane) {
                if (opc != 0x39u) { // bary.f reads hardware IJ only
                    if (((s1 >> 11) & 0x7u) == 0u) {
                        check_read(static_cast<uint8_t>((s1 & 0xffu) + (src1_r ? lane : 0u)), !full, 3u);
                    }
                    if (((s2 >> 11) & 0x7u) == 0u) {
                        check_read(static_cast<uint8_t>((s2 & 0xffu) + (src2_r ? lane : 0u)), !full, 3u);
                    }
                }
                last_write[reg_key(static_cast<uint8_t>(dst + lane), dst_half)] = cycle;
                ++cycle;
            }
            const uint32_t inline_nop = (rpt == 0u)
                                            ? static_cast<uint32_t>(((w >> 43) & 1ull) |
                                                                    (((w >> 51) & 1ull) << 1u))
                                            : 0u;
            cycle += inline_nop;
        } else if (cat == Category::Cat3) {
            const uint8_t opc = static_cast<uint8_t>((w >> 55) & 0xfu);
            const bool full = (opc == 3 || opc == 4 || opc == 5 || opc == 7 || opc == 9 ||
                               opc == 11 || opc == 13);
            const bool dst_conv = (w & (1ull << 46)) != 0;
            const uint8_t dst = static_cast<uint8_t>((w >> 32) & 0xffu);
            const bool dst_half = ((dst >> 2) != 62u) && (full == dst_conv);
            const uint32_t rpt = static_cast<uint32_t>((w >> 40) & 0x3u);
            const bool src1_r = (rpt > 0u) && (((w >> 43) & 1ull) != 0ull);
            const bool src2_r = (rpt > 0u) && (((w >> 15) & 1ull) != 0ull);
            const bool src3_r = (rpt > 0u) && (((w >> 29) & 1ull) != 0ull);
            for (uint32_t lane = 0u; lane <= rpt; ++lane) {
                if ((w & (1ull << 12)) == 0ull) {
                    check_read(static_cast<uint8_t>((w & 0xffu) + (src1_r ? lane : 0u)), !full, 3u);
                }
                check_read(static_cast<uint8_t>(((w >> 47) & 0xffu) + (src2_r ? lane : 0u)), !full, 3u);
                if (((w >> 16) & (1ull << 12)) == 0ull) {
                    check_read(static_cast<uint8_t>(((w >> 16) & 0xffu) + (src3_r ? lane : 0u)), !full, 3u);
                }
                last_write[reg_key(static_cast<uint8_t>(dst + lane), dst_half)] = cycle;
                ++cycle;
            }
            const uint32_t inline_nop = (rpt == 0u)
                                            ? static_cast<uint32_t>(((w >> 43) & 1ull) |
                                                                    (((w >> 15) & 1ull) << 1u))
                                            : 0u;
            cycle += inline_nop;
        } else if (cat == Category::Cat4) {
            const bool full = (w & (1ull << 52)) != 0;
            const bool dst_conv = (w & (1ull << 46)) != 0;
            const uint8_t dst = static_cast<uint8_t>((w >> 32) & 0xffu);
            const bool dst_half = ((dst >> 2) != 62u) && (full == dst_conv);
            const uint16_t s1 = static_cast<uint16_t>(w & 0xffffu);
            if (((s1 >> 11) & 0x7u) == 0u) {
                check_read(static_cast<uint8_t>(s1 & 0xffu), !full, 6u);
            }
            last_write[reg_key(dst, dst_half)] = cycle;
            ++cycle;
        } else if (cat == Category::Cat5) {
            const bool src_full = (w & 1ull) != 0;
            const uint8_t src1 = static_cast<uint8_t>((w >> 1) & 0xffu);
            check_read(src1, !src_full, 6u);
            check_read(static_cast<uint8_t>(src1 + 1u), !src_full, 6u);
            ++cycle;
        } else {
            ++cycle;
        }
    }
}

void test_graphics_ir3_encodings_and_disasm() {
    using namespace snapmetal::ir3;
    const Insn bary = emit_bary_f(make_half_reg(1, 0), 2u, make_full_reg(0, 0), true);
    CHECK(disassemble(bary).find("bary.f (ei)hr1.x, 2, r0.x") != std::string::npos);

    const Insn flat = emit_flat_b(make_full_reg(2, 0), 4u, make_full_reg(0, 0), false);
    CHECK(disassemble(flat).find("flat.b r2.x, 4, r0.x") != std::string::npos);

    const Insn sam = emit_sam_2d(make_half_reg(2, 0), make_full_reg(1, 0), 3u, 1u, DataType::F16);
    CHECK(disassemble(sam).find("sam (f16)(xyzw)hr2.x, r1.x, s#1, t#3") != std::string::npos);

    const Insn isam = emit_isam_2d(make_full_reg(3, 0), make_full_reg(1, 0), 0u, 0u, DataType::F32);
    CHECK(disassemble(isam).find("isam (f32)(xyzw)r3.x, r1.x, s#0, t#0") != std::string::npos);

    const Insn kill = emit_kill(0u, false);
    CHECK(disassemble(kill) == "kill p0.x");

    const Insn br = emit_br(0u, 5, false);
    CHECK(disassemble(br) == "br p0.x, #5");

    const Insn jmp = emit_jump(-3);
    CHECK(disassemble(jmp) == "jump #-3");

    CHECK(disassemble(emit_chmask()) == "chmask");
    CHECK(disassemble(emit_chsh()) == "chsh");

    // Exact Mesa ir3 disasm.c golden bit-vector checks for A750 preamble instructions:
    CHECK(emit_shps(21) == 0x0382000000000015ull);
    CHECK(disassemble(emit_shps(6)) == "shps #6");
    CHECK(emit_getone(20) == 0x0282000000000014ull);
    CHECK(disassemble(emit_getone(5)) == "getone #5");
    CHECK(emit_mova1_imm(0u) == 0x204880f500000000ull);
    CHECK(disassemble(emit_mova1_imm(0u)) == "mova1 a1.x, 0");
    CHECK(emit_mova1_imm(0u, {}, true) == 0x204888f500000000ull);
    CHECK(disassemble(emit_mova1_imm(0u, {}, true)) == "mova1.u a1.x, 0");
    CHECK(emit_ldc_k(4u, 0u, 0u) == 0xc036000300c78000ull);
    CHECK(disassemble(emit_ldc_k(4u, 0u, 0u)) == "ldc.4.k.imm c[a1.x], 0, 0");
    CHECK(emit_shpe(SyncFlags{.ss = true}) == 0x0402100000000000ull);
    CHECK(emit_shpe(SyncFlags{.sy = true, .ss = true}) == 0x1402100000000000ull);
    CHECK(disassemble(emit_shpe(SyncFlags{.sy = true, .ss = true})) == "(sy)(ss)shpe");
}

void test_vertex_shader_lowering_and_reflection() {
    static constexpr const char* kVsLl = R"ll(
target triple = "air64-apple-ios26.0.0"

%vs_out = type { <4 x float>, <2 x float> }

define %vs_out @quad_vs(<4 x float> %in_pos, <2 x float> %in_uv, <4 x float> %in_scale) {
entry:
  %scaled_pos = fmul fast <4 x float> %in_pos, %in_scale
  %o0 = insertvalue %vs_out undef, <4 x float> %scaled_pos, 0
  %o1 = insertvalue %vs_out %o0, <2 x float> %in_uv, 1
  ret %vs_out %o1
}

!air.vertex = !{!0}
!0 = !{ptr @quad_vs}
)ll";

    snapmetal::compiler::SnapModule mod;
    std::string err;
    const bool loaded = snapmetal::compiler::AirFrontend::load_from_memory(
        reinterpret_cast<const uint8_t*>(kVsLl), std::strlen(kVsLl), "quad_vs.ll", &mod, &err);
    if (!loaded) std::fprintf(stderr, "VS AirFrontend failed: %s\n", err.c_str());
    CHECK(loaded);
    CHECK(mod.functions.size() == 1u);
    CHECK(mod.functions[0].stage == snapmetal::compiler::ShaderStage::Vertex);

    snapmetal::compiler::CompiledShader compiled;
    const bool ok = snapmetal::compiler::Ir3Codegen::compile(mod.functions[0], &compiled, &err);
    if (!ok) std::fprintf(stderr, "VS Ir3Codegen failed: %s\n", err.c_str());
    CHECK(ok);
    std::printf("%s\n", compiled.disassembly().c_str());
    CHECK(compiled.vfd_inputs.size() == 3u);
    CHECK(compiled.vpc_outputs.size() == 2u);
    CHECK(compiled.vpc_outputs[0].is_position);
    CHECK(compiled.vpc_outputs[0].compmask == 0xfu);
    CHECK(!compiled.vpc_outputs[1].is_position);
    CHECK(compiled.vpc_outputs[1].compmask == 0x3u);
    assert_valid_raw_delays(compiled.code);
}

void test_quartzcore_textured_fp16_fragment_shader() {
    static constexpr const char* kFsLl = R"ll(
target triple = "air64-apple-ios26.0.0"

%tex2d = type opaque
%sampler = type opaque

declare <4 x half> @air.sample_texture_2d.v4f16(ptr, ptr, <2 x float>)
declare <4 x half> @air.fma.v4f16(<4 x half>, <4 x half>, <4 x half>)

define <4 x half> @ui_layer_fs(ptr %tex0, ptr %samp0, <2 x float> %uv, <4 x half> %tint) {
entry:
  %sample = call <4 x half> @air.sample_texture_2d.v4f16(ptr %tex0, ptr %samp0, <2 x float> %uv)
  %premul = call <4 x half> @air.fma.v4f16(<4 x half> %sample, <4 x half> %tint, <4 x half> zeroinitializer)
  ret <4 x half> %premul
}

!air.fragment = !{!0}
!0 = !{ptr @ui_layer_fs}
)ll";

    snapmetal::compiler::SnapModule mod;
    std::string err;
    const bool loaded = snapmetal::compiler::AirFrontend::load_from_memory(
        reinterpret_cast<const uint8_t*>(kFsLl), std::strlen(kFsLl), "ui_layer_fs.ll", &mod, &err);
    if (!loaded) std::fprintf(stderr, "FS AirFrontend failed: %s\n", err.c_str());
    CHECK(loaded);

    snapmetal::compiler::CompiledShader compiled;
    const bool ok = snapmetal::compiler::Ir3Codegen::compile(mod.functions[0], &compiled, &err);
    if (!ok) std::fprintf(stderr, "FS Ir3Codegen failed: %s\n", err.c_str());
    CHECK(ok);
    const std::string dis = compiled.disassembly();
    std::printf("%s\n", dis.c_str());

    CHECK(compiled.uses_bary);
    CHECK(compiled.tex_count == 1u);
    CHECK(compiled.sampler_count == 1u);
    CHECK(compiled.stats.tex_ops == 1u);
    // opt_snapir_pass folds fma(sample, tint, 0.0) -> mul.f (4 FP16 ops); non-zero mad.f16 is
    // covered by test_native_fp16_liquid_glass_lowering.
    CHECK(compiled.stats.fp16_ops == 4u);
    CHECK(compiled.stats.cov_ops == 0u);
    CHECK(compiled.color_outputs.size() == 1u);
    CHECK(compiled.color_outputs[0].is_half);
    CHECK(dis.find("bary.f ") != std::string::npos);
    CHECK(dis.find("(ei)") != std::string::npos);
    CHECK(dis.find("sam (f16)(xyzw)") != std::string::npos);
    CHECK(dis.find("(sy)") != std::string::npos);
    assert_valid_raw_delays(compiled.code);
}

void test_rounded_rect_sdf_discard_and_branches() {
    static constexpr const char* kSdfLl = R"ll(
target triple = "air64-apple-ios26.0.0"

declare void @air.discard_fragment(i1)

define <4 x half> @rounded_mask_fs(half %sdf, half %edge, <4 x half> %fill) {
entry:
  %outside = fcmp fast ogt half %sdf, 0xH0000
  br i1 %outside, label %kill_blk, label %shade_blk

kill_blk:
  call void @air.discard_fragment(i1 true)
  br label %done

shade_blk:
  %inside = fcmp fast olt half %sdf, %edge
  %alpha = select i1 %inside, half 0xH3C00, half 0xH3800
  %scaled = fmul fast half %alpha, 0xH3C00
  br label %done

done:
  %out_a = phi half [ 0xH0000, %kill_blk ], [ %scaled, %shade_blk ]
  %res = insertelement <4 x half> %fill, half %out_a, i32 3
  ret <4 x half> %res
}

!air.fragment = !{!0}
!0 = !{ptr @rounded_mask_fs}
)ll";

    snapmetal::compiler::SnapModule mod;
    std::string err;
    const bool loaded = snapmetal::compiler::AirFrontend::load_from_memory(
        reinterpret_cast<const uint8_t*>(kSdfLl), std::strlen(kSdfLl), "sdf_fs.ll", &mod, &err);
    if (!loaded) std::fprintf(stderr, "SDF AirFrontend failed: %s\n", err.c_str());
    CHECK(loaded);

    snapmetal::compiler::CompiledShader compiled;
    const bool ok = snapmetal::compiler::Ir3Codegen::compile(mod.functions[0], &compiled, &err);
    if (!ok) std::fprintf(stderr, "SDF Ir3Codegen failed: %s\n", err.c_str());
    CHECK(ok);
    const std::string dis = compiled.disassembly();
    std::printf("%s\n", dis.c_str());

    CHECK(compiled.uses_kill);
    CHECK(compiled.stats.branch_ops >= 3u);
    // v30 fuses `fcmp fast ogt` + `CondBranch` into PC-monotonic `cmps.f.le p0.x` (INV1=0).
    CHECK(dis.find("cmps.f.gt") != std::string::npos ||
          dis.find("cmps.f.le p0.x") != std::string::npos);
    CHECK(dis.find("kill p0.x") != std::string::npos);
    CHECK(dis.find("sel.b16") != std::string::npos);
    CHECK(dis.find("sel.f16") == std::string::npos);
    CHECK(dis.find("chmask") == std::string::npos);
    CHECK(dis.find("chsh") == std::string::npos);
    CHECK(dis.find("br p0.x, #") != std::string::npos);
    CHECK(dis.find("br !p0.x") == std::string::npos);
    // Verify PC-monotonic `br p0.x` invariants without Cat0 `INV1 = 1`:
    //  - Every `br` jumps strictly forward (`brel > 0`) to a `(jp)` target with `INV1 == 0`.
    for (size_t i = 0; i < compiled.code.size(); ++i) {
        const uint64_t w = compiled.code[i];
        if (snapmetal::ir3::decode_category(w) == snapmetal::ir3::Category::Cat0 &&
            ((w >> 49u) & 1ull) == 0ull && (((w >> 55u) & 0xfu) == 1u)) {
            const bool inv1 = ((w >> 52u) & 1ull) != 0ull;
            const int32_t brel = static_cast<int32_t>(static_cast<uint32_t>(w & 0xffffffffull));
            const int br_tgt = static_cast<int>(i) + brel;
            CHECK(!inv1);
            CHECK(brel > 0);
            CHECK(br_tgt >= 0 && br_tgt < static_cast<int>(compiled.code.size()));
            CHECK(((compiled.code[static_cast<size_t>(br_tgt)] >> 59u) & 1ull) == 1ull);
        }
    }
    assert_valid_raw_delays(compiled.code);
}

void test_a750_non_alu_delays_tex_lanes_and_width_coercion() {
    using namespace snapmetal::compiler;
    SnapFunction fn{};
    fn.name = "a750_delay_and_tex_test";
    fn.stage = ShaderStage::Fragment;

    auto add_inst = [&](Op op, ValueType ty) -> Inst& {
        Inst ins{};
        ins.id = static_cast<uint32_t>(fn.insts.size() + 1u);
        ins.op = op;
        ins.type = ty;
        fn.insts.push_back(ins);
        return fn.insts.back();
    };

    // Ptr64 buffer param -> PtrAddImm -> LoadGlobal (known_valid_ptrs fast path)
    const uint32_t p_id = [&]() {
        Inst& p = add_inst(Op::Param, ValueType::Ptr64);
        p.param_index = 1u;
        return p.id;
    }();
    // First verify static offset <= 2048B promotes to A750 preamble `ldc.k` + 1-cycle `hc` const read,
    // then use offset 2304B (> 2048B UBO cutoff) to test `ldg.f16` non-ALU 5-cycle delay directly.
    const uint32_t addr_id = [&]() {
        Inst& pa = add_inst(Op::PtrAddImm, ValueType::Ptr64);
        pa.operands = {p_id};
        pa.offset_bytes = 2304;
        return pa.id;
    }();
    const uint32_t ld_id = [&]() {
        Inst& ld = add_inst(Op::LoadGlobal, ValueType::F16);
        ld.operands = {addr_id};
        return ld.id;
    }();
    const uint32_t zero_f16 = [&]() {
        Inst& c = add_inst(Op::ConstF16, ValueType::F16);
        c.imm_bits = 0u;
        return c.id;
    }();
    const uint32_t cmp_u32 = [&]() {
        Inst& cmp = add_inst(Op::FCmp, ValueType::U32);
        cmp.flag = true; // half compare -> U32 result
        cmp.comp = static_cast<uint8_t>(CmpPred::Ne);
        cmp.operands = {ld_id, zero_f16};
        return cmp.id;
    }();
    // Mixed-width Select: U32 cmp -> U16 result must coerce via cov.u32u16 (no raw rN as hrN).
    const uint32_t zero_u16 = [&]() {
        Inst& c = add_inst(Op::ConstU32, ValueType::U16);
        c.imm_bits = 0u;
        return c.id;
    }();
    const uint32_t sel_u16 = [&]() {
        Inst& s = add_inst(Op::Select, ValueType::U16);
        s.operands = {cmp_u32, cmp_u32, zero_u16};
        return s.id;
    }();
    // CondBranch -> Label 1 / Label 2 to verify 5-slot p0.x delay and (jp) join points.
    {
        Inst& cbr = add_inst(Op::CondBranch, ValueType::Void);
        cbr.operands = {sel_u16};
        cbr.param_index = 1u;
        cbr.aux_id = 2u;
    }
    {
        Inst& l1 = add_inst(Op::Label, ValueType::Void);
        l1.aux_id = 1u;
    }
    const uint32_t uv_u = [&]() {
        Inst& u = add_inst(Op::ConstF32, ValueType::F32);
        u.imm_bits = 0x3f000000u;
        return u.id;
    }();
    const uint32_t uv_v = [&]() {
        Inst& v = add_inst(Op::ConstF32, ValueType::F32);
        v.imm_bits = 0x3f000000u;
        return v.id;
    }();
    const uint32_t tx_id = [&]() {
        Inst& tx = add_inst(Op::TexSample2D, ValueType::F16);
        tx.slot = 3u;
        tx.aux_slot = 0u;
        tx.operands = {uv_u, uv_v};
        return tx.id;
    }();
    std::array<uint32_t, 4> defs{};
    for (uint8_t c = 0; c < 4u; ++c) {
        Inst& mv = add_inst(Op::Mov, ValueType::F16);
        mv.operands = {tx_id};
        defs[c] = mv.id;
    }
    for (auto& ins : fn.insts) {
        if (ins.id == tx_id) {
            ins.vector_defs = defs;
            break;
        }
    }
    for (uint8_t c = 0; c < 4u; ++c) {
        Inst& so = add_inst(Op::StageOutput, ValueType::F16);
        so.slot = 0u;
        so.comp = c;
        so.operands = {defs[c]};
    }
    {
        Inst& b = add_inst(Op::Branch, ValueType::Void);
        b.aux_id = 2u;
    }
    {
        Inst& l2 = add_inst(Op::Label, ValueType::Void);
        l2.aux_id = 2u;
    }
    add_inst(Op::Return, ValueType::Void);

    CompiledShader compiled;
    std::string err;
    const bool ok = Ir3Codegen::compile(fn, &compiled, &err);
    if (!ok) std::fprintf(stderr, "a750_delay_and_tex_test failed: %s\n", err.c_str());
    CHECK(ok);
    const std::string dis = compiled.disassembly();
    std::printf("%s\n", dis.c_str());

    // 1. Verify ALU->ldg and cmps->br both wait >= 5 delay slots (either pure `(rpt4)nop`
    //    or hoisted independent ALU instruction + `(rpt3)nop` = 6 total cycles!), never rpt1 nop.
    size_t ldg_pos = dis.find("ldg.f16");
    CHECK(ldg_pos != std::string::npos);
    if (ldg_pos != std::string::npos) {
        const size_t win_start = (ldg_pos > 90u) ? (ldg_pos - 90u) : 0u;
        const std::string pre_ldg = dis.substr(win_start, ldg_pos - win_start);
        const bool has_ldg_5_delay =
            (pre_ldg.find("(rpt4)nop") != std::string::npos) ||
            (pre_ldg.find("(rpt3)nop") != std::string::npos &&
             pre_ldg.find("mov.") != std::string::npos);
        CHECK(has_ldg_5_delay);
    }
    size_t br_pos = dis.find("br p0.x, #");
    CHECK(br_pos != std::string::npos);
    if (br_pos != std::string::npos) {
        const size_t win_start = (br_pos > 70u) ? (br_pos - 70u) : 0u;
        const std::string pre_br = dis.substr(win_start, br_pos - win_start);
        const bool has_5_delay =
            (pre_br.find("(rpt4)nop") != std::string::npos) ||
            (pre_br.find("(nop3)") != std::string::npos &&
             pre_br.find("(rpt1)nop") != std::string::npos);
        CHECK(has_5_delay);
    }
    // 2. Verify (jp) join-point flag is emitted on branch targets.
    CHECK(dis.find("(jp)") != std::string::npos);
    // 3. Verify sam RGBA lanes are NOT clobbered by mov.f16f16 hrN.y, hrN.x!
    CHECK(dis.find("sam (f16)(xyzw)") != std::string::npos);
    CHECK(dis.find("mov.f16f16 hr2.y, hr2.x") == std::string::npos);
    CHECK(dis.find("mov.f16f16 hr2.z, hr2.x") == std::string::npos);
    CHECK(dis.find("mov.f16f16 hr2.w, hr2.x") == std::string::npos);
    // 4. Verify mixed-width U32->U16 Select emits explicit cov.u32u16 conversion.
    CHECK(dis.find("cov.u32u16") != std::string::npos);
}

void test_pc_monotonic_cond_branch_cmps_eq_and_trailing_end() {
    using namespace snapmetal::compiler;
    // Construct a fragment shader with:
    //  - `CondBranch` where `f_pc > t_pc` (true block placed first, false block second):
    //    must flip `cmps.u.ne` -> `cmps.u.eq` and branch (`br p0.x`, INV1=0) to `f_pc`,
    //    jumping (`jump`) to `t_pc`.
    //  - Trailing `Op::Branch` as the last IR instruction (before `Label 3` at end):
    //    must still append Cat0 `end` even though the preceding instruction is Cat0 `jump`.
    SnapFunction fn{};
    fn.name = "pc_monotonic_no_inv1_test";
    fn.stage = ShaderStage::Fragment;

    uint32_t next_id = 1u;
    auto add = [&](Op op, ValueType ty) -> Inst& {
        Inst ins{};
        ins.id = next_id++;
        ins.op = op;
        ins.type = ty;
        fn.insts.push_back(ins);
        return fn.insts.back();
    };

    const uint32_t cond_id = [&]() {
        Inst& p = add(Op::Param, ValueType::U32);
        p.param_index = 0u;
        return p.id;
    }();
    {
        Inst& cb = add(Op::CondBranch, ValueType::Void);
        cb.operands = {cond_id};
        cb.param_index = 1u; // true_label -> lower PC
        cb.aux_id = 2u;      // false_label -> higher PC
    }
    {
        Inst& l1 = add(Op::Label, ValueType::Void);
        l1.aux_id = 1u;
    }
    const uint32_t c_true = [&]() {
        Inst& c = add(Op::ConstF16, ValueType::F16);
        c.imm_bits = 0x3c00u; // 1.0h
        return c.id;
    }();
    {
        Inst& out = add(Op::StageOutput, ValueType::F16);
        out.slot = 0u;
        out.comp = 0u;
        out.operands = {c_true};
    }
    {
        Inst& b = add(Op::Branch, ValueType::Void);
        b.aux_id = 3u;
    }
    {
        Inst& l2 = add(Op::Label, ValueType::Void);
        l2.aux_id = 2u;
    }
    const uint32_t c_false = [&]() {
        Inst& c = add(Op::ConstF16, ValueType::F16);
        c.imm_bits = 0x0000u; // 0.0h
        return c.id;
    }();
    {
        Inst& out = add(Op::StageOutput, ValueType::F16);
        out.slot = 0u;
        out.comp = 0u;
        out.operands = {c_false};
    }
    {
        Inst& b = add(Op::Branch, ValueType::Void);
        b.aux_id = 3u;
    }
    {
        Inst& l3 = add(Op::Label, ValueType::Void);
        l3.aux_id = 3u;
    }
    // Intentionally omit Op::Return so the last lowered instruction before patching is Cat0 `jump`.

    CompiledShader sh{};
    std::string err;
    CHECK(Ir3Codegen::compile(fn, &sh, &err));
    const std::string dis = sh.disassembly();
    CHECK(dis.find("cmps.u.eq p0.x") != std::string::npos);
    CHECK(dis.find("br p0.x, #") != std::string::npos);
    CHECK(dis.find("br !p0.x") == std::string::npos);
    CHECK(dis.find("end") != std::string::npos);

    // Verify the `br` branches strictly past its paired `jump` target (`br_tgt > jmp_tgt`),
    // and that the shader contains an actual Cat0 `end` instruction (not just trailing `jump`).
    bool saw_monotonic_pair = false;
    bool saw_end = false;
    for (size_t i = 0; i < sh.code.size(); ++i) {
        const uint64_t w = sh.code[i];
        if (snapmetal::ir3::decode_category(w) != snapmetal::ir3::Category::Cat0) continue;
        const bool opc_hi = ((w >> 49u) & 1ull) != 0ull;
        const uint32_t opc = static_cast<uint32_t>((w >> 55u) & 0xfu);
        if (!opc_hi && opc == 0x6u) saw_end = true;
        if (!opc_hi && opc == 0x1u) {
            CHECK(((w >> 52u) & 1ull) == 0ull); // INV1 == 0
            const int32_t brel = static_cast<int32_t>(static_cast<uint32_t>(w & 0xffffffffull));
            const int br_tgt = static_cast<int>(i) + brel;
            CHECK(brel > 0);
            if (i + 1u < sh.code.size()) {
                const uint64_t nw = sh.code[i + 1u];
                if (snapmetal::ir3::decode_category(nw) == snapmetal::ir3::Category::Cat0 &&
                    ((nw >> 49u) & 1ull) == 0ull && ((nw >> 55u) & 0xfu) == 0x2u) {
                    const int32_t jrel =
                        static_cast<int32_t>(static_cast<uint32_t>(nw & 0xffffffffull));
                    const int jmp_tgt = static_cast<int>(i + 1u) + jrel;
                    CHECK(br_tgt > jmp_tgt);
                    saw_monotonic_pair = true;
                }
            }
        }
    }
    CHECK(saw_monotonic_pair);
    CHECK(saw_end);
    assert_valid_raw_delays(sh.code);
}

void test_v16_ptr_neg_offset_sext_imul_and_nop_folding() {
    using namespace snapmetal::compiler;
    SnapFunction fn;
    fn.name = "v16_compiler_regression_fs";
    fn.stage = ShaderStage::Fragment;

    uint32_t next_id = 1u;
    auto add_inst = [&](Op op, ValueType ty) -> Inst& {
        Inst ins{};
        ins.id = next_id++;
        ins.op = op;
        ins.type = ty;
        fn.insts.push_back(ins);
        return fn.insts.back();
    };

    // Ptr64 Param + negative PtrAddImm(-8) -> must emit `sub.u ..., (8)` (never `add.u ..., (-8)`).
    Inst& p_buf = add_inst(Op::Param, ValueType::Ptr64);
    p_buf.param_index = 0u;
    const uint32_t p_buf_id = p_buf.id;

    Inst& p_neg = add_inst(Op::PtrAddImm, ValueType::Ptr64);
    p_neg.operands = {p_buf_id};
    p_neg.offset_bytes = -8;
    const uint32_t p_neg_id = p_neg.id;

    Inst& ld16 = add_inst(Op::LoadGlobal, ValueType::I16);
    ld16.operands = {p_neg_id};
    ld16.offset_bytes = 0;
    const uint32_t ld16_id = ld16.id;

    // Op::SExt I16 -> I32 -> must emit signed-to-signed `cov.s16s32` (never `cov.s16u32`).
    Inst& sext = add_inst(Op::SExt, ValueType::I32);
    sext.operands = {ld16_id};
    const uint32_t sext_id = sext.id;

    // Power-of-two Op::IMul (* 8) -> single-cycle `shl.b ..., (3)`.
    Inst& c8 = add_inst(Op::ConstU32, ValueType::I32);
    c8.imm_bits = 8u;
    const uint32_t c8_id = c8.id;

    Inst& mul_pow2 = add_inst(Op::IMul, ValueType::I32);
    mul_pow2.operands = {sext_id, c8_id};
    const uint32_t mul_pow2_id = mul_pow2.id;

    // General 32-bit Op::IMul (* 13) -> exact `mull.u` + `madsh.m16` (never 24-bit `mul.u24`).
    Inst& c13 = add_inst(Op::ConstU32, ValueType::I32);
    c13.imm_bits = 13u;
    const uint32_t c13_id = c13.id;

    Inst& mul_gen = add_inst(Op::IMul, ValueType::I32);
    mul_gen.operands = {mul_pow2_id, c13_id};
    const uint32_t mul_gen_id = mul_gen.id;

    // Cat2 imm11 folding (+ 5) + float flut folding (* 0.5 + 1.0) + half-Select FCmp narrowing.
    Inst& c5 = add_inst(Op::ConstU32, ValueType::I32);
    c5.imm_bits = 5u;
    const uint32_t c5_id = c5.id;

    Inst& add5 = add_inst(Op::IAdd, ValueType::I32);
    add5.operands = {mul_gen_id, c5_id};
    const uint32_t add5_id = add5.id;

    Inst& fval = add_inst(Op::SIToFP, ValueType::F16);
    fval.operands = {add5_id};
    const uint32_t fval_id = fval.id;

    Inst& h05 = add_inst(Op::ConstF16, ValueType::F16);
    h05.imm_bits = 0x3800u; // 0.5h
    const uint32_t h05_id = h05.id;

    Inst& h10 = add_inst(Op::ConstF16, ValueType::F16);
    h10.imm_bits = 0x3c00u; // 1.0h
    const uint32_t h10_id = h10.id;

    Inst& fmul = add_inst(Op::FMul, ValueType::F16);
    fmul.operands = {fval_id, h05_id};
    const uint32_t fmul_id = fmul.id;

    Inst& h0 = add_inst(Op::ConstF16, ValueType::F16);
    h0.imm_bits = 0x0000u; // 0.0h
    const uint32_t h0_id = h0.id;

    Inst& cmp = add_inst(Op::FCmp, ValueType::U32);
    cmp.flag = true; // half compare
    cmp.comp = static_cast<uint8_t>(snapmetal::ir3::Cond::Gt);
    cmp.operands = {fmul_id, h0_id};
    const uint32_t cmp_id = cmp.id;

    Inst& sel = add_inst(Op::Select, ValueType::F16);
    sel.operands = {cmp_id, fmul_id, h10_id};
    const uint32_t sel_id = sel.id;

    for (uint8_t c = 0u; c < 4u; ++c) {
        Inst& out = add_inst(Op::StageOutput, ValueType::F16);
        out.slot = 0u;
        out.comp = c;
        out.operands = {(c == 0u) ? sel_id : h10_id};
    }
    add_inst(Op::Return, ValueType::Void);

    CompiledShader sh{};
    std::string err;
    CHECK(Ir3Codegen::compile(fn, &sh, &err));
    const std::string dis = sh.disassembly();

    // 1. Negative PtrAddImm(-8) lowered to `sub.u ..., (8)`.
    CHECK(dis.find("sub.u ") != std::string::npos);
    CHECK(dis.find("(8)") != std::string::npos);
    CHECK(dis.find("(-8)") == std::string::npos);
    // 2. Op::SExt lowered to signed-to-signed `cov.s16s32`, never `cov.s16u32`.
    CHECK(dis.find("cov.s16s32") != std::string::npos);
    CHECK(dis.find("cov.s16u32") == std::string::npos);
    // 3. Op::IMul: pow2 -> `shl.b`, general 32-bit -> `mull.u` + `madsh.m16`, never `mul.u24`.
    CHECK(dis.find("shl.b ") != std::string::npos);
    CHECK(dis.find("mull.u ") != std::string::npos);
    CHECK(dis.find("madsh.m16 ") != std::string::npos);
    CHECK(dis.find("mul.u24") == std::string::npos);
    // 4. Cat2 imm11 `(5)` + flut `hflut(1)` + inline `(nop` folding + half-Select no `cov.u32u16`.
    CHECK(dis.find("(5)") != std::string::npos);
    CHECK(dis.find("hflut(1)") != std::string::npos);
    CHECK(dis.find("(nop") != std::string::npos);
    CHECK(dis.find("cov.u32u16") == std::string::npos);
    // 5. No Cat0 `nop` exceeds hardware max repeat=5.
    for (uint64_t w : sh.code) {
        if (snapmetal::ir3::decode_category(w) == snapmetal::ir3::Category::Cat0 &&
            ((w >> 49u) & 1ull) == 0ull && ((w >> 55u) & 0xfu) == 0u) {
            CHECK(((w >> 40u) & 0x7u) <= 5u);
        }
    }
    assert_valid_raw_delays(sh.code);
}

void test_v18_isaml_local_mem_bar_fence() {
    using namespace snapmetal::ir3;
    using namespace snapmetal::compiler;

    // 1. Verify emit_isam_2d leaves bit 18 = 0 (2D isam, NOT isam.1d) and emit_isaml_2d sets OPC=0x01, bit18=0.
    const Insn isam_w = emit_isam_2d(make_half_reg(2u, 0u), make_full_reg(4u, 0u), 3u, 0u, DataType::F16, 0xfu);
    CHECK(decode_category(isam_w) == Category::Cat5);
    CHECK(((isam_w >> 54u) & 0x1fu) == 0x00u);
    CHECK(((isam_w >> 18u) & 1ull) == 0ull);
    CHECK(disassemble(isam_w).find("isam (f16)(xyzw)hr2.x, r4.x, s#0, t#3") != std::string::npos);

    const Insn isaml_w = emit_isaml_2d(make_half_reg(2u, 0u), make_full_reg(4u, 0u),
                                       make_full_reg(6u, 0u), 3u, 0u, DataType::F16, 0xfu);
    CHECK(decode_category(isaml_w) == Category::Cat5);
    CHECK(((isaml_w >> 54u) & 0x1fu) == 0x01u);
    CHECK(((isaml_w >> 18u) & 1ull) == 0ull);
    CHECK(((isaml_w >> 9u) & 0xffu) == 24u); // r6.x = 6*4
    CHECK(disassemble(isaml_w).find("isaml (f16)(xyzw)hr2.x, r4.x, r6.x, s#0, t#3") != std::string::npos);

    // 2. Verify Cat6 ldl/stl/ldlw/stlw and Cat7 fence/bar ISA encodings & disassembly.
    const Insn ldl_w = emit_ldl_imm(make_full_reg(12u, 0u), make_full_reg(13u, 0u), 16, DataType::U32, 1u);
    const Insn stl_w = emit_stl_imm(make_full_reg(13u, 0u), 16, make_full_reg(12u, 0u), DataType::U32, 1u);
    const Insn ldlw_w = emit_ldlw_imm(make_full_reg(12u, 0u), make_full_reg(13u, 0u), 16, DataType::U32, 1u);
    const Insn stlw_w = emit_stlw_imm(make_full_reg(13u, 0u), 16, make_full_reg(12u, 0u), DataType::U32, 1u);
    const Insn fnc_w = emit_fence(false, false, true, true, SyncFlags{.sy = true, .ss = true});
    const Insn bar_w = emit_bar(true, false, false, false, SyncFlags{.sy = true, .ss = true});
    CHECK(((ldlw_w >> 54u) & 0x1fu) == 0x0au);
    CHECK(((stlw_w >> 54u) & 0x1fu) == 0x0bu);
    CHECK(disassemble(ldl_w).find("ldl.u32 r12.x, l[r13.x+16], 1") != std::string::npos);
    CHECK(disassemble(stl_w).find("stl.u32 l[r13.x+16], r12.x, 1") != std::string::npos);
    CHECK(disassemble(ldlw_w).find("ldlw.u32 r12.x, l[r13.x+16], 1") != std::string::npos);
    CHECK(disassemble(stlw_w).find("stlw.u32 l[r13.x+16], r12.x, 1") != std::string::npos);
    CHECK(disassemble(fnc_w).find("(sy)(ss)fence.r.w") != std::string::npos);
    CHECK(disassemble(bar_w).find("(sy)(ss)bar.g") != std::string::npos);

    // 3. Compile a synthetic compute reduction kernel using LocalIdX, WorkgroupIdX, LocalSizeX,
    //    StoreLocal, Barrier, LoadLocal, StoreGlobal.
    SnapFunction fn{};
    fn.name = "v18_lm_reduce_cs";
    fn.stage = ShaderStage::Compute;
    fn.bindings.push_back(BindingInfo{0u, BindingKind::Buffer, 0u, ValueType::Ptr64, "out"});
    uint32_t next_id = 1u;
    auto add = [&](Op op, ValueType ty) -> Inst& {
        Inst ins{};
        ins.id = next_id++;
        ins.op = op;
        ins.type = ty;
        fn.insts.push_back(ins);
        return fn.insts.back();
    };
    const uint32_t p_out = [&]() {
        Inst& p = add(Op::Param, ValueType::Ptr64);
        p.param_index = 0u;
        return p.id;
    }();
    const uint32_t lid = [&]() {
        Inst& sv = add(Op::SysValue, ValueType::U32);
        sv.sysval = SysValueKind::LocalIdX;
        return sv.id;
    }();
    const uint32_t wgid = [&]() {
        Inst& sv = add(Op::SysValue, ValueType::U32);
        sv.sysval = SysValueKind::WorkgroupIdX;
        return sv.id;
    }();
    const uint32_t lsz = [&]() {
        Inst& sv = add(Op::SysValue, ValueType::U32);
        sv.sysval = SysValueKind::LocalSizeX;
        return sv.id;
    }();
    const uint32_t c2 = [&]() {
        Inst& c = add(Op::ConstU32, ValueType::U32);
        c.imm_bits = 2u;
        return c.id;
    }();
    const uint32_t off = [&]() {
        Inst& s = add(Op::Shl, ValueType::U32);
        s.operands = {lid, c2};
        return s.id;
    }();
    const uint32_t val = [&]() {
        Inst& a = add(Op::IAdd, ValueType::U32);
        a.operands = {wgid, lsz};
        return a.id;
    }();
    {
        Inst& st = add(Op::StoreLocal, ValueType::Void);
        st.operands = {off, val};
        st.offset_bytes = 0;
    }
    {
        Inst& br = add(Op::Barrier, ValueType::Void);
        br.flag = true;
    }
    const uint32_t loaded = [&]() {
        Inst& ld = add(Op::LoadLocal, ValueType::U32);
        ld.operands = {off};
        ld.offset_bytes = 0;
        return ld.id;
    }();
    {
        Inst& sg = add(Op::StoreGlobal, ValueType::Void);
        sg.operands = {p_out, loaded};
        sg.offset_bytes = 0;
    }
    add(Op::Return, ValueType::Void);

    CompiledShader sh{};
    std::string err;
    CHECK(Ir3Codegen::compile(fn, &sh, &err));
    CHECK(sh.uses_local_mem);
    CHECK(sh.uses_barrier);
    CHECK(sh.uses_cs_local_id && sh.cs_local_id_reg_id == 0u);
    CHECK(sh.uses_cs_workgroup_id && sh.cs_workgroup_id_reg_id == 0xc0u);
    CHECK(sh.uses_cs_dispatch_consts);
    CHECK(sh.full_reg_footprint <= 48u); // r48.x shared GPR must NOT inflate per-fiber footprint!
    const std::string dis = sh.disassembly();
    CHECK(dis.find("stl.u32") != std::string::npos);
    CHECK(dis.find("bar.") != std::string::npos);
    CHECK(dis.find("ldl.u32") != std::string::npos);
    CHECK(dis.find("stg.u32") != std::string::npos);
    for (uint64_t w : sh.code) {
        if (decode_category(w) == Category::Cat7) {
            CHECK((w & (1ull << 59u)) == 0ull); // Never place (jp) on Cat7 fence/bar!
        }
    }
    assert_valid_raw_delays(sh.code);
}

void test_v1911_dead_stage_input_and_deep_dce_waw() {
    using namespace snapmetal::compiler;
    using namespace snapmetal::ir3;

    // 1. Dead fragment StageInputs before Op::Param (Ptr64) + LoadGlobal MUST be eliminated so
    //    no dead `bary.f (ei)r12.x` can WAW-race with the immediately following `mov r12.x, c0.x`
    //    and corrupt the 64-bit global buffer pointer.
    {
        SnapFunction fn{};
        fn.name = "dead_bary_param_ptr_fs";
        fn.stage = ShaderStage::Fragment;
        fn.bindings.push_back(BindingInfo{0u, BindingKind::Buffer, 0u, ValueType::Ptr64, "globals", false, 0ull});

        uint32_t next_id = 1u;
        auto add_inst = [&](Op op, ValueType ty) -> Inst& {
            fn.insts.emplace_back();
            Inst& ins = fn.insts.back();
            ins.id = next_id++;
            ins.op = op;
            ins.type = ty;
            return ins;
        };

        // 3 dead StageInputs (slots 0.x, 0.y, 2.x) + 2 live StageInputs (slots 1.x, 1.y).
        { auto& s = add_inst(Op::StageInput, ValueType::F32); s.slot = 0u; s.comp = 0u; }
        { auto& s = add_inst(Op::StageInput, ValueType::F32); s.slot = 0u; s.comp = 1u; }
        uint32_t live_u = 0u, live_v = 0u;
        { auto& s = add_inst(Op::StageInput, ValueType::F32); s.slot = 1u; s.comp = 0u; live_u = s.id; }
        { auto& s = add_inst(Op::StageInput, ValueType::F32); s.slot = 1u; s.comp = 1u; live_v = s.id; }
        { auto& s = add_inst(Op::StageInput, ValueType::F32); s.slot = 2u; s.comp = 0u; }

        uint32_t ptr_id = 0u;
        { auto& p = add_inst(Op::Param, ValueType::Ptr64); p.param_index = 0u; ptr_id = p.id; }
        uint32_t ld_id = 0u;
        {
            auto& ld = add_inst(Op::LoadGlobal, ValueType::F32);
            ld.operands = {ptr_id};
            ld.offset_bytes = 80;
            ld_id = ld.id;
        }
        uint32_t sum_id = 0u;
        {
            auto& a = add_inst(Op::FAdd, ValueType::F32);
            a.operands = {live_u, live_v};
            sum_id = a.id;
        }
        uint32_t mul_id = 0u;
        {
            auto& m = add_inst(Op::FMul, ValueType::F32);
            m.operands = {sum_id, ld_id};
            mul_id = m.id;
        }
        // Also attach a 24-deep dead ALU chain (exceeds old 16-iter forward DCE cap).
        uint32_t dead_cur = live_u;
        for (int k = 0; k < 24; ++k) {
            auto& d = add_inst(Op::FAdd, ValueType::F32);
            d.operands = {dead_cur, live_v};
            dead_cur = d.id;
        }
        for (uint8_t c = 0u; c < 4u; ++c) {
            auto& o = add_inst(Op::StageOutput, ValueType::F32);
            o.slot = 0u;
            o.comp = c;
            o.operands = {mul_id};
        }
        add_inst(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        CHECK(sh.uses_bary);
        CHECK(sh.vpc_inputs.size() == 1u);
        CHECK(sh.vpc_inputs[0].slot == 1u);
        CHECK(sh.vpc_inputs[0].compmask == 0x3u);

        uint32_t bary_cnt = 0u;
        uint32_t ei_cnt = 0u;
        int last_alu_wr[384];
        for (int& x : last_alu_wr) x = -100;
        int cyc = 100;
        for (uint64_t w : sh.code) {
            const Category cat = decode_category(w);
            if (cat == Category::Cat0) {
                const uint32_t opc = static_cast<uint32_t>((w >> 55u) & 0xfu);
                const bool hi = ((w >> 49u) & 1ull) != 0ull;
                if (!hi && opc == 0u) cyc += 1 + static_cast<int>((w >> 40u) & 7u);
                else cyc += 1;
                continue;
            }
            if (cat == Category::Cat2) {
                const uint8_t opc = static_cast<uint8_t>((w >> 53u) & 0x3fu);
                const bool fs = ((w >> 52u) & 1ull) != 0ull;
                const bool dc = ((w >> 46u) & 1ull) != 0ull;
                const bool half = (fs == dc);
                const uint8_t dst = static_cast<uint8_t>((w >> 32u) & 0xffu);
                if (opc == static_cast<uint8_t>(Cat2Op::BaryF)) {
                    ++bary_cnt;
                    if (((w >> 47u) & 1ull) != 0ull) ++ei_cnt;
                }
                if (dst < 192u) {
                    if (half) last_alu_wr[dst] = cyc;
                    else { last_alu_wr[dst * 2u] = cyc; last_alu_wr[dst * 2u + 1u] = cyc; }
                }
                const int nop_after = (((w >> 40u) & 3u) == 0u)
                                          ? static_cast<int>(((w >> 43u) & 1ull) | (((w >> 51u) & 1ull) << 1u))
                                          : 0;
                cyc += 1 + nop_after;
            } else if (cat == Category::Cat1) {
                const uint8_t dst = static_cast<uint8_t>((w >> 32u) & 0xffu);
                const bool half = ((((w >> 46u) & 7u) & 1u) == 0u);
                if (dst < 192u) {
                    if (half) {
                        CHECK(cyc - last_alu_wr[dst] >= 3);
                    } else {
                        CHECK(cyc - last_alu_wr[dst * 2u] >= 3);
                        CHECK(cyc - last_alu_wr[dst * 2u + 1u] >= 3);
                    }
                }
                ++cyc;
            } else {
                ++cyc;
            }
        }
        CHECK(bary_cnt == 2u);
        CHECK(ei_cnt == 1u);
        assert_valid_raw_delays(sh.code);
    }

    // 2. When ALL fragment StageInputs are dead, uses_bary and vpc_inputs must be cleared.
    {
        SnapFunction fn{};
        fn.name = "all_dead_bary_fs";
        fn.stage = ShaderStage::Fragment;
        Inst s0{}; s0.id = 1u; s0.op = Op::StageInput; s0.type = ValueType::F32; s0.slot = 0u; s0.comp = 0u;
        Inst c1{}; c1.id = 2u; c1.op = Op::ConstF32; c1.type = ValueType::F32; c1.imm_bits = 0x3f800000u;
        Inst o0{}; o0.id = 3u; o0.op = Op::StageOutput; o0.type = ValueType::F32; o0.slot = 0u; o0.comp = 0u; o0.operands = {2u};
        Inst rt{}; rt.id = 4u; rt.op = Op::Return; rt.type = ValueType::Void;
        fn.insts = {s0, c1, o0, rt};

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        CHECK(!sh.uses_bary);
        CHECK(sh.vpc_inputs.empty());
        CHECK(sh.disassembly().find("bary.f") == std::string::npos);
    }
}

void test_v51_ir3_vec_ldg_stg_preamble_and_licm() {
    using namespace snapmetal::compiler;
    // 1. Vectorized ldg.4 + stg.4 coalescing (4 contiguous f32 loads + 4 contiguous f32 stores -> 2 mem_ops!)
    {
        SnapFunction fn{};
        fn.name = "v51_vec4_copy";
        fn.stage = ShaderStage::Compute;
        BindingInfo b0{}; b0.slot = 0u; b0.kind = BindingKind::Buffer; b0.addr_space = 1u;
        BindingInfo b1{}; b1.slot = 1u; b1.kind = BindingKind::Buffer; b1.addr_space = 1u;
        fn.bindings = {b0, b1};
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{};
            ins.id = nid++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(std::move(ins));
            return fn.insts.back();
        };
        auto& p_src = add(Op::Param, ValueType::Ptr64); p_src.param_index = 0u;
        const uint32_t src_id = p_src.id;
        auto& p_dst = add(Op::Param, ValueType::Ptr64); p_dst.param_index = 1u;
        const uint32_t dst_id = p_dst.id;
        auto& gid = add(Op::SysValue, ValueType::U32); gid.sysval = SysValueKind::ThreadPosX;
        const uint32_t gid_id = gid.id;
        auto& c4 = add(Op::ConstU32, ValueType::U32); c4.imm_bits = 4u;
        const uint32_t c4_id = c4.id;
        auto& byte_off = add(Op::Shl, ValueType::U32); byte_off.operands = {gid_id, c4_id};
        const uint32_t off_id = byte_off.id;
        auto& sp = add(Op::PtrAdd, ValueType::Ptr64); sp.operands = {src_id, off_id};
        const uint32_t sp_id = sp.id;
        auto& dp = add(Op::PtrAdd, ValueType::Ptr64); dp.operands = {dst_id, off_id};
        const uint32_t dp_id = dp.id;
        uint32_t lds[4]{};
        for (int k = 0; k < 4; ++k) {
            auto& ld = add(Op::LoadGlobal, ValueType::F32);
            ld.operands = {sp_id};
            ld.offset_bytes = k * 4;
            lds[k] = ld.id;
        }
        for (int k = 0; k < 4; ++k) {
            auto& st = add(Op::StoreGlobal, ValueType::Void);
            st.operands = {dp_id, lds[k]};
            st.offset_bytes = k * 4;
        }
        (void)add(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        const std::string dis = sh.disassembly();
        CHECK(sh.stats.mem_ops == 2u);
        CHECK(dis.find("ldg.f32") != std::string::npos && dis.find(", 4") != std::string::npos);
        CHECK(dis.find("stg.u32") != std::string::npos);
    }

    // 2. Expanded shps/shpe EARLYPREAMBLE: uniform UBO scalar arithmetic hoisted into r50.x before shpe!
    {
        SnapFunction fn{};
        fn.name = "v51_expand_preamble";
        fn.stage = ShaderStage::Compute;
        BindingInfo b0{}; b0.slot = 0u; b0.kind = BindingKind::Buffer; b0.addr_space = 2u; // RO UBO
        BindingInfo b1{}; b1.slot = 1u; b1.kind = BindingKind::Buffer; b1.addr_space = 1u; // RW dst
        fn.bindings = {b0, b1};
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{};
            ins.id = nid++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(std::move(ins));
            return fn.insts.back();
        };
        auto& ubo = add(Op::Param, ValueType::Ptr64); ubo.param_index = 0u;
        const uint32_t ubo_id = ubo.id;
        auto& dst = add(Op::Param, ValueType::Ptr64); dst.param_index = 1u;
        const uint32_t dst_id = dst.id;
        auto& ld0 = add(Op::LoadGlobal, ValueType::F32); ld0.operands = {ubo_id}; ld0.offset_bytes = 0;
        const uint32_t c0 = ld0.id;
        auto& ld1 = add(Op::LoadGlobal, ValueType::F32); ld1.operands = {ubo_id}; ld1.offset_bytes = 4;
        const uint32_t c1 = ld1.id;
        auto& sum = add(Op::FAdd, ValueType::F32); sum.operands = {c0, c1};
        const uint32_t sum_id = sum.id;
        auto& gid = add(Op::SysValue, ValueType::U32); gid.sysval = SysValueKind::ThreadPosX;
        const uint32_t gid_id = gid.id;
        auto& fgid = add(Op::UIToFP, ValueType::F32); fgid.operands = {gid_id};
        const uint32_t fgid_id = fgid.id;
        auto& out_v = add(Op::FMul, ValueType::F32); out_v.operands = {fgid_id, sum_id};
        const uint32_t out_id = out_v.id;
        auto& st = add(Op::StoreGlobal, ValueType::Void); st.operands = {dst_id, out_id};
        (void)add(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        const std::string dis = sh.disassembly();
        const size_t pos_shps = dis.find("shps");
        const size_t pos_r50 = dis.find("r50.x");
        const size_t pos_shpe = dis.find("shpe");
        CHECK(sh.has_early_preamble);
        CHECK(pos_shps != std::string::npos && pos_shpe != std::string::npos && pos_shpe > pos_shps);
        // Raw r50..r53 shared-reg hoisting is opt-in (SNAPMETAL_EXPAND_PREAMBLE=1) for A750 safety.
        CHECK(pos_r50 == std::string::npos);
    }

    // 3. Cross-block LICM: pure loop-invariant IAdd hoisted before preheader Branch(H).
    {
        SnapFunction fn{};
        fn.name = "v51_licm";
        fn.stage = ShaderStage::Compute;
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{};
            ins.id = nid++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(std::move(ins));
            return fn.insts.back();
        };
        auto& a = add(Op::ConstU32, ValueType::U32); a.imm_bits = 7u;
        const uint32_t a_id = a.id;
        auto& b = add(Op::ConstU32, ValueType::U32); b.imm_bits = 13u;
        const uint32_t b_id = b.id;
        auto& br_h = add(Op::Branch, ValueType::Void); br_h.aux_id = 10u;
        (void)br_h;
        auto& lbl_h = add(Op::Label, ValueType::Void); lbl_h.aux_id = 10u;
        (void)lbl_h;
        auto& inv_add = add(Op::IAdd, ValueType::U32); inv_add.operands = {a_id, b_id};
        const uint32_t inv_id = inv_add.id;
        auto& tid = add(Op::SysValue, ValueType::U32); tid.sysval = SysValueKind::ThreadPosX;
        const uint32_t tid_id = tid.id;
        auto& cmp = add(Op::ICmp, ValueType::U32); cmp.operands = {tid_id, inv_id};
        cmp.comp = static_cast<uint8_t>(CmpPred::Lt); cmp.flag = true;
        const uint32_t cmp_id = cmp.id;
        auto& cbr = add(Op::CondBranch, ValueType::Void);
        cbr.operands = {cmp_id}; cbr.param_index = 10u; cbr.aux_id = 11u;
        (void)cbr;
        auto& lbl_e = add(Op::Label, ValueType::Void); lbl_e.aux_id = 11u;
        (void)lbl_e;
        (void)add(Op::Return, ValueType::Void);

        Ir3Codegen::licm_for_test(fn);
        size_t pos_inv = SIZE_MAX, pos_br = SIZE_MAX;
        for (size_t i = 0u; i < fn.insts.size(); ++i) {
            if (fn.insts[i].id == inv_id) pos_inv = i;
            if (fn.insts[i].op == Op::Branch && fn.insts[i].aux_id == 10u) pos_br = i;
        }
        CHECK(pos_inv != SIZE_MAX && pos_br != SIZE_MAX && pos_inv < pos_br);
    }
}

void test_v57_kill_latency_cse_loop_phi_and_stib_shared_reg() {
    using namespace snapmetal;
    using namespace snapmetal::compiler;

    auto insn_cycles = [](ir3::Insn w) noexcept -> uint32_t {
        const ir3::Category c = ir3::decode_category(w);
        if (c == ir3::Category::Cat0 && ((w >> 49u) & 1ull) == 0ull &&
            ((w >> 55u) & 0xfu) == 0x0u) {
            return 1u + static_cast<uint32_t>((w >> 40u) & 0x7u);
        }
        uint32_t inline_nop = 0u;
        if (c == ir3::Category::Cat2 && ((w >> 40u) & 0x3ull) == 0ull) {
            inline_nop = static_cast<uint32_t>(((w >> 43u) & 1ull) | (((w >> 51u) & 1ull) << 1u));
        } else if (c == ir3::Category::Cat3 && ((w >> 40u) & 0x3ull) == 0ull) {
            inline_nop = static_cast<uint32_t>(((w >> 43u) & 1ull) | (((w >> 15u) & 1ull) << 1u));
        }
        return 1u + inline_nop;
    };
    auto is_cmps_p0 = [](ir3::Insn w) noexcept -> bool {
        if (ir3::decode_category(w) != ir3::Category::Cat2) return false;
        const uint8_t dst_id = static_cast<uint8_t>((w >> 32u) & 0xffu);
        return dst_id >= 248u && dst_id <= 251u;
    };
    auto is_kill_insn = [](ir3::Insn w) noexcept -> bool {
        return ir3::decode_category(w) == ir3::Category::Cat0 &&
               ((w >> 49u) & 1ull) == 0ull && (((w >> 55u) & 0xfu) == 0x5u);
    };
    auto is_br_insn = [](ir3::Insn w) noexcept -> bool {
        return ir3::decode_category(w) == ir3::Category::Cat0 &&
               ((w >> 49u) & 1ull) == 0ull && (((w >> 55u) & 0xfu) == 0x1u);
    };

    // 1a. Fix 1B: schedule_ir3_basic_blocks preserves >= 6 cycles between `cmps p0.x` and `kill p0.x`
    //     even when `kill` is followed only by `nop; end` (no `br p0.x`).
    {
        const ir3::Reg r0x = ir3::make_full_reg(0u, 0u);
        const ir3::Reg p0x = ir3::make_p0_reg(0u);
        std::vector<ir3::Insn> code = {
            ir3::emit_shps(2),
            ir3::emit_shpe(),
            ir3::emit_mov_imm(r0x, ir3::DataType::U32, 1u),
            ir3::emit_nop(ir3::SyncFlags{.repeat = 1u}),
            ir3::emit_cat2(ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(r0x),
                           ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Ne),
            ir3::emit_nop(ir3::SyncFlags{.repeat = 4u}),
            ir3::emit_kill(0u, false),
            ir3::emit_nop(),
            ir3::emit_end(),
        };
        Ir3Codegen::schedule_basic_blocks_for_test(code);
        uint32_t cyc = 0u, cmps_cyc = UINT32_MAX, kill_cyc = UINT32_MAX;
        for (const ir3::Insn w : code) {
            if (is_cmps_p0(w)) cmps_cyc = cyc;
            if (is_kill_insn(w)) kill_cyc = cyc;
            cyc += insn_cycles(w);
        }
        CHECK(cmps_cyc != UINT32_MAX && kill_cyc != UINT32_MAX);
        CHECK(kill_cyc >= cmps_cyc + 6u);
    }

    // 1b. Fix 1B: `kill p0.x` does NOT prematurely stop forward scanning before a following
    //     `br p0.x` or ALU consumer reading a register written inside the span!
    {
        const ir3::Reg r0x = ir3::make_full_reg(0u, 0u);
        const ir3::Reg r1x = ir3::make_full_reg(1u, 0u);
        const ir3::Reg r2x = ir3::make_full_reg(2u, 0u);
        const ir3::Reg p0x = ir3::make_p0_reg(0u);
        std::vector<ir3::Insn> code = {
            ir3::emit_shps(2),
            ir3::emit_shpe(),
            ir3::emit_cat2(ir3::Cat2Op::CmpsU, p0x, ir3::MultiSrc::from_gpr(r0x),
                           ir3::MultiSrc::from_imm11(0), true, false, ir3::Cond::Ne),
            ir3::emit_mov_imm(r1x, ir3::DataType::U32, 42u),
            ir3::emit_nop(ir3::SyncFlags{.repeat = 3u}),
            ir3::emit_kill(0u, false),
            ir3::emit_br(0u, 2, false),
            ir3::emit_cat2(ir3::Cat2Op::AddU, r2x, ir3::MultiSrc::from_gpr(r1x),
                           ir3::MultiSrc::from_imm11(1), true, false),
            ir3::emit_end(),
        };
        Ir3Codegen::schedule_basic_blocks_for_test(code);
        uint32_t cyc = 0u, cmps_cyc = UINT32_MAX, kill_cyc = UINT32_MAX, br_cyc = UINT32_MAX;
        uint32_t r1_wr_cyc = UINT32_MAX, r1_rd_cyc = UINT32_MAX;
        for (const ir3::Insn w : code) {
            if (is_cmps_p0(w)) cmps_cyc = cyc;
            if (is_kill_insn(w)) kill_cyc = cyc;
            if (is_br_insn(w)) br_cyc = cyc;
            if (ir3::decode_category(w) == ir3::Category::Cat1 &&
                static_cast<uint8_t>((w >> 32u) & 0xffu) == r1x.encoded_id()) {
                r1_wr_cyc = cyc;
            }
            if (ir3::decode_category(w) == ir3::Category::Cat2 &&
                static_cast<uint8_t>((w >> 32u) & 0xffu) == r2x.encoded_id()) {
                r1_rd_cyc = cyc;
            }
            cyc += insn_cycles(w);
        }
        CHECK(cmps_cyc != UINT32_MAX && kill_cyc != UINT32_MAX && br_cyc != UINT32_MAX);
        CHECK(kill_cyc >= cmps_cyc + 6u);
        CHECK(br_cyc > kill_cyc);
        CHECK(r1_wr_cyc != UINT32_MAX && r1_rd_cyc != UINT32_MAX);
        CHECK(r1_rd_cyc >= r1_wr_cyc + 3u);
    }

    // 1c. Fix 1B: End-to-end compile of `__snapmetal_stencil_unres_fs`-like discard shader
    //     preserves >= 6 cycles between `cmps p0.x` and `kill p0.x`.
    {
        SnapFunction fs{};
        fs.name = "v57_stencil_unres_like_fs";
        fs.stage = ShaderStage::Fragment;
        fs.bindings.push_back(BindingInfo{0u, BindingKind::Buffer, 0u, ValueType::Ptr64, "mask"});
        fs.bindings.push_back(BindingInfo{1u, BindingKind::Texture2D, 0u, ValueType::Ptr64, ""});
        fs.bindings.push_back(BindingInfo{2u, BindingKind::Sampler, 0u, ValueType::Ptr64, ""});
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{}; ins.id = nid++; ins.op = op; ins.type = ty;
            fs.insts.push_back(std::move(ins));
            return fs.insts.back();
        };
        const uint32_t ptr_id = [&]() { auto& p = add(Op::Param, ValueType::Ptr64); p.param_index = 0u; return p.id; }();
        const uint32_t mask_v = [&]() { auto& l = add(Op::LoadGlobal, ValueType::U32); l.operands = {ptr_id}; return l.id; }();
        const uint32_t fx = [&]() { auto& s = add(Op::SysValue, ValueType::F32); s.sysval = SysValueKind::FragCoordX; return s.id; }();
        const uint32_t fy = [&]() { auto& s = add(Op::SysValue, ValueType::F32); s.sysval = SysValueKind::FragCoordY; return s.id; }();
        const uint32_t ix = [&]() { auto& c = add(Op::FPToUI, ValueType::U32); c.operands = {fx}; return c.id; }();
        const uint32_t iy = [&]() { auto& c = add(Op::FPToUI, ValueType::U32); c.operands = {fy}; return c.id; }();
        const uint32_t tx_id = [&]() {
            auto& tx = add(Op::TexFetch2D, ValueType::U32);
            tx.slot = 0u; tx.aux_slot = 0u; tx.operands = {ix, iy};
            return tx.id;
        }();
        std::array<uint32_t, 4> defs{};
        for (uint8_t c = 0u; c < 4u; ++c) {
            auto& m = add(Op::Mov, ValueType::U32); m.operands = {tx_id}; defs[c] = m.id;
        }
        for (auto& cand : fs.insts) {
            if (cand.id == tx_id) { cand.vector_defs = defs; break; }
        }
        const uint32_t c0 = [&]() { auto& c = add(Op::ConstU32, ValueType::U32); c.imm_bits = 0u; return c.id; }();
        const uint32_t mval = [&]() { auto& b = add(Op::BitAnd, ValueType::U32); b.operands = {defs[0], mask_v}; return b.id; }();
        const uint32_t isz = [&]() {
            auto& c = add(Op::ICmp, ValueType::U32);
            c.operands = {mval, c0}; c.comp = static_cast<uint8_t>(CmpPred::Eq); c.flag = true;
            return c.id;
        }();
        { auto& d = add(Op::Discard, ValueType::Void); d.operands = {isz}; }
        (void)add(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fs, &sh, &err));
        CHECK(sh.uses_kill);
        uint32_t cyc = 0u, last_cmps = UINT32_MAX;
        uint32_t kill_checks = 0u;
        for (const ir3::Insn w : sh.code) {
            if (is_cmps_p0(w)) last_cmps = cyc;
            if (is_kill_insn(w)) {
                CHECK(last_cmps != UINT32_MAX);
                CHECK(cyc >= last_cmps + 6u);
                ++kill_checks;
            }
            cyc += insn_cycles(w);
        }
        CHECK(kill_checks == 1u);
    }

    // 2a. Fix 1C: fold_ptr_add_imm_pass Dominator-Tree CSE must NOT fold a loop-varying
    //     IMul/PtrAdd in a single-block loop where the PHI is mutated AFTER the use in `ub`!
    {
        SnapFunction fn{};
        fn.name = "v57_cse_single_block_loop_phi";
        fn.stage = ShaderStage::Compute;
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{}; ins.id = nid++; ins.op = op; ins.type = ty;
            fn.insts.push_back(std::move(ins));
            return fn.insts.back();
        };
        const uint32_t base = [&]() { auto& p = add(Op::Param, ValueType::Ptr64); p.param_index = 0u; return p.id; }();
        // Ensure fold_ptr_add_imm_pass enters the Dominator-Tree CSE phase.
        const uint32_t base_off = [&]() { auto& p = add(Op::PtrAddImm, ValueType::Ptr64); p.operands = {base}; p.offset_bytes = 16; return p.id; }();
        const uint32_t c0 = [&]() { auto& c = add(Op::ConstU32, ValueType::U32); c.imm_bits = 0u; return c.id; }();
        const uint32_t c1 = [&]() { auto& c = add(Op::ConstU32, ValueType::U32); c.imm_bits = 1u; return c.id; }();
        const uint32_t c4 = [&]() { auto& c = add(Op::ConstU32, ValueType::U32); c.imm_bits = 4u; return c.id; }();
        const uint32_t c8 = [&]() { auto& c = add(Op::ConstU32, ValueType::U32); c.imm_bits = 8u; return c.id; }();
        const uint32_t phi = [&]() { auto& m = add(Op::Mov, ValueType::U32); m.operands = {c0}; return m.id; }();
        const uint32_t pre_mul = [&]() { auto& m = add(Op::IMul, ValueType::U32); m.operands = {phi, c4}; return m.id; }();
        const uint32_t pre_ptr = [&]() { auto& p = add(Op::PtrAdd, ValueType::Ptr64); p.operands = {base_off, pre_mul}; return p.id; }();
        (void)pre_ptr;
        { auto& b = add(Op::Branch, ValueType::Void); b.aux_id = 10u; }
        // Loop header+body (ub == header, self-loop ub -> ub):
        { auto& l = add(Op::Label, ValueType::Void); l.aux_id = 10u; }
        const uint32_t loop_mul = [&]() { auto& m = add(Op::IMul, ValueType::U32); m.operands = {phi, c4}; return m.id; }();
        const uint32_t loop_ptr = [&]() { auto& p = add(Op::PtrAdd, ValueType::Ptr64); p.operands = {base_off, loop_mul}; return p.id; }();
        const uint32_t ld = [&]() { auto& l = add(Op::LoadGlobal, ValueType::U32); l.operands = {loop_ptr}; return l.id; }();
        (void)ld;
        const uint32_t next_i = [&]() { auto& a = add(Op::IAdd, ValueType::U32); a.operands = {phi, c1}; return a.id; }();
        { auto& m = add(Op::Mov, ValueType::U32); m.operands = {next_i}; m.aux_id = phi; }
        const uint32_t cmp = [&]() {
            auto& c = add(Op::ICmp, ValueType::U32);
            c.operands = {phi, c8}; c.comp = static_cast<uint8_t>(CmpPred::Lt); c.flag = true;
            return c.id;
        }();
        { auto& cb = add(Op::CondBranch, ValueType::Void); cb.operands = {cmp}; cb.param_index = 10u; cb.aux_id = 11u; }
        { auto& l = add(Op::Label, ValueType::Void); l.aux_id = 11u; }
        (void)add(Op::Return, ValueType::Void);

        Ir3Codegen::fold_ptr_add_imm_for_test(fn);
        bool saw_loop_mul = false, saw_loop_ptr = false;
        for (const Inst& ins : fn.insts) {
            if (ins.id == loop_mul) { CHECK(ins.op == Op::IMul); saw_loop_mul = true; }
            if (ins.id == loop_ptr) { CHECK(ins.op == Op::PtrAdd); saw_loop_ptr = true; }
        }
        CHECK(saw_loop_mul && saw_loop_ptr);
    }

    // 2b. Fix 1C: fold_ptr_add_imm_pass must NOT fold a loop-varying IMul/PtrAdd in a
    //     multi-block loop where the PHI is mutated in a separate latch block (`db -> ub -> latch -> ub`)!
    {
        SnapFunction fn{};
        fn.name = "v57_cse_multi_block_loop_latch_phi";
        fn.stage = ShaderStage::Compute;
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{}; ins.id = nid++; ins.op = op; ins.type = ty;
            fn.insts.push_back(std::move(ins));
            return fn.insts.back();
        };
        const uint32_t base = [&]() { auto& p = add(Op::Param, ValueType::Ptr64); p.param_index = 0u; return p.id; }();
        const uint32_t base_off = [&]() { auto& p = add(Op::PtrAddImm, ValueType::Ptr64); p.operands = {base}; p.offset_bytes = 8; return p.id; }();
        const uint32_t c0 = [&]() { auto& c = add(Op::ConstU32, ValueType::U32); c.imm_bits = 0u; return c.id; }();
        const uint32_t c1 = [&]() { auto& c = add(Op::ConstU32, ValueType::U32); c.imm_bits = 1u; return c.id; }();
        const uint32_t c4 = [&]() { auto& c = add(Op::ConstU32, ValueType::U32); c.imm_bits = 4u; return c.id; }();
        const uint32_t c8 = [&]() { auto& c = add(Op::ConstU32, ValueType::U32); c.imm_bits = 8u; return c.id; }();
        const uint32_t phi = [&]() { auto& m = add(Op::Mov, ValueType::U32); m.operands = {c0}; return m.id; }();
        const uint32_t pre_mul = [&]() { auto& m = add(Op::IMul, ValueType::U32); m.operands = {phi, c4}; return m.id; }();
        const uint32_t pre_ptr = [&]() { auto& p = add(Op::PtrAdd, ValueType::Ptr64); p.operands = {base_off, pre_mul}; return p.id; }();
        (void)pre_ptr;
        { auto& b = add(Op::Branch, ValueType::Void); b.aux_id = 20u; }
        // Loop header (ub):
        { auto& l = add(Op::Label, ValueType::Void); l.aux_id = 20u; }
        const uint32_t loop_mul = [&]() { auto& m = add(Op::IMul, ValueType::U32); m.operands = {phi, c4}; return m.id; }();
        const uint32_t loop_ptr = [&]() { auto& p = add(Op::PtrAdd, ValueType::Ptr64); p.operands = {base_off, loop_mul}; return p.id; }();
        const uint32_t ld = [&]() { auto& l = add(Op::LoadGlobal, ValueType::U32); l.operands = {loop_ptr}; return l.id; }();
        (void)ld;
        { auto& b = add(Op::Branch, ValueType::Void); b.aux_id = 21u; }
        // Separate latch block: mutates phi and branches back to header 20!
        { auto& l = add(Op::Label, ValueType::Void); l.aux_id = 21u; }
        const uint32_t next_i = [&]() { auto& a = add(Op::IAdd, ValueType::U32); a.operands = {phi, c1}; return a.id; }();
        { auto& m = add(Op::Mov, ValueType::U32); m.operands = {next_i}; m.aux_id = phi; }
        const uint32_t cmp = [&]() {
            auto& c = add(Op::ICmp, ValueType::U32);
            c.operands = {phi, c8}; c.comp = static_cast<uint8_t>(CmpPred::Lt); c.flag = true;
            return c.id;
        }();
        { auto& cb = add(Op::CondBranch, ValueType::Void); cb.operands = {cmp}; cb.param_index = 20u; cb.aux_id = 22u; }
        { auto& l = add(Op::Label, ValueType::Void); l.aux_id = 22u; }
        (void)add(Op::Return, ValueType::Void);

        Ir3Codegen::fold_ptr_add_imm_for_test(fn);
        bool saw_loop_mul = false, saw_loop_ptr = false;
        for (const Inst& ins : fn.insts) {
            if (ins.id == loop_mul) { CHECK(ins.op == Op::IMul); saw_loop_mul = true; }
            if (ins.id == loop_ptr) { CHECK(ins.op == Op::PtrAdd); saw_loop_ptr = true; }
        }
        CHECK(saw_loop_mul && saw_loop_ptr);
    }

    // 2c. Positive control: acyclic `db -> ub` where `phi` is mutated only AFTER `use_i` in `ub`
    //     (with NO cycle returning to `ub`) STILL folds cleanly!
    {
        SnapFunction fn{};
        fn.name = "v57_cse_acyclic_post_mut_folds";
        fn.stage = ShaderStage::Compute;
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{}; ins.id = nid++; ins.op = op; ins.type = ty;
            fn.insts.push_back(std::move(ins));
            return fn.insts.back();
        };
        const uint32_t base = [&]() { auto& p = add(Op::Param, ValueType::Ptr64); p.param_index = 0u; return p.id; }();
        const uint32_t base_off = [&]() { auto& p = add(Op::PtrAddImm, ValueType::Ptr64); p.operands = {base}; p.offset_bytes = 8; return p.id; }();
        (void)base_off;
        const uint32_t c0 = [&]() { auto& c = add(Op::ConstU32, ValueType::U32); c.imm_bits = 0u; return c.id; }();
        const uint32_t c1 = [&]() { auto& c = add(Op::ConstU32, ValueType::U32); c.imm_bits = 1u; return c.id; }();
        const uint32_t c4 = [&]() { auto& c = add(Op::ConstU32, ValueType::U32); c.imm_bits = 4u; return c.id; }();
        const uint32_t phi = [&]() { auto& m = add(Op::Mov, ValueType::U32); m.operands = {c0}; return m.id; }();
        const uint32_t pre_mul = [&]() { auto& m = add(Op::IMul, ValueType::U32); m.operands = {phi, c4}; return m.id; }();
        { auto& b = add(Op::Branch, ValueType::Void); b.aux_id = 30u; }
        { auto& l = add(Op::Label, ValueType::Void); l.aux_id = 30u; }
        const uint32_t dup_mul = [&]() { auto& m = add(Op::IMul, ValueType::U32); m.operands = {phi, c4}; return m.id; }();
        { auto& m = add(Op::Mov, ValueType::U32); m.operands = {c1}; m.aux_id = phi; }
        (void)add(Op::Return, ValueType::Void);

        Ir3Codegen::fold_ptr_add_imm_for_test(fn);
        bool folded = false;
        for (const Inst& ins : fn.insts) {
            if (ins.id == dup_mul && ins.op == Op::Mov && ins.operands.size() == 1u &&
                ins.operands[0] == pre_mul) {
                folded = true;
            }
        }
        CHECK(folded);
    }

    // 3a. Fix 1D: ImageStore2D with r48.xy (`WorkgroupIdX`/`WorkgroupIdY`) copies coords to
    //     low GPRs (< r48 / encoded_id < 192) before `stib.b`.
    {
        SnapFunction fn{};
        fn.name = "v57_stib_wgid_r48";
        fn.stage = ShaderStage::Compute;
        fn.bindings.push_back(BindingInfo{0u, BindingKind::Texture2D, 0u, ValueType::Ptr64, "uav"});
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{}; ins.id = nid++; ins.op = op; ins.type = ty;
            fn.insts.push_back(std::move(ins));
            return fn.insts.back();
        };
        const uint32_t wx = [&]() { auto& s = add(Op::SysValue, ValueType::U32); s.sysval = SysValueKind::WorkgroupIdX; return s.id; }();
        const uint32_t wy = [&]() { auto& s = add(Op::SysValue, ValueType::U32); s.sysval = SysValueKind::WorkgroupIdY; return s.id; }();
        const uint32_t vf = [&]() { auto& c = add(Op::ConstF32, ValueType::F32); c.imm_bits = 0x3f800000u; return c.id; }();
        {
            auto& st = add(Op::ImageStore2D, ValueType::F32);
            st.slot = 0u;
            st.operands = {wx, wy, vf, vf, vf, vf};
        }
        (void)add(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        uint32_t stib_cnt = 0u;
        bool saw_mov_from_r48 = false;
        for (const ir3::Insn w : sh.code) {
            const ir3::Category cat = ir3::decode_category(w);
            if (cat == ir3::Category::Cat1 && ((w >> 53u) & 0x3u) == 0u) {
                const uint8_t src_id = static_cast<uint8_t>(w & 0xffu);
                const uint8_t dst_id = static_cast<uint8_t>((w >> 32u) & 0xffu);
                if (src_id >= 192u && src_id < 196u && dst_id < 192u) saw_mov_from_r48 = true;
            }
            if (cat == ir3::Category::Cat6 && ((w >> 52u) & 0x3u) == 2u &&
                ((w >> 20u) & 0x7u) == 0x6u && ((w >> 14u) & 0x3fu) == 0x1du) {
                const uint8_t val_reg = static_cast<uint8_t>((w >> 32u) & 0xffu);
                const uint8_t coord_reg = static_cast<uint8_t>((w >> 24u) & 0xffu);
                CHECK(val_reg < 192u);
                CHECK(coord_reg < 192u);
                ++stib_cnt;
            }
        }
        CHECK(saw_mov_from_r48);
        CHECK(stib_cnt == 1u);
    }

    // 3b. Fix 1D: ImageStore2D & ImageStoreEx with preamble-hoisted contiguous shared regs
    //     (`r50.x`, `r50.y`, num=50 >= 48) MUST copy coords and values to < r48 before `stib.b`!
    {
        const char* prev_ep = std::getenv("SNAPMETAL_EXPAND_PREAMBLE");
        std::string sv_ep = prev_ep ? prev_ep : "";
        setenv("SNAPMETAL_EXPAND_PREAMBLE", "1", 1);

        SnapFunction fn{};
        fn.name = "v57_stib_shared_r50_copy";
        fn.stage = ShaderStage::Compute;
        fn.bindings.push_back(BindingInfo{0u, BindingKind::Buffer, 0u, ValueType::Ptr64, "ubo"});
        fn.bindings.push_back(BindingInfo{1u, BindingKind::Texture2D, 0u, ValueType::Ptr64, "uav"});
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{}; ins.id = nid++; ins.op = op; ins.type = ty;
            fn.insts.push_back(std::move(ins));
            return fn.insts.back();
        };
        const uint32_t ubo = [&]() { auto& p = add(Op::Param, ValueType::Ptr64); p.param_index = 0u; return p.id; }();
        const uint32_t u0 = [&]() { auto& l = add(Op::LoadGlobal, ValueType::U32); l.operands = {ubo}; l.offset_bytes = 0; return l.id; }();
        const uint32_t u1 = [&]() { auto& l = add(Op::LoadGlobal, ValueType::U32); l.operands = {ubo}; l.offset_bytes = 4; return l.id; }();
        const uint32_t c1 = [&]() { auto& c = add(Op::ConstU32, ValueType::U32); c.imm_bits = 1u; return c.id; }();
        // Two consecutive uniform ALU ops -> hoisted into r50.x and r50.y (encoded_id 200, 201)!
        const uint32_t sx = [&]() { auto& a = add(Op::IAdd, ValueType::U32); a.operands = {u0, c1}; return a.id; }();
        const uint32_t sy = [&]() { auto& a = add(Op::IAdd, ValueType::U32); a.operands = {u1, c1}; return a.id; }();
        // ImageStore2D with shared-reg coords (r50.x, r50.y) AND shared-reg values (r50.x, r50.y)!
        {
            auto& st = add(Op::ImageStore2D, ValueType::U32);
            st.slot = 0u;
            st.operands = {sx, sy, sx, sy};
        }
        // ImageStoreEx with shared-reg values (r50.x, r50.y)!
        {
            auto& st = add(Op::ImageStoreEx, ValueType::U32);
            st.slot = 0u;
            st.subop = 2u;
            st.operands = {sx, sy, sx, sy};
        }
        (void)add(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        if (prev_ep) setenv("SNAPMETAL_EXPAND_PREAMBLE", sv_ep.c_str(), 1);
        else unsetenv("SNAPMETAL_EXPAND_PREAMBLE");

        CHECK(sh.has_early_preamble);
        CHECK(sh.disassembly().find("r50.x") != std::string::npos);
        CHECK(sh.disassembly().find("r50.y") != std::string::npos);
        uint32_t stib_cnt = 0u;
        for (const ir3::Insn w : sh.code) {
            if (ir3::decode_category(w) == ir3::Category::Cat6 && ((w >> 52u) & 0x3u) == 2u &&
                ((w >> 20u) & 0x7u) == 0x6u && ((w >> 14u) & 0x3fu) == 0x1du) {
                const uint8_t val_reg = static_cast<uint8_t>((w >> 32u) & 0xffu);
                const uint8_t coord_reg = static_cast<uint8_t>((w >> 24u) & 0xffu);
                CHECK(val_reg < 192u);
                CHECK(coord_reg < 192u);
                ++stib_cnt;
            }
        }
        CHECK(stib_cnt == 2u);
    }
}

} // namespace

int main() {
    auto run = [](const char* name, void (*fn)()) {
        std::printf("=== RUN %s ===\n", name);
        std::fflush(stdout);
        fn();
        std::fflush(stdout);
    };
    run("test_native_fp16_liquid_glass_lowering", test_native_fp16_liquid_glass_lowering);
    run("test_air_compute_kernel_end_to_end_on_mock_kmd",
        test_air_compute_kernel_end_to_end_on_mock_kmd);
    run("test_metallib_bitcode_container_parsing", test_metallib_bitcode_container_parsing);
    run("test_graphics_ir3_encodings_and_disasm", test_graphics_ir3_encodings_and_disasm);
    run("test_vertex_shader_lowering_and_reflection", test_vertex_shader_lowering_and_reflection);
    run("test_quartzcore_textured_fp16_fragment_shader",
        test_quartzcore_textured_fp16_fragment_shader);
    run("test_rounded_rect_sdf_discard_and_branches", test_rounded_rect_sdf_discard_and_branches);
    run("test_a750_non_alu_delays_tex_lanes_and_width_coercion",
        test_a750_non_alu_delays_tex_lanes_and_width_coercion);
    run("test_pc_monotonic_cond_branch_cmps_eq_and_trailing_end",
        test_pc_monotonic_cond_branch_cmps_eq_and_trailing_end);
    run("test_v16_ptr_neg_offset_sext_imul_and_nop_folding",
        test_v16_ptr_neg_offset_sext_imul_and_nop_folding);
    run("test_v18_isaml_local_mem_bar_fence", test_v18_isaml_local_mem_bar_fence);
    run("test_v1911_dead_stage_input_and_deep_dce_waw", test_v1911_dead_stage_input_and_deep_dce_waw);
    run("test_v51_ir3_vec_ldg_stg_preamble_and_licm", test_v51_ir3_vec_ldg_stg_preamble_and_licm);
    run("test_v57_kill_latency_cse_loop_phi_and_stib_shared_reg",
        test_v57_kill_latency_cse_loop_phi_and_stib_shared_reg);

    if (g_failures == 0) {
        std::printf("PASS: all snapmetal M2 compiler tests succeeded.\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "FAILED: %d check(s) failed.\n", g_failures);
    return EXIT_FAILURE;
}
