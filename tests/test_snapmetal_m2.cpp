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
    std::printf("%s\n", compiled.disassembly().c_str());
    CHECK(compiled.stats.mem_ops == 2u);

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

        if (cat == Category::Cat2) {
            const uint8_t opc = static_cast<uint8_t>((w >> 53) & 0x3fu);
            const bool full = (w & (1ull << 52)) != 0;
            const bool dst_conv = (w & (1ull << 46)) != 0;
            const uint8_t dst = static_cast<uint8_t>((w >> 32) & 0xffu);
            const bool dst_half = ((dst >> 2) != 62u) && (full == dst_conv);
            auto check_msrc = [&](uint16_t bits) {
                if (((bits >> 11) & 0x7u) == 0u) {
                    check_read(static_cast<uint8_t>(bits & 0xffu), !full, 3u);
                }
            };
            if (opc != 0x39u) { // bary.f reads hardware IJ only
                check_msrc(static_cast<uint16_t>(w & 0xffffu));
                check_msrc(static_cast<uint16_t>((w >> 16) & 0xffffu));
            }
            last_write[reg_key(dst, dst_half)] = cycle;
            const uint32_t inline_nop = (((w >> 40) & 0x3ull) == 0ull)
                                            ? static_cast<uint32_t>(((w >> 43) & 1ull) |
                                                                    (((w >> 51) & 1ull) << 1u))
                                            : 0u;
            cycle += 1u + inline_nop;
        } else if (cat == Category::Cat3) {
            const uint8_t opc = static_cast<uint8_t>((w >> 55) & 0xfu);
            const bool full = (opc == 3 || opc == 4 || opc == 5 || opc == 7 || opc == 9 ||
                               opc == 11 || opc == 13);
            const bool dst_conv = (w & (1ull << 46)) != 0;
            const uint8_t dst = static_cast<uint8_t>((w >> 32) & 0xffu);
            const bool dst_half = ((dst >> 2) != 62u) && (full == dst_conv);
            check_read(static_cast<uint8_t>(w & 0xffu), !full, 3u);
            check_read(static_cast<uint8_t>((w >> 47) & 0xffu), !full, 3u);
            check_read(static_cast<uint8_t>((w >> 16) & 0xffu), !full, 3u);
            last_write[reg_key(dst, dst_half)] = cycle;
            const uint32_t inline_nop = (((w >> 40) & 0x3ull) == 0ull)
                                            ? static_cast<uint32_t>(((w >> 43) & 1ull) |
                                                                    (((w >> 15) & 1ull) << 1u))
                                            : 0u;
            cycle += 1u + inline_nop;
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
    CHECK(compiled.stats.fma_ops == 4u);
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
    // First verify static offset <= 1024B promotes to A750 preamble `ldc.k` + 1-cycle `cov.u32u16`,
    // then use offset 1280B (> 1024B UBO cutoff) to test `ldg.f16` non-ALU 5-cycle delay directly.
    const uint32_t addr_id = [&]() {
        Inst& pa = add_inst(Op::PtrAddImm, ValueType::Ptr64);
        pa.operands = {p_id};
        pa.offset_bytes = 1280;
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

    // 1. Verify ALU->ldg and cmps->br both wait >= 5 delay slots (rpt4 nop), never rpt1 nop.
    size_t ldg_pos = dis.find("ldg.f16");
    CHECK(ldg_pos != std::string::npos);
    if (ldg_pos != std::string::npos) {
        const size_t win_start = (ldg_pos > 40u) ? (ldg_pos - 40u) : 0u;
        const std::string pre_ldg = dis.substr(win_start, ldg_pos - win_start);
        CHECK(pre_ldg.find("(rpt4)nop") != std::string::npos);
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

    // 1. Verify emit_isam_2d sets bit 18 (IR3_INSTR_INV_1D=1 -> 2D isam, NOT isam.1d) and emit_isaml_2d sets OPC=0x01, bit18=0.
    const Insn isam_w = emit_isam_2d(make_half_reg(2u, 0u), make_full_reg(4u, 0u), 3u, 0u, DataType::F16, 0xfu);
    CHECK(decode_category(isam_w) == Category::Cat5);
    CHECK(((isam_w >> 54u) & 0x1fu) == 0x00u);
    CHECK(((isam_w >> 18u) & 1ull) == 1ull);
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

    if (g_failures == 0) {
        std::printf("PASS: all snapmetal M2 compiler tests succeeded.\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "FAILED: %d check(s) failed.\n", g_failures);
    return EXIT_FAILURE;
}
