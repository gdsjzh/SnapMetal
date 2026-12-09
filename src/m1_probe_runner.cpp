#include "snapmetal/m1_probe_runner.hpp"

#include "snapmetal/a750_context.hpp"
#include "snapmetal/a750_hw.hpp"
#include "snapmetal/ir3_isa.hpp"
#include "snapmetal/pm4_encoder.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

namespace snapmetal {

namespace {

constexpr uint64_t kProbeBoBytes = 64u * 1024u;
constexpr uint64_t kIbMaxDwords = 2048u; // +0x0000..+0x2000
constexpr uint64_t kLoopbackOffset = 0x2000u;
constexpr uint64_t kComputeShaderOffset = 0x2100u; // 128-byte aligned
constexpr uint64_t kComputeOutOffset = 0x2200u;
constexpr uint64_t kAluShaderOffset = 0x2300u;     // 128-byte aligned
constexpr uint64_t kAluOutOffset = 0x2400u;
constexpr uint64_t kBlitSurfaceOffset = 0x4000u; // 64-byte aligned

constexpr uint32_t kBlitW = 64u;
constexpr uint32_t kBlitH = 64u;
constexpr uint32_t kBlitPitch = kBlitW * 4u;

constexpr uint32_t kMagicWord0 = 0x534e4150u; // "SNAP"
constexpr uint32_t kMagicWord1 = 0x37353021u; // "750!"
constexpr uint32_t kComputeWord0 = 0xCAFEBABEu;
constexpr uint32_t kComputeWord1 = 0xA750F00Du;

constexpr uint32_t kClearR = 0x12u;
constexpr uint32_t kClearG = 0x34u;
constexpr uint32_t kClearB = 0x56u;
constexpr uint32_t kClearA = 0x78u;
constexpr uint32_t kExpectedPixel =
    kClearR | (kClearG << 8) | (kClearB << 16) | (kClearA << 24);

bool submit_and_wait(kmd::KmdTransport& kmd,
                     uint64_t bo_handle,
                     uint64_t ib_iova,
                     size_t ib_bytes,
                     uint64_t* out_fence) {
    kmd::AbiSubmit sub{};
    sub.buffer_count = 1u;
    sub.buffers[0] = {bo_handle, ib_iova, ib_bytes};
    kmd::AbiSubmitReply rep{};
    if (!kmd.submit(sub, &rep) || !kmd.wait_fence({rep.fence, 2000000000ull})) {
        return false;
    }
    if (out_fence) {
        *out_fence = rep.fence;
    }
    return true;
}

std::vector<ir3::Insn> build_compute_alu_u32_shader(uint64_t dst_iova) {
    using namespace ir3;
    const Reg r0x = make_full_reg(0, 0);
    const Reg r0y = make_full_reg(0, 1);
    const Reg r0z = make_full_reg(0, 2);
    const Reg r0w = make_full_reg(0, 3);
    const Reg r1x = make_full_reg(1, 0);
    const Reg r1y = make_full_reg(1, 1);
    const Reg r2x = make_full_reg(2, 0);

    std::vector<Insn> code;
    code.reserve(16);
    code.push_back(emit_mov_imm(r0x, DataType::U32, static_cast<uint32_t>(dst_iova & 0xffffffffull)));
    code.push_back(emit_mov_imm(r0y, DataType::U32, static_cast<uint32_t>(dst_iova >> 32)));
    code.push_back(emit_mov_imm(r0z, DataType::U32, 0x12340000u));
    code.push_back(emit_mov_imm(r0w, DataType::U32, 0x00005678u));
    code.push_back(emit_nop(SyncFlags{.repeat = 2u})); // 3-cycle ALU->ALU RAW delay
    code.push_back(emit_cat2(Cat2Op::AddU, r1x, MultiSrc::from_gpr(r0z),
                             MultiSrc::from_gpr(r0w), true));
    code.push_back(emit_mov_imm(r2x, DataType::U32, 0xffffffffu));
    code.push_back(emit_nop(SyncFlags{.repeat = 2u})); // 3-cycle ALU->ALU RAW delay
    code.push_back(emit_cat2(Cat2Op::XorB, r1y, MultiSrc::from_gpr(r1x),
                             MultiSrc::from_gpr(r2x), true));
    code.push_back(emit_nop(SyncFlags{.repeat = 5u}));
    code.push_back(emit_stg_imm(r0x, 0, r1x, DataType::U32, 2u));
    code.push_back(emit_nop(SyncFlags{.sy = true}));
    code.push_back(emit_end());

    while ((code.size() % 16u) != 0u) {
        code.push_back(emit_nop());
    }
    return code;
}

} // namespace

int run_m1_hardware_probe(kmd::KmdTransport& kmd,
                          const std::function<void(uint16_t)>& mark_fn) {
    auto mark = [&](uint16_t code) {
        if (mark_fn) {
            mark_fn(code);
        }
    };

    mark(0x6800u);

    kmd::AbiParams params{};
    kmd::AbiDeviceInfo info{};
    if (!kmd.query(&params) || !kmd.get_device_info(&info) ||
        params.abi_version != kmd::kAbiVersion || info.chip_id != a750::kChipId) {
        mark(0x68f1u);
        return 1;
    }
    mark(0x6801u);

    kmd::GpuVaAllocator va(info.va_start, info.va_size);
    const uint64_t bo_iova = va.alloc(kProbeBoBytes, 4096u);
    if (bo_iova == 0) {
        mark(0x68f1u);
        return 2;
    }

    kmd::AbiBoAllocReply bo_rep{};
    if (!kmd.bo_alloc({kProbeBoBytes, 12u, 0u}, &bo_rep)) {
        mark(0x68f1u);
        return 3;
    }

    kmd::AbiBoMapReply map_rep{};
    // Owned BOs are Write-Combined on CPU; map GPU Non-Cacheable Outer-Shareable (wb=0, sh=2).
    if (!kmd.bo_map({bo_rep.handle, bo_iova, 3u, 0u, 2u, 0u}, &map_rep)) {
        (void)kmd.bo_free(bo_rep.handle);
        mark(0x68f1u);
        return 4;
    }

    void* cpu_ptr = nullptr;
    uint64_t cpu_bytes = 0;
    uint32_t cpu_token = 0;
    if (!kmd.bo_cpu_map(bo_rep.handle, &cpu_ptr, &cpu_bytes, &cpu_token) || !cpu_ptr ||
        cpu_bytes < kProbeBoBytes) {
        (void)kmd.bo_free(bo_rep.handle);
        mark(0x68f1u);
        return 5;
    }

    mark(0x6802u);

    auto* base = static_cast<uint8_t*>(cpu_ptr);
    std::memset(base, 0, kProbeBoBytes);
    auto* ib = reinterpret_cast<uint32_t*>(base);
    Pm4Stream stream(ib, kIbMaxDwords);
    bool all_ok = true;

    auto finish = [&]() {
        (void)kmd.bo_cpu_unmap(bo_rep.handle, cpu_token, cpu_ptr);
        (void)kmd.bo_free(bo_rep.handle);
        (void)va.free(bo_iova, kProbeBoBytes);
    };

    // 1. PM4 CP_MEM_WRITE loopback
    {
        stream.reset();
        const uint64_t dst_iova = bo_iova + kLoopbackOffset;
        const bool built =
            a750::A750Context::emit_preamble(stream, info) &&
            a750::A750Context::emit_mem_loopback_test(stream, dst_iova, kMagicWord0, kMagicWord1) &&
            !stream.overflowed();
        uint64_t fence = 0;
        const bool submitted =
            built && submit_and_wait(kmd, bo_rep.handle, bo_iova, stream.size_bytes(), &fence);
        bool ok = submitted;
        if (ok) {
            const auto* out = reinterpret_cast<const volatile uint32_t*>(base + kLoopbackOffset);
            ok = (out[0] == kMagicWord0 && out[1] == kMagicWord1);
        }
        mark(ok ? 0x6803u : 0x68f1u);
        if (!submitted) {
            finish();
            return 6;
        }
        all_ok &= ok;
    }

    // 2. A750 2D A2D solid fill
    {
        stream.reset();
        a750::A2dSolidFillDesc blit{};
        blit.dst_iova = bo_iova + kBlitSurfaceOffset;
        blit.pitch_bytes = kBlitPitch;
        blit.width = kBlitW;
        blit.height = kBlitH;
        blit.clear_rgba[0] = kClearR;
        blit.clear_rgba[1] = kClearG;
        blit.clear_rgba[2] = kClearB;
        blit.clear_rgba[3] = kClearA;

        const bool built =
            a750::A750Context::emit_preamble(stream, info) &&
            a750::A750Context::emit_a2d_solid_fill(stream, blit) &&
            !stream.overflowed();
        uint64_t fence = 0;
        const bool submitted =
            built && submit_and_wait(kmd, bo_rep.handle, bo_iova, stream.size_bytes(), &fence);
        bool ok = submitted;
        if (ok) {
            const auto* px = reinterpret_cast<const volatile uint32_t*>(base + kBlitSurfaceOffset);
            ok = (px[0] == kExpectedPixel &&
                  px[31u * kBlitW + 31u] == kExpectedPixel &&
                  px[(kBlitH - 1u) * kBlitW + (kBlitW - 1u)] == kExpectedPixel);
        }
        mark(ok ? 0x6700u : 0x68f2u);
        if (!submitted) {
            finish();
            return 7;
        }
        all_ok &= ok;
    }

    // 3. Hand-written native IR3 mov + stg Compute Shader
    {
        const uint64_t cs_out_iova = bo_iova + kComputeOutOffset;
        const auto shader = ir3::build_compute_write_u32_shader(cs_out_iova, kComputeWord0, kComputeWord1);
        std::memcpy(base + kComputeShaderOffset, shader.data(), shader.size() * sizeof(ir3::Insn));

        stream.reset();
        a750::ComputeDispatchDesc cs{};
        cs.shader_iova = bo_iova + kComputeShaderOffset;
        cs.shader_instrlen = static_cast<uint32_t>(shader.size() / 16u);
        cs.full_reg_footprint = 2u;

        const bool built =
            a750::A750Context::emit_preamble(stream, info) &&
            a750::A750Context::emit_compute_dispatch(stream, cs) &&
            !stream.overflowed();
        uint64_t fence = 0;
        const bool submitted =
            built && submit_and_wait(kmd, bo_rep.handle, bo_iova, stream.size_bytes(), &fence);
        bool ok = submitted;
        if (ok) {
            const auto* out = reinterpret_cast<const volatile uint32_t*>(base + kComputeOutOffset);
            ok = (out[0] == kComputeWord0 && out[1] == kComputeWord1);
        }
        mark(ok ? 0x6702u : 0x68f3u);
        if (!submitted) {
            finish();
            return 8;
        }
        all_ok &= ok;
    }

    // 4. Native IR3 ALU Compute Shader (add.u + xor.b + stg.u32)
    {
        const uint64_t alu_out_iova = bo_iova + kAluOutOffset;
        const auto shader = build_compute_alu_u32_shader(alu_out_iova);
        std::memcpy(base + kAluShaderOffset, shader.data(), shader.size() * sizeof(ir3::Insn));

        stream.reset();
        a750::ComputeDispatchDesc cs{};
        cs.shader_iova = bo_iova + kAluShaderOffset;
        cs.shader_instrlen = static_cast<uint32_t>(shader.size() / 16u);
        cs.full_reg_footprint = 3u;

        const bool built =
            a750::A750Context::emit_preamble(stream, info) &&
            a750::A750Context::emit_compute_dispatch(stream, cs) &&
            !stream.overflowed();
        uint64_t fence = 0;
        const bool submitted =
            built && submit_and_wait(kmd, bo_rep.handle, bo_iova, stream.size_bytes(), &fence);
        bool ok = submitted;
        if (ok) {
            const auto* out = reinterpret_cast<const volatile uint32_t*>(base + kAluOutOffset);
            ok = (out[0] == 0x12345678u && out[1] == (0x12345678u ^ 0xffffffffu));
        }
        mark(ok ? 0x6710u : 0x6712u);
        all_ok &= ok;
    }

    if (all_ok) {
        mark(0x6711u);
    }

    finish();
    return all_ok ? 0 : 6;
}

} // namespace snapmetal

#ifdef SNAPMETAL_WITH_IOKIT
extern "C" int snapmetal_m1_run_for_service(uint32_t service_port) {
    auto kmd = snapmetal::kmd::create_iokit_kmd_transport_from_service(service_port);
    if (!kmd) {
        snapmetal::kmd::emit_iokit_marker(service_port, 0x68f1u);
        return -1;
    }
    return snapmetal::run_m1_hardware_probe(*kmd, [service_port](uint16_t code) {
        snapmetal::kmd::emit_iokit_marker(service_port, code);
    });
}
#endif
