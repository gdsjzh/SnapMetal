#include "snapmetal/a750_context.hpp"
#include "snapmetal/a750_hw.hpp"
#include "snapmetal/ir3_isa.hpp"
#include "snapmetal/kmd_houji.hpp"
#include "snapmetal/pm4_encoder.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace {

constexpr uint64_t kProbeBoBytes = 64u * 1024u;
constexpr uint64_t kIbMaxDwords = 2048u; // +0x0000..+0x2000
constexpr uint64_t kLoopbackOffset = 0x2000u;
constexpr uint64_t kComputeShaderOffset = 0x2100u; // 128-byte aligned
constexpr uint64_t kComputeOutOffset = 0x2200u;
constexpr uint64_t kBlitSurfaceOffset = 0x4000u; // 64-byte aligned

constexpr uint32_t kBlitW = 64u;
constexpr uint32_t kBlitH = 64u;
constexpr uint32_t kBlitPitch = kBlitW * 4u; // 256 bytes (multiple of 64)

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

bool submit_and_wait(snapmetal::kmd::KmdTransport& kmd,
                     uint64_t bo_handle,
                     uint64_t ib_iova,
                     size_t ib_bytes,
                     uint64_t* out_fence) {
    snapmetal::kmd::AbiSubmit sub{};
    sub.buffer_count = 1u;
    sub.buffers[0] = {bo_handle, ib_iova, ib_bytes};
    snapmetal::kmd::AbiSubmitReply rep{};
    if (!kmd.submit(sub, &rep) || !kmd.wait_fence({rep.fence, 2000000000ull})) {
        return false;
    }
    if (out_fence) {
        *out_fence = rep.fence;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    bool use_mock = false;
    bool run_loopback = true;
    bool run_blit = true;
    bool run_compute = true;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mock") == 0) {
            use_mock = true;
        } else if (std::strcmp(argv[i], "--only=loopback") == 0) {
            run_loopback = true;
            run_blit = false;
            run_compute = false;
        } else if (std::strcmp(argv[i], "--only=blit") == 0) {
            run_loopback = false;
            run_blit = true;
            run_compute = false;
        } else if (std::strcmp(argv[i], "--only=compute") == 0) {
            run_loopback = false;
            run_blit = false;
            run_compute = true;
        }
    }

    std::unique_ptr<snapmetal::kmd::KmdTransport> kmd;
    if (use_mock) {
        kmd = std::make_unique<snapmetal::kmd::MockKmdTransport>();
    } else {
#ifdef SNAPMETAL_WITH_IOKIT
        kmd = snapmetal::kmd::create_iokit_kmd_transport();
#else
        std::fprintf(stderr, "snapmetal-probe: built without IOKit; pass --mock on host.\n");
        return EXIT_FAILURE;
#endif
    }

    if (!kmd) {
        std::fprintf(stderr, "snapmetal-probe: failed to open KMD transport.\n");
        return EXIT_FAILURE;
    }

    snapmetal::kmd::AbiParams params{};
    snapmetal::kmd::AbiDeviceInfo info{};
    if (!kmd->query(&params) || !kmd->get_device_info(&info)) {
        std::fprintf(stderr, "snapmetal-probe: query / get_device_info failed.\n");
        return EXIT_FAILURE;
    }
    std::printf("SNAPMETAL-PROBE: abi=%u flags=0x%x chip_id=0x%08x gmem=%u va=[0x%llx..0x%llx)\n",
                params.abi_version, params.flags, info.chip_id, info.gmem_bytes,
                static_cast<unsigned long long>(info.va_start),
                static_cast<unsigned long long>(info.va_start + info.va_size));

    snapmetal::kmd::GpuVaAllocator va(info.va_start, info.va_size);
    const uint64_t bo_iova = va.alloc(kProbeBoBytes, 4096u);
    if (bo_iova == 0) {
        std::fprintf(stderr, "snapmetal-probe: GPUVA alloc failed.\n");
        return EXIT_FAILURE;
    }

    snapmetal::kmd::AbiBoAllocReply bo_rep{};
    if (!kmd->bo_alloc({kProbeBoBytes, 12u, 0u}, &bo_rep)) {
        std::fprintf(stderr, "snapmetal-probe: bo_alloc failed.\n");
        return EXIT_FAILURE;
    }

    snapmetal::kmd::AbiBoMapReply map_rep{};
    // Owned BOs are Write-Combined on CPU; map GPU Non-Cacheable Outer-Shareable (wb=0, sh=2).
    if (!kmd->bo_map({bo_rep.handle, bo_iova, 3u, 0u, 2u, 0u}, &map_rep)) {
        std::fprintf(stderr, "snapmetal-probe: bo_map failed.\n");
        (void)kmd->bo_free(bo_rep.handle);
        return EXIT_FAILURE;
    }

    void* cpu_ptr = nullptr;
    uint64_t cpu_bytes = 0;
    uint32_t cpu_token = 0;
    if (!kmd->bo_cpu_map(bo_rep.handle, &cpu_ptr, &cpu_bytes, &cpu_token) || !cpu_ptr ||
        cpu_bytes < kProbeBoBytes) {
        std::fprintf(stderr, "snapmetal-probe: bo_cpu_map failed.\n");
        (void)kmd->bo_free(bo_rep.handle);
        return EXIT_FAILURE;
    }

    auto* base = static_cast<uint8_t*>(cpu_ptr);
    std::memset(base, 0, kProbeBoBytes);
    auto* ib = reinterpret_cast<uint32_t*>(base);
    snapmetal::Pm4Stream stream(ib, kIbMaxDwords);

    bool all_ok = true;

    // 1. PM4 CP_MEM_WRITE loopback probe
    if (run_loopback) {
        stream.reset();
        const uint64_t dst_iova = bo_iova + kLoopbackOffset;
        const bool built =
            snapmetal::a750::A750Context::emit_preamble(stream, info) &&
            snapmetal::a750::A750Context::emit_mem_loopback_test(stream, dst_iova, kMagicWord0,
                                                                 kMagicWord1) &&
            !stream.overflowed();
        uint64_t fence = 0;
        if (!built || !submit_and_wait(*kmd, bo_rep.handle, bo_iova, stream.size_bytes(), &fence)) {
            std::fprintf(stderr, "SNAPMETAL-PROBE [1/3 Loopback]: submit/wait failed.\n");
            all_ok = false;
        } else {
            const auto* out = reinterpret_cast<const volatile uint32_t*>(base + kLoopbackOffset);
            const uint32_t got0 = out[0];
            const uint32_t got1 = out[1];
            const bool ok = (got0 == kMagicWord0 && got1 == kMagicWord1);
            std::printf("SNAPMETAL-PROBE [1/3 Loopback]: fence=%llu dwords=%zu readback=[0x%08x, 0x%08x] %s\n",
                        static_cast<unsigned long long>(fence), stream.size_dwords(),
                        got0, got1, ok ? "PASS" : "FAIL");
            all_ok &= ok;
        }
    }

    // 2. A750 2D A2D solid color fill probe
    if (run_blit) {
        stream.reset();
        snapmetal::a750::A2dSolidFillDesc blit{};
        blit.dst_iova = bo_iova + kBlitSurfaceOffset;
        blit.pitch_bytes = kBlitPitch;
        blit.width = kBlitW;
        blit.height = kBlitH;
        blit.clear_rgba[0] = kClearR;
        blit.clear_rgba[1] = kClearG;
        blit.clear_rgba[2] = kClearB;
        blit.clear_rgba[3] = kClearA;

        const bool built =
            snapmetal::a750::A750Context::emit_preamble(stream, info) &&
            snapmetal::a750::A750Context::emit_a2d_solid_fill(stream, blit) &&
            !stream.overflowed();
        uint64_t fence = 0;
        if (!built || !submit_and_wait(*kmd, bo_rep.handle, bo_iova, stream.size_bytes(), &fence)) {
            std::fprintf(stderr, "SNAPMETAL-PROBE [2/3 A2D-Fill]: submit/wait failed.\n");
            all_ok = false;
        } else {
            const auto* px = reinterpret_cast<const volatile uint32_t*>(base + kBlitSurfaceOffset);
            const uint32_t p00 = px[0];
            const uint32_t pmid = px[31u * kBlitW + 31u];
            const uint32_t pend = px[(kBlitH - 1u) * kBlitW + (kBlitW - 1u)];
            const bool ok = (p00 == kExpectedPixel && pmid == kExpectedPixel && pend == kExpectedPixel);
            std::printf("SNAPMETAL-PROBE [2/3 A2D-Fill]: fence=%llu px(0)=0x%08x px(31,31)=0x%08x px(63,63)=0x%08x %s\n",
                        static_cast<unsigned long long>(fence), p00, pmid, pend,
                        ok ? "PASS" : "FAIL");
            all_ok &= ok;
        }
    }

    // 3. Hand-written native IR3 Compute Shader probe (mov + stg.u32 + (sy)nop + end)
    if (run_compute) {
        const uint64_t cs_out_iova = bo_iova + kComputeOutOffset;
        const std::vector<snapmetal::ir3::Insn> shader =
            snapmetal::ir3::build_compute_write_u32_shader(cs_out_iova, kComputeWord0, kComputeWord1);
        std::memcpy(base + kComputeShaderOffset, shader.data(),
                    shader.size() * sizeof(snapmetal::ir3::Insn));

        stream.reset();
        snapmetal::a750::ComputeDispatchDesc cs{};
        cs.shader_iova = bo_iova + kComputeShaderOffset;
        cs.shader_instrlen = static_cast<uint32_t>(shader.size() / 16u);
        cs.full_reg_footprint = 2u; // r0..r1
        cs.half_reg_footprint = 0u;
        cs.groups_x = 1u;
        cs.groups_y = 1u;
        cs.groups_z = 1u;
        cs.local_x = 1u;
        cs.local_y = 1u;
        cs.local_z = 1u;

        const bool built =
            snapmetal::a750::A750Context::emit_preamble(stream, info) &&
            snapmetal::a750::A750Context::emit_compute_dispatch(stream, cs) &&
            !stream.overflowed();
        uint64_t fence = 0;
        if (!built || !submit_and_wait(*kmd, bo_rep.handle, bo_iova, stream.size_bytes(), &fence)) {
            std::fprintf(stderr, "SNAPMETAL-PROBE [3/3 IR3-Compute]: submit/wait failed.\n");
            all_ok = false;
        } else {
            const auto* out = reinterpret_cast<const volatile uint32_t*>(base + kComputeOutOffset);
            const uint32_t got0 = out[0];
            const uint32_t got1 = out[1];
            const bool ok = (got0 == kComputeWord0 && got1 == kComputeWord1);
            std::printf("SNAPMETAL-PROBE [3/3 IR3-Compute]: fence=%llu instrlen=%u readback=[0x%08x, 0x%08x] %s\n",
                        static_cast<unsigned long long>(fence), cs.shader_instrlen,
                        got0, got1, ok ? "PASS" : "FAIL");
            all_ok &= ok;
        }
    }

    snapmetal::kmd::AbiTimestamp ts_after{};
    (void)kmd->get_timestamp(&ts_after);
    std::printf("SNAPMETAL-PROBE: ticks=%llu overall=%s\n",
                static_cast<unsigned long long>(ts_after.ticks),
                all_ok ? "PASS" : "FAIL");

    (void)kmd->bo_cpu_unmap(bo_rep.handle, cpu_token, cpu_ptr);
    (void)kmd->bo_free(bo_rep.handle);
    (void)va.free(bo_iova, kProbeBoBytes);

    return all_ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
