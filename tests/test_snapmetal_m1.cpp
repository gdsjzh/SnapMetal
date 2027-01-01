#include "snapmetal/a750_context.hpp"
#include "snapmetal/a750_hw.hpp"
#include "snapmetal/a750_regs.hpp"
#include "snapmetal/ir3_isa.hpp"
#include "snapmetal/kmd_houji.hpp"
#include "snapmetal/m1_probe_runner.hpp"
#include "snapmetal/pm4_encoder.hpp"

#include <cmath>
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

void test_ir3_isa_encodings() {
    using namespace snapmetal::ir3;

    // Cat1: mov.u32u32 r0.x, 0xdeadbeef
    const Insn mov_imm = emit_mov_imm(make_full_reg(0, 0), DataType::U32, 0xdeadbeefu);
    CHECK(decode_category(mov_imm) == Category::Cat1);
    CHECK(((mov_imm >> 53) & 0x3u) == 2u);
    CHECK(((mov_imm >> 50) & 0x7u) == static_cast<uint64_t>(DataType::U32));
    CHECK(((mov_imm >> 46) & 0x7u) == static_cast<uint64_t>(DataType::U32));
    CHECK((mov_imm & 0xffffffffu) == 0xdeadbeefu);

    // Cat1: cov.f32f16 hr1.y, r2.z
    const Insn cov_h = emit_mov_gpr(make_half_reg(1, 1), DataType::F16, make_full_reg(2, 2),
                                    DataType::F32);
    CHECK(decode_category(cov_h) == Category::Cat1);
    CHECK(((cov_h >> 32) & 0xffu) == make_half_reg(1, 1).encoded_id());
    CHECK((cov_h & 0xffu) == make_full_reg(2, 2).encoded_id());

    // Cat2: native FP16 add.f hr3.x, hr1.x, hr2.y (FULL=0, DST_CONV=0)
    const Insn hadd = emit_cat2(Cat2Op::AddF, make_half_reg(3, 0),
                                MultiSrc::from_gpr(make_half_reg(1, 0)),
                                MultiSrc::from_gpr(make_half_reg(2, 1)), false);
    CHECK(decode_category(hadd) == Category::Cat2);
    CHECK((hadd & (1ull << 52)) == 0); // FULL == 0
    CHECK((hadd & (1ull << 46)) == 0); // DST_CONV == 0 -> dst is half

    // Cat3: native FP16 mad.f16 hr4.w, hr0.x, hr0.y, hr0.z (opc=6, FULL=0, DST_CONV=0)
    const Insn hmad = emit_cat3(Cat3Op::MadF16, make_half_reg(4, 3), make_half_reg(0, 0),
                                make_half_reg(0, 1), make_half_reg(0, 2));
    CHECK(decode_category(hmad) == Category::Cat3);
    CHECK(((hmad >> 55) & 0xfu) == static_cast<uint64_t>(Cat3Op::MadF16));
    CHECK((hmad & (1ull << 46)) == 0); // DST_CONV == 0 -> dst is half

    // Cat4: hexp2 hr5.x, hr4.x (opc=0xb, FULL=0, DST_CONV=0)
    const Insn hexp = emit_cat4(Cat4Op::HExp2, make_half_reg(5, 0),
                                MultiSrc::from_gpr(make_half_reg(4, 0)), false);
    CHECK(decode_category(hexp) == Category::Cat4);
    CHECK(((hexp >> 53) & 0x3fu) == static_cast<uint64_t>(Cat4Op::HExp2));
    CHECK(disassemble(hmad).find("mad.f16 hr4.w") != std::string::npos);

    // Cat6: stg.u32 g[r0.x+0], r1.x, 2
    const Insn stg = emit_stg_imm(make_full_reg(0, 0), 0, make_full_reg(1, 0), DataType::U32, 2u);
    CHECK(decode_category(stg) == Category::Cat6);
    CHECK(((stg >> 54) & 0x1fu) == 0x3u);
    CHECK(((stg >> 24) & 0x7u) == 2u);
    CHECK((stg & (1ull << 23)) != 0); // SIZE_IMM=1 at bit 23 (ir3-cat6.xml)
    CHECK((stg & (1ull << 22)) == 0);
    CHECK((stg & (1ull << 40)) != 0);
    CHECK(disassemble(stg).find("stg.u32 g[r0.x+0], r1.x, 2") != std::string::npos);
}

void test_fd750_preamble_and_loopback() {
    using namespace snapmetal;
    kmd::MockKmdTransport kmd;
    kmd::AbiDeviceInfo info{};
    CHECK(kmd.get_device_info(&info));

    uint32_t ib[256]{};
    Pm4Stream s(ib, 256);
    CHECK(a750::A750Context::emit_preamble(s, info));
    CHECK(!s.overflowed());
    CHECK(s.size_dwords() >= 93u);
    CHECK(ib[0] == pkt7_hdr(a750::Pm4Opcode::CP_THREAD_CONTROL, 1u));
    CHECK(ib[1] == (static_cast<uint32_t>(a750::CpThread::Br) | (1u << 27) | (1u << 31)));
    CHECK(ib[s.size_dwords() - 1u] == pkt7_hdr(a750::Pm4Opcode::CP_WAIT_FOR_IDLE, 0u));

    kmd::GpuVaAllocator va(info.va_start, info.va_size);
    const uint64_t bo_va = va.alloc(65536u, 4096u);
    kmd::AbiBoAllocReply bo{};
    kmd::AbiBoMapReply mapped{};
    CHECK(kmd.bo_alloc({65536u, 12u, 0u}, &bo));
    CHECK(kmd.bo_map({bo.handle, bo_va, 3u, 1u, 3u, 0u}, &mapped));

    void* ptr = nullptr;
    uint64_t bytes = 0;
    uint32_t token = 0;
    CHECK(kmd.bo_cpu_map(bo.handle, &ptr, &bytes, &token));
    std::memset(ptr, 0, 65536u);

    // 1. Loopback
    Pm4Stream live(static_cast<uint32_t*>(ptr), 2048u);
    const uint64_t dst_va = bo_va + 0x2000u;
    CHECK(a750::A750Context::emit_preamble(live, info));
    CHECK(a750::A750Context::emit_mem_loopback_test(live, dst_va, 0xCAFEBABEu, 0x0A750750u));

    kmd::AbiSubmit sub{};
    sub.buffer_count = 1u;
    sub.buffers[0] = {bo.handle, bo_va, live.size_bytes()};
    kmd::AbiSubmitReply rep{};
    CHECK(kmd.submit(sub, &rep));
    CHECK(kmd.wait_fence({rep.fence, 0u}));

    const auto* out_words =
        reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(ptr) + 0x2000u);
    CHECK(out_words[0] == 0xCAFEBABEu);
    CHECK(out_words[1] == 0x0A750750u);

    // 2. A2D Solid Fill 32x32 RGBA8
    live.reset();
    a750::A2dSolidFillDesc fill{};
    fill.dst_iova = bo_va + 0x4000u;
    fill.pitch_bytes = 128u;
    fill.width = 32u;
    fill.height = 32u;
    fill.clear_rgba[0] = 0xAAu;
    fill.clear_rgba[1] = 0xBBu;
    fill.clear_rgba[2] = 0xCCu;
    fill.clear_rgba[3] = 0xDDu;
    CHECK(a750::A750Context::emit_a2d_solid_fill(live, fill));
    sub.buffers[0].bytes = live.size_bytes();
    CHECK(kmd.submit(sub, &rep));
    CHECK(kmd.wait_fence({rep.fence, 0u}));

    const auto* px =
        reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(ptr) + 0x4000u);
    CHECK(px[0] == 0xDDCCBBAAu);
    CHECK(px[31u * 32u + 31u] == 0xDDCCBBAAu);

    // 3. IR3 Compute Shader Dispatch + VM Execution
    const uint64_t cs_out_va = bo_va + 0x2200u;
    const auto shader = ir3::build_compute_write_u32_shader(cs_out_va, 0x13572468u, 0x99887766u);
    CHECK((shader.size() % 16u) == 0u);
    std::memcpy(static_cast<uint8_t*>(ptr) + 0x2100u, shader.data(),
                shader.size() * sizeof(ir3::Insn));

    live.reset();
    a750::ComputeDispatchDesc cs{};
    cs.shader_iova = bo_va + 0x2100u;
    cs.shader_instrlen = static_cast<uint32_t>(shader.size() / 16u);
    cs.full_reg_footprint = 2u;
    CHECK(a750::A750Context::emit_compute_dispatch(live, cs));
    CHECK(!live.overflowed());
    sub.buffers[0].bytes = live.size_bytes();
    CHECK(kmd.submit(sub, &rep));
    CHECK(kmd.wait_fence({rep.fence, 0u}));

    const auto* cs_out =
        reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(ptr) + 0x2200u);
    CHECK(cs_out[0] == 0x13572468u);
    CHECK(cs_out[1] == 0x99887766u);

    CHECK(kmd.bo_cpu_unmap(bo.handle, token, ptr));
    CHECK(kmd.bo_free(bo.handle));
}

void test_m1_probe_runner_markers() {
    using namespace snapmetal;
    kmd::MockKmdTransport kmd;
    std::vector<uint16_t> markers;
    const int rc = run_m1_hardware_probe(kmd, [&](uint16_t code) { markers.push_back(code); });
    CHECK(rc == 0);
    const std::vector<uint16_t> expected = {
        0x6800u, 0x6801u, 0x6802u, 0x6803u, 0x6700u, 0x6702u, 0x6710u, 0x6711u,
    };
    CHECK(markers == expected);
}

void test_no_cp_protect_violations() {
    using namespace snapmetal;
    struct ProtectRange {
        uint32_t base;
        uint32_t len;
    };
    // Exact a730_protect_regs table programmed in HoujiAdrenoA750InitNative.cpp.
    static constexpr ProtectRange kProtectTable[] = {
        {0x00000u, 0x04ffu}, {0x0050bu, 0x0058u}, {0x0050eu, 0x0000u}, {0x00510u, 0x0000u},
        {0x00534u, 0x0000u}, {0x005fbu, 0x009du}, {0x00699u, 0x01e9u}, {0x008a0u, 0x0008u},
        {0x008abu, 0x0024u}, {0x008deu, 0x0001u}, {0x008e7u, 0x014bu}, {0x00900u, 0x004du},
        {0x0098du, 0x00b2u}, {0x00a41u, 0x01beu}, {0x00df0u, 0x0001u}, {0x00e01u, 0x0000u},
        {0x00e07u, 0x0008u}, {0x03c00u, 0x00c3u}, {0x03cc4u, 0x1fffu}, {0x08630u, 0x01cfu},
        {0x08e00u, 0x0000u}, {0x08e08u, 0x0000u}, {0x08e50u, 0x001fu}, {0x08e80u, 0x0280u},
        {0x09624u, 0x01dbu}, {0x09e40u, 0x0000u}, {0x09e64u, 0x000du}, {0x09e78u, 0x0187u},
        {0x0a630u, 0x01cfu}, {0x0ae02u, 0x0000u}, {0x0ae50u, 0x000fu}, {0x0ae66u, 0x0003u},
        {0x0ae6fu, 0x0003u}, {0x0b604u, 0x0003u}, {0x0ec00u, 0x0fffu}, {0x0fc00u, 0x1fffu},
        {0x18400u, 0x0053u}, {0x18454u, 0x0004u}, {0x18459u, 0x1fffu}, {0x1a459u, 0x1fffu},
        {0x1c459u, 0x1fffu}, {0x1f400u, 0x0443u}, {0x1f844u, 0x007bu}, {0x1f860u, 0x0000u},
    };
    auto is_protected = [&](uint32_t reg) -> bool {
        for (const auto& entry : kProtectTable) {
            if (reg >= entry.base && reg <= entry.base + entry.len) {
                return true;
            }
        }
        return false;
    };

    kmd::MockKmdTransport kmd;
    kmd::AbiDeviceInfo info{};
    CHECK(kmd.get_device_info(&info));

    uint32_t ib[512]{};
    Pm4Stream s(ib, 512);
    a750::A2dSolidFillDesc blit{};
    blit.dst_iova = info.va_start + 0x4000u;
    blit.pitch_bytes = 256u;
    blit.width = 64u;
    blit.height = 64u;

    const uint32_t consts[4] = {1u, 2u, 3u, 4u};
    a750::ComputeDispatchDesc cs{};
    cs.shader_iova = info.va_start + 0x2000u;
    cs.shader_instrlen = 1u;
    cs.full_reg_footprint = 3u;
    cs.const_dwords = consts;
    cs.const_dword_count = 4u;

    CHECK(a750::A750Context::emit_preamble(s, info));
    CHECK(a750::A750Context::emit_a2d_solid_fill(s, blit));
    CHECK(a750::A750Context::emit_compute_dispatch(s, cs));
    CHECK(!s.overflowed());

    size_t i = 0;
    while (i < s.size_dwords()) {
        const uint32_t hdr = ib[i];
        if ((hdr & 0xf0000000u) == a750::kPktType4) {
            const uint32_t cnt = hdr & 0x7fu;
            const uint32_t base = (hdr >> 8) & 0x7ffffu;
            for (uint32_t r = 0; r < cnt; ++r) {
                if (is_protected(base + r)) {
                    std::fprintf(stderr, "CP_PROTECT hit at reg 0x%x\n", base + r);
                }
                CHECK(!is_protected(base + r));
            }
            i += 1u + cnt;
        } else if ((hdr & 0xf0000000u) == a750::kPktType7) {
            const uint32_t cnt = hdr & 0x7fffu;
            i += 1u + cnt;
        } else {
            CHECK(false);
            break;
        }
    }
}

void test_compute_dispatch_a750_hw_invariants() {
    using namespace snapmetal;
    uint32_t ib[512]{};
    Pm4Stream s(ib, 512);

    a750::ComputeDispatchDesc cs{};
    cs.shader_iova = 0x100020000ull;
    cs.shader_instrlen = 2u;
    cs.full_reg_footprint = 6u;
    cs.half_reg_footprint = 14u; // ceil(14/2)=7 > 6 -> full_fp=7, half_fp=0 under MERGEDREGS
    cs.branchstack = 64u;        // Must encode 64 (0x40) in 7-bit [19:13], NEVER wrap to 0!
    cs.ubo_gpu_va = 0x100030040ull;
    cs.ubo_vec4_count = 4u;
    cs.has_early_preamble = true;
    cs.tex_descs_gpu_va = 0x100040000ull;
    cs.tex_count = 2u;
    cs.samp_descs_gpu_va = 0x100050000ull;
    cs.sampler_count = 3u;       // Decoupled: SP_CS_TSIZE == tex_count (2), SP_CS_CONFIG NTEX=2, NSAMP=3.
    cs.merged_regs = true;

    CHECK(a750::A750Context::emit_compute_dispatch(s, cs));
    CHECK(!s.overflowed());

    size_t idx_cntl0 = SIZE_MAX, idx_tsize = SIZE_MAX, idx_cfg = SIZE_MAX;
    size_t idx_ccfg = SIZE_MAX, idx_tbase = SIZE_MAX, idx_sbase = SIZE_MAX;
    size_t first_load_state6 = SIZE_MAX;
    uint32_t val_cntl0 = 0, val_tsize = 0, val_cfg = 0, val_ccfg = 0;
    bool saw_st6_ubo = false;

    size_t i = 0;
    while (i < s.size_dwords()) {
        const uint32_t hdr = ib[i];
        if ((hdr & 0xf0000000u) == a750::kPktType4) {
            const uint32_t cnt = hdr & 0x7fu;
            const uint32_t base = (hdr >> 8) & 0x7ffffu;
            for (uint32_t r = 0; r < cnt; ++r) {
                const uint32_t reg = base + r;
                const uint32_t val = ib[i + 1u + r];
                if (reg == a750::regs::kSpCsCntl0) { idx_cntl0 = i; val_cntl0 = val; }
                else if (reg == a750::regs::kSpCsTsize) { idx_tsize = i; val_tsize = val; }
                else if (reg == a750::regs::kSpCsConfig) { idx_cfg = i; val_cfg = val; }
                else if (reg == a750::regs::kSpCsConstConfig) { idx_ccfg = i; val_ccfg = val; }
                else if (reg == a750::regs::kSpCsTexMemObjBaseLo) { idx_tbase = i; }
                else if (reg == a750::regs::kSpCsSamplerBaseLo) { idx_sbase = i; }
            }
            i += 1u + cnt;
        } else if ((hdr & 0xf0000000u) == a750::kPktType7) {
            const uint32_t cnt = hdr & 0x7fffu;
            const uint32_t op = (hdr >> 16) & 0x7fu;
            if (op == static_cast<uint32_t>(a750::Pm4Opcode::CP_LOAD_STATE6_FRAG)) {
                if (first_load_state6 == SIZE_MAX) first_load_state6 = i;
                const uint32_t w0 = ib[i + 1u];
                if (((w0 >> 14) & 0x3u) == 2u && ((w0 >> 18) & 0xfu) == 0xdu && cnt == 5u) {
                    const uint64_t ubo_lo = ib[i + 4u];
                    const uint64_t ubo_hi = ib[i + 5u] & 0x1ffffu;
                    const uint32_t ubo_sz = (ib[i + 5u] >> 17u) & 0x7fffu;
                    CHECK((ubo_lo | (ubo_hi << 32u)) == cs.ubo_gpu_va);
                    CHECK(ubo_sz == 4u);
                    saw_st6_ubo = true;
                }
            }
            i += 1u + cnt;
        } else {
            CHECK(false);
            break;
        }
    }

    // 1. SP_CS_CNTL_0: THREADMODE==MULTI(0), HALFREGFOOTPRINT==0, FULLREGFOOTPRINT==7,
    //    BRANCHSTACK==64, EARLYPREAMBLE==1, MERGEDREGS==1.
    CHECK((val_cntl0 & 1u) == 0u);
    CHECK(((val_cntl0 >> 1) & 0x3fu) == 0u);
    CHECK(((val_cntl0 >> 7) & 0x3fu) == 7u);
    CHECK(((val_cntl0 >> 13) & 0x7fu) == 64u);
    CHECK(((val_cntl0 >> 23) & 1u) == 1u);
    CHECK(((val_cntl0 >> 31) & 1u) == 1u);
    // 2. SP_CS_* registers MUST precede CP_LOAD_STATE6_FRAG packets.
    CHECK(first_load_state6 != SIZE_MAX);
    CHECK(idx_cntl0 < first_load_state6);
    CHECK(idx_tsize < first_load_state6);
    CHECK(idx_cfg < first_load_state6);
    CHECK(idx_ccfg < first_load_state6);
    CHECK(idx_tbase < first_load_state6);
    CHECK(idx_sbase < first_load_state6);
    // 3. Decoupled NTEX/NSAMP: SP_CS_TSIZE == tex_count (2), SP_CS_CONFIG NTEX=2, NSAMP=3.
    CHECK(val_tsize == 2u);
    CHECK(((val_cfg >> 9u) & 0xffu) == 2u);
    CHECK(((val_cfg >> 17u) & 0x1fu) == 3u);
    CHECK(saw_st6_ubo);
    CHECK((val_ccfg & 0xffu) == 1u && ((val_ccfg >> 8) & 1u) == 1u);

    // 4. Zero-constlen compute dispatch must still floor constlen_units to >= 1 when ENABLED.
    s.reset();
    a750::ComputeDispatchDesc cs0{};
    cs0.shader_iova = 0x100020000ull;
    cs0.shader_instrlen = 1u;
    CHECK(a750::A750Context::emit_compute_dispatch(s, cs0));
    uint32_t ccfg0 = 0;
    for (size_t j = 0; j < s.size_dwords();) {
        const uint32_t h = ib[j];
        if ((h & 0xf0000000u) == a750::kPktType4) {
            const uint32_t cnt = h & 0x7fu;
            const uint32_t base = (h >> 8) & 0x7ffffu;
            for (uint32_t r = 0; r < cnt; ++r) {
                if (base + r == a750::regs::kSpCsConstConfig) ccfg0 = ib[j + 1u + r];
            }
            j += 1u + cnt;
        } else if ((h & 0xf0000000u) == a750::kPktType7) {
            j += 1u + (h & 0x7fffu);
        } else {
            break;
        }
    }
    CHECK((ccfg0 & 0xffu) >= 1u && ((ccfg0 >> 8) & 1u) == 1u);
}

} // namespace

int main() {
    test_ir3_isa_encodings();
    test_fd750_preamble_and_loopback();
    test_m1_probe_runner_markers();
    test_no_cp_protect_violations();
    test_compute_dispatch_a750_hw_invariants();

    if (g_failures == 0) {
        std::printf("PASS: all snapmetal M1 tests succeeded.\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "FAILED: %d check(s) failed.\n", g_failures);
    return EXIT_FAILURE;
}
