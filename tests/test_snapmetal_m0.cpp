#include "snapmetal/a750_hw.hpp"
#include "snapmetal/gmem_planner.hpp"
#include "snapmetal/ir3_isa.hpp"
#include "snapmetal/kmd_houji.hpp"
#include "snapmetal/metal_state.hpp"
#include "snapmetal/pm4_encoder.hpp"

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

void test_pm4_headers_and_stream() {
    using namespace snapmetal;
    // PKT4 odd-parity check (matching freedreno_pm4.h).
    const uint32_t hdr4 = pkt4_hdr(0x8800u, 2u);
    CHECK((hdr4 & 0xf0000000u) == a750::kPktType4);
    CHECK((hdr4 & 0x7fu) == 2u);
    CHECK(((hdr4 >> 8) & 0x3ffffu) == 0x8800u);

    // PKT7 CP_DRAW_INDX_OFFSET (opcode 0x38, payload 3).
    const uint32_t hdr7 = pkt7_hdr(a750::Pm4Opcode::CP_DRAW_INDX_OFFSET, 3u);
    CHECK((hdr7 & 0xf0000000u) == a750::kPktType7);
    CHECK((hdr7 & 0x7fffu) == 3u);
    CHECK(((hdr7 >> 16) & 0x7fu) == 0x38u);

    uint32_t ib[64]{};
    Pm4Stream s(ib, 64);
    CHECK(s.emit_set_marker(a750::RenderMode::RM6_BIN_RENDER_START));
    CHECK(s.emit_reg(0x8800u, 0x12345678u));
    CHECK(s.emit_draw_indx_offset(4u, 0u, 1u, 6u));
    CHECK(s.emit_wait_for_idle());
    CHECK(!s.overflowed());
    CHECK(s.size_dwords() == 2u + 2u + 4u + 1u);
    CHECK(ib[0] == pkt7_hdr(a750::Pm4Opcode::CP_SET_MARKER, 1u));
    CHECK(ib[1] == static_cast<uint32_t>(a750::RenderMode::RM6_BIN_RENDER_START));
    CHECK(ib[2] == hdr4 || ib[3] == 0x12345678u);

    // Bounds check: overflow flips overflowed() cleanly instead of overrunning.
    uint32_t tiny[2]{};
    Pm4Stream small(tiny, 2);
    CHECK(!small.emit_draw_indx_offset(4u, 0u, 1u, 3u));
    CHECK(small.overflowed());
    CHECK(small.size_dwords() == 0u);
}

void test_gmem_planner_liquid_glass() {
    using namespace snapmetal;
    // Xiaomi 14 Control Center 1200x2670 pass with RGBA8 final color + RGBA16F Memoryless scratch.
    gmem::RenderPassConfig cfg{};
    cfg.target_width = 1200;
    cfg.target_height = 2670;
    cfg.colors[0] = {true, gmem::PixelFormat::BGRA8Unorm, gmem::StorageMode::Private,
                     gmem::LoadAction::DontCare, gmem::StoreAction::Store, 1};
    cfg.colors[1] = {true, gmem::PixelFormat::RGBA16Float, gmem::StorageMode::Memoryless,
                     gmem::LoadAction::Clear, gmem::StoreAction::DontCare, 1};

    const gmem::GmemPlan plan = gmem::GmemPlanner::plan(cfg);
    CHECK(plan.valid);
    CHECK(plan.uses_gmem);
    CHECK(!plan.splits_pass);
    CHECK(plan.bin_w % a750::kTileAlignW == 0);
    CHECK(plan.bin_h % a750::kTileAlignH == 0);
    CHECK(plan.bin_w <= a750::kTileMaxW && plan.bin_h <= a750::kTileMaxH);
    CHECK(plan.used_gmem_bytes <= plan.usable_gmem_bytes);

    // Color 0 (Private) requires DRAM backing and GMEM store, no load (DontCare).
    CHECK(plan.colors[0].in_gmem);
    CHECK(plan.colors[0].requires_dram_backing);
    CHECK(!plan.colors[0].needs_gmem_load);
    CHECK(plan.colors[0].needs_gmem_store);

    // Color 1 (Memoryless) lives strictly in GMEM: zero DRAM backing, zero load, zero store.
    CHECK(plan.colors[1].in_gmem);
    CHECK(!plan.colors[1].requires_dram_backing);
    CHECK(!plan.colors[1].needs_gmem_load);
    CHECK(!plan.colors[1].needs_gmem_store);
    CHECK((plan.colors[1].gmem_offset % a750::kGmemOffsetAlign) == 0);
    CHECK(plan.colors[1].gmem_offset >= plan.colors[0].gmem_offset + plan.colors[0].gmem_size);

    // Regression: Adreno 750 6-CCU GMEM alignment for RenderBox 3-MRT + Depth32/Stencil8 pass
    // (84x84, c0=RGBA16F, c1=RG16F, c2=RGBA16F, z=Depth32F, s=Stencil8).
    // Every attachment GMEM offset MUST be a multiple of kNumCcu * 4096 (24 KiB) and kGmemOffsetAlign
    // (48 KiB) so RB/CCU/UCHE TILE6_2 GMEM accesses never misalign across the 6 CCUs (e.g. 0x38000).
    gmem::RenderPassConfig rb_cfg{};
    rb_cfg.target_width = 84;
    rb_cfg.target_height = 84;
    rb_cfg.colors[0] = {true, gmem::PixelFormat::RGBA16Float, gmem::StorageMode::Private,
                        gmem::LoadAction::Clear, gmem::StoreAction::Store, 1};
    rb_cfg.colors[1] = {true, gmem::PixelFormat::RG16Float, gmem::StorageMode::Memoryless,
                        gmem::LoadAction::Clear, gmem::StoreAction::DontCare, 1};
    rb_cfg.colors[2] = {true, gmem::PixelFormat::RGBA16Float, gmem::StorageMode::Memoryless,
                        gmem::LoadAction::Clear, gmem::StoreAction::DontCare, 1};
    rb_cfg.depth = {true, gmem::PixelFormat::Depth32Float, gmem::StorageMode::Memoryless,
                    gmem::LoadAction::Clear, gmem::StoreAction::DontCare, 1};
    rb_cfg.stencil = {true, gmem::PixelFormat::Stencil8, gmem::StorageMode::Memoryless,
                      gmem::LoadAction::Clear, gmem::StoreAction::DontCare, 1};
    const gmem::GmemPlan rb_plan = gmem::GmemPlanner::plan(rb_cfg);
    CHECK(rb_plan.valid && rb_plan.uses_gmem);
    CHECK(rb_plan.num_bins_x == 1u && rb_plan.num_bins_y == 1u);
    CHECK(rb_plan.bin_w == 192u && rb_plan.bin_h == 96u);
    const uint32_t ccu_align = a750::kNumCcu * 4096u;
    CHECK((rb_plan.colors[0].gmem_offset % ccu_align) == 0u);
    CHECK((rb_plan.colors[1].gmem_offset % ccu_align) == 0u);
    CHECK((rb_plan.colors[2].gmem_offset % ccu_align) == 0u);
    CHECK((rb_plan.depth.gmem_offset % ccu_align) == 0u);
    CHECK((rb_plan.stencil.gmem_offset % ccu_align) == 0u);
    CHECK((rb_plan.colors[2].gmem_offset % a750::kGmemOffsetAlign) == 0u);
    CHECK(rb_plan.colors[2].gmem_offset == 0x3c000u);
    CHECK(rb_plan.depth.gmem_offset == 0x60000u);
    CHECK(rb_plan.stencil.gmem_offset == 0x78000u);
}

void test_kmd_houji_va_and_submit() {
    using namespace snapmetal;
    kmd::MockKmdTransport kmd;
    kmd::AbiParams params{};
    kmd::AbiDeviceInfo info{};
    CHECK(kmd.query(&params));
    CHECK(params.abi_version == kmd::kAbiVersion);
    CHECK((params.flags & kmd::kParamsHostImport) != 0);

    CHECK(kmd.get_device_info(&info));
    CHECK(info.chip_id == a750::kChipId);
    CHECK(info.gmem_bytes == a750::kGmemBytes);
    CHECK(info.ubwc_version == 4u);

    kmd::GpuVaAllocator va(info.va_start, info.va_size);
    const uint64_t initial_free = va.free_bytes();
    const uint64_t ib_va = va.alloc(16384u, 4096u);
    const uint64_t tex_va = va.alloc(65536u, 16384u);
    CHECK(ib_va != 0 && tex_va != 0 && (tex_va & 16383u) == 0);

    // Allocate + map + submit + fence wait.
    kmd::AbiBoAlloc alloc_req{16384u, 12u, 0u};
    kmd::AbiBoAllocReply bo_rep{};
    CHECK(kmd.bo_alloc(alloc_req, &bo_rep));

    kmd::AbiBoMap map_req{bo_rep.handle, ib_va, 3u, 0u, 3u, 0u};
    kmd::AbiBoMapReply map_rep{};
    CHECK(kmd.bo_map(map_req, &map_rep));
    CHECK(map_rep.iova == ib_va);

    kmd::AbiSubmit sub{};
    sub.buffer_count = 1u;
    sub.buffers[0] = {bo_rep.handle, ib_va, 256u};
    kmd::AbiSubmitReply sub_rep{};
    CHECK(kmd.submit(sub, &sub_rep));
    CHECK(sub_rep.fence >= 1u);
    CHECK(kmd.wait_fence({sub_rep.fence, 0u}));

    // Free and verify coalescing back to full aperture.
    CHECK(va.free(ib_va, 16384u));
    CHECK(!va.free(ib_va, 16384u)); // double free rejected
    CHECK(va.free(tex_va, 65536u));
    CHECK(va.free_bytes() == initial_free);
}

void test_ir3_and_metal_state() {
    using namespace snapmetal;
    const ir3::Insn nop_sy = ir3::emit_nop({.sy = true});
    const ir3::Insn end_i = ir3::emit_end();
    const ir3::Insn shpe_i = ir3::emit_shpe();
    CHECK(ir3::decode_category(nop_sy) == ir3::Category::Cat0);
    CHECK((nop_sy & (1ull << 60)) != 0);
    CHECK(((end_i >> 55) & 0xfu) == 0x6u);
    CHECK(((shpe_i >> 55) & 0xfu) == 0x8u && (shpe_i & (1ull << 49)) != 0);

    MetalRenderStateTracker st;
    st.set_pipeline(101u);
    st.set_fragment_buffer(1u, 0x20000000ull, 64u, 128u);
    st.set_fragment_texture(3u, 9001u);
    st.set_fragment_sampler(0u, 42u);

    uint32_t fb = 0, ft = 0, fs = 0;
    const uint32_t g1 = st.consume_dirty_groups(&fb, &ft, &fs);
    CHECK(g1 == (kDirtyPipeline | kDirtyFragmentBuffers | kDirtyFragmentTextures | kDirtySamplers));
    CHECK(fb == (1u << 1));
    CHECK(ft == (1u << 3));
    CHECK(fs == (1u << 0));

    // Repeating identical bindings must produce zero dirty flags.
    st.set_pipeline(101u);
    st.set_fragment_buffer(1u, 0x20000000ull, 64u, 128u);
    st.set_fragment_texture(3u, 9001u);
    st.set_fragment_sampler(0u, 42u);
    CHECK(st.consume_dirty_groups() == 0u);
}

void test_stutter_note_wire_abi() {
    using namespace snapmetal;
    kmd::MockKmdTransport mock;
    const uint64_t ts = 0x0123456789abcdefull;
    CHECK(kmd::send_stutter_event(&mock, ts, 12345u, 0x11u, 0x22u, 0x33u, 0x44u,
                                  /*layer=*/2u, /*ev=*/5u, /*flags=*/1u,
                                  "ci_maskedVariableBlur_affine_extra"));
    const auto notes = mock.mock_notes();
    CHECK(notes.size() == 1u);
    const auto& n = notes[0];
    CHECK(n.kind == 3u);
    CHECK(n.count == 14u);
    CHECK(n.words[0] == 0x89abcdefu);
    CHECK(n.words[1] == 0x01234567u);
    CHECK(n.words[2] == 12345u);
    CHECK(n.words[3] == 0x11u);
    CHECK(n.words[4] == 0x22u);
    CHECK(n.words[5] == 0x33u);
    CHECK(n.words[6] == 0x44u);
    CHECK(n.words[7] == (2u | (5u << 8u) | (1u << 16u)));
    char tag25[25]{};
    std::memcpy(tag25, &n.words[8], 24u);
    CHECK(std::strcmp(tag25, "ci_maskedVariableBlur_af") == 0);
}

} // namespace

int main() {
    test_pm4_headers_and_stream();
    test_gmem_planner_liquid_glass();
    test_kmd_houji_va_and_submit();
    test_ir3_and_metal_state();
    test_stutter_note_wire_abi();

    if (g_failures == 0) {
        std::printf("PASS: all snapmetal M0 tests succeeded.\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "FAILED: %d check(s) failed.\n", g_failures);
    return EXIT_FAILURE;
}
