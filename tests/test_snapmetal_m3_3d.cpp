#include "snapmetal/a750_3d.hpp"
#include "snapmetal/a750_context.hpp"
#include "snapmetal/a750_regs.hpp"
#include "snapmetal/air_frontend.hpp"
#include "snapmetal/ir3_codegen.hpp"
#include "snapmetal/kmd_houji.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

struct ProtectRange {
    uint32_t base;
    uint32_t len;
};

// Exact a730_protect_regs table programmed by HoujiAdrenoA750InitNative.cpp.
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

bool is_protected_reg(uint32_t reg) noexcept {
    for (const auto& r : kProtectTable) {
        if (reg >= r.base && reg <= r.base + r.len) return true;
    }
    return false;
}

void assert_no_protected_pkt4(const uint32_t* words, size_t count) {
    size_t idx = 0;
    while (idx < count) {
        const uint32_t hdr = words[idx++];
        const uint32_t type = hdr >> 28u;
        if (type == 0x4u) {
            const uint32_t base = (hdr >> 8u) & 0x3ffffu;
            const uint32_t n = hdr & 0x7fu;
            CHECK(idx + n <= count);
            for (uint32_t j = 0; j < n; ++j) {
                if (is_protected_reg(base + j)) {
                    std::fprintf(stderr, "CP_PROTECT violation at reg 0x%04x!\n", base + j);
                    std::abort();
                }
            }
            idx += n;
        } else if (type == 0x7u) {
            const uint32_t n = hdr & 0x7fffu;
            CHECK(idx + n <= count);
            idx += n;
        } else {
            CHECK(false);
        }
    }
    CHECK(idx == count);
}

bool contains_pkt7_opcode(const uint32_t* words, size_t count, snapmetal::a750::Pm4Opcode op) {
    size_t idx = 0;
    while (idx < count) {
        const uint32_t hdr = words[idx++];
        const uint32_t type = hdr >> 28u;
        if (type == 0x4u) {
            idx += (hdr & 0x7fu);
        } else if (type == 0x7u) {
            const uint32_t pkt_op = (hdr >> 16u) & 0x7fu;
            if (pkt_op == static_cast<uint32_t>(op)) return true;
            idx += (hdr & 0x7fffu);
        }
    }
    return false;
}

snapmetal::compiler::CompiledShader compile_ir(const char* ll) {
    snapmetal::compiler::SnapModule mod{};
    std::string err;
    CHECK(snapmetal::compiler::AirFrontend::load_from_memory(
        reinterpret_cast<const uint8_t*>(ll), std::strlen(ll), "test.ll", &mod, &err));
    CHECK(!mod.functions.empty());
    snapmetal::compiler::CompiledShader sh{};
    CHECK(snapmetal::compiler::Ir3Codegen::compile(mod.functions.front(), &sh, &err));
    return sh;
}

void test_tpl1_descriptors() {
    using namespace snapmetal;
    a750::Texture2DDesc td{};
    td.gpu_va = 0x100200400ull;
    td.width = 1200;
    td.height = 2670;
    td.pitch_bytes = 1200u * 4u;
    td.mip_levels = 1;
    td.format = gmem::PixelFormat::BGRA8Unorm;
    td.srgb = false;
    td.tile_mode = a750::TileMode::Linear;

    uint32_t tex_dw[16]{};
    a750::encode_tex_descriptor_2d(td, tex_dw);
    CHECK(((tex_dw[0] >> 22u) & 0xffu) == static_cast<uint32_t>(a750::A7xxFormat::Fmt8888Unorm));
    CHECK(((tex_dw[0] >> 30u) & 0x3u) == static_cast<uint32_t>(a750::ColorSwap::Wxyz));
    CHECK((tex_dw[1] & 0x7fffu) == 1200u);
    CHECK(((tex_dw[1] >> 15u) & 0x7fffu) == 2670u);
    CHECK(((tex_dw[2] >> 7u) & 0x3fffffu) == 4800u);
    CHECK((tex_dw[2] >> 29u) == 1u); // A6XX_TEX_2D
    CHECK(tex_dw[4] == 0x00200400u);
    CHECK((tex_dw[5] & 0x1ffffu) == 0x1u);

    a750::SamplerDesc sd{};
    sd.min_filter = a750::TexFilter::Linear;
    sd.mag_filter = a750::TexFilter::Linear;
    sd.wrap_s = a750::TexWrap::ClampToEdge;
    sd.wrap_t = a750::TexWrap::ClampToEdge;
    uint32_t samp_dw[4]{};
    a750::encode_sampler_descriptor(sd, samp_dw);
    CHECK(((samp_dw[0] >> 1u) & 0x3u) == 1u);
    CHECK(((samp_dw[0] >> 3u) & 0x3u) == 1u);
    CHECK(((samp_dw[0] >> 5u) & 0x7u) == 1u);
    CHECK(((samp_dw[0] >> 8u) & 0x7u) == 1u);
}

void test_sysmem_and_gmem_textured_quad_pipeline() {
    using namespace snapmetal;

    static constexpr const char* kVsIr = R"(
%VsOut = type { <4 x float>, <2 x float>, <4 x half> }
define %VsOut @ui_quad_vs(<2 x float> %pos, <2 x float> %uv, float %alpha) {
  %px = extractelement <2 x float> %pos, i32 0
  %py = extractelement <2 x float> %pos, i32 1
  %p0 = insertelement <4 x float> poison, float %px, i32 0
  %p1 = insertelement <4 x float> %p0, float %py, i32 1
  %p2 = insertelement <4 x float> %p1, float 0.0, i32 2
  %p3 = insertelement <4 x float> %p2, float 1.0, i32 3
  %ah = fptrunc float %alpha to half
  %c0 = insertelement <4 x half> <half 1.0, half 1.0, half 1.0, half 1.0>, half %ah, i32 3
  %r0 = insertvalue %VsOut undef, <4 x float> %p3, 0
  %r1 = insertvalue %VsOut %r0, <2 x float> %uv, 1
  %r2 = insertvalue %VsOut %r1, <4 x half> %c0, 2
  ret %VsOut %r2
}
!air.vertex = !{!0}
!0 = !{ptr @ui_quad_vs, !1, !2}
!1 = !{!3, !4}
!2 = !{!5, !6}
!3 = !{!"air.position"}
!4 = !{!"air.vertex_output", i32 0}
!5 = !{!"air.vertex_input", i32 0}
!6 = !{!"air.vertex_input", i32 1}
)";

    static constexpr const char* kFsIr = R"(
declare <4 x half> @air.sample_texture_2d.v4f16(ptr addrspace(2), ptr addrspace(3), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
define <4 x half> @ui_quad_fs(<2 x float> %uv, <4 x half> %tint, ptr addrspace(2) %tex, ptr addrspace(3) %samp) {
  %s = call <4 x half> @air.sample_texture_2d.v4f16(ptr addrspace(2) %tex, ptr addrspace(3) %samp, <2 x float> %uv, i1 false, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)
  %out = fmul <4 x half> %s, %tint
  ret <4 x half> %out
}
!air.fragment = !{!0}
!0 = !{ptr @ui_quad_fs, !1, !2}
!1 = !{!3}
!2 = !{!4, !5}
!3 = !{!"air.render_target", i32 0}
!4 = !{!"air.fragment_input", i32 0}
!5 = !{!"air.fragment_input", i32 1}
)";

    const auto vs = compile_ir(kVsIr);
    const auto fs = compile_ir(kFsIr);

    a750::GraphicsPipelineDesc pipe{};
    pipe.vertex_shader = &vs;
    pipe.fragment_shader = &fs;
    pipe.vs_gpu_va = 0x20001000ull;
    pipe.fs_gpu_va = 0x20002000ull;
    pipe.vertex_attrs[0] = {0u, 0u, 0u, a750::VertexFormat::Float2, false, 0u};
    pipe.vertex_attrs[1] = {1u, 0u, 8u, a750::VertexFormat::Float2, false, 0u};
    pipe.vertex_attr_count = 2u;
    pipe.color_formats[0] = gmem::PixelFormat::BGRA8Unorm;
    pipe.color_blends[0] = {true, 0xfu, a750::BlendFactor::SrcAlpha,
                            a750::BlendFactor::OneMinusSrcAlpha, a750::BlendOp::Add,
                            a750::BlendFactor::One, a750::BlendFactor::OneMinusSrcAlpha,
                            a750::BlendOp::Add};
    pipe.color_target_count = 1u;

    a750::RenderPassTargetDesc pass{};
    pass.width = 1200u;
    pass.height = 2670u;
    pass.colors[0].active = true;
    pass.colors[0].gpu_va = 0x30000000ull;
    pass.colors[0].pitch_bytes = 1200u * 4u;
    pass.colors[0].format = gmem::PixelFormat::BGRA8Unorm;
    pass.colors[0].load = gmem::LoadAction::Clear;
    pass.colors[0].store = gmem::StoreAction::Store;
    pass.colors[0].clear_rgba[0] = 0.06f;
    pass.colors[0].clear_rgba[1] = 0.09f;
    pass.colors[0].clear_rgba[2] = 0.16f;
    pass.colors[0].clear_rgba[3] = 1.0f;

    kmd::MockKmdTransport kmd;
    kmd::AbiDeviceInfo dev_info{};
    CHECK(kmd.get_device_info(&dev_info));

    // 1. Sysmem Direct Render Pass IB
    std::vector<uint32_t> sysmem_ib(4096u, 0u);
    Pm4Stream s(sysmem_ib.data(), sysmem_ib.size());
    CHECK(a750::A750Context::emit_preamble(s, dev_info));
    CHECK(a750::A750GraphicsEncoder::emit_3d_static_init(s));
    CHECK(a750::A750GraphicsEncoder::emit_begin_render_pass_sysmem(s, pass));
    CHECK(a750::A750GraphicsEncoder::emit_bind_pipeline(s, pipe));
    CHECK(a750::A750GraphicsEncoder::emit_set_viewport_scissor(
        s, {0.0f, 0.0f, 1200.0f, 2670.0f, 0.0f, 1.0f}, {0u, 0u, 1200u, 2670u}));
    a750::VertexBufferBinding vb{0u, 0x20010000ull, 64u, 16u};
    CHECK(a750::A750GraphicsEncoder::emit_bind_vertex_buffers(s, &vb, 1u));
    CHECK(a750::A750GraphicsEncoder::emit_bind_fs_textures_samplers(
        s, 0x20020000ull, 1u, 0x20021000ull, 1u));
    CHECK(a750::A750GraphicsEncoder::emit_bind_constants(
        s, compiler::ShaderStage::Vertex, 0u, 0x20022000ull, 1u));
    CHECK(a750::A750GraphicsEncoder::emit_draw(s, a750::PrimitiveTopology::TriangleStrip, 4u));
    CHECK(a750::A750GraphicsEncoder::emit_draw_indexed(
        s, a750::PrimitiveTopology::TriangleList, a750::IndexType::Uint16, 0x20030000ull, 6u));
    CHECK(a750::A750GraphicsEncoder::emit_end_render_pass_sysmem(s));
    CHECK(!s.overflowed());

    assert_no_protected_pkt4(sysmem_ib.data(), s.size_dwords());
    CHECK(contains_pkt7_opcode(sysmem_ib.data(), s.size_dwords(),
                               a750::Pm4Opcode::CP_SKIP_IB2_ENABLE_GLOBAL));
    CHECK(contains_pkt7_opcode(sysmem_ib.data(), s.size_dwords(),
                               a750::Pm4Opcode::CP_SET_VISIBILITY_OVERRIDE));
    CHECK(contains_pkt7_opcode(sysmem_ib.data(), s.size_dwords(),
                               a750::Pm4Opcode::CP_SET_MODE));
    CHECK(contains_pkt7_opcode(sysmem_ib.data(), s.size_dwords(),
                               a750::Pm4Opcode::CP_BLIT));
    CHECK(contains_pkt7_opcode(sysmem_ib.data(), s.size_dwords(),
                               a750::Pm4Opcode::CP_LOAD_STATE6_GEOM));
    CHECK(contains_pkt7_opcode(sysmem_ib.data(), s.size_dwords(),
                               a750::Pm4Opcode::CP_LOAD_STATE6_FRAG));
    CHECK(contains_pkt7_opcode(sysmem_ib.data(), s.size_dwords(),
                               a750::Pm4Opcode::CP_DRAW_INDX_OFFSET));
    bool saw_scale_blit = false;
    for (size_t i = 0; i + 1u < s.size_dwords(); ++i) {
        if (sysmem_ib[i] == pkt7_hdr(a750::Pm4Opcode::CP_BLIT, 1u) &&
            sysmem_ib[i + 1u] == static_cast<uint32_t>(a750::CpBlitOp::Scale)) {
            saw_scale_blit = true;
            break;
        }
    }
    CHECK(saw_scale_blit);

    // Verify critical A750 3D pipeline raster/blend register invariants (sample_mask, front_cw, guardband).
    auto find_reg_last = [&](uint16_t target_reg, uint32_t* out_val) -> bool {
        bool found = false;
        size_t idx = 0;
        const size_t nwords = s.size_dwords();
        while (idx < nwords) {
            const uint32_t hdr = sysmem_ib[idx++];
            const uint32_t type = hdr >> 28u;
            if (type == 0x4u) {
                const uint16_t base = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t j = 0; j < cnt; ++j) {
                    if (base + j == target_reg) {
                        *out_val = sysmem_ib[idx + j];
                        found = true;
                    }
                }
                idx += cnt;
            } else if (type == 0x7u) {
                idx += (hdr & 0x7fffu);
            }
        }
        return found;
    };
    uint32_t reg_val = 0;
    CHECK(find_reg_last(a750::regs::kRbBlendCntl, &reg_val) && ((reg_val >> 16u) == 0xffffu));
    // V34: Metal default frontFacingWinding is MTLWindingClockwise (FRONT_CW bit 2 = 1).
    CHECK(find_reg_last(a750::regs::kGrasSuCntl, &reg_val) && ((reg_val & (1u << 2u)) != 0u));
    CHECK(find_reg_last(a750::regs::kSpPsCntl1, &reg_val) && ((reg_val & 0x300u) == 0x300u));
    CHECK(find_reg_last(a750::regs::kSpPsInitialTexLoadCntl, &reg_val) &&
          ((reg_val & (0x1ffu << 6u)) == (0x1ffu << 6u)) &&
          ((reg_val & (0x1ffu << 16u)) == (0x1ffu << 16u)));
    CHECK(find_reg_last(a750::regs::kGrasClGuardbandClipAdj, &reg_val) &&
          reg_val == (511u | (511u << 10u)));

    std::vector<uint32_t> ccw_ib(512u, 0u);
    Pm4Stream ccws(ccw_ib.data(), ccw_ib.size());
    pipe.front_face = a750::FrontFace::CounterClockwise;
    CHECK(a750::A750GraphicsEncoder::emit_bind_pipeline(ccws, pipe));
    bool saw_ccw_clear = false;
    for (size_t i = 0; i + 1u < ccws.size_dwords(); ++i) {
        if ((ccw_ib[i] >> 28u) == 0x4u && ((ccw_ib[i] >> 8u) & 0x3ffffu) == a750::regs::kGrasSuCntl) {
            saw_ccw_clear = ((ccw_ib[i + 1u] & (1u << 2u)) == 0u);
        }
    }
    CHECK(saw_ccw_clear);

    a750::A7xxFormat chk_fmt{};
    a750::ColorSwap chk_swap{};
    CHECK(a750::map_pixel_format(gmem::PixelFormat::R16Float, &chk_fmt, &chk_swap) &&
          chk_fmt == a750::A7xxFormat::Fmt16Float);
    CHECK(a750::map_pixel_format(gmem::PixelFormat::R16Uint, &chk_fmt, &chk_swap) &&
          chk_fmt == a750::A7xxFormat::Fmt16Uint);
    CHECK(a750::map_pixel_format(gmem::PixelFormat::BGR5A1Unorm, &chk_fmt, &chk_swap) &&
          chk_fmt == a750::A7xxFormat::Fmt5551Unorm && chk_swap == a750::ColorSwap::Wxyz);
    CHECK(a750::map_pixel_format(gmem::PixelFormat::RG32Float, &chk_fmt, &chk_swap) &&
          chk_fmt == a750::A7xxFormat::Fmt3232Float);

    // 2. GMEM Tiled Render Pass IB for 1200x2670 lock screen frame
    gmem::RenderPassConfig gcfg{};
    gcfg.target_width = 1200u;
    gcfg.target_height = 2670u;
    gcfg.colors[0] = {true, gmem::PixelFormat::BGRA8Unorm, gmem::StorageMode::Shared,
                      gmem::LoadAction::Clear, gmem::StoreAction::Store, 1u};
    const gmem::GmemPlan gplan = gmem::GmemPlanner::plan(gcfg);
    CHECK(gplan.valid);
    CHECK(gplan.uses_gmem);

    std::vector<uint32_t> gmem_ib(16384u, 0u);
    Pm4Stream gs(gmem_ib.data(), gmem_ib.size());
    CHECK(a750::A750Context::emit_preamble(gs, dev_info));
    CHECK(a750::A750GraphicsEncoder::emit_3d_static_init(gs));
    CHECK(a750::A750GraphicsEncoder::emit_begin_render_pass_gmem(gs, pass, gplan));
    CHECK(a750::A750GraphicsEncoder::emit_bind_pipeline(gs, pipe));
    CHECK(a750::A750GraphicsEncoder::emit_gmem_tile_pass_begin(gs, pass, gplan, 0u, 0u));
    CHECK(a750::A750GraphicsEncoder::emit_draw(gs, a750::PrimitiveTopology::TriangleStrip, 4u));
    CHECK(a750::A750GraphicsEncoder::emit_gmem_tile_pass_resolve(gs, pass, gplan, 0u, 0u));
    CHECK(a750::A750GraphicsEncoder::emit_end_render_pass_gmem(gs));
    CHECK(!gs.overflowed());
    assert_no_protected_pkt4(gmem_ib.data(), gs.size_dwords());

    std::printf(
        "M3 3D verified: sysmem_ib=%zu dwords, gmem_ib=%zu dwords (bins %ux%u of %ux%u), 0 CP_PROTECT faults\n",
        s.size_dwords(), gs.size_dwords(), gplan.num_bins_x, gplan.num_bins_y, gplan.bin_w,
        gplan.bin_h);

    // 3. Verify Adreno 750 THREAD128 (<=24 vec4) vs THREAD64 (>24 vec4) selection in SP_PS_CNTL_0 & SP_PS_WAVE_CNTL.
    auto check_fs_threadsize = [&](uint32_t full_fp, bool expect_t128) {
        compiler::CompiledShader fs_hi = fs;
        fs_hi.full_reg_footprint = full_fp;
        a750::GraphicsPipelineDesc p = pipe;
        p.fragment_shader = &fs_hi;
        std::vector<uint32_t> buf(512u, 0u);
        Pm4Stream st(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_bind_pipeline(st, p));
        bool saw_cntl0 = false, saw_wave = false;
        uint32_t cntl0_v = 0u, wave_v = 0u;
        size_t i = 0;
        while (i < st.size_dwords()) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                if (reg == a750::regs::kSpPsCntl0 && cnt >= 1u) {
                    saw_cntl0 = true;
                    cntl0_v = buf[i + 1u];
                } else if (reg == a750::regs::kSpPsWaveCntl && cnt >= 1u) {
                    saw_wave = true;
                    wave_v = buf[i + 1u];
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(saw_cntl0 && saw_wave);
        CHECK((cntl0_v & 1u) == 0u); // THREADMODE = MULTI(0), never SINGLE(1)
        CHECK((((cntl0_v >> 20u) & 1u) != 0u) == expect_t128);
        CHECK(((wave_v & 1u) != 0u) == expect_t128);
    };
    check_fs_threadsize(8u, true);
    check_fs_threadsize(24u, true);
    check_fs_threadsize(25u, false);
    check_fs_threadsize(27u, false);

    // 4. Verify 10-bit packed & XR10 format encodings (V2 + V15 A2D hardware fix):
    //    - TPL1 uses FMT6_10_10_10_2_UNORM (0x36) with alpha=ONE (5) swizzle for BGR10XR.
    //    - RB_MRT / SP_PS_MRT / RB_A2D use FMT6_10_10_10_2_UNORM_DEST (0x37),
    //      RB_A2D_BLT_CNTL uses A2D_FLOAT16 (0x3), and SP_A2D_OUTPUT_INFO remaps 0x37 ->
    //      FMT6_16_16_16_16_FLOAT (0x62) with HALF_PRECISION=0 (prevents A750 A2D hang).
    {
        CHECK(a750::map_pixel_format(gmem::PixelFormat::BGR10XR, &chk_fmt, &chk_swap) &&
              chk_fmt == a750::A7xxFormat::Fmt1010102Unorm && chk_swap == a750::ColorSwap::Wxyz);
        CHECK(a750::map_render_target_format(gmem::PixelFormat::BGR10XR, &chk_fmt, &chk_swap) &&
              chk_fmt == a750::A7xxFormat::Fmt1010102UnormDest &&
              chk_swap == a750::ColorSwap::Wxyz);
        CHECK(a750::map_render_target_format(gmem::PixelFormat::RGB10A2Unorm, &chk_fmt, &chk_swap) &&
              chk_fmt == a750::A7xxFormat::Fmt1010102UnormDest &&
              chk_swap == a750::ColorSwap::Wzyx);
        CHECK(a750::map_render_target_format(gmem::PixelFormat::BGR10A2Unorm, &chk_fmt, &chk_swap) &&
              chk_fmt == a750::A7xxFormat::Fmt1010102UnormDest &&
              chk_swap == a750::ColorSwap::Wxyz);
        CHECK(a750::map_pixel_format(gmem::PixelFormat::BGRA10XR, &chk_fmt, &chk_swap) &&
              chk_fmt == a750::A7xxFormat::Fmt16161616Unorm && chk_swap == a750::ColorSwap::Wxyz);

        a750::Texture2DDesc xr_tex{};
        xr_tex.gpu_va = 0x20000000ull;
        xr_tex.width = 300u;
        xr_tex.height = 668u;
        xr_tex.pitch_bytes = 1216u;
        xr_tex.format = gmem::PixelFormat::BGR10XR;
        uint32_t dw[16]{};
        a750::encode_tex_descriptor_2d(xr_tex, dw);
        CHECK(((dw[0] >> 22u) & 0xffu) == static_cast<uint32_t>(a750::A7xxFormat::Fmt1010102Unorm));
        CHECK(((dw[0] >> 30u) & 0x3u) == static_cast<uint32_t>(a750::ColorSwap::Wxyz));
        CHECK(((dw[0] >> 13u) & 0x7u) == 5u); // swiz_w == ONE

        a750::RenderPassTargetDesc xr_pass = pass;
        xr_pass.width = 300u;
        xr_pass.height = 668u;
        xr_pass.colors[0].format = gmem::PixelFormat::BGR10XR;
        xr_pass.colors[0].pitch_bytes = 1216u;
        xr_pass.colors[0].load = gmem::LoadAction::Clear;
        a750::GraphicsPipelineDesc xr_pipe = pipe;
        xr_pipe.color_formats[0] = gmem::PixelFormat::BGR10XR;

        std::vector<uint32_t> xbuf(1024u, 0u);
        Pm4Stream xs(xbuf.data(), xbuf.size());
        CHECK(a750::A750GraphicsEncoder::emit_begin_render_pass_sysmem(xs, xr_pass));
        CHECK(a750::A750GraphicsEncoder::emit_bind_pipeline(xs, xr_pipe));
        bool saw_a2d_blt = false, saw_a2d_out = false, saw_a2d_dst = false, saw_mrt_buf = false,
             saw_sp_mrt = false;
        size_t i = 0u;
        while (i < xs.size_dwords()) {
            const uint32_t hdr = xbuf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && (i + 1u + k) < xs.size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = xbuf[i + 1u + k];
                    if (r == a750::regs::kRbA2dBltCntl) {
                        CHECK(((v >> 8u) & 0xffu) ==
                              static_cast<uint32_t>(a750::A7xxFormat::Fmt1010102UnormDest));
                        CHECK(((v >> 24u) & 0x7u) == static_cast<uint32_t>(a750::A2dIfmt::Float16));
                        saw_a2d_blt = true;
                    } else if (r == a750::regs::kSpA2dOutputInfo) {
                        CHECK((v & 1u) == 0u); // HALF_PRECISION == 0 for 10_10_10_2
                        CHECK(((v >> 1u) & 0x3u) == static_cast<uint32_t>(a750::A2dOutputIfmtType::Float));
                        CHECK(((v >> 3u) & 0xffu) ==
                              static_cast<uint32_t>(a750::A7xxFormat::Fmt16161616Float));
                        saw_a2d_out = true;
                    } else if (r == a750::regs::kRbA2dDestBufferInfo) {
                        CHECK((v & 0xffu) ==
                              static_cast<uint32_t>(a750::A7xxFormat::Fmt1010102UnormDest));
                        CHECK(((v >> 10u) & 0x3u) == static_cast<uint32_t>(a750::ColorSwap::Wxyz));
                        saw_a2d_dst = true;
                    } else if (r == static_cast<uint16_t>(a750::regs::kRbMrtBase + 2u)) {
                        CHECK((v & 0xffu) ==
                              static_cast<uint32_t>(a750::A7xxFormat::Fmt1010102UnormDest));
                        CHECK(((v >> 13u) & 0x3u) == static_cast<uint32_t>(a750::ColorSwap::Wxyz));
                        saw_mrt_buf = true;
                    } else if (r == a750::regs::kSpPsMrtBase) {
                        CHECK((v & 0xffu) ==
                              static_cast<uint32_t>(a750::A7xxFormat::Fmt1010102UnormDest));
                        saw_sp_mrt = true;
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(saw_a2d_blt && saw_a2d_out && saw_a2d_dst && saw_mrt_buf && saw_sp_mrt);

        // Also verify pure integer A2D clear sets Int16 IFMT + Uint IFMT_TYPE cleanly.
        a750::RenderPassTargetDesc ui_pass = pass;
        ui_pass.width = 64u;
        ui_pass.height = 64u;
        ui_pass.colors[0].format = gmem::PixelFormat::RGBA16Uint;
        ui_pass.colors[0].pitch_bytes = 512u;
        ui_pass.colors[0].load = gmem::LoadAction::Clear;
        std::vector<uint32_t> ubuf(512u, 0u);
        Pm4Stream us(ubuf.data(), ubuf.size());
        CHECK(a750::A750GraphicsEncoder::emit_begin_render_pass_sysmem(us, ui_pass));
        bool saw_ui_blt = false, saw_ui_out = false;
        for (size_t j = 0u; j < us.size_dwords();) {
            const uint32_t hdr = ubuf[j];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                if (reg == a750::regs::kRbA2dBltCntl && cnt >= 1u) {
                    CHECK(((ubuf[j + 1u] >> 24u) & 0x7u) == static_cast<uint32_t>(a750::A2dIfmt::Int16));
                    saw_ui_blt = true;
                } else if (reg == a750::regs::kSpA2dOutputInfo && cnt >= 1u) {
                    CHECK((ubuf[j + 1u] & 1u) == 0u);
                    CHECK(((ubuf[j + 1u] >> 1u) & 0x3u) ==
                          static_cast<uint32_t>(a750::A2dOutputIfmtType::Uint));
                    saw_ui_out = true;
                }
                j += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                j += 1u + (hdr & 0x7fffu);
            } else {
                ++j;
            }
        }
        CHECK(saw_ui_blt && saw_ui_out);
    }

    // 5. Verify V3 hardware stencil, DEPTH6_32 (4), Z_READ_ENABLE (bit 6), and A2D depth/stencil clear.
    {
        a750::RenderPassTargetDesc ds_pass = pass;
        ds_pass.width = 256u;
        ds_pass.height = 128u;
        ds_pass.colors[0].load = gmem::LoadAction::Load;
        ds_pass.depth.active = true;
        ds_pass.depth.gpu_va = 0x30000000ull;
        ds_pass.depth.pitch_bytes = 1024u; // 256 * 4
        ds_pass.depth.format = gmem::PixelFormat::Depth32Float_Stencil8;
        ds_pass.depth.load = gmem::LoadAction::Clear;
        ds_pass.depth.clear_depth = 1.0f;
        ds_pass.stencil.active = true;
        ds_pass.stencil.gpu_va = 0x30020000ull;
        ds_pass.stencil.pitch_bytes = 256u; // 256 * 1
        ds_pass.stencil.load = gmem::LoadAction::Clear;
        ds_pass.stencil.clear_stencil = 0x5au;

        a750::GraphicsPipelineDesc ds_pipe = pipe;
        ds_pipe.depth_test_enable = true;
        ds_pipe.depth_write_enable = true;
        ds_pipe.depth_compare = a750::CompareFunc::Less;
        ds_pipe.stencil_test_enable = true;
        ds_pipe.front_stencil = {a750::CompareFunc::Equal, a750::StencilOp::Keep,
                                 a750::StencilOp::Zero, a750::StencilOp::Replace, 0xfeu, 0x7fu};
        ds_pipe.back_stencil = {a750::CompareFunc::NotEqual, a750::StencilOp::IncrClamp,
                                a750::StencilOp::DecrClamp, a750::StencilOp::Invert, 0xfcu, 0x3fu};
        ds_pipe.stencil_front_ref = 0x11u;
        ds_pipe.stencil_back_ref = 0x22u;

        std::vector<uint32_t> dbuf(2048u, 0u);
        Pm4Stream ds_s(dbuf.data(), dbuf.size());
        CHECK(a750::A750GraphicsEncoder::emit_begin_render_pass_sysmem(ds_s, ds_pass));
        CHECK(a750::A750GraphicsEncoder::emit_bind_pipeline(ds_s, ds_pipe));
        CHECK(a750::A750GraphicsEncoder::emit_set_stencil_ref(ds_s, 0x33u, 0x44u));
        CHECK(!ds_s.overflowed());
        assert_no_protected_pkt4(dbuf.data(), ds_s.size_dwords());

        bool saw_z_clear = false, saw_s_clear = false;
        bool saw_gras_zinfo = false, saw_rb_zinfo = false;
        bool saw_s_info = false, saw_s_base = false, saw_z_cntl = false;
        bool saw_s_cntl = false, saw_gras_s = false, saw_s_mask = false, saw_s_wrmask = false;
        uint32_t last_s_ref = 0u;
        uint32_t s_ref_count = 0u;
        size_t i = 0u;
        while (i < ds_s.size_dwords()) {
            const uint32_t hdr = dbuf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                if (reg == a750::regs::kRbA2dDestBufferInfo && cnt >= 1u) {
                    const uint32_t fmt = dbuf[i + 1u] & 0xffu;
                    const uint32_t tm = (dbuf[i + 1u] >> 8u) & 3u;
                    if (fmt == static_cast<uint32_t>(a750::A7xxFormat::Fmt32Float)) {
                        CHECK(tm == 3u); // TILE6_3
                        saw_z_clear = true;
                    }
                    if (fmt == static_cast<uint32_t>(a750::A7xxFormat::Fmt8Unorm)) {
                        CHECK(tm == 3u); // TILE6_3
                        saw_s_clear = true;
                    }
                } else if (reg == a750::regs::kGrasSuDepthBufferInfo && cnt >= 1u) {
                    CHECK(dbuf[i + 1u] == 4u); // DEPTH6_32
                    saw_gras_zinfo = true;
                } else if (reg == a750::regs::kRbDepthBufferInfo && cnt >= 1u) {
                    CHECK(dbuf[i + 1u] == (4u | (3u << 5u))); // DEPTH6_32 | TILE6_3
                    saw_rb_zinfo = true;
                } else if (reg == a750::regs::kRbStencilBufferInfo && cnt >= 1u) {
                    CHECK(dbuf[i + 1u] == (1u | (3u << 2u))); // SEPARATE_STENCIL | TILE6_3
                    saw_s_info = true;
                } else if (reg == a750::regs::kRbStencilBufferBaseLo && cnt >= 2u) {
                    const uint64_t va =
                        static_cast<uint64_t>(dbuf[i + 1u]) | (static_cast<uint64_t>(dbuf[i + 2u]) << 32u);
                    CHECK(va == 0x30020000ull);
                    saw_s_base = true;
                } else if (reg == a750::regs::kRbDepthCntl && cnt >= 1u) {
                    const uint32_t v = dbuf[i + 1u];
                    CHECK((v & 1u) != 0u);          // Z_TEST_ENABLE
                    CHECK((v & 2u) != 0u);          // Z_WRITE_ENABLE
                    CHECK(((v >> 2u) & 7u) == 1u);  // Less
                    CHECK((v & (1u << 6u)) != 0u);  // Z_READ_ENABLE
                    saw_z_cntl = true;
                } else if (reg == a750::regs::kRbStencilCntl && cnt >= 1u) {
                    const uint32_t v = dbuf[i + 1u];
                    CHECK((v & 0x7u) == 0x7u); // STENCIL_ENABLE | STENCIL_ENABLE_BF | STENCIL_READ
                    CHECK(((v >> 8u) & 7u) == static_cast<uint32_t>(a750::CompareFunc::Equal));
                    CHECK(((v >> 11u) & 7u) == static_cast<uint32_t>(a750::StencilOp::Keep));
                    CHECK(((v >> 14u) & 7u) == static_cast<uint32_t>(a750::StencilOp::Replace));
                    CHECK(((v >> 17u) & 7u) == static_cast<uint32_t>(a750::StencilOp::Zero));
                    CHECK(((v >> 20u) & 7u) == static_cast<uint32_t>(a750::CompareFunc::NotEqual));
                    CHECK(((v >> 23u) & 7u) == static_cast<uint32_t>(a750::StencilOp::IncrClamp));
                    CHECK(((v >> 26u) & 7u) == static_cast<uint32_t>(a750::StencilOp::Invert));
                    CHECK(((v >> 29u) & 7u) == static_cast<uint32_t>(a750::StencilOp::DecrClamp));
                    saw_s_cntl = true;
                } else if (reg == a750::regs::kGrasSuStencilCntl && cnt >= 1u) {
                    CHECK(dbuf[i + 1u] == 1u);
                    saw_gras_s = true;
                } else if (reg == a750::regs::kRbStencilMask && cnt >= 1u) {
                    CHECK(dbuf[i + 1u] == (0xfeu | (0xfcu << 8u)));
                    saw_s_mask = true;
                } else if (reg == a750::regs::kRbStencilWriteMask && cnt >= 1u) {
                    CHECK(dbuf[i + 1u] == (0x7fu | (0x3fu << 8u)));
                    saw_s_wrmask = true;
                } else if (reg == a750::regs::kRbStencilRefCntl && cnt >= 1u) {
                    last_s_ref = dbuf[i + 1u];
                    ++s_ref_count;
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(saw_z_clear && saw_s_clear && saw_gras_zinfo && saw_rb_zinfo);
        CHECK(saw_s_info && saw_s_base && saw_z_cntl && saw_s_cntl && saw_gras_s);
        CHECK(saw_s_mask && saw_s_wrmask && s_ref_count == 2u);
        CHECK(last_s_ref == (0x33u | (0x44u << 8u)));
    }

    // 6. Verify V4 SP_PS_CNTL_0 sets LODPIXMASK (bit 23) & PIXLODENABLE (bit 26) when uses_derivs && tex_count==0.
    {
        compiler::CompiledShader fs_deriv = fs;
        fs_deriv.tex_count = 0u;
        fs_deriv.sampler_count = 0u;
        fs_deriv.uses_derivs = true;
        a750::GraphicsPipelineDesc dp = pipe;
        dp.fragment_shader = &fs_deriv;
        std::vector<uint32_t> buf(512u, 0u);
        Pm4Stream st(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_bind_pipeline(st, dp));
        bool saw_cntl0 = false;
        size_t i = 0u;
        while (i < st.size_dwords()) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                if (reg == a750::regs::kSpPsCntl0 && cnt >= 1u) {
                    const uint32_t v = buf[i + 1u];
                    CHECK((v & (1u << 23u)) != 0u); // LODPIXMASK
                    CHECK((v & (1u << 26u)) != 0u); // PIXLODENABLE
                    saw_cntl0 = true;
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(saw_cntl0);
    }

    // 7. Verify V5 VFD_CNTL_1 programs both REGID4VTX[7:0] and REGID4INST[15:8].
    {
        compiler::CompiledShader vs_inst = vs;
        vs_inst.uses_vertex_id = true;
        vs_inst.vertex_id_reg_id = 4u;
        vs_inst.uses_instance_id = true;
        vs_inst.instance_id_reg_id = 9u;
        a750::GraphicsPipelineDesc ip = pipe;
        ip.vertex_shader = &vs_inst;
        std::vector<uint32_t> buf(512u, 0u);
        Pm4Stream st(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_bind_pipeline(st, ip));
        bool saw_vfd1 = false;
        size_t i = 0u;
        while (i < st.size_dwords()) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && (i + 1u + k) < st.size_dwords(); ++k) {
                    if (static_cast<uint16_t>(reg + k) == a750::regs::kVfdCntl1) {
                        const uint32_t v = buf[i + 1u + k];
                        CHECK((v & 0xffu) == 4u);
                        CHECK(((v >> 8u) & 0xffu) == 9u);
                        CHECK(((v >> 16u) & 0xffffu) == 0xfcfcu);
                        saw_vfd1 = true;
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(saw_vfd1);
    }

    // 8. Verify V6 LinearMipLayout (exact Adreno pitch0>>L 64B align), TEX_CONST_3 ARRAY_PITCH,
    //    SamplerDesc MIN_LOD/MAX_LOD/FASTBORDERCOLOREN, and Apple AIR inline sampler decoding.
    {
        // Non-power-of-two 65x33 RGBA8: pitch0 = align(260, 64) = 320;
        // Adreno fdl_pitch(1) = align(320 >> 1, 64) = align(160, 64) = 192 (NOT 128!).
        const a750::LinearMipLayout lay =
            a750::compute_linear_mip_layout(65u, 33u, 1u, 4u, 7u, 2u, 0u);
        CHECK(lay.mip_levels == 7u);
        CHECK(lay.width[0] == 65u && lay.height[0] == 33u && lay.pitch[0] == 320u && lay.offset[0] == 0u);
        CHECK(lay.width[1] == 32u && lay.height[1] == 16u && lay.pitch[1] == 192u);
        CHECK(lay.offset[1] == 320u * 33u);
        CHECK(lay.width[2] == 16u && lay.height[2] == 8u && lay.pitch[2] == 128u);
        CHECK(lay.offset[2] == lay.offset[1] + 192u * 16u);
        CHECK((lay.layer_stride & 4095u) == 0u);
        CHECK(lay.total_bytes == lay.layer_stride * 2u);

        a750::Texture2DDesc td{};
        td.gpu_va = 0x20000000ull;
        td.width = 65u;
        td.height = 33u;
        td.pitch_bytes = lay.pitch[0];
        td.mip_levels = lay.mip_levels;
        td.array_layers = 2u;
        td.array_pitch_bytes = static_cast<uint32_t>(lay.layer_stride);
        uint32_t tdw[16]{};
        a750::encode_tex_descriptor_2d(td, tdw);
        CHECK(((tdw[0] >> 16u) & 0xfu) == 6u); // MIPLVLS = 7 - 1
        CHECK((tdw[3] & 0x7fffffu) == static_cast<uint32_t>(lay.layer_stride >> 12u));

        // Sampler MIN_LOD / MAX_LOD (4.8 ufixed) + FASTBORDERCOLOREN + A6xx/A7xx mipfilter bit 6.
        // Hardware fact: TEX_SAMP_1 bit 6 (`MIPFILTER_LINEAR_FAR`) DISABLES mipmapping and must ONLY be
        // set for NotMipmapped / unnormalized coords — NEVER for trilinear (`mip_linear=true`).
        a750::SamplerDesc sd{};
        sd.mip_linear = true;
        sd.mip_none = false;
        sd.min_lod = 1.5f;
        sd.max_lod = 8.0f;
        sd.wrap_s = a750::TexWrap::ClampToBorder;
        sd.border_color = a750::FastBorderColor::OpaqueWhite;
        uint32_t sdw[4]{};
        a750::encode_sampler_descriptor(sd, sdw);
        CHECK((sdw[0] & 1u) == 1u);                        // MIPFILTER_LINEAR_NEAR = 1 (trilinear)
        CHECK((sdw[1] & (1u << 6u)) == 0u);                // bit 6 = 0 (mipmapping ENABLED!)
        CHECK(((sdw[1] >> 8u) & 0xfffu) == 0x800u);        // MAX_LOD = 8.0
        CHECK(((sdw[1] >> 20u) & 0xfffu) == 0x180u);       // MIN_LOD = 1.5
        CHECK((sdw[2] & (1u << 4u)) != 0u);                // FASTBORDERCOLOREN
        CHECK(((sdw[2] >> 2u) & 0x3u) == 3u);              // A6XX_BORDER_COLOR_1_1_1_1

        // NotMipmapped must set TEX_SAMP_1 bit 6 = 1 and TEX_SAMP_0 bit 0 = 0.
        a750::SamplerDesc sd_nomip{};
        sd_nomip.mip_linear = false;
        sd_nomip.mip_none = true;
        uint32_t sdw_nomip[4]{};
        a750::encode_sampler_descriptor(sd_nomip, sdw_nomip);
        CHECK((sdw_nomip[0] & 1u) == 0u);
        CHECK((sdw_nomip[1] & (1u << 6u)) != 0u);

        // Storage UAV descriptor on RGBA16Float must force MIPLVLS=0, SAMPLES=0, PITCHALIGN=0.
        a750::Texture2DDesc uav_td{};
        uav_td.gpu_va = 0x100000ull;
        uav_td.width = 164u;
        uav_td.height = 70u;
        uav_td.pitch_bytes = 1408u; // 128B aligned (would set PITCHALIGN=1 if not storage UAV)
        uav_td.mip_levels = 5u;
        uav_td.samples = 4u;
        uav_td.format = gmem::PixelFormat::RGBA16Float;
        uav_td.tile_mode = a750::TileMode::Linear;
        uav_td.is_storage_uav = true;
        uint32_t uav_dw[16]{};
        a750::encode_tex_descriptor_2d(uav_td, uav_dw);
        CHECK(((uav_dw[0] >> 16u) & 0xfu) == 0u); // MIPLVLS = 0
        CHECK(((uav_dw[0] >> 20u) & 0x3u) == 0u); // SAMPLES = 0
        CHECK((uav_dw[2] & 0xfu) == 0u);          // PITCHALIGN = 0

        // v81: Storage UAV on 1/2-channel NV12 planes (R8Unorm / RG8Unorm) must emit Mesa identity
        // swizzle {0, 1, 2, 3} instead of sampled ZERO/ONE constants!
        for (const auto pf : {gmem::PixelFormat::R8Unorm, gmem::PixelFormat::RG8Unorm}) {
            a750::Texture2DDesc yuv_uav{};
            yuv_uav.gpu_va = 0x200000ull;
            yuv_uav.width = 1108u;
            yuv_uav.height = 792u;
            yuv_uav.pitch_bytes = 2304u;
            yuv_uav.format = pf;
            yuv_uav.tile_mode = a750::TileMode::Linear;
            yuv_uav.is_storage_uav = true;
            uint32_t ydw[16]{};
            a750::encode_tex_descriptor_2d(yuv_uav, ydw);
            CHECK(((ydw[0] >> 4u) & 0x7u) == 0u);
            CHECK(((ydw[0] >> 7u) & 0x7u) == 1u);
            CHECK(((ydw[0] >> 10u) & 0x7u) == 2u);
            CHECK(((ydw[0] >> 13u) & 0x7u) == 3u);
        }

        // Real Apple AIR inline constexpr sampler words from QuartzCore & RenderBox:
        const a750::SamplerDesc s_trilin = a750::decode_air_inline_sampler(0x007bff0000084a49ull);
        CHECK(s_trilin.normalized_coords && s_trilin.mip_linear && !s_trilin.mip_none && s_trilin.max_lod > 15.0f);
        CHECK(s_trilin.wrap_s == a750::TexWrap::ClampToEdge);
        uint32_t s_trilin_dw[4]{};
        a750::encode_sampler_descriptor(s_trilin, s_trilin_dw);
        CHECK((s_trilin_dw[0] & 1u) == 1u && (s_trilin_dw[1] & (1u << 6u)) == 0u);
        const a750::SamplerDesc s_mipnear = a750::decode_air_inline_sampler(0x007bff0000082a49ull);
        CHECK(s_mipnear.normalized_coords && !s_mipnear.mip_linear && !s_mipnear.mip_none && s_mipnear.max_lod > 15.0f);
        uint32_t s_mipnear_dw[4]{};
        a750::encode_sampler_descriptor(s_mipnear, s_mipnear_dw);
        CHECK((s_mipnear_dw[0] & 1u) == 0u && (s_mipnear_dw[1] & (1u << 6u)) == 0u);
        const a750::SamplerDesc s_pixel = a750::decode_air_inline_sampler(0x007bff0000088a00ull);
        CHECK(!s_pixel.normalized_coords && !s_pixel.mip_linear && s_pixel.mip_none && s_pixel.max_lod == 0.0f);
        uint32_t s_pixel_dw[4]{};
        a750::encode_sampler_descriptor(s_pixel, s_pixel_dw);
        CHECK((s_pixel_dw[1] & (1u << 6u)) != 0u);
        CHECK(s_pixel.wrap_s == a750::TexWrap::ClampToBorder);
        CHECK(s_pixel.border_color == a750::FastBorderColor::TransparentBlack);
        const a750::SamplerDesc s_rep_near = a750::decode_air_inline_sampler(0x007bff0000080092ull);
        CHECK(s_rep_near.normalized_coords && s_rep_near.wrap_s == a750::TexWrap::Repeat);
        CHECK(s_rep_near.min_filter == a750::TexFilter::Nearest);
        CHECK(s_rep_near.mag_filter == a750::TexFilter::Nearest);
    }

    // 9. Verify V9 hardware FrontFacing, fragment depth output, dual-source blending, and VFD formats.
    {
        compiler::CompiledShader vs_v9{};
        vs_v9.stage = compiler::ShaderStage::Vertex;
        vs_v9.instrlen = 2u;
        vs_v9.vfd_inputs.push_back(compiler::IoRegBinding{0u, 0u, 0x3u, false, false, false});
        vs_v9.vfd_inputs.push_back(compiler::IoRegBinding{1u, 4u, 0xfu, false, false, false});
        vs_v9.vpc_outputs.push_back(compiler::IoRegBinding{0u, 0u, 0xfu, false, false, true});

        compiler::CompiledShader fs_v9{};
        fs_v9.stage = compiler::ShaderStage::Fragment;
        fs_v9.instrlen = 2u;
        fs_v9.uses_front_facing = true;
        fs_v9.front_facing_reg_id = 0x10u;
        fs_v9.writes_depth = true;
        fs_v9.depth_out_reg_id = 0x14u;
        fs_v9.color_outputs.push_back(compiler::IoRegBinding{0u, 0x04u, 0xfu, true, false, false});
        fs_v9.color_outputs.push_back(compiler::IoRegBinding{1u, 0x08u, 0xfu, true, false, false});

        a750::GraphicsPipelineDesc pipe{};
        pipe.vertex_shader = &vs_v9;
        pipe.fragment_shader = &fs_v9;
        pipe.vs_gpu_va = 0x100100000ull;
        pipe.fs_gpu_va = 0x100110000ull;
        pipe.vertex_attrs[0] = {0u, 0u, 0u, a750::VertexFormat::Int2, false, 0u};
        pipe.vertex_attrs[1] = {1u, 0u, 8u, a750::VertexFormat::UInt1010102Norm, false, 0u};
        pipe.vertex_attr_count = 2u;
        pipe.color_target_count = 1u;
        pipe.color_formats[0] = gmem::PixelFormat::BGRA8Unorm;
        pipe.color_blends[0].blend_enable = true;
        pipe.color_blends[0].write_mask = 0xfu;
        pipe.color_blends[0].src_rgb = a750::BlendFactor::One;
        pipe.color_blends[0].dst_rgb = a750::BlendFactor::OneMinusSrc1Color;
        pipe.color_blends[0].src_alpha = a750::BlendFactor::One;
        pipe.color_blends[0].dst_alpha = a750::BlendFactor::OneMinusSrc1Alpha;

        uint32_t buf[256]{};
        Pm4Stream pm4(buf, 256u);
        CHECK(a750::A750GraphicsEncoder::emit_bind_pipeline(pm4, pipe));

        uint32_t reg_prog0 = 0u, rb_ps_in = 0u, sp_ps_out_cntl = 0u, rb_ps_out_cntl = 0u;
        uint32_t sp_blend = 0u, rb_blend = 0u, rb_zplane = 0u, sp_out1 = 0u;
        uint32_t vfd0 = 0u, vfd1 = 0u;
        for (size_t i = 0; i < pm4.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint32_t reg = (hdr >> 8u) & 0x3ffffu;
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0; k < cnt && (i + 1u + k) < pm4.size_dwords(); ++k) {
                    const uint32_t r = reg + k;
                    const uint32_t v = buf[i + 1u + k];
                    if (r == a750::regs::kSpRegProgId0) reg_prog0 = v;
                    if (r == a750::regs::kRbPsInputCntl) rb_ps_in = v;
                    if (r == a750::regs::kSpPsOutputCntl) sp_ps_out_cntl = v;
                    if (r == a750::regs::kRbPsOutputCntl) rb_ps_out_cntl = v;
                    if (r == a750::regs::kSpBlendCntl) sp_blend = v;
                    if (r == a750::regs::kRbBlendCntl) rb_blend = v;
                    if (r == a750::regs::kRbDepthPlaneCntl) rb_zplane = v;
                    if (r == a750::regs::kSpPsOutputBase + 1u) sp_out1 = v;
                    if (r == a750::regs::kVfdFetchInstrBase) vfd0 = v;
                    if (r == a750::regs::kVfdFetchInstrBase + 2u) vfd1 = v;
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK((reg_prog0 & 0xffu) == 0x10u);                       // FACEREGID
        CHECK((rb_ps_in & (1u << 2u)) != 0u);                      // FACENESS
        CHECK((sp_ps_out_cntl & 1u) != 0u);                        // DUAL_COLOR_IN_ENABLE
        CHECK(((sp_ps_out_cntl >> 8u) & 0xffu) == 0x14u);          // DEPTH_REGID
        CHECK((rb_ps_out_cntl & 3u) == 3u);                        // DUAL_COLOR_IN_ENABLE | FRAG_WRITES_Z
        CHECK((sp_blend & (1u << 9u)) != 0u);                      // DUAL_COLOR_IN_ENABLE
        CHECK((rb_blend & (1u << 9u)) != 0u);                      // DUAL_COLOR_IN_ENABLE
        CHECK(rb_zplane == 1u);                                    // LATE_Z when writes_depth
        CHECK(sp_out1 == (0x08u | (1u << 8u)));                    // SP_PS_OUTPUT[1] = hr2.x
        CHECK(((vfd0 >> 20u) & 0xffu) == static_cast<uint32_t>(a750::A7xxFormat::Fmt3232Sint));
        CHECK((vfd0 & (1u << 30u)) != 0u);                         // A6XX_VFD_DECODE_INSTR_UNK30
        CHECK((vfd0 & (1u << 31u)) == 0u);                         // Int2 is integer (FLOAT=0)
        CHECK(((vfd1 >> 20u) & 0xffu) == static_cast<uint32_t>(a750::A7xxFormat::Fmt1010102Unorm));
        CHECK((vfd1 & (1u << 30u)) != 0u);                         // A6XX_VFD_DECODE_INSTR_UNK30
        CHECK((vfd1 & (1u << 31u)) != 0u);                         // UInt1010102Norm is float (FLOAT=1)
    }

    // 10. Verify V10 3D texture linear layout (4 KiB per-Z-slice stride) and A6XX_TEX_3D descriptor.
    //     V34: linear pitch aligns to max(64, 16 * cpp) = 128 B for cpp=8 (safe for 16x4 GMEM store).
    {
        const a750::LinearMipLayout lay3d =
            a750::compute_linear_mip_layout(17u, 17u, 17u, 8u, 1u, 1u, 0u, true);
        CHECK(lay3d.pitch[0] == 256u);                             // align(17*8=136, max(64, 16*8)=128)
        CHECK((lay3d.slice_stride[0] & 4095u) == 0u);              // 4 KiB aligned per Z slice
        CHECK(lay3d.slice_stride[0] == 8192u);                     // align(256*20=5120, 4096)
        CHECK(lay3d.level_bytes[0] == 8192u * 17u);

        a750::Texture2DDesc td3d{};
        td3d.gpu_va = 0x30000000ull;
        td3d.width = 17u;
        td3d.height = 17u;
        td3d.depth = 17u;
        td3d.is_3d = true;
        td3d.pitch_bytes = lay3d.pitch[0];
        td3d.mip_levels = 1u;
        td3d.format = gmem::PixelFormat::RGBA16Float;
        td3d.array_pitch_bytes = static_cast<uint32_t>(lay3d.slice_stride[0]);
        uint32_t dw[16]{};
        a750::encode_tex_descriptor_2d(td3d, dw);
        CHECK((dw[2] >> 29u) == 3u);                               // A6XX_TEX_3D (3, not 2=CUBE)
        CHECK((dw[3] & 0x7fffffu) == 2u);                          // 8192 >> 12
        CHECK(((dw[5] >> 17u) & 0x1fffu) == 17u);                  // DEPTH = 17
    }

    // 11. Verify V12 fixes: RB_INTERP_CNTL.INTERP_EN on fragcoord-only FS,
    //     CacheInvalidate7 on render pass end, and PRIMITIVE_RESTART + VPC_PC_CNTL on indexed strips.
    {
        compiler::CompiledShader fc_fs = fs;
        fc_fs.uses_bary = false;
        fc_fs.vpc_inputs.clear();
        fc_fs.uses_fragcoord = true;
        fc_fs.fragcoord_reg_id = 4u;
        fc_fs.uses_front_facing = true;
        fc_fs.front_facing_reg_id = 8u;
        a750::GraphicsPipelineDesc p = pipe;
        p.fragment_shader = &fc_fs;
        std::vector<uint32_t> buf(512u, 0u);
        Pm4Stream st(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_bind_pipeline(st, p));
        CHECK(a750::A750GraphicsEncoder::emit_draw_indexed(
            st, a750::PrimitiveTopology::TriangleStrip, a750::IndexType::Uint16,
            0x40000000ull, 6u, 1u, 0, 0u));
        CHECK(a750::A750GraphicsEncoder::emit_end_render_pass_sysmem(st));

        uint32_t rb_interp = 0u, gras_interp = 0u, pc_cntl = 0u, vpc_pc_cntl = 0u, restart_idx = 0u;
        bool saw_inv7 = false;
        size_t i = 0;
        while (i < st.size_dwords()) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                if (cnt >= 1u) {
                    if (reg == a750::regs::kRbInterpCntl) rb_interp = buf[i + 1u];
                    if (reg == a750::regs::kGrasClInterpCntl) gras_interp = buf[i + 1u];
                    if (reg == a750::regs::kPcCntl) pc_cntl = buf[i + 1u];
                    if (reg == a750::regs::kVpcPcCntl) vpc_pc_cntl = buf[i + 1u];
                    if (reg == a750::regs::kPcRestartIndex) restart_idx = buf[i + 1u];
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u &&
                    (buf[i + 1u] & 0xffu) == static_cast<uint32_t>(a750::A7xxEvent::CacheInvalidate7)) {
                    saw_inv7 = true;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK((rb_interp & (1u << 10u)) == 0u);     // INTERP_EN=0 when uses_bary=false (fragcoord-only)
        CHECK((rb_interp & (0x3u << 6u)) != 0u);    // COORD_MASK=0x3
        CHECK((gras_interp & (1u << 10u)) != 0u);   // A740+ FACENESS bit in GRAS_CL_INTERP_CNTL
        CHECK(pc_cntl == 1u);                       // PRIMITIVE_RESTART=1
        CHECK(vpc_pc_cntl == 1u);                   // A7XX VPC_PC_CNTL mirrored
        CHECK(restart_idx == 0xffffu);              // UInt16 restart index
        CHECK(saw_inv7);                            // CacheInvalidate7 emitted at pass end
    }
}

void test_v16_rasterizer_inactive_mrt_and_tile3_pitchalign() {
    using namespace snapmetal;

    // 1. TILE6_3 TPL1 PITCHALIGN[3:0] encoding (1bpp=1, 4bpp=2, 8bpp=3, 16bpp=4).
    auto check_pitchalign = [](gmem::PixelFormat fmt, uint32_t expected) {
        a750::Texture2DDesc td{};
        td.gpu_va = 0x200000000ull;
        td.width = 128u;
        td.height = 128u;
        td.pitch_bytes = 512u;
        td.format = fmt;
        td.tile_mode = a750::TileMode::Tile3;
        uint32_t raw[16]{};
        a750::encode_tex_descriptor_2d(td, raw);
        CHECK((raw[0] & 0x3u) == 3u);          // TILE_MODE = TILE6_3
        CHECK((raw[2] & 0xfu) == expected);    // PITCHALIGN
    };
    check_pitchalign(gmem::PixelFormat::R8Unorm, 1u);
    check_pitchalign(gmem::PixelFormat::BGRA8Unorm, 2u);
    check_pitchalign(gmem::PixelFormat::RGBA16Float, 3u);
    check_pitchalign(gmem::PixelFormat::RGBA32Float, 4u);

    // 2. emit_rasterizer_state emits GRAS_SU_CNTL + A7XX GRAS_CL_CNTL (clip vs clamp).
    {
        std::vector<uint32_t> buf(64u, 0u);
        Pm4Stream st(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_rasterizer_state(
            st, a750::CullMode::Back, a750::FrontFace::CounterClockwise, false));
        CHECK(a750::A750GraphicsEncoder::emit_rasterizer_state(
            st, a750::CullMode::Front, a750::FrontFace::Clockwise, true));
        CHECK(a750::A750GraphicsEncoder::emit_rasterizer_state(
            st, a750::CullMode::None, a750::FrontFace::Clockwise, false, false, false, false));
        std::vector<uint32_t> su_vals, cl_vals;
        for (size_t i = 0u; i < st.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                if (cnt >= 1u) {
                    if (reg == a750::regs::kGrasSuCntl) su_vals.push_back(buf[i + 1u]);
                    if (reg == a750::regs::kGrasClCntl) cl_vals.push_back(buf[i + 1u]);
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(su_vals.size() == 3u);
        CHECK(cl_vals.size() == 3u);
        CHECK((su_vals[0] & 0x7u) == 0x2u);          // CULL_BACK, CCW
        CHECK((su_vals[1] & 0x7u) == (0x1u | 0x4u)); // CULL_FRONT, CW
        CHECK((cl_vals[0] & ((1u << 1u) | (1u << 2u))) == 0u); // ZNEAR/ZFAR clip enabled
        CHECK((cl_vals[1] & ((1u << 1u) | (1u << 2u))) == ((1u << 1u) | (1u << 2u))); // clamp
        CHECK((cl_vals[0] & (1u << 5u)) != 0u);      // Z_CLAMP_ENABLE
        CHECK((cl_vals[0] & ((1u << 0u) | (1u << 8u) | (1u << 9u))) == 0u); // VP xform enabled
        CHECK((cl_vals[2] & ((1u << 0u) | (1u << 8u) | (1u << 9u))) ==
              ((1u << 0u) | (1u << 8u) | (1u << 9u))); // CLIP|VP_XFORM|PERSP_DIV disabled
    }

    // 3. Inactive lower MRT slot (< active_rt_end) clears RB_MRT[0].BUF_INFO to 0.
    {
        a750::RenderPassTargetDesc rp{};
        rp.width = 64u;
        rp.height = 64u;
        rp.colors[0].active = false;
        rp.colors[1].active = true;
        rp.colors[1].gpu_va = 0x200100000ull;
        rp.colors[1].pitch_bytes = 256u;
        rp.colors[1].format = gmem::PixelFormat::BGRA8Unorm;
        rp.colors[1].load = gmem::LoadAction::Load;

        std::vector<uint32_t> buf(512u, 0u);
        Pm4Stream st(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_begin_render_pass_sysmem(st, rp));
        uint32_t mrt0_info = 0xffffffffu;
        uint32_t mrt1_info = 0u;
        for (size_t i = 0u; i < st.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                if (cnt >= 1u) {
                    if (reg == static_cast<uint16_t>(a750::regs::kRbMrtBase + 2u))
                        mrt0_info = buf[i + 1u];
                    if (reg == static_cast<uint16_t>(a750::regs::kRbMrtBase + 8u + 2u))
                        mrt1_info = buf[i + 1u];
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(mrt0_info == 0u);
        CHECK(mrt1_info != 0u);
    }

    // 4. A7XX RB_DEPTH_CNTL.Z_CLAMP_ENABLE (bit 5) set when depth test active.
    {
        a750::GraphicsPipelineDesc ds{};
        ds.depth_test_enable = true;
        ds.depth_write_enable = true;
        ds.depth_compare = a750::CompareFunc::LessEqual;
        std::vector<uint32_t> buf(128u, 0u);
        Pm4Stream st(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_depth_stencil_state(st, ds));
        uint32_t z_cntl = 0u;
        for (size_t i = 0u; i < st.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                if (reg == a750::regs::kRbDepthCntl && cnt >= 1u) z_cntl = buf[i + 1u];
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK((z_cntl & (1u << 5u)) != 0u);
    }
}

void test_v18_point_line_psize_and_compute_lm_regs() {
    using namespace snapmetal;

    // 1. Static 3D init must program GRAS_SU_POINT_MINMAX, GRAS_SU_POINT_SIZE, GRAS_LRZ_PS_INPUT_CNTL.
    {
        std::vector<uint32_t> buf(256u, 0u);
        Pm4Stream st(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_3d_static_init(st));
        uint32_t pt_minmax = 0u, pt_size = 0u, lrz_ps = 0xffffffffu;
        for (size_t i = 0u; i < st.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < st.size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = buf[i + 1u + k];
                    if (r == a750::regs::kGrasSuPointMinmax) pt_minmax = v;
                    if (r == a750::regs::kGrasSuPointSize) pt_size = v;
                    if (r == a750::regs::kGrasLrzPsInputCntl) lrz_ps = v;
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(pt_minmax == 0xffc00001u);
        CHECK(pt_size == 0x0010u);
        CHECK(lrz_ps == 0u);
    }

    // 2. emit_rasterizer_state must program GRAS_SU_CNTL.LINEHALFWIDTH = 2 (0.5px half = 1.0px line).
    {
        std::vector<uint32_t> buf(64u, 0u);
        Pm4Stream st(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_rasterizer_state(
            st, a750::CullMode::None, a750::FrontFace::CounterClockwise, false));
        uint32_t su_cntl = 0u;
        for (size_t i = 0u; i < st.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                if (reg == a750::regs::kGrasSuCntl && cnt >= 1u) su_cntl = buf[i + 1u];
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(((su_cntl >> 3u) & 0x7fu) == 2u);
    }

    // 3. VS with is_point_size output must wire VPC_VS_CNTL.PSIZELOC and PC_VS_CNTL.PSIZE.
    {
        compiler::CompiledShader vs{};
        vs.name = "psize_vs";
        vs.stage = compiler::ShaderStage::Vertex;
        vs.instrlen = 1u;
        vs.full_reg_footprint = 2u;
        vs.vpc_outputs.push_back(compiler::IoRegBinding{0u, 0u, 0xfu, false, false, true, false});
        vs.vpc_outputs.push_back(compiler::IoRegBinding{254u, 4u, 0x1u, false, false, false, true});

        compiler::CompiledShader fs{};
        fs.name = "psize_fs";
        fs.stage = compiler::ShaderStage::Fragment;
        fs.instrlen = 1u;
        fs.full_reg_footprint = 1u;
        fs.color_outputs.push_back(compiler::IoRegBinding{0u, 0u, 0xfu, false, false, false, false});

        a750::GraphicsPipelineDesc pipe{};
        pipe.vertex_shader = &vs;
        pipe.fragment_shader = &fs;
        pipe.vs_gpu_va = 0x100001000ull;
        pipe.fs_gpu_va = 0x100002000ull;
        pipe.pvt_mem_gpu_va = 0x100003000ull;
        pipe.color_target_count = 1u;
        pipe.color_formats[0] = gmem::PixelFormat::BGRA8Unorm;
        pipe.color_blends[0].write_mask = 0xfu;

        std::vector<uint32_t> buf(512u, 0u);
        Pm4Stream st(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_bind_pipeline(st, pipe));
        uint32_t vpc_vs = 0u, pc_vs = 0u;
        for (size_t i = 0u; i < st.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < st.size_dwords(); ++k) {
                    if (reg + k == a750::regs::kVpcVsCntl) vpc_vs = buf[i + 1u + k];
                    if (reg + k == a750::regs::kPcVsCntl) pc_vs = buf[i + 1u + k];
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK((vpc_vs & 0xffu) == 5u);             // STRIDE_IN_VPC = 4 (pos) + 1 (psize)
        CHECK(((vpc_vs >> 8u) & 0xffu) == 0u);     // POSITIONLOC = 0
        CHECK(((vpc_vs >> 16u) & 0xffu) == 4u);    // PSIZELOC = 4
        CHECK((pc_vs & (1u << 8u)) != 0u);         // PC_VS_CNTL.PSIZE = 1
    }

    // 4. Compute dispatch with local_id, workgroup_id, and shared_mem_bytes programs
    //    SP_CS_WIE_CNTL_0 and SP_CS_CNTL_1.SHARED_SIZE.
    {
        a750::ComputeDispatchDesc cd{};
        cd.shader_iova = 0x200001000ull;
        cd.shader_instrlen = 2u;
        cd.full_reg_footprint = 8u;
        cd.local_id_reg_id = 0x00u;
        cd.workgroup_id_reg_id = 0xc0u;
        cd.shared_mem_bytes = 4096u; // 4 KiB -> SHARED_SIZE = 3
        cd.groups_x = 4u;
        cd.local_x = 16u;

        std::vector<uint32_t> buf(256u, 0u);
        Pm4Stream st(buf.data(), buf.size());
        CHECK(a750::A750Context::emit_compute_dispatch(st, cd));
        uint32_t wie0 = 0u, cs_cntl1 = 0u;
        for (size_t i = 0u; i < st.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < st.size_dwords(); ++k) {
                    if (reg + k == a750::regs::kSpCsWieCntl0) wie0 = buf[i + 1u + k];
                    if (reg + k == a750::regs::kSpCsCntl1) cs_cntl1 = buf[i + 1u + k];
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK((wie0 & 0xffu) == 0xc0u);            // WGIDCONSTID = r48.x
        CHECK(((wie0 >> 24u) & 0xffu) == 0x00u);   // LOCALIDREGID = r0.x
        CHECK((cs_cntl1 & 0x1fu) == 3u);           // SHARED_SIZE = 4 KiB - 1
    }

    // 5. V18.2: 64x16x1 (1024-thread) barrier workgroup selects THREAD128 consistently across
    //    SP_CS_CNTL_0, SP_CS_WIE_CNTL_1, SP_CS_WGE_CNTL, clears SP_PS_WAVE_CNTL, and avoids
    //    FD750 round_robin_errata (COMPUTERRMODEEN=0).
    {
        a750::ComputeDispatchDesc cd{};
        cd.shader_iova = 0x200002000ull;
        cd.shader_instrlen = 13u;
        cd.full_reg_footprint = 6u;
        cd.half_reg_footprint = 11u;
        cd.branchstack = 8u;
        cd.local_id_reg_id = 0x00u;
        cd.workgroup_id_reg_id = 0xc0u;
        cd.shared_mem_bytes = 16384u; // 16 KiB -> SHARED_SIZE = 15
        cd.groups_x = 1u;
        cd.groups_y = 2u;
        cd.groups_z = 1u;
        cd.local_x = 64u;
        cd.local_y = 16u;
        cd.local_z = 1u;

        const a750::ComputeWavePlan plan = a750::plan_compute_waves(cd);
        CHECK(plan.use_thread128);
        CHECK(plan.waves_per_wg == 8u);
        CHECK(plan.max_waves == 16u);
        CHECK(plan.schedulable_for_barrier);

        std::vector<uint32_t> buf(256u, 0u);
        Pm4Stream st(buf.data(), buf.size());
        CHECK(a750::A750Context::emit_compute_dispatch(st, cd));
        uint32_t cs_cntl0 = 0u, cs_cntl1 = 0u, wie1 = 0u, wge = 0u, ps_wave = 0xffffffffu;
        uint32_t sp_mode = 0u, tpl1_mode = 0u, bool_cf = 0xffffffffu;
        uint32_t ps_instrlen_before = 0u, ps_instrlen_after = 0u;
        bool saw_debug_label = false;
        for (size_t i = 0u; i < st.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < st.size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = buf[i + 1u + k];
                    if (r == a750::regs::kSpCsCntl0) cs_cntl0 = v;
                    if (r == a750::regs::kSpCsCntl1) cs_cntl1 = v;
                    if (r == a750::regs::kSpCsBooleanCfMask) bool_cf = v;
                    if (r == a750::regs::kSpCsWieCntl1) wie1 = v;
                    if (r == a750::regs::kSpCsWgeCntl) wge = v;
                    if (r == a750::regs::kSpPsWaveCntl) ps_wave = v;
                    if (r == a750::regs::kSpModeCntl) sp_mode = v;
                    if (r == a750::regs::kTpl1ModeCntl) tpl1_mode = v;
                    if (r == a750::regs::kSpPsInstrSize) {
                        if (!saw_debug_label) ps_instrlen_before = v;
                        else ps_instrlen_after = v;
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t op = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (op == static_cast<uint8_t>(a750::Pm4Opcode::CP_EVENT_WRITE7) &&
                    cnt >= 1u && i + 1u < st.size_dwords() &&
                    (buf[i + 1u] & 0xffu) == static_cast<uint32_t>(a750::A7xxEvent::DebugLabel)) {
                    saw_debug_label = true;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(saw_debug_label);                            // Context roll for MR !19023 erratum
        CHECK(ps_instrlen_before == 13u);                  // SP_PS_INSTR_SIZE = CS instrlen (ctx A)
        CHECK(ps_instrlen_after == 13u);                   // SP_PS_INSTR_SIZE = CS instrlen (ctx B)
        CHECK(sp_mode == (2u << 1u));                      // SP_MODE_CNTL = ISAMMODE_GL
        CHECK(tpl1_mode == (2u | (1u << 7u)));             // TPL1_MODE_CNTL = ISAMMODE_GL | DESTDATATYPEOVERRIDE
        CHECK(bool_cf == 0u);                              // SP_CS_BOOLEAN_CF_MASK = 0
        CHECK(ps_wave == 0u);                              // SP_PS_WAVE_CNTL = THREAD64 before CS
        CHECK((cs_cntl0 & 1u) == 0u);                      // THREADMODE = MULTI(0) (1=SINGLE deadlocks bar.g!)
        CHECK(((cs_cntl0 >> 7u) & 0x3fu) == 6u);           // FULLREGFOOTPRINT = 6
        CHECK(((cs_cntl0 >> 13u) & 0x7fu) == 8u);          // BRANCHSTACK = 8
        CHECK((cs_cntl0 & (1u << 20u)) != 0u);             // SP_CS_CNTL_0.THREAD128
        CHECK((cs_cntl0 & (1u << 22u)) == 0u);             // COMPUTERRMODEEN = 0 (round_robin_errata)
        CHECK((wie1 & (1u << 8u)) != 0u);                  // SP_CS_WIE_CNTL_1.THREAD128
        CHECK((wie1 & (1u << 9u)) == 0u);                  // THREADSIZE_SCALAR = 0
        CHECK((wie1 & (1u << 15u)) != 0u);                 // WORKITEMRASTORDER_TILED
        CHECK((wge & (1u << 9u)) != 0u);                   // SP_CS_WGE_CNTL.THREAD128
        CHECK((wge & (1u << 11u)) != 0u);                  // WORKGROUPRASTORDERZFIRSTEN
        CHECK(((wge >> 20u) & 0x3fu) == 4u);               // WGTILEWIDTH = 4
        CHECK(((wge >> 26u) & 0x3fu) == 3u);               // WGTILEHEIGHT = 3 (local_y=16 % 8 == 0)
        CHECK((cs_cntl1 & 0x1fu) == 15u);                  // SHARED_SIZE = 16 KiB - 1

        // V18.3: 32 KiB shared memory encodes SHARED_SIZE = 31 (never 0).
        {
            a750::ComputeDispatchDesc cd32 = cd;
            cd32.shared_mem_bytes = 32768u;
            std::vector<uint32_t> b32(256u, 0u);
            Pm4Stream s32(b32.data(), b32.size());
            CHECK(a750::A750Context::emit_compute_dispatch(s32, cd32));
            uint32_t c1_32 = 0u;
            for (size_t i = 0u; i < s32.size_dwords();) {
                const uint32_t hdr = b32[i];
                if ((hdr >> 28u) == 4u) {
                    const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && i + 1u + k < s32.size_dwords(); ++k) {
                        if (reg + k == a750::regs::kSpCsCntl1) c1_32 = b32[i + 1u + k];
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    i += 1u + (hdr & 0x7fffu);
                } else {
                    ++i;
                }
            }
            CHECK((c1_32 & 0x1fu) == 31u);
        }

        // Unschedulable 1024-thread barrier dispatch (fl=16 => max 12 THREAD64 / 6 THREAD128 waves)
        // must be flagged unschedulable before hardware submission.
        cd.full_reg_footprint = 16u;
        const a750::ComputeWavePlan bad_plan = a750::plan_compute_waves(cd);
        CHECK(!bad_plan.schedulable_for_barrier);
    }
}

void test_v199_mrt_unused_slot_crossbar_and_branchstack() {
    using namespace snapmetal;
    compiler::CompiledShader vs{};
    vs.stage = compiler::ShaderStage::Vertex;
    vs.instrlen = 2u;
    vs.full_reg_footprint = 2u;
    vs.branchstack = 99u; // Must clamp to 62 (6-bit [18:13] max even), never 64 overflow.
    vs.vpc_outputs.push_back(compiler::IoRegBinding{0u, 0u, 0xfu, false, false, true});

    // Simulate RenderBox primitive_image_fragment with s1 & 0x8000 on an MRT=3 render pass:
    // FS outputs ONLY slots 1 and 2 (slot 0 is unused 0xfc!), while pipeline has blend enabled
    // on all 3 MRTs (and even a Src1 dual-source blend factor on slot 0).
    compiler::CompiledShader fs{};
    fs.stage = compiler::ShaderStage::Fragment;
    fs.instrlen = 2u;
    fs.full_reg_footprint = 4u;
    fs.branchstack = 99u;
    fs.color_outputs.push_back(compiler::IoRegBinding{1u, 0x04u, 0xfu, true, false, false});
    fs.color_outputs.push_back(compiler::IoRegBinding{2u, 0x08u, 0xfu, true, false, false});

    a750::GraphicsPipelineDesc pipe{};
    pipe.vertex_shader = &vs;
    pipe.fragment_shader = &fs;
    pipe.vs_gpu_va = 0x100200000ull;
    pipe.fs_gpu_va = 0x100210000ull;
    pipe.color_target_count = 3u;
    for (uint32_t i = 0u; i < 3u; ++i) {
        pipe.color_formats[i] = gmem::PixelFormat::BGRA8Unorm;
        pipe.color_srgb[i] = true;
        pipe.color_blends[i].blend_enable = true;
        pipe.color_blends[i].write_mask = 0xfu;
    }
    pipe.color_blends[0].dst_rgb = a750::BlendFactor::OneMinusSrc1Color;

    std::vector<uint32_t> buf(512u, 0u);
    Pm4Stream st(buf.data(), buf.size());
    CHECK(a750::A750GraphicsEncoder::emit_bind_pipeline(st, pipe));

    uint32_t vs_cntl0 = 0u, ps_cntl0 = 0u;
    uint32_t sp_out[3]{0xffu, 0xffu, 0xffu};
    uint32_t rb_mrt_ctrl[3]{0xffu, 0xffu, 0xffu};
    uint32_t ps_mask = 0u, sp_blend = 0u, rb_blend = 0u, sp_srgb = 0u, rb_srgb = 0u;
    for (size_t i = 0u; i < st.size_dwords();) {
        const uint32_t hdr = buf[i];
        if ((hdr >> 28u) == 4u) {
            const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
            const uint32_t cnt = hdr & 0x7fu;
            for (uint32_t k = 0u; k < cnt && i + 1u + k < st.size_dwords(); ++k) {
                const uint16_t r = static_cast<uint16_t>(reg + k);
                const uint32_t v = buf[i + 1u + k];
                if (r == a750::regs::kSpVsCntl0) vs_cntl0 = v;
                if (r == a750::regs::kSpPsCntl0) ps_cntl0 = v;
                if (r == a750::regs::kSpPsOutputMask) ps_mask = v;
                if (r == a750::regs::kSpBlendCntl) sp_blend = v;
                if (r == a750::regs::kRbBlendCntl) rb_blend = v;
                if (r == a750::regs::kSpSrgbCntl) sp_srgb = v;
                if (r == a750::regs::kRbSrgbCntl) rb_srgb = v;
                for (uint32_t m = 0u; m < 3u; ++m) {
                    if (r == static_cast<uint16_t>(a750::regs::kSpPsOutputBase + m)) sp_out[m] = v;
                    if (r == static_cast<uint16_t>(a750::regs::kRbMrtBase + m * 8u)) rb_mrt_ctrl[m] = v;
                }
            }
            i += 1u + cnt;
        } else if ((hdr >> 28u) == 7u) {
            i += 1u + (hdr & 0x7fffu);
        } else {
            ++i;
        }
    }
    CHECK(((vs_cntl0 >> 13u) & 0x3fu) == 62u); // 6-bit branchstack capped at 62, never 64->0 overflow
    CHECK(((ps_cntl0 >> 13u) & 0x3fu) == 62u);
    CHECK(sp_out[0] == 0xfcu);                 // Unused slot 0 exported as kUnusedRegId
    CHECK(sp_out[1] == (0x04u | (1u << 8u)));
    CHECK(sp_out[2] == (0x08u | (1u << 8u)));
    CHECK(rb_mrt_ctrl[0] == 0u);               // Unused slot 0 has RB_MRT[0].CONTROL == 0
    CHECK(rb_mrt_ctrl[1] == (0x3u | (0xfu << 7u)));
    CHECK(rb_mrt_ctrl[2] == (0x3u | (0xfu << 7u)));
    CHECK(ps_mask == 0x0ff0u);                 // Only slots 1 & 2 enabled
    CHECK((sp_blend & 0x7u) == 0x6u);          // Blend bit 0 cleared; bits 1 & 2 set
    CHECK((sp_blend & (1u << 9u)) == 0u);      // Dual-src blend disabled when slot 0 unused
    CHECK((rb_blend & 0x7u) == 0x6u);
    CHECK((rb_blend & (1u << 9u)) == 0u);
    CHECK(sp_srgb == 0x6u);
    CHECK(rb_srgb == 0x6u);
}

void test_v1912_a750_uche_sync_lrz_and_active_mrt_count() {
    using namespace snapmetal;
    // 1. Preamble must synchronize BR/BV threads (SYNC_THREADS|CONCURRENT_BIN_DISABLE|BR)
    //    and preserve UCHE_CACHE_WAYS bit 23 (0x00800000) programmed by Houji A750 KMD.
    {
        kmd::AbiDeviceInfo info{};
        std::vector<uint32_t> buf(512u, 0u);
        Pm4Stream st(buf.data(), buf.size());
        CHECK(a750::A750Context::emit_preamble(st, info));
        bool saw_tc = false;
        uint32_t tc_word = 0u;
        bool saw_uche = false;
        uint32_t uche_val = 0u;
        for (size_t i = 0u; i < st.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < st.size_dwords(); ++k) {
                    if (static_cast<uint16_t>(reg + k) == a750::regs::kUcheCacheWays) {
                        saw_uche = true;
                        uche_val = buf[i + 1u + k];
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint32_t op = (hdr >> 16u) & 0x7fu;
                const uint32_t cnt = hdr & 0x7fffu;
                if (op == static_cast<uint32_t>(a750::Pm4Opcode::CP_THREAD_CONTROL) && cnt >= 1u) {
                    saw_tc = true;
                    tc_word = buf[i + 1u];
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(saw_tc);
        CHECK(tc_word == ((1u << 31u) | (1u << 27u) | 1u));
        CHECK(saw_uche);
        CHECK(uche_val == 0x00800000u);
    }

    // 2. 3-MRT pipeline where only RT0 has non-zero write_mask (like iconservicesagent p4/p15):
    //    - SP_PS_OUTPUT_MASK & RB_PS_OUTPUT_MASK match all FS-exported outputs (slots 0 & 1 = 0xff)
    //    - SP_PS_MRT_CNTL & RB_PS_MRT_CNTL match rt_count (3) & SP_PS_MRT[0..2] match RT formats
    //    - RB_MRT[1..2].CONTROL == 0 (blend=0, write_mask=0) enforces write_mask=0 cleanly
    //    - VPC clip/cull & SIV location regs explicitly 0x00ffff00 / 0x00ffffff (never loc 0)
    //    - SP_PS_OUTPUT_CONST_CNTL/MASK == 0, GRAS/RB_LRZ_CNTL/CNTL2 == 0, straight-line branchstack == 0
    {
        compiler::CompiledShader vs{};
        vs.stage = compiler::ShaderStage::Vertex;
        vs.instrlen = 2u;
        vs.full_reg_footprint = 8u;
        vs.branchstack = 0u;
        vs.vpc_outputs.push_back(compiler::IoRegBinding{0u, 0u, 0xfu, false, false, true});

        compiler::CompiledShader fs{};
        fs.stage = compiler::ShaderStage::Fragment;
        fs.instrlen = 2u;
        fs.full_reg_footprint = 8u;
        fs.branchstack = 0u;
        fs.color_outputs.push_back(compiler::IoRegBinding{0u, 0x08u, 0xfu, true, false, false});
        fs.color_outputs.push_back(compiler::IoRegBinding{1u, 0x0cu, 0xfu, true, false, false});

        a750::GraphicsPipelineDesc pipe{};
        pipe.vertex_shader = &vs;
        pipe.fragment_shader = &fs;
        pipe.vs_gpu_va = 0x100200000ull;
        pipe.fs_gpu_va = 0x100210000ull;
        pipe.color_target_count = 3u;
        pipe.color_formats[0] = gmem::PixelFormat::BGR10XR;
        pipe.color_formats[1] = gmem::PixelFormat::RG16Float;
        pipe.color_formats[2] = gmem::PixelFormat::BGR10XR;
        pipe.color_blends[0].blend_enable = true;
        pipe.color_blends[0].write_mask = 0xfu;
        pipe.color_blends[1].blend_enable = false;
        pipe.color_blends[1].write_mask = 0x0u;
        pipe.color_blends[2].blend_enable = false;
        pipe.color_blends[2].write_mask = 0x0u;
        pipe.depth_test_enable = true;
        pipe.depth_write_enable = false;
        pipe.depth_compare = a750::CompareFunc::GreaterEqual;

        std::vector<uint32_t> buf(1024u, 0u);
        Pm4Stream st(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_3d_static_init(st));
        CHECK(a750::A750GraphicsEncoder::emit_bind_pipeline(st, pipe));

        uint32_t sp_mrt_cntl = 0xffu, rb_mrt_cntl = 0xffu;
        uint32_t sp_out_mask = 0u, rb_out_mask = 0u;
        uint32_t sp_blend = 0xffu, rb_blend = 0xffu;
        uint32_t sp_mrt[3]{0xffu, 0xffu, 0xffu};
        uint32_t rb_mrt_ctrl[3]{0xffu, 0xffu, 0xffu};
        uint32_t vpc_clip = 0u, vpc_clip_v2 = 0u, vpc_siv = 0u, vpc_siv_v2 = 0u;
        uint32_t gras_sc_cntl = 0u, sp_render_cntl = 0xffu;
        uint32_t sp_vs_cntl0 = 0xffu, sp_ps_cntl0 = 0xffu;
        bool saw_gras_lrz = false, saw_gras_lrz2 = false, saw_rb_lrz2 = false;
        uint32_t gras_lrz = 0xffu, gras_lrz2 = 0xffu, rb_lrz2 = 0xffu;
        for (size_t i = 0u; i < st.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < st.size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = buf[i + 1u + k];
                    if (r == a750::regs::kSpPsMrtCntl) sp_mrt_cntl = v;
                    if (r == a750::regs::kRbPsMrtCntl) rb_mrt_cntl = v;
                    if (r == a750::regs::kSpPsOutputMask) sp_out_mask = v;
                    if (r == a750::regs::kRbPsOutputMask) rb_out_mask = v;
                    if (r == a750::regs::kSpBlendCntl) sp_blend = v;
                    if (r == a750::regs::kRbBlendCntl) rb_blend = v;
                    if (r == a750::regs::kVpcVsClipCullCntl) vpc_clip = v;
                    if (r == a750::regs::kVpcVsClipCullCntlV2) vpc_clip_v2 = v;
                    if (r == a750::regs::kVpcVsSivCntl) vpc_siv = v;
                    if (r == a750::regs::kVpcVsSivCntlV2) vpc_siv_v2 = v;
                    if (r == a750::regs::kGrasScCntl) gras_sc_cntl = v;
                    if (r == a750::regs::kSpRenderCntl) sp_render_cntl = v;
                    if (r == a750::regs::kSpVsCntl0) sp_vs_cntl0 = v;
                    if (r == a750::regs::kSpPsCntl0) sp_ps_cntl0 = v;
                    if (r == a750::regs::kGrasLrzCntl) { saw_gras_lrz = true; gras_lrz = v; }
                    if (r == a750::regs::kGrasLrzCntl2) { saw_gras_lrz2 = true; gras_lrz2 = v; }
                    if (r == a750::regs::kRbLrzCntl2) { saw_rb_lrz2 = true; rb_lrz2 = v; }
                    for (uint32_t m = 0u; m < 3u; ++m) {
                        if (r == static_cast<uint16_t>(a750::regs::kSpPsMrtBase + m)) sp_mrt[m] = v;
                        if (r == static_cast<uint16_t>(a750::regs::kRbMrtBase + m * 8u)) rb_mrt_ctrl[m] = v;
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(sp_mrt_cntl == 3u);
        CHECK(rb_mrt_cntl == 3u);
        CHECK(sp_out_mask == 0x00ffu);
        CHECK(rb_out_mask == 0x00ffu);
        CHECK(sp_blend == 0x00000101u);
        CHECK(rb_blend == 0xffff0101u);
        CHECK(sp_mrt[0] == static_cast<uint32_t>(a750::A7xxFormat::Fmt1010102UnormDest));
        CHECK(sp_mrt[1] == static_cast<uint32_t>(a750::A7xxFormat::Fmt1616Float));
        CHECK(sp_mrt[2] == static_cast<uint32_t>(a750::A7xxFormat::Fmt1010102UnormDest));
        CHECK(rb_mrt_ctrl[0] == (0x3u | (0xfu << 7u)));
        CHECK(rb_mrt_ctrl[1] == 0u);
        CHECK(rb_mrt_ctrl[2] == 0u);
        CHECK(vpc_clip == 0x00ffff00u);
        CHECK(vpc_clip_v2 == 0x00ffff00u);
        CHECK(vpc_siv == 0x00ffffffu);
        CHECK(vpc_siv_v2 == 0x00ffffffu);
        CHECK(gras_sc_cntl == 0x202u);
        CHECK(sp_render_cntl == 0u);
        CHECK(((sp_vs_cntl0 >> 13u) & 0x3fu) == 0u);
        CHECK(((sp_ps_cntl0 >> 13u) & 0x3fu) == 0u);
        CHECK(saw_gras_lrz && gras_lrz == 0u);
        CHECK(saw_gras_lrz2 && gras_lrz2 == 0u);
        CHECK(saw_rb_lrz2 && rb_lrz2 == 0u);
    }
}

void test_v25_color_swap_gmem_clear_and_formats() {
    using namespace snapmetal;
    // 1. Tiled (TILE6_2 GMEM / TILE6_3) TEX_MEMOBJ_0.SWAP MUST be WZYX (0), while Linear BGRA8 keeps Wxyz (1).
    {
        a750::Texture2DDesc td{};
        td.gpu_va = 0x100000000ull;
        td.width = 128u;
        td.height = 128u;
        td.pitch_bytes = 512u;
        td.format = gmem::PixelFormat::BGRA8Unorm;
        td.tile_mode = a750::TileMode::Linear;
        uint32_t dw_lin[16]{};
        a750::encode_tex_descriptor_2d(td, dw_lin);
        CHECK(((dw_lin[0] >> 30u) & 0x3u) == static_cast<uint32_t>(a750::ColorSwap::Wxyz));

        td.tile_mode = a750::TileMode::Tile2;
        uint32_t dw_t2[16]{};
        a750::encode_tex_descriptor_2d(td, dw_t2);
        CHECK(((dw_t2[0] >> 30u) & 0x3u) == static_cast<uint32_t>(a750::ColorSwap::Wzyx));

        td.tile_mode = a750::TileMode::Tile3;
        uint32_t dw_t3[16]{};
        a750::encode_tex_descriptor_2d(td, dw_t3);
        CHECK(((dw_t3[0] >> 30u) & 0x3u) == static_cast<uint32_t>(a750::ColorSwap::Wzyx));

        // A8Unorm sampling uses Fmt8Unorm + (ZERO,ZERO,ZERO,X); storage UAV keeps FmtA8Unorm!
        td.format = gmem::PixelFormat::A8Unorm;
        td.tile_mode = a750::TileMode::Linear;
        td.is_storage_uav = false;
        uint32_t dw_a8_tex[16]{};
        a750::encode_tex_descriptor_2d(td, dw_a8_tex);
        CHECK(((dw_a8_tex[0] >> 22u) & 0xffu) == static_cast<uint32_t>(a750::A7xxFormat::Fmt8Unorm));
        td.is_storage_uav = true;
        uint32_t dw_a8_uav[16]{};
        a750::encode_tex_descriptor_2d(td, dw_a8_uav);
        CHECK(((dw_a8_uav[0] >> 22u) & 0xffu) == static_cast<uint32_t>(a750::A7xxFormat::FmtA8Unorm));

        // A1BGR5Unorm linear sampling uses Fmt1555Unorm + Xyzw (Mesa fd6_format_table.c A=bit0).
        td.format = gmem::PixelFormat::A1BGR5Unorm;
        td.is_storage_uav = false;
        uint32_t dw_a1[16]{};
        a750::encode_tex_descriptor_2d(td, dw_a1);
        CHECK(((dw_a1[0] >> 22u) & 0xffu) == static_cast<uint32_t>(a750::A7xxFormat::Fmt1555Unorm));
        CHECK(((dw_a1[0] >> 30u) & 0x3u) == static_cast<uint32_t>(a750::ColorSwap::Xyzw));

        // RGB10A2Uint & RG11B10Float format mappings.
        a750::A7xxFormat hf{};
        a750::ColorSwap sw{};
        CHECK(a750::map_pixel_format(gmem::PixelFormat::RGB10A2Uint, &hf, &sw));
        CHECK(hf == a750::A7xxFormat::Fmt1010102Uint);
        CHECK(a750::map_pixel_format(gmem::PixelFormat::RG11B10Float, &hf, &sw));
        CHECK(hf == a750::A7xxFormat::Fmt111110Float);
    }

    // 2. GMEM BLIT_EVENT_CLEAR packs BGRA8Unorm in canonical RGBA (WZYX) order (R in [7:0], B in [23:16]),
    //    and BLIT_EVENT_STORE applies Wxyz on Linear target so R and B are NOT inverted!
    {
        gmem::RenderPassConfig cfg{};
        cfg.target_width = 64u;
        cfg.target_height = 64u;
        cfg.colors[0].active = true;
        cfg.colors[0].format = gmem::PixelFormat::BGRA8Unorm;
        cfg.colors[0].load = gmem::LoadAction::Clear;
        cfg.colors[0].store = gmem::StoreAction::Store;
        const gmem::GmemPlan plan = gmem::GmemPlanner::plan(cfg);
        CHECK(plan.valid && plan.uses_gmem);

        a750::RenderPassTargetDesc pass{};
        pass.width = 64u;
        pass.height = 64u;
        pass.colors[0].active = true;
        pass.colors[0].gpu_va = 0x101000000ull;
        pass.colors[0].pitch_bytes = 256u;
        pass.colors[0].format = gmem::PixelFormat::BGRA8Unorm;
        pass.colors[0].tile_mode = a750::TileMode::Linear;
        pass.colors[0].load = gmem::LoadAction::Clear;
        pass.colors[0].store = gmem::StoreAction::Store;
        // Pure RED (R=1.0, G=0.0, B=0.0, A=1.0) -> canonical WZYX dword MUST be 0xff0000ff!
        pass.colors[0].clear_rgba[0] = 1.0f;
        pass.colors[0].clear_rgba[1] = 0.0f;
        pass.colors[0].clear_rgba[2] = 0.0f;
        pass.colors[0].clear_rgba[3] = 1.0f;

        std::vector<uint32_t> buf(1024u, 0u);
        Pm4Stream st(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_gmem_tile_pass_begin(st, pass, plan, 0u, 0u));
        CHECK(a750::A750GraphicsEncoder::emit_gmem_tile_pass_resolve(st, pass, plan, 0u, 0u));
        bool saw_clear_dw0 = false, saw_store_swap = false, saw_mrt_wzyx = false;
        for (size_t i = 0u; i < st.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < st.size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = buf[i + 1u + k];
                    if (r == a750::regs::kRbResolveClearColorDw0) {
                        CHECK(v == 0xff0000ffu); // Canonical RGBA: R=0xff in byte 0, B=0x00 in byte 2!
                        saw_clear_dw0 = true;
                    } else if (r == static_cast<uint16_t>(a750::regs::kRbMrtBase + 2u)) {
                        CHECK(((v >> 13u) & 0x3u) == static_cast<uint32_t>(a750::ColorSwap::Wzyx));
                        saw_mrt_wzyx = true;
                    } else if (r == a750::regs::kRbResolveSystemBufferInfo &&
                               ((v >> 5u) & 0x3u) == static_cast<uint32_t>(a750::ColorSwap::Wxyz)) {
                        saw_store_swap = true;
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(saw_clear_dw0 && saw_mrt_wzyx && saw_store_swap);
    }

    // 3. Sysmem A2D sRGB clear pre-encodes linear 0.5 -> sRGB ~188 with R2D_UNORM8 (0).
    {
        a750::RenderPassTargetDesc sp{};
        sp.width = 64u;
        sp.height = 64u;
        sp.colors[0].active = true;
        sp.colors[0].gpu_va = 0x102000000ull;
        sp.colors[0].pitch_bytes = 256u;
        sp.colors[0].format = gmem::PixelFormat::BGRA8Unorm;
        sp.colors[0].srgb = true;
        sp.colors[0].load = gmem::LoadAction::Clear;
        sp.colors[0].clear_rgba[0] = 0.5f;
        sp.colors[0].clear_rgba[1] = 0.5f;
        sp.colors[0].clear_rgba[2] = 0.5f;
        sp.colors[0].clear_rgba[3] = 0.5f;
        std::vector<uint32_t> buf(512u, 0u);
        Pm4Stream st(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_begin_render_pass_sysmem(st, sp));
        bool saw_ifmt = false, saw_srgb_r = false, saw_lin_a = false;
        for (size_t i = 0u; i < st.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < st.size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = buf[i + 1u + k];
                    if (r == a750::regs::kRbA2dBltCntl) {
                        CHECK(((v >> 24u) & 0x7u) == static_cast<uint32_t>(a750::A2dIfmt::Unorm8));
                        saw_ifmt = true;
                    } else if (r == a750::regs::kRbA2dClearColorDw0) {
                        CHECK(v >= 186u && v <= 190u); // linear 0.5 -> sRGB ~188
                        saw_srgb_r = true;
                    } else if (r == static_cast<uint16_t>(a750::regs::kRbA2dClearColorDw0 + 3u)) {
                        CHECK(v >= 127u && v <= 128u); // alpha remains linear
                        saw_lin_a = true;
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(saw_ifmt && saw_srgb_r && saw_lin_a);
    }
    std::puts("M3 V25 color swap (TILE6_2/TILE6_3 WZYX), canonical GMEM clear, A2D sRGB, and formats verified.");
}

void test_v30_ubwc_r16f_rg8_layout_and_flag_shifts() {
    using namespace snapmetal;
    // 1. R16Float (cpp=2, non-RG8): 16x4 blocks, 256B pitch align (PITCHALIGN=2), 16-row height align.
    //    For 87x87: blocks_x=ceil(87/16)=6 (logw=3), blocks_y=ceil(87/4)=22 (logh=5, NOT 4!).
    const a750::UbwcLayout r16f_87 = a750::compute_ubwc_layout(87u, 87u, 2u, 1u, false);
    CHECK(r16f_87.valid);
    CHECK(r16f_87.flag_logw == 3u);
    CHECK(r16f_87.flag_logh == 5u);
    CHECK(r16f_87.data_pitch_bytes == 256u);
    CHECK(r16f_87.data_array_pitch_bytes == 24576u); // 256 * align_up(87, 16=96) = 24576

    // 2. RG8Unorm (cpp=2, is_r8g8=true): 16x8 blocks, 128B pitch align (PITCHALIGN=1), 32-row height align.
    const a750::UbwcLayout rg8_64x65 = a750::compute_ubwc_layout(64u, 65u, 2u, 1u, true);
    CHECK(rg8_64x65.valid);
    CHECK(rg8_64x65.flag_logw == 2u); // ceil_log2(4)
    CHECK(rg8_64x65.flag_logh == 4u); // ceil_log2(ceil(65/8)=9) = 4
    CHECK(rg8_64x65.data_pitch_bytes == 128u);
    CHECK(rg8_64x65.data_array_pitch_bytes == 12288u); // 128 * align_up(65, 32=96) = 12288

    // 3. Verify TEX_MEMOBJ_2.PITCHALIGN (1 for RG8, 2 for R16F) and TEX_MEMOBJ_9.FLAG_BUFFER_ARRAY_PITCH (>> 4, a6xx_descriptors.xml:144).
    {
        a750::Texture2DDesc td{};
        td.gpu_va = 0x101001000ull;
        td.width = 64u;
        td.height = 65u;
        td.pitch_bytes = rg8_64x65.data_pitch_bytes;
        td.array_pitch_bytes = rg8_64x65.data_array_pitch_bytes;
        td.format = gmem::PixelFormat::RG8Unorm;
        td.tile_mode = a750::TileMode::Tile3;
        td.ubwc = true;
        td.flag_gpu_va = 0x101000000ull;
        td.flag_pitch_bytes = rg8_64x65.flag_pitch_bytes;
        td.flag_array_pitch_bytes = rg8_64x65.flag_array_pitch_bytes; // 4096
        td.flag_logw = rg8_64x65.flag_logw;
        td.flag_logh = rg8_64x65.flag_logh;
        uint32_t dw_rg8[16]{};
        a750::encode_tex_descriptor_2d(td, dw_rg8);
        CHECK((dw_rg8[2] & 0xfu) == 1u); // PITCHALIGN=1 (128B) for RG8!
        CHECK(dw_rg8[9] == (rg8_64x65.flag_array_pitch_bytes >> 4u)); // 4096 >> 4 = 256!

        td.width = 87u;
        td.height = 87u;
        td.pitch_bytes = r16f_87.data_pitch_bytes;
        td.array_pitch_bytes = r16f_87.data_array_pitch_bytes;
        td.format = gmem::PixelFormat::R16Float;
        td.flag_pitch_bytes = r16f_87.flag_pitch_bytes;
        td.flag_array_pitch_bytes = r16f_87.flag_array_pitch_bytes;
        td.flag_logw = r16f_87.flag_logw;
        td.flag_logh = r16f_87.flag_logh;
        uint32_t dw_r16f[16]{};
        a750::encode_tex_descriptor_2d(td, dw_r16f);
        CHECK((dw_r16f[2] & 0xfu) == 2u); // PITCHALIGN=2 (256B) for R16Float!
        CHECK(((dw_r16f[10] >> 12u) & 0xfu) == 5u); // FLAG_BUFFER_LOGH=5 for 87x87 R16Float!
        CHECK(dw_r16f[9] == (r16f_87.flag_array_pitch_bytes >> 4u));
    }

    // 4. Verify RB_MRT_FLAG_BUFFER_PITCH & RB_RESOLVE_SYSTEM_FLAG_BUFFER_PITCH shift >> 7 (a6xx.xml:2617)!
    {
        a750::RenderPassTargetDesc pass{};
        pass.width = 87u;
        pass.height = 87u;
        pass.colors[0].active = true;
        pass.colors[0].gpu_va = 0x102001000ull;
        pass.colors[0].pitch_bytes = r16f_87.data_pitch_bytes;
        pass.colors[0].array_pitch_bytes = r16f_87.data_array_pitch_bytes;
        pass.colors[0].format = gmem::PixelFormat::R16Float;
        pass.colors[0].tile_mode = a750::TileMode::Tile3;
        pass.colors[0].load = gmem::LoadAction::DontCare;
        pass.colors[0].store = gmem::StoreAction::Store;
        pass.colors[0].ubwc = true;
        pass.colors[0].flag_gpu_va = 0x102000000ull;
        pass.colors[0].flag_pitch_bytes = r16f_87.flag_pitch_bytes;
        pass.colors[0].flag_array_pitch_bytes = r16f_87.flag_array_pitch_bytes; // 4096

        std::vector<uint32_t> buf(1024u, 0u);
        Pm4Stream st(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_begin_render_pass_sysmem(st, pass));

        gmem::RenderPassConfig cfg{};
        cfg.target_width = 87u;
        cfg.target_height = 87u;
        cfg.colors[0].active = true;
        cfg.colors[0].format = gmem::PixelFormat::R16Float;
        cfg.colors[0].load = gmem::LoadAction::DontCare;
        cfg.colors[0].store = gmem::StoreAction::Store;
        const gmem::GmemPlan plan = gmem::GmemPlanner::plan(cfg);
        CHECK(plan.valid && plan.uses_gmem);
        CHECK(a750::A750GraphicsEncoder::emit_gmem_tile_pass_resolve(st, pass, plan, 0u, 0u));

        const uint32_t expected_fpitch =
            ((r16f_87.flag_pitch_bytes >> 6u) & 0x7ffu) |
            (((r16f_87.flag_array_pitch_bytes >> 7u) & 0x3ffffu) << 11u);
        bool saw_mrt_fpitch = false, saw_res_fpitch = false;
        for (size_t i = 0u; i < st.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < st.size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = buf[i + 1u + k];
                    if (r == static_cast<uint16_t>(a750::regs::kRbColorFlagBufferBase + 2u)) {
                        CHECK(v == expected_fpitch);
                        saw_mrt_fpitch = true;
                    } else if (r == a750::regs::kRbResolveSystemFlagBufferPitch) {
                        CHECK(v == expected_fpitch);
                        saw_res_fpitch = true;
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(saw_mrt_fpitch && saw_res_fpitch);
    }
    std::puts("M3 V30 UBWC 4.0 R16F (87x87 logh=5) / RG8 (128B/32-row/PITCHALIGN=1) & flag array pitch shifts verified.");
}

void test_v51_gmem_parallelism_lrz_ubwc_a2d_and_planner() {
    using namespace snapmetal;
    // 1. Concurrent Resolve + VSC bind without per-bin WFI + Concurrent Binning + Hardware LRZ
    {
        gmem::RenderPassConfig cfg{};
        cfg.target_width = 512u;
        cfg.target_height = 512u;
        cfg.colors[0].active = true;
        cfg.colors[0].format = gmem::PixelFormat::BGRA8Unorm;
        cfg.colors[0].load = gmem::LoadAction::Clear;
        cfg.colors[0].store = gmem::StoreAction::Store;
        cfg.depth.active = true;
        cfg.depth.format = gmem::PixelFormat::Depth32Float;
        cfg.depth.load = gmem::LoadAction::Clear;
        cfg.depth.store = gmem::StoreAction::DontCare;
        const gmem::GmemPlan plan = gmem::GmemPlanner::plan(cfg);
        CHECK(plan.valid && plan.uses_gmem);

        const a750::LrzBufferLayout llay = a750::compute_lrz_layout(512u, 512u, 1u);
        CHECK(llay.valid && llay.pitch_bytes >= 64u && (llay.pitch_bytes & 63u) == 0u &&
              llay.buffer_bytes >= 4096u);

        a750::RenderPassTargetDesc pass{};
        pass.width = 512u;
        pass.height = 512u;
        pass.colors[0].active = true;
        pass.colors[0].gpu_va = 0x101000000ull;
        pass.colors[0].pitch_bytes = 512u * 4u;
        pass.colors[0].format = gmem::PixelFormat::BGRA8Unorm;
        pass.colors[0].load = gmem::LoadAction::Clear;
        pass.colors[0].store = gmem::StoreAction::Store;
        pass.depth.active = true;
        pass.depth.gpu_va = 0x102000000ull;
        pass.depth.pitch_bytes = 512u * 4u;
        pass.depth.format = gmem::PixelFormat::Depth32Float;
        pass.depth.load = gmem::LoadAction::Clear;
        pass.depth.store = gmem::StoreAction::DontCare;
        pass.concurrent_resolve = true;
        pass.concurrent_binning = true;
        pass.lrz.enabled = true;
        pass.lrz.direction_greater = false;
        pass.lrz.enable_write_in_binning = true;
        pass.lrz.buffer_gpu_va = 0x103000000ull;
        pass.lrz.pitch_bytes = llay.pitch_bytes;
        pass.lrz.height_blocks = llay.height_blocks;
        pass.lrz.fast_clear_gpu_va = 0x103010000ull;

        a750::VscBinningBuffers vsc{};
        vsc.draw_stream_iova = 0x104000000ull;
        vsc.draw_stream_stride = 65536u;
        vsc.prim_stream_iova = 0x104100000ull;
        vsc.prim_stream_stride = 65536u;
        vsc.size_iova = 0x104200000ull;
        vsc.unk_strm_iova = 0x104210000ull;
        vsc.pipe_w = 1u;
        vsc.pipe_h = 1u;
        vsc.num_pipes = plan.num_bins_x * plan.num_bins_y;

        std::vector<uint32_t> buf(4096u, 0u);
        Pm4Stream s(buf.data(), buf.size());
        kmd::AbiDeviceInfo dev_info{};
        CHECK(a750::A750Context::emit_preamble(s, dev_info, /*concurrent_binning=*/true));
        CHECK(a750::A750GraphicsEncoder::emit_a2d_clear_lrz(s, pass.lrz, 1.0f, false));
        CHECK(a750::A750GraphicsEncoder::emit_begin_vsc_binning(s, pass, plan, vsc));
        CHECK(a750::A750GraphicsEncoder::emit_end_vsc_binning(s, 0x104220000ull, true, false, &vsc));
        CHECK(a750::A750GraphicsEncoder::emit_begin_render_pass_gmem(s, pass, plan, true, false));
        CHECK(a750::A750GraphicsEncoder::emit_gmem_tile_pass_begin(s, pass, plan, 0u, 0u, nullptr, true));
        const size_t bind_start = s.size_dwords();
        CHECK(a750::A750GraphicsEncoder::emit_gmem_tile_bind_vsc(s, plan, 0u, 0u, vsc, false));
        const size_t bind_end = s.size_dwords();
        CHECK(a750::A750GraphicsEncoder::emit_gmem_tile_pass_resolve(s, pass, plan, 0u, 0u));
        CHECK(a750::A750GraphicsEncoder::emit_end_render_pass_gmem(s, true, true, true));

        bool saw_ccu_cr_on = false, saw_ccu_cr_off = false;
        bool saw_end_res_group = false, saw_end_of_draws = false;
        bool saw_tc_both = false, saw_tc_bv = false, saw_tc_br_cb = false;
        bool saw_clear_bv_br = false, saw_set_br_off2 = false;
        bool saw_bv_wait_br = false, saw_br_wait_bv = false;
        bool saw_inc_bv = false, saw_inc_br = false, saw_rm7_bv_end = false;
        bool saw_reg_to_mem_on_bv = false, saw_mem_to_scratch_on_br = false;
        bool illegal_rb_or_ps_on_bv = false;
        bool saw_lrz_en = false, saw_rb_lrz_en = false, saw_lrz_base = false;
        bool saw_bind_wfi = false, saw_bind_wfm = false, saw_bind_data5 = false;
        uint32_t cur_thread = 3u; // 1=BR, 2=BV, 3=BOTH
        for (size_t i = 0u; i < s.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < s.size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = buf[i + 1u + k];
                    if (cur_thread == 2u) {
                        if ((r >= 0x8800u && r <= 0x8effu) ||
                            (r >= 0xa980u && r <= 0xa9ffu && r != a750::regs::kSpRenderCntl)) {
                            illegal_rb_or_ps_on_bv = true;
                        }
                    }
                    if (r == a750::regs::kRbCcuCntl && v == 0x4u) saw_ccu_cr_on = true;
                    if (r == a750::regs::kRbCcuCntl && v == 0u) saw_ccu_cr_off = true;
                    if (r == a750::regs::kGrasLrzCntl && (v & 1u) != 0u) saw_lrz_en = true;
                    if (r == a750::regs::kRbLrzCntl && v == 1u) saw_rb_lrz_en = true;
                    if (r == a750::regs::kGrasLrzBufferBaseLo && v == 0x03000000u) saw_lrz_base = true;
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (i >= bind_start && i < bind_end) {
                    if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_WAIT_FOR_IDLE)) saw_bind_wfi = true;
                    if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_WAIT_FOR_ME)) saw_bind_wfm = true;
                    if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_SET_BIN_DATA5_OFFSET)) saw_bind_data5 = true;
                }
                if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                    const uint32_t ev = buf[i + 1u] & 0xffu;
                    if (ev == static_cast<uint32_t>(a750::A7xxEvent::CcuEndResolveGroup)) {
                        saw_end_res_group = true;
                    }
                    if (ev == static_cast<uint32_t>(a750::A7xxEvent::DummyEvent) &&
                        (buf[i + 1u] & a750::kEventIncBvCount) != 0u && cur_thread == 2u) {
                        saw_inc_bv = true;
                    }
                    if (ev == static_cast<uint32_t>(a750::A7xxEvent::DummyEvent) &&
                        (buf[i + 1u] & a750::kEventIncBrCount) != 0u && cur_thread == 1u) {
                        saw_inc_br = true;
                    }
                } else if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_SET_MARKER) && cnt >= 1u) {
                    const uint32_t mk = buf[i + 1u] & 0xfu;
                    if (mk == static_cast<uint32_t>(a750::RenderMode::RM6_BIN_END_OF_DRAWS)) {
                        saw_end_of_draws = true;
                    }
                    if (mk == static_cast<uint32_t>(a750::RenderMode::RM7_BIN_VISIBILITY_END) &&
                        cur_thread == 2u) {
                        saw_rm7_bv_end = true;
                    }
                } else if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_THREAD_CONTROL) && cnt >= 1u) {
                    const uint32_t w0 = buf[i + 1u];
                    const uint32_t th = w0 & 0x3u;
                    const bool dis = (w0 & (1u << 27u)) != 0u;
                    cur_thread = th;
                    if (th == 3u && !dis) saw_tc_both = true;
                    if (th == 2u && !dis) saw_tc_bv = true;
                    if (th == 1u && !dis) saw_tc_br_cb = true;
                } else if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_BV_BR_COUNT_OPS) && cnt >= 1u) {
                    const uint32_t op = buf[i + 1u] & 0xfu;
                    if (op == static_cast<uint32_t>(a750::PipeCountOp::ClearBvBr) && cnt == 1u) {
                        saw_clear_bv_br = true;
                    } else if (op == static_cast<uint32_t>(a750::PipeCountOp::SetBrOffset) &&
                               cnt == 2u && buf[i + 2u] == 2u) {
                        saw_set_br_off2 = true;
                    } else if (op == static_cast<uint32_t>(a750::PipeCountOp::BvWaitForBr) &&
                               cnt == 1u && cur_thread == 2u) {
                        saw_bv_wait_br = true;
                    } else if (op == static_cast<uint32_t>(a750::PipeCountOp::BrWaitForBv) &&
                               cnt == 1u && cur_thread == 1u) {
                        saw_br_wait_bv = true;
                    }
                } else if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_REG_TO_MEM) && cur_thread == 2u) {
                    saw_reg_to_mem_on_bv = true;
                } else if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_MEM_TO_SCRATCH_MEM) &&
                           cur_thread == 1u) {
                    saw_mem_to_scratch_on_br = true;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(saw_ccu_cr_on && saw_ccu_cr_off && saw_end_res_group);
        (void)saw_end_of_draws;
        CHECK(!saw_bind_wfi && saw_bind_wfm && saw_bind_data5);
        CHECK(saw_tc_both && saw_tc_bv && saw_tc_br_cb);
        CHECK(saw_clear_bv_br && saw_set_br_off2 && saw_bv_wait_br && saw_br_wait_bv);
        CHECK(saw_inc_bv && saw_inc_br && saw_rm7_bv_end);
        CHECK(saw_reg_to_mem_on_bv && saw_mem_to_scratch_on_br);
        CHECK(!illegal_rb_or_ps_on_bv);
        CHECK(saw_lrz_en && saw_rb_lrz_en && saw_lrz_base);
    }

    // 2. A2D UBWC Flag Clear in emit_begin_render_pass_sysmem
    {
        const a750::UbwcLayout ul = a750::compute_ubwc_layout(512u, 512u, 4u, 1u, false);
        CHECK(ul.valid);
        a750::RenderPassTargetDesc sp{};
        sp.width = 512u;
        sp.height = 512u;
        sp.colors[0].active = true;
        sp.colors[0].gpu_va = 0x105000000ull + ul.flag_total_bytes;
        sp.colors[0].pitch_bytes = ul.data_pitch_bytes;
        sp.colors[0].array_pitch_bytes = ul.data_array_pitch_bytes;
        sp.colors[0].format = gmem::PixelFormat::BGRA8Unorm;
        sp.colors[0].tile_mode = a750::TileMode::Tile3;
        sp.colors[0].ubwc = true;
        sp.colors[0].flag_gpu_va = 0x105000000ull;
        sp.colors[0].flag_pitch_bytes = ul.flag_pitch_bytes;
        sp.colors[0].flag_array_pitch_bytes = ul.flag_array_pitch_bytes;
        sp.colors[0].load = gmem::LoadAction::Clear;
        sp.colors[0].clear_rgba[0] = 0.25f;
        sp.colors[0].clear_rgba[3] = 1.0f;

        std::vector<uint32_t> buf(1024u, 0u);
        Pm4Stream s(buf.data(), buf.size());
        // Sysmem pass with UBWC LoadAction::Clear rejects A2D clear; runtime uses LoadAction::DontCare + 3D clear.
        CHECK(!a750::A750GraphicsEncoder::emit_begin_render_pass_sysmem(s, sp));
        sp.colors[0].load = gmem::LoadAction::DontCare;
        Pm4Stream s3d(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_begin_render_pass_sysmem(s3d, sp));
        // Direct A2D UBWC solid fill helper still programs flag buffer registers cleanly.
        Pm4Stream sa2d(buf.data(), buf.size());
        a750::A2dSolidFillDesc fill{};
        fill.dst_iova = sp.colors[0].gpu_va;
        fill.pitch_bytes = sp.colors[0].pitch_bytes;
        fill.width = 512u;
        fill.height = 512u;
        fill.format = a750::A7xxFormat::Fmt8888Unorm;
        fill.ifmt = a750::A2dIfmt::Unorm8;
        fill.ifmt_type = a750::A2dOutputIfmtType::Float;
        fill.tile_mode = a750::TileMode::Tile3;
        fill.ubwc = true;
        fill.flag_iova = sp.colors[0].flag_gpu_va;
        fill.flag_pitch_bytes = sp.colors[0].flag_pitch_bytes;
        fill.flag_array_pitch_bytes = sp.colors[0].flag_array_pitch_bytes;
        CHECK(a750::A750Context::emit_a2d_solid_fill(sa2d, fill));
        bool saw_a2d_ubwc_info = false, saw_a2d_flag_lo = false, saw_a2d_flag_pitch = false;
        for (size_t i = 0u; i < sa2d.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < sa2d.size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = buf[i + 1u + k];
                    if (r == a750::regs::kRbA2dDestBufferInfo &&
                        ((v >> 8u) & 0x3u) == 3u && (v & (1u << 12u)) != 0u) {
                        saw_a2d_ubwc_info = true;
                    }
                    if (r == a750::regs::kRbA2dDestFlagBufferBaseLo && v == 0x05000000u) {
                        saw_a2d_flag_lo = true;
                    }
                    if (r == a750::regs::kRbA2dDestFlagBufferPitch && v != 0u) {
                        saw_a2d_flag_pitch = true;
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(saw_a2d_ubwc_info && saw_a2d_flag_lo && saw_a2d_flag_pitch);
    }

    // 3. Relaxed multi-MRT & depth GMEM bin limits + force_sysmem vs strictly_required fix
    {
        gmem::GmemPlan p24{};
        p24.valid = true;
        p24.uses_gmem = true;
        p24.num_bins_x = 4u;
        p24.num_bins_y = 6u; // 24 bins
        gmem::FlexRenderHint hmrt{};
        hmrt.force_sysmem_override = 0;
        hmrt.gmem_mode_override = 0;
        hmrt.draw_count = 6u;
        hmrt.active_color_count = 2u;
        CHECK(gmem::GmemPlanner::should_use_gmem(p24, hmrt));

        gmem::GmemPlan p32 = p24;
        p32.num_bins_y = 8u; // 32 bins
        gmem::FlexRenderHint hdepth{};
        hdepth.force_sysmem_override = 0;
        hdepth.gmem_mode_override = 0;
        hdepth.draw_count = 6u;
        hdepth.has_depth_or_stencil = true;
        CHECK(gmem::GmemPlanner::should_use_gmem(p32, hdepth));

        // Forced sysmem MUST NOT override strictly_required GMEM passes (memoryless / tile / MSAA).
        gmem::FlexRenderHint hreq{};
        hreq.force_sysmem_override = 1;
        hreq.has_memoryless = true;
        CHECK(gmem::GmemPlanner::should_use_gmem(p24, hreq));
        hreq.has_memoryless = false;
        hreq.has_tile_shader = true;
        CHECK(gmem::GmemPlanner::should_use_gmem(p24, hreq));

        // Restored policy: large RT (>= 4 MiB) load=Load with >= 8 draws stays on GMEM
        // (and 5-bin full-screen passes now engage hardware VSC in should_use_vsc_for_pass).
        gmem::GmemPlan p5{};
        p5.valid = true;
        p5.uses_gmem = true;
        p5.num_bins_x = 1u;
        p5.num_bins_y = 5u;
        gmem::FlexRenderHint hload{};
        hload.force_sysmem_override = 0;
        hload.gmem_mode_override = 0;
        hload.target_bytes = 12816000ull; // ~12.2 MiB (1202x2672 BGRA8)
        hload.active_color_count = 1u;
        hload.any_load = true;
        hload.draw_count = 11u;
        hload.want_vsc = false;
        CHECK(gmem::GmemPlanner::should_use_gmem(p5, hload));
        hload.draw_count = 7u;
        CHECK(!gmem::GmemPlanner::should_use_gmem(p5, hload));
        hload.draw_count = 24u;
        CHECK(gmem::GmemPlanner::should_use_gmem(p5, hload));
    }

    // 4. v71 C2: emit_bind_pipeline_core (Group 0 SDS) intentionally omits GRAS_SC_CNTL so VSC
    //    tile replay never clobbers inline per-draw SINGLE_PRIM_MODE emitted by runtime.cpp!
    {
        compiler::CompiledShader vs{}, fs{};
        vs.stage = compiler::ShaderStage::Vertex;
        vs.instrlen = 1u;
        vs.full_reg_footprint = 2u;
        fs.stage = compiler::ShaderStage::Fragment;
        fs.instrlen = 1u;
        fs.full_reg_footprint = 2u;
        fs.fb_fetch_mask = 1u;
        a750::GraphicsPipelineDesc pd{};
        pd.vertex_shader = &vs;
        pd.fragment_shader = &fs;
        pd.vs_gpu_va = 0x106000000ull;
        pd.fs_gpu_va = 0x106001000ull;
        pd.pvt_mem_gpu_va = 0x106002000ull;
        pd.sysmem_pass = true;
        std::vector<uint32_t> buf(512u, 0u);
        Pm4Stream s(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_bind_pipeline_core(s, pd));
        bool saw_gras_sc_cntl = false;
        for (size_t i = 0u; i < s.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < s.size_dwords(); ++k) {
                    if (static_cast<uint16_t>(reg + k) == a750::regs::kGrasScCntl) {
                        saw_gras_sc_cntl = true;
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(!saw_gras_sc_cntl);
    }
    std::puts("M3 V51 GMEM parallelism (CR/VSC/CB), HW LRZ, A2D UBWC clear, planner limits, and Sysmem fb_fetch verified.");
}

void test_v52g_a1bgr5_tex3d_min_layersz_and_422() {
    using namespace snapmetal;
    // 1. A1BGR5Unorm linear TPL1 descriptor uses FMT6_1_5_5_5_UNORM (0x0c) + ColorSwap::Xyzw (2)
    {
        a750::Texture2DDesc td{};
        td.gpu_va = 0x104000000ull;
        td.width = 64u;
        td.height = 64u;
        td.pitch_bytes = 128u;
        td.format = gmem::PixelFormat::A1BGR5Unorm;
        td.tile_mode = a750::TileMode::Linear;
        uint32_t d[16]{};
        a750::encode_tex_descriptor_2d(td, d);
        CHECK(((d[0] >> 22u) & 0xffu) == static_cast<uint32_t>(a750::A7xxFormat::Fmt1555Unorm));
        CHECK(((d[0] >> 30u) & 0x3u) == static_cast<uint32_t>(a750::ColorSwap::Xyzw));
    }

    // 2. Tex3D sets TEX_MEMOBJ_3_MIN_LAYERSZ bits [26:23] (and clamps to 0xf without wrapping to 0)
    {
        a750::Texture2DDesc td{};
        td.gpu_va = 0x104100000ull;
        td.width = 32u;
        td.height = 32u;
        td.depth = 32u;
        td.pitch_bytes = 128u;
        td.mip_levels = 1u;
        td.format = gmem::PixelFormat::RGBA8Unorm;
        td.dim = a750::TextureDim::Tex3D;
        td.is_3d = true;
        uint32_t d[16]{};
        a750::encode_tex_descriptor_2d(td, d);
        const uint32_t min_lsz = (d[3] >> 23u) & 0xfu;
        CHECK(min_lsz == 1u); // 32*32*4 = 4096 -> 0x1000 >> 12 == 1

        // Large 3D slice (>= 64 KiB -> >>12 >= 16) must clamp to 0xf, never wrap to 0!
        td.width = 128u;
        td.height = 128u;
        td.depth = 16u;
        td.pitch_bytes = 512u;
        a750::encode_tex_descriptor_2d(td, d);
        CHECK(((d[3] >> 23u) & 0xfu) == 0xfu);
    }

    // 3. Packed 4:2:2 sampled formats (GBGR422 = YUYV 0x8d, BGRG422 = UYVY 0x8c), opaque alpha, non-RT
    {
        a750::A7xxFormat hf{};
        a750::ColorSwap sw{};
        CHECK(a750::map_pixel_format(gmem::PixelFormat::GBGR422, &hf, &sw));
        CHECK(hf == a750::A7xxFormat::FmtR8G8R8B8_422Unorm);
        CHECK(sw == a750::ColorSwap::Wzyx);
        CHECK(!a750::map_render_target_format(gmem::PixelFormat::GBGR422, &hf, &sw));

        CHECK(a750::map_pixel_format(gmem::PixelFormat::BGRG422, &hf, &sw));
        CHECK(hf == a750::A7xxFormat::FmtG8R8B8R8_422Unorm);
        CHECK(sw == a750::ColorSwap::Wzyx);
        CHECK(!a750::map_render_target_format(gmem::PixelFormat::BGRG422, &hf, &sw));

        a750::Texture2DDesc td{};
        td.gpu_va = 0x104200000ull;
        td.width = 64u;
        td.height = 32u;
        td.pitch_bytes = 128u;
        td.format = gmem::PixelFormat::BGRG422;
        uint32_t d[16]{};
        a750::encode_tex_descriptor_2d(td, d);
        CHECK(((d[0] >> 22u) & 0xffu) == static_cast<uint32_t>(a750::A7xxFormat::FmtG8R8B8R8_422Unorm));
        CHECK(((d[0] >> 13u) & 0x7u) == 5u); // SWIZ_W = ONE (opaque alpha)
    }
    std::puts("M3 V52G A1BGR5Unorm Xyzw, Tex3D MIN_LAYERSZ, and native 4:2:2 descriptors verified.");
}

void test_v57_tile3_uav_descriptor_and_gmem_resolve_window() {
    using namespace snapmetal;

    // 1. Fix 1A: encode_tex_descriptor_2d sets PITCHALIGN > 0 and SRGB = 0 for TileMode::Tile3
    //    with is_storage_uav = true, while keeping PITCHALIGN = 0 and SRGB = 0 for Linear UAVs.
    {
        auto check_uav = [](gmem::PixelFormat fmt, a750::TileMode tm, uint32_t pitch,
                            bool srgb_in, uint32_t exp_pitchalign) {
            a750::Texture2DDesc td{};
            td.gpu_va = 0x200000000ull;
            td.width = 256u;
            td.height = 256u;
            td.pitch_bytes = pitch;
            td.mip_levels = 4u;
            td.samples = 4u;
            td.format = fmt;
            td.srgb = srgb_in;
            td.tile_mode = tm;
            td.is_storage_uav = true;
            uint32_t dw[16]{};
            a750::encode_tex_descriptor_2d(td, dw);
            CHECK((dw[0] & 0x3u) == static_cast<uint32_t>(tm));
            CHECK(((dw[0] >> 2u) & 0x1u) == 0u);  // SRGB MUST be 0 on storage UAV
            CHECK(((dw[0] >> 16u) & 0xfu) == 0u); // MIPLVLS = 0
            CHECK(((dw[0] >> 20u) & 0x3u) == 0u); // SAMPLES = 0
            CHECK((dw[2] & 0xfu) == exp_pitchalign);
        };
        // TILE6_3 storage UAVs keep hardware TILE6_3 PITCHALIGN (1..4) and clear SRGB=0.
        check_uav(gmem::PixelFormat::R8Unorm, a750::TileMode::Tile3, 256u, false, 1u);
        check_uav(gmem::PixelFormat::RG8Unorm, a750::TileMode::Tile3, 512u, false, 1u);
        check_uav(gmem::PixelFormat::BGRA8Unorm, a750::TileMode::Tile3, 1024u, true, 2u);
        check_uav(gmem::PixelFormat::RGBA8Unorm, a750::TileMode::Tile3, 1024u, true, 2u);
        check_uav(gmem::PixelFormat::RGBA16Float, a750::TileMode::Tile3, 2048u, false, 3u);
        check_uav(gmem::PixelFormat::RGBA32Float, a750::TileMode::Tile3, 4096u, false, 4u);
        // Linear storage UAVs keep PITCHALIGN = 0 and clear SRGB = 0.
        check_uav(gmem::PixelFormat::BGRA8Unorm, a750::TileMode::Linear, 1024u, true, 0u);
        check_uav(gmem::PixelFormat::RGBA16Float, a750::TileMode::Linear, 2048u, false, 0u);
        check_uav(gmem::PixelFormat::RGBA32Float, a750::TileMode::Linear, 4096u, false, 0u);
    }

    // 2. Fix 1E: emit_gmem_tile_pass_resolve keeps RB_RESOLVE_CNTL_1 == RB_RESOLVE_WINDOW_OFFSET
    //    even when edge_shadow_va or bottom_shadow_va are active.
    {
        gmem::RenderPassConfig cfg{};
        cfg.target_width = 1202u;
        cfg.target_height = 2670u;
        cfg.colors[0].active = true;
        cfg.colors[0].format = gmem::PixelFormat::BGRA8Unorm;
        cfg.colors[0].load = gmem::LoadAction::Clear;
        cfg.colors[0].store = gmem::StoreAction::Store;
        const gmem::GmemPlan plan = gmem::GmemPlanner::plan(cfg);
        CHECK(plan.valid && plan.uses_gmem && plan.num_bins_x >= 1u && plan.num_bins_y >= 2u);

        a750::RenderPassTargetDesc pass{};
        pass.width = cfg.target_width;
        pass.height = cfg.target_height;
        pass.colors[0].active = true;
        pass.colors[0].gpu_va = 0x10000000ull;
        pass.colors[0].pitch_bytes = 4800u;
        pass.colors[0].format = gmem::PixelFormat::BGRA8Unorm;
        pass.colors[0].load = gmem::LoadAction::Clear;
        pass.colors[0].store = gmem::StoreAction::Store;
        pass.colors[0].resolve_x_limit = 1200u;
        pass.colors[0].edge_shadow_va = 0x20000000ull;
        pass.colors[0].edge_shadow_pitch_bytes = 4864u;
        pass.colors[0].resolve_y_limit = 2656u;
        pass.colors[0].bottom_shadow_va = 0x30000000ull;
        pass.colors[0].bottom_shadow_pitch_bytes = 4864u;
        pass.colors[0].bottom_shadow_y_offset = (plan.num_bins_y - 1u) * plan.bin_h;

        std::vector<uint32_t> buf(2048u, 0u);
        Pm4Stream s(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_gmem_tile_pass_resolve(
            s, pass, plan, plan.num_bins_x - 1u, plan.num_bins_y - 1u));

        uint32_t cur_cntl1 = 0u, cur_win = 0u, resolves = 0u;
        for (size_t i = 0u; i < s.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < s.size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    if (r == a750::regs::kRbResolveCntl1) cur_cntl1 = buf[i + 1u + k];
                    if (r == a750::regs::kRbResolveWindowOffset) cur_win = buf[i + 1u + k];
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u &&
                    (buf[i + 1u] & 0xffu) == static_cast<uint32_t>(a750::A7xxEvent::CcuResolve)) {
                    CHECK(cur_cntl1 == cur_win);
                    ++resolves;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(resolves >= 2u);
    }
    std::puts("M3 V57 TILE6_3 UAV PITCHALIGN/SRGB=0 and GMEM resolve CNTL_1==WINDOW_OFFSET verified.");
}

void test_v66_opengl_zclip_and_a7xx_lrz_registers() {
    using namespace snapmetal;
    // 1. OpenGL [-w, +w] Z-clip: ZERO_GB_SCALE_Z cleared & ZCLAMP_MIN = 2*znear - zfar (0.0 for [0.5, 1.0])
    {
        std::vector<uint32_t> buf(512u, 0u);
        Pm4Stream s(buf.data(), buf.size());
        a750::ViewportDesc vp{0.0f, 0.0f, 640.0f, 480.0f, 0.5f, 1.0f};
        a750::ScissorRect sc{0u, 0u, 640u, 480u};
        CHECK(a750::A750GraphicsEncoder::emit_rasterizer_state(
            s, a750::CullMode::None, a750::FrontFace::CounterClockwise,
            false /* clip_depth_clamp */, false /* poly_offset */, false /* multiview */,
            true /* vp_xform */, true /* opengl_mode */));
        CHECK(a750::A750GraphicsEncoder::emit_set_viewport_scissor(s, vp, sc, true /* opengl_mode */));
        bool saw_cl_cntl_gl = false, saw_zclamp_zero = false;
        for (size_t i = 0u; i < s.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < s.size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = buf[i + 1u + k];
                    if (r == a750::regs::kGrasClCntl) {
                        CHECK((v & (1u << 6u)) == 0u); // ZERO_GB_SCALE_Z cleared!
                        saw_cl_cntl_gl = true;
                    }
                    if (r == a750::regs::kGrasClViewportZClampBase) {
                        CHECK(v == 0u); // 2*0.5 - 1.0 == 0.0f!
                        saw_zclamp_zero = true;
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(saw_cl_cntl_gl && saw_zclamp_zero);
    }
    // 2. A7XX LRZ registers: kGrasLrzDepthBufferInfo (0x8113=4 for D32F), Z_FUNC[13:11], no A6XX bit 9,
    //    plus LrzCacheInvalidate (0x28) & LrzCacheFlush (0x26) events!
    {
        gmem::RenderPassConfig cfg{};
        cfg.target_width = 512u; cfg.target_height = 512u;
        cfg.colors[0].active = true; cfg.colors[0].format = gmem::PixelFormat::BGRA8Unorm;
        cfg.colors[0].load = gmem::LoadAction::Clear; cfg.colors[0].store = gmem::StoreAction::Store;
        cfg.depth.active = true; cfg.depth.format = gmem::PixelFormat::Depth32Float;
        cfg.depth.load = gmem::LoadAction::Clear; cfg.depth.store = gmem::StoreAction::DontCare;
        const gmem::GmemPlan plan = gmem::GmemPlanner::plan(cfg);
        const a750::LrzBufferLayout llay = a750::compute_lrz_layout(512u, 512u, 1u);
        a750::RenderPassTargetDesc pass{};
        pass.width = 512u; pass.height = 512u;
        pass.colors[0].active = true; pass.colors[0].gpu_va = 0x101000000ull;
        pass.colors[0].pitch_bytes = 2048u; pass.colors[0].format = gmem::PixelFormat::BGRA8Unorm;
        pass.colors[0].load = gmem::LoadAction::Clear; pass.colors[0].store = gmem::StoreAction::Store;
        pass.depth.active = true; pass.depth.gpu_va = 0x102000000ull;
        pass.depth.pitch_bytes = 2048u; pass.depth.format = gmem::PixelFormat::Depth32Float;
        pass.depth.load = gmem::LoadAction::Clear; pass.depth.store = gmem::StoreAction::DontCare;
        pass.lrz.enabled = true;
        pass.lrz.direction_greater = false;
        pass.lrz.enable_write_in_binning = true;
        pass.lrz.buffer_gpu_va = 0x103000000ull;
        pass.lrz.pitch_bytes = llay.pitch_bytes;
        pass.lrz.height_blocks = llay.height_blocks;
        pass.lrz.fast_clear_gpu_va = 0x103010000ull;
        a750::VscBinningBuffers vsc{};
        vsc.draw_stream_iova = 0x104000000ull; vsc.draw_stream_stride = 65536u;
        vsc.prim_stream_iova = 0x104100000ull; vsc.prim_stream_stride = 65536u;
        vsc.size_iova = 0x104200000ull; vsc.unk_strm_iova = 0x104210000ull;
        vsc.pipe_w = 1u; vsc.pipe_h = 1u; vsc.num_pipes = plan.num_bins_x * plan.num_bins_y;

        std::vector<uint32_t> buf(4096u, 0u);
        Pm4Stream s(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_a2d_clear_lrz(s, pass.lrz, 1.0f, false));
        CHECK(a750::A750GraphicsEncoder::emit_begin_vsc_binning(s, pass, plan, vsc));
        CHECK(a750::A750GraphicsEncoder::emit_end_vsc_binning(s, 0ull, true));
        CHECK(a750::A750GraphicsEncoder::emit_begin_render_pass_gmem(s, pass, plan, true, false));
        CHECK(a750::A750GraphicsEncoder::emit_end_render_pass_gmem(s, true, true, true));

        bool saw_db_info = false, saw_cb_cntl = false, saw_zfunc_less = false;
        bool saw_lrz_inv = false, saw_lrz_flush = false;
        for (size_t i = 0u; i < s.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < s.size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = buf[i + 1u + k];
                    if (r == a750::regs::kGrasLrzDepthBufferInfo && v == 4u) saw_db_info = true;
                    if (r == a750::regs::kGrasLrzCbCntl && v == 0u) saw_cb_cntl = true;
                    if (r == a750::regs::kGrasLrzCntl && (v & 1u) != 0u) {
                        CHECK((v & (1u << 9u)) == 0u); // Never emit A6XX bit 9!
                        if (((v >> 11u) & 0x7u) == 3u) saw_zfunc_less = true; // FUNC_LEQUAL=3
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                    const uint32_t ev = buf[i + 1u] & 0xffu;
                    if (ev == static_cast<uint32_t>(a750::A7xxEvent::LrzCacheInvalidate)) saw_lrz_inv = true;
                    if (ev == static_cast<uint32_t>(a750::A7xxEvent::LrzCacheFlush)) saw_lrz_flush = true;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(saw_db_info && saw_cb_cntl && saw_zfunc_less && saw_lrz_inv && saw_lrz_flush);
    }
    std::puts("M3 V66 OpenGL Z-clip, RB_CCU_CNTL=0x4, UBWC >>7/>>4, and A7XX LRZ registers/events verified.");
}

void test_v68_trifan_gmem_fast_clear_disable_and_clear_last() {
    using namespace snapmetal;
    // 1. TriangleFan (DI_PT_TRIFAN = 5) direct & indexed draws (Bilibili 4-vertex GL_TRIANGLE_FAN video quad)
    {
        std::vector<uint32_t> buf(256u, 0u);
        Pm4Stream s(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_draw(s, a750::PrimitiveTopology::TriangleFan, 4u, 1u, 0u, 0u));
        CHECK(a750::A750GraphicsEncoder::emit_draw_indexed(
            s, a750::PrimitiveTopology::TriangleFan, a750::IndexType::Uint16, 0x105000000ull, 4u, 1u, 0, 0u));
        uint32_t direct_hdr = 0u, indexed_hdr = 0u;
        bool saw_pc_restart = false, saw_vpc_restart = false, saw_restart_idx = false;
        for (size_t i = 0u; i < s.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_DRAW_INDX_OFFSET) && cnt >= 1u) {
                    const uint32_t d0 = buf[i + 1u];
                    if (direct_hdr == 0u) direct_hdr = d0;
                    else indexed_hdr = d0;
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < s.size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = buf[i + 1u + k];
                    if (r == a750::regs::kPcCntl && v == 1u) saw_pc_restart = true;
                    if (r == a750::regs::kVpcPcCntl && v == 1u) saw_vpc_restart = true;
                    if (r == a750::regs::kPcRestartIndex && v == 0xffffu) saw_restart_idx = true;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK((direct_hdr & 0x3fu) == 5u);  // DI_PT_TRIFAN = 5
        CHECK((indexed_hdr & 0x3fu) == 5u); // DI_PT_TRIFAN = 5
        CHECK(saw_pc_restart && saw_vpc_restart && saw_restart_idx);
    }
    // 2. disable_gmem_fast_clear sets RB_CCU_CNTL bit 0 (and resets to 0 on end), and
    //    BLIT_EVENT_CLEAR sets RB_RESOLVE_OPERATION.LAST (1<<8) + emits CcuResolveClean (0x14).
    {
        gmem::RenderPassConfig cfg{};
        cfg.target_width = 192u; cfg.target_height = 192u;
        cfg.colors[0].active = true; cfg.colors[0].format = gmem::PixelFormat::RGBA16Float;
        cfg.colors[0].load = gmem::LoadAction::Clear; cfg.colors[0].store = gmem::StoreAction::Store;
        const gmem::GmemPlan plan = gmem::GmemPlanner::plan(cfg);
        a750::RenderPassTargetDesc pass{};
        pass.width = 192u; pass.height = 192u;
        pass.disable_gmem_fast_clear = true;
        pass.concurrent_resolve = true;
        pass.colors[0].active = true; pass.colors[0].gpu_va = 0x106000000ull;
        pass.colors[0].pitch_bytes = 192u * 8u; pass.colors[0].format = gmem::PixelFormat::RGBA16Float;
        pass.colors[0].load = gmem::LoadAction::Clear; pass.colors[0].store = gmem::StoreAction::Store;

        std::vector<uint32_t> buf(2048u, 0u);
        Pm4Stream s(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_begin_render_pass_gmem(s, pass, plan, false, false));
        CHECK(a750::A750GraphicsEncoder::emit_gmem_tile_pass_begin(s, pass, plan, 0u, 0u));
        CHECK(a750::A750GraphicsEncoder::emit_end_render_pass_gmem(s, false, true, false, true));

        bool saw_ccu_disable = false, saw_ccu_reset = false;
        bool saw_clear_last = false, saw_resolve_clean = false, saw_end_resolve_grp = false;
        for (size_t i = 0u; i < s.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < s.size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = buf[i + 1u + k];
                    if (r == a750::regs::kRbCcuCntl) {
                        if (v == 0x5u) saw_ccu_disable = true;
                        if (saw_ccu_disable && v == 0u) saw_ccu_reset = true;
                    }
                    if (r == a750::regs::kRbResolveOperation && (v & (1u << 8u)) != 0u) {
                        saw_clear_last = true;
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                    const uint32_t ev = buf[i + 1u] & 0xffu;
                    if (ev == static_cast<uint32_t>(a750::A7xxEvent::CcuResolveClean)) saw_resolve_clean = true;
                    if (ev == static_cast<uint32_t>(a750::A7xxEvent::CcuEndResolveGroup)) saw_end_resolve_grp = true;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(saw_ccu_disable && saw_ccu_reset && saw_clear_last && saw_resolve_clean && !saw_end_resolve_grp);
    }
    std::puts("M3 V68 TriangleFan (DI_PT_TRIFAN=5), RB_CCU_CNTL fast-clear disable, and BLIT_EVENT_CLEAR LAST/CcuResolveClean verified.");
}

void test_v83_a7xx_lrz_silicon_clear_cb_and_cntl2() {
    using namespace snapmetal;
    // 1. Hardware A7XX LRZ_CLEAR (0x25) sequence programs exact a6xx.xml bitfields:
    //    GRAS_LRZ_BUFFER_BASE (0x8103/0x8104), GRAS_LRZ_BUFFER_PITCH (0x8105: PITCH[7:0] shr=6,
    //    ARRAY_PITCH[28:10] shr=8), GRAS_LRZ_FAST_CLEAR_BUFFER_BASE (0x8106/0x8107),
    //    GRAS_LRZ_VIEW_INFO (0x810a = 1u << 16u), GRAS_LRZ_DEPTH_BUFFER_INFO (0x8113 = 4),
    //    GRAS_LRZ_CB_CNTL (0x8007: DOUBLE_BUFFER_PITCH[31:8] shr=8), GRAS_LRZ_DEPTH_CLEAR (0x8111),
    //    followed by LrzClear (0x25) + LrzCacheFlush (0x26) + WFI + LrzCacheInvalidate (0x28) + WFI.
    {
        a750::LrzBufferDesc lrz{};
        lrz.enabled = true;
        lrz.direction_greater = true;
        lrz.enable_write_in_binning = true;
        lrz.fc_enable = true;
        lrz.buffer_gpu_va = 0x104000000ull;
        lrz.fast_clear_gpu_va = 0x104100000ull;
        lrz.pitch_bytes = 512u;
        lrz.height_blocks = 128u;
        lrz.array_pitch_bytes = 65536u;
        lrz.double_buffer_pitch_bytes = 65536u;
        lrz.depth_format = 4u; // DEPTH6_32

        std::vector<uint32_t> buf(256u, 0u);
        Pm4Stream s(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_a2d_clear_lrz(s, lrz, 0.0f, false));

        uint32_t got_pitch = 0u, got_view = 0u, got_cb = 0u, got_depth_clear = 0xffffffffu;
        uint32_t got_depth_info = 0u;
        uint64_t got_fc_va = 0ull;
        bool saw_lrz_clear = false, saw_lrz_flush = false, saw_lrz_inval = false;
        bool saw_cp_blit = false;
        for (size_t i = 0u; i < s.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < s.size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = buf[i + 1u + k];
                    if (r == a750::regs::kGrasLrzBufferPitch) got_pitch = v;
                    if (r == a750::regs::kGrasLrzDepthView) got_view = v;
                    if (r == a750::regs::kGrasLrzCbCntl) got_cb = v;
                    if (r == a750::regs::kGrasLrzDepthClear) got_depth_clear = v;
                    if (r == a750::regs::kGrasLrzDepthBufferInfo) got_depth_info = v;
                    if (r == a750::regs::kGrasLrzFastClearBufferBaseLo) {
                        got_fc_va = (got_fc_va & 0xffffffff00000000ull) | v;
                    }
                    if (r == static_cast<uint16_t>(a750::regs::kGrasLrzFastClearBufferBaseLo + 1u)) {
                        got_fc_va = (got_fc_va & 0xffffffffull) | (static_cast<uint64_t>(v) << 32u);
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                    const uint32_t ev = buf[i + 1u] & 0xffu;
                    if (ev == static_cast<uint32_t>(a750::A7xxEvent::LrzClear)) saw_lrz_clear = true;
                    if (ev == static_cast<uint32_t>(a750::A7xxEvent::LrzCacheFlush)) saw_lrz_flush = true;
                    if (ev == static_cast<uint32_t>(a750::A7xxEvent::LrzCacheInvalidate)) saw_lrz_inval = true;
                }
                if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_BLIT)) saw_cp_blit = true;
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(got_pitch == ((512u >> 6u) | ((65536u >> 8u) << 10u)));
        CHECK(got_view == (1u << 16u));
        CHECK(got_cb == ((65536u >> 8u) << 8u));
        CHECK(got_depth_clear == 0u);
        CHECK(got_depth_info == 4u);
        CHECK(got_fc_va == 0x104100000ull);
        CHECK(saw_lrz_clear && saw_lrz_flush && saw_lrz_inval);
        CHECK(!saw_cp_blit); // Hardware LRZ_CLEAR handles FC clear without slow A2D fill!
    }

    // 1b. v84 A7XX LRZ invariants:
    //     - compute_lrz_layout().fast_clear_bytes == 0x1800u
    //     - GRAS_LRZ_CNTL == 1u and GRAS_LRZ_CNTL2 == (1u | (fc<<1)) immediately before LrzClear (0x25)
    //     - GRAS_LRZ_DEPTH_CLEAR emitted on BOTH BV (emit_begin_vsc_binning) and BR (emit_begin_render_pass_gmem)
    //     - LrzCacheFlush emitted BEFORE zeroing GRAS_LRZ_CNTL* in emit_end_render_pass_gmem
    //     - !fc_enable dirties fc1 (1024 B) via A2D fill after clearing lrz_bo
    {
        const a750::LrzBufferLayout llay = a750::compute_lrz_layout(1200u, 2670u, 1u);
        CHECK(llay.valid && llay.fast_clear_bytes == 0x1800u);

        auto check_lrz_clear_cntl = [](const uint32_t* d, size_t n, uint32_t want_cntl2) {
            uint32_t last_cntl = 0xffffffffu, last_cntl2 = 0xffffffffu;
            bool saw_clear = false;
            bool saw_dc = false;
            for (size_t i = 0u; i < n;) {
                const uint32_t hdr = d[i];
                if ((hdr >> 28u) == 4u) {
                    const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && i + 1u + k < n; ++k) {
                        const uint16_t r = static_cast<uint16_t>(reg + k);
                        const uint32_t v = d[i + 1u + k];
                        if (r == a750::regs::kGrasLrzCntl) last_cntl = v;
                        if (r == a750::regs::kGrasLrzCntl2) last_cntl2 = v;
                        if (r == a750::regs::kGrasLrzDepthClear) saw_dc = true;
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u &&
                        (d[i + 1u] & 0xffu) == static_cast<uint32_t>(a750::A7xxEvent::LrzClear)) {
                        CHECK(last_cntl == 1u);
                        CHECK(last_cntl2 == want_cntl2);
                        saw_clear = true;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(saw_clear && saw_dc);
        };

        a750::LrzBufferDesc lrz_fc{};
        lrz_fc.enabled = true;
        lrz_fc.fc_enable = true;
        lrz_fc.buffer_gpu_va = 0x104000000ull;
        lrz_fc.fast_clear_gpu_va = 0x104100000ull;
        lrz_fc.pitch_bytes = 512u;
        lrz_fc.height_blocks = 128u;
        std::vector<uint32_t> fc_buf(256u, 0u);
        Pm4Stream fc_s(fc_buf.data(), fc_buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_a2d_clear_lrz(fc_s, lrz_fc, 0.0f, false));
        check_lrz_clear_cntl(fc_buf.data(), fc_s.size_dwords(), 0x3u);

        a750::LrzBufferDesc lrz_nofc = lrz_fc;
        lrz_nofc.fc_enable = false;
        std::vector<uint32_t> nofc_buf(512u, 0u);
        Pm4Stream nofc_s(nofc_buf.data(), nofc_buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_a2d_clear_lrz(nofc_s, lrz_nofc, 1.0f, false));
        check_lrz_clear_cntl(nofc_buf.data(), nofc_s.size_dwords(), 0x1u);
        uint32_t a2d_blits = 0u;
        bool saw_fc_dst = false;
        for (size_t i = 0u; i < nofc_s.size_dwords();) {
            const uint32_t hdr = nofc_buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < nofc_s.size_dwords(); ++k) {
                    if (static_cast<uint16_t>(reg + k) == a750::regs::kRbA2dDestBufferBaseLo &&
                        nofc_buf[i + 1u + k] == 0x04100000u) {
                        saw_fc_dst = true;
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_BLIT)) ++a2d_blits;
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(a2d_blits == 2u && saw_fc_dst);

        gmem::RenderPassConfig cfg{};
        cfg.target_width = 512u; cfg.target_height = 512u;
        cfg.colors[0].active = true; cfg.colors[0].format = gmem::PixelFormat::BGRA8Unorm;
        cfg.colors[0].load = gmem::LoadAction::Clear; cfg.colors[0].store = gmem::StoreAction::Store;
        cfg.depth.active = true; cfg.depth.format = gmem::PixelFormat::Depth32Float;
        cfg.depth.load = gmem::LoadAction::Clear; cfg.depth.store = gmem::StoreAction::Store;
        const gmem::GmemPlan plan = gmem::GmemPlanner::plan(cfg);
        a750::RenderPassTargetDesc p2{};
        p2.width = 512u; p2.height = 512u;
        p2.colors[0].active = true; p2.colors[0].gpu_va = 0x101000000ull;
        p2.colors[0].pitch_bytes = 2048u; p2.colors[0].format = gmem::PixelFormat::BGRA8Unorm;
        p2.colors[0].load = gmem::LoadAction::Clear; p2.colors[0].store = gmem::StoreAction::Store;
        p2.depth.active = true; p2.depth.gpu_va = 0x102000000ull;
        p2.depth.pitch_bytes = 2048u; p2.depth.format = gmem::PixelFormat::Depth32Float;
        p2.depth.load = gmem::LoadAction::Clear; p2.depth.store = gmem::StoreAction::Store;
        p2.lrz = lrz_fc;
        p2.lrz.enable_write_in_binning = false; // Read-only LRZ must set FORCE_LRZ_WRITE_DIS!
        p2.lrz.reused_from_prev = false;
        p2.lrz.clear_depth = 0.0f;
        a750::VscBinningBuffers vsc2{};
        vsc2.draw_stream_iova = 0x105000000ull; vsc2.prim_stream_iova = 0x105100000ull;
        vsc2.size_iova = 0x105200000ull; vsc2.pipe_w = 1u; vsc2.pipe_h = 1u; vsc2.num_pipes = 1u;

        std::vector<uint32_t> bv2(512u, 0u);
        Pm4Stream bv2_s(bv2.data(), bv2.size());
        CHECK(a750::A750GraphicsEncoder::emit_begin_vsc_binning(bv2_s, p2, plan, vsc2));
        check_lrz_clear_cntl(bv2.data(), bv2_s.size_dwords(), 0x3u);

        std::vector<uint32_t> br2(512u, 0u);
        Pm4Stream br2_s(br2.data(), br2.size());
        CHECK(a750::A750GraphicsEncoder::emit_begin_render_pass_gmem(br2_s, p2, plan, true, false));
        bool saw_br_dc = false, saw_br_wdis = false;
        for (size_t i = 0u; i < br2_s.size_dwords();) {
            const uint32_t hdr = br2[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < br2_s.size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = br2[i + 1u + k];
                    if (r == a750::regs::kGrasLrzDepthClear && v == 0u) saw_br_dc = true;
                    if (r == a750::regs::kRbCntl && (v & (1u << 21u)) != 0u &&
                        ((v >> 24u) & 0x7u) == 0u) {
                        saw_br_wdis = true;
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(saw_br_dc && saw_br_wdis);

        std::vector<uint32_t> end2(512u, 0u);
        Pm4Stream end2_s(end2.data(), end2.size());
        CHECK(a750::A750GraphicsEncoder::emit_end_render_pass_gmem(
            end2_s, true, true, false, false, false, false, true, true));
        size_t flush_pos = SIZE_MAX, zero_cntl_pos = SIZE_MAX;
        uint32_t cntl_before_flush = 0xffffffffu, cntl2_before_flush = 0xffffffffu;
        for (size_t i = 0u; i < end2_s.size_dwords();) {
            const uint32_t hdr = end2[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < end2_s.size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = end2[i + 1u + k];
                    if (r == a750::regs::kGrasLrzCntl) {
                        if (flush_pos == SIZE_MAX) cntl_before_flush = v;
                        if (v == 0u && zero_cntl_pos == SIZE_MAX) zero_cntl_pos = i;
                    }
                    if (r == a750::regs::kGrasLrzCntl2 && flush_pos == SIZE_MAX) {
                        cntl2_before_flush = v;
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u &&
                    (end2[i + 1u] & 0xffu) == static_cast<uint32_t>(a750::A7xxEvent::LrzCacheFlush)) {
                    flush_pos = i;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(flush_pos != SIZE_MAX && zero_cntl_pos != SIZE_MAX && flush_pos < zero_cntl_pos);
        CHECK(cntl_before_flush == 1u && cntl2_before_flush == 0x3u);
    }

    // 2. BV vs BR register consistency:
    //    - BV sets GRAS_LRZ_CNTL with LRZ_WRITE (bit 1) + DIR_WRITE (bit 8) and GRAS_LRZ_CNTL2 = 0x3.
    //    - BR sets GRAS_LRZ_CNTL with LRZ_WRITE=0, DIR_WRITE=0, and identical GRAS_LRZ_CNTL2 = 0x3,
    //      GRAS_LRZ_CB_CNTL, and GRAS_LRZ_BUFFER_PITCH (including ARRAY_PITCH).
    //    - filter_vsc_binning_ib2 preserves GRAS_LRZ_CNTL2, and build_vsc_tile_replay_ib2 strips
    //      BOTH LRZ_WRITE (bit 1) and DIR_WRITE (bit 8) from per-draw GRAS_LRZ_CNTL!
    {
        gmem::RenderPassConfig cfg{};
        cfg.target_width = 512u; cfg.target_height = 512u;
        cfg.colors[0].active = true; cfg.colors[0].format = gmem::PixelFormat::RGBA16Float;
        cfg.colors[0].load = gmem::LoadAction::Clear; cfg.colors[0].store = gmem::StoreAction::Store;
        cfg.depth.active = true; cfg.depth.format = gmem::PixelFormat::Depth32Float;
        cfg.depth.load = gmem::LoadAction::Clear; cfg.depth.store = gmem::StoreAction::Store;
        const gmem::GmemPlan plan = gmem::GmemPlanner::plan(cfg);
        CHECK(plan.valid && plan.uses_gmem);

        a750::RenderPassTargetDesc pass{};
        pass.width = 512u; pass.height = 512u;
        pass.concurrent_binning = true;
        pass.colors[0].active = true; pass.colors[0].gpu_va = 0x101000000ull;
        pass.colors[0].pitch_bytes = 4096u; pass.colors[0].format = gmem::PixelFormat::RGBA16Float;
        pass.colors[0].load = gmem::LoadAction::Clear; pass.colors[0].store = gmem::StoreAction::Store;
        pass.depth.active = true; pass.depth.gpu_va = 0x102000000ull;
        pass.depth.pitch_bytes = 2048u; pass.depth.format = gmem::PixelFormat::Depth32Float;
        pass.depth.load = gmem::LoadAction::Clear; pass.depth.store = gmem::StoreAction::Store;
        pass.lrz.enabled = true;
        pass.lrz.direction_greater = true;
        pass.lrz.enable_write_in_binning = true;
        pass.lrz.fc_enable = true;
        pass.lrz.buffer_gpu_va = 0x104000000ull;
        pass.lrz.fast_clear_gpu_va = 0x104100000ull;
        pass.lrz.pitch_bytes = 256u;
        pass.lrz.height_blocks = 64u;
        pass.lrz.array_pitch_bytes = 16384u;
        pass.lrz.double_buffer_pitch_bytes = 16384u;
        pass.lrz.depth_format = 4u;

        a750::VscBinningBuffers vsc{};
        vsc.draw_stream_iova = 0x105000000ull;
        vsc.prim_stream_iova = 0x105100000ull;
        vsc.size_iova = 0x105200000ull;
        vsc.draw_stream_stride = 65536u;
        vsc.prim_stream_stride = 65536u;
        vsc.pipe_w = 1u; vsc.pipe_h = 1u; vsc.num_pipes = 1u;

        auto scan_lrz_regs = [](const uint32_t* d, size_t n, uint32_t* out_cntl,
                                uint32_t* out_cntl2, uint32_t* out_pitch, uint32_t* out_cb) {
            for (size_t i = 0u; i < n;) {
                const uint32_t hdr = d[i];
                if ((hdr >> 28u) == 4u) {
                    const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && i + 1u + k < n; ++k) {
                        const uint16_t r = static_cast<uint16_t>(reg + k);
                        const uint32_t v = d[i + 1u + k];
                        if (r == a750::regs::kGrasLrzCntl) *out_cntl = v;
                        if (r == a750::regs::kGrasLrzCntl2) *out_cntl2 = v;
                        if (r == a750::regs::kGrasLrzBufferPitch) *out_pitch = v;
                        if (r == a750::regs::kGrasLrzCbCntl) *out_cb = v;
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    i += 1u + (hdr & 0x7fffu);
                } else {
                    ++i;
                }
            }
        };

        std::vector<uint32_t> bv_buf(512u, 0u);
        Pm4Stream bv_s(bv_buf.data(), bv_buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_begin_vsc_binning(bv_s, pass, plan, vsc));
        uint32_t bv_cntl = 0u, bv_cntl2 = 0u, bv_pitch = 0u, bv_cb = 0u;
        scan_lrz_regs(bv_buf.data(), bv_s.size_dwords(), &bv_cntl, &bv_cntl2, &bv_pitch, &bv_cb);
        CHECK((bv_cntl & (1u << 0u)) != 0u);  // ENABLE
        CHECK((bv_cntl & (1u << 1u)) != 0u);  // LRZ_WRITE
        CHECK((bv_cntl & (1u << 2u)) != 0u);  // GREATER
        CHECK((bv_cntl & (1u << 8u)) != 0u);  // DIR_WRITE
        CHECK((bv_cntl & ((1u << 3u) | (1u << 9u))) == 0u); // No A6XX bits on A7XX!
        CHECK(bv_cntl2 == 0x3u);              // DISABLE_ON_WRONG_DIR | FC_ENABLE
        CHECK(bv_pitch == ((256u >> 6u) | ((16384u >> 8u) << 10u)));
        CHECK(bv_cb == ((16384u >> 8u) << 8u));

        std::vector<uint32_t> br_buf(512u, 0u);
        Pm4Stream br_s(br_buf.data(), br_buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_begin_render_pass_gmem(br_s, pass, plan, true, false));
        uint32_t br_cntl = 0u, br_cntl2 = 0u, br_pitch = 0u, br_cb = 0u;
        scan_lrz_regs(br_buf.data(), br_s.size_dwords(), &br_cntl, &br_cntl2, &br_pitch, &br_cb);
        CHECK((br_cntl & (1u << 0u)) != 0u);  // ENABLE
        CHECK((br_cntl & (1u << 1u)) == 0u);  // LRZ_WRITE=0 in BR
        CHECK((br_cntl & (1u << 8u)) == 0u);  // DIR_WRITE=0 in BR
        CHECK(br_cntl2 == 0x3u);
        CHECK(br_pitch == bv_pitch);
        CHECK(br_cb == bv_cb);

        // Verify per-draw IB2 filtering (BV keeps GRAS_LRZ_CNTL2 + DIR_WRITE; BR strips LRZ_WRITE & DIR_WRITE)
        std::vector<uint32_t> src_ib(64u, 0u);
        Pm4Stream src_s(src_ib.data(), src_ib.size());
        a750::DepthStencilDrawState ds{};
        ds.depth_test_enable = true;
        ds.depth_write_enable = true;
        ds.depth_compare = a750::CompareFunc::GreaterEqual;
        ds.emit_per_draw_lrz = true;
        ds.gras_lrz_cntl = bv_cntl;
        ds.gras_lrz_cntl2 = 0x3u;
        ds.rb_lrz_enable = true;
        CHECK(a750::A750GraphicsEncoder::emit_depth_stencil_state_fast(src_s, ds));
        CHECK(src_s.emit_draw_indx_offset(4u /* DI_PT_TRILIST */, 2u /* AUTO_INDEX */, 1u, 3u));

        std::vector<uint32_t> filt_bv(128u, 0u);
        Pm4Stream filt_bv_s(filt_bv.data(), filt_bv.size());
        CHECK(a750::A750GraphicsEncoder::filter_vsc_binning_ib2(
            src_ib.data(), src_s.size_dwords(), filt_bv_s));
        uint32_t f_bv_cntl = 0u, f_bv_cntl2 = 0u, f_d1 = 0u, f_d2 = 0u;
        scan_lrz_regs(filt_bv.data(), filt_bv_s.size_dwords(), &f_bv_cntl, &f_bv_cntl2, &f_d1, &f_d2);
        CHECK(f_bv_cntl == bv_cntl);
        CHECK(f_bv_cntl2 == 0x3u);

        std::vector<uint32_t> filt_br(128u, 0u);
        Pm4Stream filt_br_s(filt_br.data(), filt_br.size());
        auto dummy_stage = [](void*, const uint32_t*, size_t) noexcept -> uint64_t {
            return 0x106000000ull;
        };
        CHECK(a750::A750GraphicsEncoder::build_vsc_tile_replay_ib2(
            src_ib.data(), src_s.size_dwords(), filt_br_s, dummy_stage, nullptr));
        uint32_t f_br_cntl = 0u, f_br_cntl2 = 0u;
        scan_lrz_regs(filt_br.data(), filt_br_s.size_dwords(), &f_br_cntl, &f_br_cntl2, &f_d1, &f_d2);
        CHECK((f_br_cntl & ((1u << 1u) | (1u << 8u))) == 0u);
        CHECK((f_br_cntl & (1u << 0u)) != 0u);
        CHECK(f_br_cntl2 == 0x3u);
    }
    std::puts("M3 V83 A7XX hardware LRZ_CLEAR (0x25), GRAS_LRZ_CB_CNTL, ARRAY_PITCH, DIR_WRITE, and GRAS_LRZ_CNTL2 verified.");
}

} // namespace

int main() {
    test_tpl1_descriptors();
    test_sysmem_and_gmem_textured_quad_pipeline();
    test_v16_rasterizer_inactive_mrt_and_tile3_pitchalign();
    test_v18_point_line_psize_and_compute_lm_regs();
    test_v199_mrt_unused_slot_crossbar_and_branchstack();
    test_v1912_a750_uche_sync_lrz_and_active_mrt_count();
    test_v25_color_swap_gmem_clear_and_formats();
    test_v30_ubwc_r16f_rg8_layout_and_flag_shifts();
    test_v51_gmem_parallelism_lrz_ubwc_a2d_and_planner();
    test_v52g_a1bgr5_tex3d_min_layersz_and_422();
    test_v57_tile3_uav_descriptor_and_gmem_resolve_window();
    test_v66_opengl_zclip_and_a7xx_lrz_registers();
    test_v68_trifan_gmem_fast_clear_disable_and_clear_last();
    test_v83_a7xx_lrz_silicon_clear_cb_and_cntl2();
    std::puts("ALL SNAPMETAL M3 3D TESTS PASSED.");
    return 0;
}
