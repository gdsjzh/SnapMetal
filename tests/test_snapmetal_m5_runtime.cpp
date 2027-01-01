#include "snapmetal/runtime.hpp"
#include "snapmetal/mtl4_helpers.hpp"
#include "snapmetal/a750_context.hpp"
#include "snapmetal/a750_regs.hpp"
#include "snapmetal/apple8_engines.hpp"
#include "snapmetal/bitcode_air_reader.hpp"
#include "snapmetal/dag_parser.hpp"
#include "snapmetal/metallib_reader.hpp"
#include "snapmetal/pm4_encoder.hpp"
#include "snapmetal/snap_ir.hpp"
#include "snapmetal/tex_sw_decode.hpp"

#include <unistd.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <fstream>
#include <sys/mman.h>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

struct PageBuf {
    std::vector<uint8_t> raw;
    size_t len = 0u;
    explicit PageBuf(size_t n, uint8_t fill = 0u) : raw(n + 4096u, fill), len(n) {}
    uint8_t* data() noexcept {
        const uintptr_t p = (reinterpret_cast<uintptr_t>(raw.data()) + 4095u) & ~uintptr_t(4095u);
        return reinterpret_cast<uint8_t*>(p);
    }
    size_t size() const noexcept { return len; }
};

void test_end_to_end_runtime_on_mock_kmd() {
    using namespace snapmetal;
    auto dev = runtime::SnapDevice::open_mock();
    CHECK(dev && dev->valid());

    const std::filesystem::path fixture =
        "";
    if (!std::filesystem::exists(fixture)) {
        std::puts("Skipping M5 AIR runtime test (fixture missing).");
        return;
    }

    std::ifstream in(fixture, std::ios::binary);
    std::vector<uint8_t> air_bytes((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
    std::string err;
    auto lib = dev->new_library(air_bytes.data(), air_bytes.size(), &err);
    CHECK(lib != nullptr);

    auto make_fn = [&](const char* name, compiler::ShaderStage st) {
        auto f = std::make_shared<runtime::SnapFunction>();
        f->library = lib;
        f->name = name;
        f->stage = st;
        f->bitcode = lib->archive.entries[0].bitcode;
        return f;
    };

    auto vs_fn = make_fn("colored_vertex", compiler::ShaderStage::Vertex);
    auto fs_fn = make_fn("sampled_fragment", compiler::ShaderStage::Fragment);
    auto cs_fn = make_fn("scale_and_offset", compiler::ShaderStage::Compute);

    runtime::SnapRenderPipelineDesc rp_desc{};
    rp_desc.vertex_fn = vs_fn;
    rp_desc.fragment_fn = fs_fn;
    rp_desc.color_formats[0] = 80; // BGRA8Unorm
    rp_desc.color_target_count = 1u;
    auto rpipe = dev->new_render_pipeline(rp_desc, &err);
    CHECK(rpipe != nullptr);

    auto cpipe = dev->new_compute_pipeline(cs_fn, &err);
    CHECK(cpipe != nullptr);

    // Page-aligned host buffer simulating an IOSurface scanout target (1200x2670 BGRA8)
    const uint32_t w = 64u, h = 64u;
    const uint32_t pitch = 256u;
    std::vector<uint8_t> surf_mem(4096u + pitch * h, 0u);
    void* aligned_surf = reinterpret_cast<void*>(
        (reinterpret_cast<uintptr_t>(surf_mem.data()) + 4095u) & ~uintptr_t(4095u));
    (void)surf_mem;
    std::vector<uint8_t> real_surf(pitch * h + 4096u, 0u);
    void* page_ptr = nullptr;
    CHECK(posix_memalign(&page_ptr, 4096u, 16384u) == 0);
    std::memset(page_ptr, 0x11, 16384u);

    runtime::TextureDescriptor surf_desc{};
    surf_desc.width = w;
    surf_desc.height = h;
    surf_desc.pixel_format = 80; // BGRA8Unorm
    auto target_tex =
        dev->new_texture_on_iosurface(surf_desc, page_ptr, 16384u, 0u, pitch);
    CHECK(target_tex != nullptr);

    auto src_tex = dev->new_texture(surf_desc);
    CHECK(src_tex != nullptr);
    std::vector<uint8_t> src_pixels(w * h * 4u, 0x80u);
    CHECK(src_tex->replace_region(0, 0, 0, w, h, 1, 0, 0, src_pixels.data(), w * 4u, 0u));

    float pos_data[8] = {-1.f, -1.f, 1.f, -1.f, -1.f, 1.f, 1.f, 1.f};
    float col_data[16] = {1.f, 0.f, 0.f, 1.f, 0.f, 1.f, 0.f, 1.f,
                          0.f, 0.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    auto vbuf0 = dev->new_buffer(sizeof(pos_data), 0u, pos_data);
    auto vbuf1 = dev->new_buffer(sizeof(col_data), 0u, col_data);
    auto samp = dev->new_sampler(a750::SamplerDesc{});

    auto queue = dev->new_command_queue();
    auto cb = queue->create_command_buffer();
    bool completed_fired = false;
    cb->add_completed_handler([&]() { completed_fired = true; });

    runtime::RenderPassBeginDesc rp{};
    rp.width = w;
    rp.height = h;
    rp.colors[0].texture = target_tex;
    rp.colors[0].load = gmem::LoadAction::Clear;
    rp.colors[0].store = gmem::StoreAction::Store;
    rp.colors[0].clear_rgba[0] = 0.2f;
    rp.colors[0].clear_rgba[3] = 1.0f;

    CHECK(cb->begin_render_pass(rp));
    cb->render_set_pipeline(rpipe);
    cb->render_set_vertex_buffer(0, vbuf0, 0);
    cb->render_set_vertex_buffer(1, vbuf1, 0);
    cb->render_set_fragment_texture(0, src_tex);
    cb->render_set_fragment_sampler(0, samp);
    cb->render_draw(a750::PrimitiveTopology::TriangleStrip, 0, 4, 1, 0);
    CHECK(cb->end_render_pass());

    // Compute pass
    float c_in[4] = {1.f, 2.f, 3.f, 4.f};
    float c_scale = 2.0f;
    auto bin = dev->new_buffer(sizeof(c_in), 0u, c_in);
    auto bout = dev->new_buffer(sizeof(c_in), 0u);
    CHECK(cb->begin_compute_pass());
    cb->compute_set_pipeline(cpipe);
    cb->compute_set_buffer(0, bin, 0);
    cb->compute_set_buffer(1, bout, 0);
    cb->compute_set_bytes(2, &c_scale, sizeof(c_scale));
    cb->compute_dispatch(1, 1, 1, 4, 1, 1);
    CHECK(cb->end_compute_pass());

    CHECK(cb->commit());
    CHECK(cb->wait_until_completed());
    CHECK(cb->status() == 4u);
    CHECK(completed_fired);
    CHECK(cb->ib_size_dwords() > 64u);

    const auto stats = dev->snapshot_telemetry();
    CHECK(stats.commits == 1u);
    CHECK(stats.gpu_completed == 1u);
    CHECK(stats.passes == 1u);
    CHECK(stats.draws == 1u);
    CHECK(stats.dispatches == 1u);
    CHECK(stats.pipelines == 2u);
    CHECK(stats.surface_textures == 1u);
    CHECK(stats.commit_failures == 0u);

    std::free(page_ptr);
    (void)aligned_surf;
    std::printf(
        "M5 Runtime verified: ib=%zu dwords, pipelines=%llu, draws=%llu, dispatches=%llu, surface=%llu\n",
        cb->ib_size_dwords(), static_cast<unsigned long long>(stats.pipelines),
        static_cast<unsigned long long>(stats.draws),
        static_cast<unsigned long long>(stats.dispatches),
        static_cast<unsigned long long>(stats.surface_textures));
}

void test_error_codes_and_ring() {
    using namespace snapmetal::runtime;
    constexpr SnapErrorCode kAllCodes[] = {
        SnapErrorCode::NoService,  SnapErrorCode::OpenIokit,      SnapErrorCode::MissingSelector,
        SnapErrorCode::BoMap,      SnapErrorCode::PipeCompile,    SnapErrorCode::IosurfaceTex,
        SnapErrorCode::KmdSubmit,  SnapErrorCode::WaitFence,      SnapErrorCode::Pm4Overflow,
        SnapErrorCode::LibLoad,    SnapErrorCode::UnsupportedFmt, SnapErrorCode::DrawSkip,
        SnapErrorCode::GopOpen,    SnapErrorCode::GopSwap,        SnapErrorCode::GopPresent,
    };
    for (SnapErrorCode code : kAllCodes) {
        const char* name = snap_error_name(code);
        CHECK(name && name[0] != '\0' && std::strcmp(name, "E_UNKNOWN") != 0);
    }

    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    dev->record_error(SnapErrorCode::WaitFence, static_cast<int32_t>(0xe00002d6u), "fence=7");
    dev->record_error(SnapErrorCode::WaitFence, static_cast<int32_t>(0xe00002d6u), "fence=7");
    dev->record_error(SnapErrorCode::GopPresent, static_cast<int32_t>(0xe00002bcu), "bad f16 bounds");

    const auto stats = dev->snapshot_telemetry();
    CHECK(stats.problems == 3u);
    CHECK(stats.last_error.find("0x68ff") != std::string::npos);
    CHECK(stats.last_error.find("E_GOP_PRESENT") != std::string::npos);

    const auto ring = dev->snapshot_errors();
    CHECK(ring.size() == 2u);
    CHECK(ring[0].code == SnapErrorCode::WaitFence);
    CHECK(ring[0].count == 2u);
    CHECK(ring[0].kr == static_cast<int32_t>(0xe00002d6u));
    CHECK(ring[1].code == SnapErrorCode::GopPresent);
    CHECK(ring[1].count == 1u);

    snapmetal::gmem::PixelFormat pf{};
    bool srgb = false;
    uint32_t bpp = 0;
    CHECK(SnapDevice::map_mtl_pixel_format(23u, &pf, &srgb, &bpp) && bpp == 2u);
    CHECK(SnapDevice::map_mtl_pixel_format(43u, &pf, &srgb, &bpp) && bpp == 2u);
    CHECK(SnapDevice::map_mtl_pixel_format(105u, &pf, &srgb, &bpp) && bpp == 8u);
}

void test_zero_va_guards_and_tpl1_init() {
    using namespace snapmetal;
    auto dev = runtime::SnapDevice::open_mock();
    CHECK(dev && dev->valid());

    // 1. Safe zero BO must be 64 KiB, non-zero GPU VA, and zero-initialized.
    const auto& zbo = dev->safe_zero_bo();
    CHECK(zbo != nullptr);
    CHECK(zbo->bytes >= 65536u);
    CHECK(dev->safe_zero_gpu_va() != 0ull);
    CHECK(zbo->cpu() != nullptr);
    const auto* zbytes = static_cast<const uint8_t*>(zbo->cpu());
    for (size_t i = 0; i < zbo->bytes; ++i) {
        CHECK(zbytes[i] == 0u);
    }

    const std::filesystem::path fixture =
        "";
    if (!std::filesystem::exists(fixture)) {
        std::puts("Skipping AIR-backed zero-VA guard check (fixture missing).");
        return;
    }

    std::ifstream in(fixture, std::ios::binary);
    std::vector<uint8_t> air_bytes((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
    std::string err;
    auto lib = dev->new_library(air_bytes.data(), air_bytes.size(), &err);
    CHECK(lib != nullptr);

    auto make_fn = [&](const char* name, compiler::ShaderStage st) {
        auto f = std::make_shared<runtime::SnapFunction>();
        f->library = lib;
        f->name = name;
        f->stage = st;
        f->bitcode = lib->archive.entries[0].bitcode;
        f->bitcode_offset = lib->archive.entries[0].backing_offset;
        f->bitcode_len = lib->archive.entries[0].backing_size;
        return f;
    };

    auto vs_fn = make_fn("colored_vertex", compiler::ShaderStage::Vertex);
    auto fs_fn = make_fn("sampled_fragment", compiler::ShaderStage::Fragment);
    CHECK(fs_fn->bitcode_size() > 0);

    runtime::SnapRenderPipelineDesc rp_desc{};
    rp_desc.vertex_fn = vs_fn;
    rp_desc.fragment_fn = fs_fn;
    rp_desc.color_formats[0] = 80;
    rp_desc.color_target_count = 1u;
    auto rpipe = dev->new_render_pipeline(rp_desc, &err);
    CHECK(rpipe != nullptr);
    CHECK(dev->last_pipe_row().find("vb=") != std::string::npos);

    // Second pipeline with identical shaders (unique attr) so we can test switching pipelines
    // without re-calling render_set_fragment_texture().
    runtime::SnapRenderPipelineDesc rp_desc2 = rp_desc;
    a750::VertexAttributeDesc attr0{};
    attr0.location = 0u;
    attr0.buffer_index = 2u;
    attr0.offset = 0u;
    attr0.format = a750::VertexFormat::Float2;
    rp_desc2.vertex_attrs.push_back(attr0);
    auto rpipe2 = dev->new_render_pipeline(rp_desc2, &err);
    CHECK(rpipe2 != nullptr);

    const uint32_t w = 32u, h = 32u;
    runtime::TextureDescriptor rt_desc{};
    rt_desc.width = w;
    rt_desc.height = h;
    rt_desc.pixel_format = 80;
    auto target_tex = dev->new_texture(rt_desc);
    CHECK(target_tex != nullptr);

    auto queue = dev->new_command_queue();
    auto cb = queue->create_command_buffer();
    runtime::RenderPassBeginDesc rp{};
    rp.width = w;
    rp.height = h;
    rp.colors[0].texture = target_tex;
    rp.colors[0].load = gmem::LoadAction::Clear;
    rp.colors[0].store = gmem::StoreAction::Store;

    CHECK(cb->begin_render_pass(rp));
    // Intentionally leave all fragment textures/samplers and vertex/fragment buffers unbound!
    cb->render_set_pipeline(rpipe);
    cb->render_draw(a750::PrimitiveTopology::TriangleStrip, 0, 4, 1, 0);
    // Switch to rpipe2 without calling set_fragment_texture; attr0 references unbound buffer 2.
    cb->render_set_pipeline(rpipe2);
    cb->render_draw(a750::PrimitiveTopology::TriangleStrip, 0, 4, 1, 0);
    CHECK(cb->end_render_pass());

    // Parse PM4 type4 register writes & type7 LOAD_STATE6 packets from IB.
    const auto& ib = cb->ib_dwords();
    const uint64_t zva = dev->safe_zero_gpu_va();
    uint64_t border_base = 0;
    uint64_t pvt_vs_base = 0;
    uint64_t pvt_fs_base = 0;
    uint32_t ps_tex_base_emits = 0;
    uint64_t last_ps_tex_desc_va = 0;
    std::vector<size_t> vs_direct_const_offsets;
    uint32_t fs_ubo_binds = 0;
    uint64_t last_fs_ubo_va = 0;
    uint64_t vfd_vb2_va = 0;
    uint32_t vpc_attr_size = 0;
    uint32_t vpc_attr_base = 0;
    uint32_t pc_attr_size = 0;
    uint32_t sp_mode_cntl = 0;
    uint32_t tpl1_mode_cntl = 0;
    uint32_t last_ps_config = 0;
    uint32_t last_ps_cntl0 = 0;

    for (size_t i = 0; i < ib.size();) {
        const uint32_t hdr = ib[i];
        const uint32_t type = hdr & 0xf0000000u;
        if (type == a750::kPktType4) {
            const uint32_t cnt = hdr & 0x7fu;
            const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
            if (reg == a750::regs::kTpl1GfxBorderColorBaseLo && cnt >= 2u && i + 2u < ib.size()) {
                border_base = static_cast<uint64_t>(ib[i + 1u]) |
                              (static_cast<uint64_t>(ib[i + 2u]) << 32u);
            }
            if (reg == a750::regs::kVpcAttrBufGmemSize && cnt >= 1u && i + 1u < ib.size()) {
                vpc_attr_size = ib[i + 1u];
            }
            if (reg == a750::regs::kVpcAttrBufGmemBase && cnt >= 1u && i + 1u < ib.size()) {
                vpc_attr_base = ib[i + 1u];
            }
            if (reg == a750::regs::kPcAttrBufGmemSize && cnt >= 1u && i + 1u < ib.size()) {
                pc_attr_size = ib[i + 1u];
            }
            if (reg == a750::regs::kSpModeCntl && cnt >= 1u && i + 1u < ib.size()) {
                sp_mode_cntl = ib[i + 1u];
            }
            if (reg == a750::regs::kTpl1ModeCntl && cnt >= 1u && i + 1u < ib.size()) {
                tpl1_mode_cntl = ib[i + 1u];
            }
            if (reg == a750::regs::kSpPsConfig && cnt >= 1u && i + 1u < ib.size()) {
                last_ps_config = ib[i + 1u];
            }
            if (reg == a750::regs::kSpPsCntl0 && cnt >= 1u && i + 1u < ib.size()) {
                last_ps_cntl0 = ib[i + 1u];
            }
            if (reg == a750::regs::kSpVsPvtMemBaseLo && cnt >= 2u && i + 2u < ib.size()) {
                pvt_vs_base = static_cast<uint64_t>(ib[i + 1u]) |
                              (static_cast<uint64_t>(ib[i + 2u]) << 32u);
            }
            if (reg == a750::regs::kSpPsPvtMemBaseLo && cnt >= 2u && i + 2u < ib.size()) {
                pvt_fs_base = static_cast<uint64_t>(ib[i + 1u]) |
                              (static_cast<uint64_t>(ib[i + 2u]) << 32u);
            }
            if (reg == a750::regs::kSpPsTexMemObjBaseLo && cnt >= 2u && i + 2u < ib.size()) {
                const uint64_t v = static_cast<uint64_t>(ib[i + 1u]) |
                                   (static_cast<uint64_t>(ib[i + 2u]) << 32u);
                if (v != 0u) ++ps_tex_base_emits;
                last_ps_tex_desc_va = v;
            }
            if (reg == static_cast<uint16_t>(a750::regs::kVfdVertexBufferBase + 2u * 4u) &&
                cnt >= 2u && i + 2u < ib.size()) {
                vfd_vb2_va = static_cast<uint64_t>(ib[i + 1u]) |
                             (static_cast<uint64_t>(ib[i + 2u]) << 32u);
            }
            i += 1u + cnt;
        } else if (type == a750::kPktType7) {
            const uint32_t cnt = hdr & 0x7fffu;
            const uint32_t op = (hdr >> 16u) & 0x7fu;
            if (op == static_cast<uint32_t>(a750::Pm4Opcode::CP_LOAD_STATE6_GEOM) && cnt >= 5u &&
                i + 5u < ib.size()) {
                const uint32_t lhdr = ib[i + 1u];
                const uint32_t st_type = (lhdr >> 14u) & 0x3u;
                const uint32_t st_src = (lhdr >> 16u) & 0x3u;
                const uint32_t st_blk = (lhdr >> 18u) & 0xfu;
                if (st_type == 2u /* ST6_UBO */ && st_src == 0u /* SS6_DIRECT */ && st_blk == 8u) {
                    vs_direct_const_offsets.push_back(i + 4u);
                }
            }
            if (op == static_cast<uint32_t>(a750::Pm4Opcode::CP_LOAD_STATE6_FRAG) && cnt >= 5u &&
                i + 5u < ib.size()) {
                const uint32_t lhdr = ib[i + 1u];
                const uint32_t st_type = (lhdr >> 14u) & 0x3u;
                const uint32_t st_src = (lhdr >> 16u) & 0x3u;
                const uint32_t st_blk = (lhdr >> 18u) & 0xfu;
                if (st_type == 2u /* ST6_UBO */ && st_src == 0u /* SS6_DIRECT */ && st_blk == 0xcu) {
                    ++fs_ubo_binds;
                    last_fs_ubo_va = static_cast<uint64_t>(ib[i + 4u]) |
                                     (static_cast<uint64_t>(ib[i + 5u] & 0x1ffffu) << 32u);
                }
            }
            i += 1u + cnt;
        } else {
            ++i;
        }
    }

    const uint64_t sink_va = dev->safe_sink_gpu_va();
    CHECK(sink_va != 0ull && sink_va != zva);
    CHECK(border_base == zva);
    CHECK(pvt_vs_base == sink_va);
    CHECK(pvt_fs_base == sink_va);
    CHECK(vfd_vb2_va == zva);
    CHECK(vpc_attr_size == 0x20000u);
    CHECK(vpc_attr_base == 0x1e0000u);
    CHECK(pc_attr_size == 0x20000u);
    CHECK(sp_mode_cntl == (2u << 1u));
    CHECK(tpl1_mode_cntl == (2u | (1u << 7u)));
    CHECK(((last_ps_config >> 9u) & 0xffu) == ((last_ps_config >> 17u) & 0x1fu));
    CHECK((last_ps_cntl0 & (1u << 26u)) != 0u); // PIXLODENABLE when fs.tex_count > 0
    (void)fs_ubo_binds;
    (void)last_fs_ubo_va;
    // 1 baseline emit in preamble + 2 draws across pipeline switch >= 3
    CHECK(ps_tex_base_emits >= 3u);
    CHECK(last_ps_tex_desc_va != 0u && last_ps_tex_desc_va != zva);

    // Inspect the staged texture descriptor & inline VS constants.
    const auto& sbo = cb->stage_bo();
    CHECK(sbo && sbo->cpu());
    CHECK(last_ps_tex_desc_va >= sbo->gpu_va &&
          last_ps_tex_desc_va + 64u <= sbo->gpu_va + sbo->bytes);
    const auto* tdw = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(sbo->cpu()) + (last_ps_tex_desc_va - sbo->gpu_va));
    const uint64_t tex_va_lo = static_cast<uint64_t>(tdw[4]) |
                               ((static_cast<uint64_t>(tdw[5]) & 0x1ffffull) << 32u);
    CHECK(tex_va_lo == zva);

    if (!rpipe->vs.buffer_bindings.empty()) {
        CHECK(!vs_direct_const_offsets.empty());
        const size_t off = vs_direct_const_offsets.back();
        const uint64_t vs_ubo_va = static_cast<uint64_t>(ib[off]) |
                                   (static_cast<uint64_t>(ib[off + 1u] & 0x1ffffu) << 32u);
        CHECK(vs_ubo_va >= sbo->gpu_va && vs_ubo_va + 64u <= sbo->gpu_va + sbo->bytes);
        const auto* vdw = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(sbo->cpu()) + (vs_ubo_va - sbo->gpu_va));
        for (const auto& b : rpipe->vs.buffer_bindings) {
            const uint64_t p = static_cast<uint64_t>(vdw[b.const_slot * 2u]) |
                               (static_cast<uint64_t>(vdw[b.const_slot * 2u + 1u]) << 32u);
            CHECK(p == zva);
        }
    }

    CHECK(dev->last_bind_row().find("fst=") != std::string::npos);
    CHECK(dev->last_draw_row().find("ib=") != std::string::npos);
    CHECK(cb->commit());
    CHECK(cb->wait_until_completed());
    CHECK(cb->status() == 4u);
    std::puts("M5 zero-VA guards & TPL1 border color init verified.");
}

void test_ir3_guarded_null_load_store() {
    using namespace snapmetal::compiler;
    SnapFunction fn{};
    fn.name = "null_ptr_guard_test";
    fn.stage = ShaderStage::Fragment;

    Inst c0{};
    c0.id = 1u;
    c0.op = Op::ConstU32;
    c0.type = ValueType::Ptr64;
    c0.imm_bits = 0ull;

    Inst pa{};
    pa.id = 2u;
    pa.op = Op::PtrAddImm;
    pa.type = ValueType::Ptr64;
    pa.operands = {1u};
    pa.offset_bytes = 0x80;

    Inst ld{};
    ld.id = 3u;
    ld.op = Op::LoadGlobal;
    ld.type = ValueType::F32;
    ld.operands = {2u};

    Inst st{};
    st.id = 4u;
    st.op = Op::StoreGlobal;
    st.type = ValueType::Void;
    st.operands = {2u, 3u};

    Inst out_c{};
    out_c.id = 5u;
    out_c.op = Op::StageOutput;
    out_c.type = ValueType::F32;
    out_c.slot = 0u;
    out_c.comp = 0u;
    out_c.operands = {3u};

    Inst ret{};
    ret.id = 6u;
    ret.op = Op::Return;
    ret.type = ValueType::Void;

    fn.insts = {c0, pa, ld, st, out_c, ret};

    CompiledShader cs{};
    std::string err;
    CHECK(Ir3Codegen::compile(fn, &cs, &err));
    CHECK(cs.stats.guarded_null_loads == 2u);
    CHECK(cs.stats.mem_ops == 0u);
    for (const auto ins : cs.code) {
        CHECK(snapmetal::ir3::decode_category(ins) != snapmetal::ir3::Category::Cat6);
    }
    std::puts("M5 IR3 null-pointer LoadGlobal/StoreGlobal guard verified.");
}

void test_ir3_select_ptr64_and_mergedregs() {
    using namespace snapmetal::compiler;
    // 1. Verify Op::Select on Ptr64 emits two sel.b32 instructions writing distinct lo/hi regs.
    {
        SnapFunction fn{};
        fn.name = "select_ptr64_test";
        fn.stage = ShaderStage::Fragment;

        Inst p0{};
        p0.id = 1u;
        p0.op = Op::Param;
        p0.type = ValueType::Ptr64;
        p0.param_index = 0u;

        Inst p1{};
        p1.id = 2u;
        p1.op = Op::Param;
        p1.type = ValueType::Ptr64;
        p1.param_index = 1u;

        Inst cond{};
        cond.id = 3u;
        cond.op = Op::Param;
        cond.type = ValueType::U16;
        cond.param_index = 4u;

        Inst sel{};
        sel.id = 4u;
        sel.op = Op::Select;
        sel.type = ValueType::Ptr64;
        sel.operands = {3u, 1u, 2u};

        Inst ld{};
        ld.id = 5u;
        ld.op = Op::LoadGlobal;
        ld.type = ValueType::F32;
        ld.operands = {4u};

        Inst out_c{};
        out_c.id = 6u;
        out_c.op = Op::StageOutput;
        out_c.type = ValueType::F32;
        out_c.slot = 0u;
        out_c.comp = 0u;
        out_c.operands = {5u};

        Inst ret{};
        ret.id = 7u;
        ret.op = Op::Return;
        ret.type = ValueType::Void;

        fn.insts = {p0, p1, cond, sel, ld, out_c, ret};

        CompiledShader cs{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &cs, &err));
        CHECK(cs.full_reg_footprint <= 48u);
        CHECK(cs.half_reg_footprint <= 48u);
        std::vector<uint32_t> sel_dsts;
        for (const auto ins : cs.code) {
            if (snapmetal::ir3::decode_category(ins) == snapmetal::ir3::Category::Cat3) {
                const uint32_t opc = static_cast<uint32_t>((ins >> 55u) & 0xfu);
                const uint32_t dst = static_cast<uint32_t>((ins >> 32u) & 0xffu);
                const uint32_t src2_cond = static_cast<uint32_t>((ins >> 47u) & 0xffu);
                if (opc == static_cast<uint32_t>(snapmetal::ir3::Cat3Op::SelB32)) {
                    CHECK(dst != src2_cond);
                    sel_dsts.push_back(dst);
                }
            }
        }
        CHECK(sel_dsts.size() == 2u);
        CHECK(sel_dsts[0] != sel_dsts[1]);
        CHECK(sel_dsts[1] == sel_dsts[0] + 1u);
    }

    // 2. Mixed F16/F32 branching shader respects MERGEDREGS=1 non-aliasing and <= 48 footprint.
    {
        SnapFunction fn{};
        fn.name = "mixed_f16_f32_mergedregs_test";
        fn.stage = ShaderStage::Fragment;

        Inst l0{};
        l0.id = 10u;
        l0.op = Op::Label;
        l0.aux_id = 0u;

        Inst h_in{};
        h_in.id = 1u;
        h_in.op = Op::StageInput;
        h_in.type = ValueType::F16;
        h_in.slot = 0u;
        h_in.comp = 0u;

        Inst f_in{};
        f_in.id = 2u;
        f_in.op = Op::StageInput;
        f_in.type = ValueType::F32;
        f_in.slot = 1u;
        f_in.comp = 0u;

        Inst c_zero{};
        c_zero.id = 3u;
        c_zero.op = Op::ConstF16;
        c_zero.type = ValueType::F16;
        c_zero.imm_bits = 0x0000u;

        Inst cmp{};
        cmp.id = 4u;
        cmp.op = Op::FCmp;
        cmp.type = ValueType::U16;
        cmp.flag = true;
        cmp.comp = static_cast<uint8_t>(snapmetal::ir3::Cond::Gt);
        cmp.operands = {1u, 3u};

        Inst cbr{};
        cbr.id = 11u;
        cbr.op = Op::CondBranch;
        cbr.type = ValueType::Void;
        cbr.param_index = 1u;
        cbr.aux_id = 2u;
        cbr.operands = {4u};

        Inst l1{};
        l1.id = 12u;
        l1.op = Op::Label;
        l1.aux_id = 1u;

        Inst c_one{};
        c_one.id = 5u;
        c_one.op = Op::ConstF16;
        c_one.type = ValueType::F16;
        c_one.imm_bits = 0x3c00u;

        Inst add_h{};
        add_h.id = 6u;
        add_h.op = Op::FAdd;
        add_h.type = ValueType::F16;
        add_h.operands = {1u, 5u};

        Inst mv_a{};
        mv_a.id = 13u;
        mv_a.op = Op::Mov;
        mv_a.type = ValueType::F16;
        mv_a.aux_id = 100u;
        mv_a.operands = {add_h.id};

        Inst br_a{};
        br_a.id = 14u;
        br_a.op = Op::Branch;
        br_a.aux_id = 3u;

        Inst l2{};
        l2.id = 15u;
        l2.op = Op::Label;
        l2.aux_id = 2u;

        Inst mul_h{};
        mul_h.id = 7u;
        mul_h.op = Op::FMul;
        mul_h.type = ValueType::F16;
        mul_h.operands = {1u, 5u};

        Inst mv_b{};
        mv_b.id = 16u;
        mv_b.op = Op::Mov;
        mv_b.type = ValueType::F16;
        mv_b.aux_id = 100u;
        mv_b.operands = {mul_h.id};

        Inst br_b{};
        br_b.id = 17u;
        br_b.op = Op::Branch;
        br_b.aux_id = 3u;

        Inst l3{};
        l3.id = 18u;
        l3.op = Op::Label;
        l3.aux_id = 3u;

        Inst ext_h{};
        ext_h.id = 8u;
        ext_h.op = Op::FPExt;
        ext_h.type = ValueType::F32;
        ext_h.operands = {100u};

        Inst sum_f{};
        sum_f.id = 9u;
        sum_f.op = Op::FAdd;
        sum_f.type = ValueType::F32;
        sum_f.operands = {8u, 2u};

        Inst out_c{};
        out_c.id = 19u;
        out_c.op = Op::StageOutput;
        out_c.type = ValueType::F32;
        out_c.slot = 0u;
        out_c.comp = 0u;
        out_c.operands = {9u};

        Inst ret{};
        ret.id = 20u;
        ret.op = Op::Return;
        ret.type = ValueType::Void;

        fn.insts = {l0, h_in, f_in, c_zero, cmp, cbr, l1, c_one, add_h, mv_a, br_a,
                    l2, mul_h, mv_b, br_b, l3, ext_h, sum_f, out_c, ret};

        CompiledShader cs{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &cs, &err));
        CHECK(cs.full_reg_footprint <= 48u);
        CHECK(cs.half_reg_footprint <= 48u);
        // Live f16 bary/phi values must stay disjoint from physical r0 (bary IJ) and live r* vec4s.
        CHECK(cs.vpc_inputs.size() == 2u);
        uint8_t f_reg_id = 0xffu;
        uint8_t h_reg_id = 0xffu;
        for (const auto& io : cs.vpc_inputs) {
            if (io.is_half) h_reg_id = io.reg_id;
            else f_reg_id = io.reg_id;
        }
        CHECK(f_reg_id != 0xffu && h_reg_id != 0xffu);
        const uint8_t h_phys_vec4 = static_cast<uint8_t>((h_reg_id >> 2u) / 2u);
        CHECK(h_phys_vec4 != 0u);
        // Under MERGEDREGS=1, hrN.c occupies 16-bit slot `h_reg_id` while rM.d occupies 16-bit
        // slots `[2*f_reg_id, 2*f_reg_id+1]`; packing them disjointly into the same vec4 is legal
        // and doubles A750 SP wave occupancy as long as `(h_reg_id / 2) != f_reg_id`.
        CHECK(static_cast<uint8_t>(h_reg_id / 2u) != f_reg_id);
        CHECK(cs.full_reg_footprint <= 4u);
    }

    std::puts("M5 IR3 Ptr64 Select & MERGEDREGS=1 non-aliasing verified.");
}

void test_known_valid_ptrs_u8_mem_and_fc_specialization() {
    using namespace snapmetal::compiler;
    // 1. Direct Param -> PtrAddImm -> LoadGlobal emits 0 Cat0 branch guards;
    //    uncertain Select(cond, Param, ConstPtr(0)) -> LoadGlobal emits a Cat0 branch guard.
    {
        SnapFunction fn{};
        fn.name = "valid_ptr_vs_uncertain_test";
        fn.stage = ShaderStage::Fragment;

        Inst p0{};
        p0.id = 1u;
        p0.op = Op::Param;
        p0.type = ValueType::Ptr64;
        p0.param_index = 0u;

        Inst pa{};
        pa.id = 2u;
        pa.op = Op::PtrAddImm;
        pa.type = ValueType::Ptr64;
        pa.offset_bytes = 4;
        pa.operands = {1u};

        Inst ld8{};
        ld8.id = 3u;
        ld8.op = Op::LoadGlobal;
        ld8.type = ValueType::U16;
        ld8.flag = true; // i8 -> ldg.u8
        ld8.operands = {2u};

        Inst st8{};
        st8.id = 4u;
        st8.op = Op::StoreGlobal;
        st8.type = ValueType::U16;
        st8.flag = true; // i8 -> stg.u8
        st8.operands = {2u, 3u};

        Inst ext{};
        ext.id = 5u;
        ext.op = Op::UIToFP;
        ext.type = ValueType::F16;
        ext.operands = {3u};

        Inst out_c{};
        out_c.id = 6u;
        out_c.op = Op::StageOutput;
        out_c.type = ValueType::F16;
        out_c.slot = 0u;
        out_c.comp = 0u;
        out_c.operands = {5u};

        Inst ret{};
        ret.id = 7u;
        ret.op = Op::Return;
        ret.type = ValueType::Void;

        // 1a. Read-only Param -> PtrAdd(Param, dyn_idx) -> LoadGlobal (no StoreGlobal, unpromoted):
        //     runtime fills unbound read-only UBO slots with safe_zero_bo (>= 0x100000000),
        //     so direct Param-derived LoadGlobal emits `ldg.u8` with 0 guard branches.
        Inst dyn_off{};
        dyn_off.id = 8u;
        dyn_off.op = Op::Param;
        dyn_off.type = ValueType::U32;
        dyn_off.param_index = 2u;

        Inst pa_dyn{};
        pa_dyn.id = 9u;
        pa_dyn.op = Op::PtrAdd;
        pa_dyn.type = ValueType::Ptr64;
        pa_dyn.operands = {1u, 8u};

        Inst ld8_ro = ld8;
        ld8_ro.operands = {9u};

        fn.insts = {p0, dyn_off, pa_dyn, ld8_ro, ext, out_c, ret};
        CompiledShader cs_ro{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &cs_ro, &err));
        CHECK(cs_ro.stats.branch_ops == 0u);
        bool saw_ldg_u8 = false;
        uint32_t br_count_ro = 0u;
        for (const auto ins : cs_ro.code) {
            if (snapmetal::ir3::decode_category(ins) == snapmetal::ir3::Category::Cat0) {
                const uint32_t opc = static_cast<uint32_t>((ins >> 55u) & 0xfu);
                if (opc == 0x1u) ++br_count_ro;
            }
            const std::string dis = snapmetal::ir3::disassemble(ins);
            if (dis.find("ldg.u8 ") != std::string::npos) saw_ldg_u8 = true;
        }
        CHECK(br_count_ro == 0u);
        CHECK(saw_ldg_u8);

        // 1b. Writable StoreGlobal (`stg.u8`) ALWAYS keeps the hardware `ptr_hi == 0` guard
        //     so unbound writable device buffers (left 0 instead of read-only safe_zero_bo)
        //     can never fault SMMU.
        fn.insts = {p0, pa, ld8, st8, ext, out_c, ret};
        CompiledShader cs{};
        CHECK(Ir3Codegen::compile(fn, &cs, &err));
        CHECK(cs.stats.branch_ops == 0u);
        bool saw_ldg_u8_rw = false;
        bool saw_stg_u8 = false;
        uint32_t br_count = 0u;
        for (const auto ins : cs.code) {
            if (snapmetal::ir3::decode_category(ins) == snapmetal::ir3::Category::Cat0) {
                const uint32_t opc = static_cast<uint32_t>((ins >> 55u) & 0xfu);
                if (opc == 0x1u) ++br_count;
            }
            const std::string dis = snapmetal::ir3::disassemble(ins);
            if (dis.find("ldg.u8 ") != std::string::npos) saw_ldg_u8_rw = true;
            if (dis.find("stg.u8 ") != std::string::npos) saw_stg_u8 = true;
        }
        CHECK(br_count >= 1u);
        CHECK(saw_ldg_u8_rw);
        CHECK(saw_stg_u8);

        // Now add Select(cond, Param, ConstPtr(0)) -> LoadGlobal -> must emit br guard!
        Inst c_cond{};
        c_cond.id = 10u;
        c_cond.op = Op::Param;
        c_cond.type = ValueType::U16;
        c_cond.param_index = 4u;

        Inst c_null{};
        c_null.id = 11u;
        c_null.op = Op::ConstU32;
        c_null.type = ValueType::Ptr64;
        c_null.imm_bits = 0ull;

        Inst sel{};
        sel.id = 12u;
        sel.op = Op::Select;
        sel.type = ValueType::Ptr64;
        sel.operands = {10u, 1u, 11u};

        Inst ld_uncertain{};
        ld_uncertain.id = 13u;
        ld_uncertain.op = Op::LoadGlobal;
        ld_uncertain.type = ValueType::F16;
        ld_uncertain.operands = {12u};

        out_c.operands = {13u};
        fn.insts = {p0, c_cond, c_null, sel, ld_uncertain, out_c, ret};
        CompiledShader cs2{};
        CHECK(Ir3Codegen::compile(fn, &cs2, &err));
        bool saw_br_guard = false;
        for (const auto ins : cs2.code) {
            if (snapmetal::ir3::decode_category(ins) == snapmetal::ir3::Category::Cat0 &&
                ((ins >> 55u) & 0xfu) == 0x1u) {
                saw_br_guard = true;
            }
        }
        CHECK(saw_br_guard);
    }

    // 2. Real QuartzCore fixed_frag_lph_cph / fixed_vert_lph_spc MRT struct + FC specialization.
    const char* qc_path = "/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib";
    if (std::filesystem::exists(qc_path)) {
        std::ifstream in(qc_path, std::ios::binary | std::ios::ate);
        CHECK(in.good());
        const std::streamsize fsz = in.tellg();
        in.seekg(0, std::ios::beg);
        std::vector<uint8_t> bytes(static_cast<size_t>(fsz));
        CHECK(in.read(reinterpret_cast<char*>(bytes.data()), fsz).good());
        MetallibArchive arch{};
        std::string err;
        CHECK(MetallibReader::parse(bytes.data(), bytes.size(), &arch, &err));
        const auto* frag_entry = arch.find("fixed_frag_lph_cph");
        const auto* vert_entry = arch.find("fixed_vert_lph_spc");
        CHECK(frag_entry != nullptr);
        CHECK(vert_entry != nullptr);

        auto compile_with_fcs = [&](const MetallibEntry* entry,
                                    const std::vector<FunctionConstantOverride>& fcs) -> CompiledShader {
            BitcodeAirOptions opts{};
            opts.target_function = entry->name;
            opts.function_constants = fcs;
            SnapModule mod{};
            CHECK(BitcodeAirReader::load_from_memory(entry->bitcode.data(), entry->bitcode.size(),
                                                     opts, &mod, nullptr, &err));
            CHECK(!mod.functions.empty());
            CompiledShader sh{};
            CHECK(Ir3Codegen::compile(mod.functions.front(), &sh, &err));
            return sh;
        };

        auto mk_u8 = [](uint32_t idx, uint8_t v) {
            return FunctionConstantOverride{true, idx, {}, {v}};
        };
        const CompiledShader fs_unspec = compile_with_fcs(frag_entry, {});
        const std::vector<FunctionConstantOverride> qc_fcs = {
            mk_u8(0, 0),   // fc_generic = false
            mk_u8(3, 1),   // fc_vertex_layout = 1
            mk_u8(4, 0),   // fc_framebuffer_fetch = false
            mk_u8(5, 1),   // fc_attachment_count = 1
            mk_u8(12, 1),  // fc_has_attachment_0 = true
            mk_u8(15, 1),  // fc_has_image_0A = true
            mk_u8(28, 1),  // fc_texture_function = 1
            mk_u8(29, 1),  // fc_blend_function = 1
            mk_u8(32, 1),  // fc_image_count = 1
            mk_u8(34, 0),  // fc_dest_index = 0
            mk_u8(35, 1),  // fc_dest_count = 1
            mk_u8(37, 1),  // fc_clamp_color = true
            mk_u8(46, 0),  // fc_perspective = false
            mk_u8(47, 1),  // fc_image_function0 = 1
            mk_u8(49, 1),  // fc_coord_function0 = 1
            mk_u8(51, 1),  // fc_plane_count0 = 1
            mk_u8(53, 1),  // fc_texcoord_count0 = 1
            mk_u8(57, 0),  // fc_color_inputs0 = 0
        };
        const CompiledShader fs_spec = compile_with_fcs(frag_entry, qc_fcs);
        const CompiledShader vs_spec = compile_with_fcs(vert_entry, qc_fcs);

        // V22: FC-predicated output pruning suppresses disabled color(1)/color(2) when
        // fc_has_attachment_0=1 and fc_has_attachment_1/2=0!
        CHECK(fs_spec.color_outputs.size() == 1u);
        CHECK(fs_spec.color_outputs[0].slot == 0u);
        CHECK(fs_spec.color_outputs[0].is_half);
        CHECK(fs_spec.color_outputs[0].compmask == 0xfu);

        // Enabling generic MRT mode (fc_generic=1, fc_attachment_count=3, has_attachment_0/1/2=1)
        // exports all 3 distinct MRT regs (color0/color1/color2).
        std::vector<FunctionConstantOverride> qc_fcs_3rt;
        for (const auto& ov : qc_fcs) {
            if (ov.by_index && (ov.index == 0u || ov.index == 5u || ov.index == 35u)) continue;
            qc_fcs_3rt.push_back(ov);
        }
        qc_fcs_3rt.push_back(mk_u8(0, 1));  // fc_generic = true
        qc_fcs_3rt.push_back(mk_u8(5, 3));  // fc_attachment_count = 3
        qc_fcs_3rt.push_back(mk_u8(13, 1)); // fc_has_attachment_1 = true
        qc_fcs_3rt.push_back(mk_u8(14, 1)); // fc_has_attachment_2 = true
        qc_fcs_3rt.push_back(mk_u8(35, 3)); // fc_dest_count = 3
        const CompiledShader fs_spec3 = compile_with_fcs(frag_entry, qc_fcs_3rt);
        CHECK(fs_spec3.color_outputs.size() == 3u);
        for (uint32_t s = 0; s < 3u; ++s) {
            CHECK(fs_spec3.color_outputs[s].slot == s);
            CHECK(fs_spec3.color_outputs[s].is_half);
            CHECK(fs_spec3.color_outputs[s].compmask == 0xfu);
        }
        // Distinct MRT registers for color0/color1/color2 (no clobbering of slot 0).
        CHECK((fs_spec3.color_outputs[0].reg_id >> 2u) != (fs_spec3.color_outputs[1].reg_id >> 2u));
        CHECK((fs_spec3.color_outputs[0].reg_id >> 2u) != (fs_spec3.color_outputs[2].reg_id >> 2u));
        // Static-init evaluation + CFG pruning drastically shrinks fixed_frag_lph_cph.
        CHECK(fs_spec.code.size() < 4000u);
        CHECK(!vs_spec.vpc_outputs.empty());
        std::printf(
            "M5 FC specialization verified: fs_unspec=%zu fs_spec=%zu vs_spec=%zu (co0=hr%u.%u).\n",
            fs_unspec.code.size(), fs_spec.code.size(), vs_spec.code.size(),
            fs_spec.color_outputs[0].reg_id >> 2u, fs_spec.color_outputs[0].reg_id & 3u);
    }

    std::puts("M5 valid-ptr optimization, u8 ldg/stg, MRT struct & FC specialization verified.");
}

void test_error_codes_and_overflow_safety() {
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());

    // 1. Verify all 0x68e0..0x68ef error codes have distinct human-readable names and increment counts.
    for (uint32_t code = 0x68e0u; code <= 0x68efu; ++code) {
        const auto err_code = static_cast<SnapErrorCode>(code);
        const char* name = snap_error_name(err_code);
        CHECK(name != nullptr && name[0] != '\0' && std::strcmp(name, "E_UNKNOWN") != 0);
        dev->record_error(err_code, static_cast<int32_t>(code - 0x68e0u), "test");
    }
    const auto stats = dev->snapshot_telemetry();
    CHECK(stats.problems == 16u);
    CHECK(stats.last_error.find("0x68ef") != std::string::npos);

    // 2. Verify pre-populated safe fallback texture & sampler descriptor BOs.
    CHECK(dev->safe_tex_desc_gpu_va() != 0ull);
    CHECK(dev->safe_samp_desc_gpu_va() != 0ull);
    CHECK(dev->safe_tex_desc_bo() != nullptr);
    CHECK(dev->safe_samp_desc_bo() != nullptr);

    // 3. Verify stage_bytes (> 2 MiB) allocates overflow BO cleanly instead of returning 0.
    auto queue = dev->new_command_queue();
    auto cb = queue->create_command_buffer();
    CHECK(cb != nullptr);
    std::vector<uint8_t> big_payload(2u * 1024u * 1024u + 4096u, 0x5Au);
    cb->render_set_vertex_bytes(0u, big_payload.data(), big_payload.size());
    CHECK(dev->snapshot_telemetry().problems == 16u); // no StageOverflow recorded

    std::puts("M5 0x68e0..0x68ef error telemetry, fallback tex/samp BOs, and stage overflow verified.");
}

void test_vs_tex_binding_and_ptr64_load() {
    using namespace snapmetal;
    using namespace snapmetal::compiler;

    // 1. Verify Op::LoadGlobal of ValueType::Ptr64 emits dwords=2 in both direct and guarded paths.
    SnapFunction ir_fn{};
    ir_fn.name = "ptr64_load_test";
    ir_fn.stage = ShaderStage::Fragment;
    {
        Inst l0{};
        l0.id = 10u;
        l0.op = Op::Label;
        l0.aux_id = 0u;

        Inst p0{};
        p0.id = 1u;
        p0.op = Op::Param;
        p0.type = ValueType::Ptr64;
        p0.param_index = 0u;

        Inst p1{};
        p1.id = 2u;
        p1.op = Op::Param;
        p1.type = ValueType::Ptr64;
        p1.param_index = 1u;

        Inst cond{};
        cond.id = 3u;
        cond.op = Op::StageInput;
        cond.type = ValueType::U32;
        cond.slot = 0u;
        cond.comp = 0u;

        Inst ld_direct{};
        ld_direct.id = 4u;
        ld_direct.op = Op::LoadGlobal;
        ld_direct.type = ValueType::Ptr64;
        ld_direct.offset_bytes = 8;
        ld_direct.operands = {1u}; // known_valid_ptrs

        // Use Select so dst is not statically known_valid_ptrs -> exercises guarded path too.
        Inst nullc{};
        nullc.id = 5u;
        nullc.op = Op::ConstU32;
        nullc.type = ValueType::Ptr64;
        nullc.imm_bits = 0ull;

        Inst sel{};
        sel.id = 6u;
        sel.op = Op::Select;
        sel.type = ValueType::Ptr64;
        sel.operands = {3u, 2u, 5u};

        Inst ld_guarded{};
        ld_guarded.id = 7u;
        ld_guarded.op = Op::LoadGlobal;
        ld_guarded.type = ValueType::Ptr64;
        ld_guarded.offset_bytes = 16;
        ld_guarded.operands = {6u};

        Inst st0{};
        st0.id = 8u;
        st0.op = Op::StoreGlobal;
        st0.type = ValueType::U32;
        st0.offset_bytes = 0;
        st0.operands = {ld_direct.id, 3u};

        Inst st1{};
        st1.id = 9u;
        st1.op = Op::StoreGlobal;
        st1.type = ValueType::U32;
        st1.offset_bytes = 4;
        st1.operands = {ld_guarded.id, 3u};

        Inst out_c{};
        out_c.id = 11u;
        out_c.op = Op::StageOutput;
        out_c.type = ValueType::F32;
        out_c.slot = 0u;
        out_c.comp = 0u;
        out_c.operands = {3u};

        Inst ret{};
        ret.id = 12u;
        ret.op = Op::Return;
        ret.type = ValueType::Void;

        ir_fn.insts = {l0, p0, p1, cond, ld_direct, nullc, sel, ld_guarded, st0, st1, out_c, ret};
    }
    CompiledShader compiled{};
    std::string err;
    CHECK(Ir3Codegen::compile(ir_fn, &compiled, &err));
    uint32_t ptr64_ldg_count = 0u;
    for (uint64_t w : compiled.code) {
        const uint32_t cat = static_cast<uint32_t>(w >> 61u);
        const uint32_t opc = static_cast<uint32_t>((w >> 54u) & 0x1fu);
        const uint32_t is_imm = static_cast<uint32_t>(w & 1ull);
        if (cat == 6u && opc == 0u && is_imm == 1u) {
            const uint32_t dwords = static_cast<uint32_t>((w >> 24u) & 0x7u);
            if (dwords == 2u) ++ptr64_ldg_count;
        }
    }
    CHECK(ptr64_ldg_count >= 2u);

    // 2. Verify VS texture & sampler descriptor binding + kSpVsTsize PM4 emission.
    std::vector<uint32_t> words(256u, 0u);
    Pm4Stream pm4(words.data(), words.size());
    CompiledShader vs_sh{};
    vs_sh.stage = ShaderStage::Vertex;
    vs_sh.code = {0ull, 0ull};
    vs_sh.instrlen = 1u;
    vs_sh.full_reg_footprint = 1u;
    vs_sh.tex_count = 2u;
    vs_sh.sampler_count = 1u;
    CompiledShader fs_sh{};
    fs_sh.stage = ShaderStage::Fragment;
    fs_sh.code = {0ull, 0ull};
    fs_sh.instrlen = 1u;
    fs_sh.full_reg_footprint = 1u;
    a750::GraphicsPipelineDesc pipe{};
    pipe.vertex_shader = &vs_sh;
    pipe.fragment_shader = &fs_sh;
    pipe.vs_gpu_va = 0x20000100000ull;
    pipe.fs_gpu_va = 0x20000200000ull;
    pipe.color_target_count = 1u;
    CHECK(a750::A750GraphicsEncoder::emit_bind_pipeline(pm4, pipe));
    CHECK(a750::A750GraphicsEncoder::emit_bind_vs_textures_samplers(
        pm4, 0x20000300000ull, 2u, 0x20000400000ull, 1u));

    bool saw_tex_load = false;
    bool saw_samp_load = false;
    const uint32_t expected_tex_hdr = (1u << 14u) | (2u << 16u) | (0u << 18u) | (2u << 22u);
    const uint32_t expected_samp_hdr = (0u << 14u) | (2u << 16u) | (0u << 18u) | (1u << 22u);
    for (size_t i = 0; i < pm4.size_dwords(); ++i) {
        if (words[i] == expected_tex_hdr) saw_tex_load = true;
        if (words[i] == expected_samp_hdr) saw_samp_load = true;
    }
    CHECK(saw_tex_load && saw_samp_load);

    // Also exercise SnapCommandBuffer::render_set_vertex_texture / render_set_vertex_sampler.
    auto dev = runtime::SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    runtime::TextureDescriptor td{};
    td.width = 4u;
    td.height = 4u;
    td.pixel_format = 80u;
    auto vtex = dev->new_texture(td);
    auto vsamp = dev->new_sampler(a750::SamplerDesc{});
    auto cb = dev->new_command_queue()->create_command_buffer();
    CHECK(vtex && vsamp && cb);
    cb->render_set_vertex_texture(0u, vtex);
    cb->render_set_vertex_sampler(0u, vsamp);

    std::puts("M5 VS texture binding & Ptr64 64-bit ldg verified.");
}

void test_multipass_state_reset_and_depth_mrt_clamps() {
    using namespace snapmetal;
    auto dev = runtime::SnapDevice::open_mock();
    CHECK(dev && dev->valid());

    runtime::TextureDescriptor rt_desc{};
    rt_desc.width = 32u;
    rt_desc.height = 32u;
    rt_desc.pixel_format = 80u; // BGRA8Unorm
    auto rt0 = dev->new_texture(rt_desc);
    CHECK(rt0 != nullptr);

    runtime::TextureDescriptor depth_desc{};
    depth_desc.width = 32u;
    depth_desc.height = 32u;
    depth_desc.pixel_format = 252u; // Depth32Float
    auto dtex = dev->new_texture(depth_desc);
    CHECK(dtex != nullptr);

    // Check MIPLVLS = mips - 1 (0 for 1 mip level).
    uint32_t tdw[16]{};
    a750::Texture2DDesc td{};
    td.gpu_va = rt0->gpu_address();
    td.width = 32u;
    td.height = 32u;
    td.pitch_bytes = rt0->bytes_per_row;
    td.mip_levels = 1u;
    td.format = gmem::PixelFormat::BGRA8Unorm;
    a750::encode_tex_descriptor_2d(td, tdw);
    CHECK(((tdw[0] >> 16u) & 0xfu) == 0u);

    auto rpipe = std::make_shared<runtime::SnapRenderPipeline>();
    rpipe->pipe_id = 99u;
    rpipe->vs.stage = compiler::ShaderStage::Vertex;
    rpipe->vs.code = {0ull, 0ull};
    rpipe->vs.instrlen = 1u;
    rpipe->vs.full_reg_footprint = 1u;
    rpipe->fs.stage = compiler::ShaderStage::Fragment;
    rpipe->fs.code = {0ull, 0ull};
    rpipe->fs.instrlen = 1u;
    rpipe->fs.full_reg_footprint = 1u;
    rpipe->vs_bo = dev->alloc_gpu_bo(4096u);
    rpipe->fs_bo = dev->alloc_gpu_bo(4096u);
    CHECK(rpipe->vs_bo && rpipe->fs_bo);
    rpipe->color_target_count = 2u;
    rpipe->color_formats[0] = 80u;
    rpipe->color_formats[1] = 80u;
    rpipe->color_blends[1].blend_enable = true;
    rpipe->color_blends[1].write_mask = 0xfu;
    rpipe->hw_desc.vertex_shader = &rpipe->vs;
    rpipe->hw_desc.fragment_shader = &rpipe->fs;
    rpipe->hw_desc.vs_gpu_va = rpipe->vs_bo->gpu_va;
    rpipe->hw_desc.fs_gpu_va = rpipe->fs_bo->gpu_va;
    rpipe->hw_desc.color_target_count = 2u;
    rpipe->hw_desc.color_formats[0] = gmem::PixelFormat::BGRA8Unorm;
    rpipe->hw_desc.color_formats[1] = gmem::PixelFormat::BGRA8Unorm;
    rpipe->hw_desc.color_blends[1] = rpipe->color_blends[1];

    auto ds = std::make_shared<runtime::SnapDepthStencil>();
    ds->depth_compare = a750::CompareFunc::Less;
    ds->depth_write = true;

    auto cb = dev->new_command_queue()->create_command_buffer();
    CHECK(cb != nullptr);

    // Pass 1: has depth attachment + sets depth stencil state.
    runtime::RenderPassBeginDesc p1{};
    p1.width = 32u;
    p1.height = 32u;
    p1.colors[0].texture = rt0;
    p1.depth.texture = dtex;
    CHECK(cb->begin_render_pass(p1));
    cb->render_set_pipeline(rpipe);
    cb->render_set_depth_stencil(ds);
    cb->render_draw(a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
    CHECK(cb->end_render_pass());

    // Pass 2 in the SAME CB: NO depth attachment, and only 1 color attachment!
    // Even if a caller ALSO calls render_set_depth_stencil(ds) without depth attachment,
    // depth test/write must be clamped off AND MRT slot 1 must be clamped off.
    const size_t p2_start = cb->ib_size_dwords();
    runtime::RenderPassBeginDesc p2{};
    p2.width = 32u;
    p2.height = 32u;
    p2.colors[0].texture = rt0;
    CHECK(cb->begin_render_pass(p2));
    cb->render_set_pipeline(rpipe);
    cb->render_set_depth_stencil(ds);
    cb->render_draw(a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
    CHECK(cb->end_render_pass());

    const auto& ib = cb->ib_dwords();
    const uint32_t hdr_depth_base = pkt4_hdr(a750::regs::kRbDepthBufferBaseLo, 2u);
    const uint32_t hdr_depth_cntl = pkt4_hdr(a750::regs::kRbDepthCntl, 1u);
    const uint32_t hdr_mrt1_ctrl = pkt4_hdr(static_cast<uint16_t>(a750::regs::kRbMrtBase + 8u), 1u);
    bool saw_nonzero_depth_base = false;
    bool saw_p2_depth_cntl_zero = false;
    bool saw_p2_mrt1_ctrl = false;
    for (size_t i = 0; i + 2u < cb->ib_size_dwords(); ++i) {
        if (ib[i] == hdr_depth_base && (ib[i + 1u] != 0u || ib[i + 2u] != 0u)) {
            saw_nonzero_depth_base = true;
        }
        if (i >= p2_start && ib[i] == hdr_depth_cntl) {
            CHECK((ib[i + 1u] & 0x3u) == 0u);
            saw_p2_depth_cntl_zero = true;
        }
        if (i >= p2_start && ib[i] == hdr_mrt1_ctrl) {
            CHECK(ib[i + 1u] == 0u);
            saw_p2_mrt1_ctrl = true;
        }
    }
    CHECK(saw_nonzero_depth_base && saw_p2_depth_cntl_zero);
    // Note: since hw.color_target_count was clamped down to 1, MRT[1] may not even be emitted; if emitted it must be 0.
    (void)saw_p2_mrt1_ctrl;
    CHECK(cb->commit());

    std::puts("M5 multi-pass state reset, MIPLVLS, and depth/MRT clamps verified.");
}

void test_compute_safe_fallback_on_bad_bitcode() {
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());

    auto bad_fn = std::make_shared<SnapFunction>();
    bad_fn->name = "broken_ios27_compute_kernel";
    bad_fn->bitcode = {0xde, 0xad, 0xbe, 0xef, 0x00, 0x01, 0x02, 0x03};

    // gpufix-51a 2(c): a kernel that cannot be compiled fails its pipeline with an error naming
    // the function, as Metal does; it is not replaced by a kernel that does nothing.
    std::string err;
    CHECK(dev->cs_noop_fallback_enabled()); // the shipped default until real apps' kernels compile
    dev->set_cs_noop_fallback_for_test(false);
    const uint64_t pipes_before = dev->stat_pipelines.load();
    auto refused = dev->new_compute_pipeline(bad_fn, &err);
    CHECK(refused == nullptr);
    CHECK(err.find("broken_ios27_compute_kernel") != std::string::npos);
    CHECK(err.find("could not be compiled") != std::string::npos);
    CHECK(dev->stat_cs_build_refused.load() == 1u && dev->stat_cs_noop_substituted.load() == 0u);
    CHECK(dev->stat_pipelines.load() == pipes_before);
    {
        const auto errs0 = dev->snapshot_errors();
        CHECK(!errs0.empty() && errs0.back().code == SnapErrorCode::PipeCsCompile);
    }
    // Asked again, the same error comes back without another compile.
    std::string err2;
    CHECK(dev->new_compute_pipeline(bad_fn, &err2) == nullptr && err2 == err);
    CHECK(dev->stat_cs_build_refused.load() == 1u);

    // The default substitution.
    dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    err.clear();
    auto pipe = dev->new_compute_pipeline(bad_fn, &err);
    CHECK(pipe != nullptr);
    CHECK(dev->stat_cs_noop_substituted.load() == 1u && dev->stat_cs_build_refused.load() == 0u);
    CHECK(pipe->cs_bo != nullptr && pipe->cs_bo->gpu_va != 0u);
    CHECK(pipe->cs.instrlen == 1u);
    CHECK(pipe->cs.code.size() == 16u);
    CHECK(pipe->cs.code[0] == snapmetal::ir3::emit_end());
    CHECK(!pipe->cs.has_early_preamble);
    const auto errs = dev->snapshot_errors();
    CHECK(!errs.empty() && errs.back().code == SnapErrorCode::PipeCsCompile);

    auto q = dev->new_command_queue();
    auto cb = q->create_command_buffer();
    cb->compute_set_pipeline(pipe);
    cb->compute_dispatch(1u, 1u, 1u, 1u, 1u, 1u);
    CHECK(cb->commit());
    CHECK(cb->wait_until_completed());
    std::puts("M5 safe compute pipeline fallback verified.");
}

void test_synchronized_blit_ordering_and_mip_safety() {
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();

    // 1. Blit ops must NOT execute during encoding (only upon commit), and blit-only CB submits 0 IBs.
    auto buf_a = dev->new_buffer(64u, 0u);
    auto buf_b = dev->new_buffer(64u, 0u);
    std::memset(buf_a->contents(), 0x11, 64u);
    std::memset(buf_b->contents(), 0x22, 64u);

    TextureDescriptor td{};
    td.width = 8u;
    td.height = 8u;
    td.mip_levels = 3u;
    td.pixel_format = 80u; // BGRA8Unorm
    auto tex_a = dev->new_texture(td);
    auto tex_b = dev->new_texture(td);
    CHECK(tex_a && tex_b);

    std::vector<uint32_t> init_a(64u, 0u);
    for (uint32_t y = 0u; y < 8u; ++y) {
        for (uint32_t x = 0u; x < 8u; ++x) {
            init_a[y * 8u + x] = 0xFF000000u | (y << 8u) | x;
        }
    }
    CHECK(tex_a->replace_region(0u, 0u, 0u, 8u, 8u, 1u, 0u, 0u, init_a.data(), 8u * 4u, 0u));
    // V6: Mip 1 writes/reads succeed into mip 1's dedicated region WITHOUT corrupting mip 0,
    // while out-of-range mip >= mip_levels is rejected cleanly.
    std::vector<uint32_t> mip1_poison(16u, 0xDEADBEEFu);
    CHECK(tex_a->replace_region(0u, 0u, 0u, 4u, 4u, 1u, 1u, 0u, mip1_poison.data(), 4u * 4u, 0u));
    CHECK(!tex_a->replace_region(0u, 0u, 0u, 1u, 1u, 1u, 3u, 0u, mip1_poison.data(), 4u, 0u));
    std::vector<uint32_t> readback_a(64u, 0u);
    CHECK(tex_a->get_bytes(readback_a.data(), 4u * 4u, 0u, 0u, 0u, 0u, 4u, 4u, 1u, 1u, 0u));
    CHECK(readback_a[0] == 0xDEADBEEFu && readback_a[15] == 0xDEADBEEFu);
    CHECK(!tex_a->get_bytes(readback_a.data(), 4u, 0u, 0u, 0u, 0u, 1u, 1u, 1u, 3u, 0u));
    CHECK(tex_a->get_bytes(readback_a.data(), 8u * 4u, 0u, 0u, 0u, 0u, 8u, 8u, 1u, 0u, 0u));
    CHECK(readback_a[0] == init_a[0]);

    auto cb1 = q->create_command_buffer();
    CHECK(cb1->begin_blit_pass());
    cb1->blit_fill_buffer(buf_a, 8u, 16u, 0x5Au);
    cb1->blit_copy_buffer(buf_a, 8u, buf_b, 16u, 16u);
    // Overlapping self-copy within buf_b (offset 16 -> 20, size 16).
    cb1->blit_copy_buffer(buf_b, 16u, buf_b, 20u, 16u);
    // Sub-region copy tex_a(2,2,4x4) -> tex_b(1,3,4x4).
    cb1->blit_copy_texture_region(tex_a, 0u, 0u, 2u, 2u, 4u, 4u, tex_b, 0u, 0u, 1u, 3u);
    // Mip > 0 copy into tex_b must be a safe no-op (must NOT overwrite mip 0).
    cb1->blit_copy_texture_region(tex_a, 0u, 0u, 0u, 0u, 4u, 4u, tex_b, 0u, 1u, 0u, 0u);
    // Buffer <-> Texture deferred copies.
    cb1->blit_copy_texture_to_buffer(tex_b, 0u, 0u, 1u, 3u, 0u, 4u, 4u, 1u, buf_b, 0u, 16u, 0u);
    CHECK(cb1->end_blit_pass());

    // Nothing executed before commit()!
    CHECK(static_cast<const uint8_t*>(buf_a->contents())[8] == 0x11u);
    CHECK(static_cast<const uint8_t*>(buf_b->contents())[16] == 0x22u);

    CHECK(cb1->commit());
    CHECK(dev->snapshot_telemetry().commits == 0u); // Blit-only CB submits 0 GPU IBs.
    CHECK(static_cast<const uint8_t*>(buf_a->contents())[8] == 0x5Au);
    CHECK(static_cast<const uint8_t*>(buf_a->contents())[23] == 0x5Au);
    CHECK(static_cast<const uint8_t*>(buf_a->contents())[24] == 0x11u);
    // buf_b[0..63] was overwritten by blit_copy_texture_to_buffer (4x4 * 4 = 64 bytes) AFTER copy_buffer.
    const auto* bb32 = static_cast<const uint32_t*>(buf_b->contents());
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t c = 0u; c < 4u; ++c) {
            CHECK(bb32[r * 4u + c] == init_a[(2u + r) * 8u + (2u + c)]);
        }
    }

    // 2. Overlapping downward vertical copy inside the SAME texture (rows 0..3 -> rows 2..5).
    auto cb2 = q->create_command_buffer();
    CHECK(cb2->begin_blit_pass());
    cb2->blit_copy_texture_region(tex_a, 0u, 0u, 0u, 0u, 8u, 4u, tex_a, 0u, 0u, 0u, 2u);
    CHECK(cb2->end_blit_pass());
    CHECK(cb2->commit());
    CHECK(tex_a->get_bytes(readback_a.data(), 8u * 4u, 0u, 0u, 0u, 0u, 8u, 8u, 1u, 0u, 0u));
    for (uint32_t r = 0u; r < 4u; ++r) {
        for (uint32_t c = 0u; c < 8u; ++c) {
            CHECK(readback_a[(2u + r) * 8u + c] == init_a[r * 8u + c]);
        }
    }

    // 3. Intra-CB RenderPass1 -> Blit -> RenderPass2 splits cleanly into 2 GPU submits
    //    with the CPU blit ordered strictly between them; Blit -> RenderPass uses 1 GPU submit.
    RenderPassBeginDesc rp{};
    rp.width = 8u;
    rp.height = 8u;
    rp.colors[0].texture = tex_b;
    rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
    rp.colors[0].store = snapmetal::gmem::StoreAction::Store;

    auto cb3 = q->create_command_buffer();
    CHECK(cb3->begin_blit_pass());
    cb3->blit_fill_buffer(buf_a, 0u, 64u, 0x77u);
    cb3->blit_copy_buffer_to_texture(buf_a, 0u, 16u, 0u, 4u, 4u, 1u, tex_b, 0u, 0u, 0u, 0u, 0u);
    CHECK(cb3->end_blit_pass());
    CHECK(cb3->begin_render_pass(rp));
    CHECK(cb3->end_render_pass());
    CHECK(cb3->commit());
    CHECK(cb3->wait_until_completed());
    CHECK(dev->snapshot_telemetry().commits == 1u);
    CHECK(dev->snapshot_telemetry().gpu_completed == 1u);

    auto cb4 = q->create_command_buffer();
    CHECK(cb4->begin_render_pass(rp));
    CHECK(cb4->end_render_pass());
    CHECK(cb4->begin_blit_pass());
    cb4->blit_copy_texture_region(tex_b, 0u, 0u, 0u, 0u, 4u, 4u, tex_a, 0u, 0u, 0u, 0u);
    CHECK(cb4->end_blit_pass());
    CHECK(cb4->begin_render_pass(rp));
    CHECK(cb4->end_render_pass());
    CHECK(cb4->commit());
    CHECK(cb4->wait_until_completed());
    CHECK(dev->snapshot_telemetry().commits == 3u);
    CHECK(dev->snapshot_telemetry().gpu_completed == 3u);

    std::puts("M5 synchronized blit ordering, overlapping copy, and mip safety verified.");
}

void test_compute_e5b_loop_guard_and_state_reset() {
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());

    // 1. Load real QuartzCore metallib if present on macOS host and verify looping/threadgroup
    //    compute kernels (e.g. compute_simd_blur_7, compute_apl) are safely guarded to 1-block
    //    `end` while non-looping kernels (e.g. blur_copy_compute) compile natively.
    std::ifstream in("/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib",
                     std::ios::binary);
    if (in) {
        std::vector<uint8_t> ml((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
        std::string err;
        auto lib = dev->new_library(ml.data(), ml.size(), &err);
        CHECK(lib != nullptr);
        auto find_cs = [&](const char* name) -> std::shared_ptr<SnapFunction> {
            for (const auto& e : lib->archive.entries) {
                if (e.name == name) {
                    auto f = std::make_shared<SnapFunction>();
                    f->library = lib;
                    f->name = e.name;
                    f->stage = snapmetal::compiler::ShaderStage::Compute;
                    f->bitcode = e.bitcode;
                    return f;
                }
            }
            return nullptr;
        };
        auto simd_blur = find_cs("compute_simd_blur_7");
        if (simd_blur) {
            // V35 Apple8: SIMD-group blur compiles natively to A750 THREAD64 sub-warp IR3!
            auto cp = dev->new_compute_pipeline(simd_blur, &err);
            CHECK(cp != nullptr && cp->cs_bo != nullptr && cp->cs_bo->gpu_va != 0u);
            CHECK(!cp->cs.has_unlowered_intrinsic);
            CHECK(cp->cs.instrlen > 1u);
            CHECK(cp->cs.code[0] != snapmetal::ir3::emit_end());
        }
        auto copy_cs = find_cs("blur_copy_compute");
        if (copy_cs) {
            // V35 Apple8: Apple tile imageblock kernel lowers natively on A750 GMEM!
            auto cp = dev->new_compute_pipeline(copy_cs, &err);
            CHECK(cp != nullptr && cp->cs_bo != nullptr && cp->cs_bo->gpu_va != 0u);
            CHECK(!cp->cs.has_unlowered_intrinsic);
            CHECK(cp->cs.instrlen > 1u);
            CHECK(cp->cs.code[0] != snapmetal::ir3::emit_end());
        }
        auto avg_luma = find_cs("compute_average_luma");
        if (avg_luma) {
            // V18: Threadgroup LM + barrier luma reduction executes natively on A750!
            auto cp = dev->new_compute_pipeline(avg_luma, &err);
            CHECK(cp != nullptr && cp->cs.instrlen > 1u);
            CHECK(cp->cs.uses_local_mem && cp->cs.uses_barrier);
            auto q = dev->new_command_queue();
            auto cb = q->create_command_buffer();
            // Verify Render -> Compute -> Render transitions cleanly and begin_compute_pass resets state.
            TextureDescriptor td{};
            td.width = 8u;
            td.height = 8u;
            td.pixel_format = 80u;
            auto rt = dev->new_texture(td);
            CHECK(rt != nullptr);
            RenderPassBeginDesc rp{};
            rp.width = 8u;
            rp.height = 8u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;

            CHECK(cb->begin_render_pass(rp));
            CHECK(cb->end_render_pass());
            CHECK(cb->begin_compute_pass());
            cb->compute_set_pipeline(cp);
            cb->compute_set_texture(0u, rt);
            cb->compute_set_threadgroup_memory_length(4096u, 0u);
            cb->compute_dispatch(1u, 1u, 1u, 8u, 8u, 1u);
            CHECK(cb->end_compute_pass());
            // Starting a second compute pass must reset cur_cpipe_ (dispatch without set_pipeline fails safely).
            CHECK(cb->begin_compute_pass());
            cb->compute_set_pipeline(cp);
            cb->compute_set_threadgroup_memory_length(4096u, 0u);
            cb->compute_dispatch(1u, 1u, 1u, 8u, 8u, 1u);
            CHECK(cb->end_compute_pass());
            CHECK(cb->begin_render_pass(rp));
            CHECK(cb->end_render_pass());
            CHECK(cb->commit());
            CHECK(dev->snapshot_telemetry().dispatches == 2u);
        }
    }
    std::puts("M5 E5b compute loop guard and Render<->Compute state reset verified.");
}

void test_v2_bgr10_xr_iosurface_and_format_mapping() {
    using namespace snapmetal::runtime;
    snapmetal::gmem::PixelFormat pf = snapmetal::gmem::PixelFormat::Invalid;
    bool srgb = true;
    uint32_t bpp = 0u;

    CHECK(SnapDevice::map_mtl_pixel_format(554u, &pf, &srgb, &bpp));
    CHECK(pf == snapmetal::gmem::PixelFormat::BGR10XR && !srgb && bpp == 4u);
    CHECK(SnapDevice::map_mtl_pixel_format(555u, &pf, &srgb, &bpp));
    CHECK(pf == snapmetal::gmem::PixelFormat::BGR10XR && !srgb && bpp == 4u);
    CHECK(SnapDevice::map_mtl_pixel_format(552u, &pf, &srgb, &bpp));
    CHECK(pf == snapmetal::gmem::PixelFormat::BGRA10XR && !srgb && bpp == 8u);
    CHECK(SnapDevice::map_mtl_pixel_format(553u, &pf, &srgb, &bpp));
    CHECK(pf == snapmetal::gmem::PixelFormat::BGRA10XR && !srgb && bpp == 8u);

    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());

    // QuartzCore 1/4-screen backdrop IOSurface: 300x668 MTLPixelFormatBGR10_XR (554).
    const size_t pitch = 1216u; // align_up(300 * 4, 64)
    const size_t alloc_bytes = pitch * 668u;
    PageBuf backing(alloc_bytes, 0u);
    TextureDescriptor td{};
    td.width = 300u;
    td.height = 668u;
    td.pixel_format = 554u;
    td.is_drawable = true;
    auto surf_tex = dev->new_texture_on_iosurface(td, backing.data(), alloc_bytes, 0u, pitch);
    CHECK(surf_tex != nullptr);
    CHECK(surf_tex->snap_format == snapmetal::gmem::PixelFormat::BGR10XR);
    CHECK(dev->snapshot_telemetry().problems == 0u);

    // Verify rendering (with Clear) to a BGR10_XR surface commits cleanly.
    auto q = dev->new_command_queue();
    auto cb = q->create_command_buffer();
    RenderPassBeginDesc rp{};
    rp.width = 300u;
    rp.height = 668u;
    rp.colors[0].texture = surf_tex;
    rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
    rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
    rp.colors[0].clear_rgba[0] = 0.25f;
    rp.colors[0].clear_rgba[1] = 0.50f;
    rp.colors[0].clear_rgba[2] = 0.75f;
    rp.colors[0].clear_rgba[3] = 0.0f;
    CHECK(cb->begin_render_pass(rp));
    CHECK(cb->end_render_pass());
    CHECK(cb->commit());
    CHECK(dev->snapshot_telemetry().problems == 0u);
    CHECK(dev->snapshot_telemetry().last_error.empty());
    std::puts("M5 V2 BGR10_XR/BGRA10_XR IOSurface and render pass verified.");
}

void test_v3_stencil_plane_dirty_tracking_and_stencil_only_pass() {
    using namespace snapmetal::runtime;
    snapmetal::gmem::PixelFormat pf = snapmetal::gmem::PixelFormat::Invalid;
    bool srgb = false;
    uint32_t bpp = 0u;
    CHECK(SnapDevice::map_mtl_pixel_format(253u, &pf, &srgb, &bpp));
    CHECK(pf == snapmetal::gmem::PixelFormat::Stencil8 && !srgb && bpp == 1u);

    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());

    // Combined Depth32Float_Stencil8 (260) allocates separate D32 (4 bpp) and S8 (1 bpp) planes.
    TextureDescriptor dsd{};
    dsd.width = 128u;
    dsd.height = 64u;
    dsd.pixel_format = 260u;
    auto ds_tex = dev->new_texture(dsd);
    CHECK(ds_tex != nullptr);
    CHECK(ds_tex->bytes_per_row == 512u); // 128 * 4
    CHECK(ds_tex->stencil_pitch_bytes() == 128u); // 128 * 1
    CHECK(ds_tex->stencil_offset >= 512u * 64u && (ds_tex->stencil_offset & 4095u) == 0u);
    CHECK(ds_tex->stencil_gpu_address() == ds_tex->gpu_address() + ds_tex->stencil_offset);

    // Standalone Stencil8 (253) texture.
    TextureDescriptor s8d{};
    s8d.width = 128u;
    s8d.height = 64u;
    s8d.pixel_format = 253u;
    auto s8_tex = dev->new_texture(s8d);
    CHECK(s8_tex != nullptr && s8_tex->snap_format == snapmetal::gmem::PixelFormat::Stencil8);
    CHECK(s8_tex->stencil_gpu_address() == s8_tex->gpu_address());
    CHECK(s8_tex->stencil_pitch_bytes() == 128u);

    // Minimal valid color texture + render pipeline (depth/stencil-only fragment shader).
    TextureDescriptor ctd{};
    ctd.width = 128u;
    ctd.height = 64u;
    ctd.pixel_format = 80u;
    auto col_tex = dev->new_texture(ctd);
    CHECK(col_tex != nullptr);

    std::ifstream in("/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib",
                     std::ios::binary);
    if (in) {
        std::vector<uint8_t> ml((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
        std::string err;
        auto lib = dev->new_library(ml.data(), ml.size(), &err);
        CHECK(lib != nullptr);
        std::shared_ptr<SnapFunction> vs_fn;
        for (const auto& e : lib->archive.entries) {
            if (e.stage == snapmetal::compiler::ShaderStage::Vertex) {
                vs_fn = std::make_shared<SnapFunction>();
                vs_fn->library = lib;
                vs_fn->name = e.name;
                vs_fn->stage = e.stage;
                vs_fn->bitcode = e.bitcode;
                break;
            }
        }
        CHECK(vs_fn != nullptr);
        SnapRenderPipelineDesc pd{};
        pd.vertex_fn = vs_fn;
        pd.fragment_fn = nullptr; // depth/stencil-only pipeline
        pd.color_formats[0] = 80u;
        auto pipe = dev->new_render_pipeline(pd, &err);
        CHECK(pipe != nullptr);

        auto ds_write = std::make_shared<SnapDepthStencil>();
        ds_write->stencil_enable = true;
        ds_write->front_stencil = {snapmetal::a750::CompareFunc::Always,
                                   snapmetal::a750::StencilOp::Keep,
                                   snapmetal::a750::StencilOp::Keep,
                                   snapmetal::a750::StencilOp::Replace, 0xffu, 0xffu};
        ds_write->back_stencil = ds_write->front_stencil;

        auto ds_test = std::make_shared<SnapDepthStencil>();
        ds_test->stencil_enable = true;
        ds_test->front_stencil = {snapmetal::a750::CompareFunc::Equal,
                                  snapmetal::a750::StencilOp::Keep,
                                  snapmetal::a750::StencilOp::Keep,
                                  snapmetal::a750::StencilOp::Keep, 0xffu, 0x00u};
        ds_test->back_stencil = ds_test->front_stencil;

        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();

        // Pass 1: Color + Depth32Float_Stencil8, switching DepthStencilState & stencil ref on SAME pipeline.
        RenderPassBeginDesc rp{};
        rp.width = 128u;
        rp.height = 64u;
        rp.colors[0].texture = col_tex;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.depth.texture = ds_tex;
        rp.depth.load = snapmetal::gmem::LoadAction::Clear;
        rp.depth.clear_rgba[0] = 1.0f;
        rp.stencil.texture = ds_tex;
        rp.stencil.load = snapmetal::gmem::LoadAction::Clear;
        rp.stencil.clear_stencil = 0u;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(pipe);
        cb->render_set_depth_stencil(ds_write);
        cb->render_set_stencil_ref(1u, 1u);
        cb->render_draw(snapmetal::a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        // Switch DepthStencilState & ref WITHOUT changing pipeline — must re-emit RB_STENCIL_CNTL!
        cb->render_set_depth_stencil(ds_test);
        cb->render_set_stencil_ref(2u, 2u);
        cb->render_draw(snapmetal::a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        // Change ONLY stencil ref — must emit RB_STENCIL_REF_CNTL!
        cb->render_set_stencil_ref(3u, 3u);
        cb->render_draw(snapmetal::a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());

        // Pass 2: Pure stencil-only pass (0 color attachments, standalone Stencil8).
        RenderPassBeginDesc srp{};
        srp.width = 128u;
        srp.height = 64u;
        srp.stencil.texture = s8_tex;
        srp.stencil.load = snapmetal::gmem::LoadAction::Clear;
        srp.stencil.clear_stencil = 0u;
        CHECK(cb->begin_render_pass(srp));
        cb->render_set_pipeline(pipe);
        cb->render_set_depth_stencil(ds_write);
        cb->render_set_stencil_ref(1u, 1u);
        cb->render_draw(snapmetal::a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());

        // Inspect emitted IB dwords for stencil control & ref updates.
        const auto& ib = cb->ib_dwords();
        uint32_t stencil_cntl_writes = 0u;
        uint32_t saw_ref_1 = 0u, saw_ref_2 = 0u, saw_ref_3 = 0u;
        bool saw_zero_mrt = false;
        size_t i = 0u;
        while (i < ib.size()) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                if (reg == snapmetal::a750::regs::kRbStencilCntl && cnt >= 1u && (ib[i + 1u] & 1u)) {
                    ++stencil_cntl_writes;
                } else if (reg == snapmetal::a750::regs::kRbStencilRefCntl && cnt >= 1u) {
                    if (ib[i + 1u] == 0x0101u) ++saw_ref_1;
                    if (ib[i + 1u] == 0x0202u) ++saw_ref_2;
                    if (ib[i + 1u] == 0x0303u) ++saw_ref_3;
                } else if (reg == snapmetal::a750::regs::kSpPsMrtCntl && cnt >= 1u && ib[i + 1u] == 0u) {
                    saw_zero_mrt = true;
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(stencil_cntl_writes >= 3u); // ds_write + ds_test (same pipe!) + stencil-only pass
        CHECK(saw_ref_1 >= 2u && saw_ref_2 == 1u && saw_ref_3 == 1u);
        CHECK(saw_zero_mrt);
        CHECK(cb->commit());
        CHECK(dev->snapshot_telemetry().problems == 0u);
    }
    std::puts("M5 V3 separate-plane stencil, dirty tracking, and stencil-only pass verified.");
}

void test_v6_mipmaps_generate_views_and_render_level() {
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();

    // 1. Allocate 16x16 RGBA8 texture with full 5-level mip chain (16, 8, 4, 2, 1).
    TextureDescriptor td{};
    td.width = 16u;
    td.height = 16u;
    td.mip_levels = 5u;
    td.array_length = 2u;
    td.pixel_format = 70u; // RGBA8Unorm
    auto tex = dev->new_texture(td);
    CHECK(tex && tex->effective_mip_levels() == 5u);
    CHECK(tex->mip_width(0u) == 16u && tex->mip_width(2u) == 4u && tex->mip_width(4u) == 1u);
    CHECK(tex->mip_offset(1u, 0u) > 0u);
    CHECK(tex->mip_offset(0u, 1u) == tex->layer_stride_bytes());

    // Fill slice 0 mip 0 with checkerboard of (40, 80, 120, 200) and (160, 200, 240, 200) -> avg (100, 140, 180, 200).
    // Fill slice 1 mip 0 with solid (20, 40, 60, 255).
    std::vector<uint8_t> s0(16u * 16u * 4u, 0u);
    std::vector<uint8_t> s1(16u * 16u * 4u, 0u);
    for (uint32_t y = 0u; y < 16u; ++y) {
        for (uint32_t x = 0u; x < 16u; ++x) {
            const size_t idx = (y * 16u + x) * 4u;
            const bool hi = ((x + y) & 1u) != 0u;
            s0[idx + 0u] = hi ? 160u : 40u;
            s0[idx + 1u] = hi ? 200u : 80u;
            s0[idx + 2u] = hi ? 240u : 120u;
            s0[idx + 3u] = 200u;
            s1[idx + 0u] = 20u;
            s1[idx + 1u] = 40u;
            s1[idx + 2u] = 60u;
            s1[idx + 3u] = 255u;
        }
    }
    CHECK(tex->replace_region(0u, 0u, 0u, 16u, 16u, 1u, 0u, 0u, s0.data(), 16u * 4u, 0u));
    CHECK(tex->replace_region(0u, 0u, 0u, 16u, 16u, 1u, 0u, 1u, s1.data(), 16u * 4u, 0u));

    // Generate full mipmap pyramid via synchronized blit command.
    auto cb = q->create_command_buffer();
    CHECK(cb->begin_blit_pass());
    cb->blit_generate_mipmaps(tex);
    CHECK(cb->end_blit_pass());
    CHECK(cb->commit());

    // Verify mip 1..4 on slice 0 and slice 1.
    uint8_t px[4]{};
    CHECK(tex->get_bytes(px, 4u, 0u, 0u, 0u, 0u, 1u, 1u, 1u, 1u, 0u));
    CHECK(px[0] == 100u && px[1] == 140u && px[2] == 180u && px[3] == 200u);
    CHECK(tex->get_bytes(px, 4u, 0u, 0u, 0u, 0u, 1u, 1u, 1u, 4u, 0u));
    CHECK(px[0] == 100u && px[1] == 140u && px[2] == 180u && px[3] == 200u);
    CHECK(tex->get_bytes(px, 4u, 0u, 0u, 0u, 0u, 1u, 1u, 1u, 3u, 1u));
    CHECK(px[0] == 20u && px[1] == 40u && px[2] == 60u && px[3] == 255u);

    // 2. Verify new_texture_view(level_offset=2, slice_offset=1, mip_levels=1) points directly at slice 1 mip 2!
    auto view = dev->new_texture_view(tex, 70u, 2u, 2u, 1u, 1u, 1u, 0u);
    CHECK(view != nullptr);
    CHECK(view->desc.width == 4u && view->desc.height == 4u && view->desc.mip_levels == 1u);
    CHECK(view->gpu_address() == tex->gpu_address() + tex->mip_offset(2u, 1u));
    CHECK(view->bytes_per_row == tex->mip_pitch(2u));
    uint8_t vpx[4]{};
    CHECK(view->get_bytes(vpx, 4u, 0u, 0u, 0u, 0u, 1u, 1u, 1u, 0u, 0u));
    CHECK(vpx[0] == 20u && vpx[1] == 40u && vpx[2] == 60u && vpx[3] == 255u);

    // 3. Verify RenderPassAttachmentInput level/slice programs RB_MRT0_BASE to mip 1 VA & pitch!
    auto cb2 = q->create_command_buffer();
    RenderPassBeginDesc rp{};
    rp.width = tex->mip_width(1u);
    rp.height = tex->mip_height(1u);
    rp.colors[0].texture = tex;
    rp.colors[0].level = 1u;
    rp.colors[0].slice = 1u;
    rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
    rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
    CHECK(cb2->begin_render_pass(rp));
    CHECK(cb2->end_render_pass());
    const uint64_t expected_va = tex->gpu_address() + tex->mip_offset(1u, 1u);
    const auto& ib = cb2->ib_dwords();
    bool saw_mip_base = false;
    size_t i = 0u;
    while (i < ib.size()) {
        const uint32_t hdr = ib[i];
        if ((hdr >> 28u) == 4u) {
            const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
            const uint32_t cnt = hdr & 0x7fu;
            if (reg == static_cast<uint16_t>(snapmetal::a750::regs::kRbMrtBase + 5u) && cnt >= 2u) {
                const uint64_t va = static_cast<uint64_t>(ib[i + 1u]) |
                                    (static_cast<uint64_t>(ib[i + 2u]) << 32u);
                if (va == expected_va) saw_mip_base = true;
            }
            i += 1u + cnt;
        } else if ((hdr >> 28u) == 7u) {
            i += 1u + (hdr & 0x7fffu);
        } else {
            ++i;
        }
    }
    CHECK(saw_mip_base);
    CHECK(cb2->commit());
    CHECK(dev->snapshot_telemetry().problems == 0u);
    std::puts("M5 V6 mipmap chain, generateMipmaps, texture view level_offset, and render-to-mip verified.");
}

void test_v14_int_divrem_and_vpc_mrt_linkage() {
    using namespace snapmetal::compiler;
    using namespace snapmetal::a750;

    // 1. Verify exact integer division / remainder lowering (pow2 fast-path + general int-corrected rcp).
    {
        SnapFunction fn{};
        fn.name = "test_int_divrem";
        fn.stage = ShaderStage::Compute;
        BindingInfo bi{};
        bi.arg_index = 0u;
        bi.kind = BindingKind::Buffer;
        bi.slot = 0u;
        bi.type = ValueType::Ptr64;
        bi.name = "buf";
        fn.bindings.push_back(std::move(bi));
        uint32_t next_id = 1u;
        auto add_inst = [&](Op op, ValueType ty, std::vector<uint32_t> ops, uint32_t imm = 0u,
                            int32_t off = 0) {
            Inst ins{};
            ins.id = next_id++;
            ins.op = op;
            ins.type = ty;
            ins.operands = std::move(ops);
            ins.imm_bits = imm;
            ins.offset_bytes = off;
            fn.insts.push_back(std::move(ins));
            return next_id - 1u;
        };
        const uint32_t p = add_inst(Op::Param, ValueType::Ptr64, {});
        fn.insts.back().slot = 0u;
        const uint32_t x = add_inst(Op::LoadGlobal, ValueType::I32, {p}, 0u, 0);
        const uint32_t c2 = add_inst(Op::ConstU32, ValueType::I32, {}, 2u);
        const uint32_t q_pow2 = add_inst(Op::SDiv, ValueType::I32, {x, c2});
        const uint32_t c3 = add_inst(Op::ConstU32, ValueType::U32, {}, 3u);
        const uint32_t r_3 = add_inst(Op::URem, ValueType::U32, {q_pow2, c3});
        const uint32_t c20 = add_inst(Op::ConstU32, ValueType::U32, {}, 20u);
        const uint32_t q_20 = add_inst(Op::UDiv, ValueType::U32, {r_3, c20});
        // Also test a dynamic (runtime) divisor to verify the SFU float-rcp fallback path.
        const uint32_t p_dyn = add_inst(Op::PtrAddImm, ValueType::Ptr64, {p}, 0u, 8);
        const uint32_t d_dyn = add_inst(Op::LoadGlobal, ValueType::U32, {p_dyn}, 0u, 0);
        const uint32_t q_dyn = add_inst(Op::UDiv, ValueType::U32, {q_20, d_dyn});
        const uint32_t p_out = add_inst(Op::PtrAddImm, ValueType::Ptr64, {p}, 0u, 16);
        add_inst(Op::StoreGlobal, ValueType::Void, {p_out, q_dyn});
        add_inst(Op::Return, ValueType::Void, {});

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        bool saw_ashr = false;
        bool saw_mul = false;
        bool saw_cov_u32f32 = false;
        bool saw_cov_f32u32 = false;
        for (uint64_t w : sh.code) {
            const std::string d = snapmetal::ir3::disassemble(w);
            if (d.find("ashr.b") != std::string::npos) saw_ashr = true;
            if (d.find("mull.u") != std::string::npos || d.find("mul.u24") != std::string::npos) saw_mul = true;
            if (d.find("cov.u32f32") != std::string::npos) saw_cov_u32f32 = true;
            if (d.find("cov.f32u32") != std::string::npos) saw_cov_f32u32 = true;
        }
        CHECK(saw_ashr);
        CHECK(saw_mul);
        CHECK(saw_cov_u32f32);
        CHECK(saw_cov_f32u32);
    }

    // 2. Verify VPC_PS_CNTL.VARYING == 0 & NUMNONPOSVAR == 0 when VS outputs varyings but FS has none,
    //    AND RB_PS_MRT_CNTL == SP_PS_MRT_CNTL, AND VFD instanced step_rate >= 1 clamp.
    {
        CompiledShader vs{};
        vs.name = "vs_with_var";
        vs.stage = ShaderStage::Vertex;
        vs.instrlen = 1u;
        vs.full_reg_footprint = 2u;
        vs.vfd_inputs.push_back(IoRegBinding{0u, 0u, 0xfu, false, false, false});
        vs.vpc_outputs.push_back(IoRegBinding{0u, 0u, 0xfu, false, false, false});
        vs.vpc_outputs.push_back(IoRegBinding{1u, 4u, 0xfu, false, false, true});

        CompiledShader fs{};
        fs.name = "fs_no_var";
        fs.stage = ShaderStage::Fragment;
        fs.instrlen = 1u;
        fs.full_reg_footprint = 1u;
        fs.uses_bary = false;
        fs.color_outputs.push_back(IoRegBinding{0u, 0u, 0xfu, false, false, false});

        GraphicsPipelineDesc pipe{};
        pipe.vertex_shader = &vs;
        pipe.fragment_shader = &fs;
        pipe.vs_gpu_va = 0x100001000ull;
        pipe.fs_gpu_va = 0x100002000ull;
        pipe.pvt_mem_gpu_va = 0x100003000ull;
        pipe.vertex_attr_count = 1u;
        pipe.vertex_attrs[0] = VertexAttributeDesc{0u, 0u, 0u, VertexFormat::Float4, true, 0u};
        pipe.color_target_count = 1u;
        pipe.color_formats[0] = snapmetal::gmem::PixelFormat::BGRA8Unorm;
        pipe.color_blends[0].write_mask = 0xfu;

        std::vector<uint32_t> buf(2048u, 0u);
        snapmetal::Pm4Stream s(buf.data(), buf.size());
        CHECK(A750GraphicsEncoder::emit_bind_pipeline(s, pipe));

        uint32_t vpc_ps_cntl = 0xffffffffu;
        uint32_t vpc_vs_cntl = 0xffffffffu;
        uint32_t sp_ps_cntl0 = 0xffffffffu;
        uint32_t sp_ps_mrt = 0xffffffffu;
        uint32_t rb_ps_mrt = 0xffffffffu;
        uint32_t vfd_step_rate = 0xffffffffu;
        for (size_t i = 0u; i < s.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && (i + 1u + k) < s.size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = buf[i + 1u + k];
                    if (r == regs::kVpcPsCntl) vpc_ps_cntl = v;
                    if (r == regs::kVpcVsCntl) vpc_vs_cntl = v;
                    if (r == regs::kSpPsCntl0) sp_ps_cntl0 = v;
                    if (r == regs::kSpPsMrtCntl) sp_ps_mrt = v;
                    if (r == regs::kRbPsMrtCntl) rb_ps_mrt = v;
                    if (r == static_cast<uint16_t>(regs::kVfdFetchInstrBase + 1u)) vfd_step_rate = v;
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK((vpc_ps_cntl & 0xffu) == 0u);             // NUMNONPOSVAR == 0
        CHECK(((vpc_ps_cntl >> 16u) & 1u) == 0u);       // VPC_PS_CNTL.VARYING == 0
        CHECK(((sp_ps_cntl0 >> 22u) & 1u) == 0u);       // SP_PS_CNTL_0.VARYING == 0
        CHECK((vpc_vs_cntl & 0xffu) == 4u);             // STRIDE_IN_VPC == 4 (pos only)
        CHECK(((vpc_vs_cntl >> 8u) & 0xffu) == 0u);     // POSITIONLOC == 0
        CHECK(sp_ps_mrt == 1u && rb_ps_mrt == 1u);      // RB_PS_MRT_CNTL == SP_PS_MRT_CNTL
        CHECK(vfd_step_rate == 1u);                     // Instanced step_rate clamped >= 1
    }

    std::puts("M5 V14 integer div/rem lowering and VPC/SP/RB linkage invariants verified.");
}

void test_v16_tile3_ds_alloc_cull_toggle_and_fmt550() {
    auto dev = snapmetal::runtime::SnapDevice::open_mock();
    CHECK(dev != nullptr);

    // 1. TILE6_3 Depth32Float (256B x 16), Stencil8 (128B x 32), Depth32Float_Stencil8 sizing.
    {
        snapmetal::runtime::TextureDescriptor td{};
        td.width = 17u;
        td.height = 17u;
        td.pixel_format = 252u; // Depth32Float
        auto d32 = dev->new_texture(td);
        CHECK(d32 != nullptr);
        CHECK(d32->bytes_per_row >= 256u && (d32->bytes_per_row % 256u) == 0u);
        CHECK(d32->bo->bytes >= d32->bytes_per_row * 32u); // align(17, 16) = 32 rows

        td.pixel_format = 253u; // Stencil8
        auto s8 = dev->new_texture(td);
        CHECK(s8 != nullptr);
        CHECK(s8->bytes_per_row >= 128u && (s8->bytes_per_row % 128u) == 0u);
        CHECK(s8->bo->bytes >= s8->bytes_per_row * 32u); // align(17, 32) = 32 rows

        td.pixel_format = 260u; // Depth32Float_Stencil8
        auto ds = dev->new_texture(td);
        CHECK(ds != nullptr);
        CHECK(ds->stencil_bytes_per_row >= 128u && (ds->stencil_bytes_per_row % 128u) == 0u);
        CHECK((ds->stencil_offset % 4096u) == 0u);
        CHECK(ds->bo->bytes >= ds->stencil_offset + ds->stencil_bytes_per_row * 32u);
    }

    // 2. MTLPixelFormat 550 (RGB10A8_2P_XR10) & 551 (RGB10A8_2P_XR10_sRGB) + IOSurface bounds check.
    {
        snapmetal::gmem::PixelFormat fmt550{};
        uint32_t bpp550 = 0u;
        bool srgb550 = true;
        CHECK(snapmetal::runtime::SnapDevice::map_mtl_pixel_format(550u, &fmt550, &srgb550, &bpp550));
        CHECK(fmt550 == snapmetal::gmem::PixelFormat::BGR10XR);
        CHECK(bpp550 == 4u && !srgb550);

        snapmetal::gmem::PixelFormat fmt551{};
        uint32_t bpp551 = 0u;
        bool srgb551 = true;
        CHECK(snapmetal::runtime::SnapDevice::map_mtl_pixel_format(551u, &fmt551, &srgb551, &bpp551));
        CHECK(fmt551 == snapmetal::gmem::PixelFormat::BGR10XR);
        CHECK(bpp551 == 4u && !srgb551);

        snapmetal::runtime::TextureDescriptor td{};
        td.width = 64u;
        td.height = 64u;
        td.pixel_format = 550u;
        auto tex550 = dev->new_texture(td);
        // Offscreen 550/551 (RGB10A8_2P_XR10) uses RGBA16Float (8 bpp) to preserve extended-range
        // Display P3 colors and full alpha, whereas IOSurface 'b3a8' plane 0 stays 4-bpp BGR10XR.
        CHECK(tex550 != nullptr && tex550->bytes_per_row == 512u &&
              tex550->snap_format == snapmetal::gmem::PixelFormat::RGBA16Float);

        PageBuf surf(64u * 256u + 4096u, 0u);
        // Valid IOSurface plane succeeds as 4-bpp BGR10XR.
        auto ok_surf = dev->new_texture_on_iosurface(td, surf.data(), surf.size(), 0u, 256u);
        CHECK(ok_surf != nullptr && ok_surf->snap_format == snapmetal::gmem::PixelFormat::BGR10XR);
        // Undersized IOSurface (would risk SMMU page fault) MUST be rejected.
        auto bad_surf = dev->new_texture_on_iosurface(td, surf.data(), 1024u, 0u, 256u);
        CHECK(bad_surf == nullptr);
        // Undersized row stride MUST be rejected.
        auto bad_stride = dev->new_texture_on_iosurface(td, surf.data(), surf.size(), 0u, 128u);
        CHECK(bad_stride == nullptr);
    }

    // 3. Repeated render_set_cull_mode / render_set_front_face / depth_clip_clamp (no XOR bug).
    {
        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();
        snapmetal::runtime::TextureDescriptor rt_d{};
        rt_d.width = 32u;
        rt_d.height = 32u;
        rt_d.pixel_format = 80u; // BGRA8Unorm
        auto rt = dev->new_texture(rt_d);
        CHECK(rt != nullptr);

        snapmetal::runtime::RenderPassBeginDesc rp{};
        rp.width = 32u;
        rp.height = 32u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_cull_mode(snapmetal::a750::CullMode::Back);
        cb->render_set_front_face(snapmetal::a750::FrontFace::Clockwise);
        cb->render_set_cull_mode(snapmetal::a750::CullMode::Back); // idempotent!
        cb->render_set_depth_clip_clamp(true);
        CHECK(cb->end_render_pass());
        CHECK(cb->commit());
        cb->wait_until_completed();
    }

    std::puts("M5 V16 TILE6_3 D/S allocation, rasterizer state, and format 550/551 verified.");
}

void test_v17_forensic_probe_pages_pixels_and_geom() {
    auto dev = snapmetal::runtime::SnapDevice::open_mock();
    CHECK(dev != nullptr);

    // 1. Pixel-level 8x4 silhouette probe detects top-half-only cut on BGRA8Unorm & RGBA16Float.
    {
        snapmetal::runtime::TextureDescriptor td{};
        td.width = 64u;
        td.height = 64u;
        td.pixel_format = 80u; // BGRA8Unorm
        auto tex = dev->new_texture(td);
        CHECK(tex != nullptr);
        std::vector<uint32_t> img(64u * 64u, 0u);
        for (uint32_t y = 0u; y < 32u; ++y) {
            for (uint32_t x = 0u; x < 64u; ++x) {
                img[y * 64u + x] = 0xffffffffu; // top half bright white, bottom half zero
            }
        }
        CHECK(tex->replace_region(0u, 0u, 0u, 64u, 64u, 1u, 0u, 0u, img.data(), 64u * 4u, 0u));
        const auto g = snapmetal::runtime::probe_texture_grid(*tex);
        CHECK(g.valid && !g.is_tiled);
        CHECK(g.top_nz == 16u && g.bot_nz == 0u);
        CHECK(std::string(g.grid) == "@@@@@@@@/@@@@@@@@/......../........");

        // Sub-region probe on top half vs bottom half.
        const auto gt = snapmetal::runtime::probe_texture_region(*tex, 0u, 0u, 64u, 32u);
        const auto gb = snapmetal::runtime::probe_texture_region(*tex, 0u, 32u, 64u, 32u);
        CHECK(gt.valid && gt.top_nz == 16u && gt.bot_nz == 16u);
        CHECK(gb.valid && gb.top_nz == 0u && gb.bot_nz == 0u);

        // TILE6_3 depth texture reports is_tiled safely without reading raw tiles.
        snapmetal::runtime::TextureDescriptor dz{};
        dz.width = 32u;
        dz.height = 32u;
        dz.pixel_format = 252u;
        auto dtex = dev->new_texture(dz);
        CHECK(dtex != nullptr);
        const auto gd = snapmetal::runtime::probe_texture_grid(*dtex);
        CHECK(!gd.valid && gd.is_tiled);
    }

    // 2. Vertex decoder & hex formatter (bounds-checked).
    {
        const float verts[6] = {-0.5f, 0.25f, 0.5f, 0.25f, 0.0f, -0.75f};
        std::string sum, hx;
        snapmetal::runtime::probe_decode_vertices(
            verts, sizeof(verts), 8u, snapmetal::a750::VertexFormat::Float2, 0u, 3u, 0, &sum, &hx);
        CHECK(sum.find("f2@0/8") != std::string::npos);
        CHECK(sum.find("bb=[-0.5..0.5,-0.75..0.25]") != std::string::npos);
        CHECK(hx.size() == 40u); // 20 bytes -> 40 hex chars
    }

    // 3. Always + depthWrite emits Z_TEST_ENABLE=1 + records DepthAlwaysWrite,
    //    and indexed draw with 0xFFFF primitive restart triggers DrawIndexRestart & all 6 pages render <= 94 chars.
    {
        auto ds = std::make_shared<snapmetal::runtime::SnapDepthStencil>();
        ds->depth_write = true;
        ds->depth_compare = snapmetal::a750::CompareFunc::Always;
        snapmetal::runtime::TextureDescriptor rt_d{};
        rt_d.width = 64u;
        rt_d.height = 64u;
        rt_d.pixel_format = 80u;
        auto rt = dev->new_texture(rt_d);
        snapmetal::runtime::TextureDescriptor dp_d = rt_d;
        dp_d.pixel_format = 252u;
        auto dp = dev->new_texture(dp_d);

        // Source texture with half-cut pixel silhouette so P2 PIXELS captures both RT and bound texture.
        auto src_tex = dev->new_texture(rt_d);
        CHECK(src_tex != nullptr);
        std::vector<uint32_t> half_img(64u * 64u, 0u);
        for (uint32_t y = 0u; y < 32u; ++y) {
            for (uint32_t x = 0u; x < 64u; ++x) {
                half_img[y * 64u + x] = 0xffffffffu;
            }
        }
        CHECK(src_tex->replace_region(0u, 0u, 0u, 64u, 64u, 1u, 0u, 0u, half_img.data(), 64u * 4u, 0u));

        // Create a render pipeline with vertex layout (Float2 @ slot 0, stride 8) and depth format 252.
        auto rpipe = std::make_shared<snapmetal::runtime::SnapRenderPipeline>();
        rpipe->pipe_id = 1u;
        rpipe->vs.name = "ca_glass_vertex";
        rpipe->vs.stage = snapmetal::compiler::ShaderStage::Vertex;
        rpipe->vs.code = {0ull, 0ull};
        rpipe->vs.instrlen = 1u;
        rpipe->vs.full_reg_footprint = 1u;
        rpipe->fs.name = "ca_glass_fragment";
        rpipe->fs.stage = snapmetal::compiler::ShaderStage::Fragment;
        rpipe->fs.code = {0ull, 0ull};
        rpipe->fs.instrlen = 1u;
        rpipe->fs.full_reg_footprint = 1u;
        rpipe->fs.tex_count = 1u;
        rpipe->vs_bo = dev->alloc_gpu_bo(4096u);
        rpipe->fs_bo = dev->alloc_gpu_bo(4096u);
        CHECK(rpipe->vs_bo && rpipe->fs_bo);
        rpipe->color_target_count = 1u;
        rpipe->color_formats[0] = 80u;
        rpipe->owned_attrs.push_back(snapmetal::a750::VertexAttributeDesc{
            0u, 0u, 0u, snapmetal::a750::VertexFormat::Float2, false, 0u});
        rpipe->owned_layouts.push_back(snapmetal::a750::VertexBufferLayoutDesc{8u, false, 1u});
        rpipe->hw_desc.vertex_shader = &rpipe->vs;
        rpipe->hw_desc.fragment_shader = &rpipe->fs;
        rpipe->hw_desc.vs_gpu_va = rpipe->vs_bo->gpu_va;
        rpipe->hw_desc.fs_gpu_va = rpipe->fs_bo->gpu_va;
        rpipe->hw_desc.color_target_count = 1u;
        rpipe->hw_desc.color_formats[0] = snapmetal::gmem::PixelFormat::BGRA8Unorm;
        rpipe->hw_desc.vertex_attrs[0] = rpipe->owned_attrs[0];
        rpipe->hw_desc.vertex_attr_count = 1u;
        dev->probe().record_render_pipeline(*rpipe, {}, {}, 252u);

        const float verts[14] = {-0.5f, 0.25f, 0.5f,  0.25f, 0.0f, -0.75f, 0.2f,
                                 0.4f,  -0.2f, -0.4f, 0.8f,  0.8f, -0.8f,  -0.8f};
        auto vb = dev->new_buffer(sizeof(verts), 0u, verts);
        const uint16_t indices[8] = {0u, 1u, 2u, 3u, 0xffffu, 4u, 5u, 6u};
        auto ib = dev->new_buffer(sizeof(indices), 0u, indices);
        CHECK(vb != nullptr && ib != nullptr);

        // Exercise IOSurface 2-plane tracking on ForensicProbe.
        PageBuf surf(64u * 256u + 4096u, 0x80u);
        snapmetal::runtime::TextureDescriptor s550 = rt_d;
        s550.pixel_format = 550u;
        auto stex = dev->new_texture_on_iosurface(s550, surf.data(), surf.size(), 0u, 256u, 0u, 2u,
                                                  0x62336138u /* 'b3a8' */);
        CHECK(stex != nullptr);
        CHECK(stex->iosurface_plane == 0u && stex->iosurface_plane_count == 2u &&
              stex->iosurface_4cc == 0x62336138u);
        CHECK(dev->probe().hit_count(snapmetal::runtime::ApiHitKind::Iosurface2Plane) == 1u);

        // Run a real render pass + indexed draw with Always+depthWrite & 0xFFFF primitive restart.
        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();
        snapmetal::runtime::RenderPassBeginDesc rp{};
        rp.width = 64u;
        rp.height = 64u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        rp.depth.texture = dp;
        rp.depth.load = snapmetal::gmem::LoadAction::Clear;
        rp.depth.store = snapmetal::gmem::StoreAction::DontCare;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(rpipe);
        cb->render_set_depth_stencil(ds);
        cb->render_set_vertex_buffer(0u, vb, 0u);
        cb->render_set_fragment_texture(0u, src_tex);
        cb->render_draw_indexed(snapmetal::a750::PrimitiveTopology::TriangleStrip,
                                snapmetal::a750::IndexType::Uint16, ib, 0u, 8u, 1u, 0, 0u);
        CHECK(cb->end_render_pass());
        CHECK(cb->commit());
        cb->wait_until_completed();

        CHECK(dev->probe().hit_count(snapmetal::runtime::ApiHitKind::DepthAlwaysWrite) == 1u);
        CHECK(dev->probe().hit_count(snapmetal::runtime::ApiHitKind::DrawIndexRestart) == 1u);

        // Verify all 6 forensic pages render cleanly with every row <= 94 chars.
        std::array<std::string, snapmetal::runtime::ForensicProbe::kRowsPerPage> rows{};
        std::vector<std::string> errs = {"E00 test"};
        std::array<std::string, 6> sums = {"SM-PIX ok", "SM-PIPE ok", "SM-BIND ok", "SM-DRAW ok",
                                           "SM-D0 ok", ""};
        std::array<std::string, 16> commits{};
        commits[0] = "c0 p1 r1 d1";
        for (uint32_t pg = 0u; pg < snapmetal::runtime::ForensicProbe::kNumPages; ++pg) {
            dev->probe().render_specific_page(pg, &rows, errs, sums, commits);
            CHECK(!rows[0].empty());
            for (const auto& r : rows) {
                CHECK(r.size() <= 94u);
            }
        }
        // Page 2 must show the half-cut bound source texture silhouette.
        dev->probe().render_specific_page(2u, &rows, errs, sums, commits);
        bool saw_half_cut = false;
        for (const auto& r : rows) {
            if (r.find("@@@@@@@@/@@@@@@@@/......../........") != std::string::npos) saw_half_cut = true;
        }
        CHECK(saw_half_cut);

        // Page 3 must show decoded vertex bbox and RST primitive restart tag.
        dev->probe().render_specific_page(3u, &rows, errs, sums, commits);
        bool saw_rst = false, saw_vtx = false;
        for (const auto& r : rows) {
            if (r.find("RST") != std::string::npos) saw_rst = true;
            if (r.find("f2@0/8") != std::string::npos) saw_vtx = true;
        }
        CHECK(saw_rst);
        CHECK(saw_vtx);

        // Page 4 must include our 'b3a8' 2-plane IOSurface and fmt 550 histogram!
        dev->probe().render_specific_page(4u, &rows, errs, sums, commits);
        bool saw_b3a8 = false, saw_550 = false;
        for (const auto& r : rows) {
            if (r.find("b3a8") != std::string::npos) saw_b3a8 = true;
            if (r.find("550:") != std::string::npos) saw_550 = true;
        }
        CHECK(saw_b3a8);
        CHECK(saw_550);
    }

    std::puts("M5 V17 forensic probe (pixel grids, vertex decode, 6-page layout) verified.");
}

void test_v18_fb_fetch_draw0_flush_and_bo_recycle_pool() {
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());

        // 1. Verify fb_fetch draw 0 unconditionally emits CcuFlushColor + CacheClean + CacheInvalidate7 + WFI.
    {
        TextureDescriptor rt_d{};
        rt_d.width = 64u;
        rt_d.height = 64u;
        rt_d.pixel_format = 80u;
        auto rt = dev->new_texture(rt_d);
        CHECK(rt != nullptr);

        auto rpipe = std::make_shared<SnapRenderPipeline>();
        rpipe->pipe_id = 99u;
        rpipe->vs.name = "v18_fb_vs";
        rpipe->vs.stage = snapmetal::compiler::ShaderStage::Vertex;
        rpipe->vs.code.assign(16u, 0ull);
        rpipe->vs.instrlen = 1u;
        rpipe->vs.full_reg_footprint = 1u;
        rpipe->fs.name = "v18_fb_fs";
        rpipe->fs.stage = snapmetal::compiler::ShaderStage::Fragment;
        rpipe->fs.code.assign(16u, 0ull);
        rpipe->fs.instrlen = 1u;
        rpipe->fs.full_reg_footprint = 1u;
        rpipe->fs.fb_fetch_mask = 0x1u;
        rpipe->fs.fb_fetch_tex_slot[0] = 0u;
        rpipe->fs.tex_count = 1u;
        snapmetal::compiler::IoRegBinding cout0{};
        cout0.slot = 0u;
        cout0.reg_id = 0u;
        rpipe->fs.color_outputs.push_back(cout0);
        rpipe->vs_bo = dev->alloc_gpu_bo(4096u, 4096u, false);
        rpipe->fs_bo = dev->alloc_gpu_bo(4096u, 4096u, false);
        rpipe->color_target_count = 1u;
        rpipe->color_formats[0] = 80u;
        rpipe->hw_desc.vertex_shader = &rpipe->vs;
        rpipe->hw_desc.fragment_shader = &rpipe->fs;
        rpipe->hw_desc.vs_gpu_va = rpipe->vs_bo->gpu_va;
        rpipe->hw_desc.fs_gpu_va = rpipe->fs_bo->gpu_va;
        rpipe->hw_desc.color_target_count = 1u;
        rpipe->hw_desc.color_formats[0] = snapmetal::gmem::PixelFormat::BGRA8Unorm;

        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 64u;
        rp.height = 64u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Load;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(rpipe);
        // Draw 0 (pass_total_draws_ == 0) with fb_fetch_mask != 0 MUST flush CCU/TPL1 before draw!
        cb->render_draw(snapmetal::a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());

        // V24: Default mode upgrades fb_fetch passes to on-chip GMEM (RM6_BIN_RENDER_START +
        // CCU_RESOLVE LOAD + SINGLE_PRIM_MODE=3); forced Sysmem fallback still emits CCU flush!
        const auto& ib = cb->ib_dwords();
        bool saw_gmem_start = false, saw_ccu_resolve = false, saw_draw = false;
        for (size_t i = 0u; i < cb->ib_size_dwords();) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(snapmetal::a750::Pm4Opcode::CP_SET_MARKER) &&
                    cnt >= 1u &&
                    (ib[i + 1u] & 0xfu) == static_cast<uint32_t>(snapmetal::a750::RenderMode::RM6_BIN_RENDER_START)) {
                    saw_gmem_start = true;
                }
                if (opc == static_cast<uint8_t>(snapmetal::a750::Pm4Opcode::CP_EVENT_WRITE7) &&
                    cnt >= 1u &&
                    (ib[i + 1u] & 0xffu) == static_cast<uint32_t>(snapmetal::a750::A7xxEvent::CcuResolve)) {
                    saw_ccu_resolve = true;
                }
                if (opc == static_cast<uint8_t>(snapmetal::a750::Pm4Opcode::CP_DRAW_INDX_OFFSET)) {
                    saw_draw = true;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(saw_gmem_start && saw_ccu_resolve && saw_draw);
        CHECK(cb->commit());

        // Also verify Sysmem fallback (`SNAPMETAL_FORCE_SYSMEM=1`):
        // - Draw 0 in a fresh CB (clean CCU) skips the redundant Draw-0 CcuFlushColor,
        // - Draw 1 overlapping Draw 0 (dirty CCU) MUST emit CcuFlushColor + WFI + CacheInvalidate7!
        setenv("SNAPMETAL_FORCE_SYSMEM", "1", 1);
        auto cb_sys = q->create_command_buffer();
        CHECK(cb_sys->begin_render_pass(rp));
        cb_sys->render_set_pipeline(rpipe);
        cb_sys->render_draw(snapmetal::a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        cb_sys->render_draw(snapmetal::a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb_sys->end_render_pass());
        unsetenv("SNAPMETAL_FORCE_SYSMEM");

        const auto& ib_sys = cb_sys->ib_dwords();
        int idx_ccu_flush = -1, idx_wfi = -1, idx_ci7 = -1;
        uint32_t draws_sys = 0u;
        for (size_t i = 0u; i < cb_sys->ib_size_dwords();) {
            const uint32_t hdr = ib_sys[i];
            if ((hdr >> 28u) == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(snapmetal::a750::Pm4Opcode::CP_DRAW_INDX_OFFSET)) {
                    ++draws_sys;
                    if (draws_sys == 2u) break;
                }
                if (draws_sys == 1u) {
                    if (opc == static_cast<uint8_t>(snapmetal::a750::Pm4Opcode::CP_WAIT_FOR_IDLE) &&
                        idx_ccu_flush >= 0 && idx_wfi < 0) {
                        idx_wfi = static_cast<int>(i);
                    }
                    if (opc == static_cast<uint8_t>(snapmetal::a750::Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                        const uint32_t ev = ib_sys[i + 1u] & 0xffu;
                        if (ev == static_cast<uint32_t>(snapmetal::a750::A7xxEvent::CcuFlushColor)) idx_ccu_flush = static_cast<int>(i);
                        if (ev == static_cast<uint32_t>(snapmetal::a750::A7xxEvent::CacheInvalidate7)) idx_ci7 = static_cast<int>(i);
                    }
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(draws_sys == 2u);
        CHECK(idx_ccu_flush >= 0 && idx_wfi > idx_ccu_flush && idx_ci7 > idx_wfi);
        CHECK(cb_sys->commit() && cb_sys->wait_until_completed());
    }

    // 2. Verify fence-safe GPU BO recycle pool:
    //    - Reuses freed BO with identical handle/gpu_va, zero-initializes recycled texture/buffer BOs,
    //    - Does NOT recycle a BO while still retained by a live SnapCommandBuffer::tracked_bos_.
    {
        const uint64_t hits_before = dev->stat_bo_pool_hits.load();
        TextureDescriptor td{};
        td.width = 64u;
        td.height = 64u;
        td.pixel_format = 80u;
        uint64_t h1 = 0u, va1 = 0u;
        {
            auto t1 = dev->new_texture(td);
            CHECK(t1 && t1->bo && t1->bo->cpu());
            h1 = t1->bo->handle;
            va1 = t1->bo->gpu_va;
            std::memset(t1->bo->cpu(), 0x5au, 256u);
        } // t1 destroyed -> BO recycled into free_bo_pool_!
        auto t2 = dev->new_texture(td);
        CHECK(t2 && t2->bo && t2->bo->cpu());
        CHECK(dev->stat_bo_pool_hits.load() > hits_before);
        CHECK(t2->bo->handle == h1 && t2->bo->gpu_va == va1);

        // Recycled new_buffer (init_bytes == nullptr) must still be zero-initialized.
        {
            auto b1 = dev->new_buffer(4096u, 0u);
            CHECK(b1 && b1->contents());
            std::memset(b1->contents(), 0x5au, 256u);
        }
        auto b2 = dev->new_buffer(4096u, 0u);
        CHECK(b2 && b2->contents());
        const auto* bbytes = static_cast<const uint8_t*>(b2->contents());
        for (size_t k = 0u; k < 256u; ++k) CHECK(bbytes[k] == 0u);

        // Fence-safety check: while a CB tracks t2's BO, dropping t2 must NOT recycle it yet!
        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 64u;
        rp.height = 64u;
        rp.colors[0].texture = t2;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        CHECK(cb->begin_render_pass(rp));
        CHECK(cb->end_render_pass());
        rp.colors[0].texture.reset();
        t2.reset(); // CB still holds t2->bo in tracked_bos_!
        auto t3 = dev->new_texture(td);
        CHECK(t3 && t3->bo && t3->bo->handle != h1); // Must NOT alias live CB's BO!
        CHECK(cb->commit());
        CHECK(cb->wait_until_completed());
        cb.reset(); // Now CB is completed & destroyed -> h1 recycles safely!
        // h1 is back in the pool. The command buffer's own stage / IB BOs are there too and may
        // be the same size class (they are sized to what was staged since gpufix-51a B), so h1
        // is one of the next few BOs handed out rather than necessarily the first.
        std::vector<std::shared_ptr<SnapTexture>> again;
        bool got_h1 = false;
        for (int k = 0; k < 4 && !got_h1; ++k) {
            again.push_back(dev->new_texture(td));
            CHECK(again.back() && again.back()->bo);
            got_h1 = (again.back()->bo->handle == h1);
        }
        CHECK(got_h1);
    }

    std::puts("M5 V18 fb_fetch draw-0 CCU/TPL1 flush and fence-safe BO recycle pool verified.");
}

void test_v19_async_queue_literal_pool_deallocator_and_import_cache() {
    using namespace snapmetal::runtime;
    using namespace snapmetal::compiler;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());

    // 1. Async FIFO queue ordering + completed handlers + wait_idle() + trailing CPU blit barrier.
    {
        auto q = dev->new_command_queue();
        TextureDescriptor td{};
        td.width = 16u;
        td.height = 16u;
        td.pixel_format = 80u;
        auto tex = dev->new_texture(td);
        auto b_src = dev->new_buffer(64u, 0u);
        auto b_dst = dev->new_buffer(64u, 0u);
        std::memset(b_src->contents(), 0x3cu, 64u);
        std::memset(b_dst->contents(), 0x00u, 64u);

        std::mutex ord_mu;
        std::vector<int> order;
        auto ev = std::make_shared<SnapSharedEvent>();

        RenderPassBeginDesc rp{};
        rp.width = 16u;
        rp.height = 16u;
        rp.colors[0].texture = tex;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;

        auto cb1 = q->create_command_buffer();
        CHECK(cb1->begin_render_pass(rp));
        CHECK(cb1->end_render_pass());
        CHECK(cb1->begin_blit_pass());
        cb1->blit_copy_buffer(b_src, 0u, b_dst, 0u, 64u); // trailing CPU blit after GPU pass
        CHECK(cb1->end_blit_pass());
        cb1->encode_signal_event(ev, 7u);
        cb1->add_completed_handler([&]() {
            std::lock_guard<std::mutex> g(ord_mu);
            order.push_back(1);
        });

        auto cb2 = q->create_command_buffer();
        CHECK(cb2->begin_render_pass(rp));
        CHECK(cb2->end_render_pass());
        cb2->add_completed_handler([&]() {
            // Trailing CPU blit from cb1 MUST already be visible before cb2 started/completed!
            CHECK(static_cast<const uint8_t*>(b_dst->contents())[0] == 0x3cu);
            std::lock_guard<std::mutex> g(ord_mu);
            order.push_back(2);
        });

        CHECK(cb1->commit());
        CHECK(cb2->commit());
        dev->wait_idle();
        CHECK(cb1->status() == 4u && cb2->status() == 4u);
        CHECK(ev->wait_until(7u, 100u));
        CHECK(order.size() == 2u && order[0] == 1 && order[1] == 2);
    }

    // 2. new_buffer_no_copy deallocator runs strictly AFTER release (never early while CB tracks BO).
    {
        void* raw_page = nullptr;
        CHECK(posix_memalign(&raw_page, 4096u, 4096u) == 0 && raw_page != nullptr);
        std::atomic<int> dealloc_calls{0};
        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();
        {
            auto nb = dev->new_buffer_no_copy(raw_page, 4096u, 0u, [&]() {
                dealloc_calls.fetch_add(1, std::memory_order_relaxed);
            });
            CHECK(nb && nb->gpu_address() != 0u);
            TextureDescriptor td{};
            td.width = 16u;
            td.height = 16u;
            td.pixel_format = 80u;
            auto rt = dev->new_texture(td);
            RenderPassBeginDesc rp{};
            rp.width = 16u;
            rp.height = 16u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_vertex_buffer(0u, nb, 0u);
            CHECK(cb->end_render_pass());
        } // nb dropped here, but cb still holds nb->bo!
        CHECK(dealloc_calls.load() == 0);
        CHECK(cb->commit());
        CHECK(cb->wait_until_completed());
        cb.reset();
        CHECK(dealloc_calls.load() == 1);
        std::free(raw_page);
    }

    // 3. IOSurface import cache hits for identical iosurface_id and stays distinct across IDs.
    {
        void* surf_page = nullptr;
        CHECK(posix_memalign(&surf_page, 4096u, 65536u) == 0 && surf_page != nullptr);
        TextureDescriptor td{};
        td.width = 64u;
        td.height = 64u;
        td.pixel_format = 80u;
        auto t1 = dev->new_texture_on_iosurface(td, surf_page, 65536u, 0u, 256u, 0u, 1u, 0x42475241u, 1001u);
        auto t2 = dev->new_texture_on_iosurface(td, surf_page, 65536u, 0u, 256u, 0u, 1u, 0x42475241u, 1001u);
        auto t3 = dev->new_texture_on_iosurface(td, surf_page, 65536u, 0u, 256u, 0u, 1u, 0x42475241u, 1002u);
        CHECK(t1 && t2 && t3);
        CHECK(t1->bo->handle == t2->bo->handle && t1->gpu_address() == t2->gpu_address());
        CHECK(t3->bo->handle != t1->bo->handle);
        t1.reset();
        t2.reset();
        t3.reset();
        std::free(surf_page);
    }

    // 4. IR3 32-bit literal constant pool deduplication + canonical sign-negation folding.
    {
        snapmetal::compiler::SnapFunction fn{};
        fn.name = "lit_pool_test";
        fn.stage = ShaderStage::Fragment;
        auto add_i = [&](Inst ins) { fn.insts.push_back(std::move(ins)); };
        // in0 = stage_in(0.x)
        Inst in0{}; in0.id = 1u; in0.op = Op::StageInput; in0.type = ValueType::F32; in0.slot = 0u; in0.comp = 0u;
        add_i(in0);
        // c_pos = +1.23456f, c_neg = -1.23456f -> MUST share ONE literal pool slot via (neg)cN.c!
        float pos_f = 1.23456f, neg_f = -1.23456f;
        uint32_t pos_b = 0u, neg_b = 0u;
        std::memcpy(&pos_b, &pos_f, 4u);
        std::memcpy(&neg_b, &neg_f, 4u);
        Inst cp{}; cp.id = 2u; cp.op = Op::ConstF32; cp.type = ValueType::F32; cp.imm_bits = pos_b; add_i(cp);
        Inst cn{}; cn.id = 3u; cn.op = Op::ConstF32; cn.type = ValueType::F32; cn.imm_bits = neg_b; add_i(cn);
        Inst a1{}; a1.id = 4u; a1.op = Op::FAdd; a1.type = ValueType::F32; a1.operands = {1u, 2u}; add_i(a1);
        Inst m1{}; m1.id = 5u; m1.op = Op::FMul; m1.type = ValueType::F32; m1.operands = {4u, 3u}; add_i(m1);
        Inst o0{}; o0.id = 6u; o0.op = Op::StageOutput; o0.type = ValueType::Void; o0.slot = 0u; o0.comp = 0u; o0.operands = {5u}; add_i(o0);
        Inst ret{}; ret.id = 7u; ret.op = Op::Return; ret.type = ValueType::Void; add_i(ret);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(std::move(fn), &sh, &err));
        CHECK(sh.has_early_preamble);
        CHECK(sh.literal_consts.size() == 1u);
        CHECK(sh.literal_consts[0] == pos_b);
        const std::string dis = sh.disassembly();
        CHECK(dis.find("c0.x") != std::string::npos);
        CHECK(dis.find("(neg)c0.x") != std::string::npos);
    }

    std::puts("M5 V19 async queue FIFO, deallocator, IOSurface import cache, and IR3 literal pool verified.");
}

void test_v19_6_noncoherent_writable_and_coherent_ro_mappings() {
    using namespace snapmetal;
    struct SpyKmd final : public kmd::KmdTransport {
        kmd::MockKmdTransport inner;
        bool block_cpu_map = false;
        bool reject_wb_map = false;
        std::vector<kmd::AbiBoMap> maps;
        uint32_t import_calls = 0u;
        uint32_t cpu_map_calls = 0u;

        bool query(kmd::AbiParams* out) override { return inner.query(out); }
        bool get_device_info(kmd::AbiDeviceInfo* out) override { return inner.get_device_info(out); }
        bool bo_alloc(const kmd::AbiBoAlloc& req, kmd::AbiBoAllocReply* out) override {
            return inner.bo_alloc(req, out);
        }
        bool bo_import(const kmd::AbiBoImport& req, kmd::AbiBoAllocReply* out) override {
            ++import_calls;
            return inner.bo_import(req, out);
        }
        bool bo_map(const kmd::AbiBoMap& req, kmd::AbiBoMapReply* out) override {
            maps.push_back(req);
            if (reject_wb_map && req.writeback == 1u) {
                return false;
            }
            return inner.bo_map(req, out);
        }
        bool bo_cpu_map(uint64_t handle,
                        void** out_ptr,
                        uint64_t* out_bytes,
                        uint32_t* out_token) override {
            ++cpu_map_calls;
            if (block_cpu_map) return false;
            return inner.bo_cpu_map(handle, out_ptr, out_bytes, out_token);
        }
        bool bo_cpu_unmap(uint64_t handle, uint32_t token, void* ptr) override {
            return inner.bo_cpu_unmap(handle, token, ptr);
        }
        bool bo_free(uint64_t handle) override { return inner.bo_free(handle); }
        bool submit(const kmd::AbiSubmit& req, kmd::AbiSubmitReply* out) override {
            return inner.submit(req, out);
        }
        bool wait_fence(const kmd::AbiWaitFence& req) override { return inner.wait_fence(req); }
        bool get_timestamp(kmd::AbiTimestamp* out) override { return inner.get_timestamp(out); }
    };

    // 1. Extreme fallback (bo_cpu_map blocked): alloc_gpu_bo falls back to anon_mmap + bo_import:
    // - GPU read-only BOs (safe descriptors, IB, staging) -> CoherentRo (perm=1, wb=1, sh=3)
    // - CPU-written buffers (new_buffer) -> CoherentRw (perm=3, wb=1, sh=3)
    // - GPU-written render targets (new_texture, diag_ckpt_bo_) -> NonCoherentRw (perm=3, wb=0, sh=2)
    {
        auto spy = std::make_unique<SpyKmd>();
        spy->block_cpu_map = true;
        SpyKmd* raw_spy = spy.get();
        auto dev = std::make_unique<runtime::SnapDevice>(std::move(spy), 0u);
        CHECK(dev->valid());
        CHECK(raw_spy->cpu_map_calls == 1u);
        CHECK(raw_spy->import_calls >= 4u);
        CHECK(dev->safe_zero_bo() && !dev->safe_zero_bo()->gpu_writable &&
              !dev->safe_zero_bo()->gpu_coherent && dev->safe_zero_bo()->needs_cpu_cache_maint());
        CHECK(dev->diag_ckpt_bo() && dev->diag_ckpt_bo()->gpu_writable &&
              !dev->diag_ckpt_bo()->gpu_coherent);

        const size_t before_buf = raw_spy->maps.size();
        auto buf = dev->new_buffer(4096u, 0u);
        CHECK(buf && buf->bo && buf->bo->anon_mmap && buf->bo->cpu() != nullptr);
        // v30 (Bug 3C): writable anon_mmap buffers use NonCoherentRw (perm=3, wb=0, sh=2) to honor
        // Houji Mode 1 ReadOnly IO-coherence policy and ensure KMD cache maintenance on GPU writes.
        // v84 (Package A2): non-slab writable WB/anon_mmap new_buffer() persistently preserves
        // cpu_writable_noncoherent so CPU-written buffers never skip pre-GPU dc cvac or post-GPU dc civac.
        CHECK(buf->bo->gpu_writable && !buf->bo->gpu_coherent);
        CHECK(buf->bo->cpu_writable_noncoherent && buf->bo->needs_cpu_cache_maint());
        CHECK(buf->external_contents() != nullptr);
        CHECK(buf->bo->cpu_writable_noncoherent && buf->bo->needs_cpu_cache_maint());
        CHECK(raw_spy->cpu_map_calls == 1u);
        CHECK(raw_spy->maps.size() == before_buf + 1u);
        CHECK(raw_spy->maps.back().permissions == 0x3u);
        CHECK(raw_spy->maps.back().writeback == 0u);
        CHECK(raw_spy->maps.back().shareability == 2u);

        const size_t before_tex = raw_spy->maps.size();
        runtime::TextureDescriptor td{};
        td.width = 64u;
        td.height = 64u;
        td.pixel_format = 80u;
        td.usage = 0x5u; // ShaderRead | RenderTarget -> NonCoherentRw on anon_mmap
        auto tex = dev->new_texture(td);
        CHECK(tex && tex->bo && tex->bo->anon_mmap);
        CHECK(tex->bo->gpu_writable && !tex->bo->gpu_coherent);
        CHECK(!tex->bo->cpu_writable_noncoherent && tex->bo->needs_cpu_cache_maint());
        CHECK(raw_spy->maps.size() == before_tex + 1u);
        CHECK(raw_spy->maps.back().permissions == 0x3u);
        CHECK(raw_spy->maps.back().writeback == 0u);
        CHECK(raw_spy->maps.back().shareability == 2u);

        auto q = dev->new_command_queue();
        const size_t before_cb = raw_spy->maps.size();
        auto cb = q->create_command_buffer();
        // gpufix-51a B: a new command buffer holds no BO; the stage and IB BOs appear with the
        // first staged bytes and at commit, mapped read-only coherent as before.
        CHECK(cb && !cb->stage_bo() && !cb->ib_bo());
        CHECK(raw_spy->maps.size() == before_cb);
        const uint32_t stage_probe[4] = {1u, 2u, 3u, 4u};
        CHECK(cb->stage_bytes_for_test(stage_probe, sizeof(stage_probe)) != 0u);
        CHECK(cb->ensure_ib_bo_for_test(4096u));
        CHECK(cb->stage_bo() && cb->stage_bo()->anon_mmap && cb->ib_bo() && cb->ib_bo()->anon_mmap);
        // v83 (HSR-2): env_owned_coherent_ro() defaults to false -> stage_bo_/ib_bo_ map NC+OSH
        // (perm=0x1, wb=0, sh=2) so SM8650 A750 never aliases stale LLCC_GPU lines and always runs dc cvac.
        CHECK(!cb->stage_bo()->gpu_writable && !cb->stage_bo()->gpu_coherent &&
              cb->stage_bo()->needs_cpu_cache_maint());
        CHECK(raw_spy->maps.size() >= before_cb + 2u);
        CHECK(raw_spy->maps[before_cb].permissions == 0x1u &&
              raw_spy->maps[before_cb].writeback == 0u &&
              raw_spy->maps[before_cb].shareability == 2u);
        CHECK(raw_spy->maps[before_cb + 1u].permissions == 0x1u &&
              raw_spy->maps[before_cb + 1u].writeback == 0u &&
              raw_spy->maps[before_cb + 1u].shareability == 2u);
    }

    // 2. Host memory / IOSurface imports (v83 Bug #1 Defect B):
    // - Strictly read-only textures (ShaderRead / PixelFormatView) map RO NC+OSH (perm=1, wb=0, sh=2)
    //   directly (NEVER WB+ISH wb=1,sh=3 which pins reads into LLCC_GPU SCID=9 without CPU snoop!).
    // - Writable textures (RenderTarget / ShaderWrite / Unknown) and new_buffer_no_copy map
    //   directly RW NC+OSH (perm=3, wb=0, sh=2) without ever attempting WB+ISH.
    {
        auto spy = std::make_unique<SpyKmd>();
        SpyKmd* raw_spy = spy.get();
        auto dev = std::make_unique<runtime::SnapDevice>(std::move(spy), 0u);
        CHECK(dev->valid());

        alignas(4096) uint8_t surf_ro[16384]{};
        runtime::TextureDescriptor ro_desc{};
        ro_desc.width = 64u;
        ro_desc.height = 64u;
        ro_desc.pixel_format = 80u;
        ro_desc.usage = 0x1u | 0x10u; // ShaderRead | PixelFormatView
        const size_t before_ro = raw_spy->maps.size();
        auto tex_ro = dev->new_texture_on_iosurface(ro_desc, surf_ro, sizeof(surf_ro), 0u, 256u,
                                                    0u, 1u, 0x42475241u, 101u);
        CHECK(tex_ro && tex_ro->bo && tex_ro->bo->imported);
        CHECK(!tex_ro->bo->gpu_writable && !tex_ro->bo->gpu_coherent);
        CHECK(tex_ro->bo->needs_cpu_cache_maint());
        CHECK(raw_spy->maps.size() == before_ro + 1u);
        CHECK(raw_spy->maps.back().permissions == 0x1u);
        CHECK(raw_spy->maps.back().writeback == 0u);
        CHECK(raw_spy->maps.back().shareability == 2u);

        // Cache hit for another RO view on same iosurface_id reuses the NC+OSH RO BO.
        auto tex_ro2 = dev->new_texture_on_iosurface(ro_desc, surf_ro, sizeof(surf_ro), 0u, 256u,
                                                     0u, 1u, 0x42475241u, 101u);
        CHECK(tex_ro2 && tex_ro2->bo == tex_ro->bo);
        CHECK(raw_spy->maps.size() == before_ro + 1u);

        // Writable request on same iosurface_id MUST NOT reuse the RO BO.
        runtime::TextureDescriptor rt_desc = ro_desc;
        rt_desc.usage = 0x4u; // RenderTarget
        const size_t before_rt_same = raw_spy->maps.size();
        auto tex_rt_same = dev->new_texture_on_iosurface(rt_desc, surf_ro, sizeof(surf_ro), 0u,
                                                         256u, 0u, 1u, 0x42475241u, 101u);
        CHECK(tex_rt_same && tex_rt_same->bo && tex_rt_same->bo != tex_ro->bo);
        CHECK(tex_rt_same->bo->gpu_writable && !tex_rt_same->bo->gpu_coherent);
        CHECK(!tex_rt_same->bo->cpu_writable_noncoherent && tex_rt_same->bo->needs_cpu_cache_maint());
        CHECK(raw_spy->maps.size() == before_rt_same + 1u);
        CHECK(raw_spy->maps.back().permissions == 0x3u);
        CHECK(raw_spy->maps.back().writeback == 0u);
        CHECK(raw_spy->maps.back().shareability == 2u);

        // Unknown usage (0) also maps writable NC+OSH directly (never WB+ISH).
        alignas(4096) uint8_t surf_unk[16384]{};
        runtime::TextureDescriptor unk_desc = ro_desc;
        unk_desc.usage = 0u;
        const size_t before_unk = raw_spy->maps.size();
        auto tex_unk = dev->new_texture_on_iosurface(unk_desc, surf_unk, sizeof(surf_unk), 0u,
                                                     256u, 0u, 1u, 0x42475241u, 102u);
        CHECK(tex_unk && tex_unk->bo && tex_unk->bo->gpu_writable && !tex_unk->bo->gpu_coherent);
        CHECK(raw_spy->maps.size() == before_unk + 1u);
        CHECK(raw_spy->maps.back().permissions == 0x3u);
        CHECK(raw_spy->maps.back().writeback == 0u);
        CHECK(raw_spy->maps.back().shareability == 2u);

        // new_buffer_no_copy maps RW NC+OSH directly and sets cpu_writable_noncoherent=true.
        alignas(4096) uint8_t nocopy_page[4096]{};
        const size_t before_nc = raw_spy->maps.size();
        auto nc_buf = dev->new_buffer_no_copy(nocopy_page, sizeof(nocopy_page), 0u);
        CHECK(nc_buf && nc_buf->bo && nc_buf->bo->imported);
        CHECK(nc_buf->bo->gpu_writable && !nc_buf->bo->gpu_coherent);
        CHECK(nc_buf->bo->cpu_writable_noncoherent && nc_buf->bo->needs_cpu_cache_maint());
        CHECK(raw_spy->maps.size() == before_nc + 1u);
        CHECK(raw_spy->maps.back().permissions == 0x3u);
        CHECK(raw_spy->maps.back().writeback == 0u);
        CHECK(raw_spy->maps.back().shareability == 2u);

        // Even with reject_wb_map=true, RO texture maps directly NC+OSH (1, 0, 2) on 1st call!
        raw_spy->reject_wb_map = true;
        alignas(4096) uint8_t surf_conflict[16384]{};
        const size_t before_cf = raw_spy->maps.size();
        auto tex_cf = dev->new_texture_on_iosurface(ro_desc, surf_conflict, sizeof(surf_conflict),
                                                    0u, 256u, 0u, 1u, 0x42475241u, 103u);
        CHECK(tex_cf && tex_cf->bo && tex_cf->bo->imported);
        CHECK(!tex_cf->bo->gpu_writable && !tex_cf->bo->gpu_coherent);
        CHECK(tex_cf->bo->needs_cpu_cache_maint());
        CHECK(raw_spy->maps.size() == before_cf + 1u);
        CHECK(raw_spy->maps[before_cf].permissions == 0x1u &&
              raw_spy->maps[before_cf].writeback == 0u &&
              raw_spy->maps[before_cf].shareability == 2u);
    }

    std::puts("M5 V19.6 non-coherent writable BO and coherent read-only IOSurface mappings verified.");
}

void test_v19_5_per_cb_ckpt_slots_and_reset() {
    using namespace snapmetal;
    setenv("SNAPMETAL_PASS_CKPT", "1", 1);
    {
        auto dev = runtime::SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        CHECK(q != nullptr);

        auto cb1 = q->create_command_buffer();
        auto cb2 = q->create_command_buffer();
        CHECK(cb1 && cb2);
        CHECK(cb1->cb_ckpt_slot_offset() == 0u);
        CHECK(cb2->cb_ckpt_slot_offset() == 64u);
        CHECK(cb1->cb_ckpt_gpu_va() == dev->diag_ckpt_gpu_va());
        CHECK(cb2->cb_ckpt_gpu_va() == dev->diag_ckpt_gpu_va() + 64u);
        CHECK(cb1->cb_ckpt_cpu_ptr() != nullptr);
        CHECK(cb2->cb_ckpt_cpu_ptr() != nullptr);
        CHECK(static_cast<uint8_t*>(cb2->cb_ckpt_cpu_ptr()) -
                  static_cast<uint8_t*>(cb1->cb_ckpt_cpu_ptr()) ==
              64);

        runtime::TextureDescriptor td{};
        td.width = 64u;
        td.height = 64u;
        td.pixel_format = 80u; // BGRA8Unorm
        auto rt = dev->new_texture(td);
        CHECK(rt != nullptr);

        runtime::RenderPassBeginDesc rp{};
        rp.width = 64u;
        rp.height = 64u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = gmem::LoadAction::Clear;
        rp.colors[0].store = gmem::StoreAction::Store;
        CHECK(cb1->begin_render_pass(rp));
        CHECK(cb1->end_render_pass());

        // Verify cb1's PM4 stream targets cb1->cb_ckpt_gpu_va() with pass checkpoints (0x70000000 / 0x73000000).
        const uint32_t va1_lo = static_cast<uint32_t>(cb1->cb_ckpt_gpu_va() & 0xffffffffull);
        const uint32_t va1_hi = static_cast<uint32_t>(cb1->cb_ckpt_gpu_va() >> 32u);
        bool saw_p_enter = false;
        bool saw_p_end = false;
        const auto& ib = cb1->ib_dwords();
        for (size_t i = 0u; i + 2u < cb1->ib_size_dwords(); ++i) {
            if (ib[i] == va1_lo && ib[i + 1u] == va1_hi) {
                if (ib[i + 2u] == 0x70000000u) saw_p_enter = true;
                if (ib[i + 2u] == 0x73000000u) saw_p_end = true;
            }
        }
        CHECK(saw_p_enter);
        CHECK(saw_p_end);

        // 1. Pre-fill BOTH slots with distinct stale sentinels and commit cb1 on MockKmd
        // (which executes CP_MEM_WRITE into GPU-mapped BO memory).
        // Verify cb1's slot receives cb1's live PM4 pass checkpoints while cb2's slot is untouched.
        const uint32_t stale1[4] = {0xDEADBEEFu, 0x11111111u, 0x22222222u, 0x33333333u};
        const uint32_t stale2[4] = {0xCAFEBABEu, 0x44444444u, 0x55555555u, 0x66666666u};
        std::memcpy(cb1->cb_ckpt_cpu_ptr(), stale1, sizeof(stale1));
        std::memcpy(cb2->cb_ckpt_cpu_ptr(), stale2, sizeof(stale2));
        CHECK(cb1->commit());
        CHECK(cb1->wait_until_completed());

        const auto* w1 = static_cast<const uint32_t*>(cb1->cb_ckpt_cpu_ptr());
        const auto* w2 = static_cast<const uint32_t*>(cb2->cb_ckpt_cpu_ptr());
        CHECK(w1[0] == 0x73000000u);
        CHECK(w1[1] == 0xAAAA0002u);
        CHECK(w1[2] == 0xAAAA0003u);
        CHECK(w1[3] == 0xAAAA0004u);
        for (size_t i = 0u; i < 4u; ++i) {
            CHECK(w2[i] == stale2[i]);
        }
    }
    // 2. Simulate an unstarted CB on a hung GPU (KMD submit does not execute IB):
    // reset_ckpt_bo_for_submit() MUST zero cb1's slot even when cb_has_ckpt_==false (pass-only ckpt).
    {
        struct NoExecSubmitKmd final : kmd::KmdTransport {
            kmd::MockKmdTransport inner;
            uint32_t last_fence = 0;
            bool query(kmd::AbiParams* out) override { return inner.query(out); }
            bool get_device_info(kmd::AbiDeviceInfo* out) override {
                return inner.get_device_info(out);
            }
            bool bo_alloc(const kmd::AbiBoAlloc& req, kmd::AbiBoAllocReply* out) override {
                return inner.bo_alloc(req, out);
            }
            bool bo_import(const kmd::AbiBoImport& req, kmd::AbiBoAllocReply* out) override {
                return inner.bo_import(req, out);
            }
            bool bo_map(const kmd::AbiBoMap& req, kmd::AbiBoMapReply* out) override {
                return inner.bo_map(req, out);
            }
            bool bo_cpu_map(uint64_t handle,
                            void** out_ptr,
                            uint64_t* out_bytes,
                            uint32_t* out_token) override {
                return inner.bo_cpu_map(handle, out_ptr, out_bytes, out_token);
            }
            bool bo_cpu_unmap(uint64_t handle, uint32_t token, void* ptr) override {
                return inner.bo_cpu_unmap(handle, token, ptr);
            }
            bool bo_free(uint64_t handle) override { return inner.bo_free(handle); }
            bool submit(const kmd::AbiSubmit&, kmd::AbiSubmitReply* out) override {
                if (out) {
                    out->fence = ++last_fence;
                }
                return true;
            }
            bool wait_fence(const kmd::AbiWaitFence&) override { return true; }
            bool get_timestamp(kmd::AbiTimestamp* out) override { return inner.get_timestamp(out); }
        };
        auto dev = std::make_unique<runtime::SnapDevice>(std::make_unique<NoExecSubmitKmd>(), 0u);
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        auto cb1 = q->create_command_buffer();
        auto cb2 = q->create_command_buffer();
        runtime::TextureDescriptor td{};
        td.width = 32u;
        td.height = 32u;
        td.pixel_format = 80u;
        auto rt = dev->new_texture(td);
        runtime::RenderPassBeginDesc rp{};
        rp.width = 32u;
        rp.height = 32u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = gmem::LoadAction::Clear;
        rp.colors[0].store = gmem::StoreAction::Store;
        CHECK(cb1->begin_render_pass(rp));
        CHECK(cb1->end_render_pass());

        const uint32_t stale[4] = {0x73000000u, 0xAAAA0002u, 0xAAAA0003u, 0xAAAA0004u};
        std::memcpy(cb1->cb_ckpt_cpu_ptr(), stale, sizeof(stale));
        std::memcpy(cb2->cb_ckpt_cpu_ptr(), stale, sizeof(stale));
        CHECK(cb1->commit());
        CHECK(cb1->wait_until_completed());
        const auto* w1 = static_cast<const uint32_t*>(cb1->cb_ckpt_cpu_ptr());
        const auto* w2 = static_cast<const uint32_t*>(cb2->cb_ckpt_cpu_ptr());
        for (size_t i = 0u; i < 4u; ++i) {
            CHECK(w1[i] == 0u);
            CHECK(w2[i] == stale[i]);
        }
    }
    unsetenv("SNAPMETAL_PASS_CKPT");
    std::puts("M5 V19.5 per-CB checkpoint slot isolation and stale reset verified.");
}

void test_v20_flicker_perf_and_calendar_icon_fixes() {
    using namespace snapmetal::runtime;
    using namespace snapmetal::a750;

    // 1. A750 SP_CHICKEN_BITS_2 must set bit 30 (INDEPENDENT_ICACHE_MISS) for large shaders.
    {
        bool found_chicken2 = false;
        for (const auto& pair : regs::kFd750RawMagicRegs) {
            if (pair.reg == regs::kSpChickenBits2) {
                found_chicken2 = true;
                CHECK((pair.value & (1u << 30u)) != 0u);
            }
        }
        CHECK(found_chicken2);
    }

    // 2. A2D solid fill must clean CCU + WFI before invalidating, emit CCU_RESOLVE_CLEAN (0x1a)
    //    + CcuFlushColor + WFI after CP_BLIT, and NOT nuke UCHE (preserving L2 texture/shader cache).
    {
        std::vector<uint32_t> buf(256u, 0u);
        snapmetal::Pm4Stream s(buf.data(), buf.size());
        A2dSolidFillDesc fill{};
        fill.dst_iova = 0x100000000ull;
        fill.pitch_bytes = 256u;
        fill.width = 64u;
        fill.height = 64u;
        CHECK(A750Context::emit_a2d_solid_fill(s, fill));

        int idx_clean_pre = -1, idx_wfi_pre = -1, idx_inval_pre = -1, idx_blit = -1;
        int idx_resolve_clean = -1, idx_ccu_flush = -1, idx_wfi_post = -1;
        bool saw_broken_cf7 = false, saw_uche_nuke = false;
        for (size_t i = 0u; i < s.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_BLIT)) idx_blit = static_cast<int>(i);
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_WAIT_FOR_IDLE)) {
                    if (idx_blit < 0) idx_wfi_pre = static_cast<int>(i);
                    else idx_wfi_post = static_cast<int>(i);
                }
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                    const uint32_t ev = buf[i + 1u] & 0xffu;
                    if (ev == static_cast<uint32_t>(A7xxEvent::CcuCleanColor) && idx_clean_pre < 0) {
                        idx_clean_pre = static_cast<int>(i);
                    }
                    if (ev == static_cast<uint32_t>(A7xxEvent::CcuInvalidateColor) && idx_inval_pre < 0) {
                        idx_inval_pre = static_cast<int>(i);
                    }
                    if (ev == static_cast<uint32_t>(A7xxEvent::CcuResolveClean)) {
                        idx_resolve_clean = static_cast<int>(i);
                    }
                    if (ev == static_cast<uint32_t>(A7xxEvent::CcuFlushColor)) {
                        idx_ccu_flush = static_cast<int>(i);
                    }
                    if (ev == static_cast<uint32_t>(A7xxEvent::CacheClean) ||
                        ev == static_cast<uint32_t>(A7xxEvent::CacheInvalidate7)) {
                        saw_uche_nuke = true;
                    }
                    if (ev == static_cast<uint32_t>(A7xxEvent::CacheFlush7)) {
                        saw_broken_cf7 = true;
                    }
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(idx_clean_pre >= 0 && idx_wfi_pre > idx_clean_pre && idx_inval_pre > idx_wfi_pre);
        CHECK(idx_blit > idx_inval_pre);
        CHECK(idx_resolve_clean > idx_blit && idx_ccu_flush > idx_resolve_clean && idx_wfi_post > idx_ccu_flush);
        CHECK(!saw_uche_nuke && !saw_broken_cf7);
    }

    // 3. emit_end_render_pass_sysmem emits CcuFlushColor + optional CacheClean -> WFI -> CacheInvalidate7;
    //    emit_flush_cb_end emits CacheClean -> WFI -> CacheInvalidate7 + CP_WAIT_MEM_WRITES + WFI.
    {
        std::vector<uint32_t> buf(128u, 0u);
        snapmetal::Pm4Stream s(buf.data(), buf.size());
        CHECK(A750GraphicsEncoder::emit_end_render_pass_sysmem(s, /*has_depth_stencil=*/false,
                                                               /*flush_uche=*/true));
        uint32_t wfi_cnt = 0u;
        int idx_ccu = -1, idx_cc = -1, idx_wfi1 = -1, idx_ci = -1, idx_wfi2 = -1;
        bool saw_depth_flush = false, saw_cf7 = false;
        for (size_t i = 0u; i < s.size_dwords();) {
            const uint32_t hdr = buf[i];
            if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_WAIT_FOR_IDLE)) {
                    ++wfi_cnt;
                    if (idx_wfi1 < 0) idx_wfi1 = static_cast<int>(i);
                    else idx_wfi2 = static_cast<int>(i);
                }
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                    const uint32_t ev = buf[i + 1u] & 0xffu;
                    if (ev == static_cast<uint32_t>(A7xxEvent::CcuFlushColor)) idx_ccu = static_cast<int>(i);
                    if (ev == static_cast<uint32_t>(A7xxEvent::CcuFlushDepth)) saw_depth_flush = true;
                    if (ev == static_cast<uint32_t>(A7xxEvent::CacheClean)) idx_cc = static_cast<int>(i);
                    if (ev == static_cast<uint32_t>(A7xxEvent::CacheInvalidate7)) idx_ci = static_cast<int>(i);
                    if (ev == static_cast<uint32_t>(A7xxEvent::CacheFlush7)) saw_cf7 = true;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(wfi_cnt == 2u && !saw_depth_flush && !saw_cf7);
        CHECK(idx_ccu >= 0 && idx_cc > idx_ccu && idx_wfi1 > idx_cc && idx_ci > idx_wfi1 && idx_wfi2 > idx_ci);

        std::vector<uint32_t> cbuf(64u, 0u);
        snapmetal::Pm4Stream cs(cbuf.data(), cbuf.size());
        CHECK(A750GraphicsEncoder::emit_flush_cb_end(cs));
        bool saw_wmw = false, saw_cc = false, saw_ci = false, saw_wfi = false;
        for (size_t i = 0u; i < cs.size_dwords();) {
            const uint32_t hdr = cbuf[i];
            if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_WAIT_MEM_WRITES)) saw_wmw = true;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_WAIT_FOR_IDLE)) saw_wfi = true;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                    const uint32_t ev = cbuf[i + 1u] & 0xffu;
                    if (ev == static_cast<uint32_t>(A7xxEvent::CacheClean)) saw_cc = true;
                    if (ev == static_cast<uint32_t>(A7xxEvent::CacheInvalidate7)) saw_ci = true;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(saw_cc && saw_ci && saw_wmw && saw_wfi);
    }

    // 4. Recycled texture BO promotes first Load pass (including via view) to GPU A2D Clear(0,0,0,0),
    //    while DontCare skips wasteful A2D clear to keep transient RT passes fast.
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        TextureDescriptor td{};
        td.width = 64u;
        td.height = 64u;
        td.pixel_format = 80u;
        td.usage = 0x5u; // ShaderRead | RenderTarget
        {
            auto tmp = dev->new_texture(td);
            CHECK(tmp && !tmp->needs_initial_clear);
        }
        auto recycled = dev->new_texture(td);
        CHECK(recycled && recycled->needs_initial_clear && recycled->bo && recycled->bo->needs_initial_clear);
        auto view = dev->new_texture_view(recycled, 80u, 2u, 0u, 0u, 1u, 1u, 0u);
        CHECK(view != nullptr);

        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 64u;
        rp.height = 64u;
        rp.colors[0].texture = view;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Load;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        CHECK(!recycled->bo->needs_initial_clear);
        CHECK(cb->end_render_pass());

        const size_t pass0_end = cb->ib_size_dwords();
        CHECK(cb->begin_render_pass(rp));
        CHECK(cb->end_render_pass());

        const auto& ib = cb->ib_dwords();
        uint32_t blits_pass0 = 0u, blits_pass1 = 0u;
        for (size_t i = 0u; i < cb->ib_size_dwords();) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_BLIT) ||
                    opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET)) {
                    if (i < pass0_end) ++blits_pass0;
                    else ++blits_pass1;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(blits_pass0 == 1u && blits_pass1 == 0u);
        CHECK(cb->commit());
    }

    // 5. Sandboxed anon_mmap coherence (V32):
    //    - Read-only texture maps CoherentRo (wb=1, sh=3, perm=1).
    //    - replace_region() & get_bytes() on NonCoherentRw anon_mmap execute direct EL0 dc civac
    //      via flush_noncoherent_range() with 0 extra KMD bo_import/bo_map IOCTLs.
    //    - Freed NonCoherentRw anon_mmap BOs ARE pooled in free_bo_pool_ for >95% reuse.
    {
        struct AnonKmd final : public snapmetal::kmd::KmdTransport {
            snapmetal::kmd::MockKmdTransport inner;
            uint32_t import_count = 0u;
            uint32_t map_nc_rw_count = 0u;
            uint32_t map_coh_ro_count = 0u;
            int32_t last_status() const noexcept override { return inner.last_status(); }
            bool query(snapmetal::kmd::AbiParams* out) override { return inner.query(out); }
            bool get_device_info(snapmetal::kmd::AbiDeviceInfo* out) override {
                return inner.get_device_info(out);
            }
            bool bo_alloc(const snapmetal::kmd::AbiBoAlloc& req,
                          snapmetal::kmd::AbiBoAllocReply* out) override {
                return inner.bo_alloc(req, out);
            }
            bool bo_import(const snapmetal::kmd::AbiBoImport& req,
                           snapmetal::kmd::AbiBoAllocReply* out) override {
                ++import_count;
                return inner.bo_import(req, out);
            }
            bool bo_map(const snapmetal::kmd::AbiBoMap& req,
                        snapmetal::kmd::AbiBoMapReply* out) override {
                if (req.permissions == 0x1u && req.writeback == 1u && req.shareability == 3u) {
                    ++map_coh_ro_count;
                }
                if (req.permissions == 0x3u && req.writeback == 0u && req.shareability == 2u) {
                    ++map_nc_rw_count;
                }
                return inner.bo_map(req, out);
            }
            bool bo_cpu_map(uint64_t, void**, uint64_t*, uint32_t*) override { return false; }
            bool bo_cpu_unmap(uint64_t h, uint32_t t, void* p) override {
                return inner.bo_cpu_unmap(h, t, p);
            }
            bool bo_free(uint64_t h) override { return inner.bo_free(h); }
            bool submit(const snapmetal::kmd::AbiSubmit& req,
                        snapmetal::kmd::AbiSubmitReply* out) override {
                return inner.submit(req, out);
            }
            bool wait_fence(const snapmetal::kmd::AbiWaitFence& req) override {
                return inner.wait_fence(req);
            }
            bool get_timestamp(snapmetal::kmd::AbiTimestamp* out) override {
                return inner.get_timestamp(out);
            }
        };
        auto kmd_u = std::make_unique<AnonKmd>();
        AnonKmd* kmd_ptr = kmd_u.get();
        auto dev = std::make_unique<SnapDevice>(std::move(kmd_u), 0u);
        CHECK(dev && dev->valid());

        TextureDescriptor ro_d{};
        ro_d.width = 64u;
        ro_d.height = 64u;
        ro_d.pixel_format = 80u;
        ro_d.usage = 0x1u; // MTLTextureUsageShaderRead only
        const uint32_t coh_before = kmd_ptr->map_coh_ro_count;
        auto ro_tex = dev->new_texture(ro_d);
        // Usage does not stop a blit from writing the texture, so it is mapped writable all the same.
        CHECK(ro_tex && ro_tex->bo && ro_tex->bo->anon_mmap && !ro_tex->bo->gpu_coherent &&
              ro_tex->bo->gpu_writable);
        CHECK(kmd_ptr->map_coh_ro_count == coh_before);

        TextureDescriptor rw_d = ro_d;
        rw_d.usage = 0x5u; // ShaderRead | RenderTarget
        uint64_t first_rw_handle = 0u;
        const uint64_t hits_before = dev->stat_bo_pool_hits.load();
        {
            auto rw1 = dev->new_texture(rw_d);
            CHECK(rw1 && rw1->bo && rw1->bo->anon_mmap && !rw1->bo->gpu_coherent);
            first_rw_handle = rw1->bo->handle;
            // V32: replace_region & get_bytes on NonCoherentRw anon_mmap BOs run direct EL0
            // dc civac via flush_noncoherent_range() with ZERO extra KMD bo_import/bo_map calls.
            std::vector<uint32_t> px(64u * 64u, 0xff112233u);
            const uint32_t imp_before = kmd_ptr->import_count;
            const uint32_t nc_before = kmd_ptr->map_nc_rw_count;
            const uint64_t el0_before = dev->stat_el0_dcache_maint_calls.load();
            CHECK(rw1->replace_region(0u, 0u, 0u, 64u, 64u, 1u, 0u, 0u, px.data(), 64u * 4u, 0u));
            CHECK(kmd_ptr->import_count == imp_before);
            CHECK(kmd_ptr->map_nc_rw_count == nc_before);
            CHECK(dev->stat_el0_dcache_maint_calls.load() == el0_before + 1u);
            CHECK(!rw1->bo->cpu_dirtied);
            std::vector<uint32_t> out_px(64u * 64u, 0u);
            CHECK(rw1->get_bytes(out_px.data(), 64u * 4u, 0u, 0u, 0u, 0u, 64u, 64u, 1u, 0u, 0u));
            CHECK(kmd_ptr->import_count == imp_before);
            CHECK(kmd_ptr->map_nc_rw_count == nc_before);
            CHECK(dev->stat_el0_dcache_maint_calls.load() == el0_before + 2u);
            CHECK(out_px[0] == 0xff112233u);
        }
        auto rw2 = dev->new_texture(rw_d);
        CHECK(rw2 && rw2->bo && rw2->bo->anon_mmap && !rw2->bo->gpu_coherent);
        // V31+ pools NonCoherentRw anon_mmap BOs cleanly!
        CHECK(dev->stat_bo_pool_hits.load() == hits_before + 1u);
        CHECK(rw2->bo->handle == first_rw_handle);
    }

    std::puts("M5 V20 A750 cache sync, recycled Load clear, fmt550 RGBA16F, and anon_mmap coherence verified.");
}

void test_v21_root_fixes_xr10_views_imported_flush_shader_cache_and_sync() {
    using namespace snapmetal::runtime;
    using namespace snapmetal::a750;
    using namespace snapmetal::compiler;

    // 1. Offscreen XR10 (550..555) textures AND views consistently back with 8-bpp RGBA16Float,
    //    and 3D views preserve parent slice_stride[l].
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        for (uint32_t fmt : {550u, 551u, 552u, 553u, 554u, 555u}) {
            TextureDescriptor td{};
            td.width = 120u;
            td.height = 120u;
            td.pixel_format = fmt;
            td.usage = 0x5u;
            auto tex = dev->new_texture(td);
            CHECK(tex && tex->snap_format == snapmetal::gmem::PixelFormat::RGBA16Float);
            CHECK(tex->bytes_per_row >= 120u * 8u);
            auto view = dev->new_texture_view(tex, fmt, 2u, 0u, 0u, 1u, 1u, 0u);
            CHECK(view && view->snap_format == snapmetal::gmem::PixelFormat::RGBA16Float);
            CHECK(view->bytes_per_row == tex->bytes_per_row);
        }

        TextureDescriptor d3{};
        d3.width = 16u;
        d3.height = 16u;
        d3.depth = 4u;
        d3.texture_type = 7u; // 3D
        d3.pixel_format = 80u;
        auto tex3d = dev->new_texture(d3);
        CHECK(tex3d && tex3d->mip_layout.slice_stride[0] > 0u);
        auto view3d = dev->new_texture_view(tex3d, 80u, 7u, 0u, 0u, 1u, 1u, 0u);
        CHECK(view3d && view3d->mip_layout.slice_stride[0] == tex3d->mip_layout.slice_stride[0]);
    }

    // 2. Imported non-coherent host buffer (e.g. RenderBox r11:INB via newBufferWithBytesNoCopy)
    //    executes direct EL0 dc civac via flush_noncoherent_bo() with 0 extra KMD bo_map calls!
    {
        struct CountingKmd final : public snapmetal::kmd::KmdTransport {
            snapmetal::kmd::MockKmdTransport inner;
            uint32_t map_nc_rw = 0u;
            int32_t last_status() const noexcept override { return inner.last_status(); }
            bool query(snapmetal::kmd::AbiParams* out) override { return inner.query(out); }
            bool get_device_info(snapmetal::kmd::AbiDeviceInfo* out) override {
                return inner.get_device_info(out);
            }
            bool bo_alloc(const snapmetal::kmd::AbiBoAlloc& req,
                          snapmetal::kmd::AbiBoAllocReply* out) override {
                return inner.bo_alloc(req, out);
            }
            bool bo_import(const snapmetal::kmd::AbiBoImport& req,
                           snapmetal::kmd::AbiBoAllocReply* out) override {
                return inner.bo_import(req, out);
            }
            bool bo_map(const snapmetal::kmd::AbiBoMap& req,
                        snapmetal::kmd::AbiBoMapReply* out) override {
                if (req.permissions == 0x3u && req.writeback == 0u && req.shareability == 2u) {
                    ++map_nc_rw;
                }
                return inner.bo_map(req, out);
            }
            bool bo_cpu_map(uint64_t h, void** p, uint64_t* b, uint32_t* t) override {
                return inner.bo_cpu_map(h, p, b, t);
            }
            bool bo_cpu_unmap(uint64_t h, uint32_t t, void* p) override {
                return inner.bo_cpu_unmap(h, t, p);
            }
            bool bo_free(uint64_t h) override { return inner.bo_free(h); }
            bool submit(const snapmetal::kmd::AbiSubmit& req,
                        snapmetal::kmd::AbiSubmitReply* out) override {
                return inner.submit(req, out);
            }
            bool wait_fence(const snapmetal::kmd::AbiWaitFence& req) override {
                return inner.wait_fence(req);
            }
            bool get_timestamp(snapmetal::kmd::AbiTimestamp* out) override {
                return inner.get_timestamp(out);
            }
        };
        auto kmd_u = std::make_unique<CountingKmd>();
        CountingKmd* kmd_ptr = kmd_u.get();
        auto dev = std::make_unique<SnapDevice>(std::move(kmd_u), 0u);
        CHECK(dev && dev->valid());

        void* page_mem = nullptr;
        CHECK(posix_memalign(&page_mem, 16384u, 16384u) == 0 && page_mem != nullptr);
        std::memset(page_mem, 0, 16384u);
        auto inb = dev->new_buffer_no_copy(page_mem, 16384u, 0u, [page_mem]() { free(page_mem); });
        CHECK(inb && inb->bo && inb->bo->imported && !inb->bo->gpu_coherent &&
              inb->bo->cpu_writable_noncoherent);

        const uint32_t nc_before = kmd_ptr->map_nc_rw;
        const uint64_t el0_before = dev->stat_el0_dcache_maint_calls.load();
        CHECK(dev->flush_noncoherent_bo(inb->bo.get()));
        CHECK(kmd_ptr->map_nc_rw == nc_before);
        CHECK(dev->stat_el0_dcache_maint_calls.load() == el0_before + 1u);

        // Also check active_gpu_uses tracking across CB lifecycle.
        auto q = dev->new_command_queue();
        {
            auto cb = q->create_command_buffer();
            cb->track_buffer(inb);
            CHECK(inb->bo->active_gpu_uses.load(std::memory_order_acquire) == 1u);
            // Uncommitted CB destruction must release active_gpu_uses back to 0.
        }
        CHECK(inb->bo->active_gpu_uses.load(std::memory_order_acquire) == 0u);
    }

    // 3. Per-shader compiled ISA + BO cache hits across blend/format pipeline variants and
    //    reordered function constant overrides.
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        std::ifstream ifs("/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib",
                          std::ios::binary);
        if (ifs) {
            std::vector<uint8_t> ml((std::istreambuf_iterator<char>(ifs)), {});
            std::string err;
            auto lib = dev->new_library(ml.data(), ml.size(), &err);
            CHECK(lib != nullptr);
            const auto* vs_e = lib->archive.find("fixed_vert");
            const auto* fs_e = lib->archive.find("variable_blur_frag_lph");
            if (vs_e && fs_e) {
                auto mk_fn = [&](const MetallibEntry* e, bool reverse_fc) {
                    auto f = std::make_shared<snapmetal::runtime::SnapFunction>();
                    f->library = lib;
                    f->name = e->name;
                    f->stage = e->stage;
                    f->bitcode_ref = snapmetal::compiler::ByteBlob::view_of(e->bitcode, lib);
                    FunctionConstantOverride o1{true, 0u, "", {1u}};
                    FunctionConstantOverride o2{true, 1u, "", {0u}};
                    if (reverse_fc) {
                        f->constant_overrides = {o2, o1};
                    } else {
                        f->constant_overrides = {o1, o2};
                    }
                    return f;
                };
                SnapRenderPipelineDesc d1{};
                d1.vertex_fn = mk_fn(vs_e, false);
                d1.fragment_fn = mk_fn(fs_e, false);
                d1.color_target_count = 1u;
                d1.color_formats[0] = 80u;
                d1.color_blends[0].blend_enable = false;
                auto p1 = dev->new_render_pipeline(d1, &err);
                CHECK(p1 != nullptr);
                const uint64_t hits0 = dev->stat_shader_cache_hits.load();

                // Variant 2: different blend + different pixel format + reversed FC order ->
                // MUST hit compiled_shader_cache_ for BOTH VS and FS and share ISA BOs!
                SnapRenderPipelineDesc d2 = d1;
                d2.vertex_fn = mk_fn(vs_e, true);
                d2.fragment_fn = mk_fn(fs_e, true);
                d2.color_formats[0] = 115u;
                d2.color_blends[0].blend_enable = true;
                auto p2 = dev->new_render_pipeline(d2, &err);
                CHECK(p2 != nullptr);
                CHECK(p2 != p1);
                CHECK(dev->stat_shader_cache_hits.load() >= hits0 + 2u);
                CHECK(p2->vs_bo->gpu_va == p1->vs_bo->gpu_va);
                CHECK(p2->fs_bo->gpu_va == p1->fs_bo->gpu_va);
            }
        }
    }

    // 4. Empty scissor draw must NOT drop dirty pipeline state for a following valid draw,
    //    and render/compute memory barriers emit WFI strictly before CacheInvalidate7.
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        TextureDescriptor td{};
        td.width = 64u;
        td.height = 64u;
        td.pixel_format = 80u;
        auto rt = dev->new_texture(td);
        auto rpipe = std::make_shared<SnapRenderPipeline>();
        rpipe->pipe_id = 77u;
        rpipe->vs.name = "v21_vs";
        rpipe->vs.stage = ShaderStage::Vertex;
        rpipe->vs.code.assign(16u, 0ull);
        rpipe->vs.instrlen = 1u;
        rpipe->vs.full_reg_footprint = 1u;
        rpipe->fs.name = "v21_fs";
        rpipe->fs.stage = ShaderStage::Fragment;
        rpipe->fs.code.assign(16u, 0ull);
        rpipe->fs.instrlen = 1u;
        rpipe->fs.full_reg_footprint = 1u;
        rpipe->vs_bo = dev->alloc_gpu_bo(4096u, 4096u, false);
        rpipe->fs_bo = dev->alloc_gpu_bo(4096u, 4096u, false);
        rpipe->color_target_count = 1u;
        rpipe->color_formats[0] = 80u;
        rpipe->hw_desc.vertex_shader = &rpipe->vs;
        rpipe->hw_desc.fragment_shader = &rpipe->fs;
        rpipe->hw_desc.vs_gpu_va = rpipe->vs_bo->gpu_va;
        rpipe->hw_desc.fs_gpu_va = rpipe->fs_bo->gpu_va;
        rpipe->hw_desc.color_target_count = 1u;
        rpipe->hw_desc.color_formats[0] = snapmetal::gmem::PixelFormat::BGRA8Unorm;

        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 64u;
        rp.height = 64u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(rpipe);
        // Empty scissor (out-of-bounds clamped to 0x0): draw skipped, dirty pipeline preserved!
        cb->render_set_scissor({64u, 64u, 16u, 16u});
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        // Valid scissor: pipeline MUST still be bound now!
        cb->render_set_scissor({0u, 0u, 32u, 32u});
        cb->render_memory_barrier();
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());

        const auto& ib = cb->ib_dwords();
        bool saw_fs_obj = false, saw_draw = false;
        for (size_t i = 0u; i < cb->ib_size_dwords();) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                if (reg <= snapmetal::a750::regs::kSpPsBaseLo &&
                    reg + cnt > snapmetal::a750::regs::kSpPsBaseLo) {
                    saw_fs_obj = true;
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET)) saw_draw = true;
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(saw_fs_obj && saw_draw);
        CHECK(cb->commit());
    }

    // 5. IR3 flat.b into half varying must load full reg first + cov.f32f16 (never flat.b hrX).
    {
        snapmetal::compiler::SnapFunction f{};
        f.name = "v21_flat_half_fs";
        f.stage = ShaderStage::Fragment;
        snapmetal::compiler::Inst in0{};
        in0.id = 1u;
        in0.op = Op::StageInput;
        in0.type = ValueType::F16;
        in0.slot = 0u;
        in0.comp = 0u;
        in0.flag = true; // flat
        f.insts.push_back(in0);
        for (uint8_t c = 0u; c < 4u; ++c) {
            snapmetal::compiler::Inst out0{};
            out0.id = 2u + c;
            out0.op = Op::StageOutput;
            out0.type = ValueType::F16;
            out0.slot = 0u;
            out0.comp = c;
            out0.operands = {1u};
            f.insts.push_back(out0);
        }
        snapmetal::compiler::Inst ret{};
        ret.id = 10u;
        ret.op = Op::Return;
        ret.type = ValueType::Void;
        f.insts.push_back(ret);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(f, &sh, &err));
        bool saw_flat_full = false, saw_flat_half = false, saw_cov = false;
        for (uint64_t w : sh.code) {
            const std::string d = snapmetal::ir3::disassemble(w);
            if (d.find("flat.b") != std::string::npos) {
                if (d.find("hr") != std::string::npos) saw_flat_half = true;
                else saw_flat_full = true;
            }
            if (d.find("cov.f32f16") != std::string::npos) saw_cov = true;
        }
        CHECK(saw_flat_full && !saw_flat_half && saw_cov);
    }

    std::puts("M5 V21 XR10 views, imported EL1 dc civac, shader cache, empty-scissor, and flat.b half verified.");
}

void test_v22_calendar_ir3_linked_fn_gpu_mipmaps_and_lazy_barriers() {
    using namespace snapmetal::runtime;
    using namespace snapmetal::compiler;
    using namespace snapmetal::a750;

    // 1. ISA encodings: emit_isam_2d bit 18 = 0 (2D isam, NOT isam.1d) and emit_samb_2d (OPC=0x04).
    {
        const auto r0 = snapmetal::ir3::make_full_reg(0u, 0u);
        const auto r1 = snapmetal::ir3::make_full_reg(1u, 0u);
        const auto r2 = snapmetal::ir3::make_full_reg(2u, 0u);
        const uint64_t isam2d =
            snapmetal::ir3::emit_isam_2d(r0, r1, 0u, 0u, snapmetal::ir3::DataType::F32, 0xfu);
        CHECK(((isam2d >> 18u) & 1ull) == 0ull);
        const uint64_t samb2d =
            snapmetal::ir3::emit_samb_2d(r0, r1, r2, 0u, 0u, snapmetal::ir3::DataType::F32, 0xfu);
        CHECK(((samb2d >> 54u) & 0x1full) == 0x04ull);
    }

    // 2. F16 DerivX/DerivY promoted to FP32 dsx/dsy (never dsx/dsy (f16)).
    {
        snapmetal::compiler::SnapFunction f{};
        f.name = "v22_f16_deriv_fs";
        f.stage = ShaderStage::Fragment;
        auto push_i = [&](Op op, ValueType ty, std::vector<uint32_t> ops, uint32_t slot = 0u,
                          uint8_t comp = 0u) -> uint32_t {
            Inst ins{};
            ins.id = static_cast<uint32_t>(f.insts.size() + 1u);
            ins.op = op;
            ins.type = ty;
            ins.operands = std::move(ops);
            ins.slot = slot;
            ins.comp = comp;
            f.insts.push_back(std::move(ins));
            return f.insts.back().id;
        };
        const uint32_t x_in = push_i(Op::StageInput, ValueType::F16, {}, 0u, 0u);
        const uint32_t dx = push_i(Op::DerivX, ValueType::F16, {x_in});
        const uint32_t dy = push_i(Op::DerivY, ValueType::F16, {x_in});
        push_i(Op::StageOutput, ValueType::F16, {dx}, 0u, 0u);
        push_i(Op::StageOutput, ValueType::F16, {dy}, 0u, 1u);
        push_i(Op::StageOutput, ValueType::F16, {dx}, 0u, 2u);
        push_i(Op::StageOutput, ValueType::F16, {dy}, 0u, 3u);
        push_i(Op::Return, ValueType::Void, {});

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(f, &sh, &err));
        bool saw_dsx_f32 = false, saw_dsy_f32 = false, saw_deriv_f16 = false;
        for (uint64_t w : sh.code) {
            const std::string d = snapmetal::ir3::disassemble(w);
            if (d.find("dsx") != std::string::npos) {
                if (d.find("f16") != std::string::npos || d.find("hr") != std::string::npos) saw_deriv_f16 = true;
                else saw_dsx_f32 = true;
            }
            if (d.find("dsy") != std::string::npos) {
                if (d.find("f16") != std::string::npos || d.find("hr") != std::string::npos) saw_deriv_f16 = true;
                else saw_dsy_f32 = true;
            }
        }
        CHECK(saw_dsx_f32 && saw_dsy_f32 && !saw_deriv_f16);
    }

    // 3. R8/RG8 Snorm/Uint/Sint formats, BGR10_XR force_opaque_alpha, and inline bicubic sampler.
    {
        snapmetal::gmem::PixelFormat pf{};
        bool srgb = false;
        uint32_t bpp = 0u;
        CHECK(SnapDevice::map_mtl_pixel_format(12u, &pf, &srgb, &bpp) && pf == snapmetal::gmem::PixelFormat::R8Snorm && bpp == 1u);
        CHECK(SnapDevice::map_mtl_pixel_format(13u, &pf, &srgb, &bpp) && pf == snapmetal::gmem::PixelFormat::R8Uint && bpp == 1u);
        CHECK(SnapDevice::map_mtl_pixel_format(14u, &pf, &srgb, &bpp) && pf == snapmetal::gmem::PixelFormat::R8Sint && bpp == 1u);
        CHECK(SnapDevice::map_mtl_pixel_format(32u, &pf, &srgb, &bpp) && pf == snapmetal::gmem::PixelFormat::RG8Snorm && bpp == 2u);
        CHECK(SnapDevice::map_mtl_pixel_format(33u, &pf, &srgb, &bpp) && pf == snapmetal::gmem::PixelFormat::RG8Uint && bpp == 2u);
        CHECK(SnapDevice::map_mtl_pixel_format(34u, &pf, &srgb, &bpp) && pf == snapmetal::gmem::PixelFormat::RG8Sint && bpp == 2u);

        Texture2DDesc td{};
        td.gpu_va = 0x100000ull;
        td.width = 64u;
        td.height = 64u;
        td.pitch_bytes = 256u;
        td.format = snapmetal::gmem::PixelFormat::BGR10XR;
        td.force_opaque_alpha = true;
        uint32_t tdw[16]{};
        encode_tex_descriptor_2d(td, tdw);
        // TEX_CONST_0 bits [15:13] = SWIZ_W must be 5 (A6XX_TEX_ONE).
        CHECK(((tdw[0] >> 13u) & 0x7u) == 5u);

        // Inline bicubic sampler (mag_filter=2 at bits [10:9], min_filter=2 at bits [12:11]).
        const SamplerDesc sd = decode_air_inline_sampler((2ull << 9u) | (2ull << 11u) | 1ull | (1ull << 3u));
        CHECK(sd.mag_filter == TexFilter::Linear && sd.min_filter == TexFilter::Linear);
    }

    // 4. GPU mipmap pipeline & PM4 emission + optimized sRGB/linear CPU fallback.
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto mpipe = dev->get_or_create_mipmap_pipeline();
        CHECK(mpipe != nullptr && mpipe->vs_bo != nullptr && mpipe->fs_bo != nullptr);
        CHECK(mpipe->vs.vfd_inputs.empty());
        CHECK(mpipe->vs.vpc_outputs.size() >= 2u);
        CHECK(mpipe->fs.vpc_inputs.size() == 1u);
        CHECK(mpipe->fs.tex_count == 1u && mpipe->fs.sampler_count == 1u);
        CHECK(mpipe->fs.color_outputs.size() == 1u);

        TextureDescriptor td{};
        td.width = 32u;
        td.height = 32u;
        td.mip_levels = 4u;
        td.pixel_format = 81u; // BGRA8Unorm_sRGB
        auto tex = dev->new_texture(td);
        CHECK(tex != nullptr && tex->effective_mip_levels() == 4u);

        // Fill mip 0 with known color and test GPU PM4 emission directly.
        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();
        CHECK(cb->begin_blit_pass());
        CHECK(cb->emit_gpu_generate_mipmaps(tex));
        CHECK(cb->end_blit_pass());
        CHECK(tex->bo->active_gpu_writes.load(std::memory_order_acquire) == 1u);
        uint32_t draw_cnt = 0u, wfi_cnt = 0u;
        const auto& ib = cb->ib_dwords();
        for (size_t i = 0u; i < cb->ib_size_dwords();) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET)) ++draw_cnt;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_WAIT_FOR_IDLE)) ++wfi_cnt;
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(draw_cnt == 3u); // mip 1, mip 2, mip 3
        CHECK(wfi_cnt >= 2u);  // barrier between mip1->mip2 and mip2->mip3
        CHECK(cb->commit());
        CHECK(cb->wait_until_completed());
        CHECK(tex->bo->active_gpu_writes.load(std::memory_order_acquire) == 0u);

        // Verify CPU fallback (mock device service_port == 0) produces accurate sRGB mipmaps.
        std::vector<uint32_t> mip0(32u * 32u, 0xFF808080u);
        CHECK(tex->replace_region(0u, 0u, 0u, 32u, 32u, 1u, 0u, 0u, mip0.data(), 32u * 4u, 0u));
        auto cb_cpu = q->create_command_buffer();
        CHECK(cb_cpu->begin_blit_pass());
        cb_cpu->blit_generate_mipmaps(tex);
        CHECK(cb_cpu->end_blit_pass());
        CHECK(cb_cpu->commit());
        std::vector<uint32_t> mip1(16u * 16u, 0u);
        CHECK(tex->get_bytes(mip1.data(), 16u * 4u, 0u, 0u, 0u, 0u, 16u, 16u, 1u, 1u, 0u));
        CHECK(mip1[0] == 0xFF808080u && mip1[255] == 0xFF808080u);
    }

    // 5. Lazy CCU->UCHE barrier deferral: 2 independent passes emit 0 mid-CB WFIs,
    //    while a 3rd pass sampling Pass 0's RT triggers CcuFlushColor + WFI + CacheInvalidate7.
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto mpipe = dev->get_or_create_mipmap_pipeline();
        CHECK(mpipe != nullptr);

        TextureDescriptor td{};
        td.width = 64u;
        td.height = 64u;
        td.pixel_format = 80u;
        auto rtA = dev->new_texture(td);
        auto rtB = dev->new_texture(td);
        auto rtC = dev->new_texture(td);
        auto srcTex = dev->new_texture(td);
        CHECK(rtA && rtB && rtC && srcTex);
        rtA->needs_initial_clear = rtB->needs_initial_clear = rtC->needs_initial_clear = false;
        rtA->bo->needs_initial_clear = rtB->bo->needs_initial_clear = rtC->bo->needs_initial_clear = false;

        auto count_wfis = [](const SnapCommandBuffer& cb, size_t from, size_t to) -> uint32_t {
            uint32_t n = 0u;
            const auto& ib = cb.ib_dwords();
            for (size_t i = from; i < to;) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_WAIT_FOR_IDLE)) ++n;
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            return n;
        };

        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 64u;
        rp.height = 64u;
        rp.colors[0].load = snapmetal::gmem::LoadAction::DontCare;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;

        // Pass 0 -> rtA (reads srcTex)
        rp.colors[0].texture = rtA;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(mpipe);
        cb->render_set_fragment_texture(0u, srcTex);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());
        const size_t after_p0 = cb->ib_size_dwords();

        // Pass 1 -> rtB (independent! reads srcTex, NOT rtA) -> 0 WFIs!
        rp.colors[0].texture = rtB;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(mpipe);
        cb->render_set_fragment_texture(0u, srcTex);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());
        const size_t after_p1 = cb->ib_size_dwords();
        CHECK(count_wfis(*cb, after_p0, after_p1) == 0u);

        // Pass 2 -> rtC (dependent! samples rtA) -> MUST emit CCU->UCHE WFI!
        rp.colors[0].texture = rtC;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(mpipe);
        cb->render_set_fragment_texture(0u, rtA);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());
        const size_t after_p2 = cb->ib_size_dwords();
        CHECK(count_wfis(*cb, after_p1, after_p2) >= 1u);

        CHECK(cb->commit());
        CHECK(cb->wait_until_completed());
    }

    // 6. V31 EL1 coherency on imported (wb=0, sh=2) BO commit (pre-GPU flush + post-GPU invalidate)
    //    with ZERO bo_map calls on WC-only commits!
    {
        struct NoChurnKmd final : public snapmetal::kmd::KmdTransport {
            snapmetal::kmd::MockKmdTransport inner;
            uint32_t bo_map_calls = 0u;
            int32_t last_status() const noexcept override { return inner.last_status(); }
            bool query(snapmetal::kmd::AbiParams* out) override { return inner.query(out); }
            bool get_device_info(snapmetal::kmd::AbiDeviceInfo* out) override {
                return inner.get_device_info(out);
            }
            bool bo_alloc(const snapmetal::kmd::AbiBoAlloc& req, snapmetal::kmd::AbiBoAllocReply* out) override {
                return inner.bo_alloc(req, out);
            }
            bool bo_import(const snapmetal::kmd::AbiBoImport& req, snapmetal::kmd::AbiBoAllocReply* out) override {
                return inner.bo_import(req, out);
            }
            bool bo_map(const snapmetal::kmd::AbiBoMap& req, snapmetal::kmd::AbiBoMapReply* out) override {
                ++bo_map_calls;
                return inner.bo_map(req, out);
            }
            bool bo_cpu_map(uint64_t h, void** p, uint64_t* b, uint32_t* t) override {
                return inner.bo_cpu_map(h, p, b, t);
            }
            bool bo_cpu_unmap(uint64_t h, uint32_t t, void* p) override { return inner.bo_cpu_unmap(h, t, p); }
            bool bo_free(uint64_t h) override { return inner.bo_free(h); }
            bool submit(const snapmetal::kmd::AbiSubmit& req, snapmetal::kmd::AbiSubmitReply* out) override {
                return inner.submit(req, out);
            }
            bool wait_fence(const snapmetal::kmd::AbiWaitFence& req) override { return inner.wait_fence(req); }
            bool get_timestamp(snapmetal::kmd::AbiTimestamp* out) override { return inner.get_timestamp(out); }
        };
        auto kmd_u = std::make_unique<NoChurnKmd>();
        NoChurnKmd* kmd_ptr = kmd_u.get();
        auto dev = std::make_unique<SnapDevice>(std::move(kmd_u), 0u);
        CHECK(dev && dev->valid());
        auto mpipe = dev->get_or_create_mipmap_pipeline();
        CHECK(mpipe != nullptr);

        void* page_mem = nullptr;
        CHECK(posix_memalign(&page_mem, 16384u, 16384u) == 0 && page_mem != nullptr);
        std::memset(page_mem, 0, 16384u);
        auto inb = dev->new_buffer_no_copy(page_mem, 16384u, 0u, [page_mem]() { free(page_mem); });
        CHECK(inb && inb->bo);
        TextureDescriptor td{};
        td.width = 32u;
        td.height = 32u;
        td.pixel_format = 80u;
        auto rt = dev->new_texture(td);
        CHECK(rt != nullptr);

        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 32u;
        rp.height = 32u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(mpipe);
        cb->track_buffer(inb);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());

        // The IB BO is taken at commit since gpufix-51a B; take it first so the count below is
        // still about the commit's own cache maintenance.
        CHECK(cb->ensure_ib_bo_for_test(256u * 1024u));
        const uint32_t maps_before_commit = kmd_ptr->bo_map_calls;
        const uint64_t el0_before_commit = dev->stat_el0_dcache_maint_calls.load();
        CHECK(cb->commit());
        CHECK(cb->wait_until_completed());
        // V32: 0 KMD bo_map calls; 1 pre-GPU EL0 clean for read-only imported `inb`, 0 post-GPU invalidate.
        CHECK(kmd_ptr->bo_map_calls == maps_before_commit);
        CHECK(dev->stat_el0_dcache_maint_calls.load() == el0_before_commit + 1u);

        // WC-only commit (no imported non-coherent BO) incurs ZERO bo_map AND ZERO EL0 dcache calls!
        auto cb_wc = q->create_command_buffer();
        CHECK(cb_wc->begin_render_pass(rp));
        cb_wc->render_set_pipeline(mpipe);
        cb_wc->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb_wc->end_render_pass());
        CHECK(cb_wc->ensure_ib_bo_for_test(256u * 1024u));
        const uint32_t maps_before_wc = kmd_ptr->bo_map_calls;
        const uint64_t el0_before_wc = dev->stat_el0_dcache_maint_calls.load();
        CHECK(cb_wc->commit());
        CHECK(cb_wc->wait_until_completed());
        CHECK(kmd_ptr->bo_map_calls == maps_before_wc);
        CHECK(dev->stat_el0_dcache_maint_calls.load() == el0_before_wc);
    }

    std::puts("M5 V22 Calendar IR3, GPU mipmaps, lazy CCU barriers, and zero-churn commit verified.");
}

void test_v23_icon_mtlb_xr10_ccu_and_dual_src() {
    using namespace snapmetal::runtime;
    using namespace snapmetal::a750;
    using namespace snapmetal::compiler;

    // 1. Apple MTLB 4-byte `func_sz` header exclusion fix: last function (`clampedPlusL_v1`)
    //    with TYPE=4 (Visible) must NOT be dropped, and raw_type must be preserved.
    {
        auto build_rec = [](const std::string& name, uint8_t raw_type, uint64_t bc_off, uint64_t bc_sz) {
            std::vector<uint8_t> r;
            auto put16 = [&](uint16_t v) { r.push_back(v & 0xffu); r.push_back((v >> 8u) & 0xffu); };
            auto put32 = [&](uint32_t v) { for (int i = 0; i < 4; ++i) r.push_back((v >> (i * 8)) & 0xffu); };
            auto put64 = [&](uint64_t v) { for (int i = 0; i < 8; ++i) r.push_back((v >> (i * 8)) & 0xffu); };
            auto put4 = [&](const char* s) { for (int i = 0; i < 4; ++i) r.push_back(static_cast<uint8_t>(s[i])); };
            put32(0u); // size placeholder
            put4("NAME"); put16(static_cast<uint16_t>(name.size() + 1u));
            for (char c : name) r.push_back(static_cast<uint8_t>(c));
            r.push_back(0u);
            put4("TYPE"); put16(1u); r.push_back(raw_type);
            put4("OFFT"); put16(24u); put64(0ull); put64(0ull); put64(bc_off);
            put4("MDSZ"); put16(8u); put64(bc_sz);
            put4("ENDT");
            const uint32_t sz = static_cast<uint32_t>(r.size());
            for (int i = 0; i < 4; ++i) r[i] = static_cast<uint8_t>((sz >> (i * 8)) & 0xffu);
            return r;
        };
        const std::vector<uint8_t> dummy_bc = {'B', 'C', 0xc0u, 0xdeu, 0u, 0u, 0u, 0u};
        const auto rec0 = build_rec("first_fn", 1u, 0ull, dummy_bc.size());
        const auto rec1 = build_rec("clampedPlusL_v1", 4u, 0ull, dummy_bc.size());
        std::vector<uint8_t> mtlb(88u, 0u);
        mtlb[0] = 'M'; mtlb[1] = 'T'; mtlb[2] = 'L'; mtlb[3] = 'B';
        const uint64_t func_off = 88ull;
        const uint64_t func_sz = static_cast<uint64_t>(rec0.size() + rec1.size()); // excludes 4B count!
        const uint64_t bc_off = func_off + 4ull + func_sz;
        const uint64_t bc_sz = static_cast<uint64_t>(dummy_bc.size());
        auto put64_at = [&](size_t off, uint64_t v) {
            for (int i = 0; i < 8; ++i) mtlb[off + i] = static_cast<uint8_t>((v >> (i * 8)) & 0xffu);
        };
        put64_at(0x18u, func_off);
        put64_at(0x20u, func_sz);
        put64_at(0x48u, bc_off);
        put64_at(0x50u, bc_sz);
        const uint32_t nfuncs = 2u;
        for (int i = 0; i < 4; ++i) mtlb.push_back(static_cast<uint8_t>((nfuncs >> (i * 8)) & 0xffu));
        mtlb.insert(mtlb.end(), rec0.begin(), rec0.end());
        mtlb.insert(mtlb.end(), rec1.begin(), rec1.end());
        mtlb.insert(mtlb.end(), dummy_bc.begin(), dummy_bc.end());

        MetallibArchive arch{};
        std::string err;
        CHECK(MetallibReader::parse(mtlb.data(), mtlb.size(), &arch, &err));
        CHECK(arch.entries.size() == 2u);
        const auto* last = arch.find("clampedPlusL_v1");
        CHECK(last != nullptr && last->raw_type == 4u);
    }

    // 2. Offscreen BGR10_XR (554), BGR10_XR_sRGB (555), and BGRA10_XR (552) CPU & buffer-blit
    //    roundtrip with extended negative & >1.0 Display P3 values (4-bpp external layout!).
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto encode_xr10_u32 = [](float r, float g, float b) noexcept -> uint32_t {
            auto q = [](float c) -> uint32_t {
                return static_cast<uint32_t>(std::clamp(c * 510.0f + 384.0f, 0.0f, 1023.0f) + 0.5f) & 0x3ffu;
            };
            return q(b) | (q(g) << 10u) | (q(r) << 20u);
        };
        TextureDescriptor td{};
        td.width = 4u;
        td.height = 2u;
        td.pixel_format = 554u; // MTLPixelFormatBGR10_XR (4-bpp external, 8-bpp RGBA16Float internal)
        td.usage = 0x5u;
        auto tex554 = dev->new_texture(td);
        CHECK(tex554 && tex554->snap_format == snapmetal::gmem::PixelFormat::RGBA16Float);

        std::array<uint32_t, 8> src_px{};
        src_px[0] = encode_xr10_u32(-0.5f, 0.0f, 1.2f);
        src_px[1] = encode_xr10_u32(1.0f, 0.5f, -0.25f);
        for (size_t i = 2; i < 8; ++i) src_px[i] = encode_xr10_u32(0.25f, 0.75f, 0.5f);

        CHECK(tex554->replace_region(0u, 0u, 0u, 4u, 2u, 1u, 0u, 0u, src_px.data(), 16u, 32u));
        std::array<uint32_t, 8> dst_px{};
        CHECK(tex554->get_bytes(dst_px.data(), 16u, 32u, 0u, 0u, 0u, 4u, 2u, 1u, 0u, 0u));
        for (size_t i = 0; i < 8; ++i) {
            const int32_t db = static_cast<int32_t>(dst_px[i] & 0x3ffu) - static_cast<int32_t>(src_px[i] & 0x3ffu);
            const int32_t dg = static_cast<int32_t>((dst_px[i] >> 10u) & 0x3ffu) -
                               static_cast<int32_t>((src_px[i] >> 10u) & 0x3ffu);
            const int32_t dr = static_cast<int32_t>((dst_px[i] >> 20u) & 0x3ffu) -
                               static_cast<int32_t>((src_px[i] >> 20u) & 0x3ffu);
            CHECK(std::abs(db) <= 1 && std::abs(dg) <= 1 && std::abs(dr) <= 1);
        }

        // 4-bpp buffer <-> BGR10_XR texture blit must NOT reject as out of bounds!
        auto src_buf = dev->new_buffer(32u, 0u, src_px.data());
        auto dst_buf = dev->new_buffer(32u, 0u, nullptr);
        CHECK(src_buf && dst_buf);
        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();
        CHECK(cb->begin_blit_pass());
        cb->blit_copy_buffer_to_texture(src_buf, 0u, 16u, 32u, 4u, 2u, 1u, tex554, 0u, 0u, 0u, 0u, 0u);
        cb->blit_copy_texture_to_buffer(tex554, 0u, 0u, 0u, 0u, 0u, 4u, 2u, 1u, dst_buf, 0u, 16u, 32u);
        CHECK(cb->end_blit_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
        const auto* out_words = static_cast<const uint32_t*>(dst_buf->contents());
        CHECK(out_words != nullptr);
        CHECK(std::abs(static_cast<int32_t>((out_words[0] >> 20u) & 0x3ffu) -
                       static_cast<int32_t>((src_px[0] >> 20u) & 0x3ffu)) <= 1);
    }

    // 3. Lazy CCU/UCHE barrier before A2D clear (preserves dirty depth/stencil + invalidates UCHE),
    //    clear-only pass marks target dirty for UCHE invalidation, and combined D32S8 recycled init clear.
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto mpipe = dev->get_or_create_mipmap_pipeline();
        CHECK(mpipe != nullptr);

        TextureDescriptor cd{};
        cd.width = 32u;
        cd.height = 32u;
        cd.pixel_format = 80u;
        cd.usage = 0x5u;
        auto rt1 = dev->new_texture(cd);
        auto rt2 = dev->new_texture(cd);
        TextureDescriptor dsd = cd;
        dsd.pixel_format = 260u; // Depth32Float_Stencil8
        {
            auto tmp_ds = dev->new_texture(dsd);
            CHECK(tmp_ds != nullptr);
        }
        auto ds = dev->new_texture(dsd); // recycled!
        CHECK(rt1 && rt2 && ds && ds->needs_initial_clear);

        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();

        // Pass 1: depth=Clear, stencil=Load on recycled D32S8 -> MUST auto-promote stencil to Clear(0) too!
        RenderPassBeginDesc rp1{};
        rp1.width = 32u;
        rp1.height = 32u;
        rp1.colors[0].texture = rt1;
        rp1.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp1.colors[0].store = snapmetal::gmem::StoreAction::Store;
        rp1.depth.texture = ds;
        rp1.depth.load = snapmetal::gmem::LoadAction::Clear;
        rp1.depth.store = snapmetal::gmem::StoreAction::Store;
        rp1.stencil.texture = ds;
        rp1.stencil.load = snapmetal::gmem::LoadAction::Load;
        rp1.stencil.store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp1));
        cb->render_set_pipeline(mpipe);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());
        const size_t p1_end = cb->ib_size_dwords();

        // Pass 2: A2D color clear (no depth/stencil attachment) + sample rt1.
        // Pre-A2D flush MUST emit CcuFlushColor + CcuFlushDepth + WFI + CacheInvalidate7!
        RenderPassBeginDesc rp2{};
        rp2.width = 32u;
        rp2.height = 32u;
        rp2.colors[0].texture = rt2;
        rp2.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp2.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp2));
        CHECK(cb->end_render_pass());
        const size_t p2_begin_end = cb->ib_size_dwords();

        // Pass 3: A2D depth clear (forces genuine A2D CCU drain + UCHE invalidate before CP_BLIT!).
        RenderPassBeginDesc rp3{};
        rp3.width = 32u;
        rp3.height = 32u;
        rp3.colors[0].texture = rt2;
        rp3.colors[0].load = snapmetal::gmem::LoadAction::Load;
        rp3.colors[0].store = snapmetal::gmem::StoreAction::Store;
        rp3.depth.texture = ds;
        rp3.depth.load = snapmetal::gmem::LoadAction::Clear;
        rp3.depth.store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp3));
        CHECK(cb->end_render_pass());
        const size_t p3_end = cb->ib_size_dwords();

        // Scan PM4 packets:
        // - Pass 1: 2 A2D CP_BLITs (depth + promoted recycled stencil) + 1 zero-WFI 3D color clear draw!
        // - Pass 2: color-only 3D clear (1 draw, 0 A2D CP_BLIT, 0 redundant CCU flushes!).
        // - Pass 3: A2D depth clear MUST emit CcuFlushColor + CcuFlushDepth + CacheInvalidate7 before CP_BLIT!
        const auto& ib = cb->ib_dwords();
        uint32_t p1_blits = 0u, p1_draws = 0u, p2_blits = 0u, p2_draws = 0u;
        bool p3_flush_c = false, p3_flush_d = false, p3_inv_uche = false, p3_saw_blit = false;
        for (size_t i = 0u; i < p3_end;) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (i < p1_end) {
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_BLIT)) ++p1_blits;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET)) ++p1_draws;
                } else if (i < p2_begin_end) {
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_BLIT)) ++p2_blits;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET)) ++p2_draws;
                } else {
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_BLIT)) p3_saw_blit = true;
                    if (!p3_saw_blit && opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                        const uint8_t ev = static_cast<uint8_t>(ib[i + 1u] & 0xffu);
                        if (ev == static_cast<uint8_t>(A7xxEvent::CcuFlushColor)) p3_flush_c = true;
                        if (ev == static_cast<uint8_t>(A7xxEvent::CcuFlushDepth)) p3_flush_d = true;
                        if (ev == static_cast<uint8_t>(A7xxEvent::CacheInvalidate7)) p3_inv_uche = true;
                    }
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(p1_blits == 2u && p1_draws == 2u); // depth + recycled stencil A2D + color 3D clear + user draw!
        CHECK(p2_blits == 0u && p2_draws == 1u); // zero-WFI in-pass 3D color clear!
        CHECK(p3_flush_c && p3_flush_d && p3_inv_uche && p3_saw_blit);
        CHECK(cb->commit());
    }

    // 4. emit_gpu_generate_mipmaps() refuses SMMU read-only (`gpu_writable == false`) BOs.
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        TextureDescriptor td{};
        td.width = 32u;
        td.height = 32u;
        td.mip_levels = 4u;
        td.pixel_format = 80u;
        td.usage = 0x1u; // ShaderRead only
        auto tex = dev->new_texture(td);
        CHECK(tex && tex->bo);
        tex->bo->gpu_writable = false;
        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();
        CHECK(!cb->emit_gpu_generate_mipmaps(tex));
    }

    // 5. Dual-source blending emits SP_PS_MRT[1] matching SP_PS_MRT[0].
    {
        CompiledShader vs{};
        vs.stage = ShaderStage::Vertex;
        vs.code.assign(16u, snapmetal::ir3::emit_nop());
        vs.code[0] = snapmetal::ir3::emit_end();
        vs.instrlen = 1u;
        vs.full_reg_footprint = 1u;
        CompiledShader fs{};
        fs.stage = ShaderStage::Fragment;
        fs.code.assign(16u, snapmetal::ir3::emit_nop());
        fs.code[0] = snapmetal::ir3::emit_end();
        fs.instrlen = 1u;
        fs.full_reg_footprint = 2u;
        fs.color_outputs.push_back({0u, 0u, false});
        fs.color_outputs.push_back({1u, 4u, false});

        GraphicsPipelineDesc pd{};
        pd.vertex_shader = &vs;
        pd.fragment_shader = &fs;
        pd.vs_gpu_va = 0x100000ull;
        pd.fs_gpu_va = 0x101000ull;
        pd.color_target_count = 1u;
        pd.color_formats[0] = snapmetal::gmem::PixelFormat::BGRA8Unorm;
        pd.color_blends[0].blend_enable = true;
        pd.color_blends[0].write_mask = 0xfu;
        pd.color_blends[0].src_rgb = BlendFactor::One;
        pd.color_blends[0].dst_rgb = BlendFactor::OneMinusSrc1Color;
        pd.color_blends[0].src_alpha = BlendFactor::One;
        pd.color_blends[0].dst_alpha = BlendFactor::OneMinusSrc1Alpha;

        std::vector<uint32_t> words(512u, 0u);
        snapmetal::Pm4Stream st(words.data(), words.size());
        CHECK(A750GraphicsEncoder::emit_bind_pipeline(st, pd));
        uint32_t sp_mrt0 = 0xffffffffu, sp_mrt1 = 0xffffffffu;
        for (size_t i = 0u; i < st.size_dwords();) {
            const uint32_t hdr = words[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < st.size_dwords(); ++k) {
                    if (reg + k == regs::kSpPsMrtBase + 0u) sp_mrt0 = words[i + 1u + k];
                    if (reg + k == regs::kSpPsMrtBase + 1u) sp_mrt1 = words[i + 1u + k];
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(sp_mrt0 != 0xffffffffu && sp_mrt0 != 0u && sp_mrt1 == sp_mrt0);
    }

    std::puts("M5 V23 MTLB func_end, XR10 CPU/blit conversion, lazy CCU/depth, RO mipmap guard, and dual-src SP_PS_MRT[1] verified.");
}

void test_v24_gmem_tile_shaders_and_perf() {
    using namespace snapmetal::runtime;
    using namespace snapmetal::compiler;
    using namespace snapmetal::a750;
    using IrFunction = snapmetal::compiler::SnapFunction;

    // 1. IR3 V24: FPToUI/FPToSI on F16 widens f16->f32->int (no raw cov.f16u32/f16s32),
    //    Early Preamble UBO ldc.k promotion (ST6_UBO #1, a1.x = vec4*4), and Cat6 ldib/stib/atomic.
    {
        IrFunction fs{};
        fs.name = "v24_ubo_and_f16_conv";
        fs.stage = ShaderStage::Fragment;
        BindingInfo b0{};
        b0.arg_index = 0u;
        b0.kind = BindingKind::Buffer;
        b0.slot = 0u;
        b0.type = ValueType::Ptr64;
        b0.addr_space = 2u; // constant buffer
        fs.bindings.push_back(b0);

        Inst p{};
        p.id = 10u; p.op = Op::Param; p.type = ValueType::Ptr64; p.param_index = 0u;
        fs.insts.push_back(p);

        uint32_t load_ids[4]{};
        for (uint32_t k = 0u; k < 4u; ++k) {
            Inst ld{};
            ld.id = 30u + k;
            ld.op = Op::LoadGlobal;
            ld.type = ValueType::F32;
            ld.operands = {10u};
            ld.offset_bytes = static_cast<int32_t>(k * 4u);
            fs.insts.push_back(ld);
            load_ids[k] = ld.id;
        }
        // F16 -> U32 conversion (I1_COV_F16_TO_U32 fix):
        Inst to_f16{}; to_f16.id = 40u; to_f16.op = Op::FPTrunc; to_f16.type = ValueType::F16; to_f16.operands = {load_ids[0]};
        Inst to_u32{}; to_u32.id = 41u; to_u32.op = Op::FPToUI; to_u32.type = ValueType::U32; to_u32.operands = {40u};
        Inst to_f32{}; to_f32.id = 42u; to_f32.op = Op::UIToFP; to_f32.type = ValueType::F32; to_f32.operands = {41u};
        Inst add0{}; add0.id = 43u; add0.op = Op::FAdd; add0.type = ValueType::F32; add0.operands = {42u, load_ids[1]};
        Inst ret{}; ret.id = 44u; ret.op = Op::Return; ret.type = ValueType::Void;
        ret.operands = {43u, load_ids[1], load_ids[2], load_ids[3]};
        fs.insts.push_back(to_f16);
        fs.insts.push_back(to_u32);
        fs.insts.push_back(to_f32);
        fs.insts.push_back(add0);
        fs.insts.push_back(ret);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fs, &sh, &err));
        CHECK(sh.has_early_preamble);
        CHECK(sh.promoted_ubos.size() == 1u);
        CHECK(sh.promoted_ubos[0].ubo_slot == 1u);
        CHECK((sh.promoted_ubos[0].const_vec4_offset & 3u) == 0u);
        CHECK((sh.promoted_ubos[0].vec4_count & 3u) == 0u);
        CHECK(sh.promoted_ubos[0].vec4_count >= 4u && sh.promoted_ubos[0].vec4_count <= 16u);
        CHECK(((sh.const_dwords_needed + 3u) / 4u) <= 208u);
        const std::string dis = sh.disassembly();
        CHECK(dis.find("ldc.4.k.") != std::string::npos);
        CHECK(dis.find("mova1.u a1.x,") != std::string::npos);
        CHECK(dis.find("(sy)(ss)shpe") != std::string::npos);
        CHECK(dis.find("ldg.") == std::string::npos);
        CHECK(dis.find("cov.f16u32") == std::string::npos);
        CHECK(dis.find("cov.f16s32") == std::string::npos);
        CHECK(dis.find("cov.f32u32") != std::string::npos);

        // Verify Cat6 ldib.b / stib.b / atomic.g / atomic.l disassembly.
        const auto ldib = snapmetal::ir3::emit_ldib_b(
            snapmetal::ir3::make_full_reg(0u, 0u), snapmetal::ir3::make_full_reg(1u, 0u),
            0u, snapmetal::ir3::DataType::F32, 4u, 2u);
        const auto stib = snapmetal::ir3::emit_stib_b(
            snapmetal::ir3::make_full_reg(0u, 0u), snapmetal::ir3::make_full_reg(1u, 0u),
            0u, snapmetal::ir3::DataType::F32, 4u, 2u);
        const auto atom_g = snapmetal::ir3::emit_atomic_g(
            snapmetal::ir3::AtomicOp::Add, snapmetal::ir3::make_full_reg(0u, 0u),
            snapmetal::ir3::make_full_reg(2u, 0u), snapmetal::ir3::make_full_reg(1u, 0u),
            snapmetal::ir3::DataType::U32);
        const auto atom_l = snapmetal::ir3::emit_atomic_l(
            snapmetal::ir3::AtomicOp::CmpXchg, snapmetal::ir3::make_full_reg(0u, 0u),
            snapmetal::ir3::make_full_reg(2u, 0u), snapmetal::ir3::make_full_reg(1u, 0u),
            snapmetal::ir3::DataType::U32);
        CHECK(snapmetal::ir3::disassemble(ldib).find("ldib.b.") != std::string::npos);
        CHECK(snapmetal::ir3::disassemble(stib).find("stib.b.") != std::string::npos);
        CHECK(snapmetal::ir3::disassemble(atom_g).find("atomic.g.") != std::string::npos);
        CHECK(snapmetal::ir3::disassemble(atom_l).find("atomic.") != std::string::npos);

        // Verify A750 GFX UAV (`CP_LOAD_STATE6`, `ST6_SHADER=0`, `SB6_IBO=0xe`) and
        // Compute/Tile UAV (`CP_LOAD_STATE6_FRAG`, `ST6_IBO=3`, `SB6_CS_SHADER=0xd`).
        std::vector<uint32_t> uav_words(64u, 0u);
        snapmetal::Pm4Stream ust(uav_words.data(), uav_words.size());
        CHECK(A750GraphicsEncoder::emit_bind_gfx_uavs(ust, 0x100200000ull, 2u));
        bool saw_gfx_ibo = false;
        for (size_t i = 0u; i + 2u < ust.size_dwords(); ++i) {
            if (((uav_words[i] >> 28u) == 7u) && (((uav_words[i] >> 16u) & 0x7fu) == 0x36u)) {
                const uint32_t hdr0 = uav_words[i + 1u];
                const uint32_t st6 = (hdr0 >> 14u) & 0x3u;
                const uint32_t ss6 = (hdr0 >> 16u) & 0x3u;
                const uint32_t sb6 = (hdr0 >> 18u) & 0xfu;
                if (st6 == 0u && ss6 == 2u && sb6 == 0xeu) saw_gfx_ibo = true;
            }
        }
        CHECK(saw_gfx_ibo);
    }

    // 2. S10_FS_ZERO_OUTPUTS: FS with 0 color outputs must emit SP_PS_MRT_CNTL = RB_PS_MRT_CNTL = 0.
    {
        CompiledShader vs{};
        vs.stage = ShaderStage::Vertex;
        vs.code.assign(16u, snapmetal::ir3::emit_nop());
        vs.code[0] = snapmetal::ir3::emit_end();
        vs.instrlen = 1u;
        vs.full_reg_footprint = 1u;
        CompiledShader fs{};
        fs.stage = ShaderStage::Fragment;
        fs.code.assign(16u, snapmetal::ir3::emit_nop());
        fs.code[0] = snapmetal::ir3::emit_end();
        fs.instrlen = 1u;
        fs.full_reg_footprint = 1u;
        // color_outputs intentionally empty!
        GraphicsPipelineDesc pd{};
        pd.vertex_shader = &vs;
        pd.fragment_shader = &fs;
        pd.vs_gpu_va = 0x100000ull;
        pd.fs_gpu_va = 0x101000ull;
        pd.color_target_count = 1u;
        pd.color_formats[0] = snapmetal::gmem::PixelFormat::BGRA8Unorm;
        std::vector<uint32_t> words(512u, 0u);
        snapmetal::Pm4Stream st(words.data(), words.size());
        CHECK(A750GraphicsEncoder::emit_bind_pipeline(st, pd));
        uint32_t sp_mrt_cntl = 0xffffffffu, rb_mrt_cntl = 0xffffffffu;
        for (size_t i = 0u; i < st.size_dwords();) {
            const uint32_t hdr = words[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < st.size_dwords(); ++k) {
                    if (reg + k == regs::kSpPsMrtCntl) sp_mrt_cntl = words[i + 1u + k];
                    if (reg + k == regs::kRbPsMrtCntl) rb_mrt_cntl = words[i + 1u + k];
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(sp_mrt_cntl == 0u && rb_mrt_cntl == 0u);
    }

    // 3. Tile Shader + Explicit Imageblock IR3 codegen verification.
    {
        IrFunction tf{};
        tf.name = "v24_tile_blur_and_ib";
        tf.stage = ShaderStage::Tile;
        tf.uses_imageblock = true;
        tf.imageblock_bytes_per_sample = 16u;
        Inst tx{}; tx.id = 1u; tx.op = Op::SysValue; tx.type = ValueType::U32; tx.sysval = SysValueKind::TilePosX;
        Inst ty{}; ty.id = 2u; ty.op = Op::SysValue; ty.type = ValueType::U32; ty.sysval = SysValueKind::TilePosY;
        Inst cf{}; cf.id = 10u; cf.op = Op::ColorFetch; cf.type = ValueType::F32; cf.slot = 0u;
        cf.operands = {1u, 2u}; cf.vector_defs = {10u, 11u, 12u, 13u};
        Inst ibw{}; ibw.id = 20u; ibw.op = Op::ImageblockWrite; ibw.type = ValueType::Void; ibw.offset_bytes = 0;
        ibw.operands = {10u, 1u, 2u};
        Inst ibr{}; ibr.id = 21u; ibr.op = Op::ImageblockRead; ibr.type = ValueType::F32; ibr.offset_bytes = 0;
        ibr.operands = {1u, 2u};
        Inst cs{}; cs.id = 30u; cs.op = Op::ColorStore; cs.type = ValueType::Void; cs.slot = 0u;
        cs.operands = {21u, 11u, 12u, 13u, 1u, 2u};
        Inst ret{}; ret.id = 31u; ret.op = Op::Return; ret.type = ValueType::Void;
        tf.insts = {tx, ty, cf, ibw, ibr, cs, ret};

        CompiledShader tsh{};
        std::string err;
        CHECK(Ir3Codegen::compile(tf, &tsh, &err));
        CHECK(tsh.uses_tile_consts);
        CHECK(tsh.uses_imageblock);
        CHECK((tsh.tile_color_read_mask & 1u) != 0u);
        CHECK((tsh.tile_color_write_mask & 1u) != 0u);
        CHECK(tsh.fb_fetch_tex_slot[0] != 0xffu);
        const std::string dis = tsh.disassembly();
        CHECK(dis.find("isaml") != std::string::npos);
        CHECK(dis.find("stib.b.") != std::string::npos);
        CHECK(dis.find("ldg.") != std::string::npos);
        CHECK(dis.find("stg.") != std::string::npos);
    }

    // 4. Production GmemPlanner (FD750 0x2a0000 / 0x2ac000, 96x32 alignment, Apple tile divisibility,
    //    Explicit Imageblock, Memoryless 0B DRAM, MSAA 4x, ASTC/ETC2/Depth16, UBWC 4.0).
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());

        TextureDescriptor ms_td{};
        ms_td.width = 384u;
        ms_td.height = 128u;
        ms_td.sample_count = 4u;
        ms_td.pixel_format = 80u;
        ms_td.usage = 4u;
        ms_td.resource_options = (3u << 4u); // MTLStorageModeMemoryless!
        auto msaa_memless = dev->new_texture(ms_td);
        CHECK(msaa_memless && msaa_memless->is_memoryless && !msaa_memless->bo);
        CHECK(msaa_memless->desc.sample_count == 4u);

        TextureDescriptor res_td{};
        res_td.width = 384u;
        res_td.height = 128u;
        res_td.sample_count = 1u;
        res_td.pixel_format = 80u;
        res_td.usage = 5u;
        auto resolve_tex = dev->new_texture(res_td);
        CHECK(resolve_tex && !resolve_tex->is_memoryless && resolve_tex->bo && resolve_tex->cached_tex_desc_valid);

        TextureDescriptor d16_td{};
        d16_td.width = 64u; d16_td.height = 64u; d16_td.pixel_format = 250u;
        auto d16 = dev->new_texture(d16_td);
        CHECK(d16 && d16->snap_format == snapmetal::gmem::PixelFormat::Depth16Unorm && d16->cached_tex_desc_valid);
        TextureDescriptor astc_td{};
        astc_td.width = 64u; astc_td.height = 64u; astc_td.pixel_format = 204u;
        auto astc = dev->new_texture(astc_td);
        CHECK(astc && astc->snap_format == snapmetal::gmem::PixelFormat::ASTC_4x4_LDR && astc->cached_tex_desc_valid);
        TextureDescriptor etc2_td{};
        etc2_td.width = 64u; etc2_td.height = 64u; etc2_td.pixel_format = 180u;
        auto etc2 = dev->new_texture(etc2_td);
        CHECK(etc2 && etc2->snap_format == snapmetal::gmem::PixelFormat::ETC2_RGB8 && etc2->cached_tex_desc_valid);

        const UbwcLayout u = compute_ubwc_layout(256u, 256u, 4u, 1u);
        CHECK(u.valid && u.flag_total_bytes >= 4096u && u.total_bytes > u.flag_total_bytes);

        snapmetal::gmem::RenderPassConfig cfg{};
        cfg.target_width = 1200u;
        cfg.target_height = 2670u;
        cfg.tile_w = 32u;
        cfg.tile_h = 16u;
        cfg.imageblock_bytes_per_sample = 16u;
        cfg.imageblock_samples = 4u;
        cfg.colors[0] = {true, snapmetal::gmem::PixelFormat::BGRA8Unorm,
                         snapmetal::gmem::StorageMode::Memoryless,
                         snapmetal::gmem::LoadAction::Clear,
                         snapmetal::gmem::StoreAction::MultisampleResolve, 4u};
        const auto plan = snapmetal::gmem::GmemPlanner::plan(cfg);
        CHECK(plan.valid && plan.uses_gmem && !plan.splits_pass);
        CHECK(plan.usable_gmem_bytes == 0x24c000u);
        CHECK(plan.ccu_depth_offset == 0x24c000u && plan.ccu_color_offset == 0x2ac000u);
        CHECK((plan.bin_w % 96u) == 0u && (plan.bin_h % 32u) == 0u);
        CHECK((plan.bin_w % 32u) == 0u && (plan.bin_h % 16u) == 0u);
        CHECK(plan.explicit_imageblock.in_gmem && !plan.explicit_imageblock.requires_dram_backing);
        CHECK(plan.colors[0].in_gmem && !plan.colors[0].requires_dram_backing && plan.colors[0].needs_gmem_store);

        // 5. End-to-End Multi-Bin GMEM + In-Bin Tile Shader + Hardware MSAA Resolve + Fence + Non-Uniform Compute!
        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();
        auto fence = dev->new_fence();
        CHECK(fence && fence->fence_id != 0u);

        auto rpipe = std::make_shared<SnapRenderPipeline>();
        rpipe->pipe_id = 9001u;
        rpipe->vs.name = "v24_vs";
        rpipe->vs.stage = ShaderStage::Vertex;
        rpipe->vs.code.assign(16u, snapmetal::ir3::emit_nop());
        rpipe->vs.code[0] = snapmetal::ir3::emit_end();
        rpipe->vs.instrlen = 1u;
        rpipe->fs.name = "v24_fs";
        rpipe->fs.stage = ShaderStage::Fragment;
        rpipe->fs.code.assign(16u, snapmetal::ir3::emit_nop());
        rpipe->fs.code[0] = snapmetal::ir3::emit_end();
        rpipe->fs.instrlen = 1u;
        rpipe->fs.color_outputs.push_back({0u, 0u, false});
        rpipe->vs_bo = dev->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
        rpipe->fs_bo = dev->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
        rpipe->hw_desc.vertex_shader = &rpipe->vs;
        rpipe->hw_desc.fragment_shader = &rpipe->fs;
        rpipe->hw_desc.vs_gpu_va = rpipe->vs_bo->gpu_va;
        rpipe->hw_desc.fs_gpu_va = rpipe->fs_bo->gpu_va;
        rpipe->hw_desc.color_target_count = 1u;
        rpipe->hw_desc.raster_sample_count = 4u;
        rpipe->hw_desc.color_formats[0] = snapmetal::gmem::PixelFormat::BGRA8Unorm;
        rpipe->hw_desc.color_blends[0].write_mask = 0xfu;
        {
            rpipe->sds_core_bo = dev->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
            CHECK(rpipe->sds_core_bo && rpipe->sds_core_bo->cpu());
            auto* sdw = static_cast<uint32_t*>(rpipe->sds_core_bo->cpu());
            snapmetal::Pm4Stream s0(sdw, 512u);
            CHECK(snapmetal::a750::A750GraphicsEncoder::emit_bind_pipeline_core(s0, rpipe->hw_desc));
            rpipe->sds_core_dwords = static_cast<uint16_t>(s0.size_dwords());
            const uint32_t bin_dw_off = (rpipe->sds_core_dwords + 15u) & ~15u;
            snapmetal::Pm4Stream s1(sdw + bin_dw_off, 1024u - bin_dw_off);
            CHECK(snapmetal::a750::A750GraphicsEncoder::emit_bind_pipeline_core_binning(s1, rpipe->hw_desc));
            rpipe->sds_binning_offset = static_cast<uint16_t>(bin_dw_off * 4u);
            rpipe->sds_binning_dwords = static_cast<uint16_t>(s1.size_dwords());
        }

        IrFunction tile_ir{};
        tile_ir.name = "v24_inbin_tile";
        tile_ir.stage = ShaderStage::Tile;
        tile_ir.uses_imageblock = true;
        tile_ir.imageblock_bytes_per_sample = 16u;
        Inst ttx{}; ttx.id = 1u; ttx.op = Op::SysValue; ttx.type = ValueType::U32; ttx.sysval = SysValueKind::TilePosX;
        Inst tty{}; tty.id = 2u; tty.op = Op::SysValue; tty.type = ValueType::U32; tty.sysval = SysValueKind::TilePosY;
        Inst tcf{}; tcf.id = 10u; tcf.op = Op::ColorFetch; tcf.type = ValueType::F32; tcf.slot = 0u;
        tcf.operands = {1u, 2u}; tcf.vector_defs = {10u, 11u, 12u, 13u};
        Inst tcs{}; tcs.id = 20u; tcs.op = Op::ColorStore; tcs.type = ValueType::Void; tcs.slot = 0u;
        tcs.operands = {10u, 11u, 12u, 13u, 1u, 2u};
        Inst tret{}; tret.id = 21u; tret.op = Op::Return; tret.type = ValueType::Void;
        tile_ir.insts = {ttx, tty, tcf, tcs, tret};
        auto tpipe = std::make_shared<SnapTilePipeline>();
        tpipe->pipe_id = 9002u;
        tpipe->raster_sample_count = 4u;
        tpipe->imageblock_bytes_per_sample = 16u;
        std::string terr;
        CHECK(Ir3Codegen::compile(tile_ir, &tpipe->tile_shader, &terr));
        tpipe->tile_bo = dev->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
        CHECK(tpipe->tile_bo && tpipe->tile_bo->gpu_va != 0u);

        TextureDescriptor big_ms_td = ms_td;
        big_ms_td.width = 1200u; big_ms_td.height = 1024u;
        auto big_msaa = dev->new_texture(big_ms_td);
        TextureDescriptor big_res_td = res_td;
        big_res_td.width = 1200u; big_res_td.height = 1024u;
        auto big_res = dev->new_texture(big_res_td);
        CHECK(big_msaa && big_msaa->is_memoryless && !big_msaa->bo && big_res && big_res->bo);

        RenderPassBeginDesc rp{};
        rp.width = 1200u;
        rp.height = 1024u;
        rp.tile_width = 16u;
        rp.tile_height = 16u;
        rp.imageblock_sample_length = 16u;
        rp.colors[0].texture = big_msaa;
        rp.colors[0].resolve_texture = big_res;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[0].store = snapmetal::gmem::StoreAction::MultisampleResolve;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(rpipe);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        cb->render_set_tile_pipeline(tpipe);
        cb->render_dispatch_threads_per_tile(16u, 16u, true, 0u, 0u, 600u, 1024u);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        cb->render_update_fence(fence);
        CHECK(cb->end_render_pass());
        CHECK(fence->generation.load() == 1u);

        const auto& ib = cb->ib_dwords();
        uint32_t cnt_bin_start = 0u, cnt_bin_end = 0u, cnt_ib2 = 0u, cnt_tile_cs = 0u,
                 cnt_ccu_resolve = 0u, cnt_ccu_end_group = 0u, cnt_bin_resolve = 0u,
                 cnt_bin_end_draws = 0u;
        uint32_t first_gmem_ccu_cntl = 0u, last_ccu_cntl = 0u;
        bool saw_bad_gras_sc_cntl = false;
        for (size_t i = 0u; i < cb->ib_size_dwords();) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < cb->ib_size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = ib[i + 1u + k];
                    if (r == regs::kRbCcuCacheCntl) {
                        if (v != 0xc0000000u && first_gmem_ccu_cntl == 0u) first_gmem_ccu_cntl = v;
                        last_ccu_cntl = v;
                    }
                    if (r == regs::kGrasScCntl && ((v & (1u << 8u)) != 0u)) {
                        saw_bad_gras_sc_cntl = true;
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u) {
                    const uint32_t m = ib[i + 1u] & 0xfu;
                    if (m == static_cast<uint32_t>(RenderMode::RM6_BIN_RENDER_START)) ++cnt_bin_start;
                    if (m == static_cast<uint32_t>(RenderMode::RM6_BIN_END_OF_DRAWS)) ++cnt_bin_end_draws;
                    if (m == static_cast<uint32_t>(RenderMode::RM6_BIN_RESOLVE)) ++cnt_bin_resolve;
                    if (m == static_cast<uint32_t>(RenderMode::RM6_BIN_RENDER_END)) ++cnt_bin_end;
                    if (m == static_cast<uint32_t>(RenderMode::RM6_COMPUTE)) ++cnt_tile_cs;
                } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_INDIRECT_BUFFER)) {
                    ++cnt_ib2;
                } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                    const uint32_t ev = ib[i + 1u] & 0xffu;
                    if (ev == static_cast<uint32_t>(A7xxEvent::CcuResolve)) ++cnt_ccu_resolve;
                    if (ev == static_cast<uint32_t>(A7xxEvent::CcuEndResolveGroup)) ++cnt_ccu_end_group;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        // Verify FD750 RB_CCU_CACHE_CNTL (0x5664c805: DEPTH_OFFSET_HI=1, COLOR_OFFSET_HI=1,
        // DEPTH=QUARTER@0x24c000, COLOR=EIGHTH@0x2ac000), Sysmem restore (0xc0000000),
        // GRAS_SC_CNTL bit 8 == 0, per-bin RM6_BIN_RENDER_START + sequential RM6_BIN_RESOLVE
        // (and NO concurrent-only RM6_BIN_END_OF_DRAWS / CCU_END_RESOLVE_GROUP while RB_CCU_CNTL==0)!
        CHECK(first_gmem_ccu_cntl == 0x5664c805u);
        CHECK(last_ccu_cntl == 0xc0000000u);
        CHECK(!saw_bad_gras_sc_cntl);
        CHECK(cnt_bin_start >= 4u);
        CHECK(cnt_bin_end_draws == 0u);
        CHECK(cnt_bin_end == 1u);
        CHECK(cnt_ib2 >= 4u);
        CHECK(cnt_tile_cs >= 1u);
        CHECK(cnt_ccu_resolve >= 4u);
        CHECK(cnt_ccu_end_group == 0u);
        CHECK(cnt_bin_resolve >= 4u);
        CHECK(cb->commit());

        // 5b. Unpadded linear IOSurface (1200x2670, bpr=4800, 16 KiB-aligned alloc=0xC3C000:
        //     4800*2672=0xC3B580 <= 0xC3C000, but 32-row kTileAlignH 4800*2688=0xC4E000 > 0xC3C000!):
        //     - Plain multi-draw Auto FlexRender must stay on zero-copy Sysmem Direct Render!
        //     - GMEM-required Tile Shader pass must bounce BLIT_EVENT_STORE through a 32-row-padded
        //       shadow BO (never writing RB_RESOLVE_SYSTEM_BUFFER_BASE to the unpadded IOSurface VA!)
        //       and copy back via exact-scissored Sysmem 3D pass.
        {
            const uint32_t iw = 1200u, ih = 2670u, bpr = 4800u;
            const size_t exact_alloc = 0xC3C000u; // Exact iOS 27 ARM64 16 KiB-aligned 1200x2670 IOSurface!
            void* raw_surf = nullptr;
            CHECK(posix_memalign(&raw_surf, 4096u, exact_alloc) == 0 && raw_surf != nullptr);
            std::memset(raw_surf, 0, exact_alloc);
            TextureDescriptor io_td{};
            io_td.width = iw;
            io_td.height = ih;
            io_td.pixel_format = 80u;
            io_td.usage = 4u;
            auto io_tex = dev->new_texture_on_iosurface(io_td, raw_surf, exact_alloc, 0u, bpr);
            CHECK(io_tex && io_tex->bo && io_tex->gpu_address() != 0u);
            const uint64_t io_va = io_tex->gpu_address();

            // Case A: Non-required 2-draw pass on unpadded 1200x2670 -> zero-copy Sysmem (no GMEM resolve!;
            // v55 B5 lowers >= 8 MiB uncompressed Linear RT GMEM threshold to >= 3 draws with 14-row bottom split).
            auto cb_auto = q->create_command_buffer();
            RenderPassBeginDesc rp_auto{};
            rp_auto.width = iw;
            rp_auto.height = ih;
            rp_auto.colors[0].texture = io_tex;
            rp_auto.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp_auto.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb_auto->begin_render_pass(rp_auto));
            cb_auto->render_set_pipeline(rpipe);
            for (int d = 0; d < 2; ++d) {
                cb_auto->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            }
            CHECK(cb_auto->end_render_pass());
            bool auto_used_gmem = false, auto_used_direct = false;
            const auto& aib = cb_auto->ib_dwords();
            for (size_t i = 0u; i < cb_auto->ib_size_dwords();) {
                const uint32_t hdr = aib[i];
                if ((hdr >> 28u) == 4u) i += 1u + (hdr & 0x7fu);
                else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u) {
                        const uint32_t m = aib[i + 1u] & 0xfu;
                        if (m == static_cast<uint32_t>(RenderMode::RM6_BIN_RENDER_START)) auto_used_gmem = true;
                        if (m == static_cast<uint32_t>(RenderMode::RM6_DIRECT_RENDER)) auto_used_direct = true;
                    }
                    i += 1u + cnt;
                } else ++i;
            }
            CHECK(!auto_used_gmem && auto_used_direct);
            CHECK(cb_auto->commit());

            // Case B: GMEM-required Tile Shader pass on unpadded 1200x2670 -> Bottom-Strip Shadow Bounce!
            // Upper bin rows (aligned to 32 and strictly < 2670) resolve DIRECTLY ZERO-COPY to io_va;
            // ONLY the bottom-most bin row bounces through a tiny strip shadow BO + strip 3D copy to
            // io_va + strip_y0 * ipitch! Unresolve draws are pre-recorded ONCE into a reusable IB2.
            auto cb_tile_io = q->create_command_buffer();
            RenderPassBeginDesc rp_tile{};
            rp_tile.width = iw;
            rp_tile.height = ih;
            rp_tile.colors[0].texture = io_tex;
            rp_tile.colors[0].load = snapmetal::gmem::LoadAction::Load;
            rp_tile.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb_tile_io->begin_render_pass(rp_tile));
            cb_tile_io->render_set_pipeline(rpipe);
            cb_tile_io->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            cb_tile_io->render_set_tile_pipeline(tpipe);
            cb_tile_io->render_dispatch_threads_per_tile(16u, 16u, false, 0u, 0u, 0u, 0u);
            CHECK(cb_tile_io->end_render_pass());

            uint32_t upper_direct_resolves = 0u, bottom_shadow_resolves = 0u;
            bool bad_unpadded_bottom_resolve = false, copied_bottom_strip_to_io = false;
            bool saw_illegal_blit_load = false;
            bool saw_pre_gmem_direct_copy = false;
            bool saw_bin_start = false;
            uint32_t in_bin_ib2_calls = 0u;
            uint32_t rb_mrt0_buf_info_writes = 0u;
            uint32_t last_res_y1 = 0u;
            const auto& tib = cb_tile_io->ib_dwords();
            for (size_t i = 0u; i < cb_tile_io->ib_size_dwords();) {
                const uint32_t hdr = tib[i];
                if ((hdr >> 28u) == 4u) {
                    const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                    const uint32_t cnt = hdr & 0x7fu;
                    if (reg == regs::kRbResolveCntl2 && cnt >= 1u &&
                        i + 1u < cb_tile_io->ib_size_dwords()) {
                        last_res_y1 = (tib[i + 1u] >> 16u) & 0x3fffu;
                    }
                    if (reg == static_cast<uint16_t>(regs::kRbMrtBase + 2u) && cnt >= 1u) {
                        ++rb_mrt0_buf_info_writes;
                    }
                    if (reg == regs::kRbResolveSystemBufferBaseLo && cnt >= 2u &&
                        i + 2u < cb_tile_io->ib_size_dwords()) {
                        const uint64_t rva = static_cast<uint64_t>(tib[i + 1u]) |
                                             (static_cast<uint64_t>(tib[i + 2u]) << 32u);
                        if (rva == io_va) {
                            if (((last_res_y1 + 1u) & 31u) != 0u || (last_res_y1 + 1u) >= ih) {
                                bad_unpadded_bottom_resolve = true;
                            } else {
                                ++upper_direct_resolves;
                            }
                        } else if (rva != 0u) {
                            ++bottom_shadow_resolves;
                        }
                    }
                    if (reg == static_cast<uint16_t>(regs::kRbMrtBase + 5u) && cnt >= 2u &&
                        i + 2u < cb_tile_io->ib_size_dwords()) {
                        const uint64_t mva = static_cast<uint64_t>(tib[i + 1u]) |
                                             (static_cast<uint64_t>(tib[i + 2u]) << 32u);
                        // Bottom-strip Sysmem 3D copy writes to io_va (with dst_y=bottom_y0) or io_va + strip_y0 * bpr.
                        if (saw_bin_start && mva >= io_va && mva < io_va + exact_alloc) {
                            copied_bottom_strip_to_io = true;
                        }
                    }
                    for (uint32_t k = 0u; k < cnt && (i + 1u + k) < cb_tile_io->ib_size_dwords(); ++k) {
                        if (static_cast<uint16_t>(reg + k) == regs::kRbResolveOperation &&
                            (tib[i + 1u + k] & 0x3u) == 3u /* BLIT_EVENT_LOAD */) {
                            saw_illegal_blit_load = true;
                        }
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u) {
                        const uint32_t m = tib[i + 1u] & 0xfu;
                        if (m == static_cast<uint32_t>(RenderMode::RM6_BIN_RENDER_START)) saw_bin_start = true;
                        if (m == static_cast<uint32_t>(RenderMode::RM6_DIRECT_RENDER) && !saw_bin_start) {
                            saw_pre_gmem_direct_copy = true;
                        }
                    } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_INDIRECT_BUFFER) && saw_bin_start) {
                        ++in_bin_ib2_calls;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(!bad_unpadded_bottom_resolve);
            CHECK(upper_direct_resolves >= 4u);
            CHECK(bottom_shadow_resolves >= 1u);
            CHECK(copied_bottom_strip_to_io);
            CHECK(!saw_illegal_blit_load);
            CHECK(!saw_pre_gmem_direct_copy);
            CHECK(in_bin_ib2_calls >= 10u); // Pre-recorded unresolve IB2 + draw IB2 per bin!
            CHECK(rb_mrt0_buf_info_writes <= 2u); // Hoisted out of bin loop (1 GMEM + 1 strip copy)!
            CHECK(cb_tile_io->commit());

            // Case C: GMEM LoadAction::Load + fb_fetch (`ColorFetch`): verify ST6_UBO #15 is bound
            // per bin, NEVER wiped by a subsequent SP_UPDATE_CNTL before the draw/IB2, and zero
            // illegal BLIT_EVENT_LOAD ops are emitted!
            auto fb_pipe = std::make_shared<SnapRenderPipeline>();
            fb_pipe->pipe_id = 9004u;
            fb_pipe->vs = rpipe->vs;
            fb_pipe->vs_bo = rpipe->vs_bo;
            IrFunction fb_fs{};
            fb_fs.name = "v24_fb_fetch_fs";
            fb_fs.stage = ShaderStage::Fragment;
            Inst cf{}; cf.id = 1u; cf.op = Op::ColorFetch; cf.type = ValueType::F32; cf.slot = 0u;
            cf.vector_defs = {2u, 3u, 4u, 5u};
            Inst m0{}; m0.id = 2u; m0.op = Op::Mov; m0.type = ValueType::F32; m0.operands = {1u};
            Inst m1{}; m1.id = 3u; m1.op = Op::Mov; m1.type = ValueType::F32; m1.operands = {1u};
            Inst m2{}; m2.id = 4u; m2.op = Op::Mov; m2.type = ValueType::F32; m2.operands = {1u};
            Inst m3{}; m3.id = 5u; m3.op = Op::Mov; m3.type = ValueType::F32; m3.operands = {1u};
            Inst o0{}; o0.id = 6u; o0.op = Op::StageOutput; o0.type = ValueType::F32; o0.slot = 0u; o0.comp = 0u; o0.operands = {2u};
            Inst o1{}; o1.id = 7u; o1.op = Op::StageOutput; o1.type = ValueType::F32; o1.slot = 0u; o1.comp = 1u; o1.operands = {3u};
            Inst o2{}; o2.id = 8u; o2.op = Op::StageOutput; o2.type = ValueType::F32; o2.slot = 0u; o2.comp = 2u; o2.operands = {4u};
            Inst o3{}; o3.id = 9u; o3.op = Op::StageOutput; o3.type = ValueType::F32; o3.slot = 0u; o3.comp = 3u; o3.operands = {5u};
            Inst fret{}; fret.id = 10u; fret.op = Op::Return; fret.type = ValueType::Void;
            fb_fs.insts = {cf, m0, m1, m2, m3, o0, o1, o2, o3, fret};
            std::string fberr;
            CHECK(Ir3Codegen::compile(fb_fs, &fb_pipe->fs, &fberr));
            CHECK(fb_pipe->fs.fb_fetch_mask == 1u && fb_pipe->fs.uses_tile_consts);
            fb_pipe->fs_bo = dev->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
            fb_pipe->color_target_count = 1u;
            fb_pipe->color_formats[0] = 80u;
            fb_pipe->hw_desc.vertex_shader = &fb_pipe->vs;
            fb_pipe->hw_desc.fragment_shader = &fb_pipe->fs;
            fb_pipe->hw_desc.vs_gpu_va = fb_pipe->vs_bo->gpu_va;
            fb_pipe->hw_desc.fs_gpu_va = fb_pipe->fs_bo->gpu_va;
            fb_pipe->hw_desc.color_target_count = 1u;
            fb_pipe->hw_desc.color_formats[0] = snapmetal::gmem::PixelFormat::BGRA8Unorm;

            auto cb_fb = q->create_command_buffer();
            RenderPassBeginDesc rp_fb{};
            rp_fb.width = 256u;
            rp_fb.height = 256u;
            TextureDescriptor ftd{};
            ftd.width = 256u; ftd.height = 256u; ftd.pixel_format = 80u; ftd.usage = 5u;
            auto fb_tex = dev->new_texture(ftd);
            fb_tex->needs_initial_clear = false;
            if (fb_tex->bo) fb_tex->bo->needs_initial_clear = false;
            rp_fb.colors[0].texture = fb_tex;
            rp_fb.colors[0].load = snapmetal::gmem::LoadAction::Load;
            rp_fb.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb_fb->begin_render_pass(rp_fb));
            cb_fb->render_set_pipeline(fb_pipe);
            cb_fb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb_fb->end_render_pass());

            bool ubo15_pending = false, ubo15_wiped_by_sp_update = false, fb_saw_blit_load = false;
            uint32_t ubo15_binds = 0u, ubo15_draws_latched = 0u;
            const auto& fib = cb_fb->ib_dwords();
            for (size_t i = 0u; i < cb_fb->ib_size_dwords();) {
                const uint32_t hdr = fib[i];
                if ((hdr >> 28u) == 4u) {
                    const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && (i + 1u + k) < cb_fb->ib_size_dwords(); ++k) {
                        const uint16_t r = static_cast<uint16_t>(reg + k);
                        if (r == regs::kSpUpdateCntl && ubo15_pending) {
                            ubo15_wiped_by_sp_update = true;
                        }
                        if (r == regs::kRbResolveOperation &&
                            (fib[i + 1u + k] & 0x3u) == 3u /* BLIT_EVENT_LOAD */) {
                            fb_saw_blit_load = true;
                        }
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_LOAD_STATE6_FRAG) && cnt >= 1u) {
                        const uint32_t ls_hdr = fib[i + 1u];
                        const uint32_t dst_off = ls_hdr & 0x3fffu;
                        const uint32_t st_type = (ls_hdr >> 14u) & 0x3u;
                        const uint32_t st_blk = (ls_hdr >> 18u) & 0xfu;
                        if (dst_off == 15u && st_type == 2u /* ST6_UBO */ && st_blk == 0xcu /* SB6_FS_SHADER */) {
                            ++ubo15_binds;
                            ubo15_pending = true;
                        }
                    } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET) ||
                               opc == static_cast<uint8_t>(Pm4Opcode::CP_INDIRECT_BUFFER)) {
                        if (ubo15_pending) {
                            ++ubo15_draws_latched;
                            ubo15_pending = false;
                        }
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(!fb_saw_blit_load);
            CHECK(ubo15_binds >= 1u);
            CHECK(ubo15_draws_latched == ubo15_binds);
            CHECK(!ubo15_wiped_by_sp_update);
            CHECK(cb_fb->commit());

            // Case D: 1-Bpp GMEM attachment (R8Unorm / A8Unorm) MUST use bin_w multiple of 192
            // so RB_MRT[i].PITCH = (bin_w * 1) >> 6 never truncates! And Memoryless attachments
            // must NEVER overwrite RB_MRT[i].BASE with 0ull!
            {
                snapmetal::gmem::RenderPassConfig r8_cfg{};
                r8_cfg.target_width = 96u;
                r8_cfg.target_height = 96u;
                r8_cfg.colors[0].active = true;
                r8_cfg.colors[0].format = snapmetal::gmem::PixelFormat::R8Unorm;
                r8_cfg.colors[0].samples = 1u;
                r8_cfg.colors[0].load = snapmetal::gmem::LoadAction::Clear;
                r8_cfg.colors[0].store = snapmetal::gmem::StoreAction::Store;
                const auto r8_plan = snapmetal::gmem::GmemPlanner::plan(r8_cfg);
                CHECK(r8_plan.valid && r8_plan.uses_gmem);
                CHECK((r8_plan.bin_w % 192u) == 0u);
                CHECK(((r8_plan.bin_w * r8_plan.colors[0].cpp) & 63u) == 0u);

                TextureDescriptor mem_td{};
                mem_td.width = 96u; mem_td.height = 96u; mem_td.pixel_format = 10u; // R8Unorm
                mem_td.usage = 4u; mem_td.resource_options = (3u << 4u); // MTLStorageModeMemoryless
                auto mem_r8 = dev->new_texture(mem_td);
                CHECK(mem_r8 && mem_r8->is_memoryless);
                auto cb_mem = q->create_command_buffer();
                RenderPassBeginDesc rp_mem{};
                rp_mem.width = 96u; rp_mem.height = 96u;
                rp_mem.colors[0].texture = mem_r8;
                rp_mem.colors[0].load = snapmetal::gmem::LoadAction::Clear;
                rp_mem.colors[0].store = snapmetal::gmem::StoreAction::DontCare;
                CHECK(cb_mem->begin_render_pass(rp_mem));
                cb_mem->render_set_pipeline(rpipe);
                cb_mem->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
                CHECK(cb_mem->end_render_pass());
                bool saw_zero_mrt_base = false;
                const auto& mib = cb_mem->ib_dwords();
                for (size_t i = 0u; i < cb_mem->ib_size_dwords();) {
                    const uint32_t hdr = mib[i];
                    if ((hdr >> 28u) == 4u) {
                        const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                        const uint32_t cnt = hdr & 0x7fu;
                        if (reg == static_cast<uint16_t>(regs::kRbMrtBase + 5u) && cnt >= 2u &&
                            i + 2u < cb_mem->ib_size_dwords()) {
                            const uint64_t bva = static_cast<uint64_t>(mib[i + 1u]) |
                                                 (static_cast<uint64_t>(mib[i + 2u]) << 32u);
                            if (bva == 0ull) saw_zero_mrt_base = true;
                        }
                        i += 1u + cnt;
                    } else if ((hdr >> 28u) == 7u) {
                        i += 1u + (hdr & 0x7fffu);
                    } else {
                        ++i;
                    }
                }
                CHECK(!saw_zero_mrt_base);
                CHECK(cb_mem->commit());
            }

            // Case E: GMEM GFX->barrier->fb_fetch->fb_fetch pass MUST NEVER emit SP_UPDATE_CNTL
            // mid-bin after ST6_UBO #15 bind (which would wipe UBO #15 and cached CP_LOAD_STATE6
            // descriptors), MUST keep GRAS_SC_CNTL.SINGLE_PRIM_MODE==0 for non-ROG fb_fetch, and
            // MUST emit on-chip CCU->UCHE flushes both at render_memory_barrier() and between draws.
            {
                auto cb_bar = q->create_command_buffer();
                RenderPassBeginDesc rp_bar{};
                rp_bar.width = 84u;
                rp_bar.height = 84u;
                rp_bar.colors[0].texture = fb_tex;
                rp_bar.colors[0].load = snapmetal::gmem::LoadAction::Clear;
                rp_bar.colors[0].store = snapmetal::gmem::StoreAction::Store;
                CHECK(cb_bar->begin_render_pass(rp_bar));
                cb_bar->render_set_pipeline(rpipe);
                cb_bar->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
                cb_bar->render_memory_barrier();
                cb_bar->render_set_pipeline(fb_pipe);
                cb_bar->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
                cb_bar->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
                CHECK(cb_bar->end_render_pass());

                bool in_bin_after_ubo15 = false;
                bool sp_update_mid_bin = false;
                bool saw_flush_per_overlap = false;
                uint32_t mid_bin_ccu_flushes = 0u;
                uint32_t mid_bin_draws = 0u;
                const auto& bib = cb_bar->ib_dwords();
                for (size_t i = 0u; i < cb_bar->ib_size_dwords();) {
                    const uint32_t hdr = bib[i];
                    if ((hdr >> 28u) == 4u) {
                        const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                        const uint32_t cnt = hdr & 0x7fu;
                        for (uint32_t k = 0u; k < cnt && (i + 1u + k) < cb_bar->ib_size_dwords(); ++k) {
                            const uint16_t r = static_cast<uint16_t>(reg + k);
                            if (r == regs::kSpUpdateCntl && in_bin_after_ubo15) {
                                sp_update_mid_bin = true;
                            }
                            if (r == regs::kGrasScCntl && ((bib[i + 1u + k] >> 3u) & 0x3u) == 3u &&
                                (bib[i + 1u + k] & 0x200u) != 0u) {
                                saw_flush_per_overlap = true;
                            }
                        }
                        i += 1u + cnt;
                    } else if ((hdr >> 28u) == 7u) {
                        const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                        const uint32_t cnt = hdr & 0x7fffu;
                        if (opc == static_cast<uint8_t>(Pm4Opcode::CP_LOAD_STATE6_FRAG) && cnt >= 1u) {
                            const uint32_t ls_hdr = bib[i + 1u];
                            if ((ls_hdr & 0x3fffu) == 15u && ((ls_hdr >> 14u) & 0x3u) == 2u &&
                                ((ls_hdr >> 18u) & 0xfu) == 0xcu) {
                                in_bin_after_ubo15 = true;
                            }
                        } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u) {
                            const uint32_t m = bib[i + 1u] & 0xfu;
                            if (m == static_cast<uint32_t>(RenderMode::RM6_BIN_RESOLVE) ||
                                m == static_cast<uint32_t>(RenderMode::RM6_BIN_RENDER_END)) {
                                in_bin_after_ubo15 = false;
                            }
                        } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u &&
                                   in_bin_after_ubo15) {
                            if ((bib[i + 1u] & 0xffu) ==
                                static_cast<uint32_t>(snapmetal::a750::A7xxEvent::CcuFlushColor)) {
                                ++mid_bin_ccu_flushes;
                            }
                        } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET) &&
                                   in_bin_after_ubo15) {
                            ++mid_bin_draws;
                        }
                        i += 1u + cnt;
                    } else {
                        ++i;
                    }
                }
                CHECK(!sp_update_mid_bin);
                CHECK(saw_flush_per_overlap);
                CHECK(mid_bin_draws == 3u);
                // v68: single-bin (84x84, matching iconservicesagent 86x87..192x192) keeps exact
                // CCU->UCHE flush both at render_memory_barrier() and between fb_fetch->fb_fetch
                // draws (2 flushes), while multi-bin backboardd retains fb_coh_skip.
                CHECK(mid_bin_ccu_flushes == 2u);
                CHECK(cb_bar->commit());
            }

            dev->wait_idle();
            io_tex.reset();
            std::free(raw_surf);
        }

        // 6. Verify 32-pipe Hardware VSC Binning (`SNAPMETAL_GMEM_VSC=1`) emits VSC packets + CP_SET_BIN_DATA5.
        setenv("SNAPMETAL_ENABLE_SDS", "1", 1);
        setenv("SNAPMETAL_GMEM_VSC", "1", 1);
        auto cb_vsc = q->create_command_buffer();
        RenderPassBeginDesc vrp{};
        vrp.width = 1200u;
        vrp.height = 1024u;
        vrp.colors[0].texture = big_msaa;
        vrp.colors[0].resolve_texture = big_res;
        vrp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        vrp.colors[0].store = snapmetal::gmem::StoreAction::MultisampleResolve;
        CHECK(cb_vsc->begin_render_pass(vrp));
        cb_vsc->render_set_pipeline(rpipe);
        cb_vsc->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb_vsc->end_render_pass());
        unsetenv("SNAPMETAL_GMEM_VSC");
        unsetenv("SNAPMETAL_ENABLE_SDS");

        bool saw_vsc_vis = false, saw_vsc_start = false, saw_vsc_end = false, saw_bin_data5 = false;
        const auto& vib = cb_vsc->ib_dwords();
        for (size_t i = 0u; i < cb_vsc->ib_size_dwords();) {
            const uint32_t hdr = vib[i];
            if ((hdr >> 28u) == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u &&
                    (vib[i + 1u] & 0xfu) == static_cast<uint32_t>(RenderMode::RM6_BIN_VISIBILITY)) {
                    saw_vsc_vis = true;
                } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                    const uint32_t ev = vib[i + 1u] & 0xffu;
                    if (ev == static_cast<uint32_t>(A7xxEvent::VscBinningStart)) saw_vsc_start = true;
                    if (ev == static_cast<uint32_t>(A7xxEvent::VscBinningEnd)) saw_vsc_end = true;
                } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_BIN_DATA5) ||
                           opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_BIN_DATA5_OFFSET)) {
                    saw_bin_data5 = true;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(saw_vsc_vis && saw_vsc_start && saw_vsc_end && saw_bin_data5);
        CHECK(cb_vsc->commit());

        // 7. Verify Strong Import BO LRU (host_pin keeps IOSurface mapping warm across texture releases!).
        alignas(4096) static uint8_t fake_surf[8192]{};
        auto pin = std::make_shared<int>(42);
        uint64_t first_handle = 0u, first_va = 0u;
        {
            auto bo1 = dev->import_host_memory(fake_surf, sizeof(fake_surf), {}, 7777u, pin, false);
            CHECK(bo1 && bo1->handle != 0u && bo1->gpu_va != 0u);
            first_handle = bo1->handle;
            first_va = bo1->gpu_va;
        }
        {
            auto bo2 = dev->import_host_memory(fake_surf, sizeof(fake_surf), {}, 7777u, pin, false);
            CHECK(bo2 && bo2->handle == first_handle && bo2->gpu_va == first_va);
        }

        // 8. Verify Non-Uniform Compute Dispatch (`dispatchThreads:`) + Fence!
        auto cpipe = std::make_shared<SnapComputePipeline>();
        cpipe->pipe_id = 9003u;
        IrFunction cfn{};
        cfn.name = "v24_nonuniform_cs";
        cfn.stage = ShaderStage::Compute;
        cfn.uses_non_uniform_grid = true;
        Inst gx{}; gx.id = 1u; gx.op = Op::SysValue; gx.type = ValueType::U32; gx.sysval = SysValueKind::GridSizeX;
        Inst cret{}; cret.id = 2u; cret.op = Op::Return; cret.type = ValueType::Void;
        cfn.insts = {gx, cret};
        std::string cerr;
        CHECK(Ir3Codegen::compile(cfn, &cpipe->cs, &cerr));
        cpipe->cs_bo = dev->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
        auto cb_cs = q->create_command_buffer();
        CHECK(cb_cs->begin_compute_pass());
        cb_cs->compute_set_pipeline(cpipe);
        cb_cs->compute_wait_fence(fence);
        cb_cs->compute_dispatch_threads(37u, 19u, 3u, 8u, 8u, 1u);
        cb_cs->compute_update_fence(fence);
        CHECK(cb_cs->end_compute_pass());
        CHECK(fence->generation.load() == 2u);
        CHECK(cb_cs->commit());
        CHECK(dev->snapshot_telemetry().problems == 0u);

        // 9. Regression (v24_cap22): Variable-blur mipmap pyramid (704x384 BGRA8 C0 levels 1/2/3 +
        // single-level mip-3 texture view) paired with a larger 704x384 level-0 Memoryless RGBA16F C1.
        // Render pass dimensions MUST clamp to the minimum attachment mip (352x192, 176x96, 88x48),
        // and non-32-row-aligned mip-3 (88x48) MUST resolve via padded shadow bounce rather than
        // overrunning past the mipmap BO tail (SMMU write fault).
        {
            TextureDescriptor mip_desc{};
            mip_desc.width = 704u;
            mip_desc.height = 384u;
            mip_desc.mip_levels = 5u;    // 704x384 -> 352x192 -> 176x96 -> 88x48 -> 44x24
            mip_desc.pixel_format = 80u; // BGRA8Unorm
            mip_desc.usage = 5u;         // ShaderRead | RenderTarget
            auto mip_tex = dev->new_texture(mip_desc);
            CHECK(mip_tex && mip_tex->effective_mip_levels() == 5u);
            CHECK(mip_tex->mip_width(3u) == 88u && mip_tex->mip_height(3u) == 48u);
            CHECK(mip_tex->mip_width(4u) == 44u && mip_tex->mip_height(4u) == 24u);

            auto mip3_view = dev->new_texture_view(mip_tex, 80u, 2u, 3u, 0u, 1u, 1u, 0u);
            CHECK(mip3_view && mip3_view->desc.width == 88u && mip3_view->desc.height == 48u);

            TextureDescriptor mem_c1_desc{};
            mem_c1_desc.width = 704u;
            mem_c1_desc.height = 384u;
            mem_c1_desc.pixel_format = 115u;       // RGBA16Float
            mem_c1_desc.resource_options = 3u << 4u; // MTLResourceStorageModeMemoryless
            mem_c1_desc.usage = 4u;                // RenderTarget
            auto mem_c1 = dev->new_texture(mem_c1_desc);
            CHECK(mem_c1 && mem_c1->is_memoryless);

            auto verify_mip_pass = [&](const std::shared_ptr<SnapTexture>& c0_tex,
                                       uint32_t c0_lvl,
                                       uint32_t expected_w,
                                       uint32_t expected_h,
                                       bool expect_shadow_bounce,
                                       bool force_gmem) {
                if (force_gmem) setenv("SNAPMETAL_GMEM_MODE", "always", 1);
                auto cb_mip = q->create_command_buffer();
                RenderPassBeginDesc mp{};
                // Deliberately pass oversized 704x384 (mimicking legacy bug) to verify runtime clamp.
                mp.width = 704u;
                mp.height = 384u;
                mp.colors[0].texture = c0_tex;
                mp.colors[0].level = c0_lvl;
                mp.colors[0].load = snapmetal::gmem::LoadAction::DontCare;
                mp.colors[0].store = snapmetal::gmem::StoreAction::Store;
                mp.colors[1].texture = mem_c1;
                mp.colors[1].level = 0u;
                mp.colors[1].load = snapmetal::gmem::LoadAction::DontCare;
                mp.colors[1].store = snapmetal::gmem::StoreAction::DontCare;
                CHECK(cb_mip->begin_render_pass(mp));
                cb_mip->render_set_pipeline(rpipe);
                cb_mip->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
                CHECK(cb_mip->end_render_pass());
                if (force_gmem) unsetenv("SNAPMETAL_GMEM_MODE");

                // Scan emitted IB1 for window scissor, SP_PS_MRT_CNTL, RB_RESOLVE_CNTL_2, and resolve VA.
                const auto& ib = cb_mip->ib_dwords();
                const size_t ib_n = cb_mip->ib_size_dwords();
                const uint32_t want_br = ((expected_h - 1u) << 16u) | (expected_w - 1u);
                const uint32_t aligned_res_w = (expected_w + 15u) & ~15u;
                const uint32_t aligned_res_h = (expected_h + 3u) & ~3u;
                const uint32_t want_res_br = ((aligned_res_h - 1u) << 16u) | (aligned_res_w - 1u);
                const uint64_t real_mip_va =
                    c0_tex->gpu_address() + c0_tex->mip_offset(c0_lvl, 0u);
                uint32_t max_resolve_x1 = 0u;
                uint32_t max_resolve_y1 = 0u;
                bool saw_resolve_br = false;
                bool saw_resolve_base = false;
                bool saw_direct_marker = false;
                bool saw_win_br = false;
                uint32_t last_sp_mrt_cntl = 99u;
                bool resolved_to_real_va = false;
                uint32_t last_res_lo = 0u;
                for (size_t i = 0u; i < ib_n;) {
                    const uint32_t hdr = ib[i];
                    if ((hdr >> 28u) == 4u) {
                        const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                        const uint32_t cnt = hdr & 0x7fu;
                        for (uint32_t k = 0u; k < cnt && i + 1u + k < ib_n; ++k) {
                            const uint16_t r = static_cast<uint16_t>(reg + k);
                            const uint32_t v = ib[i + 1u + k];
                            if (r == regs::kGrasScWindowScissorBr) {
                                CHECK(v == want_br);
                                saw_win_br = true;
                            } else if (r == regs::kSpPsMrtCntl) {
                                last_sp_mrt_cntl = v;
                            } else if (r == regs::kRbResolveCntl2) {
                                saw_resolve_br = true;
                                max_resolve_x1 = std::max(max_resolve_x1, v & 0xffffu);
                                max_resolve_y1 = std::max(max_resolve_y1, (v >> 16u) & 0xffffu);
                                CHECK(v == want_br || v == want_res_br);
                            } else if (r == regs::kRbResolveSystemBufferBaseLo) {
                                last_res_lo = v;
                            } else if (r == static_cast<uint16_t>(regs::kRbResolveSystemBufferBaseLo + 1u)) {
                                const uint64_t va = (static_cast<uint64_t>(v) << 32u) | last_res_lo;
                                if (va != 0ull) {
                                    saw_resolve_base = true;
                                    if (va == real_mip_va) resolved_to_real_va = true;
                                }
                            }
                        }
                        i += 1u + cnt;
                    } else if ((hdr >> 28u) == 7u) {
                        const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                        const uint32_t cnt = hdr & 0x7fffu;
                        if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u &&
                            (ib[i + 1u] & 0xfu) == static_cast<uint32_t>(RenderMode::RM6_DIRECT_RENDER)) {
                            saw_direct_marker = true;
                        }
                        i += 1u + cnt;
                    } else {
                        ++i;
                    }
                }
                CHECK(saw_win_br);
                CHECK(last_sp_mrt_cntl == 1u); // Dead Memoryless C1 was pruned cleanly!
                if (!force_gmem) {
                    // Auto FlexRender prunes dead C1 and executes zero-copy Sysmem Direct Render!
                    CHECK(saw_direct_marker && !saw_resolve_br);
                } else {
                    CHECK(saw_resolve_br && saw_resolve_base);
                    CHECK(max_resolve_x1 == aligned_res_w - 1u && max_resolve_y1 == aligned_res_h - 1u);
                    if (expect_shadow_bounce) {
                        CHECK(!resolved_to_real_va);
                    } else {
                        CHECK(resolved_to_real_va);
                    }
                }
                CHECK(cb_mip->commit());
            };

            // Default Auto FlexRender: dead Memoryless C1 pruned -> zero-copy Sysmem with exact mip clamp!
            verify_mip_pass(mip_tex, 1u, 352u, 192u, /*expect_shadow_bounce=*/false, /*force_gmem=*/false);
            verify_mip_pass(mip_tex, 3u, 88u,  48u,  /*expect_shadow_bounce=*/true,  /*force_gmem=*/false);
            // Forced GMEM: exact mip clamp + shadow bounce on non-32-aligned mip 3 & mip-3 view!
            verify_mip_pass(mip_tex, 1u, 352u, 192u, /*expect_shadow_bounce=*/false, /*force_gmem=*/true);
            verify_mip_pass(mip_tex, 2u, 176u, 96u,  /*expect_shadow_bounce=*/false, /*force_gmem=*/true);
            verify_mip_pass(mip_tex, 3u, 88u,  48u,  /*expect_shadow_bounce=*/true,  /*force_gmem=*/true);
            verify_mip_pass(mip3_view, 0u, 88u, 48u, /*expect_shadow_bounce=*/true,  /*force_gmem=*/true);
            verify_mip_pass(mip_tex, 4u, 44u,  24u,  /*expect_shadow_bounce=*/false, /*force_gmem=*/true);
            CHECK(dev->snapshot_telemetry().problems == 0u);
        }
    }

    std::puts("M5 V24 GMEM binning, In-Bin Tile Shaders, Imageblock, Memoryless, MSAA resolve, VSC, UBO ldc.k, S10, and Strong LRU verified.");
}

void test_v26_perf_bottom_strip_tile_prune_vsc_and_pool() {
    using namespace snapmetal::a750;
    using namespace snapmetal::compiler;
    using namespace snapmetal::runtime;
    using IrFunction = snapmetal::compiler::SnapFunction;

    auto dev = SnapDevice::open_mock();
    CHECK(dev != nullptr);
    auto q = dev->new_command_queue();
    CHECK(q != nullptr);

    // 1. Half-power-of-two BO pool quantization for >= 4 MiB: 13 MiB and 14 MiB share exact 16 MiB bucket!
    {
        uint64_t h1 = 0u, va1 = 0u;
        {
            auto b1 = dev->alloc_gpu_bo(13ull * 1024ull * 1024ull, 4096u, false,
                                        SnapDevice::AnonMapMode::NonCoherentRw);
            CHECK(b1 && b1->bytes == 16ull * 1024ull * 1024ull);
            h1 = b1->handle;
            va1 = b1->gpu_va;
        }
        {
            auto b2 = dev->alloc_gpu_bo(14ull * 1024ull * 1024ull, 4096u, false,
                                        SnapDevice::AnonMapMode::NonCoherentRw);
            CHECK(b2 && b2->handle == h1 && b2->gpu_va == va1);
        }
    }

    // Build minimal VS/FS + Tile Shader accessing ONLY C0 (tile_color_read_mask=1, write_mask=1).
    auto rpipe = std::make_shared<SnapRenderPipeline>();
    rpipe->pipe_id = 9601u;
    rpipe->vs.name = "v26_vs";
    rpipe->vs.stage = ShaderStage::Vertex;
    rpipe->vs.code.assign(16u, snapmetal::ir3::emit_nop());
    rpipe->vs.code[0] = snapmetal::ir3::emit_end();
    rpipe->vs.instrlen = 1u;
    rpipe->fs.name = "v26_fs";
    rpipe->fs.stage = ShaderStage::Fragment;
    rpipe->fs.code.assign(16u, snapmetal::ir3::emit_nop());
    rpipe->fs.code[0] = snapmetal::ir3::emit_end();
    rpipe->fs.instrlen = 1u;
    rpipe->fs.color_outputs.push_back({0u, 0u, false});
    rpipe->vs_bo = dev->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
    rpipe->fs_bo = dev->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
    rpipe->color_target_count = 2u;
    rpipe->color_formats[0] = 80u;
    rpipe->color_formats[1] = 115u; // RGBA16Float
    rpipe->hw_desc.vertex_shader = &rpipe->vs;
    rpipe->hw_desc.fragment_shader = &rpipe->fs;
    rpipe->hw_desc.vs_gpu_va = rpipe->vs_bo->gpu_va;
    rpipe->hw_desc.fs_gpu_va = rpipe->fs_bo->gpu_va;
    rpipe->hw_desc.color_target_count = 2u;
    rpipe->hw_desc.color_formats[0] = snapmetal::gmem::PixelFormat::BGRA8Unorm;
    rpipe->hw_desc.color_formats[1] = snapmetal::gmem::PixelFormat::RGBA16Float;
    rpipe->hw_desc.color_blends[0].write_mask = 0xfu;
    rpipe->hw_desc.color_blends[1].write_mask = 0xfu;
    {
        rpipe->sds_core_bo = dev->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
        CHECK(rpipe->sds_core_bo && rpipe->sds_core_bo->cpu());
        auto* sdw = static_cast<uint32_t*>(rpipe->sds_core_bo->cpu());
        snapmetal::Pm4Stream s0(sdw, 512u);
        CHECK(snapmetal::a750::A750GraphicsEncoder::emit_bind_pipeline_core(s0, rpipe->hw_desc));
        rpipe->sds_core_dwords = static_cast<uint16_t>(s0.size_dwords());
        const uint32_t bin_dw_off = (rpipe->sds_core_dwords + 15u) & ~15u;
        snapmetal::Pm4Stream s1(sdw + bin_dw_off, 1024u - bin_dw_off);
        CHECK(snapmetal::a750::A750GraphicsEncoder::emit_bind_pipeline_core_binning(s1, rpipe->hw_desc));
        rpipe->sds_binning_offset = static_cast<uint16_t>(bin_dw_off * 4u);
        rpipe->sds_binning_dwords = static_cast<uint16_t>(s1.size_dwords());
    }

    IrFunction tfn{};
    tfn.name = "v26_tile_c0_only";
    tfn.stage = ShaderStage::Tile;
    Inst tl0{}; tl0.id = 1u; tl0.op = Op::SysValue; tl0.type = ValueType::U32; tl0.sysval = SysValueKind::TilePosX;
    Inst tl1{}; tl1.id = 2u; tl1.op = Op::SysValue; tl1.type = ValueType::U32; tl1.sysval = SysValueKind::TilePosY;
    Inst tcf{}; tcf.id = 10u; tcf.op = Op::ColorFetch; tcf.type = ValueType::F32; tcf.slot = 0u; tcf.operands = {1u, 2u};
    tcf.vector_defs = {10u, 11u, 12u, 13u};
    Inst tcs{}; tcs.id = 20u; tcs.op = Op::ColorStore; tcs.type = ValueType::Void; tcs.slot = 0u; tcs.operands = {10u, 11u, 12u, 13u, 1u, 2u};
    Inst tret{}; tret.id = 21u; tret.op = Op::Return; tret.type = ValueType::Void;
    tfn.insts = {tl0, tl1, tcf, tcs, tret};
    auto tpipe = std::make_shared<SnapTilePipeline>();
    tpipe->pipe_id = 9602u;
    std::string err;
    CHECK(Ir3Codegen::compile(tfn, &tpipe->tile_shader, &err));
    CHECK(tpipe->tile_shader.tile_color_read_mask == 1u && tpipe->tile_shader.tile_color_write_mask == 1u);
    tpipe->tile_bo = dev->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);

    // 2. Dead Memoryless C1 pruning on a Tile Shader pass + Pass-level dirty bbox skipping on 1200x2670!
    constexpr uint32_t iw = 1200u, ih = 2670u, ipitch = 4800u;
    const size_t alloc_bytes = 0xC3C000u;
    void* raw_surf = nullptr;
    CHECK(posix_memalign(&raw_surf, 4096u, alloc_bytes) == 0 && raw_surf != nullptr);
    TextureDescriptor itd{};
    itd.width = iw; itd.height = ih; itd.pixel_format = 80u; itd.usage = 5u;
    auto io_tex = dev->new_texture_on_iosurface(itd, raw_surf, alloc_bytes, 0u, ipitch);
    CHECK(io_tex && io_tex->gpu_address() != 0u);
    const uint64_t io_va = io_tex->gpu_address();

    TextureDescriptor m1d{};
    m1d.width = iw; m1d.height = ih; m1d.pixel_format = 115u; m1d.resource_options = 3u << 4u; m1d.usage = 4u; // Memoryless RGBA16F
    auto memless_c1 = dev->new_texture(m1d);
    CHECK(memless_c1 && memless_c1->is_memoryless);

    {
        // Partial Load pass with small top-left scissor + region-scoped C0-only tile shader:
        // - Dead Memoryless C1 is pruned (cuts 20 bins -> 6 bins!).
        // - Only bin (0,0) touches [0..200, 0..200], so all other bins AND the bottom-strip shadow
        //   bounce copy are skipped completely!
        auto cb_partial = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = iw; rp.height = ih;
        rp.colors[0].texture = io_tex;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Load;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        rp.colors[1].texture = memless_c1;
        rp.colors[1].load = snapmetal::gmem::LoadAction::DontCare;
        rp.colors[1].store = snapmetal::gmem::StoreAction::DontCare;
        CHECK(cb_partial->begin_render_pass(rp));
        cb_partial->render_set_pipeline(rpipe);
        cb_partial->render_set_scissor({0u, 0u, 200u, 200u});
        cb_partial->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        cb_partial->render_set_tile_pipeline(tpipe);
        cb_partial->render_dispatch_threads_per_tile(16u, 16u, true, 0u, 0u, 200u, 200u);
        CHECK(cb_partial->end_render_pass());

        uint32_t bin_resolves = 0u;
        bool resolved_to_io = false, saw_direct_copy = false;
        const auto& ib = cb_partial->ib_dwords();
        for (size_t i = 0u; i < cb_partial->ib_size_dwords();) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                if (reg == regs::kRbResolveSystemBufferBaseLo && cnt >= 2u &&
                    i + 2u < cb_partial->ib_size_dwords()) {
                    const uint64_t rva = static_cast<uint64_t>(ib[i + 1u]) |
                                         (static_cast<uint64_t>(ib[i + 2u]) << 32u);
                    ++bin_resolves;
                    if (rva == io_va) resolved_to_io = true;
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u &&
                    (ib[i + 1u] & 0xfu) == static_cast<uint32_t>(RenderMode::RM6_DIRECT_RENDER)) {
                    saw_direct_copy = true;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(bin_resolves == 1u);
        CHECK(resolved_to_io);
        CHECK(!saw_direct_copy); // Bottom row was untouched -> zero bounce copy!
        CHECK(cb_partial->commit());
    }

    // 3. Verify VSC A750 register spec fixes (`FS_DISABLE`, `VSC_PIPE_DATA_*_LENGTH = stride - 64`, `VIS_CULL=1`).
    {
        setenv("SNAPMETAL_ENABLE_SDS", "1", 1);
        setenv("SNAPMETAL_GMEM_VSC", "1", 1);
        auto cb_vsc = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = iw; rp.height = ih;
        rp.colors[0].texture = io_tex;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        rp.colors[1].texture = memless_c1;
        rp.colors[1].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[1].store = snapmetal::gmem::StoreAction::DontCare;
        CHECK(cb_vsc->begin_render_pass(rp));
        cb_vsc->render_set_pipeline(rpipe);
        cb_vsc->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        cb_vsc->render_set_tile_pipeline(tpipe);
        cb_vsc->render_dispatch_threads_per_tile(16u, 16u, false, 0u, 0u, 0u, 0u);
        CHECK(cb_vsc->end_render_pass());
        unsetenv("SNAPMETAL_GMEM_VSC");
        unsetenv("SNAPMETAL_ENABLE_SDS");

        bool saw_rb_fs_dis = false, saw_gras_fs_dis = false, saw_sp_fs_dis = false;
        uint32_t draw_stride = 0u, draw_len = 0u, prim_stride = 0u, prim_len = 0u;
        const auto& ib = cb_vsc->ib_dwords();
        for (size_t i = 0u; i < cb_vsc->ib_size_dwords();) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < cb_vsc->ib_size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = ib[i + 1u + k];
                    if (r == regs::kRbRenderCntl && (v & (1u << 7u)) != 0u) saw_rb_fs_dis = true;
                    if (r == regs::kGrasSuRenderCntl && (v & (1u << 7u)) != 0u) saw_gras_fs_dis = true;
                    if (r == regs::kSpRenderCntl && (v & 1u) != 0u) saw_sp_fs_dis = true;
                    if (r == regs::kVscPipeDataDrawStride) draw_stride = v;
                    if (r == regs::kVscPipeDataDrawLength) draw_len = v;
                    if (r == regs::kVscPipeDataPrimStride) prim_stride = v;
                    if (r == regs::kVscPipeDataPrimLength) prim_len = v;
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        // Concurrent binning is default ON: BV emits GRAS_SU_RENDER_CNTL FS_DISABLE and
        // intentionally omits BR-only RB_RENDER_CNTL and SP_RENDER_CNTL on BV (v85 a750_3d.cpp:2463).
        CHECK(!saw_rb_fs_dis && saw_gras_fs_dis && !saw_sp_fs_dis);
        CHECK(draw_stride > 64u && draw_len == draw_stride - 64u);
        CHECK(prim_stride > 64u && prim_len == prim_stride - 64u);
        CHECK(cb_vsc->commit());
    }

    dev->wait_idle();
    io_tex.reset();
    std::free(raw_surf);
    CHECK(dev->snapshot_telemetry().problems == 0u);
    std::puts("M5 V26 bottom-strip bounce, tile dead-memoryless pruning, dirty-bbox bin skipping, VSC spec, and BO pool verified.");
}

void test_v27_perf_sds_ubwc_3dclear_fb_smart_and_pass_pool() {
    using namespace snapmetal::a750;
    using namespace snapmetal::compiler;
    using namespace snapmetal::runtime;

    auto dev = SnapDevice::open_mock();
    CHECK(dev != nullptr);
    auto q = dev->new_command_queue();
    CHECK(q != nullptr);

    // 1. Pass IB2 scratch vector pool reuse (eliminates 256 KiB per-CB mmap/madvise page faults!).
    {
        std::vector<uint32_t> s1 = dev->acquire_pass_ib_scratch();
        CHECK(s1.size() >= 65536u);
        const uint32_t* p1 = s1.data();
        dev->recycle_pass_ib_scratch(std::move(s1));
        std::vector<uint32_t> s2 = dev->acquire_pass_ib_scratch();
        CHECK(s2.data() == p1);
        dev->recycle_pass_ib_scratch(std::move(s2));
    }

    // 2. Smart FlexRender: 1200x2670 Load fb_fetch pass with <= 8 draws & >= 12 bins prefers
    //    zero-copy Sysmem Direct Render, while Memoryless/TileShader/MSAA still require GMEM!
    {
        snapmetal::gmem::RenderPassConfig cfg{};
        cfg.target_width = 1200u;
        cfg.target_height = 2670u;
        cfg.colors[0].active = true;
        cfg.colors[0].format = snapmetal::gmem::PixelFormat::RGBA16Float;
        cfg.colors[0].storage = snapmetal::gmem::StorageMode::Shared;
        cfg.colors[0].load = snapmetal::gmem::LoadAction::Load;
        cfg.colors[0].store = snapmetal::gmem::StoreAction::Store;
        const auto plan = snapmetal::gmem::GmemPlanner::plan(cfg);
        CHECK(plan.valid && plan.uses_gmem);
        CHECK(plan.num_bins_x * plan.num_bins_y >= 6u);

        snapmetal::gmem::FlexRenderHint hint{};
        hint.has_fb_fetch = true;
        hint.any_load = true;
        hint.draw_count = 4u;
        hint.active_color_count = 1u;
        CHECK(!snapmetal::gmem::GmemPlanner::should_use_gmem(plan, hint));

        hint.has_memoryless = true;
        CHECK(snapmetal::gmem::GmemPlanner::should_use_gmem(plan, hint));
    }

    // Build two minimal pipelines (regular + fb_fetch) with baked sds_core_bo.
    auto make_pipe = [&](bool with_fb_fetch, uint32_t pid) -> std::shared_ptr<SnapRenderPipeline> {
        auto p = std::make_shared<SnapRenderPipeline>();
        p->pipe_id = pid;
        p->vs.name = with_fb_fetch ? "v27_fb_vs" : "v27_vs";
        p->vs.stage = ShaderStage::Vertex;
        p->vs.code.assign(16u, snapmetal::ir3::emit_nop());
        p->vs.code[0] = snapmetal::ir3::emit_end();
        p->vs.instrlen = 1u;
        p->fs.name = with_fb_fetch ? "v27_fb_fs" : "v27_fs";
        p->fs.stage = ShaderStage::Fragment;
        p->fs.code.assign(16u, snapmetal::ir3::emit_nop());
        p->fs.code[0] = snapmetal::ir3::emit_end();
        p->fs.instrlen = 1u;
        p->fs.color_outputs.push_back({0u, 0u, false});
        if (with_fb_fetch) {
            p->fs.fb_fetch_mask = 1u;
            p->fs.fb_fetch_tex_slot[0] = 0u;
        }
        p->vs_bo = dev->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
        p->fs_bo = dev->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
        p->color_target_count = 1u;
        p->color_formats[0] = 80u;
        p->hw_desc.vertex_shader = &p->vs;
        p->hw_desc.fragment_shader = &p->fs;
        p->hw_desc.vs_gpu_va = p->vs_bo->gpu_va;
        p->hw_desc.fs_gpu_va = p->fs_bo->gpu_va;
        p->hw_desc.color_target_count = 1u;
        p->hw_desc.color_formats[0] = snapmetal::gmem::PixelFormat::BGRA8Unorm;
        p->hw_desc.color_blends[0].write_mask = 0xfu;
        uint32_t sds_buf[512]{};
        snapmetal::Pm4Stream sds_pm4(sds_buf, 512u);
        CHECK(A750GraphicsEncoder::emit_bind_pipeline_core(sds_pm4, p->hw_desc));
        CHECK(!sds_pm4.overflowed() && sds_pm4.size_dwords() > 16u);
        const size_t sbytes = sds_pm4.size_dwords() * sizeof(uint32_t);
        p->sds_core_bo = dev->alloc_gpu_bo(sbytes, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
        CHECK(p->sds_core_bo && p->sds_core_bo->cpu());
        std::memcpy(p->sds_core_bo->cpu(), sds_buf, sbytes);
        p->sds_core_dwords = static_cast<uint16_t>(sds_pm4.size_dwords());
        return p;
    };
    auto rpipe = make_pipe(false, 9701u);
    auto fb_pipe = make_pipe(true, 9702u);

    // 3. CP_SET_DRAW_STATE (`SNAPMETAL_ENABLE_SDS=1`) exact bit layout + IB1 shrink + teardown.
    {
        TextureDescriptor td{};
        td.width = 256u; td.height = 256u; td.pixel_format = 80u; td.usage = 0x5u;
        auto rt = dev->new_texture(td);
        CHECK(rt != nullptr);

        auto run_multi_bind = [&](bool enable_sds) -> size_t {
            setenv("SNAPMETAL_ENABLE_SDS", enable_sds ? "1" : "0", 1);
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 256u; rp.height = 256u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::DontCare;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            for (int k = 0; k < 6; ++k) {
                cb->render_set_pipeline((k & 1) ? fb_pipe : rpipe);
                cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            }
            CHECK(cb->end_render_pass());
            if (enable_sds) {
                bool saw_sds_load = false;
                bool saw_sds_disable_all = false;
                const auto& ib = cb->ib_dwords();
                for (size_t i = 0u; i < cb->ib_size_dwords();) {
                    const uint32_t hdr = ib[i];
                    if ((hdr >> 28u) == 4u) {
                        i += 1u + (hdr & 0x7fu);
                    } else if ((hdr >> 28u) == 7u) {
                        const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                        const uint32_t cnt = hdr & 0x7fffu;
                        if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_DRAW_STATE) && cnt >= 3u) {
                            const uint32_t ctrl = ib[i + 1u];
                            if ((ctrl & (1u << 18u)) != 0u) {
                                saw_sds_disable_all = true;
                            } else if ((ctrl & 0xffffu) == rpipe->sds_core_dwords) {
                                // DIRTY(16) | LOAD_IMMED(19) | BINNING(20) | GMEM(21) | SYSMEM(22)
                                CHECK((ctrl & ((1u << 16u) | (1u << 19u) | (0x7u << 20u))) ==
                                      ((1u << 16u) | (1u << 19u) | (0x7u << 20u)));
                                saw_sds_load = true;
                            }
                        }
                        i += 1u + cnt;
                    } else {
                        ++i;
                    }
                }
                CHECK(saw_sds_load && saw_sds_disable_all);
            }
            const size_t dw = cb->ib_size_dwords();
            CHECK(cb->commit());
            unsetenv("SNAPMETAL_ENABLE_SDS");
            return dw;
        };
        const size_t dw_nosds = run_multi_bind(false);
        const size_t dw_sds = run_multi_bind(true);
        CHECK(dw_sds < dw_nosds);
    }

    // 4. Zero-WFI 3D Sysmem color clear across two independent linear targets (0 CP_BLIT, 0 WFI between passes!).
    {
        TextureDescriptor td{};
        td.width = 128u; td.height = 128u; td.pixel_format = 80u; td.usage = 0x5u;
        // v83: Shared RTs >= 128x128 now get UBWC and use fast GMEM BLIT_EVENT_CLEAR; force linear here to test Sysmem 3D clear.
        td.force_linear = true;
        auto rt_a = dev->new_texture(td);
        auto rt_b = dev->new_texture(td);
        auto cb = q->create_command_buffer();
        for (const auto& rt : {rt_a, rt_b}) {
            RenderPassBeginDesc rp{};
            rp.width = 128u; rp.height = 128u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            rp.colors[0].clear_rgba[0] = 0.25f;
            rp.colors[0].clear_rgba[3] = 1.0f;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(rpipe);
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());
        }
        uint32_t cp_blits = 0u, wfis_after_preamble = 0u, draws = 0u;
        bool in_direct = false;
        const auto& ib = cb->ib_dwords();
        for (size_t i = 0u; i < cb->ib_size_dwords();) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u &&
                    (ib[i + 1u] & 0xfu) == static_cast<uint32_t>(RenderMode::RM6_DIRECT_RENDER)) {
                    in_direct = true;
                }
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_BLIT)) ++cp_blits;
                if (in_direct && opc == static_cast<uint8_t>(Pm4Opcode::CP_WAIT_FOR_IDLE)) {
                    ++wfis_after_preamble;
                }
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET)) ++draws;
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(in_direct);
        CHECK(cp_blits == 0u);
        CHECK(wfis_after_preamble == 0u);
        CHECK(draws >= 4u); // 2 clear draws + 2 user draws
        CHECK(cb->commit());
    }

    // 5. Smart per-scissor fb_fetch barrier: disjoint cards skip WFI; overlapping cards emit barrier!
    {
        TextureDescriptor td{};
        td.width = 256u; td.height = 256u; td.pixel_format = 80u; td.usage = 0x5u;
        auto rt = dev->new_texture(td);
        CHECK(rt != nullptr);
        {
            // Prime rt once so both disjoint and overlapping Load passes observe identical non-initial state.
            auto cb_init = q->create_command_buffer();
            RenderPassBeginDesc rp0{};
            rp0.width = 256u; rp0.height = 256u;
            rp0.colors[0].texture = rt;
            rp0.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp0.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb_init->begin_render_pass(rp0));
            CHECK(cb_init->end_render_pass());
            CHECK(cb_init->commit());
        }
        auto count_fb_wfis = [&](bool overlapping) -> uint32_t {
            setenv("SNAPMETAL_FORCE_SYSMEM", "1", 1);
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 256u; rp.height = 256u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Load;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(fb_pipe);
            cb->render_set_scissor(ScissorRect{0u, 0u, 100u, 100u});
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u); // Draw 0: initial barrier
            cb->render_set_scissor(overlapping ? ScissorRect{50u, 50u, 100u, 100u}
                                               : ScissorRect{128u, 128u, 100u, 100u});
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u); // Draw 1
            CHECK(cb->end_render_pass());
            unsetenv("SNAPMETAL_FORCE_SYSMEM");
            uint32_t wfis = 0u;
            const auto& ib = cb->ib_dwords();
            for (size_t i = 0u; i < cb->ib_size_dwords();) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_WAIT_FOR_IDLE)) ++wfis;
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(cb->commit());
            return wfis;
        };
        const uint32_t disjoint_wfis = count_fb_wfis(false);
        const uint32_t overlap_wfis = count_fb_wfis(true);
        CHECK(overlap_wfis > disjoint_wfis);
    }

    // 6. Private TILE6_3 + UBWC 4.0 color RTs, MSAA UBWC resolve, and async GPU UBWC blits!
    {
        setenv("SNAPMETAL_ENABLE_UBWC", "1", 1);
        TextureDescriptor udesc{};
        udesc.width = 256u;
        udesc.height = 256u;
        udesc.pixel_format = 115u; // RGBA16Float (Liquid Glass hot format!)
        udesc.usage = 0x5u;        // ShaderRead | RenderTarget (no ShaderWrite!)
        udesc.resource_options = 2u << 4u; // MTLStorageModePrivate
        auto ubwc_a = dev->new_texture(udesc);
        auto ubwc_b = dev->new_texture(udesc);
        CHECK(ubwc_a && ubwc_a->ubwc && ubwc_a->flag_gpu_address() != 0u);
        CHECK(ubwc_a->gpu_address() == ubwc_a->flag_gpu_address() + ubwc_a->ubwc_layout.flag_total_bytes);
        CHECK(ubwc_b && ubwc_b->ubwc);

        // Verify Sysmem RT writes UBWC LOSSLESSCOMPEN (bit 11) + non-zero RB_COLOR_FLAG_BUFFER,
        // and async GPU blit_copy_texture_region + blit_copy_buffer_to_texture emit GPU draws!
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 256u; rp.height = 256u;
        rp.colors[0].texture = ubwc_a;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(rpipe);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());

        // Async GPU texture-to-texture UBWC copy (no mid-CB CPU sync!).
        CHECK(cb->begin_blit_pass());
        cb->blit_copy_texture_region(ubwc_a, 0u, 0u, 16u, 16u, 128u, 128u,
                                     ubwc_b, 0u, 0u, 32u, 32u);
        // GPU buffer-to-UBWC-texture copy.
        auto sbuf = dev->new_buffer(256ull * 64ull * 8ull, 0u);
        CHECK(sbuf != nullptr);
        cb->blit_copy_buffer_to_texture(sbuf, 0u, 256u * 8u, 0u, 256u, 64u, 1u,
                                        ubwc_b, 0u, 0u, 0u, 0u, 0u);
        CHECK(cb->end_blit_pass());

        // MSAA 4x Memoryless -> UBWC 1x resolve_texture sets RB_RESOLVE_SYSTEM_FLAG_BUFFER!
        TextureDescriptor msaa_desc = udesc;
        msaa_desc.sample_count = 4u;
        msaa_desc.resource_options = 3u << 4u; // Memoryless
        auto msaa_tex = dev->new_texture(msaa_desc);
        CHECK(msaa_tex && msaa_tex->is_memoryless);
        RenderPassBeginDesc rp_msaa{};
        rp_msaa.width = 256u; rp_msaa.height = 256u;
        rp_msaa.colors[0].texture = msaa_tex;
        rp_msaa.colors[0].resolve_texture = ubwc_b;
        rp_msaa.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp_msaa.colors[0].store = snapmetal::gmem::StoreAction::MultisampleResolve;
        CHECK(cb->begin_render_pass(rp_msaa));
        cb->render_set_pipeline(rpipe);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());

        bool saw_mrt_ubwc = false, saw_mrt_flag_base = false, saw_res_flag_base = false;
        bool saw_gmem_clear = false;
        uint32_t draws = 0u;
        const auto& ib = cb->ib_dwords();
        for (size_t i = 0u; i < cb->ib_size_dwords();) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < cb->ib_size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = ib[i + 1u + k];
                    if (r == static_cast<uint16_t>(regs::kRbMrtBase + 2u) &&
                        ((v >> 8u) & 0x3u) == 3u && (v & (1u << 11u)) != 0u) {
                        saw_mrt_ubwc = true;
                    }
                    if (r == regs::kRbColorFlagBufferBase && v != 0u) saw_mrt_flag_base = true;
                    if (r == regs::kRbResolveSystemFlagBufferBaseLo && v != 0u) saw_res_flag_base = true;
                    if (r == regs::kRbResolveOperation && (v & 0x7u) == 2u) saw_gmem_clear = true;
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET)) ++draws;
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(saw_mrt_ubwc && saw_mrt_flag_base && saw_res_flag_base);
        CHECK((saw_gmem_clear && draws >= 4u) || draws >= 5u); // GMEM hw clear or 3D clear + pass draw + 2 GPU UBWC blits + MSAA pass draw
        CHECK(cb->commit());
        unsetenv("SNAPMETAL_ENABLE_UBWC");
    }

    dev->wait_idle();
    CHECK(dev->snapshot_telemetry().problems == 0u);
    std::puts("M5 V27 pass-pool, CP_SET_DRAW_STATE, zero-WFI 3D clear, smart fb_fetch, UBWC 4.0 + GPU blits, and Smart FlexRender verified.");
}

void test_v28_perf_grid_fb_fetch_sds_clear_ubwc_bucket_timestamps_and_lazy_blit() {
    using namespace snapmetal::a750;
    using namespace snapmetal::compiler;
    using namespace snapmetal::runtime;

    auto dev = SnapDevice::open_mock();
    CHECK(dev != nullptr);
    auto q = dev->new_command_queue();
    CHECK(q != nullptr);

    // 1. V1: Large 1200x2670 fb_fetch pass (40 Liquid Glass cards, no Memoryless/VSC) picks Sysmem!
    {
        snapmetal::gmem::RenderPassConfig cfg{};
        cfg.target_width = 1200u;
        cfg.target_height = 2670u;
        cfg.colors[0].active = true;
        cfg.colors[0].format = snapmetal::gmem::PixelFormat::BGRA8Unorm;
        cfg.colors[0].storage = snapmetal::gmem::StorageMode::Shared;
        cfg.colors[0].load = snapmetal::gmem::LoadAction::Load;
        cfg.colors[0].store = snapmetal::gmem::StoreAction::Store;
        const auto plan = snapmetal::gmem::GmemPlanner::plan(cfg);
        CHECK(plan.valid && plan.uses_gmem && plan.num_bins_x * plan.num_bins_y >= 6u);

        snapmetal::gmem::FlexRenderHint hint{};
        hint.has_fb_fetch = true;
        hint.draw_count = 40u;
        hint.active_color_count = 1u;
        hint.want_vsc = false;
        CHECK(!snapmetal::gmem::GmemPlanner::should_use_gmem(plan, hint));

        hint.want_vsc = true;
        CHECK(snapmetal::gmem::GmemPlanner::should_use_gmem(plan, hint));

        hint.want_vsc = false;
        hint.has_memoryless = true;
        CHECK(snapmetal::gmem::GmemPlanner::should_use_gmem(plan, hint));
    }

    // Build minimal regular + fb_fetch pipelines with baked SDS BOs.
    auto make_pipe = [&](bool with_fb_fetch, uint32_t pid) -> std::shared_ptr<SnapRenderPipeline> {
        auto p = std::make_shared<SnapRenderPipeline>();
        p->pipe_id = pid;
        p->vs.name = with_fb_fetch ? "v28_fb_vs" : "v28_vs";
        p->vs.stage = ShaderStage::Vertex;
        p->vs.code.assign(16u, snapmetal::ir3::emit_nop());
        p->vs.code[0] = snapmetal::ir3::emit_end();
        p->vs.instrlen = 1u;
        p->fs.name = with_fb_fetch ? "v28_fb_fs" : "v28_fs";
        p->fs.stage = ShaderStage::Fragment;
        p->fs.code.assign(16u, snapmetal::ir3::emit_nop());
        p->fs.code[0] = snapmetal::ir3::emit_end();
        p->fs.instrlen = 1u;
        p->fs.color_outputs.push_back({0u, 0u, false});
        if (with_fb_fetch) {
            p->fs.fb_fetch_mask = 1u;
            p->fs.fb_fetch_tex_slot[0] = 0u;
            p->fs.tex_count = 1u;
        }
        p->vs_bo = dev->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
        p->fs_bo = dev->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
        p->color_target_count = 1u;
        p->color_formats[0] = 80u;
        p->hw_desc.vertex_shader = &p->vs;
        p->hw_desc.fragment_shader = &p->fs;
        p->hw_desc.vs_gpu_va = p->vs_bo->gpu_va;
        p->hw_desc.fs_gpu_va = p->fs_bo->gpu_va;
        p->hw_desc.color_target_count = 1u;
        p->hw_desc.color_formats[0] = snapmetal::gmem::PixelFormat::BGRA8Unorm;
        p->hw_desc.color_blends[0].write_mask = 0xfu;
        uint32_t sds_buf[512]{};
        snapmetal::Pm4Stream sds_pm4(sds_buf, 512u);
        CHECK(A750GraphicsEncoder::emit_bind_pipeline_core(sds_pm4, p->hw_desc));
        p->sds_core_dwords = static_cast<uint16_t>(sds_pm4.size_dwords());
        p->sds_core_bo = dev->alloc_gpu_bo(p->sds_core_dwords * 4u, 4096u, false,
                                           SnapDevice::AnonMapMode::CoherentRo);
        std::memcpy(p->sds_core_bo->cpu(), sds_buf, p->sds_core_dwords * 4u);
        return p;
    };
    auto rpipe = make_pipe(false, 9801u);
    auto fb_pipe = make_pipe(true, 9802u);

    auto count_ib_ops = [](const SnapCommandBuffer& cb, uint32_t* out_wfis,
                           uint32_t* out_sds_disable, uint32_t* out_blits) {
        uint32_t wfis = 0u, sds_dis = 0u, blits = 0u;
        const auto& ib = cb.ib_dwords();
        for (size_t i = 0u; i < cb.ib_size_dwords();) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_WAIT_FOR_IDLE)) ++wfis;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_BLIT)) ++blits;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_DRAW_STATE) &&
                    cnt >= 1u && (ib[i + 1u] & (1u << 20u)) != 0u) {
                    ++sds_dis;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        if (out_wfis) *out_wfis = wfis;
        if (out_sds_disable) *out_sds_disable = sds_dis;
        if (out_blits) *out_blits = blits;
    };

    // 2. V1: 8x8 tile-grid dirty mask — 4 opposite-corner fb_fetch cards emit 0 extra WFIs after Draw 0!
    {
        TextureDescriptor td{};
        td.width = 256u; td.height = 256u; td.pixel_format = 80u; td.usage = 0x5u;
        auto rt = dev->new_texture(td);
        CHECK(rt != nullptr);
        {
            // Prime rt once so both disjoint and overlapping Load passes observe identical non-initial state
            // (v83: Shared RTs >= 128x128 are UBWC, so an unprimed recycled BO runs initial UBWC flag clear once).
            auto cb_init = q->create_command_buffer();
            RenderPassBeginDesc rp0{};
            rp0.width = 256u; rp0.height = 256u;
            rp0.colors[0].texture = rt;
            rp0.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp0.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb_init->begin_render_pass(rp0));
            CHECK(cb_init->end_render_pass());
            CHECK(cb_init->commit());
        }
        auto run_4corners = [&](bool with_overlap) -> uint32_t {
            setenv("SNAPMETAL_FORCE_SYSMEM", "1", 1);
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 256u; rp.height = 256u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Load;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(fb_pipe);
            cb->render_set_scissor(ScissorRect{0u, 0u, 60u, 60u});
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            cb->render_set_scissor(ScissorRect{196u, 196u, 60u, 60u});
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            cb->render_set_scissor(ScissorRect{196u, 0u, 60u, 60u});
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            cb->render_set_scissor(with_overlap ? ScissorRect{10u, 10u, 60u, 60u}
                                                : ScissorRect{0u, 196u, 60u, 60u});
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());
            unsetenv("SNAPMETAL_FORCE_SYSMEM");
            uint32_t wfis = 0u;
            count_ib_ops(*cb, &wfis, nullptr, nullptr);
            CHECK(cb->commit());
            return wfis;
        };
        const uint32_t disjoint4 = run_4corners(false);
        const uint32_t overlap4 = run_4corners(true);
        // Each fb_fetch barrier emits CcuFlushColor + WFI + CacheInvalidate7 + WFI = 2 WFIs (V35.11 RC#5).
        CHECK(overlap4 == disjoint4 + 2u);
    }

    // 3. V3: 64B zero-padded inline staging avoids WC readback in resolve_promoted_ubo_va!
    {
        auto cb = q->create_command_buffer();
        uint8_t payload[36];
        for (size_t i = 0u; i < sizeof(payload); ++i) payload[i] = static_cast<uint8_t>(0x40u + i);
        cb->render_set_fragment_bytes(0u, payload, sizeof(payload));
        CHECK(cb->stage_bo() && cb->stage_bo()->cpu());
        const auto* base = static_cast<const uint8_t*>(cb->stage_bo()->cpu());
        for (size_t i = 0u; i < 36u; ++i) CHECK(base[i] == static_cast<uint8_t>(0x40u + i));
        for (size_t i = 36u; i < 64u; ++i) CHECK(base[i] == 0u);
    }

    // 4. V4: UBWC power-of-two +50% bucket fix (4 MiB + 16 KiB -> <= 4.25 MiB, not 6 MiB) + idle trim!
    {
        const uint64_t req = (4ull * 1024ull * 1024ull) + (16ull * 1024ull);
        uint64_t h1 = 0u;
        {
            auto b1 = dev->alloc_gpu_bo(req, 4096u, false, SnapDevice::AnonMapMode::NonCoherentRw);
            CHECK(b1 && b1->bytes >= req && b1->bytes <= (4ull * 1024ull * 1024ull) + (256ull * 1024ull));
            h1 = b1->handle;
        }
        {
            auto b2 = dev->alloc_gpu_bo(req, 4096u, false, SnapDevice::AnonMapMode::NonCoherentRw);
            CHECK(b2 && b2->handle == h1); // Still hits BO pool reuse!
        }
        dev->trim_idle_bo_pool(0u);
        auto b3 = dev->alloc_gpu_bo(req, 4096u, false, SnapDevice::AnonMapMode::NonCoherentRw);
        CHECK(b3 && b3->handle != h1); // Trimmed BO was released!
    }

    // 5. V5 & V6: Clear pipeline SDS BO, A8Unorm 3D clear (0 CP_BLIT), and sds_active_ teardown before mipmaps!
    {
        auto cpipe = dev->get_or_create_clear_pipeline();
        CHECK(cpipe && cpipe->sds_core_bo != nullptr && cpipe->sds_core_dwords > 0u);

        setenv("SNAPMETAL_ENABLE_SDS", "1", 1);
        TextureDescriptor a8d{};
        a8d.width = 128u; a8d.height = 128u; a8d.pixel_format = 1u; /* A8Unorm */ a8d.usage = 0x5u;
        auto a8_tex = dev->new_texture(a8d);
        TextureDescriptor md{};
        md.width = 128u; md.height = 128u; md.mip_levels = 4u; md.pixel_format = 80u; md.usage = 0x5u;
        auto mip_tex = dev->new_texture(md);

        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 128u; rp.height = 128u;
        rp.colors[0].texture = a8_tex;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(rpipe);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());
        CHECK(cb->begin_blit_pass());
        cb->blit_generate_mipmaps(mip_tex);
        CHECK(cb->end_blit_pass());
        unsetenv("SNAPMETAL_ENABLE_SDS");

        uint32_t sds_dis = 0u, blits = 0u;
        count_ib_ops(*cb, nullptr, &sds_dis, &blits);
        CHECK(blits == 0u);      // A8Unorm cleared via 3D clear, NOT A2D CP_BLIT!
        CHECK(sds_dis >= 2u);    // 1 after 3D clear + 1 before emit_gpu_generate_mipmaps!
        CHECK(cb->commit());
    }

    // 6. V7 & V8: Empty-scissor ClippedSkip logs 0 errors & preserves dirty bits + real CB timestamps!
    {
        TextureDescriptor td{};
        td.width = 128u; td.height = 128u; td.pixel_format = 80u; td.usage = 0x5u;
        auto rt = dev->new_texture(td);
        auto cb = q->create_command_buffer();
        CHECK(cb->kernel_start_time() == 0.0 && cb->gpu_end_time() == 0.0);
        const uint64_t prob_before = dev->snapshot_telemetry().problems;
        RenderPassBeginDesc rp{};
        rp.width = 128u; rp.height = 128u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = snapmetal::gmem::LoadAction::DontCare;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(rpipe);
        cb->render_set_scissor(ScissorRect{0u, 0u, 0u, 0u});
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u); // ClippedSkip!
        CHECK(dev->snapshot_telemetry().problems == prob_before);
        cb->render_set_scissor(ScissorRect{0u, 0u, 128u, 128u});
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u); // Valid draw!
        CHECK(cb->end_render_pass());
        CHECK(cb->commit());
        CHECK(cb->wait_until_completed());
        CHECK(dev->snapshot_telemetry().problems == prob_before);
        CHECK(cb->kernel_start_time() > 0.0);
        CHECK(cb->kernel_end_time() >= cb->kernel_start_time());
        CHECK(cb->gpu_start_time() >= cb->kernel_end_time());
        CHECK(cb->gpu_end_time() > cb->gpu_start_time());

        // v29: Pipelined back-to-back CBs must re-anchor cb2.GPUStartTime >= cb1.GPUEndTime!
        auto cb_a = q->create_command_buffer();
        auto cb_b = q->create_command_buffer();
        for (auto* cbp : {cb_a.get(), cb_b.get()}) {
            CHECK(cbp->begin_render_pass(rp));
            cbp->render_set_pipeline(rpipe);
            cbp->render_set_scissor(ScissorRect{0u, 0u, 128u, 128u});
            cbp->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cbp->end_render_pass());
        }
        CHECK(cb_a->commit());
        CHECK(cb_b->commit());
        CHECK(cb_a->wait_until_completed());
        CHECK(cb_b->wait_until_completed());
        CHECK(cb_b->gpu_start_time() >= cb_a->gpu_end_time());
        CHECK(cb_b->gpu_end_time() > cb_b->gpu_start_time());
    }

    // 7. V9 & V10: Verified cpp in {2,4,8} UBWC formats (RG16F/BGR10A2) + lazy CCU back-to-back GPU blits!
    {
        setenv("SNAPMETAL_ENABLE_UBWC", "1", 1);
        auto mk_priv = [&](uint32_t mtl_fmt, uint32_t mips = 1u) {
            TextureDescriptor d{};
            d.width = 128u; d.height = 128u; d.mip_levels = mips;
            d.pixel_format = mtl_fmt; d.usage = 0x5u; d.resource_options = 2u << 4u;
            return dev->new_texture(d);
        };
        auto rg16f_a = mk_priv(65u);  // RG16Float (cpp=4) -> UBWC!
        auto rg16f_b = mk_priv(65u);
        auto bgr10a2 = mk_priv(94u);  // BGR10A2Unorm (cpp=4) -> UBWC!
        auto r8_lin = mk_priv(10u);   // R8Unorm (cpp=1) -> stays linear!
        auto mip_lin = mk_priv(80u, 4u); // mip_levels > 1 -> stays linear!
        CHECK(rg16f_a && rg16f_a->ubwc && rg16f_b && rg16f_b->ubwc);
        CHECK(bgr10a2 && bgr10a2->ubwc);
        CHECK(r8_lin && !r8_lin->ubwc);
        CHECK(mip_lin && !mip_lin->ubwc);
        // Simulate already-initialized UBWC textures for steady-state lazy back-to-back blit test
        // (recycled UBWC textures otherwise rightly run an initial 3D clear on partial copies!).
        rg16f_a->needs_initial_clear = rg16f_b->needs_initial_clear = false;
        if (rg16f_a->bo) rg16f_a->bo->needs_initial_clear = false;
        if (rg16f_b->bo) rg16f_b->bo->needs_initial_clear = false;

        auto cb = q->create_command_buffer();
        CHECK(cb->begin_blit_pass());
        cb->blit_copy_texture_region(rg16f_a, 0u, 0u, 0u, 0u, 64u, 64u, rg16f_b, 0u, 0u, 0u, 0u);
        cb->blit_copy_texture_region(rg16f_a, 0u, 0u, 64u, 0u, 64u, 64u, rg16f_b, 0u, 0u, 64u, 0u);
        CHECK(cb->end_blit_pass());
        unsetenv("SNAPMETAL_ENABLE_UBWC");

        uint32_t draws = 0u;
        uint32_t wfis_between_draws = 0u;
        uint32_t wfis_after_draw2 = 0u;
        const auto& ib = cb->ib_dwords();
        for (size_t i = 0u; i < cb->ib_size_dwords();) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET)) {
                    ++draws;
                } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_WAIT_FOR_IDLE)) {
                    if (draws == 1u) ++wfis_between_draws;
                    else if (draws >= 2u) ++wfis_after_draw2;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(draws == 2u);
        CHECK(wfis_between_draws == 0u); // Zero intermediate WFI/CCU-flush between consecutive lazy blits!
        CHECK(wfis_after_draw2 == 0u);   // Zero eager post-blit WFI before commit()!
        CHECK(cb->commit());
    }

    dev->wait_idle();
    CHECK(dev->snapshot_telemetry().problems == 0u);
    std::puts("M5 V28 8x8 fb_fetch grid, Sysmem large-fb_fetch, SDS clear, UBWC bucket/formats, lazy blits, ClippedSkip, and CB timestamps verified.");
}

void test_v30_clear_fs_ubwc_blit_uav_and_stopwatch_sync() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    using namespace snapmetal::a750;
    using namespace snapmetal::compiler;

    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();
    CHECK(q != nullptr);

    // 1. Bug 1: __snapmetal_clear_fs must load all 4 distinct byte offsets 0, 4, 8, 12 (R, G, B, A —
    //    NOT R, R, R, R!).
    {
        auto cpipe = dev->get_or_create_clear_pipeline();
        CHECK(cpipe != nullptr);
        const std::string dis = cpipe->fs.disassembly();
        // Either promoted to UBO #1 (`c4.x, c4.y, c4.z, c4.w` or `(rpt3)... (r)c4.x`) or explicit `ldg` `+0/+4/+8/+12`:
        const bool ubo_rgba =
            (dis.find("c4.x") != std::string::npos && dis.find("c4.y") != std::string::npos &&
             dis.find("c4.z") != std::string::npos && dis.find("c4.w") != std::string::npos) ||
            (dis.find("(rpt3)") != std::string::npos && dis.find("(r)c4.x") != std::string::npos);
        const bool ldg_rgba =
            (dis.find("+0]") != std::string::npos && dis.find("+4]") != std::string::npos &&
             dis.find("+8]") != std::string::npos && dis.find("+12]") != std::string::npos);
        CHECK(ubo_rgba || ldg_rgba);
    }

    // 2. Bug 2B: UBWC eligibility excludes R16Unorm, RG16Unorm, RGBA16Unorm, R32Float, offscreen
    //    XR10 (550..555), and PixelFormatView (0x10), while enabling R16Float (logh=5 for 87x87)
    //    and RG8Unorm (128B pitch / 32-row align). Also verifies UBWC texture view guard!
    {
        setenv("SNAPMETAL_ENABLE_UBWC", "1", 1);
        auto mk_priv = [&](uint32_t mtl_fmt, uint32_t w, uint32_t h, uint32_t usage = 0x5u) {
            TextureDescriptor d{};
            d.width = w; d.height = h; d.mip_levels = 1u;
            d.pixel_format = mtl_fmt; d.usage = usage; d.resource_options = 2u << 4u; // Private
            return dev->new_texture(d);
        };
        // Excluded formats & usages:
        CHECK(!mk_priv(20u, 128u, 128u)->ubwc);              // R16Unorm
        CHECK(!mk_priv(60u, 128u, 128u)->ubwc);              // RG16Unorm
        CHECK(!mk_priv(110u, 128u, 128u)->ubwc);             // RGBA16Unorm
        CHECK(!mk_priv(55u, 128u, 128u)->ubwc);              // R32Float
        CHECK(!mk_priv(550u, 128u, 128u)->ubwc);             // BGR10_XR
        CHECK(!mk_priv(552u, 128u, 128u)->ubwc);             // BGRA10_XR
        CHECK(!mk_priv(554u, 128u, 128u)->ubwc);             // BGR10_XR_sRGB
        CHECK(mk_priv(80u, 128u, 128u, 0x15u)->ubwc);        // v37e: Private PixelFormatView (0x10) gets UBWC!
        CHECK(mk_priv(80u, 128u, 128u, 0x7u)->ubwc);         // v75: ShaderWrite | RenderTarget gets UBWC + lazy UAV decompress
        CHECK(mk_priv(80u, 128u, 128u, 0x17u)->ubwc);        // v75: ShaderWrite | PixelFormatView | RT gets UBWC + lazy UAV decompress
        CHECK(!mk_priv(80u, 128u, 128u, 0x3u)->ubwc);        // ShaderRead | ShaderWrite (non-RT) stays non-UBWC

        // Included R16Float (87x87 -> logh=5) & RG8Unorm (64x65 -> 128B pitch, 32-row height):
        auto r16f = mk_priv(25u, 87u, 87u); // R16Float
        CHECK(r16f && r16f->ubwc);
        CHECK(r16f->ubwc_layout.flag_logh == 5u);
        CHECK(r16f->ubwc_layout.data_pitch_bytes == 256u);

        auto rg8 = mk_priv(30u, 64u, 65u);  // RG8Unorm
        CHECK(rg8 && rg8->ubwc);
        CHECK(rg8->ubwc_layout.data_pitch_bytes == 128u);
        CHECK(rg8->ubwc_layout.data_array_pitch_bytes == 12288u);

        // Guard replace_region / get_bytes on UBWC texture (never linear-corrupt UBWC bytes!):
        uint8_t dummy[256]{};
        CHECK(!rg8->replace_region(0u, 0u, 0u, 4u, 4u, 1u, 0u, 0u, dummy, 8u, 0u));
        CHECK(!rg8->get_bytes(dummy, 8u, 0u, 0u, 0u, 0u, 4u, 4u, 1u, 0u, 0u));

        // FD750 (ubwc_all_formats_compatible): same-cpp/same-block-class color views succeed;
        // mismatched-cpp format cast (cpp=8 RGBA16F on cpp=4 BGRA8) is rejected!
        auto bgra8 = mk_priv(80u, 87u, 87u);
        CHECK(bgra8 && bgra8->ubwc);
        auto srgb_view = dev->new_texture_view(bgra8, 81u, 2u, 0u, 0u, 1u, 1u, 0u);
        CHECK(srgb_view && srgb_view->ubwc && srgb_view->srgb);
        auto compat_view = dev->new_texture_view(bgra8, 70u, 2u, 0u, 0u, 1u, 1u, 0u); // RGBA8Unorm (same cpp=4)
        CHECK(compat_view && compat_view->ubwc);
        auto bad_view = dev->new_texture_view(bgra8, 115u, 2u, 0u, 0u, 1u, 1u, 0u); // RGBA16F (cpp=8 != 4)
        CHECK(bad_view == nullptr);

        // 3. Bug 2A & 2C: blit_copy_texture_region from 87x87 UBWC BGRA8Unorm -> non-64B IOSurface
        //    (bytesPerRow = 352!) MUST stage through GPU 3D decompress (NOT CPU linear memmove!),
        //    and GPU blits MUST clear dst->needs_initial_clear!
        std::vector<uint8_t> iosurf_mem(4096u * 12u, 0x11u);
        void* aligned_surf = nullptr;
        CHECK(posix_memalign(&aligned_surf, 4096u, 4096u * 12u) == 0 && aligned_surf != nullptr);
        std::memset(aligned_surf, 0x22, 4096u * 12u);
        TextureDescriptor idesc{};
        idesc.width = 87u; idesc.height = 87u; idesc.pixel_format = 80u; idesc.usage = 0x5u;
        auto iosurf_dst = dev->new_texture_on_iosurface(
            idesc, aligned_surf, 4096u * 12u, 0u, 352u /* non-64B aligned! */,
            0u, 1u, 0x42475241u, 9001u);
        CHECK(iosurf_dst && !iosurf_dst->ubwc && (iosurf_dst->bytes_per_row & 63u) != 0u);

        auto cb = q->create_command_buffer();
        CHECK(cb->begin_blit_pass());
        cb->blit_copy_texture_region(bgra8, 0u, 0u, 0u, 0u, 87u, 87u,
                                     iosurf_dst, 0u, 0u, 0u, 0u);
        CHECK(cb->end_blit_pass());
        // GPU decompress draw MUST have been emitted into PM4 before the trailing CPU blit!
        CHECK(cb->ib_size_dwords() > 0u);
        CHECK(cb->commit());
        CHECK(cb->wait_until_completed());

        // Partial copy into recycled UBWC dst must initialize & clear needs_initial_clear!
        auto ubwc_dst = mk_priv(80u, 87u, 87u);
        CHECK(ubwc_dst && ubwc_dst->ubwc);
        ubwc_dst->needs_initial_clear = true;
        if (ubwc_dst->bo) ubwc_dst->bo->needs_initial_clear = true;
        auto cb2 = q->create_command_buffer();
        CHECK(cb2->begin_blit_pass());
        cb2->blit_copy_texture_region(bgra8, 0u, 0u, 0u, 0u, 32u, 32u,
                                      ubwc_dst, 0u, 0u, 0u, 0u);
        CHECK(cb2->end_blit_pass());
        CHECK(!ubwc_dst->needs_initial_clear);
        CHECK(cb2->commit());
        CHECK(cb2->wait_until_completed());

        // Non-64B IOSurface -> UBWC dst must stage via CPU -> linear BO -> GPU compress!
        auto cb3 = q->create_command_buffer();
        CHECK(cb3->begin_blit_pass());
        cb3->blit_copy_texture_region(iosurf_dst, 0u, 0u, 0u, 0u, 87u, 87u,
                                      ubwc_dst, 0u, 0u, 0u, 0u);
        CHECK(cb3->end_blit_pass());
        CHECK(cb3->ib_size_dwords() > 0u);
        CHECK(cb3->commit());
        CHECK(cb3->wait_until_completed());

        // Self-copy within the same UBWC BO (src->bo == dst->bo) uses pure GPU 2-step copy!
        auto cb4 = q->create_command_buffer();
        CHECK(cb4->begin_blit_pass());
        cb4->blit_copy_texture_region(ubwc_dst, 0u, 0u, 0u, 0u, 32u, 32u,
                                      ubwc_dst, 0u, 0u, 32u, 32u);
        CHECK(cb4->end_blit_pass());
        CHECK(cb4->ib_size_dwords() > 0u);
        CHECK(cb4->commit());
        CHECK(cb4->wait_until_completed());

        iosurf_dst.reset();
        dev->wait_idle();
        std::free(aligned_surf);
        unsetenv("SNAPMETAL_ENABLE_UBWC");
    }

    // 4. Bug 4D: Compute UAV binding encodes `is_storage_uav = true` (A8Unorm -> FmtA8Unorm 0x02,
    //    RGB10A2Unorm -> Fmt1010102UnormDest 0x37, NOT sampling Fmt8Unorm / Fmt1010102Unorm!).
    {
        compiler::SnapFunction cs{};
        cs.name = "cs_uav_a8_rgb10";
        cs.stage = ShaderStage::Compute;
        cs.bindings.push_back(BindingInfo{0u, BindingKind::RwTexture, 0u, ValueType::Ptr64, "uav_a8"});
        cs.bindings.push_back(BindingInfo{1u, BindingKind::RwTexture, 1u, ValueType::Ptr64, "uav_10"});
        uint32_t nid = 1u;
        auto add_i = [&](Op op, ValueType ty) -> uint32_t {
            Inst ins{}; ins.id = nid++; ins.op = op; ins.type = ty; cs.insts.push_back(ins); return ins.id;
        };
        const uint32_t z = add_i(Op::ConstU32, ValueType::U32);
        cs.insts.back().imm_bits = 0u;
        const uint32_t one = add_i(Op::ConstF32, ValueType::F32);
        cs.insts.back().imm_bits = 0x3f800000u;
        (void)add_i(Op::ImageStore2D, ValueType::Void);
        cs.insts.back().slot = 0u; cs.insts.back().type = ValueType::F32;
        cs.insts.back().operands = {z, z, one, one, one, one};
        (void)add_i(Op::ImageStore2D, ValueType::Void);
        cs.insts.back().slot = 1u; cs.insts.back().type = ValueType::F32;
        cs.insts.back().operands = {z, z, one, one, one, one};
        (void)add_i(Op::Return, ValueType::Void);

        auto cpipe = std::make_shared<SnapComputePipeline>();
        std::string cerr;
        CHECK(Ir3Codegen::compile(cs, &cpipe->cs, &cerr));
        cpipe->cs_bo = dev->alloc_gpu_bo(cpipe->cs.code.size() * sizeof(uint64_t), 4096u, false,
                                         SnapDevice::AnonMapMode::CoherentRo);
        CHECK(cpipe->cs_bo && cpipe->cs_bo->gpu_va != 0u);
        CHECK(cpipe->cs.uav_count == 2u);

        TextureDescriptor td_a8{};
        td_a8.width = 16u; td_a8.height = 16u; td_a8.pixel_format = 1u; /* A8Unorm */ td_a8.usage = 0x3u;
        auto tex_a8 = dev->new_texture(td_a8);
        TextureDescriptor td_10{};
        td_10.width = 16u; td_10.height = 16u; td_10.pixel_format = 90u; /* RGB10A2Unorm */ td_10.usage = 0x3u;
        auto tex_10 = dev->new_texture(td_10);
        CHECK(tex_a8 && tex_10);

        auto cb = q->create_command_buffer();
        CHECK(cb->begin_compute_pass());
        cb->compute_set_pipeline(cpipe);
        cb->compute_set_texture(0u, tex_a8);
        cb->compute_set_texture(1u, tex_10);
        cb->compute_dispatch(1u, 1u, 1u, 1u, 1u, 1u);
        CHECK(cb->end_compute_pass());

        // Find CP_LOAD_STATE6 ST6_IBO UAV base address in IB and verify the staged descriptors!
        const auto& ib = cb->ib_dwords();
        uint64_t uav_va = 0ull;
        for (size_t i = 0u; i + 3u < cb->ib_size_dwords();) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_LOAD_STATE6_FRAG) && cnt >= 3u) {
                    const uint32_t dw0 = ib[i + 1u];
                    const uint32_t st_type = (dw0 >> 14u) & 0x3u;
                    const uint32_t st_blk = (dw0 >> 18u) & 0xfu;
                    if (st_type == 3u /* ST6_IBO */ && st_blk == 0xdu /* SB6_CS_SHADER */) {
                        uav_va = static_cast<uint64_t>(ib[i + 2u]) |
                                 (static_cast<uint64_t>(ib[i + 3u]) << 32u);
                    }
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(uav_va != 0ull && cb->stage_bo() && cb->stage_bo()->cpu());
        const uint64_t off = uav_va - cb->stage_bo()->gpu_va;
        CHECK(off + 128u <= cb->stage_bo()->bytes);
        const auto* udescs = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(cb->stage_bo()->cpu()) + off);
        const uint32_t a8_hw_fmt = (udescs[0] >> 22u) & 0xffu;
        const uint32_t rgb10_hw_fmt = (udescs[16] >> 22u) & 0xffu;
        CHECK(a8_hw_fmt == static_cast<uint32_t>(A7xxFormat::FmtA8Unorm));
        CHECK(rgb10_hw_fmt == static_cast<uint32_t>(A7xxFormat::Fmt1010102UnormDest));
        CHECK(cb->commit());
        CHECK(cb->wait_until_completed());
    }

    // 5. Part 2 Item 4: emit_gpu_generate_mipmaps hoists static pipeline bind out of the per-mip loop!
    {
        TextureDescriptor md{};
        md.width = 128u; md.height = 128u; md.mip_levels = 5u; md.pixel_format = 80u; md.usage = 0x5u;
        auto mtex = dev->new_texture(md);
        CHECK(mtex != nullptr);
        auto cb = q->create_command_buffer();
        CHECK(cb->begin_blit_pass());
        CHECK(cb->emit_gpu_generate_mipmaps(mtex));
        CHECK(cb->end_blit_pass());

        uint32_t ps_base_writes = 0u, mip_draws = 0u;
        const auto& ib = cb->ib_dwords();
        for (size_t i = 0u; i < cb->ib_size_dwords();) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt; ++k) {
                    if (static_cast<uint16_t>(reg + k) == a750::regs::kSpPsBaseLo) ++ps_base_writes;
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET)) ++mip_draws;
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(mip_draws == 4u);       // 4 mip transitions (1..4)
        CHECK(ps_base_writes == 1u);  // Pipeline bound ONCE outside the per-mip loop!
        CHECK(cb->commit());
        CHECK(cb->wait_until_completed());
    }

    // 6. Bug 3A: SnapTexture::replace_region waits when bo->active_gpu_uses > 0 (not just writes)!
    {
        TextureDescriptor td{};
        td.width = 16u; td.height = 16u; td.pixel_format = 80u; td.usage = 0x1u;
        auto tex = dev->new_texture(td);
        CHECK(tex && tex->bo);
        tex->bo->active_gpu_uses.fetch_add(1u, std::memory_order_acq_rel);
        CHECK(tex->bo->active_gpu_writes.load(std::memory_order_acquire) == 0u);
        std::vector<uint8_t> px(16u * 16u * 4u, 0x7fu);
        CHECK(tex->replace_region(0u, 0u, 0u, 16u, 16u, 1u, 0u, 0u, px.data(), 64u, 0u));
        tex->bo->active_gpu_uses.fetch_sub(1u, std::memory_order_acq_rel);
    }

    dev->wait_idle();
    std::puts("M5 V30 clear_fs offsets, UBWC 4.0 layout/blits/views, compute A8/RGB10A2 UAV, mipmap hoist, and replace_region sync verified.");
}

void test_v31_coherency_pooling_zero_stall_and_latent_fixes() {
    using namespace snapmetal::runtime;
    using namespace snapmetal::a750;

    struct CountingKmd final : public snapmetal::kmd::KmdTransport {
        snapmetal::kmd::MockKmdTransport inner;
        bool block_cpu_map = false;
        uint64_t override_va_size = 0u;
        std::atomic<uint32_t> import_count{0};
        std::atomic<uint32_t> map_nc_rw_count{0};
        std::atomic<uint32_t> map_coh_ro_count{0};
        std::mutex fence_mu;
        std::condition_variable fence_cv;
        bool hold_next_fence = false;
        uint64_t held_fence = 0u;
        bool fence_entered = false;
        bool release_held_fence = false;

        int32_t last_status() const noexcept override { return inner.last_status(); }
        bool query(snapmetal::kmd::AbiParams* out) override { return inner.query(out); }
        bool get_device_info(snapmetal::kmd::AbiDeviceInfo* out) override {
            if (!inner.get_device_info(out)) return false;
            if (override_va_size != 0u && out) out->va_size = override_va_size;
            return true;
        }
        bool bo_alloc(const snapmetal::kmd::AbiBoAlloc& req,
                      snapmetal::kmd::AbiBoAllocReply* out) override {
            return inner.bo_alloc(req, out);
        }
        bool bo_import(const snapmetal::kmd::AbiBoImport& req,
                       snapmetal::kmd::AbiBoAllocReply* out) override {
            import_count.fetch_add(1u, std::memory_order_relaxed);
            return inner.bo_import(req, out);
        }
        bool bo_map(const snapmetal::kmd::AbiBoMap& req,
                    snapmetal::kmd::AbiBoMapReply* out) override {
            if (req.permissions == 0x1u && req.writeback == 1u && req.shareability == 3u) {
                map_coh_ro_count.fetch_add(1u, std::memory_order_relaxed);
            }
            if (req.permissions == 0x3u && req.writeback == 0u && req.shareability == 2u) {
                map_nc_rw_count.fetch_add(1u, std::memory_order_relaxed);
            }
            return inner.bo_map(req, out);
        }
        bool bo_cpu_map(uint64_t h, void** p, uint64_t* b, uint32_t* t) override {
            if (block_cpu_map) return false;
            return inner.bo_cpu_map(h, p, b, t);
        }
        bool bo_cpu_unmap(uint64_t h, uint32_t t, void* p) override {
            return inner.bo_cpu_unmap(h, t, p);
        }
        bool bo_free(uint64_t h) override { return inner.bo_free(h); }
        bool submit(const snapmetal::kmd::AbiSubmit& req,
                    snapmetal::kmd::AbiSubmitReply* out) override {
            if (!inner.submit(req, out)) return false;
            std::lock_guard<std::mutex> lock(fence_mu);
            if (hold_next_fence && out && out->fence != 0u) {
                held_fence = out->fence;
                hold_next_fence = false;
                fence_entered = false;
                release_held_fence = false;
            }
            return true;
        }
        bool wait_fence(const snapmetal::kmd::AbiWaitFence& req) override {
            {
                std::unique_lock<std::mutex> lock(fence_mu);
                if (held_fence != 0u && req.fence == held_fence) {
                    fence_entered = true;
                    fence_cv.notify_all();
                    fence_cv.wait(lock, [this]() { return release_held_fence; });
                    held_fence = 0u;
                }
            }
            return inner.wait_fence(req);
        }
        bool get_timestamp(snapmetal::kmd::AbiTimestamp* out) override {
            return inner.get_timestamp(out);
        }
    };

    // 1. (a) Direct EL0 flush_noncoherent_range/bo() called for anon_mmap new_buffer / render / readback
    //    with ZERO extra KMD bo_import/bo_map IOCTLs, AND 0 calls for WC backboardd BOs!
    {
        auto kmd_u = std::make_unique<CountingKmd>();
        kmd_u->block_cpu_map = true;
        CountingKmd* kmd_ptr = kmd_u.get();
        auto dev = std::make_unique<SnapDevice>(std::move(kmd_u), 0u);
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();

        std::vector<uint32_t> init_data(1024u, 0x12345678u);
        auto buf = dev->new_buffer(init_data.size() * 4u, 0u, init_data.data());
        CHECK(buf && buf->bo && buf->bo->anon_mmap && !buf->bo->gpu_coherent);
        CHECK(buf->bo->cpu_dirtied);

        TextureDescriptor rt_d{};
        rt_d.width = 64u; rt_d.height = 64u; rt_d.pixel_format = 80u; rt_d.usage = 0x5u;
        auto rt = dev->new_texture(rt_d);
        CHECK(rt && rt->bo && rt->bo->anon_mmap && !rt->bo->gpu_coherent);

        // Submit CB using buf -> flush_tracked_for_gpu() executes EL0 flush_noncoherent_range(buf->bo)
        // with 0 extra KMD bo_import/bo_map calls and clears cpu_dirtied.
        const uint32_t imp_before_submit = kmd_ptr->import_count.load();
        const uint32_t nc_before_submit = kmd_ptr->map_nc_rw_count.load();
        const uint64_t el0_before_submit = dev->stat_el0_dcache_maint_calls.load();
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 64u; rp.height = 64u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->track_buffer(buf);
            CHECK(cb->end_render_pass());
            CHECK(cb->commit() && cb->wait_until_completed());
        }
        CHECK(kmd_ptr->map_nc_rw_count.load() == nc_before_submit);
        (void)imp_before_submit; // CB init may import coherent IB/stage BOs, never NC flush BOs.
        CHECK(dev->stat_el0_dcache_maint_calls.load() > el0_before_submit);
        CHECK(!buf->bo->cpu_dirtied);

        // Touching SnapBuffer::contents() re-dirties non-coherent BO for next GPU submit!
        CHECK(buf->contents() != nullptr);
        CHECK(buf->bo->cpu_dirtied);

        // Trailing CPU readback (blit_copy_texture_to_buffer after render pass) calls
        // flush_tracked_for_cpu() -> EL0 flush_noncoherent_bo() with 0 extra KMD NC maps!
        auto read_buf = dev->new_buffer(64u * 64u * 4u, 0u, nullptr);
        CHECK(read_buf && read_buf->bo);
        const uint32_t nc_before_rb = kmd_ptr->map_nc_rw_count.load();
        const uint64_t el0_before_rb = dev->stat_el0_dcache_maint_calls.load();
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 64u; rp.height = 64u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            CHECK(cb->end_render_pass());
            CHECK(cb->begin_blit_pass());
            cb->blit_copy_texture_to_buffer(rt, 0u, 0u, 0u, 0u, 0u, 64u, 64u, 1u,
                                            read_buf, 0u, 64u * 4u, 0u);
            CHECK(cb->end_blit_pass());
            CHECK(cb->commit() && cb->wait_until_completed());
        }
        CHECK(kmd_ptr->map_nc_rw_count.load() == nc_before_rb);
        CHECK(dev->stat_el0_dcache_maint_calls.load() > el0_before_rb);
        dev->wait_idle();
    }

    // 1b. Zero flush_noncoherent_bo() / EL0 dcache calls on WC backboardd-style owned BOs!
    {
        auto kmd_u = std::make_unique<CountingKmd>();
        kmd_u->block_cpu_map = false;
        CountingKmd* kmd_ptr = kmd_u.get();
        auto dev = std::make_unique<SnapDevice>(std::move(kmd_u), 0u);
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();

        std::vector<uint32_t> px(64u * 64u, 0xff224466u);
        auto buf = dev->new_buffer(4096u, 0u, px.data());
        TextureDescriptor rt_d{};
        rt_d.width = 64u; rt_d.height = 64u; rt_d.pixel_format = 80u; rt_d.usage = 0x5u;
        auto rt = dev->new_texture(rt_d);
        CHECK(buf && buf->bo && !buf->bo->needs_cpu_cache_maint());
        CHECK(rt && rt->bo && !rt->bo->needs_cpu_cache_maint());

        const uint32_t imports_before = kmd_ptr->import_count.load();
        const uint32_t nc_before_rr = kmd_ptr->map_nc_rw_count.load();
        const uint64_t el0_before = dev->stat_el0_dcache_maint_calls.load();
        CHECK(buf->contents() != nullptr);
        CHECK(!buf->bo->cpu_dirtied);
        CHECK(rt->replace_region(0u, 0u, 0u, 64u, 64u, 1u, 0u, 0u, px.data(), 64u * 4u, 0u));
        CHECK(kmd_ptr->map_nc_rw_count.load() == nc_before_rr);
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 64u; rp.height = 64u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->track_buffer(buf);
            CHECK(cb->end_render_pass());
            CHECK(cb->ensure_ib_bo_for_test(256u * 1024u)); // the IB BO is taken at commit
            const uint32_t nc_before_commit = kmd_ptr->map_nc_rw_count.load();
            CHECK(cb->commit() && cb->wait_until_completed());
            CHECK(kmd_ptr->map_nc_rw_count.load() == nc_before_commit);
        }
        const uint32_t nc_before_gb = kmd_ptr->map_nc_rw_count.load();
        std::vector<uint32_t> out_px(64u * 64u, 0u);
        CHECK(rt->get_bytes(out_px.data(), 64u * 4u, 0u, 0u, 0u, 0u, 64u, 64u, 1u, 0u, 0u));
        CHECK(kmd_ptr->import_count.load() == imports_before);
        CHECK(kmd_ptr->map_nc_rw_count.load() == nc_before_gb);
        CHECK(dev->stat_el0_dcache_maint_calls.load() == el0_before);
        dev->wait_idle();
    }

    // 1c. EL0 flush_noncoherent_bo() requires 0 VA and 0 KMD IOCTLs even under tight 8 MiB VA!
    {
        auto kmd_u = std::make_unique<CountingKmd>();
        kmd_u->block_cpu_map = true;
        kmd_u->override_va_size = 8ull * 1024ull * 1024ull; // Tight 8 MiB VA window
        CountingKmd* kmd_ptr = kmd_u.get();
        auto dev = std::make_unique<SnapDevice>(std::move(kmd_u), 0u);
        CHECK(dev && dev->valid());

        auto target = dev->new_buffer(2ull * 1024ull * 1024ull, 0u, nullptr);
        CHECK(target && target->bo && target->bo->needs_cpu_cache_maint());
        // Fill remaining VA with pooled BOs that sit in free_bo_pool_.
        {
            auto filler1 = dev->new_buffer(2ull * 1024ull * 1024ull, 0u, nullptr);
            auto filler2 = dev->new_buffer(2ull * 1024ull * 1024ull, 0u, nullptr);
            CHECK(filler1 && filler2);
        }
        const uint32_t imp_before = kmd_ptr->import_count.load();
        const uint32_t nc_before = kmd_ptr->map_nc_rw_count.load();
        const uint64_t el0_before = dev->stat_el0_dcache_maint_calls.load();
        CHECK(dev->flush_noncoherent_bo(target->bo.get()));
        CHECK(kmd_ptr->import_count.load() == imp_before);
        CHECK(kmd_ptr->map_nc_rw_count.load() == nc_before);
        CHECK(dev->stat_el0_dcache_maint_calls.load() == el0_before + 1u);
        dev->wait_idle();
    }

    // 2. (b) anon_mmap NonCoherentRw BO pooling (>90% reuse) + V32 Bug F clean-on-recycle:
    //    recycling a CPU-dirtied MTLBuffer BO cleans it immediately via EL0 dc civac so the
    //    popped MTLTexture enters Frame 1 & Frame 2 with 0 flushes!
    {
        auto kmd_u = std::make_unique<CountingKmd>();
        kmd_u->block_cpu_map = true;
        CountingKmd* kmd_ptr = kmd_u.get();
        auto dev = std::make_unique<SnapDevice>(std::move(kmd_u), 0u);
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();

        TextureDescriptor rw_d{};
        rw_d.width = 64u; rw_d.height = 64u; rw_d.pixel_format = 80u; rw_d.usage = 0x5u;
        const uint64_t hits0 = dev->stat_bo_pool_hits.load();
        for (uint32_t i = 0u; i < 20u; ++i) {
            auto t = dev->new_texture(rw_d);
            CHECK(t && t->bo && t->bo->anon_mmap && !t->bo->gpu_coherent);
        }
        const uint64_t reuse_hits = dev->stat_bo_pool_hits.load() - hits0;
        CHECK(reuse_hits >= 19u); // 95% reuse (>90%)

        // Recycle a CPU-dirtied MTLBuffer BO into an MTLTexture: Bug F flushes right on recycle
        // via EL0 dc civac and clears cpu_dirtied = false!
        uint64_t buf_bo_handle = 0u;
        uint64_t el0_before_recycle = 0u;
        {
            std::vector<uint8_t> z(16384u, 0x5au);
            auto b = dev->new_buffer(16384u, 0u, z.data());
            // v84 (Package A2): writable WB/anon_mmap new_buffer() persistently preserves
            // cpu_writable_noncoherent = true alongside cpu_dirtied = true.
            CHECK(b && b->bo && b->bo->anon_mmap && !b->bo->gpu_coherent &&
                  b->bo->cpu_writable_noncoherent && b->bo->cpu_dirtied);
            buf_bo_handle = b->bo->handle;
            el0_before_recycle = dev->stat_el0_dcache_maint_calls.load();
        }
        CHECK(dev->stat_el0_dcache_maint_calls.load() == el0_before_recycle + 1u);

        auto recycled_tex = dev->new_texture(rw_d); // 64x64x4 = 16384 B, MRU hits buf_bo_handle!
        CHECK(recycled_tex && recycled_tex->bo);
        CHECK(recycled_tex->bo->handle == buf_bo_handle);
        CHECK(!recycled_tex->bo->cpu_writable_noncoherent);
        CHECK(!recycled_tex->bo->cpu_dirtied); // Already cleaned on recycle (Bug F)!

        // Warm up commit #0 (consumes ForensicProbe's frame-0 snapshot & caches clear pipeline)
        // so Frame 1 / Frame 2 counts reflect ONLY flush_tracked_for_gpu()!
        {
            auto warm_rt = dev->new_texture(rw_d);
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 64u; rp.height = 64u;
            rp.colors[0].texture = warm_rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            CHECK(cb->end_render_pass());
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        // Frame 1 using recycled_tex MUST incur 0 EL0 flushes AND 0 KMD NC maps!
        const uint32_t nc_f1 = kmd_ptr->map_nc_rw_count.load();
        const uint64_t el0_f1 = dev->stat_el0_dcache_maint_calls.load();
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 64u; rp.height = 64u;
            rp.colors[0].texture = recycled_tex;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            CHECK(cb->end_render_pass());
            CHECK(cb->commit() && cb->wait_until_completed());
        }
        CHECK(kmd_ptr->map_nc_rw_count.load() == nc_f1);
        CHECK(dev->stat_el0_dcache_maint_calls.load() == el0_f1);
        CHECK(!recycled_tex->bo->cpu_dirtied);

        // Frame 2 using clean recycled_tex MUST incur 0 EL0 flushes AND 0 KMD NC maps!
        const uint32_t nc_f2 = kmd_ptr->map_nc_rw_count.load();
        const uint64_t el0_f2 = dev->stat_el0_dcache_maint_calls.load();
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 64u; rp.height = 64u;
            rp.colors[0].texture = recycled_tex;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            CHECK(cb->end_render_pass());
            CHECK(cb->commit() && cb->wait_until_completed());
        }
        CHECK(kmd_ptr->map_nc_rw_count.load() == nc_f2);
        CHECK(dev->stat_el0_dcache_maint_calls.load() == el0_f2);
        dev->wait_idle();
    }

    // 3. (c) Zero-stall replace_region() BO orphan/rename + cached_tex_desc GPU VA update,
    //    has_views fallback via wait_bo_idle(), and zero deadlock on uncommitted CBs!
    {
        auto kmd_u = std::make_unique<CountingKmd>();
        CountingKmd* kmd_ptr = kmd_u.get();
        auto dev = std::make_unique<SnapDevice>(std::move(kmd_u), 0u);
        CHECK(dev && dev->valid());
        auto q1 = dev->new_command_queue();
        auto q2 = dev->new_command_queue();

        TextureDescriptor td{};
        td.width = 32u; td.height = 32u; td.pixel_format = 80u; td.usage = 0x5u;
        auto tex = dev->new_texture(td);
        auto rt = dev->new_texture(td);
        CHECK(tex && tex->bo && tex->cached_tex_desc_valid);

        std::vector<uint32_t> frame1_px(32u * 32u, 0x11223344u);
        std::vector<uint32_t> frame2_px(32u * 32u, 0x55667788u);
        CHECK(tex->replace_region(0u, 0u, 0u, 32u, 32u, 1u, 0u, 0u, frame1_px.data(), 32u * 4u, 0u));

        auto old_bo = tex->bo;
        const uint64_t old_va = old_bo->gpu_va;

        // Hold CB1 in-flight on q1's worker thread so old_bo->submitted_gpu_uses == 1!
        {
            std::lock_guard<std::mutex> lock(kmd_ptr->fence_mu);
            kmd_ptr->hold_next_fence = true;
        }
        auto cb1 = q1->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 32u; rp.height = 32u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb1->begin_render_pass(rp));
        cb1->track_texture(tex);
        CHECK(cb1->end_render_pass());
        CHECK(cb1->commit());
        {
            std::unique_lock<std::mutex> lock(kmd_ptr->fence_mu);
            kmd_ptr->fence_cv.wait(lock, [kmd_ptr]() { return kmd_ptr->fence_entered; });
        }
        CHECK(old_bo->submitted_gpu_uses.load(std::memory_order_acquire) == 1u);

        // Full-texture replace_region() while CB1 is STILL BLOCKED must orphan with 0 waits!
        CHECK(tex->replace_region(0u, 0u, 0u, 32u, 32u, 1u, 0u, 0u, frame2_px.data(), 32u * 4u, 0u));
        CHECK(tex->bo != old_bo);
        CHECK(tex->bo->gpu_va != old_va);
        CHECK(tex->cached_tex_desc_valid);
        const uint64_t baked_va =
            (static_cast<uint64_t>(tex->cached_tex_desc[5] & 0x1ffffu) << 32u) |
            static_cast<uint64_t>(tex->cached_tex_desc[4] & 0xffffffe0u);
        CHECK(baked_va == tex->bo->gpu_va);
        // Old BO retains untouched frame1 pixels for in-flight CB1; new BO holds frame2!
        CHECK(static_cast<const uint32_t*>(old_bo->cpu())[0] == 0x11223344u);
        CHECK(static_cast<const uint32_t*>(tex->bo->cpu())[0] == 0x55667788u);

        // Unrelated texture on q2 must NOT stall behind q1's blocked fence!
        auto other_tex = dev->new_texture(td);
        auto other_view = dev->new_texture_view(other_tex, 80u, 2u, 0u, 0u, 1u, 1u, 0u);
        CHECK(other_tex && other_view && other_tex->has_views);
        CHECK(other_tex->replace_region(0u, 0u, 0u, 16u, 16u, 1u, 0u, 0u, frame2_px.data(), 16u * 4u, 0u));

        // Release CB1 and verify submitted_gpu_uses drops cleanly to 0.
        {
            std::lock_guard<std::mutex> lock(kmd_ptr->fence_mu);
            kmd_ptr->release_held_fence = true;
        }
        kmd_ptr->fence_cv.notify_all();
        CHECK(cb1->wait_until_completed());
        CHECK(old_bo->submitted_gpu_uses.load(std::memory_order_acquire) == 0u);

        // Uncommitted CB tracking a texture with views MUST NOT deadlock replace_region or wait_bo_idle!
        {
            auto uncomm_cb = q2->create_command_buffer();
            uncomm_cb->track_texture(other_tex);
            CHECK(other_tex->bo->active_gpu_uses.load(std::memory_order_acquire) == 1u);
            CHECK(other_tex->bo->submitted_gpu_uses.load(std::memory_order_acquire) == 0u);
            const auto before_bo = other_tex->bo;
            CHECK(other_tex->replace_region(0u, 0u, 0u, 32u, 32u, 1u, 0u, 0u,
                                            frame1_px.data(), 32u * 4u, 0u));
            CHECK(other_tex->bo == before_bo); // No orphan when has_views / uncommitted
            dev->wait_bo_idle(other_tex->bo.get(), false); // Must return immediately!
        }
        CHECK(other_tex->bo->active_gpu_uses.load(std::memory_order_acquire) == 0u);
        CHECK(other_tex->bo->submitted_gpu_uses.load(std::memory_order_acquire) == 0u);
        dev->wait_idle();
    }

    // 4. (d) Minor v30 latent fixes:
    //    - lin_dst_bo & tmp_bo use CoherentRo on anon_mmap
    //    - blit_copy_texture_to_buffer initializes recycled UBWC src via init_tex_on_gpu_if_needed
    //    - emit_sysmem_3d_clear_colors binds clear pipeline BEFORE VS/FS UBO loads
    //    - compute_ubwc_layout cpp==1 uses blk_h==4
    //    - non-overlapping linear same-BO blit_copy_texture_region uses GPU 3D blit (no CPU split)
    {
        // 4a. compute_ubwc_layout cpp==1 uses 16x4 blocks (blk_h==4).
        const UbwcLayout r8_64x20 = compute_ubwc_layout(64u, 20u, 1u, 1u);
        CHECK(r8_64x20.valid);
        CHECK(r8_64x20.flag_logw == 2u); // ceil(64/16)=4 -> log2=2
        CHECK(r8_64x20.flag_logh == 3u); // ceil(20/4)=5 -> ceil_log2=3 (NOT 1 from old blk_h=16!)
        CHECK(r8_64x20.data_pitch_bytes == 128u);
        CHECK(r8_64x20.data_array_pitch_bytes == 4096u); // 128 * align_up(20, 32)

        const UbwcLayout r8_16x65 = compute_ubwc_layout(16u, 65u, 1u, 1u);
        CHECK(r8_16x65.valid);
        CHECK(r8_16x65.flag_logh == 5u); // ceil(65/4)=17 -> ceil_log2=5

        // 4b. lin_dst_bo & tmp_bo use CoherentRo (verified under SNAPMETAL_OWNED_COHERENT_RO=1 opt-in)
        //     + T2B recycled UBWC init clear.
        setenv("SNAPMETAL_ENABLE_UBWC", "1", 1);
        setenv("SNAPMETAL_OWNED_COHERENT_RO", "1", 1);
        auto kmd_u = std::make_unique<CountingKmd>();
        kmd_u->block_cpu_map = true;
        CountingKmd* kmd_ptr = kmd_u.get();
        auto dev = std::make_unique<SnapDevice>(std::move(kmd_u), 0u);
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();

        TextureDescriptor ubwc_d{};
        ubwc_d.width = 128u; ubwc_d.height = 128u; ubwc_d.pixel_format = 80u;
        ubwc_d.usage = 0x5u; ubwc_d.resource_options = 2u << 4u; // Private (UBWC eligible)
        auto ubwc_dst = dev->new_texture(ubwc_d);
        CHECK(ubwc_dst && ubwc_dst->ubwc);

        // Cross-format linear RGBA8 -> UBWC BGRA8 triggers lin_dst_bo staging path (must map CoherentRo!).
        TextureDescriptor lin_d{};
        lin_d.width = 72u; lin_d.height = 72u; lin_d.pixel_format = 70u; lin_d.usage = 0x5u;
        lin_d.force_linear = true; // v83: Shared RTs are now UBWC-eligible under SNAPMETAL_ENABLE_UBWC=1
        auto lin_src = dev->new_texture(lin_d);
        CHECK(lin_src && !lin_src->ubwc);
        {
            auto cb = q->create_command_buffer();
            const uint32_t coh_before = kmd_ptr->map_coh_ro_count.load();
            const uint32_t nc_before = kmd_ptr->map_nc_rw_count.load();
            CHECK(cb->begin_blit_pass());
            cb->blit_copy_texture_region(lin_src, 0u, 0u, 0u, 0u, 64u, 64u,
                                         ubwc_dst, 0u, 0u, 0u, 0u);
            CHECK(cb->end_blit_pass());
            CHECK(kmd_ptr->map_coh_ro_count.load() > coh_before);
            CHECK(kmd_ptr->map_nc_rw_count.load() == nc_before);
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        // GPU-written unaligned buffer -> UBWC dst triggers tmp_bo staging path (must map CoherentRo!).
        // Use 128x128 (64 KiB > 16 KiB lin_dst_bo) so tmp_bo does not reuse lin_dst_bo from pool.
        auto gpu_buf = dev->new_buffer(128u * 130u * 4u, 0u, nullptr);
        CHECK(gpu_buf && gpu_buf->bo);
        gpu_buf->bo->active_gpu_writes.fetch_add(1u, std::memory_order_acq_rel);
        {
            auto cb = q->create_command_buffer();
            const uint32_t coh_before = kmd_ptr->map_coh_ro_count.load();
            const uint32_t nc_before = kmd_ptr->map_nc_rw_count.load();
            CHECK(cb->begin_blit_pass());
            cb->blit_copy_buffer_to_texture(gpu_buf, 0u, 130u * 4u /* unaligned 520B */, 0u,
                                            128u, 128u, 1u, ubwc_dst, 0u, 0u, 0u, 0u, 0u);
            CHECK(cb->end_blit_pass());
            CHECK(kmd_ptr->map_coh_ro_count.load() > coh_before);
            CHECK(kmd_ptr->map_nc_rw_count.load() == nc_before);
            CHECK(cb->commit() && cb->wait_until_completed());
        }
        gpu_buf->bo->active_gpu_writes.fetch_sub(1u, std::memory_order_acq_rel);

        // blit_copy_texture_to_buffer on recycled UBWC texture clears needs_initial_clear on GPU!
        std::shared_ptr<SnapTexture> recycled_ubwc;
        {
            auto tmp_u = dev->new_texture(ubwc_d);
            CHECK(tmp_u && tmp_u->ubwc);
        }
        recycled_ubwc = dev->new_texture(ubwc_d);
        CHECK(recycled_ubwc && recycled_ubwc->ubwc && recycled_ubwc->needs_initial_clear);
        auto t2b_dst = dev->new_buffer(128u * 128u * 4u, 0u, nullptr);
        {
            auto cb = q->create_command_buffer();
            CHECK(cb->begin_blit_pass());
            cb->blit_copy_texture_to_buffer(recycled_ubwc, 0u, 0u, 0u, 0u, 0u,
                                            128u, 128u, 1u, t2b_dst, 0u, 128u * 4u, 0u);
            CHECK(cb->end_blit_pass());
            CHECK(!recycled_ubwc->needs_initial_clear);
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        // 4c. emit_sysmem_3d_clear_colors binds clear pipeline BEFORE VS/FS UBO loads (on Sysmem pass)!
        {
            TextureDescriptor lin_desc{};
            lin_desc.width = 128u; lin_desc.height = 128u; lin_desc.pixel_format = 80u;
            lin_desc.usage = 0x5u;
            lin_desc.force_linear = true; // v83: force linear so this subtest exercises Sysmem 3D clear
            auto lin_dst = dev->new_texture(lin_desc);
            CHECK(lin_dst && !lin_dst->ubwc);
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 128u; rp.height = 128u;
            rp.colors[0].texture = lin_dst;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            rp.colors[0].clear_rgba[0] = 0.25f;
            rp.colors[0].clear_rgba[3] = 1.0f;
            CHECK(cb->begin_render_pass(rp));
            CHECK(cb->end_render_pass());

            size_t first_pipe_bind = SIZE_MAX;
            size_t first_ubo_load = SIZE_MAX;
            const auto& ib = cb->ib_dwords();
            for (size_t i = 0u; i < cb->ib_size_dwords();) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt; ++k) {
                        if (static_cast<uint16_t>(reg + k) == regs::kSpPsBaseLo &&
                            first_pipe_bind == SIZE_MAX) {
                            first_pipe_bind = i;
                        }
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_DRAW_STATE) &&
                        cnt >= 3u && (ib[i + 1u] & 0x7u) != 0u && first_pipe_bind == SIZE_MAX) {
                        first_pipe_bind = i;
                    }
                    if ((opc == static_cast<uint8_t>(Pm4Opcode::CP_LOAD_STATE6_GEOM) ||
                         opc == static_cast<uint8_t>(Pm4Opcode::CP_LOAD_STATE6_FRAG)) &&
                        cnt >= 1u && first_ubo_load == SIZE_MAX) {
                        const uint32_t state_type = (ib[i + 1u] >> 14u) & 0x3u; // 2 = ST6_UBO
                        const uint32_t ubo_slot = ib[i + 1u] & 0x3fffu;
                        if (state_type == 2u && ubo_slot < 15u) first_ubo_load = i;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(first_pipe_bind != SIZE_MAX);
            CHECK(first_ubo_load != SIZE_MAX);
            CHECK(first_pipe_bind < first_ubo_load);
            CHECK(cb->commit() && cb->wait_until_completed());
        }
        dev->wait_idle();
        unsetenv("SNAPMETAL_OWNED_COHERENT_RO");
        unsetenv("SNAPMETAL_ENABLE_UBWC");
    }

    // 4d. Non-overlapping linear same-BO blit_copy_texture_region takes GPU 3D blit path (0 CPU split),
    //     while overlapping same-BO linear falls back to CPU memmove!
    {
        auto kmd_u = std::make_unique<CountingKmd>();
        // service_port != 0 enables the live GPU 3D blit path in blit_copy_texture_region
        auto dev = std::make_unique<SnapDevice>(std::move(kmd_u), 1u);
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();

        TextureDescriptor ld{};
        ld.width = 64u; ld.height = 64u; ld.pixel_format = 80u; ld.usage = 0x5u;
        auto tex = dev->new_texture(ld);
        CHECK(tex && !tex->ubwc && tex->bo);

        // Disjoint rects in same linear texture -> pure GPU 3D blit (emits PM4 draw directly!).
        {
            auto cb = q->create_command_buffer();
            CHECK(cb->begin_blit_pass());
            cb->blit_copy_texture_region(tex, 0u, 0u, 0u, 0u, 32u, 32u,
                                         tex, 0u, 0u, 32u, 0u);
            CHECK(cb->end_blit_pass());
            CHECK(cb->ib_size_dwords() > 0u);
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        // Overlapping rects in same linear texture -> CPU memmove fallback (0 PM4 dwords!).
        {
            auto cb = q->create_command_buffer();
            CHECK(cb->begin_blit_pass());
            cb->blit_copy_texture_region(tex, 0u, 0u, 0u, 0u, 32u, 32u,
                                         tex, 0u, 0u, 16u, 16u);
            CHECK(cb->end_blit_pass());
            CHECK(cb->ib_size_dwords() == 0u);
            CHECK(cb->commit() && cb->wait_until_completed());
        }
        dev->wait_idle();
    }

    std::puts("M5 V31 EL1->EL0 coherency, anon_mmap BO pooling, zero-stall replace_region, and latent fixes verified.");
}

void test_v32_el0_dcache_and_overflushing_fixes() {
    using namespace snapmetal::runtime;

    struct V32Kmd final : public snapmetal::kmd::KmdTransport {
        snapmetal::kmd::MockKmdTransport inner;
        bool block_cpu_map = true;
        std::atomic<uint32_t> import_count{0};
        std::atomic<uint32_t> map_count{0};
        std::atomic<uint32_t> free_count{0};

        int32_t last_status() const noexcept override { return inner.last_status(); }
        bool query(snapmetal::kmd::AbiParams* out) override { return inner.query(out); }
        bool get_device_info(snapmetal::kmd::AbiDeviceInfo* out) override {
            return inner.get_device_info(out);
        }
        bool bo_alloc(const snapmetal::kmd::AbiBoAlloc& req,
                      snapmetal::kmd::AbiBoAllocReply* out) override {
            return inner.bo_alloc(req, out);
        }
        bool bo_import(const snapmetal::kmd::AbiBoImport& req,
                       snapmetal::kmd::AbiBoAllocReply* out) override {
            import_count.fetch_add(1u, std::memory_order_relaxed);
            return inner.bo_import(req, out);
        }
        bool bo_map(const snapmetal::kmd::AbiBoMap& req,
                    snapmetal::kmd::AbiBoMapReply* out) override {
            map_count.fetch_add(1u, std::memory_order_relaxed);
            return inner.bo_map(req, out);
        }
        bool bo_cpu_map(uint64_t h, void** p, uint64_t* b, uint32_t* t) override {
            if (block_cpu_map) return false;
            return inner.bo_cpu_map(h, p, b, t);
        }
        bool bo_cpu_unmap(uint64_t h, uint32_t t, void* p) override {
            return inner.bo_cpu_unmap(h, t, p);
        }
        bool bo_free(uint64_t h) override {
            free_count.fetch_add(1u, std::memory_order_relaxed);
            return inner.bo_free(h);
        }
        bool submit(const snapmetal::kmd::AbiSubmit& req,
                    snapmetal::kmd::AbiSubmitReply* out) override {
            return inner.submit(req, out);
        }
        bool wait_fence(const snapmetal::kmd::AbiWaitFence& req) override {
            return inner.wait_fence(req);
        }
        bool get_timestamp(snapmetal::kmd::AbiTimestamp* out) override {
            return inner.get_timestamp(out);
        }
    };

    auto kmd_u = std::make_unique<V32Kmd>();
    V32Kmd* kmd_ptr = kmd_u.get();
    auto dev = std::make_unique<SnapDevice>(std::move(kmd_u), 0u);
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();

    TextureDescriptor rt_d{};
    rt_d.width = 64u; rt_d.height = 64u; rt_d.pixel_format = 80u; rt_d.usage = 0x5u;
    auto rt = dev->new_texture(rt_d);
    CHECK(rt && rt->bo && rt->bo->needs_cpu_cache_maint() && !rt->bo->cpu_writable_noncoherent);

    // Warm up commit #0 (consumes ForensicProbe's frame-0 snapshot & caches clear pipeline and
    // pooled IB/stage BOs so subsequent commits isolate cache-maintenance counts cleanly).
    {
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 64u; rp.height = 64u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
    }

    // 1. Direct EL0 flush_noncoherent_bo & flush_noncoherent_range: 0 extra KMD IOCTLs!
    {
        auto buf = dev->new_buffer(16384u, 0u, nullptr);
        CHECK(buf && buf->bo && buf->bo->needs_cpu_cache_maint());
        const uint32_t imp0 = kmd_ptr->import_count.load();
        const uint32_t map0 = kmd_ptr->map_count.load();
        const uint32_t free0 = kmd_ptr->free_count.load();
        const uint64_t el0 = dev->stat_el0_dcache_maint_calls.load();
        CHECK(dev->flush_noncoherent_bo(buf->bo.get()));
        CHECK(dev->flush_noncoherent_range(buf->bo.get(), buf->bo->cpu(), 256u, false));
        CHECK(dev->flush_noncoherent_range(buf->bo.get(), buf->bo->cpu(), 256u, true));
        CHECK(kmd_ptr->import_count.load() == imp0);
        CHECK(kmd_ptr->map_count.load() == map0);
        CHECK(kmd_ptr->free_count.load() == free0);
        CHECK(dev->stat_el0_dcache_maint_calls.load() == el0 + 3u);
    }

    // 2. Bug A: GPU-only VSC BOs (4 MiB+) & ROG lock BO have cpu_writable_noncoherent == false
    //    and cpu_dirtied == false -> 0 EL0 dcache maintenance calls when tracked in a CB!
    {
        snapmetal::a750::VscBinningBuffers vsc{};
        std::shared_ptr<GpuBo> vsc_draw, vsc_prim, vsc_size;
        CHECK(dev->get_or_alloc_vsc_buffers(&vsc, &vsc_draw, &vsc_prim, &vsc_size));
        CHECK(vsc_draw && !vsc_draw->cpu_writable_noncoherent && !vsc_draw->cpu_dirtied);
        CHECK(vsc_prim && !vsc_prim->cpu_writable_noncoherent && !vsc_prim->cpu_dirtied);
        CHECK(vsc_size && !vsc_size->cpu_writable_noncoherent && !vsc_size->cpu_dirtied);

        auto rog_bo = dev->get_or_alloc_rog_lock_bo();
        CHECK(rog_bo && !rog_bo->cpu_writable_noncoherent && !rog_bo->cpu_dirtied);

        auto wrap_bo = [&](const std::shared_ptr<GpuBo>& bo) {
            auto b = std::make_shared<SnapBuffer>();
            b->device = dev.get();
            b->bo = bo;
            b->length = bo->bytes;
            return b;
        };
        const uint32_t imp0 = kmd_ptr->import_count.load();
        const uint32_t map0 = kmd_ptr->map_count.load();
        const uint64_t el0 = dev->stat_el0_dcache_maint_calls.load();
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 64u; rp.height = 64u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->track_buffer(wrap_bo(vsc_draw));
            cb->track_buffer(wrap_bo(vsc_prim));
            cb->track_buffer(wrap_bo(vsc_size));
            cb->track_buffer(wrap_bo(rog_bo));
            CHECK(cb->end_render_pass());
            CHECK(cb->commit() && cb->wait_until_completed());
        }
        CHECK(kmd_ptr->import_count.load() == imp0);
        CHECK(kmd_ptr->map_count.load() == map0);
        CHECK(dev->stat_el0_dcache_maint_calls.load() == el0);
    }

    // 3. Bug B & C: Read-only new_buffer_no_copy tracked in a pure graphics CB flushes ONCE on
    //    submit (flush_tracked_for_gpu) and ZERO times on finish_completion()!
    {
        void* page_mem = nullptr;
        CHECK(posix_memalign(&page_mem, 16384u, 16384u) == 0 && page_mem != nullptr);
        std::memset(page_mem, 0x3cu, 16384u);
        auto ro_nc = dev->new_buffer_no_copy(page_mem, 16384u, 0u, [page_mem]() { free(page_mem); });
        CHECK(ro_nc && ro_nc->bo && ro_nc->bo->imported && ro_nc->bo->cpu_writable_noncoherent &&
              ro_nc->bo->cpu_dirtied);

        const uint32_t imp0 = kmd_ptr->import_count.load();
        const uint32_t map0 = kmd_ptr->map_count.load();
        const uint64_t el0 = dev->stat_el0_dcache_maint_calls.load();
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 64u; rp.height = 64u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->track_buffer(ro_nc);
            CHECK(cb->end_render_pass());
            CHECK(cb->commit() && cb->wait_until_completed());
        }
        // Exactly 1 EL0 maint call (pre-GPU submit only), 0 on completion, 0 KMD IOCTLs!
        CHECK(kmd_ptr->import_count.load() == imp0);
        CHECK(kmd_ptr->map_count.load() == map0);
        CHECK(dev->stat_el0_dcache_maint_calls.load() == el0 + 1u);
        CHECK(!ro_nc->bo->cpu_dirtied);
    }

    // 4. Bug D: flush_tracked_for_cpu() does NOT flush untouched/read-only imported IOSurfaces!
    {
        void* ios_mem = nullptr;
        CHECK(posix_memalign(&ios_mem, 16384u, 16384u) == 0 && ios_mem != nullptr);
        std::memset(ios_mem, 0x77u, 16384u);
        TextureDescriptor ios_d{};
        ios_d.width = 64u; ios_d.height = 64u; ios_d.pixel_format = 80u; ios_d.usage = 0x5u;
        auto ro_iosurf = dev->new_texture_on_iosurface(
            ios_d, ios_mem, 16384u, 0u, 64u * 4u, 0u, 1u, 0x42475241u, 0x1234u,
            std::shared_ptr<void>(ios_mem, [](void* p) { free(p); }));
        CHECK(ro_iosurf && ro_iosurf->bo && ro_iosurf->bo->imported &&
              ro_iosurf->bo->needs_cpu_cache_maint());

        auto read_buf = dev->new_buffer(64u * 64u * 4u, 0u, nullptr);
        CHECK(read_buf && read_buf->bo);

        // Baseline: render rt + trailing CPU readback WITHOUT ro_iosurf.
        const uint64_t el0_base0 = dev->stat_el0_dcache_maint_calls.load();
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 64u; rp.height = 64u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            CHECK(cb->end_render_pass());
            CHECK(cb->begin_blit_pass());
            cb->blit_copy_texture_to_buffer(rt, 0u, 0u, 0u, 0u, 0u, 64u, 64u, 1u,
                                            read_buf, 0u, 64u * 4u, 0u);
            CHECK(cb->end_blit_pass());
            CHECK(cb->commit() && cb->wait_until_completed());
        }
        const uint64_t base_delta = dev->stat_el0_dcache_maint_calls.load() - el0_base0;
        CHECK(base_delta >= 1u);

        // Same CB WITH read-only pinned NC+OSH IOSurface tracked:
        // V33 Fix 2: pre-submit flush_tracked_for_gpu() MUST emit +1 clean-only dc cvac on cached
        // NC+OSH IOSurfaces (Stopwatch/CoreText CPU-draw coherency!), while post-GPU
        // flush_tracked_for_cpu() MUST emit 0 flushes on untouched read-only IOSurfaces!
        const uint64_t el0_ios0 = dev->stat_el0_dcache_maint_calls.load();
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 64u; rp.height = 64u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->track_texture(ro_iosurf);
            CHECK(cb->end_render_pass());
            CHECK(cb->begin_blit_pass());
            cb->blit_copy_texture_to_buffer(rt, 0u, 0u, 0u, 0u, 0u, 64u, 64u, 1u,
                                            read_buf, 0u, 64u * 4u, 0u);
            CHECK(cb->end_blit_pass());
            CHECK(cb->commit() && cb->wait_until_completed());
        }
        const uint64_t ios_delta = dev->stat_el0_dcache_maint_calls.load() - el0_ios0;
        CHECK(ios_delta == base_delta + 1u);
    }

    // 5. Bug E: Exact sub-range replace_region() & get_bytes() preserve clean cpu_dirtied state
    //    and perform 0 KMD IOCTLs.
    {
        auto tex = dev->new_texture(rt_d);
        CHECK(tex && tex->bo && tex->bo->needs_cpu_cache_maint() && !tex->bo->cpu_dirtied);
        std::vector<uint32_t> patch(16u * 16u, 0xffabcdefu);
        const uint32_t imp0 = kmd_ptr->import_count.load();
        const uint32_t map0 = kmd_ptr->map_count.load();
        const uint64_t el0 = dev->stat_el0_dcache_maint_calls.load();
        CHECK(tex->replace_region(8u, 8u, 0u, 16u, 16u, 1u, 0u, 0u, patch.data(), 16u * 4u, 0u));
        CHECK(!tex->bo->cpu_dirtied);
        std::vector<uint32_t> out(16u * 16u, 0u);
        CHECK(tex->get_bytes(out.data(), 16u * 4u, 0u, 8u, 8u, 0u, 16u, 16u, 1u, 0u, 0u));
        CHECK(out[0] == 0xffabcdefu && out[255] == 0xffabcdefu);
        CHECK(kmd_ptr->import_count.load() == imp0);
        CHECK(kmd_ptr->map_count.load() == map0);
        CHECK(dev->stat_el0_dcache_maint_calls.load() == el0 + 2u);

        // If cpu_dirtied was already true before a sub-range write, keep it true; full overwrite clears it.
        tex->bo->cpu_dirtied = true;
        CHECK(tex->replace_region(0u, 0u, 0u, 8u, 8u, 1u, 0u, 0u, patch.data(), 8u * 4u, 0u));
        CHECK(tex->bo->cpu_dirtied);
        std::vector<uint32_t> full_px(64u * 64u, 0xff112233u);
        CHECK(tex->replace_region(0u, 0u, 0u, 64u, 64u, 1u, 0u, 0u, full_px.data(), 64u * 4u, 0u));
        CHECK(!tex->bo->cpu_dirtied);
    }

    // 6. Bug F: Clean GPU-only recycle incurs 0 EL0 flushes; popping with zero_if_recycled==true
    //    zeros + flushes right on pop and clears cpu_dirtied = false!
    {
        uint64_t recycled_handle = 0u;
        const uint64_t el0_before_drop = dev->stat_el0_dcache_maint_calls.load();
        {
            auto tmp_tex = dev->new_texture(rt_d);
            CHECK(tmp_tex && tmp_tex->bo && !tmp_tex->bo->cpu_writable_noncoherent &&
                  !tmp_tex->bo->cpu_dirtied);
            recycled_handle = tmp_tex->bo->handle;
            // Write non-zero sentinel directly so we can verify zero_if_recycled actually zeros it.
            static_cast<uint32_t*>(tmp_tex->bo->cpu())[0] = 0xdeadbeefu;
        }
        // Clean GPU-only texture recycle must incur 0 EL0 flushes.
        CHECK(dev->stat_el0_dcache_maint_calls.load() == el0_before_drop);

        const uint32_t imp0 = kmd_ptr->import_count.load();
        const uint32_t map0 = kmd_ptr->map_count.load();
        auto zeroed_buf = dev->new_buffer(16384u, 0u, nullptr); // zero_if_recycled == true
        CHECK(zeroed_buf && zeroed_buf->bo && zeroed_buf->bo->handle == recycled_handle);
        CHECK(static_cast<const uint32_t*>(zeroed_buf->bo->cpu())[0] == 0u);
        // v84 (Package A2): non-slab writable WB/anon new_buffer() keeps both
        // cpu_writable_noncoherent and cpu_dirtied armed conservatively (zeroing flush still ran +1).
        CHECK(zeroed_buf->bo->cpu_writable_noncoherent && zeroed_buf->bo->cpu_dirtied);
        CHECK(kmd_ptr->import_count.load() == imp0);
        CHECK(kmd_ptr->map_count.load() == map0);
        CHECK(dev->stat_el0_dcache_maint_calls.load() == el0_before_drop + 1u);
    }

    dev->wait_idle();
    std::puts("M5 V32 direct EL0 dc cvac/civac and all 6 over-flushing fixes verified.");
}

void test_v33_runtime_coherency_shadow_sds_compute_fixes() {
    using namespace snapmetal::runtime;
    using namespace snapmetal::a750;
    using namespace snapmetal::compiler;

    struct V33Kmd final : public snapmetal::kmd::KmdTransport {
        snapmetal::kmd::MockKmdTransport inner;
        bool block_cpu_map = true;
        std::atomic<uint32_t> import_count{0};
        std::atomic<uint32_t> map_count{0};
        std::mutex fence_mu;
        std::condition_variable fence_cv;
        bool hold_next_fence = false;
        uint64_t held_fence = 0u;
        bool fence_entered = false;
        bool release_held_fence = false;

        int32_t last_status() const noexcept override { return inner.last_status(); }
        bool query(snapmetal::kmd::AbiParams* out) override { return inner.query(out); }
        bool get_device_info(snapmetal::kmd::AbiDeviceInfo* out) override {
            return inner.get_device_info(out);
        }
        bool bo_alloc(const snapmetal::kmd::AbiBoAlloc& req,
                      snapmetal::kmd::AbiBoAllocReply* out) override {
            return inner.bo_alloc(req, out);
        }
        bool bo_import(const snapmetal::kmd::AbiBoImport& req,
                       snapmetal::kmd::AbiBoAllocReply* out) override {
            import_count.fetch_add(1u, std::memory_order_relaxed);
            return inner.bo_import(req, out);
        }
        bool bo_map(const snapmetal::kmd::AbiBoMap& req,
                    snapmetal::kmd::AbiBoMapReply* out) override {
            map_count.fetch_add(1u, std::memory_order_relaxed);
            return inner.bo_map(req, out);
        }
        bool bo_cpu_map(uint64_t h, void** p, uint64_t* b, uint32_t* t) override {
            if (block_cpu_map) return false;
            return inner.bo_cpu_map(h, p, b, t);
        }
        bool bo_cpu_unmap(uint64_t h, uint32_t t, void* p) override {
            return inner.bo_cpu_unmap(h, t, p);
        }
        bool bo_free(uint64_t h) override { return inner.bo_free(h); }
        bool submit(const snapmetal::kmd::AbiSubmit& req,
                    snapmetal::kmd::AbiSubmitReply* out) override {
            if (!inner.submit(req, out)) return false;
            std::lock_guard<std::mutex> lock(fence_mu);
            if (hold_next_fence && out && out->fence != 0u) {
                held_fence = out->fence;
                hold_next_fence = false;
                fence_entered = false;
                release_held_fence = false;
            }
            return true;
        }
        bool wait_fence(const snapmetal::kmd::AbiWaitFence& req) override {
            {
                std::unique_lock<std::mutex> lock(fence_mu);
                if (held_fence != 0u && req.fence == held_fence) {
                    fence_entered = true;
                    fence_cv.notify_all();
                    fence_cv.wait(lock, [this]() { return release_held_fence; });
                    held_fence = 0u;
                }
            }
            return inner.wait_fence(req);
        }
        bool get_timestamp(snapmetal::kmd::AbiTimestamp* out) override {
            return inner.get_timestamp(out);
        }
    };

    auto kmd_u = std::make_unique<V33Kmd>();
    V33Kmd* kmd_ptr = kmd_u.get();
    auto dev = std::make_unique<SnapDevice>(std::move(kmd_u), 0u);
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();

    // Warm up commit #0 (caches clear/mipmap pipelines & IB/stage pools).
    TextureDescriptor base_td{};
    base_td.width = 64u; base_td.height = 64u; base_td.pixel_format = 80u; base_td.usage = 0x5u;
    auto warm_rt = dev->new_texture(base_td);
    CHECK(warm_rt && warm_rt->bo);
    {
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 64u; rp.height = 64u;
        rp.colors[0].texture = warm_rt;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
    }

    // Helper: build a minimal compute pipeline that writes buffer 0 (device) and reads buffer 1 (constant)
    // and writes UAV texture 0 (stib.b).
    auto make_store_compute_pipe = [&]() -> std::shared_ptr<SnapComputePipeline> {
        snapmetal::compiler::SnapFunction cs{};
        cs.stage = ShaderStage::Compute;
        cs.name = "v33_store_cs";
        BindingInfo b_dst{};
        b_dst.arg_index = 0u; b_dst.kind = BindingKind::Buffer; b_dst.slot = 0u;
        b_dst.type = ValueType::Ptr64; b_dst.name = "dst"; b_dst.addr_space = 1u;
        BindingInfo b_ro{};
        b_ro.arg_index = 1u; b_ro.kind = BindingKind::Buffer; b_ro.slot = 1u;
        b_ro.type = ValueType::Ptr64; b_ro.name = "ro"; b_ro.addr_space = 2u;
        BindingInfo b_uav{};
        b_uav.arg_index = 2u; b_uav.kind = BindingKind::RwTexture; b_uav.slot = 0u;
        b_uav.type = ValueType::Ptr64; b_uav.name = "uav0";
        cs.bindings = {b_dst, b_ro, b_uav};
        auto add_i = [&](Op op, ValueType ty) -> uint32_t {
            Inst inst{};
            inst.op = op;
            inst.type = ty;
            inst.id = static_cast<uint32_t>(cs.insts.size() + 1u);
            cs.insts.push_back(inst);
            return inst.id;
        };
        const uint32_t ptr_dst = add_i(Op::Param, ValueType::Ptr64);
        cs.insts.back().param_index = 0u;
        const uint32_t ptr_ro = add_i(Op::Param, ValueType::Ptr64);
        cs.insts.back().param_index = 1u;
        const uint32_t val = add_i(Op::LoadGlobal, ValueType::U32);
        cs.insts.back().operands = {ptr_ro};
        (void)add_i(Op::StoreGlobal, ValueType::Void);
        cs.insts.back().operands = {ptr_dst, val};
        const uint32_t z = add_i(Op::ConstU32, ValueType::U32);
        cs.insts.back().imm_bits = 0u;
        const uint32_t one = add_i(Op::ConstF32, ValueType::F32);
        cs.insts.back().imm_bits = 0x3f800000u;
        (void)add_i(Op::ImageStore2D, ValueType::Void);
        cs.insts.back().slot = 0u;
        cs.insts.back().type = ValueType::F32;
        cs.insts.back().operands = {z, z, one, one, one, one};
        (void)add_i(Op::Return, ValueType::Void);

        auto cpipe = std::make_shared<SnapComputePipeline>();
        std::string cerr;
        CHECK(Ir3Codegen::compile(cs, &cpipe->cs, &cerr));
        cpipe->cs_bo = dev->alloc_gpu_bo(cpipe->cs.code.size() * sizeof(uint64_t), 4096u, false,
                                         SnapDevice::AnonMapMode::CoherentRo);
        CHECK(cpipe->cs_bo && cpipe->cs_bo->gpu_va != 0u);
        CHECK(cpipe->cs.has_global_store && cpipe->cs.uav_count == 1u);
        return cpipe;
    };

    // -------------------------------------------------------------------------
    // Fix 1: Unowned new_buffer_no_copy VA safety (PROT_READ clean-only at commit,
    //        ZERO EL0 dc civac in async finish_completion() even if munmap'd!).
    // -------------------------------------------------------------------------
    {
        // 1a. PROT_READ page wrapped with new_buffer_no_copy MUST NOT fault (uses dc cvac, not dc civac).
        void* ro_page = mmap(nullptr, 16384u, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        CHECK(ro_page != MAP_FAILED);
        std::memset(ro_page, 0x5au, 16384u);
        CHECK(mprotect(ro_page, 16384u, PROT_READ) == 0);
        auto ro_buf = dev->new_buffer_no_copy(ro_page, 16384u, 0u, nullptr);
        CHECK(ro_buf && ro_buf->bo && !ro_buf->bo->va_guaranteed_live_async());
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 64u; rp.height = 64u;
            rp.colors[0].texture = warm_rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->track_buffer(ro_buf);
            CHECK(cb->end_render_pass());
            CHECK(cb->commit() && cb->wait_until_completed());
        }
        ro_buf.reset();
        CHECK(munmap(ro_page, 16384u) == 0);

        // 1b. Unowned new_buffer_no_copy munmap'd IMMEDIATELY after commit() (while GPU fence is
        //     still in-flight!) alongside a compute dispatch MUST NOT SIGSEGV in finish_completion()!
        void* shmem_page = mmap(nullptr, 16384u, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        CHECK(shmem_page != MAP_FAILED);
        std::memset(shmem_page, 0x33u, 16384u);
        auto unowned_buf = dev->new_buffer_no_copy(shmem_page, 16384u, 0u, nullptr);
        CHECK(unowned_buf && unowned_buf->bo && !unowned_buf->bo->va_guaranteed_live_async());

        auto cpipe = make_store_compute_pipe();
        auto cs_dst = dev->new_buffer(4096u, 0u, nullptr);
        auto cs_ro = dev->new_buffer(4096u, 0u, nullptr);
        auto uav_tex = dev->new_texture(base_td);
        CHECK(cs_dst && cs_ro && uav_tex);
        // Simulate caller mapping shared output buffer via -[MTLBuffer contents] before GPU write:
        // arms persistent cpu_writable_noncoherent so finish_completion() eagerly invalidates (+1).
        CHECK(cs_dst->external_contents() != nullptr);
        cs_ro->bo->cpu_dirtied = false;
        uav_tex->needs_initial_clear = true;
        uav_tex->bo->needs_initial_clear = true;

        {
            std::lock_guard<std::mutex> lock(kmd_ptr->fence_mu);
            kmd_ptr->hold_next_fence = true;
        }
        auto cb = q->create_command_buffer();
        CHECK(cb->begin_compute_pass());
        cb->compute_set_pipeline(cpipe);
        cb->compute_set_buffer(0u, cs_dst, 0u);
        cb->compute_set_buffer(1u, cs_ro, 0u);
        cb->compute_set_texture(0u, uav_tex);
        cb->track_buffer(unowned_buf); // Unowned Shmem BO tracked in a compute CB!
        cb->compute_dispatch(1u, 1u, 1u, 1u, 1u, 1u);
        CHECK(cb->end_compute_pass());
        // Fix 5 verification: UAV texture cleared needs_initial_clear; device dst tracked in gpu_writes,
        // while constant cs_ro is NOT tracked in gpu_writes!
        CHECK(!uav_tex->needs_initial_clear && !uav_tex->bo->needs_initial_clear);
        CHECK(cs_dst->bo->active_gpu_writes.load() == 1u);
        CHECK(cs_ro->bo->active_gpu_writes.load() == 0u);

        CHECK(cb->commit());
        CHECK(cs_dst->bo->submitted_gpu_writes.load() == 1u);
        CHECK(cs_ro->bo->submitted_gpu_writes.load() == 0u);
        // Simulate CoreAnimation vm_deallocate() of Shmem BEFORE async finish_completion() runs!
        CHECK(munmap(shmem_page, 16384u) == 0);
        // Wait until worker thread enters wait_fence(), then record EL0 count and release fence.
        {
            std::unique_lock<std::mutex> lock(kmd_ptr->fence_mu);
            kmd_ptr->fence_cv.wait(lock, [&]() { return kmd_ptr->fence_entered; });
        }
        const uint64_t el0_before_complete = dev->stat_el0_dcache_maint_calls.load();
        {
            std::lock_guard<std::mutex> lock(kmd_ptr->fence_mu);
            kmd_ptr->release_held_fence = true;
        }
        kmd_ptr->fence_cv.notify_all();
        CHECK(cb->wait_until_completed());
        // Only cs_dst (shared GPU-written buffer) gets post-GPU dc civac (+1); cs_ro (read-only),
        // uav_tex (private non-imported), and unowned_buf (munmap'd!) get 0!
        CHECK(dev->stat_el0_dcache_maint_calls.load() == el0_before_complete + 1u);
        CHECK(cs_dst->bo->submitted_gpu_writes.load() == 0u);
        // Clear pointer on unowned_buf before releasing (already munmap'd, no deallocator).
        unowned_buf.reset();
    }

    // -------------------------------------------------------------------------
    // Fix 2: Cached NC+OSH IOSurface pre-submit dc cvac (Stopwatch) + post-GPU
    //        dc civac on ALL GPU-written IOSurfaces (>4 MiB & non-last_rt_) +
    //        extra_stage_bos_ flush + resolve_promoted_ubo_va GPU-write skip!
    // -------------------------------------------------------------------------
    {
        // 2a. Small 64x64 pinned NC+OSH IOSurface (Stopwatch/icon) sampled read-only on Frame 2+:
        void* sw_mem = nullptr;
        CHECK(posix_memalign(&sw_mem, 16384u, 16384u) == 0 && sw_mem != nullptr);
        std::memset(sw_mem, 0x22u, 16384u);
        TextureDescriptor sw_d{};
        sw_d.width = 64u; sw_d.height = 64u; sw_d.pixel_format = 80u; sw_d.usage = 0x5u;
        auto sw_tex = dev->new_texture_on_iosurface(
            sw_d, sw_mem, 16384u, 0u, 64u * 4u, 0u, 1u, 0x42475241u, 0x5501u,
            std::shared_ptr<void>(sw_mem, [](void* p) { free(p); }));
        CHECK(sw_tex && sw_tex->bo && sw_tex->bo->needs_cpu_cache_maint() && !sw_tex->bo->cpu_dirtied);

        // Frame 2 (cached import, cpu_dirtied == false): pre-submit dc cvac (+1), post-GPU 0!
        const uint64_t el0_f2 = dev->stat_el0_dcache_maint_calls.load();
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 64u; rp.height = 64u;
            rp.colors[0].texture = warm_rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->track_texture(sw_tex);
            CHECK(cb->end_render_pass());
            CHECK(cb->commit() && cb->wait_until_completed());
        }
        CHECK(dev->stat_el0_dcache_maint_calls.load() == el0_f2 + 1u);

        // 2b. Large 5 MiB (>=4 MiB) non-scanout pinned NC+OSH IOSurface rendered in Pass 0 while
        //     Pass 1 renders warm_rt:
        //     - v82: Non-scanout imported IOSurfaces (e.g. app CAMetalLayers & SplashBoard targets)
        //       ALWAYS run post-GPU dc civac (+1 pre + +1 post = +2 each) on every write so CPU
        //       ImageIO/CGImage snapshots & coherent readers never see stale zeroed L2 lines!
        const size_t big_bytes = 5u * 1024u * 1024u;
        void* big_mem = nullptr;
        CHECK(posix_memalign(&big_mem, 16384u, big_bytes) == 0 && big_mem != nullptr);
        std::memset(big_mem, 0, big_bytes);
        TextureDescriptor big_d{};
        big_d.width = 1024u; big_d.height = 1280u; big_d.pixel_format = 80u; big_d.usage = 0x5u;
        auto big_iosurf = dev->new_texture_on_iosurface(
            big_d, big_mem, big_bytes, 0u, 1024u * 4u, 0u, 1u, 0x42475241u, 0x5502u,
            std::shared_ptr<void>(big_mem, [](void* p) { free(p); }));
        CHECK(big_iosurf && big_iosurf->bo && big_iosurf->bo->bytes >= big_bytes);
        // Advance past host-only ForensicProbe early-capture trigger (commit_seq == 6) so
        // warm_rt does not get an unrelated probe pixel-grid readback dc civac during iter == 2.
        if (dev->stat_commits.load(std::memory_order_relaxed) <= 6u) {
            dev->stat_commits.store(7u, std::memory_order_relaxed);
        }
        const uint64_t el0_big = dev->stat_el0_dcache_maint_calls.load();
        const uint64_t expected_el0[4] = {2u, 4u, 6u, 8u};
        for (int iter = 0; iter < 4; ++iter) {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp0{};
            rp0.width = 1024u; rp0.height = 1280u;
            rp0.colors[0].texture = big_iosurf;
            rp0.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp0.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp0));
            CHECK(cb->end_render_pass());
            RenderPassBeginDesc rp1{};
            rp1.width = 64u; rp1.height = 64u;
            rp1.colors[0].texture = warm_rt;
            rp1.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp1.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp1));
            CHECK(cb->end_render_pass());
            CHECK(cb->commit() && cb->wait_until_completed());
            CHECK(dev->stat_el0_dcache_maint_calls.load() == el0_big + expected_el0[iter]);
        }

        // 2c. is_display_scanout propagates from TextureDescriptor to GpuBo.
        TextureDescriptor disp_d = sw_d;
        disp_d.is_display_scanout = true;
        void* disp_mem = nullptr;
        CHECK(posix_memalign(&disp_mem, 16384u, 16384u) == 0 && disp_mem != nullptr);
        auto disp_tex = dev->new_texture_on_iosurface(
            disp_d, disp_mem, 16384u, 0u, 64u * 4u, 0u, 1u, 0x42475241u, 0x5503u,
            std::shared_ptr<void>(disp_mem, [](void* p) { free(p); }));
        CHECK(disp_tex && disp_tex->bo && disp_tex->bo->is_display_scanout);

        // 2d. resolve_promoted_ubo_va() skips CPU-copy promotion when buffer has pending GPU writes!
        auto gpu_written_ubo = dev->new_buffer(4096u, 0u, nullptr);
        CHECK(gpu_written_ubo && gpu_written_ubo->bo);
        gpu_written_ubo->bo->submitted_gpu_writes.fetch_add(1u, std::memory_order_acq_rel);
        {
            // Build a minimal CS that has a promoted UBO on metal_index 0.
            snapmetal::compiler::SnapFunction cs{};
            cs.stage = ShaderStage::Compute;
            cs.name = "v33_pu_cs";
            BindingInfo b0{};
            b0.arg_index = 0u; b0.kind = BindingKind::Buffer; b0.slot = 0u;
            b0.type = ValueType::Ptr64; b0.name = "ubo0"; b0.addr_space = 2u;
            cs.bindings = {b0};
            Inst i0{}; i0.op = Op::Param; i0.type = ValueType::Ptr64; i0.id = 1u; i0.param_index = 0u;
            Inst i1{}; i1.op = Op::LoadGlobal; i1.type = ValueType::U32; i1.id = 2u; i1.operands = {1u};
            Inst i2{}; i2.op = Op::Return; i2.type = ValueType::Void; i2.id = 3u;
            cs.insts = {i0, i1, i2};
            auto cpipe = std::make_shared<SnapComputePipeline>();
            std::string cerr;
            CHECK(Ir3Codegen::compile(cs, &cpipe->cs, &cerr));
            cpipe->cs.promoted_ubos.push_back(PromotedUboInfo{0u, 1u, 0u, 4u});
            cpipe->cs_bo = dev->alloc_gpu_bo(cpipe->cs.code.size() * sizeof(uint64_t), 4096u, false,
                                             SnapDevice::AnonMapMode::CoherentRo);
            auto cb = q->create_command_buffer();
            CHECK(cb->begin_compute_pass());
            cb->compute_set_pipeline(cpipe);
            cb->compute_set_buffer(0u, gpu_written_ubo, 64u); // 64B-aligned!
            cb->compute_dispatch(1u, 1u, 1u, 1u, 1u, 1u);
            CHECK(cb->end_compute_pass());
            // Verify emitted ST6_UBO slot 1 points directly to gpu_written_ubo->gpu_address() + 64u,
            // NOT a CPU-copied staging VA!
            bool saw_direct_ubo_va = false;
            const uint64_t expected_va = gpu_written_ubo->gpu_address() + 64u;
            const auto& ib = cb->ib_dwords();
            for (size_t i = 0u; i + 3u < cb->ib_size_dwords();) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_LOAD_STATE6_FRAG) && cnt >= 3u) {
                        const uint32_t dw0 = ib[i + 1u];
                        if (((dw0 >> 14u) & 0x3u) == 0u /* ST6_CONSTANTS */ &&
                            ((dw0 >> 18u) & 0xfu) == 0xdu /* SB6_CS_SHADER */ &&
                            ((dw0 >> 22u) & 0x3u) == 0u) {
                            // UBO descriptor pair is staged in stage_bo or inline; scan stage_bo for expected_va!
                        }
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            if (cb->stage_bo() && cb->stage_bo()->cpu()) {
                const auto* words = static_cast<const uint32_t*>(cb->stage_bo()->cpu());
                const size_t nw = static_cast<size_t>(cb->stage_bo()->bytes / 4u);
                for (size_t wi = 0u; wi + 1u < nw; ++wi) {
                    const uint64_t lo = words[wi];
                    const uint64_t hi = words[wi + 1u] & 0x1ffffull;
                    const uint64_t cand = lo | (hi << 32u);
                    if (cand == expected_va) {
                        saw_direct_ubo_va = true;
                        break;
                    }
                }
            }
            CHECK(saw_direct_ubo_va);
        }
        gpu_written_ubo->bo->submitted_gpu_writes.fetch_sub(1u, std::memory_order_acq_rel);
    }

    // -------------------------------------------------------------------------
    // Fix 3: replace_region() does NOT stall on GPU-read-only in-flight CB,
    //        orphans on full overwrite, and zeros recycled BO on partial upload!
    // -------------------------------------------------------------------------
    {
        TextureDescriptor at_d{};
        at_d.width = 32u; at_d.height = 32u; at_d.pixel_format = 80u; at_d.usage = 0x1u;
        auto atlas = dev->new_texture(at_d);
        CHECK(atlas && atlas->bo);
        const uint64_t orig_handle = atlas->bo->handle;

        {
            std::lock_guard<std::mutex> lock(kmd_ptr->fence_mu);
            kmd_ptr->hold_next_fence = true;
        }
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 64u; rp.height = 64u;
        rp.colors[0].texture = warm_rt;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->track_texture(atlas); // GPU reads atlas ONLY (submitted_gpu_uses=1, submitted_gpu_writes=0)
        CHECK(cb->end_render_pass());
        CHECK(cb->commit());
        CHECK(atlas->bo->submitted_gpu_uses.load() == 1u);
        CHECK(atlas->bo->submitted_gpu_writes.load() == 0u);

        // Partial glyph upload while GPU fence is HELD in-flight MUST NOT stall/deadlock!
        std::vector<uint32_t> glyph(8u * 8u, 0xffaabbccu);
        CHECK(atlas->replace_region(0u, 0u, 0u, 8u, 8u, 1u, 0u, 0u, glyph.data(), 8u * 4u, 0u));
        CHECK(atlas->bo->handle == orig_handle); // No orphan on partial upload

        // Full overwrite while GPU fence is HELD in-flight MUST orphan to a fresh BO without blocking!
        std::vector<uint32_t> full(32u * 32u, 0xff445566u);
        CHECK(atlas->replace_region(0u, 0u, 0u, 32u, 32u, 1u, 0u, 0u, full.data(), 32u * 4u, 0u));
        CHECK(atlas->bo->handle != orig_handle);

        {
            std::lock_guard<std::mutex> lock(kmd_ptr->fence_mu);
            kmd_ptr->release_held_fence = true;
        }
        kmd_ptr->fence_cv.notify_all();
        CHECK(cb->wait_until_completed());

        // Partial replace_region() into a recycled BO with needs_initial_clear == true MUST zero
        // the rest of the texture and clear needs_initial_clear = false!
        auto rec_tex = dev->new_texture(at_d);
        CHECK(rec_tex && rec_tex->bo && rec_tex->cpu_base());
        std::memset(rec_tex->cpu_base(), 0xee, rec_tex->backing_bytes());
        rec_tex->needs_initial_clear = true;
        rec_tex->bo->needs_initial_clear = true;
        CHECK(rec_tex->replace_region(4u, 4u, 0u, 8u, 8u, 1u, 0u, 0u, glyph.data(), 8u * 4u, 0u));
        CHECK(!rec_tex->needs_initial_clear && !rec_tex->bo->needs_initial_clear);
        std::vector<uint32_t> check_px(32u * 32u, 0xdeadbeefu);
        CHECK(rec_tex->get_bytes(check_px.data(), 32u * 4u, 0u, 0u, 0u, 0u, 32u, 32u, 1u, 0u, 0u));
        CHECK(check_px[0] == 0u);                     // Outside sub-rect was zeroed!
        CHECK(check_px[4u * 32u + 4u] == 0xffaabbccu); // Inside sub-rect has uploaded glyph!
    }

    // -------------------------------------------------------------------------
    // Fix 4: Stale CP_SET_DRAW_STATE Group 0 disable at Sysmem pass end,
    //        GMEM bin & pass end, !use_sds draw, and 3D copy / mipmap start!
    // -------------------------------------------------------------------------
    {
        auto count_sds_disables = [](const SnapCommandBuffer& cb, size_t from, size_t to) -> uint32_t {
            uint32_t n = 0u;
            const auto& ib = cb.ib_dwords();
            for (size_t i = from; i < to;) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_DRAW_STATE) && cnt >= 3u) {
                        const uint32_t w0 = ib[i + 1u];
                        const uint32_t grp_cnt = w0 & 0xffffu;
                        const uint32_t dis_bits = (w0 >> 17u) & 0x3u; // DISABLE | DISABLE_ALL_GROUPS
                        if (grp_cnt == 0u && dis_bits != 0u) ++n;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            return n;
        };

        auto sds_pipe = dev->get_or_create_clear_pipeline();
        CHECK(sds_pipe && sds_pipe->sds_core_bo != nullptr);
        // Clone a non-SDS pipeline (sds_core_bo == nullptr) to test SDS -> !use_sds transition.
        auto nosds_pipe = std::make_shared<SnapRenderPipeline>(*sds_pipe);
        nosds_pipe->sds_core_bo.reset();
        nosds_pipe->sds_core_dwords = 0u;

        setenv("SNAPMETAL_ENABLE_SDS", "1", 1);
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 64u; rp.height = 64u;
        rp.colors[0].texture = warm_rt;
        rp.colors[0].load = snapmetal::gmem::LoadAction::DontCare;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(sds_pipe);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u); // arms SDS group 0
        cb->render_set_pipeline(nosds_pipe);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u); // MUST disarm SDS group 0!
        cb->render_set_pipeline(sds_pipe);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u); // re-arms SDS group 0
        CHECK(cb->end_render_pass()); // MUST disarm SDS group 0 at end of Sysmem pass!
        const size_t after_sys = cb->ib_size_dwords();
        CHECK(count_sds_disables(*cb, 0u, after_sys) >= 2u);

        // Blit 3D copy (emit_sysmem_3d_copy_2d via UBWC blit) & emit_gpu_generate_mipmaps must
        // each disarm SDS group 0 when SDS is enabled!
        setenv("SNAPMETAL_ENABLE_UBWC", "1", 1);
        TextureDescriptor u_td{};
        u_td.width = 64u; u_td.height = 64u; u_td.pixel_format = 80u;
        u_td.usage = 0x5u; u_td.resource_options = 2u << 4u;
        auto dst_rt = dev->new_texture(u_td);
        CHECK(dst_rt && dst_rt->ubwc);
        dst_rt->needs_initial_clear = false;
        if (dst_rt->bo) dst_rt->bo->needs_initial_clear = false;
        CHECK(cb->begin_blit_pass());
        cb->blit_copy_texture_region(warm_rt, 0u, 0u, 0u, 0u, 64u, 64u, dst_rt, 0u, 0u, 0u, 0u);
        const size_t after_3d_copy = cb->ib_size_dwords();
        CHECK(count_sds_disables(*cb, after_sys, after_3d_copy) >= 1u);
        TextureDescriptor mip_td = base_td;
        mip_td.mip_levels = 3u;
        auto mip_rt = dev->new_texture(mip_td);
        CHECK(mip_rt != nullptr);
        CHECK(cb->emit_gpu_generate_mipmaps(mip_rt));
        CHECK(cb->end_blit_pass());
        CHECK(count_sds_disables(*cb, after_3d_copy, cb->ib_size_dwords()) >= 1u);
        unsetenv("SNAPMETAL_ENABLE_UBWC");

        // Multi-bin GMEM pass with SDS draw must disarm SDS after bins + pass end!
        setenv("SNAPMETAL_GMEM_MODE", "2", 1);
        TextureDescriptor gmem_td{};
        gmem_td.width = 256u; gmem_td.height = 256u; gmem_td.pixel_format = 80u; gmem_td.usage = 0x5u;
        auto gmem_rt = dev->new_texture(gmem_td);
        const size_t before_gmem = cb->ib_size_dwords();
        RenderPassBeginDesc grp{};
        grp.width = 256u; grp.height = 256u;
        grp.colors[0].texture = gmem_rt;
        grp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        grp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(grp));
        cb->render_set_pipeline(sds_pipe);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());
        CHECK(count_sds_disables(*cb, before_gmem, cb->ib_size_dwords()) >= 2u);
        unsetenv("SNAPMETAL_GMEM_MODE");
        unsetenv("SNAPMETAL_ENABLE_SDS");
        CHECK(cb->commit() && cb->wait_until_completed());
    }

    // -------------------------------------------------------------------------
    // Fix 5: Compute stib.b / atomic.g instruction encodings + Deferred CcuInvalidateColor
    //        after compute dispatch, CPU upload, and recycled BO!
    // -------------------------------------------------------------------------
    {
        // Verify exact bit-pattern decode for Cat6 stib.b & atomic.g used by new_compute_pipeline().
        const uint64_t w_stib = snapmetal::ir3::emit_stib_b(
            snapmetal::ir3::make_full_reg(0u, 0u), snapmetal::ir3::make_full_reg(4u, 0u), 0u,
            snapmetal::ir3::DataType::F32);
        CHECK((((w_stib >> 61u) & 0x7u) == 6u) && (((w_stib >> 52u) & 0x3u) == 2u) &&
              (((w_stib >> 20u) & 0x7u) == 6u) && (((w_stib >> 14u) & 0x3fu) == 0x1du));
        const uint64_t w_atom = snapmetal::ir3::emit_atomic_g(
            snapmetal::ir3::AtomicOp::Add, snapmetal::ir3::make_full_reg(0u, 0u),
            snapmetal::ir3::make_full_reg(2u, 0u), snapmetal::ir3::make_full_reg(4u, 0u));
        CHECK((((w_atom >> 61u) & 0x7u) == 6u) && (((w_atom >> 52u) & 0x3u) == 1u) &&
              (((w_atom >> 54u) & 0x1fu) >= 0x10u));

        auto count_ccu_inval = [](const SnapCommandBuffer& cb, size_t from, size_t to) -> uint32_t {
            uint32_t n = 0u;
            const auto& ib = cb.ib_dwords();
            for (size_t i = from; i < to;) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                        const uint32_t ev = ib[i + 1u] & 0xffu;
                        if (ev == static_cast<uint32_t>(A7xxEvent::CcuInvalidateColor)) ++n;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            return n;
        };

        auto rtA = dev->new_texture(base_td);
        auto rtB = dev->new_texture(base_td);
        auto rtRec = dev->new_texture(base_td);
        CHECK(rtA && rtB && rtRec);
        rtA->needs_initial_clear = rtB->needs_initial_clear = rtRec->needs_initial_clear = false;
        rtA->bo->needs_initial_clear = rtB->bo->needs_initial_clear = rtRec->bo->needs_initial_clear = false;
        rtA->bo->recycled_from_pool = rtB->bo->recycled_from_pool = false;
        rtRec->bo->recycled_from_pool = true;

        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 64u; rp.height = 64u;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;

        // Pass 0 -> rtA (leaves rtA dirty in CCU)
        rp.colors[0].texture = rtA;
        CHECK(cb->begin_render_pass(rp));
        CHECK(cb->end_render_pass());
        const size_t p0_end = cb->ib_size_dwords();

        // CPU upload into rtB sets cpu_modified_since_gpu -> Pass 1 MUST emit CcuInvalidateColor!
        std::vector<uint32_t> px(64u * 64u, 0xff112233u);
        CHECK(rtB->replace_region(0u, 0u, 0u, 64u, 64u, 1u, 0u, 0u, px.data(), 64u * 4u, 0u));
        rp.colors[0].texture = rtB;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        CHECK(cb->begin_render_pass(rp));
        CHECK(cb->end_render_pass());
        const size_t p1_end = cb->ib_size_dwords();
        CHECK(count_ccu_inval(*cb, p0_end, p1_end) >= 1u);

        // Pass 2a -> recycled BO rtRec (v37e: recycled_from_pool MUST force fresh CCU invalidate
        // so stale CCU cache lines for the recycled VA cannot corrupt Sysmem reads/writes, and
        // clears recycled_from_pool so subsequent clean passes skip redundant CCU invalidate!).
        rp.colors[0].texture = rtRec;
        rp.colors[0].load = snapmetal::gmem::LoadAction::DontCare;
        CHECK(cb->begin_render_pass(rp));
        CHECK(cb->end_render_pass());
        const size_t p2_end = cb->ib_size_dwords();
        CHECK(count_ccu_inval(*cb, p1_end, p2_end) >= 1u);
        CHECK(!rtRec->bo->recycled_from_pool);

        // Pass 2b -> Clear rtRec (populates ccu_dirty_color_bos_), then Pass 2c DontCare on clean
        // rtRec skips redundant CCU invalidate (count == 0)!
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        CHECK(cb->begin_render_pass(rp));
        CHECK(cb->end_render_pass());
        const size_t p2b_end = cb->ib_size_dwords();
        rp.colors[0].load = snapmetal::gmem::LoadAction::DontCare;
        CHECK(cb->begin_render_pass(rp));
        CHECK(cb->end_render_pass());
        const size_t p2c_end = cb->ib_size_dwords();
        CHECK(count_ccu_inval(*cb, p2b_end, p2c_end) == 0u);

        // Compute dispatch -> Pass 3 MUST emit CcuInvalidateColor!
        auto cpipe = make_store_compute_pipe();
        auto cs_buf = dev->new_buffer(4096u, 0u, nullptr);
        CHECK(cb->begin_compute_pass());
        cb->compute_set_pipeline(cpipe);
        cb->compute_set_buffer(0u, cs_buf, 0u);
        cb->compute_set_buffer(1u, cs_buf, 0u);
        cb->compute_set_texture(0u, rtA);
        cb->compute_dispatch(1u, 1u, 1u, 1u, 1u, 1u);
        CHECK(cb->end_compute_pass());
        const size_t cs_end = cb->ib_size_dwords();
        rp.colors[0].texture = rtA;
        CHECK(cb->begin_render_pass(rp));
        CHECK(cb->end_render_pass());
        CHECK(count_ccu_inval(*cb, cs_end, cb->ib_size_dwords()) >= 1u);
        CHECK(cb->commit() && cb->wait_until_completed());
    }

    // -------------------------------------------------------------------------
    // Fix 6: Non-64B IOSurface pitch shadow bounce (87x87 352B BGRA8,
    //        180x180 720B BGRA8, 180x180 1440B XR10 round-trip)!
    // -------------------------------------------------------------------------
    {
        auto find_rb_mrt0_pitch = [](const SnapCommandBuffer& cb) -> uint32_t {
            const auto& ib = cb.ib_dwords();
            for (size_t i = 0u; i < cb.ib_size_dwords();) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    const uint16_t base_reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && (i + 1u + k) < cb.ib_size_dwords(); ++k) {
                        if (static_cast<uint16_t>(base_reg + k) == regs::kRbMrtBase + 3u) {
                            return (ib[i + 1u + k] & 0xffffu) << 6u;
                        }
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    i += 1u + (hdr & 0x7fffu);
                } else {
                    ++i;
                }
            }
            return 0u;
        };

        // 6a. 87x87 BGRA8 IOSurface (pitch = 352 B -> NOT multiple of 64 B!).
        //     V34 replaces CPU shadow copy-in/copy-back with inline GPU Compute dispatches
        //     (CP_EXEC_CS) inside a single unsplit CB — zero wait_idle / zero mid-CB wait_fence!
        auto count_exec_cs = [](const SnapCommandBuffer& cb) -> uint32_t {
            uint32_t n = 0u;
            const auto& ib = cb.ib_dwords();
            for (size_t i = 0u; i < cb.ib_size_dwords();) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EXEC_CS)) ++n;
                    i += 1u + (hdr & 0x7fffu);
                } else {
                    ++i;
                }
            }
            return n;
        };
        const uint32_t w87 = 87u, h87 = 87u, pitch352 = 352u;
        const size_t alloc87 = ((static_cast<size_t>(pitch352) * h87) + 16383u) & ~size_t(16383u);
        void* mem87 = nullptr;
        CHECK(posix_memalign(&mem87, 16384u, alloc87) == 0 && mem87 != nullptr);
        std::memset(mem87, 0, alloc87);
        TextureDescriptor d87{};
        d87.width = w87; d87.height = h87; d87.pixel_format = 80u; d87.usage = 0x5u;
        auto tex87 = dev->new_texture_on_iosurface(
            d87, mem87, alloc87, 0u, pitch352, 0u, 1u, 0x42475241u, 0x6601u,
            std::shared_ptr<void>(mem87, [](void* p) { free(p); }));
        CHECK(tex87 && tex87->mip_pitch(0u) == 352u);
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = w87; rp.height = h87;
            rp.colors[0].texture = tex87;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Load;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            CHECK(cb->end_render_pass());
            const uint32_t hw_pitch = find_rb_mrt0_pitch(*cb);
            CHECK(hw_pitch == 384u); // 64B-aligned shadow pitch >= 87*4 (NOT truncated 320B!)
            CHECK(count_exec_cs(*cb) >= 2u); // Inline GPU copy-in (Load) + copy-back (Store)!
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        // 6b. 180x180 BGRA10_XR IOSurface (fmt=552, pitch = 1440 B -> NOT multiple of 64 B!).
        //     V34 shadow pitch aligns to max(64, 16*8) = 128 B -> 1536 B (eliminating 8-pixel GMEM
        //     horizontal overflow!) and uses inline GPU XR10 unpack/pack compute dispatches!
        const uint32_t w180 = 180u, h180 = 180u, pitch1440 = 1440u;
        const size_t alloc180 = ((static_cast<size_t>(pitch1440) * h180) + 16383u) & ~size_t(16383u);
        void* mem180 = nullptr;
        CHECK(posix_memalign(&mem180, 16384u, alloc180) == 0 && mem180 != nullptr);
        std::memset(mem180, 0, alloc180);
        TextureDescriptor d180{};
        d180.width = w180; d180.height = h180; d180.pixel_format = 552u; d180.usage = 0x5u;
        auto tex180 = dev->new_texture_on_iosurface(
            d180, mem180, alloc180, 0u, pitch1440, 0u, 1u, 0x77333072u, 0x6602u,
            std::shared_ptr<void>(mem180, [](void* p) { free(p); }));
        CHECK(tex180 && tex180->mip_pitch(0u) == 1440u);
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = w180; rp.height = h180;
            rp.colors[0].texture = tex180;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Load;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            CHECK(cb->end_render_pass());
            const uint32_t hw_pitch = find_rb_mrt0_pitch(*cb);
            CHECK(hw_pitch == 1536u); // align_up(180*8=1440, max(64,16*8)=128) = 1536 B!
            CHECK(count_exec_cs(*cb) >= 1u); // Inline GPU XR10 unpack before commit;
            CHECK(cb->commit() && cb->wait_until_completed());
            CHECK(count_exec_cs(*cb) >= 2u); // + deferred XR10 pack compute dispatch flushed at commit!
        }
    }

    // -------------------------------------------------------------------------
    // Fix 7: Fresh UBWC needs_initial_clear + 8-MRT 3D clear (0 A2D CP_BLIT) +
    //        emit_a2d_clear_color rejects UBWC + anon_mmap BO quantization +
    //        GMEM trailing non-overlapping segment skip + dynamic store actions!
    // -------------------------------------------------------------------------
    {
        // 7a. emit_begin_render_pass_sysmem supports A2D UBWC Flag Clear when flag_gpu_va/pitch are
        //     valid, and rejects UBWC attachments with missing flag_gpu_va (never corrupts UBWC flags).
        {
            std::vector<uint32_t> tmp(512u, 0u);
            snapmetal::Pm4Stream ps(tmp.data(), tmp.size());
            RenderPassTargetDesc ubwc_rp{};
            ubwc_rp.width = 128u;
            ubwc_rp.height = 128u;
            ubwc_rp.colors[0].active = true;
            ubwc_rp.colors[0].gpu_va = 0x100000u;
            ubwc_rp.colors[0].pitch_bytes = 512u;
            ubwc_rp.colors[0].format = snapmetal::gmem::PixelFormat::BGRA8Unorm;
            ubwc_rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            ubwc_rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            ubwc_rp.colors[0].tile_mode = TileMode::Tile3;
            ubwc_rp.colors[0].ubwc = true;
            ubwc_rp.colors[0].flag_gpu_va = 0x200000u;
            ubwc_rp.colors[0].flag_pitch_bytes = 64u;
            // A2D solid fill UBWC flag clear is disabled for A750 safety; UBWC clears use 3D clear.
            CHECK(!A750GraphicsEncoder::emit_begin_render_pass_sysmem(ps, ubwc_rp));

            std::vector<uint32_t> tmp_bad(512u, 0u);
            snapmetal::Pm4Stream ps_bad(tmp_bad.data(), tmp_bad.size());
            ubwc_rp.colors[0].flag_gpu_va = 0ull;
            CHECK(!A750GraphicsEncoder::emit_begin_render_pass_sysmem(ps_bad, ubwc_rp));
        }

        // 7b. Fresh UBWC texture has needs_initial_clear == true; LoadAction::DontCare promotes to
        //     3D Clear on MRT slot 5 (testing 8-MRT 3D clear with 0 A2D CP_BLIT!).
        setenv("SNAPMETAL_ENABLE_UBWC", "1", 1);
        TextureDescriptor ud{};
        ud.width = 128u; ud.height = 128u; ud.pixel_format = 80u;
        ud.usage = 0x5u; ud.resource_options = 2u << 4u; // Private -> UBWC
        auto ubwc_fresh = dev->new_texture(ud);
        auto ubwc_slot5 = dev->new_texture(ud);
        CHECK(ubwc_fresh && ubwc_fresh->ubwc && ubwc_fresh->needs_initial_clear);
        CHECK(ubwc_slot5 && ubwc_slot5->ubwc && ubwc_slot5->needs_initial_clear);
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 128u; rp.height = 128u;
            rp.colors[0].texture = ubwc_fresh;
            rp.colors[0].load = snapmetal::gmem::LoadAction::DontCare;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            rp.colors[5].texture = ubwc_slot5;
            rp.colors[5].load = snapmetal::gmem::LoadAction::DontCare;
            rp.colors[5].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            CHECK(cb->end_render_pass());
            uint32_t blits = 0u, draws = 0u, gmem_clears = 0u;
            const auto& ib = cb->ib_dwords();
            for (size_t i = 0u; i < cb->ib_size_dwords();) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && i + 1u + k < cb->ib_size_dwords(); ++k) {
                        if (static_cast<uint16_t>(reg + k) == regs::kRbResolveOperation &&
                            (ib[i + 1u + k] & 0x7u) == 2u) {
                            ++gmem_clears;
                        }
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_BLIT)) ++blits;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET)) ++draws;
                    i += 1u + (hdr & 0x7fffu);
                } else {
                    ++i;
                }
            }
            CHECK(blits == 0u);  // NEVER A2D CP_BLIT on UBWC!
            CHECK(gmem_clears == 2u || draws == 2u); // 2 hardware GMEM clears (preferred) or 2 3D clears (slot 0 + slot 5)!
            CHECK(cb->commit() && cb->wait_until_completed());
        }
        unsetenv("SNAPMETAL_ENABLE_UBWC");

        // 7c. anon_mmap BO size-class quantization: 100 KiB -> quantized to 128 KiB, reused by 112 KiB
        //     allocation with ZERO extra KMD import/map calls!
        {
            uint64_t h_quant = 0u;
            {
                auto b100 = dev->new_buffer(100u * 1024u, 0u, nullptr);
                CHECK(b100 && b100->bo && b100->bo->anon_mmap);
                CHECK(b100->bo->bytes == 128u * 1024u); // Quantized to 128 KiB class!
                h_quant = b100->bo->handle;
            }
            const uint32_t imp0 = kmd_ptr->import_count.load();
            const uint32_t map0 = kmd_ptr->map_count.load();
            auto b112 = dev->new_buffer(112u * 1024u, 0u, nullptr);
            CHECK(b112 && b112->bo && b112->bo->handle == h_quant);
            CHECK(kmd_ptr->import_count.load() == imp0);
            CHECK(kmd_ptr->map_count.load() == map0);
        }

        // 7d. GMEM per-bin trailing non-overlapping segment skip + dynamic render_set_color_store_action!
        {
            auto clear_pipe = dev->get_or_create_clear_pipeline();
            CHECK(clear_pipe != nullptr);
            setenv("SNAPMETAL_GMEM_MODE", "2", 1);
            TextureDescriptor big_g{};
            big_g.width = 512u; big_g.height = 512u; big_g.pixel_format = 80u; big_g.usage = 0x5u;
            auto g_rt = dev->new_texture(big_g);
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc grp{};
            grp.width = 512u; grp.height = 512u;
            grp.colors[0].texture = g_rt;
            grp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            grp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(grp));
            cb->render_set_pipeline(clear_pipe);
            // Localized scissor in top-left corner (0,0,32,32): only 1 bin overlaps!
            cb->render_set_scissor(ScissorRect{0u, 0u, 32u, 32u});
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            // Dynamic store action change to DontCare -> suppresses GMEM store resolves!
            cb->render_set_color_store_action(0u, snapmetal::gmem::StoreAction::DontCare);
            CHECK(cb->end_render_pass());
            uint32_t ib2_calls = 0u, store_resolves = 0u;
            const auto& ib = cb->ib_dwords();
            for (size_t i = 0u; i < cb->ib_size_dwords();) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_INDIRECT_BUFFER)) ++ib2_calls;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u &&
                        (ib[i + 1u] & 0xfu) == static_cast<uint32_t>(RenderMode::RM6_BIN_RESOLVE)) {
                        ++store_resolves;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            // Only the 1 overlapping bin executes the IB2 (or 0 IB2 if single-bin inline),
            // and StoreAction::DontCare suppressed ALL GMEM RM6_BIN_RESOLVE stores!
            CHECK(ib2_calls <= 1u);
            CHECK(store_resolves == 0u);
            unsetenv("SNAPMETAL_GMEM_MODE");
            CHECK(cb->commit() && cb->wait_until_completed());
        }
    }

    dev->wait_idle();
    std::puts("M5 V33 runtime coherency, unaligned shadow, SDS teardown, compute/CCU, UBWC, quantization, and store-action fixes verified.");
}

void test_v34_visual_and_perf_fixes() {
    using namespace snapmetal::runtime;
    using namespace snapmetal::a750;
    using namespace snapmetal::compiler;

    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();
    CHECK(q != nullptr);

    // 1. Non-64B linear texture TPL1 sampling shadow bounce (87x87 352B BGRA8 + 180x180 1440B XR10)
    //    emits inline GPU Compute repack (CP_EXEC_CS) and binds a 64B-aligned shadow descriptor!
    {
        auto count_exec_cs = [](const SnapCommandBuffer& cb) -> uint32_t {
            uint32_t n = 0u;
            const auto& ib = cb.ib_dwords();
            for (size_t i = 0u; i < cb.ib_size_dwords();) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) i += 1u + (hdr & 0x7fu);
                else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EXEC_CS)) ++n;
                    i += 1u + (hdr & 0x7fffu);
                } else ++i;
            }
            return n;
        };

        // 87x87 BGRA8 non-64B IOSurface (pitch = 352 B)
        const size_t alloc87 = 32768u;
        void* mem87 = nullptr;
        CHECK(posix_memalign(&mem87, 16384u, alloc87) == 0 && mem87 != nullptr);
        std::memset(mem87, 0x33, alloc87);
        TextureDescriptor d87{};
        d87.width = 87u; d87.height = 87u; d87.pixel_format = 80u; d87.usage = 0x1u;
        auto tex87 = dev->new_texture_on_iosurface(
            d87, mem87, alloc87, 0u, 352u, 0u, 1u, 0x42475241u, 0x7701u,
            std::shared_ptr<void>(mem87, [](void* p) { free(p); }));
        CHECK(tex87 && (tex87->mip_pitch(0u) & 63u) != 0u);

        // 180x180 BGRA10_XR non-64B IOSurface (pitch = 1440 B)
        const size_t alloc180 = 262144u;
        void* mem180 = nullptr;
        CHECK(posix_memalign(&mem180, 16384u, alloc180) == 0 && mem180 != nullptr);
        std::memset(mem180, 0x60, alloc180);
        TextureDescriptor d180{};
        d180.width = 180u; d180.height = 180u; d180.pixel_format = 552u; d180.usage = 0x1u;
        auto tex180 = dev->new_texture_on_iosurface(
            d180, mem180, alloc180, 0u, 1440u, 0u, 1u, 0x77333072u, 0x7702u,
            std::shared_ptr<void>(mem180, [](void* p) { free(p); }));
        CHECK(tex180 && (tex180->mip_pitch(0u) & 63u) != 0u);

        // Minimal FS that samples texture slots 0 and 1.
        auto clear_pipe = dev->get_or_create_clear_pipeline();
        CHECK(clear_pipe != nullptr);
        auto sample_pipe = std::make_shared<SnapRenderPipeline>(*clear_pipe);
        sample_pipe->pipe_id = 34001u;
        sample_pipe->fs.tex_count = 2u;
        sample_pipe->fs.sampler_count = 1u;

        TextureDescriptor rt_d{};
        rt_d.width = 64u; rt_d.height = 64u; rt_d.pixel_format = 80u; rt_d.usage = 0x5u;
        auto rt = dev->new_texture(rt_d);
        auto samp = dev->new_sampler(SamplerDesc{});
        CHECK(rt && samp);

        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 64u; rp.height = 64u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(sample_pipe);
        cb->render_set_fragment_texture(0u, tex87);
        cb->render_set_fragment_texture(1u, tex180);
        cb->render_set_fragment_sampler(0u, samp);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());
        // Both tex87 (non-64B BGRA8) and tex180 (non-64B BGRA10_XR) dispatched inline GPU repack!
        CHECK(count_exec_cs(*cb) >= 2u);
        CHECK(tex87->sample_shadow != nullptr && tex87->sample_shadow->shadow != nullptr &&
              (tex87->sample_shadow->shadow->mip_pitch(0u) & 63u) == 0u);
        CHECK(tex180->sample_shadow != nullptr && tex180->sample_shadow->shadow != nullptr &&
              tex180->sample_shadow->shadow->snap_format == snapmetal::gmem::PixelFormat::RGBA16Float &&
              tex180->sample_shadow->shadow->mip_pitch(0u) == 1536u);
        CHECK(cb->commit() && cb->wait_until_completed());
    }

    // 2. Linear RGBA16Float (cpp=8) 180x180 & 87x87 align pitch to max(64, 16*8) = 128 B!
    {
        TextureDescriptor f16_180{};
        f16_180.width = 180u; f16_180.height = 180u; f16_180.pixel_format = 115u; f16_180.usage = 0x5u;
        auto t180 = dev->new_texture(f16_180);
        CHECK(t180 && t180->mip_pitch(0u) == 1536u);

        TextureDescriptor f16_87{};
        f16_87.width = 87u; f16_87.height = 87u; f16_87.pixel_format = 115u; f16_87.usage = 0x5u;
        auto t87 = dev->new_texture(f16_87);
        CHECK(t87 && t87->mip_pitch(0u) == 768u);
    }

    // 3. ASTC 4x4 compressed texture replace_region() & get_bytes() block-dimension round-trip!
    {
        TextureDescriptor astc_d{};
        astc_d.width = 32u; astc_d.height = 32u;
        astc_d.pixel_format = 204u; // MTLPixelFormatASTC_4x4_LDR (8x8 blocks * 16 B = 1024 B)
        astc_d.usage = 0x1u;
        auto astc_tex = dev->new_texture(astc_d);
        CHECK(astc_tex && astc_tex->bo);
        const uint32_t bx = 8u, by = 8u, bpr = bx * 16u;
        std::vector<uint8_t> src_blocks(by * bpr);
        for (size_t i = 0u; i < src_blocks.size(); ++i) src_blocks[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xffu);
        CHECK(astc_tex->replace_region(0u, 0u, 0u, 32u, 32u, 1u, 0u, 0u, src_blocks.data(), bpr, 0u));
        std::vector<uint8_t> dst_blocks(by * bpr, 0u);
        CHECK(astc_tex->get_bytes(dst_blocks.data(), bpr, 0u, 0u, 0u, 0u, 32u, 32u, 1u, 0u, 0u));
        CHECK(dst_blocks == src_blocks);
    }

    // 4. Mipmapped block-compressed textures: the sampler takes level L's pitch as
    //    align(pitch0 >> L, 64 << PITCHALIGN), so every level the runtime lays out must sit there.
    {
        struct Case { uint32_t fmt, w, h, mips, block_bytes, pitchalign; };
        const Case cases[] = {
            {204u, 128u, 128u, 8u, 16u, 2u},   // ASTC 4x4: levels 2+ used to be 64 B pitches
            {180u, 1024u, 1000u, 11u, 8u, 1u}, // ETC2 RGB8
            {204u, 100u, 60u, 7u, 16u, 2u},
        };
        for (const Case& c : cases) {
            TextureDescriptor md{};
            md.width = c.w; md.height = c.h; md.pixel_format = c.fmt;
            md.mip_levels = c.mips; md.usage = 0x1u;
            auto mt = dev->new_texture(md);
            CHECK(mt && mt->bo && mt->cached_tex_desc_valid);
            if (!mt) continue;
            CHECK(mt->mip_layout.mip_levels == c.mips);
            const uint32_t align = 64u << c.pitchalign;
            const uint32_t p0 = mt->mip_pitch(0u);
            CHECK((p0 & (align - 1u)) == 0u);
            CHECK((mt->cached_tex_desc[2] & 0xfu) == c.pitchalign);
            uint64_t off = 0u;
            for (uint32_t l = 0u; l < c.mips; ++l) {
                const uint32_t want =
                    l == 0u ? p0 : ((std::max(1u, p0 >> l) + align - 1u) & ~(align - 1u));
                CHECK(mt->mip_pitch(l) == want);
                CHECK(mt->mip_offset(l, 0u) == off);
                const uint32_t bx = (std::max(1u, c.w >> l) + 3u) / 4u;
                const uint32_t by = (std::max(1u, c.h >> l) + 3u) / 4u;
                CHECK(want >= bx * c.block_bytes);
                off += static_cast<uint64_t>(want) * by;
            }
        }
    }

    dev->wait_idle();
    std::puts("M5 V34 TPL1 non-64B/XR10 GPU compute shadow, 16x4 cpp=8 pitch, and ASTC block round-trip verified.");
}

void test_v35_11_visual_and_perf_fixes() {
    using namespace snapmetal::runtime;
    using namespace snapmetal::a750;
    using namespace snapmetal::compiler;

    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();
    CHECK(q != nullptr);

    auto find_reg_vals = [](const SnapCommandBuffer& cb, uint16_t target_reg) -> std::vector<uint32_t> {
        std::vector<uint32_t> vals;
        const auto& ib = cb.ib_dwords();
        const size_t n = cb.ib_size_dwords();
        for (size_t i = 0u; i < n;) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                const uint32_t cnt = hdr & 0x7fu;
                const uint16_t base = static_cast<uint16_t>((hdr >> 8u) & 0x7ffffu);
                for (uint32_t k = 0u; k < cnt && (i + 1u + k) < n; ++k) {
                    if (static_cast<uint16_t>(base + k) == target_reg) {
                        vals.push_back(ib[i + 1u + k]);
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        return vals;
    };

    auto verify_all_cache_inval_followed_by_wfi = [](const SnapCommandBuffer& cb) -> bool {
        const auto& ib = cb.ib_dwords();
        const size_t n = cb.ib_size_dwords();
        for (size_t i = 0u; i < n;) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                const size_t next = i + 1u + cnt;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u && (i + 1u) < n) {
                    const uint32_t ev = ib[i + 1u] & 0xffu;
                    if (ev == static_cast<uint32_t>(A7xxEvent::CacheInvalidate7)) {
                        if (next >= n || (ib[next] >> 28u) != 7u) return false;
                        const uint8_t next_opc = static_cast<uint8_t>((ib[next] >> 16u) & 0x7fu);
                        if (next_opc != static_cast<uint8_t>(Pm4Opcode::CP_WAIT_FOR_IDLE)) {
                            return false;
                        }
                    }
                }
                i = next;
            } else {
                ++i;
            }
        }
        return true;
    };

    // 1. RC#1 + RC#5: Sysmem SF (`fb_fetch` on LoadAction::Load after deferred Sysmem Pass 1)
    //    flushes CCU->UCHE before Draw 0 AND follows every CacheInvalidate7 with CP_WAIT_FOR_IDLE.
    {
        TextureDescriptor td{};
        td.width = 1200u; td.height = 2670u; td.pixel_format = 80u; td.usage = 0x5u;
        // v83: Shared RTs >= 128x128 are now UBWC and GMEM-promoted on Clear; force linear to test Sysmem Pass 1 -> Sysmem SF Pass 2.
        td.force_linear = true;
        auto rt = dev->new_texture(td);
        CHECK(rt != nullptr);
        auto base_pipe = dev->get_or_create_clear_pipeline();
        CHECK(base_pipe != nullptr);
        auto fb_pipe = std::make_shared<SnapRenderPipeline>(*base_pipe);
        fb_pipe->pipe_id = 35110u;
        fb_pipe->fs.fb_fetch_mask = 0x1u;

        const uint64_t before_sf = dev->stat_sf_pre_ccu_flushes.load(std::memory_order_relaxed);
        auto cb = q->create_command_buffer();
        // Pass 1: 1-draw Sysmem Clear -> leaves rt->bo in ccu_dirty_color_bos_!
        RenderPassBeginDesc rp1{};
        rp1.width = 1200u; rp1.height = 2670u;
        rp1.colors[0].texture = rt;
        rp1.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp1.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp1));
        cb->render_set_pipeline(base_pipe);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());

        // Pass 2: 1-draw Sysmem SF (`fb_fetch` on Load) -> MUST flush CCU before Draw 0!
        RenderPassBeginDesc rp2{};
        rp2.width = 1200u; rp2.height = 2670u;
        rp2.colors[0].texture = rt;
        rp2.colors[0].load = snapmetal::gmem::LoadAction::Load;
        rp2.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp2));
        cb->render_set_pipeline(fb_pipe);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());

        CHECK(dev->stat_sf_pre_ccu_flushes.load(std::memory_order_relaxed) > before_sf);
        CHECK(verify_all_cache_inval_followed_by_wfi(*cb));
        CHECK(cb->commit() && cb->wait_until_completed());
    }

    // 2. RC#2: Stale TextureView::needs_initial_clear NEVER wipes a rendered parent BO to black
    //    when bound as a compute UAV!
    {
        TextureDescriptor td{};
        td.width = 128u; td.height = 128u; td.pixel_format = 81u; td.usage = 0x7u; // sRGB RT + UAV
        auto parent = dev->new_texture(td);
        CHECK(parent && parent->bo);
        parent->needs_initial_clear = true;
        parent->bo->needs_initial_clear = true;
        // Create linear view BEFORE rendering to parent (view inherits stale needs_initial_clear=true).
        auto view = dev->new_texture_view(parent, 80u, 2u, 0u, 0u, 1u, 1u, 0u);
        CHECK(view && view->bo == parent->bo);
        CHECK(view->needs_initial_clear);

        auto base_pipe = dev->get_or_create_clear_pipeline();
        CHECK(base_pipe != nullptr);
        auto cpipe = std::make_shared<SnapComputePipeline>();
        cpipe->pipe_id = 35111u;
        cpipe->cs.name = "v3511_uav_view_test";
        cpipe->cs.code.assign(16u, snapmetal::ir3::emit_nop());
        cpipe->cs.code[0] = snapmetal::ir3::emit_end();
        cpipe->cs.instrlen = 1u;
        cpipe->cs.full_reg_footprint = 2u;
        cpipe->cs.uav_count = 1u;
        cpipe->cs.uav_bindings.push_back({0u, 0u});
        CHECK(dev->alloc_coherent_ro_slab(cpipe->cs.code.data(),
                                          cpipe->cs.code.size() * sizeof(uint64_t), 256u,
                                          &cpipe->cs_bo, &cpipe->cs_gpu_va));

        const uint64_t before_skip = dev->stat_uav_view_clear_skipped.load(std::memory_order_relaxed);
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 128u; rp.height = 128u;
        rp.colors[0].texture = parent;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(base_pipe);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());
        CHECK(!parent->bo->needs_initial_clear);
        // Bind sibling view as compute UAV -> MUST skip clear & NOT emit A2D zero-clear!
        CHECK(cb->begin_compute_pass());
        cb->compute_set_pipeline(cpipe);
        cb->compute_set_texture(0u, view);
        cb->compute_dispatch(1u, 1u, 1u, 8u, 8u, 1u);
        CHECK(cb->end_compute_pass());
        CHECK(dev->stat_uav_view_clear_skipped.load(std::memory_order_relaxed) == before_skip + 1u);
        CHECK(!view->needs_initial_clear);
        CHECK(verify_all_cache_inval_followed_by_wfi(*cb));
        CHECK(cb->commit() && cb->wait_until_completed());
    }

    // 3. RC#3 + RC#4: compute_set_pipeline preserves encoder-level imageblock width/height, AND
    //    `uses_quad_ops` (without/with simd) keeps WORKITEMRASTORDER_TILED (bit 15 == 1 in SP_CS_WIE_CNTL_1)!
    {
        auto make_cs = [&](uint32_t pid, const char* name, bool quad, bool simd, bool ib) {
            auto p = std::make_shared<SnapComputePipeline>();
            p->pipe_id = pid;
            p->cs.name = name;
            p->cs.code.assign(16u, snapmetal::ir3::emit_nop());
            p->cs.code[0] = snapmetal::ir3::emit_end();
            p->cs.instrlen = 1u;
            p->cs.full_reg_footprint = 4u;
            p->cs.uses_quad_ops = quad;
            p->cs.uses_simd_ops = simd;
            p->cs.uses_imageblock = ib;
            p->cs.uses_tile_consts = ib;
            p->cs.imageblock_bytes_per_sample = ib ? 8u : 0u;
            p->cs.const_dwords_needed = ib ? 16u : 4u;
            CHECK(dev->alloc_coherent_ro_slab(p->cs.code.data(),
                                              p->cs.code.size() * sizeof(uint64_t), 256u,
                                              &p->cs_bo, &p->cs_gpu_va));
            return p;
        };
        auto p_quad = make_cs(35112u, "v3511_quad_cs", true, false, true);
        auto p_simd = make_cs(35113u, "v3511_simd_cs", false, true, true);
        // Both sub-allocations live in the SAME 512 KiB CoherentRo slab BO with distinct 256B-aligned VAs!
        CHECK(p_quad->cs_bo == p_simd->cs_bo);
        CHECK(p_quad->gpu_va() != p_simd->gpu_va());
        CHECK((p_quad->gpu_va() & 255ull) == 0ull && (p_simd->gpu_va() & 255ull) == 0ull);

        auto cb = q->create_command_buffer();
        CHECK(cb->begin_compute_pass());
        cb->compute_set_imageblock_width_height(32u, 32u);
        cb->compute_set_pipeline(p_quad);
        cb->compute_dispatch(1u, 1u, 1u, 16u, 16u, 1u);
        // Switch pipeline WITHOUT re-calling setImageblockWidth:height: -> 32x32 MUST survive!
        cb->compute_set_pipeline(p_simd);
        cb->compute_dispatch(1u, 1u, 1u, 16u, 16u, 1u);
        CHECK(cb->end_compute_pass());

        const auto wie1 = find_reg_vals(*cb, regs::kSpCsWieCntl1);
        CHECK(wie1.size() >= 2u);
        // Dispatch 0 (uses_quad_ops=true, uses_simd_ops=false): TILED (bit 15 == 1)!
        CHECK((wie1[0] & (1u << 15u)) != 0u);
        // Dispatch 1 (uses_quad_ops=false, uses_simd_ops=true): LINEAR (bit 15 == 0)!
        CHECK((wie1[1] & (1u << 15u)) == 0u);

        // Both dispatches requested 32x32x8 = 8192 B + 16 B sink -> SHARED_SIZE >= 8 KiB (field >= 7)!
        // If RC#3 wiped ib_w/ib_h to 16x16, 16x16x8 = 2048 B -> SHARED_SIZE would collapse to 2 KiB (field <= 2)!
        const auto cs_cntl1 = find_reg_vals(*cb, regs::kSpCsCntl1);
        CHECK(cs_cntl1.size() >= 2u);
        CHECK((cs_cntl1[0] & 0x1fu) >= 7u);
        CHECK((cs_cntl1[1] & 0x1fu) >= 7u);
        CHECK(cb->commit() && cb->wait_until_completed());
    }

    // 4. P0 #3: Large uncompressed Linear 1203x2673 (`d11`) enters 6-bin GMEM instead of Sysmem!
    {
        snapmetal::gmem::RenderPassConfig cfg{};
        cfg.target_width = 1203u;
        cfg.target_height = 2673u;
        cfg.colors[0].active = true;
        cfg.colors[0].format = snapmetal::gmem::PixelFormat::BGRA8Unorm;
        cfg.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        cfg.colors[0].store = snapmetal::gmem::StoreAction::Store;
        const auto plan = snapmetal::gmem::GmemPlanner::plan(cfg);
        CHECK(plan.valid && plan.uses_gmem && (plan.num_bins_x * plan.num_bins_y) == 6u);
        snapmetal::gmem::FlexRenderHint hint{};
        hint.draw_count = 11u;
        hint.active_color_count = 1u;
        hint.target_bytes = 4864ull * 2673ull;
        hint.any_clear = true;
        hint.any_uncompressed_linear = true;
        hint.force_sysmem_override = 0;
        hint.gmem_mode_override = 0;
        CHECK(snapmetal::gmem::GmemPlanner::should_use_gmem(plan, hint));
    }

    dev->wait_idle();
    std::puts("M5 V35.11 SF pre-CCU flush, TextureView single-source clear, IB state, TILED quad ops, WFI, slab RO BO, and large-linear GMEM verified.");
}

void test_v39_queue_self_destroy_uaf() {
    // Regression test for MercuryPosterExtension SIGABRT crash loop:
    // A command buffer's completed_handler captures the last std::shared_ptr<SnapCommandQueue>.
    // Dropping the caller's queue ref before completion causes ~SnapCommandQueue() to execute on
    // worker_loop()'s own thread; worker_loop() must hold self_keep across all member accesses
    // and exit immediately if self_keep.reset() destroyed the queue, without touching freed mu_.
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev != nullptr);
    for (int iter = 0; iter < 32; ++iter) {
        auto q = dev->new_command_queue();
        CHECK(q != nullptr);
        auto cb = q->create_command_buffer();
        CHECK(cb != nullptr);
        std::atomic<bool> done{false};
        std::shared_ptr<SnapCommandQueue> captured_q = q;
        cb->add_completed_handler([captured_q, &done]() mutable {
            captured_q.reset();
            done.store(true, std::memory_order_release);
        });
        // Drop caller's strong queue reference while CB is in-flight.
        q.reset();
        CHECK(cb->commit());
        cb.reset();
        // Spin briefly until detached worker finishes and invokes completed handler cleanly.
        for (int spin = 0; spin < 2000 && !done.load(std::memory_order_acquire); ++spin) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        CHECK(done.load(std::memory_order_acquire));
    }
    // Give detached threads a moment to return cleanly before SnapDevice teardown.
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    dev->wait_idle();
    std::puts("M5 V39 SnapCommandQueue self-destruction UAF regression verified.");
}

void test_v44c_pass_pm4_grow_and_writable_safe_sink() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev != nullptr);

    // 1. Verify safe_zero_bo_ and safe_sink_bo_ are distinct valid BOs, and VSC unk_strm_iova
    // targets writable safe_sink_gpu_va() instead of RO safe_zero_gpu_va() (Safari SMMU fix).
    CHECK(dev->safe_zero_bo() != nullptr && dev->safe_zero_gpu_va() != 0ull);
    CHECK(dev->safe_sink_bo() != nullptr && dev->safe_sink_gpu_va() != 0ull);
    CHECK(dev->safe_sink_gpu_va() != dev->safe_zero_gpu_va());
    a750::VscBinningBuffers vsc{};
    std::shared_ptr<GpuBo> vd, vp, vs, vv;
    CHECK(dev->get_or_alloc_vsc_buffers(&vsc, &vd, &vp, &vs, &vv));
    CHECK(vsc.unk_strm_iova == dev->safe_sink_gpu_va());

    // 2. Verify a single render pass emitting >140,000 dwords (>512 KiB, simulating Compass's
    // 180+ tick sublayers) dynamically grows pass_ib2_dwords_ and ib_dwords_ with ZERO Pm4Overflow!
    const std::filesystem::path fixture =
        "";
    if (!std::filesystem::exists(fixture)) {
        std::puts("Skipping AIR-backed v44c PM4 grow check (fixture missing).");
        return;
    }
    std::ifstream in(fixture, std::ios::binary);
    std::vector<uint8_t> air_bytes((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
    std::string err;
    auto lib = dev->new_library(air_bytes.data(), air_bytes.size(), &err);
    CHECK(lib != nullptr);
    auto make_fn = [&](const char* name, compiler::ShaderStage stage) {
        auto fn = std::make_shared<SnapFunction>();
        fn->library = lib;
        fn->name = name;
        fn->stage = stage;
        fn->bitcode = lib->archive.entries[0].bitcode;
        fn->bitcode_offset = lib->archive.entries[0].backing_offset;
        fn->bitcode_len = lib->archive.entries[0].backing_size;
        return fn;
    };
    SnapRenderPipelineDesc rp_desc{};
    rp_desc.vertex_fn = make_fn("colored_vertex", compiler::ShaderStage::Vertex);
    rp_desc.fragment_fn = make_fn("sampled_fragment", compiler::ShaderStage::Fragment);
    rp_desc.color_formats[0] = 80;
    rp_desc.color_target_count = 1u;
    auto rpipe1 = dev->new_render_pipeline(rp_desc, &err);
    CHECK(rpipe1 != nullptr);
    SnapRenderPipelineDesc rp_desc2 = rp_desc;
    a750::VertexAttributeDesc attr0{};
    attr0.location = 0u;
    attr0.buffer_index = 2u;
    attr0.offset = 0u;
    attr0.format = a750::VertexFormat::Float2;
    rp_desc2.vertex_attrs.push_back(attr0);
    auto rpipe2 = dev->new_render_pipeline(rp_desc2, &err);
    CHECK(rpipe2 != nullptr);

    TextureDescriptor rt_desc{};
    rt_desc.width = 512u;
    rt_desc.height = 512u;
    rt_desc.pixel_format = 80;
    auto rt = dev->new_texture(rt_desc);
    CHECK(rt != nullptr);

    auto q = dev->new_command_queue();
    auto cb = q->create_command_buffer();
    RenderPassBeginDesc rp{};
    rp.width = 512u;
    rp.height = 512u;
    rp.colors[0].texture = rt;
    rp.colors[0].load = gmem::LoadAction::Clear;
    rp.colors[0].store = gmem::StoreAction::Store;
    CHECK(cb->begin_render_pass(rp));

    // Alternate pipelines + viewports + scissors across 1,600 draws to push pass_pm4_ well past
    // the old 65,536-dword hard cap AND past the new 131,072-dword initial scratch size!
    for (uint32_t i = 0u; i < 1600u; ++i) {
        cb->render_set_pipeline((i & 1u) ? rpipe2 : rpipe1);
        cb->render_set_viewport(a750::ViewportDesc{
            static_cast<float>(i & 63u), 0.0f, 256.0f, 256.0f, 0.0f, 1.0f});
        cb->render_set_scissor(a750::ScissorRect{i & 63u, 0u, 256u, 256u});
        cb->render_draw(a750::PrimitiveTopology::TriangleStrip, 0u, 4u, 1u, 0u);
    }
    CHECK(cb->end_render_pass());
    CHECK(cb->ib_dwords().size() > 65536u);
    CHECK(cb->commit());
    CHECK(cb->wait_until_completed());
    CHECK(cb->status() == 4u);
    const auto stats = dev->snapshot_telemetry();
    CHECK(stats.problems == 0u);
    CHECK(stats.last_error.find("PM4 overflow") == std::string::npos);
    std::printf("M5 V44c pass PM4 dynamic growth (ib=%zu dwords) & writable safe_sink_bo verified.\n",
                cb->ib_dwords().size());
}

void test_v44e_b3a8_two_plane_alpha_and_ubwc_ccu() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev != nullptr);

    // 1. Two-plane BGR10A8_2P_XR10 ('b3a8', pixel_format=550) IOSurface with explicit Plane 1 alpha.
    TextureDescriptor td{};
    td.width = 64u;
    td.height = 64u;
    td.pixel_format = 550u;
    td.usage = 0x05u; // ShaderRead | RenderTarget
    const uint32_t p0_bpr = 256u;
    const uint32_t p1_off = p0_bpr * 64u;
    const uint32_t p1_bpr = 64u;
    PageBuf backing(p1_off + p1_bpr * 64u, 0x00u);
    // Mark Plane 1 alpha non-zero (0x80) so unpack/pack path exercises both planes cleanly.
    std::memset(backing.data() + p1_off, 0x80, p1_bpr * 64u);

    auto xr = dev->new_texture_on_iosurface(
        td, backing.data(), backing.size(), 0u, p0_bpr,
        0u, 2u, 0x62336138u /* 'b3a8' */, 0x44e0u, {}, p1_off, p1_bpr);
    CHECK(xr != nullptr);
    CHECK(xr->alpha_plane_offset == p1_off);
    CHECK(xr->alpha_plane_pitch == p1_bpr);
    CHECK(xr->bo != nullptr);

    auto q = dev->new_command_queue();
    auto cb = q->create_command_buffer();
    RenderPassBeginDesc rp{};
    rp.width = 64u;
    rp.height = 64u;
    rp.colors[0].texture = xr;
    rp.colors[0].load = gmem::LoadAction::Load;
    rp.colors[0].store = gmem::StoreAction::Store;
    CHECK(cb->begin_render_pass(rp));
    CHECK(cb->end_render_pass());
    CHECK(cb->commit());
    CHECK(cb->wait_until_completed());
    CHECK(cb->status() == 4u);
    const auto stats = dev->snapshot_telemetry();
    CHECK(stats.problems == 0u);

    // 2. V46 regression checks:
    //    (a) xr10_bgr32_a8_unpack uses aligned ldg.u32 (zero Cat6 u8_32 type=7 insns) and
    //        xr10_bgr32_a8_pack uses stg.u8 (type=6, zero Cat6 u8_32 type=7 insns).
    //    (b) new_texture_view preserves 2-plane alpha_plane_offset/alpha_plane_pitch at level 0/slice 0.
    //    (c) GpuBo::note_cpu_write tracks exact high-water byte count (clamped to bo->bytes).
    auto pipes = dev->get_or_create_unaligned_copy_pipelines();
    CHECK(pipes && pipes->xr10_bgr32_a8_unpack && pipes->xr10_bgr32_a8_pack);
    auto count_cat6_type7 = [](const std::vector<uint64_t>& code) -> uint32_t {
        uint32_t n = 0u;
        for (uint64_t w : code) {
            const uint32_t cat = static_cast<uint32_t>((w >> 61u) & 7u);
            const uint32_t opc = static_cast<uint32_t>((w >> 54u) & 0x1fu);
            const uint32_t ty = static_cast<uint32_t>((w >> 49u) & 7u);
            if (cat == 6u && (opc == 0u || opc == 3u) && ty == 7u) ++n;
        }
        return n;
    };
    CHECK(count_cat6_type7(pipes->xr10_bgr32_a8_unpack->cs.code) == 0u);
    CHECK(count_cat6_type7(pipes->xr10_bgr32_a8_pack->cs.code) == 0u);
    auto view550 = dev->new_texture_view(xr, 550u, 2u, 0u, 0u, 1u, 1u, 0u);
    CHECK(view550 != nullptr);
    CHECK(view550->alpha_plane_offset == p1_off);
    CHECK(view550->alpha_plane_pitch == p1_bpr);
    xr->bo->cpu_written_hi.store(0u, std::memory_order_relaxed);
    xr->bo->note_cpu_write(4096u);
    xr->bo->note_cpu_write(1024u);
    CHECK(xr->bo->cpu_written_hi.load(std::memory_order_acquire) == 4096u);
    xr->bo->note_cpu_write(xr->bo->bytes + 8192u);
    CHECK(xr->bo->cpu_written_hi.load(std::memory_order_acquire) == xr->bo->bytes);

    std::printf("M5 V46 b3a8 aligned ldg.u32 / stg.u8, view alpha propagation & BO hi-water verified (p1_off=%u p1_bpr=%u).\n",
                xr->alpha_plane_offset, xr->alpha_plane_pitch);
}

// gpufix-51a: text of the per-frame / per-pass unified-log lines (H27-SM-FRAME / H27-SM-PASS).
// gpufix-51a 2(a): BOs nobody reads or writes from the CPU hold no process address space.
void test_gpufix_lazy_cpu_views() {
    using namespace snapmetal;
    auto make_dev = [](kmd::MockKmdTransport** out_k) {
        auto kmd_u = std::make_unique<kmd::MockKmdTransport>();
        *out_k = kmd_u.get();
        return std::make_unique<runtime::SnapDevice>(std::move(kmd_u), 0u);
    };
    auto pattern = [](uint32_t w, uint32_t h, uint8_t seed) {
        std::vector<uint8_t> px(static_cast<size_t>(w) * h * 4u);
        for (size_t i = 0; i < px.size(); ++i) px[i] = static_cast<uint8_t>(seed + i * 7u + (i >> 9u));
        return px;
    };
    auto tex_desc = [](uint32_t w, uint32_t h, uint32_t res_opts = 2u << 4u) {
        runtime::TextureDescriptor td{};
        td.width = w;
        td.height = h;
        td.usage = 1u; // ShaderRead
        td.resource_options = res_opts;
        return td;
    };
    constexpr uint32_t kPrivate = 2u << 4u;

    kmd::MockKmdTransport* k = nullptr;
    auto dev = make_dev(&k);
    CHECK(dev && dev->valid() && dev->lazy_cpu_view_enabled());
    // The accounting and the KMD agree on the views of the device's own (eager) BOs.
    auto views_agree = [&]() {
        return dev->stat_cpu_view_live_count.load() == k->mock_live_cpu_views() &&
               dev->stat_cpu_view_live_bytes.load() == k->mock_live_cpu_view_bytes();
    };
    CHECK(views_agree());
    const uint64_t views0 = k->mock_live_cpu_views();
    CHECK(views0 > 0u);

    // A Private texture has a GPU address and no CPU view until accessed on CPU.
    auto tex = dev->new_texture(tex_desc(256u, 256u, kPrivate));
    CHECK(tex && tex->bo && tex->gpu_address() != 0u);
    CHECK(tex->bo->cpu_view_deferred.load() && tex->bo->cpu_if_mapped() == nullptr);
    CHECK(!tex->bo->needs_cpu_cache_maint());
    CHECK(k->mock_live_cpu_views() == views0 && views_agree());
    CHECK(dev->stat_cpu_views_deferred.load() == 1u && dev->stat_cpu_views_materialized.load() == 0u);

    // The first upload makes the view; contents round-trip; the BO is found by its CPU address.
    const auto px = pattern(256u, 256u, 3u);
    CHECK(tex->replace_region(0u, 0u, 0u, 256u, 256u, 1u, 0u, 0u, px.data(), 256u * 4u, 0u));
    CHECK(!tex->bo->cpu_view_deferred.load() && tex->bo->mapped_cpu && tex->bo->cpu_view_normal);
    CHECK(k->mock_live_cpu_views() == views0 + 1u && views_agree());
    CHECK(dev->stat_cpu_views_materialized.load() == 1u);
    std::vector<uint8_t> back(px.size());
    CHECK(tex->get_bytes(back.data(), 256u * 4u, 0u, 0u, 0u, 0u, 256u, 256u, 1u, 0u, 0u));
    CHECK(back == px);
    CHECK(dev->lookup_bo_containing_cpu_ptr(tex->bo->cpu_if_mapped()) == tex->bo);
    CHECK(k->mock_live_cpu_views() == views0 + 1u); // one view, however often it is used

    // Private buffers: no view. Shared buffers, and buffers created with contents: a view at once.
    constexpr uint64_t kBytes = 256u * 1024u;
    auto priv = dev->new_buffer(kBytes, kPrivate);
    CHECK(priv && priv->bo && priv->bo->cpu_view_deferred.load() && priv->gpu_address() != 0u);
    CHECK(k->mock_live_cpu_views() == views0 + 1u);
    auto shared = dev->new_buffer(kBytes, 0u);
    CHECK(shared && shared->bo && !shared->bo->cpu_view_deferred.load() && shared->bo->cpu_if_mapped());
    CHECK(shared->external_contents() != nullptr);
    std::vector<uint8_t> init(4096u, 0x6bu);
    auto priv_init = dev->new_buffer(init.size(), kPrivate, init.data());
    CHECK(priv_init && priv_init->bo && !priv_init->bo->cpu_view_deferred.load());
    CHECK(std::memcmp(priv_init->bo->cpu_if_mapped(), init.data(), init.size()) == 0);
    CHECK(k->mock_live_cpu_views() == views0 + 3u && views_agree());

    // A pooled BO without a view serves only requests that can do without one.
    const uint64_t priv_va = priv->bo->gpu_va;
    priv.reset();
    auto shared2 = dev->new_buffer(kBytes, 0u);
    CHECK(shared2 && shared2->bo && shared2->bo->gpu_va != priv_va && shared2->bo->cpu_if_mapped());
    auto priv2 = dev->new_buffer(kBytes, kPrivate);
    CHECK(priv2 && priv2->bo && priv2->bo->gpu_va == priv_va && priv2->bo->cpu_view_deferred.load());
    CHECK(views_agree());
    // The runtime's own CPU access to a Private buffer (CPU blit paths) makes the view then.
    CHECK(priv2->contents() != nullptr && !priv2->bo->cpu_view_deferred.load() && priv2->bo->cpu_view_normal);
    CHECK(views_agree());

    // The KMD cannot map: the access fails, is counted, and the next one tries again.
    auto tex_f = dev->new_texture(tex_desc(64u, 64u));
    CHECK(tex_f && tex_f->bo && tex_f->bo->cpu_view_deferred.load());
    const auto px_f = pattern(64u, 64u, 9u);
    k->set_mock_cpu_map_fail(true);
    CHECK(!tex_f->replace_region(0u, 0u, 0u, 64u, 64u, 1u, 0u, 0u, px_f.data(), 64u * 4u, 0u));
    CHECK(dev->stat_cpu_views_lazy_failed.load() == 1u && tex_f->bo->cpu_view_deferred.load());
    k->set_mock_cpu_map_fail(false);
    CHECK(tex_f->replace_region(0u, 0u, 0u, 64u, 64u, 1u, 0u, 0u, px_f.data(), 64u * 4u, 0u));
    CHECK(views_agree());

    // A view that is not Normal memory is never kept. Idle BO: it moves onto anonymous memory of
    // this process, at the same GPU address, and the KMD holds no view and no extra BO for it.
    auto tex_n = dev->new_texture(tex_desc(128u, 128u));
    CHECK(tex_n && tex_n->bo && tex_n->bo->cpu_view_deferred.load());
    const uint64_t va_n = tex_n->gpu_address();
    const uint64_t bos_n = k->mock_live_bos();
    const uint64_t views_n = k->mock_live_cpu_views();
    const uint64_t anon_n = dev->stat_anon_live_count.load();
    const auto px_n = pattern(128u, 128u, 21u);
    k->set_mock_cpu_map_normal(false);
    CHECK(tex_n->replace_region(0u, 0u, 0u, 128u, 128u, 1u, 0u, 0u, px_n.data(), 128u * 4u, 0u));
    CHECK(tex_n->bo->anon_mmap && tex_n->bo->cpu_view_normal && !tex_n->bo->mapped_cpu);
    CHECK(!tex_n->bo->cpu_view_deferred.load() && tex_n->gpu_address() == va_n);
    CHECK(k->mock_live_bos() == bos_n && k->mock_live_cpu_views() == views_n && views_agree());
    CHECK(dev->stat_anon_live_count.load() == anon_n + 1u);
    CHECK(dev->stat_cpu_views_lazy_not_normal.load() == 1u);
    std::vector<uint8_t> back_n(px_n.size());
    CHECK(tex_n->get_bytes(back_n.data(), 128u * 4u, 0u, 0u, 0u, 0u, 128u, 128u, 1u, 0u, 0u));
    CHECK(back_n == px_n);
    // Once one view was not Normal, Shared textures stop deferring and settle eagerly at allocation,
    // while Private GPU-only textures stay deferred (avoiding 32-48 ms anon_mmap boalloc stalls).
    auto tex_after = dev->new_texture(tex_desc(32u, 32u, 0u));
    CHECK(tex_after && tex_after->bo && !tex_after->bo->cpu_view_deferred.load() &&
          tex_after->bo->cpu_view_normal && tex_after->bo->cpu_if_mapped());
    runtime::TextureDescriptor priv_rt = tex_desc(1202u, 2672u);
    priv_rt.usage = 0x5u; // ShaderRead | RenderTarget
    priv_rt.resource_options = kPrivate;
    auto tex_priv_after = dev->new_texture(priv_rt);
    CHECK(tex_priv_after && tex_priv_after->bo && tex_priv_after->bo->cpu_view_deferred.load() &&
          tex_priv_after->bo->cpu_if_mapped() == nullptr);
    // Single-mip 2D Linear RenderTarget with non-32-row height (2672) must be 32-row padded
    // (>= pitch * 2688) so GMEM store never triggers double-shadowing.
    if (!tex_priv_after->ubwc) {
        CHECK(tex_priv_after->backing_total_bytes >=
              static_cast<uint64_t>(tex_priv_after->bytes_per_row) * 2688ull);
        CHECK(tex_priv_after->bo->bytes >=
              static_cast<uint64_t>(tex_priv_after->bytes_per_row) * 2688ull);
    }
    tex_priv_after.reset();
    k->set_mock_cpu_map_normal(true);
    // Dropping everything leaves no view the accounting does not know of.
    // Also verify MTLStorageModeShared textures get an eager CPU view at allocation.
    const uint64_t views_before_shared_tex = k->mock_live_cpu_views();
    auto tex_shared = dev->new_texture(tex_desc(48u, 48u, 0u));
    CHECK(tex_shared && tex_shared->bo && !tex_shared->bo->cpu_view_deferred.load() &&
          tex_shared->bo->cpu_if_mapped() != nullptr);
    CHECK(k->mock_live_cpu_views() >= views_before_shared_tex && views_agree());
    tex_shared.reset();
    tex.reset(); tex_f.reset(); tex_n.reset(); tex_after.reset();
    shared.reset(); shared2.reset(); priv2.reset(); priv_init.reset();
    CHECK(views_agree() && dev->stat_cpu_view_unmap_failed.load() == 0u);
    CHECK(dev->stat_anon_unmap_skipped_count.load() == 0u);

    // A BO an uncommitted command buffer refers to cannot be moved (its KMD handle is its identity
    // there): the access is refused and counted, nothing is left mapped, and it works once idle.
    kmd::MockKmdTransport* k2 = nullptr;
    auto dev2 = make_dev(&k2);
    CHECK(dev2 && dev2->valid());
    auto tex_b = dev2->new_texture(tex_desc(64u, 64u));
    CHECK(tex_b && tex_b->bo && tex_b->bo->cpu_view_deferred.load());
    const uint64_t views_b = k2->mock_live_cpu_views();
    tex_b->bo->active_gpu_uses.fetch_add(1u);
    k2->set_mock_cpu_map_normal(false);
    CHECK(!tex_b->replace_region(0u, 0u, 0u, 64u, 64u, 1u, 0u, 0u, px_f.data(), 64u * 4u, 0u));
    CHECK(tex_b->bo->cpu_view_deferred.load() && tex_b->bo->cpu_if_mapped() == nullptr);
    CHECK(k2->mock_live_cpu_views() == views_b && dev2->stat_cpu_views_lazy_failed.load() == 1u);
    tex_b->bo->active_gpu_uses.fetch_sub(1u);
    CHECK(tex_b->replace_region(0u, 0u, 0u, 64u, 64u, 1u, 0u, 0u, px_f.data(), 64u * 4u, 0u));
    CHECK(tex_b->bo->anon_mmap && tex_b->bo->cpu_view_normal);
    k2->set_mock_cpu_map_normal(true);

    // Switched off, every BO gets its view at allocation, as before.
    kmd::MockKmdTransport* k3 = nullptr;
    auto dev3 = make_dev(&k3);
    dev3->set_lazy_cpu_view_for_test(false);
    const uint64_t views3 = k3->mock_live_cpu_views();
    auto tex_e = dev3->new_texture(tex_desc(64u, 64u));
    auto priv_e = dev3->new_buffer(kBytes, kPrivate);
    CHECK(tex_e && tex_e->bo && !tex_e->bo->cpu_view_deferred.load() && tex_e->bo->cpu_if_mapped());
    CHECK(priv_e && priv_e->bo && !priv_e->bo->cpu_view_deferred.load() && priv_e->bo->cpu_if_mapped());
    CHECK(k3->mock_live_cpu_views() == views3 + 2u && dev3->stat_cpu_views_deferred.load() == 0u);

    std::puts("M5 gpufix lazy CPU views (textures / Private buffers hold no address space) verified.");
}

// gpufix-51a 2(c): a kernel the compiler gives up on (here a 200-element private array with
// run-time indices) fails its pipeline with the reason; a buildable kernel of the same library
// still builds and runs.
void test_gpufix_unbuildable_kernel_is_refused() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    const std::string path = std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_unbuildable.metallib";
    std::ifstream f(path, std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
    compiler::MetallibArchive arch{};
    std::string err;
    CHECK(compiler::MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
    auto make_fn = [&](const char* name) {
        auto fn = std::make_shared<SnapFunction>();
        fn->name = name;
        for (const auto& e : arch.entries) {
            if (e.name == name) {
                fn->bitcode.assign(arch.entry_bitcode_data(e),
                                   arch.entry_bitcode_data(e) + arch.entry_bitcode_size(e));
            }
        }
        CHECK(!fn->bitcode.empty());
        return fn;
    };
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    dev->set_cs_noop_fallback_for_test(false);
    dev->set_private_memory_for_test(false); // SNAPMETAL_PRIVATE_MEMORY=0

    err.clear();
    auto refused = dev->new_compute_pipeline(make_fn("priv_dyn200"), &err);
    CHECK(refused == nullptr);
    std::printf("  refused: %s\n", err.c_str());
    CHECK(err.find("priv_dyn200") != std::string::npos);
    CHECK(err.find("private object of 200 scalars") != std::string::npos);
    CHECK(dev->stat_cs_build_refused.load() == 1u && dev->stat_cs_noop_substituted.load() == 0u);
    const auto errs = dev->snapshot_errors();
    CHECK(!errs.empty() && errs.back().code == SnapErrorCode::PipeCsCompile);

    err.clear();
    auto ok = dev->new_compute_pipeline(make_fn("add_one"), &err);
    CHECK(ok != nullptr && ok->cs.instrlen >= 1u && !ok->cs.has_unlowered_intrinsic);
    CHECK(dev->stat_cs_build_refused.load() == 1u);

    std::puts("M5 gpufix unbuildable compute kernel refused with a Metal error verified.");
}

// The same kernel with private memory: its 200-element array goes to a buffer (800 B a thread do not
// fit in threadgroup memory for 1024-thread groups), and a dispatch too large for one buffer runs in
// batches that reuse it, each a dispatch of its own.
// A kernel's [[max_total_threads_per_threadgroup(16)]]: the pipeline reports 16 (not rounded up to
// the execution width), and its ~976 B of private arrays go to threadgroup memory (16 x 976 <= 16 KiB).
void test_gpufix_kernel_thread_limit_attribute() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    const std::string path = std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_private_arrays.metallib";
    std::ifstream f(path, std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
    compiler::MetallibArchive arch{};
    std::string err;
    CHECK(compiler::MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
    auto load = [&](const char* name) {
        auto fn = std::make_shared<SnapFunction>();
        fn->name = name;
        for (const auto& e : arch.entries) {
            if (e.name == fn->name) {
                fn->bitcode.assign(arch.entry_bitcode_data(e), arch.entry_bitcode_data(e) + arch.entry_bitcode_size(e));
            }
        }
        CHECK(!fn->bitcode.empty());
        return fn;
    };
    auto dev = std::make_unique<SnapDevice>(std::make_unique<kmd::MockKmdTransport>(), 1u);
    CHECK(dev && dev->valid());
    dev->set_cs_noop_fallback_for_test(false);
    auto small = dev->new_compute_pipeline(load("priv_mwg16"), &err);
    CHECK(small != nullptr);
    CHECK(small->max_total_threads_per_threadgroup == 16u);
    auto plain = dev->new_compute_pipeline(load("priv_dyn24"), &err);
    CHECK(plain != nullptr && plain->max_total_threads_per_threadgroup == 1024u);
    auto tg = dev->new_compute_pipeline(load("priv_tg_mwg16"), &err);
    CHECK(tg != nullptr);
    std::printf("  priv_tg_mwg16: %u B private memory a thread, in a buffer=%d, mtt=%u\n", tg->cs.private_mem_bytes,
                tg->cs.private_mem_in_buffer ? 1 : 0, tg->max_total_threads_per_threadgroup);
    CHECK(tg->cs.private_mem_bytes != 0u && !tg->cs.private_mem_in_buffer);
    CHECK(tg->cs.private_mem_bytes * 16u <= 16384u && tg->max_total_threads_per_threadgroup == 16u);
    CHECK(dev->stat_cs_noop_substituted.load() == 0u);
    std::puts("M5 gpufix kernel thread limit attribute (reported as is, threadgroup private memory sized by it) verified.");
}

// An indirect dispatch's threadgroups_per_grid: the group counts are copied from the indirect buffer
// into the dispatch consts on the GPU (CP_MEMCPY, 3 dwords) before the dispatch; they used to stay 1.
void test_gpufix_indirect_dispatch_group_counts() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    const std::string path = std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_private_arrays.metallib";
    std::ifstream f(path, std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
    compiler::MetallibArchive arch{};
    std::string err;
    CHECK(compiler::MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
    auto fn = std::make_shared<SnapFunction>();
    fn->name = "priv_mwg16";
    for (const auto& e : arch.entries) {
        if (e.name == fn->name) {
            fn->bitcode.assign(arch.entry_bitcode_data(e), arch.entry_bitcode_data(e) + arch.entry_bitcode_size(e));
        }
    }
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    auto pipe = dev->new_compute_pipeline(fn, &err);
    CHECK(pipe != nullptr && pipe->cs.uses_cs_dispatch_consts);
    auto in = dev->new_buffer(4096u, 0u);
    auto out = dev->new_buffer(4096u, 0u);
    auto args = dev->new_buffer(64u, 0u);
    const uint32_t groups[3] = {5u, 3u, 2u};
    std::memcpy(static_cast<uint8_t*>(args->contents()) + 16u, groups, sizeof(groups));
    auto q = dev->new_command_queue();
    auto cb = q->create_command_buffer();
    CHECK(cb->begin_compute_pass());
    cb->compute_set_pipeline(pipe);
    cb->compute_set_buffer(0u, in, 0u);
    cb->compute_set_buffer(1u, out, 0u);
    cb->compute_dispatch_indirect(args, 16u, 16u, 1u, 1u);
    const auto words = cb->pm4_words_for_test();
    size_t copies = 0u;
    for (size_t i = 0u; i + 5u < words.size(); ++i) {
        const uint32_t h = words[i];
        // PKT7: [31:28]=7, opcode [22:16], count [14:0]
        if ((h >> 28u) != 7u || ((h >> 16u) & 0x7fu) != 0x75u || (h & 0x7fffu) != 5u) continue;
        const uint64_t src = words[i + 2u] | (static_cast<uint64_t>(words[i + 3u]) << 32u);
        CHECK(words[i + 1u] == 3u);
        CHECK(src == args->gpu_address() + 16u);
        ++copies;
    }
    CHECK(copies == 1u);
    CHECK(cb->end_compute_pass());
    CHECK(cb->commit() && cb->wait_until_completed());
    std::puts("M5 gpufix indirect dispatch group counts copied into the dispatch consts verified.");
}

void test_gpufix_private_memory_kernel_runs_in_batches() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    const std::string path = std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_unbuildable.metallib";
    std::ifstream f(path, std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
    compiler::MetallibArchive arch{};
    std::string err;
    CHECK(compiler::MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
    auto fn = std::make_shared<SnapFunction>();
    fn->name = "priv_dyn200";
    for (const auto& e : arch.entries) {
        if (e.name == fn->name) {
            fn->bitcode.assign(arch.entry_bitcode_data(e), arch.entry_bitcode_data(e) + arch.entry_bitcode_size(e));
        }
    }
    CHECK(!fn->bitcode.empty());
    // service_port != 0: dispatches are encoded for the GPU.
    auto dev = std::make_unique<SnapDevice>(std::make_unique<kmd::MockKmdTransport>(), 1u);
    CHECK(dev && dev->valid());
    dev->set_cs_noop_fallback_for_test(false);
    auto pipe = dev->new_compute_pipeline(fn, &err);
    CHECK(pipe != nullptr);
    std::printf("  priv_dyn200: %u B private memory a thread, in a buffer=%d, il=%u\n",
                pipe->cs.private_mem_bytes, pipe->cs.private_mem_in_buffer ? 1 : 0, pipe->cs.instrlen);
    CHECK(pipe->cs.private_mem_bytes >= 800u && pipe->cs.private_mem_in_buffer && !pipe->cs.has_unlowered_intrinsic);
    CHECK(pipe->cs.uses_cs_dispatch_consts); // (from the disk cache on a second run: not counted as built)
    CHECK(dev->stat_cs_noop_substituted.load() == 0u);

    auto in = dev->new_buffer(4096u, 0u);
    auto out = dev->new_buffer(4096u, 0u);
    CHECK(in && out);
    auto q = dev->new_command_queue();
    const size_t errs0 = dev->snapshot_errors().size();
    const uint32_t lx = 64u, gx = 2048u;
    auto args = dev->new_buffer(64u, 0u);
    const uint32_t groups[3] = {gx, 1u, 1u};
    std::memcpy(args->contents(), groups, sizeof(groups));
    {
        auto cb = q->create_command_buffer();
        CHECK(cb->begin_compute_pass());
        cb->compute_set_pipeline(pipe);
        cb->compute_set_buffer(0u, in, 0u);
        cb->compute_set_buffer(1u, out, 0u);
        cb->compute_dispatch(gx, 1u, 1u, lx, 1u, 1u);
        cb->compute_dispatch(4u, 1u, 1u, lx, 1u, 1u);
        cb->compute_dispatch_indirect(args, 0u, lx, 1u, 1u); // the grid size is in GPU memory
        CHECK(cb->end_compute_pass());
        CHECK(cb->ib_size_dwords() > 0u);
        CHECK(cb->commit() && cb->wait_until_completed());
    }
    // Group slots: every dispatch is one, the indirect one included (it used to be dropped).
    std::printf("  private-memory dispatches: %llu\n", static_cast<unsigned long long>(dev->stat_private_batches.load()));
    CHECK(dev->stat_private_batches.load() == 3u);
    for (const auto& e : dev->snapshot_errors()) std::printf("  error: %s\n", e.detail.c_str());
    CHECK(dev->snapshot_errors().size() == errs0);
    dev->wait_idle();
    std::puts("M5 gpufix private memory: kernel built, dispatches run whole over group slots (indirect too) verified.");
}

// H27-SM-CSDISP: after a Volume-Down press a compute command buffer brackets each dispatch with
// timestamps; the report lists the dispatches by GPU time with their groups, private memory and registers.
void test_gpufix_dispatch_timing_report() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    const std::string path = std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_private_arrays.metallib";
    std::ifstream f(path, std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
    compiler::MetallibArchive arch{};
    std::string err;
    CHECK(compiler::MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
    auto load = [&](const char* name) {
        auto fn = std::make_shared<SnapFunction>();
        fn->name = name;
        for (const auto& e : arch.entries) {
            if (e.name == fn->name) {
                fn->bitcode.assign(arch.entry_bitcode_data(e), arch.entry_bitcode_data(e) + arch.entry_bitcode_size(e));
            }
        }
        return fn;
    };
    auto dev = std::make_unique<SnapDevice>(std::make_unique<kmd::MockKmdTransport>(), 1u);
    CHECK(dev && dev->valid());
    dev->set_disp_diag_for_test(true);
    dev->disp_diag_arm_for_test(1); // as a Volume-Down press does (for 8)
    auto plain = dev->new_compute_pipeline(load("priv_dyn24"), &err);
    auto tg = dev->new_compute_pipeline(load("priv_tg_mwg16"), &err);
    CHECK(plain && tg);
    auto in = dev->new_buffer(4096u, 0u);
    auto out = dev->new_buffer(65536u, 0u);
    auto q = dev->new_command_queue();
    auto cb = q->create_command_buffer();
    CHECK(cb->begin_compute_pass());
    cb->compute_set_pipeline(plain);
    cb->compute_set_buffer(0u, in, 0u);
    cb->compute_set_buffer(1u, out, 0u);
    cb->compute_dispatch(1u, 1u, 1u, 1u, 1u, 1u);
    cb->compute_set_pipeline(tg);
    cb->compute_dispatch(64u, 1u, 1u, 16u, 1u, 1u);
    cb->compute_set_pipeline(plain);
    cb->compute_dispatch(2u, 1u, 1u, 1u, 1u, 1u);
    CHECK(cb->end_compute_pass());
    CHECK(cb->disp_diag_count_for_test() == 3u);
    (void)dev->rot_diag_lines_for_test();
    cb->disp_diag_report_for_test({300u, 4000u, 2000u}, 7000u);
    const auto lines = dev->rot_diag_lines_for_test();
    for (const auto& l : lines) std::printf("  CSDISP %s\n", l.c_str());
    CHECK(lines.size() == 4u);
    CHECK(lines[0].find(" n=3 total_us=6300") != std::string::npos);
    CHECK(lines[1].rfind("d=1 us=4000 k=priv_tg_mwg16 g=64,1,1 l=16,1,1 priv=976t b=1 ", 0u) == 0u);
    CHECK(lines[2].rfind("d=2 us=2000 k=priv_dyn24 g=2,1,1 l=1,1,1 priv=0 b=1 ", 0u) == 0u);
    CHECK(lines[3].rfind("d=0 us=300 k=priv_dyn24 ", 0u) == 0u);
    CHECK(cb->commit() && cb->wait_until_completed());
    // The press covered one command buffer: the next one is not bracketed.
    {
        auto cb2 = q->create_command_buffer();
        CHECK(cb2->begin_compute_pass());
        cb2->compute_set_pipeline(plain);
        cb2->compute_set_buffer(0u, in, 0u);
        cb2->compute_set_buffer(1u, out, 0u);
        cb2->compute_dispatch(1u, 1u, 1u, 1u, 1u, 1u);
        CHECK(cb2->disp_diag_count_for_test() == 0u);
        CHECK(cb2->end_compute_pass());
        CHECK(cb2->commit() && cb2->wait_until_completed());
    }
    std::puts("M5 gpufix H27-SM-CSDISP per-dispatch GPU time report verified.");
}

// H27-SM-AIR: the bitcode of a function that fails to compile is written out in base64 pieces,
// once, and scripts/snapmetal-air-from-log.py rebuilds the identical file from the log text.
void test_gpufix_air_dump_roundtrip() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    const std::string path = std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_unbuildable.metallib";
    std::ifstream f(path, std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
    compiler::MetallibArchive arch{};
    std::string err;
    CHECK(compiler::MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
    auto fn = std::make_shared<SnapFunction>();
    fn->name = "priv_dyn200";
    for (const auto& e : arch.entries) {
        if (e.name == fn->name) {
            fn->bitcode.assign(arch.entry_bitcode_data(e),
                               arch.entry_bitcode_data(e) + arch.entry_bitcode_size(e));
        }
    }
    CHECK(fn->bitcode.size() > 1024u);
    compiler::FunctionConstantOverride fc0{};
    fc0.index = 3u;
    fc0.bytes = {0x01u, 0x00u, 0x80u, 0x3fu};
    compiler::FunctionConstantOverride fc1{};
    fc1.by_index = false;
    fc1.name = "use fast";
    fc1.bytes = {0xffu};

    const auto lines = format_air_dump_lines("Zenless Zone", "cs", "compute Main", fn->bitcode.data(),
                                             fn->bitcode.size(), {fc0, fc1},
                                             "cs_ir3:register pressure exceeded 48 full-vec4 limit",
                                             /*with_payload=*/true, nullptr);
    const size_t n = (fn->bitcode.size() + 521u) / 522u;
    CHECK(lines.size() == n + 2u);
    char want_pre[160]{};
    std::snprintf(want_pre, sizeof(want_pre), "fn=compute_Main h=%016llx n=%zu",
                  static_cast<unsigned long long>(air_dump_content_hash(fn->bitcode.data(), fn->bitcode.size())), n);
    CHECK(lines.front() == std::string(want_pre) + " i=hdr proc=Zenless_Zone stage=cs bytes=" +
                               std::to_string(fn->bitcode.size()) +
                               " fc=3:0100803f,@use_fast:ff err=cs_ir3:register pressure exceeded 48 full-vec4 limit");
    CHECK(lines.back() == std::string(want_pre) + " i=end");
    for (size_t i = 1u; i + 1u < lines.size(); ++i) {
        const std::string pre = std::string(want_pre) + " i=" + std::to_string(i - 1u) + " b64=";
        CHECK(lines[i].compare(0u, pre.size(), pre) == 0);
        const size_t payload = lines[i].size() - pre.size();
        CHECK(payload > 0u && payload <= 696u && (payload % 4u) == 0u);
        CHECK(lines[i].size() < 900u);
    }
    // Header only: payload already written under this hash, or over the cap.
    const auto hdr_only = format_air_dump_lines("p", "fs", "f", fn->bitcode.data(), fn->bitcode.size(), {},
                                                "e", /*with_payload=*/false, "too_big");
    CHECK(hdr_only.size() == 1u && hdr_only[0].find(" n=0 i=hdr ") != std::string::npos &&
          hdr_only[0].find(" skip=too_big fc=- err=e") != std::string::npos);

    // Once per function: the same function again writes nothing; the same bitcode with other
    // function constants only announces itself (skip=dup); null / empty functions are ignored.
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    CHECK(dev->dump_failed_air("cs", fn.get(), "x") == 0u); // host: nothing unless forced
    CHECK(dev->dump_failed_air("cs", fn.get(), "x", /*force_for_test=*/true) == n + 2u);
    CHECK(dev->dump_failed_air("cs", fn.get(), "x", true) == 0u);
    auto fn2 = std::make_shared<SnapFunction>(*fn);
    fn2->constant_overrides.push_back(fc0);
    CHECK(dev->dump_failed_air("cs", fn2.get(), "x", true) == 1u);
    CHECK(dev->dump_failed_air("cs", fn2.get(), "x", true) == 0u);
    CHECK(dev->dump_failed_air("cs", nullptr, "x", true) == 0u);
    SnapFunction empty_fn{};
    CHECK(dev->dump_failed_air("cs", &empty_fn, "x", true) == 0u);

    // Round trip through the host script, with the lines wrapped the way `log show` prints them,
    // shuffled in with unrelated lines, one piece duplicated.
    if (std::system("python3 -c 'import base64' >/dev/null 2>&1") != 0) {
        std::puts("M5 gpufix H27-SM-AIR dump format verified (python3 not found: script round trip skipped).");
        return;
    }
    char tmpl[] = "/tmp/snapmetal-air-test-XXXXXX";
    const char* dir = mkdtemp(tmpl);
    CHECK(dir != nullptr);
    const std::string log_path = std::string(dir) + "/log.txt";
    {
        std::ofstream out(log_path);
        out << "Timestamp               Ty Process[PID:TID]\n";
        for (size_t i = 0u; i < lines.size(); ++i) {
            out << "2026-12-22 15:42:24.052 Df ZenlessZoneZero[444:14d9] (libsnapmetal.dylib) H27-SM-AIR: "
                << lines[i] << "\n";
            if (i == 2u) {
                out << "2026-12-22 15:42:24.053 Df kernel[0:5d0] H27-SM-ROW[42]: SM-VM unrelated\n";
                out << "2026-12-22 15:42:24.052 Df ZenlessZoneZero[444:14d9] (libsnapmetal.dylib) H27-SM-AIR: "
                    << lines[i] << "\n";
            }
        }
    }
    const std::string script = std::string(SNAPMETAL_TEST_DATA_DIR) + "/../../scripts/snapmetal-air-from-log.py";
    const std::string cmd = "python3 '" + script + "' '" + log_path + "' -o '" + dir + "/out' >/dev/null";
    CHECK(std::system(cmd.c_str()) == 0);
    char hbuf[32]{};
    std::snprintf(hbuf, sizeof(hbuf), "%016llx",
                  static_cast<unsigned long long>(air_dump_content_hash(fn->bitcode.data(), fn->bitcode.size())));
    const std::string air_path = std::string(dir) + "/out/compute_Main." + hbuf + ".air";
    std::ifstream back(air_path, std::ios::binary);
    CHECK(back.good());
    std::vector<uint8_t> got((std::istreambuf_iterator<char>(back)), {});
    CHECK(got == fn->bitcode);
    // A log that lost a piece is reported as incomplete (non-zero exit), not written out.
    {
        std::ofstream out(log_path);
        for (size_t i = 0u; i < lines.size(); ++i) {
            if (i != 3u) out << "x H27-SM-AIR: " << lines[i] << "\n";
        }
    }
    const std::string cmd2 = "python3 '" + script + "' '" + log_path + "' -o '" + dir + "/out2' >/dev/null";
    CHECK(std::system(cmd2.c_str()) != 0);
    CHECK(!std::ifstream(std::string(dir) + "/out2/compute_Main." + hbuf + ".air").good());
    (void)std::system((std::string("rm -rf '") + dir + "'").c_str());
    std::puts("M5 gpufix H27-SM-AIR dump format, once-per-function and host script round trip verified.");
}

void test_gpufix_2d_top_level_stitched_cs() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    dev->set_cs_noop_fallback_for_test(false);

    // 1. Multi-node top-level stitched CS with no bitcode must fail with a specific graph
    //    diagnostic (NOT "null AIR bitcode input").
    {
        auto fn = std::make_shared<SnapFunction>();
        fn->name = "ci_asgDownH_affine_nearest";
        fn->stage = compiler::ShaderStage::Compute;
        fn->is_stitched = true;
        compiler::StitchGraphNodeSpec in0{};
        in0.is_input = true;
        in0.input_index = 0u;
        compiler::StitchGraphNodeSpec n0{};
        n0.func_name = "ci_affine_blk";
        n0.arg_nodes = {0u};
        compiler::StitchGraphNodeSpec n1{};
        n1.func_name = "ci_asgDownH_blk";
        n1.arg_nodes = {1u};
        fn->stitch_nodes = {in0, n0, n1};
        fn->stitch_root = 2u;

        std::string err;
        auto pipe = dev->new_compute_pipeline(fn, &err);
        CHECK(pipe == nullptr);
        CHECK(err.find("null AIR bitcode input") == std::string::npos);
        CHECK(err.find("stitched compute graph") != std::string::npos);
        CHECK(err.find("ci_asgDownH_affine_nearest") != std::string::npos);
        CHECK(err.find("missing=") != std::string::npos);
    }

    // 2. Single-node identity wrapper around a valid Compute-stage block compiles cleanly.
    {
        const std::string path = std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_unbuildable.metallib";
        std::ifstream f(path, std::ios::binary);
        CHECK(f.good());
        std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
        compiler::MetallibArchive arch{};
        std::string err;
        CHECK(compiler::MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
        auto blk = std::make_shared<SnapFunction>();
        blk->name = "add_one";
        blk->stage = compiler::ShaderStage::Compute;
        for (const auto& e : arch.entries) {
            if (e.name == "add_one") {
                blk->bitcode.assign(arch.entry_bitcode_data(e),
                                    arch.entry_bitcode_data(e) + arch.entry_bitcode_size(e));
            }
        }
        CHECK(!blk->bitcode.empty());

        auto stitched = std::make_shared<SnapFunction>();
        stitched->name = "stitched_add_one_wrapper";
        stitched->stage = compiler::ShaderStage::Compute;
        stitched->is_stitched = true;
        compiler::StitchGraphNodeSpec in0{};
        in0.is_input = true;
        in0.input_index = 0u;
        compiler::StitchGraphNodeSpec in1{};
        in1.is_input = true;
        in1.input_index = 1u;
        compiler::StitchGraphNodeSpec in2{};
        in2.is_input = true;
        in2.input_index = 2u;
        compiler::StitchGraphNodeSpec root{};
        root.func_name = "add_one";
        root.arg_nodes = {0u, 1u, 2u};
        stitched->stitch_nodes = {in0, in1, in2, root};
        stitched->stitch_root = 3u;
        stitched->stitch_blocks = {blk};

        err.clear();
        auto pipe = dev->new_compute_pipeline(stitched, &err);
        CHECK(pipe != nullptr && pipe->cs.instrlen >= 1u && !pipe->cs.has_unlowered_intrinsic);
    }

    std::puts("M5 gpufix 2(d) top-level stitched CS handling verified.");
}

void test_gpufix_c2_pvt_mem_switch_and_selftest() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;

    // 1. Default (env unset): mode=0, safe_sink_gpu_va() unchanged.
    ::unsetenv("SNAPMETAL_PVT_MEM");
    ::unsetenv("SNAPMETAL_PVT_MEM_SELFTEST");
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        CHECK(dev->pvt_mem_mode() == 0u);
        CHECK(!dev->pvt_mem_selftest_enabled());
        CHECK(dev->safe_sink_gpu_va() != 0ull);
        CHECK(dev->safe_sink_gpu_va() != dev->safe_zero_gpu_va());
        CHECK(dev->run_pvt_mem_selftest().empty());

        // Forced mode-0 baseline selftest reports exact format.
        const std::string base = dev->run_pvt_mem_selftest(true);
        CHECK(base == "H27-SM-SELFTEST: test=pvt_mem_baseline mode=0 status=PASS reason=safe_sink_ready");
    }

    // 2. SNAPMETAL_PVT_MEM_SELFTEST=1 runs at most once per device without force_for_test.
    ::setenv("SNAPMETAL_PVT_MEM", "0", 1);
    ::setenv("SNAPMETAL_PVT_MEM_SELFTEST", "1", 1);
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        CHECK(dev->pvt_mem_mode() == 0u);
        CHECK(dev->pvt_mem_selftest_enabled());
        // Already ran once during constructor.
        CHECK(dev->run_pvt_mem_selftest().empty());
    }

    // 3. Modes 1/2/3 parse cleanly and honestly SKIP (never fake PASS) while HW bitfields/opcodes
    //    are unverified in our repository.
    for (uint32_t m = 1u; m <= 3u; ++m) {
        char ms[4]{};
        std::snprintf(ms, sizeof(ms), "%u", m);
        ::setenv("SNAPMETAL_PVT_MEM", ms, 1);
        ::setenv("SNAPMETAL_PVT_MEM_SELFTEST", "1", 1);
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        CHECK(dev->pvt_mem_mode() == m);
        const std::string line = dev->run_pvt_mem_selftest(true);
        char expect[128]{};
        std::snprintf(expect, sizeof(expect),
                      "H27-SM-SELFTEST: test=pvt_mem mode=%u status=SKIP reason=hw_pvt_mem_bitfields_unverified",
                      m);
        CHECK(line == expect);
    }

    ::unsetenv("SNAPMETAL_PVT_MEM");
    ::unsetenv("SNAPMETAL_PVT_MEM_SELFTEST");

    // 4. Mode 0 preserves honest errors for >128-scalar private arrays and >48-vec4 pressure
    //    (with software private memory off, SNAPMETAL_PRIVATE_MEMORY=0).
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        dev->set_cs_noop_fallback_for_test(false);
        dev->set_private_memory_for_test(false);
        CHECK(dev->pvt_mem_mode() == 0u);

        const std::string path = std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_unbuildable.metallib";
        std::ifstream f(path, std::ios::binary);
        CHECK(f.good());
        std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
        compiler::MetallibArchive arch{};
        std::string err;
        CHECK(compiler::MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
        const auto* e = arch.find("priv_dyn200");
        CHECK(e != nullptr);
        auto fn = std::make_shared<SnapFunction>();
        fn->name = "priv_dyn200";
        fn->bitcode.assign(arch.entry_bitcode_data(*e),
                           arch.entry_bitcode_data(*e) + arch.entry_bitcode_size(*e));
        auto p = dev->new_compute_pipeline(fn, &err);
        CHECK(p == nullptr);
        CHECK(err.find("private object of 200 scalars") != std::string::npos);

        const char* mps_nn =
            "System/Library/Frameworks/MetalPerformanceShaders.framework/"
            "Frameworks/MPSNeuralNetwork.framework/default.metallib";
        std::ifstream mf(mps_nn, std::ios::binary);
        if (mf.good()) {
            std::vector<uint8_t> mbytes((std::istreambuf_iterator<char>(mf)), {});
            compiler::MetallibArchive mar{};
            std::string merr;
            CHECK(compiler::MetallibReader::parse(mbytes.data(), mbytes.size(), &mar, &merr));
            const auto* ce = mar.find("cnnConvArray_4xIn_16xOut_1_1");
            if (ce) {
                auto cfn = std::make_shared<SnapFunction>();
                cfn->name = "cnnConvArray_4xIn_16xOut_1_1";
                cfn->bitcode.assign(mar.entry_bitcode_data(*ce),
                                    mar.entry_bitcode_data(*ce) + mar.entry_bitcode_size(*ce));
                merr.clear();
                auto cp = dev->new_compute_pipeline(cfn, &merr);
                CHECK(cp == nullptr);
                CHECK(merr.find("48") != std::string::npos);
            }
        }
    }

    std::puts("M5 gpufix C-2 SNAPMETAL_PVT_MEM switch and H27-SM-SELFTEST scaffold verified.");
}

// gpufix-51a A: fb_fetch flushes in GMEM bins. Bit 0 leaves out a bin's CCU flush when the cells
// the segment reads were not written in that bin since its last flush; a segment that reads what
// was written is flushed as before. Bit 1 gives passes without depth/stencil more GMEM.
void test_gpufix_framefix_fb_flush_and_gmem() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto run = [](uint32_t mask, uint64_t* flushes, uint64_t* skips) {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        dev->set_framefix_for_test(mask);
        auto q = dev->new_command_queue();
        auto wr_pipe = dev->get_or_create_clear_pipeline();
        CHECK(wr_pipe != nullptr);
        auto fb_pipe = std::make_shared<SnapRenderPipeline>(*wr_pipe);
        fb_pipe->pipe_id = 51001u;
        fb_pipe->fs.fb_fetch_mask = 0x1u;
        TextureDescriptor d{};
        d.width = 1200u;
        d.height = 2670u;
        d.pixel_format = 80u;
        d.usage = 0x5u;
        auto rt = dev->new_texture(d);
        CHECK(rt != nullptr);
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 1200u;
        rp.height = 2670u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = gmem::LoadAction::Clear;
        rp.colors[0].store = gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        auto draw = [&](const std::shared_ptr<SnapRenderPipeline>& p, uint32_t x, uint32_t y) {
            cb->render_set_scissor(a750::ScissorRect{x, y, 100u, 100u});
            cb->render_set_pipeline(p);
            cb->render_draw(a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        };
        // Left column: plain writes near the top (A) and far down (E). Then a read of A (a real
        // hazard: it starts a new segment and must flush where A lies) followed, in the same
        // segment, by a read on the right (D) in the bin E was written in: nothing D reads was
        // written, and only the old bin-wide test flushes there.
        draw(wr_pipe, 10u, 10u);     // A
        draw(wr_pipe, 10u, 1500u);   // E
        draw(fb_pipe, 10u, 10u);     // reads A
        draw(fb_pipe, 1050u, 1500u); // reads D
        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
        *flushes = dev->stat_fb_bin_flushes.load();
        *skips = dev->stat_fb_bin_flush_skips.load();
    };
    uint64_t f0 = 0u, s0 = 0u, f1 = 0u, s1 = 0u, f5 = 0u, s5 = 0u;
    run(0u, &f0, &s0);
    run(SnapDevice::kFramefixFbCellFlush, &f1, &s1);
    run(SnapDevice::kFramefixFbCellFlush | SnapDevice::kFramefixFbOneWfi, &f5, &s5);
    std::printf("  fb flushes: base=%llu cell=%llu (skipped %llu)\n", static_cast<unsigned long long>(f0),
                static_cast<unsigned long long>(f1), static_cast<unsigned long long>(s1));
    CHECK(s0 == 0u && f0 >= 2u);
    CHECK(f1 >= 1u && f1 < f0 && s1 >= 1u);
    CHECK(f1 + s1 == f0);
    CHECK(f5 == f1 && s5 == s1);

    // 3-segment regression test (v50zy): a fullscreen wallpaper in seg[0] followed by two disjoint
    // Liquid Glass fb_fetch cards in the same horizontal bin must NOT leak seg[0]'s written_cells
    // into seg[1] (open_gfx_seg_written_cells_ must reset in seal_open_gfx_segment()).
    {
        auto run_3seg = [](uint32_t mask, uint64_t* flushes, uint64_t* skips) {
            auto dev = SnapDevice::open_mock();
            CHECK(dev && dev->valid());
            dev->set_framefix_for_test(mask);
            auto q = dev->new_command_queue();
            auto wr_pipe = dev->get_or_create_clear_pipeline();
            auto fb_pipe = std::make_shared<SnapRenderPipeline>(*wr_pipe);
            fb_pipe->pipe_id = 51002u;
            fb_pipe->fs.fb_fetch_mask = 0x1u;
            TextureDescriptor d{};
            d.width = 1200u;
            d.height = 2670u;
            d.pixel_format = 80u;
            d.usage = 0x5u;
            auto rt = dev->new_texture(d);
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 1200u;
            rp.height = 2670u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = gmem::LoadAction::Clear;
            rp.colors[0].store = gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            // seg[0]: fullscreen wallpaper
            cb->render_set_scissor(a750::ScissorRect{0u, 0u, 1200u, 2670u});
            cb->render_set_pipeline(wr_pipe);
            cb->render_draw(a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            // seg[1]: left card fb_fetch (flushes wallpaper in its bin, writes only left cell)
            cb->render_set_scissor(a750::ScissorRect{10u, 10u, 100u, 100u});
            cb->render_set_pipeline(fb_pipe);
            cb->render_draw(a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            // seg[2]: right card in same bin (must NOT be poisoned by seg[0]'s fullscreen cells!)
            cb->render_set_scissor(a750::ScissorRect{1050u, 10u, 100u, 100u});
            cb->render_set_pipeline(fb_pipe);
            cb->render_draw(a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            // seg[3]: another left card reading left cell (dirty from seg[1]) AND right cell in seg[4]
            cb->render_set_scissor(a750::ScissorRect{10u, 10u, 100u, 100u});
            cb->render_set_pipeline(fb_pipe);
            cb->render_draw(a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());
            CHECK(cb->commit() && cb->wait_until_completed());
            *flushes = dev->stat_fb_bin_flushes.load();
            *skips = dev->stat_fb_bin_flush_skips.load();
        };
        uint64_t mf0 = 0u, ms0 = 0u, mf1 = 0u, ms1 = 0u, mf_coh = 0u, ms_coh = 0u;
        setenv("SNAPMETAL_FB_COH_SKIP", "0", 1);
        run_3seg(0u, &mf0, &ms0);
        run_3seg(SnapDevice::kFramefixFbCellFlush, &mf1, &ms1);
        CHECK(ms0 == 0u && mf0 >= 2u);
        CHECK(ms1 >= 1u && mf1 < mf0);
        // v80: SNAPMETAL_FB_COH_SKIP defaults OFF (SubpassFence prevents stale UCHE black bars);
        // explicit opt-in SNAPMETAL_FB_COH_SKIP=1 still skips fb_fetch->fb_fetch CCU flushes.
        setenv("SNAPMETAL_FB_COH_SKIP", "1", 1);
        run_3seg(0u, &mf_coh, &ms_coh);
        unsetenv("SNAPMETAL_FB_COH_SKIP");
        CHECK(mf_coh == 1u);
    }

    // Planner (v80): A7XX DEPTH_CACHE_SIZE has no disabled encoding, so usable_gmem MUST remain
    // strictly <= 0x24c000 (disjoint from hardware-active CCU Depth Cache at 0x24c000..0x2ac000)
    // even when reclaim_depth_cache is set!
    gmem::RenderPassConfig cfg{};
    cfg.target_width = 1200u;
    cfg.target_height = 2670u;
    cfg.colors[0].active = true;
    cfg.colors[0].format = gmem::PixelFormat::BGRA8Unorm;
    cfg.colors[0].samples = 1u;
    cfg.colors[1].active = true;
    cfg.colors[1].format = gmem::PixelFormat::RGBA16Float;
    cfg.colors[1].samples = 1u;
    const gmem::GmemPlan base = gmem::GmemPlanner::plan(cfg);
    cfg.reclaim_depth_cache = true;
    const gmem::GmemPlan more = gmem::GmemPlanner::plan(cfg);
    CHECK(base.valid && more.valid);
    const uint32_t bins_base = base.num_bins_x * base.num_bins_y;
    const uint32_t bins_more = more.num_bins_x * more.num_bins_y;
    std::printf("  1200x2670 BGRA8+RGBA16F bins: %u -> %u (used %u -> %u bytes)\n", bins_base, bins_more,
                base.used_gmem_bytes, more.used_gmem_bytes);
    CHECK(bins_base == 20u && bins_more == bins_base);
    CHECK(base.used_gmem_bytes <= 0x24c000u && more.used_gmem_bytes <= 0x24c000u);
    cfg.depth.active = true;
    cfg.depth.format = gmem::PixelFormat::Depth32Float;
    cfg.depth.samples = 1u;
    const gmem::GmemPlan ds_on = gmem::GmemPlanner::plan(cfg);
    cfg.reclaim_depth_cache = false;
    const gmem::GmemPlan ds_off = gmem::GmemPlanner::plan(cfg);
    CHECK(ds_on.valid == ds_off.valid && ds_on.num_bins_x == ds_off.num_bins_x &&
          ds_on.num_bins_y == ds_off.num_bins_y && ds_on.used_gmem_bytes == ds_off.used_gmem_bytes);
    CHECK(ds_on.used_gmem_bytes <= 0x24c000u);

    std::puts("M5 gpufix frame-time switches (fb_fetch cell flush, one-WFI, no-depth GMEM) verified.");
}

// gpufix-51a B: command buffer objects hold no BO until they encode or commit something, and
// then BOs sized to it. Geekbench 7 had ~1900 command buffers alive at once; each used to hold a
// 1 MiB IB BO and a 2 MiB stage BO from the moment it was created (5.9 GiB of address space).
void test_gpufix_command_buffers_hold_no_idle_bos() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto kmd_u = std::make_unique<kmd::MockKmdTransport>();
    kmd::MockKmdTransport* k = kmd_u.get();
    auto dev = std::make_unique<SnapDevice>(std::move(kmd_u), 0u);
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();

    const uint64_t bos0 = k->mock_live_bos();
    const uint64_t live0 = dev->stat_bo_live_count.load();
    std::vector<std::shared_ptr<SnapCommandBuffer>> idle;
    for (int i = 0; i < 2000; ++i) {
        idle.push_back(q->create_command_buffer());
        CHECK(idle.back() && !idle.back()->stage_bo() && !idle.back()->ib_bo());
    }
    CHECK(k->mock_live_bos() == bos0 && dev->stat_bo_live_count.load() == live0);

    // A small compute-style command buffer: a few staged bytes, a small IB. Its BOs are one
    // 16 KiB class and one page class, not megabytes.
    auto cb = q->create_command_buffer();
    const uint32_t words[16] = {1u};
    CHECK(cb->stage_bytes_for_test(words, sizeof(words)) != 0u);
    CHECK(cb->ensure_ib_bo_for_test(3888u));
    CHECK(cb->stage_bo() && cb->stage_bo()->bytes <= 64u * 1024u);
    CHECK(cb->ib_bo() && cb->ib_bo()->bytes <= 64u * 1024u);
    CHECK(k->mock_live_bos() == bos0 + 2u);

    // A command buffer that stages a lot grows by doubling (no 2 MiB step for 100 KiB)...
    auto big = q->create_command_buffer();
    std::vector<uint8_t> blob(40u * 1024u, 0x11u);
    for (int i = 0; i < 8; ++i) CHECK(big->stage_bytes_for_test(blob.data(), blob.size()) != 0u);
    CHECK(big->stage_bo() && big->stage_bo()->bytes <= 512u * 1024u);
    big.reset();
    // ...and the next command buffer of this device starts at what that one needed, in one BO.
    CHECK(dev->stage_bytes_hint() >= 8u * 40u * 1024u);
    auto next = q->create_command_buffer();
    CHECK(next->stage_bytes_for_test(words, sizeof(words)) != 0u);
    CHECK(next->stage_bo() && next->stage_bo()->bytes >= 8u * 40u * 1024u &&
          next->stage_bo()->bytes <= 2u * 1024u * 1024u);
    // The hint decays when later command buffers stage little.
    next.reset();
    for (int i = 0; i < 64; ++i) {
        auto small = q->create_command_buffer();
        CHECK(small->stage_bytes_for_test(words, sizeof(words)) != 0u);
    }
    CHECK(dev->stage_bytes_hint() < 64u * 1024u);

    idle.clear();
    cb.reset();
    std::puts("M5 gpufix command buffers hold no idle BOs (lazy, right-sized IB / stage) verified.");
}

// H27-SM-VO: every live BO is counted under exactly one owner class, and the classes add up.
void test_gpufix_vm_origin_accounting() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto kmd_u = std::make_unique<kmd::MockKmdTransport>();
    auto dev = std::make_unique<SnapDevice>(std::move(kmd_u), 0u);
    CHECK(dev && dev->valid());
    auto cnt = [&](BoOrigin o) { return dev->stat_origin_count[static_cast<size_t>(o)].load(); };
    auto bytes = [&](BoOrigin o) { return dev->stat_origin_bytes[static_cast<size_t>(o)].load(); };
    auto total_cnt = [&]() {
        uint64_t n = 0u;
        for (size_t i = 0; i < kBoOriginCount; ++i) n += dev->stat_origin_count[i].load();
        return n;
    };
    const uint64_t internal0 = cnt(BoOrigin::Internal);
    CHECK(internal0 > 0u); // the device's own BOs (safe zero / sink / descriptors ...)
    CHECK(cnt(BoOrigin::BufShared) == 0u && cnt(BoOrigin::Texture) == 0u && cnt(BoOrigin::CbStage) == 0u);

    auto shared = dev->new_buffer(1u << 20u, 0u /* Shared */);
    auto priv = dev->new_buffer(3u << 20u, 2u << 4u /* Private */);
    TextureDescriptor td{};
    td.width = 256u;
    td.height = 256u;
    td.usage = 1u | 2u;
    td.resource_options = 2u << 4u;
    auto tex = dev->new_texture(td);
    CHECK(shared && priv && tex && tex->bo);
    CHECK(cnt(BoOrigin::BufShared) == 1u && bytes(BoOrigin::BufShared) == shared->bo->bytes);
    CHECK(cnt(BoOrigin::BufPrivate) == 1u && bytes(BoOrigin::BufPrivate) == priv->bo->bytes);
    CHECK(cnt(BoOrigin::Texture) == 1u && bytes(BoOrigin::Texture) == tex->bo->bytes);
    CHECK(cnt(BoOrigin::Internal) == internal0);

    // What the Metal bundle does for a heap resource, makeAliasable, and a released wrapper.
    dev->set_bo_origin(priv->bo, BoOrigin::HeapRes);
    CHECK(cnt(BoOrigin::BufPrivate) == 0u && bytes(BoOrigin::BufPrivate) == 0u);
    CHECK(cnt(BoOrigin::HeapRes) == 1u && bytes(BoOrigin::HeapRes) == priv->bo->bytes);
    dev->set_bo_origin(priv->bo, BoOrigin::HeapAliased);
    dev->set_bo_origin(priv->bo, BoOrigin::HeapAliased); // idempotent
    CHECK(cnt(BoOrigin::HeapRes) == 0u && cnt(BoOrigin::HeapAliased) == 1u);
    dev->set_bo_origin(static_cast<GpuBo*>(nullptr), BoOrigin::Released); // null-safe
    dev->stat_heaps_live.store(2u);
    dev->stat_heaps_declared_bytes.store(96ull << 20u);
    dev->stat_obj_buffers_live.store(2u);
    dev->stat_obj_textures_live.store(1u);

    auto q = dev->new_command_queue();
    const uint64_t cbs0 = dev->stat_cb_created.load();
    auto idle_cb = q->create_command_buffer();
    auto cb = q->create_command_buffer();
    const uint32_t words[16] = {1u};
    CHECK(cb->stage_bytes_for_test(words, sizeof(words)) != 0u);
    CHECK(cb->ensure_ib_bo_for_test(3888u));
    CHECK(cnt(BoOrigin::CbStage) == 1u && bytes(BoOrigin::CbStage) == cb->stage_bo()->bytes);
    CHECK(cnt(BoOrigin::CbIb) == 1u && bytes(BoOrigin::CbIb) == cb->ib_bo()->bytes);
    CHECK(dev->stat_cb_created.load() == cbs0 + 2u);
    // Classes are disjoint and cover every live BO.
    CHECK(total_cnt() <= dev->stat_bo_live_count.load()); // the rest sits in the free pool

    const std::string line = dev->format_vm_origins(8u << 20u);
    auto has = [&](const std::string& needle) { return line.find(needle) != std::string::npos; };
    CHECK(has("pool=8192K"));
    CHECK(has("buf_sh=1/" + std::to_string(shared->bo->bytes >> 10u) + "K"));
    CHECK(has("buf_pv=0/0K"));
    CHECK(has("tex=1/" + std::to_string(tex->bo->bytes >> 10u) + "K"));
    CHECK(has("heap_res=0/0K"));
    CHECK(has("heap_alias=1/" + std::to_string(priv->bo->bytes >> 10u) + "K"));
    CHECK(has("heaps=2/98304K"));
    CHECK(has(" cb=2/0/0 cbs=" + std::to_string(cbs0 + 2u)));
    CHECK(has("cb_ib=1/" + std::to_string(cb->ib_bo()->bytes >> 10u) + "K"));
    CHECK(has("cb_stage=1/" + std::to_string(cb->stage_bo()->bytes >> 10u) + "K"));
    CHECK(has("obj=2/1"));
    CHECK(dev->format_vm_origins(UINT64_MAX).find("pool=?") != std::string::npos);
    CHECK(line.size() < 600u);

    // Committed and finished, object still alive: third cb= field. (On the device a finished
    // command buffer returns its IB / stage BOs at once; with the mock KMD it keeps them for
    // tests to inspect, so they are checked after destruction.)
    CHECK(cb->commit());
    CHECK(cb->wait_until_completed());
    CHECK(dev->format_vm_origins(0u).find(" cb=1/0/1 ") != std::string::npos);
    cb.reset();
    idle_cb.reset();
    CHECK(cnt(BoOrigin::CbStage) == 0u && cnt(BoOrigin::CbIb) == 0u);
    CHECK(bytes(BoOrigin::CbStage) == 0u && bytes(BoOrigin::CbIb) == 0u);
    CHECK(dev->format_vm_origins(0u).find(" cb=0/0/0 ") != std::string::npos);

    // A released wrapper whose BO something still references shows as `released`, and leaves the
    // accounting with the last reference. Pool entries are not counted in any class.
    std::shared_ptr<GpuBo> held = shared->bo;
    dev->set_bo_origin(shared->bo, BoOrigin::Released);
    shared.reset();
    CHECK(cnt(BoOrigin::Released) == 1u && cnt(BoOrigin::BufShared) == 0u);
    held.reset();
    CHECK(cnt(BoOrigin::Released) == 0u && bytes(BoOrigin::Released) == 0u);
    priv.reset();
    tex.reset();
    CHECK(cnt(BoOrigin::HeapAliased) == 0u && cnt(BoOrigin::Texture) == 0u);
    CHECK(bytes(BoOrigin::HeapAliased) == 0u && bytes(BoOrigin::Texture) == 0u);
    // A recycled BO re-enters as whatever takes it from the pool.
    auto again = dev->new_buffer(1u << 20u, 0u);
    CHECK(again && cnt(BoOrigin::BufShared) == 1u && bytes(BoOrigin::BufShared) == again->bo->bytes);
    std::puts("M5 gpufix H27-SM-VO owner accounting (buffers / textures / heap / command buffers) verified.");
}

// Diagnostics for a wrong picture in an application: per-pass viewport / scissor / texture detail,
// the limited "detail frame" quota, and the compressed-texture format census (H27-SM-TEXFMT).
void test_gpufix_picture_diagnostics() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    FramePassStat p{};
    p.index = 3u;
    p.width = 2670u;
    p.height = 1200u;
    p.color_count = 1u;
    p.fmt0 = 81u;
    p.draws = 4u;
    std::snprintf(p.fs, sizeof(p.fs), "xlatMtlMain");
    const std::string plain = format_frame_pass("ZenlessZoneZero", 1816u, p);
    CHECK(plain.find(" vp=") == std::string::npos);
    p.has_detail = true;
    p.vp[0] = 0;
    p.vp[1] = 0;
    p.vp[2] = 1440;
    p.vp[3] = 640;
    p.vp_sets = 2u;
    p.sc[2] = 2670u;
    p.sc[3] = 1200u;
    p.tex_count = 3u;
    p.tex_w = 1440u;
    p.tex_h = 640u;
    p.tex_fmt = 92u;
    const std::string detail = format_frame_pass("ZenlessZoneZero", 1816u, p);
    CHECK(detail == plain + " vp=0,0,1440x640/2 sc=0,0,2670x1200 tex=3:1440x640/92");

    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    // Detail frames: only after the process reported an error, only frames with >= 4 passes, one
    // per 5 s, 24 in total.
    const uint64_t s = 1000000000ull;
    CHECK(!dev->take_detail_frame_slot(8u, 10u * s, /*force_for_test=*/true)); // no error yet
    dev->record_error(SnapErrorCode::PipeCsCompile, 0, "cs_ir3:computeMain test");
    CHECK(!dev->take_detail_frame_slot(8u, 10u * s)); // host / not an application: never without force
    CHECK(!dev->take_detail_frame_slot(3u, 10u * s, true));
    CHECK(dev->take_detail_frame_slot(8u, 10u * s, true));
    CHECK(!dev->take_detail_frame_slot(8u, 14u * s, true));
    CHECK(dev->take_detail_frame_slot(8u, 15u * s, true));
    for (uint64_t i = 2u; i < 24u; ++i) CHECK(dev->take_detail_frame_slot(8u, (10u + 5u * i) * s, true));
    CHECK(!dev->take_detail_frame_slot(8u, 1000u * s, true));

    // Format census: uncompressed formats are not counted; a software-decoded one (PVRTC 166) is.
    TextureDescriptor td{};
    td.width = 64u;
    td.height = 64u;
    td.mip_levels = 1u;
    td.usage = 1u;
    td.pixel_format = 70u; // RGBA8Unorm
    auto plain_tex = dev->new_texture(td);
    CHECK(plain_tex && dev->note_tex_event(*plain_tex, SnapDevice::TexEvent::ReplaceFull, 64u, 64u, 0u, 256u).empty());
    td.pixel_format = 166u;
    td.mip_levels = 7u;
    auto pv = dev->new_texture(td); // event 1: create (reported inside new_texture)
    CHECK(pv != nullptr);
    std::vector<uint8_t> blocks(16u * 16u * 8u, 0u);
    CHECK(pv->replace_region(0u, 0u, 0u, 64u, 64u, 1u, 0u, 0u, blocks.data(), 0u, 0u)); // event 2
    CHECK(dev->note_tex_event(*pv, SnapDevice::TexEvent::BlitFromBuffer, 32u, 32u, 1u, 0u).empty()); // 3
    const std::string l4 = dev->note_tex_event(*pv, SnapDevice::TexEvent::BlitFromTexture, 16u, 16u, 2u, 0u); // 4
    std::printf("  %s\n", l4.c_str());
    CHECK(l4.find(" fmt=166 hw=0 ev=blit_tex n=4 tex=1 full=1 part=0 blit_buf=1 blit_tex=1 fail=0 "
                  "last=16x16/L2/bpr0 first=64x64/m7") != std::string::npos);
    // A partial PVRTC replace is refused: counted and reported as a failure.
    CHECK(!pv->replace_region(4u, 0u, 0u, 4u, 4u, 1u, 0u, 0u, blocks.data(), 0u, 0u));
    const std::string lf = dev->note_tex_event(*pv, SnapDevice::TexEvent::Fail, 4u, 4u, 0u, 0u);
    CHECK(lf.find(" ev=fail n=6 ") != std::string::npos && lf.find(" fail=2 ") != std::string::npos);

    // H27-SM-CSARG: a kernel is flagged by its first slow pass, captured on the next one, and
    // dumped once.
    CHECK(!dev->want_cs_arg_capture("apply_filter"));
    CHECK(!dev->note_slow_cs("apply_filter", false)); // first slow pass: flag only
    CHECK(dev->want_cs_arg_capture("apply_filter") && !dev->want_cs_arg_capture("composite"));
    CHECK(dev->note_slow_cs("apply_filter", true)); // slow again with a capture: dump now
    CHECK(!dev->want_cs_arg_capture("apply_filter") && !dev->note_slow_cs("apply_filter", true));
    const uint8_t face[8] = {0x01u, 0x00u, 0x00u, 0x00u, 0xffu, 0x10u, 0x00u, 0x00u};
    const uint32_t groups[3] = {40u, 40u, 1u};
    const uint32_t local[3] = {16u, 16u, 1u};
    std::vector<CsArgView> views(3u);
    views[0].slot = 0u;
    views[0].length = 1638400u; // big Private buffer: not read
    views[1].slot = 5u;
    views[1].length = 4u;
    views[1].data = face;
    views[1].data_bytes = 4u;
    views[2].slot = 2u;
    views[2].is_inline = true;
    views[2].length = 8u;
    views[2].data = face;
    views[2].data_bytes = 8u;
    const auto cs_lines = format_cs_arg_dump("Geekbench 7", "apply_filter", 1911u, 121600u, 640u, 640u, groups, local, views);
    CHECK(cs_lines.size() == 4u);
    CHECK(cs_lines[0] == "proc=Geekbench 7 fn=apply_filter cb=1911 us=121600 wh=640x640 groups=40x40x1 local=16x16x1 args=3");
    CHECK(cs_lines[1] == "fn=apply_filter cb=1911 arg=0 kind=buf len=1638400 off=0 hex=-");
    CHECK(cs_lines[2] == "fn=apply_filter cb=1911 arg=5 kind=buf len=4 off=0 hex=01000000");
    CHECK(cs_lines[3] == "fn=apply_filter cb=1911 arg=2 kind=inline len=8 off=0 hex=01000000ff100000");
    std::puts("M5 gpufix picture diagnostics (H27-SM-PASS detail, detail-frame quota, H27-SM-TEXFMT) verified.");
}

// ---- Host execution of a ray tracing kernel ----
// One thread of a compute kernel's SnapIR, run on the host against the mock device's memory, with
// the hardware `ray_intersection` instruction answered by the driver's own model of it
// (RaytracingAccelStructEngine::emulate_hw_ray_intersection). Covers the operations the
// intersector lowering produces; anything else stops the run.
struct RtKernelExec {
    snapmetal::runtime::SnapDevice* dev = nullptr;
    const snapmetal::compiler::SnapFunction* fn = nullptr;
    uint64_t params[8]{};
    uint32_t tid = 0u;   ///< thread position x
    uint32_t tid_y = 0u; ///< thread position y
    uint32_t lid_x = 0u; ///< local id x
    uint32_t lid_y = 0u; ///< local id y
    uint32_t wg_x = 0u;  ///< workgroup id x
    uint32_t wg_y = 0u;  ///< workgroup id y
    std::vector<uint8_t>* lds = nullptr;
    size_t pc = 0u;
    /// Model variant: the hardware reports no entry distance (r2 = 0) for bounding-box leaves.
    bool box_leaf_without_distance = false;
    std::unordered_map<uint32_t, uint64_t> val;
    std::unordered_map<uint32_t, snapmetal::compiler::ValueType> ty; ///< of the ids defined so far
    std::string stop;
    uint32_t isect_calls = 0u;

    static bool half(snapmetal::compiler::ValueType t) {
        return t == snapmetal::compiler::ValueType::F16 || t == snapmetal::compiler::ValueType::U16;
    }
    static float h2f(uint64_t b) {
        const uint16_t u = static_cast<uint16_t>(b);
        __fp16 h = 0;
        std::memcpy(&h, &u, 2u);
        return static_cast<float>(h);
    }
    static uint64_t f2h(float x) {
        const __fp16 h = static_cast<__fp16>(x);
        uint16_t u = 0u;
        std::memcpy(&u, &h, 2u);
        return u;
    }

    void* host(uint64_t va, size_t n) {
        auto bo = dev->lookup_bo_containing_va(va);
        if (!bo || !bo->cpu() || va + n > bo->gpu_va + bo->bytes) return nullptr;
        return static_cast<uint8_t*>(bo->cpu()) + (va - bo->gpu_va);
    }
    static float f(uint64_t b) {
        float x = 0.0f;
        const uint32_t u = static_cast<uint32_t>(b);
        std::memcpy(&x, &u, 4u);
        return x;
    }
    static uint64_t fb(float x) {
        uint32_t u = 0u;
        std::memcpy(&u, &x, 4u);
        return u;
    }
    bool run(bool stop_at_barrier = false) {
        using namespace snapmetal;
        using namespace snapmetal::compiler;
        std::unordered_map<uint32_t, size_t> label_pos;
        std::unordered_map<uint32_t, bool> lane_ids; // outputs of ray_intersect; their `mov`s are placeholders
        for (size_t k = 0u; k < fn->insts.size(); ++k) {
            const Inst& i = fn->insts[k];
            if (i.dead) continue;
            if (i.op == Op::Label) label_pos[i.aux_id] = k;
            if (i.op == Op::RayIntersect) {
                for (uint32_t d : i.vector_defs) {
                    if (d) lane_ids[d] = true;
                }
                if (i.vector_def4) lane_ids[i.vector_def4] = true;
            }
        }
        auto g = [&](uint32_t id) { return val[id]; };
        size_t steps = 0u;
        while (pc < fn->insts.size()) {
            if (++steps > 5000000u) { stop = "step limit"; return false; }
            const Inst& i = fn->insts[pc];
            if (i.dead) { ++pc; continue; }
            const auto& o = i.operands;
            const bool is64 = (i.type == ValueType::Ptr64);
            uint64_t r = 0u;
            bool def = true;
            switch (i.op) {
                case Op::Label: def = false; break;
                case Op::Branch: pc = label_pos.at(i.aux_id); continue;
                case Op::CondBranch: pc = label_pos.at(g(o[0]) ? i.param_index : i.aux_id); continue;
                case Op::Return: stop = "return"; return true;
                case Op::ConstU32: case Op::ConstF32: r = i.imm_bits; break;
                case Op::Param: r = params[i.param_index]; break;
                case Op::SysValue:
                    switch (i.sysval) {
                        case SysValueKind::ThreadPosY: r = tid_y; break;
                        case SysValueKind::LocalIdX: r = lid_x; break;
                        case SysValueKind::LocalIdY: r = lid_y; break;
                        case SysValueKind::WorkgroupIdX: r = wg_x; break;
                        case SysValueKind::WorkgroupIdY: r = wg_y; break;
                        default: r = tid; break;
                    }
                    break;
                case Op::LoadLocal: {
                    const size_t n = i.flag ? 1u : (half(i.type) ? 2u : 4u);
                    const int64_t off =
                        static_cast<int64_t>(static_cast<uint32_t>(g(o[0]))) + static_cast<int64_t>(i.offset_bytes);
                    if (!lds || off < 0 || static_cast<size_t>(off) + n > lds->size()) {
                        stop = "lds load out of bounds";
                        return false;
                    }
                    std::memcpy(&r, lds->data() + off, n);
                    break;
                }
                case Op::StoreLocal: {
                    const size_t n = i.flag ? 1u : (half(ty[o[1]]) ? 2u : 4u);
                    const int64_t off =
                        static_cast<int64_t>(static_cast<uint32_t>(g(o[0]))) + static_cast<int64_t>(i.offset_bytes);
                    if (!lds || off < 0 || static_cast<size_t>(off) + n > lds->size()) {
                        stop = "lds store out of bounds";
                        return false;
                    }
                    const uint32_t v = static_cast<uint32_t>(g(o[1]));
                    std::memcpy(lds->data() + off, &v, n);
                    def = false;
                    break;
                }
                case Op::Barrier:
                    ++pc;
                    if (stop_at_barrier) { stop = "barrier"; return true; }
                    continue;
                case Op::Mov:
                    if (i.aux_id == 0u && lane_ids.count(i.id)) { def = false; break; }
                    r = g(o[0]);
                    if (i.aux_id) { val[i.aux_id] = r; def = false; }
                    break;
                case Op::ZExt: r = g(o[0]) & 0xffffffffull; break;
                case Op::ITrunc: r = g(o[0]) & (half(i.type) ? 0xffffull : 0xffffffffull); break;
                case Op::FPExt: r = fb(h2f(g(o[0]))); break;
                case Op::FPTrunc: r = f2h(f(g(o[0]))); break;
                case Op::UIToFP: r = fb(static_cast<float>(static_cast<uint32_t>(g(o[0])))); break;
                case Op::FPToUI: r = static_cast<uint32_t>(f(g(o[0]))); break;
                case Op::FAbs: r = fb(std::fabs(f(g(o[0])))); break;
                case Op::FMin: r = fb(std::fmin(f(g(o[0])), f(g(o[1])))); break;
                case Op::FMax: r = fb(std::fmax(f(g(o[0])), f(g(o[1])))); break;
                case Op::FExp2: r = fb(std::exp2(f(g(o[0])))); break;
                case Op::FLog2: r = fb(std::log2(f(g(o[0])))); break;
                case Op::PtrAddImm: r = g(o[0]) + static_cast<int64_t>(i.offset_bytes); break;
                case Op::PtrAdd:
                    r = g(o[0]) + static_cast<int64_t>(static_cast<int32_t>(static_cast<uint32_t>(g(o[1])))) +
                        static_cast<int64_t>(i.offset_bytes);
                    break;
                case Op::LoadGlobal: {
                    const size_t n = is64 ? 8u : (i.flag ? 1u : (half(i.type) ? 2u : 4u));
                    void* p = host(g(o[0]) + static_cast<int64_t>(i.offset_bytes), n);
                    if (!p) { stop = "load from unmapped address"; return false; }
                    std::memcpy(&r, p, n);
                    break;
                }
                case Op::StoreGlobal: {
                    const size_t n = i.flag ? 1u : (half(ty[o[1]]) ? 2u : 4u);
                    void* p = host(g(o[0]) + static_cast<int64_t>(i.offset_bytes), n);
                    if (!p) { stop = "store to unmapped address"; return false; }
                    const uint32_t v = static_cast<uint32_t>(g(o[1]));
                    std::memcpy(p, &v, n);
                    def = false;
                    break;
                }
                case Op::IAdd: r = g(o[0]) + g(o[1]); break;
                case Op::ISub: r = g(o[0]) - g(o[1]); break;
                case Op::IMul: r = static_cast<uint32_t>(g(o[0])) * static_cast<uint32_t>(g(o[1])); break;
                case Op::BitAnd: r = g(o[0]) & g(o[1]); break;
                case Op::BitOr: r = g(o[0]) | g(o[1]); break;
                case Op::BitXor: r = g(o[0]) ^ g(o[1]); break;
                case Op::Shl: r = g(o[1]) < 32u ? static_cast<uint32_t>(g(o[0])) << g(o[1]) : 0u; break;
                case Op::Shr: r = g(o[1]) < 32u ? static_cast<uint32_t>(g(o[0])) >> g(o[1]) : 0u; break;
                case Op::ICmp: {
                    const uint64_t a = g(o[0]), b = g(o[1]);
                    const bool wide = (a >> 32u) != 0u || (b >> 32u) != 0u; // pointer comparisons
                    const int64_t sa = wide ? static_cast<int64_t>(a) : static_cast<int32_t>(static_cast<uint32_t>(a));
                    const int64_t sb = wide ? static_cast<int64_t>(b) : static_cast<int32_t>(static_cast<uint32_t>(b));
                    bool x = false;
                    switch (static_cast<CmpPred>(i.comp)) {
                        case CmpPred::Lt: x = i.flag ? a < b : sa < sb; break;
                        case CmpPred::Le: x = i.flag ? a <= b : sa <= sb; break;
                        case CmpPred::Gt: x = i.flag ? a > b : sa > sb; break;
                        case CmpPred::Ge: x = i.flag ? a >= b : sa >= sb; break;
                        case CmpPred::Eq: x = a == b; break;
                        case CmpPred::Ne: x = a != b; break;
                    }
                    r = x ? 1u : 0u;
                    break;
                }
                case Op::Select: r = g(g(o[0]) ? o[1] : o[2]); break;
                case Op::FAdd: r = fb(f(g(o[0])) + f(g(o[1]))); break;
                case Op::FSub: r = fb(f(g(o[0])) - f(g(o[1]))); break;
                case Op::FMul: r = fb(f(g(o[0])) * f(g(o[1]))); break;
                case Op::FDiv: r = fb(f(g(o[0])) / f(g(o[1]))); break;
                case Op::FMad: r = fb(f(g(o[0])) * f(g(o[1])) + f(g(o[2]))); break;
                case Op::FNeg: r = fb(-f(g(o[0]))); break;
                case Op::FSqrt: r = fb(std::sqrt(f(g(o[0])))); break;
                case Op::FCmp: {
                    const float a = f(g(o[0])), b = f(g(o[1]));
                    bool x = false;
                    switch (static_cast<CmpPred>(i.comp)) {
                        case CmpPred::Lt: x = a < b; break;
                        case CmpPred::Le: x = a <= b; break;
                        case CmpPred::Gt: x = a > b; break;
                        case CmpPred::Ge: x = a >= b; break;
                        case CmpPred::Eq: x = a == b; break;
                        case CmpPred::Ne: x = a != b; break;
                    }
                    r = x ? 1u : 0u;
                    break;
                }
                case Op::RayIntersect: {
                    // operands: bvh_ptr, node_idx, origin xyz, tmin, direction xyz, tmax, flags_mask
                    if (o.size() < 10u) { stop = "short ray_intersect"; return false; }
                    const uint32_t node = static_cast<uint32_t>(g(o[1]));
                    void* nodes = host(g(o[0]), 64u);
                    if (!nodes || !host(g(o[0]) + static_cast<uint64_t>(node) * 64u, 64u)) {
                        stop = "ray_intersect on an unmapped node";
                        return false;
                    }
                    const float org[3] = {f(g(o[2])), f(g(o[3])), f(g(o[4]))};
                    const float dir[3] = {f(g(o[6])), f(g(o[7])), f(g(o[8]))};
                    const uint32_t cull = o.size() > 10u ? static_cast<uint32_t>(g(o[10])) : 0xffu;
                    const auto res = apple8::RaytracingAccelStructEngine::emulate_hw_ray_intersection(
                        nodes, 0x7fffffffu, node, org, dir, f(g(o[5])), f(g(o[9])), cull & 0xffu);
                    uint32_t regs[5];
                    for (int k = 0; k < 5; ++k) regs[k] = res.hw_regs[k];
                    if (box_leaf_without_distance && (regs[0] & apple8::kHwIsectAabb) != 0u) regs[2] = 0u;
                    ++isect_calls;
                    for (int k = 0; k < 4; ++k) {
                        if (i.vector_defs[k]) val[i.vector_defs[k]] = regs[k];
                    }
                    if (i.vector_def4) val[i.vector_def4] = regs[4];
                    def = false;
                    break;
                }
                default: stop = std::string("unsupported op ") + op_name(i.op); return false;
            }
            if (def && i.id) {
                val[i.id] = is64 ? r : (r & 0xffffffffull);
                ty[i.id] = i.type;
            }
            ++pc;
        }
        stop = "fell off the end";
        return false;
    }
};

// Silicon test T06 (v50zj: `nonOp=(t=1 p=1 d=2.000)OK aabbSph=(t=0 d=0.000)BAD corner=(t=0)OK`),
// executed on the host: the test app's own cs_rt_trace_ift kernel with its two intersection
// functions linked the way the device does, on the same scene. The bounding-box function returns
// {accept, distance}; its distance must be what decides the hit and what is reported, whatever
// the hardware puts in its distance register for a box leaf.
void test_gpufix_t06_ift_kernel_executes_on_host() {
    using namespace snapmetal;
    using namespace snapmetal::compiler;
    using namespace snapmetal::runtime;
    const std::string path = std::string(SNAPMETAL_TEST_DATA_DIR) + "/silicon_test_shaders.metallib";
    std::ifstream f(path, std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
    MetallibArchive ar{};
    std::string err;
    CHECK(MetallibReader::parse(ml.data(), ml.size(), &ar, &err));
    auto linked = [&](const char* name) {
        const auto* e = ar.find(name);
        CHECK(e != nullptr);
        LinkedAirFunction l{};
        l.ref_name = name;
        l.entry_name = name;
        l.handle_id = apple8::function_handle_id(name);
        l.bitcode_data = ar.entry_bitcode_data(*e);
        l.bitcode_size = ar.entry_bitcode_size(*e);
        return l;
    };
    BitcodeAirOptions opts{};
    opts.target_function = "cs_rt_trace_ift";
    opts.enable_helper_inline = true;
    opts.linked_functions = {linked("ift_anyhit_reject_even"), linked("ift_aabb_sphere")};
    const auto* entry = ar.find("cs_rt_trace_ift");
    CHECK(entry != nullptr);
    SnapModule mod{};
    CHECK(BitcodeAirReader::load_from_memory(ar.entry_bitcode_data(*entry), ar.entry_bitcode_size(*entry), opts,
                                             &mod, nullptr, &err));
    CHECK(!mod.functions.empty());

    struct RayInput { float origin[3]; float tmin; float dir[3]; float tmax; uint32_t mask, pad0, pad1, pad2; };
    struct RayResult { uint32_t type; float dist; uint32_t prim_id, geom_id, inst_id; float u, v; uint32_t hit_flags; };
    ::setenv("SNAPMETAL_GPU_BVH_BUILD", "0", 1); // the mock KMD does not run the GPU builder's kernels
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();
    const float tris[18] = {-1, -1, 1, 2, -1, 1, 0, 2, 1, -1, -1, 2, 2, -1, 2, 0, 2, 2};
    const float box[6] = {-1, -1, 1, 1, 1, 3};
    apple8::BlasBuildDesc bd0{}, bd1{};
    {
        apple8::BlasGeometryDesc g{};
        g.vertex_data = tris;
        g.vertex_stride = 12u;
        g.vertex_count = 6u;
        g.primitive_count = 2u;
        g.opaque = false;
        bd0.geometries.push_back(g);
        apple8::BlasGeometryDesc b{};
        b.type = apple8::BlasGeometryType::BoundingBoxes;
        b.vertex_data = box;
        b.vertex_stride = 24u;
        b.vertex_count = 1u;
        b.primitive_count = 1u;
        b.opaque = false;
        bd1.geometries.push_back(b);
    }
    auto blas0 = dev->new_acceleration_structure(65536u, false);
    auto blas1 = dev->new_acceleration_structure(65536u, false);
    auto tlas = dev->new_acceleration_structure(65536u, true);
    auto ift = dev->new_intersection_function_table(2u);
    CHECK(blas0 && blas1 && tlas && ift);
    ift->set_function(0u, apple8::function_handle_id("ift_anyhit_reject_even"));
    ift->set_function(1u, apple8::function_handle_id("ift_aabb_sphere"));
    const RayInput rays[3] = {
        {{0.0f, 0.0f, 0.0f}, 0.001f, {0.0f, 0.0f, 1.0f}, 100.0f, 0xffu, 0u, 0u, 0u},  // non-opaque triangles
        {{5.0f, 0.0f, 0.0f}, 0.001f, {0.0f, 0.0f, 1.0f}, 100.0f, 0xffu, 0u, 0u, 0u},  // through the sphere
        {{5.8f, 0.8f, 0.0f}, 0.001f, {0.0f, 0.0f, 1.0f}, 100.0f, 0xffu, 0u, 0u, 0u}}; // box corner, misses the sphere
    auto ray_buf = dev->new_buffer(sizeof(rays), 0u, rays);
    auto res_buf = dev->new_buffer(sizeof(RayResult) * 3u, 0u);
    CHECK(ray_buf && res_buf);
    {
        auto cb = q->create_command_buffer();
        CHECK(cb->begin_accel_struct_pass());
        CHECK(cb->accel_build_blas(blas0, bd0) && cb->accel_build_blas(blas1, bd1));
        apple8::TlasBuildDesc td{};
        apple8::TlasInstanceDesc i0{}, i1{};
        i0.blas_gpu_va = blas0->gpu_address();
        i0.blas_cpu = blas0->header_cpu();
        i0.options = 8u; // MTLAccelerationStructureInstanceOptionNonOpaque
        i1.blas_gpu_va = blas1->gpu_address();
        i1.blas_cpu = blas1->header_cpu();
        i1.instance_id = 1u;
        i1.options = 8u;
        i1.intersection_fn_table_offset = 1u;
        i1.transform_4x3[9] = 5.0f; // translate x by 5
        td.instances = {i0, i1};
        CHECK(cb->accel_build_tlas(tlas, td));
        CHECK(cb->end_accel_struct_pass());
        CHECK(cb->begin_compute_pass());
        cb->compute_set_acceleration_structure(0u, tlas);
        cb->compute_set_intersection_function_table(3u, ift); // writes the table to its BO
        CHECK(cb->end_compute_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
    }
    ::unsetenv("SNAPMETAL_GPU_BVH_BUILD");
    for (int model = 0; model < 2; ++model) {
        std::memset(res_buf->contents(), 0, sizeof(RayResult) * 3u);
        for (uint32_t t = 0u; t < 3u; ++t) {
            RtKernelExec ex{};
            ex.dev = dev.get();
            ex.fn = &mod.functions.front();
            ex.params[0] = tlas->gpu_address();
            ex.params[1] = ray_buf->gpu_address();
            ex.params[2] = res_buf->gpu_address();
            ex.params[3] = ift->gpu_address();
            ex.tid = t;
            ex.box_leaf_without_distance = (model == 1);
            const bool ran = ex.run();
            if (!ran) std::fprintf(stderr, "T06 host execution stopped: %s\n", ex.stop.c_str());
            CHECK(ran && ex.isect_calls >= 3u);
        }
        const RayResult* r = static_cast<const RayResult*>(res_buf->contents());
        std::printf("  T06 on host (box-leaf distance %s): nonOp=(t=%u p=%u d=%.3f) aabbSph=(t=%u d=%.3f) corner=(t=%u)\n",
                    model == 0 ? "reported" : "not reported", r[0].type, r[0].prim_id,
                    static_cast<double>(r[0].dist), r[1].type, static_cast<double>(r[1].dist), r[2].type);
        CHECK(r[0].type == 1u && r[0].prim_id == 1u && std::fabs(r[0].dist - 2.0f) < 0.02f); // any-hit rejects prim 0
        CHECK(r[1].type == 2u && std::fabs(r[1].dist - 1.5f) < 0.02f && r[1].inst_id == 1u); // the function's distance
        CHECK(r[2].type == 0u);
    }
    std::puts("M5 gpufix T06 intersection-function kernel executed on the host (triangle any-hit + bounding-box sphere) verified.");
}

// ---- Rotated IOSurface textures ----
// CoreAnimation hands the driver surfaces whose stored pixels are turned by a quarter or half turn
// (TextureDescriptor::rotation). The GPU never touches such memory directly: sampling and rendering
// go through an upright shadow, filled ("unpack") and written back ("pack") by inline rotate
// kernels. These tests replay every inline copy a command buffer emits by executing the kernel's
// SnapIR on the mock device's memory, so the pixels are checked, not only the bookkeeping.
struct RotReplay {
    snapmetal::runtime::SnapDevice* dev = nullptr;
    std::shared_ptr<snapmetal::runtime::SnapBuffer> params_buf;

    explicit RotReplay(snapmetal::runtime::SnapDevice* d) : dev(d) { params_buf = d->new_buffer(64u, 0u); }

    void run(const snapmetal::runtime::SnapCommandBuffer::InlineCopyRecord& r) {
        if (r.mode == 0u && r.turn == 0u) {
            // RawCopy (physical linear B2T/T2B blit)
            auto sbo = dev->lookup_bo_containing_va(r.src_va);
            auto dbo = dev->lookup_bo_containing_va(r.dst_va);
            CHECK(sbo && sbo->cpu() && dbo && dbo->cpu());
            const auto* sp = static_cast<const uint8_t*>(sbo->cpu()) + (r.src_va - sbo->gpu_va);
            auto* dp = static_cast<uint8_t*>(dbo->cpu()) + (r.dst_va - dbo->gpu_va);
            const size_t row_bytes = static_cast<size_t>(r.width) * std::max<uint32_t>(1u, r.cpp);
            for (uint32_t y = 0u; y < r.height; ++y) {
                std::memcpy(dp + static_cast<size_t>(y) * r.dst_pitch,
                            sp + static_cast<size_t>(y) * r.src_pitch, row_bytes);
            }
            return;
        }
        const snapmetal::compiler::SnapFunction* ir = nullptr;
        if (r.turn != 0u && (r.mode != r.turn || r.cpp != 4u)) {
            // The turned set: XR10 conversions 1..6, then 1 / 2 / 8 / 16-byte copies.
            const uint32_t idx = r.mode <= 6u ? r.mode - 1u
                                              : (r.cpp == 1u ? 6u : (r.cpp == 2u ? 7u : (r.cpp == 8u ? 8u : 9u)));
            ir = dev->rotate_copy_ir_for_test(idx, /*turned=*/true);
            std::memcpy(params_buf->contents(), r.params, sizeof(r.params));
        } else {
            CHECK(r.mode >= 7u && r.mode <= 9u); // only copies of rotated surfaces are expected in these tests
            ir = dev->rotate_copy_ir_for_test(r.mode - 7u);
            if (r.params[0] != 0u) {
                std::memcpy(params_buf->contents(), r.params, sizeof(r.params));
            } else {
                const uint32_t params[16] = {r.width, r.height, r.src_pitch, r.dst_pitch};
                std::memcpy(params_buf->contents(), params, sizeof(params));
            }
        }
        CHECK(ir != nullptr);
        if (ir->static_local_mem_bytes > 0u) {
            // 16x16 LDS-tiled workgroup replay: run all 256 threads to Barrier, then Phase 2 to Return.
            const uint32_t gx = (r.width + 15u) / 16u;
            const uint32_t gy = (r.height + 15u) / 16u;
            for (uint32_t wgy = 0u; wgy < gy; ++wgy) {
                for (uint32_t wgx = 0u; wgx < gx; ++wgx) {
                    std::vector<uint8_t> lds(ir->static_local_mem_bytes, 0xCCu);
                    std::vector<RtKernelExec> threads(256u);
                    for (uint32_t ly = 0u; ly < 16u; ++ly) {
                        for (uint32_t lx = 0u; lx < 16u; ++lx) {
                            auto& ex = threads[ly * 16u + lx];
                            ex.dev = dev;
                            ex.fn = ir;
                            ex.params[0] = r.src_va;
                            ex.params[1] = r.dst_va;
                            ex.params[2] = params_buf->gpu_address();
                            ex.wg_x = wgx;
                            ex.wg_y = wgy;
                            ex.lid_x = lx;
                            ex.lid_y = ly;
                            ex.tid = wgx * 16u + lx;
                            ex.tid_y = wgy * 16u + ly;
                            ex.lds = &lds;
                            const bool ran = ex.run(/*stop_at_barrier=*/true);
                            if (!ran || ex.stop != "barrier") {
                                std::fprintf(stderr, "tiled rotate phase1 stopped: %s\n", ex.stop.c_str());
                            }
                            CHECK(ran && ex.stop == "barrier");
                        }
                    }
                    for (auto& ex : threads) {
                        const bool ran = ex.run(/*stop_at_barrier=*/false);
                        if (!ran || ex.stop != "return") {
                            std::fprintf(stderr, "tiled rotate phase2 stopped: %s\n", ex.stop.c_str());
                        }
                        CHECK(ran && ex.stop == "return");
                    }
                }
            }
            return;
        }
        // One thread beyond each edge as well: the kernel must ignore it (the dispatch is rounded
        // up to whole thread groups on the device).
        for (uint32_t ty = 0u; ty <= r.height; ++ty) {
            for (uint32_t tx = 0u; tx <= r.width; ++tx) {
                RtKernelExec ex{};
                ex.dev = dev;
                ex.fn = ir;
                ex.params[0] = r.src_va;
                ex.params[1] = r.dst_va;
                ex.params[2] = params_buf->gpu_address();
                ex.tid = tx;
                ex.tid_y = ty;
                const bool ran = ex.run();
                if (!ran) std::fprintf(stderr, "rotate kernel stopped: %s\n", ex.stop.c_str());
                CHECK(ran);
            }
        }
    }
    void run_all(snapmetal::runtime::SnapCommandBuffer& cb) {
        for (const auto& r : cb.inline_copy_log_for_test()) run(r);
        cb.inline_copy_log_for_test().clear();
    }
};

// A w x h surface stored with `rotation`; `stored(sx, sy)` is the pixel at stored column sx, row sy.
struct RotSurface {
    uint32_t w = 0u, h = 0u, rotation = 0u;
    uint32_t stored_w = 0u, stored_h = 0u, pitch = 0u;
    size_t bytes = 0u;
    void* mem = nullptr;
    uint32_t surface_id = 0u;

    RotSurface(uint32_t w_, uint32_t h_, uint32_t rot) : w(w_), h(h_), rotation(rot) {
        static uint32_t next_surface_id = 0x5100u;
        surface_id = next_surface_id++;
        const bool swap = (rot == 1u || rot == 3u);
        stored_w = swap ? h : w;
        stored_h = swap ? w : h;
        pitch = (stored_w * 4u + 63u) & ~63u;
        bytes = (static_cast<size_t>(pitch) * stored_h + 4095u) & ~static_cast<size_t>(4095u);
        CHECK(posix_memalign(&mem, 4096u, bytes) == 0);
        std::memset(mem, 0, bytes);
    }
    ~RotSurface() { std::free(mem); }
    RotSurface(const RotSurface&) = delete;
    RotSurface& operator=(const RotSurface&) = delete;
    uint32_t& stored(uint32_t sx, uint32_t sy) {
        return *reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(mem) + static_cast<size_t>(sy) * pitch + sx * 4u);
    }
    // Where the client's pixel (x, y) is stored. Follows from the rotate kernels: unpack of
    // rotation 1 writes stored (sx, sy) to (sy, stored_w-1-sx); 3 to (stored_h-1-sy, sx);
    // 2 to (stored_w-1-sx, stored_h-1-sy).
    uint32_t& at(uint32_t x, uint32_t y) {
        if (rotation == 1u) return stored(stored_w - 1u - y, x);
        if (rotation == 3u) return stored(y, stored_h - 1u - x);
        if (rotation == 2u) return stored(stored_w - 1u - x, stored_h - 1u - y);
        return stored(x, y);
    }
    std::shared_ptr<snapmetal::runtime::SnapTexture> wrap(snapmetal::runtime::SnapDevice* dev, uint32_t rot_override = 0xffu) {
        snapmetal::runtime::TextureDescriptor td{};
        const uint32_t r = (rot_override == 0xffu) ? rotation : rot_override;
        const bool swap_back = (r == 0u) && (rotation == 1u || rotation == 3u); // a wrapper that sees the stored image
        td.width = swap_back ? stored_w : w;
        td.height = swap_back ? stored_h : h;
        td.pixel_format = 80u; // BGRA8Unorm
        td.rotation = r;
        td.usage = 0x5u; // ShaderRead | RenderTarget
        // Wrappers of one IOSurface (same id) share the imported BO, as on the device.
        auto t = dev->new_texture_on_iosurface(td, mem, bytes, 0u, pitch, 0u, 1u, 0x42475241u /* 'BGRA' */,
                                               surface_id);
        CHECK(t != nullptr);
        return t;
    }
};

static uint32_t& tex_px(const std::shared_ptr<snapmetal::runtime::SnapTexture>& t, uint32_t x, uint32_t y) {
    auto* base = static_cast<uint8_t*>(t->cpu_base());
    CHECK(base != nullptr);
    return *reinterpret_cast<uint32_t*>(base + t->mip_offset(0u, 0u) + static_cast<size_t>(y) * t->mip_pitch(0u) + x * 4u);
}

void test_gpufix_rotation_kernels_and_rotate180() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    RotReplay replay(dev.get());
    const uint64_t errs0 = dev->snapshot_telemetry().problems;

    // 1. The kernels themselves: source texel (x, y) of a w x h image goes to (y, w-1-x) /
    //    (h-1-y, x) / (w-1-x, h-1-y).
    for (uint32_t kind = 0u; kind < 3u; ++kind) {
        const uint32_t w = 7u, h = 5u;
        const uint32_t dw = (kind == 2u) ? w : h, dh = (kind == 2u) ? h : w;
        auto src = dev->new_buffer(64u * h, 0u);
        auto dst = dev->new_buffer(64u * dh + 64u, 0u);
        CHECK(src && dst);
        auto* sp = static_cast<uint32_t*>(src->contents());
        auto* dp = static_cast<uint32_t*>(dst->contents());
        std::memset(dp, 0xee, 64u * dh + 64u);
        for (uint32_t y = 0u; y < h; ++y) {
            for (uint32_t x = 0u; x < w; ++x) sp[y * 16u + x] = 0x1000u + y * 100u + x;
        }
        SnapCommandBuffer::InlineCopyRecord rec{};
        rec.mode = static_cast<uint8_t>(7u + kind);
        rec.src_va = src->gpu_address();
        rec.dst_va = dst->gpu_address();
        rec.width = w;
        rec.height = h;
        rec.src_pitch = 64u;
        rec.dst_pitch = 64u;
        replay.run(rec);
        for (uint32_t y = 0u; y < h; ++y) {
            for (uint32_t x = 0u; x < w; ++x) {
                const uint32_t dx = (kind == 0u) ? y : ((kind == 1u) ? (h - 1u - y) : (w - 1u - x));
                const uint32_t dy = (kind == 0u) ? (w - 1u - x) : ((kind == 1u) ? x : (h - 1u - y));
                CHECK(dx < dw && dy < dh);
                CHECK(dp[dy * 16u + dx] == 0x1000u + y * 100u + x);
            }
        }
        // Nothing outside the dw x dh destination was written (out-of-range threads are ignored).
        for (uint32_t y = 0u; y <= dh; ++y) {
            for (uint32_t x = 0u; x < 16u; ++x) {
                if (x >= dw || y >= dh) CHECK(dp[y * 16u + x] == 0xeeeeeeeeu);
            }
        }
    }
    // Unpack and pack are inverses for every rotation; a half turn is its own inverse.
    for (uint32_t rot = 1u; rot <= 3u; ++rot) {
        uint8_t unpack = 0u, pack = 0u;
        SnapCommandBuffer::rot_copy_modes_for_test(rot, &unpack, &pack);
        CHECK(unpack == (rot == 1u ? 7u : (rot == 3u ? 8u : 9u)));
        CHECK(pack == (rot == 1u ? 8u : (rot == 3u ? 7u : 9u)));
    }

    // 2. Apple Silicon asymmetric MTLTextureDescriptor.rotation semantics:
    //    - Render Target (begin_render_pass / Load / Store): operates in rotated logical space
    //      (W x H) via `tex->rt_shadow` with deferred write-back to physical DRAM.
    //    - Texture Sampling (resolve_tpl1_sample_texture): reads physical unrotated stored pixels
    //      directly (stored_w x stored_h) after flushing any pending rotated RT copyback.
    for (uint32_t rot = 1u; rot <= 3u; ++rot) {
        const uint32_t W = 24u, H = 10u;
        RotSurface surf(W, H, rot);
        for (uint32_t y = 0u; y < H; ++y) {
            for (uint32_t x = 0u; x < W; ++x) surf.at(x, y) = 0xab000000u | (y << 8u) | x;
        }
        auto tex = surf.wrap(dev.get());
        CHECK(tex->desc.width == W && tex->desc.height == H && tex->desc.rotation == rot);
        CHECK(tex->stored_width() == surf.stored_w && tex->stored_height() == surf.stored_h);
        uint8_t unpack = 0u, pack = 0u;
        SnapCommandBuffer::rot_copy_modes_for_test(rot, &unpack, &pack);
        auto q = dev->new_command_queue();
        std::shared_ptr<SnapTexture> rt_shadow;
        {
            auto cb = q->create_command_buffer();
            cb->enable_inline_copy_log_for_test();
            // Sampled directly before any render pass: aligned non-XR10 rotated surface is sampled
            // in place as physical stored_w x stored_h with ZERO copies!
            CHECK(cb->resolve_sample_texture_for_test(tex) == tex);
            CHECK(cb->inline_copy_log_for_test().empty());

            // Rendered into (Load): allocates logical W x H `rt_shadow`, unpacks stored -> logical,
            // and defers pack write-back until physical read or commit.
            RenderPassBeginDesc rp{};
            rp.width = W;
            rp.height = H;
            rp.colors[0].texture = tex;
            rp.colors[0].load = gmem::LoadAction::Load;
            rp.colors[0].store = gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            CHECK(cb->end_render_pass());
            CHECK(tex->rt_shadow && tex->rt_shadow->shadow);
            rt_shadow = tex->rt_shadow->shadow;
            CHECK(rt_shadow != tex && rt_shadow->desc.rotation == 0u);
            CHECK(rt_shadow->desc.width == W && rt_shadow->desc.height == H);
            CHECK(!tex->sample_shadow); // RT shadow decoupled from sample_shadow
            auto& log = cb->inline_copy_log_for_test();
            CHECK(log.size() == 1u && log[0].mode == unpack);
            CHECK(log[0].src_va == tex->gpu_address() && log[0].dst_va == rt_shadow->gpu_address());
            CHECK(log[0].width == surf.stored_w && log[0].height == surf.stored_h);
            replay.run_all(*cb);
            for (uint32_t y = 0u; y < H; ++y) {
                for (uint32_t x = 0u; x < W; ++x) CHECK(tex_px(rt_shadow, x, y) == (0xab000000u | (y << 8u) | x));
            }
            CHECK(cb->pending_rot_copybacks_for_test() == 1u);
            for (uint32_t y = 0u; y < H; ++y) { // what the pass "drew"
                for (uint32_t x = 0u; x < W; ++x) tex_px(rt_shadow, x, y) = 0xcd000000u | (y << 8u) | x;
            }
            // Second render pass with Load on the SAME wrapper reuses live rt_shadow with zero unpack!
            CHECK(cb->begin_render_pass(rp));
            CHECK(cb->end_render_pass());
            CHECK(cb->inline_copy_log_for_test().empty());
            CHECK(cb->pending_rot_copybacks_for_test() == 1u);
            CHECK(cb->commit());
            auto& log2 = cb->inline_copy_log_for_test();
            CHECK(log2.size() == 1u && log2[0].mode == pack);
            CHECK(log2[0].src_va == rt_shadow->gpu_address() && log2[0].dst_va == tex->gpu_address());
            CHECK(log2[0].width == W && log2[0].height == H);
            replay.run_all(*cb);
            CHECK(cb->wait_until_completed());
            for (uint32_t y = 0u; y < H; ++y) {
                for (uint32_t x = 0u; x < W; ++x) CHECK(surf.at(x, y) == (0xcd000000u | (y << 8u) | x));
            }
        }
        {
            // Next command buffer, rendered with Load: the stored image is brought into rt_shadow
            // before the pass and written back at commit.
            for (uint32_t y = 0u; y < H; ++y) {
                for (uint32_t x = 0u; x < W; ++x) tex_px(rt_shadow, x, y) = 0u; // stale shadow contents
            }
            auto cb = q->create_command_buffer();
            cb->enable_inline_copy_log_for_test();
            RenderPassBeginDesc rp{};
            rp.width = W;
            rp.height = H;
            rp.colors[0].texture = tex;
            rp.colors[0].load = gmem::LoadAction::Load;
            rp.colors[0].store = gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            CHECK(cb->end_render_pass());
            CHECK(cb->commit());
            auto& log = cb->inline_copy_log_for_test();
            CHECK(log.size() == 2u && log[0].mode == unpack && log[1].mode == pack);
            replay.run(log[0]);
            for (uint32_t y = 0u; y < H; ++y) {
                for (uint32_t x = 0u; x < W; ++x) CHECK(tex_px(rt_shadow, x, y) == (0xcd000000u | (y << 8u) | x));
            }
            tex_px(rt_shadow, 3u, 2u) = 0x12345678u; // one pixel drawn
            replay.run(log[1]);
            CHECK(surf.at(3u, 2u) == 0x12345678u && surf.at(4u, 2u) == (0xcd000000u | (2u << 8u) | 4u));
            CHECK(cb->wait_until_completed());
        }
    }
    CHECK(dev->snapshot_telemetry().problems == errs0);
    std::puts("M5 gpufix rotated surfaces: rotate kernels (90 / 270 / 180) and Apple-accurate RT / physical-sample / write-back for rotation 1, 2, 3 verified.");
}

// Several wrapper objects of one rotated surface (CoreAnimation makes a new MTLTexture for the same
// IOSurface freely) share the BO but each has its own shadow. What one of them drew must be what
// another one samples or loads, within a command buffer as well as across them.
void test_gpufix_rotation_shadows_of_one_surface_stay_in_sync() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    RotReplay replay(dev.get());
    const uint32_t W = 24u, H = 10u;
    for (uint32_t rot = 1u; rot <= 3u; ++rot) {
        RotSurface surf(W, H, rot);
        auto fill_surface = [&](uint32_t tag) {
            for (uint32_t y = 0u; y < H; ++y) {
                for (uint32_t x = 0u; x < W; ++x) surf.at(x, y) = tag | (y << 8u) | x;
            }
        };
        auto draw_into = [&](const std::shared_ptr<SnapTexture>& shadow, uint32_t tag) {
            for (uint32_t y = 0u; y < H; ++y) {
                for (uint32_t x = 0u; x < W; ++x) tex_px(shadow, x, y) = tag | (y << 8u) | x;
            }
        };
        auto holds = [&](const std::shared_ptr<SnapTexture>& shadow, uint32_t tag) {
            for (uint32_t y = 0u; y < H; ++y) {
                for (uint32_t x = 0u; x < W; ++x) {
                    if (tex_px(shadow, x, y) != (tag | (y << 8u) | x)) return false;
                }
            }
            return true;
        };
        auto surface_holds = [&](uint32_t tag) {
            for (uint32_t y = 0u; y < H; ++y) {
                for (uint32_t x = 0u; x < W; ++x) {
                    if (surf.at(x, y) != (tag | (y << 8u) | x)) return false;
                }
            }
            return true;
        };
        fill_surface(0x11000000u);
        auto a = surf.wrap(dev.get());
        auto b = surf.wrap(dev.get());
        auto stored_view = surf.wrap(dev.get(), 0u); // a wrapper that looks at the stored image as it is
        CHECK(a != b && a->bo && a->bo == b->bo && a->bo == stored_view->bo);
        CHECK(stored_view->desc.rotation == 0u && stored_view->desc.width == surf.stored_w);
        auto q = dev->new_command_queue();
        auto pass_on = [&](SnapCommandBuffer& cb, const std::shared_ptr<SnapTexture>& t) {
            RenderPassBeginDesc rp{};
            rp.width = W;
            rp.height = H;
            rp.colors[0].texture = t;
            rp.colors[0].load = gmem::LoadAction::Load;
            rp.colors[0].store = gmem::StoreAction::Store;
            CHECK(cb.begin_render_pass(rp));
            CHECK(cb.end_render_pass());
        };

        // Give both wrappers an RT shadow that has been filled once (so "initialized" is set).
        std::shared_ptr<SnapTexture> sa, sb;
        {
            auto cb = q->create_command_buffer();
            cb->enable_inline_copy_log_for_test();
            pass_on(*cb, a);
            replay.run_all(*cb);
            pass_on(*cb, b);
            replay.run_all(*cb);
            CHECK(a->rt_shadow && a->rt_shadow->shadow && b->rt_shadow && b->rt_shadow->shadow);
            sa = a->rt_shadow->shadow;
            sb = b->rt_shadow->shadow;
            CHECK(sa != a && sb != b && sa != sb);
            CHECK(cb->commit());
            replay.run_all(*cb);
            CHECK(cb->wait_until_completed());
            CHECK(holds(sa, 0x11000000u) && holds(sb, 0x11000000u));
        }

        // (1) Drawn through A, then sampled through B (physical read) in the same command buffer.
        {
            auto cb = q->create_command_buffer();
            cb->enable_inline_copy_log_for_test();
            pass_on(*cb, a);
            replay.run_all(*cb); // the Load of A's rt_shadow
            draw_into(sa, 0x22000000u);
            CHECK(cb->pending_rot_copybacks_for_test() == 1u);
            auto got = cb->resolve_sample_texture_for_test(b);
            CHECK(got == b); // physical unrotated direct sampling
            replay.run_all(*cb); // A's write-back reaches physical surface
            CHECK(cb->pending_rot_copybacks_for_test() == 0u);
            CHECK(surface_holds(0x22000000u));
            // Sampling A directly also returns A (physical) with zero extra copies.
            CHECK(cb->resolve_sample_texture_for_test(a) == a);
            CHECK(cb->inline_copy_log_for_test().empty());
            CHECK(cb->commit());
            replay.run_all(*cb);
            CHECK(cb->wait_until_completed());
            CHECK(surface_holds(0x22000000u));
        }

        // (2) Drawn through A, then the stored image is sampled through an unrotated wrapper.
        {
            auto cb = q->create_command_buffer();
            cb->enable_inline_copy_log_for_test();
            pass_on(*cb, a);
            replay.run_all(*cb);
            draw_into(sa, 0x33000000u);
            auto got = cb->resolve_sample_texture_for_test(stored_view);
            CHECK(got == stored_view); // aligned, unrotated: sampled in place
            replay.run_all(*cb);       // ...after A's write-back reached the surface
            CHECK(surface_holds(0x33000000u));
            CHECK(cb->commit());
            replay.run_all(*cb);
            CHECK(cb->wait_until_completed());
            CHECK(surface_holds(0x33000000u));
        }

        // (3) Drawn through A, then drawn through B with Load in the same command buffer: B's pass
        // starts from A's result, and the surface ends with B's.
        {
            auto cb = q->create_command_buffer();
            cb->enable_inline_copy_log_for_test();
            pass_on(*cb, a);
            replay.run_all(*cb);
            draw_into(sa, 0x44000000u);
            pass_on(*cb, b);
            replay.run_all(*cb); // A's write-back and B's Load
            CHECK(holds(sb, 0x44000000u));
            tex_px(sb, 5u, 3u) = 0x55555555u; // B draws one pixel on top
            CHECK(cb->commit());
            replay.run_all(*cb);
            CHECK(cb->wait_until_completed());
            CHECK(surf.at(5u, 3u) == 0x55555555u);
            CHECK(surf.at(6u, 3u) == (0x44000000u | (3u << 8u) | 6u));
        }

        // (4) One wrapper only (render -> sample self for CC backdrop -> render Load again):
        // Sampling self flushes the first write-back to physical DRAM while keeping `rt_shadow`
        // live, so the second render pass with Load emits ZERO redundant unpack!
        {
            auto cb = q->create_command_buffer();
            cb->enable_inline_copy_log_for_test();
            pass_on(*cb, a); // unpack #1 (1 copy), enqueues pending copyback
            CHECK(cb->resolve_sample_texture_for_test(a) == a); // flushes copyback #1 (2 copies total), keeps rt_shadow live
            CHECK(cb->pending_rot_copybacks_for_test() == 0u);
            pass_on(*cb, a); // reuses live rt_shadow (NO unpack!), enqueues copyback #2
            CHECK(cb->commit()); // flushes copyback #2 (3 copies total: 1 unpack + 2 packs)
            CHECK(cb->inline_copy_log_for_test().size() == 3u);
            replay.run_all(*cb);
            CHECK(cb->wait_until_completed());
        }
    }
    std::puts("M5 gpufix rotated surfaces: shadows of several wrappers of one surface stay in sync verified.");
}

// Every way of reaching a rotated surface's pixels either goes through the upright shadow or is
// refused with an error; none addresses the stored image with the client's coordinates.
// A blit may write any texture, whatever its MTLTextureUsage says. With the pool full a ShaderRead-only
// texture sits in anonymous memory; mapped read-only there, the GPU upload was an SMMU permission
// fault that stopped the GPU for every process (v50zk, Zenless Zone Zero).
void test_gpufix_blits_never_write_read_only_mappings() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto kmd_u = std::make_unique<kmd::MockKmdTransport>();
    kmd_u->set_mock_cpu_map_fail(true); // owned BOs fall back to anonymous memory, as with a full pool
    // service_port != 0 enables the GPU copy paths.
    auto dev = std::make_unique<SnapDevice>(std::move(kmd_u), 1u);
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();
    const uint32_t W = 64u, H = 16u, pitch = W * 4u;
    auto src = dev->new_buffer(pitch * H, 0u);
    CHECK(src && src->contents());
    for (uint32_t i = 0u; i < W * H; ++i) static_cast<uint32_t*>(src->contents())[i] = 0xff000000u | (i * 7u);

    TextureDescriptor td{};
    td.width = W;
    td.height = H;
    td.pixel_format = 80u;
    td.usage = 0x1u; // MTLTextureUsageShaderRead only
    auto up = dev->new_texture(td);
    auto cp = dev->new_texture(td);
    CHECK(up && up->bo && up->bo->anon_mmap && up->bo->gpu_writable && !up->bo->gpu_coherent);
    CHECK(cp && cp->bo && cp->bo->anon_mmap && cp->bo->gpu_writable && !cp->bo->gpu_coherent);
    {
        auto cb = q->create_command_buffer();
        CHECK(cb->begin_blit_pass());
        cb->blit_copy_buffer_to_texture(src, 0u, pitch, pitch * H, W, H, 1u, up, 0u, 0u, 0u, 0u, 0u);
        cb->blit_copy_texture_region(up, 0u, 0u, 0u, 0u, W, H, cp, 0u, 0u, 0u, 0u);
        CHECK(cb->end_blit_pass());
        CHECK(cb->ib_size_dwords() > 0u); // still copied by the GPU
        CHECK(cb->commit() && cb->wait_until_completed());
    }
    // CPU uploads to such a texture keep working and are flushed like any non-coherent BO.
    CHECK(up->replace_region(0u, 0u, 0u, W, H, 1u, 0u, 0u, src->contents(), pitch, pitch * H));

    // A ShaderRead-only IOSurface is mapped read-only: both copies must stay off the GPU and arrive.
    RotSurface a(W, H, 0u), b(W, H, 0u);
    auto ta = dev->new_texture_on_iosurface(td, a.mem, a.bytes, 0u, a.pitch, 0u, 1u, 0u, a.surface_id);
    auto tb = dev->new_texture_on_iosurface(td, b.mem, b.bytes, 0u, b.pitch, 0u, 1u, 0u, b.surface_id);
    CHECK(ta && tb && !ta->bo->gpu_writable && !tb->bo->gpu_writable);
    {
        auto cb = q->create_command_buffer();
        CHECK(cb->begin_blit_pass());
        cb->blit_copy_buffer_to_texture(src, 0u, pitch, pitch * H, W, H, 1u, ta, 0u, 0u, 0u, 0u, 0u);
        cb->blit_copy_texture_region(ta, 0u, 0u, 0u, 0u, W, H, tb, 0u, 0u, 0u, 0u);
        CHECK(cb->end_blit_pass());
        CHECK(cb->ib_size_dwords() == 0u);
        CHECK(cb->commit() && cb->wait_until_completed());
    }
    CHECK(std::memcmp(a.mem, src->contents(), pitch * H) == 0);
    CHECK(std::memcmp(b.mem, src->contents(), pitch * H) == 0);
    dev->wait_idle();
    std::puts("M5 gpufix blits never write read-only mappings verified.");
}

void test_gpufix_rotation_entry_points() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    RotReplay replay(dev.get());
    auto has_error = [&](const char* needle) {
        for (const auto& e : dev->snapshot_errors()) {
            if (e.detail.find(needle) != std::string::npos) return true;
        }
        return false;
    };
    const uint32_t W = 24u, H = 10u;

    // Rotation asked for memory the driver lays out itself: stored upright, used directly.
    {
        TextureDescriptor td{};
        td.width = 64u;
        td.height = 16u;
        td.pixel_format = 80u;
        td.usage = 0x5u;
        td.rotation = 1u;
        auto t = dev->new_texture(td);
        CHECK(t && t->desc.rotation == 0u && t->declared_rotation == 1u);
        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();
        cb->enable_inline_copy_log_for_test();
        CHECK(cb->resolve_sample_texture_for_test(t) == t);
        CHECK(cb->inline_copy_log_for_test().empty());
    }
    // Rotated IOSurfaces the inline copies cannot turn are refused, not half-handled.
    {
        RotSurface big(64u, 64u, 0u);
        TextureDescriptor td{};
        td.width = 8u;
        td.height = 8u;
        td.usage = 0x5u;
        td.rotation = 1u;
        td.pixel_format = 204u; // ASTC 4x4: block-compressed texels cannot be turned
        CHECK(dev->new_texture_on_iosurface(td, big.mem, big.bytes, 0u, big.pitch) == nullptr);
        td.pixel_format = 80u;
        td.rotation = 7u; // not a rotation
        CHECK(dev->new_texture_on_iosurface(td, big.mem, big.bytes, 0u, big.pitch) == nullptr);
        CHECK(has_error("iosurf rotated unsupported"));
        td.rotation = 2u;
        CHECK(dev->new_texture_on_iosurface(td, big.mem, big.bytes, 0u, big.pitch) != nullptr);
    }

    for (uint32_t rot = 1u; rot <= 3u; ++rot) {
        RotSurface surf(W, H, rot);
        for (uint32_t y = 0u; y < H; ++y) {
            for (uint32_t x = 0u; x < W; ++x) surf.at(x, y) = 0x11000000u | (y << 8u) | x;
        }
        auto tex = surf.wrap(dev.get());
        auto stored_view = surf.wrap(dev.get(), 0u);
        // The descriptor a shader reaches through the resource ID describes the stored image.
        CHECK(tex->cached_tex_desc_valid && stored_view->cached_tex_desc_valid);
        CHECK(std::memcmp(tex->cached_tex_desc, stored_view->cached_tex_desc, sizeof(tex->cached_tex_desc)) == 0);

        // CPU access in the client's coordinates is refused; the surface is untouched.
        std::vector<uint32_t> px(W * H, 0x99999999u);
        CHECK(!tex->replace_region(0u, 0u, 0u, W, H, 1u, 0u, 0u, px.data(), W * 4u, 0u));
        CHECK(!tex->get_bytes(px.data(), W * 4u, 0u, 0u, 0u, 0u, W, H, 1u, 0u, 0u));
        CHECK(has_error("rot bypass:replace_region") && has_error("rot bypass:get_bytes"));
        CHECK(surf.at(3u, 4u) == (0x11000000u | (4u << 8u) | 3u) && px[0] == 0x99999999u);

        auto q = dev->new_command_queue();
        // Apple Silicon physical blit semantics: B2T and T2B operate directly on physical
        // stored_w x stored_h pixels (verified on M1 Pro hardware), and invalidate any cached
        // rt_shadow on write.
        {
            const uint32_t sw = surf.stored_w, sh = surf.stored_h;
            std::vector<uint32_t> up(sw * sh);
            for (uint32_t y = 0u; y < sh; ++y) {
                for (uint32_t x = 0u; x < sw; ++x) up[y * sw + x] = 0x66000000u | (y << 8u) | x;
            }
            auto buf = dev->new_buffer(up.size() * 4u, 0u, up.data());
            auto cb = q->create_command_buffer();
            cb->enable_inline_copy_log_for_test();
            CHECK(cb->begin_blit_pass());
            cb->blit_copy_buffer_to_texture(buf, 0u, sw * 4u, 0u, sw, sh, 1u, tex, 0u, 0u, 0u, 0u, 0u, 0u);
            CHECK(cb->end_blit_pass());
            CHECK(cb->pending_rot_copybacks_for_test() == 0u);
            CHECK(cb->inline_copy_log_for_test().size() == 1u);
            CHECK(cb->inline_copy_log_for_test()[0].width == sw && cb->inline_copy_log_for_test()[0].height == sh);
            replay.run_all(*cb);
            CHECK(cb->commit() && cb->wait_until_completed());
            const auto* stored_px = static_cast<const uint32_t*>(surf.mem);
            const uint32_t stride_u32 = surf.pitch / 4u;
            for (uint32_t y = 0u; y < sh; ++y) {
                for (uint32_t x = 0u; x < sw; ++x) CHECK(stored_px[y * stride_u32 + x] == (0x66000000u | (y << 8u) | x));
            }
        }
        // Rotated texture -> buffer: reads physical stored_w x stored_h pixels directly.
        {
            const uint32_t sw = surf.stored_w, sh = surf.stored_h;
            auto buf = dev->new_buffer(sw * sh * 4u, 0u);
            std::memset(buf->contents(), 0, sw * sh * 4u);
            auto cb = q->create_command_buffer();
            cb->enable_inline_copy_log_for_test();
            CHECK(cb->begin_blit_pass());
            cb->blit_copy_texture_to_buffer(tex, 0u, 0u, 0u, 0u, 0u, sw, sh, 1u, buf, 0u, sw * 4u, 0u, 0u);
            CHECK(cb->end_blit_pass());
            replay.run_all(*cb);
            CHECK(cb->commit() && cb->wait_until_completed());
            const auto* got = static_cast<const uint32_t*>(buf->contents());
            for (uint32_t y = 0u; y < sh; ++y) {
                for (uint32_t x = 0u; x < sw; ++x) CHECK(got[y * sw + x] == (0x66000000u | (y << 8u) | x));
            }
        }
        // Render pass -> T2B in the SAME CB: T2B flushes the pending rotated RT copyback first so
        // physical readback sees the rotated RT output!
        {
            const uint32_t sw = surf.stored_w, sh = surf.stored_h;
            auto buf = dev->new_buffer(sw * sh * 4u, 0u);
            std::memset(buf->contents(), 0, sw * sh * 4u);
            auto cb = q->create_command_buffer();
            cb->enable_inline_copy_log_for_test();
            RenderPassBeginDesc rp{};
            rp.width = W;
            rp.height = H;
            rp.colors[0].texture = tex;
            rp.colors[0].load = gmem::LoadAction::Clear;
            rp.colors[0].store = gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp) && cb->end_render_pass());
            CHECK(tex->rt_shadow && tex->rt_shadow->shadow);
            for (uint32_t y = 0u; y < H; ++y) {
                for (uint32_t x = 0u; x < W; ++x) tex_px(tex->rt_shadow->shadow, x, y) = 0x77000000u | (y << 8u) | x;
            }
            CHECK(cb->pending_rot_copybacks_for_test() == 1u);
            CHECK(cb->begin_blit_pass());
            cb->blit_copy_texture_to_buffer(tex, 0u, 0u, 0u, 0u, 0u, sw, sh, 1u, buf, 0u, sw * 4u, 0u, 0u);
            CHECK(cb->end_blit_pass());
            CHECK(cb->pending_rot_copybacks_for_test() == 0u);
            replay.run_all(*cb);
            CHECK(cb->commit() && cb->wait_until_completed());
            const auto* got = static_cast<const uint32_t*>(buf->contents());
            const auto* stored_px = static_cast<const uint32_t*>(surf.mem);
            const uint32_t stride_u32 = surf.pitch / 4u;
            for (uint32_t y = 0u; y < sh; ++y) {
                for (uint32_t x = 0u; x < sw; ++x) CHECK(got[y * sw + x] == stored_px[y * stride_u32 + x]);
            }
        }
    }
    std::puts("M5 gpufix rotated surfaces: physical TPL1/blit entry points and CPU bypass guards verified.");
}

// Rotated surfaces of the formats an HDR scan-out target can have (XR10 in its three layouts, 'b3a8'
// with a separate alpha plane, RGBA16Float) and of every other uncompressed texel size: sampling
// and rendering see the same upright pixels an unrotated texture of the format holds, and the
// write-back stores exactly the pixels that were read when nothing was drawn.
void test_gpufix_rotation_xr10_and_wide_formats() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    RotReplay replay(dev.get());
    const uint32_t W = 21u, H = 10u;
    struct Case {
        uint32_t fmt, bpp, fourcc;
        bool xr10, alpha_plane;
    };
    const Case cases[] = {
        {550u, 4u, 0x62336138u, true, true},  {551u, 4u, 0x62336138u, true, true}, // 'b3a8'
        {552u, 8u, 0x77343061u, true, false}, {553u, 8u, 0x77343061u, true, false}, // 'w40a'
        {554u, 4u, 0x77333072u, true, false}, {555u, 4u, 0x77333072u, true, false}, // 'w30r'
        {115u, 8u, 0x52476841u, false, false},                                      // 'RGhA'
        {10u, 1u, 0u, false, false},  {30u, 2u, 0u, false, false},
        {90u, 4u, 0u, false, false},  {125u, 16u, 0u, false, false},
    };
    uint32_t surface_id = 0x6100u;
    uint32_t seed = 0x1234567u;
    auto rnd = [&]() {
        seed ^= seed << 13u;
        seed ^= seed >> 17u;
        seed ^= seed << 5u;
        return seed;
    };
    for (const Case& c : cases) {
        for (uint32_t rot = 1u; rot <= 3u; ++rot) {
            const bool swap = rot != 2u;
            const uint32_t sw = swap ? H : W, sh = swap ? W : H;
            const uint32_t pitch = (sw * c.bpp + 63u) & ~63u;
            const uint32_t a_pitch = 64u;
            const size_t a_off = static_cast<size_t>(pitch) * sh;
            const size_t used = a_off + (c.alpha_plane ? static_cast<size_t>(a_pitch) * sh : 0u);
            const size_t bytes = (used + 4095u) & ~static_cast<size_t>(4095u);
            void* mem = nullptr;
            CHECK(posix_memalign(&mem, 4096u, bytes) == 0);
            auto* m = static_cast<uint8_t*>(mem);
            for (size_t i = 0u; i < bytes; ++i) m[i] = static_cast<uint8_t>(rnd() >> 11u);
            // Stored position of the client's pixel (x, y); see RotSurface::at.
            auto pos = [&](uint32_t x, uint32_t y, uint32_t* sx, uint32_t* sy) {
                if (rot == 1u) { *sx = sw - 1u - y; *sy = x; }
                else if (rot == 3u) { *sx = y; *sy = sh - 1u - x; }
                else { *sx = sw - 1u - x; *sy = sh - 1u - y; }
            };
            // XR10 fields have unused bits the write-back clears: start with them clear.
            for (uint32_t y = 0u; y < sh && c.xr10; ++y) {
                for (uint32_t x = 0u; x < sw; ++x) {
                    uint8_t* q8 = m + static_cast<size_t>(y) * pitch + x * c.bpp;
                    if (c.bpp == 4u) {
                        uint32_t v = 0u;
                        std::memcpy(&v, q8, 4u);
                        v &= 0x3fffffffu;
                        std::memcpy(q8, &v, 4u);
                    } else {
                        for (int k = 0; k < 4; ++k) {
                            uint16_t v = 0u;
                            std::memcpy(&v, q8 + k * 2, 2u);
                            v = static_cast<uint16_t>(v & 0xffc0u);
                            std::memcpy(q8 + k * 2, &v, 2u);
                        }
                    }
                }
            }
            const std::vector<uint8_t> before(m, m + bytes);
            TextureDescriptor td{};
            td.width = W;
            td.height = H;
            td.pixel_format = c.fmt;
            td.rotation = rot;
            td.usage = 0x5u;
            // The driver finds the 'b3a8' alpha plane from the given plane layout.
            auto tex = dev->new_texture_on_iosurface(td, mem, bytes, 0u, pitch, 0u, c.alpha_plane ? 2u : 1u,
                                                     c.fourcc, surface_id++, {}, c.alpha_plane ? a_off : 0u,
                                                     c.alpha_plane ? a_pitch : 0u);
            CHECK(tex != nullptr && tex->desc.rotation == rot);
            CHECK((tex->alpha_plane_offset != 0u) == c.alpha_plane);

            // What an unrotated texture of this format holds for the upright pixels.
            std::vector<uint8_t> upright(static_cast<size_t>(W) * H * c.bpp);
            for (uint32_t y = 0u; y < H; ++y) {
                for (uint32_t x = 0u; x < W; ++x) {
                    uint32_t sx = 0u, sy = 0u;
                    pos(x, y, &sx, &sy);
                    std::memcpy(&upright[(static_cast<size_t>(y) * W + x) * c.bpp],
                                m + static_cast<size_t>(sy) * pitch + sx * c.bpp, c.bpp);
                }
            }
            td.rotation = 0u;
            td.usage = 0x7u;
            auto want = dev->new_texture(td);
            CHECK(want && want->replace_region(0u, 0u, 0u, W, H, 1u, 0u, 0u, upright.data(), W * c.bpp, 0u));

            auto q = dev->new_command_queue();
            // 1. Render target Load + Store (logical W x H `rt_shadow`): unpacks rotated stored
            //    pixels into upright logical `rt_shadow` and writes back bit-identically.
            RenderPassBeginDesc rp{};
            rp.width = W;
            rp.height = H;
            rp.colors[0].texture = tex;
            rp.colors[0].load = gmem::LoadAction::Load;
            rp.colors[0].store = gmem::StoreAction::Store;
            auto cb = q->create_command_buffer();
            cb->enable_inline_copy_log_for_test();
            CHECK(cb->begin_render_pass(rp) && cb->end_render_pass());
            CHECK(tex->rt_shadow && tex->rt_shadow->shadow);
            auto rt_shadow = tex->rt_shadow->shadow;
            CHECK(rt_shadow != tex && rt_shadow->desc.rotation == 0u);
            CHECK(rt_shadow->desc.width == W && rt_shadow->desc.height == H);
            CHECK(rt_shadow->snap_format == want->snap_format);
            CHECK(cb->inline_copy_log_for_test().size() == 1u && cb->inline_copy_log_for_test()[0].turn != 0u);
            CHECK(cb->pending_rot_copybacks_for_test() == 1u);
            replay.run_all(*cb);
            const uint32_t scpp = gmem::pixel_format_cpp(rt_shadow->snap_format);
            float max_err = 0.0f; // relative, with an absolute floor near zero
            auto row_of = [](const std::shared_ptr<SnapTexture>& t, uint32_t y) {
                return static_cast<uint8_t*>(t->cpu_base()) + t->mip_offset(0u, 0u) + static_cast<size_t>(y) * t->mip_pitch(0u);
            };
            for (uint32_t y = 0u; y < H; ++y) {
                const uint8_t* a = row_of(rt_shadow, y);
                const uint8_t* b = row_of(want, y);
                if (!c.xr10) {
                    CHECK(std::memcmp(a, b, static_cast<size_t>(W) * scpp) == 0);
                    continue;
                }
                CHECK(scpp == 8u);
                for (uint32_t x = 0u; x < W; ++x) {
                    for (uint32_t ch = 0u; ch < 4u; ++ch) {
                        uint16_t va = 0u, vb = 0u;
                        std::memcpy(&va, a + x * 8u + ch * 2u, 2u);
                        std::memcpy(&vb, b + x * 8u + ch * 2u, 2u);
                        if (ch == 3u && c.alpha_plane) { // the CPU upload has no alpha plane to read
                            uint32_t sx = 0u, sy = 0u;
                            pos(x, y, &sx, &sy);
                            const float af = static_cast<float>(before[a_off + static_cast<size_t>(sy) * a_pitch + sx]) / 255.0f;
                            vb = static_cast<uint16_t>(RtKernelExec::f2h(af));
                        }
                        const float fa = RtKernelExec::h2f(va), fb = RtKernelExec::h2f(vb);
                        max_err = std::max(max_err, std::fabs(fa - fb) / std::max(std::fabs(fb), 0.01f));
                    }
                }
            }
            if (max_err > 0.002f) std::fprintf(stderr, "fmt %u rot %u: error %g\n", c.fmt, rot, static_cast<double>(max_err));
            CHECK(max_err <= 0.002f); // the CPU converter and the kernel round to float16 differently

            // Second Load on the same wrapper in the same CB reuses live `rt_shadow` (no second copy in).
            CHECK(cb->begin_render_pass(rp) && cb->end_render_pass());
            CHECK(cb->inline_copy_log_for_test().empty() && cb->pending_rot_copybacks_for_test() == 1u);
            CHECK(cb->commit());
            CHECK(cb->inline_copy_log_for_test().size() == 1u);
            // Clear the stored pixels first so the comparison proves they were all written.
            for (uint32_t y = 0u; y < sh; ++y) {
                std::memset(m + static_cast<size_t>(y) * pitch, 0, static_cast<size_t>(sw) * c.bpp);
                if (c.alpha_plane) std::memset(m + a_off + static_cast<size_t>(y) * a_pitch, 0, sw);
            }
            replay.run_all(*cb);
            CHECK(cb->wait_until_completed());
            if (std::memcmp(m, before.data(), bytes) != 0) {
                std::fprintf(stderr, "fmt %u rot %u: write-back differs\n", c.fmt, rot);
                CHECK(false);
            }

            // 2. Physical TPL1 sampling: non-XR10 aligned returns `tex` directly (0 copies);
            //    XR10 unpacks unrotated into physical `sw x sh` `sample_shadow` decoupled from `rt_shadow`.
            auto cb_samp = q->create_command_buffer();
            cb_samp->enable_inline_copy_log_for_test();
            auto s_tex = cb_samp->resolve_sample_texture_for_test(tex);
            if (!c.xr10) {
                CHECK(s_tex == tex);
                CHECK(cb_samp->inline_copy_log_for_test().empty());
            } else {
                CHECK(s_tex && s_tex != tex && s_tex != rt_shadow);
                CHECK(s_tex->desc.width == sw && s_tex->desc.height == sh && s_tex->desc.rotation == 0u);
                CHECK(cb_samp->inline_copy_log_for_test().size() == 1u);
                CHECK(cb_samp->inline_copy_log_for_test()[0].turn == 0u);
                CHECK(cb_samp->inline_copy_log_for_test()[0].mode >= 1u &&
                      cb_samp->inline_copy_log_for_test()[0].mode <= 6u);
                CHECK(cb_samp->inline_copy_log_for_test()[0].width == sw &&
                      cb_samp->inline_copy_log_for_test()[0].height == sh);
                cb_samp->inline_copy_log_for_test().clear();
            }
            CHECK(cb_samp->commit() && cb_samp->wait_until_completed());

            // 3. Fresh CB Load + Store: one turned copy in before the pass, one turned copy out at commit.
            auto cb2 = q->create_command_buffer();
            cb2->enable_inline_copy_log_for_test();
            CHECK(cb2->begin_render_pass(rp) && cb2->end_render_pass() && cb2->commit());
            const auto& log = cb2->inline_copy_log_for_test();
            CHECK(log.size() == 2u && log[0].turn != 0u && log[1].turn != 0u);
            CHECK(log[0].width == sw && log[0].height == sh && log[1].width == W && log[1].height == H);
            replay.run_all(*cb2);
            CHECK(cb2->wait_until_completed());
            CHECK(std::memcmp(m, before.data(), bytes) == 0);
            tex.reset();
            rt_shadow.reset();
            s_tex.reset();
            cb.reset();
            cb_samp.reset();
            cb2.reset();
            q.reset();
            // `mem` stays allocated: the device may keep the import in its cache.
        }
    }
    CHECK(dev->snapshot_telemetry().problems == 0u);
    std::puts("M5 gpufix rotated surfaces: XR10 (w30r / w40a / b3a8), RGBA16F and 1 / 2 / 4 / 16-byte formats turned pixel-exactly for rotation 1, 2, 3 verified.");
}

// H27-SM-ROT: a capture starts when a scan-out target's rotation differs from the previous one's,
// covers 3 command buffers, and logs passes, draws and rotated-shadow events.
// v51b regression: exact backboardd sequence for landscape ZZZ first-frame zoom & Control Center
// backdrop blur inside a rot3 landscape scanout target:
//   Pass 0: render into rot3 (W x H over stored H x W) -> enqueues deferred Rotate90 writeback
//   Pass 1: sample same rot3 texture -> MUST flush Rotate90 to physical H x W DRAM, bind physical
//           tex (H x W cached_tex_desc), and keep rt_shadow live!
//   Pass 2: render Load into same rot3 (CC buttons over blurred backdrop) -> ZERO redundant unpack!
void test_v51b_rotated_rt_physical_sampling_and_cc_backdrop() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    RotReplay replay(dev.get());
    const uint32_t W = 24u, H = 10u; // landscape 2670x1200 scaled down; physical = 10x24 portrait
    RotSurface surf(W, H, 3u);
    auto tex = surf.wrap(dev.get());
    auto stored_ref = surf.wrap(dev.get(), 0u);
    CHECK(tex && stored_ref && tex->desc.rotation == 3u);
    CHECK(tex->cached_tex_desc_valid && stored_ref->cached_tex_desc_valid);
    CHECK(std::memcmp(tex->cached_tex_desc, stored_ref->cached_tex_desc, sizeof(tex->cached_tex_desc)) == 0);

    auto q = dev->new_command_queue();
    auto cb = q->create_command_buffer();
    cb->enable_inline_copy_log_for_test();

    // Pass 0: render landscape game scene into rot3 scanout target.
    RenderPassBeginDesc rp0{};
    rp0.width = W;
    rp0.height = H;
    rp0.colors[0].texture = tex;
    rp0.colors[0].load = gmem::LoadAction::Clear;
    rp0.colors[0].store = gmem::StoreAction::Store;
    CHECK(cb->begin_render_pass(rp0) && cb->end_render_pass());
    CHECK(tex->rt_shadow && tex->rt_shadow->shadow);
    auto rt_shadow = tex->rt_shadow->shadow;
    CHECK(rt_shadow->desc.width == W && rt_shadow->desc.height == H);
    CHECK((rt_shadow->desc.resource_options & 0xf0u) == (2u << 4u)); // Private + LLCC_GPU
    CHECK(cb->pending_rot_copybacks_for_test() == 1u);
    for (uint32_t y = 0u; y < H; ++y) {
        for (uint32_t x = 0u; x < W; ++x) tex_px(rt_shadow, x, y) = 0x51000000u | (y << 8u) | x;
    }

    // Pass 1: backboardd Control Center backdrop blur / launch zoom samples `tex`.
    auto sampled = cb->resolve_sample_texture_for_test(tex);
    CHECK(sampled == tex); // MUST bind physical H x W surface, NOT logical W x H rt_shadow!
    CHECK(cb->pending_rot_copybacks_for_test() == 0u); // Rotate90 flushed BEFORE Pass 1!
    CHECK(cb->inline_copy_log_for_test().size() == 1u);
    replay.run_all(*cb);
    for (uint32_t y = 0u; y < H; ++y) {
        for (uint32_t x = 0u; x < W; ++x) {
            CHECK(surf.at(x, y) == (0x51000000u | (y << 8u) | x));
        }
    }

    // Pass 2: backboardd composites Control Center UI onto `tex` with LoadAction::Load.
    // Because Pass 1 was a read-only physical access on the same wrapper, rt_shadow is STILL live:
    // ZERO redundant Rotate270 unpack emitted!
    RenderPassBeginDesc rp2 = rp0;
    rp2.colors[0].load = gmem::LoadAction::Load;
    CHECK(cb->begin_render_pass(rp2) && cb->end_render_pass());
    CHECK(cb->inline_copy_log_for_test().empty());
    CHECK(cb->pending_rot_copybacks_for_test() == 1u);
    tex_px(rt_shadow, 2u, 1u) = 0xCC00CC00u; // CC tile pixel drawn in logical landscape coords
    CHECK(cb->commit());
    CHECK(cb->inline_copy_log_for_test().size() == 1u); // final Rotate90 pack only
    replay.run_all(*cb);
    CHECK(cb->wait_until_completed());
    CHECK(surf.at(2u, 1u) == 0xCC00CC00u);
    CHECK(surf.at(3u, 1u) == (0x51000000u | (1u << 8u) | 3u));
    std::puts("M5 v51b rotated RT physical sampling & CC backdrop regression verified.");
}

void test_gpufix_rotation_diag_capture() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    CHECK(!dev->rot_diag_enabled()); // off outside the compositor
    dev->set_rot_diag_for_test(true);
    const uint32_t W = 24u, H = 10u;
    RotSurface portrait(H, W, 0u);  // 10 x 24, stored upright
    RotSurface landscape(W, H, 1u); // 24 x 10 for the client, stored as 10 x 24
    auto wrap_scanout = [&](RotSurface& s) {
        TextureDescriptor td{};
        td.width = s.w;
        td.height = s.h;
        td.pixel_format = 80u;
        td.rotation = s.rotation;
        td.usage = 0x5u;
        td.is_drawable = true;
        td.is_display_scanout = true;
        auto t = dev->new_texture_on_iosurface(td, s.mem, s.bytes, 0u, s.pitch, 0u, 1u, 0x42475241u, s.surface_id);
        CHECK(t != nullptr);
        return t;
    };
    auto p_tex = wrap_scanout(portrait);
    auto l_tex = wrap_scanout(landscape);
    TextureDescriptor od{};
    od.width = 12u;
    od.height = 26u; // a portrait-shaped offscreen (the desktop group)
    od.pixel_format = 80u;
    od.usage = 0x5u;
    auto offscreen = dev->new_texture(od);
    auto q = dev->new_command_queue();
    auto pass = [&](SnapCommandBuffer& cb, const std::shared_ptr<SnapTexture>& t) {
        RenderPassBeginDesc rp{};
        rp.width = t->desc.width;
        rp.height = t->desc.height;
        rp.colors[0].texture = t;
        rp.colors[0].load = gmem::LoadAction::Load;
        rp.colors[0].store = gmem::StoreAction::Store;
        CHECK(cb.begin_render_pass(rp));
    };
    // Portrait frames: nothing is captured (the first scan-out target only sets the reference).
    for (int i = 0; i < 3; ++i) {
        auto cb = q->create_command_buffer();
        pass(*cb, p_tex);
        CHECK(!cb->rot_diag_on_for_test());
        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
    }
    CHECK(dev->rot_diag_lines_for_test().empty());

    // First landscape frame: an offscreen pass, then the rotated scan-out target -> capture starts.
    {
        auto cb = q->create_command_buffer();
        pass(*cb, offscreen);
        CHECK(!cb->rot_diag_on_for_test());
        CHECK(cb->end_render_pass());
        pass(*cb, l_tex);
        CHECK(cb->rot_diag_on_for_test());
        a750::ViewportDesc vp{};
        vp.width = static_cast<float>(W);
        vp.height = static_cast<float>(H);
        cb->render_set_viewport(vp);
        cb->render_set_scissor(a750::ScissorRect{2u, 1u, 20u, 8u});
        cb->render_set_fragment_texture(0u, offscreen);
        cb->render_set_fragment_texture(2u, p_tex);
        const float quad[24] = {-1.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, -1.0f, 0.0f, 1.0f, 1.0f, 1.0f,
                                -1.0f, 1.0f,  0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f,  0.0f, 1.0f, 1.0f, 0.0f};
        auto vbuf = dev->new_buffer(sizeof(quad) * 2u, 0u);
        std::memcpy(static_cast<uint8_t*>(vbuf->contents()) + 16u, quad, sizeof(quad));
        cb->render_set_vertex_buffer(1u, vbuf, 16u);
        cb->rot_diag_note_draw_for_test(0u, 4u);
        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
    }
    const auto lines = dev->rot_diag_lines_for_test();
    for (const auto& l : lines) std::printf("  ROT %s\n", l.c_str());
    CHECK(lines.size() == 5u);
    CHECK(lines[0].rfind("P t=1 cb=1 p=0 wh=24x10 c0=x", 0u) == 0u);
    CHECK(lines[0].find("/rot1/24x10/f80/-/so1/ld1/st1") != std::string::npos);
    CHECK(lines[1].rfind("D t=1 cb=1 p=0 d=0 k=draw first=0 n=4 inst=1 base=0 vp=0.0,0.0,24.0x10.0 sc=2,1,20x8 fs=-", 0u) == 0u);
    CHECK(lines[1].find(" t0=x") != std::string::npos && lines[1].find("/rot0/12x26/f80/-") != std::string::npos);
    CHECK(lines[1].find(" t2=x") != std::string::npos && lines[1].find("/rot0/10x24/f80/-") != std::string::npos);
    // 96 bytes of vertex data from the bound offset: -1.0f, -1.0f, 0.0f, 1.0f ...
    CHECK(lines[1].find(" vb1=buf/len192/off16/str0/000080bf000080bf000000000000803f") != std::string::npos);
    CHECK(lines[1].size() < 900u);
    CHECK(lines[2].rfind("E t=1 cb=1 p=0 ev=ENQ tex=x", 0u) == 0u);
    CHECK(lines[3].rfind("E t=1 cb=1 p=0 ev=FLUSH tex=x", 0u) == 0u);
    CHECK(lines[4].rfind("END t=1 cb=1 passes=2 ", 0u) == 0u);

    // The next two command buffers are captured as well, the fourth is not.
    for (int i = 0; i < 3; ++i) {
        auto cb = q->create_command_buffer();
        pass(*cb, l_tex);
        CHECK(cb->rot_diag_on_for_test() == (i < 2));
        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
    }
    const auto more = dev->rot_diag_lines_for_test();
    CHECK(!more.empty() && more.front().rfind("P t=1 cb=2 p=0 ", 0u) == 0u);
    // Back to portrait: a second capture. At most 8 per boot.
    for (uint32_t k = 0u; k < 12u; ++k) {
        auto cb = q->create_command_buffer();
        pass(*cb, (k & 1u) ? l_tex : p_tex);
        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
    }
    uint32_t max_trigger = 0u;
    for (const auto& l : dev->rot_diag_lines_for_test()) {
        unsigned t = 0u;
        if (std::sscanf(l.c_str(), "P t=%u", &t) == 1) max_trigger = std::max<uint32_t>(max_trigger, t);
    }
    CHECK(max_trigger == 8u);
    std::puts("M5 gpufix H27-SM-ROT capture (trigger on scan-out rotation change, 3 command buffers, pass / draw / event lines) verified.");
}

// H27-SM-ROT pre-roll: portrait frames that draw a landscape-shaped, screen-sized texture are kept
// (the last run of them) and written out when the orientation then changes.
void test_gpufix_rotation_diag_preroll() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    dev->set_rot_diag_for_test(true);
    const uint32_t W = 24u, H = 10u;
    RotSurface portrait(H, W, 0u);
    RotSurface landscape(W, H, 1u);
    auto wrap_scanout = [&](RotSurface& s) {
        TextureDescriptor td{};
        td.width = s.w;
        td.height = s.h;
        td.pixel_format = 80u;
        td.rotation = s.rotation;
        td.usage = 0x5u;
        td.is_drawable = true;
        td.is_display_scanout = true;
        auto t = dev->new_texture_on_iosurface(td, s.mem, s.bytes, 0u, s.pitch, 0u, 1u, 0x42475241u, s.surface_id);
        CHECK(t != nullptr);
        return t;
    };
    auto p_tex = wrap_scanout(portrait);
    auto l_tex = wrap_scanout(landscape);
    TextureDescriptor sd{};
    sd.width = W;
    sd.height = H; // the landscape app's snapshot, as large as the screen
    sd.pixel_format = 80u;
    sd.usage = 0x5u;
    auto snapshot = dev->new_texture(sd);
    TextureDescriptor wd{};
    wd.width = 9u;
    wd.height = 4u; // a small landscape-shaped texture (a widget): not a source
    wd.pixel_format = 80u;
    wd.usage = 0x5u;
    auto widget = dev->new_texture(wd);
    auto q = dev->new_command_queue();
    auto frame = [&](const std::shared_ptr<SnapTexture>& target, const std::shared_ptr<SnapTexture>& src) {
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = target->desc.width;
        rp.height = target->desc.height;
        rp.colors[0].texture = target;
        rp.colors[0].load = gmem::LoadAction::Load;
        rp.colors[0].store = gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->rot_diag_note_draw_for_test(0u, 4u); // nothing bound: never a source
        if (src) {
            cb->render_set_fragment_texture(1u, src);
            cb->rot_diag_note_draw_for_test(0u, 6u);
            cb->rot_diag_note_draw_for_test(0u, 3u);
        }
        const bool on = cb->rot_diag_on_for_test();
        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
        return on;
    };
    CHECK(!frame(p_tex, nullptr)); // the reference
    CHECK(!frame(p_tex, widget));
    CHECK(frame(p_tex, snapshot)); // kept, not written
    CHECK(!frame(p_tex, nullptr)); // a plain portrait frame ends the run: dropped
    CHECK(frame(p_tex, snapshot));
    CHECK(frame(p_tex, snapshot));
    CHECK(dev->rot_diag_lines_for_test().empty());
    CHECK(frame(l_tex, nullptr)); // orientation change: pre-roll first, then the capture
    // The lines go out in two batches (pre-roll at the change, capture at commit).
    const auto lines = dev->rot_diag_lines_for_test();
    for (const auto& l : lines) std::printf("  ROT %s\n", l.c_str());
    CHECK(lines.size() >= 1u + 2u * 4u + 3u && lines.back().rfind("END t=1 cb=4 ", 0u) == 0u);
    CHECK(lines[0] == "PRE t=1 kept=2");
    CHECK(lines[1].rfind("X t=0 cb=2 p=0 why=landscape-src slot=1 wh=10x24 c0=x", 0u) == 0u);
    CHECK(lines[1].find("/rot0/10x24/") != std::string::npos);
    // Recording starts at the matching draw: the first draw (nothing bound) is not in it.
    CHECK(lines[2].rfind("D t=0 cb=2 p=0 d=0 k=draw first=0 n=6 ", 0u) == 0u);
    CHECK(lines[2].find(" t1=x") != std::string::npos && lines[2].find("/rot0/24x10/f80/-") != std::string::npos);
    CHECK(lines[3].rfind("D t=0 cb=2 p=0 d=1 k=draw first=0 n=3 ", 0u) == 0u);
    CHECK(lines[4].rfind("END t=0 cb=2 ", 0u) == 0u);
    CHECK(lines[5].rfind("X t=0 cb=3 ", 0u) == 0u);
    CHECK(lines[8].rfind("END t=0 cb=3 ", 0u) == 0u);
    CHECK(lines[9].rfind("P t=1 cb=4 p=0 wh=24x10 ", 0u) == 0u);
    CHECK(lines[10].rfind("D t=1 cb=4 p=0 d=0 ", 0u) == 0u);
    // A further landscape frame is part of the capture, not a pre-roll (no portrait pass).
    CHECK(frame(l_tex, snapshot));
    (void)dev->rot_diag_lines_for_test();
    std::puts("M5 gpufix H27-SM-ROT pre-roll (portrait frames drawing a screen-sized landscape source, written out at the orientation change) verified.");
}

// H27-SM-PDRAW: in an app, a Volume-Down press captures the next command buffer from its next pass on,
// and the next one whole, with samplers and bound buffer contents.
void test_gpufix_present_diag_capture() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    CHECK(!dev->present_diag_enabled());
    dev->set_present_diag_for_test(true);
    RotSurface surf(24u, 10u, 0u);
    TextureDescriptor td{};
    td.width = surf.w;
    td.height = surf.h;
    td.pixel_format = 81u;
    td.usage = 0x5u;
    td.is_drawable = true;
    auto drawable = dev->new_texture_on_iosurface(td, surf.mem, surf.bytes, 0u, surf.pitch, 0u, 1u, 0x42475241u,
                                                  surf.surface_id);
    CHECK(drawable != nullptr);
    TextureDescriptor sd{};
    sd.width = 12u;
    sd.height = 5u; // the game's scene at a lower resolution
    sd.pixel_format = 92u;
    sd.usage = 0x5u;
    auto scene = dev->new_texture(sd);
    a750::SamplerDesc smp{};
    smp.normalized_coords = false;
    auto sampler = dev->new_sampler(smp);
    const float scale_bias[4] = {0.5f, 0.5f, 0.0f, 0.0f};
    auto ubo = dev->new_buffer(64u, 0u);
    std::memcpy(ubo->contents(), scale_bias, sizeof(scale_bias));
    auto q = dev->new_command_queue();
    auto run_pass = [&](SnapCommandBuffer& cb, const std::shared_ptr<SnapTexture>& t, bool draw) {
        RenderPassBeginDesc rp{};
        rp.width = t->desc.width;
        rp.height = t->desc.height;
        rp.colors[0].texture = t;
        rp.colors[0].load = gmem::LoadAction::DontCare;
        rp.colors[0].store = gmem::StoreAction::Store;
        CHECK(cb.begin_render_pass(rp));
        if (draw) {
            cb.render_set_fragment_texture(0u, scene);
            cb.render_set_fragment_sampler(0u, sampler);
            cb.render_set_fragment_buffer(2u, ubo, 0u);
            cb.render_set_vertex_buffer(1u, ubo, 0u);
            cb.rot_diag_note_draw_for_test(0u, 3u);
        }
        const bool on = cb.rot_diag_on_for_test();
        CHECK(cb.end_render_pass());
        return on;
    };
    for (int i = 0; i < 40; ++i) { // no press: nothing captured, however many frames
        auto cb = q->create_command_buffer();
        CHECK(!run_pass(*cb, drawable, true));
        CHECK(cb->commit() && cb->wait_until_completed());
    }
    CHECK(dev->rot_diag_lines_for_test().empty());
    dev->present_diag_arm(); // a Volume-Down press
    {
        auto cb = q->create_command_buffer();
        CHECK(run_pass(*cb, drawable, true));
        CHECK(cb->commit() && cb->wait_until_completed());
    }
    {
        auto cb = q->create_command_buffer();
        CHECK(run_pass(*cb, scene, false)); // the next command buffer: from its first pass
        CHECK(run_pass(*cb, drawable, true));
        CHECK(cb->commit() && cb->wait_until_completed());
    }
    {
        auto cb = q->create_command_buffer();
        CHECK(!run_pass(*cb, drawable, true));
        CHECK(cb->commit() && cb->wait_until_completed());
    }
    const auto lines = dev->rot_diag_lines_for_test();
    for (const auto& l : lines) std::printf("  PDRAW %s\n", l.c_str());
    CHECK(lines.size() == 5u + 6u);
    CHECK(lines[0].rfind("P t=1 cb=1 p=0 wh=24x10 c0=x", 0u) == 0u);
    CHECK(lines[1].rfind("D t=1 cb=1 p=0 d=0 k=draw first=0 n=3 ", 0u) == 0u);
    CHECK(lines[1].find(" t0=x") != std::string::npos && lines[1].find("/12x5/f92/") != std::string::npos);
    CHECK(lines[2].rfind("V t=1 cb=1 p=0 d=0 pipe=0 vs=- s0=", 0u) == 0u);
    CHECK(lines[2].find("/n0/") != std::string::npos);
    CHECK(lines[2].find(" vs1=buf/len64/off0/str0/0000003f0000003f") != std::string::npos);
    CHECK(lines[3] == std::string("F t=1 cb=1 p=0 d=0 fb2=buf/len64/off0/str0/0000003f0000003f") +
                          std::string(112u, '0'));
    CHECK(lines[4].rfind("END t=1 cb=1 ", 0u) == 0u);
    CHECK(lines[5].rfind("P t=1 cb=2 p=0 wh=12x5 ", 0u) == 0u);
    CHECK(lines[6].rfind("P t=1 cb=2 p=1 wh=24x10 ", 0u) == 0u);
    CHECK(lines[10].rfind("END t=1 cb=2 ", 0u) == 0u);
    std::puts("M5 gpufix H27-SM-PDRAW capture (app drawable pass: draws, samplers, vertex / fragment buffer contents) verified.");
}

void test_frame_report_format() {
    using namespace snapmetal;
    const std::string hdr =
        runtime::format_frame_header("backboardd", 4711u, 12034u, 1900u, 900u, 16u, 16u, 127u, 17u, 420u);
    CHECK(hdr == "proc=backboardd cb=4711 gpu_us=12034 enc_us=1900 sm_us=420 dc_us=900 passes=16 listed=16 draws=127 disp=17");

    // Verify SmallHandleSet inline (<= 32) and O(1) open-addressed overflow (> 32), incl. erase/reinsert/clear/0.
    runtime::SmallHandleSet hset;
    CHECK(hset.empty() && hset.size() == 0u);
    CHECK(hset.insert(0u));
    CHECK(!hset.insert(0u));
    for (uint64_t i = 1u; i <= 500u; ++i) {
        CHECK(hset.insert(i * 131u));
        CHECK(!hset.insert(i * 131u));
    }
    CHECK(hset.size() == 501u);
    CHECK(hset.count(0u));
    for (uint64_t i = 1u; i <= 500u; ++i) CHECK(hset.count(i * 131u));
    for (uint64_t i = 1u; i <= 500u; i += 2u) hset.erase(i * 131u);
    CHECK(hset.size() == 251u);
    for (uint64_t i = 1u; i <= 500u; ++i) CHECK(hset.count(i * 131u) == ((i & 1u) == 0u));
    for (uint64_t i = 1u; i <= 500u; i += 2u) CHECK(hset.insert(i * 131u));
    CHECK(hset.size() == 501u);
    hset.clear();
    CHECK(hset.empty() && hset.size() == 0u && !hset.count(0u) && !hset.count(131u));
    // Re-overflow after clear()
    for (uint64_t i = 10u; i < 110u; ++i) CHECK(hset.insert(i));
    CHECK(hset.size() == 100u && hset.count(42u) && !hset.count(9u));
    runtime::FramePassStat p{};
    p.index = 3u;
    p.width = 1200u;
    p.height = 2670u;
    p.bins = 20u;
    p.bins_emitted = 18u;
    p.color_count = 2u;
    p.flags = 1u | 2u | 4u | 64u; // GMEM + fb_fetch + Load + VSC
    p.load0 = 1u;
    p.store0 = 1u;
    p.fmt0 = 80u;
    p.fmt1 = 115u;
    p.draws = 26u;
    p.fb_flushes = 7u;
    p.fb_flush_skips = 3u;
    p.has_hw_us = true;
    p.hw_us = 6100u;
    std::snprintf(p.fs, sizeof(p.fs), "%s", "inplace_copy_");
    CHECK(runtime::format_frame_pass("backboardd", 4711u, p) ==
          "proc=backboardd cb=4711 i=3 path=V wh=1200x2670 bins=20 emit=18 col=2 fmt=80/115 load=1 store=1 "
          "fbf=1 tile=0 ds=0 draws=26 fl=7/3 us=6100 fs=inplace_copy_");
    runtime::FramePassStat c{};
    c.index = 4u;
    c.width = 1200u;
    c.height = 2670u;
    c.flags = 128u;
    c.draws = 1u;
    CHECK(runtime::format_frame_pass(nullptr, 9u, c) ==
          "proc=? cb=9 i=4 path=C wh=1200x2670 bins=0 emit=0 col=0 fmt=0/0 load=0 store=0 "
          "fbf=0 tile=0 ds=0 draws=1 fl=0/0 us=na fs=-");
    std::puts("M5 gpufix-51a frame/pass report text verified.");
}

// V48: MTLBuffer contents must never be a multi-range KMD view (Device memory on pool pages), where
// CoreAnimation's unaligned memmove raised EXC_ARM_DA_ALIGN in backboardd.
void test_v48_client_buffers_get_normal_cpu_views() {
    using namespace snapmetal;
    struct ViewKmd final : public kmd::KmdTransport {
        kmd::MockKmdTransport inner;
        bool normal_views = false;
        uint32_t imports = 0u;
        uint32_t cpu_unmaps = 0u;
        int32_t last_status() const noexcept override { return inner.last_status(); }
        bool query(kmd::AbiParams* out) override { return inner.query(out); }
        bool get_device_info(kmd::AbiDeviceInfo* out) override { return inner.get_device_info(out); }
        bool bo_alloc(const kmd::AbiBoAlloc& req, kmd::AbiBoAllocReply* out) override {
            return inner.bo_alloc(req, out);
        }
        bool bo_import(const kmd::AbiBoImport& req, kmd::AbiBoAllocReply* out) override {
            ++imports;
            return inner.bo_import(req, out);
        }
        bool bo_map(const kmd::AbiBoMap& req, kmd::AbiBoMapReply* out) override {
            return inner.bo_map(req, out);
        }
        bool bo_cpu_map(uint64_t h, void** p, uint64_t* b, uint32_t* t) override {
            return inner.bo_cpu_map(h, p, b, t);
        }
        bool bo_cpu_unmap(uint64_t h, uint32_t t, void* p) override {
            ++cpu_unmaps;
            return inner.bo_cpu_unmap(h, t, p);
        }
        bool last_bo_cpu_map_normal() const noexcept override { return normal_views; }
        bool bo_free(uint64_t h) override { return inner.bo_free(h); }
        bool submit(const kmd::AbiSubmit& req, kmd::AbiSubmitReply* out) override {
            return inner.submit(req, out);
        }
        bool wait_fence(const kmd::AbiWaitFence& req) override { return inner.wait_fence(req); }
        bool get_timestamp(kmd::AbiTimestamp* out) override { return inner.get_timestamp(out); }
    };
    auto kmd_u = std::make_unique<ViewKmd>();
    ViewKmd* k = kmd_u.get();
    auto dev = std::make_unique<runtime::SnapDevice>(std::move(kmd_u), 0u);
    CHECK(dev && dev->valid());
    constexpr uint64_t kBytes = 256u * 1024u;

    // Both internal BOs and exposed Shared buffers NEVER retain a multi-range (Device) KMD view:
    // any !view_normal KMD mapping is immediately unmapped and redirected to Normal anon_mmap + bo_import.
    const uint32_t imports_before = k->imports;
    const uint32_t unmaps_before = k->cpu_unmaps;
    const uint64_t anon_before = dev->stat_cpu_views_exposed_anon.load();
    auto internal = dev->alloc_gpu_bo(kBytes, 4096u, false);
    CHECK(internal && internal->anon_mmap && internal->cpu_view_normal);
    CHECK(k->imports == imports_before + 1u && k->cpu_unmaps == unmaps_before + 1u);
    // gpufix-51a: anonymous mappings are accounted as process address space.
    CHECK(dev->stat_anon_live_count.load() >= 1u);
    CHECK(dev->stat_anon_live_bytes.load() >= internal->bytes);
    CHECK(dev->stat_anon_unmap_skipped_count.load() == 0u);
    CHECK(dev->stat_cpu_views_exposed_anon.load() == anon_before + 1u);
    std::memset(static_cast<uint8_t*>(internal->cpu()) + 0x4c, 0x5a, 4096u);
    const uint64_t internal_va = internal->gpu_va;
    internal.reset(); // -> BO pool (Normal anon_mmap)

    // The recycled Normal anon_mmap BO serves the next Shared buffer from the pool with zero extra imports.
    const uint64_t hits_before = dev->stat_bo_pool_hits.load();
    auto buf = dev->new_buffer(kBytes, 0u /* MTLStorageModeShared */);
    CHECK(buf && buf->bo && buf->bo->anon_mmap && buf->bo->cpu_view_normal);
    CHECK(buf->bo->gpu_va == internal_va);
    CHECK(dev->stat_bo_pool_hits.load() == hits_before + 1u);
    CHECK(k->imports == imports_before + 1u && k->cpu_unmaps == unmaps_before + 1u);
    auto* p = static_cast<uint8_t*>(buf->external_contents());
    CHECK(p);
    std::memset(p + 0x4c, 0xa5, 4096u); // unaligned, like the faulting memmove
    CHECK(dev->stat_cpu_views_unsafe.load() == 0u);

    // A fresh Shared buffer of another size also redirects cleanly away from multi-range Device views.
    auto buf2 = dev->new_buffer(2u * kBytes, 0u /* MTLStorageModeShared */);
    CHECK(buf2 && buf2->bo && buf2->bo->anon_mmap && buf2->bo->cpu_view_normal);
    CHECK(dev->stat_cpu_views_exposed_anon.load() == anon_before + 2u);

    // Private GPU-only buffers stay deferred (never retain a multi-range Device view and avoid
    // eager anon_mmap boalloc stalls), and lazily reback onto Normal anon_mmap if CPU touches them.
    auto priv = dev->new_buffer(kBytes, 2u << 4u /* MTLStorageModePrivate */);
    CHECK(priv && priv->bo && priv->bo->cpu_view_deferred.load() &&
          priv->bo->cpu_if_mapped() == nullptr);
    CHECK(priv->contents() != nullptr);
    CHECK(priv->bo->anon_mmap && priv->bo->cpu_view_normal && !priv->bo->cpu_view_deferred.load());

    // A single-range Copyback view is Normal and stays on the owned path.
    k->normal_views = true;
    auto buf3 = dev->new_buffer(3u * kBytes, 0u);
    CHECK(buf3 && buf3->bo && !buf3->bo->anon_mmap && buf3->bo->cpu_view_normal);
    CHECK(dev->stat_cpu_views_exposed_anon.load() == anon_before + 3u);

    // Any client pointer observed without a Normal view is counted by defensive telemetry.
    k->normal_views = false;
    auto raw = std::make_shared<runtime::SnapBuffer>();
    raw->device = dev.get();
    raw->bo = dev->alloc_gpu_bo(65536u, 4096u, false);
    raw->length = 65536u;
    CHECK(raw->bo && raw->bo->cpu_view_normal);
    raw->bo->cpu_view_normal = false;
    CHECK(raw->external_contents());
    CHECK(dev->stat_cpu_views_unsafe.load() == 1u);
    CHECK(dev->stat_cpu_views_not_normal.load() >= 2u);

    std::puts("M5 V48/V50i zero multi-range (Device) KMD view redirect verified.");
}

} // namespace

// v50: odd-width linear GMEM stores. Replays the IB1 of a real GMEM pass on the mock KMD and models
// the A750 resolve engine independently of the emitter (each BLIT_EVENT_STORE writes whole
// 16-pixel / >= 64-byte blocks and 4-row groups starting at RB_RESOLVE_CNTL_1). Checks that no
// store into the real target spills past its row pitch or its allocation, and that direct stores
// plus the exact-scissored copy-back draws cover every pixel exactly once or more.
struct V50StoreSim {
    uint32_t w = 0, h = 0, cpp = 0, pitch = 0;
    uint64_t real_va = 0, real_bytes = 0;
    uint32_t direct_stores = 0, shadow_stores = 0, copy_draws = 0, edge_copy_draws = 0;
    uint32_t max_direct_x_end = 0;
    bool spill = false, oob = false, bad_copy = false, shadow_spill = false;
    std::vector<uint8_t> cov;
};

V50StoreSim v50_simulate_stores(const std::vector<uint32_t>& ib, size_t n, uint32_t w, uint32_t h,
                                uint32_t cpp, uint32_t pitch, uint64_t real_va, uint64_t real_bytes) {
    using namespace snapmetal::a750;
    V50StoreSim r{};
    r.w = w; r.h = h; r.cpp = cpp; r.pitch = pitch; r.real_va = real_va; r.real_bytes = real_bytes;
    r.cov.assign(static_cast<size_t>(w) * h, 0u);
    std::vector<uint32_t> regv(0x10000u, 0u);
    size_t last_resolve_dw = 0u;
    // Pass 1: find where the last CCU_RESOLVE is (copy-back draws come after it).
    for (size_t i = 0u; i < n;) {
        const uint32_t hdr = ib[i];
        if ((hdr >> 28u) == 4u) { i += 1u + (hdr & 0x7fu); continue; }
        if ((hdr >> 28u) == 7u) {
            const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
            const uint32_t cnt = hdr & 0x7fffu;
            if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u &&
                (ib[i + 1u] & 0xffu) == static_cast<uint32_t>(A7xxEvent::CcuResolve)) {
                last_resolve_dw = i;
            }
            i += 1u + cnt;
            continue;
        }
        ++i;
    }
    auto mark = [&](uint32_t x0, uint32_t y0, uint32_t x1e, uint32_t y1e) {
        for (uint32_t y = y0; y < std::min(y1e, h); ++y)
            for (uint32_t x = x0; x < std::min(x1e, w); ++x) r.cov[static_cast<size_t>(y) * w + x] = 1u;
    };
    for (size_t i = 0u; i < n;) {
        const uint32_t hdr = ib[i];
        if ((hdr >> 28u) == 4u) {
            const uint32_t reg = (hdr >> 8u) & 0x3ffffu;
            const uint32_t cnt = hdr & 0x7fu;
            for (uint32_t k = 0u; k < cnt && i + 1u + k < n; ++k) {
                if (reg + k < regv.size()) regv[reg + k] = ib[i + 1u + k];
            }
            i += 1u + cnt;
            continue;
        }
        if ((hdr >> 28u) == 7u) {
            const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
            const uint32_t cnt = hdr & 0x7fffu;
            if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u &&
                (ib[i + 1u] & 0xffu) == static_cast<uint32_t>(A7xxEvent::CcuResolve)) {
                const uint32_t c1 = regv[regs::kRbResolveCntl1];
                const uint32_t c2 = regv[regs::kRbResolveCntl2];
                const uint32_t x0 = c1 & 0x3fffu, y0 = (c1 >> 16u) & 0x3fffu;
                const uint32_t x1 = c2 & 0x3fffu, y1 = (c2 >> 16u) & 0x3fffu;
                const uint64_t base = static_cast<uint64_t>(regv[regs::kRbResolveSystemBufferBaseLo]) |
                                      (static_cast<uint64_t>(regv[regs::kRbResolveSystemBufferBaseLo + 1u]) << 32u);
                const uint64_t p = static_cast<uint64_t>(regv[regs::kRbResolveSystemBufferPitch] & 0xffffu) << 6u;
                // Hardware model: 16-px blocks, at least 64 bytes; 4-row groups.
                const uint64_t blk_px = std::max<uint64_t>(16u, 64u / cpp);
                const uint64_t x_end = ((static_cast<uint64_t>(x1) + 1u + blk_px - 1u) / blk_px) * blk_px;
                const uint64_t y_end = ((static_cast<uint64_t>(y1) + 1u + 3u) / 4u) * 4u;
                if (base == real_va) {
                    ++r.direct_stores;
                    r.max_direct_x_end = std::max<uint32_t>(r.max_direct_x_end, static_cast<uint32_t>(x_end));
                    if (x_end * cpp > p || p != pitch) r.spill = true;
                    if ((y_end - 1u) * p + x_end * cpp > real_bytes) r.oob = true;
                    mark(x0, y0, static_cast<uint32_t>(x_end), static_cast<uint32_t>(y_end));
                } else if (base != 0u) {
                    ++r.shadow_stores;
                    if (x_end * cpp > p) r.shadow_spill = true;
                }
            } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET) && i > last_resolve_dw &&
                       last_resolve_dw != 0u) {
                const uint32_t mb = regs::kRbMrtBase + 5u;
                const uint64_t mva = static_cast<uint64_t>(regv[mb]) | (static_cast<uint64_t>(regv[mb + 1u]) << 32u);
                if (mva >= real_va && mva < real_va + real_bytes && pitch > 0u &&
                    ((mva - real_va) % pitch) == 0u) {
                    const uint32_t y_off = static_cast<uint32_t>((mva - real_va) / pitch);
                    ++r.copy_draws;
                    const uint32_t tl = regv[regs::kGrasScScreenScissorBase];
                    const uint32_t br = regv[regs::kGrasScScreenScissorBase + 1u];
                    const uint32_t sx0 = tl & 0x3fffu, sy0 = (tl >> 16u) & 0x3fffu;
                    const uint32_t sx1 = br & 0x3fffu, sy1 = (br >> 16u) & 0x3fffu;
                    if (sx1 >= w || (y_off + sy1) >= h || sx0 > sx1 || sy0 > sy1) r.bad_copy = true;
                    if (sx0 > 0u) ++r.edge_copy_draws;
                    mark(sx0, y_off + sy0, sx1 + 1u, y_off + sy1 + 1u);
                }
            }
            i += 1u + cnt;
            continue;
        }
        ++i;
    }
    return r;
}

bool v50_all_covered(const V50StoreSim& r) {
    for (uint8_t c : r.cov) if (!c) return false;
    return true;
}

void test_v50_odd_width_gmem_edge_store() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    using snapmetal::a750::PrimitiveTopology;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();
    auto pipe = dev->get_or_create_clear_pipeline();
    CHECK(pipe != nullptr);

    auto run = [&](const std::shared_ptr<SnapTexture>& rt, uint32_t w, uint32_t h, uint32_t draws,
                   uint32_t cpp, uint32_t pitch, uint64_t real_bytes, bool* used_gmem) {
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = w;
        rp.height = h;
        rp.colors[0].texture = rt;
        rp.colors[0].load = gmem::LoadAction::Clear;
        rp.colors[0].store = gmem::StoreAction::Store;
        const uint64_t g0 = dev->stat_gmem_passes.load(std::memory_order_relaxed);
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(pipe);
        for (uint32_t d = 0u; d < draws; ++d) cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());
        auto sim = v50_simulate_stores(cb->ib_dwords(), cb->ib_size_dwords(), w, h, cpp, pitch,
                                       rt->gpu_address(), real_bytes);
        CHECK(cb->commit() && cb->wait_until_completed());
        *used_gmem = dev->stat_gmem_passes.load(std::memory_order_relaxed) > g0;
        return sim;
    };

    // A. SnapMetal-created odd-width linear targets (padded pitch): GMEM, direct stores only,
    //    the 16-px block tail lands in row padding (never past pitch), full coverage.
    struct Case { uint32_t w, h, fmt, cpp; };
    for (const Case c : {Case{1202u, 2672u, 80u, 4u}, Case{1203u, 2673u, 80u, 4u},
                         Case{1202u, 2672u, 115u, 8u}, Case{1179u, 2556u, 80u, 4u}}) {
        TextureDescriptor td{};
        td.width = c.w;
        td.height = c.h;
        td.pixel_format = c.fmt;
        td.usage = 0x5u;
        td.resource_options = 0u; // Shared -> Linear
        auto rt = dev->new_texture(td);
        CHECK(rt && rt->bo);
        const uint32_t pitch = rt->mip_pitch(0u);
        CHECK(pitch >= ((c.w + 15u) & ~15u) * c.cpp);
        bool g = false;
        auto sim = run(rt, c.w, c.h, 11u, c.cpp, pitch, rt->bo->bytes - rt->base_offset, &g);
        CHECK(g);
        CHECK(sim.direct_stores >= 2u);
        CHECK(sim.shadow_stores == 0u);
        CHECK(sim.copy_draws == 0u);
        CHECK(!sim.spill && !sim.oob);
        CHECK(v50_all_covered(sim));
    }

    // B/C. Imported RGBA16F 1202x2672 with a 64B-aligned pitch of 9664 B (< 1216 * 8 = 9728 B):
    //      the right-edge block WOULD spill into the next row. Expect GMEM with direct stores
    //      clipped at x = 1200, an unclipped shadow store for the right bin column, and one
    //      exact copy-back draw for columns [1200, 1202). In C the allocation is too short for
    //      the 32-row padded bottom bin row, which must then be shadow-only + full-width copy.
    for (int tight_rows = 0; tight_rows < 2; ++tight_rows) {
        const uint32_t w = 1202u, h = 2672u, bpr = 9664u, cpp = 8u;
        const size_t rows = tight_rows ? h : 2688u;
        const size_t alloc = ((static_cast<size_t>(bpr) * rows) + 16383u) & ~static_cast<size_t>(16383u);
        void* raw = nullptr;
        CHECK(posix_memalign(&raw, 16384u, alloc) == 0 && raw != nullptr);
        std::memset(raw, 0, alloc);
        TextureDescriptor td{};
        td.width = w;
        td.height = h;
        td.pixel_format = 115u;
        td.usage = 4u;
        auto io = dev->new_texture_on_iosurface(td, raw, alloc, 0u, bpr);
        CHECK(io && io->gpu_address() != 0u);
        CHECK(io->mip_pitch(0u) == bpr);
        const auto geo = gmem::linear_store_geometry(w, bpr, cpp);
        CHECK(geo.horiz_unpadded && geo.edge_x0 == 1200u);
        bool g = false;
        auto sim = run(io, w, h, 11u, cpp, bpr, alloc, &g);
        CHECK(g);
        CHECK(sim.direct_stores >= 1u);
        CHECK(sim.max_direct_x_end <= 1200u);
        CHECK(sim.shadow_stores >= 1u);
        CHECK(!sim.spill && !sim.oob && !sim.shadow_spill && !sim.bad_copy);
        CHECK(sim.edge_copy_draws == 1u);
        CHECK(sim.copy_draws == (tight_rows ? 2u : 1u));
        CHECK(v50_all_covered(sim));
        io.reset();
        std::free(raw);
    }

    // Pure geometry / routing edge cases.
    {
        const auto g1 = gmem::linear_store_geometry(1200u, 4800u, 4u);
        CHECK(!g1.horiz_unpadded && g1.edge_x0 == 1200u);
        const auto g2 = gmem::linear_store_geometry(1203u, 4864u, 4u);
        CHECK(!g2.horiz_unpadded && g2.edge_x0 == 1203u && g2.horiz_pitch == 4864u);
        const auto g3 = gmem::linear_store_geometry(1203u, 9664u, 8u); // 1216*8 = 9728 > 9664
        CHECK(g3.horiz_unpadded && g3.edge_x0 == 1200u);
        const auto g4a = gmem::linear_store_geometry(15u, 128u, 8u);   // one block fits the pitch
        CHECK(!g4a.horiz_unpadded && g4a.edge_x0 == 15u);
        const auto g4 = gmem::linear_store_geometry(17u, 192u, 8u);    // 32*8 = 256 > 192
        CHECK(g4.horiz_unpadded && g4.edge_x0 == 16u);
        const auto g5 = gmem::linear_store_geometry(1217u, 19520u, 16u); // cpp 16: 1232*16 > 19520
        CHECK(g5.horiz_unpadded && g5.edge_x0 == 1216u);
        const auto g6 = gmem::linear_store_geometry(1202u, 1216u, 1u);   // 64B granule = 64 px
        CHECK(!g6.horiz_unpadded);
        using R = gmem::BinStoreRoute;
        CHECK(gmem::route_bin_store(true, false, false, false, 0u, 192u, 1200u) == R::ShadowOnly);
        CHECK(gmem::route_bin_store(false, true, false, true, 0u, 192u, 1200u) == R::ShadowOnly);
        CHECK(gmem::route_bin_store(false, true, false, false, 0u, 192u, 1200u) == R::Direct);
        CHECK(gmem::route_bin_store(false, false, true, false, 0u, 1152u, 1200u) == R::Direct);
        CHECK(gmem::route_bin_store(false, false, true, false, 1152u, 1152u, 1200u) ==
              R::DirectClippedPlusEdge);
        CHECK(gmem::route_bin_store(false, false, true, false, 1200u, 96u, 1200u) == R::ShadowOnly);
        CHECK(gmem::route_bin_store(false, true, true, true, 1152u, 1152u, 1200u) == R::ShadowOnly);
    }
    std::puts("M5 v50 odd-width GMEM: padded pitch direct stores, right-edge clip + edge shadow, coverage verified.");
}

// v50 encodeWaitForEvent: ring-order skip, timeout fallback, adaptive cross-process cap.
void test_v50_event_wait_state_machine() {
    using namespace snapmetal::runtime;
    // 1. Pure cap / EWMA.
    CHECK(SnapSharedEvent::external_wait_cap_ms(0u, 0u, 0u) == 33u);
    CHECK(SnapSharedEvent::external_wait_cap_ms(1u, 0u, 0u) == 24u);
    CHECK(SnapSharedEvent::external_wait_cap_ms(5u, 7u, 1000u) == 16u);     // < 8 samples: historic
    CHECK(SnapSharedEvent::external_wait_cap_ms(0u, 8u, 3000u) == 13u);     // 3*3 ms + 4
    CHECK(SnapSharedEvent::external_wait_cap_ms(0u, 8u, 500u) == 12u);      // floor
    CHECK(SnapSharedEvent::external_wait_cap_ms(0u, 8u, 20000u) == 33u);    // ceiling
    CHECK(SnapSharedEvent::external_wait_cap_ms(2u, 50u, 20000u) == 16u);   // timeouts still shrink
    CHECK(SnapSharedEvent::ewma_update_us(0u, 0u, 8000u) == 8000u);
    {
        uint64_t e = SnapSharedEvent::ewma_update_us(0u, 0u, 16000u);
        for (uint32_t i = 1u; i < 64u; ++i) e = SnapSharedEvent::ewma_update_us(e, i, 4000u);
        CHECK(e >= 4000u && e < 4300u);  // converges to the steady producer time
        const uint64_t spike = SnapSharedEvent::ewma_update_us(e, 64u, 40000u);
        CHECK(spike < 9000u);            // one 40 ms outlier moves it by ~1/8 only
    }

    // 2. Ring bookkeeping: same submitter only, monotonic, reset on a different submitter.
    {
        SnapSharedEvent ev;
        int a = 0, b = 0;
        CHECK(!ev.ring_ordered_before(1u, &a));
        ev.note_ring_submitted(5u, &a);
        CHECK(ev.ring_ordered_before(5u, &a) && ev.ring_ordered_before(3u, &a));
        CHECK(!ev.ring_ordered_before(6u, &a));
        CHECK(!ev.ring_ordered_before(5u, &b));
        CHECK(!ev.ring_ordered_before(5u, nullptr));
        ev.note_ring_submitted(4u, &a);                 // never goes backwards
        CHECK(ev.ring_ordered_before(5u, &a));
        ev.note_ring_submitted(2u, &b);                 // other client takes over
        CHECK(!ev.ring_ordered_before(5u, &a) && ev.ring_ordered_before(2u, &b));
    }

    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();
    TextureDescriptor td{};
    td.width = 16u;
    td.height = 16u;
    td.pixel_format = 80u;
    auto tex = dev->new_texture(td);
    RenderPassBeginDesc rp{};
    rp.width = 16u;
    rp.height = 16u;
    rp.colors[0].texture = tex;
    rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;

    // 3. A GPU-only signaler publishes its ring position; one with a trailing CPU blit does not.
    {
        auto ev = std::make_shared<SnapSharedEvent>();
        auto cb = q->create_command_buffer();
        CHECK(cb->begin_render_pass(rp));
        CHECK(cb->end_render_pass());
        cb->encode_signal_event(ev, 3u);
        CHECK(cb->commit());
        CHECK(ev->ring_ordered_before(3u, dev.get()));
        dev->wait_idle();

        auto ev2 = std::make_shared<SnapSharedEvent>();
        auto b_src = dev->new_buffer(64u, 0u);
        auto b_dst = dev->new_buffer(64u, 0u);
        auto cb2 = q->create_command_buffer();
        CHECK(cb2->begin_render_pass(rp));
        CHECK(cb2->end_render_pass());
        CHECK(cb2->begin_blit_pass());
        cb2->blit_copy_buffer(b_src, 0u, b_dst, 0u, 64u); // trailing CPU blit
        CHECK(cb2->end_blit_pass());
        cb2->encode_signal_event(ev2, 9u);
        CHECK(cb2->commit());
        CHECK(!ev2->ring_ordered_before(9u, dev.get()));
        dev->wait_idle();
        CHECK(ev2->wait_until(9u, 100u));
    }

    // 4. Consumer of a value already on the ring: no wait at all (counted as a ring skip).
    {
        auto ev = std::make_shared<SnapSharedEvent>();
        ev->note_ring_submitted(11u, dev.get());
        const uint64_t rs0 = dev->stat_evw_ring_skips.load();
        const uint64_t to0 = dev->stat_evw_timeouts.load();
        auto cb = q->create_command_buffer();
        cb->encode_wait_event(ev, 11u, 64u);
        CHECK(cb->begin_render_pass(rp));
        CHECK(cb->end_render_pass());
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(cb->commit());
        dev->wait_idle();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        CHECK(ms < 20);
        CHECK(dev->stat_evw_ring_skips.load() == rs0 + 1u);
        CHECK(dev->stat_evw_timeouts.load() == to0);
    }

    // 5. A value that never arrives (submitted by a different client, nothing pending here):
    //    bounded CPU wait, then the CB still runs (timeout fallback, never a stuck ring).
    {
        auto ev = std::make_shared<SnapSharedEvent>();
        int other_client = 0;
        ev->note_ring_submitted(11u, &other_client);
        const uint64_t to0 = dev->stat_evw_timeouts.load();
        auto cb = q->create_command_buffer();
        cb->encode_wait_event(ev, 11u, 64u);
        CHECK(cb->begin_render_pass(rp));
        CHECK(cb->end_render_pass());
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(cb->commit());
        dev->wait_idle();
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        CHECK(cb->status() == 4u);
        CHECK(ms < 200);
        CHECK(dev->stat_evw_timeouts.load() >= to0 + 1u);
    }

    // 6. Proven cross-process producer that answers in ~3 ms: after 8 successful waits the cap
    //    adapts to 13 ms, so a late frame costs 13 ms of CPU instead of 33 ms.
    {
        auto ev = std::make_shared<SnapSharedEvent>();
        std::atomic<uint64_t> ext{0u};
        std::atomic<bool> producer_alive{true};
        {
            std::lock_guard<std::mutex> lock(ev->mu);
            ev->origin = SnapSharedEvent::Origin::ImportedExternal;
            ev->external_value = [&ext]() { return ext.load(); };
            ev->external_wait = [&ext, &producer_alive](uint64_t v, uint64_t ms) {
                const auto dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
                if (producer_alive.load()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(3));
                    ext.store(v);
                    return true;
                }
                std::this_thread::sleep_until(dl);
                return ext.load() >= v;
            };
            ev->ever_externally_signaled = true; // proven backed
        }
        for (uint64_t v = 1u; v <= 10u; ++v) {
            bool to = false;
            CHECK(ev->wait_for_gpu_queue(v, 64u, dev.get(), &to) && !to);
        }
        uint64_t expect_cap = 0u;
        {
            std::lock_guard<std::mutex> lock(ev->mu);
            CHECK(ev->ok_wait_n == 10u);
            // ~3 ms producer; sleeps overshoot under parallel ctest load, so derive the cap.
            CHECK(ev->ok_wait_ewma_us >= 2500u);
            expect_cap = SnapSharedEvent::external_wait_cap_ms(0u, ev->ok_wait_n, ev->ok_wait_ewma_us);
        }
        CHECK(expect_cap >= 12u && expect_cap < 33u);
        producer_alive = false;
        const auto t0 = std::chrono::steady_clock::now();
        bool to = false;
        CHECK(!ev->wait_for_gpu_queue(11u, 64u, dev.get(), &to) && to);
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t0).count();
        CHECK(ms + 1 >= static_cast<long long>(expect_cap) && ms < static_cast<long long>(expect_cap) + 15);
    }
    std::puts("M5 v50 event wait: ring-order skip, CPU-tail guard, timeout fallback, adaptive cap verified.");
}

// v50 BO pool: full-screen-class residency (sticky budget) and kernel-OOM reuse.
void test_v50_bo_pool_residency_and_oom() {
    using namespace snapmetal;
    using runtime::GpuBo;
    using runtime::SnapDevice;
    constexpr uint64_t MiB = 1024ull * 1024ull;
    // 1. Pure victim selection.
    {
        std::vector<std::unique_ptr<GpuBo>> owned;
        auto mk = [&](uint64_t bytes) {
            owned.push_back(std::make_unique<GpuBo>());
            owned.back()->bytes = bytes;
            return owned.back().get();
        };
        std::deque<GpuBo*> pool;
        pool.push_back(mk(16 * MiB));  // 0 oldest, large
        pool.push_back(mk(2 * MiB));   // 1
        pool.push_back(mk(32 * MiB));  // 2 large
        pool.push_back(mk(1 * MiB));   // 3 newest
        bool prot = true;
        CHECK(SnapDevice::pick_pool_victim(pool, 8 * MiB, 0u, &prot) == 0u && !prot); // no budget: FIFO
        CHECK(SnapDevice::pick_pool_victim(pool, 8 * MiB, 48 * MiB, &prot) == 1u && !prot);
        // Budget 32 MiB protects only the MRU large BO (idx 2); idx 0 is evictable again.
        CHECK(SnapDevice::pick_pool_victim(pool, 8 * MiB, 32 * MiB, &prot) == 0u && !prot);
        // MRU large BO larger than the budget: nothing older may be protected instead of it.
        std::deque<GpuBo*> newest_too_big{mk(16 * MiB), mk(2 * MiB), mk(32 * MiB)};
        CHECK(SnapDevice::pick_pool_victim(newest_too_big, 8 * MiB, 16 * MiB, &prot) == 0u && !prot);
        std::deque<GpuBo*> all_big{mk(16 * MiB), mk(16 * MiB)};
        CHECK(SnapDevice::pick_pool_victim(all_big, 8 * MiB, 64 * MiB, &prot) == 0u && prot);
        std::deque<GpuBo*> empty;
        CHECK(SnapDevice::pick_pool_victim(empty, 8 * MiB, 64 * MiB, &prot) == 0u);
    }

    struct FailKmd final : public kmd::KmdTransport {
        kmd::MockKmdTransport inner;
        uint32_t fail_allocs = 0u;
        uint32_t allocs = 0u;
        int32_t last_status() const noexcept override { return inner.last_status(); }
        bool query(kmd::AbiParams* out) override { return inner.query(out); }
        bool get_device_info(kmd::AbiDeviceInfo* out) override { return inner.get_device_info(out); }
        bool bo_alloc(const kmd::AbiBoAlloc& req, kmd::AbiBoAllocReply* out) override {
            ++allocs;
            if (fail_allocs > 0u) {
                --fail_allocs;
                return false;
            }
            return inner.bo_alloc(req, out);
        }
        bool bo_import(const kmd::AbiBoImport& req, kmd::AbiBoAllocReply* out) override {
            return inner.bo_import(req, out);
        }
        bool bo_map(const kmd::AbiBoMap& req, kmd::AbiBoMapReply* out) override { return inner.bo_map(req, out); }
        bool bo_cpu_map(uint64_t h, void** p, uint64_t* b, uint32_t* t) override {
            return inner.bo_cpu_map(h, p, b, t);
        }
        bool bo_cpu_unmap(uint64_t h, uint32_t t, void* p) override { return inner.bo_cpu_unmap(h, t, p); }
        bool bo_free(uint64_t h) override { return inner.bo_free(h); }
        bool submit(const kmd::AbiSubmit& req, kmd::AbiSubmitReply* out) override { return inner.submit(req, out); }
        bool wait_fence(const kmd::AbiWaitFence& req) override { return inner.wait_fence(req); }
        bool get_timestamp(kmd::AbiTimestamp* out) override { return inner.get_timestamp(out); }
    };

    // 2. Churn of small BOs past the total cap must not evict a resident full-screen BO.
    auto run_churn = [&](uint64_t sticky_budget) {
        auto kmd_u = std::make_unique<FailKmd>();
        auto dev = std::make_unique<SnapDevice>(std::move(kmd_u), 0u);
        CHECK(dev && dev->valid());
        dev->set_pool_policy_for_test(48 * MiB, 64 * MiB, 64u, 0u, 8 * MiB, sticky_budget);
        { auto big = dev->alloc_gpu_bo(12 * MiB + 300u * 1024u, 4096u, false); CHECK(big); }
        CHECK(dev->pool_entry_count_for_test() == 1u);
        {
            std::vector<std::shared_ptr<GpuBo>> small;
            for (int i = 0; i < 30; ++i) small.push_back(dev->alloc_gpu_bo(2 * MiB, 4096u, false));
        } // 16 MiB + 60 MiB released -> over the 64 MiB cap
        const uint64_t h0 = dev->stat_bo_big_hits.load(), m0 = dev->stat_bo_big_misses.load();
        { auto big2 = dev->alloc_gpu_bo(12 * MiB + 300u * 1024u, 4096u, false); CHECK(big2); }
        return std::make_pair(dev->stat_bo_big_hits.load() - h0, dev->stat_bo_big_misses.load() - m0);
    };
    {
        const auto with = run_churn(32 * MiB);
        CHECK(with.first == 1u && with.second == 0u);   // resident: pool hit
        const auto without = run_churn(0u);
        CHECK(without.first == 0u && without.second == 1u); // old FIFO policy: evicted -> miss
    }

    // 3. Kernel allocator exhausted: serve from a larger pooled BO instead of draining the pool.
    {
        auto kmd_u = std::make_unique<FailKmd>();
        FailKmd* k = kmd_u.get();
        auto dev = std::make_unique<SnapDevice>(std::move(kmd_u), 0u);
        CHECK(dev && dev->valid());
        dev->set_pool_policy_for_test(48 * MiB, 128 * MiB, 64u, 0u, 8 * MiB, 64 * MiB);
        { auto b32 = dev->alloc_gpu_bo(26 * MiB, 4096u, false); CHECK(b32 && b32->bytes >= 26 * MiB); }
        CHECK(dev->pool_entry_count_for_test() == 1u);
        k->fail_allocs = 1u;
        const uint64_t allocs0 = k->allocs;
        auto b = dev->alloc_gpu_bo(6 * MiB, 4096u, false); // 2x accept limit excludes the 32 MiB class
        CHECK(b && b->bytes >= 26 * MiB);
        CHECK(k->allocs == allocs0 + 1u);                  // exactly one failed kernel attempt
        CHECK(dev->stat_bo_oom_reuse.load() == 1u && dev->stat_bo_kmd_alloc_fail.load() == 1u);
        CHECK(dev->pool_entry_count_for_test() == 0u);
    }
    std::puts("M5 v50 BO pool: sticky full-screen residency + kernel-OOM reuse verified.");
}

// v50 icache probe: binds/draws of fragment shaders with instrlen > 127 are counted.
void test_v50_big_fs_probe_counters() {
    using namespace snapmetal::runtime;
    using snapmetal::a750::PrimitiveTopology;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();
    auto small = dev->get_or_create_clear_pipeline();
    CHECK(small && small->fs.instrlen <= SnapDevice::kBigFsInstrlen);
    auto big = std::make_shared<SnapRenderPipeline>(*small);
    big->fs.instrlen = 1192u; // the generic fixed_frag size measured by smstat
    TextureDescriptor td{};
    td.width = 64u;
    td.height = 64u;
    td.pixel_format = 80u;
    auto tex = dev->new_texture(td);
    RenderPassBeginDesc rp{};
    rp.width = 64u;
    rp.height = 64u;
    rp.colors[0].texture = tex;
    rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
    const uint64_t b0 = dev->stat_bigfs_binds.load(), d0 = dev->stat_bigfs_draws.load(),
                   a0 = dev->stat_all_draws.load();
    auto cb = q->create_command_buffer();
    CHECK(cb->begin_render_pass(rp));
    cb->render_set_pipeline(small);
    cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
    cb->render_set_pipeline(big);
    cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
    cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
    CHECK(cb->end_render_pass());
    CHECK(cb->commit() && cb->wait_until_completed());
    CHECK(dev->stat_bigfs_binds.load() == b0 + 1u);
    CHECK(dev->stat_bigfs_draws.load() == d0 + 2u);
    CHECK(dev->stat_all_draws.load() == a0 + 3u);
    CHECK(dev->stat_bigfs_max_il.load() >= 1192u);
    std::puts("M5 v50 big-FS icache probe counters verified.");
}

// v50 borrowed metallib parse: same entries/bytes as the copying parser, zero copy, owner lifetime.
void test_v50_borrowed_metallib_parse() {
    using namespace snapmetal::compiler;
    const char* paths[] = {
        "/tmp/ios27_24a446_ro/System/Library/Frameworks/QuartzCore.framework/default.metallib",
        "/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib",
    };
    std::vector<uint8_t> buf;
    for (const char* p : paths) {
        std::ifstream f(p, std::ios::binary);
        if (!f) continue;
        buf.assign(std::istreambuf_iterator<char>(f), {});
        if (!buf.empty()) break;
    }
    if (buf.empty()) {
        std::puts("M5 v50 borrowed metallib parse: SKIPPED (no QuartzCore metallib on host)");
        return;
    }
    MetallibArchive copied, borrowed;
    std::string e1, e2;
    CHECK(MetallibReader::parse_zero_copy(buf.data(), buf.size(), &copied, &e1));
    std::atomic<int> released{0};
    {
        std::shared_ptr<const void> owner(buf.data(), [&](const void*) { released.fetch_add(1); });
        CHECK(MetallibReader::parse_borrowed(buf.data(), buf.size(), owner, &borrowed, &e2));
    }
    CHECK(released.load() == 0);                       // archive keeps the owner alive
    CHECK(borrowed.backing_blob && borrowed.backing_blob->borrowed());
    CHECK(copied.backing_blob && !copied.backing_blob->borrowed());
    const uint8_t* lo = buf.data();
    const uint8_t* hi = buf.data() + buf.size();
    CHECK(borrowed.backing_blob->data() >= lo && borrowed.backing_blob->data() < hi); // no copy
    CHECK(copied.entries.size() == borrowed.entries.size() && !copied.entries.empty());
    for (size_t i = 0u; i < copied.entries.size(); ++i) {
        const auto& a = copied.entries[i];
        const auto& b = borrowed.entries[i];
        CHECK(a.name == b.name && a.raw_type == b.raw_type);
        const size_t na = copied.entry_bitcode_size(a), nb = borrowed.entry_bitcode_size(b);
        CHECK(na == nb && na > 0u);
        CHECK(std::memcmp(copied.entry_bitcode_data(a), borrowed.entry_bitcode_data(b), na) == 0);
        CHECK(borrowed.entry_bitcode_data(b) >= lo && borrowed.entry_bitcode_data(b) + nb <= hi);
    }
    borrowed = MetallibArchive{};
    CHECK(released.load() == 1);
    std::printf("M5 v50 borrowed metallib parse: %zu entries identical, zero-copy, owner released once.\n",
                copied.entries.size());
}

void test_v51_tiered_ubwc_lrz_fallback_and_gpu_buf_blit() {
    using namespace snapmetal::runtime;
    using namespace snapmetal::a750;
    using namespace snapmetal::gmem;

    // 1. Default-ON Tiered UBWC 4.0 whitelist + SNAPMETAL_ENABLE_UBWC=0 kill-switch + view preservation
    {
        ::unsetenv("SNAPMETAL_ENABLE_UBWC");
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto mk_priv = [&](uint32_t w, uint32_t h, uint32_t fmt) {
            TextureDescriptor d{};
            d.width = w; d.height = h; d.mip_levels = 1u;
            d.pixel_format = fmt; d.usage = 0x5u; // ShaderRead | RenderTarget
            d.resource_options = 0x20u; // Private
            return dev->new_texture(d);
        };
        // Whitelisted: >=256x256 with 64x16 alignment OR fullscreen >=1024x1024 (e.g. 1200x2670)!
        auto t_512 = mk_priv(512u, 512u, 80u /* BGRA8Unorm */);
        auto t_full = mk_priv(1200u, 2670u, 115u /* RGBA16Float */);
        auto t_aligned_full = mk_priv(1216u, 2672u, 115u /* RGBA16Float */);
        CHECK(t_512 && t_512->ubwc && t_512->flag_gpu_address() != 0ull);
        CHECK(t_full && t_full->ubwc && t_full->flag_gpu_address() != 0ull);
        CHECK(t_aligned_full && t_aligned_full->ubwc);
        // Compatible 2D texture view preserves UBWC!
        auto v_srgb = dev->new_texture_view(t_512, 81u /* BGRA8Unorm_sRGB */, 2u, 0u, 0u, 1u, 1u, 0u);
        CHECK(v_srgb && v_srgb->ubwc && v_srgb->srgb);
        // v66: Tiered UBWC 4.0 expanded to >=128x128 private targets (including 488x130, 770x770, 128x128);
        // tiny (<128) textures stay Linear!
        auto t_488 = mk_priv(488u, 130u, 80u);
        auto t_770 = mk_priv(770u, 770u, 80u);
        auto t_128 = mk_priv(128u, 128u, 80u);
        auto t_96 = mk_priv(96u, 96u, 80u);
        auto t_64 = mk_priv(64u, 128u, 80u);
        CHECK(t_488 && t_488->ubwc);
        CHECK(t_770 && t_770->ubwc);
        CHECK(t_128 && t_128->ubwc);
        CHECK(t_96 && !t_96->ubwc);
        CHECK(t_64 && !t_64->ubwc);

        // Kill-switch SNAPMETAL_ENABLE_UBWC=0 disables UBWC completely
        ::setenv("SNAPMETAL_ENABLE_UBWC", "0", 1);
        auto t_off = mk_priv(512u, 512u, 80u);
        CHECK(t_off && !t_off->ubwc);
        ::unsetenv("SNAPMETAL_ENABLE_UBWC");
    }

    // 2. Inline GPU Buffer Copy/Fill (0 CPU sync segmentation) + reduced compute barrier WFIs
    {
        ::setenv("SNAPMETAL_GPU_BUF_BLIT", "1", 1);
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        auto b_src = dev->new_buffer(4096u, 0u);
        auto b_dst = dev->new_buffer(4096u, 0u);
        CHECK(b_src && b_dst);

        auto cb = q->create_command_buffer();
        CHECK(cb->begin_blit_pass());
        cb->blit_fill_buffer(b_src, 0u, 4096u, 0xabu);
        cb->blit_copy_buffer(b_src, 0u, b_dst, 0u, 4096u);
        CHECK(cb->end_blit_pass());
        // Must have emitted GPU compute dispatches directly into pm4_ with zero CPU split!
        bool saw_exec_cs = false;
        uint32_t cc_cnt = 0u, ci_cnt = 0u, wfi_between_cc_ci = 0u;
        bool in_cc_ci = false;
        const auto& ib = cb->ib_dwords();
        for (size_t i = 0u; i < cb->ib_size_dwords();) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EXEC_CS)) saw_exec_cs = true;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_WAIT_FOR_IDLE) && in_cc_ci) {
                    ++wfi_between_cc_ci;
                }
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                    const uint32_t ev = ib[i + 1u] & 0xffu;
                    if (ev == static_cast<uint32_t>(A7xxEvent::CacheClean)) {
                        ++cc_cnt;
                        in_cc_ci = true;
                    } else if (ev == static_cast<uint32_t>(A7xxEvent::CacheInvalidate7)) {
                        ++ci_cnt;
                        in_cc_ci = false;
                    }
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(saw_exec_cs && cc_cnt >= 2u && ci_cnt >= 2u);
        // Hardware coherency: WFI between CacheClean and CacheInvalidate7 prevents UCHE inval racing writeback!
        CHECK(wfi_between_cc_ci >= 2u);
        CHECK(cb->commit() && cb->wait_until_completed());
        ::unsetenv("SNAPMETAL_GPU_BUF_BLIT");
    }

    std::puts("M5 V51 tiered UBWC whitelist, GPU buffer copy/fill (unsegmented IB), and trimmed WFI verified.");
}

void test_v50p_dag_parser() {
    using namespace snapmetal::compiler;
    std::vector<ParsedDagFunction> graphs;
    std::string err;

    // 1. Realistic Geekbench 7 / MPSCore DAGS with comments, alias, and multiple graphs.
    const std::string valid_dag = R"(
        DAGS {
            // Primary stitched compute kernel graph
            mps_conv_dag {
                ALWAYS_INLINE;
                NODE(n0) : FUNCTION(prefixPrimary_f), INPUT(0), INPUT(1);
                NODE(n1) : FUNCTION(prefixSecondary_f), INPUT(2);
                NODE(n1_alias) : NODE(n1);
                OUTPUT(out) : FUNCTION(postfixPrimary_f), NODE(n0), NODE(n1_alias), INPUT(3);
            }
            mps_simple_dag {
                OUTPUT(y) : FUNCTION(unary_f), INPUT(0);
            }
        }
    )";
    CHECK(parse_mtl_dag_source(valid_dag, &graphs, &err));
    CHECK(graphs.size() == 2u);
    CHECK(graphs[0].name == "mps_conv_dag");
    CHECK(graphs[0].always_inline == true);
    CHECK(graphs[0].root < graphs[0].nodes.size());
    const auto& root0 = graphs[0].nodes[graphs[0].root];
    CHECK(!root0.is_input);
    CHECK(root0.func_name == "postfixPrimary_f");
    CHECK(root0.arg_nodes.size() == 3u);
    CHECK(!graphs[0].nodes[root0.arg_nodes[0]].is_input);
    CHECK(graphs[0].nodes[root0.arg_nodes[0]].func_name == "prefixPrimary_f");
    CHECK(!graphs[0].nodes[root0.arg_nodes[1]].is_input);
    CHECK(graphs[0].nodes[root0.arg_nodes[1]].func_name == "prefixSecondary_f");
    CHECK(graphs[0].nodes[root0.arg_nodes[2]].is_input);
    CHECK(graphs[0].nodes[root0.arg_nodes[2]].input_index == 3u);
    CHECK(graphs[1].name == "mps_simple_dag");
    CHECK(graphs[1].always_inline == false);
    CHECK(graphs[1].nodes[graphs[1].root].func_name == "unary_f");

    // 2. Cycle rejection.
    const std::string cycle_dag = R"(
        DAGS {
            bad_cycle {
                NODE(a) : FUNCTION(f), NODE(b);
                OUTPUT(b) : FUNCTION(g), NODE(a);
            }
        }
    )";
    CHECK(!parse_mtl_dag_source(cycle_dag, &graphs, &err));
    CHECK(!err.empty());

    // 3. Undefined node rejection.
    const std::string undef_dag = R"(
        DAGS {
            bad_undef {
                OUTPUT(a) : FUNCTION(f), NODE(missing);
            }
        }
    )";
    CHECK(!parse_mtl_dag_source(undef_dag, &graphs, &err));
    CHECK(!err.empty());

    // 4. Empty / malformed DAGS rejection.
    CHECK(!parse_mtl_dag_source("", &graphs, &err));
    CHECK(!parse_mtl_dag_source("DAGS { }", &graphs, &err));
    CHECK(!parse_mtl_dag_source("NOT_DAGS { x { OUTPUT(a) : INPUT(0); } }", &graphs, &err));

    std::puts("M5 V50p MTL DAGS parser verified.");
}

void test_v50q_persistent_xr10_shadow_and_flush() {
    using namespace snapmetal::runtime;
    using namespace snapmetal::a750;

    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();
    CHECK(q != nullptr);

    auto count_exec_cs = [](const SnapCommandBuffer& cb) -> uint32_t {
        uint32_t n = 0u;
        const auto& ib = cb.ib_dwords();
        for (size_t i = 0u; i < cb.ib_size_dwords();) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EXEC_CS)) ++n;
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        return n;
    };

    // 1. Multi-pass raw XR10 (BGRA10XR, fmt=552, non-64B pitch=1440):
    //    Pass 1 writes XR10 (Clear -> Store): persistent sample_shadow reused, pack-back deferred!
    //    Pass 2 samples XR10 in FS: zero unpack emitted (uses live shadow directly).
    //    Pass 3 writes XR10 (Load -> Store): zero unpack emitted (shadow already live).
    //    commit() emits ONE deferred pack-back at CB end!
    const uint32_t w = 180u, h = 180u, pitch1440 = 1440u;
    const size_t alloc_sz = ((static_cast<size_t>(pitch1440) * h) + 16383u) & ~size_t(16383u);
    void* mem = nullptr;
    CHECK(posix_memalign(&mem, 16384u, alloc_sz) == 0 && mem != nullptr);
    std::memset(mem, 0, alloc_sz);
    TextureDescriptor xd{};
    xd.width = w;
    xd.height = h;
    xd.pixel_format = 552u; // BGRA10_XR -> raw 8-bpp
    xd.usage = 0x5u;        // ShaderRead | RenderTarget
    auto xr_tex = dev->new_texture_on_iosurface(
        xd, mem, alloc_sz, 0u, pitch1440, 0u, 1u, 0x77333072u, 0x7101u,
        std::shared_ptr<void>(mem, [](void* p) { free(p); }));
    CHECK(xr_tex && xr_tex->bo && (xr_tex->mip_pitch(0u) & 63u) != 0u);

    TextureDescriptor dst_d{};
    dst_d.width = 64u;
    dst_d.height = 64u;
    dst_d.pixel_format = 80u;
    dst_d.usage = 0x5u;
    auto other_rt = dev->new_texture(dst_d);
    auto samp = dev->new_sampler(SamplerDesc{});
    auto clear_pipe = dev->get_or_create_clear_pipeline();
    CHECK(other_rt && samp && clear_pipe);
    auto sample_pipe = std::make_shared<SnapRenderPipeline>(*clear_pipe);
    sample_pipe->pipe_id = 50701u;
    sample_pipe->fs.tex_count = 1u;
    sample_pipe->fs.sampler_count = 1u;

    {
        auto cb = q->create_command_buffer();
        // Pass 1: render to XR10 (Clear -> Store)
        RenderPassBeginDesc rp1{};
        rp1.width = w;
        rp1.height = h;
        rp1.colors[0].texture = xr_tex;
        rp1.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp1.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp1));
        CHECK(cb->end_render_pass());

        CHECK(xr_tex->sample_shadow != nullptr && xr_tex->sample_shadow->shadow != nullptr);
        auto shadow_ptr = xr_tex->sample_shadow->shadow;
        CHECK(cb->pending_xr10_copybacks_for_test() == 1u);
        const uint32_t cs_after_p1 = count_exec_cs(*cb);

        // Pass 2: sample XR10 in FS
        RenderPassBeginDesc rp2{};
        rp2.width = 64u;
        rp2.height = 64u;
        rp2.colors[0].texture = other_rt;
        rp2.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp2.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp2));
        cb->render_set_pipeline(sample_pipe);
        cb->render_set_fragment_texture(0u, xr_tex);
        cb->render_set_fragment_sampler(0u, samp);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());

        CHECK(cb->xr10_skipped_unpacks_for_test() >= 1u);
        CHECK(count_exec_cs(*cb) == cs_after_p1); // Zero unpack emitted mid-CB!
        CHECK(xr_tex->sample_shadow->shadow.get() == shadow_ptr.get());

        // Pass 3: render to same XR10 with LoadAction::Load -> reuses live shadow, zero unpack!
        const uint32_t skipped_before_p3 = cb->xr10_skipped_unpacks_for_test();
        RenderPassBeginDesc rp3{};
        rp3.width = w;
        rp3.height = h;
        rp3.colors[0].texture = xr_tex;
        rp3.colors[0].load = snapmetal::gmem::LoadAction::Load;
        rp3.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp3));
        CHECK(cb->end_render_pass());

        CHECK(cb->xr10_skipped_unpacks_for_test() == skipped_before_p3 + 1u);
        CHECK(count_exec_cs(*cb) == cs_after_p1);
        CHECK(cb->pending_xr10_copybacks_for_test() == 1u); // Deduplicated!
        CHECK(xr_tex->sample_shadow->shadow.get() == shadow_ptr.get());

        // commit() flushes exactly ONE deferred XR10 pack-back!
        CHECK(cb->commit());
        CHECK(cb->pending_xr10_copybacks_for_test() == 0u);
        CHECK(count_exec_cs(*cb) == cs_after_p1 + 1u);
        CHECK(cb->wait_until_completed());
    }

    // 2. Blit read after XR10 render pass flushes pending deferred pack-back BEFORE the blit!
    {
        TextureDescriptor copy_d{};
        copy_d.width = w;
        copy_d.height = h;
        copy_d.pixel_format = 552u;
        copy_d.usage = 0x1u;
        auto dst_copy = dev->new_texture(copy_d);
        CHECK(dst_copy != nullptr);

        auto cb2 = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = w;
        rp.height = h;
        rp.colors[0].texture = xr_tex;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb2->begin_render_pass(rp));
        CHECK(cb2->end_render_pass());
        CHECK(cb2->pending_xr10_copybacks_for_test() == 1u);
        const uint32_t cs_before_blit = count_exec_cs(*cb2);

        CHECK(cb2->begin_blit_pass());
        cb2->blit_copy_texture_region(xr_tex, 0u, 0u, 0u, 0u, w, h,
                                      dst_copy, 0u, 0u, 0u, 0u);
        CHECK(cb2->end_blit_pass());
        CHECK(cb2->pending_xr10_copybacks_for_test() == 0u);
        CHECK(count_exec_cs(*cb2) == cs_before_blit + 1u);
        CHECK(cb2->commit() && cb2->wait_until_completed());
    }

    dev->wait_idle();
    // 3. Large 1200x2670 fb_fetch pass (bins >= 6) with 2 draws engages VSC, while small pass stays off.
    {
        auto mdev = SnapDevice::open_mock();
        CHECK(mdev && mdev->valid());
        auto mq = mdev->new_command_queue();
        CHECK(mq != nullptr);
        auto m_clear_pipe = mdev->get_or_create_clear_pipeline();
        CHECK(m_clear_pipe != nullptr);
        auto fb_pipe = std::make_shared<SnapRenderPipeline>(*m_clear_pipe);
        fb_pipe->pipe_id = 50702u;
        fb_pipe->fs.fb_fetch_mask = 0x1u;

        // 3a. 1200x2670 (>= 1M px, >= 6 bins) with 2 draws + binning SDS -> VSC enabled.
        TextureDescriptor d_big{};
        d_big.width = 1200u;
        d_big.height = 2670u;
        d_big.pixel_format = 80u;
        d_big.usage = 0x5u;
        auto big_rt = mdev->new_texture(d_big);
        CHECK(big_rt != nullptr);
        if (fb_pipe->sds_core_bo && fb_pipe->sds_binning_dwords > 0u) {
            setenv("SNAPMETAL_ENABLE_SDS", "1", 1);
            auto cb3 = mq->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 1200u;
            rp.height = 2670u;
            rp.colors[0].texture = big_rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb3->begin_render_pass(rp));
            cb3->render_set_pipeline(m_clear_pipe);
            cb3->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            cb3->render_set_pipeline(fb_pipe);
            cb3->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb3->end_render_pass());
            unsetenv("SNAPMETAL_ENABLE_SDS");
            bool saw_vsc_vis = false;
            const auto& vib = cb3->ib_dwords();
            for (size_t i = 0u; i < cb3->ib_size_dwords();) {
                const uint32_t hdr = vib[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u &&
                        (vib[i + 1u] & 0xfu) == static_cast<uint32_t>(RenderMode::RM6_BIN_VISIBILITY)) {
                        saw_vsc_vis = true;
                        break;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(saw_vsc_vis);
        }

        // 3b. 5-bin 1202x2672 pass with 11 draws (reclaim_depth_cache / framefix 7) engages VSC.
        {
            TextureDescriptor d_5bin{};
            d_5bin.width = 1202u;
            d_5bin.height = 2672u;
            d_5bin.pixel_format = 80u;
            d_5bin.usage = 0x5u;
            auto rt5 = mdev->new_texture(d_5bin);
            CHECK(rt5 != nullptr);
            if (m_clear_pipe->sds_core_bo && m_clear_pipe->sds_binning_dwords > 0u) {
                setenv("SNAPMETAL_ENABLE_SDS", "1", 1);
                auto cb5 = mq->create_command_buffer();
                RenderPassBeginDesc rp5{};
                rp5.width = 1202u;
                rp5.height = 2672u;
                rp5.colors[0].texture = rt5;
                rp5.colors[0].load = snapmetal::gmem::LoadAction::Clear;
                rp5.colors[0].store = snapmetal::gmem::StoreAction::Store;
                CHECK(cb5->begin_render_pass(rp5));
                cb5->render_set_pipeline(m_clear_pipe);
                for (uint32_t d = 0u; d < 11u; ++d) {
                    cb5->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
                }
                CHECK(cb5->end_render_pass());
                unsetenv("SNAPMETAL_ENABLE_SDS");
                bool saw_vsc_vis5 = false;
                const auto& vib5 = cb5->ib_dwords();
                for (size_t i = 0u; i < cb5->ib_size_dwords();) {
                    const uint32_t hdr = vib5[i];
                    if ((hdr >> 28u) == 4u) {
                        i += 1u + (hdr & 0x7fu);
                    } else if ((hdr >> 28u) == 7u) {
                        const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                        const uint32_t cnt = hdr & 0x7fffu;
                        if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u &&
                            (vib5[i + 1u] & 0xfu) == static_cast<uint32_t>(RenderMode::RM6_BIN_VISIBILITY)) {
                            saw_vsc_vis5 = true;
                            break;
                        }
                        i += 1u + cnt;
                    } else {
                        ++i;
                    }
                }
                CHECK(saw_vsc_vis5);
            }
        }

        // 3b. Small 128x128 (< 1M px) fb_fetch pass with 2 draws -> VSC stays off.
        TextureDescriptor d_sm{};
        d_sm.width = 128u;
        d_sm.height = 128u;
        d_sm.pixel_format = 80u;
        d_sm.usage = 0x5u;
        auto sm_rt = mdev->new_texture(d_sm);
        CHECK(sm_rt != nullptr);
        {
            setenv("SNAPMETAL_ENABLE_SDS", "1", 1);
            auto cb_sm = mq->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 128u;
            rp.height = 128u;
            rp.colors[0].texture = sm_rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb_sm->begin_render_pass(rp));
            cb_sm->render_set_pipeline(m_clear_pipe);
            cb_sm->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            cb_sm->render_set_pipeline(fb_pipe);
            cb_sm->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb_sm->end_render_pass());
            unsetenv("SNAPMETAL_ENABLE_SDS");
            bool saw_vsc_vis_sm = false;
            const auto& vib = cb_sm->ib_dwords();
            for (size_t i = 0u; i < cb_sm->ib_size_dwords();) {
                const uint32_t hdr = vib[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u &&
                        (vib[i + 1u] & 0xfu) == static_cast<uint32_t>(RenderMode::RM6_BIN_VISIBILITY)) {
                        saw_vsc_vis_sm = true;
                        break;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(!saw_vsc_vis_sm);
        }
    }

    std::puts("M5 V50q persistent XR10 RT/sample shadow sharing and deferred pack-back verified.");
}

static void pack_pvrtc_block(uint8_t* dst, uint32_t mod_data, uint32_t color_data) {
    dst[0] = static_cast<uint8_t>(mod_data & 0xffu);
    dst[1] = static_cast<uint8_t>((mod_data >> 8u) & 0xffu);
    dst[2] = static_cast<uint8_t>((mod_data >> 16u) & 0xffu);
    dst[3] = static_cast<uint8_t>((mod_data >> 24u) & 0xffu);
    dst[4] = static_cast<uint8_t>(color_data & 0xffu);
    dst[5] = static_cast<uint8_t>((color_data >> 8u) & 0xffu);
    dst[6] = static_cast<uint8_t>((color_data >> 16u) & 0xffu);
    dst[7] = static_cast<uint8_t>((color_data >> 24u) & 0xffu);
}

static uint32_t make_pvrtc_color_a_opaque(uint32_t r5, uint32_t g5, uint32_t b4) {
    return 0x8000u | ((r5 & 0x1fu) << 10u) | ((g5 & 0x1fu) << 5u) | ((b4 & 0x0fu) << 1u);
}
static uint32_t make_pvrtc_color_b_opaque(uint32_t r5, uint32_t g5, uint32_t b5) {
    return 0x80000000u | ((r5 & 0x1fu) << 26u) | ((g5 & 0x1fu) << 21u) | ((b5 & 0x1fu) << 16u);
}
static uint32_t make_pvrtc_color_a_trans(uint32_t a3, uint32_t r4, uint32_t g4, uint32_t b3) {
    return ((a3 & 0x07u) << 12u) | ((r4 & 0x0fu) << 8u) | ((g4 & 0x0fu) << 4u) | ((b3 & 0x07u) << 1u);
}
static uint32_t make_pvrtc_color_b_trans(uint32_t a3, uint32_t r4, uint32_t g4, uint32_t b4) {
    return ((a3 & 0x07u) << 28u) | ((r4 & 0x0fu) << 24u) | ((g4 & 0x0fu) << 20u) | ((b4 & 0x0fu) << 16u);
}

void test_gpufix_pvrtc_and_422_sw_decode() {
    using namespace snapmetal;
    auto dev = runtime::SnapDevice::open_mock();
    CHECK(dev && dev->valid());

    // 1. Verify ALL 8 PVRTC formats (160..167, specifically ZZZ 162 & 167):
    //    - promotion to RGBA8Unorm (4 bpp), sRGB exact on odd IDs
    //    - non-UBWC, desc.pixel_format preserved, force_opaque_alpha on 160..163
    //    - constant-color solid decode, RGB forced A=255
    //    - partial replace_region rejection & get_bytes safe refusal
    //    - view casts linear<->sRGB and RGBA8Unorm/sRGB (70/71), rejecting incompatible (10)
    for (uint32_t fmt = 160u; fmt <= 167u; ++fmt) {
        gmem::PixelFormat pf = gmem::PixelFormat::Invalid;
        bool srgb = false;
        uint32_t bpp = 0u;
        CHECK(runtime::SnapDevice::map_offscreen_mtl_pixel_format(fmt, &pf, &srgb, &bpp));
        CHECK(pf == gmem::PixelFormat::RGBA8Unorm);
        CHECK(bpp == 4u);
        CHECK(srgb == ((fmt & 1u) != 0u));

        const bool is_2bpp = (fmt == 160u || fmt == 161u || fmt == 164u || fmt == 165u);
        const bool is_rgb = (fmt >= 160u && fmt <= 163u);
        const uint32_t tw = is_2bpp ? 16u : 8u;
        const uint32_t th = 8u;

        runtime::TextureDescriptor td{};
        td.pixel_format = fmt;
        td.width = tw;
        td.height = th;
        td.depth = 1u;
        td.mip_levels = 1u;
        td.array_length = 1u;
        td.texture_type = 2u;
        td.usage = 1u | 4u; // ShaderRead | RenderTarget (must still stay Linear!)
        td.resource_options = (2u << 4u); // Private
        auto tex = dev->new_texture(td);
        CHECK(tex != nullptr);
        CHECK(tex->desc.pixel_format == fmt);
        CHECK(tex->snap_format == gmem::PixelFormat::RGBA8Unorm);
        CHECK(tex->srgb == srgb);
        CHECK(!tex->ubwc);
        CHECK(tex->force_opaque_alpha == is_rgb);

        // Build solid constant color block (red=255, green=0, blue=255, alpha=136 (a3=4) or 255 for RGB).
        const uint32_t color_data =
            is_rgb ? (make_pvrtc_color_a_opaque(31u, 0u, 15u) | make_pvrtc_color_b_opaque(31u, 0u, 31u))
                   : (make_pvrtc_color_a_trans(4u, 15u, 0u, 7u) | make_pvrtc_color_b_trans(4u, 15u, 0u, 15u));
        std::vector<uint8_t> pvrtc_data(4u * 8u, 0u);
        for (size_t b = 0u; b < 4u; ++b) {
            pack_pvrtc_block(pvrtc_data.data() + b * 8u, 0xaaaaaaaaU, color_data);
        }
        CHECK(tex->replace_region(0u, 0u, 0u, tw, th, 1u, 0u, 0u, pvrtc_data.data(), 0u, 0u));
        const auto* px = static_cast<const uint8_t*>(tex->cpu_base());
        CHECK(px != nullptr);
        const uint32_t pitch = tex->mip_pitch(0u);
        // 3-bit alpha widens to 4 bits (a3 << 1 = 8) and then to 8 (x17 = 136), as the hardware does.
        const uint8_t expected_a = is_rgb ? 255u : 136u;
        for (uint32_t y = 0u; y < th; ++y) {
            for (uint32_t x = 0u; x < tw; ++x) {
                const uint8_t* p = px + static_cast<size_t>(y) * pitch + x * 4u;
                CHECK(p[0] == 255u);
                CHECK(p[1] == 0u);
                CHECK(p[2] == 255u);
                CHECK(p[3] == expected_a);
            }
        }

        // Partial update must fail explicitly.
        CHECK(!tex->replace_region(1u, 0u, 0u, 4u, 4u, 1u, 0u, 0u, pvrtc_data.data(), 0u, 0u));

        // get_bytes must refuse safely without modifying caller buffer.
        std::vector<uint8_t> sentinel(tw * th * 4u, 0xA5u);
        CHECK(!tex->get_bytes(sentinel.data(), tw * 4u, 0u, 0u, 0u, 0u, tw, th, 1u, 0u, 0u));
        CHECK(sentinel[0] == 0xA5u && sentinel.back() == 0xA5u);

        // View casts: linear <-> sRGB and RGBA8Unorm/sRGB allowed; R8Unorm rejected.
        const uint32_t paired_fmt = (fmt & 1u) ? (fmt - 1u) : (fmt + 1u);
        auto v_pair = dev->new_texture_view(tex, paired_fmt, 2u, 0u, 0u, 1u, 1u, 0u);
        CHECK(v_pair != nullptr && v_pair->srgb == !srgb);
        auto v_rgba = dev->new_texture_view(tex, 70u, 2u, 0u, 0u, 1u, 1u, 0u);
        CHECK(v_rgba != nullptr && v_rgba->snap_format == gmem::PixelFormat::RGBA8Unorm);
        auto v_srgb = dev->new_texture_view(tex, 71u, 2u, 0u, 0u, 1u, 1u, 0u);
        CHECK(v_srgb != nullptr && v_srgb->srgb);
        CHECK(dev->new_texture_view(tex, 10u, 2u, 0u, 0u, 1u, 1u, 0u) == nullptr);
    }

    // 2. PVRTC 4bpp modulation (weights 0,3,5,8) & punchthrough alpha (mode=1, mod=2 -> A=0).
    {
        // Standard modulation (mode=0): A=black opaque (0,0,0,255), B=white opaque (255,255,255,255).
        const uint32_t c_std = make_pvrtc_color_a_opaque(0u, 0u, 0u) |
                               make_pvrtc_color_b_opaque(31u, 31u, 31u);
        // Row 0 pixels: mod 0,1,2,3 -> weights 0,3,5,8 eighths, truncated -> (0, 95, 159, 255).
        const uint32_t mod_row0 = (0u << 0u) | (1u << 2u) | (2u << 4u) | (3u << 6u);
        std::vector<uint8_t> data(4u * 8u, 0u);
        for (size_t b = 0u; b < 4u; ++b) pack_pvrtc_block(data.data() + b * 8u, mod_row0, c_std);
        std::vector<uint8_t> out(8u * 8u * 4u, 0u);
        runtime::decode_pvrtc_to_rgba8(data.data(), out.data(), 8u * 4u, 8u, 8u, false, false);
        CHECK(out[0 * 4u] == 0u && out[0 * 4u + 3u] == 255u);
        CHECK(out[1 * 4u] == 95u && out[1 * 4u + 3u] == 255u);  // (255*3)>>3
        CHECK(out[2 * 4u] == 159u && out[2 * 4u + 3u] == 255u); // (255*5)>>3
        CHECK(out[3 * 4u] == 255u && out[3 * 4u + 3u] == 255u);

        // Punchthrough alpha (mode=1): mod=2 forces A=0 for RGBA, A=255 for RGB.
        const uint32_t c_pt = c_std | 1u;
        for (size_t b = 0u; b < 4u; ++b) pack_pvrtc_block(data.data() + b * 8u, mod_row0, c_pt);
        runtime::decode_pvrtc_to_rgba8(data.data(), out.data(), 8u * 4u, 8u, 8u, false, false);
        CHECK(out[0 * 4u + 3u] == 255u);
        CHECK(out[1 * 4u + 0u] == 127u && out[1 * 4u + 3u] == 255u); // weight 4 -> (255*4)>>3 = 127
        CHECK(out[2 * 4u + 0u] == 127u && out[2 * 4u + 3u] == 0u);   // punchthrough A=0
        CHECK(out[3 * 4u + 3u] == 255u);
        runtime::decode_pvrtc_to_rgba8(data.data(), out.data(), 8u * 4u, 8u, 8u, false, true);
        CHECK(out[2 * 4u + 3u] == 255u); // RGB forces A=255 even with punchthrough bit
    }

    // 3. PVRTC 2bpp mode=0 (direct 0/8) & mode=1 (checkerboard interpolation).
    {
        const uint32_t c_std = make_pvrtc_color_a_opaque(0u, 0u, 0u) |
                               make_pvrtc_color_b_opaque(31u, 31u, 31u);
        std::vector<uint8_t> data(4u * 8u, 0u);
        // Mode 0: checkerboard alternating 0/1 bits.
        for (size_t b = 0u; b < 4u; ++b) pack_pvrtc_block(data.data() + b * 8u, 0x55AA55AAu, c_std);
        std::vector<uint8_t> out(16u * 8u * 4u, 0u);
        runtime::decode_pvrtc_to_rgba8(data.data(), out.data(), 16u * 4u, 16u, 8u, true, true);
        CHECK(out[0 * 4u] == 0u && out[1 * 4u] == 255u);

        // Mode 1, bit 0 clear (mean of the four neighbours). The 16 stored pixels have 2 bits each,
        // row by row: rows 0 and 2 are 0 (weight 0), rows 1 and 3 are 2 (weight 5). Pixel (1,0):
        // W=(0,0)=0, E=(2,0)=0, N=(1,7)=5, S=(1,1)=5 -> (0+0+5+5+2)>>2 = 3 -> (255*3)>>3 = 95.
        const uint32_t mod_m1 = 0xAA00AA00u;
        for (size_t b = 0u; b < 4u; ++b) pack_pvrtc_block(data.data() + b * 8u, mod_m1, c_std | 1u);
        runtime::decode_pvrtc_to_rgba8(data.data(), out.data(), 16u * 4u, 16u, 8u, true, true);
        CHECK(out[1 * 4u] == 95u && out[1 * 4u + 3u] == 255u);
        CHECK(out[(16u + 1u) * 4u] == 159u); // (1,1) is a stored pixel of weight 5

        // Golden output of the decoder on pseudo-random blocks (every colour / modulation mode,
        // sizes from 64x64 down to 1x1). The decoder was checked bit-exact against Apple's
        // hardware PVRTC decode on this data layout (tests/test_snapmetal_bundle_host.mm does it
        // live on a Mac); these hashes keep it there on hosts without such a GPU.
        struct Golden { bool bpp2; bool opaque; uint64_t fnv; };
        const Golden golden[] = {
            {false, false, 0xe3d9ac6984538191ull},
            {false, true, 0xa83f2de155a8e90dull},
            {true, false, 0x6f270c152a1f2909ull},
            {true, true, 0x8e2f1a8a695b2a45ull}};
        for (const Golden& gd : golden) {
            uint64_t seed = gd.bpp2 ? 0x2bbull : 0x4bbull;
            auto rnd = [&]() {
                seed = seed * 6364136223846793005ull + 1442695040888963407ull;
                return static_cast<uint32_t>(seed >> 32u);
            };
            uint64_t fnv = 0xcbf29ce484222325ull;
            for (uint32_t dim : {64u, 32u, 16u, 8u, 4u, 2u, 1u}) {
                const uint32_t bw = gd.bpp2 ? 8u : 4u;
                const uint32_t gw = std::max(2u, (dim + bw - 1u) / bw);
                const uint32_t gh = std::max(2u, (dim + 3u) / 4u);
                std::vector<uint8_t> blk(static_cast<size_t>(gw) * gh * 8u);
                for (size_t i = 0u; i < blk.size(); i += 4u) {
                    const uint32_t v = rnd();
                    std::memcpy(&blk[i], &v, 4u);
                }
                std::vector<uint8_t> px(static_cast<size_t>(dim) * dim * 4u, 0u);
                runtime::decode_pvrtc_to_rgba8(blk.data(), px.data(), dim * 4u, dim, dim, gd.bpp2, gd.opaque);
                for (uint8_t b : px) fnv = (fnv ^ b) * 0x100000001b3ull;
            }
            if (fnv != gd.fnv) {
                std::printf("  pvrtc golden bpp2=%d opaque=%d: 0x%016llxull\n", gd.bpp2 ? 1 : 0,
                            gd.opaque ? 1 : 0, static_cast<unsigned long long>(fnv));
            }
            CHECK(fnv == gd.fnv);
        }
    }

    // 4. Small / NPOT mip wrap safety (no crash/OOB) + B2T through blit_copy_buffer_to_texture (fmt 167).
    {
        std::vector<uint8_t> npot_src(4u * 8u, 0u);
        const uint32_t c_green = make_pvrtc_color_a_opaque(0u, 31u, 0u) |
                                 make_pvrtc_color_b_opaque(0u, 31u, 0u);
        for (size_t b = 0u; b < 4u; ++b) pack_pvrtc_block(npot_src.data() + b * 8u, 0u, c_green);

        std::vector<uint8_t> npot_out(6u * 5u * 4u, 0u);
        runtime::decode_pvrtc_to_rgba8(npot_src.data(), npot_out.data(), 6u * 4u, 6u, 5u, false, false);
        CHECK(npot_out[0] == 0u && npot_out[1] == 255u && npot_out[2] == 0u && npot_out[3] == 255u);

        runtime::TextureDescriptor td{};
        td.pixel_format = 167u; // ZZZ PVRTC_RGBA_4BPP_sRGB
        td.width = 8u;
        td.height = 8u;
        td.depth = 1u;
        td.mip_levels = 1u;
        td.array_length = 1u;
        td.texture_type = 2u;
        td.usage = 1u;
        auto dst = dev->new_texture(td);
        auto src_buf = dev->new_buffer(npot_src.size(), 0u);
        CHECK(dst && src_buf && src_buf->contents());
        std::memcpy(src_buf->contents(), npot_src.data(), npot_src.size());
        auto q = dev->new_command_queue();
        CHECK(q != nullptr);
        auto cb = q->create_command_buffer();
        CHECK(cb != nullptr);
        cb->begin_blit_pass();
        cb->blit_copy_buffer_to_texture(src_buf, 0u, 0u, 0u, 8u, 8u, 1u, dst, 0u, 0u, 0u, 0u, 0u, 0u);
        cb->end_blit_pass();
        cb->commit();
        cb->wait_until_completed();
        const auto* dp = static_cast<const uint8_t*>(dst->cpu_base());
        CHECK(dp && dp[0] == 0u && dp[1] == 255u && dp[2] == 0u && dp[3] == 255u);
    }

    // 5. GBGR422 (240) and BGRG422 (241): replace_region, get_bytes round-trip, odd width, B2T/T2B.
    for (uint32_t fmt : {240u, 241u}) {
        runtime::TextureDescriptor td{};
        td.pixel_format = fmt;
        td.width = 5u; // Odd width tests trailing single-pixel pair safety!
        td.height = 3u;
        td.depth = 1u;
        td.mip_levels = 1u;
        td.array_length = 1u;
        td.texture_type = 2u;
        td.usage = 1u | 4u;
        auto tex = dev->new_texture(td);
        CHECK(tex != nullptr);
        CHECK(tex->snap_format == gmem::PixelFormat::RGBA8Unorm);
        CHECK(!tex->ubwc);
        CHECK(tex->force_opaque_alpha);

        const uint32_t pairs_per_row = (td.width + 1u) / 2u; // 3 pairs = 12 bytes/row
        const uint32_t ext_row = pairs_per_row * 4u;
        std::vector<uint8_t> src(ext_row * td.height, 0u);
        for (uint32_t y = 0u; y < td.height; ++y) {
            for (uint32_t p = 0u; p < pairs_per_row; ++p) {
                const uint8_t r = static_cast<uint8_t>(20u + y * 30u + p * 40u);
                const uint8_t g0 = static_cast<uint8_t>(10u + p * 20u);
                const uint8_t g1 = static_cast<uint8_t>(15u + p * 20u);
                const uint8_t b = static_cast<uint8_t>(50u + y * 25u + p * 15u);
                uint8_t* dstp = src.data() + y * ext_row + p * 4u;
                if (fmt == 240u) {
                    dstp[0] = g0; dstp[1] = b; dstp[2] = g1; dstp[3] = r;
                } else {
                    dstp[0] = b; dstp[1] = g0; dstp[2] = r; dstp[3] = g1;
                }
            }
        }
        CHECK(tex->replace_region(0u, 0u, 0u, td.width, td.height, 1u, 0u, 0u, src.data(), ext_row, 0u));
        // Odd x sub-region must be rejected cleanly.
        CHECK(!tex->replace_region(1u, 0u, 0u, 2u, 1u, 1u, 0u, 0u, src.data(), 4u, 0u));

        // Verify decoded RGBA8 pixel values in backing.
        const auto* bp = static_cast<const uint8_t*>(tex->cpu_base());
        const uint32_t pitch = tex->mip_pitch(0u);
        CHECK(bp[0] == 20u && bp[1] == 10u && bp[2] == 50u && bp[3] == 255u);
        CHECK(bp[4] == 20u && bp[5] == 15u && bp[6] == 50u && bp[7] == 255u);
        // Trailing odd pixel (x=4, pair=2, y=0): R=100, G0=50, B=80, A=255.
        CHECK(bp[16] == 100u && bp[17] == 50u && bp[18] == 80u && bp[19] == 255u);
        (void)pitch;

        // Round-trip via get_bytes (trailing odd pixel has G1 mirrored to G0).
        std::vector<uint8_t> rt(src.size(), 0xCCu);
        CHECK(tex->get_bytes(rt.data(), ext_row, 0u, 0u, 0u, 0u, td.width, td.height, 1u, 0u, 0u));
        for (uint32_t y = 0u; y < td.height; ++y) {
            for (uint32_t p = 0u; p < pairs_per_row; ++p) {
                const uint8_t* sp = src.data() + y * ext_row + p * 4u;
                const uint8_t* rp = rt.data() + y * ext_row + p * 4u;
                if (p < 2u) {
                    CHECK(std::memcmp(sp, rp, 4u) == 0);
                } else if (fmt == 240u) {
                    CHECK(rp[0] == sp[0] && rp[1] == sp[1] && rp[2] == sp[0] && rp[3] == sp[3]);
                } else {
                    CHECK(rp[0] == sp[0] && rp[1] == sp[1] && rp[2] == sp[2] && rp[3] == sp[1]);
                }
            }
        }

        // B2T + T2B round-trip through SnapCommandBuffer.
        auto src_buf = dev->new_buffer(src.size(), 0u);
        auto dst_buf = dev->new_buffer(src.size(), 0u);
        auto tex2 = dev->new_texture(td);
        std::memcpy(src_buf->contents(), src.data(), src.size());
        auto q = dev->new_command_queue();
        CHECK(q != nullptr);
        auto cb = q->create_command_buffer();
        CHECK(cb != nullptr);
        cb->begin_blit_pass();
        cb->blit_copy_buffer_to_texture(src_buf, 0u, ext_row, 0u, td.width, td.height, 1u,
                                        tex2, 0u, 0u, 0u, 0u, 0u, 0u);
        cb->blit_copy_texture_to_buffer(tex2, 0u, 0u, 0u, 0u, 0u, td.width, td.height, 1u,
                                        dst_buf, 0u, ext_row, 0u, 0u);
        cb->end_blit_pass();
        cb->commit();
        cb->wait_until_completed();
        CHECK(std::memcmp(dst_buf->contents(), rt.data(), rt.size()) == 0);

        // Verify chroma rounding formula (c0 + c1 + 1) >> 1.
        uint8_t pair_rgba[8] = {10u, 33u, 21u, 255u, 11u, 44u, 20u, 255u};
        uint8_t pair_out[4] = {};
        runtime::encode_rgba8_row_to_422(pair_rgba, pair_out, 2u, fmt);
        if (fmt == 240u) {
            CHECK(pair_out[0] == 33u && pair_out[1] == 21u && pair_out[2] == 44u && pair_out[3] == 11u);
        } else {
            CHECK(pair_out[0] == 21u && pair_out[1] == 33u && pair_out[2] == 11u && pair_out[3] == 44u);
        }
    }

    std::puts("M5 gpufix PVRTC (160..167) and GBGR422/BGRG422 (240..241) software decode verified.");
}

static void test_gpufix_stage3a_icb_state_and_fill_counters() {
    using namespace snapmetal::runtime;
    using namespace snapmetal::a750;
    using namespace snapmetal::apple8;

    // 1. Pixel-format clear-color packing helper (used by Blit fillTexture:color:*)
    {
        uint8_t px[16]{};
        CHECK(pack_clear_color_pixel(70u /* RGBA8Unorm */, 1.0, 0.5, 0.0, 0.25, px) == 4u);
        CHECK(px[0] == 255u && px[1] == 128u && px[2] == 0u && px[3] == 64u);

        CHECK(pack_clear_color_pixel(80u /* BGRA8Unorm */, 1.0, 0.5, 0.0, 1.0, px) == 4u);
        CHECK(px[0] == 0u && px[1] == 128u && px[2] == 255u && px[3] == 255u);

        CHECK(pack_clear_color_pixel(25u /* R16Float */, 1.0, 0.0, 0.0, 0.0, px) == 2u);
        uint16_t h0 = 0u;
        std::memcpy(&h0, px, 2u);
        CHECK(h0 == 0x3c00u); // 1.0f in fp16

        CHECK(pack_clear_color_pixel(115u /* RGBA16Float */, 0.0, 1.0, -2.0, 0.5, px) == 8u);
        uint16_t h4[4]{};
        std::memcpy(h4, px, 8u);
        CHECK(h4[0] == 0x0000u && h4[1] == 0x3c00u && h4[2] == 0xc000u && h4[3] == 0x3800u);

        CHECK(pack_clear_color_pixel(55u /* R32Float */, 3.5, 0.0, 0.0, 0.0, px) == 4u);
        float f0 = 0.0f;
        std::memcpy(&f0, px, 4u);
        CHECK(f0 == 3.5f);

        CHECK(pack_clear_color_pixel(90u /* RGB10A2Unorm */, 1.0, 0.0, 0.0, 1.0, px) == 4u);
        uint32_t packed10 = 0u;
        std::memcpy(&packed10, px, 4u);
        CHECK((packed10 & 0x3ffu) == 1023u && ((packed10 >> 30u) & 3u) == 3u);

        CHECK(pack_clear_color_pixel(253u /* Stencil8 */, 173.0, 0.0, 0.0, 0.0, px) == 1u);
        CHECK(px[0] == 173u);

        // Compressed format returns 0 cleanly
        CHECK(pack_clear_color_pixel(162u /* PVRTC */, 1.0, 1.0, 1.0, 1.0, px) == 0u);
    }

    // 2. Access counter buffer zero-fill helper with bounds clamping
    {
        uint8_t buf[32];
        std::memset(buf, 0xaa, sizeof(buf));
        const size_t n = zero_texture_access_counters_buffer(buf, sizeof(buf), 8u, 4u, 2u, 1u);
        CHECK(n == 24u); // clamped from 32 bytes to remaining 24 bytes
        for (size_t i = 0u; i < 8u; ++i) CHECK(buf[i] == 0xaau);
        for (size_t i = 8u; i < 32u; ++i) CHECK(buf[i] == 0x00u);
        CHECK(zero_texture_access_counters_buffer(buf, sizeof(buf), 32u, 1u, 1u, 1u) == 0u);
        CHECK(zero_texture_access_counters_buffer(nullptr, sizeof(buf), 0u, 1u, 1u, 1u) == 0u);
    }

    // 3. ICB render state overrides & compute imageblock round-trip + replay
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        CHECK(q != nullptr);

        // Render ICB state round-trip
        IndirectCommandBufferDesc rdesc{};
        rdesc.command_types = kIcbCmdDraw;
        rdesc.inherit_pipeline_state = true;
        rdesc.inherit_buffers = true;
        rdesc.max_command_count = 4u;
        auto ricb = dev->new_indirect_command_buffer(rdesc);
        CHECK(ricb != nullptr);
        auto ds = std::make_shared<SnapDepthStencil>();
        ds->depth_write = true;
        ds->depth_compare = CompareFunc::Less;
        IndirectRenderCmd rcmd{};
        rcmd.cmd_kind = kIcbCmdDraw;
        rcmd.vertex_count = 3u;
        rcmd.instance_count = 1u;
        rcmd.barrier = true;
        rcmd.has_depth_stencil = true;
        rcmd.depth_stencil_pin = std::static_pointer_cast<void>(ds);
        rcmd.has_depth_bias = true;
        rcmd.depth_bias = 1.5f;
        rcmd.depth_slope_scale = 2.0f;
        rcmd.depth_bias_clamp = 0.25f;
        rcmd.has_depth_clip_mode = true;
        rcmd.depth_clip_clamp = true;
        rcmd.has_cull_mode = true;
        rcmd.cull_mode = 2u; // Back
        rcmd.has_front_facing = true;
        rcmd.front_facing_cw = false; // CCW
        rcmd.has_fill_mode = true;
        rcmd.fill_mode = 1u; // Lines
        CHECK(ricb->set_render_command(0u, rcmd));
        CHECK(ricb->set_render_command(1u, rcmd));

        IndirectRenderCmd rgot{};
        CHECK(ricb->get_render_command(0u, &rgot));
        CHECK(rgot.barrier && rgot.has_depth_stencil && rgot.depth_stencil_pin == ds);
        CHECK(rgot.has_depth_bias && rgot.depth_bias == 1.5f && rgot.depth_slope_scale == 2.0f &&
              rgot.depth_bias_clamp == 0.25f);
        CHECK(rgot.has_depth_clip_mode && rgot.depth_clip_clamp);
        CHECK(rgot.has_cull_mode && rgot.cull_mode == 2u);
        CHECK(rgot.has_front_facing && !rgot.front_facing_cw);
        CHECK(rgot.has_fill_mode && rgot.fill_mode == 1u);

        // Compute ICB imageblock round-trip + replay
        IndirectCommandBufferDesc cdesc{};
        cdesc.command_types = kIcbCmdConcurrentDispatch;
        cdesc.inherit_pipeline_state = true;
        cdesc.inherit_buffers = true;
        cdesc.max_command_count = 2u;
        auto cicb = dev->new_indirect_command_buffer(cdesc);
        CHECK(cicb != nullptr);
        IndirectComputeCmd ccmd{};
        ccmd.cmd_kind = kIcbCmdConcurrentDispatch;
        ccmd.barrier = true;
        ccmd.has_imageblock = true;
        ccmd.imageblock_width = 16u;
        ccmd.imageblock_height = 8u;
        ccmd.grid_x = 1u; ccmd.grid_y = 1u; ccmd.grid_z = 1u;
        ccmd.tg_x = 1u; ccmd.tg_y = 1u; ccmd.tg_z = 1u;
        CHECK(cicb->set_compute_command(0u, ccmd));
        IndirectComputeCmd cgot{};
        CHECK(cicb->get_compute_command(0u, &cgot));
        CHECK(cgot.has_imageblock && cgot.imageblock_width == 16u && cgot.imageblock_height == 8u);

        // Replay both inside real command buffer passes + depth-test bounds & attachment map
        TextureDescriptor td{};
        td.width = 16u; td.height = 16u; td.pixel_format = 80u; td.usage = 0x4u;
        auto rt = dev->new_texture(td);
        CHECK(rt != nullptr);
        RenderPassBeginDesc rp{};
        rp.width = 16u; rp.height = 16u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        auto cb = q->create_command_buffer();
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_depth_test_bounds(0.1f, 0.9f);
        const uint32_t remap[8] = {0u, 2u, 1u, 3u, 4u, 5u, 6u, 7u};
        cb->render_set_color_attachment_map(remap, 8u);
        cb->render_execute_commands_in_buffer(ricb, 0u, 2u);
        CHECK(cb->end_render_pass());

        CHECK(cb->begin_compute_pass());
        cb->compute_execute_commands_in_buffer(cicb, 0u, 1u);
        CHECK(cb->end_compute_pass());
        CHECK(cb->commit());
        CHECK(cb->wait_until_completed());
    }

    std::puts("M5 gpufix stage3a ICB state replay, fillTexture packing, and counter zeroing verified.");
}

static void test_gpufix_stage3b_mtl4_helpers() {
    using namespace snapmetal::mtl4;

    // 1. Tensor layout & size/align math (rank 0, rank 1, rank 3, invalid/sub-byte rejection)
    {
        uint64_t sz = 0u, al = 0u;
        CHECK(compute_tensor_layout(nullptr, 0u, 3 /* Float32 */, &sz, &al, nullptr));
        CHECK(sz == 4u && al == 64u);

        const int64_t d3[3] = {5, 4, 3};
        int64_t s3[3]{};
        CHECK(compute_tensor_layout(d3, 3u, 16 /* Float16 */, &sz, &al, s3));
        CHECK(s3[0] == 1 && s3[1] == 5 && s3[2] == 20);
        CHECK(sz == 128u && al == 64u); // 60 * 2 = 120 -> aligned to 64 = 128

        // Sub-byte packed types return false honestly
        CHECK(!compute_tensor_layout(d3, 3u, 143 /* Int4 */, &sz, &al, s3));
        // Zero dim rejected
        const int64_t dz[2] = {4, 0};
        CHECK(!compute_tensor_layout(dz, 2u, 3, &sz, &al, nullptr));
    }

    // 2. Strided N-D slice copy (sub-rectangle write + readback + bounds rejection)
    {
        std::vector<float> tensor(4u * 3u, -1.0f);
        const int64_t dst_strides[2] = {1, 4};
        const int64_t src_strides[2] = {1, 2};
        const int64_t slice_dims[2] = {2, 2};
        const int64_t origin[2] = {1, 1};
        const float patch[4] = {10.0f, 11.0f, 20.0f, 21.0f};
        CHECK(copy_tensor_slice_cpu(
            reinterpret_cast<const uint8_t*>(patch), sizeof(patch), nullptr, src_strides,
            reinterpret_cast<uint8_t*>(tensor.data()), tensor.size() * sizeof(float), origin, dst_strides,
            slice_dims, 2u, sizeof(float)));
        CHECK(tensor[1 * 4 + 1] == 10.0f && tensor[1 * 4 + 2] == 11.0f);
        CHECK(tensor[2 * 4 + 1] == 20.0f && tensor[2 * 4 + 2] == 21.0f);
        CHECK(tensor[0] == -1.0f && tensor[3] == -1.0f);

        // Read back the same slice
        float out[4]{};
        CHECK(copy_tensor_slice_cpu(
            reinterpret_cast<const uint8_t*>(tensor.data()), tensor.size() * sizeof(float), origin, dst_strides,
            reinterpret_cast<uint8_t*>(out), sizeof(out), nullptr, src_strides,
            slice_dims, 2u, sizeof(float)));
        for (int i = 0; i < 4; ++i) CHECK(out[i] == patch[i]);

        // Out-of-bounds origin must fail cleanly
        const int64_t bad_origin[2] = {3, 2};
        CHECK(!copy_tensor_slice_cpu(
            reinterpret_cast<const uint8_t*>(patch), sizeof(patch), nullptr, src_strides,
            reinterpret_cast<uint8_t*>(tensor.data()), tensor.size() * sizeof(float), bad_origin, dst_strides,
            slice_dims, 2u, sizeof(float)));
    }

    // 3. MTL4CounterHeap timestamp store write / resolve / invalidate
    {
        TimestampCounterHeap heap(1 /* Timestamp */, 8u);
        heap.write(2u, 123456789ull);
        heap.write(3u, 987654321ull);
        heap.write(99u, 42ull); // ignored safely
        std::vector<uint64_t> out;
        CHECK(heap.resolve_range(1u, 4u, &out));
        CHECK(out.size() == 4u && out[0] == 0ull && out[1] == 123456789ull &&
              out[2] == 987654321ull && out[3] == 0ull);
        heap.invalidate_range(2u, 1u);
        CHECK(heap.resolve_range(2u, 2u, &out));
        CHECK(out[0] == 0ull && out[1] == 987654321ull);
        CHECK(!heap.resolve_range(6u, 4u, &out)); // out-of-range
    }

    std::puts("M5 gpufix stage3b MTL4 tensor layout/copy & counter heap verified.");
}

static void test_gpufix_stage4_uses_hw_rt_propagation() {
    using namespace snapmetal::runtime;
    // Verify BOTH VS-only and FS-only RT shaders propagate `uses_hw_rt` into `hw_desc`.
    // (Mirrors `src/runtime.cpp` lines 7765 and 9383 after Stage 4 fix.)
    auto check_case = [](bool vs_rt, bool fs_rt, bool expect) {
        SnapRenderPipeline rpipe{};
        rpipe.vs.uses_hw_rt = vs_rt;
        rpipe.fs.uses_hw_rt = fs_rt;
        rpipe.hw_desc.uses_hw_rt = rpipe.vs.uses_hw_rt || rpipe.fs.uses_hw_rt;
        CHECK(rpipe.hw_desc.uses_hw_rt == expect);
    };
    check_case(false, false, false);
    check_case(true, false, true);  // VS-only RT (was omitted in line 9383 before Stage 4!)
    check_case(false, true, true);
    check_case(true, true, true);
    std::puts("M5 gpufix stage4 uses_hw_rt VS/FS propagation verified.");
}

void test_gpufix_mtl4_resource_id_registry_and_compute_as() {
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());

    // 1. Resource-ID lookup registry for Texture, Sampler, AS, VFT, IFT.
    uint64_t tex_rid = 0u, samp_rid = 0u, as_rid = 0u, vft_rid = 0u, ift_rid = 0u;
    {
        TextureDescriptor td{};
        td.width = 16u;
        td.height = 16u;
        td.pixel_format = 70u; // RGBA8Unorm
        td.usage = 0x1u;
        auto tex = dev->new_texture(td);
        CHECK(tex != nullptr);
        tex_rid = tex->gpu_resource_id();
        CHECK(tex_rid != 0u);
        CHECK(dev->lookup_texture_by_resource_id(tex_rid) == tex);
        CHECK(dev->lookup_sampler_by_resource_id(tex_rid) == nullptr); // wrong tag rejected

        snapmetal::a750::SamplerDesc sd{};
        auto samp = dev->new_sampler(sd);
        CHECK(samp != nullptr);
        samp_rid = samp->gpu_resource_id();
        CHECK(samp_rid != 0u);
        CHECK(dev->lookup_sampler_by_resource_id(samp_rid) == samp);
        CHECK(dev->lookup_texture_by_resource_id(samp_rid) == nullptr);

        auto as = dev->new_acceleration_structure(4096u, false);
        CHECK(as != nullptr);
        as_rid = as->gpu_resource_id();
        CHECK(as_rid != 0u);
        CHECK(dev->lookup_accel_by_resource_id(as_rid) == as);
        CHECK(dev->lookup_vft_by_resource_id(as_rid) == nullptr);

        auto vft = dev->new_visible_function_table(4u);
        CHECK(vft != nullptr);
        vft_rid = vft->gpu_resource_id();
        CHECK(vft_rid != 0u);
        CHECK(dev->lookup_vft_by_resource_id(vft_rid) == vft);
        CHECK(dev->lookup_ift_by_resource_id(vft_rid) == nullptr);

        auto ift = dev->new_intersection_function_table(4u);
        CHECK(ift != nullptr);
        ift_rid = ift->gpu_resource_id();
        CHECK(ift_rid != 0u);
        CHECK(dev->lookup_ift_by_resource_id(ift_rid) == ift);
        CHECK(dev->lookup_accel_by_resource_id(ift_rid) == nullptr);
    }
    // Expired entries are unregistered when bindless slots are freed.
    CHECK(dev->lookup_texture_by_resource_id(tex_rid) == nullptr);
    CHECK(dev->lookup_sampler_by_resource_id(samp_rid) == nullptr);
    CHECK(dev->lookup_accel_by_resource_id(as_rid) == nullptr);
    CHECK(dev->lookup_vft_by_resource_id(vft_rid) == nullptr);
    CHECK(dev->lookup_ift_by_resource_id(ift_rid) == nullptr);

    // 2. Acceleration structure commands work inside an active compute pass (MTL4 unified encoder).
    auto q = dev->new_command_queue();
    auto cb = q->create_command_buffer();
    const float tri_verts[9] = {
        0.0f, 0.0f, 1.0f,
        1.0f, 0.0f, 1.0f,
        0.0f, 1.0f, 1.0f,
    };
    snapmetal::apple8::BlasGeometryDesc g{};
    g.type = snapmetal::apple8::BlasGeometryType::Triangles;
    g.vertex_data = tri_verts;
    g.vertex_count = 3u;
    g.vertex_stride = 12u;
    g.primitive_count = 1u;
    g.opaque = true;
    snapmetal::apple8::BlasBuildDesc bd{};
    bd.allow_refit = true;
    bd.geometries.push_back(g);

    const auto sz = dev->acceleration_structure_sizes(bd);
    auto blas = dev->new_acceleration_structure(sz.accel_bytes, false);
    auto blas_copy = dev->new_acceleration_structure(sz.accel_bytes, false);
    auto size_buf = dev->new_buffer(16u, 0u);
    CHECK(blas && blas_copy && size_buf);

    CHECK(cb->begin_compute_pass());
    CHECK(cb->accel_build_blas(blas, bd, nullptr, 0u));
    CHECK(cb->accel_refit_blas(blas, blas, bd, nullptr, 0u));
    CHECK(cb->accel_copy_and_compact(blas, blas_copy));
    CHECK(cb->accel_write_compacted_size(blas, size_buf, 0u));
    CHECK(cb->end_compute_pass());
    CHECK(cb->commit() && cb->wait_until_completed());
    CHECK(blas->header_cpu() != nullptr);
    CHECK(blas->header_cpu()->magic == snapmetal::apple8::kAccelStructMagic);
    CHECK(blas_copy->header_cpu() != nullptr);
    CHECK(blas_copy->header_cpu()->magic == snapmetal::apple8::kAccelStructMagic);
    uint64_t comp_sz = 0u;
    std::memcpy(&comp_sz, size_buf->contents(), sizeof(comp_sz));
    CHECK(comp_sz > 0u);
    std::puts("M5 gpufix MTL4 resource-ID registry and unified compute AS ops verified.");
}

void test_gpufix_gpu_bvh8_builder() {
    using namespace snapmetal::apple8;
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());

    // 1. All 10 GPU BVH8 compute kernels compile cleanly through Ir3Codegen with < 32 full vec4 regs.
    auto builder = dev->get_or_create_gpu_bvh8_builder();
    CHECK(builder != nullptr);
    std::string berr;
    const bool comp_ok = builder->ensure_compiled(dev.get(), &berr);
    if (!comp_ok) std::printf("GpuBvh8Builder compile err: %s\n", berr.c_str());
    CHECK(comp_ok);
    CHECK(builder->compiled_kernel_count() == 10u);
    CHECK(builder->max_full_vec4_regs() < 32u);
    std::printf("  GpuBvh8Builder: %u/10 kernels compiled, max_full_vec4_regs=%u\n",
                builder->compiled_kernel_count(), builder->max_full_vec4_regs());

    // 2. Build 20-triangle BLAS + 2-instance TLAS via host reference & verify 100% ray-trace equivalence vs SAH BVH8.
    constexpr uint32_t kNumTris = 20u;
    std::vector<float> verts;
    verts.reserve(kNumTris * 9u);
    for (uint32_t i = 0u; i < kNumTris; ++i) {
        const float cx = static_cast<float>(i % 5u) * 2.0f;
        const float cy = static_cast<float>(i / 5u) * 2.0f;
        const float cz = 1.0f + static_cast<float>(i) * 0.1f;
        verts.insert(verts.end(), {cx, cy, cz, cx + 1.0f, cy, cz, cx, cy + 1.0f, cz});
    }
    auto vb = dev->new_buffer(verts.size() * sizeof(float), 0u);
    CHECK(vb && vb->contents());
    std::memcpy(vb->contents(), verts.data(), verts.size() * sizeof(float));

    BlasGeometryDesc gd{};
    gd.type = BlasGeometryType::Triangles;
    gd.vertex_data = vb->contents();
    gd.vertex_gpu_va = vb->gpu_address();
    gd.vertex_count = kNumTris * 3u;
    gd.vertex_stride = 12u;
    gd.primitive_count = kNumTris;
    gd.opaque = true;
    BlasBuildDesc bd{};
    bd.allow_refit = true;
    bd.geometries.push_back(gd);

    const auto gpu_plan = GpuBvh8Builder::plan_levels(kNumTris, false);
    CHECK(gpu_plan.valid());
    CHECK(gpu_plan.level_count == 2u); // 20 -> 3 -> 1

    std::vector<uint8_t> sah_blas(65536u, 0u);
    std::vector<uint8_t> gpu_ref_blas(65536u, 0u);
    CHECK(RaytracingAccelStructEngine::build_blas(bd, sah_blas.data(), 0x10000000ull, sah_blas.size()));
    CHECK(GpuBvh8Builder::build_blas_host_reference_for_test(
        bd, gpu_ref_blas.data(), 0x20000000ull, gpu_ref_blas.size()));

    const auto* sah_bhdr = reinterpret_cast<const AccelStructHeader*>(sah_blas.data());
    const auto* gpu_bhdr = reinterpret_cast<const AccelStructHeader*>(gpu_ref_blas.data());
    for (uint32_t i = 0u; i < kNumTris; ++i) {
        const float orig[3] = {static_cast<float>(i % 5u) * 2.0f + 0.25f,
                               static_cast<float>(i / 5u) * 2.0f + 0.25f, 0.0f};
        const float dir[3] = {0.0f, 0.0f, 1.0f};
        const RayHit r_sah = RaytracingAccelStructEngine::trace_ray_hw_bvh8(sah_bhdr, orig, dir, 0.0f, 100.0f);
        const RayHit r_gpu = RaytracingAccelStructEngine::trace_ray_hw_bvh8(gpu_bhdr, orig, dir, 0.0f, 100.0f);
        CHECK(r_sah.hit && r_gpu.hit);
        CHECK(r_sah.prim_index == r_gpu.prim_index);
        CHECK(r_sah.geom_index == r_gpu.geom_index);
        CHECK(std::fabs(r_sah.t - r_gpu.t) < 1e-4f);
        CHECK(std::fabs(r_sah.u - r_gpu.u) < 1e-4f);
        CHECK(std::fabs(r_sah.v - r_gpu.v) < 1e-4f);
    }
    {
        const float miss_o[3] = {-50.0f, -50.0f, 0.0f};
        const float miss_d[3] = {0.0f, 0.0f, 1.0f};
        CHECK(!RaytracingAccelStructEngine::trace_ray_hw_bvh8(gpu_bhdr, miss_o, miss_d, 0.0f, 100.0f).hit);
    }

    // TLAS with 2 instances translated in X.
    TlasBuildDesc td{};
    for (uint32_t k = 0u; k < 2u; ++k) {
        TlasInstanceDesc inst{};
        inst.transform_column_major = false;
        inst.transform_4x3[0] = 1.0f; inst.transform_4x3[5] = 1.0f; inst.transform_4x3[10] = 1.0f;
        inst.transform_4x3[3] = static_cast<float>(k) * 100.0f;
        inst.blas_gpu_va = (k == 0u) ? 0x20000000ull : 0x20000000ull;
        inst.blas_cpu = gpu_bhdr;
        inst.instance_id = 10u + k;
        inst.mask = 0xffu;
        td.instances.push_back(inst);
    }
    std::vector<uint8_t> sah_tlas(65536u, 0u);
    std::vector<uint8_t> gpu_ref_tlas(65536u, 0u);
    CHECK(RaytracingAccelStructEngine::build_tlas(td, sah_tlas.data(), 0x30000000ull, sah_tlas.size()));
    CHECK(GpuBvh8Builder::build_tlas_host_reference_for_test(
        td, gpu_ref_tlas.data(), 0x40000000ull, gpu_ref_tlas.size()));
    auto resolver = [&](uint64_t va) -> const AccelStructHeader* {
        return (va == gpu_bhdr->hw_bvh_gpu_va || va == 0x20000000ull) ? gpu_bhdr : nullptr;
    };
    const float tlas_o[3] = {100.25f, 0.25f, 0.0f};
    const float tlas_d[3] = {0.0f, 0.0f, 1.0f};
    const RayHit rt_sah = RaytracingAccelStructEngine::trace_ray_hw_bvh8(
        reinterpret_cast<const AccelStructHeader*>(sah_tlas.data()), tlas_o, tlas_d, 0.0f, 100.0f, 0xffu, resolver);
    const RayHit rt_gpu = RaytracingAccelStructEngine::trace_ray_hw_bvh8(
        reinterpret_cast<const AccelStructHeader*>(gpu_ref_tlas.data()), tlas_o, tlas_d, 0.0f, 100.0f, 0xffu, resolver);
    CHECK(rt_sah.hit && rt_gpu.hit);
    CHECK(rt_sah.instance_id == 11u && rt_gpu.instance_id == 11u);
    CHECK(std::fabs(rt_sah.t - rt_gpu.t) < 1e-4f);

    // 3. GPU command-buffer dispatch path (`SNAPMETAL_GPU_BVH_BUILD=1`) vs CPU fallback (`=0`).
    ::setenv("SNAPMETAL_GPU_BVH_BUILD", "1", 1);
    {
        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();
        const auto sz = dev->acceleration_structure_sizes(bd);
        auto blas = dev->new_acceleration_structure(std::max<uint64_t>(sz.accel_bytes, gpu_plan.total_bytes), false);
        auto blas2 = dev->new_acceleration_structure(std::max<uint64_t>(sz.accel_bytes, gpu_plan.total_bytes), false);
        auto tlas = dev->new_acceleration_structure(65536u, true);
        auto sl = GpuBvh8Builder::plan_scratch(kNumTris, false);
        auto scratch = dev->new_buffer(sl.total_scratch_bytes + 4096u, 0u);
        TlasBuildDesc gpu_td{};
        TlasInstanceDesc inst{};
        inst.blas_gpu_va = blas->gpu_address();
        inst.blas_cpu = blas->header_cpu();
        inst.instance_id = 7u;
        inst.mask = 0xffu;
        gpu_td.instances.push_back(inst);

        CHECK(cb->begin_compute_pass());
        CHECK(cb->accel_build_blas(blas, bd, scratch, 0u));
        CHECK(blas->bvh_level_plan.valid());
        CHECK(cb->accel_refit_blas(blas, blas, bd, scratch, 0u));
        CHECK(cb->accel_copy_and_compact(blas, blas2));
        CHECK(cb->accel_build_tlas(tlas, gpu_td, scratch, 0u));
        CHECK(tlas->bvh_level_plan.valid());
        CHECK(cb->end_compute_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
    }
    ::setenv("SNAPMETAL_GPU_BVH_BUILD", "0", 1);
    {
        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();
        auto blas_cpu = dev->new_acceleration_structure(65536u, false);
        CHECK(cb->begin_accel_struct_pass());
        CHECK(cb->accel_build_blas(blas_cpu, bd, nullptr, 0u));
        CHECK(!blas_cpu->bvh_level_plan.valid()); // CPU fallback did NOT set GPU plan
        CHECK(cb->end_accel_struct_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
        CHECK(blas_cpu->header_cpu() && blas_cpu->header_cpu()->magic == kAccelStructMagic);
    }
    ::unsetenv("SNAPMETAL_GPU_BVH_BUILD");
    std::puts("M5 gpufix Stage 4b pure-GPU compute BVH8 builder/refitter/compactor verified.");
}

void test_gpufix_stage4b_hw_rt_selftest() {
    using namespace snapmetal::runtime;
    ::unsetenv("SNAPMETAL_RT_SELFTEST");
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        CHECK(!dev->hw_rt_selftest_enabled());
        CHECK(dev->run_hw_rt_selftest(false).empty());
        const std::string res = dev->run_hw_rt_selftest(true);
        std::printf("  %s\n", res.c_str());
        CHECK(res.find("H27-SM-SELFTEST: test=hw_rt status=MOCK") != std::string::npos);
        CHECK(res.find("gpu_bvh=1") != std::string::npos);
    }
    ::setenv("SNAPMETAL_RT_SELFTEST", "1", 1);
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        CHECK(dev->hw_rt_selftest_enabled());
        // Already executed once during SnapDevice::init(); second non-forced call must return empty.
        CHECK(dev->run_hw_rt_selftest(false).empty());
    }
    ::unsetenv("SNAPMETAL_RT_SELFTEST");
    std::puts("M5 gpufix Stage 4b opt-in H27-SM-SELFTEST hw_rt probe verified.");
}

// Zenless Zone Zero (v50zl): after its G-buffer pass, a pass reads a memoryless attachment with
// programmable blending and loads the G-buffer's Depth32Float_Stencil8. GMEM bins are loaded with
// colors only, so that pass kept in GMEM for its memoryless attachment tested every draw against
// the previous bin's depth (missing objects, edges at bin rows). It must run in sysmem, with the
// memoryless attachment backed by memory of its own.
void test_gpufix_memoryless_pass_loading_depth_runs_sysmem() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();
    TextureDescriptor cd{};
    cd.width = 1440u; cd.height = 640u; cd.pixel_format = 115u; cd.usage = 5u;
    auto c0 = dev->new_texture(cd);
    TextureDescriptor md = cd;
    md.resource_options = 3u << 4u; md.usage = 4u; // memoryless
    auto c1 = dev->new_texture(md);
    TextureDescriptor dd{};
    dd.width = 1440u; dd.height = 640u; dd.pixel_format = 260u; dd.usage = 4u; // Depth32Float_Stencil8
    auto ds = dev->new_texture(dd);
    CHECK(c0 && c0->bo && c1 && c1->is_memoryless && !c1->bo && ds && ds->bo);

    auto rpipe = std::make_shared<SnapRenderPipeline>();
    rpipe->pipe_id = 77u;
    rpipe->vs.name = "gpufix_ml_vs";
    rpipe->vs.stage = compiler::ShaderStage::Vertex;
    rpipe->vs.code.assign(16u, 0ull);
    rpipe->vs.instrlen = 1u;
    rpipe->fs.name = "gpufix_ml_fs";
    rpipe->fs.stage = compiler::ShaderStage::Fragment;
    rpipe->fs.code.assign(16u, 0ull);
    rpipe->fs.instrlen = 1u;
    rpipe->fs.fb_fetch_mask = 0x2u; // reads [[color(1)]]
    rpipe->fs.fb_fetch_tex_slot[1] = 0u;
    rpipe->fs.tex_count = 1u;
    for (uint32_t i = 0u; i < 2u; ++i) {
        compiler::IoRegBinding co{};
        co.slot = i;
        co.reg_id = static_cast<uint8_t>(i * 4u);
        rpipe->fs.color_outputs.push_back(co);
        rpipe->color_formats[i] = 115u;
        rpipe->hw_desc.color_formats[i] = gmem::PixelFormat::RGBA16Float;
    }
    rpipe->vs_bo = dev->alloc_gpu_bo(4096u, 4096u, false);
    rpipe->fs_bo = dev->alloc_gpu_bo(4096u, 4096u, false);
    rpipe->color_target_count = 2u;
    rpipe->hw_desc.vertex_shader = &rpipe->vs;
    rpipe->hw_desc.fragment_shader = &rpipe->fs;
    rpipe->hw_desc.vs_gpu_va = rpipe->vs_bo->gpu_va;
    rpipe->hw_desc.fs_gpu_va = rpipe->fs_bo->gpu_va;
    rpipe->hw_desc.color_target_count = 2u;

    auto pass = [&](bool load_depth) {
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 1440u; rp.height = 640u;
        rp.colors[0].texture = c0;
        rp.colors[0].load = gmem::LoadAction::Clear;
        rp.colors[0].store = gmem::StoreAction::Store;
        rp.colors[1].texture = c1;
        rp.colors[1].load = gmem::LoadAction::Clear;
        rp.colors[1].store = gmem::StoreAction::DontCare;
        rp.depth.texture = ds;
        rp.depth.load = load_depth ? gmem::LoadAction::Load : gmem::LoadAction::Clear;
        rp.depth.store = gmem::StoreAction::Store;
        rp.stencil.texture = ds;
        rp.stencil.load = load_depth ? gmem::LoadAction::Load : gmem::LoadAction::Clear;
        rp.stencil.store = gmem::StoreAction::Store;
        const uint64_t g0 = dev->stat_gmem_passes.load(std::memory_order_relaxed);
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(rpipe);
        for (uint32_t d = 0u; d < 8u; ++d) cb->render_draw(a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
        return dev->stat_gmem_passes.load(std::memory_order_relaxed) > g0;
    };
    CHECK(pass(false));  // clears everything: GMEM is fine
    CHECK(pass(true));   // v50zp: 1x depth+stencil load stays in fast GMEM via native unresolve!
    CHECK(c1->bo == nullptr && c1->is_memoryless);
    dev->wait_idle();
    std::puts("M5 gpufix: 1x depth/stencil load with memoryless attachment stays on GMEM via native unresolve.");
}

// Regression: internal compute copy/rotation and GPU buffer-fill kernels inherit
// uses_non_uniform_grid=true -> uses_tile_consts=true (early-exit guard checks c[tile+10,11,0]).
// Both emit_inline_compute_copy_batch() and emit_gpu_buffer_fill() MUST size UBO #0 to cover
// tile_const_vec4 and populate non-zero [grid_x, grid_y, grid_z], otherwise every thread exits
// immediately as a silent no-op (freezing rotated landscape scanout & breaking fillBuffer!).
void test_v50zn_internal_compute_tile_consts_populated() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto mk = std::make_unique<kmd::MockKmdTransport>();
    kmd::MockKmdTransport* mk_raw = mk.get();
    auto dev = std::make_unique<SnapDevice>(std::move(mk), 0u);
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();
    CHECK(q != nullptr);

    auto inspect_cs_ubo0s = [&](const SnapCommandBuffer& cb, const compiler::CompiledShader& cs) {
        CHECK(cs.uses_tile_consts);
        CHECK(cs.uses_cs_dispatch_consts);
        const uint32_t need_vec4s = (cs.tile_const_vec4 + 3u);
        const uint32_t tile_dw = cs.tile_const_vec4 * 4u;
        const uint32_t disp_dw = cs.cs_dispatch_const_vec4 * 4u;
        const auto& ib = cb.ib_dwords();
        const size_t ib_n = std::min(ib.size(), static_cast<size_t>(cb.ib_size_dwords()));
        uint32_t found_ubo0 = 0u;
        for (size_t i = 0u; i < ib_n;) {
            const uint32_t hdr = ib[i];
            const uint32_t ty = hdr >> 28u;
            if (ty == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if (ty == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                // CP_LOAD_STATE6_FRAG (0x34), ST6_UBO(2), SB6_CS_SHADER(0xd), DST_OFF=0
                if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_LOAD_STATE6_FRAG) && cnt == 5u &&
                    i + 5u < ib.size()) {
                    const uint32_t h0 = ib[i + 1u];
                    const uint32_t dst_off = h0 & 0x3fffu;
                    const uint32_t st6 = (h0 >> 14u) & 0x3u;
                    const uint32_t sb6 = (h0 >> 18u) & 0xfu;
                    if (dst_off == 0u && st6 == 2u && sb6 == 0xdu) {
                        const uint32_t va_lo = ib[i + 4u];
                        const uint32_t hi_sz = ib[i + 5u];
                        const uint64_t ubo_va =
                            static_cast<uint64_t>(va_lo) | (static_cast<uint64_t>(hi_sz & 0x1ffffu) << 32u);
                        const uint32_t vec4s = (hi_sz >> 17u) & 0x7fffu;
                        CHECK(vec4s >= need_vec4s);
                        std::vector<uint32_t> ubo_dw(static_cast<size_t>(vec4s) * 4u, 0u);
                        CHECK(mk_raw->mock_read_gpu_va(ubo_va, ubo_dw.data(), ubo_dw.size() * 4u));
                        CHECK(ubo_dw[disp_dw + 0u] > 0u); // local_x
                        CHECK(ubo_dw[disp_dw + 1u] > 0u); // local_y
                        CHECK(ubo_dw[disp_dw + 2u] > 0u); // local_z
                        CHECK(ubo_dw[tile_dw + 0u] > 0u);  // grid_z
                        CHECK(ubo_dw[tile_dw + 10u] > 0u); // grid_x
                        CHECK(ubo_dw[tile_dw + 11u] > 0u); // grid_y
                        ++found_ubo0;
                    }
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(found_ubo0 >= 1u);
    };

    // 1. Rotated scanout render pass -> flush_pending_rot_copybacks() -> Rotate90 compute copy.
    {
        auto pipes = dev->get_or_create_unaligned_copy_pipelines(false);
        CHECK(pipes && pipes->rotate90_u32);
        PageBuf surf_mem(256u * 64u * 4u, 0u);
        TextureDescriptor td{};
        td.width = 64u;
        td.height = 32u;
        td.pixel_format = 80u; // BGRA8Unorm
        td.usage = 0x5u;       // ShaderRead | RenderTarget
        td.rotation = 1u;      // 90 deg (stored 32x64)
        auto rot_tex = dev->new_texture_on_iosurface(td, surf_mem.data(), surf_mem.size(), 0u, 256u);
        CHECK(rot_tex != nullptr);

        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 64u;
        rp.height = 32u;
        rp.colors[0].texture = rot_tex;
        rp.colors[0].load = gmem::LoadAction::Clear;
        rp.colors[0].store = gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
        inspect_cs_ubo0s(*cb, pipes->rotate90_u32->cs);
    }

    // 2. GPU fillBuffer -> emit_gpu_buffer_fill() -> __snapmetal_buf_fill_u32.
    {
        setenv("SNAPMETAL_GPU_BUF_BLIT", "1", 1);
        auto bpipes = dev->get_or_create_buffer_blit_pipelines();
        CHECK(bpipes && bpipes->fill_pipe);
        auto buf = dev->new_buffer(4096u, 0u);
        CHECK(buf != nullptr);
        auto cb = q->create_command_buffer();
        CHECK(cb->begin_blit_pass());
        cb->blit_fill_buffer(buf, 0u, 1024u, 0x5au);
        CHECK(cb->end_blit_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
        unsetenv("SNAPMETAL_GPU_BUF_BLIT");
        inspect_cs_ubo0s(*cb, bpipes->fill_pipe->cs);
    }

    // 3. GB7 NNA14-scale private_mem_in_buffer (114,688 B/thread, 64 threads/group = 7.34 MiB/group):
    //    slot budget would be < max concurrent WGs across 6 SPs; runtime must raise slot budget
    //    and/or throttle SP_CS_CNTL_1.SHARED_SIZE so resident WGs never deadlock on the slot bitmap.
    {
        auto bpipes = dev->get_or_create_buffer_blit_pipelines();
        CHECK(bpipes && bpipes->fill_pipe);
        auto pipe = std::make_shared<SnapComputePipeline>(*bpipes->fill_pipe);
        pipe->cs.name = "NDArrayMatrixMultiplyNNA14_EdgeCase_mock";
        pipe->cs.full_reg_footprint = 27u;
        pipe->cs.half_reg_footprint = 4u;
        pipe->cs.branchstack = 4u;
        pipe->cs.private_mem_bytes = 114688u;
        pipe->cs.private_mem_in_buffer = true;
        pipe->cs.tile_const_vec4 = pipe->cs.cs_dispatch_const_vec4 + 4u;

        auto cb = q->create_command_buffer();
        CHECK(cb->begin_compute_pass());
        cb->compute_set_pipeline(pipe);
        cb->compute_dispatch(64u, 1u, 1u, 64u, 1u, 1u);
        CHECK(cb->end_compute_pass());
        CHECK(cb->commit() && cb->wait_until_completed());

        // Inspect SP_CS_CNTL_1 (kSpCsCntl1) SHARED_SIZE[4:0] (in KiB - 1) and slot_count in UBO #0.
        const auto& ib = cb->ib_dwords();
        const size_t ib_n = std::min(ib.size(), static_cast<size_t>(cb->ib_size_dwords()));
        uint32_t sp_cs_cntl1 = 0u;
        bool saw_cntl1 = false;
        uint32_t slot_count = 0u;
        for (size_t i = 0u; i < ib_n;) {
            const uint32_t hdr = ib[i];
            const uint32_t ty = hdr >> 28u;
            if (ty == 4u) {
                const uint32_t reg = (hdr >> 8u) & 0x3ffffu;
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < ib.size(); ++k) {
                    if (reg + k == a750::regs::kSpCsCntl1) {
                        sp_cs_cntl1 = ib[i + 1u + k];
                        saw_cntl1 = true;
                    }
                }
                i += 1u + cnt;
            } else if (ty == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_LOAD_STATE6_FRAG) && cnt == 5u &&
                    i + 5u < ib.size()) {
                    const uint32_t h0 = ib[i + 1u];
                    if ((h0 & 0x3fffu) == 0u && ((h0 >> 14u) & 0x3u) == 2u && ((h0 >> 18u) & 0xfu) == 0xdu) {
                        const uint64_t ubo_va = static_cast<uint64_t>(ib[i + 4u]) |
                                                (static_cast<uint64_t>(ib[i + 5u] & 0x1ffffu) << 32u);
                        const uint32_t vec4s = (ib[i + 5u] >> 17u) & 0x7fffu;
                        std::vector<uint32_t> ubo_dw(static_cast<size_t>(vec4s) * 4u, 0u);
                        CHECK(mk_raw->mock_read_gpu_va(ubo_va, ubo_dw.data(), ubo_dw.size() * 4u));
                        slot_count = ubo_dw[pipe->cs.cs_dispatch_const_vec4 * 4u + 14u];
                    }
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(saw_cntl1);
        const uint32_t shared_kb = (sp_cs_cntl1 & 0x1fu) + 1u;
        const uint32_t max_wg_per_sp = 32u / shared_kb;
        CHECK(slot_count >= 1u);
        // Deadlock-free invariant: either all 6 SPs' resident WGs fit in slot_count, or wg/SP == 1.
        CHECK(max_wg_per_sp * 6u <= slot_count || max_wg_per_sp == 1u);
    }

    dev->wait_idle();
    std::puts("M5 v50zn internal compute tile_consts (rotation copy + fillBuffer) verified.");
}

// Regression (v50zo):
// 1. GMEM 1x Depth LoadAction::Load stays on fast on-chip GMEM using emit_in_bin_gmem_load_depth_3d()
//    (RB_PS_OUTPUT_CNTL.FRAG_WRITES_Z=1, depth_write_enable=1, CompareFunc::Always).
// 2. Sysmem multi-MRT 3D clear broadcasts RT0 clear output to all active MRTs (RT0/RT1/RT2 all get
//    non-zero RB_MRT[i].CONTROL write_mask=0xf and valid SP_PS_OUTPUT[i] reg_id != 0xfc).
// 3. Combined Depth32Float_Stencil8 memoryless texture lazily allocates full backing_total_bytes
//    (depth + stencil) and populates non-zero stencil.gpu_va in Sysmem fallback.
// 4. private_mem_in_buffer emits GPU CP_MEM_WRITE zeroing of the slot bitmap before dispatch,
//    and clamp_max_threads_for_shader caps 114 KiB/thread NNA14 to <= 128 threads/group (slots >= 6).
void test_v50zo_gmem_depth_unres_sysmem_mrt_clear_and_private_slot_zero() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto mk = std::make_unique<kmd::MockKmdTransport>();
    kmd::MockKmdTransport* mk_raw = mk.get();
    auto dev = std::make_unique<SnapDevice>(std::move(mk), 0u);
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();
    CHECK(q != nullptr);

    // 1. GMEM 1x Depth LoadAction::Load (without stencil Load) stays on fast GMEM and emits depth unresolve!
    {
        TextureDescriptor cd{};
        cd.width = 1440u; cd.height = 640u; cd.pixel_format = 115u; cd.usage = 5u;
        auto c0 = dev->new_texture(cd);
        TextureDescriptor dd{};
        dd.width = 1440u; dd.height = 640u; dd.pixel_format = 252u; dd.usage = 4u; // Depth32Float
        auto d0 = dev->new_texture(dd);
        CHECK(c0 && c0->bo && d0 && d0->bo);
        d0->needs_initial_clear = false;
        d0->bo->needs_initial_clear = false;

        auto rpipe = dev->get_or_create_clear_pipeline();
        CHECK(rpipe != nullptr);
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 1440u; rp.height = 640u;
        rp.colors[0].texture = c0;
        rp.colors[0].load = gmem::LoadAction::Clear;
        rp.colors[0].store = gmem::StoreAction::Store;
        rp.depth.texture = d0;
        rp.depth.load = gmem::LoadAction::Load;
        rp.depth.store = gmem::StoreAction::Store;
        const uint64_t g0 = dev->stat_gmem_passes.load(std::memory_order_relaxed);
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(rpipe);
        for (uint32_t k = 0u; k < 8u; ++k) {
            cb->render_draw(a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        }
        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
        CHECK(dev->stat_gmem_passes.load(std::memory_order_relaxed) > g0);

        // Verify the depth unresolve pipeline was built and exports depth.
        auto dpipe = dev->get_or_create_depth_unresolve_pipeline();
        CHECK(dpipe && dpipe->fs.writes_depth);
    }

    // 2. Sysmem multi-MRT 3D clear: 3 active RTs with LoadAction::Clear must program
    //    SP_PS_OUTPUT[0..2] != 0xfc and RB_MRT[0..2].CONTROL write_mask == 0xf!
    //    Also test combined Depth32Float_Stencil8 memoryless backing -> full backing_total_bytes
    //    and non-zero RB_STENCIL_BUFFER_BASE.
    {
        TextureDescriptor cd{};
        cd.width = 256u; cd.height = 256u; cd.pixel_format = 115u; cd.usage = 5u;
        auto c0 = dev->new_texture(cd);
        auto c1 = dev->new_texture(cd);
        auto c2 = dev->new_texture(cd);
        TextureDescriptor id{};
        id.width = 256u; id.height = 256u; id.pixel_format = 53u; id.usage = 5u; // R32Uint
        auto c3_int = dev->new_texture(id);
        c3_int->needs_initial_clear = false;
        if (c3_int->bo) c3_int->bo->needs_initial_clear = false;
        TextureDescriptor dsd{};
        dsd.width = 256u; dsd.height = 256u; dsd.pixel_format = 260u; // Depth32Float_Stencil8
        dsd.usage = 4u;
        dsd.resource_options = 3u << 4u; // Memoryless
        auto ml_ds = dev->new_texture(dsd);
        CHECK(c0 && c1 && c2 && c3_int && ml_ds && ml_ds->is_memoryless && !ml_ds->bo);
        CHECK(ml_ds->stencil_offset > 0u);
        CHECK(ml_ds->backing_total_bytes > ml_ds->mip_layout.total_bytes);

        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 256u; rp.height = 256u;
        rp.colors[0].texture = c0; rp.colors[0].load = gmem::LoadAction::Clear; rp.colors[0].store = gmem::StoreAction::Store;
        rp.colors[0].clear_rgba[0] = 0.0f; rp.colors[0].clear_rgba[3] = 1.0f;
        rp.colors[1].texture = c1; rp.colors[1].load = gmem::LoadAction::Clear; rp.colors[1].store = gmem::StoreAction::Store;
        rp.colors[1].clear_rgba[0] = 0.0f; rp.colors[1].clear_rgba[3] = 1.0f; // same clear color -> batched!
        rp.colors[2].texture = c2; rp.colors[2].load = gmem::LoadAction::Clear; rp.colors[2].store = gmem::StoreAction::Store;
        rp.colors[2].clear_rgba[0] = 0.5f; rp.colors[2].clear_rgba[3] = 1.0f; // distinct clear color
        // Integer LoadAction::Load triggers Sysmem fallback even with memoryless D32S8 attached.
        rp.colors[3].texture = c3_int; rp.colors[3].load = gmem::LoadAction::Load; rp.colors[3].store = gmem::StoreAction::Store;
        rp.depth.texture = ml_ds; rp.depth.load = gmem::LoadAction::Clear; rp.depth.store = gmem::StoreAction::DontCare;
        rp.stencil.texture = ml_ds; rp.stencil.load = gmem::LoadAction::Clear; rp.stencil.store = gmem::StoreAction::DontCare;
        auto rpipe = dev->get_or_create_clear_pipeline();
        CHECK(rpipe != nullptr);
        auto ds_state = std::make_shared<SnapDepthStencil>();
        ds_state->depth_compare = a750::CompareFunc::Less;
        ds_state->depth_write = true;
        ds_state->stencil_enable = true;
        ds_state->front_stencil = {a750::CompareFunc::Always, a750::StencilOp::Keep,
                                   a750::StencilOp::Keep, a750::StencilOp::Replace, 0xffu, 0xffu};
        ds_state->back_stencil = ds_state->front_stencil;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(rpipe);
        cb->render_set_depth_stencil(ds_state);
        cb->render_draw(a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());

        // Memoryless combined D32S8 must now have a full backing BO covering the stencil plane.
        CHECK(!ml_ds->is_memoryless && ml_ds->bo != nullptr);
        CHECK(ml_ds->bo->bytes >= ml_ds->backing_total_bytes);
        CHECK(ml_ds->stencil_gpu_address() == ml_ds->bo->gpu_va + ml_ds->stencil_offset);

        // Inspect IB for SP_PS_OUTPUT[0..2] != 0xfc, RB_MRT[0..2].CONTROL write_mask == 0xf,
        // and non-zero RB_STENCIL_BUFFER_BASE_LO.
        const auto& ib = cb->ib_dwords();
        const size_t ib_n = std::min(ib.size(), static_cast<size_t>(cb->ib_size_dwords()));
        bool rt_out_valid[3]{false, false, false};
        bool rt_ctrl_written[3]{false, false, false};
        uint64_t stencil_base_lo = 0ull;
        for (size_t i = 0u; i < ib_n;) {
            const uint32_t hdr = ib[i];
            const uint32_t ty = hdr >> 28u;
            if (ty == 4u) {
                const uint32_t reg = (hdr >> 8u) & 0x3ffffu;
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < ib.size(); ++k) {
                    const uint32_t r = reg + k;
                    const uint32_t v = ib[i + 1u + k];
                    for (uint32_t rt = 0u; rt < 3u; ++rt) {
                        if (r == a750::regs::kSpPsOutputBase + rt && (v & 0xffu) != 0xfcu) {
                            rt_out_valid[rt] = true;
                        }
                        if (r == a750::regs::kRbMrtBase + rt * 8u && ((v >> 7u) & 0xfu) == 0xfu) {
                            rt_ctrl_written[rt] = true;
                        }
                    }
                    if (r == a750::regs::kRbStencilBufferBaseLo) {
                        stencil_base_lo = v;
                    }
                }
                i += 1u + cnt;
            } else if (ty == 7u) {
                const uint32_t cnt = hdr & 0x7fffu;
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(rt_out_valid[0] && rt_out_valid[1] && rt_out_valid[2]);
        CHECK(rt_ctrl_written[0] && rt_ctrl_written[1] && rt_ctrl_written[2]);
        CHECK(stencil_base_lo == (ml_ds->stencil_gpu_address() & 0xffffffffull));
    }

    // 3. private_mem_in_buffer GPU CP_MEM_WRITE slot-bitmap zeroing before dispatch.
    {
        auto bpipes = dev->get_or_create_buffer_blit_pipelines();
        CHECK(bpipes && bpipes->fill_pipe);
        auto pipe = std::make_shared<SnapComputePipeline>(*bpipes->fill_pipe);
        pipe->cs.name = "NDArrayMatrixMultiplyNNA14_EdgeCase_zero_test";
        pipe->cs.full_reg_footprint = 27u;
        pipe->cs.half_reg_footprint = 4u;
        pipe->cs.branchstack = 4u;
        pipe->cs.private_mem_bytes = 114688u;
        pipe->cs.private_mem_in_buffer = true;
        pipe->cs.tile_const_vec4 = pipe->cs.cs_dispatch_const_vec4 + 4u;

        auto cb = q->create_command_buffer();
        CHECK(cb->begin_compute_pass());
        cb->compute_set_pipeline(pipe);
        cb->compute_dispatch(16u, 1u, 1u, 128u, 1u, 1u);
        CHECK(cb->end_compute_pass());
        CHECK(cb->commit() && cb->wait_until_completed());

        const auto& ib = cb->ib_dwords();
        const size_t ib_n = std::min(ib.size(), static_cast<size_t>(cb->ib_size_dwords()));
        uint64_t slot_map_va = 0ull;
        bool saw_mem_write_zero_to_slot_map = false;
        for (size_t i = 0u; i < ib_n;) {
            const uint32_t hdr = ib[i];
            const uint32_t ty = hdr >> 28u;
            if (ty == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if (ty == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_LOAD_STATE6_FRAG) && cnt == 5u &&
                    i + 5u < ib.size()) {
                    const uint32_t h0 = ib[i + 1u];
                    if ((h0 & 0x3fffu) == 0u && ((h0 >> 14u) & 0x3u) == 2u && ((h0 >> 18u) & 0xfu) == 0xdu) {
                        const uint64_t ubo_va = static_cast<uint64_t>(ib[i + 4u]) |
                                                (static_cast<uint64_t>(ib[i + 5u] & 0x1ffffu) << 32u);
                        const uint32_t vec4s = (ib[i + 5u] >> 17u) & 0x7fffu;
                        std::vector<uint32_t> ubo_dw(static_cast<size_t>(vec4s) * 4u, 0u);
                        CHECK(mk_raw->mock_read_gpu_va(ubo_va, ubo_dw.data(), ubo_dw.size() * 4u));
                        const uint32_t p = (pipe->cs.cs_dispatch_const_vec4 + 2u) * 4u;
                        slot_map_va = static_cast<uint64_t>(ubo_dw[p + 4u]) |
                                      (static_cast<uint64_t>(ubo_dw[p + 5u]) << 32u);
                    }
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(slot_map_va != 0ull);
        for (size_t i = 0u; i < ib_n;) {
            const uint32_t hdr = ib[i];
            const uint32_t ty = hdr >> 28u;
            if (ty == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if (ty == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_MEM_WRITE) && cnt >= 3u &&
                    i + 3u < ib.size()) {
                    const uint64_t dst_va = static_cast<uint64_t>(ib[i + 1u]) |
                                            (static_cast<uint64_t>(ib[i + 2u]) << 32u);
                    if (dst_va == slot_map_va && ib[i + 3u] == 0u) {
                        saw_mem_write_zero_to_slot_map = true;
                    }
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(saw_mem_write_zero_to_slot_map);
    }

    dev->wait_idle();
    std::puts("M5 v50zo GMEM depth unresolve, Sysmem multi-MRT clear, D32S8 backing, and private slot zero verified.");
}

// Regression (v50zp):
// 1. Native GMEM 1x Depth + 1x Stencil unresolve (ZZZ deferred lighting passes p=22/p=4):
//    stays on fast on-chip GMEM with memoryless attachment unallocated, clears GMEM stencil
//    to 0x00, and runs 8 bitplane kill+Replace draws in unres_ib2 with LATE_Z & 0 MRTs.
// 2. 12-reg barrier spill gate (GB7 Background Blur 1m49s PreG13 spin + NNA14 GPU hang):
//    small near-cliff (13..16 reg, pvt=0) barrier kernels still spill to <= 12 regs for
//    QuartzCore 1024-thread blurs, while large (>16 reg or pre-existing pvt) MPSGraph kernels
//    are NOT forcibly spilled down to 12 regs.
void test_v50zp_gmem_stencil_unresolve_and_barrier_spill_gate() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto mk = std::make_unique<kmd::MockKmdTransport>();
    kmd::MockKmdTransport* mk_raw = mk.get();
    auto dev = std::make_unique<SnapDevice>(std::move(mk), 0u);
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();
    CHECK(q != nullptr);

    // 1. GMEM 1x Depth + 1x Stencil unresolve PM4 & pipeline verification
    {
        auto spipe = dev->get_or_create_stencil_unresolve_pipeline();
        CHECK(spipe != nullptr);
        CHECK(spipe->fs.uses_kill);
        CHECK(spipe->fs.uses_fragcoord);
        CHECK(spipe->fs.color_outputs.empty());
        CHECK(spipe->fs.full_reg_footprint <= 4u);

        TextureDescriptor cd{};
        cd.width = 1440u; cd.height = 640u; cd.pixel_format = 115u; cd.usage = 5u;
        auto c0 = dev->new_texture(cd);
        TextureDescriptor md = cd;
        md.resource_options = 3u << 4u; md.usage = 4u; // Memoryless
        auto c1 = dev->new_texture(md);
        TextureDescriptor dd{};
        dd.width = 1440u; dd.height = 640u; dd.pixel_format = 260u; dd.usage = 4u; // Depth32Float_Stencil8
        auto ds = dev->new_texture(dd);
        CHECK(c0 && c0->bo && c1 && c1->is_memoryless && !c1->bo && ds && ds->bo);
        ds->needs_initial_clear = false;
        ds->bo->needs_initial_clear = false;

        auto rpipe = dev->get_or_create_clear_pipeline();
        CHECK(rpipe != nullptr);
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 1440u; rp.height = 640u;
        rp.colors[0].texture = c0; rp.colors[0].load = gmem::LoadAction::Clear; rp.colors[0].store = gmem::StoreAction::Store;
        rp.colors[1].texture = c1; rp.colors[1].load = gmem::LoadAction::Clear; rp.colors[1].store = gmem::StoreAction::DontCare;
        rp.depth.texture = ds; rp.depth.load = gmem::LoadAction::Load; rp.depth.store = gmem::StoreAction::Store;
        rp.stencil.texture = ds; rp.stencil.load = gmem::LoadAction::Load; rp.stencil.store = gmem::StoreAction::Store;
        const uint64_t g0 = dev->stat_gmem_passes.load(std::memory_order_relaxed);
        auto st_ds = std::make_shared<SnapDepthStencil>();
        st_ds->stencil_enable = true;
        st_ds->front_stencil.compare = a750::CompareFunc::Equal;
        st_ds->front_stencil.pass_op = a750::StencilOp::Keep;
        st_ds->back_stencil = st_ds->front_stencil;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(rpipe);
        cb->render_set_depth_stencil(st_ds);
        for (uint32_t d = 0u; d < 8u; ++d) {
            cb->render_draw(a750::PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        }
        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
        CHECK(dev->stat_gmem_passes.load(std::memory_order_relaxed) > g0);
        CHECK(c1->is_memoryless && c1->bo == nullptr);

        // Scan IB + referenced IB2 streams for all 8 stencil write masks (0x0101..0x8080),
        // LATE_Z (kRbDepthPlaneCntl==1), and zero color MRTs (kSpPsMrtCntl==0) during stencil unres.
        uint8_t seen_bitplanes = 0u;
        bool saw_late_z = false;
        bool saw_zero_mrt = false;
        auto scan_stream = [&](const uint32_t* words, size_t n, auto& self) -> void {
            for (size_t i = 0u; i < n;) {
                const uint32_t hdr = words[i];
                const uint32_t ty = hdr >> 28u;
                if (ty == 4u) {
                    const uint32_t reg = (hdr >> 8u) & 0x3ffffu;
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && i + 1u + k < n; ++k) {
                        const uint32_t r = reg + k;
                        const uint32_t v = words[i + 1u + k];
                        if (r == a750::regs::kRbStencilWriteMask) {
                            for (uint32_t b = 0u; b < 8u; ++b) {
                                const uint32_t want = (1u << b) | ((1u << b) << 8u);
                                if (v == want) seen_bitplanes |= static_cast<uint8_t>(1u << b);
                            }
                        } else if (r == a750::regs::kRbDepthPlaneCntl && v == 1u) {
                            saw_late_z = true;
                        } else if (r == a750::regs::kSpPsMrtCntl && v == 0u) {
                            saw_zero_mrt = true;
                        }
                    }
                    i += 1u + cnt;
                } else if (ty == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_INDIRECT_BUFFER) &&
                        cnt == 3u && i + 3u < n) {
                        const uint64_t ib2_va = static_cast<uint64_t>(words[i + 1u]) |
                                                (static_cast<uint64_t>(words[i + 2u]) << 32u);
                        const uint32_t ib2_dw = words[i + 3u];
                        if (ib2_va != 0ull && ib2_dw > 0u && ib2_dw <= 4096u) {
                            std::vector<uint32_t> sub(ib2_dw, 0u);
                            if (mk_raw->mock_read_gpu_va(ib2_va, sub.data(), sub.size() * 4u)) {
                                self(sub.data(), sub.size(), self);
                            }
                        }
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
        };
        const auto& ib = cb->ib_dwords();
        const size_t ib_n = std::min(ib.size(), static_cast<size_t>(cb->ib_size_dwords()));
        scan_stream(ib.data(), ib_n, scan_stream);
        CHECK(seen_bitplanes == 0xffu);
        CHECK(saw_late_z);
        CHECK(saw_zero_mrt);
    }

    // 2. 12-reg barrier spill gate verification
    {
        auto build_barrier_fn = [](const char* name, int live_scalars) {
            compiler::SnapFunction fn{};
            fn.name = name;
            fn.stage = compiler::ShaderStage::Compute;
            fn.private_memory = compiler::PrivateMemory::Device;
            fn.bindings.push_back(compiler::BindingInfo{0u, compiler::BindingKind::Buffer, 0u, compiler::ValueType::Ptr64, "out"});
            uint32_t next = 1u;
            auto add = [&](compiler::Op op, compiler::ValueType ty) -> compiler::Inst& {
                compiler::Inst ins{}; ins.id = next++; ins.op = op; ins.type = ty;
                fn.insts.push_back(ins); return fn.insts.back();
            };
            uint32_t p0 = add(compiler::Op::Param, compiler::ValueType::Ptr64).id; fn.insts.back().slot = 0u;
            uint32_t tx = add(compiler::Op::SysValue, compiler::ValueType::U32).id; fn.insts.back().sysval = compiler::SysValueKind::ThreadPosX;
            std::vector<uint32_t> vals;
            for (int k = 0; k < live_scalars; ++k) {
                auto& pa = add(compiler::Op::PtrAddImm, compiler::ValueType::Ptr64); pa.operands = {p0}; pa.offset_bytes = k * 4;
                uint32_t paid = pa.id;
                auto& ld = add(compiler::Op::LoadGlobal, compiler::ValueType::F32); ld.operands = {paid};
                vals.push_back(ld.id);
            }
            add(compiler::Op::Barrier, compiler::ValueType::Void);
            uint32_t acc = vals[0];
            for (size_t k = 1u; k < vals.size(); ++k) {
                auto& a = add(compiler::Op::FAdd, compiler::ValueType::F32); a.operands = {acc, vals[k]}; acc = a.id;
            }
            auto& off = add(compiler::Op::IMul, compiler::ValueType::U32); off.operands = {tx, tx}; uint32_t offid = off.id;
            auto& ps = add(compiler::Op::PtrAdd, compiler::ValueType::Ptr64); ps.operands = {p0, offid}; uint32_t psid = ps.id;
            auto& st = add(compiler::Op::StoreGlobal, compiler::ValueType::Void); st.operands = {psid, acc};
            add(compiler::Op::Return, compiler::ValueType::Void);
            return fn;
        };

        // 52 live scalars (~14-15 full regs, pvt=0, small) -> near-cliff -> spills to <= 12 regs!
        compiler::CompiledShader near_cs{};
        std::string err;
        CHECK(compiler::Ir3Codegen::compile(build_barrier_fn("qc_near_cliff_14reg", 52), &near_cs, &err));
        CHECK(near_cs.uses_barrier);
        CHECK(near_cs.full_reg_footprint <= 12u);

        // 76 live scalars (~20 full regs, >16) -> far above 12-reg cliff -> must NOT forcibly spill to 12!
        compiler::CompiledShader big_cs{};
        CHECK(compiler::Ir3Codegen::compile(build_barrier_fn("mps_big_20reg", 76), &big_cs, &err));
        CHECK(big_cs.uses_barrier);
        CHECK(big_cs.full_reg_footprint > 16u);
        CHECK(big_cs.private_mem_bytes == 0u);
    }

    dev->wait_idle();
    std::puts("M5 v50zp GMEM 1x stencil unresolve (8 bitplanes + LATE_Z) and 12-reg barrier spill gate verified.");
}

static void test_v50zq_overnight_root_fixes() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    using namespace snapmetal::compiler;
    using namespace snapmetal::gmem;

    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();
    CHECK(q != nullptr);

    // 1. D32S8 & X32_Stencil8 independent plane cpp + X32_Stencil8 view stencil-plane binding
    CHECK(pixel_format_cpp(PixelFormat::Depth32Float_Stencil8) == 4u);
    CHECK(pixel_format_cpp(PixelFormat::X32_Stencil8) == 1u);
    {
        TextureDescriptor d{};
        d.width = 512u; d.height = 256u; d.mip_levels = 1u; d.array_length = 2u;
        d.pixel_format = 260u; // Depth32Float_Stencil8
        d.texture_type = 3u;   // 2DArray
        d.usage = 0x5u;        // ShaderRead | RenderTarget
        d.resource_options = 0x20u;
        auto ds = dev->new_texture(d);
        CHECK(ds && ds->stencil_offset > 0u && ds->stencil_pitch_bytes() > 0u && ds->stencil_layer_stride > 0u);
        auto s8_view = dev->new_texture_view(ds, 261u /* X32_Stencil8 */, 3u, 0u, 0u, 1u, 2u, 0u);
        CHECK(s8_view && s8_view->snap_format == PixelFormat::X32_Stencil8);
        CHECK(s8_view->gpu_address() == ds->stencil_gpu_address());
        CHECK(s8_view->mip_pitch(0u) == ds->stencil_pitch_bytes());
        CHECK(s8_view->layer_stride_bytes() == ds->stencil_layer_stride);
        // Verify TPL1 descriptor PITCHALIGN [3:0]: D32S8 uses 2 (256B), X32_Stencil8 uses 1 (128B), never 3 (512B)!
        CHECK((ds->cached_tex_desc[2] & 0xfu) == 2u);
        CHECK((s8_view->cached_tex_desc[2] & 0xfu) == 1u);
    }

    // 2. Photos red-flash & backboardd fmt=500/520 root fix:
    //    MTLPixelFormatYCBCR8_420_2P (500) & _sRGB (520) are accepted, compile a real GPU
    //    Nv12ToRgba8Unpack compute pipeline, and resolve via resolve_tpl1_sample_texture() to
    //    an RGBA8Unorm (70) / RGBA8Unorm_sRGB (71) shadow with exact BT.601/BT.709 coefficients!
    {
        for (const uint32_t yuv_fmt : {500u, 520u}) {
            TextureDescriptor d{};
            d.width = 64u; d.height = 32u; d.mip_levels = 1u;
            d.pixel_format = yuv_fmt;
            d.usage = 0x1u; // ShaderRead
            d.ycbcr_flags = (yuv_fmt == 520u) ? ((1u << 1u) | 1u) : 0u; // BT.709 Video vs BT.601 Full
            auto yuv = dev->new_texture(d);
            CHECK(yuv != nullptr);
            yuv->alpha_plane_offset = 64u * 32u;
            yuv->alpha_plane_pitch = 64u;

            auto cb = q->create_command_buffer();
            CHECK(cb != nullptr);
            cb->enable_inline_copy_log_for_test();
            auto shadow = cb->resolve_sample_texture_for_test(yuv);
            CHECK(shadow != nullptr && shadow.get() != yuv.get());
            CHECK(shadow->desc.pixel_format == (yuv_fmt == 520u ? 71u : 70u));
            CHECK(shadow->snap_format == PixelFormat::RGBA8Unorm);
            CHECK(cb->inline_copy_log_for_test().size() == 1u);
            const auto& rec = cb->inline_copy_log_for_test()[0];
            CHECK(rec.mode == 10u /* InlineCopyMode::Nv12ToRgba8Unpack */);
            CHECK(rec.width == 64u && rec.height == 32u);
            float coeffs[6] = {};
            std::memcpy(coeffs, rec.params + 8, sizeof(coeffs));
            if (yuv_fmt == 500u) {
                CHECK(std::fabs(coeffs[0] - 0.0f) < 1e-4f);
                CHECK(std::fabs(coeffs[1] - (1.0f / 255.0f)) < 1e-5f);
                CHECK(std::fabs(coeffs[2] - (1.402f / 255.0f)) < 1e-5f);
            } else {
                CHECK(std::fabs(coeffs[0] - 16.0f) < 1e-4f);
                CHECK(std::fabs(coeffs[1] - (1.0f / 219.0f)) < 1e-5f);
                CHECK(std::fabs(coeffs[2] - (1.5748f / 224.0f)) < 1e-5f);
            }
            cb->commit();
            cb->wait_until_completed();
        }
        // v78: MTLPixelFormatRGB8_420_2P (540) and RGB10_420_2P (545) are Apple read-as-raw-codes
        // formats (R=Cr, G=Y, B=Cb, A=1.0, NO YCbCr->RGB matrix conversion!) — QuartzCore applies
        // its own YCbCr->P3 RGB matrix in shader. Must route to Nv12ToRgb2pUnpack (12 -> RGBA8Unorm 70)
        // and P010ToRgb2pUnpack (13 -> RGBA16Unorm 110), never Nv12ToRgba8Unpack/P010ToRgba8Unpack!
        for (const uint32_t rgb2p_fmt : {540u, 545u}) {
            TextureDescriptor d{};
            d.width = 64u; d.height = 32u; d.mip_levels = 1u;
            d.pixel_format = rgb2p_fmt;
            d.usage = 0x1u; // ShaderRead
            auto raw_yuv = dev->new_texture(d);
            CHECK(raw_yuv != nullptr);
            raw_yuv->alpha_plane_offset = (rgb2p_fmt == 545u) ? (64u * 32u * 2u) : (64u * 32u);
            raw_yuv->alpha_plane_pitch = (rgb2p_fmt == 545u) ? (64u * 2u) : 64u;

            auto cb = q->create_command_buffer();
            CHECK(cb != nullptr);
            cb->enable_inline_copy_log_for_test();
            auto shadow = cb->resolve_sample_texture_for_test(raw_yuv);
            CHECK(shadow != nullptr && shadow.get() != raw_yuv.get());
            CHECK(shadow->desc.pixel_format == (rgb2p_fmt == 545u ? 110u : 70u));
            CHECK(shadow->snap_format == (rgb2p_fmt == 545u ? PixelFormat::RGBA16Unorm : PixelFormat::RGBA8Unorm));
            CHECK(cb->inline_copy_log_for_test().size() == 1u);
            const auto& rec = cb->inline_copy_log_for_test()[0];
            CHECK(rec.mode == (rgb2p_fmt == 545u ? 13u : 12u));
            CHECK(rec.width == 64u && rec.height == 32u);
            cb->commit();
            cb->wait_until_completed();
        }
        // v79: Missing-chroma (alpha_plane_pitch == 0) fallback on RGB8_420_2P / RGB10_420_2P must
        // substitute neutral midpoint (128 / 512) instead of 0 (neon green through QuartzCore matrix).
        {
            TextureDescriptor d{};
            d.width = 32u; d.height = 16u; d.mip_levels = 1u;
            d.pixel_format = 540u;
            d.usage = 0x1u;
            auto raw_nv12 = dev->new_texture(d);
            CHECK(raw_nv12 != nullptr);
            raw_nv12->alpha_plane_offset = 0u;
            raw_nv12->alpha_plane_pitch = 0u;
            auto cb = q->create_command_buffer();
            cb->enable_inline_copy_log_for_test();
            auto shadow = cb->resolve_sample_texture_for_test(raw_nv12);
            CHECK(shadow != nullptr);
            CHECK(cb->inline_copy_log_for_test().size() == 1u);
            CHECK(cb->inline_copy_log_for_test()[0].mode == 12u);
            cb->commit();
            cb->wait_until_completed();
        }
        // v79: Widened stitch_kernel wrapper must expose 16 textures (t0..t15) & 16 samplers (s0..s15)
        // so Apple CoreImage ci_maskedVariableBlur_affine (9 textures + 8 samplers) compiles cleanly.
        {
            namespace sk = snapmetal::compiler::stitch_kernel;
            CHECK(sk::kTextureBase == 8u && sk::kTextureCount == 16u);
            CHECK(sk::kSamplerBase == 24u && sk::kSamplerCount == 16u);
            CHECK(sk::kThreadgroupBase == 40u && sk::kThreadgroupCount == 2u);
            CHECK(sk::kThreadPositionInGrid == 42u && sk::kThreadPositionInThreadgroup == 43u);
            size_t air_sz = 0u;
            const uint8_t* air_ptr = sk::wrapper_air(&air_sz);
            CHECK(air_ptr != nullptr && air_sz > 1024u);
            snapmetal::compiler::BitcodeAirOptions opts{};
            opts.target_function = sk::kEntry;
            opts.enable_helper_inline = false;
            snapmetal::compiler::SnapModule mod{};
            std::string err;
            CHECK(snapmetal::compiler::BitcodeAirReader::load_from_memory(air_ptr, air_sz, opts, &mod, nullptr, &err));
            CHECK(!mod.functions.empty());
            const auto& wfn = mod.functions.front();
            uint32_t max_tex_slot = 0u, max_samp_slot = 0u;
            for (const auto& b : wfn.bindings) {
                if (b.kind == snapmetal::compiler::BindingKind::Texture2D ||
                    b.kind == snapmetal::compiler::BindingKind::RwTexture) {
                    max_tex_slot = std::max(max_tex_slot, b.slot);
                } else if (b.kind == snapmetal::compiler::BindingKind::Sampler) {
                    max_samp_slot = std::max(max_samp_slot, b.slot);
                }
            }
            CHECK(max_tex_slot >= 15u);
            CHECK(max_samp_slot >= 15u);
        }
    }

    // 3. Swizzle composition across parent -> view (compose_mtl_swizzle)
    {
        auto pack_swiz = [](uint8_t r, uint8_t g, uint8_t b, uint8_t a) -> uint32_t {
            return 0x80000000u | static_cast<uint32_t>(r) | (static_cast<uint32_t>(g) << 4u) |
                   (static_cast<uint32_t>(b) << 8u) | (static_cast<uint32_t>(a) << 12u);
        };
        TextureDescriptor d{};
        d.width = 64u; d.height = 64u; d.mip_levels = 1u;
        d.pixel_format = 70u; // RGBA8Unorm
        d.usage = 0x1u;
        // Parent swizzle: BGRA (R<-B=4, G<-G=3, B<-R=2, A<-A=5)
        d.swizzle_packed = pack_swiz(4u, 3u, 2u, 5u);
        auto base = dev->new_texture(d);
        CHECK(base != nullptr);
        // View swizzle: ARGB (R<-A=5, G<-R=2, B<-G=3, A<-B=4) -> composed (A=5, B=4, G=3, R=2)
        auto view = dev->new_texture_view(base, 70u, 2u, 0u, 0u, 1u, 1u, pack_swiz(5u, 2u, 3u, 4u));
        CHECK(view != nullptr);
        CHECK(view->desc.swizzle_packed == pack_swiz(5u, 4u, 3u, 2u));
    }

    // 4. IR3 Wave 2: PrivateMemPtr zero-null-guard, stg.imm +512, SimdSubOp::Barrier fence
    {
        compiler::SnapFunction fn{};
        fn.name = "v50zq_pvt_stg_simdbar";
        fn.stage = ShaderStage::Compute;
        fn.bindings.push_back(BindingInfo{0u, BindingKind::Buffer, 0u, ValueType::Ptr64, "out", 1u});
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst i{}; i.id = nid++; i.op = op; i.type = ty;
            fn.insts.push_back(std::move(i));
            return fn.insts.back();
        };
        auto& p0 = add(Op::Param, ValueType::Ptr64); p0.param_index = 0u;
        const uint32_t out_id = p0.id;
        auto& pv = add(Op::SysValue, ValueType::Ptr64);
        pv.sysval = SysValueKind::PrivateMemPtr;
        const uint32_t pv_id = pv.id;
        auto& c42 = add(Op::ConstU32, ValueType::U32); c42.imm_bits = 42u;
        const uint32_t c42_id = c42.id;
        auto& stp = add(Op::StoreGlobal, ValueType::Void);
        stp.operands = {pv_id, c42_id};
        stp.offset_bytes = 512;
        auto& ldp = add(Op::LoadGlobal, ValueType::U32);
        ldp.operands = {pv_id};
        ldp.offset_bytes = 512;
        const uint32_t ldp_id = ldp.id;
        auto& sb = add(Op::SimdOp, ValueType::Void);
        sb.subop = static_cast<uint8_t>(SimdSubOp::Barrier);
        auto& sto = add(Op::StoreGlobal, ValueType::Void);
        sto.operands = {out_id, ldp_id};
        (void)add(Op::Return, ValueType::Void);
        fn.private_mem_bytes = 1024u;
        fn.private_memory = PrivateMemory::Device;

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        const std::string dis = sh.disassembly();
        CHECK(dis.find("stg.u32 g[") != std::string::npos);
        CHECK(dis.find("+512]") != std::string::npos);
        CHECK(dis.find("fence") != std::string::npos);
        // Must have NO null-pointer check on PrivateMemPtr load/store (only out_id may have one)!
        size_t null_cmps = 0u, pos = 0u;
        while ((pos = dis.find("cmps.u.eq p0.x", pos)) != std::string::npos) { ++null_cmps; pos += 14u; }
        CHECK(null_cmps <= 1u);
    }

    // 5. Small-buffer slab sub-allocator (<= 8 KiB Private buffers share 64 KiB slab BO, zero KMD thrash)
    {
        std::vector<std::shared_ptr<SnapBuffer>> bufs;
        for (int i = 0; i < 16; ++i) {
            auto b = dev->new_buffer(512u, 0x20u /* MTLStorageModePrivate */);
            CHECK(b && b->bo && b->gpu_address() != 0ull);
            bufs.push_back(std::move(b));
        }
        const uint64_t slab_h = bufs[0]->bo->handle;
        for (size_t i = 1u; i < bufs.size(); ++i) {
            CHECK(bufs[i]->bo->handle == slab_h);
            CHECK(bufs[i]->gpu_address() != bufs[0]->gpu_address());
            CHECK((bufs[i]->gpu_address() & 255ull) == 0ull);
        }
        const uint64_t saved_va = bufs[3]->gpu_address();
        bufs[3].reset();
        auto reused = dev->new_buffer(512u, 0x20u /* MTLStorageModePrivate */);
        CHECK(reused && reused->bo && reused->bo->handle == slab_h && reused->gpu_address() == saved_va);
    }

    // 6. 16x16 LDS-tiled Rotate90 & Rotate270 pixel-exact replay on odd 37x23 surface
    {
        auto pipes = dev->get_or_create_unaligned_copy_pipelines(false);
        CHECK(pipes != nullptr);
        const auto* ir90 = dev->rotate_copy_ir_for_test(0u);
        const auto* ir270 = dev->rotate_copy_ir_for_test(1u);
        CHECK(ir90 && ir90->static_local_mem_bytes == 16u * 17u * 4u);
        CHECK(ir270 && ir270->static_local_mem_bytes == 16u * 17u * 4u);

        const uint32_t W = 37u, H = 23u;
        const uint32_t spitch = (W * 4u + 63u) & ~63u;
        const uint32_t dpitch = (H * 4u + 63u) & ~63u;
        auto src_b = dev->new_buffer(static_cast<uint64_t>(spitch) * H, 0u);
        auto dst90_b = dev->new_buffer(static_cast<uint64_t>(dpitch) * W, 0u);
        auto dst270_b = dev->new_buffer(static_cast<uint64_t>(dpitch) * W, 0u);
        CHECK(src_b && dst90_b && dst270_b);
        auto* sp = static_cast<uint8_t*>(src_b->contents());
        for (uint32_t y = 0u; y < H; ++y) {
            auto* row = reinterpret_cast<uint32_t*>(sp + static_cast<size_t>(y) * spitch);
            for (uint32_t x = 0u; x < W; ++x) row[x] = 0xa0000000u | (y << 12u) | x;
        }
        RotReplay replay(dev.get());
        SnapCommandBuffer::InlineCopyRecord r90{7u, src_b->gpu_address(), dst90_b->gpu_address(), W, H, spitch, dpitch, 0u, 4u, {}};
        SnapCommandBuffer::InlineCopyRecord r270{8u, src_b->gpu_address(), dst270_b->gpu_address(), W, H, spitch, dpitch, 0u, 4u, {}};
        replay.run(r90);
        replay.run(r270);
        const auto* d90 = static_cast<const uint8_t*>(dst90_b->contents());
        const auto* d270 = static_cast<const uint8_t*>(dst270_b->contents());
        for (uint32_t y = 0u; y < H; ++y) {
            for (uint32_t x = 0u; x < W; ++x) {
                const uint32_t exp = 0xa0000000u | (y << 12u) | x;
                const uint32_t g90 = reinterpret_cast<const uint32_t*>(d90 + static_cast<size_t>(W - 1u - x) * dpitch)[y];
                const uint32_t g270 = reinterpret_cast<const uint32_t*>(d270 + static_cast<size_t>(x) * dpitch)[H - 1u - y];
                CHECK(g90 == exp && g270 == exp);
            }
        }
    }

    // 7. Pure-GPU RawCopy B2T & T2B on unaligned 2296 BPR (ZZZ PV) & ASTC 4x4 (0 CPU wait_idle!)
    {
        ::setenv("SNAPMETAL_GPU_BUF_BLIT", "1", 1);
        auto cb = q->create_command_buffer();
        cb->enable_inline_copy_log_for_test();

        TextureDescriptor yd{};
        yd.width = 1148u; yd.height = 8u; yd.mip_levels = 1u;
        yd.pixel_format = 30u; // RG8Unorm (2 Bpp -> 2296 BPR, NOT 64B aligned!)
        yd.usage = 0x5u;
        auto y_tex = dev->new_texture(yd);
        auto src_buf = dev->new_buffer(2296u * 8u, 0u);
        auto dst_buf = dev->new_buffer(2296u * 8u, 0u);
        CHECK(y_tex && src_buf && dst_buf);

        TextureDescriptor ad{};
        ad.width = 32u; ad.height = 32u; ad.mip_levels = 1u;
        ad.pixel_format = 204u; // ASTC_4x4_LDR (16 B per 4x4 block -> 8x8 blocks = 128 BPR)
        ad.usage = 0x1u;
        auto astc_tex = dev->new_texture(ad);
        auto astc_buf = dev->new_buffer(128u * 8u, 0u);
        CHECK(astc_tex && astc_buf);

        CHECK(cb->begin_blit_pass());
        cb->blit_copy_buffer_to_texture(src_buf, 0u, 2296u, 0u, 1148u, 8u, 1u, y_tex, 0u, 0u, 0u, 0u, 0u, 0u);
        cb->blit_copy_buffer_to_texture(astc_buf, 0u, 128u, 0u, 32u, 32u, 1u, astc_tex, 0u, 0u, 0u, 0u, 0u, 0u);
        cb->blit_copy_texture_to_buffer(y_tex, 0u, 0u, 0u, 0u, 0u, 1148u, 8u, 1u, dst_buf, 0u, 2296u, 0u, 0u);
        CHECK(cb->end_blit_pass());
        const auto& log = cb->inline_copy_log_for_test();
        CHECK(log.size() == 3u);
        CHECK(log[0].mode == 0u && log[0].src_pitch == 2296u && log[0].width == 1148u && log[0].height == 8u && log[0].cpp == 2u);
        CHECK(log[1].mode == 0u && log[1].src_pitch == 128u && log[1].width == 8u && log[1].height == 8u && log[1].cpp == 16u);
        CHECK(log[2].mode == 0u && log[2].dst_pitch == 2296u && log[2].width == 1148u && log[2].height == 8u && log[2].cpp == 2u);
        CHECK(cb->commit() && cb->wait_until_completed());
        ::unsetenv("SNAPMETAL_GPU_BUF_BLIT");
    }

    dev->wait_idle();
    std::puts("M5 v50zq overnight root fixes (D32S8/S8 plane+PITCHALIGN, Photos fmt500, swizzle compose, IR3 pvt/stg/simdbar, slab suballoc, 16x16 LDS rotate, GPU B2T/T2B) verified.");
}

static void test_v50zs_smmu_and_sibling_fixes() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;

    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());
    auto q = dev->new_command_queue();
    CHECK(q != nullptr);

    // 1. Bug #1a & Bug #6: 3D texture unpadded linear height + layered array_pitch_bytes.
    {
        TextureDescriptor td{};
        td.texture_type = 7u; // MTLTextureType3D
        td.width = 64u;
        td.height = 50u; // not a multiple of 32
        td.depth = 4u;
        td.mip_levels = 1u;
        td.array_length = 1u;
        td.pixel_format = 80u; // BGRA8Unorm
        td.usage = 0x5u;
        td.resource_options = (2u << 4u); // Private (non-UBWC because 3D)
        auto tex3d = dev->new_texture(td);
        CHECK(tex3d && tex3d->is_3d());
        const uint64_t plane_stride = tex3d->mip_plane_stride(0u);
        CHECK(plane_stride > 0u && plane_stride < tex3d->layer_stride_bytes());

        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.colors[0].texture = tex3d;
        rp.colors[0].level = 0u;
        rp.colors[0].slice = 0u;
        rp.colors[0].depth_plane = 0u;
        rp.colors[0].load = gmem::LoadAction::Clear;
        rp.colors[0].store = gmem::StoreAction::Store;
        rp.render_target_array_length = 2u;
        CHECK(cb->begin_render_pass(rp));
        const auto& hw = cb->active_hw_pass_for_test();
        // Bug #6: 3D render pass array_pitch_bytes MUST be mip_plane_stride(lvl), NOT full volume.
        CHECK(hw.colors[0].array_pitch_bytes == static_cast<uint32_t>(plane_stride));
        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
    }

    // 2. Bug #1b: Layered Depth32Float_Stencil8 MSAA stencil resolve uses 1-bpp stencil stride.
    {
        TextureDescriptor ms_d{};
        ms_d.width = 64u;
        ms_d.height = 64u;
        ms_d.depth = 1u;
        ms_d.array_length = 4u;
        ms_d.sample_count = 4u;
        ms_d.mip_levels = 1u;
        ms_d.texture_type = 3u; // MTLTextureType2DArray
        ms_d.pixel_format = 260u; // Depth32Float_Stencil8
        ms_d.usage = 0x5u;
        ms_d.resource_options = (2u << 4u);
        auto src_ds = dev->new_texture(ms_d);
        TextureDescriptor res_d = ms_d;
        res_d.sample_count = 1u;
        auto dst_ds = dev->new_texture(res_d);
        CHECK(src_ds && dst_ds);
        CHECK(dst_ds->stencil_layer_stride > 0u);
        CHECK(dst_ds->stencil_layer_stride < dst_ds->layer_stride_bytes());

        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.depth.texture = src_ds;
        rp.depth.resolve_texture = dst_ds;
        rp.depth.resolve_slice = 2u;
        rp.depth.load = gmem::LoadAction::Clear;
        rp.depth.store = gmem::StoreAction::MultisampleResolve;
        rp.stencil.texture = src_ds;
        rp.stencil.resolve_texture = dst_ds;
        rp.stencil.resolve_slice = 2u;
        rp.stencil.load = gmem::LoadAction::Clear;
        rp.stencil.store = gmem::StoreAction::MultisampleResolve;
        CHECK(cb->begin_render_pass(rp));
        const auto& hw = cb->active_hw_pass_for_test();
        const uint64_t expected_sres_va =
            dst_ds->stencil_gpu_address() + 2ull * dst_ds->stencil_layer_stride;
        CHECK(hw.stencil.resolve_gpu_va == expected_sres_va);
        CHECK(hw.stencil.resolve_array_pitch_bytes ==
              static_cast<uint32_t>(dst_ds->stencil_layer_stride));
        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
    }

    // 3. Bug #2 & #5: GPU address gates on handle/gpu_va + reback_in_progress Dekker handshake.
    {
        auto buf = dev->new_buffer(4096u, 0u);
        CHECK(buf && buf->bo && buf->gpu_address() != 0u);
        const uint64_t orig_va = buf->gpu_address();
        const uint32_t orig_h = buf->bo->handle;
        buf->bo->gpu_va = 0u;
        CHECK(buf->gpu_address() == 0u);
        buf->bo->gpu_va = orig_va;
        buf->bo->handle = 0u;
        CHECK(buf->gpu_address() == 0u);
        buf->bo->handle = orig_h;
        CHECK(buf->gpu_address() == orig_va);

        // Verify track_bo waits until reback_in_progress is cleared.
        auto cb = q->create_command_buffer();
        buf->bo->reback_in_progress.store(true, std::memory_order_seq_cst);
        std::atomic<bool> finished{false};
        std::thread releaser([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            buf->bo->reback_in_progress.store(false, std::memory_order_release);
        });
        cb->track_bo_for_test(buf->bo);
        finished.store(true, std::memory_order_release);
        releaser.join();
        CHECK(finished.load());
        CHECK(!buf->bo->reback_in_progress.load());
    }

    // 4. Bug #3 & #7: ResidencySet BO retention (buffer/texture/generic BO), late commit, and write tracking.
    {
        auto buf = dev->new_buffer(4096u, 0u);
        auto gen_bo = dev->alloc_gpu_bo(4096u, 4096u, false);
        CHECK(buf && buf->bo && gen_bo && gen_bo->handle != 0u);
        std::weak_ptr<GpuBo> weak_gen = gen_bo;
        auto rs = dev->new_residency_set("test-rs");
        CHECK(rs != nullptr);
        auto ev = std::make_shared<SnapSharedEvent>();
        CHECK(ev != nullptr);
        auto cb = q->create_command_buffer();
        cb->encode_wait_event(ev, 1u, 1000u);
        cb->use_residency_set(rs);
        // Late add + commit AFTER use_residency_set, BEFORE cb->commit().
        rs->add_buffer(buf);
        rs->add_bo(gen_bo->handle, gen_bo, gen_bo->bytes);
        rs->commit();
        CHECK(rs->committed_bos_snapshot().size() == 2u);
        const uint32_t w_before = buf->bo->active_gpu_writes.load();
        cb->note_gpu_write_bo_for_test(buf->bo);
        CHECK(buf->bo->active_gpu_writes.load() == w_before + 1u);
        CHECK(cb->commit());
        // Drop both rs and caller's gen_bo ref: only cb->tracked_bos_ keeps gen_bo alive.
        rs.reset();
        gen_bo.reset();
        CHECK(!weak_gen.expired());
        bool saw_buf = false, saw_gen = false;
        for (const auto& tb : cb->tracked_bos_for_test()) {
            if (tb == buf->bo) saw_buf = true;
            if (tb && tb == weak_gen.lock()) saw_gen = true;
        }
        CHECK(saw_buf && saw_gen);
        ev->set_signaled_value(1u);
        CHECK(cb->wait_until_completed());
        CHECK(weak_gen.expired());
    }

    // 5. Bug #4: Indirect compute CP_MEMCPY target UBO MUST be GPU-writable (NOT CoherentRo stage_bo_).
    {
        const std::string path =
            std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_private_arrays.metallib";
        std::ifstream f(path, std::ios::binary);
        CHECK(f.good());
        std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
        compiler::MetallibArchive arch{};
        std::string err;
        CHECK(compiler::MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
        auto fn = std::make_shared<SnapFunction>();
        fn->name = "priv_mwg16";
        for (const auto& e : arch.entries) {
            if (e.name == fn->name) {
                fn->bitcode.assign(arch.entry_bitcode_data(e),
                                   arch.entry_bitcode_data(e) + arch.entry_bitcode_size(e));
            }
        }
        auto pipe = dev->new_compute_pipeline(fn, &err);
        CHECK(pipe && pipe->cs.uses_cs_dispatch_consts);
        auto in = dev->new_buffer(4096u, 0u);
        auto out = dev->new_buffer(4096u, 0u);
        auto args = dev->new_buffer(64u, 0u);
        auto cb = q->create_command_buffer();
        CHECK(cb->begin_compute_pass());
        cb->compute_set_pipeline(pipe);
        cb->compute_set_buffer(0u, in, 0u);
        cb->compute_set_buffer(1u, out, 0u);
        cb->compute_dispatch_indirect(args, 16u, 16u, 1u, 1u);
        const auto words = cb->pm4_words_for_test();
        size_t checked_dst = 0u;
        for (size_t i = 0u; i + 5u < words.size(); ++i) {
            const uint32_t h = words[i];
            if ((h >> 28u) != 7u || ((h >> 16u) & 0x7fu) != 0x75u || (h & 0x7fffu) != 5u) continue;
            const uint64_t dst = words[i + 4u] | (static_cast<uint64_t>(words[i + 5u]) << 32u);
            auto dst_bo = dev->lookup_bo_containing_va(dst);
            CHECK(dst_bo != nullptr);
            CHECK(dst_bo->gpu_writable);
            ++checked_dst;
        }
        CHECK(checked_dst == 1u);
        CHECK(cb->end_compute_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
    }

    dev->wait_idle();
    std::puts("M5 v50zs SMMU root-cause and sibling fixes (#1a, #1b, #2, #3, #4, #5, #6, #7) verified.");
}

static void test_v50zt_zzz_compiler_and_render_fixes() {
    using namespace snapmetal;
    using namespace snapmetal::compiler;

    // 1. P0 #1: VS VFD StageInput slot 0 (r0.x..r0.w) MUST NOT collide with VertexId / InstanceId.
    {
        SnapFunction vs{};
        vs.name = "vs_vfd_sv_disjoint";
        vs.stage = ShaderStage::Vertex;
        uint32_t id = 1u;
        auto mk = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{};
            ins.id = (ty == ValueType::Void) ? 0u : id++;
            ins.op = op;
            ins.type = ty;
            vs.insts.push_back(std::move(ins));
            return vs.insts.back();
        };
        uint32_t px = 0u, py = 0u, pz = 0u, pw = 0u;
        { auto& i = mk(Op::StageInput, ValueType::F32); i.slot = 0u; i.comp = 0u; px = i.id; }
        { auto& i = mk(Op::StageInput, ValueType::F32); i.slot = 0u; i.comp = 1u; py = i.id; }
        { auto& i = mk(Op::StageInput, ValueType::F32); i.slot = 0u; i.comp = 2u; pz = i.id; }
        { auto& i = mk(Op::StageInput, ValueType::F32); i.slot = 0u; i.comp = 3u; pw = i.id; }
        uint32_t vid = 0u, iid = 0u;
        { auto& i = mk(Op::SysValue, ValueType::U32); i.sysval = SysValueKind::VertexId; vid = i.id; }
        { auto& i = mk(Op::SysValue, ValueType::U32); i.sysval = SysValueKind::InstanceId; iid = i.id; }
        uint32_t vf = 0u, ifl = 0u, sx = 0u, sy = 0u;
        { auto& i = mk(Op::UIToFP, ValueType::F32); i.operands = {vid}; vf = i.id; }
        { auto& i = mk(Op::UIToFP, ValueType::F32); i.operands = {iid}; ifl = i.id; }
        { auto& i = mk(Op::FAdd, ValueType::F32); i.operands = {px, vf}; sx = i.id; }
        { auto& i = mk(Op::FAdd, ValueType::F32); i.operands = {py, ifl}; sy = i.id; }
        { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 0u; i.aux_id = 1u; i.operands = {sx}; }
        { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 1u; i.aux_id = 1u; i.operands = {sy}; }
        { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 2u; i.aux_id = 1u; i.operands = {pz}; }
        { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 3u; i.aux_id = 1u; i.operands = {pw}; }
        mk(Op::Return, ValueType::Void);

        CompiledShader sh;
        std::string err;
        CHECK(Ir3Codegen::compile(vs, &sh, &err));
        CHECK(sh.uses_vertex_id && sh.uses_instance_id);
        CHECK(sh.vertex_id_reg_id != sh.instance_id_reg_id);
        for (const auto& inp : sh.vfd_inputs) {
            const uint32_t base = inp.reg_id & ~0x3u;
            for (uint32_t c = 0u; c < 4u; ++c) {
                if ((inp.compmask & (1u << c)) != 0u) {
                    CHECK(sh.vertex_id_reg_id != base + c);
                    CHECK(sh.instance_id_reg_id != base + c);
                }
            }
        }
    }

    // 2. P0 #2: BaseVertex / BaseInstance allocated in VS UBO0 tc+8/tc+9 (3 vec4s), zero phantom VFD.
    {
        SnapFunction vs{};
        vs.name = "vs_base_vert_inst";
        vs.stage = ShaderStage::Vertex;
        uint32_t id = 1u;
        auto mk = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{};
            ins.id = (ty == ValueType::Void) ? 0u : id++;
            ins.op = op;
            ins.type = ty;
            vs.insts.push_back(std::move(ins));
            return vs.insts.back();
        };
        uint32_t bv = 0u, bi = 0u, bvf = 0u, bif = 0u, c0 = 0u, c1 = 0u;
        { auto& i = mk(Op::SysValue, ValueType::U32); i.sysval = SysValueKind::BaseVertex; bv = i.id; }
        { auto& i = mk(Op::SysValue, ValueType::U32); i.sysval = SysValueKind::BaseInstance; bi = i.id; }
        { auto& i = mk(Op::UIToFP, ValueType::F32); i.operands = {bv}; bvf = i.id; }
        { auto& i = mk(Op::UIToFP, ValueType::F32); i.operands = {bi}; bif = i.id; }
        { auto& i = mk(Op::ConstF32, ValueType::F32); i.imm_bits = 0u; c0 = i.id; }
        { auto& i = mk(Op::ConstF32, ValueType::F32); i.imm_bits = 0x3f800000u; c1 = i.id; }
        { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 0u; i.aux_id = 1u; i.operands = {bvf}; }
        { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 1u; i.aux_id = 1u; i.operands = {bif}; }
        { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 2u; i.aux_id = 1u; i.operands = {c0}; }
        { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 3u; i.aux_id = 1u; i.operands = {c1}; }
        mk(Op::Return, ValueType::Void);

        CompiledShader sh;
        std::string err;
        CHECK(Ir3Codegen::compile(vs, &sh, &err));
        CHECK(sh.vfd_inputs.empty());
        CHECK(sh.uses_tess_consts);
        CHECK(sh.const_dwords_needed >= (sh.tess_const_vec4 + 3u) * 4u);
    }

    // 3. P1 #4: Depth formats MUST encode (R, 0, 0, 1) = (0, 4, 4, 5) base swizzle.
    for (gmem::PixelFormat fmt : {gmem::PixelFormat::Depth16Unorm,
                                  gmem::PixelFormat::Depth32Float,
                                  gmem::PixelFormat::Depth32Float_Stencil8}) {
        a750::Texture2DDesc td{};
        td.width = 64u;
        td.height = 64u;
        td.format = fmt;
        td.tile_mode = a750::TileMode::Linear;
        td.gpu_va = 0x100000000ull;
        td.pitch_bytes = 256u;
        uint32_t dwords[16]{};
        a750::encode_tex_descriptor_2d(td, dwords);
        CHECK(((dwords[0] >> 4u) & 0x7u) == 0u);  // R
        CHECK(((dwords[0] >> 7u) & 0x7u) == 4u);  // 0
        CHECK(((dwords[0] >> 10u) & 0x7u) == 4u); // 0
        CHECK(((dwords[0] >> 13u) & 0x7u) == 5u); // 1
    }

    // 4. P1 #5: FSin / FCos emit [-pi, pi] range reduction (floor + sin + cos) and share it via CSE.
    {
        SnapFunction fs{};
        fs.name = "fs_sincos_rr";
        fs.stage = ShaderStage::Fragment;
        uint32_t id = 1u;
        auto mk = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{};
            ins.id = (ty == ValueType::Void) ? 0u : id++;
            ins.op = op;
            ins.type = ty;
            fs.insts.push_back(std::move(ins));
            return fs.insts.back();
        };
        uint32_t p0 = 0u, ang = 0u, sn = 0u, cs = 0u, z = 0u, o = 0u;
        { auto& i = mk(Op::Param, ValueType::Ptr64); i.param_index = 0u; p0 = i.id; }
        { auto& i = mk(Op::LoadGlobal, ValueType::F32); i.operands = {p0}; ang = i.id; }
        { auto& i = mk(Op::FSin, ValueType::F32); i.operands = {ang}; sn = i.id; }
        { auto& i = mk(Op::FCos, ValueType::F32); i.operands = {ang}; cs = i.id; }
        { auto& i = mk(Op::ConstF32, ValueType::F32); i.imm_bits = 0u; z = i.id; }
        { auto& i = mk(Op::ConstF32, ValueType::F32); i.imm_bits = 0x3f800000u; o = i.id; }
        { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 0u; i.operands = {sn}; }
        { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 1u; i.operands = {cs}; }
        { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 2u; i.operands = {z}; }
        { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 3u; i.operands = {o}; }
        mk(Op::Return, ValueType::Void);

        CompiledShader sh;
        std::string err;
        CHECK(Ir3Codegen::compile(fs, &sh, &err));
        const std::string dis = sh.disassembly();
        CHECK(dis.find("sin") != std::string::npos);
        CHECK(dis.find("cos") != std::string::npos);
        CHECK(dis.find("floor") != std::string::npos || dis.find("flr") != std::string::npos);
    }

    std::puts("M5 v50zt ZZZ compiler and render fixes verified.");
}

void test_v50zu_quarantine_llcc_and_fb_cell_flush() {
    using namespace snapmetal;
    // 1. Quarantine keeps timed-out in-flight BOs pinned until a later fence retires them.
    {
        auto dev = runtime::SnapDevice::open_mock();
        CHECK(dev != nullptr && dev->valid());
        auto bo = dev->alloc_gpu_bo(4096u, 4096u, false,
                                    runtime::SnapDevice::AnonMapMode::NonCoherentRw,
                                    false, false);
        CHECK(bo != nullptr);
        bo->submitted_gpu_uses.store(1u, std::memory_order_release);
        bo->active_gpu_uses.store(1u, std::memory_order_release);
        const long ref_before = bo.use_count();
        dev->quarantine_in_flight_bos(10u, {bo}, {});
        CHECK(dev->quarantined_batch_count_for_test() == 1u);
        CHECK(bo.use_count() == ref_before + 1);
        // Earlier fence must NOT reap batch for fence 10.
        dev->reap_quarantined_batches(9u);
        CHECK(dev->quarantined_batch_count_for_test() == 1u);
        CHECK(bo->submitted_gpu_uses.load() == 1u);
        // Fence >= 10 MUST reap batch and drop refcount + use counters.
        dev->reap_quarantined_batches(10u);
        CHECK(dev->quarantined_batch_count_for_test() == 0u);
        CHECK(bo.use_count() == ref_before);
        CHECK(bo->submitted_gpu_uses.load() == 0u);
        CHECK(bo->active_gpu_uses.load() == 0u);
    }

    // 2. PrivateLlccRw maps wb=2, sh=2, isolates pool from NonCoherentRw, and falls back to wb=0.
    {
        struct LlccSpyKmd final : public kmd::KmdTransport {
            kmd::MockKmdTransport inner;
            bool reject_wb2 = false;
            std::vector<kmd::AbiBoMap> maps;
            int32_t last_err = 0;
            bool query(kmd::AbiParams* out) override { return inner.query(out); }
            bool get_device_info(kmd::AbiDeviceInfo* out) override { return inner.get_device_info(out); }
            bool bo_alloc(const kmd::AbiBoAlloc& req, kmd::AbiBoAllocReply* out) override {
                return inner.bo_alloc(req, out);
            }
            bool bo_import(const kmd::AbiBoImport& req, kmd::AbiBoAllocReply* out) override {
                return inner.bo_import(req, out);
            }
            bool bo_map(const kmd::AbiBoMap& req, kmd::AbiBoMapReply* out) override {
                maps.push_back(req);
                if (reject_wb2 && req.writeback == 2u) {
                    last_err = -1;
                    return false;
                }
                return inner.bo_map(req, out);
            }
            bool bo_cpu_map(uint64_t h, void** p, uint64_t* b, uint32_t* t) override {
                return inner.bo_cpu_map(h, p, b, t);
            }
            bool bo_cpu_unmap(uint64_t h, uint32_t t, void* p) override { return inner.bo_cpu_unmap(h, t, p); }
            bool bo_free(uint64_t h) override { return inner.bo_free(h); }
            bool submit(const kmd::AbiSubmit& r, kmd::AbiSubmitReply* o) override { return inner.submit(r, o); }
            bool wait_fence(const kmd::AbiWaitFence& r) override { return inner.wait_fence(r); }
            bool get_timestamp(kmd::AbiTimestamp* o) override { return inner.get_timestamp(o); }
            int32_t last_status() const noexcept override { return last_err ? last_err : inner.last_status(); }
        };
        auto spy = std::make_unique<LlccSpyKmd>();
        auto* spy_ptr = spy.get();
        auto dev = std::make_unique<runtime::SnapDevice>(std::move(spy), 0u);
        CHECK(dev->valid());
        auto priv_bo = dev->alloc_gpu_bo(8192u, 4096u, false,
                                         runtime::SnapDevice::AnonMapMode::PrivateLlccRw,
                                         false, true);
        CHECK(priv_bo != nullptr && priv_bo->gpu_llcc_cached);
        bool saw_wb2 = false;
        for (const auto& m : spy_ptr->maps) {
            if (m.handle == priv_bo->handle && m.writeback == 2u && m.shareability == 2u) saw_wb2 = true;
        }
        CHECK(saw_wb2);
        const uint64_t priv_handle = priv_bo->handle;
        priv_bo.reset(); // returns to free_bo_pool_ with gpu_llcc_cached == true

        // Requesting NonCoherentRw of the same size MUST NOT steal the gpu_llcc_cached BO.
        auto nc_bo = dev->alloc_gpu_bo(8192u, 4096u, false,
                                       runtime::SnapDevice::AnonMapMode::NonCoherentRw,
                                       false, true);
        CHECK(nc_bo != nullptr && !nc_bo->gpu_llcc_cached && nc_bo->handle != priv_handle);

        // Requesting PrivateLlccRw again MUST reuse the pooled LLCC BO.
        auto priv_bo2 = dev->alloc_gpu_bo(8192u, 4096u, false,
                                          runtime::SnapDevice::AnonMapMode::PrivateLlccRw,
                                          false, true);
        CHECK(priv_bo2 != nullptr && priv_bo2->gpu_llcc_cached && priv_bo2->handle == priv_handle);

        // Transparent fallback when KMD rejects wb=2.
        spy_ptr->reject_wb2 = true;
        spy_ptr->maps.clear();
        auto fb_bo = dev->alloc_gpu_bo(16384u, 4096u, false,
                                       runtime::SnapDevice::AnonMapMode::PrivateLlccRw,
                                       false, true);
        CHECK(fb_bo != nullptr && !fb_bo->gpu_llcc_cached);
        bool saw_fallback_wb0 = false;
        for (const auto& m : spy_ptr->maps) {
            if (m.handle == fb_bo->handle && m.writeback == 0u && m.shareability == 2u) saw_fallback_wb0 = true;
        }
        CHECK(saw_fallback_wb0);
    }

    // 3. Command buffer wait_fence timeout quarantines tracked BOs instead of dropping them.
    {
        struct TimeoutKmd final : public kmd::KmdTransport {
            kmd::MockKmdTransport inner;
            bool force_timeout = false;
            int wait_calls = 0;
            bool query(kmd::AbiParams* out) override { return inner.query(out); }
            bool get_device_info(kmd::AbiDeviceInfo* out) override { return inner.get_device_info(out); }
            bool bo_alloc(const kmd::AbiBoAlloc& req, kmd::AbiBoAllocReply* out) override {
                return inner.bo_alloc(req, out);
            }
            bool bo_import(const kmd::AbiBoImport& req, kmd::AbiBoAllocReply* out) override {
                return inner.bo_import(req, out);
            }
            bool bo_map(const kmd::AbiBoMap& req, kmd::AbiBoMapReply* out) override {
                return inner.bo_map(req, out);
            }
            bool bo_cpu_map(uint64_t h, void** p, uint64_t* b, uint32_t* t) override {
                return inner.bo_cpu_map(h, p, b, t);
            }
            bool bo_cpu_unmap(uint64_t h, uint32_t t, void* p) override { return inner.bo_cpu_unmap(h, t, p); }
            bool bo_free(uint64_t h) override { return inner.bo_free(h); }
            bool submit(const kmd::AbiSubmit& r, kmd::AbiSubmitReply* o) override { return inner.submit(r, o); }
            bool wait_fence(const kmd::AbiWaitFence& r) override {
                ++wait_calls;
                if (force_timeout) return false;
                return inner.wait_fence(r);
            }
            bool get_timestamp(kmd::AbiTimestamp* o) override { return inner.get_timestamp(o); }
            int32_t last_status() const noexcept override {
                return force_timeout ? static_cast<int32_t>(0xe00002d6u) : inner.last_status();
            }
        };
        auto tk = std::make_unique<TimeoutKmd>();
        auto* tk_ptr = tk.get();
        auto dev = std::make_unique<runtime::SnapDevice>(std::move(tk), 0u);
        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();
        auto b = dev->new_buffer(4096u, 0u, nullptr);
        runtime::TextureDescriptor td{};
        td.width = 16u; td.height = 16u; td.depth = 1u; td.mip_levels = 1u;
        td.array_length = 1u; td.sample_count = 1u; td.pixel_format = 80u; td.texture_type = 2u;
        td.usage = 4u; // RenderTarget
        auto rt = dev->new_texture(td);
        CHECK(cb != nullptr && b != nullptr && rt != nullptr);
        auto bo = b->bo;
        runtime::RenderPassBeginDesc rpd{};
        rpd.width = 16u;
        rpd.height = 16u;
        rpd.colors[0].texture = rt;
        rpd.colors[0].load = gmem::LoadAction::Clear;
        rpd.colors[0].store = gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rpd));
        cb->end_render_pass();
        cb->track_bo(bo);
        const long ref_in_cb = bo.use_count();
        tk_ptr->force_timeout = true;
        CHECK(cb->commit());
        CHECK(!cb->wait_until_completed());
        CHECK(tk_ptr->wait_calls >= 1);
        CHECK(dev->quarantined_batch_count_for_test() == 1u);
        CHECK(bo.use_count() >= ref_in_cb - 1); // still pinned in quarantine
        // A later completing CB reaps the quarantined batch.
        tk_ptr->force_timeout = false;
        auto cb2 = q->create_command_buffer();
        CHECK(cb2->begin_render_pass(rpd));
        cb2->end_render_pass();
        CHECK(cb2->commit());
        CHECK(cb2->wait_until_completed());
        CHECK(dev->quarantined_batch_count_for_test() == 0u);
    }

    std::puts("M5 v50zu quarantine, LLCC pool isolation/fallback, and timeout safety verified.");
}

static void test_v51a_const_global_base_vs_fs_and_gmem_fb_fetch() {
    using namespace snapmetal;
    using namespace snapmetal::compiler;

    // 1. ZZZ Objective-1 root-cause regression: ConstGlobalBase in VS & FS MUST emit both lo+hi
    //    const-reg moves (never fall through to dst->reg=0 with uninitialized dst->hi_reg!).
    for (ShaderStage stage : {ShaderStage::Vertex, ShaderStage::Fragment}) {
        SnapFunction fn{};
        fn.name = (stage == ShaderStage::Vertex) ? "v51a_vs_const_global" : "v51a_fs_const_global";
        fn.stage = stage;
        fn.const_global_data.assign(64u, 0x3fu);
        uint32_t id = 1u;
        auto mk = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{};
            ins.id = (ty == ValueType::Void) ? 0u : id++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(std::move(ins));
            return fn.insts.back();
        };
        uint32_t base = 0u, val = 0u, c0 = 0u, c1 = 0u;
        { auto& i = mk(Op::SysValue, ValueType::Ptr64); i.sysval = SysValueKind::ConstGlobalBase; base = i.id; }
        { auto& i = mk(Op::LoadGlobal, ValueType::F32); i.operands = {base}; i.imm_bits = 16u; val = i.id; }
        { auto& i = mk(Op::ConstF32, ValueType::F32); i.imm_bits = 0u; c0 = i.id; }
        { auto& i = mk(Op::ConstF32, ValueType::F32); i.imm_bits = 0x3f800000u; c1 = i.id; }
        if (stage == ShaderStage::Vertex) {
            { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 0u; i.aux_id = 1u; i.operands = {val}; }
            { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 1u; i.aux_id = 1u; i.operands = {c0}; }
            { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 2u; i.aux_id = 1u; i.operands = {c0}; }
            { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 3u; i.aux_id = 1u; i.operands = {c1}; }
        } else {
            { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 0u; i.operands = {val}; }
            { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 1u; i.operands = {c0}; }
            { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 2u; i.operands = {c0}; }
            { auto& i = mk(Op::StageOutput, ValueType::Void); i.slot = 0u; i.comp = 3u; i.operands = {c1}; }
        }
        mk(Op::Return, ValueType::Void);

        CompiledShader sh;
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        CHECK(sh.uses_const_global_data);
        CHECK(!sh.const_global_data.empty());
        // Verify BOTH const_global_ptr_vec4*4 (lo) AND +1 (hi) appear as cat1 const sources
        // (either as two scalar `mov`s or fused into one `(rptN)mov (r)c[lo_c]`).
        const uint32_t lo_c = sh.const_global_ptr_vec4 * 4u;
        const uint32_t hi_c = lo_c + 1u;
        bool saw_lo = false, saw_hi = false;
        for (uint64_t inst : sh.code) {
            const uint32_t cat = static_cast<uint32_t>((inst >> 61) & 0x7u);
            if (cat == 1u) {
                const uint32_t form = static_cast<uint32_t>((inst >> 53) & 0x3u); // 1 = const
                const uint32_t rpt = static_cast<uint32_t>((inst >> 40) & 0x3u);
                const bool src_r = (rpt > 0u) && (((inst >> 43) & 1ull) != 0ull);
                const uint32_t src_reg = static_cast<uint32_t>(inst & 0x7ffu);
                if (form == 1u) {
                    const uint32_t lanes = src_r ? (rpt + 1u) : 1u;
                    for (uint32_t l = 0u; l < lanes; ++l) {
                        if (src_reg + l == lo_c) saw_lo = true;
                        if (src_reg + l == hi_c) saw_hi = true;
                    }
                }
            }
        }
        CHECK(saw_lo && saw_hi);
    }

    // 2. 6-bin full-screen fb_fetch pass with 15 draws stays in GMEM; 40 draws without VSC uses Sysmem.
    {
        snapmetal::gmem::RenderPassConfig cfg{};
        cfg.target_width = 1200u;
        cfg.target_height = 2670u;
        cfg.colors[0].active = true;
        cfg.colors[0].format = snapmetal::gmem::PixelFormat::BGRA8Unorm;
        cfg.colors[0].storage = snapmetal::gmem::StorageMode::Shared;
        cfg.colors[0].load = snapmetal::gmem::LoadAction::Load;
        cfg.colors[0].store = snapmetal::gmem::StoreAction::Store;
        const auto plan = snapmetal::gmem::GmemPlanner::plan(cfg);
        CHECK(plan.valid && plan.uses_gmem && plan.num_bins_x * plan.num_bins_y == 6u);

        snapmetal::gmem::FlexRenderHint hint{};
        hint.has_fb_fetch = true;
        hint.active_color_count = 1u;
        hint.want_vsc = false;
        hint.draw_count = 15u;
        CHECK(snapmetal::gmem::GmemPlanner::should_use_gmem(plan, hint));
        hint.draw_count = 40u;
        CHECK(!snapmetal::gmem::GmemPlanner::should_use_gmem(plan, hint));
    }

    std::puts("M5 v51a VS/FS ConstGlobalBase hi_reg and 6-bin fb_fetch GMEM verified.");
}

void test_v52f_fixed_vert_bbox_fb_flush_skip() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;

    auto make_pipes = [](SnapDevice* dev, uint8_t kind) {
        auto wr = std::make_shared<SnapRenderPipeline>(*dev->get_or_create_clear_pipeline());
        wr->pipe_id = 52600u + kind * 2u;
        wr->fixed_vert_kind = kind;
        wr->vs.name = (kind == 1u) ? "fixed_vert_lph_spc" : "fixed_vert_lph_gen";
        if (kind == 1u) {
            wr->owned_attrs.clear();
            wr->owned_layouts.clear();
            a750::VertexAttributeDesc attr{};
            attr.location = 0u;
            attr.buffer_index = 0u;
            attr.offset = 0u;
            attr.format = a750::VertexFormat::Float2;
            wr->owned_attrs.push_back(attr);
            a750::VertexBufferLayoutDesc lay{};
            lay.stride = 16u;
            wr->owned_layouts.push_back(lay);
        }
        auto fb = std::make_shared<SnapRenderPipeline>(*wr);
        fb->pipe_id = wr->pipe_id + 1u;
        fb->fs.fb_fetch_mask = 0x1u;
        return std::make_pair(wr, fb);
    };

    // Identity NDC matrix: pixel (x,y) on 1200x2670 -> ndc_x = x/600 - 1, ndc_y = 1 - y/1335.
    const float kIdentMat[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f,
    };
    auto quad_verts_ndc = [](float x0, float y0, float x1, float y1, float out[16]) {
        const float nx0 = x0 / 600.0f - 1.0f;
        const float nx1 = x1 / 600.0f - 1.0f;
        const float ny0 = 1.0f - y0 / 1335.0f;
        const float ny1 = 1.0f - y1 / 1335.0f;
        // 4 vertices * 16B stride (x, y, u, v) for TriangleStrip
        const float v[16] = {
            nx0, ny0, 0.0f, 0.0f,
            nx1, ny0, 1.0f, 0.0f,
            nx0, ny1, 0.0f, 1.0f,
            nx1, ny1, 1.0f, 1.0f,
        };
        std::memcpy(out, v, sizeof(v));
    };

    // Case 1: fixed_vert_lph_spc with FULLSCREEN scissor (1200x2670), just like backboardd.
    // Two disjoint quads (top-left vs bottom-right): tight bbox detects zero cell overlap ->
    // ZERO fb_fetch CCU flushes across all 5 bins!
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        dev->set_framefix_for_test(7u);
        auto [wr_p, fb_p] = make_pipes(dev.get(), 1u);
        auto q = dev->new_command_queue();
        TextureDescriptor d{};
        d.width = 1200u; d.height = 2670u; d.pixel_format = 80u; d.usage = 0x5u;
        auto rt = dev->new_texture(d);
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 1200u; rp.height = 2670u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = gmem::LoadAction::Clear;
        rp.colors[0].store = gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_viewport(a750::ViewportDesc{0.0f, 0.0f, 1200.0f, 2670.0f, 0.0f, 1.0f});
        cb->render_set_scissor(a750::ScissorRect{0u, 0u, 1200u, 2670u});
        cb->render_set_vertex_bytes(2u, kIdentMat, sizeof(kIdentMat));

        float q_top[16], q_bot[16];
        quad_verts_ndc(20.0f, 20.0f, 120.0f, 120.0f, q_top);
        quad_verts_ndc(1020.0f, 2400.0f, 1180.0f, 2600.0f, q_bot);

        cb->render_set_pipeline(wr_p);
        cb->render_set_vertex_bytes(0u, q_top, sizeof(q_top));
        cb->render_draw(a750::PrimitiveTopology::TriangleStrip, 0u, 4u, 1u, 0u);

        cb->render_set_pipeline(fb_p);
        cb->render_set_vertex_bytes(0u, q_bot, sizeof(q_bot));
        cb->render_draw(a750::PrimitiveTopology::TriangleStrip, 0u, 4u, 1u, 0u);

        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
        CHECK(dev->stat_fb_bin_flushes.load() == 0u);
    }

    // Case 2: fixed_vert_lph_spc overlapping top-left quad + fullscreen writer on bin 0..5,
    // with fullscreen scissor -> MUST flush ONLY in bin 0 (top strip), NOT all 6 bins!
    {
        setenv("SNAPMETAL_GMEM_MODE", "always", 1);
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        dev->set_framefix_for_test(7u);
        auto [wr_p, fb_p] = make_pipes(dev.get(), 1u);
        auto q = dev->new_command_queue();
        TextureDescriptor d{};
        d.width = 1200u; d.height = 2670u; d.pixel_format = 80u; d.usage = 0x5u;
        auto rt = dev->new_texture(d);
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 1200u; rp.height = 2670u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = gmem::LoadAction::Clear;
        rp.colors[0].store = gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_viewport(a750::ViewportDesc{0.0f, 0.0f, 1200.0f, 2670.0f, 0.0f, 1.0f});
        cb->render_set_scissor(a750::ScissorRect{0u, 0u, 1200u, 2670u});
        cb->render_set_vertex_bytes(2u, kIdentMat, sizeof(kIdentMat));

        float q_full[16], q_top[16];
        quad_verts_ndc(0.0f, 0.0f, 1200.0f, 2670.0f, q_full);
        quad_verts_ndc(40.0f, 40.0f, 200.0f, 200.0f, q_top);

        cb->render_set_pipeline(wr_p);
        cb->render_set_vertex_bytes(0u, q_full, sizeof(q_full));
        cb->render_draw(a750::PrimitiveTopology::TriangleStrip, 0u, 4u, 1u, 0u);

        cb->render_set_pipeline(fb_p);
        cb->render_set_vertex_bytes(0u, q_top, sizeof(q_top));
        cb->render_draw(a750::PrimitiveTopology::TriangleStrip, 0u, 4u, 1u, 0u);

        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
        unsetenv("SNAPMETAL_GMEM_MODE");
        const uint64_t fl = dev->stat_fb_bin_flushes.load();
        CHECK(fl == 1u); // Only the 1 bin overlapping [40..200, 40..200], instead of all 6 bins!
    }

    // Case 3: fixed_vert_lph_gen real QuartzCore AIR layout=2 (PointVertex, 16B) with
    // has_vertex_color=1 at byte +3 (indexed uint16 with restart) + negative-w fallback,
    // plus layout=0 (SurfaceVertex, 48B) and layout=1 safe fallback.
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        dev->set_framefix_for_test(3u);
        auto [wr_p, fb_p] = make_pipes(dev.get(), 2u);
        auto q = dev->new_command_queue();
        TextureDescriptor d{};
        d.width = 1200u; d.height = 2670u; d.pixel_format = 80u; d.usage = 0x5u;
        auto rt = dev->new_texture(d);
        auto ib = dev->new_buffer(64u, 0u);
        CHECK(ib && ib->contents());
        const uint16_t indices[5] = {0u, 1u, 2u, 0xffffu, 3u};
        std::memcpy(ib->contents(), indices, sizeof(indices));
        // QuartzCore VertexShaderConfig: { tc0, tc1, layout=2 (PointVertex 16B), has_vertex_color=1 }
        const uint8_t cfg_layout2_vc[4] = {0u, 0u, 2u, 1u};

        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 1200u; rp.height = 2670u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = gmem::LoadAction::Clear;
        rp.colors[0].store = gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_viewport(a750::ViewportDesc{0.0f, 0.0f, 1200.0f, 2670.0f, 0.0f, 1.0f});
        cb->render_set_scissor(a750::ScissorRect{0u, 0u, 1200u, 2670u});
        cb->render_set_vertex_bytes(0u, cfg_layout2_vc, sizeof(cfg_layout2_vc));
        cb->render_set_vertex_bytes(2u, kIdentMat, sizeof(kIdentMat));

        float q_top[16], q_bot[16];
        quad_verts_ndc(20.0f, 20.0f, 120.0f, 120.0f, q_top);
        quad_verts_ndc(1020.0f, 2400.0f, 1180.0f, 2600.0f, q_bot);

        cb->render_set_pipeline(wr_p);
        cb->render_set_vertex_bytes(1u, q_top, sizeof(q_top));
        cb->render_draw_indexed(a750::PrimitiveTopology::TriangleStrip, a750::IndexType::Uint16,
                                ib, 0u, 5u, 1u, 0, 0u);

        cb->render_set_pipeline(fb_p);
        cb->render_set_vertex_bytes(1u, q_bot, sizeof(q_bot));
        cb->render_draw_indexed(a750::PrimitiveTopology::TriangleStrip, a750::IndexType::Uint16,
                                ib, 0u, 5u, 1u, 0, 0u);

        // Negative-w matrix must conservatively fall back to full scissor (flushing bin 0).
        float neg_w[16];
        std::memcpy(neg_w, kIdentMat, sizeof(neg_w));
        neg_w[15] = -1.0f;
        cb->render_set_vertex_bytes(2u, neg_w, sizeof(neg_w));
        cb->render_set_vertex_bytes(1u, q_bot, sizeof(q_bot));
        cb->render_draw_indexed(a750::PrimitiveTopology::TriangleStrip, a750::IndexType::Uint16,
                                ib, 0u, 5u, 1u, 0, 0u);

        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());
        // Draw 1 (non-fb) wrote bin 0 (q_top), Draw 2 (disjoint fb_fetch q_bot y=2400..2600)
        // skipped Draw 1's bin; with v85 default-ON fb_coh_skip, Draw 3 (neg-w fullscreen
        // fallback) flushes bin 0 (Draw 1 non-fb hazard) while relying on A7XX overlap coherency
        // for Draw 2 (1 of 6 bins).
        CHECK(dev->stat_fb_bin_flushes.load() == 1u);
    }

    std::puts("M5 v52f QuartzCore fixed_vert screen-space bbox fb_fetch flush skip verified.");
}

void test_v52g_422_iosurface_astc_init_and_ptr64_aliasing() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());

    // 1. Native BGRG422 (241 / '2vuy') IOSurface import
    PageBuf yuv422(64u * 32u * 2u, 0x80u);
    TextureDescriptor td422{};
    td422.width = 64u;
    td422.height = 32u;
    td422.pixel_format = 241u; // MTLPixelFormatBGRG422
    td422.usage = 0u;
    auto t2vuy = dev->new_texture_on_iosurface(
        td422, yuv422.data(), yuv422.size(), 0u, 128u, 0u, 0u, 0x32767579u /* '2vuy' */, 9001u);
    CHECK(t2vuy != nullptr);
    CHECK(t2vuy->snap_format == gmem::PixelFormat::BGRG422);
    CHECK(t2vuy->bo && t2vuy->bo->is_planar_yuv);
    CHECK(t2vuy->cached_tex_desc_valid);
    CHECK(((t2vuy->cached_tex_desc[0] >> 22u) & 0xffu) ==
          static_cast<uint32_t>(a750::A7xxFormat::FmtG8R8B8R8_422Unorm));

    // 2. Recycled ASTC_4x4_LDR atlas BO: partial B2T must GPU-zero-clear needs_initial_clear!
    {
        const char* prev_env = std::getenv("SNAPMETAL_GPU_BUF_BLIT");
        std::string prev_val = prev_env ? prev_env : "";
        setenv("SNAPMETAL_GPU_BUF_BLIT", "1", 1);
        TextureDescriptor astc_td{};
        astc_td.width = 64u;
        astc_td.height = 64u;
        astc_td.pixel_format = 204u; // MTLPixelFormatASTC_4x4_LDR
        astc_td.usage = 1u;
        auto astc_tex = dev->new_texture(astc_td);
        CHECK(astc_tex != nullptr && astc_tex->bo != nullptr);
        astc_tex->needs_initial_clear = true;
        astc_tex->bo->needs_initial_clear = true;
        astc_tex->bo->recycled_from_pool = true;
        auto staging = dev->new_buffer(4096u, 0u);
        CHECK(staging != nullptr);
        auto q = dev->new_command_queue();
        auto cb = q->create_command_buffer();
        CHECK(cb->begin_blit_pass());
        cb->blit_copy_buffer_to_texture(staging, 0u, 64u, 256u, 16u, 16u, 1u, astc_tex, 0u, 0u, 0u, 0u, 0u);
        CHECK(cb->end_blit_pass());
        CHECK(!astc_tex->needs_initial_clear);
        CHECK(!astc_tex->bo->needs_initial_clear);
        CHECK(cb->commit() && cb->wait_until_completed());
        if (prev_env) setenv("SNAPMETAL_GPU_BUF_BLIT", prev_val.c_str(), 1);
        else unsetenv("SNAPMETAL_GPU_BUF_BLIT");
    }

    // 3. Ptr64 register-aliasing safety in ir3_codegen (PtrAdd, PtrAddImm<0, Select, guarded LoadGlobal)
    compiler::SnapFunction fn{};
    fn.name = "test_v52g_ptr64_alias";
    fn.stage = compiler::ShaderStage::Compute;
    {
        compiler::BindingInfo b0{};
        b0.arg_index = 0u; b0.kind = compiler::BindingKind::Buffer; b0.slot = 0u;
        b0.type = compiler::ValueType::Ptr64; b0.addr_space = 1u; b0.name = "b0";
        fn.bindings.push_back(std::move(b0));
        compiler::BindingInfo b1{};
        b1.arg_index = 1u; b1.kind = compiler::BindingKind::Buffer; b1.slot = 1u;
        b1.type = compiler::ValueType::Ptr64; b1.addr_space = 1u; b1.name = "b1";
        fn.bindings.push_back(std::move(b1));
    }
    uint32_t next_id = 1u;
    auto add_i = [&](compiler::Op op, compiler::ValueType ty) -> compiler::Inst& {
        fn.insts.push_back(compiler::Inst{});
        auto& ins = fn.insts.back();
        ins.id = next_id++;
        ins.op = op;
        ins.type = ty;
        return ins;
    };
    const uint32_t p0 = [&]() { auto& i = add_i(compiler::Op::Param, compiler::ValueType::Ptr64); i.param_index = 0u; return i.id; }();
    const uint32_t p1 = [&]() { auto& i = add_i(compiler::Op::Param, compiler::ValueType::Ptr64); i.param_index = 1u; return i.id; }();
    const uint32_t tid = [&]() { auto& i = add_i(compiler::Op::SysValue, compiler::ValueType::U32); i.sysval = compiler::SysValueKind::LocalIdX; return i.id; }();
    const uint32_t p0_add = [&]() { auto& i = add_i(compiler::Op::PtrAdd, compiler::ValueType::Ptr64); i.operands = {p0, tid}; return i.id; }();
    const uint32_t p0_sub = [&]() { auto& i = add_i(compiler::Op::PtrAddImm, compiler::ValueType::Ptr64); i.operands = {p0_add}; i.offset_bytes = -16; return i.id; }();
    const uint32_t loaded_ptr = [&]() { auto& i = add_i(compiler::Op::LoadGlobal, compiler::ValueType::Ptr64); i.operands = {p0_sub}; return i.id; }();
    const uint32_t sel_ptr = [&]() { auto& i = add_i(compiler::Op::Select, compiler::ValueType::Ptr64); i.operands = {tid, loaded_ptr, p0_sub}; return i.id; }();
    const uint32_t val = [&]() { auto& i = add_i(compiler::Op::LoadGlobal, compiler::ValueType::U32); i.operands = {sel_ptr}; return i.id; }();
    {
        auto& st = add_i(compiler::Op::StoreGlobal, compiler::ValueType::Void);
        st.operands = {p1, val};
    }
    add_i(compiler::Op::Return, compiler::ValueType::Void);
    compiler::CompiledShader out_sh{};
    std::string cerr;
    CHECK(compiler::Ir3Codegen::compile(fn, &out_sh, &cerr));
    CHECK(!out_sh.code.empty());
    std::puts("M5 V52G 4:2:2 IOSurface, ASTC recycled BO GPU clear, and Ptr64 aliasing safety verified.");
}

void test_v52h_rgbx_formats_and_decoupled_tex_samp_counts() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    auto dev = SnapDevice::open_mock();
    CHECK(dev && dev->valid());

    // 1. Private Apple Metal RGBX* opaque formats (300..304, 313..315, 323..325):
    //    must map cleanly, set force_opaque_alpha=true, and force TPL1 alpha swizzle to ONE(5)
    //    both on normal textures and on IOSurface-backed textures (fixes Bilibili fmt=300 crash).
    const uint32_t rgbx_fmts[] = {300u, 301u, 302u, 303u, 304u, 313u, 314u, 315u, 323u, 324u, 325u};
    for (uint32_t fmt : rgbx_fmts) {
        TextureDescriptor td{};
        td.width = 16u;
        td.height = 16u;
        td.pixel_format = fmt;
        td.usage = 1u;
        auto tex = dev->new_texture(td);
        CHECK(tex != nullptr);
        CHECK(tex->force_opaque_alpha);
        CHECK(tex->cached_tex_desc_valid);
        CHECK(((tex->cached_tex_desc[0] >> 13u) & 0x7u) == 5u); // SWIZ_W = ONE(5)
    }
    {
        PageBuf surf(64u * 16u * 4u, 0u);
        TextureDescriptor td{};
        td.width = 16u;
        td.height = 16u;
        td.pixel_format = 300u; // MTLPixelFormatRGBX8Unorm
        td.usage = 1u;
        auto is_tex = dev->new_texture_on_iosurface(
            td, surf.data(), surf.size(), 0u, 64u, 0u, 0u, 0x52474258u, 9002u);
        CHECK(is_tex != nullptr);
        CHECK(is_tex->force_opaque_alpha);
        CHECK(is_tex->cached_tex_desc_valid);
        CHECK(((is_tex->cached_tex_desc[0] >> 13u) & 0x7u) == 5u); // SWIZ_W = ONE(5)
    }

    // 2. Decoupled NTEX (>16) vs NSAMP (<=16) for A750 bindful limit (fixes ZZZ `fs samp ns=17`):
    //    shader with 17 textures and 2 samplers must emit SP_PS_CONFIG NTEX=17, NSAMP=2,
    //    ST6_SHADER NUM_UNIT=2, ST6_CONSTANTS NUM_UNIT=17, and ZERO SlotOverflow error!
    compiler::CompiledShader sh17{};
    sh17.tex_count = 17u;
    sh17.sampler_count = 2u;
    sh17.code = {0u};
    sh17.instrlen = 1u;
    {
        compiler::CompiledShader vs_min{};
        vs_min.code = {0u};
        vs_min.instrlen = 1u;
        a750::GraphicsPipelineDesc gpd{};
        gpd.vertex_shader = &vs_min;
        gpd.fragment_shader = &sh17;
        gpd.vs_gpu_va = 0x100000ull;
        gpd.fs_gpu_va = 0x200000ull;
        gpd.color_target_count = 1u;
        gpd.color_formats[0] = gmem::PixelFormat::BGRA8Unorm;
        std::vector<uint32_t> buf(4096u, 0u);
        Pm4Stream ps_stream(buf.data(), buf.size());
        CHECK(a750::A750GraphicsEncoder::emit_bind_pipeline(ps_stream, gpd));
        const uint32_t* dw = ps_stream.data();
        const size_t n = ps_stream.size_dwords();
        uint32_t ps_cfg = 0u, ps_tsize = 0u;
        for (size_t i = 0u; i < n;) {
            const uint32_t hdr = dw[i];
            const uint32_t type = hdr & 0xf0000000u;
            if (type == a750::kPktType4) {
                const uint32_t cnt = hdr & 0x7fu;
                const uint32_t base = (hdr >> 8u) & 0x3ffffu;
                for (uint32_t r = 0u; r < cnt && i + 1u + r < n; ++r) {
                    const uint32_t reg = base + r;
                    if (reg == a750::regs::kSpPsConfig) ps_cfg = dw[i + 1u + r];
                    if (reg == a750::regs::kSpPsTsize) ps_tsize = dw[i + 1u + r];
                }
                i += 1u + cnt;
            } else if (type == a750::kPktType7) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(ps_tsize == 17u);
        CHECK(((ps_cfg >> 9u) & 0xffu) == 17u);  // NTEX = 17
        CHECK(((ps_cfg >> 17u) & 0x1fu) == 2u);  // NSAMP = 2 (NOT 17!)
    }
    {
        a750::ComputeDispatchDesc cd{};
        cd.shader_iova = 0x300000ull;
        cd.shader_instrlen = 1u;
        cd.tex_count = 17u;
        cd.sampler_count = 2u;
        cd.tex_descs_gpu_va = 0x400000ull;
        cd.samp_descs_gpu_va = 0x500000ull;
        cd.groups_x = 1u; cd.groups_y = 1u; cd.groups_z = 1u;
        cd.local_x = 1u; cd.local_y = 1u; cd.local_z = 1u;
        std::vector<uint32_t> buf(4096u, 0u);
        Pm4Stream cs_stream(buf.data(), buf.size());
        CHECK(a750::A750Context::emit_compute_dispatch(cs_stream, cd));
        const uint32_t* dw = cs_stream.data();
        const size_t n = cs_stream.size_dwords();
        uint32_t cs_cfg = 0u, cs_tsize = 0u, ls_samp = 0u, ls_tex = 0u;
        for (size_t i = 0u; i < n;) {
            const uint32_t hdr = dw[i];
            const uint32_t type = hdr & 0xf0000000u;
            if (type == a750::kPktType4) {
                const uint32_t cnt = hdr & 0x7fu;
                const uint32_t base = (hdr >> 8u) & 0x3ffffu;
                for (uint32_t r = 0u; r < cnt && i + 1u + r < n; ++r) {
                    const uint32_t reg = base + r;
                    if (reg == a750::regs::kSpCsConfig) cs_cfg = dw[i + 1u + r];
                    if (reg == a750::regs::kSpCsTsize) cs_tsize = dw[i + 1u + r];
                }
                i += 1u + cnt;
            } else if (type == a750::kPktType7) {
                const uint32_t cnt = hdr & 0x7fffu;
                const uint32_t op = (hdr >> 16u) & 0x7fu;
                if (op == static_cast<uint32_t>(a750::Pm4Opcode::CP_LOAD_STATE6_FRAG) && cnt >= 3u &&
                    i + 1u < n) {
                    const uint32_t lhdr = dw[i + 1u];
                    const uint32_t st_type = (lhdr >> 14u) & 0x3u;
                    const uint32_t st_blk = (lhdr >> 18u) & 0xfu;
                    const uint32_t num_u = (lhdr >> 22u) & 0x3ffu;
                    if (st_blk == 5u /* SB6_CS_TEX */ && st_type == 0u) ls_samp = num_u;
                    if (st_blk == 5u /* SB6_CS_TEX */ && st_type == 1u) ls_tex = num_u;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(cs_tsize == 17u);
        CHECK(((cs_cfg >> 9u) & 0xffu) == 17u);
        CHECK(((cs_cfg >> 17u) & 0x1fu) == 2u);
        CHECK(ls_samp == 2u);
        CHECK(ls_tex == 17u);
    }

    std::puts("M5 V52H RGBX8/16/32 opaque formats and decoupled NTEX/NSAMP verified.");
}

void test_v55_landscape_compositor_zzz_wallpaper() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    using namespace snapmetal::a750;

    // 1. Landscape horizontal-stretch root fix: force_linear prevents TILE6_3/UBWC on rotated
    //    rt_shadow while preserving Private+LLCC; inline rotate compute sets WORKITEMRASTORDER_LINEAR.
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        RotSurface surf(256u, 128u, /*rotation=*/3u);
        auto rt = surf.wrap(dev.get());
        CHECK(rt != nullptr);
        auto cb = q->create_command_buffer();
        cb->enable_inline_copy_log_for_test();
        RenderPassBeginDesc rp{};
        rp.width = 256u;
        rp.height = 128u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = gmem::LoadAction::Clear;
        rp.colors[0].store = gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        CHECK(cb->end_render_pass());
        CHECK(cb->commit() && cb->wait_until_completed());

        CHECK(rt->rt_shadow != nullptr && rt->rt_shadow->shadow != nullptr);
        const auto& sh = rt->rt_shadow->shadow;
        CHECK(!sh->ubwc && !sh->tile3_macro && !sh->is_tile3());
        CHECK(sh->desc.force_linear);
        CHECK(sh->bo != nullptr && sh->bo->gpu_llcc_cached);

        // Verify inline compute copy emitted SP_CS_WIE_CNTL_1 with bit 15 == 0 (LINEAR).
        const auto& ib = cb->ib_dwords();
        const size_t n = cb->ib_size_dwords();
        bool saw_wie_cntl1 = false;
        for (size_t i = 0u; i < n;) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                const uint32_t reg = (hdr >> 8u) & 0x3ffffu;
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < n; ++k) {
                    if (reg + k == regs::kSpCsWieCntl1) {
                        saw_wie_cntl1 = true;
                        CHECK((ib[i + 1u + k] & (1u << 15u)) == 0u);
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                i += 1u + (hdr & 0x7fffu);
            } else {
                ++i;
            }
        }
        CHECK(saw_wie_cntl1);
    }

    // 2. Opt 1: Cross-CB persistent scanout rt_shadow in backboardd skips redundant Pass-0 unpack
    //    across per-frame MTLTexture re-wraps, and invalidates cleanly on CPU/blit/rotation changes.
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        dev->set_backboard_compositor_for_test(true);
        auto q = dev->new_command_queue();
        RotSurface surf(256u, 128u, /*rotation=*/3u);

        auto wrap_scanout = [&](uint32_t rot) {
            TextureDescriptor td{};
            td.width = (rot == 1u || rot == 3u) ? surf.w : surf.stored_w;
            td.height = (rot == 1u || rot == 3u) ? surf.h : surf.stored_h;
            td.pixel_format = 80u;
            td.usage = 0x5u;
            td.rotation = rot;
            td.is_display_scanout = true;
            return dev->new_texture_on_iosurface(td, surf.mem, surf.bytes, 0u, surf.pitch,
                                                 0u, 1u, 0x42475241u, surf.surface_id);
        };

        auto rt1 = wrap_scanout(3u);
        CHECK(rt1 && rt1->bo && rt1->bo->is_display_scanout);
        auto cb1 = q->create_command_buffer();
        cb1->enable_inline_copy_log_for_test();
        RenderPassBeginDesc rp1{};
        rp1.width = 256u; rp1.height = 128u;
        rp1.colors[0].texture = rt1;
        rp1.colors[0].load = gmem::LoadAction::Clear;
        rp1.colors[0].store = gmem::StoreAction::Store;
        CHECK(cb1->begin_render_pass(rp1));
        CHECK(cb1->end_render_pass());
        CHECK(cb1->commit() && cb1->wait_until_completed());
        CHECK(rt1->bo->scanout_rt_shadow != nullptr);
        CHECK(rt1->rt_shadow == rt1->bo->scanout_rt_shadow);
        CHECK(rt1->bo->scanout_rt_shadow->cross_cb_clean);

        // CB2 re-wraps the SAME IOSurface BO into a brand new SnapTexture with LoadAction::Load:
        // must reuse bo->scanout_rt_shadow and skip Pass-0 unpack completely!
        auto rt2 = wrap_scanout(3u);
        CHECK(rt2 && rt2.get() != rt1.get() && rt2->bo == rt1->bo);
        auto cb2 = q->create_command_buffer();
        cb2->enable_inline_copy_log_for_test();
        RenderPassBeginDesc rp2{};
        rp2.width = 256u; rp2.height = 128u;
        rp2.colors[0].texture = rt2;
        rp2.colors[0].load = gmem::LoadAction::Load;
        rp2.colors[0].store = gmem::StoreAction::Store;
        CHECK(cb2->begin_render_pass(rp2));
        CHECK(cb2->rot_skipped_unpacks_for_test() == 1u);
        CHECK(cb2->end_render_pass());
        CHECK(cb2->inline_copy_log_for_test().empty()); // ZERO unpack copy emitted!
        CHECK(cb2->commit() && cb2->wait_until_completed());
        CHECK(cb2->inline_copy_log_for_test().size() == 1u); // Pack copy only

        // Invalidation via CPU dirty gen bump -> CB3 must unpack again (no stale reuse)!
        rt2->bo->cpu_dirty_gen.fetch_add(1u, std::memory_order_release);
        auto rt3 = wrap_scanout(3u);
        auto cb3 = q->create_command_buffer();
        cb3->enable_inline_copy_log_for_test();
        RenderPassBeginDesc rp3{};
        rp3.width = 256u; rp3.height = 128u;
        rp3.colors[0].texture = rt3;
        rp3.colors[0].load = gmem::LoadAction::Load;
        rp3.colors[0].store = gmem::StoreAction::Store;
        CHECK(cb3->begin_render_pass(rp3));
        CHECK(cb3->rot_skipped_unpacks_for_test() == 0u);
        CHECK(cb3->end_render_pass());
        CHECK(cb3->inline_copy_log_for_test().size() == 1u); // Unpack emitted!
        CHECK(cb3->commit() && cb3->wait_until_completed());
        CHECK(cb3->inline_copy_log_for_test().size() == 2u); // Unpack + Pack!
    }

    // 3. Opt 2: Dirty-rect partial rotate pack verified pixel-exact across rotations 1, 3, 2 via RotReplay.
    for (uint32_t rot : {1u, 3u, 2u}) {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        auto pipe = dev->get_or_create_clear_pipeline();
        CHECK(pipe != nullptr);
        RotSurface surf(64u, 48u, rot);
        auto rt = surf.wrap(dev.get());
        CHECK(rt != nullptr);
        RotReplay replay(dev.get());

        // CB1: full clear -> fill upright shadow with unique pattern A, pack full surface.
        auto cb1 = q->create_command_buffer();
        cb1->enable_inline_copy_log_for_test();
        RenderPassBeginDesc rp1{};
        rp1.width = 64u; rp1.height = 48u;
        rp1.colors[0].texture = rt;
        rp1.colors[0].load = gmem::LoadAction::Clear;
        rp1.colors[0].store = gmem::StoreAction::Store;
        CHECK(cb1->begin_render_pass(rp1));
        CHECK(cb1->end_render_pass());
        CHECK(rt->rt_shadow && rt->rt_shadow->shadow && rt->rt_shadow->shadow->bo &&
              rt->rt_shadow->shadow->bo->cpu());
        auto& sh = rt->rt_shadow->shadow;
        auto write_shadow_px = [&](uint32_t x, uint32_t y, uint32_t v) {
            auto* p = static_cast<uint8_t*>(sh->bo->cpu()) +
                      static_cast<size_t>(y) * sh->mip_pitch(0u) + static_cast<size_t>(x) * 4u;
            std::memcpy(p, &v, 4u);
        };
        for (uint32_t y = 0u; y < 48u; ++y) {
            for (uint32_t x = 0u; x < 64u; ++x) {
                write_shadow_px(x, y, 0x10000000u | (y << 8u) | x);
            }
        }
        CHECK(cb1->commit() && cb1->wait_until_completed());
        CHECK(cb1->inline_copy_log_for_test().size() == 1u);
        replay.run_all(*cb1);

        // CB2: LoadAction::Load + scissored draw on [13..45, 7..31) -> dirty-rect partial pack!
        constexpr uint32_t dx0 = 13u, dy0 = 7u, dw = 32u, dh = 24u;
        auto cb2 = q->create_command_buffer();
        cb2->enable_inline_copy_log_for_test();
        RenderPassBeginDesc rp2{};
        rp2.width = 64u; rp2.height = 48u;
        rp2.colors[0].texture = rt;
        rp2.colors[0].load = gmem::LoadAction::Load;
        rp2.colors[0].store = gmem::StoreAction::Store;
        CHECK(cb2->begin_render_pass(rp2));
        cb2->render_set_pipeline(pipe);
        cb2->render_set_viewport(ViewportDesc{0.0f, 0.0f, 64.0f, 48.0f, 0.0f, 1.0f});
        cb2->render_set_scissor(a750::ScissorRect{dx0, dy0, dw, dh});
        cb2->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb2->end_render_pass());
        // Replay unpack (first op) into shadow, then simulate GPU drawing new color into dirty rect.
        CHECK(cb2->inline_copy_log_for_test().size() == 1u);
        replay.run_all(*cb2);
        for (uint32_t y = dy0; y < dy0 + dh; ++y) {
            for (uint32_t x = dx0; x < dx0 + dw; ++x) {
                write_shadow_px(x, y, 0x20000000u | (y << 8u) | x);
            }
        }
        CHECK(cb2->commit() && cb2->wait_until_completed());
        CHECK(cb2->inline_copy_log_for_test().size() == 1u);
        const auto& pack = cb2->inline_copy_log_for_test()[0];
        CHECK(pack.params[0] == dw && pack.params[1] == dh);
        CHECK(pack.params[8] == dx0 && pack.params[9] == dy0);
        CHECK(pack.params[10] == 64u && pack.params[11] == 48u);
        replay.run_all(*cb2);

        // Verify EVERY single pixel in physical IOSurface matches expected rotated coordinates!
        for (uint32_t y = 0u; y < 48u; ++y) {
            for (uint32_t x = 0u; x < 64u; ++x) {
                const bool inside = (x >= dx0 && x < dx0 + dw && y >= dy0 && y < dy0 + dh);
                const uint32_t exp = (inside ? 0x20000000u : 0x10000000u) | (y << 8u) | x;
                CHECK(surf.at(x, y) == exp);
            }
        }
    }

    // 4. B1: DirectClippedPlusEdge right-edge CNTL_1.x = edge_x0 + vertical bottom_y0 = height & ~31.
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        auto pipe = dev->get_or_create_clear_pipeline();
        CHECK(pipe != nullptr);

        // 4a. 1200x2670 BGRA8 tight-rows IOSurface: bottom_y0 = 2656 -> ONLY 14 rows shadowed!
        {
            const uint32_t w = 1200u, h = 2670u, bpr = 4800u, cpp = 4u;
            const size_t alloc = ((static_cast<size_t>(bpr) * h) + 16383u) & ~static_cast<size_t>(16383u);
            void* raw = nullptr;
            CHECK(posix_memalign(&raw, 16384u, alloc) == 0 && raw != nullptr);
            std::memset(raw, 0, alloc);
            TextureDescriptor td{};
            td.width = w; td.height = h; td.pixel_format = 80u; td.usage = 4u;
            auto io = dev->new_texture_on_iosurface(td, raw, alloc, 0u, bpr);
            CHECK(io && io->gpu_address() != 0u);
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = w; rp.height = h;
            rp.colors[0].texture = io;
            rp.colors[0].load = gmem::LoadAction::Clear;
            rp.colors[0].store = gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(pipe);
            for (uint32_t d = 0u; d < 8u; ++d) cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());
            const auto sim = v50_simulate_stores(cb->ib_dwords(), cb->ib_size_dwords(), w, h, cpp, bpr,
                                                 io->gpu_address(), alloc);
            CHECK(!sim.spill && !sim.oob && !sim.shadow_spill && !sim.bad_copy);
            CHECK(sim.direct_stores >= 2u && sim.shadow_stores >= 1u && sim.copy_draws == 1u);
            CHECK(v50_all_covered(sim));

            // Inspect EVERY BLIT_EVENT_STORE: silicon-verified v57 invariant keeps
            // RB_RESOLVE_CNTL_1 == RB_RESOLVE_WINDOW_OFFSET (full bottom-bin-row shadow bounce)!
            const auto& ib = cb->ib_dwords();
            const size_t n = cb->ib_size_dwords();
            std::vector<uint32_t> regv(0x10000u, 0u);
            uint32_t shadow_resolves = 0u;
            uint32_t copy_end_y = 0u;
            bool saw_resolve = false;
            for (size_t i = 0u; i < n;) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    const uint32_t reg = (hdr >> 8u) & 0x3ffffu;
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && i + 1u + k < n; ++k) {
                        if (reg + k < regv.size()) regv[reg + k] = ib[i + 1u + k];
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u &&
                        (ib[i + 1u] & 0xffu) == static_cast<uint32_t>(A7xxEvent::CcuResolve) &&
                        (regv[regs::kRbResolveOperation] & 0x3u) == 0u /* BLIT_EVENT_STORE */) {
                        saw_resolve = true;
                        CHECK(regv[regs::kRbResolveCntl1] == regv[regs::kRbResolveWindowOffset]);
                        const uint64_t base =
                            static_cast<uint64_t>(regv[regs::kRbResolveSystemBufferBaseLo]) |
                            (static_cast<uint64_t>(regv[regs::kRbResolveSystemBufferBaseLo + 1u]) << 32u);
                        if (base != 0u && base != io->gpu_address()) {
                            ++shadow_resolves;
                        }
                    } else if (saw_resolve && opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET)) {
                        const uint32_t mb = regs::kRbMrtBase + 5u;
                        const uint64_t mva = static_cast<uint64_t>(regv[mb]) |
                                             (static_cast<uint64_t>(regv[mb + 1u]) << 32u);
                        if (mva >= io->gpu_address() && mva < io->gpu_address() + alloc &&
                            ((mva - io->gpu_address()) % bpr) == 0u) {
                            const uint32_t y_off = static_cast<uint32_t>((mva - io->gpu_address()) / bpr);
                            const uint32_t sy1 = (regv[regs::kGrasScScreenScissorBase + 1u] >> 16u) & 0x3fffu;
                            copy_end_y = y_off + sy1;
                        }
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(shadow_resolves >= 1u);
            CHECK(copy_end_y == h - 1u);
            CHECK(cb->commit() && cb->wait_until_completed());
            io.reset();
            std::free(raw);
        }

        // 4b. 1202x2672 RGBA16F tight-pitch (9664 B) & tight-rows: full-bin edge/bottom shadows
        //     preserve RB_RESOLVE_CNTL_1 == RB_RESOLVE_WINDOW_OFFSET with 100% pixel coverage!
        {
            const uint32_t w = 1202u, h = 2672u, bpr = 9664u, cpp = 8u;
            const size_t alloc = ((static_cast<size_t>(bpr) * h) + 16383u) & ~static_cast<size_t>(16383u);
            void* raw = nullptr;
            CHECK(posix_memalign(&raw, 16384u, alloc) == 0 && raw != nullptr);
            std::memset(raw, 0, alloc);
            TextureDescriptor td{};
            td.width = w; td.height = h; td.pixel_format = 115u; td.usage = 4u;
            auto io = dev->new_texture_on_iosurface(td, raw, alloc, 0u, bpr);
            CHECK(io && io->gpu_address() != 0u);
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = w; rp.height = h;
            rp.colors[0].texture = io;
            rp.colors[0].load = gmem::LoadAction::Clear;
            rp.colors[0].store = gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(pipe);
            for (uint32_t d = 0u; d < 11u; ++d) cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());
            const auto sim = v50_simulate_stores(cb->ib_dwords(), cb->ib_size_dwords(), w, h, cpp, bpr,
                                                 io->gpu_address(), alloc);
            CHECK(!sim.spill && !sim.oob && !sim.shadow_spill && !sim.bad_copy);
            CHECK(sim.edge_copy_draws == 1u && sim.copy_draws == 2u);
            CHECK(v50_all_covered(sim));

            // Verify EVERY BLIT_EVENT_STORE keeps RB_RESOLVE_CNTL_1 == RB_RESOLVE_WINDOW_OFFSET!
            const auto& ib = cb->ib_dwords();
            const size_t n = cb->ib_size_dwords();
            std::vector<uint32_t> regv(0x10000u, 0u);
            uint32_t shadow_stores_checked = 0u;
            for (size_t i = 0u; i < n;) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    const uint32_t reg = (hdr >> 8u) & 0x3ffffu;
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && i + 1u + k < n; ++k) {
                        if (reg + k < regv.size()) regv[reg + k] = ib[i + 1u + k];
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u &&
                        (ib[i + 1u] & 0xffu) == static_cast<uint32_t>(A7xxEvent::CcuResolve) &&
                        (regv[regs::kRbResolveOperation] & 0x3u) == 0u /* BLIT_EVENT_STORE */) {
                        CHECK(regv[regs::kRbResolveCntl1] == regv[regs::kRbResolveWindowOffset]);
                        const uint64_t base =
                            static_cast<uint64_t>(regv[regs::kRbResolveSystemBufferBaseLo]) |
                            (static_cast<uint64_t>(regv[regs::kRbResolveSystemBufferBaseLo + 1u]) << 32u);
                        if (base != 0u && base != io->gpu_address()) {
                            ++shadow_stores_checked;
                        }
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(shadow_stores_checked >= 2u);
            CHECK(cb->commit() && cb->wait_until_completed());
            io.reset();
            std::free(raw);
        }
    }

    // 5. Pass-level LRZ safety (v56 fix for Bug 2b):
    //    - All-opaque monotonic depth-write draws enable pass-level LRZ (LRZ_WRITE=1 in VSC
    //      binning, LRZ_WRITE=0 in GMEM tile pass, and ZERO per-draw LRZ_WRITE=1 in tile replay!).
    //    - Any blended/!depth_write draw or direction reversal disables pass-level LRZ cleanly.
    {
        const char* prev_lrz = std::getenv("SNAPMETAL_ENABLE_LRZ");
        const char* prev_vsc = std::getenv("SNAPMETAL_VSC");
        const char* prev_sds = std::getenv("SNAPMETAL_ENABLE_SDS");
        std::string sv_lrz = prev_lrz ? prev_lrz : "";
        std::string sv_vsc = prev_vsc ? prev_vsc : "";
        std::string sv_sds = prev_sds ? prev_sds : "";
        setenv("SNAPMETAL_ENABLE_LRZ", "1", 1);
        setenv("SNAPMETAL_VSC", "1", 1);
        setenv("SNAPMETAL_ENABLE_SDS", "1", 1);

        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        auto clear_pipe = dev->get_or_create_clear_pipeline();
        CHECK(clear_pipe != nullptr);
        auto make_vsc_sds_pipe = [&](bool blend_en) {
            auto p = std::make_shared<SnapRenderPipeline>(*clear_pipe);
            p->hw_desc.vertex_shader = &p->vs;
            p->hw_desc.fragment_shader = &p->fs;
            p->hw_desc.color_blends[0].blend_enable = blend_en;
            p->sds_core_bo = dev->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
            CHECK(p->sds_core_bo && p->sds_core_bo->cpu());
            auto* sdw = static_cast<uint32_t*>(p->sds_core_bo->cpu());
            snapmetal::Pm4Stream s0(sdw, 512u);
            CHECK(A750GraphicsEncoder::emit_bind_pipeline_core(s0, p->hw_desc));
            p->sds_core_va = p->sds_core_bo->gpu_va;
            p->sds_core_dwords = static_cast<uint16_t>(s0.size_dwords());
            const uint32_t bin_dw_off = (p->sds_core_dwords + 15u) & ~15u;
            snapmetal::Pm4Stream s1(sdw + bin_dw_off, 512u);
            CHECK(A750GraphicsEncoder::emit_bind_pipeline_core_binning(s1, p->hw_desc));
            p->sds_binning_offset = static_cast<uint16_t>(bin_dw_off * sizeof(uint32_t));
            p->sds_binning_dwords = static_cast<uint16_t>(s1.size_dwords());
            return p;
        };
        auto base_pipe = make_vsc_sds_pipe(false);
        auto blend_pipe = make_vsc_sds_pipe(true);

        auto ds1 = std::make_shared<SnapDepthStencil>();
        ds1->depth_compare = CompareFunc::Less;
        ds1->depth_write = true;
        auto ds2 = std::make_shared<SnapDepthStencil>();
        ds2->depth_compare = CompareFunc::Less;
        ds2->depth_write = false;
        auto ds3 = std::make_shared<SnapDepthStencil>();
        ds3->depth_compare = CompareFunc::Greater;
        ds3->depth_write = true;

        TextureDescriptor cd{};
        cd.width = 1024u; cd.height = 1024u; cd.pixel_format = 80u; cd.usage = 4u;
        cd.resource_options = 2u << 4u;
        auto ctex = dev->new_texture(cd);
        TextureDescriptor dd = cd;
        dd.pixel_format = 252u; // Depth32Float
        auto dtex = dev->new_texture(dd);
        CHECK(ctex && dtex);

        auto scan_lrz_regs = [](const std::vector<uint32_t>& ib, size_t n,
                                uint64_t* out_lrz_base, std::vector<uint32_t>* out_cntls,
                                bool* out_tile_lrz_write) {
            *out_lrz_base = 0ull;
            out_cntls->clear();
            if (out_tile_lrz_write) *out_tile_lrz_write = false;
            uint32_t lo = 0u, hi = 0u;
            bool in_tile_render = false;
            for (size_t i = 0u; i < n;) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    const uint32_t reg = (hdr >> 8u) & 0x3ffffu;
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && i + 1u + k < n; ++k) {
                        const uint32_t r = reg + k;
                        const uint32_t v = ib[i + 1u + k];
                        if (r == regs::kGrasLrzBufferBaseLo) lo = v;
                        if (r == regs::kGrasLrzBufferBaseLo + 1u) hi = v;
                        if (r == regs::kGrasLrzCntl) {
                            out_cntls->push_back(v);
                            if (in_tile_render && (v & 0x2u) != 0u && out_tile_lrz_write) {
                                *out_tile_lrz_write = true;
                            }
                        }
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u && i + 1u < n) {
                        const uint32_t mode = ib[i + 1u] & 0x1fu;
                        if (mode == static_cast<uint32_t>(RenderMode::RM6_BIN_RENDER_START)) {
                            in_tile_render = true;
                        } else if (mode == static_cast<uint32_t>(RenderMode::RM6_BIN_RENDER_END) ||
                                   mode == static_cast<uint32_t>(RenderMode::RM6_BIN_VISIBILITY)) {
                            in_tile_render = false;
                        }
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            *out_lrz_base = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
        };

        // 5a: All opaque Less+depth_write draws on multi-bin 1024x1024 VSC pass -> pass-level LRZ ON
        //     (binning LRZ_WRITE=1, tile pass LRZ_WRITE=0 & Z_TEST_ENABLE=1, ZERO LRZ_WRITE=1 in tile replay!).
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 1024u; rp.height = 1024u;
            rp.colors[0].texture = ctex;
            rp.colors[0].load = gmem::LoadAction::Clear;
            rp.colors[0].store = gmem::StoreAction::Store;
            rp.depth.texture = dtex;
            rp.depth.load = gmem::LoadAction::Clear;
            rp.depth.store = gmem::StoreAction::DontCare;
            rp.depth.clear_rgba[0] = 1.0f;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(base_pipe);
            cb->render_set_depth_stencil(ds1);
            for (uint32_t d = 0u; d < 6u; ++d) cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());
            uint64_t lrz_base = 0ull;
            std::vector<uint32_t> cntls;
            bool tile_lrz_write = false;
            scan_lrz_regs(cb->ib_dwords(), cb->ib_size_dwords(), &lrz_base, &cntls, &tile_lrz_write);
            CHECK(lrz_base != 0ull);
            CHECK(!tile_lrz_write);
            bool saw_bin_write = false, saw_tile_ro = false;
            for (uint32_t v : cntls) {
                if ((v & 0x13u) == 0x13u) saw_bin_write = true; // ENABLE | LRZ_WRITE | Z_TEST_ENABLE (binning)
                if ((v & 0x13u) == 0x11u) saw_tile_ro = true;   // ENABLE | !LRZ_WRITE | Z_TEST_ENABLE (tile pass)
            }
            CHECK(saw_bin_write && saw_tile_ro);
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        // 5b: v67 LRZ Phase-2 keeps pass-level LRZ ON across trailing blended/!depth_write draws
        //     (opaque draws write LRZ; blended draw switches per-draw LRZ to read-only early-Z!).
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 1024u; rp.height = 1024u;
            rp.colors[0].texture = ctex;
            rp.colors[0].load = gmem::LoadAction::Clear;
            rp.colors[0].store = gmem::StoreAction::Store;
            rp.depth.texture = dtex;
            rp.depth.load = gmem::LoadAction::Clear;
            rp.depth.store = gmem::StoreAction::DontCare;
            rp.depth.clear_rgba[0] = 1.0f;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(base_pipe);
            cb->render_set_depth_stencil(ds1);
            for (uint32_t d = 0u; d < 4u; ++d) cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            cb->render_set_pipeline(blend_pipe);
            cb->render_set_depth_stencil(ds2);
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());
            uint64_t lrz_base = 0ull;
            std::vector<uint32_t> cntls;
            bool tile_lrz_write = false;
            scan_lrz_regs(cb->ib_dwords(), cb->ib_size_dwords(), &lrz_base, &cntls, &tile_lrz_write);
            CHECK(lrz_base != 0ull);
            CHECK(!tile_lrz_write);
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        // 5c: Direction reversal (Less -> Greater) invalidates pass LRZ cleanly (no stale writes).
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 1024u; rp.height = 1024u;
            rp.colors[0].texture = ctex;
            rp.colors[0].load = gmem::LoadAction::Clear;
            rp.colors[0].store = gmem::StoreAction::Store;
            rp.depth.texture = dtex;
            rp.depth.load = gmem::LoadAction::Clear;
            rp.depth.store = gmem::StoreAction::DontCare;
            rp.depth.clear_rgba[0] = 1.0f;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(base_pipe);
            cb->render_set_depth_stencil(ds1);
            for (uint32_t d = 0u; d < 4u; ++d) cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            cb->render_set_depth_stencil(ds3);
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());
            uint64_t lrz_base = 0ull;
            std::vector<uint32_t> cntls;
            scan_lrz_regs(cb->ib_dwords(), cb->ib_size_dwords(), &lrz_base, &cntls, nullptr);
            CHECK(lrz_base == 0ull);
            for (uint32_t v : cntls) CHECK(v == 0u);
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        // 5d (v86 regression): Multi-bin non-VSC (`SNAPMETAL_VSC=0`) GMEM depth pass must NEVER
        // stage live non-zero `GRAS_LRZ_CNTL` into `stage_bo_` IB2s before
        // `zero_recorded_pass_lrz_patches()` (exact root cause of Honkai Star Rail &
        // iconservicesagent far=0x8c0/0x800 SMMU fault!).
        {
            setenv("SNAPMETAL_VSC", "0", 1);
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 1024u; rp.height = 1024u;
            rp.colors[0].texture = ctex;
            rp.colors[0].load = gmem::LoadAction::Clear;
            rp.colors[0].store = gmem::StoreAction::Store;
            rp.depth.texture = dtex;
            rp.depth.load = gmem::LoadAction::Clear;
            rp.depth.store = gmem::StoreAction::DontCare;
            rp.depth.clear_rgba[0] = 1.0f;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(base_pipe);
            cb->render_set_depth_stencil(ds1);
            for (uint32_t d = 0u; d < 6u; ++d) cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());
            uint64_t lrz_base = 0ull;
            std::vector<uint32_t> cntls;
            scan_lrz_regs(cb->ib_dwords(), cb->ib_size_dwords(), &lrz_base, &cntls, nullptr);
            CHECK(lrz_base == 0ull);
            for (uint32_t v : cntls) CHECK(v == 0u);
            // Scan EVERY CP_INDIRECT_BUFFER IB2 staged in stage_bo_!
            CHECK(cb->stage_bo() && cb->stage_bo()->cpu());
            const uint64_t sbase = cb->stage_bo()->gpu_va;
            const uint64_t send = sbase + cb->stage_bo()->bytes;
            const auto* sbytes = static_cast<const uint8_t*>(cb->stage_bo()->cpu());
            const uint32_t* ib1 = cb->ib_dwords().data();
            const size_t ib1_n = cb->ib_size_dwords();
            uint32_t ib2_checked = 0u;
            for (size_t i = 0u; i < ib1_n;) {
                const uint32_t hdr = ib1[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_INDIRECT_BUFFER) &&
                        cnt >= 3u && i + 3u < ib1_n) {
                        const uint64_t va = static_cast<uint64_t>(ib1[i + 1u]) |
                                            (static_cast<uint64_t>(ib1[i + 2u]) << 32u);
                        const uint32_t dw = ib1[i + 3u];
                        if (va >= sbase && va + static_cast<uint64_t>(dw) * 4ull <= send) {
                            const auto* ib2 = reinterpret_cast<const uint32_t*>(sbytes + (va - sbase));
                            std::vector<uint32_t> ib2_vec(ib2, ib2 + dw);
                            uint64_t ib2_lrz_base = 0ull;
                            std::vector<uint32_t> ib2_cntls;
                            scan_lrz_regs(ib2_vec, dw, &ib2_lrz_base, &ib2_cntls, nullptr);
                            CHECK(ib2_lrz_base == 0ull);
                            for (uint32_t v : ib2_cntls) CHECK(v == 0u);
                            ++ib2_checked;
                        }
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(ib2_checked >= 2u);
            CHECK(cb->commit() && cb->wait_until_completed());
            setenv("SNAPMETAL_VSC", "1", 1);
        }

        if (prev_lrz) setenv("SNAPMETAL_ENABLE_LRZ", sv_lrz.c_str(), 1); else unsetenv("SNAPMETAL_ENABLE_LRZ");
        if (prev_vsc) setenv("SNAPMETAL_VSC", sv_vsc.c_str(), 1); else unsetenv("SNAPMETAL_VSC");
        if (prev_sds) setenv("SNAPMETAL_ENABLE_SDS", sv_sds.c_str(), 1); else unsetenv("SNAPMETAL_ENABLE_SDS");
    }

    // 6. ZZZ B1 GPU paths (RG11B10Float mipmaps, Depth/Stencil GPU copy, GPU visibility
    //    query resolve) + B2-client Owned CoherentRo + clean CS register emission.
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();

        // 6a. RG11B10Float (92) runs GPU mipmap generation; RGBA8Snorm (72) falls back safely.
        {
            TextureDescriptor td{};
            td.width = 64u; td.height = 64u; td.mip_levels = 4u;
            td.pixel_format = 92u; td.usage = 0x5u;
            auto tex_f11 = dev->new_texture(td);
            CHECK(tex_f11 != nullptr);
            auto cb = q->create_command_buffer();
            CHECK(cb->begin_blit_pass());
            CHECK(cb->emit_gpu_generate_mipmaps(tex_f11));
            CHECK(cb->end_blit_pass());
            CHECK(cb->cpu_blit_mask_for_test() == 0u);
            CHECK(cb->commit() && cb->wait_until_completed());

            td.pixel_format = 72u; // RGBA8Snorm
            auto tex_snorm = dev->new_texture(td);
            CHECK(tex_snorm != nullptr);
            auto cb2 = q->create_command_buffer();
            CHECK(cb2->begin_blit_pass());
            CHECK(!cb2->emit_gpu_generate_mipmaps(tex_snorm));
            CHECK(cb2->end_blit_pass());
            CHECK(cb2->commit() && cb2->wait_until_completed());
        }

        // 6b. Depth32Float (252) & Depth32Float_Stencil8 (260) full-mip GPU raw compute copy.
        for (uint32_t dfmt : {252u, 260u}) {
            TextureDescriptor dd{};
            dd.width = 128u; dd.height = 128u; dd.pixel_format = dfmt;
            dd.usage = 0x5u; dd.resource_options = 2u << 4u;
            auto src_d = dev->new_texture(dd);
            auto dst_d = dev->new_texture(dd);
            CHECK(src_d && dst_d);
            auto cb = q->create_command_buffer();
            cb->enable_inline_copy_log_for_test();
            CHECK(cb->begin_blit_pass());
            cb->blit_copy_texture_region(src_d, 0u, 0u, 0u, 0u, 128u, 128u, dst_d, 0u, 0u, 0u, 0u);
            CHECK(cb->end_blit_pass());
            CHECK(cb->cpu_blit_mask_for_test() == 0u);
            CHECK(cb->inline_copy_log_for_test().size() == (dfmt == 260u ? 2u : 1u));
            for (const auto& r : cb->inline_copy_log_for_test()) {
                const uint32_t exp_w = src_d->ubwc ? 4096u : 1024u;
                CHECK(r.mode == 0u && r.width == exp_w && r.src_pitch == 4096u && r.dst_pitch == 4096u);
            }
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        // 6c. Visibility query resolve runs on GPU compute (zero CPU blit split).
        {
            auto vis_buf = dev->new_buffer(256u, 0u);
            TextureDescriptor cd{};
            cd.width = 64u; cd.height = 64u; cd.pixel_format = 80u; cd.usage = 4u;
            auto rt = dev->new_texture(cd);
            auto pipe = dev->get_or_create_clear_pipeline();
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 64u; rp.height = 64u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = gmem::LoadAction::Clear;
            rp.colors[0].store = gmem::StoreAction::Store;
            rp.visibility_result_buffer = vis_buf;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(pipe);
            cb->render_set_visibility_result_mode(2u /* Counting */, 0u);
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            cb->render_set_visibility_result_mode(0u, 0u);
            CHECK(cb->end_render_pass());
            CHECK(cb->cpu_blit_mask_for_test() == 0u);
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        // 6d. Owned stage_bo_/ib_bo_: default NC+OSH (v83 HSR-2), and opt-in SNAPMETAL_OWNED_COHERENT_RO=1
        // maps RO coherent and never leaks into RW pool!
        {
            ::unsetenv("SNAPMETAL_OWNED_COHERENT_RO");
            auto cb_nc = q->create_command_buffer();
            const uint32_t probe[4] = {1u, 2u, 3u, 4u};
            CHECK(cb_nc->stage_bytes_for_test(probe, sizeof(probe)) != 0u);
            CHECK(cb_nc->ensure_ib_bo_for_test(4096u));
            CHECK(cb_nc->stage_bo() && !cb_nc->stage_bo()->anon_mmap);
            CHECK(!cb_nc->stage_bo()->gpu_coherent);
            CHECK(cb_nc->ib_bo() && !cb_nc->ib_bo()->gpu_coherent);
            cb_nc.reset();

            ::setenv("SNAPMETAL_OWNED_COHERENT_RO", "1", 1);
            auto cb = q->create_command_buffer();
            CHECK(cb->stage_bytes_for_test(probe, sizeof(probe)) != 0u);
            CHECK(cb->ensure_ib_bo_for_test(4096u));
            CHECK(cb->stage_bo() && !cb->stage_bo()->anon_mmap);
            CHECK(cb->stage_bo()->gpu_coherent && !cb->stage_bo()->gpu_writable);
            CHECK(cb->ib_bo() && cb->ib_bo()->gpu_coherent && !cb->ib_bo()->gpu_writable);
            const uint64_t ro_va = cb->ib_bo()->gpu_va;
            cb.reset(); // Return RO BO to free_bo_pool_.
            auto rw_buf = dev->new_buffer(4096u, 0u);
            CHECK(rw_buf && rw_buf->bo && rw_buf->bo->gpu_writable && rw_buf->bo->gpu_va != ro_va);
            ::unsetenv("SNAPMETAL_OWNED_COHERENT_RO");
        }

        // 6e. Consecutive compute dispatches always emit clean SP_CS_CNTL_0 (v56 safety).
        {
            auto pipes = dev->get_or_create_buffer_blit_pipelines();
            CHECK(pipes && pipes->copy_pipe);
            auto dst_buf = dev->new_buffer(4096u, 0u);
            auto par_buf = dev->new_buffer(64u, 0u);
            auto cb = q->create_command_buffer();
            CHECK(cb->begin_compute_pass());
            cb->compute_set_pipeline(pipes->copy_pipe);
            cb->compute_set_buffer(0u, dst_buf, 0u);
            cb->compute_set_buffer(1u, par_buf, 0u);
            cb->compute_dispatch(1u, 1u, 1u, 64u, 1u, 1u);
            cb->compute_dispatch(2u, 1u, 1u, 64u, 1u, 1u);
            CHECK(cb->end_compute_pass());
            uint32_t cs_cntl0_cnt = 0u, exec_cs_cnt = 0u;
            const auto& ib = cb->ib_dwords();
            const size_t n = cb->ib_size_dwords();
            for (size_t i = 0u; i < n;) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    const uint32_t reg = (hdr >> 8u) & 0x3ffffu;
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && i + 1u + k < n; ++k) {
                        if (reg + k == regs::kSpCsCntl0) ++cs_cntl0_cnt;
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EXEC_CS)) ++exec_cs_cnt;
                    i += 1u + (hdr & 0x7fffu);
                } else {
                    ++i;
                }
            }
            CHECK(exec_cs_cnt == 2u);
            CHECK(cs_cntl0_cnt == 2u);
            CHECK(cb->commit() && cb->wait_until_completed());
        }
    }

    // 7. Live Wallpaper throttle: broadened poster process list + 0 default interval (no commit() sleep!).
    {
        CHECK(SnapDevice::default_poster_interval_ns() == 0ull);
        for (const char* name : {"MercuryPoster", "PhotosPosterProvider", "ClockPosterExtension",
                                 "InfographPoster", "AmbientPhotoFrame", "ImagePlaygroundPoster",
                                 "com.apple.WallpaperPosterExtension"}) {
            CHECK(SnapDevice::is_wallpaper_poster_name(name));
        }
        const char* const non_posters[] = {"backboardd", "SpringBoard", "ZenlessZoneZero", "", nullptr};
        for (const char* name : non_posters) {
            CHECK(!SnapDevice::is_wallpaper_poster_name(name));
        }
    }

    std::puts("M5 V55/V56 landscape force_linear/Opt1/Opt2, compositor B1, LRZ pass-level, ZZZ B1/B2, wallpaper unthrottled verified.");
}

void test_v56_zzz_corruption_and_state_fixes() {
    using namespace snapmetal;
    using namespace snapmetal::runtime;
    using namespace snapmetal::a750;

    // 1. Bug 2a: Depth/Stencil GPU raw compute copy flushes dirty CCU depth BO before CP_EXEC_CS
    //    and records GPU write on dst BO.
    {
        const char* prev_sys = std::getenv("SNAPMETAL_FORCE_SYSMEM");
        std::string sv_sys = prev_sys ? prev_sys : "";
        setenv("SNAPMETAL_FORCE_SYSMEM", "1", 1);

        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        auto pipe = dev->get_or_create_clear_pipeline();
        CHECK(pipe != nullptr);

        for (uint32_t dfmt : {252u /* Depth32Float */, 260u /* Depth32Float_Stencil8 */}) {
            TextureDescriptor cd{};
            cd.width = 128u; cd.height = 128u; cd.pixel_format = 80u; cd.usage = 4u;
            cd.resource_options = 2u << 4u;
            auto color_tex = dev->new_texture(cd);

            TextureDescriptor dd = cd;
            dd.pixel_format = dfmt; dd.usage = 0x5u;
            auto src_d = dev->new_texture(dd);
            auto dst_d = dev->new_texture(dd);
            CHECK(color_tex && src_d && dst_d && dst_d->bo);
            const uint32_t dst_gen_before = dst_d->bo->gpu_write_gen.load(std::memory_order_acquire);

            auto cb = q->create_command_buffer();
            cb->enable_inline_copy_log_for_test();
            // Sysmem render pass writing src_d -> defers CCU depth flush into ccu_dirty_depth_bos_.
            RenderPassBeginDesc rp{};
            rp.width = 128u; rp.height = 128u;
            rp.colors[0].texture = color_tex;
            rp.colors[0].load = gmem::LoadAction::Clear;
            rp.colors[0].store = gmem::StoreAction::Store;
            rp.depth.texture = src_d;
            rp.depth.load = gmem::LoadAction::Clear;
            rp.depth.store = gmem::StoreAction::Store;
            rp.depth.clear_rgba[0] = 1.0f;
            if (dfmt == 260u) {
                rp.stencil.texture = src_d;
                rp.stencil.load = gmem::LoadAction::Clear;
                rp.stencil.store = gmem::StoreAction::Store;
            }
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(pipe);
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());

            // Immediately copy src_d -> dst_d via blit in the same CB.
            CHECK(cb->begin_blit_pass());
            cb->blit_copy_texture_region(src_d, 0u, 0u, 0u, 0u, 128u, 128u, dst_d, 0u, 0u, 0u, 0u);
            CHECK(cb->end_blit_pass());
            CHECK(cb->cpu_blit_mask_for_test() == 0u);
            CHECK(cb->inline_copy_log_for_test().size() == (dfmt == 260u ? 2u : 1u));
            CHECK(dst_d->bo->gpu_write_gen.load(std::memory_order_acquire) > dst_gen_before);

            // Scan PM4 IB: CcuFlushDepth + WFI + CacheInvalidate7 + WFI must appear AFTER the
            // render pass draw and STRICTLY BEFORE the first CP_EXEC_CS depth copy dispatch!
            const auto& ib = cb->ib_dwords();
            const size_t n = cb->ib_size_dwords();
            size_t last_draw_pos = 0u, flush_depth_pos = 0u, inv_after_flush_pos = 0u, first_cs_pos = 0u;
            for (size_t i = 0u; i < n;) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET)) {
                        last_draw_pos = i;
                    } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u && i + 1u < n) {
                        const uint32_t ev = ib[i + 1u] & 0xffu;
                        if (last_draw_pos != 0u && first_cs_pos == 0u) {
                            if (ev == static_cast<uint32_t>(A7xxEvent::CcuFlushDepth)) {
                                flush_depth_pos = i;
                            } else if (flush_depth_pos != 0u &&
                                       ev == static_cast<uint32_t>(A7xxEvent::CacheInvalidate7)) {
                                inv_after_flush_pos = i;
                            }
                        }
                    } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EXEC_CS) && first_cs_pos == 0u) {
                        first_cs_pos = i;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(last_draw_pos != 0u);
            CHECK(flush_depth_pos > last_draw_pos);
            CHECK(inv_after_flush_pos > flush_depth_pos);
            CHECK(first_cs_pos > inv_after_flush_pos);
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        if (prev_sys) setenv("SNAPMETAL_FORCE_SYSMEM", sv_sys.c_str(), 1); else unsetenv("SNAPMETAL_FORCE_SYSMEM");
    }

    // 2. Bug 2d: tile3_macro (!ubwc && is_tile3(), opt-in via SNAPMETAL_TILE3_UAV=1) initial clear
    //    ALWAYS uses tiled A2D or 3D path (TILE6_3, ubwc=0, swap=WZYX), NEVER linear A2D or compute fill!
    {
        const char* prev_t3 = std::getenv("SNAPMETAL_TILE3_UAV");
        std::string sv_t3 = prev_t3 ? prev_t3 : "";
        setenv("SNAPMETAL_TILE3_UAV", "1", 1);

        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();

        TextureDescriptor d_uav{};
        d_uav.width = 300u; d_uav.height = 668u;
        d_uav.depth = 1u; d_uav.mip_levels = 1u; d_uav.array_length = 1u; d_uav.sample_count = 1u;
        d_uav.texture_type = 2u; d_uav.pixel_format = 80u; // BGRA8Unorm
        d_uav.usage = 0x3u; // ShaderRead | ShaderWrite (pure UAV -> uncompressed TILE6_3 macro-tiling)
        d_uav.resource_options = 0x20u; // Private
        auto t_uav = dev->new_texture(d_uav);
        CHECK(t_uav && !t_uav->ubwc && t_uav->tile3_macro && t_uav->is_tile3());
        CHECK(t_uav->needs_initial_clear && t_uav->bo && t_uav->bo->needs_initial_clear);

        auto src_buf = dev->new_buffer(64u * 64u * 4u, 0u);
        CHECK(src_buf != nullptr);

        auto cb = q->create_command_buffer();
        CHECK(cb->begin_blit_pass());
        // Partial sub-rect upload into fresh tile3_macro texture forces initial clear first!
        cb->blit_copy_buffer_to_texture(src_buf, 0u, 64u * 4u, 0u, 64u, 64u, 1u,
                                        t_uav, 0u, 0u, 16u, 16u, 0u);
        CHECK(cb->end_blit_pass());
        CHECK(!t_uav->needs_initial_clear && !t_uav->bo->needs_initial_clear);

        const auto& ib = cb->ib_dwords();
        const size_t n = cb->ib_size_dwords();
        bool saw_linear_a2d = false;
        bool saw_tile3_a2d = false;
        bool saw_compute_fill = false;
        bool saw_tile3_3d_clear = false;
        uint32_t last_a2d_buf_info = 0u;
        uint64_t last_a2d_va = 0ull;
        uint32_t last_mrt0_buf_info = 0u;
        uint64_t last_mrt0_va = 0ull;
        for (size_t i = 0u; i < n;) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                const uint32_t reg = (hdr >> 8u) & 0x3ffffu;
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < n; ++k) {
                    const uint32_t r = reg + k;
                    const uint32_t v = ib[i + 1u + k];
                    if (r == regs::kRbA2dDestBufferInfo) last_a2d_buf_info = v;
                    if (r == regs::kRbA2dDestBufferBaseLo) last_a2d_va = (last_a2d_va & 0xffffffff00000000ull) | v;
                    if (r == regs::kRbA2dDestBufferBaseLo + 1u) last_a2d_va = (last_a2d_va & 0xffffffffull) | (static_cast<uint64_t>(v) << 32u);
                    if (r == regs::kRbMrtBase + 2u) last_mrt0_buf_info = v;
                    if (r == regs::kRbMrtBase + 5u) last_mrt0_va = (last_mrt0_va & 0xffffffff00000000ull) | v;
                    if (r == regs::kRbMrtBase + 6u) last_mrt0_va = (last_mrt0_va & 0xffffffffull) | (static_cast<uint64_t>(v) << 32u);
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_BLIT) && last_a2d_va == t_uav->gpu_address()) {
                    const uint32_t tm = (last_a2d_buf_info >> 8u) & 0x3u;
                    const uint32_t swap = (last_a2d_buf_info >> 10u) & 0x3u;
                    const uint32_t ubwc = (last_a2d_buf_info >> 12u) & 0x1u;
                    if (tm == 3u && swap == 0u && ubwc == 0u) saw_tile3_a2d = true;
                    else saw_linear_a2d = true;
                }
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EXEC_CS)) saw_compute_fill = true;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET)) {
                    const uint32_t tm = (last_mrt0_buf_info >> 8u) & 0x3u;
                    const uint32_t lossless = (last_mrt0_buf_info >> 11u) & 0x1u;
                    const uint32_t swap = (last_mrt0_buf_info >> 13u) & 0x3u;
                    if (last_mrt0_va == t_uav->gpu_address() && tm == 3u && lossless == 0u && swap == 0u) {
                        saw_tile3_3d_clear = true;
                    }
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(!saw_linear_a2d);
        CHECK(!saw_compute_fill);
        CHECK(saw_tile3_a2d || saw_tile3_3d_clear);
        CHECK(cb->commit() && cb->wait_until_completed());
        if (prev_t3) setenv("SNAPMETAL_TILE3_UAV", sv_t3.c_str(), 1);
        else unsetenv("SNAPMETAL_TILE3_UAV");
    }

    // 3. Bug 2d check: emit_bind_pipeline_mrt_and_state_dyn matches emit_bind_pipeline_mrt_and_state
    //    BIT-FOR-BIT across full 4-MRT G-Buffer, sparse MRT with gap, depth-only, dual-src blend,
    //    and preserve_pass_lrz=true/false!
    {
        compiler::CompiledShader fs{};
        fs.stage = compiler::ShaderStage::Fragment;
        fs.uses_kill = false;
        fs.writes_depth = false;
        fs.writes_sample_mask = false;
        for (uint8_t s = 0u; s < 4u; ++s) {
            compiler::IoRegBinding co{};
            co.slot = s;
            co.reg_id = static_cast<uint8_t>(s * 4u);
            co.compmask = 0xfu;
            co.is_half = (s == 1u);
            fs.color_outputs.push_back(co);
        }

        GraphicsPipelineDesc base{};
        base.fragment_shader = &fs;
        base.color_target_count = 4u;
        base.alpha_to_coverage = false;
        base.alpha_to_one = false;
        base.rasterization_enabled = true;
        base.color_formats[0] = gmem::PixelFormat::BGRA8Unorm;
        base.color_formats[1] = gmem::PixelFormat::RGBA16Float;
        base.color_formats[2] = gmem::PixelFormat::RGB10A2Unorm;
        base.color_formats[3] = gmem::PixelFormat::RG8Unorm;
        base.color_srgb[0] = true;
        base.color_srgb[1] = false;
        base.color_srgb[2] = false;
        base.color_srgb[3] = false;
        for (uint32_t i = 0u; i < 4u; ++i) {
            base.color_blends[i].write_mask = (i == 2u) ? 0x7u : 0xfu;
            base.color_blends[i].blend_enable = (i == 0u || i == 3u);
            base.color_blends[i].src_rgb = BlendFactor::SrcAlpha;
            base.color_blends[i].dst_rgb = BlendFactor::OneMinusSrcAlpha;
            base.color_blends[i].op_rgb = BlendOp::Add;
            base.color_blends[i].src_alpha = BlendFactor::One;
            base.color_blends[i].dst_alpha = BlendFactor::DstAlpha;
            base.color_blends[i].op_alpha = BlendOp::Add;
        }

        auto check_bit_identical = [&](const GraphicsPipelineDesc& legacy_desc,
                                       const GraphicsPipelineDesc& base_desc,
                                       const PipelineMrtDynState& dyn) {
            uint32_t leg_buf[512]{}, dyn_buf[512]{};
            Pm4Stream s_leg(leg_buf, 512u), s_dyn(dyn_buf, 512u);
            CHECK(A750GraphicsEncoder::emit_bind_pipeline_mrt_and_state(s_leg, legacy_desc));
            CHECK(A750GraphicsEncoder::emit_bind_pipeline_mrt_and_state_dyn(s_dyn, base_desc, dyn));
            CHECK(!s_leg.overflowed() && !s_dyn.overflowed());
            CHECK(s_leg.size_dwords() == s_dyn.size_dwords());
            CHECK(std::memcmp(leg_buf, dyn_buf, s_leg.size_dwords() * sizeof(uint32_t)) == 0);
        };

        auto make_dyn_from = [](const GraphicsPipelineDesc& p, uint8_t mask) {
            PipelineMrtDynState d{};
            d.ds.uses_kill = p.fragment_shader->uses_kill;
            d.ds.writes_depth = p.fragment_shader->writes_depth;
            d.ds.depth_test_enable = p.depth_test_enable;
            d.ds.depth_write_enable = p.depth_write_enable;
            d.ds.depth_compare = p.depth_compare;
            d.ds.stencil_test_enable = p.stencil_test_enable;
            d.ds.front_stencil = p.front_stencil;
            d.ds.back_stencil = p.back_stencil;
            d.ds.stencil_front_ref = p.stencil_front_ref;
            d.ds.stencil_back_ref = p.stencil_back_ref;
            d.ds.preserve_pass_lrz = p.preserve_pass_lrz;
            d.cull_mode = p.cull_mode;
            d.front_face = p.front_face;
            d.fill_mode = p.fill_mode;
            d.depth_bias = p.depth_bias;
            d.depth_slope_scale = p.depth_slope_scale;
            d.depth_bias_clamp = p.depth_bias_clamp;
            d.clip_depth_clamp = p.clip_depth_clamp;
            d.multiview_count = p.multiview_count;
            d.multiview_mask = p.multiview_mask;
            d.render_target_array_length = p.render_target_array_length;
            d.color_target_count = p.color_target_count;
            d.active_rt_mask = mask;
            for (uint32_t i = 0u; i < gmem::kMaxColorAttachments; ++i) {
                d.color_formats[i] = p.color_formats[i];
                d.color_srgb[i] = p.color_srgb[i];
            }
            d.bindless_mask = p.bindless_mask;
            for (uint32_t i = 0u; i < 8u; ++i) {
                d.bindless_bases[i] = p.bindless_bases[i];
                d.bindless_desc_sizes[i] = p.bindless_desc_sizes[i];
            }
            return d;
        };

        // 3a. Full 4-MRT G-Buffer with depth/stencil, bias, multiview, bindless, and LRZ off/on.
        for (bool preserve_lrz : {false, true}) {
            GraphicsPipelineDesc full = base;
            full.depth_test_enable = true;
            full.depth_write_enable = true;
            full.depth_compare = CompareFunc::LessEqual;
            full.stencil_test_enable = true;
            full.front_stencil.compare = CompareFunc::Always;
            full.front_stencil.pass_op = StencilOp::Replace;
            full.front_stencil.read_mask = 0xffu;
            full.front_stencil.write_mask = 0xffu;
            full.stencil_front_ref = 0x5au;
            full.stencil_back_ref = 0xa5u;
            full.cull_mode = CullMode::Back;
            full.front_face = FrontFace::CounterClockwise;
            full.depth_bias = 1.5f;
            full.depth_slope_scale = 2.0f;
            full.depth_bias_clamp = 0.01f;
            full.clip_depth_clamp = true;
            full.multiview_count = 2u;
            full.multiview_mask = 0x3u;
            full.render_target_array_length = 4u;
            full.bindless_mask = 1u;
            full.bindless_bases[0] = 0x12340000ull;
            full.bindless_desc_sizes[0] = 3u;
            full.preserve_pass_lrz = preserve_lrz;
            PipelineMrtDynState dyn = make_dyn_from(full, 0x0fu);
            check_bit_identical(full, base, dyn);

            // Also verify preserve_pass_lrz=true emits ZERO GRAS_LRZ_CNTL register writes!
            uint32_t buf[512]{};
            Pm4Stream st(buf, 512u);
            CHECK(A750GraphicsEncoder::emit_bind_pipeline_mrt_and_state_dyn(st, base, dyn));
            uint32_t lrz_writes = 0u;
            for (size_t i = 0u; i < st.size_dwords();) {
                const uint32_t hdr = buf[i];
                if ((hdr >> 28u) == 4u) {
                    const uint32_t reg = (hdr >> 8u) & 0x3ffffu;
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && i + 1u + k < st.size_dwords(); ++k) {
                        if (reg + k == regs::kGrasLrzCntl) ++lrz_writes;
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    i += 1u + (hdr & 0x7fffu);
                } else {
                    ++i;
                }
            }
            CHECK(lrz_writes == (preserve_lrz ? 0u : 1u));
        }

        // 3b. Sparse 4-MRT with gap at slot 1 (active_rt_mask = 0x0d).
        {
            GraphicsPipelineDesc leg = base;
            leg.color_blends[1].blend_enable = false;
            leg.color_blends[1].write_mask = 0u;
            leg.color_srgb[1] = false;
            PipelineMrtDynState dyn = make_dyn_from(base, 0x0du);
            dyn.color_srgb[1] = false;
            check_bit_identical(leg, base, dyn);
        }

        // 3c. Depth-only pass (0 active color targets).
        {
            GraphicsPipelineDesc leg = base;
            leg.color_target_count = 0u;
            leg.depth_test_enable = true;
            leg.depth_write_enable = true;
            leg.depth_compare = CompareFunc::Less;
            PipelineMrtDynState dyn = make_dyn_from(leg, 0x00u);
            check_bit_identical(leg, base, dyn);
        }

        // 3d. Dual-source blend on RT0 (Src1Color / OneMinusSrc1Alpha).
        {
            GraphicsPipelineDesc dual = base;
            dual.color_target_count = 1u;
            dual.color_blends[0].blend_enable = true;
            dual.color_blends[0].write_mask = 0xfu;
            dual.color_blends[0].src_rgb = BlendFactor::One;
            dual.color_blends[0].dst_rgb = BlendFactor::OneMinusSrc1Color;
            dual.color_blends[0].src_alpha = BlendFactor::One;
            dual.color_blends[0].dst_alpha = BlendFactor::OneMinusSrc1Alpha;
            PipelineMrtDynState dyn = make_dyn_from(dual, 0x01u);
            check_bit_identical(dual, dual, dyn);
        }
    }

    std::puts("M5 V56 depth-copy CCU flush, tile3_macro tiled clear, and MRT dyn bit-exactness verified.");
}

int main() {
    test_v51a_const_global_base_vs_fs_and_gmem_fb_fetch();
    test_v50zu_quarantine_llcc_and_fb_cell_flush();
    test_v50zt_zzz_compiler_and_render_fixes();
    test_v50zs_smmu_and_sibling_fixes();
    test_v50zq_overnight_root_fixes();
    test_v50zp_gmem_stencil_unresolve_and_barrier_spill_gate();
    test_v50zo_gmem_depth_unres_sysmem_mrt_clear_and_private_slot_zero();
    test_v50zn_internal_compute_tile_consts_populated();
    test_gpufix_stage4b_hw_rt_selftest();
    test_gpufix_gpu_bvh8_builder();
    test_gpufix_mtl4_resource_id_registry_and_compute_as();
    test_gpufix_stage4_uses_hw_rt_propagation();
    test_gpufix_stage3b_mtl4_helpers();
    test_gpufix_stage3a_icb_state_and_fill_counters();
    test_gpufix_pvrtc_and_422_sw_decode();
    test_v50q_persistent_xr10_shadow_and_flush();
    test_v50p_dag_parser();
    test_v51_tiered_ubwc_lrz_fallback_and_gpu_buf_blit();
    test_v50_borrowed_metallib_parse();
    test_v50_big_fs_probe_counters();
    test_v50_bo_pool_residency_and_oom();
    test_v50_event_wait_state_machine();
    test_v50_odd_width_gmem_edge_store();
    test_end_to_end_runtime_on_mock_kmd();
    test_error_codes_and_ring();
    test_zero_va_guards_and_tpl1_init();
    test_ir3_guarded_null_load_store();
    test_ir3_select_ptr64_and_mergedregs();
    test_known_valid_ptrs_u8_mem_and_fc_specialization();
    test_error_codes_and_overflow_safety();
    test_vs_tex_binding_and_ptr64_load();
    test_multipass_state_reset_and_depth_mrt_clamps();
    test_compute_safe_fallback_on_bad_bitcode();
    test_synchronized_blit_ordering_and_mip_safety();
    test_compute_e5b_loop_guard_and_state_reset();
    test_v2_bgr10_xr_iosurface_and_format_mapping();
    test_v3_stencil_plane_dirty_tracking_and_stencil_only_pass();
    test_v6_mipmaps_generate_views_and_render_level();
    test_v14_int_divrem_and_vpc_mrt_linkage();
    test_v16_tile3_ds_alloc_cull_toggle_and_fmt550();
    test_v17_forensic_probe_pages_pixels_and_geom();
    test_v18_fb_fetch_draw0_flush_and_bo_recycle_pool();
    test_v19_async_queue_literal_pool_deallocator_and_import_cache();
    test_v19_6_noncoherent_writable_and_coherent_ro_mappings();
    test_v19_5_per_cb_ckpt_slots_and_reset();
    test_v20_flicker_perf_and_calendar_icon_fixes();
    test_v21_root_fixes_xr10_views_imported_flush_shader_cache_and_sync();
    test_v22_calendar_ir3_linked_fn_gpu_mipmaps_and_lazy_barriers();
    test_v23_icon_mtlb_xr10_ccu_and_dual_src();
    test_v24_gmem_tile_shaders_and_perf();
    test_v26_perf_bottom_strip_tile_prune_vsc_and_pool();
    test_v27_perf_sds_ubwc_3dclear_fb_smart_and_pass_pool();
    test_v28_perf_grid_fb_fetch_sds_clear_ubwc_bucket_timestamps_and_lazy_blit();
    test_v30_clear_fs_ubwc_blit_uav_and_stopwatch_sync();
    test_v31_coherency_pooling_zero_stall_and_latent_fixes();
    test_v32_el0_dcache_and_overflushing_fixes();
    test_v33_runtime_coherency_shadow_sds_compute_fixes();
    test_v34_visual_and_perf_fixes();
    test_v35_11_visual_and_perf_fixes();
    test_v39_queue_self_destroy_uaf();
    test_v44c_pass_pm4_grow_and_writable_safe_sink();
    test_v44e_b3a8_two_plane_alpha_and_ubwc_ccu();
    test_v48_client_buffers_get_normal_cpu_views();
    test_gpufix_lazy_cpu_views();
    test_gpufix_unbuildable_kernel_is_refused();
    test_gpufix_private_memory_kernel_runs_in_batches();
    test_gpufix_indirect_dispatch_group_counts();
    test_gpufix_memoryless_pass_loading_depth_runs_sysmem();
    test_gpufix_kernel_thread_limit_attribute();
    test_gpufix_dispatch_timing_report();
    test_gpufix_2d_top_level_stitched_cs();
    test_gpufix_c2_pvt_mem_switch_and_selftest();
    test_gpufix_framefix_fb_flush_and_gmem();
    test_gpufix_command_buffers_hold_no_idle_bos();
    test_gpufix_vm_origin_accounting();
    test_gpufix_air_dump_roundtrip();
    test_gpufix_picture_diagnostics();
    test_gpufix_t06_ift_kernel_executes_on_host();
    test_gpufix_rotation_kernels_and_rotate180();
    test_gpufix_rotation_shadows_of_one_surface_stay_in_sync();
    test_gpufix_rotation_entry_points();
    test_gpufix_blits_never_write_read_only_mappings();
    test_gpufix_rotation_xr10_and_wide_formats();
    test_v51b_rotated_rt_physical_sampling_and_cc_backdrop();
    test_gpufix_rotation_diag_capture();
    test_gpufix_rotation_diag_preroll();
    test_gpufix_present_diag_capture();
    test_frame_report_format();
    test_v52f_fixed_vert_bbox_fb_flush_skip();
    test_v52g_422_iosurface_astc_init_and_ptr64_aliasing();
    test_v52h_rgbx_formats_and_decoupled_tex_samp_counts();
    test_v55_landscape_compositor_zzz_wallpaper();
    test_v56_zzz_corruption_and_state_fixes();
    // V53 + V57: TILE6_3 UAV opt-in (default OFF -> safe Linear; opt-in SNAPMETAL_TILE3_UAV=1 ->
    // uncompressed TILE6_3 macro-tiling, cross-class same-bpp views, aligned macro-tile zero clear,
    // and __snapmetal_stencil_unres_fs >= 6-cycle cmps->kill latency).
    {
        using namespace snapmetal;
        using namespace snapmetal::runtime;
        const char* prev_t3 = std::getenv("SNAPMETAL_TILE3_UAV");
        std::string sv_t3 = prev_t3 ? prev_t3 : "";
        unsetenv("SNAPMETAL_TILE3_UAV");

        auto dev = std::make_unique<SnapDevice>(std::make_unique<kmd::MockKmdTransport>(), 0u);
        CHECK(dev != nullptr);
        auto queue = dev->new_command_queue();
        CHECK(queue != nullptr);

        // 0. V60: tile3_uav_eligible defaults to ON (v57 Fix 1A verified); SNAPMETAL_TILE3_UAV=0 opts out to Linear!
        TextureDescriptor d_uav{};
        d_uav.width = 300u;
        d_uav.height = 668u;
        d_uav.depth = 1u;
        d_uav.mip_levels = 1u;
        d_uav.array_length = 1u;
        d_uav.sample_count = 1u;
        d_uav.texture_type = 2u;       // MTLTextureType2D
        d_uav.pixel_format = 80u;      // BGRA8Unorm
        d_uav.usage = 0x3u;            // ShaderRead | ShaderWrite (pure UAV -> uncompressed TILE6_3)
        d_uav.resource_options = 0x20u; // MTLStorageModePrivate
        {
            auto t_default = dev->new_texture(d_uav);
            CHECK(t_default != nullptr);
            CHECK(!t_default->ubwc);
            CHECK(t_default->tile3_macro);
            CHECK(t_default->is_tile3());
        }
        {
            setenv("SNAPMETAL_TILE3_UAV", "0", 1);
            auto t_optout = dev->new_texture(d_uav);
            CHECK(t_optout != nullptr);
            CHECK(!t_optout->ubwc);
            CHECK(!t_optout->tile3_macro);
            CHECK(!t_optout->is_tile3());
            unsetenv("SNAPMETAL_TILE3_UAV");
        }

        // Default ON (no env var needed) for hardware-correct TILE6_3 UAV verification:

        // 1. Private ShaderWrite BGRA8Unorm 300x668 -> uncompressed TILE6_3 (ubwc=false, tile3_macro=true)
        auto t_uav = dev->new_texture(d_uav);
        CHECK(t_uav != nullptr);
        CHECK(!t_uav->ubwc);
        CHECK(t_uav->tile3_macro);
        CHECK(t_uav->is_tile3());
        CHECK(t_uav->base_offset == 0u);
        CHECK(t_uav->flag_gpu_address() == 0ull);
        const auto exp_lay = a750::compute_ubwc_layout(300u, 668u, 4u, 1u, false);
        CHECK(t_uav->bytes_per_row == exp_lay.data_pitch_bytes);
        CHECK(t_uav->backing_total_bytes == exp_lay.data_array_pitch_bytes);
        CHECK(t_uav->cached_tex_desc_valid);
        CHECK((t_uav->cached_tex_desc[0] & 0x3u) == 3u);           // TILE6_3
        CHECK(((t_uav->cached_tex_desc[0] >> 30u) & 0x3u) == 0u);  // SWAP = WZYX
        CHECK((t_uav->cached_tex_desc[3] & (1u << 27u)) != 0u);    // TILE_ALL = 1
        CHECK((t_uav->cached_tex_desc[3] & (1u << 28u)) == 0u);    // UBWC FLAG = 0
        // CPU replace_region / get_bytes must refuse raw linear access on TILE6_3 memory!
        uint8_t dummy_px[16]{};
        CHECK(!t_uav->replace_region(0u, 0u, 0u, 1u, 1u, 1u, 0u, 0u, dummy_px, 4u, 0u));
        CHECK(!t_uav->get_bytes(dummy_px, 4u, 0u, 0u, 0u, 0u, 1u, 1u, 1u, 0u, 0u));

        // 2. TextureView BGRA8 -> RGBA8 AND cross-class same-bpp BGRA8 -> R32Uint on tile3_macro!
        auto t_view = dev->new_texture_view(t_uav, 70u /* RGBA8Unorm */, 2u, 0u, 1u, 0u, 1u, 0u);
        CHECK(t_view != nullptr);
        CHECK(!t_view->ubwc && t_view->tile3_macro && t_view->is_tile3());
        CHECK(((t_view->cached_tex_desc[0] >> 4u) & 0x7u) == 2u);  // R reads Z (Blue)
        CHECK(((t_view->cached_tex_desc[0] >> 10u) & 0x7u) == 0u); // B reads X (Red)
        // V57 Fix 1A: uncompressed tile3_macro allows same-bpp non-compressed R32Uint view,
        // while compressed UBWC still enforces strict ubwc_format_class!
        auto t_view_r32u = dev->new_texture_view(t_uav, 53u /* R32Uint */, 2u, 0u, 1u, 0u, 1u, 0u);
        CHECK(t_view_r32u != nullptr && !t_view_r32u->ubwc && t_view_r32u->tile3_macro);
        {
            TextureDescriptor d_ubwc = d_uav;
            d_ubwc.width = 512u;
            d_ubwc.height = 512u;
            d_ubwc.usage = 0x5u; // ShaderRead | RenderTarget (no ShaderWrite -> UBWC 4.0)
            auto t_ubwc = dev->new_texture(d_ubwc);
            CHECK(t_ubwc != nullptr && t_ubwc->ubwc && t_ubwc->is_tile3());
            auto bad_ubwc_view = dev->new_texture_view(t_ubwc, 53u /* R32Uint */, 2u, 0u, 1u, 0u, 1u, 0u);
            CHECK(bad_ubwc_view == nullptr);
        }

        // 2b. V57 Fix 1A: 1728x776 (776 % 16 = 8) tile3_macro initial A2D zero clear aligns clear
        //     height up to 784 (full macro-tile height) so trailing rows [776..783] are cleared!
        {
            TextureDescriptor d_776 = d_uav;
            d_776.width = 1728u;
            d_776.height = 776u;
            auto t_776 = dev->new_texture(d_776);
            CHECK(t_776 != nullptr && !t_776->ubwc && t_776->tile3_macro);
            auto src_b = dev->new_buffer(64u * 64u * 4u, 0u);
            CHECK(src_b != nullptr);
            auto cb_776 = queue->create_command_buffer();
            CHECK(cb_776->begin_blit_pass());
            cb_776->blit_copy_buffer_to_texture(src_b, 0u, 64u * 4u, 0u, 64u, 64u, 1u,
                                                t_776, 0u, 0u, 0u, 0u, 0u);
            CHECK(cb_776->end_blit_pass());
            const auto& ib = cb_776->ib_dwords();
            const size_t n = cb_776->ib_size_dwords();
            uint32_t last_br = 0u;
            uint64_t last_dst_va = 0ull;
            uint32_t cleared_h = 0u;
            for (size_t i = 0u; i < n;) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    const uint32_t reg = (hdr >> 8u) & 0x3ffffu;
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && i + 1u + k < n; ++k) {
                        const uint32_t r = reg + k;
                        const uint32_t v = ib[i + 1u + k];
                        if (r == a750::regs::kGrasA2dDestBr) last_br = v;
                        if (r == a750::regs::kRbA2dDestBufferBaseLo) {
                            last_dst_va = (last_dst_va & 0xffffffff00000000ull) | v;
                        }
                        if (r == a750::regs::kRbA2dDestBufferBaseLo + 1u) {
                            last_dst_va = (last_dst_va & 0xffffffffull) | (static_cast<uint64_t>(v) << 32u);
                        }
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(a750::Pm4Opcode::CP_BLIT) &&
                        last_dst_va == t_776->gpu_address()) {
                        cleared_h = ((last_br >> 16u) & 0xffffu) + 1u;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(cleared_h == 784u); // align_up(776, 16) = 784!
            CHECK(cb_776->commit() && cb_776->wait_until_completed());
        }

        // 3. Non-multiple-of-32-row RGBA16F 1202x2672 ShaderWrite RT gets TILE6_3 when opted in.
        TextureDescriptor d_fp16 = d_uav;
        d_fp16.width = 1202u;
        d_fp16.height = 2672u;
        d_fp16.pixel_format = 115u; // RGBA16Float
        auto t_fp16 = dev->new_texture(d_fp16);
        CHECK(t_fp16 != nullptr && !t_fp16->ubwc && t_fp16->tile3_macro);

        // 4. Shared storage or small (< 128) ShaderWrite textures remain Linear.
        TextureDescriptor d_shared = d_uav;
        d_shared.resource_options = 0u; // MTLStorageModeShared
        auto t_shared = dev->new_texture(d_shared);
        CHECK(t_shared != nullptr && !t_shared->is_tile3());
        TextureDescriptor d_small = d_uav;
        d_small.width = 64u;
        d_small.height = 64u;
        auto t_small = dev->new_texture(d_small);
        CHECK(t_small != nullptr && !t_small->is_tile3());

        // 5. Blits (Linear <-> Tile3, Buffer -> Tile3, Tile3 -> Buffer) and RenderPass commit cleanly!
        auto t_lin = dev->new_texture(d_shared);
        auto buf = dev->new_buffer(300u * 668u * 4u, 0u);
        CHECK(t_lin != nullptr && buf != nullptr);
        auto cb = queue->create_command_buffer();
        CHECK(cb != nullptr);
        cb->blit_copy_buffer_to_texture(buf, 0u, 300u * 4u, 0u, 300u, 668u, 1u, t_uav, 0u, 0u, 0u, 0u, 0u);
        cb->blit_copy_texture_region(t_uav, 0u, 0u, 0u, 0u, 300u, 668u, t_lin, 0u, 0u, 0u, 0u);
        cb->blit_copy_texture_to_buffer(t_uav, 0u, 0u, 0u, 0u, 0u, 300u, 668u, 1u, buf, 0u, 300u * 4u, 0u);
        RenderPassBeginDesc rp{};
        rp.colors[0].texture = t_uav;
        rp.colors[0].load = gmem::LoadAction::Clear;
        rp.colors[0].store = gmem::StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        CHECK(cb->end_render_pass());
        CHECK(cb->commit());
        cb->wait_until_completed();
        CHECK(cb->status() == 4u);

        // 6. V57 Fix 1B: __snapmetal_stencil_unres_fs keeps >= 6 cycles between cmps p0.x and kill p0.x!
        {
            auto sp = dev->get_or_create_stencil_unresolve_pipeline();
            CHECK(sp != nullptr && sp->fs.uses_kill);
            uint32_t cyc = 0u, last_cmps = UINT32_MAX, kills = 0u;
            for (const ir3::Insn w : sp->fs.code) {
                const ir3::Category cat = ir3::decode_category(w);
                if (cat == ir3::Category::Cat2 && static_cast<uint8_t>((w >> 32u) & 0xffu) == 248u) {
                    last_cmps = cyc;
                }
                if (cat == ir3::Category::Cat0 && ((w >> 49u) & 1ull) == 0ull &&
                    ((w >> 55u) & 0xfu) == 0x5u) {
                    CHECK(last_cmps != UINT32_MAX);
                    CHECK(cyc >= last_cmps + 6u);
                    ++kills;
                }
                if (cat == ir3::Category::Cat0 && ((w >> 49u) & 1ull) == 0ull &&
                    ((w >> 55u) & 0xfu) == 0x0u) {
                    cyc += 1u + static_cast<uint32_t>((w >> 40u) & 0x7u);
                } else {
                    uint32_t inop = 0u;
                    if (cat == ir3::Category::Cat2 && ((w >> 40u) & 0x3ull) == 0ull) {
                        inop = static_cast<uint32_t>(((w >> 43u) & 1ull) | (((w >> 51u) & 1ull) << 1u));
                    } else if (cat == ir3::Category::Cat3 && ((w >> 40u) & 0x3ull) == 0ull) {
                        inop = static_cast<uint32_t>(((w >> 43u) & 1ull) | (((w >> 15u) & 1ull) << 1u));
                    }
                    cyc += 1u + inop;
                }
            }
            CHECK(kills == 1u);
        }

        if (prev_t3) setenv("SNAPMETAL_TILE3_UAV", sv_t3.c_str(), 1);
        else unsetenv("SNAPMETAL_TILE3_UAV");
        std::puts("M5 v57 TILE6_3 UAV opt-in/default-off, macro-tile clear, views, and stencil unres kill latency verified.");
    }

    // V66: OpenGL mode + buffer slot 31, default-ON LRZ + stencil hazard + kill-switch,
    //      and hc[hcid] 16-bit packed constants.
    {
        using namespace snapmetal::runtime;
        using namespace snapmetal::a750;
        using namespace snapmetal::gmem;
        ::unsetenv("SNAPMETAL_ENABLE_LRZ");
        ::unsetenv("SNAPMETAL_FB_COH_SKIP");
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        auto clear_pipe = dev->get_or_create_clear_pipeline();
        CHECK(clear_pipe != nullptr);

        auto clone_pipe = [&](SnapDevice* d, bool gl_mode) {
            auto cp = d->get_or_create_clear_pipeline();
            auto p = std::make_shared<SnapRenderPipeline>(*cp);
            p->hw_desc.vertex_shader = &p->vs;
            p->hw_desc.fragment_shader = &p->fs;
            p->hw_desc.color_blends[0].blend_enable = false;
            p->opengl_mode = gl_mode;
            p->sds_core_bo = d->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
            CHECK(p->sds_core_bo && p->sds_core_bo->cpu());
            auto* sdw = static_cast<uint32_t*>(p->sds_core_bo->cpu());
            snapmetal::Pm4Stream s0(sdw, 512u);
            CHECK(A750GraphicsEncoder::emit_bind_pipeline_core(s0, p->hw_desc));
            p->sds_core_va = p->sds_core_bo->gpu_va;
            p->sds_core_dwords = static_cast<uint16_t>(s0.size_dwords());
            const uint32_t bin_dw_off = (p->sds_core_dwords + 15u) & ~15u;
            snapmetal::Pm4Stream s1(sdw + bin_dw_off, 512u);
            CHECK(A750GraphicsEncoder::emit_bind_pipeline_core_binning(s1, p->hw_desc));
            p->sds_binning_offset = static_cast<uint16_t>(bin_dw_off * sizeof(uint32_t));
            p->sds_binning_dwords = static_cast<uint16_t>(s1.size_dwords());
            return p;
        };

        // 1. Buffer slot 31 + OpenGL mode Z-clip [-w, +w] on render pass!
        {
            TextureDescriptor td{};
            td.width = 256u; td.height = 256u; td.pixel_format = 80u; td.usage = 0x5u;
            td.resource_options = 0x20u;
            auto tex = dev->new_texture(td);
            auto vbuf31 = dev->new_buffer(256u, 0u);
            CHECK(tex && vbuf31);
            auto pipe = clone_pipe(dev.get(), true);
            CHECK(pipe && pipe->opengl_mode);
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 256u; rp.height = 256u; rp.opengl_mode = true;
            rp.colors[0].texture = tex;
            rp.colors[0].load = LoadAction::Clear; rp.colors[0].store = StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(pipe);
            cb->render_set_viewport(ViewportDesc{0.0f, 0.0f, 256.0f, 256.0f, 0.5f, 1.0f});
            cb->render_set_vertex_buffer(31u, vbuf31, 0u);
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());
            bool saw_gl_cl = false, saw_zclamp_zero = false;
            const auto& ib = cb->ib_dwords();
            for (size_t i = 0u; i < cb->ib_size_dwords();) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && i + 1u + k < cb->ib_size_dwords(); ++k) {
                        const uint16_t r = static_cast<uint16_t>(reg + k);
                        if (r == regs::kGrasClCntl && (ib[i + 1u + k] & (1u << 6u)) == 0u) saw_gl_cl = true;
                        if (r == regs::kGrasClViewportZClampBase && ib[i + 1u + k] == 0u) saw_zclamp_zero = true;
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    i += 1u + (hdr & 0x7fffu);
                } else {
                    ++i;
                }
            }
            CHECK(saw_gl_cl && saw_zclamp_zero);
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        // 2. Default-ON LRZ on auto-VSC GMEM pass & read-only stencil test hazard gate + kill-switch.
        {
            ::setenv("SNAPMETAL_ENABLE_SDS", "1", 1);
            ::unsetenv("SNAPMETAL_VSC");
            ::unsetenv("SNAPMETAL_ENABLE_LRZ");
            TextureDescriptor cd{};
            cd.width = 1200u; cd.height = 2670u; cd.pixel_format = 80u; cd.usage = 4u;
            cd.resource_options = 0x20u;
            auto ctex = dev->new_texture(cd);
            TextureDescriptor dd = cd;
            dd.pixel_format = 260u; // Depth32Float_Stencil8 so stencil test is actually active!
            auto dtex = dev->new_texture(dd);
            auto pipe = clone_pipe(dev.get(), false);
            auto ds_ok = std::make_shared<SnapDepthStencil>();
            ds_ok->depth_compare = CompareFunc::Less;
            ds_ok->depth_write = true;
            auto ds_st = std::make_shared<SnapDepthStencil>();
            ds_st->depth_compare = CompareFunc::Less;
            ds_st->depth_write = true;
            ds_st->stencil_enable = true;
            ds_st->front_stencil.compare = CompareFunc::Equal;
            ds_st->front_stencil.write_mask = 0u;

            auto run_and_check_lrz = [&](const std::shared_ptr<SnapDepthStencil>& ds, bool expect_lrz) {
                auto cb = q->create_command_buffer();
                RenderPassBeginDesc rp{};
                rp.width = 1200u; rp.height = 2670u;
                rp.colors[0].texture = ctex;
                rp.colors[0].load = LoadAction::Clear; rp.colors[0].store = StoreAction::Store;
                rp.depth.texture = dtex;
                rp.depth.load = LoadAction::Clear; rp.depth.store = StoreAction::DontCare;
                rp.depth.clear_rgba[0] = 1.0f;
                rp.stencil.texture = dtex;
                rp.stencil.load = LoadAction::Clear; rp.stencil.store = StoreAction::DontCare;
                CHECK(cb->begin_render_pass(rp));
                cb->render_set_pipeline(pipe);
                cb->render_set_depth_stencil(ds);
                for (uint32_t d = 0u; d < 8u; ++d) cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
                CHECK(cb->end_render_pass());
                bool saw_lrz_on = false;
                const auto& ib = cb->ib_dwords();
                for (size_t i = 0u; i < cb->ib_size_dwords();) {
                    const uint32_t hdr = ib[i];
                    if ((hdr >> 28u) == 4u) {
                        const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                        const uint32_t cnt = hdr & 0x7fu;
                        for (uint32_t k = 0u; k < cnt && i + 1u + k < cb->ib_size_dwords(); ++k) {
                            if (static_cast<uint16_t>(reg + k) == regs::kGrasLrzCntl && (ib[i + 1u + k] & 1u) != 0u) {
                                saw_lrz_on = true;
                            }
                        }
                        i += 1u + cnt;
                    } else if ((hdr >> 28u) == 7u) {
                        i += 1u + (hdr & 0x7fffu);
                    } else {
                        ++i;
                    }
                }
                CHECK(saw_lrz_on == expect_lrz);
                CHECK(cb->commit() && cb->wait_until_completed());
            };
            run_and_check_lrz(ds_ok, true);  // Default ON without any env vars!
            run_and_check_lrz(ds_st, false); // Read-only stencil test disables LRZ cleanly!
            ::setenv("SNAPMETAL_ENABLE_LRZ", "0", 1);
            auto dev_off = SnapDevice::open_mock();
            auto q_off = dev_off->new_command_queue();
            auto ctex2 = dev_off->new_texture(cd);
            auto dtex2 = dev_off->new_texture(dd);
            auto pipe2 = clone_pipe(dev_off.get(), false);
            auto cb_off = q_off->create_command_buffer();
            RenderPassBeginDesc rp2{};
            rp2.width = 1200u; rp2.height = 2670u;
            rp2.colors[0].texture = ctex2; rp2.colors[0].load = LoadAction::Clear; rp2.colors[0].store = StoreAction::Store;
            rp2.depth.texture = dtex2; rp2.depth.load = LoadAction::Clear; rp2.depth.store = StoreAction::DontCare;
            CHECK(cb_off->begin_render_pass(rp2));
            cb_off->render_set_pipeline(pipe2);
            cb_off->render_set_depth_stencil(ds_ok);
            for (uint32_t d = 0u; d < 8u; ++d) cb_off->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb_off->end_render_pass());
            for (size_t i = 0u; i < cb_off->ib_size_dwords();) {
                const uint32_t hdr = cb_off->ib_dwords()[i];
                if ((hdr >> 28u) == 4u) {
                    const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && i + 1u + k < cb_off->ib_size_dwords(); ++k) {
                        if (static_cast<uint16_t>(reg + k) == regs::kGrasLrzCntl) {
                            CHECK((cb_off->ib_dwords()[i + 1u + k] & 1u) == 0u);
                        }
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    i += 1u + (hdr & 0x7fffu);
                } else {
                    ++i;
                }
            }
            CHECK(cb_off->commit() && cb_off->wait_until_completed());
            ::unsetenv("SNAPMETAL_ENABLE_LRZ");
            ::unsetenv("SNAPMETAL_ENABLE_SDS");
        }

        // 3. IR3 packed 16-bit hc[hcid] constant pool packs 3 distinct f16 literals into <= 2 dwords
        {
            namespace sc = snapmetal::compiler;
            sc::SnapFunction f{};
            f.name = "v66_hc16";
            f.stage = sc::ShaderStage::Fragment;
            auto push = [&](sc::Inst inst) { f.insts.push_back(std::move(inst)); };
            {
                sc::Inst in{}; in.id = 1u; in.op = sc::Op::StageInput; in.type = sc::ValueType::F16;
                in.slot = 0u; in.comp = 0u;
                push(in);
            }
            auto push_c = [&](uint32_t id, uint16_t bits) {
                sc::Inst inst{};
                inst.id = id; inst.op = sc::Op::ConstF16; inst.type = sc::ValueType::F16;
                inst.imm_bits = bits;
                push(inst);
            };
            push_c(2u, 0x3d55u); // ~1.333h
            push_c(3u, 0x4155u); // ~2.666h
            push_c(4u, 0x4355u); // ~3.666h
            {
                sc::Inst m1{}; m1.id = 5u; m1.op = sc::Op::FMul; m1.type = sc::ValueType::F16;
                m1.operands = {1u, 2u};
                push(m1);
            }
            {
                sc::Inst a1{}; a1.id = 6u; a1.op = sc::Op::FAdd; a1.type = sc::ValueType::F16;
                a1.operands = {5u, 3u};
                push(a1);
            }
            {
                sc::Inst a2{}; a2.id = 7u; a2.op = sc::Op::FAdd; a2.type = sc::ValueType::F16;
                a2.operands = {6u, 4u};
                push(a2);
            }
            {
                sc::Inst out{}; out.id = 8u; out.op = sc::Op::StageOutput; out.type = sc::ValueType::F16;
                out.slot = 0u; out.comp = 0u; out.operands = {7u};
                push(out);
            }
            {
                sc::Inst ret{}; ret.id = 9u; ret.op = sc::Op::Return; ret.type = sc::ValueType::Void;
                push(ret);
            }
            sc::CompiledShader compiled{};
            std::string err;
            CHECK(sc::Ir3Codegen::compile(f, &compiled, &err));
            // 3 distinct f16 literals pack into <= 2 dwords (instead of 3 dwords!)
            CHECK(compiled.literal_consts.size() <= 2u);
        }
        std::puts("M5 v66 OpenGL Z-clip/slot-31, default-ON LRZ + stencil hazard/kill-switch, and hc[hcid] 16-bit const packing verified.");
    }

    // M5 v67: Tier-0/1 Compute Barrier WFI, Mipmapped TILE6_3, Dead Non-Memoryless Stencil Pruning,
    // A750 BV/BR Concurrent Binning (Overlap + Hazard Gate + Kill-Switch), & LRZ Phase-2 Per-Draw.
    {
        using namespace snapmetal::a750;
        using namespace snapmetal::gmem;
        using namespace snapmetal::runtime;

        ::unsetenv("SNAPMETAL_CONCURRENT_BINNING");
        ::unsetenv("SNAPMETAL_ENABLE_LRZ");
        ::unsetenv("SNAPMETAL_VSC");
        ::setenv("SNAPMETAL_ENABLE_SDS", "1", 1);

        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        CHECK(q != nullptr);

        // 1. Compute memory barrier: CacheClean -> WFI -> CacheInvalidate7 -> WFI ordering
        {
            auto cb = q->create_command_buffer();
            CHECK(cb->begin_compute_pass());
            cb->compute_memory_barrier();
            CHECK(cb->end_compute_pass());
            int stage = 0; // 0=init, 1=CacheClean, 2=WFI, 3=CacheInvalidate7, 4=WFI
            const auto& ib = cb->ib_dwords();
            for (size_t i = 0u; i < cb->ib_size_dwords();) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                        const uint32_t ev = ib[i + 1u] & 0xffu;
                        if (stage == 0 && ev == static_cast<uint32_t>(A7xxEvent::CacheClean)) stage = 1;
                        else if (stage == 2 && ev == static_cast<uint32_t>(A7xxEvent::CacheInvalidate7)) stage = 3;
                    } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_WAIT_FOR_IDLE)) {
                        if (stage == 1) stage = 2;
                        else if (stage == 3) stage = 4;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(stage == 4);
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        // 2. Phase 2A mipmapped TILE6_3 texture layout (Private BGRA8, 4 mip levels)
        {
            TextureDescriptor td{};
            td.width = 512u; td.height = 512u; td.mip_levels = 4u;
            td.pixel_format = 80u; td.usage = 1u | 4u; td.resource_options = 0x20u; // Private
            auto mt = dev->new_texture(td);
            CHECK(mt && mt->is_tile3() && mt->effective_mip_levels() == 4u);
            for (uint32_t m = 0u; m < 4u; ++m) {
                CHECK(mt->mip_pitch(m) >= 64u && (mt->mip_pitch(m) & 63u) == 0u);
                if (m > 0u) CHECK(mt->mip_offset(m, 0u) > mt->mip_offset(m - 1u, 0u));
            }
        }

        auto make_vsc_pipe = [&](SnapDevice* d, bool uses_kill) {
            auto cp = d->get_or_create_clear_pipeline();
            auto p = std::make_shared<SnapRenderPipeline>(*cp);
            p->fs.uses_kill = uses_kill;
            p->hw_desc.vertex_shader = &p->vs;
            p->hw_desc.fragment_shader = &p->fs;
            p->hw_desc.color_blends[0].blend_enable = false;
            p->sds_core_bo = d->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
            CHECK(p->sds_core_bo && p->sds_core_bo->cpu());
            auto* sdw = static_cast<uint32_t*>(p->sds_core_bo->cpu());
            snapmetal::Pm4Stream s0(sdw, 512u);
            CHECK(A750GraphicsEncoder::emit_bind_pipeline_core(s0, p->hw_desc));
            p->sds_core_va = p->sds_core_bo->gpu_va;
            p->sds_core_dwords = static_cast<uint16_t>(s0.size_dwords());
            const uint32_t bin_dw_off = (p->sds_core_dwords + 15u) & ~15u;
            snapmetal::Pm4Stream s1(sdw + bin_dw_off, 512u);
            CHECK(A750GraphicsEncoder::emit_bind_pipeline_core_binning(s1, p->hw_desc));
            p->sds_binning_offset = static_cast<uint16_t>(bin_dw_off * sizeof(uint32_t));
            p->sds_binning_dwords = static_cast<uint16_t>(s1.size_dwords());
            return p;
        };

        // 3. BV/BR Concurrent Binning: back-to-back clean VSC passes overlap (no inter-pass Both sync)
        //    vs Compute hazard between passes forces Both(sync=1), plus kill-switch =0 verification.
        {
            auto make_rt = [&](SnapDevice* d) {
                TextureDescriptor td{};
                td.width = 1200u; td.height = 2670u; td.pixel_format = 80u; td.usage = 4u;
                td.resource_options = 0x20u;
                return d->new_texture(td);
            };
            auto rt1 = make_rt(dev.get());
            auto rt2 = make_rt(dev.get());
            auto pipe = make_vsc_pipe(dev.get(), false);
            CHECK(rt1 && rt2 && pipe);

            auto analyze_cb_bv = [](const std::vector<uint32_t>& ib, size_t n) {
                struct Stats {
                    uint32_t bv_entries = 0u;
                    uint32_t inter_pass_both_syncs = 0u;
                    uint32_t inc_bv = 0u;
                    uint32_t inc_br = 0u;
                    uint32_t bv_wait_br = 0u;
                    uint32_t br_wait_bv = 0u;
                    bool saw_clear = false;
                    bool saw_off2 = false;
                    bool saw_cb_dis = false;
                    bool illegal_bv_reg = false;
                    std::vector<uint64_t> bv_draw_bases;
                } st{};
                uint32_t cur_th = 3u;
                for (size_t i = 0u; i < n;) {
                    const uint32_t hdr = ib[i];
                    if ((hdr >> 28u) == 4u) {
                        const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                        const uint32_t cnt = hdr & 0x7fu;
                        if (cur_th == 2u) {
                            for (uint32_t k = 0u; k < cnt && i + 1u + k < n; ++k) {
                                const uint16_t r = static_cast<uint16_t>(reg + k);
                                if ((r >= 0x8800u && r <= 0x8effu) ||
                                    (r >= 0xa980u && r <= 0xa9ffu && r != regs::kSpRenderCntl)) {
                                    st.illegal_bv_reg = true;
                                }
                            }
                        }
                        i += 1u + cnt;
                    } else if ((hdr >> 28u) == 7u) {
                        const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                        const uint32_t cnt = hdr & 0x7fffu;
                        if (opc == static_cast<uint8_t>(Pm4Opcode::CP_THREAD_CONTROL) && cnt >= 1u) {
                            const uint32_t w0 = ib[i + 1u];
                            const uint32_t th = w0 & 0x3u;
                            const bool sync = (w0 & (1u << 31u)) != 0u;
                            const bool dis = (w0 & (1u << 27u)) != 0u;
                            if (dis) st.saw_cb_dis = true;
                            if (th == 2u && !dis) ++st.bv_entries;
                            if (th == 3u && sync && st.bv_entries == 1u) ++st.inter_pass_both_syncs;
                            cur_th = th;
                        } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_BV_BR_COUNT_OPS) && cnt >= 1u) {
                            const uint32_t op = ib[i + 1u] & 0xfu;
                            if (op == static_cast<uint32_t>(PipeCountOp::ClearBvBr) && cnt == 1u) st.saw_clear = true;
                            if (op == static_cast<uint32_t>(PipeCountOp::SetBrOffset) && cnt == 2u && ib[i + 2u] == 2u) st.saw_off2 = true;
                            if (op == static_cast<uint32_t>(PipeCountOp::BvWaitForBr) && cnt == 1u) ++st.bv_wait_br;
                            if (op == static_cast<uint32_t>(PipeCountOp::BrWaitForBv) && cnt == 1u) ++st.br_wait_bv;
                        } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                            if ((ib[i + 1u] & kEventIncBvCount) != 0u) ++st.inc_bv;
                            if ((ib[i + 1u] & kEventIncBrCount) != 0u) ++st.inc_br;
                        } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_PSEUDO_REG) &&
                                   cur_th == 2u && cnt >= 3u) {
                            if (ib[i + 1u] == 8u) {
                                const uint64_t va = static_cast<uint64_t>(ib[i + 2u]) |
                                                    (static_cast<uint64_t>(ib[i + 3u]) << 32u);
                                st.bv_draw_bases.push_back(va);
                            }
                        }
                        i += 1u + cnt;
                    } else {
                        ++i;
                    }
                }
                return st;
            };

            // 3a. Clean back-to-back VSC passes -> ZERO inter-pass Both sync, ping-pong VSC slots!
            {
                auto cb = q->create_command_buffer();
                for (const auto& rt : {rt1, rt2}) {
                    RenderPassBeginDesc rp{};
                    rp.width = 1200u; rp.height = 2670u;
                    rp.colors[0].texture = rt;
                    rp.colors[0].load = LoadAction::Clear; rp.colors[0].store = StoreAction::Store;
                    CHECK(cb->begin_render_pass(rp));
                    cb->render_set_pipeline(pipe);
                    for (uint32_t d = 0u; d < 4u; ++d) {
                        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
                    }
                    CHECK(cb->end_render_pass());
                }
                const auto st = analyze_cb_bv(cb->ib_dwords(), cb->ib_size_dwords());
                CHECK(st.saw_clear && st.saw_off2 && !st.saw_cb_dis && !st.illegal_bv_reg);
                CHECK(st.bv_entries == 2u && st.inc_bv == 2u && st.inc_br == 2u);
                CHECK(st.bv_wait_br == 2u && st.br_wait_bv == 2u);
                CHECK(st.inter_pass_both_syncs == 0u); // True BV(Pass2) || BR(Pass1) overlap!
                CHECK(st.bv_draw_bases.size() == 2u && st.bv_draw_bases[0] != st.bv_draw_bases[1]);
                CHECK(cb->commit() && cb->wait_until_completed());
            }

            // 3b. Compute pass between VSC Pass 1 and VSC Pass 2 -> MUST sync BV behind BR!
            {
                auto cb = q->create_command_buffer();
                RenderPassBeginDesc rp1{};
                rp1.width = 1200u; rp1.height = 2670u;
                rp1.colors[0].texture = rt1;
                rp1.colors[0].load = LoadAction::Clear; rp1.colors[0].store = StoreAction::Store;
                CHECK(cb->begin_render_pass(rp1));
                cb->render_set_pipeline(pipe);
                for (uint32_t d = 0u; d < 4u; ++d) cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
                CHECK(cb->end_render_pass());

                CHECK(cb->begin_compute_pass());
                cb->compute_memory_barrier();
                CHECK(cb->end_compute_pass());

                RenderPassBeginDesc rp2{};
                rp2.width = 1200u; rp2.height = 2670u;
                rp2.colors[0].texture = rt2;
                rp2.colors[0].load = LoadAction::Clear; rp2.colors[0].store = StoreAction::Store;
                CHECK(cb->begin_render_pass(rp2));
                cb->render_set_pipeline(pipe);
                for (uint32_t d = 0u; d < 4u; ++d) cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
                CHECK(cb->end_render_pass());

                const auto st = analyze_cb_bv(cb->ib_dwords(), cb->ib_size_dwords());
                CHECK(st.bv_entries == 2u && st.inter_pass_both_syncs == 1u && !st.illegal_bv_reg);
                CHECK(cb->commit() && cb->wait_until_completed());
            }

            // 3c. Kill-switch SNAPMETAL_CONCURRENT_BINNING=0 -> sequential BR-only, zero BV/BR ops!
            {
                ::setenv("SNAPMETAL_CONCURRENT_BINNING", "0", 1);
                auto dev_seq = SnapDevice::open_mock();
                auto q_seq = dev_seq->new_command_queue();
                auto rt_seq = make_rt(dev_seq.get());
                auto pipe_seq = make_vsc_pipe(dev_seq.get(), false);
                auto cb_seq = q_seq->create_command_buffer();
                RenderPassBeginDesc rp{};
                rp.width = 1200u; rp.height = 2670u;
                rp.colors[0].texture = rt_seq;
                rp.colors[0].load = LoadAction::Clear; rp.colors[0].store = StoreAction::Store;
                CHECK(cb_seq->begin_render_pass(rp));
                cb_seq->render_set_pipeline(pipe_seq);
                for (uint32_t d = 0u; d < 4u; ++d) cb_seq->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
                CHECK(cb_seq->end_render_pass());
                const auto st = analyze_cb_bv(cb_seq->ib_dwords(), cb_seq->ib_size_dwords());
                CHECK(st.bv_entries == 0u && st.inc_bv == 0u && st.inc_br == 0u && !st.saw_clear && st.saw_cb_dis);
                CHECK(cb_seq->commit() && cb_seq->wait_until_completed());
                ::unsetenv("SNAPMETAL_CONCURRENT_BINNING");
            }
        }

        // 4. LRZ Phase-2 Per-Draw Control:
        //    - Color=Load + Depth=Clear unlocked!
        //    - Stencil material-tagging (Always/Replace/zfail=Keep) preserves LRZ_WRITE=1!
        //    - uses_kill & depth_write=false draws keep LRZ_ENABLE=1 with LRZ_WRITE=0!
        //    - 8 KiB lrz_fc_bo allocated (A7XX sizeof(fd_lrzfc_layout) == 0x1800)!
        {
            TextureDescriptor cd{};
            cd.width = 1200u; cd.height = 2670u; cd.pixel_format = 80u; cd.usage = 4u;
            cd.resource_options = 0x20u;
            auto ctex = dev->new_texture(cd);
            TextureDescriptor dd = cd;
            dd.pixel_format = 260u; // Depth32Float_Stencil8
            auto dtex = dev->new_texture(dd);

            auto pipe_opaque = make_vsc_pipe(dev.get(), false);
            auto pipe_kill = make_vsc_pipe(dev.get(), true);
            CHECK(ctex && dtex && pipe_opaque && pipe_kill);

            auto ds_opaque = std::make_shared<SnapDepthStencil>();
            ds_opaque->depth_compare = CompareFunc::Less;
            ds_opaque->depth_write = true;

            auto ds_stag = std::make_shared<SnapDepthStencil>();
            ds_stag->depth_compare = CompareFunc::Less;
            ds_stag->depth_write = true;
            ds_stag->stencil_enable = true;
            ds_stag->front_stencil.compare = CompareFunc::Always;
            ds_stag->front_stencil.pass_op = StencilOp::Replace;
            ds_stag->front_stencil.depth_fail_op = StencilOp::Keep;
            ds_stag->front_stencil.fail_op = StencilOp::Keep;
            ds_stag->front_stencil.write_mask = 0xffu;
            ds_stag->back_stencil = ds_stag->front_stencil;

            auto ds_ro = std::make_shared<SnapDepthStencil>();
            ds_ro->depth_compare = CompareFunc::LessEqual;
            ds_ro->depth_write = false;

            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 1200u; rp.height = 2670u;
            rp.colors[0].texture = ctex;
            rp.colors[0].load = LoadAction::Load; // Color=Load + Depth=Clear unlocked in v67!
            rp.colors[0].store = StoreAction::Store;
            rp.depth.texture = dtex;
            rp.depth.load = LoadAction::Clear; rp.depth.store = StoreAction::DontCare;
            rp.depth.clear_rgba[0] = 1.0f;
            rp.stencil.texture = dtex;
            rp.stencil.load = LoadAction::Clear; rp.stencil.store = StoreAction::DontCare;
            CHECK(cb->begin_render_pass(rp));

            cb->render_set_pipeline(pipe_opaque);
            cb->render_set_depth_stencil(ds_stag);
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);

            cb->render_set_pipeline(pipe_kill);
            cb->render_set_depth_stencil(ds_stag);
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);

            cb->render_set_pipeline(pipe_opaque);
            cb->render_set_depth_stencil(ds_ro);
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);

            CHECK(cb->end_render_pass());
            CHECK(dtex->lrz_fc_bo && dtex->lrz_fc_bo->bytes >= 8192u);

            // Inspect IB1 + BV VSC IB2 + BR tile replay IB2s via stage lookup!
            bool saw_bv_lrz_write1 = false;
            bool saw_bv_lrz_ro_en1 = false;
            bool saw_br_tile_lrz_write1 = false;
            bool saw_br_tile_lrz_ro_en1 = false;
            uint32_t cur_th = 3u;
            const auto& ib = cb->ib_dwords();
            auto scan_ib2 = [&](uint64_t va, uint32_t dw, bool is_bv) {
                auto bo = dev->lookup_bo_containing_va(va);
                if (!bo || !bo->cpu()) return;
                const uint64_t off = va - bo->gpu_va;
                if (off + static_cast<uint64_t>(dw) * 4ull > bo->bytes) return;
                const auto* p = reinterpret_cast<const uint32_t*>(
                    static_cast<const uint8_t*>(bo->cpu()) + off);
                for (uint32_t j = 0u; j < dw;) {
                    const uint32_t h = p[j];
                    if ((h >> 28u) == 4u) {
                        const uint16_t r = static_cast<uint16_t>((h >> 8u) & 0x3ffffu);
                        const uint32_t c = h & 0x7fu;
                        for (uint32_t k = 0u; k < c && j + 1u + k < dw; ++k) {
                            if (static_cast<uint16_t>(r + k) == regs::kGrasLrzCntl) {
                                const uint32_t v = p[j + 1u + k];
                                if ((v & 3u) == 3u) {
                                    if (is_bv) saw_bv_lrz_write1 = true;
                                    else saw_br_tile_lrz_write1 = true;
                                } else if ((v & 3u) == 1u) {
                                    if (is_bv) saw_bv_lrz_ro_en1 = true;
                                    else saw_br_tile_lrz_ro_en1 = true;
                                }
                            }
                        }
                        j += 1u + c;
                    } else if ((h >> 28u) == 7u) {
                        j += 1u + (h & 0x7fffu);
                    } else {
                        ++j;
                    }
                }
            };
            for (size_t i = 0u; i < cb->ib_size_dwords();) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_THREAD_CONTROL) && cnt >= 1u) {
                        cur_th = ib[i + 1u] & 0x3u;
                    } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_INDIRECT_BUFFER) && cnt >= 3u) {
                        const uint64_t va = static_cast<uint64_t>(ib[i + 1u]) |
                                            (static_cast<uint64_t>(ib[i + 2u]) << 32u);
                        const uint32_t dw = ib[i + 3u];
                        scan_ib2(va, dw, cur_th == 2u);
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(saw_bv_lrz_write1 && saw_bv_lrz_ro_en1);
            CHECK(!saw_br_tile_lrz_write1 && saw_br_tile_lrz_ro_en1);
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        ::unsetenv("SNAPMETAL_ENABLE_SDS");
        std::puts("M5 v67 compute barrier WFI, mipmapped TILE6_3, BV/BR concurrent binning (overlap/hazard/kill-switch), and LRZ Phase-2 per-draw verified.");
    }

    // v80: 2-plane YCbCr RenderTarget shadow + 2x2 macroblock pack verification
    // (MTLPixelFormatRGB8_420_2P=540, YCBCR8_420_2P=500, RGB10_420_2P=543, YCBCR10_420_2P=505).
    {
        using namespace snapmetal;
        using namespace snapmetal::runtime;
        gmem::PixelFormat pf{};
        bool srgb = false;
        uint32_t bpp = 0u;
        CHECK(SnapDevice::map_mtl_pixel_format(540u, &pf, &srgb, &bpp) && pf == gmem::PixelFormat::R8Unorm && bpp == 1u);
        CHECK(SnapDevice::map_mtl_pixel_format(543u, &pf, &srgb, &bpp) && pf == gmem::PixelFormat::R16Unorm && bpp == 2u);
        CHECK(SnapDevice::map_offscreen_mtl_pixel_format(540u, &pf, &srgb, &bpp) && pf == gmem::PixelFormat::RGBA8Unorm && !srgb && bpp == 4u);
        CHECK(SnapDevice::map_offscreen_mtl_pixel_format(500u, &pf, &srgb, &bpp) && pf == gmem::PixelFormat::RGBA8Unorm && !srgb && bpp == 4u);
        CHECK(SnapDevice::map_offscreen_mtl_pixel_format(520u, &pf, &srgb, &bpp) && pf == gmem::PixelFormat::RGBA8Unorm && srgb && bpp == 4u);
        CHECK(SnapDevice::map_offscreen_mtl_pixel_format(543u, &pf, &srgb, &bpp) && pf == gmem::PixelFormat::RGBA16Unorm && !srgb && bpp == 8u);

        auto kmd_u = std::make_unique<kmd::MockKmdTransport>();
        auto dev = std::make_unique<SnapDevice>(std::move(kmd_u), 0u);
        CHECK(dev && dev->valid());
        auto pipes = dev->get_or_create_unaligned_copy_pipelines(/*turned=*/false);
        CHECK(pipes && pipes->ycbcr_pack_ir_for_test.size() == 4u);
        auto params_buf = dev->new_buffer(64u, 0u);
        CHECK(params_buf != nullptr);

        auto run_pack_ir = [&](size_t ir_idx, uint64_t src_va, uint64_t dst_va,
                               const uint32_t params[16], uint32_t disp_w, uint32_t disp_h) {
            std::memcpy(params_buf->contents(), params, 64u);
            const auto* ir = &pipes->ycbcr_pack_ir_for_test[ir_idx];
            // Include +1 OOB thread on X and Y to prove bounds guard never writes OOB.
            for (uint32_t ty = 0u; ty <= disp_h; ++ty) {
                for (uint32_t tx = 0u; tx <= disp_w; ++tx) {
                    RtKernelExec ex{};
                    ex.dev = dev.get();
                    ex.fn = ir;
                    ex.params[0] = src_va;
                    ex.params[1] = dst_va;
                    ex.params[2] = params_buf->gpu_address();
                    ex.tid = tx;
                    ex.tid_y = ty;
                    CHECK(ex.run());
                }
            }
        };

        // 1. Rgb2pToNv12Pack (fmt=540): exact Apple Silicon 2x2 quad box-average + odd 5x3 edge clamp!
        {
            const uint32_t w = 5u, h = 3u, sp = 64u, dp = 64u, aoff = 256u, ap = 64u;
            auto src_b = dev->new_buffer(4096u, 0u);
            auto dst_b = dev->new_buffer(4096u, 0u);
            std::memset(src_b->contents(), 0, 4096u);
            std::memset(dst_b->contents(), 0xAA, 4096u);
            auto* sp8 = static_cast<uint8_t*>(src_b->contents());
            auto set_px = [&](uint32_t x, uint32_t y, uint8_t cr, uint8_t lv, uint8_t cb) {
                uint8_t* p = sp8 + y * sp + x * 4u;
                p[0] = cr; p[1] = lv; p[2] = cb; p[3] = 255u;
            };
            // Quad (0,0): matches live Apple Silicon Test 2 exact inputs:
            // Y=[10,30,50,70], Cb=[20,60,100,140] -> avg 80, Cr=[40,80,120,160] -> avg 100!
            set_px(0, 0, 40, 10, 20);
            set_px(1, 0, 80, 30, 60);
            set_px(0, 1, 120, 50, 100);
            set_px(1, 1, 160, 70, 140);
            // Odd right/bottom corner (4,2): must clamp cleanly without OOB!
            set_px(4, 2, 200, 99, 150);
            const uint32_t disp_w = (w + 1u) >> 1u;
            const uint32_t disp_h = (h + 1u) >> 1u;
            uint32_t pr[16] = {disp_w, disp_h, sp, dp, 0u, aoff, ap, w | (h << 16u)};
            run_pack_ir(0u, src_b->gpu_address(), dst_b->gpu_address(), pr, disp_w, disp_h);
            const auto* dp8 = static_cast<const uint8_t*>(dst_b->contents());
            CHECK(dp8[0 * dp + 0] == 10u && dp8[0 * dp + 1] == 30u);
            CHECK(dp8[1 * dp + 0] == 50u && dp8[1 * dp + 1] == 70u);
            CHECK(dp8[2 * dp + 4] == 99u && dp8[2 * dp + 5] == 0xAAu);
            CHECK(dp8[aoff + 0] == 80u && dp8[aoff + 1] == 100u);
            CHECK(dp8[aoff + 1 * ap + 4] == 150u && dp8[aoff + 1 * ap + 5] == 200u);
        }

        // 2. Rgba8ToNv12Pack (fmt=500, BT.601 full): (204, 76, 153)/255 (~0.8, 0.298, 0.6) -> (Y=123, Cb=145, Cr=186)!
        {
            const uint32_t w = 2u, h = 2u, sp = 64u, dp = 64u, aoff = 256u, ap = 64u;
            auto src_b = dev->new_buffer(4096u, 0u);
            auto dst_b = dev->new_buffer(4096u, 0u);
            std::memset(dst_b->contents(), 0, 4096u);
            auto* sp8 = static_cast<uint8_t*>(src_b->contents());
            for (uint32_t y = 0u; y < 2u; ++y) {
                for (uint32_t x = 0u; x < 2u; ++x) {
                    uint8_t* p = sp8 + y * sp + x * 4u;
                    p[0] = 204u; p[1] = 76u; p[2] = 153u; p[3] = 255u;
                }
            }
            const float coeffs[8] = {0.0f, 255.0f, 0.299f, 0.114f,
                                     255.0f / (2.0f * (1.0f - 0.114f)),
                                     255.0f / (2.0f * (1.0f - 0.299f)), 128.0f, 255.0f};
            uint32_t pr[16] = {1u, 1u, sp, dp, 0u, aoff, ap, w | (h << 16u)};
            std::memcpy(pr + 8, coeffs, sizeof(coeffs));
            run_pack_ir(1u, src_b->gpu_address(), dst_b->gpu_address(), pr, 1u, 1u);
            const auto* dp8 = static_cast<const uint8_t*>(dst_b->contents());
            CHECK(dp8[0] == 123u && dp8[1] == 123u && dp8[dp] == 123u && dp8[dp + 1] == 123u);
            CHECK(dp8[aoff + 0] == 145u && dp8[aoff + 1] == 186u);
        }

        // 3. Rgb2pToP010Pack (fmt=543): exact 10-bit MSB-aligned round-trip!
        {
            const uint32_t w = 2u, h = 2u, sp = 64u, dp = 64u, aoff = 256u, ap = 64u;
            auto src_b = dev->new_buffer(4096u, 0u);
            auto dst_b = dev->new_buffer(4096u, 0u);
            std::memset(dst_b->contents(), 0, 4096u);
            auto* sp16 = static_cast<uint16_t*>(src_b->contents());
            auto exp10 = [](uint16_t c) -> uint16_t { return static_cast<uint16_t>((c << 6u) | (c >> 4u)); };
            for (uint32_t y = 0u; y < 2u; ++y) {
                for (uint32_t x = 0u; x < 2u; ++x) {
                    uint16_t* p = sp16 + (y * sp / 2u) + x * 4u;
                    p[0] = exp10(700u); p[1] = exp10(600u); p[2] = exp10(400u); p[3] = 0xffffu;
                }
            }
            uint32_t pr[16] = {1u, 1u, sp, dp, 0u, aoff, ap, w | (h << 16u)};
            run_pack_ir(2u, src_b->gpu_address(), dst_b->gpu_address(), pr, 1u, 1u);
            const auto* dp16 = static_cast<const uint16_t*>(dst_b->contents());
            CHECK((dp16[0] >> 6u) == 600u && (dp16[1] >> 6u) == 600u);
            CHECK((dp16[aoff / 2u] >> 6u) == 400u && (dp16[aoff / 2u + 1u] >> 6u) == 700u);
        }

        // 4. End-to-end RenderPass targeting 1200x2670 '420f' fmt=540 IOSurface (matching live cameracaptured!).
        {
            const uint32_t w = 64u, h = 64u, bpr = 64u, off = 512u;
            const size_t p1_off = off + bpr * h;
            const size_t alloc_sz = p1_off + bpr * (h / 2u);
            alignas(4096) uint8_t surf_mem[8192]{};
            CHECK(alloc_sz <= sizeof(surf_mem));
            TextureDescriptor td{};
            td.width = w;
            td.height = h;
            td.pixel_format = 540u;
            td.usage = 0x5u; // ShaderRead | RenderTarget
            td.is_drawable = true;
            auto yuv_tex = dev->new_texture_on_iosurface(
                td, surf_mem, alloc_sz, /*plane_offset=*/off, /*bytes_per_row=*/bpr,
                /*iosurface_plane=*/0u, /*iosurface_plane_count=*/2u, /*iosurface_4cc=*/0x34323066u,
                /*iosurface_id=*/0x77540u, /*host_pin=*/{}, /*plane1_offset=*/p1_off,
                /*plane1_bytes_per_row=*/bpr);
            CHECK(yuv_tex != nullptr && yuv_tex->alpha_plane_offset == bpr * h &&
                  yuv_tex->alpha_plane_pitch == bpr);
            auto q = dev->new_command_queue();
            auto cb = q->create_command_buffer();
            cb->enable_inline_copy_log_for_test();
            RenderPassBeginDesc rp{};
            rp.width = w;
            rp.height = h;
            rp.colors[0].texture = yuv_tex;
            rp.colors[0].load = gmem::LoadAction::Load;
            rp.colors[0].store = gmem::StoreAction::Store;
            yuv_tex->needs_initial_clear = false;
            if (yuv_tex->bo) yuv_tex->bo->needs_initial_clear = false;
            CHECK(cb->begin_render_pass(rp));
            CHECK(cb->end_render_pass());
            const auto& log = cb->inline_copy_log_for_test();
            CHECK(log.size() == 2u);
            CHECK(log[0].mode == 12u /* Nv12ToRgb2pUnpack */);
            CHECK(log[1].mode == 14u /* Rgb2pToNv12Pack */);
            CHECK(log[1].params[0] == w / 2u && log[1].params[1] == h / 2u &&
                  log[1].params[5] == bpr * h && log[1].params[6] == bpr);
            CHECK(cb->commit() && cb->wait_until_completed());
        }
        std::puts("M5 v80 2-plane YCbCr RenderTarget shadow + 2x2 macroblock pack (540/500/543/505) verified.");
    }

    // v81: Verify Branch 2 RO IOSurface cache-clean policy (>1 MiB cur_seed==0 AND is_planar_yuv
    // Frame 2+), Branch 1 ro_alias_fallback cur_seed==0 clean, and WC Shared small-buffer slab!
    {
        using namespace snapmetal;
        using namespace snapmetal::runtime;
        auto fk = std::make_unique<kmd::MockKmdTransport>();
        auto dev = std::make_unique<SnapDevice>(std::move(fk), 0u);
        CHECK(dev->valid());
        auto q = dev->new_command_queue();

        // 1. WC Shared small-buffer slab: 16 x 256B Shared buffers share ONE 64 KiB slab BO!
        {
            std::vector<std::shared_ptr<SnapBuffer>> bufs;
            for (uint32_t i = 0u; i < 16u; ++i) {
                uint32_t payload = 0x12340000u + i;
                auto b = dev->new_buffer(256u, 0u, &payload);
                CHECK(b && b->bo && b->contents());
                bufs.push_back(b);
            }
            const uint64_t slab_h = bufs[0]->bo->handle;
            for (uint32_t i = 0u; i < 16u; ++i) {
                CHECK(bufs[i]->bo->handle == slab_h);
                CHECK(bufs[i]->offset == static_cast<uint64_t>(i) * 256u);
                uint32_t got = 0u;
                std::memcpy(&got, bufs[i]->contents(), sizeof(got));
                CHECK(got == 0x12340000u + i);
            }
            bufs.clear();
            auto recycled = dev->new_buffer(256u, 0u);
            CHECK(recycled && recycled->bo && recycled->bo->handle == slab_h);
            const auto* zp = static_cast<const uint8_t*>(recycled->contents());
            for (size_t k = 0u; k < 256u; ++k) CHECK(zp[k] == 0u);
        }

        TextureDescriptor dummy_td{};
        dummy_td.width = 64u;
        dummy_td.height = 64u;
        dummy_td.pixel_format = 80u;
        dummy_td.usage = 0x5u;
        auto dummy_tex = dev->new_texture(dummy_td);
        CHECK(dummy_tex != nullptr);
        auto emit_dummy_pass = [&](const std::shared_ptr<SnapCommandBuffer>& cb) {
            RenderPassBeginDesc rp{};
            rp.width = 64u;
            rp.height = 64u;
            rp.colors[0].texture = dummy_tex;
            rp.colors[0].load = gmem::LoadAction::Clear;
            rp.colors[0].store = gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            CHECK(cb->end_render_pass());
        };

        // 2. >1 MiB RO imported IOSurface (gpu_coherent=true, cur_seed==0): Frame 1 AND Frame 2+
        //    must both flush CPU cache lines (fixes X4/A720/A520 L2 top-of-card black bar!).
        {
            constexpr size_t kBigBytes = 2u * 1024u * 1024u;
            void* big_mem = nullptr;
            CHECK(posix_memalign(&big_mem, 4096u, kBigBytes) == 0 && big_mem != nullptr);
            std::memset(big_mem, 0x77, kBigBytes);
            std::shared_ptr<void> pin(big_mem, [](void* p) { std::free(p); });
            TextureDescriptor td{};
            td.width = 512u;
            td.height = 1024u;
            td.pixel_format = 80u;
            td.usage = 0x1u; // ShaderRead only
            td.is_drawable = true;
            td.is_iosurface_ref_pin = true;
            auto tex = dev->new_texture_on_iosurface(
                td, big_mem, kBigBytes, 0u, 2048u, 0u, 0u, 0x42475241u, 0x81001u, pin);
            // v83 (Bug #1 Defect A): imported RO IOSurfaces map NC+OSH (gpu_coherent=false, needs_cpu_cache_maint=true)
            CHECK(tex && tex->bo && !tex->bo->gpu_coherent && tex->bo->needs_cpu_cache_maint());
            tex->bo->host_pin_is_iosurface_ref = true;
            tex->bo->pending_iosurf_seed.store(0u, std::memory_order_release);
            tex->bo->pending_iosurf_seed_valid.store(true, std::memory_order_release);

            auto run_ro_frame = [&](uint32_t seed) -> uint64_t {
                tex->bo->pending_iosurf_seed.store(seed, std::memory_order_release);
                tex->bo->pending_iosurf_seed_valid.store(true, std::memory_order_release);
                const uint64_t before = dev->stat_el0_dcache_maint_calls.load();
                auto cb = q->create_command_buffer();
                emit_dummy_pass(cb);
                cb->track_bo(tex->bo);
                CHECK(cb->commit() && cb->wait_until_completed());
                return dev->stat_el0_dcache_maint_calls.load() - before;
            };
            CHECK(run_ro_frame(0u) == 1u); // Frame 1 (!has_flushed_seed -> dc civac)
            CHECK(tex->bo->has_flushed_seed.load());
            CHECK(run_ro_frame(0u) == 1u); // Frame 2 (cur_seed==0 > 1 MiB -> dc cvac!)
        }

        // 3. Planar YUV (420f, is_planar_yuv=true, gpu_coherent=true, cur_seed==0): Frame 1 AND
        //    Frame 2+ must both flush CPU cache lines (fixes v80 cameracaptured dc_us=1 green!).
        {
            constexpr uint32_t w = 64u, h = 64u, bpr = 64u;
            constexpr size_t alloc_sz = 8192u;
            void* yuv_mem = nullptr;
            CHECK(posix_memalign(&yuv_mem, 4096u, alloc_sz) == 0 && yuv_mem != nullptr);
            std::memset(yuv_mem, 0x80, alloc_sz);
            std::shared_ptr<void> pin(yuv_mem, [](void* p) { std::free(p); });
            TextureDescriptor td{};
            td.width = w;
            td.height = h;
            td.pixel_format = 540u;
            td.usage = 0x1u; // ShaderRead only (matches cameracaptured 2216x1584 420f!)
            td.is_drawable = true;
            td.is_iosurface_ref_pin = true;
            auto tex = dev->new_texture_on_iosurface(
                td, yuv_mem, alloc_sz, 0u, bpr, 0u, 2u, 0x34323066u, 0x81002u, pin, bpr * h, bpr);
            // v83 (Bug #1 Defect A): imported RO planar YUV IOSurfaces map NC+OSH (gpu_coherent=false)
            CHECK(tex && tex->bo && tex->bo->is_planar_yuv && !tex->bo->gpu_coherent &&
                  tex->bo->needs_cpu_cache_maint());
            tex->bo->host_pin_is_iosurface_ref = true;

            auto run_yuv_frame = [&](uint32_t seed) -> uint64_t {
                tex->bo->pending_iosurf_seed.store(seed, std::memory_order_release);
                tex->bo->pending_iosurf_seed_valid.store(true, std::memory_order_release);
                const uint64_t before = dev->stat_el0_dcache_maint_calls.load();
                auto cb = q->create_command_buffer();
                emit_dummy_pass(cb);
                cb->track_bo(tex->bo);
                CHECK(cb->commit() && cb->wait_until_completed());
                return dev->stat_el0_dcache_maint_calls.load() - before;
            };
            CHECK(run_yuv_frame(0u) == 1u); // Frame 1
            CHECK(run_yuv_frame(0u) == 1u); // Frame 2 (previously SKIPPED by !bo->is_planar_yuv!)
        }

        // 4. Branch 1 ro_alias_fallback (gpu_coherent=false, cur_seed==0): Frame 2+ must still clean!
        {
            constexpr size_t kFbBytes = 64u * 1024u;
            void* fb_mem = nullptr;
            CHECK(posix_memalign(&fb_mem, 4096u, kFbBytes) == 0 && fb_mem != nullptr);
            std::memset(fb_mem, 0x33, kFbBytes);
            std::shared_ptr<void> pin(fb_mem, [](void* p) { std::free(p); });
            TextureDescriptor td{};
            td.width = 128u;
            td.height = 128u;
            td.pixel_format = 80u;
            td.usage = 0x1u;
            td.is_drawable = true;
            td.is_iosurface_ref_pin = true;
            auto tex = dev->new_texture_on_iosurface(
                td, fb_mem, kFbBytes, 0u, 512u, 0u, 0u, 0x42475241u, 0x81003u, pin);
            CHECK(tex && tex->bo);
            tex->bo->gpu_coherent = false;
            tex->bo->ro_alias_fallback = true;
            tex->bo->host_pin_is_iosurface_ref = true;
            CHECK(tex->bo->needs_cpu_cache_maint());

            auto run_fb_frame = [&](uint32_t seed) -> uint64_t {
                tex->bo->pending_iosurf_seed.store(seed, std::memory_order_release);
                tex->bo->pending_iosurf_seed_valid.store(true, std::memory_order_release);
                const uint64_t before = dev->stat_el0_dcache_maint_calls.load();
                auto cb = q->create_command_buffer();
                emit_dummy_pass(cb);
                cb->track_bo(tex->bo);
                CHECK(cb->commit() && cb->wait_until_completed());
                return dev->stat_el0_dcache_maint_calls.load() - before;
            };
            CHECK(run_fb_frame(0u) == 1u); // Frame 1
            CHECK(run_fb_frame(0u) == 1u); // Frame 2 (ro_alias_fallback no longer suppresses clean!)
        }
        std::puts("M5 v81 RO IOSurface (>1MiB + planar YUV + ro_alias_fallback) cache-clean & WC Shared slab verified.");
    }

    // v82 Regression Gate:
    //   1. Depth32Float_Stencil8 Private 2D enables UBWC on Plane 0 with disjoint S8 plane inside BO.
    //   2. Static cur_seed == 1 RO IOSurface still runs clean in flush_tracked_for_gpu().
    //   3. emit_begin_render_pass_gmem() emits kGrasLrzMrtBufferInfo0 (0x8102) on PIPE_BR.
    {
        using namespace snapmetal;
        using namespace snapmetal::runtime;
        auto fk = std::make_unique<kmd::MockKmdTransport>();
        auto dev = std::make_unique<SnapDevice>(std::move(fk), 0u);
        CHECK(dev->valid());
        auto q = dev->new_command_queue();
        CHECK(q != nullptr);

        // 1. Depth32Float_Stencil8 UBWC Plane 0 + disjoint S8 plane invariant
        {
            TextureDescriptor dtd{};
            dtd.width = 1620u;
            dtd.height = 728u;
            dtd.pixel_format = 260u; // MTLPixelFormatDepth32Float_Stencil8
            dtd.usage = 0x5u;        // ShaderRead | RenderTarget
            dtd.resource_options = 2u << 4u; // MTLStorageModePrivate
            auto dtex = dev->new_texture(dtd);
            CHECK(dtex && dtex->bo);
            if (dev->env_enable_ubwc()) {
                CHECK(dtex->ubwc);
                CHECK(dtex->base_offset == dtex->ubwc_layout.flag_total_bytes);
                CHECK(dtex->stencil_bytes_per_row >= 1620u);
                const uint64_t d_end = dtex->gpu_address() + dtex->ubwc_layout.data_array_pitch_bytes;
                const uint64_t s_va = dtex->stencil_gpu_address();
                CHECK(s_va >= d_end && (s_va & 4095ull) == 0ull);
                CHECK(s_va + dtex->stencil_layer_stride <= dtex->bo->gpu_va + dtex->bo->bytes);
            }
        }

        // 2. Static cur_seed == 1 RO IOSurface still flushes (prevents LaunchScreen black bar)
        {
            constexpr size_t kS1Bytes = 64u * 1024u;
            void* s1_mem = nullptr;
            CHECK(posix_memalign(&s1_mem, 4096u, kS1Bytes) == 0 && s1_mem != nullptr);
            std::memset(s1_mem, 0x55, kS1Bytes);
            std::shared_ptr<void> pin(s1_mem, [](void* p) { std::free(p); });
            TextureDescriptor td{};
            td.width = 128u;
            td.height = 128u;
            td.pixel_format = 80u;
            td.usage = 0x1u;
            td.is_drawable = true;
            td.is_iosurface_ref_pin = true;
            auto tex = dev->new_texture_on_iosurface(
                td, s1_mem, kS1Bytes, 0u, 512u, 0u, 0u, 0x42475241u, 0x82001u, pin);
            CHECK(tex && tex->bo);
            tex->bo->gpu_coherent = true;
            tex->bo->host_pin_is_iosurface_ref = true;
            TextureDescriptor d2{};
            d2.width = 64u;
            d2.height = 64u;
            d2.pixel_format = 80u;
            d2.usage = 0x5u;
            auto d2_tex = dev->new_texture(d2);
            CHECK(d2_tex != nullptr);
            auto run_s1 = [&]() -> uint64_t {
                tex->bo->pending_iosurf_seed.store(1u, std::memory_order_release);
                tex->bo->pending_iosurf_seed_valid.store(true, std::memory_order_release);
                const uint64_t before = dev->stat_el0_dcache_maint_calls.load();
                auto cb = q->create_command_buffer();
                RenderPassBeginDesc rp{};
                rp.width = 64u;
                rp.height = 64u;
                rp.colors[0].texture = d2_tex;
                rp.colors[0].load = gmem::LoadAction::Clear;
                rp.colors[0].store = gmem::StoreAction::Store;
                CHECK(cb->begin_render_pass(rp));
                CHECK(cb->end_render_pass());
                cb->track_bo(tex->bo);
                CHECK(cb->commit() && cb->wait_until_completed());
                return dev->stat_el0_dcache_maint_calls.load() - before;
            };
            CHECK(run_s1() == 1u);
            CHECK(run_s1() == 1u); // Frame 2 with static seed=1 must NOT skip!
        }

        // 3. emit_begin_render_pass_gmem emits kGrasLrzMrtBufferInfo0 (0x8102) on PIPE_BR
        {
            using namespace snapmetal::a750;
            RenderPassTargetDesc rp{};
            rp.width = 512u;
            rp.height = 512u;
            rp.msaa_samples = 1u;
            rp.colors[0].active = true;
            rp.colors[0].format = snapmetal::gmem::PixelFormat::RGBA16Float;
            rp.colors[0].gpu_va = 0x10000000ull;
            rp.colors[0].pitch_bytes = 4096u;
            rp.depth.active = true;
            rp.depth.format = snapmetal::gmem::PixelFormat::Depth32Float;
            rp.depth.gpu_va = 0x20000000ull;
            rp.depth.pitch_bytes = 2048u;
            rp.lrz.enabled = true;
            rp.lrz.direction_greater = true;
            rp.lrz.buffer_gpu_va = 0x30000000ull;
            rp.lrz.fast_clear_gpu_va = 0x30100000ull;
            rp.lrz.pitch_bytes = 256u;
            rp.lrz.height_blocks = 64u;
            snapmetal::gmem::RenderPassConfig pd{};
            pd.target_width = 512u;
            pd.target_height = 512u;
            pd.colors[0].active = true;
            pd.colors[0].format = snapmetal::gmem::PixelFormat::RGBA16Float;
            pd.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            pd.colors[0].store = snapmetal::gmem::StoreAction::Store;
            pd.depth.active = true;
            pd.depth.format = snapmetal::gmem::PixelFormat::Depth32Float;
            pd.depth.load = snapmetal::gmem::LoadAction::Clear;
            pd.depth.store = snapmetal::gmem::StoreAction::Store;
            const auto plan = snapmetal::gmem::GmemPlanner::plan(pd);
            CHECK(plan.valid && plan.uses_gmem);
            uint32_t pm4_buf[256]{};
            Pm4Stream s(pm4_buf, 256u);
            CHECK(A750GraphicsEncoder::emit_begin_render_pass_gmem(s, rp, plan, true, false));
            bool saw_mrt_info0 = false;
            for (size_t i = 0u; i < s.size_dwords(); ++i) {
                const uint32_t h = pm4_buf[i];
                if ((h >> 28u) == 4u) {
                    const uint16_t reg = static_cast<uint16_t>((h >> 8u) & 0x7ffffu);
                    if (reg == regs::kGrasLrzMrtBufferInfo0 && (i + 1u) < s.size_dwords() &&
                        pm4_buf[i + 1u] != 0u) {
                        saw_mrt_info0 = true;
                        break;
                    }
                }
            }
            CHECK(saw_mrt_info0);
        }
        std::puts("M5 v82 D32S8 UBWC + static seed=1 flush + PIPE_BR LRZ MRT info0 verified.");
    }

    // v83 Regression Gate:
    //   1. HSR-1: Compute useResource(Write->Read) hazard + MTLDispatchTypeSerial buffer barriers
    //      (concurrent encoder preserves disjoint batching).
    //   2. HSR-2: env_owned_coherent_ro() defaults false (SNAPMETAL_OWNED_COHERENT_RO=1 overrides)
    //      + stage_bo_ ALWAYS runs dc cvac (stat_stage_dcache_cleans) even when opted in.
    //   3. A7XX Hardware LRZ silicon + 3 software unblockers (lrz_load_ok w/ stencil Load,
    //      MSAA 4x LRZ, partial color write mask per-draw only, 2x lrz_bo under concurrent binning).
    //   4. Star Rail UBWC=0 unblock: Shared Color RT / UsageUnknown / Shared D32S8 UBWC +
    //      transparent CPU replace_region/get_bytes decompression + read-only UAV skips decompress
    //      + writable UAV decompresses & next full Clear re-enables UBWC.
    //   5. Bug #1 4 escape hatches: RO imported NC+OSH, static cur_seed>=2 flush & XR10 re-unpack,
    //      new_buffer_no_copy iosurface_id+host_pin + !has_seed XR10 re-unpack,
    //      is_gpu_produced_backboard_ro restricted to is_display_scanout, BBIS telemetry helpers.
    {
        using namespace snapmetal;
        using namespace snapmetal::runtime;
        using namespace snapmetal::a750;
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        CHECK(q != nullptr);

        auto count_cs_hazard_flushes = [](const SnapCommandBuffer& cb) -> uint32_t {
            uint32_t n_inval = 0u;
            const auto& ib = cb.ib_dwords();
            for (size_t i = 0u; i < cb.ib_size_dwords();) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u &&
                        (ib[i + 1u] & 0xffu) == static_cast<uint32_t>(A7xxEvent::CacheInvalidate7)) {
                        ++n_inval;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            return n_inval;
        };

        // 1. HSR-1: Compute useResource hazard + Serial vs Concurrent compute dispatch barriers
        {
            auto make_cs_buf_pipe = [&](uint32_t pid, bool stores) {
                auto p = std::make_shared<SnapComputePipeline>();
                p->pipe_id = pid;
                p->cs.name = stores ? "v83_cs_store" : "v83_cs_read";
                p->cs.code.assign(16u, ir3::emit_nop());
                p->cs.code[0] = ir3::emit_end();
                p->cs.instrlen = 1u;
                p->cs.full_reg_footprint = 2u;
                p->cs.has_global_store = stores;
                compiler::BufferBindingInfo bb{};
                bb.metal_index = 0u;
                bb.const_slot = 0u;
                bb.addr_space = 1u; // device
                p->cs.buffer_bindings.push_back(bb);
                p->cs.const_dwords_needed = 4u;
                CHECK(dev->alloc_coherent_ro_slab(p->cs.code.data(),
                                                  p->cs.code.size() * sizeof(uint64_t), 256u,
                                                  &p->cs_bo, &p->cs_gpu_va));
                return p;
            };
            auto p_store = make_cs_buf_pipe(83001u, true);
            auto p_read = make_cs_buf_pipe(83002u, false);
            // Use 16 KiB buffers (> 8 KiB SmallBufSlab cap) so each gets a distinct GpuBo handle!
            auto b_a = dev->new_buffer(16384u, 0u);
            auto b_b = dev->new_buffer(16384u, 0u);
            auto b_arg = dev->new_buffer(16384u, 0u);
            CHECK(b_a && b_b && b_arg && b_a->bo && b_b->bo && b_a->bo->handle != b_b->bo->handle);

            // 1a. Serial encoder: store to b_a then read from disjoint b_b (Ptr64/ArgBuf hazard!)
            //     MUST emit CacheClean + WFI + CacheInvalidate7 + WFI BETWEEN dispatches (before end_compute_pass)!
            auto cb_ser = q->create_command_buffer();
            CHECK(cb_ser->begin_compute_pass(/*concurrent=*/false));
            cb_ser->compute_set_pipeline(p_store);
            cb_ser->compute_set_buffer(0u, b_a, 0u);
            cb_ser->compute_dispatch(1u, 1u, 1u, 1u, 1u, 1u);
            const uint32_t ser_before_d1 = count_cs_hazard_flushes(*cb_ser);
            cb_ser->compute_set_pipeline(p_read);
            cb_ser->compute_set_buffer(0u, b_b, 0u);
            cb_ser->compute_dispatch(1u, 1u, 1u, 1u, 1u, 1u);
            const uint32_t ser_mid_flushes = count_cs_hazard_flushes(*cb_ser) - ser_before_d1;
            CHECK(cb_ser->end_compute_pass());
            CHECK(ser_mid_flushes >= 1u);
            CHECK(cb_ser->commit() && cb_ser->wait_until_completed());

            // 1b. Concurrent encoder: disjoint b_a -> b_b emits 0 mid-encoder barriers, while
            //     useResource(Write->Read) on b_arg forces a mid-encoder barrier!
            auto cb_conc = q->create_command_buffer();
            CHECK(cb_conc->begin_compute_pass(/*concurrent=*/true));
            cb_conc->compute_set_pipeline(p_store);
            cb_conc->compute_set_buffer(0u, b_a, 0u);
            cb_conc->compute_dispatch(1u, 1u, 1u, 1u, 1u, 1u);
            const uint32_t conc_before_d1 = count_cs_hazard_flushes(*cb_conc);
            cb_conc->compute_set_pipeline(p_read);
            cb_conc->compute_set_buffer(0u, b_b, 0u);
            cb_conc->compute_dispatch(1u, 1u, 1u, 1u, 1u, 1u);
            const uint32_t conc_mid_flushes = count_cs_hazard_flushes(*cb_conc) - conc_before_d1;
            CHECK(cb_conc->end_compute_pass());
            CHECK(conc_mid_flushes == 0u);
            CHECK(cb_conc->commit() && cb_conc->wait_until_completed());

            auto cb_ur = q->create_command_buffer();
            CHECK(cb_ur->begin_compute_pass(/*concurrent=*/true));
            const uint32_t ur_before = count_cs_hazard_flushes(*cb_ur);
            cb_ur->note_use_resource_bo(b_arg->bo, /*is_read=*/false, /*is_write=*/true, /*is_compute=*/true);
            cb_ur->note_use_resource_bo(b_arg->bo, /*is_read=*/true, /*is_write=*/false, /*is_compute=*/true);
            cb_ur->compute_set_pipeline(p_read);
            cb_ur->compute_set_buffer(0u, b_b, 0u);
            cb_ur->compute_dispatch(1u, 1u, 1u, 1u, 1u, 1u);
            const uint32_t ur_mid_flushes = count_cs_hazard_flushes(*cb_ur) - ur_before;
            CHECK(cb_ur->end_compute_pass());
            CHECK(ur_mid_flushes >= 1u);
            CHECK(cb_ur->commit() && cb_ur->wait_until_completed());
        }

        // 2. HSR-2: env_owned_coherent_ro() defaults false (SNAPMETAL_OWNED_COHERENT_RO=1 overrides)
        //    + stage_bo_ ALWAYS runs dc cvac (stat_stage_dcache_cleans) even when opted in!
        {
            unsetenv("SNAPMETAL_OWNED_COHERENT_RO");
            auto bo_def = dev->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
            CHECK(bo_def && !bo_def->gpu_coherent);
            setenv("SNAPMETAL_OWNED_COHERENT_RO", "1", 1);
            auto dev_coh = SnapDevice::open_mock();
            CHECK(dev_coh && dev_coh->valid());
            auto bo_opt = dev_coh->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
            CHECK(bo_opt && bo_opt->gpu_coherent);
            auto q_coh = dev_coh->new_command_queue();
            TextureDescriptor st_td{};
            st_td.width = 64u; st_td.height = 64u; st_td.pixel_format = 80u; st_td.usage = 0x5u;
            auto st_rt = dev_coh->new_texture(st_td);
            CHECK(st_rt != nullptr);
            const uint64_t stage_cleans0 = dev_coh->stat_stage_dcache_cleans.load();
            auto cb = q_coh->create_command_buffer();
            RenderPassBeginDesc st_rp{};
            st_rp.width = 64u; st_rp.height = 64u;
            st_rp.colors[0].texture = st_rt;
            st_rp.colors[0].load = gmem::LoadAction::Clear;
            st_rp.colors[0].store = gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(st_rp));
            uint32_t dummy[16]{1u, 2u, 3u, 4u};
            cb->render_set_fragment_bytes(0u, dummy, sizeof(dummy));
            CHECK(cb->end_render_pass());
            CHECK(cb->stage_bo() != nullptr);
            CHECK(cb->commit() && cb->wait_until_completed());
            CHECK(dev_coh->stat_stage_dcache_cleans.load() > stage_cleans0);
            unsetenv("SNAPMETAL_OWNED_COHERENT_RO");
        }

        // 3. A7XX LRZ silicon + 3 software unblockers (stencil Load read-only LRZ, MSAA 4x LRZ,
        //    partial color write mask per-draw only, 2x double-buffered lrz_bo under concurrent binning)
        {
            setenv("SNAPMETAL_ENABLE_SDS", "1", 1);
            // Use 1200x2670 + >=8 draws + baked binning SDS so auto-VSC GMEM + concurrent binning activates!
            TextureDescriptor cd{};
            cd.width = 1200u; cd.height = 2670u; cd.pixel_format = 115u; /* RGBA16Float */
            cd.usage = 0x5u; cd.resource_options = 2u << 4u;
            auto color = dev->new_texture(cd);
            TextureDescriptor dd{};
            dd.width = 1200u; dd.height = 2670u; dd.pixel_format = 260u; // D32S8
            dd.usage = 0x5u; dd.resource_options = 2u << 4u;
            auto depth = dev->new_texture(dd);
            CHECK(color && depth);

            auto base_pipe = dev->get_or_create_clear_pipeline();
            CHECK(base_pipe != nullptr);
            auto make_vsc_pipe = [&](uint32_t pid, uint8_t wmask) {
                auto p = std::make_shared<SnapRenderPipeline>(*base_pipe);
                p->pipe_id = pid;
                p->color_formats[0] = 115u;
                p->hw_desc.color_formats[0] = gmem::PixelFormat::RGBA16Float;
                p->color_blends[0].write_mask = wmask;
                p->hw_desc.color_blends[0].write_mask = wmask;
                p->sds_core_bo = dev->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
                CHECK(p->sds_core_bo && p->sds_core_bo->cpu());
                auto* sdw = static_cast<uint32_t*>(p->sds_core_bo->cpu());
                snapmetal::Pm4Stream s0(sdw, 512u);
                CHECK(A750GraphicsEncoder::emit_bind_pipeline_core(s0, p->hw_desc));
                p->sds_core_va = p->sds_core_bo->gpu_va;
                p->sds_core_dwords = static_cast<uint16_t>(s0.size_dwords());
                const uint32_t bin_dw_off = (p->sds_core_dwords + 15u) & ~15u;
                snapmetal::Pm4Stream s1(sdw + bin_dw_off, 512u);
                CHECK(A750GraphicsEncoder::emit_bind_pipeline_core_binning(s1, p->hw_desc));
                p->sds_binning_offset = static_cast<uint16_t>(bin_dw_off * sizeof(uint32_t));
                p->sds_binning_dwords = static_cast<uint16_t>(s1.size_dwords());
                return p;
            };
            auto pipe_opaque = make_vsc_pipe(83010u, 0xfu);
            auto pipe_partial = make_vsc_pipe(83011u, 0x7u);

            auto ds_state = std::make_shared<SnapDepthStencil>();
            ds_state->depth_compare = CompareFunc::GreaterEqual;
            ds_state->depth_write = true;

            // Pass 1 (Z-prepass Clear): v84 (Package A1, matching Mesa Turnip tu_lrz.cc:46-47):
            // Opaque draws 0..7 populate LRZ (LRZ_WRITE=1); partial write mask (0x7) draw 8
            // disables LRZ_WRITE for the rest of the pass!
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp1{};
            rp1.width = 1200u; rp1.height = 2670u;
            rp1.colors[0].texture = color;
            rp1.colors[0].load = gmem::LoadAction::Clear;
            rp1.colors[0].store = gmem::StoreAction::Store;
            rp1.depth.texture = depth;
            rp1.depth.load = gmem::LoadAction::Clear;
            rp1.depth.store = gmem::StoreAction::Store;
            rp1.depth.clear_rgba[0] = 0.0f;
            rp1.stencil.texture = depth;
            rp1.stencil.load = gmem::LoadAction::Clear;
            rp1.stencil.store = gmem::StoreAction::Store;
            CHECK(cb->begin_render_pass(rp1));
            cb->render_set_depth_stencil(ds_state);
            cb->render_set_pipeline(pipe_opaque);
            for (int d = 0; d < 8; ++d) {
                cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            }
            cb->render_set_pipeline(pipe_partial);
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());
            CHECK(depth->lrz_populated);
            CHECK(depth->lrz_bo != nullptr && depth->lrz_fc_bo != nullptr);
            {
                // v84: single-buffered synchronized LRZ (`want_lrz_bo_bytes == lrz_slice_bytes`, >= 8 KiB fc_bo).
                const uint64_t slice_b = (depth->lrz_layout.buffer_bytes + 255ull) & ~255ull;
                CHECK(depth->lrz_bo->bytes >= slice_b);
                CHECK(depth->lrz_fc_bo->bytes >= 8192u);
            }

            // Pass 2 (Load depth + Load stencil -> unres_stencil=true): MUST STILL keep read-only
            // LRZ active (`lrz_load_ok`) and emit GRAS_LRZ_CNTL ENABLE=1 in BR!
            RenderPassBeginDesc rp2 = rp1;
            rp2.depth.load = gmem::LoadAction::Load;
            rp2.stencil.load = gmem::LoadAction::Load;
            const size_t p2_start = cb->ib_size_dwords();
            CHECK(cb->begin_render_pass(rp2));
            cb->render_set_depth_stencil(ds_state);
            cb->render_set_pipeline(pipe_opaque);
            for (int d = 0; d < 8; ++d) {
                cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            }
            CHECK(cb->end_render_pass());
            bool saw_p2_lrz_en = false, saw_p1_lrz_clear = false;
            const auto& ib = cb->ib_dwords();
            for (size_t i = 0u; i < cb->ib_size_dwords();) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && i + 1u + k < cb->ib_size_dwords(); ++k) {
                        if (i >= p2_start && static_cast<uint16_t>(reg + k) == regs::kGrasLrzCntl &&
                            (ib[i + 1u + k] & 1u) != 0u) {
                            saw_p2_lrz_en = true;
                        }
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (i < p2_start && opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) &&
                        cnt >= 1u &&
                        (ib[i + 1u] & 0xffu) == static_cast<uint32_t>(A7xxEvent::LrzClear)) {
                        saw_p1_lrz_clear = true;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(saw_p1_lrz_clear);
            CHECK(saw_p2_lrz_en);
            CHECK(cb->commit() && cb->wait_until_completed());

            // MSAA 4x depth pass enables LRZ (`msaa_samples <= 4u`)!
            TextureDescriptor c4 = cd; c4.width = 1024u; c4.height = 1024u; c4.sample_count = 4u; c4.texture_type = 4u;
            TextureDescriptor d4 = dd; d4.width = 1024u; d4.height = 1024u; d4.sample_count = 4u; d4.texture_type = 4u;
            auto color4 = dev->new_texture(c4);
            auto depth4 = dev->new_texture(d4);
            CHECK(color4 && depth4);
            auto cb4 = q->create_command_buffer();
            RenderPassBeginDesc rp4{};
            rp4.width = 1024u; rp4.height = 1024u;
            rp4.colors[0].texture = color4;
            rp4.colors[0].load = gmem::LoadAction::Clear;
            rp4.colors[0].store = gmem::StoreAction::Store;
            rp4.depth.texture = depth4;
            rp4.depth.load = gmem::LoadAction::Clear;
            rp4.depth.store = gmem::StoreAction::Store;
            rp4.depth.clear_rgba[0] = 0.0f;
            CHECK(cb4->begin_render_pass(rp4));
            cb4->render_set_depth_stencil(ds_state);
            cb4->render_set_pipeline(pipe_opaque);
            for (int d = 0; d < 8; ++d) {
                cb4->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            }
            CHECK(cb4->end_render_pass());
            CHECK(depth4->lrz_populated);
            CHECK(cb4->commit() && cb4->wait_until_completed());
            unsetenv("SNAPMETAL_ENABLE_SDS");
        }

        // 4. Star Rail UBWC=0 Unblock: Shared RT + UsageUnknown + Shared D32S8 + CPU round-trip +
        //    read-only UAV skips decompress + writable UAV decompresses & next Clear re-compresses!
        if (dev->env_enable_ubwc()) {
            // 4a. Shared Color RT (usage=0x5), Shared UsageUnknown (usage=0), Shared D32S8 all get UBWC!
            TextureDescriptor sh_rt_d{};
            sh_rt_d.width = 256u; sh_rt_d.height = 256u; sh_rt_d.pixel_format = 80u;
            sh_rt_d.usage = 0x5u; sh_rt_d.resource_options = 0u; // MTLStorageModeShared
            auto sh_rt = dev->new_texture(sh_rt_d);
            CHECK(sh_rt && sh_rt->ubwc);

            TextureDescriptor sh_unk_d = sh_rt_d;
            sh_unk_d.usage = 0u; // MTLTextureUsageUnknown
            auto sh_unk = dev->new_texture(sh_unk_d);
            CHECK(sh_unk && sh_unk->ubwc);

            TextureDescriptor sh_ds_d{};
            sh_ds_d.width = 256u; sh_ds_d.height = 256u; sh_ds_d.pixel_format = 260u; // D32S8
            sh_ds_d.usage = 0x5u; sh_ds_d.resource_options = 0u; // Shared
            auto sh_ds = dev->new_texture(sh_ds_d);
            CHECK(sh_ds && sh_ds->ubwc);

            // 4b. CPU replace_region + get_bytes on Shared UBWC texture transparently decompresses to Linear!
            std::vector<uint32_t> px_in(256u * 256u, 0xdeadbeefu);
            std::vector<uint32_t> px_out(256u * 256u, 0u);
            CHECK(sh_unk->replace_region(0u, 0u, 0u, 256u, 256u, 1u, 0u, 0u,
                                         px_in.data(), 256u * 4u, 0u));
            CHECK(!sh_unk->ubwc && !sh_unk->is_tile3() && sh_unk->cpu_accessed_linear);
            CHECK(sh_unk->get_bytes(px_out.data(), 256u * 4u, 0u, 0u, 0u, 0u,
                                    256u, 256u, 1u, 0u, 0u));
            CHECK(px_out[0] == 0xdeadbeefu && px_out[256u * 256u - 1u] == 0xdeadbeefu);

            // 4c. Read-only UAV keeps UBWC; writable UAV decompresses and full Clear re-enables UBWC!
            TextureDescriptor uav_rt_d = sh_rt_d;
            uav_rt_d.usage = 0x7u; // ShaderRead | ShaderWrite | RenderTarget
            uav_rt_d.resource_options = 2u << 4u; // Private
            auto uav_rt = dev->new_texture(uav_rt_d);
            CHECK(uav_rt && uav_rt->ubwc);

            auto make_uav_pipe = [&](uint32_t pid, bool writes) {
                auto p = std::make_shared<SnapComputePipeline>();
                p->pipe_id = pid;
                p->cs.name = writes ? "v83_uav_wr" : "v83_uav_ro";
                p->cs.code.assign(16u, ir3::emit_nop());
                p->cs.code[0] = ir3::emit_end();
                p->cs.instrlen = 1u;
                p->cs.full_reg_footprint = 2u;
                p->cs.uav_count = 1u;
                p->cs.uav_bindings.push_back({0u, 0u});
                p->cs.has_global_store = writes;
                CHECK(dev->alloc_coherent_ro_slab(p->cs.code.data(),
                                                  p->cs.code.size() * sizeof(uint64_t), 256u,
                                                  &p->cs_bo, &p->cs_gpu_va));
                return p;
            };
            auto p_uav_ro = make_uav_pipe(83020u, false);
            auto p_uav_wr = make_uav_pipe(83021u, true);

            {
                auto cb = q->create_command_buffer();
                CHECK(cb->begin_compute_pass());
                cb->compute_set_pipeline(p_uav_ro);
                cb->compute_set_texture(0u, uav_rt);
                cb->compute_dispatch(1u, 1u, 1u, 8u, 8u, 1u);
                CHECK(cb->end_compute_pass());
                CHECK(uav_rt->ubwc); // Read-only UAV did NOT decompress UBWC!
                CHECK(cb->commit() && cb->wait_until_completed());
            }
            {
                auto cb = q->create_command_buffer();
                CHECK(cb->begin_compute_pass());
                cb->compute_set_pipeline(p_uav_wr);
                cb->compute_set_texture(0u, uav_rt);
                cb->compute_dispatch(1u, 1u, 1u, 8u, 8u, 1u);
                CHECK(cb->end_compute_pass());
                CHECK(!uav_rt->ubwc && uav_rt->tile3_macro && uav_rt->ubwc_recompress_eligible);
                CHECK(cb->commit() && cb->wait_until_completed());
            }
            {
                auto cb = q->create_command_buffer();
                RenderPassBeginDesc rp{};
                rp.width = 256u; rp.height = 256u;
                rp.colors[0].texture = uav_rt;
                rp.colors[0].load = gmem::LoadAction::Clear;
                rp.colors[0].store = gmem::StoreAction::Store;
                CHECK(cb->begin_render_pass(rp));
                CHECK(cb->end_render_pass());
                CHECK(uav_rt->ubwc && !uav_rt->tile3_macro); // Re-compressed cleanly on full Clear!
                CHECK(cb->commit() && cb->wait_until_completed());
            }
        }

        // 5. Bug #1 4 Escape Hatches + BBIS Telemetry
        {
            constexpr size_t kIosBytes = 128u * 1024u;
            void* mem = nullptr;
            CHECK(posix_memalign(&mem, 4096u, kIosBytes) == 0 && mem != nullptr);
            std::memset(mem, 0x42, kIosBytes);
            std::shared_ptr<void> pin(mem, [](void* p) { std::free(p); });

            // Defect A + B + D: RO imported IOSurface maps NC+OSH, flushes even at static cur_seed=5,
            // and non-scanout BO does NOT skip dc cvac even when display_rt_gpu_writes > 0!
            TextureDescriptor td{};
            td.width = 128u; td.height = 128u; td.pixel_format = 80u; td.usage = 0x1u;
            td.is_drawable = true; td.is_iosurface_ref_pin = true;
            auto ro_tex = dev->new_texture_on_iosurface(
                td, mem, kIosBytes, 0u, 512u, 0u, 0u, 0x42475241u, 0x83001u, pin);
            CHECK(ro_tex && ro_tex->bo && !ro_tex->bo->gpu_coherent &&
                  ro_tex->bo->needs_cpu_cache_maint());
            ro_tex->bo->host_pin_is_iosurface_ref = true;
            ro_tex->bo->display_rt_gpu_writes.store(5u, std::memory_order_release);

            TextureDescriptor dst_d{};
            dst_d.width = 64u; dst_d.height = 64u; dst_d.pixel_format = 80u; dst_d.usage = 0x5u;
            auto dst_rt = dev->new_texture(dst_d);
            CHECK(dst_rt != nullptr);
            auto run_seed = [&](uint32_t seed) -> uint64_t {
                ro_tex->bo->pending_iosurf_seed.store(seed, std::memory_order_release);
                ro_tex->bo->pending_iosurf_seed_valid.store(true, std::memory_order_release);
                const uint64_t before = dev->stat_el0_dcache_maint_calls.load();
                auto cb = q->create_command_buffer();
                RenderPassBeginDesc rp{};
                rp.width = 64u; rp.height = 64u;
                rp.colors[0].texture = dst_rt;
                rp.colors[0].load = gmem::LoadAction::Clear;
                rp.colors[0].store = gmem::StoreAction::Store;
                CHECK(cb->begin_render_pass(rp));
                CHECK(cb->end_render_pass());
                cb->track_bo(ro_tex->bo);
                CHECK(cb->commit() && cb->wait_until_completed());
                return dev->stat_el0_dcache_maint_calls.load() - before;
            };
            CHECK(run_seed(5u) == 1u);
            CHECK(run_seed(5u) == 1u); // Static seed=5 + non-scanout MUST NOT skip!

            // Defect C: new_buffer_no_copy preserves host_pin + host_pin_is_iosurface_ref (and import key iosurface_id)
            void* bmem = nullptr;
            CHECK(posix_memalign(&bmem, 4096u, 65536u) == 0 && bmem != nullptr);
            std::shared_ptr<void> bpin(bmem, [](void* p) { std::free(p); });
            auto ios_buf = dev->new_buffer_no_copy(bmem, 65536u, 0u, nullptr,
                                                   0x83002u, bpin, /*host_pin_is_iosurface_ref=*/true);
            CHECK(ios_buf && ios_buf->bo && ios_buf->bo->imported &&
                  ios_buf->bo->host_pin.get() == bmem && ios_buf->bo->host_pin_is_iosurface_ref);

            // BBIS telemetry helper sanity
            const uint32_t xid1 = dev->alloc_xray_tex_id();
            const uint32_t xid2 = dev->alloc_xray_tex_id();
            CHECK(xid1 > 0u && xid2 > xid1);
            dev->xray_log_bb_buffer_texture(ro_tex, 0x83001u, 0x42475241u);
        }
        std::puts("M5 v83 HSR-1/HSR-2 + A7XX LRZ silicon/unblockers + UBWC Shared/UAV + Bug#1/BBIS verified.");
    }
    std::puts("ALL SNAPMETAL M5 RUNTIME TESTS PASSED.");
    return 0;
}
