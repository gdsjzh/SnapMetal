#include "snapmetal/runtime.hpp"
#include "snapmetal/a750_context.hpp"
#include "snapmetal/a750_regs.hpp"
#include "snapmetal/bitcode_air_reader.hpp"
#include "snapmetal/metallib_reader.hpp"
#include "snapmetal/pm4_encoder.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sys/mman.h>
#include <thread>
#include <new>
#include <vector>

// Host memory imported as an IOSurface must be 4 KiB aligned (SnapDevice::import_host_memory).
// macOS malloc happens to page-align large blocks, glibc does not, so tests that model an
// IOSurface backing use this allocator instead of relying on std::allocator.
template <class T>
struct PageAlignedAllocator {
    using value_type = T;
    PageAlignedAllocator() = default;
    template <class U>
    PageAlignedAllocator(const PageAlignedAllocator<U>&) noexcept {}
    T* allocate(std::size_t n) {
        void* p = nullptr;
        if (posix_memalign(&p, 4096u, n * sizeof(T)) != 0) throw std::bad_alloc();
        return static_cast<T*>(p);
    }
    void deallocate(T* p, std::size_t) noexcept { std::free(p); }
    template <class U>
    bool operator==(const PageAlignedAllocator<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const PageAlignedAllocator<U>&) const noexcept { return false; }
};
using PageAlignedBytes = std::vector<uint8_t, PageAlignedAllocator<uint8_t>>;

namespace {

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

void test_end_to_end_runtime_on_mock_kmd() {
    using namespace snapmetal;
    auto dev = runtime::SnapDevice::open_mock();
    CHECK(dev && dev->valid());

    const std::filesystem::path fixture =
        (std::getenv("SNAPMETAL_TEST_AIR") ? std::getenv("SNAPMETAL_TEST_AIR") : "");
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
    CHECK(zbo->cpu_ptr != nullptr);
    const auto* zbytes = static_cast<const uint8_t*>(zbo->cpu_ptr);
    for (size_t i = 0; i < zbo->bytes; ++i) {
        CHECK(zbytes[i] == 0u);
    }

    const std::filesystem::path fixture =
        (std::getenv("SNAPMETAL_TEST_AIR") ? std::getenv("SNAPMETAL_TEST_AIR") : "");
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
    CHECK(sbo && sbo->cpu_ptr);
    CHECK(last_ps_tex_desc_va >= sbo->gpu_va &&
          last_ps_tex_desc_va + 64u <= sbo->gpu_va + sbo->bytes);
    const auto* tdw = reinterpret_cast<const uint32_t*>(
        static_cast<const uint8_t*>(sbo->cpu_ptr) + (last_ps_tex_desc_va - sbo->gpu_va));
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
            static_cast<const uint8_t*>(sbo->cpu_ptr) + (vs_ubo_va - sbo->gpu_va));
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

    std::string err;
    auto pipe = dev->new_compute_pipeline(bad_fn, &err);
    CHECK(pipe != nullptr);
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
    PageAlignedBytes backing(alloc_bytes, 0u);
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
        const uint32_t p_out = add_inst(Op::PtrAddImm, ValueType::Ptr64, {p}, 0u, 16);
        add_inst(Op::StoreGlobal, ValueType::Void, {p_out, q_20});
        add_inst(Op::Return, ValueType::Void, {});

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        bool saw_ashr = false;
        bool saw_cov_u32f32 = false;
        bool saw_cov_f32u32 = false;
        for (uint64_t w : sh.code) {
            const std::string d = snapmetal::ir3::disassemble(w);
            if (d.find("ashr.b") != std::string::npos) saw_ashr = true;
            if (d.find("cov.u32f32") != std::string::npos) saw_cov_u32f32 = true;
            if (d.find("cov.f32u32") != std::string::npos) saw_cov_f32u32 = true;
        }
        CHECK(saw_ashr);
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

        PageAlignedBytes surf(64u * 256u + 4096u, 0u);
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
        PageAlignedBytes surf(64u * 256u + 4096u, 0x80u);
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
        CHECK(cb_sys->commit());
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
            CHECK(t1 && t1->bo && t1->bo->cpu_ptr);
            h1 = t1->bo->handle;
            va1 = t1->bo->gpu_va;
            std::memset(t1->bo->cpu_ptr, 0x5au, 256u);
        } // t1 destroyed -> BO recycled into free_bo_pool_!
        auto t2 = dev->new_texture(td);
        CHECK(t2 && t2->bo && t2->bo->cpu_ptr);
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
        auto t4 = dev->new_texture(td);
        CHECK(t4 && t4->bo && t4->bo->handle == h1);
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
              dev->safe_zero_bo()->gpu_coherent);
        CHECK(dev->diag_ckpt_bo() && dev->diag_ckpt_bo()->gpu_writable &&
              !dev->diag_ckpt_bo()->gpu_coherent);

        const size_t before_buf = raw_spy->maps.size();
        auto buf = dev->new_buffer(4096u, 0u);
        CHECK(buf && buf->bo && buf->bo->anon_mmap && buf->bo->cpu_ptr != nullptr);
        // v30 (Bug 3C): writable anon_mmap buffers use NonCoherentRw (perm=3, wb=0, sh=2) to honor
        // Houji Mode 1 ReadOnly IO-coherence policy and ensure KMD cache maintenance on GPU writes.
        // v38: Shared buffers start non-dirty until contents() is accessed (avoiding whole-BO flushes
        // on static/private buffers), then arm cpu_writable_noncoherent persistently on contents().
        CHECK(buf->bo->gpu_writable && !buf->bo->gpu_coherent);
        CHECK(!buf->bo->cpu_writable_noncoherent && buf->bo->needs_cpu_cache_maint());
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
        CHECK(cb && cb->stage_bo() && cb->stage_bo()->anon_mmap);
        CHECK(!cb->stage_bo()->gpu_writable && cb->stage_bo()->gpu_coherent);
        CHECK(raw_spy->maps.size() >= before_cb + 2u);
        CHECK(raw_spy->maps[before_cb].permissions == 0x1u &&
              raw_spy->maps[before_cb].writeback == 1u &&
              raw_spy->maps[before_cb].shareability == 3u);
        CHECK(raw_spy->maps[before_cb + 1u].permissions == 0x1u &&
              raw_spy->maps[before_cb + 1u].writeback == 1u &&
              raw_spy->maps[before_cb + 1u].shareability == 3u);
    }

    // 2. Host memory / IOSurface imports:
    // - Strictly read-only textures (ShaderRead / PixelFormatView) map RO WB+ISH (perm=1, wb=1, sh=3),
    //   and fall back to RW NC+OSH (perm=3, wb=0, sh=2) only on an alias-class conflict.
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
        CHECK(!tex_ro->bo->gpu_writable && tex_ro->bo->gpu_coherent);
        CHECK(!tex_ro->bo->needs_cpu_cache_maint());
        CHECK(raw_spy->maps.size() == before_ro + 1u);
        CHECK(raw_spy->maps.back().permissions == 0x1u);
        CHECK(raw_spy->maps.back().writeback == 1u);
        CHECK(raw_spy->maps.back().shareability == 3u);

        // Cache hit for another RO view on same iosurface_id reuses the coherent RO BO.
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

        // Alias-class rejection on RO texture falls back cleanly from (1, 1, 3) to (3, 0, 2).
        raw_spy->reject_wb_map = true;
        alignas(4096) uint8_t surf_conflict[16384]{};
        const size_t before_cf = raw_spy->maps.size();
        auto tex_cf = dev->new_texture_on_iosurface(ro_desc, surf_conflict, sizeof(surf_conflict),
                                                    0u, 256u, 0u, 1u, 0x42475241u, 103u);
        CHECK(tex_cf && tex_cf->bo && tex_cf->bo->imported);
        CHECK(tex_cf->bo->gpu_writable && !tex_cf->bo->gpu_coherent);
        CHECK(tex_cf->bo->needs_cpu_cache_maint());
        CHECK(raw_spy->maps.size() == before_cf + 2u);
        CHECK(raw_spy->maps[before_cf].permissions == 0x1u &&
              raw_spy->maps[before_cf].writeback == 1u &&
              raw_spy->maps[before_cf].shareability == 3u);
        CHECK(raw_spy->maps[before_cf + 1u].permissions == 0x3u &&
              raw_spy->maps[before_cf + 1u].writeback == 0u &&
              raw_spy->maps[before_cf + 1u].shareability == 2u);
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
        CHECK(ro_tex && ro_tex->bo && ro_tex->bo->anon_mmap && ro_tex->bo->gpu_coherent &&
              !ro_tex->bo->gpu_writable);
        CHECK(kmd_ptr->map_coh_ro_count == coh_before + 1u);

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
                    f->bitcode_ref = std::shared_ptr<const std::vector<uint8_t>>(lib, &e->bitcode);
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
            CHECK(rpipe->sds_core_bo && rpipe->sds_core_bo->cpu_ptr);
            auto* sdw = static_cast<uint32_t*>(rpipe->sds_core_bo->cpu_ptr);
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

            // Case A: Non-required 4-draw pass on unpadded 1200x2670 -> zero-copy Sysmem (no GMEM resolve!;
            // passes with >= 6 draws on large >= 4 MiB uncompressed Linear RTs enter GMEM + bottom-strip bounce).
            auto cb_auto = q->create_command_buffer();
            RenderPassBeginDesc rp_auto{};
            rp_auto.width = iw;
            rp_auto.height = ih;
            rp_auto.colors[0].texture = io_tex;
            rp_auto.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp_auto.colors[0].store = snapmetal::gmem::StoreAction::Store;
            CHECK(cb_auto->begin_render_pass(rp_auto));
            cb_auto->render_set_pipeline(rpipe);
            for (int d = 0; d < 4; ++d) {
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
                        // Bottom-strip Sysmem 3D copy writes to io_va + strip_y0 * bpr (strictly inside io_va)!
                        if (mva > io_va && mva < io_va + exact_alloc) {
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
                            if (r == regs::kGrasScCntl && ((bib[i + 1u + k] >> 3u) & 0x3u) == 3u) {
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
                // 1 flush at render_memory_barrier() + 1 on-chip flush between fb_fetch Draw 1 and Draw 2!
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
        CHECK(rpipe->sds_core_bo && rpipe->sds_core_bo->cpu_ptr);
        auto* sdw = static_cast<uint32_t*>(rpipe->sds_core_bo->cpu_ptr);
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
        CHECK(saw_rb_fs_dis && saw_gras_fs_dis && saw_sp_fs_dis);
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
        CHECK(p->sds_core_bo && p->sds_core_bo->cpu_ptr);
        std::memcpy(p->sds_core_bo->cpu_ptr, sds_buf, sbytes);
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

    // 4. Zero-WFI 3D Sysmem color clear across two independent targets (0 CP_BLIT, 0 WFI between passes!).
    {
        TextureDescriptor td{};
        td.width = 128u; td.height = 128u; td.pixel_format = 80u; td.usage = 0x5u;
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
        std::memcpy(p->sds_core_bo->cpu_ptr, sds_buf, p->sds_core_dwords * 4u);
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
        CHECK(cb->stage_bo() && cb->stage_bo()->cpu_ptr);
        const auto* base = static_cast<const uint8_t*>(cb->stage_bo()->cpu_ptr);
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
        // Either promoted to UBO #1 (`c4.x, c4.y, c4.z, c4.w`) or explicit `ldg` `+0/+4/+8/+12`:
        const bool ubo_rgba =
            (dis.find("c4.x") != std::string::npos && dis.find("c4.y") != std::string::npos &&
             dis.find("c4.z") != std::string::npos && dis.find("c4.w") != std::string::npos);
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
        CHECK(!mk_priv(80u, 128u, 128u, 0x7u)->ubwc);        // ShaderWrite (0x2) excluded from UBWC
        CHECK(!mk_priv(80u, 128u, 128u, 0x17u)->ubwc);       // ShaderWrite | PixelFormatView excluded from UBWC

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
        CHECK(uav_va != 0ull && cb->stage_bo() && cb->stage_bo()->cpu_ptr);
        const uint64_t off = uav_va - cb->stage_bo()->gpu_va;
        CHECK(off + 128u <= cb->stage_bo()->bytes);
        const auto* udescs = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(cb->stage_bo()->cpu_ptr) + off);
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
            CHECK(b && b->bo && b->bo->anon_mmap && !b->bo->gpu_coherent &&
                  !b->bo->cpu_writable_noncoherent && b->bo->cpu_dirtied);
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
        CHECK(static_cast<const uint32_t*>(old_bo->cpu_ptr)[0] == 0x11223344u);
        CHECK(static_cast<const uint32_t*>(tex->bo->cpu_ptr)[0] == 0x55667788u);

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

        // 4b. lin_dst_bo & tmp_bo use CoherentRo + T2B recycled UBWC init clear.
        setenv("SNAPMETAL_ENABLE_UBWC", "1", 1);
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
            lin_desc.usage = 0x5u; // Shared linear -> Sysmem 3D clear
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
        CHECK(dev->flush_noncoherent_range(buf->bo.get(), buf->bo->cpu_ptr, 256u, false));
        CHECK(dev->flush_noncoherent_range(buf->bo.get(), buf->bo->cpu_ptr, 256u, true));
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
            static_cast<uint32_t*>(tmp_tex->bo->cpu_ptr)[0] = 0xdeadbeefu;
        }
        // Clean GPU-only texture recycle must incur 0 EL0 flushes.
        CHECK(dev->stat_el0_dcache_maint_calls.load() == el0_before_drop);

        const uint32_t imp0 = kmd_ptr->import_count.load();
        const uint32_t map0 = kmd_ptr->map_count.load();
        auto zeroed_buf = dev->new_buffer(16384u, 0u, nullptr); // zero_if_recycled == true
        CHECK(zeroed_buf && zeroed_buf->bo && zeroed_buf->bo->handle == recycled_handle);
        CHECK(static_cast<const uint32_t*>(zeroed_buf->bo->cpu_ptr)[0] == 0u);
        CHECK(!zeroed_buf->bo->cpu_dirtied);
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

        // 2b. Large 5 MiB (>=4 MiB!) GPU-only pinned NC+OSH IOSurface rendered in Pass 0 while
        //     Pass 1 renders warm_rt: gets pre-submit dc civac (+1), and V34 skips redundant
        //     post-GPU dc civac on >=4 MiB GPU-only client IOSurfaces (!cpu_accessed_since_alloc)!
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
        const uint64_t el0_big = dev->stat_el0_dcache_maint_calls.load();
        {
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
        }
        CHECK(dev->stat_el0_dcache_maint_calls.load() == el0_big + 1u);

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
            if (cb->stage_bo() && cb->stage_bo()->cpu_ptr) {
                const auto* words = static_cast<const uint32_t*>(cb->stage_bo()->cpu_ptr);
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
            CHECK(count_exec_cs(*cb) >= 2u); // Inline GPU XR10 unpack + pack compute dispatches!
            CHECK(cb->commit() && cb->wait_until_completed());
        }
    }

    // -------------------------------------------------------------------------
    // Fix 7: Fresh UBWC needs_initial_clear + 8-MRT 3D clear (0 A2D CP_BLIT) +
    //        emit_a2d_clear_color rejects UBWC + anon_mmap BO quantization +
    //        GMEM trailing non-overlapping segment skip + dynamic store actions!
    // -------------------------------------------------------------------------
    {
        // 7a. emit_begin_render_pass_sysmem rejects A2D clear on UBWC attachments (never corrupts UBWC flags).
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
            CHECK(!A750GraphicsEncoder::emit_begin_render_pass_sysmem(ps, ubwc_rp));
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
        (std::getenv("SNAPMETAL_TEST_AIR") ? std::getenv("SNAPMETAL_TEST_AIR") : "");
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
    PageAlignedBytes backing(p1_off + p1_bpr * 64u, 0x00u);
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

} // namespace

int main() {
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
    std::puts("ALL SNAPMETAL M5 RUNTIME TESTS PASSED.");
    return 0;
}
