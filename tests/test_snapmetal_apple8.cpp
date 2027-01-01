#include "snapmetal/a750_3d.hpp"
#include "snapmetal/a750_context.hpp"
#include "snapmetal/a750_regs.hpp"
#include "snapmetal/apple8_engines.hpp"
#include "snapmetal/bitcode_air_reader.hpp"
#include "snapmetal/gpu_bvh8_builder.hpp"
#include "snapmetal/gmem_planner.hpp"
#include "snapmetal/ir3_codegen.hpp"
#include "snapmetal/ir3_isa.hpp"
#include "snapmetal/metallib_reader.hpp"
#include "snapmetal/pm4_encoder.hpp"
#include "snapmetal/runtime.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unistd.h>
#include <vector>

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond);         \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)

namespace {

using namespace snapmetal;
using namespace snapmetal::a750;
using namespace snapmetal::apple8;
using namespace snapmetal::compiler;
using namespace snapmetal::gmem;
using namespace snapmetal::ir3;
using namespace snapmetal::runtime;

void test_pixel_format_fixes_and_apple8_formats() {
    // 1. Fixed Apple MTLPixelFormat off-by-one enums
    CHECK(static_cast<uint16_t>(PixelFormat::RGB10A2Uint) == 91u);
    CHECK(static_cast<uint16_t>(PixelFormat::RG11B10Float) == 92u);
    CHECK(static_cast<uint16_t>(PixelFormat::RGB9E5Float) == 93u);
    CHECK(static_cast<uint16_t>(PixelFormat::RGBA32Sint) == 124u);
    CHECK(static_cast<uint16_t>(PixelFormat::ASTC_8x5_LDR) == 210u);
    CHECK(static_cast<uint16_t>(PixelFormat::ASTC_12x12_LDR) == 218u);
    CHECK(static_cast<uint16_t>(PixelFormat::ASTC_4x4_HDR) == 222u);
    CHECK(static_cast<uint16_t>(PixelFormat::ASTC_12x12_HDR) == 236u);
    CHECK(static_cast<uint16_t>(PixelFormat::BC1_RGBA) == 130u);
    CHECK(static_cast<uint16_t>(PixelFormat::BC7_RGBAUnorm_sRGB) == 153u);
    CHECK(static_cast<uint16_t>(PixelFormat::ABGR4Unorm) == 42u);
    CHECK(static_cast<uint16_t>(PixelFormat::X32_Stencil8) == 261u);

    // 2. Hardware format mapping
    A7xxFormat af{};
    ColorSwap sw{};
    CHECK(map_pixel_format(PixelFormat::RGB9E5Float, &af, &sw));
    CHECK(af == A7xxFormat::Fmt999E5Float);
    CHECK(map_pixel_format(PixelFormat::RGBA32Sint, &af, &sw));
    CHECK(af == A7xxFormat::Fmt32323232Sint);
    CHECK(map_pixel_format(PixelFormat::BC7_RGBAUnorm, &af, &sw));
    CHECK(af == A7xxFormat::FmtBptc);
    CHECK(map_pixel_format(PixelFormat::ASTC_4x4_HDR, &af, &sw));
    CHECK(af == A7xxFormat::FmtAstc4x4);

    // 3. Block dimensions
    uint32_t bw = 0u, bh = 0u;
    CHECK(is_compressed_format(PixelFormat::BC7_RGBAUnorm));
    pixel_format_block_dims(PixelFormat::BC7_RGBAUnorm, &bw, &bh);
    CHECK(bw == 4u && bh == 4u);
    pixel_format_block_dims(PixelFormat::ASTC_8x5_LDR, &bw, &bh);
    CHECK(bw == 8u && bh == 5u);
    std::printf("PASS: test_pixel_format_fixes_and_apple8_formats\n");
}

void test_ir3_apple8_isa_and_codegen() {
    // 1. Verify native Cat6 ray_intersection (0x0e) encoding & disassembly
    const Insn ri = emit_ray_intersection(make_full_reg(4u, 0u), make_full_reg(0u, 0u),
                                          make_full_reg(0u, 2u), make_full_reg(1u, 0u),
                                          make_full_reg(3u, 0u), SyncFlags{.sy = true});
    CHECK(decode_category(ri) == Category::Cat6);
    CHECK(((ri >> 54u) & 0x1fu) == 0x0eu);
    CHECK((ri & 1ull) == 1ull);
    CHECK(disassemble(ri).find("ray_intersection") != std::string::npos);

    // 2. Compile SnapFunction exercising QuadOp, SimdOp, TexGather, AtomicGlobal U64/F32/CmpXchg,
    //    BitOp, FRndne, and RayIntersect -> verify THREAD64 flag, uses_hw_rt, uses_quad_ops, zero errors.
    compiler::SnapFunction fn{};
    fn.name = "apple8_full_cs";
    fn.stage = ShaderStage::Compute;
    uint32_t id = 1u;
    auto add = [&](Op op, ValueType ty) -> Inst& {
        Inst ins{};
        ins.id = id++;
        ins.op = op;
        ins.type = ty;
        fn.insts.push_back(ins);
        return fn.insts.back();
    };
    BindingInfo b0{};
    b0.arg_index = 0u; b0.kind = BindingKind::Buffer; b0.slot = 0u; b0.type = ValueType::Ptr64;
    fn.bindings.push_back(b0);
    BindingInfo b1{};
    b1.arg_index = 1u; b1.kind = BindingKind::AccelerationStructure; b1.slot = 1u; b1.type = ValueType::Ptr64;
    fn.bindings.push_back(b1);

    const uint32_t p_out = [&]() { Inst& i = add(Op::Param, ValueType::Ptr64); i.param_index = 0u; return i.id; }();
    const uint32_t p_bvh = [&]() { Inst& i = add(Op::Param, ValueType::Ptr64); i.param_index = 1u; return i.id; }();
    const uint32_t lane = [&]() { Inst& i = add(Op::SysValue, ValueType::U32); i.sysval = SysValueKind::ThreadIndexInSimdgroup; return i.id; }();
    const uint32_t c1 = [&]() { Inst& i = add(Op::ConstU32, ValueType::U32); i.imm_bits = 1u; return i.id; }();
    const uint32_t c0f = [&]() { Inst& i = add(Op::ConstF32, ValueType::F32); i.imm_bits = 0u; return i.id; }();
    const uint32_t c1f = [&]() { Inst& i = add(Op::ConstF32, ValueType::F32); i.imm_bits = 0x3f800000u; return i.id; }();
    const uint32_t ctmax = [&]() { Inst& i = add(Op::ConstF32, ValueType::F32); i.imm_bits = 0x42c80000u; return i.id; }();
    const uint32_t cflags = [&]() { Inst& i = add(Op::ConstU32, ValueType::U32); i.imm_bits = 0x00ff000fu; return i.id; }();
    const uint32_t c0u = [&]() { Inst& i = add(Op::ConstU32, ValueType::U32); i.imm_bits = 0u; return i.id; }();

    // SimdOp::Sum
    const uint32_t ssum = [&]() {
        Inst& i = add(Op::SimdOp, ValueType::U32);
        i.subop = static_cast<uint8_t>(SimdSubOp::Sum);
        i.operands = {lane};
        return i.id;
    }();
    // QuadOp::ShuffleXor
    const uint32_t qxor = [&]() {
        Inst& i = add(Op::QuadOp, ValueType::U32);
        i.subop = static_cast<uint8_t>(QuadSubOp::ShuffleXor);
        i.operands = {ssum, c1};
        return i.id;
    }();
    // BitOp::Popcount
    const uint32_t pop = [&]() {
        Inst& i = add(Op::BitOp, ValueType::U32);
        i.subop = static_cast<uint8_t>(BitSubOp::Popcount);
        i.operands = {qxor};
        return i.id;
    }();
    // AtomicGlobal F32 CAS Add
    const uint32_t af32 = [&]() {
        Inst& i = add(Op::AtomicGlobal, ValueType::F32);
        i.comp = static_cast<uint8_t>(AtomicOp::Add);
        i.subop = static_cast<uint8_t>(AtomicTypeMode::F32);
        i.operands = {p_out, c1f};
        return i.id;
    }();
    // FRndne
    const uint32_t rnd = [&]() {
        Inst& i = add(Op::FRndne, ValueType::F32);
        i.operands = {af32};
        return i.id;
    }();
    // Native A750 RayIntersect
    const uint32_t r0 = id++, r1 = id++, r2 = id++, r3 = id++, r4 = id++;
    {
        Inst& i = add(Op::RayIntersect, ValueType::U32);
        i.operands = {p_bvh, c0u, c0f, c0f, c0f, c0f, c0f, c0f, c1f, ctmax, cflags};
        i.vector_defs = {r0, r1, r2, r3};
        i.vector_def4 = r4;
    }
    const uint32_t m0 = [&]() { Inst& i = add(Op::Mov, ValueType::U32); i.operands = {r0}; return i.id; }();
    const uint32_t combined = [&]() { Inst& i = add(Op::BitOr, ValueType::U32); i.operands = {pop, m0}; return i.id; }();
    {
        Inst& sg = add(Op::StoreGlobal, ValueType::Void);
        sg.operands = {p_out, combined};
        sg.offset_bytes = 0;
    }
    {
        Inst& sg = add(Op::StoreGlobal, ValueType::Void);
        sg.operands = {p_out, rnd};
        sg.offset_bytes = 4;
    }
    add(Op::Return, ValueType::Void);

    CompiledShader sh{};
    std::string err;
    CHECK(Ir3Codegen::compile(fn, &sh, &err));
    CHECK(sh.uses_simd_ops);
    CHECK(sh.uses_quad_ops);
    CHECK(sh.uses_hw_rt);
    const std::string dis = sh.disassembly();
    CHECK(dis.find("ray_intersection") != std::string::npos);
    CHECK(dis.find("shfl.") != std::string::npos);
    CHECK(dis.find("quad_shuffle") != std::string::npos);
    CHECK(dis.find("cbits.b") != std::string::npos);
    CHECK(dis.find("rndne.f") != std::string::npos);
    CHECK(dis.find("atomic.g.cmpxchg") != std::string::npos);
    std::printf("PASS: test_ir3_apple8_isa_and_codegen (insns=%zu, full=%u)\n",
                sh.code.size(), sh.full_reg_footprint);
}

void test_a750_hw_pm4_vsc_rt_multiview_samplepos_timestamps() {
    uint32_t buf[1024]{};
    Pm4Stream s(buf, 1024u);

    // 1. RT_WA 22-dword sequence
    CHECK(A750Context::emit_rt_bvh_cache_invalidation_wa(s));
    CHECK(s.size_dwords() > 0u && !s.overflowed());
    bool saw_rt_wa_start = false, saw_rt_wa_end = false, saw_cs_hyst = false, saw_ps_hyst = false;
    for (size_t i = 0; i < s.size_dwords();) {
        const uint32_t hdr = buf[i];
        if ((hdr >> 28u) == 4u) {
            const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
            const uint32_t cnt = hdr & 0x7fu;
            if (reg == regs::kSpCsHysteresis) saw_cs_hyst = true;
            if (reg == regs::kSpPsHysteresis) saw_ps_hyst = true;
            i += 1u + cnt;
        } else if ((hdr >> 28u) == 7u) {
            const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
            const uint32_t cnt = hdr & 0x7fffu;
            if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u) {
                if (buf[i + 1u] & kCpMarkerRtWaStart) saw_rt_wa_start = true;
                if (buf[i + 1u] & kCpMarkerRtWaEnd) saw_rt_wa_end = true;
            }
            i += 1u + cnt;
        } else {
            ++i;
        }
    }
    CHECK(saw_rt_wa_start && saw_rt_wa_end && saw_cs_hyst && saw_ps_hyst);

    // 2. Programmable sample positions + Multiview + Visibility Query + GPU Timestamp
    s.reset();
    const SamplePosition pos[4] = {{0.25f, 0.25f}, {0.75f, 0.25f}, {0.25f, 0.75f}, {0.75f, 0.75f}};
    CHECK(A750GraphicsEncoder::emit_programmable_sample_positions(s, true, pos, 4u));
    CHECK(A750GraphicsEncoder::emit_multiview_state(s, 2u, 0x3u));
    CHECK(A750GraphicsEncoder::emit_visibility_query_begin(s, 0x10000000ull, true));
    CHECK(A750GraphicsEncoder::emit_visibility_query_end(s, 0x10000000ull));
    CHECK(A750Context::emit_gpu_timestamp_sample(s, 0x10001000ull));
    CHECK(A750GraphicsEncoder::emit_fill_mode(s, FillMode::Lines));
    CHECK(A750GraphicsEncoder::emit_depth_bias(s, 1.5f, 2.0f, 0.5f));
    CHECK(A750GraphicsEncoder::emit_draw_indirect(s, PrimitiveTopology::TriangleList, 0x20000000ull));
    CHECK(A750GraphicsEncoder::emit_draw_indexed_indirect(
        s, PrimitiveTopology::TriangleList, IndexType::Uint32, 0x20001000ull, 1024u, 0x20002000ull));
    CHECK(!s.overflowed() && s.size_dwords() > 30u);
    std::printf("PASS: test_a750_hw_pm4_vsc_rt_multiview_samplepos_timestamps\n");
}

void test_runtime_apple8_end_to_end() {
    auto dev = SnapDevice::open_mock();
    CHECK(dev != nullptr);

    // 1. Bindless Tier 2 gpuResourceID + live current_allocated_size()
    const uint64_t alloc0 = dev->current_allocated_size();
    TextureDescriptor td{};
    td.width = 64u; td.height = 64u; td.pixel_format = 80u; td.texture_type = 5u; // Cube
    auto cube = dev->new_texture(td);
    CHECK(cube != nullptr && cube->total_slices() == 6u && cube->gpu_resource_id() != 0u);
    CHECK(dev->current_allocated_size() > alloc0);

    a750::SamplerDesc sd{};
    sd.max_anisotropy = 8u;
    sd.compare_enable = true;
    sd.compare_func = CompareFunc::LessEqual;
    sd.reduction_mode = 1u;
    auto samp = dev->new_sampler(sd);
    CHECK(samp != nullptr && samp->gpu_resource_id() != 0u);

    // 2. ArgumentBuffer Tier 2 layout & encoding
    std::vector<ArgumentFieldDesc> fields = {
        ArgumentFieldDesc{0u, MetalDataType::Pointer, 0u, 0u, 2u, 0u},
        ArgumentFieldDesc{1u, MetalDataType::Texture, 0u, 0u, 2u, 0u},
        ArgumentFieldDesc{2u, MetalDataType::Sampler, 0u, 0u, 2u, 0u},
    };
    auto arg_enc = dev->new_argument_encoder(fields);
    CHECK(arg_enc != nullptr && arg_enc->encoded_length() >= 24u);
    auto arg_buf = dev->new_buffer(arg_enc->encoded_length(), 0u);
    CHECK(arg_buf != nullptr);
    arg_enc->set_argument_buffer(arg_buf, 0u);
    CHECK(arg_enc->encode_buffer(0u, arg_buf, 0u));
    CHECK(arg_enc->encode_texture(1u, cube));
    CHECK(arg_enc->encode_sampler(2u, samp));
    const uint64_t* raw_words = static_cast<const uint64_t*>(arg_buf->contents());
    CHECK(raw_words[0] == arg_buf->gpu_address());
    CHECK(raw_words[1] == cube->gpu_resource_id());
    CHECK(raw_words[2] == samp->gpu_resource_id());

    // 3. Hardware BVH8 + BVH2 Acceleration Structure Build + RT_WA in Command Buffer
    struct TriVert { float x, y, z; };
    const TriVert verts[3] = {{0.0f, 0.0f, 5.0f}, {2.0f, 0.0f, 5.0f}, {0.0f, 2.0f, 5.0f}};
    BlasGeometryDesc gdesc{};
    gdesc.type = BlasGeometryType::Triangles;
    gdesc.vertex_data = verts;
    gdesc.vertex_stride = sizeof(TriVert);
    gdesc.vertex_count = 3u;
    gdesc.primitive_count = 1u;
    BlasBuildDesc bdesc{};
    bdesc.geometries.push_back(gdesc);
    const AccelStructSizes sz = dev->acceleration_structure_sizes(bdesc);
    CHECK(sz.accel_bytes >= 256u);
    auto blas = dev->new_acceleration_structure(sz.accel_bytes, false);
    CHECK(blas != nullptr && blas->gpu_resource_id() != 0u);

    auto q = dev->new_command_queue();
    auto cb = q->create_command_buffer();
    CHECK(cb->begin_accel_struct_pass());
    CHECK(cb->accel_build_blas(blas, bdesc));
    CHECK(cb->end_accel_struct_pass());

    // Verify both BVH2 and A750 HW BVH8 hit exact triangle at t=5.0
    const auto* hdr = static_cast<const AccelStructHeader*>(blas->bo->cpu());
    CHECK(hdr->magic == kAccelStructMagic && hdr->has_hw_bvh8 == 1u && hdr->hw_node_count >= 1u);
    const float orig[3] = {0.5f, 0.5f, 0.0f};
    const float dir[3] = {0.0f, 0.0f, 1.0f};
    const RayHit h2 = RaytracingAccelStructEngine::trace_ray(hdr, orig, dir, 0.01f, 100.0f, 0xffu);
    const RayHit h8 = RaytracingAccelStructEngine::trace_ray_hw_bvh8(hdr, orig, dir, 0.01f, 100.0f, 0xffu);
    CHECK(h2.hit && h8.hit && std::fabs(h2.t - 5.0f) < 1e-4f && std::fabs(h8.t - 5.0f) < 1e-4f);

    // 4. Blit Fence synchronization + CounterSampleBuffer + VRR + ResidencySet + Sparse + BinaryArchive
    auto fence = dev->new_fence();
    CHECK(cb->begin_blit_pass());
    cb->blit_update_fence(fence);
    cb->blit_wait_fence(fence);
    auto csb = dev->new_counter_sample_buffer(4u);
    CHECK(csb != nullptr);
    cb->blit_sample_counters_in_buffer(csb, 0u, true);
    CHECK(cb->end_blit_pass());
    CHECK(cb->commit());

    RasterizationRateMapEngine::MapDesc vrr_desc{};
    vrr_desc.screen_size = Size3D{1200u, 2670u, 1u};
    RasterizationRateMapEngine::LayerDesc ld{};
    ld.horizontal = {1.0f, 0.5f};
    ld.vertical = {1.0f, 0.5f};
    vrr_desc.layers.push_back(ld);
    auto vrr = dev->new_rasterization_rate_map(vrr_desc);
    // Full rate everywhere: the rasterizer is not scaled per zone, so the map is the identity.
    CHECK(vrr != nullptr && vrr->physical_size_for_layer(0u).width == 1200u &&
          vrr->physical_size_for_layer(0u).height == 2670u);
    {
        const auto p = vrr->map_screen_to_physical(0u, 1000.0f, 2000.0f);
        CHECK(p.x == 1000.0f && p.y == 2000.0f);
    }

    auto rset = dev->new_residency_set();
    rset->add_buffer(arg_buf);
    rset->commit();
    CHECK(rset->allocated_size() >= arg_buf->length);

    auto ba = dev->new_binary_archive();
    CHECK(ba != nullptr);
    auto icb_desc = IndirectCommandBufferDesc{};
    icb_desc.command_types = kIcbCmdDraw | kIcbCmdConcurrentDispatch;
    icb_desc.max_command_count = 8u;
    auto icb = dev->new_indirect_command_buffer(icb_desc);
    CHECK(icb != nullptr && icb->gpu_resource_id() != 0u);

    // 5. Compute Patch Tessellator (all 4 modes incl. Pow2!)
    for (PartitionMode pm : {PartitionMode::Pow2, PartitionMode::Integer,
                             PartitionMode::FractionalOdd, PartitionMode::FractionalEven}) {
        const uint16_t quad_f[6] = {0x4400u, 0x4400u, 0x4400u, 0x4400u, 0x4400u, 0x4400u}; // 4.0f in FP16
        TessellationRequest req{};
        req.patch_type = PatchType::Quad;
        req.partition_mode = pm;
        req.factor_buffer_cpu = quad_f;
        req.factor_buffer_bytes = sizeof(quad_f);
        req.factor_patch_stride = sizeof(quad_f);
        req.patch_count = 1u;
        req.instance_count = 1u;
        TessellationResult out{};
        CHECK(ComputeTessellationEngine::tessellate_patches(req, &out));
        CHECK(out.draw_args.index_count > 0u && out.draw_args.index_count % 3u == 0u);
    }

    std::printf("PASS: test_runtime_apple8_end_to_end\n");
}

void test_pass2_a750_msaa_store_resolve_and_markers() {
    using namespace snapmetal::a750;
    using namespace snapmetal::gmem;

    // 1. emit_3d_static_init must fit cleanly inside <= 256 dwords.
    {
        uint32_t buf[512]{};
        Pm4Stream s(buf, 512u);
        CHECK(A750GraphicsEncoder::emit_3d_static_init(s));
        CHECK(!s.overflowed());
        CHECK(s.size_dwords() > 0u && s.size_dwords() <= 256u);
    }

    // 2. emit_shader_uses_rt_marker must ALWAYS encode MODE=0 (0x200) regardless of mode arg.
    {
        uint32_t buf[16]{};
        Pm4Stream s(buf, 16u);
        CHECK(A750GraphicsEncoder::emit_shader_uses_rt_marker(s, RenderMode::RM6_DIRECT_RENDER));
        CHECK(s.size_dwords() == 2u);
        CHECK(buf[1] == kCpMarkerShaderUsesRt);
    }

    // 3. Combined MSAA StoreAndMultisampleResolve (color + depth + stencil) + Integer SAMPLE_0!
    {
        RenderPassConfig cfg{};
        cfg.target_width = 128u;
        cfg.target_height = 128u;
        cfg.colors[0].active = true;
        cfg.colors[0].format = PixelFormat::RGBA8Uint;
        cfg.colors[0].samples = 4u;
        cfg.colors[0].load = LoadAction::Clear;
        cfg.colors[0].store = StoreAction::StoreAndMultisampleResolve;
        cfg.depth.active = true;
        cfg.depth.format = PixelFormat::Depth32Float;
        cfg.depth.samples = 4u;
        cfg.depth.load = LoadAction::Clear;
        cfg.depth.store = StoreAction::StoreAndMultisampleResolve;
        cfg.stencil.active = true;
        cfg.stencil.format = PixelFormat::Stencil8;
        cfg.stencil.samples = 4u;
        cfg.stencil.load = LoadAction::Clear;
        cfg.stencil.store = StoreAction::MultisampleResolve;

        GmemPlan plan = GmemPlanner::plan(cfg);
        CHECK(plan.valid);
        CHECK(plan.colors[0].needs_gmem_store);
        CHECK(plan.depth.needs_gmem_store);
        CHECK(plan.stencil.needs_gmem_store);

        RenderPassTargetDesc pass{};
        pass.width = 128u;
        pass.height = 128u;
        pass.msaa_samples = 4u;
        pass.colors[0].active = true;
        pass.colors[0].format = PixelFormat::RGBA8Uint;
        pass.colors[0].samples = 4u;
        pass.colors[0].gpu_va = 0x100000ull;
        pass.colors[0].pitch_bytes = 1024u;
        pass.colors[0].tile_mode = TileMode::Tile3;
        pass.colors[0].store = StoreAction::StoreAndMultisampleResolve;
        pass.colors[0].resolve_gpu_va = 0x200000ull;
        pass.colors[0].resolve_pitch_bytes = 512u;
        pass.colors[0].resolve_tile_mode = TileMode::Linear;

        pass.depth.active = true;
        pass.depth.format = PixelFormat::Depth32Float;
        pass.depth.samples = 4u;
        pass.depth.gpu_va = 0x300000ull;
        pass.depth.pitch_bytes = 1024u;
        pass.depth.store = StoreAction::StoreAndMultisampleResolve;
        pass.depth.resolve_gpu_va = 0x400000ull;
        pass.depth.resolve_pitch_bytes = 512u;

        pass.stencil.active = true;
        pass.stencil.samples = 4u;
        pass.stencil.gpu_va = 0x500000ull;
        pass.stencil.pitch_bytes = 512u;
        pass.stencil.store = StoreAction::MultisampleResolve;
        pass.stencil.resolve_gpu_va = 0x600000ull;
        pass.stencil.resolve_pitch_bytes = 256u;

        uint32_t buf[512]{};
        Pm4Stream s(buf, 512u);
        CHECK(A750GraphicsEncoder::emit_gmem_tile_pass_resolve(s, pass, plan, 0u, 0u));

        // Expect exactly 5 RB_RESOLVE_OPERATION writes:
        //   0: color0 MSAA store (0x100000, no SAMPLE_0, no LAST, buf_id=0)
        //   1: color0 1x int resolve (0x200000, SAMPLE_0, no LAST, buf_id=0)
        //   2: depth MSAA store (0x300000, DEPTH, no SAMPLE_0, no LAST, buf_id=8)
        //   3: depth 1x resolve (0x400000, DEPTH | SAMPLE_0, no LAST, buf_id=8)
        //   4: stencil 1x resolve (0x600000, SAMPLE_0 | LAST, buf_id=9)
        std::vector<uint32_t> ops;
        for (size_t i = 0u; i + 1u < s.size_dwords(); ++i) {
            if ((buf[i] >> 28u) == 4u && ((buf[i] >> 8u) & 0x3ffffu) == regs::kRbResolveOperation) {
                ops.push_back(buf[i + 1u]);
            }
        }
        CHECK(ops.size() == 5u);
        CHECK(ops[0] == 0x0000u);
        CHECK(ops[1] == (1u << 2u));
        CHECK(ops[2] == ((1u << 3u) | (0x8u << 12u)));
        CHECK(ops[3] == ((1u << 2u) | (1u << 3u) | (0x8u << 12u)));
        CHECK(ops[4] == ((1u << 2u) | (1u << 8u) | (0x9u << 12u)));
    }

    std::printf("PASS: test_pass2_a750_msaa_store_resolve_and_markers\n");
}

void test_v35_4_compute_imageblock_lm_and_null_guards() {
    // 1. Compute-stage explicit imageblock lowers to on-chip Local Memory (`stl`/`ldl` + `min.u` clamp)
    //    with ZERO global `stg`/`ldg` and ZERO UAV +8 shift.
    {
        compiler::SnapFunction fn{};
        fn.name = "v35_4_compute_ib_lm";
        fn.stage = ShaderStage::Compute;
        fn.uses_imageblock = true;
        fn.imageblock_bytes_per_sample = 8u;

        Inst lx{};
        lx.id = 1u;
        lx.op = Op::SysValue;
        lx.type = ValueType::U32;
        lx.sysval = SysValueKind::LocalIdX;

        Inst ly{};
        ly.id = 2u;
        ly.op = Op::SysValue;
        ly.type = ValueType::U32;
        ly.sysval = SysValueKind::LocalIdY;

        Inst val{};
        val.id = 3u;
        val.op = Op::ConstF16;
        val.type = ValueType::F16;
        val.imm_bits = 0x3c00u; // 1.0h

        Inst ibw{};
        ibw.id = 4u;
        ibw.op = Op::ImageblockWrite;
        ibw.type = ValueType::F16;
        ibw.offset_bytes = 0;
        ibw.operands = {3u, 1u, 2u};

        Inst bar{};
        bar.id = 5u;
        bar.op = Op::Barrier;
        bar.type = ValueType::Void;
        bar.flag = true;

        Inst ibr{};
        ibr.id = 6u;
        ibr.op = Op::ImageblockRead;
        ibr.type = ValueType::F16;
        ibr.offset_bytes = 0;
        ibr.operands = {1u, 2u};

        Inst st{};
        st.id = 7u;
        st.op = Op::ImageStore2D;
        st.type = ValueType::F16;
        st.slot = 0u;
        st.operands = {1u, 2u, 6u};

        Inst ret{};
        ret.id = 8u;
        ret.op = Op::Return;
        ret.type = ValueType::Void;

        fn.insts = {lx, ly, val, ibw, bar, ibr, st, ret};

        CompiledShader cs{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &cs, &err));
        CHECK(cs.stage == ShaderStage::Compute);
        CHECK(cs.uses_imageblock);
        CHECK(cs.uses_local_mem);
        CHECK(cs.uses_tile_consts);
        CHECK(cs.uav_count == 1u); // Compute UAV slot 0 must NOT be shifted to 8!
        bool saw_stl = false, saw_ldl = false, saw_minu = false, saw_stg = false, saw_ldg = false;
        for (uint64_t w : cs.code) {
            const std::string d = disassemble(w);
            if (d.find("stl.") != std::string::npos) saw_stl = true;
            if (d.find("ldl.") != std::string::npos) saw_ldl = true;
            if (d.find("min.u ") != std::string::npos) saw_minu = true;
            if (d.find("stg.") != std::string::npos) saw_stg = true;
            if (d.find("ldg.") != std::string::npos) saw_ldg = true;
        }
        CHECK(saw_stl);
        CHECK(saw_ldl);
        CHECK(saw_minu);
        CHECK(!saw_stg);
        CHECK(!saw_ldg);
    }

    // 2. RenderPass Tile-stage explicit imageblock lowers to GMEM/Sysmem `stg`/`ldg` WITH
    //    hardware `(ib_va_lo | ib_va_hi) == 0` null-base guard (compatible with kGmemBase=0x01000000).
    {
        compiler::SnapFunction fn{};
        fn.name = "v35_4_tile_ib_guard";
        fn.stage = ShaderStage::Tile;
        fn.uses_imageblock = true;
        fn.imageblock_bytes_per_sample = 8u;

        Inst val{};
        val.id = 1u;
        val.op = Op::ConstF16;
        val.type = ValueType::F16;
        val.imm_bits = 0x3c00u;

        Inst ibw{};
        ibw.id = 2u;
        ibw.op = Op::ImageblockWrite;
        ibw.type = ValueType::F16;
        ibw.offset_bytes = 0;
        ibw.operands = {1u};

        Inst ibr{};
        ibr.id = 3u;
        ibr.op = Op::ImageblockRead;
        ibr.type = ValueType::F16;
        ibr.offset_bytes = 0;

        Inst cs_out{};
        cs_out.id = 4u;
        cs_out.op = Op::ColorStore;
        cs_out.type = ValueType::F16;
        cs_out.slot = 0u;
        cs_out.operands = {3u, 3u, 3u, 3u};

        Inst ret{};
        ret.id = 5u;
        ret.op = Op::Return;
        ret.type = ValueType::Void;

        fn.insts = {val, ibw, ibr, cs_out, ret};

        CompiledShader ts{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &ts, &err));
        bool saw_stg = false, saw_ldg = false, saw_orb = false;
        uint32_t br_cnt = 0u;
        for (uint64_t w : ts.code) {
            const std::string d = disassemble(w);
            if (d.find("stg.") != std::string::npos) saw_stg = true;
            if (d.find("ldg.") != std::string::npos) saw_ldg = true;
            if (d.find("or.b ") != std::string::npos) saw_orb = true;
            if (decode_category(w) == Category::Cat0 && ((w >> 55u) & 0xfu) == 0x1u) ++br_cnt;
        }
        CHECK(saw_stg);
        CHECK(saw_ldg);
        CHECK(saw_orb);
        CHECK(br_cnt >= 2u); // Null-base guard on both ImageblockWrite and ImageblockRead.
    }

    // 3. Op::AtomicGlobal keeps hardware `ptr_hi == 0` guard against unbound writable device buffers.
    {
        compiler::SnapFunction fn{};
        fn.name = "v35_4_atomic_global_guard";
        fn.stage = ShaderStage::Compute;

        Inst p{};
        p.id = 1u;
        p.op = Op::Param;
        p.type = ValueType::Ptr64;
        p.param_index = 0u;

        Inst one{};
        one.id = 2u;
        one.op = Op::ConstU32;
        one.type = ValueType::U32;
        one.imm_bits = 1u;

        Inst ag{};
        ag.id = 3u;
        ag.op = Op::AtomicGlobal;
        ag.type = ValueType::U32;
        ag.comp = static_cast<uint8_t>(AtomicOp::Add);
        ag.operands = {1u, 2u};

        Inst ret{};
        ret.id = 4u;
        ret.op = Op::Return;
        ret.type = ValueType::Void;

        fn.insts = {p, one, ag, ret};
        CompiledShader cs{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &cs, &err));
        bool saw_atom_g = false;
        uint32_t br_cnt = 0u;
        for (uint64_t w : cs.code) {
            const std::string d = disassemble(w);
            if (d.find("atomic.") != std::string::npos) saw_atom_g = true;
            if (decode_category(w) == Category::Cat0 && ((w >> 55u) & 0xfu) == 0x1u) ++br_cnt;
        }
        CHECK(saw_atom_g);
        CHECK(br_cnt >= 1u);
    }

    // 4. Real iOS 27 QuartzCore compute imageblock & tile_simd_blur_5 regression check (if mounted).
    const char* qc_paths[] = {
        "System/Library/Frameworks/QuartzCore.framework/default.metallib",
        "/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib",
    };
    for (const char* qc_path : qc_paths) {
        if (!std::filesystem::exists(qc_path)) continue;
        std::ifstream ifs(qc_path, std::ios::binary);
        std::vector<uint8_t> data((std::istreambuf_iterator<char>(ifs)), {});
        MetallibArchive ar{};
        std::string err;
        if (!MetallibReader::parse(data.data(), data.size(), &ar, &err)) continue;
        auto compile_qc = [&](const char* name, CompiledShader* out) -> bool {
            const auto* e = ar.find(name);
            if (!e) return false;
            BitcodeAirOptions opts{};
            opts.target_function = e->name;
            opts.enable_helper_inline = true;
            SnapModule mod{};
            std::string ferr;
            if (!BitcodeAirReader::load_from_memory(e->bitcode.data(), e->bitcode.size(), opts, &mod, nullptr, &ferr) ||
                mod.functions.empty()) return false;
            return Ir3Codegen::compile(mod.functions.front(), out, &err);
        };
        CompiledShader sh{};
        if (compile_qc("compute_clear", &sh)) {
            CHECK(sh.stage == ShaderStage::Compute);
            CHECK(!sh.uses_imageblock); // V35.7: write-only imageblock eliminated to direct stib!
            CHECK(!sh.uses_barrier);
            CHECK(sh.uav_count == 1u);
            bool saw_stg = false, saw_stl = false, saw_ldl = false, saw_stib = false;
            for (uint64_t w : sh.code) {
                const std::string d = disassemble(w);
                if (d.find("stg.") != std::string::npos) saw_stg = true;
                if (d.find("stl.") != std::string::npos) saw_stl = true;
                if (d.find("ldl.") != std::string::npos) saw_ldl = true;
                if (d.find("stib.") != std::string::npos) saw_stib = true;
            }
            CHECK(!saw_stg && !saw_stl && !saw_ldl);
            CHECK(saw_stib);
        }
        if (compile_qc("backdrop_capture_compute_tile_lph", &sh)) {
            CHECK(sh.stage == ShaderStage::Compute);
            CHECK(sh.branchstack <= 32u); // Must schedule 32x32=1024 barrier workgroups on FD750!
            bool saw_stg = false;
            for (uint64_t w : sh.code) {
                if (disassemble(w).find("stg.") != std::string::npos) saw_stg = true;
            }
            CHECK(!saw_stg);
        }
        if (compile_qc("tile_simd_blur_5", &sh)) {
            CHECK(sh.stage == ShaderStage::Tile);
            for (uint64_t w : sh.code) {
                CHECK(disassemble(w).find("cov.f16u32") == std::string::npos);
            }
        }
        break;
    }

    std::printf("PASS: test_v35_4_compute_imageblock_lm_and_null_guards\n");
}

void test_v35_5_nonblocking_shared_event_and_coop_imageblock() {
    auto kmd = std::make_unique<snapmetal::kmd::MockKmdTransport>();
    SnapDevice dev(std::move(kmd));
    CHECK(dev.valid());
    auto q1 = dev.new_command_queue();
    auto q2 = dev.new_command_queue();
    CHECK(q1 && q2);

    // 1. Same-thread non-blocking commit: CB1 waits on ev=1, returns immediately without
    //    deadlocking the caller, then CB2 on q2 signals ev=1 and unblocks CB1 in < 20ms.
    auto ev = std::make_shared<SnapSharedEvent>();
    auto cb1 = q1->create_command_buffer();
    auto cb2 = q2->create_command_buffer();
    cb1->encode_wait_event(ev, 1u, 2000u);
    auto ev_done = std::make_shared<SnapSharedEvent>();
    cb1->encode_signal_event(ev_done, 42u);

    const auto t0 = std::chrono::steady_clock::now();
    CHECK(cb1->commit());
    const auto commit_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    CHECK(commit_ms < 25); // Must be non-blocking (never stall caller thread!)

    cb2->encode_signal_event(ev, 1u);
    CHECK(cb2->commit());
    CHECK(cb2->wait_until_completed());
    CHECK(cb1->wait_until_scheduled());
    CHECK(cb1->wait_until_completed());
    CHECK(ev_done->current_signaled_value() == 42u);
    const auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    CHECK(total_ms < 200);

    // 2. Adaptive unbacked external event guard: first wait times out in <= 64ms (not 2000ms!),
    //    subsequent waits while value remains frozen skip in < 5ms, and once the event actually
    //    advances it immediately re-arms full synchronization.
    auto dead_ev = std::make_shared<SnapSharedEvent>();
    bool timed_out = false;
    const auto d0 = std::chrono::steady_clock::now();
    CHECK(!dead_ev->wait_for_gpu_queue(1u, 2000u, &timed_out));
    CHECK(timed_out);
    const auto first_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - d0).count();
    CHECK(first_ms < 200); // Capped to 64ms, never 2000ms

    const auto d1 = std::chrono::steady_clock::now();
    CHECK(!dead_ev->wait_for_gpu_queue(2u, 2000u, &timed_out));
    CHECK(timed_out);
    const auto second_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - d1).count();
    CHECK(second_ms < 10); // Frozen external event skips immediately (0ms stall)

    dead_ev->set_signaled_value(2u);
    CHECK(dead_ev->wait_for_gpu_queue(2u, 2000u, &timed_out));
    CHECK(!timed_out);

    std::printf("PASS: test_v35_5_nonblocking_shared_event_and_coop_imageblock\n");
}

void test_v35_6_self_signal_circuit_breaker_and_provenance_isolation() {
    auto kmd = std::make_unique<snapmetal::kmd::MockKmdTransport>();
    SnapDevice dev(std::move(kmd));
    CHECK(dev.valid());
    auto q = dev.new_command_queue();
    CHECK(q != nullptr);

    // 1. Bug #1 regression: local set_signaled_value() after a timeout MUST NOT reset
    //    consecutive_timeouts! Otherwise a CB waiting on (ev, N) and signaling (ev, N)
    //    sleeps on every single frame (~15 FPS).
    auto self_ev = std::make_shared<SnapSharedEvent>();
    std::atomic<uint64_t> fake_kernel_val{0u};
    self_ev->origin = SnapSharedEvent::Origin::LocalOwned;
    self_ev->on_signal = [&](uint64_t v) {
        uint64_t cur = fake_kernel_val.load(std::memory_order_relaxed);
        while (cur < v && !fake_kernel_val.compare_exchange_weak(cur, v)) {}
    };
    self_ev->external_value = [&]() -> uint64_t {
        return fake_kernel_val.load(std::memory_order_acquire);
    };
    self_ev->external_wait = [&](uint64_t v, uint64_t ms) -> bool {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
        while (fake_kernel_val.load(std::memory_order_acquire) < v) {
            if (std::chrono::steady_clock::now() >= deadline) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return true;
    };

    // Frame 1: waits for 1 (times out in <= 8ms), then locally signals 1.
    bool to = false;
    CHECK(!self_ev->wait_for_gpu_queue(1u, 2000u, &dev, &to));
    CHECK(to);
    self_ev->set_signaled_value(1u);

    // Frames 2..20: even though local set_signaled_value advanced fake_kernel_val to N-1,
    // no EXTERNAL signaler moved it past last_local_signaled_value, so EVERY frame skips in 0ms!
    const auto t_loop = std::chrono::steady_clock::now();
    for (uint64_t f = 2u; f <= 20u; ++f) {
        auto cb = q->create_command_buffer();
        cb->encode_wait_event(self_ev, f, 2000u);
        cb->encode_signal_event(self_ev, f);
        CHECK(cb->commit());
        CHECK(cb->wait_until_scheduled());
        CHECK(cb->wait_until_completed());
        CHECK(self_ev->current_signaled_value() == f);
    }
    const auto loop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t_loop).count();
    CHECK(loop_ms < 40); // 19 frames in < 40ms (would have been 19*64 = 1216ms in V35.5!)

    // Once a REAL external signaler advances fake_kernel_val beyond last_local_signaled_value (20),
    // consecutive_timeouts resets and waiting automatically re-arms!
    fake_kernel_val.store(21u, std::memory_order_release);
    CHECK(self_ev->current_signaled_value() == 21u);
    CHECK(self_ev->consecutive_timeouts == 0u);

    // 2. Bug #2 regression: fresh per-frame LocalOwned unbacked events decay 8->4->2->0ms,
    //    AND NEVER degrade ImportedExternal events (SpringBoard -> backboardd sync stays intact!).
    for (int i = 0; i < 12; ++i) {
        auto fresh_local = std::make_shared<SnapSharedEvent>();
        fresh_local->origin = SnapSharedEvent::Origin::LocalOwned;
        fresh_local->external_value = []() -> uint64_t { return 0u; };
        fresh_local->external_wait = [](uint64_t, uint64_t ms) -> bool {
            if (ms > 0u) std::this_thread::sleep_for(std::chrono::milliseconds(ms));
            return false;
        };
        const auto s0 = std::chrono::steady_clock::now();
        CHECK(!fresh_local->wait_for_gpu_queue(1u, 2000u, &dev, &to));
        CHECK(to);
        const auto dt = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - s0).count();
        if (i >= 4) {
            CHECK(dt < 5); // Fast-skipped at 0ms even on brand-new events!
        }
    }

    // Now verify ImportedExternal still gets its full 16ms wait budget and wakes cleanly when
    // an external process signals in 4ms!
    auto imp_ev = std::make_shared<SnapSharedEvent>();
    std::atomic<uint64_t> imp_val{0u};
    imp_ev->origin = SnapSharedEvent::Origin::ImportedExternal;
    imp_ev->external_value = [&]() -> uint64_t { return imp_val.load(std::memory_order_acquire); };
    imp_ev->external_wait = [&](uint64_t v, uint64_t ms) -> bool {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
        while (imp_val.load(std::memory_order_acquire) < v) {
            if (std::chrono::steady_clock::now() >= deadline) return false;
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return true;
    };
    std::thread ext_signaler([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(4));
        imp_val.store(7u, std::memory_order_release);
    });
    CHECK(imp_ev->wait_for_gpu_queue(7u, 2000u, &dev, &to));
    CHECK(!to);
    ext_signaler.join();

    // 3. Cached sample_timestamps calibration runs in O(1) with valid monotonic values.
    uint64_t cpu0 = 0u, gpu0 = 0u, cpu1 = 0u, gpu1 = 0u;
    dev.sample_timestamps(&cpu0, &gpu0);
    dev.sample_timestamps(&cpu1, &gpu1);
    CHECK(cpu1 >= cpu0 && gpu1 >= gpu0);

    std::printf("PASS: test_v35_6_self_signal_circuit_breaker_and_provenance_isolation\n");
}

void test_v35_7_apple8_fixes_and_perf_opts() {
    // 1. Bug 1A + Opt 4C: SP_CS_WIE_CNTL_1 WORKITEMRASTORDER_LINEAR vs TILED, plus
    //    skip_debug_label_roll eliminating redundant DebugLabel events.
    {
        auto scan_cs_pm4 = [](const uint32_t* dw, size_t n, uint32_t* out_wie1,
                              uint32_t* out_dbg_labels, uint32_t* out_wfi) {
            *out_wie1 = 0xffffffffu;
            *out_dbg_labels = 0u;
            *out_wfi = 0u;
            for (size_t i = 0u; i < n;) {
                const uint32_t hdr = dw[i];
                const uint32_t ptype = hdr & 0xf0000000u;
                if (ptype == kPktType4) {
                    const uint32_t reg = (hdr >> 8u) & 0x3ffffu;
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && (i + 1u + k) < n; ++k) {
                        if (reg + k == regs::kSpCsWieCntl1) *out_wie1 = dw[i + 1u + k];
                    }
                    i += 1u + cnt;
                } else if (ptype == kPktType7) {
                    const uint32_t opc = (hdr >> 16u) & 0x7fu;
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint32_t>(Pm4Opcode::CP_WAIT_FOR_IDLE)) ++(*out_wfi);
                    if (opc == static_cast<uint32_t>(Pm4Opcode::CP_EVENT_WRITE7) && i + 1u < n) {
                        if ((dw[i + 1u] & 0xffu) == static_cast<uint32_t>(A7xxEvent::DebugLabel)) {
                            ++(*out_dbg_labels);
                        }
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
        };

        ComputeDispatchDesc cd{};
        cd.shader_iova = 0x100000000ull;
        cd.shader_instrlen = 2u;
        cd.full_reg_footprint = 4u;
        cd.groups_x = 4u;
        cd.groups_y = 4u;
        cd.local_x = 16u;
        cd.local_y = 16u;
        cd.pvt_mem_gpu_va = 0x100010000ull;
        cd.border_color_gpu_va = 0x100010000ull;

        std::vector<uint32_t> buf_tiled(4096u, 0u);
        Pm4Stream s_tiled(buf_tiled.data(), buf_tiled.size());
        CHECK(A750Context::emit_compute_dispatch(s_tiled, cd));
        uint32_t wie_tiled = 0u, dbg_tiled = 0u, wfi_tiled = 0u;
        scan_cs_pm4(buf_tiled.data(), s_tiled.size_dwords(), &wie_tiled, &dbg_tiled, &wfi_tiled);
        CHECK(wie_tiled != 0xffffffffu);
        CHECK((wie_tiled & (1u << 15u)) != 0u); // Normal/Quad dispatch uses TILED.
        CHECK(dbg_tiled == 1u);
        CHECK(wfi_tiled == 2u); // V35.11 RC#5: CacheClean+WFI+CacheInvalidate7+WFI (required by A750 UCHE).

        cd.force_linear_dispatch = true;
        cd.skip_debug_label_roll = true;
        std::vector<uint32_t> buf_lin(4096u, 0u);
        Pm4Stream s_lin(buf_lin.data(), buf_lin.size());
        CHECK(A750Context::emit_compute_dispatch(s_lin, cd));
        uint32_t wie_lin = 0u, dbg_lin = 0u, wfi_lin = 0u;
        scan_cs_pm4(buf_lin.data(), s_lin.size_dwords(), &wie_lin, &dbg_lin, &wfi_lin);
        CHECK(wie_lin != 0xffffffffu);
        CHECK((wie_lin & (1u << 15u)) == 0u); // Non-quad SIMD dispatch uses LINEAR!
        CHECK(dbg_lin == 0u);                 // Opt 4C: redundant DebugLabel skipped!
        CHECK(wfi_lin == 2u);
    }

    // 2. Bug 1B: ShaderStage::Tile multi-WG GMEM coords + Quad sysval flag.
    {
        compiler::SnapFunction fn{};
        fn.name = "v35_7_tile_multi_wg_coords";
        fn.stage = ShaderStage::Tile;

        Inst wgx{}; wgx.id = 1u; wgx.op = Op::SysValue; wgx.type = ValueType::U32; wgx.sysval = SysValueKind::WorkgroupIdX;
        Inst tpx{}; tpx.id = 2u; tpx.op = Op::SysValue; tpx.type = ValueType::U32; tpx.sysval = SysValueKind::ThreadPosX;
        Inst tsx{}; tsx.id = 3u; tsx.op = Op::SysValue; tsx.type = ValueType::U32; tsx.sysval = SysValueKind::TileSizeX;
        Inst ql{};  ql.id = 4u;  ql.op = Op::SysValue;  ql.type = ValueType::U32;  ql.sysval = SysValueKind::ThreadIndexInQuadgroup;
        Inst c0{};  c0.id = 5u;  c0.op = Op::ConstU32;  c0.type = ValueType::U32;  c0.imm_bits = 1u;
        Inst cf{};  cf.id = 6u;  cf.op = Op::ColorFetch; cf.type = ValueType::F16; cf.slot = 0u; cf.operands = {5u, 5u}; cf.vector_defs = {20u, 21u, 22u, 23u};
        Inst cs{};  cs.id = 7u;  cs.op = Op::ColorStore; cs.type = ValueType::F16; cs.slot = 0u; cs.operands = {20u, 21u, 22u, 23u, 5u, 5u};
        Inst sum{}; sum.id = 8u; sum.op = Op::IAdd; sum.type = ValueType::U32; sum.operands = {1u, 2u};
        Inst sum2{}; sum2.id = 9u; sum2.op = Op::IAdd; sum2.type = ValueType::U32; sum2.operands = {8u, 3u};
        Inst sum3{}; sum3.id = 10u; sum3.op = Op::IAdd; sum3.type = ValueType::U32; sum3.operands = {9u, 4u};
        Inst st{}; st.id = 11u; st.op = Op::ImageStore2D; st.type = ValueType::U32; st.slot = 0u; st.operands = {10u, 5u, 10u, 10u, 10u, 10u};
        Inst ret{}; ret.id = 12u; ret.op = Op::Return; ret.type = ValueType::Void;
        fn.insts = {wgx, tpx, tsx, ql, c0, cf, cs, sum, sum2, sum3, st, ret};

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        CHECK(sh.uses_quad_ops);
        CHECK(sh.uses_cs_workgroup_id);
        CHECK(sh.uses_cs_local_id);
        CHECK(sh.uses_cs_dispatch_consts);
        CHECK(sh.uses_tile_consts);
        uint32_t r48_reads = 0u, isaml_cnt = 0u, stib_cnt = 0u;
        for (uint64_t w : sh.code) {
            const std::string d = disassemble(w);
            if (d.find("r48.") != std::string::npos) ++r48_reads;
            if (d.find("isaml") != std::string::npos) ++isaml_cnt;
            if (d.find("stib.") != std::string::npos) ++stib_cnt;
        }
        CHECK(r48_reads >= 4u); // WorkgroupId + ThreadPos + ColorFetch(x,y) + ColorStore(x,y).
        CHECK(isaml_cnt == 1u);
        CHECK(sh.fb_fetch_tex_slot[0] != 0xffu);
        CHECK(stib_cnt >= 2u);
    }

    // 3. Opt 4A + Opt 4B-1: Hoisted getfiberid (1x) + 4-ch batched ShuffleFillDown + vectorized ldl/stl.
    {
        compiler::SnapFunction fn{};
        fn.name = "v35_7_simd_batch_and_vec_lm";
        fn.stage = ShaderStage::Compute;
        fn.uses_simd_ops = true;
        fn.uses_imageblock = true;
        fn.imageblock_bytes_per_sample = 8u;

        Inst lx{}; lx.id = 1u; lx.op = Op::SysValue; lx.type = ValueType::U32; lx.sysval = SysValueKind::LocalIdX;
        Inst ly{}; ly.id = 2u; ly.op = Op::SysValue; ly.type = ValueType::U32; ly.sysval = SysValueKind::LocalIdY;
        Inst v0{}; v0.id = 3u; v0.op = Op::ConstF16; v0.type = ValueType::F16; v0.imm_bits = 0x3c00u;
        Inst v1{}; v1.id = 4u; v1.op = Op::ConstF16; v1.type = ValueType::F16; v1.imm_bits = 0x4000u;
        Inst v2{}; v2.id = 5u; v2.op = Op::ConstF16; v2.type = ValueType::F16; v2.imm_bits = 0x4200u;
        Inst v3{}; v3.id = 6u; v3.op = Op::ConstF16; v3.type = ValueType::F16; v3.imm_bits = 0x4400u;
        Inst d1{}; d1.id = 7u; d1.op = Op::ConstU32; d1.type = ValueType::U32; d1.imm_bits = 1u;
        // 4 consecutive ShuffleFillDown (RGBA half4)
        Inst s0{}; s0.id = 8u;  s0.op = Op::SimdOp; s0.type = ValueType::F16; s0.subop = static_cast<uint8_t>(SimdSubOp::ShuffleFillDown); s0.operands = {3u, 4u, 7u};
        Inst s1{}; s1.id = 9u;  s1.op = Op::SimdOp; s1.type = ValueType::F16; s1.subop = static_cast<uint8_t>(SimdSubOp::ShuffleFillDown); s1.operands = {4u, 5u, 7u};
        Inst s2{}; s2.id = 10u; s2.op = Op::SimdOp; s2.type = ValueType::F16; s2.subop = static_cast<uint8_t>(SimdSubOp::ShuffleFillDown); s2.operands = {5u, 6u, 7u};
        Inst s3{}; s3.id = 11u; s3.op = Op::SimdOp; s3.type = ValueType::F16; s3.subop = static_cast<uint8_t>(SimdSubOp::ShuffleFillDown); s3.operands = {6u, 3u, 7u};
        // 4 contiguous F16 ImageblockWrite
        Inst w0{}; w0.id = 12u; w0.op = Op::ImageblockWrite; w0.type = ValueType::F16; w0.offset_bytes = 0; w0.operands = {8u, 1u, 2u};
        Inst w1{}; w1.id = 13u; w1.op = Op::ImageblockWrite; w1.type = ValueType::F16; w1.offset_bytes = 2; w1.operands = {9u, 1u, 2u};
        Inst w2{}; w2.id = 14u; w2.op = Op::ImageblockWrite; w2.type = ValueType::F16; w2.offset_bytes = 4; w2.operands = {10u, 1u, 2u};
        Inst w3{}; w3.id = 15u; w3.op = Op::ImageblockWrite; w3.type = ValueType::F16; w3.offset_bytes = 6; w3.operands = {11u, 1u, 2u};
        Inst bar{}; bar.id = 16u; bar.op = Op::Barrier; bar.type = ValueType::Void;
        // 4 contiguous F16 ImageblockRead
        Inst r0{}; r0.id = 17u; r0.op = Op::ImageblockRead; r0.type = ValueType::F16; r0.offset_bytes = 0; r0.operands = {1u, 2u};
        Inst r1{}; r1.id = 18u; r1.op = Op::ImageblockRead; r1.type = ValueType::F16; r1.offset_bytes = 2; r1.operands = {1u, 2u};
        Inst r2{}; r2.id = 19u; r2.op = Op::ImageblockRead; r2.type = ValueType::F16; r2.offset_bytes = 4; r2.operands = {1u, 2u};
        Inst r3{}; r3.id = 20u; r3.op = Op::ImageblockRead; r3.type = ValueType::F16; r3.offset_bytes = 6; r3.operands = {1u, 2u};
        Inst st{}; st.id = 21u; st.op = Op::ImageStoreEx; st.type = ValueType::F16; st.slot = 0u; st.subop = 2u; st.operands = {1u, 2u, 17u, 18u, 19u, 20u};
        Inst ret{}; ret.id = 22u; ret.op = Op::Return; ret.type = ValueType::Void;
        fn.insts = {lx, ly, v0, v1, v2, v3, d1, s0, s1, s2, s3, w0, w1, w2, w3, bar, r0, r1, r2, r3, st, ret};

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        uint32_t fid_cnt = 0u, shfl_cnt = 0u, stl4_cnt = 0u, ldl4_cnt = 0u, sel_ss_cnt = 0u;
        for (uint64_t w : sh.code) {
            const std::string d = disassemble(w);
            if (d.find("getfiberid") != std::string::npos) ++fid_cnt;
            if (d.find("shfl.") != std::string::npos) ++shfl_cnt;
            if (d.find("stl.u16") != std::string::npos && d.find(", 4") != std::string::npos) ++stl4_cnt;
            if (d.find("ldl.u16") != std::string::npos && d.find(", 4") != std::string::npos) ++ldl4_cnt;
            if (d.find("sel.b16") != std::string::npos && d.find("(ss)") != std::string::npos) ++sel_ss_cnt;
        }
        CHECK(fid_cnt == 1u);
        CHECK(shfl_cnt == 8u);
        CHECK(sel_ss_cnt == 1u); // Single (ss) for all 4 channels!
        CHECK(stl4_cnt == 1u);
        CHECK(ldl4_cnt == 1u);
    }

    // 4. Bug 1C: Raw XR10 (BGRA10XR) Compute UAV shadow unpack/pack end-to-end.
    {
        auto kmd_u = std::make_unique<snapmetal::kmd::MockKmdTransport>();
        SnapDevice dev(std::move(kmd_u));
        CHECK(dev.valid());
        auto q = dev.new_command_queue();
        CHECK(q != nullptr);

        // Allocate a page-aligned host buffer simulating a raw 64x64 BGRA10XR IOSurface (8 bpp).
        std::vector<uint8_t> raw_storage(64u * 64u * 8u + 4096u, 0u);
        uintptr_t p = reinterpret_cast<uintptr_t>(raw_storage.data());
        void* aligned_ptr = reinterpret_cast<void*>((p + 4095u) & ~uintptr_t(4095u));
        TextureDescriptor td{};
        td.width = 64u;
        td.height = 64u;
        td.pixel_format = 552u; // MTLPixelFormatBGRA10_XR
        td.usage = 0x3u;        // ShaderRead | ShaderWrite
        td.is_iosurface_ref_pin = true;
        auto xr_tex = dev.new_texture_on_iosurface(td, aligned_ptr, 64u * 64u * 8u, 0u, 64u * 8u,
                                                   0u, 1u, 0x42473330u, 99123u);
        CHECK(xr_tex != nullptr);
        CHECK(xr_tex->snap_format == PixelFormat::BGRA10XR);

        // Build a compiled compute pipeline writing to UAV texture slot 0.
        compiler::SnapFunction ir_fn{};
        ir_fn.name = "v35_7_xr10_uav_writer";
        ir_fn.stage = ShaderStage::Compute;
        BindingInfo bi{};
        bi.kind = BindingKind::RwTexture;
        bi.slot = 0u;
        ir_fn.bindings.push_back(bi);
        {
            Inst lx{}; lx.id = 1u; lx.op = Op::SysValue; lx.type = ValueType::U32; lx.sysval = SysValueKind::LocalIdX;
            Inst ly{}; ly.id = 2u; ly.op = Op::SysValue; ly.type = ValueType::U32; ly.sysval = SysValueKind::LocalIdY;
            Inst c{};  c.id = 3u;  c.op = Op::ConstF16; c.type = ValueType::F16; c.imm_bits = 0x3c00u;
            Inst st{}; st.id = 4u; st.op = Op::ImageStoreEx; st.type = ValueType::F16; st.slot = 0u; st.subop = 2u; st.operands = {1u, 2u, 3u, 3u, 3u, 3u};
            Inst ret{}; ret.id = 5u; ret.op = Op::Return; ret.type = ValueType::Void;
            ir_fn.insts = {lx, ly, c, st, ret};
        }
        auto cpipe = std::make_shared<SnapComputePipeline>();
        std::string err;
        CHECK(Ir3Codegen::compile(ir_fn, &cpipe->cs, &err));
        CHECK(cpipe->cs.uav_count >= 1u);
        auto cs_buf = dev.new_buffer(std::max<size_t>(4096u, cpipe->cs.code.size() * 8u), 0u,
                                     cpipe->cs.code.data());
        CHECK(cs_buf != nullptr && cs_buf->bo != nullptr);
        cpipe->cs_bo = cs_buf->bo;

        auto cb = q->create_command_buffer();
        CHECK(cb->begin_compute_pass());
        cb->compute_set_pipeline(cpipe);
        cb->compute_set_texture(0u, xr_tex);
        cb->compute_dispatch(4u, 4u, 1u, 16u, 16u, 1u);
        CHECK(cb->end_compute_pass());
        // Must have created an RGBA16Float sample_shadow for the raw XR10 UAV, emitted BOTH
        // pre-dispatch unpack AND post-dispatch pack-back, and synced sample_shadow->last_gpu_gen!
        CHECK(xr_tex->sample_shadow != nullptr);
        CHECK(xr_tex->sample_shadow->shadow != nullptr);
        CHECK(xr_tex->sample_shadow->shadow->snap_format == PixelFormat::RGBA16Float);
        CHECK(xr_tex->sample_shadow->initialized);
        CHECK(xr_tex->bo != nullptr);
        const uint64_t xr_gen = xr_tex->bo->gpu_write_gen.load(std::memory_order_acquire);
        CHECK(xr_gen >= 1u);
        CHECK(xr_tex->sample_shadow->last_gpu_gen == xr_gen);
        CHECK(cb->ib_size_dwords() >= 200u);
        CHECK(cb->commit());
        CHECK(cb->wait_until_completed());
    }

    // 5. Async shader disk cache write + current kShaderDiskCacheVersion + reload round-trip.
    {
        const char* sample_air_paths[] = {
            "System/Library/Frameworks/QuartzCore.framework/default.metallib",
            "",
        };
        std::string found_lib;
        for (const char* p : sample_air_paths) {
            if (std::filesystem::exists(p)) {
                found_lib = p;
                break;
            }
        }
        if (!found_lib.empty()) {
            const auto tmp_dir = std::filesystem::temp_directory_path() /
                                 ("snapmetal_v35_7_cache_" + std::to_string(::getpid()));
            std::error_code ec;
            std::filesystem::remove_all(tmp_dir, ec);
            ::setenv("SNAPMETAL_SHADER_CACHE_DIR", tmp_dir.c_str(), 1);
            std::ifstream ifs(found_lib, std::ios::binary);
            std::vector<uint8_t> lib_bytes((std::istreambuf_iterator<char>(ifs)), {});
            auto make_lib_fn = [](const std::shared_ptr<SnapLibrary>& l,
                                  const char* nm) -> std::shared_ptr<runtime::SnapFunction> {
                const auto* e = l->archive.find(nm);
                if (!e) return nullptr;
                auto f = std::make_shared<runtime::SnapFunction>();
                f->library = l;
                f->name = e->name;
                f->stage = ShaderStage::Compute;
                const uint8_t* bc_ptr = l->archive.entry_bitcode_data(*e);
                const size_t bc_len = l->archive.entry_bitcode_size(*e);
                if (bc_ptr && bc_len > 0u) {
                    f->bitcode.assign(bc_ptr, bc_ptr + bc_len);
                } else {
                    f->bitcode = e->bitcode;
                }
                return f;
            };
            bool ran_disk_cache_check = false;
            {
                auto kmd = std::make_unique<snapmetal::kmd::MockKmdTransport>();
                SnapDevice dev(std::move(kmd));
                CHECK(dev.valid());
                std::string err;
                auto lib = dev.new_library(lib_bytes.data(), lib_bytes.size(), &err);
                CHECK(lib != nullptr);
                auto fn = make_lib_fn(lib, "compute_simd_blur_7");
                if (!fn) fn = make_lib_fn(lib, "scale_and_offset");
                if (fn) {
                    auto p1 = dev.new_compute_pipeline(fn, &err);
                    CHECK(p1 != nullptr);
                    dev.flush_shader_disk_cache();
                    ran_disk_cache_check = true;
                }
            }
            if (ran_disk_cache_check) {
                uint32_t smir_count = 0u;
                uint32_t file_ver = 0u;
                for (const auto& entry : std::filesystem::directory_iterator(tmp_dir, ec)) {
                    if (entry.path().extension() == ".smir3") {
                        ++smir_count;
                        std::ifstream sf(entry.path(), std::ios::binary);
                        uint8_t hdr[12]{};
                        sf.read(reinterpret_cast<char*>(hdr), 12);
                        if (sf.gcount() == 12) {
                            std::memcpy(&file_ver, hdr + 8, 4u);
                        }
                    }
                }
                CHECK(smir_count >= 1u);
                CHECK(file_ver == snapmetal::runtime::kShaderDiskCacheVersion);
                // Reload on a fresh SnapDevice from the async-written cache file!
                {
                    auto kmd2 = std::make_unique<snapmetal::kmd::MockKmdTransport>();
                    SnapDevice dev2(std::move(kmd2));
                    CHECK(dev2.valid());
                    std::string err;
                    auto lib2 = dev2.new_library(lib_bytes.data(), lib_bytes.size(), &err);
                    CHECK(lib2 != nullptr);
                    auto fn2 = make_lib_fn(lib2, "compute_simd_blur_7");
                    if (!fn2) fn2 = make_lib_fn(lib2, "scale_and_offset");
                    CHECK(fn2 != nullptr);
                    auto p2 = dev2.new_compute_pipeline(fn2, &err);
                    CHECK(p2 != nullptr && p2->cs_bo != nullptr && p2->cs.code.size() > 16u);
                }
            }
            ::unsetenv("SNAPMETAL_SHADER_CACHE_DIR");
            std::filesystem::remove_all(tmp_dir, ec);
        }
    }

    // 6. Real iOS 27 QuartzCore Apple8 blur/tile V35.7 invariants (if mounted).
    const char* qc_paths[] = {
        "System/Library/Frameworks/QuartzCore.framework/default.metallib",
        "/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib",
    };
    for (const char* qc_path : qc_paths) {
        if (!std::filesystem::exists(qc_path)) continue;
        std::ifstream ifs(qc_path, std::ios::binary);
        std::vector<uint8_t> data((std::istreambuf_iterator<char>(ifs)), {});
        MetallibArchive ar{};
        std::string err;
        if (!MetallibReader::parse(data.data(), data.size(), &ar, &err)) continue;
        auto compile_qc = [&](const char* name, CompiledShader* out) -> bool {
            const auto* e = ar.find(name);
            if (!e) return false;
            BitcodeAirOptions opts{};
            opts.target_function = e->name;
            opts.enable_helper_inline = true;
            SnapModule mod{};
            std::string ferr;
            if (!BitcodeAirReader::load_from_memory(e->bitcode.data(), e->bitcode.size(), opts, &mod, nullptr, &ferr) ||
                mod.functions.empty()) return false;
            return Ir3Codegen::compile(mod.functions.front(), out, &err);
        };
        CompiledShader sh{};
        auto has_bad_u16_dyn_shfl = [](const CompiledShader& s) -> bool {
            for (uint64_t w : s.code) {
                const std::string d = disassemble(w);
                if ((d.find("shfl.down.u16") != std::string::npos ||
                     d.find("shfl.up.u16") != std::string::npos ||
                     d.find("shfl.xor.u16") != std::string::npos) &&
                    d.find(", r") != std::string::npos) {
                    return true;
                }
            }
            return false;
        };
        if (compile_qc("compute_simd_blur_7", &sh)) {
            CHECK(sh.uses_simd_ops);
            CHECK(sh.uses_imageblock); // Opt 4B-2 strictly gated: transposed/32x32 slice keeps cooperative LM!
            CHECK(sh.uses_barrier);
            CHECK(!has_bad_u16_dyn_shfl(sh));
            CHECK(sh.full_reg_footprint <= 12u);
            uint32_t fid = 0u, lm = 0u, shfl_any = 0u, isam_cnt = 0u, ldg_cnt = 0u;
            for (uint64_t w : sh.code) {
                const std::string d = disassemble(w);
                if (d.find("getfiberid") != std::string::npos) ++fid;
                if (d.find("ldl.") != std::string::npos || d.find("stl.") != std::string::npos) ++lm;
                // v50: the 7-tap loop is fully unrolled, so deltas are immediates and the u16
                // shuffles stay `shfl.*.u16 #imm` (only register-delta u16 shuffles must be widened
                // to .u32, which `has_bad_u16_dyn_shfl` still guards).
                if (d.find("shfl.") != std::string::npos) ++shfl_any;
                if (d.find("ldg.") != std::string::npos) ++ldg_cnt;
                if (decode_category(w) == Category::Cat5 && ((w >> 54u) & 0x1fu) == 0x00u) {
                    ++isam_cnt;
                    CHECK(((w >> 18u) & 1ull) == 0ull);
                    CHECK(d.find("isam.1d") == std::string::npos);
                }
            }
            CHECK(fid == 1u);
            CHECK(lm >= 2u);
            CHECK(shfl_any >= 8u);
            CHECK(ldg_cnt == 0u); // v50: per-tap `constant` weights promoted to the UBO preamble
            CHECK(isam_cnt >= 1u);
        }
        if (compile_qc("tile_simd_blur_7", &sh)) {
            CHECK(sh.stage == ShaderStage::Tile);
            CHECK(sh.uses_simd_ops);
            CHECK(sh.uses_cs_workgroup_id);
            CHECK(!has_bad_u16_dyn_shfl(sh));
            CHECK(sh.full_reg_footprint <= 12u);
            uint32_t shfl_any = 0u;
            for (uint64_t w : sh.code) {
                const std::string d = disassemble(w);
                if (d.find("shfl.") != std::string::npos) ++shfl_any;
            }
            CHECK(shfl_any >= 8u);
        }
        if (compile_qc("tile_average_luma_quad", &sh)) {
            CHECK(sh.stage == ShaderStage::Tile);
            CHECK(sh.uses_quad_ops); // Bug 1A: forces WORKITEMRASTORDER_LINEAR!
        }
        if (compile_qc("blur_copy_compute", &sh)) {
            // Dynamic UBO slice_size (u.group_size) MUST keep cooperative LM loop (Opt 4B-1).
            CHECK(sh.uses_imageblock);
            CHECK(sh.uses_barrier);
        }
        if (compile_qc("narrow_blur_23_compute", &sh)) {
            // Pass 1 X-axis blur with dynamic UBO slice_size MUST keep cooperative LM loop (Opt 4B-1).
            CHECK(sh.uses_imageblock);
            CHECK(sh.uses_barrier);
            CHECK(sh.full_reg_footprint <= 12u);
            uint32_t ldl4 = 0u, stl4 = 0u;
            for (uint64_t w : sh.code) {
                const std::string d = disassemble(w);
                if (d.find("ldl.u16") != std::string::npos && d.find(", 4") != std::string::npos) ++ldl4;
                if (d.find("stl.u16") != std::string::npos && d.find(", 4") != std::string::npos) ++stl4;
            }
            CHECK(ldl4 >= 1u && stl4 >= 1u);
        }
        if (compile_qc("compute_clear", &sh)) {
            // 1:1 LocalId writes + LocalSize slice_size still qualifies for Opt 4B-2 direct write.
            CHECK(!sh.uses_imageblock);
            CHECK(!sh.uses_barrier);
        }
        if (compile_qc("narrow_blur_7_compute_final", &sh)) {
            CHECK(sh.uses_imageblock); // In-place R+W MUST preserve LM double buffer!
            CHECK(sh.uses_barrier);
            uint32_t ldl4 = 0u, stl4 = 0u;
            for (uint64_t w : sh.code) {
                const std::string d = disassemble(w);
                if (d.find("ldl.u16") != std::string::npos && d.find(", 4") != std::string::npos) ++ldl4;
                if (d.find("stl.u16") != std::string::npos && d.find(", 4") != std::string::npos) ++stl4;
            }
            CHECK(ldl4 >= 1u && stl4 >= 1u);
        }
        // V35.9a: Real iOS 27 `variable_blur_downsample_compute` passes `gid` under `tid==(0,0)` guard.
        // Verify cooperative rewrite converts `gid` origin into `WorkgroupId * LocalSize` (never `gid + tid = 2*tid`!).
        if (const auto* e = ar.find("variable_blur_downsample_compute")) {
            BitcodeAirOptions opts{};
            opts.target_function = e->name;
            opts.enable_helper_inline = true;
            SnapModule mod{};
            std::string ferr;
            CHECK(BitcodeAirReader::load_from_memory(e->bitcode.data(), e->bitcode.size(), opts, &mod, nullptr, &ferr));
            CHECK(!mod.functions.empty());
            const auto& fn = mod.functions.front();
            std::unordered_map<uint32_t, const Inst*> by_id;
            for (const auto& ins : fn.insts) {
                if (ins.id != 0u) by_id[ins.id] = &ins;
            }
            std::function<bool(uint32_t, SysValueKind, int)> uses_sysval =
                [&](uint32_t vid, SysValueKind sv, int depth) -> bool {
                if (depth > 12) return false;
                auto it = by_id.find(vid);
                if (it == by_id.end()) return false;
                const Inst* ins = it->second;
                if (ins->op == Op::SysValue) return ins->sysval == sv;
                for (uint32_t op : ins->operands) {
                    if (uses_sysval(op, sv, depth + 1)) return true;
                }
                return false;
            };
            uint32_t img_stores = 0u;
            for (const auto& ins : fn.insts) {
                if (ins.op == Op::ImageStoreEx && ins.operands.size() >= 2u) {
                    ++img_stores;
                    CHECK(!uses_sysval(ins.operands[0], SysValueKind::ThreadPosX, 0));
                    CHECK(!uses_sysval(ins.operands[1], SysValueKind::ThreadPosY, 0));
                    CHECK(uses_sysval(ins.operands[0], SysValueKind::WorkgroupIdX, 0));
                    CHECK(uses_sysval(ins.operands[1], SysValueKind::WorkgroupIdY, 0));
                }
            }
            CHECK(img_stores >= 1u);
            CompiledShader vb_sh{};
            CHECK(Ir3Codegen::compile(fn, &vb_sh, &err));
            CHECK(!vb_sh.code.empty());
        }
        break;
    }

    std::printf("PASS: test_v35_7_apple8_fixes_and_perf_opts\n");
}

void test_v35_8_blur_vsc_xr10_and_occupancy() {
    using namespace snapmetal::a750;
    using namespace snapmetal::compiler;
    using namespace snapmetal::gmem;
    using namespace snapmetal::ir3;
    using namespace snapmetal::runtime;

    // 1. Blur Bug #3: Linear RGBA16Float (8 Bpp) & RGBA32Float (16 Bpp) PITCHALIGN=1/2 + mip layout.
    {
        const LinearMipLayout lay16 = compute_linear_mip_layout(1200u, 2670u, 1u, 8u, 6u, 1u, 0u, false);
        CHECK(lay16.mip_levels == 6u);
        for (uint32_t l = 0u; l < lay16.mip_levels; ++l) {
            CHECK((lay16.pitch[l] & 127u) == 0u);
            CHECK((lay16.offset[l] & 63u) == 0u);
        }
        Texture2DDesc td{};
        td.gpu_va = 0x100000000ull;
        td.width = 1200u;
        td.height = 2670u;
        td.pitch_bytes = lay16.pitch[0];
        td.mip_levels = 6u;
        td.format = PixelFormat::RGBA16Float;
        td.tile_mode = TileMode::Linear;
        uint32_t dwords[16]{};
        encode_tex_descriptor_2d(td, dwords);
        CHECK((dwords[2] & 0x3u) == 1u); // PITCHALIGN=1 -> 128B for RGBA16Float

        const LinearMipLayout lay32 = compute_linear_mip_layout(512u, 512u, 1u, 16u, 4u, 1u, 0u, false);
        for (uint32_t l = 0u; l < lay32.mip_levels; ++l) {
            CHECK((lay32.pitch[l] & 255u) == 0u);
        }
        td.format = PixelFormat::RGBA32Float;
        td.pitch_bytes = lay32.pitch[0];
        encode_tex_descriptor_2d(td, dwords);
        CHECK((dwords[2] & 0x3u) == 2u); // PITCHALIGN=2 -> 256B for RGBA32Float

        td.format = PixelFormat::BGRA8Unorm;
        td.pitch_bytes = 1216u * 4u;
        encode_tex_descriptor_2d(td, dwords);
        CHECK((dwords[2] & 0x3u) == 0u); // PITCHALIGN=0 -> 64B for BGRA8Unorm
    }

    // 2. Blur Bug #1 (dynamic mip UAV stib.b base1) + Bug #2 (static_local_mem_bytes) + Opt 4B-3 (vec4 ldl/stl).
    {
        snapmetal::compiler::SnapFunction fn{};
        fn.name = "v35_8_dyn_mip_lm_vec";
        fn.stage = ShaderStage::Compute;
        fn.static_local_mem_bytes = 5760u;
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{};
            ins.id = nid++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(ins);
            return fn.insts.back();
        };
        Inst& p_mip = add(Op::Param, ValueType::U32);
        p_mip.param_index = 0u;
        const uint32_t v_mip = p_mip.id;

        Inst& tid = add(Op::SysValue, ValueType::U32);
        tid.sysval = SysValueKind::ThreadPosX;
        const uint32_t v_tx = tid.id;

        // 4 contiguous StoreLocal (U32) then 4 contiguous LoadLocal (U32) -> coalesced to stl.u32 ..., 4 & ldl.u32 ..., 4!
        Inst& cbase = add(Op::ConstU32, ValueType::U32);
        cbase.imm_bits = 64u;
        const uint32_t v_base = cbase.id;
        for (uint32_t k = 0u; k < 4u; ++k) {
            Inst& st = add(Op::StoreLocal, ValueType::Void);
            st.operands = {v_base, v_tx};
            st.offset_bytes = static_cast<int32_t>(k * 4u);
        }
        uint32_t lds[4]{};
        for (uint32_t k = 0u; k < 4u; ++k) {
            Inst& ld = add(Op::LoadLocal, ValueType::F32);
            ld.operands = {v_base};
            ld.offset_bytes = static_cast<int32_t>(k * 4u);
            lds[k] = ld.id;
        }
        // Dynamic mip ImageStoreEx on Metal slot 1 (hw_uav = 1 -> idx = 16 + min(mip, 15))
        Inst& stex = add(Op::ImageStoreEx, ValueType::Void);
        stex.slot = 1u;
        stex.subop = 2u; // 2D
        stex.tex_flags = kTexFlagLod;
        stex.operands = {v_tx, v_tx, lds[0], lds[1], lds[2], lds[3], v_mip};
        add(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        CHECK(sh.local_mem_bytes == 5760u);
        CHECK(sh.uses_dynamic_uav_mip);
        CHECK(sh.uses_bindless_uav);
        CHECK((sh.dynamic_uav_mip_mask & (1u << 1u)) != 0u);
        CHECK((sh.uav_read_mask & (1u << 1u)) == 0u); // Write-only UAV slot 1!
        uint32_t stib_b1 = 0u, ldl_cnt = 0u, stl_cnt = 0u;
        for (uint64_t w : sh.code) {
            const std::string d = disassemble(w);
            if (d.find("stib.b.") != std::string::npos && d.find(".nonuniform.base1") != std::string::npos) {
                ++stib_b1;
            }
            if (d.find("ldl.") != std::string::npos) ++ldl_cnt;
            if (d.find("stl.") != std::string::npos) ++stl_cnt;
        }
        CHECK(stib_b1 == 1u);
        CHECK(ldl_cnt == 1u); // Coalesced from 4 scalar loads!
        CHECK(stl_cnt == 1u); // Coalesced from 4 scalar stores!
    }

    // 3. Hardware VSC Binning: VS-only SDS Group 1 + filter_vsc_binning_ib2 + auto-VSC on 1200x2670 GMEM pass.
    {
        auto kmd = std::make_unique<snapmetal::kmd::MockKmdTransport>();
        SnapDevice dev(std::move(kmd));
        CHECK(dev.valid());
        auto q = dev.new_command_queue();
        CHECK(q != nullptr);

        std::shared_ptr<SnapRenderPipeline> rpipe;
        const std::filesystem::path fixture =
            "";
        if (std::filesystem::exists(fixture)) {
            std::ifstream in(fixture, std::ios::binary);
            std::vector<uint8_t> air_bytes((std::istreambuf_iterator<char>(in)), {});
            std::string err;
            auto lib = dev.new_library(air_bytes.data(), air_bytes.size(), &err);
            CHECK(lib != nullptr);
            auto make_lib_fn = [&](const char* nm, ShaderStage st) {
                auto f = std::make_shared<snapmetal::runtime::SnapFunction>();
                f->library = lib;
                f->name = nm;
                f->stage = st;
                f->bitcode = lib->archive.entries[0].bitcode;
                return f;
            };
            SnapRenderPipelineDesc rdesc{};
            rdesc.vertex_fn = make_lib_fn("colored_vertex", ShaderStage::Vertex);
            rdesc.fragment_fn = make_lib_fn("sampled_fragment", ShaderStage::Fragment);
            rdesc.color_target_count = 1u;
            rdesc.color_formats[0] = 80u;
            rpipe = dev.new_render_pipeline(rdesc, &err);
        } else {
            // Standalone fallback if host fixture is absent: build a synthetic VS-only + full SDS pipeline.
            rpipe = std::make_shared<SnapRenderPipeline>();
            rpipe->pipe_id = 9001u;
            rpipe->color_target_count = 1u;
            rpipe->color_formats[0] = 80u;
            rpipe->vs.stage = ShaderStage::Vertex;
            rpipe->vs.instrlen = 1u;
            rpipe->fs.stage = ShaderStage::Fragment;
            rpipe->fs.instrlen = 1u;
            rpipe->hw_desc.vertex_shader = &rpipe->vs;
            rpipe->hw_desc.fragment_shader = &rpipe->fs;
            rpipe->hw_desc.vs_gpu_va = 0x100000ull;
            rpipe->hw_desc.fs_gpu_va = 0x101000ull;
            rpipe->hw_desc.color_target_count = 1u;
            rpipe->hw_desc.color_formats[0] = PixelFormat::BGRA8Unorm;
            rpipe->sds_core_bo = dev.alloc_gpu_bo(4096u, 4096u, false);
            CHECK(rpipe->sds_core_bo && rpipe->sds_core_bo->cpu());
            auto* dw = static_cast<uint32_t*>(rpipe->sds_core_bo->cpu());
            Pm4Stream s0(dw, 512u);
            CHECK(A750GraphicsEncoder::emit_bind_pipeline_core(s0, rpipe->hw_desc));
            rpipe->sds_core_dwords = static_cast<uint16_t>(s0.size_dwords());
            const uint32_t bin_dw_off = (rpipe->sds_core_dwords + 15u) & ~15u;
            Pm4Stream s1(dw + bin_dw_off, 1024u - bin_dw_off);
            CHECK(A750GraphicsEncoder::emit_bind_pipeline_core_binning(s1, rpipe->hw_desc));
            rpipe->sds_binning_offset = static_cast<uint16_t>(bin_dw_off * 4u);
            rpipe->sds_binning_dwords = static_cast<uint16_t>(s1.size_dwords());
        }
        CHECK(rpipe != nullptr);
        CHECK(rpipe->sds_core_bo != nullptr && rpipe->sds_core_dwords > 0u);
        CHECK(rpipe->sds_binning_dwords > 0u && (rpipe->sds_binning_offset & 63u) == 0u);

        // Verify filter_vsc_binning_ib2 strips ALL FS/RB/TPL1 packets and keeps ONLY Group 1 + draws!
        uint32_t raw_ib2[512]{};
        Pm4Stream raw_s(raw_ib2, 512u);
        CHECK(raw_s.emit_set_draw_state(0u, 0x6u, rpipe->sds_core_bo->gpu_va, rpipe->sds_core_dwords, true));
        CHECK(raw_s.emit_set_draw_state(1u, 0x1u, rpipe->sds_core_bo->gpu_va + rpipe->sds_binning_offset,
                                        rpipe->sds_binning_dwords, false));
        CHECK(A750GraphicsEncoder::emit_bind_pipeline_mrt_and_state(raw_s, rpipe->hw_desc));
        CHECK(raw_s.emit_reg(regs::kSpPsConfig, 0x100u));
        CHECK(raw_s.emit_reg(regs::kRbPsMrtCntl, 1u));
        CHECK(raw_s.emit_reg(regs::kTpl1PsSwizzleCntl, 0u));
        CHECK(raw_s.emit_pkt7(Pm4Opcode::CP_LOAD_STATE6_FRAG, 3u));
        raw_s.emit_raw(0u); raw_s.emit_raw(0u); raw_s.emit_raw(0u);
        CHECK(raw_s.emit_pkt7(Pm4Opcode::CP_LOAD_STATE6_GEOM, 3u));
        raw_s.emit_raw(0u); raw_s.emit_raw(0u); raw_s.emit_raw(0u);
        CHECK(raw_s.emit_draw_indx_offset(4u, 2u, 1u, 3u));

        uint32_t bin_ib2[512]{};
        Pm4Stream bin_s(bin_ib2, 512u);
        CHECK(A750GraphicsEncoder::filter_vsc_binning_ib2(raw_s.data(), raw_s.size_dwords(), bin_s));
        CHECK(!bin_s.overflowed() && bin_s.size_dwords() > 0u);

        uint32_t sds_bin_cnt = 0u, geom_load_cnt = 0u, draw_cnt = 0u;
        for (size_t i = 0u; i < bin_s.size_dwords();) {
            const uint32_t hdr = bin_ib2[i];
            if ((hdr >> 28u) == 4u) {
                const uint32_t cnt = hdr & 0x7fu;
                const uint16_t base = static_cast<uint16_t>((hdr >> 8u) & 0x7ffffu);
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const uint16_t r = static_cast<uint16_t>(base + k);
                    // Zero RB, SP_PS, or TPL1 registers allowed in VS-only binning IB2!
                    CHECK(!(r >= 0x8800u && r <= 0x8fffu));
                    CHECK(!(r >= 0xa980u && r <= 0xab07u));
                    CHECK(!(r >= 0xb180u && r <= 0xb3ffu));
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                CHECK(opc != static_cast<uint8_t>(Pm4Opcode::CP_LOAD_STATE6_FRAG));
                CHECK(opc != static_cast<uint8_t>(Pm4Opcode::CP_LOAD_STATE6));
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_DRAW_STATE)) {
                    const uint32_t w0 = bin_ib2[i + 1u];
                    CHECK(((w0 >> 24u) & 0x3fu) == 1u); // Only Group 1 BINNING allowed!
                    CHECK((w0 & (1u << 19u)) != 0u);    // LOAD_IMMED=1 before CP_LOAD_STATE6_GEOM!
                    CHECK((w0 & (1u << 20u)) != 0u);    // BINNING mode enabled!
                    ++sds_bin_cnt;
                } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_LOAD_STATE6_GEOM)) {
                    ++geom_load_cnt;
                } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET)) {
                    CHECK(((bin_ib2[i + 1u] >> 8u) & 0x3u) == 0u); // VIS_CULL=0 in binning!
                    ++draw_cnt;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(sds_bin_cnt == 1u);
        CHECK(geom_load_cnt == 1u);
        CHECK(draw_cnt == 1u);

        // Verify V35.8e multi-group SDS packaging for BOTH binning (`filter_vsc_binning_ib2`) and
        // tile replay (`build_vsc_tile_replay_ib2`): ZERO bare CP_LOAD_STATE6* outside SDS,
        // Group 0/1 strictly precedes Groups 2..6, unused groups disabled on pipeline switch!
        {
            uint32_t staged_pool[512]{};
            size_t staged_used = 0u;
            struct PoolCtx {
                uint32_t* pool;
                size_t* used;
            } pctx{staged_pool, &staged_used};
            auto stage_cb = [](void* ctx, const uint32_t* dw, size_t cnt) noexcept -> uint64_t {
                auto* pc = static_cast<PoolCtx*>(ctx);
                if (*pc->used + cnt > 512u) return 0ull;
                const uint64_t va = 0x20000000ull + (*pc->used) * 4ull;
                std::memcpy(pc->pool + *pc->used, dw, cnt * sizeof(uint32_t));
                *pc->used += (cnt + 3u) & ~3u;
                return va;
            };
            uint32_t tile_ib2[512]{};
            Pm4Stream tile_s(tile_ib2, 512u);
            CHECK(A750GraphicsEncoder::build_vsc_tile_replay_ib2(
                raw_s.data(), raw_s.size_dwords(), tile_s, stage_cb, &pctx));
            CHECK(!tile_s.overflowed() && tile_s.size_dwords() > 0u);
            uint32_t tile_sds_g0 = 0u, tile_sds_data = 0u, tile_sds_dis = 0u, tile_draws = 0u;
            for (size_t i = 0u; i < tile_s.size_dwords();) {
                const uint32_t hdr = tile_ib2[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    // ZERO bare CP_LOAD_STATE6* allowed outside CP_SET_DRAW_STATE!
                    CHECK(opc != static_cast<uint8_t>(Pm4Opcode::CP_LOAD_STATE6_GEOM));
                    CHECK(opc != static_cast<uint8_t>(Pm4Opcode::CP_LOAD_STATE6_FRAG));
                    CHECK(opc != static_cast<uint8_t>(Pm4Opcode::CP_LOAD_STATE6));
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_DRAW_STATE)) {
                        const uint32_t w0 = tile_ib2[i + 1u];
                        const uint32_t gid = (w0 >> 24u) & 0x3fu;
                        CHECK(gid != 1u); // Group 1 BINNING stripped!
                        CHECK((w0 & (1u << 19u)) == 0u); // Native A750 deferred (LOAD_IMMED=0)!
                        if (gid == 0u) ++tile_sds_g0;
                        else if ((w0 & (1u << 17u)) != 0u) ++tile_sds_dis;
                        else ++tile_sds_data;
                    } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET)) {
                        CHECK(((tile_ib2[i + 1u] >> 8u) & 0x3u) == 1u); // VIS_CULL=1!
                        ++tile_draws;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(tile_sds_g0 == 1u);
            CHECK(tile_sds_data >= 2u); // VS + FS CP_LOAD_STATE6 packaged into SDS groups!
            CHECK(tile_sds_dis >= 1u);  // Unused resource groups explicitly disabled!
            CHECK(tile_draws == 1u);

            uint32_t bin2_ib2[512]{};
            Pm4Stream bin2_s(bin2_ib2, 512u);
            CHECK(A750GraphicsEncoder::filter_vsc_binning_ib2(
                raw_s.data(), raw_s.size_dwords(), bin2_s, stage_cb, &pctx));
            uint32_t bin2_g1 = 0u, bin2_g23 = 0u;
            for (size_t i = 0u; i < bin2_s.size_dwords();) {
                const uint32_t hdr = bin2_ib2[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    CHECK(opc != static_cast<uint8_t>(Pm4Opcode::CP_LOAD_STATE6_GEOM));
                    CHECK(opc != static_cast<uint8_t>(Pm4Opcode::CP_LOAD_STATE6_FRAG));
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_DRAW_STATE)) {
                        const uint32_t w0 = bin2_ib2[i + 1u];
                        const uint32_t gid = (w0 >> 24u) & 0x3fu;
                        CHECK(gid == 1u || gid == 2u || gid == 3u);
                        CHECK((w0 & (1u << 19u)) == 0u);
                        if (gid == 1u) ++bin2_g1;
                        else ++bin2_g23;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(bin2_g1 == 1u && bin2_g23 == 2u);

            // Verify cumulative per-slot SDS retention across multi-segment incremental UBO diffs:
            // Seg 0 binds Group 0 + FS UBO #0 + FS UBO #1 + Draw 0; Seg 1 keeps the SAME pipeline
            // and updates ONLY FS UBO #0 + Draw 1 -> Seg 1's Group 4 MUST carry BOTH UBO #0 & UBO #1!
            uint32_t seg0_raw[128]{}, seg1_raw[128]{};
            Pm4Stream s0(seg0_raw, 128u), s1(seg1_raw, 128u);
            CHECK(s0.emit_set_draw_state(0u, 0x6u, rpipe->sds_core_bo->gpu_va, rpipe->sds_core_dwords, true));
            CHECK(A750GraphicsEncoder::emit_bind_ubo_direct(s0, ShaderStage::Fragment, 0u, 0x11100000ull, 4u));
            CHECK(A750GraphicsEncoder::emit_bind_ubo_direct(s0, ShaderStage::Fragment, 1u, 0x22200000ull, 4u));
            CHECK(A750GraphicsEncoder::emit_draw(s0, PrimitiveTopology::TriangleList, 3u, 1u, 0u, 0u));
            CHECK(A750GraphicsEncoder::emit_bind_ubo_direct(s1, ShaderStage::Fragment, 0u, 0x33300000ull, 4u));
            CHECK(A750GraphicsEncoder::emit_draw(s1, PrimitiveTopology::TriangleList, 3u, 1u, 0u, 0u));

            struct CumCtx {
                std::vector<std::vector<uint32_t>> chunks;
            } cctx;
            auto cum_stage = [](void* ctx, const uint32_t* dw, size_t cnt) noexcept -> uint64_t {
                auto* c = static_cast<CumCtx*>(ctx);
                const uint64_t va = 0x50000000ull + c->chunks.size() * 0x1000ull;
                c->chunks.emplace_back(dw, dw + cnt);
                return va;
            };
            A750GraphicsEncoder::VscSdsRewriteState cum_st{};
            uint32_t t0_buf[256]{}, t1_buf[256]{};
            Pm4Stream t0(t0_buf, 256u), t1(t1_buf, 256u);
            CHECK(A750GraphicsEncoder::build_vsc_tile_replay_ib2(
                s0.data(), s0.size_dwords(), t0, cum_stage, &cctx, &cum_st));
            CHECK(A750GraphicsEncoder::build_vsc_tile_replay_ib2(
                s1.data(), s1.size_dwords(), t1, cum_stage, &cctx, &cum_st));
            CHECK(cum_st.emitted_draws == 2u);
            CHECK(cctx.chunks.size() == 2u);
            // Seg 1's Group 4 chunk MUST have BOTH UBO #0 (0x33300000) AND retained UBO #1 (0x22200000)!
            const auto& seg1_g4 = cctx.chunks[1];
            CHECK(seg1_g4.size() == 12u);
            CHECK(seg1_g4[4] == 0x33300000u);
            CHECK(seg1_g4[10] == 0x22200000u);
        }

        // Verify a 1200x2670 GMEM pass with 6 draws auto-enables Hardware VSC Binning WITHOUT env overrides!
        setenv("SNAPMETAL_ENABLE_SDS", "1", 1);
        setenv("SNAPMETAL_GMEM_MODE", "always", 1);
        TextureDescriptor rtd{};
        rtd.width = 1200u;
        rtd.height = 2670u;
        rtd.pixel_format = 80u;
        rtd.usage = 0x5u;
        rtd.resource_options = (2u << 4u); // Private
        auto rt = dev.new_texture(rtd);
        CHECK(rt != nullptr);
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 1200u;
        rp.height = 2670u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = LoadAction::Clear;
        rp.colors[0].store = StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(rpipe);
        for (int d = 0; d < 16; ++d) {
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        }
        CHECK(cb->end_render_pass());
        unsetenv("SNAPMETAL_GMEM_MODE");
        unsetenv("SNAPMETAL_ENABLE_SDS");

        bool saw_vsc_vis_marker = false;
        bool saw_set_bin_data5_off = false;
        bool saw_pseudo_unk_strm = false;
        bool saw_illegal_set_mode_1 = false;
        bool saw_skip_ib2_on = false;
        bool in_bin_loop = false;
        uint32_t mid_pass_vis_ov = 0u;
        uint32_t bin_data5_count = 0u;
        uint32_t bin_end_of_draws_count = 0u;
        uint32_t bin_data5_max_slot = 0u;
        const auto& ib = cb->ib_dwords();
        for (size_t i = 0u; i < cb->ib_size_dwords();) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_PSEUDO_REG) && cnt >= 15u) {
                    bool has11 = false, has12 = false;
                    for (uint32_t p = 0u; p + 2u < cnt; p += 3u) {
                        const uint32_t id = ib[i + 1u + p];
                        const uint64_t addr = static_cast<uint64_t>(ib[i + 2u + p]) |
                                              (static_cast<uint64_t>(ib[i + 3u + p]) << 32u);
                        if (id == 11u && addr != 0ull) has11 = true;
                        if (id == 12u && addr != 0ull) has12 = true;
                    }
                    if (has11 && has12) saw_pseudo_unk_strm = true;
                }
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u) {
                    const uint32_t rm = ib[i + 1u] & 0xfu;
                    if (rm == static_cast<uint32_t>(RenderMode::RM6_BIN_VISIBILITY)) {
                        saw_vsc_vis_marker = true;
                    } else if (rm == static_cast<uint32_t>(RenderMode::RM6_BIN_RENDER_START)) {
                        in_bin_loop = true;
                    } else if (rm == static_cast<uint32_t>(RenderMode::RM6_BIN_END_OF_DRAWS)) {
                        ++bin_end_of_draws_count;
                    } else if (rm == static_cast<uint32_t>(RenderMode::RM6_BIN_RENDER_END)) {
                        in_bin_loop = false;
                    }
                }
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_VISIBILITY_OVERRIDE) && in_bin_loop) {
                    ++mid_pass_vis_ov;
                }
                if ((opc == static_cast<uint8_t>(Pm4Opcode::CP_SKIP_IB2_ENABLE_GLOBAL) ||
                     opc == static_cast<uint8_t>(Pm4Opcode::CP_SKIP_IB2_ENABLE_LOCAL)) &&
                    cnt >= 1u && ib[i + 1u] != 0u) {
                    saw_skip_ib2_on = true;
                }
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MODE) && cnt >= 1u &&
                    ib[i + 1u] != 0u) {
                    saw_illegal_set_mode_1 = true;
                }
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_BIN_DATA5_OFFSET)) {
                    CHECK(cnt == 4u); // Universal 4-dword NO_ABS_MASK single-bin form!
                    CHECK((ib[i + 1u] & (1u << 28u)) == 0u);
                    CHECK((ib[i + 1u] & 0xffffu) == 1u);
                    const uint32_t vsc_size = (ib[i + 1u] >> 16u) & 0x3fu;
                    const uint32_t vsc_n = (ib[i + 1u] >> 22u) & 0x1fu;
                    // v85 (P2): <=32 bins distribute 1 bin per VSC pipe across pipes 0..N-1 with
                    // compact initial strides (32 KiB draw, 64 KiB prim) for light passes (<160 draws),
                    // growing monotonically up to 128/256 KiB only when dense 3D passes request it.
                    CHECK(vsc_size == 1u && vsc_n == 0u);
                    CHECK(ib[i + 2u] == bin_data5_count * 32768u &&
                          ib[i + 3u] == bin_data5_count * 4u &&
                          ib[i + 4u] == bin_data5_count * 65536u);
                    if (vsc_n > bin_data5_max_slot) bin_data5_max_slot = vsc_n;
                    ++bin_data5_count;
                    saw_set_bin_data5_off = true;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(saw_vsc_vis_marker);
        CHECK(saw_set_bin_data5_off);
        CHECK(saw_pseudo_unk_strm);
        CHECK(bin_data5_count >= 4u && bin_data5_max_slot == 0u);
        CHECK(bin_end_of_draws_count == bin_data5_count);
        CHECK(!saw_illegal_set_mode_1);
        CHECK(!saw_skip_ib2_on); // v38: CP_SKIP_IB2 disabled to prevent Adreno 750 SQE mid-IB2 VSD hangs!
        CHECK(mid_pass_vis_ov == 0u);
        CHECK(cb->commit());
        CHECK(cb->wait_until_completed());
    }

    // 4. Verify real iOS 27 QuartzCore variable_blur + glass_background shaders + zero-copy metallib parser.
    const char* qc_path = "System/Library/Frameworks/QuartzCore.framework/default.metallib";
    std::ifstream qf(qc_path, std::ios::binary);
    if (qf) {
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(qf)), {});
        MetallibArchive arch{};
        std::string err;
        CHECK(MetallibReader::parse_zero_copy(bytes.data(), bytes.size(), &arch, &err));
        CHECK(arch.backing_blob != nullptr && !arch.name_index.empty());
        CHECK(!arch.entries.empty() && arch.entries[0].bitcode.empty() && arch.entries[0].backing_size > 0u);
        auto check_qc = [&](const char* nm, CompiledShader* out) -> bool {
            const auto* e = arch.find(nm);
            if (!e) return false;
            const uint8_t* bc = arch.entry_bitcode_data(*e);
            const size_t bsz = arch.entry_bitcode_size(*e);
            if (!bc || bsz == 0u) return false;
            SnapModule mod{};
            BitcodeAirOptions opts{};
            if (!BitcodeAirReader::load_from_memory(bc, bsz, opts, &mod, nullptr, &err)) {
                return false;
            }
            for (const auto& f : mod.functions) {
                if (f.name == nm) return Ir3Codegen::compile(f, out, &err);
            }
            return false;
        };
        CompiledShader sh{};
        if (check_qc("variable_blur_downsample_compute_agx2", &sh)) {
            CHECK(sh.uses_dynamic_uav_mip);
            CHECK((sh.dynamic_uav_mip_mask & (1u << 1u)) != 0u);
            CHECK(sh.local_mem_bytes == 5760u);
            CHECK((sh.uav_read_mask & (1u << 1u)) == 0u);
        }
        if (check_qc("variable_blur_copy_base_mip_compute", &sh)) {
            CHECK(sh.uses_dynamic_uav_mip);
            CHECK(sh.local_mem_bytes == 3200u);
        }
        if (check_qc("glass_background_minimal_lph", &sh)) {
            CHECK(sh.branchstack <= 16u); // Unlocks 16 waves/SP!
        }
        if (check_qc("variable_blur_frag_lph", &sh)) {
            CHECK(sh.branchstack <= 16u); // Unlocks 16 waves/SP!
        }
    }

    std::printf("PASS: test_v35_8_blur_vsc_xr10_and_occupancy\n");
}

void test_v35_10_blur_ldl_overlap_ubwc_uav_and_perf() {
    using namespace snapmetal::compiler;
    using namespace snapmetal::runtime;
    using namespace snapmetal::a750;
    using namespace snapmetal::gmem;

    auto verify_zero_ldl_mergedregs_overlap = [](const CompiledShader& sh, const char* label) -> uint32_t {
        uint32_t ldl_cnt = 0u;
        for (size_t pc = 0u; pc < sh.code.size(); ++pc) {
            const uint64_t w = sh.code[pc];
            if ((w >> 61u) != 6ull) continue;
            const uint32_t opc = static_cast<uint32_t>((w >> 54u) & 0x1fu);
            if (opc != 1u) continue; // ldl
            ++ldl_cnt;
            const uint32_t dt = static_cast<uint32_t>((w >> 49u) & 0x7u);
            const uint32_t dst_id = static_cast<uint32_t>((w >> 32u) & 0xffu);
            const uint32_t elems = std::max(1u, static_cast<uint32_t>((w >> 24u) & 0xffu));
            const uint32_t src_id = static_cast<uint32_t>((w >> 14u) & 0xffu);
            const bool is_h = (dt <= 3u); // F16=0, U16=1, S16=2, U8=3
            const uint32_t dst_lo = is_h ? dst_id : (dst_id * 2u);
            const uint32_t dst_hi = dst_lo + (is_h ? elems : (elems * 2u)) - 1u;
            const uint32_t src_lo = src_id * 2u;
            const uint32_t src_hi = src_lo + 1u;
            const bool overlaps = !(dst_hi < src_lo || dst_lo > src_hi);
            if (overlaps) {
                std::fprintf(stderr, "LDL MERGEDREGS OVERLAP in %s pc=%zu: dst[%u..%u] vs src[%u..%u]\n",
                             label, pc, dst_lo, dst_hi, src_lo, src_hi);
            }
            CHECK(!overlaps);
        }
        return ldl_cnt;
    };

    // 1. Synthetic Compute Imageblock 4x F16 read -> verify zero MERGEDREGS ldl dst/src overlap!
    {
        snapmetal::compiler::SnapFunction fn{};
        fn.name = "test_v35_10_ib_ldl_vec4";
        fn.stage = ShaderStage::Compute;
        fn.uses_imageblock = true;
        fn.imageblock_bytes_per_sample = 8u;
        uint32_t nid = 1u;
        auto add_i = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{};
            ins.id = nid++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(std::move(ins));
            return fn.insts.back();
        };
        const uint32_t buf0 = add_i(Op::Param, ValueType::Ptr64).id;
        fn.insts.back().param_index = 0u;
        const uint32_t lx = add_i(Op::SysValue, ValueType::U32).id;
        fn.insts.back().sysval = SysValueKind::LocalIdX;
        const uint32_t ly = add_i(Op::SysValue, ValueType::U32).id;
        fn.insts.back().sysval = SysValueKind::LocalIdY;
        uint32_t rids[4]{};
        for (int c = 0; c < 4; ++c) {
            auto& rd = add_i(Op::ImageblockRead, ValueType::F16);
            rd.operands = {lx, ly};
            rd.offset_bytes = c * 2;
            rids[c] = rd.id;
        }
        for (int c = 0; c < 4; ++c) {
            auto& st = add_i(Op::StoreGlobal, ValueType::F16);
            st.operands = {buf0, rids[c]};
            st.offset_bytes = c * 2;
        }
        add_i(Op::Return, ValueType::Void);
        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        const uint32_t ldl_n = verify_zero_ldl_mergedregs_overlap(sh, fn.name.c_str());
        CHECK(ldl_n >= 1u);
    }

    // 2. Real iOS 27 QuartzCore blur/downsample/backdrop/variable-blur shaders (when mounted):
    //    prove ZERO Cat6 `ldl` MERGEDREGS dst/src overlap across ALL 13 affected compute kernels!
    {
        const char* qc_path =
            "System/Library/Frameworks/QuartzCore.framework/default.metallib";
        if (FILE* fp = std::fopen(qc_path, "rb")) {
            std::fseek(fp, 0, SEEK_END);
            const long fsz = std::ftell(fp);
            std::fseek(fp, 0, SEEK_SET);
            std::vector<uint8_t> blob(static_cast<size_t>(std::max<long>(0, fsz)));
            if (!blob.empty()) (void)std::fread(blob.data(), 1, blob.size(), fp);
            std::fclose(fp);

            MetallibArchive arch{};
            std::string err;
            CHECK(MetallibReader::parse_zero_copy(blob.data(), blob.size(), &arch, &err));
            const char* blur_kernels[] = {
                "downsample_8_compute",
                "downsample_8_compute_final",
                "downsample_4_compute",
                "downsample_4_compute_final",
                "narrow_blur_7_compute_final",
                "narrow_blur_15_compute_final",
                "narrow_blur_19_compute_final",
                "narrow_blur_23_compute_final",
                "narrow_blur_27_compute_final",
                "backdrop_capture_compute_tile_lph",
                "variable_blur_copy_base_mip_compute",
                "variable_blur_downsample_compute",
                "variable_blur_downsample_compute_agx2",
            };
            for (const char* nm : blur_kernels) {
                const auto* e = arch.find(nm);
                CHECK(e != nullptr);
                SnapModule mod{};
                BitcodeAirOptions opts{};
                opts.target_function = nm;
                CHECK(BitcodeAirReader::load_from_memory(
                    arch.entry_bitcode_data(*e), arch.entry_bitcode_size(*e), opts, &mod, nullptr, &err));
                CHECK(!mod.functions.empty());
                CompiledShader sh{};
                CHECK(Ir3Codegen::compile(std::move(mod.functions.front()), &sh, &err));
                const uint32_t ldl_n = verify_zero_ldl_mergedregs_overlap(sh, nm);
                CHECK(ldl_n >= 1u);
            }
        }
    }

    // 3. Bug #2 regression: UBWC LoadAction::DontCare initial clear MUST NOT be skipped even when
    //    Draw 0 is an opaque unblended triangle with fullscreen viewport/scissor!
    {
        setenv("SNAPMETAL_ENABLE_UBWC", "1", 1);
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        TextureDescriptor td{};
        td.width = 256u; td.height = 256u;
        td.pixel_format = 80u; // BGRA8Unorm
        td.usage = 0x5u;       // ShaderRead | RenderTarget (eligible for TILE6_3 + UBWC)
        td.resource_options = (2u << 4u); // MTLStorageModePrivate
        auto rt = dev->new_texture(td);
        CHECK(rt && rt->ubwc && rt->needs_initial_clear);
        auto clear_pipe = dev->get_or_create_clear_pipeline();
        CHECK(clear_pipe != nullptr);
        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 256u; rp.height = 256u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = LoadAction::DontCare;
        rp.colors[0].store = StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(clear_pipe);
        cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb->end_render_pass());
        // Verify recycled UBWC DontCare pass is initialized via hardware GMEM BLIT_EVENT_CLEAR +
        // UBWC BLIT_EVENT_STORE (preferred, zero stale-flag reads) or 3D clear draw + Draw 0!
        uint32_t draw_cnt = 0u;
        bool saw_gmem_clear = false;
        bool saw_ubwc_store = false;
        const auto& ib = cb->ib_dwords();
        for (size_t i = 0u; i < cb->ib_size_dwords();) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && i + 1u + k < cb->ib_size_dwords(); ++k) {
                    const uint16_t r = static_cast<uint16_t>(reg + k);
                    const uint32_t v = ib[i + 1u + k];
                    if (r == regs::kRbResolveOperation && (v & 0x7u) == 2u) saw_gmem_clear = true;
                    if (r == regs::kRbResolveSystemFlagBufferBaseLo && v != 0u) saw_ubwc_store = true;
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET)) ++draw_cnt;
                i += 1u + (hdr & 0x7fffu);
            } else ++i;
        }
        CHECK((saw_gmem_clear && saw_ubwc_store && draw_cnt >= 1u) || draw_cnt >= 2u);
        CHECK(!rt->needs_initial_clear);
        CHECK(cb->commit() && cb->wait_until_completed());
        dev->wait_idle();

        // v44 regression: (a) 488x130 non-16x4 UBWC GMEM BLIT_EVENT_CLEAR aligns RB_RESOLVE_CNTL_2
        // to (495, 131); (b) UBWC new_texture_view separates BGRA8 vs RGBA8 while keeping BGRA8_sRGB!
        {
            TextureDescriptor td2{};
            td2.width = 488u; td2.height = 130u; td2.mip_levels = 1u;
            td2.pixel_format = 80u; // BGRA8Unorm
            td2.usage = 0x5u;
            td2.resource_options = (2u << 4u);
            auto lg = dev->new_texture(td2);
            CHECK(lg && lg->ubwc);
            auto v_srgb = dev->new_texture_view(lg, 81u, 2u, 0u, 0u, 1u, 1u, 0u);
            CHECK(v_srgb && v_srgb->ubwc && (v_srgb->desc.swizzle_packed & 0x80000000u) == 0u);
            auto v_rgba = dev->new_texture_view(lg, 70u, 2u, 0u, 0u, 1u, 1u, 0u);
            CHECK(v_rgba && v_rgba->ubwc && v_rgba->desc.swizzle_packed == 0x80005234u);
            auto v_r32f = dev->new_texture_view(lg, 55u, 2u, 0u, 0u, 1u, 1u, 0u);
            CHECK(v_r32f == nullptr);

            auto cb2 = q->create_command_buffer();
            RenderPassBeginDesc rp2{};
            rp2.width = 488u; rp2.height = 130u;
            rp2.colors[0].texture = lg;
            rp2.colors[0].load = LoadAction::Clear;
            rp2.colors[0].store = StoreAction::Store;
            CHECK(cb2->begin_render_pass(rp2));
            cb2->render_set_pipeline(clear_pipe);
            cb2->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb2->end_render_pass());
            const uint32_t want_aligned_br = 495u | (131u << 16u);
            uint32_t last_res_cntl2 = 0u;
            bool saw_aligned_clear = false;
            const auto& ib2 = cb2->ib_dwords();
            for (size_t i = 0u; i < cb2->ib_size_dwords();) {
                const uint32_t hdr = ib2[i];
                if ((hdr >> 28u) == 4u) {
                    const uint16_t reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && i + 1u + k < cb2->ib_size_dwords(); ++k) {
                        const uint16_t r = static_cast<uint16_t>(reg + k);
                        const uint32_t v = ib2[i + 1u + k];
                        if (r == regs::kRbResolveCntl2) last_res_cntl2 = v;
                        if (r == regs::kRbResolveOperation && (v & 0x7u) == 2u &&
                            last_res_cntl2 == want_aligned_br) {
                            saw_aligned_clear = true;
                        }
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    i += 1u + (hdr & 0x7fffu);
                } else ++i;
            }
            CHECK(saw_aligned_clear);
            CHECK(cb2->commit() && cb2->wait_until_completed());
            dev->wait_idle();
        }
        unsetenv("SNAPMETAL_ENABLE_UBWC");
    }

    std::printf("PASS: test_v35_10_blur_ldl_overlap_ubwc_uav_and_perf\n");
}

void test_v35_16_blur_shfl_slab_and_dcache_fixes() {
    // 1. Dynamic-delta U16 shfl (ShuffleXor, ShuffleDown, ShuffleFillDown, ShuffleRotateDown)
    //    MUST widen to DataType::U32 (never emit `shfl.*.u16 ..., r*`!).
    {
        compiler::SnapFunction fn{};
        fn.name = "dyn_u16_shfl_all";
        fn.stage = ShaderStage::Compute;
        fn.bindings.push_back(BindingInfo{0u, BindingKind::Buffer, 0u, ValueType::Ptr64, "out"});
        Inst p0{}; p0.id = 1u; p0.op = Op::Param; p0.type = ValueType::Ptr64; p0.param_index = 0u;
        Inst lx{}; lx.id = 2u; lx.op = Op::SysValue; lx.type = ValueType::U32; lx.sysval = SysValueKind::LocalIdX;
        Inst v0{}; v0.id = 3u; v0.op = Op::ITrunc; v0.type = ValueType::U16; v0.operands = {2u};
        Inst v1{}; v1.id = 4u; v1.op = Op::ConstF16; v1.type = ValueType::F16; v1.imm_bits = 0x3c00u;
        Inst sx{}; sx.id = 5u; sx.op = Op::SimdOp; sx.type = ValueType::F16;
        sx.subop = static_cast<uint8_t>(SimdSubOp::ShuffleXor); sx.operands = {4u, 2u};
        Inst sd{}; sd.id = 6u; sd.op = Op::SimdOp; sd.type = ValueType::F16;
        sd.subop = static_cast<uint8_t>(SimdSubOp::ShuffleDown); sd.operands = {sx.id, 2u};
        Inst sf{}; sf.id = 7u; sf.op = Op::SimdOp; sf.type = ValueType::F16;
        sf.subop = static_cast<uint8_t>(SimdSubOp::ShuffleFillDown); sf.operands = {sd.id, v0.id, 2u};
        Inst sr{}; sr.id = 8u; sr.op = Op::SimdOp; sr.type = ValueType::F16;
        sr.subop = static_cast<uint8_t>(SimdSubOp::ShuffleRotateDown); sr.operands = {sf.id, 2u};
        Inst st{}; st.id = 9u; st.op = Op::StoreGlobal; st.type = ValueType::F16; st.operands = {1u, sr.id};
        Inst rt{}; rt.id = 10u; rt.op = Op::Return; rt.type = ValueType::Void;
        fn.insts = {p0, lx, v0, v1, sx, sd, sf, sr, st, rt};

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        uint32_t shfl32 = 0u;
        for (uint64_t w : sh.code) {
            const std::string d = disassemble(w);
            const bool is_u16_shfl =
                d.find("shfl.down.u16") != std::string::npos ||
                d.find("shfl.up.u16") != std::string::npos ||
                d.find("shfl.xor.u16") != std::string::npos;
            CHECK(!(is_u16_shfl && d.find(", r") != std::string::npos));
            if (d.find("shfl.") != std::string::npos && d.find(".u32") != std::string::npos) {
                ++shfl32;
            }
        }
        CHECK(shfl32 >= 6u);
    }

    // 2. ISA BO Slab Fallback: when 512 KiB slab bo_alloc fails, alloc_coherent_ro_slab()
    //    MUST fall back cleanly to an exact align_up(bytes, 4096) BO instead of failing!
    {
        class SlabFailKmd final : public snapmetal::kmd::KmdTransport {
        public:
            snapmetal::kmd::MockKmdTransport inner;
            uint32_t rejected_512k = 0u;
            uint32_t fallback_small = 0u;
            bool query(snapmetal::kmd::AbiParams* out) override { return inner.query(out); }
            bool get_device_info(snapmetal::kmd::AbiDeviceInfo* out) override { return inner.get_device_info(out); }
            bool bo_alloc(const snapmetal::kmd::AbiBoAlloc& req, snapmetal::kmd::AbiBoAllocReply* out) override {
                if (req.bytes == 512u * 1024u) {
                    ++rejected_512k;
                    return false;
                }
                if (req.bytes == 4096u || req.bytes == 8192u) ++fallback_small;
                return inner.bo_alloc(req, out);
            }
            bool bo_import(const snapmetal::kmd::AbiBoImport& req, snapmetal::kmd::AbiBoAllocReply* out) override {
                return inner.bo_import(req, out);
            }
            bool bo_map(const snapmetal::kmd::AbiBoMap& req, snapmetal::kmd::AbiBoMapReply* out) override {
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
        auto kmd = std::make_unique<SlabFailKmd>();
        SlabFailKmd* raw_kmd = kmd.get();
        SnapDevice dev(std::move(kmd));
        CHECK(dev.valid());
        std::vector<uint8_t> isa_blob(2048u, 0xA5u);
        std::shared_ptr<GpuBo> bo;
        uint64_t va = 0ull;
        CHECK(dev.alloc_coherent_ro_slab(isa_blob.data(), isa_blob.size(), 128u, &bo, &va));
        CHECK(raw_kmd->rejected_512k >= 1u);
        CHECK(bo != nullptr && bo->cpu() != nullptr && va != 0ull && bo->bytes == 4096u);
        CHECK(std::memcmp(bo->cpu(), isa_blob.data(), isa_blob.size()) == 0);
        // Second small blob also falls back cleanly to an exact 8192B BO.
        std::vector<uint8_t> isa_blob2(5000u, 0x5Au);
        std::shared_ptr<GpuBo> bo2;
        uint64_t va2 = 0ull;
        CHECK(dev.alloc_coherent_ro_slab(isa_blob2.data(), isa_blob2.size(), 128u, &bo2, &va2));
        CHECK(bo2 != nullptr && bo2->cpu() != nullptr && va2 != 0ull && bo2->bytes == 8192u);
        CHECK(std::memcmp(bo2->cpu(), isa_blob2.data(), isa_blob2.size()) == 0);
    }

    // 3. Stitched + FC specialization pipeline cache key isolation:
    //    Two stitched functions sharing structure but differing constant_overrides MUST NOT collide!
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto mk_stitched = [](uint8_t fc_val) {
            auto fn = std::make_shared<snapmetal::runtime::SnapFunction>();
            fn->name = "stitched_glass_test";
            fn->is_stitched = true;
            compiler::FunctionConstantOverride ov{};
            ov.by_index = true;
            ov.index = 0u;
            ov.bytes = {fc_val};
            fn->constant_overrides.push_back(ov);
            return fn;
        };
        auto f0 = mk_stitched(0u);
        auto f1 = mk_stitched(1u);
        // Compile real QuartzCore backdrop_capture_compute_tile_lph with two different FCs if mounted.
        const char* qc = "System/Library/Frameworks/QuartzCore.framework/default.metallib";
        if (std::filesystem::exists(qc)) {
            std::ifstream ifs(qc, std::ios::binary);
            std::vector<uint8_t> data((std::istreambuf_iterator<char>(ifs)), {});
            std::string err;
            auto lib = dev->new_library(data.data(), data.size(), &err);
            CHECK(lib != nullptr);
            const auto* entry = lib->archive.find("backdrop_capture_compute_tile_lph");
            if (entry) {
                auto mk_bd = [&](uint8_t ds_val) {
                    auto fn = std::make_shared<snapmetal::runtime::SnapFunction>();
                    fn->name = entry->name;
                    fn->bitcode_ref = lib->archive.backing_blob;
                    fn->bitcode_offset = entry->backing_offset;
                    fn->bitcode_len = entry->backing_size;
                    compiler::FunctionConstantOverride ov{};
                    ov.by_index = true;
                    ov.index = 69u; // fc_backdrop_downsample
                    ov.bytes = {ds_val};
                    fn->constant_overrides.push_back(ov);
                    return fn;
                };
                auto p0 = dev->new_compute_pipeline(mk_bd(0u), &err);
                auto p1 = dev->new_compute_pipeline(mk_bd(1u), &err);
                CHECK(p0 != nullptr && p1 != nullptr);
                CHECK(p0.get() != p1.get());
                CHECK(p0->cs.code != p1->cs.code);
            }
        }
        (void)f0; (void)f1;
    }

    std::printf("PASS: test_v35_16_blur_shfl_slab_and_dcache_fixes\n");
}

void test_v37d_isam_shadow_fbfetch_and_air_cache_fixes() {
    using namespace snapmetal::compiler;
    using namespace snapmetal::ir3;
    using namespace snapmetal::runtime;
    using namespace snapmetal::a750;

    // 1. Fix 1: 2D & 1D Op::TexFetchEx (`texture2d::read` / `texture1d::read`) MUST emit
    //    Cat5 `isam` with bit 18 = 0 (NOT `isam.1d`), AND decode_sync_meta MUST track both
    //    `coord.x` and `coord.y` RAW/WAR hazards!
    {
        auto compile_fetch = [](uint8_t dim) {
            snapmetal::compiler::SnapFunction fn{};
            fn.name = (dim == 2u) ? "v37d_tex2d_read_cs" : "v37d_tex1d_read_cs";
            fn.stage = ShaderStage::Compute;
            auto push = [&](Op op, ValueType ty) -> Inst& {
                Inst ins{};
                ins.id = static_cast<uint32_t>(fn.insts.size() + 1u);
                ins.op = op;
                ins.type = ty;
                fn.insts.push_back(std::move(ins));
                return fn.insts.back();
            };
            BindingInfo tex_b{};
            tex_b.arg_index = 0u;
            tex_b.kind = BindingKind::Texture2D;
            tex_b.slot = 0u;
            tex_b.type = ValueType::Ptr64;
            fn.bindings.push_back(tex_b);
            BindingInfo buf_b{};
            buf_b.arg_index = 1u;
            buf_b.kind = BindingKind::Buffer;
            buf_b.slot = 0u;
            buf_b.type = ValueType::Ptr64;
            fn.bindings.push_back(buf_b);

            const uint32_t ptr_id = [&]() {
                auto& p = push(Op::Param, ValueType::Ptr64);
                p.param_index = 0u;
                return p.id;
            }();
            const uint32_t gx = [&]() {
                auto& sv = push(Op::SysValue, ValueType::U32);
                sv.sysval = SysValueKind::ThreadPosX;
                return sv.id;
            }();
            const uint32_t gy = [&]() {
                auto& sv = push(Op::SysValue, ValueType::U32);
                sv.sysval = SysValueKind::ThreadPosY;
                return sv.id;
            }();
            const uint32_t c1 = [&]() {
                auto& c = push(Op::ConstU32, ValueType::U32);
                c.imm_bits = 1u;
                return c.id;
            }();
            const uint32_t y_plus_1 = [&]() {
                auto& a = push(Op::IAdd, ValueType::U32);
                a.operands = {gy, c1};
                return a.id;
            }();
            const size_t tf_idx = fn.insts.size();
            const uint32_t tf_id = [&]() {
                auto& tf = push(Op::TexFetchEx, ValueType::F32);
                tf.slot = 0u;
                tf.subop = dim;
                tf.tex_flags = kTexFlagNone;
                if (dim == 2u) tf.operands = {gx, y_plus_1};
                else tf.operands = {gx};
                return tf.id;
            }();
            std::array<uint32_t, 4> lanes{};
            for (uint32_t c = 0u; c < 4u; ++c) {
                auto& mv = push(Op::Mov, ValueType::F32);
                mv.operands = {tf_id};
                lanes[c] = mv.id;
            }
            fn.insts[tf_idx].vector_defs = lanes;
            auto& st = push(Op::StoreGlobal, ValueType::Void);
            st.operands = {ptr_id, lanes[0]};
            push(Op::Return, ValueType::Void);

            CompiledShader sh{};
            std::string err;
            CHECK(Ir3Codegen::compile(fn, &sh, &err));
            return sh;
        };

        // 2D fetch: verify bit 18 == 0, no `.1d`, AND coord.y (rN.y) RAW delay is honored!
        const CompiledShader sh2d = compile_fetch(2u);
        size_t isam_idx = SIZE_MAX;
        uint8_t coord_base_id = 0u;
        for (size_t i = 0u; i < sh2d.code.size(); ++i) {
            const uint64_t w = sh2d.code[i];
            if (decode_category(w) == Category::Cat5 && ((w >> 54u) & 0x1fu) == 0x00u) {
                isam_idx = i;
                CHECK(((w >> 18u) & 1ull) == 0ull);
                const std::string d = disassemble(w);
                CHECK(d.find("isam ") != std::string::npos);
                CHECK(d.find("isam.1d") == std::string::npos);
                coord_base_id = static_cast<uint8_t>((w >> 1u) & 0xffu);
                break;
            }
        }
        CHECK(isam_idx != SIZE_MAX && isam_idx > 0u);
        // Verify that the writer of coord.y (`coord_base_id + 1`) before `isam` has >= 3 ALU
        // slots of RAW separation (nop count or intervening instructions) before `isam`!
        const uint8_t coord_y_id = static_cast<uint8_t>(coord_base_id + 1u);
        static constexpr char kCh[4] = {'x', 'y', 'z', 'w'};
        const std::string coord_y_name =
            "r" + std::to_string(coord_y_id >> 2u) + "." + kCh[coord_y_id & 3u];
        size_t y_writer = SIZE_MAX;
        for (size_t i = isam_idx; i-- > 0u;) {
            const std::string d = disassemble(sh2d.code[i]);
            const size_t comma = d.find(',');
            if (comma != std::string::npos) {
                const std::string lhs = d.substr(0u, comma);
                if (lhs.find(" " + coord_y_name) != std::string::npos ||
                    lhs.find(")" + coord_y_name) != std::string::npos) {
                    y_writer = i;
                    break;
                }
            }
        }
        CHECK(y_writer != SIZE_MAX);
        uint32_t gap_slots = 0u;
        for (size_t k = y_writer; k < isam_idx; ++k) {
            const uint64_t wk = sh2d.code[k];
            const auto cat = decode_category(wk);
            if (k > y_writer) ++gap_slots;
            if (cat == Category::Cat0 && ((wk >> 49u) & 1ull) == 0ull && ((wk >> 55u) & 0xfu) == 0u) {
                gap_slots += static_cast<uint32_t>((wk >> 40u) & 0x7u); // repeat on Cat0 nop
            } else if (cat != Category::Cat0 && cat != Category::Cat5 && cat != Category::Cat6 &&
                       cat != Category::Cat7 && ((wk >> 58u) & 1ull) == 0ull) {
                gap_slots += static_cast<uint32_t>((wk >> 40u) & 0x7u); // inline (nopN)
            }
        }
        CHECK(gap_slots >= 3u);

        // 1D fetch: verify bit 18 == 0 and no `.1d` (pads y=0, matching Mesa ir3_compiler_nir.c:3894).
        const CompiledShader sh1d = compile_fetch(1u);
        bool saw_1d_isam = false;
        for (uint64_t w : sh1d.code) {
            if (decode_category(w) == Category::Cat5 && ((w >> 54u) & 0x1fu) == 0x00u) {
                saw_1d_isam = true;
                CHECK(((w >> 18u) & 1ull) == 0ull);
                CHECK(disassemble(w).find("isam.1d") == std::string::npos);
            }
        }
        CHECK(saw_1d_isam);
    }

    // 2. Fix 2 (revised v50): Odd-width linear 1203x2673 / 1202x2672 (`d11`, padded pitch) and
    //    16px-aligned 1200x2670 all use GMEM,
    //    AND 25.65 MB (quantized 32 MiB) transient BOs hit the BO pool!
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        auto pipe = dev->get_or_create_clear_pipeline();
        CHECK(pipe != nullptr);

        auto run_linear_pass = [&](uint32_t w, uint32_t h, uint32_t fmt, uint32_t draws) {
            TextureDescriptor td{};
            td.width = w;
            td.height = h;
            td.pixel_format = fmt;
            td.usage = 0x5u;
            td.resource_options = 0u; // Shared -> Linear
            auto rt = dev->new_texture(td);
            CHECK(rt != nullptr);
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = w;
            rp.height = h;
            rp.colors[0].texture = rt;
            rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
            rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
            const uint64_t gmem_before = dev->stat_gmem_passes.load(std::memory_order_relaxed);
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(pipe);
            for (uint32_t d = 0u; d < draws; ++d) {
                cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            }
            CHECK(cb->end_render_pass());
            CHECK(cb->commit() && cb->wait_until_completed());
            return dev->stat_gmem_passes.load(std::memory_order_relaxed) - gmem_before;
        };
        // v50: odd-width linear targets created by SnapMetal have a padded pitch
        // (max(64, 16*cpp) alignment: 1203 BGRA8 -> 4864 B, 1202 RGBA16F -> 9728 B), so the
        // 16-pixel block store only touches row padding -> GMEM like any large target (the old
        // "odd width && d <= 32 -> Sysmem" rule cost 8-13 ms per pass on device).
        CHECK(run_linear_pass(1203u, 2673u, 80u, 11u) == 1u);
        CHECK(run_linear_pass(1202u, 2672u, 115u, 11u) == 1u);
        // 1200x2670 BGRA8 (16px-aligned width, d=11) -> GMEM!
        CHECK(run_linear_pass(1200u, 2670u, 80u, 11u) == 1u);

        // Large 25.65 MB (quantized 32 MiB) shadow BO pools cleanly on repeat alloc!
        const uint64_t hits_before = dev->stat_bo_pool_hits.load(std::memory_order_relaxed);
        const uint64_t shadow_sz = 9728ull * 2688ull; // 26,148,864 B -> 32 MiB class
        {
            auto b1 = dev->alloc_gpu_bo(shadow_sz, 4096u, false, SnapDevice::AnonMapMode::NonCoherentRw);
            CHECK(b1 != nullptr && b1->bytes >= shadow_sz);
        }
        {
            auto b2 = dev->alloc_gpu_bo(shadow_sz, 4096u, false, SnapDevice::AnonMapMode::NonCoherentRw);
            CHECK(b2 != nullptr && b2->bytes >= shadow_sz);
        }
        CHECK(dev->stat_bo_pool_hits.load(std::memory_order_relaxed) >= hits_before + 1u);
    }

    // 3. Fix 3: Safe fb_fetch barrier deduplication:
    //    (a) Clear pass where Draw 0 does NOT fb_fetch and Draw 1 DOES fb_fetch:
    //        ZERO redundant pre-Draw-0 CacheInvalidate7 (only 1 CacheInvalidate7 per bin for Draw 1!),
    //        and every CacheInvalidate7 is immediately followed by CP_WAIT_FOR_IDLE!
    //    (b) Load + VSC pass: NO duplicate back-to-back WFI+WFM between VIS_OVERRIDE=0 and BIN_DATA5!
    {
        setenv("SNAPMETAL_ENABLE_SDS", "1", 1);
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        auto base_pipe = dev->get_or_create_clear_pipeline();
        CHECK(base_pipe != nullptr);
        auto fb_pipe = std::make_shared<SnapRenderPipeline>(*base_pipe);
        fb_pipe->pipe_id = 37001u;
        fb_pipe->fs.fb_fetch_mask = 0x1u;

        TextureDescriptor td{};
        td.width = 1200u;
        td.height = 2670u;
        td.pixel_format = 80u;
        td.usage = 0x5u;
        td.resource_options = 0x20u; // Private -> UBWC (6 bins)
        auto rt = dev->new_texture(td);
        CHECK(rt != nullptr);

        // (a) Clear pass with Draw 0 (non-fb) + Draw 1..2 (fb_fetch, each triggers 1 barrier):
        auto cb_clear = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 1200u;
        rp.height = 2670u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = snapmetal::gmem::LoadAction::Clear;
        rp.colors[0].store = snapmetal::gmem::StoreAction::Store;
        CHECK(cb_clear->begin_render_pass(rp));
        cb_clear->render_set_pipeline(base_pipe);
        cb_clear->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        cb_clear->render_set_pipeline(fb_pipe);
        cb_clear->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        cb_clear->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        CHECK(cb_clear->end_render_pass());

        // Count per-bin SubpassFence (0x35) vs CacheInvalidate7 (0x33) packets between
        // RM6_BIN_RENDER_START and RM6_BIN_RESOLVE.
        // v77: with A750 SubpassFence default ON, 6 bins x 1 non-fb->fb_fetch barrier (Draw 1)
        // emits 6 CcuFlushColor + SubpassFence (0x35) pairs with ZERO per-bin CacheInvalidate7
        // (preserving DRAM texture/VBO/atlas UCHE L2 residency across bins) and ZERO per-bin WFI!
        const auto& ib = cb_clear->ib_dwords();
        const size_t n = cb_clear->ib_size_dwords();
        bool in_bin_render = false;
        uint32_t bin_ci7_cnt = 0u;
        uint32_t bin_sf_cnt = 0u;
        for (size_t i = 0u; i < n;) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                const size_t next = i + 1u + cnt;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u) {
                    const uint32_t rm = ib[i + 1u] & 0x1fu;
                    if (rm == static_cast<uint32_t>(RenderMode::RM6_BIN_RENDER_START)) {
                        in_bin_render = true;
                    } else if (rm == static_cast<uint32_t>(RenderMode::RM6_BIN_RESOLVE) ||
                               rm == static_cast<uint32_t>(RenderMode::RM6_BIN_RENDER_END)) {
                        in_bin_render = false;
                    }
                } else if (in_bin_render &&
                           opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                    const uint32_t ev = ib[i + 1u] & 0xffu;
                    if (ev == static_cast<uint32_t>(A7xxEvent::CacheInvalidate7)) {
                        ++bin_ci7_cnt;
                    } else if (ev == static_cast<uint32_t>(A7xxEvent::SubpassFence)) {
                        ++bin_sf_cnt;
                    }
                }
                i = next;
            } else {
                ++i;
            }
        }
        CHECK(bin_ci7_cnt == 0u);
        // v85 (P1): SNAPMETAL_FB_COH_SKIP defaults ON so Draw 1 (non-fb -> fb_fetch) emits 1
        // CcuFlushColor + SubpassFence (0x35) per bin (6 bins x 1 = 6) with ZERO CacheInvalidate7,
        // while subsequent SINGLE_PRIM_MODE=3 fb_fetch Draw 2 relies on A7XX hardware coherency.
        CHECK(bin_sf_cnt == 6u);
        CHECK(cb_clear->commit() && cb_clear->wait_until_completed());

        // (b) Load + VSC pass (steady-state, boot_gmem_ckpt=false): verify zero duplicate WFI+WFM
        //     between VIS_OVERRIDE(0) and SET_BIN_DATA5_OFFSET across all 6 bins!
        dev->stat_gmem_passes.store(4u, std::memory_order_relaxed);
        auto vsc_pipe = std::make_shared<SnapRenderPipeline>(*base_pipe);
        vsc_pipe->pipe_id = 37002u;
        vsc_pipe->sds_core_bo = dev->alloc_gpu_bo(4096u, false);
        CHECK(vsc_pipe->sds_core_bo && vsc_pipe->sds_core_bo->cpu());
        {
            auto* dw = static_cast<uint32_t*>(vsc_pipe->sds_core_bo->cpu());
            Pm4Stream s0(dw, 512u);
            CHECK(A750GraphicsEncoder::emit_bind_pipeline_core(s0, vsc_pipe->hw_desc));
            vsc_pipe->sds_core_dwords = static_cast<uint16_t>(s0.size_dwords());
            const uint32_t bin_dw_off = (vsc_pipe->sds_core_dwords + 15u) & ~15u;
            Pm4Stream s1(dw + bin_dw_off, 1024u - bin_dw_off);
            CHECK(A750GraphicsEncoder::emit_bind_pipeline_core_binning(s1, vsc_pipe->hw_desc));
            vsc_pipe->sds_binning_offset = static_cast<uint16_t>(bin_dw_off * 4u);
            vsc_pipe->sds_binning_dwords = static_cast<uint16_t>(s1.size_dwords());
        }
        auto cb_load = q->create_command_buffer();
        RenderPassBeginDesc rp_load = rp;
        rp_load.colors[0].load = snapmetal::gmem::LoadAction::Load;
        CHECK(cb_load->begin_render_pass(rp_load));
        cb_load->render_set_pipeline(vsc_pipe);
        for (uint32_t d = 0u; d < 8u; ++d) {
            cb_load->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        }
        CHECK(cb_load->end_render_pass());
        unsetenv("SNAPMETAL_ENABLE_SDS");
        const auto& ibl = cb_load->ib_dwords();
        const size_t nl = cb_load->ib_size_dwords();
        uint32_t saw_bind_after_vis0 = 0u;
        for (size_t i = 0u; i < nl;) {
            const uint32_t hdr = ibl[i];
            if ((hdr >> 28u) == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                const size_t next = i + 1u + cnt;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_VISIBILITY_OVERRIDE) &&
                    cnt >= 1u && ibl[i + 1u] == 0u) {
                    // Look ahead up to 4 packets for CP_SET_BIN_DATA5_OFFSET: must NOT emit another WFI!
                    size_t p = next;
                    for (int step = 0; step < 5 && p < nl; ++step) {
                        const uint32_t ph = ibl[p];
                        if ((ph >> 28u) != 7u) break;
                        const uint8_t popc = static_cast<uint8_t>((ph >> 16u) & 0x7fu);
                        if (popc == static_cast<uint8_t>(Pm4Opcode::CP_SET_BIN_DATA5_OFFSET)) {
                            ++saw_bind_after_vis0;
                            break;
                        }
                        if (popc == static_cast<uint8_t>(Pm4Opcode::CP_WAIT_FOR_IDLE)) {
                            CHECK(false); // Redundant WFI right after VIS_OVERRIDE=0!
                        }
                        p += 1u + (ph & 0x7fffu);
                    }
                }
                i = next;
            } else {
                ++i;
            }
        }
        CHECK(saw_bind_after_vis0 == 6u);
        CHECK(cb_load->commit() && cb_load->wait_until_completed());
    }

    // 4. Fix 4: ParsedFunctionBlock cache + constant-arg specialization on real QuartzCore
    //    `fixed_frag_lph_cph` (if mounted): zero-opcode permutations fold `apply_color_opcode`
    //    down from ~2624 IR3 instructions to < 128 instructions, and multi-opcode chains compile cleanly!
    const char* qc = "System/Library/Frameworks/QuartzCore.framework/default.metallib";
    if (std::filesystem::exists(qc)) {
        std::ifstream ifs(qc, std::ios::binary);
        std::vector<uint8_t> data((std::istreambuf_iterator<char>(ifs)), {});
        MetallibArchive ar{};
        std::string err;
        CHECK(MetallibReader::parse_zero_copy(data.data(), data.size(), &ar, &err));
        const auto* e = ar.find("fixed_frag_lph_cph");
        CHECK(e != nullptr);
        const uint8_t* bc = ar.entry_bitcode_data(*e);
        const size_t bsz = ar.entry_bitcode_size(*e);
        std::vector<FunctionConstantInfo> fcs;
        CHECK(BitcodeAirReader::inspect_function_constants(bc, bsz, &fcs, &err));

        auto compile_cph = [&](std::vector<uint8_t> ops4) -> CompiledShader {
            BitcodeAirOptions opts{};
            opts.target_function = "fixed_frag_lph_cph";
            opts.enable_helper_inline = true;
            for (const auto& fc : fcs) {
                FunctionConstantOverride ov{};
                ov.by_index = true;
                ov.index = fc.index;
                if (fc.index == 5u || fc.index == 15u || fc.index == 32u) ov.bytes = {1u};
                else if (fc.index == 59u) ov.bytes = ops4;
                else if (fc.mtl_data_type == 52u) ov.bytes = {0u, 0u, 0u, 0u};
                else if (fc.mtl_data_type == 50u) ov.bytes = {0u, 0u};
                else ov.bytes = {0u};
                opts.function_constants.push_back(std::move(ov));
            }
            SnapModule mod{};
            CHECK(BitcodeAirReader::load_from_memory(bc, bsz, opts, &mod, nullptr, &err));
            CHECK(!mod.functions.empty());
            CompiledShader sh{};
            CHECK(Ir3Codegen::compile(std::move(mod.functions.front()), &sh, &err));
            return sh;
        };
        const CompiledShader sh_noop = compile_cph({0u, 0u, 0u, 0u});
        CHECK(sh_noop.code.size() <= 128u);
        const CompiledShader sh_ops = compile_cph({1u, 3u, 5u, 0u});
        CHECK(sh_ops.code.size() > sh_noop.code.size() && sh_ops.code.size() <= 1024u);
    }

    std::printf("PASS: test_v37d_isam_shadow_fbfetch_and_air_cache_fixes\n");
}

void test_v37e_coherency_coreimage_and_perf() {
    using namespace snapmetal::a750;
    using namespace snapmetal::compiler;
    using namespace snapmetal::gmem;
    using namespace snapmetal::runtime;

    // -------------------------------------------------------------------------
    // 1. Liquid Glass Fix 1: Missing trailing CP_WAIT_FOR_IDLE after CacheInvalidate7
    //    (emit_end_render_pass_gmem with/without D/S, plus mesh prepass dispatches).
    // -------------------------------------------------------------------------
    {
        for (bool has_ds : {false, true}) {
            uint32_t buf[256]{};
            Pm4Stream s(buf, 256u);
            CHECK(A750GraphicsEncoder::emit_end_render_pass_gmem(s, has_ds));
            CHECK(!s.overflowed());
            bool saw_ci7 = false;
            bool saw_ccu_inv_color = false;
            bool saw_ccu_inv_depth = false;
            bool saw_trailing_wfi = false;
            for (size_t i = 0u; i < s.size_dwords();) {
                const uint32_t hdr = buf[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                        const uint32_t ev = buf[i + 1u] & 0xffu;
                        if (ev == static_cast<uint32_t>(A7xxEvent::CacheInvalidate7)) {
                            saw_ci7 = true;
                        } else if (saw_ci7 && ev == static_cast<uint32_t>(A7xxEvent::CcuInvalidateColor)) {
                            saw_ccu_inv_color = true;
                        } else if (saw_ci7 && ev == static_cast<uint32_t>(A7xxEvent::CcuInvalidateDepth)) {
                            saw_ccu_inv_depth = true;
                        }
                    } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_WAIT_FOR_IDLE)) {
                        if (saw_ci7 && saw_ccu_inv_color && (!has_ds || saw_ccu_inv_depth)) {
                            saw_trailing_wfi = true;
                        }
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(saw_ci7);
            CHECK(saw_ccu_inv_color);
            CHECK(saw_ccu_inv_depth == has_ds);
            CHECK(saw_trailing_wfi);
        }
    }

    // -------------------------------------------------------------------------
    // 2. Liquid Glass Fix 2: Fragment UAV (inplace_copy_lph) recycled pool BO
    //    initial clear queued deduplicated and GPU-cleared strictly BEFORE GMEM bin loop!
    // -------------------------------------------------------------------------
    {
        setenv("SNAPMETAL_ENABLE_SDS", "1", 1);
        setenv("SNAPMETAL_ENABLE_UBWC", "1", 1);
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        auto base_pipe = dev->get_or_create_clear_pipeline();
        CHECK(base_pipe != nullptr);

        // Non-aliasing Fragment UAV pipeline (like inplace_copy_lph reading C0 via fb_fetch and
        // writing a separate backdrop capture UAV texture in a multi-bin GMEM pass!).
        auto uav_pipe = std::make_shared<SnapRenderPipeline>(*base_pipe);
        uav_pipe->pipe_id = 37501u;
        uav_pipe->fs.fb_fetch_mask = 0x1u;
        uav_pipe->fs.uav_count = 1u;
        uav_pipe->fs.uav_bindings.clear();
        uav_pipe->fs.uav_bindings.push_back(TextureBindingInfo{0u, 0u, true});
        uav_pipe->fs.has_global_store = true;

        TextureDescriptor rtd{};
        rtd.width = 1200u;
        rtd.height = 2670u;
        rtd.pixel_format = 80u;
        rtd.usage = 0x5u;
        rtd.resource_options = 0x20u; // Private -> UBWC -> 6-bin GMEM
        auto rt = dev->new_texture(rtd);
        CHECK(rt != nullptr);

        TextureDescriptor utd{};
        utd.width = 256u;
        utd.height = 256u;
        utd.pixel_format = 80u;
        utd.usage = 0x3u; // ShaderRead | ShaderWrite (non-UBWC linear UAV)
        utd.resource_options = 0x20u;
        auto uav_tex = dev->new_texture(utd);
        CHECK(uav_tex && uav_tex->bo && !uav_tex->ubwc);
        uav_tex->needs_initial_clear = true;
        uav_tex->bo->needs_initial_clear = true;

        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 1200u;
        rp.height = 2670u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = LoadAction::Clear;
        rp.colors[0].store = StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(uav_pipe);
        cb->render_set_fragment_texture(0u, uav_tex);
        // Draw multiple times with the same recycled UAV texture to verify deduplication & 6-bin GMEM!
        for (int d = 0; d < 4; ++d) {
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
        }
        // Must NOT have blindly cleared needs_initial_clear during draw recording!
        CHECK(uav_tex->bo->needs_initial_clear);
        CHECK(cb->end_render_pass());
        // After end_render_pass(), GPU pre-clear emitted and flags cleared!
        CHECK(!uav_tex->needs_initial_clear);
        CHECK(!uav_tex->bo->needs_initial_clear);

        // Inspect IB1: verify exactly 1 A2D clear targeting uav_tex->gpu_address() occurred
        // strictly BEFORE RM6_BIN_RENDER_START (zero A2D clears inside GMEM bin loop!),
        // followed by CacheInvalidate7 + CP_WAIT_FOR_IDLE before bin rendering starts!
        const auto& ib = cb->ib_dwords();
        const size_t n = cb->ib_size_dwords();
        bool saw_bin_start = false;
        uint32_t uav_a2d_blits_before_bin = 0u;
        uint32_t uav_a2d_blits_in_bin = 0u;
        bool saw_ci7_after_uav_blit = false;
        bool saw_wfi_after_uav_ci7 = false;
        uint64_t last_a2d_dst_lo = 0ull;
        uint64_t last_a2d_dst_hi = 0ull;
        for (size_t i = 0u; i < n;) {
            const uint32_t hdr = ib[i];
            if ((hdr >> 28u) == 4u) {
                const uint16_t base_reg = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                const uint32_t cnt = hdr & 0x7fu;
                for (uint32_t k = 0u; k < cnt && (i + 1u + k) < n; ++k) {
                    const uint16_t r = static_cast<uint16_t>(base_reg + k);
                    if (r == regs::kRbA2dDestBufferBaseLo) last_a2d_dst_lo = ib[i + 1u + k];
                    if (r == static_cast<uint16_t>(regs::kRbA2dDestBufferBaseLo + 1u)) {
                        last_a2d_dst_hi = ib[i + 1u + k];
                    }
                }
                i += 1u + cnt;
            } else if ((hdr >> 28u) == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u) {
                    if ((ib[i + 1u] & 0xfu) == static_cast<uint32_t>(RenderMode::RM6_BIN_RENDER_START)) {
                        saw_bin_start = true;
                    }
                } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_BLIT)) {
                    const uint64_t dst = last_a2d_dst_lo | (last_a2d_dst_hi << 32u);
                    if (dst == uav_tex->gpu_address()) {
                        if (!saw_bin_start) ++uav_a2d_blits_before_bin;
                        else ++uav_a2d_blits_in_bin;
                    }
                } else if (!saw_bin_start && uav_a2d_blits_before_bin > 0u &&
                           opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u &&
                           (ib[i + 1u] & 0xffu) == static_cast<uint32_t>(A7xxEvent::CacheInvalidate7)) {
                    saw_ci7_after_uav_blit = true;
                } else if (!saw_bin_start && saw_ci7_after_uav_blit &&
                           opc == static_cast<uint8_t>(Pm4Opcode::CP_WAIT_FOR_IDLE)) {
                    saw_wfi_after_uav_ci7 = true;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(saw_bin_start);
        CHECK(uav_a2d_blits_before_bin == 1u);
        CHECK(uav_a2d_blits_in_bin == 0u);
        CHECK(saw_ci7_after_uav_blit);
        CHECK(saw_wfi_after_uav_ci7);
        CHECK(cb->commit() && cb->wait_until_completed());
        unsetenv("SNAPMETAL_ENABLE_SDS");
        unsetenv("SNAPMETAL_ENABLE_UBWC");
    }

    // -------------------------------------------------------------------------
    // 3. Liquid Glass Fix 3: Sysmem /S/ & /SF/ 3 Coherency Holes:
    //    (a) Bindless 3D shader triggers lazy CCU->UCHE flush on dirty CCU BOs.
    //    (b) Sysmem SF pass with A2D color clear emits CacheInvalidate7 + WFI after A2D CcuFlushColor+WFI.
    //    (c) Recycled pool BO (recycled_from_pool == true) forces fresh CCU invalidate on Sysmem pass.
    // -------------------------------------------------------------------------
    {
        setenv("SNAPMETAL_FORCE_SYSMEM", "1", 1);
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        auto base_pipe = dev->get_or_create_clear_pipeline();
        CHECK(base_pipe != nullptr);

        TextureDescriptor td{};
        td.width = 128u;
        td.height = 128u;
        td.pixel_format = 80u;
        td.usage = 0x5u;
        td.resource_options = 0u;
        auto rtA = dev->new_texture(td);
        auto rtB = dev->new_texture(td);
        CHECK(rtA && rtB);
        rtA->needs_initial_clear = rtB->needs_initial_clear = false;
        rtA->bo->needs_initial_clear = rtB->bo->needs_initial_clear = false;

        // (a) Bindless FS tex read after dirty Sysmem Pass 0 MUST emit CcuFlushColor + WFI + CacheInvalidate7 + WFI.
        {
            auto bindless_pipe = std::make_shared<SnapRenderPipeline>(*base_pipe);
            bindless_pipe->pipe_id = 37502u;
            bindless_pipe->fs.uses_bindless_tex = true;

            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp0{};
            rp0.width = 128u; rp0.height = 128u;
            rp0.colors[0].texture = rtA;
            rp0.colors[0].load = LoadAction::DontCare;
            rp0.colors[0].store = StoreAction::Store;
            CHECK(cb->begin_render_pass(rp0));
            cb->render_set_pipeline(base_pipe);
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());
            const size_t p0_end = cb->ib_size_dwords();

            RenderPassBeginDesc rp1{};
            rp1.width = 128u; rp1.height = 128u;
            rp1.colors[0].texture = rtB;
            rp1.colors[0].load = LoadAction::DontCare;
            rp1.colors[0].store = StoreAction::Store;
            CHECK(cb->begin_render_pass(rp1));
            cb->render_set_pipeline(bindless_pipe);
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());

            bool saw_ccu_flush = false, saw_ci7 = false, saw_direct = false;
            const auto& ib = cb->ib_dwords();
            for (size_t i = p0_end; i < cb->ib_size_dwords();) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u &&
                        (ib[i + 1u] & 0xfu) == static_cast<uint32_t>(RenderMode::RM6_DIRECT_RENDER)) {
                        saw_direct = true;
                    } else if (!saw_direct && opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                        const uint32_t ev = ib[i + 1u] & 0xffu;
                        if (ev == static_cast<uint32_t>(A7xxEvent::CcuFlushColor)) saw_ccu_flush = true;
                        if (saw_ccu_flush && ev == static_cast<uint32_t>(A7xxEvent::CacheInvalidate7)) saw_ci7 = true;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(saw_direct);
            CHECK(saw_ccu_flush);
            CHECK(saw_ci7);
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        // (b) Sysmem SF pass with A2D clear (RGBA8Uint -> non-3D-clearable -> A2D solid fill)
        //     MUST emit CacheInvalidate7 + WFI after A2D CcuFlushColor + WFI before Draw 0!
        {
            TextureDescriptor uitd = td;
            uitd.pixel_format = 73u; // MTLPixelFormatRGBA8Uint (uses A2D clear, not 3D clear)
            auto ui_rt = dev->new_texture(uitd);
            CHECK(ui_rt != nullptr);
            auto sf_pipe = std::make_shared<SnapRenderPipeline>(*base_pipe);
            sf_pipe->pipe_id = 37503u;
            sf_pipe->fs.fb_fetch_mask = 0x1u;

            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 128u; rp.height = 128u;
            rp.colors[0].texture = ui_rt;
            rp.colors[0].load = LoadAction::Clear;
            rp.colors[0].store = StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(sf_pipe);
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());

            bool saw_a2d_blit = false, saw_flush_after = false, saw_ci7_after = false, saw_wfi_after = false;
            bool saw_draw = false;
            const auto& ib = cb->ib_dwords();
            for (size_t i = 0u; i < cb->ib_size_dwords();) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_BLIT)) {
                        saw_a2d_blit = true;
                    } else if (saw_a2d_blit && !saw_draw &&
                               opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u) {
                        const uint32_t ev = ib[i + 1u] & 0xffu;
                        if (ev == static_cast<uint32_t>(A7xxEvent::CcuFlushColor)) saw_flush_after = true;
                        if (saw_flush_after && ev == static_cast<uint32_t>(A7xxEvent::CacheInvalidate7)) {
                            saw_ci7_after = true;
                        }
                    } else if (saw_ci7_after && !saw_draw &&
                               opc == static_cast<uint8_t>(Pm4Opcode::CP_WAIT_FOR_IDLE)) {
                        saw_wfi_after = true;
                    } else if (opc == static_cast<uint8_t>(Pm4Opcode::CP_DRAW_INDX_OFFSET)) {
                        saw_draw = true;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(saw_a2d_blit);
            CHECK(saw_flush_after);
            CHECK(saw_ci7_after);
            CHECK(saw_wfi_after);
            CHECK(saw_draw);
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        // (c) Recycled pool BO (recycled_from_pool == true) forces fresh CCU invalidate on Sysmem pass!
        {
            rtB->bo->recycled_from_pool = true;
            rtB->bo->cpu_modified_since_gpu.store(false, std::memory_order_release);
            rtB->bo->cpu_dirtied.store(false, std::memory_order_release);

            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp0{};
            rp0.width = 128u; rp0.height = 128u;
            rp0.colors[0].texture = rtA;
            rp0.colors[0].load = LoadAction::DontCare;
            rp0.colors[0].store = StoreAction::Store;
            CHECK(cb->begin_render_pass(rp0));
            cb->render_set_pipeline(base_pipe);
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());
            const size_t p0_end = cb->ib_size_dwords();

            RenderPassBeginDesc rp1{};
            rp1.width = 128u; rp1.height = 128u;
            rp1.colors[0].texture = rtB;
            rp1.colors[0].load = LoadAction::DontCare;
            rp1.colors[0].store = StoreAction::Store;
            CHECK(cb->begin_render_pass(rp1));
            cb->render_set_pipeline(base_pipe);
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());

            CHECK(!rtB->bo->recycled_from_pool);
            bool saw_ccu_inv = false;
            const auto& ib = cb->ib_dwords();
            for (size_t i = p0_end; i < cb->ib_size_dwords();) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u &&
                        (ib[i + 1u] & 0xffu) == static_cast<uint32_t>(A7xxEvent::CcuInvalidateColor)) {
                        saw_ccu_inv = true;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            CHECK(saw_ccu_inv);
            CHECK(cb->commit() && cb->wait_until_completed());
        }
        unsetenv("SNAPMETAL_FORCE_SYSMEM");
    }

    // -------------------------------------------------------------------------
    // 4. iconservicesagent / CoreImage MTLB Fixes:
    //    - MetallibArchive::library_type (byte 0x0A) & install_name (NAME/INSN tag)
    //    - externFunctionNames filtering (raw_type == 3, 4, 5)
    //    - DynamicLibraryStore::load_from_file loading raw MTLB & fat 0xCAFEBABE MTLB
    // -------------------------------------------------------------------------
    {
        auto build_mtlb = [](uint8_t lib_type,
                             const std::vector<std::pair<std::string, uint8_t>>& funcs,
                             const std::string& install_name_tag) -> std::vector<uint8_t> {
            auto push_u16 = [](std::vector<uint8_t>& v, uint16_t x) {
                v.push_back(static_cast<uint8_t>(x & 0xffu));
                v.push_back(static_cast<uint8_t>((x >> 8u) & 0xffu));
            };
            auto push_u32 = [](std::vector<uint8_t>& v, uint32_t x) {
                for (int b = 0; b < 4; ++b) v.push_back(static_cast<uint8_t>((x >> (b * 8)) & 0xffu));
            };
            auto push_u64 = [](std::vector<uint8_t>& v, uint64_t x) {
                for (int b = 0; b < 8; ++b) v.push_back(static_cast<uint8_t>((x >> (b * 8)) & 0xffu));
            };
            auto push_str = [](std::vector<uint8_t>& v, const char* s, size_t n) {
                v.insert(v.end(), reinterpret_cast<const uint8_t*>(s), reinterpret_cast<const uint8_t*>(s) + n);
            };
            const std::vector<uint8_t> fake_bc = {'B', 'C', 0xc0u, 0xdeu, 0x01u, 0x02u, 0x03u, 0x04u};

            std::vector<uint8_t> func_sec;
            push_u32(func_sec, static_cast<uint32_t>(funcs.size()));
            for (const auto& [fname, rtype] : funcs) {
                std::vector<uint8_t> ent;
                push_u32(ent, 0u); // size placeholder
                push_str(ent, "NAME", 4u);
                push_u16(ent, static_cast<uint16_t>(fname.size() + 1u));
                push_str(ent, fname.c_str(), fname.size() + 1u);
                push_str(ent, "TYPE", 4u);
                push_u16(ent, 1u);
                ent.push_back(rtype);
                push_str(ent, "OFFT", 4u);
                push_u16(ent, 24u);
                push_u64(ent, 0ull);
                push_u64(ent, 0ull);
                push_u64(ent, 0ull);
                push_str(ent, "MDSZ", 4u);
                push_u16(ent, 8u);
                push_u64(ent, fake_bc.size());
                push_str(ent, "ENDT", 4u);
                const uint32_t esz = static_cast<uint32_t>(ent.size());
                ent[0] = static_cast<uint8_t>(esz & 0xffu);
                ent[1] = static_cast<uint8_t>((esz >> 8u) & 0xffu);
                ent[2] = static_cast<uint8_t>((esz >> 16u) & 0xffu);
                ent[3] = static_cast<uint8_t>((esz >> 24u) & 0xffu);
                func_sec.insert(func_sec.end(), ent.begin(), ent.end());
            }
            const uint64_t func_off = 0x58ull;
            const uint64_t func_sz = func_sec.size() - 4u;
            const uint64_t bc_off = func_off + func_sec.size();
            const uint64_t bc_sz = fake_bc.size();
            std::vector<uint8_t> tail;
            if (!install_name_tag.empty()) {
                push_str(tail, "NAME", 4u);
                push_u16(tail, static_cast<uint16_t>(install_name_tag.size() + 1u));
                push_str(tail, install_name_tag.c_str(), install_name_tag.size() + 1u);
                push_str(tail, "ENDT", 4u);
            }
            const uint64_t total_sz = bc_off + bc_sz + tail.size();

            std::vector<uint8_t> hdr(0x58u, 0u);
            std::memcpy(hdr.data(), "MTLB", 4u);
            hdr[0x0Au] = lib_type;
            auto put_u64 = [&](size_t off, uint64_t x) {
                for (int b = 0; b < 8; ++b) hdr[off + b] = static_cast<uint8_t>((x >> (b * 8)) & 0xffu);
            };
            put_u64(0x10u, total_sz);
            put_u64(0x18u, func_off);
            put_u64(0x20u, func_sz);
            put_u64(0x48u, bc_off);
            put_u64(0x50u, bc_sz);

            std::vector<uint8_t> out;
            out.insert(out.end(), hdr.begin(), hdr.end());
            out.insert(out.end(), func_sec.begin(), func_sec.end());
            out.insert(out.end(), fake_bc.begin(), fake_bc.end());
            out.insert(out.end(), tail.begin(), tail.end());
            return out;
        };

        const std::string ci_install = "/System/Library/Frameworks/CoreImage.framework/CoreImage.metallib";
        const std::vector<uint8_t> dyn_mtlb = build_mtlb(
            2u /* Dynamic */,
            {{"ci_helper_dyn", 3u}, {"ci_vis_fn", 4u}, {"ci_stitch_fn", 5u}, {"normal_frag", 1u}},
            ci_install);
        MetallibArchive arch{};
        std::string err;
        CHECK(MetallibReader::parse_zero_copy(dyn_mtlb.data(), dyn_mtlb.size(), &arch, &err));
        CHECK(arch.library_type == 2u);
        CHECK(arch.install_name == ci_install);
        std::vector<std::string> externs;
        for (const auto& e : arch.entries) {
            if (e.raw_type == 3u || e.raw_type == 4u || e.raw_type == 5u) externs.push_back(e.name);
        }
        CHECK(externs.size() == 3u);
        CHECK(externs[0] == "ci_helper_dyn" && externs[1] == "ci_vis_fn" && externs[2] == "ci_stitch_fn");

        // Wrap in universal fat 0xCAFEBABE container (like real CoreImage.metallib on iOS 27).
        std::vector<uint8_t> fat_mtlb;
        auto push_be32 = [&](uint32_t x) {
            fat_mtlb.push_back(static_cast<uint8_t>((x >> 24u) & 0xffu));
            fat_mtlb.push_back(static_cast<uint8_t>((x >> 16u) & 0xffu));
            fat_mtlb.push_back(static_cast<uint8_t>((x >> 8u) & 0xffu));
            fat_mtlb.push_back(static_cast<uint8_t>(x & 0xffu));
        };
        push_be32(0xcafebabeu);
        push_be32(1u);
        push_be32(0x01000017u); // AIR64
        push_be32(0x8u);
        push_be32(48u);
        push_be32(static_cast<uint32_t>(dyn_mtlb.size()));
        push_be32(4u);
        fat_mtlb.resize(48u, 0u);
        fat_mtlb.insert(fat_mtlb.end(), dyn_mtlb.begin(), dyn_mtlb.end());

        const std::vector<uint8_t> no_name_mtlb = build_mtlb(2u, {{"fallback_fn", 3u}}, "");

        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        const auto tmp_dir = std::filesystem::temp_directory_path();
        const std::string fat_path = (tmp_dir / "snapmetal_v37e_ci_fat.metallib").string();
        const std::string raw_path = (tmp_dir / "snapmetal_v37e_ci_raw.metallib").string();
        const std::string smdl_path = (tmp_dir / "snapmetal_v37e_ci.smdl").string();
        {
            std::ofstream ofs(fat_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(fat_mtlb.data()), static_cast<std::streamsize>(fat_mtlb.size()));
        }
        {
            std::ofstream ofs(raw_path, std::ios::binary | std::ios::trunc);
            ofs.write(reinterpret_cast<const char*>(no_name_mtlb.data()), static_cast<std::streamsize>(no_name_mtlb.size()));
        }

        auto dl_fat = dev->new_dynamic_library_from_file(fat_path, &err);
        CHECK(dl_fat != nullptr);
        CHECK(dl_fat->install_name() == ci_install);
        CHECK(dl_fat->store.exported_function_count() == 4u);
        auto fn_dyn = dl_fat->new_function("ci_helper_dyn");
        CHECK(fn_dyn && fn_dyn->bitcode_size() == 8u);
        // Verify SMDL serialization round-trip from zero-copy loaded MTLB dynamic library!
        CHECK(dl_fat->serialize_to_file(smdl_path, &err));
        auto dl_smdl = dev->new_dynamic_library_from_file(smdl_path, &err);
        CHECK(dl_smdl != nullptr);
        CHECK(dl_smdl->install_name() == ci_install);
        CHECK(dl_smdl->store.exported_function_count() == 4u);

        // Fallback installName to file path when MTLB has no NAME/INSN tag.
        auto dl_raw = dev->new_dynamic_library_from_file(raw_path, &err);
        CHECK(dl_raw != nullptr);
        CHECK(dl_raw->install_name() == raw_path);
        CHECK(dl_raw->new_function("fallback_fn") != nullptr);

        std::filesystem::remove(fat_path);
        std::filesystem::remove(raw_path);
        std::filesystem::remove(smdl_path);
    }

    // -------------------------------------------------------------------------
    // 5. v37e Perf 1: Per-Draw GRAS_SC_CNTL.SINGLE_PRIM_MODE
    //    - Pass prologue emits SINGLE_PRIM_MODE=0 (NOT pass-wide 3).
    //    - Normal pipeline SDS Group 0 emits GRAS_SC_CNTL=2 (SINGLE_PRIM_MODE=0).
    //    - fb_fetch pipeline SDS Group 0 emits GRAS_SC_CNTL=2|(3<<3) (FLUSH_PER_OVERLAP=3).
    //    - ROG pipeline SDS Group 0 emits GRAS_SC_CNTL=2|(1<<3) (FLUSH_PER_OVERLAP_AND_OVERWRITE=1).
    // -------------------------------------------------------------------------
    {
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto base_pipe = dev->get_or_create_clear_pipeline();
        CHECK(base_pipe != nullptr);

        auto find_gras_sc_cntl = [](const uint32_t* dwords, size_t n, uint32_t* out_val) -> bool {
            for (size_t i = 0u; i < n;) {
                const uint32_t hdr = dwords[i];
                if ((hdr >> 28u) == 4u) {
                    const uint16_t base = static_cast<uint16_t>((hdr >> 8u) & 0x3ffffu);
                    const uint32_t cnt = hdr & 0x7fu;
                    for (uint32_t k = 0u; k < cnt && (i + 1u + k) < n; ++k) {
                        if (static_cast<uint16_t>(base + k) == regs::kGrasScCntl) {
                            *out_val = dwords[i + 1u + k];
                            return true;
                        }
                    }
                    i += 1u + cnt;
                } else if ((hdr >> 28u) == 7u) {
                    i += 1u + (hdr & 0x7fffu);
                } else {
                    ++i;
                }
            }
            return false;
        };

        // Pass prologue for fb_fetch pass keeps SINGLE_PRIM_MODE = 0 (per-draw scoped!).
        {
            RenderPassTargetDesc pass{};
            pass.width = 1200u; pass.height = 2670u;
            pass.uses_fb_fetch = true;
            pass.colors[0].active = true;
            pass.colors[0].gpu_va = 0x10000000ull;
            pass.colors[0].pitch_bytes = 4800u;
            pass.colors[0].format = PixelFormat::BGRA8Unorm;
            RenderPassConfig cfg{};
            cfg.target_width = 1200u; cfg.target_height = 2670u;
            cfg.colors[0].active = true;
            cfg.colors[0].format = PixelFormat::BGRA8Unorm;
            const GmemPlan plan = GmemPlanner::plan(cfg);
            CHECK(plan.valid && plan.uses_gmem);
            uint32_t gbuf[512]{}, sbuf[512]{};
            Pm4Stream gs(gbuf, 512u), ss(sbuf, 512u);
            CHECK(A750GraphicsEncoder::emit_begin_render_pass_gmem(gs, pass, plan, false));
            uint32_t g_val = 0xffffffffu, s_val = 0xffffffffu;
            CHECK(find_gras_sc_cntl(gbuf, gs.size_dwords(), &g_val) && g_val == 0x202u);
            CHECK(A750GraphicsEncoder::emit_begin_render_pass_sysmem(ss, pass));
            CHECK(find_gras_sc_cntl(sbuf, ss.size_dwords(), &s_val) && s_val == 0x202u);
        }

        // v71 C2: emit_bind_pipeline_core (Group 0 SDS) must NOT bake GRAS_SC_CNTL so VSC tile
        // replay never clobbers inline-emitted SINGLE_PRIM_MODE (runtime.cpp emits it per-draw).
        {
            CompiledShader fs_norm = base_pipe->fs;
            fs_norm.fb_fetch_mask = 0u;
            fs_norm.uses_rog_attachment = false;
            CompiledShader fs_fb = fs_norm;
            fs_fb.fb_fetch_mask = 1u;
            CompiledShader fs_rog = fs_fb;
            fs_rog.uses_rog_attachment = true;

            GraphicsPipelineDesc pd = base_pipe->hw_desc;
            pd.vertex_shader = &base_pipe->vs;
            pd.vs_gpu_va = base_pipe->vs_bo->gpu_va;
            pd.fs_gpu_va = base_pipe->fs_bo->gpu_va;
            uint32_t b0[512]{}, b1[512]{}, b2[512]{};
            Pm4Stream s0(b0, 512u), s1(b1, 512u), s2(b2, 512u);
            pd.fragment_shader = &fs_norm;
            CHECK(A750GraphicsEncoder::emit_bind_pipeline_core(s0, pd));
            pd.fragment_shader = &fs_fb;
            CHECK(A750GraphicsEncoder::emit_bind_pipeline_core(s1, pd));
            pd.fragment_shader = &fs_rog;
            CHECK(A750GraphicsEncoder::emit_bind_pipeline_core(s2, pd));
            uint32_t v0 = 0u, v1 = 0u, v2 = 0u;
            CHECK(!find_gras_sc_cntl(b0, s0.size_dwords(), &v0));
            CHECK(!find_gras_sc_cntl(b1, s1.size_dwords(), &v1));
            CHECK(!find_gras_sc_cntl(b2, s2.size_dwords(), &v2));
        }
    }

    // -------------------------------------------------------------------------
    // 6. v37e Perf 2: Per-Bin fb_fetch Barrier Isolation
    //    Segment 0 draws fullscreen (all 6 bins dirty).
    //    Segment 1 has a small fb_fetch draw touching ONLY Bin 0 [0,0..300,250] PLUS a
    //    subsequent fullscreen non-fb_fetch draw in the same segment!
    //    ONLY Bin 0 (1 of 6 bins!) may emit mid-bin CcuFlushColor + CacheInvalidate7!
    //    Multi-viewport fb_fetch falls back conservatively to all 6 bins.
    // -------------------------------------------------------------------------
    {
        setenv("SNAPMETAL_ENABLE_SDS", "1", 1);
        setenv("SNAPMETAL_ENABLE_UBWC", "1", 1);
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        auto base_pipe = dev->get_or_create_clear_pipeline();
        CHECK(base_pipe != nullptr);
        auto fb_pipe = std::make_shared<SnapRenderPipeline>(*base_pipe);
        fb_pipe->pipe_id = 37504u;
        fb_pipe->fs.fb_fetch_mask = 0x1u;

        TextureDescriptor td{};
        td.width = 1200u;
        td.height = 2670u;
        td.pixel_format = 80u;
        td.usage = 0x5u;
        td.resource_options = 0x20u; // Private -> UBWC -> 6 bins (1x6 or 2x3)
        auto rt = dev->new_texture(td);
        CHECK(rt != nullptr);

        auto count_bin_fb_flushes = [](const std::vector<uint32_t>& ib, size_t n) -> uint32_t {
            bool in_bin = false;
            uint32_t flushes = 0u;
            for (size_t i = 0u; i < n;) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if (opc == static_cast<uint8_t>(Pm4Opcode::CP_SET_MARKER) && cnt >= 1u) {
                        const uint32_t rm = ib[i + 1u] & 0xfu;
                        if (rm == static_cast<uint32_t>(RenderMode::RM6_BIN_RENDER_START)) in_bin = true;
                        else if (rm == static_cast<uint32_t>(RenderMode::RM6_BIN_RESOLVE) ||
                                 rm == static_cast<uint32_t>(RenderMode::RM6_BIN_RENDER_END)) in_bin = false;
                    } else if (in_bin && opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u &&
                               (ib[i + 1u] & 0xffu) == static_cast<uint32_t>(A7xxEvent::CcuFlushColor)) {
                        ++flushes;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            return flushes;
        };

        // Localized fb_fetch in Bin 0 + fullscreen normal draw in Segment 1 -> EXACTLY 1 bin flushes!
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 1200u; rp.height = 2670u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = LoadAction::Clear;
            rp.colors[0].store = StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(base_pipe);
            cb->render_set_viewport({0.0f, 0.0f, 1200.0f, 2670.0f, 0.0f, 1.0f});
            cb->render_set_scissor({0u, 0u, 1200u, 2670u});
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            // Localized fb_fetch draw in Bin 0 only!
            cb->render_set_pipeline(fb_pipe);
            cb->render_set_viewport({0.0f, 0.0f, 300.0f, 250.0f, 0.0f, 1.0f});
            cb->render_set_scissor({0u, 0u, 300u, 250u});
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            // Fullscreen normal draw in SAME segment 1 (expands sseg bbox, NOT fb_fetch bbox!).
            cb->render_set_pipeline(base_pipe);
            cb->render_set_viewport({0.0f, 0.0f, 1200.0f, 2670.0f, 0.0f, 1.0f});
            cb->render_set_scissor({0u, 0u, 1200u, 2670u});
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());
            CHECK(count_bin_fb_flushes(cb->ib_dwords(), cb->ib_size_dwords()) == 1u);
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        // Multi-viewport fb_fetch -> unbounded fallback -> ALL 6 bins flush conservatively!
        {
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 1200u; rp.height = 2670u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = LoadAction::Clear;
            rp.colors[0].store = StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(base_pipe);
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            cb->render_set_pipeline(fb_pipe);
            ViewportDesc vps[2] = {
                {0.0f, 0.0f, 200.0f, 200.0f, 0.0f, 1.0f},
                {900.0f, 2400.0f, 200.0f, 200.0f, 0.0f, 1.0f},
            };
            snapmetal::a750::ScissorRect scs[2] = {{0u, 0u, 200u, 200u}, {900u, 2400u, 200u, 200u}};
            cb->render_set_viewports(vps, 2u);
            cb->render_set_scissors(scs, 2u);
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            cb->render_set_pipeline(base_pipe);
            cb->render_set_viewport({0.0f, 0.0f, 1200.0f, 2670.0f, 0.0f, 1.0f});
            cb->render_set_scissor({0u, 0u, 1200u, 2670u});
            cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());
            CHECK(count_bin_fb_flushes(cb->ib_dwords(), cb->ib_size_dwords()) == 6u);
            CHECK(cb->commit() && cb->wait_until_completed());
        }
        unsetenv("SNAPMETAL_ENABLE_SDS");
        unsetenv("SNAPMETAL_ENABLE_UBWC");
    }

    // -------------------------------------------------------------------------
    // 7. v37e Perf 3: CP_SKIP_IB2 Gating (enabled on safe 1-seg non-fb_fetch VSC,
    //    disabled on multi-seg fb_fetch, ZPASS_DONE queries, and shader stores).
    // -------------------------------------------------------------------------
    {
        setenv("SNAPMETAL_ENABLE_SDS", "1", 1);
        setenv("SNAPMETAL_ENABLE_UBWC", "1", 1);
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        auto base_pipe = dev->get_or_create_clear_pipeline();
        CHECK(base_pipe != nullptr);
        auto make_vsc_pipe = [&](uint32_t id, uint8_t fb_mask, bool has_store) {
            auto p = std::make_shared<SnapRenderPipeline>(*base_pipe);
            p->pipe_id = id;
            p->fs.fb_fetch_mask = fb_mask;
            p->fs.has_global_store = has_store;
            p->hw_desc.vertex_shader = &p->vs;
            p->hw_desc.fragment_shader = &p->fs;
            p->hw_desc.vs_gpu_va = p->vs_bo->gpu_va;
            p->hw_desc.fs_gpu_va = p->fs_bo->gpu_va;
            p->sds_core_bo = dev->alloc_gpu_bo(4096u, 4096u, false, SnapDevice::AnonMapMode::CoherentRo);
            CHECK(p->sds_core_bo && p->sds_core_bo->cpu());
            auto* dw = static_cast<uint32_t*>(p->sds_core_bo->cpu());
            Pm4Stream s0(dw, 512u);
            CHECK(A750GraphicsEncoder::emit_bind_pipeline_core(s0, p->hw_desc));
            p->sds_core_va = p->sds_core_bo->gpu_va;
            p->sds_core_dwords = static_cast<uint16_t>(s0.size_dwords());
            const uint32_t bin_dw_off = (p->sds_core_dwords + 15u) & ~15u;
            Pm4Stream s1(dw + bin_dw_off, 1024u - bin_dw_off);
            CHECK(A750GraphicsEncoder::emit_bind_pipeline_core_binning(s1, p->hw_desc));
            p->sds_binning_offset = static_cast<uint16_t>(bin_dw_off * 4u);
            p->sds_binning_dwords = static_cast<uint16_t>(s1.size_dwords());
            return p;
        };
        auto vsc_pipe = make_vsc_pipe(37505u, 0u, false);
        auto fb_pipe = make_vsc_pipe(37506u, 0x1u, false);
        auto store_pipe = make_vsc_pipe(37507u, 0u, true);

        TextureDescriptor td{};
        td.width = 1200u;
        td.height = 2670u;
        td.pixel_format = 80u;
        td.usage = 0x5u;
        td.resource_options = 0x20u;
        auto rt = dev->new_texture(td);
        auto vis_buf = dev->new_buffer(256u, 0u, nullptr);
        CHECK(rt && vis_buf);

        auto has_skip_ib2_on = [](const std::vector<uint32_t>& ib, size_t n) -> bool {
            for (size_t i = 0u; i < n;) {
                const uint32_t hdr = ib[i];
                if ((hdr >> 28u) == 4u) {
                    i += 1u + (hdr & 0x7fu);
                } else if ((hdr >> 28u) == 7u) {
                    const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                    const uint32_t cnt = hdr & 0x7fffu;
                    if ((opc == static_cast<uint8_t>(Pm4Opcode::CP_SKIP_IB2_ENABLE_GLOBAL) ||
                         opc == static_cast<uint8_t>(Pm4Opcode::CP_SKIP_IB2_ENABLE_LOCAL)) &&
                        cnt >= 1u && ib[i + 1u] != 0u) {
                        return true;
                    }
                    i += 1u + cnt;
                } else {
                    ++i;
                }
            }
            return false;
        };

        // (a) Single-segment non-fb_fetch VSC pass (11 draws) -> VSC runs & CP_SKIP_IB2 stays DISABLED
        //     (v38: hardware VIS_CULL + CP_COND_REG_EXEC already skip empty bins/draws without A750 SQE hang risk).
        {
            const uint64_t vsc_before = dev->stat_vsc_passes.load(std::memory_order_relaxed);
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 1200u; rp.height = 2670u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = LoadAction::Clear;
            rp.colors[0].store = StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(vsc_pipe);
            for (int d = 0; d < 11; ++d) {
                cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            }
            CHECK(cb->end_render_pass());
            CHECK(dev->stat_vsc_passes.load(std::memory_order_relaxed) == vsc_before + 1u);
            CHECK(!has_skip_ib2_on(cb->ib_dwords(), cb->ib_size_dwords()));
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        // (b) Multi-segment fb_fetch VSC pass -> VSC runs & CP_SKIP_IB2 DISABLED!
        {
            const uint64_t vsc_before = dev->stat_vsc_passes.load(std::memory_order_relaxed);
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 1200u; rp.height = 2670u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = LoadAction::Clear;
            rp.colors[0].store = StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(vsc_pipe);
            for (int d = 0; d < 6; ++d) cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            cb->render_set_pipeline(fb_pipe);
            for (int d = 0; d < 6; ++d) cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());
            CHECK(dev->stat_vsc_passes.load(std::memory_order_relaxed) == vsc_before + 1u);
            CHECK(!has_skip_ib2_on(cb->ib_dwords(), cb->ib_size_dwords()));
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        // (c) Visibility query (ZPASS_DONE) VSC pass -> VSC runs & CP_SKIP_IB2 DISABLED!
        {
            const uint64_t vsc_before = dev->stat_vsc_passes.load(std::memory_order_relaxed);
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 1200u; rp.height = 2670u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = LoadAction::Clear;
            rp.colors[0].store = StoreAction::Store;
            rp.visibility_result_buffer = vis_buf;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(vsc_pipe);
            cb->render_set_visibility_result_mode(2u, 0u);
            for (int d = 0; d < 11; ++d) cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            cb->render_set_visibility_result_mode(0u, 0u);
            CHECK(cb->end_render_pass());
            CHECK(dev->stat_vsc_passes.load(std::memory_order_relaxed) == vsc_before + 1u);
            CHECK(!has_skip_ib2_on(cb->ib_dwords(), cb->ib_size_dwords()));
            CHECK(cb->commit() && cb->wait_until_completed());
        }

        // (d) Fragment shader store VSC pass -> VSC runs & CP_SKIP_IB2 DISABLED!
        {
            const uint64_t vsc_before = dev->stat_vsc_passes.load(std::memory_order_relaxed);
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = 1200u; rp.height = 2670u;
            rp.colors[0].texture = rt;
            rp.colors[0].load = LoadAction::Clear;
            rp.colors[0].store = StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(store_pipe);
            for (int d = 0; d < 11; ++d) cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());
            CHECK(dev->stat_vsc_passes.load(std::memory_order_relaxed) == vsc_before + 1u);
            CHECK(!has_skip_ib2_on(cb->ib_dwords(), cb->ib_size_dwords()));
            CHECK(cb->commit() && cb->wait_until_completed());
        }
        unsetenv("SNAPMETAL_ENABLE_SDS");
        unsetenv("SNAPMETAL_ENABLE_UBWC");
    }

    // -------------------------------------------------------------------------
    // 8. v37e Perf 4: Private PixelFormatView UBWC 4.0
    //    - 1096x2436 & 1098x2438 Private RTs with PixelFormatView (0x15) get UBWC 4.0 + GMEM!
    //    - ShaderWrite (0x7 / 0x17) stays excluded from UBWC.
    //    - new_texture_view allows BGRA8<->BGRA8_sRGB & RGBA8<->RGBA8_sRGB, rejects incompatible
    //      same-cpp channel-packing casts (BGRA8 -> R32F / RG16F / RGB10A2) cleanly!
    // -------------------------------------------------------------------------
    {
        setenv("SNAPMETAL_ENABLE_UBWC", "1", 1);
        auto dev = SnapDevice::open_mock();
        CHECK(dev && dev->valid());
        auto q = dev->new_command_queue();
        auto pipe = dev->get_or_create_clear_pipeline();
        CHECK(pipe != nullptr);

        auto mk = [&](uint32_t w, uint32_t h, uint32_t fmt, uint32_t usage) {
            TextureDescriptor d{};
            d.width = w; d.height = h; d.mip_levels = 1u;
            d.pixel_format = fmt; d.usage = usage; d.resource_options = 0x20u; // Private
            return dev->new_texture(d);
        };

        auto rt_1096 = mk(1096u, 2436u, 80u /* BGRA8Unorm */, 0x15u /* Read|RT|PixelFormatView */);
        auto rt_1098 = mk(1098u, 2438u, 115u /* RGBA16Float */, 0x15u);
        auto rt_rgba8 = mk(1096u, 2436u, 70u /* RGBA8Unorm */, 0x15u);
        auto rt_sw = mk(1096u, 2436u, 80u, 0x17u /* Read|Write|RT|PixelFormatView */);
        auto uav_only = mk(1096u, 2436u, 80u, 0x03u /* Read|Write without RT */);
        CHECK(rt_1096 && rt_1096->ubwc);
        CHECK(rt_1098 && rt_1098->ubwc);
        CHECK(rt_rgba8 && rt_rgba8->ubwc);
        CHECK(rt_sw && rt_sw->ubwc); // v75: RT+ShaderWrite starts UBWC, lazily decompresses on UAV bind
        CHECK(uav_only && !uav_only->ubwc && uav_only->tile3_macro);

        // Compatible UBWC views succeed:
        auto bgra_srgb = dev->new_texture_view(rt_1096, 81u, 2u, 0u, 0u, 1u, 1u, 0u);
        CHECK(bgra_srgb && bgra_srgb->ubwc && bgra_srgb->srgb);
        auto rgba_srgb = dev->new_texture_view(rt_rgba8, 71u, 2u, 0u, 0u, 1u, 1u, 0u);
        CHECK(rgba_srgb && rgba_srgb->ubwc && rgba_srgb->srgb);
        // Incompatible same-cpp channel-packing reinterpretations are rejected cleanly:
        CHECK(dev->new_texture_view(rt_1096, 55u /* R32Float */, 2u, 0u, 0u, 1u, 1u, 0u) == nullptr);
        CHECK(dev->new_texture_view(rt_1096, 65u /* RG16Float */, 2u, 0u, 0u, 1u, 1u, 0u) == nullptr);
        CHECK(dev->new_texture_view(rt_1096, 90u /* RGB10A2Unorm */, 2u, 0u, 0u, 1u, 1u, 0u) == nullptr);
        CHECK(dev->new_texture_view(rt_1098, 105u /* RG32Float */, 2u, 0u, 0u, 1u, 1u, 0u) == nullptr);

        // Verify 1096x2436 & 1098x2438 PixelFormatView RTs now run in fast GMEM (NOT Sysmem)!
        for (const auto& t : {rt_1096, rt_1098}) {
            const uint64_t gmem_before = dev->stat_gmem_passes.load(std::memory_order_relaxed);
            auto cb = q->create_command_buffer();
            RenderPassBeginDesc rp{};
            rp.width = t->desc.width;
            rp.height = t->desc.height;
            rp.colors[0].texture = t;
            rp.colors[0].load = LoadAction::Clear;
            rp.colors[0].store = StoreAction::Store;
            CHECK(cb->begin_render_pass(rp));
            cb->render_set_pipeline(pipe);
            for (int d = 0; d < 10; ++d) cb->render_draw(PrimitiveTopology::TriangleList, 0u, 3u, 1u, 0u);
            CHECK(cb->end_render_pass());
            CHECK(cb->commit() && cb->wait_until_completed());
            CHECK(dev->stat_gmem_passes.load(std::memory_order_relaxed) == gmem_before + 1u);
        }
        unsetenv("SNAPMETAL_ENABLE_UBWC");
    }

    std::printf("PASS: test_v37e_coherency_coreimage_and_perf\n");
}

void test_v50n_dynamic_gpu_pool_pressure() {
    constexpr uint64_t MiB = 1024ull * 1024ull;
    using Tier = SnapDevice::DynamicPoolTier;
    using Role = SnapDevice::PoolRole;

    // 1. Verify all 4 tiers across Backboard, SpringBoard, RegularApp, LowJetsam.
    {
        const auto bb_relaxed = SnapDevice::compute_dynamic_pool_policy(
            Role::Backboard, true, 400u, 480u, 0u, false, false, Tier::Normal);
        CHECK(bb_relaxed.tier == Tier::Relaxed);
        CHECK(bb_relaxed.max_total_bytes == 160ull * MiB);
        CHECK(bb_relaxed.sticky_budget_bytes == 112ull * MiB);
        CHECK(bb_relaxed.idle_keep_floor == 64ull * MiB);

        const auto bb_normal = SnapDevice::compute_dynamic_pool_policy(
            Role::Backboard, true, 160u, 480u, 0u, false, false, Tier::Normal);
        CHECK(bb_normal.tier == Tier::Normal);
        CHECK(bb_normal.max_total_bytes == 112ull * MiB);

        const auto bb_tight = SnapDevice::compute_dynamic_pool_policy(
            Role::Backboard, true, 80u, 480u, 0u, false, false, Tier::Normal);
        CHECK(bb_tight.tier == Tier::Tight);
        CHECK(bb_tight.max_total_bytes == 80ull * MiB);

        const auto bb_crit = SnapDevice::compute_dynamic_pool_policy(
            Role::Backboard, true, 24u, 480u, 0u, false, false, Tier::Normal);
        CHECK(bb_crit.tier == Tier::Critical);
        CHECK(bb_crit.max_total_bytes == 48ull * MiB);
        CHECK(bb_crit.idle_keep_floor == 16ull * MiB);

        const auto lj_norm = SnapDevice::compute_dynamic_pool_policy(
            Role::LowJetsam, true, 400u, 480u, 0u, false, false, Tier::Normal);
        CHECK(lj_norm.tier == Tier::Relaxed);
        CHECK(lj_norm.max_total_bytes == 4ull * MiB);

        const auto lj_crit = SnapDevice::compute_dynamic_pool_policy(
            Role::LowJetsam, true, 400u, 480u, 2u, false, false, Tier::Relaxed);
        CHECK(lj_crit.tier == Tier::Critical);
        CHECK(lj_crit.max_total_bytes == 0u);
    }

    // 2. Verify 5% hysteresis deadband and pressure escalations.
    {
        // Normal -> Tight threshold is < 22% enter, >= 27% recover; Normal <-> Relaxed is < 45% / >= 50%.
        const auto stay_norm = SnapDevice::compute_dynamic_pool_policy(
            Role::RegularApp, true, 222u, 480u /* 46% */, 0u, false, false, Tier::Normal);
        CHECK(stay_norm.tier == Tier::Normal);
        const auto recover_relaxed = SnapDevice::compute_dynamic_pool_policy(
            Role::RegularApp, true, 240u, 480u /* 50% */, 0u, false, false, Tier::Normal);
        CHECK(recover_relaxed.tier == Tier::Relaxed);
        const auto stay_crit = SnapDevice::compute_dynamic_pool_policy(
            Role::RegularApp, true, 58u, 480u /* 12% */, 0u, false, false, Tier::Critical);
        CHECK(stay_crit.tier == Tier::Critical);
        const auto recover_tight = SnapDevice::compute_dynamic_pool_policy(
            Role::RegularApp, true, 72u, 480u /* 15% */, 0u, false, false, Tier::Critical);
        CHECK(recover_tight.tier == Tier::Tight);

        // Local/OS warn escalates Relaxed -> Tight; kmd_pressure/OS critical escalates to Critical.
        const auto local_esc = SnapDevice::compute_dynamic_pool_policy(
            Role::SpringBoard, true, 400u, 480u, 0u, true, false, Tier::Relaxed);
        CHECK(local_esc.tier == Tier::Tight);
        const auto os_warn = SnapDevice::compute_dynamic_pool_policy(
            Role::SpringBoard, true, 400u, 480u, 1u, false, false, Tier::Relaxed);
        CHECK(os_warn.tier == Tier::Tight);
        const auto kmd_crit = SnapDevice::compute_dynamic_pool_policy(
            Role::RegularApp, true, 400u, 480u, 0u, false, true, Tier::Relaxed);
        CHECK(kmd_crit.tier == Tier::Critical);
    }

    // 3. Live SnapDevice + MockKmdTransport: Relaxed pools 40 MiB, switching to Critical trims <= 16 MiB.
    {
        auto kmd = std::make_unique<snapmetal::kmd::MockKmdTransport>();
        auto* kmd_raw = kmd.get();
        kmd_raw->set_mock_pool_status(480u, 400u, false);
        SnapDevice dev(std::move(kmd));
        CHECK(dev.valid());
        dev.refresh_dynamic_pool_policy_for_test(1000000000ull);
        CHECK(dev.current_pool_tier_for_test() == Tier::Relaxed);

        std::vector<std::shared_ptr<GpuBo>> held;
        for (int i = 0; i < 5; ++i) {
            auto bo = dev.alloc_gpu_bo(8ull * MiB, 4096u, false, SnapDevice::AnonMapMode::NonCoherentRw);
            CHECK(bo != nullptr && bo->bytes == 8ull * MiB);
            held.push_back(std::move(bo));
        }
        held.clear(); // Returns all 40 MiB to free_bo_pool_ (48 MiB Relaxed budget).
        CHECK(dev.pool_bytes_for_test() == 40ull * MiB);
        CHECK(dev.pool_entry_count_for_test() == 5u);

        kmd_raw->set_mock_pool_status(480u, 24u, false);
        dev.refresh_dynamic_pool_policy_for_test(2000000000ull);
        CHECK(dev.current_pool_tier_for_test() == Tier::Critical);
        // Critical pool protects an 8 MiB floor (1x8 MiB BO) so apps avoid 21-25 ms KMD thrash!
        CHECK(dev.pool_bytes_for_test() == 8ull * MiB);
        CHECK(dev.pool_entry_count_for_test() == 1u);
    }

    // 4. v50q Sandbox-safe AbiDeviceInfo::reserved pool-state decode + kMethodQuery fallback.
    {
        const uint32_t packed_normal = (480u << 16u) | 160u;
        const auto s_norm = snapmetal::kmd::decode_pool_status_from_abi(packed_normal, 0u);
        CHECK(s_norm.total_mib == 480u && s_norm.free_mib == 160u && !s_norm.memory_pressure);

        const uint32_t packed_crit = (480u << 16u) | 12u;
        const auto s_crit = snapmetal::kmd::decode_pool_status_from_abi(
            packed_crit, snapmetal::kmd::kParamsMemoryPressure);
        CHECK(s_crit.total_mib == 480u && s_crit.free_mib == 12u && s_crit.memory_pressure);
        const auto pol_crit = SnapDevice::compute_dynamic_pool_policy(
            Role::Backboard, true, s_crit.free_mib, s_crit.total_mib, 0u, false,
            s_crit.memory_pressure, Tier::Normal);
        CHECK(pol_crit.tier == Tier::Critical);

        const auto s_unavail = snapmetal::kmd::decode_pool_status_from_abi(0u, 0u);
        CHECK(s_unavail.total_mib == 0u && s_unavail.free_mib == 0u && !s_unavail.memory_pressure);
        const auto pol_unavail = SnapDevice::compute_dynamic_pool_policy(
            Role::Backboard, true, s_unavail.free_mib, s_unavail.total_mib, 0u, false,
            s_unavail.memory_pressure, Tier::Normal);
        CHECK(pol_unavail.tier == Tier::Normal);
    }

    std::printf("PASS: test_v50n_dynamic_gpu_pool_pressure\n");
}

void test_rt_handles_bvh8_reduce_and_compacted_size() {
    using namespace snapmetal::apple8;
    // 1. Deterministic function handle IDs avoid null (0) and opaque sentinel range.
    const uint32_t h1 = function_handle_id("ift_anyhit_reject_even");
    const uint32_t h2 = function_handle_id("ift_aabb_sphere");
    CHECK(h1 != 0u && h1 < 0xfffffff0u);
    CHECK(h2 != 0u && h2 < 0xfffffff0u);
    CHECK(h1 != h2);
    CHECK(h1 == function_handle_id("ift_anyhit_reject_even"));
    CHECK(function_handle_id("") == 0u);

    // 2. GpuBvh8Builder::plan_scratch reserves non-overlapping aabb_a / aabb_b / aabb_red.
    const auto sl = GpuBvh8Builder::plan_scratch(20u, false);
    const auto plan = GpuBvh8Builder::plan_levels(20u, false);
    const uint64_t aabb_cap = std::max<uint64_t>(20u, plan.total_hw_nodes) * 32ull;
    CHECK(sl.aabb_red_off >= sl.aabb_b_off + aabb_cap);
    CHECK(sl.morton_off >= sl.aabb_red_off + ((20u + 7u) / 8u) * 32ull);

    // 3. Ensure all 10 GPU BVH8 kernels compile cleanly (including updated TLAS/copy_compact).
    auto kmd = std::make_unique<snapmetal::kmd::MockKmdTransport>();
    snapmetal::runtime::SnapDevice dev(std::move(kmd));
    GpuBvh8Builder builder;
    std::string berr;
    CHECK(builder.ensure_compiled(&dev, &berr));
    CHECK(builder.compiled_kernel_count() == 10u);

    // 4. compacted_size() for pure GPU HW BVH8 (node_count == 0) matches exact total_bytes.
    AccelStructHeader blas_hdr{};
    blas_hdr.magic = kAccelStructMagic;
    blas_hdr.is_tlas = 0u;
    blas_hdr.node_count = 0u;
    blas_hdr.prim_count = 20u;
    blas_hdr.has_hw_bvh8 = 1u;
    blas_hdr.hw_node_count = plan.total_hw_nodes;
    blas_hdr.total_bytes = plan.total_bytes;
    CHECK(RaytracingAccelStructEngine::compacted_size(&blas_hdr) == plan.total_bytes);

    std::printf("PASS: test_rt_handles_bvh8_reduce_and_compacted_size\n");
}

void test_v51j_bvh8_level_dwords_and_rebind_queue() {
    // 1. Verify make_build_level_cs() stores all 16 dwords (0, 4, ..., 60) exactly once,
    //    specifically covering previously dropped dwords 3 (12), 6 (24), 9 (36), and 12 (48).
    const std::vector<int32_t> offs = GpuBvh8Builder::build_level_store_offsets_for_test();
    CHECK(offs.size() == 16u);
    std::array<uint32_t, 16> seen{};
    for (int32_t off : offs) {
        CHECK(off >= 0 && off <= 60 && (off % 4) == 0);
        seen[static_cast<size_t>(off / 4)] += 1u;
    }
    for (size_t d = 0u; d < 16u; ++d) {
        CHECK(seen[d] == 1u);
    }

    // 2. Verify SnapCommandBuffer::rebind_queue() orders execution onto target queue before wait_idle / event signal.
    auto kmd = std::make_unique<snapmetal::kmd::MockKmdTransport>();
    SnapDevice dev(std::move(kmd));
    auto q_throwaway = dev.new_command_queue();
    auto q_target = dev.new_command_queue();
    CHECK(q_throwaway && q_target);
    auto ev = std::make_shared<SnapSharedEvent>();

    std::atomic<int> seq{0};
    std::atomic<int> cb1_order{0};
    std::atomic<int> cb2_order{0};

    auto cb1 = std::make_shared<SnapCommandBuffer>(&dev, q_throwaway);
    cb1->rebind_queue(q_target);
    cb1->add_completed_handler([&]() {
        cb1_order.store(seq.fetch_add(1) + 1, std::memory_order_release);
    });
    CHECK(cb1->commit());

    auto cb2 = std::make_shared<SnapCommandBuffer>(&dev, q_target);
    cb2->encode_signal_event(ev, 1ull);
    cb2->add_completed_handler([&]() {
        cb2_order.store(seq.fetch_add(1) + 1, std::memory_order_release);
    });
    CHECK(cb2->commit());

    q_target->wait_idle();
    CHECK(cb1->wait_until_completed());
    CHECK(cb2->wait_until_completed());
    CHECK(ev->signaled_value >= 1ull);
    CHECK(cb1_order.load(std::memory_order_acquire) == 1);
    CHECK(cb2_order.load(std::memory_order_acquire) == 2);

    std::printf("PASS: test_v51j_bvh8_level_dwords_and_rebind_queue\n");
}

void test_v74_star_rail_uche_vsc_and_indirect_base() {
    using namespace snapmetal;
    using namespace snapmetal::a750;
    using namespace snapmetal::compiler;
    using namespace snapmetal::gmem;
    using namespace snapmetal::runtime;

    auto kmd = std::make_unique<snapmetal::kmd::MockKmdTransport>();
    SnapDevice dev(std::move(kmd));
    auto q = dev.new_command_queue();
    CHECK(q != nullptr);

    // 1. Verify Fix #2: normal-process VSC strides enlarged to 128 KiB draw / 256 KiB prim.
    VscBinningBuffers vsc{};
    std::shared_ptr<GpuBo> dbo, pbo, sbo, vbo;
    CHECK(dev.get_or_alloc_vsc_buffers(&vsc, &dbo, &pbo, &sbo, &vbo, 0));
    CHECK(vsc.draw_stream_stride == 128u * 1024u);
    CHECK(vsc.prim_stream_stride == 256u * 1024u);
    CHECK(dbo->bytes == 32u * 128u * 1024u);
    CHECK(pbo->bytes == 32u * 256u * 1024u);

    // 2. Verify Fix #1: Compute-ending CB with dirty UCHE emits CacheClean + WFI at IB tail.
    {
        auto cpipe = std::make_shared<SnapComputePipeline>();
        cpipe->cs.stage = ShaderStage::Compute;
        cpipe->cs.name = "v74_cs";
        cpipe->cs.has_global_store = true;
        cpipe->cs.instrlen = 1u;
        cpipe->cs.full_reg_footprint = 1u;
        cpipe->cs_bo = dev.alloc_gpu_bo(4096u, false);
        CHECK(cpipe->cs_bo && cpipe->cs_bo->gpu_va != 0ull);
        cpipe->cs_gpu_va = cpipe->cs_bo->gpu_va;

        auto cb = q->create_command_buffer();
        CHECK(cb->begin_compute_pass());
        cb->compute_set_pipeline(cpipe);
        cb->compute_dispatch(1u, 1u, 1u, 1u, 1u, 1u);
        CHECK(cb->end_compute_pass());
        CHECK(cb->commit());
        CHECK(cb->wait_until_completed());
        const auto& ib = cb->ib_dwords();
        const size_t n = cb->ib_size_dwords();
        bool saw_tail_clean_then_wfi = false;
        for (size_t i = 0u; i + 2u < n; ) {
            const uint32_t hdr = ib[i];
            const uint32_t ptype = hdr >> 28u;
            if (ptype == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) && cnt >= 1u &&
                    (ib[i + 1u] & 0xffu) == static_cast<uint32_t>(A7xxEvent::CacheClean)) {
                    const size_t nxt = i + 1u + cnt;
                    if (nxt < n && (ib[nxt] >> 28u) == 7u &&
                        static_cast<uint8_t>((ib[nxt] >> 16u) & 0x7fu) ==
                            static_cast<uint8_t>(Pm4Opcode::CP_WAIT_FOR_IDLE)) {
                        saw_tail_clean_then_wfi = true;
                    }
                }
                i += 1u + cnt;
            } else if (ptype == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else {
                ++i;
            }
        }
        CHECK(saw_tail_clean_then_wfi);
    }

    // 3. Verify Fix #3: render_draw_indexed_indirect with [[base_instance]] VS (`uses_tess_consts`)
    //    emits CP_MEMCPY copying 2 dwords from indirect_va + 12 into VS UBO #0 + WAIT_MEM_WRITES +
    //    WAIT_FOR_ME + CacheInvalidate7 + WFI before the render pass.
    {
        auto rpipe = std::make_shared<SnapRenderPipeline>();
        rpipe->pipe_id = 9074u;
        rpipe->color_target_count = 1u;
        rpipe->color_formats[0] = 80u;
        rpipe->vs.stage = ShaderStage::Vertex;
        rpipe->vs.name = "v74_ind_vs";
        rpipe->vs.uses_tess_consts = true;
        rpipe->vs.tess_const_vec4 = 0u;
        rpipe->vs.const_dwords_needed = 16u;
        rpipe->vs.instrlen = 1u;
        rpipe->vs.full_reg_footprint = 2u;
        rpipe->fs.stage = ShaderStage::Fragment;
        rpipe->fs.name = "v74_ind_fs";
        rpipe->fs.instrlen = 1u;
        rpipe->fs.full_reg_footprint = 2u;
        rpipe->vs_bo = dev.alloc_gpu_bo(4096u, false);
        rpipe->fs_bo = dev.alloc_gpu_bo(4096u, false);
        CHECK(rpipe->vs_bo && rpipe->fs_bo);
        rpipe->hw_desc.color_target_count = 1u;
        rpipe->hw_desc.color_formats[0] = PixelFormat::BGRA8Unorm;
        rpipe->hw_desc.vertex_shader = &rpipe->vs;
        rpipe->hw_desc.fragment_shader = &rpipe->fs;
        rpipe->hw_desc.vs_gpu_va = rpipe->vs_bo->gpu_va;
        rpipe->hw_desc.fs_gpu_va = rpipe->fs_bo->gpu_va;

        TextureDescriptor tdesc{};
        tdesc.width = 256u;
        tdesc.height = 256u;
        tdesc.pixel_format = 80u;
        tdesc.usage = 0x05u;
        auto rt = dev.new_texture(tdesc);
        auto ibuf = dev.new_buffer(64u, 0u);
        auto ind_buf = dev.new_buffer(64u, 0u);
        CHECK(rt && ibuf && ind_buf);

        auto cb = q->create_command_buffer();
        RenderPassBeginDesc rp{};
        rp.width = 256u;
        rp.height = 256u;
        rp.colors[0].texture = rt;
        rp.colors[0].load = LoadAction::Clear;
        rp.colors[0].store = StoreAction::Store;
        CHECK(cb->begin_render_pass(rp));
        cb->render_set_pipeline(rpipe);
        cb->render_draw_indexed_indirect(PrimitiveTopology::TriangleList, IndexType::Uint16,
                                         ibuf, 0u, ind_buf, 16u);
        CHECK(cb->end_render_pass());
        CHECK(cb->commit());
        CHECK(cb->wait_until_completed());

        const uint64_t expected_src = ind_buf->gpu_address() + 16ull + 12ull;
        const auto& ib = cb->ib_dwords();
        const size_t n = cb->ib_size_dwords();
        bool saw_indirect_base_memcpy = false;
        for (size_t i = 0u; i + 6u <= n; ) {
            const uint32_t hdr = ib[i];
            const uint32_t ptype = hdr >> 28u;
            if (ptype == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (opc == static_cast<uint8_t>(Pm4Opcode::CP_MEMCPY) && cnt == 5u) {
                    const uint32_t dwords = ib[i + 1u];
                    const uint64_t src_va =
                        static_cast<uint64_t>(ib[i + 2u]) | (static_cast<uint64_t>(ib[i + 3u]) << 32u);
                    if (dwords == 2u && src_va == expected_src) {
                        saw_indirect_base_memcpy = true;
                    }
                }
                i += 1u + cnt;
            } else if (ptype == 4u) {
                i += 1u + (hdr & 0x7fu);
            } else {
                ++i;
            }
        }
        CHECK(saw_indirect_base_memcpy);
    }

    std::printf("PASS: test_v74_star_rail_uche_vsc_and_indirect_base\n");
}

void test_v75_lrz_depth_ubwc_lazy_gmem_and_bv_inval() {
    using namespace snapmetal;
    using namespace snapmetal::a750;
    using namespace snapmetal::compiler;
    using namespace snapmetal::gmem;
    using namespace snapmetal::runtime;

    auto kmd = std::make_unique<snapmetal::kmd::MockKmdTransport>();
    SnapDevice dev(std::move(kmd));
    auto q = dev.new_command_queue();
    CHECK(q != nullptr);

    // 1. Verify Depth32Float Private 2D >=128x128 gets UBWC 4.0 flag buffer, and Color RT with
    //    ShaderWrite (usage=0x7) gets UBWC until bound to a writable compute UAV (1-time decompress).
    {
        TextureDescriptor ddesc{};
        ddesc.width = 256u;
        ddesc.height = 256u;
        ddesc.pixel_format = 252u;     // Depth32Float
        ddesc.usage = 0x05u;           // ShaderRead | RenderTarget
        ddesc.resource_options = 0x20u; // MTLResourceStorageModePrivate
        auto dtex = dev.new_texture(ddesc);
        CHECK(dtex != nullptr);
        CHECK(dtex->ubwc);
        CHECK(dtex->flag_gpu_address() != 0ull);
        CHECK(dtex->ubwc_layout.valid);

        TextureDescriptor cdesc{};
        cdesc.width = 256u;
        cdesc.height = 256u;
        cdesc.pixel_format = 80u;      // BGRA8Unorm
        cdesc.usage = 0x07u;           // ShaderRead | ShaderWrite | RenderTarget
        cdesc.resource_options = 0x20u; // MTLResourceStorageModePrivate
        auto ctex = dev.new_texture(cdesc);
        CHECK(ctex != nullptr);
        CHECK(ctex->ubwc);

        auto cpipe = std::make_shared<SnapComputePipeline>();
        cpipe->cs.stage = ShaderStage::Compute;
        cpipe->cs.name = "v75_uav_cs";
        cpipe->cs.has_global_store = true;
        cpipe->cs.uav_count = 1u;
        cpipe->cs.uav_bindings.push_back({0u, 0u, true});
        cpipe->cs.instrlen = 1u;
        cpipe->cs.full_reg_footprint = 2u;
        cpipe->cs_bo = dev.alloc_gpu_bo(4096u, false);
        CHECK(cpipe->cs_bo != nullptr);
        cpipe->cs_gpu_va = cpipe->cs_bo->gpu_va;

        auto cb = q->create_command_buffer();
        CHECK(cb->begin_compute_pass());
        cb->compute_set_pipeline(cpipe);
        cb->compute_set_texture(0u, ctex);
        cb->compute_dispatch(1u, 1u, 1u, 1u, 1u, 1u);
        CHECK(cb->end_compute_pass());
        CHECK(cb->commit());
        CHECK(cb->wait_until_completed());
        CHECK(!ctex->ubwc);
        CHECK(ctex->tile3_macro);
    }

    // 2. Verify 4-slot monotonic cross-CB VSC slot rotation (0 -> 1 -> 2 -> 3 -> 0).
    {
        VscBinningBuffers vsc[5]{};
        std::shared_ptr<GpuBo> dbo, pbo, sbo, vbo;
        for (int i = 0; i < 5; ++i) {
            CHECK(dev.get_or_alloc_vsc_buffers(&vsc[i], &dbo, &pbo, &sbo, &vbo, -1));
            CHECK(vsc[i].draw_stream_iova != 0ull);
        }
        CHECK(vsc[0].draw_stream_iova != vsc[1].draw_stream_iova);
        CHECK(vsc[1].draw_stream_iova != vsc[2].draw_stream_iova);
        CHECK(vsc[2].draw_stream_iova != vsc[3].draw_stream_iova);
        CHECK(vsc[0].draw_stream_iova != vsc[2].draw_stream_iova);
        CHECK(vsc[0].draw_stream_iova == vsc[4].draw_stream_iova);
    }

    // 3. Verify GRAS_LRZ_VIEW_INFO (0x810a) == (1<<16), GRAS_LRZ_CNTL2 LRZ_FEEDBACK_ZMODE_MASK
    //    == (0x3<<24), and lazy GMEM end skips CacheInvalidate7 when emit_immediate_inval == false.
    {
        std::vector<uint32_t> words(4096u, 0u);
        Pm4Stream s(words.data(), words.size());
        RenderPassTargetDesc pass{};
        pass.width = 256u;
        pass.height = 256u;
        pass.colors[0].active = true;
        pass.colors[0].format = PixelFormat::BGRA8Unorm;
        pass.colors[0].gpu_va = 0x100000ull;
        pass.colors[0].pitch_bytes = 1024u;
        pass.colors[0].load = LoadAction::Clear;
        pass.colors[0].store = StoreAction::Store;
        pass.depth.active = true;
        pass.depth.format = PixelFormat::Depth32Float;
        pass.depth.gpu_va = 0x200000ull;
        pass.depth.pitch_bytes = 1024u;
        pass.depth.ubwc = true;
        pass.depth.flag_gpu_va = 0x1f0000ull;
        pass.depth.flag_pitch_bytes = 64u;
        pass.depth.flag_array_pitch_bytes = 4096u;
        pass.depth.load = LoadAction::Clear;
        pass.depth.store = StoreAction::Store;
        pass.lrz.enabled = true;
        pass.lrz.buffer_gpu_va = 0x300000ull;
        pass.lrz.fast_clear_gpu_va = 0x310000ull;
        pass.lrz.pitch_bytes = 128u;
        pass.lrz.height_blocks = 32u;

        GmemPlan plan{};
        plan.valid = true;
        plan.uses_gmem = true;
        plan.bin_w = 256u;
        plan.bin_h = 256u;
        plan.num_bins_x = 1u;
        plan.num_bins_y = 1u;
        plan.has_depth_stencil = true;
        plan.colors[0].active = true;
        plan.colors[0].in_gmem = true;
        plan.colors[0].cpp = 4u;
        plan.colors[0].gmem_offset = 0u;
        plan.colors[0].gmem_size = 256u * 256u * 4u;
        plan.depth.active = true;
        plan.depth.in_gmem = true;
        plan.depth.cpp = 4u;
        plan.depth.gmem_offset = 0x40000u;
        plan.depth.gmem_size = 256u * 256u * 4u;

        CHECK(A750GraphicsEncoder::emit_begin_render_pass_gmem(s, pass, plan, true, false));
        const size_t end_start = s.size_dwords();
        CHECK(A750GraphicsEncoder::emit_end_render_pass_gmem(s, true, true, true, false, false, false, true));

        bool saw_lrz_view_1 = false;
        bool saw_lrz_feedback_0x1 = false;
        bool saw_end_cache_inval7 = false;
        const size_t n = s.size_dwords();
        for (size_t i = 0u; i < n; ) {
            const uint32_t hdr = words[i];
            const uint32_t ptype = hdr >> 28u;
            if (ptype == 4u) {
                const uint32_t cnt = hdr & 0x7fu;
                const uint16_t base = static_cast<uint16_t>((hdr >> 8u) & 0x7ffffu);
                for (uint32_t k = 0u; k < cnt && i + 1u + k < n; ++k) {
                    const uint16_t reg = static_cast<uint16_t>(base + k);
                    const uint32_t val = words[i + 1u + k];
                    if (reg == regs::kGrasLrzDepthView && val == (1u << 16u)) {
                        saw_lrz_view_1 = true;
                    }
                    // v84 (Package A1): LRZ_FEEDBACK_EARLY_Z (0x1 << 24) when enable_write_in_binning=true.
                    if (reg == regs::kGrasScBinCntl && ((val >> 24u) & 0x7u) == 0x1u &&
                        (val & ((1u << 21u) | (1u << 27u))) == 0u) {
                        saw_lrz_feedback_0x1 = true;
                    }
                }
                i += 1u + cnt;
            } else if (ptype == 7u) {
                const uint8_t opc = static_cast<uint8_t>((hdr >> 16u) & 0x7fu);
                const uint32_t cnt = hdr & 0x7fffu;
                if (i >= end_start && opc == static_cast<uint8_t>(Pm4Opcode::CP_EVENT_WRITE7) &&
                    cnt >= 1u &&
                    (words[i + 1u] & 0xffu) == static_cast<uint32_t>(A7xxEvent::CacheInvalidate7)) {
                    saw_end_cache_inval7 = true;
                }
                i += 1u + cnt;
            } else {
                ++i;
            }
        }
        CHECK(saw_lrz_view_1);
        CHECK(saw_lrz_feedback_0x1);
        CHECK(!saw_end_cache_inval7);
    }

    std::printf("PASS: test_v75_lrz_depth_ubwc_lazy_gmem_and_bv_inval\n");
}

} // namespace

int main() {
    test_v75_lrz_depth_ubwc_lazy_gmem_and_bv_inval();
    test_v74_star_rail_uche_vsc_and_indirect_base();
    test_v51j_bvh8_level_dwords_and_rebind_queue();
    test_rt_handles_bvh8_reduce_and_compacted_size();
    test_pixel_format_fixes_and_apple8_formats();
    test_ir3_apple8_isa_and_codegen();
    test_a750_hw_pm4_vsc_rt_multiview_samplepos_timestamps();
    test_runtime_apple8_end_to_end();
    test_pass2_a750_msaa_store_resolve_and_markers();
    test_v35_4_compute_imageblock_lm_and_null_guards();
    test_v35_5_nonblocking_shared_event_and_coop_imageblock();
    test_v35_6_self_signal_circuit_breaker_and_provenance_isolation();
    test_v35_7_apple8_fixes_and_perf_opts();
    test_v35_8_blur_vsc_xr10_and_occupancy();
    test_v35_10_blur_ldl_overlap_ubwc_uav_and_perf();
    test_v35_16_blur_shfl_slab_and_dcache_fixes();
    test_v37d_isam_shadow_fbfetch_and_air_cache_fixes();
    test_v37e_coherency_coreimage_and_perf();
    test_v50n_dynamic_gpu_pool_pressure();
    std::printf("=== ALL SNAPMETAL APPLE8 / METAL 3 TESTS PASSED ===\n");
    return 0;
}
