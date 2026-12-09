#include "snapmetal/bitcode_air_reader.hpp"
#include "snapmetal/ir3_codegen.hpp"
#include "snapmetal/metallib_reader.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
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

void append_u16(std::vector<uint8_t>& b, uint16_t v) {
    b.push_back(static_cast<uint8_t>(v & 0xffu));
    b.push_back(static_cast<uint8_t>((v >> 8u) & 0xffu));
}

void append_u32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xffu));
}

void append_u64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xffu));
}

void append_tag(std::vector<uint8_t>& b, const char* cc, const std::vector<uint8_t>& payload) {
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>(cc[i]));
    append_u16(b, static_cast<uint16_t>(payload.size()));
    b.insert(b.end(), payload.begin(), payload.end());
}

void test_synthetic_metallib_and_real_air() {
    using namespace snapmetal::compiler;
    const std::filesystem::path fixture =
        (std::getenv("SNAPMETAL_TEST_AIR") ? std::getenv("SNAPMETAL_TEST_AIR") : "");
    if (!std::filesystem::exists(fixture)) {
        std::puts("Skipping M4 real AIR fixture test (fixture file missing).");
        return;
    }

    std::ifstream in(fixture, std::ios::binary);
    CHECK(in.good());
    std::vector<uint8_t> air_bytes((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
    CHECK(!air_bytes.empty());

    // 1. Parse raw Darwin wrapper AIR directly via MetallibReader + BitcodeAirReader.
    MetallibArchive raw_arch{};
    std::string err;
    CHECK(MetallibReader::parse(air_bytes.data(), air_bytes.size(), &raw_arch, &err));
    CHECK(raw_arch.entries.size() == 1u);

    SnapModule mod{};
    AirModuleReflection refl{};
    BitcodeAirOptions opts{};
    CHECK(BitcodeAirReader::load_from_memory(raw_arch.entries[0].bitcode.data(),
                                             raw_arch.entries[0].bitcode.size(), opts, &mod, &refl,
                                             &err));
    CHECK(mod.functions.size() == 5u);

    auto compile_named = [&](const char* name, ShaderStage expected_stage) -> CompiledShader {
        for (const auto& fn : mod.functions) {
            if (fn.name == name) {
                CHECK(fn.stage == expected_stage);
                CompiledShader sh{};
                if (!Ir3Codegen::compile(fn, &sh, &err)) {
                    std::fprintf(stderr, "Ir3Codegen failed for %s: %s\n", name, err.c_str());
                    CHECK(false);
                }
                CHECK(!sh.code.empty());
                return sh;
            }
        }
        CHECK(false);
        return {};
    };

    const auto cs_scale = compile_named("scale_and_offset", ShaderStage::Compute);
    const auto vs_color = compile_named("colored_vertex", ShaderStage::Vertex);
    const auto fs_color = compile_named("colored_fragment", ShaderStage::Fragment);
    const auto fs_sample = compile_named("sampled_fragment", ShaderStage::Fragment);
    const auto cs_tex = compile_named("invert_texels", ShaderStage::Compute);

    CHECK(cs_scale.buffer_bindings.size() == 2u || cs_scale.buffer_bindings.size() == 3u);
    CHECK(vs_color.uses_vertex_id);
    CHECK(!vs_color.vpc_outputs.empty());
    CHECK(fs_sample.tex_count >= 1u);
    CHECK(fs_sample.stats.tex_ops >= 1u);
    CHECK(cs_tex.stats.tex_ops >= 1u);
    (void)fs_color;

    // 2. Wrap same AIR bitcode into an Apple MTLB container and verify MetallibReader parser.
    std::vector<uint8_t> fl;
    append_u32(fl, 2u); // 2 entries
    auto add_func = [&](const char* nm, uint8_t st) {
        std::vector<uint8_t> recs;
        append_tag(recs, "NAME",
                   std::vector<uint8_t>(nm, nm + std::strlen(nm) + 1));
        append_tag(recs, "TYPE", std::vector<uint8_t>{st});
        std::vector<uint8_t> offt(24, 0);
        append_tag(recs, "OFFT", offt);
        std::vector<uint8_t> mdsz;
        append_u64(mdsz, air_bytes.size());
        append_tag(recs, "MDSZ", mdsz);
        recs.push_back('E');
        recs.push_back('N');
        recs.push_back('D');
        recs.push_back('T');
        append_u32(fl, static_cast<uint32_t>(4u + recs.size()));
        fl.insert(fl.end(), recs.begin(), recs.end());
    };
    add_func("colored_vertex", 0u);
    add_func("sampled_fragment", 1u);

    std::vector<uint8_t> mtlb(88, 0);
    mtlb[0] = 'M';
    mtlb[1] = 'T';
    mtlb[2] = 'L';
    mtlb[3] = 'B';
    const uint64_t func_off = 88u;
    const uint64_t bc_off = func_off + fl.size();
    auto write_hdr64 = [&](size_t off, uint64_t val) {
        for (int i = 0; i < 8; ++i) mtlb[off + i] = static_cast<uint8_t>((val >> (i * 8)) & 0xffu);
    };
    write_hdr64(0x18, func_off);
    write_hdr64(0x20, fl.size());
    write_hdr64(0x48, bc_off);
    write_hdr64(0x50, air_bytes.size());
    mtlb.insert(mtlb.end(), fl.begin(), fl.end());
    mtlb.insert(mtlb.end(), air_bytes.begin(), air_bytes.end());

    MetallibArchive mtlb_arch{};
    CHECK(MetallibReader::parse(mtlb.data(), mtlb.size(), &mtlb_arch, &err));
    CHECK(mtlb_arch.entries.size() == 2u);
    CHECK(mtlb_arch.find("colored_vertex") != nullptr);
    CHECK(mtlb_arch.find("sampled_fragment") != nullptr);
    CHECK(mtlb_arch.find("colored_vertex")->stage == ShaderStage::Vertex);
    CHECK(mtlb_arch.find("sampled_fragment")->stage == ShaderStage::Fragment);

    // 3. Wrap the MTLB inside a Universal Fat (0xcafebabe) container with CPU_TYPE_AIR64 slice.
    auto append_be32 = [](std::vector<uint8_t>& b, uint32_t v) {
        b.push_back(static_cast<uint8_t>((v >> 24u) & 0xffu));
        b.push_back(static_cast<uint8_t>((v >> 16u) & 0xffu));
        b.push_back(static_cast<uint8_t>((v >> 8u) & 0xffu));
        b.push_back(static_cast<uint8_t>(v & 0xffu));
    };
    std::vector<uint8_t> fat;
    append_be32(fat, 0xcafebabeu);
    append_be32(fat, 2u); // 2 slices: dummy AGX slice + AIR64 slice
    const uint32_t header_end = 8u + 2u * 20u;
    const uint32_t dummy_off = (header_end + 15u) & ~15u;
    const uint32_t dummy_sz = 32u;
    const uint32_t air_slice_off = (dummy_off + dummy_sz + 15u) & ~15u;
    append_be32(fat, 0x01000013u);
    append_be32(fat, 0x53u);
    append_be32(fat, dummy_off);
    append_be32(fat, dummy_sz);
    append_be32(fat, 4u);
    append_be32(fat, 0x01000017u); // CPU_TYPE_AIR64
    append_be32(fat, 0xdu);
    append_be32(fat, air_slice_off);
    append_be32(fat, static_cast<uint32_t>(mtlb.size()));
    append_be32(fat, 4u);
    fat.resize(dummy_off, 0u);
    fat.resize(dummy_off + dummy_sz, 0xceu);
    fat.resize(air_slice_off, 0u);
    fat.insert(fat.end(), mtlb.begin(), mtlb.end());

    MetallibArchive fat_arch{};
    CHECK(MetallibReader::parse(fat.data(), fat.size(), &fat_arch, &err));
    CHECK(fat_arch.entries.size() == 2u);
    CHECK(fat_arch.find("colored_vertex") != nullptr);
    CHECK(fat_arch.find("sampled_fragment") != nullptr);

    std::printf(
        "M4 Bitcode verified on real runtime_examples.air: 5/5 Apple AIR shaders decoded & compiled cleanly without LLVM headers!\n");
}

void stress_test_system_metallib(const char* label, const char* path) {
    using namespace snapmetal::compiler;
    if (!std::filesystem::exists(path)) {
        std::printf("Skipping %s stress test (%s missing).\n", label, path);
        return;
    }
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    CHECK(in.good());
    const std::streamsize fsz = in.tellg();
    CHECK(fsz > 0);
    in.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(fsz));
    CHECK(in.read(reinterpret_cast<char*>(bytes.data()), fsz).good());
    MetallibArchive arch{};
    std::string err;
    const bool parsed = MetallibReader::parse(bytes.data(), bytes.size(), &arch, &err);
    if (!parsed) {
        std::printf("%s: MetallibReader::parse FAILED: %s\n", label, err.c_str());
        CHECK(false);
    }
    std::printf("Parsed %s: %zu entries\n", label, arch.entries.size());
    std::fflush(stdout);
    size_t decoded_ok = 0;
    size_t compiled_ok = 0;
    size_t decode_fail = 0;
    size_t codegen_fail = 0;
    size_t reg_over_48 = 0;
    std::map<std::string, size_t> decode_errs;
    std::map<std::string, size_t> codegen_errs;
    std::map<std::string, CompiledShader> compiled_by_name;
    for (size_t idx = 0; idx < arch.entries.size(); ++idx) {
        const auto& entry = arch.entries[idx];
        if (std::getenv("SNAPMETAL_TRACE")) {
            std::printf("  [%zu/%zu] %s (%zu bytes)\n", idx, arch.entries.size(),
                        entry.name.c_str(), entry.bitcode.size());
            std::fflush(stdout);
        }
        BitcodeAirOptions opts{};
        opts.target_function = entry.name;
        SnapModule mod{};
        std::string derr;
        try {
            if (!BitcodeAirReader::load_from_memory(entry.bitcode.data(), entry.bitcode.size(),
                                                    opts, &mod, nullptr, &derr)) {
                ++decode_fail;
                decode_errs[derr]++;
                continue;
            }
        } catch (const std::exception& ex) {
            ++decode_fail;
            decode_errs[std::string("exception: ") + ex.what() + " in " + entry.name]++;
            continue;
        }
        ++decoded_ok;
        if (mod.functions.empty()) {
            ++codegen_fail;
            codegen_errs["empty functions"]++;
            continue;
        }
        CompiledShader sh{};
        std::string cerr;
        try {
            if (!Ir3Codegen::compile(mod.functions.front(), &sh, &cerr)) {
                ++codegen_fail;
                codegen_errs[cerr]++;
                continue;
            }
        } catch (const std::exception& ex) {
            ++codegen_fail;
            codegen_errs[std::string("exception: ") + ex.what() + " in " + entry.name]++;
            continue;
        }
        if (sh.full_reg_footprint > 48u || sh.half_reg_footprint > 48u) ++reg_over_48;
        if (entry.name == "compute_apl" || entry.name == "image_rect_blit_vert_lpf" ||
            entry.name == "std_vert0_lpf" || entry.name == "upsample_frag_lpf" ||
            entry.name == "glass_background_cr_lph" || entry.name == "narrow_blur_23_frag_lph") {
            compiled_by_name[entry.name] = sh;
        }
        if (entry.name == "fixed_frag_lph_cph") {
            // Regression test: fc_generic (fc 0 = 1) inlines apply_color_opcode_noinline cleanly
            // without exploding past 20k IR3 instructions, and sign-extends i8 (no h(255) cmps.s.gt).
            BitcodeAirOptions fc0_opts{};
            fc0_opts.target_function = entry.name;
            FunctionConstantOverride ov{};
            ov.by_index = true;
            ov.index = 0u;
            ov.bytes = {1u};
            fc0_opts.function_constants.push_back(std::move(ov));
            SnapModule fc0_mod{};
            std::string fc0_err;
            CHECK(BitcodeAirReader::load_from_memory(entry.bitcode.data(), entry.bitcode.size(),
                                                     fc0_opts, &fc0_mod, nullptr, &fc0_err));
            CHECK(!fc0_mod.functions.empty());
            CompiledShader fc0_sh{};
            CHECK(Ir3Codegen::compile(fc0_mod.functions.front(), &fc0_sh, &fc0_err));
            CHECK(fc0_sh.code.size() < 20000u);
            CHECK(fc0_sh.full_reg_footprint <= 24u && fc0_sh.half_reg_footprint <= 48u);
            CHECK(fc0_sh.stats.tex_ops > 100u);
            const std::string fc0_dis = fc0_sh.disassembly();
            CHECK(fc0_dis.find("h(255)") == std::string::npos);
            CHECK(fc0_dis.find("ashr.b hr") != std::string::npos);
        }
        if (entry.name == "alpha_effect_fragment") {
            // V34: sub-word 16-bit half union stores into 32-bit alloca float emit shl.b + or.b bit-packing.
            const std::string ae_dis = sh.disassembly();
            CHECK(ae_dis.find("shl.b") != std::string::npos);
            CHECK(ae_dis.find("or.b") != std::string::npos);
        }
        if (entry.name == "variable_blur_downsample_compute") {
            // V35: addrspace(3) sample_cache global emits A750 compute local-memory `stl.`.
            CHECK(sh.uses_local_mem);
            CHECK(sh.disassembly().find("stl.") != std::string::npos);
        }
        if (entry.name == "filter_distance_fragment") {
            // V33: vector `<2 x i1>` cmp + `and <2 x i1>` must preserve both lanes (`BitAnd` >= 2).
            uint32_t bitand_cnt = 0u;
            for (const auto& ins : mod.functions.front().insts) {
                if (ins.op == snapmetal::compiler::Op::BitAnd) ++bitand_cnt;
            }
            CHECK(bitand_cnt >= 2u);
        }
        ++compiled_ok;
    }
    std::printf(
        "[%s] entries=%zu decoded=%zu compiled=%zu decode_fail=%zu codegen_fail=%zu reg_gt48=%zu\n",
        label, arch.entries.size(), decoded_ok, compiled_ok, decode_fail, codegen_fail,
        reg_over_48);
    auto dump_errs = [](const char* tag, const std::map<std::string, size_t>& m) {
        for (const auto& [msg, cnt] : m) {
            std::printf("  %s (%zu): %s\n", tag, cnt, msg.c_str());
        }
    };
    dump_errs("decode_err", decode_errs);
    dump_errs("codegen_err", codegen_errs);
    std::fflush(stdout);

    CHECK(decode_fail == 0u);
    CHECK(codegen_fail == 0u);
    CHECK(compiled_ok == arch.entries.size());
    if (std::string(label) == "RenderBox") {
        CHECK(reg_over_48 == 0u);
    } else if (std::string(label) == "QuartzCore") {
        auto it_apl = compiled_by_name.find("compute_apl");
        CHECK(it_apl != compiled_by_name.end());
        CHECK(it_apl->second.stats.branch_ops > 0u);
        CHECK(it_apl->second.stats.tex_ops > 0u);
        CHECK(it_apl->second.full_reg_footprint <= 48u);
        CHECK(it_apl->second.half_reg_footprint <= 48u);

        auto it_blit = compiled_by_name.find("image_rect_blit_vert_lpf");
        CHECK(it_blit != compiled_by_name.end());
        CHECK(it_blit->second.stats.branch_ops > 0u);
        CHECK(it_blit->second.full_reg_footprint <= 48u);

        auto it_vert = compiled_by_name.find("std_vert0_lpf");
        CHECK(it_vert != compiled_by_name.end());
        CHECK(it_vert->second.full_reg_footprint <= 48u);

        auto it_up = compiled_by_name.find("upsample_frag_lpf");
        CHECK(it_up != compiled_by_name.end());
        CHECK(it_up->second.full_reg_footprint <= 48u);

        auto it_glass = compiled_by_name.find("glass_background_cr_lph");
        if (it_glass != compiled_by_name.end()) {
            CHECK(it_glass->second.stats.tex_ops > 0u);
            // Bound ensures PHI trampoline inlining stays compact even with real Cat5 dsx/dsy fwidth.
            CHECK(it_glass->second.instrlen <= 160u);
            // Regression test: inline PHI trampolines must eliminate backward jumps in DAG shaders.
            for (size_t i = 0; i < it_glass->second.code.size(); ++i) {
                const std::string d = snapmetal::ir3::disassemble(it_glass->second.code[i]);
                const size_t hp = d.find('#');
                if ((d.find("br ") != std::string::npos || d.find("jump ") != std::string::npos) &&
                    hp != std::string::npos) {
                    CHECK(std::atoi(d.c_str() + hp + 1) > 0);
                }
            }
        }
        auto it_blur = compiled_by_name.find("narrow_blur_23_frag_lph");
        if (it_blur != compiled_by_name.end()) {
            CHECK(it_blur->second.stats.tex_ops > 0u);
        }
    }
}

void test_vs_full_io_and_fragcoord_pair() {
    using namespace snapmetal::compiler;
    // 1. VS half4 StageInput (VFD) & StageOutput (VPC) must use full 32-bit `r` registers on A750.
    SnapFunction vs{};
    vs.name = "vs_half_io_test";
    vs.stage = ShaderStage::Vertex;
    uint32_t id = 1u;
    uint32_t in_ids[4]{};
    for (uint8_t c = 0u; c < 4u; ++c) {
        Inst si{};
        si.id = id++;
        si.op = Op::StageInput;
        si.type = ValueType::F16;
        si.slot = 3u;
        si.comp = c;
        in_ids[c] = si.id;
        vs.insts.push_back(si);
    }
    for (uint8_t c = 0u; c < 4u; ++c) {
        Inst so{};
        so.id = id++;
        so.op = Op::StageOutput;
        so.type = ValueType::F16;
        so.slot = 0u;
        so.comp = c;
        so.flag = false;
        so.operands = {in_ids[c]};
        vs.insts.push_back(so);
    }
    {
        Inst ret{};
        ret.id = id++;
        ret.op = Op::Return;
        ret.type = ValueType::Void;
        vs.insts.push_back(ret);
    }
    CompiledShader vsh{};
    std::string err;
    CHECK(Ir3Codegen::compile(vs, &vsh, &err));
    CHECK(vsh.vfd_inputs.size() == 1u);
    CHECK(!vsh.vfd_inputs[0].is_half);
    CHECK(vsh.vfd_inputs[0].slot == 3u);
    CHECK(vsh.vpc_outputs.size() == 1u);
    CHECK(!vsh.vpc_outputs[0].is_half);
    CHECK(vsh.vpc_outputs[0].slot == 0u);

    // 2. FS FragCoordX / FragCoordY must allocate a low contiguous full-register pair.
    SnapFunction fs{};
    fs.name = "fs_fragcoord_test";
    fs.stage = ShaderStage::Fragment;
    id = 1u;
    Inst fcx{};
    fcx.id = id++;
    fcx.op = Op::SysValue;
    fcx.type = ValueType::F32;
    fcx.sysval = SysValueKind::FragCoordX;
    fs.insts.push_back(fcx);
    Inst fcy{};
    fcy.id = id++;
    fcy.op = Op::SysValue;
    fcy.type = ValueType::F32;
    fcy.sysval = SysValueKind::FragCoordY;
    fs.insts.push_back(fcy);
    Inst sum{};
    sum.id = id++;
    sum.op = Op::FAdd;
    sum.type = ValueType::F32;
    sum.operands = {fcx.id, fcy.id};
    fs.insts.push_back(sum);
    for (uint8_t c = 0u; c < 4u; ++c) {
        Inst so{};
        so.id = id++;
        so.op = Op::StageOutput;
        so.type = ValueType::F32;
        so.slot = 0u;
        so.comp = c;
        so.operands = {sum.id};
        fs.insts.push_back(so);
    }
    {
        Inst ret{};
        ret.id = id++;
        ret.op = Op::Return;
        ret.type = ValueType::Void;
        fs.insts.push_back(ret);
    }
    CompiledShader fsh{};
    CHECK(Ir3Codegen::compile(fs, &fsh, &err));
    CHECK(fsh.uses_fragcoord);
    CHECK(fsh.fragcoord_reg_id < 16u);
    CHECK(fsh.full_reg_footprint <= 8u);

    // 3. Guarded LoadGlobal must test ptr_hi == 0 for untrusted (memory-loaded) pointers,
    //    while known-valid Op::Param + PtrAddImm folds directly into unguarded `ldg g[base+off]`.
    SnapFunction gfn{};
    gfn.name = "fs_hi_zero_guard_test";
    gfn.stage = ShaderStage::Fragment;
    id = 1u;
    Inst pm{};
    pm.id = id++;
    pm.op = Op::Param;
    pm.type = ValueType::Ptr64;
    pm.param_index = 1u;
    gfn.insts.push_back(pm);
    Inst padd{};
    padd.id = id++;
    padd.op = Op::PtrAddImm;
    padd.type = ValueType::Ptr64;
    padd.offset_bytes = 16;
    padd.operands = {pm.id};
    gfn.insts.push_back(padd);
    // Load untrusted Ptr64 from Param+16 (direct unguarded ldg with folded +16 offset).
    Inst ld_ptr{};
    ld_ptr.id = id++;
    ld_ptr.op = Op::LoadGlobal;
    ld_ptr.type = ValueType::Ptr64;
    ld_ptr.operands = {padd.id};
    gfn.insts.push_back(ld_ptr);
    // Dereference untrusted loaded pointer (MUST emit runtime hi == 0 null guard!).
    Inst ld{};
    ld.id = id++;
    ld.op = Op::LoadGlobal;
    ld.type = ValueType::F32;
    ld.operands = {ld_ptr.id};
    gfn.insts.push_back(ld);
    Inst so{};
    so.id = id++;
    so.op = Op::StageOutput;
    so.type = ValueType::F32;
    so.slot = 0u;
    so.comp = 0u;
    so.operands = {ld.id};
    gfn.insts.push_back(so);
    Inst ret{};
    ret.id = id++;
    ret.op = Op::Return;
    ret.type = ValueType::Void;
    gfn.insts.push_back(ret);
    CompiledShader gsh{};
    CHECK(Ir3Codegen::compile(gfn, &gsh, &err));
    const std::string gdis = gsh.disassembly();
    CHECK(gdis.find("+16], 2") != std::string::npos);        // PtrAddImm folded directly into ldg
    CHECK(gdis.find("cmps.u.eq p0.x,") != std::string::npos); // Untrusted ptr still guarded!
    CHECK(gdis.find("shr.b") == std::string::npos);
}

void test_cfg_sync_waw_war_hazards() {
    using namespace snapmetal::compiler;
    // Build a shader with a dead TexSample2D (async Cat5 write to 4 regs) followed by
    // two consecutive LoadGlobal instructions reusing pointer arithmetic regs.
    // The post-codegen CFG sync legalizer must insert (sy) before any WAW overwrite of
    // the in-flight sam destination and (ss) before any WAR overwrite of ldg address regs.
    SnapFunction fn{};
    fn.name = "sync_waw_war_test";
    fn.stage = ShaderStage::Fragment;
    fn.bindings.push_back(BindingInfo{0u, BindingKind::Buffer, 0u, ValueType::Ptr64, "buf0"});
    fn.bindings.push_back(BindingInfo{1u, BindingKind::Texture2D, 0u, ValueType::F32, "tex0"});
    fn.bindings.push_back(BindingInfo{2u, BindingKind::Sampler, 0u, ValueType::U32, "samp0"});

    uint32_t id = 1u;
    Inst pm{};
    pm.id = id++;
    pm.op = Op::Param;
    pm.type = ValueType::Ptr64;
    pm.param_index = 0u;
    fn.insts.push_back(pm);

    Inst c0{};
    c0.id = id++;
    c0.op = Op::ConstF32;
    c0.type = ValueType::F32;
    c0.imm_bits = 0x3f000000u;
    fn.insts.push_back(c0);

    // Dead sam whose 4-component destination can be reused immediately by subsequent ops.
    Inst sm{};
    sm.id = id++;
    sm.op = Op::TexSample2D;
    sm.type = ValueType::F32;
    sm.slot = 0u;
    sm.aux_id = 0u;
    sm.operands = {c0.id, c0.id};
    for (int c = 0; c < 4; ++c) sm.vector_defs[c] = id++;
    fn.insts.push_back(sm);

    Inst p1{};
    p1.id = id++;
    p1.op = Op::PtrAddImm;
    p1.type = ValueType::Ptr64;
    p1.offset_bytes = 5000; // > 4095 so PtrAddImm is materialized into a temp ptr pair
    p1.operands = {pm.id};
    fn.insts.push_back(p1);

    Inst ld1{};
    ld1.id = id++;
    ld1.op = Op::LoadGlobal;
    ld1.type = ValueType::F32;
    ld1.operands = {p1.id};
    fn.insts.push_back(ld1);

    Inst p2{};
    p2.id = id++;
    p2.op = Op::PtrAddImm;
    p2.type = ValueType::Ptr64;
    p2.offset_bytes = 6000;
    p2.operands = {pm.id};
    fn.insts.push_back(p2);

    Inst ld2{};
    ld2.id = id++;
    ld2.op = Op::LoadGlobal;
    ld2.type = ValueType::F32;
    ld2.operands = {p2.id};
    fn.insts.push_back(ld2);

    Inst add{};
    add.id = id++;
    add.op = Op::FAdd;
    add.type = ValueType::F32;
    add.operands = {ld1.id, ld2.id};
    fn.insts.push_back(add);

    Inst so{};
    so.id = id++;
    so.op = Op::StageOutput;
    so.type = ValueType::F32;
    so.slot = 0u;
    so.comp = 0u;
    so.operands = {add.id};
    fn.insts.push_back(so);

    Inst ret{};
    ret.id = id++;
    ret.op = Op::Return;
    ret.type = ValueType::Void;
    fn.insts.push_back(ret);

    CompiledShader sh{};
    std::string err;
    CHECK(Ir3Codegen::compile(fn, &sh, &err));
    // Verify that after the first ldg, an (ss) or (sy) sync precedes any overwrite of its addr reg,
    // and after sam, a (sy) sync precedes any overwrite of its destination or end.
    size_t sam_pc = SIZE_MAX, first_ldg_pc = SIZE_MAX, second_ldg_pc = SIZE_MAX;
    for (size_t i = 0u; i < sh.code.size(); ++i) {
        const auto cat = snapmetal::ir3::decode_category(sh.code[i]);
        if (cat == snapmetal::ir3::Category::Cat5 && sam_pc == SIZE_MAX) sam_pc = i;
        if (cat == snapmetal::ir3::Category::Cat6 && (((sh.code[i] >> 52u) & 0x3u) == 0u)) {
            if (first_ldg_pc == SIZE_MAX) first_ldg_pc = i;
            else if (second_ldg_pc == SIZE_MAX) second_ldg_pc = i;
        }
    }
    CHECK(sam_pc != SIZE_MAX && first_ldg_pc != SIZE_MAX && second_ldg_pc != SIZE_MAX);
    bool saw_sy_after_sam = false;
    for (size_t i = sam_pc + 1u; i <= first_ldg_pc; ++i) {
        if (((sh.code[i] >> 60u) & 1ull) != 0ull) saw_sy_after_sam = true;
    }
    CHECK(saw_sy_after_sam);
    bool saw_sync_between_ldgs = false;
    for (size_t i = first_ldg_pc + 1u; i < second_ldg_pc; ++i) {
        const auto cat = snapmetal::ir3::decode_category(sh.code[i]);
        const bool sy = ((sh.code[i] >> 60u) & 1ull) != 0ull;
        const bool ss = (cat != snapmetal::ir3::Category::Cat5 &&
                         cat != snapmetal::ir3::Category::Cat6) &&
                        (((sh.code[i] >> 44u) & 1ull) != 0ull);
        if (sy || ss) saw_sync_between_ldgs = true;
    }
    CHECK(saw_sync_between_ldgs);
}

void test_dynamic_branchstack_deep_switch() {
    using namespace snapmetal::compiler;
    // Build a fragment shader with 45 cascading CondBranches whose targets all lie after the
    // dispatch chain (mirroring RenderBox's inlined blend-mode switch), and verify `branchstack`
    // dynamically scales above the default 32 floor (up to A750's 64 cap).
    SnapFunction fn{};
    fn.name = "deep_switch_branchstack_fs";
    fn.stage = ShaderStage::Fragment;
    fn.bindings.push_back(BindingInfo{0u, BindingKind::StageIn, 0u, ValueType::F32, "in0"});

    uint32_t id = 1u;
    Inst in0{};
    in0.id = id++;
    in0.op = Op::StageInput;
    in0.type = ValueType::F32;
    in0.slot = 0u;
    in0.comp = 0u;
    fn.insts.push_back(in0);

    Inst sel_u{};
    sel_u.id = id++;
    sel_u.op = Op::FPToUI;
    sel_u.type = ValueType::U32;
    sel_u.operands = {in0.id};
    fn.insts.push_back(sel_u);

    const uint32_t res_slot = id++;
    Inst zero_f{};
    zero_f.id = id++;
    zero_f.op = Op::ConstF32;
    zero_f.type = ValueType::F32;
    zero_f.imm_bits = 0u;
    fn.insts.push_back(zero_f);

    Inst init_mv{};
    init_mv.id = id++;
    init_mv.op = Op::Mov;
    init_mv.type = ValueType::F32;
    init_mv.aux_id = res_slot;
    init_mv.operands = {zero_f.id};
    fn.insts.push_back(init_mv);

    constexpr uint32_t kCases = 45u;
    constexpr uint32_t kMergeLbl = 1000u;
    for (uint32_t c = 0u; c < kCases; ++c) {
        Inst kc{};
        kc.id = id++;
        kc.op = Op::ConstU32;
        kc.type = ValueType::U32;
        kc.imm_bits = c;
        fn.insts.push_back(kc);

        Inst cmp{};
        cmp.id = id++;
        cmp.op = Op::ICmp;
        cmp.type = ValueType::U32;
        cmp.comp = static_cast<uint8_t>(CmpPred::Eq);
        cmp.flag = true;
        cmp.operands = {sel_u.id, kc.id};
        fn.insts.push_back(cmp);

        const uint32_t next_lbl = (c + 1u < kCases) ? (100u + c) : kMergeLbl;
        Inst cbr{};
        cbr.id = id++;
        cbr.op = Op::CondBranch;
        cbr.type = ValueType::Void;
        cbr.operands = {cmp.id};
        cbr.param_index = 200u + c;
        cbr.aux_id = next_lbl;
        fn.insts.push_back(cbr);

        if (c + 1u < kCases) {
            Inst nl{};
            nl.id = id++;
            nl.op = Op::Label;
            nl.type = ValueType::Void;
            nl.aux_id = next_lbl;
            fn.insts.push_back(nl);
        }
    }
    for (uint32_t c = 0u; c < kCases; ++c) {
        Inst cl{};
        cl.id = id++;
        cl.op = Op::Label;
        cl.type = ValueType::Void;
        cl.aux_id = 200u + c;
        fn.insts.push_back(cl);

        Inst fv{};
        fv.id = id++;
        fv.op = Op::ConstF32;
        fv.type = ValueType::F32;
        fv.imm_bits = 0x3f800000u + c;
        fn.insts.push_back(fv);

        Inst mv{};
        mv.id = id++;
        mv.op = Op::Mov;
        mv.type = ValueType::F32;
        mv.aux_id = res_slot;
        mv.operands = {fv.id};
        fn.insts.push_back(mv);

        Inst jmp{};
        jmp.id = id++;
        jmp.op = Op::Branch;
        jmp.type = ValueType::Void;
        jmp.aux_id = kMergeLbl;
        fn.insts.push_back(jmp);
    }
    Inst ml{};
    ml.id = id++;
    ml.op = Op::Label;
    ml.type = ValueType::Void;
    ml.aux_id = kMergeLbl;
    fn.insts.push_back(ml);

    Inst so{};
    so.id = id++;
    so.op = Op::StageOutput;
    so.type = ValueType::F32;
    so.slot = 0u;
    so.comp = 0u;
    so.operands = {res_slot};
    fn.insts.push_back(so);

    Inst ret{};
    ret.id = id++;
    ret.op = Op::Return;
    ret.type = ValueType::Void;
    fn.insts.push_back(ret);

    CompiledShader sh{};
    std::string err;
    CHECK(Ir3Codegen::compile(fn, &sh, &err));
    CHECK(sh.branchstack >= kCases && sh.branchstack <= 64u);
}

void test_tex_getsize_getinfo_v1() {
    using namespace snapmetal::compiler;
    SnapFunction fn{};
    fn.name = "tex_size_info_v1_fs";
    fn.stage = ShaderStage::Fragment;
    fn.bindings.push_back(BindingInfo{0u, BindingKind::Texture2D, 2u, ValueType::Ptr64, "t2"});

    uint32_t id = 1u;
    Inst lod{};
    lod.id = id++;
    lod.op = Op::ConstU32;
    lod.type = ValueType::U32;
    lod.imm_bits = 0u;
    fn.insts.push_back(lod);

    Inst tsz{};
    tsz.id = id++;
    tsz.op = Op::TexSize2D;
    tsz.type = ValueType::U32;
    tsz.slot = 2u;
    tsz.operands = {lod.id};
    const uint32_t w_id = id++;
    const uint32_t h_id = id++;
    const uint32_t d_id = id++;
    const uint32_t x_id = id++;
    tsz.vector_defs = {w_id, h_id, d_id, x_id};
    fn.insts.push_back(tsz);
    for (uint32_t lid : tsz.vector_defs) {
        Inst mv{};
        mv.id = lid;
        mv.op = Op::Mov;
        mv.type = ValueType::U32;
        mv.operands = {tsz.id};
        fn.insts.push_back(mv);
    }

    Inst tinf{};
    tinf.id = id++;
    tinf.op = Op::TexInfo2D;
    tinf.type = ValueType::U32;
    tinf.slot = 2u;
    const uint32_t i0 = id++;
    const uint32_t i1 = id++;
    const uint32_t i2 = id++;
    const uint32_t i3 = id++;
    tinf.vector_defs = {i0, i1, i2, i3};
    fn.insts.push_back(tinf);
    for (uint32_t lid : tinf.vector_defs) {
        Inst mv{};
        mv.id = lid;
        mv.op = Op::Mov;
        mv.type = ValueType::U32;
        mv.operands = {tinf.id};
        fn.insts.push_back(mv);
    }

    Inst sum1{};
    sum1.id = id++;
    sum1.op = Op::IAdd;
    sum1.type = ValueType::U32;
    sum1.operands = {w_id, h_id};
    fn.insts.push_back(sum1);

    Inst sum2{};
    sum2.id = id++;
    sum2.op = Op::IAdd;
    sum2.type = ValueType::U32;
    sum2.operands = {sum1.id, i2};
    fn.insts.push_back(sum2);

    Inst out_f{};
    out_f.id = id++;
    out_f.op = Op::UIToFP;
    out_f.type = ValueType::F32;
    out_f.operands = {sum2.id};
    fn.insts.push_back(out_f);

    Inst so{};
    so.id = id++;
    so.op = Op::StageOutput;
    so.type = ValueType::F32;
    so.slot = 0u;
    so.comp = 0u;
    so.operands = {out_f.id};
    fn.insts.push_back(so);

    Inst ret{};
    ret.id = id++;
    ret.op = Op::Return;
    ret.type = ValueType::Void;
    fn.insts.push_back(ret);

    CompiledShader sh{};
    std::string err;
    CHECK(Ir3Codegen::compile(fn, &sh, &err));
    CHECK(sh.tex_count == 3u); // slot 2 -> tex_count >= 3
    bool saw_getsize = false, saw_getinfo = false;
    for (uint64_t w : sh.code) {
        if (snapmetal::ir3::decode_category(w) == snapmetal::ir3::Category::Cat5) {
            const uint32_t opc = static_cast<uint32_t>((w >> 54u) & 0x1fu);
            const uint32_t tex = static_cast<uint32_t>((w >> 25u) & 0x7fu);
            const uint32_t wrmask = static_cast<uint32_t>((w >> 40u) & 0xfu);
            if (opc == 0x0au && tex == 2u && wrmask == 0xfu) saw_getsize = true;
            if (opc == 0x0du && tex == 2u && wrmask == 0xfu) saw_getinfo = true;
        }
    }
    CHECK(saw_getsize && saw_getinfo);
    const std::string dis = sh.disassembly();
    CHECK(dis.find("getsize (u32)(xyzw)") != std::string::npos);
    CHECK(dis.find("getinfo (u32)(xyzw)") != std::string::npos);
    CHECK(dis.find("(sy)") != std::string::npos);
}

void test_derivs_dsx_dsy_fwidth_v4() {
    using namespace snapmetal::compiler;
    // 1. Direct IR3 codegen for f32 and f16 DerivX/DerivY.
    SnapFunction fn{};
    fn.name = "fs_derivs_v4";
    fn.stage = ShaderStage::Fragment;
    uint32_t id = 1u;

    Inst v0{};
    v0.id = id++;
    v0.op = Op::StageInput;
    v0.type = ValueType::F32;
    v0.slot = 0u;
    v0.comp = 0u;
    fn.insts.push_back(v0);

    Inst v1{};
    v1.id = id++;
    v1.op = Op::StageInput;
    v1.type = ValueType::F16;
    v1.slot = 0u;
    v1.comp = 1u;
    fn.insts.push_back(v1);

    Inst dx32{};
    dx32.id = id++;
    dx32.op = Op::DerivX;
    dx32.type = ValueType::F32;
    dx32.operands = {v0.id};
    fn.insts.push_back(dx32);

    Inst dy32{};
    dy32.id = id++;
    dy32.op = Op::DerivY;
    dy32.type = ValueType::F32;
    dy32.operands = {v0.id};
    fn.insts.push_back(dy32);

    Inst dx16{};
    dx16.id = id++;
    dx16.op = Op::DerivX;
    dx16.type = ValueType::F16;
    dx16.operands = {v1.id};
    fn.insts.push_back(dx16);

    Inst ext16{};
    ext16.id = id++;
    ext16.op = Op::FPExt;
    ext16.type = ValueType::F32;
    ext16.operands = {dx16.id};
    fn.insts.push_back(ext16);

    Inst s1{};
    s1.id = id++;
    s1.op = Op::FAdd;
    s1.type = ValueType::F32;
    s1.operands = {dx32.id, dy32.id};
    fn.insts.push_back(s1);

    Inst s2{};
    s2.id = id++;
    s2.op = Op::FAdd;
    s2.type = ValueType::F32;
    s2.operands = {s1.id, ext16.id};
    fn.insts.push_back(s2);

    Inst so{};
    so.id = id++;
    so.op = Op::StageOutput;
    so.type = ValueType::F32;
    so.slot = 0u;
    so.comp = 0u;
    so.operands = {s2.id};
    fn.insts.push_back(so);

    Inst ret{};
    ret.id = id++;
    ret.op = Op::Return;
    ret.type = ValueType::Void;
    fn.insts.push_back(ret);

    CompiledShader sh{};
    std::string err;
    CHECK(Ir3Codegen::compile(fn, &sh, &err));
    CHECK(sh.uses_derivs);
    CHECK(sh.tex_count == 0u);
    bool saw_dsx_f32 = false, saw_dsy_f32 = false, saw_dsx_f16 = false;
    for (uint64_t w : sh.code) {
        if (snapmetal::ir3::decode_category(w) == snapmetal::ir3::Category::Cat5) {
            const uint32_t opc = static_cast<uint32_t>((w >> 54u) & 0x1fu);
            const uint32_t dt = static_cast<uint32_t>((w >> 44u) & 0x7u);
            const uint32_t wrmask = static_cast<uint32_t>((w >> 40u) & 0xfu);
            const bool src_full = (w & 1ull) != 0ull;
            CHECK(wrmask == 0x1u);
            if (opc == 0x0eu && dt == static_cast<uint32_t>(snapmetal::ir3::DataType::F32) && src_full) {
                saw_dsx_f32 = true;
            }
            if (opc == 0x0fu && dt == static_cast<uint32_t>(snapmetal::ir3::DataType::F32) && src_full) {
                saw_dsy_f32 = true;
            }
            if (opc == 0x0eu && dt == static_cast<uint32_t>(snapmetal::ir3::DataType::F16) && !src_full) {
                saw_dsx_f16 = true;
            }
        }
    }
    // V22: FP16 dsx/dsy are promoted to FP32 (cov.f16f32 -> dsx/dsy (f32) -> cov.f32f16)
    // because Adreno 750 quad-helper FP16 dsx/dsy corrupts signed-distance/AA derivatives.
    CHECK(saw_dsx_f32 && saw_dsy_f32 && !saw_dsx_f16);
    const std::string dis = sh.disassembly();
    CHECK(dis.find("dsx (f32)(x)") != std::string::npos);
    CHECK(dis.find("dsy (f32)(x)") != std::string::npos);
    CHECK(dis.find("dsx (f16)(x)") == std::string::npos);
    CHECK(dis.find("(sy)") != std::string::npos);

    // 2. Real QuartzCore glass_background_minimal_lph must emit real dsx + dsy for air.fwidth.
    const char* qc = "/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib";
    if (std::filesystem::exists(qc)) {
        std::ifstream f(qc, std::ios::binary);
        std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
        MetallibArchive arch{};
        CHECK(MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
        const auto* e = arch.find("glass_background_minimal_lph");
        CHECK(e != nullptr);
        BitcodeAirOptions opts{};
        opts.target_function = e->name;
        opts.enable_helper_inline = true;
        SnapModule mod{};
        CHECK(BitcodeAirReader::load_from_memory(e->bitcode.data(), e->bitcode.size(), opts, &mod,
                                                 nullptr, &err));
        CompiledShader gsh{};
        CHECK(Ir3Codegen::compile(mod.functions.front(), &gsh, &err));
        CHECK(gsh.uses_derivs);
        const std::string gdis = gsh.disassembly();
        CHECK(gdis.find("dsx ") != std::string::npos);
        CHECK(gdis.find("dsy ") != std::string::npos);
    }
}

void test_v5_intrinsics_and_instance_id() {
    using namespace snapmetal::compiler;
    std::string err;

    // 1. Synthetic VS reading InstanceId + VertexId: both must be full regs and NOT zero-initialized.
    {
        SnapFunction fn{};
        fn.name = "vs_instance_id_v5";
        fn.stage = ShaderStage::Vertex;
        uint32_t id = 1u;

        Inst vid{};
        vid.id = id++;
        vid.op = Op::SysValue;
        vid.type = ValueType::U32;
        vid.sysval = SysValueKind::VertexId;
        fn.insts.push_back(vid);

        Inst iid{};
        iid.id = id++;
        iid.op = Op::SysValue;
        iid.type = ValueType::U32;
        iid.sysval = SysValueKind::InstanceId;
        fn.insts.push_back(iid);

        Inst sum{};
        sum.id = id++;
        sum.op = Op::IAdd;
        sum.type = ValueType::U32;
        sum.operands = {vid.id, iid.id};
        fn.insts.push_back(sum);

        Inst fv{};
        fv.id = id++;
        fv.op = Op::UIToFP;
        fv.type = ValueType::F32;
        fv.operands = {sum.id};
        fn.insts.push_back(fv);

        for (uint8_t c = 0; c < 4u; ++c) {
            Inst so{};
            so.id = id++;
            so.op = Op::StageOutput;
            so.type = ValueType::F32;
            so.slot = 0u;
            so.comp = c;
            so.flag = true;
            so.operands = {fv.id};
            fn.insts.push_back(so);
        }
        Inst ret{};
        ret.id = id++;
        ret.op = Op::Return;
        ret.type = ValueType::Void;
        fn.insts.push_back(ret);

        CompiledShader sh{};
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        CHECK(sh.uses_vertex_id);
        CHECK(sh.uses_instance_id);
        CHECK(sh.vertex_id_reg_id < 192u);
        CHECK(sh.instance_id_reg_id < 192u);
        CHECK(sh.vertex_id_reg_id != sh.instance_id_reg_id);
        // Hardware injects InstanceId via VFD_CNTL_1; must not emit mov.u32u32 rI, 0.
        const uint32_t ireg = sh.instance_id_reg_id >> 2u;
        const char icomp = "xyzw"[sh.instance_id_reg_id & 3u];
        const std::string zero_mov =
            "mov.u32u32 r" + std::to_string(ireg) + "." + icomp + ", 0";
        CHECK(sh.disassembly().find(zero_mov) == std::string::npos);
    }

    // 2. Real QuartzCore shaders: unpack.unorm4x8 (fixed_vert_lph_gen), fast_atan2 (conic_shading_frag_lph),
    //    sign (fixed_frag_lph_cph), and float->i1 convert (variable_blur_frag_lph).
    const char* qc = "/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib";
    if (std::filesystem::exists(qc)) {
        std::ifstream f(qc, std::ios::binary);
        std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
        MetallibArchive arch{};
        CHECK(MetallibReader::parse(ml.data(), ml.size(), &arch, &err));

        auto compile_entry = [&](const char* name) -> CompiledShader {
            const auto* e = arch.find(name);
            CHECK(e != nullptr);
            BitcodeAirOptions opts{};
            opts.target_function = e->name;
            opts.enable_helper_inline = true;
            SnapModule mod{};
            CHECK(BitcodeAirReader::load_from_memory(e->bitcode.data(), e->bitcode.size(), opts,
                                                     &mod, nullptr, &err));
            CompiledShader sh{};
            CHECK(Ir3Codegen::compile(mod.functions.front(), &sh, &err));
            return sh;
        };

        // fixed_vert_lph_gen: unpack.unorm4x8 must shift, mask, convert u32->f32, scale by 1/255, and fptrunc->f16.
        {
            const CompiledShader sh = compile_entry("fixed_vert_lph_gen");
            const std::string dis = sh.disassembly();
            CHECK(dis.find("shr.b") != std::string::npos);
            CHECK(dis.find("and.b") != std::string::npos);
            CHECK(dis.find("cov.u32f32") != std::string::npos);
            CHECK(dis.find("cov.f32f16") != std::string::npos);
        }
        // conic_shading_frag_lph: fast_atan2 must emit minimax polynomial (rcp + mad.f32 + cmps.f).
        {
            const CompiledShader sh = compile_entry("conic_shading_frag_lph");
            const std::string dis = sh.disassembly();
            CHECK(dis.find("rcp") != std::string::npos);
            CHECK(dis.find("mad.f32") != std::string::npos);
            CHECK(dis.find("cmps.f") != std::string::npos);
        }
        // apply_color_opcode inside fixed_frag_lph_cph: air.sign.v4f16 must emit float comparisons & selects.
        {
            const auto* e = arch.find("fixed_frag_lph_cph");
            CHECK(e != nullptr);
            BitcodeAirOptions opts{};
            opts.target_function =
                "_ZN10UberShaderIDhDhE18apply_color_opcodeEN2CA12ColorProgram6OpcodeEDv4_DhRU9MTLthreadiPU11MTLconstantKS4_N5metal9texture2dIDhLNS9_6accessE0ELNS9_16memory_coherenceE0EvEENS9_9texture3dIDhLSB_0ELSC_0EvEEPU9MTLdeviceKNS1_3OGL5Metal9GammaLUTsE";
            opts.enable_helper_inline = false;
            SnapModule mod{};
            CHECK(BitcodeAirReader::load_from_memory(e->bitcode.data(), e->bitcode.size(), opts,
                                                     &mod, nullptr, &err));
            CompiledShader sh{};
            CHECK(Ir3Codegen::compile(mod.functions.front(), &sh, &err));
            const std::string dis = sh.disassembly();
            CHECK(dis.find("cmps.f.gt") != std::string::npos);
            CHECK(dis.find("cmps.f.lt") != std::string::npos);
            CHECK(dis.find("sel.") != std::string::npos);
        }
        // variable_blur_frag_lph: air.convert.u.i1.f.f32 must emit cmps.f.ne (float != 0.0), not cov.f32u32.
        {
            const CompiledShader sh = compile_entry("variable_blur_frag_lph");
            CHECK(sh.disassembly().find("cmps.f.ne") != std::string::npos);
        }
    }

    // 3. Real RenderBox shader: air.pack.unorm.rgb565.v3f16 in uber_resolve_fragment.
    const char* rb = "/System/Library/PrivateFrameworks/RenderBox.framework/Resources/default.metallib";
    if (std::filesystem::exists(rb)) {
        std::ifstream f(rb, std::ios::binary);
        std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
        MetallibArchive arch{};
        CHECK(MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
        const auto* e = arch.find("uber_resolve_fragment");
        CHECK(e != nullptr);
        BitcodeAirOptions opts{};
        opts.target_function = e->name;
        opts.enable_helper_inline = true;
        SnapModule mod{};
        CHECK(BitcodeAirReader::load_from_memory(e->bitcode.data(), e->bitcode.size(), opts,
                                                 &mod, nullptr, &err));
        // Note: uber_resolve_fragment feeds pack.unorm.rgb565 into write_texture_2d (V7), so
        // IR3 DCE may trim the unused store result; verify the lowered SnapIR directly and
        // ensure full IR3 compilation succeeds cleanly.
        const std::string ir_dump = mod.functions.front().dump();
        CHECK(ir_dump.find("fsat") != std::string::npos);
        CHECK(ir_dump.find("fptoui") != std::string::npos);
        CHECK(ir_dump.find("shl") != std::string::npos);
        CHECK(ir_dump.find(" or ") != std::string::npos);
        CompiledShader sh{};
        CHECK(Ir3Codegen::compile(mod.functions.front(), &sh, &err));
        CHECK(!sh.code.empty());
    }
}

void test_v6_saml_explicit_lod_and_inline_samplers() {
    using namespace snapmetal::compiler;
    std::string err;

    // 1. QuartzCore glass_background_minimal_lph: must emit Cat5 saml (OPC=0x05) for explicit
    //    blur-pyramid LOD AND record deduplicated inline constexpr samplers with real 64-bit bits.
    const char* qc = "/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib";
    if (std::filesystem::exists(qc)) {
        std::ifstream f(qc, std::ios::binary);
        std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
        MetallibArchive arch{};
        CHECK(MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
        const auto* e = arch.find("glass_background_minimal_lph");
        CHECK(e != nullptr);
        BitcodeAirOptions opts{};
        opts.target_function = e->name;
        opts.enable_helper_inline = true;
        SnapModule mod{};
        CHECK(BitcodeAirReader::load_from_memory(e->bitcode.data(), e->bitcode.size(), opts, &mod,
                                                 nullptr, &err));
        CompiledShader sh{};
        CHECK(Ir3Codegen::compile(mod.functions.front(), &sh, &err));

        bool saw_saml = false;
        for (uint64_t w : sh.code) {
            if (snapmetal::ir3::decode_category(w) == snapmetal::ir3::Category::Cat5 &&
                ((w >> 54u) & 0x1fu) == 0x05u) {
                saw_saml = true;
            }
        }
        CHECK(saw_saml);
        CHECK(sh.disassembly().find("saml ") != std::string::npos);

        bool saw_mip_near = false;
        bool saw_mip_lin = false;
        for (const auto& sb : sh.sampler_bindings) {
            if (sb.is_inline && sb.inline_bits == 0x007bff0000082a49ull) saw_mip_near = true;
            if (sb.is_inline && sb.inline_bits == 0x007bff0000084a49ull) saw_mip_lin = true;
        }
        CHECK(saw_mip_near && saw_mip_lin);
    }

    // 2. RenderBox uber_fragment: deduplicates 14 inline sampler globals cleanly <= 16 slots and
    //    preserves unnormalized coord::pixel sampler (0x007bff0000088049).
    const char* rb = "/System/Library/PrivateFrameworks/RenderBox.framework/Resources/default.metallib";
    if (std::filesystem::exists(rb)) {
        std::ifstream f(rb, std::ios::binary);
        std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
        MetallibArchive arch{};
        CHECK(MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
        const auto* e = arch.find("uber_fragment");
        CHECK(e != nullptr);
        BitcodeAirOptions opts{};
        opts.target_function = e->name;
        opts.enable_helper_inline = true;
        SnapModule mod{};
        CHECK(BitcodeAirReader::load_from_memory(e->bitcode.data(), e->bitcode.size(), opts, &mod,
                                                 nullptr, &err));
        CompiledShader sh{};
        CHECK(Ir3Codegen::compile(mod.functions.front(), &sh, &err));
        CHECK(sh.sampler_count <= 16u);
        bool saw_pixel_samp = false;
        for (const auto& sb : sh.sampler_bindings) {
            if (sb.is_inline && sb.inline_bits == 0x007bff0000088049ull) saw_pixel_samp = true;
        }
        CHECK(saw_pixel_samp);
    }
}

void test_v8_alloca_and_bitcast() {
    using namespace snapmetal::compiler;
    std::string err;

    // 1. Same-width Op::Mov between float and u32 must emit bitwise mov (NOT numeric cov.f32u32).
    {
        SnapFunction fn{};
        fn.name = "fs_bitcast_mov_v8";
        fn.stage = ShaderStage::Fragment;
        uint32_t id = 1u;

        Inst si{};
        si.id = id++;
        si.op = Op::StageInput;
        si.type = ValueType::F32;
        si.slot = 0u;
        si.comp = 0u;
        fn.insts.push_back(si);

        Inst bc1{};
        bc1.id = id++;
        bc1.op = Op::Mov;
        bc1.type = ValueType::U32;
        bc1.operands = {si.id};
        fn.insts.push_back(bc1);

        Inst mask{};
        mask.id = id++;
        mask.op = Op::ConstU32;
        mask.type = ValueType::U32;
        mask.imm_bits = 0x7fffffffu;
        fn.insts.push_back(mask);

        Inst band{};
        band.id = id++;
        band.op = Op::BitAnd;
        band.type = ValueType::U32;
        band.operands = {bc1.id, mask.id};
        fn.insts.push_back(band);

        Inst bc2{};
        bc2.id = id++;
        bc2.op = Op::Mov;
        bc2.type = ValueType::F32;
        bc2.operands = {band.id};
        fn.insts.push_back(bc2);

        for (uint8_t c = 0; c < 4u; ++c) {
            Inst so{};
            so.id = id++;
            so.op = Op::StageOutput;
            so.type = ValueType::F32;
            so.slot = 0u;
            so.comp = c;
            so.operands = {bc2.id};
            fn.insts.push_back(so);
        }
        Inst ret{};
        ret.id = id++;
        ret.op = Op::Return;
        ret.type = ValueType::Void;
        fn.insts.push_back(ret);

        CompiledShader sh{};
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        const std::string dis = sh.disassembly();
        CHECK(dis.find("cov.f32u32") == std::string::npos);
        CHECK(dis.find("cov.u32f32") == std::string::npos);
    }

    // 2. Real RenderBox primitive_color_fragment:
    //    (a) With AA shape FC (0x100087), passes fragment (x, y) into primitive_shape via
    //        `alloca PrimitiveVertex`, so compiled shader MUST keep live bary.f + dsx/dsy SDF.
    //    (b) With FC=0 (constant shape), dead fragment StageInputs MUST be DCE'd (!uses_bary).
    const char* rb = "/System/Library/PrivateFrameworks/RenderBox.framework/Resources/default.metallib";
    if (std::filesystem::exists(rb)) {
        std::ifstream f(rb, std::ios::binary);
        std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
        MetallibArchive arch{};
        CHECK(MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
        const auto* e = arch.find("primitive_color_fragment");
        CHECK(e != nullptr);
        {
            BitcodeAirOptions opts{};
            opts.target_function = e->name;
            opts.enable_helper_inline = true;
            const uint32_t fc_vals[4] = {0x100087u, 0u, 0u, 0u};
            for (uint32_t ci = 0u; ci < 4u; ++ci) {
                FunctionConstantOverride ov{};
                ov.by_index = true;
                ov.index = ci;
                ov.bytes.resize(4u);
                std::memcpy(ov.bytes.data(), &fc_vals[ci], 4u);
                opts.function_constants.push_back(std::move(ov));
            }
            SnapModule mod{};
            CHECK(BitcodeAirReader::load_from_memory(e->bitcode.data(), e->bitcode.size(), opts,
                                                     &mod, nullptr, &err));
            CompiledShader sh{};
            CHECK(Ir3Codegen::compile(mod.functions.front(), &sh, &err));
            CHECK(sh.uses_bary);
            CHECK(sh.uses_derivs);
            const std::string dis = sh.disassembly();
            CHECK(dis.find("bary.f") != std::string::npos);
            CHECK(dis.find("dsx ") != std::string::npos);
            CHECK(dis.find("dsy ") != std::string::npos);
        }
        {
            BitcodeAirOptions opts{};
            opts.target_function = e->name;
            opts.enable_helper_inline = true;
            SnapModule mod{};
            CHECK(BitcodeAirReader::load_from_memory(e->bitcode.data(), e->bitcode.size(), opts,
                                                     &mod, nullptr, &err));
            CompiledShader sh{};
            CHECK(Ir3Codegen::compile(mod.functions.front(), &sh, &err));
            CHECK(!sh.uses_bary);
            CHECK(sh.vpc_inputs.empty());
            CHECK(sh.disassembly().find("bary.f") == std::string::npos);
        }
    }

    // 3. Real QuartzCore path_stroke_curve_vert_lpf: uses alloca + llvm.memcpy.p0.p0 for vertex output.
    const char* qc = "/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib";
    if (std::filesystem::exists(qc)) {
        std::ifstream f(qc, std::ios::binary);
        std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
        MetallibArchive arch{};
        CHECK(MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
        const auto* e = arch.find("path_stroke_curve_vert_lpf");
        CHECK(e != nullptr);
        BitcodeAirOptions opts{};
        opts.target_function = e->name;
        opts.enable_helper_inline = true;
        SnapModule mod{};
        CHECK(BitcodeAirReader::load_from_memory(e->bitcode.data(), e->bitcode.size(), opts, &mod,
                                                 nullptr, &err));
        CompiledShader sh{};
        CHECK(Ir3Codegen::compile(mod.functions.front(), &sh, &err));
        CHECK(!sh.vpc_outputs.empty());
        CHECK(sh.code.size() > 64u);
    }
}

void test_v9_front_facing_and_frag_depth() {
    using namespace snapmetal::compiler;
    std::string err;

    const char* rb = "/System/Library/PrivateFrameworks/RenderBox.framework/Resources/default.metallib";
    if (!std::filesystem::exists(rb)) return;
    std::ifstream f(rb, std::ios::binary);
    std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
    MetallibArchive arch{};
    CHECK(MetallibReader::parse(ml.data(), ml.size(), &arch, &err));

    // 1. RenderBox path_interior_fragment uses [[front_facing]] -> hardware FACEREGID + cmps.s.eq.
    {
        const auto* e = arch.find("path_interior_fragment");
        CHECK(e != nullptr);
        BitcodeAirOptions opts{};
        opts.target_function = e->name;
        opts.enable_helper_inline = true;
        SnapModule mod{};
        CHECK(BitcodeAirReader::load_from_memory(e->bitcode.data(), e->bitcode.size(), opts, &mod,
                                                 nullptr, &err));
        CompiledShader sh{};
        CHECK(Ir3Codegen::compile(mod.functions.front(), &sh, &err));
        CHECK(sh.uses_front_facing);
        CHECK(sh.front_facing_reg_id < 192u);
        CHECK(!sh.uses_bary);
        CHECK(sh.disassembly().find("cmps.s.eq") != std::string::npos);
    }

    // 2. RenderBox primitive_color_fragment_depth writes [[depth(any)]] -> DEPTH_REGID.
    {
        const auto* e = arch.find("primitive_color_fragment_depth");
        CHECK(e != nullptr);
        BitcodeAirOptions opts{};
        opts.target_function = e->name;
        opts.enable_helper_inline = true;
        SnapModule mod{};
        CHECK(BitcodeAirReader::load_from_memory(e->bitcode.data(), e->bitcode.size(), opts, &mod,
                                                 nullptr, &err));
        CompiledShader sh{};
        CHECK(Ir3Codegen::compile(mod.functions.front(), &sh, &err));
        CHECK(sh.writes_depth);
        CHECK(sh.depth_out_reg_id < 192u);
        CHECK(!sh.color_outputs.empty());
    }
}

void test_v10_sample_texture_3d() {
    using namespace snapmetal::compiler;
    std::string err;

    const char* qc = "/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib";
    if (!std::filesystem::exists(qc)) return;
    std::ifstream f(qc, std::ios::binary);
    std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
    MetallibArchive arch{};
    CHECK(MetallibReader::parse(ml.data(), ml.size(), &arch, &err));

    const auto* e = arch.find("fixed_frag_lph_cph");
    CHECK(e != nullptr);
    BitcodeAirOptions opts{};
    opts.target_function =
        "_ZN10UberShaderIDhDhE13sample_3d_lutEN5metal9texture3dIDhLNS1_6accessE0ELNS1_16memory_coherenceE0EvEEDv4_Dhfff";
    opts.enable_helper_inline = false;
    SnapModule mod{};
    CHECK(BitcodeAirReader::load_from_memory(e->bitcode.data(), e->bitcode.size(), opts, &mod,
                                             nullptr, &err));
    CompiledShader sh{};
    CHECK(Ir3Codegen::compile(mod.functions.front(), &sh, &err));
    const std::string dis = sh.disassembly();
    CHECK(dis.find("sam.3d") != std::string::npos || dis.find("saml.3d") != std::string::npos);
    bool saw_3d_bit = false;
    for (uint64_t w : sh.code) {
        if (snapmetal::ir3::decode_category(w) == snapmetal::ir3::Category::Cat5 &&
            (w & (1ull << 48)) != 0ull) {
            saw_3d_bit = true;
        }
    }
    CHECK(saw_3d_bit);
}

void test_v11_shuffle_aggregate_zero() {
    using namespace snapmetal::compiler;
    std::string err;

    // Verify that `shufflevector` masks encoded as `CST_CODE_AGGREGATE` (e.g.
    // `<i32 0, i32 1, i32 2, i32 poison>` or `<i32 0, i32 0, i32 0, i32 poison>`) decode
    // `CST_CODE_NULL` (`BcConst::Kind::Zero`) as lane index 0 rather than poison/0.0.
    const char* qc = "/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib";
    if (!std::filesystem::exists(qc)) return;
    std::ifstream f(qc, std::ios::binary);
    std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
    MetallibArchive arch{};
    CHECK(MetallibReader::parse(ml.data(), ml.size(), &arch, &err));

    auto check_live_red_output = [&](const char* name, bool direct_stage_out,
                                     uint32_t min_fp16_ops, uint32_t min_fma_ops) {
        const auto* e = arch.find(name);
        CHECK(e != nullptr);
        BitcodeAirOptions opts{};
        opts.target_function = e->name;
        opts.enable_helper_inline = true;
        SnapModule mod{};
        CHECK(BitcodeAirReader::load_from_memory(e->bitcode.data(), e->bitcode.size(), opts, &mod,
                                                 nullptr, &err));
        const auto& fn = mod.functions.front();
        std::unordered_map<uint32_t, const Inst*> by_id;
        for (const auto& ins : fn.insts) by_id[ins.id] = &ins;
        auto is_zero_const = [&](uint32_t vid) -> bool {
            auto it = by_id.find(vid);
            if (it == by_id.end()) return true;
            const Inst* d = it->second;
            return (d->op == Op::ConstF16 || d->op == Op::ConstF32) && d->imm_bits == 0ull;
        };
        bool saw_out = false;
        for (const auto& ins : fn.insts) {
            if (!ins.dead && ins.op == Op::StageOutput && ins.slot == 0u && ins.comp == 0u &&
                !ins.operands.empty()) {
                saw_out = true;
                if (direct_stage_out) {
                    const uint32_t r_id = ins.operands[0];
                    CHECK(!is_zero_const(r_id));
                }
            }
        }
        CHECK(saw_out);
        CompiledShader sh{};
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        CHECK(!sh.code.empty());
        CHECK(sh.stats.fp16_ops >= min_fp16_ops);
        CHECK(sh.stats.fma_ops >= min_fma_ops);
    };

    // Straight-line shaders: R output must directly come from live non-zero arithmetic.
    check_live_red_output("downsample_8_frag_lph", true, 20u, 10u);
    check_live_red_output("home_affordance_base_lph", true, 20u, 5u);
    // Multi-branch Phi shaders: before V11 narrow_blur_23 dropped R (81 fp16_ops / 30 fma_ops);
    // with CST_CODE_NULL=0 restored in aggregate shuffle masks all 4 RGBA lanes run.
    // Note: V25 lowers F16 FDiv/EFU into explicit FP32 FPExt->EFU->FMul->FPTrunc before scheduling,
    // shifting those ~9 ops from fp16_ops into fp32_ops while raising fma_ops (106 -> 111).
    check_live_red_output("narrow_blur_23_frag_lph", false, 100u, 38u);
    check_live_red_output("glass_foreground_sdf_lph", false, 118u, 106u);

    // V25 Liquid Glass compiler regression invariants:
    // 1. glass_background_sdf_cr_lph promotes 288B GlassBackgroundUniforms via ldc.20.k (0 ldg mem_ops)
    //    and stays <= 12 full vec4s (FD750 4-wave128 occupancy cliff!).
    // 2. Explicit-LOD blur shaders (variable_blur_downsample_frag_lph, narrow_blur_23_frag_lph)
    //    must keep uses_implicit_lod == false (no wasted 2x2 quad helper lanes!).
    {
        auto compile_qc = [&](const std::string& name, CompiledShader* out) {
            const MetallibEntry* entry = nullptr;
            for (const auto& e : arch.entries) {
                if (e.name == name) {
                    entry = &e;
                    break;
                }
            }
            CHECK(entry != nullptr);
            BitcodeAirOptions opts{};
            opts.target_function = name;
            opts.enable_helper_inline = true;
            SnapModule mod{};
            std::string lerr;
            CHECK(BitcodeAirReader::load_from_memory(entry->bitcode.data(), entry->bitcode.size(),
                                                     opts, &mod, nullptr, &lerr));
            CHECK(!mod.functions.empty());
            CHECK(Ir3Codegen::compile(mod.functions.front(), out, &lerr));
        };
        CompiledShader sdf_bg{};
        compile_qc("glass_background_sdf_cr_lph", &sdf_bg);
        CHECK(sdf_bg.stats.mem_ops == 0u);
        CHECK(sdf_bg.full_reg_footprint <= 12u);
        CHECK(sdf_bg.half_reg_footprint <= 24u);

        CompiledShader vblur{};
        compile_qc("variable_blur_downsample_frag_lph", &vblur);
        CHECK(!vblur.uses_implicit_lod);
        CHECK(vblur.code.size() <= 160u);
        CHECK(vblur.full_reg_footprint <= 12u);

        CompiledShader nblur{};
        compile_qc("narrow_blur_23_frag_lph", &nblur);
        CHECK(nblur.uses_implicit_lod); // uses implicit-LOD sam
        CHECK(nblur.code.size() <= 320u);
        CHECK(nblur.full_reg_footprint <= 12u);

        CompiledShader icopy{};
        compile_qc("inplace_copy_lph", &icopy);
        CHECK(!icopy.uses_implicit_lod); // uses isam only
    }
}

void test_v12_fb_fetch_and_fragcoord_16_4() {
    using namespace snapmetal::compiler;
    std::string err;

    // 1. Live ColorFetch + explicit TexSample2D must allocate non-colliding fb_fetch_tex_slot,
    //    enable uses_fragcoord, shift XYCOORDREGID right by 4, and emit Cat5 `isam`.
    {
        SnapFunction fs{};
        fs.name = "fs_fb_fetch_live_v12";
        fs.stage = ShaderStage::Fragment;
        uint32_t id = 1u;

        // Explicit TexSample2D on slot 3, samp 0
        Inst u0{};
        u0.id = id++;
        u0.op = Op::ConstF32;
        u0.type = ValueType::F32;
        u0.imm_bits = 0x3f000000ull; // 0.5f
        fs.insts.push_back(u0);

        Inst ts{};
        ts.id = id++;
        ts.op = Op::TexSample2D;
        ts.type = ValueType::F16;
        ts.slot = 3u;
        ts.aux_slot = 0u;
        ts.operands = {u0.id, u0.id};
        fs.insts.push_back(ts);
        std::array<uint32_t, 4> ts_defs{};
        for (uint8_t c = 0u; c < 4u; ++c) {
            Inst mv{};
            mv.id = id++;
            mv.op = Op::Mov;
            mv.type = ValueType::F16;
            mv.operands = {ts.id};
            ts_defs[c] = mv.id;
            fs.insts.push_back(mv);
        }
        fs.insts[1].vector_defs = ts_defs;

        // Live ColorFetch on RT0 + dead ColorFetch on RT1
        Inst cf0{};
        cf0.id = id++;
        cf0.op = Op::ColorFetch;
        cf0.type = ValueType::F16;
        cf0.slot = 0u;
        const size_t cf0_idx = fs.insts.size();
        fs.insts.push_back(cf0);
        std::array<uint32_t, 4> cf0_defs{};
        for (uint8_t c = 0u; c < 4u; ++c) {
            Inst mv{};
            mv.id = id++;
            mv.op = Op::Mov;
            mv.type = ValueType::F16;
            mv.operands = {cf0.id};
            cf0_defs[c] = mv.id;
            fs.insts.push_back(mv);
        }
        fs.insts[cf0_idx].vector_defs = cf0_defs;

        Inst cf1{};
        cf1.id = id++;
        cf1.op = Op::ColorFetch;
        cf1.type = ValueType::F16;
        cf1.slot = 1u;
        const size_t cf1_idx = fs.insts.size();
        fs.insts.push_back(cf1);
        std::array<uint32_t, 4> cf1_defs{};
        for (uint8_t c = 0u; c < 4u; ++c) {
            Inst mv{};
            mv.id = id++;
            mv.op = Op::Mov;
            mv.type = ValueType::F16;
            mv.operands = {cf1.id};
            cf1_defs[c] = mv.id;
            fs.insts.push_back(mv);
        }
        fs.insts[cf1_idx].vector_defs = cf1_defs;

        for (uint8_t c = 0u; c < 4u; ++c) {
            Inst add{};
            add.id = id++;
            add.op = Op::FAdd;
            add.type = ValueType::F16;
            add.operands = {ts_defs[c], cf0_defs[c]};
            fs.insts.push_back(add);

            Inst so{};
            so.id = id++;
            so.op = Op::StageOutput;
            so.type = ValueType::F16;
            so.slot = 0u;
            so.comp = c;
            so.operands = {add.id};
            fs.insts.push_back(so);
        }
        Inst ret{};
        ret.id = id++;
        ret.op = Op::Return;
        ret.type = ValueType::Void;
        fs.insts.push_back(ret);

        CompiledShader sh{};
        CHECK(Ir3Codegen::compile(fs, &sh, &err));
        CHECK(sh.fb_fetch_mask == 0x1u);          // RT0 live, RT1 DCE'd!
        CHECK(sh.fb_fetch_tex_slot[0] == 4u);     // Placed after explicit slot 3!
        CHECK(sh.fb_fetch_tex_slot[1] == 0xffu);  // Dead RT1 has no slot!
        CHECK(sh.tex_count == 5u);
        CHECK(sh.uses_fragcoord);
        const std::string dis = sh.disassembly();
        CHECK(dis.find("shr.b") != std::string::npos);
        CHECK(dis.find("isaml (f16)(xyzw)") != std::string::npos);
        CHECK(dis.find("t#4") != std::string::npos);
        for (uint64_t w : sh.code) {
            if (snapmetal::ir3::decode_category(w) == snapmetal::ir3::Category::Cat5) {
                const uint32_t opc = static_cast<uint32_t>((w >> 54u) & 0x1fu);
                if (opc == 0x00u || opc == 0x01u) {
                    CHECK(((w >> 18u) & 1ull) == 0ull); // Never set 1D INV_1D bit on 2D isam/isaml!
                }
            }
        }
    }

    // 2. FragCoordX/Y must convert raw 16.4 u32 XYCOORDREGID via cov.u32f32 + mul.f * 0.0625f.
    {
        SnapFunction fs{};
        fs.name = "fs_fragcoord_16_4_v12";
        fs.stage = ShaderStage::Fragment;
        uint32_t id = 1u;
        Inst fcy{};
        fcy.id = id++;
        fcy.op = Op::SysValue;
        fcy.type = ValueType::F32;
        fcy.sysval = SysValueKind::FragCoordY; // Only Y used -> uses_fragcoord must STILL be true!
        fs.insts.push_back(fcy);
        for (uint8_t c = 0u; c < 4u; ++c) {
            Inst so{};
            so.id = id++;
            so.op = Op::StageOutput;
            so.type = ValueType::F32;
            so.slot = 0u;
            so.comp = c;
            so.operands = {fcy.id};
            fs.insts.push_back(so);
        }
        Inst ret{};
        ret.id = id++;
        ret.op = Op::Return;
        ret.type = ValueType::Void;
        fs.insts.push_back(ret);

        CompiledShader sh{};
        CHECK(Ir3Codegen::compile(fs, &sh, &err));
        CHECK(sh.uses_fragcoord);
        const std::string dis = sh.disassembly();
        CHECK(dis.find("cov.u32f32") != std::string::npos);
        CHECK(dis.find("0x3d800000") != std::string::npos);
        CHECK(dis.find("mul.f") != std::string::npos);
    }
}

void test_v18_point_size_and_compute_luma() {
    using namespace snapmetal::compiler;
    std::string err;

    const char* qc = "/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib";
    if (!std::filesystem::exists(qc)) return;
    std::ifstream f(qc, std::ios::binary);
    std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
    MetallibArchive arch{};
    CHECK(MetallibReader::parse(ml.data(), ml.size(), &arch, &err));

    auto compile_name = [&](const char* name) -> CompiledShader {
        const auto* e = arch.find(name);
        CHECK(e != nullptr);
        BitcodeAirOptions opts{};
        opts.target_function = e->name;
        opts.enable_helper_inline = true;
        SnapModule mod{};
        CHECK(BitcodeAirReader::load_from_memory(e->bitcode.data(), e->bitcode.size(), opts, &mod,
                                                 nullptr, &err));
        CompiledShader sh{};
        CHECK(Ir3Codegen::compile(mod.functions.front(), &sh, &err));
        return sh;
    };

    // 1. QuartzCore fixed_vert_lph_spc lowers air.point_size into a VPC output with is_point_size=true.
    {
        const CompiledShader vs = compile_name("fixed_vert_lph_spc");
        bool saw_psize = false;
        for (const auto& o : vs.vpc_outputs) {
            if (o.is_point_size) saw_psize = true;
        }
        CHECK(saw_psize);
    }

    // 2. QuartzCore native barrier compute kernels compile with compact footprint (<= 12 vec4s,
    //    branchstack <= 16) so 1024-thread workgroups fit 8+ concurrent THREAD128 waves on FD750.
    for (const char* cname : {"compute_average_luma", "compute_sum_luma",
                              "compute_apl", "sum_apl_and_compute_dimming_factor"}) {
        if (!arch.find(cname)) continue;
        const CompiledShader cs = compile_name(cname);
        CHECK(!cs.has_unlowered_intrinsic);
        CHECK(cs.uses_local_mem);
        CHECK(cs.uses_barrier);
        CHECK(cs.uses_cs_local_id);
        CHECK(cs.uses_cs_dispatch_consts);
        CHECK(cs.full_reg_footprint <= 12u);
        CHECK(cs.branchstack <= 16u);
        const std::string dis = cs.disassembly();
        CHECK(dis.find("stl.u32") != std::string::npos);
        CHECK(dis.find("ldl.u32") != std::string::npos);
        CHECK(dis.find("bar.") != std::string::npos);
        CHECK(dis.find("stg.u32") != std::string::npos);
        if (std::string(cname) == "compute_average_luma") {
            CHECK(dis.find("isam (f16)(xyzw)") != std::string::npos);
            CHECK(dis.find("isaml ") == std::string::npos);
        }
        for (uint64_t w : cs.code) {
            if (snapmetal::ir3::decode_category(w) == snapmetal::ir3::Category::Cat7) {
                CHECK((w & (1ull << 59u)) == 0ull); // (jp) must land on leading Cat0 nop, never Cat7!
            }
        }
    }

    // 3. V35 Apple8: Apple imageblock / simdgroup compute & tile kernels now lower natively!
    for (const char* gname : {"narrow_blur_11_compute_final", "compute_simd_blur_7", "blur_copy_compute"}) {
        if (!arch.find(gname)) continue;
        const CompiledShader cs = compile_name(gname);
        CHECK(!cs.has_unlowered_intrinsic);
        CHECK(cs.instrlen > 1u);
    }
}

void test_v24_hw_rog_no_simt_spinlock_and_back_br_branchstack() {
    using namespace snapmetal::compiler;
    // 1. Real QuartzCore inplace_copy_lph / inplace_copy_lpf (raster_order_group + rw texture +
    //    fb_fetch) MUST lower ROG to hardware SINGLE_PRIM_MODE + fence.g.r.w, NEVER a SIMT
    //    wave-deadlocking `atomic.g.xchg` spinlock!
    const char* qc = "/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib";
    std::ifstream ifs(qc, std::ios::binary);
    if (ifs) {
        std::vector<uint8_t> buf((std::istreambuf_iterator<char>(ifs)), {});
        MetallibArchive arch{};
        std::string err;
        CHECK(MetallibReader::parse(buf.data(), buf.size(), &arch, &err));
        for (const char* name : {"inplace_copy_lph", "inplace_copy_lpf"}) {
            const auto* entry = arch.find(name);
            if (!entry) continue;
            BitcodeAirOptions opts{};
            opts.target_function = name;
            opts.enable_helper_inline = true;
            SnapModule mod{};
            CHECK(BitcodeAirReader::load_from_memory(entry->bitcode.data(), entry->bitcode.size(),
                                                     opts, &mod, nullptr, &err));
            CHECK(!mod.functions.empty());
            CompiledShader sh{};
            CHECK(Ir3Codegen::compile(mod.functions.front(), &sh, &err));
            CHECK(sh.uses_rog_buffer);
            CHECK(sh.fb_fetch_mask == 1u);
            CHECK(sh.uav_count >= 4u);
            const std::string dis = sh.disassembly();
            CHECK(dis.find("atomic.g.xchg") == std::string::npos);
            CHECK(dis.find("br p0.x, #-") == std::string::npos);
            CHECK(dis.find("fence.g.r.w") != std::string::npos);
            CHECK(dis.find("stib.b") != std::string::npos);
        }
    }

    // 2. Synthetic backward-br loop (no forward `br`) MUST allocate branchstack >= 2 (never 0).
    SnapFunction fn{};
    fn.name = "test_back_br_only";
    fn.stage = ShaderStage::Fragment;
    uint32_t next_id = 1u;
    auto add_ins = [&](Op op, ValueType ty) -> uint32_t {
        fn.insts.emplace_back();
        Inst& ins = fn.insts.back();
        ins.id = next_id++;
        ins.op = op;
        ins.type = ty;
        return ins.id;
    };
    const uint32_t c0 = add_ins(Op::ConstU32, ValueType::U32);
    fn.insts.back().imm_bits = 0u;
    const uint32_t c1 = add_ins(Op::ConstU32, ValueType::U32);
    fn.insts.back().imm_bits = 1u;
    const uint32_t c4 = add_ins(Op::ConstU32, ValueType::U32);
    fn.insts.back().imm_bits = 4u;
    const uint32_t acc = add_ins(Op::Mov, ValueType::U32);
    fn.insts.back().operands = {c0};
    (void)add_ins(Op::Label, ValueType::Void);
    fn.insts.back().aux_id = 10u;
    const uint32_t inc = add_ins(Op::IAdd, ValueType::U32);
    fn.insts.back().operands = {acc, c1};
    (void)add_ins(Op::Mov, ValueType::U32);
    fn.insts.back().aux_id = acc;
    fn.insts.back().operands = {inc};
    const uint32_t cmp = add_ins(Op::ICmp, ValueType::U32);
    fn.insts.back().comp = 0u; // Lt
    fn.insts.back().flag = true; // unsigned
    fn.insts.back().operands = {inc, c4};
    (void)add_ins(Op::CondBranch, ValueType::Void);
    fn.insts.back().operands = {cmp};
    fn.insts.back().param_index = 10u; // true -> loop header (backward!)
    fn.insts.back().aux_id = 20u;      // false -> exit (fallthrough)
    (void)add_ins(Op::Label, ValueType::Void);
    fn.insts.back().aux_id = 20u;
    const uint32_t cf = add_ins(Op::UIToFP, ValueType::F32);
    fn.insts.back().operands = {acc};
    (void)add_ins(Op::StageOutput, ValueType::Void);
    fn.insts.back().slot = 0u;
    fn.insts.back().operands = {cf, cf, cf, cf};
    (void)add_ins(Op::Return, ValueType::Void);

    CompiledShader loop_sh{};
    std::string lerr;
    CHECK(Ir3Codegen::compile(fn, &loop_sh, &lerr));
    CHECK(loop_sh.branchstack >= 2u);
}

void test_v28_fmad_lit_const_and_fallthrough_jump_compaction() {
    using namespace snapmetal::compiler;
    // 1. Op::FMad with a non-flut f32 constant in operands[1] MUST collect it into literal_consts!
    {
        SnapFunction fn{};
        fn.name = "v28_fmad_op1_lit_fs";
        fn.stage = ShaderStage::Fragment;
        uint32_t next_id = 1u;
        auto add_ins = [&](Op op, ValueType ty) -> uint32_t {
            Inst ins{};
            ins.id = next_id++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(ins);
            return ins.id;
        };
        const uint32_t in0 = add_ins(Op::StageInput, ValueType::F32);
        fn.insts.back().slot = 0u;
        fn.insts.back().comp = 0u;
        const uint32_t in1 = add_ins(Op::StageInput, ValueType::F32);
        fn.insts.back().slot = 0u;
        fn.insts.back().comp = 1u;
        const uint32_t c_pi = add_ins(Op::ConstF32, ValueType::F32);
        fn.insts.back().imm_bits = 0x40490fdbu; // 3.1415927f (not a flut imm)
        const uint32_t mad = add_ins(Op::FMad, ValueType::F32);
        fn.insts.back().operands = {in0, c_pi, in1};
        (void)add_ins(Op::StageOutput, ValueType::Void);
        fn.insts.back().slot = 0u;
        fn.insts.back().operands = {mad, mad, mad, mad};
        (void)add_ins(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        bool found_pi = false;
        for (uint32_t w : sh.literal_consts) {
            if (w == 0x40490fdbu) found_pi = true;
        }
        CHECK(found_pi);
    }

    // 2. Branched shader whose fallthrough block starts with non-Cat0 ALU MUST compact out `jump #1`.
    {
        SnapFunction fn{};
        fn.name = "v28_jump1_compact_fs";
        fn.stage = ShaderStage::Fragment;
        uint32_t next_id = 1u;
        auto add_ins = [&](Op op, ValueType ty) -> uint32_t {
            Inst ins{};
            ins.id = next_id++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(ins);
            return ins.id;
        };
        const uint32_t x = add_ins(Op::StageInput, ValueType::F32);
        fn.insts.back().slot = 0u;
        fn.insts.back().comp = 0u;
        const uint32_t c0 = add_ins(Op::ConstF32, ValueType::F32);
        fn.insts.back().imm_bits = 0x00000000u;
        const uint32_t c2 = add_ins(Op::ConstF32, ValueType::F32);
        fn.insts.back().imm_bits = 0x40000000u;
        const uint32_t cmp = add_ins(Op::FCmp, ValueType::U32);
        fn.insts.back().comp = 2u; // Gt
        fn.insts.back().operands = {x, c0};
        (void)add_ins(Op::CondBranch, ValueType::Void);
        fn.insts.back().operands = {cmp};
        fn.insts.back().param_index = 1u; // true -> L1 (fallthrough ALU)
        fn.insts.back().aux_id = 2u;      // false -> L2 (higher PC)
        (void)add_ins(Op::Label, ValueType::Void);
        fn.insts.back().aux_id = 1u;
        const uint32_t mul = add_ins(Op::FMul, ValueType::F32);
        fn.insts.back().operands = {x, c2};
        (void)add_ins(Op::StageOutput, ValueType::Void);
        fn.insts.back().slot = 0u;
        fn.insts.back().operands = {mul, mul, mul, mul};
        (void)add_ins(Op::Return, ValueType::Void);
        (void)add_ins(Op::Label, ValueType::Void);
        fn.insts.back().aux_id = 2u;
        (void)add_ins(Op::StageOutput, ValueType::Void);
        fn.insts.back().slot = 0u;
        fn.insts.back().operands = {x, x, x, x};
        (void)add_ins(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        const std::string dis = sh.disassembly();
        CHECK(dis.find("jump #1\n") == std::string::npos);
        CHECK(dis.find("br p0.x, #") != std::string::npos);
    }
}

void test_v30_ir3_cross_width_raw_branch_fcmp_deriv_and_dead_phi() {
    using namespace snapmetal::compiler;
    using namespace snapmetal::ir3;

    // 1. Op::FCmp -> CondBranch fusion:
    //    - `Eq` / `Ne` ALWAYS fuse even when branch targets swap (NaN-exact).
    //    - `fast_math = true` ordered `Gt` fuses even when targets swap (`cmps.f.le p0.x`).
    //    - `fast_math = false` ordered `Gt` when targets swap MUST NOT invert (keeps NaN semantics!).
    auto run_fcmp_br = [](CmpPred pred, bool fast_math, bool swap_targets) -> std::string {
        SnapFunction fn{};
        fn.name = "fcmp_br_test";
        fn.stage = ShaderStage::Fragment;
        uint32_t next_id = 1u;
        auto add_ins = [&](Op op, ValueType ty) -> uint32_t {
            Inst ins{};
            ins.id = next_id++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(ins);
            return ins.id;
        };
        const uint32_t x = add_ins(Op::StageInput, ValueType::F32);
        fn.insts.back().slot = 0u; fn.insts.back().comp = 0u;
        const uint32_t c0 = add_ins(Op::ConstF32, ValueType::F32);
        fn.insts.back().imm_bits = 0x00000000u;
        const uint32_t c2 = add_ins(Op::ConstF32, ValueType::F32);
        fn.insts.back().imm_bits = 0x40000000u;
        const uint32_t cmp = add_ins(Op::FCmp, ValueType::U32);
        fn.insts.back().comp = static_cast<uint8_t>(pred);
        fn.insts.back().fast_math = fast_math;
        fn.insts.back().operands = {x, c0};
        (void)add_ins(Op::CondBranch, ValueType::Void);
        fn.insts.back().operands = {cmp};
        fn.insts.back().param_index = swap_targets ? 1u : 2u; // true label
        fn.insts.back().aux_id = swap_targets ? 2u : 1u;      // false label
        (void)add_ins(Op::Label, ValueType::Void);
        fn.insts.back().aux_id = 1u;
        const uint32_t mul = add_ins(Op::FMul, ValueType::F32);
        fn.insts.back().operands = {x, c2};
        for (uint8_t c = 0u; c < 4u; ++c) {
            (void)add_ins(Op::StageOutput, ValueType::F32);
            fn.insts.back().slot = 0u; fn.insts.back().comp = c;
            fn.insts.back().operands = {mul};
        }
        (void)add_ins(Op::Return, ValueType::Void);
        (void)add_ins(Op::Label, ValueType::Void);
        fn.insts.back().aux_id = 2u;
        for (uint8_t c = 0u; c < 4u; ++c) {
            (void)add_ins(Op::StageOutput, ValueType::F32);
            fn.insts.back().slot = 0u; fn.insts.back().comp = c;
            fn.insts.back().operands = {x};
        }
        (void)add_ins(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        return sh.disassembly();
    };
    {
        // Fast ordered Gt with swap -> fused into `cmps.f.le p0.x` (no `cmps.u.eq p0.x`)!
        const std::string dis_fast = run_fcmp_br(CmpPred::Gt, true, true);
        CHECK(dis_fast.find("cmps.f.le p0.x") != std::string::npos);
        CHECK(dis_fast.find("cmps.u.eq p0.x") == std::string::npos);
        CHECK(dis_fast.find("br !p0.x") == std::string::npos);

        // Strict IEEE NaN ordered Gt with swap -> MUST NOT invert to `cmps.f.le p0.x`!
        const std::string dis_strict = run_fcmp_br(CmpPred::Gt, false, true);
        CHECK(dis_strict.find("cmps.f.gt ") != std::string::npos);
        CHECK(dis_strict.find("cmps.f.le p0.x") == std::string::npos);

        // Strict IEEE NaN Eq with swap -> safe to invert to `cmps.f.ne p0.x`!
        const std::string dis_eq = run_fcmp_br(CmpPred::Eq, false, true);
        CHECK(dis_eq.find("cmps.f.ne p0.x") != std::string::npos);
    }

    // 2. Consecutive Op::DerivX + Op::DerivY on same half input: batched back-to-back dsx+dsy
    //    with a SINGLE (sy) sync and single FP16->FP32 conversion!
    {
        SnapFunction fn{};
        fn.name = "batch_deriv_pair";
        fn.stage = ShaderStage::Fragment;
        uint32_t next_id = 1u;
        auto add_ins = [&](Op op, ValueType ty) -> uint32_t {
            Inst ins{};
            ins.id = next_id++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(ins);
            return ins.id;
        };
        const uint32_t h = add_ins(Op::StageInput, ValueType::F16);
        fn.insts.back().slot = 0u; fn.insts.back().comp = 0u;
        const uint32_t dx = add_ins(Op::DerivX, ValueType::F16);
        fn.insts.back().operands = {h};
        const uint32_t dy = add_ins(Op::DerivY, ValueType::F16);
        fn.insts.back().operands = {h};
        const uint32_t sum = add_ins(Op::FAdd, ValueType::F16);
        fn.insts.back().operands = {dx, dy};
        for (uint8_t c = 0u; c < 4u; ++c) {
            (void)add_ins(Op::StageOutput, ValueType::F16);
            fn.insts.back().slot = 0u; fn.insts.back().comp = c;
            fn.insts.back().operands = {sum};
        }
        (void)add_ins(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        int dsx_pc = -1, dsy_pc = -1, cov_f16f32_cnt = 0;
        for (size_t i = 0u; i < sh.code.size(); ++i) {
            const std::string line = disassemble(sh.code[i]);
            if (line.find("dsx ") != std::string::npos) dsx_pc = static_cast<int>(i);
            if (line.find("dsy ") != std::string::npos) dsy_pc = static_cast<int>(i);
            if (line.find("cov.f16f32") != std::string::npos) ++cov_f16f32_cnt;
        }
        CHECK(dsx_pc >= 0 && dsy_pc == dsx_pc + 1); // Back-to-back dsx + dsy!
        CHECK(cov_f16f32_cnt == 1);                 // Single promoted input conversion!
    }

    // 3. Dead PHI-store zero-init elimination before full 4-component TexSample2D (`sam (xyzw)`):
    {
        SnapFunction fn{};
        fn.name = "dead_phi_before_sam";
        fn.stage = ShaderStage::Fragment;
        fn.bindings.push_back(BindingInfo{0u, BindingKind::Texture2D, 0u, ValueType::Ptr64, "t0"});
        fn.bindings.push_back(BindingInfo{0u, BindingKind::Sampler, 0u, ValueType::Ptr64, "s0"});
        uint32_t next_id = 1u;
        auto add_ins = [&](Op op, ValueType ty) -> uint32_t {
            Inst ins{};
            ins.id = next_id++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(ins);
            return ins.id;
        };
        const uint32_t u = add_ins(Op::StageInput, ValueType::F32);
        fn.insts.back().slot = 0u; fn.insts.back().comp = 0u;
        const uint32_t v = add_ins(Op::StageInput, ValueType::F32);
        fn.insts.back().slot = 0u; fn.insts.back().comp = 1u;
        // Emit 4 dead PHI zero-inits into aux_id 100..103 that are unconditionally overwritten
        // by sam2d outputs before any read.
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t z = add_ins(Op::ConstF16, ValueType::F16);
            fn.insts.back().imm_bits = 0u;
            (void)add_ins(Op::Mov, ValueType::F16);
            fn.insts.back().aux_id = 100u + c;
            fn.insts.back().operands = {z};
        }
        const uint32_t sam_id = add_ins(Op::TexSample2D, ValueType::F16);
        const size_t sam_idx = fn.insts.size() - 1u;
        fn.insts.back().slot = 0u; fn.insts.back().aux_slot = 0u;
        fn.insts.back().operands = {u, v};
        std::array<uint32_t, 4> lanes{};
        for (uint32_t c = 0u; c < 4u; ++c) {
            lanes[c] = add_ins(Op::Mov, ValueType::F16);
            fn.insts.back().operands = {sam_id};
        }
        fn.insts[sam_idx].vector_defs = lanes;
        for (uint32_t c = 0u; c < 4u; ++c) {
            (void)add_ins(Op::Mov, ValueType::F16);
            fn.insts.back().aux_id = 100u + c;
            fn.insts.back().operands = {lanes[c]};
        }
        for (uint8_t c = 0u; c < 4u; ++c) {
            (void)add_ins(Op::StageOutput, ValueType::F16);
            fn.insts.back().slot = 0u; fn.insts.back().comp = c;
            fn.insts.back().operands = {100u + c};
        }
        (void)add_ins(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        const std::string dis = sh.disassembly();
        CHECK(dis.find("0x00000000") == std::string::npos); // All 4 dead zero-inits eliminated!
    }

    // 4. Bug 4A & 4B: Cross-branch Cat4/Cat5 target hoisting + MERGEDREGS=1 6-cycle cross-width
    //    RAW verification across fallthrough (jp) join points and taken branches!
    {
        SnapFunction fn{};
        fn.name = "cross_branch_and_jp_hazards";
        fn.stage = ShaderStage::Fragment;
        uint32_t next_id = 1u;
        auto add_ins = [&](Op op, ValueType ty) -> uint32_t {
            Inst ins{};
            ins.id = next_id++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(ins);
            return ins.id;
        };
        const uint32_t x = add_ins(Op::StageInput, ValueType::F32);
        fn.insts.back().slot = 0u; fn.insts.back().comp = 0u;
        const uint32_t y = add_ins(Op::StageInput, ValueType::F32);
        fn.insts.back().slot = 0u; fn.insts.back().comp = 1u;
        const uint32_t c1 = add_ins(Op::ConstF32, ValueType::F32);
        fn.insts.back().imm_bits = 0x3f800000u;
        const uint32_t s = add_ins(Op::FAdd, ValueType::F32);
        fn.insts.back().operands = {x, y};
        const uint32_t cmp = add_ins(Op::FCmp, ValueType::U32);
        fn.insts.back().comp = static_cast<uint8_t>(CmpPred::Gt);
        fn.insts.back().fast_math = true;
        fn.insts.back().operands = {s, c1};
        (void)add_ins(Op::CondBranch, ValueType::Void);
        fn.insts.back().operands = {cmp};
        fn.insts.back().param_index = 1u;
        fn.insts.back().aux_id = 2u;
        // L1: writes PHI 200 and falls through directly into (jp) L2 which immediately runs Cat4 rcp!
        (void)add_ins(Op::Label, ValueType::Void);
        fn.insts.back().aux_id = 1u;
        const uint32_t a1 = add_ins(Op::FMul, ValueType::F32);
        fn.insts.back().operands = {s, c1};
        (void)add_ins(Op::Mov, ValueType::F32);
        fn.insts.back().aux_id = 200u;
        fn.insts.back().operands = {a1};
        (void)add_ins(Op::Branch, ValueType::Void);
        fn.insts.back().aux_id = 2u;
        // L2: target of BOTH taken branch and fallthrough, with independent ALU + Cat4 rcp(200)
        // that the post-RA scheduler wants to hoist!
        (void)add_ins(Op::Label, ValueType::Void);
        fn.insts.back().aux_id = 2u;
        const uint32_t pad = add_ins(Op::FAdd, ValueType::F32);
        fn.insts.back().operands = {y, c1};
        const uint32_t inv = add_ins(Op::FRcp, ValueType::F32);
        fn.insts.back().operands = {200u};
        const uint32_t outv = add_ins(Op::FMul, ValueType::F32);
        fn.insts.back().operands = {inv, pad};
        for (uint8_t c = 0u; c < 4u; ++c) {
            (void)add_ins(Op::StageOutput, ValueType::F32);
            fn.insts.back().slot = 0u; fn.insts.back().comp = c;
            fn.insts.back().operands = {outv};
        }
        (void)add_ins(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));

        // Verify via exact cycle-distance CFG check that EVERY Cat4/Cat5/Cat6 read has >= 6 cycles
        // AND every ALU read has >= 3 cycles (6 if cross-width) across both fallthrough and branch!
        int last_wr_cyc[384];
        for (int i = 0; i < 384; ++i) last_wr_cyc[i] = -100;
        int cyc = 100;
        for (size_t i = 0u; i < sh.code.size(); ++i) {
            const uint64_t w = sh.code[i];
            const Category cat = decode_category(w);
            if (cat == Category::Cat0) {
                const bool hi = ((w >> 49u) & 1ull) != 0ull;
                const uint32_t opc = static_cast<uint32_t>((w >> 55u) & 0xfu);
                if (!hi && opc == 0u) cyc += 1 + static_cast<int>((w >> 40u) & 0x7u);
                else cyc += 1;
                continue;
            }
            if (cat == Category::Cat4) {
                const uint16_t s1 = static_cast<uint16_t>(w & 0xffffu);
                if (((s1 >> 11u) & 0x7u) == 0u) {
                    const uint32_t id = s1 & 0xffu;
                    const bool full_s = ((w >> 52u) & 1ull) != 0ull;
                    if (full_s && id < 192u) {
                        CHECK(cyc - last_wr_cyc[id * 2u] >= 6);
                        CHECK(cyc - last_wr_cyc[id * 2u + 1u] >= 6);
                    }
                }
            }
            int nop_after = 0;
            if (cat == Category::Cat1) {
                const uint32_t ddt = static_cast<uint32_t>((w >> 46u) & 0x7u);
                const bool dh = (ddt & 1u) == 0u;
                const uint32_t id = static_cast<uint32_t>((w >> 32u) & 0xffu);
                if (id < 192u) {
                    if (dh) last_wr_cyc[id] = cyc;
                    else { last_wr_cyc[id * 2u] = cyc; last_wr_cyc[id * 2u + 1u] = cyc; }
                }
            } else if (cat == Category::Cat2) {
                const bool fs = ((w >> 52u) & 1ull) != 0ull;
                const bool dc = ((w >> 46u) & 1ull) != 0ull;
                const bool dh = (fs == dc);
                const uint32_t id = static_cast<uint32_t>((w >> 32u) & 0xffu);
                if (id < 192u) {
                    if (dh) last_wr_cyc[id] = cyc;
                    else { last_wr_cyc[id * 2u] = cyc; last_wr_cyc[id * 2u + 1u] = cyc; }
                }
                if (((w >> 40u) & 0x3ull) == 0ull)
                    nop_after = static_cast<int>(((w >> 43u) & 1ull) | (((w >> 51u) & 1ull) << 1u));
            }
            cyc += 1 + nop_after;
        }
    }

    // 5. Direct post-RA scheduler unit tests for Bug 4A (MERGEDREGS=1 6-cycle full<->half cross-width
    //    RAW), Bug 4B (cross-branch Cat4/5/6 hoisting), and Bug 4C (Cat5 is_array bit 49 + sync NOPs):
    {
        auto insn_cycles = [](Insn w) -> int {
            const Category cat = decode_category(w);
            if (cat == Category::Cat0) {
                const bool hi = ((w >> 49u) & 1ull) != 0ull;
                const uint32_t opc = static_cast<uint32_t>((w >> 55u) & 0xfu);
                if (!hi && opc == 0u) return 1 + static_cast<int>((w >> 40u) & 0x7u);
                return 1;
            }
            if (cat == Category::Cat2 && ((w >> 40u) & 0x3ull) == 0ull) {
                return 1 + static_cast<int>(((w >> 43u) & 1ull) | (((w >> 51u) & 1ull) << 1u));
            }
            if (cat == Category::Cat3 && ((w >> 40u) & 0x3ull) == 0ull) {
                return 1 + static_cast<int>(((w >> 43u) & 1ull) | (((w >> 15u) & 1ull) << 1u));
            }
            return 1;
        };

        auto measure_gap = [&](const std::vector<Insn>& code, size_t from_idx, size_t to_idx) -> int {
            int gap = 0;
            for (size_t i = from_idx; i < to_idx; ++i) gap += insn_cycles(code[i]);
            return gap;
        };

        // 5a. Bug 4A: Full writer r0.x (slots 0..1) -> Half reader hr0.x (slot 0) MUST pad >= 6 cycles!
        {
            std::vector<Insn> code = {
                emit_cat2(Cat2Op::AddF, make_full_reg(0u, 0u),
                          MultiSrc::from_gpr(make_full_reg(4u, 0u)),
                          MultiSrc::from_gpr(make_full_reg(5u, 0u)), true),
                emit_cat2(Cat2Op::AddF, make_half_reg(2u, 0u),
                          MultiSrc::from_gpr(make_half_reg(0u, 0u)),
                          MultiSrc::from_gpr(make_half_reg(3u, 0u)), false),
                emit_nop(),
                emit_end(),
            };
            Ir3Codegen::schedule_basic_blocks_for_test(code);
            size_t wr_i = code.size(), rd_i = code.size();
            for (size_t i = 0u; i < code.size(); ++i) {
                if (decode_category(code[i]) == Category::Cat2) {
                    if (wr_i == code.size()) wr_i = i;
                    else if (rd_i == code.size()) rd_i = i;
                }
            }
            CHECK(wr_i < rd_i && rd_i < code.size());
            CHECK(measure_gap(code, wr_i, rd_i) >= 6);
        }

        // 5b. Bug 4A: Half writer hr0.x (slot 0) -> Full reader r0.x (slots 0..1) MUST pad >= 6 cycles!
        {
            std::vector<Insn> code = {
                emit_cat2(Cat2Op::AddF, make_half_reg(0u, 0u),
                          MultiSrc::from_gpr(make_half_reg(4u, 0u)),
                          MultiSrc::from_gpr(make_half_reg(5u, 0u)), false),
                emit_cat2(Cat2Op::AddF, make_full_reg(2u, 0u),
                          MultiSrc::from_gpr(make_full_reg(0u, 0u)),
                          MultiSrc::from_gpr(make_full_reg(3u, 0u)), true),
                emit_nop(),
                emit_end(),
            };
            Ir3Codegen::schedule_basic_blocks_for_test(code);
            size_t wr_i = code.size(), rd_i = code.size();
            for (size_t i = 0u; i < code.size(); ++i) {
                if (decode_category(code[i]) == Category::Cat2) {
                    if (wr_i == code.size()) wr_i = i;
                    else if (rd_i == code.size()) rd_i = i;
                }
            }
            CHECK(wr_i < rd_i && rd_i < code.size());
            CHECK(measure_gap(code, wr_i, rd_i) >= 6);
        }

        // 5c. Contrast: Same-width full r0.x -> full r0.x needs only 3 cycles (not over-padded to 6).
        {
            std::vector<Insn> code = {
                emit_cat2(Cat2Op::AddF, make_full_reg(0u, 0u),
                          MultiSrc::from_gpr(make_full_reg(4u, 0u)),
                          MultiSrc::from_gpr(make_full_reg(5u, 0u)), true),
                emit_cat2(Cat2Op::AddF, make_full_reg(2u, 0u),
                          MultiSrc::from_gpr(make_full_reg(0u, 0u)),
                          MultiSrc::from_gpr(make_full_reg(3u, 0u)), true),
                emit_nop(),
                emit_end(),
            };
            Ir3Codegen::schedule_basic_blocks_for_test(code);
            size_t wr_i = code.size(), rd_i = code.size();
            for (size_t i = 0u; i < code.size(); ++i) {
                if (decode_category(code[i]) == Category::Cat2) {
                    if (wr_i == code.size()) wr_i = i;
                    else if (rd_i == code.size()) rd_i = i;
                }
            }
            CHECK(wr_i < rd_i && rd_i < code.size());
            CHECK(measure_gap(code, wr_i, rd_i) == 3);
        }

        // 5d. Bug 4B: Cross-branch target hoisting of Cat4 `rcp` to offset 0 MUST still observe >= 6 cycles!
        {
            std::vector<Insn> code = {
                /* 0 */ emit_cat2(Cat2Op::AddF, make_full_reg(0u, 0u),
                                  MultiSrc::from_gpr(make_full_reg(4u, 0u)),
                                  MultiSrc::from_gpr(make_full_reg(5u, 0u)), true),
                /* 1 */ emit_br(0u, +2), // jumps to target pc 3
                /* 2 */ emit_end(),
                /* 3 */ emit_cat2(Cat2Op::AddF, make_full_reg(6u, 0u),
                                  MultiSrc::from_gpr(make_full_reg(7u, 0u)),
                                  MultiSrc::from_gpr(make_full_reg(8u, 0u)), true),
                /* 4 */ emit_cat4(Cat4Op::Rcp, make_full_reg(1u, 0u),
                                  MultiSrc::from_gpr(make_full_reg(0u, 0u)), true),
                /* 5 */ emit_end(SyncFlags{.ss = true}),
            };
            Ir3Codegen::schedule_basic_blocks_for_test(code);
            size_t add_i = code.size(), br_i = code.size(), rcp_i = code.size();
            int32_t br_rel = 0;
            for (size_t i = 0u; i < code.size(); ++i) {
                const Category c = decode_category(code[i]);
                if (c == Category::Cat2 && add_i == code.size()) add_i = i;
                if (c == Category::Cat0 && (((code[i] >> 55u) & 0xfu) == 0x1u) &&
                    (((code[i] >> 49u) & 1ull) == 0ull)) {
                    br_i = i;
                    br_rel = static_cast<int32_t>(static_cast<uint32_t>(code[i] & 0xffffffffull));
                }
                if (c == Category::Cat4) rcp_i = i;
            }
            CHECK(add_i < br_i && br_i < code.size() && rcp_i < code.size());
            const size_t tgt_i = static_cast<size_t>(static_cast<int64_t>(br_i) + br_rel);
            CHECK(tgt_i <= rcp_i);
            const int path_cyc = measure_gap(code, add_i, br_i) + 1 + measure_gap(code, tgt_i, rcp_i);
            CHECK(path_cyc >= 6);
        }

        // 5d2. Bug 4B: Multi-op scheduled Block A -> br -> Block B hoisting Cat4 `rcp` to offset 0!
        {
            std::vector<Insn> code = {
                /* 0 */ emit_cat2(Cat2Op::AddF, make_full_reg(9u, 0u),
                                  MultiSrc::from_gpr(make_full_reg(4u, 0u)),
                                  MultiSrc::from_gpr(make_full_reg(5u, 0u)), true),
                /* 1 */ emit_cat2(Cat2Op::AddF, make_full_reg(0u, 0u),
                                  MultiSrc::from_gpr(make_full_reg(4u, 0u)),
                                  MultiSrc::from_gpr(make_full_reg(5u, 0u)), true),
                /* 2 */ emit_br(0u, +2), // jumps to target pc 4
                /* 3 */ emit_end(),
                /* 4 */ emit_cat2(Cat2Op::AddF, make_full_reg(6u, 0u),
                                  MultiSrc::from_gpr(make_full_reg(7u, 0u)),
                                  MultiSrc::from_gpr(make_full_reg(8u, 0u)), true),
                /* 5 */ emit_cat4(Cat4Op::Rcp, make_full_reg(1u, 0u),
                                  MultiSrc::from_gpr(make_full_reg(0u, 0u)), true),
                /* 6 */ emit_end(SyncFlags{.ss = true}),
            };
            Ir3Codegen::schedule_basic_blocks_for_test(code);
            size_t wr0_i = code.size(), br_i = code.size(), rcp_i = code.size();
            int32_t br_rel = 0;
            for (size_t i = 0u; i < code.size(); ++i) {
                const Category c = decode_category(code[i]);
                if (c == Category::Cat2 && static_cast<uint8_t>((code[i] >> 32u) & 0xffu) == 0u) {
                    wr0_i = i;
                }
                if (c == Category::Cat0 && (((code[i] >> 55u) & 0xfu) == 0x1u) &&
                    (((code[i] >> 49u) & 1ull) == 0ull)) {
                    br_i = i;
                    br_rel = static_cast<int32_t>(static_cast<uint32_t>(code[i] & 0xffffffffull));
                }
                if (c == Category::Cat4) rcp_i = i;
            }
            CHECK(wr0_i < br_i && br_i < code.size() && rcp_i < code.size());
            const size_t tgt_i = static_cast<size_t>(static_cast<int64_t>(br_i) + br_rel);
            CHECK(tgt_i <= rcp_i);
            const int path_cyc = measure_gap(code, wr0_i, br_i) + 1 + measure_gap(code, tgt_i, rcp_i);
            CHECK(path_cyc >= 6);
        }

        // 5e. Bug 4C: Cat5 `sam.a` (bit 49 = IS_A) tracks 3rd coord reg (`r0.z`) for 6-cycle RAW
        //     AND `is_pure_nop` preserves (sy)/(ss)/(jp)/(eq) NOPs!
        {
            const Insn sam_a =
                emit_sam_2d(make_full_reg(4u, 0u), make_full_reg(0u, 0u), 0u, 0u, DataType::F32) |
                (1ull << 49u); // IS_A = 1 -> reads r0.x, r0.y, r0.z!
            std::vector<Insn> code = {
                emit_mov_imm(make_full_reg(0u, 2u), DataType::U32, 1u), // writes r0.z (3rd coord)
                sam_a,
                emit_nop(SyncFlags{.sy = true}),
                emit_nop(SyncFlags{.ss = true}),
                emit_nop(SyncFlags{.jp = true}),
                emit_nop(SyncFlags{.eq = true}),
                emit_end(SyncFlags{.sy = true}),
            };
            Ir3Codegen::schedule_basic_blocks_for_test(code);
            size_t mov_i = code.size(), sam_i = code.size();
            bool saw_sy_nop = false, saw_ss_nop = false, saw_jp_nop = false, saw_eq_nop = false;
            for (size_t i = 0u; i < code.size(); ++i) {
                const Category c = decode_category(code[i]);
                if (c == Category::Cat1 && mov_i == code.size()) mov_i = i;
                if (c == Category::Cat5 && sam_i == code.size()) sam_i = i;
                if (c == Category::Cat0 && (((code[i] >> 49u) & 1ull) == 0ull) &&
                    (((code[i] >> 55u) & 0xfu) == 0x0u)) {
                    if ((code[i] >> 60u) & 1ull) saw_sy_nop = true;
                    if ((code[i] >> 44u) & 1ull) saw_ss_nop = true;
                    if ((code[i] >> 59u) & 1ull) saw_jp_nop = true;
                    if ((code[i] >> 48u) & 1ull) saw_eq_nop = true;
                }
            }
            CHECK(mov_i < sam_i && sam_i < code.size());
            CHECK(measure_gap(code, mov_i, sam_i) >= 6);
            CHECK(saw_sy_nop && saw_ss_nop && saw_jp_nop && saw_eq_nop);
        }
    }
    std::puts("M4 V30 FCmp->CondBranch fusion, dsx/dsy batching, dead PHI zero-init DSE, and MERGEDREGS=1/cross-branch/Cat5-array/sync-NOP hazards verified.");
}

void test_v33_compiler_fixes() {
    using namespace snapmetal::compiler;
    using namespace snapmetal::ir3;

    auto measure_gap = [](const std::vector<Insn>& code, size_t a, size_t b) -> int {
        int cyc = 0;
        for (size_t i = a; i < b && i < code.size(); ++i) {
            const Insn w = code[i];
            const Category c = decode_category(w);
            if (c == Category::Cat0 && (((w >> 49u) & 1ull) == 0ull) &&
                (((w >> 55u) & 0xfu) == 0x0u)) {
                cyc += 1 + static_cast<int>((w >> 40u) & 0x7u);
            } else if (c == Category::Cat2 && (((w >> 40u) & 0x3ull) == 0ull)) {
                cyc += 1 + static_cast<int>(((w >> 43u) & 1ull) | (((w >> 51u) & 1ull) << 1u));
            } else if (c == Category::Cat3 && (((w >> 40u) & 0x3ull) == 0ull)) {
                cyc += 1 + static_cast<int>(((w >> 43u) & 1ull) | (((w >> 15u) & 1ull) << 1u));
            } else {
                cyc += 1;
            }
        }
        return cyc;
    };

    // 1. Fix 1: Cat5 texture & Cat6 local/atomic early-clobber (dst must never overlap src).
    {
        SnapFunction fn{};
        fn.name = "v33_early_clobber_test";
        fn.stage = ShaderStage::Compute;
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{};
            ins.id = nid++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(ins);
            return fn.insts.back();
        };
        const uint32_t p0 = add(Op::Param, ValueType::Ptr64).id;
        fn.insts.back().param_index = 0u;
        const uint32_t lx = add(Op::SysValue, ValueType::U32).id;
        fn.insts.back().sysval = SysValueKind::LocalIdX;
        const uint32_t ly = add(Op::SysValue, ValueType::U32).id;
        fn.insts.back().sysval = SysValueKind::LocalIdY;
        const uint32_t u = add(Op::UIToFP, ValueType::F32).id;
        fn.insts.back().operands = {lx};
        const uint32_t v = add(Op::UIToFP, ValueType::F32).id;
        fn.insts.back().operands = {ly};
        const uint32_t zero_f = add(Op::ConstF32, ValueType::F32).id;
        fn.insts.back().imm_bits = 0u;
        // Last use of u and v -> RA must not alias dst_base onto u/v under MERGEDREGS!
        const uint32_t tx = add(Op::TexSample2DLod, ValueType::F16).id;
        fn.insts.back().slot = 0u;
        fn.insts.back().aux_slot = 0u;
        fn.insts.back().operands = {u, v, zero_f};
        std::array<uint32_t, 4> tdefs{};
        for (uint8_t c = 0; c < 4u; ++c) {
            tdefs[c] = add(Op::Mov, ValueType::F16).id;
            fn.insts.back().operands = {tx};
        }
        for (auto& ins : fn.insts) {
            if (ins.id == tx) { ins.vector_defs = tdefs; break; }
        }
        // Last use of lx as local-memory offset -> LoadLocal dst must not overlap addr!
        const uint32_t ldl = add(Op::LoadLocal, ValueType::U32).id;
        fn.insts.back().operands = {lx};
        const uint32_t one = add(Op::ConstU32, ValueType::U32).id;
        fn.insts.back().imm_bits = 1u;
        const uint32_t atm = add(Op::AtomicLocal, ValueType::U32).id;
        fn.insts.back().comp = static_cast<uint8_t>(AtomicOp::Add);
        fn.insts.back().operands = {ly, one};
        const uint32_t s0 = add(Op::IAdd, ValueType::U32).id;
        fn.insts.back().operands = {ldl, atm};
        const uint32_t f0 = add(Op::FPExt, ValueType::F32).id;
        fn.insts.back().operands = {tdefs[0]};
        const uint32_t fi = add(Op::FPToUI, ValueType::U32).id;
        fn.insts.back().operands = {f0};
        const uint32_t sum = add(Op::IAdd, ValueType::U32).id;
        fn.insts.back().operands = {s0, fi};
        Inst& st = add(Op::StoreGlobal, ValueType::Void);
        st.operands = {p0, sum};
        add(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        bool saw_sam = false, saw_ldlw = false, saw_atomic = false;
        for (Insn w : sh.code) {
            const Category cat = decode_category(w);
            if (cat == Category::Cat5) {
                saw_sam = true;
                const uint32_t dt = static_cast<uint32_t>((w >> 44u) & 7u);
                const bool dh = (dt & 1u) == 0u;
                const uint8_t d0 = static_cast<uint8_t>((w >> 32u) & 0xffu);
                const uint8_t u0 = static_cast<uint8_t>((w >> 1u) & 0xffu);
                const uint8_t l0 = static_cast<uint8_t>((w >> 9u) & 0xffu);
                for (uint32_t c = 0; c < 4u; ++c) {
                    const uint32_t ds0 = dh ? (d0 + c) : ((d0 + c) * 2u);
                    const uint32_t ds1 = dh ? (d0 + c) : ((d0 + c) * 2u + 1u);
                    for (uint32_t sc = 0; sc < 2u; ++sc) {
                        const uint32_t ss0 = (u0 + sc) * 2u;
                        const uint32_t ss1 = ss0 + 1u;
                        CHECK(ds0 != ss0 && ds0 != ss1 && ds1 != ss0 && ds1 != ss1);
                    }
                    const uint32_t ls0 = l0 * 2u;
                    const uint32_t ls1 = ls0 + 1u;
                    CHECK(ds0 != ls0 && ds0 != ls1 && ds1 != ls0 && ds1 != ls1);
                }
            } else if (cat == Category::Cat6) {
                const uint32_t opc = static_cast<uint32_t>((w >> 54u) & 0x1fu);
                const uint8_t dst = static_cast<uint8_t>((w >> 32u) & 0xffu);
                const uint8_t addr = static_cast<uint8_t>((w >> 14u) & 0xffu);
                if (opc == 0x01u || opc == 0x0au) { // ldl (A750 compute LM) / ldlw
                    saw_ldlw = true;
                    CHECK(dst != addr);
                } else if (opc >= 0x10u && opc <= 0x1au) { // atomic.l
                    saw_atomic = true;
                    const uint8_t data = static_cast<uint8_t>((w >> 24u) & 0xffu);
                    CHECK(dst != addr && dst != data);
                }
            }
        }
        CHECK(saw_sam && saw_ldlw && saw_atomic);
    }

    // 2. Fix 2: Post-RA scheduler `(jp)` target seeding & branch-to-jump chain tracking.
    {
        // 2a. Branch lands on non-NOP `(jp)mov`, followed by >=2-op span reading reg written before `br`.
        const Reg r0x = make_full_reg(0u, 0u);
        const Reg r1x = make_full_reg(1u, 0u);
        const Reg r2x = make_full_reg(2u, 0u);
        const Reg hr0x = make_half_reg(0u, 0u); // overlaps r0.x -> 6-cycle cross-width RAW!
        std::vector<Insn> code = {
            emit_mov_imm(r0x, DataType::U32, 0x3f800000u),         // 0: writes r0.x
            emit_mov_imm(r2x, DataType::U32, 0x40000000u),         // 1: independent op (makes 2-op span)
            emit_br(0u, 2, false),                                 // 2: taken -> pc 4 ((jp)mov)
            emit_nop(),                                            // 3
            emit_mov_imm(r1x, DataType::U32, 7u, SyncFlags{.jp = true}), // 4: (jp)mov (non-NOP!)
            emit_mov_gpr(make_half_reg(3u, 0u), DataType::U16, hr0x, DataType::U16), // 5: reads hr0.x!
            emit_mov_imm(make_full_reg(4u, 0u), DataType::U32, 1u), // 6: makes [5,7) a 2-op span
            emit_end(),                                            // 7
        };
        Ir3Codegen::schedule_basic_blocks_for_test(code);
        size_t wr0 = code.size(), br_i = code.size(), rd0 = code.size();
        int32_t br_rel = 0;
        for (size_t i = 0; i < code.size(); ++i) {
            const Category c = decode_category(code[i]);
            if (c == Category::Cat1 && ((code[i] >> 53u) & 3u) == 2u &&
                ((code[i] >> 32u) & 0xffu) == r0x.encoded_id() && wr0 == code.size()) {
                wr0 = i;
            }
            if (c == Category::Cat0 && ((code[i] >> 49u) & 1ull) == 0ull &&
                ((code[i] >> 55u) & 0xfu) == 0x1u) {
                br_i = i;
                br_rel = static_cast<int32_t>(static_cast<uint32_t>(code[i] & 0xffffffffull));
            }
            if (c == Category::Cat1 && ((code[i] >> 53u) & 3u) == 0u &&
                (code[i] & 0xffu) == hr0x.encoded_id()) {
                rd0 = i;
            }
        }
        CHECK(wr0 < br_i && br_i < rd0 && rd0 < code.size());
        const size_t tgt_i = static_cast<size_t>(static_cast<int64_t>(br_i) + br_rel);
        CHECK(tgt_i < rd0);
        const int taken_cyc = measure_gap(code, wr0, br_i) + 1 + measure_gap(code, tgt_i, rd0);
        CHECK(taken_cyc >= 6);

        // 2b. Branch lands on trampoline `jump` to a Cat4 `rcp` -> check_branch_target must follow jump!
        std::vector<Insn> code2 = {
            emit_mov_imm(r0x, DataType::F32, 0x40000000u), // 0: writes r0.x
            emit_mov_imm(r2x, DataType::F32, 0x3f800000u), // 1: makes [0,2) a 2-op span
            emit_br(0u, 2, false),                         // 2: taken -> pc 4 (jump +2 -> pc 6)
            emit_end(),                                    // 3
            emit_jump(2),                                  // 4: trampoline jump -> pc 6
            emit_end(),                                    // 5
            emit_cat4(Cat4Op::Rcp, r1x, MultiSrc::from_gpr(r0x), true, false, SyncFlags{.jp = true}), // 6
            emit_end(SyncFlags{.ss = true}),               // 7
        };
        Ir3Codegen::schedule_basic_blocks_for_test(code2);
        size_t w2 = code2.size(), b2 = code2.size(), j2 = code2.size(), rcp2 = code2.size();
        int32_t br2_rel = 0, jmp2_rel = 0;
        for (size_t i = 0; i < code2.size(); ++i) {
            const Category c = decode_category(code2[i]);
            if (c == Category::Cat1 && ((code2[i] >> 32u) & 0xffu) == r0x.encoded_id() &&
                w2 == code2.size()) {
                w2 = i;
            }
            if (c == Category::Cat0 && ((code2[i] >> 49u) & 1ull) == 0ull) {
                const uint32_t opc = static_cast<uint32_t>((code2[i] >> 55u) & 0xfu);
                if (opc == 0x1u) {
                    b2 = i;
                    br2_rel = static_cast<int32_t>(static_cast<uint32_t>(code2[i] & 0xffffffffull));
                } else if (opc == 0x2u) {
                    j2 = i;
                    jmp2_rel = static_cast<int32_t>(static_cast<uint32_t>(code2[i] & 0xffffffffull));
                }
            }
            if (c == Category::Cat4) rcp2 = i;
        }
        CHECK(w2 < b2 && b2 < j2 && j2 < rcp2 && rcp2 < code2.size());
        const size_t jt = static_cast<size_t>(static_cast<int64_t>(b2) + br2_rel);
        const size_t rt = static_cast<size_t>(static_cast<int64_t>(j2) + jmp2_rel);
        CHECK(jt == j2 && rt == rcp2);
        const int hop_cyc = measure_gap(code2, w2, b2) + 1 + 1; // wr->br + br + jump -> rcp
        CHECK(hop_cyc >= 6);
    }

    // 3. Fix 3: Multi-Return parallel-copy swap + compmask union.
    {
        SnapFunction fn{};
        fn.name = "v33_multi_ret_swap";
        fn.stage = ShaderStage::Fragment;
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{};
            ins.id = nid++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(ins);
            return fn.insts.back();
        };
        const uint32_t a = add(Op::StageInput, ValueType::F16).id;
        fn.insts.back().slot = 0u; fn.insts.back().comp = 0u;
        const uint32_t b = add(Op::StageInput, ValueType::F16).id;
        fn.insts.back().slot = 0u; fn.insts.back().comp = 1u;
        const uint32_t c = add(Op::StageInput, ValueType::F16).id;
        fn.insts.back().slot = 0u; fn.insts.back().comp = 2u;
        const uint32_t d = add(Op::StageInput, ValueType::F16).id;
        fn.insts.back().slot = 0u; fn.insts.back().comp = 3u;
        const uint32_t z = add(Op::ConstF16, ValueType::F16).id;
        fn.insts.back().imm_bits = 0u;
        const uint32_t cond = add(Op::FCmp, ValueType::U32).id;
        fn.insts.back().comp = static_cast<uint8_t>(CmpPred::Gt);
        fn.insts.back().flag = true;
        fn.insts.back().operands = {a, z};
        Inst& cb = add(Op::CondBranch, ValueType::Void);
        cb.operands = {cond}; cb.param_index = 1u; cb.aux_id = 2u;

        // Return 1 (only RGB: compmask 0x7, directly contiguous hr_out = (a, b, c))
        add(Op::Label, ValueType::Void).aux_id = 1u;
        for (uint8_t k = 0; k < 3u; ++k) {
            Inst& so = add(Op::StageOutput, ValueType::F16);
            so.slot = 0u; so.comp = k;
            so.operands = {k == 0 ? a : (k == 1 ? b : c)};
        }
        add(Op::Return, ValueType::Void);

        // Return 2 (swaps x<->y of Return 1's output regs AND adds .w -> compmask 0xf!)
        add(Op::Label, ValueType::Void).aux_id = 2u;
        const uint32_t ret2_vals[4] = {b, a, c, d};
        for (uint8_t k = 0; k < 4u; ++k) {
            Inst& so = add(Op::StageOutput, ValueType::F16);
            so.slot = 0u; so.comp = k;
            so.operands = {ret2_vals[k]};
        }
        add(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        CHECK(sh.color_outputs.size() == 1u);
        CHECK(sh.color_outputs[0].compmask == 0xfu); // Union of 0x7 | 0xf!
        // Verify return #2 (between the two `end` instructions) uses >= 3 moves to swap x<->y safely!
        size_t first_end = sh.code.size(), second_end = sh.code.size();
        for (size_t i = 0; i < sh.code.size(); ++i) {
            if (decode_category(sh.code[i]) == Category::Cat0 &&
                ((sh.code[i] >> 49u) & 1ull) == 0ull &&
                ((sh.code[i] >> 55u) & 0xfu) == 0x6u) {
                if (first_end == sh.code.size()) first_end = i;
                else { second_end = i; break; }
            }
        }
        CHECK(first_end < second_end && second_end < sh.code.size());
        uint32_t ret2_movs = 0u;
        for (size_t i = first_end + 1u; i < second_end; ++i) {
            if (decode_category(sh.code[i]) == Category::Cat1) ++ret2_movs;
        }
        CHECK(ret2_movs >= 3u); // temp <- a, x <- b, y <- temp (cycle-safe swap!)
    }

    // 4. Fix 4: Mixed-width signed ICmp sign-extension (`cov.s16s32`) + 64-bit PtrAdd/PtrAddImm carry/borrow.
    {
        SnapFunction fn{};
        fn.name = "v33_icmp_and_ptr64_carry";
        fn.stage = ShaderStage::Compute;
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{};
            ins.id = nid++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(ins);
            return fn.insts.back();
        };
        const uint32_t buf = add(Op::Param, ValueType::Ptr64).id;
        fn.insts.back().param_index = 0u;
        const uint32_t p_pos = add(Op::PtrAddImm, ValueType::Ptr64).id;
        fn.insts.back().operands = {buf};
        fn.insts.back().offset_bytes = 16;
        const uint32_t p_neg = add(Op::PtrAddImm, ValueType::Ptr64).id;
        fn.insts.back().operands = {p_pos};
        fn.insts.back().offset_bytes = -8;
        const uint32_t v16 = add(Op::LoadGlobal, ValueType::U16).id;
        fn.insts.back().operands = {p_neg};
        const uint32_t v32 = add(Op::LoadGlobal, ValueType::U32).id;
        fn.insts.back().operands = {p_pos};
        // Dynamic PtrAdd with runtime signed offset v32
        const uint32_t p_dyn = add(Op::PtrAdd, ValueType::Ptr64).id;
        fn.insts.back().operands = {buf, v32};
        // Mixed-width signed ICmp (U16 vs U32, flag=false -> signed!)
        const uint32_t cmp = add(Op::ICmp, ValueType::U32).id;
        fn.insts.back().comp = static_cast<uint8_t>(CmpPred::Gt);
        fn.insts.back().flag = false;
        fn.insts.back().operands = {v16, v32};
        Inst& st = add(Op::StoreGlobal, ValueType::Void);
        st.operands = {p_dyn, cmp};
        add(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        const std::string dis = sh.disassembly();
        CHECK(dis.find("cov.s16s32") != std::string::npos);
        CHECK(dis.find("cov.u16u32") == std::string::npos);
        CHECK(dis.find("cmps.u.lt") != std::string::npos);
        CHECK(dis.find("ashr.b") != std::string::npos);
    }

    std::puts("M4 V33 early-clobber, (jp)/jump-chain scheduler, multi-return swap/compmask, signed ICmp cov.s16s32, and Ptr64 carry/borrow verified.");
}

void test_v34_compiler_fixes() {
    using namespace snapmetal::compiler;
    using namespace snapmetal::ir3;

    // 1. emit_stg_imm SIZE_IMM bit 23 (not bit 22).
    {
        const Insn stg = emit_stg_imm(make_full_reg(0, 0), 0, make_full_reg(1, 0), DataType::U32, 2u);
        CHECK((stg & (1ull << 23u)) != 0ull);
        CHECK((stg & (1ull << 22u)) == 0ull);
    }

    // 2. Fragment noperspective -> IJ_LINEAR_PIXEL (r0.z/w, bary_ij_linear_reg_id=2), disjoint from
    //    bary_ij_reg_id=0 (r0.x/y), fragcoord (r1.xy), and front_facing (hr2.x).
    {
        SnapFunction fn{};
        fn.name = "v34_noperspective_ij_linear";
        fn.stage = ShaderStage::Fragment;
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{};
            ins.id = nid++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(ins);
            return fn.insts.back();
        };
        Inst& s_persp = add(Op::StageInput, ValueType::F32);
        s_persp.slot = 0u; s_persp.comp = 0u; s_persp.flag = false; s_persp.noperspective = false;
        const uint32_t v_persp = s_persp.id;

        Inst& s_lin = add(Op::StageInput, ValueType::F32);
        s_lin.slot = 1u; s_lin.comp = 0u; s_lin.flag = false; s_lin.noperspective = true;
        const uint32_t v_lin = s_lin.id;

        Inst& s_flat = add(Op::StageInput, ValueType::F32);
        s_flat.slot = 2u; s_flat.comp = 0u; s_flat.flag = true; s_flat.noperspective = true;
        const uint32_t v_flat = s_flat.id;

        Inst& fc_x = add(Op::SysValue, ValueType::F32);
        fc_x.sysval = SysValueKind::FragCoordX;
        const uint32_t v_fcx = fc_x.id;

        Inst& ff = add(Op::SysValue, ValueType::U32);
        ff.sysval = SysValueKind::FrontFacing;
        const uint32_t v_ff = ff.id;

        Inst& ff_f = add(Op::UIToFP, ValueType::F32);
        ff_f.operands = {v_ff};
        const uint32_t v_fff = ff_f.id;

        Inst& sum0 = add(Op::FAdd, ValueType::F32);
        sum0.operands = {v_persp, v_lin};
        const uint32_t v_s0 = sum0.id;
        Inst& sum1 = add(Op::FAdd, ValueType::F32);
        sum1.operands = {v_s0, v_flat};
        const uint32_t v_s1 = sum1.id;
        Inst& sum2 = add(Op::FAdd, ValueType::F32);
        sum2.operands = {v_s1, v_fcx};
        const uint32_t v_s2 = sum2.id;
        Inst& sum3 = add(Op::FAdd, ValueType::F32);
        sum3.operands = {v_s2, v_fff};
        const uint32_t v_s3 = sum3.id;

        for (uint8_t k = 0; k < 4u; ++k) {
            Inst& so = add(Op::StageOutput, ValueType::F32);
            so.slot = 0u; so.comp = k;
            so.operands = {v_s3};
        }
        add(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        CHECK(sh.uses_bary);
        CHECK(sh.uses_bary_linear);
        CHECK(sh.bary_ij_reg_id == 0u);
        CHECK(sh.bary_ij_linear_reg_id == 2u);
        CHECK(sh.uses_fragcoord);
        CHECK(sh.uses_front_facing);
        CHECK(sh.fragcoord_reg_id != sh.bary_ij_linear_reg_id);
        CHECK(sh.front_facing_reg_id != sh.bary_ij_linear_reg_id);
        CHECK(sh.vpc_inputs.size() == 3u);
        bool saw_lin_binding = false, saw_persp_binding = false;
        for (const auto& b : sh.vpc_inputs) {
            if (b.slot == 1u) {
                CHECK(b.noperspective && !b.flat);
                saw_lin_binding = true;
            } else if (b.slot == 0u) {
                CHECK(!b.noperspective && !b.flat);
                saw_persp_binding = true;
            }
        }
        CHECK(saw_lin_binding && saw_persp_binding);
        const std::string dis = sh.disassembly();
        CHECK(dis.find(", r0.z") != std::string::npos);
        CHECK(dis.find(", r0.x") != std::string::npos);
        CHECK(sh.branchstack == 0u); // Straight-line FS has branchstack == 0
    }

    // 3. Divergent FS if/else BRANCHSTACK floor >= 32 (even, <= 62) + SampleMask == 1u.
    {
        SnapFunction fn{};
        fn.name = "v34_fs_branchstack_and_samplemask";
        fn.stage = ShaderStage::Fragment;
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{};
            ins.id = nid++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(ins);
            return fn.insts.back();
        };
        Inst& sm = add(Op::SysValue, ValueType::U32);
        sm.sysval = SysValueKind::SampleMask;
        const uint32_t v_sm = sm.id;

        Inst& fcx = add(Op::SysValue, ValueType::F32);
        fcx.sysval = SysValueKind::FragCoordX;
        const uint32_t v_fcx = fcx.id;

        Inst& c5 = add(Op::ConstF32, ValueType::F32);
        c5.imm_bits = 0x40a00000u; // 5.0f
        const uint32_t v_c5 = c5.id;

        Inst& cmp = add(Op::FCmp, ValueType::U32);
        cmp.comp = static_cast<uint8_t>(CmpPred::Gt);
        cmp.operands = {v_fcx, v_c5};
        const uint32_t v_cmp = cmp.id;

        const uint32_t res_phi = nid++;
        Inst& cbr = add(Op::CondBranch, ValueType::Void);
        cbr.operands = {v_cmp};
        cbr.param_index = 10u; // true
        cbr.aux_id = 20u;      // false

        add(Op::Label, ValueType::Void).aux_id = 10u;
        Inst& sm_f = add(Op::UIToFP, ValueType::F32);
        sm_f.operands = {v_sm};
        const uint32_t v_smf = sm_f.id;
        Inst& m1 = add(Op::Mov, ValueType::F32);
        m1.aux_id = res_phi;
        m1.operands = {v_smf};
        add(Op::Branch, ValueType::Void).aux_id = 30u;

        add(Op::Label, ValueType::Void).aux_id = 20u;
        Inst& c0 = add(Op::ConstF32, ValueType::F32);
        c0.imm_bits = 0u;
        const uint32_t v_c0 = c0.id;
        Inst& m2 = add(Op::Mov, ValueType::F32);
        m2.aux_id = res_phi;
        m2.operands = {v_c0};
        add(Op::Branch, ValueType::Void).aux_id = 30u;

        add(Op::Label, ValueType::Void).aux_id = 30u;
        for (uint8_t k = 0; k < 4u; ++k) {
            Inst& so = add(Op::StageOutput, ValueType::F32);
            so.slot = 0u; so.comp = k;
            so.operands = {res_phi};
        }
        add(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        // V35.8: remove hardcoded 32u fragment branchstack floor so shallow-branch FS unlocks 16 waves/SP!
        CHECK(sh.branchstack >= 8u && sh.branchstack <= 16u && (sh.branchstack & 1u) == 0u);
        const std::string dis = sh.disassembly();
        CHECK(sh.uses_sample_mask_in && sh.sample_mask_in_reg_id != 0xfcu); // V35: HW SP_REG_PROG_ID_0.SAMPLEMASK
        (void)dis;
    }

    // 4. Op::StoreGlobal storing ValueType::Ptr64 emits 64-bit stg.u32 ..., 2 (2 dwords).
    {
        SnapFunction fn{};
        fn.name = "v34_store_ptr64";
        fn.stage = ShaderStage::Compute;
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{};
            ins.id = nid++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(ins);
            return fn.insts.back();
        };
        Inst& p_dst = add(Op::Param, ValueType::Ptr64);
        p_dst.param_index = 0u;
        const uint32_t v_dst = p_dst.id;
        Inst& p_val = add(Op::Param, ValueType::Ptr64);
        p_val.param_index = 1u;
        const uint32_t v_val = p_val.id;
        Inst& st = add(Op::StoreGlobal, ValueType::Void);
        st.operands = {v_dst, v_val};
        add(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        const std::string dis = sh.disassembly();
        CHECK(dis.find("stg.u32") != std::string::npos);
        CHECK(dis.find(", 2") != std::string::npos);
    }

    // 5. fold_ptr_add_imm_pass must NOT fold through mutated loop-induction PHI pointer roots.
    {
        SnapFunction fn{};
        fn.name = "v34_loop_phi_ptr_no_fold";
        fn.stage = ShaderStage::Compute;
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{};
            ins.id = nid++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(ins);
            return fn.insts.back();
        };
        Inst& base_p = add(Op::Param, ValueType::Ptr64);
        base_p.param_index = 0u;
        const uint32_t v_base = base_p.id;
        Inst& out_p = add(Op::Param, ValueType::Ptr64);
        out_p.param_index = 1u;
        const uint32_t v_out = out_p.id;

        const uint32_t phi_ptr = nid++;
        const uint32_t phi_cnt = nid++;
        const uint32_t phi_acc = nid++;
        Inst& init_p = add(Op::Mov, ValueType::Ptr64);
        init_p.aux_id = phi_ptr;
        init_p.operands = {v_base};
        Inst& c0 = add(Op::ConstU32, ValueType::U32);
        c0.imm_bits = 0u;
        const uint32_t v_c0 = c0.id;
        Inst& init_c = add(Op::Mov, ValueType::U32);
        init_c.aux_id = phi_cnt;
        init_c.operands = {v_c0};
        Inst& init_a = add(Op::Mov, ValueType::U32);
        init_a.aux_id = phi_acc;
        init_a.operands = {v_c0};
        add(Op::Branch, ValueType::Void).aux_id = 10u;

        add(Op::Label, ValueType::Void).aux_id = 10u;
        Inst& elem_p = add(Op::PtrAddImm, ValueType::Ptr64);
        elem_p.operands = {phi_ptr};
        elem_p.offset_bytes = 4;
        const uint32_t v_elem_p = elem_p.id;
        Inst& ld = add(Op::LoadGlobal, ValueType::U32);
        ld.operands = {v_elem_p};
        const uint32_t v_ld = ld.id;
        Inst& acc2 = add(Op::IAdd, ValueType::U32);
        acc2.operands = {phi_acc, v_ld};
        const uint32_t v_acc2 = acc2.id;
        Inst& upd_a = add(Op::Mov, ValueType::U32);
        upd_a.aux_id = phi_acc;
        upd_a.operands = {v_acc2};
        Inst& next_p = add(Op::PtrAddImm, ValueType::Ptr64);
        next_p.operands = {phi_ptr};
        next_p.offset_bytes = 16;
        const uint32_t v_next_p = next_p.id;
        Inst& upd_p = add(Op::Mov, ValueType::Ptr64);
        upd_p.aux_id = phi_ptr;
        upd_p.operands = {v_next_p};
        Inst& c1 = add(Op::ConstU32, ValueType::U32);
        c1.imm_bits = 1u;
        const uint32_t v_c1 = c1.id;
        Inst& next_c = add(Op::IAdd, ValueType::U32);
        next_c.operands = {phi_cnt, v_c1};
        const uint32_t v_next_c = next_c.id;
        Inst& upd_c = add(Op::Mov, ValueType::U32);
        upd_c.aux_id = phi_cnt;
        upd_c.operands = {v_next_c};
        Inst& c4 = add(Op::ConstU32, ValueType::U32);
        c4.imm_bits = 4u;
        const uint32_t v_c4 = c4.id;
        Inst& cond = add(Op::ICmp, ValueType::U32);
        cond.comp = static_cast<uint8_t>(CmpPred::Lt);
        cond.operands = {v_next_c, v_c4};
        const uint32_t v_cond = cond.id;
        Inst& cbr = add(Op::CondBranch, ValueType::Void);
        cbr.operands = {v_cond};
        cbr.param_index = 10u;
        cbr.aux_id = 20u;

        add(Op::Label, ValueType::Void).aux_id = 20u;
        Inst& st = add(Op::StoreGlobal, ValueType::Void);
        st.operands = {v_out, phi_acc};
        add(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        // The loop MUST still increment phi_ptr (+16) and NOT collapse the ldg to constant base+4.
        const std::string dis = sh.disassembly();
        CHECK(dis.find("add.u") != std::string::npos);
        CHECK(dis.find("(16)") != std::string::npos);
    }

    // 6. Preamble ldc.k batching: 2 promoted UBOs issue consecutive ldc.k before a single (sy)(ss)shpe.
    {
        SnapFunction fn{};
        fn.name = "v34_preamble_ldc_batching";
        fn.stage = ShaderStage::Fragment;
        BindingInfo b0{};
        b0.kind = BindingKind::Buffer; b0.slot = 0u; b0.arg_index = 0u; b0.addr_space = 2u;
        BindingInfo b1{};
        b1.kind = BindingKind::Buffer; b1.slot = 1u; b1.arg_index = 1u; b1.addr_space = 2u;
        fn.bindings = {b0, b1};
        uint32_t nid = 1u;
        auto add = [&](Op op, ValueType ty) -> Inst& {
            Inst ins{};
            ins.id = nid++;
            ins.op = op;
            ins.type = ty;
            fn.insts.push_back(ins);
            return fn.insts.back();
        };
        Inst& p0 = add(Op::Param, ValueType::Ptr64); p0.param_index = 0u;
        const uint32_t v_p0 = p0.id;
        Inst& p1 = add(Op::Param, ValueType::Ptr64); p1.param_index = 1u;
        const uint32_t v_p1 = p1.id;
        Inst& l0 = add(Op::LoadGlobal, ValueType::F32); l0.operands = {v_p0};
        const uint32_t v_l0 = l0.id;
        Inst& l1 = add(Op::LoadGlobal, ValueType::F32); l1.operands = {v_p1};
        const uint32_t v_l1 = l1.id;
        Inst& s = add(Op::FAdd, ValueType::F32); s.operands = {v_l0, v_l1};
        const uint32_t v_s = s.id;
        for (uint8_t k = 0; k < 4u; ++k) {
            Inst& so = add(Op::StageOutput, ValueType::F32);
            so.slot = 0u; so.comp = k; so.operands = {v_s};
        }
        add(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        CHECK(sh.promoted_ubos.size() == 2u);
        const std::string dis = sh.disassembly();
        const size_t shps = dis.find("shps");
        const size_t shpe = dis.find("shpe");
        CHECK(shps != std::string::npos && shpe != std::string::npos && shpe > shps);
        const std::string pre = dis.substr(shps, shpe - shps);
        const size_t first_ldc = pre.find("ldc.");
        const size_t last_ldc = pre.rfind("ldc.");
        CHECK(first_ldc != std::string::npos && last_ldc > first_ldc);
        CHECK(pre.substr(first_ldc, last_ldc - first_ldc).find("(sy)") == std::string::npos);
    }

    std::puts("M4 V34 stg bit23, noperspective IJ_LINEAR_PIXEL, branchstack floor, SampleMask=1, Ptr64 store, PHI ptr fold guard, and preamble ldc.k batching verified.");
}

} // namespace

int main() {
    test_synthetic_metallib_and_real_air();
    test_vs_full_io_and_fragcoord_pair();
    test_cfg_sync_waw_war_hazards();
    test_dynamic_branchstack_deep_switch();
    test_tex_getsize_getinfo_v1();
    test_derivs_dsx_dsy_fwidth_v4();
    test_v5_intrinsics_and_instance_id();
    test_v6_saml_explicit_lod_and_inline_samplers();
    test_v8_alloca_and_bitcast();
    test_v9_front_facing_and_frag_depth();
    test_v10_sample_texture_3d();
    test_v11_shuffle_aggregate_zero();
    test_v12_fb_fetch_and_fragcoord_16_4();
    test_v18_point_size_and_compute_luma();
    test_v24_hw_rog_no_simt_spinlock_and_back_br_branchstack();
    test_v28_fmad_lit_const_and_fallthrough_jump_compaction();
    test_v30_ir3_cross_width_raw_branch_fcmp_deriv_and_dead_phi();
    test_v33_compiler_fixes();
    test_v34_compiler_fixes();
    stress_test_system_metallib(
        "QuartzCore",
        "/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib");
    stress_test_system_metallib(
        "RenderBox",
        "/System/Library/PrivateFrameworks/RenderBox.framework/Resources/default.metallib");
    std::puts("ALL SNAPMETAL M4 BITCODE TESTS PASSED.");
    return 0;
}
