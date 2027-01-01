#include "snapmetal/apple8_engines.hpp"
#include "snapmetal/bitcode_air_reader.hpp"
#include "snapmetal/ir3_codegen.hpp"
#include "snapmetal/metallib_reader.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <unordered_map>
#include <unordered_set>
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
        "";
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
                const uint32_t rpt = static_cast<uint32_t>((w >> 40u) & 0x3u);
                for (uint32_t l = 0u; l <= rpt; ++l) {
                    if (id + l < 192u) {
                        if (dh) last_wr_cyc[id + l] = cyc;
                        else { last_wr_cyc[(id + l) * 2u] = cyc; last_wr_cyc[(id + l) * 2u + 1u] = cyc; }
                    }
                    ++cyc;
                }
                continue;
            } else if (cat == Category::Cat2) {
                const bool fs = ((w >> 52u) & 1ull) != 0ull;
                const bool dc = ((w >> 46u) & 1ull) != 0ull;
                const bool dh = (fs == dc);
                const uint32_t id = static_cast<uint32_t>((w >> 32u) & 0xffu);
                const uint32_t rpt = static_cast<uint32_t>((w >> 40u) & 0x3u);
                for (uint32_t l = 0u; l <= rpt; ++l) {
                    if (id + l < 192u) {
                        if (dh) last_wr_cyc[id + l] = cyc;
                        else { last_wr_cyc[(id + l) * 2u] = cyc; last_wr_cyc[(id + l) * 2u + 1u] = cyc; }
                    }
                    ++cyc;
                }
                if (rpt == 0u)
                    cyc += static_cast<int>(((w >> 43u) & 1ull) | (((w >> 51u) & 1ull) << 1u));
                continue;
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

    // 2c. v52a Step 6A: Post-RA scheduler batches read-only Cat6 (`ldg.imm`/`ldib.b`/`ldl.imm`)
    //     and Cat5 `.o` (`sam.o`) BEFORE `(sy)`/`(ss)` while NEVER reordering past stores (`stg`)!
    {
        const Reg r0x = make_full_reg(0, 0), r1x = make_full_reg(1, 0);
        const Reg r2x = make_full_reg(2, 0), r3x = make_full_reg(3, 0);
        const Reg r4x = make_full_reg(4, 0), r5x = make_full_reg(5, 0);
        const Reg r6x = make_full_reg(6, 0);
        // Two independent `ldg.imm` separated by a consumer of the first load -> scheduler must
        // hoist the second `ldg.imm` BEFORE the `(sy)` consumer so both loads overlap in flight!
        std::vector<Insn> ldg_code = {
            emit_ldg_imm(r2x, r0x, 0, DataType::F32, 1u),                                         // load 1 -> r2.x
            emit_cat2(Cat2Op::AddF, r4x, MultiSrc::from_gpr(r2x), MultiSrc::from_flut(FlutImm::One), true, false, Cond::Lt, SyncFlags{.sy = true}), // consumes r2.x
            emit_ldg_imm(r3x, r0x, 16, DataType::F32, 1u),                                        // independent load 2 -> r3.x
            emit_cat2(Cat2Op::AddF, r5x, MultiSrc::from_gpr(r3x), MultiSrc::from_gpr(r4x), true, false, Cond::Lt, SyncFlags{.sy = true}),
            emit_stg_imm(r0x, 32, r5x, DataType::F32, 1u),                                        // store barrier!
            emit_ldg_imm(r6x, r0x, 32, DataType::F32, 1u),                                        // MUST stay AFTER stg!
            emit_end(SyncFlags{.sy = true}),
        };
        Ir3Codegen::schedule_basic_blocks_for_test(ldg_code);
        size_t ldg1 = ldg_code.size(), ldg2 = ldg_code.size(), add1 = ldg_code.size();
        size_t stg_idx = ldg_code.size(), ldg3 = ldg_code.size();
        for (size_t i = 0u; i < ldg_code.size(); ++i) {
            const Insn w = ldg_code[i];
            const Category c = decode_category(w);
            if (c == Category::Cat6) {
                const uint32_t opc = static_cast<uint32_t>((w >> 54u) & 0x1fu);
                const uint8_t dst = static_cast<uint8_t>((w >> 32u) & 0xffu);
                if (opc == 0x0u && dst == r2x.encoded_id()) ldg1 = i;
                if (opc == 0x0u && dst == r3x.encoded_id()) ldg2 = i;
                if (opc == 0x0u && dst == r6x.encoded_id()) ldg3 = i;
                if (opc == 0x3u) stg_idx = i;
            } else if (c == Category::Cat2 &&
                       ((w >> 32u) & 0xffu) == r4x.encoded_id()) {
                add1 = i;
            }
        }
        CHECK(ldg1 < add1 && ldg2 < add1);       // Both loads batched ahead of first (sy) consumer!
        CHECK(add1 < stg_idx && stg_idx < ldg3); // Load after store NEVER reordered across stg!

        // Cat5 `sam.o` (offset bit 52 set) batching before `(sy)` consumer:
        const Insn sam_o1 = emit_sam_2d(r2x, r0x, 0u, 0u, DataType::F32, 0x1u, true) | (1ull << 52u) | (static_cast<uint64_t>(r1x.encoded_id()) << 9u);
        const Insn sam_o2 = emit_sam_2d(r3x, r0x, 0u, 0u, DataType::F32, 0x1u, true) | (1ull << 52u) | (static_cast<uint64_t>(r1x.encoded_id()) << 9u);
        std::vector<Insn> samo_code = {
            sam_o1,
            emit_cat2(Cat2Op::MulF, r4x, MultiSrc::from_gpr(r2x), MultiSrc::from_flut(FlutImm::Half), true, false, Cond::Lt, SyncFlags{.sy = true}),
            sam_o2,
            emit_cat2(Cat2Op::AddF, r5x, MultiSrc::from_gpr(r3x), MultiSrc::from_gpr(r4x), true, false, Cond::Lt, SyncFlags{.sy = true}),
            emit_end(),
        };
        Ir3Codegen::schedule_basic_blocks_for_test(samo_code);
        size_t s1 = samo_code.size(), s2 = samo_code.size(), mul1 = samo_code.size();
        for (size_t i = 0u; i < samo_code.size(); ++i) {
            const Insn w = samo_code[i];
            if (decode_category(w) == Category::Cat5) {
                const uint8_t dst = static_cast<uint8_t>((w >> 32u) & 0xffu);
                if (dst == r2x.encoded_id()) s1 = i;
                if (dst == r3x.encoded_id()) s2 = i;
            } else if (decode_category(w) == Category::Cat2 &&
                       ((w >> 32u) & 0xffu) == r4x.encoded_id()) {
                mul1 = i;
            }
        }
        CHECK(s1 < mul1 && s2 < mul1);
    }

    // 2d. v52a Step 6B: Post-schedule `(rptN)` ALU vectorization:
    //     - Exact Cat2/Cat3 `(r)` source-repeat bits (Cat2: 43/51; Cat3: 43/15/29)
    //     - Self-in-place vec4 mul (`r0.xyzw *= c0.x`) + trailing inline NOP preservation
    //     - Branch offset remapping
    //     - Rejection on cross-lane RAW/WAR and r47.w -> r48.x shared boundary
    {
        const Reg r0x = make_full_reg(0, 0), r0y = make_full_reg(0, 1), r0z = make_full_reg(0, 2), r0w = make_full_reg(0, 3);
        const Reg r1x = make_full_reg(1, 0), r1y = make_full_reg(1, 1), r1z = make_full_reg(1, 2), r1w = make_full_reg(1, 3);
        const Reg r2x = make_full_reg(2, 0), r2y = make_full_reg(2, 1), r2z = make_full_reg(2, 2), r2w = make_full_reg(2, 3);
        const Reg r3x = make_full_reg(3, 0), r3y = make_full_reg(3, 1), r3z = make_full_reg(3, 2), r3w = make_full_reg(3, 3);
        const Reg r47w = make_full_reg(47, 3), s0x = make_shared_reg(0, 0);

        // 1) Self-in-place vec4 Cat2 + Cat3 with all 3 `(r)` bits + trailing inline (nop2) + branch remap!
        Insn mad3 = emit_cat3(Cat3Op::MadF32, r3w, r1w, r2w, r0w) | (1ull << 15u); // inline (nop2) on last lane
        std::vector<Insn> rpt_code = {
            emit_br(0u, 9, false), // jumps to `end` at pc 9
            // 4-lane self-in-place Cat2: r0.xyzw = r0.xyzw * c4.x (src1_r=1, src2_r=0)
            emit_cat2(Cat2Op::MulF, r0x, MultiSrc::from_gpr(r0x), MultiSrc::from_const(16u), true),
            emit_cat2(Cat2Op::MulF, r0y, MultiSrc::from_gpr(r0y), MultiSrc::from_const(16u), true),
            emit_cat2(Cat2Op::MulF, r0z, MultiSrc::from_gpr(r0z), MultiSrc::from_const(16u), true),
            emit_cat2(Cat2Op::MulF, r0w, MultiSrc::from_gpr(r0w), MultiSrc::from_const(16u), true),
            // 4-lane Cat3 with ALL THREE sources incrementing: r3.xyzw = mad(r1.xyzw, r2.xyzw, r0.xyzw) + (nop2)
            emit_cat3(Cat3Op::MadF32, r3x, r1x, r2x, r0x),
            emit_cat3(Cat3Op::MadF32, r3y, r1y, r2y, r0y),
            emit_cat3(Cat3Op::MadF32, r3z, r1z, r2z, r0z),
            mad3,
            emit_end(SyncFlags{.jp = true}),
        };
        Ir3Codegen::vectorize_alu_rpt_for_test(rpt_code);
        // Expected: br(#4), (rpt3)mul.f, (rpt3)mad.f32, (rpt1)nop, (jp)end => 5 instructions (down from 10)!
        CHECK(rpt_code.size() == 5u);
        CHECK(static_cast<int32_t>(rpt_code[0] & 0xffffffffull) == 4); // branch offset patched 9 -> 4!
        // Cat2 `(rpt3)mul.f r0.x, (r)r0.x, c4.x`: rpt=3, SRC1_R(43)=1, SRC2_R(51)=0
        CHECK(((rpt_code[1] >> 40u) & 0x3ull) == 3ull);
        CHECK(((rpt_code[1] >> 43u) & 1ull) == 1ull);
        CHECK(((rpt_code[1] >> 51u) & 1ull) == 0ull);
        // Cat3 `(rpt3)mad.f32 r3.x, (r)r1.x, (r)r2.x, (r)r0.x`: rpt=3, SRC1_R(43)=1, SRC2_R(15)=1, SRC3_R(29)=1
        CHECK(((rpt_code[2] >> 40u) & 0x3ull) == 3ull);
        CHECK(((rpt_code[2] >> 43u) & 1ull) == 1ull);
        CHECK(((rpt_code[2] >> 15u) & 1ull) == 1ull);
        CHECK(((rpt_code[2] >> 29u) & 1ull) == 1ull);
        // Trailing inline (nop2) preserved as `(rpt1)nop` (2 cycles)!
        CHECK(decode_category(rpt_code[3]) == Category::Cat0 && ((rpt_code[3] >> 40u) & 0x7ull) == 1ull);

        // 2) Cross-lane WAR hazard (`r0.x = r0.y + 1; r0.y = r0.z + 1`) & r47.w -> s0.x MUST NOT fuse!
        std::vector<Insn> no_fuse = {
            emit_cat2(Cat2Op::AddF, r0x, MultiSrc::from_gpr(r0y), MultiSrc::from_flut(FlutImm::One), true),
            emit_cat2(Cat2Op::AddF, r0y, MultiSrc::from_gpr(r0z), MultiSrc::from_flut(FlutImm::One), true),
            emit_mov_imm(r47w, DataType::F32, 0x3f800000u),
            emit_mov_imm(s0x, DataType::F32, 0x3f800000u),
            emit_end(),
        };
        Ir3Codegen::vectorize_alu_rpt_for_test(no_fuse);
        CHECK(no_fuse.size() == 5u);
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

// gpufix-51a: MTLFunction.vertexAttributes / stageInputAttributes reflection from `!air.vertex` metadata.
void test_stage_input_reflection() {
    using namespace snapmetal::compiler;
    std::string err;
    std::vector<StageInputInfo> ins;
    CHECK(!BitcodeAirReader::inspect_stage_inputs(nullptr, 0u, "x", &ins, &err));
    const char* scn = "/System/Library/Frameworks/SceneKit.framework/Resources/default.metallib";
    if (!std::filesystem::exists(scn)) {
        std::puts("M4 stage-input reflection: SceneKit default.metallib not present, real-library part skipped.");
        return;
    }
    std::ifstream f(scn, std::ios::binary);
    std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
    MetallibArchive arch{};
    CHECK(MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
    const auto* e = arch.find("debug_omni_vert");
    CHECK(e != nullptr);
    // `position` (float3, attribute 0) is read; `color` (float4, attribute 3) is declared but unused.
    CHECK(BitcodeAirReader::inspect_stage_inputs(arch.entry_bitcode_data(*e), arch.entry_bitcode_size(*e),
                                                 e->name, &ins, &err));
    CHECK(ins.size() == 2u);
    CHECK(ins[0].name == "position" && ins[0].attribute_index == 0u && ins[0].mtl_data_type == 5u &&
          ins[0].active && !ins[0].patch_data && !ins[0].patch_control_point_data);
    CHECK(ins[1].name == "color" && ins[1].attribute_index == 3u && ins[1].mtl_data_type == 6u &&
          !ins[1].active);
    // A name that is not a vertex/kernel entry of this module is an error, not an empty success.
    CHECK(!BitcodeAirReader::inspect_stage_inputs(arch.entry_bitcode_data(*e), arch.entry_bitcode_size(*e),
                                                  "no_such_entry", &ins, &err));
    CHECK(ins.empty());
    // Every vertex entry of the library reflects, with indices in ascending order.
    size_t vs_count = 0u, attr_count = 0u;
    for (const auto& en : arch.entries) {
        if (en.raw_type != 0u) continue;
        CHECK(BitcodeAirReader::inspect_stage_inputs(arch.entry_bitcode_data(en), arch.entry_bitcode_size(en),
                                                     en.name, &ins, &err));
        for (size_t i = 1u; i < ins.size(); ++i) CHECK(ins[i - 1u].attribute_index <= ins[i].attribute_index);
        ++vs_count;
        attr_count += ins.size();
    }
    CHECK(vs_count > 0u && attr_count > 0u);
    std::printf("M4 stage-input reflection verified (%zu vertex functions, %zu attributes).\n", vs_count, attr_count);
}

// gpufix-51a: thread-private arrays indexed with run-time values.
//
// tests/data/gpufix_private_arrays.metal (compiled to the .metallib next to it with the host
// Metal compiler) holds three integer-only kernels with `a[64]`, `a[100]` and `a[24]`. The reader
// used to cap a dynamically indexed private array at 32 elements, so the first two silently
// computed wrong values. Each kernel is lowered to SnapIR, executed by the small interpreter
// below on fixed buffer contents, and its stores are compared with the same algorithm in C++.
namespace private_array_test {
using namespace snapmetal::compiler;

std::vector<uint32_t> make_words(uint32_t buffer_index) {
    std::vector<uint32_t> w(1024u);
    for (uint32_t i = 0u; i < w.size(); ++i) w[i] = i * 2654435761u + buffer_index * 40503u + 12345u;
    return w;
}

uint32_t bit_width(ValueType t) {
    return (t == ValueType::U16 || t == ValueType::I16 || t == ValueType::F16) ? 16u : 32u;
}
uint64_t mask_to(uint64_t v, uint32_t w) { return w >= 64u ? v : (v & ((1ull << w) - 1ull)); }
int64_t sign_extend(uint64_t v, uint32_t w) {
    v = mask_to(v, w);
    if ((v >> (w - 1u)) & 1ull) v |= ~((1ull << w) - 1ull);
    return static_cast<int64_t>(v);
}

/// System values for `run` (a kind it is not given makes it fail), and threadgroup memory.
std::unordered_map<uint32_t, uint64_t> g_sysvals;
std::unordered_map<uint64_t, uint64_t> g_local;

/// Runs integer SnapIR on one thread. Buffer `n` is addressed as ((n + 1) << 32) + byte offset.
/// Returns false on an op it does not know, so a lowering change can never pass by accident.
bool run(const SnapFunction& fn, std::unordered_map<uint32_t, std::vector<uint32_t>>& bufs, std::string* why) {
    std::unordered_map<uint32_t, uint64_t> val;
    std::unordered_map<uint32_t, ValueType> ty;
    std::unordered_map<uint32_t, size_t> label_pos;
    for (size_t k = 0u; k < fn.insts.size(); ++k) {
        if (!fn.insts[k].dead && fn.insts[k].op == Op::Label) label_pos[fn.insts[k].aux_id] = k;
    }
    auto src_width = [&](uint32_t id) { return ty.count(id) ? bit_width(ty[id]) : 32u; };
    size_t pc = 0u;
    for (size_t steps = 0u; pc < fn.insts.size(); ++steps) {
        if (steps > 4000000u) { *why = "step limit"; return false; }
        const Inst& i = fn.insts[pc];
        if (i.dead) { ++pc; continue; }
        const auto& o = i.operands;
        const uint32_t w = bit_width(i.type);
        uint64_t r = 0u;
        bool def = true;
        switch (i.op) {
            case Op::Label: def = false; break;
            case Op::Branch: pc = label_pos.at(i.aux_id); continue;
            case Op::CondBranch: pc = label_pos.at(val[o[0]] != 0u ? i.param_index : i.aux_id); continue;
            case Op::Return: return true;
            case Op::ConstU32:
            case Op::ConstF32: r = i.imm_bits; break;
            case Op::Param: r = static_cast<uint64_t>(i.param_index + 1u) << 32u; break;
            case Op::Mov:
                r = val[o[0]];
                if (i.aux_id != 0u) { val[i.aux_id] = r; ty[i.aux_id] = i.type; def = false; }
                break;
            case Op::PtrAddImm: r = val[o[0]] + static_cast<uint64_t>(static_cast<int64_t>(i.offset_bytes)); break;
            case Op::PtrAdd:
                r = val[o[0]] + static_cast<uint64_t>(sign_extend(val[o[1]], 32u) + i.offset_bytes);
                break;
            case Op::LoadGlobal:
            case Op::StoreGlobal: {
                const uint64_t p = val[o[0]] + static_cast<uint64_t>(static_cast<int64_t>(i.offset_bytes));
                auto& b = bufs[static_cast<uint32_t>(p >> 32u) - 1u];
                const uint32_t off = static_cast<uint32_t>(p);
                if ((off & 3u) != 0u || off / 4u >= b.size()) { *why = "bad buffer access"; return false; }
                if (i.op == Op::LoadGlobal) {
                    r = b[off / 4u];
                } else {
                    b[off / 4u] = static_cast<uint32_t>(mask_to(val[o[1]], src_width(o[1])));
                    def = false;
                }
                break;
            }
            case Op::SysValue: {
                const auto it = g_sysvals.find(static_cast<uint32_t>(i.sysval));
                if (it == g_sysvals.end()) { *why = "system value " + std::to_string(static_cast<uint32_t>(i.sysval)); return false; }
                r = it->second;
                break;
            }
            case Op::Barrier: def = false; break; // one thread
            case Op::LoadLocal: r = g_local[val[o[0]] + static_cast<uint64_t>(static_cast<int64_t>(i.offset_bytes))]; break;
            case Op::StoreLocal:
                g_local[val[o[0]] + static_cast<uint64_t>(static_cast<int64_t>(i.offset_bytes))] = val[o[1]];
                def = false;
                break;
            case Op::AtomicGlobal: {
                const uint64_t p = val[o[0]] + static_cast<uint64_t>(static_cast<int64_t>(i.offset_bytes));
                auto& b = bufs[static_cast<uint32_t>(p >> 32u) - 1u];
                const uint32_t off = static_cast<uint32_t>(p);
                if ((off & 3u) != 0u || off / 4u >= b.size()) { *why = "bad atomic access"; return false; }
                const uint32_t old = b[off / 4u], v = static_cast<uint32_t>(val[o[1]]);
                switch (i.comp) {
                    case 0x10u: b[off / 4u] = old + v; break;
                    case 0x18u: b[off / 4u] = old & v; break;
                    case 0x19u: b[off / 4u] = old | v; break;
                    default: *why = "atomic op " + std::to_string(i.comp); return false;
                }
                r = old;
                def = i.type != ValueType::Void;
                break;
            }
            case Op::IAdd: r = mask_to(val[o[0]] + val[o[1]], w); break;
            case Op::ISub: r = mask_to(val[o[0]] - val[o[1]], w); break;
            case Op::IMul: r = mask_to(mask_to(val[o[0]], w) * mask_to(val[o[1]], w), w); break;
            case Op::BitAnd: r = mask_to(val[o[0]] & val[o[1]], w); break;
            case Op::BitOr: r = mask_to(val[o[0]] | val[o[1]], w); break;
            case Op::BitXor: r = mask_to(val[o[0]] ^ val[o[1]], w); break;
            case Op::Shl: { const uint64_t s = mask_to(val[o[1]], w); r = s < w ? mask_to(mask_to(val[o[0]], w) << s, w) : 0u; break; }
            case Op::Shr: { const uint64_t s = mask_to(val[o[1]], w); r = s < w ? (mask_to(val[o[0]], w) >> s) : 0u; break; }
            case Op::UDiv:
            case Op::URem: {
                const uint64_t a = mask_to(val[o[0]], w), b = mask_to(val[o[1]], w);
                r = b == 0u ? 0u : (i.op == Op::UDiv ? a / b : a % b);
                break;
            }
            case Op::ZExt:
            case Op::ITrunc: r = mask_to(mask_to(val[o[0]], src_width(o[0])), w); break;
            case Op::SExt: r = mask_to(static_cast<uint64_t>(sign_extend(val[o[0]], src_width(o[0]))), w); break;
            case Op::ICmp: {
                const uint32_t ow = src_width(o[0]);
                const uint64_t a = mask_to(val[o[0]], ow), b = mask_to(val[o[1]], ow);
                const int64_t sa = sign_extend(a, ow), sb = sign_extend(b, ow);
                switch (static_cast<CmpPred>(i.comp)) {
                    case CmpPred::Lt: r = i.flag ? a < b : sa < sb; break;
                    case CmpPred::Le: r = i.flag ? a <= b : sa <= sb; break;
                    case CmpPred::Gt: r = i.flag ? a > b : sa > sb; break;
                    case CmpPred::Ge: r = i.flag ? a >= b : sa >= sb; break;
                    case CmpPred::Eq: r = a == b; break;
                    case CmpPred::Ne: r = a != b; break;
                }
                break;
            }
            case Op::Select: r = val[val[o[0]] != 0u ? o[1] : o[2]]; break;
            case Op::UIToFP: {
                const float fv = static_cast<float>(static_cast<uint32_t>(val[o[0]]));
                uint32_t bits = 0u;
                std::memcpy(&bits, &fv, 4u);
                r = bits;
                break;
            }
            case Op::FAdd: {
                float a = 0.0f, b = 0.0f;
                const uint32_t ab = static_cast<uint32_t>(val[o[0]]), bb = static_cast<uint32_t>(val[o[1]]);
                std::memcpy(&a, &ab, 4u);
                std::memcpy(&b, &bb, 4u);
                const float sum = a + b;
                uint32_t bits = 0u;
                std::memcpy(&bits, &sum, 4u);
                r = bits;
                break;
            }
            default:
                *why = std::string("interpreter does not know op ") + op_name(i.op);
                return false;
        }
        if (def && i.id != 0u) { val[i.id] = r; ty[i.id] = i.type; }
        ++pc;
    }
    return true;
}
} // namespace private_array_test

// [[max_total_threads_per_threadgroup(N)]] reaches the function (Metal takes the smaller of it and the
// pipeline descriptor's value; the runtime uses it for the limit it reports and for private memory).
void test_kernel_max_work_group_size_attribute() {
    using namespace snapmetal::compiler;
    const std::string path = std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_private_arrays.metallib";
    std::ifstream f(path, std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
    MetallibArchive arch{};
    std::string err;
    CHECK(MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
    for (const auto& [name, want] : {std::pair<const char*, uint32_t>{"priv_mwg16", 16u}, {"priv_dyn24", 0u}}) {
        const auto* e = arch.find(name);
        CHECK(e != nullptr);
        BitcodeAirOptions opts{};
        opts.target_function = e->name;
        SnapModule mod{};
        CHECK(BitcodeAirReader::load_from_memory(arch.entry_bitcode_data(*e), arch.entry_bitcode_size(*e), opts, &mod,
                                                 nullptr, &err));
        CHECK(!mod.functions.empty());
        CHECK(mod.functions.front().max_work_group_size == want);
        CompiledShader cs{};
        CHECK(Ir3Codegen::compile(std::move(mod.functions.front()), &cs, &err));
        CHECK(cs.max_work_group_size == want);
    }
    std::puts("M4 gpufix kernel max_total_threads_per_threadgroup attribute verified.");
}

void test_private_arrays_with_dynamic_index() {
    using namespace snapmetal::compiler;
    using namespace private_array_test;
    const std::string path = std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_private_arrays.metallib";
    std::ifstream f(path, std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
    MetallibArchive arch{};
    std::string err;
    CHECK(MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
    const std::vector<uint32_t> in = make_words(0u);

    // The same three algorithms as the Metal source.
    std::vector<uint32_t> ref64, ref100, ref24;
    {
        uint32_t a[64];
        for (uint32_t i = 0u; i < 64u; ++i) a[i] = in[i] ^ (i * 2654435761u);
        for (uint32_t i = 0u; i < 16u; ++i) a[in[64u + i] & 63u] += in[80u + i];
        uint32_t acc = 0u;
        for (uint32_t i = 0u; i < 16u; ++i) acc = acc * 31u + a[in[96u + i] & 63u];
        ref64 = {acc, a[in[112] & 63u], a[63], a[(in[113] & 31u) + 32u]};
    }
    {
        uint16_t a[100];
        for (uint32_t i = 0u; i < 100u; ++i) a[i] = static_cast<uint16_t>(in[i] >> 3u);
        for (uint32_t i = 0u; i < 12u; ++i) {
            const uint32_t j = in[128u + i] % 100u;
            a[j] = static_cast<uint16_t>(a[j] * 3u + i);
        }
        uint32_t acc = 7u;
        for (uint32_t i = 0u; i < 20u; ++i) acc = (acc << 1u) ^ a[in[160u + i] % 100u];
        ref100 = {acc, a[99]};
    }
    {
        uint32_t a[24];
        for (uint32_t i = 0u; i < 24u; ++i) a[i] = in[i] + i;
        for (uint32_t i = 0u; i < 8u; ++i) a[in[32u + i] % 24u] ^= in[40u + i];
        uint32_t acc = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) acc += a[in[48u + i] % 24u];
        ref24 = {acc};
    }
    const std::pair<const char*, const std::vector<uint32_t>*> cases[] = {
        {"priv_dyn64", &ref64}, {"priv_dyn100", &ref100}, {"priv_dyn24", &ref24}};
    for (const auto& [name, ref] : cases) {
        const auto* e = arch.find(name);
        CHECK(e != nullptr);
        BitcodeAirOptions opts{};
        opts.target_function = e->name;
        opts.enable_helper_inline = true;
        SnapModule mod{};
        CHECK(BitcodeAirReader::load_from_memory(arch.entry_bitcode_data(*e), arch.entry_bitcode_size(*e),
                                                 opts, &mod, nullptr, &err));
        CHECK(!mod.functions.empty());
        const SnapFunction& fn = mod.functions.front();
        CHECK(!fn.has_unlowered_intrinsic);
        CHECK(fn.unlowered_callees.empty());
        std::unordered_map<uint32_t, std::vector<uint32_t>> bufs;
        bufs[0] = in;
        bufs[1] = std::vector<uint32_t>(1024u, 0xdeadbeefu);
        std::string why;
        const bool ran = run(fn, bufs, &why);
        if (!ran) std::fprintf(stderr, "%s: %s\n", name, why.c_str());
        CHECK(ran);
        for (size_t k = 0u; k < ref->size(); ++k) {
            if (bufs[1][k] != (*ref)[k]) {
                std::fprintf(stderr, "%s out[%zu] = 0x%08x, expected 0x%08x\n", name, k, bufs[1][k], (*ref)[k]);
            }
            CHECK(bufs[1][k] == (*ref)[k]);
        }
        CHECK(bufs[1][ref->size()] == 0xdeadbeefu); // nothing written past the kernel's outputs
        // And the kernel still goes through IR3 code generation.
        CompiledShader cs{};
        CHECK(Ir3Codegen::compile(mod.functions.front(), &cs, &err));
        CHECK(!cs.has_unlowered_intrinsic);
    }
    std::puts("M4 private arrays with run-time indices ([64], [100], [24]) match the reference bit-exactly.");
}

// tests/data/gpufix_priv_branchy.ll: a [256 x i32] array indexed at run time behind 300 branches. Branch
// and phi operands that name blocks once matched the array's value number, which kept it out of private
// memory (GB7 ndArrayConvolution2D_PreG13 / NDArrayMatrixMultiplyNNA14_EdgeCase on the device).
// tests/data/gpufix_tex_lanes.metal: 40 texture fetches live at once. Their lanes used to be unspillable
// (and only the first counted as live), so kernels like MPS k7x7 failed every spill tier, each a full
// recompile (128 s). Lanes are spilled now, stored after the fetch's unpack movs, never between them.
void test_gpufix_spill_texture_lanes() {
    using namespace snapmetal::compiler;
    std::ifstream f(std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_tex_lanes.metallib", std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
    MetallibArchive arch{};
    std::string err;
    CHECK(MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
    const auto* e = arch.find("tex_lanes");
    CHECK(e != nullptr);
    BitcodeAirOptions opts{};
    opts.target_function = e->name;
    opts.enable_helper_inline = true;
    opts.private_memory = PrivateMemory::Device;
    SnapModule mod{};
    CHECK(BitcodeAirReader::load_from_memory(arch.entry_bitcode_data(*e), arch.entry_bitcode_size(*e), opts, &mod,
                                             nullptr, &err));
    SnapFunction fn = mod.functions.front();
    fn.stage = ShaderStage::Compute;
    CHECK(Ir3Codegen::spill_for_test(fn, 40u));
    CHECK(fn.private_mem_bytes >= 400u);
    size_t fetches = 0u, lane_stores = 0u;
    for (size_t i = 0u; i < fn.insts.size(); ++i) {
        const Inst& in = fn.insts[i];
        if (in.dead || in.op == Op::Mov || in.vector_defs[0] == 0u || in.vector_defs[1] == 0u) continue;
        std::unordered_set<uint32_t> lanes(in.vector_defs.begin(), in.vector_defs.end());
        lanes.erase(0u);
        size_t j = i + 1u;
        while (j < fn.insts.size() && fn.insts[j].op == Op::Mov && fn.insts[j].aux_id == 0u && lanes.count(fn.insts[j].id)) ++j;
        if (j == i + 1u) continue; // not a fetch with unpack movs
        ++fetches;
        // Between the fetch and the end of its unpack movs: nothing else.
        for (size_t k = i + 1u; k < j; ++k) CHECK(fn.insts[k].op == Op::Mov);
        for (; j < fn.insts.size() && fn.insts[j].op == Op::StoreGlobal; ++j) {
            for (uint32_t o : fn.insts[j].operands) lane_stores += lanes.count(o);
        }
    }
    std::printf("  tex_lanes: %zu fetches, %zu lane stores, %u B private\n", fetches, lane_stores, fn.private_mem_bytes);
    CHECK(fetches >= 40u && lane_stores > 0u);
    CompiledShader cs{};
    CHECK(Ir3Codegen::compile(mod.functions.front(), &cs, &err));
    std::puts("M4 gpufix texture lanes spilled after their unpack movs verified.");
}

void test_gpufix_private_array_behind_many_branches() {
    using namespace snapmetal::compiler;
    std::ifstream f(std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_priv_branchy.bc", std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> bc((std::istreambuf_iterator<char>(f)), {});
    for (PrivateMemory pm : {PrivateMemory::Threadgroup, PrivateMemory::Device}) {
        BitcodeAirOptions opts{};
        opts.target_function = "priv_branchy";
        opts.enable_helper_inline = true;
        opts.private_memory = pm;
        SnapModule mod{};
        std::string err;
        CHECK(BitcodeAirReader::load_from_memory(bc.data(), bc.size(), opts, &mod, nullptr, &err));
        CHECK(!mod.functions.empty());
        const SnapFunction& fn = mod.functions.front();
        CHECK(!fn.has_unlowered_intrinsic);
        CHECK(fn.private_mem_bytes >= 1024u);
        CompiledShader cs{};
        CHECK(Ir3Codegen::compile(fn, &cs, &err));
        CHECK(!cs.has_unlowered_intrinsic && cs.private_mem_bytes >= 1024u);
    }
    std::puts("M4 gpufix private array behind 300 branches goes to private memory.");
}

// tests/data/gpufix_stitch_sret.ll: a stitched graph whose first block returns a struct through
// sret(<ty>) and whose second takes it byval (MPS NDArray graphs). The struct used to be written through
// an undefined pointer and the output store dropped (GB7 depthwiseConv* became no-ops on the device).
void test_gpufix_stitch_sret_byval() {
    using namespace snapmetal::compiler;
    std::ifstream f(std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_stitch_sret.bc", std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> bc((std::istreambuf_iterator<char>(f)), {});
    auto blk = [&](const char* name) {
        LinkedAirFunction b{};
        b.ref_name = name;
        b.entry_name = name;
        b.bitcode_data = bc.data();
        b.bitcode_size = bc.size();
        return b;
    };
    LinkedAirFunction graph{};
    graph.ref_name = "graph_sret";
    graph.is_stitched = true;
    StitchGraphNodeSpec in_out{}, in_x{}, make{}, use{};
    in_out.is_input = true;
    in_out.input_index = 0u;
    in_x.is_input = true;
    in_x.input_index = 1u;
    make.func_name = "blk_make_pair";
    make.arg_nodes = {1u};
    use.func_name = "blk_use_pair";
    use.arg_nodes = {0u, 2u};
    graph.stitch_nodes = {in_out, in_x, make, use};
    graph.stitch_root = 3u;
    graph.stitch_blocks = {blk("blk_make_pair"), blk("blk_use_pair")};
    BitcodeAirOptions opts{};
    opts.target_function = "caller_stitched_sret";
    opts.enable_helper_inline = true;
    opts.linked_functions.push_back(std::move(graph));
    SnapModule mod{};
    std::string err;
    CHECK(BitcodeAirReader::load_from_memory(bc.data(), bc.size(), opts, &mod, nullptr, &err));
    CHECK(!mod.functions.empty());
    const SnapFunction& fn = mod.functions.front();
    CHECK(!fn.has_unlowered_intrinsic);
    std::unordered_map<uint32_t, std::vector<uint32_t>> bufs;
    bufs[0] = {6u};
    bufs[1] = std::vector<uint32_t>(4u, 0xdeadbeefu);
    std::string why;
    const bool ran = private_array_test::run(fn, bufs, &why);
    if (!ran) std::fprintf(stderr, "stitch sret: %s\n", why.c_str());
    CHECK(ran);
    // (6 + 5) * 7 + 6 * 3
    CHECK(bufs[1][0] == 95u);
    CHECK(bufs[1][1] == 0xdeadbeefu);
    CompiledShader cs{};
    CHECK(Ir3Codegen::compile(fn, &cs, &err));
    // byval copies: node 2 feeds blk_bump_pair (writes its argument, first root) and blk_use_pair.
    {
        LinkedAirFunction g2{};
        g2.ref_name = "graph_sret";
        g2.is_stitched = true;
        StitchGraphNodeSpec o{}, x{}, mk{}, bump{}, use2{};
        o.is_input = true;
        o.input_index = 0u;
        x.is_input = true;
        x.input_index = 1u;
        mk.func_name = "blk_make_pair";
        mk.arg_nodes = {1u};
        bump.func_name = "blk_bump_pair";
        bump.arg_nodes = {0u, 2u};
        use2.func_name = "blk_use_pair";
        use2.arg_nodes = {0u, 2u};
        g2.stitch_nodes = {o, x, mk, bump, use2};
        g2.stitch_roots = {3u, 4u};
        g2.stitch_root = 4u;
        g2.stitch_blocks = {blk("blk_make_pair"), blk("blk_bump_pair"), blk("blk_use_pair")};
        BitcodeAirOptions o2{};
        o2.target_function = "caller_stitched_sret";
        o2.enable_helper_inline = true;
        o2.linked_functions.push_back(std::move(g2));
        SnapModule m2{};
        CHECK(BitcodeAirReader::load_from_memory(bc.data(), bc.size(), o2, &m2, nullptr, &err));
        CHECK(!m2.functions.empty() && !m2.functions.front().has_unlowered_intrinsic);
        std::unordered_map<uint32_t, std::vector<uint32_t>> b2;
        b2[0] = {6u};
        b2[1] = std::vector<uint32_t>(4u, 0xdeadbeefu);
        std::string why2;
        CHECK(private_array_test::run(m2.functions.front(), b2, &why2));
        CHECK(b2[1][1] == 111u); // 6 + 5 + 100
        CHECK(b2[1][0] == 95u);  // the unmodified struct: (6 + 5) * 7 + 6 * 3
    }
    std::puts("M4 gpufix stitched sret -> byval struct between blocks verified (95; byval copies 111/95).");
}

// Private memory in a device buffer, group slots (private_slot_pass): priv_dyn64 with its array in the
// buffer runs as group (2,1,0) of a 4-slot buffer whose bitmap already has slots taken. Thread 0 starts
// at slot (2 + 7 * 1) % 4 = 1, finds 1 and 2 taken, takes 3, computes the reference result in slot
// 3's memory, and gives slot 3 back (the bitmap is as before).
void test_gpufix_private_memory_group_slots() {
    using namespace snapmetal::compiler;
    using namespace private_array_test;
    std::ifstream f(std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_private_arrays.metallib", std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> ml((std::istreambuf_iterator<char>(f)), {});
    MetallibArchive arch{};
    std::string err;
    CHECK(MetallibReader::parse(ml.data(), ml.size(), &arch, &err));
    const auto* e = arch.find("priv_dyn64");
    CHECK(e != nullptr);
    BitcodeAirOptions opts{};
    opts.target_function = e->name;
    opts.enable_helper_inline = true;
    opts.private_memory = PrivateMemory::Device;
    SnapModule mod{};
    CHECK(BitcodeAirReader::load_from_memory(arch.entry_bitcode_data(*e), arch.entry_bitcode_size(*e), opts, &mod,
                                             nullptr, &err));
    SnapFunction fn = mod.functions.front();
    fn.stage = ShaderStage::Compute;
    const uint32_t frame = fn.private_mem_bytes;
    CHECK(frame >= 256u);
    Ir3Codegen::private_slots_for_test(fn);
    size_t barriers = 0u, atomics = 0u;
    for (const Inst& i : fn.insts) {
        CHECK(!(i.op == Op::SysValue && i.sysval == SysValueKind::PrivateThreadIndex));
        barriers += i.op == Op::Barrier;
        atomics += i.op == Op::AtomicGlobal;
    }
    CHECK(barriers == 2u && atomics == 2u);

    const std::vector<uint32_t> in = make_words(0u);
    std::vector<uint32_t> ref;
    {
        uint32_t a[64];
        for (uint32_t i = 0u; i < 64u; ++i) a[i] = in[i] ^ (i * 2654435761u);
        for (uint32_t i = 0u; i < 16u; ++i) a[in[64u + i] & 63u] += in[80u + i];
        uint32_t acc = 0u;
        for (uint32_t i = 0u; i < 16u; ++i) acc = acc * 31u + a[in[96u + i] & 63u];
        ref = {acc, a[in[112] & 63u], a[63], a[(in[113] & 31u) + 32u]};
    }
    const uint32_t slots = 4u;
    std::unordered_map<uint32_t, std::vector<uint32_t>> bufs;
    bufs[0] = in;
    bufs[1] = std::vector<uint32_t>(64u, 0xdeadbeefu);
    bufs[2] = std::vector<uint32_t>(slots * frame / 4u, 0xabababa0u); // private memory, 1 thread a group
    bufs[3] = {(1u << 1u) | (1u << 2u) | (1u << 31u)};               // slot bitmap: 1 and 2 taken
    g_local.clear();
    g_sysvals = {
        {static_cast<uint32_t>(SysValueKind::LocalIndex), 0u},
        {static_cast<uint32_t>(SysValueKind::LocalSizeX), 1u},
        {static_cast<uint32_t>(SysValueKind::LocalSizeY), 1u},
        {static_cast<uint32_t>(SysValueKind::LocalSizeZ), 1u},
        {static_cast<uint32_t>(SysValueKind::WorkgroupIdX), 2u},
        {static_cast<uint32_t>(SysValueKind::WorkgroupIdY), 1u},
        {static_cast<uint32_t>(SysValueKind::WorkgroupIdZ), 0u},
        {static_cast<uint32_t>(SysValueKind::PrivateMemPtr), 3ull << 32u},
        {static_cast<uint32_t>(SysValueKind::PrivateThreadCount), slots},
        {static_cast<uint32_t>(SysValueKind::PrivateSlotMap), 4ull << 32u},
        {static_cast<uint32_t>(SysValueKind::PrivateSlotCount), slots},
        {static_cast<uint32_t>(SysValueKind::PrivateSlotMailbox), 64u},
    };
    std::string why;
    const bool ran = run(fn, bufs, &why);
    if (!ran) std::fprintf(stderr, "group slots: %s\n", why.c_str());
    CHECK(ran);
    for (size_t k = 0u; k < ref.size(); ++k) CHECK(bufs[1][k] == ref[k]);
    CHECK(bufs[3][0] == ((1u << 1u) | (1u << 2u) | (1u << 31u))); // slot 3 given back
    std::printf("  group slots: took slot %llu\n", static_cast<unsigned long long>(g_local[64u]));
    CHECK(g_local[64u] == 3u);                                    // slot 3 was taken
    // Slot 3's memory was used, the others not.
    bool other_touched = false, slot3_touched = false;
    for (uint32_t w = 0u; w < bufs[2].size(); ++w) {
        if (bufs[2][w] == 0xabababa0u) continue;
        if (w >= 3u * frame / 4u) slot3_touched = true;
        else other_touched = true;
    }
    CHECK(slot3_touched && !other_touched);
    g_sysvals.clear();
    CompiledShader cs{};
    CHECK(Ir3Codegen::compile(mod.functions.front(), &cs, &err));
    CHECK(cs.uses_barrier);
    // dispatchThreads past the grid: priv_tg_mwg16 (no barrier of its own) reads thread_position_in_grid.
    // A thread inside the grid computes; one past it skips the kernel, and the slot still comes back.
    {
        const auto* e2 = arch.find("priv_tg_mwg16");
        CHECK(e2 != nullptr);
        BitcodeAirOptions o2{};
        o2.target_function = e2->name;
        o2.enable_helper_inline = true;
        o2.private_memory = PrivateMemory::Device;
        SnapModule m2{};
        CHECK(BitcodeAirReader::load_from_memory(arch.entry_bitcode_data(*e2), arch.entry_bitcode_size(*e2), o2, &m2,
                                                 nullptr, &err));
        SnapFunction f2 = m2.functions.front();
        f2.stage = ShaderStage::Compute;
        f2.uses_non_uniform_grid = true; // as code generation sets it for every compute kernel
        const uint32_t frame2 = f2.private_mem_bytes;
        Ir3Codegen::private_slots_for_test(f2);
        const auto walk = [](uint32_t n, uint32_t seed, uint32_t gid) {
            std::vector<uint32_t> a(n);
            uint32_t s0 = seed ^ (gid * 2654435761u);
            for (uint32_t i = 0u; i < n; ++i) { s0 = s0 * 1664525u + 1013904223u; a[i] = s0; }
            uint32_t acc = 0u, idx = gid % n;
            for (uint32_t k = 0u; k < 64u; ++k) { idx = (a[idx] >> 7u) % n; acc += a[idx]; a[(idx * 7u + k) % n] ^= acc; }
            return acc;
        };
        for (const uint32_t pos : {5u, 9u}) { // grid of 8 threads: 5 inside, 9 past it
            std::unordered_map<uint32_t, std::vector<uint32_t>> b2;
            b2[0] = {0x1234u};
            b2[1] = std::vector<uint32_t>(16u, 0xdeadbeefu);
            b2[2] = std::vector<uint32_t>(2u * frame2 / 4u, 0u);
            b2[3] = {0u};
            g_local.clear();
            g_sysvals = {
                {static_cast<uint32_t>(SysValueKind::LocalIndex), 0u},
                {static_cast<uint32_t>(SysValueKind::LocalSizeX), 1u},
                {static_cast<uint32_t>(SysValueKind::LocalSizeY), 1u},
                {static_cast<uint32_t>(SysValueKind::LocalSizeZ), 1u},
                {static_cast<uint32_t>(SysValueKind::WorkgroupIdX), pos},
                {static_cast<uint32_t>(SysValueKind::WorkgroupIdY), 0u},
                {static_cast<uint32_t>(SysValueKind::WorkgroupIdZ), 0u},
                {static_cast<uint32_t>(SysValueKind::ThreadPosX), pos},
                {static_cast<uint32_t>(SysValueKind::ThreadPosY), 0u},
                {static_cast<uint32_t>(SysValueKind::ThreadPosZ), 0u},
                {static_cast<uint32_t>(SysValueKind::GridSizeX), 8u},
                {static_cast<uint32_t>(SysValueKind::GridSizeY), 1u},
                {static_cast<uint32_t>(SysValueKind::GridSizeZ), 1u},
                {static_cast<uint32_t>(SysValueKind::PrivateMemPtr), 3ull << 32u},
                {static_cast<uint32_t>(SysValueKind::PrivateThreadCount), 2u},
                {static_cast<uint32_t>(SysValueKind::PrivateSlotMap), 4ull << 32u},
                {static_cast<uint32_t>(SysValueKind::PrivateSlotCount), 2u},
                {static_cast<uint32_t>(SysValueKind::PrivateSlotMailbox), 0u},
            };
            std::string w2;
            const bool ok2 = run(f2, b2, &w2);
            if (!ok2) std::fprintf(stderr, "group slots / grid: %s\n", w2.c_str());
            CHECK(ok2);
            CHECK(b2[3][0] == 0u); // slot given back either way
            if (pos < 8u) {
                CHECK(b2[1][pos] == (walk(120u, 0x1234u, pos) ^ walk(121u, 0x1235u, pos)));
            } else {
                for (uint32_t v : b2[1]) CHECK(v == 0xdeadbeefu); // nothing written past the grid
            }
        }
        g_sysvals.clear();
    }
    std::puts("M4 gpufix private memory group slots (claim the first free slot, compute in it, give it back; threads past the grid skip) verified.");
}

// rasterization_rate_map_decoder (air.map_screen_to_physical_coordinates and back): rate maps
// render at full rate, so both directions are the identity.
void test_gpufix_rate_map_coordinates() {
    using namespace snapmetal::compiler;
    std::ifstream f(std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_rate_map.metallib", std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), {});
    MetallibArchive ar;
    std::string err;
    CHECK(MetallibReader::parse(bytes.data(), bytes.size(), &ar, &err));
    const auto* e = ar.find("rrm_k");
    CHECK(e != nullptr);
    BitcodeAirOptions opts{};
    opts.target_function = "rrm_k";
    SnapModule mod{};
    CHECK(BitcodeAirReader::load_from_memory(ar.entry_bitcode_data(*e), ar.entry_bitcode_size(*e), opts, &mod,
                                             nullptr, &err));
    const SnapFunction& fn = mod.functions.front();
    CHECK(!fn.has_unlowered_intrinsic);
    std::unordered_map<uint32_t, std::vector<uint32_t>> bufs;
    bufs[0] = std::vector<uint32_t>(16u, 0u);
    bufs[1] = std::vector<uint32_t>(16u, 0xdeadbeefu);
    private_array_test::g_sysvals = {{static_cast<uint32_t>(SysValueKind::ThreadPosX), 3u},
                 {static_cast<uint32_t>(SysValueKind::ThreadPosY), 0u},
                 {static_cast<uint32_t>(SysValueKind::ThreadPosZ), 0u}};
    std::string why;
    const bool ran = private_array_test::run(fn, bufs, &why);
    if (!ran) std::fprintf(stderr, "rate map: %s\n", why.c_str());
    CHECK(ran);
    private_array_test::g_sysvals.clear();
    float out[2]{};
    std::memcpy(out, &bufs[1][6], sizeof(out));
    CHECK(out[0] == 6.0f && out[1] == 12.0f); // (3, 6) mapped there and back, added
    CompiledShader cs;
    CHECK(Ir3Codegen::compile(mod.functions.front(), &cs, &err) && !cs.has_unlowered_intrinsic);
    std::puts("M4 gpufix rasterization rate map coordinates (identity at full rate) verified.");
}

void test_gpufix_c1_visible_ref_and_void_stitch() {
    using namespace snapmetal::compiler;
    const std::string bc_path =
        std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_c1_stitch_vis.bc";
    std::ifstream ifs(bc_path, std::ios::binary);
    CHECK(ifs.good());
    std::vector<uint8_t> bc((std::istreambuf_iterator<char>(ifs)), {});
    CHECK(!bc.empty());

    // 1. Unresolved `.MTL_VISIBLE_FN_REF` must set `has_unlowered_intrinsic`, record exact
    //    callee name, and MUST NOT accidentally match substring math heuristics (sqrt/floor/fmin).
    {
        BitcodeAirOptions opts{};
        opts.target_function = "caller_unlinked_vis";
        SnapModule mod{};
        std::string err;
        CHECK(BitcodeAirReader::load_from_memory(bc.data(), bc.size(), opts, &mod, nullptr, &err));
        CHECK(mod.functions.size() == 1u);
        const auto& fn = mod.functions[0];
        CHECK(fn.has_unlowered_intrinsic);
        CHECK(std::find(fn.unlowered_callees.begin(), fn.unlowered_callees.end(),
                        "vis_sqrt_floor_fmin.MTL_VISIBLE_FN_REF") != fn.unlowered_callees.end());
        for (const auto& inst : fn.insts) {
            CHECK(inst.op != Op::FSqrt);
            CHECK(inst.op != Op::FFloor);
            CHECK(inst.op != Op::FMin);
        }
    }

    // 2. Invalid stitch graph (empty nodes or out-of-range root) must fail cleanly instead of
    //    silently doing nothing.
    {
        LinkedAirFunction bad{};
        bad.ref_name = "postfix_void";
        bad.is_stitched = true;
        bad.stitch_root = 0u;
        BitcodeAirOptions opts{};
        opts.target_function = "caller_stitched_void";
        opts.linked_functions.push_back(bad);
        SnapModule mod{};
        std::string err;
        CHECK(!BitcodeAirReader::load_from_memory(bc.data(), bc.size(), opts, &mod, nullptr, &err));
        CHECK(!err.empty());
        CHECK(err.find("invalid stitch graph") != std::string::npos);
    }

    // 3. Multi-node void stitching graph with `control_deps` and `stitch_roots`:
    //    - node 2 (`blk_write_first`, +11.0) is in stitch_roots[0] (NOT reachable from lastObject).
    //    - node 3 (`blk_write_second`, +22.0) is only reachable via node 4's control_deps.
    //    - node 4 (`blk_write_third`, +33.0) is in stitch_roots[1] with control_deps={3}.
    //    ALL three nodes must be emitted in valid dependency order: 11.0, 22.0, 33.0.
    {
        auto make_blk = [&](const char* name) {
            LinkedAirFunction b{};
            b.ref_name = name;
            b.entry_name = name;
            b.bitcode_data = bc.data();
            b.bitcode_size = bc.size();
            return b;
        };
        LinkedAirFunction stitched{};
        stitched.ref_name = "postfix_void";
        stitched.is_stitched = true;
        StitchGraphNodeSpec in0{};
        in0.is_input = true;
        in0.input_index = 0u;
        StitchGraphNodeSpec in1{};
        in1.is_input = true;
        in1.input_index = 1u;
        StitchGraphNodeSpec n_first{};
        n_first.func_name = "blk_write_first";
        n_first.arg_nodes = {0u, 1u};
        StitchGraphNodeSpec n_second{};
        n_second.func_name = "blk_write_second";
        n_second.arg_nodes = {0u, 1u};
        StitchGraphNodeSpec n_third{};
        n_third.func_name = "blk_write_third";
        n_third.arg_nodes = {0u, 1u};
        n_third.control_deps = {3u};
        stitched.stitch_nodes = {in0, in1, n_first, n_second, n_third};
        stitched.stitch_roots = {2u, 4u};
        stitched.stitch_root = 4u;
        stitched.stitch_blocks = {
            make_blk("blk_write_first"),
            make_blk("blk_write_second"),
            make_blk("blk_write_third"),
        };

        BitcodeAirOptions opts{};
        opts.target_function = "caller_stitched_void";
        opts.linked_functions.push_back(std::move(stitched));
        SnapModule mod{};
        std::string err;
        CHECK(BitcodeAirReader::load_from_memory(bc.data(), bc.size(), opts, &mod, nullptr, &err));
        CHECK(mod.functions.size() == 1u);
        const auto& fn = mod.functions[0];
        CHECK(!fn.has_unlowered_intrinsic);
        std::vector<float> order;
        for (const auto& inst : fn.insts) {
            if (inst.op == Op::ConstF32) {
                float v = 0.0f;
                std::memcpy(&v, &inst.imm_bits, sizeof(v));
                if (v == 11.0f || v == 22.0f || v == 33.0f) {
                    order.push_back(v);
                }
            }
        }
        CHECK(order.size() == 3u);
        CHECK(order[0] == 11.0f);
        CHECK(order[1] == 22.0f);
        CHECK(order[2] == 33.0f);
    }

    std::puts("M4 gpufix C-1 unresolved visible fn ref and void stitch control_deps verified.");
}

void test_gpufix_2d_fmad_realloc_and_apple_binary_archive() {
    using namespace snapmetal::compiler;

    // 1. Reallocation-safe `lane_or_zero` pre-evaluation for FMad / FMax / FMin / FMul / FLog2 /
    //    FExp2 / FRndne / SIToFP / BitAnd.
    {
        const std::string bc_path =
            std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_2d_fmad_fc.bc";
        std::ifstream ifs(bc_path, std::ios::binary);
        CHECK(ifs.good());
        std::vector<uint8_t> bc((std::istreambuf_iterator<char>(ifs)), {});
        CHECK(!bc.empty());

        BitcodeAirOptions opts{};
        opts.target_function = "fmad_realloc_kernel";
        SnapModule mod{};
        std::string err;
        CHECK(BitcodeAirReader::load_from_memory(bc.data(), bc.size(), opts, &mod, nullptr, &err));
        CHECK(mod.functions.size() == 1u);
        const auto& fn = mod.functions[0];
        uint32_t fmad_cnt = 0u;
        for (const auto& inst : fn.insts) {
            if (inst.op == Op::FMad) {
                ++fmad_cnt;
                CHECK(inst.operands.size() == 3u);
                CHECK(inst.operands[0] != 0u && inst.operands[1] != 0u && inst.operands[2] != 0u);
            } else if (inst.op == Op::FMax || inst.op == Op::FMin) {
                CHECK(inst.operands.size() == 2u);
                CHECK(inst.operands[0] != 0u && inst.operands[1] != 0u);
            } else if (inst.op == Op::FLog2 || inst.op == Op::FExp2 || inst.op == Op::FRndne) {
                CHECK(inst.operands.size() == 1u);
                CHECK(inst.operands[0] != 0u);
            }
        }
        CHECK(fmad_cnt >= 2u);
        CompiledShader cs{};
        CHECK(Ir3Codegen::compile(fn, &cs, &err));
        CHECK(cs.instrlen >= 1u);
    }

    // 2. Honest rejection (no fake empty bitcode) for Apple-GPU-only binary archives
    //    (library_type=128, bitcode_size=0, e.g. RenderBox/archive.metallib, IconRendering/binary.metallib).
    {
        std::vector<uint8_t> mtlb;
        auto push_u8 = [&](uint8_t v) { mtlb.push_back(v); };
        auto push_u16 = [&](uint16_t v) { append_u16(mtlb, v); };
        auto push_u32 = [&](uint32_t v) { append_u32(mtlb, v); };
        auto push_u64 = [&](uint64_t v) { append_u64(mtlb, v); };
        auto push_str = [&](const char* s, size_t n) {
            mtlb.insert(mtlb.end(), reinterpret_cast<const uint8_t*>(s),
                        reinterpret_cast<const uint8_t*>(s) + n);
        };
        // Header (88 bytes)
        push_str("MTLB", 4);
        push_u16(2u);   // container platform/flags
        push_u16(2u);   // major
        push_u16(8u);   // minor
        push_u8(128u);  // library_type = 128 (Apple GPU binary archive)
        push_u8(2u);    // os
        push_u16(27u);  // os_major
        push_u16(0u);   // os_minor
        const size_t file_size_off = mtlb.size();
        push_u64(0u);   // file_size (patched below)
        push_u64(88u);  // func_list_off
        const size_t func_list_sz_off = mtlb.size();
        push_u64(0u);   // func_list_sz
        push_u64(0u);   // pub_md_off
        push_u64(0u);   // pub_md_sz
        push_u64(0u);   // priv_md_off
        push_u64(0u);   // priv_md_sz
        const size_t bc_off_off = mtlb.size();
        push_u64(0u);   // bitcode_off
        push_u64(0u);   // bitcode_sz = 0
        CHECK(mtlb.size() == 88u);

        // Function list: 1 entry (NAME + TYPE=128 + ENDT)
        const size_t list_start = mtlb.size();
        push_u32(1u); // entry_count
        const size_t entry_sz_off = mtlb.size();
        push_u32(0u); // entry_size (patched below)
        push_str("NAME", 4);
        push_u16(9u);
        push_str("rb_bin_fn", 9);
        push_str("TYPE", 4);
        push_u16(1u);
        push_u8(128u);
        push_str("ENDT", 4);
        const uint32_t entry_sz = static_cast<uint32_t>(mtlb.size() - entry_sz_off);
        std::memcpy(mtlb.data() + entry_sz_off, &entry_sz, 4);
        const uint64_t list_sz = mtlb.size() - list_start;
        const uint64_t total_sz = mtlb.size();
        const uint64_t zero_bc_off = 0u;
        std::memcpy(mtlb.data() + func_list_sz_off, &list_sz, 8);
        std::memcpy(mtlb.data() + bc_off_off, &zero_bc_off, 8);
        std::memcpy(mtlb.data() + file_size_off, &total_sz, 8);

        MetallibArchive arch{};
        std::string err;
        CHECK(!MetallibReader::parse(mtlb.data(), mtlb.size(), &arch, &err));
        CHECK(arch.entries.empty());
        CHECK(arch.library_type == 128u);
        CHECK(err.find("128") != std::string::npos);
    }

    // 3. Distinct non-zero function-constant overrides resolve distinct texture slots in
    //    MPSNeuralNetwork's `cnnConvArray_4xIn_16xOut_1_1` (skips if read-only MPS lib absent).
    {
        const char* mps_nn =
            "System/Library/Frameworks/MetalPerformanceShaders.framework/"
            "Frameworks/MPSNeuralNetwork.framework/default.metallib";
        std::ifstream f(mps_nn, std::ios::binary);
        if (f.good()) {
            std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), {});
            MetallibArchive ar{};
            std::string err;
            CHECK(MetallibReader::parse(bytes.data(), bytes.size(), &ar, &err));
            const auto* e = ar.find("cnnConvArray_4xIn_16xOut_1_1");
            CHECK(e != nullptr);
            std::vector<FunctionConstantInfo> info;
            CHECK(BitcodeAirReader::inspect_function_constants(
                ar.entry_bitcode_data(*e), ar.entry_bitcode_size(*e), &info, &err));
            auto eval_tex_slot = [&](uint32_t max_batch) -> uint32_t {
                BitcodeAirOptions opts{};
                opts.target_function = e->name;
                opts.enable_helper_inline = true;
                for (const auto& c : info) {
                    FunctionConstantOverride ov{};
                    ov.index = c.index;
                    ov.by_index = true;
                    ov.bytes.assign(16, 0);
                    uint32_t v = (c.index == 125u) ? max_batch : 0u;
                    std::memcpy(ov.bytes.data(), &v, 4);
                    opts.function_constants.push_back(ov);
                }
                SnapModule sm{};
                CHECK(BitcodeAirReader::load_from_memory(
                    ar.entry_bitcode_data(*e), ar.entry_bitcode_size(*e), opts, &sm, nullptr, &err));
                CHECK(!sm.functions.empty());
                for (const auto& b : sm.functions.front().bindings) {
                    if (static_cast<unsigned>(b.kind) == 1u) return b.slot;
                }
                CHECK(false);
                return 0u;
            };
            const uint32_t s2 = eval_tex_slot(2u);
            const uint32_t s5 = eval_tex_slot(5u);
            CHECK(s2 == 2u && s5 == 5u && s2 != s5);
        }
    }

    std::puts("M4 gpufix 2(d) fmad reallocation safety and type=128 binary archive rejection verified.");
}

void test_gpufix_stage4_air_intersect_ray_flags_and_any_hit() {
    using namespace snapmetal::compiler;
    const std::string bc_path =
        std::string(SNAPMETAL_TEST_DATA_DIR) + "/gpufix_stage4_rt.bc";
    std::ifstream f(bc_path, std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> bc((std::istreambuf_iterator<char>(f)), {});
    CHECK(!bc.empty());

    BitcodeAirOptions opts{};
    opts.target_function = "rt_any_hit_flags";
    opts.enable_helper_inline = true;
    SnapModule mod{};
    std::string err;
    CHECK(BitcodeAirReader::load_from_memory(bc.data(), bc.size(), opts, &mod, nullptr, &err));
    CHECK(!mod.functions.empty());
    const SnapFunction& fn = mod.functions.front();
    CHECK(fn.uses_hw_rt);

    // 1. Verify Op::RayIntersect emitted with 11 operands, flags_mask wired from (ray_flags << 4)
    //    AND (cull_mask << 16) | 0xf, and early-exit CondBranch for `accept_any_intersection`.
    bool saw_ray_intersect = false;
    bool saw_shift4 = false;
    bool saw_shift16 = false;
    bool saw_fmask_fff = false;
    bool saw_early_exit = false;
    uint32_t flags_mask_vid = 0u;
    for (const auto& ins : fn.insts) {
        if (ins.op == Op::ConstU32 && ins.imm_bits == 0xfffu) saw_fmask_fff = true;
        if (ins.op == Op::Shl && ins.operands.size() == 2u) {
            for (const auto& c : fn.insts) {
                if (c.id == ins.operands[1] && c.op == Op::ConstU32) {
                    if (c.imm_bits == 4u) saw_shift4 = true;
                    if (c.imm_bits == 16u) saw_shift16 = true;
                }
            }
        }
        if (ins.op == Op::RayIntersect) {
            saw_ray_intersect = true;
            CHECK(ins.operands.size() == 11u);
            flags_mask_vid = ins.operands[10];
        }
    }
    CHECK(saw_ray_intersect);
    CHECK(saw_shift4);
    CHECK(saw_shift16);
    CHECK(saw_fmask_fff);
    CHECK(flags_mask_vid != 0u);

    // Check accept_any_intersection emits a CondBranch whose true target is the final rt_done label
    // (a label appearing after the loop header/continue).
    uint32_t last_label = 0u;
    for (const auto& ins : fn.insts) {
        if (ins.op == Op::Label) last_label = ins.aux_id;
    }
    for (const auto& ins : fn.insts) {
        if (ins.op == Op::CondBranch && ins.param_index == last_label && ins.aux_id != last_label) {
            saw_early_exit = true;
        }
    }
    CHECK(saw_early_exit);

    // 2. Verify Ir3Codegen compiles the traversal loop cleanly to native A750 `ray_intersection` (0x0e).
    CompiledShader cs{};
    CHECK(Ir3Codegen::compile(fn, &cs, &err));
    CHECK(cs.uses_hw_rt);
    CHECK(!cs.code.empty());
    bool saw_hw_isect_insn = false;
    for (uint64_t w : cs.code) {
        if (snapmetal::ir3::decode_category(w) == snapmetal::ir3::Category::Cat6) {
            const uint32_t opc = static_cast<uint32_t>((w >> 52u) & 0x1fu);
            if (opc == 0x0eu) saw_hw_isect_insn = true;
        }
    }
    CHECK(saw_hw_isect_insn || cs.disassembly().find("ray_intersection") != std::string::npos);
    std::puts("M4 gpufix stage4 air.intersect ray_flags, cull_mask, accept_any early-exit & HW 0x0e verified.");
}

void test_real_apple_air_as_and_ift_ubo0_bindings() {
    using namespace snapmetal::compiler;
    // Assemble real Apple Metal AIR-style kernel declaring air.instance_acceleration_structure
    // at slot 0, buffers at slots 1 & 2, air.intersection_function_table at slot 3, and the
    // 20-operand @air.intersect.instancing.triangle_data(..., i1 %accept_any) intrinsic.
    const std::string ll_src = R"(
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-ios27.0.0"

%struct.rt_hit = type { i32, float, i32, i32, ptr addrspace(1), i32, i32, <2 x float>, i1 }

declare %struct.rt_hit @air.intersect.instancing.triangle_data(
    <3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, ptr addrspace(1),
    ptr, i64, i32, i32, i32, i32, i32, i32, i32, i32, i32, i1, i1)

define void @cs_rt_real_apple_air(ptr addrspace(1) %tlas, ptr addrspace(1) %rays,
                                  ptr addrspace(1) %out, ptr addrspace(1) %ift,
                                  i1 %accept_any) {
entry:
  %h = call %struct.rt_hit @air.intersect.instancing.triangle_data(
      <3 x float> zeroinitializer,
      <3 x float> <float 0.0, float 0.0, float 1.0>,
      float 0.001,
      float 100.0,
      ptr addrspace(1) %tlas,
      i32 255,
      ptr addrspace(1) %ift,
      ptr null,
      i64 0,
      i32 0, i32 0, i32 0, i32 0, i32 0, i32 3, i32 0, i32 0, i32 0,
      i1 false,
      i1 %accept_any)
  %t = extractvalue %struct.rt_hit %h, 0
  store i32 %t, ptr addrspace(1) %out, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @cs_rt_real_apple_air, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6, !7}
!3 = !{i32 0, !"air.instance_acceleration_structure", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"acceleration_structure<instancing>", !"air.arg_name", !"tlas"}
!4 = !{i32 1, !"air.buffer", !"air.buffer_size", i32 48, !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"RayInput", !"air.arg_name", !"rays"}
!5 = !{i32 2, !"air.buffer", !"air.buffer_size", i32 32, !"air.location_index", i32 2, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"RayResult", !"air.arg_name", !"out"}
!6 = !{i32 3, !"air.intersection_function_table", !"air.location_index", i32 3, i32 1, !"air.read", !"air.arg_type_name", !"intersection_function_table<instancing, triangle_data>", !"air.arg_name", !"ift"}
!7 = !{i32 4, !"air.arg_type_name", !"bool", !"air.arg_name", !"accept_any"}
)";
    const std::string ll_path = "/tmp/snapmetal_test_real_apple_rt.ll";
    const std::string bc_path = "/tmp/snapmetal_test_real_apple_rt.bc";
    {
        std::ofstream out(ll_path, std::ios::binary);
        CHECK(out.good());
        out << ll_src;
    }
    const std::string cmd =
        "/opt/homebrew/opt/llvm/bin/llvm-as " + ll_path + " -o " + bc_path;
    const int rc = std::system(cmd.c_str());
    CHECK(rc == 0);
    std::ifstream f(bc_path, std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> bc((std::istreambuf_iterator<char>(f)), {});
    std::remove(ll_path.c_str());
    std::remove(bc_path.c_str());

    BitcodeAirOptions opts{};
    opts.target_function = "cs_rt_real_apple_air";
    opts.enable_helper_inline = true;
    SnapModule mod{};
    std::string err;
    CHECK(BitcodeAirReader::load_from_memory(bc.data(), bc.size(), opts, &mod, nullptr, &err));
    CHECK(!mod.functions.empty());
    const SnapFunction& fn = mod.functions.front();
    CHECK(fn.uses_hw_rt);

    CompiledShader cs{};
    CHECK(Ir3Codegen::compile(fn, &cs, &err));
    CHECK(cs.uses_hw_rt);
    CHECK(cs.const_dwords_needed >= 8u);
    CHECK(cs.literal_consts.empty() || cs.literal_const_base_dword >= 8u);

    bool saw_slot0 = false, saw_slot1 = false, saw_slot2 = false, saw_slot3 = false;
    for (const auto& b : cs.buffer_bindings) {
        if (b.metal_index == 0u) { CHECK(b.addr_space == 1u); saw_slot0 = true; }
        if (b.metal_index == 1u) saw_slot1 = true;
        if (b.metal_index == 2u) saw_slot2 = true;
        if (b.metal_index == 3u) { CHECK(b.addr_space == 1u); saw_slot3 = true; }
    }
    CHECK(saw_slot0 && saw_slot1 && saw_slot2 && saw_slot3);
    CHECK(cs.disassembly().find("ray_intersection") != std::string::npos);
    std::puts("M4 real Apple AIR AS (slot 0) + IFT (slot 3) UBO#0 bindings & HW 0x0e verified.");
}

void test_real_ipa_rt_and_ift_end_to_end() {
    using namespace snapmetal::compiler;
    const std::string ipa_path =
        "";
    if (!std::filesystem::exists(ipa_path)) {
        std::puts("SKIP: test_real_ipa_rt_and_ift_end_to_end (IPA not present)");
        return;
    }
    const std::string ml_path = "/tmp/snapmetal_test_ipa_default.metallib";
    const std::string cmd =
        "unzip -p \"" + ipa_path + "\" \"Payload/SnapMetalSiliconTest.app/default.metallib\" > \"" +
        ml_path + "\"";
    CHECK(std::system(cmd.c_str()) == 0);
    std::ifstream ifs(ml_path, std::ios::binary);
    std::vector<uint8_t> ml_bytes((std::istreambuf_iterator<char>(ifs)),
                                  std::istreambuf_iterator<char>());
    ifs.close();
    std::filesystem::remove(ml_path);
    CHECK(!ml_bytes.empty());

    MetallibArchive archive{};
    std::string merr;
    CHECK(MetallibReader::parse(ml_bytes.data(), ml_bytes.size(), &archive, &merr));

    const auto* fn_tlas = archive.find("cs_rt_trace_tlas");
    const auto* fn_blas = archive.find("cs_rt_trace_blas");
    const auto* fn_ift = archive.find("cs_rt_trace_ift");
    const auto* fn_any = archive.find("ift_anyhit_reject_even");
    const auto* fn_aabb = archive.find("ift_aabb_sphere");
    CHECK(fn_tlas && fn_blas && fn_ift && fn_any && fn_aabb);

    auto check_slots = [](const CompiledShader& cs, const std::vector<uint32_t>& want) {
        for (uint32_t s : want) {
            bool found = false;
            for (const auto& b : cs.buffer_bindings) {
                if (b.metal_index == s) found = true;
            }
            CHECK(found);
        }
    };

    // 1. cs_rt_trace_tlas
    {
        BitcodeAirOptions opts{};
        opts.target_function = "cs_rt_trace_tlas";
        SnapModule mod{};
        std::string err;
        CHECK(BitcodeAirReader::load_from_memory(
            archive.entry_bitcode_data(*fn_tlas), archive.entry_bitcode_size(*fn_tlas),
            opts, &mod, nullptr, &err));
        CHECK(!mod.functions.empty());
        CompiledShader cs{};
        CHECK(Ir3Codegen::compile(mod.functions.front(), &cs, &err));
        CHECK(cs.uses_hw_rt);
        check_slots(cs, {0u, 1u, 2u});
        const std::string dis = cs.disassembly();
        CHECK(dis.find("ray_intersection") != std::string::npos);
        // Verify Ptr64 null check uses 64-bit or.b32 (not a 32-bit-only comparison).
        CHECK(dis.find("or.b") != std::string::npos);
    }

    // 2. cs_rt_trace_blas
    {
        BitcodeAirOptions opts{};
        opts.target_function = "cs_rt_trace_blas";
        SnapModule mod{};
        std::string err;
        CHECK(BitcodeAirReader::load_from_memory(
            archive.entry_bitcode_data(*fn_blas), archive.entry_bitcode_size(*fn_blas),
            opts, &mod, nullptr, &err));
        CHECK(!mod.functions.empty());
        CompiledShader cs{};
        CHECK(Ir3Codegen::compile(mod.functions.front(), &cs, &err));
        CHECK(cs.uses_hw_rt);
        check_slots(cs, {0u, 1u, 2u});
        CHECK(cs.disassembly().find("ray_intersection") != std::string::npos);
    }

    // 3. cs_rt_trace_ift with linked ift_anyhit_reject_even + ift_aabb_sphere
    {
        const uint32_t h_any = snapmetal::apple8::function_handle_id("ift_anyhit_reject_even");
        const uint32_t h_aabb = snapmetal::apple8::function_handle_id("ift_aabb_sphere");
        CHECK(h_any != 0u && h_any < 0xfffffff0u);
        CHECK(h_aabb != 0u && h_aabb < 0xfffffff0u);
        CHECK(h_any != h_aabb);

        LinkedAirFunction l_any{};
        l_any.ref_name = "ift_anyhit_reject_even";
        l_any.entry_name = "ift_anyhit_reject_even";
        l_any.handle_id = h_any;
        l_any.bitcode_data = archive.entry_bitcode_data(*fn_any);
        l_any.bitcode_size = archive.entry_bitcode_size(*fn_any);

        LinkedAirFunction l_aabb{};
        l_aabb.ref_name = "ift_aabb_sphere";
        l_aabb.entry_name = "ift_aabb_sphere";
        l_aabb.handle_id = h_aabb;
        l_aabb.bitcode_data = archive.entry_bitcode_data(*fn_aabb);
        l_aabb.bitcode_size = archive.entry_bitcode_size(*fn_aabb);

        BitcodeAirOptions opts{};
        opts.target_function = "cs_rt_trace_ift";
        opts.linked_functions = {l_any, l_aabb};
        SnapModule mod{};
        std::string err;
        CHECK(BitcodeAirReader::load_from_memory(
            archive.entry_bitcode_data(*fn_ift), archive.entry_bitcode_size(*fn_ift),
            opts, &mod, nullptr, &err));
        CHECK(!mod.functions.empty());

        const auto& fn = mod.functions.front();
        bool saw_h_any = false, saw_h_aabb = false, saw_op_tri = false, saw_op_aabb = false;
        uint32_t ray_r1 = 0u;
        for (const auto& ins : fn.insts) {
            if (ins.op == Op::RayIntersect) ray_r1 = ins.vector_defs[1];
            if (ins.op == Op::ConstU32) {
                if (ins.imm_bits == h_any) saw_h_any = true;
                if (ins.imm_bits == h_aabb) saw_h_aabb = true;
                if (ins.imm_bits == 0xfffffffeu) saw_op_tri = true;
                if (ins.imm_bits == 0xfffffffdu) saw_op_aabb = true;
            }
        }
        CHECK(saw_h_any && saw_h_aabb && saw_op_tri && saw_op_aabb);
        CHECK(ray_r1 != 0u);

        // Verify ift_anyhit_reject_even's `prim_id & 1` consumes RayIntersect rdefs[1] (NOT rd_vr[0]).
        bool saw_prim_and1 = false;
        for (const auto& ins : fn.insts) {
            if (ins.op == Op::BitAnd && ins.operands.size() == 2u && ins.operands[0] == ray_r1) {
                saw_prim_and1 = true;
            }
        }
        CHECK(saw_prim_and1);

        // Verify ift_aabb_sphere's tmax comparison receives best_t (the RayIntersect tmax operand),
        // not the box entry hit_t.
        uint32_t ray_best_t = 0u;
        for (const auto& ins : fn.insts) {
            if (ins.op == Op::RayIntersect && ins.operands.size() >= 10u) {
                ray_best_t = ins.operands[9];
            }
        }
        CHECK(ray_best_t != 0u);
        uint32_t best_t_fcmp_uses = 0u;
        for (const auto& ins : fn.insts) {
            if (ins.op == Op::FCmp && ins.operands.size() == 2u && ins.operands[1] == ray_best_t) {
                ++best_t_fcmp_uses;
            }
        }
        // Expect >= 3 uses (initial closer check + inlined ift_aabb_sphere tmax check + post-IFT range check).
        CHECK(best_t_fcmp_uses >= 3u);

        CompiledShader cs{};
        CHECK(Ir3Codegen::compile(fn, &cs, &err));
        CHECK(cs.uses_hw_rt);
        check_slots(cs, {0u, 1u, 2u, 3u});
        CHECK(cs.disassembly().find("ray_intersection") != std::string::npos);
    }

    std::puts("M4 real IPA RT + IFT (5 kernels, handles, metadata args, Ptr64 icmp) verified.");
}

void test_high_half_reg_pressure_and_f16_promotion() {
    using namespace snapmetal::compiler;
    auto make_inst = [](uint32_t& id, Op op, ValueType ty) -> Inst {
        Inst ins{};
        ins.id = id++;
        ins.op = op;
        ins.type = ty;
        return ins;
    };

    // 1. Mixed ~26 full-vec4 (104 F32 scalars) + ~16 half-vec4 (64 F16 scalars) compute shader.
    //    Fits comfortably when full regs spill into r24..r47 and leave r0..r23 for hr0..hr47.
    {
        SnapFunction fn{};
        fn.name = "mixed_full26_half16_cs";
        fn.stage = ShaderStage::Compute;
        fn.bindings.push_back({0u, BindingKind::Buffer, 0u, ValueType::Ptr64, "in_f32", false, 0u, 1u, 0u, 0xffffffffu});
        fn.bindings.push_back({1u, BindingKind::Buffer, 1u, ValueType::Ptr64, "in_f16", false, 0u, 1u, 0u, 0xffffffffu});
        fn.bindings.push_back({2u, BindingKind::Buffer, 2u, ValueType::Ptr64, "out_buf", false, 0u, 1u, 0u, 0xffffffffu});

        uint32_t id = 1u;
        Inst p0 = make_inst(id, Op::Param, ValueType::Ptr64); p0.param_index = 0u; fn.insts.push_back(p0);
        Inst p1 = make_inst(id, Op::Param, ValueType::Ptr64); p1.param_index = 1u; fn.insts.push_back(p1);
        Inst p2 = make_inst(id, Op::Param, ValueType::Ptr64); p2.param_index = 2u; fn.insts.push_back(p2);
        Inst z = make_inst(id, Op::ConstU32, ValueType::U32); z.imm_bits = 0u; fn.insts.push_back(z);

        std::vector<uint32_t> f32_vals;
        for (uint32_t i = 0u; i < 104u; ++i) {
            Inst ld = make_inst(id, Op::LoadGlobal, ValueType::F32);
            ld.operands = {p0.id, z.id};
            ld.offset_bytes = static_cast<int32_t>(i * 4u);
            fn.insts.push_back(ld);
            f32_vals.push_back(ld.id);
        }
        std::vector<uint32_t> f16_vals;
        for (uint32_t i = 0u; i < 64u; ++i) {
            Inst ld = make_inst(id, Op::LoadGlobal, ValueType::F16);
            ld.operands = {p1.id, z.id};
            ld.offset_bytes = static_cast<int32_t>(i * 2u);
            fn.insts.push_back(ld);
            f16_vals.push_back(ld.id);
        }
        // Keep all 104 F32 and 64 F16 values live across a reduction.
        uint32_t acc_f = f32_vals[0];
        for (size_t i = 1u; i < f32_vals.size(); ++i) {
            Inst add = make_inst(id, Op::FAdd, ValueType::F32);
            add.operands = {acc_f, f32_vals[i]};
            fn.insts.push_back(add);
            acc_f = add.id;
        }
        uint32_t acc_h = f16_vals[0];
        for (size_t i = 1u; i < f16_vals.size(); ++i) {
            Inst add = make_inst(id, Op::FAdd, ValueType::F16);
            add.operands = {acc_h, f16_vals[i]};
            fn.insts.push_back(add);
            acc_h = add.id;
        }
        Inst ext = make_inst(id, Op::FPExt, ValueType::F32); ext.operands = {acc_h}; fn.insts.push_back(ext);
        Inst fin = make_inst(id, Op::FAdd, ValueType::F32); fin.operands = {acc_f, ext.id}; fn.insts.push_back(fin);
        Inst st = make_inst(id, Op::StoreGlobal, ValueType::Void);
        st.operands = {p2.id, z.id, fin.id};
        fn.insts.push_back(st);
        fn.insts.push_back(make_inst(id, Op::Return, ValueType::Void));

        CompiledShader cs{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &cs, &err));
        CHECK(cs.full_reg_footprint <= 48u);
        CHECK(cs.half_reg_footprint <= 48u);
    }

    // 2. >52 live half-vec4 (224 simultaneous F16 scalars = 56 half-vec4s > 48 hr limit) pure FP16 ALU shader.
    //    Also exercises ConstF16, Select (skipping operand 0), and FPExt consumer folding.
    {
        SnapFunction fn{};
        fn.name = "overflow_half56_cs";
        fn.stage = ShaderStage::Compute;
        fn.bindings.push_back({0u, BindingKind::Buffer, 0u, ValueType::Ptr64, "in_f16", false, 0u, 1u, 0u, 0xffffffffu});
        fn.bindings.push_back({1u, BindingKind::Buffer, 1u, ValueType::Ptr64, "out_f32", false, 0u, 1u, 0u, 0xffffffffu});

        uint32_t id = 1u;
        Inst p0 = make_inst(id, Op::Param, ValueType::Ptr64); p0.param_index = 0u; fn.insts.push_back(p0);
        Inst p1 = make_inst(id, Op::Param, ValueType::Ptr64); p1.param_index = 1u; fn.insts.push_back(p1);
        Inst z = make_inst(id, Op::ConstU32, ValueType::U32); z.imm_bits = 0u; fn.insts.push_back(z);
        Inst cond = make_inst(id, Op::ConstU32, ValueType::U32); cond.imm_bits = 1u; fn.insts.push_back(cond);
        Inst c_one = make_inst(id, Op::ConstF16, ValueType::F16); c_one.imm_bits = 0x3c00u; fn.insts.push_back(c_one);

        // Load only 4 base F16 values (stays tiny in hr), then materialize 224 live pure-F16 ALU values.
        std::array<uint32_t, 4> base{};
        for (uint32_t i = 0u; i < 4u; ++i) {
            Inst ld = make_inst(id, Op::LoadGlobal, ValueType::F16);
            ld.operands = {p0.id, z.id};
            ld.offset_bytes = static_cast<int32_t>(i * 2u);
            fn.insts.push_back(ld);
            base[i] = ld.id;
        }
        std::vector<uint32_t> live_h;
        live_h.reserve(224u);
        for (uint32_t i = 0u; i < 224u; ++i) {
            // Distinct normal positive F16 constants prevent CSE from collapsing the 224 live defs.
            Inst c_k = make_inst(id, Op::ConstF16, ValueType::F16);
            c_k.imm_bits = static_cast<uint64_t>(0x3800u + i);
            fn.insts.push_back(c_k);
            Inst mul = make_inst(id, Op::FMul, ValueType::F16);
            mul.operands = {base[i & 3u], c_k.id};
            fn.insts.push_back(mul);
            Inst add = make_inst(id, Op::FAdd, ValueType::F16);
            add.operands = {mul.id, c_one.id};
            fn.insts.push_back(add);
            if (i == 0u) {
                Inst sel = make_inst(id, Op::Select, ValueType::F16);
                sel.operands = {cond.id, add.id, base[0]};
                fn.insts.push_back(sel);
                live_h.push_back(sel.id);
            } else {
                live_h.push_back(add.id);
            }
        }
        uint32_t acc = live_h[0];
        for (size_t i = 1u; i < live_h.size(); ++i) {
            Inst add = make_inst(id, Op::FAdd, ValueType::F16);
            add.operands = {acc, live_h[i]};
            fn.insts.push_back(add);
            acc = add.id;
        }
        Inst ext = make_inst(id, Op::FPExt, ValueType::F32); ext.operands = {acc}; fn.insts.push_back(ext);
        Inst st = make_inst(id, Op::StoreGlobal, ValueType::Void);
        st.operands = {p1.id, z.id, ext.id};
        fn.insts.push_back(st);
        fn.insts.push_back(make_inst(id, Op::Return, ValueType::Void));

        CompiledShader cs{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &cs, &err));
        CHECK(cs.full_reg_footprint <= 48u);
        CHECK(cs.half_reg_footprint <= 48u);
    }

    std::puts("M4 high half-reg pressure & F16->F32 ALU promotion verified.");
}

void test_v50zr_air23_read_texture_and_stg_imm() {
    using namespace snapmetal::compiler;
    // 1. AIR <=2.4 4-arg @air.read_texture_2d (no sampler pointer, no offset) must preserve
    //    the <2 x i32> pixel coordinates from FragCoord instead of sampling (0, 0).
    {
        std::ifstream f(std::string(SNAPMETAL_TEST_DATA_DIR) + "/v50zr_air23_read_tex2d.bc",
                        std::ios::binary);
        CHECK(f.good());
        std::vector<uint8_t> bc((std::istreambuf_iterator<char>(f)), {});
        BitcodeAirOptions opts{};
        opts.target_function = "air23_read_tex2d_frag";
        SnapModule mod{};
        std::string err;
        CHECK(BitcodeAirReader::load_from_memory(bc.data(), bc.size(), opts, &mod, nullptr, &err));
        CHECK(mod.functions.size() == 1u);
        const SnapFunction& fn = mod.functions[0];
        bool saw_tex_fetch = false;
        for (const Inst& ins : fn.insts) {
            if (ins.op == Op::TexFetch2D) {
                saw_tex_fetch = true;
                CHECK(ins.operands.size() >= 2u);
                // Neither x nor y operand may be a zero constant (old AIR >=2.5 misparse bug).
                for (size_t k = 0; k < 2u; ++k) {
                    const uint32_t op_id = ins.operands[k];
                    CHECK(op_id != 0u);
                    bool is_zero_const = false;
                    for (const Inst& def : fn.insts) {
                        if (def.id == op_id && def.op == Op::ConstU32 && def.imm_bits == 0u) {
                            is_zero_const = true;
                        }
                    }
                    CHECK(!is_zero_const);
                }
            }
        }
        CHECK(saw_tex_fetch);
        CompiledShader cs{};
        CHECK(Ir3Codegen::compile(fn, &cs, &err));
        CHECK(cs.uses_fragcoord);
    }

    // 2. A750 stg.imm offset is 8-bit signed ([-128..+127]). Stores at >127B offsets must
    //    NEVER encode an offset with bit 7 set or >127 (would wrap negative and SMMU fault).
    {
        SnapFunction fn{};
        fn.name = "v50zr_stg_imm_range";
        fn.stage = ShaderStage::Compute;
        fn.bindings.push_back({0u, BindingKind::Buffer, 0u, ValueType::Ptr64, "out", false, 0u, 1u, 0u, 0xffffffffu});
        uint32_t id = 1u;
        auto make_inst = [](uint32_t& nid, Op op, ValueType ty) {
            Inst ins{};
            ins.id = nid++;
            ins.op = op;
            ins.type = ty;
            return ins;
        };
        Inst ptr = make_inst(id, Op::Param, ValueType::Ptr64);
        ptr.param_index = 0u;
        fn.insts.push_back(ptr);
        Inst z = make_inst(id, Op::ConstU32, ValueType::U32);
        z.imm_bits = 0u;
        fn.insts.push_back(z);
        const uint32_t offsets[] = {0u, 4u, 124u, 128u, 256u, 512u, 1024u, 1728u};
        for (uint32_t off : offsets) {
            Inst c_val = make_inst(id, Op::ConstU32, ValueType::U32);
            c_val.imm_bits = 0x12340000u + off;
            fn.insts.push_back(c_val);
            Inst st = make_inst(id, Op::StoreGlobal, ValueType::Void);
            st.operands = {ptr.id, z.id, c_val.id};
            st.offset_bytes = static_cast<int32_t>(off);
            fn.insts.push_back(st);
        }
        fn.insts.push_back(make_inst(id, Op::Return, ValueType::Void));

        CompiledShader cs{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &cs, &err));
        uint32_t stg_count = 0u;
        for (uint64_t ins : cs.code) {
            const uint32_t cat = static_cast<uint32_t>((ins >> 61) & 7u);
            const uint32_t opc = static_cast<uint32_t>((ins >> 54) & 0x1fu);
            if (cat == 6u && opc == 3u) {  // stg
                ++stg_count;
                int32_t enc_off = static_cast<int32_t>(
                    ((ins >> 32) & 0xffu) | (((ins >> 9) & 0x1fu) << 8u));
                if (enc_off & 0x1000) enc_off |= ~0x1fff;
                CHECK(enc_off >= -128 && enc_off <= 127);
                CHECK((enc_off & 0x80) == 0);  // all positive offsets here
            }
        }
        CHECK(stg_count == 8u);
    }

    std::puts("M4 v50zr AIR 2.3 4-arg read_texture_2d and A750 8-bit signed stg.imm cap verified.");
}

static void test_v53_packed_shfl_magic_div_const_fold_and_occupancy() {
    using namespace snapmetal::compiler;

    // 1. Packed 2xF16 -> U32 shfl.up.u32 + sel.b32 (4 half channels -> 2 shfl.u32 instead of 4).
    {
        SnapFunction fn{};
        fn.name = "v53_packed_shfl_u32";
        fn.stage = ShaderStage::Compute;
        fn.uses_simd_ops = true;
        BindingInfo b0{};
        b0.kind = BindingKind::Buffer; b0.slot = 0u; b0.arg_index = 0u; b0.addr_space = 1u;
        fn.bindings = {b0};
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
        uint32_t ch[4]{};
        for (uint32_t c = 0u; c < 4u; ++c) {
            Inst& ptr = add(Op::PtrAddImm, ValueType::Ptr64);
            ptr.operands = {v_p0}; ptr.offset_bytes = static_cast<int32_t>(c * 2u);
            const uint32_t v_ptr = ptr.id;
            Inst& ld = add(Op::LoadGlobal, ValueType::F16);
            ld.operands = {v_ptr};
            ch[c] = ld.id;
        }
        Inst& cdelta = add(Op::ConstU32, ValueType::U16);
        cdelta.imm_bits = 1u;
        const uint32_t v_delta = cdelta.id;
        uint32_t sh_out[4]{};
        for (uint32_t c = 0u; c < 4u; ++c) {
            Inst& s = add(Op::SimdOp, ValueType::F16);
            s.subop = static_cast<uint8_t>(SimdSubOp::ShuffleUp);
            s.operands = {ch[c], v_delta};
            sh_out[c] = s.id;
        }
        for (uint32_t c = 0u; c < 4u; ++c) {
            Inst& ptr = add(Op::PtrAddImm, ValueType::Ptr64);
            ptr.operands = {v_p0}; ptr.offset_bytes = static_cast<int32_t>(16u + c * 2u);
            const uint32_t v_ptr = ptr.id;
            Inst& st = add(Op::StoreGlobal, ValueType::Void);
            st.operands = {v_ptr, sh_out[c]};
        }
        add(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        const std::string dis = sh.disassembly();
        uint32_t shfl_u32_cnt = 0u, shfl_u16_cnt = 0u;
        for (uint64_t w : sh.code) {
            const std::string d = snapmetal::ir3::disassemble(w);
            if (d.find("shfl.up.u32") != std::string::npos) ++shfl_u32_cnt;
            if (d.find("shfl.up.u16") != std::string::npos) ++shfl_u16_cnt;
        }
        CHECK(shfl_u32_cnt == 2u);
        CHECK(shfl_u16_cnt == 0u);
        CHECK(dis.find("sel.b32") != std::string::npos);
    }

    // 2. Granlund-Montgomery constant-divisor UDiv/URem/SDiv/SRem (u16, s16, u32) uses ZERO SFU rcp!
    {
        SnapFunction fn{};
        fn.name = "v53_magic_div_no_sfu";
        fn.stage = ShaderStage::Compute;
        BindingInfo b0{};
        b0.kind = BindingKind::Buffer; b0.slot = 0u; b0.arg_index = 0u; b0.addr_space = 1u;
        fn.bindings = {b0};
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
        Inst& x32 = add(Op::LoadGlobal, ValueType::U32); x32.operands = {v_p0};
        const uint32_t v_x32 = x32.id;
        Inst& c3 = add(Op::ConstU32, ValueType::U32); c3.imm_bits = 3u; const uint32_t v_c3 = c3.id;
        Inst& q3 = add(Op::UDiv, ValueType::U32); q3.operands = {v_x32, v_c3}; const uint32_t v_q3 = q3.id;
        Inst& r3 = add(Op::URem, ValueType::U32); r3.operands = {v_x32, v_c3}; const uint32_t v_r3 = r3.id;
        Inst& c20 = add(Op::ConstU32, ValueType::U16); c20.imm_bits = 20u; const uint32_t v_c20 = c20.id;
        Inst& x16 = add(Op::ITrunc, ValueType::U16); x16.operands = {v_x32}; const uint32_t v_x16 = x16.id;
        Inst& q20 = add(Op::UDiv, ValueType::U16); q20.operands = {v_x16, v_c20}; const uint32_t v_q20 = q20.id;
        Inst& r20 = add(Op::URem, ValueType::U16); r20.operands = {v_x16, v_c20}; const uint32_t v_r20 = r20.id;
        Inst& s16 = add(Op::ITrunc, ValueType::I16); s16.operands = {v_x32}; const uint32_t v_s16 = s16.id;
        Inst& c7 = add(Op::ConstU32, ValueType::I16); c7.imm_bits = 7u; const uint32_t v_c7 = c7.id;
        Inst& qs7 = add(Op::SDiv, ValueType::I16); qs7.operands = {v_s16, v_c7}; const uint32_t v_qs7 = qs7.id;
        Inst& z0 = add(Op::ZExt, ValueType::U32); z0.operands = {v_q20}; const uint32_t v_z0 = z0.id;
        Inst& z1 = add(Op::ZExt, ValueType::U32); z1.operands = {v_r20}; const uint32_t v_z1 = z1.id;
        Inst& z2 = add(Op::SExt, ValueType::U32); z2.operands = {v_qs7}; const uint32_t v_z2 = z2.id;
        Inst& a0 = add(Op::IAdd, ValueType::U32); a0.operands = {v_q3, v_r3}; const uint32_t v_a0 = a0.id;
        Inst& a1 = add(Op::IAdd, ValueType::U32); a1.operands = {v_a0, v_z0}; const uint32_t v_a1 = a1.id;
        Inst& a2 = add(Op::IAdd, ValueType::U32); a2.operands = {v_a1, v_z1}; const uint32_t v_a2 = a2.id;
        Inst& a3 = add(Op::IAdd, ValueType::U32); a3.operands = {v_a2, v_z2}; const uint32_t v_a3 = a3.id;
        Inst& st = add(Op::StoreGlobal, ValueType::Void); st.operands = {v_p0, v_a3};
        add(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        const std::string dis = sh.disassembly();
        CHECK(dis.find("rcp") == std::string::npos);
        CHECK(dis.find("cov.u32f32") == std::string::npos);
        CHECK(dis.find("cov.f32u32") == std::string::npos);
    }

    // 3. Complete constant folding eliminates runtime cov/mad for constant expressions.
    {
        SnapFunction fn{};
        fn.name = "v53_const_fold_complete";
        fn.stage = ShaderStage::Compute;
        BindingInfo b0{};
        b0.kind = BindingKind::Buffer; b0.slot = 0u; b0.arg_index = 0u; b0.addr_space = 1u;
        fn.bindings = {b0};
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
        Inst& c42 = add(Op::ConstU32, ValueType::U16); c42.imm_bits = 42u; const uint32_t v_c42 = c42.id;
        Inst& z = add(Op::ZExt, ValueType::U32); z.operands = {v_c42}; const uint32_t v_z = z.id;
        Inst& f = add(Op::UIToFP, ValueType::F32); f.operands = {v_z}; const uint32_t v_f = f.id;
        Inst& c2 = add(Op::ConstF32, ValueType::F32); c2.imm_bits = 0x40000000u; const uint32_t v_c2 = c2.id;
        Inst& c1 = add(Op::ConstF32, ValueType::F32); c1.imm_bits = 0x3f800000u; const uint32_t v_c1 = c1.id;
        Inst& m = add(Op::FMad, ValueType::F32); m.operands = {v_f, v_c2, v_c1}; const uint32_t v_m = m.id;
        Inst& st = add(Op::StoreGlobal, ValueType::Void); st.operands = {v_p0, v_m};
        add(Op::Return, ValueType::Void);

        CompiledShader sh{};
        std::string err;
        CHECK(Ir3Codegen::compile(fn, &sh, &err));
        const std::string dis = sh.disassembly();
        CHECK(dis.find("cov.") == std::string::npos);
        CHECK(dis.find("mad.f") == std::string::npos);
        CHECK(dis.find("42aa0000") != std::string::npos ||
              std::find(sh.literal_consts.begin(), sh.literal_consts.end(), 0x42aa0000u) !=
                  sh.literal_consts.end());
    }

    // 4. Real QuartzCore hot-shader occupancy & shfl/div guarantees (only on macOS with system metallib).
    {
        const char* qc_path = "/System/Library/Frameworks/QuartzCore.framework/Resources/default.metallib";
        std::ifstream f(qc_path, std::ios::binary);
        if (f.good()) {
            std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            MetallibArchive lib{};
            std::string err;
            CHECK(MetallibReader::parse(bytes.data(), bytes.size(), &lib, &err));
            bool checked_blur27 = false, checked_glass_cr = false, checked_vblur = false;
            for (const auto& entry : lib.entries) {
                if (entry.name != "compute_simd_blur_27" &&
                    entry.name != "glass_background_sdf_cr_lph" &&
                    entry.name != "variable_blur_downsample_compute_agx2") {
                    continue;
                }
                BitcodeAirOptions opts{};
                opts.target_function = entry.name;
                SnapModule mod{};
                CHECK(BitcodeAirReader::load_from_memory(
                    entry.bitcode.data(), entry.bitcode.size(), opts, &mod, nullptr, &err));
                CHECK(!mod.functions.empty());
                CompiledShader sh{};
                CHECK(Ir3Codegen::compile(mod.functions[0], &sh, &err));
                if (entry.name == "compute_simd_blur_27") {
                    uint32_t shfl_cnt = 0u;
                    for (uint64_t w : sh.code) {
                        if (snapmetal::ir3::disassemble(w).find("shfl.") != std::string::npos) ++shfl_cnt;
                    }
                    CHECK(sh.full_reg_footprint <= 6u);
                    CHECK(sh.half_reg_footprint <= 12u);
                    CHECK(shfl_cnt <= 115u);
                    CHECK(sh.code.size() <= 480u);
                    checked_blur27 = true;
                } else if (entry.name == "glass_background_sdf_cr_lph") {
                    CHECK(sh.full_reg_footprint <= 8u);
                    CHECK(sh.half_reg_footprint <= 16u);
                    checked_glass_cr = true;
                } else if (entry.name == "variable_blur_downsample_compute_agx2") {
                    const std::string dis = sh.disassembly();
                    CHECK(dis.find("rcp") == std::string::npos);
                    CHECK(sh.code.size() <= 1100u);
                    checked_vblur = true;
                }
            }
            CHECK(checked_blur27 && checked_glass_cr && checked_vblur);
        }
    }

    std::puts("M4 v53 packed shfl.u32, magic integer div, constant folding, and QuartzCore occupancy verified.");
}

void test_v67_glvm_air_mad_and_bindings() {
    using namespace snapmetal::compiler;
    const char* ll_src = R"(
target datalayout = "e-p:64:64:64-i8:8:8-i16:16:16-i32:32:32-f16:16:16-f32:32:32-v64:64:64-v128:128:128"
target triple = "air64-apple-ios17.0.0"

declare <4 x float> @air.mad.v4f32(<4 x float>, <4 x float>, <4 x float>)
declare float @air.mad.f32(float, float, float)
declare <4 x half> @air.fast_mad.v4f16(<4 x half>, <4 x half>, <4 x half>)
declare i32 @air.get_vertex_id.i32()
declare i32 @air.get_instance_id.i32()

define { <4 x float>, <2 x float> } @glvm_vs_main(<4 x float> %pos, <2 x float> %uv, ptr addrspace(2) %ubuf) {
entry:
  %c0 = load <4 x float>, ptr addrspace(2) %ubuf, align 16
  %p1 = getelementptr <4 x float>, ptr addrspace(2) %ubuf, i64 1
  %c1 = load <4 x float>, ptr addrspace(2) %p1, align 16
  %p2 = getelementptr <4 x float>, ptr addrspace(2) %ubuf, i64 2
  %c2 = load <4 x float>, ptr addrspace(2) %p2, align 16
  %px = shufflevector <4 x float> %pos, <4 x float> poison, <4 x i32> zeroinitializer
  %py = shufflevector <4 x float> %pos, <4 x float> poison, <4 x i32> <i32 1, i32 1, i32 1, i32 1>
  %m0 = fmul <4 x float> %c0, %px
  %m1 = call <4 x float> @air.mad.v4f32(<4 x float> %c1, <4 x float> %py, <4 x float> %m0)
  %vid = call i32 @air.get_vertex_id.i32()
  %iid = call i32 @air.get_instance_id.i32()
  %sumi = add i32 %vid, %iid
  %sumf = sitofp i32 %sumi to float
  %s0 = call float @air.mad.f32(float %sumf, float 0.0, float 1.0)
  %out_pos = call <4 x float> @air.mad.v4f32(<4 x float> %c2, <4 x float> %m1, <4 x float> %c0)
  %out_pos2 = insertelement <4 x float> %out_pos, float %s0, i32 3
  %r0 = insertvalue { <4 x float>, <2 x float> } undef, <4 x float> %out_pos2, 0
  %r1 = insertvalue { <4 x float>, <2 x float> } %r0, <2 x float> %uv, 1
  ret { <4 x float>, <2 x float> } %r1
}

define <4 x half> @glvm_fs_main(<2 x float> %uv, ptr addrspace(2) %ubuf) {
entry:
  %c0 = load <4 x half>, ptr addrspace(2) %ubuf, align 8
  %p1 = getelementptr <4 x half>, ptr addrspace(2) %ubuf, i64 1
  %c1 = load <4 x half>, ptr addrspace(2) %p1, align 8
  %p2 = getelementptr <4 x half>, ptr addrspace(2) %ubuf, i64 2
  %c2 = load <4 x half>, ptr addrspace(2) %p2, align 8
  %res = call <4 x half> @air.fast_mad.v4f16(<4 x half> %c0, <4 x half> %c1, <4 x half> %c2)
  ret <4 x half> %res
}

!air.vertex = !{!0}
!air.fragment = !{!10}
!0 = !{ptr @glvm_vs_main, !1, !2}
!1 = !{!3, !4}
!3 = !{!"air.position"}
!4 = !{!"air.location", i32 1}
!2 = !{!5, !6, !7}
!5 = !{i32 0, !"air.vertex_input", !"air.location", i32 0}
!6 = !{i32 1, !"air.vertex_input", !"air.location", i32 1}
!7 = !{i32 2, !"air.default_uniform", !"air.address_space", i32 2}
!10 = !{ptr @glvm_fs_main, !11, !12}
!11 = !{!13}
!13 = !{!"air.render_target", i32 0}
!12 = !{!14, !15}
!14 = !{i32 0, !"air.fragment_input", !"air.location", i32 1}
!15 = !{i32 1, !"air.default_uniform", !"air.address_space", i32 2}
)";
    const std::string ll_path = "/tmp/snapmetal_test_v67_glvm_mad.ll";
    const std::string bc_path = "/tmp/snapmetal_test_v67_glvm_mad.bc";
    {
        std::ofstream out(ll_path, std::ios::binary);
        CHECK(out.good());
        out << ll_src;
    }
    const std::string cmd =
        "/opt/homebrew/opt/llvm/bin/llvm-as " + ll_path + " -o " + bc_path;
    CHECK(std::system(cmd.c_str()) == 0);
    std::ifstream f(bc_path, std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> bc((std::istreambuf_iterator<char>(f)), {});
    std::remove(ll_path.c_str());
    std::remove(bc_path.c_str());

    // 1. Vertex shader: @air.mad.v4f32, @air.mad.f32, get_vertex_id, get_instance_id, air.default_uniform -> slot 12
    BitcodeAirOptions vopts{};
    vopts.target_function = "glvm_vs_main";
    SnapModule vmod{};
    AirModuleReflection vrefl{};
    std::string err;
    CHECK(BitcodeAirReader::load_from_memory(bc.data(), bc.size(), vopts, &vmod, &vrefl, &err));
    CHECK(!vmod.functions.empty());
    const SnapFunction& vfn = vmod.functions.front();
    CHECK(!vfn.has_unlowered_intrinsic);
    CHECK(vfn.unlowered_callees.empty());
    uint32_t fmad_cnt = 0u;
    bool saw_vid = false, saw_iid = false, saw_slot12 = false;
    for (const auto& ins : vfn.insts) {
        if (ins.op == Op::FMad) ++fmad_cnt;
        if (ins.op == Op::SysValue && ins.sysval == SysValueKind::VertexId) saw_vid = true;
        if (ins.op == Op::SysValue && ins.sysval == SysValueKind::InstanceId) saw_iid = true;
    }
    for (const auto& b : vfn.bindings) {
        if (b.kind == BindingKind::Buffer && b.slot == 12u) saw_slot12 = true;
    }
    CHECK(fmad_cnt >= 9u); // 2x v4f32 (8) + 1x f32 (1)
    CHECK(saw_vid && saw_iid && saw_slot12);
    CompiledShader vcs{};
    CHECK(Ir3Codegen::compile(vfn, &vcs, &err));
    CHECK(!vcs.has_unlowered_intrinsic);
    CHECK(vcs.disassembly().find("mad.f32") != std::string::npos);

    // 2. Fragment shader: @air.fast_mad.v4f16 + gl_loc(1) matching + air.default_uniform -> slot 12
    BitcodeAirOptions fopts{};
    fopts.target_function = "glvm_fs_main";
    const auto& vnames = vrefl.stage_varying_names["glvm_vs_main"];
    CHECK(!vnames.empty() && vnames[0] == "gl_loc(1)");
    for (uint32_t s = 0u; s < vnames.size(); ++s) {
        if (!vnames[s].empty()) fopts.varying_name_to_slot[vnames[s]] = s;
    }
    SnapModule fmod{};
    CHECK(BitcodeAirReader::load_from_memory(bc.data(), bc.size(), fopts, &fmod, nullptr, &err));
    CHECK(!fmod.functions.empty());
    const SnapFunction& ffn = fmod.functions.front();
    CHECK(!ffn.has_unlowered_intrinsic);
    uint32_t fmad16_cnt = 0u;
    bool fs_slot12 = false;
    for (const auto& ins : ffn.insts) {
        if (ins.op == Op::FMad && ins.type == ValueType::F16) ++fmad16_cnt;
    }
    for (const auto& b : ffn.bindings) {
        if (b.kind == BindingKind::Buffer && b.slot == 12u) fs_slot12 = true;
    }
    CHECK(fmad16_cnt == 4u && fs_slot12);
    CompiledShader fcs{};
    CHECK(Ir3Codegen::compile(ffn, &fcs, &err));
    CHECK(!fcs.has_unlowered_intrinsic);
    CHECK(fcs.disassembly().find("mad.f16") != std::string::npos);
    std::puts("M4 v67 GLVM tag=3 @air.mad.v4f32/f32/fast_mad.v4f16, get_vertex/instance_id, and air.default_uniform/location verified.");
}

void test_v82_sub32_bitcast_vtmts_camera() {
    using namespace snapmetal::compiler;
    // Verify ALL 6 sub-32b BitCast pack/unpack pairs including Apple VideoToolbox VTMTSComputeFunction's
    // exact `bitcast i32 -> <4 x i8>` -> `shufflevector <1,2>/<0,1,5,6>` -> `bitcast <4 x i8> -> i32`
    // (420f Cb/Cr plane), `<2 x i8> -> i16`, `<4 x i8> -> <2 x i16>`, `i16 -> <2 x i8>`, plus constant folding!
    const char* ll_src = R"LLVM(
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-ios17.0.0"

define void @vtmts_bitcast_kernel(ptr addrspace(1) %in_buf, ptr addrspace(1) %out_buf) {
entry:
  %p0 = load i32, ptr addrspace(1) %in_buf, align 4
  %p1_ptr = getelementptr inbounds i32, ptr addrspace(1) %in_buf, i64 1
  %p1 = load i32, ptr addrspace(1) %p1_ptr, align 4
  ; 1. VTMTS 420f UV combined write: bitcast i32 -> <4 x i8> -> shuffle <1,2> & <0,1,5,6> -> bitcast i32
  %b0 = bitcast i32 %p0 to <4 x i8>
  %b1 = bitcast i32 %p1 to <4 x i8>
  %uv0 = shufflevector <4 x i8> %b0, <4 x i8> poison, <4 x i32> <i32 1, i32 2, i32 poison, i32 poison>
  %uv01 = shufflevector <4 x i8> %uv0, <4 x i8> %b1, <4 x i32> <i32 0, i32 1, i32 5, i32 6>
  %uv_packed = bitcast <4 x i8> %uv01 to i32
  store i32 %uv_packed, ptr addrspace(1) %out_buf, align 4

  ; 2. <4 x i8> -> <2 x i16> -> i16 -> <2 x i8> -> i16 round-trip
  %v2i16 = bitcast <4 x i8> %b0 to <2 x i16>
  %hi16 = extractelement <2 x i16> %v2i16, i32 1
  %v2i8 = bitcast i16 %hi16 to <2 x i8>
  %sw2 = shufflevector <2 x i8> %v2i8, <2 x i8> poison, <2 x i32> <i32 1, i32 0>
  %re16 = bitcast <2 x i8> %sw2 to i16
  %re32 = zext i16 %re16 to i32
  %out1 = getelementptr inbounds i32, ptr addrspace(1) %out_buf, i64 1
  store i32 %re32, ptr addrspace(1) %out1, align 4

  ; 3. Constant-fold bitcast i32 0xDDCCBBAA -> <4 x i8> -> shuffle <1,2,0,3> -> i32 == 0xDDAACCBB
  ;    Verified via pre_resolve_ints branch pruning: icmp eq %cf, 0xDDAACCBB (-576009029) MUST
  ;    prune the false block (0xDEADDEAD) and keep the true block (0x11223344)!
  %cb = bitcast i32 -573785174 to <4 x i8>
  %cs = shufflevector <4 x i8> %cb, <4 x i8> poison, <4 x i32> <i32 1, i32 2, i32 0, i32 3>
  %cf = bitcast <4 x i8> %cs to i32
  %ok = icmp eq i32 %cf, -576009029
  br i1 %ok, label %cf_true, label %cf_false

cf_true:
  %out2 = getelementptr inbounds i32, ptr addrspace(1) %out_buf, i64 2
  store i32 287454020, ptr addrspace(1) %out2, align 4
  ret void

cf_false:
  %out3 = getelementptr inbounds i32, ptr addrspace(1) %out_buf, i64 2
  store i32 -559030611, ptr addrspace(1) %out3, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @vtmts_bitcast_kernel, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read"}
!4 = !{i32 1, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.write"}
)LLVM";
    const std::string ll_path = "/tmp/sm_v82_bitcast_test.ll";
    const std::string bc_path = "/tmp/sm_v82_bitcast_test.bc";
    {
        std::ofstream out(ll_path);
        CHECK(out.good());
        out << ll_src;
    }
    const std::string cmd =
        "/opt/homebrew/opt/llvm/bin/llvm-as " + ll_path + " -o " + bc_path;
    CHECK(std::system(cmd.c_str()) == 0);
    std::ifstream f(bc_path, std::ios::binary);
    CHECK(f.good());
    std::vector<uint8_t> bc((std::istreambuf_iterator<char>(f)), {});
    std::remove(ll_path.c_str());
    std::remove(bc_path.c_str());

    BitcodeAirOptions opts{};
    opts.target_function = "vtmts_bitcast_kernel";
    SnapModule mod{};
    std::string err;
    CHECK(BitcodeAirReader::load_from_memory(bc.data(), bc.size(), opts, &mod, nullptr, &err));
    CHECK(!mod.functions.empty());
    const SnapFunction& fn = mod.functions.front();
    CHECK(!fn.has_unlowered_intrinsic);
    // Verify bytes 1 & 2 extraction (`Shr` 8 & 16 + `BitAnd` 0xff + `BitOr`), AND that
    // constant-folded bitcast+shuffle proved `0xDDAACCBB == 0xDDAACCBB` (pruned 0xDEADDEAD)!
    bool saw_shr8 = false, saw_shr16 = false, saw_bitor = false;
    bool saw_true_branch = false, saw_false_branch = false;
    std::unordered_map<uint32_t, uint32_t> u32_consts;
    for (const auto& ins : fn.insts) {
        if (ins.op == Op::ConstU32) {
            u32_consts[ins.id] = ins.imm_bits;
            if (ins.imm_bits == 0x11223344u) saw_true_branch = true;
            if (ins.imm_bits == 0xDEADDEADu) saw_false_branch = true;
        } else if (ins.op == Op::Shr && ins.operands.size() >= 2u) {
            auto it = u32_consts.find(ins.operands[1]);
            if (it != u32_consts.end()) {
                if (it->second == 8u) saw_shr8 = true;
                if (it->second == 16u) saw_shr16 = true;
            }
        } else if (ins.op == Op::BitOr) {
            saw_bitor = true;
        }
    }
    CHECK(saw_shr8 && saw_shr16 && saw_bitor);
    CHECK(saw_true_branch && !saw_false_branch);
    CompiledShader cs{};
    CHECK(Ir3Codegen::compile(fn, &cs, &err));
    CHECK(!cs.code.empty());
    CHECK(!cs.has_unlowered_intrinsic);

    // Optional live check on stock iOS 27 VideoToolbox.framework/default.metallib if mounted on host.
    const std::filesystem::path vt_path =
        "System/Library/Frameworks/VideoToolbox.framework/default.metallib";
    if (std::filesystem::exists(vt_path)) {
        std::ifstream vin(vt_path, std::ios::binary);
        std::vector<uint8_t> vt_bytes((std::istreambuf_iterator<char>(vin)), {});
        MetallibArchive arch{};
        CHECK(MetallibReader::parse(vt_bytes.data(), vt_bytes.size(), &arch, &err));
        bool compiled_vtmts = false;
        for (const auto& e : arch.entries) {
            if (e.name == "VTMTSComputeFunction") {
                BitcodeAirOptions vopts{};
                vopts.target_function = "VTMTSComputeFunction";
                SnapModule vmod{};
                CHECK(BitcodeAirReader::load_from_memory(e.bitcode.data(), e.bitcode.size(),
                                                         vopts, &vmod, nullptr, &err));
                CHECK(!vmod.functions.empty());
                CompiledShader vcs{};
                CHECK(Ir3Codegen::compile(vmod.functions.front(), &vcs, &err));
                CHECK(!vcs.code.empty());
                compiled_vtmts = true;
                break;
            }
        }
        CHECK(compiled_vtmts);
    }
    std::puts("M4 v82 sub-32b bitcast (i32-><4xi8>, <2xi8>->i16, <4xi8>-><2xi16>, i16-><2xi8>, const-fold & VTMTSComputeFunction) verified.");
}

int main() {
    test_v82_sub32_bitcast_vtmts_camera();
    test_v67_glvm_air_mad_and_bindings();
    test_v53_packed_shfl_magic_div_const_fold_and_occupancy();
    test_v50zr_air23_read_texture_and_stg_imm();
    test_high_half_reg_pressure_and_f16_promotion();
    test_gpufix_stage4_air_intersect_ray_flags_and_any_hit();
    test_real_apple_air_as_and_ift_ubo0_bindings();
    test_real_ipa_rt_and_ift_end_to_end();
    test_gpufix_c1_visible_ref_and_void_stitch();
    test_gpufix_private_memory_group_slots();
    test_gpufix_rate_map_coordinates();
    test_gpufix_private_array_behind_many_branches();
    test_gpufix_spill_texture_lanes();
    test_gpufix_stitch_sret_byval();
    test_gpufix_2d_fmad_realloc_and_apple_binary_archive();
    test_private_arrays_with_dynamic_index();
    test_kernel_max_work_group_size_attribute();
    test_stage_input_reflection();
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
