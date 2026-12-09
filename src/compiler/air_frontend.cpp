#include "snapmetal/air_frontend.hpp"

#include <llvm/ADT/APFloat.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/AsmParser/Parser.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Metadata.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <vector>

namespace snapmetal::compiler {

namespace {

bool is_bitcode_magic(const uint8_t* p, size_t n) noexcept {
    if (n < 4u) return false;
    if (p[0] == 'B' && p[1] == 'C' && p[2] == 0xc0u && p[3] == 0xdeu) {
        return true;
    }
    if (p[0] == 0xdeu && p[1] == 0xc0u && p[2] == 0x17u && p[3] == 0x0bu) {
        return true;
    }
    return false;
}

bool is_metallib_magic(const uint8_t* p, size_t n) noexcept {
    return n >= 4u && p[0] == 'M' && p[1] == 'T' && p[2] == 'L' && p[3] == 'B';
}

ValueType map_scalar_type(const llvm::Type* ty) noexcept {
    if (!ty || ty->isVoidTy()) return ValueType::Void;
    if (ty->isHalfTy()) return ValueType::F16;
    if (ty->isFloatTy()) return ValueType::F32;
    if (ty->isIntegerTy(16)) return ValueType::U16;
    if (ty->isIntegerTy(1) || ty->isIntegerTy(8) || ty->isIntegerTy(32)) return ValueType::U32;
    if (ty->isIntegerTy(64)) return ValueType::U32;
    if (ty->isPointerTy()) return ValueType::Ptr64;
    return ValueType::U32;
}

void flatten_type(const llvm::Type* ty, std::vector<ValueType>& out) {
    if (!ty || ty->isVoidTy()) return;
    if (const auto* vt = llvm::dyn_cast<llvm::FixedVectorType>(ty)) {
        const ValueType elem = map_scalar_type(vt->getElementType());
        for (unsigned i = 0; i < vt->getNumElements(); ++i) {
            out.push_back(elem);
        }
        return;
    }
    if (const auto* st = llvm::dyn_cast<llvm::StructType>(ty)) {
        for (unsigned i = 0; i < st->getNumElements(); ++i) {
            flatten_type(st->getElementType(i), out);
        }
        return;
    }
    if (const auto* at = llvm::dyn_cast<llvm::ArrayType>(ty)) {
        for (uint64_t i = 0; i < at->getNumElements(); ++i) {
            flatten_type(at->getElementType(), out);
        }
        return;
    }
    out.push_back(map_scalar_type(ty));
}

size_t flat_lane_count(const llvm::Type* ty) {
    std::vector<ValueType> tmp;
    flatten_type(ty, tmp);
    return tmp.size();
}

std::pair<size_t, size_t> aggregate_slice(const llvm::Type* ty,
                                          llvm::ArrayRef<unsigned> indices) {
    size_t offset = 0;
    const llvm::Type* cur = ty;
    for (unsigned idx : indices) {
        if (const auto* st = llvm::dyn_cast<llvm::StructType>(cur)) {
            for (unsigned i = 0; i < idx && i < st->getNumElements(); ++i) {
                offset += flat_lane_count(st->getElementType(i));
            }
            cur = st->getElementType(idx);
        } else if (const auto* at = llvm::dyn_cast<llvm::ArrayType>(cur)) {
            const size_t elem_lanes = flat_lane_count(at->getElementType());
            offset += static_cast<size_t>(idx) * elem_lanes;
            cur = at->getElementType();
        } else {
            break;
        }
    }
    return {offset, flat_lane_count(cur)};
}

struct AirEntryMeta {
    ShaderStage stage = ShaderStage::Compute;
    const llvm::MDNode* entry_md = nullptr;
};

std::unordered_map<const llvm::Function*, AirEntryMeta> collect_stage_metadata(
    const llvm::Module& mod) {
    std::unordered_map<const llvm::Function*, AirEntryMeta> stages;
    auto scan = [&](const char* md_name, ShaderStage st) {
        const llvm::NamedMDNode* nmd = mod.getNamedMetadata(md_name);
        if (!nmd) return;
        for (const llvm::MDNode* entry : nmd->operands()) {
            if (entry->getNumOperands() == 0) continue;
            if (const auto* vmd = llvm::dyn_cast<llvm::ValueAsMetadata>(entry->getOperand(0))) {
                if (const auto* fn = llvm::dyn_cast<llvm::Function>(vmd->getValue())) {
                    stages[fn] = AirEntryMeta{st, entry};
                }
            }
        }
    };
    scan("air.kernel", ShaderStage::Compute);
    scan("air.vertex", ShaderStage::Vertex);
    scan("air.fragment", ShaderStage::Fragment);
    return stages;
}

CmpPred map_fcmp_pred(llvm::CmpInst::Predicate p) noexcept {
    switch (p) {
        case llvm::CmpInst::FCMP_OLT:
        case llvm::CmpInst::FCMP_ULT: return CmpPred::Lt;
        case llvm::CmpInst::FCMP_OLE:
        case llvm::CmpInst::FCMP_ULE: return CmpPred::Le;
        case llvm::CmpInst::FCMP_OGT:
        case llvm::CmpInst::FCMP_UGT: return CmpPred::Gt;
        case llvm::CmpInst::FCMP_OGE:
        case llvm::CmpInst::FCMP_UGE: return CmpPred::Ge;
        case llvm::CmpInst::FCMP_OEQ:
        case llvm::CmpInst::FCMP_UEQ: return CmpPred::Eq;
        case llvm::CmpInst::FCMP_ONE:
        case llvm::CmpInst::FCMP_UNE: return CmpPred::Ne;
        default: return CmpPred::Ne;
    }
}

std::pair<CmpPred, bool> map_icmp_pred(llvm::CmpInst::Predicate p) noexcept {
    switch (p) {
        case llvm::CmpInst::ICMP_ULT: return {CmpPred::Lt, true};
        case llvm::CmpInst::ICMP_SLT: return {CmpPred::Lt, false};
        case llvm::CmpInst::ICMP_ULE: return {CmpPred::Le, true};
        case llvm::CmpInst::ICMP_SLE: return {CmpPred::Le, false};
        case llvm::CmpInst::ICMP_UGT: return {CmpPred::Gt, true};
        case llvm::CmpInst::ICMP_SGT: return {CmpPred::Gt, false};
        case llvm::CmpInst::ICMP_UGE: return {CmpPred::Ge, true};
        case llvm::CmpInst::ICMP_SGE: return {CmpPred::Ge, false};
        case llvm::CmpInst::ICMP_EQ: return {CmpPred::Eq, true};
        case llvm::CmpInst::ICMP_NE: return {CmpPred::Ne, true};
        default: return {CmpPred::Ne, true};
    }
}

bool contains_ci(llvm::StringRef hay, llvm::StringRef needle) {
    return hay.contains_insensitive(needle);
}

class FunctionLowerer {
public:
    explicit FunctionLowerer(const llvm::DataLayout& dl) : dl_(dl) {}

    bool lower(const llvm::Function& fn,
               const AirEntryMeta& meta,
               SnapFunction* out,
               std::string* err) {
        out->name = fn.getName().str();
        out->stage = meta.stage;
        out->bindings.clear();
        out->insts.clear();
        out->num_vfd_inputs = 0;
        out->num_vpc_varyings = 0;
        out->uses_kill = false;

        value_lanes_.clear();
        tex_arg_slots_.clear();
        samp_arg_slots_.clear();
        block_labels_.clear();
        phi_defs_.clear();
        next_id_ = 1u;

        // Parse optional AIR input metadata hints by argument name if present.
        struct ArgMetaHint {
            bool valid = false;
            BindingKind kind = BindingKind::Buffer;
            uint32_t slot = 0;
            bool flat = false;
            SysValueKind sysval = SysValueKind::None;
        };
        std::unordered_map<std::string, ArgMetaHint> hints_by_name;
        if (meta.entry_md && meta.entry_md->getNumOperands() >= 3u) {
            if (const auto* inputs = llvm::dyn_cast<llvm::MDNode>(meta.entry_md->getOperand(2))) {
                uint32_t auto_buf = 0, auto_tex = 0, auto_samp = 0, auto_in = 0;
                for (const llvm::MDOperand& op : inputs->operands()) {
                    const auto* arg_md = llvm::dyn_cast<llvm::MDNode>(op.get());
                    if (!arg_md || arg_md->getNumOperands() == 0) continue;
                    ArgMetaHint h{};
                    h.valid = true;
                    std::string arg_name;
                    for (unsigned k = 0; k < arg_md->getNumOperands(); ++k) {
                        if (const auto* s = llvm::dyn_cast<llvm::MDString>(arg_md->getOperand(k))) {
                            const llvm::StringRef str = s->getString();
                            if (str == "air.buffer") {
                                h.kind = BindingKind::Buffer;
                                h.slot = auto_buf++;
                            } else if (str == "air.texture") {
                                h.kind = BindingKind::Texture2D;
                                h.slot = auto_tex++;
                            } else if (str == "air.sampler") {
                                h.kind = BindingKind::Sampler;
                                h.slot = auto_samp++;
                            } else if (str == "air.vertex_input" || str == "air.fragment_input") {
                                h.kind = BindingKind::StageIn;
                                h.slot = auto_in++;
                            } else if (str == "air.flat") {
                                h.flat = true;
                            } else if (str == "air.vertex_id") {
                                h.sysval = SysValueKind::VertexId;
                            } else if (str == "air.instance_id") {
                                h.sysval = SysValueKind::InstanceId;
                            } else if (str == "air.position") {
                                h.sysval = SysValueKind::FragCoordX;
                            } else if (str == "air.arg_name" && k + 1u < arg_md->getNumOperands()) {
                                if (const auto* nm =
                                        llvm::dyn_cast<llvm::MDString>(arg_md->getOperand(k + 1u))) {
                                    arg_name = nm->getString().str();
                                }
                            } else if (str == "air.location_index" &&
                                       k + 1u < arg_md->getNumOperands()) {
                                if (const auto* ci = llvm::mdconst::dyn_extract<llvm::ConstantInt>(
                                        arg_md->getOperand(k + 1u))) {
                                    h.slot = static_cast<uint32_t>(ci->getZExtValue());
                                }
                            }
                        }
                    }
                    if (!arg_name.empty()) {
                        hints_by_name[arg_name] = h;
                    }
                }
            }
        }

        // Lower function parameters -> Param / StageInput / Texture / Sampler / SysValue.
        uint32_t next_buf_slot = 0;
        uint32_t next_tex_slot = 0;
        uint32_t next_samp_slot = 0;
        uint32_t next_stage_slot = 0;
        uint32_t next_param_idx = 0;

        for (const llvm::Argument& arg : fn.args()) {
            const std::string arg_name =
                arg.hasName() ? arg.getName().str() : ("arg" + std::to_string(arg.getArgNo()));
            const llvm::Type* ty = arg.getType();
            const ArgMetaHint* hint = nullptr;
            if (auto it = hints_by_name.find(arg_name); it != hints_by_name.end()) {
                hint = &it->second;
            }

            // Detect texture / sampler handle arguments cleanly across LLVM 23 opaque ptrs / structs.
            bool is_tex = (hint && hint->kind == BindingKind::Texture2D) ||
                          contains_ci(arg_name, "tex");
            bool is_samp = (hint && hint->kind == BindingKind::Sampler) ||
                           contains_ci(arg_name, "samp");
            if (ty->isTargetExtTy()) {
                const auto* tet = llvm::cast<llvm::TargetExtType>(ty);
                if (contains_ci(tet->getName(), "texture")) is_tex = true;
                if (contains_ci(tet->getName(), "sampler")) is_samp = true;
            }
            if (ty->isPointerTy()) {
                const unsigned as = ty->getPointerAddressSpace();
                if (!is_tex && !is_samp && (as == 1u || as == 2u || as == 0u || !hint)) {
                    // Pointer to buffer / constant buffer
                    BindingInfo bind{};
                    bind.arg_index = arg.getArgNo();
                    bind.kind = BindingKind::Buffer;
                    bind.slot = hint ? hint->slot : next_buf_slot++;
                    bind.type = ValueType::Ptr64;
                    bind.name = arg_name;
                    out->bindings.push_back(bind);

                    Inst p{};
                    p.id = next_id_++;
                    p.op = Op::Param;
                    p.type = ValueType::Ptr64;
                    p.param_index = next_param_idx++;
                    p.slot = static_cast<uint8_t>(bind.slot);
                    out->insts.push_back(p);
                    value_lanes_[&arg] = {p.id};
                    continue;
                }
            }

            if (is_tex) {
                const uint32_t tslot = hint ? hint->slot : next_tex_slot++;
                BindingInfo bind{};
                bind.arg_index = arg.getArgNo();
                bind.kind = BindingKind::Texture2D;
                bind.slot = tslot;
                bind.type = ValueType::U32;
                bind.name = arg_name;
                out->bindings.push_back(bind);
                tex_arg_slots_[&arg] = tslot;
                value_lanes_[&arg] = {emit_const_u32(tslot, out)};
                continue;
            }

            if (is_samp) {
                const uint32_t sslot = hint ? hint->slot : next_samp_slot++;
                BindingInfo bind{};
                bind.arg_index = arg.getArgNo();
                bind.kind = BindingKind::Sampler;
                bind.slot = sslot;
                bind.type = ValueType::U32;
                bind.name = arg_name;
                out->bindings.push_back(bind);
                samp_arg_slots_[&arg] = sslot;
                value_lanes_[&arg] = {emit_const_u32(sslot, out)};
                continue;
            }

            // SysValue check (vertex_id / instance_id / frag_coord / thread_pos)
            SysValueKind sv = hint ? hint->sysval : SysValueKind::None;
            if (sv == SysValueKind::None) {
                if (contains_ci(arg_name, "vertex_id") || arg_name == "vid") {
                    sv = SysValueKind::VertexId;
                } else if (contains_ci(arg_name, "instance_id") || arg_name == "iid") {
                    sv = SysValueKind::InstanceId;
                } else if (contains_ci(arg_name, "thread_pos") || contains_ci(arg_name, "tid")) {
                    sv = SysValueKind::ThreadPosX;
                }
            }
            if (sv != SysValueKind::None) {
                std::vector<ValueType> lane_types;
                flatten_type(ty, lane_types);
                std::vector<uint32_t> ids;
                for (size_t c = 0; c < lane_types.size(); ++c) {
                    Inst ins{};
                    ins.id = next_id_++;
                    ins.op = Op::SysValue;
                    ins.type = lane_types[c];
                    ins.comp = static_cast<uint8_t>(c);
                    ins.sysval = sv;
                    if (sv == SysValueKind::ThreadPosX && c == 1u) {
                        ins.sysval = SysValueKind::ThreadPosY;
                    } else if (sv == SysValueKind::FragCoordX && c == 1u) {
                        ins.sysval = SysValueKind::FragCoordY;
                    }
                    out->insts.push_back(ins);
                    ids.push_back(ins.id);
                }
                value_lanes_[&arg] = std::move(ids);
                continue;
            }

            // Stage input or scalar/vector constant parameter
            std::vector<ValueType> lane_types;
            flatten_type(ty, lane_types);
            const uint32_t slot = hint ? hint->slot : next_stage_slot++;

            BindingInfo bind{};
            bind.arg_index = arg.getArgNo();
            bind.kind = BindingKind::StageIn;
            bind.slot = slot;
            bind.type = lane_types.empty() ? ValueType::U32 : lane_types[0];
            bind.name = arg_name;
            out->bindings.push_back(bind);

            std::vector<uint32_t> ids;
            ids.reserve(lane_types.size());
            if (meta.stage == ShaderStage::Vertex || meta.stage == ShaderStage::Fragment) {
                const bool is_vfd = (meta.stage == ShaderStage::Vertex);
                if (is_vfd) {
                    out->num_vfd_inputs = std::max(out->num_vfd_inputs, slot + 1u);
                } else {
                    out->num_vpc_varyings = std::max(out->num_vpc_varyings, slot + 1u);
                }
                for (size_t c = 0; c < lane_types.size(); ++c) {
                    Inst si{};
                    si.id = next_id_++;
                    si.op = Op::StageInput;
                    si.type = lane_types[c];
                    si.slot = static_cast<uint8_t>(slot);
                    si.comp = static_cast<uint8_t>(c & 0x3u);
                    si.flag = (hint && hint->flat) ||
                              (!is_vfd && !is_float_type(lane_types[c]));
                    out->insts.push_back(si);
                    ids.push_back(si.id);
                }
            } else {
                for (size_t c = 0; c < lane_types.size(); ++c) {
                    Inst p{};
                    p.id = next_id_++;
                    p.op = Op::Param;
                    p.type = lane_types[c];
                    p.param_index = next_param_idx++;
                    p.slot = static_cast<uint8_t>(slot);
                    p.comp = static_cast<uint8_t>(c & 0x3u);
                    out->insts.push_back(p);
                    ids.push_back(p.id);
                }
            }
            value_lanes_[&arg] = std::move(ids);
        }

        // Pre-assign basic block labels and pre-allocate PHI output SSA IDs.
        uint32_t next_label = 1u;
        for (const llvm::BasicBlock& bb : fn) {
            block_labels_[&bb] = next_label++;
            for (const llvm::Instruction& inst : bb) {
                if (const auto* phi = llvm::dyn_cast<llvm::PHINode>(&inst)) {
                    std::vector<ValueType> tys;
                    flatten_type(phi->getType(), tys);
                    std::vector<uint32_t> ids;
                    for (ValueType t : tys) {
                        const uint32_t id = next_id_++;
                        ids.push_back(id);
                        phi_defs_[phi].push_back({id, t});
                    }
                    value_lanes_[phi] = std::move(ids);
                }
            }
        }

        // Lower basic blocks in function order (skipping empty entry label if single block).
        const bool multi_block = fn.size() > 1u;
        for (const llvm::BasicBlock& bb : fn) {
            if (multi_block) {
                Inst lbl{};
                lbl.id = next_id_++;
                lbl.op = Op::Label;
                lbl.type = ValueType::Void;
                lbl.aux_id = block_labels_.at(&bb);
                out->insts.push_back(lbl);
            }
            for (const llvm::Instruction& inst : bb) {
                if (!lower_inst(inst, bb, meta.stage, out, err)) {
                    return false;
                }
            }
        }

        return true;
    }

private:
    uint32_t emit_const_u32(uint32_t v, SnapFunction* out, ValueType ty = ValueType::U32) {
        Inst c{};
        c.id = next_id_++;
        c.op = Op::ConstU32;
        c.type = ty;
        c.imm_bits = v;
        out->insts.push_back(c);
        return c.id;
    }

    uint32_t emit_const_fp(const llvm::APFloat& apf, bool is_half, SnapFunction* out) {
        Inst c{};
        c.id = next_id_++;
        if (is_half) {
            llvm::APFloat f = apf;
            bool loses = false;
            f.convert(llvm::APFloat::IEEEhalf(), llvm::APFloat::rmNearestTiesToEven, &loses);
            c.op = Op::ConstF16;
            c.type = ValueType::F16;
            c.imm_bits = f.bitcastToAPInt().getZExtValue() & 0xffffu;
        } else {
            llvm::APFloat f = apf;
            bool loses = false;
            f.convert(llvm::APFloat::IEEEsingle(), llvm::APFloat::rmNearestTiesToEven, &loses);
            c.op = Op::ConstF32;
            c.type = ValueType::F32;
            c.imm_bits = f.bitcastToAPInt().getZExtValue() & 0xffffffffu;
        }
        out->insts.push_back(c);
        return c.id;
    }

    std::vector<uint32_t> get_lanes(const llvm::Value* v,
                                    SnapFunction* out,
                                    std::string* err) {
        if (auto it = value_lanes_.find(v); it != value_lanes_.end()) {
            return it->second;
        }

        std::vector<uint32_t> lanes;
        if (const auto* cfp = llvm::dyn_cast<llvm::ConstantFP>(v)) {
            const bool is_half = cfp->getType()->getScalarType()->isHalfTy();
            const uint32_t cid = emit_const_fp(cfp->getValueAPF(), is_half, out);
            const size_t n = std::max<size_t>(1u, flat_lane_count(cfp->getType()));
            lanes.assign(n, cid);
        } else if (const auto* cint = llvm::dyn_cast<llvm::ConstantInt>(v)) {
            const ValueType t =
                cint->getType()->getScalarSizeInBits() <= 16u ? ValueType::U16 : ValueType::U32;
            const uint32_t cid =
                emit_const_u32(static_cast<uint32_t>(cint->getZExtValue() & 0xffffffffu), out, t);
            const size_t n = std::max<size_t>(1u, flat_lane_count(cint->getType()));
            lanes.assign(n, cid);
        } else if (const auto* cdv = llvm::dyn_cast<llvm::ConstantDataVector>(v)) {
            for (unsigned i = 0; i < cdv->getNumElements(); ++i) {
                const auto* elem = cdv->getElementAsConstant(i);
                const std::vector<uint32_t> sub = get_lanes(elem, out, err);
                if (sub.empty()) return {};
                lanes.push_back(sub[0]);
            }
        } else if (const auto* cv = llvm::dyn_cast<llvm::ConstantVector>(v)) {
            for (unsigned i = 0; i < cv->getNumOperands(); ++i) {
                const std::vector<uint32_t> sub = get_lanes(cv->getOperand(i), out, err);
                if (sub.empty()) return {};
                lanes.push_back(sub[0]);
            }
        } else if (llvm::isa<llvm::ConstantAggregateZero>(v) ||
                   llvm::isa<llvm::UndefValue>(v) ||
                   llvm::isa<llvm::ConstantPointerNull>(v)) {
            std::vector<ValueType> tys;
            flatten_type(v->getType(), tys);
            for (ValueType t : tys) {
                if (t == ValueType::F16) {
                    Inst c{};
                    c.id = next_id_++;
                    c.op = Op::ConstF16;
                    c.type = ValueType::F16;
                    c.imm_bits = 0u;
                    out->insts.push_back(c);
                    lanes.push_back(c.id);
                } else if (t == ValueType::F32) {
                    Inst c{};
                    c.id = next_id_++;
                    c.op = Op::ConstF32;
                    c.type = ValueType::F32;
                    c.imm_bits = 0u;
                    out->insts.push_back(c);
                    lanes.push_back(c.id);
                } else {
                    lanes.push_back(emit_const_u32(0u, out, t));
                }
            }
        } else if (const auto* cs = llvm::dyn_cast<llvm::ConstantStruct>(v)) {
            for (unsigned i = 0; i < cs->getNumOperands(); ++i) {
                const std::vector<uint32_t> sub = get_lanes(cs->getOperand(i), out, err);
                if (sub.empty()) return {};
                lanes.insert(lanes.end(), sub.begin(), sub.end());
            }
        } else if (const auto* cexpr = llvm::dyn_cast<llvm::ConstantExpr>(v)) {
            // Unwrap simple bitcast constant expressions cleanly.
            if (cexpr->isCast() && cexpr->getNumOperands() >= 1u) {
                std::vector<uint32_t> sub = get_lanes(cexpr->getOperand(0), out, err);
                if (!sub.empty()) {
                    value_lanes_[v] = sub;
                    return sub;
                }
            }
        }

        if (lanes.empty()) {
            if (err) {
                std::string tmp;
                llvm::raw_string_ostream rso(tmp);
                v->print(rso);
                *err = "failed to materialize LLVM value: " + tmp;
            }
            return {};
        }
        value_lanes_.emplace(v, lanes);
        return lanes;
    }

    uint32_t get_scalar(const llvm::Value* v, SnapFunction* out, std::string* err) {
        const std::vector<uint32_t> lanes = get_lanes(v, out, err);
        if (lanes.empty()) return 0u;
        return lanes[0];
    }

    bool emit_phi_copies(const llvm::BasicBlock& cur_bb,
                         const llvm::BasicBlock* succ_bb,
                         SnapFunction* out,
                         std::string* err) {
        for (const llvm::Instruction& inst : *succ_bb) {
            const auto* phi = llvm::dyn_cast<llvm::PHINode>(&inst);
            if (!phi) break;
            const llvm::Value* incoming = phi->getIncomingValueForBlock(&cur_bb);
            const std::vector<uint32_t> src_lanes = get_lanes(incoming, out, err);
            const auto& dst_defs = phi_defs_.at(phi);
            if (src_lanes.size() != dst_defs.size()) {
                if (err) *err = "PHI incoming lane mismatch";
                return false;
            }
            for (size_t i = 0; i < dst_defs.size(); ++i) {
                Inst m{};
                m.id = next_id_++;
                m.op = Op::Mov;
                m.type = dst_defs[i].type;
                m.aux_id = dst_defs[i].id; // target pre-allocated PHI SSA ID
                m.operands = {src_lanes[i]};
                out->insts.push_back(m);
            }
        }
        return true;
    }

    static bool bb_has_phis(const llvm::BasicBlock* bb) {
        return bb && !bb->empty() && llvm::isa<llvm::PHINode>(bb->front());
    }

    uint32_t emit_binop(Op op,
                        ValueType ty,
                        uint32_t lhs,
                        uint32_t rhs,
                        bool fast_math,
                        SnapFunction* out) {
        Inst ins{};
        ins.id = next_id_++;
        ins.op = op;
        ins.type = ty;
        ins.operands = {lhs, rhs};
        ins.fast_math = fast_math;
        out->insts.push_back(ins);
        return ins.id;
    }

    uint32_t emit_unop(Op op, ValueType ty, uint32_t x, bool fast_math, SnapFunction* out) {
        Inst ins{};
        ins.id = next_id_++;
        ins.op = op;
        ins.type = ty;
        ins.operands = {x};
        ins.fast_math = fast_math;
        out->insts.push_back(ins);
        return ins.id;
    }

    bool lower_return(const llvm::ReturnInst* ret,
                      ShaderStage stage,
                      SnapFunction* out,
                      std::string* err) {
        const llvm::Value* rv = ret->getReturnValue();
        if (!rv) {
            Inst r{};
            r.id = next_id_++;
            r.op = Op::Return;
            r.type = ValueType::Void;
            out->insts.push_back(r);
            return true;
        }

        const std::vector<uint32_t> lanes = get_lanes(rv, out, err);
        if (lanes.empty()) return false;

        if (stage == ShaderStage::Compute) {
            Inst r{};
            r.id = next_id_++;
            r.op = Op::Return;
            r.type = ValueType::Void;
            r.operands = {lanes[0]};
            out->insts.push_back(r);
            return true;
        }

        const llvm::Type* rty = rv->getType();
        if (stage == ShaderStage::Vertex) {
            if (const auto* st = llvm::dyn_cast<llvm::StructType>(rty)) {
                size_t offset = 0;
                uint32_t varying_slot = 0;
                for (unsigned f = 0; f < st->getNumElements(); ++f) {
                    const size_t n = flat_lane_count(st->getElementType(f));
                    const bool is_pos = (f == 0u);
                    const uint32_t slot = is_pos ? 0u : varying_slot++;
                    for (size_t c = 0; c < n && (offset + c) < lanes.size(); ++c) {
                        const uint32_t lid = lanes[offset + c];
                        std::vector<ValueType> ftys;
                        flatten_type(st->getElementType(f), ftys);
                        Inst so{};
                        so.id = next_id_++;
                        so.op = Op::StageOutput;
                        so.type = ftys[c];
                        so.slot = static_cast<uint8_t>(slot);
                        so.comp = static_cast<uint8_t>(c & 0x3u);
                        so.flag = is_pos;
                        so.operands = {lid};
                        out->insts.push_back(so);
                    }
                    offset += n;
                }
            } else {
                std::vector<ValueType> tys;
                flatten_type(rty, tys);
                for (size_t c = 0; c < lanes.size(); ++c) {
                    Inst so{};
                    so.id = next_id_++;
                    so.op = Op::StageOutput;
                    so.type = tys[c];
                    so.slot = 0u;
                    so.comp = static_cast<uint8_t>(c & 0x3u);
                    so.flag = true; // [[position]]
                    so.operands = {lanes[c]};
                    out->insts.push_back(so);
                }
            }
        } else {
            // Fragment MRT color output(s)
            if (const auto* st = llvm::dyn_cast<llvm::StructType>(rty)) {
                size_t offset = 0;
                for (unsigned mrt = 0; mrt < st->getNumElements(); ++mrt) {
                    std::vector<ValueType> ftys;
                    flatten_type(st->getElementType(mrt), ftys);
                    for (size_t c = 0; c < ftys.size() && (offset + c) < lanes.size(); ++c) {
                        Inst so{};
                        so.id = next_id_++;
                        so.op = Op::StageOutput;
                        so.type = ftys[c];
                        so.slot = static_cast<uint8_t>(mrt);
                        so.comp = static_cast<uint8_t>(c & 0x3u);
                        so.flag = false;
                        so.operands = {lanes[offset + c]};
                        out->insts.push_back(so);
                    }
                    offset += ftys.size();
                }
            } else {
                std::vector<ValueType> tys;
                flatten_type(rty, tys);
                for (size_t c = 0; c < lanes.size(); ++c) {
                    Inst so{};
                    so.id = next_id_++;
                    so.op = Op::StageOutput;
                    so.type = tys[c];
                    so.slot = 0u;
                    so.comp = static_cast<uint8_t>(c & 0x3u);
                    so.flag = false;
                    so.operands = {lanes[c]};
                    out->insts.push_back(so);
                }
            }
        }

        Inst r{};
        r.id = next_id_++;
        r.op = Op::Return;
        r.type = ValueType::Void;
        out->insts.push_back(r);
        return true;
    }

    bool lower_inst(const llvm::Instruction& llvm_inst,
                    const llvm::BasicBlock& cur_bb,
                    ShaderStage stage,
                    SnapFunction* out,
                    std::string* err) {
        if (llvm::isa<llvm::PHINode>(&llvm_inst)) {
            // PHI outputs were pre-assigned; copies are emitted on incoming edges.
            return true;
        }

        if (const auto* ret = llvm::dyn_cast<llvm::ReturnInst>(&llvm_inst)) {
            return lower_return(ret, stage, out, err);
        }

        if (const auto* ubr = llvm::dyn_cast<llvm::UncondBrInst>(&llvm_inst)) {
            const llvm::BasicBlock* succ = ubr->getSuccessor();
            if (!emit_phi_copies(cur_bb, succ, out, err)) return false;
            Inst b{};
            b.id = next_id_++;
            b.op = Op::Branch;
            b.type = ValueType::Void;
            b.aux_id = block_labels_.at(succ);
            out->insts.push_back(b);
            return true;
        }

        if (const auto* cbr = llvm::dyn_cast<llvm::CondBrInst>(&llvm_inst)) {
            const uint32_t cond = get_scalar(cbr->getCondition(), out, err);
            if (cond == 0u) return false;
            const llvm::BasicBlock* t_bb = cbr->getSuccessor(0);
            const llvm::BasicBlock* f_bb = cbr->getSuccessor(1);
            uint32_t t_lbl = block_labels_.at(t_bb);
            uint32_t f_lbl = block_labels_.at(f_bb);
            const bool t_phi = bb_has_phis(t_bb);
            const bool f_phi = bb_has_phis(f_bb);

            uint32_t edge_t_lbl = t_lbl;
            uint32_t edge_f_lbl = f_lbl;
            if (t_phi) edge_t_lbl = next_synthetic_label_++;
            if (f_phi) edge_f_lbl = next_synthetic_label_++;

            Inst cb{};
            cb.id = next_id_++;
            cb.op = Op::CondBranch;
            cb.type = ValueType::Void;
            cb.operands = {cond};
            cb.param_index = edge_t_lbl;
            cb.aux_id = edge_f_lbl;
            out->insts.push_back(cb);

            if (t_phi) {
                Inst l{};
                l.id = next_id_++;
                l.op = Op::Label;
                l.type = ValueType::Void;
                l.aux_id = edge_t_lbl;
                out->insts.push_back(l);
                if (!emit_phi_copies(cur_bb, t_bb, out, err)) return false;
                Inst j{};
                j.id = next_id_++;
                j.op = Op::Branch;
                j.type = ValueType::Void;
                j.aux_id = t_lbl;
                out->insts.push_back(j);
            }
            if (f_phi) {
                Inst l{};
                l.id = next_id_++;
                l.op = Op::Label;
                l.type = ValueType::Void;
                l.aux_id = edge_f_lbl;
                out->insts.push_back(l);
                if (!emit_phi_copies(cur_bb, f_bb, out, err)) return false;
                Inst j{};
                j.id = next_id_++;
                j.op = Op::Branch;
                j.type = ValueType::Void;
                j.aux_id = f_lbl;
                out->insts.push_back(j);
            }
            return true;
        }

        if (const auto* ee = llvm::dyn_cast<llvm::ExtractElementInst>(&llvm_inst)) {
            const std::vector<uint32_t> vec = get_lanes(ee->getVectorOperand(), out, err);
            const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ee->getIndexOperand());
            if (vec.empty() || !ci || ci->getZExtValue() >= vec.size()) {
                if (err) *err = "dynamic or out-of-range extractelement not supported";
                return false;
            }
            value_lanes_[&llvm_inst] = {vec[static_cast<size_t>(ci->getZExtValue())]};
            return true;
        }

        if (const auto* ie = llvm::dyn_cast<llvm::InsertElementInst>(&llvm_inst)) {
            const std::vector<uint32_t> vec = get_lanes(ie->getOperand(0), out, err);
            const uint32_t elem = get_scalar(ie->getOperand(1), out, err);
            const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(ie->getOperand(2));
            if (vec.empty() || elem == 0u || !ci || ci->getZExtValue() >= vec.size()) {
                if (err) *err = "dynamic or out-of-range insertelement not supported";
                return false;
            }
            std::vector<uint32_t> copy = vec;
            copy[static_cast<size_t>(ci->getZExtValue())] = elem;
            value_lanes_[&llvm_inst] = std::move(copy);
            return true;
        }

        if (const auto* sv = llvm::dyn_cast<llvm::ShuffleVectorInst>(&llvm_inst)) {
            const std::vector<uint32_t> v0 = get_lanes(sv->getOperand(0), out, err);
            const std::vector<uint32_t> v1 = get_lanes(sv->getOperand(1), out, err);
            if (v0.empty() || v1.empty()) return false;
            std::vector<uint32_t> res;
            const size_t n0 = v0.size();
            for (int mask : sv->getShuffleMask()) {
                if (mask < 0) {
                    res.push_back(v0[0]);
                } else if (static_cast<size_t>(mask) < n0) {
                    res.push_back(v0[static_cast<size_t>(mask)]);
                } else if (static_cast<size_t>(mask) - n0 < v1.size()) {
                    res.push_back(v1[static_cast<size_t>(mask) - n0]);
                } else {
                    if (err) *err = "shufflevector index out of bounds";
                    return false;
                }
            }
            value_lanes_[&llvm_inst] = std::move(res);
            return true;
        }

        if (const auto* ev = llvm::dyn_cast<llvm::ExtractValueInst>(&llvm_inst)) {
            const std::vector<uint32_t> agg = get_lanes(ev->getAggregateOperand(), out, err);
            if (agg.empty()) return false;
            auto [off, count] = aggregate_slice(ev->getAggregateOperand()->getType(), ev->getIndices());
            if (off + count > agg.size()) return false;
            value_lanes_[&llvm_inst] =
                std::vector<uint32_t>(agg.begin() + static_cast<ptrdiff_t>(off),
                                      agg.begin() + static_cast<ptrdiff_t>(off + count));
            return true;
        }

        if (const auto* iv = llvm::dyn_cast<llvm::InsertValueInst>(&llvm_inst)) {
            const std::vector<uint32_t> agg = get_lanes(iv->getAggregateOperand(), out, err);
            const std::vector<uint32_t> sub = get_lanes(iv->getInsertedValueOperand(), out, err);
            if (agg.empty() || sub.empty()) return false;
            auto [off, count] = aggregate_slice(iv->getAggregateOperand()->getType(), iv->getIndices());
            if (off + count > agg.size() || sub.size() != count) return false;
            std::vector<uint32_t> copy = agg;
            for (size_t i = 0; i < count; ++i) {
                copy[off + i] = sub[i];
            }
            value_lanes_[&llvm_inst] = std::move(copy);
            return true;
        }

        if (const auto* gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&llvm_inst)) {
            const uint32_t base_id = get_scalar(gep->getPointerOperand(), out, err);
            if (base_id == 0u) return false;
            llvm::APInt const_off(64, 0, true);
            if (gep->accumulateConstantOffset(dl_, const_off)) {
                Inst ptr{};
                ptr.id = next_id_++;
                ptr.op = Op::PtrAddImm;
                ptr.type = ValueType::Ptr64;
                ptr.operands = {base_id};
                ptr.offset_bytes = static_cast<int32_t>(const_off.getSExtValue());
                out->insts.push_back(ptr);
                value_lanes_[&llvm_inst] = {ptr.id};
                return true;
            }
            // Dynamic GEP index offset lowering
            uint32_t dyn_off = 0u;
            int32_t static_off = 0;
            llvm::Type* cur_ty = gep->getSourceElementType();
            for (unsigned i = 0; i < gep->getNumIndices(); ++i) {
                const llvm::Value* idx_v = gep->getOperand(1u + i);
                if (i == 0u) {
                    const uint64_t stride = dl_.getTypeAllocSize(cur_ty);
                    if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx_v)) {
                        static_off += static_cast<int32_t>(ci->getSExtValue() *
                                                           static_cast<int64_t>(stride));
                    } else {
                        const uint32_t idx_s = get_scalar(idx_v, out, err);
                        if (idx_s == 0u) return false;
                        const uint32_t stride_c =
                            emit_const_u32(static_cast<uint32_t>(stride), out, ValueType::U32);
                        const uint32_t term = emit_binop(Op::IMul, ValueType::U32, idx_s,
                                                         stride_c, false, out);
                        dyn_off = (dyn_off == 0u) ? term
                                                  : emit_binop(Op::IAdd, ValueType::U32, dyn_off,
                                                               term, false, out);
                    }
                    continue;
                }
                if (const auto* st = llvm::dyn_cast<llvm::StructType>(cur_ty)) {
                    const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx_v);
                    if (!ci) return false;
                    const unsigned field = static_cast<unsigned>(ci->getZExtValue());
                    static_off += static_cast<int32_t>(dl_.getStructLayout(const_cast<llvm::StructType*>(st))->getElementOffset(field));
                    cur_ty = st->getElementType(field);
                } else if (const auto* at = llvm::dyn_cast<llvm::ArrayType>(cur_ty)) {
                    cur_ty = at->getElementType();
                    const uint64_t stride = dl_.getTypeAllocSize(cur_ty);
                    if (const auto* ci = llvm::dyn_cast<llvm::ConstantInt>(idx_v)) {
                        static_off += static_cast<int32_t>(ci->getSExtValue() *
                                                           static_cast<int64_t>(stride));
                    } else {
                        const uint32_t idx_s = get_scalar(idx_v, out, err);
                        if (idx_s == 0u) return false;
                        const uint32_t stride_c =
                            emit_const_u32(static_cast<uint32_t>(stride), out, ValueType::U32);
                        const uint32_t term = emit_binop(Op::IMul, ValueType::U32, idx_s,
                                                         stride_c, false, out);
                        dyn_off = (dyn_off == 0u) ? term
                                                  : emit_binop(Op::IAdd, ValueType::U32, dyn_off,
                                                               term, false, out);
                    }
                }
            }
            uint32_t cur_ptr = base_id;
            if (static_off != 0) {
                Inst pimm{};
                pimm.id = next_id_++;
                pimm.op = Op::PtrAddImm;
                pimm.type = ValueType::Ptr64;
                pimm.operands = {cur_ptr};
                pimm.offset_bytes = static_off;
                out->insts.push_back(pimm);
                cur_ptr = pimm.id;
            }
            if (dyn_off != 0u) {
                Inst pdyn{};
                pdyn.id = next_id_++;
                pdyn.op = Op::PtrAdd;
                pdyn.type = ValueType::Ptr64;
                pdyn.operands = {cur_ptr, dyn_off};
                out->insts.push_back(pdyn);
                cur_ptr = pdyn.id;
            }
            value_lanes_[&llvm_inst] = {cur_ptr};
            return true;
        }

        if (const auto* ld = llvm::dyn_cast<llvm::LoadInst>(&llvm_inst)) {
            const uint32_t ptr_id = get_scalar(ld->getPointerOperand(), out, err);
            if (ptr_id == 0u) return false;
            std::vector<ValueType> tys;
            flatten_type(ld->getType(), tys);
            std::vector<uint32_t> res;
            for (size_t i = 0; i < tys.size(); ++i) {
                const uint32_t elem_sz = is_half_type(tys[i]) ? 2u : 4u;
                Inst l{};
                l.id = next_id_++;
                l.op = Op::LoadGlobal;
                l.type = tys[i];
                l.operands = {ptr_id};
                l.offset_bytes = static_cast<int32_t>(i * elem_sz);
                out->insts.push_back(l);
                res.push_back(l.id);
            }
            value_lanes_[&llvm_inst] = std::move(res);
            return true;
        }

        if (const auto* st = llvm::dyn_cast<llvm::StoreInst>(&llvm_inst)) {
            const std::vector<uint32_t> vals = get_lanes(st->getValueOperand(), out, err);
            const uint32_t ptr_id = get_scalar(st->getPointerOperand(), out, err);
            if (vals.empty() || ptr_id == 0u) return false;
            std::vector<ValueType> tys;
            flatten_type(st->getValueOperand()->getType(), tys);
            for (size_t i = 0; i < vals.size(); ++i) {
                const uint32_t elem_sz = is_half_type(tys[i]) ? 2u : 4u;
                Inst s{};
                s.id = next_id_++;
                s.op = Op::StoreGlobal;
                s.type = ValueType::Void;
                s.operands = {ptr_id, vals[i]};
                s.offset_bytes = static_cast<int32_t>(i * elem_sz);
                out->insts.push_back(s);
            }
            return true;
        }

        if (const auto* fcmp = llvm::dyn_cast<llvm::FCmpInst>(&llvm_inst)) {
            const std::vector<uint32_t> lhs = get_lanes(fcmp->getOperand(0), out, err);
            const std::vector<uint32_t> rhs = get_lanes(fcmp->getOperand(1), out, err);
            if (lhs.empty() || lhs.size() != rhs.size()) return false;
            std::vector<ValueType> op_tys;
            flatten_type(fcmp->getOperand(0)->getType(), op_tys);
            const CmpPred pred = map_fcmp_pred(fcmp->getPredicate());
            std::vector<uint32_t> res;
            for (size_t i = 0; i < lhs.size(); ++i) {
                Inst c{};
                c.id = next_id_++;
                c.op = Op::FCmp;
                c.type = is_half_type(op_tys[i]) ? ValueType::U16 : ValueType::U32;
                c.comp = static_cast<uint8_t>(pred);
                c.flag = is_half_type(op_tys[i]); // tracks half vs full comparison width
                c.fast_math = fcmp->hasNoNaNs() || fcmp->isFast();
                c.operands = {lhs[i], rhs[i]};
                out->insts.push_back(c);
                res.push_back(c.id);
            }
            value_lanes_[&llvm_inst] = std::move(res);
            return true;
        }

        if (const auto* icmp = llvm::dyn_cast<llvm::ICmpInst>(&llvm_inst)) {
            const std::vector<uint32_t> lhs = get_lanes(icmp->getOperand(0), out, err);
            const std::vector<uint32_t> rhs = get_lanes(icmp->getOperand(1), out, err);
            if (lhs.empty() || lhs.size() != rhs.size()) return false;
            std::vector<ValueType> op_tys;
            flatten_type(icmp->getOperand(0)->getType(), op_tys);
            const auto [pred, is_unsigned] = map_icmp_pred(icmp->getPredicate());
            std::vector<uint32_t> res;
            for (size_t i = 0; i < lhs.size(); ++i) {
                Inst c{};
                c.id = next_id_++;
                c.op = Op::ICmp;
                c.type = is_half_type(op_tys[i]) ? ValueType::U16 : ValueType::U32;
                c.comp = static_cast<uint8_t>(pred);
                c.flag = is_unsigned;
                c.operands = {lhs[i], rhs[i]};
                out->insts.push_back(c);
                res.push_back(c.id);
            }
            value_lanes_[&llvm_inst] = std::move(res);
            return true;
        }

        if (const auto* sel = llvm::dyn_cast<llvm::SelectInst>(&llvm_inst)) {
            const std::vector<uint32_t> cond = get_lanes(sel->getCondition(), out, err);
            const std::vector<uint32_t> tv = get_lanes(sel->getTrueValue(), out, err);
            const std::vector<uint32_t> fv = get_lanes(sel->getFalseValue(), out, err);
            if (cond.empty() || tv.empty() || tv.size() != fv.size()) return false;
            std::vector<ValueType> tys;
            flatten_type(sel->getType(), tys);
            std::vector<uint32_t> res;
            for (size_t i = 0; i < tv.size(); ++i) {
                const uint32_t clane = (cond.size() == 1u) ? cond[0] : cond[i];
                Inst s{};
                s.id = next_id_++;
                s.op = Op::Select;
                s.type = tys[i];
                s.operands = {clane, tv[i], fv[i]};
                out->insts.push_back(s);
                res.push_back(s.id);
            }
            value_lanes_[&llvm_inst] = std::move(res);
            return true;
        }

        if (const auto* uo = llvm::dyn_cast<llvm::UnaryOperator>(&llvm_inst)) {
            if (uo->getOpcode() == llvm::Instruction::FNeg) {
                const std::vector<uint32_t> xs = get_lanes(uo->getOperand(0), out, err);
                if (xs.empty()) return false;
                std::vector<ValueType> tys;
                flatten_type(uo->getType(), tys);
                std::vector<uint32_t> res;
                for (size_t i = 0; i < xs.size(); ++i) {
                    res.push_back(emit_unop(Op::FNeg, tys[i], xs[i], uo->hasAllowReassoc(), out));
                }
                value_lanes_[&llvm_inst] = std::move(res);
                return true;
            }
        }

        if (const auto* bo = llvm::dyn_cast<llvm::BinaryOperator>(&llvm_inst)) {
            const std::vector<uint32_t> lhs = get_lanes(bo->getOperand(0), out, err);
            const std::vector<uint32_t> rhs = get_lanes(bo->getOperand(1), out, err);
            if (lhs.empty() || lhs.size() != rhs.size()) return false;
            std::vector<ValueType> tys;
            flatten_type(bo->getType(), tys);
            Op op = Op::FAdd;
            switch (bo->getOpcode()) {
                case llvm::Instruction::FAdd: op = Op::FAdd; break;
                case llvm::Instruction::FSub: op = Op::FSub; break;
                case llvm::Instruction::FMul: op = Op::FMul; break;
                case llvm::Instruction::FDiv: op = Op::FDiv; break;
                case llvm::Instruction::Add: op = Op::IAdd; break;
                case llvm::Instruction::Sub: op = Op::ISub; break;
                case llvm::Instruction::Mul: op = Op::IMul; break;
                case llvm::Instruction::And: op = Op::BitAnd; break;
                case llvm::Instruction::Or: op = Op::BitOr; break;
                case llvm::Instruction::Xor: op = Op::BitXor; break;
                case llvm::Instruction::Shl: op = Op::Shl; break;
                case llvm::Instruction::LShr: op = Op::Shr; break;
                case llvm::Instruction::AShr: op = Op::AShr; break;
                default:
                    if (err) *err = std::string("unsupported binop: ") + bo->getOpcodeName();
                    return false;
            }
            const bool fm = bo->getType()->isFPOrFPVectorTy() && bo->getFastMathFlags().isFast();
            std::vector<uint32_t> res;
            for (size_t i = 0; i < lhs.size(); ++i) {
                res.push_back(emit_binop(op, tys[i], lhs[i], rhs[i], fm, out));
            }
            value_lanes_[&llvm_inst] = std::move(res);
            return true;
        }

        if (const auto* cast = llvm::dyn_cast<llvm::CastInst>(&llvm_inst)) {
            const std::vector<uint32_t> src = get_lanes(cast->getOperand(0), out, err);
            if (src.empty()) return false;
            std::vector<ValueType> dst_tys;
            flatten_type(cast->getType(), dst_tys);
            Op cop = Op::Mov;
            switch (cast->getOpcode()) {
                case llvm::Instruction::FPExt: cop = Op::FPExt; break;
                case llvm::Instruction::FPTrunc: cop = Op::FPTrunc; break;
                case llvm::Instruction::SExt: cop = Op::SExt; break;
                case llvm::Instruction::ZExt: cop = Op::ZExt; break;
                case llvm::Instruction::Trunc: cop = Op::ITrunc; break;
                case llvm::Instruction::SIToFP: cop = Op::SIToFP; break;
                case llvm::Instruction::UIToFP: cop = Op::UIToFP; break;
                case llvm::Instruction::FPToSI: cop = Op::FPToSI; break;
                case llvm::Instruction::FPToUI: cop = Op::FPToUI; break;
                default:
                    value_lanes_[&llvm_inst] = src;
                    return true;
            }
            std::vector<uint32_t> res;
            for (size_t i = 0; i < src.size(); ++i) {
                res.push_back(emit_unop(cop, dst_tys[i], src[i], false, out));
            }
            value_lanes_[&llvm_inst] = std::move(res);
            return true;
        }

        if (const auto* call = llvm::dyn_cast<llvm::CallInst>(&llvm_inst)) {
            const llvm::Function* callee = call->getCalledFunction();
            if (!callee) {
                if (err) *err = "indirect call not supported in shader IR";
                return false;
            }
            const llvm::StringRef name = callee->getName();

            if (name.starts_with("air.discard_fragment")) {
                Inst d{};
                d.id = next_id_++;
                d.op = Op::Discard;
                d.type = ValueType::Void;
                if (call->arg_size() >= 1u) {
                    const uint32_t pred = get_scalar(call->getArgOperand(0), out, err);
                    if (pred == 0u) return false;
                    d.operands = {pred};
                }
                out->insts.push_back(d);
                out->uses_kill = true;
                return true;
            }

            if (name.starts_with("air.sample_texture_2d.") ||
                name.starts_with("air.read_texture_2d.")) {
                const bool is_fetch = name.starts_with("air.read_texture_2d.");
                uint32_t tex_slot = 0u;
                uint32_t samp_slot = 0u;
                const llvm::Value* coord_val = nullptr;
                if (call->arg_size() >= 3u) {
                    if (auto it = tex_arg_slots_.find(call->getArgOperand(0));
                        it != tex_arg_slots_.end()) {
                        tex_slot = it->second;
                    }
                    if (!is_fetch) {
                        if (auto it = samp_arg_slots_.find(call->getArgOperand(1));
                            it != samp_arg_slots_.end()) {
                            samp_slot = it->second;
                        }
                        coord_val = call->getArgOperand(2);
                    } else {
                        coord_val = call->getArgOperand(1);
                    }
                } else if (call->arg_size() == 2u) {
                    coord_val = call->getArgOperand(1);
                }
                const std::vector<uint32_t> uv =
                    coord_val ? get_lanes(coord_val, out, err) : std::vector<uint32_t>{};
                if (uv.size() < 2u) {
                    if (err) *err = "texture op requires 2D coord vector";
                    return false;
                }
                std::vector<ValueType> dst_tys;
                flatten_type(call->getType(), dst_tys);
                const ValueType elem_ty = dst_tys.empty() ? ValueType::F16 : dst_tys[0];

                Inst t{};
                t.id = next_id_++;
                t.op = is_fetch ? Op::TexFetch2D : Op::TexSample2D;
                t.type = elem_ty;
                t.slot = static_cast<uint8_t>(tex_slot);
                t.aux_slot = static_cast<uint8_t>(samp_slot);
                t.operands = {uv[0], uv[1]};
                t.vector_defs = {t.id, next_id_++, next_id_++, next_id_++};
                out->insts.push_back(t);

                const size_t nres = std::min<size_t>(4u, std::max<size_t>(1u, dst_tys.size()));
                value_lanes_[&llvm_inst] =
                    std::vector<uint32_t>(t.vector_defs.begin(),
                                          t.vector_defs.begin() + static_cast<ptrdiff_t>(nres));
                return true;
            }

            if (name.starts_with("air.dot.")) {
                const std::vector<uint32_t> a = get_lanes(call->getArgOperand(0), out, err);
                const std::vector<uint32_t> b = get_lanes(call->getArgOperand(1), out, err);
                if (a.empty() || a.size() != b.size()) return false;
                const ValueType ty = map_scalar_type(call->getType());
                uint32_t acc = emit_binop(Op::FMul, ty, a[0], b[0], true, out);
                for (size_t i = 1; i < a.size(); ++i) {
                    Inst mad{};
                    mad.id = next_id_++;
                    mad.op = Op::FMad;
                    mad.type = ty;
                    mad.operands = {a[i], b[i], acc};
                    mad.fast_math = true;
                    out->insts.push_back(mad);
                    acc = mad.id;
                }
                value_lanes_[&llvm_inst] = {acc};
                return true;
            }

            if (name.starts_with("air.fract.")) {
                const std::vector<uint32_t> xs = get_lanes(call->getArgOperand(0), out, err);
                if (xs.empty()) return false;
                std::vector<ValueType> tys;
                flatten_type(call->getType(), tys);
                std::vector<uint32_t> res;
                for (size_t i = 0; i < xs.size(); ++i) {
                    const uint32_t fl = emit_unop(Op::FFloor, tys[i], xs[i], true, out);
                    res.push_back(emit_binop(Op::FSub, tys[i], xs[i], fl, true, out));
                }
                value_lanes_[&llvm_inst] = std::move(res);
                return true;
            }

            if (name.starts_with("air.fast_clamp.") || name.starts_with("air.clamp.")) {
                const std::vector<uint32_t> xs = get_lanes(call->getArgOperand(0), out, err);
                const std::vector<uint32_t> los = get_lanes(call->getArgOperand(1), out, err);
                const std::vector<uint32_t> his = get_lanes(call->getArgOperand(2), out, err);
                if (xs.empty() || los.empty() || his.empty()) return false;
                std::vector<ValueType> tys;
                flatten_type(call->getType(), tys);
                std::vector<uint32_t> res;
                for (size_t i = 0; i < xs.size(); ++i) {
                    const uint32_t lo = (los.size() == 1u) ? los[0] : los[i];
                    const uint32_t hi = (his.size() == 1u) ? his[0] : his[i];
                    const uint32_t m = emit_binop(Op::FMax, tys[i], xs[i], lo, true, out);
                    res.push_back(emit_binop(Op::FMin, tys[i], m, hi, true, out));
                }
                value_lanes_[&llvm_inst] = std::move(res);
                return true;
            }

            if (name.starts_with("air.mix.")) {
                const std::vector<uint32_t> as = get_lanes(call->getArgOperand(0), out, err);
                const std::vector<uint32_t> bs = get_lanes(call->getArgOperand(1), out, err);
                const std::vector<uint32_t> ts = get_lanes(call->getArgOperand(2), out, err);
                if (as.empty() || bs.empty() || ts.empty()) return false;
                std::vector<ValueType> tys;
                flatten_type(call->getType(), tys);
                std::vector<uint32_t> res;
                for (size_t i = 0; i < as.size(); ++i) {
                    const uint32_t tl = (ts.size() == 1u) ? ts[0] : ts[i];
                    const uint32_t diff = emit_binop(Op::FSub, tys[i], bs[i], as[i], true, out);
                    Inst mad{};
                    mad.id = next_id_++;
                    mad.op = Op::FMad;
                    mad.type = tys[i];
                    mad.operands = {diff, tl, as[i]};
                    mad.fast_math = true;
                    out->insts.push_back(mad);
                    res.push_back(mad.id);
                }
                value_lanes_[&llvm_inst] = std::move(res);
                return true;
            }

            // General elementwise scalar/vector intrinsics
            Op op = Op::FAdd;
            unsigned arity = 1u;
            if (name.starts_with("air.fma.") || name.starts_with("llvm.fma.") ||
                name.starts_with("llvm.fmuladd.")) {
                op = Op::FMad;
                arity = 3u;
            } else if (name.starts_with("air.fast_rsqrt.") || name.starts_with("air.rsqrt.")) {
                op = Op::FRsq;
            } else if (name.starts_with("air.fast_exp2.") || name.starts_with("air.exp2.") ||
                       name.starts_with("llvm.exp2.")) {
                op = Op::FExp2;
            } else if (name.starts_with("air.fast_log2.") || name.starts_with("air.log2.") ||
                       name.starts_with("llvm.log2.")) {
                op = Op::FLog2;
            } else if (name.starts_with("air.fast_sqrt.") || name.starts_with("air.sqrt.") ||
                       name.starts_with("llvm.sqrt.")) {
                op = Op::FSqrt;
            } else if (name.starts_with("air.fast_rcp.") || name.starts_with("air.rcp.")) {
                op = Op::FRcp;
            } else if (name.starts_with("air.fast_sin.") || name.starts_with("air.sin.") ||
                       name.starts_with("llvm.sin.")) {
                op = Op::FSin;
            } else if (name.starts_with("air.fast_cos.") || name.starts_with("air.cos.") ||
                       name.starts_with("llvm.cos.")) {
                op = Op::FCos;
            } else if (name.starts_with("air.floor.") || name.starts_with("llvm.floor.")) {
                op = Op::FFloor;
            } else if (name.starts_with("air.ceil.") || name.starts_with("llvm.ceil.")) {
                op = Op::FCeil;
            } else if (name.starts_with("air.trunc.") || name.starts_with("llvm.trunc.")) {
                op = Op::FTrunc;
            } else if (name.starts_with("air.fmin.") || name.starts_with("llvm.minnum.")) {
                op = Op::FMin;
                arity = 2u;
            } else if (name.starts_with("air.fmax.") || name.starts_with("llvm.maxnum.")) {
                op = Op::FMax;
                arity = 2u;
            } else if (name.starts_with("air.fabs.") || name.starts_with("llvm.fabs.")) {
                op = Op::FAbs;
            } else if (name.starts_with("air.saturate.")) {
                op = Op::FSat;
            } else {
                if (err) *err = "unsupported AIR intrinsic/call: " + name.str();
                return false;
            }

            std::vector<std::vector<uint32_t>> arg_lanes(arity);
            for (unsigned a = 0; a < arity; ++a) {
                arg_lanes[a] = get_lanes(call->getArgOperand(a), out, err);
                if (arg_lanes[a].empty()) return false;
            }
            std::vector<ValueType> tys;
            flatten_type(call->getType(), tys);
            std::vector<uint32_t> res;
            for (size_t i = 0; i < tys.size(); ++i) {
                Inst ins{};
                ins.id = next_id_++;
                ins.op = op;
                ins.type = tys[i];
                ins.fast_math = true;
                for (unsigned a = 0; a < arity; ++a) {
                    const size_t idx = (arg_lanes[a].size() == 1u) ? 0u : i;
                    ins.operands.push_back(arg_lanes[a][idx]);
                }
                out->insts.push_back(ins);
                res.push_back(ins.id);
            }
            value_lanes_[&llvm_inst] = std::move(res);
            return true;
        }

        if (err) *err = std::string("unsupported LLVM instruction: ") + llvm_inst.getOpcodeName();
        return false;
    }

    struct PhiDef {
        uint32_t id;
        ValueType type;
    };

    const llvm::DataLayout& dl_;
    uint32_t next_id_ = 1u;
    uint32_t next_synthetic_label_ = 100000u;
    std::unordered_map<const llvm::Value*, std::vector<uint32_t>> value_lanes_;
    std::unordered_map<const llvm::Value*, uint32_t> tex_arg_slots_;
    std::unordered_map<const llvm::Value*, uint32_t> samp_arg_slots_;
    std::unordered_map<const llvm::BasicBlock*, uint32_t> block_labels_;
    std::unordered_map<const llvm::PHINode*, std::vector<PhiDef>> phi_defs_;
};

bool lower_llvm_module(const llvm::Module& mod, SnapModule* out_module, std::string* err) {
    const auto stage_map = collect_stage_metadata(mod);
    FunctionLowerer lowerer(mod.getDataLayout());

    for (const llvm::Function& fn : mod) {
        if (fn.isDeclaration()) {
            continue;
        }
        AirEntryMeta meta{};
        if (auto it = stage_map.find(&fn); it != stage_map.end()) {
            meta = it->second;
        }
        SnapFunction sfn{};
        if (!lowerer.lower(fn, meta, &sfn, err)) {
            return false;
        }
        out_module->functions.push_back(std::move(sfn));
    }
    return true;
}

bool parse_llvm_blob(const uint8_t* data,
                     size_t size,
                     const std::string& label,
                     SnapModule* out_module,
                     std::string* out_error) {
    llvm::LLVMContext ctx;
    const llvm::StringRef buf_ref(reinterpret_cast<const char*>(data), size);

    if (is_bitcode_magic(data, size)) {
        auto mem = llvm::MemoryBuffer::getMemBuffer(buf_ref, label, false);
        auto mod_or_err = llvm::parseBitcodeFile(mem->getMemBufferRef(), ctx);
        if (!mod_or_err) {
            if (out_error) *out_error = llvm::toString(mod_or_err.takeError());
            return false;
        }
        return lower_llvm_module(*mod_or_err.get(), out_module, out_error);
    }

    llvm::SMDiagnostic diag;
    auto mod = llvm::parseAssemblyString(buf_ref, diag, ctx);
    if (!mod) {
        if (out_error) {
            std::string msg;
            llvm::raw_string_ostream os(msg);
            diag.print(label.c_str(), os);
            *out_error = msg;
        }
        return false;
    }
    return lower_llvm_module(*mod, out_module, out_error);
}

} // namespace

bool AirFrontend::load_from_memory(const uint8_t* data,
                                   size_t size,
                                   const std::string& label,
                                   SnapModule* out_module,
                                   std::string* out_error) {
    if (!data || size == 0 || !out_module) {
        if (out_error) *out_error = "invalid empty input";
        return false;
    }
    out_module->source_name = label;
    out_module->functions.clear();

    if (is_metallib_magic(data, size)) {
        size_t found = 0;
        for (size_t i = 4; i + 16 <= size; ++i) {
            if (data[i] == 'B' && data[i + 1] == 'C' && data[i + 2] == 0xc0u &&
                data[i + 3] == 0xdeu) {
                std::string local_err;
                if (parse_llvm_blob(data + i, size - i,
                                    label + "@0x" + std::to_string(i),
                                    out_module, &local_err)) {
                    ++found;
                }
            }
        }
        if (found == 0) {
            if (out_error) *out_error = "no valid LLVM bitcode section found inside MTLB container";
            return false;
        }
        return true;
    }

    return parse_llvm_blob(data, size, label, out_module, out_error);
}

bool AirFrontend::load_from_file(const std::string& path,
                                 SnapModule* out_module,
                                 std::string* out_error) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        if (out_error) *out_error = "failed to open file: " + path;
        return false;
    }
    const std::streamsize sz = in.tellg();
    if (sz <= 0) {
        if (out_error) *out_error = "empty file: " + path;
        return false;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(buf.data()), sz)) {
        if (out_error) *out_error = "failed to read file: " + path;
        return false;
    }
    return load_from_memory(buf.data(), buf.size(), path, out_module, out_error);
}

} // namespace snapmetal::compiler
