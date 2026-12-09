#include "snapmetal/snap_ir.hpp"

#include <cstdio>
#include <sstream>

namespace snapmetal::compiler {

const char* value_type_name(ValueType t) noexcept {
    switch (t) {
        case ValueType::Void: return "void";
        case ValueType::F16: return "f16";
        case ValueType::F32: return "f32";
        case ValueType::I16: return "i16";
        case ValueType::I32: return "i32";
        case ValueType::U16: return "u16";
        case ValueType::U32: return "u32";
        case ValueType::Ptr64: return "ptr64";
    }
    return "?";
}

const char* shader_stage_name(ShaderStage s) noexcept {
    switch (s) {
        case ShaderStage::Compute: return "compute";
        case ShaderStage::Vertex: return "vertex";
        case ShaderStage::Fragment: return "fragment";
        case ShaderStage::Tile: return "tile";
        case ShaderStage::Mesh: return "mesh";
        case ShaderStage::Object: return "object";
        case ShaderStage::Intersection: return "intersection";
    }
    return "?";
}

const char* op_name(Op op) noexcept {
    switch (op) {
        case Op::ConstF16: return "const.f16";
        case Op::ConstF32: return "const.f32";
        case Op::ConstU32: return "const.u32";
        case Op::Param: return "param";
        case Op::StageInput: return "stage_in";
        case Op::StageOutput: return "stage_out";
        case Op::SysValue: return "sysval";
        case Op::Mov: return "mov";
        case Op::FAdd: return "fadd";
        case Op::FSub: return "fsub";
        case Op::FMul: return "fmul";
        case Op::FDiv: return "fdiv";
        case Op::FMad: return "fmad";
        case Op::FMin: return "fmin";
        case Op::FMax: return "fmax";
        case Op::FNeg: return "fneg";
        case Op::FAbs: return "fabs";
        case Op::FRcp: return "frcp";
        case Op::FRsq: return "frsq";
        case Op::FExp2: return "fexp2";
        case Op::FLog2: return "flog2";
        case Op::FSqrt: return "fsqrt";
        case Op::FSin: return "fsin";
        case Op::FCos: return "fcos";
        case Op::FFloor: return "ffloor";
        case Op::FCeil: return "fceil";
        case Op::FTrunc: return "ftrunc";
        case Op::FSat: return "fsat";
        case Op::FCmp: return "fcmp";
        case Op::IAdd: return "iadd";
        case Op::ISub: return "isub";
        case Op::IMul: return "imul";
        case Op::UDiv: return "udiv";
        case Op::SDiv: return "sdiv";
        case Op::URem: return "urem";
        case Op::SRem: return "srem";
        case Op::BitAnd: return "and";
        case Op::BitOr: return "or";
        case Op::BitXor: return "xor";
        case Op::Shl: return "shl";
        case Op::Shr: return "shr";
        case Op::AShr: return "ashr";
        case Op::ICmp: return "icmp";
        case Op::Select: return "select";
        case Op::FPExt: return "fpext";
        case Op::FPTrunc: return "fptrunc";
        case Op::SExt: return "sext";
        case Op::ZExt: return "zext";
        case Op::ITrunc: return "itrunc";
        case Op::SIToFP: return "sitofp";
        case Op::UIToFP: return "uitofp";
        case Op::FPToSI: return "fptosi";
        case Op::FPToUI: return "fptoui";
        case Op::PtrAddImm: return "ptr.add_imm";
        case Op::PtrAdd: return "ptr.add";
        case Op::LoadGlobal: return "ldg";
        case Op::StoreGlobal: return "stg";
        case Op::LoadLocal: return "ldl";
        case Op::StoreLocal: return "stl";
        case Op::Barrier: return "barrier";
        case Op::TexSample2D: return "sam2d";
        case Op::TexSample2DLod: return "saml2d";
        case Op::TexSample3D: return "sam3d";
        case Op::TexSample3DLod: return "saml3d";
        case Op::TexFetch2D: return "isam2d";
        case Op::TexSize2D: return "getsize2d";
        case Op::TexInfo2D: return "getinfo2d";
        case Op::DerivX: return "dfdx";
        case Op::DerivY: return "dfdy";
        case Op::ColorFetch: return "color_fetch";
        case Op::ColorStore: return "color_store";
        case Op::ImageLoad2D: return "ldib2d";
        case Op::ImageStore2D: return "stib2d";
        case Op::ImageblockRead: return "ib_read";
        case Op::ImageblockWrite: return "ib_write";
        case Op::AtomicGlobal: return "atomic_g";
        case Op::AtomicLocal: return "atomic_l";
        case Op::AtomicImage: return "atomic_b";
        case Op::MemFence: return "mem_fence";
        case Op::QuadOp: return "quad_op";
        case Op::SimdOp: return "simd_op";
        case Op::TexGather: return "gather4";
        case Op::TexSampleEx: return "sam_ex";
        case Op::TexFetchEx: return "isam_ex";
        case Op::TexQueryEx: return "tex_query_ex";
        case Op::ImageLoadEx: return "ldib_ex";
        case Op::ImageStoreEx: return "stib_ex";
        case Op::InterpVarying: return "interp_varying";
        case Op::BitOp: return "bit_op";
        case Op::FRndne: return "frndne";
        case Op::RayIntersect: return "ray_intersect";
        case Op::RogLock: return "rog_lock";
        case Op::RogUnlock: return "rog_unlock";
        case Op::Discard: return "discard";
        case Op::Label: return "label";
        case Op::Branch: return "br";
        case Op::CondBranch: return "cbr";
        case Op::Return: return "ret";
    }
    return "?";
}

bool is_half_type(ValueType t) noexcept {
    return t == ValueType::F16 || t == ValueType::I16 || t == ValueType::U16;
}

bool is_float_type(ValueType t) noexcept {
    return t == ValueType::F16 || t == ValueType::F32;
}

std::string SnapFunction::dump() const {
    std::ostringstream os;
    os << "func " << shader_stage_name(stage) << " @" << name << "(";
    for (size_t i = 0; i < bindings.size(); ++i) {
        if (i > 0) os << ", ";
        os << bindings[i].name << ":" << value_type_name(bindings[i].type);
    }
    os << ") {\n";
    for (const auto& inst : insts) {
        if (inst.dead) continue;
        os << "  ";
        if (inst.type != ValueType::Void) {
            os << "%" << inst.id << ":" << value_type_name(inst.type) << " = ";
        }
        os << op_name(inst.op);
        for (size_t k = 0; k < inst.operands.size(); ++k) {
            os << (k == 0 ? " " : ", ") << "%" << inst.operands[k];
        }
        if (inst.op == Op::ConstF16 || inst.op == Op::ConstF32 || inst.op == Op::ConstU32) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), " 0x%llx",
                          static_cast<unsigned long long>(inst.imm_bits));
            os << buf;
        } else if (inst.op == Op::Param) {
            os << " arg(" << inst.param_index << ")";
        } else if (inst.op == Op::PtrAddImm || inst.op == Op::LoadGlobal ||
                   inst.op == Op::StoreGlobal) {
            os << " off(" << inst.offset_bytes << ")";
        }
        if (inst.fast_math) {
            os << " [fast]";
        }
        os << "\n";
    }
    os << "}\n";
    return os.str();
}

} // namespace snapmetal::compiler
