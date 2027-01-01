target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-ios27.0.0"

declare float @air.fast_fma.f32(float, float, float)
declare float @air.clamp.f32(float, float, float)
declare float @air.dot.v4f32(<4 x float>, <4 x float>)
declare float @air.ldexp.f32(float, i32)
declare float @air.log10.f32(float)
declare float @air.exp10.f32(float)
declare i32 @air.rotate.i32(i32, i32)
declare float @llvm.rint.f32(float)
declare <4 x float> @air.fast_fma.v4f32(<4 x float>, <4 x float>, <4 x float>)

; Calls fma/clamp/dot/ldexp/log10/exp10/rotate/rint with undef/zero/fresh operands so
; lane_or_zero triggers zero_const() -> emit_inst() reallocation of out_fn->insts.
define void @fmad_realloc_kernel(ptr addrspace(1) %out, float %a, float %b, i32 %s) {
entry:
  %f0 = call float @air.fast_fma.f32(float %a, float %b, float undef)
  %f1 = call float @air.fast_fma.f32(float undef, float %b, float undef)
  %fv = call <4 x float> @air.fast_fma.v4f32(<4 x float> undef, <4 x float> undef, <4 x float> undef)
  %f2 = call float @air.clamp.f32(float %f0, float 0.0, float undef)
  %d0 = call float @air.dot.v4f32(<4 x float> %fv, <4 x float> undef)
  %l0 = call float @air.ldexp.f32(float %f1, i32 undef)
  %g0 = call float @air.log10.f32(float %f2)
  %e0 = call float @air.exp10.f32(float %g0)
  %r0 = call float @llvm.rint.f32(float %e0)
  %sum0 = fadd float %d0, %l0
  %sum1 = fadd float %sum0, %r0
  %rot = call i32 @air.rotate.i32(i32 %s, i32 undef)
  %rotf = sitofp i32 %rot to float
  %res = fadd float %sum1, %rotf
  store float %res, ptr addrspace(1) %out, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @fmad_realloc_kernel, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"a"}
!5 = !{i32 2, !"air.arg_type_name", !"float", !"air.arg_name", !"b"}
!6 = !{i32 3, !"air.arg_type_name", !"int", !"air.arg_name", !"s"}
