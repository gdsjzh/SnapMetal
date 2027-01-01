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
