target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-ios14.0.0"

; AIR <=2.4 4-argument @air.read_texture_2d (NO sampler ptr, NO offset):
;   (ptr tex, <2 x i32> coord, i32 lod, i32 flags)
; Regression for ZZZ deferred G-buffer big-white-block where all reads sampled (0,0).
declare <4 x half> @air.read_texture_2d.v4f16(ptr addrspace(1), <2 x i32>, i32, i32)

define <4 x half> @air23_read_tex2d_frag(ptr addrspace(1) %tex, <4 x float> %pos) {
entry:
  %fx = extractelement <4 x float> %pos, i32 0
  %fy = extractelement <4 x float> %pos, i32 1
  %ix = fptoui float %fx to i32
  %iy = fptoui float %fy to i32
  %xy0 = insertelement <2 x i32> undef, i32 %ix, i32 0
  %xy = insertelement <2 x i32> %xy0, i32 %iy, i32 1
  %c = call <4 x half> @air.read_texture_2d.v4f16(ptr addrspace(1) %tex, <2 x i32> %xy, i32 0, i32 0)
  ret <4 x half> %c
}

!air.fragment = !{!0}
!0 = !{ptr @air23_read_tex2d_frag, !1, !2}
!1 = !{!3}
!2 = !{!4, !5}
!3 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"half4"}
!4 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read", !"air.arg_type_name", !"texture2d<half, access::read>", !"air.arg_name", !"tex"}
!5 = !{i32 1, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}
