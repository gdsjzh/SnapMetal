target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-ios27.0.0"

%struct.rt_hit = type { i32, float, i32, i32, ptr addrspace(1), i32, i32, float, float, i1 }

declare %struct.rt_hit @air.intersect.instancing.triangle_data.accept_any_intersection(
    <3 x float>, <3 x float>, float, float, ptr addrspace(1), i32, i32)

define void @rt_any_hit_flags(ptr addrspace(1) %out, ptr addrspace(1) %as, i32 %mask, i32 %flags) {
entry:
  %h = call %struct.rt_hit @air.intersect.instancing.triangle_data.accept_any_intersection(
      <3 x float> zeroinitializer,
      <3 x float> <float 0.0, float 0.0, float 1.0>,
      float 0.0,
      float 100.0,
      ptr addrspace(1) %as,
      i32 %mask,
      i32 %flags)
  %t = extractvalue %struct.rt_hit %h, 0
  store i32 %t, ptr addrspace(1) %out, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{ptr @rt_any_hit_flags, !1, !2}
!1 = !{}
!2 = !{!3, !4, !5, !6}
!3 = !{i32 0, !"air.buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"int", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.buffer", !"air.buffer_size", i32 128, !"air.location_index", i32 1, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_name", !"void", !"air.arg_name", !"as"}
!5 = !{i32 2, !"air.arg_type_name", !"uint", !"air.arg_name", !"mask"}
!6 = !{i32 3, !"air.arg_type_name", !"uint", !"air.arg_name", !"flags"}
