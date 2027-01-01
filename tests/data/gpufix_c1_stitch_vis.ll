target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-ios27.0.0"

declare float @vis_sqrt_floor_fmin.MTL_VISIBLE_FN_REF(float, float)

define void @caller_unlinked_vis(ptr addrspace(1) %out, float %a, float %b) {
entry:
  %r = call float @vis_sqrt_floor_fmin.MTL_VISIBLE_FN_REF(float %a, float %b)
  store float %r, ptr addrspace(1) %out, align 4
  ret void
}

declare void @postfix_void.MTL_VISIBLE_FN_REF(ptr addrspace(1), float)

define void @caller_stitched_void(ptr addrspace(1) %out, float %x) {
entry:
  call void @postfix_void.MTL_VISIBLE_FN_REF(ptr addrspace(1) %out, float %x)
  ret void
}

define void @blk_write_first(ptr addrspace(1) %out, float %x) {
entry:
  %p0 = getelementptr float, ptr addrspace(1) %out, i32 0
  %v0 = fadd float %x, 11.0
  store float %v0, ptr addrspace(1) %p0, align 4
  ret void
}

define void @blk_write_second(ptr addrspace(1) %out, float %x) {
entry:
  %p1 = getelementptr float, ptr addrspace(1) %out, i32 1
  %v1 = fadd float %x, 22.0
  store float %v1, ptr addrspace(1) %p1, align 4
  ret void
}

define void @blk_write_third(ptr addrspace(1) %out, float %x) {
entry:
  %p2 = getelementptr float, ptr addrspace(1) %out, i32 2
  %v2 = fadd float %x, 33.0
  store float %v2, ptr addrspace(1) %p2, align 4
  ret void
}

!air.kernel = !{!0, !1}
!0 = !{ptr @caller_unlinked_vis, !2, !3}
!1 = !{ptr @caller_stitched_void, !4, !5}
!2 = !{}
!3 = !{!6, !7, !8}
!4 = !{}
!5 = !{!6, !9}
!6 = !{i32 0, !"air.buffer", !"air.buffer_size", i32 16, !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!7 = !{i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"a"}
!8 = !{i32 2, !"air.arg_type_name", !"float", !"air.arg_name", !"b"}
!9 = !{i32 1, !"air.arg_type_name", !"float", !"air.arg_name", !"x"}
