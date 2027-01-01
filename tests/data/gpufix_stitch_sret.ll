; A stitched graph whose first block returns a struct through sret(<ty>) and whose second block
; takes it byval (MPS NDArray graphs: setupCoordSize* -> read_* / extractValue_*).
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-ios27.0.0"

%struct.Pair = type { i32, i32 }

declare void @graph_sret.MTL_VISIBLE_FN_REF(ptr addrspace(1), i32)

define void @caller_stitched_sret(ptr addrspace(1) %in, ptr addrspace(1) %out) {
entry:
  %x = load i32, ptr addrspace(1) %in, align 4
  call void @graph_sret.MTL_VISIBLE_FN_REF(ptr addrspace(1) %out, i32 %x)
  ret void
}

define void @blk_make_pair(ptr noalias sret(%struct.Pair) align 4 %ret, i32 %x) {
entry:
  %a = add i32 %x, 5
  %b = mul i32 %x, 3
  %pa = getelementptr inbounds %struct.Pair, ptr %ret, i32 0, i32 0
  store i32 %a, ptr %pa, align 4
  %pb = getelementptr inbounds %struct.Pair, ptr %ret, i32 0, i32 1
  store i32 %b, ptr %pb, align 4
  ret void
}

define void @blk_use_pair(ptr addrspace(1) %out, ptr byval(%struct.Pair) align 4 %p) {
entry:
  %pa = getelementptr inbounds %struct.Pair, ptr %p, i32 0, i32 0
  %a = load i32, ptr %pa, align 4
  %pb = getelementptr inbounds %struct.Pair, ptr %p, i32 0, i32 1
  %b = load i32, ptr %pb, align 4
  %a7 = mul i32 %a, 7
  %r = add i32 %a7, %b
  store i32 %r, ptr addrspace(1) %out, align 4
  ret void
}

; Writes to its byval copy, then stores it: the other consumer of the same node must still read the
; original struct.
define void @blk_bump_pair(ptr addrspace(1) %out, ptr byval(%struct.Pair) align 4 %p) {
entry:
  %pa = getelementptr inbounds %struct.Pair, ptr %p, i32 0, i32 0
  %a = load i32, ptr %pa, align 4
  %a2 = add i32 %a, 100
  store i32 %a2, ptr %pa, align 4
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 1
  store i32 %a2, ptr addrspace(1) %o1, align 4
  ret void
}
