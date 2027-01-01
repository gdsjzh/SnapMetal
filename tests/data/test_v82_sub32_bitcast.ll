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
