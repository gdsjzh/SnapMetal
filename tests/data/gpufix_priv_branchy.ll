; A [256 x i32] private array indexed at run time behind a chain of 300 conditional blocks that
; add no constants, so the array's value number falls among the block numbers the branches name.
; The reader once took a branch target for a use of the array and kept it out of private memory.
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f16:16:16-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64-apple-ios27.0.0"

define void @priv_branchy(ptr addrspace(1) %in, ptr addrspace(1) %out) {
entry:
  %arr = alloca [256 x i32], align 4
  %seed = load i32, ptr addrspace(1) %in, align 4
  br label %fill
fill:
  %i = phi i32 [ 0, %entry ], [ %i1, %fill ]
  %v = mul i32 %i, %seed
  %p = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %i
  store i32 %v, ptr %p, align 4
  %i1 = add i32 %i, 1
  %done = icmp eq i32 %i1, 256
  br i1 %done, label %b0, label %fill
b0:
  %s0 = add i32 %seed, %seed
  %x0 = and i32 %s0, 255
  %q0 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x0
  %w0 = load i32, ptr %q0, align 4
  store i32 %w0, ptr addrspace(1) %out, align 4
  %o0 = getelementptr inbounds i32, ptr addrspace(1) %out, i32 1
  %c0 = icmp ult i32 %w0, 4096
  br i1 %c0, label %b1, label %b1
b1:
  %s1 = add i32 %w0, %seed
  %x1 = and i32 %s1, 255
  %q1 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x1
  %w1 = load i32, ptr %q1, align 4
  store i32 %w1, ptr addrspace(1) %o0, align 4
  %o1 = getelementptr inbounds i32, ptr addrspace(1) %o0, i32 1
  %c1 = icmp ult i32 %w1, 4096
  br i1 %c1, label %b2, label %b2
b2:
  %s2 = add i32 %w1, %seed
  %x2 = and i32 %s2, 255
  %q2 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x2
  %w2 = load i32, ptr %q2, align 4
  store i32 %w2, ptr addrspace(1) %o1, align 4
  %o2 = getelementptr inbounds i32, ptr addrspace(1) %o1, i32 1
  %c2 = icmp ult i32 %w2, 4096
  br i1 %c2, label %b3, label %b3
b3:
  %s3 = add i32 %w2, %seed
  %x3 = and i32 %s3, 255
  %q3 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x3
  %w3 = load i32, ptr %q3, align 4
  store i32 %w3, ptr addrspace(1) %o2, align 4
  %o3 = getelementptr inbounds i32, ptr addrspace(1) %o2, i32 1
  %c3 = icmp ult i32 %w3, 4096
  br i1 %c3, label %b4, label %b4
b4:
  %s4 = add i32 %w3, %seed
  %x4 = and i32 %s4, 255
  %q4 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x4
  %w4 = load i32, ptr %q4, align 4
  store i32 %w4, ptr addrspace(1) %o3, align 4
  %o4 = getelementptr inbounds i32, ptr addrspace(1) %o3, i32 1
  %c4 = icmp ult i32 %w4, 4096
  br i1 %c4, label %b5, label %b5
b5:
  %s5 = add i32 %w4, %seed
  %x5 = and i32 %s5, 255
  %q5 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x5
  %w5 = load i32, ptr %q5, align 4
  store i32 %w5, ptr addrspace(1) %o4, align 4
  %o5 = getelementptr inbounds i32, ptr addrspace(1) %o4, i32 1
  %c5 = icmp ult i32 %w5, 4096
  br i1 %c5, label %b6, label %b6
b6:
  %s6 = add i32 %w5, %seed
  %x6 = and i32 %s6, 255
  %q6 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x6
  %w6 = load i32, ptr %q6, align 4
  store i32 %w6, ptr addrspace(1) %o5, align 4
  %o6 = getelementptr inbounds i32, ptr addrspace(1) %o5, i32 1
  %c6 = icmp ult i32 %w6, 4096
  br i1 %c6, label %b7, label %b7
b7:
  %s7 = add i32 %w6, %seed
  %x7 = and i32 %s7, 255
  %q7 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x7
  %w7 = load i32, ptr %q7, align 4
  store i32 %w7, ptr addrspace(1) %o6, align 4
  %o7 = getelementptr inbounds i32, ptr addrspace(1) %o6, i32 1
  %c7 = icmp ult i32 %w7, 4096
  br i1 %c7, label %b8, label %b8
b8:
  %s8 = add i32 %w7, %seed
  %x8 = and i32 %s8, 255
  %q8 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x8
  %w8 = load i32, ptr %q8, align 4
  store i32 %w8, ptr addrspace(1) %o7, align 4
  %o8 = getelementptr inbounds i32, ptr addrspace(1) %o7, i32 1
  %c8 = icmp ult i32 %w8, 4096
  br i1 %c8, label %b9, label %b9
b9:
  %s9 = add i32 %w8, %seed
  %x9 = and i32 %s9, 255
  %q9 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x9
  %w9 = load i32, ptr %q9, align 4
  store i32 %w9, ptr addrspace(1) %o8, align 4
  %o9 = getelementptr inbounds i32, ptr addrspace(1) %o8, i32 1
  %c9 = icmp ult i32 %w9, 4096
  br i1 %c9, label %b10, label %b10
b10:
  %s10 = add i32 %w9, %seed
  %x10 = and i32 %s10, 255
  %q10 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x10
  %w10 = load i32, ptr %q10, align 4
  store i32 %w10, ptr addrspace(1) %o9, align 4
  %o10 = getelementptr inbounds i32, ptr addrspace(1) %o9, i32 1
  %c10 = icmp ult i32 %w10, 4096
  br i1 %c10, label %b11, label %b11
b11:
  %s11 = add i32 %w10, %seed
  %x11 = and i32 %s11, 255
  %q11 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x11
  %w11 = load i32, ptr %q11, align 4
  store i32 %w11, ptr addrspace(1) %o10, align 4
  %o11 = getelementptr inbounds i32, ptr addrspace(1) %o10, i32 1
  %c11 = icmp ult i32 %w11, 4096
  br i1 %c11, label %b12, label %b12
b12:
  %s12 = add i32 %w11, %seed
  %x12 = and i32 %s12, 255
  %q12 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x12
  %w12 = load i32, ptr %q12, align 4
  store i32 %w12, ptr addrspace(1) %o11, align 4
  %o12 = getelementptr inbounds i32, ptr addrspace(1) %o11, i32 1
  %c12 = icmp ult i32 %w12, 4096
  br i1 %c12, label %b13, label %b13
b13:
  %s13 = add i32 %w12, %seed
  %x13 = and i32 %s13, 255
  %q13 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x13
  %w13 = load i32, ptr %q13, align 4
  store i32 %w13, ptr addrspace(1) %o12, align 4
  %o13 = getelementptr inbounds i32, ptr addrspace(1) %o12, i32 1
  %c13 = icmp ult i32 %w13, 4096
  br i1 %c13, label %b14, label %b14
b14:
  %s14 = add i32 %w13, %seed
  %x14 = and i32 %s14, 255
  %q14 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x14
  %w14 = load i32, ptr %q14, align 4
  store i32 %w14, ptr addrspace(1) %o13, align 4
  %o14 = getelementptr inbounds i32, ptr addrspace(1) %o13, i32 1
  %c14 = icmp ult i32 %w14, 4096
  br i1 %c14, label %b15, label %b15
b15:
  %s15 = add i32 %w14, %seed
  %x15 = and i32 %s15, 255
  %q15 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x15
  %w15 = load i32, ptr %q15, align 4
  store i32 %w15, ptr addrspace(1) %o14, align 4
  %o15 = getelementptr inbounds i32, ptr addrspace(1) %o14, i32 1
  %c15 = icmp ult i32 %w15, 4096
  br i1 %c15, label %b16, label %b16
b16:
  %s16 = add i32 %w15, %seed
  %x16 = and i32 %s16, 255
  %q16 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x16
  %w16 = load i32, ptr %q16, align 4
  store i32 %w16, ptr addrspace(1) %o15, align 4
  %o16 = getelementptr inbounds i32, ptr addrspace(1) %o15, i32 1
  %c16 = icmp ult i32 %w16, 4096
  br i1 %c16, label %b17, label %b17
b17:
  %s17 = add i32 %w16, %seed
  %x17 = and i32 %s17, 255
  %q17 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x17
  %w17 = load i32, ptr %q17, align 4
  store i32 %w17, ptr addrspace(1) %o16, align 4
  %o17 = getelementptr inbounds i32, ptr addrspace(1) %o16, i32 1
  %c17 = icmp ult i32 %w17, 4096
  br i1 %c17, label %b18, label %b18
b18:
  %s18 = add i32 %w17, %seed
  %x18 = and i32 %s18, 255
  %q18 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x18
  %w18 = load i32, ptr %q18, align 4
  store i32 %w18, ptr addrspace(1) %o17, align 4
  %o18 = getelementptr inbounds i32, ptr addrspace(1) %o17, i32 1
  %c18 = icmp ult i32 %w18, 4096
  br i1 %c18, label %b19, label %b19
b19:
  %s19 = add i32 %w18, %seed
  %x19 = and i32 %s19, 255
  %q19 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x19
  %w19 = load i32, ptr %q19, align 4
  store i32 %w19, ptr addrspace(1) %o18, align 4
  %o19 = getelementptr inbounds i32, ptr addrspace(1) %o18, i32 1
  %c19 = icmp ult i32 %w19, 4096
  br i1 %c19, label %b20, label %b20
b20:
  %s20 = add i32 %w19, %seed
  %x20 = and i32 %s20, 255
  %q20 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x20
  %w20 = load i32, ptr %q20, align 4
  store i32 %w20, ptr addrspace(1) %o19, align 4
  %o20 = getelementptr inbounds i32, ptr addrspace(1) %o19, i32 1
  %c20 = icmp ult i32 %w20, 4096
  br i1 %c20, label %b21, label %b21
b21:
  %s21 = add i32 %w20, %seed
  %x21 = and i32 %s21, 255
  %q21 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x21
  %w21 = load i32, ptr %q21, align 4
  store i32 %w21, ptr addrspace(1) %o20, align 4
  %o21 = getelementptr inbounds i32, ptr addrspace(1) %o20, i32 1
  %c21 = icmp ult i32 %w21, 4096
  br i1 %c21, label %b22, label %b22
b22:
  %s22 = add i32 %w21, %seed
  %x22 = and i32 %s22, 255
  %q22 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x22
  %w22 = load i32, ptr %q22, align 4
  store i32 %w22, ptr addrspace(1) %o21, align 4
  %o22 = getelementptr inbounds i32, ptr addrspace(1) %o21, i32 1
  %c22 = icmp ult i32 %w22, 4096
  br i1 %c22, label %b23, label %b23
b23:
  %s23 = add i32 %w22, %seed
  %x23 = and i32 %s23, 255
  %q23 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x23
  %w23 = load i32, ptr %q23, align 4
  store i32 %w23, ptr addrspace(1) %o22, align 4
  %o23 = getelementptr inbounds i32, ptr addrspace(1) %o22, i32 1
  %c23 = icmp ult i32 %w23, 4096
  br i1 %c23, label %b24, label %b24
b24:
  %s24 = add i32 %w23, %seed
  %x24 = and i32 %s24, 255
  %q24 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x24
  %w24 = load i32, ptr %q24, align 4
  store i32 %w24, ptr addrspace(1) %o23, align 4
  %o24 = getelementptr inbounds i32, ptr addrspace(1) %o23, i32 1
  %c24 = icmp ult i32 %w24, 4096
  br i1 %c24, label %b25, label %b25
b25:
  %s25 = add i32 %w24, %seed
  %x25 = and i32 %s25, 255
  %q25 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x25
  %w25 = load i32, ptr %q25, align 4
  store i32 %w25, ptr addrspace(1) %o24, align 4
  %o25 = getelementptr inbounds i32, ptr addrspace(1) %o24, i32 1
  %c25 = icmp ult i32 %w25, 4096
  br i1 %c25, label %b26, label %b26
b26:
  %s26 = add i32 %w25, %seed
  %x26 = and i32 %s26, 255
  %q26 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x26
  %w26 = load i32, ptr %q26, align 4
  store i32 %w26, ptr addrspace(1) %o25, align 4
  %o26 = getelementptr inbounds i32, ptr addrspace(1) %o25, i32 1
  %c26 = icmp ult i32 %w26, 4096
  br i1 %c26, label %b27, label %b27
b27:
  %s27 = add i32 %w26, %seed
  %x27 = and i32 %s27, 255
  %q27 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x27
  %w27 = load i32, ptr %q27, align 4
  store i32 %w27, ptr addrspace(1) %o26, align 4
  %o27 = getelementptr inbounds i32, ptr addrspace(1) %o26, i32 1
  %c27 = icmp ult i32 %w27, 4096
  br i1 %c27, label %b28, label %b28
b28:
  %s28 = add i32 %w27, %seed
  %x28 = and i32 %s28, 255
  %q28 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x28
  %w28 = load i32, ptr %q28, align 4
  store i32 %w28, ptr addrspace(1) %o27, align 4
  %o28 = getelementptr inbounds i32, ptr addrspace(1) %o27, i32 1
  %c28 = icmp ult i32 %w28, 4096
  br i1 %c28, label %b29, label %b29
b29:
  %s29 = add i32 %w28, %seed
  %x29 = and i32 %s29, 255
  %q29 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x29
  %w29 = load i32, ptr %q29, align 4
  store i32 %w29, ptr addrspace(1) %o28, align 4
  %o29 = getelementptr inbounds i32, ptr addrspace(1) %o28, i32 1
  %c29 = icmp ult i32 %w29, 4096
  br i1 %c29, label %b30, label %b30
b30:
  %s30 = add i32 %w29, %seed
  %x30 = and i32 %s30, 255
  %q30 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x30
  %w30 = load i32, ptr %q30, align 4
  store i32 %w30, ptr addrspace(1) %o29, align 4
  %o30 = getelementptr inbounds i32, ptr addrspace(1) %o29, i32 1
  %c30 = icmp ult i32 %w30, 4096
  br i1 %c30, label %b31, label %b31
b31:
  %s31 = add i32 %w30, %seed
  %x31 = and i32 %s31, 255
  %q31 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x31
  %w31 = load i32, ptr %q31, align 4
  store i32 %w31, ptr addrspace(1) %o30, align 4
  %o31 = getelementptr inbounds i32, ptr addrspace(1) %o30, i32 1
  %c31 = icmp ult i32 %w31, 4096
  br i1 %c31, label %b32, label %b32
b32:
  %s32 = add i32 %w31, %seed
  %x32 = and i32 %s32, 255
  %q32 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x32
  %w32 = load i32, ptr %q32, align 4
  store i32 %w32, ptr addrspace(1) %o31, align 4
  %o32 = getelementptr inbounds i32, ptr addrspace(1) %o31, i32 1
  %c32 = icmp ult i32 %w32, 4096
  br i1 %c32, label %b33, label %b33
b33:
  %s33 = add i32 %w32, %seed
  %x33 = and i32 %s33, 255
  %q33 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x33
  %w33 = load i32, ptr %q33, align 4
  store i32 %w33, ptr addrspace(1) %o32, align 4
  %o33 = getelementptr inbounds i32, ptr addrspace(1) %o32, i32 1
  %c33 = icmp ult i32 %w33, 4096
  br i1 %c33, label %b34, label %b34
b34:
  %s34 = add i32 %w33, %seed
  %x34 = and i32 %s34, 255
  %q34 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x34
  %w34 = load i32, ptr %q34, align 4
  store i32 %w34, ptr addrspace(1) %o33, align 4
  %o34 = getelementptr inbounds i32, ptr addrspace(1) %o33, i32 1
  %c34 = icmp ult i32 %w34, 4096
  br i1 %c34, label %b35, label %b35
b35:
  %s35 = add i32 %w34, %seed
  %x35 = and i32 %s35, 255
  %q35 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x35
  %w35 = load i32, ptr %q35, align 4
  store i32 %w35, ptr addrspace(1) %o34, align 4
  %o35 = getelementptr inbounds i32, ptr addrspace(1) %o34, i32 1
  %c35 = icmp ult i32 %w35, 4096
  br i1 %c35, label %b36, label %b36
b36:
  %s36 = add i32 %w35, %seed
  %x36 = and i32 %s36, 255
  %q36 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x36
  %w36 = load i32, ptr %q36, align 4
  store i32 %w36, ptr addrspace(1) %o35, align 4
  %o36 = getelementptr inbounds i32, ptr addrspace(1) %o35, i32 1
  %c36 = icmp ult i32 %w36, 4096
  br i1 %c36, label %b37, label %b37
b37:
  %s37 = add i32 %w36, %seed
  %x37 = and i32 %s37, 255
  %q37 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x37
  %w37 = load i32, ptr %q37, align 4
  store i32 %w37, ptr addrspace(1) %o36, align 4
  %o37 = getelementptr inbounds i32, ptr addrspace(1) %o36, i32 1
  %c37 = icmp ult i32 %w37, 4096
  br i1 %c37, label %b38, label %b38
b38:
  %s38 = add i32 %w37, %seed
  %x38 = and i32 %s38, 255
  %q38 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x38
  %w38 = load i32, ptr %q38, align 4
  store i32 %w38, ptr addrspace(1) %o37, align 4
  %o38 = getelementptr inbounds i32, ptr addrspace(1) %o37, i32 1
  %c38 = icmp ult i32 %w38, 4096
  br i1 %c38, label %b39, label %b39
b39:
  %s39 = add i32 %w38, %seed
  %x39 = and i32 %s39, 255
  %q39 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x39
  %w39 = load i32, ptr %q39, align 4
  store i32 %w39, ptr addrspace(1) %o38, align 4
  %o39 = getelementptr inbounds i32, ptr addrspace(1) %o38, i32 1
  %c39 = icmp ult i32 %w39, 4096
  br i1 %c39, label %b40, label %b40
b40:
  %s40 = add i32 %w39, %seed
  %x40 = and i32 %s40, 255
  %q40 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x40
  %w40 = load i32, ptr %q40, align 4
  store i32 %w40, ptr addrspace(1) %o39, align 4
  %o40 = getelementptr inbounds i32, ptr addrspace(1) %o39, i32 1
  %c40 = icmp ult i32 %w40, 4096
  br i1 %c40, label %b41, label %b41
b41:
  %s41 = add i32 %w40, %seed
  %x41 = and i32 %s41, 255
  %q41 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x41
  %w41 = load i32, ptr %q41, align 4
  store i32 %w41, ptr addrspace(1) %o40, align 4
  %o41 = getelementptr inbounds i32, ptr addrspace(1) %o40, i32 1
  %c41 = icmp ult i32 %w41, 4096
  br i1 %c41, label %b42, label %b42
b42:
  %s42 = add i32 %w41, %seed
  %x42 = and i32 %s42, 255
  %q42 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x42
  %w42 = load i32, ptr %q42, align 4
  store i32 %w42, ptr addrspace(1) %o41, align 4
  %o42 = getelementptr inbounds i32, ptr addrspace(1) %o41, i32 1
  %c42 = icmp ult i32 %w42, 4096
  br i1 %c42, label %b43, label %b43
b43:
  %s43 = add i32 %w42, %seed
  %x43 = and i32 %s43, 255
  %q43 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x43
  %w43 = load i32, ptr %q43, align 4
  store i32 %w43, ptr addrspace(1) %o42, align 4
  %o43 = getelementptr inbounds i32, ptr addrspace(1) %o42, i32 1
  %c43 = icmp ult i32 %w43, 4096
  br i1 %c43, label %b44, label %b44
b44:
  %s44 = add i32 %w43, %seed
  %x44 = and i32 %s44, 255
  %q44 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x44
  %w44 = load i32, ptr %q44, align 4
  store i32 %w44, ptr addrspace(1) %o43, align 4
  %o44 = getelementptr inbounds i32, ptr addrspace(1) %o43, i32 1
  %c44 = icmp ult i32 %w44, 4096
  br i1 %c44, label %b45, label %b45
b45:
  %s45 = add i32 %w44, %seed
  %x45 = and i32 %s45, 255
  %q45 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x45
  %w45 = load i32, ptr %q45, align 4
  store i32 %w45, ptr addrspace(1) %o44, align 4
  %o45 = getelementptr inbounds i32, ptr addrspace(1) %o44, i32 1
  %c45 = icmp ult i32 %w45, 4096
  br i1 %c45, label %b46, label %b46
b46:
  %s46 = add i32 %w45, %seed
  %x46 = and i32 %s46, 255
  %q46 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x46
  %w46 = load i32, ptr %q46, align 4
  store i32 %w46, ptr addrspace(1) %o45, align 4
  %o46 = getelementptr inbounds i32, ptr addrspace(1) %o45, i32 1
  %c46 = icmp ult i32 %w46, 4096
  br i1 %c46, label %b47, label %b47
b47:
  %s47 = add i32 %w46, %seed
  %x47 = and i32 %s47, 255
  %q47 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x47
  %w47 = load i32, ptr %q47, align 4
  store i32 %w47, ptr addrspace(1) %o46, align 4
  %o47 = getelementptr inbounds i32, ptr addrspace(1) %o46, i32 1
  %c47 = icmp ult i32 %w47, 4096
  br i1 %c47, label %b48, label %b48
b48:
  %s48 = add i32 %w47, %seed
  %x48 = and i32 %s48, 255
  %q48 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x48
  %w48 = load i32, ptr %q48, align 4
  store i32 %w48, ptr addrspace(1) %o47, align 4
  %o48 = getelementptr inbounds i32, ptr addrspace(1) %o47, i32 1
  %c48 = icmp ult i32 %w48, 4096
  br i1 %c48, label %b49, label %b49
b49:
  %s49 = add i32 %w48, %seed
  %x49 = and i32 %s49, 255
  %q49 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x49
  %w49 = load i32, ptr %q49, align 4
  store i32 %w49, ptr addrspace(1) %o48, align 4
  %o49 = getelementptr inbounds i32, ptr addrspace(1) %o48, i32 1
  %c49 = icmp ult i32 %w49, 4096
  br i1 %c49, label %b50, label %b50
b50:
  %s50 = add i32 %w49, %seed
  %x50 = and i32 %s50, 255
  %q50 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x50
  %w50 = load i32, ptr %q50, align 4
  store i32 %w50, ptr addrspace(1) %o49, align 4
  %o50 = getelementptr inbounds i32, ptr addrspace(1) %o49, i32 1
  %c50 = icmp ult i32 %w50, 4096
  br i1 %c50, label %b51, label %b51
b51:
  %s51 = add i32 %w50, %seed
  %x51 = and i32 %s51, 255
  %q51 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x51
  %w51 = load i32, ptr %q51, align 4
  store i32 %w51, ptr addrspace(1) %o50, align 4
  %o51 = getelementptr inbounds i32, ptr addrspace(1) %o50, i32 1
  %c51 = icmp ult i32 %w51, 4096
  br i1 %c51, label %b52, label %b52
b52:
  %s52 = add i32 %w51, %seed
  %x52 = and i32 %s52, 255
  %q52 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x52
  %w52 = load i32, ptr %q52, align 4
  store i32 %w52, ptr addrspace(1) %o51, align 4
  %o52 = getelementptr inbounds i32, ptr addrspace(1) %o51, i32 1
  %c52 = icmp ult i32 %w52, 4096
  br i1 %c52, label %b53, label %b53
b53:
  %s53 = add i32 %w52, %seed
  %x53 = and i32 %s53, 255
  %q53 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x53
  %w53 = load i32, ptr %q53, align 4
  store i32 %w53, ptr addrspace(1) %o52, align 4
  %o53 = getelementptr inbounds i32, ptr addrspace(1) %o52, i32 1
  %c53 = icmp ult i32 %w53, 4096
  br i1 %c53, label %b54, label %b54
b54:
  %s54 = add i32 %w53, %seed
  %x54 = and i32 %s54, 255
  %q54 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x54
  %w54 = load i32, ptr %q54, align 4
  store i32 %w54, ptr addrspace(1) %o53, align 4
  %o54 = getelementptr inbounds i32, ptr addrspace(1) %o53, i32 1
  %c54 = icmp ult i32 %w54, 4096
  br i1 %c54, label %b55, label %b55
b55:
  %s55 = add i32 %w54, %seed
  %x55 = and i32 %s55, 255
  %q55 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x55
  %w55 = load i32, ptr %q55, align 4
  store i32 %w55, ptr addrspace(1) %o54, align 4
  %o55 = getelementptr inbounds i32, ptr addrspace(1) %o54, i32 1
  %c55 = icmp ult i32 %w55, 4096
  br i1 %c55, label %b56, label %b56
b56:
  %s56 = add i32 %w55, %seed
  %x56 = and i32 %s56, 255
  %q56 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x56
  %w56 = load i32, ptr %q56, align 4
  store i32 %w56, ptr addrspace(1) %o55, align 4
  %o56 = getelementptr inbounds i32, ptr addrspace(1) %o55, i32 1
  %c56 = icmp ult i32 %w56, 4096
  br i1 %c56, label %b57, label %b57
b57:
  %s57 = add i32 %w56, %seed
  %x57 = and i32 %s57, 255
  %q57 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x57
  %w57 = load i32, ptr %q57, align 4
  store i32 %w57, ptr addrspace(1) %o56, align 4
  %o57 = getelementptr inbounds i32, ptr addrspace(1) %o56, i32 1
  %c57 = icmp ult i32 %w57, 4096
  br i1 %c57, label %b58, label %b58
b58:
  %s58 = add i32 %w57, %seed
  %x58 = and i32 %s58, 255
  %q58 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x58
  %w58 = load i32, ptr %q58, align 4
  store i32 %w58, ptr addrspace(1) %o57, align 4
  %o58 = getelementptr inbounds i32, ptr addrspace(1) %o57, i32 1
  %c58 = icmp ult i32 %w58, 4096
  br i1 %c58, label %b59, label %b59
b59:
  %s59 = add i32 %w58, %seed
  %x59 = and i32 %s59, 255
  %q59 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x59
  %w59 = load i32, ptr %q59, align 4
  store i32 %w59, ptr addrspace(1) %o58, align 4
  %o59 = getelementptr inbounds i32, ptr addrspace(1) %o58, i32 1
  %c59 = icmp ult i32 %w59, 4096
  br i1 %c59, label %b60, label %b60
b60:
  %s60 = add i32 %w59, %seed
  %x60 = and i32 %s60, 255
  %q60 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x60
  %w60 = load i32, ptr %q60, align 4
  store i32 %w60, ptr addrspace(1) %o59, align 4
  %o60 = getelementptr inbounds i32, ptr addrspace(1) %o59, i32 1
  %c60 = icmp ult i32 %w60, 4096
  br i1 %c60, label %b61, label %b61
b61:
  %s61 = add i32 %w60, %seed
  %x61 = and i32 %s61, 255
  %q61 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x61
  %w61 = load i32, ptr %q61, align 4
  store i32 %w61, ptr addrspace(1) %o60, align 4
  %o61 = getelementptr inbounds i32, ptr addrspace(1) %o60, i32 1
  %c61 = icmp ult i32 %w61, 4096
  br i1 %c61, label %b62, label %b62
b62:
  %s62 = add i32 %w61, %seed
  %x62 = and i32 %s62, 255
  %q62 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x62
  %w62 = load i32, ptr %q62, align 4
  store i32 %w62, ptr addrspace(1) %o61, align 4
  %o62 = getelementptr inbounds i32, ptr addrspace(1) %o61, i32 1
  %c62 = icmp ult i32 %w62, 4096
  br i1 %c62, label %b63, label %b63
b63:
  %s63 = add i32 %w62, %seed
  %x63 = and i32 %s63, 255
  %q63 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x63
  %w63 = load i32, ptr %q63, align 4
  store i32 %w63, ptr addrspace(1) %o62, align 4
  %o63 = getelementptr inbounds i32, ptr addrspace(1) %o62, i32 1
  %c63 = icmp ult i32 %w63, 4096
  br i1 %c63, label %b64, label %b64
b64:
  %s64 = add i32 %w63, %seed
  %x64 = and i32 %s64, 255
  %q64 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x64
  %w64 = load i32, ptr %q64, align 4
  store i32 %w64, ptr addrspace(1) %o63, align 4
  %o64 = getelementptr inbounds i32, ptr addrspace(1) %o63, i32 1
  %c64 = icmp ult i32 %w64, 4096
  br i1 %c64, label %b65, label %b65
b65:
  %s65 = add i32 %w64, %seed
  %x65 = and i32 %s65, 255
  %q65 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x65
  %w65 = load i32, ptr %q65, align 4
  store i32 %w65, ptr addrspace(1) %o64, align 4
  %o65 = getelementptr inbounds i32, ptr addrspace(1) %o64, i32 1
  %c65 = icmp ult i32 %w65, 4096
  br i1 %c65, label %b66, label %b66
b66:
  %s66 = add i32 %w65, %seed
  %x66 = and i32 %s66, 255
  %q66 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x66
  %w66 = load i32, ptr %q66, align 4
  store i32 %w66, ptr addrspace(1) %o65, align 4
  %o66 = getelementptr inbounds i32, ptr addrspace(1) %o65, i32 1
  %c66 = icmp ult i32 %w66, 4096
  br i1 %c66, label %b67, label %b67
b67:
  %s67 = add i32 %w66, %seed
  %x67 = and i32 %s67, 255
  %q67 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x67
  %w67 = load i32, ptr %q67, align 4
  store i32 %w67, ptr addrspace(1) %o66, align 4
  %o67 = getelementptr inbounds i32, ptr addrspace(1) %o66, i32 1
  %c67 = icmp ult i32 %w67, 4096
  br i1 %c67, label %b68, label %b68
b68:
  %s68 = add i32 %w67, %seed
  %x68 = and i32 %s68, 255
  %q68 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x68
  %w68 = load i32, ptr %q68, align 4
  store i32 %w68, ptr addrspace(1) %o67, align 4
  %o68 = getelementptr inbounds i32, ptr addrspace(1) %o67, i32 1
  %c68 = icmp ult i32 %w68, 4096
  br i1 %c68, label %b69, label %b69
b69:
  %s69 = add i32 %w68, %seed
  %x69 = and i32 %s69, 255
  %q69 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x69
  %w69 = load i32, ptr %q69, align 4
  store i32 %w69, ptr addrspace(1) %o68, align 4
  %o69 = getelementptr inbounds i32, ptr addrspace(1) %o68, i32 1
  %c69 = icmp ult i32 %w69, 4096
  br i1 %c69, label %b70, label %b70
b70:
  %s70 = add i32 %w69, %seed
  %x70 = and i32 %s70, 255
  %q70 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x70
  %w70 = load i32, ptr %q70, align 4
  store i32 %w70, ptr addrspace(1) %o69, align 4
  %o70 = getelementptr inbounds i32, ptr addrspace(1) %o69, i32 1
  %c70 = icmp ult i32 %w70, 4096
  br i1 %c70, label %b71, label %b71
b71:
  %s71 = add i32 %w70, %seed
  %x71 = and i32 %s71, 255
  %q71 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x71
  %w71 = load i32, ptr %q71, align 4
  store i32 %w71, ptr addrspace(1) %o70, align 4
  %o71 = getelementptr inbounds i32, ptr addrspace(1) %o70, i32 1
  %c71 = icmp ult i32 %w71, 4096
  br i1 %c71, label %b72, label %b72
b72:
  %s72 = add i32 %w71, %seed
  %x72 = and i32 %s72, 255
  %q72 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x72
  %w72 = load i32, ptr %q72, align 4
  store i32 %w72, ptr addrspace(1) %o71, align 4
  %o72 = getelementptr inbounds i32, ptr addrspace(1) %o71, i32 1
  %c72 = icmp ult i32 %w72, 4096
  br i1 %c72, label %b73, label %b73
b73:
  %s73 = add i32 %w72, %seed
  %x73 = and i32 %s73, 255
  %q73 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x73
  %w73 = load i32, ptr %q73, align 4
  store i32 %w73, ptr addrspace(1) %o72, align 4
  %o73 = getelementptr inbounds i32, ptr addrspace(1) %o72, i32 1
  %c73 = icmp ult i32 %w73, 4096
  br i1 %c73, label %b74, label %b74
b74:
  %s74 = add i32 %w73, %seed
  %x74 = and i32 %s74, 255
  %q74 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x74
  %w74 = load i32, ptr %q74, align 4
  store i32 %w74, ptr addrspace(1) %o73, align 4
  %o74 = getelementptr inbounds i32, ptr addrspace(1) %o73, i32 1
  %c74 = icmp ult i32 %w74, 4096
  br i1 %c74, label %b75, label %b75
b75:
  %s75 = add i32 %w74, %seed
  %x75 = and i32 %s75, 255
  %q75 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x75
  %w75 = load i32, ptr %q75, align 4
  store i32 %w75, ptr addrspace(1) %o74, align 4
  %o75 = getelementptr inbounds i32, ptr addrspace(1) %o74, i32 1
  %c75 = icmp ult i32 %w75, 4096
  br i1 %c75, label %b76, label %b76
b76:
  %s76 = add i32 %w75, %seed
  %x76 = and i32 %s76, 255
  %q76 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x76
  %w76 = load i32, ptr %q76, align 4
  store i32 %w76, ptr addrspace(1) %o75, align 4
  %o76 = getelementptr inbounds i32, ptr addrspace(1) %o75, i32 1
  %c76 = icmp ult i32 %w76, 4096
  br i1 %c76, label %b77, label %b77
b77:
  %s77 = add i32 %w76, %seed
  %x77 = and i32 %s77, 255
  %q77 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x77
  %w77 = load i32, ptr %q77, align 4
  store i32 %w77, ptr addrspace(1) %o76, align 4
  %o77 = getelementptr inbounds i32, ptr addrspace(1) %o76, i32 1
  %c77 = icmp ult i32 %w77, 4096
  br i1 %c77, label %b78, label %b78
b78:
  %s78 = add i32 %w77, %seed
  %x78 = and i32 %s78, 255
  %q78 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x78
  %w78 = load i32, ptr %q78, align 4
  store i32 %w78, ptr addrspace(1) %o77, align 4
  %o78 = getelementptr inbounds i32, ptr addrspace(1) %o77, i32 1
  %c78 = icmp ult i32 %w78, 4096
  br i1 %c78, label %b79, label %b79
b79:
  %s79 = add i32 %w78, %seed
  %x79 = and i32 %s79, 255
  %q79 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x79
  %w79 = load i32, ptr %q79, align 4
  store i32 %w79, ptr addrspace(1) %o78, align 4
  %o79 = getelementptr inbounds i32, ptr addrspace(1) %o78, i32 1
  %c79 = icmp ult i32 %w79, 4096
  br i1 %c79, label %b80, label %b80
b80:
  %s80 = add i32 %w79, %seed
  %x80 = and i32 %s80, 255
  %q80 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x80
  %w80 = load i32, ptr %q80, align 4
  store i32 %w80, ptr addrspace(1) %o79, align 4
  %o80 = getelementptr inbounds i32, ptr addrspace(1) %o79, i32 1
  %c80 = icmp ult i32 %w80, 4096
  br i1 %c80, label %b81, label %b81
b81:
  %s81 = add i32 %w80, %seed
  %x81 = and i32 %s81, 255
  %q81 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x81
  %w81 = load i32, ptr %q81, align 4
  store i32 %w81, ptr addrspace(1) %o80, align 4
  %o81 = getelementptr inbounds i32, ptr addrspace(1) %o80, i32 1
  %c81 = icmp ult i32 %w81, 4096
  br i1 %c81, label %b82, label %b82
b82:
  %s82 = add i32 %w81, %seed
  %x82 = and i32 %s82, 255
  %q82 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x82
  %w82 = load i32, ptr %q82, align 4
  store i32 %w82, ptr addrspace(1) %o81, align 4
  %o82 = getelementptr inbounds i32, ptr addrspace(1) %o81, i32 1
  %c82 = icmp ult i32 %w82, 4096
  br i1 %c82, label %b83, label %b83
b83:
  %s83 = add i32 %w82, %seed
  %x83 = and i32 %s83, 255
  %q83 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x83
  %w83 = load i32, ptr %q83, align 4
  store i32 %w83, ptr addrspace(1) %o82, align 4
  %o83 = getelementptr inbounds i32, ptr addrspace(1) %o82, i32 1
  %c83 = icmp ult i32 %w83, 4096
  br i1 %c83, label %b84, label %b84
b84:
  %s84 = add i32 %w83, %seed
  %x84 = and i32 %s84, 255
  %q84 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x84
  %w84 = load i32, ptr %q84, align 4
  store i32 %w84, ptr addrspace(1) %o83, align 4
  %o84 = getelementptr inbounds i32, ptr addrspace(1) %o83, i32 1
  %c84 = icmp ult i32 %w84, 4096
  br i1 %c84, label %b85, label %b85
b85:
  %s85 = add i32 %w84, %seed
  %x85 = and i32 %s85, 255
  %q85 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x85
  %w85 = load i32, ptr %q85, align 4
  store i32 %w85, ptr addrspace(1) %o84, align 4
  %o85 = getelementptr inbounds i32, ptr addrspace(1) %o84, i32 1
  %c85 = icmp ult i32 %w85, 4096
  br i1 %c85, label %b86, label %b86
b86:
  %s86 = add i32 %w85, %seed
  %x86 = and i32 %s86, 255
  %q86 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x86
  %w86 = load i32, ptr %q86, align 4
  store i32 %w86, ptr addrspace(1) %o85, align 4
  %o86 = getelementptr inbounds i32, ptr addrspace(1) %o85, i32 1
  %c86 = icmp ult i32 %w86, 4096
  br i1 %c86, label %b87, label %b87
b87:
  %s87 = add i32 %w86, %seed
  %x87 = and i32 %s87, 255
  %q87 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x87
  %w87 = load i32, ptr %q87, align 4
  store i32 %w87, ptr addrspace(1) %o86, align 4
  %o87 = getelementptr inbounds i32, ptr addrspace(1) %o86, i32 1
  %c87 = icmp ult i32 %w87, 4096
  br i1 %c87, label %b88, label %b88
b88:
  %s88 = add i32 %w87, %seed
  %x88 = and i32 %s88, 255
  %q88 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x88
  %w88 = load i32, ptr %q88, align 4
  store i32 %w88, ptr addrspace(1) %o87, align 4
  %o88 = getelementptr inbounds i32, ptr addrspace(1) %o87, i32 1
  %c88 = icmp ult i32 %w88, 4096
  br i1 %c88, label %b89, label %b89
b89:
  %s89 = add i32 %w88, %seed
  %x89 = and i32 %s89, 255
  %q89 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x89
  %w89 = load i32, ptr %q89, align 4
  store i32 %w89, ptr addrspace(1) %o88, align 4
  %o89 = getelementptr inbounds i32, ptr addrspace(1) %o88, i32 1
  %c89 = icmp ult i32 %w89, 4096
  br i1 %c89, label %b90, label %b90
b90:
  %s90 = add i32 %w89, %seed
  %x90 = and i32 %s90, 255
  %q90 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x90
  %w90 = load i32, ptr %q90, align 4
  store i32 %w90, ptr addrspace(1) %o89, align 4
  %o90 = getelementptr inbounds i32, ptr addrspace(1) %o89, i32 1
  %c90 = icmp ult i32 %w90, 4096
  br i1 %c90, label %b91, label %b91
b91:
  %s91 = add i32 %w90, %seed
  %x91 = and i32 %s91, 255
  %q91 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x91
  %w91 = load i32, ptr %q91, align 4
  store i32 %w91, ptr addrspace(1) %o90, align 4
  %o91 = getelementptr inbounds i32, ptr addrspace(1) %o90, i32 1
  %c91 = icmp ult i32 %w91, 4096
  br i1 %c91, label %b92, label %b92
b92:
  %s92 = add i32 %w91, %seed
  %x92 = and i32 %s92, 255
  %q92 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x92
  %w92 = load i32, ptr %q92, align 4
  store i32 %w92, ptr addrspace(1) %o91, align 4
  %o92 = getelementptr inbounds i32, ptr addrspace(1) %o91, i32 1
  %c92 = icmp ult i32 %w92, 4096
  br i1 %c92, label %b93, label %b93
b93:
  %s93 = add i32 %w92, %seed
  %x93 = and i32 %s93, 255
  %q93 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x93
  %w93 = load i32, ptr %q93, align 4
  store i32 %w93, ptr addrspace(1) %o92, align 4
  %o93 = getelementptr inbounds i32, ptr addrspace(1) %o92, i32 1
  %c93 = icmp ult i32 %w93, 4096
  br i1 %c93, label %b94, label %b94
b94:
  %s94 = add i32 %w93, %seed
  %x94 = and i32 %s94, 255
  %q94 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x94
  %w94 = load i32, ptr %q94, align 4
  store i32 %w94, ptr addrspace(1) %o93, align 4
  %o94 = getelementptr inbounds i32, ptr addrspace(1) %o93, i32 1
  %c94 = icmp ult i32 %w94, 4096
  br i1 %c94, label %b95, label %b95
b95:
  %s95 = add i32 %w94, %seed
  %x95 = and i32 %s95, 255
  %q95 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x95
  %w95 = load i32, ptr %q95, align 4
  store i32 %w95, ptr addrspace(1) %o94, align 4
  %o95 = getelementptr inbounds i32, ptr addrspace(1) %o94, i32 1
  %c95 = icmp ult i32 %w95, 4096
  br i1 %c95, label %b96, label %b96
b96:
  %s96 = add i32 %w95, %seed
  %x96 = and i32 %s96, 255
  %q96 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x96
  %w96 = load i32, ptr %q96, align 4
  store i32 %w96, ptr addrspace(1) %o95, align 4
  %o96 = getelementptr inbounds i32, ptr addrspace(1) %o95, i32 1
  %c96 = icmp ult i32 %w96, 4096
  br i1 %c96, label %b97, label %b97
b97:
  %s97 = add i32 %w96, %seed
  %x97 = and i32 %s97, 255
  %q97 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x97
  %w97 = load i32, ptr %q97, align 4
  store i32 %w97, ptr addrspace(1) %o96, align 4
  %o97 = getelementptr inbounds i32, ptr addrspace(1) %o96, i32 1
  %c97 = icmp ult i32 %w97, 4096
  br i1 %c97, label %b98, label %b98
b98:
  %s98 = add i32 %w97, %seed
  %x98 = and i32 %s98, 255
  %q98 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x98
  %w98 = load i32, ptr %q98, align 4
  store i32 %w98, ptr addrspace(1) %o97, align 4
  %o98 = getelementptr inbounds i32, ptr addrspace(1) %o97, i32 1
  %c98 = icmp ult i32 %w98, 4096
  br i1 %c98, label %b99, label %b99
b99:
  %s99 = add i32 %w98, %seed
  %x99 = and i32 %s99, 255
  %q99 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x99
  %w99 = load i32, ptr %q99, align 4
  store i32 %w99, ptr addrspace(1) %o98, align 4
  %o99 = getelementptr inbounds i32, ptr addrspace(1) %o98, i32 1
  %c99 = icmp ult i32 %w99, 4096
  br i1 %c99, label %b100, label %b100
b100:
  %s100 = add i32 %w99, %seed
  %x100 = and i32 %s100, 255
  %q100 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x100
  %w100 = load i32, ptr %q100, align 4
  store i32 %w100, ptr addrspace(1) %o99, align 4
  %o100 = getelementptr inbounds i32, ptr addrspace(1) %o99, i32 1
  %c100 = icmp ult i32 %w100, 4096
  br i1 %c100, label %b101, label %b101
b101:
  %s101 = add i32 %w100, %seed
  %x101 = and i32 %s101, 255
  %q101 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x101
  %w101 = load i32, ptr %q101, align 4
  store i32 %w101, ptr addrspace(1) %o100, align 4
  %o101 = getelementptr inbounds i32, ptr addrspace(1) %o100, i32 1
  %c101 = icmp ult i32 %w101, 4096
  br i1 %c101, label %b102, label %b102
b102:
  %s102 = add i32 %w101, %seed
  %x102 = and i32 %s102, 255
  %q102 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x102
  %w102 = load i32, ptr %q102, align 4
  store i32 %w102, ptr addrspace(1) %o101, align 4
  %o102 = getelementptr inbounds i32, ptr addrspace(1) %o101, i32 1
  %c102 = icmp ult i32 %w102, 4096
  br i1 %c102, label %b103, label %b103
b103:
  %s103 = add i32 %w102, %seed
  %x103 = and i32 %s103, 255
  %q103 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x103
  %w103 = load i32, ptr %q103, align 4
  store i32 %w103, ptr addrspace(1) %o102, align 4
  %o103 = getelementptr inbounds i32, ptr addrspace(1) %o102, i32 1
  %c103 = icmp ult i32 %w103, 4096
  br i1 %c103, label %b104, label %b104
b104:
  %s104 = add i32 %w103, %seed
  %x104 = and i32 %s104, 255
  %q104 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x104
  %w104 = load i32, ptr %q104, align 4
  store i32 %w104, ptr addrspace(1) %o103, align 4
  %o104 = getelementptr inbounds i32, ptr addrspace(1) %o103, i32 1
  %c104 = icmp ult i32 %w104, 4096
  br i1 %c104, label %b105, label %b105
b105:
  %s105 = add i32 %w104, %seed
  %x105 = and i32 %s105, 255
  %q105 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x105
  %w105 = load i32, ptr %q105, align 4
  store i32 %w105, ptr addrspace(1) %o104, align 4
  %o105 = getelementptr inbounds i32, ptr addrspace(1) %o104, i32 1
  %c105 = icmp ult i32 %w105, 4096
  br i1 %c105, label %b106, label %b106
b106:
  %s106 = add i32 %w105, %seed
  %x106 = and i32 %s106, 255
  %q106 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x106
  %w106 = load i32, ptr %q106, align 4
  store i32 %w106, ptr addrspace(1) %o105, align 4
  %o106 = getelementptr inbounds i32, ptr addrspace(1) %o105, i32 1
  %c106 = icmp ult i32 %w106, 4096
  br i1 %c106, label %b107, label %b107
b107:
  %s107 = add i32 %w106, %seed
  %x107 = and i32 %s107, 255
  %q107 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x107
  %w107 = load i32, ptr %q107, align 4
  store i32 %w107, ptr addrspace(1) %o106, align 4
  %o107 = getelementptr inbounds i32, ptr addrspace(1) %o106, i32 1
  %c107 = icmp ult i32 %w107, 4096
  br i1 %c107, label %b108, label %b108
b108:
  %s108 = add i32 %w107, %seed
  %x108 = and i32 %s108, 255
  %q108 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x108
  %w108 = load i32, ptr %q108, align 4
  store i32 %w108, ptr addrspace(1) %o107, align 4
  %o108 = getelementptr inbounds i32, ptr addrspace(1) %o107, i32 1
  %c108 = icmp ult i32 %w108, 4096
  br i1 %c108, label %b109, label %b109
b109:
  %s109 = add i32 %w108, %seed
  %x109 = and i32 %s109, 255
  %q109 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x109
  %w109 = load i32, ptr %q109, align 4
  store i32 %w109, ptr addrspace(1) %o108, align 4
  %o109 = getelementptr inbounds i32, ptr addrspace(1) %o108, i32 1
  %c109 = icmp ult i32 %w109, 4096
  br i1 %c109, label %b110, label %b110
b110:
  %s110 = add i32 %w109, %seed
  %x110 = and i32 %s110, 255
  %q110 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x110
  %w110 = load i32, ptr %q110, align 4
  store i32 %w110, ptr addrspace(1) %o109, align 4
  %o110 = getelementptr inbounds i32, ptr addrspace(1) %o109, i32 1
  %c110 = icmp ult i32 %w110, 4096
  br i1 %c110, label %b111, label %b111
b111:
  %s111 = add i32 %w110, %seed
  %x111 = and i32 %s111, 255
  %q111 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x111
  %w111 = load i32, ptr %q111, align 4
  store i32 %w111, ptr addrspace(1) %o110, align 4
  %o111 = getelementptr inbounds i32, ptr addrspace(1) %o110, i32 1
  %c111 = icmp ult i32 %w111, 4096
  br i1 %c111, label %b112, label %b112
b112:
  %s112 = add i32 %w111, %seed
  %x112 = and i32 %s112, 255
  %q112 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x112
  %w112 = load i32, ptr %q112, align 4
  store i32 %w112, ptr addrspace(1) %o111, align 4
  %o112 = getelementptr inbounds i32, ptr addrspace(1) %o111, i32 1
  %c112 = icmp ult i32 %w112, 4096
  br i1 %c112, label %b113, label %b113
b113:
  %s113 = add i32 %w112, %seed
  %x113 = and i32 %s113, 255
  %q113 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x113
  %w113 = load i32, ptr %q113, align 4
  store i32 %w113, ptr addrspace(1) %o112, align 4
  %o113 = getelementptr inbounds i32, ptr addrspace(1) %o112, i32 1
  %c113 = icmp ult i32 %w113, 4096
  br i1 %c113, label %b114, label %b114
b114:
  %s114 = add i32 %w113, %seed
  %x114 = and i32 %s114, 255
  %q114 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x114
  %w114 = load i32, ptr %q114, align 4
  store i32 %w114, ptr addrspace(1) %o113, align 4
  %o114 = getelementptr inbounds i32, ptr addrspace(1) %o113, i32 1
  %c114 = icmp ult i32 %w114, 4096
  br i1 %c114, label %b115, label %b115
b115:
  %s115 = add i32 %w114, %seed
  %x115 = and i32 %s115, 255
  %q115 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x115
  %w115 = load i32, ptr %q115, align 4
  store i32 %w115, ptr addrspace(1) %o114, align 4
  %o115 = getelementptr inbounds i32, ptr addrspace(1) %o114, i32 1
  %c115 = icmp ult i32 %w115, 4096
  br i1 %c115, label %b116, label %b116
b116:
  %s116 = add i32 %w115, %seed
  %x116 = and i32 %s116, 255
  %q116 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x116
  %w116 = load i32, ptr %q116, align 4
  store i32 %w116, ptr addrspace(1) %o115, align 4
  %o116 = getelementptr inbounds i32, ptr addrspace(1) %o115, i32 1
  %c116 = icmp ult i32 %w116, 4096
  br i1 %c116, label %b117, label %b117
b117:
  %s117 = add i32 %w116, %seed
  %x117 = and i32 %s117, 255
  %q117 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x117
  %w117 = load i32, ptr %q117, align 4
  store i32 %w117, ptr addrspace(1) %o116, align 4
  %o117 = getelementptr inbounds i32, ptr addrspace(1) %o116, i32 1
  %c117 = icmp ult i32 %w117, 4096
  br i1 %c117, label %b118, label %b118
b118:
  %s118 = add i32 %w117, %seed
  %x118 = and i32 %s118, 255
  %q118 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x118
  %w118 = load i32, ptr %q118, align 4
  store i32 %w118, ptr addrspace(1) %o117, align 4
  %o118 = getelementptr inbounds i32, ptr addrspace(1) %o117, i32 1
  %c118 = icmp ult i32 %w118, 4096
  br i1 %c118, label %b119, label %b119
b119:
  %s119 = add i32 %w118, %seed
  %x119 = and i32 %s119, 255
  %q119 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x119
  %w119 = load i32, ptr %q119, align 4
  store i32 %w119, ptr addrspace(1) %o118, align 4
  %o119 = getelementptr inbounds i32, ptr addrspace(1) %o118, i32 1
  %c119 = icmp ult i32 %w119, 4096
  br i1 %c119, label %b120, label %b120
b120:
  %s120 = add i32 %w119, %seed
  %x120 = and i32 %s120, 255
  %q120 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x120
  %w120 = load i32, ptr %q120, align 4
  store i32 %w120, ptr addrspace(1) %o119, align 4
  %o120 = getelementptr inbounds i32, ptr addrspace(1) %o119, i32 1
  %c120 = icmp ult i32 %w120, 4096
  br i1 %c120, label %b121, label %b121
b121:
  %s121 = add i32 %w120, %seed
  %x121 = and i32 %s121, 255
  %q121 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x121
  %w121 = load i32, ptr %q121, align 4
  store i32 %w121, ptr addrspace(1) %o120, align 4
  %o121 = getelementptr inbounds i32, ptr addrspace(1) %o120, i32 1
  %c121 = icmp ult i32 %w121, 4096
  br i1 %c121, label %b122, label %b122
b122:
  %s122 = add i32 %w121, %seed
  %x122 = and i32 %s122, 255
  %q122 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x122
  %w122 = load i32, ptr %q122, align 4
  store i32 %w122, ptr addrspace(1) %o121, align 4
  %o122 = getelementptr inbounds i32, ptr addrspace(1) %o121, i32 1
  %c122 = icmp ult i32 %w122, 4096
  br i1 %c122, label %b123, label %b123
b123:
  %s123 = add i32 %w122, %seed
  %x123 = and i32 %s123, 255
  %q123 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x123
  %w123 = load i32, ptr %q123, align 4
  store i32 %w123, ptr addrspace(1) %o122, align 4
  %o123 = getelementptr inbounds i32, ptr addrspace(1) %o122, i32 1
  %c123 = icmp ult i32 %w123, 4096
  br i1 %c123, label %b124, label %b124
b124:
  %s124 = add i32 %w123, %seed
  %x124 = and i32 %s124, 255
  %q124 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x124
  %w124 = load i32, ptr %q124, align 4
  store i32 %w124, ptr addrspace(1) %o123, align 4
  %o124 = getelementptr inbounds i32, ptr addrspace(1) %o123, i32 1
  %c124 = icmp ult i32 %w124, 4096
  br i1 %c124, label %b125, label %b125
b125:
  %s125 = add i32 %w124, %seed
  %x125 = and i32 %s125, 255
  %q125 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x125
  %w125 = load i32, ptr %q125, align 4
  store i32 %w125, ptr addrspace(1) %o124, align 4
  %o125 = getelementptr inbounds i32, ptr addrspace(1) %o124, i32 1
  %c125 = icmp ult i32 %w125, 4096
  br i1 %c125, label %b126, label %b126
b126:
  %s126 = add i32 %w125, %seed
  %x126 = and i32 %s126, 255
  %q126 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x126
  %w126 = load i32, ptr %q126, align 4
  store i32 %w126, ptr addrspace(1) %o125, align 4
  %o126 = getelementptr inbounds i32, ptr addrspace(1) %o125, i32 1
  %c126 = icmp ult i32 %w126, 4096
  br i1 %c126, label %b127, label %b127
b127:
  %s127 = add i32 %w126, %seed
  %x127 = and i32 %s127, 255
  %q127 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x127
  %w127 = load i32, ptr %q127, align 4
  store i32 %w127, ptr addrspace(1) %o126, align 4
  %o127 = getelementptr inbounds i32, ptr addrspace(1) %o126, i32 1
  %c127 = icmp ult i32 %w127, 4096
  br i1 %c127, label %b128, label %b128
b128:
  %s128 = add i32 %w127, %seed
  %x128 = and i32 %s128, 255
  %q128 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x128
  %w128 = load i32, ptr %q128, align 4
  store i32 %w128, ptr addrspace(1) %o127, align 4
  %o128 = getelementptr inbounds i32, ptr addrspace(1) %o127, i32 1
  %c128 = icmp ult i32 %w128, 4096
  br i1 %c128, label %b129, label %b129
b129:
  %s129 = add i32 %w128, %seed
  %x129 = and i32 %s129, 255
  %q129 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x129
  %w129 = load i32, ptr %q129, align 4
  store i32 %w129, ptr addrspace(1) %o128, align 4
  %o129 = getelementptr inbounds i32, ptr addrspace(1) %o128, i32 1
  %c129 = icmp ult i32 %w129, 4096
  br i1 %c129, label %b130, label %b130
b130:
  %s130 = add i32 %w129, %seed
  %x130 = and i32 %s130, 255
  %q130 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x130
  %w130 = load i32, ptr %q130, align 4
  store i32 %w130, ptr addrspace(1) %o129, align 4
  %o130 = getelementptr inbounds i32, ptr addrspace(1) %o129, i32 1
  %c130 = icmp ult i32 %w130, 4096
  br i1 %c130, label %b131, label %b131
b131:
  %s131 = add i32 %w130, %seed
  %x131 = and i32 %s131, 255
  %q131 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x131
  %w131 = load i32, ptr %q131, align 4
  store i32 %w131, ptr addrspace(1) %o130, align 4
  %o131 = getelementptr inbounds i32, ptr addrspace(1) %o130, i32 1
  %c131 = icmp ult i32 %w131, 4096
  br i1 %c131, label %b132, label %b132
b132:
  %s132 = add i32 %w131, %seed
  %x132 = and i32 %s132, 255
  %q132 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x132
  %w132 = load i32, ptr %q132, align 4
  store i32 %w132, ptr addrspace(1) %o131, align 4
  %o132 = getelementptr inbounds i32, ptr addrspace(1) %o131, i32 1
  %c132 = icmp ult i32 %w132, 4096
  br i1 %c132, label %b133, label %b133
b133:
  %s133 = add i32 %w132, %seed
  %x133 = and i32 %s133, 255
  %q133 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x133
  %w133 = load i32, ptr %q133, align 4
  store i32 %w133, ptr addrspace(1) %o132, align 4
  %o133 = getelementptr inbounds i32, ptr addrspace(1) %o132, i32 1
  %c133 = icmp ult i32 %w133, 4096
  br i1 %c133, label %b134, label %b134
b134:
  %s134 = add i32 %w133, %seed
  %x134 = and i32 %s134, 255
  %q134 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x134
  %w134 = load i32, ptr %q134, align 4
  store i32 %w134, ptr addrspace(1) %o133, align 4
  %o134 = getelementptr inbounds i32, ptr addrspace(1) %o133, i32 1
  %c134 = icmp ult i32 %w134, 4096
  br i1 %c134, label %b135, label %b135
b135:
  %s135 = add i32 %w134, %seed
  %x135 = and i32 %s135, 255
  %q135 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x135
  %w135 = load i32, ptr %q135, align 4
  store i32 %w135, ptr addrspace(1) %o134, align 4
  %o135 = getelementptr inbounds i32, ptr addrspace(1) %o134, i32 1
  %c135 = icmp ult i32 %w135, 4096
  br i1 %c135, label %b136, label %b136
b136:
  %s136 = add i32 %w135, %seed
  %x136 = and i32 %s136, 255
  %q136 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x136
  %w136 = load i32, ptr %q136, align 4
  store i32 %w136, ptr addrspace(1) %o135, align 4
  %o136 = getelementptr inbounds i32, ptr addrspace(1) %o135, i32 1
  %c136 = icmp ult i32 %w136, 4096
  br i1 %c136, label %b137, label %b137
b137:
  %s137 = add i32 %w136, %seed
  %x137 = and i32 %s137, 255
  %q137 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x137
  %w137 = load i32, ptr %q137, align 4
  store i32 %w137, ptr addrspace(1) %o136, align 4
  %o137 = getelementptr inbounds i32, ptr addrspace(1) %o136, i32 1
  %c137 = icmp ult i32 %w137, 4096
  br i1 %c137, label %b138, label %b138
b138:
  %s138 = add i32 %w137, %seed
  %x138 = and i32 %s138, 255
  %q138 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x138
  %w138 = load i32, ptr %q138, align 4
  store i32 %w138, ptr addrspace(1) %o137, align 4
  %o138 = getelementptr inbounds i32, ptr addrspace(1) %o137, i32 1
  %c138 = icmp ult i32 %w138, 4096
  br i1 %c138, label %b139, label %b139
b139:
  %s139 = add i32 %w138, %seed
  %x139 = and i32 %s139, 255
  %q139 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x139
  %w139 = load i32, ptr %q139, align 4
  store i32 %w139, ptr addrspace(1) %o138, align 4
  %o139 = getelementptr inbounds i32, ptr addrspace(1) %o138, i32 1
  %c139 = icmp ult i32 %w139, 4096
  br i1 %c139, label %b140, label %b140
b140:
  %s140 = add i32 %w139, %seed
  %x140 = and i32 %s140, 255
  %q140 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x140
  %w140 = load i32, ptr %q140, align 4
  store i32 %w140, ptr addrspace(1) %o139, align 4
  %o140 = getelementptr inbounds i32, ptr addrspace(1) %o139, i32 1
  %c140 = icmp ult i32 %w140, 4096
  br i1 %c140, label %b141, label %b141
b141:
  %s141 = add i32 %w140, %seed
  %x141 = and i32 %s141, 255
  %q141 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x141
  %w141 = load i32, ptr %q141, align 4
  store i32 %w141, ptr addrspace(1) %o140, align 4
  %o141 = getelementptr inbounds i32, ptr addrspace(1) %o140, i32 1
  %c141 = icmp ult i32 %w141, 4096
  br i1 %c141, label %b142, label %b142
b142:
  %s142 = add i32 %w141, %seed
  %x142 = and i32 %s142, 255
  %q142 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x142
  %w142 = load i32, ptr %q142, align 4
  store i32 %w142, ptr addrspace(1) %o141, align 4
  %o142 = getelementptr inbounds i32, ptr addrspace(1) %o141, i32 1
  %c142 = icmp ult i32 %w142, 4096
  br i1 %c142, label %b143, label %b143
b143:
  %s143 = add i32 %w142, %seed
  %x143 = and i32 %s143, 255
  %q143 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x143
  %w143 = load i32, ptr %q143, align 4
  store i32 %w143, ptr addrspace(1) %o142, align 4
  %o143 = getelementptr inbounds i32, ptr addrspace(1) %o142, i32 1
  %c143 = icmp ult i32 %w143, 4096
  br i1 %c143, label %b144, label %b144
b144:
  %s144 = add i32 %w143, %seed
  %x144 = and i32 %s144, 255
  %q144 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x144
  %w144 = load i32, ptr %q144, align 4
  store i32 %w144, ptr addrspace(1) %o143, align 4
  %o144 = getelementptr inbounds i32, ptr addrspace(1) %o143, i32 1
  %c144 = icmp ult i32 %w144, 4096
  br i1 %c144, label %b145, label %b145
b145:
  %s145 = add i32 %w144, %seed
  %x145 = and i32 %s145, 255
  %q145 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x145
  %w145 = load i32, ptr %q145, align 4
  store i32 %w145, ptr addrspace(1) %o144, align 4
  %o145 = getelementptr inbounds i32, ptr addrspace(1) %o144, i32 1
  %c145 = icmp ult i32 %w145, 4096
  br i1 %c145, label %b146, label %b146
b146:
  %s146 = add i32 %w145, %seed
  %x146 = and i32 %s146, 255
  %q146 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x146
  %w146 = load i32, ptr %q146, align 4
  store i32 %w146, ptr addrspace(1) %o145, align 4
  %o146 = getelementptr inbounds i32, ptr addrspace(1) %o145, i32 1
  %c146 = icmp ult i32 %w146, 4096
  br i1 %c146, label %b147, label %b147
b147:
  %s147 = add i32 %w146, %seed
  %x147 = and i32 %s147, 255
  %q147 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x147
  %w147 = load i32, ptr %q147, align 4
  store i32 %w147, ptr addrspace(1) %o146, align 4
  %o147 = getelementptr inbounds i32, ptr addrspace(1) %o146, i32 1
  %c147 = icmp ult i32 %w147, 4096
  br i1 %c147, label %b148, label %b148
b148:
  %s148 = add i32 %w147, %seed
  %x148 = and i32 %s148, 255
  %q148 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x148
  %w148 = load i32, ptr %q148, align 4
  store i32 %w148, ptr addrspace(1) %o147, align 4
  %o148 = getelementptr inbounds i32, ptr addrspace(1) %o147, i32 1
  %c148 = icmp ult i32 %w148, 4096
  br i1 %c148, label %b149, label %b149
b149:
  %s149 = add i32 %w148, %seed
  %x149 = and i32 %s149, 255
  %q149 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x149
  %w149 = load i32, ptr %q149, align 4
  store i32 %w149, ptr addrspace(1) %o148, align 4
  %o149 = getelementptr inbounds i32, ptr addrspace(1) %o148, i32 1
  %c149 = icmp ult i32 %w149, 4096
  br i1 %c149, label %b150, label %b150
b150:
  %s150 = add i32 %w149, %seed
  %x150 = and i32 %s150, 255
  %q150 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x150
  %w150 = load i32, ptr %q150, align 4
  store i32 %w150, ptr addrspace(1) %o149, align 4
  %o150 = getelementptr inbounds i32, ptr addrspace(1) %o149, i32 1
  %c150 = icmp ult i32 %w150, 4096
  br i1 %c150, label %b151, label %b151
b151:
  %s151 = add i32 %w150, %seed
  %x151 = and i32 %s151, 255
  %q151 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x151
  %w151 = load i32, ptr %q151, align 4
  store i32 %w151, ptr addrspace(1) %o150, align 4
  %o151 = getelementptr inbounds i32, ptr addrspace(1) %o150, i32 1
  %c151 = icmp ult i32 %w151, 4096
  br i1 %c151, label %b152, label %b152
b152:
  %s152 = add i32 %w151, %seed
  %x152 = and i32 %s152, 255
  %q152 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x152
  %w152 = load i32, ptr %q152, align 4
  store i32 %w152, ptr addrspace(1) %o151, align 4
  %o152 = getelementptr inbounds i32, ptr addrspace(1) %o151, i32 1
  %c152 = icmp ult i32 %w152, 4096
  br i1 %c152, label %b153, label %b153
b153:
  %s153 = add i32 %w152, %seed
  %x153 = and i32 %s153, 255
  %q153 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x153
  %w153 = load i32, ptr %q153, align 4
  store i32 %w153, ptr addrspace(1) %o152, align 4
  %o153 = getelementptr inbounds i32, ptr addrspace(1) %o152, i32 1
  %c153 = icmp ult i32 %w153, 4096
  br i1 %c153, label %b154, label %b154
b154:
  %s154 = add i32 %w153, %seed
  %x154 = and i32 %s154, 255
  %q154 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x154
  %w154 = load i32, ptr %q154, align 4
  store i32 %w154, ptr addrspace(1) %o153, align 4
  %o154 = getelementptr inbounds i32, ptr addrspace(1) %o153, i32 1
  %c154 = icmp ult i32 %w154, 4096
  br i1 %c154, label %b155, label %b155
b155:
  %s155 = add i32 %w154, %seed
  %x155 = and i32 %s155, 255
  %q155 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x155
  %w155 = load i32, ptr %q155, align 4
  store i32 %w155, ptr addrspace(1) %o154, align 4
  %o155 = getelementptr inbounds i32, ptr addrspace(1) %o154, i32 1
  %c155 = icmp ult i32 %w155, 4096
  br i1 %c155, label %b156, label %b156
b156:
  %s156 = add i32 %w155, %seed
  %x156 = and i32 %s156, 255
  %q156 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x156
  %w156 = load i32, ptr %q156, align 4
  store i32 %w156, ptr addrspace(1) %o155, align 4
  %o156 = getelementptr inbounds i32, ptr addrspace(1) %o155, i32 1
  %c156 = icmp ult i32 %w156, 4096
  br i1 %c156, label %b157, label %b157
b157:
  %s157 = add i32 %w156, %seed
  %x157 = and i32 %s157, 255
  %q157 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x157
  %w157 = load i32, ptr %q157, align 4
  store i32 %w157, ptr addrspace(1) %o156, align 4
  %o157 = getelementptr inbounds i32, ptr addrspace(1) %o156, i32 1
  %c157 = icmp ult i32 %w157, 4096
  br i1 %c157, label %b158, label %b158
b158:
  %s158 = add i32 %w157, %seed
  %x158 = and i32 %s158, 255
  %q158 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x158
  %w158 = load i32, ptr %q158, align 4
  store i32 %w158, ptr addrspace(1) %o157, align 4
  %o158 = getelementptr inbounds i32, ptr addrspace(1) %o157, i32 1
  %c158 = icmp ult i32 %w158, 4096
  br i1 %c158, label %b159, label %b159
b159:
  %s159 = add i32 %w158, %seed
  %x159 = and i32 %s159, 255
  %q159 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x159
  %w159 = load i32, ptr %q159, align 4
  store i32 %w159, ptr addrspace(1) %o158, align 4
  %o159 = getelementptr inbounds i32, ptr addrspace(1) %o158, i32 1
  %c159 = icmp ult i32 %w159, 4096
  br i1 %c159, label %b160, label %b160
b160:
  %s160 = add i32 %w159, %seed
  %x160 = and i32 %s160, 255
  %q160 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x160
  %w160 = load i32, ptr %q160, align 4
  store i32 %w160, ptr addrspace(1) %o159, align 4
  %o160 = getelementptr inbounds i32, ptr addrspace(1) %o159, i32 1
  %c160 = icmp ult i32 %w160, 4096
  br i1 %c160, label %b161, label %b161
b161:
  %s161 = add i32 %w160, %seed
  %x161 = and i32 %s161, 255
  %q161 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x161
  %w161 = load i32, ptr %q161, align 4
  store i32 %w161, ptr addrspace(1) %o160, align 4
  %o161 = getelementptr inbounds i32, ptr addrspace(1) %o160, i32 1
  %c161 = icmp ult i32 %w161, 4096
  br i1 %c161, label %b162, label %b162
b162:
  %s162 = add i32 %w161, %seed
  %x162 = and i32 %s162, 255
  %q162 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x162
  %w162 = load i32, ptr %q162, align 4
  store i32 %w162, ptr addrspace(1) %o161, align 4
  %o162 = getelementptr inbounds i32, ptr addrspace(1) %o161, i32 1
  %c162 = icmp ult i32 %w162, 4096
  br i1 %c162, label %b163, label %b163
b163:
  %s163 = add i32 %w162, %seed
  %x163 = and i32 %s163, 255
  %q163 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x163
  %w163 = load i32, ptr %q163, align 4
  store i32 %w163, ptr addrspace(1) %o162, align 4
  %o163 = getelementptr inbounds i32, ptr addrspace(1) %o162, i32 1
  %c163 = icmp ult i32 %w163, 4096
  br i1 %c163, label %b164, label %b164
b164:
  %s164 = add i32 %w163, %seed
  %x164 = and i32 %s164, 255
  %q164 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x164
  %w164 = load i32, ptr %q164, align 4
  store i32 %w164, ptr addrspace(1) %o163, align 4
  %o164 = getelementptr inbounds i32, ptr addrspace(1) %o163, i32 1
  %c164 = icmp ult i32 %w164, 4096
  br i1 %c164, label %b165, label %b165
b165:
  %s165 = add i32 %w164, %seed
  %x165 = and i32 %s165, 255
  %q165 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x165
  %w165 = load i32, ptr %q165, align 4
  store i32 %w165, ptr addrspace(1) %o164, align 4
  %o165 = getelementptr inbounds i32, ptr addrspace(1) %o164, i32 1
  %c165 = icmp ult i32 %w165, 4096
  br i1 %c165, label %b166, label %b166
b166:
  %s166 = add i32 %w165, %seed
  %x166 = and i32 %s166, 255
  %q166 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x166
  %w166 = load i32, ptr %q166, align 4
  store i32 %w166, ptr addrspace(1) %o165, align 4
  %o166 = getelementptr inbounds i32, ptr addrspace(1) %o165, i32 1
  %c166 = icmp ult i32 %w166, 4096
  br i1 %c166, label %b167, label %b167
b167:
  %s167 = add i32 %w166, %seed
  %x167 = and i32 %s167, 255
  %q167 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x167
  %w167 = load i32, ptr %q167, align 4
  store i32 %w167, ptr addrspace(1) %o166, align 4
  %o167 = getelementptr inbounds i32, ptr addrspace(1) %o166, i32 1
  %c167 = icmp ult i32 %w167, 4096
  br i1 %c167, label %b168, label %b168
b168:
  %s168 = add i32 %w167, %seed
  %x168 = and i32 %s168, 255
  %q168 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x168
  %w168 = load i32, ptr %q168, align 4
  store i32 %w168, ptr addrspace(1) %o167, align 4
  %o168 = getelementptr inbounds i32, ptr addrspace(1) %o167, i32 1
  %c168 = icmp ult i32 %w168, 4096
  br i1 %c168, label %b169, label %b169
b169:
  %s169 = add i32 %w168, %seed
  %x169 = and i32 %s169, 255
  %q169 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x169
  %w169 = load i32, ptr %q169, align 4
  store i32 %w169, ptr addrspace(1) %o168, align 4
  %o169 = getelementptr inbounds i32, ptr addrspace(1) %o168, i32 1
  %c169 = icmp ult i32 %w169, 4096
  br i1 %c169, label %b170, label %b170
b170:
  %s170 = add i32 %w169, %seed
  %x170 = and i32 %s170, 255
  %q170 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x170
  %w170 = load i32, ptr %q170, align 4
  store i32 %w170, ptr addrspace(1) %o169, align 4
  %o170 = getelementptr inbounds i32, ptr addrspace(1) %o169, i32 1
  %c170 = icmp ult i32 %w170, 4096
  br i1 %c170, label %b171, label %b171
b171:
  %s171 = add i32 %w170, %seed
  %x171 = and i32 %s171, 255
  %q171 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x171
  %w171 = load i32, ptr %q171, align 4
  store i32 %w171, ptr addrspace(1) %o170, align 4
  %o171 = getelementptr inbounds i32, ptr addrspace(1) %o170, i32 1
  %c171 = icmp ult i32 %w171, 4096
  br i1 %c171, label %b172, label %b172
b172:
  %s172 = add i32 %w171, %seed
  %x172 = and i32 %s172, 255
  %q172 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x172
  %w172 = load i32, ptr %q172, align 4
  store i32 %w172, ptr addrspace(1) %o171, align 4
  %o172 = getelementptr inbounds i32, ptr addrspace(1) %o171, i32 1
  %c172 = icmp ult i32 %w172, 4096
  br i1 %c172, label %b173, label %b173
b173:
  %s173 = add i32 %w172, %seed
  %x173 = and i32 %s173, 255
  %q173 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x173
  %w173 = load i32, ptr %q173, align 4
  store i32 %w173, ptr addrspace(1) %o172, align 4
  %o173 = getelementptr inbounds i32, ptr addrspace(1) %o172, i32 1
  %c173 = icmp ult i32 %w173, 4096
  br i1 %c173, label %b174, label %b174
b174:
  %s174 = add i32 %w173, %seed
  %x174 = and i32 %s174, 255
  %q174 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x174
  %w174 = load i32, ptr %q174, align 4
  store i32 %w174, ptr addrspace(1) %o173, align 4
  %o174 = getelementptr inbounds i32, ptr addrspace(1) %o173, i32 1
  %c174 = icmp ult i32 %w174, 4096
  br i1 %c174, label %b175, label %b175
b175:
  %s175 = add i32 %w174, %seed
  %x175 = and i32 %s175, 255
  %q175 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x175
  %w175 = load i32, ptr %q175, align 4
  store i32 %w175, ptr addrspace(1) %o174, align 4
  %o175 = getelementptr inbounds i32, ptr addrspace(1) %o174, i32 1
  %c175 = icmp ult i32 %w175, 4096
  br i1 %c175, label %b176, label %b176
b176:
  %s176 = add i32 %w175, %seed
  %x176 = and i32 %s176, 255
  %q176 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x176
  %w176 = load i32, ptr %q176, align 4
  store i32 %w176, ptr addrspace(1) %o175, align 4
  %o176 = getelementptr inbounds i32, ptr addrspace(1) %o175, i32 1
  %c176 = icmp ult i32 %w176, 4096
  br i1 %c176, label %b177, label %b177
b177:
  %s177 = add i32 %w176, %seed
  %x177 = and i32 %s177, 255
  %q177 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x177
  %w177 = load i32, ptr %q177, align 4
  store i32 %w177, ptr addrspace(1) %o176, align 4
  %o177 = getelementptr inbounds i32, ptr addrspace(1) %o176, i32 1
  %c177 = icmp ult i32 %w177, 4096
  br i1 %c177, label %b178, label %b178
b178:
  %s178 = add i32 %w177, %seed
  %x178 = and i32 %s178, 255
  %q178 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x178
  %w178 = load i32, ptr %q178, align 4
  store i32 %w178, ptr addrspace(1) %o177, align 4
  %o178 = getelementptr inbounds i32, ptr addrspace(1) %o177, i32 1
  %c178 = icmp ult i32 %w178, 4096
  br i1 %c178, label %b179, label %b179
b179:
  %s179 = add i32 %w178, %seed
  %x179 = and i32 %s179, 255
  %q179 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x179
  %w179 = load i32, ptr %q179, align 4
  store i32 %w179, ptr addrspace(1) %o178, align 4
  %o179 = getelementptr inbounds i32, ptr addrspace(1) %o178, i32 1
  %c179 = icmp ult i32 %w179, 4096
  br i1 %c179, label %b180, label %b180
b180:
  %s180 = add i32 %w179, %seed
  %x180 = and i32 %s180, 255
  %q180 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x180
  %w180 = load i32, ptr %q180, align 4
  store i32 %w180, ptr addrspace(1) %o179, align 4
  %o180 = getelementptr inbounds i32, ptr addrspace(1) %o179, i32 1
  %c180 = icmp ult i32 %w180, 4096
  br i1 %c180, label %b181, label %b181
b181:
  %s181 = add i32 %w180, %seed
  %x181 = and i32 %s181, 255
  %q181 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x181
  %w181 = load i32, ptr %q181, align 4
  store i32 %w181, ptr addrspace(1) %o180, align 4
  %o181 = getelementptr inbounds i32, ptr addrspace(1) %o180, i32 1
  %c181 = icmp ult i32 %w181, 4096
  br i1 %c181, label %b182, label %b182
b182:
  %s182 = add i32 %w181, %seed
  %x182 = and i32 %s182, 255
  %q182 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x182
  %w182 = load i32, ptr %q182, align 4
  store i32 %w182, ptr addrspace(1) %o181, align 4
  %o182 = getelementptr inbounds i32, ptr addrspace(1) %o181, i32 1
  %c182 = icmp ult i32 %w182, 4096
  br i1 %c182, label %b183, label %b183
b183:
  %s183 = add i32 %w182, %seed
  %x183 = and i32 %s183, 255
  %q183 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x183
  %w183 = load i32, ptr %q183, align 4
  store i32 %w183, ptr addrspace(1) %o182, align 4
  %o183 = getelementptr inbounds i32, ptr addrspace(1) %o182, i32 1
  %c183 = icmp ult i32 %w183, 4096
  br i1 %c183, label %b184, label %b184
b184:
  %s184 = add i32 %w183, %seed
  %x184 = and i32 %s184, 255
  %q184 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x184
  %w184 = load i32, ptr %q184, align 4
  store i32 %w184, ptr addrspace(1) %o183, align 4
  %o184 = getelementptr inbounds i32, ptr addrspace(1) %o183, i32 1
  %c184 = icmp ult i32 %w184, 4096
  br i1 %c184, label %b185, label %b185
b185:
  %s185 = add i32 %w184, %seed
  %x185 = and i32 %s185, 255
  %q185 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x185
  %w185 = load i32, ptr %q185, align 4
  store i32 %w185, ptr addrspace(1) %o184, align 4
  %o185 = getelementptr inbounds i32, ptr addrspace(1) %o184, i32 1
  %c185 = icmp ult i32 %w185, 4096
  br i1 %c185, label %b186, label %b186
b186:
  %s186 = add i32 %w185, %seed
  %x186 = and i32 %s186, 255
  %q186 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x186
  %w186 = load i32, ptr %q186, align 4
  store i32 %w186, ptr addrspace(1) %o185, align 4
  %o186 = getelementptr inbounds i32, ptr addrspace(1) %o185, i32 1
  %c186 = icmp ult i32 %w186, 4096
  br i1 %c186, label %b187, label %b187
b187:
  %s187 = add i32 %w186, %seed
  %x187 = and i32 %s187, 255
  %q187 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x187
  %w187 = load i32, ptr %q187, align 4
  store i32 %w187, ptr addrspace(1) %o186, align 4
  %o187 = getelementptr inbounds i32, ptr addrspace(1) %o186, i32 1
  %c187 = icmp ult i32 %w187, 4096
  br i1 %c187, label %b188, label %b188
b188:
  %s188 = add i32 %w187, %seed
  %x188 = and i32 %s188, 255
  %q188 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x188
  %w188 = load i32, ptr %q188, align 4
  store i32 %w188, ptr addrspace(1) %o187, align 4
  %o188 = getelementptr inbounds i32, ptr addrspace(1) %o187, i32 1
  %c188 = icmp ult i32 %w188, 4096
  br i1 %c188, label %b189, label %b189
b189:
  %s189 = add i32 %w188, %seed
  %x189 = and i32 %s189, 255
  %q189 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x189
  %w189 = load i32, ptr %q189, align 4
  store i32 %w189, ptr addrspace(1) %o188, align 4
  %o189 = getelementptr inbounds i32, ptr addrspace(1) %o188, i32 1
  %c189 = icmp ult i32 %w189, 4096
  br i1 %c189, label %b190, label %b190
b190:
  %s190 = add i32 %w189, %seed
  %x190 = and i32 %s190, 255
  %q190 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x190
  %w190 = load i32, ptr %q190, align 4
  store i32 %w190, ptr addrspace(1) %o189, align 4
  %o190 = getelementptr inbounds i32, ptr addrspace(1) %o189, i32 1
  %c190 = icmp ult i32 %w190, 4096
  br i1 %c190, label %b191, label %b191
b191:
  %s191 = add i32 %w190, %seed
  %x191 = and i32 %s191, 255
  %q191 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x191
  %w191 = load i32, ptr %q191, align 4
  store i32 %w191, ptr addrspace(1) %o190, align 4
  %o191 = getelementptr inbounds i32, ptr addrspace(1) %o190, i32 1
  %c191 = icmp ult i32 %w191, 4096
  br i1 %c191, label %b192, label %b192
b192:
  %s192 = add i32 %w191, %seed
  %x192 = and i32 %s192, 255
  %q192 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x192
  %w192 = load i32, ptr %q192, align 4
  store i32 %w192, ptr addrspace(1) %o191, align 4
  %o192 = getelementptr inbounds i32, ptr addrspace(1) %o191, i32 1
  %c192 = icmp ult i32 %w192, 4096
  br i1 %c192, label %b193, label %b193
b193:
  %s193 = add i32 %w192, %seed
  %x193 = and i32 %s193, 255
  %q193 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x193
  %w193 = load i32, ptr %q193, align 4
  store i32 %w193, ptr addrspace(1) %o192, align 4
  %o193 = getelementptr inbounds i32, ptr addrspace(1) %o192, i32 1
  %c193 = icmp ult i32 %w193, 4096
  br i1 %c193, label %b194, label %b194
b194:
  %s194 = add i32 %w193, %seed
  %x194 = and i32 %s194, 255
  %q194 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x194
  %w194 = load i32, ptr %q194, align 4
  store i32 %w194, ptr addrspace(1) %o193, align 4
  %o194 = getelementptr inbounds i32, ptr addrspace(1) %o193, i32 1
  %c194 = icmp ult i32 %w194, 4096
  br i1 %c194, label %b195, label %b195
b195:
  %s195 = add i32 %w194, %seed
  %x195 = and i32 %s195, 255
  %q195 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x195
  %w195 = load i32, ptr %q195, align 4
  store i32 %w195, ptr addrspace(1) %o194, align 4
  %o195 = getelementptr inbounds i32, ptr addrspace(1) %o194, i32 1
  %c195 = icmp ult i32 %w195, 4096
  br i1 %c195, label %b196, label %b196
b196:
  %s196 = add i32 %w195, %seed
  %x196 = and i32 %s196, 255
  %q196 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x196
  %w196 = load i32, ptr %q196, align 4
  store i32 %w196, ptr addrspace(1) %o195, align 4
  %o196 = getelementptr inbounds i32, ptr addrspace(1) %o195, i32 1
  %c196 = icmp ult i32 %w196, 4096
  br i1 %c196, label %b197, label %b197
b197:
  %s197 = add i32 %w196, %seed
  %x197 = and i32 %s197, 255
  %q197 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x197
  %w197 = load i32, ptr %q197, align 4
  store i32 %w197, ptr addrspace(1) %o196, align 4
  %o197 = getelementptr inbounds i32, ptr addrspace(1) %o196, i32 1
  %c197 = icmp ult i32 %w197, 4096
  br i1 %c197, label %b198, label %b198
b198:
  %s198 = add i32 %w197, %seed
  %x198 = and i32 %s198, 255
  %q198 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x198
  %w198 = load i32, ptr %q198, align 4
  store i32 %w198, ptr addrspace(1) %o197, align 4
  %o198 = getelementptr inbounds i32, ptr addrspace(1) %o197, i32 1
  %c198 = icmp ult i32 %w198, 4096
  br i1 %c198, label %b199, label %b199
b199:
  %s199 = add i32 %w198, %seed
  %x199 = and i32 %s199, 255
  %q199 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x199
  %w199 = load i32, ptr %q199, align 4
  store i32 %w199, ptr addrspace(1) %o198, align 4
  %o199 = getelementptr inbounds i32, ptr addrspace(1) %o198, i32 1
  %c199 = icmp ult i32 %w199, 4096
  br i1 %c199, label %b200, label %b200
b200:
  %s200 = add i32 %w199, %seed
  %x200 = and i32 %s200, 255
  %q200 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x200
  %w200 = load i32, ptr %q200, align 4
  store i32 %w200, ptr addrspace(1) %o199, align 4
  %o200 = getelementptr inbounds i32, ptr addrspace(1) %o199, i32 1
  %c200 = icmp ult i32 %w200, 4096
  br i1 %c200, label %b201, label %b201
b201:
  %s201 = add i32 %w200, %seed
  %x201 = and i32 %s201, 255
  %q201 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x201
  %w201 = load i32, ptr %q201, align 4
  store i32 %w201, ptr addrspace(1) %o200, align 4
  %o201 = getelementptr inbounds i32, ptr addrspace(1) %o200, i32 1
  %c201 = icmp ult i32 %w201, 4096
  br i1 %c201, label %b202, label %b202
b202:
  %s202 = add i32 %w201, %seed
  %x202 = and i32 %s202, 255
  %q202 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x202
  %w202 = load i32, ptr %q202, align 4
  store i32 %w202, ptr addrspace(1) %o201, align 4
  %o202 = getelementptr inbounds i32, ptr addrspace(1) %o201, i32 1
  %c202 = icmp ult i32 %w202, 4096
  br i1 %c202, label %b203, label %b203
b203:
  %s203 = add i32 %w202, %seed
  %x203 = and i32 %s203, 255
  %q203 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x203
  %w203 = load i32, ptr %q203, align 4
  store i32 %w203, ptr addrspace(1) %o202, align 4
  %o203 = getelementptr inbounds i32, ptr addrspace(1) %o202, i32 1
  %c203 = icmp ult i32 %w203, 4096
  br i1 %c203, label %b204, label %b204
b204:
  %s204 = add i32 %w203, %seed
  %x204 = and i32 %s204, 255
  %q204 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x204
  %w204 = load i32, ptr %q204, align 4
  store i32 %w204, ptr addrspace(1) %o203, align 4
  %o204 = getelementptr inbounds i32, ptr addrspace(1) %o203, i32 1
  %c204 = icmp ult i32 %w204, 4096
  br i1 %c204, label %b205, label %b205
b205:
  %s205 = add i32 %w204, %seed
  %x205 = and i32 %s205, 255
  %q205 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x205
  %w205 = load i32, ptr %q205, align 4
  store i32 %w205, ptr addrspace(1) %o204, align 4
  %o205 = getelementptr inbounds i32, ptr addrspace(1) %o204, i32 1
  %c205 = icmp ult i32 %w205, 4096
  br i1 %c205, label %b206, label %b206
b206:
  %s206 = add i32 %w205, %seed
  %x206 = and i32 %s206, 255
  %q206 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x206
  %w206 = load i32, ptr %q206, align 4
  store i32 %w206, ptr addrspace(1) %o205, align 4
  %o206 = getelementptr inbounds i32, ptr addrspace(1) %o205, i32 1
  %c206 = icmp ult i32 %w206, 4096
  br i1 %c206, label %b207, label %b207
b207:
  %s207 = add i32 %w206, %seed
  %x207 = and i32 %s207, 255
  %q207 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x207
  %w207 = load i32, ptr %q207, align 4
  store i32 %w207, ptr addrspace(1) %o206, align 4
  %o207 = getelementptr inbounds i32, ptr addrspace(1) %o206, i32 1
  %c207 = icmp ult i32 %w207, 4096
  br i1 %c207, label %b208, label %b208
b208:
  %s208 = add i32 %w207, %seed
  %x208 = and i32 %s208, 255
  %q208 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x208
  %w208 = load i32, ptr %q208, align 4
  store i32 %w208, ptr addrspace(1) %o207, align 4
  %o208 = getelementptr inbounds i32, ptr addrspace(1) %o207, i32 1
  %c208 = icmp ult i32 %w208, 4096
  br i1 %c208, label %b209, label %b209
b209:
  %s209 = add i32 %w208, %seed
  %x209 = and i32 %s209, 255
  %q209 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x209
  %w209 = load i32, ptr %q209, align 4
  store i32 %w209, ptr addrspace(1) %o208, align 4
  %o209 = getelementptr inbounds i32, ptr addrspace(1) %o208, i32 1
  %c209 = icmp ult i32 %w209, 4096
  br i1 %c209, label %b210, label %b210
b210:
  %s210 = add i32 %w209, %seed
  %x210 = and i32 %s210, 255
  %q210 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x210
  %w210 = load i32, ptr %q210, align 4
  store i32 %w210, ptr addrspace(1) %o209, align 4
  %o210 = getelementptr inbounds i32, ptr addrspace(1) %o209, i32 1
  %c210 = icmp ult i32 %w210, 4096
  br i1 %c210, label %b211, label %b211
b211:
  %s211 = add i32 %w210, %seed
  %x211 = and i32 %s211, 255
  %q211 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x211
  %w211 = load i32, ptr %q211, align 4
  store i32 %w211, ptr addrspace(1) %o210, align 4
  %o211 = getelementptr inbounds i32, ptr addrspace(1) %o210, i32 1
  %c211 = icmp ult i32 %w211, 4096
  br i1 %c211, label %b212, label %b212
b212:
  %s212 = add i32 %w211, %seed
  %x212 = and i32 %s212, 255
  %q212 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x212
  %w212 = load i32, ptr %q212, align 4
  store i32 %w212, ptr addrspace(1) %o211, align 4
  %o212 = getelementptr inbounds i32, ptr addrspace(1) %o211, i32 1
  %c212 = icmp ult i32 %w212, 4096
  br i1 %c212, label %b213, label %b213
b213:
  %s213 = add i32 %w212, %seed
  %x213 = and i32 %s213, 255
  %q213 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x213
  %w213 = load i32, ptr %q213, align 4
  store i32 %w213, ptr addrspace(1) %o212, align 4
  %o213 = getelementptr inbounds i32, ptr addrspace(1) %o212, i32 1
  %c213 = icmp ult i32 %w213, 4096
  br i1 %c213, label %b214, label %b214
b214:
  %s214 = add i32 %w213, %seed
  %x214 = and i32 %s214, 255
  %q214 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x214
  %w214 = load i32, ptr %q214, align 4
  store i32 %w214, ptr addrspace(1) %o213, align 4
  %o214 = getelementptr inbounds i32, ptr addrspace(1) %o213, i32 1
  %c214 = icmp ult i32 %w214, 4096
  br i1 %c214, label %b215, label %b215
b215:
  %s215 = add i32 %w214, %seed
  %x215 = and i32 %s215, 255
  %q215 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x215
  %w215 = load i32, ptr %q215, align 4
  store i32 %w215, ptr addrspace(1) %o214, align 4
  %o215 = getelementptr inbounds i32, ptr addrspace(1) %o214, i32 1
  %c215 = icmp ult i32 %w215, 4096
  br i1 %c215, label %b216, label %b216
b216:
  %s216 = add i32 %w215, %seed
  %x216 = and i32 %s216, 255
  %q216 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x216
  %w216 = load i32, ptr %q216, align 4
  store i32 %w216, ptr addrspace(1) %o215, align 4
  %o216 = getelementptr inbounds i32, ptr addrspace(1) %o215, i32 1
  %c216 = icmp ult i32 %w216, 4096
  br i1 %c216, label %b217, label %b217
b217:
  %s217 = add i32 %w216, %seed
  %x217 = and i32 %s217, 255
  %q217 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x217
  %w217 = load i32, ptr %q217, align 4
  store i32 %w217, ptr addrspace(1) %o216, align 4
  %o217 = getelementptr inbounds i32, ptr addrspace(1) %o216, i32 1
  %c217 = icmp ult i32 %w217, 4096
  br i1 %c217, label %b218, label %b218
b218:
  %s218 = add i32 %w217, %seed
  %x218 = and i32 %s218, 255
  %q218 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x218
  %w218 = load i32, ptr %q218, align 4
  store i32 %w218, ptr addrspace(1) %o217, align 4
  %o218 = getelementptr inbounds i32, ptr addrspace(1) %o217, i32 1
  %c218 = icmp ult i32 %w218, 4096
  br i1 %c218, label %b219, label %b219
b219:
  %s219 = add i32 %w218, %seed
  %x219 = and i32 %s219, 255
  %q219 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x219
  %w219 = load i32, ptr %q219, align 4
  store i32 %w219, ptr addrspace(1) %o218, align 4
  %o219 = getelementptr inbounds i32, ptr addrspace(1) %o218, i32 1
  %c219 = icmp ult i32 %w219, 4096
  br i1 %c219, label %b220, label %b220
b220:
  %s220 = add i32 %w219, %seed
  %x220 = and i32 %s220, 255
  %q220 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x220
  %w220 = load i32, ptr %q220, align 4
  store i32 %w220, ptr addrspace(1) %o219, align 4
  %o220 = getelementptr inbounds i32, ptr addrspace(1) %o219, i32 1
  %c220 = icmp ult i32 %w220, 4096
  br i1 %c220, label %b221, label %b221
b221:
  %s221 = add i32 %w220, %seed
  %x221 = and i32 %s221, 255
  %q221 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x221
  %w221 = load i32, ptr %q221, align 4
  store i32 %w221, ptr addrspace(1) %o220, align 4
  %o221 = getelementptr inbounds i32, ptr addrspace(1) %o220, i32 1
  %c221 = icmp ult i32 %w221, 4096
  br i1 %c221, label %b222, label %b222
b222:
  %s222 = add i32 %w221, %seed
  %x222 = and i32 %s222, 255
  %q222 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x222
  %w222 = load i32, ptr %q222, align 4
  store i32 %w222, ptr addrspace(1) %o221, align 4
  %o222 = getelementptr inbounds i32, ptr addrspace(1) %o221, i32 1
  %c222 = icmp ult i32 %w222, 4096
  br i1 %c222, label %b223, label %b223
b223:
  %s223 = add i32 %w222, %seed
  %x223 = and i32 %s223, 255
  %q223 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x223
  %w223 = load i32, ptr %q223, align 4
  store i32 %w223, ptr addrspace(1) %o222, align 4
  %o223 = getelementptr inbounds i32, ptr addrspace(1) %o222, i32 1
  %c223 = icmp ult i32 %w223, 4096
  br i1 %c223, label %b224, label %b224
b224:
  %s224 = add i32 %w223, %seed
  %x224 = and i32 %s224, 255
  %q224 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x224
  %w224 = load i32, ptr %q224, align 4
  store i32 %w224, ptr addrspace(1) %o223, align 4
  %o224 = getelementptr inbounds i32, ptr addrspace(1) %o223, i32 1
  %c224 = icmp ult i32 %w224, 4096
  br i1 %c224, label %b225, label %b225
b225:
  %s225 = add i32 %w224, %seed
  %x225 = and i32 %s225, 255
  %q225 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x225
  %w225 = load i32, ptr %q225, align 4
  store i32 %w225, ptr addrspace(1) %o224, align 4
  %o225 = getelementptr inbounds i32, ptr addrspace(1) %o224, i32 1
  %c225 = icmp ult i32 %w225, 4096
  br i1 %c225, label %b226, label %b226
b226:
  %s226 = add i32 %w225, %seed
  %x226 = and i32 %s226, 255
  %q226 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x226
  %w226 = load i32, ptr %q226, align 4
  store i32 %w226, ptr addrspace(1) %o225, align 4
  %o226 = getelementptr inbounds i32, ptr addrspace(1) %o225, i32 1
  %c226 = icmp ult i32 %w226, 4096
  br i1 %c226, label %b227, label %b227
b227:
  %s227 = add i32 %w226, %seed
  %x227 = and i32 %s227, 255
  %q227 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x227
  %w227 = load i32, ptr %q227, align 4
  store i32 %w227, ptr addrspace(1) %o226, align 4
  %o227 = getelementptr inbounds i32, ptr addrspace(1) %o226, i32 1
  %c227 = icmp ult i32 %w227, 4096
  br i1 %c227, label %b228, label %b228
b228:
  %s228 = add i32 %w227, %seed
  %x228 = and i32 %s228, 255
  %q228 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x228
  %w228 = load i32, ptr %q228, align 4
  store i32 %w228, ptr addrspace(1) %o227, align 4
  %o228 = getelementptr inbounds i32, ptr addrspace(1) %o227, i32 1
  %c228 = icmp ult i32 %w228, 4096
  br i1 %c228, label %b229, label %b229
b229:
  %s229 = add i32 %w228, %seed
  %x229 = and i32 %s229, 255
  %q229 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x229
  %w229 = load i32, ptr %q229, align 4
  store i32 %w229, ptr addrspace(1) %o228, align 4
  %o229 = getelementptr inbounds i32, ptr addrspace(1) %o228, i32 1
  %c229 = icmp ult i32 %w229, 4096
  br i1 %c229, label %b230, label %b230
b230:
  %s230 = add i32 %w229, %seed
  %x230 = and i32 %s230, 255
  %q230 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x230
  %w230 = load i32, ptr %q230, align 4
  store i32 %w230, ptr addrspace(1) %o229, align 4
  %o230 = getelementptr inbounds i32, ptr addrspace(1) %o229, i32 1
  %c230 = icmp ult i32 %w230, 4096
  br i1 %c230, label %b231, label %b231
b231:
  %s231 = add i32 %w230, %seed
  %x231 = and i32 %s231, 255
  %q231 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x231
  %w231 = load i32, ptr %q231, align 4
  store i32 %w231, ptr addrspace(1) %o230, align 4
  %o231 = getelementptr inbounds i32, ptr addrspace(1) %o230, i32 1
  %c231 = icmp ult i32 %w231, 4096
  br i1 %c231, label %b232, label %b232
b232:
  %s232 = add i32 %w231, %seed
  %x232 = and i32 %s232, 255
  %q232 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x232
  %w232 = load i32, ptr %q232, align 4
  store i32 %w232, ptr addrspace(1) %o231, align 4
  %o232 = getelementptr inbounds i32, ptr addrspace(1) %o231, i32 1
  %c232 = icmp ult i32 %w232, 4096
  br i1 %c232, label %b233, label %b233
b233:
  %s233 = add i32 %w232, %seed
  %x233 = and i32 %s233, 255
  %q233 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x233
  %w233 = load i32, ptr %q233, align 4
  store i32 %w233, ptr addrspace(1) %o232, align 4
  %o233 = getelementptr inbounds i32, ptr addrspace(1) %o232, i32 1
  %c233 = icmp ult i32 %w233, 4096
  br i1 %c233, label %b234, label %b234
b234:
  %s234 = add i32 %w233, %seed
  %x234 = and i32 %s234, 255
  %q234 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x234
  %w234 = load i32, ptr %q234, align 4
  store i32 %w234, ptr addrspace(1) %o233, align 4
  %o234 = getelementptr inbounds i32, ptr addrspace(1) %o233, i32 1
  %c234 = icmp ult i32 %w234, 4096
  br i1 %c234, label %b235, label %b235
b235:
  %s235 = add i32 %w234, %seed
  %x235 = and i32 %s235, 255
  %q235 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x235
  %w235 = load i32, ptr %q235, align 4
  store i32 %w235, ptr addrspace(1) %o234, align 4
  %o235 = getelementptr inbounds i32, ptr addrspace(1) %o234, i32 1
  %c235 = icmp ult i32 %w235, 4096
  br i1 %c235, label %b236, label %b236
b236:
  %s236 = add i32 %w235, %seed
  %x236 = and i32 %s236, 255
  %q236 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x236
  %w236 = load i32, ptr %q236, align 4
  store i32 %w236, ptr addrspace(1) %o235, align 4
  %o236 = getelementptr inbounds i32, ptr addrspace(1) %o235, i32 1
  %c236 = icmp ult i32 %w236, 4096
  br i1 %c236, label %b237, label %b237
b237:
  %s237 = add i32 %w236, %seed
  %x237 = and i32 %s237, 255
  %q237 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x237
  %w237 = load i32, ptr %q237, align 4
  store i32 %w237, ptr addrspace(1) %o236, align 4
  %o237 = getelementptr inbounds i32, ptr addrspace(1) %o236, i32 1
  %c237 = icmp ult i32 %w237, 4096
  br i1 %c237, label %b238, label %b238
b238:
  %s238 = add i32 %w237, %seed
  %x238 = and i32 %s238, 255
  %q238 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x238
  %w238 = load i32, ptr %q238, align 4
  store i32 %w238, ptr addrspace(1) %o237, align 4
  %o238 = getelementptr inbounds i32, ptr addrspace(1) %o237, i32 1
  %c238 = icmp ult i32 %w238, 4096
  br i1 %c238, label %b239, label %b239
b239:
  %s239 = add i32 %w238, %seed
  %x239 = and i32 %s239, 255
  %q239 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x239
  %w239 = load i32, ptr %q239, align 4
  store i32 %w239, ptr addrspace(1) %o238, align 4
  %o239 = getelementptr inbounds i32, ptr addrspace(1) %o238, i32 1
  %c239 = icmp ult i32 %w239, 4096
  br i1 %c239, label %b240, label %b240
b240:
  %s240 = add i32 %w239, %seed
  %x240 = and i32 %s240, 255
  %q240 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x240
  %w240 = load i32, ptr %q240, align 4
  store i32 %w240, ptr addrspace(1) %o239, align 4
  %o240 = getelementptr inbounds i32, ptr addrspace(1) %o239, i32 1
  %c240 = icmp ult i32 %w240, 4096
  br i1 %c240, label %b241, label %b241
b241:
  %s241 = add i32 %w240, %seed
  %x241 = and i32 %s241, 255
  %q241 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x241
  %w241 = load i32, ptr %q241, align 4
  store i32 %w241, ptr addrspace(1) %o240, align 4
  %o241 = getelementptr inbounds i32, ptr addrspace(1) %o240, i32 1
  %c241 = icmp ult i32 %w241, 4096
  br i1 %c241, label %b242, label %b242
b242:
  %s242 = add i32 %w241, %seed
  %x242 = and i32 %s242, 255
  %q242 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x242
  %w242 = load i32, ptr %q242, align 4
  store i32 %w242, ptr addrspace(1) %o241, align 4
  %o242 = getelementptr inbounds i32, ptr addrspace(1) %o241, i32 1
  %c242 = icmp ult i32 %w242, 4096
  br i1 %c242, label %b243, label %b243
b243:
  %s243 = add i32 %w242, %seed
  %x243 = and i32 %s243, 255
  %q243 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x243
  %w243 = load i32, ptr %q243, align 4
  store i32 %w243, ptr addrspace(1) %o242, align 4
  %o243 = getelementptr inbounds i32, ptr addrspace(1) %o242, i32 1
  %c243 = icmp ult i32 %w243, 4096
  br i1 %c243, label %b244, label %b244
b244:
  %s244 = add i32 %w243, %seed
  %x244 = and i32 %s244, 255
  %q244 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x244
  %w244 = load i32, ptr %q244, align 4
  store i32 %w244, ptr addrspace(1) %o243, align 4
  %o244 = getelementptr inbounds i32, ptr addrspace(1) %o243, i32 1
  %c244 = icmp ult i32 %w244, 4096
  br i1 %c244, label %b245, label %b245
b245:
  %s245 = add i32 %w244, %seed
  %x245 = and i32 %s245, 255
  %q245 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x245
  %w245 = load i32, ptr %q245, align 4
  store i32 %w245, ptr addrspace(1) %o244, align 4
  %o245 = getelementptr inbounds i32, ptr addrspace(1) %o244, i32 1
  %c245 = icmp ult i32 %w245, 4096
  br i1 %c245, label %b246, label %b246
b246:
  %s246 = add i32 %w245, %seed
  %x246 = and i32 %s246, 255
  %q246 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x246
  %w246 = load i32, ptr %q246, align 4
  store i32 %w246, ptr addrspace(1) %o245, align 4
  %o246 = getelementptr inbounds i32, ptr addrspace(1) %o245, i32 1
  %c246 = icmp ult i32 %w246, 4096
  br i1 %c246, label %b247, label %b247
b247:
  %s247 = add i32 %w246, %seed
  %x247 = and i32 %s247, 255
  %q247 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x247
  %w247 = load i32, ptr %q247, align 4
  store i32 %w247, ptr addrspace(1) %o246, align 4
  %o247 = getelementptr inbounds i32, ptr addrspace(1) %o246, i32 1
  %c247 = icmp ult i32 %w247, 4096
  br i1 %c247, label %b248, label %b248
b248:
  %s248 = add i32 %w247, %seed
  %x248 = and i32 %s248, 255
  %q248 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x248
  %w248 = load i32, ptr %q248, align 4
  store i32 %w248, ptr addrspace(1) %o247, align 4
  %o248 = getelementptr inbounds i32, ptr addrspace(1) %o247, i32 1
  %c248 = icmp ult i32 %w248, 4096
  br i1 %c248, label %b249, label %b249
b249:
  %s249 = add i32 %w248, %seed
  %x249 = and i32 %s249, 255
  %q249 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x249
  %w249 = load i32, ptr %q249, align 4
  store i32 %w249, ptr addrspace(1) %o248, align 4
  %o249 = getelementptr inbounds i32, ptr addrspace(1) %o248, i32 1
  %c249 = icmp ult i32 %w249, 4096
  br i1 %c249, label %b250, label %b250
b250:
  %s250 = add i32 %w249, %seed
  %x250 = and i32 %s250, 255
  %q250 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x250
  %w250 = load i32, ptr %q250, align 4
  store i32 %w250, ptr addrspace(1) %o249, align 4
  %o250 = getelementptr inbounds i32, ptr addrspace(1) %o249, i32 1
  %c250 = icmp ult i32 %w250, 4096
  br i1 %c250, label %b251, label %b251
b251:
  %s251 = add i32 %w250, %seed
  %x251 = and i32 %s251, 255
  %q251 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x251
  %w251 = load i32, ptr %q251, align 4
  store i32 %w251, ptr addrspace(1) %o250, align 4
  %o251 = getelementptr inbounds i32, ptr addrspace(1) %o250, i32 1
  %c251 = icmp ult i32 %w251, 4096
  br i1 %c251, label %b252, label %b252
b252:
  %s252 = add i32 %w251, %seed
  %x252 = and i32 %s252, 255
  %q252 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x252
  %w252 = load i32, ptr %q252, align 4
  store i32 %w252, ptr addrspace(1) %o251, align 4
  %o252 = getelementptr inbounds i32, ptr addrspace(1) %o251, i32 1
  %c252 = icmp ult i32 %w252, 4096
  br i1 %c252, label %b253, label %b253
b253:
  %s253 = add i32 %w252, %seed
  %x253 = and i32 %s253, 255
  %q253 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x253
  %w253 = load i32, ptr %q253, align 4
  store i32 %w253, ptr addrspace(1) %o252, align 4
  %o253 = getelementptr inbounds i32, ptr addrspace(1) %o252, i32 1
  %c253 = icmp ult i32 %w253, 4096
  br i1 %c253, label %b254, label %b254
b254:
  %s254 = add i32 %w253, %seed
  %x254 = and i32 %s254, 255
  %q254 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x254
  %w254 = load i32, ptr %q254, align 4
  store i32 %w254, ptr addrspace(1) %o253, align 4
  %o254 = getelementptr inbounds i32, ptr addrspace(1) %o253, i32 1
  %c254 = icmp ult i32 %w254, 4096
  br i1 %c254, label %b255, label %b255
b255:
  %s255 = add i32 %w254, %seed
  %x255 = and i32 %s255, 255
  %q255 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x255
  %w255 = load i32, ptr %q255, align 4
  store i32 %w255, ptr addrspace(1) %o254, align 4
  %o255 = getelementptr inbounds i32, ptr addrspace(1) %o254, i32 1
  %c255 = icmp ult i32 %w255, 4096
  br i1 %c255, label %b256, label %b256
b256:
  %s256 = add i32 %w255, %seed
  %x256 = and i32 %s256, 255
  %q256 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x256
  %w256 = load i32, ptr %q256, align 4
  store i32 %w256, ptr addrspace(1) %o255, align 4
  %o256 = getelementptr inbounds i32, ptr addrspace(1) %o255, i32 1
  %c256 = icmp ult i32 %w256, 4096
  br i1 %c256, label %b257, label %b257
b257:
  %s257 = add i32 %w256, %seed
  %x257 = and i32 %s257, 255
  %q257 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x257
  %w257 = load i32, ptr %q257, align 4
  store i32 %w257, ptr addrspace(1) %o256, align 4
  %o257 = getelementptr inbounds i32, ptr addrspace(1) %o256, i32 1
  %c257 = icmp ult i32 %w257, 4096
  br i1 %c257, label %b258, label %b258
b258:
  %s258 = add i32 %w257, %seed
  %x258 = and i32 %s258, 255
  %q258 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x258
  %w258 = load i32, ptr %q258, align 4
  store i32 %w258, ptr addrspace(1) %o257, align 4
  %o258 = getelementptr inbounds i32, ptr addrspace(1) %o257, i32 1
  %c258 = icmp ult i32 %w258, 4096
  br i1 %c258, label %b259, label %b259
b259:
  %s259 = add i32 %w258, %seed
  %x259 = and i32 %s259, 255
  %q259 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x259
  %w259 = load i32, ptr %q259, align 4
  store i32 %w259, ptr addrspace(1) %o258, align 4
  %o259 = getelementptr inbounds i32, ptr addrspace(1) %o258, i32 1
  %c259 = icmp ult i32 %w259, 4096
  br i1 %c259, label %b260, label %b260
b260:
  %s260 = add i32 %w259, %seed
  %x260 = and i32 %s260, 255
  %q260 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x260
  %w260 = load i32, ptr %q260, align 4
  store i32 %w260, ptr addrspace(1) %o259, align 4
  %o260 = getelementptr inbounds i32, ptr addrspace(1) %o259, i32 1
  %c260 = icmp ult i32 %w260, 4096
  br i1 %c260, label %b261, label %b261
b261:
  %s261 = add i32 %w260, %seed
  %x261 = and i32 %s261, 255
  %q261 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x261
  %w261 = load i32, ptr %q261, align 4
  store i32 %w261, ptr addrspace(1) %o260, align 4
  %o261 = getelementptr inbounds i32, ptr addrspace(1) %o260, i32 1
  %c261 = icmp ult i32 %w261, 4096
  br i1 %c261, label %b262, label %b262
b262:
  %s262 = add i32 %w261, %seed
  %x262 = and i32 %s262, 255
  %q262 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x262
  %w262 = load i32, ptr %q262, align 4
  store i32 %w262, ptr addrspace(1) %o261, align 4
  %o262 = getelementptr inbounds i32, ptr addrspace(1) %o261, i32 1
  %c262 = icmp ult i32 %w262, 4096
  br i1 %c262, label %b263, label %b263
b263:
  %s263 = add i32 %w262, %seed
  %x263 = and i32 %s263, 255
  %q263 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x263
  %w263 = load i32, ptr %q263, align 4
  store i32 %w263, ptr addrspace(1) %o262, align 4
  %o263 = getelementptr inbounds i32, ptr addrspace(1) %o262, i32 1
  %c263 = icmp ult i32 %w263, 4096
  br i1 %c263, label %b264, label %b264
b264:
  %s264 = add i32 %w263, %seed
  %x264 = and i32 %s264, 255
  %q264 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x264
  %w264 = load i32, ptr %q264, align 4
  store i32 %w264, ptr addrspace(1) %o263, align 4
  %o264 = getelementptr inbounds i32, ptr addrspace(1) %o263, i32 1
  %c264 = icmp ult i32 %w264, 4096
  br i1 %c264, label %b265, label %b265
b265:
  %s265 = add i32 %w264, %seed
  %x265 = and i32 %s265, 255
  %q265 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x265
  %w265 = load i32, ptr %q265, align 4
  store i32 %w265, ptr addrspace(1) %o264, align 4
  %o265 = getelementptr inbounds i32, ptr addrspace(1) %o264, i32 1
  %c265 = icmp ult i32 %w265, 4096
  br i1 %c265, label %b266, label %b266
b266:
  %s266 = add i32 %w265, %seed
  %x266 = and i32 %s266, 255
  %q266 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x266
  %w266 = load i32, ptr %q266, align 4
  store i32 %w266, ptr addrspace(1) %o265, align 4
  %o266 = getelementptr inbounds i32, ptr addrspace(1) %o265, i32 1
  %c266 = icmp ult i32 %w266, 4096
  br i1 %c266, label %b267, label %b267
b267:
  %s267 = add i32 %w266, %seed
  %x267 = and i32 %s267, 255
  %q267 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x267
  %w267 = load i32, ptr %q267, align 4
  store i32 %w267, ptr addrspace(1) %o266, align 4
  %o267 = getelementptr inbounds i32, ptr addrspace(1) %o266, i32 1
  %c267 = icmp ult i32 %w267, 4096
  br i1 %c267, label %b268, label %b268
b268:
  %s268 = add i32 %w267, %seed
  %x268 = and i32 %s268, 255
  %q268 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x268
  %w268 = load i32, ptr %q268, align 4
  store i32 %w268, ptr addrspace(1) %o267, align 4
  %o268 = getelementptr inbounds i32, ptr addrspace(1) %o267, i32 1
  %c268 = icmp ult i32 %w268, 4096
  br i1 %c268, label %b269, label %b269
b269:
  %s269 = add i32 %w268, %seed
  %x269 = and i32 %s269, 255
  %q269 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x269
  %w269 = load i32, ptr %q269, align 4
  store i32 %w269, ptr addrspace(1) %o268, align 4
  %o269 = getelementptr inbounds i32, ptr addrspace(1) %o268, i32 1
  %c269 = icmp ult i32 %w269, 4096
  br i1 %c269, label %b270, label %b270
b270:
  %s270 = add i32 %w269, %seed
  %x270 = and i32 %s270, 255
  %q270 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x270
  %w270 = load i32, ptr %q270, align 4
  store i32 %w270, ptr addrspace(1) %o269, align 4
  %o270 = getelementptr inbounds i32, ptr addrspace(1) %o269, i32 1
  %c270 = icmp ult i32 %w270, 4096
  br i1 %c270, label %b271, label %b271
b271:
  %s271 = add i32 %w270, %seed
  %x271 = and i32 %s271, 255
  %q271 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x271
  %w271 = load i32, ptr %q271, align 4
  store i32 %w271, ptr addrspace(1) %o270, align 4
  %o271 = getelementptr inbounds i32, ptr addrspace(1) %o270, i32 1
  %c271 = icmp ult i32 %w271, 4096
  br i1 %c271, label %b272, label %b272
b272:
  %s272 = add i32 %w271, %seed
  %x272 = and i32 %s272, 255
  %q272 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x272
  %w272 = load i32, ptr %q272, align 4
  store i32 %w272, ptr addrspace(1) %o271, align 4
  %o272 = getelementptr inbounds i32, ptr addrspace(1) %o271, i32 1
  %c272 = icmp ult i32 %w272, 4096
  br i1 %c272, label %b273, label %b273
b273:
  %s273 = add i32 %w272, %seed
  %x273 = and i32 %s273, 255
  %q273 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x273
  %w273 = load i32, ptr %q273, align 4
  store i32 %w273, ptr addrspace(1) %o272, align 4
  %o273 = getelementptr inbounds i32, ptr addrspace(1) %o272, i32 1
  %c273 = icmp ult i32 %w273, 4096
  br i1 %c273, label %b274, label %b274
b274:
  %s274 = add i32 %w273, %seed
  %x274 = and i32 %s274, 255
  %q274 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x274
  %w274 = load i32, ptr %q274, align 4
  store i32 %w274, ptr addrspace(1) %o273, align 4
  %o274 = getelementptr inbounds i32, ptr addrspace(1) %o273, i32 1
  %c274 = icmp ult i32 %w274, 4096
  br i1 %c274, label %b275, label %b275
b275:
  %s275 = add i32 %w274, %seed
  %x275 = and i32 %s275, 255
  %q275 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x275
  %w275 = load i32, ptr %q275, align 4
  store i32 %w275, ptr addrspace(1) %o274, align 4
  %o275 = getelementptr inbounds i32, ptr addrspace(1) %o274, i32 1
  %c275 = icmp ult i32 %w275, 4096
  br i1 %c275, label %b276, label %b276
b276:
  %s276 = add i32 %w275, %seed
  %x276 = and i32 %s276, 255
  %q276 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x276
  %w276 = load i32, ptr %q276, align 4
  store i32 %w276, ptr addrspace(1) %o275, align 4
  %o276 = getelementptr inbounds i32, ptr addrspace(1) %o275, i32 1
  %c276 = icmp ult i32 %w276, 4096
  br i1 %c276, label %b277, label %b277
b277:
  %s277 = add i32 %w276, %seed
  %x277 = and i32 %s277, 255
  %q277 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x277
  %w277 = load i32, ptr %q277, align 4
  store i32 %w277, ptr addrspace(1) %o276, align 4
  %o277 = getelementptr inbounds i32, ptr addrspace(1) %o276, i32 1
  %c277 = icmp ult i32 %w277, 4096
  br i1 %c277, label %b278, label %b278
b278:
  %s278 = add i32 %w277, %seed
  %x278 = and i32 %s278, 255
  %q278 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x278
  %w278 = load i32, ptr %q278, align 4
  store i32 %w278, ptr addrspace(1) %o277, align 4
  %o278 = getelementptr inbounds i32, ptr addrspace(1) %o277, i32 1
  %c278 = icmp ult i32 %w278, 4096
  br i1 %c278, label %b279, label %b279
b279:
  %s279 = add i32 %w278, %seed
  %x279 = and i32 %s279, 255
  %q279 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x279
  %w279 = load i32, ptr %q279, align 4
  store i32 %w279, ptr addrspace(1) %o278, align 4
  %o279 = getelementptr inbounds i32, ptr addrspace(1) %o278, i32 1
  %c279 = icmp ult i32 %w279, 4096
  br i1 %c279, label %b280, label %b280
b280:
  %s280 = add i32 %w279, %seed
  %x280 = and i32 %s280, 255
  %q280 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x280
  %w280 = load i32, ptr %q280, align 4
  store i32 %w280, ptr addrspace(1) %o279, align 4
  %o280 = getelementptr inbounds i32, ptr addrspace(1) %o279, i32 1
  %c280 = icmp ult i32 %w280, 4096
  br i1 %c280, label %b281, label %b281
b281:
  %s281 = add i32 %w280, %seed
  %x281 = and i32 %s281, 255
  %q281 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x281
  %w281 = load i32, ptr %q281, align 4
  store i32 %w281, ptr addrspace(1) %o280, align 4
  %o281 = getelementptr inbounds i32, ptr addrspace(1) %o280, i32 1
  %c281 = icmp ult i32 %w281, 4096
  br i1 %c281, label %b282, label %b282
b282:
  %s282 = add i32 %w281, %seed
  %x282 = and i32 %s282, 255
  %q282 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x282
  %w282 = load i32, ptr %q282, align 4
  store i32 %w282, ptr addrspace(1) %o281, align 4
  %o282 = getelementptr inbounds i32, ptr addrspace(1) %o281, i32 1
  %c282 = icmp ult i32 %w282, 4096
  br i1 %c282, label %b283, label %b283
b283:
  %s283 = add i32 %w282, %seed
  %x283 = and i32 %s283, 255
  %q283 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x283
  %w283 = load i32, ptr %q283, align 4
  store i32 %w283, ptr addrspace(1) %o282, align 4
  %o283 = getelementptr inbounds i32, ptr addrspace(1) %o282, i32 1
  %c283 = icmp ult i32 %w283, 4096
  br i1 %c283, label %b284, label %b284
b284:
  %s284 = add i32 %w283, %seed
  %x284 = and i32 %s284, 255
  %q284 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x284
  %w284 = load i32, ptr %q284, align 4
  store i32 %w284, ptr addrspace(1) %o283, align 4
  %o284 = getelementptr inbounds i32, ptr addrspace(1) %o283, i32 1
  %c284 = icmp ult i32 %w284, 4096
  br i1 %c284, label %b285, label %b285
b285:
  %s285 = add i32 %w284, %seed
  %x285 = and i32 %s285, 255
  %q285 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x285
  %w285 = load i32, ptr %q285, align 4
  store i32 %w285, ptr addrspace(1) %o284, align 4
  %o285 = getelementptr inbounds i32, ptr addrspace(1) %o284, i32 1
  %c285 = icmp ult i32 %w285, 4096
  br i1 %c285, label %b286, label %b286
b286:
  %s286 = add i32 %w285, %seed
  %x286 = and i32 %s286, 255
  %q286 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x286
  %w286 = load i32, ptr %q286, align 4
  store i32 %w286, ptr addrspace(1) %o285, align 4
  %o286 = getelementptr inbounds i32, ptr addrspace(1) %o285, i32 1
  %c286 = icmp ult i32 %w286, 4096
  br i1 %c286, label %b287, label %b287
b287:
  %s287 = add i32 %w286, %seed
  %x287 = and i32 %s287, 255
  %q287 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x287
  %w287 = load i32, ptr %q287, align 4
  store i32 %w287, ptr addrspace(1) %o286, align 4
  %o287 = getelementptr inbounds i32, ptr addrspace(1) %o286, i32 1
  %c287 = icmp ult i32 %w287, 4096
  br i1 %c287, label %b288, label %b288
b288:
  %s288 = add i32 %w287, %seed
  %x288 = and i32 %s288, 255
  %q288 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x288
  %w288 = load i32, ptr %q288, align 4
  store i32 %w288, ptr addrspace(1) %o287, align 4
  %o288 = getelementptr inbounds i32, ptr addrspace(1) %o287, i32 1
  %c288 = icmp ult i32 %w288, 4096
  br i1 %c288, label %b289, label %b289
b289:
  %s289 = add i32 %w288, %seed
  %x289 = and i32 %s289, 255
  %q289 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x289
  %w289 = load i32, ptr %q289, align 4
  store i32 %w289, ptr addrspace(1) %o288, align 4
  %o289 = getelementptr inbounds i32, ptr addrspace(1) %o288, i32 1
  %c289 = icmp ult i32 %w289, 4096
  br i1 %c289, label %b290, label %b290
b290:
  %s290 = add i32 %w289, %seed
  %x290 = and i32 %s290, 255
  %q290 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x290
  %w290 = load i32, ptr %q290, align 4
  store i32 %w290, ptr addrspace(1) %o289, align 4
  %o290 = getelementptr inbounds i32, ptr addrspace(1) %o289, i32 1
  %c290 = icmp ult i32 %w290, 4096
  br i1 %c290, label %b291, label %b291
b291:
  %s291 = add i32 %w290, %seed
  %x291 = and i32 %s291, 255
  %q291 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x291
  %w291 = load i32, ptr %q291, align 4
  store i32 %w291, ptr addrspace(1) %o290, align 4
  %o291 = getelementptr inbounds i32, ptr addrspace(1) %o290, i32 1
  %c291 = icmp ult i32 %w291, 4096
  br i1 %c291, label %b292, label %b292
b292:
  %s292 = add i32 %w291, %seed
  %x292 = and i32 %s292, 255
  %q292 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x292
  %w292 = load i32, ptr %q292, align 4
  store i32 %w292, ptr addrspace(1) %o291, align 4
  %o292 = getelementptr inbounds i32, ptr addrspace(1) %o291, i32 1
  %c292 = icmp ult i32 %w292, 4096
  br i1 %c292, label %b293, label %b293
b293:
  %s293 = add i32 %w292, %seed
  %x293 = and i32 %s293, 255
  %q293 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x293
  %w293 = load i32, ptr %q293, align 4
  store i32 %w293, ptr addrspace(1) %o292, align 4
  %o293 = getelementptr inbounds i32, ptr addrspace(1) %o292, i32 1
  %c293 = icmp ult i32 %w293, 4096
  br i1 %c293, label %b294, label %b294
b294:
  %s294 = add i32 %w293, %seed
  %x294 = and i32 %s294, 255
  %q294 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x294
  %w294 = load i32, ptr %q294, align 4
  store i32 %w294, ptr addrspace(1) %o293, align 4
  %o294 = getelementptr inbounds i32, ptr addrspace(1) %o293, i32 1
  %c294 = icmp ult i32 %w294, 4096
  br i1 %c294, label %b295, label %b295
b295:
  %s295 = add i32 %w294, %seed
  %x295 = and i32 %s295, 255
  %q295 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x295
  %w295 = load i32, ptr %q295, align 4
  store i32 %w295, ptr addrspace(1) %o294, align 4
  %o295 = getelementptr inbounds i32, ptr addrspace(1) %o294, i32 1
  %c295 = icmp ult i32 %w295, 4096
  br i1 %c295, label %b296, label %b296
b296:
  %s296 = add i32 %w295, %seed
  %x296 = and i32 %s296, 255
  %q296 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x296
  %w296 = load i32, ptr %q296, align 4
  store i32 %w296, ptr addrspace(1) %o295, align 4
  %o296 = getelementptr inbounds i32, ptr addrspace(1) %o295, i32 1
  %c296 = icmp ult i32 %w296, 4096
  br i1 %c296, label %b297, label %b297
b297:
  %s297 = add i32 %w296, %seed
  %x297 = and i32 %s297, 255
  %q297 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x297
  %w297 = load i32, ptr %q297, align 4
  store i32 %w297, ptr addrspace(1) %o296, align 4
  %o297 = getelementptr inbounds i32, ptr addrspace(1) %o296, i32 1
  %c297 = icmp ult i32 %w297, 4096
  br i1 %c297, label %b298, label %b298
b298:
  %s298 = add i32 %w297, %seed
  %x298 = and i32 %s298, 255
  %q298 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x298
  %w298 = load i32, ptr %q298, align 4
  store i32 %w298, ptr addrspace(1) %o297, align 4
  %o298 = getelementptr inbounds i32, ptr addrspace(1) %o297, i32 1
  %c298 = icmp ult i32 %w298, 4096
  br i1 %c298, label %b299, label %b299
b299:
  %s299 = add i32 %w298, %seed
  %x299 = and i32 %s299, 255
  %q299 = getelementptr inbounds [256 x i32], ptr %arr, i32 0, i32 %x299
  %w299 = load i32, ptr %q299, align 4
  store i32 %w299, ptr addrspace(1) %o298, align 4
  %o299 = getelementptr inbounds i32, ptr addrspace(1) %o298, i32 1
  %c299 = icmp ult i32 %w299, 4096
  br i1 %c299, label %tail, label %tail
tail:
  ret void
}
