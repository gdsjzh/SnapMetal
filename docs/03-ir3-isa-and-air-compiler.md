# 03. Adreno IR3 ISA 与 Apple Metal AIR 直编架构

SnapMetal 不经由 SPIR-V，目标是将 Apple Metal **AIR** 直接解析并降阶为 **SnapIR → A750 IR3 机器码**。

---

## 1. Apple Metal AIR（Apple Intermediate Representation）技术事实

- **容器与字节码格式**：`.metallib` 封装了一个或多个 LLVM Bitcode 模块（`air64-apple-ios*` / `air64-apple-macosx*`），可使用 LLVM Bitcode Reader 直接反序列化为 Typed IR。
- **核心特征**：
  - 入口元数据：`!air.vertex` / `!air.fragment` / `!air.kernel`、以及 `!air.compile_options`（含 `air.compile.fast_math_enable`）；
  - 函数参数/返回值绑定：通过元数据描述 `stage_in`、`buffer(n)`、`texture(n)`、`sampler(n)`、`[[color(n)]]`（Framebuffer Fetch）、`[[position]]`；
  - 硬件内建函数：`llvm.air.sample_texture_2d.*`、`llvm.air.read_texture_2d.*`、`llvm.air.write_texture_2d.*`、`llvm.air.fast_*`、`llvm.air.simd_*`、`llvm.air.atomic.*`。
- **iOS 27 控制中心（Liquid Glass）实测重负载特征**：
  - `FG0..FG9` 最热点片元着色器绝大多数以 `_lph` / `A3Xhf` 为特征（`half` 半精度浮点为主、`1200×2670` 全屏或 `256×256` 模糊降采样、带 `fast-math`）；
  - 重点入口示例：`glass_background_sdf_cr_lph`、`TimgBvcmA3Xhf_Ialp`、`TimgA3Xhf_Ialp`、`TimgA3Xhfn_Isrc`、`TdkfBvcmA3Xhf_Iscd`、`variable_blur_downsample_*`。

---

## 2. Adreno `ir3` ISA 标量架构要点（核对自 `src/freedreno/isa/ir3*.xml`）

每条 `ir3` 指令固定为 **64-bit (`uint64_t`)**：
- Bits `[63:61]` 为指令类别 **Category 0–7**：
  - **`cat0` (`000`)**：控制流与同步 —— `nop` (`OPC=0000`), `jump` (`0010`), `call` (`0011`), `ret` (`0100`), `kill` (`0101`), `end` (`0110`), `emit` (`0111`), `cut` (`1000`), `shpe` (`OPC=1000, OPC_HI[0]=1`), `predt`/`predf`/`prede`。
  - **`cat1`**：数据搬运与类型转换 —— `mov`, `cov`（含 `f16↔f32↔s16↔u32`）。
  - **`cat2`**：2 源标量 ALU —— `add.f` / `mul.f` / `min.f` / `max.f` / `cmps.f` / `and.b` / `shl.b`（原生支持半精度 `hrN` 与全精度 `rN`）。
  - **`cat3`**：3 源熔加 ALU —— `mad.f16` / `mad.f32` / `sel.b16` / `sel.b32`（`mad.f16` 是液态玻璃颜色混合核心）。
  - **`cat4`**：超越函数 EFU —— `rcp`, `rsq`, `log2`, `exp2`, `sin`, `cos`, `sqrt`。
  - **`cat5`**：纹理采样与图像取数 —— `sam`, `sam.b` (bindless), `isam`, `gather4`。
  - **`cat6`**：通用内存 / 共享内存 / 原子操作 —— `ldg`, `stg`, `ldl`, `stl`, `ldgb`, `stgb`, `ldc.k`（常量加载进 preamble）。
  - **`cat7`**：屏障 —— `bar`, `fence`。

### 关键硬件细节（直编决定性能的三件事）
1. **原生 FP16 (`hr0..hr47`)**：
   - Adreno 750 对半精度拥有 **2× ALU 吞吐** 与减半的寄存器文件占用（直接提高 wave occupancy）；
   - 无需像 Vulkan/SPIR-V 那样为了合成测例的 `denorm preserve` 强行把 `half` 退回 `f32 + f2f16`。只要 Metal 着色器类型为 `half`（且 UI 颜色通道下 FTZ 与硬件行为一致），直出 `mad.f16` / `add.f` (`half`) / `sam.f16` 到 `hrN`。
2. **显式软件调度与同步位（`ir3` 无硬件互锁）**：
   - ALU 等待周期需插入 `(rptN)` 或 `nop`；
   - `cat4`/`cat5`/`cat6` 等长延迟指令消费点前必须标 `(sy)`（等待纹理/内存）或 `(ss)`（等待 SFU/EFU），分支合流处标 `(jp)`。
3. **A750 Preamble 着色器 (`shpe`) + Bindless 描述符**：
   - `a7xx_gen3` 支持 `load_shader_consts_via_preamble = True` 与 `load_inline_uniforms_via_preamble_ldgk = True`，把不随像素变化的 Metal buffer 常量预先装入常量寄存器 `cN`，片元主循环零冗余标量读取。

---

## 3. `AIR → SnapIR → IR3` 编译器设计（M2 里程碑实现）

```text
LLVM Bitcode (.metallib / .air)
  │  (LLVM 23 BitcodeReader, 复用环境 /opt/homebrew/opt/llvm)
  ▼
AIR 解码与绑定提取 (提取 buffer/texture/sampler 槽位表 & stage_in & color fetch)
  │
  ▼
SnapIR (SSA 标量化 + 原生 half/float 类型保留 + Preamble 常量提升)
  │
  ▼
IR3 Lowering + 寄存器分配 (rN/hrN 图着色, 控制流 RA) + 流水线危险/Sync 调度 ((sy)/(ss))
  │
  ▼
64-bit IR3 机器码 + HLSQ/SP 硬件状态字 (通过 CP_LOAD_STATE6 直写 GPUVA)
```
