# 01. SnapMetal 单层原生架构设计

## 1. 为什么放弃多层转译路线

在 Xiaomi 14 (`houji` / iOS 27 `24A446` / `1200×2670 @ 3×`) 实测控制中心（Liquid Glass）发现：
- 原生 CoreAnimation 每帧约产生 **110–123 个独立 Render Pass**、**~333–346 次 Draw**；
- 在多层转译链路（ObjC++ → Rust `metal2vulkan-runtime` → Vulkan Turnip）下：
  1. **每次 Draw / Pass 状态重放成本极高**：单帧 `native-metal-en` 占用 `38.6 ms`（单 draw ~51 µs、单 pass ~150 µs）；
  2. **Memoryless 语义错配**：Vulkan 无直接等价的 `MTLStorageModeMemoryless` 动态内联写语义，旧 runtime 遇到了 **~100% (`6227 / 6227`) 的 `inline_memoryless_write_split`**，把每个单 draw pass 强拆成 2 个 Vulkan pass 并破坏 Adreno tile-local 执行；
  3. **两次重型 IR 翻译丢失硬件特性**：Metal AIR → SPIR-V → NIR → IR3 需要跨两套精度和同步模型，难以自由发挥 Adreno 750 原生 `hrN` FP16、FS tex prefetch、UBWC 4.0、GMEM Framebuffer Fetch 与 preamble 常量加载。

---

## 2. SnapMetal 单层设计哲学

SnapMetal 让用户态驱动直接成为 **Metal → Adreno 750 GPU 的直通大脑**：

1. **直接响应 Metal 对象模型，零虚设中间抽象**：
   - `MTLBuffer` = GPUVA 映射到 KMD BO + CPU 指针（`writeback/coherent` 按 `MTLStorageMode` 决策）；
   - `MTLTexture` = `fdl`/A750 原生硬件内存布局（线性 unpadded 兼容 IOSurface + 宏块 tiled / UBWC 4.0）+ 64-byte TPL1 TexConst 描述符；
   - `MTLRenderCommandEncoder` = 直接把 PM4 (`PKT4`/`PKT7`) 写入当前 `MTLCommandBuffer` 所属的预分配 `IB` 页内存；
   - `MTLComputeCommandEncoder` = 直接写 `CP_EXEC_CS` / HLSQ 常量与 dispatch 描述。
2. **无锁、零堆分配、增量脏位状态机（`MetalRenderStateTracker`）**：
   - 每个 `MTLRenderCommandEncoder` 持有固定数组与 32 位 `dirty_mask`；
   - 连续调用 `setFragmentBuffer:` / `setFragmentTexture:` / `setScissorRect:` 只置脏位与更新槽位值（~数纳秒），仅在 `drawPrimitives:` / `drawIndexedPrimitives:` 时**一次性扫描脏位**，把变化的部分以 `CP_PKT4`（紧致寄存器写入）或 `CP_LOAD_STATE6_*` 刷入 IB。
   - **目标 CPU 开销**：单 Draw `< 2 µs`、单 Pass `< 5 µs`（控制中心 123 pass / 346 draw 合计 `< 1.5 ms` CPU）。
3. **Metal 原生 GMEM 规划器（彻底根除 Pass Split）**：
   - 在 `[MTLCommandBuffer renderCommandEncoderWithDescriptor:]` 创建瞬间，所有附件的 `StorageMode`、`LoadAction`、`StoreAction`、`PixelFormat` 已全部已知；
   - `MTLStorageModeMemoryless` 附件**只占用片上 3 MiB GMEM 槽位**，不分配物理 DRAM、不插 `RM6_BIN_RESOLVE`、不重开 Pass；
   - 同一 pass 内的 Apple `[[color(n)]]` Framebuffer Fetch（Liquid Glass 混合关键）直接对应 Adreno GMEM 同 tile 驻留读取或 `TPL1` tile 采样，消除 DRAM 往返带宽与发热。
4. **直通式 `AIR → SnapIR → IR3` 编译器**：
   - 使用 LLVM Bitcode 解析器直接读取 Apple `.metallib` / `.air`；
   - 原生将 `half` / `_lph` 操作降阶到 Adreno 750 `hrN` 半精度寄存器与双倍吞吐 ALU；
   - 通过 KMD GPUVA + `CP_MEM_WRITE` / `CP_LOAD_STATE6` 直接绑定常量与纹理描述符。
5. **物理对齐 Xiaomi 14 (`houji`)**：
   - 针对 `1200×2670`（`2670 % 4 == 2`）IOSurface 线性缓冲，强制采用 unpadded linear layout（禁止强制 `align(nblocksy, 4)` 造成的 shadow-copy 炸弹）；
   - 通过 `NativeAdrenoABI.h`（`open_type=0x4147`, `NativeAdrenoAbiVersion=2`）`BoImport` 零拷贝钉住 IOSurface 页面。
