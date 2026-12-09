# 04. Xiaomi 14 (`houji`) NativeAdreno KMD ABI v2 规范

SnapMetal 在用户态直接通过 IOKit `IOAcceleratorES`（服务名 `IOAcceleratorES`，`IOServiceOpen` type `0x4147`）与 `houji` 内核驱动通信，**字节级兼容已上机验证的 `NativeAdrenoABI.h`（`NativeAdrenoAbiVersion = 2`）**，不依赖 `libdrm` 或任何 Vulkan loader。

---

## 1. 服务连接与 Method Selectors

- IOKit 服务匹配：`IOServiceMatching("IOAcceleratorES")`，打开类型 `0x4147`。
- Method 编号（共 18 个，必须严格检查结构体字节大小，全部小端 ARM64）：

| Selector | 枚举名 | 输入结构体 (字节) | 输出结构体 (字节) |
|---|---|---|---|
| `1` | `NativeAdrenoMethodQuery` | — | `NativeAdrenoAbiParams` (24 B) |
| `2` | `NativeAdrenoMethodBoAlloc` | `NativeAdrenoAbiBoAlloc` (16 B) | `NativeAdrenoAbiBoAllocReply` (8 B) |
| `3` | `NativeAdrenoMethodBoMap` | `NativeAdrenoAbiBoMap` (32 B) | `NativeAdrenoAbiBoMapReply` (8 B) |
| `4` | `NativeAdrenoMethodBoFree` | `NativeAdrenoAbiBoFree` (8 B) | — |
| `5` | `NativeAdrenoMethodSubmit` | `NativeAdrenoAbiSubmit` (`32 + 24*128 = 3104` B) | `NativeAdrenoAbiSubmitReply` (8 B) |
| `6` | `NativeAdrenoMethodWaitFence` | `NativeAdrenoAbiWaitFence` (16 B) | — |
| `7` | `NativeAdrenoMethodGetTimestamp` | — | `NativeAdrenoAbiTimestamp` (8 B) |
| `8` | `NativeAdrenoMethodGetStatus` | — | `NativeAdrenoAbiStatus` (16 B) |
| `9` | `NativeAdrenoMethodSetMetadata` | `NativeAdrenoAbiMetadata` (80 B) | — |
| `10` | `NativeAdrenoMethodGetMetadata` | `NativeAdrenoAbiMetadata` (80 B) | `NativeAdrenoAbiMetadata` (80 B) |
| `11` | `NativeAdrenoMethodCreateQueue` | `NativeAdrenoAbiQueue` (8 B) | `NativeAdrenoAbiQueueReply` (8 B) |
| `12` | `NativeAdrenoMethodCloseQueue` | `NativeAdrenoAbiQueue` (8 B) | — |
| `13` | `NativeAdrenoMethodBoCpuMap` | `NativeAdrenoAbiBoCpuMap` (8 B) | `NativeAdrenoAbiBoCpuMapReply` (16 B) |
| `14` | `NativeAdrenoMethodBoCpuUnmap` | `NativeAdrenoAbiBoCpuUnmap` (16 B) | — |
| `15` | `NativeAdrenoMethodGetDeviceInfo` | — | `NativeAdrenoAbiDeviceInfo` (64 B) |
| `16` | `NativeAdrenoMethodBoImport` | `NativeAdrenoAbiBoImport` (16 B) | `NativeAdrenoAbiBoAllocReply` (8 B) |
| `17` | `NativeAdrenoMethodSetPriority` | `NativeAdrenoAbiPriority` (8 B) | — |
| `18` | `NativeAdrenoMethodNote` | `NativeAdrenoAbiNote` (128 B) | — |

---

## 2. 关键内存与提交流程语义

1. **客户端自主 GPUVA 管理（`NativeAdrenoDeviceClientIova = 1`）**：
   - `GetDeviceInfo` 返回 `va_start`、`va_size`、`gmem_base`、`gmem_bytes`、`uche_trap_base`、`ubwc_version`、`highest_bank_bit`、`ubwc_swizzle`、`macrotile_mode`。
   - 用户态 `GpuVaAllocator` 直接在 `[va_start, va_start + va_size)` 中以 4 KiB 粒度分配并 `BoMap` GPU 虚拟地址，支持把多条 IB、Descriptor Heap、Shader Code 各自长期驻留在一个连续 VA 上，避免每帧重新绑定或重定位。
2. **零拷贝 IOSurface 导入（`BoImport`）**：
   - `BoImport` 将调用进程的虚拟内存页 `[address, address + bytes)` 钉住并返回 BO handle。
   - **Cache 一致性约定**：被导入页面保留调用方的 CPU cache 映射，GPU 侧映射为非缓存（non-cacheable）；因此上传到 GPU 前若写过 CPU 缓存需 clean DCache，GPU 写回后 CPU 读取前需 invalidate DCache。
   - 自有分配 BO 若返回 `NativeAdrenoParamsOwnedCoherent`（flag `2`），则 CPU 与 GPU 共用 Write-Back Inner-Shareable IO 一致性。
3. **Batch 提交（`NativeAdrenoMethodSubmit`）**：
   - 单次 Submit 最多打包 `128` 个 `NativeAdrenoAbiSubmitBuffer`（每个包含 `handle, iova, bytes`，`bytes` 为 4 字节对齐）；
   - `wait_fence` 允许在内核端串行化跨提交依赖；
   - 返回单调非零 CP Timestamp `fence`，`WaitFence` 最长可按 `100 ms` 切片等待（内核由中断唤醒）。
