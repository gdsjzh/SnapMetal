# 02. Adreno 750 (`FD750`, `a7xx_gen3`) 硬件与 PM4 规范

本规范参数全部核对自 Mesa Freedreno `freedreno_devices.py`、`adreno_pm4.xml`、`a6xx.xml`、`freedreno_pm4.h` 以及公开技术资料。

---

## 1. 核心硬件规格（`chip_id = 0x43051401`）

| 参数 | 数值 | 说明 / 驱动约束 |
|---|---|---|
| Architecture | `CHIP.A7XX` / `a7xx_gen3` | Adreno 750 (Snapdragon 8 Gen 3, `houji`) |
| `chip_id` | `0x43051401` | KMD `NativeAdrenoAbiDeviceInfo::chip_id` |
| **GMEM 容量** | **3 MiB** (`3,145,728` bytes) | 片上 Tile 内存；需为 CCU 预留片上缓存分片 |
| `num_ccu` | `6` | Color Cache Unit 数量（影响对称分块与 cache fraction） |
| `gmem_ccu_color_cache_fraction` | `1/8` (`EIGHTH`) | GMEM 渲染期间保留给 CCU 的片上空间比例 |
| `sysmem_per_ccu_color_cache_size` | `64 KiB` / CCU | Sysmem 模式每 CCU 颜色缓存 |
| `sysmem_per_ccu_depth_cache_size` | `256 KiB` / CCU | 每 CCU 深度缓存 |
| `tile_align_w × tile_align_h` | **`96 × 32`** | GMEM Bin 宽高必须按 `96 × 32` 像素对齐 |
| `tile_max_w × tile_max_h` | **`2016 × 2032`** | 单个 Bin 最大宽高 |
| `num_vsc_pipes` | `32` | Visibility Stream Pipe 数量（Binning Pass 可见性位图） |
| `cs_shared_mem_size` | `32 KiB` | Compute Shader Threadgroup 共享内存上限 |
| `wave_granularity` | `2` | Wave 分配粒度 |
| `fibers_per_sp` | `128 * 2 * 16 = 4096` | 单 SP 并发 Fiber 上限 |
| `reg_size_vec4` | `96` | 可用全精度 vec4 寄存器文件尺度 |
| `instr_cache_size` | `127` | 指令缓存块数上限（128 会挂死） |
| `max_draw_states` | `64` | `CP_SET_DRAW_STATE` 硬件最大组数 |
| `sysmem_vpc_attr_buf_size` | `0x20000` (128 KiB) | Sysmem 模式 VPC 属性缓冲 |
| `gmem_vpc_attr_buf_size` | `0xc000` (48 KiB) | GMEM 模式 VPC 属性缓冲 |
| `highest_bank_bit` | `16` | DRAM / UBWC 最高 Bank 位（需与 KMD `DeviceInfo` 一致） |
| **UBWC** | **UBWC 4.0** (`ubwc_version = 4`) | 支持全格式 UBWC 与 UAV UBWC，须遵守 `ubwc_coherency_quirk` |

### Xiaomi 14 显示与线性内存特殊规则
- 面板 canvas：`1200 × 2670 @ 3x`；
- 因为 `2670 % 4 == 2`，凡从外部 `IOSurface` 零拷贝导入（`BoImport`）的线性纹理/附件，必须按 **unpadded linear layout** 处理：禁止把 `nblocksy` 强制向上对齐到 `4` 的倍数或放大 `layer_size`，否则会导致表面尺寸不匹配与被迫 shadow copy。

---

## 2. A750 Magic Registers（Context / Preamble 初始化必需）

每个新 GPU 上下文或主 IB 初始化（Preamble）必须按 `FD750` 目录写入这批关键 Chicken Bits 与架构寄存器（其中 `RB_DBG_ECO_CNTL = 0x1` 是区分前代的要点）：

- `RB_DBG_ECO_CNTL = 0x00000001`（blit 同值）
- `RB_RBP_CNTL = 0x00000000`
- `UCHE_CACHE_WAYS = 0x00000000`
- `A7XX_UCHE_UNKNOWN_0E10 = 0x00000000`, `A7XX_UCHE_UNKNOWN_0E11 = 0x00000080`, `UCHE_UNKNOWN_0E12 = 0x40000000`
- `SP_CHICKEN_BITS = 0x10000400`, `SP_CHICKEN_BITS_1 = 0x00400000`, `SP_CHICKEN_BITS_2 = 0x00431800`, `SP_CHICKEN_BITS_3 = 0x00800000`
- `SP_DBG_ECO_CNTL = 0x10000000`, `SP_HLSQ_TIMEOUT_THRESHOLD_DP = 0x00000080`
- `PC_MODE_CNTL = 0x00003f1f`, `PC_DBG_ECO_CNTL = 0x00100000`, `A7XX_PC_UNKNOWN_9E24 = 0x01585600`
- `VFD_DBG_ECO_CNTL = 0x00008000`
- `GRAS_DBG_ECO_CNTL = 0x00004800`, `GRAS_ROTATION_CNTL = 0x00000000`
- `RB_CCU_DBG_ECO_CNTL = 0x02082000`, `RB_LRZ_CNTL2 = 0x00000000`
- `TPL1_DBG_ECO_CNTL = 0x11100000`, `VPC_DBG_ECO_CNTL = 0x02000000`, `VPC_FLATSHADE_MODE_CNTL = 0x00000001`

> **安全边界**：Adreno 750 存在受 KGSL / 固件保护的只写限制寄存器区间（如 `8E79` 等），不得写入未在 `FD750` 列表证实的受保护调试寄存器。

---

## 3. PM4 数据包头编码格式（SQE 硬件直接解析）

Adreno A5xx+ / A750 命令流使用带 **奇校验位（Odd Parity）** 的 `TYPE4` 与 `TYPE7` 数据包：

```c
// Odd parity bit (matching freedreno_pm4.h)
uint32_t pm4_odd_parity_bit(uint32_t val) {
    val ^= val >> 16;
    val ^= val >> 8;
    val ^= val >> 4;
    val &= 0xf;
    return (~0x6996u >> val) & 1u;
}
```

### 3.1 `CP_TYPE4_PKT`（`0x40000000`）—— 连续寄存器写入
- `[31:28]`：`0x4` (`CP_TYPE4_PKT`)
- `[27]`：`odd_parity(regindx)`
- `[25:8]`：`regindx`（18-bit 寄存器偏移）
- `[7]`：`odd_parity(cnt)`
- `[6:0]`：`cnt`（随后跟随的 `uint32_t` 数据字数量，`1 <= cnt < 0x7f`）

### 3.2 `CP_TYPE7_PKT`（`0x70000000`）—— PM4 控制命令
- `[31:28]`：`0x7` (`CP_TYPE7_PKT`)
- `[23]`：`odd_parity(opcode)`
- `[22:16]`：`opcode`（7-bit PM4 Opcode）
- `[15]`：`odd_parity(cnt)`
- `[14:0]`：`cnt`（随后跟随的 payload `uint32_t` 数量）

---

## 4. A750 核心 PM4 Opcode 表（核对自 `adreno_pm4.xml`）

| Opcode | 名称 | 用途 |
|---|---|---|
| `0x10` | `CP_NOP` | 对齐填充 / 调试标签（如 `CP_NOP_BEGN` / `END`） |
| `0x12` | `CP_WAIT_MEM_WRITES` | 等待所有先前内存写落盘 |
| `0x13` | `CP_WAIT_FOR_ME` | 等待微控制器解析流水排空 |
| `0x18` | `CP_RESOURCE_LIST` | A7xx 资源追踪列表 |
| `0x1b` | `CP_BV_BR_COUNT_OPS` | A7xx BV/BR 双管线同步计数 |
| `0x26` | `CP_WAIT_FOR_IDLE` | 全 3D/CS 管线空闲等待 |
| `0x2c` | `CP_BLIT` | 硬件 2D Blit / GMEM Resolve / Clear |
| `0x2f` | `CP_SET_BIN_DATA5` | A7xx VSC 可见性流与 Bin Merging 控制 |
| `0x32` | `CP_LOAD_STATE6_GEOM` | 加载 VS/HS/DS/GS 常量/采样器/纹理/着色器代码 |
| `0x33` | `CP_EXEC_CS` | 分派 Compute Shader 工作组 |
| `0x34` | `CP_LOAD_STATE6_FRAG` | 加载 FS 常量/采样器/纹理/着色器代码 |
| `0x35` | `CP_SET_SUBDRAW_SIZE` | 设置分段绘制索引大小 |
| `0x38` | `CP_DRAW_INDX_OFFSET` | 发起图形 Draw（含 PrimType / SourceSelect / Instances / Indices） |
| `0x3d` | `CP_MEM_WRITE` | 向 GPUVA 写入立即数（Fence / Scratch / Marker） |
| `0x3e` | `CP_REG_TO_MEM` | 读 GPU 寄存器写回 GPUVA（如性能计数器/时间戳） |
| `0x3f` | `CP_INDIRECT_BUFFER` | 跳转到二级 IB2（`(lo, hi, dwords)`） |
| `0x41` | `CP_EXEC_CS_INDIRECT` | 间接参数 Compute 分派 |
| `0x43` | `CP_SET_DRAW_STATE` | 挂载可复用的 Draw State Group（最高 64 组） |
| `0x44` | `CP_COND_EXEC` | 基于 GPUVA 条件跳过命令（用于 GMEM Binning 裁剪） |
| `0x46` | `CP_EVENT_WRITE7` | 触发硬件事件（`CACHE_FLUSH_TS`, `BLIT`, `LRZ_CLEAR` 等） |
| `0x55` | `CP_SET_AMBLE` | 设置 Preamble / Postamble IB |
| `0x5c` | `CP_CONTEXT_REG_BUNCH` | `(reg, val)` 非连续寄存器对批量写 |
| `0x64` | `CP_SET_VISIBILITY_OVERRIDE` | 强制开启/关闭 VSC 可见性剔除 |
| `0x65` | `CP_SET_MARKER` | 切换 `RM6_*` 渲染阶段标记 |

### `CP_SET_MARKER` 渲染模式值（`RM6_*`）
- `1`: `RM6_DIRECT_RENDER`（Sysmem 直渲模式）
- `2`: `RM6_BIN_VISIBILITY`（GMEM Binning 可见性预处理阶段）
- `3`: `RM6_BIN_DIRECT`
- `4`: `RM6_BIN_RENDER_START`（GMEM 按 Tile 渲染阶段）
- `5`: `RM6_BIN_END_OF_DRAWS`
- `6`: `RM6_BIN_RESOLVE`（GMEM → Sysmem 写回 / Load 阶段）
- `7`: `RM6_BIN_RENDER_END`
- `8`: `RM6_COMPUTE`
- `12`: `RM6_BLIT2DSCALE`
- `13`: `RM6_IB1LIST_START`
- `14`: `RM6_IB1LIST_END`
