# Disclaimer & Legal Notice / 免责声明与法律声明

> **Version**: `v0.1-alpha` (Branch: `adreno750`)  
> **License**: [MIT License](LICENSE)

---

## English

### 1. Experimental Research & Educational Software
**SnapMetal** is an independent, open-source, experimental systems-research and educational project exploring single-layer native GPU driver architecture, Apple AIR / LLVM bitcode compilation, and Qualcomm Adreno 750 (`FD750` / `a7xx_gen3`) PM4/GMEM/VSC/IR3 execution.

This release (`v0.1-alpha`) is **alpha-quality software** intended strictly for hardware researchers, graphics driver developers, compiler engineers, and AI-assisted systems engineering experiments. It is **not** production software and is **not** suitable for daily-driver devices or mission-critical environments.

### 2. No Warranty & Assumption of Risk ("AS IS")
TO THE MAXIMUM EXTENT PERMITTED BY APPLICABLE LAW, THIS SOFTWARE IS PROVIDED **"AS IS"**, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, STABILITY, SECURITY, OR NON-INFRINGEMENT.

Operating bare-metal GPU command streams (PM4), SMMU mappings, custom Metal runtime bundles, and experimental kernels on physical mobile hardware carries inherent risks, including but not limited to:
- **GPU hangs, kernel panics, display artifacts, boot loops, and sudden reboots**;
- **Elevated SoC temperatures, excessive power draw, battery wear, or thermal shutdown**;
- **Data loss, filesystem corruption, or permanent hardware damage ("bricking")** if improperly flashed or misconfigured (always prefer temporary RAM booting such as `fastboot boot` over flashing persistent partitions).

In no event shall the authors, maintainers, or contributors be liable for any direct, indirect, incidental, special, exemplary, or consequential damages arising in any way out of the use or inability to use this software. **You assume 100% of all technical, operational, and legal risk.**

### 3. No Affiliation & Trademarks
SnapMetal is an independent community project and is **not affiliated with, endorsed by, sponsored by, or officially connected to**:
- **Apple Inc.** (Metal, iOS, CoreAnimation, QuartzCore, IOSurface, Xcode, Apple Silicon, and related marks are trademarks of Apple Inc.);
- **Qualcomm Technologies, Inc.** (Snapdragon, Adreno, and related marks are trademarks of Qualcomm Incorporated);
- **Xiaomi Corporation** (Xiaomi 14 and related marks are trademarks of Xiaomi Inc.).

All product names, hardware identifiers, and trademarks are referenced solely for technical interoperability and hardware documentation purposes.

### 4. No Proprietary Binaries or Copyrighted Assets Included
This repository contains **100% original source code and documentation only**. It does **not** include, distribute, or link to:
- Any Apple operating system images, dyld shared caches, system frameworks, `.metallib` archives, private SDKs, or signing keys;
- Any Qualcomm proprietary firmware blobs (such as SQE, GMU, ZAP, or VPU `.mbn` files);
- Any third-party commercial applications or copyrighted assets.

Users and contributors are solely responsible for supplying their own lawfully obtained hardware, SDKs, firmware files, and test environments in full compliance with all applicable laws, end-user license agreements (EULAs), and local regulations.

### 5. Security & Sandboxing Notice
Diagnostic utilities included in `tools/` (such as `SnapMetalPerf` and `SnapMetalDiag`) and runtime bring-up scripts are designed for unlocked research devices with developer/research entitlements. Do **not** deploy relaxed signing or diagnostic entitlements onto devices containing personal, financial, or sensitive production data.

---

## 中文声明

### 1. 实验性科研与教育用途
**SnapMetal** 是一个独立的开源实验性系统研究项目，用于探索单层原生 Metal GPU 驱动架构、Apple AIR / LLVM Bitcode 直译编译以及高通 Adreno 750（`FD750` / `a7xx_gen3`）PM4 / GMEM / VSC / IR3 硬件执行机制。

当前 `v0.1-alpha` 版本属于**早期实验性 Alpha 软件**，仅供图形驱动研究者、编译器工程师、系统移植开发者及 AI 辅助系统工程研究使用，**不适合**主力机日常使用或任何关键生产环境。

### 2. 无担保与风险自担（"按原样提供"）
本软件严格依据 [MIT 许可证](LICENSE) **“按原样（AS IS）”提供**，不附带任何明示或暗示的担保（包括但不限于适销性、特定用途适用性、稳定性、安全性或不侵权担保）。

在实体移动硬件上运行裸金属 GPU 命令流（PM4）、SMMU 页表映射、自定义 Metal 驱动插件与实验性内核存在固有风险，包括但不限于：
- **GPU 挂死、内核崩溃（Kernel Panic）、显示异常、无限重启**；
- **SoC 异常发热、高功耗、电池损耗或过温保护关机**；
- **数据丢失、文件系统损坏，或因误刷分区导致的硬件变砖风险**（真机验证请务必优先使用 `fastboot boot` 临时内存引导，切勿轻易覆盖持久化分区）。

任何情况下，作者与贡献者均不对因使用或无法使用本软件而导致的任何直接、间接、偶然或后果性损失承担责任。**使用、编译、修改或部署本项目所产生的一切技术、安全与法律风险均由使用者自行承担。**

### 3. 无官方关联声明
本项目为独立社区开源研究项目，与 **Apple Inc.**、**Qualcomm Incorporated / 高通技术公司**、**小米集团（Xiaomi Corp.）** 均无任何官方关联、授权、赞助或背书关系。文中提及的所有商标与产品名称（如 Metal、iOS、Adreno、Snapdragon、Xiaomi 14 等）均归其各自所有者所有，仅用于技术描述与硬件互操作说明。

### 4. 不包含任何闭源专有二进制或受版权保护资产
本仓库**仅包含原创开源代码与技术文档**，**不包含、不分发、也不托管**任何：
- Apple 操作系统镜像、系统框架、`dyld` 缓存、系统 `.metallib` 文件、私有 SDK 或签名密钥；
- 高通闭源固件（如 SQE / GMU / ZAP / VPU `.mbn` 文件）；
- 任何第三方商业应用或受版权保护的数据资产。

使用者必须自行在遵守所在司法管辖区法律法规与相关软件许可协议的前提下，准备合法获取的硬件设备、SDK、固件与测试环境。

### 5. 安全提醒
`tools/` 目录下的性能与硬件诊断工具（如 `SnapMetalPerf`、`SnapMetalDiag`）面向已解锁的研究设备与开发调试权限设计，**切勿**将测试签名配置或调试权限部署在存有个人隐私、财务或重要数据的设备上。
