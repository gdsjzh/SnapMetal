# SnapMetal (`v0.3.0-alpha` — Branch: `adreno750`)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/version-v0.3.0--alpha-orange.svg)](#)
[![Primary Branch](https://img.shields.io/badge/branch-adreno750-green.svg)](#branch-strategy--porting-to-other-gpus)
[![Metal Family](https://img.shields.io/badge/Metal-Apple8%20%2F%20Apple9%20%2B%20Metal4-purple.svg)](#complete-apple-8-and-apple-9--metal-4-capabilities)

**SnapMetal** is a single-layer, from-scratch native **Metal** GPU driver and shader compiler with **zero translation layers** — **no Vulkan, no Turnip, no SPIR-V, no NIR, no `metal2vulkan`, and no `AdrenoMetal`**.

The primary reference branch (**`adreno750`**) targets **Qualcomm Adreno 750 (`FD750`, `a7xx_gen3`, chip ID `0x43051401`)** (e.g., Xiaomi 14 / SM8650 running native iOS 27 `24A446` `arm64e`), delivering **complete Apple 8 (`MTLGPUFamilyApple8`) GPU capabilities by default** plus **near-complete Apple 9 (`MTLGPUFamilyApple9`) & Metal 4 (`MTLGPUFamilyMetal4`, opt-in via `SNAPMETAL_MAX_APPLE_FAMILY=9`)** support, native `AIR → SnapIR → A750 IR3` single-pass compilation, hardware GMEM + VSC/BV-BR concurrent binning, and 120 Hz desktop/UI rendering.

> **SnapMetal** 是一个从零构建、单层直连、零中间转译层的原生 **Metal** GPU 驱动与着色器编译器（**零 Vulkan / 零 Turnip / 零 SPIR-V / 零 NIR / 零 metal2vulkan / 零 AdrenoMetal**）。
> 当前主分支 **`adreno750`**（当前版本 **`v0.3.0-alpha`**，首发 `v0.1-alpha`）完整适配高通 **Adreno 750 (`FD750`, SM8650)**，默认提供**完备的 Apple 8 (`MTLGPUFamilyApple8`) 能力**，并内置**基本完备的 Apple 9 + Metal 4 (`MTL4*` 队列/编码器/参数表/编译器/`MTLTensor`/Mesh Shaders/`bfloat16`/GPU BVH8 光追，可通过 `SNAPMETAL_MAX_APPLE_FAMILY=9` 开启暴露；不含 Placement Sparse 与 MTL4 ML Command Encoder)**，含 BV/BR 并发分箱、硬件 LRZ Early-Z、分层 UBWC 4.0、旋转表面物理管线与 `v86` LRZ/SplashBoard 稳定性修复；同时开放其他 GPU/SoC 适配分支，欢迎社区与 AI Agent 协同移植。

---

> [!IMPORTANT]
> ### Strongly Recommended Workflow: Reasoning Model + AI Coding Harness
> **强烈建议配合具备较强推理/思考能力的模型与完整 AI Coding Harness 协同开发与使用本项目。**
>
> SnapMetal spans bare-metal GPU PM4 packet encoding, LLVM/Apple AIR bitcode decoding, Adreno IR3 instruction selection and hazard scheduling, GMEM/VSC tiling, and Darwin IOKit/Metal SPI integration. Building, integrating with a target kernel, debugging real `.metallib` shaders, or porting to a new GPU architecture is **strongly recommended to be performed with a capable thinking/reasoning model paired with an agentic coding harness** (with shell, build/test execution, disassembly, and log-analysis tools).
>
> **For AI Agents**: Start by reading **[`AGENTS.md`](AGENTS.md)** and **[`docs/06-build-and-usage.md`](docs/06-build-and-usage.md)** — they contain exact, deterministic commands to compile, test, cross-compile, package, and deploy SnapMetal end-to-end without guesswork.

---

## Architecture Overview

Traditional translation stack (4+ layers, 2 full IR compilers, per-pass translation/replay overhead):
```text
CoreAnimation / App (Metal)
  └─▶ AdrenoMetal (ObjC++ / EncodeBatch)
        └─▶ metal2vulkan-runtime (Rust RenderLowering / State Replay)
              └─▶ Mesa Turnip (Vulkan -> GMEM Autotune -> PM4)
                    └─▶ NativeAdreno KMD ABI v2 (IOAcceleratorES)
```

**SnapMetal** single-layer direct execution:
```text
CoreAnimation / QuartzCore / RenderBox / SwiftUI / Metal Apps
  └─▶ SnapMetal (Single-Layer C++20 / ObjC++ Native Metal Driver)
        ├─ MetallibReader + BitcodeAirReader (In-Process LLVM/AIR Bitcode Decoder, Zero LLVM Runtime Dep)
        ├─ Native AIR → SnapIR → Adreno 750 IR3 Compiler (Native FP16 hrN, FMA, SIMD/Quadgroup, Disk Cache)
        ├─ Lock-Free Dirty-Bit Metal State Tracker & Direct PM4 Encoder (PKT4 / PKT7 -> GPU IOVA IB)
        ├─ Adreno 750 GMEM Planner & 2-Slot HW VSC Binning (Native Memoryless, Tile Shaders, Imageblock, fb_fetch)
        └─ NativeAdreno KMD ABI v2 Transport (IOAcceleratorES / AGXDeviceUserClient, open_type=0x4147)
```

---

## Complete Apple 8 and Apple 9 / Metal 4 Capabilities

SnapMetal on the **`adreno750`** branch implements **complete Apple 8 (`MTLGPUFamilyApple8`, default)** and **near-complete Apple 9 (`MTLGPUFamilyApple9`) + Metal 4 (`MTLGPUFamilyMetal4`, opt-in via `SNAPMETAL_MAX_APPLE_FAMILY=9`)** functionality required by modern iOS system compositors (`backboardd`, `SpringBoard`, `QuartzCore`, `RenderBox`, `CoreUI`, `PaperBoardUI`, `SwiftUI`) and Metal applications:

| Capability Area | Implemented Support in `v0.3.0-alpha` (`adreno750`) |
| --- | --- |
| **Shader Compiler** | Zero-dependency in-process `MTLB` / LLVM AIR bitcode decoder + `MTL DAG` parser → `SnapIR` → Adreno 750 `IR3` (`cat0–cat6`), stitched functions, helper-function inlining, native FP16 (`hrN`), **`bfloat16`** lowering, FMA fusion (`mad.f16`/`mad.f32`), `(ss)`/`(sy)` hazard barriers, dynamic content-fingerprinted disk IR3 cache |
| **Apple 8 Tile & Imageblock** | Native `MTLTileRenderPipelineDescriptor` + `dispatchThreadsPerTile`, `imageblock_data` / `imageblock_slice` with runtime bounds clamping, tile barrier compaction (`start_compact_barrier`), `MTLStorageModeMemoryless` zero-split GMEM passes |
| **Programmable Blending (`fb_fetch`)** | Native in-pass GMEM `[[color(n)]]` framebuffer fetch (`TILE6_2`, 48 KiB 6-CCU alignment), A750 `SubpassFence` + 8×8 cell-level dirty tracking + `BLIT_EVENT_CLEAR` one-time CCU flush, multi-target blending, sRGB/linear/XR10 color spaces |
| **Apple 9 & Metal 4 Suite** | **Mesh & Object Shaders** (incl. ICB mesh, function pointers, dynamic libraries), pure-GPU compute **BVH8 builder/refitter/compactor** (`gpu_bvh8_builder`) + HW-RT + Primitive Motion Blur, `MTLResidencySet`, `MTLTensor`, and full **`MTL4*`** suite (`MTL4CommandQueue`, `MTL4CommandBuffer`, `MTL4CommandAllocator`, `MTL4RenderCommandEncoder`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`, `MTL4CounterHeap`, `MTL4TextureViewPool`, `MTL4Compiler`/`Task`/`BinaryFunction`/`Archive`/`PipelineDataSetSerializer`). *Conservative default exposes up to Apple 8; set `SNAPMETAL_MAX_APPLE_FAMILY=9` to advertise `Apple9` + `Metal4`. Explicitly unsupported (`NO`): Placement Sparse & `MTL4MachineLearningCommandEncoder`.* |
| **SIMD & Software Decode** | `simd_shuffle*` / `simd_broadcast` / `quad_shuffle`, PVRTC & 4:2:2 software texture decode (`tex_sw_decode`) |
| **Hardware VSC, BV/BR & LRZ** | Adreno 750 HW VSC Binning + **BV/BR Concurrent Binning** (`PIPE_BV`/`PIPE_BR` register isolation) + **Concurrent Resolve** + **Hardware LRZ Early-Z** (Phase-2 per-draw + `Depth32Float_Stencil8` UBWC 4.0 + `v86` post-zeroing multi-bin non-VSC IB2 staging fix eliminating `far=0x8c0/0x800` SMMU faults) |
| **System UI & Liquid Glass** | Full QuartzCore / CoreAnimation / RenderBox / PaperBoardUI / Apple Maps shaders, rotated IOSurface physical RT/sample pipeline, SplashBoard snapshot cache coherency (`v86`), tiered UBWC 4.0, wide-gamut XR10 (`BGRA10_XR`, `BGR10_XR`, `BGRA10_XR_sRGB`), `IOSurface` zero-copy RO/RW import LRU + delayed quarantine BO reaper |
| **Synchronization & Engines** | `MTLSharedEvent` / `MTLEvent` cross-process sync, `MTLComputeCommandEncoder` (bindless textures/samplers/UAVs/threadgroup/private memory), `MTLBlitCommandEncoder` (A2D / compute copy, GPU mipmap gen, buffer/texture fills), GPU timestamps |
| **Verification Status** | Host `ctest` **9/9 (100%)** passing on macOS (7/7 zero-LLVM; incl. ObjC++ `snapmetal_bundle_host_tests`, MPS/CoreImage host harness, and `5d` multi-bin non-VSC LRZ regression); standalone iOS `arm64e` `--bundle-only` + `scripts/build-ios27.sh` (`snapmetal-probe`) verified; 120 Hz desktop + Maps + Camera + Honkai: Star Rail validated on Xiaomi 14 (SM8650 / Adreno 750) |

---

## Branch Strategy & Porting to Other GPUs

- **`adreno750` (Current Primary Branch, tagged `v0.3.0-alpha`)**: Complete reference implementation for Qualcomm Adreno 750 (`FD750`, `a7xx_gen3`, SM8650).
- **Open Porting Branches (Community & AI-Agent Contributions Welcome!)**:
  We are actively preparing to open dedicated branches for other GPUs and SoCs:
  - `adreno740` / `adreno730` / `adreno725` (Qualcomm A7xx Gen1/Gen2)
  - `adreno830` (Qualcomm A8xx / SM8750)
  - `mali-*` / `powervr-*` / other mobile or desktop GPUs

SnapMetal cleanly separates its **GPU-agnostic Metal/AIR frontend** (`MetallibReader`, `BitcodeAirReader`, `SnapIR`, `MetalRenderStateTracker`, `snapmetal_metal_bundle.mm`) from its **GPU-specific backend** (`a750_hw`, `pm4_encoder`, `ir3_isa`, `ir3_codegen`, `a750_3d`, `gmem_planner`, `kmd_houji`). See **[`docs/07-porting-other-gpus.md`](docs/07-porting-other-gpus.md)** for the complete porting checklist.

---

## Quick Start: Build & Test on Host (macOS / Linux)

### 1. Prerequisites

| Build | Host | Tools |
| --- | --- | --- |
| Host library + 9 test suites (8 on Linux) | macOS or Linux | **CMake** >= 3.20, **C++20 Clang** (Apple Clang 15+ / Clang 15+), **LLVM 23+** with `llvm-config` (verified: Homebrew LLVM 23.1.5; LLVM 18 lacks `llvm::UncondBrInst`/`CondBrInst` and fails; only for `snapmetal-airc` and 2 of the 9 suites — `-DSNAPMETAL_BUILD_COMPILER=OFF` builds the rest with **zero LLVM dependency**) |
| iOS `arm64e` bundle, probe, `SnapMetalDiag`, `SnapMetalPerf` | **macOS only** (Xcode) | **Xcode 27 or newer with the iPhoneOS 27.0 SDK** (verified: Xcode 27.0 `27A5228h` on macOS 27.2, Apple Silicon). The bundle implements the iOS 27 `MTLDevice` protocol surface and compiles with `-Werror`, so older SDKs fail. Command Line Tools alone have no iPhoneOS SDK. The two test apps compile `shaders.metal` with the host Metal framework. |
| Full runtime-assets package (`owner-trust.bundle`) | macOS | the above plus two inputs that are **not** in this repository: Apple's trust caches from the iOS IPSW and two UniXNU helper scripts — see [External inputs](#external-inputs-not-in-this-repository) |

Check everything in one go (nothing is downloaded or changed):
```bash
python3 scripts/preflight.py          # host build
python3 scripts/preflight.py --ios    # + iOS cross builds
python3 scripts/preflight.py --full   # + full runtime-assets package
```

The scripts find Xcode via `--developer-dir`, `$DEVELOPER_DIR`, `xcode-select -p`, then `/Applications/Xcode-beta.app` and `/Applications/Xcode.app`, and stop with a clear message if no iPhoneOS SDK >= 27.0 is found.

### 2. Configure, Build & Run All Host Test Suites
```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Expected result: **9/9 tests passed (100%)** on macOS (`snapmetal_m0_tests`, `snapmetal_m1_tests`, `snapmetal_m4_bitcode_tests`, `snapmetal_m5_runtime_tests`, `snapmetal_apple8_tests`, `snapmetal_probe_mock`, `snapmetal_bundle_host_tests`, `snapmetal_m2_tests`, `snapmetal_m3_3d_tests`; 8/8 on Linux).

> **Zero-LLVM Host Build**:
> ```bash
> cmake -S . -B build-nollvm -DSNAPMETAL_BUILD_COMPILER=OFF
> # On Linux (where default C++ compiler is often g++), pass -DCMAKE_CXX_COMPILER=clang++
> # (Ubuntu 24.04 GCC 13 hits an upstream compiler ICE in runtime.cpp; Clang 15+/18+ builds cleanly).
> cmake --build build-nollvm -j
> ctest --test-dir build-nollvm --output-on-failure
> ```

### 3. Compile & Inspect Any `.metallib` / `.air` / `.ll` Shader Offline
```bash
./build/snapmetal-airc path/to/shader.metallib --entry my_fragment_shader --dump-ir3
```

---

## Building & Using `NativeAdrenoMetal.bundle` (iOS `arm64e`)

### Option A — Standalone Bundle Build (No External Inputs)
Compiles `libsnapmetal.dylib`, `libhouji_display.dylib` + `NativeAdrenoMetal.bundle`, verifies zero forbidden dependencies (`otool -L`), ad-hoc signs with 4096-byte pages, and packs `gpuaddon.bin` (`NGPUADD2`):
```bash
python3 scripts/build-and-package-snapmetal.py --bundle-only --output ./out/snapmetal-bundle
# optional: --developer-dir /Applications/Xcode.app/Contents/Developer
```
The script prints a JSON summary containing the exact 40-hex SHA-1 `cdhashes` of the three signed `arm64e` binaries (`NativeAdrenoMetal`, `libsnapmetal.dylib`, `libhouji_display.dylib`) and the packed `gpuaddon.bin` byte size.

### Option B — Full Runtime-Assets Package (`owner-trust.bundle` + `runtime-assets.json`)
Appends the three CDHashes to Apple's IPSW trust caches (`owner-trust.bundle`) and writes `runtime-assets.json`. This needs the external inputs below; no kernel workspace is required any more:
```bash
python3 scripts/fetch-unixnu-tools.py                                   # UniXNU helpers, pinned + sha256
python3 scripts/make-apple-trust-bundle.py --ipsw /path/to/iPhone17,1_27.0.1_24A446_Restore.ipsw
python3 scripts/build-and-package-snapmetal.py                          # -> ./out/snapmetal-full
```
*(Add `--vpu33-firmware /path/to/vpu33_4v.mbn` if your kernel also loads the video firmware from `gpuaddon.bin`. With the reference inputs this reproduces the Xiaomi 14 v46 Stage 1 `gpuaddon.bin` / `owner-trust.bundle` byte for byte. `--workspace DIR` still accepts the old `ios27-baseline/` layout.)*

### External inputs (not in this repository)

| Input | Why it is not here | How to get it | Used by |
| --- | --- | --- | --- |
| `inputs/apple-trust.bundle` | Apple data (the IPSW trust caches) | `scripts/make-apple-trust-bundle.py --ipsw <IPSW>`; for iPhone17,1 24A446 the three trust caches and the result (`8f0735dd…37f3`) are pinned by SHA-256 | Option B only |
| `third_party/unixnu/{trust-append-module,bundle-ipsw-trust}.py` | third-party (UniXNU, BSD-2-Clause-Patent) | `scripts/fetch-unixnu-tools.py` (commit `9bfc45a7`, SHA-256 pinned; see [`third_party/unixnu/README.md`](third_party/unixnu/README.md)) | Option B only |
| `vpu33_4v.mbn` | Qualcomm firmware from the device | copy it from your own phone's firmware partition | optional |

Everything else — sources, tables, the `NativeAdrenoMetal.clients` allowlist ([`config/`](config/NativeAdrenoMetal.clients)), shader test sources — is in the tree; the test apps generate their `default.metallib` from `shaders.metal` at build time.

See **[`docs/06-build-and-usage.md`](docs/06-build-and-usage.md)** and **[`AGENTS.md`](AGENTS.md)** for full runtime integration, kernel ABI requirements, environment variables, and troubleshooting.

---

## On-Device Benchmark & Diagnostic Tools

| Tool | Directory | Purpose | Build Command |
| --- | --- | --- | --- |
| **SnapMetalPerf** | [`tools/snapmetal-perf/`](tools/snapmetal-perf/) | 10-scenario 120 Hz UI stutter/hitch, touch-to-display, thermal & power profiler (plus background global compositor monitor) | `python3 tools/snapmetal-perf/build.py` |
| **SnapMetalDiag** | [`tools/snapmetal-diag/`](tools/snapmetal-diag/) | 64-test on-device Metal & Apple 8 hardware correctness suite (Compute, 3D, GMEM, fb_fetch, Tile, Imageblock, Blur, Liquid Glass, XR10) | `python3 tools/snapmetal-diag/build.py` |
| **Perf Log Analyzer** | [`scripts/snapmetal-perf-profile.py`](scripts/snapmetal-perf-profile.py) | Correlates `SnapMetalPerf` hitch events with kernel GPU/DPU/DVFS telemetry into a Markdown report | `python3 scripts/snapmetal-perf-profile.py --analyze <syslog>` |

---

## Repository Layout

```text
.
├── AGENTS.md                         # End-to-end operational manual for AI Agents & coding harnesses
├── CMakeLists.txt                    # Portable C++20 host & iOS build definition
├── DISCLAIMER.md                     # Full bilingual legal, research & safety disclaimer
├── LICENSE                           # MIT License
├── README.md                         # This file
├── docs/
│   ├── 01-architecture.md            # Single-layer driver architecture & performance ledger
│   ├── 02-adreno750-hardware-spec.md # Adreno 750 (FD750 / a7xx_gen3) registers & PM4 spec
│   ├── 03-ir3-isa-and-air-compiler.md# Adreno IR3 ISA & native Apple AIR compilation pipeline
│   ├── 04-houji-kmd-abi.md           # IOAcceleratorES / AGXDeviceUserClient KMD ABI v2 spec
│   ├── 05-roadmap-and-bringup.md     # Milestone status (v0.1/v0.2-alpha) & future GPU roadmap
│   ├── 06-build-and-usage.md         # Full build, packaging, deployment & runtime guide
│   └── 07-porting-other-gpus.md      # Architecture split & guide for new GPU branches
├── config/NativeAdrenoMetal.clients  # Default process allowlist packed into gpuaddon.bin
├── include/snapmetal/                # Public/internal C++20 headers
├── src/
│   ├── compiler/                     # MetallibReader, BitcodeAirReader, SnapIR, IR3 Codegen
│   ├── ios/snapmetal_metal_bundle.mm # Native ObjC++ MTLDevice/SPI plugin bundle
│   └── *.cpp                         # PM4 encoder, A750 3D/context, Apple8 engines, GMEM, runtime, KMD
├── tests/                            # 9 self-contained host test suites (ctest, 8 on Linux)
├── scripts/                          # Bundle packaging, preflight, IPSW trust bundle, iOS CMake helper, probe & perf log parser
├── third_party/unixnu/               # Pins for the two fetched UniXNU helpers (files themselves are not committed)
└── tools/
    ├── snapmetal_airc.cpp            # Offline AIR/metallib -> SnapIR -> IR3 CLI compiler
    ├── snapmetal_probe.cpp           # KMD ABI v2 mock/hardware self-test probe
    ├── snapmetal-perf/               # SnapMetalPerf 120 Hz full-scene UI & thermal profiler app
    └── snapmetal-diag/               # SnapMetalDiag 64-test on-device Metal correctness app
```

---

## Support & Sponsorship / 赞助与支持

This project is completely free and open-source, with **zero paywalls, perks, or strings attached**. Giving nothing at all is 100% fine—a GitHub Star, an issue report, or simply having fun tinkering with it already means a lot. If you genuinely have spare change burning a hole in your pocket and feel like buying the author a drink or chipping in a few bucks toward electricity and compute bills, feel free to drop whatever you like—strictly optional, never expected:

> 本项目完全开源、免费，**没有任何付费功能、门槛或隐藏条件**——一分不给也完全没关系，点个 Star、提个 Issue，或者单纯觉得有意思、折腾得开心，就已经足够了。如果你确实手头宽裕得实在没处花，又刚好想请作者喝杯奶茶、补贴一点电费和算力账单，随缘丢几块钱就行，完全量力而行，切勿勉强。

<p align="center">
  <img src="docs/assets/sponsor.jpg" alt="Alipay / WeChat Sponsor QR" width="480" />
</p>

---

## Disclaimer / 免责声明

SnapMetal (`v0.3.0-alpha`) is **experimental research software** provided **"AS IS"** under the [MIT License](LICENSE) with **no warranty of any kind**. Running bare-metal GPU drivers and custom system bundles on physical devices carries risks of crashes, overheating, data loss, or hardware damage. This project is **not affiliated with Apple Inc., Qualcomm Incorporated, or Xiaomi Corp.**, and contains **zero proprietary Apple/Qualcomm binaries, SDKs, or firmware**.

Please read the complete **[`DISCLAIMER.md`](DISCLAIMER.md)** before building or running this software.
