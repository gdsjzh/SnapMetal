# 06. Complete Build, Packaging, Deployment & Usage Guide

This guide walks through every step required to build, test, cross-compile, package, deploy, and benchmark **SnapMetal (`v0.3.0-alpha`, branch `adreno750`)** from a fresh clone.

> **Recommended**: Because GPU driver bring-up involves cross-compilation, kernel ABI verification, shader disassembly, and hardware telemetry analysis, we strongly recommend working with a **capable reasoning/thinking model paired with an AI coding harness** (see [`AGENTS.md`](../AGENTS.md)).

---

## 0. Requirements & Preflight

| Build | Host | Minimum (verified) |
| --- | --- | --- |
| Host library + `ctest` | macOS or Linux | CMake >= 3.20, C++20 Clang; **LLVM 23+** with `llvm-config` for `snapmetal-airc` and 2 of the 8 suites (verified: Homebrew LLVM 23.1.5 on macOS; LLVM 18 lacks `llvm::UncondBrInst`/`CondBrInst`). Zero-LLVM build verified on macOS and on Ubuntu 24.04 aarch64 (clang 18, 6/6 suites) |
| iOS `arm64e` targets | macOS only | Xcode 27+ with the iPhoneOS **27.0** SDK (verified: Xcode 27.0 `27A5228h`, macOS 27.2 on Apple Silicon) |

Why Xcode 27: `snapmetal_metal_bundle.mm` implements the iOS 27 `MTLDevice`/encoder protocols and is built with `-Werror -Wprotocol`; earlier SDKs lack those declarations. The bundle itself only uses public SDK headers plus a few SPI declarations written out in the source (no private SDK headers). Apple Silicon is not required for SnapMetal itself; it is what the reference builds were verified on (the Xiaomi 14 image build in `gdsjzh/xiaomi14` does need Apple Silicon because of its arm64 Docker step).

```bash
python3 scripts/preflight.py --full   # checks toolchain + external inputs, prints how to fix each failure
```

The build scripts pick Xcode from `--developer-dir`, `$DEVELOPER_DIR`, `xcode-select -p`, `/Applications/Xcode-beta.app`, `/Applications/Xcode.app` (first one with an iPhoneOS SDK >= 27.0).

---

## 1. Host Build & Unit Tests (macOS / Linux)

### 1.1 Full Host Build (Including `snapmetal-airc` LLVM CLI + All 9 Tests on macOS / 8 on Linux)
Install CMake (>= 3.20) and LLVM (e.g., `brew install cmake llvm` on macOS), then run:

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

What each `ctest` target verifies:
1. `snapmetal_m0_tests`: PM4 packet encoding & odd parity, GMEM tile planner, KMD ABI v2 struct layouts & `GpuVaAllocator`, IR3 ISA bit encodings, lock-free Metal dirty-bit state tracker.
2. `snapmetal_m1_tests`: A750 preamble (`FD750` magic regs), `CP_BLIT`/A2D, `CP_EXEC_CS`, and M1 hardware probe command streams.
3. `snapmetal_m4_bitcode_tests`: In-process `MetallibReader` (`MTLB`) & `BitcodeAirReader` (zero LLVM runtime deps) bitcode decoding + IR3 compilation.
4. `snapmetal_m5_runtime_tests`: Full `SnapDevice` / `SnapCommandBuffer` / `SnapRenderPipeline` / `SnapComputePipeline` / `SnapTexture` / `IOSurface` import LRU / GMEM & VSC / BV-BR / LRZ command emission on `MockKmdTransport`.
5. `snapmetal_apple8_tests`: Complete Apple 8 (`MTLGPUFamilyApple8`) test suite — Tile Shaders, Imageblock & `imageblock_slice`, programmable blending (`fb_fetch`), SIMD/Quadgroup shuffles, XR10 textures, `MTLSharedEvent`, VSC binning, GPU BVH8 ray tracing, persistent disk IR3 cache.
6. `snapmetal_probe_mock`: End-to-end execution of `snapmetal-probe --mock`.
7. `snapmetal_bundle_host_tests` (macOS only): Objective-C++ `NativeAdrenoMetal.bundle` host harness over `MockKmdTransport` driven by Apple Metal/MPS/CoreImage frameworks.
8. `snapmetal_m2_tests`: Host LLVM AIR frontend → `SnapIR` → `IR3` FP16/FMA/compute lowering tests.
9. `snapmetal_m3_3d_tests`: Host LLVM AIR 3D vertex/fragment (`bary.f`, `sam`, `ldc`, bindless descriptors, BV/BR) lowering tests.

### 1.2 Zero-LLVM Host Build (Core Driver Only)
If LLVM is not installed on the build machine, you can still build the entire runtime driver (`snapmetal_core`, which includes its own self-contained in-process bitcode reader) and run 7/7 core test suites on macOS (6/6 on Linux):

```bash
cmake -S . -B build-nollvm -DSNAPMETAL_BUILD_COMPILER=OFF
# On Linux, explicitly select Clang: -DCMAKE_CXX_COMPILER=clang++
# (Ubuntu 24.04 GCC 13 hits an upstream compiler ICE in runtime.cpp; Clang 15+/18+ builds cleanly).
cmake --build build-nollvm -j
ctest --test-dir build-nollvm --output-on-failure
```

### 1.3 Offline Shader Inspection (`snapmetal-airc`)
Compile any `.metallib`, `.air`, `.bc`, or `.ll` shader and inspect SnapIR and Adreno 750 IR3 assembly:

```bash
./build/snapmetal-airc path/to/default.metallib --entry my_shader --dump-ir3
```

---

## 2. Cross-Compiling `NativeAdrenoMetal.bundle` for iOS (`arm64e`)

### 2.1 Standalone Bundle Build (`--bundle-only`)
Requires macOS with Xcode 27+ (iPhoneOS 27.0 SDK); no other inputs:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/build-and-package-snapmetal.py \
  --bundle-only \
  --output ./out/snapmetal-bundle
# optional: --developer-dir /path/to/Xcode.app/Contents/Developer
```

Outputs in `./out/snapmetal-bundle/`:
- `addon-staging/addons/NativeAdrenoMetal.bundle/NativeAdrenoMetal` (signed `arm64e` Mach-O bundle)
- `addon-staging/addons/NativeAdrenoMetal.bundle/libsnapmetal.dylib` (signed `arm64e` Mach-O dylib)
- `addon-staging/addons/NativeAdrenoMetal.bundle/libhouji_display.dylib` (signed Xiaomi 14 display hooks)
- `addon-staging/addons/NativeAdrenoMetal.bundle/Info.plist`
- `addon-staging/addons/NativeAdrenoMetal.publish`
- `addon-staging/addons/NativeAdrenoMetal.clients`
- `gpuaddon.bin` (`NGPUADD2` compressed archive containing the bundle + metadata)
- JSON stdout summary with the exact 40-hex SHA-1 `cdhashes` of the three signed `arm64e` binaries (`NativeAdrenoMetal`, `libsnapmetal.dylib`, `libhouji_display.dylib`).

### 2.2 Full Runtime-Assets Package (Kernel Trustcache Integration)
For a UniXNU / native iOS kernel that verifies `owner-trust.bundle` (e.g., Xiaomi 14 `houji` SM8650). This needs the two external inputs from [section 5](#5-external-inputs-not-in-this-repository):

```bash
python3 scripts/fetch-unixnu-tools.py
python3 scripts/make-apple-trust-bundle.py --ipsw /path/to/iPhone17,1_27.0.1_24A446_Restore.ipsw
PYTHONDONTWRITEBYTECODE=1 python3 scripts/build-and-package-snapmetal.py      # -> ./out/snapmetal-full
```

Outputs: `gpuaddon.bin`, `owner-trust.bundle` (Apple modules unchanged + one module with the 3 CDHashes), `runtime-assets.json`. The script checks both inputs before compiling and says how to get a missing one.

With `--vpu33-firmware <vpu33_4v.mbn from the device>` and the 24A446 trust caches, `gpuaddon.bin` (`ec72b92e…4ad3`) and `owner-trust.bundle` (`cd90f34e…f9`) are byte-identical to Stage 1 of the Xiaomi 14 v46 image build.

Additional CLI flags:
- `--ios-target <triple>`: Override Clang target triple (default: `arm64e-apple-ios27.0`).
- `--apple-trust <path>`: Base `apple-trust.bundle` (default `inputs/apple-trust.bundle`).
- `--trust-appender <path>`: `trust-append-module.py` (default `third_party/unixnu/trust-append-module.py`).
- `--clients <path>`: Custom process allowlist (default [`config/NativeAdrenoMetal.clients`](../config/NativeAdrenoMetal.clients)).
- `--vpu33-firmware <path>`: Optionally pack `vpu33_4v.mbn` into `gpuaddon.bin` (omit or pass `--no-vpu33` if not needed).
- `--workspace <dir>`: Use the legacy `ios27-baseline/` workspace layout for the defaults above (output then goes to `<dir>/ios27-baseline/runtime/command-inputs/24-snapmetal-full`).

`scripts/build-and-package-m1-probe.py` (M1 hardware probe bundle) takes the same `--apple-trust` / `--trust-appender` flags, writes to `./out/snapmetal-m1-probe` by default, and supports `--bundle-only`.

### 2.3 Cross-Compiling the Standalone Low-Level Probe (`snapmetal-probe`)
For bringing up a new kernel or testing KMD ABI v2 before starting WindowServer/CoreAnimation:

```bash
./scripts/build-ios27.sh
# Produces build-ios27/snapmetal-probe (arm64e); honours $DEVELOPER_DIR
```

---

## 3. Deploying & Using SnapMetal on Target Hardware

### 3.1 Kernel Requirements
Your target kernel must provide:
1. **NativeAdreno KMD ABI v2** exposed via `IOAcceleratorES` / `AGXDeviceUserClient` (`open_type = 0x4147`, see [`04-houji-kmd-abi.md`](04-houji-kmd-abi.md)).
2. **Addon Mounting & Trustcache**: Boot arg `gpu-addon=1` mounting `gpuaddon.bin` and a trustcache containing the two `CDHash`es printed by `build-and-package-snapmetal.py`.
3. **Display / IOMFB Contract**: Ensure swaps are retired only after hardware TE/VSync actually latches the new scanout address (do not retire swap `N+1` before TE while surface `N` is still scanning out, as QuartzCore relies on `swap_wait(N+1) == 0` to reuse surface `N`).
4. **Safe Booting**: Always test images via temporary RAM boot (`fastboot boot <boot.img>`) rather than flashing persistent partitions.

### 3.2 Persistent Shader Disk Cache
SnapMetal automatically caches compiled Adreno 750 IR3 shaders to disk under a versioned subdirectory (`snapmetal_ir3_v35/v3515`, up to 8,192 entries per process) so cold app launches and scene transitions avoid recompiling shaders:
- Override path: `SNAPMETAL_SHADER_CACHE_DIR=/custom/dir`
- Disable cache: `SNAPMETAL_DISABLE_DISK_CACHE=1`

### 3.3 Verification Apps (`SnapMetalDiag` & `SnapMetalPerf`)

#### Build `SnapMetalDiag` (64-Test Correctness App)
```bash
PYTHONDONTWRITEBYTECODE=1 python3 tools/snapmetal-diag/build.py
# Produces tools/snapmetal-diag/SnapMetalDiag.ipa
```
Install and run on device to verify all 64 hardware tests (Compute, 3D, GMEM, fb_fetch, Tile Shaders, Imageblock, Variable Blur, Liquid Glass, XR10).

#### Build & Run `SnapMetalPerf` (120 Hz Full-Scene Profiler)
```bash
PYTHONDONTWRITEBYTECODE=1 python3 tools/snapmetal-perf/build.py
# Produces tools/snapmetal-perf/SnapMetalPerf.ipa
```
- **Tip**: First experience UI smoothness **without** attaching `idevicesyslog`, because live USB syslog streaming causes `diagnosticd` to consume significant CPU.
- To capture and correlate stutter/hitch events with GPU/DPU/DVFS telemetry:
  ```bash
  # Live capture via libimobiledevice
  PYTHONDONTWRITEBYTECODE=1 python3 scripts/snapmetal-perf-profile.py \
    --seconds 90 --save-log /tmp/snapmetal_run.log --report /tmp/snapmetal_report.md

  # Or analyze an existing syslog capture offline
  PYTHONDONTWRITEBYTECODE=1 python3 scripts/snapmetal-perf-profile.py \
    --analyze /tmp/snapmetal_run.log --report /tmp/snapmetal_report.md
  ```
- On-device JSON reports are also saved to the app's `Documents/snapmetal_perf_report.json` (and `/tmp/snapmetal_perf_report.json` when unsandboxed).

---

## 4. Troubleshooting Checklist

| Symptom | Likely Cause & Fix |
| --- | --- |
| `ctest` fails finding `llvm-config` | Install LLVM (`brew install llvm`) or pass `-DSNAPMETAL_BUILD_COMPILER=OFF` for a zero-LLVM core build. |
| `No Xcode with an iPhoneOS SDK >= 27.0 was found` | Install Xcode 27+, then set `DEVELOPER_DIR` or pass `--developer-dir /path/to/Xcode.app/Contents/Developer`. Command Line Tools are not enough. |
| Compile errors in `snapmetal_metal_bundle.mm` about unknown Metal protocol methods/types | The SDK is older than iPhoneOS 27.0; see above. |
| `Full package inputs are missing` | Run `scripts/fetch-unixnu-tools.py` and `scripts/make-apple-trust-bundle.py`, or build with `--bundle-only`. |
| `SNAPMETAL_BUILD_COMPILER=ON requires llvm-config` | Install LLVM 23+ (`brew install llvm`; Linux: packages from apt.llvm.org, the distribution's LLVM 18 is too old) or configure with `-DSNAPMETAL_BUILD_COMPILER=OFF`. |
| `permission denied: ./scripts/build-ios27.sh` (clones of v0.2-alpha) | Fixed in v0.2.1-alpha; on older checkouts run `bash scripts/build-ios27.sh`. |
| `codesign` rejects bundle on device | Ensure `--pagesize 4096` was used (default in script) and both `exact_added_cdhashes` were appended to `owner-trust.bundle`. |
| Horizontal black stripes during fast motion | Check that display scanout driver does not early-retire swap `N+1` before hardware TE latches it. |
| Slow first-visit scene transitions | Ensure process sandbox allows writing shader cache (`Caches/snapmetal_ir3_v35/v3515`) and KMD `NativeAdrenoVm` uses O(1) physical-page alias checking rather than O(N²) span scans. |

---

## 5. External Inputs (Not in This Repository)

SnapMetal's sources, generated-at-build-time assets (`default.metallib` of the test apps is compiled from `shaders.metal`), and configuration are all in the tree. Only the **full** runtime-assets package and the optional VPU firmware need files that cannot be redistributed here:

| Input | Category | Obtain with | SHA-256 (reference device) |
| --- | --- | --- | --- |
| `inputs/apple-trust.bundle` | Apple proprietary data: the three IPSW trust caches `043-70165-666.dmg.aea.trustcache`, `043-69419-713.dmg.aea.trustcache`, `043-69297-793.dmg.trustcache` of iPhone17,1 iOS 27.0.1 (24A446), bundled unchanged | `python3 scripts/make-apple-trust-bundle.py --ipsw <IPSW>` (or `--dir` with the three files). Hashes of the three inputs are checked; other iOS builds: `--files A B C --no-verify` | `8f0735dde9be6efc4db36ce45de0d44b94030bc11b22daed52879da8a3a937f3` |
| `third_party/unixnu/trust-append-module.py`, `bundle-ipsw-trust.py` | third-party open source, UniXNU, BSD-2-Clause-Patent | `python3 scripts/fetch-unixnu-tools.py` (pinned to `UniXNU/UniXNU@9bfc45a7`) | see [`third_party/unixnu/README.md`](../third_party/unixnu/README.md) |
| `vpu33_4v.mbn` | Qualcomm proprietary firmware (optional) | copy from your own device's firmware partition; pass `--vpu33-firmware` | `ef6ce462f2af9b6547621288e7202c640c3a7b0b871cf43dd818bc20a1f91d7f` |

`inputs/`, `third_party/unixnu/*` (except its README), `*.ipsw` and `*.trustcache` are git-ignored so these files are never committed by accident.

