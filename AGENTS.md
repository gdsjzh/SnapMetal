# AGENTS.md — AI Agent Operational Playbook for SnapMetal (`v0.2.1-alpha` / `adreno750`)

> **Target Audience**: Autonomous AI coding agents and engineers operating with a reasoning/thinking model inside a full coding harness (shell, CMake, Clang/Xcode, LLVM, Python 3, disassembler, device tools).
>
> **Goal of This Document**: Give any AI agent every exact command, invariant, file map, and failure mode needed to **reproduce building, testing, cross-compiling, packaging, deploying, benchmarking, and porting SnapMetal** from scratch without guesswork.

---

## 1. Project Identity & Current Branch

- **Project**: SnapMetal (`v0.2.1-alpha`) — Single-layer native Metal GPU driver + `AIR → SnapIR → IR3` compiler.
- **Primary Branch**: `adreno750` (Qualcomm Adreno 750 / `FD750` / `a7xx_gen3` / SM8650, **complete `MTLGPUFamilyApple8` support**).
- **Strict Non-Goals (NEVER introduce)**: Vulkan, Turnip, SPIR-V, NIR, `metal2vulkan`, `AdrenoMetal`, or any multi-layer API translation wrapper.
- **Porting Branches**: Other GPU ports (e.g., `adreno740`, `adreno830`, `mali-*`) belong on separate branches; see [`docs/07-porting-other-gpus.md`](docs/07-porting-other-gpus.md).

---

## 2. Exact Host Build & Verification Procedure

### Prerequisites
- CMake >= 3.20, C++20 compiler (Apple Clang on macOS or Clang on Linux)
- Optional (enabled by default on host): LLVM with `llvm-config` (Homebrew LLVM at `/opt/homebrew/opt/llvm/bin/llvm-config` or on `$PATH`) for `snapmetal_compiler`, `snapmetal-airc`, `snapmetal_m2_tests`, and `snapmetal_m3_3d_tests`.
  - Note: The runtime driver (`snapmetal_core` + `NativeAdrenoMetal.bundle`) uses its own **zero-dependency in-process LLVM bitcode decoder** (`src/compiler/bitcode_air_reader.cpp`) and does **NOT** link against LLVM at runtime!

### Build & Run All 8 Host Tests
```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```
- **Pass criteria**: `100% tests passed, 0 tests failed out of 8`.
- All 8 tests compile with `-Wall -Wextra -Werror -Wpedantic`. Never weaken compiler warning flags.

### Optional External Shader Fixture Testing
If you have lawfully obtained local `.air` or iOS rootfs `.metallib` files for extra compiler stress testing:
```bash
SNAPMETAL_TEST_AIR=/path/to/sample.air \
SNAPMETAL_IOS_ROOTFS=/path/to/mounted/ios_rootfs \
ctest --test-dir build --output-on-failure
```
When those env vars are unset, optional external-fixture subtests skip cleanly and all 8 suites still pass 100%.

### Inspecting Compiled IR3 for Any Shader
```bash
# Compile a .metallib / .air / .bc / .ll file and inspect SnapIR + A750 IR3
./build/snapmetal-airc /path/to/default.metallib --entry <function_name> --dump-ir3
```

---

## 3. Exact iOS `arm64e` Cross-Compilation & Packaging Procedure

### Prerequisites
- macOS host with **Xcode 27+ (iPhoneOS 27.0 SDK)**; older SDKs cannot compile the iOS 27 `MTLDevice` surface under `-Werror`.
- Run `python3 scripts/preflight.py --ios` (add `--full` for Step 3B) first; it reports every missing tool/input with the fix.
- Xcode is resolved from `--developer-dir`, `$DEVELOPER_DIR`, `xcode-select -p`, `/Applications/Xcode-beta.app`, `/Applications/Xcode.app` (first one with an iPhoneOS SDK >= 27.0), e.g.:
  ```bash
  export DEVELOPER_DIR=/path/to/Xcode.app/Contents/Developer   # only if auto-detection picks the wrong one
  ```
- Optional target override (defaults to `arm64e-apple-ios27.0`):
  ```bash
  export SNAPMETAL_IOS_TARGET=arm64e-apple-ios27.0
  ```

### Step 3A — Build Standalone `NativeAdrenoMetal.bundle` + `gpuaddon.bin` (`--bundle-only`)
Use this when verifying iOS compilation, linkage, ad-hoc codesigning, and `NGPUADD2` packaging without a kernel workspace:
```bash
PYTHONDONTWRITEBYTECODE=1 python3 scripts/build-and-package-snapmetal.py \
  --bundle-only \
  --output ./out/snapmetal-bundle
```
What this script guarantees automatically:
1. Compiles all 14 core C++20 units (`-O3 -DNDEBUG -std=c++20 -DSNAPMETAL_WITH_IOKIT=1 -fPIC`) and links `libsnapmetal.dylib` (`@loader_path/libsnapmetal.dylib`).
2. Compiles `src/ios/snapmetal_metal_bundle.mm` (`-fobjc-arc -x objective-c++`) and links `NativeAdrenoMetal` (`-bundle`, allowing unresolved `_OBJC_CLASS_$__MTLDevice` / `_OBJC_METACLASS_$__MTLDevice` resolved by Metal.framework at load time).
3. Runs `otool -L` to **fail-fast** if any forbidden dependency (`Versions/A/IOKit`, `vulkan`, `freedreno`, `turnip`, `moltenvk`, `metal2vulkan`) ever leaks in.
4. Ad-hoc codesigns the three Mach-Os (`libsnapmetal.dylib`, `libhouji_display.dylib`, `NativeAdrenoMetal`) with `--pagesize 4096` (required by iOS/XNU 4 KiB trustcache verification) and extracts their 40-hex SHA-1 `CDHash`es (reference: `1e973fa8…c85a`, `4ac2fecb…bf1a`, `6e5df505…78f7`).
5. Packs `NativeAdrenoMetal.bundle/`, `NativeAdrenoMetal.publish`, and `NativeAdrenoMetal.clients` into `gpuaddon.bin` (`NGPUADD2` zlib archive).

### Step 3B — Full Integration Package (For UniXNU / Native iOS Kernel Image)
When integrating with a UniXNU / native iOS kernel build that mounts `gpuaddon.bin` and verifies `owner-trust.bundle`. Two inputs are not in the repo (Apple trust caches; UniXNU helper scripts) — fetch/derive them first:
```bash
python3 scripts/fetch-unixnu-tools.py                     # third_party/unixnu/, pinned commit + sha256
python3 scripts/make-apple-trust-bundle.py --ipsw /path/to/iPhone17,1_27.0.1_24A446_Restore.ipsw
PYTHONDONTWRITEBYTECODE=1 python3 scripts/build-and-package-snapmetal.py   # -> ./out/snapmetal-full
```
*(Or pass `--vpu33-firmware /path/to/vpu33_4v.mbn` if packing VPU firmware into the same `gpuaddon.bin`; `--workspace DIR` keeps the legacy `ios27-baseline/` layout.)* Never commit `inputs/`, `*.ipsw`, `*.trustcache` or the fetched UniXNU files (all git-ignored). See [`docs/06-build-and-usage.md`](docs/06-build-and-usage.md) section 5.

Required kernel-side contracts for `NativeAdrenoMetal.bundle` to boot and run iOS UI:
1. Kernel publishes `IOAcceleratorES` accepting `AGXDeviceUserClient` (`open_type = 0x4147`) implementing **NativeAdreno KMD ABI v2** (see [`docs/04-houji-kmd-abi.md`](docs/04-houji-kmd-abi.md) and `include/snapmetal/kmd_houji.hpp`).
2. Kernel loads `gpuaddon.bin` (`gpu-addon=1`) into `/System/Library/Extensions/` or its addon mount so Metal loads `NativeAdrenoMetal.bundle` (`NSPrincipalClass = NativeAdrenoMetalDevice`) for processes listed in `NativeAdrenoMetal.clients` (or all clients when published).
3. Kernel trustcache includes the exact 3 `CDHash`es reported in `runtime-assets.json` (`exact_added_cdhashes`).
4. **Display safety**: If using direct DPU scanout, do **NOT** retire swap `N+1` before hardware TE latches swap `N+1` (QuartzCore treats `swap_wait(N+1) == 0` as permission to overwrite surface `N` immediately, which will otherwise cause horizontal black-tile tears during GMEM scanout).

### Step 3C — Build Standalone CMake iOS Probe (`snapmetal-probe`)
```bash
./scripts/build-ios27.sh
```
Produces `build-ios27/snapmetal-probe` (flat `arm64e` binary for low-level M1 KMD/PM4/A2D/Compute bring-up before enabling full desktop Metal).

---

## 4. Building & Running On-Device Verification Apps

### `SnapMetalDiag` (64-Test Metal & Apple 8 Hardware Correctness Suite)
```bash
PYTHONDONTWRITEBYTECODE=1 python3 tools/snapmetal-diag/build.py
# Output: tools/snapmetal-diag/SnapMetalDiag.ipa
```
- Compiles `shaders.metal` into `default.metallib` via host Metal framework, compiles `main.mm` (`arm64e`), ad-hoc signs with 4096-byte pages, and packages `SnapMetalDiag.ipa`.
- Install on unlocked test device (`ideviceinstaller` or your installer tool) and verify **64/64 PASS** across Compute, 3D, GMEM, fb_fetch, Tile Shaders, Imageblock, Blur, Liquid Glass, and XR10.

### `SnapMetalPerf` (10-Scenario 120 Hz UI Stutter/Hitch & Thermal Profiler)
```bash
PYTHONDONTWRITEBYTECODE=1 python3 tools/snapmetal-perf/build.py
# Output: tools/snapmetal-perf/SnapMetalPerf.ipa
```
- Includes `CADisableMinimumFrameDurationOnPhone = true` for native 120 Hz `CADisplayLink`.
- Runs 10 stress scenarios (S01–S10: UIKit scrolling, backdrop blur, glass cards, 3D Metal, text/glyph raster, large IOSurface allocation, page transitions, mixed Glass+3D, touch latency, 45s thermal soak) plus background global compositor monitoring.
- Analyze captured syslog offline or live via `idevicesyslog`:
  ```bash
  # Live capture (requires libimobiledevice idevicesyslog)
  PYTHONDONTWRITEBYTECODE=1 python3 scripts/snapmetal-perf-profile.py --seconds 90 --save-log /tmp/run.log --report /tmp/report.md

  # Offline analysis (recommended: test smoothness WITHOUT live syslog first so diagnosticd does not consume 2 big cores!)
  PYTHONDONTWRITEBYTECODE=1 python3 scripts/snapmetal-perf-profile.py --analyze /tmp/run.log --report /tmp/report.md
  ```

---

## 5. Critical Adreno 750 Hardware Invariants (DO NOT VIOLATE)

Any AI agent editing SnapMetal on `adreno750` MUST preserve these verified hardware constraints:

1. **GMEM CCU Alignment (`kGmemOffsetAlign = 48 KiB`)**:
   - Defined in `include/snapmetal/a750_hw.hpp`. Adreno 750 has **6 CCUs**; `lcm(16 KiB, 6 × 4 KiB) = 48 KiB`. Reducing this breaks `TILE6_2` framebuffer fetch (`fb_fetch`) and causes severe color corruption.
2. **No Full-Height Shadow Load-Skip**:
   - In `src/runtime.cpp` (`emit_recorded_pass_gmem`), when an unpadded horizontal target uses a full-height shadow BO (`sb.full_height == true`), **never** allow `pass_all_load_skip_ok` to skip non-dirty upper bins, or uninitialized black horizontal strips will be copied over the render target.
3. **VSC Binning End-of-Draws & 2-Slot Ping-Pong**:
   - Every VSC bin MUST emit `RM6_BIN_END_OF_DRAWS` (SQE VSD reset).
   - Non-low-jetsam processes ping-pong `vsc_slots_[2]` so frame `N+1` never overwrites frame `N`'s visibility streams while in flight.
4. **Cross-Process `MTLSharedEvent` Safety**:
   - Once an imported external `SnapSharedEvent` has been proven to be signaled externally (`ever_externally_signaled`), NEVER let a device-wide timeout circuit breaker drop its wait budget to `0 ms` (that causes tearing on live wallpaper/app surfaces).
5. **Compute/Blit IOSurface Synchronization**:
   - Any compute write texture (`compute_set_texture` with writable access) or blit copy into an imported `IOSurface` MUST set `cb_writes_iosurface_rt_ = true` so `commit()` drains before display scanout fences latch.
6. **Disk Shader Cache Isolation**:
   - Whenever IR3 codegen or binary shader metadata changes, bump `kDiskCacheVersion` in `src/runtime.cpp` (and update `tests/test_snapmetal_apple8.cpp`) so stale `.smir3` files in old version subdirectories cannot poison newly compiled shaders.
7. **Device Boot Safety**:
   - On physical hardware, ALWAYS prefer temporary RAM booting (`fastboot boot <boot.img>`) — NEVER overwrite persistent partitions (`fastboot flash`) during driver bring-up.

---

## 6. Runtime Environment Variables & Diagnostics

| Variable | Effect |
| --- | --- |
| `SNAPMETAL_SHADER_CACHE_DIR` | Override on-disk `.smir3` IR3 shader cache directory (used directly without version subdir when explicitly set) |
| `SNAPMETAL_DISABLE_DISK_CACHE=1` | Disable persistent `.smir3` disk shader cache |
| `SNAPMETAL_TEST_AIR` | Optional `.air` fixture path for host `ctest` |
| `SNAPMETAL_IOS_ROOTFS` | Optional mounted iOS rootfs path for system `.metallib` host compiler stress tests |
| `SNAPMETAL_TRACE=1` | Verbose per-shader trace output in host `snapmetal_m4_bitcode_tests` |

---

## 7. Quick File-to-Responsibility Map

- `include/snapmetal/a750_hw.hpp` — A750 chip geometry, PM4 opcodes, RM6 modes, magic registers, GMEM alignment.
- `src/pm4_encoder.cpp` — Zero-allocation PM4 `PKT4`/`PKT7` encoder with odd-parity checking.
- `src/kmd_houji.cpp` — Darwin IOKit KMD ABI v2 transport + `MockKmdTransport` + `GpuVaAllocator`.
- `src/gmem_planner.cpp` — Adreno 750 12 MiB GMEM bin/tile layout planner (`MTLStorageModeMemoryless`, `fb_fetch`, `horiz_unpadded`).
- `src/compiler/metallib_reader.cpp` — `MTLB` container & slice parser.
- `src/compiler/bitcode_air_reader.cpp` — In-process LLVM/Apple AIR bitcode decoder (no LLVM runtime dependency).
- `src/compiler/snap_ir.cpp` — Target-neutral SSA/CFG `SnapIR` representation.
- `src/compiler/ir3_isa.cpp` & `src/compiler/ir3_codegen.cpp` — Adreno 750 `IR3` instruction selection, FP16/FMA/SIMD/Quadgroup/Tile/Imageblock lowering, register allocation, hazard barriers.
- `src/a750_context.cpp` & `src/a750_3d.cpp` & `src/apple8_engines.cpp` — Context preamble, 3D/VSC state emission, Apple 8 compute/tile/blit engines.
- `src/runtime.cpp` — Device, BO pool, IOSurface import LRU + async BO reaper, command buffer deferred submit, GMEM/Sysmem execution, SharedEvent, disk IR3 cache.
- `src/ios/snapmetal_metal_bundle.mm` — ObjC++ `MTLDevice` / `MTLCommandQueue` / `MTLRenderCommandEncoder` / `MTLComputeCommandEncoder` / `MTLBlitCommandEncoder` / CoreAnimation SPI bridge.
