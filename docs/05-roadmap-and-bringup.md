# 05. SnapMetal Milestone Status (`v0.2.1-alpha` — `adreno750`)

## `v0.2.1-alpha` — Build Reproducibility (no driver changes)

No driver behaviour changes: the iOS bundle built from this tag has the same three CDHashes as `v0.2-alpha` and the reference device (`libsnapmetal.dylib` `4ac2fecb…bf1a`, `NativeAdrenoMetal` `6e5df505…78f7`, `libhouji_display.dylib` `1e973fa8…c85a`).
The only source edits are for Linux host builds (glibc defines `uint64_t` as `unsigned long`, Darwin as `unsigned long long`):
two `std::max(...)` calls in `src/runtime.cpp` now spell out `std::max<uint64_t>`, and two Apple-only perf members in `include/snapmetal/runtime.hpp` are marked `[[maybe_unused]]` (clang `-Wunused-private-field` under `-Werror`). On Darwin both are no-ops for code generation. `tests/test_snapmetal_m5_runtime.cpp` allocates its fake IOSurface backings page-aligned (glibc `malloc` does not page-align large blocks the way macOS does).

- [x] Builds from a clean clone without any local workspace: `--bundle-only`, `scripts/build-ios27.sh`, `SnapMetalDiag`/`SnapMetalPerf`, host `ctest`.
- [x] Full runtime-assets package no longer depends on a private `ios27-baseline/` workspace: UniXNU helpers via `scripts/fetch-unixnu-tools.py` (pinned + SHA-256), Apple trust caches via `scripts/make-apple-trust-bundle.py` (from the IPSW, never committed), default allowlist in `config/NativeAdrenoMetal.clients`. With the reference inputs it reproduces the Xiaomi 14 v46 Stage 1 `gpuaddon.bin` / `owner-trust.bundle` byte for byte.
- [x] `scripts/preflight.py` checks toolchain (Xcode 27+ / iPhoneOS 27.0 SDK, CMake, LLVM) and external inputs; build scripts auto-detect Xcode instead of assuming `/Applications/Xcode-beta.app`.
- [x] `scripts/build-ios27.sh` and the other entry scripts are executable in git.
- [x] Linux host build: zero-LLVM configuration builds and passes 6/6 suites on Ubuntu 24.04 aarch64 (clang 18); the LLVM-based compiler needs LLVM 23+ (`scripts/preflight.py` checks it).
- [x] `scripts/fetch-unixnu-tools.py` falls back to the GitHub contents API when raw.githubusercontent.com is unreachable.

## Completed in `v0.2-alpha` (`adreno750` Primary Branch)

- [x] **Source ↔ device parity**: `scripts/build-and-package-snapmetal.py --bundle-only` on this tree reproduces the exact code-signing CDHashes of the SnapMetal bundle running on the reference Xiaomi 14 build:
  - `libsnapmetal.dylib` = `4ac2fecb3148db7f04227222d0c568a67854bf1a`
  - `NativeAdrenoMetal` (bundle executable) = `6e5df5059808d7404029f75aacf9f1d2f5a678f7`
  - `libhouji_display.dylib` = `1e973fa8f44ebc7ec8fd43724a80857fd631c85a`
- [x] **Verified on device** (user-confirmed or confirmed by device logs):
  - Per-render-pass PM4 buffer grows dynamically (512 KiB → 8 MiB) with a multi-bin IB2 guard — fixes Compass corruption and `Pm4Overflow`.
  - Separate writable `safe_sink_bo_` (the zero page `safe_zero_bo_` stays read-only) — fixes Safari black pages and SMMU write faults.
  - `b3a8` two-plane (color + alpha) surfaces: 64-byte-aligned plane 1, per-command-buffer re-unpack for `seed == 0` surfaces, alpha plane carried through texture views — fixes Safari black buttons, scroll misplacement and bottom color bars.
  - XR10 `xr10_bgr32_a8_unpack/pack` no longer emit Cat6 `type=7` loads (now `ldg.u32` + shifts).
  - BO CPU mappings prefer `0x301` (copy-back) with `0x001` fallback (`0x401`/`0x101` removed), with `dc cvac` for non-coherent CPU writes — ends a `backboardd` `SIGBUS` boot loop.
  - Device-specific (`src/ios/houji_display_hooks.mm` → `libhouji_display.dylib`, Xiaomi 14 only): display corner radius (41.333 pt) and Dynamic Island geometry.
- [x] **Included, not yet individually verified on device**: Cat5 `isam` bit 18 fix; U16 `shfl.up/down` widening; `fixed_frag_lph_cph` parse cache and `apply_color_opcode` constant folding; BO reclamation with high-water-mark `dc civac`; bindless slot refresh on `replace_region` orphaning; background BO reaper; `SnapCommandQueue` worker self-destruct use-after-free fix; private intermediate textures default to non-UBWC; CoreImage dynamic-library (`MTLLibraryTypeDynamic`) support; per-pipeline `GRAS_SC_CNTL.SINGLE_PRIM_MODE`.

## Known Issues in `v0.2-alpha`

- [ ] **Liquid Glass black blocks / jagged black stripes** during glass morphing and app launch. Persists with every runtime safety switch tested on device (sysmem-only, no VSC/SDS, full barriers, no UBWC, synchronous command buffers, forced D-cache flush). Under investigation.
- [ ] Odd-width private texture readback (`blit_copy_texture_to_buffer`) can fault on an unaligned copy (`SIGBUS`).
- [ ] Sysmem `fb_fetch` pipelines use `GRAS_SC_CNTL.SINGLE_PRIM_MODE = FLUSH_PER_OVERLAP`; sysmem feedback loops likely need `FLUSH_PER_OVERLAP_AND_OVERWRITE`. Under investigation.

## Completed in `v0.1-alpha` (`adreno750` Primary Branch)

- [x] **M0 — Single-Layer Foundation & Host Verification**:
  - Zero Vulkan / Turnip / SPIR-V / NIR / metal2vulkan / AdrenoMetal dependencies;
  - Adreno 750 (`FD750`, `a7xx_gen3`) hardware register definitions, PM4 `PKT4`/`PKT7` odd-parity encoder, `GpuVaAllocator`, `KmdTransport` / `MockKmdTransport`, GMEM tile planner (`MTLStorageModeMemoryless`), `ir3` ISA encoder, and lock-free dirty-bit Metal state tracker.
- [x] **M1 — Native Adreno 750 Hardware Bring-Up**:
  - Native Darwin `IOKit` backend (`IOAcceleratorES` / `AGXDeviceUserClient`, `open_type=0x4147`, KMD ABI v2);
  - Full A750 preamble (`FD750` magic registers + UCHE windows), `CP_BLIT` / `A2D`, `CP_EXEC_CS`, and `snapmetal-probe` hardware self-test suite.
- [x] **M2 — Native `AIR → SnapIR → Adreno 750 IR3` Single-Pass Compiler**:
  - Zero-dependency in-process LLVM/Apple AIR bitcode & `.metallib` (`MTLB`) reader (`bitcode_air_reader.cpp` + `metallib_reader.cpp`), plus optional host LLVM `snapmetal-airc` CLI;
  - Native FP16 (`half` → `hrN`) preservation, FMA fusion (`mad.f16`/`mad.f32`), split full/half register allocator, `(ss)`/`(sy)` hazard synchronization, helper-function inlining, SIMD/Quadgroup (`simd_shuffle`, `quad_shuffle`, `quadgroup_index_in_threadgroup`), and persistent versioned disk IR3 cache (`v3515`).
- [x] **M3 — Complete Apple 8 (`MTLGPUFamilyApple8`) Metal Bundle & SPI**:
  - Standalone `NativeAdrenoMetal.bundle` (`snapmetal_metal_bundle.mm` + `libsnapmetal.dylib`) implementing public Metal API and CoreAnimation / QuartzCore / RenderBox / SwiftUI / PaperBoardUI SPIs;
  - Zero-copy `IOSurface` → `MTLTexture` binding (`BoImport`), native GMEM `[[color(n)]]` programmable blending / framebuffer fetch (`TILE6_2`, 48 KiB CCU alignment), native Tile Shaders (`dispatchThreadsPerTile`), Imageblock (`imageblock_data` / `imageblock_slice`), XR10 (`BGRA10_XR` / `BGR10_XR` / `BGRA10_XR_sRGB`), and `MTLSharedEvent` cross-process synchronization.
- [x] **M4 — 120 Hz Desktop, HW VSC Binning & Verification**:
  - Hardware Visibility Stream Compression (VSC) binning with 2-slot ping-pong (`CP_SET_VISIBILITY_OVERRIDE`, `CP_BIN_DATA5_OFFSET`, `RM6_BIN_END_OF_DRAWS`);
  - Verified on host (`ctest` 8/8 suites, 292/293 real system shader M1 Pro pixel-diff equivalence) and on physical Xiaomi 14 (`houji`, SM8650, Adreno 750, 1200×2670 @ 120.66 Hz) with `SnapMetalDiag` (64/64) and `SnapMetalPerf` (10-scenario 120 Hz UI & thermal profiler).

## Open Roadmap & Community Porting Branches

- [ ] **`adreno740` / `adreno730` / `adreno725`**: Port A7xx Gen2/Gen1 magic registers, CCU/GMEM geometry, and PM4/VSC deltas;
- [ ] **`adreno830` (`a8xx`)**: Adapt next-generation Adreno GMEM/VSC/IR3 ISA encodings;
- [ ] **Non-Adreno GPUs (`mali-*`, `powervr-*`, etc.)**: Reuse SnapMetal's GPU-agnostic `MetallibReader` → `BitcodeAirReader` → `SnapIR` → `MetalState` → `NativeAdrenoMetal` frontend while implementing target ISA/command-stream/KMD backends (see [`07-porting-other-gpus.md`](07-porting-other-gpus.md)).
