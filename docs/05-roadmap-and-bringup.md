# 05. SnapMetal Milestone Status (`v0.1-alpha` — `adreno750`)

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
