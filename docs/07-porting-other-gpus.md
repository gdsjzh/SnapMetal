# 07. Porting SnapMetal to Other GPUs & Opening Community Branches

SnapMetal's **`adreno750`** branch (`v0.2.1-alpha`) is the flagship reference implementation for Qualcomm Adreno 750 (`FD750` / `a7xx_gen3`). Because SnapMetal is intentionally structured around a clean **Metal/AIR → SnapIR → Target Backend** boundary, porting to other Adreno generations or non-Adreno GPUs reuses the majority of the frontend, runtime, and Apple 8 Metal SPI stack.

> **Branch Policy**:
> - Keep `adreno750` strictly focused on Qualcomm Adreno 750 (`FD750`).
> - Open dedicated branches for new hardware targets — e.g., `adreno740`, `adreno730`, `adreno830`, `mali-immortalis`, `powervr`, etc.
> - We strongly recommend collaborating with a **capable reasoning/thinking LLM + AI coding harness** (see [`AGENTS.md`](../AGENTS.md)) when bringing up a new GPU backend.

---

## 1. GPU-Agnostic vs. GPU-Specific Layers

### Reusable As-Is (GPU-Agnostic)
| Module | Role |
| --- | --- |
| `src/compiler/metallib_reader.cpp` | Parses Apple `MTLB` containers and slices |
| `src/compiler/bitcode_air_reader.cpp` | Decodes LLVM / Apple AIR bitcode directly in-process (zero LLVM runtime dep) |
| `src/compiler/snap_ir.cpp` | Target-neutral SSA/CFG IR preserving native FP16, Apple 8 tile/imageblock, `fb_fetch`, SIMD/quadgroup ops |
| `include/snapmetal/metal_state.hpp` | Lock-free dirty-bit Metal render/compute state tracker |
| `src/ios/snapmetal_metal_bundle.mm` | Public Metal API + CoreAnimation / QuartzCore / RenderBox / SwiftUI / PaperBoardUI SPIs |
| `tools/snapmetal-diag/` & `tools/snapmetal-perf/` | Target-agnostic on-device 64-test Metal verification & 120 Hz performance profiler apps |

### Target-Specific Backend (Port Per GPU Family)
| Module | Effort for A7xx Family (`adreno740`/`730`) | Effort for New ISA (`adreno830`, `mali-*`, etc.) |
| --- | --- | --- |
| `include/snapmetal/a750_hw.hpp` | **Low**: Update chip ID, GMEM size, CCU count, `kGmemOffsetAlign`, `raw_magic_regs`, UCHE offsets | **Full**: Define target GPU hardware constants, packet opcodes, tile geometry |
| `src/pm4_encoder.cpp` | **Minimal**: Reuse PM4 `PKT4`/`PKT7` encoder | **Full**: Implement target command stream encoder (e.g., CSF/JM descriptors for Mali) |
| `src/gmem_planner.cpp` | **Low**: Update GMEM size (`2/3/4/12 MiB`) and CCU alignment (`lcm(16 KiB, CCU × 4 KiB)`) | **Medium**: Adapt tile-memory/on-chip buffer planner to target GPU |
| `src/a750_context.cpp` & `src/a750_3d.cpp` & `src/apple8_engines.cpp` | **Low–Medium**: Adjust preamble register list, VSC/binning regs, A2D/CCU cache flush masks | **Full**: Implement 3D/Compute/Blit/Tile/Imageblock state & draw/dispatch packets |
| `src/compiler/ir3_isa.cpp` & `src/compiler/ir3_codegen.cpp` | **Low**: Mostly shared across A7xx (`a7xx_gen1`/`gen2`/`gen3`); audit minor ISA/descriptor diffs | **Full**: Implement target ISA encoder, register allocator, and `SnapIR → Target` codegen |
| `src/kmd_houji.cpp` | **Minimal** (if using NativeAdreno KMD ABI v2) | **Medium**: Implement `KmdTransport` subclass for your target kernel's BO/VM/Submit/Fence/SharedEvent ABI |

---

## 2. Recommended Bring-Up Sequence for a New Branch

1. **Fork / Branch from `adreno750`**:
   ```bash
   git checkout -b <your-gpu-branch>  # e.g. adreno740, adreno830, mali-g720
   ```
2. **Stage M0 (Host Mock First)**:
   - Update hardware constants and register definitions; keep `ctest` **8/8 green** on `MockKmdTransport`.
3. **Stage M1 (Bare-Metal Hardware Probe)**:
   - Build and run `snapmetal-probe` on target hardware:
     1. Command-processor memory write loopback (`CP_MEM_WRITE` equivalent);
     2. 2D/Blit 64×64 `RGBA8_UNORM` fill + cache coherency readback;
     3. Minimal Compute shader (`mov` + global store + barrier + end) readback.
4. **Stage M2 (Shader Equivalence)**:
   - Validate `SnapIR → Target ISA` against Apple M1/M-series reference pixel outputs on Compute, 3D, Tile, Imageblock, Blur, and Liquid Glass shaders.
5. **Stage M3–M4 (Full Desktop + `SnapMetalDiag` 64/64 + `SnapMetalPerf` 120 Hz)**:
   - Package `NativeAdrenoMetal.bundle` via `scripts/build-and-package-snapmetal.py`, verify 64/64 in `SnapMetalDiag`, and profile real UI transitions with `SnapMetalPerf`.
6. **Pull Request / Branch Submission**:
   - Keep `adreno750` untouched unless fixing a shared frontend/compiler bug (submit shared fixes cleanly so all GPU branches benefit!).
   - Include host `ctest` results and on-device verification notes in your PR description.
