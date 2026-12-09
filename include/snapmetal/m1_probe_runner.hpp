#pragma once

#include "snapmetal/kmd_houji.hpp"

#include <cstdint>
#include <functional>

namespace snapmetal {

/// Executes the 4 pure-SnapMetal M1 Adreno 750 hardware probes over `kmd` and emits
/// `H27-GPU-MARK`-compatible progress codes:
/// - 0x6800: entry
/// - 0x6801: ABI v2 + FD750 device info verified
/// - 0x6802: 64 KiB BO allocated, GPUVA-mapped & CPU-mapped
/// - 0x6803: Test 1 (CP_MEM_WRITE loopback) PASS (0x68f1 on fail)
/// - 0x6700: Test 2 (Sysmem A2D 64x64 RGBA8 solid fill) PASS (0x68f2 on fail)
/// - 0x6702: Test 3 (Native IR3 mov+stg Compute Shader) PASS (0x68f3 on fail)
/// - 0x6710: Test 4 (Native IR3 ALU add.u+xor.b+stg Compute Shader) PASS
/// - 0x6711: ALL 4 hardware probes PASS
int run_m1_hardware_probe(kmd::KmdTransport& kmd,
                          const std::function<void(uint16_t)>& mark_fn = {});

} // namespace snapmetal
