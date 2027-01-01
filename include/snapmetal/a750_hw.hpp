#pragma once

#include <cstdint>
#include <cstddef>

namespace snapmetal::a750 {

/// Adreno 750 (FD750, a7xx_gen3, Snapdragon 8 Gen 3 / houji) hardware constants
/// verified from Mesa Freedreno `freedreno_devices.py` and `adreno_pm4.xml`.
inline constexpr uint32_t kChipId = 0x43051401u;
inline constexpr uint32_t kGmemBytes = 3u * 1024u * 1024u; // 3 MiB on-chip GMEM
inline constexpr uint32_t kNumCcu = 6u;
inline constexpr uint32_t kTileAlignW = 96u;
inline constexpr uint32_t kTileAlignH = 32u;
inline constexpr uint32_t kTileMaxW = 2016u;
inline constexpr uint32_t kTileMaxH = 2032u;
inline constexpr uint32_t kNumVscPipes = 32u;
inline constexpr uint32_t kCsSharedMemBytes = 32u * 1024u;
inline constexpr uint32_t kWaveGranularity = 2u;
inline constexpr uint32_t kFibersPerSp = 128u * 2u * 16u; // 4096
inline constexpr uint32_t kHighestBankBit = 16u;
inline constexpr uint32_t kRegSizeVec4 = 96u;
inline constexpr uint32_t kInstrCacheSize = 127u;
inline constexpr uint32_t kMaxDrawStates = 64u;
// Adreno 750 has 6 CCUs; each CCU's GMEM slice requires 4 KiB alignment (`kNumCcu * 4 KiB = 24 KiB`).
// Using 48 KiB (`lcm(16 KiB, 6 * 4 KiB) = 0xc000`) aligns every attachment base (`RB_MRT_BASE_GMEM`,
// depth/stencil GMEM base, and UCHE `TILE6_2` fb_fetch descriptors) cleanly across all 6 CCUs.
inline constexpr uint32_t kGmemOffsetAlign = kNumCcu * 8u * 1024u; // 48 KiB (0xc000)
inline constexpr uint32_t kGmemCcuColorCacheBytes = kGmemBytes / 8u; // EIGHTH fraction
inline constexpr uint64_t kGmemBase = 0x01000000ull; // UCHE on-chip GMEM SRAM aperture (3 MiB)

/// PM4 packet type prefixes (`adreno_common.xml` / `freedreno_pm4.h`).
inline constexpr uint32_t kPktType4 = 0x40000000u;
inline constexpr uint32_t kPktType7 = 0x70000000u;

/// Verified PM4 opcodes for Adreno A7xx (`adreno_pm4.xml`).
enum class Pm4Opcode : uint8_t {
    CP_NOP = 0x10,
    CP_WAIT_MEM_WRITES = 0x12,
    CP_WAIT_FOR_ME = 0x13,
    CP_THREAD_CONTROL = 0x17,
    CP_RESOURCE_LIST = 0x18,
    CP_BV_BR_COUNT_OPS = 0x1b,
    CP_SKIP_IB2_ENABLE_GLOBAL = 0x1d,
    CP_SKIP_IB2_ENABLE_LOCAL = 0x23,
    CP_WAIT_FOR_IDLE = 0x26,
    CP_DRAW_INDIRECT = 0x28,
    CP_DRAW_INDX_INDIRECT = 0x29,
    CP_DRAW_INDIRECT_MULTI = 0x2a,
    CP_BLIT = 0x2c,
    CP_SET_BIN_DATA5_OFFSET = 0x2e,
    CP_SET_BIN_DATA5 = 0x2f,
    CP_LOAD_STATE6_GEOM = 0x32,
    CP_EXEC_CS = 0x33,
    CP_LOAD_STATE6_FRAG = 0x34,
    CP_SET_SUBDRAW_SIZE = 0x35,
    CP_LOAD_STATE6 = 0x36,
    CP_DRAW_INDX_OFFSET = 0x38,
    CP_REG_TEST = 0x39,
    CP_MEM_WRITE = 0x3d,
    CP_REG_TO_MEM = 0x3e,
    CP_INDIRECT_BUFFER = 0x3f,
    CP_EXEC_CS_INDIRECT = 0x41,
    CP_MEMCPY = 0x75, ///< [dwords, src lo, src hi, dst lo, dst hi] (adreno_pm4.xml, A6XX-)
    CP_SET_DRAW_STATE = 0x43,
    CP_COND_EXEC = 0x44,
    CP_EVENT_WRITE7 = 0x46,
    CP_COND_REG_EXEC = 0x47,
    CP_MEM_TO_SCRATCH_MEM = 0x49,
    CP_SET_AMBLE = 0x55,
    CP_SET_PSEUDO_REG = 0x56,
    CP_CONTEXT_REG_BUNCH = 0x5c,
    CP_SET_MODE = 0x63,
    CP_SET_VISIBILITY_OVERRIDE = 0x64,
    CP_SET_MARKER = 0x65,
};

/// Render mode values passed in `CP_SET_MARKER` (`adreno_pm4.xml` RM6_*).
enum class RenderMode : uint32_t {
    RM6_DIRECT_RENDER = 1,
    RM6_BIN_VISIBILITY = 2,
    RM6_BIN_DIRECT = 3,
    RM6_BIN_RENDER_START = 4,
    RM6_BIN_END_OF_DRAWS = 5,
    RM6_BIN_RESOLVE = 6,
    RM6_BIN_RENDER_END = 7,
    RM6_COMPUTE = 8,
    RM6_BLIT2DSCALE = 12,
    RM6_IB1LIST_START = 13,
    RM6_IB1LIST_END = 14,
    RM7_BIN_VISIBILITY_END = 15,
};

/// A7xx `CP_BV_BR_COUNT_OPS` operations (`adreno_pm4.xml`).
enum class PipeCountOp : uint32_t {
    ClearBvBr = 1u,
    SetBrOffset = 2u,
    BrWaitForBv = 3u,
    BvWaitForBr = 4u,
};

/// A7xx `CP_EVENT_WRITE7` word-0 BV/BR counter increment flags (`adreno_pm4.xml`).
inline constexpr uint32_t kEventIncBvCount = 1u << 16;
inline constexpr uint32_t kEventIncBrCount = 1u << 17;

/// A7xx `CP_SET_MARKER` hardware ray tracing flags (`adreno_pm4.xml`).
inline constexpr uint32_t kCpMarkerShaderUsesRt = 1u << 9;
inline constexpr uint32_t kCpMarkerRtWaStart = 1u << 10;
inline constexpr uint32_t kCpMarkerRtWaEnd = 1u << 11;

/// `CP_THREAD_CONTROL` thread selection (`adreno_pm4.xml`).
enum class CpThread : uint32_t {
    Br = 1u,
    Bv = 2u,
    Both = 3u,
};

/// A7xx `vgt_event_type` values (`adreno_pm4.xml`).
enum class A7xxEvent : uint8_t {
    DummyEvent = 0x01,
    ZpassDone = 0x15,
    RbDoneTs = 0x16,
    CcuInvalidateDepth = 0x18,
    CcuInvalidateColor = 0x19,
    CcuResolveClean = 0x1a,
    CcuFlushDepth = 0x1c,
    CcuFlushColor = 0x1d,
    CcuResolve = 0x1e,
    CcuEndResolveGroup = 0x1f,
    CcuCleanDepth = 0x20,
    CcuCleanColor = 0x21,
    LrzFlipBuffer = 0x24,
    LrzClear = 0x25,
    LrzCacheFlush = 0x26,
    LrzCacheInvalidate = 0x28,
    VscBinningStart = 0x2c,
    VscBinningEnd = 0x2d,
    CacheClean = 0x31,
    CacheFlush7 = 0x32,
    CacheInvalidate7 = 0x33,
    SubpassFence = 0x35, // A740+/A750+: RB-ordered GMEM-only UCHE invalidate + FS wait (no WFI)
    DebugLabel = 0x3f,
};

/// A7xx `a6xx_format` values (`a6xx_enums.xml`).
enum class A7xxFormat : uint8_t {
    FmtA8Unorm = 0x02,
    Fmt8Unorm = 0x03,
    Fmt8Snorm = 0x04,
    Fmt8Uint = 0x05,
    Fmt8Sint = 0x06,
    Fmt4444Unorm = 0x08,
    Fmt5551Unorm = 0x0a,
    Fmt1555Unorm = 0x0c,
    Fmt565Unorm = 0x0e,
    Fmt88Unorm = 0x0f,
    Fmt88Snorm = 0x10,
    Fmt88Uint = 0x11,
    Fmt88Sint = 0x12,
    Fmt16Unorm = 0x15,
    Fmt16Snorm = 0x16,
    Fmt16Float = 0x17,
    Fmt16Uint = 0x18,
    Fmt16Sint = 0x19,
    Fmt888Unorm = 0x21,
    Fmt888Snorm = 0x22,
    Fmt888Uint = 0x23,
    Fmt888Sint = 0x24,
    Fmt8888Unorm = 0x30,
    Fmt8888Snorm = 0x32,
    Fmt8888Uint = 0x33,
    Fmt8888Sint = 0x34,
    Fmt999E5Float = 0x35,
    Fmt1010102Unorm = 0x36,
    Fmt1010102UnormDest = 0x37,
    Fmt1010102Snorm = 0x39,
    Fmt1010102Uint = 0x3a,
    Fmt111110Float = 0x42,
    Fmt1616Unorm = 0x43,
    Fmt1616Snorm = 0x44,
    Fmt1616Float = 0x45,
    Fmt1616Uint = 0x46,
    Fmt1616Sint = 0x47,
    Fmt32Float = 0x4a,
    Fmt32Uint = 0x4b,
    Fmt32Sint = 0x4c,
    Fmt161616Unorm = 0x58,
    Fmt161616Snorm = 0x59,
    Fmt161616Float = 0x5a,
    Fmt161616Uint = 0x5b,
    Fmt161616Sint = 0x5c,
    Fmt16161616Unorm = 0x60,
    Fmt16161616Snorm = 0x61,
    Fmt16161616Float = 0x62,
    Fmt16161616Uint = 0x63,
    Fmt16161616Sint = 0x64,
    Fmt3232Float = 0x67,
    Fmt3232Uint = 0x68,
    Fmt3232Sint = 0x69,
    Fmt323232Uint = 0x72,
    Fmt323232Sint = 0x73,
    Fmt323232Float = 0x74,
    Fmt32323232Float = 0x82,
    Fmt32323232Uint = 0x83,
    Fmt32323232Sint = 0x84,
    // Packed 4:2:2 YUV/RGB sampled formats (`a6xx_enums.xml`)
    FmtG8R8B8R8_422Unorm = 0x8c, // UYVY ('2vuy' / MTLPixelFormatBGRG422)
    FmtR8G8R8B8_422Unorm = 0x8d, // YUYV ('yuvs' / MTLPixelFormatGBGR422)
    // ETC2 / EAC compressed formats (`a6xx_enums.xml`)
    FmtEtc2Rg11Unorm = 0xab,
    FmtEtc2Rg11Snorm = 0xac,
    FmtEtc2R11Unorm = 0xad,
    FmtEtc2R11Snorm = 0xae,
    FmtEtc2Rgb8 = 0xb0,
    FmtEtc2Rgba8 = 0xb1,
    FmtEtc2Rgb8A1 = 0xb2,
    // BC / DXT / RGTC / BPTC compressed formats (`a6xx_enums.xml`)
    FmtDxt1 = 0xb3,
    FmtDxt3 = 0xb4,
    FmtDxt5 = 0xb5,
    FmtRgtc1Unorm = 0xb6,
    FmtRgtc1Snorm = 0xb8,
    FmtRgtc2Unorm = 0xba,
    FmtRgtc2Snorm = 0xbc,
    FmtBptcUfloat = 0xbe,
    FmtBptcFloat = 0xbf,
    FmtBptc = 0xc0,
    // ASTC compressed formats (`a6xx_enums.xml`)
    FmtAstc4x4 = 0xc1,
    FmtAstc5x4 = 0xc2,
    FmtAstc5x5 = 0xc3,
    FmtAstc6x5 = 0xc4,
    FmtAstc6x6 = 0xc5,
    FmtAstc8x5 = 0xc6,
    FmtAstc8x6 = 0xc7,
    FmtAstc8x8 = 0xc8,
    FmtAstc10x5 = 0xc9,
    FmtAstc10x6 = 0xca,
    FmtAstc10x8 = 0xcb,
    FmtAstc10x10 = 0xcc,
    FmtAstc12x10 = 0xcd,
    FmtAstc12x12 = 0xce,
};

/// A7xx `a6xx_2d_ifmt` values (`a6xx_enums.xml`).
enum class A2dIfmt : uint8_t {
    Unorm8 = 0x0,
    Unorm8Srgb = 0x1,
    Snorm8 = 0x2,
    Float16 = 0x3,
    Float32 = 0x4,
    Int8 = 0x5,
    Int16 = 0x6,
    Int32 = 0x7,
};

/// `SP_A2D_OUTPUT_INFO.IFMT_TYPE` values (`a6xx.xml`).
enum class A2dOutputIfmtType : uint8_t {
    Float = 0,
    Sint = 1,
    Uint = 2,
};

/// `a3xx_color_swap` values (`adreno_common.xml`).
enum class ColorSwap : uint8_t {
    Wzyx = 0,
    Wxyz = 1,
    Zyxw = 2,
    Xyzw = 3,
};

/// `a6xx_tile_mode` values (`a6xx_enums.xml`).
enum class TileMode : uint8_t {
    Linear = 0,
    Tile2 = 2, ///< On-chip GMEM tile layout (`TILE6_2`)
    Tile3 = 3, ///< Macro-tiled sysmem/UBWC layout (`TILE6_3`)
};

/// `CP_BLIT` operation values (`adreno_pm4.xml`).
enum class CpBlitOp : uint32_t {
    Fill = 0,
    Copy = 1,
    Scale = 3,
};

/// Disabled shader register ID (`a3xx_regid(63, 0)`).
inline constexpr uint8_t kUnusedRegId = 0xfcu;

/// Register write pair used for FD750 preamble / magic-reg initialization.
struct RegInitPair {
    uint16_t reg;
    uint32_t value;
};

} // namespace snapmetal::a750
