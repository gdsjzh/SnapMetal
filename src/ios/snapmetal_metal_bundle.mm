// Pure-SnapMetal ObjC++ NativeAdrenoMetal.bundle Runtime for Xiaomi 14 (houji, Adreno 750, iOS 27)
// Zero Vulkan, zero Turnip, zero metal2vulkan, zero AdrenoMetal.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurfaceRef.h>
#import <dispatch/dispatch.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include "snapmetal/runtime.hpp"
#include "houji_display_hooks.h"

namespace {
__attribute__((constructor)) void snapmetal_install_houji_display_hooks_fallback(void) {
    houji_install_display_hooks();
}
} // namespace

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <memory>
#include <mutex>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#if defined(__aarch64__) || defined(__arm64__)
#include <arm_neon.h>
#endif

// Compile-time ABI verification against iOS 27 <Metal/MTLCounters.h>
static_assert(sizeof(snapmetal::apple8::CounterSampleBufferStore::TimestampResult) ==
                  sizeof(MTLCounterResultTimestamp),
              "TimestampResult ABI must match MTLCounterResultTimestamp (8B)");
static_assert(sizeof(snapmetal::apple8::CounterSampleBufferStore::StageUtilizationResult) ==
                  sizeof(MTLCounterResultStageUtilization),
              "StageUtilizationResult ABI must match MTLCounterResultStageUtilization (48B)");
static_assert(offsetof(snapmetal::apple8::CounterSampleBufferStore::StageUtilizationResult, totalCycles) ==
                  offsetof(MTLCounterResultStageUtilization, totalCycles) &&
              offsetof(snapmetal::apple8::CounterSampleBufferStore::StageUtilizationResult, renderTargetCycles) ==
                  offsetof(MTLCounterResultStageUtilization, renderTargetCycles),
              "StageUtilizationResult field layout must match MTLCounterResultStageUtilization");
static_assert(sizeof(snapmetal::apple8::CounterSampleBufferStore::StatisticResult) ==
                  sizeof(MTLCounterResultStatistic),
              "StatisticResult ABI must match MTLCounterResultStatistic (64B)");
static_assert(offsetof(snapmetal::apple8::CounterSampleBufferStore::StatisticResult, tessellationInputPatches) ==
                  offsetof(MTLCounterResultStatistic, tessellationInputPatches) &&
              offsetof(snapmetal::apple8::CounterSampleBufferStore::StatisticResult, computeKernelInvocations) ==
                  offsetof(MTLCounterResultStatistic, computeKernelInvocations),
              "StatisticResult field layout must match MTLCounterResultStatistic");

// Exact 16-byte watermark struct matching Apple MTLTextureLayout encoding `{?=[2Q]}16@0:8`
// (returned directly in x0/x1 on ARM64e instead of 24-byte x8 indirect store!).
typedef struct {
    uint64_t words[2];
} SnapMTLTextureLayoutWatermark;
static_assert(sizeof(SnapMTLTextureLayoutWatermark) == 16u,
              "SnapMTLTextureLayoutWatermark must be exactly 16 bytes");

typedef struct {
    uint64_t location;
    uint64_t length;
} SnapMTL4BufferRange;
static_assert(sizeof(SnapMTL4BufferRange) == 16u,
              "SnapMTL4BufferRange must be exactly 16 bytes");

@interface SnapIOSurfaceSharedEventSPI : NSObject
- (instancetype)initWithOptions:(uint64_t)options;
- (instancetype)initWithMachPort:(mach_port_t)port;
@property (nonatomic) uint64_t signaledValue;
@property (nonatomic, readonly) mach_port_t eventPort;
@property (nonatomic, readonly) BOOL supportsRollback;
- (BOOL)waitUntilSignaledValue:(uint64_t)value timeoutMS:(uint64_t)ms;
- (void)notifyListener:(id)listener atValue:(uint64_t)value block:(void (^)(id, uint64_t))block;
@end

@interface SnapIOSurfaceSharedEventListenerSPI : NSObject
- (instancetype)initWithDispatchQueue:(dispatch_queue_t)queue;
@end

@interface _MTLDevice : NSObject
- (void)initLimits;
- (void)initFeatureQueries;
@end

@interface MTLFunctionConstantValues (SnapMetalPrivateSPI)
- (NSArray*)newIndexedConstantArray;
- (NSArray*)newNamedConstantArray;
@end

@interface SnapFuncConstItem : NSObject
- (NSUInteger)dataType;
- (void*)data;
- (NSUInteger)index;
- (NSString*)name;
@end

@implementation SnapFuncConstItem
- (NSUInteger)dataType { return 0; }
- (void*)data { return nullptr; }
- (NSUInteger)index { return 0; }
- (NSString*)name { return nil; }
@end

namespace {

snapmetal::runtime::SnapDevice* gDevice = nullptr;
id gDeviceObject = nil;
NSString* gDeviceName = @"Qualcomm Adreno 750 (SnapMetal)";
uint64_t gRegistryID = 0;
std::atomic<uint64_t> gNextTraceId{0x1000u};
std::atomic<bool> gMarkQueue{false};
std::atomic<bool> gMarkLib{false};
std::atomic<bool> gMarkFunc{false};
std::atomic<bool> gMarkBuf{false};
std::atomic<bool> gMarkTex{false};
std::atomic<bool> gMarkPipe{false};
std::atomic<bool> gMarkSurf{false};
std::atomic<bool> gMarkDraw{false};
std::atomic<bool> gMarkSubmit{false};

// Cached leaf Class pointers for O(1) hot-path type checks (avoids slow ObjC isKindOfClass: dispatch).
Class gClsSnapBuffer = Nil;
Class gClsSnapTexture = Nil;
Class gClsSnapSampler = Nil;
Class gClsSnapDepthStencil = Nil;
Class gClsSnapFunction = Nil;
Class gClsSnapRenderPipeline = Nil;
Class gClsSnapTilePipeline = Nil;
Class gClsSnapComputePipeline = Nil;
Class gClsSnapEvent = Nil;
Class gClsSnapSharedEvent = Nil;
Class gClsSnapFence = Nil;
Class gClsSnapArgumentEncoder = Nil;
Class gClsSnapIndirectCommandBuffer = Nil;
Class gClsSnapAccelerationStructure = Nil;
Class gClsSnapVisibleFunctionTable = Nil;
Class gClsSnapIntersectionFunctionTable = Nil;
Class gClsSnapFunctionHandle = Nil;
Class gClsSnapBinaryArchive = Nil;
Class gClsSnapDynamicLibrary = Nil;
Class gClsSnapPipelineLibrary = Nil;
Class gClsSnapCounterSampleBuffer = Nil;
Class gClsSnapRasterizationRateMap = Nil;
Class gClsSnapResidencySet = Nil;
Class gClsSnapIOFileHandle = Nil;
Class gClsSnapHeap = Nil;

static inline BOOL snap_is_cls(id obj, Class cls) noexcept {
    return obj != nil && object_getClass(obj) == cls;
}

bool is_backboardd_process() noexcept {
    static const bool val = []() noexcept {
        const char* prog = getprogname();
        return prog && std::strcmp(prog, "backboardd") == 0;
    }();
    return val;
}

struct RecentScanoutEntry {
    uint32_t surface_id = 0u;
    IOSurfaceRef surface = nullptr;
    uint64_t seq = 0u;
};
std::mutex gRecentScanoutMu;
std::array<RecentScanoutEntry, 8> gRecentScanoutSurfaces{};
uint64_t gRecentScanoutSeq = 0u;
std::atomic<uint32_t> gScanoutModeWidth{1200u};
std::atomic<uint32_t> gScanoutModeHeight{2670u};

void note_recent_scanout_surface(uint32_t surf_id, IOSurfaceRef surface) noexcept {
    if (!surf_id || !surface || !is_backboardd_process()) return;
    std::lock_guard<std::mutex> lock(gRecentScanoutMu);
    for (auto& e : gRecentScanoutSurfaces) {
        if (e.surface_id == surf_id && e.surface == surface) {
            e.seq = ++gRecentScanoutSeq;
            return;
        }
        if (e.surface_id == surf_id) {
            if (e.surface) CFRelease(e.surface);
            e.surface = (IOSurfaceRef)CFRetain(surface);
            e.seq = ++gRecentScanoutSeq;
            return;
        }
    }
    RecentScanoutEntry* victim = &gRecentScanoutSurfaces[0];
    for (auto& e : gRecentScanoutSurfaces) {
        if (!e.surface) {
            victim = &e;
            break;
        }
        if (e.seq < victim->seq) victim = &e;
    }
    if (victim->surface) CFRelease(victim->surface);
    victim->surface_id = surf_id;
    victim->surface = (IOSurfaceRef)CFRetain(surface);
    victim->seq = ++gRecentScanoutSeq;
}

IOSurfaceRef lookup_recent_scanout_surface(uint32_t surf_id) noexcept {
    if (!surf_id) return nullptr;
    std::lock_guard<std::mutex> lock(gRecentScanoutMu);
    for (auto& e : gRecentScanoutSurfaces) {
        if (e.surface_id == surf_id && e.surface) {
            e.seq = ++gRecentScanoutSeq;
            return (IOSurfaceRef)CFRetain(e.surface);
        }
    }
    return nullptr;
}

void clear_recent_scanout_surfaces() noexcept {
    std::lock_guard<std::mutex> lock(gRecentScanoutMu);
    for (auto& e : gRecentScanoutSurfaces) {
        if (e.surface) CFRelease(e.surface);
        e = RecentScanoutEntry{};
    }
}

void mark_once(std::atomic<bool>& flag, uint16_t code) noexcept {
    if (gDevice && !flag.exchange(true, std::memory_order_relaxed)) {
        gDevice->emit_marker(code);
    }
}

bool sibling_file_path(const char* name, char* out_path, size_t size) noexcept {
    Dl_info info{};
    if (!dladdr(reinterpret_cast<const void*>(&sibling_file_path), &info) || !info.dli_fname) {
        return false;
    }
    snprintf(out_path, size, "%s", info.dli_fname);
    char* slash = std::strrchr(out_path, '/'); // .../NativeAdrenoMetal.bundle/NativeAdrenoMetal
    if (!slash) return false;
    *slash = '\0';
    slash = std::strrchr(out_path, '/'); // .../addons/NativeAdrenoMetal.bundle
    if (!slash) return false;
    snprintf(slash + 1, size - static_cast<size_t>(slash + 1 - out_path), "%s", name);
    return access(out_path, R_OK) == 0;
}

bool is_listed_client() noexcept {
    // Allow all user-installed .app bundles to use native Adreno 750 Metal GPU
    // automatically while keeping system daemons controlled by NativeAdrenoMetal.clients.
    char exe_path[1024]{};
    uint32_t exe_size = static_cast<uint32_t>(sizeof(exe_path));
    if (_NSGetExecutablePath(exe_path, &exe_size) == 0) {
        if (std::strncmp(exe_path, "/private/var/containers/Bundle/Application/", 43) == 0 ||
            std::strncmp(exe_path, "/var/containers/Bundle/Application/", 35) == 0 ||
            std::strstr(exe_path, "/GPUExtension.appex/") != nullptr ||
            std::strstr(exe_path, "/WebContentExtension.appex/") != nullptr ||
            std::strstr(exe_path, "/MobileSafari.app/") != nullptr) {
            return true;
        }
    }
    char path[1024]{};
    if (!sibling_file_path("NativeAdrenoMetal.clients", path, sizeof(path))) return false;
    FILE* f = std::fopen(path, "r");
    if (!f) return false;
    char buf[2048]{};
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    buf[n] = '\0';
    const char* self = getprogname();
    if (!self) return false;
    for (char *save = nullptr, *tok = strtok_r(buf, " ,\t\r\n", &save); tok;
         tok = strtok_r(nullptr, " ,\t\r\n", &save)) {
        if (std::strcmp(tok, "*") == 0 || std::strcmp(tok, self) == 0) return true;
    }
    return false;
}

NSError* make_mtl_error(NSString* msg) {
    return [NSError errorWithDomain:@"org.snapmetal.NativeAdrenoMetal"
                               code:1
                           userInfo:@{NSLocalizedDescriptionKey : msg ?: @"SnapMetal error"}];
}

void abort_missing_selector(const char* cls_name, SEL selector) {
    const char* sel_name = selector ? sel_getName(selector) : "?";
    char reason[192]{};
    std::snprintf(reason, sizeof(reason), "snapmetal-missing-selector: [%s %s]",
                  cls_name ? cls_name : "?", sel_name ? sel_name : "?");
    NSLog(@"%s", reason);
    if (gDevice) {
        gDevice->record_error(snapmetal::runtime::SnapErrorCode::MissingSelector, 0, reason);
        gDevice->flush_diag_rows(true);
    }
    using AbortWithReasonFn = void (*)(uint32_t, uint64_t, const char*, uint64_t);
    static auto fn = reinterpret_cast<AbortWithReasonFn>(dlsym(RTLD_DEFAULT, "abort_with_reason"));
    if (fn) {
        fn(2u, 6ull, reason, 0ull); // OS_REASON_SIGNAL = 2, SIGABRT = 6
    }
}

// Populates ALL 65 fields of Apple's _MTLDevice::_limits ivar cleanly using runtime
// type-encoding inspection (never hardcoded struct offsets), with a safe non-zero fallback
// for any future `*Alignment*` field so division-by-alignment can never divide by zero.
void populate_device_limits(id device_obj) {
    Class base = objc_getClass("_MTLDevice");
    if (!base || !device_obj) return;
    Ivar ivar = class_getInstanceVariable(base, "_limits");
    if (!ivar) return;
    const char* enc = ivar_getTypeEncoding(ivar);
    if (!enc || *enc != '{') return;
    NSUInteger ivar_size = 0;
    NSUInteger ivar_align = 0;
    @try {
        NSGetSizeAndAlignment(enc, &ivar_size, &ivar_align);
    } @catch (NSException* ex) {
        (void)ex;
        return;
    }
    const ptrdiff_t ivar_off = ivar_getOffset(ivar);
    const size_t inst_size = class_getInstanceSize(base);
    if (ivar_off <= 0 || ivar_size == 0 ||
        static_cast<size_t>(ivar_off) + static_cast<size_t>(ivar_size) > inst_size) {
        return;
    }

    const char* eq = std::strchr(enc, '=');
    if (!eq) return;
    const char* p = eq + 1;
    size_t offset = 0;
    uint8_t* base_ptr = reinterpret_cast<uint8_t*>((__bridge void*)device_obj) + ivar_off;

    auto write_uint = [&](size_t field_off, char t, size_t sz, uint64_t val) {
        if (t == 'I' && sz == 4u) {
            const uint32_t v32 = static_cast<uint32_t>(val);
            std::memcpy(base_ptr + field_off, &v32, 4u);
        } else if (t == 'Q' && sz == 8u) {
            std::memcpy(base_ptr + field_off, &val, 8u);
        } else if (t == 'i' && sz == 4u) {
            const int32_t v32 = static_cast<int32_t>(val);
            std::memcpy(base_ptr + field_off, &v32, 4u);
        } else if (t == 'q' && sz == 8u) {
            const int64_t v64 = static_cast<int64_t>(val);
            std::memcpy(base_ptr + field_off, &v64, 8u);
        }
    };

    while (*p && *p != '}') {
        const char* name = nullptr;
        size_t nlen = 0u;
        if (*p == '"') {
            ++p;
            name = p;
            while (*p && *p != '"') ++p;
            if (*p != '"') return;
            nlen = static_cast<size_t>(p - name);
            ++p;
        }
        const char* type_start = p;
        size_t sz = 0u;
        size_t al = 1u;
        const char t = *p;
        if (t == '{' || t == '[') {
            const char open_ch = t;
            const char close_ch = (t == '{') ? '}' : ']';
            int depth = 0;
            do {
                if (*p == open_ch) ++depth;
                else if (*p == close_ch) --depth;
                ++p;
            } while (*p && depth > 0);
            if (depth != 0) return;
            std::string sub_enc(type_start, static_cast<size_t>(p - type_start));
            NSUInteger sub_sz = 0u;
            NSUInteger sub_al = 1u;
            @try {
                NSGetSizeAndAlignment(sub_enc.c_str(), &sub_sz, &sub_al);
            } @catch (NSException* ex) {
                (void)ex;
                return;
            }
            sz = static_cast<size_t>(sub_sz);
            al = std::max<size_t>(1u, static_cast<size_t>(sub_al));
            offset = (offset + al - 1u) & ~(al - 1u);
            if (offset + sz > ivar_size) return;
            if (name && nlen == 24u && std::memcmp(name, "maxThreadsPerThreadgroup", 24u) == 0 &&
                sz == sizeof(MTLSize)) {
                const MTLSize mt = MTLSizeMake(1024u, 1024u, 1024u);
                std::memcpy(base_ptr + offset, &mt, sizeof(mt));
            }
            offset += sz;
            continue;
        }
        ++p;
        switch (t) {
        case 'B': case 'c': case 'C': sz = 1u; al = 1u; break;
        case 's': case 'S':           sz = 2u; al = 2u; break;
        case 'I': case 'i': case 'f': sz = 4u; al = 4u; break;
        case 'Q': case 'q': case 'd': sz = 8u; al = 8u; break;
        default: return;
        }
        offset = (offset + al - 1u) & ~(al - 1u);
        if (offset + sz > ivar_size) return;

        if (name && nlen > 0u) {
            auto match = [&](const char* k) {
                return nlen == std::strlen(k) && std::memcmp(name, k, nlen) == 0;
            };
            auto contains_ci_alignment = [&]() -> bool {
                static constexpr const char* kNeedle = "Alignment";
                static constexpr size_t kNLen = 9u;
                if (nlen < kNLen) return false;
                for (size_t i = 0u; i + kNLen <= nlen; ++i) {
                    if (std::memcmp(name + i, kNeedle, kNLen) == 0) return true;
                }
                return false;
            };

            if (t == 'f' && sz == 4u) {
                float fv = 0.0f;
                bool matched_f = true;
                if (match("maxLineWidth")) fv = 1.0f;
                else if (match("maxPointSize")) fv = 511.0f;
                else matched_f = false;
                if (matched_f) std::memcpy(base_ptr + offset, &fv, 4u);
            } else if (t == 'I' || t == 'Q' || t == 'i' || t == 'q') {
                uint64_t v = 0ull;
                bool matched_u = true;
                if (match("maxFramebufferStorageBits")) v = 256ull;
                else if (match("linearTextureArrayAlignmentBytes")) v = 4096ull;
                else if (match("linearTextureArrayAlignmentSlice")) v = 4096ull;
                else if (match("maxTileBuffers")) v = 31ull;
                else if (match("maxTileTextures")) v = 32ull;
                else if (match("maxTileSamplers")) v = 16ull;
                else if (match("maxTileInlineDataSize")) v = 4096ull;
                else if (match("minTilePixels")) v = 256ull;
                else if (match("maxColorAttachments")) v = 8ull;
                else if (match("maxVertexAttributes")) v = 31ull;
                else if (match("maxVertexBuffers")) v = 31ull;
                else if (match("maxVertexTextures")) v = 32ull;
                else if (match("maxVertexSamplers")) v = 16ull;
                else if (match("maxVertexInlineDataSize")) v = 4096ull;
                else if (match("maxInterpolants")) v = 31ull;
                else if (match("maxFragmentBuffers")) v = 31ull;
                else if (match("maxFragmentTextures")) v = 32ull;
                else if (match("maxFragmentSamplers")) v = 16ull;
                else if (match("maxFragmentInlineDataSize")) v = 4096ull;
                else if (match("maxComputeBuffers")) v = 31ull;
                else if (match("maxComputeTextures")) v = 32ull;
                else if (match("maxComputeSamplers")) v = 16ull;
                else if (match("maxComputeInlineDataSize")) v = 4096ull;
                else if (match("maxComputeLocalMemorySizes")) v = 32768ull;
                else if (match("maxTotalComputeThreadsPerThreadgroup")) v = 1024ull;
                else if (match("maxComputeThreadgroupMemory")) v = 32768ull;
                else if (match("maxVisibilityQueryOffset")) v = 65536ull;
                else if (match("padmaxBufferLength")) v = 0ull;
                else if (match("minConstantBufferAlignmentBytes")) v = 64ull;
                else if (match("minBufferNoCopyAlignmentBytes")) v = 4096ull;
                else if (match("maxTextureWidth1D")) v = 16384ull;
                else if (match("maxTextureWidth2D")) v = 16384ull;
                else if (match("maxTextureHeight2D")) v = 16384ull;
                else if (match("maxFramebufferWidth")) v = 16384ull;
                else if (match("maxFramebufferHeight")) v = 16384ull;
                else if (match("maxTextureWidth3D")) v = 2048ull;
                else if (match("maxTextureHeight3D")) v = 2048ull;
                else if (match("maxTextureDepth3D")) v = 2048ull;
                else if (match("maxTextureDimensionCube")) v = 16384ull;
                else if (match("maxTextureLayers")) v = 2048ull;
                else if (match("linearTextureAlignmentBytes")) v = 64ull;
                else if (match("iosurfaceTextureAlignmentBytes")) v = 64ull;
                else if (match("iosurfaceReadOnlyTextureAlignmentBytes")) v = 64ull;
                else if (match("deviceLinearTextureAlignmentBytes")) v = 64ull;
                else if (match("deviceLinearReadOnlyTextureAlignmentBytes")) v = 64ull;
                else if (match("maxFunctionConstantIndices")) v = 65536ull;
                else if (match("maxComputeThreadgroupMemoryAlignmentBytes")) v = 16ull;
                else if (match("maxInterpolatedComponents")) v = 124ull;
                else if (match("maxTessellationFactor")) v = 64ull;
                else if (match("maxIndirectBuffers")) v = 31ull;
                else if (match("maxIndirectTextures")) v = 32ull;
                else if (match("maxIndirectSamplers")) v = 16ull;
                else if (match("maxIndirectSamplersPerDevice")) v = 2048ull;
                else if (match("maxArgumentBufferSamplerCount")) v = 2048ull;
                else if (match("maxFenceInstances")) v = 4096ull;
                else if (match("maxViewportCount")) v = 16ull;
                else if (match("maxCustomSamplePositions")) v = 4ull;
                else if (match("maxVertexAmplificationFactor")) v = 2ull;
                else if (match("maxVertexAmplificationCount")) v = 2ull;
                else if (match("maxTextureBufferWidth")) v = 268435456ull;
                else if (match("maxComputeAttributes")) v = 31ull;
                else if (match("maxIOCommandsInFlight")) v = 64ull;
                else if (match("maxPredicatedNestingDepth")) v = 8ull;
                else if (match("maxAccelerationStructureLevels")) v = 2ull;
                else if (match("maxConstantBufferArguments")) v = 31ull;
                else if (match("maxBufferLength")) v = 1024ull * 1024ull * 1024ull;
                else if (contains_ci_alignment()) v = 64ull;
                else matched_u = false;

                if (matched_u) write_uint(offset, t, sz, v);
            }
        }
        offset += sz;
    }
}

snapmetal::a750::BlendFactor map_blend_factor(MTLBlendFactor f) noexcept {
    using BF = snapmetal::a750::BlendFactor;
    switch (f) {
    case MTLBlendFactorZero: return BF::Zero;
    case MTLBlendFactorOne: return BF::One;
    case MTLBlendFactorSourceColor: return BF::SrcColor;
    case MTLBlendFactorOneMinusSourceColor: return BF::OneMinusSrcColor;
    case MTLBlendFactorSourceAlpha: return BF::SrcAlpha;
    case MTLBlendFactorOneMinusSourceAlpha: return BF::OneMinusSrcAlpha;
    case MTLBlendFactorDestinationColor: return BF::DstColor;
    case MTLBlendFactorOneMinusDestinationColor: return BF::OneMinusDstColor;
    case MTLBlendFactorDestinationAlpha: return BF::DstAlpha;
    case MTLBlendFactorOneMinusDestinationAlpha: return BF::OneMinusDstAlpha;
    case MTLBlendFactorBlendColor: return BF::ConstantColor;
    case MTLBlendFactorOneMinusBlendColor: return BF::OneMinusConstantColor;
    case MTLBlendFactorBlendAlpha: return BF::ConstantAlpha;
    case MTLBlendFactorOneMinusBlendAlpha: return BF::OneMinusConstantAlpha;
    case MTLBlendFactorSourceAlphaSaturated: return BF::SrcAlphaSaturate;
    case MTLBlendFactorSource1Color: return BF::Src1Color;
    case MTLBlendFactorOneMinusSource1Color: return BF::OneMinusSrc1Color;
    case MTLBlendFactorSource1Alpha: return BF::Src1Alpha;
    case MTLBlendFactorOneMinusSource1Alpha: return BF::OneMinusSrc1Alpha;
    default: return BF::One;
    }
}

snapmetal::a750::BlendOp map_blend_op(MTLBlendOperation op) noexcept {
    using BO = snapmetal::a750::BlendOp;
    switch (op) {
    case MTLBlendOperationAdd: return BO::Add;
    case MTLBlendOperationSubtract: return BO::Subtract;
    case MTLBlendOperationReverseSubtract: return BO::ReverseSubtract;
    case MTLBlendOperationMin: return BO::Min;
    case MTLBlendOperationMax: return BO::Max;
    default: return BO::Add;
    }
}

uint32_t pack_mtl_swizzle(MTLTextureSwizzleChannels sw) noexcept {
    if (sw.red == MTLTextureSwizzleRed && sw.green == MTLTextureSwizzleGreen &&
        sw.blue == MTLTextureSwizzleBlue && sw.alpha == MTLTextureSwizzleAlpha) {
        return 0u;
    }
    return 0x80000000u | (static_cast<uint32_t>(sw.red) & 0xfu) |
           ((static_cast<uint32_t>(sw.green) & 0xfu) << 4u) |
           ((static_cast<uint32_t>(sw.blue) & 0xfu) << 8u) |
           ((static_cast<uint32_t>(sw.alpha) & 0xfu) << 12u);
}

MTLTextureSwizzleChannels unpack_mtl_swizzle(uint32_t packed) noexcept {
    if ((packed & 0x80000000u) == 0u) {
        return MTLTextureSwizzleChannelsMake(MTLTextureSwizzleRed, MTLTextureSwizzleGreen,
                                             MTLTextureSwizzleBlue, MTLTextureSwizzleAlpha);
    }
    return MTLTextureSwizzleChannelsMake(
        static_cast<MTLTextureSwizzle>(packed & 0xfu),
        static_cast<MTLTextureSwizzle>((packed >> 4u) & 0xfu),
        static_cast<MTLTextureSwizzle>((packed >> 8u) & 0xfu),
        static_cast<MTLTextureSwizzle>((packed >> 12u) & 0xfu));
}

snapmetal::a750::VertexFormat map_vtx_format(MTLVertexFormat vf) noexcept {
    using VF = snapmetal::a750::VertexFormat;
    switch (vf) {
    case MTLVertexFormatFloat: return VF::Float1;
    case MTLVertexFormatFloat2: return VF::Float2;
    case MTLVertexFormatFloat3: return VF::Float3;
    case MTLVertexFormatFloat4: return VF::Float4;
    case MTLVertexFormatUChar4Normalized: return VF::UChar4Norm;
    case MTLVertexFormatUChar4Normalized_BGRA: return VF::UChar4NormBgra;
    case MTLVertexFormatUChar4: return VF::UChar4;
    case MTLVertexFormatHalf: return VF::Half1;
    case MTLVertexFormatHalf2: return VF::Half2;
    case MTLVertexFormatHalf3: return VF::Half3;
    case MTLVertexFormatHalf4: return VF::Half4;
    case MTLVertexFormatUShort2Normalized: return VF::UShort2Norm;
    case MTLVertexFormatUShort4Normalized: return VF::UShort4Norm;
    case MTLVertexFormatShort2Normalized: return VF::Short2Norm;
    case MTLVertexFormatShort4Normalized: return VF::Short4Norm;
    case MTLVertexFormatUShort2: return VF::UShort2;
    case MTLVertexFormatUShort4: return VF::UShort4;
    case MTLVertexFormatUChar: return VF::UChar1;
    case MTLVertexFormatUChar2: return VF::UChar2;
    case MTLVertexFormatUChar3: return VF::UChar3;
    case MTLVertexFormatUCharNormalized: return VF::UChar1Norm;
    case MTLVertexFormatUChar2Normalized: return VF::UChar2Norm;
    case MTLVertexFormatUChar3Normalized: return VF::UChar3Norm;
    case MTLVertexFormatChar: return VF::Char1;
    case MTLVertexFormatChar2: return VF::Char2;
    case MTLVertexFormatChar3: return VF::Char3;
    case MTLVertexFormatChar4: return VF::Char4;
    case MTLVertexFormatCharNormalized: return VF::Char1Norm;
    case MTLVertexFormatChar2Normalized: return VF::Char2Norm;
    case MTLVertexFormatChar3Normalized: return VF::Char3Norm;
    case MTLVertexFormatChar4Normalized: return VF::Char4Norm;
    case MTLVertexFormatUShort: return VF::UShort1;
    case MTLVertexFormatUShort3: return VF::UShort3;
    case MTLVertexFormatUShortNormalized: return VF::UShort1Norm;
    case MTLVertexFormatUShort3Normalized: return VF::UShort3Norm;
    case MTLVertexFormatShort: return VF::Short1;
    case MTLVertexFormatShort2: return VF::Short2;
    case MTLVertexFormatShort3: return VF::Short3;
    case MTLVertexFormatShort4: return VF::Short4;
    case MTLVertexFormatShortNormalized: return VF::Short1Norm;
    case MTLVertexFormatShort3Normalized: return VF::Short3Norm;
    case MTLVertexFormatUInt: return VF::UInt1;
    case MTLVertexFormatUInt2: return VF::UInt2;
    case MTLVertexFormatUInt3: return VF::UInt3;
    case MTLVertexFormatUInt4: return VF::UInt4;
    case MTLVertexFormatInt: return VF::Int1;
    case MTLVertexFormatInt2: return VF::Int2;
    case MTLVertexFormatInt3: return VF::Int3;
    case MTLVertexFormatInt4: return VF::Int4;
    case MTLVertexFormatUInt1010102Normalized: return VF::UInt1010102Norm;
    case MTLVertexFormatInt1010102Normalized: return VF::Int1010102Norm;
    default: return VF::Float4;
    }
}

static inline MTLResourceID make_mtl_resource_id(uint64_t raw) noexcept {
    MTLResourceID rid{};
    rid._impl = raw;
    return rid;
}

static inline snapmetal::a750::PrimitiveTopology map_mtl_primitive_type(MTLPrimitiveType t) noexcept {
    using PT = snapmetal::a750::PrimitiveTopology;
    switch (t) {
    case MTLPrimitiveTypePoint: return PT::PointList;
    case MTLPrimitiveTypeLine: return PT::LineList;
    case MTLPrimitiveTypeLineStrip: return PT::LineStrip;
    case MTLPrimitiveTypeTriangleStrip: return PT::TriangleStrip;
    case MTLPrimitiveTypeTriangle:
    default: return PT::TriangleList;
    }
}

static inline uint32_t map_mtl_indirect_command_types(MTLIndirectCommandType mt) noexcept {
    uint32_t out = snapmetal::apple8::kIcbCmdNone;
    if (mt & MTLIndirectCommandTypeDraw) out |= snapmetal::apple8::kIcbCmdDraw;
    if (mt & MTLIndirectCommandTypeDrawIndexed) out |= snapmetal::apple8::kIcbCmdDrawIndexed;
    if (mt & MTLIndirectCommandTypeDrawPatches) out |= snapmetal::apple8::kIcbCmdDrawPatches;
    if (mt & MTLIndirectCommandTypeDrawIndexedPatches) out |= snapmetal::apple8::kIcbCmdDrawIndexedPatches;
    if (mt & MTLIndirectCommandTypeConcurrentDispatch) out |= snapmetal::apple8::kIcbCmdConcurrentDispatch;
    if (mt & MTLIndirectCommandTypeConcurrentDispatchThreads) {
        out |= snapmetal::apple8::kIcbCmdConcurrentDispatchThreads;
    }
    if (mt & MTLIndirectCommandTypeDrawMeshThreadgroups) out |= snapmetal::apple8::kIcbCmdDrawMeshThreadgroups;
    if (mt & MTLIndirectCommandTypeDrawMeshThreads) out |= snapmetal::apple8::kIcbCmdDrawMeshThreads;
    return out;
}

static inline snapmetal::apple8::BlasVertexFormat map_mtl_attr_format_to_blas(MTLAttributeFormat fmt) noexcept {
    using BVF = snapmetal::apple8::BlasVertexFormat;
    switch (fmt) {
    case MTLAttributeFormatFloat2: return BVF::Float2;
    case MTLAttributeFormatFloat3: return BVF::Float3;
    case MTLAttributeFormatFloat4: return BVF::Float4;
    case MTLAttributeFormatHalf2: return BVF::Half2;
    case MTLAttributeFormatHalf3: return BVF::Half3;
    case MTLAttributeFormatHalf4: return BVF::Half4;
    default: return BVF::Float3;
    }
}

static inline uint32_t blas_vertex_format_default_stride(snapmetal::apple8::BlasVertexFormat fmt) noexcept {
    using BVF = snapmetal::apple8::BlasVertexFormat;
    switch (fmt) {
    case BVF::Float2: return 8u;
    case BVF::Float3: return 12u;
    case BVF::Float4: return 16u;
    case BVF::Half2: return 4u;
    case BVF::Half3: return 6u;
    case BVF::Half4: return 8u;
    default: return 12u;
    }
}

uint32_t snap_function_handle_id(const std::string& name) {
    static std::mutex mu;
    static std::unordered_map<std::string, uint32_t> table;
    static uint32_t next_id = 1u;
    std::lock_guard<std::mutex> lock(mu);
    auto it = table.find(name);
    if (it != table.end()) return it->second;
    const uint32_t assigned = next_id++;
    if (next_id == 0u || next_id >= 0xfffffff0u) next_id = 1u;
    table.emplace(name, assigned);
    return assigned;
}

std::shared_ptr<snapmetal::runtime::SnapBuffer> snap_make_bo_buffer_view(
    const std::shared_ptr<snapmetal::runtime::GpuBo>& bo, uint64_t len = 0u) {
    if (!bo) return nullptr;
    auto b = std::make_shared<snapmetal::runtime::SnapBuffer>();
    b->device = gDevice;
    b->bo = bo;
    b->offset = 0u;
    b->length = (len > 0u && len <= bo->bytes) ? len : bo->bytes;
    return b;
}

void build_arg_field_descs_from_struct(MTLStructType* st,
                                       std::vector<snapmetal::apple8::ArgumentFieldDesc>& out) {
    if (!st || !st.members) return;
    for (MTLStructMember* m in st.members) {
        if (!m) continue;
        snapmetal::apple8::ArgumentFieldDesc fd{};
        fd.index = static_cast<uint32_t>(m.argumentIndex);
        fd.data_type = static_cast<snapmetal::apple8::MetalDataType>(m.dataType);
        fd.array_length = 0u;
        if (m.dataType == MTLDataTypeArray) {
            MTLArrayType* at = [m arrayType];
            if (at) {
                fd.data_type = static_cast<snapmetal::apple8::MetalDataType>(at.elementType);
                fd.array_length = static_cast<uint32_t>(at.arrayLength);
            }
        }
        if (MTLTextureReferenceType* tr = [m textureReferenceType]) {
            fd.texture_type = static_cast<uint32_t>(tr.textureType);
            fd.access = static_cast<uint32_t>(tr.access);
        } else if (MTLPointerType* pt = [m pointerType]) {
            fd.access = static_cast<uint32_t>(pt.access);
            fd.constant_block_alignment = static_cast<uint32_t>(pt.alignment);
        }
        out.push_back(fd);
    }
}

std::vector<snapmetal::apple8::ArgumentFieldDesc> snap_default_generic_arg_fields(uint32_t count = 64u) {
    std::vector<snapmetal::apple8::ArgumentFieldDesc> fields;
    fields.reserve(count);
    for (uint32_t i = 0u; i < count; ++i) {
        snapmetal::apple8::ArgumentFieldDesc fd{};
        fd.index = i;
        fd.data_type = snapmetal::apple8::MetalDataType::Pointer;
        fields.push_back(fd);
    }
    return fields;
}

bool snap_decompress_io_bytes(MTLIOCompressionMethod method,
                              const uint8_t* src,
                              size_t src_len,
                              uint8_t* dst,
                              size_t dst_cap,
                              size_t* out_written) {
    if (!src || !dst || src_len == 0u || dst_cap == 0u) return false;
    // Dynamically resolve Apple libcompression (`compression_decode_buffer`) so the bundle
    // requires zero additional static link dependencies.
    using FnCompressionDecode = size_t (*)(uint8_t*, size_t, const uint8_t*, size_t, void*, int);
    static FnCompressionDecode decode_fn = []() noexcept -> FnCompressionDecode {
        void* h = dlopen("/usr/lib/libcompression.dylib", RTLD_LAZY | RTLD_LOCAL);
        if (!h) return nullptr;
        return reinterpret_cast<FnCompressionDecode>(dlsym(h, "compression_decode_buffer"));
    }();
    // Apple <compression.h> algorithm constants:
    //   COMPRESSION_LZ4 = 0x100, COMPRESSION_ZLIB = 0x205, COMPRESSION_LZMA = 0x306,
    //   COMPRESSION_LZFSE = 0x801, COMPRESSION_LZBITMAP = 0x702
    int alg = 0x205;
    switch (method) {
    case MTLIOCompressionMethodZlib: alg = 0x205; break;
    case MTLIOCompressionMethodLZFSE: alg = 0x801; break;
    case MTLIOCompressionMethodLZ4: alg = 0x100; break;
    case MTLIOCompressionMethodLZMA: alg = 0x306; break;
    case MTLIOCompressionMethodLZBitmap: alg = 0x702; break;
    default: alg = 0x205; break;
    }
    if (decode_fn) {
        const size_t n = decode_fn(dst, dst_cap, src, src_len, nullptr, alg);
        if (n > 0u) {
            if (out_written) *out_written = n;
            return true;
        }
    }
    if (method == MTLIOCompressionMethodZlib) {
        using FnUncompress = int (*)(uint8_t*, unsigned long*, const uint8_t*, unsigned long);
        static FnUncompress uncomp_fn = []() noexcept -> FnUncompress {
            void* h = dlopen("/usr/lib/libz.1.dylib", RTLD_LAZY | RTLD_LOCAL);
            if (!h) return nullptr;
            return reinterpret_cast<FnUncompress>(dlsym(h, "uncompress"));
        }();
        if (uncomp_fn) {
            unsigned long dest_len = static_cast<unsigned long>(dst_cap);
            if (uncomp_fn(dst, &dest_len, src, static_cast<unsigned long>(src_len)) == 0) {
                if (out_written) *out_written = static_cast<size_t>(dest_len);
                return true;
            }
        }
    }
    return false;
}

} // namespace

// ---- Architecture & Pipeline Reflection ----

@interface SnapMTLArchitecture : MTLArchitecture {
@public
    NSString* _archName;
}
@end

@implementation SnapMTLArchitecture
- (instancetype)initWithName:(NSString*)name {
    self = [super init];
    if (self) _archName = [name copy] ?: @"applegpu_g14p";
    return self;
}
- (NSString*)name { return _archName ?: @"applegpu_g14p"; }
- (NSString*)revision { return @"0"; }
- (NSString*)description {
    return [NSString stringWithFormat:@"<SnapMTLArchitecture: %@>", [self name]];
}
- (id)copyWithZone:(NSZone*)zone {
    (void)zone;
    return [[SnapMTLArchitecture alloc] initWithName:_archName];
}
@end

@interface SnapMTLBinding : NSObject <MTLBufferBinding, MTLTextureBinding, MTLThreadgroupBinding, MTLObjectPayloadBinding> {
@public
    NSString* _argName;
    MTLBindingType _bindingType;
    MTLBindingAccess _bindingAccess;
    NSUInteger _argIndex;
    BOOL _isUsed;
    BOOL _isArgument;
    NSUInteger _bufAlign;
    NSUInteger _bufSize;
    MTLDataType _bufDataType;
    MTLTextureType _texType;
    MTLDataType _texDataType;
    BOOL _isDepthTex;
    NSUInteger _arrayLen;
}
@end

@implementation SnapMTLBinding
- (NSString*)name { return _argName ?: @""; }
- (MTLBindingType)type { return _bindingType; }
- (MTLBindingAccess)access { return _bindingAccess; }
- (NSUInteger)index { return _argIndex; }
- (BOOL)isUsed { return _isUsed; }
- (BOOL)isArgument { return _isArgument; }
- (NSUInteger)bufferAlignment { return _bufAlign ? _bufAlign : 16u; }
- (NSUInteger)bufferDataSize { return _bufSize; }
- (MTLDataType)bufferDataType { return _bufDataType; }
- (MTLStructType*)bufferStructType { return nil; }
- (MTLPointerType*)bufferPointerType { return nil; }
- (NSUInteger)threadgroupMemoryAlignment { return _bufAlign ? _bufAlign : 16u; }
- (NSUInteger)threadgroupMemoryDataSize { return _bufSize; }
- (MTLTextureType)textureType { return _texType; }
- (MTLDataType)textureDataType { return _texDataType; }
- (BOOL)isDepthTexture { return _isDepthTex; }
- (NSUInteger)arrayLength { return _arrayLen ? _arrayLen : 1u; }
- (NSUInteger)objectPayloadAlignment { return _bufAlign ? _bufAlign : 16u; }
- (NSUInteger)objectPayloadDataSize { return _bufSize; }
@end

@interface SnapMTLArgument : MTLArgument {
@public
    NSString* _argName;
    MTLArgumentType _argType;
    MTLBindingAccess _bindingAccess;
    NSUInteger _argIndex;
    BOOL _isActive;
    NSUInteger _bufAlign;
    NSUInteger _bufSize;
    MTLDataType _bufDataType;
    MTLTextureType _texType;
    MTLDataType _texDataType;
    BOOL _isDepthTex;
    NSUInteger _arrayLen;
}
@end

@implementation SnapMTLArgument
- (NSString*)name { return _argName ?: @""; }
- (MTLArgumentType)type { return _argType; }
- (MTLBindingAccess)access { return _bindingAccess; }
- (NSUInteger)index { return _argIndex; }
- (BOOL)isActive { return _isActive; }
- (NSUInteger)bufferAlignment { return _bufAlign ? _bufAlign : 16u; }
- (NSUInteger)bufferDataSize { return _bufSize; }
- (MTLDataType)bufferDataType { return _bufDataType; }
- (MTLStructType*)bufferStructType { return nil; }
- (MTLPointerType*)bufferPointerType { return nil; }
- (NSUInteger)threadgroupMemoryAlignment { return _bufAlign ? _bufAlign : 16u; }
- (NSUInteger)threadgroupMemoryDataSize { return _bufSize; }
- (MTLTextureType)textureType { return _texType; }
- (MTLDataType)textureDataType { return _texDataType; }
- (BOOL)isDepthTexture { return _isDepthTex; }
- (NSUInteger)arrayLength { return _arrayLen ? _arrayLen : 1u; }
@end

@interface SnapMTLRenderPipelineReflection : MTLRenderPipelineReflection {
@public
    NSArray<id<MTLBinding>>* _vertexBindings;
    NSArray<id<MTLBinding>>* _fragmentBindings;
    NSArray<id<MTLBinding>>* _tileBindings;
    NSArray<id<MTLBinding>>* _objectBindings;
    NSArray<id<MTLBinding>>* _meshBindings;
    NSArray<MTLArgument*>* _vertexArguments;
    NSArray<MTLArgument*>* _fragmentArguments;
    NSArray<MTLArgument*>* _tileArguments;
}
@end

@implementation SnapMTLRenderPipelineReflection
- (NSArray<id<MTLBinding>>*)vertexBindings { return _vertexBindings ?: @[]; }
- (NSArray<id<MTLBinding>>*)fragmentBindings { return _fragmentBindings ?: @[]; }
- (NSArray<id<MTLBinding>>*)tileBindings { return _tileBindings ?: @[]; }
- (NSArray<id<MTLBinding>>*)objectBindings { return _objectBindings ?: @[]; }
- (NSArray<id<MTLBinding>>*)meshBindings { return _meshBindings ?: @[]; }
- (NSArray<MTLArgument*>*)vertexArguments { return _vertexArguments ?: @[]; }
- (NSArray<MTLArgument*>*)fragmentArguments { return _fragmentArguments ?: @[]; }
- (NSArray<MTLArgument*>*)tileArguments { return _tileArguments ?: @[]; }
@end

@interface SnapMTLComputePipelineReflection : MTLComputePipelineReflection {
@public
    NSArray<id<MTLBinding>>* _bindings;
    NSArray<MTLArgument*>* _arguments;
}
@end

@implementation SnapMTLComputePipelineReflection
- (NSArray<id<MTLBinding>>*)bindings { return _bindings ?: @[]; }
- (NSArray<MTLArgument*>*)arguments { return _arguments ?: @[]; }
@end

namespace {

NSArray<id<MTLBinding>>* build_bindings_from_compiled_shader(
    const snapmetal::compiler::CompiledShader& cs,
    NSMutableArray<MTLArgument*>* out_legacy_args = nil) {
    NSMutableArray<id<MTLBinding>>* out = [NSMutableArray array];
    auto emit_legacy = [&](SnapMTLBinding* b) {
        if (!out_legacy_args) return;
        SnapMTLArgument* a = [SnapMTLArgument new];
        a->_argName = b->_argName;
        a->_argType = static_cast<MTLArgumentType>(b->_bindingType);
        a->_bindingAccess = b->_bindingAccess;
        a->_argIndex = b->_argIndex;
        a->_isActive = b->_isUsed;
        a->_bufAlign = b->_bufAlign;
        a->_bufSize = b->_bufSize;
        a->_bufDataType = b->_bufDataType;
        a->_texType = b->_texType;
        a->_texDataType = b->_texDataType;
        a->_isDepthTex = b->_isDepthTex;
        a->_arrayLen = b->_arrayLen;
        [out_legacy_args addObject:a];
    };
    for (const auto& b : cs.buffer_bindings) {
        SnapMTLBinding* a = [SnapMTLBinding new];
        a->_argName = [NSString stringWithFormat:@"buffer_%u", b.metal_index];
        a->_bindingType = MTLBindingTypeBuffer;
        a->_bindingAccess = (b.addr_space == 2u) ? MTLBindingAccessReadOnly : MTLBindingAccessReadWrite;
        a->_argIndex = b.metal_index;
        a->_isUsed = YES;
        a->_isArgument = YES;
        a->_bufAlign = 16u;
        a->_bufSize = 64u;
        a->_bufDataType = MTLDataTypePointer;
        [out addObject:a];
        emit_legacy(a);
    }
    for (const auto& t : cs.texture_bindings) {
        SnapMTLBinding* a = [SnapMTLBinding new];
        a->_argName = [NSString stringWithFormat:@"texture_%u", t.metal_index];
        a->_bindingType = MTLBindingTypeTexture;
        a->_bindingAccess = t.is_write ? MTLBindingAccessReadWrite : MTLBindingAccessReadOnly;
        a->_argIndex = t.metal_index;
        a->_isUsed = YES;
        a->_isArgument = YES;
        a->_texType = MTLTextureType2D;
        a->_texDataType = MTLDataTypeFloat;
        a->_arrayLen = 1u;
        [out addObject:a];
        emit_legacy(a);
    }
    for (const auto& u : cs.uav_bindings) {
        bool exists = false;
        for (SnapMTLBinding* existing in out) {
            if (existing->_bindingType == MTLBindingTypeTexture &&
                existing->_argIndex == u.metal_index) {
                existing->_bindingAccess = MTLBindingAccessReadWrite;
                exists = true;
                break;
            }
        }
        if (!exists) {
            SnapMTLBinding* a = [SnapMTLBinding new];
            a->_argName = [NSString stringWithFormat:@"uav_texture_%u", u.metal_index];
            a->_bindingType = MTLBindingTypeTexture;
            a->_bindingAccess = MTLBindingAccessWriteOnly;
            a->_argIndex = u.metal_index;
            a->_isUsed = YES;
            a->_isArgument = YES;
            a->_texType = MTLTextureType2D;
            a->_texDataType = MTLDataTypeFloat;
            a->_arrayLen = 1u;
            [out addObject:a];
            emit_legacy(a);
        }
    }
    for (const auto& s : cs.sampler_bindings) {
        if (s.is_inline) continue;
        SnapMTLBinding* a = [SnapMTLBinding new];
        a->_argName = [NSString stringWithFormat:@"sampler_%u", s.metal_index];
        a->_bindingType = MTLBindingTypeSampler;
        a->_bindingAccess = MTLBindingAccessReadOnly;
        a->_argIndex = s.metal_index;
        a->_isUsed = YES;
        a->_isArgument = YES;
        [out addObject:a];
        emit_legacy(a);
    }
    if (cs.local_mem_bytes > 0u) {
        SnapMTLBinding* a = [SnapMTLBinding new];
        a->_argName = @"threadgroup_mem_0";
        a->_bindingType = MTLBindingTypeThreadgroupMemory;
        a->_bindingAccess = MTLBindingAccessReadWrite;
        a->_argIndex = 0u;
        a->_isUsed = YES;
        a->_isArgument = YES;
        a->_bufAlign = 16u;
        a->_bufSize = cs.local_mem_bytes;
        [out addObject:a];
        emit_legacy(a);
    }
    return out;
}

} // namespace

// ---- Base Metal Object ----

@interface SnapMTLObject : NSObject {
@public
    NSString* _label;
    uint64_t _traceId;
    id<MTLHeap> _parentHeap;
    NSUInteger _heapOffset;
    NSUInteger _heapAllocBytes;
    std::shared_ptr<std::atomic<uint64_t>> _heapUsedCounter;
    bool _aliasable;
}
@property(copy, atomic) NSString* label;
@property(readonly) id<MTLDevice> device;
@property(readonly) MTLCPUCacheMode cpuCacheMode;
@property(readonly) MTLStorageMode storageMode;
@property(readonly) MTLHazardTrackingMode hazardTrackingMode;
@property(readonly) MTLResourceOptions resourceOptions;
@property(readonly) id<MTLHeap> heap;
@property(readonly) NSUInteger heapOffset;
@property(readonly) NSUInteger allocatedSize;
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state;
- (void)makeAliasable;
- (BOOL)isAliasable;
- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)task_id_token;
@end

@implementation SnapMTLObject
@synthesize label = _label;

- (instancetype)init {
    self = [super init];
    if (self) _traceId = gNextTraceId.fetch_add(1u);
    return self;
}
- (void)_releaseHeapAccounting {
    if (_heapUsedCounter && _heapAllocBytes > 0u && !_aliasable) {
        _aliasable = true;
        uint64_t cur = _heapUsedCounter->load(std::memory_order_relaxed);
        while (cur > 0u) {
            const uint64_t next = (cur > _heapAllocBytes) ? (cur - _heapAllocBytes) : 0u;
            if (_heapUsedCounter->compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
                break;
            }
        }
    }
}
- (void)dealloc {
    [self _releaseHeapAccounting];
}
- (uint64_t)globalTraceObjectID { return _traceId; }
- (uint64_t)uniqueIdentifier { return _traceId; }
- (id<MTLDevice>)device { return gDeviceObject; }
- (uint64_t)protectionOptions { return 0; }
- (id<MTLHeap>)heap { return _parentHeap; }
- (NSUInteger)heapOffset { return _heapOffset; }
- (NSUInteger)allocatedSize { return 0; }
- (NSUInteger)currentAllocatedSize { return [self allocatedSize]; }
- (MTLResourceOptions)resourceOptions { return MTLResourceStorageModeShared; }
- (MTLStorageMode)storageMode { return MTLStorageModeShared; }
- (MTLCPUCacheMode)cpuCacheMode { return MTLCPUCacheModeDefaultCache; }
- (MTLHazardTrackingMode)hazardTrackingMode { return MTLHazardTrackingModeDefault; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    return (state == MTLPurgeableStateKeepCurrent) ? MTLPurgeableStateNonVolatile : state;
}
- (id<MTLResource>)rootResource { return nil; }
- (BOOL)isComplete { return YES; }
- (int)responsibleProcess { return 0; }
- (void)setResponsibleProcess:(int)pid { (void)pid; }
- (uint64_t)unacceleratedGPUTime { return 0; }
- (BOOL)isAliasable { return _aliasable ? YES : NO; }
- (void)makeAliasable {
    [self _releaseHeapAccounting];
}
- (kern_return_t)setOwnerWithIdentity:(task_id_token_t)identity {
    (void)identity;
    return KERN_NOT_SUPPORTED;
}
- (void)waitUntilComplete {
    if (gDevice) gDevice->wait_idle();
}
- (void)doesNotRecognizeSelector:(SEL)selector {
    if (gDevice) gDevice->probe().record_unrecognized_selector(sel_getName(selector));
    abort_missing_selector(object_getClassName(self), selector);
    [super doesNotRecognizeSelector:selector];
}
@end

@interface SnapMTLTextureLayout : SnapMTLObject {
@public
    snapmetal::a750::LinearMipLayout _layout;
    NSUInteger _size;
    NSUInteger _alignment;
    uint32_t _bpp;
    uint32_t _blockW;
    uint32_t _blockH;
    uint32_t _arrayLength;
    BOOL _is3D;
}
@end

@implementation SnapMTLTextureLayout
+ (void)initialize {
    if (self == [SnapMTLTextureLayout class]) {
        if (Protocol* p = objc_getProtocol("MTLTextureLayout")) {
            class_addProtocol(self, p);
        }
    }
}
- (NSUInteger)size { return _size; }
- (NSUInteger)alignment { return _alignment; }
- (MTLSize)copyGranularity { return MTLSizeMake(_blockW ? _blockW : 1u, _blockH ? _blockH : 1u, 1u); }
- (SnapMTLTextureLayoutWatermark)watermark {
    SnapMTLTextureLayoutWatermark wm{};
    wm.words[0] = 0x534E41504D544C31ULL; // "SNAPMTL1"
    wm.words[1] = static_cast<uint64_t>(_bpp ? _bpp : 4u);
    return wm;
}
- (void)initializeTextureMemory:(void*)textureMemory {
    if (textureMemory && _size > 0) {
        std::memset(textureMemory, 0, _size);
    }
}
- (void)finalizeTextureMemory:(void*)textureMemory {
    if (textureMemory && _size > 0) {
        snapmetal::runtime::SnapDevice::force_dcache_flush(textureMemory, _size);
    }
}
- (void)copyFromLinearBytes:(const void*)linearBytes
               linearOffset:(NSUInteger)linearOffset
          linearBytesPerRow:(NSUInteger)linearBytesPerRow
        linearBytesPerImage:(NSUInteger)linearBytesPerImage
            toTextureMemory:(void*)textureMemory
               textureSlice:(NSUInteger)textureSlice
               textureLevel:(NSUInteger)textureLevel
              textureRegion:(MTLRegion)r {
    if (!linearBytes || !textureMemory || _bpp == 0 ||
        textureLevel >= _layout.mip_levels || textureSlice >= _arrayLength ||
        r.size.width == 0 || r.size.height == 0) {
        return;
    }
    const uint32_t bw = _blockW ? _blockW : 1u;
    const uint32_t bh = _blockH ? _blockH : 1u;
    const size_t bx = static_cast<size_t>(r.origin.x) / bw;
    const size_t by = static_cast<size_t>(r.origin.y) / bh;
    const size_t bw_cnt = (static_cast<size_t>(r.size.width) + bw - 1u) / bw;
    const size_t bh_cnt = (static_cast<size_t>(r.size.height) + bh - 1u) / bh;
    const uint32_t lvl = static_cast<uint32_t>(textureLevel);
    const uint32_t dst_pitch = _layout.pitch[lvl];
    const uint64_t slice_stride = _is3D ? _layout.slice_stride[lvl] : _layout.layer_stride;
    const uint64_t lvl_off = _layout.offset[lvl];
    const size_t row_bytes = bw_cnt * _bpp;
    const size_t src_row = linearBytesPerRow ? static_cast<size_t>(linearBytesPerRow) : row_bytes;
    const size_t depth = r.size.depth ? static_cast<size_t>(r.size.depth) : 1u;
    const size_t src_img =
        linearBytesPerImage ? static_cast<size_t>(linearBytesPerImage) : (src_row * bh_cnt);
    const auto* src_base = static_cast<const uint8_t*>(linearBytes) + linearOffset;
    auto* dst_base = static_cast<uint8_t*>(textureMemory);
    for (size_t zi = 0; zi < depth; ++zi) {
        const uint64_t dst_plane_off =
            _is3D ? (lvl_off + static_cast<uint64_t>(r.origin.z + zi) * slice_stride)
                  : (static_cast<uint64_t>(textureSlice) * slice_stride + lvl_off);
        for (size_t row = 0; row < bh_cnt; ++row) {
            const uint64_t dst_off =
                dst_plane_off + static_cast<uint64_t>(by + row) * dst_pitch +
                static_cast<uint64_t>(bx) * _bpp;
            if (dst_off + row_bytes > _size) continue;
            std::memcpy(dst_base + dst_off,
                        src_base + zi * src_img + row * src_row,
                        row_bytes);
        }
    }
}
- (void)copyFromTextureMemory:(const void*)textureMemory
                 textureSlice:(NSUInteger)textureSlice
                 textureLevel:(NSUInteger)textureLevel
                textureRegion:(MTLRegion)r
                toLinearBytes:(void*)linearBytes
                 linearOffset:(NSUInteger)linearOffset
            linearBytesPerRow:(NSUInteger)linearBytesPerRow
          linearBytesPerImage:(NSUInteger)linearBytesPerImage {
    if (!linearBytes || !textureMemory || _bpp == 0 ||
        textureLevel >= _layout.mip_levels || textureSlice >= _arrayLength ||
        r.size.width == 0 || r.size.height == 0) {
        return;
    }
    const uint32_t bw = _blockW ? _blockW : 1u;
    const uint32_t bh = _blockH ? _blockH : 1u;
    const size_t bx = static_cast<size_t>(r.origin.x) / bw;
    const size_t by = static_cast<size_t>(r.origin.y) / bh;
    const size_t bw_cnt = (static_cast<size_t>(r.size.width) + bw - 1u) / bw;
    const size_t bh_cnt = (static_cast<size_t>(r.size.height) + bh - 1u) / bh;
    const uint32_t lvl = static_cast<uint32_t>(textureLevel);
    const uint32_t src_pitch = _layout.pitch[lvl];
    const uint64_t slice_stride = _is3D ? _layout.slice_stride[lvl] : _layout.layer_stride;
    const uint64_t lvl_off = _layout.offset[lvl];
    const size_t row_bytes = bw_cnt * _bpp;
    const size_t dst_row = linearBytesPerRow ? static_cast<size_t>(linearBytesPerRow) : row_bytes;
    const size_t depth = r.size.depth ? static_cast<size_t>(r.size.depth) : 1u;
    const size_t dst_img =
        linearBytesPerImage ? static_cast<size_t>(linearBytesPerImage) : (dst_row * bh_cnt);
    const auto* src_base = static_cast<const uint8_t*>(textureMemory);
    auto* dst_base = static_cast<uint8_t*>(linearBytes) + linearOffset;
    for (size_t zi = 0; zi < depth; ++zi) {
        const uint64_t src_plane_off =
            _is3D ? (lvl_off + static_cast<uint64_t>(r.origin.z + zi) * slice_stride)
                  : (static_cast<uint64_t>(textureSlice) * slice_stride + lvl_off);
        for (size_t row = 0; row < bh_cnt; ++row) {
            const uint64_t src_off =
                src_plane_off + static_cast<uint64_t>(by + row) * src_pitch +
                static_cast<uint64_t>(bx) * _bpp;
            if (src_off + row_bytes > _size) continue;
            std::memcpy(dst_base + zi * dst_img + row * dst_row,
                        src_base + src_off,
                        row_bytes);
        }
    }
}
@end

@interface SnapMTLResourceGroup : SnapMTLObject
@property(nonatomic, strong) NSArray* resources;
@end

@implementation SnapMTLResourceGroup
@end

@class SnapMTLBuffer;
@class SnapMTLTexture;
@class SnapMTLSampler;
@class SnapMTLDepthStencil;
@class SnapMTLFunction;
@class SnapMTLRenderPipeline;
@class SnapMTLTilePipeline;
@class SnapMTLComputePipeline;
@class SnapMTLFunctionHandle;
@class SnapMTLVisibleFunctionTable;
@class SnapMTLIntersectionFunctionTable;
@class SnapMTLAccelerationStructure;
@class SnapMTLIndirectCommandBuffer;
@class SnapMTLArgumentEncoder;
@class SnapMTLBinaryArchive;
@class SnapMTLDynamicLibrary;
@class SnapMTLPipelineLibrary;
@class SnapMTLCounterSampleBuffer;
@class SnapMTLRasterizationRateMap;
@class SnapMTLResidencySet;
@class SnapMTLLogState;
@class SnapMTLIOFileHandle;

namespace {

std::mutex gSharedEventRegistryMu;
std::unordered_map<uint64_t, std::weak_ptr<snapmetal::runtime::SnapSharedEvent>> gSharedEventRegistry;
std::unordered_map<mach_port_t, std::weak_ptr<snapmetal::runtime::SnapSharedEvent>> gSharedEventByPort;
std::atomic<uint64_t> gNextSharedEventHandleId{1u};

void register_shared_event_for_port(
    mach_port_t port,
    const std::shared_ptr<snapmetal::runtime::SnapSharedEvent>& ev) {
    if (port == MACH_PORT_NULL || !ev) return;
    std::lock_guard<std::mutex> lock(gSharedEventRegistryMu);
    if (gSharedEventByPort.size() >= 64u) {
        for (auto it = gSharedEventByPort.begin(); it != gSharedEventByPort.end(); ) {
            if (it->second.expired()) {
                it = gSharedEventByPort.erase(it);
            } else {
                ++it;
            }
        }
    }
    gSharedEventByPort[port] = ev;
}

std::shared_ptr<snapmetal::runtime::SnapSharedEvent> lookup_shared_event_by_port(mach_port_t port) {
    if (port == MACH_PORT_NULL) return nullptr;
    std::lock_guard<std::mutex> lock(gSharedEventRegistryMu);
    auto it = gSharedEventByPort.find(port);
    if (it != gSharedEventByPort.end()) {
        if (auto sp = it->second.lock()) {
            return sp;
        }
        gSharedEventByPort.erase(it);
    }
    return nullptr;
}

uint64_t register_shared_event_for_handle(
    const std::shared_ptr<snapmetal::runtime::SnapSharedEvent>& ev) {
    if (!ev) return 0u;
    std::lock_guard<std::mutex> lock(gSharedEventRegistryMu);
    for (auto it = gSharedEventRegistry.begin(); it != gSharedEventRegistry.end(); ) {
        auto sp = it->second.lock();
        if (!sp) {
            it = gSharedEventRegistry.erase(it);
            continue;
        }
        if (sp.get() == ev.get()) return it->first;
        ++it;
    }
    const uint64_t hid = gNextSharedEventHandleId.fetch_add(1u, std::memory_order_relaxed);
    gSharedEventRegistry[hid] = ev;
    return hid;
}

std::shared_ptr<snapmetal::runtime::SnapSharedEvent> lookup_shared_event_by_handle(uint64_t hid) {
    if (hid == 0u) return nullptr;
    std::lock_guard<std::mutex> lock(gSharedEventRegistryMu);
    auto it = gSharedEventRegistry.find(hid);
    if (it != gSharedEventRegistry.end()) {
        return it->second.lock();
    }
    return nullptr;
}

std::mutex gAccelStructRegistryMu;
std::unordered_map<uint64_t, std::weak_ptr<snapmetal::runtime::SnapAccelerationStructure>>
    gAccelStructByResourceId;

void register_accel_struct_for_rid(
    const std::shared_ptr<snapmetal::runtime::SnapAccelerationStructure>& as) {
    if (!as) return;
    const uint64_t rid = as->gpu_resource_id();
    if (rid == 0u) return;
    std::lock_guard<std::mutex> lock(gAccelStructRegistryMu);
    if (gAccelStructByResourceId.size() > 1024u) {
        for (auto it = gAccelStructByResourceId.begin(); it != gAccelStructByResourceId.end();) {
            if (it->second.expired()) it = gAccelStructByResourceId.erase(it);
            else ++it;
        }
    }
    gAccelStructByResourceId[rid] = as;
}

bool resolve_accel_struct_by_rid(uint64_t rid,
                                 uint64_t* out_gpu_va,
                                 const snapmetal::apple8::AccelStructHeader** out_cpu_hdr) {
    if (out_gpu_va) *out_gpu_va = 0ull;
    if (out_cpu_hdr) *out_cpu_hdr = nullptr;
    if (rid == 0u) return false;
    {
        std::lock_guard<std::mutex> lock(gAccelStructRegistryMu);
        auto it = gAccelStructByResourceId.find(rid);
        if (it != gAccelStructByResourceId.end()) {
            if (auto sp = it->second.lock()) {
                if (out_gpu_va) *out_gpu_va = sp->gpu_address();
                if (out_cpu_hdr) *out_cpu_hdr = sp->header_cpu();
                return true;
            }
            gAccelStructByResourceId.erase(it);
        }
    }
    if (gDevice &&
        snapmetal::apple8::resource_id_tag(rid) == snapmetal::apple8::ResourceTag::AccelerationStructure) {
        const uint32_t slot = snapmetal::apple8::resource_id_slot(rid);
        uint32_t dw[16]{};
        if (slot != 0u && gDevice->bindless_heap().read_descriptor(slot, dw)) {
            const uint64_t blas_va =
                static_cast<uint64_t>(dw[0]) | (static_cast<uint64_t>(dw[1]) << 32u);
            if (blas_va != 0u) {
                if (out_gpu_va) *out_gpu_va = blas_va;
                if (auto bo = gDevice->lookup_bo_containing_va(blas_va)) {
                    if (bo->cpu_ptr && blas_va >= bo->gpu_va &&
                        (blas_va - bo->gpu_va) + sizeof(snapmetal::apple8::AccelStructHeader) <= bo->bytes) {
                        if (out_cpu_hdr) {
                            *out_cpu_hdr = reinterpret_cast<const snapmetal::apple8::AccelStructHeader*>(
                                static_cast<const uint8_t*>(bo->cpu_ptr) + (blas_va - bo->gpu_va));
                        }
                    }
                }
                return true;
            }
        }
    }
    return false;
}

} // namespace

@interface SnapMTLSharedTextureHandle : MTLSharedTextureHandle {
@public
    IOSurfaceRef _iosurface;
    uint32_t _iosurfaceId;
    NSString* _handleLabel;
    uint32_t _width;
    uint32_t _height;
    uint32_t _depth;
    uint32_t _mipLevels;
    uint32_t _arrayLength;
    uint32_t _sampleCount;
    uint32_t _pixelFormat;
    uint32_t _textureType;
    uint32_t _usage;
    uint32_t _swizzlePacked;
}
@end

@implementation SnapMTLSharedTextureHandle
+ (BOOL)supportsSecureCoding { return YES; }
- (instancetype)initWithIOSurface:(IOSurfaceRef)surface label:(NSString*)label {
    self = [super init];
    if (self) {
        if (surface) {
            _iosurface = (IOSurfaceRef)CFRetain(surface);
            _iosurfaceId = static_cast<uint32_t>(IOSurfaceGetID(surface));
            _width = static_cast<uint32_t>(IOSurfaceGetWidth(surface));
            _height = static_cast<uint32_t>(IOSurfaceGetHeight(surface));
            _depth = 1u;
            _mipLevels = 1u;
            _arrayLength = 1u;
            _sampleCount = 1u;
            _textureType = MTLTextureType2D;
            _pixelFormat = MTLPixelFormatBGRA8Unorm;
            _usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        }
        _handleLabel = [label copy];
    }
    return self;
}
- (instancetype)initWithMachPort:(mach_port_t)port {
    IOSurfaceRef surf = (port != MACH_PORT_NULL) ? IOSurfaceLookupFromMachPort(port) : nullptr;
    self = [self initWithIOSurface:surf label:nil];
    if (surf) CFRelease(surf);
    return self;
}
- (void)dealloc {
    if (_iosurface) CFRelease(_iosurface);
}
- (id<MTLDevice>)device { return gDeviceObject; }
- (NSString*)label { return _handleLabel; }
- (IOSurfaceRef)ioSurface { return _iosurface; }
- (mach_port_t)createMachPort {
    return _iosurface ? IOSurfaceCreateMachPort(_iosurface) : MACH_PORT_NULL;
}
- (void)encodeWithCoder:(NSCoder*)coder {
    [coder encodeInt64:static_cast<int64_t>(_iosurfaceId) forKey:@"snap_iosurf_id"];
    if (_handleLabel) [coder encodeObject:_handleLabel forKey:@"snap_label"];
    [coder encodeInt64:_width forKey:@"snap_w"];
    [coder encodeInt64:_height forKey:@"snap_h"];
    [coder encodeInt64:_depth forKey:@"snap_d"];
    [coder encodeInt64:_mipLevels forKey:@"snap_m"];
    [coder encodeInt64:_arrayLength forKey:@"snap_a"];
    [coder encodeInt64:_sampleCount forKey:@"snap_s"];
    [coder encodeInt64:_pixelFormat forKey:@"snap_pf"];
    [coder encodeInt64:_textureType forKey:@"snap_tt"];
    [coder encodeInt64:_usage forKey:@"snap_u"];
    [coder encodeInt64:_swizzlePacked forKey:@"snap_sw"];
}
- (instancetype)initWithCoder:(NSCoder*)coder {
    self = [super init];
    if (self) {
        _iosurfaceId = static_cast<uint32_t>([coder decodeInt64ForKey:@"snap_iosurf_id"]);
        _handleLabel = [[coder decodeObjectOfClass:[NSString class] forKey:@"snap_label"] copy];
        _width = static_cast<uint32_t>([coder decodeInt64ForKey:@"snap_w"]);
        _height = static_cast<uint32_t>([coder decodeInt64ForKey:@"snap_h"]);
        _depth = static_cast<uint32_t>([coder decodeInt64ForKey:@"snap_d"]);
        _mipLevels = static_cast<uint32_t>([coder decodeInt64ForKey:@"snap_m"]);
        _arrayLength = static_cast<uint32_t>([coder decodeInt64ForKey:@"snap_a"]);
        _sampleCount = static_cast<uint32_t>([coder decodeInt64ForKey:@"snap_s"]);
        _pixelFormat = static_cast<uint32_t>([coder decodeInt64ForKey:@"snap_pf"]);
        _textureType = static_cast<uint32_t>([coder decodeInt64ForKey:@"snap_tt"]);
        _usage = static_cast<uint32_t>([coder decodeInt64ForKey:@"snap_u"]);
        _swizzlePacked = static_cast<uint32_t>([coder decodeInt64ForKey:@"snap_sw"]);
        if (_iosurfaceId != 0u) {
            _iosurface = IOSurfaceLookup(_iosurfaceId);
        }
    }
    return self;
}
@end

@interface SnapMTLSharedEventHandle : MTLSharedEventHandle {
@public
    uint64_t _eventHandleId;
    uint64_t _initialValue;
    NSString* _handleLabel;
    id _iosurfaceEvent;
    std::shared_ptr<snapmetal::runtime::SnapSharedEvent> _ev;
}
@end

@implementation SnapMTLSharedEventHandle
+ (BOOL)supportsSecureCoding { return YES; }
- (instancetype)initWithSharedEvent:(id<MTLSharedEvent>)event {
    self = [super init];
    if (self && event) {
        _handleLabel = [event.label copy];
        _initialValue = event.signaledValue;
    }
    return self;
}
- (NSString*)label { return _handleLabel; }
- (mach_port_t)eventPort {
    if (_iosurfaceEvent && [_iosurfaceEvent respondsToSelector:@selector(eventPort)]) {
        return [(SnapIOSurfaceSharedEventSPI*)_iosurfaceEvent eventPort];
    }
    return MACH_PORT_NULL;
}
- (uint64_t)labelTraceID { return 0ull; }
- (void)encodeWithCoder:(NSCoder*)coder {
    [coder encodeInt64:static_cast<int64_t>(_eventHandleId) forKey:@"snap_ev_id"];
    uint64_t val = _initialValue;
    if (_ev) {
        val = _ev->current_signaled_value();
    }
    [coder encodeInt64:static_cast<int64_t>(val) forKey:@"snap_ev_val"];
    if (_handleLabel) [coder encodeObject:_handleLabel forKey:@"snap_ev_label"];
    if (_iosurfaceEvent) {
        @try {
            [coder encodeObject:_iosurfaceEvent forKey:@"snap_ise"];
        } @catch (NSException* ex) {
            (void)ex;
        }
    }
}
- (instancetype)initWithCoder:(NSCoder*)coder {
    self = [super init];
    if (self) {
        _eventHandleId = static_cast<uint64_t>([coder decodeInt64ForKey:@"snap_ev_id"]);
        _initialValue = static_cast<uint64_t>([coder decodeInt64ForKey:@"snap_ev_val"]);
        _handleLabel = [[coder decodeObjectOfClass:[NSString class] forKey:@"snap_ev_label"] copy];
        if (Class iseCls = objc_getClass("IOSurfaceSharedEvent")) {
            @try {
                _iosurfaceEvent = [coder decodeObjectOfClass:iseCls forKey:@"snap_ise"];
            } @catch (NSException* ex) {
                (void)ex;
            }
        }
        _ev = lookup_shared_event_by_handle(_eventHandleId);
    }
    return self;
}
@end

@interface SnapMTLHeap : SnapMTLObject <MTLHeap> {
@public
    NSUInteger _size;
    std::shared_ptr<std::atomic<uint64_t>> _usedSizePtr;
    std::atomic<NSUInteger> _offsetCursor;
    std::mutex _heapMu;
    MTLResourceOptions _opts;
    MTLHeapType _heapType;
}
@end

// ---- MTLBuffer / MTLTexture / MTLSamplerState / MTLDepthStencilState ----

@class SnapMTLTexture;

@interface SnapMTLBuffer : SnapMTLObject <MTLBuffer> {
@public
    std::shared_ptr<snapmetal::runtime::SnapBuffer> _buf;
    MTLResourceOptions _opts;
}
- (void)snapDidModifyRange:(NSRange)range;
@end

@interface SnapMTLTexture : SnapMTLObject <MTLTexture> {
@public
    std::shared_ptr<snapmetal::runtime::SnapTexture> _tex;
    IOSurfaceRef _surface;
    NSUInteger _iosurfacePlane;
    NSUInteger _parentRelativeLevel;
    NSUInteger _parentRelativeSlice;
    SnapMTLBuffer* _parentBuffer;
    SnapMTLTexture* _parentTexture;
    MTLTextureCompressionType _compressionType;
}
@end

@implementation SnapMTLBuffer
- (NSUInteger)length { return _buf ? static_cast<NSUInteger>(_buf->length) : 0; }
- (void*)contents { return _buf ? _buf->external_contents() : nullptr; }
- (uint64_t)gpuAddress { return _buf ? _buf->gpu_address() : 0; }
- (MTLResourceID)gpuResourceID {
    return make_mtl_resource_id(_buf ? _buf->gpu_resource_id() : 0ull);
}
- (MTLBufferSparseTier)sparseBufferTier { return MTLBufferSparseTierNone; }
- (nullable id<MTLTensor>)newTensorWithDescriptor:(MTLTensorDescriptor*)descriptor
                                           offset:(NSUInteger)offset
                                            error:(__autoreleasing NSError**)error {
    (void)descriptor;
    (void)offset;
    if (error) *error = make_mtl_error(@"MTLTensor is not supported on this device");
    return nil;
}
- (NSUInteger)allocatedSize { return _buf && _buf->bo ? static_cast<NSUInteger>(_buf->bo->bytes) : 0; }
- (NSUInteger)currentAllocatedSize { return [self allocatedSize]; }
- (uint64_t)resourceIndex { return _buf ? _buf->gpu_address() : 0ull; }
- (MTLResourceOptions)resourceOptions { return _opts; }
- (MTLStorageMode)storageMode {
    return (MTLStorageMode)((_opts & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift);
}
- (MTLCPUCacheMode)cpuCacheMode {
    return (MTLCPUCacheMode)((_opts & MTLResourceCPUCacheModeMask) >> MTLResourceCPUCacheModeShift);
}
- (MTLHazardTrackingMode)hazardTrackingMode {
    return (MTLHazardTrackingMode)((_opts & MTLResourceHazardTrackingModeMask) >>
                                   MTLResourceHazardTrackingModeShift);
}
- (BOOL)isComplete {
    return !_buf || !_buf->bo ||
           _buf->bo->active_gpu_uses.load(std::memory_order_acquire) == 0u;
}
- (void)snapDidModifyRange:(NSRange)range {
    if (_buf && _buf->bo && _buf->bo->cpu_ptr && range.length > 0 &&
        range.location <= _buf->length && range.length <= _buf->length - range.location) {
        void* ptr = static_cast<uint8_t*>(_buf->bo->cpu_ptr) + _buf->offset + range.location;
        if (_buf->device && _buf->bo->needs_cpu_cache_maint()) {
            if (_buf->device->flush_noncoherent_range(_buf->bo.get(), ptr, range.length,
                                                      /*invalidate=*/false)) {
                if (range.location == 0 && range.length == _buf->length && _buf->offset == 0) {
                    _buf->bo->cpu_dirtied = false;
                }
            } else {
                _buf->bo->cpu_dirtied = true;
            }
        } else if (_buf->bo->needs_cpu_cache_maint()) {
            snapmetal::runtime::SnapDevice::dcache_clean_poc(ptr, range.length);
            if (range.location == 0 && range.length == _buf->length && _buf->offset == 0) {
                _buf->bo->cpu_dirtied = false;
            }
        } else {
            snapmetal::runtime::SnapDevice::dcache_flush(ptr, range.length);
        }
    }
}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    return (state == MTLPurgeableStateKeepCurrent) ? MTLPurgeableStateNonVolatile : state;
}
- (IOSurfaceRef)iosurface { return nullptr; }
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)d
                                      offset:(NSUInteger)offset
                                 bytesPerRow:(NSUInteger)bytesPerRow {
    if (!d || !_buf) return nil;
    snapmetal::runtime::TextureDescriptor td{};
    td.width = static_cast<uint32_t>(d.width);
    td.height = static_cast<uint32_t>(d.height);
    td.depth = static_cast<uint32_t>(d.depth);
    td.mip_levels = static_cast<uint32_t>(d.mipmapLevelCount);
    td.array_length = static_cast<uint32_t>(d.arrayLength);
    td.sample_count = static_cast<uint32_t>(d.sampleCount);
    td.pixel_format = static_cast<uint32_t>(d.pixelFormat);
    td.texture_type = static_cast<uint32_t>(d.textureType);
    td.usage = static_cast<uint32_t>(d.usage);
    td.resource_options = static_cast<uint32_t>(d.resourceOptions);
    td.swizzle_packed = pack_mtl_swizzle(d.swizzle);

    snapmetal::gmem::PixelFormat pf{};
    bool srgb = false;
    uint32_t bpp = 0;
    // Buffer-backed linear textures hold caller-supplied raw bytes in the exact requested Metal
    // pixel format (including raw biased BGRA10_XR / BGR10_XR), so never blindly reinterpret
    // XR10 buffers as RGBA16Float; SnapCommandBuffer unpacks/packs XR10 inline on the GPU.
    const bool mapped =
        snapmetal::runtime::SnapDevice::map_mtl_pixel_format(td.pixel_format, &pf, &srgb, &bpp);
    if (!mapped) {
        return nil;
    }
    auto tex = std::make_shared<snapmetal::runtime::SnapTexture>();
    tex->device = gDevice;
    tex->bo = _buf->bo;
    tex->parent_buffer = _buf;
    tex->desc = td;
    tex->snap_format = pf;
    tex->srgb = srgb;
    tex->force_opaque_alpha = (td.pixel_format == 554u || td.pixel_format == 555u);
    tex->bytes_per_row = static_cast<uint32_t>(bytesPerRow);
    tex->base_offset = static_cast<uint32_t>(_buf->offset + offset);
    tex->init_mip_layout(tex->bytes_per_row);

    SnapMTLTexture* out = [SnapMTLTexture new];
    out->_tex = tex;
    out->_parentBuffer = self;
    return (id<MTLTexture>)out;
}
- (id<MTLTexture>)newLinearTextureWithDescriptor:(MTLTextureDescriptor*)d
                                            offset:(NSUInteger)offset
                                       bytesPerRow:(NSUInteger)row
                                     bytesPerImage:(NSUInteger)img {
    (void)img;
    return [self newTextureWithDescriptor:d offset:offset bytesPerRow:row];
}
- (id<MTLTexture>)newTiledTextureWithDescriptor:(MTLTextureDescriptor*)d
                                         offset:(NSUInteger)offset
                                    bytesPerRow:(NSUInteger)row {
    return [self newTextureWithDescriptor:d offset:offset bytesPerRow:row];
}
- (void)didModifyRange:(NSRange)range {
    [self snapDidModifyRange:range];
}
- (IOSurfaceRef)_aneIOSurface { return nullptr; }
- (void)addDebugMarker:(NSString*)marker range:(NSRange)range {
    (void)marker;
    (void)range;
}
- (void)removeAllDebugMarkers {}
@end

@implementation SnapMTLTexture
- (void)dealloc {
    if (_surface) CFRelease(_surface);
}
- (MTLTextureType)textureType { return _tex ? (MTLTextureType)_tex->desc.texture_type : MTLTextureType2D; }
- (MTLPixelFormat)pixelFormat { return _tex ? (MTLPixelFormat)_tex->desc.pixel_format : MTLPixelFormatInvalid; }
- (NSUInteger)width { return _tex ? _tex->desc.width : 0; }
- (NSUInteger)height { return _tex ? _tex->desc.height : 0; }
- (NSUInteger)depth { return _tex ? _tex->desc.depth : 1; }
- (NSUInteger)mipmapLevelCount { return _tex ? _tex->desc.mip_levels : 1; }
- (NSUInteger)sampleCount { return _tex ? _tex->desc.sample_count : 1; }
- (NSUInteger)arrayLength { return _tex ? _tex->desc.array_length : 1; }
- (MTLTextureUsage)usage { return _tex ? (MTLTextureUsage)_tex->desc.usage : MTLTextureUsageUnknown; }
- (MTLResourceOptions)resourceOptions { return _tex ? (MTLResourceOptions)_tex->desc.resource_options : 0; }
- (MTLStorageMode)storageMode {
    return (MTLStorageMode)(([self resourceOptions] & MTLResourceStorageModeMask) >>
                            MTLResourceStorageModeShift);
}
- (MTLCPUCacheMode)cpuCacheMode {
    return (MTLCPUCacheMode)(([self resourceOptions] & MTLResourceCPUCacheModeMask) >>
                             MTLResourceCPUCacheModeShift);
}
- (MTLHazardTrackingMode)hazardTrackingMode {
    return (MTLHazardTrackingMode)(([self resourceOptions] & MTLResourceHazardTrackingModeMask) >>
                                   MTLResourceHazardTrackingModeShift);
}
- (BOOL)allowGPUOptimizedContents { return (_tex && _tex->ubwc) ? YES : NO; }
- (MTLTextureSwizzleChannels)swizzle {
    return unpack_mtl_swizzle(_tex ? _tex->desc.swizzle_packed : 0u);
}
- (BOOL)isFramebufferOnly { return _tex ? _tex->desc.framebuffer_only : NO; }
- (BOOL)isDrawable { return _tex ? _tex->desc.is_drawable : NO; }
- (IOSurfaceRef)iosurface { return _surface; }
- (NSUInteger)iosurfacePlane {
    if (gDevice) gDevice->probe().hit(snapmetal::runtime::ApiHitKind::IosurfacePlaneGetter);
    return _iosurfacePlane;
}
- (id<MTLBuffer>)buffer { return _surface ? nil : (id<MTLBuffer>)_parentBuffer; }
- (NSUInteger)bufferOffset { return _tex ? _tex->base_offset : 0; }
- (NSUInteger)bufferBytesPerRow { return _tex ? _tex->bytes_per_row : 0; }
- (id<MTLTexture>)parentTexture { return (id<MTLTexture>)_parentTexture; }
- (NSUInteger)parentRelativeLevel { return _parentRelativeLevel; }
- (NSUInteger)parentRelativeSlice { return _parentRelativeSlice; }
- (NSUInteger)rotation { return _tex ? _tex->desc.rotation : 0; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    return (state == MTLPurgeableStateKeepCurrent) ? MTLPurgeableStateNonVolatile : state;
}
- (void)replaceRegion:(MTLRegion)r
          mipmapLevel:(NSUInteger)level
                slice:(NSUInteger)slice
            withBytes:(const void*)bytes
          bytesPerRow:(NSUInteger)row
        bytesPerImage:(NSUInteger)img {
    if (gDevice) {
        using HK = snapmetal::runtime::ApiHitKind;
        gDevice->probe().hit(HK::ReplaceRegionTotal);
        if (r.origin.x != 0 || r.origin.y != 0 || r.origin.z != 0) gDevice->probe().hit(HK::ReplaceRegionOriginNZ);
        if (level > 0) gDevice->probe().hit(HK::ReplaceRegionMipNZ);
        if (r.size.depth > 1 || slice > 0) gDevice->probe().hit(HK::ReplaceRegion3D);
    }
    if (_tex) {
        (void)_tex->replace_region(
            static_cast<uint32_t>(r.origin.x), static_cast<uint32_t>(r.origin.y),
            static_cast<uint32_t>(r.origin.z), static_cast<uint32_t>(r.size.width),
            static_cast<uint32_t>(r.size.height), static_cast<uint32_t>(r.size.depth),
            static_cast<uint32_t>(level), static_cast<uint32_t>(slice), bytes,
            static_cast<uint32_t>(row), static_cast<uint32_t>(img));
    }
}
- (void)replaceRegion:(MTLRegion)r
          mipmapLevel:(NSUInteger)level
            withBytes:(const void*)bytes
          bytesPerRow:(NSUInteger)row {
    [self replaceRegion:r mipmapLevel:level slice:0 withBytes:bytes bytesPerRow:row bytesPerImage:0];
}
- (void)getBytes:(void*)bytes
     bytesPerRow:(NSUInteger)row
   bytesPerImage:(NSUInteger)img
      fromRegion:(MTLRegion)r
     mipmapLevel:(NSUInteger)level
           slice:(NSUInteger)slice {
    if (_tex) {
        (void)_tex->get_bytes(bytes, static_cast<uint32_t>(row), static_cast<uint32_t>(img),
                              static_cast<uint32_t>(r.origin.x), static_cast<uint32_t>(r.origin.y),
                              static_cast<uint32_t>(r.origin.z), static_cast<uint32_t>(r.size.width),
                              static_cast<uint32_t>(r.size.height), static_cast<uint32_t>(r.size.depth),
                              static_cast<uint32_t>(level), static_cast<uint32_t>(slice));
    }
}
- (void)getBytes:(void*)bytes
     bytesPerRow:(NSUInteger)row
      fromRegion:(MTLRegion)r
     mipmapLevel:(NSUInteger)level {
    [self getBytes:bytes bytesPerRow:row bytesPerImage:0 fromRegion:r mipmapLevel:level slice:0];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)format {
    if (!_tex || !gDevice) return nil;
    return [self newTextureViewWithPixelFormat:format
                                   textureType:(MTLTextureType)_tex->desc.texture_type
                                        levels:NSMakeRange(0, _tex->desc.mip_levels)
                                        slices:NSMakeRange(0, _tex->total_slices())];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)format
                                    textureType:(MTLTextureType)type
                                         levels:(NSRange)levels
                                         slices:(NSRange)slices {
    if (!_tex || !gDevice) return nil;
    auto view = gDevice->new_texture_view(
        _tex, static_cast<uint32_t>(format), static_cast<uint32_t>(type),
        static_cast<uint32_t>(levels.location), static_cast<uint32_t>(slices.location),
        static_cast<uint32_t>(levels.length), static_cast<uint32_t>(slices.length),
        _tex->desc.swizzle_packed);
    if (!view) return nil;
    SnapMTLTexture* out = [SnapMTLTexture new];
    out->_tex = view;
    out->_parentTexture = self;
    out->_parentRelativeLevel = levels.location;
    out->_parentRelativeSlice = slices.location;
    out->_compressionType = _compressionType;
    if (_surface) {
        out->_surface = (IOSurfaceRef)CFRetain(_surface);
        out->_iosurfacePlane = _iosurfacePlane;
    }
    return (id<MTLTexture>)out;
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)format
                                    textureType:(MTLTextureType)type
                                         levels:(NSRange)levels
                                         slices:(NSRange)slices
                                        swizzle:(MTLTextureSwizzleChannels)swizzle {
    if (!gDevice || !_tex) return nil;
    auto view = gDevice->new_texture_view(
        _tex, static_cast<uint32_t>(format), static_cast<uint32_t>(type),
        static_cast<uint32_t>(levels.location), static_cast<uint32_t>(slices.location),
        static_cast<uint32_t>(levels.length ? levels.length : 1u),
        static_cast<uint32_t>(slices.length ? slices.length : 1u), pack_mtl_swizzle(swizzle));
    if (!view) return nil;
    SnapMTLTexture* out = [SnapMTLTexture new];
    out->_tex = view;
    out->_parentTexture = self;
    out->_parentRelativeLevel = levels.location;
    out->_parentRelativeSlice = slices.location;
    out->_compressionType = _compressionType;
    if (_surface) {
        out->_surface = (IOSurfaceRef)CFRetain(_surface);
        out->_iosurfacePlane = _iosurfacePlane;
    }
    return (id<MTLTexture>)out;
}
- (id<MTLTexture>)newTextureViewWithDescriptor:(MTLTextureViewDescriptor*)d {
    if (!d) return nil;
    return [self newTextureViewWithPixelFormat:d.pixelFormat
                                   textureType:d.textureType
                                        levels:d.levelRange
                                        slices:d.sliceRange
                                       swizzle:d.swizzle];
}
- (MTLResourceID)gpuResourceID {
    return make_mtl_resource_id(_tex ? _tex->gpu_resource_id() : 0ull);
}
- (NSUInteger)allocatedSize {
    if (!_tex) return 0;
    if (_tex->bo && _tex->bo->bytes > 0) return static_cast<NSUInteger>(_tex->bo->bytes);
    if (_tex->iosurface_alloc_bytes > 0) return static_cast<NSUInteger>(_tex->iosurface_alloc_bytes);
    return static_cast<NSUInteger>(_tex->bytes_per_row) *
           static_cast<NSUInteger>(_tex->desc.height ? _tex->desc.height : 1u);
}
- (NSUInteger)currentAllocatedSize { return [self allocatedSize]; }
- (BOOL)isShareable { return _surface != nullptr; }
- (MTLSharedTextureHandle*)newSharedTextureHandle {
    if (!_surface || !_tex) return nil;
    SnapMTLSharedTextureHandle* h = [SnapMTLSharedTextureHandle new];
    h->_iosurface = (IOSurfaceRef)CFRetain(_surface);
    h->_iosurfaceId = static_cast<uint32_t>(IOSurfaceGetID(_surface));
    h->_handleLabel = [_label copy];
    h->_width = _tex->desc.width;
    h->_height = _tex->desc.height;
    h->_depth = _tex->desc.depth;
    h->_mipLevels = _tex->desc.mip_levels;
    h->_arrayLength = _tex->desc.array_length;
    h->_sampleCount = _tex->desc.sample_count;
    h->_pixelFormat = _tex->desc.pixel_format;
    h->_textureType = _tex->desc.texture_type;
    h->_usage = _tex->desc.usage;
    h->_swizzlePacked = _tex->desc.swizzle_packed;
    return h;
}
- (BOOL)isCompressed {
    return (_tex && snapmetal::runtime::SnapDevice::is_compressed_format(_tex->snap_format)) ? YES : NO;
}
- (MTLTextureCompressionType)compressionType { return _compressionType; }
- (NSUInteger)compressionFootprint { return 0; }
- (BOOL)isSparse { return (_tex && _tex->sparse_table != nullptr) ? YES : NO; }
- (NSUInteger)firstMipmapInTail {
    return (_tex && _tex->sparse_table)
               ? static_cast<NSUInteger>(_tex->sparse_table->first_mipmap_in_tail())
               : 0u;
}
- (NSUInteger)tailSizeInBytes {
    return (_tex && _tex->sparse_table)
               ? static_cast<NSUInteger>(_tex->sparse_table->tail_size_in_bytes())
               : 0u;
}
- (MTLTextureSparseTier)sparseTextureTier {
    return (_tex && _tex->sparse_table) ? MTLTextureSparseTier1 : MTLTextureSparseTierNone;
}
- (id<MTLResource>)rootResource {
    if (_parentTexture) return (id<MTLResource>)_parentTexture;
    if (_parentBuffer) return (id<MTLResource>)_parentBuffer;
    return nil;
}
- (BOOL)isComplete {
    return !_tex || !_tex->bo ||
           _tex->bo->active_gpu_uses.load(std::memory_order_acquire) == 0u;
}
- (NSUInteger)numFaces {
    if (!_tex) return 1u;
    return (_tex->desc.texture_type == MTLTextureTypeCube ||
            _tex->desc.texture_type == MTLTextureTypeCubeArray)
               ? 6u
               : 1u;
}
- (uint64_t)gpuHandle { return [self gpuResourceID]._impl; }
- (uint32_t)swizzleKey { return _tex ? _tex->desc.swizzle_packed : 0u; }
- (NSUInteger)sparseSurfaceDefaultValue { return 0u; }
- (NSUInteger)colorSpaceConversionMatrix { return 0u; }
- (NSInteger)compressionFeedback { return 0; }
- (void)didModifyData {}
- (SnapMTL4BufferRange)compressionMetadata { return SnapMTL4BufferRange{0ull, 0ull}; }
@end

@implementation SnapMTLHeap
- (NSUInteger)size { return _size; }
- (NSUInteger)usedSize {
    return _usedSizePtr ? static_cast<NSUInteger>(_usedSizePtr->load(std::memory_order_relaxed)) : 0u;
}
- (NSUInteger)currentAllocatedSize { return _size; }
- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment {
    const NSUInteger a = alignment ? alignment : 1u;
    const NSUInteger raw_u = [self usedSize];
    const NSUInteger u = (raw_u + a - 1u) & ~(a - 1u);
    return u < _size ? (_size - u) : 0u;
}
- (MTLResourceOptions)resourceOptions { return _opts; }
- (MTLStorageMode)storageMode {
    return (MTLStorageMode)((_opts & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift);
}
- (MTLCPUCacheMode)cpuCacheMode {
    return (MTLCPUCacheMode)((_opts & MTLResourceCPUCacheModeMask) >> MTLResourceCPUCacheModeShift);
}
- (MTLHazardTrackingMode)hazardTrackingMode {
    return (MTLHazardTrackingMode)((_opts & MTLResourceHazardTrackingModeMask) >>
                                   MTLResourceHazardTrackingModeShift);
}
- (MTLHeapType)type { return _heapType; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    return (state == MTLPurgeableStateKeepCurrent) ? MTLPurgeableStateNonVolatile : state;
}
- (BOOL)_reserveAutomaticOffset:(NSUInteger*)outOff size:(NSUInteger)aligned align:(NSUInteger)align {
    const NSUInteger a = align ? align : 256u;
    const NSUInteger sz = aligned ? aligned : 256u;
    if (_size == 0u || sz > _size || !_usedSizePtr) return NO;
    std::lock_guard<std::mutex> lock(_heapMu);
    const uint64_t cur_used = _usedSizePtr->load(std::memory_order_relaxed);
    if (cur_used > _size || sz > _size - cur_used) {
        return NO;
    }
    NSUInteger cur_off = (_offsetCursor.load(std::memory_order_relaxed) + a - 1u) & ~(a - 1u);
    if (cur_off > _size || sz > _size - cur_off) {
        // Space was reclaimed via dealloc / makeAliasable; reset bump cursor safely.
        cur_off = 0u;
        if (sz > _size) return NO;
    }
    _offsetCursor.store(cur_off + sz, std::memory_order_relaxed);
    _usedSizePtr->fetch_add(sz, std::memory_order_relaxed);
    if (outOff) *outOff = cur_off;
    return YES;
}
- (void)_rollbackAutomaticReservation:(NSUInteger)aligned {
    if (!_usedSizePtr || aligned == 0u) return;
    uint64_t cur = _usedSizePtr->load(std::memory_order_relaxed);
    while (cur > 0u) {
        const uint64_t next = (cur > aligned) ? (cur - aligned) : 0u;
        if (_usedSizePtr->compare_exchange_weak(cur, next, std::memory_order_relaxed)) break;
    }
}
- (void)_recordPlacementHighWaterEnd:(NSUInteger)endBytes {
    if (!_usedSizePtr) return;
    const uint64_t clamped = std::min<uint64_t>(endBytes, _size);
    uint64_t cur = _usedSizePtr->load(std::memory_order_relaxed);
    while (cur < clamped) {
        if (_usedSizePtr->compare_exchange_weak(cur, clamped, std::memory_order_relaxed)) break;
    }
}
- (id<MTLBuffer>)_allocBufferWithLength:(NSUInteger)length
                                options:(MTLResourceOptions)options
                                 offset:(NSUInteger)offset {
    if (!gDeviceObject) return nil;
    id<MTLBuffer> b = [(id<MTLDevice>)gDeviceObject newBufferWithLength:length options:options];
    if ([(id)b isKindOfClass:[SnapMTLObject class]]) {
        ((SnapMTLObject*)b)->_parentHeap = (id<MTLHeap>)self;
        ((SnapMTLObject*)b)->_heapOffset = offset;
    }
    return b;
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    if (!gDeviceObject) return nil;
    const MTLSizeAndAlign sa =
        [(id<MTLDevice>)gDeviceObject heapBufferSizeAndAlignWithLength:length options:options];
    const NSUInteger a = sa.align ? sa.align : 256u;
    const NSUInteger aligned = (sa.size + a - 1u) & ~(a - 1u);
    NSUInteger off = 0u;
    if (![self _reserveAutomaticOffset:&off size:aligned align:a]) return nil;
    id<MTLBuffer> b = [self _allocBufferWithLength:length options:options offset:off];
    if (!b) {
        [self _rollbackAutomaticReservation:aligned];
        return nil;
    }
    if ([(id)b isKindOfClass:[SnapMTLObject class]] && _usedSizePtr) {
        ((SnapMTLObject*)b)->_heapAllocBytes = aligned;
        ((SnapMTLObject*)b)->_heapUsedCounter = _usedSizePtr;
    }
    return b;
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length
                             options:(MTLResourceOptions)options
                              offset:(NSUInteger)offset {
    if (!gDeviceObject) return nil;
    const MTLSizeAndAlign sa =
        [(id<MTLDevice>)gDeviceObject heapBufferSizeAndAlignWithLength:length options:options];
    const NSUInteger a = sa.align ? sa.align : 256u;
    const NSUInteger aligned = (sa.size + a - 1u) & ~(a - 1u);
    if (offset > _size || aligned > _size - offset) return nil;
    id<MTLBuffer> b = [self _allocBufferWithLength:length options:options offset:offset];
    if (b) [self _recordPlacementHighWaterEnd:(offset + aligned)];
    return b;
}
- (id<MTLTexture>)_allocTextureWithDescriptor:(MTLTextureDescriptor*)d offset:(NSUInteger)offset {
    if (!gDeviceObject || !d) return nil;
    const BOOL wantSparse =
        (static_cast<NSInteger>(_heapType) == 2 /* MTLHeapTypeSparse */) ||
        ([d respondsToSelector:@selector(placementSparsePageSize)] && d.placementSparsePageSize != 0);
    id<MTLTexture> t = nil;
    if (wantSparse && gDevice) {
        snapmetal::runtime::TextureDescriptor td{};
        td.width = static_cast<uint32_t>(d.width);
        td.height = static_cast<uint32_t>(d.height);
        td.depth = static_cast<uint32_t>(d.depth);
        td.mip_levels = static_cast<uint32_t>(d.mipmapLevelCount);
        td.array_length = static_cast<uint32_t>(d.arrayLength);
        const NSUInteger sc = d.sampleCount;
        td.sample_count = (sc == 4u) ? 4u : ((sc == 2u) ? 2u : 1u);
        td.pixel_format = static_cast<uint32_t>(d.pixelFormat);
        td.texture_type = static_cast<uint32_t>(d.textureType);
        td.usage = static_cast<uint32_t>(d.usage);
        td.resource_options = static_cast<uint32_t>(d.resourceOptions);
        td.swizzle_packed = pack_mtl_swizzle(d.swizzle);
        auto st = gDevice->new_sparse_texture(td);
        if (st && st->texture) {
            SnapMTLTexture* out = [SnapMTLTexture new];
            out->_tex = st->texture;
            if ([d respondsToSelector:@selector(compressionType)]) {
                out->_compressionType = d.compressionType;
            }
            t = (id<MTLTexture>)out;
        }
    } else {
        t = [(id<MTLDevice>)gDeviceObject newTextureWithDescriptor:d];
    }
    if ([(id)t isKindOfClass:[SnapMTLObject class]]) {
        ((SnapMTLObject*)t)->_parentHeap = (id<MTLHeap>)self;
        ((SnapMTLObject*)t)->_heapOffset = offset;
    }
    return t;
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)d {
    if (!gDeviceObject || !d) return nil;
    const MTLSizeAndAlign sa = [(id<MTLDevice>)gDeviceObject heapTextureSizeAndAlignWithDescriptor:d];
    const NSUInteger a = sa.align ? sa.align : 256u;
    const NSUInteger aligned = (sa.size + a - 1u) & ~(a - 1u);
    NSUInteger off = 0u;
    if (![self _reserveAutomaticOffset:&off size:aligned align:a]) return nil;
    id<MTLTexture> t = [self _allocTextureWithDescriptor:d offset:off];
    if (!t) {
        [self _rollbackAutomaticReservation:aligned];
        return nil;
    }
    if ([(id)t isKindOfClass:[SnapMTLObject class]] && _usedSizePtr) {
        ((SnapMTLObject*)t)->_heapAllocBytes = aligned;
        ((SnapMTLObject*)t)->_heapUsedCounter = _usedSizePtr;
    }
    return t;
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)d offset:(NSUInteger)offset {
    if (!gDeviceObject || !d) return nil;
    const MTLSizeAndAlign sa = [(id<MTLDevice>)gDeviceObject heapTextureSizeAndAlignWithDescriptor:d];
    const NSUInteger a = sa.align ? sa.align : 256u;
    const NSUInteger aligned = (sa.size + a - 1u) & ~(a - 1u);
    if (offset > _size || aligned > _size - offset) return nil;
    id<MTLTexture> t = [self _allocTextureWithDescriptor:d offset:offset];
    if (t) [self _recordPlacementHighWaterEnd:(offset + aligned)];
    return t;
}
- (id<MTLAccelerationStructure>)_allocAccelerationStructureWithSize:(NSUInteger)size
                                                             offset:(NSUInteger)offset {
    if (!gDeviceObject) return nil;
    id<MTLAccelerationStructure> as =
        [(id<MTLDevice>)gDeviceObject newAccelerationStructureWithSize:size];
    if (as && [(id)as isKindOfClass:[SnapMTLObject class]]) {
        ((SnapMTLObject*)as)->_parentHeap = (id<MTLHeap>)self;
        ((SnapMTLObject*)as)->_heapOffset = offset;
    }
    return as;
}
- (id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size {
    if (!gDeviceObject) return nil;
    const MTLSizeAndAlign sa =
        [(id<MTLDevice>)gDeviceObject heapAccelerationStructureSizeAndAlignWithSize:size];
    const NSUInteger a = sa.align ? sa.align : 256u;
    const NSUInteger aligned = (sa.size + a - 1u) & ~(a - 1u);
    NSUInteger off = 0u;
    if (![self _reserveAutomaticOffset:&off size:aligned align:a]) return nil;
    id<MTLAccelerationStructure> as = [self _allocAccelerationStructureWithSize:size offset:off];
    if (!as) {
        [self _rollbackAutomaticReservation:aligned];
        return nil;
    }
    if ([(id)as isKindOfClass:[SnapMTLObject class]] && _usedSizePtr) {
        ((SnapMTLObject*)as)->_heapAllocBytes = aligned;
        ((SnapMTLObject*)as)->_heapUsedCounter = _usedSizePtr;
    }
    return as;
}
- (id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size
                                                          offset:(NSUInteger)offset {
    if (!gDeviceObject) return nil;
    const MTLSizeAndAlign sa =
        [(id<MTLDevice>)gDeviceObject heapAccelerationStructureSizeAndAlignWithSize:size];
    const NSUInteger a = sa.align ? sa.align : 256u;
    const NSUInteger aligned = (sa.size + a - 1u) & ~(a - 1u);
    if (offset > _size || aligned > _size - offset) return nil;
    id<MTLAccelerationStructure> as = [self _allocAccelerationStructureWithSize:size offset:offset];
    if (as) [self _recordPlacementHighWaterEnd:(offset + aligned)];
    return as;
}
- (id<MTLAccelerationStructure>)_allocAccelerationStructureWithDescriptor:
                                    (MTLAccelerationStructureDescriptor*)d
                                                                   offset:(NSUInteger)offset {
    if (!gDeviceObject || !d) return nil;
    id<MTLAccelerationStructure> as =
        [(id<MTLDevice>)gDeviceObject newAccelerationStructureWithDescriptor:d];
    if (as && [(id)as isKindOfClass:[SnapMTLObject class]]) {
        ((SnapMTLObject*)as)->_parentHeap = (id<MTLHeap>)self;
        ((SnapMTLObject*)as)->_heapOffset = offset;
    }
    return as;
}
- (id<MTLAccelerationStructure>)newAccelerationStructureWithDescriptor:(MTLAccelerationStructureDescriptor*)d {
    if (!gDeviceObject || !d) return nil;
    const MTLSizeAndAlign sa =
        [(id<MTLDevice>)gDeviceObject heapAccelerationStructureSizeAndAlignWithDescriptor:d];
    const NSUInteger a = sa.align ? sa.align : 256u;
    const NSUInteger aligned = (sa.size + a - 1u) & ~(a - 1u);
    NSUInteger off = 0u;
    if (![self _reserveAutomaticOffset:&off size:aligned align:a]) return nil;
    id<MTLAccelerationStructure> as = [self _allocAccelerationStructureWithDescriptor:d offset:off];
    if (!as) {
        [self _rollbackAutomaticReservation:aligned];
        return nil;
    }
    if ([(id)as isKindOfClass:[SnapMTLObject class]] && _usedSizePtr) {
        ((SnapMTLObject*)as)->_heapAllocBytes = aligned;
        ((SnapMTLObject*)as)->_heapUsedCounter = _usedSizePtr;
    }
    return as;
}
- (id<MTLAccelerationStructure>)newAccelerationStructureWithDescriptor:(MTLAccelerationStructureDescriptor*)d
                                                                offset:(NSUInteger)offset {
    if (!gDeviceObject || !d) return nil;
    const MTLSizeAndAlign sa =
        [(id<MTLDevice>)gDeviceObject heapAccelerationStructureSizeAndAlignWithDescriptor:d];
    const NSUInteger a = sa.align ? sa.align : 256u;
    const NSUInteger aligned = (sa.size + a - 1u) & ~(a - 1u);
    if (offset > _size || aligned > _size - offset) return nil;
    id<MTLAccelerationStructure> as = [self _allocAccelerationStructureWithDescriptor:d offset:offset];
    if (as) [self _recordPlacementHighWaterEnd:(offset + aligned)];
    return as;
}
- (id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size
                                                   resourceIndex:(NSUInteger)resourceIndex {
    (void)resourceIndex;
    return [self newAccelerationStructureWithSize:size];
}
- (id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size
                                                          offset:(NSUInteger)offset
                                                   resourceIndex:(NSUInteger)resourceIndex {
    (void)resourceIndex;
    return [self newAccelerationStructureWithSize:size offset:offset];
}
- (MTLResourceOptions)unfilteredResourceOptions { return _opts; }
- (NSUInteger)memoryPoolId { return 0u; }
- (NSString*)formattedDescription:(NSUInteger)indent {
    (void)indent;
    return [NSString stringWithFormat:@"<SnapMTLHeap size=%lu used=%lu>",
                                      static_cast<unsigned long>(_size),
                                      static_cast<unsigned long>([self usedSize])];
}
@end

@interface SnapMTLSampler : SnapMTLObject <MTLSamplerState> {
@public
    std::shared_ptr<snapmetal::runtime::SnapSampler> _samp;
    BOOL _supportArgBuf;
    BOOL _lodAverage;
}
@end
@implementation SnapMTLSampler
- (NSUInteger)pixelFormat { return MTLPixelFormatInvalid; }
- (MTLResourceID)gpuResourceID {
    return make_mtl_resource_id(_samp ? _samp->gpu_resource_id() : 0ull);
}
- (uint64_t)resourceIndex { return _samp ? static_cast<uint64_t>(_samp->bindless_slot) : 0ull; }
- (BOOL)supportArgumentBuffers { return _supportArgBuf; }
@end

@interface SnapMTLDepthStencil : SnapMTLObject <MTLDepthStencilState> {
@public
    std::shared_ptr<snapmetal::runtime::SnapDepthStencil> _ds;
}
@end
@implementation SnapMTLDepthStencil
- (MTLResourceID)gpuResourceID {
    return make_mtl_resource_id(_traceId);
}
@end

// ---- Ray Tracing Function Handles, Tables & Acceleration Structures ----

@interface SnapMTLFunctionHandle : SnapMTLObject <MTLFunctionHandle> {
@public
    MTLFunctionType _ftype;
    NSString* _fnName;
    uint32_t _handleId;
}
@end

@implementation SnapMTLFunctionHandle
- (MTLFunctionType)functionType { return _ftype; }
- (NSString*)name { return _fnName ?: @""; }
- (id<MTLDevice>)device { return gDeviceObject; }
- (MTLResourceID)gpuResourceID {
    return make_mtl_resource_id(static_cast<uint64_t>(_handleId));
}
@end

@interface SnapMTLVisibleFunctionTable : SnapMTLObject <MTLVisibleFunctionTable> {
@public
    std::shared_ptr<snapmetal::runtime::SnapVisibleFunctionTable> _vft;
}
@end

@implementation SnapMTLVisibleFunctionTable
- (MTLResourceID)gpuResourceID {
    return make_mtl_resource_id(_vft ? _vft->gpu_resource_id() : 0ull);
}
- (NSUInteger)allocatedSize {
    return (_vft && _vft->table_bo) ? static_cast<NSUInteger>(_vft->table_bo->bytes) : 0u;
}
- (void)setFunction:(id<MTLFunctionHandle>)function atIndex:(NSUInteger)index {
    if (!_vft) return;
    uint32_t hid = 0u;
    if (snap_is_cls((id)function, gClsSnapFunctionHandle)) {
        hid = ((SnapMTLFunctionHandle*)function)->_handleId;
    } else if (function && function.name.UTF8String) {
        hid = snap_function_handle_id(function.name.UTF8String);
    }
    _vft->set_function(static_cast<uint32_t>(index), hid);
}
- (void)setFunctions:(const id<MTLFunctionHandle> __nullable[])functions withRange:(NSRange)range {
    if (!_vft || !functions || range.length == 0u) return;
    std::vector<uint32_t> hids(range.length, 0u);
    for (NSUInteger k = 0; k < range.length; ++k) {
        id<MTLFunctionHandle> fn = functions[k];
        if (snap_is_cls((id)fn, gClsSnapFunctionHandle)) {
            hids[k] = ((SnapMTLFunctionHandle*)fn)->_handleId;
        } else if (fn && fn.name.UTF8String) {
            hids[k] = snap_function_handle_id(fn.name.UTF8String);
        }
    }
    _vft->set_functions(static_cast<uint32_t>(range.location), hids.data(),
                        static_cast<uint32_t>(hids.size()));
}
@end

@interface SnapMTLIntersectionFunctionTable : SnapMTLObject <MTLIntersectionFunctionTable> {
@public
    std::shared_ptr<snapmetal::runtime::SnapIntersectionFunctionTable> _ift;
}
@end

@implementation SnapMTLIntersectionFunctionTable
- (MTLResourceID)gpuResourceID {
    return make_mtl_resource_id(_ift ? _ift->gpu_resource_id() : 0ull);
}
- (NSUInteger)allocatedSize {
    return (_ift && _ift->table_bo) ? static_cast<NSUInteger>(_ift->table_bo->bytes) : 0u;
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (!_ift) return;
    auto sb = snap_is_cls((id)buffer, gClsSnapBuffer) ? ((SnapMTLBuffer*)buffer)->_buf : nullptr;
    _ift->set_buffer(static_cast<uint32_t>(index), sb, static_cast<uint64_t>(offset));
}
- (void)setBuffers:(const id<MTLBuffer> __nullable[])buffers
           offsets:(const NSUInteger[])offsets
         withRange:(NSRange)range {
    if (!_ift || !buffers) return;
    for (NSUInteger k = 0; k < range.length; ++k) {
        [self setBuffer:buffers[k] offset:(offsets ? offsets[k] : 0u) atIndex:(range.location + k)];
    }
}
- (void)setFunction:(id<MTLFunctionHandle>)function atIndex:(NSUInteger)index {
    if (!_ift) return;
    uint32_t hid = 0u;
    if (snap_is_cls((id)function, gClsSnapFunctionHandle)) {
        hid = ((SnapMTLFunctionHandle*)function)->_handleId;
    } else if (function && function.name.UTF8String) {
        hid = snap_function_handle_id(function.name.UTF8String);
    }
    _ift->set_function(static_cast<uint32_t>(index), hid);
}
- (void)setFunctions:(const id<MTLFunctionHandle> __nullable[])functions withRange:(NSRange)range {
    if (!_ift || !functions || range.length == 0u) return;
    std::vector<uint32_t> hids(range.length, 0u);
    for (NSUInteger k = 0; k < range.length; ++k) {
        id<MTLFunctionHandle> fn = functions[k];
        if (snap_is_cls((id)fn, gClsSnapFunctionHandle)) {
            hids[k] = ((SnapMTLFunctionHandle*)fn)->_handleId;
        } else if (fn && fn.name.UTF8String) {
            hids[k] = snap_function_handle_id(fn.name.UTF8String);
        }
    }
    _ift->set_functions(static_cast<uint32_t>(range.location), hids.data(),
                        static_cast<uint32_t>(hids.size()));
}
- (void)setOpaqueTriangleIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)sig
                                                   atIndex:(NSUInteger)index {
    (void)sig;
    if (_ift) _ift->set_opaque_triangle_intersection_function(static_cast<uint32_t>(index));
}
- (void)setOpaqueTriangleIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)sig
                                                 withRange:(NSRange)range {
    (void)sig;
    if (_ift) {
        _ift->set_opaque_triangle_intersection_function_range(
            static_cast<uint32_t>(range.location), static_cast<uint32_t>(range.length));
    }
}
- (void)setOpaqueCurveIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)sig
                                                atIndex:(NSUInteger)index {
    (void)sig;
    if (_ift) _ift->set_opaque_curve_intersection_function(static_cast<uint32_t>(index));
}
- (void)setOpaqueCurveIntersectionFunctionWithSignature:(MTLIntersectionFunctionSignature)sig
                                              withRange:(NSRange)range {
    (void)sig;
    if (!_ift) return;
    for (NSUInteger k = 0; k < range.length; ++k) {
        _ift->set_opaque_curve_intersection_function(static_cast<uint32_t>(range.location + k));
    }
}
- (void)setVisibleFunctionTable:(id<MTLVisibleFunctionTable>)functionTable
                  atBufferIndex:(NSUInteger)bufferIndex {
    if (!_ift) return;
    auto svft = snap_is_cls((id)functionTable, gClsSnapVisibleFunctionTable)
                    ? ((SnapMTLVisibleFunctionTable*)functionTable)->_vft
                    : nullptr;
    _ift->set_visible_function_table(static_cast<uint32_t>(bufferIndex), svft);
}
- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable[])functionTables
                 withBufferRange:(NSRange)bufferRange {
    if (!_ift || !functionTables) return;
    for (NSUInteger k = 0; k < bufferRange.length; ++k) {
        [self setVisibleFunctionTable:functionTables[k] atBufferIndex:(bufferRange.location + k)];
    }
}
@end

@interface SnapMTLAccelerationStructure : SnapMTLObject <MTLAccelerationStructure> {
@public
    std::shared_ptr<snapmetal::runtime::SnapAccelerationStructure> _as;
    id _asDescriptor;
}
@end

@implementation SnapMTLAccelerationStructure
- (NSUInteger)size { return _as ? static_cast<NSUInteger>(_as->size) : 0u; }
- (NSUInteger)allocatedSize {
    return (_as && _as->bo) ? static_cast<NSUInteger>(_as->bo->bytes) : [self size];
}
- (MTLResourceID)gpuResourceID {
    return make_mtl_resource_id(_as ? _as->gpu_resource_id() : 0ull);
}
- (uint64_t)gpuHandle { return [self gpuResourceID]._impl; }
- (NSUInteger)resourceIndex { return 0u; }
- (uint64_t)uniqueIdentifier { return [self gpuResourceID]._impl; }
- (uint64_t)accelerationStructureUniqueIdentifier { return [self gpuResourceID]._impl; }
- (id<MTLBuffer>)buffer { return nil; }
- (NSUInteger)bufferOffset { return 0u; }
- (id)descriptor { return _asDescriptor; }
- (void)setDescriptor:(id)d { _asDescriptor = d; }
- (MTLStorageMode)storageMode { return MTLStorageModePrivate; }
- (MTLResourceOptions)resourceOptions { return MTLResourceStorageModePrivate; }
@end

@interface SnapMTLArgumentEncoder : SnapMTLObject <MTLArgumentEncoder> {
@public
    std::shared_ptr<snapmetal::runtime::SnapArgumentEncoder> _enc;
    NSMutableDictionary<NSNumber*, MTLStructType*>* _nestedStructs;
}
+ (nullable instancetype)newGenericEncoder;
@end

// ---- Shader Library, Function & Pipelines ----

@class SnapMTLFunction;

@interface SnapMTLLibrary : SnapMTLObject <MTLLibrary> {
@public
    std::shared_ptr<snapmetal::runtime::SnapLibrary> _lib;
    NSMutableDictionary<NSString*, SnapMTLFunction*>* _stitchedFunctions;
}
@end

@interface SnapMTLFunctionConstant : MTLFunctionConstant {
@public
    NSString* _fcName;
    MTLDataType _fcType;
    NSUInteger _fcIndex;
    BOOL _fcRequired;
}
@end

@implementation SnapMTLFunctionConstant
- (NSString*)name { return _fcName ?: @""; }
- (MTLDataType)type { return _fcType; }
- (NSUInteger)index { return _fcIndex; }
- (BOOL)required { return _fcRequired; }
@end

@interface SnapMTLFunction : SnapMTLObject <MTLFunction> {
@public
    std::shared_ptr<snapmetal::runtime::SnapFunction> _fn;
    MTLFunctionType _ftype;
    MTLPatchType _patchType;
    NSInteger _patchControlPointCount;
    MTLFunctionOptions _fnOptions;
    NSDictionary<NSString*, MTLFunctionConstant*>* _fcDict;
}
@end

@implementation SnapMTLFunction
- (instancetype)init {
    self = [super init];
    if (self) {
        _patchType = MTLPatchTypeNone;
        _patchControlPointCount = -1;
        _fnOptions = MTLFunctionOptionNone;
    }
    return self;
}
- (MTLFunctionType)functionType { return _ftype; }
- (MTLPatchType)patchType { return _patchType; }
- (NSInteger)patchControlPointCount { return _patchControlPointCount; }
- (NSString*)name {
    if (!_fn) return @"";
    const std::string& n = !_fn->specialized_name.empty() ? _fn->specialized_name : _fn->name;
    return [NSString stringWithUTF8String:n.c_str()];
}
- (MTLFunctionOptions)options { return _fnOptions; }
- (NSArray<MTLVertexAttribute*>*)vertexAttributes { return @[]; }
- (NSArray<MTLAttribute*>*)stageInputAttributes { return @[]; }
- (NSDictionary<NSString*, MTLFunctionConstant*>*)functionConstantsDictionary {
    if (_fcDict) return _fcDict;
    if (!_fn) return @{};
    const uint8_t* bc_data = nullptr;
    size_t bc_size = 0u;
    if (_fn->bitcode_ref && _fn->bitcode_len > 0u &&
        _fn->bitcode_offset + _fn->bitcode_len <= _fn->bitcode_ref->size()) {
        bc_data = _fn->bitcode_ref->data() + _fn->bitcode_offset;
        bc_size = _fn->bitcode_len;
    } else if (!_fn->bitcode.empty()) {
        bc_data = _fn->bitcode.data();
        bc_size = _fn->bitcode.size();
    }
    NSMutableDictionary<NSString*, MTLFunctionConstant*>* dict = [NSMutableDictionary dictionary];
    if (bc_data && bc_size >= 4u) {
        std::vector<snapmetal::compiler::FunctionConstantInfo> fcs;
        if (snapmetal::compiler::BitcodeAirReader::inspect_function_constants(bc_data, bc_size, &fcs)) {
            for (const auto& info : fcs) {
                SnapMTLFunctionConstant* fc = [SnapMTLFunctionConstant new];
                fc->_fcName = [NSString stringWithUTF8String:info.name.c_str()];
                fc->_fcType = static_cast<MTLDataType>(info.mtl_data_type);
                fc->_fcIndex = static_cast<NSUInteger>(info.index);
                fc->_fcRequired = info.required ? YES : NO;
                if (fc->_fcName) dict[fc->_fcName] = fc;
            }
        }
    }
    _fcDict = [dict copy];
    return _fcDict;
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex {
    (void)bufferIndex;
    return (id<MTLArgumentEncoder>)[SnapMTLArgumentEncoder newGenericEncoder];
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex
                                                 reflection:(MTLAutoreleasedArgument*)reflection {
    if (reflection) {
        SnapMTLArgument* a = [SnapMTLArgument new];
        a->_argName = [NSString stringWithFormat:@"argument_buffer_%lu",
                                                 static_cast<unsigned long>(bufferIndex)];
        a->_argType = MTLArgumentTypeBuffer;
        a->_bindingAccess = MTLBindingAccessReadOnly;
        a->_argIndex = bufferIndex;
        a->_isActive = YES;
        a->_bufAlign = 8u;
        a->_bufSize = 64u * 8u;
        a->_bufDataType = MTLDataTypeStruct;
        *reflection = a;
    }
    return [self newArgumentEncoderWithBufferIndex:bufferIndex];
}
@end

@implementation SnapMTLLibrary
- (MTLLibraryType)type {
    if (_lib && _lib->archive.library_type == 2u) {
        return MTLLibraryTypeDynamic;
    }
    return MTLLibraryTypeExecutable;
}
- (NSString*)installName {
    if (_lib && !_lib->archive.install_name.empty()) {
        return [NSString stringWithUTF8String:_lib->archive.install_name.c_str()];
    }
    return nil;
}
- (nullable MTLFunctionReflection*)reflectionForFunctionWithName:(NSString*)functionName {
    (void)functionName;
    return nil;
}
- (NSArray<NSString*>*)externFunctionNames {
    NSMutableArray<NSString*>* arr = [NSMutableArray array];
    if (_lib) {
        for (const auto& e : _lib->archive.entries) {
            if (e.name != "__raw_air_module__" &&
                (e.raw_type == 3u || e.raw_type == 4u || e.raw_type == 5u)) {
                NSString* s = [NSString stringWithUTF8String:e.name.c_str()];
                if (s) [arr addObject:s];
            }
        }
    }
    return arr;
}
- (NSArray<NSString*>*)functionNames {
    NSMutableArray* arr = [NSMutableArray array];
    if (_lib) {
        for (const auto& e : _lib->archive.entries) {
            if (e.name != "__raw_air_module__") {
                [arr addObject:[NSString stringWithUTF8String:e.name.c_str()]];
            }
        }
    }
    if (_stitchedFunctions) {
        for (NSString* key in _stitchedFunctions) {
            [arr addObject:key];
        }
    }
    return arr;
}
- (id<MTLFunction>)newFunctionWithName:(NSString*)name {
    return [self _snapNewFunctionWithName:name constantValues:nil error:nil];
}
- (id<MTLFunction>)nb_newFunctionWithZeroConstants:(NSString*)name {
    return [self _snapNewFunctionWithName:name constantValues:nil error:nil];
}
- (id<MTLFunction>)newFunctionWithName:(NSString*)name
                        constantValues:(MTLFunctionConstantValues*)values
                                 error:(NSError**)error {
    return [self _snapNewFunctionWithName:name constantValues:values error:error];
}
- (nullable id<MTLFunction>)_snapNewFunctionWithName:(nullable NSString*)name
                                      constantValues:(nullable MTLFunctionConstantValues*)values
                                               error:(NSError * __autoreleasing _Nullable * _Nullable)error {
    if ((!_lib && !_stitchedFunctions) || !name) {
        if (gDevice) gDevice->record_error(snapmetal::runtime::SnapErrorCode::FuncMissing, 0, "null lib/name");
        if (error) *error = make_mtl_error(@"missing function name");
        return nil;
    }

    auto extract_fc_overrides = [&](std::vector<snapmetal::compiler::FunctionConstantOverride>& dst) {
        if (!values) return;
        auto extract_arr = [&](NSArray* arr, bool by_idx) {
            for (id item in arr) {
                snapmetal::compiler::FunctionConstantOverride ov{};
                ov.by_index = by_idx;
                if ([item respondsToSelector:@selector(index)]) {
                    ov.index = static_cast<uint32_t>(
                        ((NSUInteger (*)(id, SEL))objc_msgSend)(item, @selector(index)));
                }
                if ([item respondsToSelector:@selector(name)]) {
                    NSString* nm = ((NSString* (*)(id, SEL))objc_msgSend)(item, @selector(name));
                    if (nm && nm.UTF8String) ov.name = nm.UTF8String;
                }
                if ([item respondsToSelector:@selector(data)]) {
                    const void* dp = ((void* (*)(id, SEL))objc_msgSend)(item, @selector(data));
                    if (dp) {
                        const NSUInteger dt =
                            [item respondsToSelector:@selector(dataType)]
                                ? ((NSUInteger (*)(id, SEL))objc_msgSend)(item, @selector(dataType))
                                : 0;
                        auto mtl_data_type_bytes = [](NSUInteger t) -> size_t {
                            switch (t) {
                            case 45: case 49: case 53: return 1u;
                            case 16: case 37: case 41: case 46: case 50: case 54: case 121: return 2u;
                            case 47: case 51: case 55: return 3u;
                            case 3:  case 29: case 33: case 17: case 38: case 42: case 48: case 52: case 56: case 122: return 4u;
                            case 18: case 39: case 43: case 123: return 6u;
                            case 4:  case 30: case 34: case 19: case 40: case 44: case 81: case 85: case 124:
                            case 20: return 8u; // Half2x2
                            case 5:  case 31: case 35:
                            case 23: return 12u; // Half3x2
                            case 6:  case 32: case 36: case 82: case 86:
                            case 7:  // Float2x2
                            case 21: // Half2x3
                            case 22: // Half2x4
                            case 26: return 16u; // Half4x2
                            case 10: // Float3x2
                            case 24: // Half3x3
                            case 25: // Half3x4
                            case 83: case 87: return 24u;
                            case 8:  // Float2x3
                            case 9:  // Float2x4
                            case 13: // Float4x2
                            case 27: // Half4x3
                            case 28: // Half4x4
                            case 84: case 88: return 32u;
                            case 11: // Float3x3
                            case 12: return 48u; // Float3x4
                            case 14: // Float4x3
                            case 15: return 64u; // Float4x4
                            default: return 4u;
                            }
                        };
                        const size_t sz = mtl_data_type_bytes(dt);
                        const auto* b = static_cast<const uint8_t*>(dp);
                        ov.bytes.assign(b, b + sz);
                        dst.push_back(std::move(ov));
                    }
                }
            }
        };
        // Call via SnapMetalPrivateSPI category so ARC owns and releases the +1 retained NSArray!
        if ([values respondsToSelector:@selector(newIndexedConstantArray)]) {
            extract_arr([values newIndexedConstantArray], true);
        }
        if ([values respondsToSelector:@selector(newNamedConstantArray)]) {
            extract_arr([values newNamedConstantArray], false);
        }
    };

    if (_stitchedFunctions) {
        SnapMTLFunction* stitched = _stitchedFunctions[name];
        if (stitched && stitched->_fn) {
            auto cloned = std::make_shared<snapmetal::runtime::SnapFunction>(*stitched->_fn);
            extract_fc_overrides(cloned->constant_overrides);
            mark_once(gMarkFunc, 0x6703u);
            SnapMTLFunction* out = [SnapMTLFunction new];
            out->_fn = cloned;
            out->_ftype = stitched->_ftype;
            if (error) *error = nil;
            return (id<MTLFunction>)out;
        }
    }

    if (!_lib) {
        if (gDevice) gDevice->record_error(snapmetal::runtime::SnapErrorCode::FuncMissing, 0,
                                           name.UTF8String ? name.UTF8String : "stitched");
        if (error) *error = make_mtl_error([NSString stringWithFormat:@"function '%@' not found", name]);
        return nil;
    }

    const char* cname = name.UTF8String;
    const snapmetal::compiler::MetallibEntry* found = _lib->archive.find(cname);
    if (!found && _lib->archive.entries.size() == 1u) {
        found = &_lib->archive.entries[0];
    }
    if (!found) {
        if (gDevice) {
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::FuncMissing, 0,
                                  cname ? cname : "unknown");
        }
        if (error) *error = make_mtl_error([NSString stringWithFormat:@"function '%@' not found", name]);
        return nil;
    }

    auto fn = std::make_shared<snapmetal::runtime::SnapFunction>();
    fn->library = _lib;
    fn->name = cname;
    fn->stage = found->stage;
    if (_lib->archive.backing_blob && found->backing_size > 0u) {
        fn->bitcode_ref = _lib->archive.backing_blob;
        fn->bitcode_offset = found->backing_offset;
        fn->bitcode_len = found->backing_size;
    } else {
        fn->bitcode_ref = std::shared_ptr<const std::vector<uint8_t>>(_lib, &found->bitcode);
    }
    extract_fc_overrides(fn->constant_overrides);

    mark_once(gMarkFunc, 0x6703u);
    SnapMTLFunction* out = [SnapMTLFunction new];
    out->_fn = fn;
    if (found->raw_type == 4u || found->raw_type == 5u) {
        out->_ftype = MTLFunctionTypeVisible;
    } else if (found->raw_type == 6u) {
        out->_ftype = MTLFunctionTypeIntersection;
    } else if (found->raw_type == 7u || found->stage == snapmetal::compiler::ShaderStage::Mesh) {
        out->_ftype = MTLFunctionTypeMesh;
    } else if (found->raw_type == 8u || found->stage == snapmetal::compiler::ShaderStage::Object) {
        out->_ftype = MTLFunctionTypeObject;
    } else {
        out->_ftype = (found->stage == snapmetal::compiler::ShaderStage::Vertex)   ? MTLFunctionTypeVertex
                    : (found->stage == snapmetal::compiler::ShaderStage::Fragment) ? MTLFunctionTypeFragment
                                                                                   : MTLFunctionTypeKernel;
    }
    if (error) *error = nil;
    return (id<MTLFunction>)out;
}
static dispatch_queue_t snapmetal_compile_queue() {
    static dispatch_queue_t q = nullptr;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_CONCURRENT, QOS_CLASS_USER_INITIATED, 0);
        q = dispatch_queue_create("com.snapmetal.pipeline.compile", attr);
    });
    return q;
}

- (void)newFunctionWithName:(NSString*)name
             constantValues:(MTLFunctionConstantValues*)values
          completionHandler:(void (^)(id<MTLFunction>, NSError*))handler {
    NSString* nameCopy = [name copy];
    MTLFunctionConstantValues* valCopy = [values copy];
    dispatch_async(snapmetal_compile_queue(), ^{
        NSError* err = nil;
        id<MTLFunction> f = [self newFunctionWithName:nameCopy constantValues:valCopy error:&err];
        if (handler) handler(f, err);
    });
}
- (id<MTLFunction>)newFunctionWithDescriptor:(MTLFunctionDescriptor*)d error:(NSError**)error {
    if (!d) {
        if (error) *error = make_mtl_error(@"nil function descriptor");
        return nil;
    }
    id<MTLFunction> f = [self _snapNewFunctionWithName:d.name constantValues:d.constantValues error:error];
    if (f && [(id)f isKindOfClass:[SnapMTLFunction class]]) {
        SnapMTLFunction* sf = (SnapMTLFunction*)f;
        sf->_fnOptions = d.options;
        if (d.specializedName.length > 0) {
            sf->_fn->specialized_name = d.specializedName.UTF8String;
        }
    }
    return f;
}
- (void)newFunctionWithDescriptor:(MTLFunctionDescriptor*)d
                completionHandler:(void (^)(id<MTLFunction>, NSError*))handler {
    MTLFunctionDescriptor* dCopy = [d copy];
    dispatch_async(snapmetal_compile_queue(), ^{
        NSError* err = nil;
        id<MTLFunction> f = [self newFunctionWithDescriptor:dCopy error:&err];
        if (handler) handler(f, err);
    });
}
- (id<MTLFunction>)newIntersectionFunctionWithDescriptor:(MTLIntersectionFunctionDescriptor*)d
                                                   error:(NSError**)error {
    id<MTLFunction> f = [self newFunctionWithDescriptor:d error:error];
    if (f && [(id)f isKindOfClass:[SnapMTLFunction class]]) {
        ((SnapMTLFunction*)f)->_ftype = MTLFunctionTypeIntersection;
    }
    return f;
}
- (void)newIntersectionFunctionWithDescriptor:(MTLIntersectionFunctionDescriptor*)d
                            completionHandler:(void (^)(id<MTLFunction>, NSError*))handler {
    MTLIntersectionFunctionDescriptor* dCopy = [d copy];
    dispatch_async(snapmetal_compile_queue(), ^{
        NSError* err = nil;
        id<MTLFunction> f = [self newIntersectionFunctionWithDescriptor:dCopy error:&err];
        if (handler) handler(f, err);
    });
}
@end

@interface SnapMTLRenderPipeline : SnapMTLObject <MTLRenderPipelineState> {
@public
    std::shared_ptr<snapmetal::runtime::SnapRenderPipeline> _pipe;
    std::shared_ptr<snapmetal::runtime::SnapMeshPipeline> _meshPipe;
    snapmetal::runtime::SnapRenderPipelineDesc _origDesc;
    BOOL _hasOrigDesc;
    snapmetal::runtime::SnapMeshPipelineDesc _origMeshDesc;
    BOOL _hasOrigMeshDesc;
    BOOL _supportICB;
    NSUInteger _maxMeshGrid;
    MTLShaderValidation _shaderValidation;
}
@end
@implementation SnapMTLRenderPipeline
- (nullable MTLRenderPipelineReflection*)reflection { return nil; }
- (MTLSize)requiredThreadsPerTileThreadgroup { return MTLSizeMake(0, 0, 0); }
- (MTLSize)requiredThreadsPerObjectThreadgroup { return MTLSizeMake(0, 0, 0); }
- (MTLSize)requiredThreadsPerMeshThreadgroup { return MTLSizeMake(0, 0, 0); }
- (nullable id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id<MTL4BinaryFunction>)function
                                                             stage:(MTLRenderStages)stage {
    (void)stage;
    if (!function) return nil;
    NSString* nm = function.name ?: @"";
    if (!nm.length) return nil;
    SnapMTLFunctionHandle* h = [SnapMTLFunctionHandle new];
    h->_ftype = function.functionType;
    h->_fnName = [nm copy];
    h->_handleId = snap_function_handle_id(nm.UTF8String ? nm.UTF8String : "");
    return (id<MTLFunctionHandle>)h;
}
- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithBinaryFunctions:
                                           (MTL4RenderPipelineBinaryFunctionsDescriptor*)binaryFunctionsDescriptor
                                                                           error:(NSError**)error {
    (void)binaryFunctionsDescriptor;
    if (error) *error = make_mtl_error(@"MTL4 binary function specialization not supported");
    return nil;
}
- (MTL4PipelineDescriptor*)newRenderPipelineDescriptorForSpecialization {
    return [MTL4RenderPipelineDescriptor new];
}
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
- (NSUInteger)threadExecutionWidth {
    if (_meshPipe) {
        return _meshPipe->mesh_shader.uses_simd_ops ? 32 : 64;
    }
    if (_pipe && (_pipe->vs.uses_simd_ops || _pipe->fs.uses_simd_ops)) return 32;
    return 64;
}
- (BOOL)supportIndirectCommandBuffers {
    if (_pipe && _pipe->support_indirect_command_buffers) return YES;
    return _supportICB;
}
- (NSUInteger)imageblockSampleLength {
    if (_pipe) return static_cast<NSUInteger>(_pipe->fs.imageblock_bytes_per_sample);
    if (_meshPipe) return static_cast<NSUInteger>(_meshPipe->fs.imageblock_bytes_per_sample);
    return 0;
}
- (NSUInteger)imageblockMemoryLengthForDimensions:(MTLSize)dims {
    const NSUInteger bps = [self imageblockSampleLength];
    const NSUInteger samples =
        (_pipe && _pipe->hw_desc.raster_sample_count > 1u) ? _pipe->hw_desc.raster_sample_count : 1u;
    return (dims.width * dims.height * bps * samples + 15u) & ~15u;
}
- (BOOL)threadgroupSizeMatchesTileSize { return NO; }
- (NSUInteger)allocatedSize {
    uint64_t total = 0u;
    if (_pipe) {
        if (_pipe->vs_bo) total += _pipe->vs_bo->bytes;
        if (_pipe->fs_bo) total += _pipe->fs_bo->bytes;
        if (_pipe->sds_core_bo) total += _pipe->sds_core_bo->bytes;
    }
    if (_meshPipe) {
        if (_meshPipe->object_bo) total += _meshPipe->object_bo->bytes;
        if (_meshPipe->mesh_bo) total += _meshPipe->mesh_bo->bytes;
        if (_meshPipe->fs_bo) total += _meshPipe->fs_bo->bytes;
    }
    return static_cast<NSUInteger>(total);
}
- (MTLResourceID)gpuResourceID {
    if (_meshPipe) return make_mtl_resource_id(_meshPipe->gpu_resource_id());
    if (_pipe) return make_mtl_resource_id(_pipe->gpu_resource_id());
    return make_mtl_resource_id(0ull);
}
- (NSUInteger)maxTotalThreadsPerObjectThreadgroup {
    return _meshPipe ? static_cast<NSUInteger>(_meshPipe->max_total_threads_per_object_threadgroup) : 1024u;
}
- (NSUInteger)maxTotalThreadsPerMeshThreadgroup {
    return _meshPipe ? static_cast<NSUInteger>(_meshPipe->max_total_threads_per_mesh_threadgroup) : 1024u;
}
- (NSUInteger)objectThreadExecutionWidth {
    return (_meshPipe && _meshPipe->object_shader.uses_simd_ops) ? 32u : 64u;
}
- (NSUInteger)meshThreadExecutionWidth {
    return (_meshPipe && _meshPipe->mesh_shader.uses_simd_ops) ? 32u : 64u;
}
- (NSUInteger)maxTotalThreadgroupsPerMeshGrid {
    return _maxMeshGrid ? _maxMeshGrid : 1024u;
}
- (MTLShaderValidation)shaderValidation { return _shaderValidation; }
- (id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function
                                              stage:(MTLRenderStages)stage {
    (void)stage;
    if (!function) return nil;
    SnapMTLFunctionHandle* h = [SnapMTLFunctionHandle new];
    h->_ftype = function.functionType;
    h->_fnName = [function.name copy] ?: @"";
    h->_handleId = snap_function_handle_id(h->_fnName.UTF8String ? h->_fnName.UTF8String : "");
    return (id<MTLFunctionHandle>)h;
}
- (id<MTLFunctionHandle>)functionHandleWithName:(NSString*)name stage:(MTLRenderStages)stage {
    (void)stage;
    if (!name.length) return nil;
    SnapMTLFunctionHandle* h = [SnapMTLFunctionHandle new];
    h->_ftype = MTLFunctionTypeVisible;
    h->_fnName = [name copy];
    h->_handleId = snap_function_handle_id(name.UTF8String ? name.UTF8String : "");
    return (id<MTLFunctionHandle>)h;
}
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:(MTLVisibleFunctionTableDescriptor*)d
                                                               stage:(MTLRenderStages)stage {
    (void)stage;
    if (!gDevice || !d) return nil;
    auto vft = gDevice->new_visible_function_table(static_cast<uint32_t>(d.functionCount));
    if (!vft) return nil;
    SnapMTLVisibleFunctionTable* out = [SnapMTLVisibleFunctionTable new];
    out->_vft = std::move(vft);
    return (id<MTLVisibleFunctionTable>)out;
}
- (id<MTLIntersectionFunctionTable>)newIntersectionFunctionTableWithDescriptor:
                                        (MTLIntersectionFunctionTableDescriptor*)d
                                                                         stage:(MTLRenderStages)stage {
    (void)stage;
    if (!gDevice || !d) return nil;
    auto ift = gDevice->new_intersection_function_table(static_cast<uint32_t>(d.functionCount));
    if (!ift) return nil;
    SnapMTLIntersectionFunctionTable* out = [SnapMTLIntersectionFunctionTable new];
    out->_ift = std::move(ift);
    return (id<MTLIntersectionFunctionTable>)out;
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithAdditionalBinaryFunctions:
                                  (MTLRenderPipelineFunctionsDescriptor*)additionalBinaryFunctions
                                                                            error:(NSError**)error {
    if (!gDevice) {
        if (error) *error = make_mtl_error(@"device unavailable");
        return nil;
    }
    auto append_fns = [](NSArray<id<MTLFunction>>* arr,
                         std::vector<std::pair<std::string, std::shared_ptr<snapmetal::runtime::SnapFunction>>>& dst) {
        for (id<MTLFunction> f in arr) {
            if (![(id)f isKindOfClass:[SnapMTLFunction class]] || !((SnapMTLFunction*)f)->_fn) continue;
            auto sf = ((SnapMTLFunction*)f)->_fn;
            std::string key = !sf->specialized_name.empty() ? sf->specialized_name : sf->name;
            dst.emplace_back(std::move(key), std::move(sf));
        }
    };
    if (_meshPipe) {
        if (!_hasOrigMeshDesc) {
            SnapMTLRenderPipeline* clone = [SnapMTLRenderPipeline new];
            clone->_pipe = _pipe;
            clone->_meshPipe = _meshPipe;
            clone->_supportICB = _supportICB;
            clone->_maxMeshGrid = _maxMeshGrid;
            clone->_shaderValidation = _shaderValidation;
            if (error) *error = nil;
            return (id<MTLRenderPipelineState>)clone;
        }
        snapmetal::runtime::SnapMeshPipelineDesc md = _origMeshDesc;
        if (additionalBinaryFunctions) {
            append_fns(additionalBinaryFunctions.vertexAdditionalBinaryFunctions, md.linked_object_functions);
            append_fns(additionalBinaryFunctions.vertexAdditionalBinaryFunctions, md.linked_mesh_functions);
            append_fns(additionalBinaryFunctions.fragmentAdditionalBinaryFunctions, md.linked_fragment_functions);
        }
        std::string err;
        auto nmp = gDevice->new_mesh_render_pipeline(md, &err);
        if (!nmp) {
            if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
            return nil;
        }
        SnapMTLRenderPipeline* out = [SnapMTLRenderPipeline new];
        out->_meshPipe = nmp;
        out->_pipe = nmp->raster_rpipe;
        out->_origMeshDesc = std::move(md);
        out->_hasOrigMeshDesc = YES;
        out->_supportICB = _supportICB;
        out->_maxMeshGrid = _maxMeshGrid;
        out->_shaderValidation = _shaderValidation;
        if (error) *error = nil;
        return (id<MTLRenderPipelineState>)out;
    }
    if (!_hasOrigDesc) {
        SnapMTLRenderPipeline* clone = [SnapMTLRenderPipeline new];
        clone->_pipe = _pipe;
        clone->_supportICB = _supportICB;
        clone->_maxMeshGrid = _maxMeshGrid;
        clone->_shaderValidation = _shaderValidation;
        if (error) *error = nil;
        return (id<MTLRenderPipelineState>)clone;
    }
    snapmetal::runtime::SnapRenderPipelineDesc pd = _origDesc;
    if (additionalBinaryFunctions) {
        append_fns(additionalBinaryFunctions.vertexAdditionalBinaryFunctions, pd.linked_vertex_functions);
        append_fns(additionalBinaryFunctions.fragmentAdditionalBinaryFunctions, pd.linked_fragment_functions);
    }
    std::string err;
    auto np = gDevice->new_render_pipeline(pd, &err);
    if (!np) {
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return nil;
    }
    SnapMTLRenderPipeline* out = [SnapMTLRenderPipeline new];
    out->_pipe = std::move(np);
    out->_origDesc = std::move(pd);
    out->_hasOrigDesc = YES;
    out->_supportICB = _supportICB;
    out->_shaderValidation = _shaderValidation;
    if (error) *error = nil;
    return (id<MTLRenderPipelineState>)out;
}
- (uint64_t)gpuHandle { return [self gpuResourceID]._impl; }
- (NSInteger)textureWriteRoundingMode { return 0; }
- (NSInteger)shaderValidationState { return static_cast<NSInteger>(_shaderValidation); }
- (BOOL)usesMeshShaderEmulation { return NO; }
- (void)setUsesMeshShaderEmulation:(BOOL)v { (void)v; }
- (uint32_t)getVertexShaderTelemetryID { return _pipe ? _pipe->pipe_id : 0u; }
- (uint32_t)getFragmentShaderTelemetryID { return _pipe ? _pipe->pipe_id : 0u; }
- (NSUInteger)vertexGlobalConstantsBase { return 0u; }
- (NSUInteger)vertexGlobalConstantsSize { return 0u; }
- (NSUInteger)fragmentGlobalConstantsBase { return 0u; }
- (NSUInteger)fragmentGlobalConstantsSize { return 0u; }
- (NSUInteger)tileGlobalConstantsBase { return 0u; }
- (NSUInteger)tileGlobalConstantsSize { return 0u; }
- (NSUInteger)objectGlobalConstantsBase { return 0u; }
- (NSUInteger)objectGlobalConstantsSize { return 0u; }
- (NSUInteger)meshGlobalConstantsBase { return 0u; }
- (NSUInteger)meshGlobalConstantsSize { return 0u; }
- (id)vertexDebugInstrumentationData { return nil; }
- (id)fragmentDebugInstrumentationData { return nil; }
- (id)tileDebugInstrumentationData { return nil; }
- (id)objectDebugInstrumentationData { return nil; }
- (id)meshDebugInstrumentationData { return nil; }
- (id)newVertexShaderDebugInfo { return nil; }
- (id)newFragmentShaderDebugInfo { return nil; }
- (id)reflectionForFunctionDescriptor:(id)d { (void)d; return nil; }
- (id)functionReflectionWithFunctionDescriptor:(id)d stage:(MTLRenderStages)st { (void)d; (void)st; return nil; }
- (id<MTLFunctionHandle>)vertexFunctionHandleWithFunction:(id<MTLFunction>)f {
    return [self functionHandleWithFunction:f stage:MTLRenderStageVertex];
}
- (id<MTLFunctionHandle>)fragmentFunctionHandleWithFunction:(id<MTLFunction>)f {
    return [self functionHandleWithFunction:f stage:MTLRenderStageFragment];
}
- (id<MTLFunctionHandle>)tileFunctionHandleWithFunction:(id<MTLFunction>)f {
    return [self functionHandleWithFunction:f stage:MTLRenderStageTile];
}
- (id<MTLFunctionHandle>)objectFunctionHandleWithFunction:(id<MTLFunction>)f {
    return [self functionHandleWithFunction:f stage:MTLRenderStageObject];
}
- (id<MTLFunctionHandle>)meshFunctionHandleWithFunction:(id<MTLFunction>)f {
    return [self functionHandleWithFunction:f stage:MTLRenderStageMesh];
}
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromVertexStageWithDescriptor:
                                   (MTLVisibleFunctionTableDescriptor*)d {
    return [self newVisibleFunctionTableWithDescriptor:d stage:MTLRenderStageVertex];
}
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromFragmentStageWithDescriptor:
                                   (MTLVisibleFunctionTableDescriptor*)d {
    return [self newVisibleFunctionTableWithDescriptor:d stage:MTLRenderStageFragment];
}
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromTileStageWithDescriptor:
                                   (MTLVisibleFunctionTableDescriptor*)d {
    return [self newVisibleFunctionTableWithDescriptor:d stage:MTLRenderStageTile];
}
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromObjectStageWithDescriptor:
                                   (MTLVisibleFunctionTableDescriptor*)d {
    return [self newVisibleFunctionTableWithDescriptor:d stage:MTLRenderStageObject];
}
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableFromMeshStageWithDescriptor:
                                   (MTLVisibleFunctionTableDescriptor*)d {
    return [self newVisibleFunctionTableWithDescriptor:d stage:MTLRenderStageMesh];
}
- (id<MTLIntersectionFunctionTable>)newVertexIntersectionFunctionTableWithDescriptor:
                                        (MTLIntersectionFunctionTableDescriptor*)d {
    return [self newIntersectionFunctionTableWithDescriptor:d stage:MTLRenderStageVertex];
}
- (id<MTLIntersectionFunctionTable>)newFragmentIntersectionFunctionTableWithDescriptor:
                                        (MTLIntersectionFunctionTableDescriptor*)d {
    return [self newIntersectionFunctionTableWithDescriptor:d stage:MTLRenderStageFragment];
}
- (id<MTLIntersectionFunctionTable>)newTileIntersectionFunctionTableWithDescriptor:
                                        (MTLIntersectionFunctionTableDescriptor*)d {
    return [self newIntersectionFunctionTableWithDescriptor:d stage:MTLRenderStageTile];
}
- (id<MTLIntersectionFunctionTable>)newObjectIntersectionFunctionTableWithDescriptor:
                                        (MTLIntersectionFunctionTableDescriptor*)d {
    return [self newIntersectionFunctionTableWithDescriptor:d stage:MTLRenderStageObject];
}
- (id<MTLIntersectionFunctionTable>)newMeshIntersectionFunctionTableWithDescriptor:
                                        (MTLIntersectionFunctionTableDescriptor*)d {
    return [self newIntersectionFunctionTableWithDescriptor:d stage:MTLRenderStageMesh];
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithAdditionalBinaryFunctions:(NSArray<id<MTLFunction>>*)vfns
                                                fragmentAdditionalBinaryFunctions:(NSArray<id<MTLFunction>>*)ffns
                                                                            error:(NSError**)error {
    MTLRenderPipelineFunctionsDescriptor* fd = [MTLRenderPipelineFunctionsDescriptor new];
    fd.vertexAdditionalBinaryFunctions = vfns;
    fd.fragmentAdditionalBinaryFunctions = ffns;
    return [self newRenderPipelineStateWithAdditionalBinaryFunctions:fd error:error];
}
- (id<MTLRenderPipelineState>)newTileRenderPipelineStateWithAdditionalBinaryFunctions:(NSArray<id<MTLFunction>>*)tfns
                                                                                error:(NSError**)error {
    MTLRenderPipelineFunctionsDescriptor* fd = [MTLRenderPipelineFunctionsDescriptor new];
    fd.tileAdditionalBinaryFunctions = tfns;
    return [self newRenderPipelineStateWithAdditionalBinaryFunctions:fd error:error];
}
@end

@interface SnapMTLTilePipeline : SnapMTLObject <MTLRenderPipelineState> {
@public
    std::shared_ptr<snapmetal::runtime::SnapTilePipeline> _pipe;
    snapmetal::runtime::SnapTilePipelineDesc _origDesc;
    BOOL _hasOrigDesc;
    MTLShaderValidation _shaderValidation;
}
@end
@implementation SnapMTLTilePipeline
- (nullable MTLRenderPipelineReflection*)reflection { return nil; }
- (MTLSize)requiredThreadsPerTileThreadgroup { return MTLSizeMake(0, 0, 0); }
- (MTLSize)requiredThreadsPerObjectThreadgroup { return MTLSizeMake(0, 0, 0); }
- (MTLSize)requiredThreadsPerMeshThreadgroup { return MTLSizeMake(0, 0, 0); }
- (NSUInteger)maxTotalThreadsPerObjectThreadgroup { return 0; }
- (NSUInteger)maxTotalThreadsPerMeshThreadgroup { return 0; }
- (NSUInteger)objectThreadExecutionWidth { return 0; }
- (NSUInteger)meshThreadExecutionWidth { return 0; }
- (NSUInteger)maxTotalThreadgroupsPerMeshGrid { return 0; }
- (nullable id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id<MTL4BinaryFunction>)function
                                                             stage:(MTLRenderStages)stage {
    (void)stage;
    if (!function) return nil;
    NSString* nm = function.name ?: @"";
    if (!nm.length) return nil;
    SnapMTLFunctionHandle* h = [SnapMTLFunctionHandle new];
    h->_ftype = function.functionType;
    h->_fnName = [nm copy];
    h->_handleId = snap_function_handle_id(nm.UTF8String ? nm.UTF8String : "");
    return (id<MTLFunctionHandle>)h;
}
- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithBinaryFunctions:
                                           (MTL4RenderPipelineBinaryFunctionsDescriptor*)binaryFunctionsDescriptor
                                                                           error:(NSError**)error {
    (void)binaryFunctionsDescriptor;
    if (error) *error = make_mtl_error(@"MTL4 binary function specialization not supported");
    return nil;
}
- (MTL4PipelineDescriptor*)newRenderPipelineDescriptorForSpecialization {
    return [MTL4TileRenderPipelineDescriptor new];
}
- (NSUInteger)maxTotalThreadsPerThreadgroup {
    return _pipe ? static_cast<NSUInteger>(_pipe->max_total_threads_per_threadgroup) : 1024;
}
- (NSUInteger)threadExecutionWidth {
    return (_pipe && _pipe->tile_shader.uses_simd_ops) ? 32 : 64;
}
- (BOOL)supportIndirectCommandBuffers { return NO; }
- (NSUInteger)imageblockSampleLength {
    return _pipe ? static_cast<NSUInteger>(_pipe->imageblock_bytes_per_sample) : 0;
}
- (NSUInteger)imageblockMemoryLengthForDimensions:(MTLSize)dims {
    const NSUInteger bps = [self imageblockSampleLength];
    const NSUInteger samples =
        (_pipe && _pipe->raster_sample_count > 1u) ? _pipe->raster_sample_count : 1u;
    return (dims.width * dims.height * bps * samples + 15u) & ~15u;
}
- (BOOL)threadgroupSizeMatchesTileSize {
    return _pipe ? (_pipe->threadgroup_size_matches_tile_size ? YES : NO) : YES;
}
- (NSUInteger)allocatedSize {
    return (_pipe && _pipe->tile_bo) ? static_cast<NSUInteger>(_pipe->tile_bo->bytes) : 0u;
}
- (MTLResourceID)gpuResourceID {
    return make_mtl_resource_id(_pipe ? static_cast<uint64_t>(_pipe->pipe_id) : 0ull);
}
- (MTLShaderValidation)shaderValidation { return _shaderValidation; }
- (id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function
                                              stage:(MTLRenderStages)stage {
    (void)stage;
    if (!function) return nil;
    SnapMTLFunctionHandle* h = [SnapMTLFunctionHandle new];
    h->_ftype = function.functionType;
    h->_fnName = [function.name copy] ?: @"";
    h->_handleId = snap_function_handle_id(h->_fnName.UTF8String ? h->_fnName.UTF8String : "");
    return (id<MTLFunctionHandle>)h;
}
- (id<MTLFunctionHandle>)functionHandleWithName:(NSString*)name stage:(MTLRenderStages)stage {
    (void)stage;
    if (!name.length) return nil;
    SnapMTLFunctionHandle* h = [SnapMTLFunctionHandle new];
    h->_ftype = MTLFunctionTypeVisible;
    h->_fnName = [name copy];
    h->_handleId = snap_function_handle_id(name.UTF8String ? name.UTF8String : "");
    return (id<MTLFunctionHandle>)h;
}
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:(MTLVisibleFunctionTableDescriptor*)d
                                                               stage:(MTLRenderStages)stage {
    (void)stage;
    if (!gDevice || !d) return nil;
    auto vft = gDevice->new_visible_function_table(static_cast<uint32_t>(d.functionCount));
    if (!vft) return nil;
    SnapMTLVisibleFunctionTable* out = [SnapMTLVisibleFunctionTable new];
    out->_vft = std::move(vft);
    return (id<MTLVisibleFunctionTable>)out;
}
- (id<MTLIntersectionFunctionTable>)newIntersectionFunctionTableWithDescriptor:
                                        (MTLIntersectionFunctionTableDescriptor*)d
                                                                         stage:(MTLRenderStages)stage {
    (void)stage;
    if (!gDevice || !d) return nil;
    auto ift = gDevice->new_intersection_function_table(static_cast<uint32_t>(d.functionCount));
    if (!ift) return nil;
    SnapMTLIntersectionFunctionTable* out = [SnapMTLIntersectionFunctionTable new];
    out->_ift = std::move(ift);
    return (id<MTLIntersectionFunctionTable>)out;
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithAdditionalBinaryFunctions:
                                  (MTLRenderPipelineFunctionsDescriptor*)additionalBinaryFunctions
                                                                            error:(NSError**)error {
    if (!gDevice || !_hasOrigDesc) {
        SnapMTLTilePipeline* clone = [SnapMTLTilePipeline new];
        clone->_pipe = _pipe;
        clone->_shaderValidation = _shaderValidation;
        if (error) *error = nil;
        return (id<MTLRenderPipelineState>)clone;
    }
    snapmetal::runtime::SnapTilePipelineDesc td = _origDesc;
    if (additionalBinaryFunctions && additionalBinaryFunctions.tileAdditionalBinaryFunctions) {
        for (id<MTLFunction> f in additionalBinaryFunctions.tileAdditionalBinaryFunctions) {
            if (![(id)f isKindOfClass:[SnapMTLFunction class]] || !((SnapMTLFunction*)f)->_fn) continue;
            auto sf = ((SnapMTLFunction*)f)->_fn;
            std::string key = !sf->specialized_name.empty() ? sf->specialized_name : sf->name;
            td.linked_functions.emplace_back(std::move(key), std::move(sf));
        }
    }
    std::string err;
    auto np = gDevice->new_tile_pipeline(td, &err);
    if (!np) {
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return nil;
    }
    SnapMTLTilePipeline* out = [SnapMTLTilePipeline new];
    out->_pipe = std::move(np);
    out->_origDesc = std::move(td);
    out->_hasOrigDesc = YES;
    out->_shaderValidation = _shaderValidation;
    if (error) *error = nil;
    return (id<MTLRenderPipelineState>)out;
}
@end

@interface SnapMTLComputePipeline : SnapMTLObject <MTLComputePipelineState> {
@public
    std::shared_ptr<snapmetal::runtime::SnapComputePipeline> _pipe;
    std::shared_ptr<snapmetal::runtime::SnapFunction> _origFn;
    std::vector<std::pair<std::string, std::shared_ptr<snapmetal::runtime::SnapFunction>>> _origLinked;
    std::vector<std::shared_ptr<snapmetal::runtime::SnapBinaryArchive>> _origArchives;
    std::vector<std::shared_ptr<snapmetal::runtime::SnapDynamicLibrary>> _origDylibs;
    MTLShaderValidation _shaderValidation;
}
@end
@implementation SnapMTLComputePipeline
- (nullable MTLComputePipelineReflection*)reflection { return nil; }
- (MTLSize)requiredThreadsPerThreadgroup { return MTLSizeMake(0, 0, 0); }
- (nullable id<MTLFunctionHandle>)functionHandleWithBinaryFunction:(id<MTL4BinaryFunction>)function {
    if (!function) return nil;
    NSString* nm = function.name ?: @"";
    if (!nm.length) return nil;
    SnapMTLFunctionHandle* h = [SnapMTLFunctionHandle new];
    h->_ftype = function.functionType;
    h->_fnName = [nm copy];
    h->_handleId = snap_function_handle_id(nm.UTF8String ? nm.UTF8String : "");
    return (id<MTLFunctionHandle>)h;
}
- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithBinaryFunctions:
                                            (NSArray<id<MTL4BinaryFunction>>*)additionalBinaryFunctions
                                                                             error:(NSError**)error {
    (void)additionalBinaryFunctions;
    if (error) *error = make_mtl_error(@"MTL4 binary function specialization not supported");
    return nil;
}
- (NSUInteger)maxTotalThreadsPerThreadgroup {
    return (_pipe && _pipe->max_total_threads_per_threadgroup > 0u)
               ? static_cast<NSUInteger>(_pipe->max_total_threads_per_threadgroup)
               : 1024u;
}
- (NSUInteger)threadExecutionWidth {
    return _pipe ? static_cast<NSUInteger>(_pipe->thread_execution_width()) : 64u;
}
- (BOOL)supportIndirectCommandBuffers {
    return (_pipe && _pipe->support_indirect_command_buffers) ? YES : NO;
}
- (NSUInteger)staticThreadgroupMemoryLength {
    return _pipe ? static_cast<NSUInteger>(_pipe->cs.local_mem_bytes) : 0u;
}
- (NSUInteger)allocatedSize {
    return (_pipe && _pipe->cs_bo) ? static_cast<NSUInteger>(_pipe->cs_bo->bytes) : 0u;
}
- (MTLResourceID)gpuResourceID {
    return make_mtl_resource_id(_pipe ? _pipe->gpu_resource_id() : 0ull);
}
- (NSUInteger)imageblockMemoryLengthForDimensions:(MTLSize)dims {
    const NSUInteger bps = _pipe ? static_cast<NSUInteger>(_pipe->cs.imageblock_bytes_per_sample) : 0u;
    return (dims.width * dims.height * bps + 15u) & ~15u;
}
- (MTLShaderValidation)shaderValidation { return _shaderValidation; }
- (id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function {
    if (!function) return nil;
    SnapMTLFunctionHandle* h = [SnapMTLFunctionHandle new];
    h->_ftype = function.functionType;
    h->_fnName = [function.name copy] ?: @"";
    h->_handleId = snap_function_handle_id(h->_fnName.UTF8String ? h->_fnName.UTF8String : "");
    return (id<MTLFunctionHandle>)h;
}
- (id<MTLFunctionHandle>)functionHandleWithName:(NSString*)name {
    if (!name.length) return nil;
    SnapMTLFunctionHandle* h = [SnapMTLFunctionHandle new];
    h->_ftype = MTLFunctionTypeVisible;
    h->_fnName = [name copy];
    h->_handleId = snap_function_handle_id(name.UTF8String ? name.UTF8String : "");
    return (id<MTLFunctionHandle>)h;
}
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:(MTLVisibleFunctionTableDescriptor*)d {
    if (!gDevice || !d) return nil;
    auto vft = gDevice->new_visible_function_table(static_cast<uint32_t>(d.functionCount));
    if (!vft) return nil;
    SnapMTLVisibleFunctionTable* out = [SnapMTLVisibleFunctionTable new];
    out->_vft = std::move(vft);
    return (id<MTLVisibleFunctionTable>)out;
}
- (id<MTLIntersectionFunctionTable>)newIntersectionFunctionTableWithDescriptor:
                                        (MTLIntersectionFunctionTableDescriptor*)d {
    if (!gDevice || !d) return nil;
    auto ift = gDevice->new_intersection_function_table(static_cast<uint32_t>(d.functionCount));
    if (!ift) return nil;
    SnapMTLIntersectionFunctionTable* out = [SnapMTLIntersectionFunctionTable new];
    out->_ift = std::move(ift);
    return (id<MTLIntersectionFunctionTable>)out;
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithAdditionalBinaryFunctions:
                                   (NSArray<id<MTLFunction>>*)functions
                                                                              error:(NSError**)error {
    if (!gDevice || !_origFn) {
        SnapMTLComputePipeline* clone = [SnapMTLComputePipeline new];
        clone->_pipe = _pipe;
        clone->_shaderValidation = _shaderValidation;
        if (error) *error = nil;
        return (id<MTLComputePipelineState>)clone;
    }
    auto linked = _origLinked;
    for (id<MTLFunction> f in functions) {
        if (![(id)f isKindOfClass:[SnapMTLFunction class]] || !((SnapMTLFunction*)f)->_fn) continue;
        auto sf = ((SnapMTLFunction*)f)->_fn;
        std::string key = !sf->specialized_name.empty() ? sf->specialized_name : sf->name;
        linked.emplace_back(std::move(key), std::move(sf));
    }
    const bool support_icb = _pipe ? _pipe->support_indirect_command_buffers : false;
    const uint32_t max_threads = _pipe ? _pipe->max_total_threads_per_threadgroup : 0u;
    std::string err;
    auto np = gDevice->new_compute_pipeline(_origFn, &err, linked, _origArchives, _origDylibs,
                                            /*fail_on_binary_archive_miss=*/false, support_icb,
                                            max_threads);
    if (!np) {
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return nil;
    }
    SnapMTLComputePipeline* out = [SnapMTLComputePipeline new];
    out->_pipe = std::move(np);
    out->_origFn = _origFn;
    out->_origLinked = std::move(linked);
    out->_origArchives = _origArchives;
    out->_origDylibs = _origDylibs;
    out->_shaderValidation = _shaderValidation;
    if (error) *error = nil;
    return (id<MTLComputePipelineState>)out;
}
- (uint64_t)gpuHandle { return [self gpuResourceID]._impl; }
- (NSInteger)textureWriteRoundingMode { return 0; }
- (NSInteger)shaderValidationState { return static_cast<NSInteger>(_shaderValidation); }
- (uint32_t)getComputeKernelTelemetryID { return _pipe ? _pipe->pipe_id : 0u; }
- (id)debugInstrumentationData { return nil; }
- (NSUInteger)globalConstantsBase { return 0u; }
- (NSUInteger)globalConstantsSize { return 0u; }
- (id)functionReflectionWithFunctionDescriptor:(id)d { (void)d; return nil; }
- (id<MTLComputePipelineState>)newComputePipelineStateWithAdditionalBinaryFunctions:(NSArray<id<MTLFunction>>*)fns
                                                                    resourceIndices:(NSUInteger*)indices
                                                                              error:(NSError**)error {
    (void)indices;
    return [self newComputePipelineStateWithAdditionalBinaryFunctions:fns error:error];
}
@end

// ---- Events & Fences ----

@class SnapMTLSharedEvent;

namespace {

struct SharedEventWaiter {
    uint64_t target_value = 0u;
    dispatch_queue_t queue = nil;
    MTLSharedEventNotificationBlock block = nil;
    SnapMTLSharedEvent* strong_event = nil;
};

struct SharedEventDispatcher {
    std::shared_ptr<snapmetal::runtime::SnapSharedEvent> ev;
    std::vector<SharedEventWaiter> waiters; // guarded by ev->mu
    bool thread_running = false;            // guarded by ev->mu
    bool cancelled = false;                 // guarded by ev->mu
};

void run_shared_event_waiter_loop(std::shared_ptr<SharedEventDispatcher> disp) {
    if (!disp || !disp->ev) return;
    std::unique_lock<std::mutex> lock(disp->ev->mu);
    for (;;) {
        std::vector<SharedEventWaiter> ready;
        uint64_t min_pending = UINT64_MAX;
        const uint64_t cur_val = disp->ev->signaled_value;
        auto it = disp->waiters.begin();
        while (it != disp->waiters.end()) {
            if (it->target_value <= cur_val) {
                ready.push_back(std::move(*it));
                it = disp->waiters.erase(it);
            } else {
                if (it->target_value < min_pending) min_pending = it->target_value;
                ++it;
            }
        }
        if (!ready.empty()) {
            lock.unlock();
            for (auto& w : ready) {
                SnapMTLSharedEvent* evObj = w.strong_event;
                MTLSharedEventNotificationBlock blk = w.block;
                dispatch_queue_t q = w.queue;
                dispatch_async(q, ^{
                    blk((id<MTLSharedEvent>)evObj, cur_val);
                });
            }
            ready.clear();
            lock.lock();
            continue;
        }
        if (disp->waiters.empty() || disp->cancelled) {
            disp->thread_running = false;
            break;
        }
        const size_t prev_count = disp->waiters.size();
        disp->ev->cv.wait(lock, [&]() {
            return disp->cancelled || disp->waiters.empty() ||
                   disp->ev->signaled_value >= min_pending ||
                   disp->waiters.size() != prev_count;
        });
    }
}

} // namespace

@interface SnapMTLEvent : SnapMTLObject <MTLEvent> {
@public
    std::shared_ptr<snapmetal::runtime::SnapSharedEvent> _ev;
    BOOL _enableBarrier;
}
@end
@implementation SnapMTLEvent
- (instancetype)init {
    self = [super init];
    if (self) _ev = std::make_shared<snapmetal::runtime::SnapSharedEvent>();
    return self;
}
- (BOOL)supportsRollback { return NO; }
- (BOOL)enableBarrier { return _enableBarrier; }
- (void)setEnableBarrier:(BOOL)v { _enableBarrier = v; }
@end

@interface SnapMTLSharedEvent : SnapMTLEvent <MTLSharedEvent> {
@public
    std::shared_ptr<SharedEventDispatcher> _dispatcher;
    id _iosurfaceEvent; // Optional real XNU IOSurfaceSharedEvent for cross-process eventPort sync
}
- (instancetype)_initWithoutIOSurfaceEvent;
- (instancetype)initWithMachPort:(mach_port_t)port;
- (instancetype)initWithOptions:(NSInteger)options;
- (void)_attachIOSurfaceSharedEvent:(id)ise
                             origin:(snapmetal::runtime::SnapSharedEvent::Origin)origin;
- (void)_attachIOSurfaceSharedEvent:(id)ise;
@end
@implementation SnapMTLSharedEvent
- (instancetype)_initWithoutIOSurfaceEvent {
    return [super init];
}
- (void)_attachIOSurfaceSharedEvent:(id)ise
                             origin:(snapmetal::runtime::SnapSharedEvent::Origin)origin {
    _iosurfaceEvent = ise;
    if (!_ev) return;
    if (ise) {
        SnapIOSurfaceSharedEventSPI* sp = (SnapIOSurfaceSharedEventSPI*)ise;
        const uint64_t initial = sp.signaledValue;
        const mach_port_t ep =
            [ise respondsToSelector:@selector(eventPort)] ? sp.eventPort : MACH_PORT_NULL;
        {
            std::lock_guard<std::mutex> lock(_ev->mu);
            if (initial > _ev->signaled_value) _ev->signaled_value = initial;
            _ev->origin = origin;
            _ev->on_signal = [ise](uint64_t v) {
                SnapIOSurfaceSharedEventSPI* s = (SnapIOSurfaceSharedEventSPI*)ise;
                if (s.signaledValue < v) s.signaledValue = v;
            };
            _ev->external_value = [ise]() -> uint64_t {
                return [(SnapIOSurfaceSharedEventSPI*)ise signaledValue];
            };
            _ev->external_wait = [ise](uint64_t v, uint64_t ms) -> bool {
                return [(SnapIOSurfaceSharedEventSPI*)ise waitUntilSignaledValue:v timeoutMS:ms] ? true : false;
            };
        }
        if (ep != MACH_PORT_NULL) {
            register_shared_event_for_port(ep, _ev);
        }
    } else {
        std::lock_guard<std::mutex> lock(_ev->mu);
        _ev->origin = snapmetal::runtime::SnapSharedEvent::Origin::LocalOnly;
        _ev->on_signal = nullptr;
        _ev->external_value = nullptr;
        _ev->external_wait = nullptr;
    }
}
- (void)_attachIOSurfaceSharedEvent:(id)ise {
    [self _attachIOSurfaceSharedEvent:ise
                               origin:snapmetal::runtime::SnapSharedEvent::Origin::LocalOwned];
}
- (instancetype)init {
    self = [super init];
    if (self) {
        Class iseCls = objc_getClass("IOSurfaceSharedEvent");
        if (iseCls) {
            id ise = [[iseCls alloc] init];
            if (ise) {
                [self _attachIOSurfaceSharedEvent:ise
                                           origin:snapmetal::runtime::SnapSharedEvent::Origin::LocalOwned];
            }
        }
    }
    return self;
}
- (instancetype)initWithOptions:(NSInteger)options {
    self = [super init];
    if (self) {
        Class iseCls = objc_getClass("IOSurfaceSharedEvent");
        if (iseCls) {
            id ise = [iseCls instancesRespondToSelector:@selector(initWithOptions:)]
                         ? [(SnapIOSurfaceSharedEventSPI*)[iseCls alloc] initWithOptions:static_cast<uint64_t>(options)]
                         : [[iseCls alloc] init];
            if (ise) {
                [self _attachIOSurfaceSharedEvent:ise
                                           origin:snapmetal::runtime::SnapSharedEvent::Origin::LocalOwned];
            }
        }
    }
    return self;
}
- (instancetype)initWithMachPort:(mach_port_t)port {
    self = [super init];
    if (self && port != MACH_PORT_NULL) {
        Class iseCls = objc_getClass("IOSurfaceSharedEvent");
        id ise = nil;
        if (iseCls && [iseCls instancesRespondToSelector:@selector(initWithMachPort:)]) {
            ise = [(SnapIOSurfaceSharedEventSPI*)[iseCls alloc] initWithMachPort:port];
        }
        const mach_port_t key_port =
            (ise && [ise respondsToSelector:@selector(eventPort)])
                ? ([(SnapIOSurfaceSharedEventSPI*)ise eventPort] ?: port)
                : port;
        // Coalesce live wrappers referencing the same kernel Mach port so in-process handle
        // round-trips and per-frame QuartzCore port wrappers share SnapSharedEvent state
        // (instant local cv wakeup + shared unbacked-timeout tracking!).
        if (auto existing = lookup_shared_event_by_port(key_port)) {
            _ev = std::move(existing);
            _iosurfaceEvent = ise;
            if (ise && !_ev->has_external_backing()) {
                [self _attachIOSurfaceSharedEvent:ise
                                           origin:snapmetal::runtime::SnapSharedEvent::Origin::ImportedExternal];
            }
        } else if (ise) {
            [self _attachIOSurfaceSharedEvent:ise
                                       origin:snapmetal::runtime::SnapSharedEvent::Origin::ImportedExternal];
            register_shared_event_for_port(key_port, _ev);
        }
    }
    return self;
}
- (void)dealloc {
    if (_dispatcher && _dispatcher->ev) {
        {
            std::lock_guard<std::mutex> lock(_dispatcher->ev->mu);
            _dispatcher->cancelled = true;
            _dispatcher->waiters.clear();
        }
        _dispatcher->ev->cv.notify_all();
    }
}
- (mach_port_t)eventPort {
    if (_iosurfaceEvent && [_iosurfaceEvent respondsToSelector:@selector(eventPort)]) {
        return [(SnapIOSurfaceSharedEventSPI*)_iosurfaceEvent eventPort];
    }
    return MACH_PORT_NULL;
}
- (uint64_t)labelTraceID { return 0ull; }
- (id)IOSurfaceSharedEvent { return _iosurfaceEvent; }
- (BOOL)supportsRollback { return NO; }
- (uint64_t)signaledValue {
    return _ev ? _ev->current_signaled_value() : 0u;
}
- (void)setSignaledValue:(uint64_t)value { _ev->set_signaled_value(value); }
- (BOOL)waitUntilSignaledValue:(uint64_t)value timeoutMS:(uint64_t)ms {
    return _ev->wait_until(value, ms);
}
- (void)notifyListener:(MTLSharedEventListener*)listener
               atValue:(uint64_t)value
                 block:(MTLSharedEventNotificationBlock)block {
    if (!block || !_ev) return;
    MTLSharedEventNotificationBlock copy = [block copy];
    SnapMTLSharedEvent* strongSelf = self;
    dispatch_queue_t target_q =
        listener.dispatchQueue ?: dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    const uint64_t cur_now = _ev->current_signaled_value();
    if (cur_now >= value) {
        dispatch_async(target_q, ^{
            copy((id<MTLSharedEvent>)strongSelf, cur_now);
        });
        return;
    }
    if (_iosurfaceEvent &&
        [_iosurfaceEvent respondsToSelector:@selector(notifyListener:atValue:block:)]) {
        Class iseLisCls = objc_getClass("IOSurfaceSharedEventListener");
        if (iseLisCls &&
            [iseLisCls instancesRespondToSelector:@selector(initWithDispatchQueue:)]) {
            id iseLis = nil;
            if (listener) {
                static std::mutex sIseLisMu;
                static const char kIseLisAssocKey = 0;
                std::lock_guard<std::mutex> lock(sIseLisMu);
                iseLis = objc_getAssociatedObject(listener, &kIseLisAssocKey);
                if (!iseLis) {
                    iseLis = [(SnapIOSurfaceSharedEventListenerSPI*)[iseLisCls alloc]
                        initWithDispatchQueue:target_q];
                    if (iseLis) {
                        objc_setAssociatedObject(listener, &kIseLisAssocKey, iseLis,
                                                 OBJC_ASSOCIATION_RETAIN);
                    }
                }
            } else {
                iseLis = [(SnapIOSurfaceSharedEventListenerSPI*)[iseLisCls alloc]
                    initWithDispatchQueue:target_q];
            }
            if (iseLis) {
                [(SnapIOSurfaceSharedEventSPI*)_iosurfaceEvent
                    notifyListener:iseLis
                           atValue:value
                             block:^(id __unused iseObj, uint64_t signaledVal) {
                                 if (strongSelf->_ev) {
                                     {
                                         std::lock_guard<std::mutex> lock(strongSelf->_ev->mu);
                                         if (signaledVal > strongSelf->_ev->signaled_value) {
                                             strongSelf->_ev->signaled_value = signaledVal;
                                         }
                                         if (signaledVal > strongSelf->_ev->last_local_signaled_value) {
                                             strongSelf->_ev->consecutive_timeouts = 0u;
                                         }
                                     }
                                     strongSelf->_ev->cv.notify_all();
                                 }
                                 copy((id<MTLSharedEvent>)strongSelf, signaledVal);
                                 (void)iseLis;
                             }];
                return;
            }
        }
    }
    bool already_signaled = false;
    uint64_t signaled_val = 0u;
    std::shared_ptr<SharedEventDispatcher> spawn_disp;
    {
        std::lock_guard<std::mutex> lock(_ev->mu);
        if (_ev->signaled_value >= value) {
            already_signaled = true;
            signaled_val = _ev->signaled_value;
        } else {
            if (!_dispatcher || _dispatcher->ev.get() != _ev.get()) {
                _dispatcher = std::make_shared<SharedEventDispatcher>();
                _dispatcher->ev = _ev;
            }
            _dispatcher->cancelled = false;
            _dispatcher->waiters.push_back(SharedEventWaiter{value, target_q, copy, strongSelf});
            if (!_dispatcher->thread_running) {
                _dispatcher->thread_running = true;
                spawn_disp = _dispatcher;
            }
        }
    }
    if (already_signaled) {
        dispatch_async(target_q, ^{
            copy((id<MTLSharedEvent>)strongSelf, signaled_val);
        });
        return;
    }
    if (spawn_disp) {
        std::thread([disp = std::move(spawn_disp)]() mutable {
            run_shared_event_waiter_loop(std::move(disp));
        }).detach();
    } else {
        _ev->cv.notify_all();
    }
}
- (MTLSharedEventHandle*)newSharedEventHandle {
    if (!_ev) return nil;
    // Prefer Apple's native MTLSharedEventHandle when backed by a real IOSurfaceSharedEvent
    // Mach port so NSXPCConnection / NSSecureCoding transfers the port cleanly across every
    // iOS 27 daemon and app process without requiring SnapMTLSharedEventHandle whitelisting.
    if (_iosurfaceEvent && [self eventPort] != MACH_PORT_NULL) {
        Class mtlHandleCls = objc_getClass("MTLSharedEventHandle");
        if (mtlHandleCls &&
            [mtlHandleCls instancesRespondToSelector:@selector(initWithSharedEvent:)]) {
            MTLSharedEventHandle* nativeHandle =
                reinterpret_cast<MTLSharedEventHandle* (*)(id, SEL, id)>(objc_msgSend)(
                    [mtlHandleCls alloc], @selector(initWithSharedEvent:), self);
            if (nativeHandle) {
                return nativeHandle;
            }
        }
    }
    SnapMTLSharedEventHandle* h = [SnapMTLSharedEventHandle new];
    h->_ev = _ev;
    h->_iosurfaceEvent = _iosurfaceEvent;
    h->_eventHandleId = register_shared_event_for_handle(_ev);
    h->_handleLabel = [_label copy];
    h->_initialValue = [self signaledValue];
    return h;
}
@end

namespace {

std::shared_ptr<snapmetal::runtime::SnapSharedEvent> snap_shared_event_from_objc(id event) {
    if (!event) return nullptr;
    if ([event isKindOfClass:[SnapMTLEvent class]]) {
        return ((SnapMTLEvent*)event)->_ev;
    }
    // Foreign IOSurfaceSharedEvent / _MTLSharedEvent fallback: wrap & coalesce by eventPort
    // so cross-process signals/waits are never silently dropped even if a framework passes a
    // raw IOSurfaceSharedEvent directly to encodeSignalEvent:/encodeWaitForEvent:.
    if ([event respondsToSelector:@selector(eventPort)]) {
        const mach_port_t mp = reinterpret_cast<mach_port_t (*)(id, SEL)>(objc_msgSend)(
            event, @selector(eventPort));
        if (mp != MACH_PORT_NULL) {
            if (auto existing = lookup_shared_event_by_port(mp)) {
                return existing;
            }
            SnapMTLSharedEvent* wrapped = [[SnapMTLSharedEvent alloc] initWithMachPort:mp];
            if (wrapped && wrapped->_ev) return wrapped->_ev;
        }
    }
    if ([event respondsToSelector:@selector(signaledValue)] &&
        [event respondsToSelector:@selector(setSignaledValue:)]) {
        auto ev = std::make_shared<snapmetal::runtime::SnapSharedEvent>();
        ev->origin = snapmetal::runtime::SnapSharedEvent::Origin::ImportedExternal;
        ev->signaled_value =
            reinterpret_cast<uint64_t (*)(id, SEL)>(objc_msgSend)(event, @selector(signaledValue));
        ev->on_signal = [event](uint64_t v) {
            const uint64_t cur = reinterpret_cast<uint64_t (*)(id, SEL)>(objc_msgSend)(
                event, @selector(signaledValue));
            if (cur < v) {
                reinterpret_cast<void (*)(id, SEL, uint64_t)>(objc_msgSend)(
                    event, @selector(setSignaledValue:), v);
            }
        };
        ev->external_value = [event]() -> uint64_t {
            return reinterpret_cast<uint64_t (*)(id, SEL)>(objc_msgSend)(
                event, @selector(signaledValue));
        };
        if ([event respondsToSelector:@selector(waitUntilSignaledValue:timeoutMS:)]) {
            ev->external_wait = [event](uint64_t v, uint64_t ms) -> bool {
                return reinterpret_cast<BOOL (*)(id, SEL, uint64_t, uint64_t)>(objc_msgSend)(
                           event, @selector(waitUntilSignaledValue:timeoutMS:), v, ms)
                           ? true
                           : false;
            };
        }
        return ev;
    }
    return nullptr;
}

} // namespace

@interface SnapMTLFence : SnapMTLObject <MTLFence> {
@public
    std::shared_ptr<snapmetal::runtime::SnapFence> _fence;
}
@end
@implementation SnapMTLFence
@end

// ---- Indirect Command Buffers (Render + Compute) ----

@interface SnapMTLIndirectCommandBuffer : SnapMTLObject <MTLIndirectCommandBuffer> {
@public
    std::shared_ptr<snapmetal::runtime::SnapIndirectCommandBuffer> _icb;
    MTLResourceOptions _opts;
}
@end

@interface SnapMTLIndirectRenderCommand : NSObject <MTLIndirectRenderCommand> {
@public
    SnapMTLIndirectCommandBuffer* _icb;
    uint32_t _index;
}
@end

@interface SnapMTLIndirectComputeCommand : NSObject <MTLIndirectComputeCommand> {
@public
    SnapMTLIndirectCommandBuffer* _icb;
    uint32_t _index;
}
@end

@implementation SnapMTLIndirectRenderCommand
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipelineState {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    if (snap_is_cls((id)pipelineState, gClsSnapRenderPipeline)) {
        SnapMTLRenderPipeline* rp = (SnapMTLRenderPipeline*)pipelineState;
        cmd.has_pipeline = true;
        cmd.pipeline_id = rp->_pipe ? rp->_pipe->pipe_id
                        : (rp->_meshPipe ? rp->_meshPipe->pipe_id : 0ull);
    } else {
        cmd.has_pipeline = false;
        cmd.pipeline_id = 0ull;
    }
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self setVertexBuffer:buffer offset:offset attributeStride:MTLAttributeStrideStatic atIndex:index];
}
- (void)setVertexBuffer:(id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index {
    if (!_icb || !_icb->_icb || index >= snapmetal::apple8::kIcbMaxBufferBindings) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    auto sb = snap_is_cls((id)buffer, gClsSnapBuffer) ? ((SnapMTLBuffer*)buffer)->_buf : nullptr;
    auto& b = cmd.vertex_buffers[index];
    b.gpu_va = sb ? sb->gpu_address() : 0ull;
    b.offset = static_cast<uint64_t>(offset);
    b.stride = (stride == MTLAttributeStrideStatic) ? 0u : static_cast<uint32_t>(stride);
    b.bound = (sb != nullptr);
    cmd.vertex_buffer_sizes[index] = (sb && offset <= sb->length) ? (sb->length - offset) : 0ull;
    cmd.vertex_buf_pins[index] = (sb && sb->bo) ? std::static_pointer_cast<void>(sb->bo) : nullptr;
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)setFragmentBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (!_icb || !_icb->_icb || index >= snapmetal::apple8::kIcbMaxBufferBindings) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    auto sb = snap_is_cls((id)buffer, gClsSnapBuffer) ? ((SnapMTLBuffer*)buffer)->_buf : nullptr;
    auto& b = cmd.fragment_buffers[index];
    b.gpu_va = sb ? sb->gpu_address() : 0ull;
    b.offset = static_cast<uint64_t>(offset);
    b.bound = (sb != nullptr);
    cmd.fragment_buffer_sizes[index] = (sb && offset <= sb->length) ? (sb->length - offset) : 0ull;
    cmd.fragment_buf_pins[index] = (sb && sb->bo) ? std::static_pointer_cast<void>(sb->bo) : nullptr;
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)drawPrimitives:(MTLPrimitiveType)primitiveType
           vertexStart:(NSUInteger)vertexStart
           vertexCount:(NSUInteger)vertexCount
         instanceCount:(NSUInteger)instanceCount
          baseInstance:(NSUInteger)baseInstance {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    cmd.cmd_kind = snapmetal::apple8::kIcbCmdDraw;
    cmd.primitive_type = static_cast<uint32_t>(primitiveType);
    cmd.vertex_start = static_cast<uint32_t>(vertexStart);
    cmd.vertex_count = static_cast<uint32_t>(vertexCount);
    cmd.instance_count = static_cast<uint32_t>(instanceCount);
    cmd.base_instance = static_cast<uint32_t>(baseInstance);
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)primitiveType
                   indexCount:(NSUInteger)indexCount
                    indexType:(MTLIndexType)indexType
                  indexBuffer:(id<MTLBuffer>)indexBuffer
            indexBufferOffset:(NSUInteger)indexBufferOffset
                instanceCount:(NSUInteger)instanceCount
                   baseVertex:(NSInteger)baseVertex
                 baseInstance:(NSUInteger)baseInstance {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    auto ib = snap_is_cls((id)indexBuffer, gClsSnapBuffer) ? ((SnapMTLBuffer*)indexBuffer)->_buf : nullptr;
    cmd.cmd_kind = snapmetal::apple8::kIcbCmdDrawIndexed;
    cmd.primitive_type = static_cast<uint32_t>(primitiveType);
    cmd.vertex_count = static_cast<uint32_t>(indexCount);
    cmd.index_type = (indexType == MTLIndexTypeUInt32) ? 1u : 0u;
    cmd.index_buffer_va = ib ? ib->gpu_address() : 0ull;
    cmd.index_buffer_offset = static_cast<uint64_t>(indexBufferOffset);
    cmd.instance_count = static_cast<uint32_t>(instanceCount);
    cmd.base_vertex = static_cast<int32_t>(baseVertex);
    cmd.base_instance = static_cast<uint32_t>(baseInstance);
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
         patchStart:(NSUInteger)patchStart
         patchCount:(NSUInteger)patchCount
   patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
      instanceCount:(NSUInteger)instanceCount
       baseInstance:(NSUInteger)baseInstance
tessellationFactorBuffer:(id<MTLBuffer>)buffer
tessellationFactorBufferOffset:(NSUInteger)offset
tessellationFactorBufferInstanceStride:(NSUInteger)instanceStride {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    auto pib = snap_is_cls((id)patchIndexBuffer, gClsSnapBuffer) ? ((SnapMTLBuffer*)patchIndexBuffer)->_buf : nullptr;
    auto tfb = snap_is_cls((id)buffer, gClsSnapBuffer) ? ((SnapMTLBuffer*)buffer)->_buf : nullptr;
    cmd.cmd_kind = snapmetal::apple8::kIcbCmdDrawPatches;
    cmd.patch_control_point_count = static_cast<uint32_t>(numberOfPatchControlPoints);
    cmd.vertex_start = static_cast<uint32_t>(patchStart);
    cmd.vertex_count = static_cast<uint32_t>(patchCount);
    cmd.patch_index_buffer_va = pib ? pib->gpu_address() : 0ull;
    cmd.patch_index_buffer_offset = static_cast<uint64_t>(patchIndexBufferOffset);
    cmd.instance_count = static_cast<uint32_t>(instanceCount);
    cmd.base_instance = static_cast<uint32_t>(baseInstance);
    cmd.tess_factor_buffer_va = tfb ? tfb->gpu_address() : 0ull;
    cmd.tess_factor_offset = static_cast<uint32_t>(offset);
    cmd.tess_factor_stride = static_cast<uint32_t>(instanceStride);
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
                patchStart:(NSUInteger)patchStart
                patchCount:(NSUInteger)patchCount
          patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
    patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
   controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
             instanceCount:(NSUInteger)instanceCount
              baseInstance:(NSUInteger)baseInstance
  tessellationFactorBuffer:(id<MTLBuffer>)buffer
tessellationFactorBufferOffset:(NSUInteger)offset
tessellationFactorBufferInstanceStride:(NSUInteger)instanceStride {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    auto pib = snap_is_cls((id)patchIndexBuffer, gClsSnapBuffer) ? ((SnapMTLBuffer*)patchIndexBuffer)->_buf : nullptr;
    auto cib = snap_is_cls((id)controlPointIndexBuffer, gClsSnapBuffer) ? ((SnapMTLBuffer*)controlPointIndexBuffer)->_buf : nullptr;
    auto tfb = snap_is_cls((id)buffer, gClsSnapBuffer) ? ((SnapMTLBuffer*)buffer)->_buf : nullptr;
    cmd.cmd_kind = snapmetal::apple8::kIcbCmdDrawIndexedPatches;
    cmd.patch_control_point_count = static_cast<uint32_t>(numberOfPatchControlPoints);
    cmd.vertex_start = static_cast<uint32_t>(patchStart);
    cmd.vertex_count = static_cast<uint32_t>(patchCount);
    cmd.patch_index_buffer_va = pib ? pib->gpu_address() : 0ull;
    cmd.patch_index_buffer_offset = static_cast<uint64_t>(patchIndexBufferOffset);
    cmd.control_point_index_buffer_va = cib ? cib->gpu_address() : 0ull;
    cmd.control_point_index_buffer_offset = static_cast<uint64_t>(controlPointIndexBufferOffset);
    cmd.instance_count = static_cast<uint32_t>(instanceCount);
    cmd.base_instance = static_cast<uint32_t>(baseInstance);
    cmd.tess_factor_buffer_va = tfb ? tfb->gpu_address() : 0ull;
    cmd.tess_factor_offset = static_cast<uint32_t>(offset);
    cmd.tess_factor_stride = static_cast<uint32_t>(instanceStride);
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!_icb || !_icb->_icb || index >= snapmetal::apple8::kIcbMaxBufferBindings) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    cmd.object_tg_mem_lengths[index] = static_cast<uint32_t>(length);
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)setObjectBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (!_icb || !_icb->_icb || index >= snapmetal::apple8::kIcbMaxBufferBindings) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    auto sb = snap_is_cls((id)buffer, gClsSnapBuffer) ? ((SnapMTLBuffer*)buffer)->_buf : nullptr;
    auto& b = cmd.object_buffers[index];
    b.gpu_va = sb ? sb->gpu_address() : 0ull;
    b.offset = static_cast<uint64_t>(offset);
    b.bound = (sb != nullptr);
    cmd.object_buffer_sizes[index] = (sb && offset <= sb->length) ? (sb->length - offset) : 0ull;
    cmd.object_buf_pins[index] = (sb && sb->bo) ? std::static_pointer_cast<void>(sb->bo) : nullptr;
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)setMeshBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (!_icb || !_icb->_icb || index >= snapmetal::apple8::kIcbMaxBufferBindings) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    auto sb = snap_is_cls((id)buffer, gClsSnapBuffer) ? ((SnapMTLBuffer*)buffer)->_buf : nullptr;
    auto& b = cmd.mesh_buffers[index];
    b.gpu_va = sb ? sb->gpu_address() : 0ull;
    b.offset = static_cast<uint64_t>(offset);
    b.bound = (sb != nullptr);
    cmd.mesh_buffer_sizes[index] = (sb && offset <= sb->length) ? (sb->length - offset) : 0ull;
    cmd.mesh_buf_pins[index] = (sb && sb->bo) ? std::static_pointer_cast<void>(sb->bo) : nullptr;
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)drawMeshThreadgroups:(MTLSize)threadgroupsPerGrid
 threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
   threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    cmd.cmd_kind = snapmetal::apple8::kIcbCmdDrawMeshThreadgroups;
    cmd.mesh_grid_x = static_cast<uint32_t>(threadgroupsPerGrid.width);
    cmd.mesh_grid_y = static_cast<uint32_t>(threadgroupsPerGrid.height);
    cmd.mesh_grid_z = static_cast<uint32_t>(threadgroupsPerGrid.depth);
    cmd.object_tg_x = static_cast<uint32_t>(threadsPerObjectThreadgroup.width);
    cmd.object_tg_y = static_cast<uint32_t>(threadsPerObjectThreadgroup.height);
    cmd.object_tg_z = static_cast<uint32_t>(threadsPerObjectThreadgroup.depth);
    cmd.mesh_tg_x = static_cast<uint32_t>(threadsPerMeshThreadgroup.width);
    cmd.mesh_tg_y = static_cast<uint32_t>(threadsPerMeshThreadgroup.height);
    cmd.mesh_tg_z = static_cast<uint32_t>(threadsPerMeshThreadgroup.depth);
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)drawMeshThreads:(MTLSize)threadsPerGrid
threadsPerObjectThreadgroup:(MTLSize)threadsPerObjectThreadgroup
  threadsPerMeshThreadgroup:(MTLSize)threadsPerMeshThreadgroup {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    cmd.cmd_kind = snapmetal::apple8::kIcbCmdDrawMeshThreads;
    cmd.mesh_grid_x = static_cast<uint32_t>(threadsPerGrid.width);
    cmd.mesh_grid_y = static_cast<uint32_t>(threadsPerGrid.height);
    cmd.mesh_grid_z = static_cast<uint32_t>(threadsPerGrid.depth);
    cmd.object_tg_x = static_cast<uint32_t>(threadsPerObjectThreadgroup.width);
    cmd.object_tg_y = static_cast<uint32_t>(threadsPerObjectThreadgroup.height);
    cmd.object_tg_z = static_cast<uint32_t>(threadsPerObjectThreadgroup.depth);
    cmd.mesh_tg_x = static_cast<uint32_t>(threadsPerMeshThreadgroup.width);
    cmd.mesh_tg_y = static_cast<uint32_t>(threadsPerMeshThreadgroup.height);
    cmd.mesh_tg_z = static_cast<uint32_t>(threadsPerMeshThreadgroup.depth);
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)setBarrier {}
- (void)clearBarrier {}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState { (void)depthStencilState; }
- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    (void)depthBias; (void)slopeScale; (void)clamp;
}
- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode { (void)depthClipMode; }
- (void)setCullMode:(MTLCullMode)cullMode { (void)cullMode; }
- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding { (void)frontFacingWinding; }
- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode { (void)fillMode; }
- (void)reset {
    if (_icb && _icb->_icb) _icb->_icb->reset_range(_index, 1u);
}
@end

@implementation SnapMTLIndirectComputeCommand
- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipelineState {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectComputeCmd cmd{};
    (void)_icb->_icb->get_compute_command(_index, &cmd);
    if (snap_is_cls((id)pipelineState, gClsSnapComputePipeline)) {
        auto cp = ((SnapMTLComputePipeline*)pipelineState)->_pipe;
        cmd.has_pipeline = (cp != nullptr);
        cmd.pipeline_id = cp ? cp->pipe_id : 0ull;
    } else {
        cmd.has_pipeline = false;
        cmd.pipeline_id = 0ull;
    }
    (void)_icb->_icb->set_compute_command(_index, cmd);
}
- (void)setKernelBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    [self setKernelBuffer:buffer offset:offset attributeStride:MTLAttributeStrideStatic atIndex:index];
}
- (void)setKernelBuffer:(id<MTLBuffer>)buffer
                 offset:(NSUInteger)offset
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)index {
    if (!_icb || !_icb->_icb || index >= snapmetal::apple8::kIcbMaxBufferBindings) return;
    snapmetal::apple8::IndirectComputeCmd cmd{};
    (void)_icb->_icb->get_compute_command(_index, &cmd);
    auto sb = snap_is_cls((id)buffer, gClsSnapBuffer) ? ((SnapMTLBuffer*)buffer)->_buf : nullptr;
    auto& b = cmd.kernel_buffers[index];
    b.gpu_va = sb ? sb->gpu_address() : 0ull;
    b.offset = static_cast<uint64_t>(offset);
    b.stride = (stride == MTLAttributeStrideStatic) ? 0u : static_cast<uint32_t>(stride);
    b.bound = (sb != nullptr);
    cmd.kernel_buffer_sizes[index] = (sb && offset <= sb->length) ? (sb->length - offset) : 0ull;
    cmd.kernel_buf_pins[index] = (sb && sb->bo) ? std::static_pointer_cast<void>(sb->bo) : nullptr;
    (void)_icb->_icb->set_compute_command(_index, cmd);
}
- (void)concurrentDispatchThreadgroups:(MTLSize)threadgroupsPerGrid
                 threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectComputeCmd cmd{};
    (void)_icb->_icb->get_compute_command(_index, &cmd);
    cmd.cmd_kind = snapmetal::apple8::kIcbCmdConcurrentDispatch;
    cmd.grid_x = static_cast<uint32_t>(threadgroupsPerGrid.width);
    cmd.grid_y = static_cast<uint32_t>(threadgroupsPerGrid.height);
    cmd.grid_z = static_cast<uint32_t>(threadgroupsPerGrid.depth);
    cmd.tg_x = static_cast<uint32_t>(threadsPerThreadgroup.width);
    cmd.tg_y = static_cast<uint32_t>(threadsPerThreadgroup.height);
    cmd.tg_z = static_cast<uint32_t>(threadsPerThreadgroup.depth);
    (void)_icb->_icb->set_compute_command(_index, cmd);
}
- (void)concurrentDispatchThreads:(MTLSize)threadsPerGrid
            threadsPerThreadgroup:(MTLSize)threadsPerThreadgroup {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectComputeCmd cmd{};
    (void)_icb->_icb->get_compute_command(_index, &cmd);
    cmd.cmd_kind = snapmetal::apple8::kIcbCmdConcurrentDispatchThreads;
    cmd.grid_x = static_cast<uint32_t>(threadsPerGrid.width);
    cmd.grid_y = static_cast<uint32_t>(threadsPerGrid.height);
    cmd.grid_z = static_cast<uint32_t>(threadsPerGrid.depth);
    cmd.tg_x = static_cast<uint32_t>(threadsPerThreadgroup.width);
    cmd.tg_y = static_cast<uint32_t>(threadsPerThreadgroup.height);
    cmd.tg_z = static_cast<uint32_t>(threadsPerThreadgroup.depth);
    (void)_icb->_icb->set_compute_command(_index, cmd);
}
- (void)setBarrier {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectComputeCmd cmd{};
    (void)_icb->_icb->get_compute_command(_index, &cmd);
    cmd.barrier = true;
    (void)_icb->_icb->set_compute_command(_index, cmd);
}
- (void)clearBarrier {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectComputeCmd cmd{};
    (void)_icb->_icb->get_compute_command(_index, &cmd);
    cmd.barrier = false;
    (void)_icb->_icb->set_compute_command(_index, cmd);
}
- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height {
    (void)width; (void)height;
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (!_icb || !_icb->_icb || index >= snapmetal::apple8::kIcbMaxBufferBindings) return;
    snapmetal::apple8::IndirectComputeCmd cmd{};
    (void)_icb->_icb->get_compute_command(_index, &cmd);
    cmd.threadgroup_mem_lengths[index] = static_cast<uint32_t>(length);
    (void)_icb->_icb->set_compute_command(_index, cmd);
}
- (void)setStageInRegion:(MTLRegion)region {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectComputeCmd cmd{};
    (void)_icb->_icb->get_compute_command(_index, &cmd);
    cmd.has_stage_in_region = true;
    cmd.stage_in_region.origin = {static_cast<uint32_t>(region.origin.x),
                                  static_cast<uint32_t>(region.origin.y),
                                  static_cast<uint32_t>(region.origin.z)};
    cmd.stage_in_region.size = {static_cast<uint32_t>(region.size.width),
                                static_cast<uint32_t>(region.size.height),
                                static_cast<uint32_t>(region.size.depth)};
    (void)_icb->_icb->set_compute_command(_index, cmd);
}
- (void)reset {
    if (_icb && _icb->_icb) _icb->_icb->reset_range(_index, 1u);
}
@end

@implementation SnapMTLIndirectCommandBuffer
- (NSUInteger)size { return _icb ? static_cast<NSUInteger>(_icb->size()) : 0u; }
- (NSUInteger)allocatedSize {
    return (_icb && _icb->bo) ? static_cast<NSUInteger>(_icb->bo->bytes) : 0u;
}
- (MTLResourceOptions)resourceOptions { return _opts; }
- (MTLStorageMode)storageMode {
    return (MTLStorageMode)((_opts & MTLResourceStorageModeMask) >> MTLResourceStorageModeShift);
}
- (MTLResourceID)gpuResourceID {
    return make_mtl_resource_id(_icb ? _icb->gpu_resource_id() : 0ull);
}
- (void)resetWithRange:(NSRange)range {
    if (_icb) _icb->reset_range(static_cast<uint32_t>(range.location), static_cast<uint32_t>(range.length));
}
- (id<MTLIndirectRenderCommand>)indirectRenderCommandAtIndex:(NSUInteger)commandIndex {
    SnapMTLIndirectRenderCommand* cmd = [SnapMTLIndirectRenderCommand new];
    cmd->_icb = self;
    cmd->_index = static_cast<uint32_t>(commandIndex);
    return cmd;
}
- (id<MTLIndirectComputeCommand>)indirectComputeCommandAtIndex:(NSUInteger)commandIndex {
    SnapMTLIndirectComputeCommand* cmd = [SnapMTLIndirectComputeCommand new];
    cmd->_icb = self;
    cmd->_index = static_cast<uint32_t>(commandIndex);
    return cmd;
}
- (uint64_t)gpuHandle { return [self gpuResourceID]._impl; }
- (uint64_t)uniqueIdentifier { return [self gpuResourceID]._impl; }
- (void)getHeader:(void**)header headerSize:(NSUInteger*)headerSize {
    if (header) *header = (_icb && _icb->bo) ? _icb->bo->cpu_ptr : nullptr;
    if (headerSize) *headerSize = (_icb && _icb->bo) ? static_cast<NSUInteger>(_icb->bo->bytes) : 0u;
}
@end

// ---- Argument Encoder (Tier 2 Bindless) ----

@implementation SnapMTLArgumentEncoder
+ (instancetype)newGenericEncoder {
    if (!gDevice) return nil;
    auto enc = gDevice->new_argument_encoder(snap_default_generic_arg_fields(64u));
    if (!enc) return nil;
    SnapMTLArgumentEncoder* out = [SnapMTLArgumentEncoder new];
    out->_enc = std::move(enc);
    return out;
}
- (NSUInteger)encodedLength { return _enc ? static_cast<NSUInteger>(_enc->encoded_length()) : 0u; }
- (NSUInteger)alignment { return _enc ? static_cast<NSUInteger>(_enc->alignment()) : 8u; }
- (void)setArgumentBuffer:(id<MTLBuffer>)argumentBuffer offset:(NSUInteger)offset {
    if (!_enc) return;
    auto sb = snap_is_cls((id)argumentBuffer, gClsSnapBuffer) ? ((SnapMTLBuffer*)argumentBuffer)->_buf : nullptr;
    _enc->set_argument_buffer(sb, static_cast<uint64_t>(offset));
}
- (void)setArgumentBuffer:(id<MTLBuffer>)argumentBuffer
              startOffset:(NSUInteger)startOffset
             arrayElement:(NSUInteger)arrayElement {
    if (!_enc) return;
    const uint64_t stride = _enc->encoded_length();
    [self setArgumentBuffer:argumentBuffer
                     offset:static_cast<NSUInteger>(startOffset + arrayElement * stride)];
}
- (void)setBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset atIndex:(NSUInteger)index {
    if (!_enc) return;
    auto sb = snap_is_cls((id)buffer, gClsSnapBuffer) ? ((SnapMTLBuffer*)buffer)->_buf : nullptr;
    (void)_enc->encode_buffer(static_cast<uint32_t>(index), sb, static_cast<uint64_t>(offset));
}
- (void)setBuffers:(const id<MTLBuffer> __nullable[])buffers
           offsets:(const NSUInteger[])offsets
         withRange:(NSRange)range {
    if (!_enc || !buffers) return;
    for (NSUInteger k = 0; k < range.length; ++k) {
        [self setBuffer:buffers[k] offset:(offsets ? offsets[k] : 0u) atIndex:(range.location + k)];
    }
}
- (void)setTexture:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    if (!_enc) return;
    auto st = snap_is_cls((id)texture, gClsSnapTexture) ? ((SnapMTLTexture*)texture)->_tex : nullptr;
    (void)_enc->encode_texture(static_cast<uint32_t>(index), st);
}
- (void)setTextures:(const id<MTLTexture> __nullable[])textures withRange:(NSRange)range {
    if (!_enc || !textures) return;
    for (NSUInteger k = 0; k < range.length; ++k) {
        [self setTexture:textures[k] atIndex:(range.location + k)];
    }
}
- (void)setSamplerState:(id<MTLSamplerState>)sampler atIndex:(NSUInteger)index {
    if (!_enc) return;
    auto ss = snap_is_cls((id)sampler, gClsSnapSampler) ? ((SnapMTLSampler*)sampler)->_samp : nullptr;
    (void)_enc->encode_sampler(static_cast<uint32_t>(index), ss);
}
- (void)setSamplerStates:(const id<MTLSamplerState> __nullable[])samplers withRange:(NSRange)range {
    if (!_enc || !samplers) return;
    for (NSUInteger k = 0; k < range.length; ++k) {
        [self setSamplerState:samplers[k] atIndex:(range.location + k)];
    }
}
- (void*)constantDataAtIndex:(NSUInteger)index {
    return _enc ? _enc->constant_data_ptr(static_cast<uint32_t>(index)) : nullptr;
}
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)pipeline atIndex:(NSUInteger)index {
    if (!_enc) return;
    if (snap_is_cls((id)pipeline, gClsSnapRenderPipeline)) {
        SnapMTLRenderPipeline* rp = (SnapMTLRenderPipeline*)pipeline;
        if (rp->_pipe) {
            (void)_enc->encode_render_pipeline(static_cast<uint32_t>(index), rp->_pipe);
        } else if (rp->_meshPipe) {
            (void)_enc->encode_resource_id(static_cast<uint32_t>(index), rp->_meshPipe->gpu_resource_id());
        } else {
            (void)_enc->encode_resource_id(static_cast<uint32_t>(index), 0ull);
        }
    } else if (snap_is_cls((id)pipeline, gClsSnapTilePipeline)) {
        auto tp = ((SnapMTLTilePipeline*)pipeline)->_pipe;
        (void)_enc->encode_resource_id(static_cast<uint32_t>(index), tp ? tp->pipe_id : 0ull);
    } else {
        (void)_enc->encode_resource_id(static_cast<uint32_t>(index), 0ull);
    }
}
- (void)setRenderPipelineStates:(const id<MTLRenderPipelineState> __nullable[])pipelines
                      withRange:(NSRange)range {
    if (!_enc || !pipelines) return;
    for (NSUInteger k = 0; k < range.length; ++k) {
        [self setRenderPipelineState:pipelines[k] atIndex:(range.location + k)];
    }
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)pipeline atIndex:(NSUInteger)index {
    if (!_enc) return;
    auto cp = snap_is_cls((id)pipeline, gClsSnapComputePipeline)
                  ? ((SnapMTLComputePipeline*)pipeline)->_pipe
                  : nullptr;
    (void)_enc->encode_compute_pipeline(static_cast<uint32_t>(index), cp);
}
- (void)setComputePipelineStates:(const id<MTLComputePipelineState> __nullable[])pipelines
                       withRange:(NSRange)range {
    if (!_enc || !pipelines) return;
    for (NSUInteger k = 0; k < range.length; ++k) {
        [self setComputePipelineState:pipelines[k] atIndex:(range.location + k)];
    }
}
- (void)setIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)icb atIndex:(NSUInteger)index {
    if (!_enc) return;
    auto sicb = snap_is_cls((id)icb, gClsSnapIndirectCommandBuffer)
                    ? ((SnapMTLIndirectCommandBuffer*)icb)->_icb
                    : nullptr;
    (void)_enc->encode_icb(static_cast<uint32_t>(index), sicb);
}
- (void)setIndirectCommandBuffers:(const id<MTLIndirectCommandBuffer> __nullable[])buffers
                        withRange:(NSRange)range {
    if (!_enc || !buffers) return;
    for (NSUInteger k = 0; k < range.length; ++k) {
        [self setIndirectCommandBuffer:buffers[k] atIndex:(range.location + k)];
    }
}
- (void)setAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure
                         atIndex:(NSUInteger)index {
    if (!_enc) return;
    auto sas = snap_is_cls((id)accelerationStructure, gClsSnapAccelerationStructure)
                   ? ((SnapMTLAccelerationStructure*)accelerationStructure)->_as
                   : nullptr;
    (void)_enc->encode_acceleration_structure(static_cast<uint32_t>(index), sas);
}
- (void)setVisibleFunctionTable:(id<MTLVisibleFunctionTable>)visibleFunctionTable
                        atIndex:(NSUInteger)index {
    if (!_enc) return;
    auto svft = snap_is_cls((id)visibleFunctionTable, gClsSnapVisibleFunctionTable)
                    ? ((SnapMTLVisibleFunctionTable*)visibleFunctionTable)->_vft
                    : nullptr;
    (void)_enc->encode_visible_function_table(static_cast<uint32_t>(index), svft);
}
- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __nullable[])visibleFunctionTables
                       withRange:(NSRange)range {
    if (!_enc || !visibleFunctionTables) return;
    for (NSUInteger k = 0; k < range.length; ++k) {
        [self setVisibleFunctionTable:visibleFunctionTables[k] atIndex:(range.location + k)];
    }
}
- (void)setIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)intersectionFunctionTable
                             atIndex:(NSUInteger)index {
    if (!_enc) return;
    auto sift = snap_is_cls((id)intersectionFunctionTable, gClsSnapIntersectionFunctionTable)
                    ? ((SnapMTLIntersectionFunctionTable*)intersectionFunctionTable)->_ift
                    : nullptr;
    (void)_enc->encode_intersection_function_table(static_cast<uint32_t>(index), sift);
}
- (void)setIntersectionFunctionTables:
            (const id<MTLIntersectionFunctionTable> __nullable[])intersectionFunctionTables
                            withRange:(NSRange)range {
    if (!_enc || !intersectionFunctionTables) return;
    for (NSUInteger k = 0; k < range.length; ++k) {
        [self setIntersectionFunctionTable:intersectionFunctionTables[k] atIndex:(range.location + k)];
    }
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState atIndex:(NSUInteger)index {
    if (!_enc) return;
    const uint64_t tid = snap_is_cls((id)depthStencilState, gClsSnapDepthStencil)
                             ? ((SnapMTLDepthStencil*)depthStencilState)->_traceId
                             : 0ull;
    (void)_enc->encode_resource_id(static_cast<uint32_t>(index), tid);
}
- (void)setDepthStencilStates:(const id<MTLDepthStencilState> __nullable[])depthStencilStates
                    withRange:(NSRange)range {
    if (!_enc || !depthStencilStates) return;
    for (NSUInteger k = 0; k < range.length; ++k) {
        [self setDepthStencilState:depthStencilStates[k] atIndex:(range.location + k)];
    }
}
- (id<MTLArgumentEncoder>)newArgumentEncoderForBufferAtIndex:(NSUInteger)index {
    if (!gDevice) return nil;
    if (_nestedStructs) {
        MTLStructType* st = _nestedStructs[@(index)];
        if (st) {
            std::vector<snapmetal::apple8::ArgumentFieldDesc> fields;
            build_arg_field_descs_from_struct(st, fields);
            if (!fields.empty()) {
                auto enc = gDevice->new_argument_encoder(fields);
                if (enc) {
                    SnapMTLArgumentEncoder* out = [SnapMTLArgumentEncoder new];
                    out->_enc = std::move(enc);
                    return out;
                }
            }
        }
    }
    return [SnapMTLArgumentEncoder newGenericEncoder];
}
@end

// ---- Binary Archive, Dynamic Library & Pipeline Library ----

@interface SnapMTLBinaryArchive : SnapMTLObject <MTLBinaryArchive> {
@public
    std::shared_ptr<snapmetal::runtime::SnapBinaryArchive> _ba;
}
@end

@interface SnapMTLDynamicLibrary : SnapMTLObject <MTLDynamicLibrary> {
@public
    std::shared_ptr<snapmetal::runtime::SnapDynamicLibrary> _dl;
}
@end

@interface SnapMTLPipelineLibrary : SnapMTLObject {
@public
    std::shared_ptr<snapmetal::runtime::SnapPipelineLibrary> _pl;
}
@end

namespace {

void extract_linked_functions(
    MTLLinkedFunctions* lf,
    std::vector<std::pair<std::string, std::shared_ptr<snapmetal::runtime::SnapFunction>>>& out) {
    if (!lf) return;
    auto add_fn = [&](const std::string& ref, id fnObj) {
        if (!fnObj || ![fnObj isKindOfClass:[SnapMTLFunction class]]) return;
        auto sf = ((SnapMTLFunction*)fnObj)->_fn;
        if (!sf) return;
        std::string key = ref;
        if (key.empty()) key = !sf->specialized_name.empty() ? sf->specialized_name : sf->name;
        for (const auto& existing : out) {
            if (existing.first == key && existing.second.get() == sf.get()) return;
        }
        out.emplace_back(std::move(key), sf);
    };
    if (lf.groups) {
        for (NSString* groupKey in lf.groups) {
            NSArray<id<MTLFunction>>* arr = lf.groups[groupKey];
            const std::string gname = groupKey.UTF8String ? groupKey.UTF8String : "";
            for (id<MTLFunction> f in arr) {
                add_fn(gname, f);
                if ([(id)f isKindOfClass:[SnapMTLFunction class]] && ((SnapMTLFunction*)f)->_fn) {
                    const auto& sf = ((SnapMTLFunction*)f)->_fn;
                    if (!sf->specialized_name.empty() && sf->specialized_name != gname) {
                        add_fn(sf->specialized_name, f);
                    }
                }
            }
        }
    }
    if (lf.privateFunctions) {
        for (id<MTLFunction> f in lf.privateFunctions) add_fn("", f);
    }
    if (lf.functions) {
        for (id<MTLFunction> f in lf.functions) add_fn("", f);
    }
}

void extract_binary_archives(
    NSArray<id<MTLBinaryArchive>>* arr,
    std::vector<std::shared_ptr<snapmetal::runtime::SnapBinaryArchive>>& out) {
    if (!arr) return;
    for (id<MTLBinaryArchive> ba in arr) {
        if ([(id)ba isKindOfClass:[SnapMTLBinaryArchive class]] && ((SnapMTLBinaryArchive*)ba)->_ba) {
            out.push_back(((SnapMTLBinaryArchive*)ba)->_ba);
        }
    }
}

void extract_dynamic_libraries(
    NSArray<id<MTLDynamicLibrary>>* arr,
    std::vector<std::shared_ptr<snapmetal::runtime::SnapDynamicLibrary>>& out) {
    if (!arr) return;
    for (id<MTLDynamicLibrary> dl in arr) {
        if ([(id)dl isKindOfClass:[SnapMTLDynamicLibrary class]] && ((SnapMTLDynamicLibrary*)dl)->_dl) {
            out.push_back(((SnapMTLDynamicLibrary*)dl)->_dl);
        }
    }
}

bool build_render_pipeline_desc(MTLRenderPipelineDescriptor* d,
                                snapmetal::runtime::SnapRenderPipelineDesc& pd) {
    if (!d || ![(id)d.vertexFunction isKindOfClass:[SnapMTLFunction class]] ||
        (d.fragmentFunction && ![(id)d.fragmentFunction isKindOfClass:[SnapMTLFunction class]])) {
        return false;
    }
    pd.vertex_fn = ((SnapMTLFunction*)d.vertexFunction)->_fn;
    pd.fragment_fn = d.fragmentFunction ? ((SnapMTLFunction*)d.fragmentFunction)->_fn : nullptr;
    extract_linked_functions(d.vertexLinkedFunctions, pd.linked_vertex_functions);
    extract_linked_functions(d.fragmentLinkedFunctions, pd.linked_fragment_functions);
    if (d.vertexDescriptor) {
        for (NSUInteger i = 0; i < 31; ++i) {
            MTLVertexAttributeDescriptor* a = d.vertexDescriptor.attributes[i];
            if (!a || a.format == MTLVertexFormatInvalid) continue;
            if (gDevice) gDevice->probe().record_vertex_format(static_cast<uint32_t>(a.format));
            snapmetal::a750::VertexAttributeDesc va{};
            va.location = static_cast<uint32_t>(i);
            va.buffer_index = static_cast<uint32_t>(a.bufferIndex);
            va.offset = static_cast<uint32_t>(a.offset);
            va.format = map_vtx_format(a.format);
            pd.vertex_attrs.push_back(va);
        }
        pd.vertex_layouts.resize(31);
        for (NSUInteger i = 0; i < 31; ++i) {
            MTLVertexBufferLayoutDescriptor* l = d.vertexDescriptor.layouts[i];
            if (!l) continue;
            const bool is_const = (l.stepFunction == MTLVertexStepFunctionConstant);
            if (l.stride == 0 && !is_const) continue;
            pd.vertex_layouts[i].stride = is_const ? 0u : static_cast<uint32_t>(l.stride);
            pd.vertex_layouts[i].instanced =
                (l.stepFunction == MTLVertexStepFunctionPerInstance || is_const);
            pd.vertex_layouts[i].step_rate =
                is_const ? 1u : std::max<uint32_t>(1u, static_cast<uint32_t>(l.stepRate));
        }
    }
    uint32_t nrt = 0;
    for (NSUInteger i = 0; i < 8; ++i) {
        MTLRenderPipelineColorAttachmentDescriptor* ca = d.colorAttachments[i];
        if (!ca || ca.pixelFormat == MTLPixelFormatInvalid) {
            pd.color_blends[i].blend_enable = false;
            pd.color_blends[i].write_mask = 0u;
            continue;
        }
        nrt = static_cast<uint32_t>(i + 1u);
        pd.color_formats[i] = static_cast<uint32_t>(ca.pixelFormat);
        pd.color_blends[i].blend_enable = ca.blendingEnabled;
        const NSUInteger mwm = ca.writeMask;
        uint8_t hw_wm = 0u;
        if (mwm & MTLColorWriteMaskRed) hw_wm |= 0x1u;
        if (mwm & MTLColorWriteMaskGreen) hw_wm |= 0x2u;
        if (mwm & MTLColorWriteMaskBlue) hw_wm |= 0x4u;
        if (mwm & MTLColorWriteMaskAlpha) hw_wm |= 0x8u;
        pd.color_blends[i].write_mask = hw_wm;
        pd.color_blends[i].src_rgb = map_blend_factor(ca.sourceRGBBlendFactor);
        pd.color_blends[i].dst_rgb = map_blend_factor(ca.destinationRGBBlendFactor);
        pd.color_blends[i].op_rgb = map_blend_op(ca.rgbBlendOperation);
        pd.color_blends[i].src_alpha = map_blend_factor(ca.sourceAlphaBlendFactor);
        pd.color_blends[i].dst_alpha = map_blend_factor(ca.destinationAlphaBlendFactor);
        pd.color_blends[i].op_alpha = map_blend_op(ca.alphaBlendOperation);
        if (gDevice) {
            using HK = snapmetal::runtime::ApiHitKind;
            auto is_dual = [](MTLBlendFactor bf) {
                return bf == MTLBlendFactorSource1Color ||
                       bf == MTLBlendFactorOneMinusSource1Color ||
                       bf == MTLBlendFactorSource1Alpha ||
                       bf == MTLBlendFactorOneMinusSource1Alpha;
            };
            if (ca.blendingEnabled) gDevice->probe().hit(HK::BlendEnabled);
            if (ca.blendingEnabled &&
                (is_dual(ca.sourceRGBBlendFactor) || is_dual(ca.destinationRGBBlendFactor) ||
                 is_dual(ca.sourceAlphaBlendFactor) || is_dual(ca.destinationAlphaBlendFactor))) {
                gDevice->probe().hit(HK::BlendDualSource);
            }
            if (hw_wm != 0xfu) gDevice->probe().hit(HK::BlendPartialWriteMask);
            if (ca.blendingEnabled &&
                (ca.rgbBlendOperation != MTLBlendOperationAdd ||
                 ca.alphaBlendOperation != MTLBlendOperationAdd)) {
                gDevice->probe().hit(HK::BlendNonAddOp);
            }
        }
    }
    pd.color_target_count = std::max(1u, nrt);
    pd.depth_pixel_format = static_cast<uint32_t>(d.depthAttachmentPixelFormat);
    if (pd.depth_pixel_format == 0u && d.stencilAttachmentPixelFormat != MTLPixelFormatInvalid) {
        pd.depth_pixel_format = static_cast<uint32_t>(d.stencilAttachmentPixelFormat);
    }
    const NSUInteger rsc = d.rasterSampleCount;
    pd.raster_sample_count = (rsc == 4u) ? 4u : ((rsc == 2u) ? 2u : 1u);
    pd.alpha_to_coverage = d.alphaToCoverageEnabled ? true : false;
    pd.alpha_to_one = d.alphaToOneEnabled ? true : false;
    pd.rasterization_enabled = d.rasterizationEnabled ? true : false;
    pd.max_vertex_amplification_count =
        d.maxVertexAmplificationCount > 0 ? static_cast<uint32_t>(d.maxVertexAmplificationCount) : 1u;
    pd.input_primitive_topology =
        d.inputPrimitiveTopology ? static_cast<uint32_t>(d.inputPrimitiveTopology) : 3u;
    switch (d.vertexFunction.patchType) {
    case MTLPatchTypeTriangle:
        pd.tess_patch_type = snapmetal::apple8::PatchType::Triangle;
        break;
    case MTLPatchTypeQuad:
        pd.tess_patch_type = snapmetal::apple8::PatchType::Quad;
        break;
    default:
        pd.tess_patch_type = snapmetal::apple8::PatchType::None;
        break;
    }
    pd.tess_partition_mode =
        static_cast<snapmetal::apple8::PartitionMode>(d.tessellationPartitionMode);
    pd.tess_winding = static_cast<snapmetal::apple8::Winding>(d.tessellationOutputWindingOrder);
    pd.tess_factor_step_fn =
        static_cast<snapmetal::apple8::TessFactorStepFunction>(d.tessellationFactorStepFunction);
    pd.max_tessellation_factor =
        d.maxTessellationFactor > 0 ? static_cast<uint32_t>(d.maxTessellationFactor) : 16u;
    pd.tess_control_point_index_type = static_cast<uint32_t>(d.tessellationControlPointIndexType);
    pd.tess_factor_scale_enabled = d.tessellationFactorScaleEnabled ? true : false;
    pd.support_indirect_command_buffers = d.supportIndirectCommandBuffers ? true : false;
    extract_binary_archives(d.binaryArchives, pd.binary_archives);
    extract_dynamic_libraries(d.vertexPreloadedLibraries, pd.preloaded_libraries);
    extract_dynamic_libraries(d.fragmentPreloadedLibraries, pd.preloaded_libraries);
    return true;
}

bool build_tile_pipeline_desc(MTLTileRenderPipelineDescriptor* d,
                              snapmetal::runtime::SnapTilePipelineDesc& td) {
    if (!d || ![(id)d.tileFunction isKindOfClass:[SnapMTLFunction class]]) return false;
    td.tile_fn = ((SnapMTLFunction*)d.tileFunction)->_fn;
    const NSUInteger sc = d.rasterSampleCount;
    td.raster_sample_count = (sc == 4u) ? 4u : ((sc == 2u) ? 2u : 1u);
    td.threadgroup_size_matches_tile_size = d.threadgroupSizeMatchesTileSize ? true : false;
    if ([d respondsToSelector:@selector(maxTotalThreadsPerThreadgroup)] &&
        d.maxTotalThreadsPerThreadgroup > 0) {
        td.max_total_threads_per_threadgroup = static_cast<uint32_t>(d.maxTotalThreadsPerThreadgroup);
    }
    uint32_t nrt = 0u;
    for (NSUInteger i = 0; i < 8; ++i) {
        MTLTileRenderPipelineColorAttachmentDescriptor* ca = d.colorAttachments[i];
        if (!ca || ca.pixelFormat == MTLPixelFormatInvalid) continue;
        td.color_formats[i] = static_cast<uint32_t>(ca.pixelFormat);
        nrt = static_cast<uint32_t>(i + 1u);
    }
    td.color_target_count = std::max(1u, nrt);
    if ([d respondsToSelector:@selector(linkedFunctions)]) {
        extract_linked_functions(d.linkedFunctions, td.linked_functions);
    }
    if ([d respondsToSelector:@selector(binaryArchives)]) {
        extract_binary_archives(d.binaryArchives, td.binary_archives);
    }
    if ([d respondsToSelector:@selector(preloadedLibraries)]) {
        extract_dynamic_libraries(d.preloadedLibraries, td.preloaded_libraries);
    }
    return true;
}

bool build_mesh_pipeline_desc(MTLMeshRenderPipelineDescriptor* d,
                              snapmetal::runtime::SnapMeshPipelineDesc& md) {
    if (!d || ![(id)d.meshFunction isKindOfClass:[SnapMTLFunction class]]) return false;
    if (d.objectFunction) {
        if (![(id)d.objectFunction isKindOfClass:[SnapMTLFunction class]]) return false;
        md.object_fn = ((SnapMTLFunction*)d.objectFunction)->_fn;
    }
    md.mesh_fn = ((SnapMTLFunction*)d.meshFunction)->_fn;
    if (d.fragmentFunction) {
        if (![(id)d.fragmentFunction isKindOfClass:[SnapMTLFunction class]]) return false;
        md.fragment_fn = ((SnapMTLFunction*)d.fragmentFunction)->_fn;
    }
    extract_linked_functions(d.objectLinkedFunctions, md.linked_object_functions);
    extract_linked_functions(d.meshLinkedFunctions, md.linked_mesh_functions);
    extract_linked_functions(d.fragmentLinkedFunctions, md.linked_fragment_functions);
    uint32_t nrt = 0u;
    for (NSUInteger i = 0; i < 8; ++i) {
        MTLRenderPipelineColorAttachmentDescriptor* ca = d.colorAttachments[i];
        if (!ca || ca.pixelFormat == MTLPixelFormatInvalid) {
            md.color_blends[i].blend_enable = false;
            md.color_blends[i].write_mask = 0u;
            continue;
        }
        nrt = static_cast<uint32_t>(i + 1u);
        md.color_formats[i] = static_cast<uint32_t>(ca.pixelFormat);
        md.color_blends[i].blend_enable = ca.blendingEnabled;
        const NSUInteger mwm = ca.writeMask;
        uint8_t hw_wm = 0u;
        if (mwm & MTLColorWriteMaskRed) hw_wm |= 0x1u;
        if (mwm & MTLColorWriteMaskGreen) hw_wm |= 0x2u;
        if (mwm & MTLColorWriteMaskBlue) hw_wm |= 0x4u;
        if (mwm & MTLColorWriteMaskAlpha) hw_wm |= 0x8u;
        md.color_blends[i].write_mask = hw_wm;
        md.color_blends[i].src_rgb = map_blend_factor(ca.sourceRGBBlendFactor);
        md.color_blends[i].dst_rgb = map_blend_factor(ca.destinationRGBBlendFactor);
        md.color_blends[i].op_rgb = map_blend_op(ca.rgbBlendOperation);
        md.color_blends[i].src_alpha = map_blend_factor(ca.sourceAlphaBlendFactor);
        md.color_blends[i].dst_alpha = map_blend_factor(ca.destinationAlphaBlendFactor);
        md.color_blends[i].op_alpha = map_blend_op(ca.alphaBlendOperation);
    }
    md.color_target_count = std::max(1u, nrt);
    md.depth_pixel_format = static_cast<uint32_t>(d.depthAttachmentPixelFormat);
    if (md.depth_pixel_format == 0u && d.stencilAttachmentPixelFormat != MTLPixelFormatInvalid) {
        md.depth_pixel_format = static_cast<uint32_t>(d.stencilAttachmentPixelFormat);
    }
    const NSUInteger rsc = d.rasterSampleCount;
    md.raster_sample_count = (rsc == 4u) ? 4u : ((rsc == 2u) ? 2u : 1u);
    md.alpha_to_coverage = d.alphaToCoverageEnabled ? true : false;
    md.alpha_to_one = d.alphaToOneEnabled ? true : false;
    md.rasterization_enabled = d.rasterizationEnabled ? true : false;
    md.payload_memory_length = static_cast<uint32_t>(d.payloadMemoryLength);
    md.max_total_threads_per_object_threadgroup =
        d.maxTotalThreadsPerObjectThreadgroup > 0
            ? static_cast<uint32_t>(d.maxTotalThreadsPerObjectThreadgroup)
            : 1024u;
    md.max_total_threads_per_mesh_threadgroup =
        d.maxTotalThreadsPerMeshThreadgroup > 0
            ? static_cast<uint32_t>(d.maxTotalThreadsPerMeshThreadgroup)
            : 1024u;
    extract_binary_archives(d.binaryArchives, md.binary_archives);
    return true;
}

snapmetal::apple8::BlasBuildDesc build_blas_desc_from_mtl(
    MTLPrimitiveAccelerationStructureDescriptor* d) {
    snapmetal::apple8::BlasBuildDesc out{};
    if (!d) return out;
    out.allow_refit = (d.usage & MTLAccelerationStructureUsageRefit) != 0;
    out.prefer_fast_build = (d.usage & MTLAccelerationStructureUsagePreferFastBuild) != 0;
    for (MTLAccelerationStructureGeometryDescriptor* gd in d.geometryDescriptors) {
        if (!gd) continue;
        snapmetal::apple8::BlasGeometryDesc g{};
        g.opaque = gd.opaque ? true : false;
        g.allow_duplicate_anyhit = gd.allowDuplicateIntersectionFunctionInvocation ? true : false;
        if ([gd isKindOfClass:[MTLAccelerationStructureTriangleGeometryDescriptor class]]) {
            auto* td = (MTLAccelerationStructureTriangleGeometryDescriptor*)gd;
            g.type = snapmetal::apple8::BlasGeometryType::Triangles;
            g.vertex_format = map_mtl_attr_format_to_blas(td.vertexFormat);
            g.vertex_stride = td.vertexStride ? static_cast<uint32_t>(td.vertexStride)
                                              : blas_vertex_format_default_stride(g.vertex_format);
            g.primitive_count = static_cast<uint32_t>(td.triangleCount);
            if (snap_is_cls((id)td.vertexBuffer, gClsSnapBuffer)) {
                auto sb = ((SnapMTLBuffer*)td.vertexBuffer)->_buf;
                if (sb && sb->contents() && td.vertexBufferOffset <= sb->length) {
                    g.vertex_data = static_cast<const uint8_t*>(sb->contents()) + td.vertexBufferOffset;
                    g.vertex_count = g.vertex_stride
                                         ? static_cast<uint32_t>((sb->length - td.vertexBufferOffset) /
                                                                 g.vertex_stride)
                                         : 0u;
                }
            }
            if (snap_is_cls((id)td.indexBuffer, gClsSnapBuffer)) {
                auto ib = ((SnapMTLBuffer*)td.indexBuffer)->_buf;
                if (ib && ib->contents() && td.indexBufferOffset <= ib->length) {
                    g.index_data = static_cast<const uint8_t*>(ib->contents()) + td.indexBufferOffset;
                    g.index_type = (td.indexType == MTLIndexTypeUInt32)
                                       ? snapmetal::apple8::BlasIndexType::Uint32
                                       : snapmetal::apple8::BlasIndexType::Uint16;
                }
            }
            if (snap_is_cls((id)td.transformationMatrixBuffer, gClsSnapBuffer)) {
                auto mb = ((SnapMTLBuffer*)td.transformationMatrixBuffer)->_buf;
                if (mb && mb->contents() && td.transformationMatrixBufferOffset + 48u <= mb->length) {
                    g.transform_3x4 = reinterpret_cast<const float*>(
                        static_cast<const uint8_t*>(mb->contents()) +
                        td.transformationMatrixBufferOffset);
                    g.transform_column_major =
                        (td.transformationMatrixLayout != MTLMatrixLayoutRowMajor);
                }
            }
            out.geometries.push_back(g);
        } else if ([gd isKindOfClass:[MTLAccelerationStructureBoundingBoxGeometryDescriptor class]]) {
            auto* bd = (MTLAccelerationStructureBoundingBoxGeometryDescriptor*)gd;
            g.type = snapmetal::apple8::BlasGeometryType::BoundingBoxes;
            g.vertex_stride = bd.boundingBoxStride ? static_cast<uint32_t>(bd.boundingBoxStride) : 24u;
            g.primitive_count = static_cast<uint32_t>(bd.boundingBoxCount);
            if (snap_is_cls((id)bd.boundingBoxBuffer, gClsSnapBuffer)) {
                auto sb = ((SnapMTLBuffer*)bd.boundingBoxBuffer)->_buf;
                if (sb && sb->contents() && bd.boundingBoxBufferOffset <= sb->length) {
                    g.vertex_data =
                        static_cast<const uint8_t*>(sb->contents()) + bd.boundingBoxBufferOffset;
                }
            }
            out.geometries.push_back(g);
        } else if ([gd isKindOfClass:[MTLAccelerationStructureMotionTriangleGeometryDescriptor class]]) {
            auto* td = (MTLAccelerationStructureMotionTriangleGeometryDescriptor*)gd;
            g.type = snapmetal::apple8::BlasGeometryType::Triangles;
            g.vertex_format = map_mtl_attr_format_to_blas(td.vertexFormat);
            g.vertex_stride = td.vertexStride ? static_cast<uint32_t>(td.vertexStride)
                                              : blas_vertex_format_default_stride(g.vertex_format);
            g.primitive_count = static_cast<uint32_t>(td.triangleCount);
            MTLMotionKeyframeData* kf0 = td.vertexBuffers.firstObject;
            if (kf0 && snap_is_cls((id)kf0.buffer, gClsSnapBuffer)) {
                auto sb = ((SnapMTLBuffer*)kf0.buffer)->_buf;
                if (sb && sb->contents() && kf0.offset <= sb->length) {
                    g.vertex_data = static_cast<const uint8_t*>(sb->contents()) + kf0.offset;
                    g.vertex_count = g.vertex_stride
                                         ? static_cast<uint32_t>((sb->length - kf0.offset) /
                                                                 g.vertex_stride)
                                         : 0u;
                }
            }
            if (snap_is_cls((id)td.indexBuffer, gClsSnapBuffer)) {
                auto ib = ((SnapMTLBuffer*)td.indexBuffer)->_buf;
                if (ib && ib->contents() && td.indexBufferOffset <= ib->length) {
                    g.index_data = static_cast<const uint8_t*>(ib->contents()) + td.indexBufferOffset;
                    g.index_type = (td.indexType == MTLIndexTypeUInt32)
                                       ? snapmetal::apple8::BlasIndexType::Uint32
                                       : snapmetal::apple8::BlasIndexType::Uint16;
                }
            }
            out.geometries.push_back(g);
        } else if ([gd isKindOfClass:[MTLAccelerationStructureMotionBoundingBoxGeometryDescriptor class]]) {
            auto* bd = (MTLAccelerationStructureMotionBoundingBoxGeometryDescriptor*)gd;
            g.type = snapmetal::apple8::BlasGeometryType::BoundingBoxes;
            g.vertex_stride = bd.boundingBoxStride ? static_cast<uint32_t>(bd.boundingBoxStride) : 24u;
            g.primitive_count = static_cast<uint32_t>(bd.boundingBoxCount);
            MTLMotionKeyframeData* kf0 = bd.boundingBoxBuffers.firstObject;
            if (kf0 && snap_is_cls((id)kf0.buffer, gClsSnapBuffer)) {
                auto sb = ((SnapMTLBuffer*)kf0.buffer)->_buf;
                if (sb && sb->contents() && kf0.offset <= sb->length) {
                    g.vertex_data = static_cast<const uint8_t*>(sb->contents()) + kf0.offset;
                }
            }
            out.geometries.push_back(g);
        }
    }
    return out;
}

void component_transform_to_col_major_4x3(const MTLComponentTransform& ct, float out_4x3[12]) noexcept {
    // Metal specification: T * R * P_pivot * Shear * Scale
    // Scale + Shear matrix S:
    //   [ sx   sh.x*sy  sh.y*sz ]
    //   [ 0      sy     sh.z*sz ]
    //   [ 0       0       sz    ]
    const float sx = ct.scale.x, sy = ct.scale.y, sz = ct.scale.z;
    const float shxy = ct.shear.x, shxz = ct.shear.y, shyz = ct.shear.z;
    const float s00 = sx, s01 = shxy * sy, s02 = shxz * sz;
    const float s10 = 0.0f, s11 = sy, s12 = shyz * sz;
    const float s20 = 0.0f, s21 = 0.0f, s22 = sz;

    // Normalize quaternion (x, y, z, w)
    float qx = ct.rotation.x, qy = ct.rotation.y, qz = ct.rotation.z, qw = ct.rotation.w;
    const float qlen2 = qx * qx + qy * qy + qz * qz + qw * qw;
    if (qlen2 > 1e-12f) {
        const float inv = 1.0f / std::sqrt(qlen2);
        qx *= inv; qy *= inv; qz *= inv; qw *= inv;
    } else {
        qx = 0.0f; qy = 0.0f; qz = 0.0f; qw = 1.0f;
    }
    const float r00 = 1.0f - 2.0f * (qy * qy + qz * qz);
    const float r01 = 2.0f * (qx * qy - qz * qw);
    const float r02 = 2.0f * (qx * qz + qy * qw);
    const float r10 = 2.0f * (qx * qy + qz * qw);
    const float r11 = 1.0f - 2.0f * (qx * qx + qz * qz);
    const float r12 = 2.0f * (qy * qz - qx * qw);
    const float r20 = 2.0f * (qx * qz - qy * qw);
    const float r21 = 2.0f * (qy * qz + qx * qw);
    const float r22 = 1.0f - 2.0f * (qx * qx + qy * qy);

    // M = R * S (3x3), stored column-major in out_4x3[0..8]
    out_4x3[0] = r00 * s00 + r01 * s10 + r02 * s20;
    out_4x3[1] = r10 * s00 + r11 * s10 + r12 * s20;
    out_4x3[2] = r20 * s00 + r21 * s10 + r22 * s20;

    out_4x3[3] = r00 * s01 + r01 * s11 + r02 * s21;
    out_4x3[4] = r10 * s01 + r11 * s11 + r12 * s21;
    out_4x3[5] = r20 * s01 + r21 * s11 + r22 * s21;

    out_4x3[6] = r00 * s02 + r01 * s12 + r02 * s22;
    out_4x3[7] = r10 * s02 + r11 * s12 + r12 * s22;
    out_4x3[8] = r20 * s02 + r21 * s12 + r22 * s22;

    // Translation = R * pivot + translation
    const float px = ct.pivot.x, py = ct.pivot.y, pz = ct.pivot.z;
    out_4x3[9]  = r00 * px + r01 * py + r02 * pz + ct.translation.x;
    out_4x3[10] = r10 * px + r11 * py + r12 * pz + ct.translation.y;
    out_4x3[11] = r20 * px + r21 * py + r22 * pz + ct.translation.z;
}

void read_motion_transform_keyframe0(id<MTLBuffer> motionBuf,
                                     NSUInteger motionBufOffset,
                                     MTLTransformType motionType,
                                     NSUInteger motionStrideOpt,
                                     uint32_t startIndex,
                                     uint32_t transformCount,
                                     bool col_major,
                                     snapmetal::apple8::TlasInstanceDesc& dst) {
    if (transformCount == 0u || !snap_is_cls((id)motionBuf, gClsSnapBuffer)) return;
    auto mb = ((SnapMTLBuffer*)motionBuf)->_buf;
    if (!mb || !mb->contents() || motionBufOffset >= mb->length) return;
    const size_t avail = static_cast<size_t>(mb->length - motionBufOffset);
    const auto* mbase = static_cast<const uint8_t*>(mb->contents()) + motionBufOffset;
    if (motionType == MTLTransformTypeComponent) {
        const size_t elem_sz = sizeof(MTLComponentTransform);
        const size_t stride = motionStrideOpt ? static_cast<size_t>(motionStrideOpt) : elem_sz;
        const size_t off = static_cast<size_t>(startIndex) * stride;
        if (off + elem_sz > avail) return;
        MTLComponentTransform ct{};
        std::memcpy(&ct, mbase + off, elem_sz);
        component_transform_to_col_major_4x3(ct, dst.transform_4x3);
        dst.transform_column_major = true;
    } else {
        const size_t elem_sz = sizeof(MTLPackedFloat4x3);
        const size_t stride = motionStrideOpt ? static_cast<size_t>(motionStrideOpt) : elem_sz;
        const size_t off = static_cast<size_t>(startIndex) * stride;
        if (off + elem_sz > avail) return;
        std::memcpy(dst.transform_4x3, mbase + off, sizeof(dst.transform_4x3));
        dst.transform_column_major = col_major;
    }
}

snapmetal::apple8::TlasBuildDesc build_tlas_desc_core(
    bool allow_refit,
    NSUInteger count,
    id<MTLBuffer> instBuf,
    NSUInteger instBufOffset,
    NSUInteger instStrideOpt,
    MTLAccelerationStructureInstanceDescriptorType dtype,
    bool col_major,
    NSArray<id<MTLAccelerationStructure>>* blasList,
    id<MTLBuffer> motionBuf,
    NSUInteger motionBufOffset,
    MTLTransformType motionType,
    NSUInteger motionStrideOpt) {
    snapmetal::apple8::TlasBuildDesc out{};
    out.allow_refit = allow_refit;
    out.instances.resize(static_cast<size_t>(count));
    if (count == 0u || !snap_is_cls((id)instBuf, gClsSnapBuffer)) {
        return out;
    }
    auto sb = ((SnapMTLBuffer*)instBuf)->_buf;
    if (!sb || !sb->contents() || instBufOffset >= sb->length) return out;
    const auto* base = static_cast<const uint8_t*>(sb->contents()) + instBufOffset;
    const size_t avail = static_cast<size_t>(sb->length - instBufOffset);
    size_t default_stride = sizeof(MTLAccelerationStructureInstanceDescriptor);
    if (dtype == MTLAccelerationStructureInstanceDescriptorTypeUserID) {
        default_stride = sizeof(MTLAccelerationStructureUserIDInstanceDescriptor);
    } else if (dtype == MTLAccelerationStructureInstanceDescriptorTypeMotion) {
        default_stride = sizeof(MTLAccelerationStructureMotionInstanceDescriptor);
    } else if (dtype == MTLAccelerationStructureInstanceDescriptorTypeIndirect) {
        default_stride = sizeof(MTLIndirectAccelerationStructureInstanceDescriptor);
    } else if (dtype == MTLAccelerationStructureInstanceDescriptorTypeIndirectMotion) {
        default_stride = sizeof(MTLIndirectAccelerationStructureMotionInstanceDescriptor);
    }
    const size_t stride = instStrideOpt ? static_cast<size_t>(instStrideOpt) : default_stride;
    for (size_t i = 0u; i < static_cast<size_t>(count); ++i) {
        if (i * stride + default_stride > avail) break;
        const uint8_t* ptr = base + i * stride;
        auto& dst = out.instances[i];
        dst.transform_column_major = col_major;
        uint32_t as_idx = 0u;
        bool is_indirect = false;
        uint64_t indirect_rid = 0ull;
        if (dtype == MTLAccelerationStructureInstanceDescriptorTypeUserID) {
            MTLAccelerationStructureUserIDInstanceDescriptor desc{};
            std::memcpy(&desc, ptr, sizeof(desc));
            std::memcpy(dst.transform_4x3, &desc.transformationMatrix, sizeof(dst.transform_4x3));
            dst.options = static_cast<uint8_t>(desc.options & 0xffu);
            dst.mask = static_cast<uint8_t>(desc.mask & 0xffu);
            dst.intersection_fn_table_offset = static_cast<uint16_t>(desc.intersectionFunctionTableOffset & 0xffffu);
            dst.instance_id = desc.userID;
            as_idx = desc.accelerationStructureIndex;
        } else if (dtype == MTLAccelerationStructureInstanceDescriptorTypeMotion) {
            MTLAccelerationStructureMotionInstanceDescriptor desc{};
            std::memcpy(&desc, ptr, sizeof(desc));
            dst.options = static_cast<uint8_t>(desc.options & 0xffu);
            dst.mask = static_cast<uint8_t>(desc.mask & 0xffu);
            dst.intersection_fn_table_offset = static_cast<uint16_t>(desc.intersectionFunctionTableOffset & 0xffffu);
            dst.instance_id = desc.userID;
            as_idx = desc.accelerationStructureIndex;
            read_motion_transform_keyframe0(motionBuf, motionBufOffset, motionType, motionStrideOpt,
                                            desc.motionTransformsStartIndex, desc.motionTransformsCount,
                                            col_major, dst);
        } else if (dtype == MTLAccelerationStructureInstanceDescriptorTypeIndirect) {
            MTLIndirectAccelerationStructureInstanceDescriptor desc{};
            std::memcpy(&desc, ptr, sizeof(desc));
            std::memcpy(dst.transform_4x3, &desc.transformationMatrix, sizeof(dst.transform_4x3));
            dst.options = static_cast<uint8_t>(desc.options & 0xffu);
            dst.mask = static_cast<uint8_t>(desc.mask & 0xffu);
            dst.intersection_fn_table_offset = static_cast<uint16_t>(desc.intersectionFunctionTableOffset & 0xffffu);
            dst.instance_id = desc.userID;
            is_indirect = true;
            indirect_rid = desc.accelerationStructureID._impl;
        } else if (dtype == MTLAccelerationStructureInstanceDescriptorTypeIndirectMotion) {
            MTLIndirectAccelerationStructureMotionInstanceDescriptor desc{};
            std::memcpy(&desc, ptr, sizeof(desc));
            dst.options = static_cast<uint8_t>(desc.options & 0xffu);
            dst.mask = static_cast<uint8_t>(desc.mask & 0xffu);
            dst.intersection_fn_table_offset = static_cast<uint16_t>(desc.intersectionFunctionTableOffset & 0xffffu);
            dst.instance_id = desc.userID;
            is_indirect = true;
            indirect_rid = desc.accelerationStructureID._impl;
            read_motion_transform_keyframe0(motionBuf, motionBufOffset, motionType, motionStrideOpt,
                                            desc.motionTransformsStartIndex, desc.motionTransformsCount,
                                            col_major, dst);
        } else {
            MTLAccelerationStructureInstanceDescriptor desc{};
            std::memcpy(&desc, ptr, sizeof(desc));
            std::memcpy(dst.transform_4x3, &desc.transformationMatrix, sizeof(dst.transform_4x3));
            dst.options = static_cast<uint8_t>(desc.options & 0xffu);
            dst.mask = static_cast<uint8_t>(desc.mask & 0xffu);
            dst.intersection_fn_table_offset = static_cast<uint16_t>(desc.intersectionFunctionTableOffset & 0xffffu);
            dst.instance_id = static_cast<uint32_t>(i);
            as_idx = desc.accelerationStructureIndex;
        }
        if (is_indirect) {
            uint64_t blas_va = 0ull;
            const snapmetal::apple8::AccelStructHeader* blas_hdr = nullptr;
            if (resolve_accel_struct_by_rid(indirect_rid, &blas_va, &blas_hdr)) {
                dst.blas_gpu_va = blas_va;
                dst.blas_cpu = blas_hdr;
            }
        } else if (blasList && as_idx < blasList.count) {
            id<MTLAccelerationStructure> blas = blasList[as_idx];
            if (snap_is_cls((id)blas, gClsSnapAccelerationStructure) &&
                ((SnapMTLAccelerationStructure*)blas)->_as) {
                auto& sas = ((SnapMTLAccelerationStructure*)blas)->_as;
                dst.blas_gpu_va = sas->gpu_address();
                dst.blas_cpu = sas->header_cpu();
            }
        }
    }
    return out;
}

snapmetal::apple8::TlasBuildDesc build_tlas_desc_from_mtl(
    MTLInstanceAccelerationStructureDescriptor* d) {
    if (!d) return {};
    const MTLTransformType mt =
        [d respondsToSelector:@selector(motionTransformType)]
            ? d.motionTransformType
            : MTLTransformTypePackedFloat4x3;
    const NSUInteger mstride =
        [d respondsToSelector:@selector(motionTransformStride)]
            ? d.motionTransformStride
            : 0u;
    const bool col_major =
        ![d respondsToSelector:@selector(instanceTransformationMatrixLayout)] ||
        (d.instanceTransformationMatrixLayout != MTLMatrixLayoutRowMajor);
    return build_tlas_desc_core(
        (d.usage & MTLAccelerationStructureUsageRefit) != 0,
        d.instanceCount,
        d.instanceDescriptorBuffer,
        d.instanceDescriptorBufferOffset,
        d.instanceDescriptorStride,
        d.instanceDescriptorType,
        col_major,
        d.instancedAccelerationStructures,
        d.motionTransformBuffer,
        d.motionTransformBufferOffset,
        mt,
        mstride);
}

snapmetal::apple8::TlasBuildDesc build_indirect_tlas_desc_from_mtl(
    MTLIndirectInstanceAccelerationStructureDescriptor* d) {
    if (!d) return {};
    NSUInteger count = d.maxInstanceCount;
    if (d.instanceCountBuffer && snap_is_cls((id)d.instanceCountBuffer, gClsSnapBuffer)) {
        auto cb = ((SnapMTLBuffer*)d.instanceCountBuffer)->_buf;
        if (cb && cb->contents() && d.instanceCountBufferOffset + sizeof(uint32_t) <= cb->length) {
            uint32_t actual_cnt = 0u;
            std::memcpy(&actual_cnt,
                        static_cast<const uint8_t*>(cb->contents()) + d.instanceCountBufferOffset,
                        sizeof(actual_cnt));
            count = std::min<NSUInteger>(actual_cnt, d.maxInstanceCount);
        }
    }
    const MTLTransformType mt =
        [d respondsToSelector:@selector(motionTransformType)]
            ? d.motionTransformType
            : MTLTransformTypePackedFloat4x3;
    const NSUInteger mstride =
        [d respondsToSelector:@selector(motionTransformStride)]
            ? d.motionTransformStride
            : 0u;
    const bool col_major =
        ![d respondsToSelector:@selector(instanceTransformationMatrixLayout)] ||
        (d.instanceTransformationMatrixLayout != MTLMatrixLayoutRowMajor);
    return build_tlas_desc_core(
        (d.usage & MTLAccelerationStructureUsageRefit) != 0,
        count,
        d.instanceDescriptorBuffer,
        d.instanceDescriptorBufferOffset,
        d.instanceDescriptorStride,
        d.instanceDescriptorType,
        col_major,
        nil,
        d.motionTransformBuffer,
        d.motionTransformBufferOffset,
        mt,
        mstride);
}

} // namespace

@implementation SnapMTLBinaryArchive
- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor*)descriptor
                                            error:(NSError**)error {
    if (!_ba || !descriptor || ![(id)descriptor.computeFunction isKindOfClass:[SnapMTLFunction class]]) {
        if (error) *error = make_mtl_error(@"invalid compute descriptor for binary archive");
        return NO;
    }
    std::vector<std::pair<std::string, std::shared_ptr<snapmetal::runtime::SnapFunction>>> linked;
    extract_linked_functions(descriptor.linkedFunctions, linked);
    std::vector<std::shared_ptr<snapmetal::runtime::SnapDynamicLibrary>> dylibs;
    if ([descriptor respondsToSelector:@selector(preloadedLibraries)]) {
        extract_dynamic_libraries(descriptor.preloadedLibraries, dylibs);
    }
    std::string err;
    if (!_ba->add_compute_pipeline(((SnapMTLFunction*)descriptor.computeFunction)->_fn,
                                   linked, &err, dylibs)) {
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return NO;
    }
    if (error) *error = nil;
    return YES;
}
- (BOOL)addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor*)descriptor
                                           error:(NSError**)error {
    snapmetal::runtime::SnapRenderPipelineDesc pd{};
    if (!_ba || !build_render_pipeline_desc(descriptor, pd)) {
        if (error) *error = make_mtl_error(@"invalid render descriptor for binary archive");
        return NO;
    }
    std::string err;
    if (!_ba->add_render_pipeline(pd, &err)) {
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return NO;
    }
    if (error) *error = nil;
    return YES;
}
- (BOOL)addTileRenderPipelineFunctionsWithDescriptor:(MTLTileRenderPipelineDescriptor*)descriptor
                                               error:(NSError**)error {
    snapmetal::runtime::SnapTilePipelineDesc td{};
    if (!_ba || !build_tile_pipeline_desc(descriptor, td)) {
        if (error) *error = make_mtl_error(@"invalid tile descriptor for binary archive");
        return NO;
    }
    std::string err;
    if (!_ba->add_tile_pipeline(td, &err)) {
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return NO;
    }
    if (error) *error = nil;
    return YES;
}
- (BOOL)addMeshRenderPipelineFunctionsWithDescriptor:(MTLMeshRenderPipelineDescriptor*)descriptor
                                               error:(NSError**)error {
    snapmetal::runtime::SnapMeshPipelineDesc md{};
    if (!_ba || !build_mesh_pipeline_desc(descriptor, md)) {
        if (error) *error = make_mtl_error(@"invalid mesh descriptor for binary archive");
        return NO;
    }
    std::string err;
    if (!_ba->add_mesh_pipeline(md, &err)) {
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return NO;
    }
    if (error) *error = nil;
    return YES;
}
- (BOOL)addFunctionWithDescriptor:(MTLFunctionDescriptor*)descriptor
                          library:(id<MTLLibrary>)library
                            error:(NSError**)error {
    if (!_ba || !descriptor || !library) {
        if (error) *error = make_mtl_error(@"invalid function descriptor or library");
        return NO;
    }
    id<MTLFunction> f = [library newFunctionWithDescriptor:descriptor error:error];
    if (!f || ![(id)f isKindOfClass:[SnapMTLFunction class]]) return NO;
    auto sf = ((SnapMTLFunction*)f)->_fn;
    std::string err;
    if (gDevice && !gDevice->compile_and_archive_shader(sf, sf->stage, {}, {}, &_ba->store, &err)) {
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return NO;
    }
    if (error) *error = nil;
    return YES;
}
- (BOOL)addLibraryWithDescriptor:(MTLStitchedLibraryDescriptor*)descriptor error:(NSError**)error {
    if (!_ba || !descriptor || !gDeviceObject) {
        if (error) *error = make_mtl_error(@"invalid stitched library descriptor");
        return NO;
    }
    id<MTLLibrary> lib = [(id<MTLDevice>)gDeviceObject newLibraryWithStitchedDescriptor:descriptor error:error];
    if (!lib) return NO;
    if ([(id)lib isKindOfClass:[SnapMTLLibrary class]]) {
        SnapMTLLibrary* slib = (SnapMTLLibrary*)lib;
        if (slib->_stitchedFunctions) {
            for (NSString* fnName in slib->_stitchedFunctions) {
                SnapMTLFunction* sfn = slib->_stitchedFunctions[fnName];
                if (!sfn || !sfn->_fn) continue;
                const auto& sf = sfn->_fn;
                // Compile and archive each underlying stitched block that has AIR bitcode.
                for (const auto& blk : sf->stitch_blocks) {
                    if (gDevice && blk && blk->bitcode_size() > 0u) {
                        std::string blk_err;
                        (void)gDevice->compile_and_archive_shader(
                            blk, blk->stage, {}, {}, &_ba->store, &blk_err);
                    }
                }
                if (gDevice && sf->bitcode_size() > 0u) {
                    std::string fn_err;
                    if (!gDevice->compile_and_archive_shader(
                            sf, sf->stage, {}, {}, &_ba->store, &fn_err)) {
                        if (error) {
                            *error = make_mtl_error([NSString stringWithUTF8String:fn_err.c_str()]);
                        }
                        return NO;
                    }
                }
                // Serialize the stitched function graph into the binary archive store.
                std::vector<uint8_t> blob;
                auto append_u32 = [&](uint32_t v) {
                    const uint8_t b[4] = {
                        static_cast<uint8_t>(v & 0xffu),
                        static_cast<uint8_t>((v >> 8u) & 0xffu),
                        static_cast<uint8_t>((v >> 16u) & 0xffu),
                        static_cast<uint8_t>((v >> 24u) & 0xffu),
                    };
                    blob.insert(blob.end(), b, b + 4);
                };
                auto append_str = [&](const std::string& s) {
                    append_u32(static_cast<uint32_t>(s.size()));
                    blob.insert(blob.end(), s.begin(), s.end());
                };
                append_u32(0x53544348u); // "STCH"
                append_str(sf->name);
                append_u32(sf->stitch_root);
                append_u32(static_cast<uint32_t>(sf->stitch_nodes.size()));
                for (const auto& n : sf->stitch_nodes) {
                    append_u32(n.is_input ? 1u : 0u);
                    append_u32(n.input_index);
                    append_str(n.func_name);
                    append_u32(static_cast<uint32_t>(n.arg_nodes.size()));
                    for (uint32_t a : n.arg_nodes) append_u32(a);
                }
                append_u32(static_cast<uint32_t>(sf->stitch_blocks.size()));
                for (const auto& blk : sf->stitch_blocks) {
                    append_str(blk ? blk->name : std::string{});
                }
                (void)_ba->store.add_entry(
                    "STITCH:" + sf->name, blob,
                    snapmetal::apple8::BinaryArchiveStore::EntryKind::CompiledShader,
                    sf->name);
            }
        }
    }
    if (error) *error = nil;
    return YES;
}
- (BOOL)serializeToURL:(NSURL*)url error:(NSError**)error {
    if (!_ba || !url || !url.isFileURL || !url.path.UTF8String) {
        if (error) *error = make_mtl_error(@"invalid binary archive destination URL");
        return NO;
    }
    std::string err;
    if (!_ba->serialize_to_file(url.path.UTF8String, &err)) {
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return NO;
    }
    if (error) *error = nil;
    return YES;
}
@end

@implementation SnapMTLDynamicLibrary
- (NSString*)installName {
    if (!_dl || _dl->install_name().empty()) return @"@rpath/snapmetal_dynlib.metallib";
    return [NSString stringWithUTF8String:_dl->install_name().c_str()];
}
- (BOOL)serializeToURL:(NSURL*)url error:(NSError**)error {
    if (!_dl || !url || !url.isFileURL || !url.path.UTF8String) {
        if (error) *error = make_mtl_error(@"invalid dynamic library destination URL");
        return NO;
    }
    std::string err;
    if (!_dl->serialize_to_file(url.path.UTF8String, &err)) {
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return NO;
    }
    if (error) *error = nil;
    return YES;
}
@end

@implementation SnapMTLPipelineLibrary
+ (void)initialize {
    if (self == [SnapMTLPipelineLibrary class]) {
        if (Protocol* p = objc_getProtocol("MTLPipelineLibrary")) {
            class_addProtocol(self, p);
        }
        if (Protocol* spi = objc_getProtocol("MTLPipelineLibrarySPI")) {
            class_addProtocol(self, spi);
        }
    }
}
- (NSArray<NSString*>*)pipelineNames {
    NSMutableArray<NSString*>* out = [NSMutableArray array];
    if (_pl) {
        for (const auto& name : _pl->pipeline_names()) {
            [out addObject:[NSString stringWithUTF8String:name.c_str()]];
        }
    }
    return out;
}
- (NSArray<NSString*>*)metallibPaths {
    if (_pl && !_pl->file_path.empty()) {
        NSString* p = [NSString stringWithUTF8String:_pl->file_path.c_str()];
        if (p) return @[ p ];
    }
    return @[];
}
- (BOOL)disableRunTimeCompilation {
    return (_pl && _pl->disable_runtime_compilation()) ? YES : NO;
}
- (void)setDisableRunTimeCompilation:(BOOL)v {
    if (_pl) _pl->set_disable_runtime_compilation(v ? true : false);
}
- (id)pipelineCache { return nil; }
- (id)functionCache { return nil; }
- (MTLRenderPipelineDescriptor*)newRenderPipelineDescriptorWithName:(NSString*)name
                                                              error:(NSError * __autoreleasing *)error {
    if (error) {
        *error = make_mtl_error([NSString stringWithFormat:@"render pipeline descriptor '%@' not cached",
                                                           name ?: @""]);
    }
    return nil;
}
- (MTLComputePipelineDescriptor*)newComputePipelineDescriptorWithName:(NSString*)name
                                                                error:(NSError * __autoreleasing *)error {
    if (error) {
        *error = make_mtl_error([NSString stringWithFormat:@"compute pipeline descriptor '%@' not cached",
                                                           name ?: @""]);
    }
    return nil;
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithName:(NSString*)name
                                                     options:(MTLPipelineOption)options
                                                  reflection:(MTLRenderPipelineReflection * __autoreleasing *)reflection
                                                       error:(NSError * __autoreleasing *)error {
    (void)options;
    if (reflection) *reflection = nil;
    if (error) {
        *error = make_mtl_error([NSString stringWithFormat:@"render pipeline '%@' not cached", name ?: @""]);
    }
    return nil;
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithName:(NSString*)name
                                                       options:(MTLPipelineOption)options
                                                    reflection:(MTLComputePipelineReflection * __autoreleasing *)reflection
                                                         error:(NSError * __autoreleasing *)error {
    (void)options;
    if (reflection) *reflection = nil;
    if (error) {
        *error = make_mtl_error([NSString stringWithFormat:@"compute pipeline '%@' not cached", name ?: @""]);
    }
    return nil;
}
@end

// ---- GPU Counters & Timestamps ----

@interface SnapMTLCounter : NSObject <MTLCounter> {
@public
    NSString* _counterName;
}
@end
@implementation SnapMTLCounter
- (instancetype)initWithName:(NSString*)name {
    self = [super init];
    if (self) _counterName = [name copy] ?: @"";
    return self;
}
- (NSString*)name { return _counterName; }
@end

@interface SnapMTLCounterSet : NSObject <MTLCounterSet> {
@public
    NSString* _setName;
    NSArray<id<MTLCounter>>* _counters;
    snapmetal::apple8::CounterSampleBufferStore::CounterSetKind _kind;
}
@end
@implementation SnapMTLCounterSet
- (instancetype)initWithName:(NSString*)name
                    counters:(NSArray<id<MTLCounter>>*)counters
                        kind:(snapmetal::apple8::CounterSampleBufferStore::CounterSetKind)kind {
    self = [super init];
    if (self) {
        _setName = [name copy] ?: @"";
        _counters = [counters copy] ?: @[];
        _kind = kind;
    }
    return self;
}
- (NSString*)name { return _setName; }
- (NSArray<id<MTLCounter>>*)counters { return _counters; }
@end

@interface SnapMTLCounterSampleBuffer : SnapMTLObject <MTLCounterSampleBuffer> {
@public
    std::shared_ptr<snapmetal::runtime::SnapCounterSampleBuffer> _csb;
    MTLStorageMode _storageMode;
}
@end
@implementation SnapMTLCounterSampleBuffer
- (NSString*)label { return _label ?: @""; }
- (NSUInteger)sampleCount { return _csb ? static_cast<NSUInteger>(_csb->sample_count()) : 0u; }
- (MTLStorageMode)storageMode { return _storageMode; }
- (NSData*)resolveCounterRange:(NSRange)range {
    if (!_csb || range.length == 0u ||
        range.location > _csb->sample_count() ||
        range.length > _csb->sample_count() - range.location) {
        return nil;
    }
    const size_t stride = _csb->store.resolved_stride_bytes();
    if (stride == 0u) return nil;
    const size_t bytes = _csb->store.resolved_bytes_for_count(static_cast<uint32_t>(range.length));
    if (bytes == 0u || bytes != stride * static_cast<size_t>(range.length)) return nil;
    NSMutableData* out = [NSMutableData dataWithLength:bytes];
    const size_t written = _csb->resolve_range(
        static_cast<uint32_t>(range.location), static_cast<uint32_t>(range.length),
        out.mutableBytes, out.length);
    if (written == 0u) return nil;
    if (written < out.length) out.length = written;
    return out;
}
@end

// ---- Variable Rasterization Rate Map ----

@interface SnapMTLRasterizationRateMap : SnapMTLObject <MTLRasterizationRateMap> {
@public
    std::shared_ptr<snapmetal::runtime::SnapRasterizationRateMap> _rrm;
}
@end
@implementation SnapMTLRasterizationRateMap
- (MTLSize)screenSize {
    if (!_rrm) return MTLSizeMake(0, 0, 0);
    const auto s = _rrm->screen_size();
    return MTLSizeMake(s.width, s.height, 0);
}
- (MTLSize)physicalGranularity {
    if (!_rrm) return MTLSizeMake(16, 16, 0);
    const auto g = _rrm->physical_granularity();
    return MTLSizeMake(g.width, g.height, 0);
}
- (NSUInteger)layerCount { return _rrm ? static_cast<NSUInteger>(_rrm->layer_count()) : 0u; }
- (MTLSizeAndAlign)parameterBufferSizeAndAlign {
    if (!_rrm) return MTLSizeAndAlign{256u, 256u};
    const auto sa = _rrm->parameter_buffer_size_and_align();
    return MTLSizeAndAlign{static_cast<NSUInteger>(sa.size), static_cast<NSUInteger>(sa.align)};
}
- (void)copyParameterDataToBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset {
    if (!_rrm || !snap_is_cls((id)buffer, gClsSnapBuffer)) return;
    (void)_rrm->copy_parameter_data_to_buffer(((SnapMTLBuffer*)buffer)->_buf,
                                              static_cast<uint64_t>(offset));
}
- (MTLSize)physicalSizeForLayer:(NSUInteger)layerIndex {
    if (!_rrm) return MTLSizeMake(0, 0, 0);
    const auto s = _rrm->physical_size_for_layer(static_cast<uint32_t>(layerIndex));
    return MTLSizeMake(s.width, s.height, 0);
}
- (MTLCoordinate2D)mapScreenToPhysicalCoordinates:(MTLCoordinate2D)screenCoordinates
                                         forLayer:(NSUInteger)layerIndex {
    if (!_rrm) return screenCoordinates;
    const auto p = _rrm->map_screen_to_physical(static_cast<uint32_t>(layerIndex),
                                                screenCoordinates.x, screenCoordinates.y);
    return MTLCoordinate2DMake(p.x, p.y);
}
- (MTLCoordinate2D)mapPhysicalToScreenCoordinates:(MTLCoordinate2D)physicalCoordinates
                                         forLayer:(NSUInteger)layerIndex {
    if (!_rrm) return physicalCoordinates;
    const auto s = _rrm->map_physical_to_screen(static_cast<uint32_t>(layerIndex),
                                                physicalCoordinates.x, physicalCoordinates.y);
    return MTLCoordinate2DMake(s.x, s.y);
}
@end

// ---- Residency Set & Log State ----

@interface SnapMTLResidencySet : NSObject <MTLResidencySet> {
@public
    NSString* _label;
    uint64_t _traceId;
    std::shared_ptr<snapmetal::runtime::SnapResidencySet> _rs;
    NSMutableSet<id<MTLAllocation>>* _allocations;
    std::unordered_map<uint64_t, uint32_t> _boRefCounts;
    std::mutex _allocMu;
}
@end
@implementation SnapMTLResidencySet
- (instancetype)init {
    self = [super init];
    if (self) {
        _traceId = gNextTraceId.fetch_add(1u);
        _allocations = [NSMutableSet set];
    }
    return self;
}
- (id<MTLDevice>)device { return gDeviceObject; }
- (NSString*)label { return _label; }
- (uint64_t)globalTraceObjectID { return _traceId; }
- (uint64_t)uniqueIdentifier { return _traceId; }
- (void)doesNotRecognizeSelector:(SEL)selector {
    if (gDevice) gDevice->probe().record_unrecognized_selector(sel_getName(selector));
    abort_missing_selector(object_getClassName(self), selector);
    [super doesNotRecognizeSelector:selector];
}
- (uint64_t)allocatedSize { return _rs ? _rs->allocated_size() : 0ull; }
- (void)requestResidency { if (_rs) _rs->request_residency(); }
- (void)endResidency { if (_rs) _rs->end_residency(); }
- (void)addAllocation:(id<MTLAllocation>)allocation {
    if (!allocation || !_rs) return;
    uint64_t aid = reinterpret_cast<uintptr_t>((__bridge const void*)allocation);
    uint64_t sz = static_cast<uint64_t>(allocation.allocatedSize);
    bool is_buf = false;
    bool is_tex = false;
    if (snap_is_cls((id)allocation, gClsSnapBuffer) && ((SnapMTLBuffer*)allocation)->_buf &&
        ((SnapMTLBuffer*)allocation)->_buf->bo) {
        aid = ((SnapMTLBuffer*)allocation)->_buf->bo->handle;
        is_buf = true;
    } else if (snap_is_cls((id)allocation, gClsSnapTexture) && ((SnapMTLTexture*)allocation)->_tex &&
               ((SnapMTLTexture*)allocation)->_tex->bo) {
        aid = ((SnapMTLTexture*)allocation)->_tex->bo->handle;
        is_tex = true;
    }
    bool first_ref = false;
    {
        std::lock_guard<std::mutex> lock(_allocMu);
        if ([_allocations containsObject:allocation]) return;
        [_allocations addObject:allocation];
        const uint32_t ref_cnt = ++_boRefCounts[aid];
        first_ref = (ref_cnt == 1u);
    }
    if (first_ref) {
        if (is_buf) {
            _rs->add_buffer(((SnapMTLBuffer*)allocation)->_buf);
        } else if (is_tex) {
            _rs->add_texture(((SnapMTLTexture*)allocation)->_tex);
        } else {
            _rs->add_allocation(aid, sz);
        }
    }
}
- (void)addAllocations:(const id<MTLAllocation> __nonnull[])allocations count:(NSUInteger)count {
    if (!allocations) return;
    for (NSUInteger i = 0; i < count; ++i) [self addAllocation:allocations[i]];
}
- (void)removeAllocation:(id<MTLAllocation>)allocation {
    if (!allocation || !_rs) return;
    uint64_t aid = reinterpret_cast<uintptr_t>((__bridge const void*)allocation);
    if (snap_is_cls((id)allocation, gClsSnapBuffer) && ((SnapMTLBuffer*)allocation)->_buf &&
        ((SnapMTLBuffer*)allocation)->_buf->bo) {
        aid = ((SnapMTLBuffer*)allocation)->_buf->bo->handle;
    } else if (snap_is_cls((id)allocation, gClsSnapTexture) && ((SnapMTLTexture*)allocation)->_tex &&
               ((SnapMTLTexture*)allocation)->_tex->bo) {
        aid = ((SnapMTLTexture*)allocation)->_tex->bo->handle;
    }
    bool last_ref = false;
    {
        std::lock_guard<std::mutex> lock(_allocMu);
        if (![_allocations containsObject:allocation]) return;
        [_allocations removeObject:allocation];
        auto it = _boRefCounts.find(aid);
        if (it != _boRefCounts.end()) {
            if (it->second <= 1u) {
                _boRefCounts.erase(it);
                last_ref = true;
            } else {
                --(it->second);
            }
        }
    }
    if (last_ref) {
        _rs->remove_allocation(aid);
    }
}
- (void)removeAllocations:(const id<MTLAllocation> __nonnull[])allocations count:(NSUInteger)count {
    if (!allocations) return;
    for (NSUInteger i = 0; i < count; ++i) [self removeAllocation:allocations[i]];
}
- (void)removeAllAllocations {
    {
        std::lock_guard<std::mutex> lock(_allocMu);
        [_allocations removeAllObjects];
        _boRefCounts.clear();
    }
    if (_rs) _rs->remove_all_allocations();
}
- (BOOL)containsAllocation:(id<MTLAllocation>)anAllocation {
    if (!anAllocation) return NO;
    std::lock_guard<std::mutex> lock(_allocMu);
    return [_allocations containsObject:anAllocation];
}
- (NSArray<id<MTLAllocation>>*)allAllocations {
    std::lock_guard<std::mutex> lock(_allocMu);
    return [_allocations allObjects] ?: @[];
}
- (NSUInteger)allocationCount {
    std::lock_guard<std::mutex> lock(_allocMu);
    return _allocations.count;
}
- (void)commit { if (_rs) _rs->commit(); }
@end

@interface SnapMTLLogState : SnapMTLObject <MTLLogState> {
@public
    MTLLogLevel _level;
    NSInteger _bufferSize;
    NSMutableArray* _handlers;
    std::mutex _logMu;
}
@end
@implementation SnapMTLLogState
- (instancetype)init {
    self = [super init];
    if (self) _handlers = [NSMutableArray array];
    return self;
}
- (void)addLogHandler:(void (^)(NSString*, NSString*, MTLLogLevel, NSString*))block {
    if (!block) return;
    std::lock_guard<std::mutex> lock(_logMu);
    [_handlers addObject:[block copy]];
}
@end

// ---- Metal 3 Fast Resource Loading (MTLIOFileHandle / MTLIOCommandBuffer / MTLIOCommandQueue) ----

@interface SnapMTLIOFileHandle : SnapMTLObject <MTLIOFileHandle> {
@public
    int _fd;
    uint64_t _fileSize;
    BOOL _compressed;
    MTLIOCompressionMethod _compressionMethod;
    NSString* _filePath;
}
- (BOOL)readBytesInto:(void*)dst size:(size_t)size offset:(uint64_t)offset;
@end

@implementation SnapMTLIOFileHandle
- (instancetype)init {
    self = [super init];
    if (self) _fd = -1;
    return self;
}
- (void)dealloc {
    if (_fd >= 0) {
        close(_fd);
        _fd = -1;
    }
}
- (BOOL)readBytesInto:(void*)dst size:(size_t)size offset:(uint64_t)offset {
    if (_fd < 0 || (!dst && size > 0u)) return NO;
    if (size == 0u) return YES;
    if (_compressed) {
        if (_fileSize == 0u) return NO;
        std::vector<uint8_t> raw(static_cast<size_t>(_fileSize));
        size_t got = 0u;
        while (got < raw.size()) {
            const ssize_t r = pread(_fd, raw.data() + got, raw.size() - got,
                                    static_cast<off_t>(got));
            if (r <= 0) break;
            got += static_cast<size_t>(r);
        }
        if (got == 0u) return NO;
        const size_t need = static_cast<size_t>(offset + size);
        std::vector<uint8_t> unpacked(std::max<size_t>(need, got * 4u));
        size_t written = 0u;
        if (snap_decompress_io_bytes(_compressionMethod, raw.data(), got,
                                     unpacked.data(), unpacked.size(), &written) &&
            offset + size <= written) {
            std::memcpy(dst, unpacked.data() + offset, size);
            return YES;
        }
        // Fallback: if file was already raw/uncompressed bytes, slice directly.
        if (offset + size <= got) {
            std::memcpy(dst, raw.data() + offset, size);
            return YES;
        }
        return NO;
    }
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0u;
    while (done < size) {
        const ssize_t r = pread(_fd, out + done, size - done, static_cast<off_t>(offset + done));
        if (r < 0) return NO;
        if (r == 0) {
            std::memset(out + done, 0, size - done);
            return done > 0u || offset <= _fileSize;
        }
        done += static_cast<size_t>(r);
    }
    return YES;
}
@end

@class SnapMTLIOCommandQueue;

@interface SnapMTLIOCommandBuffer : SnapMTLObject <MTLIOCommandBuffer> {
@public
    SnapMTLIOCommandQueue* _ioQueue;
    std::vector<std::function<bool()>> _ops;
    std::vector<MTLIOCommandBufferHandler> _handlers;
    std::vector<std::pair<SnapMTLBuffer*, NSUInteger>> _statusTargets;
    std::atomic<MTLIOStatus> _status;
    std::atomic<bool> _cancelled;
    std::atomic<bool> _committed;
    NSError* _ioError;
    dispatch_group_t _group;
    std::mutex _ioMu;
}
@end

@interface SnapMTLIOCommandQueue : SnapMTLObject <MTLIOCommandQueue> {
@public
    dispatch_queue_t _gcdQueue;
    MTLIOCommandQueueType _queueType;
}
@end

@implementation SnapMTLIOCommandBuffer
- (instancetype)init {
    self = [super init];
    if (self) {
        _status.store(MTLIOStatusPending, std::memory_order_relaxed);
        _cancelled.store(false, std::memory_order_relaxed);
        _committed.store(false, std::memory_order_relaxed);
        _group = dispatch_group_create();
    }
    return self;
}
- (MTLIOStatus)status { return _status.load(std::memory_order_acquire); }
- (NSError*)error {
    std::lock_guard<std::mutex> lock(_ioMu);
    return _ioError;
}
- (void)addCompletedHandler:(MTLIOCommandBufferHandler)block {
    if (!block) return;
    MTLIOCommandBufferHandler copy = [block copy];
    bool already_done = false;
    {
        std::lock_guard<std::mutex> lock(_ioMu);
        if (_status.load(std::memory_order_acquire) != MTLIOStatusPending) {
            already_done = true;
        } else {
            _handlers.push_back(copy);
        }
    }
    if (already_done) copy(self);
}
- (void)loadBytes:(void*)pointer
             size:(NSUInteger)size
     sourceHandle:(id<MTLIOFileHandle>)sourceHandle
sourceHandleOffset:(NSUInteger)sourceHandleOffset {
    SnapMTLIOFileHandle* fh = snap_is_cls((id)sourceHandle, gClsSnapIOFileHandle)
                                  ? (SnapMTLIOFileHandle*)sourceHandle
                                  : nil;
    std::lock_guard<std::mutex> lock(_ioMu);
    _ops.push_back([fh, pointer, size, sourceHandleOffset]() -> bool {
        if (!fh || !pointer) return false;
        return [fh readBytesInto:pointer size:static_cast<size_t>(size)
                          offset:static_cast<uint64_t>(sourceHandleOffset)] ? true : false;
    });
}
- (void)loadBuffer:(id<MTLBuffer>)buffer
            offset:(NSUInteger)offset
              size:(NSUInteger)size
      sourceHandle:(id<MTLIOFileHandle>)sourceHandle
sourceHandleOffset:(NSUInteger)sourceHandleOffset {
    SnapMTLIOFileHandle* fh = snap_is_cls((id)sourceHandle, gClsSnapIOFileHandle)
                                  ? (SnapMTLIOFileHandle*)sourceHandle
                                  : nil;
    SnapMTLBuffer* sb = snap_is_cls((id)buffer, gClsSnapBuffer) ? (SnapMTLBuffer*)buffer : nil;
    std::lock_guard<std::mutex> lock(_ioMu);
    _ops.push_back([fh, sb, offset, size, sourceHandleOffset]() -> bool {
        if (!fh || !sb || !sb->_buf || !sb->_buf->contents()) return false;
        const uint64_t len = sb->_buf->length;
        if (offset > len || size > len - offset) return false;
        void* dst = static_cast<uint8_t*>(sb->_buf->contents()) + offset;
        const BOOL ok = [fh readBytesInto:dst size:static_cast<size_t>(size)
                                   offset:static_cast<uint64_t>(sourceHandleOffset)];
        if (ok) [sb snapDidModifyRange:NSMakeRange(offset, size)];
        return ok ? true : false;
    });
}
- (void)loadTexture:(id<MTLTexture>)texture
              slice:(NSUInteger)slice
              level:(NSUInteger)level
               size:(MTLSize)size
  sourceBytesPerRow:(NSUInteger)sourceBytesPerRow
sourceBytesPerImage:(NSUInteger)sourceBytesPerImage
  destinationOrigin:(MTLOrigin)destinationOrigin
       sourceHandle:(id<MTLIOFileHandle>)sourceHandle
 sourceHandleOffset:(NSUInteger)sourceHandleOffset {
    SnapMTLIOFileHandle* fh = snap_is_cls((id)sourceHandle, gClsSnapIOFileHandle)
                                  ? (SnapMTLIOFileHandle*)sourceHandle
                                  : nil;
    SnapMTLTexture* st = snap_is_cls((id)texture, gClsSnapTexture) ? (SnapMTLTexture*)texture : nil;
    std::lock_guard<std::mutex> lock(_ioMu);
    _ops.push_back([fh, st, slice, level, size, sourceBytesPerRow, sourceBytesPerImage,
                    destinationOrigin, sourceHandleOffset]() -> bool {
        if (!fh || !st || !st->_tex) return false;
        const size_t depth = size.depth ? static_cast<size_t>(size.depth) : 1u;
        size_t height_rows = std::max<size_t>(1u, static_cast<size_t>(size.height));
        if (snapmetal::runtime::SnapDevice::is_compressed_format(st->_tex->snap_format)) {
            uint32_t bw = 4u, bh = 4u;
            snapmetal::runtime::SnapDevice::compressed_block_dims(st->_tex->snap_format, &bw, &bh);
            height_rows = (static_cast<size_t>(size.height) + bh - 1u) / bh;
            if (height_rows == 0u) height_rows = 1u;
        }
        size_t img_bytes = static_cast<size_t>(sourceBytesPerImage);
        if (img_bytes == 0u) {
            if (sourceBytesPerRow > 0u && height_rows > SIZE_MAX / static_cast<size_t>(sourceBytesPerRow)) {
                return false;
            }
            img_bytes = static_cast<size_t>(sourceBytesPerRow) * height_rows;
        }
        if (img_bytes > 0u && depth > SIZE_MAX / img_bytes) return false;
        const size_t total = img_bytes * depth;
        if (total == 0u) return true;
        std::vector<uint8_t> staging(total);
        if (![fh readBytesInto:staging.data() size:total
                        offset:static_cast<uint64_t>(sourceHandleOffset)]) {
            return false;
        }
        [st replaceRegion:MTLRegionMake3D(destinationOrigin.x, destinationOrigin.y,
                                          destinationOrigin.z, size.width, size.height, depth)
              mipmapLevel:level
                    slice:slice
                withBytes:staging.data()
              bytesPerRow:sourceBytesPerRow
            bytesPerImage:sourceBytesPerImage];
        return true;
    });
}
- (void)copyStatusToBuffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset {
    if (!snap_is_cls((id)buffer, gClsSnapBuffer)) return;
    std::lock_guard<std::mutex> lock(_ioMu);
    _statusTargets.emplace_back((SnapMTLBuffer*)buffer, offset);
}
- (void)waitForEvent:(id<MTLSharedEvent>)event value:(uint64_t)value {
    if (!event) return;
    std::lock_guard<std::mutex> lock(_ioMu);
    _ops.push_back([event, value]() -> bool {
        (void)[event waitUntilSignaledValue:value timeoutMS:5000u];
        return true;
    });
}
- (void)signalEvent:(id<MTLSharedEvent>)event value:(uint64_t)value {
    if (!event) return;
    std::lock_guard<std::mutex> lock(_ioMu);
    _ops.push_back([event, value]() -> bool {
        event.signaledValue = value;
        return true;
    });
}
- (void)addBarrier {}
- (void)pushDebugGroup:(NSString*)string { (void)string; }
- (void)popDebugGroup {}
- (void)enqueue {}
- (void)tryCancel {
    if (_status.load(std::memory_order_acquire) == MTLIOStatusPending) {
        _cancelled.store(true, std::memory_order_release);
    }
}
- (void)commit {
    if (_committed.exchange(true, std::memory_order_acq_rel)) return;
    dispatch_queue_t q = (_ioQueue && _ioQueue->_gcdQueue)
                             ? _ioQueue->_gcdQueue
                             : dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    SnapMTLIOCommandBuffer* strongSelf = self;
    dispatch_group_enter(_group);
    dispatch_async(q, ^{
        std::vector<std::function<bool()>> ops;
        std::vector<std::pair<SnapMTLBuffer*, NSUInteger>> statusTargets;
        {
            std::lock_guard<std::mutex> lock(strongSelf->_ioMu);
            ops = std::move(strongSelf->_ops);
            statusTargets = std::move(strongSelf->_statusTargets);
        }
        MTLIOStatus final_status = MTLIOStatusComplete;
        for (const auto& op : ops) {
            if (strongSelf->_cancelled.load(std::memory_order_acquire)) {
                final_status = MTLIOStatusCancelled;
                break;
            }
            if (!op()) {
                final_status = MTLIOStatusError;
                std::lock_guard<std::mutex> lock(strongSelf->_ioMu);
                strongSelf->_ioError = [NSError errorWithDomain:MTLIOErrorDomain
                                                           code:MTLIOErrorInternal
                                                       userInfo:@{NSLocalizedDescriptionKey : @"SnapMetal IO load failed"}];
                break;
            }
        }
        for (const auto& st : statusTargets) {
            if (st.first && st.first->_buf && st.first->_buf->contents() &&
                st.second <= st.first->_buf->length &&
                sizeof(uint32_t) <= st.first->_buf->length - st.second) {
                const uint32_t s32 = static_cast<uint32_t>(final_status);
                std::memcpy(static_cast<uint8_t*>(st.first->_buf->contents()) + st.second,
                            &s32, sizeof(s32));
                [st.first snapDidModifyRange:NSMakeRange(st.second, sizeof(s32))];
            }
        }
        std::vector<MTLIOCommandBufferHandler> handlers;
        {
            std::lock_guard<std::mutex> lock(strongSelf->_ioMu);
            strongSelf->_status.store(final_status, std::memory_order_release);
            handlers = std::move(strongSelf->_handlers);
        }
        for (const auto& h : handlers) {
            if (h) h(strongSelf);
        }
        dispatch_group_leave(strongSelf->_group);
    });
}
- (void)waitUntilCompleted {
    dispatch_group_wait(_group, DISPATCH_TIME_FOREVER);
}
@end

@implementation SnapMTLIOCommandQueue
- (void)enqueueBarrier {
    if (_gcdQueue && _queueType == MTLIOCommandQueueTypeConcurrent) {
        dispatch_barrier_async(_gcdQueue, ^{});
    }
}
- (id<MTLIOCommandBuffer>)commandBuffer {
    SnapMTLIOCommandBuffer* cb = [SnapMTLIOCommandBuffer new];
    cb->_ioQueue = self;
    return cb;
}
- (id<MTLIOCommandBuffer>)commandBufferWithUnretainedReferences {
    return [self commandBuffer];
}
@end

// ---- Command Encoders & Command Buffer ----

@class SnapMTLCommandBuffer;

@interface SnapMTLEncoder : SnapMTLObject {
@public
    SnapMTLCommandBuffer* _cb;
}
- (void)endEncoding;
- (void)insertDebugSignpost:(NSString*)s;
- (void)pushDebugGroup:(NSString*)s;
- (void)popDebugGroup;
- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages beforeStages:(MTLStages)beforeStages;
@end

struct SnapResolveCopy {
    uint32_t color_index = 0;
    std::shared_ptr<snapmetal::runtime::SnapTexture> src;
    uint32_t src_level = 0;
    uint32_t src_slice = 0;
    std::shared_ptr<snapmetal::runtime::SnapTexture> dst;
    uint32_t dst_level = 0;
    uint32_t dst_slice = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    bool active = false;
};

struct SnapPassEndCounterSample {
    std::shared_ptr<snapmetal::runtime::SnapCounterSampleBuffer> csb;
    uint32_t sample_index = 0u;
};

namespace {

std::shared_ptr<snapmetal::runtime::SnapSampler> snap_sampler_with_lod_clamp(
    id<MTLSamplerState> s, float lod_min, float lod_max) {
    if (!snap_is_cls((id)s, gClsSnapSampler)) return nullptr;
    auto base = ((SnapMTLSampler*)s)->_samp;
    if (!base || !gDevice) return base;
    if (base->desc.min_lod == lod_min && base->desc.max_lod == lod_max) return base;
    snapmetal::a750::SamplerDesc sd = base->desc;
    sd.min_lod = lod_min;
    sd.max_lod = lod_max;
    auto overridden = gDevice->new_sampler(sd);
    return overridden ? overridden : base;
}

void snap_track_any_resource(const std::shared_ptr<snapmetal::runtime::SnapCommandBuffer>& cb,
                             id<MTLResource> r) {
    if (!cb || !r) return;
    if (snap_is_cls((id)r, gClsSnapBuffer)) {
        cb->track_buffer(((SnapMTLBuffer*)r)->_buf);
    } else if (snap_is_cls((id)r, gClsSnapTexture)) {
        cb->track_texture(((SnapMTLTexture*)r)->_tex);
    } else if (snap_is_cls((id)r, gClsSnapAccelerationStructure)) {
        auto as = ((SnapMTLAccelerationStructure*)r)->_as;
        if (as && as->bo) cb->track_buffer(snap_make_bo_buffer_view(as->bo, as->size));
    } else if (snap_is_cls((id)r, gClsSnapIndirectCommandBuffer)) {
        auto icb = ((SnapMTLIndirectCommandBuffer*)r)->_icb;
        if (icb && icb->bo) cb->track_buffer(snap_make_bo_buffer_view(icb->bo));
    } else if (snap_is_cls((id)r, gClsSnapVisibleFunctionTable)) {
        auto vft = ((SnapMTLVisibleFunctionTable*)r)->_vft;
        if (vft && vft->table_bo) cb->track_buffer(snap_make_bo_buffer_view(vft->table_bo));
    } else if (snap_is_cls((id)r, gClsSnapIntersectionFunctionTable)) {
        auto ift = ((SnapMTLIntersectionFunctionTable*)r)->_ift;
        if (ift && ift->table_bo) cb->track_buffer(snap_make_bo_buffer_view(ift->table_bo));
    }
}

std::shared_ptr<snapmetal::runtime::SnapTexture> snap_make_3d_plane_view(
    const std::shared_ptr<snapmetal::runtime::SnapTexture>& tex,
    uint32_t level,
    uint32_t z_plane) {
    if (!tex || level >= tex->effective_mip_levels()) return nullptr;
    const uint32_t max_depth = std::max(1u, tex->desc.depth >> level);
    if (z_plane >= max_depth) return nullptr;
    const uint64_t plane_off =
        tex->mip_offset(level, 0u) + static_cast<uint64_t>(z_plane) * tex->mip_plane_stride(level);
    if (plane_off > tex->backing_bytes()) return nullptr;
    const uint64_t new_base = static_cast<uint64_t>(tex->base_offset) + plane_off;
    if (new_base > UINT32_MAX) return nullptr;
    auto view = std::make_shared<snapmetal::runtime::SnapTexture>(*tex);
    view->parent_texture = tex;
    view->desc.texture_type = MTLTextureType2D;
    view->desc.width = tex->mip_width(level);
    view->desc.height = tex->mip_height(level);
    view->desc.depth = 1u;
    view->desc.mip_levels = 1u;
    view->desc.array_length = 1u;
    view->ubwc = false;
    view->bytes_per_row = tex->mip_pitch(level);
    view->base_offset = static_cast<uint32_t>(new_base);
    view->init_mip_layout(view->bytes_per_row);
    return view;
}

} // namespace

@interface SnapMTLRenderEncoder : SnapMTLEncoder <MTLRenderCommandEncoder> {
@public
    std::vector<SnapResolveCopy> _resolves;
    std::vector<SnapPassEndCounterSample> _endSamples;
    uint32_t _tileWidth;
    uint32_t _tileHeight;
    BOOL _isParallelChild;
    BOOL _ended;
}
@end

@interface SnapMTLComputeEncoder : SnapMTLEncoder <MTLComputeCommandEncoder> {
@public
    MTLDispatchType _dispatchType;
    std::vector<SnapPassEndCounterSample> _endSamples;
    BOOL _ended;
}
@end

@interface SnapMTLBlitEncoder : SnapMTLEncoder <MTLBlitCommandEncoder> {
@public
    std::vector<SnapPassEndCounterSample> _endSamples;
    BOOL _ended;
}
@end

@interface SnapMTLAccelStructCommandEncoder : SnapMTLEncoder <MTLAccelerationStructureCommandEncoder> {
@public
    std::vector<SnapPassEndCounterSample> _endSamples;
    BOOL _ended;
}
@end

@interface SnapMTLResourceStateCommandEncoder : SnapMTLEncoder <MTLResourceStateCommandEncoder> {
@public
    std::vector<SnapPassEndCounterSample> _endSamples;
    BOOL _ended;
}
@end

@interface SnapMTLParallelRenderCommandEncoder : SnapMTLEncoder <MTLParallelRenderCommandEncoder> {
@public
    SnapMTLRenderEncoder* _rootEncoder;
    BOOL _ended;
}
@end

@interface SnapMTLCommandQueue : SnapMTLObject <MTLCommandQueue> {
@public
    std::shared_ptr<snapmetal::runtime::SnapCommandQueue> _q;
    std::mutex _queueMu;
    NSMutableArray<SnapMTLResidencySet*>* _residencySets;
    uint32_t _gpuPriority;
    uint32_t _bgGpuPriority;
}
@property(atomic, strong) dispatch_queue_t completionQueue;
@end

@interface SnapMTLCommandBuffer : SnapMTLObject <MTLCommandBuffer> {
@public
    SnapMTLCommandQueue* _queue;
    std::shared_ptr<snapmetal::runtime::SnapCommandBuffer> _cb;
    std::mutex _errMu;
    NSError* _err;
    NSMutableDictionary* _userDictionary;
}
@property(nonatomic, strong, readonly) NSMutableDictionary* userDictionary;
@end

@implementation SnapMTLEncoder
- (void)endEncoding {}
- (void)insertDebugSignpost:(NSString*)s { (void)s; }
- (void)pushDebugGroup:(NSString*)s { (void)s; }
- (void)popDebugGroup {}
- (void)barrierAfterQueueStages:(MTLStages)afterQueueStages beforeStages:(MTLStages)beforeStages {
    (void)afterQueueStages;
    (void)beforeStages;
}
- (void)declareResource:(id<MTLResource>)r usage:(MTLResourceUsage)u stages:(MTLRenderStages)st {
    (void)r; (void)u; (void)st;
}
@end

@implementation SnapMTLRenderEncoder
- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    if (_isParallelChild) return;
    if (_cb && _cb->_cb) {
        for (const auto& es : _endSamples) {
            if (es.csb) {
                _cb->_cb->render_sample_counters_in_buffer(es.csb, es.sample_index, true);
            }
        }
        _endSamples.clear();
        (void)_cb->_cb->end_render_pass();
        bool any_resolve = false;
        for (const auto& r : _resolves) {
            if (r.active && r.src && r.dst && r.width > 0u && r.height > 0u) {
                any_resolve = true;
                break;
            }
        }
        if (any_resolve && _cb->_cb->begin_blit_pass()) {
            for (const auto& r : _resolves) {
                if (r.active && r.src && r.dst && r.width > 0u && r.height > 0u) {
                    _cb->_cb->blit_copy_texture_region(
                        r.src, r.src_slice, r.src_level, 0u, 0u, r.width, r.height,
                        r.dst, r.dst_slice, r.dst_level, 0u, 0u);
                }
            }
            (void)_cb->_cb->end_blit_pass();
        }
        _resolves.clear();
    }
}
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)state {
    if (!_cb || !_cb->_cb) return;
    if (snap_is_cls((id)state, gClsSnapRenderPipeline)) {
        SnapMTLRenderPipeline* rp = (SnapMTLRenderPipeline*)state;
        if (rp->_meshPipe) {
            _cb->_cb->render_set_mesh_pipeline(rp->_meshPipe);
        } else {
            _cb->_cb->render_set_pipeline(rp->_pipe);
        }
    } else if (snap_is_cls((id)state, gClsSnapTilePipeline)) {
        _cb->_cb->render_set_tile_pipeline(((SnapMTLTilePipeline*)state)->_pipe);
    }
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)state {
    if (!_cb || !_cb->_cb) return;
    if (snap_is_cls((id)state, gClsSnapDepthStencil)) {
        _cb->_cb->render_set_depth_stencil(((SnapMTLDepthStencil*)state)->_ds);
    } else if (state == nil) {
        _cb->_cb->render_set_depth_stencil(nullptr);
    }
}
- (void)setViewport:(MTLViewport)v {
    if (!_cb || !_cb->_cb) return;
    _cb->_cb->render_set_viewport({static_cast<float>(v.originX), static_cast<float>(v.originY),
                                     static_cast<float>(v.width), static_cast<float>(v.height),
                                     static_cast<float>(v.znear), static_cast<float>(v.zfar)});
}
- (void)setViewports:(const MTLViewport*)vs count:(NSUInteger)c {
    if (c > 1 && gDevice) gDevice->probe().hit(snapmetal::runtime::ApiHitKind::ViewportMulti);
    if (!vs || c == 0 || !_cb || !_cb->_cb) return;
    const uint32_t n = static_cast<uint32_t>(std::min<NSUInteger>(c, 16u));
    snapmetal::a750::ViewportDesc vps[16]{};
    for (uint32_t i = 0u; i < n; ++i) {
        vps[i] = {static_cast<float>(vs[i].originX), static_cast<float>(vs[i].originY),
                  static_cast<float>(vs[i].width),   static_cast<float>(vs[i].height),
                  static_cast<float>(vs[i].znear),   static_cast<float>(vs[i].zfar)};
    }
    _cb->_cb->render_set_viewports(vps, n);
}
- (void)setScissorRect:(MTLScissorRect)r {
    if (!_cb || !_cb->_cb) return;
    _cb->_cb->render_set_scissor({static_cast<uint32_t>(r.x), static_cast<uint32_t>(r.y),
                                    static_cast<uint32_t>(r.width), static_cast<uint32_t>(r.height)});
}
- (void)setScissorRects:(const MTLScissorRect*)rs count:(NSUInteger)c {
    if (c > 1 && gDevice) gDevice->probe().hit(snapmetal::runtime::ApiHitKind::ScissorMulti);
    if (!rs || c == 0 || !_cb || !_cb->_cb) return;
    const uint32_t n = static_cast<uint32_t>(std::min<NSUInteger>(c, 16u));
    snapmetal::a750::ScissorRect scs[16]{};
    for (uint32_t i = 0u; i < n; ++i) {
        scs[i] = {static_cast<uint32_t>(rs[i].x), static_cast<uint32_t>(rs[i].y),
                  static_cast<uint32_t>(rs[i].width), static_cast<uint32_t>(rs[i].height)};
    }
    _cb->_cb->render_set_scissors(scs, n);
}
- (void)setCullMode:(MTLCullMode)m {
    if (!_cb || !_cb->_cb) return;
    using CM = snapmetal::a750::CullMode;
    _cb->_cb->render_set_cull_mode(m == MTLCullModeFront ? CM::Front
                                 : m == MTLCullModeBack  ? CM::Back
                                                         : CM::None);
}
- (void)setFrontFacingWinding:(MTLWinding)w {
    if (!_cb || !_cb->_cb) return;
    using FF = snapmetal::a750::FrontFace;
    _cb->_cb->render_set_front_face(w == MTLWindingClockwise ? FF::Clockwise : FF::CounterClockwise);
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)f {
    if (f == MTLTriangleFillModeLines && gDevice) {
        gDevice->probe().hit(snapmetal::runtime::ApiHitKind::TriangleFillLines);
    }
    if (_cb && _cb->_cb) {
        _cb->_cb->render_set_triangle_fill_mode(
            (f == MTLTriangleFillModeLines) ? snapmetal::a750::FillMode::Lines
                                            : snapmetal::a750::FillMode::Fill);
    }
}
- (void)setDepthBias:(float)b slopeScale:(float)s clamp:(float)c {
    if ((b != 0.0f || s != 0.0f || c != 0.0f) && gDevice) {
        gDevice->probe().hit(snapmetal::runtime::ApiHitKind::DepthBias);
    }
    if (_cb && _cb->_cb) {
        _cb->_cb->render_set_depth_bias(b, s, c);
    }
}
- (void)setDepthTestMinBound:(float)minBound maxBound:(float)maxBound {
    (void)minBound;
    (void)maxBound;
}
- (void)setVertexAmplificationCount:(NSUInteger)count
                       viewMappings:(const MTLVertexAmplificationViewMapping*)viewMappings {
    if (!_cb || !_cb->_cb) return;
    const uint32_t cnt = static_cast<uint32_t>(std::clamp<NSUInteger>(count, 1u, 16u));
    uint32_t vp_off[16]{};
    uint32_t rt_off[16]{};
    if (viewMappings) {
        for (uint32_t i = 0u; i < cnt; ++i) {
            vp_off[i] = viewMappings[i].viewportArrayIndexOffset;
            rt_off[i] = viewMappings[i].renderTargetArrayIndexOffset;
        }
        _cb->_cb->render_set_vertex_amplification_count(cnt, vp_off, rt_off);
    } else {
        _cb->_cb->render_set_vertex_amplification_count(cnt, nullptr, nullptr);
    }
}
- (void)setLineWidth:(float)w { (void)w; }
- (void)setBlendColorRed:(float)r green:(float)g blue:(float)b alpha:(float)a {
    if ((r != 0.0f || g != 0.0f || b != 0.0f || a != 0.0f) && gDevice) {
        gDevice->probe().hit(snapmetal::runtime::ApiHitKind::BlendConstColor);
    }
    if (_cb && _cb->_cb) _cb->_cb->render_set_blend_color(r, g, b, a);
}
- (void)setStencilReferenceValue:(uint32_t)v {
    const uint8_t r = static_cast<uint8_t>(v & 0xffu);
    if (_cb && _cb->_cb) _cb->_cb->render_set_stencil_ref(r, r);
}
- (void)setStencilFrontReferenceValue:(uint32_t)f backReferenceValue:(uint32_t)b {
    if (_cb && _cb->_cb) {
        _cb->_cb->render_set_stencil_ref(static_cast<uint8_t>(f & 0xffu),
                                         static_cast<uint8_t>(b & 0xffu));
    }
}
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)m offset:(NSUInteger)o {
    if (_cb && _cb->_cb) {
        _cb->_cb->render_set_visibility_result_mode(static_cast<uint32_t>(m),
                                                    static_cast<uint64_t>(o));
    }
}
- (void)setColorAttachmentMap:(MTLLogicalToPhysicalColorAttachmentMap*)mapping { (void)mapping; }
- (NSUInteger)tileWidth { return _tileWidth ? _tileWidth : 32u; }
- (NSUInteger)tileHeight { return _tileHeight ? _tileHeight : 32u; }

- (void)setVertexBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    auto sb = snap_is_cls((id)b, gClsSnapBuffer) ? ((SnapMTLBuffer*)b)->_buf : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->render_set_vertex_buffer(static_cast<uint32_t>(i), sb, o);
}
- (void)setVertexBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i {
    if (_cb && _cb->_cb) _cb->_cb->render_set_vertex_buffer_offset(static_cast<uint32_t>(i), o);
}
- (void)setVertexBuffers:(const id<MTLBuffer> __unsafe_unretained[])b
                 offsets:(const NSUInteger[])o
               withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setVertexBuffer:b[k] offset:(o ? o[k] : 0) atIndex:r.location + k];
    }
}
- (void)setVertexBytes:(const void*)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    if (_cb && _cb->_cb) _cb->_cb->render_set_vertex_bytes(static_cast<uint32_t>(i), p, n);
}
- (void)setVertexBuffer:(id<MTLBuffer>)b
                 offset:(NSUInteger)o
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)i {
    auto sb = snap_is_cls((id)b, gClsSnapBuffer) ? ((SnapMTLBuffer*)b)->_buf : nullptr;
    const uint32_t dyn_stride =
        (stride == MTLAttributeStrideStatic) ? 0u : static_cast<uint32_t>(stride);
    if (_cb && _cb->_cb) {
        _cb->_cb->render_set_vertex_buffer(static_cast<uint32_t>(i), sb, o, dyn_stride);
    }
}
- (void)setVertexBuffers:(const id<MTLBuffer> __unsafe_unretained[])b
                 offsets:(const NSUInteger[])o
        attributeStrides:(const NSUInteger[])strides
               withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setVertexBuffer:b[k]
                       offset:(o ? o[k] : 0)
              attributeStride:(strides ? strides[k] : MTLAttributeStrideStatic)
                      atIndex:r.location + k];
    }
}
- (void)setVertexBufferOffset:(NSUInteger)o
              attributeStride:(NSUInteger)stride
                      atIndex:(NSUInteger)i {
    const uint32_t dyn_stride =
        (stride == MTLAttributeStrideStatic) ? 0u : static_cast<uint32_t>(stride);
    if (_cb && _cb->_cb) {
        _cb->_cb->render_set_vertex_buffer_offset(static_cast<uint32_t>(i), o, dyn_stride);
    }
}
- (void)setVertexBytes:(const void*)p
                length:(NSUInteger)n
       attributeStride:(NSUInteger)stride
               atIndex:(NSUInteger)i {
    const uint32_t dyn_stride =
        (stride == MTLAttributeStrideStatic) ? 0u : static_cast<uint32_t>(stride);
    if (_cb && _cb->_cb) {
        _cb->_cb->render_set_vertex_bytes(static_cast<uint32_t>(i), p, n, dyn_stride);
    }
}
- (void)setFragmentBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    auto sb = snap_is_cls((id)b, gClsSnapBuffer) ? ((SnapMTLBuffer*)b)->_buf : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->render_set_fragment_buffer(static_cast<uint32_t>(i), sb, o);
}
- (void)setFragmentBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i {
    if (_cb && _cb->_cb) _cb->_cb->render_set_fragment_buffer_offset(static_cast<uint32_t>(i), o);
}
- (void)setFragmentBuffers:(const id<MTLBuffer> __unsafe_unretained[])b
                   offsets:(const NSUInteger[])o
                 withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setFragmentBuffer:b[k] offset:(o ? o[k] : 0) atIndex:r.location + k];
    }
}
- (void)setFragmentBytes:(const void*)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    if (_cb && _cb->_cb) _cb->_cb->render_set_fragment_bytes(static_cast<uint32_t>(i), p, n);
}
- (void)setVertexTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i {
    auto st = snap_is_cls((id)t, gClsSnapTexture) ? ((SnapMTLTexture*)t)->_tex : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->render_set_vertex_texture(static_cast<uint32_t>(i), st);
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {
    auto ss = snap_is_cls((id)s, gClsSnapSampler) ? ((SnapMTLSampler*)s)->_samp : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->render_set_vertex_sampler(static_cast<uint32_t>(i), ss);
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)s
                  lodMinClamp:(float)lodMin
                  lodMaxClamp:(float)lodMax
                      atIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    _cb->_cb->render_set_vertex_sampler(static_cast<uint32_t>(i),
                                        snap_sampler_with_lod_clamp(s, lodMin, lodMax));
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])s
                  lodMinClamps:(const float[])lodMins
                  lodMaxClamps:(const float[])lodMaxs
                     withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setVertexSamplerState:s[k]
                        lodMinClamp:(lodMins ? lodMins[k] : 0.0f)
                        lodMaxClamp:(lodMaxs ? lodMaxs[k] : FLT_MAX)
                            atIndex:r.location + k];
    }
}
- (void)setVertexVisibleFunctionTable:(id<MTLVisibleFunctionTable>)ft atBufferIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    auto vft = snap_is_cls((id)ft, gClsSnapVisibleFunctionTable)
                   ? ((SnapMTLVisibleFunctionTable*)ft)->_vft
                   : nullptr;
    _cb->_cb->render_set_vertex_visible_function_table(static_cast<uint32_t>(i), vft);
}
- (void)setVertexVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained[])fts
                       withBufferRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setVertexVisibleFunctionTable:fts[k] atBufferIndex:r.location + k];
    }
}
- (void)setVertexIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)ft atBufferIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    auto ift = snap_is_cls((id)ft, gClsSnapIntersectionFunctionTable)
                   ? ((SnapMTLIntersectionFunctionTable*)ft)->_ift
                   : nullptr;
    _cb->_cb->render_set_vertex_intersection_function_table(static_cast<uint32_t>(i), ift);
}
- (void)setVertexIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> __unsafe_unretained[])fts
                            withBufferRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setVertexIntersectionFunctionTable:fts[k] atBufferIndex:r.location + k];
    }
}
- (void)setVertexAccelerationStructure:(id<MTLAccelerationStructure>)as atBufferIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    auto sas = snap_is_cls((id)as, gClsSnapAccelerationStructure)
                   ? ((SnapMTLAccelerationStructure*)as)->_as
                   : nullptr;
    _cb->_cb->render_set_vertex_acceleration_structure(static_cast<uint32_t>(i), sas);
}
- (void)setFragmentTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i {
    auto st = snap_is_cls((id)t, gClsSnapTexture) ? ((SnapMTLTexture*)t)->_tex : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->render_set_fragment_texture(static_cast<uint32_t>(i), st);
}
- (void)setFragmentTextures:(const id<MTLTexture> __unsafe_unretained[])t withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setFragmentTexture:t[k] atIndex:r.location + k];
    }
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {
    auto ss = snap_is_cls((id)s, gClsSnapSampler) ? ((SnapMTLSampler*)s)->_samp : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->render_set_fragment_sampler(static_cast<uint32_t>(i), ss);
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])s withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setFragmentSamplerState:s[k] atIndex:r.location + k];
    }
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)s
                    lodMinClamp:(float)lodMin
                    lodMaxClamp:(float)lodMax
                        atIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    _cb->_cb->render_set_fragment_sampler(static_cast<uint32_t>(i),
                                          snap_sampler_with_lod_clamp(s, lodMin, lodMax));
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])s
                    lodMinClamps:(const float[])lodMins
                    lodMaxClamps:(const float[])lodMaxs
                       withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setFragmentSamplerState:s[k]
                          lodMinClamp:(lodMins ? lodMins[k] : 0.0f)
                          lodMaxClamp:(lodMaxs ? lodMaxs[k] : FLT_MAX)
                              atIndex:r.location + k];
    }
}
- (void)setFragmentVisibleFunctionTable:(id<MTLVisibleFunctionTable>)ft atBufferIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    auto vft = snap_is_cls((id)ft, gClsSnapVisibleFunctionTable)
                   ? ((SnapMTLVisibleFunctionTable*)ft)->_vft
                   : nullptr;
    _cb->_cb->render_set_fragment_visible_function_table(static_cast<uint32_t>(i), vft);
}
- (void)setFragmentVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained[])fts
                         withBufferRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setFragmentVisibleFunctionTable:fts[k] atBufferIndex:r.location + k];
    }
}
- (void)setFragmentIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)ft atBufferIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    auto ift = snap_is_cls((id)ft, gClsSnapIntersectionFunctionTable)
                   ? ((SnapMTLIntersectionFunctionTable*)ft)->_ift
                   : nullptr;
    _cb->_cb->render_set_fragment_intersection_function_table(static_cast<uint32_t>(i), ift);
}
- (void)setFragmentIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> __unsafe_unretained[])fts
                              withBufferRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setFragmentIntersectionFunctionTable:fts[k] atBufferIndex:r.location + k];
    }
}
- (void)setFragmentAccelerationStructure:(id<MTLAccelerationStructure>)as atBufferIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    auto sas = snap_is_cls((id)as, gClsSnapAccelerationStructure)
                   ? ((SnapMTLAccelerationStructure*)as)->_as
                   : nullptr;
    _cb->_cb->render_set_fragment_acceleration_structure(static_cast<uint32_t>(i), sas);
}
- (void)setFragmentTexture:(id<MTLTexture>)t
            atTextureIndex:(NSUInteger)ti
              samplerState:(id<MTLSamplerState>)s
            atSamplerIndex:(NSUInteger)si {
    [self setFragmentTexture:t atIndex:ti];
    [self setFragmentSamplerState:s atIndex:si];
}
// ---- Object & Mesh Shader Resources + Draws (Apple7/8 / Metal 3) ----
- (void)setObjectBytes:(const void*)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    if (_cb && _cb->_cb) _cb->_cb->render_set_object_bytes(static_cast<uint32_t>(i), p, n);
}
- (void)setObjectBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    auto sb = snap_is_cls((id)b, gClsSnapBuffer) ? ((SnapMTLBuffer*)b)->_buf : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->render_set_object_buffer(static_cast<uint32_t>(i), sb, o);
}
- (void)setObjectBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i {
    if (_cb && _cb->_cb) _cb->_cb->render_set_object_buffer_offset(static_cast<uint32_t>(i), o);
}
- (void)setObjectBuffers:(const id<MTLBuffer> __unsafe_unretained[])b
                 offsets:(const NSUInteger[])o
               withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setObjectBuffer:b[k] offset:(o ? o[k] : 0) atIndex:r.location + k];
    }
}
- (void)setObjectTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i {
    auto st = snap_is_cls((id)t, gClsSnapTexture) ? ((SnapMTLTexture*)t)->_tex : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->render_set_object_texture(static_cast<uint32_t>(i), st);
}
- (void)setObjectTextures:(const id<MTLTexture> __unsafe_unretained[])t withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setObjectTexture:t[k] atIndex:r.location + k];
    }
}
- (void)setObjectSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {
    auto ss = snap_is_cls((id)s, gClsSnapSampler) ? ((SnapMTLSampler*)s)->_samp : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->render_set_object_sampler(static_cast<uint32_t>(i), ss);
}
- (void)setObjectSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])s withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setObjectSamplerState:s[k] atIndex:r.location + k];
    }
}
- (void)setObjectSamplerState:(id<MTLSamplerState>)s
                  lodMinClamp:(float)lodMin
                  lodMaxClamp:(float)lodMax
                      atIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    _cb->_cb->render_set_object_sampler(static_cast<uint32_t>(i),
                                        snap_sampler_with_lod_clamp(s, lodMin, lodMax));
}
- (void)setObjectSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])s
                  lodMinClamps:(const float[])lodMins
                  lodMaxClamps:(const float[])lodMaxs
                     withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setObjectSamplerState:s[k]
                        lodMinClamp:(lodMins ? lodMins[k] : 0.0f)
                        lodMaxClamp:(lodMaxs ? lodMaxs[k] : FLT_MAX)
                            atIndex:r.location + k];
    }
}
- (void)setObjectThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)i {
    if (_cb && _cb->_cb) {
        _cb->_cb->render_set_object_threadgroup_memory_length(static_cast<uint32_t>(length),
                                                              static_cast<uint32_t>(i));
    }
}
- (void)setMeshBytes:(const void*)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    if (_cb && _cb->_cb) _cb->_cb->render_set_mesh_bytes(static_cast<uint32_t>(i), p, n);
}
- (void)setMeshBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    auto sb = snap_is_cls((id)b, gClsSnapBuffer) ? ((SnapMTLBuffer*)b)->_buf : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->render_set_mesh_buffer(static_cast<uint32_t>(i), sb, o);
}
- (void)setMeshBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i {
    if (_cb && _cb->_cb) _cb->_cb->render_set_mesh_buffer_offset(static_cast<uint32_t>(i), o);
}
- (void)setMeshBuffers:(const id<MTLBuffer> __unsafe_unretained[])b
               offsets:(const NSUInteger[])o
             withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setMeshBuffer:b[k] offset:(o ? o[k] : 0) atIndex:r.location + k];
    }
}
- (void)setMeshTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i {
    auto st = snap_is_cls((id)t, gClsSnapTexture) ? ((SnapMTLTexture*)t)->_tex : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->render_set_mesh_texture(static_cast<uint32_t>(i), st);
}
- (void)setMeshTextures:(const id<MTLTexture> __unsafe_unretained[])t withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setMeshTexture:t[k] atIndex:r.location + k];
    }
}
- (void)setMeshSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {
    auto ss = snap_is_cls((id)s, gClsSnapSampler) ? ((SnapMTLSampler*)s)->_samp : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->render_set_mesh_sampler(static_cast<uint32_t>(i), ss);
}
- (void)setMeshSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])s withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setMeshSamplerState:s[k] atIndex:r.location + k];
    }
}
- (void)setMeshSamplerState:(id<MTLSamplerState>)s
                lodMinClamp:(float)lodMin
                lodMaxClamp:(float)lodMax
                    atIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    _cb->_cb->render_set_mesh_sampler(static_cast<uint32_t>(i),
                                      snap_sampler_with_lod_clamp(s, lodMin, lodMax));
}
- (void)setMeshSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])s
                lodMinClamps:(const float[])lodMins
                lodMaxClamps:(const float[])lodMaxs
                   withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setMeshSamplerState:s[k]
                      lodMinClamp:(lodMins ? lodMins[k] : 0.0f)
                      lodMaxClamp:(lodMaxs ? lodMaxs[k] : FLT_MAX)
                          atIndex:r.location + k];
    }
}
- (void)drawMeshThreadgroups:(MTLSize)grid
 threadsPerObjectThreadgroup:(MTLSize)objTg
   threadsPerMeshThreadgroup:(MTLSize)meshTg {
    if (!_cb || !_cb->_cb) return;
    mark_once(gMarkDraw, 0x6712u);
    _cb->_cb->render_draw_mesh_threadgroups(
        static_cast<uint32_t>(grid.width), static_cast<uint32_t>(grid.height),
        static_cast<uint32_t>(grid.depth), static_cast<uint32_t>(objTg.width),
        static_cast<uint32_t>(objTg.height), static_cast<uint32_t>(objTg.depth),
        static_cast<uint32_t>(meshTg.width), static_cast<uint32_t>(meshTg.height),
        static_cast<uint32_t>(meshTg.depth));
}
- (void)drawMeshThreads:(MTLSize)threads
threadsPerObjectThreadgroup:(MTLSize)objTg
threadsPerMeshThreadgroup:(MTLSize)meshTg {
    if (!_cb || !_cb->_cb) return;
    mark_once(gMarkDraw, 0x6712u);
    _cb->_cb->render_draw_mesh_threads(
        static_cast<uint32_t>(threads.width), static_cast<uint32_t>(threads.height),
        static_cast<uint32_t>(threads.depth), static_cast<uint32_t>(objTg.width),
        static_cast<uint32_t>(objTg.height), static_cast<uint32_t>(objTg.depth),
        static_cast<uint32_t>(meshTg.width), static_cast<uint32_t>(meshTg.height),
        static_cast<uint32_t>(meshTg.depth));
}
- (void)drawMeshThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                          indirectBufferOffset:(NSUInteger)indirectBufferOffset
                   threadsPerObjectThreadgroup:(MTLSize)objTg
                     threadsPerMeshThreadgroup:(MTLSize)meshTg {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)indirectBuffer, gClsSnapBuffer)) return;
    mark_once(gMarkDraw, 0x6712u);
    _cb->_cb->render_draw_mesh_threadgroups_indirect(
        ((SnapMTLBuffer*)indirectBuffer)->_buf, static_cast<uint64_t>(indirectBufferOffset),
        static_cast<uint32_t>(objTg.width), static_cast<uint32_t>(objTg.height),
        static_cast<uint32_t>(objTg.depth), static_cast<uint32_t>(meshTg.width),
        static_cast<uint32_t>(meshTg.height), static_cast<uint32_t>(meshTg.depth));
}

- (void)useResource:(id<MTLResource>)r usage:(MTLResourceUsage)u stages:(MTLRenderStages)s {
    (void)u; (void)s;
    if (!_cb || !_cb->_cb || !r) return;
    snap_track_any_resource(_cb->_cb, r);
}
- (void)useResources:(const id<MTLResource> __unsafe_unretained[])rs
               count:(NSUInteger)c
               usage:(MTLResourceUsage)u
              stages:(MTLRenderStages)s {
    if (!rs) return;
    for (NSUInteger i = 0; i < c; ++i) {
        [self useResource:rs[i] usage:u stages:s];
    }
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)s
                   afterStages:(MTLRenderStages)a
                  beforeStages:(MTLRenderStages)b {
    (void)s; (void)a; (void)b;
    if (gDevice) gDevice->probe().hit(snapmetal::runtime::ApiHitKind::MemoryOrTexBarrier);
    if (_cb && _cb->_cb) _cb->_cb->render_memory_barrier();
}
- (void)textureBarrier {
    if (gDevice) gDevice->probe().hit(snapmetal::runtime::ApiHitKind::MemoryOrTexBarrier);
    if (_cb && _cb->_cb) _cb->_cb->render_memory_barrier();
}
- (void)updateFence:(id<MTLFence>)f afterStages:(MTLRenderStages)s {
    (void)s;
    if (!_cb || !_cb->_cb) return;
    auto sf = snap_is_cls((id)f, gClsSnapFence) ? ((SnapMTLFence*)f)->_fence : nullptr;
    _cb->_cb->render_update_fence(sf);
}
- (void)waitForFence:(id<MTLFence>)f beforeStages:(MTLRenderStages)s {
    (void)s;
    if (!_cb || !_cb->_cb) return;
    auto sf = snap_is_cls((id)f, gClsSnapFence) ? ((SnapMTLFence*)f)->_fence : nullptr;
    _cb->_cb->render_wait_fence(sf);
}
- (void)drawPrimitives:(MTLPrimitiveType)t
           vertexStart:(NSUInteger)s
           vertexCount:(NSUInteger)n
         instanceCount:(NSUInteger)i
          baseInstance:(NSUInteger)b {
    if (!_cb || !_cb->_cb) return;
    mark_once(gMarkDraw, 0x6712u);
    _cb->_cb->render_draw(map_mtl_primitive_type(t), static_cast<uint32_t>(s),
                          static_cast<uint32_t>(n), static_cast<uint32_t>(i),
                          static_cast<uint32_t>(b));
}
- (void)drawPrimitives:(MTLPrimitiveType)t vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n instanceCount:(NSUInteger)i {
    [self drawPrimitives:t vertexStart:s vertexCount:n instanceCount:i baseInstance:0];
}
- (void)drawPrimitives:(MTLPrimitiveType)t vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n {
    [self drawPrimitives:t vertexStart:s vertexCount:n instanceCount:1 baseInstance:0];
}
- (void)drawPrimitives:(MTLPrimitiveType)t
        indirectBuffer:(id<MTLBuffer>)indirectBuffer
  indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)indirectBuffer, gClsSnapBuffer)) return;
    mark_once(gMarkDraw, 0x6712u);
    _cb->_cb->render_draw_indirect(map_mtl_primitive_type(t),
                                   ((SnapMTLBuffer*)indirectBuffer)->_buf,
                                   static_cast<uint64_t>(indirectBufferOffset));
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t
                   indexCount:(NSUInteger)n
                    indexType:(MTLIndexType)k
                  indexBuffer:(id<MTLBuffer>)b
            indexBufferOffset:(NSUInteger)o
                instanceCount:(NSUInteger)i
                   baseVertex:(NSInteger)bv
                 baseInstance:(NSUInteger)bi {
    using IT = snapmetal::a750::IndexType;
    if (!_cb || !_cb->_cb || !snap_is_cls((id)b, gClsSnapBuffer)) return;
    const IT it = (k == MTLIndexTypeUInt32) ? IT::Uint32 : IT::Uint16;
    mark_once(gMarkDraw, 0x6712u);
    _cb->_cb->render_draw_indexed(map_mtl_primitive_type(t), it, ((SnapMTLBuffer*)b)->_buf, o,
                                  static_cast<uint32_t>(n), static_cast<uint32_t>(i),
                                  static_cast<int32_t>(bv), static_cast<uint32_t>(bi));
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexCount:(NSUInteger)n indexType:(MTLIndexType)k
                  indexBuffer:(id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o instanceCount:(NSUInteger)i {
    [self drawIndexedPrimitives:t indexCount:n indexType:k indexBuffer:b indexBufferOffset:o
                  instanceCount:i baseVertex:0 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexCount:(NSUInteger)n indexType:(MTLIndexType)k
                  indexBuffer:(id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o {
    [self drawIndexedPrimitives:t indexCount:n indexType:k indexBuffer:b indexBufferOffset:o
                  instanceCount:1 baseVertex:0 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t
                    indexType:(MTLIndexType)k
                  indexBuffer:(id<MTLBuffer>)b
            indexBufferOffset:(NSUInteger)o
               indirectBuffer:(id<MTLBuffer>)indirectBuffer
         indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    using IT = snapmetal::a750::IndexType;
    if (!_cb || !_cb->_cb || !snap_is_cls((id)b, gClsSnapBuffer) ||
        !snap_is_cls((id)indirectBuffer, gClsSnapBuffer)) {
        return;
    }
    const IT it = (k == MTLIndexTypeUInt32) ? IT::Uint32 : IT::Uint16;
    mark_once(gMarkDraw, 0x6712u);
    _cb->_cb->render_draw_indexed_indirect(
        map_mtl_primitive_type(t), it, ((SnapMTLBuffer*)b)->_buf, static_cast<uint64_t>(o),
        ((SnapMTLBuffer*)indirectBuffer)->_buf, static_cast<uint64_t>(indirectBufferOffset));
}
// ---- Tessellation (Apple5+) ----
- (void)setTessellationFactorBuffer:(id<MTLBuffer>)buffer
                             offset:(NSUInteger)offset
                     instanceStride:(NSUInteger)instanceStride {
    if (!_cb || !_cb->_cb) return;
    auto sb = snap_is_cls((id)buffer, gClsSnapBuffer) ? ((SnapMTLBuffer*)buffer)->_buf : nullptr;
    _cb->_cb->render_set_tessellation_factor_buffer(sb, static_cast<uint64_t>(offset),
                                                    static_cast<uint32_t>(instanceStride));
}
- (void)setTessellationFactorScale:(float)scale {
    if (_cb && _cb->_cb) _cb->_cb->render_set_tessellation_factor_scale(scale);
}
- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
         patchStart:(NSUInteger)patchStart
         patchCount:(NSUInteger)patchCount
   patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
      instanceCount:(NSUInteger)instanceCount
       baseInstance:(NSUInteger)baseInstance {
    if (!_cb || !_cb->_cb) return;
    auto pib = snap_is_cls((id)patchIndexBuffer, gClsSnapBuffer)
                   ? ((SnapMTLBuffer*)patchIndexBuffer)->_buf
                   : nullptr;
    mark_once(gMarkDraw, 0x6712u);
    _cb->_cb->render_draw_patches(
        static_cast<uint32_t>(numberOfPatchControlPoints), static_cast<uint32_t>(patchStart),
        static_cast<uint32_t>(patchCount), pib, static_cast<uint64_t>(patchIndexBufferOffset),
        static_cast<uint32_t>(instanceCount), static_cast<uint32_t>(baseInstance));
}
- (void)drawPatches:(NSUInteger)numberOfPatchControlPoints
   patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
     indirectBuffer:(id<MTLBuffer>)indirectBuffer
indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)indirectBuffer, gClsSnapBuffer)) return;
    auto ib = ((SnapMTLBuffer*)indirectBuffer)->_buf;
    if (!ib || !ib->contents() ||
        indirectBufferOffset + sizeof(MTLDrawPatchIndirectArguments) > ib->length) {
        return;
    }
    MTLDrawPatchIndirectArguments args{};
    std::memcpy(&args, static_cast<const uint8_t*>(ib->contents()) + indirectBufferOffset,
                sizeof(args));
    [self drawPatches:numberOfPatchControlPoints
           patchStart:args.patchStart
           patchCount:args.patchCount
     patchIndexBuffer:patchIndexBuffer
patchIndexBufferOffset:patchIndexBufferOffset
        instanceCount:args.instanceCount
         baseInstance:args.baseInstance];
}
- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
                patchStart:(NSUInteger)patchStart
                patchCount:(NSUInteger)patchCount
          patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
    patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
   controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
             instanceCount:(NSUInteger)instanceCount
              baseInstance:(NSUInteger)baseInstance {
    if (!_cb || !_cb->_cb) return;
    auto pib = snap_is_cls((id)patchIndexBuffer, gClsSnapBuffer)
                   ? ((SnapMTLBuffer*)patchIndexBuffer)->_buf
                   : nullptr;
    auto cpib = snap_is_cls((id)controlPointIndexBuffer, gClsSnapBuffer)
                    ? ((SnapMTLBuffer*)controlPointIndexBuffer)->_buf
                    : nullptr;
    mark_once(gMarkDraw, 0x6712u);
    _cb->_cb->render_draw_indexed_patches(
        static_cast<uint32_t>(numberOfPatchControlPoints), static_cast<uint32_t>(patchStart),
        static_cast<uint32_t>(patchCount), pib, static_cast<uint64_t>(patchIndexBufferOffset),
        cpib, static_cast<uint64_t>(controlPointIndexBufferOffset),
        static_cast<uint32_t>(instanceCount), static_cast<uint32_t>(baseInstance));
}
- (void)drawIndexedPatches:(NSUInteger)numberOfPatchControlPoints
          patchIndexBuffer:(id<MTLBuffer>)patchIndexBuffer
    patchIndexBufferOffset:(NSUInteger)patchIndexBufferOffset
   controlPointIndexBuffer:(id<MTLBuffer>)controlPointIndexBuffer
controlPointIndexBufferOffset:(NSUInteger)controlPointIndexBufferOffset
            indirectBuffer:(id<MTLBuffer>)indirectBuffer
      indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)indirectBuffer, gClsSnapBuffer)) return;
    auto ib = ((SnapMTLBuffer*)indirectBuffer)->_buf;
    if (!ib || !ib->contents() ||
        indirectBufferOffset + sizeof(MTLDrawPatchIndirectArguments) > ib->length) {
        return;
    }
    MTLDrawPatchIndirectArguments args{};
    std::memcpy(&args, static_cast<const uint8_t*>(ib->contents()) + indirectBufferOffset,
                sizeof(args));
    [self drawIndexedPatches:numberOfPatchControlPoints
                  patchStart:args.patchStart
                  patchCount:args.patchCount
            patchIndexBuffer:patchIndexBuffer
      patchIndexBufferOffset:patchIndexBufferOffset
     controlPointIndexBuffer:controlPointIndexBuffer
controlPointIndexBufferOffset:controlPointIndexBufferOffset
               instanceCount:args.instanceCount
                baseInstance:args.baseInstance];
}
// ---- Render ICB Execution & GPU Counter Sampling ----
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb withRange:(NSRange)executionRange {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)icb, gClsSnapIndirectCommandBuffer)) return;
    mark_once(gMarkDraw, 0x6712u);
    _cb->_cb->render_execute_commands_in_buffer(((SnapMTLIndirectCommandBuffer*)icb)->_icb,
                                                static_cast<uint32_t>(executionRange.location),
                                                static_cast<uint32_t>(executionRange.length));
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb
                 indirectBuffer:(id<MTLBuffer>)indirectRangeBuffer
           indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)icb, gClsSnapIndirectCommandBuffer)) return;
    auto sicb = ((SnapMTLIndirectCommandBuffer*)icb)->_icb;
    if (!sicb) return;
    uint32_t loc = 0u;
    uint32_t len = sicb->size();
    if (snap_is_cls((id)indirectRangeBuffer, gClsSnapBuffer)) {
        auto ib = ((SnapMTLBuffer*)indirectRangeBuffer)->_buf;
        if (ib && ib->contents() &&
            indirectBufferOffset + sizeof(MTLIndirectCommandBufferExecutionRange) <= ib->length) {
            MTLIndirectCommandBufferExecutionRange r{};
            std::memcpy(&r, static_cast<const uint8_t*>(ib->contents()) + indirectBufferOffset,
                        sizeof(r));
            loc = r.location;
            len = r.length;
        }
    }
    mark_once(gMarkDraw, 0x6712u);
    _cb->_cb->render_execute_commands_in_buffer(sicb, loc, len);
}
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer
                 atSampleIndex:(NSUInteger)sampleIndex
                   withBarrier:(BOOL)barrier {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)sampleBuffer, gClsSnapCounterSampleBuffer)) return;
    _cb->_cb->render_sample_counters_in_buffer(((SnapMTLCounterSampleBuffer*)sampleBuffer)->_csb,
                                               static_cast<uint32_t>(sampleIndex),
                                               barrier ? true : false);
}

- (void)setVertexTextures:(const id<MTLTexture> __unsafe_unretained[])t withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) [self setVertexTexture:t[k] atIndex:r.location + k];
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])s withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) [self setVertexSamplerState:s[k] atIndex:r.location + k];
}
- (void)setDepthClipMode:(MTLDepthClipMode)m {
    if (_cb && _cb->_cb) _cb->_cb->render_set_depth_clip_clamp(m == MTLDepthClipModeClamp);
}
- (void)setColorStoreAction:(MTLStoreAction)a atIndex:(NSUInteger)i {
    for (auto& r : _resolves) {
        if (r.color_index == static_cast<uint32_t>(i)) {
            r.active = (a == MTLStoreActionMultisampleResolve ||
                        a == MTLStoreActionStoreAndMultisampleResolve);
        }
    }
    if (_cb && _cb->_cb) {
        using SA = snapmetal::gmem::StoreAction;
        const SA sa = (a == MTLStoreActionDontCare)
                          ? SA::DontCare
                          : ((a == MTLStoreActionStoreAndMultisampleResolve)
                                 ? SA::StoreAndMultisampleResolve
                                 : ((a == MTLStoreActionMultisampleResolve)
                                        ? SA::MultisampleResolve
                                        : SA::Store));
        _cb->_cb->render_set_color_store_action(static_cast<uint32_t>(i), sa);
    }
    if (gDevice) gDevice->probe().hit(snapmetal::runtime::ApiHitKind::StoreActionChange);
}
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)o atIndex:(NSUInteger)i { (void)o; (void)i; }
- (void)setDepthStoreAction:(MTLStoreAction)a {
    if (_cb && _cb->_cb) {
        using SA = snapmetal::gmem::StoreAction;
        const SA sa = (a == MTLStoreActionDontCare)
                          ? SA::DontCare
                          : ((a == MTLStoreActionStoreAndMultisampleResolve)
                                 ? SA::StoreAndMultisampleResolve
                                 : ((a == MTLStoreActionMultisampleResolve)
                                        ? SA::MultisampleResolve
                                        : SA::Store));
        _cb->_cb->render_set_depth_store_action(sa);
    }
    if (gDevice) gDevice->probe().hit(snapmetal::runtime::ApiHitKind::StoreActionChange);
}
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)o { (void)o; }
- (void)setStencilStoreAction:(MTLStoreAction)a {
    if (_cb && _cb->_cb) {
        using SA = snapmetal::gmem::StoreAction;
        const SA sa = (a == MTLStoreActionDontCare)
                          ? SA::DontCare
                          : ((a == MTLStoreActionStoreAndMultisampleResolve)
                                 ? SA::StoreAndMultisampleResolve
                                 : ((a == MTLStoreActionMultisampleResolve)
                                        ? SA::MultisampleResolve
                                        : SA::Store));
        _cb->_cb->render_set_stencil_store_action(sa);
    }
    if (gDevice) gDevice->probe().hit(snapmetal::runtime::ApiHitKind::StoreActionChange);
}
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)o { (void)o; }
- (void)setTileTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i {
    if (gDevice) gDevice->probe().hit(snapmetal::runtime::ApiHitKind::TileShaderCall);
    auto st = snap_is_cls((id)t, gClsSnapTexture) ? ((SnapMTLTexture*)t)->_tex : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->render_set_tile_texture(static_cast<uint32_t>(i), st);
}
- (void)setTileTextures:(const id<MTLTexture> __unsafe_unretained[])t withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setTileTexture:t[k] atIndex:r.location + k];
    }
}
- (void)setTileSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {
    auto ss = snap_is_cls((id)s, gClsSnapSampler) ? ((SnapMTLSampler*)s)->_samp : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->render_set_tile_sampler(static_cast<uint32_t>(i), ss);
}
- (void)setTileSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])s withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setTileSamplerState:s[k] atIndex:r.location + k];
    }
}
- (void)setTileSamplerState:(id<MTLSamplerState>)s
                lodMinClamp:(float)lodMin
                lodMaxClamp:(float)lodMax
                    atIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    _cb->_cb->render_set_tile_sampler(static_cast<uint32_t>(i),
                                      snap_sampler_with_lod_clamp(s, lodMin, lodMax));
}
- (void)setTileSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])s
                lodMinClamps:(const float[])lodMins
                lodMaxClamps:(const float[])lodMaxs
                   withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setTileSamplerState:s[k]
                      lodMinClamp:(lodMins ? lodMins[k] : 0.0f)
                      lodMaxClamp:(lodMaxs ? lodMaxs[k] : FLT_MAX)
                          atIndex:r.location + k];
    }
}
- (void)setTileVisibleFunctionTable:(id<MTLVisibleFunctionTable>)ft atBufferIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    auto vft = snap_is_cls((id)ft, gClsSnapVisibleFunctionTable)
                   ? ((SnapMTLVisibleFunctionTable*)ft)->_vft
                   : nullptr;
    auto bv = (vft && vft->table_bo) ? snap_make_bo_buffer_view(vft->table_bo) : nullptr;
    _cb->_cb->render_set_tile_buffer(static_cast<uint32_t>(i), bv, 0u);
}
- (void)setTileVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained[])fts
                     withBufferRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setTileVisibleFunctionTable:fts[k] atBufferIndex:r.location + k];
    }
}
- (void)setTileIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)ft atBufferIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    auto ift = snap_is_cls((id)ft, gClsSnapIntersectionFunctionTable)
                   ? ((SnapMTLIntersectionFunctionTable*)ft)->_ift
                   : nullptr;
    auto bv = (ift && ift->table_bo) ? snap_make_bo_buffer_view(ift->table_bo) : nullptr;
    _cb->_cb->render_set_tile_buffer(static_cast<uint32_t>(i), bv, 0u);
}
- (void)setTileIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> __unsafe_unretained[])fts
                          withBufferRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setTileIntersectionFunctionTable:fts[k] atBufferIndex:r.location + k];
    }
}
- (void)setTileAccelerationStructure:(id<MTLAccelerationStructure>)as atBufferIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    auto sas = snap_is_cls((id)as, gClsSnapAccelerationStructure)
                   ? ((SnapMTLAccelerationStructure*)as)->_as
                   : nullptr;
    auto bv = (sas && sas->bo) ? snap_make_bo_buffer_view(sas->bo, sas->size) : nullptr;
    _cb->_cb->render_set_tile_buffer(static_cast<uint32_t>(i), bv, 0u);
}
- (void)setTileBytes:(const void*)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    if (gDevice) gDevice->probe().hit(snapmetal::runtime::ApiHitKind::TileShaderCall);
    if (_cb && _cb->_cb) _cb->_cb->render_set_tile_bytes(static_cast<uint32_t>(i), p, n);
}
- (void)setTileBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    if (gDevice) gDevice->probe().hit(snapmetal::runtime::ApiHitKind::TileShaderCall);
    auto sb = snap_is_cls((id)b, gClsSnapBuffer) ? ((SnapMTLBuffer*)b)->_buf : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->render_set_tile_buffer(static_cast<uint32_t>(i), sb, o);
}
- (void)setTileBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i {
    if (_cb && _cb->_cb) _cb->_cb->render_set_tile_buffer_offset(static_cast<uint32_t>(i), o);
}
- (void)setTileBuffers:(const id<MTLBuffer> __unsafe_unretained[])b
               offsets:(const NSUInteger[])o
             withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setTileBuffer:b[k] offset:(o ? o[k] : 0) atIndex:r.location + k];
    }
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length offset:(NSUInteger)offset atIndex:(NSUInteger)i {
    if (_cb && _cb->_cb) {
        _cb->_cb->render_set_threadgroup_memory_length(
            static_cast<uint32_t>(length), static_cast<uint32_t>(offset), static_cast<uint32_t>(i));
    }
}
- (void)dispatchThreadsPerTile:(MTLSize)s {
    if (gDevice) gDevice->probe().hit(snapmetal::runtime::ApiHitKind::TileShaderCall);
    if (_cb && _cb->_cb) {
        _cb->_cb->render_dispatch_threads_per_tile(
            static_cast<uint32_t>(s.width), static_cast<uint32_t>(s.height), false);
    }
}
- (void)dispatchThreadsPerTile:(MTLSize)s inRegion:(MTLRegion)r {
    if (gDevice) gDevice->probe().hit(snapmetal::runtime::ApiHitKind::TileShaderCall);
    if (_cb && _cb->_cb) {
        _cb->_cb->render_dispatch_threads_per_tile(
            static_cast<uint32_t>(s.width), static_cast<uint32_t>(s.height), true,
            static_cast<uint32_t>(r.origin.x), static_cast<uint32_t>(r.origin.y),
            static_cast<uint32_t>(r.size.width), static_cast<uint32_t>(r.size.height));
    }
}
- (void)useResource:(id<MTLResource>)r usage:(MTLResourceUsage)u {
    [self useResource:r usage:u stages:(MTLRenderStageVertex | MTLRenderStageFragment)];
}
- (void)useResources:(const id<MTLResource> __unsafe_unretained[])rs
               count:(NSUInteger)c
               usage:(MTLResourceUsage)u {
    [self useResources:rs count:c usage:u stages:(MTLRenderStageVertex | MTLRenderStageFragment)];
}
- (void)useHeap:(id<MTLHeap>)h { (void)h; }
- (void)useHeap:(id<MTLHeap>)h stages:(MTLRenderStages)s { (void)h; (void)s; }
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained[])hs count:(NSUInteger)c { (void)hs; (void)c; }
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained[])hs count:(NSUInteger)c stages:(MTLRenderStages)s {
    (void)hs; (void)c; (void)s;
}
- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained[])rs
                             count:(NSUInteger)c
                       afterStages:(MTLRenderStages)a
                      beforeStages:(MTLRenderStages)b {
    (void)rs; (void)c; (void)a; (void)b;
    if (gDevice) gDevice->probe().hit(snapmetal::runtime::ApiHitKind::MemoryOrTexBarrier);
    if (_cb && _cb->_cb) _cb->_cb->render_memory_barrier();
}
- (void)useResidencySet:(id<MTLResidencySet>)rs {
    if (_cb && _cb->_cb && snap_is_cls((id)rs, gClsSnapResidencySet)) {
        _cb->_cb->use_residency_set(((SnapMTLResidencySet*)rs)->_rs);
    }
}
- (void)useResidencySets:(const id<MTLResidencySet> __unsafe_unretained[])rs count:(NSUInteger)c {
    if (!rs) return;
    for (NSUInteger i = 0; i < c; ++i) [self useResidencySet:rs[i]];
}
- (BOOL)isMemorylessRender { return NO; }
- (void)setDepthClipModeSPI:(MTLDepthClipMode)m { [self setDepthClipMode:m]; }
- (void)setVertexAmplificationMode:(NSUInteger)mode value:(NSUInteger)value {
    (void)mode;
    if (value >= 1 && value <= 2) {
        [self setVertexAmplificationCount:value viewMappings:nullptr];
    }
}
- (void)addSplitHandler:(void (^)(id<MTLRenderCommandEncoder>, NSUInteger))blk { (void)blk; }
- (void)setToolsDispatchBufferSPI:(NSUInteger)addr atIndex:(NSUInteger)idx stages:(MTLRenderStages)st {
    (void)addr; (void)idx; (void)st;
}
- (void)setObjectVisibleFunctionTable:(id<MTLVisibleFunctionTable>)ft atBufferIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    auto vft = snap_is_cls((id)ft, gClsSnapVisibleFunctionTable)
                   ? ((SnapMTLVisibleFunctionTable*)ft)->_vft
                   : nullptr;
    auto bv = (vft && vft->table_bo) ? snap_make_bo_buffer_view(vft->table_bo) : nullptr;
    _cb->_cb->render_set_object_buffer(static_cast<uint32_t>(i), bv, 0u);
}
- (void)setObjectVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained[])fts
                       withBufferRange:(NSRange)r {
    if (!fts) return;
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setObjectVisibleFunctionTable:fts[k] atBufferIndex:r.location + k];
    }
}
- (void)setMeshVisibleFunctionTable:(id<MTLVisibleFunctionTable>)ft atBufferIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    auto vft = snap_is_cls((id)ft, gClsSnapVisibleFunctionTable)
                   ? ((SnapMTLVisibleFunctionTable*)ft)->_vft
                   : nullptr;
    auto bv = (vft && vft->table_bo) ? snap_make_bo_buffer_view(vft->table_bo) : nullptr;
    _cb->_cb->render_set_mesh_buffer(static_cast<uint32_t>(i), bv, 0u);
}
- (void)setMeshVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained[])fts
                     withBufferRange:(NSRange)r {
    if (!fts) return;
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setMeshVisibleFunctionTable:fts[k] atBufferIndex:r.location + k];
    }
}
@end

@implementation SnapMTLComputeEncoder
- (MTLDispatchType)dispatchType { return _dispatchType; }
- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    if (_cb && _cb->_cb) {
        for (const auto& es : _endSamples) {
            if (es.csb) {
                _cb->_cb->compute_sample_counters_in_buffer(es.csb, es.sample_index, true);
            }
        }
        _endSamples.clear();
        (void)_cb->_cb->end_compute_pass();
    }
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    if (_cb && _cb->_cb && snap_is_cls((id)state, gClsSnapComputePipeline)) {
        _cb->_cb->compute_set_pipeline(((SnapMTLComputePipeline*)state)->_pipe);
    }
}
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    auto sb = snap_is_cls((id)b, gClsSnapBuffer) ? ((SnapMTLBuffer*)b)->_buf : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->compute_set_buffer(static_cast<uint32_t>(i), sb, o);
}
- (void)setBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i {
    if (_cb && _cb->_cb) _cb->_cb->compute_set_buffer_offset(static_cast<uint32_t>(i), o);
}
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained[])b offsets:(const NSUInteger[])o withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) [self setBuffer:b[k] offset:(o ? o[k] : 0) atIndex:r.location + k];
}
- (void)setBytes:(const void*)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    if (_cb && _cb->_cb) _cb->_cb->compute_set_bytes(static_cast<uint32_t>(i), p, n);
}
- (void)setBuffer:(id<MTLBuffer>)b
           offset:(NSUInteger)o
  attributeStride:(NSUInteger)stride
          atIndex:(NSUInteger)i {
    (void)stride;
    [self setBuffer:b offset:o atIndex:i];
}
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained[])b
           offsets:(const NSUInteger[])o
  attributeStrides:(const NSUInteger[])strides
         withRange:(NSRange)r {
    (void)strides;
    [self setBuffers:b offsets:o withRange:r];
}
- (void)setBufferOffset:(NSUInteger)o
        attributeStride:(NSUInteger)stride
                atIndex:(NSUInteger)i {
    (void)stride;
    [self setBufferOffset:o atIndex:i];
}
- (void)setBytes:(const void*)p
          length:(NSUInteger)n
 attributeStride:(NSUInteger)stride
         atIndex:(NSUInteger)i {
    (void)stride;
    [self setBytes:p length:n atIndex:i];
}
- (void)setVisibleFunctionTable:(id<MTLVisibleFunctionTable>)ft atBufferIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    auto vft = snap_is_cls((id)ft, gClsSnapVisibleFunctionTable)
                   ? ((SnapMTLVisibleFunctionTable*)ft)->_vft
                   : nullptr;
    _cb->_cb->compute_set_visible_function_table(static_cast<uint32_t>(i), vft);
}
- (void)setVisibleFunctionTables:(const id<MTLVisibleFunctionTable> __unsafe_unretained[])fts
                 withBufferRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setVisibleFunctionTable:fts[k] atBufferIndex:r.location + k];
    }
}
- (void)setIntersectionFunctionTable:(id<MTLIntersectionFunctionTable>)ft atBufferIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    auto ift = snap_is_cls((id)ft, gClsSnapIntersectionFunctionTable)
                   ? ((SnapMTLIntersectionFunctionTable*)ft)->_ift
                   : nullptr;
    _cb->_cb->compute_set_intersection_function_table(static_cast<uint32_t>(i), ift);
}
- (void)setIntersectionFunctionTables:(const id<MTLIntersectionFunctionTable> __unsafe_unretained[])fts
                      withBufferRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setIntersectionFunctionTable:fts[k] atBufferIndex:r.location + k];
    }
}
- (void)setAccelerationStructure:(id<MTLAccelerationStructure>)as atBufferIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    auto sas = snap_is_cls((id)as, gClsSnapAccelerationStructure)
                   ? ((SnapMTLAccelerationStructure*)as)->_as
                   : nullptr;
    _cb->_cb->compute_set_acceleration_structure(static_cast<uint32_t>(i), sas);
}
- (void)setTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i {
    auto st = snap_is_cls((id)t, gClsSnapTexture) ? ((SnapMTLTexture*)t)->_tex : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->compute_set_texture(static_cast<uint32_t>(i), st);
}
- (void)setTextures:(const id<MTLTexture> __unsafe_unretained[])t withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) [self setTexture:t[k] atIndex:r.location + k];
}
- (void)setSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {
    auto ss = snap_is_cls((id)s, gClsSnapSampler) ? ((SnapMTLSampler*)s)->_samp : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->compute_set_sampler(static_cast<uint32_t>(i), ss);
}
- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])s withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) [self setSamplerState:s[k] atIndex:r.location + k];
}
- (void)setSamplerState:(id<MTLSamplerState>)s
            lodMinClamp:(float)lodMin
            lodMaxClamp:(float)lodMax
                atIndex:(NSUInteger)i {
    if (!_cb || !_cb->_cb) return;
    _cb->_cb->compute_set_sampler(static_cast<uint32_t>(i),
                                  snap_sampler_with_lod_clamp(s, lodMin, lodMax));
}
- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])s
            lodMinClamps:(const float[])lodMins
            lodMaxClamps:(const float[])lodMaxs
               withRange:(NSRange)r {
    for (NSUInteger k = 0; k < r.length; ++k) {
        [self setSamplerState:s[k]
                  lodMinClamp:(lodMins ? lodMins[k] : 0.0f)
                  lodMaxClamp:(lodMaxs ? lodMaxs[k] : FLT_MAX)
                      atIndex:r.location + k];
    }
}
- (void)setThreadgroupMemoryLength:(NSUInteger)n atIndex:(NSUInteger)i {
    if (_cb && _cb->_cb) {
        _cb->_cb->compute_set_threadgroup_memory_length(static_cast<uint32_t>(n),
                                                        static_cast<uint32_t>(i));
    }
}
- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height {
    if (_cb && _cb->_cb) {
        _cb->_cb->compute_set_imageblock_width_height(static_cast<uint32_t>(width),
                                                      static_cast<uint32_t>(height));
    }
}
- (void)setStageInRegion:(MTLRegion)region {
    if (_cb && _cb->_cb) {
        _cb->_cb->compute_set_stage_in_region(
            static_cast<uint32_t>(region.origin.x), static_cast<uint32_t>(region.origin.y),
            static_cast<uint32_t>(region.origin.z), static_cast<uint32_t>(region.size.width),
            static_cast<uint32_t>(region.size.height), static_cast<uint32_t>(region.size.depth));
    }
}
- (void)setStageInRegionWithIndirectBuffer:(id<MTLBuffer>)indirectBuffer
                      indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)indirectBuffer, gClsSnapBuffer)) return;
    auto ib = ((SnapMTLBuffer*)indirectBuffer)->_buf;
    if (!ib || !ib->contents() ||
        indirectBufferOffset > ib->length ||
        sizeof(MTLStageInRegionIndirectArguments) > ib->length - indirectBufferOffset) {
        return;
    }
    MTLStageInRegionIndirectArguments args{};
    std::memcpy(&args, static_cast<const uint8_t*>(ib->contents()) + indirectBufferOffset,
                sizeof(args));
    _cb->_cb->compute_set_stage_in_region(
        args.stageInOrigin[0], args.stageInOrigin[1], args.stageInOrigin[2],
        args.stageInSize[0], args.stageInSize[1], args.stageInSize[2]);
}
- (void)useResource:(id<MTLResource>)r usage:(MTLResourceUsage)u {
    (void)u;
    if (!_cb || !_cb->_cb || !r) return;
    snap_track_any_resource(_cb->_cb, r);
}
- (void)memoryBarrierWithScope:(MTLBarrierScope)s {
    (void)s;
    if (gDevice) gDevice->probe().hit(snapmetal::runtime::ApiHitKind::MemoryOrTexBarrier);
    if (_cb && _cb->_cb) _cb->_cb->compute_memory_barrier();
}
- (void)dispatchThreadgroups:(MTLSize)tg threadsPerThreadgroup:(MTLSize)lt {
    if (!_cb || !_cb->_cb) return;
    _cb->_cb->compute_dispatch(static_cast<uint32_t>(tg.width), static_cast<uint32_t>(tg.height),
                               static_cast<uint32_t>(tg.depth), static_cast<uint32_t>(lt.width),
                               static_cast<uint32_t>(lt.height), static_cast<uint32_t>(lt.depth));
}
- (void)dispatchThreads:(MTLSize)threads threadsPerThreadgroup:(MTLSize)lt {
    if (_cb && _cb->_cb) {
        _cb->_cb->compute_dispatch_threads(
            static_cast<uint32_t>(threads.width), static_cast<uint32_t>(threads.height),
            static_cast<uint32_t>(threads.depth), static_cast<uint32_t>(lt.width),
            static_cast<uint32_t>(lt.height), static_cast<uint32_t>(lt.depth));
    }
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)b
                          indirectBufferOffset:(NSUInteger)o
                         threadsPerThreadgroup:(MTLSize)lt {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)b, gClsSnapBuffer)) return;
    _cb->_cb->compute_dispatch_indirect(((SnapMTLBuffer*)b)->_buf, static_cast<uint64_t>(o),
                                        static_cast<uint32_t>(lt.width),
                                        static_cast<uint32_t>(lt.height),
                                        static_cast<uint32_t>(lt.depth));
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb withRange:(NSRange)executionRange {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)icb, gClsSnapIndirectCommandBuffer)) return;
    _cb->_cb->compute_execute_commands_in_buffer(((SnapMTLIndirectCommandBuffer*)icb)->_icb,
                                                 static_cast<uint32_t>(executionRange.location),
                                                 static_cast<uint32_t>(executionRange.length));
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb
                 indirectBuffer:(id<MTLBuffer>)indirectRangeBuffer
           indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)icb, gClsSnapIndirectCommandBuffer)) return;
    auto sicb = ((SnapMTLIndirectCommandBuffer*)icb)->_icb;
    if (!sicb) return;
    uint32_t loc = 0u;
    uint32_t len = sicb->size();
    if (snap_is_cls((id)indirectRangeBuffer, gClsSnapBuffer)) {
        auto ib = ((SnapMTLBuffer*)indirectRangeBuffer)->_buf;
        if (ib && ib->contents() &&
            indirectBufferOffset + sizeof(MTLIndirectCommandBufferExecutionRange) <= ib->length) {
            MTLIndirectCommandBufferExecutionRange r{};
            std::memcpy(&r, static_cast<const uint8_t*>(ib->contents()) + indirectBufferOffset,
                        sizeof(r));
            loc = r.location;
            len = r.length;
        }
    }
    _cb->_cb->compute_execute_commands_in_buffer(sicb, loc, len);
}
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer
                 atSampleIndex:(NSUInteger)sampleIndex
                   withBarrier:(BOOL)barrier {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)sampleBuffer, gClsSnapCounterSampleBuffer)) return;
    _cb->_cb->compute_sample_counters_in_buffer(((SnapMTLCounterSampleBuffer*)sampleBuffer)->_csb,
                                                static_cast<uint32_t>(sampleIndex),
                                                barrier ? true : false);
}
- (void)useResources:(const id<MTLResource> __unsafe_unretained[])rs
               count:(NSUInteger)c
               usage:(MTLResourceUsage)u {
    if (!rs) return;
    for (NSUInteger i = 0; i < c; ++i) {
        [self useResource:rs[i] usage:u];
    }
}
- (void)useHeap:(id<MTLHeap>)h { (void)h; }
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained[])hs count:(NSUInteger)c { (void)hs; (void)c; }
- (void)memoryBarrierWithResources:(const id<MTLResource> __unsafe_unretained[])rs count:(NSUInteger)c {
    (void)rs; (void)c;
    if (gDevice) gDevice->probe().hit(snapmetal::runtime::ApiHitKind::MemoryOrTexBarrier);
    if (_cb && _cb->_cb) _cb->_cb->compute_memory_barrier();
}
- (void)updateFence:(id<MTLFence>)f {
    if (!_cb || !_cb->_cb) return;
    auto sf = snap_is_cls((id)f, gClsSnapFence) ? ((SnapMTLFence*)f)->_fence : nullptr;
    _cb->_cb->compute_update_fence(sf);
}
- (void)waitForFence:(id<MTLFence>)f {
    if (!_cb || !_cb->_cb) return;
    auto sf = snap_is_cls((id)f, gClsSnapFence) ? ((SnapMTLFence*)f)->_fence : nullptr;
    _cb->_cb->compute_wait_fence(sf);
}
- (void)useResidencySet:(id<MTLResidencySet>)rs {
    if (_cb && _cb->_cb && snap_is_cls((id)rs, gClsSnapResidencySet)) {
        _cb->_cb->use_residency_set(((SnapMTLResidencySet*)rs)->_rs);
    }
}
- (void)useResidencySets:(const id<MTLResidencySet> __unsafe_unretained[])rs count:(NSUInteger)c {
    if (!rs) return;
    for (NSUInteger i = 0; i < c; ++i) [self useResidencySet:rs[i]];
}
- (void)setThreadgroupDistributionMode:(NSInteger)m { (void)m; }
- (void)setThreadgroupDistributionModeWithClusterGroupIndex:(uint32_t)idx { (void)idx; }
- (void)setThreadgroupPackingDisabled:(BOOL)v { (void)v; }
- (void)setToolsDispatchBufferSPI:(NSUInteger)addr atIndex:(NSUInteger)idx { (void)addr; (void)idx; }
- (id)newKernelDebugInfo { return nil; }
@end

@implementation SnapMTLBlitEncoder
- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    if (_cb && _cb->_cb) {
        for (const auto& es : _endSamples) {
            if (es.csb) {
                _cb->_cb->blit_sample_counters_in_buffer(es.csb, es.sample_index, true);
            }
        }
        _endSamples.clear();
        (void)_cb->_cb->end_blit_pass();
    }
}
- (void)copyFromBuffer:(id<MTLBuffer>)s sourceOffset:(NSUInteger)so
              toBuffer:(id<MTLBuffer>)d destinationOffset:(NSUInteger)dOff size:(NSUInteger)n {
    if (!_cb || !_cb->_cb || ![(id)s isKindOfClass:[SnapMTLBuffer class]] ||
        ![(id)d isKindOfClass:[SnapMTLBuffer class]]) {
        return;
    }
    _cb->_cb->blit_copy_buffer(((SnapMTLBuffer*)s)->_buf, so, ((SnapMTLBuffer*)d)->_buf, dOff, n);
}
- (void)fillBuffer:(id<MTLBuffer>)b range:(NSRange)r value:(uint8_t)v {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)b, gClsSnapBuffer)) return;
    _cb->_cb->blit_fill_buffer(((SnapMTLBuffer*)b)->_buf, r.location, r.length, v);
}
- (void)copyFromTexture:(id<MTLTexture>)s toTexture:(id<MTLTexture>)d {
    if (!_cb || !_cb->_cb || ![(id)s isKindOfClass:[SnapMTLTexture class]] ||
        ![(id)d isKindOfClass:[SnapMTLTexture class]]) {
        return;
    }
    _cb->_cb->blit_copy_texture(((SnapMTLTexture*)s)->_tex, ((SnapMTLTexture*)d)->_tex);
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl
           sourceOrigin:(MTLOrigin)so sourceSize:(MTLSize)z
              toTexture:(id<MTLTexture>)d destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl
      destinationOrigin:(MTLOrigin)do_ {
    if (!_cb || !_cb->_cb || ![(id)s isKindOfClass:[SnapMTLTexture class]] ||
        ![(id)d isKindOfClass:[SnapMTLTexture class]]) {
        return;
    }
    auto st = ((SnapMTLTexture*)s)->_tex;
    auto dt = ((SnapMTLTexture*)d)->_tex;
    if (!st || !dt || z.width == 0 || z.height == 0 || z.depth == 0) return;
    if (!st->is_3d() && !dt->is_3d() && z.depth == 1u && so.z == 0u && do_.z == 0u) {
        _cb->_cb->blit_copy_texture_region(
            st, static_cast<uint32_t>(ss), static_cast<uint32_t>(sl),
            static_cast<uint32_t>(so.x), static_cast<uint32_t>(so.y),
            static_cast<uint32_t>(z.width), static_cast<uint32_t>(z.height),
            dt, static_cast<uint32_t>(ds), static_cast<uint32_t>(dl),
            static_cast<uint32_t>(do_.x), static_cast<uint32_t>(do_.y));
        return;
    }
    for (NSUInteger dz = 0; dz < z.depth; ++dz) {
        std::shared_ptr<snapmetal::runtime::SnapTexture> src_plane = st;
        uint32_t eff_ss = static_cast<uint32_t>(ss + dz);
        uint32_t eff_sl = static_cast<uint32_t>(sl);
        if (st->is_3d()) {
            src_plane = snap_make_3d_plane_view(st, static_cast<uint32_t>(sl),
                                                static_cast<uint32_t>(so.z + dz));
            if (!src_plane) continue;
            eff_ss = 0u;
            eff_sl = 0u;
        }
        std::shared_ptr<snapmetal::runtime::SnapTexture> dst_plane = dt;
        uint32_t eff_ds = static_cast<uint32_t>(ds + dz);
        uint32_t eff_dl = static_cast<uint32_t>(dl);
        if (dt->is_3d()) {
            dst_plane = snap_make_3d_plane_view(dt, static_cast<uint32_t>(dl),
                                                static_cast<uint32_t>(do_.z + dz));
            if (!dst_plane) continue;
            eff_ds = 0u;
            eff_dl = 0u;
        }
        _cb->_cb->blit_copy_texture_region(
            src_plane, eff_ss, eff_sl,
            static_cast<uint32_t>(so.x), static_cast<uint32_t>(so.y),
            static_cast<uint32_t>(z.width), static_cast<uint32_t>(z.height),
            dst_plane, eff_ds, eff_dl,
            static_cast<uint32_t>(do_.x), static_cast<uint32_t>(do_.y));
    }
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl
              toTexture:(id<MTLTexture>)d destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl
             sliceCount:(NSUInteger)sc levelCount:(NSUInteger)lc {
    if (!_cb || !_cb->_cb || ![(id)s isKindOfClass:[SnapMTLTexture class]] ||
        ![(id)d isKindOfClass:[SnapMTLTexture class]]) {
        return;
    }
    auto st = ((SnapMTLTexture*)s)->_tex;
    auto dt = ((SnapMTLTexture*)d)->_tex;
    if (!st || !dt || sc == 0 || lc == 0) return;
    for (NSUInteger li = 0; li < lc; ++li) {
        const uint32_t sl_cur = static_cast<uint32_t>(sl + li);
        const uint32_t dl_cur = static_cast<uint32_t>(dl + li);
        const uint32_t w = std::min(st->mip_width(sl_cur), dt->mip_width(dl_cur));
        const uint32_t h = std::min(st->mip_height(sl_cur), dt->mip_height(dl_cur));
        if (w == 0u || h == 0u) continue;
        if (st->is_3d() || dt->is_3d()) {
            const uint32_t sd = st->is_3d() ? std::max(1u, st->desc.depth >> sl_cur) : static_cast<uint32_t>(sc);
            const uint32_t dd = dt->is_3d() ? std::max(1u, dt->desc.depth >> dl_cur) : static_cast<uint32_t>(sc);
            const uint32_t dz_cnt = std::min(sd, dd);
            for (uint32_t dz = 0u; dz < dz_cnt; ++dz) {
                auto src_p = st->is_3d() ? snap_make_3d_plane_view(st, sl_cur, dz) : st;
                auto dst_p = dt->is_3d() ? snap_make_3d_plane_view(dt, dl_cur, dz) : dt;
                if (!src_p || !dst_p) continue;
                _cb->_cb->blit_copy_texture_region(
                    src_p, st->is_3d() ? 0u : static_cast<uint32_t>(ss + dz), st->is_3d() ? 0u : sl_cur,
                    0u, 0u, w, h,
                    dst_p, dt->is_3d() ? 0u : static_cast<uint32_t>(ds + dz), dt->is_3d() ? 0u : dl_cur,
                    0u, 0u);
            }
        } else {
            for (NSUInteger si = 0; si < sc; ++si) {
                _cb->_cb->blit_copy_texture_region(
                    st, static_cast<uint32_t>(ss + si), sl_cur, 0u, 0u, w, h,
                    dt, static_cast<uint32_t>(ds + si), dl_cur, 0u, 0u);
            }
        }
    }
}
- (void)copyFromBuffer:(id<MTLBuffer>)s sourceOffset:(NSUInteger)so
     sourceBytesPerRow:(NSUInteger)row sourceBytesPerImage:(NSUInteger)img
            sourceSize:(MTLSize)z toTexture:(id<MTLTexture>)d
      destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl
     destinationOrigin:(MTLOrigin)do_
               options:(MTLBlitOption)opt {
    if (!_cb || !_cb->_cb || ![(id)s isKindOfClass:[SnapMTLBuffer class]] ||
        ![(id)d isKindOfClass:[SnapMTLTexture class]]) {
        return;
    }
    _cb->_cb->blit_copy_buffer_to_texture(
        ((SnapMTLBuffer*)s)->_buf, static_cast<uint64_t>(so),
        static_cast<uint32_t>(row), static_cast<uint32_t>(img),
        static_cast<uint32_t>(z.width), static_cast<uint32_t>(z.height),
        static_cast<uint32_t>(z.depth ? z.depth : 1u),
        ((SnapMTLTexture*)d)->_tex, static_cast<uint32_t>(ds), static_cast<uint32_t>(dl),
        static_cast<uint32_t>(do_.x), static_cast<uint32_t>(do_.y), static_cast<uint32_t>(do_.z),
        static_cast<uint32_t>(opt));
}
- (void)copyFromBuffer:(id<MTLBuffer>)s sourceOffset:(NSUInteger)so
     sourceBytesPerRow:(NSUInteger)row sourceBytesPerImage:(NSUInteger)img
            sourceSize:(MTLSize)z toTexture:(id<MTLTexture>)d
      destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl
     destinationOrigin:(MTLOrigin)do_ {
    [self copyFromBuffer:s sourceOffset:so sourceBytesPerRow:row sourceBytesPerImage:img
              sourceSize:z toTexture:d destinationSlice:ds destinationLevel:dl
       destinationOrigin:do_ options:MTLBlitOptionNone];
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl
           sourceOrigin:(MTLOrigin)so sourceSize:(MTLSize)z
               toBuffer:(id<MTLBuffer>)d destinationOffset:(NSUInteger)do_
 destinationBytesPerRow:(NSUInteger)row destinationBytesPerImage:(NSUInteger)img
                options:(MTLBlitOption)opt {
    if (!_cb || !_cb->_cb || ![(id)s isKindOfClass:[SnapMTLTexture class]] ||
        ![(id)d isKindOfClass:[SnapMTLBuffer class]]) {
        return;
    }
    _cb->_cb->blit_copy_texture_to_buffer(
        ((SnapMTLTexture*)s)->_tex, static_cast<uint32_t>(ss), static_cast<uint32_t>(sl),
        static_cast<uint32_t>(so.x), static_cast<uint32_t>(so.y), static_cast<uint32_t>(so.z),
        static_cast<uint32_t>(z.width), static_cast<uint32_t>(z.height),
        static_cast<uint32_t>(z.depth ? z.depth : 1u),
        ((SnapMTLBuffer*)d)->_buf, static_cast<uint64_t>(do_),
        static_cast<uint32_t>(row), static_cast<uint32_t>(img),
        static_cast<uint32_t>(opt));
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl
           sourceOrigin:(MTLOrigin)so sourceSize:(MTLSize)z
               toBuffer:(id<MTLBuffer>)d destinationOffset:(NSUInteger)do_
 destinationBytesPerRow:(NSUInteger)row destinationBytesPerImage:(NSUInteger)img {
    [self copyFromTexture:s sourceSlice:ss sourceLevel:sl sourceOrigin:so sourceSize:z
                 toBuffer:d destinationOffset:do_ destinationBytesPerRow:row
      destinationBytesPerImage:img options:MTLBlitOptionNone];
}
- (void)generateMipmapsForTexture:(id<MTLTexture>)t {
    if (!_cb || !_cb->_cb || ![(id)t isKindOfClass:[SnapMTLTexture class]]) return;
    _cb->_cb->blit_generate_mipmaps(((SnapMTLTexture*)t)->_tex);
}
- (void)synchronizeResource:(id<MTLResource>)r { (void)r; }
- (void)updateFence:(id<MTLFence>)f {
    if (!_cb || !_cb->_cb) return;
    auto sf = snap_is_cls((id)f, gClsSnapFence) ? ((SnapMTLFence*)f)->_fence : nullptr;
    _cb->_cb->blit_update_fence(sf);
}
- (void)waitForFence:(id<MTLFence>)f {
    if (!_cb || !_cb->_cb) return;
    auto sf = snap_is_cls((id)f, gClsSnapFence) ? ((SnapMTLFence*)f)->_fence : nullptr;
    _cb->_cb->blit_wait_fence(sf);
}
- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)buffer withRange:(NSRange)range {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)buffer, gClsSnapIndirectCommandBuffer)) return;
    _cb->_cb->blit_reset_commands_in_buffer(((SnapMTLIndirectCommandBuffer*)buffer)->_icb,
                                            static_cast<uint32_t>(range.location),
                                            static_cast<uint32_t>(range.length));
}
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)source
                      sourceRange:(NSRange)sourceRange
                      destination:(id<MTLIndirectCommandBuffer>)destination
                 destinationIndex:(NSUInteger)destinationIndex {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)source, gClsSnapIndirectCommandBuffer) ||
        !snap_is_cls((id)destination, gClsSnapIndirectCommandBuffer)) {
        return;
    }
    _cb->_cb->blit_copy_commands_in_buffer(
        ((SnapMTLIndirectCommandBuffer*)source)->_icb, static_cast<uint32_t>(sourceRange.location),
        ((SnapMTLIndirectCommandBuffer*)destination)->_icb, static_cast<uint32_t>(destinationIndex),
        static_cast<uint32_t>(sourceRange.length));
}
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)indirectCommandBuffer
                            withRange:(NSRange)range {
    (void)range;
    if (!_cb || !_cb->_cb || !snap_is_cls((id)indirectCommandBuffer, gClsSnapIndirectCommandBuffer)) return;
    auto icb = ((SnapMTLIndirectCommandBuffer*)indirectCommandBuffer)->_icb;
    if (icb && icb->bo) _cb->_cb->track_buffer(snap_make_bo_buffer_view(icb->bo));
}
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer
                 atSampleIndex:(NSUInteger)sampleIndex
                   withBarrier:(BOOL)barrier {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)sampleBuffer, gClsSnapCounterSampleBuffer)) return;
    _cb->_cb->blit_sample_counters_in_buffer(((SnapMTLCounterSampleBuffer*)sampleBuffer)->_csb,
                                             static_cast<uint32_t>(sampleIndex),
                                             barrier ? true : false);
}
- (void)resolveCounters:(id<MTLCounterSampleBuffer>)sampleBuffer
                inRange:(NSRange)range
      destinationBuffer:(id<MTLBuffer>)destinationBuffer
      destinationOffset:(NSUInteger)destinationOffset {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)sampleBuffer, gClsSnapCounterSampleBuffer) ||
        !snap_is_cls((id)destinationBuffer, gClsSnapBuffer)) {
        return;
    }
    _cb->_cb->blit_resolve_counters(((SnapMTLCounterSampleBuffer*)sampleBuffer)->_csb,
                                    static_cast<uint32_t>(range.location),
                                    static_cast<uint32_t>(range.length),
                                    ((SnapMTLBuffer*)destinationBuffer)->_buf,
                                    static_cast<uint64_t>(destinationOffset));
}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)t { (void)t; }
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)t slice:(NSUInteger)s level:(NSUInteger)l {
    (void)t; (void)s; (void)l;
}
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)t { (void)t; }
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)t slice:(NSUInteger)s level:(NSUInteger)l {
    (void)t; (void)s; (void)l;
}
- (void)getTextureAccessCounters:(id<MTLTexture>)texture
                          region:(MTLRegion)region
                        mipLevel:(NSUInteger)mipLevel
                           slice:(NSUInteger)slice
                   resetCounters:(BOOL)resetCounters
                  countersBuffer:(id<MTLBuffer>)countersBuffer
            countersBufferOffset:(NSUInteger)countersBufferOffset {
    (void)texture; (void)region; (void)mipLevel; (void)slice; (void)resetCounters;
    (void)countersBuffer; (void)countersBufferOffset;
}
- (void)resetTextureAccessCounters:(id<MTLTexture>)texture
                            region:(MTLRegion)region
                          mipLevel:(NSUInteger)mipLevel
                             slice:(NSUInteger)slice {
    (void)texture; (void)region; (void)mipLevel; (void)slice;
}
- (void)copyFromTensor:(id<MTLTensor>)sourceTensor
          sourceOrigin:(MTLTensorExtents*)sourceOrigin
      sourceDimensions:(MTLTensorExtents*)sourceDimensions
              toTensor:(id<MTLTensor>)destinationTensor
     destinationOrigin:(MTLTensorExtents*)destinationOrigin
 destinationDimensions:(MTLTensorExtents*)destinationDimensions {
    (void)sourceTensor; (void)sourceOrigin; (void)sourceDimensions;
    (void)destinationTensor; (void)destinationOrigin; (void)destinationDimensions;
}
- (void)copyFromTensor:(id<MTLTensor>)sourceTensor
          sourceOrigin:(MTLTensorExtents*)sourceOrigin
      sourceDimensions:(MTLTensorExtents*)sourceDimensions
           sourcePlane:(MTLTensorPlaneType)sourcePlane
              toTensor:(id<MTLTensor>)destinationTensor
     destinationOrigin:(MTLTensorExtents*)destinationOrigin
 destinationDimensions:(MTLTensorExtents*)destinationDimensions
      destinationPlane:(MTLTensorPlaneType)destinationPlane {
    (void)sourceTensor; (void)sourceOrigin; (void)sourceDimensions; (void)sourcePlane;
    (void)destinationTensor; (void)destinationOrigin; (void)destinationDimensions; (void)destinationPlane;
}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range pattern4:(uint32_t)pattern {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)buffer, gClsSnapBuffer) || range.length == 0) return;
    auto sb = ((SnapMTLBuffer*)buffer)->_buf;
    if (!sb || !sb->contents() || range.location >= sb->length) return;
    const size_t n = std::min<size_t>(static_cast<size_t>(range.length),
                                      static_cast<size_t>(sb->length - range.location));
    uint8_t* dst = static_cast<uint8_t*>(sb->contents()) + range.location;
    const size_t n4 = n / 4u;
    for (size_t i = 0u; i < n4; ++i) {
        std::memcpy(dst + i * 4u, &pattern, 4u);
    }
    if (n % 4u) {
        std::memcpy(dst + n4 * 4u, &pattern, n % 4u);
    }
    [(SnapMTLBuffer*)buffer snapDidModifyRange:NSMakeRange(range.location, n)];
}
- (void)fillTexture:(id<MTLTexture>)t
              level:(NSUInteger)lvl
              slice:(NSUInteger)sl
             region:(MTLRegion)reg
              color:(MTLClearColor)c {
    (void)t; (void)lvl; (void)sl; (void)reg; (void)c;
}
- (void)fillTexture:(id<MTLTexture>)t
              level:(NSUInteger)lvl
              slice:(NSUInteger)sl
             region:(MTLRegion)reg
              color:(MTLClearColor)c
        pixelFormat:(MTLPixelFormat)pf {
    (void)t; (void)lvl; (void)sl; (void)reg; (void)c; (void)pf;
}
- (void)fillTexture:(id<MTLTexture>)t
              level:(NSUInteger)lvl
              slice:(NSUInteger)sl
             region:(MTLRegion)reg
              bytes:(const void*)bytes
             length:(NSUInteger)len {
    (void)t; (void)lvl; (void)sl; (void)reg; (void)bytes; (void)len;
}
- (void)invalidateCompressedTexture:(id<MTLTexture>)t { (void)t; }
- (void)invalidateCompressedTexture:(id<MTLTexture>)t slice:(NSUInteger)sl level:(NSUInteger)lvl {
    (void)t; (void)sl; (void)lvl;
}
- (void)optimizeContentsForTexture:(id<MTLTexture>)t
                 readAccessPattern:(NSInteger)p
                      readAccessor:(NSInteger)a {
    (void)t; (void)p; (void)a;
}
- (void)optimizeContentsForTexture:(id<MTLTexture>)t
                 readAccessPattern:(NSInteger)p
                      readAccessor:(NSInteger)a
                             slice:(NSUInteger)sl
                             level:(NSUInteger)lvl {
    (void)t; (void)p; (void)a; (void)sl; (void)lvl;
}
- (void)copyFromTexture:(id<MTLTexture>)src
            sourceSlice:(NSUInteger)srcSlice
            sourceLevel:(NSUInteger)srcLevel
           sourceOrigin:(MTLOrigin)srcOrigin
             sourceSize:(MTLSize)srcSize
              toTexture:(id<MTLTexture>)dst
       destinationSlice:(NSUInteger)dstSlice
       destinationLevel:(NSUInteger)dstLevel
      destinationOrigin:(MTLOrigin)dstOrigin
                options:(NSUInteger)options {
    (void)options;
    [self copyFromTexture:src
              sourceSlice:srcSlice
              sourceLevel:srcLevel
             sourceOrigin:srcOrigin
               sourceSize:srcSize
                toTexture:dst
         destinationSlice:dstSlice
         destinationLevel:dstLevel
        destinationOrigin:dstOrigin];
}
@end

@implementation SnapMTLAccelStructCommandEncoder
- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    if (_cb && _cb->_cb) {
        for (const auto& es : _endSamples) {
            if (es.csb) {
                _cb->_cb->accel_sample_counters_in_buffer(es.csb, es.sample_index, true);
            }
        }
        _endSamples.clear();
        (void)_cb->_cb->end_accel_struct_pass();
    }
}
- (void)buildAccelerationStructure:(id<MTLAccelerationStructure>)accelerationStructure
                        descriptor:(MTLAccelerationStructureDescriptor*)descriptor
                     scratchBuffer:(id<MTLBuffer>)scratchBuffer
               scratchBufferOffset:(NSUInteger)scratchBufferOffset {
    if (!_cb || !_cb->_cb || !descriptor ||
        !snap_is_cls((id)accelerationStructure, gClsSnapAccelerationStructure)) {
        return;
    }
    auto dst_as = ((SnapMTLAccelerationStructure*)accelerationStructure)->_as;
    auto scratch = snap_is_cls((id)scratchBuffer, gClsSnapBuffer)
                       ? ((SnapMTLBuffer*)scratchBuffer)->_buf
                       : nullptr;
    if ([descriptor isKindOfClass:[MTLPrimitiveAccelerationStructureDescriptor class]]) {
        const auto bd = build_blas_desc_from_mtl(
            (MTLPrimitiveAccelerationStructureDescriptor*)descriptor);
        (void)_cb->_cb->accel_build_blas(dst_as, bd, scratch,
                                         static_cast<uint64_t>(scratchBufferOffset));
    } else if ([descriptor isKindOfClass:[MTLInstanceAccelerationStructureDescriptor class]]) {
        const auto td = build_tlas_desc_from_mtl(
            (MTLInstanceAccelerationStructureDescriptor*)descriptor);
        (void)_cb->_cb->accel_build_tlas(dst_as, td, scratch,
                                         static_cast<uint64_t>(scratchBufferOffset));
    } else if ([descriptor isKindOfClass:[MTLIndirectInstanceAccelerationStructureDescriptor class]]) {
        const auto td = build_indirect_tlas_desc_from_mtl(
            (MTLIndirectInstanceAccelerationStructureDescriptor*)descriptor);
        (void)_cb->_cb->accel_build_tlas(dst_as, td, scratch,
                                         static_cast<uint64_t>(scratchBufferOffset));
    }
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTLAccelerationStructureDescriptor*)descriptor
                       destination:(id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(id<MTLBuffer>)scratchBuffer
               scratchBufferOffset:(NSUInteger)scratchBufferOffset {
    [self refitAccelerationStructure:sourceAccelerationStructure
                          descriptor:descriptor
                         destination:destinationAccelerationStructure
                       scratchBuffer:scratchBuffer
                 scratchBufferOffset:scratchBufferOffset
                             options:(MTLAccelerationStructureRefitOptionVertexData |
                                      MTLAccelerationStructureRefitOptionPerPrimitiveData)];
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                        descriptor:(MTLAccelerationStructureDescriptor*)descriptor
                       destination:(id<MTLAccelerationStructure>)destinationAccelerationStructure
                     scratchBuffer:(id<MTLBuffer>)scratchBuffer
               scratchBufferOffset:(NSUInteger)scratchBufferOffset
                           options:(MTLAccelerationStructureRefitOptions)options {
    (void)options;
    if (!_cb || !_cb->_cb || !descriptor ||
        !snap_is_cls((id)sourceAccelerationStructure, gClsSnapAccelerationStructure)) {
        return;
    }
    auto src_as = ((SnapMTLAccelerationStructure*)sourceAccelerationStructure)->_as;
    auto dst_as =
        (destinationAccelerationStructure &&
         snap_is_cls((id)destinationAccelerationStructure, gClsSnapAccelerationStructure))
            ? ((SnapMTLAccelerationStructure*)destinationAccelerationStructure)->_as
            : src_as;
    auto scratch = snap_is_cls((id)scratchBuffer, gClsSnapBuffer)
                       ? ((SnapMTLBuffer*)scratchBuffer)->_buf
                       : nullptr;
    if ([descriptor isKindOfClass:[MTLPrimitiveAccelerationStructureDescriptor class]]) {
        const auto bd = build_blas_desc_from_mtl(
            (MTLPrimitiveAccelerationStructureDescriptor*)descriptor);
        (void)_cb->_cb->accel_refit_blas(src_as, dst_as, bd, scratch,
                                         static_cast<uint64_t>(scratchBufferOffset));
    } else if ([descriptor isKindOfClass:[MTLInstanceAccelerationStructureDescriptor class]]) {
        const auto td = build_tlas_desc_from_mtl(
            (MTLInstanceAccelerationStructureDescriptor*)descriptor);
        (void)_cb->_cb->accel_build_tlas(dst_as, td, scratch,
                                         static_cast<uint64_t>(scratchBufferOffset));
    } else if ([descriptor isKindOfClass:[MTLIndirectInstanceAccelerationStructureDescriptor class]]) {
        const auto td = build_indirect_tlas_desc_from_mtl(
            (MTLIndirectInstanceAccelerationStructureDescriptor*)descriptor);
        (void)_cb->_cb->accel_build_tlas(dst_as, td, scratch,
                                         static_cast<uint64_t>(scratchBufferOffset));
    }
}
- (void)copyAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
          toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    if (!_cb || !_cb->_cb ||
        !snap_is_cls((id)sourceAccelerationStructure, gClsSnapAccelerationStructure) ||
        !snap_is_cls((id)destinationAccelerationStructure, gClsSnapAccelerationStructure)) {
        return;
    }
    (void)_cb->_cb->accel_copy(((SnapMTLAccelerationStructure*)sourceAccelerationStructure)->_as,
                               ((SnapMTLAccelerationStructure*)destinationAccelerationStructure)->_as);
}
- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)accelerationStructure
                                       toBuffer:(id<MTLBuffer>)buffer
                                         offset:(NSUInteger)offset {
    [self writeCompactedAccelerationStructureSize:accelerationStructure
                                         toBuffer:buffer
                                           offset:offset
                                     sizeDataType:MTLDataTypeUInt];
}
- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)accelerationStructure
                                       toBuffer:(id<MTLBuffer>)buffer
                                         offset:(NSUInteger)offset
                                   sizeDataType:(MTLDataType)sizeDataType {
    if (!_cb || !_cb->_cb ||
        !snap_is_cls((id)accelerationStructure, gClsSnapAccelerationStructure) ||
        !snap_is_cls((id)buffer, gClsSnapBuffer)) {
        return;
    }
    auto src_as = ((SnapMTLAccelerationStructure*)accelerationStructure)->_as;
    auto dst_buf = ((SnapMTLBuffer*)buffer)->_buf;
    if (!dst_buf) return;
    if (sizeDataType == MTLDataTypeUInt && offset + sizeof(uint32_t) <= dst_buf->length) {
        // Bound a 4-byte slice view so `accel_write_compacted_size` writes exactly a 32-bit uint
        // without clobbering adjacent entries in a packed compacted-size buffer!
        auto slice = std::make_shared<snapmetal::runtime::SnapBuffer>();
        slice->device = dst_buf->device;
        slice->bo = dst_buf->bo;
        slice->offset = dst_buf->offset + static_cast<uint64_t>(offset);
        slice->length = sizeof(uint32_t);
        (void)_cb->_cb->accel_write_compacted_size(src_as, slice, 0u);
    } else {
        (void)_cb->_cb->accel_write_compacted_size(src_as, dst_buf, static_cast<uint64_t>(offset));
    }
}
- (void)copyAndCompactAccelerationStructure:(id<MTLAccelerationStructure>)sourceAccelerationStructure
                    toAccelerationStructure:(id<MTLAccelerationStructure>)destinationAccelerationStructure {
    if (!_cb || !_cb->_cb ||
        !snap_is_cls((id)sourceAccelerationStructure, gClsSnapAccelerationStructure) ||
        !snap_is_cls((id)destinationAccelerationStructure, gClsSnapAccelerationStructure)) {
        return;
    }
    (void)_cb->_cb->accel_copy_and_compact(
        ((SnapMTLAccelerationStructure*)sourceAccelerationStructure)->_as,
        ((SnapMTLAccelerationStructure*)destinationAccelerationStructure)->_as);
}
- (void)updateFence:(id<MTLFence>)fence {
    if (!_cb || !_cb->_cb) return;
    auto sf = snap_is_cls((id)fence, gClsSnapFence) ? ((SnapMTLFence*)fence)->_fence : nullptr;
    _cb->_cb->accel_update_fence(sf);
}
- (void)waitForFence:(id<MTLFence>)fence {
    if (!_cb || !_cb->_cb) return;
    auto sf = snap_is_cls((id)fence, gClsSnapFence) ? ((SnapMTLFence*)fence)->_fence : nullptr;
    _cb->_cb->accel_wait_fence(sf);
}
- (void)useResource:(id<MTLResource>)resource usage:(MTLResourceUsage)usage {
    (void)usage;
    if (!_cb || !_cb->_cb || !resource) return;
    snap_track_any_resource(_cb->_cb, resource);
}
- (void)useResources:(const id<MTLResource> __nonnull[])resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage {
    if (!resources) return;
    for (NSUInteger i = 0; i < count; ++i) {
        [self useResource:resources[i] usage:usage];
    }
}
- (void)useHeap:(id<MTLHeap>)heap { (void)heap; }
- (void)useHeaps:(const id<MTLHeap> __nonnull[])heaps count:(NSUInteger)count {
    (void)heaps; (void)count;
}
- (void)sampleCountersInBuffer:(id<MTLCounterSampleBuffer>)sampleBuffer
                 atSampleIndex:(NSUInteger)sampleIndex
                   withBarrier:(BOOL)barrier {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)sampleBuffer, gClsSnapCounterSampleBuffer)) return;
    _cb->_cb->accel_sample_counters_in_buffer(((SnapMTLCounterSampleBuffer*)sampleBuffer)->_csb,
                                              static_cast<uint32_t>(sampleIndex),
                                              barrier ? true : false);
}
@end

@implementation SnapMTLResourceStateCommandEncoder
- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    for (const auto& es : _endSamples) {
        if (es.csb) es.csb->store.sample_now(es.sample_index);
    }
    _endSamples.clear();
}
- (void)updateTextureMapping:(id<MTLTexture>)texture
                        mode:(const MTLSparseTextureMappingMode)mode
                      region:(const MTLRegion)region
                    mipLevel:(const NSUInteger)mipLevel
                       slice:(const NSUInteger)slice {
    if (!snap_is_cls((id)texture, gClsSnapTexture)) return;
    SnapMTLTexture* st = (SnapMTLTexture*)texture;
    if (!st->_tex) return;
    if (!st->_tex->sparse_table) {
        st->_tex->sparse_table = std::make_shared<snapmetal::apple8::SparseTextureTable>();
        st->_tex->sparse_table->init(
            st->_tex->desc.width, st->_tex->desc.height, std::max(1u, st->_tex->desc.depth),
            st->_tex->effective_mip_levels(), st->_tex->total_slices(), st->_tex->snap_format,
            std::max(1u, st->_tex->desc.sample_count), st->_tex->is_3d());
    }
    snapmetal::apple8::Region3D tr{};
    tr.origin = {static_cast<uint32_t>(region.origin.x),
                 static_cast<uint32_t>(region.origin.y),
                 static_cast<uint32_t>(region.origin.z)};
    tr.size = {static_cast<uint32_t>(region.size.width),
               static_cast<uint32_t>(region.size.height),
               static_cast<uint32_t>(region.size.depth ? region.size.depth : 1u)};
    if (mode == MTLSparseTextureMappingModeMap) {
        const uint64_t heap_id =
            st->_parentHeap ? reinterpret_cast<uint64_t>((__bridge const void*)st->_parentHeap) : 1ull;
        const uint64_t base_va = (st->_tex->bo && st->_tex->bo->gpu_va) ? st->_tex->bo->gpu_va : 0ull;
        st->_tex->sparse_table->map_tile_region(static_cast<uint32_t>(mipLevel),
                                                static_cast<uint32_t>(slice), tr, heap_id,
                                                static_cast<uint64_t>(st->_heapOffset), base_va);
    } else {
        st->_tex->sparse_table->unmap_tile_region(static_cast<uint32_t>(mipLevel),
                                                  static_cast<uint32_t>(slice), tr);
    }
}
- (void)updateTextureMappings:(id<MTLTexture>)texture
                         mode:(const MTLSparseTextureMappingMode)mode
                      regions:(const MTLRegion[])regions
                    mipLevels:(const NSUInteger[])mipLevels
                       slices:(const NSUInteger[])slices
                   numRegions:(NSUInteger)numRegions {
    if (!regions || !mipLevels || !slices) return;
    for (NSUInteger i = 0; i < numRegions; ++i) {
        [self updateTextureMapping:texture
                              mode:mode
                            region:regions[i]
                          mipLevel:mipLevels[i]
                             slice:slices[i]];
    }
}
- (void)updateTextureMapping:(id<MTLTexture>)texture
                        mode:(const MTLSparseTextureMappingMode)mode
              indirectBuffer:(id<MTLBuffer>)indirectBuffer
        indirectBufferOffset:(NSUInteger)indirectBufferOffset {
    if (!snap_is_cls((id)indirectBuffer, gClsSnapBuffer)) return;
    auto ib = ((SnapMTLBuffer*)indirectBuffer)->_buf;
    if (!ib || !ib->contents() || indirectBufferOffset + sizeof(uint32_t) > ib->length) return;
    const uint8_t* p = static_cast<const uint8_t*>(ib->contents()) + indirectBufferOffset;
    uint32_t numMappings = 0u;
    std::memcpy(&numMappings, p, sizeof(uint32_t));
    const size_t avail = (ib->length - indirectBufferOffset - sizeof(uint32_t)) /
                         sizeof(MTLMapIndirectArguments);
    const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(numMappings, avail));
    for (uint32_t i = 0u; i < cnt; ++i) {
        MTLMapIndirectArguments a{};
        std::memcpy(&a, p + sizeof(uint32_t) + static_cast<size_t>(i) * sizeof(a), sizeof(a));
        const MTLRegion reg = MTLRegionMake3D(a.regionOriginX, a.regionOriginY, a.regionOriginZ,
                                              a.regionSizeWidth, a.regionSizeHeight,
                                              a.regionSizeDepth ? a.regionSizeDepth : 1u);
        [self updateTextureMapping:texture
                              mode:mode
                            region:reg
                          mipLevel:a.mipMapLevel
                             slice:a.sliceId];
    }
}
- (void)moveTextureMappingsFromTexture:(id<MTLTexture>)sourceTexture
                           sourceSlice:(NSUInteger)sourceSlice
                           sourceLevel:(NSUInteger)sourceLevel
                          sourceOrigin:(MTLOrigin)sourceOrigin
                            sourceSize:(MTLSize)sourceSize
                             toTexture:(id<MTLTexture>)destinationTexture
                      destinationSlice:(NSUInteger)destinationSlice
                      destinationLevel:(NSUInteger)destinationLevel
                     destinationOrigin:(MTLOrigin)destinationOrigin {
    if (!snap_is_cls((id)sourceTexture, gClsSnapTexture) ||
        !snap_is_cls((id)destinationTexture, gClsSnapTexture)) {
        return;
    }
    SnapMTLTexture* src = (SnapMTLTexture*)sourceTexture;
    SnapMTLTexture* dst = (SnapMTLTexture*)destinationTexture;
    if (!src->_tex || !dst->_tex || !src->_tex->sparse_table) return;
    if (!dst->_tex->sparse_table) {
        dst->_tex->sparse_table = std::make_shared<snapmetal::apple8::SparseTextureTable>();
        dst->_tex->sparse_table->init(
            dst->_tex->desc.width, dst->_tex->desc.height, std::max(1u, dst->_tex->desc.depth),
            dst->_tex->effective_mip_levels(), dst->_tex->total_slices(), dst->_tex->snap_format,
            std::max(1u, dst->_tex->desc.sample_count), dst->_tex->is_3d());
    }
    const NSUInteger depth = sourceSize.depth ? sourceSize.depth : 1u;
    for (NSUInteger z = 0; z < depth; ++z) {
        for (NSUInteger y = 0; y < sourceSize.height; ++y) {
            for (NSUInteger x = 0; x < sourceSize.width; ++x) {
                const auto tm = src->_tex->sparse_table->lookup_tile(
                    static_cast<uint32_t>(sourceLevel), static_cast<uint32_t>(sourceSlice),
                    static_cast<uint32_t>(sourceOrigin.x + x),
                    static_cast<uint32_t>(sourceOrigin.y + y),
                    static_cast<uint32_t>(sourceOrigin.z + z));
                if (!tm.mapped) continue;
                const auto existing_dst = dst->_tex->sparse_table->lookup_tile(
                    static_cast<uint32_t>(destinationLevel),
                    static_cast<uint32_t>(destinationSlice),
                    static_cast<uint32_t>(destinationOrigin.x + x),
                    static_cast<uint32_t>(destinationOrigin.y + y),
                    static_cast<uint32_t>(destinationOrigin.z + z));
                if (existing_dst.mapped) continue;
                snapmetal::apple8::Region3D dr{
                    {static_cast<uint32_t>(destinationOrigin.x + x),
                     static_cast<uint32_t>(destinationOrigin.y + y),
                     static_cast<uint32_t>(destinationOrigin.z + z)},
                    {1u, 1u, 1u}};
                dst->_tex->sparse_table->map_tile_region(
                    static_cast<uint32_t>(destinationLevel),
                    static_cast<uint32_t>(destinationSlice), dr, tm.heap_id, tm.heap_offset,
                    tm.gpu_va);
                snapmetal::apple8::Region3D sr{
                    {static_cast<uint32_t>(sourceOrigin.x + x),
                     static_cast<uint32_t>(sourceOrigin.y + y),
                     static_cast<uint32_t>(sourceOrigin.z + z)},
                    {1u, 1u, 1u}};
                src->_tex->sparse_table->unmap_tile_region(
                    static_cast<uint32_t>(sourceLevel), static_cast<uint32_t>(sourceSlice), sr);
            }
        }
    }
}
- (void)updateFence:(id<MTLFence>)fence { (void)fence; }
- (void)waitForFence:(id<MTLFence>)fence { (void)fence; }
@end

@implementation SnapMTLParallelRenderCommandEncoder
- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    if (_rootEncoder) {
        [_rootEncoder endEncoding];
        _rootEncoder = nil;
    }
}
- (id<MTLRenderCommandEncoder>)renderCommandEncoder {
    if (!_rootEncoder || _ended) return nil;
    SnapMTLRenderEncoder* child = [SnapMTLRenderEncoder new];
    child->_cb = _rootEncoder->_cb;
    child->_tileWidth = _rootEncoder->_tileWidth;
    child->_tileHeight = _rootEncoder->_tileHeight;
    child->_isParallelChild = YES;
    return (id<MTLRenderCommandEncoder>)child;
}
- (void)setColorStoreAction:(MTLStoreAction)storeAction atIndex:(NSUInteger)colorAttachmentIndex {
    [_rootEncoder setColorStoreAction:storeAction atIndex:colorAttachmentIndex];
}
- (void)setDepthStoreAction:(MTLStoreAction)storeAction {
    [_rootEncoder setDepthStoreAction:storeAction];
}
- (void)setStencilStoreAction:(MTLStoreAction)storeAction {
    [_rootEncoder setStencilStoreAction:storeAction];
}
- (void)setColorStoreActionOptions:(MTLStoreActionOptions)storeActionOptions
                           atIndex:(NSUInteger)colorAttachmentIndex {
    [_rootEncoder setColorStoreActionOptions:storeActionOptions atIndex:colorAttachmentIndex];
}
- (void)setDepthStoreActionOptions:(MTLStoreActionOptions)storeActionOptions {
    [_rootEncoder setDepthStoreActionOptions:storeActionOptions];
}
- (void)setStencilStoreActionOptions:(MTLStoreActionOptions)storeActionOptions {
    [_rootEncoder setStencilStoreActionOptions:storeActionOptions];
}
@end

@implementation SnapMTLCommandBuffer
- (instancetype)init {
    self = [super init];
    if (self) _userDictionary = [NSMutableDictionary dictionary];
    return self;
}
- (NSMutableDictionary*)userDictionary {
    if (!_userDictionary) _userDictionary = [NSMutableDictionary dictionary];
    return _userDictionary;
}
- (uint64_t)protectionOptions { return 0; }
- (id<MTLCommandQueue>)commandQueue { return (id<MTLCommandQueue>)_queue; }
- (BOOL)retainedReferences { return YES; }
- (MTLCommandBufferStatus)status {
    if (!_cb) return MTLCommandBufferStatusError;
    switch (_cb->status()) {
    case 2: return MTLCommandBufferStatusCommitted;
    case 3: return MTLCommandBufferStatusScheduled;
    case 4: return MTLCommandBufferStatusCompleted;
    case 5: return MTLCommandBufferStatusError;
    default: return MTLCommandBufferStatusNotEnqueued;
    }
}
- (NSError*)error {
    std::lock_guard<std::mutex> lock(_errMu);
    if (!_err && _cb && _cb->status() == 5u) {
        const std::string msg = _cb->error_message();
        _err = make_mtl_error(msg.empty()
                                  ? @"SnapMetal command buffer execution failed"
                                  : [NSString stringWithUTF8String:msg.c_str()]);
    }
    return _err;
}
- (CFTimeInterval)kernelStartTime { return _cb ? _cb->kernel_start_time() : 0.0; }
- (CFTimeInterval)kernelEndTime { return _cb ? _cb->kernel_end_time() : 0.0; }
- (CFTimeInterval)GPUStartTime { return _cb ? _cb->gpu_start_time() : 0.0; }
- (CFTimeInterval)GPUEndTime { return _cb ? _cb->gpu_end_time() : 0.0; }
- (void)setProtectionOptions:(uint64_t)options { (void)options; }
- (void)enqueue {}
- (void)pushDebugGroup:(NSString*)s { (void)s; }
- (void)popDebugGroup {}
- (void)encodeCacheHintTag:(uint64_t)t resourceGroups:(const id __unsafe_unretained[])g count:(NSUInteger)c {
    (void)t; (void)g; (void)c;
}
- (void)encodeCacheHintFinalize:(uint64_t)t resourceGroups:(const id __unsafe_unretained[])g count:(NSUInteger)c {
    (void)t; (void)g; (void)c;
}
- (void)addScheduledHandler:(MTLCommandBufferHandler)block {
    if (!block || !_cb) return;
    MTLCommandBufferHandler copy = [block copy];
    if (_cb->status() >= 2u) {
        SnapMTLCommandBuffer* strongSelf = self;
        _cb->add_scheduled_handler([copy, strongSelf]() {
            copy((id<MTLCommandBuffer>)strongSelf);
        });
    } else {
        __weak SnapMTLCommandBuffer* wself = self;
        _cb->add_scheduled_handler([copy, wself]() {
            SnapMTLCommandBuffer* s = wself;
            if (s) copy((id<MTLCommandBuffer>)s);
        });
    }
}
- (void)addCompletedHandler:(MTLCommandBufferHandler)block {
    if (!block || !_cb) return;
    MTLCommandBufferHandler copy = [block copy];
    dispatch_queue_t cq = _queue ? _queue.completionQueue : nil;
    if (_cb->status() >= 2u) {
        SnapMTLCommandBuffer* strongSelf = self;
        _cb->add_completed_handler([copy, strongSelf, cq]() {
            if (cq) {
                dispatch_async(cq, ^{ copy((id<MTLCommandBuffer>)strongSelf); });
            } else {
                copy((id<MTLCommandBuffer>)strongSelf);
            }
        });
    } else {
        __weak SnapMTLCommandBuffer* wself = self;
        _cb->add_completed_handler([copy, wself, cq]() {
            SnapMTLCommandBuffer* s = wself;
            if (!s) return;
            if (cq) {
                dispatch_async(cq, ^{ copy((id<MTLCommandBuffer>)s); });
            } else {
                copy((id<MTLCommandBuffer>)s);
            }
        });
    }
}
- (void)presentDrawable:(id<MTLDrawable>)drawable {
    [self addCompletedHandler:^(__unused id<MTLCommandBuffer> cb) { [drawable present]; }];
}
- (void)presentDrawable:(id<MTLDrawable>)drawable atTime:(CFTimeInterval)time {
    [self addCompletedHandler:^(__unused id<MTLCommandBuffer> cb) { [drawable presentAtTime:time]; }];
}
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    if (!_cb) return;
    if (auto ev = snap_shared_event_from_objc((id)event)) {
        _cb->encode_signal_event(std::move(ev), value);
    }
}
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    if (!_cb) return;
    if (auto ev = snap_shared_event_from_objc((id)event)) {
        _cb->encode_wait_event(std::move(ev), value);
    }
}
- (id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor*)d {
    if (!_cb || !d) return nil;
    snapmetal::runtime::RenderPassBeginDesc rp{};
    if ([d respondsToSelector:@selector(tileWidth)]) {
        rp.tile_width = static_cast<uint32_t>(d.tileWidth);
    }
    if ([d respondsToSelector:@selector(tileHeight)]) {
        rp.tile_height = static_cast<uint32_t>(d.tileHeight);
    }
    if ([d respondsToSelector:@selector(imageblockSampleLength)]) {
        rp.imageblock_sample_length = static_cast<uint32_t>(d.imageblockSampleLength);
    }
    if ([d respondsToSelector:@selector(threadgroupMemoryLength)]) {
        rp.threadgroup_memory_length = static_cast<uint32_t>(d.threadgroupMemoryLength);
    }
    if ([d respondsToSelector:@selector(renderTargetArrayLength)] && d.renderTargetArrayLength > 0) {
        rp.render_target_array_length = static_cast<uint32_t>(d.renderTargetArrayLength);
    }
    if (d.visibilityResultBuffer && snap_is_cls((id)d.visibilityResultBuffer, gClsSnapBuffer)) {
        rp.visibility_result_buffer = ((SnapMTLBuffer*)d.visibilityResultBuffer)->_buf;
    }
    if ([d respondsToSelector:@selector(rasterizationRateMap)] && d.rasterizationRateMap &&
        snap_is_cls((id)d.rasterizationRateMap, gClsSnapRasterizationRateMap)) {
        rp.rasterization_rate_map = ((SnapMTLRasterizationRateMap*)d.rasterizationRateMap)->_rrm;
    }
    if ([d respondsToSelector:@selector(getSamplePositions:count:)]) {
        // Apple's MTLRenderPassDescriptorInternal asserts (SIGABRT) if count > maxCustomSamplePositions (4)
        // or if count != configured sample count. Always query count=0 first per Metal spec!
        const NSUInteger nsp = [d getSamplePositions:nullptr count:0];
        if (nsp > 0 && nsp <= 8) {
            MTLSamplePosition sp[8]{};
            const NSUInteger got = [d getSamplePositions:sp count:nsp];
            if (got > 0 && got <= 8) {
                rp.sample_positions.resize(static_cast<size_t>(got));
                for (NSUInteger i = 0; i < got; ++i) {
                    rp.sample_positions[i] = {sp[i].x, sp[i].y};
                }
            }
        }
    }
    // Metal specification (MTLRenderPassDescriptor): effective render area is the MINIMUM
    // across all active attachments' targeted mip levels, further clamped by explicit
    // renderTargetWidth / renderTargetHeight when > 0.
    auto shrink_rt_dims = [&](uint32_t w, uint32_t h) noexcept {
        if (w > 0u) rp.width = (rp.width == 0u) ? w : std::min(rp.width, w);
        if (h > 0u) rp.height = (rp.height == 0u) ? h : std::min(rp.height, h);
    };
    std::vector<SnapResolveCopy> resolves;
    for (NSUInteger i = 0; i < 8; ++i) {
        MTLRenderPassColorAttachmentDescriptor* ca = d.colorAttachments[i];
        if (!ca) continue;
        std::shared_ptr<snapmetal::runtime::SnapTexture> tex =
            snap_is_cls((id)ca.texture, gClsSnapTexture)
                ? ((SnapMTLTexture*)ca.texture)->_tex
                : nullptr;
        std::shared_ptr<snapmetal::runtime::SnapTexture> rtex =
            snap_is_cls((id)ca.resolveTexture, gClsSnapTexture)
                ? ((SnapMTLTexture*)ca.resolveTexture)->_tex
                : nullptr;
        if (!tex && !rtex) continue;
        const MTLStoreAction sa = ca.storeAction;
        const MTLLoadAction la = ca.loadAction;
        const bool is_hw_msaa = (tex != nullptr && tex->desc.sample_count > 1u);
        // Hardware MSAA 2x/4x resolves directly inside on-chip GMEM -> DRAM resolve target!
        // Only collapse 1x single-sample resolve targets directly when not MSAA.
        const bool direct_resolve =
            !is_hw_msaa && (rtex != nullptr) &&
            (!tex || (sa == MTLStoreActionMultisampleResolve && la != MTLLoadActionLoad &&
                      tex->desc.width == rtex->desc.width &&
                      tex->desc.height == rtex->desc.height &&
                      tex->snap_format == rtex->snap_format));
        std::shared_ptr<snapmetal::runtime::SnapTexture> target_tex = direct_resolve ? rtex : tex;
        const uint32_t clvl =
            static_cast<uint32_t>(direct_resolve ? ca.resolveLevel : ca.level);
        const uint32_t csl =
            static_cast<uint32_t>(direct_resolve ? ca.resolveSlice : ca.slice);
        const uint32_t cdp =
            static_cast<uint32_t>(direct_resolve ? ca.resolveDepthPlane : ca.depthPlane);
        if (!target_tex) continue;
        shrink_rt_dims(target_tex->mip_width(clvl), target_tex->mip_height(clvl));
        rp.colors[i].texture = target_tex;
        rp.colors[i].level = clvl;
        rp.colors[i].slice = csl;
        rp.colors[i].depth_plane = cdp;
        rp.colors[i].load = (la == MTLLoadActionClear) ? snapmetal::gmem::LoadAction::Clear
                          : (la == MTLLoadActionLoad)  ? snapmetal::gmem::LoadAction::Load
                                                       : snapmetal::gmem::LoadAction::DontCare;
        if (is_hw_msaa && rtex &&
            (sa == MTLStoreActionMultisampleResolve ||
             sa == MTLStoreActionStoreAndMultisampleResolve ||
             sa == MTLStoreActionUnknown)) {
            const uint32_t rlvl = static_cast<uint32_t>(ca.resolveLevel);
            shrink_rt_dims(rtex->mip_width(rlvl), rtex->mip_height(rlvl));
            rp.colors[i].resolve_texture = rtex;
            rp.colors[i].resolve_level = rlvl;
            rp.colors[i].resolve_slice = static_cast<uint32_t>(ca.resolveSlice);
            rp.colors[i].resolve_depth_plane = static_cast<uint32_t>(ca.resolveDepthPlane);
            rp.colors[i].store = (sa == MTLStoreActionUnknown)
                                     ? snapmetal::gmem::StoreAction::DontCare
                                     : ((sa == MTLStoreActionStoreAndMultisampleResolve)
                                            ? snapmetal::gmem::StoreAction::StoreAndMultisampleResolve
                                            : snapmetal::gmem::StoreAction::MultisampleResolve);
        } else {
            rp.colors[i].store = (sa == MTLStoreActionDontCare) ? snapmetal::gmem::StoreAction::DontCare
                                                                : snapmetal::gmem::StoreAction::Store;
        }
        rp.colors[i].clear_rgba[0] = static_cast<float>(ca.clearColor.red);
        rp.colors[i].clear_rgba[1] = static_cast<float>(ca.clearColor.green);
        rp.colors[i].clear_rgba[2] = static_cast<float>(ca.clearColor.blue);
        rp.colors[i].clear_rgba[3] = static_cast<float>(ca.clearColor.alpha);

        if (!is_hw_msaa && !direct_resolve && tex && rtex &&
            (sa == MTLStoreActionMultisampleResolve ||
             sa == MTLStoreActionStoreAndMultisampleResolve ||
             sa == MTLStoreActionUnknown)) {
            SnapResolveCopy rc{};
            rc.color_index = static_cast<uint32_t>(i);
            rc.src = tex;
            rc.src_level = static_cast<uint32_t>(ca.level);
            rc.src_slice = static_cast<uint32_t>(ca.slice);
            rc.dst = rtex;
            rc.dst_level = static_cast<uint32_t>(ca.resolveLevel);
            rc.dst_slice = static_cast<uint32_t>(ca.resolveSlice);
            rc.width = std::min(tex->mip_width(rc.src_level), rtex->mip_width(rc.dst_level));
            rc.height = std::min(tex->mip_height(rc.src_level), rtex->mip_height(rc.dst_level));
            rc.active = (sa != MTLStoreActionUnknown);
            resolves.push_back(std::move(rc));
        }
    }
    if (d.depthAttachment && snap_is_cls((id)d.depthAttachment.texture, gClsSnapTexture)) {
        auto dtex = ((SnapMTLTexture*)d.depthAttachment.texture)->_tex;
        auto drtex = snap_is_cls((id)d.depthAttachment.resolveTexture, gClsSnapTexture)
                         ? ((SnapMTLTexture*)d.depthAttachment.resolveTexture)->_tex
                         : nullptr;
        if (dtex) {
            const uint32_t dlvl = static_cast<uint32_t>(d.depthAttachment.level);
            const uint32_t dsl = static_cast<uint32_t>(d.depthAttachment.slice);
            shrink_rt_dims(dtex->mip_width(dlvl), dtex->mip_height(dlvl));
            rp.depth.texture = dtex;
            rp.depth.level = dlvl;
            rp.depth.slice = dsl;
            rp.depth.depth_plane = static_cast<uint32_t>(d.depthAttachment.depthPlane);
            rp.depth.load = (d.depthAttachment.loadAction == MTLLoadActionClear)
                              ? snapmetal::gmem::LoadAction::Clear
                            : (d.depthAttachment.loadAction == MTLLoadActionLoad)
                              ? snapmetal::gmem::LoadAction::Load
                              : snapmetal::gmem::LoadAction::DontCare;
            const MTLStoreAction dsa = d.depthAttachment.storeAction;
            if (drtex && (dsa == MTLStoreActionMultisampleResolve ||
                          dsa == MTLStoreActionStoreAndMultisampleResolve ||
                          dsa == MTLStoreActionUnknown)) {
                rp.depth.resolve_texture = drtex;
                rp.depth.resolve_level = static_cast<uint32_t>(d.depthAttachment.resolveLevel);
                rp.depth.resolve_slice = static_cast<uint32_t>(d.depthAttachment.resolveSlice);
                rp.depth.resolve_depth_plane = static_cast<uint32_t>(d.depthAttachment.resolveDepthPlane);
                rp.depth.store = (dsa == MTLStoreActionUnknown)
                                     ? snapmetal::gmem::StoreAction::DontCare
                                     : ((dsa == MTLStoreActionStoreAndMultisampleResolve)
                                            ? snapmetal::gmem::StoreAction::StoreAndMultisampleResolve
                                            : snapmetal::gmem::StoreAction::MultisampleResolve);
            } else {
                rp.depth.store = (dsa == MTLStoreActionDontCare)
                                     ? snapmetal::gmem::StoreAction::DontCare
                                     : snapmetal::gmem::StoreAction::Store;
            }
            rp.depth.clear_rgba[0] = static_cast<float>(d.depthAttachment.clearDepth);
        }
    }
    if (d.stencilAttachment && snap_is_cls((id)d.stencilAttachment.texture, gClsSnapTexture)) {
        auto stex = ((SnapMTLTexture*)d.stencilAttachment.texture)->_tex;
        auto srtex = snap_is_cls((id)d.stencilAttachment.resolveTexture, gClsSnapTexture)
                         ? ((SnapMTLTexture*)d.stencilAttachment.resolveTexture)->_tex
                         : nullptr;
        if (stex) {
            const uint32_t slvl = static_cast<uint32_t>(d.stencilAttachment.level);
            const uint32_t ssl = static_cast<uint32_t>(d.stencilAttachment.slice);
            shrink_rt_dims(stex->mip_width(slvl), stex->mip_height(slvl));
            rp.stencil.texture = stex;
            rp.stencil.level = slvl;
            rp.stencil.slice = ssl;
            rp.stencil.depth_plane = static_cast<uint32_t>(d.stencilAttachment.depthPlane);
            rp.stencil.load = (d.stencilAttachment.loadAction == MTLLoadActionClear)
                                ? snapmetal::gmem::LoadAction::Clear
                              : (d.stencilAttachment.loadAction == MTLLoadActionLoad)
                                ? snapmetal::gmem::LoadAction::Load
                                : snapmetal::gmem::LoadAction::DontCare;
            const MTLStoreAction ssa = d.stencilAttachment.storeAction;
            if (srtex && (ssa == MTLStoreActionMultisampleResolve ||
                          ssa == MTLStoreActionStoreAndMultisampleResolve ||
                          ssa == MTLStoreActionUnknown)) {
                rp.stencil.resolve_texture = srtex;
                rp.stencil.resolve_level = static_cast<uint32_t>(d.stencilAttachment.resolveLevel);
                rp.stencil.resolve_slice = static_cast<uint32_t>(d.stencilAttachment.resolveSlice);
                rp.stencil.resolve_depth_plane = static_cast<uint32_t>(d.stencilAttachment.resolveDepthPlane);
                rp.stencil.store = (ssa == MTLStoreActionUnknown)
                                       ? snapmetal::gmem::StoreAction::DontCare
                                       : ((ssa == MTLStoreActionStoreAndMultisampleResolve)
                                              ? snapmetal::gmem::StoreAction::StoreAndMultisampleResolve
                                              : snapmetal::gmem::StoreAction::MultisampleResolve);
            } else {
                rp.stencil.store = (ssa == MTLStoreActionDontCare)
                                       ? snapmetal::gmem::StoreAction::DontCare
                                       : snapmetal::gmem::StoreAction::Store;
            }
            rp.stencil.clear_stencil = static_cast<uint8_t>(d.stencilAttachment.clearStencil & 0xffu);
        }
    }
    if (d.renderTargetWidth > 0) {
        shrink_rt_dims(static_cast<uint32_t>(d.renderTargetWidth), 0u);
    }
    if (d.renderTargetHeight > 0) {
        shrink_rt_dims(0u, static_cast<uint32_t>(d.renderTargetHeight));
    }
    if (!_cb->begin_render_pass(rp)) return nil;
    SnapMTLRenderEncoder* enc = [SnapMTLRenderEncoder new];
    enc->_cb = self;
    enc->_resolves = std::move(resolves);
    enc->_tileWidth = rp.tile_width ? rp.tile_width : 32u;
    enc->_tileHeight = rp.tile_height ? rp.tile_height : 32u;
    if ([d respondsToSelector:@selector(sampleBufferAttachments)] && d.sampleBufferAttachments) {
        id sba = d.sampleBufferAttachments;
        const BOOL hasFast = [sba respondsToSelector:@selector(_descriptorAtIndex:)];
        for (NSUInteger i = 0; i < 4; ++i) {
            MTLRenderPassSampleBufferAttachmentDescriptor* sa =
                hasFast ? reinterpret_cast<MTLRenderPassSampleBufferAttachmentDescriptor* (*)(id, SEL, NSUInteger)>(
                              objc_msgSend)(sba, @selector(_descriptorAtIndex:), i)
                        : d.sampleBufferAttachments[i];
            if (!sa || !snap_is_cls((id)sa.sampleBuffer, gClsSnapCounterSampleBuffer)) continue;
            auto csb = ((SnapMTLCounterSampleBuffer*)sa.sampleBuffer)->_csb;
            if (!csb) continue;
            if (sa.startOfVertexSampleIndex != MTLCounterDontSample) {
                _cb->render_sample_counters_in_buffer(
                    csb, static_cast<uint32_t>(sa.startOfVertexSampleIndex), false);
            }
            if (sa.startOfFragmentSampleIndex != MTLCounterDontSample) {
                _cb->render_sample_counters_in_buffer(
                    csb, static_cast<uint32_t>(sa.startOfFragmentSampleIndex), false);
            }
            if (sa.endOfVertexSampleIndex != MTLCounterDontSample) {
                enc->_endSamples.push_back(
                    {csb, static_cast<uint32_t>(sa.endOfVertexSampleIndex)});
            }
            if (sa.endOfFragmentSampleIndex != MTLCounterDontSample) {
                enc->_endSamples.push_back(
                    {csb, static_cast<uint32_t>(sa.endOfFragmentSampleIndex)});
            }
        }
    }
    return (id<MTLRenderCommandEncoder>)enc;
}
- (id<MTLParallelRenderCommandEncoder>)parallelRenderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor*)d {
    id<MTLRenderCommandEncoder> root = [self renderCommandEncoderWithDescriptor:d];
    if (!root || ![(id)root isKindOfClass:[SnapMTLRenderEncoder class]]) return nil;
    SnapMTLParallelRenderCommandEncoder* penc = [SnapMTLParallelRenderCommandEncoder new];
    penc->_cb = self;
    penc->_rootEncoder = (SnapMTLRenderEncoder*)root;
    return penc;
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoder {
    return [self computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)type {
    if (!_cb || !_cb->begin_compute_pass()) return nil;
    SnapMTLComputeEncoder* enc = [SnapMTLComputeEncoder new];
    enc->_cb = self;
    enc->_dispatchType = type;
    return (id<MTLComputeCommandEncoder>)enc;
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:(MTLComputePassDescriptor*)d {
    const MTLDispatchType dt =
        (d && [d respondsToSelector:@selector(dispatchType)]) ? d.dispatchType : MTLDispatchTypeSerial;
    id<MTLComputeCommandEncoder> encObj = [self computeCommandEncoderWithDispatchType:dt];
    if (!encObj || !d || ![d respondsToSelector:@selector(sampleBufferAttachments)] ||
        !d.sampleBufferAttachments) {
        return encObj;
    }
    SnapMTLComputeEncoder* enc = (SnapMTLComputeEncoder*)encObj;
    for (NSUInteger i = 0; i < 4; ++i) {
        MTLComputePassSampleBufferAttachmentDescriptor* sa = d.sampleBufferAttachments[i];
        if (!sa || !snap_is_cls((id)sa.sampleBuffer, gClsSnapCounterSampleBuffer)) continue;
        auto csb = ((SnapMTLCounterSampleBuffer*)sa.sampleBuffer)->_csb;
        if (!csb) continue;
        if (sa.startOfEncoderSampleIndex != MTLCounterDontSample) {
            _cb->compute_sample_counters_in_buffer(
                csb, static_cast<uint32_t>(sa.startOfEncoderSampleIndex), false);
        }
        if (sa.endOfEncoderSampleIndex != MTLCounterDontSample) {
            enc->_endSamples.push_back(
                {csb, static_cast<uint32_t>(sa.endOfEncoderSampleIndex)});
        }
    }
    return encObj;
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoder {
    if (!_cb || !_cb->begin_blit_pass()) return nil;
    SnapMTLBlitEncoder* enc = [SnapMTLBlitEncoder new];
    enc->_cb = self;
    return (id<MTLBlitCommandEncoder>)enc;
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoderWithDescriptor:(MTLBlitPassDescriptor*)d {
    id<MTLBlitCommandEncoder> encObj = [self blitCommandEncoder];
    if (!encObj || !d || ![d respondsToSelector:@selector(sampleBufferAttachments)] ||
        !d.sampleBufferAttachments) {
        return encObj;
    }
    SnapMTLBlitEncoder* enc = (SnapMTLBlitEncoder*)encObj;
    for (NSUInteger i = 0; i < 4; ++i) {
        MTLBlitPassSampleBufferAttachmentDescriptor* sa = d.sampleBufferAttachments[i];
        if (!sa || !snap_is_cls((id)sa.sampleBuffer, gClsSnapCounterSampleBuffer)) continue;
        auto csb = ((SnapMTLCounterSampleBuffer*)sa.sampleBuffer)->_csb;
        if (!csb) continue;
        if (sa.startOfEncoderSampleIndex != MTLCounterDontSample) {
            _cb->blit_sample_counters_in_buffer(
                csb, static_cast<uint32_t>(sa.startOfEncoderSampleIndex), false);
        }
        if (sa.endOfEncoderSampleIndex != MTLCounterDontSample) {
            enc->_endSamples.push_back(
                {csb, static_cast<uint32_t>(sa.endOfEncoderSampleIndex)});
        }
    }
    return encObj;
}
- (id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoder {
    if (!_cb || !_cb->begin_accel_struct_pass()) return nil;
    SnapMTLAccelStructCommandEncoder* enc = [SnapMTLAccelStructCommandEncoder new];
    enc->_cb = self;
    return enc;
}
- (id<MTLAccelerationStructureCommandEncoder>)accelerationStructureCommandEncoderWithDescriptor:
    (MTLAccelerationStructurePassDescriptor*)d {
    id<MTLAccelerationStructureCommandEncoder> encObj = [self accelerationStructureCommandEncoder];
    if (!encObj || !d || ![d respondsToSelector:@selector(sampleBufferAttachments)] ||
        !d.sampleBufferAttachments) {
        return encObj;
    }
    SnapMTLAccelStructCommandEncoder* enc = (SnapMTLAccelStructCommandEncoder*)encObj;
    for (NSUInteger i = 0; i < 4; ++i) {
        MTLAccelerationStructurePassSampleBufferAttachmentDescriptor* sa = d.sampleBufferAttachments[i];
        if (!sa || !snap_is_cls((id)sa.sampleBuffer, gClsSnapCounterSampleBuffer)) continue;
        auto csb = ((SnapMTLCounterSampleBuffer*)sa.sampleBuffer)->_csb;
        if (!csb) continue;
        if (sa.startOfEncoderSampleIndex != MTLCounterDontSample) {
            _cb->accel_sample_counters_in_buffer(
                csb, static_cast<uint32_t>(sa.startOfEncoderSampleIndex), false);
        }
        if (sa.endOfEncoderSampleIndex != MTLCounterDontSample) {
            enc->_endSamples.push_back(
                {csb, static_cast<uint32_t>(sa.endOfEncoderSampleIndex)});
        }
    }
    return encObj;
}
- (id<MTLResourceStateCommandEncoder>)resourceStateCommandEncoder {
    if (!_cb) return nil;
    SnapMTLResourceStateCommandEncoder* enc = [SnapMTLResourceStateCommandEncoder new];
    enc->_cb = self;
    return enc;
}
- (id<MTLResourceStateCommandEncoder>)resourceStateCommandEncoderWithDescriptor:
    (MTLResourceStatePassDescriptor*)d {
    id<MTLResourceStateCommandEncoder> encObj = [self resourceStateCommandEncoder];
    if (!encObj || !d || ![d respondsToSelector:@selector(sampleBufferAttachments)] ||
        !d.sampleBufferAttachments) {
        return encObj;
    }
    SnapMTLResourceStateCommandEncoder* enc = (SnapMTLResourceStateCommandEncoder*)encObj;
    for (NSUInteger i = 0; i < 4; ++i) {
        MTLResourceStatePassSampleBufferAttachmentDescriptor* sa = d.sampleBufferAttachments[i];
        if (!sa || !snap_is_cls((id)sa.sampleBuffer, gClsSnapCounterSampleBuffer)) continue;
        auto csb = ((SnapMTLCounterSampleBuffer*)sa.sampleBuffer)->_csb;
        if (!csb) continue;
        if (sa.startOfEncoderSampleIndex != MTLCounterDontSample) {
            csb->store.sample_now(static_cast<uint32_t>(sa.startOfEncoderSampleIndex));
        }
        if (sa.endOfEncoderSampleIndex != MTLCounterDontSample) {
            enc->_endSamples.push_back(
                {csb, static_cast<uint32_t>(sa.endOfEncoderSampleIndex)});
        }
    }
    return encObj;
}
- (void)commit {
    if (_cb && _cb->status() < 2u) {
        // Keep the ObjC command buffer wrapper strongly alive across async GPU execution so
        // scheduled/completed handlers (including presentDrawable) always receive non-nil self.
        SnapMTLCommandBuffer* keepAlive = self;
        _cb->add_completed_handler([keepAlive]() { (void)keepAlive; });
        if (!_cb->commit()) {
            std::lock_guard<std::mutex> lock(_errMu);
            if (!_err) {
                const std::string msg = _cb->error_message();
                _err = make_mtl_error(msg.empty()
                                          ? @"SnapMetal command buffer commit failed"
                                          : [NSString stringWithUTF8String:msg.c_str()]);
            }
        } else {
            mark_once(gMarkSubmit, 0x6713u);
        }
    }
}
- (BOOL)commitAndWaitUntilSubmitted {
    [self commit];
    [self waitUntilScheduled];
    return [self error] == nil;
}
- (void)commitAndWaitUntilCompleted {
    [self commit];
    [self waitUntilCompleted];
}
- (void)waitUntilScheduled { if (_cb) (void)_cb->wait_until_scheduled(); }
- (void)waitUntilCompleted {
    if (_cb) {
        (void)_cb->wait_until_completed();
    }
}
- (NSUInteger)errorOptions { return 0; }
- (id)logs { return nil; }
- (void)addPresentedHandler:(void (^)(id<MTLCommandBuffer>))block {
    [self addCompletedHandler:block];
}
- (void)presentDrawable:(id<MTLDrawable>)drawable afterMinimumDuration:(CFTimeInterval)duration {
    [self addCompletedHandler:^(__unused id<MTLCommandBuffer> cb) { [drawable presentAfterMinimumDuration:duration]; }];
}
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value timeout:(uint32_t)ms {
    if (!_cb) return;
    if (auto ev = snap_shared_event_from_objc((id)event)) {
        _cb->encode_wait_event(std::move(ev), value, ms);
    }
}
- (void)setResponsibleTaskIDs:(const pid_t*)pids count:(NSUInteger)count {
    (void)pids; (void)count;
}
- (void)setDeadlineProfile:(id)p { (void)p; }
- (id)deadlineProfile { return nil; }
- (void)commitWithDeadline:(uint64_t)d {
    (void)d;
    [self commit];
}
- (BOOL)commitAndWaitUntilSubmittedWithDeadline:(uint64_t)d {
    (void)d;
    return [self commitAndWaitUntilSubmitted];
}
- (void)setErrorOptions:(NSUInteger)o { (void)o; }
- (void)useResidencySet:(id<MTLResidencySet>)rs {
    if (!_cb || !snap_is_cls((id)rs, gClsSnapResidencySet)) return;
    _cb->use_residency_set(((SnapMTLResidencySet*)rs)->_rs);
}
- (void)useResidencySets:(const id<MTLResidencySet> __unsafe_unretained[])rs count:(NSUInteger)c {
    if (!rs) return;
    for (NSUInteger i = 0; i < c; ++i) [self useResidencySet:rs[i]];
}
- (void)useInternalResidencySet:(id)rs {
    if (snap_is_cls(rs, gClsSnapResidencySet)) [self useResidencySet:(id<MTLResidencySet>)rs];
}
- (void)useInternalResidencySets:(const id __unsafe_unretained[])rs count:(NSUInteger)c {
    if (!rs) return;
    for (NSUInteger i = 0; i < c; ++i) [self useInternalResidencySet:rs[i]];
}
- (BOOL)isProfilingEnabled { return NO; }
- (void)setProfilingEnabled:(BOOL)p { (void)p; }
- (NSDictionary*)profilingResults { return @{}; }
- (void)addPurgedResource:(id<MTLResource>)r { (void)r; }
- (void)addPurgedHeap:(id<MTLHeap>)h { (void)h; }
- (void)encodeDashboardTagForResourceGroup:(id)rg { (void)rg; }
- (void)encodeDashboardFinalizeForResourceGroup:(id)rg
                                     dashboard:(uint64_t)d
                                         value:(uint64_t)v
                                      forIndex:(NSUInteger)i {
    (void)rg; (void)d; (void)v; (void)i;
}
- (void)encodeDashboardFinalizeForResourceGroup:(id)rg
                                     dashboard:(uint64_t)d
                                        values:(const uint64_t*)v
                                       indices:(const NSUInteger*)i
                                         count:(NSUInteger)c {
    (void)rg; (void)d; (void)v; (void)i; (void)c;
}
- (void)setListIndex:(NSUInteger)idx { (void)idx; }
- (NSUInteger)listIndex { return 0; }
- (BOOL)sharedIndirectionTable { return NO; }
- (void)setSharedIndirectionTable:(BOOL)v { (void)v; }
- (void)encodeConditionalAbortEvent:(id<MTLEvent>)ev { (void)ev; }
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value agentMask:(uint64_t)mask {
    (void)mask;
    [self encodeSignalEvent:event value:value];
}
- (void)presentDrawable:(id<MTLDrawable>)drawable options:(NSDictionary*)opts {
    (void)opts;
    [self presentDrawable:drawable];
}
- (void)setLogs:(id)l { (void)l; }
- (void)__waitUntilScheduledAsync:(void (^)(void))block {
    if (!block) return;
    void (^copy)(void) = [block copy];
    [self addScheduledHandler:^(__unused id<MTLCommandBuffer> cb) { copy(); }];
}
- (void)__waitUntilCompletedAsync:(void (^)(void))block {
    if (!block) return;
    void (^copy)(void) = [block copy];
    [self addCompletedHandler:^(__unused id<MTLCommandBuffer> cb) { copy(); }];
}
@end

@implementation SnapMTLCommandQueue
@synthesize completionQueue = _completionQueue;
- (instancetype)init {
    self = [super init];
    if (self) {
        _residencySets = [NSMutableArray array];
        bool isCompositor = false;
        if (const char* prog = getprogname()) {
            isCompositor = (std::strcmp(prog, "backboardd") == 0 ||
                            std::strcmp(prog, "SpringBoard") == 0);
        }
        _gpuPriority = isCompositor ? 0u : 1u;
        _bgGpuPriority = 3u;
    }
    return self;
}
- (id<MTLCommandBuffer>)commandBuffer {
    if (!_q) return nil;
    SnapMTLCommandBuffer* cb = [SnapMTLCommandBuffer new];
    cb->_queue = self;
    cb->_cb = _q->create_command_buffer();
    if (cb->_cb) {
        std::lock_guard<std::mutex> lock(_queueMu);
        for (SnapMTLResidencySet* rs in _residencySets) {
            if (rs && rs->_rs) cb->_cb->use_residency_set(rs->_rs);
        }
    }
    return (id<MTLCommandBuffer>)cb;
}
- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences { return [self commandBuffer]; }
- (id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor*)d {
    (void)d;
    return [self commandBuffer];
}
- (void)setSubmissionQueue:(dispatch_queue_t)q { (void)q; }
- (BOOL)setGPUPriority:(NSUInteger)p {
    return [self setGPUPriority:p offset:0];
}
- (BOOL)setBackgroundGPUPriority:(NSUInteger)p {
    return [self setBackgroundGPUPriority:p offset:0];
}
- (NSUInteger)getGPUPriority { return _gpuPriority; }
- (NSUInteger)getBackgroundGPUPriority { return _bgGpuPriority; }
- (void)insertDebugCaptureBoundary {}
- (BOOL)isStatEnabled { return NO; }
- (void)setStatEnabled:(BOOL)e { (void)e; }
- (BOOL)skipRender { return NO; }
- (void)setSkipRender:(BOOL)s { (void)s; }
- (BOOL)executionEnabled { return YES; }
- (void)setExecutionEnabled:(BOOL)e { (void)e; }
- (BOOL)isProfilingEnabled { return NO; }
- (void)setProfilingEnabled:(BOOL)p { (void)p; }
- (void)setBackgroundTrackingPID:(int)pid { (void)pid; }
- (int)backgroundTrackingPID { return 0; }
- (NSUInteger)qosLevel { return 1; }
- (NSUInteger)maxCommandBufferCount { return 64; }
- (void)addResidencySet:(id<MTLResidencySet>)rs {
    if (!snap_is_cls((id)rs, gClsSnapResidencySet)) return;
    std::lock_guard<std::mutex> lock(_queueMu);
    if (!_residencySets) _residencySets = [NSMutableArray array];
    if (![_residencySets containsObject:(SnapMTLResidencySet*)rs]) {
        [_residencySets addObject:(SnapMTLResidencySet*)rs];
    }
}
- (void)removeResidencySet:(id<MTLResidencySet>)rs {
    if (!snap_is_cls((id)rs, gClsSnapResidencySet)) return;
    std::lock_guard<std::mutex> lock(_queueMu);
    [_residencySets removeObject:(SnapMTLResidencySet*)rs];
}
- (void)addResidencySets:(const id<MTLResidencySet> __unsafe_unretained[])rs count:(NSUInteger)c {
    if (!rs) return;
    for (NSUInteger i = 0; i < c; ++i) [self addResidencySet:rs[i]];
}
- (void)removeResidencySets:(const id<MTLResidencySet> __unsafe_unretained[])rs count:(NSUInteger)c {
    if (!rs) return;
    for (NSUInteger i = 0; i < c; ++i) [self removeResidencySet:rs[i]];
}
- (void)addInternalResidencySet:(id)rs {
    if (snap_is_cls(rs, gClsSnapResidencySet)) [self addResidencySet:(id<MTLResidencySet>)rs];
}
- (void)removeInternalResidencySet:(id)rs {
    if (snap_is_cls(rs, gClsSnapResidencySet)) [self removeResidencySet:(id<MTLResidencySet>)rs];
}
- (void)addInternalResidencySets:(const id __unsafe_unretained[])rs count:(NSUInteger)c {
    if (!rs) return;
    for (NSUInteger i = 0; i < c; ++i) [self addInternalResidencySet:rs[i]];
}
- (void)removeInternalResidencySets:(const id __unsafe_unretained[])rs count:(NSUInteger)c {
    if (!rs) return;
    for (NSUInteger i = 0; i < c; ++i) [self removeInternalResidencySet:rs[i]];
}
- (BOOL)setGPUPriority:(NSUInteger)p offset:(unsigned short)o {
    (void)o;
    uint32_t eff = static_cast<uint32_t>(std::min<NSUInteger>(p, 3u));
    // Permanently keep the system compositor (`backboardd`/`SpringBoard`) on preemptive
    // high-priority Ring 0 (QuartzCore passes Apple's enum value 1/2 which would otherwise
    // demote backboardd back down to Ring 1 behind live wallpapers), and reserve Ring 0
    // exclusively for the compositor.
    const char* prog = getprogname();
    const bool isCompositor =
        prog && (std::strcmp(prog, "backboardd") == 0 || std::strcmp(prog, "SpringBoard") == 0);
    if (isCompositor) {
        eff = 0u;
    } else if (eff == 0u) {
        eff = 1u;
    }
    _gpuPriority = eff;
    if (_q && _q->device()) {
        (void)_q->device()->set_gpu_priority(_gpuPriority, _bgGpuPriority);
    }
    return YES;
}
- (BOOL)setBackgroundGPUPriority:(NSUInteger)p offset:(unsigned short)o {
    (void)o;
    _bgGpuPriority = static_cast<uint32_t>(std::min<NSUInteger>(p, 3u));
    if (_q && _q->device()) {
        (void)_q->device()->set_gpu_priority(_gpuPriority, _bgGpuPriority);
    }
    return YES;
}
- (NSUInteger)getGPUPriorityOffset { return 0; }
- (NSUInteger)getBackgroundGPUPriorityOffset { return 0; }
- (BOOL)isOpenGLQueue { return NO; }
- (void)finish {
    if (_q) _q->wait_idle();
}
- (BOOL)commitSynchronously { return NO; }
- (dispatch_queue_t)commitQueue { return nil; }
- (BOOL)commitsWithQoS { return NO; }
- (BOOL)disableCrossQueueHazardTracking { return NO; }
@end

// ---- Dynamic _MTLDevice Subclass Methods ----

@interface SnapMTLDeviceMethods : NSObject
@end

@implementation SnapMTLDeviceMethods
- (NSString*)name { return gDeviceName; }
- (NSString*)productName { return gDeviceName; }
- (NSString*)vendorName { return @"Qualcomm"; }
- (uint64_t)registryID { return gRegistryID; }
- (MTLArchitecture*)architecture {
    static SnapMTLArchitecture* sArch = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        sArch = [SnapMTLArchitecture new];
        sArch->_archName = @"applegpu_g14p";
    });
    return sArch;
}
- (id)targetDeviceArchitecture { return [self architecture]; }
- (NSUInteger)maxBufferLength {
    return std::max<NSUInteger>(1024ULL * 1024ULL * 1024ULL, 1024ULL * 1024ULL * 1024ULL);
}
- (BOOL)hasUnifiedMemory { return YES; }
- (uint64_t)dedicatedMemorySize { return 0; }
- (uint64_t)sharedMemorySize { return [NSProcessInfo processInfo].physicalMemory; }
- (BOOL)isLowPower { return NO; }
- (BOOL)isRemovable { return NO; }
- (BOOL)isHeadless { return NO; }
- (MTLSize)maxThreadsPerThreadgroup { return MTLSizeMake(1024, 1024, 1024); }
- (NSUInteger)maxThreadgroupMemoryLength { return 32768; }
- (BOOL)supportsFeatureSet:(MTLFeatureSet)set {
    // Legacy iOS GPUFamily1_v1 (0) through iOS GPUFamily5_v1 (16)
    return static_cast<NSUInteger>(set) <= static_cast<NSUInteger>(MTLFeatureSet_iOS_GPUFamily5_v1);
}
- (BOOL)supportsFamily:(MTLGPUFamily)family {
    static const int max_apple = []() noexcept -> int {
        const char* v = std::getenv("SNAPMETAL_MAX_APPLE_FAMILY");
        if (!v || !v[0]) v = std::getenv("SNAPMETAL_MAX_FAMILY");
        if (v && v[0] >= '1' && v[0] <= '9') {
            int n = std::atoi(v);
            if (n >= 1 && n <= 10) return n;
        }
        return 8;
    }();
    switch (family) {
    case MTLGPUFamilyCommon1:
    case MTLGPUFamilyCommon2:
    case MTLGPUFamilyCommon3:
        return YES;
    case MTLGPUFamilyMetal3:
        return max_apple >= 7;
    case MTLGPUFamilyApple1:
        return max_apple >= 1;
    case MTLGPUFamilyApple2:
        return max_apple >= 2;
    case MTLGPUFamilyApple3:
        return max_apple >= 3;
    case MTLGPUFamilyApple4:
        return max_apple >= 4;
    case MTLGPUFamilyApple5:
        return max_apple >= 5;
    case MTLGPUFamilyApple6:
        return max_apple >= 6;
    case MTLGPUFamilyApple7:
        return max_apple >= 7;
    case MTLGPUFamilyApple8:
        return max_apple >= 8;
    case MTLGPUFamilyApple9:
        return max_apple >= 9;
    default:
        return NO;
    }
}
- (BOOL)supportsTextureSampleCount:(NSUInteger)count {
    return count == 1 || count == 2 || count == 4;
}
- (BOOL)supports32BitFloatFiltering { return YES; }
- (BOOL)supports32BitMSAA { return YES; }
- (BOOL)supportsQueryTextureLOD { return YES; }
- (BOOL)supportsBCTextureCompression { return YES; }
- (BOOL)supportsFunctionPointers { return YES; }
- (BOOL)supportsFunctionPointersFromRender { return YES; }
- (BOOL)supportsRaytracing { return YES; }
- (BOOL)supportsRaytracingFromRender { return YES; }
- (BOOL)supportsPrimitiveMotionBlur { return YES; }
- (BOOL)supportsExtendedXR10Formats { return YES; }
- (BOOL)supportsPlacementSparse { return NO; }
- (BOOL)supportsMTL4PlacementSparse { return NO; }
- (NSUInteger)maxColorAttachments { return 8; }
- (NSUInteger)minConstantBufferAlignmentBytes { return 64; }
- (NSUInteger)deviceLinearReadOnlyTextureAlignmentBytes { return 64; }
- (NSUInteger)deviceLinearTextureAlignmentBytes { return 64; }
- (NSUInteger)maxTextureWidth2D { return 16384; }
- (NSUInteger)maxTextureHeight2D { return 16384; }
- (NSUInteger)maxFramebufferWidth { return 16384; }
- (NSUInteger)maxFramebufferHeight { return 16384; }
- (NSUInteger)maxTextureWidth1D { return 16384; }
- (NSUInteger)maxTextureWidth3D { return 2048; }
- (NSUInteger)maxTextureHeight3D { return 2048; }
- (NSUInteger)maxTextureDepth3D { return 2048; }
- (NSUInteger)maxTextureLayers { return 2048; }
- (NSUInteger)maxTextureDimensionCube { return 16384; }
- (BOOL)areRasterOrderGroupsSupported { return YES; }
- (BOOL)supportsRasterOrderGroups { return YES; }
- (BOOL)isDepth24Stencil8PixelFormatSupported { return NO; }
- (BOOL)areProgrammableSamplePositionsSupported { return YES; }
- (BOOL)supportsMemorylessRenderTargets { return YES; }
- (NSUInteger)currentAllocatedSize {
    return gDevice ? static_cast<NSUInteger>(gDevice->current_allocated_size()) : 0u;
}
- (uint64_t)recommendedMaxWorkingSetSize {
    const uint64_t phys = [NSProcessInfo processInfo].physicalMemory;
    return phys ? (phys / 2u) : (2ull * 1024ull * 1024ull * 1024ull);
}
- (NSUInteger)linearTextureAlignmentBytes { return 64; }
- (NSUInteger)maxArgumentBufferSamplerCount { return 2048; }
- (uint64_t)maxTransferRate { return 0; }
- (NSUInteger)location { return 0; } // MTLDeviceLocationBuiltIn
- (NSUInteger)locationNumber { return 0; }
- (uint64_t)peerGroupID { return 0; }
- (uint32_t)peerCount { return 0; }
- (uint32_t)peerIndex { return 0; }
- (BOOL)shouldMaximizeConcurrentCompilation { return YES; }
- (void)setShouldMaximizeConcurrentCompilation:(BOOL)v { (void)v; }
- (NSUInteger)maximumConcurrentCompilationTaskCount { return 4; }
- (BOOL)supportsDeadlineProfile { return NO; }
- (BOOL)supportsCommandBufferCommitWithDeadline { return NO; }
- (id)newDeadlineProfileWithName:(NSString*)name {
    (void)name;
    return nil;
}
- (BOOL)supportsSamplerReductionMode { return YES; }
- (BOOL)supportsYCBCRFormats { return NO; }
- (BOOL)supportsYCBCRFormats12 { return NO; }
- (BOOL)supportsYCBCRPackedFormats12 { return NO; }
- (BOOL)supportsYCBCRFormatsPQ { return NO; }
- (BOOL)supportsYCBCRPackedFormatsPQ { return NO; }
- (BOOL)supportsYCBCRFormatsXR { return NO; }
- (BOOL)supportsYCBCRPackedFormatsXR { return NO; }
- (BOOL)supportsAlphaYUVFormats { return NO; }
- (BOOL)supportsExtendedYUVFormats { return NO; }
- (BOOL)supportsLimitedYUVFormats { return NO; }
- (BOOL)supportsTensors { return NO; }
- (BOOL)supportsMultiPlaneTensors { return NO; }
- (BOOL)supportsMachineLearningCommandEncoders { return NO; }
- (BOOL)supportsPVRTC { return NO; }
- (BOOL)supportsProgrammableSamplePositions { return YES; }
- (BOOL)supportsVertexAmplification { return YES; }
- (BOOL)isASTCPixelFormatsSupported { return YES; }
- (BOOL)isFramebufferReadSupported { return YES; }
- (BOOL)supportsPublicXR10Formats { return YES; }
- (BOOL)supportsMeshShaders { return YES; }
- (BOOL)supportsMeshShadersInICB { return YES; }
- (BOOL)supportsBinaryArchives { return YES; }
- (BOOL)supportsSparseTextures { return YES; }
- (BOOL)supportsSparseHeaps { return YES; }
- (BOOL)supportsPlacementHeaps { return YES; }
- (BOOL)supportsResourceHeaps { return YES; }
- (BOOL)supportsHeapAccelerationStructureAllocation { return YES; }
- (BOOL)supportsVariableRateRasterization { return YES; }
- (BOOL)supportsGFXIndirectCommandBuffers { return YES; }
- (BOOL)supportsCMPIndirectCommandBuffers { return YES; }
- (BOOL)supportsCombinedMSAAStoreAndResolveAction { return YES; }
- (BOOL)supportsCountingOcclusionQuery { return YES; }
- (BOOL)supportsDepthClipMode { return YES; }
- (BOOL)supportsRayTracingICBs { return YES; }
- (BOOL)supportsRayTracingIndirectInstanceAccelerationStructureBuild { return YES; }
- (BOOL)supportsRayTracingPerComponentMotionInterpolation { return YES; }
- (BOOL)supportsRayTracingMatrixLayout { return YES; }
- (BOOL)supportsRayTracingBuffersFromTables { return YES; }
- (BOOL)supportsArgumentBuffers { return YES; }
- (BOOL)supportsArgumentBuffersTier2 { return YES; }
- (BOOL)supportsDynamicAttributeStride { return YES; }
- (BOOL)supportsIndirectTessellation { return YES; }
- (BOOL)supportsIndirectStageInRegion { return YES; }
- (BOOL)supportsSharedTextureHandles { return YES; }
- (BOOL)supportsSharedStorageHeapResources { return YES; }
- (BOOL)supportsInt64 { return YES; }
- (BOOL)supportsNativeHardwareFP16 { return YES; }
- (BOOL)supportsConcurrentComputeDispatch { return YES; }
- (BOOL)supportsTextureCubeArray { return YES; }
- (BOOL)supportsSamplerCompareFunction { return YES; }
- (BOOL)supportsMirrorClampToEdgeSamplerMode { return YES; }
- (BOOL)supportsBlackOrWhiteSamplerBorderColors { return YES; }
- (BOOL)supportsShaderMinLODClamp { return YES; }
- (BOOL)supportsShaderLODAverage { return YES; }
- (BOOL)supportsMSAADepthResolve { return YES; }
- (BOOL)supportsMSAADepthResolveFilter { return YES; }
- (BOOL)supportsMSAAStencilResolve { return YES; }
- (BOOL)supportsMSAAStencilResolveFilter { return YES; }
- (BOOL)supportsSeparateDepthStencil { return YES; }
- (BOOL)supportsRenderPassWithoutRenderTarget { return YES; }
- (BOOL)supportsRenderTextureWrites { return YES; }
- (BOOL)supportsBufferWithIOSurface { return YES; }
- (BOOL)supportsLinearTexture2DArray { return YES; }
- (BOOL)supports2DLinearTexArraySPI { return YES; }
- (BOOL)supportsCompressedTextureViewSPI { return YES; }
- (BOOL)supports3DASTCTextures { return YES; }
- (BOOL)supports3DBCTextures { return YES; }
- (BOOL)supportsASTCHDRTextureCompression { return YES; }
- (BOOL)supports32bpcMSAATextures { return YES; }
- (BOOL)supportsArrayOfTextures { return YES; }
- (BOOL)supportsArrayOfSamplers { return YES; }
- (BOOL)supportsWritableArrayOfTextures { return YES; }
- (BOOL)supportsAtomicFloat { return YES; }
- (BOOL)supportsRelaxedTextureViewRequirements { return YES; }
- (BOOL)supportsTextureOutOfBoundsReads { return YES; }
- (BOOL)supportsFloat16InfNanFiltering { return YES; }
- (BOOL)supportsInvariantVertexPosition { return YES; }
- (BOOL)supportsFastMathInfNaNPropagation { return YES; }
- (BOOL)supportsRasterOrderGroupsColorAttachment { return YES; }
- (BOOL)supportsFunctionPointersFromMesh { return YES; }
- (BOOL)supportsMeshRenderDynamicLibraries { return YES; }
- (BOOL)supportsSharedFunctionTables { return YES; }
- (BOOL)supportsSIMDGroup { return YES; }
- (BOOL)supportsSIMDShufflesAndBroadcast { return YES; }
- (BOOL)supportsSIMDReduction { return YES; }
- (BOOL)supportsSIMDShuffleAndFill { return YES; }
- (BOOL)supportsSIMDGroupMatrix { return YES; }
- (BOOL)supportsQuadGroup { return YES; }
- (BOOL)supportsQuadShufflesAndBroadcast { return YES; }
- (BOOL)supportsQuadReduction { return YES; }
- (BOOL)isQuadDataSharingSupported { return YES; }
- (BOOL)supportsTileShaders { return YES; }
- (BOOL)supportsNonSquareTileShaders { return YES; }
- (BOOL)supportsConditionalTileDispatch { return YES; }
- (BOOL)supportsImageBlocks { return YES; }
- (BOOL)supportsImageBlockSampleCoverageControl { return YES; }
- (BOOL)supportsNonUniformThreadgroupSize { return YES; }
- (BOOL)supportsRenderDynamicLibraries { return YES; }
- (BOOL)supportsDynamicLibraries { return YES; }
- (BOOL)supportsPullModelInterpolation { return YES; }
- (BOOL)areBarycentricCoordsSupported { return YES; }
- (BOOL)supportsBarycentricCoords { return YES; }
- (BOOL)supportsShaderBarycentricCoordinates { return YES; }
- (BOOL)supportsProgrammableBlending { return YES; }
- (BOOL)supportsLayeredRendering { return YES; }
- (BOOL)supportsViewportAndScissorArray { return YES; }
- (BOOL)supportsTessellation { return YES; }
- (BOOL)supportsIndirectDrawAndDispatch { return YES; }
- (BOOL)supportsReadWriteBufferArguments { return YES; }
- (BOOL)supportsReadWriteTextureArguments { return YES; }
- (BOOL)supportsReadWriteTextureArgumentsTier2 { return YES; }
- (BOOL)supportsReadWriteTextureCubeArguments { return YES; }
- (BOOL)supportsNonPrivateDepthStencilTextures { return YES; }
- (BOOL)supportsSharedStorageTextures { return YES; }
- (BOOL)supportsLinearTextureFromSharedBuffer { return YES; }
- (BOOL)supportsPipelineLibraries { return YES; }
- (BOOL)supportsFragmentOnlyEncoders { return YES; }
- (BOOL)supportsLargeFramebufferConfigs { return YES; }
- (BOOL)supportsRenderToLinearTextures { return YES; }
- (BOOL)supportsTextureSwizzle { return YES; }
- (BOOL)supportsUnalignedVertexFetch { return YES; }
- (BOOL)supportsComputeMemoryBarrier { return YES; }
- (BOOL)supportsRenderMemoryBarrier { return YES; }
- (BOOL)supportsSRGBwrites { return YES; }
- (BOOL)supportsFragDepthWrite { return YES; }
- (BOOL)supportsFragmentBufferWrites { return YES; }
- (BOOL)supportsBaseVertexInstanceDrawing { return YES; }
- (BOOL)supportsBGR10A2 { return YES; }
- (BOOL)supportsLossyCompression { return NO; }
- (BOOL)supportsASTCTextureCompression { return YES; }
- (BOOL)supportsVertexAmplificationCount:(NSUInteger)count {
    return count >= 1 && count <= 2;
}
- (BOOL)supportsRasterizationRateMapWithLayerCount:(NSUInteger)layerCount {
    return layerCount >= 1 && layerCount <= 2;
}
- (BOOL)supportsCounterSampling:(MTLCounterSamplingPoint)samplingPoint {
    switch (samplingPoint) {
    case MTLCounterSamplingPointAtStageBoundary:
    case MTLCounterSamplingPointAtDrawBoundary:
    case MTLCounterSamplingPointAtDispatchBoundary:
    case MTLCounterSamplingPointAtTileDispatchBoundary:
    case MTLCounterSamplingPointAtBlitBoundary:
        return YES;
    default:
        return NO;
    }
}
- (NSArray<id<MTLCounterSet>>*)counterSets {
    static NSArray<id<MTLCounterSet>>* sSets = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        auto mkCounter = [](NSString* nm) -> SnapMTLCounter* {
            SnapMTLCounter* c = [SnapMTLCounter new];
            c->_counterName = nm;
            return c;
        };
        SnapMTLCounterSet* tsSet = [SnapMTLCounterSet new];
        tsSet->_setName = MTLCommonCounterSetTimestamp;
        tsSet->_kind = snapmetal::apple8::CounterSampleBufferStore::CounterSetKind::Timestamp;
        tsSet->_counters = @[ mkCounter(MTLCommonCounterTimestamp) ];

        SnapMTLCounterSet* statSet = [SnapMTLCounterSet new];
        statSet->_setName = MTLCommonCounterSetStatistic;
        statSet->_kind = snapmetal::apple8::CounterSampleBufferStore::CounterSetKind::Statistic;
        statSet->_counters = @[
            mkCounter(MTLCommonCounterTessellationInputPatches),
            mkCounter(MTLCommonCounterVertexInvocations),
            mkCounter(MTLCommonCounterPostTessellationVertexInvocations),
            mkCounter(MTLCommonCounterClipperInvocations),
            mkCounter(MTLCommonCounterClipperPrimitivesOut),
            mkCounter(MTLCommonCounterFragmentInvocations),
            mkCounter(MTLCommonCounterFragmentsPassed),
            mkCounter(MTLCommonCounterComputeKernelInvocations),
        ];
        sSets = @[ tsSet, statSet ];
    });
    return sSets;
}
- (void)getDefaultSamplePositions:(MTLSamplePosition*)positions count:(NSUInteger)count {
    if (!positions || count == 0) return;
    const uint32_t n = static_cast<uint32_t>(std::min<NSUInteger>(count, 8u));
    snapmetal::a750::SamplePosition tmp[8]{};
    snapmetal::runtime::SnapDevice::get_default_sample_positions(n, tmp);
    for (uint32_t i = 0u; i < n; ++i) {
        positions[i] = MTLSamplePositionMake(tmp[i].x, tmp[i].y);
    }
}
- (void)sampleTimestamps:(MTLTimestamp*)cpuTimestamp gpuTimestamp:(MTLTimestamp*)gpuTimestamp {
    uint64_t cpu_ns = 0u;
    uint64_t gpu_ns = 0u;
    if (gDevice) {
        gDevice->sample_timestamps(&cpu_ns, &gpu_ns);
    } else {
        cpu_ns = snapmetal::apple8::CounterSampleBufferStore::now_monotonic_ns();
        gpu_ns = cpu_ns;
    }
    if (cpuTimestamp) *cpuTimestamp = static_cast<MTLTimestamp>(cpu_ns);
    if (gpuTimestamp) *gpuTimestamp = static_cast<MTLTimestamp>(gpu_ns);
}
- (uint64_t)queryTimestampFrequency {
    return 1000000000ULL;
}
- (BOOL)supportsPrimitiveType:(MTLPrimitiveType)type {
    return type == MTLPrimitiveTypePoint || type == MTLPrimitiveTypeLine ||
           type == MTLPrimitiveTypeLineStrip || type == MTLPrimitiveTypeTriangle ||
           type == MTLPrimitiveTypeTriangleStrip;
}
- (BOOL)supportsTextureWriteRoundingMode:(NSUInteger)mode { (void)mode; return YES; }
- (MTLReadWriteTextureTier)readWriteTextureSupport { return MTLReadWriteTextureTier2; }
- (MTLArgumentBuffersTier)argumentBuffersSupport { return MTLArgumentBuffersTier2; }
- (NSUInteger)minimumLinearTextureAlignmentForPixelFormat:(MTLPixelFormat)fmt {
    snapmetal::gmem::PixelFormat pf = snapmetal::gmem::PixelFormat::Invalid;
    bool srgb = false;
    uint32_t bpp = 4u;
    if (snapmetal::runtime::SnapDevice::map_mtl_pixel_format(
            static_cast<uint32_t>(fmt), &pf, &srgb, &bpp) &&
        !snapmetal::runtime::SnapDevice::is_compressed_format(pf)) {
        return std::max<NSUInteger>(64u, 16u * static_cast<NSUInteger>(bpp));
    }
    return 64u;
}
- (NSUInteger)minimumTextureBufferAlignmentForPixelFormat:(MTLPixelFormat)fmt {
    return [self minimumLinearTextureAlignmentForPixelFormat:fmt];
}
- (NSUInteger)requiredLinearTextureBytesPerRowForDescriptor:(MTLTextureDescriptor*)d {
    if (!d) return 64u;
    snapmetal::gmem::PixelFormat pf = snapmetal::gmem::PixelFormat::Invalid;
    bool srgb = false;
    uint32_t bpp = 4u;
    const bool ok = snapmetal::runtime::SnapDevice::map_mtl_pixel_format(
        static_cast<uint32_t>(d.pixelFormat), &pf, &srgb, &bpp);
    if (ok && snapmetal::runtime::SnapDevice::is_compressed_format(pf)) {
        uint32_t bw = 4u, bh = 4u;
        snapmetal::runtime::SnapDevice::compressed_block_dims(pf, &bw, &bh);
        const NSUInteger bx = (static_cast<NSUInteger>(d.width) + bw - 1u) / bw;
        return (bx * bpp + 63u) & ~static_cast<NSUInteger>(63u);
    }
    const NSUInteger align = std::max<NSUInteger>(64u, 16u * static_cast<NSUInteger>(bpp));
    return (static_cast<NSUInteger>(d.width) * bpp + align - 1u) & ~(align - 1u);
}
- (void)initLimits { populate_device_limits(self); }
- (void)initFeatureQueries {}
- (void)initGPUFamilySupport {}
- (void)initWorkarounds {}
- (void)doesNotRecognizeSelector:(SEL)selector {
    if (gDevice) gDevice->probe().record_unrecognized_selector(sel_getName(selector));
    abort_missing_selector(object_getClassName(self), selector);
    [super doesNotRecognizeSelector:selector];
}

- (id<MTLCommandQueue>)newCommandQueue {
    mark_once(gMarkQueue, 0x6700u);
    SnapMTLCommandQueue* q = [SnapMTLCommandQueue new];
    q->_q = gDevice->new_command_queue();
    return (id<MTLCommandQueue>)q;
}
- (id<MTLCommandQueue>)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)c {
    (void)c;
    return [self newCommandQueue];
}
- (id<MTLCommandQueue>)newCommandQueueWithDescriptor:(id)d {
    (void)d;
    return [self newCommandQueue];
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)len options:(MTLResourceOptions)opts {
    auto b = gDevice->new_buffer(len, static_cast<uint32_t>(opts));
    if (!b) return nil;
    mark_once(gMarkBuf, 0x6704u);
    SnapMTLBuffer* out = [SnapMTLBuffer new];
    out->_buf = b;
    out->_opts = opts;
    return (id<MTLBuffer>)out;
}
- (id<MTLBuffer>)newBufferWithBytes:(const void*)bytes length:(NSUInteger)len options:(MTLResourceOptions)opts {
    auto b = gDevice->new_buffer(len, static_cast<uint32_t>(opts), bytes);
    if (!b) return nil;
    mark_once(gMarkBuf, 0x6704u);
    SnapMTLBuffer* out = [SnapMTLBuffer new];
    out->_buf = b;
    out->_opts = opts;
    return (id<MTLBuffer>)out;
}
- (id<MTLBuffer>)newBufferWithBytesNoCopy:(void*)ptr
                                   length:(NSUInteger)len
                                  options:(MTLResourceOptions)opts
                              deallocator:(void (^)(void*, NSUInteger))deallocator {
    std::function<void()> dealloc_fn;
    if (deallocator) {
        void (^copy)(void*, NSUInteger) = [deallocator copy];
        dealloc_fn = [copy, ptr, len]() { copy(ptr, len); };
    }
    auto b = gDevice->new_buffer_no_copy(ptr, len, static_cast<uint32_t>(opts), std::move(dealloc_fn));
    if (!b) return nil;
    mark_once(gMarkBuf, 0x6704u);
    SnapMTLBuffer* out = [SnapMTLBuffer new];
    out->_buf = b;
    out->_opts = opts;
    return (id<MTLBuffer>)out;
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)d {
    if (!d || !gDevice) return nil;
    snapmetal::runtime::TextureDescriptor td{};
    td.width = static_cast<uint32_t>(d.width);
    td.height = static_cast<uint32_t>(d.height);
    td.depth = static_cast<uint32_t>(d.depth);
    td.mip_levels = static_cast<uint32_t>(d.mipmapLevelCount);
    td.array_length = static_cast<uint32_t>(d.arrayLength);
    const NSUInteger sc = d.sampleCount;
    td.sample_count = (sc == 4u) ? 4u : ((sc == 2u) ? 2u : 1u);
    td.pixel_format = static_cast<uint32_t>(d.pixelFormat);
    td.texture_type = static_cast<uint32_t>(d.textureType);
    td.usage = static_cast<uint32_t>(d.usage);
    td.resource_options = static_cast<uint32_t>(d.resourceOptions);
    td.swizzle_packed = pack_mtl_swizzle(d.swizzle);
    std::shared_ptr<snapmetal::runtime::SnapTexture> t;
    if ([d respondsToSelector:@selector(placementSparsePageSize)] && d.placementSparsePageSize != 0) {
        auto sp = gDevice->new_sparse_texture(td);
        if (sp) t = sp->texture;
    } else {
        t = gDevice->new_texture(td);
    }
    if (!t) return nil;
    mark_once(gMarkTex, 0x6705u);
    SnapMTLTexture* out = [SnapMTLTexture new];
    out->_tex = t;
    if ([d respondsToSelector:@selector(compressionType)]) {
        out->_compressionType = d.compressionType;
    }
    return (id<MTLTexture>)out;
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)d
                                 iosurface:(IOSurfaceRef)surface
                                     plane:(NSUInteger)plane {
    if (!d || !surface) {
        if (gDevice) {
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::IosurfaceTex, 0, "null desc or surface");
        }
        return nil;
    }
    const size_t planes = IOSurfaceGetPlaneCount(surface);
    if (planes ? plane >= planes : plane != 0) {
        if (gDevice) {
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::IosurfaceTex, 0, "plane out of range");
        }
        return nil;
    }
    void* base = IOSurfaceGetBaseAddress(surface);
    const size_t alloc_sz = IOSurfaceGetAllocSize(surface);
    const uintptr_t plane_ptr =
        planes ? reinterpret_cast<uintptr_t>(IOSurfaceGetBaseAddressOfPlane(surface, plane))
               : reinterpret_cast<uintptr_t>(base);
    const size_t row = planes ? IOSurfaceGetBytesPerRowOfPlane(surface, plane) : IOSurfaceGetBytesPerRow(surface);
    if (!base || alloc_sz == 0 || !row || plane_ptr < reinterpret_cast<uintptr_t>(base)) {
        if (gDevice) {
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::IosurfaceTex, 0, "empty IOSurface base/row");
        }
        return nil;
    }

    snapmetal::runtime::TextureDescriptor td{};
    td.width = static_cast<uint32_t>(d.width);
    td.height = static_cast<uint32_t>(d.height);
    td.depth = static_cast<uint32_t>(d.depth);
    td.mip_levels = static_cast<uint32_t>(d.mipmapLevelCount);
    td.array_length = static_cast<uint32_t>(d.arrayLength);
    td.sample_count = static_cast<uint32_t>(d.sampleCount);
    td.pixel_format = static_cast<uint32_t>(d.pixelFormat);
    td.texture_type = static_cast<uint32_t>(d.textureType);
    td.usage = static_cast<uint32_t>(d.usage);
    td.resource_options = static_cast<uint32_t>(d.resourceOptions);
    td.swizzle_packed = pack_mtl_swizzle(d.swizzle);
    td.is_drawable = true;
    td.is_iosurface_ref_pin = true;

    const uint32_t fourcc = static_cast<uint32_t>(IOSurfaceGetPixelFormat(surface));
    const uint32_t surf_id = static_cast<uint32_t>(IOSurfaceGetID(surface));
    if (is_backboardd_process() && planes == 0u && fourcc == 0x42475241u &&
        IOSurfaceGetWidth(surface) == gScanoutModeWidth.load(std::memory_order_relaxed) &&
        IOSurfaceGetHeight(surface) == gScanoutModeHeight.load(std::memory_order_relaxed)) {
        note_recent_scanout_surface(surf_id, surface);
        td.is_display_scanout = ((td.usage & 0x4u) != 0u);
    }
    size_t p1_off = 0u;
    size_t p1_row = 0u;
    if (plane == 0u && planes >= 2u &&
        (td.pixel_format == 550u || td.pixel_format == 551u || fourcc == 0x62336138u)) {
        const uintptr_t p1_ptr = reinterpret_cast<uintptr_t>(IOSurfaceGetBaseAddressOfPlane(surface, 1));
        const size_t p1_bpr = IOSurfaceGetBytesPerRowOfPlane(surface, 1);
        if (p1_ptr > reinterpret_cast<uintptr_t>(base) && p1_bpr > 0u) {
            p1_off = static_cast<size_t>(p1_ptr - reinterpret_cast<uintptr_t>(base));
            p1_row = p1_bpr;
        }
    }
    IOSurfaceRef pinned_surface = (IOSurfaceRef)CFRetain(surface);
    std::shared_ptr<void> bo_pin(const_cast<void*>(static_cast<const void*>(pinned_surface)),
                                 [](void* p) {
                                     if (p) CFRelease(static_cast<CFTypeRef>(p));
                                 });
    auto t = gDevice->new_texture_on_iosurface(
        td, base, alloc_sz, static_cast<size_t>(plane_ptr - reinterpret_cast<uintptr_t>(base)), row,
        static_cast<uint32_t>(plane), static_cast<uint32_t>(planes), fourcc, surf_id, bo_pin,
        p1_off, p1_row);
    if (!t) {
        return nil;
    }
    t->host_pin = std::move(bo_pin);
    mark_once(gMarkSurf, 0x6711u);
    SnapMTLTexture* out = [SnapMTLTexture new];
    out->_tex = t;
    out->_surface = (IOSurfaceRef)CFRetain(surface);
    out->_iosurfacePlane = plane;
    return (id<MTLTexture>)out;
}
- (id<MTLTexture>)newTextureWithBytesNoCopy:(void*)bytes
                                     length:(NSUInteger)length
                                 descriptor:(MTLTextureDescriptor*)d
                                deallocator:(void (^)(void*, NSUInteger))deallocator {
    if (!bytes || !d) return nil;
    const NSUInteger row = [self requiredLinearTextureBytesPerRowForDescriptor:d];
    id<MTLBuffer> buf = [self newBufferWithBytesNoCopy:bytes
                                                length:length
                                               options:MTLResourceStorageModeShared
                                           deallocator:deallocator];
    if (!buf) return nil;
    return [buf newTextureWithDescriptor:d offset:0 bytesPerRow:row];
}
- (id)newTextureLayoutWithDescriptor:(MTLTextureDescriptor*)d isHeapOrBufferBacked:(BOOL)backed {
    (void)backed;
    if (!d || d.width == 0 || d.height == 0) return nil;
    snapmetal::gmem::PixelFormat pfmt = snapmetal::gmem::PixelFormat::Invalid;
    bool srgb = false;
    uint32_t bpp = 0u;
    if (!snapmetal::runtime::SnapDevice::map_offscreen_mtl_pixel_format(
            static_cast<uint32_t>(d.pixelFormat), &pfmt, &srgb, &bpp) ||
        bpp == 0u) {
        return nil;
    }
    const bool is_3d = (d.textureType == MTLTextureType3D);
    const uint32_t w = static_cast<uint32_t>(d.width);
    const uint32_t h = static_cast<uint32_t>(d.height);
    const uint32_t dp = static_cast<uint32_t>(d.depth ? d.depth : 1u);
    const uint32_t mips = static_cast<uint32_t>(d.mipmapLevelCount ? d.mipmapLevelCount : 1u);
    const uint32_t arr = static_cast<uint32_t>(
        (d.textureType == MTLTextureTypeCube)
            ? 6u
            : (d.textureType == MTLTextureTypeCubeArray ? (d.arrayLength ? d.arrayLength * 6u : 6u)
                                                        : (d.arrayLength ? d.arrayLength : 1u)));
    snapmetal::a750::LinearMipLayout lay{};
    uint32_t bw = 1u;
    uint32_t bh = 1u;
    if (snapmetal::runtime::SnapDevice::is_compressed_format(pfmt)) {
        snapmetal::runtime::SnapDevice::compressed_block_dims(pfmt, &bw, &bh);
        const uint32_t cmips = std::min(mips, snapmetal::a750::LinearMipLayout::kMaxMips);
        lay.mip_levels = cmips;
        uint64_t off = 0u;
        for (uint32_t l = 0u; l < cmips; ++l) {
            const uint32_t lw = std::max(1u, w >> l);
            const uint32_t lh = std::max(1u, h >> l);
            const uint32_t bx = (lw + bw - 1u) / bw;
            const uint32_t by = (lh + bh - 1u) / bh;
            const uint32_t lp =
                static_cast<uint32_t>((static_cast<uint64_t>(bx) * bpp + 63ull) & ~63ull);
            const uint64_t slice_b = static_cast<uint64_t>(lp) * by;
            lay.width[l] = lw;
            lay.height[l] = lh;
            lay.pitch[l] = lp;
            lay.offset[l] = off;
            lay.slice_stride[l] = slice_b;
            lay.level_bytes[l] = slice_b * std::max(1u, dp >> l);
            off = (off + lay.level_bytes[l] + 63ull) & ~63ull;
        }
        lay.layer_stride = (std::max<uint64_t>(off, 4096ull) + 4095ull) & ~4095ull;
        lay.total_bytes = lay.layer_stride * arr;
    } else {
        lay = snapmetal::a750::compute_linear_mip_layout(w, h, dp, bpp, mips, arr, 0u, is_3d);
    }
    if (lay.total_bytes == 0u) return nil;
    SnapMTLTextureLayout* out = [SnapMTLTextureLayout new];
    out->_layout = lay;
    out->_alignment = 4096u;
    out->_size = static_cast<NSUInteger>((lay.total_bytes + 4095u) & ~4095ull);
    out->_bpp = bpp;
    out->_blockW = bw;
    out->_blockH = bh;
    out->_arrayLength = arr;
    out->_is3D = is_3d ? YES : NO;
    return out;
}
- (id)newResourceGroupFromResources:(const id __unsafe_unretained[])resources count:(NSUInteger)count {
    SnapMTLResourceGroup* grp = [SnapMTLResourceGroup new];
    NSMutableArray* held = [NSMutableArray arrayWithCapacity:count];
    for (NSUInteger i = 0; i < count; ++i) {
        if (resources && resources[i]) [held addObject:resources[i]];
    }
    grp.resources = held;
    return grp;
}
- (id)newPipelineLibraryWithFilePath:(NSString*)path error:(NSError**)error {
    if (!gDevice) {
        if (error) *error = make_mtl_error(@"device unavailable");
        return nil;
    }
    const std::string p = (path && path.UTF8String) ? path.UTF8String : "";
    std::string err;
    auto pl = gDevice->new_pipeline_library(p, "", &err);
    if (!pl) {
        if (error) {
            *error = make_mtl_error(err.empty() ? @"failed to open pipeline library"
                                                : [NSString stringWithUTF8String:err.c_str()]);
        }
        return nil;
    }
    SnapMTLPipelineLibrary* out = [SnapMTLPipelineLibrary new];
    out->_pl = std::move(pl);
    if (error) *error = nil;
    return out;
}
- (id<MTLLibrary>)newLibraryWithData:(dispatch_data_t)data error:(NSError**)error {
    if (!data || !gDevice) {
        if (error) *error = make_mtl_error(@"invalid library data");
        return nil;
    }
    const void* bytes = nullptr;
    size_t sz = 0;
    dispatch_data_t mapped = dispatch_data_create_map(data, &bytes, &sz);
    (void)mapped;
    if (!bytes || sz == 0u) {
        if (error) *error = make_mtl_error(@"empty library data");
        return nil;
    }
    std::string err;
    auto lib = gDevice->new_library(static_cast<const uint8_t*>(bytes), sz, &err);
    if (!lib) {
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return nil;
    }
    mark_once(gMarkLib, 0x6702u);
    SnapMTLLibrary* out = [SnapMTLLibrary new];
    out->_lib = lib;
    if (error) *error = nil;
    return (id<MTLLibrary>)out;
}
- (id<MTLLibrary>)newLibraryWithFile:(NSString*)path error:(NSError**)error {
    NSError* readErr = nil;
    NSData* d = path ? [NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:&readErr] : nil;
    if (!d) {
        if (error) *error = readErr;
        if (gDevice) {
            const char* base = (path && path.lastPathComponent.UTF8String)
                                   ? path.lastPathComponent.UTF8String
                                   : "null";
            const char* edesc = (readErr && readErr.localizedDescription.UTF8String)
                                    ? readErr.localizedDescription.UTF8String
                                    : "open-fail";
            char extra[160]{};
            std::snprintf(extra, sizeof(extra), "open %s err=%ld %s",
                          base, readErr ? static_cast<long>(readErr.code) : static_cast<long>(errno),
                          edesc);
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::LibLoad, 0,
                                  path ? std::string("open ") + base : "null path");
            gDevice->emit_client_diag_row("LIB", extra);
        }
        return nil;
    }
    std::string err;
    auto lib = gDevice->new_library(static_cast<const uint8_t*>(d.bytes), d.length, &err);
    if (!lib) {
        if (gDevice) {
            const char* base = (path && path.lastPathComponent.UTF8String)
                                   ? path.lastPathComponent.UTF8String
                                   : "null";
            uint32_t magic = 0u;
            if (d.bytes && d.length >= 4u) {
                std::memcpy(&magic, d.bytes, sizeof(magic));
            }
            char extra[160]{};
            std::snprintf(extra, sizeof(extra), "parse %s m=%08x %s",
                          base, magic, err.empty() ? "parse-fail" : err.c_str());
            gDevice->emit_client_diag_row("LIB", extra);
        }
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return nil;
    }
    mark_once(gMarkLib, 0x6702u);
    SnapMTLLibrary* out = [SnapMTLLibrary new];
    out->_lib = lib;
    if (error) *error = nil;
    return (id<MTLLibrary>)out;
}
- (id<MTLLibrary>)newLibraryWithURL:(NSURL*)url error:(NSError**)error {
    if (!url.isFileURL) {
        if (error) *error = make_mtl_error(@"file URL required");
        return nil;
    }
    return [self newLibraryWithFile:url.path error:error];
}
- (id<MTLLibrary>)newDefaultLibraryWithBundle:(NSBundle*)bundle error:(NSError**)error {
    NSURL* url = [bundle URLForResource:@"default" withExtension:@"metallib"];
    if (!url) {
        if (error) *error = make_mtl_error(@"missing default.metallib");
        return nil;
    }
    return [self newLibraryWithURL:url error:error];
}
- (id<MTLLibrary>)newDefaultLibrary {
    return [self newDefaultLibraryWithBundle:[NSBundle mainBundle] error:nil];
}
- (id<MTLLibrary>)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor*)d
                                             error:(NSError**)error {
    if (!d) {
        if (error) *error = make_mtl_error(@"nil stitched library descriptor");
        return nil;
    }
    std::vector<std::shared_ptr<snapmetal::runtime::SnapFunction>> blocks;
    if (d.functions) {
        blocks.reserve(d.functions.count);
        for (id<MTLFunction> f in d.functions) {
            if ([(id)f isKindOfClass:[SnapMTLFunction class]] && ((SnapMTLFunction*)f)->_fn) {
                blocks.push_back(((SnapMTLFunction*)f)->_fn);
            }
        }
    }
    SnapMTLLibrary* lib = [SnapMTLLibrary new];
    lib->_stitchedFunctions = [NSMutableDictionary dictionary];
    for (MTLFunctionStitchingGraph* graph in d.functionGraphs) {
        if (!graph || !graph.functionName.length) continue;
        MTLFunctionStitchingFunctionNode* root_node = graph.outputNode;
        if (!root_node && graph.nodes.count > 0) {
            root_node = graph.nodes.lastObject;
        }
        if (!root_node) continue;

        auto fn = std::make_shared<snapmetal::runtime::SnapFunction>();
        fn->name = graph.functionName.UTF8String;
        fn->stage = snapmetal::compiler::ShaderStage::Fragment;
        fn->is_stitched = true;
        fn->stitch_blocks = blocks;

        std::unordered_map<const void*, uint32_t> node_to_idx;
        std::function<uint32_t(id, uint32_t)> lower_node = [&](id node, uint32_t depth) -> uint32_t {
            if (!node || depth > 64u) {
                const uint32_t idx = static_cast<uint32_t>(fn->stitch_nodes.size());
                snapmetal::compiler::StitchGraphNodeSpec spec{};
                spec.is_input = true;
                spec.input_index = 0u;
                fn->stitch_nodes.push_back(std::move(spec));
                return idx;
            }
            const void* key = (__bridge const void*)node;
            auto it = node_to_idx.find(key);
            if (it != node_to_idx.end()) return it->second;

            if ([node isKindOfClass:[MTLFunctionStitchingInputNode class]]) {
                MTLFunctionStitchingInputNode* inNode = (MTLFunctionStitchingInputNode*)node;
                const uint32_t idx = static_cast<uint32_t>(fn->stitch_nodes.size());
                snapmetal::compiler::StitchGraphNodeSpec spec{};
                spec.is_input = true;
                spec.input_index = static_cast<uint32_t>(inNode.argumentIndex);
                fn->stitch_nodes.push_back(std::move(spec));
                node_to_idx[key] = idx;
                return idx;
            }
            if ([node isKindOfClass:[MTLFunctionStitchingFunctionNode class]]) {
                MTLFunctionStitchingFunctionNode* fnNode = (MTLFunctionStitchingFunctionNode*)node;
                std::vector<uint32_t> arg_indices;
                if (fnNode.arguments) {
                    arg_indices.reserve(fnNode.arguments.count);
                    for (id arg in fnNode.arguments) {
                        arg_indices.push_back(lower_node(arg, depth + 1u));
                    }
                }
                const uint32_t idx = static_cast<uint32_t>(fn->stitch_nodes.size());
                snapmetal::compiler::StitchGraphNodeSpec spec{};
                spec.is_input = false;
                spec.func_name = fnNode.name ? fnNode.name.UTF8String : "";
                spec.arg_nodes = std::move(arg_indices);
                fn->stitch_nodes.push_back(std::move(spec));
                node_to_idx[key] = idx;
                return idx;
            }
            const uint32_t idx = static_cast<uint32_t>(fn->stitch_nodes.size());
            snapmetal::compiler::StitchGraphNodeSpec spec{};
            spec.is_input = true;
            spec.input_index = 0u;
            fn->stitch_nodes.push_back(std::move(spec));
            node_to_idx[key] = idx;
            return idx;
        };

        fn->stitch_root = lower_node(root_node, 0u);
        SnapMTLFunction* sfn = [SnapMTLFunction new];
        sfn->_fn = fn;
        sfn->_ftype = MTLFunctionTypeVisible;
        lib->_stitchedFunctions[graph.functionName] = sfn;
    }
    mark_once(gMarkLib, 0x6702u);
    if (error) *error = nil;
    return (id<MTLLibrary>)lib;
}
- (void)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor*)d
                       completionHandler:(MTLNewLibraryCompletionHandler)handler {
    MTLStitchedLibraryDescriptor* dCopy = [d copy];
    dispatch_async(snapmetal_compile_queue(), ^{
        NSError* err = nil;
        id<MTLLibrary> lib = [self newLibraryWithStitchedDescriptor:dCopy error:&err];
        if (handler) handler(lib, err);
    });
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor*)d
                                                              error:(NSError**)error {
    return [self newRenderPipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:error];
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor*)d
                                                           options:(MTLPipelineOption)options
                                                        reflection:(MTLAutoreleasedRenderPipelineReflection*)refl
                                                             error:(NSError**)error {
    if (refl) *refl = nil;
    if (!d || !gDevice || ![(id)d.vertexFunction isKindOfClass:[SnapMTLFunction class]] ||
        (d.fragmentFunction && ![(id)d.fragmentFunction isKindOfClass:[SnapMTLFunction class]])) {
        if (gDevice) {
            const std::string vs_kind =
                !d ? "null_desc"
                   : (!d.vertexFunction ? "nil_vs"
                                        : ([(id)d.vertexFunction isKindOfClass:[SnapMTLFunction class]]
                                               ? "ok_vs"
                                               : "foreign_vs"));
            const std::string fs_kind =
                (!d || !d.fragmentFunction)
                    ? "nil_fs"
                    : ([(id)d.fragmentFunction isKindOfClass:[SnapMTLFunction class]] ? "ok_fs"
                                                                                      : "foreign_fs");
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::PipeBadDesc, 0,
                                  vs_kind + " " + fs_kind);
        }
        if (error) *error = make_mtl_error(@"missing or foreign shader function");
        return nil;
    }
    snapmetal::runtime::SnapRenderPipelineDesc pd{};
    if (!build_render_pipeline_desc(d, pd)) {
        if (error) *error = make_mtl_error(@"invalid render pipeline descriptor");
        return nil;
    }
    pd.fail_on_binary_archive_miss = (options & MTLPipelineOptionFailOnBinaryArchiveMiss) != 0;

    std::string err;
    auto pipe = gDevice->new_render_pipeline(pd, &err);
    if (!pipe) {
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return nil;
    }
    mark_once(gMarkPipe, 0x6710u);
    SnapMTLRenderPipeline* out = [SnapMTLRenderPipeline new];
    out->_pipe = pipe;
    out->_origDesc = std::move(pd);
    out->_origDesc.fail_on_binary_archive_miss = false;
    out->_hasOrigDesc = YES;
    out->_supportICB = pipe->support_indirect_command_buffers ? YES : NO;
    if ([d respondsToSelector:@selector(shaderValidation)]) {
        out->_shaderValidation = d.shaderValidation;
    }
    if (refl) {
        SnapMTLRenderPipelineReflection* r = [SnapMTLRenderPipelineReflection new];
        NSMutableArray<MTLArgument*>* vArgs = [NSMutableArray array];
        NSMutableArray<MTLArgument*>* fArgs = [NSMutableArray array];
        r->_vertexBindings = build_bindings_from_compiled_shader(pipe->vs, vArgs);
        r->_fragmentBindings = build_bindings_from_compiled_shader(pipe->fs, fArgs);
        r->_vertexArguments = vArgs;
        r->_fragmentArguments = fArgs;
        *refl = r;
    }
    if (error) *error = nil;
    return (id<MTLRenderPipelineState>)out;
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor*)d
                                                               options:(MTLPipelineOption)options
                                                            reflection:(MTLAutoreleasedRenderPipelineReflection*)refl
                                                                 error:(NSError**)error {
    if (refl) *refl = nil;
    if (!d || !gDevice || !snap_is_cls((id)d.tileFunction, gClsSnapFunction)) {
        if (error) *error = make_mtl_error(@"missing or foreign tileFunction");
        return nil;
    }
    snapmetal::runtime::SnapTilePipelineDesc td{};
    if (!build_tile_pipeline_desc(d, td)) {
        if (error) *error = make_mtl_error(@"invalid tile pipeline descriptor");
        return nil;
    }
    td.fail_on_binary_archive_miss = (options & MTLPipelineOptionFailOnBinaryArchiveMiss) != 0;
    std::string err;
    auto pipe = gDevice->new_tile_pipeline(td, &err);
    if (!pipe) {
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return nil;
    }
    mark_once(gMarkPipe, 0x6710u);
    SnapMTLTilePipeline* out = [SnapMTLTilePipeline new];
    out->_pipe = pipe;
    out->_origDesc = std::move(td);
    out->_origDesc.fail_on_binary_archive_miss = false;
    out->_hasOrigDesc = YES;
    if ([d respondsToSelector:@selector(shaderValidation)]) {
        out->_shaderValidation = d.shaderValidation;
    }
    if (refl) {
        SnapMTLRenderPipelineReflection* r = [SnapMTLRenderPipelineReflection new];
        NSMutableArray<MTLArgument*>* tArgs = [NSMutableArray array];
        r->_tileBindings = build_bindings_from_compiled_shader(pipe->tile_shader, tArgs);
        r->_tileArguments = tArgs;
        *refl = r;
    }
    if (error) *error = nil;
    return (id<MTLRenderPipelineState>)out;
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor*)d
                                                                 error:(NSError**)error {
    return [self newRenderPipelineStateWithTileDescriptor:d
                                                  options:MTLPipelineOptionNone
                                               reflection:nil
                                                    error:error];
}
- (void)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor*)d
                                         options:(MTLPipelineOption)options
                               completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)handler {
    MTLTileRenderPipelineDescriptor* dCopy = [d copy];
    dispatch_async(snapmetal_compile_queue(), ^{
        NSError* err = nil;
        MTLRenderPipelineReflection* refl = nil;
        id<MTLRenderPipelineState> p = [self newRenderPipelineStateWithTileDescriptor:dCopy
                                                                              options:options
                                                                           reflection:&refl
                                                                                error:&err];
        if (handler) handler(p, refl, err);
    });
}
- (void)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor*)d
                               completionHandler:(MTLNewRenderPipelineStateCompletionHandler)handler {
    MTLTileRenderPipelineDescriptor* dCopy = [d copy];
    dispatch_async(snapmetal_compile_queue(), ^{
        NSError* err = nil;
        id<MTLRenderPipelineState> p = [self newRenderPipelineStateWithTileDescriptor:dCopy error:&err];
        if (handler) handler(p, err);
    });
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor*)d
                                                               options:(MTLPipelineOption)options
                                                            reflection:(MTLAutoreleasedRenderPipelineReflection*)refl
                                                                 error:(NSError**)error {
    if (refl) *refl = nil;
    if (!d || !gDevice) {
        if (error) *error = make_mtl_error(@"missing mesh pipeline descriptor");
        return nil;
    }
    snapmetal::runtime::SnapMeshPipelineDesc md{};
    if (!build_mesh_pipeline_desc(d, md)) {
        if (error) *error = make_mtl_error(@"missing or foreign meshFunction");
        return nil;
    }
    md.fail_on_binary_archive_miss = (options & MTLPipelineOptionFailOnBinaryArchiveMiss) != 0;
    std::string err;
    auto mpipe = gDevice->new_mesh_render_pipeline(md, &err);
    if (!mpipe) {
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return nil;
    }
    mark_once(gMarkPipe, 0x6710u);
    SnapMTLRenderPipeline* out = [SnapMTLRenderPipeline new];
    out->_meshPipe = mpipe;
    out->_pipe = mpipe->raster_rpipe;
    out->_origMeshDesc = std::move(md);
    out->_origMeshDesc.fail_on_binary_archive_miss = false;
    out->_hasOrigMeshDesc = YES;
    out->_maxMeshGrid =
        ([d respondsToSelector:@selector(maxTotalThreadgroupsPerMeshGrid)] &&
         d.maxTotalThreadgroupsPerMeshGrid > 0)
            ? d.maxTotalThreadgroupsPerMeshGrid
            : 1024u;
    if ([d respondsToSelector:@selector(shaderValidation)]) {
        out->_shaderValidation = d.shaderValidation;
    }
    if (refl) {
        SnapMTLRenderPipelineReflection* r = [SnapMTLRenderPipelineReflection new];
        NSMutableArray<MTLArgument*>* fArgs = [NSMutableArray array];
        if (mpipe->has_object_shader) {
            r->_objectBindings = build_bindings_from_compiled_shader(mpipe->object_shader, nil);
        }
        r->_meshBindings = build_bindings_from_compiled_shader(mpipe->mesh_shader, nil);
        r->_fragmentBindings = build_bindings_from_compiled_shader(mpipe->fs, fArgs);
        r->_fragmentArguments = fArgs;
        *refl = r;
    }
    if (error) *error = nil;
    return (id<MTLRenderPipelineState>)out;
}
- (void)newRenderPipelineStateWithMeshDescriptor:(MTLMeshRenderPipelineDescriptor*)d
                                         options:(MTLPipelineOption)options
                               completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)handler {
    MTLMeshRenderPipelineDescriptor* dCopy = [d copy];
    dispatch_async(snapmetal_compile_queue(), ^{
        NSError* err = nil;
        MTLRenderPipelineReflection* refl = nil;
        id<MTLRenderPipelineState> p = [self newRenderPipelineStateWithMeshDescriptor:dCopy
                                                                              options:options
                                                                           reflection:&refl
                                                                                error:&err];
        if (handler) handler(p, refl, err);
    });
}
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor*)d
                           completionHandler:(MTLNewRenderPipelineStateCompletionHandler)handler {
    MTLRenderPipelineDescriptor* dCopy = [d copy];
    dispatch_async(snapmetal_compile_queue(), ^{
        NSError* err = nil;
        id<MTLRenderPipelineState> p = [self newRenderPipelineStateWithDescriptor:dCopy error:&err];
        if (handler) handler(p, err);
    });
}
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor*)d
                                     options:(MTLPipelineOption)options
                           completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)handler {
    MTLRenderPipelineDescriptor* dCopy = [d copy];
    dispatch_async(snapmetal_compile_queue(), ^{
        NSError* err = nil;
        MTLRenderPipelineReflection* refl = nil;
        id<MTLRenderPipelineState> p = [self newRenderPipelineStateWithDescriptor:dCopy
                                                                          options:options
                                                                       reflection:&refl
                                                                            error:&err];
        if (handler) handler(p, refl, err);
    });
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)fn error:(NSError**)error {
    return [self newComputePipelineStateWithFunction:fn options:MTLPipelineOptionNone reflection:nil error:error];
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)fn
                                                           options:(MTLPipelineOption)options
                                                        reflection:(MTLAutoreleasedComputePipelineReflection*)refl
                                                             error:(NSError**)error {
    if (refl) *refl = nil;
    if (!gDevice || ![(id)fn isKindOfClass:[SnapMTLFunction class]]) {
        if (gDevice) {
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::PipeBadDesc, 0,
                                  fn ? "foreign_cs" : "nil_cs");
            gDevice->flush_diag_rows(true);
        }
        if (error) *error = make_mtl_error(@"foreign compute function");
        return nil;
    }
    auto sfn = ((SnapMTLFunction*)fn)->_fn;
    const bool fail_on_miss = (options & MTLPipelineOptionFailOnBinaryArchiveMiss) != 0;
    std::string err;
    auto pipe = gDevice->new_compute_pipeline(sfn, &err, {}, {}, {}, fail_on_miss, false, 0u);
    if (!pipe) {
        if (gDevice) gDevice->flush_diag_rows(true);
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return nil;
    }
    mark_once(gMarkPipe, 0x6710u);
    SnapMTLComputePipeline* out = [SnapMTLComputePipeline new];
    out->_pipe = pipe;
    out->_origFn = sfn;
    if (refl) {
        SnapMTLComputePipelineReflection* r = [SnapMTLComputePipelineReflection new];
        NSMutableArray<MTLArgument*>* args = [NSMutableArray array];
        r->_bindings = build_bindings_from_compiled_shader(pipe->cs, args);
        r->_arguments = args;
        *refl = r;
    }
    if (error) *error = nil;
    return (id<MTLComputePipelineState>)out;
}
- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)fn
                          completionHandler:(MTLNewComputePipelineStateCompletionHandler)handler {
    dispatch_async(snapmetal_compile_queue(), ^{
        NSError* err = nil;
        id<MTLComputePipelineState> p = [self newComputePipelineStateWithFunction:fn error:&err];
        if (handler) handler(p, err);
    });
}
- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)fn
                                    options:(MTLPipelineOption)options
                          completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)handler {
    dispatch_async(snapmetal_compile_queue(), ^{
        NSError* err = nil;
        MTLComputePipelineReflection* refl = nil;
        id<MTLComputePipelineState> p = [self newComputePipelineStateWithFunction:fn
                                                                          options:options
                                                                       reflection:&refl
                                                                            error:&err];
        if (handler) handler(p, refl, err);
    });
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor*)d
                                                               error:(NSError**)error {
    return [self newComputePipelineStateWithDescriptor:d
                                               options:MTLPipelineOptionNone
                                            reflection:nil
                                                 error:error];
}
- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor*)d
                            completionHandler:(MTLNewComputePipelineStateCompletionHandler)handler {
    MTLComputePipelineDescriptor* dCopy = [d copy];
    dispatch_async(snapmetal_compile_queue(), ^{
        NSError* err = nil;
        id<MTLComputePipelineState> p = [self newComputePipelineStateWithDescriptor:dCopy error:&err];
        if (handler) handler(p, err);
    });
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor*)d
                                                             options:(MTLPipelineOption)options
                                                          reflection:(MTLAutoreleasedComputePipelineReflection*)refl
                                                               error:(NSError**)error {
    if (refl) *refl = nil;
    if (!d || !d.computeFunction) {
        if (gDevice) {
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::PipeBadDesc, 0,
                                  !d ? "cs_null_desc" : "cs_nil_fn");
            gDevice->flush_diag_rows(true);
        }
        if (error) *error = make_mtl_error(@"missing computeFunction");
        return nil;
    }
    if (!gDevice || ![(id)d.computeFunction isKindOfClass:[SnapMTLFunction class]]) {
        if (error) *error = make_mtl_error(@"foreign computeFunction");
        return nil;
    }
    auto sfn = ((SnapMTLFunction*)d.computeFunction)->_fn;
    std::vector<std::pair<std::string, std::shared_ptr<snapmetal::runtime::SnapFunction>>> linked_cs;
    if ([d respondsToSelector:@selector(linkedFunctions)]) {
        extract_linked_functions(d.linkedFunctions, linked_cs);
    }
    std::vector<std::shared_ptr<snapmetal::runtime::SnapBinaryArchive>> archives;
    if ([d respondsToSelector:@selector(binaryArchives)]) {
        extract_binary_archives(d.binaryArchives, archives);
    }
    std::vector<std::shared_ptr<snapmetal::runtime::SnapDynamicLibrary>> dylibs;
    if ([d respondsToSelector:@selector(preloadedLibraries)]) {
        extract_dynamic_libraries(d.preloadedLibraries, dylibs);
    }
    if ([d respondsToSelector:@selector(insertLibraries)]) {
        extract_dynamic_libraries(d.insertLibraries, dylibs);
    }
    const bool fail_on_miss = (options & MTLPipelineOptionFailOnBinaryArchiveMiss) != 0;
    const bool support_icb =
        ([d respondsToSelector:@selector(supportIndirectCommandBuffers)] &&
         d.supportIndirectCommandBuffers)
            ? true
            : false;
    const uint32_t max_threads =
        ([d respondsToSelector:@selector(maxTotalThreadsPerThreadgroup)] &&
         d.maxTotalThreadsPerThreadgroup > 0)
            ? static_cast<uint32_t>(std::min<NSUInteger>(d.maxTotalThreadsPerThreadgroup, 1024u))
            : 0u;
    std::string err;
    auto pipe = gDevice->new_compute_pipeline(sfn, &err, linked_cs, archives, dylibs,
                                              fail_on_miss, support_icb, max_threads);
    if (!pipe) {
        if (gDevice) gDevice->flush_diag_rows(true);
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return nil;
    }
    mark_once(gMarkPipe, 0x6710u);
    SnapMTLComputePipeline* out = [SnapMTLComputePipeline new];
    out->_pipe = pipe;
    out->_origFn = sfn;
    out->_origLinked = std::move(linked_cs);
    out->_origArchives = std::move(archives);
    out->_origDylibs = std::move(dylibs);
    if ([d respondsToSelector:@selector(shaderValidation)]) {
        out->_shaderValidation = d.shaderValidation;
    }
    if (refl) {
        SnapMTLComputePipelineReflection* r = [SnapMTLComputePipelineReflection new];
        NSMutableArray<MTLArgument*>* args = [NSMutableArray array];
        r->_bindings = build_bindings_from_compiled_shader(pipe->cs, args);
        r->_arguments = args;
        *refl = r;
    }
    if (error) *error = nil;
    return (id<MTLComputePipelineState>)out;
}
- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor*)d
                                      options:(MTLPipelineOption)options
                            completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)handler {
    MTLComputePipelineDescriptor* dCopy = [d copy];
    dispatch_async(snapmetal_compile_queue(), ^{
        NSError* err = nil;
        MTLComputePipelineReflection* refl = nil;
        id<MTLComputePipelineState> p = [self newComputePipelineStateWithDescriptor:dCopy
                                                                             options:options
                                                                          reflection:&refl
                                                                               error:&err];
        if (handler) handler(p, refl, err);
    });
}
- (id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor*)d {
    snapmetal::a750::SamplerDesc sd{};
    BOOL supportArgBuf = NO;
    BOOL lodAverage = NO;
    if (d) {
        sd.min_filter = (d.minFilter == MTLSamplerMinMagFilterNearest)
                          ? snapmetal::a750::TexFilter::Nearest
                          : snapmetal::a750::TexFilter::Linear;
        sd.mag_filter = (d.magFilter == MTLSamplerMinMagFilterNearest)
                          ? snapmetal::a750::TexFilter::Nearest
                          : snapmetal::a750::TexFilter::Linear;
        auto wrap = [](MTLSamplerAddressMode m) {
            switch (m) {
            case MTLSamplerAddressModeMirrorClampToEdge: return snapmetal::a750::TexWrap::MirrorClampToEdge;
            case MTLSamplerAddressModeRepeat: return snapmetal::a750::TexWrap::Repeat;
            case MTLSamplerAddressModeMirrorRepeat: return snapmetal::a750::TexWrap::MirrorRepeat;
            case MTLSamplerAddressModeClampToZero:
            case MTLSamplerAddressModeClampToBorderColor: return snapmetal::a750::TexWrap::ClampToBorder;
            default: return snapmetal::a750::TexWrap::ClampToEdge;
            }
        };
        sd.wrap_s = wrap(d.sAddressMode);
        sd.wrap_t = wrap(d.tAddressMode);
        sd.wrap_r = wrap(d.rAddressMode);
        sd.normalized_coords = d.normalizedCoordinates;
        if (d.mipFilter == MTLSamplerMipFilterNotMipmapped || !sd.normalized_coords) {
            sd.mip_linear = false;
            sd.mip_none = true;
            sd.min_lod = 0.0f;
            sd.max_lod = 0.0f;
        } else {
            sd.mip_linear = (d.mipFilter == MTLSamplerMipFilterLinear);
            sd.mip_none = false;
            sd.min_lod = d.lodMinClamp;
            sd.max_lod = d.lodMaxClamp;
        }
        sd.max_anisotropy = static_cast<uint8_t>(std::clamp<NSUInteger>(d.maxAnisotropy, 1u, 16u));
        sd.compare_func = static_cast<snapmetal::a750::CompareFunc>(d.compareFunction & 0x7u);
        sd.compare_enable = (d.compareFunction != MTLCompareFunctionNever);
        if ([d respondsToSelector:@selector(reductionMode)]) {
            sd.reduction_mode = static_cast<uint8_t>(d.reductionMode);
        }
        if ([d respondsToSelector:@selector(lodBias)]) {
            sd.lod_bias = d.lodBias;
        }
        if ([d respondsToSelector:@selector(supportArgumentBuffers)]) {
            supportArgBuf = d.supportArgumentBuffers;
        }
        if ([d respondsToSelector:@selector(lodAverage)]) {
            lodAverage = d.lodAverage;
        }
        const bool is_clamp_zero = (d.sAddressMode == MTLSamplerAddressModeClampToZero ||
                                    d.tAddressMode == MTLSamplerAddressModeClampToZero ||
                                    d.rAddressMode == MTLSamplerAddressModeClampToZero);
        if (is_clamp_zero) {
            sd.border_color = snapmetal::a750::FastBorderColor::TransparentBlack;
        } else {
            switch (d.borderColor) {
            case MTLSamplerBorderColorOpaqueBlack:
                sd.border_color = snapmetal::a750::FastBorderColor::OpaqueBlack;
                break;
            case MTLSamplerBorderColorOpaqueWhite:
                sd.border_color = snapmetal::a750::FastBorderColor::OpaqueWhite;
                break;
            default:
                sd.border_color = snapmetal::a750::FastBorderColor::TransparentBlack;
                break;
            }
        }
    }
    SnapMTLSampler* out = [SnapMTLSampler new];
    out->_samp = gDevice ? gDevice->new_sampler(sd) : nullptr;
    out->_supportArgBuf = supportArgBuf;
    out->_lodAverage = lodAverage;
    if (d && d.label) out->_label = [d.label copy];
    return (id<MTLSamplerState>)out;
}
- (id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor*)d {
    auto ds = std::make_shared<snapmetal::runtime::SnapDepthStencil>();
    if (d) {
        ds->depth_write = d.depthWriteEnabled;
        ds->depth_compare = static_cast<snapmetal::a750::CompareFunc>(d.depthCompareFunction & 0x7u);
        auto fill_face = [](MTLStencilDescriptor* sd, snapmetal::a750::StencilFaceState* out) {
            if (!sd || !out) return;
            out->compare = static_cast<snapmetal::a750::CompareFunc>(sd.stencilCompareFunction & 0x7u);
            out->fail_op = static_cast<snapmetal::a750::StencilOp>(sd.stencilFailureOperation & 0x7u);
            out->depth_fail_op = static_cast<snapmetal::a750::StencilOp>(sd.depthFailureOperation & 0x7u);
            out->pass_op = static_cast<snapmetal::a750::StencilOp>(sd.depthStencilPassOperation & 0x7u);
            out->read_mask = static_cast<uint8_t>(sd.readMask & 0xffu);
            out->write_mask = static_cast<uint8_t>(sd.writeMask & 0xffu);
        };
        auto face_active = [](const snapmetal::a750::StencilFaceState& f) noexcept -> bool {
            return (f.compare != snapmetal::a750::CompareFunc::Always) ||
                   (f.write_mask != 0u &&
                    (f.fail_op != snapmetal::a750::StencilOp::Keep ||
                     f.depth_fail_op != snapmetal::a750::StencilOp::Keep ||
                     f.pass_op != snapmetal::a750::StencilOp::Keep));
        };
        fill_face(d.frontFaceStencil, &ds->front_stencil);
        fill_face(d.backFaceStencil, &ds->back_stencil);
        ds->stencil_enable = face_active(ds->front_stencil) || face_active(ds->back_stencil);
    }
    SnapMTLDepthStencil* out = [SnapMTLDepthStencil new];
    out->_ds = ds;
    if (d && d.label) out->_label = [d.label copy];
    return (id<MTLDepthStencilState>)out;
}
- (id<MTLEvent>)newEvent { return (id<MTLEvent>)[SnapMTLEvent new]; }
- (id<MTLSharedEvent>)newSharedEvent { return (id<MTLSharedEvent>)[SnapMTLSharedEvent new]; }
- (id<MTLSharedEvent>)newSharedEventWithOptions:(NSInteger)options {
    return (id<MTLSharedEvent>)[[SnapMTLSharedEvent alloc] initWithOptions:options];
}
- (id<MTLSharedEvent>)newSharedEventWithMachPort:(mach_port_t)port {
    return (id<MTLSharedEvent>)[[SnapMTLSharedEvent alloc] initWithMachPort:port];
}
- (id<MTLSharedEvent>)newSharedEventWithHandle:(MTLSharedEventHandle*)sharedEventHandle {
    if (!sharedEventHandle) return nil;
    // Prefer real kernel Mach eventPort first (handles Apple's native MTLSharedEventHandle
    // across XPC and SnapMTLSharedEventHandle uniformly, coalescing via gSharedEventByPort!).
    if ([sharedEventHandle respondsToSelector:@selector(eventPort)]) {
        const mach_port_t mp = reinterpret_cast<mach_port_t (*)(id, SEL)>(objc_msgSend)(
            sharedEventHandle, @selector(eventPort));
        if (mp != MACH_PORT_NULL) {
            SnapMTLSharedEvent* se = [[SnapMTLSharedEvent alloc] initWithMachPort:mp];
            if (se && [sharedEventHandle respondsToSelector:@selector(label)]) {
                NSString* lbl = sharedEventHandle.label;
                if (lbl) se->_label = [lbl copy];
            }
            return (id<MTLSharedEvent>)se;
        }
    }
    if ([sharedEventHandle isKindOfClass:[SnapMTLSharedEventHandle class]]) {
        SnapMTLSharedEventHandle* h = (SnapMTLSharedEventHandle*)sharedEventHandle;
        SnapMTLSharedEvent* se = [[SnapMTLSharedEvent alloc] _initWithoutIOSurfaceEvent];
        if (!se) return nil;
        if (h->_ev) {
            se->_ev = h->_ev;
        } else if (h->_eventHandleId != 0u) {
            auto found = lookup_shared_event_by_handle(h->_eventHandleId);
            if (found) {
                se->_ev = std::move(found);
            } else {
                se->_ev->set_signaled_value(h->_initialValue);
                std::lock_guard<std::mutex> lock(gSharedEventRegistryMu);
                gSharedEventRegistry[h->_eventHandleId] = se->_ev;
            }
        } else {
            se->_ev->set_signaled_value(h->_initialValue);
        }
        if (h->_iosurfaceEvent) {
            [se _attachIOSurfaceSharedEvent:h->_iosurfaceEvent
                                     origin:snapmetal::runtime::SnapSharedEvent::Origin::ImportedExternal];
        }
        if (h->_handleLabel) se->_label = [h->_handleLabel copy];
        return (id<MTLSharedEvent>)se;
    }
    return (id<MTLSharedEvent>)[[SnapMTLSharedEvent alloc] _initWithoutIOSurfaceEvent];
}
- (id<MTLTexture>)newSharedTextureWithDescriptor:(MTLTextureDescriptor*)d {
    if (!d) return nil;
    snapmetal::gmem::PixelFormat pf = snapmetal::gmem::PixelFormat::Invalid;
    bool srgb = false;
    uint32_t bpp = 4u;
    const bool mapped = snapmetal::runtime::SnapDevice::map_mtl_pixel_format(
        static_cast<uint32_t>(d.pixelFormat), &pf, &srgb, &bpp);
    if (bpp == 0u) bpp = 4u;
    const NSUInteger w = d.width ? d.width : 1u;
    const NSUInteger h = d.height ? d.height : 1u;
    NSUInteger h_rows = h;
    if (mapped && snapmetal::runtime::SnapDevice::is_compressed_format(pf)) {
        uint32_t bw = 4u, bh = 4u;
        snapmetal::runtime::SnapDevice::compressed_block_dims(pf, &bw, &bh);
        h_rows = (h + bh - 1u) / bh;
        if (h_rows == 0u) h_rows = 1u;
    }
    const NSUInteger row = [self requiredLinearTextureBytesPerRowForDescriptor:d];
    const NSUInteger allocSize = row * h_rows;
    NSMutableDictionary* props = [@{
        (__bridge NSString*)kIOSurfaceWidth : @(w),
        (__bridge NSString*)kIOSurfaceHeight : @(h),
        (__bridge NSString*)kIOSurfaceBytesPerElement : @(bpp),
        (__bridge NSString*)kIOSurfaceBytesPerRow : @(row),
        (__bridge NSString*)kIOSurfaceAllocSize : @(allocSize),
    } mutableCopy];
    if (d.pixelFormat == MTLPixelFormatBGRA8Unorm || d.pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB) {
        props[(__bridge NSString*)kIOSurfacePixelFormat] = @(0x42475241u /* 'BGRA' */);
    } else if (d.pixelFormat == MTLPixelFormatRGBA8Unorm ||
               d.pixelFormat == MTLPixelFormatRGBA8Unorm_sRGB) {
        props[(__bridge NSString*)kIOSurfacePixelFormat] = @(0x52474241u /* 'RGBA' */);
    }
    IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    if (!surf) return nil;
    id<MTLTexture> tex = [self newTextureWithDescriptor:d iosurface:surf plane:0];
    CFRelease(surf);
    if (tex && snap_is_cls((id)tex, gClsSnapTexture) &&
        [d respondsToSelector:@selector(compressionType)]) {
        ((SnapMTLTexture*)tex)->_compressionType = d.compressionType;
    }
    return tex;
}
- (id<MTLTexture>)newSharedTextureWithHandle:(MTLSharedTextureHandle*)sharedHandle {
    if (!sharedHandle || ![sharedHandle isKindOfClass:[SnapMTLSharedTextureHandle class]]) return nil;
    SnapMTLSharedTextureHandle* h = (SnapMTLSharedTextureHandle*)sharedHandle;
    IOSurfaceRef surf = h->_iosurface;
    IOSurfaceRef lookedUp = nullptr;
    if (!surf && h->_iosurfaceId != 0u) {
        lookedUp = IOSurfaceLookup(h->_iosurfaceId);
        surf = lookedUp;
    }
    if (!surf) return nil;
    MTLTextureDescriptor* td = [MTLTextureDescriptor new];
    td.textureType = h->_textureType ? (MTLTextureType)h->_textureType : MTLTextureType2D;
    td.pixelFormat = h->_pixelFormat ? (MTLPixelFormat)h->_pixelFormat : MTLPixelFormatBGRA8Unorm;
    td.width = h->_width ? h->_width : IOSurfaceGetWidth(surf);
    td.height = h->_height ? h->_height : IOSurfaceGetHeight(surf);
    td.depth = h->_depth ? h->_depth : 1u;
    td.mipmapLevelCount = h->_mipLevels ? h->_mipLevels : 1u;
    td.arrayLength = h->_arrayLength ? h->_arrayLength : 1u;
    td.sampleCount = h->_sampleCount ? h->_sampleCount : 1u;
    td.usage = h->_usage ? (MTLTextureUsage)h->_usage
                         : (MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget);
    td.swizzle = unpack_mtl_swizzle(h->_swizzlePacked);
    id<MTLTexture> tex = [self newTextureWithDescriptor:td iosurface:surf plane:0];
    if (lookedUp) CFRelease(lookedUp);
    if (tex && h->_handleLabel && snap_is_cls((id)tex, gClsSnapTexture)) {
        ((SnapMTLTexture*)tex)->_label = [h->_handleLabel copy];
    }
    return tex;
}
- (id<MTLFence>)newFence {
    SnapMTLFence* f = [SnapMTLFence new];
    if (gDevice) f->_fence = gDevice->new_fence();
    return (id<MTLFence>)f;
}
- (id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor*)d
                                                 error:(NSError**)error {
    if (!gDevice) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInternalError
                                     userInfo:@{NSLocalizedDescriptionKey : @"device unavailable"}];
        }
        return nil;
    }
    std::string path;
    if (d && d.url && d.url.isFileURL && d.url.path.UTF8String) {
        path = d.url.path.UTF8String;
    }
    std::string err;
    auto ba = gDevice->new_binary_archive(path, "", &err);
    if (!ba) {
        if (error) {
            *error = [NSError errorWithDomain:MTLBinaryArchiveDomain
                                         code:MTLBinaryArchiveErrorInvalidFile
                                     userInfo:@{
                                         NSLocalizedDescriptionKey : err.empty()
                                             ? @"failed to create binary archive"
                                             : [NSString stringWithUTF8String:err.c_str()]
                                     }];
        }
        return nil;
    }
    SnapMTLBinaryArchive* out = [SnapMTLBinaryArchive new];
    out->_ba = std::move(ba);
    if (error) *error = nil;
    return out;
}
- (id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)library error:(NSError**)error {
    if (!gDevice || ![(id)library isKindOfClass:[SnapMTLLibrary class]] ||
        !((SnapMTLLibrary*)library)->_lib) {
        if (error) {
            *error = [NSError errorWithDomain:MTLDynamicLibraryDomain
                                         code:MTLDynamicLibraryErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"invalid source library"}];
        }
        return nil;
    }
    std::string installName;
    if ([library respondsToSelector:@selector(installName)] && library.installName.UTF8String) {
        installName = library.installName.UTF8String;
    }
    std::string err;
    auto dl = gDevice->new_dynamic_library(((SnapMTLLibrary*)library)->_lib, installName, &err);
    if (!dl) {
        if (error) {
            *error = [NSError errorWithDomain:MTLDynamicLibraryDomain
                                         code:MTLDynamicLibraryErrorCompilationFailure
                                     userInfo:@{
                                         NSLocalizedDescriptionKey : err.empty()
                                             ? @"failed to build dynamic library"
                                             : [NSString stringWithUTF8String:err.c_str()]
                                     }];
        }
        return nil;
    }
    SnapMTLDynamicLibrary* out = [SnapMTLDynamicLibrary new];
    out->_dl = std::move(dl);
    if (error) *error = nil;
    return out;
}
- (id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL*)url error:(NSError**)error {
    if (!gDevice || !url || !url.isFileURL || !url.path.UTF8String) {
        if (error) {
            *error = [NSError errorWithDomain:MTLDynamicLibraryDomain
                                         code:MTLDynamicLibraryErrorInvalidFile
                                     userInfo:@{NSLocalizedDescriptionKey : @"invalid file URL"}];
        }
        return nil;
    }
    std::string err;
    auto dl = gDevice->new_dynamic_library_from_file(url.path.UTF8String, &err);
    if (!dl) {
        const char* base = url.lastPathComponent.UTF8String ? url.lastPathComponent.UTF8String : "dynlib";
        char extra[160]{};
        std::snprintf(extra, sizeof(extra), "dyn %s %s", base, err.empty() ? "load-fail" : err.c_str());
        gDevice->emit_client_diag_row("LIB", extra);
        if (error) {
            *error = [NSError errorWithDomain:MTLDynamicLibraryDomain
                                         code:MTLDynamicLibraryErrorInvalidFile
                                     userInfo:@{
                                         NSLocalizedDescriptionKey : err.empty()
                                             ? @"failed to load dynamic library"
                                             : [NSString stringWithUTF8String:err.c_str()]
                                     }];
        }
        return nil;
    }
    SnapMTLDynamicLibrary* out = [SnapMTLDynamicLibrary new];
    out->_dl = std::move(dl);
    if (error) *error = nil;
    return out;
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithArguments:(NSArray<MTLArgumentDescriptor*>*)arguments {
    if (!gDevice) return nil;
    std::vector<snapmetal::apple8::ArgumentFieldDesc> fields;
    if (arguments.count > 0) {
        fields.reserve(arguments.count);
        for (MTLArgumentDescriptor* ad in arguments) {
            if (!ad) continue;
            snapmetal::apple8::ArgumentFieldDesc fd{};
            fd.index = static_cast<uint32_t>(ad.index);
            fd.data_type = static_cast<snapmetal::apple8::MetalDataType>(ad.dataType);
            fd.array_length = static_cast<uint32_t>(ad.arrayLength);
            fd.access = static_cast<uint32_t>(ad.access);
            fd.texture_type = static_cast<uint32_t>(ad.textureType);
            fd.constant_block_alignment = static_cast<uint32_t>(ad.constantBlockAlignment);
            fields.push_back(fd);
        }
    } else {
        fields = snap_default_generic_arg_fields(16u);
    }
    auto enc = gDevice->new_argument_encoder(fields);
    if (!enc) return nil;
    SnapMTLArgumentEncoder* out = [SnapMTLArgumentEncoder new];
    out->_enc = std::move(enc);
    return out;
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferBinding:(id<MTLBufferBinding>)bufferBinding {
    if (!gDevice) return nil;
    std::vector<snapmetal::apple8::ArgumentFieldDesc> fields;
    NSMutableDictionary<NSNumber*, MTLStructType*>* nested = [NSMutableDictionary dictionary];
    MTLStructType* st = bufferBinding ? bufferBinding.bufferStructType : nil;
    if (st) {
        build_arg_field_descs_from_struct(st, fields);
        for (MTLStructMember* m in st.members) {
            if (!m) continue;
            if (MTLStructType* child = [m structType]) {
                nested[@(m.argumentIndex)] = child;
            } else if (MTLPointerType* pt = [m pointerType]) {
                if (MTLStructType* child = [pt elementStructType]) {
                    nested[@(m.argumentIndex)] = child;
                }
            }
        }
    }
    if (fields.empty()) {
        fields = snap_default_generic_arg_fields(64u);
    }
    auto enc = gDevice->new_argument_encoder(fields);
    if (!enc) return nil;
    SnapMTLArgumentEncoder* out = [SnapMTLArgumentEncoder new];
    out->_enc = std::move(enc);
    out->_nestedStructs = nested;
    return out;
}
- (id<MTLIndirectCommandBuffer>)newIndirectCommandBufferWithDescriptor:(MTLIndirectCommandBufferDescriptor*)d
                                                       maxCommandCount:(NSUInteger)maxCount
                                                               options:(MTLResourceOptions)options {
    if (!gDevice || !d) return nil;
    snapmetal::apple8::IndirectCommandBufferDesc desc{};
    desc.command_types = map_mtl_indirect_command_types(d.commandTypes);
    desc.inherit_pipeline_state = d.inheritPipelineState ? true : false;
    desc.inherit_buffers = d.inheritBuffers ? true : false;
    desc.max_vertex_buffer_bind_count = static_cast<uint32_t>(d.maxVertexBufferBindCount);
    desc.max_fragment_buffer_bind_count = static_cast<uint32_t>(d.maxFragmentBufferBindCount);
    if ([d respondsToSelector:@selector(maxKernelBufferBindCount)]) {
        desc.max_kernel_buffer_bind_count = static_cast<uint32_t>(d.maxKernelBufferBindCount);
    }
    if ([d respondsToSelector:@selector(maxObjectBufferBindCount)]) {
        desc.max_object_buffer_bind_count = static_cast<uint32_t>(d.maxObjectBufferBindCount);
    }
    if ([d respondsToSelector:@selector(maxMeshBufferBindCount)]) {
        desc.max_mesh_buffer_bind_count = static_cast<uint32_t>(d.maxMeshBufferBindCount);
    }
    if ([d respondsToSelector:@selector(supportRayTracing)]) {
        desc.support_raytracing = d.supportRayTracing ? true : false;
    }
    if ([d respondsToSelector:@selector(supportDynamicAttributeStride)]) {
        desc.support_dynamic_attribute_stride = d.supportDynamicAttributeStride ? true : false;
    }
    desc.max_command_count = static_cast<uint32_t>(maxCount);
    auto icb = gDevice->new_indirect_command_buffer(desc);
    if (!icb) return nil;
    SnapMTLIndirectCommandBuffer* out = [SnapMTLIndirectCommandBuffer new];
    out->_icb = std::move(icb);
    out->_opts = options;
    return out;
}
- (MTLAccelerationStructureSizes)accelerationStructureSizesWithDescriptor:(MTLAccelerationStructureDescriptor*)d {
    if (!gDevice || !d) {
        return MTLAccelerationStructureSizes{4096u, 4096u, 4096u};
    }
    snapmetal::apple8::AccelStructSizes sz{};
    if ([d isKindOfClass:[MTLPrimitiveAccelerationStructureDescriptor class]]) {
        sz = gDevice->acceleration_structure_sizes(
            build_blas_desc_from_mtl((MTLPrimitiveAccelerationStructureDescriptor*)d));
    } else if ([d isKindOfClass:[MTLInstanceAccelerationStructureDescriptor class]]) {
        sz = gDevice->acceleration_structure_sizes(
            build_tlas_desc_from_mtl((MTLInstanceAccelerationStructureDescriptor*)d));
    } else if ([d isKindOfClass:[MTLIndirectInstanceAccelerationStructureDescriptor class]]) {
        sz = gDevice->acceleration_structure_sizes(
            build_indirect_tlas_desc_from_mtl((MTLIndirectInstanceAccelerationStructureDescriptor*)d));
    } else {
        sz = {4096u, 4096u, 4096u};
    }
    return MTLAccelerationStructureSizes{
        static_cast<NSUInteger>(std::max<uint64_t>(256u, sz.accel_bytes)),
        static_cast<NSUInteger>(std::max<uint64_t>(256u, sz.build_scratch_bytes)),
        static_cast<NSUInteger>(std::max<uint64_t>(256u, sz.update_scratch_bytes)),
    };
}
- (id<MTLAccelerationStructure>)newAccelerationStructureWithSize:(NSUInteger)size {
    if (!gDevice) return nil;
    auto as = gDevice->new_acceleration_structure(static_cast<uint64_t>(size), false);
    if (!as) return nil;
    register_accel_struct_for_rid(as);
    SnapMTLAccelerationStructure* out = [SnapMTLAccelerationStructure new];
    out->_as = std::move(as);
    return out;
}
- (id<MTLAccelerationStructure>)newAccelerationStructureWithDescriptor:(MTLAccelerationStructureDescriptor*)d {
    if (!gDevice || !d) return nil;
    const MTLAccelerationStructureSizes sz = [self accelerationStructureSizesWithDescriptor:d];
    const bool is_tlas =
        ([d isKindOfClass:[MTLInstanceAccelerationStructureDescriptor class]] ||
         [d isKindOfClass:[MTLIndirectInstanceAccelerationStructureDescriptor class]])
            ? true
            : false;
    auto as = gDevice->new_acceleration_structure(
        static_cast<uint64_t>(sz.accelerationStructureSize), is_tlas);
    if (!as) return nil;
    register_accel_struct_for_rid(as);
    SnapMTLAccelerationStructure* out = [SnapMTLAccelerationStructure new];
    out->_as = std::move(as);
    return out;
}
- (MTLSizeAndAlign)heapAccelerationStructureSizeAndAlignWithSize:(NSUInteger)size {
    const NSUInteger aligned = (size + 255u) & ~255u;
    return MTLSizeAndAlign{aligned ? aligned : 256u, 256u};
}
- (MTLSizeAndAlign)heapAccelerationStructureSizeAndAlignWithDescriptor:(MTLAccelerationStructureDescriptor*)d {
    const MTLAccelerationStructureSizes sz = [self accelerationStructureSizesWithDescriptor:d];
    return [self heapAccelerationStructureSizeAndAlignWithSize:sz.accelerationStructureSize];
}
- (id<MTLCounterSampleBuffer>)newCounterSampleBufferWithDescriptor:(MTLCounterSampleBufferDescriptor*)d
                                                             error:(NSError**)error {
    if (!gDevice || !d || d.sampleCount == 0) {
        if (error) {
            *error = [NSError errorWithDomain:MTLCounterErrorDomain
                                         code:MTLCounterSampleBufferErrorInvalid
                                     userInfo:@{NSLocalizedDescriptionKey : @"invalid counter sample buffer descriptor"}];
        }
        return nil;
    }
    using CSK = snapmetal::apple8::CounterSampleBufferStore::CounterSetKind;
    CSK kind = CSK::Timestamp;
    if (d.counterSet) {
        if ([d.counterSet isKindOfClass:[SnapMTLCounterSet class]]) {
            kind = ((SnapMTLCounterSet*)d.counterSet)->_kind;
        } else if ([d.counterSet.name isEqualToString:MTLCommonCounterSetStatistic]) {
            kind = CSK::Statistic;
        } else if ([d.counterSet.name isEqualToString:MTLCommonCounterSetStageUtilization]) {
            kind = CSK::StageUtilization;
        }
    }
    const std::string lbl = (d.label && d.label.UTF8String) ? d.label.UTF8String : "";
    auto csb = gDevice->new_counter_sample_buffer(static_cast<uint32_t>(d.sampleCount), kind, lbl);
    if (!csb) {
        if (error) {
            *error = [NSError errorWithDomain:MTLCounterErrorDomain
                                         code:MTLCounterSampleBufferErrorOutOfMemory
                                     userInfo:@{NSLocalizedDescriptionKey : @"counter sample buffer allocation failed"}];
        }
        return nil;
    }
    SnapMTLCounterSampleBuffer* out = [SnapMTLCounterSampleBuffer new];
    out->_csb = std::move(csb);
    out->_storageMode = d.storageMode;
    if (d.label) out->_label = [d.label copy];
    if (error) *error = nil;
    return out;
}
- (id<MTLRasterizationRateMap>)newRasterizationRateMapWithDescriptor:(MTLRasterizationRateMapDescriptor*)d {
    if (!gDevice || !d) return nil;
    const NSUInteger lcnt = d.layerCount;
    if (lcnt < 1 || lcnt > 2 || d.screenSize.width == 0 || d.screenSize.height == 0) return nil;
    snapmetal::apple8::RasterizationRateMapEngine::MapDesc md{};
    md.screen_size = {static_cast<uint32_t>(d.screenSize.width),
                      static_cast<uint32_t>(d.screenSize.height), 1u};
    if (d.label && d.label.UTF8String) md.label = d.label.UTF8String;
    md.layers.resize(static_cast<size_t>(lcnt));
    for (NSUInteger li = 0; li < lcnt; ++li) {
        MTLRasterizationRateLayerDescriptor* ld = [d layerAtIndex:li];
        if (!ld) return nil;
        const MTLSize sc = ld.sampleCount;
        const NSUInteger nw = sc.width;
        const NSUInteger nh = sc.height;
        md.layers[li].horizontal.resize(static_cast<size_t>(nw), 1.0f);
        md.layers[li].vertical.resize(static_cast<size_t>(nh), 1.0f);
        if (const float* hp = ld.horizontalSampleStorage) {
            for (NSUInteger i = 0; i < nw; ++i) md.layers[li].horizontal[i] = hp[i];
        } else if (ld.horizontal) {
            for (NSUInteger i = 0; i < nw; ++i) md.layers[li].horizontal[i] = ld.horizontal[i].floatValue;
        }
        if (const float* vp = ld.verticalSampleStorage) {
            for (NSUInteger i = 0; i < nh; ++i) md.layers[li].vertical[i] = vp[i];
        } else if (ld.vertical) {
            for (NSUInteger i = 0; i < nh; ++i) md.layers[li].vertical[i] = ld.vertical[i].floatValue;
        }
    }
    auto rrm = gDevice->new_rasterization_rate_map(md);
    if (!rrm) return nil;
    SnapMTLRasterizationRateMap* out = [SnapMTLRasterizationRateMap new];
    out->_rrm = std::move(rrm);
    if (d.label) out->_label = [d.label copy];
    return out;
}
- (id<MTLResidencySet>)newResidencySetWithDescriptor:(MTLResidencySetDescriptor*)d
                                               error:(NSError**)error {
    if (!gDevice) {
        if (error) *error = make_mtl_error(@"device unavailable");
        return nil;
    }
    const std::string lbl = (d && d.label && d.label.UTF8String) ? d.label.UTF8String : "";
    auto rs = gDevice->new_residency_set(lbl);
    if (!rs) {
        if (error) *error = make_mtl_error(@"failed to create residency set");
        return nil;
    }
    SnapMTLResidencySet* out = [SnapMTLResidencySet new];
    out->_rs = std::move(rs);
    if (d && d.label) out->_label = [d.label copy];
    if (error) *error = nil;
    return out;
}
- (id<MTLLogState>)newLogStateWithDescriptor:(MTLLogStateDescriptor*)d error:(NSError**)error {
    if (!d || d.bufferSize < 1024) {
        if (error) {
            *error = [NSError errorWithDomain:MTLLogStateErrorDomain
                                         code:MTLLogStateErrorInvalidSize
                                     userInfo:@{NSLocalizedDescriptionKey : @"MTLLogState bufferSize must be >= 1024"}];
        }
        return nil;
    }
    SnapMTLLogState* out = [SnapMTLLogState new];
    out->_level = d.level;
    out->_bufferSize = d.bufferSize;
    if (error) *error = nil;
    return out;
}
- (NSUInteger)sparseTileSizeInBytes {
    return snapmetal::apple8::SparseTextureTable::kSparseTileBytes; // 65536
}
- (NSUInteger)sparseTileSizeInBytesForSparsePageSize:(MTLSparsePageSize)sparsePageSize {
    switch (sparsePageSize) {
    case MTLSparsePageSize16:  return 16u * 1024u;
    case MTLSparsePageSize256: return 256u * 1024u;
    case MTLSparsePageSize64:
    default:                   return 64u * 1024u;
    }
}
- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)textureType
                             pixelFormat:(MTLPixelFormat)pixelFormat
                             sampleCount:(NSUInteger)sampleCount {
    const bool is_3d = (textureType == MTLTextureType3D);
    const snapmetal::apple8::Size3D ts =
        gDevice ? gDevice->sparse_tile_size_for_format(static_cast<uint32_t>(pixelFormat),
                                                       static_cast<uint32_t>(sampleCount ? sampleCount : 1u),
                                                       is_3d)
                : snapmetal::apple8::SparseTextureTable::tile_size_for_mtl_format(
                      static_cast<uint32_t>(pixelFormat),
                      static_cast<uint32_t>(sampleCount ? sampleCount : 1u), is_3d);
    return MTLSizeMake(ts.width, ts.height, ts.depth);
}
- (MTLSize)sparseTileSizeWithTextureType:(MTLTextureType)textureType
                             pixelFormat:(MTLPixelFormat)pixelFormat
                             sampleCount:(NSUInteger)sampleCount
                          sparsePageSize:(MTLSparsePageSize)sparsePageSize {
    MTLSize base = [self sparseTileSizeWithTextureType:textureType
                                           pixelFormat:pixelFormat
                                           sampleCount:sampleCount];
    if (sparsePageSize == MTLSparsePageSize16) {
        base.width = std::max<NSUInteger>(1u, base.width / 2u);
        base.height = std::max<NSUInteger>(1u, base.height / 2u);
    } else if (sparsePageSize == MTLSparsePageSize256) {
        base.width *= 2u;
        base.height *= 2u;
    }
    return base;
}
- (void)convertSparsePixelRegions:(const MTLRegion[])pixelRegions
                    toTileRegions:(MTLRegion[])tileRegions
                     withTileSize:(MTLSize)tileSize
                    alignmentMode:(MTLSparseTextureRegionAlignmentMode)mode
                       numRegions:(NSUInteger)numRegions {
    if (!pixelRegions || !tileRegions) return;
    const NSUInteger tw = tileSize.width ? tileSize.width : 1u;
    const NSUInteger th = tileSize.height ? tileSize.height : 1u;
    const NSUInteger td = tileSize.depth ? tileSize.depth : 1u;
    for (NSUInteger i = 0; i < numRegions; ++i) {
        const MTLRegion& p = pixelRegions[i];
        MTLRegion t{};
        if (mode == MTLSparseTextureRegionAlignmentModeInward) {
            const NSUInteger x0 = (p.origin.x + tw - 1u) / tw;
            const NSUInteger y0 = (p.origin.y + th - 1u) / th;
            const NSUInteger z0 = (p.origin.z + td - 1u) / td;
            const NSUInteger x1 = (p.origin.x + p.size.width) / tw;
            const NSUInteger y1 = (p.origin.y + p.size.height) / th;
            const NSUInteger z1 = (p.origin.z + p.size.depth) / td;
            t.origin = MTLOriginMake(x0, y0, z0);
            t.size = MTLSizeMake(x1 > x0 ? (x1 - x0) : 0u,
                                 y1 > y0 ? (y1 - y0) : 0u,
                                 z1 > z0 ? (z1 - z0) : 0u);
        } else {
            const NSUInteger x0 = p.origin.x / tw;
            const NSUInteger y0 = p.origin.y / th;
            const NSUInteger z0 = p.origin.z / td;
            const NSUInteger x1 = (p.origin.x + p.size.width + tw - 1u) / tw;
            const NSUInteger y1 = (p.origin.y + p.size.height + th - 1u) / th;
            const NSUInteger z1 = (p.origin.z + p.size.depth + td - 1u) / td;
            t.origin = MTLOriginMake(x0, y0, z0);
            t.size = MTLSizeMake(x1 > x0 ? (x1 - x0) : 0u,
                                 y1 > y0 ? (y1 - y0) : 0u,
                                 z1 > z0 ? (z1 - z0) : 0u);
        }
        tileRegions[i] = t;
    }
}
- (void)convertSparseTileRegions:(const MTLRegion[])tileRegions
                  toPixelRegions:(MTLRegion[])pixelRegions
                    withTileSize:(MTLSize)tileSize
                      numRegions:(NSUInteger)numRegions {
    if (!tileRegions || !pixelRegions) return;
    const NSUInteger tw = tileSize.width ? tileSize.width : 1u;
    const NSUInteger th = tileSize.height ? tileSize.height : 1u;
    const NSUInteger td = tileSize.depth ? tileSize.depth : 1u;
    for (NSUInteger i = 0; i < numRegions; ++i) {
        const MTLRegion& t = tileRegions[i];
        pixelRegions[i] = MTLRegionMake3D(
            t.origin.x * tw, t.origin.y * th, t.origin.z * td,
            t.size.width * tw, t.size.height * th, t.size.depth * td);
    }
}
- (id<MTLIOCommandQueue>)newIOCommandQueueWithDescriptor:(MTLIOCommandQueueDescriptor*)d
                                                   error:(NSError**)error {
    if (!d) {
        if (error) {
            *error = [NSError errorWithDomain:MTLIOErrorDomain
                                         code:MTLIOErrorInternal
                                     userInfo:@{NSLocalizedDescriptionKey : @"nil MTLIOCommandQueueDescriptor"}];
        }
        return nil;
    }
    const qos_class_t qos = (d.priority == MTLIOPriorityHigh) ? QOS_CLASS_USER_INTERACTIVE
                          : (d.priority == MTLIOPriorityLow)  ? QOS_CLASS_UTILITY
                                                              : QOS_CLASS_USER_INITIATED;
    dispatch_queue_attr_t baseAttr = (d.type == MTLIOCommandQueueTypeConcurrent)
                                         ? DISPATCH_QUEUE_CONCURRENT
                                         : DISPATCH_QUEUE_SERIAL;
    dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(baseAttr, qos, 0);
    SnapMTLIOCommandQueue* q = [SnapMTLIOCommandQueue new];
    q->_queueType = d.type;
    q->_gcdQueue = dispatch_queue_create("com.snapmetal.io.queue", attr);
    if (error) *error = nil;
    return q;
}
- (id<MTLIOFileHandle>)newIOFileHandleWithURL:(NSURL*)url
                            compressionMethod:(MTLIOCompressionMethod)compressionMethod
                                        error:(NSError**)error {
    if (!url || !url.isFileURL || !url.path.UTF8String) {
        if (error) {
            *error = [NSError errorWithDomain:MTLIOErrorDomain
                                         code:MTLIOErrorURLInvalid
                                     userInfo:@{NSLocalizedDescriptionKey : @"invalid file URL"}];
        }
        return nil;
    }
    const int fd = open(url.path.UTF8String, O_RDONLY);
    if (fd < 0) {
        if (error) {
            *error = [NSError errorWithDomain:MTLIOErrorDomain
                                         code:MTLIOErrorURLInvalid
                                     userInfo:@{NSLocalizedDescriptionKey : @"failed to open IO file"}];
        }
        return nil;
    }
    struct stat st{};
    const uint64_t fsz = (fstat(fd, &st) == 0 && st.st_size > 0)
                             ? static_cast<uint64_t>(st.st_size)
                             : 0u;
    SnapMTLIOFileHandle* fh = [SnapMTLIOFileHandle new];
    fh->_fd = fd;
    fh->_fileSize = fsz;
    fh->_compressed = YES;
    fh->_compressionMethod = compressionMethod;
    if (error) *error = nil;
    return fh;
}
- (id<MTLIOFileHandle>)newIOFileHandleWithURL:(NSURL*)url error:(NSError**)error {
    id<MTLIOFileHandle> fh = [self newIOFileHandleWithURL:url
                                        compressionMethod:MTLIOCompressionMethodZlib
                                                    error:error];
    if (fh && snap_is_cls((id)fh, gClsSnapIOFileHandle)) {
        ((SnapMTLIOFileHandle*)fh)->_compressed = NO;
    }
    return fh;
}
- (id<MTLIOFileHandle>)newIOHandleWithURL:(NSURL*)url error:(NSError**)error {
    return [self newIOFileHandleWithURL:url error:error];
}
- (id<MTLIOFileHandle>)newIOHandleWithURL:(NSURL*)url
                        compressionMethod:(MTLIOCompressionMethod)compressionMethod
                                    error:(NSError**)error {
    return [self newIOFileHandleWithURL:url compressionMethod:compressionMethod error:error];
}
- (id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function {
    if (!function) return nil;
    SnapMTLFunctionHandle* h = [SnapMTLFunctionHandle new];
    h->_ftype = function.functionType;
    h->_fnName = [function.name copy] ?: @"";
    h->_handleId = snap_function_handle_id(h->_fnName.UTF8String ? h->_fnName.UTF8String : "");
    return h;
}
- (MTLSizeAndAlign)heapBufferSizeAndAlignWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    (void)options;
    const NSUInteger aligned = (length + 255u) & ~255u;
    return MTLSizeAndAlign{aligned ? aligned : 256u, 256u};
}
- (MTLSizeAndAlign)heapTextureSizeAndAlignWithDescriptor:(MTLTextureDescriptor*)d {
    if (!d) return MTLSizeAndAlign{256u, 256u};
    snapmetal::gmem::PixelFormat pf = snapmetal::gmem::PixelFormat::Invalid;
    bool srgb = false;
    uint32_t bpp = 4u;
    const bool mapped = snapmetal::runtime::SnapDevice::map_mtl_pixel_format(
        static_cast<uint32_t>(d.pixelFormat), &pf, &srgb, &bpp);
    if (bpp == 0u) bpp = 4u;
    const bool compressed = mapped && snapmetal::runtime::SnapDevice::is_compressed_format(pf);
    uint32_t bw = 1u, bh = 1u;
    if (compressed) {
        snapmetal::runtime::SnapDevice::compressed_block_dims(pf, &bw, &bh);
    }
    const NSUInteger w0 = d.width ? d.width : 1u;
    const NSUInteger h0 = d.height ? d.height : 1u;
    const NSUInteger dp0 = d.depth ? d.depth : 1u;
    const NSUInteger mips = d.mipmapLevelCount ? d.mipmapLevelCount : 1u;
    const bool is_3d = (d.textureType == MTLTextureType3D);
    const NSUInteger faces =
        (d.textureType == MTLTextureTypeCube || d.textureType == MTLTextureTypeCubeArray) ? 6u : 1u;
    const NSUInteger arr = (d.arrayLength ? d.arrayLength : 1u) * faces;
    const NSUInteger samples = std::max<NSUInteger>(1u, d.sampleCount);
    const NSUInteger row_align =
        compressed ? 64u : std::max<NSUInteger>(64u, 16u * static_cast<NSUInteger>(bpp));

    uint64_t layer_bytes = 0u;
    for (NSUInteger l = 0u; l < mips; ++l) {
        const NSUInteger lw = std::max<NSUInteger>(1u, (l < 64u) ? (w0 >> l) : 1u);
        const NSUInteger lh = std::max<NSUInteger>(1u, (l < 64u) ? (h0 >> l) : 1u);
        const NSUInteger ld = is_3d ? std::max<NSUInteger>(1u, (l < 64u) ? (dp0 >> l) : 1u) : 1u;
        const NSUInteger cols = compressed ? ((lw + bw - 1u) / bw) : lw;
        const NSUInteger rows = compressed ? ((lh + bh - 1u) / bh) : lh;
        const uint64_t pitch =
            (static_cast<uint64_t>(cols) * bpp + row_align - 1u) & ~(static_cast<uint64_t>(row_align) - 1u);
        const uint64_t lvl_bytes = pitch * static_cast<uint64_t>(rows) * static_cast<uint64_t>(ld);
        layer_bytes = (layer_bytes + lvl_bytes + 63ull) & ~63ull;
    }
    const uint64_t total =
        ((layer_bytes * static_cast<uint64_t>(arr) * static_cast<uint64_t>(samples)) + 255ull) & ~255ull;
    return MTLSizeAndAlign{static_cast<NSUInteger>(total ? total : 256u), 256u};
}
- (id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor*)d {
    if (!d) return nil;
    SnapMTLHeap* h = [SnapMTLHeap new];
    h->_size = d.size ? d.size : 256u;
    h->_usedSizePtr = std::make_shared<std::atomic<uint64_t>>(0u);
    h->_offsetCursor.store(0u, std::memory_order_relaxed);
    h->_opts = d.resourceOptions;
    h->_heapType = d.type;
    return (id<MTLHeap>)h;
}
// ---- Additional MTLDeviceSPI selectors required by iOS 27 frameworks ----
- (BOOL)supportPriorityBand { return NO; }
- (NSUInteger)doubleFPConfig { return 0u; }
- (NSUInteger)singleFPConfig { return 0x3fu; }
- (NSUInteger)halfFPConfig { return 0x3fu; }
- (NSUInteger)featureProfile { return 10008u; /* Apple8 */ }
- (BOOL)metalAssertionsEnabled { return NO; }
- (void)setMetalAssertionsEnabled:(BOOL)v { (void)v; }
- (BOOL)supportsSampleCount:(NSUInteger)count { return [self supportsTextureSampleCount:count]; }
- (BOOL)isSystemDefaultDevice { return YES; }
- (id<MTLIndirectCommandBuffer>)newIndirectCommandBufferWithDescriptor:(MTLIndirectCommandBufferDescriptor*)d
                                                              maxCount:(NSUInteger)maxCount
                                                               options:(MTLResourceOptions)options {
    return [self newIndirectCommandBufferWithDescriptor:d maxCommandCount:maxCount options:options];
}
- (id<MTLVisibleFunctionTable>)newVisibleFunctionTableWithDescriptor:(MTLVisibleFunctionTableDescriptor*)d {
    if (!gDevice || !d) return nil;
    auto vft = gDevice->new_visible_function_table(static_cast<uint32_t>(d.functionCount));
    if (!vft) return nil;
    SnapMTLVisibleFunctionTable* out = [SnapMTLVisibleFunctionTable new];
    out->_vft = std::move(vft);
    return (id<MTLVisibleFunctionTable>)out;
}
- (id<MTLIntersectionFunctionTable>)newIntersectionFunctionTableWithDescriptor:
                                        (MTLIntersectionFunctionTableDescriptor*)d {
    if (!gDevice || !d) return nil;
    auto ift = gDevice->new_intersection_function_table(static_cast<uint32_t>(d.functionCount));
    if (!ift) return nil;
    SnapMTLIntersectionFunctionTable* out = [SnapMTLIntersectionFunctionTable new];
    out->_ift = std::move(ift);
    return (id<MTLIntersectionFunctionTable>)out;
}
- (id<MTLBuffer>)newBufferWithIOSurface:(IOSurfaceRef)surface {
    if (!surface || !gDevice) return nil;
    const size_t allocSize = IOSurfaceGetAllocSize(surface);
    if (allocSize == 0u) return nil;
    IOSurfaceLock(surface, kIOSurfaceLockReadOnly, nullptr);
    void* base = IOSurfaceGetBaseAddress(surface);
    IOSurfaceUnlock(surface, kIOSurfaceLockReadOnly, nullptr);
    if (!base) return [self newBufferWithLength:allocSize options:MTLResourceStorageModeShared];
    CFRetain(surface);
    return [self newBufferWithBytesNoCopy:base
                                   length:allocSize
                                  options:MTLResourceStorageModeShared
                              deallocator:^(void* ptr, NSUInteger len) {
                                  (void)ptr; (void)len;
                                  CFRelease(surface);
                              }];
}
- (id<MTLTexture>)newTiledTextureWithBytesNoCopy:(void*)pointer
                                          length:(NSUInteger)length
                                      descriptor:(MTLTextureDescriptor*)d
                                          offset:(NSUInteger)offset
                                     bytesPerRow:(NSUInteger)bpr {
    id<MTLBuffer> buf = [self newBufferWithBytesNoCopy:pointer
                                                length:length
                                               options:MTLResourceStorageModeShared
                                           deallocator:nil];
    return buf ? [buf newTextureWithDescriptor:d offset:offset bytesPerRow:bpr] : nil;
}
- (id<MTLTexture>)newTiledTextureWithBytesNoCopy:(void*)pointer
                                          length:(NSUInteger)length
                                     deallocator:(void (^)(void*, NSUInteger))deallocator
                                      descriptor:(MTLTextureDescriptor*)d
                                          offset:(NSUInteger)offset
                                     bytesPerRow:(NSUInteger)bpr {
    id<MTLBuffer> buf = [self newBufferWithBytesNoCopy:pointer
                                                length:length
                                               options:MTLResourceStorageModeShared
                                           deallocator:deallocator];
    return buf ? [buf newTextureWithDescriptor:d offset:offset bytesPerRow:bpr] : nil;
}
- (MTLSize)tileSizeWithSparsePageSize:(NSInteger)pageSize
                          textureType:(MTLTextureType)textureType
                          pixelFormat:(MTLPixelFormat)pixelFormat
                          sampleCount:(NSUInteger)sampleCount {
    (void)pageSize;
    return [self sparseTileSizeWithTextureType:textureType pixelFormat:pixelFormat sampleCount:sampleCount];
}
@end

namespace {

enum : uint32_t {
    kNgpVersion = 1u,
    kNgpBgrx8888 = 1u,
    kNgpRgba16fLinear = 2u,
    kNgpRgba16fEncoded = 3u,
    kNgpBlankBgrx8888 = 4u,
    kNgpDirectPin = 5u,
};

struct NGPModeWire {
    uint32_t version;
    uint32_t format;
    uint64_t width;
    uint64_t height;
    uint64_t stride;
    uint64_t bytes;
};
struct NGPWaitWire {
    uint64_t timeout_ms;
};
struct NGPSwapWire {
    uint64_t sequence;
    uint64_t address;
    uint64_t bytes;
    uint64_t stride;
    uint32_t width;
    uint32_t height;
    uint32_t format;
    uint32_t reserved;
};
struct NGPCompleteWire {
    uint64_t sequence;
    uint32_t status;
    uint32_t reserved;
};
struct HoujiScanoutObservationWire {
    uint32_t version;
    uint32_t format;
    uint64_t valid;
    uint64_t us[12];
    uint32_t errorDomain;
    uint32_t errorReserved;
    int64_t errorCode;
    char errorText[160];
};
struct HoujiScanoutCompleteWire {
    uint64_t sequence;
    uint32_t status;
    uint32_t reserved;
    HoujiScanoutObservationWire observation;
};

static_assert(sizeof(NGPModeWire) == 40u, "NGPModeWire");
static_assert(sizeof(NGPWaitWire) == 8u, "NGPWaitWire");
static_assert(sizeof(NGPSwapWire) == 48u, "NGPSwapWire");
static_assert(sizeof(NGPCompleteWire) == 16u, "NGPCompleteWire");
static_assert(sizeof(HoujiScanoutObservationWire) == 288u, "HoujiScanoutObservationWire");
static_assert(sizeof(HoujiScanoutCompleteWire) == 304u, "HoujiScanoutCompleteWire");
static_assert(offsetof(HoujiScanoutCompleteWire, observation) == 16u, "HoujiScanoutCompleteWire offset");

std::array<uint8_t, 65536> gHalfLinearToSrgb8{};
std::array<uint8_t, 65536> gHalfEncodedToU8{};

void init_half_luts() noexcept {
    for (uint32_t bits = 0; bits < 65536u; ++bits) {
        const uint32_t sign = (bits >> 15u) & 1u;
        const uint32_t exp = (bits >> 10u) & 0x1fu;
        const uint32_t mant = bits & 0x3ffu;
        float val = 0.0f;
        if (sign == 0u) {
            if (exp == 0x1fu) {
                val = (mant == 0u) ? 1.0f : 0.0f;
            } else if (exp == 0u) {
                val = std::ldexp(static_cast<float>(mant), -24);
            } else {
                val = std::ldexp(static_cast<float>(mant | 0x400u), static_cast<int>(exp) - 25);
            }
        }
        const float clamped = std::clamp(val, 0.0f, 1.0f);
        gHalfEncodedToU8[bits] = static_cast<uint8_t>(std::lround(clamped * 255.0f));
        const float srgb = (clamped <= 0.0031308f)
                               ? (clamped * 12.92f)
                               : (1.055f * std::pow(clamped, 1.0f / 2.4f) - 0.055f);
        gHalfLinearToSrgb8[bits] =
            static_cast<uint8_t>(std::lround(std::clamp(srgb, 0.0f, 1.0f) * 255.0f));
    }
}

void scanout_barrier() noexcept {
#if defined(__aarch64__) || defined(__arm64__)
    __asm__ volatile("dsb sy" ::: "memory");
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

#if defined(__aarch64__) || defined(__arm64__)
// Houji KMD maps the GOP scanout framebuffer with kIOMapInhibitCache (Device-nGnRnE, NOT WC).
// Per ARMv8-A, 16-byte aligned STP Qt1, Qt2 and STR Qt are architecturally legal on Device memory
// (alignment is checked per single 16B register), while inline asm volatile guarantees Clang
// cannot fold constant fills or row copies into memset_pattern16 / DC ZVA (which faults on Device).
inline void scanout_store_64b(volatile uint32_t* dst16,
                              uint32x4_t v0,
                              uint32x4_t v1,
                              uint32x4_t v2,
                              uint32x4_t v3) noexcept {
    __asm__ volatile(
        "stp %q0, %q1, [%4]\n\t"
        "stp %q2, %q3, [%4, #32]"
        :
        : "w"(v0), "w"(v1), "w"(v2), "w"(v3), "r"(dst16)
        : "memory");
}

inline void scanout_store_16b(volatile uint32_t* dst16, uint32x4_t v0) noexcept {
    __asm__ volatile("str %q0, [%1]"
                     :
                     : "w"(v0), "r"(dst16)
                     : "memory");
}
#endif

bool present_swap_to_scanout(const NGPModeWire& mode,
                             void* scanout_base,
                             const NGPSwapWire& swap,
                             char* err_out,
                             size_t err_cap) noexcept {
    const uint32_t dst_w = static_cast<uint32_t>(mode.width);
    const uint32_t dst_h = static_cast<uint32_t>(mode.height);
    const size_t dst_stride_words = static_cast<size_t>(mode.stride / 4u);
    auto write_scanout_row = [](volatile uint32_t* drow, const uint32_t* srow, uint32_t n) noexcept {
        uint32_t x = 0u;
#if defined(__aarch64__) || defined(__arm64__)
        if ((reinterpret_cast<uintptr_t>(drow) & 3u) == 0u) {
            while (x < n && (reinterpret_cast<uintptr_t>(drow + x) & 15u) != 0u) {
                drow[x] = srow[x];
                ++x;
            }
            for (; x + 16u <= n; x += 16u) {
                const uint32x4_t v0 = vld1q_u32(srow + x);
                const uint32x4_t v1 = vld1q_u32(srow + x + 4u);
                const uint32x4_t v2 = vld1q_u32(srow + x + 8u);
                const uint32x4_t v3 = vld1q_u32(srow + x + 12u);
                scanout_store_64b(drow + x, v0, v1, v2, v3);
            }
            for (; x + 4u <= n; x += 4u) {
                scanout_store_16b(drow + x, vld1q_u32(srow + x));
            }
        }
#else
        if ((reinterpret_cast<uintptr_t>(drow) & 7u) == 0u) {
            auto* d64 = reinterpret_cast<volatile uint64_t*>(drow);
            for (; x + 1u < n; x += 2u) {
                uint64_t v = 0;
                std::memcpy(&v, srow + x, sizeof(v));
                d64[x >> 1u] = v;
            }
        }
#endif
        for (; x < n; ++x) drow[x] = srow[x];
    };
    auto* dst = reinterpret_cast<volatile uint32_t*>(scanout_base);

    if (swap.format == kNgpBlankBgrx8888) {
#if defined(__aarch64__) || defined(__arm64__)
        const uint32x4_t blank4 = vdupq_n_u32(0xFF000000u);
#else
        const uint64_t blank2 = 0xFF000000FF000000ull;
#endif
        for (uint32_t y = 0; y < dst_h; ++y) {
            volatile uint32_t* drow = dst + static_cast<size_t>(y) * dst_stride_words;
            uint32_t x = 0u;
#if defined(__aarch64__) || defined(__arm64__)
            if ((reinterpret_cast<uintptr_t>(drow) & 3u) == 0u) {
                while (x < dst_w && (reinterpret_cast<uintptr_t>(drow + x) & 15u) != 0u) {
                    drow[x] = 0xFF000000u;
                    ++x;
                }
                for (; x + 16u <= dst_w; x += 16u) {
                    scanout_store_64b(drow + x, blank4, blank4, blank4, blank4);
                }
                for (; x + 4u <= dst_w; x += 4u) {
                    scanout_store_16b(drow + x, blank4);
                }
            }
#else
            if ((reinterpret_cast<uintptr_t>(drow) & 7u) == 0u) {
                auto* d64 = reinterpret_cast<volatile uint64_t*>(drow);
                for (; x + 1u < dst_w; x += 2u) d64[x >> 1u] = blank2;
            }
#endif
            for (; x < dst_w; ++x) drow[x] = 0xFF000000u;
        }
        scanout_barrier();
        return true;
    }

    if (!swap.address || !swap.bytes || !swap.width || !swap.height) {
        std::snprintf(err_out, err_cap, "bad swap addr/dims seq=%llu fmt=%u %ux%u",
                      static_cast<unsigned long long>(swap.sequence), swap.format, swap.width,
                      swap.height);
        return false;
    }

    const auto* src_bytes = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(swap.address));
    if (swap.format == kNgpBgrx8888) {
        const size_t row_bytes = static_cast<size_t>(swap.width) * 4u;
        if (swap.stride < row_bytes || (swap.stride & 3u) != 0 ||
            swap.stride > swap.bytes / swap.height ||
            swap.stride * (swap.height - 1u) + row_bytes > swap.bytes) {
            std::snprintf(err_out, err_cap, "bad bgrx bounds stride=%llu bytes=%llu %ux%u",
                          static_cast<unsigned long long>(swap.stride),
                          static_cast<unsigned long long>(swap.bytes), swap.width, swap.height);
            return false;
        }
        const size_t flush_bytes =
            static_cast<size_t>(swap.stride) * static_cast<size_t>(swap.height - 1u) + row_bytes;
        snapmetal::runtime::SnapDevice::force_dcache_flush(
            const_cast<uint8_t*>(src_bytes), flush_bytes);
        const size_t src_stride_words = static_cast<size_t>(swap.stride / 4u);
        if (swap.width == dst_w && swap.height == dst_h) {
#if defined(__aarch64__) || defined(__arm64__)
            // Aligned 128-bit NEON asm-volatile stores (64B/iter) into Device-nGnRnE GOP scanout.
            const uint32x4_t kAlpha4 = vdupq_n_u32(0xFF000000u);
            for (uint32_t y = 0; y < dst_h; ++y) {
                const auto* srow =
                    reinterpret_cast<const uint32_t*>(src_bytes) + static_cast<size_t>(y) * src_stride_words;
                volatile uint32_t* drow = dst + static_cast<size_t>(y) * dst_stride_words;
                uint32_t x = 0u;
                if ((reinterpret_cast<uintptr_t>(drow) & 3u) == 0u) {
                    while (x < dst_w && (reinterpret_cast<uintptr_t>(drow + x) & 15u) != 0u) {
                        drow[x] = srow[x] | 0xFF000000u;
                        ++x;
                    }
                    for (; x + 16u <= dst_w; x += 16u) {
                        const uint32x4_t v0 = vorrq_u32(vld1q_u32(srow + x), kAlpha4);
                        const uint32x4_t v1 = vorrq_u32(vld1q_u32(srow + x + 4u), kAlpha4);
                        const uint32x4_t v2 = vorrq_u32(vld1q_u32(srow + x + 8u), kAlpha4);
                        const uint32x4_t v3 = vorrq_u32(vld1q_u32(srow + x + 12u), kAlpha4);
                        scanout_store_64b(drow + x, v0, v1, v2, v3);
                    }
                    for (; x + 4u <= dst_w; x += 4u) {
                        scanout_store_16b(drow + x, vorrq_u32(vld1q_u32(srow + x), kAlpha4));
                    }
                }
                for (; x < dst_w; ++x) drow[x] = srow[x] | 0xFF000000u;
            }
#else
            constexpr uint64_t kAlpha2 = 0xFF000000FF000000ull;
            for (uint32_t y = 0; y < dst_h; ++y) {
                const auto* srow =
                    reinterpret_cast<const uint32_t*>(src_bytes) + static_cast<size_t>(y) * src_stride_words;
                volatile uint32_t* drow = dst + static_cast<size_t>(y) * dst_stride_words;
                uint32_t x = 0u;
                if ((reinterpret_cast<uintptr_t>(drow) & 7u) == 0u) {
                    auto* d64 = reinterpret_cast<volatile uint64_t*>(drow);
                    for (; x + 1u < dst_w; x += 2u) {
                        uint64_t px2 = 0;
                        std::memcpy(&px2, srow + x, sizeof(px2));
                        d64[x >> 1u] = px2 | kAlpha2;
                    }
                }
                for (; x < dst_w; ++x) drow[x] = srow[x] | 0xFF000000u;
            }
#endif
        } else {
            std::vector<uint32_t> sx_lut(dst_w);
            std::vector<uint32_t> line_buf(dst_w);
            for (uint32_t x = 0; x < dst_w; ++x) {
                sx_lut[x] = static_cast<uint32_t>((static_cast<uint64_t>(x) * swap.width) / dst_w);
            }
            for (uint32_t y = 0; y < dst_h; ++y) {
                const uint32_t sy = static_cast<uint32_t>((static_cast<uint64_t>(y) * swap.height) / dst_h);
                const auto* srow =
                    reinterpret_cast<const uint32_t*>(src_bytes) + static_cast<size_t>(sy) * src_stride_words;
                for (uint32_t x = 0; x < dst_w; ++x) {
                    line_buf[x] = srow[sx_lut[x]] | 0xFF000000u;
                }
                write_scanout_row(dst + static_cast<size_t>(y) * dst_stride_words, line_buf.data(), dst_w);
            }
        }
        scanout_barrier();
        return true;
    }

    if (swap.format == kNgpRgba16fLinear || swap.format == kNgpRgba16fEncoded) {
        const size_t row_bytes = static_cast<size_t>(swap.width) * 8u;
        if (swap.width != dst_w || swap.height != dst_h || swap.stride < row_bytes ||
            (swap.stride & 7u) != 0 || swap.stride > swap.bytes / swap.height ||
            swap.stride * (swap.height - 1u) + row_bytes > swap.bytes) {
            std::snprintf(err_out, err_cap, "bad f16 bounds stride=%llu bytes=%llu %ux%u",
                          static_cast<unsigned long long>(swap.stride),
                          static_cast<unsigned long long>(swap.bytes), swap.width, swap.height);
            return false;
        }
        const size_t flush_bytes =
            static_cast<size_t>(swap.stride) * static_cast<size_t>(swap.height - 1u) + row_bytes;
        snapmetal::runtime::SnapDevice::force_dcache_flush(
            const_cast<uint8_t*>(src_bytes), flush_bytes);
        const uint8_t* lut =
            (swap.format == kNgpRgba16fEncoded) ? gHalfEncodedToU8.data() : gHalfLinearToSrgb8.data();
        std::vector<uint32_t> line_buf(dst_w);
        for (uint32_t y = 0; y < dst_h; ++y) {
            const auto* srow = reinterpret_cast<const uint16_t*>(src_bytes + static_cast<size_t>(y) * swap.stride);
            for (uint32_t x = 0; x < dst_w; ++x) {
                const size_t base = static_cast<size_t>(x) * 4u;
                const uint32_t r = lut[srow[base + 0u]];
                const uint32_t g = lut[srow[base + 1u]];
                const uint32_t b = lut[srow[base + 2u]];
                line_buf[x] = 0xFF000000u | (r << 16u) | (g << 8u) | b;
            }
            write_scanout_row(dst + static_cast<size_t>(y) * dst_stride_words, line_buf.data(), dst_w);
        }
        scanout_barrier();
        return true;
    }

    std::snprintf(err_out, err_cap, "unsupported swap format=%u", swap.format);
    return false;
}

void* snapmetal_gop_scanout_thread(void* arg) {
    const uint32_t port = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(arg));
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    init_half_luts();

    using FnIOServiceOpen = kern_return_t (*)(uint32_t, task_port_t, uint32_t, uint32_t*);
    using FnIOServiceClose = kern_return_t (*)(uint32_t);
    using FnIOObjectRelease = kern_return_t (*)(uint32_t);
    using FnIOConnectCallStructMethod =
        kern_return_t (*)(uint32_t, uint32_t, const void*, size_t, void*, size_t*);
    using FnIOConnectMapMemory64 =
        kern_return_t (*)(uint32_t, uint32_t, task_port_t, uint64_t*, uint64_t*, uint32_t);
    using FnIOConnectUnmapMemory64 = kern_return_t (*)(uint32_t, uint32_t, task_port_t, uint64_t);

    void* iokit = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_NOW | RTLD_LOCAL);
    auto open_fn = iokit ? reinterpret_cast<FnIOServiceOpen>(dlsym(iokit, "IOServiceOpen")) : nullptr;
    auto close_fn = iokit ? reinterpret_cast<FnIOServiceClose>(dlsym(iokit, "IOServiceClose")) : nullptr;
    auto rel_fn = iokit ? reinterpret_cast<FnIOObjectRelease>(dlsym(iokit, "IOObjectRelease")) : nullptr;
    auto call_fn = iokit ? reinterpret_cast<FnIOConnectCallStructMethod>(
                               dlsym(iokit, "IOConnectCallStructMethod"))
                         : nullptr;
    auto map_fn = iokit ? reinterpret_cast<FnIOConnectMapMemory64>(dlsym(iokit, "IOConnectMapMemory64")) : nullptr;
    auto unmap_fn =
        iokit ? reinterpret_cast<FnIOConnectUnmapMemory64>(dlsym(iokit, "IOConnectUnmapMemory64")) : nullptr;

    if (!open_fn || !call_fn || !map_fn) {
        if (gDevice) {
            gDevice->set_gop_status_row("state=FAIL reason=iokit_syms");
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::GopOpen, 0, "missing iokit syms");
        }
        if (rel_fn && port) rel_fn(port);
        return nullptr;
    }

    uint32_t conn = 0;
    kern_return_t kr = static_cast<kern_return_t>(0xe00002bcu);
    for (unsigned attempt = 0; attempt < 10u; ++attempt) {
        kr = open_fn(port, mach_task_self(), snapmetal::kmd::kHandoffOpenType, &conn);
        if (kr == KERN_SUCCESS && conn) break;
        conn = 0;
        usleep(200000);
    }
    if (kr != KERN_SUCCESS || !conn) {
        char msg[96]{};
        std::snprintf(msg, sizeof(msg), "state=OPEN_FAIL kr=0x%x", static_cast<uint32_t>(kr));
        if (gDevice) {
            gDevice->set_gop_status_row(msg);
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::GopOpen, kr, "open-0x4148");
        }
        if (rel_fn && port) rel_fn(port);
        return nullptr;
    }

    NGPModeWire mode{};
    size_t mode_sz = sizeof(mode);
    kr = call_fn(conn, snapmetal::kmd::kHandoffMethodMode, nullptr, 0, &mode, &mode_sz);
    if (kr != KERN_SUCCESS || mode_sz != sizeof(mode) || mode.version != kNgpVersion ||
        mode.format != kNgpBgrx8888 || !mode.width || !mode.height ||
        mode.stride < mode.width * 4u || (mode.stride & 3u) != 0 ||
        mode.bytes < mode.stride * mode.height) {
        char msg[96]{};
        std::snprintf(msg, sizeof(msg), "state=MODE_FAIL kr=0x%x %llux%llu",
                      static_cast<uint32_t>(kr), static_cast<unsigned long long>(mode.width),
                      static_cast<unsigned long long>(mode.height));
        if (gDevice) {
            gDevice->set_gop_status_row(msg);
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::GopOpen, kr, "mode-0x7000");
        }
        if (close_fn) close_fn(conn);
        if (rel_fn && port) rel_fn(port);
        return nullptr;
    }

    uint64_t fb_addr = 0;
    uint64_t fb_len = 0;
    kr = map_fn(conn, snapmetal::kmd::kScanoutMemoryType, mach_task_self(), &fb_addr, &fb_len,
                snapmetal::kmd::kScanoutMapOptions);
    if (kr != KERN_SUCCESS || !fb_addr || fb_len < mode.bytes) {
        char msg[96]{};
        std::snprintf(msg, sizeof(msg), "state=MAP_FAIL kr=0x%x len=%llu",
                      static_cast<uint32_t>(kr), static_cast<unsigned long long>(fb_len));
        if (gDevice) {
            gDevice->set_gop_status_row(msg);
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::GopOpen, kr, "map-0x5343");
        }
        if (close_fn) close_fn(conn);
        if (rel_fn && port) rel_fn(port);
        return nullptr;
    }

    mach_timebase_info_data_t tb{};
    mach_timebase_info(&tb);

    gScanoutModeWidth.store(static_cast<uint32_t>(mode.width), std::memory_order_relaxed);
    gScanoutModeHeight.store(static_cast<uint32_t>(mode.height), std::memory_order_relaxed);

    const kern_return_t pin_kr =
        call_fn(conn, snapmetal::kmd::kHandoffMethodPresent, nullptr, 0, nullptr, nullptr);
    const bool pin_proto_ok = (pin_kr == KERN_SUCCESS);

    {
        char msg[96]{};
        std::snprintf(msg, sizeof(msg), "state=SERVE mode=%llux%llu stride=%llu pin=%u",
                      static_cast<unsigned long long>(mode.width),
                      static_cast<unsigned long long>(mode.height),
                      static_cast<unsigned long long>(mode.stride), pin_proto_ok ? 1u : 0u);
        if (gDevice) {
            gDevice->set_gop_status_row(msg);
            gDevice->flush_diag_rows(true);
        }
    }

    uint64_t offers = 0, ok_frames = 0, fail_frames = 0, timeouts = 0;
    uint64_t cnt_bgra = 0, cnt_f16 = 0, cnt_blank = 0, cnt_pins = 0;
    uint32_t last_us = 0, not_ready_streak = 0;
    bool use_obs = true;
    IOSurfaceRef pinned_surface = nullptr;
    uint32_t pinned_id = 0u;
    void* scanout_base = reinterpret_cast<void*>(static_cast<uintptr_t>(fb_addr));

    auto update_row = [&](bool flush_now) {
        if (!gDevice) return;
        char msg[96]{};
        std::snprintf(msg, sizeof(msg),
                      "state=SERVE off=%llu ok=%llu fail=%llu to=%llu pin=%llu bg=%llu f16=%llu blk=%llu us=%u",
                      static_cast<unsigned long long>(offers),
                      static_cast<unsigned long long>(ok_frames),
                      static_cast<unsigned long long>(fail_frames),
                      static_cast<unsigned long long>(timeouts),
                      static_cast<unsigned long long>(cnt_pins),
                      static_cast<unsigned long long>(cnt_bgra),
                      static_cast<unsigned long long>(cnt_f16),
                      static_cast<unsigned long long>(cnt_blank), last_us);
        gDevice->set_gop_status_row(msg);
        if (flush_now) {
            gDevice->flush_diag_rows(true);
        }
    };

    static const bool diag_rows_on = []() noexcept {
        const char* v = std::getenv("SNAPMETAL_DIAG_ROWS");
        return v && v[0] == '1';
    }();
    uint64_t real_idle_ticks = 0;
    uint64_t last_seen_commits = gDevice ? gDevice->stat_commits.load(std::memory_order_relaxed) : 0u;
    for (;;) {
        const NGPWaitWire wait_req{
            (pin_proto_ok ? (static_cast<uint64_t>(pinned_id) << 32u) : 0ull) | 500u};
        NGPSwapWire swap{};
        size_t swap_sz = sizeof(swap);
        kr = call_fn(conn, snapmetal::kmd::kHandoffMethodWaitSwap, &wait_req, sizeof(wait_req), &swap,
                     &swap_sz);
        if (kr == static_cast<kern_return_t>(0xe00002d6u /* kIOReturnTimeout */)) {
            ++timeouts;
            not_ready_streak = 0;
            // Under DPU Direct Scanout, wait_swap times out every 500ms even during active 120Hz
            // scrolling! Check actual GPU commit activity before treating the device as idle, and
            // keep 128 MiB warm after >=30s of true inactivity (never wipe active working sets!).
            if (gDevice) {
                const uint64_t cur_commits = gDevice->stat_commits.load(std::memory_order_relaxed);
                if (cur_commits == last_seen_commits) {
                    ++real_idle_ticks;
                    if (real_idle_ticks == 60u) {
                        gDevice->trim_idle_bo_pool(128ull * 1024ull * 1024ull);
                    }
                } else {
                    last_seen_commits = cur_commits;
                    real_idle_ticks = 0;
                }
            }
            if (timeouts == 1u || (diag_rows_on && (timeouts % 10u) == 0u)) {
                update_row(true);
            }
            continue;
        }
        real_idle_ticks = 0;
        if (kr != KERN_SUCCESS || swap_sz != sizeof(swap)) {
            ++not_ready_streak;
            if (gDevice) {
                gDevice->record_error(snapmetal::runtime::SnapErrorCode::GopSwap, kr, "wait_swap");
            }
            update_row(true);
            if (kr == static_cast<kern_return_t>(0xe00002d8u /* kIOReturnNotReady */) &&
                not_ready_streak >= 20u) {
                break;
            }
            usleep(50000);
            continue;
        }

        not_ready_streak = 0;
        if (swap.format == kNgpDirectPin) {
            const uint32_t new_id = static_cast<uint32_t>(swap.address & 0xffffffffull);
            if (new_id != pinned_id) {
                IOSurfaceRef new_surf = nullptr;
                uint32_t new_pinned = 0u;
                if (new_id != 0u) {
                    new_surf = lookup_recent_scanout_surface(new_id);
                    if (!new_surf) {
                        new_surf = IOSurfaceLookup(new_id);
                    }
                    if (new_surf) {
                        const size_t sw = IOSurfaceGetWidth(new_surf);
                        const size_t sh = IOSurfaceGetHeight(new_surf);
                        const uint32_t pf = static_cast<uint32_t>(IOSurfaceGetPixelFormat(new_surf));
                        if (sw == mode.width && sh == mode.height && pf == 0x42475241u) {
                            IOSurfaceIncrementUseCount(new_surf);
                            new_pinned = new_id;
                        } else {
                            CFRelease(new_surf);
                            new_surf = nullptr;
                        }
                    }
                } else {
                    clear_recent_scanout_surfaces();
                }
                if (pinned_surface) {
                    IOSurfaceDecrementUseCount(pinned_surface);
                    CFRelease(pinned_surface);
                    pinned_surface = nullptr;
                }
                pinned_surface = new_surf;
                pinned_id = new_pinned;
                ++cnt_pins;
                if (cnt_pins == 1u || (cnt_pins & (cnt_pins - 1u)) == 0u) {
                    update_row(cnt_pins == 1u);
                }
            }
            continue;
        }

        ++offers;
        if (swap.format == kNgpBgrx8888) {
            ++cnt_bgra;
        } else if (swap.format == kNgpRgba16fLinear || swap.format == kNgpRgba16fEncoded) {
            ++cnt_f16;
        } else if (swap.format == kNgpBlankBgrx8888) {
            ++cnt_blank;
        }

        const uint64_t t0 = mach_absolute_time();
        char err_buf[160]{};
        const bool ok = present_swap_to_scanout(mode, scanout_base, swap, err_buf, sizeof(err_buf));
        const uint64_t t1 = mach_absolute_time();
        last_us = static_cast<uint32_t>(((t1 - t0) * tb.numer / tb.denom) / 1000ull);
        if (ok) {
            ++ok_frames;
        } else {
            ++fail_frames;
            if (gDevice) {
                gDevice->record_error(snapmetal::runtime::SnapErrorCode::GopPresent,
                                      static_cast<int32_t>(0xe00002bcu), err_buf);
            }
        }

        const uint32_t comp_status = ok ? 0u : 0xe00002bcu;
        if (use_obs) {
            HoujiScanoutCompleteWire obs{};
            obs.sequence = swap.sequence;
            obs.status = comp_status;
            obs.reserved = 0u;
            obs.observation.version = 2u;
            obs.observation.format = swap.format;
            obs.observation.valid = (1ull << 0u) | (1ull << 9u);
            obs.observation.us[0] = 1u;
            obs.observation.us[9] = std::max<uint64_t>(1u, last_us);
            if (!ok) {
                obs.observation.errorDomain = 2u;
                obs.observation.errorCode = -1;
                size_t ei = 0;
                for (; ei + 1u < sizeof(obs.observation.errorText) && err_buf[ei]; ++ei) {
                    const unsigned char c = static_cast<unsigned char>(err_buf[ei]);
                    obs.observation.errorText[ei] = (c < 32u || c == 127u) ? ' ' : static_cast<char>(c);
                }
                obs.observation.errorText[ei] = '\0';
                if (ei == 0u) {
                    std::snprintf(obs.observation.errorText, sizeof(obs.observation.errorText),
                                  "snapmetal gop present failed");
                }
            }
            kr = call_fn(conn, snapmetal::kmd::kHandoffMethodCompleteSwap, &obs, sizeof(obs), nullptr, nullptr);
            if (kr == static_cast<kern_return_t>(0xe00002c2u /* kIOReturnBadArgument */)) {
                use_obs = false;
            }
        }
        if (!use_obs) {
            const NGPCompleteWire basic{swap.sequence, comp_status, 0u};
            kr = call_fn(conn, snapmetal::kmd::kHandoffMethodCompleteSwap, &basic, sizeof(basic), nullptr,
                         nullptr);
        }
        if (kr != KERN_SUCCESS && gDevice) {
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::GopSwap, kr, "complete_swap");
        }
        const bool milestone = (offers == 1u) || ((offers & (offers - 1u)) == 0u);
        if (milestone) {
            update_row(offers == 1u);
        }
    }

    if (pinned_surface) {
        IOSurfaceDecrementUseCount(pinned_surface);
        CFRelease(pinned_surface);
        pinned_surface = nullptr;
        pinned_id = 0u;
    }
    clear_recent_scanout_surfaces();

    if (unmap_fn && fb_addr) {
        (void)unmap_fn(conn, snapmetal::kmd::kScanoutMemoryType, mach_task_self(), fb_addr);
    }
    if (close_fn && conn) {
        (void)close_fn(conn);
    }
    if (rel_fn && port) {
        (void)rel_fn(port);
    }
    return nullptr;
}

} // namespace

// ---- Plugin Entrypoint Class ----

@interface NativeAdrenoMetalDevice : _MTLDevice
- (id)initWithAcceleratorPort:(unsigned)port;
@end

@implementation NativeAdrenoMetalDevice

- (id)initWithAcceleratorPort:(unsigned)port {
    self = [super init];
    if (!self || !port) return nil;

    char pub_path[1024]{};
    if (!sibling_file_path("NativeAdrenoMetal.publish", pub_path, sizeof(pub_path)) ||
        !is_listed_client()) {
        return nil;
    }

    static dispatch_once_t once_token;
    dispatch_once(&once_token, ^{
        gClsSnapBuffer = [SnapMTLBuffer class];
        gClsSnapTexture = [SnapMTLTexture class];
        gClsSnapSampler = [SnapMTLSampler class];
        gClsSnapDepthStencil = [SnapMTLDepthStencil class];
        gClsSnapFunction = [SnapMTLFunction class];
        gClsSnapRenderPipeline = [SnapMTLRenderPipeline class];
        gClsSnapTilePipeline = [SnapMTLTilePipeline class];
        gClsSnapComputePipeline = [SnapMTLComputePipeline class];
        gClsSnapEvent = [SnapMTLEvent class];
        gClsSnapSharedEvent = [SnapMTLSharedEvent class];
        gClsSnapFence = [SnapMTLFence class];
        gClsSnapArgumentEncoder = [SnapMTLArgumentEncoder class];
        gClsSnapIndirectCommandBuffer = [SnapMTLIndirectCommandBuffer class];
        gClsSnapAccelerationStructure = [SnapMTLAccelerationStructure class];
        gClsSnapVisibleFunctionTable = [SnapMTLVisibleFunctionTable class];
        gClsSnapIntersectionFunctionTable = [SnapMTLIntersectionFunctionTable class];
        gClsSnapFunctionHandle = [SnapMTLFunctionHandle class];
        gClsSnapBinaryArchive = [SnapMTLBinaryArchive class];
        gClsSnapDynamicLibrary = [SnapMTLDynamicLibrary class];
        gClsSnapPipelineLibrary = [SnapMTLPipelineLibrary class];
        gClsSnapCounterSampleBuffer = [SnapMTLCounterSampleBuffer class];
        gClsSnapRasterizationRateMap = [SnapMTLRasterizationRateMap class];
        gClsSnapResidencySet = [SnapMTLResidencySet class];
        gClsSnapIOFileHandle = [SnapMTLIOFileHandle class];
        gClsSnapHeap = [SnapMTLHeap class];

        if (Protocol* pl = objc_getProtocol("MTLPipelineLibrary")) {
            class_addProtocol(gClsSnapPipelineLibrary, pl);
        }
        if (Protocol* pl_spi = objc_getProtocol("MTLPipelineLibrarySPI")) {
            class_addProtocol(gClsSnapPipelineLibrary, pl_spi);
        }

        setenv("CA_DISABLE_FRAMEBUFFER_COMPRESSION", "1", 1);
        CFPreferencesSetAppValue(CFSTR("CAEnableDeepFramebuffer"), kCFBooleanFalse,
                                 kCFPreferencesCurrentApplication);
        CFPreferencesSetAppValue(CFSTR("CAEnableFramebufferCompression"), kCFBooleanFalse,
                                 kCFPreferencesCurrentApplication);
        CFPreferencesSetAppValue(CFSTR("CAEnableIOSurfaceCompression"), kCFBooleanFalse,
                                 kCFPreferencesCurrentApplication);
        CFPreferencesSetAppValue(CFSTR("disable-buffer-compression"), kCFBooleanTrue,
                                 CFSTR("com.apple.corevideo"));

        int (*io_release_fn)(unsigned) = nullptr;
        bool port_retained = false;
        if (void* iokit = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_NOW | RTLD_LOCAL)) {
            io_release_fn = reinterpret_cast<int (*)(unsigned)>(dlsym(iokit, "IOObjectRelease"));
            if (auto retain = reinterpret_cast<int (*)(unsigned)>(dlsym(iokit, "IOObjectRetain"))) {
                retain(port);
                port_retained = true;
            }
            if (auto fn = reinterpret_cast<int (*)(unsigned, uint64_t*)>(
                    dlsym(iokit, "IORegistryEntryGetRegistryEntryID"))) {
                fn(port, &gRegistryID);
            }
        }

        snapmetal::kmd::emit_iokit_marker(port, 0x6800u);
        auto owned = snapmetal::runtime::SnapDevice::open_iokit(port);
        if (!owned) {
            snapmetal::kmd::emit_iokit_marker(port, 0x68f2u);
            NSLog(@"snapmetal: open_iokit failed on service 0x%x", port);
            if (port_retained && io_release_fn) {
                io_release_fn(port);
            }
            return;
        }
        gDevice = owned.release();
        gDevice->emit_marker(0x6801u);

        Class base = objc_getClass("_MTLDevice");
        if (!base) base = [NSObject class];
        Class cls = objc_allocateClassPair(base, "SnapMetalDevice", 0);
        if (!cls) return;
        unsigned count = 0;
        Method* methods = class_copyMethodList([SnapMTLDeviceMethods class], &count);
        for (unsigned i = 0; i < count; ++i) {
            class_addMethod(cls, method_getName(methods[i]), method_getImplementation(methods[i]),
                            method_getTypeEncoding(methods[i]));
        }
        free(methods);
        class_addProtocol(cls, @protocol(MTLDevice));
        if (Protocol* spi = objc_getProtocol("MTLDeviceSPI")) {
            class_addProtocol(cls, spi);
        }
        objc_registerClassPair(cls);

        gDeviceObject = [cls new];
        if (!gDeviceObject) return;
        if ([gDeviceObject respondsToSelector:@selector(initLimits)]) {
            [gDeviceObject initLimits];
        }
        if ([gDeviceObject respondsToSelector:@selector(initFeatureQueries)]) {
            [gDeviceObject initFeatureQueries];
        }
        gDevice->emit_marker(0x6802u);
        gDevice->emit_client_diag_row("INIT");

        if (const char* prog = getprogname(); prog && std::strcmp(prog, "backboardd") == 0) {
            if (void* iokit = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_NOW | RTLD_LOCAL)) {
                if (auto retain = reinterpret_cast<int (*)(unsigned)>(dlsym(iokit, "IOObjectRetain"))) {
                    retain(port);
                }
            }
            pthread_attr_t attr{};
            pthread_attr_init(&attr);
            pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);

            pthread_t gop_tid{};
            pthread_create(&gop_tid, &attr, &snapmetal_gop_scanout_thread,
                           reinterpret_cast<void*>(static_cast<uintptr_t>(port)));

            pthread_t tid{};
            pthread_create(
                &tid, &attr,
                [](void*) -> void* {
                    const char* drv = std::getenv("SNAPMETAL_DIAG_ROWS");
                    const bool diag_on = drv && drv[0] == '1';
                    bool first = true;
                    for (;;) {
                        sleep(diag_on ? 10 : 60);
                        if (diag_on || first) {
                            first = false;
                            gDevice->flush_diag_rows(true);
                        }
                        if (diag_on) {
                            const auto st = gDevice->snapshot_telemetry();
                            NSLog(@"snapmetal-status: commits=%llu done=%llu passes=%llu draws=%llu disp=%llu pipes=%llu surf=%llu errs=%llu (%s)",
                                  static_cast<unsigned long long>(st.commits),
                                  static_cast<unsigned long long>(st.gpu_completed),
                                  static_cast<unsigned long long>(st.passes),
                                  static_cast<unsigned long long>(st.draws),
                                  static_cast<unsigned long long>(st.dispatches),
                                  static_cast<unsigned long long>(st.pipelines),
                                  static_cast<unsigned long long>(st.surface_textures),
                                  static_cast<unsigned long long>(st.problems),
                                  st.last_error.c_str());
                        }
                    }
                    return nullptr;
                },
                nullptr);
            pthread_attr_destroy(&attr);
        }
        gDevice->emit_marker(0x6803u);
    });
    return gDeviceObject;
}

@end
