// Pure-SnapMetal ObjC++ NativeAdrenoMetal.bundle Runtime for Xiaomi 14 (houji, Adreno 750, iOS 27)
// Zero Vulkan, zero Turnip, zero metal2vulkan, zero AdrenoMetal.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurfaceRef.h>
#import <dispatch/dispatch.h>
#import <objc/message.h>
#import <objc/runtime.h>
#import <os/log.h>
#include <CommonCrypto/CommonDigest.h>

#include "snapmetal/runtime.hpp"
#include "snapmetal/bitcode_air_reader.hpp"
#include "snapmetal/dag_parser.hpp"
#include "snapmetal/tex_sw_decode.hpp"
#include "snapmetal/mtl4_helpers.hpp"
#include "houji_display_hooks.h"
#if defined(SNAPMETAL_HOST_HARNESS) && !defined(SNAPMETAL_WITH_IOKIT)
// Host harness build (macOS, mock KMD): there is no IOKit service to send markers to.
namespace snapmetal::kmd {
inline void emit_iokit_marker(uint32_t, uint16_t) noexcept {}
} // namespace snapmetal::kmd
#endif

namespace {
__attribute__((constructor)) void snapmetal_install_houji_display_hooks_fallback(void) {
    // Never invoke ObjC/dyld APIs synchronously inside dlopen() constructor (avoids holding the
    // dyld global lock against UIKit/CoreServices locks — fixes iconservicesagent AB-BA deadlock).
    const char *prog = getprogname();
    if (prog && prog[0] != '\0') {
        static const char *const kHeadlessDaemons[] = {
            "iconservicesagent",
            "iconservicesd",
            "MTLAssetUpgraderD",
            "coresymbolicationd",
            "ReportCrash",
            "mediaserverd",
            "audiomxd",
            "com.apple.WebKit.GPU",
            "com.apple.WebKit.Networking",
            "launchd",
            "logd",
            "notifyd",
            "cfprefsd",
            "dasd",
            "watchdogd",
        };
        for (const char *name : kHeadlessDaemons) {
            if (std::strcmp(prog, name) == 0) return;
        }
    }
    dispatch_async(dispatch_get_main_queue(), ^{
        houji_install_display_hooks();
    });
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
#include <queue>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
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
- (void)initGPUFamilySupport;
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
    static std::atomic<uint32_t> sErrLogCount{0u};
    if (sErrLogCount.fetch_add(1u, std::memory_order_relaxed) < 40u) {
        const char* prog = getprogname();
        os_log(OS_LOG_DEFAULT, "H27-MTL-ERR: proc=%{public}s msg=%{public}s",
               prog ? prog : "?", msg ? msg.UTF8String : "(null)");
    }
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
                if (match("maxFramebufferStorageBits")) v = 512ull;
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
                else if (match("minBufferNoCopyAlignmentBytes")) v = static_cast<uint64_t>(getpagesize());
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
    switch (static_cast<NSUInteger>(t)) {
    case MTLPrimitiveTypePoint: return PT::PointList;
    case MTLPrimitiveTypeLine: return PT::LineList;
    case MTLPrimitiveTypeLineStrip: return PT::LineStrip;
    case MTLPrimitiveTypeTriangleStrip: return PT::TriangleStrip;
    case 5u: return PT::LineStrip;   // AppleMetalGLRenderer private openGLMode GL_LINE_LOOP (A750 dropped DI_PT_LINELOOP)
    case 6u: return PT::TriangleFan; // AppleMetalGLRenderer private openGLMode GL_TRIANGLE_FAN (DI_PT_TRIFAN=5)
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
    return snapmetal::apple8::function_handle_id(name);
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

namespace {
// Apple GPU Mach-O CPU type/subtype that Metal's newArchitectureNameString() decodes to
// "applegpu_g14p" (subtypes 0x162 and 0x172 both map there).
constexpr cpu_type_t kSnapArchCpuType = 0x01000013;
constexpr cpu_subtype_t kSnapArchCpuSubtype = 0x162;
} // namespace

// Setters of Metal's private MTLTargetDeviceArchitecture (cpuType/subType are `unsigned int`).
@protocol SnapMTLTargetDeviceArchitectureSPI <NSObject>
- (void)setCpuType:(uint32_t)cpuType;
- (void)setSubType:(uint32_t)subType;
@end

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
- (cpu_type_t)cpuType { return kSnapArchCpuType; }
- (cpu_subtype_t)cpuSubtype { return kSnapArchCpuSubtype; }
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
    MTLStructType* _bufStructType;
    MTLPointerType* _bufPointerType;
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
- (MTLStructType*)bufferStructType { return _bufStructType; }
- (MTLPointerType*)bufferPointerType { return _bufPointerType; }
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
    MTLStructType* _bufStructType;
    MTLPointerType* _bufPointerType;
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
- (MTLStructType*)bufferStructType { return _bufStructType; }
- (MTLPointerType*)bufferPointerType { return _bufPointerType; }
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
    NSArray<MTLArgument*>* _objectArguments;
    NSArray<MTLArgument*>* _meshArguments;
    NSUInteger _usageFlags;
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
- (NSArray<MTLArgument*>*)objectArguments { return _objectArguments ?: @[]; }
- (NSArray<MTLArgument*>*)meshArguments { return _meshArguments ?: @[]; }
- (NSArray*)vertexBuiltInArguments { return @[]; }
- (NSArray*)objectBuiltInArguments { return @[]; }
- (NSArray*)meshBuiltInArguments { return @[]; }
- (NSUInteger)usageFlags { return _usageFlags; }
- (NSDictionary*)performanceStatistics { return @{}; }
- (unsigned)traceBufferIndex { return 0u; }
- (NSArray*)constantSamplerDescriptors { return @[]; }
- (NSArray*)constantSamplerUniqueIdentifiers { return @[]; }
- (NSArray*)postVertexDumpOutputs { return @[]; }
- (NSUInteger)postVertexDumpStride { return 0u; }
- (id)imageBlockDataReturn { return nil; }
- (NSData*)vertexPluginReturnData { return nil; }
- (NSData*)fragmentPluginReturnData { return nil; }
- (NSData*)objectPluginReturnData { return nil; }
- (NSData*)meshPluginReturnData { return nil; }
- (NSString*)formattedDescription:(NSUInteger)indent {
    (void)indent;
    return [self description];
}
- (void)doesNotRecognizeSelector:(SEL)selector {
    if (gDevice) gDevice->probe().record_unrecognized_selector(sel_getName(selector));
    abort_missing_selector(object_getClassName(self), selector);
    [super doesNotRecognizeSelector:selector];
}
@end

@interface SnapMTLComputePipelineReflection : MTLComputePipelineReflection {
@public
    NSArray<id<MTLBinding>>* _bindings;
    NSArray<MTLArgument*>* _arguments;
    NSUInteger _usageFlags;
}
@end

@implementation SnapMTLComputePipelineReflection
- (NSArray<id<MTLBinding>>*)bindings { return _bindings ?: @[]; }
- (NSArray<MTLArgument*>*)arguments { return _arguments ?: @[]; }
- (NSArray*)builtInArguments { return @[]; }
- (NSUInteger)usageFlags { return _usageFlags; }
- (NSDictionary*)performanceStatistics { return @{}; }
- (unsigned)traceBufferIndex { return 0u; }
- (NSArray*)constantSamplerDescriptors { return @[]; }
- (NSArray*)constantSamplerUniqueIdentifiers { return @[]; }
- (NSData*)pluginReturnData { return nil; }
- (NSString*)formattedDescription:(NSUInteger)indent {
    (void)indent;
    return [self description];
}
- (void)doesNotRecognizeSelector:(SEL)selector {
    if (gDevice) gDevice->probe().record_unrecognized_selector(sel_getName(selector));
    abort_missing_selector(object_getClassName(self), selector);
    [super doesNotRecognizeSelector:selector];
}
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
        a->_bufStructType = b->_bufStructType;
        a->_bufPointerType = b->_bufPointerType;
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
/// BO this resource owns outright (nil for views and non-resources), for the H27-SM-VO accounting.
- (snapmetal::runtime::GpuBo*)_snapRootBo;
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
- (snapmetal::runtime::GpuBo*)_snapRootBo { return nullptr; }
- (void)makeAliasable {
    [self _releaseHeapAccounting];
    // Accounting only: the BO stays allocated (H27-SM-VO heap_alias shows how much that is).
    if (_parentHeap && gDevice) {
        gDevice->set_bo_origin([self _snapRootBo], snapmetal::runtime::BoOrigin::HeapAliased);
    }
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
    wm.words[0] = 0ULL;
    wm.words[1] = 0ULL;
    return wm;
}
- (void)initializeTextureMemory:(void*)textureMemory {
    if (textureMemory && _size > 0) {
        std::memset(textureMemory, 0, _size);
    }
}
- (void)finalizeTextureMemory:(void*)textureMemory {
    if (textureMemory && _size > 0) {
        if (_size >= 16u) {
            const SnapMTLTextureLayoutWatermark wm = [self watermark];
            std::memcpy(static_cast<uint8_t*>(textureMemory) + (_size - 16u), &wm, sizeof(wm));
        }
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
        const uint64_t data_limit = (_size >= 16u) ? static_cast<uint64_t>(_size - 16u) : static_cast<uint64_t>(_size);
        for (size_t row = 0; row < bh_cnt; ++row) {
            const uint64_t dst_off =
                dst_plane_off + static_cast<uint64_t>(by + row) * dst_pitch +
                static_cast<uint64_t>(bx) * _bpp;
            if (dst_off + row_bytes > data_limit) continue;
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
static std::shared_ptr<snapmetal::runtime::GpuBo> snap_accel_struct_bo(id obj);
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
                    if (bo->cpu() && blas_va >= bo->gpu_va &&
                        (blas_va - bo->gpu_va) + sizeof(snapmetal::apple8::AccelStructHeader) <= bo->bytes) {
                        if (out_cpu_hdr) {
                            *out_cpu_hdr = reinterpret_cast<const snapmetal::apple8::AccelStructHeader*>(
                                static_cast<const uint8_t*>(bo->cpu()) + (blas_va - bo->gpu_va));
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
    uint32_t _rotation;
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
    [coder encodeInt64:_rotation forKey:@"snap_rot"];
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
        _rotation = static_cast<uint32_t>([coder decodeInt64ForKey:@"snap_rot"]);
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
    std::vector<std::weak_ptr<snapmetal::runtime::GpuBo>> _childBos;
    std::shared_ptr<snapmetal::runtime::SnapBuffer> _backingBuf;
    MTLResourceOptions _opts;
    MTLHeapType _heapType;
}
- (void)snapRegisterChildBo:(const std::shared_ptr<snapmetal::runtime::GpuBo>&)bo;
- (void)snapTrackAllBosInto:(const std::shared_ptr<snapmetal::runtime::SnapCommandBuffer>&)cb;
@end

// ---- MTLBuffer / MTLTexture / MTLSamplerState / MTLDepthStencilState ----

@class SnapMTLTexture;

// Forward declarations for buffer-backed MTLTensor helpers defined below.
@class SnapMTLBuffer;
static id<MTLTensor> snap_create_tensor_on_buffer(SnapMTLBuffer* buffer,
                                                  MTLTensorDescriptor* descriptor,
                                                  NSUInteger offset,
                                                  NSError* __autoreleasing* error);
static void snap_copy_tensor_cpu(id<MTLTensor> srcTensor,
                                 MTLTensorExtents* srcOrigin,
                                 MTLTensorExtents* srcDims,
                                 id<MTLTensor> dstTensor,
                                 MTLTensorExtents* dstOrigin,
                                 MTLTensorExtents* dstDims);

static inline int snapmetal_max_apple_family() noexcept {
    static const int max_apple = []() noexcept -> int {
        const char* v = std::getenv("SNAPMETAL_MAX_APPLE_FAMILY");
        if (!v || !v[0]) v = std::getenv("SNAPMETAL_MAX_FAMILY");
        if (v && v[0] >= '1' && v[0] <= '9') {
            const int n = std::atoi(v);
            if (n >= 1 && n <= 10) return n;
        }
        return 8; // Conservative default; set SNAPMETAL_MAX_APPLE_FAMILY=9 to expose Apple9 + Metal4.
    }();
    return max_apple;
}

@interface SnapMTLBuffer : SnapMTLObject <MTLBuffer> {
@public
    std::shared_ptr<snapmetal::runtime::SnapBuffer> _buf;
    MTLResourceOptions _opts;
    IOSurfaceRef _surface;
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
- (instancetype)init {
    self = [super init];
    if (self && gDevice) gDevice->stat_obj_buffers_live.fetch_add(1u, std::memory_order_relaxed);
    return self;
}
- (void)dealloc {
    if (gDevice) {
        gDevice->stat_obj_buffers_live.fetch_sub(1u, std::memory_order_relaxed);
        // If this was the last reference the BO leaves the accounting right after; otherwise it
        // shows up as `released`: the client let go, a command buffer or view still holds it.
        gDevice->set_bo_origin([self _snapRootBo], snapmetal::runtime::BoOrigin::Released);
    }
    if (_surface) {
        CFRelease(_surface);
        _surface = nullptr;
    }
}
- (snapmetal::runtime::GpuBo*)_snapRootBo { return (_buf && _buf->bo) ? _buf->bo.get() : nullptr; }
- (NSUInteger)length { return _buf ? static_cast<NSUInteger>(_buf->length) : 0; }
- (void*)contents {
    // MTLStorageModePrivate has no CPU contents (Metal returns NULL). Its BO may also have no
    // CPU view at all, or one that is not Normal memory, so it is never handed to a client.
    if (!_buf || ((_buf->resource_options >> 4u) & 0xfu) == 2u) return nullptr;
    return _buf->external_contents();
}
- (uint64_t)gpuAddress { return _buf ? _buf->gpu_address() : 0; }
- (MTLResourceID)gpuResourceID {
    return make_mtl_resource_id(_buf ? _buf->gpu_resource_id() : 0ull);
}
- (MTLBufferSparseTier)sparseBufferTier { return MTLBufferSparseTierNone; }
- (nullable id<MTLTensor>)newTensorWithDescriptor:(MTLTensorDescriptor*)descriptor
                                           offset:(NSUInteger)offset
                                            error:(__autoreleasing NSError**)error {
    return snap_create_tensor_on_buffer(self, descriptor, offset, error);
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
    // Nothing was modified through a mapping that does not exist: do not create one here.
    if (_buf && _buf->bo && _buf->bo->cpu_if_mapped() && range.length > 0 &&
        range.location <= _buf->length && range.length <= _buf->length - range.location) {
        void* ptr = static_cast<uint8_t*>(_buf->bo->cpu_if_mapped()) + _buf->offset + range.location;
        if (_buf->device && _buf->bo->needs_cpu_cache_maint()) {
            if (_buf->device->flush_noncoherent_range(_buf->bo.get(), ptr, range.length,
                                                      /*invalidate=*/false)) {
                if (!_buf->bo->cpu_writable_noncoherent &&
                    range.location == 0 && range.length == _buf->length && _buf->offset == 0) {
                    _buf->bo->cpu_dirtied = false;
                    _buf->bo->nc_flags |= 4u; // did_modify_cleared
                }
            } else {
                _buf->bo->cpu_dirtied = true;
            }
        } else if (_buf->bo->needs_cpu_cache_maint()) {
            snapmetal::runtime::SnapDevice::dcache_clean_poc(ptr, range.length);
            if (!_buf->bo->cpu_writable_noncoherent &&
                range.location == 0 && range.length == _buf->length && _buf->offset == 0) {
                _buf->bo->cpu_dirtied = false;
                _buf->bo->nc_flags |= 4u; // did_modify_cleared
            }
        } else {
            snapmetal::runtime::SnapDevice::dcache_flush(ptr, range.length);
        }
    }
}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    return (state == MTLPurgeableStateKeepCurrent) ? MTLPurgeableStateNonVolatile : state;
}
- (IOSurfaceRef)iosurface { return _surface; }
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
    if ([d respondsToSelector:@selector(rotation)]) {
        td.rotation = static_cast<uint32_t>(
            reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(d, @selector(rotation)));
    }

    snapmetal::gmem::PixelFormat pf{};
    bool srgb = false;
    uint32_t bpp = 0;
    // Buffer-backed linear textures hold caller-supplied raw bytes in the exact requested Metal
    // pixel format (including raw biased BGRA10_XR / BGR10_XR), so never blindly reinterpret
    // XR10 buffers as RGBA16Float; SnapCommandBuffer unpacks/packs XR10 inline on the GPU.
    const bool mapped =
        snapmetal::runtime::SnapDevice::map_mtl_pixel_format(td.pixel_format, &pf, &srgb, &bpp);
    if (!mapped || !_buf->bo || td.width == 0u || td.height == 0u) {
        return nil;
    }
    uint32_t bw = 1u, bh = 1u;
    if (snapmetal::gmem::is_compressed_format(pf)) {
        snapmetal::runtime::SnapDevice::compressed_block_dims(pf, &bw, &bh);
    }
    const uint64_t eff_w_units = (static_cast<uint64_t>(td.width) + bw - 1u) / bw;
    const uint64_t eff_h_units = (static_cast<uint64_t>(td.height) + bh - 1u) / bh;
    const uint64_t min_row = eff_w_units * static_cast<uint64_t>(bpp);
    const uint64_t bpr_u64 = static_cast<uint64_t>(bytesPerRow);
    const bool off_ovf = (static_cast<uint64_t>(offset) > UINT64_MAX - _buf->offset);
    const uint64_t full_off = off_ovf ? UINT64_MAX : (_buf->offset + static_cast<uint64_t>(offset));
    const bool mul_ovf = (bpr_u64 != 0u && eff_h_units > UINT64_MAX / bpr_u64);
    const uint64_t span = mul_ovf ? UINT64_MAX : (bpr_u64 * eff_h_units);
    const bool end_ovf = off_ovf || mul_ovf || (full_off > UINT64_MAX - span);
    const uint64_t bo_bytes = _buf->bo->bytes;
    if (bpr_u64 < min_row || end_ovf || (full_off + span) > bo_bytes) {
        if (gDevice) {
            gDevice->xray_log("BBI-OOB b%llu o%llu p%llu h%llu m%llu z%llu",
                              static_cast<unsigned long long>(_buf->bo->handle),
                              static_cast<unsigned long long>(full_off),
                              static_cast<unsigned long long>(bpr_u64),
                              static_cast<unsigned long long>(eff_h_units),
                              static_cast<unsigned long long>(min_row),
                              static_cast<unsigned long long>(bo_bytes));
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::IosurfaceTex, 0,
                                  "buftex OOB bpr=" + std::to_string(bpr_u64) +
                                      " min=" + std::to_string(min_row) +
                                      " off=" + std::to_string(full_off) +
                                      " sz=" + std::to_string(bo_bytes));
        }
        return nil;
    }
    auto tex = std::make_shared<snapmetal::runtime::SnapTexture>();
    tex->device = gDevice;
    tex->bo = _buf->bo;
    tex->parent_buffer = _buf;
    tex->desc = td;
    // A texture over a buffer has the buffer's (the client's) layout: nothing is stored turned.
    tex->declared_rotation = td.rotation;
    tex->desc.rotation = 0u;
    tex->snap_format = pf;
    tex->srgb = srgb;
    tex->force_opaque_alpha = (td.pixel_format == 554u || td.pixel_format == 555u);
    tex->bytes_per_row = static_cast<uint32_t>(bpr_u64);
    tex->base_offset = static_cast<uint32_t>(full_off);
    tex->init_mip_layout(tex->bytes_per_row);
    if (gDevice) {
        tex->xray_id = gDevice->alloc_xray_tex_id();
    }
    if (_surface != nullptr) {
        tex->iosurface_id = IOSurfaceGetID(_surface);
        tex->iosurface_4cc = IOSurfaceGetPixelFormat(_surface);
    }
    if (gDevice) {
        gDevice->xray_log_bb_buffer_texture(tex, tex->iosurface_id, tex->iosurface_4cc);
    }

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
- (instancetype)init {
    self = [super init];
    if (self && gDevice) gDevice->stat_obj_textures_live.fetch_add(1u, std::memory_order_relaxed);
    return self;
}
- (void)dealloc {
    if (gDevice) {
        gDevice->stat_obj_textures_live.fetch_sub(1u, std::memory_order_relaxed);
        gDevice->set_bo_origin([self _snapRootBo], snapmetal::runtime::BoOrigin::Released);
    }
    if (_surface) CFRelease(_surface);
}
- (snapmetal::runtime::GpuBo*)_snapRootBo {
    // Views (of a texture or a buffer) share their parent's BO and do not own it.
    if (!_tex || !_tex->bo || _parentTexture || _parentBuffer || _tex->parent_texture ||
        _tex->parent_buffer) {
        return nullptr;
    }
    return _tex->bo.get();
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
- (BOOL)allowGPUOptimizedContents { return (_tex && _tex->is_tile3()) ? YES : NO; }
- (MTLTextureSwizzleChannels)swizzle {
    return unpack_mtl_swizzle(_tex ? _tex->desc.swizzle_packed : 0u);
}
- (BOOL)isFramebufferOnly { return _tex ? _tex->desc.framebuffer_only : NO; }
- (BOOL)isMemoryless { return [self storageMode] == MTLStorageModeMemoryless; }
- (NSUInteger)resourceIndex { return 0u; }
- (NSUInteger)tailSize { return 0u; }
- (NSUInteger)minLOD { return 0u; }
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
- (NSUInteger)rotation { return _tex ? _tex->declared_rotation : 0; }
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
    // A shader that reaches a rotated surface through its resource ID (argument buffer) reads the
    // stored image: there is no draw-time binding to redirect to the upright shadow.
    if (_tex && gDevice && snapmetal::runtime::texture_is_rotated(_tex->desc)) {
        gDevice->report_rot_bypass("gpuResourceID", *_tex);
    }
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
    h->_rotation = _tex->desc.rotation; // the shared surface's stored pixels are turned for every wrapper
    return h;
}
- (BOOL)isCompressed {
    return (_tex &&
            (snapmetal::runtime::SnapDevice::is_compressed_format(_tex->snap_format) ||
             snapmetal::runtime::is_pvrtc_mtl_format(_tex->desc.pixel_format)))
               ? YES
               : NO;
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
- (BOOL)canGenerateMipmapLevels {
    if (!_tex) return NO;
    return (_tex->desc.mip_levels > 1u &&
            !snapmetal::runtime::SnapDevice::is_compressed_format(_tex->snap_format) &&
            !snapmetal::runtime::is_pvrtc_mtl_format(_tex->desc.pixel_format))
               ? YES
               : NO;
}
- (void)generateMipmapLevel:(NSUInteger)level slice:(NSUInteger)slice {
    (void)level;
    (void)slice;
    // Software CPU mipmap generation fallback matching blit encoder semantics.
    if (!_tex || !gDevice || _tex->desc.mip_levels <= 1u) return;
    if (auto q = gDevice->new_command_queue()) {
        if (auto cb = q->create_command_buffer()) {
            if (cb->begin_blit_pass()) {
                cb->blit_generate_mipmaps(_tex);
                (void)cb->end_blit_pass();
            }
            (void)cb->commit();
        }
    }
}
- (id<MTLTexture>)newCompressedTextureViewWithPixelFormat:(MTLPixelFormat)pf
                                              textureType:(MTLTextureType)tt
                                                    level:(NSUInteger)level
                                                    slice:(NSUInteger)slice {
    return [self newTextureViewWithPixelFormat:pf
                                   textureType:tt
                                        levels:NSMakeRange(level, 1u)
                                        slices:NSMakeRange(slice, 1u)];
}
- (NSUInteger)numFaces {
    if (!_tex) return 1u;
    return (_tex->desc.texture_type == MTLTextureTypeCube ||
            _tex->desc.texture_type == MTLTextureTypeCubeArray)
               ? 6u
               : 1u;
}
- (uint64_t)gpuHandle { return [self gpuResourceID]._impl; }
- (MTLTextureUsage)usageFlags { return [self usage]; }
- (uint32_t)swizzleKey {
    // Match Apple -[MTLIOAccelTexture swizzleKey] exact 4-byte encoding:
    // r | (g<<8) | (b<<16) | (a<<24) (identity = 0x05040302) so AppleMetalGLRenderer
    // never double-swizzles GL_LUMINANCE_ALPHA / GL_ALPHA video textures!
    const MTLTextureSwizzleChannels c = unpack_mtl_swizzle(_tex ? _tex->desc.swizzle_packed : 0u);
    return static_cast<uint32_t>(c.red) |
           (static_cast<uint32_t>(c.green) << 8u) |
           (static_cast<uint32_t>(c.blue) << 16u) |
           (static_cast<uint32_t>(c.alpha) << 24u);
}
- (NSUInteger)sparseSurfaceDefaultValue { return 0u; }
- (NSUInteger)colorSpaceConversionMatrix { return 0u; }
- (NSInteger)compressionFeedback { return 0; }
- (void)didModifyData {}
- (SnapMTL4BufferRange)compressionMetadata { return SnapMTL4BufferRange{0ull, 0ull}; }
@end

@implementation SnapMTLHeap
- (void)dealloc {
    if (gDevice && _usedSizePtr) {
        gDevice->stat_heaps_live.fetch_sub(1u, std::memory_order_relaxed);
        gDevice->stat_heaps_declared_bytes.fetch_sub(_size, std::memory_order_relaxed);
    }
}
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
- (void)snapRegisterChildBo:(const std::shared_ptr<snapmetal::runtime::GpuBo>&)bo {
    if (!bo) return;
    std::lock_guard<std::mutex> lock(_heapMu);
    if (_childBos.size() >= 64u) {
        _childBos.erase(std::remove_if(_childBos.begin(), _childBos.end(),
                                       [](const std::weak_ptr<snapmetal::runtime::GpuBo>& w) {
                                           return w.expired();
                                       }),
                        _childBos.end());
    }
    _childBos.push_back(bo);
}
- (void)snapTrackAllBosInto:(const std::shared_ptr<snapmetal::runtime::SnapCommandBuffer>&)cb {
    if (!cb) return;
    std::vector<std::shared_ptr<snapmetal::runtime::GpuBo>> live;
    {
        std::lock_guard<std::mutex> lock(_heapMu);
        live.reserve(_childBos.size());
        auto it = _childBos.begin();
        while (it != _childBos.end()) {
            if (auto sp = it->lock()) {
                live.push_back(std::move(sp));
                ++it;
            } else {
                it = _childBos.erase(it);
            }
        }
    }
    for (const auto& bo : live) {
        cb->track_bo(bo);
        cb->note_use_resource_bo(bo, /*is_read=*/true, /*is_write=*/false, /*is_compute=*/false);
    }
}
- (id<MTLBuffer>)_allocBufferWithLength:(NSUInteger)length
                                options:(MTLResourceOptions)options
                                 offset:(NSUInteger)offset {
    if (!gDeviceObject) return nil;
    id<MTLBuffer> b = nil;
    if (_heapType == MTLHeapTypePlacement && gDevice && _size > 0u &&
        offset <= _size && length <= _size - offset) {
        std::shared_ptr<snapmetal::runtime::SnapBuffer> backing;
        {
            std::lock_guard<std::mutex> lock(_heapMu);
            if (!_backingBuf) {
                const uint64_t backingLen =
                    (static_cast<uint64_t>(_size) + 4095ull) & ~4095ull;
                _backingBuf = gDevice->new_buffer(backingLen, static_cast<uint32_t>(_opts));
                if (_backingBuf && _backingBuf->bo) {
                    gDevice->set_bo_origin(_backingBuf->bo, snapmetal::runtime::BoOrigin::HeapRes);
                    _childBos.push_back(_backingBuf->bo);
                }
            }
            backing = _backingBuf;
        }
        if (backing && backing->bo && offset + length <= backing->length) {
            auto sub = std::make_shared<snapmetal::runtime::SnapBuffer>();
            sub->device = gDevice;
            sub->bo = backing->bo;
            sub->offset = backing->offset + static_cast<uint64_t>(offset);
            sub->length = static_cast<uint64_t>(length);
            sub->resource_options = static_cast<uint32_t>(options);
            SnapMTLBuffer* sb = [SnapMTLBuffer new];
            sb->_buf = std::move(sub);
            sb->_opts = options;
            sb->_parentHeap = (id<MTLHeap>)self;
            sb->_heapOffset = offset;
            b = (id<MTLBuffer>)sb;
        }
    }
    if (!b) {
        b = [(id<MTLDevice>)gDeviceObject newBufferWithLength:length options:options];
        if ([(id)b isKindOfClass:[SnapMTLObject class]]) {
            ((SnapMTLObject*)b)->_parentHeap = (id<MTLHeap>)self;
            ((SnapMTLObject*)b)->_heapOffset = offset;
            if (gDevice) {
                gDevice->set_bo_origin([(SnapMTLObject*)b _snapRootBo],
                                       snapmetal::runtime::BoOrigin::HeapRes);
            }
            if (snap_is_cls((id)b, gClsSnapBuffer) && ((SnapMTLBuffer*)b)->_buf) {
                [self snapRegisterChildBo:((SnapMTLBuffer*)b)->_buf->bo];
            }
        }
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
    if (offset > _size || length > _size - offset) return nil;
    id<MTLBuffer> b = [self _allocBufferWithLength:length options:options offset:offset];
    if (b) [self _recordPlacementHighWaterEnd:(offset + length)];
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
        if (gDevice) {
            gDevice->set_bo_origin([(SnapMTLObject*)t _snapRootBo], snapmetal::runtime::BoOrigin::HeapRes);
        }
        if (snap_is_cls((id)t, gClsSnapTexture) && ((SnapMTLTexture*)t)->_tex) {
            [self snapRegisterChildBo:((SnapMTLTexture*)t)->_tex->bo];
        }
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
        if (auto bo = snap_accel_struct_bo((id)as)) {
            [self snapRegisterChildBo:bo];
        }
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
        if (auto bo = snap_accel_struct_bo((id)as)) {
            [self snapRegisterChildBo:bo];
        }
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
- (BOOL)readsDepth {
    return (_ds && _ds->depth_compare != snapmetal::a750::CompareFunc::Always) ? YES : NO;
}
- (BOOL)writesDepth {
    return (_ds && _ds->depth_write) ? YES : NO;
}
- (BOOL)readsStencil {
    return (_ds && _ds->stencil_enable) ? YES : NO;
}
- (BOOL)writesStencil {
    return (_ds && _ds->stencil_enable &&
            (_ds->front_stencil.write_mask != 0u || _ds->back_stencil.write_mask != 0u))
               ? YES
               : NO;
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
- (IOSurfaceRef)_aneIOSurface { return nullptr; }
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
static std::shared_ptr<snapmetal::runtime::GpuBo> snap_accel_struct_bo(id obj) {
    if (snap_is_cls(obj, gClsSnapAccelerationStructure) &&
        ((SnapMTLAccelerationStructure*)obj)->_as) {
        return ((SnapMTLAccelerationStructure*)obj)->_as->bo;
    }
    return nullptr;
}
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

@interface SnapMTLVertexAttribute : MTLVertexAttribute {
@public
    NSString* _vaName;
    NSUInteger _vaIndex;
    MTLDataType _vaType;
    BOOL _vaActive;
    BOOL _vaPatchData;
    BOOL _vaPatchControlPointData;
}
@end

@implementation SnapMTLVertexAttribute
- (NSString*)name { return _vaName ?: @""; }
- (NSUInteger)attributeIndex { return _vaIndex; }
- (MTLDataType)attributeType { return _vaType; }
- (BOOL)isActive { return _vaActive; }
- (BOOL)isPatchData { return _vaPatchData; }
- (BOOL)isPatchControlPointData { return _vaPatchControlPointData; }
@end

@interface SnapMTLAttribute : MTLAttribute {
@public
    NSString* _atName;
    NSUInteger _atIndex;
    MTLDataType _atType;
    BOOL _atActive;
    BOOL _atPatchData;
    BOOL _atPatchControlPointData;
}
@end

@implementation SnapMTLAttribute
- (NSString*)name { return _atName ?: @""; }
- (NSUInteger)attributeIndex { return _atIndex; }
- (MTLDataType)attributeType { return _atType; }
- (BOOL)isActive { return _atActive; }
- (BOOL)isPatchData { return _atPatchData; }
- (BOOL)isPatchControlPointData { return _atPatchControlPointData; }
@end

@interface SnapMTLFunction : SnapMTLObject <MTLFunction> {
@public
    NSArray<MTLVertexAttribute*>* _vertexAttrs;
    NSArray<MTLAttribute*>* _stageInAttrs;
    BOOL _stageInputsLoaded;
    std::shared_ptr<snapmetal::runtime::SnapFunction> _fn;
    MTLFunctionType _ftype;
    MTLPatchType _patchType;
    NSInteger _patchControlPointCount;
    MTLFunctionOptions _fnOptions;
    NSDictionary<NSString*, MTLFunctionConstant*>* _fcDict;
    NSArray<MTLFunctionConstant*>* _functionConstantsOverride;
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
// Reflects the function's `[[stage_in]]` inputs from its AIR entry metadata. Metal returns nil for
// both properties when a function has no stage-in inputs (fragment, visible, stitched functions).
- (void)loadStageInputs {
    @synchronized(self) {
        if (_stageInputsLoaded) return;
        _stageInputsLoaded = YES;
        if (!_fn) return;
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
        if (!bc_data || bc_size < 4u) return;
        std::vector<snapmetal::compiler::StageInputInfo> ins;
        if (!snapmetal::compiler::BitcodeAirReader::inspect_stage_inputs(bc_data, bc_size, _fn->name, &ins) ||
            ins.empty()) {
            return;
        }
        NSMutableArray<MTLAttribute*>* attrs = [NSMutableArray arrayWithCapacity:ins.size()];
        NSMutableArray<MTLVertexAttribute*>* vattrs = [NSMutableArray arrayWithCapacity:ins.size()];
        for (const auto& info : ins) {
            NSString* nm = [NSString stringWithUTF8String:info.name.c_str()] ?: @"";
            SnapMTLAttribute* a = [SnapMTLAttribute new];
            a->_atName = nm;
            a->_atIndex = info.attribute_index;
            a->_atType = static_cast<MTLDataType>(info.mtl_data_type);
            a->_atActive = info.active ? YES : NO;
            a->_atPatchData = info.patch_data ? YES : NO;
            a->_atPatchControlPointData = info.patch_control_point_data ? YES : NO;
            [attrs addObject:a];
            SnapMTLVertexAttribute* v = [SnapMTLVertexAttribute new];
            v->_vaName = nm;
            v->_vaIndex = info.attribute_index;
            v->_vaType = static_cast<MTLDataType>(info.mtl_data_type);
            v->_vaActive = info.active ? YES : NO;
            v->_vaPatchData = info.patch_data ? YES : NO;
            v->_vaPatchControlPointData = info.patch_control_point_data ? YES : NO;
            [vattrs addObject:v];
        }
        _stageInAttrs = [attrs copy];
        // vertexAttributes is defined for vertex functions only; kernels with stage-in expose
        // stageInputAttributes alone.
        if (_ftype == MTLFunctionTypeVertex) _vertexAttrs = [vattrs copy];
    }
}
- (NSArray<MTLVertexAttribute*>*)vertexAttributes {
    [self loadStageInputs];
    return _vertexAttrs;
}
- (NSArray<MTLAttribute*>*)stageInputAttributes {
    [self loadStageInputs];
    return _stageInAttrs;
}
- (NSDictionary<NSString*, MTLFunctionConstant*>*)functionConstantsDictionary {
    @synchronized(self) {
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
}
- (NSArray<MTLFunctionConstant*>*)functionConstants {
    if (_functionConstantsOverride) return _functionConstantsOverride;
    return [self functionConstantsDictionary].allValues;
}
- (void)setFunctionConstants:(NSArray<MTLFunctionConstant*>*)constants {
    _functionConstantsOverride = [constants copy];
}
- (NSData*)bitcodeData {
    if (!_fn) return nil;
    const uint8_t* ptr = _fn->bitcode_data();
    const size_t sz = _fn->bitcode_size();
    if (!ptr || sz == 0u) return nil;
    return [NSData dataWithBytes:ptr length:sz];
}
- (const uint8_t*)bitCodeHash {
    if (!_fn) return nullptr;
    if (!_fn->cached_bitcode_hash.sha256_valid.load(std::memory_order_acquire)) {
        uint8_t digest[CC_SHA256_DIGEST_LENGTH]{};
        bool got_entry_hash = false;
        if (_fn->library) {
            const auto* e = _fn->library->archive.find(_fn->name);
            if (!e && _fn->library->archive.entries.size() == 1u) {
                e = &_fn->library->archive.entries[0];
            }
            if (e) {
                uint8_t acc = 0u;
                for (uint8_t b : e->hash) acc |= b;
                if (acc != 0u) {
                    std::memcpy(digest, e->hash.data(), sizeof(digest));
                    got_entry_hash = true;
                }
            }
        }
        if (!got_entry_hash) {
            const uint8_t* ptr = _fn->bitcode_data();
            const size_t sz = _fn->bitcode_size();
            if (ptr && sz > 0u) {
                CC_SHA256(ptr, static_cast<CC_LONG>(sz), digest);
            }
        }
        while (_fn->cached_bitcode_hash.sha256_lock.test_and_set(std::memory_order_acquire)) {}
        if (!_fn->cached_bitcode_hash.sha256_valid.load(std::memory_order_relaxed)) {
            std::memcpy(_fn->cached_bitcode_hash.sha256, digest, sizeof(digest));
            _fn->cached_bitcode_hash.sha256_valid.store(true, std::memory_order_release);
        }
        _fn->cached_bitcode_hash.sha256_lock.clear(std::memory_order_release);
    }
    return _fn->cached_bitcode_hash.sha256;
}
- (id)reflectionWithOptions:(NSUInteger)options {
    (void)options;
    if (!_fn) return nil;
    return @{};
}
// MTLFunctionSPI reflection & metadata accessors (required by CoreImage / PhotosPosterProvider).
- (id)returnType { return nil; }
- (NSArray*)arguments { return @[]; }
- (NSString*)filePath { return nil; }
- (NSInteger)lineNumber { return 0; }
- (NSString*)unpackedFilePath { return nil; }
- (NSArray*)relocations { return nil; }
- (void)setRelocations:(NSArray*)relocations { (void)relocations; }
- (id)precompiledOutput { return nil; }
- (NSUInteger)renderTargetArrayIndexType { return 0u; }
- (NSUInteger)bitCodeOffset { return 0u; }
- (NSUInteger)bitcodeType { return 0u; }
- (id)reflectionWithOptions:(NSUInteger)options binaryArchives:(NSArray*)archives {
    (void)archives;
    return [self reflectionWithOptions:options];
}
- (id)reflectionWithOptions:(NSUInteger)options pipelineLibrary:(id)pipelineLibrary {
    (void)pipelineLibrary;
    return [self reflectionWithOptions:options];
}
- (void)reflectionWithOptions:(NSUInteger)options completionHandler:(void (^)(id))handler {
    id r = [self reflectionWithOptions:options];
    if (handler) handler(r);
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex {
    if (gDevice && _fn) {
        const uint8_t* bc_data = _fn->bitcode_data();
        const size_t bc_size = _fn->bitcode_size();
        if (bc_data && bc_size >= 4u) {
            std::vector<snapmetal::compiler::ArgBufferFieldInfo> air_fields;
            uint64_t ssz = 0u, sal = 8u;
            if (snapmetal::compiler::BitcodeAirReader::inspect_argument_buffer_fields(
                    bc_data, bc_size, _fn->name, static_cast<uint32_t>(bufferIndex),
                    &air_fields, &ssz, &sal) &&
                !air_fields.empty()) {
                std::vector<snapmetal::apple8::ArgumentFieldDesc> descs;
                descs.reserve(air_fields.size());
                for (const auto& af : air_fields) {
                    snapmetal::apple8::ArgumentFieldDesc fd{};
                    fd.index = af.index;
                    fd.data_type = static_cast<snapmetal::apple8::MetalDataType>(af.mtl_data_type);
                    fd.array_length = af.array_length;
                    fd.constant_block_alignment = af.alignment;
                    fd.explicit_byte_offset = af.byte_offset;
                    fd.explicit_element_size = af.element_size;
                    fd.explicit_element_stride = af.element_stride;
                    descs.push_back(fd);
                }
                if (auto enc = gDevice->new_argument_encoder(descs)) {
                    SnapMTLArgumentEncoder* out = [SnapMTLArgumentEncoder new];
                    out->_enc = std::move(enc);
                    return (id<MTLArgumentEncoder>)out;
                }
            }
        }
    }
    return (id<MTLArgumentEncoder>)[SnapMTLArgumentEncoder newGenericEncoder];
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)bufferIndex
                                                 reflection:(MTLAutoreleasedArgument*)reflection {
    id<MTLArgumentEncoder> enc = [self newArgumentEncoderWithBufferIndex:bufferIndex];
    if (reflection) {
        SnapMTLArgument* a = [SnapMTLArgument new];
        a->_argName = [NSString stringWithFormat:@"argument_buffer_%lu",
                                                 static_cast<unsigned long>(bufferIndex)];
        a->_argType = MTLArgumentTypeBuffer;
        a->_bindingAccess = MTLBindingAccessReadOnly;
        a->_argIndex = bufferIndex;
        a->_isActive = YES;
        a->_bufAlign = enc ? enc.alignment : 8u;
        a->_bufSize = enc ? enc.encodedLength : (64u * 8u);
        a->_bufDataType = MTLDataTypeStruct;
        *reflection = a;
    }
    return enc;
}
@end

@interface SnapMTLFunctionReflection : MTLFunctionReflection {
@public
    NSArray<id<MTLBinding>>* _bindings;
    NSString* _userAnnotation;
}
@end

@implementation SnapMTLFunctionReflection
- (NSArray<id<MTLBinding>>*)bindings { return _bindings ?: @[]; }
- (NSString*)userAnnotation { return _userAnnotation; }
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
    if (!functionName) return nil;
    if (_stitchedFunctions && _stitchedFunctions[functionName]) {
        SnapMTLFunctionReflection* r = [SnapMTLFunctionReflection new];
        r->_bindings = @[];
        r->_userAnnotation = nil;
        return r;
    }
    if (!_lib) return nil;
    const char* cname = functionName.UTF8String;
    if (!cname) return nil;
    const snapmetal::compiler::MetallibEntry* found = _lib->archive.find(cname);
    if (!found) return nil;
    SnapMTLFunctionReflection* r = [SnapMTLFunctionReflection new];
    r->_bindings = @[];
    r->_userAnnotation = nil;
    return r;
}
- (NSData*)bitcodeData {
    if (!_lib || !_lib->archive.backing_blob || _lib->archive.backing_blob->empty()) return nil;
    return [NSData dataWithBytes:_lib->archive.backing_blob->data()
                          length:_lib->archive.backing_blob->size()];
}
- (nullable id<MTLFunction>)newExternFunctionWithName:(NSString*)name {
    return [self _snapNewFunctionWithName:name constantValues:nil error:nil];
}
- (nullable id<MTLFunction>)newFunctionWithName:(NSString*)name
                                 constantValues:(MTLFunctionConstantValues*)values
                                pipelineLibrary:(id)pipelineLibrary
                                          error:(NSError**)error {
    (void)pipelineLibrary;
    return [self _snapNewFunctionWithName:name constantValues:values error:error];
}
- (void)newFunctionWithName:(NSString*)name
             constantValues:(MTLFunctionConstantValues*)values
            pipelineLibrary:(id)pipelineLibrary
          completionHandler:(void (^)(id<MTLFunction>, NSError*))handler {
    (void)pipelineLibrary;
    [self newFunctionWithName:name constantValues:values completionHandler:handler];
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
    if (_stitchedFunctions) {
        for (NSString* key in _stitchedFunctions) {
            SnapMTLFunction* sf = _stitchedFunctions[key];
            if (sf && sf->_ftype == MTLFunctionTypeVisible && ![arr containsObject:key]) {
                [arr addObject:key];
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
        if (gDevice) {
            const char* miss = name.UTF8String ? name.UTF8String : "stitched";
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::FuncMissing, 0, miss);
            gDevice->note_maps_stutter(9u, 0u, 0u, 0u, 0u, 0u, 0u, miss);
        }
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
            // Which library was asked: its origin, size and first few entries.
            std::string what = std::string(cname ? cname : "unknown") + " lib=" + _lib->origin +
                               " n=" + std::to_string(_lib->archive.entries.size()) + " has=";
            for (size_t i = 0u; i < _lib->archive.entries.size() && i < 4u; ++i) {
                what += (i ? "," : "") + _lib->archive.entries[i].name.substr(0u, 40u);
            }
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::FuncMissing, 0, what);
            gDevice->note_maps_stutter(9u, 0u, 0u, 0u, 0u, 0u, 0u, cname ? cname : "unknown");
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
        fn->bitcode_ref = snapmetal::compiler::ByteBlob::view_of(found->bitcode, _lib);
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
- (NSUInteger)imageBlockSampleLength { return [self imageblockSampleLength]; }
- (NSUInteger)maxTileStorageLength { return 32768u; }
- (NSUInteger)imageBlockMemoryLengthForDimensions:(MTLSize)dims {
    return [self imageblockMemoryLengthForDimensions:dims];
}
- (NSUInteger)staticThreadgroupMemoryLength { return 0u; }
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
static void snap_append_mtl4_binary_functions(
    NSArray<id<MTL4BinaryFunction>>* arr,
    std::vector<std::pair<std::string, std::shared_ptr<snapmetal::runtime::SnapFunction>>>& dst);

- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithBinaryFunctions:
                                           (MTL4RenderPipelineBinaryFunctionsDescriptor*)binaryFunctionsDescriptor
                                                                           error:(NSError**)error {
    if (!gDevice) {
        if (error) *error = make_mtl_error(@"device unavailable");
        return nil;
    }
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
        if (binaryFunctionsDescriptor) {
            snap_append_mtl4_binary_functions(binaryFunctionsDescriptor.objectAdditionalBinaryFunctions,
                                              md.linked_object_functions);
            snap_append_mtl4_binary_functions(binaryFunctionsDescriptor.vertexAdditionalBinaryFunctions,
                                              md.linked_object_functions);
            snap_append_mtl4_binary_functions(binaryFunctionsDescriptor.meshAdditionalBinaryFunctions,
                                              md.linked_mesh_functions);
            snap_append_mtl4_binary_functions(binaryFunctionsDescriptor.vertexAdditionalBinaryFunctions,
                                              md.linked_mesh_functions);
            snap_append_mtl4_binary_functions(binaryFunctionsDescriptor.fragmentAdditionalBinaryFunctions,
                                              md.linked_fragment_functions);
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
    if (binaryFunctionsDescriptor) {
        snap_append_mtl4_binary_functions(binaryFunctionsDescriptor.vertexAdditionalBinaryFunctions,
                                          pd.linked_vertex_functions);
        snap_append_mtl4_binary_functions(binaryFunctionsDescriptor.fragmentAdditionalBinaryFunctions,
                                          pd.linked_fragment_functions);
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
    std::string hkey = h->_fnName.UTF8String ? h->_fnName.UTF8String : "";
    if ([(id)function isKindOfClass:[SnapMTLFunction class]] && ((SnapMTLFunction*)function)->_fn) {
        const auto& sf = ((SnapMTLFunction*)function)->_fn;
        if (!sf->specialized_name.empty()) hkey = sf->specialized_name;
        else if (!sf->name.empty()) hkey = sf->name;
    }
    h->_handleId = snap_function_handle_id(hkey);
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
- (id)getShaderCacheKeys { return nil; }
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
- (NSUInteger)imageBlockSampleLength { return [self imageblockSampleLength]; }
- (NSUInteger)maxTileStorageLength { return 32768u; }
- (NSUInteger)imageBlockMemoryLengthForDimensions:(MTLSize)dims {
    return [self imageblockMemoryLengthForDimensions:dims];
}
- (NSUInteger)staticThreadgroupMemoryLength { return 0u; }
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
    if (!gDevice || !_hasOrigDesc) {
        SnapMTLTilePipeline* clone = [SnapMTLTilePipeline new];
        clone->_pipe = _pipe;
        clone->_shaderValidation = _shaderValidation;
        if (error) *error = nil;
        return (id<MTLRenderPipelineState>)clone;
    }
    snapmetal::runtime::SnapTilePipelineDesc td = _origDesc;
    if (binaryFunctionsDescriptor && binaryFunctionsDescriptor.tileAdditionalBinaryFunctions) {
        snap_append_mtl4_binary_functions(binaryFunctionsDescriptor.tileAdditionalBinaryFunctions,
                                          td.linked_functions);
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
    std::string hkey = h->_fnName.UTF8String ? h->_fnName.UTF8String : "";
    if ([(id)function isKindOfClass:[SnapMTLFunction class]] && ((SnapMTLFunction*)function)->_fn) {
        const auto& sf = ((SnapMTLFunction*)function)->_fn;
        if (!sf->specialized_name.empty()) hkey = sf->specialized_name;
        else if (!sf->name.empty()) hkey = sf->name;
    }
    h->_handleId = snap_function_handle_id(hkey);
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
    if (!gDevice || !_origFn) {
        SnapMTLComputePipeline* clone = [SnapMTLComputePipeline new];
        clone->_pipe = _pipe;
        clone->_shaderValidation = _shaderValidation;
        if (error) *error = nil;
        return (id<MTLComputePipelineState>)clone;
    }
    auto linked = _origLinked;
    snap_append_mtl4_binary_functions(additionalBinaryFunctions, linked);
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
- (NSUInteger)imageBlockMemoryLengthForDimensions:(MTLSize)dims {
    return [self imageblockMemoryLengthForDimensions:dims];
}
- (MTLShaderValidation)shaderValidation { return _shaderValidation; }
- (id<MTLFunctionHandle>)functionHandleWithFunction:(id<MTLFunction>)function {
    if (!function) return nil;
    SnapMTLFunctionHandle* h = [SnapMTLFunctionHandle new];
    h->_ftype = function.functionType;
    h->_fnName = [function.name copy] ?: @"";
    std::string hkey = h->_fnName.UTF8String ? h->_fnName.UTF8String : "";
    if ([(id)function isKindOfClass:[SnapMTLFunction class]] && ((SnapMTLFunction*)function)->_fn) {
        const auto& sf = ((SnapMTLFunction*)function)->_fn;
        if (!sf->specialized_name.empty()) hkey = sf->specialized_name;
        else if (!sf->name.empty()) hkey = sf->name;
    }
    h->_handleId = snap_function_handle_id(hkey);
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
            @autoreleasepool {
                for (auto& w : ready) {
                    SnapMTLSharedEvent* evObj = w.strong_event;
                    MTLSharedEventNotificationBlock blk = w.block;
                    dispatch_queue_t q = w.queue;
                    dispatch_async(q, ^{
                        @autoreleasepool {
                            blk((id<MTLSharedEvent>)evObj, cur_val);
                        }
                    });
                }
                ready.clear();
            }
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
                @autoreleasepool {
                    SnapIOSurfaceSharedEventSPI* s = (SnapIOSurfaceSharedEventSPI*)ise;
                    if (s.signaledValue < v) s.signaledValue = v;
                }
            };
            _ev->external_value = [ise]() -> uint64_t {
                @autoreleasepool {
                    return [(SnapIOSurfaceSharedEventSPI*)ise signaledValue];
                }
            };
            _ev->external_wait = [ise](uint64_t v, uint64_t ms) -> bool {
                @autoreleasepool {
                    return [(SnapIOSurfaceSharedEventSPI*)ise waitUntilSignaledValue:v timeoutMS:ms] ? true : false;
                }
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
    cmd.index_buf_pin = (ib && ib->bo) ? std::static_pointer_cast<void>(ib->bo) : nullptr;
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
- (void)setBarrier {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    cmd.barrier = true;
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)clearBarrier {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    cmd.barrier = false;
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)depthStencilState {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    cmd.has_depth_stencil = true;
    if (snap_is_cls((id)depthStencilState, gClsSnapDepthStencil)) {
        auto ds = ((SnapMTLDepthStencil*)depthStencilState)->_ds;
        cmd.depth_stencil_pin = ds ? std::static_pointer_cast<void>(ds) : nullptr;
    } else {
        cmd.depth_stencil_pin.reset();
    }
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)setDepthBias:(float)depthBias slopeScale:(float)slopeScale clamp:(float)clamp {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    cmd.has_depth_bias = true;
    cmd.depth_bias = depthBias;
    cmd.depth_slope_scale = slopeScale;
    cmd.depth_bias_clamp = clamp;
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)setDepthClipMode:(MTLDepthClipMode)depthClipMode {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    cmd.has_depth_clip_mode = true;
    cmd.depth_clip_clamp = (depthClipMode == MTLDepthClipModeClamp);
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)setCullMode:(MTLCullMode)cullMode {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    cmd.has_cull_mode = true;
    cmd.cull_mode = static_cast<uint32_t>(cullMode);
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)setFrontFacingWinding:(MTLWinding)frontFacingWinding {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    cmd.has_front_facing = true;
    cmd.front_facing_cw = (frontFacingWinding == MTLWindingClockwise);
    (void)_icb->_icb->set_render_command(_index, cmd);
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)fillMode {
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectRenderCmd cmd{};
    (void)_icb->_icb->get_render_command(_index, &cmd);
    cmd.has_fill_mode = true;
    cmd.fill_mode = (fillMode == MTLTriangleFillModeLines) ? 1u : 0u;
    (void)_icb->_icb->set_render_command(_index, cmd);
}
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
    if (!_icb || !_icb->_icb) return;
    snapmetal::apple8::IndirectComputeCmd cmd{};
    (void)_icb->_icb->get_compute_command(_index, &cmd);
    cmd.has_imageblock = true;
    cmd.imageblock_width = static_cast<uint32_t>(width);
    cmd.imageblock_height = static_cast<uint32_t>(height);
    (void)_icb->_icb->set_compute_command(_index, cmd);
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
    if (header) *header = (_icb && _icb->bo) ? _icb->bo->cpu() : nullptr;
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
    if ([lf respondsToSelector:@selector(binaryFunctions)] && lf.binaryFunctions) {
        for (id f in lf.binaryFunctions) add_fn("", f);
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
    {
        static BOOL sHasPipeOpenGLModeEnabled = NO;
        static dispatch_once_t sPipeGlOnce;
        dispatch_once(&sPipeGlOnce, ^{
            sHasPipeOpenGLModeEnabled =
                [[d class] instancesRespondToSelector:@selector(isOpenGLModeEnabled)] ||
                [[d class] instancesRespondToSelector:@selector(openGLModeEnabled)];
        });
        if (sHasPipeOpenGLModeEnabled) {
            SEL sel = [d respondsToSelector:@selector(isOpenGLModeEnabled)]
                          ? @selector(isOpenGLModeEnabled)
                          : @selector(openGLModeEnabled);
            pd.opengl_mode = ((BOOL(*)(id, SEL))objc_msgSend)(d, sel) != NO;
        }
    }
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
                    g.vertex_gpu_va = sb->gpu_address() ? (sb->gpu_address() + td.vertexBufferOffset) : 0ull;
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
                    g.index_gpu_va = ib->gpu_address() ? (ib->gpu_address() + td.indexBufferOffset) : 0ull;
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
                    g.transform_gpu_va = mb->gpu_address()
                                             ? (mb->gpu_address() + td.transformationMatrixBufferOffset)
                                             : 0ull;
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
                    g.vertex_gpu_va =
                        sb->gpu_address() ? (sb->gpu_address() + bd.boundingBoxBufferOffset) : 0ull;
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
- (void)resetUsingDescriptor:(MTLRasterizationRateMapDescriptor*)descriptor {
    if (!descriptor || !gDevice) return;
    snapmetal::apple8::RasterizationRateMapEngine::MapDesc md{};
    const MTLSize ss = descriptor.screenSize;
    md.screen_size = {static_cast<uint32_t>(ss.width), static_cast<uint32_t>(ss.height), 1u};
    if (descriptor.label && descriptor.label.UTF8String) md.label = descriptor.label.UTF8String;
    const NSUInteger lcnt = descriptor.layerCount;
    md.layers.resize(static_cast<size_t>(lcnt));
    for (NSUInteger li = 0; li < lcnt; ++li) {
        MTLRasterizationRateLayerDescriptor* ld = [descriptor layerAtIndex:li];
        if (!ld) return;
        const MTLSize sc = ld.sampleCount;
        md.layers[li].horizontal.resize(static_cast<size_t>(sc.width), 1.0f);
        md.layers[li].vertical.resize(static_cast<size_t>(sc.height), 1.0f);
        if (const float* hp = ld.horizontalSampleStorage) {
            for (NSUInteger i = 0; i < sc.width; ++i) md.layers[li].horizontal[i] = hp[i];
        } else if (ld.horizontal) {
            for (NSUInteger i = 0; i < sc.width; ++i) md.layers[li].horizontal[i] = ld.horizontal[i].floatValue;
        }
        if (const float* vp = ld.verticalSampleStorage) {
            for (NSUInteger i = 0; i < sc.height; ++i) md.layers[li].vertical[i] = vp[i];
        } else if (ld.vertical) {
            for (NSUInteger i = 0; i < sc.height; ++i) md.layers[li].vertical[i] = ld.vertical[i].floatValue;
        }
    }
    if (auto nr = gDevice->new_rasterization_rate_map(md)) {
        _rrm = std::move(nr);
    }
}
@end

// ---- Residency Set & Log State ----

@interface SnapMTLResidencySet : NSObject <MTLResidencySet> {
@public
    NSString* _label;
    uint64_t _traceId;
    std::shared_ptr<snapmetal::runtime::SnapResidencySet> _rs;
    NSMutableSet<id<MTLAllocation>>* _allocations;
    NSMutableArray<SnapMTLHeap*>* _heaps;
    NSArray<SnapMTLHeap*>* _committedHeaps;
    std::unordered_map<uint64_t, uint32_t> _boRefCounts;
    std::mutex _allocMu;
}
- (void)snapTrackCommittedInto:(const std::shared_ptr<snapmetal::runtime::SnapCommandBuffer>&)cb;
@end
@implementation SnapMTLResidencySet
- (instancetype)init {
    self = [super init];
    if (self) {
        _traceId = gNextTraceId.fetch_add(1u);
        _allocations = [NSMutableSet set];
        _heaps = [NSMutableArray array];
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
    bool is_as = false;
    bool is_heap = false;
    if (snap_is_cls((id)allocation, gClsSnapBuffer) && ((SnapMTLBuffer*)allocation)->_buf &&
        ((SnapMTLBuffer*)allocation)->_buf->bo) {
        aid = ((SnapMTLBuffer*)allocation)->_buf->bo->handle;
        is_buf = true;
    } else if (snap_is_cls((id)allocation, gClsSnapTexture) && ((SnapMTLTexture*)allocation)->_tex &&
               ((SnapMTLTexture*)allocation)->_tex->bo) {
        aid = ((SnapMTLTexture*)allocation)->_tex->bo->handle;
        is_tex = true;
    } else if (snap_is_cls((id)allocation, gClsSnapAccelerationStructure) &&
               ((SnapMTLAccelerationStructure*)allocation)->_as &&
               ((SnapMTLAccelerationStructure*)allocation)->_as->bo) {
        aid = ((SnapMTLAccelerationStructure*)allocation)->_as->bo->handle;
        is_as = true;
    } else if (snap_is_cls((id)allocation, gClsSnapHeap)) {
        is_heap = true;
    }
    bool first_ref = false;
    {
        std::lock_guard<std::mutex> lock(_allocMu);
        if ([_allocations containsObject:allocation]) return;
        [_allocations addObject:allocation];
        if (is_heap && ![_heaps containsObject:(SnapMTLHeap*)allocation]) {
            [_heaps addObject:(SnapMTLHeap*)allocation];
        }
        const uint32_t ref_cnt = ++_boRefCounts[aid];
        first_ref = (ref_cnt == 1u);
    }
    if (first_ref) {
        if (is_buf) {
            _rs->add_buffer(((SnapMTLBuffer*)allocation)->_buf);
        } else if (is_tex) {
            _rs->add_texture(((SnapMTLTexture*)allocation)->_tex);
        } else if (is_as) {
            auto sas = ((SnapMTLAccelerationStructure*)allocation)->_as;
            _rs->add_bo(aid, sas->bo, sz);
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
    bool is_heap = false;
    if (snap_is_cls((id)allocation, gClsSnapBuffer) && ((SnapMTLBuffer*)allocation)->_buf &&
        ((SnapMTLBuffer*)allocation)->_buf->bo) {
        aid = ((SnapMTLBuffer*)allocation)->_buf->bo->handle;
    } else if (snap_is_cls((id)allocation, gClsSnapTexture) && ((SnapMTLTexture*)allocation)->_tex &&
               ((SnapMTLTexture*)allocation)->_tex->bo) {
        aid = ((SnapMTLTexture*)allocation)->_tex->bo->handle;
    } else if (snap_is_cls((id)allocation, gClsSnapAccelerationStructure) &&
               ((SnapMTLAccelerationStructure*)allocation)->_as &&
               ((SnapMTLAccelerationStructure*)allocation)->_as->bo) {
        aid = ((SnapMTLAccelerationStructure*)allocation)->_as->bo->handle;
    } else if (snap_is_cls((id)allocation, gClsSnapHeap)) {
        is_heap = true;
    }
    bool last_ref = false;
    {
        std::lock_guard<std::mutex> lock(_allocMu);
        if (![_allocations containsObject:allocation]) return;
        [_allocations removeObject:allocation];
        if (is_heap) {
            [_heaps removeObject:(SnapMTLHeap*)allocation];
        }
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
        [_heaps removeAllObjects];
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
- (void)commit {
    {
        std::lock_guard<std::mutex> lock(_allocMu);
        _committedHeaps = [_heaps copy];
    }
    if (_rs) _rs->commit();
}
- (void)snapTrackCommittedInto:(const std::shared_ptr<snapmetal::runtime::SnapCommandBuffer>&)cb {
    if (!cb) return;
    if (_rs) cb->use_residency_set(_rs);
    NSArray<SnapMTLHeap*>* heaps = nil;
    {
        std::lock_guard<std::mutex> lock(_allocMu);
        heaps = _committedHeaps;
    }
    for (SnapMTLHeap* h in heaps) {
        [h snapTrackAllBosInto:cb];
    }
}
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
    BOOL _enqueued;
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
        uint32_t ext_bw = 1u, ext_bh = 1u, ext_bpb = 0u;
        size_t eff_row_bytes = static_cast<size_t>(sourceBytesPerRow);
        if (snapmetal::runtime::sw_decoded_external_layout(
                st->_tex->desc.pixel_format, &ext_bw, &ext_bh, &ext_bpb)) {
            const bool is_pvrtc = snapmetal::runtime::is_pvrtc_mtl_format(st->_tex->desc.pixel_format);
            const size_t bx = (static_cast<size_t>(size.width) + ext_bw - 1u) / ext_bw;
            const size_t by = (static_cast<size_t>(size.height) + ext_bh - 1u) / ext_bh;
            height_rows = is_pvrtc ? std::max<size_t>(2u, by) : std::max<size_t>(1u, by);
            if (eff_row_bytes == 0u) {
                eff_row_bytes = (is_pvrtc ? std::max<size_t>(2u, bx) : std::max<size_t>(1u, bx)) * ext_bpb;
            }
        } else if (snapmetal::runtime::SnapDevice::is_compressed_format(st->_tex->snap_format)) {
            uint32_t bw = 4u, bh = 4u;
            snapmetal::runtime::SnapDevice::compressed_block_dims(st->_tex->snap_format, &bw, &bh);
            height_rows = (static_cast<size_t>(size.height) + bh - 1u) / bh;
            if (height_rows == 0u) height_rows = 1u;
        }
        size_t img_bytes = static_cast<size_t>(sourceBytesPerImage);
        if (img_bytes == 0u) {
            if (eff_row_bytes > 0u && height_rows > SIZE_MAX / eff_row_bytes) {
                return false;
            }
            img_bytes = eff_row_bytes * height_rows;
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
- (void)enqueue {
    std::lock_guard<std::mutex> lock(_ioMu);
    _enqueued = YES;
}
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
                             id<MTLResource> r,
                             MTLResourceUsage usage = 0u,
                             bool is_compute = false) {
    if (!cb || !r) return;
    const bool is_write = (usage & MTLResourceUsageWrite) != 0u;
    const bool is_read = (usage == 0u) || ((usage & MTLResourceUsageRead) != 0u);
    if (snap_is_cls((id)r, gClsSnapBuffer)) {
        auto buf = ((SnapMTLBuffer*)r)->_buf;
        cb->track_buffer(buf);
        if (buf && buf->bo) cb->note_use_resource_bo(buf->bo, is_read, is_write, is_compute);
    } else if (snap_is_cls((id)r, gClsSnapTexture)) {
        auto tex = ((SnapMTLTexture*)r)->_tex;
        cb->track_texture(tex);
        if (tex && tex->bo) cb->note_use_resource_bo(tex->bo, is_read, is_write, is_compute);
    } else if (snap_is_cls((id)r, gClsSnapAccelerationStructure)) {
        auto as = ((SnapMTLAccelerationStructure*)r)->_as;
        if (as && as->bo) {
            cb->track_buffer(snap_make_bo_buffer_view(as->bo, as->size));
            cb->note_use_resource_bo(as->bo, is_read, is_write, is_compute);
        }
    } else if (snap_is_cls((id)r, gClsSnapIndirectCommandBuffer)) {
        auto icb = ((SnapMTLIndirectCommandBuffer*)r)->_icb;
        if (icb && icb->bo) {
            cb->track_buffer(snap_make_bo_buffer_view(icb->bo));
            cb->note_use_resource_bo(icb->bo, is_read, is_write, is_compute);
        }
    } else if (snap_is_cls((id)r, gClsSnapVisibleFunctionTable)) {
        auto vft = ((SnapMTLVisibleFunctionTable*)r)->_vft;
        if (vft && vft->table_bo) {
            cb->track_buffer(snap_make_bo_buffer_view(vft->table_bo));
            cb->note_use_resource_bo(vft->table_bo, is_read, is_write, is_compute);
        }
    } else if (snap_is_cls((id)r, gClsSnapIntersectionFunctionTable)) {
        auto ift = ((SnapMTLIntersectionFunctionTable*)r)->_ift;
        if (ift && ift->table_bo) {
            cb->track_buffer(snap_make_bo_buffer_view(ift->table_bo));
            cb->note_use_resource_bo(ift->table_bo, is_read, is_write, is_compute);
        }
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
    if (tex->is_tile3() && level == 0u && z_plane == 0u && tex->ubwc_layout.valid) {
        // Preserve UBWC 4.0 / uncompressed TILE6_3 macro-tile layout for compatible 2D mip-0 slice-0 views.
        view->ubwc = tex->ubwc;
        view->tile3_macro = tex->tile3_macro;
        view->ubwc_layout = tex->ubwc_layout;
        view->bytes_per_row = tex->ubwc_layout.data_pitch_bytes;
        view->base_offset = tex->base_offset;
    } else {
        view->ubwc = false;
        view->tile3_macro = false;
        view->bytes_per_row = tex->mip_pitch(level);
        view->base_offset = static_cast<uint32_t>(new_base);
        view->init_mip_layout(view->bytes_per_row);
    }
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

@interface SnapMTLLogContainer : NSObject <MTLLogContainer> {
@public
    NSArray<id<MTLFunctionLog>>* _entries;
}
+ (instancetype)emptyContainer;
@end

@implementation SnapMTLLogContainer
+ (instancetype)emptyContainer {
    static SnapMTLLogContainer* sEmpty = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        sEmpty = [SnapMTLLogContainer new];
        sEmpty->_entries = @[];
    });
    return sEmpty;
}
- (NSUInteger)count { return _entries ? _entries.count : 0u; }
- (NSUInteger)countByEnumeratingWithState:(NSFastEnumerationState*)state
                                  objects:(id __unsafe_unretained _Nullable [_Nonnull])buffer
                                    count:(NSUInteger)len {
    NSArray<id<MTLFunctionLog>>* arr = _entries ?: @[];
    return [arr countByEnumeratingWithState:state objects:buffer count:len];
}
@end

@interface SnapMTLCommandQueue : SnapMTLObject <MTLCommandQueue> {
@public
    std::shared_ptr<snapmetal::runtime::SnapCommandQueue> _q;
    std::mutex _queueMu;
    NSMutableArray<SnapMTLResidencySet*>* _residencySets;
    uint32_t _gpuPriority;
    uint32_t _bgGpuPriority;
    NSUInteger _statOptions;
    NSMutableArray* _requestedCounters;
    BOOL _isOpenGLQueue;
}
@property(atomic, strong) dispatch_queue_t completionQueue;
@end

@interface SnapMTLCommandBuffer : SnapMTLObject <MTLCommandBuffer> {
@public
    SnapMTLCommandQueue* _queue;
    std::shared_ptr<snapmetal::runtime::SnapCommandBuffer> _cb;
    std::mutex _errMu;
    std::mutex _rsMu;
    NSError* _err;
    NSMutableDictionary* _userDictionary;
    NSMutableArray<SnapMTLResidencySet*>* _usedResidencySets;
    id<MTLLogContainer> _logs;
    MTLCommandBufferErrorOption _errorOptions;
    BOOL _enqueued;
    NSUInteger _privateDataOffset;
    BOOL _statEnabled;
    uint64_t _deadline;
}
@property(nonatomic, strong, readonly) NSMutableDictionary* userDictionary;
@end

@implementation SnapMTLEncoder
- (void)endEncoding {}
- (id)endEncodingAndRetrieveProgramAddressTable {
    [self endEncoding];
    return nil;
}
- (void)invalidateCompressedTexture:(id<MTLTexture>)t { (void)t; }
- (void)invalidateCompressedTexture:(id<MTLTexture>)t slice:(NSUInteger)sl level:(NSUInteger)lvl {
    (void)t; (void)sl; (void)lvl;
}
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
    if (_cb && _cb->_cb) {
        _cb->_cb->render_set_depth_test_bounds(minBound, maxBound);
    }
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
- (void)setColorAttachmentMap:(MTLLogicalToPhysicalColorAttachmentMap*)mapping {
    if (!_cb || !_cb->_cb) return;
    if (!mapping) {
        _cb->_cb->render_set_color_attachment_map(nullptr, 0u);
        return;
    }
    uint32_t mapped[8]{};
    for (uint32_t i = 0u; i < 8u; ++i) {
        mapped[i] = static_cast<uint32_t>([mapping getPhysicalIndexForLogicalIndex:i]);
    }
    _cb->_cb->render_set_color_attachment_map(mapped, 8u);
}
- (NSUInteger)tileWidth { return _tileWidth ? _tileWidth : 32u; }
- (NSUInteger)tileHeight { return _tileHeight ? _tileHeight : 32u; }

- (void)setVertexBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    static const std::shared_ptr<snapmetal::runtime::SnapBuffer> kNullBuf;
    const auto& sb = snap_is_cls((id)b, gClsSnapBuffer) ? ((SnapMTLBuffer*)b)->_buf : kNullBuf;
    if (_cb && _cb->_cb) _cb->_cb->render_set_vertex_buffer(static_cast<uint32_t>(i), sb, o);
}
- (void)setVertexBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i {
    if (_cb && _cb->_cb) _cb->_cb->render_set_vertex_buffer_offset(static_cast<uint32_t>(i), o);
}
- (void)setVertexBuffers:(const id<MTLBuffer> __unsafe_unretained[])b
                 offsets:(const NSUInteger[])o
               withRange:(NSRange)r {
    auto* ccb = (_cb && _cb->_cb) ? _cb->_cb.get() : nullptr;
    if (!ccb) return;
    for (NSUInteger k = 0; k < r.length; ++k) {
        auto sb = snap_is_cls((id)b[k], gClsSnapBuffer) ? ((SnapMTLBuffer*)b[k])->_buf : nullptr;
        ccb->render_set_vertex_buffer(static_cast<uint32_t>(r.location + k), sb, o ? o[k] : 0u);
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
    auto* ccb = (_cb && _cb->_cb) ? _cb->_cb.get() : nullptr;
    if (!ccb) return;
    for (NSUInteger k = 0; k < r.length; ++k) {
        auto sb = snap_is_cls((id)b[k], gClsSnapBuffer) ? ((SnapMTLBuffer*)b[k])->_buf : nullptr;
        const NSUInteger stride = strides ? strides[k] : MTLAttributeStrideStatic;
        const uint32_t dyn_stride =
            (stride == MTLAttributeStrideStatic) ? 0u : static_cast<uint32_t>(stride);
        ccb->render_set_vertex_buffer(static_cast<uint32_t>(r.location + k), sb, o ? o[k] : 0u,
                                      dyn_stride);
    }
}
- (void)setVertexBufferOffset:(NSUInteger)o
              attributeStride:(NSUInteger)stride
                      atIndex:(NSUInteger)i {
    const uint32_t dyn_stride =
        (stride == MTLAttributeStrideStatic) ? 0u : static_cast<uint32_t>(stride);
    if (_cb && _cb->_cb) {
        _cb->_cb->render_set_vertex_buffer_offset(static_cast<uint32_t>(i), o, dyn_stride, true);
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
    static const std::shared_ptr<snapmetal::runtime::SnapBuffer> kNullBuf;
    const auto& sb = snap_is_cls((id)b, gClsSnapBuffer) ? ((SnapMTLBuffer*)b)->_buf : kNullBuf;
    if (_cb && _cb->_cb) _cb->_cb->render_set_fragment_buffer(static_cast<uint32_t>(i), sb, o);
}
- (void)setFragmentBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i {
    if (_cb && _cb->_cb) _cb->_cb->render_set_fragment_buffer_offset(static_cast<uint32_t>(i), o);
}
- (void)setFragmentBuffers:(const id<MTLBuffer> __unsafe_unretained[])b
                   offsets:(const NSUInteger[])o
                 withRange:(NSRange)r {
    auto* ccb = (_cb && _cb->_cb) ? _cb->_cb.get() : nullptr;
    if (!ccb) return;
    for (NSUInteger k = 0; k < r.length; ++k) {
        auto sb = snap_is_cls((id)b[k], gClsSnapBuffer) ? ((SnapMTLBuffer*)b[k])->_buf : nullptr;
        ccb->render_set_fragment_buffer(static_cast<uint32_t>(r.location + k), sb, o ? o[k] : 0u);
    }
}
- (void)setFragmentBytes:(const void*)p length:(NSUInteger)n atIndex:(NSUInteger)i {
    if (_cb && _cb->_cb) _cb->_cb->render_set_fragment_bytes(static_cast<uint32_t>(i), p, n);
}
- (void)setVertexTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i {
    static const std::shared_ptr<snapmetal::runtime::SnapTexture> kNullTex;
    const auto& st = snap_is_cls((id)t, gClsSnapTexture) ? ((SnapMTLTexture*)t)->_tex : kNullTex;
    if (_cb && _cb->_cb) _cb->_cb->render_set_vertex_texture(static_cast<uint32_t>(i), st);
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {
    static const std::shared_ptr<snapmetal::runtime::SnapSampler> kNullSamp;
    const auto& ss = snap_is_cls((id)s, gClsSnapSampler) ? ((SnapMTLSampler*)s)->_samp : kNullSamp;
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
    auto* ccb = (_cb && _cb->_cb) ? _cb->_cb.get() : nullptr;
    if (!ccb) return;
    for (NSUInteger k = 0; k < r.length; ++k) {
        ccb->render_set_vertex_sampler(
            static_cast<uint32_t>(r.location + k),
            snap_sampler_with_lod_clamp(s[k], lodMins ? lodMins[k] : 0.0f,
                                        lodMaxs ? lodMaxs[k] : FLT_MAX));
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
    static const std::shared_ptr<snapmetal::runtime::SnapTexture> kNullTex;
    const auto& st = snap_is_cls((id)t, gClsSnapTexture) ? ((SnapMTLTexture*)t)->_tex : kNullTex;
    if (_cb && _cb->_cb) _cb->_cb->render_set_fragment_texture(static_cast<uint32_t>(i), st);
}
- (void)setFragmentTextures:(const id<MTLTexture> __unsafe_unretained[])t withRange:(NSRange)r {
    auto* ccb = (_cb && _cb->_cb) ? _cb->_cb.get() : nullptr;
    if (!ccb) return;
    static const std::shared_ptr<snapmetal::runtime::SnapTexture> kNullTex;
    for (NSUInteger k = 0; k < r.length; ++k) {
        const auto& st = snap_is_cls((id)t[k], gClsSnapTexture) ? ((SnapMTLTexture*)t[k])->_tex : kNullTex;
        ccb->render_set_fragment_texture(static_cast<uint32_t>(r.location + k), st);
    }
}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {
    static const std::shared_ptr<snapmetal::runtime::SnapSampler> kNullSamp;
    const auto& ss = snap_is_cls((id)s, gClsSnapSampler) ? ((SnapMTLSampler*)s)->_samp : kNullSamp;
    if (_cb && _cb->_cb) _cb->_cb->render_set_fragment_sampler(static_cast<uint32_t>(i), ss);
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])s withRange:(NSRange)r {
    auto* ccb = (_cb && _cb->_cb) ? _cb->_cb.get() : nullptr;
    if (!ccb) return;
    static const std::shared_ptr<snapmetal::runtime::SnapSampler> kNullSamp;
    for (NSUInteger k = 0; k < r.length; ++k) {
        const auto& ss = snap_is_cls((id)s[k], gClsSnapSampler) ? ((SnapMTLSampler*)s[k])->_samp : kNullSamp;
        ccb->render_set_fragment_sampler(static_cast<uint32_t>(r.location + k), ss);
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
    auto* ccb = (_cb && _cb->_cb) ? _cb->_cb.get() : nullptr;
    if (!ccb) return;
    for (NSUInteger k = 0; k < r.length; ++k) {
        ccb->render_set_fragment_sampler(
            static_cast<uint32_t>(r.location + k),
            snap_sampler_with_lod_clamp(s[k], lodMins ? lodMins[k] : 0.0f,
                                        lodMaxs ? lodMaxs[k] : FLT_MAX));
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
    (void)s;
    if (!_cb || !_cb->_cb || !r) return;
    snap_track_any_resource(_cb->_cb, r, u, /*is_compute=*/false);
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
- (void)useHeap:(id<MTLHeap>)h {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)h, gClsSnapHeap)) return;
    [((SnapMTLHeap*)h) snapTrackAllBosInto:_cb->_cb];
}
- (void)useHeap:(id<MTLHeap>)h stages:(MTLRenderStages)s {
    (void)s;
    [self useHeap:h];
}
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained[])hs count:(NSUInteger)c {
    if (!hs) return;
    for (NSUInteger i = 0; i < c; ++i) [self useHeap:hs[i]];
}
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained[])hs count:(NSUInteger)c stages:(MTLRenderStages)s {
    (void)s;
    [self useHeaps:hs count:c];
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
    if (_cb && snap_is_cls((id)rs, gClsSnapResidencySet)) {
        [_cb useResidencySet:rs];
    }
}
- (void)useResidencySets:(const id<MTLResidencySet> __unsafe_unretained[])rs count:(NSUInteger)c {
    if (!rs) return;
    for (NSUInteger i = 0; i < c; ++i) [self useResidencySet:rs[i]];
}
- (BOOL)isMemorylessRender { return NO; }
- (void)setDepthClipModeSPI:(MTLDepthClipMode)m { [self setDepthClipMode:m]; }
- (void)setColorResolveTexture:(id<MTLTexture>)texture
                         slice:(NSUInteger)slice
                    depthPlane:(NSUInteger)depthPlane
                         level:(NSUInteger)level
                       atIndex:(NSUInteger)attachmentIndex {
    (void)depthPlane;
    if (!snap_is_cls((id)texture, gClsSnapTexture) || attachmentIndex >= 8u) return;
    auto dst = ((SnapMTLTexture*)texture)->_tex;
    for (auto& r : _resolves) {
        if (r.color_index == static_cast<uint32_t>(attachmentIndex)) {
            r.dst = dst;
            r.dst_slice = static_cast<uint32_t>(slice);
            r.dst_level = static_cast<uint32_t>(level);
            return;
        }
    }
    if (dst) {
        SnapResolveCopy rc{};
        rc.color_index = static_cast<uint32_t>(attachmentIndex);
        rc.dst = dst;
        rc.dst_slice = static_cast<uint32_t>(slice);
        rc.dst_level = static_cast<uint32_t>(level);
        rc.width = dst->desc.width;
        rc.height = dst->desc.height;
        _resolves.push_back(std::move(rc));
    }
}
- (void)setColorResolveTexture:(id<MTLTexture>)texture
                         slice:(NSUInteger)slice
                    depthPlane:(NSUInteger)depthPlane
                         level:(NSUInteger)level
                       yInvert:(BOOL)yInvert
                       atIndex:(NSUInteger)attachmentIndex {
    (void)yInvert;
    [self setColorResolveTexture:texture
                           slice:slice
                      depthPlane:depthPlane
                           level:level
                         atIndex:attachmentIndex];
}
- (void)setDepthResolveTexture:(id<MTLTexture>)texture
                         slice:(NSUInteger)slice
                    depthPlane:(NSUInteger)depthPlane
                         level:(NSUInteger)level
                       yInvert:(BOOL)yInvert {
    (void)texture;
    (void)slice;
    (void)depthPlane;
    (void)level;
    (void)yInvert;
}
- (void)setStencilResolveTexture:(id<MTLTexture>)texture
                           slice:(NSUInteger)slice
                      depthPlane:(NSUInteger)depthPlane
                           level:(NSUInteger)level
                         yInvert:(BOOL)yInvert {
    (void)texture;
    (void)slice;
    (void)depthPlane;
    (void)level;
    (void)yInvert;
}
- (void)setDepthCleared {}
- (void)setStencilCleared {}
- (void)setAlphaTestReferenceValue:(float)ref { (void)ref; }
- (void)setPrimitiveRestartEnabled:(BOOL)enabled { (void)enabled; }
- (void)setPrimitiveRestartEnabled:(BOOL)enabled index:(NSUInteger)index {
    (void)enabled;
    (void)index;
}
- (void)setProvokingVertexMode:(NSUInteger)mode { (void)mode; }
- (void)setViewportTransformEnabled:(BOOL)enabled {
    if (_cb && _cb->_cb) {
        _cb->_cb->render_set_viewport_transform_enabled(enabled != NO);
    }
}
- (void)setCommandDataCorruptModeSPI:(NSUInteger)mode { (void)mode; }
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
- (void)insertCompressedTextureReinterpretationFlush {
    if (_cb && _cb->_cb) _cb->_cb->compute_memory_barrier();
}
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
    auto sb = snap_is_cls((id)b, gClsSnapBuffer) ? ((SnapMTLBuffer*)b)->_buf : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->compute_set_buffer(static_cast<uint32_t>(i), sb, o);
}
- (void)setBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i {
    if (_cb && _cb->_cb) _cb->_cb->compute_set_buffer_offset(static_cast<uint32_t>(i), o);
}
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained[])b offsets:(const NSUInteger[])o withRange:(NSRange)r {
    auto* ccb = (_cb && _cb->_cb) ? _cb->_cb.get() : nullptr;
    if (!ccb) return;
    for (NSUInteger k = 0; k < r.length; ++k) {
        auto sb = snap_is_cls((id)b[k], gClsSnapBuffer) ? ((SnapMTLBuffer*)b[k])->_buf : nullptr;
        ccb->compute_set_buffer(static_cast<uint32_t>(r.location + k), sb, o ? o[k] : 0u);
    }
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
    auto* ccb = (_cb && _cb->_cb) ? _cb->_cb.get() : nullptr;
    if (!ccb) return;
    for (NSUInteger k = 0; k < r.length; ++k) {
        auto st = snap_is_cls((id)t[k], gClsSnapTexture) ? ((SnapMTLTexture*)t[k])->_tex : nullptr;
        ccb->compute_set_texture(static_cast<uint32_t>(r.location + k), st);
    }
}
- (void)setSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {
    auto ss = snap_is_cls((id)s, gClsSnapSampler) ? ((SnapMTLSampler*)s)->_samp : nullptr;
    if (_cb && _cb->_cb) _cb->_cb->compute_set_sampler(static_cast<uint32_t>(i), ss);
}
- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained[])s withRange:(NSRange)r {
    auto* ccb = (_cb && _cb->_cb) ? _cb->_cb.get() : nullptr;
    if (!ccb) return;
    for (NSUInteger k = 0; k < r.length; ++k) {
        auto ss = snap_is_cls((id)s[k], gClsSnapSampler) ? ((SnapMTLSampler*)s[k])->_samp : nullptr;
        ccb->compute_set_sampler(static_cast<uint32_t>(r.location + k), ss);
    }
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
    auto* ccb = (_cb && _cb->_cb) ? _cb->_cb.get() : nullptr;
    if (!ccb) return;
    for (NSUInteger k = 0; k < r.length; ++k) {
        ccb->compute_set_sampler(
            static_cast<uint32_t>(r.location + k),
            snap_sampler_with_lod_clamp(s[k], lodMins ? lodMins[k] : 0.0f,
                                        lodMaxs ? lodMaxs[k] : FLT_MAX));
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
    if (!_cb || !_cb->_cb || !r) return;
    snap_track_any_resource(_cb->_cb, r, u, /*is_compute=*/true);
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
- (void)useHeap:(id<MTLHeap>)h {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)h, gClsSnapHeap)) return;
    [((SnapMTLHeap*)h) snapTrackAllBosInto:_cb->_cb];
}
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained[])hs count:(NSUInteger)c {
    if (!hs) return;
    for (NSUInteger i = 0; i < c; ++i) [self useHeap:hs[i]];
}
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
    if (_cb && snap_is_cls((id)rs, gClsSnapResidencySet)) {
        [_cb useResidencySet:rs];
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
- (void)synchronizeTexture:(id<MTLTexture>)t slice:(NSUInteger)sl level:(NSUInteger)lvl {
    (void)t; (void)sl; (void)lvl;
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
    // Software fallback: zero-fill caller's counter buffer so no uninitialized garbage is observed.
    (void)texture; (void)mipLevel; (void)slice; (void)resetCounters;
    if (!snap_is_cls((id)countersBuffer, gClsSnapBuffer)) return;
    auto sb = ((SnapMTLBuffer*)countersBuffer)->_buf;
    if (!sb || !sb->contents()) return;
    const size_t n = snapmetal::runtime::zero_texture_access_counters_buffer(
        sb->contents(), static_cast<size_t>(sb->length),
        static_cast<size_t>(countersBufferOffset),
        static_cast<uint32_t>(region.size.width),
        static_cast<uint32_t>(region.size.height),
        static_cast<uint32_t>(region.size.depth));
    if (n > 0u) {
        [(SnapMTLBuffer*)countersBuffer snapDidModifyRange:NSMakeRange(countersBufferOffset, n)];
    }
}
- (void)resetTextureAccessCounters:(id<MTLTexture>)texture
                            region:(MTLRegion)region
                          mipLevel:(NSUInteger)mipLevel
                             slice:(NSUInteger)slice {
    // Software fallback: counters are always zero-initialized.
    (void)texture; (void)region; (void)mipLevel; (void)slice;
}
- (void)copyFromTensor:(id<MTLTensor>)sourceTensor
          sourceOrigin:(MTLTensorExtents*)sourceOrigin
      sourceDimensions:(MTLTensorExtents*)sourceDimensions
              toTensor:(id<MTLTensor>)destinationTensor
     destinationOrigin:(MTLTensorExtents*)destinationOrigin
 destinationDimensions:(MTLTensorExtents*)destinationDimensions {
    (void)destinationDimensions;
    snap_copy_tensor_cpu(sourceTensor, sourceOrigin, sourceDimensions,
                         destinationTensor, destinationOrigin, sourceDimensions);
}
- (void)copyFromTensor:(id<MTLTensor>)sourceTensor
          sourceOrigin:(MTLTensorExtents*)sourceOrigin
      sourceDimensions:(MTLTensorExtents*)sourceDimensions
           sourcePlane:(MTLTensorPlaneType)sourcePlane
              toTensor:(id<MTLTensor>)destinationTensor
     destinationOrigin:(MTLTensorExtents*)destinationOrigin
 destinationDimensions:(MTLTensorExtents*)destinationDimensions
      destinationPlane:(MTLTensorPlaneType)destinationPlane {
    if (sourcePlane != MTLTensorPlaneTypeData || destinationPlane != MTLTensorPlaneTypeData) return;
    (void)destinationDimensions;
    snap_copy_tensor_cpu(sourceTensor, sourceOrigin, sourceDimensions,
                         destinationTensor, destinationOrigin, sourceDimensions);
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
    if (!t || !snap_is_cls((id)t, gClsSnapTexture)) return;
    auto st = ((SnapMTLTexture*)t)->_tex;
    if (!st) return;
    [self fillTexture:t
                level:lvl
                slice:sl
               region:reg
                color:c
          pixelFormat:static_cast<MTLPixelFormat>(st->desc.pixel_format)];
}
- (void)fillTexture:(id<MTLTexture>)t
              level:(NSUInteger)lvl
              slice:(NSUInteger)sl
             region:(MTLRegion)reg
              color:(MTLClearColor)c
        pixelFormat:(MTLPixelFormat)pf {
    uint8_t px[16]{};
    const size_t px_sz = snapmetal::runtime::pack_clear_color_pixel(
        static_cast<uint32_t>(pf), c.red, c.green, c.blue, c.alpha, px);
    if (px_sz == 0u) return;
    [self fillTexture:t level:lvl slice:sl region:reg bytes:px length:px_sz];
}
- (void)fillTexture:(id<MTLTexture>)t
              level:(NSUInteger)lvl
              slice:(NSUInteger)sl
             region:(MTLRegion)reg
              bytes:(const void*)bytes
             length:(NSUInteger)len {
    if (!t || !bytes || len == 0u || !snap_is_cls((id)t, gClsSnapTexture)) return;
    auto st = ((SnapMTLTexture*)t)->_tex;
    if (!st || reg.size.width == 0u || reg.size.height == 0u || reg.size.depth == 0u) return;
    const size_t bpp = static_cast<size_t>(len);
    const size_t row_bytes = static_cast<size_t>(reg.size.width) * bpp;
    std::vector<uint8_t> row(row_bytes);
    const uint8_t* pat = static_cast<const uint8_t*>(bytes);
    for (size_t x = 0u; x < static_cast<size_t>(reg.size.width); ++x) {
        std::memcpy(row.data() + x * bpp, pat, bpp);
    }
    const uint32_t d = static_cast<uint32_t>(reg.size.depth);
    const uint32_t h = static_cast<uint32_t>(reg.size.height);
    for (uint32_t z = 0u; z < d; ++z) {
        for (uint32_t y = 0u; y < h; ++y) {
            (void)st->replace_region(static_cast<uint32_t>(reg.origin.x),
                                     static_cast<uint32_t>(reg.origin.y) + y,
                                     static_cast<uint32_t>(reg.origin.z) + z,
                                     static_cast<uint32_t>(reg.size.width), 1u, 1u,
                                     static_cast<uint32_t>(lvl), static_cast<uint32_t>(sl),
                                     row.data(), row_bytes, row_bytes);
        }
    }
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
    if (!_cb || !_cb->_cb || !resource) return;
    snap_track_any_resource(_cb->_cb, resource, usage, /*is_compute=*/true);
}
- (void)useResources:(const id<MTLResource> __nonnull[])resources
               count:(NSUInteger)count
               usage:(MTLResourceUsage)usage {
    if (!resources) return;
    for (NSUInteger i = 0; i < count; ++i) {
        [self useResource:resources[i] usage:usage];
    }
}
- (void)useHeap:(id<MTLHeap>)heap {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)heap, gClsSnapHeap)) return;
    [((SnapMTLHeap*)heap) snapTrackAllBosInto:_cb->_cb];
}
- (void)useHeaps:(const id<MTLHeap> __nonnull[])heaps count:(NSUInteger)count {
    if (!heaps) return;
    for (NSUInteger i = 0; i < count; ++i) [self useHeap:heaps[i]];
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
- (uint64_t)deadline { return _deadline; }
- (void)setDeadline:(uint64_t)d { _deadline = d; }
- (void)enqueue {
    _enqueued = YES;
}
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
            @autoreleasepool {
                copy((id<MTLCommandBuffer>)strongSelf);
            }
        });
    } else {
        __weak SnapMTLCommandBuffer* wself = self;
        _cb->add_scheduled_handler([copy, wself]() {
            @autoreleasepool {
                SnapMTLCommandBuffer* s = wself;
                if (s) copy((id<MTLCommandBuffer>)s);
            }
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
                dispatch_async(cq, ^{
                    @autoreleasepool { copy((id<MTLCommandBuffer>)strongSelf); }
                });
            } else {
                @autoreleasepool { copy((id<MTLCommandBuffer>)strongSelf); }
            }
        });
    } else {
        __weak SnapMTLCommandBuffer* wself = self;
        _cb->add_completed_handler([copy, wself, cq]() {
            SnapMTLCommandBuffer* s = wself;
            if (!s) return;
            if (cq) {
                dispatch_async(cq, ^{
                    @autoreleasepool { copy((id<MTLCommandBuffer>)s); }
                });
            } else {
                @autoreleasepool { copy((id<MTLCommandBuffer>)s); }
            }
        });
    }
}
static uint32_t snapmetal_ticks_to_us(uint64_t dt_ticks) noexcept {
    static mach_timebase_info_data_t tb{1u, 1u};
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        mach_timebase_info(&tb);
        if (tb.denom == 0u) tb.denom = 1u;
    });
    const __uint128_t ns = (static_cast<__uint128_t>(dt_ticks) * tb.numer) / tb.denom;
    const uint64_t us = static_cast<uint64_t>(ns / 1000ull);
    return static_cast<uint32_t>(us > 0xffffffffull ? 0xffffffffull : us);
}
static id (*gOrigCAMetalLayerNextDrawable)(id, SEL) = nullptr;
static id snap_maps_next_drawable(id self, SEL _cmd) {
    const uint64_t t0 = mach_absolute_time();
    id drw = gOrigCAMetalLayerNextDrawable ? gOrigCAMetalLayerNextDrawable(self, _cmd) : nil;
    if (gDevice && gDevice->is_maps_process()) {
        const uint32_t dur_us = snapmetal_ticks_to_us(mach_absolute_time() - t0);
        if (dur_us > 2000u || gDevice->maps_in_init_window()) {
            gDevice->note_maps_stutter(8u, 0u, dur_us, drw ? 1u : 0u, 0u, 0u, 0u, "nextDraw");
        }
    }
    return drw;
}
static void snapmetal_install_maps_layer_probe(void) {
    if (!gDevice || !gDevice->is_maps_process()) return;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        Class cls = objc_getClass("CAMetalLayer");
        if (!cls) return;
        Method m = class_getInstanceMethod(cls, @selector(nextDrawable));
        if (!m) return;
        gOrigCAMetalLayerNextDrawable = reinterpret_cast<id (*)(id, SEL)>(method_getImplementation(m));
        method_setImplementation(m, reinterpret_cast<IMP>(snap_maps_next_drawable));
    });
}
static dispatch_queue_t snapmetal_present_queue() {
    static dispatch_queue_t q = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
        q = dispatch_queue_create("org.snapmetal.present", attr);
    });
    return q;
}
- (void)presentDrawable:(id<MTLDrawable>)drawable {
    if (!drawable) return;
    const uint64_t t_entry = (gDevice && gDevice->is_maps_process()) ? mach_absolute_time() : 0ull;
    [self addCompletedHandler:^(__unused id<MTLCommandBuffer> cb) {
        const uint64_t t_comp = (t_entry != 0ull) ? mach_absolute_time() : 0ull;
        dispatch_async(snapmetal_present_queue(), ^{
            @autoreleasepool {
                const uint64_t t_hop = (t_entry != 0ull) ? mach_absolute_time() : 0ull;
                [drawable present];
                if (t_entry != 0ull && gDevice && gDevice->is_maps_process()) {
                    const uint64_t t_end = mach_absolute_time();
                    const uint32_t comp_us = snapmetal_ticks_to_us(t_comp - t_entry);
                    const uint32_t hop_us = snapmetal_ticks_to_us(t_hop - t_comp);
                    const uint32_t pres_us = snapmetal_ticks_to_us(t_end - t_hop);
                    const uint32_t tot_us = snapmetal_ticks_to_us(t_end - t_entry);
                    if (tot_us > 8000u || hop_us > 2000u || gDevice->maps_in_init_window()) {
                        gDevice->note_maps_stutter(7u, 0u, tot_us, comp_us, hop_us, pres_us, 0u,
                                                   "present");
                    }
                }
            }
        });
    }];
}
- (void)presentDrawable:(id<MTLDrawable>)drawable atTime:(CFTimeInterval)time {
    if (!drawable) return;
    const uint64_t t_entry = (gDevice && gDevice->is_maps_process()) ? mach_absolute_time() : 0ull;
    [self addCompletedHandler:^(__unused id<MTLCommandBuffer> cb) {
        const uint64_t t_comp = (t_entry != 0ull) ? mach_absolute_time() : 0ull;
        dispatch_async(snapmetal_present_queue(), ^{
            @autoreleasepool {
                const uint64_t t_hop = (t_entry != 0ull) ? mach_absolute_time() : 0ull;
                [drawable presentAtTime:time];
                if (t_entry != 0ull && gDevice && gDevice->is_maps_process()) {
                    const uint64_t t_end = mach_absolute_time();
                    const uint32_t comp_us = snapmetal_ticks_to_us(t_comp - t_entry);
                    const uint32_t hop_us = snapmetal_ticks_to_us(t_hop - t_comp);
                    const uint32_t pres_us = snapmetal_ticks_to_us(t_end - t_hop);
                    const uint32_t tot_us = snapmetal_ticks_to_us(t_end - t_entry);
                    if (tot_us > 8000u || hop_us > 2000u || gDevice->maps_in_init_window()) {
                        gDevice->note_maps_stutter(7u, 0u, tot_us, comp_us, hop_us, pres_us, 0u,
                                                   "present");
                    }
                }
            }
        });
    }];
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
    static BOOL sHasTileWidth = NO;
    static BOOL sHasTileHeight = NO;
    static BOOL sHasImageblockSampleLength = NO;
    static BOOL sHasThreadgroupMemoryLength = NO;
    static BOOL sHasRenderTargetArrayLength = NO;
    static BOOL sHasRasterizationRateMap = NO;
    static BOOL sHasGetSamplePositions = NO;
    static BOOL sHasSampleBufferAttachments = NO;
    static BOOL sHasOpenGLModeEnabled = NO;
    static SEL sOpenGLModeSel = nullptr;
    static dispatch_once_t sRpdSelOnce;
    dispatch_once(&sRpdSelOnce, ^{
        Class cls = [d class];
        sHasTileWidth = [cls instancesRespondToSelector:@selector(tileWidth)];
        sHasTileHeight = [cls instancesRespondToSelector:@selector(tileHeight)];
        sHasImageblockSampleLength = [cls instancesRespondToSelector:@selector(imageblockSampleLength)];
        sHasThreadgroupMemoryLength = [cls instancesRespondToSelector:@selector(threadgroupMemoryLength)];
        sHasRenderTargetArrayLength = [cls instancesRespondToSelector:@selector(renderTargetArrayLength)];
        sHasRasterizationRateMap = [cls instancesRespondToSelector:@selector(rasterizationRateMap)];
        sHasGetSamplePositions = [cls instancesRespondToSelector:@selector(getSamplePositions:count:)];
        sHasSampleBufferAttachments = [cls instancesRespondToSelector:@selector(sampleBufferAttachments)];
        if ([cls instancesRespondToSelector:@selector(isOpenGLModeEnabled)]) {
            sHasOpenGLModeEnabled = YES;
            sOpenGLModeSel = @selector(isOpenGLModeEnabled);
        } else if ([cls instancesRespondToSelector:@selector(openGLModeEnabled)]) {
            sHasOpenGLModeEnabled = YES;
            sOpenGLModeSel = @selector(openGLModeEnabled);
        }
    });
    snapmetal::runtime::RenderPassBeginDesc rp{};
    if (sHasOpenGLModeEnabled && sOpenGLModeSel) {
        rp.opengl_mode = ((BOOL(*)(id, SEL))objc_msgSend)(d, sOpenGLModeSel) != NO;
    }
    if (sHasTileWidth) {
        rp.tile_width = static_cast<uint32_t>(d.tileWidth);
    }
    if (sHasTileHeight) {
        rp.tile_height = static_cast<uint32_t>(d.tileHeight);
    }
    if (sHasImageblockSampleLength) {
        rp.imageblock_sample_length = static_cast<uint32_t>(d.imageblockSampleLength);
    }
    if (sHasThreadgroupMemoryLength) {
        rp.threadgroup_memory_length = static_cast<uint32_t>(d.threadgroupMemoryLength);
    }
    if (sHasRenderTargetArrayLength && d.renderTargetArrayLength > 0) {
        rp.render_target_array_length = static_cast<uint32_t>(d.renderTargetArrayLength);
    }
    if (d.visibilityResultBuffer && snap_is_cls((id)d.visibilityResultBuffer, gClsSnapBuffer)) {
        rp.visibility_result_buffer = ((SnapMTLBuffer*)d.visibilityResultBuffer)->_buf;
    }
    if (sHasRasterizationRateMap && d.rasterizationRateMap &&
        snap_is_cls((id)d.rasterizationRateMap, gClsSnapRasterizationRateMap)) {
        rp.rasterization_rate_map = ((SnapMTLRasterizationRateMap*)d.rasterizationRateMap)->_rrm;
    }
    if (sHasGetSamplePositions) {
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
    std::array<SnapResolveCopy, 8> resolves_inline{};
    size_t resolves_count = 0u;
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
            resolves_inline[resolves_count++] = std::move(rc);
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
    if (resolves_count > 0u) {
        enc->_resolves.reserve(resolves_count);
        for (size_t ri = 0u; ri < resolves_count; ++ri) {
            enc->_resolves.push_back(std::move(resolves_inline[ri]));
        }
    }
    enc->_tileWidth = rp.tile_width ? rp.tile_width : 32u;
    enc->_tileHeight = rp.tile_height ? rp.tile_height : 32u;
    if (sHasSampleBufferAttachments && d.sampleBufferAttachments) {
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
    if (!_cb || !_cb->begin_compute_pass(type == MTLDispatchTypeConcurrent)) return nil;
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
        const uint64_t objcPre0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        // Re-track committed BOs & heaps from CB- and queue-level residency sets right before commit
        // (covers [rs addAllocation:...]; [rs commit] invoked after CB/encoder useResidencySet:).
        NSArray<SnapMTLResidencySet*>* cbSets = nil;
        {
            std::lock_guard<std::mutex> lock(_rsMu);
            cbSets = _usedResidencySets ? [_usedResidencySets copy] : nil;
        }
        for (SnapMTLResidencySet* rs in cbSets) {
            if (rs) [rs snapTrackCommittedInto:_cb];
        }
        if (_queue) {
            NSArray<SnapMTLResidencySet*>* qSets = nil;
            {
                std::lock_guard<std::mutex> lock(_queue->_queueMu);
                qSets = _queue->_residencySets ? [_queue->_residencySets copy] : nil;
            }
            for (SnapMTLResidencySet* rs in qSets) {
                if (rs) [rs snapTrackCommittedInto:_cb];
            }
        }
        const uint64_t objcPre1 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        if (objcPre1 > objcPre0) _cb->add_precommit_ns(objcPre1 - objcPre0);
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
- (NSUInteger)errorOptions { return static_cast<NSUInteger>(_errorOptions); }
- (id)logs { return _logs ?: [SnapMTLLogContainer emptyContainer]; }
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
- (void)setErrorOptions:(NSUInteger)o { _errorOptions = static_cast<MTLCommandBufferErrorOption>(o); }
- (void)encodeSignalEventScheduled:(id<MTLEvent>)event value:(uint64_t)value {
    [self encodeSignalEvent:event value:value];
}
- (void)addSynchronizationNotification:(void (^)(id<MTLCommandBuffer>))block {
    [self addScheduledHandler:block];
}
- (NSUInteger)privateDataOffset { return _privateDataOffset; }
- (void)setPrivateDataOffset:(NSUInteger)offset { _privateDataOffset = offset; }
- (BOOL)isStatEnabled { return _statEnabled; }
- (void)setStatEnabled:(BOOL)enabled { _statEnabled = enabled; }
- (id<MTLRenderCommandEncoder>)sampledRenderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor*)d
                                                       programInfoBuffer:(void*)buffer
                                                                capacity:(NSUInteger)capacity {
    (void)buffer; (void)capacity;
    return [self renderCommandEncoderWithDescriptor:d];
}
- (void)useResidencySet:(id<MTLResidencySet>)rs {
    if (!_cb || !snap_is_cls((id)rs, gClsSnapResidencySet)) return;
    SnapMTLResidencySet* srs = (SnapMTLResidencySet*)rs;
    {
        std::lock_guard<std::mutex> lock(_rsMu);
        if (!_usedResidencySets) _usedResidencySets = [NSMutableArray array];
        if (![_usedResidencySets containsObject:srs]) {
            [_usedResidencySets addObject:srs];
        }
    }
    [srs snapTrackCommittedInto:_cb];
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
- (void)setLogs:(id)l {
    if (!l) {
        _logs = nil;
    } else if ([l conformsToProtocol:@protocol(MTLLogContainer)]) {
        _logs = (id<MTLLogContainer>)l;
    } else if ([l isKindOfClass:[NSArray class]]) {
        SnapMTLLogContainer* c = [SnapMTLLogContainer new];
        c->_entries = [(NSArray*)l copy];
        _logs = c;
    }
}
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
        NSArray<SnapMTLResidencySet*>* qSets = nil;
        {
            std::lock_guard<std::mutex> lock(_queueMu);
            qSets = _residencySets ? [_residencySets copy] : nil;
        }
        for (SnapMTLResidencySet* rs in qSets) {
            if (rs) [rs snapTrackCommittedInto:cb->_cb];
        }
    }
    return (id<MTLCommandBuffer>)cb;
}
- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences { return [self commandBuffer]; }
- (id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor*)d {
    id<MTLCommandBuffer> raw = [self commandBuffer];
    if (d && [raw isKindOfClass:[SnapMTLCommandBuffer class]]) {
        SnapMTLCommandBuffer* cb = (SnapMTLCommandBuffer*)raw;
        cb->_errorOptions = d.errorOptions;
    }
    return raw;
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
- (NSUInteger)getStatOptions { return _statOptions; }
- (void)setStatOptions:(NSUInteger)opts { _statOptions = opts; }
- (BOOL)supportsBackgroundAppRole { return NO; }
- (void)dispatchAvailableCompletionNotifications {}
- (int)requestCounters:(NSArray*)counters {
    std::lock_guard<std::mutex> lock(_queueMu);
    if (!_requestedCounters) _requestedCounters = [NSMutableArray array];
    if (counters) [_requestedCounters addObjectsFromArray:counters];
    return 0;
}
- (int)requestCounters:(NSArray*)counters withIndex:(NSUInteger)index {
    (void)index;
    return [self requestCounters:counters];
}
- (NSArray*)getRequestedCounters {
    std::lock_guard<std::mutex> lock(_queueMu);
    return _requestedCounters ? [_requestedCounters copy] : @[];
}
- (NSArray*)subdivideCounterList:(NSArray*)counterList {
    return counterList ? @[counterList] : @[];
}
- (void)addPerfSampleHandler:(id)handler { (void)handler; }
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
- (BOOL)isOpenGLQueue { return _isOpenGLQueue; }
- (void)finish {
    if (_q) _q->wait_idle();
}
- (BOOL)commitSynchronously { return NO; }
- (dispatch_queue_t)commitQueue { return nil; }
- (BOOL)commitsWithQoS { return NO; }
- (BOOL)disableCrossQueueHazardTracking { return NO; }
@end

// ---- Dynamic _MTLDevice Subclass Methods ----

// ---- Metal 4 & MTLTensor Object Suite (Stage 3b) ----

@interface SnapMTLTensor : SnapMTLObject <MTLTensor> {
@public
    SnapMTLBuffer* _backingBuffer;
    NSUInteger _bufferOffset;
    MTLTensorExtents* _dimensions;
    MTLTensorExtents* _strides;
    MTLTensorDataType _dataType;
    MTLTensorUsage _usage;
    MTLResourceOptions _resourceOptions;
    size_t _elemBytes;
}
@end

static bool snap_extract_extents(MTLTensorExtents* ext,
                                 std::array<int64_t, snapmetal::mtl4::kMaxTensorRank>* out,
                                 size_t* out_rank) noexcept {
    if (!out || !out_rank) return false;
    if (!ext) {
        *out_rank = 0u;
        return true;
    }
    const NSUInteger r = ext.rank;
    if (r > snapmetal::mtl4::kMaxTensorRank) return false;
    for (NSUInteger i = 0u; i < r; ++i) {
        (*out)[i] = static_cast<int64_t>([ext extentAtDimensionIndex:i]);
    }
    *out_rank = static_cast<size_t>(r);
    return true;
}

static id<MTLTensor> snap_create_tensor_on_buffer(SnapMTLBuffer* buffer,
                                                  MTLTensorDescriptor* descriptor,
                                                  NSUInteger offset,
                                                  NSError* __autoreleasing* error) {
    if (!buffer || !buffer->_buf || !descriptor) {
        if (error) *error = make_mtl_error(@"Invalid buffer or tensor descriptor");
        return nil;
    }
    if (descriptor.auxiliaryPlanes != nil) {
        if (error) *error = make_mtl_error(@"Multi-plane tensors are not supported on this device");
        return nil;
    }
    std::array<int64_t, snapmetal::mtl4::kMaxTensorRank> dims{};
    size_t rank = 0u;
    if (!snap_extract_extents(descriptor.dimensions, &dims, &rank)) {
        if (error) *error = make_mtl_error(@"Invalid tensor rank");
        return nil;
    }
    std::array<int64_t, snapmetal::mtl4::kMaxTensorRank> strides{};
    uint64_t req_size = 0u, req_align = 64u;
    if (!snapmetal::mtl4::compute_tensor_layout(dims.data(), rank,
                                                static_cast<int64_t>(descriptor.dataType),
                                                &req_size, &req_align, strides.data())) {
        if (error) *error = make_mtl_error(@"Unsupported tensor data type or dimensions");
        return nil;
    }
    if (descriptor.strides && descriptor.strides.rank == rank) {
        for (size_t i = 0u; i < rank; ++i) {
            strides[i] = static_cast<int64_t>([descriptor.strides extentAtDimensionIndex:i]);
        }
    }
    if (offset > buffer->_buf->length || req_size > buffer->_buf->length - offset) {
        if (error) *error = make_mtl_error(@"Tensor exceeds backing buffer length");
        return nil;
    }
    SnapMTLTensor* t = [SnapMTLTensor new];
    t->_backingBuffer = buffer;
    t->_bufferOffset = offset;
    t->_dimensions = [descriptor.dimensions copy];
    if (rank > 0u) {
        std::array<NSInteger, snapmetal::mtl4::kMaxTensorRank> ns_strides{};
        for (size_t i = 0u; i < rank; ++i) ns_strides[i] = static_cast<NSInteger>(strides[i]);
        t->_strides = [[MTLTensorExtents alloc] initWithRank:rank values:ns_strides.data()];
    }
    t->_dataType = descriptor.dataType;
    t->_usage = descriptor.usage;
    t->_resourceOptions = buffer->_opts;
    t->_elemBytes = snapmetal::mtl4::tensor_element_bytes(static_cast<int64_t>(descriptor.dataType));
    if (error) *error = nil;
    return (id<MTLTensor>)t;
}

static void snap_copy_tensor_cpu(id<MTLTensor> srcTensor,
                                 MTLTensorExtents* srcOrigin,
                                 MTLTensorExtents* srcDims,
                                 id<MTLTensor> dstTensor,
                                 MTLTensorExtents* dstOrigin,
                                 MTLTensorExtents* dstDims) {
    (void)dstDims;
    if (![srcTensor isKindOfClass:[SnapMTLTensor class]] ||
        ![dstTensor isKindOfClass:[SnapMTLTensor class]]) return;
    SnapMTLTensor* st = (SnapMTLTensor*)srcTensor;
    SnapMTLTensor* dt = (SnapMTLTensor*)dstTensor;
    if (!st->_backingBuffer || !st->_backingBuffer->_buf ||
        !dt->_backingBuffer || !dt->_backingBuffer->_buf) return;
    if (st->_elemBytes == 0u || st->_elemBytes != dt->_elemBytes) return;
    void* sp = st->_backingBuffer->_buf->contents();
    void* dp = dt->_backingBuffer->_buf->contents();
    if (!sp || !dp) return;
    std::array<int64_t, snapmetal::mtl4::kMaxTensorRank> so{}, do_{}, sd{}, ss{}, ds{};
    size_t r_so = 0u, r_do = 0u, r_sd = 0u, r_ss = 0u, r_ds = 0u;
    if (!snap_extract_extents(srcOrigin, &so, &r_so) ||
        !snap_extract_extents(dstOrigin, &do_, &r_do) ||
        !snap_extract_extents(srcDims, &sd, &r_sd) ||
        !snap_extract_extents(st->_strides, &ss, &r_ss) ||
        !snap_extract_extents(dt->_strides, &ds, &r_ds)) return;
    if (r_sd != r_ss || r_sd != r_ds) return;
    const size_t slen = static_cast<size_t>(st->_backingBuffer->_buf->length - st->_bufferOffset);
    const size_t dlen = static_cast<size_t>(dt->_backingBuffer->_buf->length - dt->_bufferOffset);
    if (snapmetal::mtl4::copy_tensor_slice_cpu(
            static_cast<const uint8_t*>(sp) + st->_bufferOffset, slen,
            r_so == r_sd ? so.data() : nullptr, ss.data(),
            static_cast<uint8_t*>(dp) + dt->_bufferOffset, dlen,
            r_do == r_sd ? do_.data() : nullptr, ds.data(),
            sd.data(), r_sd, st->_elemBytes)) {
        [dt->_backingBuffer snapDidModifyRange:NSMakeRange(dt->_bufferOffset, dlen)];
    }
}

@implementation SnapMTLTensor
- (MTLResourceID)gpuResourceID {
    const uint64_t va = (_backingBuffer && _backingBuffer->_buf)
                            ? (_backingBuffer->_buf->gpu_address() + _bufferOffset)
                            : 0ull;
    return make_mtl_resource_id(va);
}
- (id<MTLBuffer>)buffer { return (id<MTLBuffer>)_backingBuffer; }
- (NSUInteger)bufferOffset { return _bufferOffset; }
- (MTLTensorExtents*)strides { return _strides; }
- (MTLTensorExtents*)dimensions { return _dimensions; }
- (MTLTensorDataType)dataType { return _dataType; }
- (MTLTensorUsage)usage { return _usage; }
- (NSArray<id<MTLTensorAuxiliaryPlane>>*)auxiliaryPlanes { return @[]; }
- (MTLStorageMode)storageMode {
    return (MTLStorageMode)((_resourceOptions & MTLResourceStorageModeMask) >>
                            MTLResourceStorageModeShift);
}
- (MTLCPUCacheMode)cpuCacheMode {
    return (MTLCPUCacheMode)((_resourceOptions & MTLResourceCPUCacheModeMask) >>
                             MTLResourceCPUCacheModeShift);
}
- (MTLHazardTrackingMode)hazardTrackingMode {
    return (MTLHazardTrackingMode)((_resourceOptions & MTLResourceHazardTrackingModeMask) >>
                                   MTLResourceHazardTrackingModeShift);
}
- (MTLResourceOptions)resourceOptions { return _resourceOptions; }
- (NSUInteger)allocatedSize { return _backingBuffer ? [_backingBuffer allocatedSize] : 0u; }
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
    return (state == MTLPurgeableStateKeepCurrent) ? MTLPurgeableStateNonVolatile : state;
}
- (void)replaceSliceOrigin:(MTLTensorExtents*)sliceOrigin
           sliceDimensions:(MTLTensorExtents*)sliceDimensions
                 withBytes:(const void*)bytes
                   strides:(MTLTensorExtents*)strides {
    if (!_backingBuffer || !_backingBuffer->_buf || !bytes || _elemBytes == 0u) return;
    void* dst = _backingBuffer->_buf->contents();
    if (!dst) return;
    std::array<int64_t, snapmetal::mtl4::kMaxTensorRank> so{}, sd{}, ss{}, ds{};
    size_t r_so = 0u, r_sd = 0u, r_ss = 0u, r_ds = 0u;
    if (!snap_extract_extents(sliceOrigin, &so, &r_so) ||
        !snap_extract_extents(sliceDimensions, &sd, &r_sd) ||
        !snap_extract_extents(strides, &ss, &r_ss) ||
        !snap_extract_extents(_strides, &ds, &r_ds)) return;
    if (r_sd != r_ss || r_sd != r_ds) return;
    const size_t dlen = static_cast<size_t>(_backingBuffer->_buf->length - _bufferOffset);
    size_t s_max = _elemBytes;
    if (r_sd > 0u) {
        uint64_t max_end = 0u;
        for (size_t i = 0u; i < r_sd; ++i) {
            if (sd[i] > 0 && ss[i] > 0) {
                max_end += static_cast<uint64_t>(sd[i] - 1) * static_cast<uint64_t>(ss[i]);
            }
        }
        s_max = static_cast<size_t>((max_end + 1u) * _elemBytes);
    }
    if (snapmetal::mtl4::copy_tensor_slice_cpu(
            static_cast<const uint8_t*>(bytes), s_max, nullptr, ss.data(),
            static_cast<uint8_t*>(dst) + _bufferOffset, dlen,
            r_so == r_sd ? so.data() : nullptr, ds.data(),
            sd.data(), r_sd, _elemBytes)) {
        [_backingBuffer snapDidModifyRange:NSMakeRange(_bufferOffset, dlen)];
    }
}
- (void)getBytes:(void*)bytes
         strides:(MTLTensorExtents*)strides
 fromSliceOrigin:(MTLTensorExtents*)sliceOrigin
 sliceDimensions:(MTLTensorExtents*)sliceDimensions {
    if (!_backingBuffer || !_backingBuffer->_buf || !bytes || _elemBytes == 0u) return;
    const void* src = _backingBuffer->_buf->contents();
    if (!src) return;
    std::array<int64_t, snapmetal::mtl4::kMaxTensorRank> so{}, sd{}, ss{}, ds{};
    size_t r_so = 0u, r_sd = 0u, r_ss = 0u, r_ds = 0u;
    if (!snap_extract_extents(sliceOrigin, &so, &r_so) ||
        !snap_extract_extents(sliceDimensions, &sd, &r_sd) ||
        !snap_extract_extents(_strides, &ss, &r_ss) ||
        !snap_extract_extents(strides, &ds, &r_ds)) return;
    if (r_sd != r_ss || r_sd != r_ds) return;
    const size_t slen = static_cast<size_t>(_backingBuffer->_buf->length - _bufferOffset);
    size_t d_max = _elemBytes;
    if (r_sd > 0u) {
        uint64_t max_end = 0u;
        for (size_t i = 0u; i < r_sd; ++i) {
            if (sd[i] > 0 && ds[i] > 0) {
                max_end += static_cast<uint64_t>(sd[i] - 1) * static_cast<uint64_t>(ds[i]);
            }
        }
        d_max = static_cast<size_t>((max_end + 1u) * _elemBytes);
    }
    (void)snapmetal::mtl4::copy_tensor_slice_cpu(
        static_cast<const uint8_t*>(src) + _bufferOffset, slen,
        r_so == r_sd ? so.data() : nullptr, ss.data(),
        static_cast<uint8_t*>(bytes), d_max, nullptr, ds.data(),
        sd.data(), r_sd, _elemBytes);
}
- (void)getBytes:(void*)bytes
         strides:(MTLTensorExtents*)strides
 fromSliceOrigin:(MTLTensorExtents*)sliceOrigin
 sliceDimensions:(MTLTensorExtents*)sliceDimensions
           plane:(MTLTensorPlaneType)plane {
    if (plane != MTLTensorPlaneTypeData) return;
    [self getBytes:bytes strides:strides fromSliceOrigin:sliceOrigin sliceDimensions:sliceDimensions];
}
- (void)replaceSliceOrigin:(MTLTensorExtents*)sliceOrigin
           sliceDimensions:(MTLTensorExtents*)sliceDimensions
                     plane:(MTLTensorPlaneType)plane
                 withBytes:(const void*)bytes
                   strides:(MTLTensorExtents*)strides {
    if (plane != MTLTensorPlaneTypeData) return;
    [self replaceSliceOrigin:sliceOrigin sliceDimensions:sliceDimensions withBytes:bytes strides:strides];
}
@end

@interface SnapMTL4CommandAllocator : NSObject <MTL4CommandAllocator> {
@public
    NSString* _label;
    uint64_t _allocatedBytes;
}
@end
@implementation SnapMTL4CommandAllocator
- (id<MTLDevice>)device { return gDeviceObject; }
- (NSString*)label { return _label; }
- (uint64_t)allocatedSize { return _allocatedBytes; }
- (void)reset { _allocatedBytes = 0ull; }
@end

@interface SnapMTL4CounterHeap : NSObject <MTL4CounterHeap> {
@public
    std::unique_ptr<snapmetal::mtl4::TimestampCounterHeap> _store;
    std::mutex _mu;
}
@property (nullable, copy, atomic) NSString* label;
@end
@implementation SnapMTL4CounterHeap
@synthesize label = _label;
- (NSUInteger)count { return _store ? _store->entries.size() : 0u; }
- (MTL4CounterHeapType)type {
    return _store ? static_cast<MTL4CounterHeapType>(_store->type) : MTL4CounterHeapTypeInvalid;
}
- (nullable NSData*)resolveCounterRange:(NSRange)range {
    std::lock_guard<std::mutex> lock(_mu);
    if (!_store) return nil;
    std::vector<uint64_t> out;
    if (!_store->resolve_range(range.location, range.length, &out)) return nil;
    return [NSData dataWithBytes:out.data() length:out.size() * sizeof(uint64_t)];
}
- (void)invalidateCounterRange:(NSRange)range {
    std::lock_guard<std::mutex> lock(_mu);
    if (_store) _store->invalidate_range(range.location, range.length);
}
@end

@interface SnapMTL4ArgumentTable : NSObject <MTL4ArgumentTable> {
@public
    NSString* _label;
    NSUInteger _maxBuf;
    NSUInteger _maxTex;
    NSUInteger _maxSamp;
    std::array<uint64_t, 32> _bufAddrs;
    std::array<NSUInteger, 32> _bufStrides;
    std::array<uint64_t, 32> _bufResIds;
    std::array<uint64_t, 128> _texResIds;
    std::array<uint64_t, 16> _sampResIds;
}
@end
@implementation SnapMTL4ArgumentTable
- (id<MTLDevice>)device { return gDeviceObject; }
- (NSString*)label { return _label; }
- (void)setAddress:(MTLGPUAddress)gpuAddress atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex < 32u) {
        _bufAddrs[bindingIndex] = gpuAddress;
        _bufResIds[bindingIndex] = 0ull;
    }
}
- (void)setAddress:(MTLGPUAddress)gpuAddress
   attributeStride:(NSUInteger)stride
           atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex < 32u) {
        _bufAddrs[bindingIndex] = gpuAddress;
        _bufStrides[bindingIndex] = stride;
        _bufResIds[bindingIndex] = 0ull;
    }
}
- (void)setResource:(MTLResourceID)resourceID atBufferIndex:(NSUInteger)bindingIndex {
    if (bindingIndex < 32u) _bufResIds[bindingIndex] = resourceID._impl;
}
- (void)setTexture:(MTLResourceID)resourceID atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex < 128u) _texResIds[bindingIndex] = resourceID._impl;
}
- (void)setSamplerState:(MTLResourceID)resourceID atIndex:(NSUInteger)bindingIndex {
    if (bindingIndex < 16u) _sampResIds[bindingIndex] = resourceID._impl;
}
@end

@interface SnapMTL4BinaryFunction : NSObject <MTL4BinaryFunction> {
@public
    NSString* _name;
    MTLFunctionType _ftype;
    SnapMTLFunction* _snapFn;
}
@end
@implementation SnapMTL4BinaryFunction
- (NSString*)name { return _name; }
- (MTLFunctionType)functionType { return _ftype; }
@end

static void snap_append_mtl4_binary_functions(
    NSArray<id<MTL4BinaryFunction>>* arr,
    std::vector<std::pair<std::string, std::shared_ptr<snapmetal::runtime::SnapFunction>>>& dst) {
    if (!arr) return;
    for (id<MTL4BinaryFunction> f in arr) {
        if (![(id)f isKindOfClass:[SnapMTL4BinaryFunction class]]) continue;
        SnapMTL4BinaryFunction* bf = (SnapMTL4BinaryFunction*)f;
        if (!bf->_snapFn || !bf->_snapFn->_fn) continue;
        auto sf = bf->_snapFn->_fn;
        std::string key = bf->_name.UTF8String
                              ? std::string(bf->_name.UTF8String)
                              : (!sf->specialized_name.empty() ? sf->specialized_name : sf->name);
        dst.emplace_back(std::move(key), std::move(sf));
    }
}

static std::shared_ptr<snapmetal::runtime::SnapBuffer> snap_wrap_gpu_va_buffer(
    uint64_t gpu_va, uint64_t length_hint) {
    if (!gDevice || gpu_va == 0ull) return nullptr;
    auto bo = gDevice->lookup_bo_containing_va(gpu_va);
    if (!bo || gpu_va < bo->gpu_va || gpu_va >= bo->gpu_va + bo->bytes) return nullptr;
    auto sb = std::make_shared<snapmetal::runtime::SnapBuffer>();
    sb->device = gDevice;
    sb->bo = bo;
    sb->offset = gpu_va - bo->gpu_va;
    const uint64_t avail = bo->bytes - sb->offset;
    sb->length = (length_hint > 0ull) ? std::min<uint64_t>(length_hint, avail) : avail;
    return sb;
}

static snapmetal::apple8::BlasBuildDesc build_blas_desc_from_mtl4(
    MTL4PrimitiveAccelerationStructureDescriptor* d) {
    snapmetal::apple8::BlasBuildDesc out{};
    if (!d) return out;
    out.allow_refit = (d.usage & MTLAccelerationStructureUsageRefit) != 0;
    out.prefer_fast_build = (d.usage & MTLAccelerationStructureUsagePreferFastBuild) != 0;
    for (MTL4AccelerationStructureGeometryDescriptor* gd in d.geometryDescriptors) {
        if (!gd) continue;
        snapmetal::apple8::BlasGeometryDesc g{};
        g.opaque = gd.opaque ? true : false;
        g.allow_duplicate_anyhit = gd.allowDuplicateIntersectionFunctionInvocation ? true : false;
        if ([gd isKindOfClass:[MTL4AccelerationStructureTriangleGeometryDescriptor class]]) {
            auto* td = (MTL4AccelerationStructureTriangleGeometryDescriptor*)gd;
            g.type = snapmetal::apple8::BlasGeometryType::Triangles;
            g.vertex_format = map_mtl_attr_format_to_blas(td.vertexFormat);
            g.vertex_stride = td.vertexStride ? static_cast<uint32_t>(td.vertexStride)
                                              : blas_vertex_format_default_stride(g.vertex_format);
            g.primitive_count = static_cast<uint32_t>(td.triangleCount);
            if (auto sb = snap_wrap_gpu_va_buffer(td.vertexBuffer.bufferAddress,
                                                  td.vertexBuffer.length)) {
                if (sb->contents()) {
                    g.vertex_data = sb->contents();
                    g.vertex_gpu_va = td.vertexBuffer.bufferAddress;
                    g.vertex_count = g.vertex_stride
                                         ? static_cast<uint32_t>(sb->length / g.vertex_stride)
                                         : 0u;
                }
            }
            if (auto ib = snap_wrap_gpu_va_buffer(td.indexBuffer.bufferAddress,
                                                  td.indexBuffer.length)) {
                if (ib->contents()) {
                    g.index_data = ib->contents();
                    g.index_gpu_va = td.indexBuffer.bufferAddress;
                    g.index_type = (td.indexType == MTLIndexTypeUInt32)
                                       ? snapmetal::apple8::BlasIndexType::Uint32
                                       : snapmetal::apple8::BlasIndexType::Uint16;
                }
            }
            if (auto mb = snap_wrap_gpu_va_buffer(td.transformationMatrixBuffer.bufferAddress,
                                                  td.transformationMatrixBuffer.length)) {
                if (mb->contents() && mb->length >= 48u) {
                    g.transform_3x4 = reinterpret_cast<const float*>(mb->contents());
                    g.transform_gpu_va = td.transformationMatrixBuffer.bufferAddress;
                    g.transform_column_major =
                        (td.transformationMatrixLayout != MTLMatrixLayoutRowMajor);
                }
            }
            out.geometries.push_back(g);
        } else if ([gd isKindOfClass:[MTL4AccelerationStructureBoundingBoxGeometryDescriptor class]]) {
            auto* bd = (MTL4AccelerationStructureBoundingBoxGeometryDescriptor*)gd;
            g.type = snapmetal::apple8::BlasGeometryType::BoundingBoxes;
            g.vertex_stride = bd.boundingBoxStride ? static_cast<uint32_t>(bd.boundingBoxStride) : 24u;
            g.primitive_count = static_cast<uint32_t>(bd.boundingBoxCount);
            if (auto sb = snap_wrap_gpu_va_buffer(bd.boundingBoxBuffer.bufferAddress,
                                                  bd.boundingBoxBuffer.length)) {
                if (sb->contents()) {
                    g.vertex_data = sb->contents();
                    g.vertex_gpu_va = bd.boundingBoxBuffer.bufferAddress;
                }
            }
            out.geometries.push_back(g);
        }
    }
    return out;
}

static snapmetal::apple8::TlasBuildDesc build_tlas_desc_from_mtl4(
    MTL4InstanceAccelerationStructureDescriptor* d) {
    snapmetal::apple8::TlasBuildDesc out{};
    if (!d) return out;
    auto inst_sb = snap_wrap_gpu_va_buffer(d.instanceDescriptorBuffer.bufferAddress,
                                           d.instanceDescriptorBuffer.length);
    if (!inst_sb) {
        out.allow_refit = (d.usage & MTLAccelerationStructureUsageRefit) != 0;
        out.instances.resize(static_cast<size_t>(d.instanceCount));
        return out;
    }
    SnapMTLBuffer* ib = [SnapMTLBuffer new];
    ib->_buf = inst_sb;
    SnapMTLBuffer* mb = nil;
    if (auto mot_sb = snap_wrap_gpu_va_buffer(d.motionTransformBuffer.bufferAddress,
                                              d.motionTransformBuffer.length)) {
        mb = [SnapMTLBuffer new];
        mb->_buf = mot_sb;
    }
    const bool col_major = (d.instanceTransformationMatrixLayout != MTLMatrixLayoutRowMajor);
    return build_tlas_desc_core(
        (d.usage & MTLAccelerationStructureUsageRefit) != 0,
        d.instanceCount,
        (id<MTLBuffer>)ib,
        0u,
        d.instanceDescriptorStride,
        d.instanceDescriptorType,
        col_major,
        nil,
        (id<MTLBuffer>)mb,
        0u,
        d.motionTransformType,
        d.motionTransformStride);
}

static snapmetal::apple8::TlasBuildDesc build_indirect_tlas_desc_from_mtl4(
    MTL4IndirectInstanceAccelerationStructureDescriptor* d) {
    snapmetal::apple8::TlasBuildDesc out{};
    if (!d) return out;
    NSUInteger count = d.maxInstanceCount;
    if (auto cnt_sb = snap_wrap_gpu_va_buffer(d.instanceCountBuffer.bufferAddress,
                                              d.instanceCountBuffer.length)) {
        if (cnt_sb->contents() && cnt_sb->length >= sizeof(uint32_t)) {
            uint32_t actual = 0u;
            std::memcpy(&actual, cnt_sb->contents(), sizeof(actual));
            count = std::min<NSUInteger>(actual, d.maxInstanceCount);
        }
    }
    auto inst_sb = snap_wrap_gpu_va_buffer(d.instanceDescriptorBuffer.bufferAddress,
                                           d.instanceDescriptorBuffer.length);
    if (!inst_sb) {
        out.allow_refit = (d.usage & MTLAccelerationStructureUsageRefit) != 0;
        out.instances.resize(static_cast<size_t>(count));
        return out;
    }
    SnapMTLBuffer* ib = [SnapMTLBuffer new];
    ib->_buf = inst_sb;
    SnapMTLBuffer* mb = nil;
    if (auto mot_sb = snap_wrap_gpu_va_buffer(d.motionTransformBuffer.bufferAddress,
                                              d.motionTransformBuffer.length)) {
        mb = [SnapMTLBuffer new];
        mb->_buf = mot_sb;
    }
    const bool col_major = (d.instanceTransformationMatrixLayout != MTLMatrixLayoutRowMajor);
    return build_tlas_desc_core(
        (d.usage & MTLAccelerationStructureUsageRefit) != 0,
        count,
        (id<MTLBuffer>)ib,
        0u,
        d.instanceDescriptorStride,
        d.instanceDescriptorType,
        col_major,
        nil,
        (id<MTLBuffer>)mb,
        0u,
        d.motionTransformType,
        d.motionTransformStride);
}

static std::string snap_json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4u);
    for (unsigned char c : s) {
        if (c == '\\' || c == '"') { out.push_back('\\'); out.push_back(static_cast<char>(c)); }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c >= 0x20u) out.push_back(static_cast<char>(c));
    }
    return out;
}

@interface SnapMTL4PipelineDataSetSerializer : NSObject <MTL4PipelineDataSetSerializer> {
@public
    MTL4PipelineDataSetSerializerConfiguration _config;
    std::shared_ptr<snapmetal::runtime::SnapBinaryArchive> _ba;
    std::mutex _mu;
    std::vector<std::string> _scriptEntries;
}
- (void)snapRecordScriptEntry:(const std::string&)jsonEntry;
@end
@implementation SnapMTL4PipelineDataSetSerializer
- (void)snapRecordScriptEntry:(const std::string&)jsonEntry {
    if ((_config & MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors) == 0u) return;
    std::lock_guard<std::mutex> lock(_mu);
    _scriptEntries.push_back(jsonEntry);
}
- (BOOL)serializeAsArchiveAndFlushToURL:(NSURL*)url error:(NSError**)error {
    if (!url || !url.isFileURL || !url.path.UTF8String) {
        if (error) *error = make_mtl_error(@"invalid MTL4 pipeline archive destination URL");
        return NO;
    }
    std::lock_guard<std::mutex> lock(_mu);
    if (!_ba && gDevice) {
        std::string berr;
        _ba = gDevice->new_binary_archive("", "mtl4_dataset", &berr);
    }
    if (!_ba) {
        if (error) *error = make_mtl_error(@"MTL4 pipeline archive store unavailable");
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
- (nullable NSData*)serializeAsPipelinesScriptWithError:(NSError**)error {
    std::string json = "{\"pipelines\":[";
    {
        std::lock_guard<std::mutex> lock(_mu);
        for (size_t i = 0u; i < _scriptEntries.size(); ++i) {
            if (i > 0u) json.push_back(',');
            json += _scriptEntries[i];
        }
    }
    json += "]}";
    if (error) *error = nil;
    return [NSData dataWithBytes:json.data() length:json.size()];
}
@end

@interface SnapMTL4CommitFeedback : NSObject <MTL4CommitFeedback> {
@public
    NSError* _error;
    CFTimeInterval _start;
    CFTimeInterval _end;
}
@end
@implementation SnapMTL4CommitFeedback
- (NSError*)error { return _error; }
- (CFTimeInterval)GPUStartTime { return _start; }
- (CFTimeInterval)GPUEndTime { return _end; }
@end

@interface SnapMTLTextureViewPool : NSObject <MTLTextureViewPool> {
@public
    NSString* _label;
    NSUInteger _count;
    std::vector<uint64_t> _slots;
    std::mutex _mu;
}
@end
@implementation SnapMTLTextureViewPool
- (id<MTLDevice>)device { return gDeviceObject; }
- (NSString*)label { return _label; }
- (NSUInteger)resourceViewCount { return _count; }
- (MTLResourceID)baseResourceID {
    std::lock_guard<std::mutex> lock(_mu);
    return make_mtl_resource_id(_slots.empty() ? 0ull : _slots[0]);
}
- (MTLResourceID)copyResourceViewsFromPool:(id<MTLResourceViewPool>)sourcePool
                               sourceRange:(NSRange)sourceRange
                          destinationIndex:(NSUInteger)destinationIndex {
    if (![sourcePool isKindOfClass:[SnapMTLTextureViewPool class]]) return make_mtl_resource_id(0ull);
    SnapMTLTextureViewPool* sp = (SnapMTLTextureViewPool*)sourcePool;
    std::scoped_lock lock(_mu, sp->_mu);
    for (NSUInteger k = 0u; k < sourceRange.length; ++k) {
        const NSUInteger si = sourceRange.location + k;
        const NSUInteger di = destinationIndex + k;
        if (si < sp->_slots.size() && di < _slots.size()) _slots[di] = sp->_slots[si];
    }
    return make_mtl_resource_id(destinationIndex < _slots.size() ? _slots[destinationIndex] : 0ull);
}
- (MTLResourceID)setTextureView:(id<MTLTexture>)texture atIndex:(NSUInteger)index {
    const uint64_t rid = texture ? [texture gpuResourceID]._impl : 0ull;
    std::lock_guard<std::mutex> lock(_mu);
    if (index < _slots.size()) _slots[index] = rid;
    return make_mtl_resource_id(rid);
}
- (MTLResourceID)setTextureView:(id<MTLTexture>)texture
                     descriptor:(MTLTextureViewDescriptor*)descriptor
                        atIndex:(NSUInteger)index {
    id<MTLTexture> v = (texture && descriptor) ? [texture newTextureViewWithDescriptor:descriptor] : texture;
    return [self setTextureView:v atIndex:index];
}
- (MTLResourceID)setTextureViewFromBuffer:(id<MTLBuffer>)buffer
                               descriptor:(MTLTextureDescriptor*)descriptor
                                   offset:(NSUInteger)offset
                              bytesPerRow:(NSUInteger)bytesPerRow
                                  atIndex:(NSUInteger)index {
    id<MTLTexture> v = (buffer && descriptor)
                           ? [buffer newTextureWithDescriptor:descriptor offset:offset bytesPerRow:bytesPerRow]
                           : nil;
    return [self setTextureView:v atIndex:index];
}
@end

@class SnapMTL4CommandBuffer;
static uint64_t snap_mach_now_ns() noexcept {
    static mach_timebase_info_data_t tb{};
    static dispatch_once_t once;
    dispatch_once(&once, ^{ mach_timebase_info(&tb); });
    const uint64_t t = mach_absolute_time();
    return tb.denom ? (t * tb.numer / tb.denom) : t;
}

@interface SnapMTL4RenderEncoder : NSObject <MTL4RenderCommandEncoder> {
@public
    SnapMTLRenderEncoder* _inner;
    __weak SnapMTL4CommandBuffer* _parentCB;
}
@property (nullable, copy, atomic) NSString* label;
@end

@implementation SnapMTL4RenderEncoder
@synthesize label = _label;
- (id<MTL4CommandBuffer>)commandBuffer { return (id<MTL4CommandBuffer>)_parentCB; }
- (NSUInteger)tileWidth { return _inner ? [_inner tileWidth] : 32u; }
- (NSUInteger)tileHeight { return _inner ? [_inner tileHeight] : 32u; }
- (void)barrierAfterQueueStages:(MTLStages)a beforeStages:(MTLStages)b visibilityOptions:(MTL4VisibilityOptions)v {
    (void)v; if (_inner) [_inner barrierAfterQueueStages:a beforeStages:b];
}
- (void)barrierAfterStages:(MTLStages)a beforeQueueStages:(MTLStages)b visibilityOptions:(MTL4VisibilityOptions)v {
    (void)v; if (_inner) [_inner barrierAfterQueueStages:a beforeStages:b];
}
- (void)barrierAfterEncoderStages:(MTLStages)a beforeEncoderStages:(MTLStages)b visibilityOptions:(MTL4VisibilityOptions)v {
    (void)a; (void)b; (void)v;
    if (_inner && _inner->_cb && _inner->_cb->_cb) _inner->_cb->_cb->render_memory_barrier();
}
- (void)updateFence:(id<MTLFence>)f afterEncoderStages:(MTLStages)st {
    if (_inner) [_inner updateFence:f afterStages:static_cast<MTLRenderStages>(st)];
}
- (void)waitForFence:(id<MTLFence>)f beforeEncoderStages:(MTLStages)st {
    if (_inner) [_inner waitForFence:f beforeStages:static_cast<MTLRenderStages>(st)];
}
- (void)insertDebugSignpost:(NSString*)s { if (_inner) [_inner insertDebugSignpost:s]; }
- (void)pushDebugGroup:(NSString*)s { if (_inner) [_inner pushDebugGroup:s]; }
- (void)popDebugGroup { if (_inner) [_inner popDebugGroup]; }
- (void)endEncoding { if (_inner) [_inner endEncoding]; }
- (void)setColorAttachmentMap:(MTLLogicalToPhysicalColorAttachmentMap*)m { if (_inner) [_inner setColorAttachmentMap:m]; }
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)p { if (_inner) [_inner setRenderPipelineState:p]; }
- (void)setViewport:(MTLViewport)vp { if (_inner) [_inner setViewport:vp]; }
- (void)setViewports:(const MTLViewport[])vps count:(NSUInteger)c { if (_inner) [_inner setViewports:vps count:c]; }
- (void)setVertexAmplificationCount:(NSUInteger)c viewMappings:(const MTLVertexAmplificationViewMapping*)m {
    if (_inner) [_inner setVertexAmplificationCount:c viewMappings:m];
}
- (void)setCullMode:(MTLCullMode)m { if (_inner) [_inner setCullMode:m]; }
- (void)setDepthClipMode:(MTLDepthClipMode)m { if (_inner) [_inner setDepthClipMode:m]; }
- (void)setDepthBias:(float)b slopeScale:(float)s clamp:(float)c { if (_inner) [_inner setDepthBias:b slopeScale:s clamp:c]; }
- (void)setDepthTestMinBound:(float)mn maxBound:(float)mx { if (_inner) [_inner setDepthTestMinBound:mn maxBound:mx]; }
- (void)setScissorRect:(MTLScissorRect)r { if (_inner) [_inner setScissorRect:r]; }
- (void)setScissorRects:(const MTLScissorRect[])rs count:(NSUInteger)c { if (_inner) [_inner setScissorRects:rs count:c]; }
- (void)setTriangleFillMode:(MTLTriangleFillMode)m { if (_inner) [_inner setTriangleFillMode:m]; }
- (void)setBlendColorRed:(float)r green:(float)g blue:(float)b alpha:(float)a {
    if (_inner) [_inner setBlendColorRed:r green:g blue:b alpha:a];
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)ds { if (_inner) [_inner setDepthStencilState:ds]; }
- (void)setStencilReferenceValue:(uint32_t)v { if (_inner) [_inner setStencilReferenceValue:v]; }
- (void)setStencilFrontReferenceValue:(uint32_t)f backReferenceValue:(uint32_t)b {
    if (_inner) [_inner setStencilFrontReferenceValue:f backReferenceValue:b];
}
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)m offset:(NSUInteger)o {
    if (_inner) [_inner setVisibilityResultMode:m offset:o];
}
- (void)setColorStoreAction:(MTLStoreAction)a atIndex:(NSUInteger)i { if (_inner) [_inner setColorStoreAction:a atIndex:i]; }
- (void)setDepthStoreAction:(MTLStoreAction)a { if (_inner) [_inner setDepthStoreAction:a]; }
- (void)setStencilStoreAction:(MTLStoreAction)a { if (_inner) [_inner setStencilStoreAction:a]; }
- (void)drawPrimitives:(MTLPrimitiveType)pt vertexStart:(NSUInteger)vs vertexCount:(NSUInteger)vc {
    if (_inner) [_inner drawPrimitives:pt vertexStart:vs vertexCount:vc];
}
- (void)drawPrimitives:(MTLPrimitiveType)pt vertexStart:(NSUInteger)vs vertexCount:(NSUInteger)vc instanceCount:(NSUInteger)ic {
    if (_inner) [_inner drawPrimitives:pt vertexStart:vs vertexCount:vc instanceCount:ic];
}
- (void)drawPrimitives:(MTLPrimitiveType)pt vertexStart:(NSUInteger)vs vertexCount:(NSUInteger)vc instanceCount:(NSUInteger)ic baseInstance:(NSUInteger)bi {
    if (_inner) [_inner drawPrimitives:pt vertexStart:vs vertexCount:vc instanceCount:ic baseInstance:bi];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)pt indexCount:(NSUInteger)ic indexType:(MTLIndexType)it indexBuffer:(MTLGPUAddress)ib indexBufferLength:(NSUInteger)len {
    [self drawIndexedPrimitives:pt indexCount:ic indexType:it indexBuffer:ib indexBufferLength:len instanceCount:1u baseVertex:0 baseInstance:0u];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)pt indexCount:(NSUInteger)ic indexType:(MTLIndexType)it indexBuffer:(MTLGPUAddress)ib indexBufferLength:(NSUInteger)len instanceCount:(NSUInteger)inst {
    [self drawIndexedPrimitives:pt indexCount:ic indexType:it indexBuffer:ib indexBufferLength:len instanceCount:inst baseVertex:0 baseInstance:0u];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)pt indexCount:(NSUInteger)ic indexType:(MTLIndexType)it indexBuffer:(MTLGPUAddress)ib indexBufferLength:(NSUInteger)len instanceCount:(NSUInteger)inst baseVertex:(NSInteger)bv baseInstance:(NSUInteger)bi {
    (void)len;
    if (!_inner || !_inner->_cb || !_inner->_cb->_cb || !gDevice || ib == 0u) return;
    if (auto bo = gDevice->lookup_bo_containing_va(ib)) {
        auto sb = std::make_shared<snapmetal::runtime::SnapBuffer>();
        sb->device = gDevice;
        sb->bo = bo;
        sb->offset = ib - bo->gpu_va;
        sb->length = bo->bytes - sb->offset;
        SnapMTLBuffer* mb = [SnapMTLBuffer new];
        mb->_buf = sb;
        [_inner drawIndexedPrimitives:pt indexCount:ic indexType:it indexBuffer:mb indexBufferOffset:0u instanceCount:inst baseVertex:bv baseInstance:bi];
    }
}
- (void)drawPrimitives:(MTLPrimitiveType)pt indirectBuffer:(MTLGPUAddress)ind {
    if (!_inner || !gDevice || ind == 0u) return;
    if (auto bo = gDevice->lookup_bo_containing_va(ind)) {
        auto sb = std::make_shared<snapmetal::runtime::SnapBuffer>();
        sb->device = gDevice; sb->bo = bo; sb->offset = ind - bo->gpu_va; sb->length = bo->bytes - sb->offset;
        SnapMTLBuffer* mb = [SnapMTLBuffer new]; mb->_buf = sb;
        [_inner drawPrimitives:pt indirectBuffer:mb indirectBufferOffset:0u];
    }
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)pt indexType:(MTLIndexType)it indexBuffer:(MTLGPUAddress)ib indexBufferLength:(NSUInteger)len indirectBuffer:(MTLGPUAddress)ind {
    (void)len;
    if (!_inner || !gDevice || ib == 0u || ind == 0u) return;
    auto ibo = gDevice->lookup_bo_containing_va(ib);
    auto nbo = gDevice->lookup_bo_containing_va(ind);
    if (ibo && nbo) {
        auto isb = std::make_shared<snapmetal::runtime::SnapBuffer>();
        isb->device = gDevice; isb->bo = ibo; isb->offset = ib - ibo->gpu_va; isb->length = ibo->bytes - isb->offset;
        auto nsb = std::make_shared<snapmetal::runtime::SnapBuffer>();
        nsb->device = gDevice; nsb->bo = nbo; nsb->offset = ind - nbo->gpu_va; nsb->length = nbo->bytes - nsb->offset;
        SnapMTLBuffer* imb = [SnapMTLBuffer new]; imb->_buf = isb;
        SnapMTLBuffer* nmb = [SnapMTLBuffer new]; nmb->_buf = nsb;
        [_inner drawIndexedPrimitives:pt indexType:it indexBuffer:imb indexBufferOffset:0u indirectBuffer:nmb indirectBufferOffset:0u];
    }
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb withRange:(NSRange)r {
    if (_inner) [_inner executeCommandsInBuffer:icb withRange:r];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb indirectBuffer:(MTLGPUAddress)ind {
    if (!_inner || !gDevice || ind == 0u) return;
    if (auto bo = gDevice->lookup_bo_containing_va(ind)) {
        auto sb = std::make_shared<snapmetal::runtime::SnapBuffer>();
        sb->device = gDevice; sb->bo = bo; sb->offset = ind - bo->gpu_va; sb->length = bo->bytes - sb->offset;
        SnapMTLBuffer* mb = [SnapMTLBuffer new]; mb->_buf = sb;
        [_inner executeCommandsInBuffer:icb indirectBuffer:mb indirectBufferOffset:0u];
    }
}
- (void)setObjectThreadgroupMemoryLength:(NSUInteger)l atIndex:(NSUInteger)i {
    if (_inner) [_inner setObjectThreadgroupMemoryLength:l atIndex:i];
}
- (void)drawMeshThreadgroups:(MTLSize)g threadsPerObjectThreadgroup:(MTLSize)o threadsPerMeshThreadgroup:(MTLSize)m {
    if (_inner) [_inner drawMeshThreadgroups:g threadsPerObjectThreadgroup:o threadsPerMeshThreadgroup:m];
}
- (void)drawMeshThreads:(MTLSize)g threadsPerObjectThreadgroup:(MTLSize)o threadsPerMeshThreadgroup:(MTLSize)m {
    if (_inner) [_inner drawMeshThreads:g threadsPerObjectThreadgroup:o threadsPerMeshThreadgroup:m];
}
- (void)drawMeshThreadgroupsWithIndirectBuffer:(MTLGPUAddress)ind threadsPerObjectThreadgroup:(MTLSize)o threadsPerMeshThreadgroup:(MTLSize)m {
    if (!_inner || !gDevice || ind == 0u) return;
    if (auto bo = gDevice->lookup_bo_containing_va(ind)) {
        auto sb = std::make_shared<snapmetal::runtime::SnapBuffer>();
        sb->device = gDevice; sb->bo = bo; sb->offset = ind - bo->gpu_va; sb->length = bo->bytes - sb->offset;
        SnapMTLBuffer* mb = [SnapMTLBuffer new]; mb->_buf = sb;
        [_inner drawMeshThreadgroupsWithIndirectBuffer:mb indirectBufferOffset:0u threadsPerObjectThreadgroup:o threadsPerMeshThreadgroup:m];
    }
}
- (void)dispatchThreadsPerTile:(MTLSize)t { if (_inner) [_inner dispatchThreadsPerTile:t]; }
- (void)setThreadgroupMemoryLength:(NSUInteger)l offset:(NSUInteger)o atIndex:(NSUInteger)i {
    if (_inner) [_inner setThreadgroupMemoryLength:l offset:o atIndex:i];
}
- (void)setArgumentTable:(id<MTL4ArgumentTable>)argumentTable atStages:(MTLRenderStages)stages {
    if (!_inner || !_inner->_cb || !_inner->_cb->_cb || !gDevice ||
        ![argumentTable isKindOfClass:[SnapMTL4ArgumentTable class]]) return;
    SnapMTL4ArgumentTable* tbl = (SnapMTL4ArgumentTable*)argumentTable;
    auto* ccb = _inner->_cb->_cb.get();
    const bool st_vs = (stages & MTLRenderStageVertex) != 0;
    const bool st_fs = (stages & MTLRenderStageFragment) != 0;
    const bool st_tile = (stages & MTLRenderStageTile) != 0;
    const bool st_obj = (stages & MTLRenderStageObject) != 0;
    const bool st_mesh = (stages & MTLRenderStageMesh) != 0;
    for (uint32_t i = 0u; i < 32u; ++i) {
        if (tbl->_bufAddrs[i] != 0u) {
            if (auto sb = snap_wrap_gpu_va_buffer(tbl->_bufAddrs[i], 0u)) {
                const uint32_t stride = static_cast<uint32_t>(tbl->_bufStrides[i]);
                if (st_vs) ccb->render_set_vertex_buffer(i, sb, 0u, stride);
                if (st_fs) ccb->render_set_fragment_buffer(i, sb, 0u);
                if (st_tile) ccb->render_set_tile_buffer(i, sb, 0u);
                if (st_obj) ccb->render_set_object_buffer(i, sb, 0u);
                if (st_mesh) ccb->render_set_mesh_buffer(i, sb, 0u);
            }
        }
        const uint64_t rid = tbl->_bufResIds[i];
        if (rid != 0u) {
            const auto tag = snapmetal::apple8::resource_id_tag(rid);
            if (tag == snapmetal::apple8::ResourceTag::AccelerationStructure) {
                if (auto as = gDevice->lookup_accel_by_resource_id(rid)) {
                    if (st_vs) ccb->render_set_vertex_acceleration_structure(i, as);
                    if (st_fs) ccb->render_set_fragment_acceleration_structure(i, as);
                }
            } else if (tag == snapmetal::apple8::ResourceTag::VisibleFunctionTable) {
                if (auto vft = gDevice->lookup_vft_by_resource_id(rid)) {
                    if (st_vs) ccb->render_set_vertex_visible_function_table(i, vft);
                    if (st_fs) ccb->render_set_fragment_visible_function_table(i, vft);
                }
            } else if (tag == snapmetal::apple8::ResourceTag::IntersectionFunctionTable) {
                if (auto ift = gDevice->lookup_ift_by_resource_id(rid)) {
                    if (st_vs) ccb->render_set_vertex_intersection_function_table(i, ift);
                    if (st_fs) ccb->render_set_fragment_intersection_function_table(i, ift);
                }
            }
        }
    }
    for (uint32_t i = 0u; i < 128u; ++i) {
        const uint64_t rid = tbl->_texResIds[i];
        if (rid == 0u) continue;
        if (auto tex = gDevice->lookup_texture_by_resource_id(rid)) {
            if (st_vs) ccb->render_set_vertex_texture(i, tex);
            if (st_fs) ccb->render_set_fragment_texture(i, tex);
            if (st_tile) ccb->render_set_tile_texture(i, tex);
            if (st_obj) ccb->render_set_object_texture(i, tex);
            if (st_mesh) ccb->render_set_mesh_texture(i, tex);
        }
    }
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint64_t rid = tbl->_sampResIds[i];
        if (rid == 0u) continue;
        if (auto samp = gDevice->lookup_sampler_by_resource_id(rid)) {
            if (st_vs) ccb->render_set_vertex_sampler(i, samp);
            if (st_fs) ccb->render_set_fragment_sampler(i, samp);
            if (st_tile) ccb->render_set_tile_sampler(i, samp);
            if (st_obj) ccb->render_set_object_sampler(i, samp);
            if (st_mesh) ccb->render_set_mesh_sampler(i, samp);
        }
    }
}
- (void)setFrontFacingWinding:(MTLWinding)w { if (_inner) [_inner setFrontFacingWinding:w]; }
- (void)writeTimestampWithGranularity:(MTL4TimestampGranularity)granularity
                           afterStage:(MTLRenderStages)stage
                             intoHeap:(id<MTL4CounterHeap>)counterHeap
                              atIndex:(NSUInteger)index {
    (void)granularity; (void)stage;
    if ([counterHeap isKindOfClass:[SnapMTL4CounterHeap class]]) {
        SnapMTL4CounterHeap* ch = (SnapMTL4CounterHeap*)counterHeap;
        std::lock_guard<std::mutex> lock(ch->_mu);
        if (ch->_store) ch->_store->write(index, snap_mach_now_ns());
    }
}
@end

@interface SnapMTL4ComputeEncoder : NSObject <MTL4ComputeCommandEncoder> {
@public
    SnapMTLCommandBuffer* _cb;
    BOOL _ended;
}
@property (nullable, copy, atomic) NSString* label;
@end

@implementation SnapMTL4ComputeEncoder
@synthesize label = _label;
- (id<MTL4CommandBuffer>)commandBuffer { return nil; }
- (MTLStages)stages { return MTLStageDispatch | MTLStageBlit | MTLStageAccelerationStructure; }
- (void)barrierAfterQueueStages:(MTLStages)a beforeStages:(MTLStages)b visibilityOptions:(MTL4VisibilityOptions)v {
    (void)a; (void)b; (void)v;
    if (_cb && _cb->_cb) _cb->_cb->compute_memory_barrier();
}
- (void)barrierAfterStages:(MTLStages)a beforeQueueStages:(MTLStages)b visibilityOptions:(MTL4VisibilityOptions)v {
    (void)a; (void)b; (void)v;
    if (_cb && _cb->_cb) _cb->_cb->compute_memory_barrier();
}
- (void)barrierAfterEncoderStages:(MTLStages)a beforeEncoderStages:(MTLStages)b visibilityOptions:(MTL4VisibilityOptions)v {
    (void)a; (void)b; (void)v;
    if (_cb && _cb->_cb) _cb->_cb->compute_memory_barrier();
}
- (void)updateFence:(id<MTLFence>)f afterEncoderStages:(MTLStages)st {
    (void)st;
    if (_cb && _cb->_cb && snap_is_cls((id)f, gClsSnapFence)) {
        _cb->_cb->compute_update_fence(((SnapMTLFence*)f)->_fence);
    }
}
- (void)waitForFence:(id<MTLFence>)f beforeEncoderStages:(MTLStages)st {
    (void)st;
    if (_cb && _cb->_cb && snap_is_cls((id)f, gClsSnapFence)) {
        _cb->_cb->compute_wait_fence(((SnapMTLFence*)f)->_fence);
    }
}
- (void)insertDebugSignpost:(NSString*)s { (void)s; }
- (void)pushDebugGroup:(NSString*)s { (void)s; }
- (void)popDebugGroup {}
- (void)endEncoding {
    if (_ended) return;
    _ended = YES;
    if (_cb && _cb->_cb) (void)_cb->_cb->end_compute_pass();
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
    if (_cb && _cb->_cb && snap_is_cls((id)state, gClsSnapComputePipeline)) {
        _cb->_cb->compute_set_pipeline(((SnapMTLComputePipeline*)state)->_pipe);
    }
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length atIndex:(NSUInteger)index {
    if (_cb && _cb->_cb) {
        _cb->_cb->compute_set_threadgroup_memory_length(static_cast<uint32_t>(length),
                                                        static_cast<uint32_t>(index));
    }
}
- (void)setImageblockWidth:(NSUInteger)width height:(NSUInteger)height {
    if (_cb && _cb->_cb) {
        _cb->_cb->compute_set_imageblock_width_height(static_cast<uint32_t>(width), static_cast<uint32_t>(height));
    }
}
- (void)dispatchThreads:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    if (_cb && _cb->_cb) {
        _cb->_cb->compute_dispatch_threads(static_cast<uint32_t>(g.width), static_cast<uint32_t>(g.height), static_cast<uint32_t>(g.depth),
                                             static_cast<uint32_t>(t.width), static_cast<uint32_t>(t.height), static_cast<uint32_t>(t.depth));
    }
}
- (void)dispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {
    if (_cb && _cb->_cb) {
        _cb->_cb->compute_dispatch(static_cast<uint32_t>(g.width), static_cast<uint32_t>(g.height), static_cast<uint32_t>(g.depth),
                                     static_cast<uint32_t>(t.width), static_cast<uint32_t>(t.height), static_cast<uint32_t>(t.depth));
    }
}
- (void)dispatchThreadgroupsWithIndirectBuffer:(MTLGPUAddress)ind threadsPerThreadgroup:(MTLSize)t {
    if (!_cb || !_cb->_cb || !gDevice || ind == 0u) return;
    if (auto bo = gDevice->lookup_bo_containing_va(ind)) {
        auto sb = std::make_shared<snapmetal::runtime::SnapBuffer>();
        sb->device = gDevice; sb->bo = bo; sb->offset = ind - bo->gpu_va; sb->length = bo->bytes - sb->offset;
        _cb->_cb->compute_dispatch_indirect(sb, 0u, static_cast<uint32_t>(t.width), static_cast<uint32_t>(t.height), static_cast<uint32_t>(t.depth));
    }
}
- (void)dispatchThreadsWithIndirectBuffer:(MTLGPUAddress)ind {
    [self dispatchThreadgroupsWithIndirectBuffer:ind threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb withRange:(NSRange)r {
    if (_cb && _cb->_cb && snap_is_cls((id)icb, gClsSnapIndirectCommandBuffer)) {
        _cb->_cb->compute_execute_commands_in_buffer(((SnapMTLIndirectCommandBuffer*)icb)->_icb, static_cast<uint32_t>(r.location), static_cast<uint32_t>(r.length));
    }
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb indirectBuffer:(MTLGPUAddress)ind {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)icb, gClsSnapIndirectCommandBuffer)) return;
    auto sicb = ((SnapMTLIndirectCommandBuffer*)icb)->_icb;
    if (!sicb) return;
    uint32_t loc = 0u;
    uint32_t len = sicb->size();
    if (auto sb = snap_wrap_gpu_va_buffer(ind, sizeof(MTLIndirectCommandBufferExecutionRange))) {
        if (sb->contents() && sb->length >= sizeof(MTLIndirectCommandBufferExecutionRange)) {
            MTLIndirectCommandBufferExecutionRange r{};
            std::memcpy(&r, sb->contents(), sizeof(r));
            loc = r.location;
            len = r.length;
        }
    }
    _cb->_cb->compute_execute_commands_in_buffer(sicb, loc, len);
}
- (void)copyFromTexture:(id<MTLTexture>)s toTexture:(id<MTLTexture>)d {
    if (_cb && _cb->_cb && snap_is_cls((id)s, gClsSnapTexture) && snap_is_cls((id)d, gClsSnapTexture)) {
        _cb->_cb->blit_copy_texture(((SnapMTLTexture*)s)->_tex, ((SnapMTLTexture*)d)->_tex);
    }
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl toTexture:(id<MTLTexture>)d destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl sliceCount:(NSUInteger)sc levelCount:(NSUInteger)lc {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)s, gClsSnapTexture) || !snap_is_cls((id)d, gClsSnapTexture)) return;
    auto st = ((SnapMTLTexture*)s)->_tex; auto dt = ((SnapMTLTexture*)d)->_tex;
    if (!st || !dt) return;
    for (NSUInteger l = 0u; l < lc; ++l) {
        const uint32_t mw = std::max(1u, st->desc.width >> static_cast<uint32_t>(sl + l));
        const uint32_t mh = std::max(1u, st->desc.height >> static_cast<uint32_t>(sl + l));
        for (NSUInteger si = 0u; si < sc; ++si) {
            _cb->_cb->blit_copy_texture_region(st, static_cast<uint32_t>(ss + si), static_cast<uint32_t>(sl + l), 0u, 0u, mw, mh,
                                               dt, static_cast<uint32_t>(ds + si), static_cast<uint32_t>(dl + l), 0u, 0u);
        }
    }
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl sourceOrigin:(MTLOrigin)so sourceSize:(MTLSize)z toTexture:(id<MTLTexture>)d destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl destinationOrigin:(MTLOrigin)do_ {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)s, gClsSnapTexture) || !snap_is_cls((id)d, gClsSnapTexture)) return;
    _cb->_cb->blit_copy_texture_region(((SnapMTLTexture*)s)->_tex, static_cast<uint32_t>(ss), static_cast<uint32_t>(sl),
                                       static_cast<uint32_t>(so.x), static_cast<uint32_t>(so.y),
                                       static_cast<uint32_t>(z.width), static_cast<uint32_t>(z.height),
                                       ((SnapMTLTexture*)d)->_tex, static_cast<uint32_t>(ds), static_cast<uint32_t>(dl),
                                       static_cast<uint32_t>(do_.x), static_cast<uint32_t>(do_.y));
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl sourceOrigin:(MTLOrigin)so sourceSize:(MTLSize)z toBuffer:(id<MTLBuffer>)d destinationOffset:(NSUInteger)do_ destinationBytesPerRow:(NSUInteger)row destinationBytesPerImage:(NSUInteger)img options:(MTLBlitOption)opt {
    (void)opt;
    if (!_cb || !_cb->_cb || !snap_is_cls((id)s, gClsSnapTexture) || !snap_is_cls((id)d, gClsSnapBuffer)) return;
    _cb->_cb->blit_copy_texture_to_buffer(((SnapMTLTexture*)s)->_tex, static_cast<uint32_t>(ss), static_cast<uint32_t>(sl),
                                          static_cast<uint32_t>(so.x), static_cast<uint32_t>(so.y), static_cast<uint32_t>(so.z),
                                          static_cast<uint32_t>(z.width), static_cast<uint32_t>(z.height), static_cast<uint32_t>(z.depth),
                                          ((SnapMTLBuffer*)d)->_buf, do_, row, img);
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl sourceOrigin:(MTLOrigin)so sourceSize:(MTLSize)z toBuffer:(id<MTLBuffer>)d destinationOffset:(NSUInteger)do_ destinationBytesPerRow:(NSUInteger)row destinationBytesPerImage:(NSUInteger)img {
    [self copyFromTexture:s sourceSlice:ss sourceLevel:sl sourceOrigin:so sourceSize:z toBuffer:d destinationOffset:do_ destinationBytesPerRow:row destinationBytesPerImage:img options:MTLBlitOptionNone];
}
- (void)copyFromBuffer:(id<MTLBuffer>)s sourceOffset:(NSUInteger)so toBuffer:(id<MTLBuffer>)d destinationOffset:(NSUInteger)do_ size:(NSUInteger)sz {
    if (_cb && _cb->_cb && snap_is_cls((id)s, gClsSnapBuffer) && snap_is_cls((id)d, gClsSnapBuffer)) {
        _cb->_cb->blit_copy_buffer(((SnapMTLBuffer*)s)->_buf, so, ((SnapMTLBuffer*)d)->_buf, do_, sz);
    }
}
- (void)copyFromBuffer:(id<MTLBuffer>)s sourceOffset:(NSUInteger)so sourceBytesPerRow:(NSUInteger)row sourceBytesPerImage:(NSUInteger)img sourceSize:(MTLSize)z toTexture:(id<MTLTexture>)d destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl destinationOrigin:(MTLOrigin)do_ options:(MTLBlitOption)opt {
    (void)opt;
    if (!_cb || !_cb->_cb || !snap_is_cls((id)s, gClsSnapBuffer) || !snap_is_cls((id)d, gClsSnapTexture)) return;
    _cb->_cb->blit_copy_buffer_to_texture(((SnapMTLBuffer*)s)->_buf, so, row, img,
                                          static_cast<uint32_t>(z.width), static_cast<uint32_t>(z.height), static_cast<uint32_t>(z.depth),
                                          ((SnapMTLTexture*)d)->_tex, static_cast<uint32_t>(ds), static_cast<uint32_t>(dl),
                                          static_cast<uint32_t>(do_.x), static_cast<uint32_t>(do_.y), static_cast<uint32_t>(do_.z));
}
- (void)copyFromBuffer:(id<MTLBuffer>)s sourceOffset:(NSUInteger)so sourceBytesPerRow:(NSUInteger)row sourceBytesPerImage:(NSUInteger)img sourceSize:(MTLSize)z toTexture:(id<MTLTexture>)d destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl destinationOrigin:(MTLOrigin)do_ {
    [self copyFromBuffer:s sourceOffset:so sourceBytesPerRow:row sourceBytesPerImage:img sourceSize:z toTexture:d destinationSlice:ds destinationLevel:dl destinationOrigin:do_ options:MTLBlitOptionNone];
}
- (void)copyFromTensor:(id<MTLTensor>)st sourceOrigin:(MTLTensorExtents*)so sourceDimensions:(MTLTensorExtents*)sd toTensor:(id<MTLTensor>)dt destinationOrigin:(MTLTensorExtents*)do_ destinationDimensions:(MTLTensorExtents*)dd {
    (void)dd; snap_copy_tensor_cpu(st, so, sd, dt, do_, sd);
}
- (void)copyFromTensor:(id<MTLTensor>)st sourceOrigin:(MTLTensorExtents*)so sourceDimensions:(MTLTensorExtents*)sd sourcePlane:(MTLTensorPlaneType)sp toTensor:(id<MTLTensor>)dt destinationOrigin:(MTLTensorExtents*)do_ destinationDimensions:(MTLTensorExtents*)dd destinationPlane:(MTLTensorPlaneType)dp {
    if (sp != MTLTensorPlaneTypeData || dp != MTLTensorPlaneTypeData) return;
    (void)dd; snap_copy_tensor_cpu(st, so, sd, dt, do_, sd);
}
- (void)generateMipmapsForTexture:(id<MTLTexture>)t {
    if (_cb && _cb->_cb && snap_is_cls((id)t, gClsSnapTexture)) _cb->_cb->blit_generate_mipmaps(((SnapMTLTexture*)t)->_tex);
}
- (void)fillBuffer:(id<MTLBuffer>)buffer range:(NSRange)range value:(uint8_t)value {
    if (!snap_is_cls((id)buffer, gClsSnapBuffer) || range.length == 0) return;
    auto sb = ((SnapMTLBuffer*)buffer)->_buf;
    if (!sb || !sb->contents() || range.location >= sb->length) return;
    const size_t n = std::min<size_t>(range.length, static_cast<size_t>(sb->length - range.location));
    std::memset(static_cast<uint8_t*>(sb->contents()) + range.location, value, n);
    [(SnapMTLBuffer*)buffer snapDidModifyRange:NSMakeRange(range.location, n)];
}
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)t { (void)t; }
- (void)optimizeContentsForGPUAccess:(id<MTLTexture>)t slice:(NSUInteger)s level:(NSUInteger)l { (void)t; (void)s; (void)l; }
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)t { (void)t; }
- (void)optimizeContentsForCPUAccess:(id<MTLTexture>)t slice:(NSUInteger)s level:(NSUInteger)l { (void)t; (void)s; (void)l; }
- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)b withRange:(NSRange)r {
    if (_cb && _cb->_cb && snap_is_cls((id)b, gClsSnapIndirectCommandBuffer)) {
        _cb->_cb->blit_reset_commands_in_buffer(((SnapMTLIndirectCommandBuffer*)b)->_icb, static_cast<uint32_t>(r.location), static_cast<uint32_t>(r.length));
    }
}
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)s sourceRange:(NSRange)sr destination:(id<MTLIndirectCommandBuffer>)d destinationIndex:(NSUInteger)di {
    if (_cb && _cb->_cb && snap_is_cls((id)s, gClsSnapIndirectCommandBuffer) && snap_is_cls((id)d, gClsSnapIndirectCommandBuffer)) {
        _cb->_cb->blit_copy_commands_in_buffer(
            ((SnapMTLIndirectCommandBuffer*)s)->_icb, static_cast<uint32_t>(sr.location),
            ((SnapMTLIndirectCommandBuffer*)d)->_icb, static_cast<uint32_t>(di),
            static_cast<uint32_t>(sr.length));
    }
}
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)b withRange:(NSRange)r { (void)b; (void)r; }
- (void)setArgumentTable:(id<MTL4ArgumentTable>)argumentTable {
    if (!_cb || !_cb->_cb || !gDevice || ![argumentTable isKindOfClass:[SnapMTL4ArgumentTable class]]) return;
    SnapMTL4ArgumentTable* tbl = (SnapMTL4ArgumentTable*)argumentTable;
    auto* ccb = _cb->_cb.get();
    for (uint32_t i = 0u; i < 32u; ++i) {
        if (tbl->_bufAddrs[i] != 0u) {
            if (auto sb = snap_wrap_gpu_va_buffer(tbl->_bufAddrs[i], 0u)) {
                ccb->compute_set_buffer(i, sb, 0u);
            }
        }
        const uint64_t rid = tbl->_bufResIds[i];
        if (rid != 0u) {
            const auto tag = snapmetal::apple8::resource_id_tag(rid);
            if (tag == snapmetal::apple8::ResourceTag::AccelerationStructure) {
                if (auto as = gDevice->lookup_accel_by_resource_id(rid)) {
                    ccb->compute_set_acceleration_structure(i, as);
                }
            } else if (tag == snapmetal::apple8::ResourceTag::VisibleFunctionTable) {
                if (auto vft = gDevice->lookup_vft_by_resource_id(rid)) {
                    ccb->compute_set_visible_function_table(i, vft);
                }
            } else if (tag == snapmetal::apple8::ResourceTag::IntersectionFunctionTable) {
                if (auto ift = gDevice->lookup_ift_by_resource_id(rid)) {
                    ccb->compute_set_intersection_function_table(i, ift);
                }
            }
        }
    }
    for (uint32_t i = 0u; i < 128u; ++i) {
        const uint64_t rid = tbl->_texResIds[i];
        if (rid == 0u) continue;
        if (auto tex = gDevice->lookup_texture_by_resource_id(rid)) {
            ccb->compute_set_texture(i, tex);
        }
    }
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint64_t rid = tbl->_sampResIds[i];
        if (rid == 0u) continue;
        if (auto samp = gDevice->lookup_sampler_by_resource_id(rid)) {
            ccb->compute_set_sampler(i, samp);
        }
    }
}
- (void)buildAccelerationStructure:(id<MTLAccelerationStructure>)as descriptor:(MTL4AccelerationStructureDescriptor*)d scratchBuffer:(MTL4BufferRange)sb {
    if (!_cb || !_cb->_cb || !d || !snap_is_cls((id)as, gClsSnapAccelerationStructure)) return;
    auto dst_as = ((SnapMTLAccelerationStructure*)as)->_as;
    auto scratch = snap_wrap_gpu_va_buffer(sb.bufferAddress, sb.length);
    if ([d isKindOfClass:[MTL4PrimitiveAccelerationStructureDescriptor class]]) {
        const auto bd = build_blas_desc_from_mtl4((MTL4PrimitiveAccelerationStructureDescriptor*)d);
        (void)_cb->_cb->accel_build_blas(dst_as, bd, scratch, 0u);
    } else if ([d isKindOfClass:[MTL4InstanceAccelerationStructureDescriptor class]]) {
        const auto td = build_tlas_desc_from_mtl4((MTL4InstanceAccelerationStructureDescriptor*)d);
        (void)_cb->_cb->accel_build_tlas(dst_as, td, scratch, 0u);
    } else if ([d isKindOfClass:[MTL4IndirectInstanceAccelerationStructureDescriptor class]]) {
        const auto td = build_indirect_tlas_desc_from_mtl4((MTL4IndirectInstanceAccelerationStructureDescriptor*)d);
        (void)_cb->_cb->accel_build_tlas(dst_as, td, scratch, 0u);
    }
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)s descriptor:(MTL4AccelerationStructureDescriptor*)d destination:(id<MTLAccelerationStructure>)dst scratchBuffer:(MTL4BufferRange)sb {
    [self refitAccelerationStructure:s
                          descriptor:d
                         destination:dst
                       scratchBuffer:sb
                             options:(MTLAccelerationStructureRefitOptionVertexData |
                                      MTLAccelerationStructureRefitOptionPerPrimitiveData)];
}
- (void)refitAccelerationStructure:(id<MTLAccelerationStructure>)s descriptor:(MTL4AccelerationStructureDescriptor*)d destination:(id<MTLAccelerationStructure>)dst scratchBuffer:(MTL4BufferRange)sb options:(MTLAccelerationStructureRefitOptions)o {
    (void)o;
    if (!_cb || !_cb->_cb || !d || !snap_is_cls((id)s, gClsSnapAccelerationStructure)) return;
    auto src_as = ((SnapMTLAccelerationStructure*)s)->_as;
    auto dst_as = (dst && snap_is_cls((id)dst, gClsSnapAccelerationStructure))
                      ? ((SnapMTLAccelerationStructure*)dst)->_as
                      : src_as;
    auto scratch = snap_wrap_gpu_va_buffer(sb.bufferAddress, sb.length);
    if ([d isKindOfClass:[MTL4PrimitiveAccelerationStructureDescriptor class]]) {
        const auto bd = build_blas_desc_from_mtl4((MTL4PrimitiveAccelerationStructureDescriptor*)d);
        (void)_cb->_cb->accel_refit_blas(src_as, dst_as, bd, scratch, 0u);
    } else if ([d isKindOfClass:[MTL4InstanceAccelerationStructureDescriptor class]]) {
        const auto td = build_tlas_desc_from_mtl4((MTL4InstanceAccelerationStructureDescriptor*)d);
        (void)_cb->_cb->accel_build_tlas(dst_as, td, scratch, 0u);
    } else if ([d isKindOfClass:[MTL4IndirectInstanceAccelerationStructureDescriptor class]]) {
        const auto td = build_indirect_tlas_desc_from_mtl4((MTL4IndirectInstanceAccelerationStructureDescriptor*)d);
        (void)_cb->_cb->accel_build_tlas(dst_as, td, scratch, 0u);
    }
}
- (void)copyAccelerationStructure:(id<MTLAccelerationStructure>)s toAccelerationStructure:(id<MTLAccelerationStructure>)d {
    if (_cb && _cb->_cb && snap_is_cls((id)s, gClsSnapAccelerationStructure) && snap_is_cls((id)d, gClsSnapAccelerationStructure)) {
        (void)_cb->_cb->accel_copy(((SnapMTLAccelerationStructure*)s)->_as,
                                   ((SnapMTLAccelerationStructure*)d)->_as);
    }
}
- (void)writeCompactedAccelerationStructureSize:(id<MTLAccelerationStructure>)as toBuffer:(MTL4BufferRange)buf {
    if (!_cb || !_cb->_cb || !snap_is_cls((id)as, gClsSnapAccelerationStructure) ||
        buf.bufferAddress == 0u) {
        return;
    }
    auto src_as = ((SnapMTLAccelerationStructure*)as)->_as;
    auto dst_buf = snap_wrap_gpu_va_buffer(buf.bufferAddress, buf.length);
    if (!src_as || !dst_buf) return;
    (void)_cb->_cb->accel_write_compacted_size(src_as, dst_buf, 0u);
}
- (void)copyAndCompactAccelerationStructure:(id<MTLAccelerationStructure>)s toAccelerationStructure:(id<MTLAccelerationStructure>)d {
    if (_cb && _cb->_cb && snap_is_cls((id)s, gClsSnapAccelerationStructure) && snap_is_cls((id)d, gClsSnapAccelerationStructure)) {
        (void)_cb->_cb->accel_copy_and_compact(((SnapMTLAccelerationStructure*)s)->_as,
                                               ((SnapMTLAccelerationStructure*)d)->_as);
    }
}
- (void)writeTimestampWithGranularity:(MTL4TimestampGranularity)granularity intoHeap:(id<MTL4CounterHeap>)counterHeap atIndex:(NSUInteger)index {
    (void)granularity;
    if ([counterHeap isKindOfClass:[SnapMTL4CounterHeap class]]) {
        SnapMTL4CounterHeap* ch = (SnapMTL4CounterHeap*)counterHeap;
        std::lock_guard<std::mutex> lock(ch->_mu);
        if (ch->_store) ch->_store->write(index, snap_mach_now_ns());
    }
}
@end

@interface SnapMTL4CommandBuffer : NSObject <MTL4CommandBuffer> {
@public
    SnapMTLCommandBuffer* _inner;
    SnapMTL4CommandAllocator* _allocator;
    NSMutableArray<SnapMTLResidencySet*>* _residencySets;
    BOOL _recording;
}
@property (nullable, copy, atomic) NSString* label;
@end

@implementation SnapMTL4CommandBuffer
@synthesize label = _label;
- (id<MTLDevice>)device { return gDeviceObject; }
- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)allocator {
    _allocator = [allocator isKindOfClass:[SnapMTL4CommandAllocator class]]
                     ? (SnapMTL4CommandAllocator*)allocator
                     : nil;
    _residencySets = [NSMutableArray array];
    _recording = YES;
}
- (void)beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)allocator
                                options:(MTL4CommandBufferOptions*)options {
    (void)options;
    [self beginCommandBufferWithAllocator:allocator];
}
- (void)endCommandBuffer { _recording = NO; }
- (nullable id<MTL4RenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor*)d {
    if (!d || !_inner) return nil;
    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    for (NSUInteger i = 0u; i < 8u; ++i) {
        rpd.colorAttachments[i] = d.colorAttachments[i];
    }
    rpd.depthAttachment = d.depthAttachment;
    rpd.stencilAttachment = d.stencilAttachment;
    rpd.renderTargetArrayLength = d.renderTargetArrayLength;
    rpd.renderTargetWidth = d.renderTargetWidth;
    rpd.renderTargetHeight = d.renderTargetHeight;
    rpd.rasterizationRateMap = d.rasterizationRateMap;
    rpd.visibilityResultBuffer = d.visibilityResultBuffer;
    rpd.defaultRasterSampleCount = d.defaultRasterSampleCount;
    id<MTLRenderCommandEncoder> re = [_inner renderCommandEncoderWithDescriptor:rpd];
    if (![re isKindOfClass:[SnapMTLRenderEncoder class]]) return nil;
    SnapMTL4RenderEncoder* enc = [SnapMTL4RenderEncoder new];
    enc->_inner = (SnapMTLRenderEncoder*)re;
    enc->_parentCB = self;
    return (id<MTL4RenderCommandEncoder>)enc;
}
- (nullable id<MTL4RenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTL4RenderPassDescriptor*)d
                                                                    options:(MTL4RenderEncoderOptions)options {
    (void)options;
    return [self renderCommandEncoderWithDescriptor:d];
}
- (nullable id<MTL4ComputeCommandEncoder>)computeCommandEncoder {
    if (!_inner || !_inner->_cb || !_inner->_cb->begin_compute_pass()) return nil;
    SnapMTL4ComputeEncoder* enc = [SnapMTL4ComputeEncoder new];
    enc->_cb = _inner;
    return (id<MTL4ComputeCommandEncoder>)enc;
}
- (nullable id<MTL4MachineLearningCommandEncoder>)machineLearningCommandEncoder {
    // Honest: no ML command encoder backend exists on Adreno 750.
    return nil;
}
- (void)useResidencySet:(id<MTLResidencySet>)rs {
    if (!_residencySets) _residencySets = [NSMutableArray array];
    if (snap_is_cls((id)rs, gClsSnapResidencySet)) {
        [_residencySets addObject:(SnapMTLResidencySet*)rs];
        if (_inner) [_inner useResidencySet:rs];
    }
}
- (void)useResidencySets:(const id<MTLResidencySet> _Nonnull[])rss count:(NSUInteger)c {
    for (NSUInteger i = 0u; i < c; ++i) [self useResidencySet:rss[i]];
}
- (void)pushDebugGroup:(NSString*)s { (void)s; }
- (void)popDebugGroup {}
- (void)writeTimestampIntoHeap:(id<MTL4CounterHeap>)counterHeap atIndex:(NSUInteger)index {
    if ([counterHeap isKindOfClass:[SnapMTL4CounterHeap class]]) {
        SnapMTL4CounterHeap* ch = (SnapMTL4CounterHeap*)counterHeap;
        std::lock_guard<std::mutex> lock(ch->_mu);
        if (ch->_store) ch->_store->write(index, snap_mach_now_ns());
    }
}
- (void)resolveCounterHeap:(id<MTL4CounterHeap>)counterHeap
                 withRange:(NSRange)range
                intoBuffer:(MTL4BufferRange)bufferRange
                 waitFence:(id<MTLFence>)fenceToWait
               updateFence:(id<MTLFence>)fenceToUpdate {
    (void)fenceToWait; (void)fenceToUpdate;
    if (!gDevice || ![counterHeap isKindOfClass:[SnapMTL4CounterHeap class]] ||
        bufferRange.bufferAddress == 0u) return;
    NSData* resolved = [counterHeap resolveCounterRange:range];
    if (!resolved || resolved.length == 0u) return;
    if (auto bo = gDevice->lookup_bo_containing_va(bufferRange.bufferAddress)) {
        const uint64_t off = bufferRange.bufferAddress - bo->gpu_va;
        if (off < bo->bytes && bo->cpu()) {
            const size_t n = std::min<size_t>(resolved.length, static_cast<size_t>(bo->bytes - off));
            std::memcpy(static_cast<uint8_t*>(bo->cpu()) + off, resolved.bytes, n);
        }
    }
}
@end

@interface SnapMTL4CommandQueue : NSObject <MTL4CommandQueue> {
@public
    SnapMTLCommandQueue* _inner;
    NSString* _label;
    dispatch_queue_t _feedbackQueue;
}
@end
@implementation SnapMTL4CommandQueue
- (id<MTLDevice>)device { return gDeviceObject; }
- (NSString*)label { return _label; }
- (void)commit:(const id<MTL4CommandBuffer> _Nonnull[])commandBuffers count:(NSUInteger)count {
    if (!_inner) return;
    for (NSUInteger i = 0u; i < count; ++i) {
        if ([commandBuffers[i] isKindOfClass:[SnapMTL4CommandBuffer class]]) {
            SnapMTL4CommandBuffer* c4 = (SnapMTL4CommandBuffer*)commandBuffers[i];
            if (c4->_inner) {
                for (SnapMTLResidencySet* rs in c4->_residencySets) {
                    if (rs) [c4->_inner useResidencySet:(id<MTLResidencySet>)rs];
                }
                if (c4->_inner->_cb && _inner->_q) {
                    c4->_inner->_cb->rebind_queue(_inner->_q);
                }
                c4->_inner->_queue = _inner;
                [c4->_inner commit];
                c4->_inner = [_inner commandBuffer];
            }
        }
    }
}
- (void)commit:(const id<MTL4CommandBuffer> _Nonnull[])commandBuffers
         count:(NSUInteger)count
       options:(MTL4CommitOptions*)options {
    const CFTimeInterval t0 = static_cast<CFTimeInterval>(snap_mach_now_ns()) * 1e-9;
    [self commit:commandBuffers count:count];
    const CFTimeInterval t1 = static_cast<CFTimeInterval>(snap_mach_now_ns()) * 1e-9;
    (void)options;
    // Note: MTL4CommitOptions does not expose registered feedback blocks via public getter;
    // feedback delivery on completion is wired when private accessor exists.
    (void)t0; (void)t1;
}
- (void)signalEvent:(id<MTLEvent>)event value:(uint64_t)value {
    id<MTLCommandBuffer> cb = [_inner commandBuffer];
    [cb encodeSignalEvent:event value:value];
    [cb commit];
}
- (void)waitForEvent:(id<MTLEvent>)event value:(uint64_t)value {
    id<MTLCommandBuffer> cb = [_inner commandBuffer];
    [cb encodeWaitForEvent:event value:value];
    [cb commit];
}
- (void)signalDrawable:(id<MTLDrawable>)drawable {
    if (!drawable) return;
    id<MTLCommandBuffer> cb = [_inner commandBuffer];
    [cb presentDrawable:drawable];
    [cb commit];
}
- (void)waitForDrawable:(id<MTLDrawable>)drawable { (void)drawable; }
- (void)addResidencySet:(id<MTLResidencySet>)rs { if (_inner) [_inner addResidencySet:rs]; }
- (void)addResidencySets:(const id<MTLResidencySet> _Nonnull[])rss count:(NSUInteger)c {
    if (_inner) [_inner addResidencySets:rss count:c];
}
- (void)removeResidencySet:(id<MTLResidencySet>)rs { if (_inner) [_inner removeResidencySet:rs]; }
- (void)removeResidencySets:(const id<MTLResidencySet> _Nonnull[])rss count:(NSUInteger)c {
    if (_inner) [_inner removeResidencySets:rss count:c];
}
- (void)updateTextureMappings:(id<MTLTexture>)texture heap:(id<MTLHeap>)heap operations:(const MTL4UpdateSparseTextureMappingOperation[])ops count:(NSUInteger)c {
    (void)texture; (void)heap; (void)ops; (void)c;
    // Placement sparse requires kernel multi-VA page aliasing (not implemented).
}
- (void)copyTextureMappingsFromTexture:(id<MTLTexture>)s toTexture:(id<MTLTexture>)d operations:(const MTL4CopySparseTextureMappingOperation[])ops count:(NSUInteger)c {
    (void)s; (void)d; (void)ops; (void)c;
}
- (void)updateBufferMappings:(id<MTLBuffer>)buffer heap:(id<MTLHeap>)heap operations:(const MTL4UpdateSparseBufferMappingOperation[])ops count:(NSUInteger)c {
    (void)buffer; (void)heap; (void)ops; (void)c;
}
- (void)copyBufferMappingsFromBuffer:(id<MTLBuffer>)s toBuffer:(id<MTLBuffer>)d operations:(const MTL4CopySparseBufferMappingOperation[])ops count:(NSUInteger)c {
    (void)s; (void)d; (void)ops; (void)c;
}
@end

@interface SnapMTL4CompilerTask : NSObject <MTL4CompilerTask> {
@public
    id<MTL4Compiler> _compiler;
    std::atomic<MTL4CompilerTaskStatus> _status;
    dispatch_group_t _group;
}
@end
@implementation SnapMTL4CompilerTask
- (id<MTL4Compiler>)compiler { return _compiler; }
- (MTL4CompilerTaskStatus)status { return _status.load(std::memory_order_acquire); }
- (void)waitUntilCompleted {
    if (_group) dispatch_group_wait(_group, DISPATCH_TIME_FOREVER);
}
@end

static id<MTLFunction> snap_resolve_mtl4_function_desc(MTL4FunctionDescriptor* fd, NSError** error) {
    if (!fd) return nil;
    if ([fd isKindOfClass:[MTL4LibraryFunctionDescriptor class]]) {
        MTL4LibraryFunctionDescriptor* lfd = (MTL4LibraryFunctionDescriptor*)fd;
        if (!lfd.library || !lfd.name) return nil;
        return [lfd.library newFunctionWithName:lfd.name];
    }
    if ([fd isKindOfClass:[MTL4SpecializedFunctionDescriptor class]]) {
        MTL4SpecializedFunctionDescriptor* sfd = (MTL4SpecializedFunctionDescriptor*)fd;
        if ([sfd.functionDescriptor isKindOfClass:[MTL4LibraryFunctionDescriptor class]]) {
            MTL4LibraryFunctionDescriptor* lfd = (MTL4LibraryFunctionDescriptor*)sfd.functionDescriptor;
            if (!lfd.library || !lfd.name) return nil;
            return [lfd.library newFunctionWithName:lfd.name constantValues:sfd.constantValues error:error];
        }
    }
    if (error) *error = make_mtl_error(@"Unsupported MTL4FunctionDescriptor subclass");
    return nil;
}

@interface SnapMTL4Compiler : NSObject <MTL4Compiler> {
@public
    NSString* _label;
    id<MTL4PipelineDataSetSerializer> _serializer;
}
@end
@implementation SnapMTL4Compiler
- (id<MTLDevice>)device { return gDeviceObject; }
- (NSString*)label { return _label; }
- (id<MTL4PipelineDataSetSerializer>)pipelineDataSetSerializer { return _serializer; }
- (nullable id<MTLLibrary>)newLibraryWithDescriptor:(MTL4LibraryDescriptor*)d error:(NSError**)error {
    if (!d || !d.source) {
        if (error) *error = make_mtl_error(@"MTL4LibraryDescriptor source is nil");
        return nil;
    }
    return [(id<MTLDevice>)gDeviceObject newLibraryWithSource:d.source options:d.options error:error];
}
- (nullable id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)lib error:(NSError**)error {
    return [(id<MTLDevice>)gDeviceObject newDynamicLibrary:lib error:error];
}
- (nullable id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL*)url error:(NSError**)error {
    return [(id<MTLDevice>)gDeviceObject newDynamicLibraryWithURL:url error:error];
}
- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor*)d
                                                          compilerTaskOptions:(MTL4CompilerTaskOptions*)opts
                                                                        error:(NSError**)error {
    (void)opts;
    if (!d) { if (error) *error = make_mtl_error(@"nil MTL4ComputePipelineDescriptor"); return nil; }
    id<MTLFunction> fn = snap_resolve_mtl4_function_desc(d.computeFunctionDescriptor, error);
    if (!fn) return nil;
    MTLComputePipelineDescriptor* cpd = [MTLComputePipelineDescriptor new];
    cpd.computeFunction = fn;
    cpd.threadGroupSizeIsMultipleOfThreadExecutionWidth = d.threadGroupSizeIsMultipleOfThreadExecutionWidth;
    cpd.maxTotalThreadsPerThreadgroup = d.maxTotalThreadsPerThreadgroup;
    cpd.supportIndirectCommandBuffers = (d.supportIndirectCommandBuffers == MTL4IndirectCommandBufferSupportStateEnabled);
    id<MTLComputePipelineState> pso =
        [(id<MTLDevice>)gDeviceObject newComputePipelineStateWithDescriptor:cpd options:MTLPipelineOptionNone reflection:nil error:error];
    if (pso && [(id)_serializer isKindOfClass:[SnapMTL4PipelineDataSetSerializer class]]) {
        SnapMTL4PipelineDataSetSerializer* ser = (SnapMTL4PipelineDataSetSerializer*)_serializer;
        const std::string fn_name = (fn.name && fn.name.UTF8String) ? fn.name.UTF8String : "";
        [ser snapRecordScriptEntry:"{\"kind\":\"compute\",\"function\":\"" + snap_json_escape(fn_name) + "\"}"];
        if ((ser->_config & MTL4PipelineDataSetSerializerConfigurationCaptureBinaries) &&
            ser->_ba && gDevice && [(id)fn isKindOfClass:[SnapMTLFunction class]]) {
            std::string berr;
            (void)ser->_ba->add_compute_pipeline(((SnapMTLFunction*)fn)->_fn, {}, &berr, {});
        }
    }
    return pso;
}
- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor*)d
                                                     dynamicLinkingDescriptor:(MTL4PipelineStageDynamicLinkingDescriptor*)dl
                                                          compilerTaskOptions:(MTL4CompilerTaskOptions*)opts
                                                                        error:(NSError**)error {
    (void)dl;
    return [self newComputePipelineStateWithDescriptor:d compilerTaskOptions:opts error:error];
}
- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor*)d
                                                        compilerTaskOptions:(MTL4CompilerTaskOptions*)opts
                                                                      error:(NSError**)error {
    (void)opts;
    if (!d) { if (error) *error = make_mtl_error(@"nil MTL4PipelineDescriptor"); return nil; }
    if ([d isKindOfClass:[MTL4RenderPipelineDescriptor class]]) {
        MTL4RenderPipelineDescriptor* rd = (MTL4RenderPipelineDescriptor*)d;
        MTLRenderPipelineDescriptor* rpd = [MTLRenderPipelineDescriptor new];
        rpd.vertexFunction = snap_resolve_mtl4_function_desc(rd.vertexFunctionDescriptor, error);
        if (rd.fragmentFunctionDescriptor) {
            rpd.fragmentFunction = snap_resolve_mtl4_function_desc(rd.fragmentFunctionDescriptor, error);
        }
        rpd.vertexDescriptor = rd.vertexDescriptor;
        rpd.rasterSampleCount = rd.rasterSampleCount ? rd.rasterSampleCount : 1u;
        rpd.rasterizationEnabled = rd.rasterizationEnabled;
        for (NSUInteger i = 0u; i < 8u; ++i) {
            MTL4RenderPipelineColorAttachmentDescriptor* ca = rd.colorAttachments[i];
            if (ca && ca.pixelFormat != MTLPixelFormatInvalid) {
                rpd.colorAttachments[i].pixelFormat = ca.pixelFormat;
                rpd.colorAttachments[i].blendingEnabled = (ca.blendingState == MTL4BlendStateEnabled);
                rpd.colorAttachments[i].sourceRGBBlendFactor = ca.sourceRGBBlendFactor;
                rpd.colorAttachments[i].destinationRGBBlendFactor = ca.destinationRGBBlendFactor;
                rpd.colorAttachments[i].rgbBlendOperation = ca.rgbBlendOperation;
                rpd.colorAttachments[i].sourceAlphaBlendFactor = ca.sourceAlphaBlendFactor;
                rpd.colorAttachments[i].destinationAlphaBlendFactor = ca.destinationAlphaBlendFactor;
                rpd.colorAttachments[i].alphaBlendOperation = ca.alphaBlendOperation;
                rpd.colorAttachments[i].writeMask = ca.writeMask;
            }
        }
        id<MTLRenderPipelineState> pso =
            [(id<MTLDevice>)gDeviceObject newRenderPipelineStateWithDescriptor:rpd error:error];
        if (pso && [(id)_serializer isKindOfClass:[SnapMTL4PipelineDataSetSerializer class]]) {
            SnapMTL4PipelineDataSetSerializer* ser = (SnapMTL4PipelineDataSetSerializer*)_serializer;
            const std::string vn = (rpd.vertexFunction.name && rpd.vertexFunction.name.UTF8String)
                                       ? rpd.vertexFunction.name.UTF8String
                                       : "";
            const std::string fn = (rpd.fragmentFunction.name && rpd.fragmentFunction.name.UTF8String)
                                       ? rpd.fragmentFunction.name.UTF8String
                                       : "";
            [ser snapRecordScriptEntry:"{\"kind\":\"render\",\"vertex\":\"" + snap_json_escape(vn) +
                                       "\",\"fragment\":\"" + snap_json_escape(fn) + "\"}"];
            snapmetal::runtime::SnapRenderPipelineDesc spd{};
            if ((ser->_config & MTL4PipelineDataSetSerializerConfigurationCaptureBinaries) &&
                ser->_ba && build_render_pipeline_desc(rpd, spd)) {
                std::string berr;
                (void)ser->_ba->add_render_pipeline(spd, &berr);
            }
        }
        return pso;
    }
    if (error) *error = make_mtl_error(@"Unsupported MTL4PipelineDescriptor subclass");
    return nil;
}
- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor*)d
                                                   dynamicLinkingDescriptor:(MTL4RenderPipelineDynamicLinkingDescriptor*)dl
                                                        compilerTaskOptions:(MTL4CompilerTaskOptions*)opts
                                                                      error:(NSError**)error {
    (void)dl;
    return [self newRenderPipelineStateWithDescriptor:d compilerTaskOptions:opts error:error];
}
- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateBySpecializationWithDescriptor:(MTL4PipelineDescriptor*)d
                                                                                   pipeline:(id<MTLRenderPipelineState>)p
                                                                                      error:(NSError**)error {
    (void)p;
    return [self newRenderPipelineStateWithDescriptor:d compilerTaskOptions:nil error:error];
}
- (nullable id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor*)d
                                               compilerTaskOptions:(MTL4CompilerTaskOptions*)opts
                                                             error:(NSError**)error {
    (void)opts;
    if (!d) { if (error) *error = make_mtl_error(@"nil MTL4BinaryFunctionDescriptor"); return nil; }
    id<MTLFunction> fn = snap_resolve_mtl4_function_desc(d.functionDescriptor, error);
    if (!fn) return nil;
    SnapMTL4BinaryFunction* bf = [SnapMTL4BinaryFunction new];
    bf->_name = [d.name copy];
    bf->_ftype = fn.functionType;
    if ([fn isKindOfClass:[SnapMTLFunction class]]) bf->_snapFn = (SnapMTLFunction*)fn;
    if ([(id)_serializer isKindOfClass:[SnapMTL4PipelineDataSetSerializer class]]) {
        SnapMTL4PipelineDataSetSerializer* ser = (SnapMTL4PipelineDataSetSerializer*)_serializer;
        const std::string nm = (d.name && d.name.UTF8String) ? d.name.UTF8String : "";
        [ser snapRecordScriptEntry:"{\"kind\":\"binary_function\",\"name\":\"" + snap_json_escape(nm) + "\"}"];
        if ((ser->_config & MTL4PipelineDataSetSerializerConfigurationCaptureBinaries) &&
            ser->_ba && gDevice && bf->_snapFn && bf->_snapFn->_fn) {
            std::string berr;
            (void)gDevice->compile_and_archive_shader(
                bf->_snapFn->_fn, bf->_snapFn->_fn->stage, {}, {}, &ser->_ba->store, &berr);
        }
    }
    return (id<MTL4BinaryFunction>)bf;
}
- (id<MTL4CompilerTask>)_runAsync:(void (^)(void))work {
    SnapMTL4CompilerTask* task = [SnapMTL4CompilerTask new];
    task->_compiler = self;
    task->_status.store(MTL4CompilerTaskStatusScheduled, std::memory_order_release);
    task->_group = dispatch_group_create();
    dispatch_group_enter(task->_group);
    dispatch_async(snapmetal_compile_queue(), ^{
        task->_status.store(MTL4CompilerTaskStatusCompiling, std::memory_order_release);
        work();
        task->_status.store(MTL4CompilerTaskStatusFinished, std::memory_order_release);
        dispatch_group_leave(task->_group);
    });
    return task;
}
- (id<MTL4CompilerTask>)newLibraryWithDescriptor:(MTL4LibraryDescriptor*)d completionHandler:(MTLNewLibraryCompletionHandler)h {
    return [self _runAsync:^{ NSError* e = nil; id<MTLLibrary> r = [self newLibraryWithDescriptor:d error:&e]; if (h) h(r, e); }];
}
- (id<MTL4CompilerTask>)newDynamicLibrary:(id<MTLLibrary>)l completionHandler:(MTLNewDynamicLibraryCompletionHandler)h {
    return [self _runAsync:^{ NSError* e = nil; id<MTLDynamicLibrary> r = [self newDynamicLibrary:l error:&e]; if (h) h(r, e); }];
}
- (id<MTL4CompilerTask>)newDynamicLibraryWithURL:(NSURL*)u completionHandler:(MTLNewDynamicLibraryCompletionHandler)h {
    return [self _runAsync:^{ NSError* e = nil; id<MTLDynamicLibrary> r = [self newDynamicLibraryWithURL:u error:&e]; if (h) h(r, e); }];
}
- (id<MTL4CompilerTask>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor*)d compilerTaskOptions:(MTL4CompilerTaskOptions*)o completionHandler:(MTLNewComputePipelineStateCompletionHandler)h {
    return [self _runAsync:^{ NSError* e = nil; id<MTLComputePipelineState> r = [self newComputePipelineStateWithDescriptor:d compilerTaskOptions:o error:&e]; if (h) h(r, e); }];
}
- (id<MTL4CompilerTask>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor*)d dynamicLinkingDescriptor:(MTL4PipelineStageDynamicLinkingDescriptor*)dl compilerTaskOptions:(MTL4CompilerTaskOptions*)o completionHandler:(MTLNewComputePipelineStateCompletionHandler)h {
    return [self _runAsync:^{ NSError* e = nil; id<MTLComputePipelineState> r = [self newComputePipelineStateWithDescriptor:d dynamicLinkingDescriptor:dl compilerTaskOptions:o error:&e]; if (h) h(r, e); }];
}
- (id<MTL4CompilerTask>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor*)d compilerTaskOptions:(MTL4CompilerTaskOptions*)o completionHandler:(MTLNewRenderPipelineStateCompletionHandler)h {
    return [self _runAsync:^{ NSError* e = nil; id<MTLRenderPipelineState> r = [self newRenderPipelineStateWithDescriptor:d compilerTaskOptions:o error:&e]; if (h) h(r, e); }];
}
- (id<MTL4CompilerTask>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor*)d dynamicLinkingDescriptor:(MTL4RenderPipelineDynamicLinkingDescriptor*)dl compilerTaskOptions:(MTL4CompilerTaskOptions*)o completionHandler:(MTLNewRenderPipelineStateCompletionHandler)h {
    return [self _runAsync:^{ NSError* e = nil; id<MTLRenderPipelineState> r = [self newRenderPipelineStateWithDescriptor:d dynamicLinkingDescriptor:dl compilerTaskOptions:o error:&e]; if (h) h(r, e); }];
}
- (id<MTL4CompilerTask>)newRenderPipelineStateBySpecializationWithDescriptor:(MTL4PipelineDescriptor*)d pipeline:(id<MTLRenderPipelineState>)p completionHandler:(MTLNewRenderPipelineStateCompletionHandler)h {
    return [self _runAsync:^{ NSError* e = nil; id<MTLRenderPipelineState> r = [self newRenderPipelineStateBySpecializationWithDescriptor:d pipeline:p error:&e]; if (h) h(r, e); }];
}
- (id<MTL4CompilerTask>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor*)d compilerTaskOptions:(MTL4CompilerTaskOptions*)o completionHandler:(MTL4NewBinaryFunctionCompletionHandler)h {
    return [self _runAsync:^{ NSError* e = nil; id<MTL4BinaryFunction> r = [self newBinaryFunctionWithDescriptor:d compilerTaskOptions:o error:&e]; if (h) h(r, e); }];
}
- (nullable id<MTL4MachineLearningPipelineState>)newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor*)d error:(NSError**)error {
    (void)d;
    if (error) *error = make_mtl_error(@"Machine learning pipelines are not supported on Adreno 750");
    return nil;
}
- (id<MTL4CompilerTask>)newMachineLearningPipelineStateWithDescriptor:(MTL4MachineLearningPipelineDescriptor*)d completionHandler:(MTL4NewMachineLearningPipelineStateCompletionHandler)h {
    return [self _runAsync:^{ NSError* e = nil; id<MTL4MachineLearningPipelineState> r = [self newMachineLearningPipelineStateWithDescriptor:d error:&e]; if (h) h(r, e); }];
}
@end

@interface SnapMTL4Archive : NSObject <MTL4Archive> {
@public
    NSURL* _url;
    SnapMTL4Compiler* _compiler;
    std::shared_ptr<snapmetal::runtime::SnapBinaryArchive> _ba;
}
@property (nullable, copy, atomic) NSString* label;
@end
@implementation SnapMTL4Archive
@synthesize label = _label;
- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor*)d error:(NSError**)error {
    return _compiler ? [_compiler newComputePipelineStateWithDescriptor:d compilerTaskOptions:nil error:error] : nil;
}
- (nullable id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTL4ComputePipelineDescriptor*)d dynamicLinkingDescriptor:(MTL4PipelineStageDynamicLinkingDescriptor*)dl error:(NSError**)error {
    return _compiler ? [_compiler newComputePipelineStateWithDescriptor:d dynamicLinkingDescriptor:dl compilerTaskOptions:nil error:error] : nil;
}
- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor*)d error:(NSError**)error {
    return _compiler ? [_compiler newRenderPipelineStateWithDescriptor:d compilerTaskOptions:nil error:error] : nil;
}
- (nullable id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTL4PipelineDescriptor*)d dynamicLinkingDescriptor:(MTL4RenderPipelineDynamicLinkingDescriptor*)dl error:(NSError**)error {
    return _compiler ? [_compiler newRenderPipelineStateWithDescriptor:d dynamicLinkingDescriptor:dl compilerTaskOptions:nil error:error] : nil;
}
- (nullable id<MTL4BinaryFunction>)newBinaryFunctionWithDescriptor:(MTL4BinaryFunctionDescriptor*)d error:(NSError**)error {
    return _compiler ? [_compiler newBinaryFunctionWithDescriptor:d compilerTaskOptions:nil error:error] : nil;
}
@end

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
- (id)targetDeviceArchitecture {
    // MPSDevice::MPSDevice() sends cpuType and subType to this unconditionally. Hand out Metal's
    // own MTLTargetDeviceArchitecture, fresh per call like AGX; version/driverVersion stay 0.
    Class cls = objc_getClass("MTLTargetDeviceArchitecture");
    if (!cls) return nil; // same as -[_MTLDevice targetDeviceArchitecture]
    id<SnapMTLTargetDeviceArchitectureSPI> arch = [cls new];
    [arch setCpuType:static_cast<uint32_t>(kSnapArchCpuType)];
    [arch setSubType:static_cast<uint32_t>(kSnapArchCpuSubtype)];
    return arch;
}
- (NSUInteger)maxBufferLength {
    return std::max<NSUInteger>(1024ULL * 1024ULL * 1024ULL, 1024ULL * 1024ULL * 1024ULL);
}
- (NSString*)familyName { return @"Apple"; }
/* v86b CRITICAL FIX: NEVER implement -originalObject on MTLDevice! SpriteKit
 * (`SKDeviceSupportsExtendedXR10Formats`) runs `while ([dev respondsToSelector:@selector(originalObject)])
 * dev = [dev performSelector:@selector(originalObject)];`, causing a 100% deterministic main-thread
 * infinite loop / 0x8badf00d freeze in QQ (`MLAPlayerView`) and all SpriteKit apps.
 * Real 24A446 AGXMetalG17P does NOT implement originalObject (only MetalTools wrappers do). */
- (void)setShaderDebugInfoCaching:(BOOL)enabled { (void)enabled; }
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
    return static_cast<NSUInteger>(set) <= static_cast<NSUInteger>(16u); // MTLFeatureSet_iOS_GPUFamily5_v1
}
- (BOOL)supportsFamily:(MTLGPUFamily)family {
    const int max_apple = snapmetal_max_apple_family();
    switch (family) {
    case MTLGPUFamilyCommon1:
    case MTLGPUFamilyCommon2:
    case MTLGPUFamilyCommon3:
        return YES;
    case MTLGPUFamilyMetal3:
        return max_apple >= 7;
    case MTLGPUFamilyMetal4:
        return max_apple >= 9;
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
- (NSUInteger)maxFramebufferStorageBits { return 512; }
- (NSUInteger)minConstantBufferAlignmentBytes { return 64; }
- (NSUInteger)minBufferNoCopyAlignmentBytes { return static_cast<NSUInteger>(getpagesize()); }
- (NSUInteger)iosurfaceReadOnlyTextureAlignmentBytes { return 64; }
- (NSUInteger)iosurfaceTextureAlignmentBytes { return 64; }
- (NSUInteger)deviceLinearReadOnlyTextureAlignmentBytes { return 64; }
- (NSUInteger)deviceLinearTextureAlignmentBytes { return 64; }
- (NSUInteger)linearTextureArrayAlignmentBytes { return 4096; }
- (NSUInteger)linearTextureArrayAlignmentSlice { return 4096; }
- (NSUInteger)maxComputeThreadgroupMemoryAlignmentBytes { return 16; }
- (NSUInteger)maxTextureBufferWidth { return 268435456; }
- (NSUInteger)maxViewportCount { return 16; }
- (NSUInteger)maxTessellationFactor { return 64; }
- (NSUInteger)maxInterpolants { return 31; }
- (NSUInteger)maxInterpolatedComponents { return 124; }
- (NSUInteger)maxVertexAttributes { return 31; }
- (NSUInteger)maxVertexBuffers { return 31; }
- (NSUInteger)maxVertexTextures { return 32; }
- (NSUInteger)maxVertexSamplers { return 16; }
- (NSUInteger)maxFragmentBuffers { return 31; }
- (NSUInteger)maxFragmentTextures { return 32; }
- (NSUInteger)maxFragmentSamplers { return 16; }
- (NSUInteger)maxComputeBuffers { return 31; }
- (NSUInteger)maxComputeTextures { return 32; }
- (NSUInteger)maxComputeSamplers { return 16; }
- (NSUInteger)maxTileBuffers { return 31; }
- (NSUInteger)maxTileTextures { return 32; }
- (NSUInteger)maxTileSamplers { return 16; }
- (NSUInteger)maxTotalComputeThreadsPerThreadgroup { return 1024; }
- (NSUInteger)maxComputeThreadgroupMemory { return 32768; }
- (NSUInteger)maxFunctionConstantIndices { return 65536; }
- (NSUInteger)maxFenceInstances { return 4096; }
- (float)maxLineWidth { return 1.0f; }
- (float)maxPointSize { return 511.0f; }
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
- (BOOL)supportsPVRTC { return YES; }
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
    if (snapmetal::runtime::is_sw_decoded_mtl_format(static_cast<uint32_t>(fmt))) {
        return 64u;
    }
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
    const uint32_t mtl_fmt = static_cast<uint32_t>(d.pixelFormat);
    uint32_t ext_bw = 1u, ext_bh = 1u, ext_bpb = 0u;
    if (snapmetal::runtime::sw_decoded_external_layout(mtl_fmt, &ext_bw, &ext_bh, &ext_bpb)) {
        const NSUInteger raw_bx = (static_cast<NSUInteger>(d.width) + ext_bw - 1u) / ext_bw;
        const NSUInteger bx = snapmetal::runtime::is_pvrtc_mtl_format(mtl_fmt)
                                  ? std::max<NSUInteger>(2u, raw_bx)
                                  : std::max<NSUInteger>(1u, raw_bx);
        return (bx * ext_bpb + 63u) & ~static_cast<NSUInteger>(63u);
    }
    snapmetal::gmem::PixelFormat pf = snapmetal::gmem::PixelFormat::Invalid;
    bool srgb = false;
    uint32_t bpp = 4u;
    const bool ok = snapmetal::runtime::SnapDevice::map_mtl_pixel_format(
        mtl_fmt, &pf, &srgb, &bpp);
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
- (void)initFeatureQueries {
    (void)snapmetal_max_apple_family();
}
- (void)initGPUFamilySupport {
    (void)snapmetal_max_apple_family();
}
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
    id<MTLCommandQueue> out = [self newCommandQueue];
    if (out && d && [d respondsToSelector:@selector(isOpenGLQueue)]) {
        const BOOL gl = reinterpret_cast<BOOL (*)(id, SEL)>(objc_msgSend)(d, @selector(isOpenGLQueue));
        ((SnapMTLCommandQueue*)out)->_isOpenGLQueue = gl;
        if (gl && gDevice && gDevice->xray_role() == snapmetal::runtime::SnapDevice::XrayRole::Bili) {
            static std::atomic<uint32_t> sGlqLogs{0u};
            if (sGlqLogs.fetch_add(1u, std::memory_order_relaxed) < 4u) {
                gDevice->xray_log("BL-GLQ isOpenGLQueue=1");
            }
        }
    }
    return out;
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
    if ([d respondsToSelector:@selector(rotation)]) {
        td.rotation = static_cast<uint32_t>(
            reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(d, @selector(rotation)));
    }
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
    return [self newTextureWithDescriptor:d iosurface:surface plane:plane slice:0];
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor*)d
                                 iosurface:(IOSurfaceRef)surface
                                     plane:(NSUInteger)plane
                                     slice:(NSUInteger)slice {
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
    if (!base) {
        IOSurfaceLock(surface, kIOSurfaceLockReadOnly, nullptr);
        base = IOSurfaceGetBaseAddress(surface);
        IOSurfaceUnlock(surface, kIOSurfaceLockReadOnly, nullptr);
    }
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
    size_t plane_offset = static_cast<size_t>(plane_ptr - reinterpret_cast<uintptr_t>(base));
    if (slice > 0) {
        const size_t plane_h =
            planes ? IOSurfaceGetHeightOfPlane(surface, plane) : IOSurfaceGetHeight(surface);
        const size_t eff_h = plane_h ? plane_h : static_cast<size_t>(d.height);
        const uint64_t slice_delta =
            static_cast<uint64_t>(slice) * static_cast<uint64_t>(row) * static_cast<uint64_t>(eff_h);
        if (eff_h == 0u || slice_delta > alloc_sz ||
            plane_offset + static_cast<size_t>(slice_delta) >= alloc_sz) {
            if (gDevice) {
                gDevice->record_error(snapmetal::runtime::SnapErrorCode::IosurfaceTex, 0,
                                      "iosurf slice out of range");
            }
            return nil;
        }
        plane_offset += static_cast<size_t>(slice_delta);
    }

    snapmetal::runtime::TextureDescriptor td{};
    td.width = static_cast<uint32_t>(d.width);
    td.height = static_cast<uint32_t>(d.height);
    td.depth = static_cast<uint32_t>(d.depth);
    td.mip_levels = static_cast<uint32_t>(d.mipmapLevelCount);
    td.array_length = static_cast<uint32_t>(d.arrayLength);
    const NSUInteger rawSc = d.sampleCount;
    td.sample_count = (rawSc >= 4u) ? 4u : ((rawSc == 2u) ? 2u : 1u);
    td.pixel_format = static_cast<uint32_t>(d.pixelFormat);
    td.texture_type = static_cast<uint32_t>(d.textureType);
    td.usage = static_cast<uint32_t>(d.usage);
    td.resource_options = static_cast<uint32_t>(d.resourceOptions);
    td.swizzle_packed = pack_mtl_swizzle(d.swizzle);
    if ([d respondsToSelector:@selector(rotation)]) {
        td.rotation = static_cast<uint32_t>(
            reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(d, @selector(rotation)));
    }
    td.is_drawable = true;
    td.is_iosurface_ref_pin = true;

    const uint32_t surf_w = static_cast<uint32_t>(IOSurfaceGetWidth(surface));
    const uint32_t surf_h = static_cast<uint32_t>(IOSurfaceGetHeight(surface));
    const uint32_t mode_w = gScanoutModeWidth.load(std::memory_order_relaxed);
    const uint32_t mode_h = gScanoutModeHeight.load(std::memory_order_relaxed);
    const uint32_t fourcc = static_cast<uint32_t>(IOSurfaceGetPixelFormat(surface));
    const uint32_t surf_id = static_cast<uint32_t>(IOSurfaceGetID(surface));
    const bool is_mode_sized =
        (mode_w != 0u && mode_h != 0u) &&
        ((surf_w == mode_w && surf_h == mode_h) || (surf_w == mode_h && surf_h == mode_w));
    if (planes == 0u && fourcc == 0x42475241u && is_mode_sized) {
        if (is_backboardd_process()) {
            note_recent_scanout_surface(surf_id, surface);
            // ONLY backboardd's DPU scanout swapchain is a hardware scanout surface that skips
            // post-GPU dc civac after 3 writes! Setting this on regular apps' 1200x2670
            // CAMetalLayers caused apps to skip post-GPU dc civac and left stale/zero CPU cache
            // lines for SpringBoard SplashBoard snapshots and backboardd ACE-Lite snoops!
            td.is_display_scanout = ((td.usage & 0x4u) != 0u);
        }
    }
    size_t p1_off = 0u;
    size_t p1_row = 0u;
    const bool is_nv12_fmt = (td.pixel_format == 500u || td.pixel_format == 520u || td.pixel_format == 540u);
    const bool is_p010_fmt =
        (td.pixel_format == 505u || td.pixel_format == 525u || td.pixel_format == 543u || td.pixel_format == 545u);
    const bool is_ycbcr_2p_fmt = is_nv12_fmt || is_p010_fmt;
    if (plane == 0u && planes >= 2u &&
        (td.pixel_format == 550u || td.pixel_format == 551u || fourcc == 0x62336138u ||
         is_ycbcr_2p_fmt)) {
        const uintptr_t p1_ptr = reinterpret_cast<uintptr_t>(IOSurfaceGetBaseAddressOfPlane(surface, 1));
        const size_t p1_bpr = IOSurfaceGetBytesPerRowOfPlane(surface, 1);
        if (p1_ptr > reinterpret_cast<uintptr_t>(base) && p1_bpr > 0u) {
            p1_off = static_cast<size_t>(p1_ptr - reinterpret_cast<uintptr_t>(base));
            p1_row = p1_bpr;
        }
    }
    if (is_ycbcr_2p_fmt) {
        const bool is_video_range =
            (fourcc == 0x34323076u /* '420v' */ || fourcc == 0x78343230u /* 'x420' */);
        uint8_t yflags = is_video_range ? 1u : 0u;
        uint8_t mat = (is_p010_fmt || is_video_range) ? 1u : 0u; // BT.709 default for video/P010, BT.601 for full JPEG
        CFTypeRef cfMat = IOSurfaceCopyValue(surface, CFSTR("IOSurfaceYCbCrMatrix"));
        if (cfMat) {
            if (CFGetTypeID(cfMat) == CFStringGetTypeID()) {
                CFStringRef s = static_cast<CFStringRef>(cfMat);
                if (CFStringFind(s, CFSTR("2020"), 0).location != kCFNotFound) {
                    mat = 2u;
                } else if (CFStringFind(s, CFSTR("709"), 0).location != kCFNotFound) {
                    mat = 1u;
                } else if (CFStringFind(s, CFSTR("601"), 0).location != kCFNotFound) {
                    mat = 0u;
                }
            }
            CFRelease(cfMat);
        }
        td.ycbcr_flags = static_cast<uint8_t>(yflags | (mat << 1u));
    }
    IOSurfaceRef pinned_surface = (IOSurfaceRef)CFRetain(surface);
    std::shared_ptr<void> bo_pin(const_cast<void*>(static_cast<const void*>(pinned_surface)),
                                 [](void* p) {
                                     if (p) CFRelease(static_cast<CFTypeRef>(p));
                                 });
    auto t = gDevice->new_texture_on_iosurface(
        td, base, alloc_sz, plane_offset, row,
        static_cast<uint32_t>(plane), static_cast<uint32_t>(planes), fourcc, surf_id, bo_pin,
        p1_off, p1_row);
    if (!t) {
        static std::atomic<uint32_t> sIosurfRejectLogs{0u};
        if (sIosurfRejectLogs.fetch_add(1u, std::memory_order_relaxed) < 4u) {
            NSLog(@"snapmetal: newTextureWithDescriptor:iosurface rejected desc=(%ux%u fmt=%u rot=%u) iosurf=(%ux%u row=%zu alloc=%zu fourcc=0x%08x)",
                  td.width, td.height, td.pixel_format, td.rotation,
                  surf_w, surf_h, row, alloc_sz, fourcc);
        }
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
        // v86b CRITICAL FIX (PosterBoard / SpringBoard SIGSEGV on 1200x2670 .atx ASTC_4x4):
        // Avoid inflating 64B-aligned compressed row pitches (e.g. 300*16 = 4800 B -> 4864 B)
        // which pushed layout size past ImageIO's exact 3,206,400-byte (0x310000) .atx mmap!
        const uint32_t bx0 = (w + bw - 1u) / bw;
        const uint32_t tight_pitch = bx0 * bpp;
        const uint32_t explicit_p0 =
            (tight_pitch >= 64u && (tight_pitch % 64u) == 0u) ? tight_pitch : 0u;
        lay = snapmetal::a750::compute_compressed_mip_layout(
            w, h, dp, bpp, bw, bh, mips, arr, explicit_p0, is_3d);
    } else {
        lay = snapmetal::a750::compute_linear_mip_layout(w, h, dp, bpp, mips, arr, 0u, is_3d);
    }
    if (lay.total_bytes == 0u) return nil;
    SnapMTLTextureLayout* out = [SnapMTLTextureLayout new];
    out->_layout = lay;
    out->_alignment = 4096u;
    // Reserve 16 trailing bytes strictly beyond `lay.total_bytes` for `watermark` so exact-4KiB
    // ASTC/texture layouts (e.g. 128x128 or 256x256 ASTC_4x4) never overwrite the watermark
    // validated by Tungsten (`PXGTextureUtilities.m` / `PLPositionalASTCImageTable`).
    out->_size = static_cast<NSUInteger>((lay.total_bytes + 16u + 4095u) & ~4095ull);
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
    if (path) {
        BOOL isDir = NO;
        if ([[NSFileManager defaultManager] fileExistsAtPath:path isDirectory:&isDir] && isDir) {
            // Apple camera VideoProcessors (NRFV4.bundle, CMImaging.framework, etc.) pass bundle
            // directory paths containing AGX .g17p binary archives; silently decline so callers
            // fall back cleanly to default.metallib AIR compilation without H27-MTL-ERR spam.
            if (error) {
                *error = [NSError errorWithDomain:@"SnapMetalErrorDomain"
                                             code:1
                                         userInfo:@{NSLocalizedDescriptionKey: @"pipeline library path is a directory"}];
            }
            return nil;
        }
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
- (id<MTLFunction>)newFunctionWithGLESIR:(void*)glesir
                       inputsDescription:(dispatch_data_t)inputsDescription
                            functionType:(MTLFunctionType)functionType {
    (void)inputsDescription;
    if (!glesir || !gDevice) {
        if (gDevice) {
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::LibLoad, 0,
                                  "glesir null input");
        }
        return nil;
    }
    uint32_t payload_size = 0u;
    std::memcpy(&payload_size, glesir, sizeof(payload_size));
    if (payload_size < 4u || payload_size > (32u * 1024u * 1024u)) {
        gDevice->record_error(snapmetal::runtime::SnapErrorCode::LibLoad, 0,
                              "glesir bad size=" + std::to_string(payload_size));
        return nil;
    }
    const auto* payload = static_cast<const uint8_t*>(glesir) + 4u;
    uint32_t tag = 0u;
    std::memcpy(&tag, payload, sizeof(tag));

    // Bounded hash cache for repeated GLESIR/GLIR translations (avoids redundant libGLVMPlugin +
    // libLLVM context creation, IR codegen, bitcode serialization, and entry-name inspection).
    struct GlesirCacheEntry {
        uint64_t h1 = 0ull;
        uint64_t h2 = 0ull;
        uint32_t ftype = 0u;
        std::vector<uint8_t> raw_in;
        std::string entry_name;
        std::vector<uint8_t> bitcode;
    };
    static std::mutex sGlesirCacheMu;
    static std::vector<GlesirCacheEntry> sGlesirCache;
    uint64_t gles_h1 = 14695981039346656037ull ^ static_cast<uint64_t>(functionType);
    uint64_t gles_h2 = 0x9e3779b97f4a7c15ull ^ (static_cast<uint64_t>(payload_size) << 8u);
    if (payload_size <= 262144u) {
        for (uint32_t i = 0u; i < payload_size; ++i) {
            gles_h1 ^= payload[i];
            gles_h1 *= 1099511628211ull;
            gles_h2 = ((gles_h2 << 7u) | (gles_h2 >> 57u)) ^ (static_cast<uint64_t>(payload[i]) * 0xbf58476d1ce4e5b9ull);
        }
        std::lock_guard<std::mutex> clk(sGlesirCacheMu);
        for (const auto& ce : sGlesirCache) {
            if (ce.h1 == gles_h1 && ce.h2 == gles_h2 &&
                ce.ftype == static_cast<uint32_t>(functionType) &&
                ce.raw_in.size() == payload_size &&
                std::memcmp(ce.raw_in.data(), payload, payload_size) == 0) {
                auto stage = snapmetal::compiler::ShaderStage::Fragment;
                if (functionType == MTLFunctionTypeVertex) {
                    stage = snapmetal::compiler::ShaderStage::Vertex;
                } else if (functionType == MTLFunctionTypeKernel) {
                    stage = snapmetal::compiler::ShaderStage::Compute;
                }
                auto fn = std::make_shared<snapmetal::runtime::SnapFunction>();
                fn->name = ce.entry_name;
                fn->stage = stage;
                fn->bitcode = ce.bitcode;
                SnapMTLFunction* out = [SnapMTLFunction new];
                out->_fn = std::move(fn);
                out->_ftype = functionType;
                return (id<MTLFunction>)out;
            }
        }
    }

    std::vector<uint8_t> bitcode;
    auto is_bitcode_hdr = [](const uint8_t* p, size_t n) noexcept -> bool {
        if (n < 4u) return false;
        if (p[0] == 'B' && p[1] == 'C' && p[2] == 0xc0u && p[3] == 0xdeu) return true;
        uint32_t w = 0u;
        std::memcpy(&w, p, 4u);
        return w == 0x0b17c0deu;
    };
    if (is_bitcode_hdr(payload, payload_size)) {
        bitcode.assign(payload, payload + payload_size);
    } else if (tag == 0u && payload_size >= 8u && is_bitcode_hdr(payload + 4u, payload_size - 4u)) {
        bitcode.assign(payload + 4u, payload + payload_size);
    } else {
        struct GlvmBridge {
            std::mutex mu;
            bool loaded = false;
            void (*init_fn)(void) = nullptr;
            void* (*gen_ir_fn)(void* ctx, const void* data, size_t size) = nullptr;
            void* (*ctx_create_fn)(void) = nullptr;
            void (*ctx_dispose_fn)(void*) = nullptr;
            void* (*write_bc_fn)(void*) = nullptr;
            const char* (*buf_start_fn)(void*) = nullptr;
            size_t (*buf_size_fn)(void*) = nullptr;
            void (*buf_dispose_fn)(void*) = nullptr;
            void (*mod_dispose_fn)(void*) = nullptr;
        };
        static GlvmBridge sBridge;
        static dispatch_once_t sGlvmOnce;
        dispatch_once(&sGlvmOnce, ^{
            void* glvm = dlopen("/System/Library/Frameworks/OpenGLES.framework/libGLVMPlugin32023.dylib",
                                RTLD_LAZY | RTLD_LOCAL);
            if (!glvm) {
                glvm = dlopen("/System/Library/Frameworks/OpenGLES.framework/libGLVMPlugin.dylib",
                              RTLD_LAZY | RTLD_LOCAL);
            }
            void* llvm = dlopen("/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/32023/Libraries/libLLVM.dylib",
                                RTLD_LAZY | RTLD_LOCAL);
            if (!llvm) llvm = RTLD_DEFAULT;
            if (glvm) {
                sBridge.init_fn = reinterpret_cast<void (*)(void)>(
                    dlsym(glvm, "oglCodeGenServiceInitialize"));
                sBridge.gen_ir_fn = reinterpret_cast<void* (*)(void*, const void*, size_t)>(
                    dlsym(glvm, "oglCodeGenServiceGenerateIR"));
                sBridge.ctx_create_fn = reinterpret_cast<void* (*)(void)>(
                    dlsym(llvm, "LLVMContextCreate"));
                sBridge.ctx_dispose_fn = reinterpret_cast<void (*)(void*)>(
                    dlsym(llvm, "LLVMContextDispose"));
                sBridge.write_bc_fn = reinterpret_cast<void* (*)(void*)>(
                    dlsym(llvm, "LLVMWriteBitcodeToMemoryBuffer"));
                sBridge.buf_start_fn = reinterpret_cast<const char* (*)(void*)>(
                    dlsym(llvm, "LLVMGetBufferStart"));
                sBridge.buf_size_fn = reinterpret_cast<size_t (*)(void*)>(
                    dlsym(llvm, "LLVMGetBufferSize"));
                sBridge.buf_dispose_fn = reinterpret_cast<void (*)(void*)>(
                    dlsym(llvm, "LLVMDisposeMemoryBuffer"));
                sBridge.mod_dispose_fn = reinterpret_cast<void (*)(void*)>(
                    dlsym(llvm, "LLVMDisposeModule"));
                if (sBridge.gen_ir_fn && sBridge.ctx_create_fn && sBridge.ctx_dispose_fn &&
                    sBridge.write_bc_fn && sBridge.buf_start_fn && sBridge.buf_size_fn &&
                    sBridge.buf_dispose_fn && sBridge.mod_dispose_fn) {
                    if (sBridge.init_fn) sBridge.init_fn();
                    sBridge.loaded = true;
                }
            }
        });
        if (!sBridge.loaded) {
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::LibLoad, 0,
                                  "glesir libGLVMPlugin/libLLVM unavailable tag=" +
                                      std::to_string(tag));
            gDevice->flush_diag_rows(true);
            return nil;
        }
        std::lock_guard<std::mutex> lock(sBridge.mu);
        void* ctx = sBridge.ctx_create_fn();
        if (!ctx) {
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::LibLoad, 0,
                                  "glesir LLVMContextCreate null");
            gDevice->flush_diag_rows(true);
            return nil;
        }
        void* mod = sBridge.gen_ir_fn(ctx, payload, payload_size);
        if (!mod) {
            sBridge.ctx_dispose_fn(ctx);
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::LibLoad, 0,
                                  "glesir oglCodeGenServiceGenerateIR null tag=" +
                                      std::to_string(tag) + " sz=" + std::to_string(payload_size));
            gDevice->flush_diag_rows(true);
            return nil;
        }
        void* mb = sBridge.write_bc_fn(mod);
        if (mb) {
            const char* start = sBridge.buf_start_fn(mb);
            const size_t sz = sBridge.buf_size_fn(mb);
            if (start && sz >= 4u) {
                const auto* u8 = reinterpret_cast<const uint8_t*>(start);
                bitcode.assign(u8, u8 + sz);
            }
            sBridge.buf_dispose_fn(mb);
        }
        sBridge.mod_dispose_fn(mod);
        sBridge.ctx_dispose_fn(ctx);
    }
    if (bitcode.size() < 4u) {
        gDevice->record_error(snapmetal::runtime::SnapErrorCode::LibLoad, 0,
                              "glesir empty AIR bitcode tag=" + std::to_string(tag));
        gDevice->flush_diag_rows(true);
        return nil;
    }

    auto stage = snapmetal::compiler::ShaderStage::Fragment;
    if (functionType == MTLFunctionTypeVertex) {
        stage = snapmetal::compiler::ShaderStage::Vertex;
    } else if (functionType == MTLFunctionTypeKernel) {
        stage = snapmetal::compiler::ShaderStage::Compute;
    }
    std::string entry_name;
    std::string entry_err;
    if (!snapmetal::compiler::BitcodeAirReader::inspect_entry_name(
            bitcode.data(), bitcode.size(), stage, &entry_name, &entry_err) ||
        entry_name.empty()) {
        entry_name = (stage == snapmetal::compiler::ShaderStage::Vertex)
                         ? "vertex_main"
                         : ((stage == snapmetal::compiler::ShaderStage::Compute) ? "kernel_main"
                                                                                 : "fragment_main");
    }
    static std::atomic<uint32_t> sGlesirOkLogs{0u};
    if (sGlesirOkLogs.fetch_add(1u, std::memory_order_relaxed) < 4u) {
        char gbuf[128]{};
        std::snprintf(gbuf, sizeof(gbuf), "tag=%u sz=%u bc=%zu st=%u fn=%.48s",
                      tag, payload_size, bitcode.size(), static_cast<unsigned>(functionType),
                      entry_name.c_str());
        if (gDevice->xray_role() == snapmetal::runtime::SnapDevice::XrayRole::Bili) {
            gDevice->xray_log("BL-GLS tag=%u sz=%u bc=%zu st=%u %.28s",
                              tag, payload_size, bitcode.size(),
                              static_cast<unsigned>(functionType), entry_name.c_str());
        }
        gDevice->emit_client_diag_row("GLS", gbuf);
        gDevice->flush_diag_rows(true);
    }

    if (payload_size <= 262144u) {
        std::lock_guard<std::mutex> clk(sGlesirCacheMu);
        if (sGlesirCache.size() >= 256u) {
            sGlesirCache.erase(sGlesirCache.begin());
        }
        GlesirCacheEntry ce{};
        ce.h1 = gles_h1;
        ce.h2 = gles_h2;
        ce.ftype = static_cast<uint32_t>(functionType);
        ce.raw_in.assign(payload, payload + payload_size);
        ce.entry_name = entry_name;
        ce.bitcode = bitcode;
        sGlesirCache.push_back(std::move(ce));
    }

    auto fn = std::make_shared<snapmetal::runtime::SnapFunction>();
    fn->name = entry_name;
    fn->stage = stage;
    fn->bitcode = std::move(bitcode);
    SnapMTLFunction* out = [SnapMTLFunction new];
    out->_fn = std::move(fn);
    out->_ftype = functionType;
    return (id<MTLFunction>)out;
}
- (id<MTLFunction>)newFunctionWithGLESIR:(void*)glesir functionType:(MTLFunctionType)functionType {
    return [self newFunctionWithGLESIR:glesir inputsDescription:nil functionType:functionType];
}
- (id<MTLFunction>)newFunctionWithGLIR:(void*)glir
                     inputsDescription:(dispatch_data_t)inputsDescription
                          functionType:(MTLFunctionType)functionType {
    return [self newFunctionWithGLESIR:glir
                     inputsDescription:inputsDescription
                          functionType:functionType];
}
- (id<MTLFunction>)newFunctionWithGLIR:(void*)glir functionType:(MTLFunctionType)functionType {
    return [self newFunctionWithGLESIR:glir inputsDescription:nil functionType:functionType];
}
- (id<MTLFunction>)newFunctionWithGLCoreIR:(void*)glir
                         inputsDescription:(dispatch_data_t)inputsDescription
                              functionType:(MTLFunctionType)functionType {
    return [self newFunctionWithGLESIR:glir
                     inputsDescription:inputsDescription
                          functionType:functionType];
}
- (id<MTLFunction>)newFunctionWithGLCoreIR:(void*)glir functionType:(MTLFunctionType)functionType {
    return [self newFunctionWithGLESIR:glir inputsDescription:nil functionType:functionType];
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
    // v50: borrow the mapped bytes (the lambda's strong capture keeps `mapped` alive) instead of
    // copying the whole metallib.
    std::shared_ptr<const void> keep(static_cast<const void*>(bytes), [mapped](const void*) { (void)mapped; });
    auto lib = gDevice->new_library(static_cast<const uint8_t*>(bytes), sz, &err, std::move(keep));
    if (!lib) {
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return nil;
    }
    lib->origin = "data:" + std::to_string(sz);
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
            if (gDevice->xray_role() == snapmetal::runtime::SnapDevice::XrayRole::Bili) {
                gDevice->xray_log("BL-LIB %.32s OPEN-ERR %ld", base,
                                  readErr ? static_cast<long>(readErr.code) : static_cast<long>(errno));
            }
            gDevice->emit_client_diag_row("LIB", extra);
        }
        return nil;
    }
    std::string err;
    // v50: borrow the (mapped-if-safe) NSData instead of copying the whole file.
    std::shared_ptr<const void> keep(d.bytes, [d](const void*) { (void)d; });
    auto lib = gDevice->new_library(static_cast<const uint8_t*>(d.bytes), d.length, &err, std::move(keep));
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
            if (gDevice->xray_role() == snapmetal::runtime::SnapDevice::XrayRole::Bili) {
                gDevice->xray_log("BL-LIB %.32s PARSE-ERR %08x", base, magic);
            }
            gDevice->emit_client_diag_row("LIB", extra);
        }
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
        return nil;
    }
    lib->origin = (path && path.lastPathComponent.UTF8String) ? path.lastPathComponent.UTF8String : "file";
    if (gDevice && gDevice->xray_role() == snapmetal::runtime::SnapDevice::XrayRole::Bili) {
        static std::atomic<uint32_t> sBlLibLogs{0u};
        if (sBlLibLogs.fetch_add(1u, std::memory_order_relaxed) < 12u) {
            gDevice->xray_log("BL-LIB %.44s ok=1", lib->origin.c_str());
        }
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
        const std::string fnName = graph.functionName.UTF8String ? graph.functionName.UTF8String : "";
        const bool has_out = (graph.outputNode != nil);
        NSUInteger cdep_count = 0u;
        std::string node_names;
        for (MTLFunctionStitchingFunctionNode* gn in graph.nodes) {
            if (!gn || ![gn isKindOfClass:[MTLFunctionStitchingFunctionNode class]]) continue;
            cdep_count += gn.controlDependencies ? gn.controlDependencies.count : 0u;
            if (node_names.size() < 96u) {
                if (!node_names.empty()) node_names.push_back(',');
                const char* nm = gn.name.UTF8String ? gn.name.UTF8String : "?";
                const size_t avail = 96u - node_names.size();
                node_names.append(nm, strnlen(nm, avail));
            }
        }
        static const bool s_debug_stitch = []() noexcept {
            const char* v = std::getenv("SNAPMETAL_DEBUG_STITCH");
            return (v && v[0] == '1');
        }();
        if (gDevice && s_debug_stitch) {
            char hdr[196]{};
            std::snprintf(hdr, sizeof(hdr),
                          "stitch:%s nodes=%lu out=%d blk=%zu cdep=%lu fns=%s",
                          fnName.c_str(),
                          static_cast<unsigned long>(graph.nodes ? graph.nodes.count : 0u),
                          has_out ? 1 : 0,
                          blocks.size(),
                          static_cast<unsigned long>(cdep_count),
                          node_names.c_str());
            gDevice->emit_client_diag_row("STITCH", hdr); // a library being stitched, not a failure
        }

        std::vector<MTLFunctionStitchingFunctionNode*> graph_fn_nodes;
        if (graph.nodes) {
            graph_fn_nodes.reserve(graph.nodes.count);
            for (id gn in graph.nodes) {
                if (gn && [gn isKindOfClass:[MTLFunctionStitchingFunctionNode class]]) {
                    graph_fn_nodes.push_back((MTLFunctionStitchingFunctionNode*)gn);
                }
            }
        }
        MTLFunctionStitchingFunctionNode* root_node = graph.outputNode;
        if (!root_node && graph_fn_nodes.empty()) continue;

        auto fn = std::make_shared<snapmetal::runtime::SnapFunction>();
        fn->name = fnName;
        fn->stage = snapmetal::compiler::ShaderStage::Fragment;
        fn->is_stitched = true;
        fn->stitch_blocks = blocks;
        // Kernel graphs (Core Image's) take bound buffers, textures, samplers and thread positions
        // (Metal SPI input classes); they enter through the stitched-kernel wrapper, whose argument
        // `base + bindIndex` each such input becomes. A graph with any of them is a kernel.
        namespace sk = snapmetal::compiler::stitch_kernel;
        static Class cBufAddr = NSClassFromString(@"MTLFunctionStitchingInputBufferAddress");
        static Class cBuf = NSClassFromString(@"MTLFunctionStitchingInputBuffer");
        static Class cTex = NSClassFromString(@"MTLFunctionStitchingInputTexture");
        static Class cSamp = NSClassFromString(@"MTLFunctionStitchingInputSampler");
        static Class cTg = NSClassFromString(@"MTLFunctionStitchingInputThreadgroup");
        static Class cIb = NSClassFromString(@"MTLFunctionStitchingInputImageblock");
        static Class cTpig = NSClassFromString(@"MTLFunctionStitchingBuiltinThreadPositionInGrid");
        static Class cTpitg = NSClassFromString(@"MTLFunctionStitchingBuiltinThreadPositionInThreadgroup");
        static Class cEarly = NSClassFromString(@"MTLFunctionStitchingEarlyReturnNode");
        auto is_a = [](id o, Class c) -> bool { return c && o && [o isKindOfClass:c]; };
        auto bind_index_of = [](id o) -> NSUInteger {
            return [o respondsToSelector:@selector(bindIndex)]
                       ? ((NSUInteger (*)(id, SEL))objc_msgSend)(o, @selector(bindIndex))
                       : 0u;
        };
        std::string kernel_err; // an input this runtime cannot pass, for the pipeline's error

        std::unordered_map<const void*, uint32_t> node_to_idx;
        std::unordered_set<const void*> visiting;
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
            if (visiting.count(key) != 0u) {
                const uint32_t idx = static_cast<uint32_t>(fn->stitch_nodes.size());
                snapmetal::compiler::StitchGraphNodeSpec spec{};
                spec.is_input = true;
                spec.input_index = 0u;
                fn->stitch_nodes.push_back(std::move(spec));
                return idx;
            }

            const bool bound_in = is_a(node, cBufAddr) || is_a(node, cBuf) || is_a(node, cTex) ||
                                  is_a(node, cSamp) || is_a(node, cTg) || is_a(node, cIb);
            if (bound_in || is_a(node, cTpig) || is_a(node, cTpitg)) {
                fn->stitch_is_kernel = true;
                const NSUInteger bi = bound_in ? bind_index_of(node) : 0u;
                snapmetal::compiler::StitchGraphNodeSpec spec{};
                spec.is_input = true;
                auto in_range = [&](uint32_t base, uint32_t count, const char* what) {
                    if (bi < count) {
                        spec.input_index = base + static_cast<uint32_t>(bi);
                    } else if (kernel_err.empty()) {
                        kernel_err = std::string(what) + " " + std::to_string(bi) + " beyond the stitched-kernel wrapper";
                    }
                };
                if (is_a(node, cBufAddr) || is_a(node, cBuf)) {
                    in_range(sk::kBufferBase, sk::kBufferCount, "buffer");
                    spec.buffer_address = true;
                    if (is_a(node, cBufAddr)) {
                        spec.byte_offset = static_cast<uint32_t>(
                            ((NSUInteger (*)(id, SEL))objc_msgSend)(node, @selector(byteOffset)));
                        spec.deref = ((BOOL (*)(id, SEL))objc_msgSend)(node, @selector(dereference));
                    }
                } else if (is_a(node, cTex)) {
                    in_range(sk::kTextureBase, sk::kTextureCount, "texture");
                } else if (is_a(node, cSamp)) {
                    in_range(sk::kSamplerBase, sk::kSamplerCount, "sampler");
                } else if (is_a(node, cTg)) {
                    in_range(sk::kThreadgroupBase, sk::kThreadgroupCount, "threadgroup");
                } else if (is_a(node, cIb)) {
                    if (kernel_err.empty()) kernel_err = "imageblock input";
                } else {
                    spec.input_index = is_a(node, cTpig) ? sk::kThreadPositionInGrid
                                                         : sk::kThreadPositionInThreadgroup;
                    spec.trim_to_param = true;
                }
                const uint32_t idx = static_cast<uint32_t>(fn->stitch_nodes.size());
                fn->stitch_nodes.push_back(std::move(spec));
                node_to_idx[key] = idx;
                return idx;
            }
            if (is_a(node, cEarly)) {
                fn->stitch_is_kernel = true;
                visiting.insert(key);
                MTLFunctionStitchingFunctionNode* rn = (MTLFunctionStitchingFunctionNode*)node;
                std::vector<uint32_t> dep_indices;
                for (MTLFunctionStitchingFunctionNode* dep in rn.controlDependencies) {
                    dep_indices.push_back(lower_node(dep, depth + 1u));
                }
                id cond = [node respondsToSelector:@selector(condition)]
                              ? ((id (*)(id, SEL))objc_msgSend)(node, @selector(condition))
                              : nil;
                const uint32_t cond_idx = lower_node(cond, depth + 1u);
                visiting.erase(key);
                snapmetal::compiler::StitchGraphNodeSpec spec{};
                spec.early_return = true;
                spec.cond_node = cond_idx;
                spec.control_deps = std::move(dep_indices);
                const uint32_t idx = static_cast<uint32_t>(fn->stitch_nodes.size());
                fn->stitch_nodes.push_back(std::move(spec));
                node_to_idx[key] = idx;
                return idx;
            }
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
                visiting.insert(key);
                MTLFunctionStitchingFunctionNode* fnNode = (MTLFunctionStitchingFunctionNode*)node;
                std::vector<uint32_t> dep_indices;
                if (fnNode.controlDependencies) {
                    dep_indices.reserve(fnNode.controlDependencies.count);
                    for (MTLFunctionStitchingFunctionNode* dep in fnNode.controlDependencies) {
                        dep_indices.push_back(lower_node(dep, depth + 1u));
                    }
                }
                std::vector<uint32_t> arg_indices;
                if (fnNode.arguments) {
                    arg_indices.reserve(fnNode.arguments.count);
                    for (id arg in fnNode.arguments) {
                        arg_indices.push_back(lower_node(arg, depth + 1u));
                    }
                }
                visiting.erase(key);
                const uint32_t idx = static_cast<uint32_t>(fn->stitch_nodes.size());
                snapmetal::compiler::StitchGraphNodeSpec spec{};
                spec.is_input = false;
                spec.func_name = fnNode.name ? fnNode.name.UTF8String : "";
                if ([fnNode respondsToSelector:@selector(isEarlyReturn)] &&
                    ((BOOL (*)(id, SEL))objc_msgSend)(fnNode, @selector(isEarlyReturn))) {
                    spec.early_return = true;
                    fn->stitch_is_kernel = true;
                }
                spec.arg_nodes = std::move(arg_indices);
                spec.control_deps = std::move(dep_indices);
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

        if (root_node) {
            fn->stitch_root = lower_node(root_node, 0u);
        } else {
            // Void graph: lower ALL function nodes in topological order respecting
            // controlDependencies (and arg dependencies), preserving graph.nodes order on ties.
            const size_t n_gn = graph_fn_nodes.size();
            std::unordered_map<const void*, size_t> ptr_to_pos;
            ptr_to_pos.reserve(n_gn);
            for (size_t i = 0u; i < n_gn; ++i) {
                ptr_to_pos[(__bridge const void*)graph_fn_nodes[i]] = i;
            }
            std::vector<std::vector<size_t>> adj(n_gn);
            std::vector<size_t> indeg(n_gn, 0u);
            auto add_edge = [&](const void* dep_ptr, size_t dst) {
                auto dit = ptr_to_pos.find(dep_ptr);
                if (dit == ptr_to_pos.end() || dit->second == dst) return;
                const size_t src = dit->second;
                if (std::find(adj[src].begin(), adj[src].end(), dst) == adj[src].end()) {
                    adj[src].push_back(dst);
                    ++indeg[dst];
                }
            };
            for (size_t i = 0u; i < n_gn; ++i) {
                MTLFunctionStitchingFunctionNode* gn = graph_fn_nodes[i];
                if (gn.controlDependencies) {
                    for (MTLFunctionStitchingFunctionNode* dep in gn.controlDependencies) {
                        add_edge((__bridge const void*)dep, i);
                    }
                }
                if (gn.arguments) {
                    for (id arg in gn.arguments) {
                        if (arg && [arg isKindOfClass:[MTLFunctionStitchingFunctionNode class]]) {
                            add_edge((__bridge const void*)arg, i);
                        }
                    }
                }
                if (is_a(gn, cEarly)) {
                    id cond = ((id (*)(id, SEL))objc_msgSend)(gn, @selector(condition));
                    if (cond) add_edge((__bridge const void*)cond, i);
                }
            }
            std::priority_queue<size_t, std::vector<size_t>, std::greater<size_t>> ready;
            for (size_t i = 0u; i < n_gn; ++i) {
                if (indeg[i] == 0u) ready.push(i);
            }
            std::vector<uint8_t> emitted(n_gn, 0u);
            std::vector<size_t> topo_order;
            topo_order.reserve(n_gn);
            while (!ready.empty()) {
                const size_t u = ready.top();
                ready.pop();
                if (emitted[u]) continue;
                emitted[u] = 1u;
                topo_order.push_back(u);
                for (size_t v : adj[u]) {
                    if (indeg[v] > 0u && --indeg[v] == 0u) {
                        ready.push(v);
                    }
                }
            }
            for (size_t i = 0u; i < n_gn; ++i) {
                if (!emitted[i]) topo_order.push_back(i);
            }
            fn->stitch_roots.reserve(topo_order.size());
            for (size_t u : topo_order) {
                fn->stitch_roots.push_back(lower_node(graph_fn_nodes[u], 0u));
            }
            fn->stitch_root = fn->stitch_roots.back();
        }
        if (fn->stitch_is_kernel) {
            if (!kernel_err.empty()) {
                if (gDevice) {
                    gDevice->record_error(snapmetal::runtime::SnapErrorCode::PipeCsCompile, 0,
                                          "stitch_kernel:" + fnName + " " + kernel_err);
                }
                if (error) {
                    *error = make_mtl_error([NSString stringWithFormat:@"stitched kernel '%@': %s",
                                             graph.functionName, kernel_err.c_str()]);
                }
                return nil;
            }
            size_t wsz = 0u;
            const uint8_t* wair = sk::wrapper_air(&wsz);
            fn->bitcode.assign(wair, wair + wsz);
            fn->stage = snapmetal::compiler::ShaderStage::Compute;
        }
        SnapMTLFunction* sfn = [SnapMTLFunction new];
        sfn->_fn = fn;
        sfn->_ftype = fn->stitch_is_kernel ? MTLFunctionTypeKernel : MTLFunctionTypeVisible;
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
// Forward runtime MSL source compilation to Apple's inherited _MTLDevice / MTLCompiler
// (in-memory AIR -> MTLB via -libraryDataContents), then parse into a SnapMTLLibrary.
- (id<MTLLibrary>)newLibraryWithSource:(NSString*)source
                               options:(MTLCompileOptions*)options
                                 error:(NSError**)error {
    if (!source || !gDevice) {
        if (error) *error = make_mtl_error(@"invalid source or device");
        return nil;
    }
    Class mtlBase = class_getSuperclass(object_getClass(self));
    if (!mtlBase || mtlBase == [NSObject class]) {
        if (error) *error = make_mtl_error(@"MSL compiler superclass unavailable");
        return nil;
    }
    struct objc_super sup = {self, mtlBase};
    using SuperNewLibSrcFn = id (*)(struct objc_super*, SEL, NSString*, MTLCompileOptions*, NSError**);
    NSError* appleErr = nil;
    id appleLib = reinterpret_cast<SuperNewLibSrcFn>(objc_msgSendSuper)(
        &sup, @selector(newLibraryWithSource:options:error:), source, options, &appleErr);
    if (!appleLib) {
        const char* edesc =
            (appleErr && appleErr.localizedDescription.UTF8String)
                ? appleErr.localizedDescription.UTF8String
                : "compile-fail";
        char extra[160]{};
        std::snprintf(extra, sizeof(extra), "msl-src %s", edesc);
        gDevice->record_error(snapmetal::runtime::SnapErrorCode::LibLoad, 0, extra);
        gDevice->emit_client_diag_row("LIB", extra);
        if (error) *error = appleErr ? appleErr : make_mtl_error(@"MSL source compilation failed");
        return nil;
    }
    SEL dataSel = sel_registerName("libraryDataContents");
    if (![appleLib respondsToSelector:dataSel]) {
        gDevice->record_error(snapmetal::runtime::SnapErrorCode::LibLoad, 0, "msl-src no-data-sel");
        gDevice->emit_client_diag_row("LIB", "msl-src no-data-sel");
        if (error) *error = make_mtl_error(@"compiled Metal library lacks binary data");
        return nil;
    }
    id rawData = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(appleLib, dataSel);
    if (!rawData) {
        gDevice->record_error(snapmetal::runtime::SnapErrorCode::LibLoad, 0, "msl-src nil-data");
        gDevice->emit_client_diag_row("LIB", "msl-src nil-data");
        if (error) *error = make_mtl_error(@"compiled Metal library returned empty data");
        return nil;
    }
    if ([rawData isKindOfClass:[NSData class]]) {
        NSData* d = static_cast<NSData*>(rawData);
        if (!d.bytes || d.length == 0u) {
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::LibLoad, 0, "msl-src empty-nsdata");
            gDevice->emit_client_diag_row("LIB", "msl-src empty-nsdata");
            if (error) *error = make_mtl_error(@"compiled Metal library returned zero bytes");
            return nil;
        }
        std::string err;
        std::shared_ptr<const void> keep(d.bytes, [d](const void*) { (void)d; });
        auto lib = gDevice->new_library(static_cast<const uint8_t*>(d.bytes), d.length, &err, std::move(keep));
        if (!lib) {
            uint32_t magic = 0u;
            if (d.length >= 4u) std::memcpy(&magic, d.bytes, sizeof(magic));
            char extra[160]{};
            std::snprintf(extra, sizeof(extra), "msl-parse m=%08x %s",
                          magic, err.empty() ? "parse-fail" : err.c_str());
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::LibLoad, 0, extra);
            gDevice->emit_client_diag_row("LIB", extra);
            if (error) *error = make_mtl_error([NSString stringWithUTF8String:err.c_str()]);
            return nil;
        }
        lib->origin = "msl-src:" + std::to_string(d.length);
        mark_once(gMarkLib, 0x6702u);
        SnapMTLLibrary* out = [SnapMTLLibrary new];
        out->_lib = lib;
        if (error) *error = nil;
        return (id<MTLLibrary>)out;
    }
    return [self newLibraryWithData:static_cast<dispatch_data_t>(rawData) error:error];
}
- (void)newLibraryWithSource:(NSString*)source
                     options:(MTLCompileOptions*)options
           completionHandler:(MTLNewLibraryCompletionHandler)handler {
    dispatch_async(snapmetal_compile_queue(), ^{
        NSError* err = nil;
        id<MTLLibrary> lib = [self newLibraryWithSource:source options:options error:&err];
        if (handler) handler(lib, err);
    });
}
- (id<MTLLibrary>)newLibraryWithDAG:(NSString*)dag
                          functions:(NSArray<id<MTLFunction>>*)functions
                              error:(NSError**)error {
    if (!dag || !dag.length || !dag.UTF8String) {
        if (error) *error = make_mtl_error(@"empty Metal DAG source");
        return nil;
    }
    std::vector<snapmetal::compiler::ParsedDagFunction> parsed;
    std::string parse_err;
    if (!snapmetal::compiler::parse_mtl_dag_source(dag.UTF8String, &parsed, &parse_err)) {
        const char* prog = getprogname();
        os_log(OS_LOG_DEFAULT, "H27-MTL-DAG-FAIL: proc=%{public}s err=%{public}s",
               prog ? prog : "?", parse_err.c_str());
        if (error) *error = make_mtl_error([NSString stringWithUTF8String:parse_err.c_str()]);
        return nil;
    }
    std::vector<std::shared_ptr<snapmetal::runtime::SnapFunction>> blocks;
    auto inferred_stage = snapmetal::compiler::ShaderStage::Compute;
    if (functions) {
        blocks.reserve(functions.count);
        for (id<MTLFunction> f in functions) {
            if ([(id)f isKindOfClass:[SnapMTLFunction class]] && ((SnapMTLFunction*)f)->_fn) {
                blocks.push_back(((SnapMTLFunction*)f)->_fn);
            }
        }
    }
    SnapMTLLibrary* lib = [SnapMTLLibrary new];
    lib->_stitchedFunctions = [NSMutableDictionary dictionary];
    for (auto& g : parsed) {
        auto fn = std::make_shared<snapmetal::runtime::SnapFunction>();
        fn->name = g.name;
        fn->stage = inferred_stage;
        fn->is_stitched = true;
        fn->stitch_blocks = blocks;
        fn->stitch_nodes = std::move(g.nodes);
        fn->stitch_root = g.root;
        SnapMTLFunction* sfn = [SnapMTLFunction new];
        sfn->_fn = fn;
        sfn->_ftype = MTLFunctionTypeVisible;
        NSString* key = [NSString stringWithUTF8String:fn->name.c_str()];
        if (key) lib->_stitchedFunctions[key] = sfn;
    }
    mark_once(gMarkLib, 0x6702u);
    if (error) *error = nil;
    return (id<MTLLibrary>)lib;
}
- (void)newLibraryWithDAG:(NSString*)dag
                functions:(NSArray<id<MTLFunction>>*)functions
        completionHandler:(MTLNewLibraryCompletionHandler)handler {
    NSString* dagCopy = [dag copy];
    NSArray<id<MTLFunction>>* fnCopy = [functions copy];
    dispatch_async(snapmetal_compile_queue(), ^{
        NSError* err = nil;
        id<MTLLibrary> lib = [self newLibraryWithDAG:dagCopy functions:fnCopy error:&err];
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
            gDevice->flush_diag_rows(true);
        }
        if (error) *error = make_mtl_error(@"missing or foreign shader function");
        return nil;
    }
    snapmetal::runtime::SnapRenderPipelineDesc pd{};
    if (!build_render_pipeline_desc(d, pd)) {
        if (gDevice) {
            gDevice->record_error(snapmetal::runtime::SnapErrorCode::PipeBadDesc, 0, "bad_rdesc");
            gDevice->flush_diag_rows(true);
        }
        if (error) *error = make_mtl_error(@"invalid render pipeline descriptor");
        return nil;
    }
    pd.fail_on_binary_archive_miss = (options & MTLPipelineOptionFailOnBinaryArchiveMiss) != 0;

    std::string err;
    auto pipe = gDevice->new_render_pipeline(pd, &err);
    if (!pipe) {
        gDevice->flush_diag_rows(true);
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
        gDevice->flush_diag_rows(true);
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
    if (h->_rotation != 0u && [td respondsToSelector:@selector(setRotation:)]) {
        reinterpret_cast<void (*)(id, SEL, NSUInteger)>(objc_msgSend)(td, @selector(setRotation:), h->_rotation);
    } else if (h->_rotation != 0u && gDevice) {
        gDevice->record_error(snapmetal::runtime::SnapErrorCode::UnsupportedFmt, 0,
                              "rot bypass:shared_handle no setRotation: rot=" + std::to_string(h->_rotation));
    }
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
    } else if ([d isKindOfClass:[MTL4PrimitiveAccelerationStructureDescriptor class]]) {
        sz = gDevice->acceleration_structure_sizes(
            build_blas_desc_from_mtl4((MTL4PrimitiveAccelerationStructureDescriptor*)d));
    } else if ([d isKindOfClass:[MTL4InstanceAccelerationStructureDescriptor class]]) {
        sz = gDevice->acceleration_structure_sizes(
            build_tlas_desc_from_mtl4((MTL4InstanceAccelerationStructureDescriptor*)d));
    } else if ([d isKindOfClass:[MTL4IndirectInstanceAccelerationStructureDescriptor class]]) {
        sz = gDevice->acceleration_structure_sizes(
            build_indirect_tlas_desc_from_mtl4((MTL4IndirectInstanceAccelerationStructureDescriptor*)d));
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
    std::string hkey = h->_fnName.UTF8String ? h->_fnName.UTF8String : "";
    if ([(id)function isKindOfClass:[SnapMTLFunction class]] && ((SnapMTLFunction*)function)->_fn) {
        const auto& sf = ((SnapMTLFunction*)function)->_fn;
        if (!sf->specialized_name.empty()) hkey = sf->specialized_name;
        else if (!sf->name.empty()) hkey = sf->name;
    }
    h->_handleId = snap_function_handle_id(hkey);
    return h;
}
- (MTLSizeAndAlign)heapBufferSizeAndAlignWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
    (void)options;
    const NSUInteger aligned = (length + 255u) & ~255u;
    return MTLSizeAndAlign{aligned ? aligned : 256u, 256u};
}
- (MTLSizeAndAlign)heapTextureSizeAndAlignWithDescriptor:(MTLTextureDescriptor*)d {
    if (!d) return MTLSizeAndAlign{256u, 256u};
    const uint32_t mtl_fmt = static_cast<uint32_t>(d.pixelFormat);
    uint32_t ext_bw = 1u, ext_bh = 1u, ext_bpb = 0u;
    const bool sw_dec =
        snapmetal::runtime::sw_decoded_external_layout(mtl_fmt, &ext_bw, &ext_bh, &ext_bpb);
    const bool is_pvrtc = sw_dec && snapmetal::runtime::is_pvrtc_mtl_format(mtl_fmt);
    snapmetal::gmem::PixelFormat pf = snapmetal::gmem::PixelFormat::Invalid;
    bool srgb = false;
    uint32_t bpp = sw_dec ? ext_bpb : 4u;
    const bool mapped = !sw_dec && snapmetal::runtime::SnapDevice::map_mtl_pixel_format(
                                       mtl_fmt, &pf, &srgb, &bpp);
    if (bpp == 0u) bpp = 4u;
    const bool compressed = mapped && snapmetal::runtime::SnapDevice::is_compressed_format(pf);
    const bool blocked = compressed || sw_dec;
    uint32_t bw = sw_dec ? ext_bw : 1u;
    uint32_t bh = sw_dec ? ext_bh : 1u;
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
        blocked ? 64u : std::max<NSUInteger>(64u, 16u * static_cast<NSUInteger>(bpp));

    if (compressed) {
        const auto cl = snapmetal::a750::compute_compressed_mip_layout(
            static_cast<uint32_t>(w0), static_cast<uint32_t>(h0), static_cast<uint32_t>(dp0),
            bpp, bw, bh, static_cast<uint32_t>(mips), static_cast<uint32_t>(arr), 0u, is_3d);
        const uint64_t ctot = ((cl.total_bytes * static_cast<uint64_t>(samples)) + 255ull) & ~255ull;
        return MTLSizeAndAlign{static_cast<NSUInteger>(ctot ? ctot : 256u), 4096u};
    }
    uint64_t layer_bytes = 0u;
    for (NSUInteger l = 0u; l < mips; ++l) {
        const NSUInteger lw = std::max<NSUInteger>(1u, (l < 64u) ? (w0 >> l) : 1u);
        const NSUInteger lh = std::max<NSUInteger>(1u, (l < 64u) ? (h0 >> l) : 1u);
        const NSUInteger ld = is_3d ? std::max<NSUInteger>(1u, (l < 64u) ? (dp0 >> l) : 1u) : 1u;
        NSUInteger cols = blocked ? ((lw + bw - 1u) / bw) : lw;
        NSUInteger rows = blocked ? ((lh + bh - 1u) / bh) : lh;
        if (is_pvrtc) {
            cols = std::max<NSUInteger>(2u, cols);
            rows = std::max<NSUInteger>(2u, rows);
        }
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
    if (gDevice) {
        gDevice->stat_heaps_live.fetch_add(1u, std::memory_order_relaxed);
        gDevice->stat_heaps_declared_bytes.fetch_add(h->_size, std::memory_order_relaxed);
    }
    return (id<MTLHeap>)h;
}
// ---- Additional MTLDeviceSPI selectors required by iOS 27 frameworks ----
- (BOOL)supportPriorityBand { return NO; }
- (NSUInteger)doubleFPConfig { return 0u; }
- (NSUInteger)singleFPConfig { return 0x3fu; }
- (NSUInteger)halfFPConfig { return 0x3fu; }
- (NSUInteger)featureProfile {
    return 10000u + static_cast<NSUInteger>(snapmetal_max_apple_family());
}
- (BOOL)metalAssertionsEnabled { return NO; }
- (void)setMetalAssertionsEnabled:(BOOL)v { (void)v; }
- (BOOL)supportsSampleCount:(NSUInteger)count { return [self supportsTextureSampleCount:count]; }
- (BOOL)isSystemDefaultDevice { return YES; }
- (NSUInteger)gpuCoreCount { return 12u; }
- (id<MTLBuffer>)newBufferWithDescriptor:(id)desc {
    if (!desc) return nil;
    NSUInteger len = 0u;
    MTLResourceOptions opts = MTLResourceStorageModeShared;
    if ([desc respondsToSelector:@selector(length)]) {
        len = reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(desc, @selector(length));
    }
    if ([desc respondsToSelector:@selector(resourceOptions)]) {
        opts = reinterpret_cast<MTLResourceOptions (*)(id, SEL)>(objc_msgSend)(
            desc, @selector(resourceOptions));
    }
    return [(id<MTLDevice>)self newBufferWithLength:len options:opts];
}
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
    if (!base) {
        id<MTLBuffer> fallback = [self newBufferWithLength:allocSize options:MTLResourceStorageModeShared];
        if (snap_is_cls((id)fallback, gClsSnapBuffer)) {
            ((SnapMTLBuffer*)fallback)->_surface = (IOSurfaceRef)CFRetain(surface);
        }
        return fallback;
    }
    const uint32_t ios_id = IOSurfaceGetID(surface);
    CFRetain(surface);
    std::shared_ptr<void> pin(
        const_cast<void*>(static_cast<const void*>(surface)),
        [](void* p) {
            if (p) CFRelease(static_cast<CFTypeRef>(p));
        });
    auto b = gDevice->new_buffer_no_copy(base, allocSize,
                                         static_cast<uint32_t>(MTLResourceStorageModeShared),
                                         {}, ios_id, std::move(pin),
                                         /*host_pin_is_iosurface_ref=*/true);
    if (!b) return nil;
    mark_once(gMarkBuf, 0x6704u);
    SnapMTLBuffer* out = [SnapMTLBuffer new];
    out->_buf = std::move(b);
    out->_opts = MTLResourceStorageModeShared;
    out->_surface = (IOSurfaceRef)CFRetain(surface);
    return (id<MTLBuffer>)out;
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
- (NSDictionary*)memoryInfo {
    const uint64_t allocated = gDevice ? static_cast<uint64_t>(gDevice->current_allocated_size()) : 0ull;
    const uint64_t recommended = [self recommendedMaxWorkingSetSize];
    const uint64_t physical = [NSProcessInfo processInfo].physicalMemory;
    return @{
        @"AllocatedSize": @(allocated),
        @"RecommendedMaxWorkingSetSize": @(recommended),
        @"PhysicalMemory": @(physical),
    };
}
- (BOOL)supportsBackgroundAppRole { return NO; }
- (void)setDisableComputeEncoderCoalescing:(BOOL)disable { (void)disable; }
- (BOOL)enableConsistentPerfState:(NSUInteger)level {
    (void)level;
    return NO;
}
- (void)disableConsistentPerfState {}
- (BOOL)getConsistentPerfStateInfoAndReset:(uint64_t*)info {
    if (info) *info = 0ull;
    return NO;
}
- (id)getConsistentPerfStateMappingTable { return nil; }
// ---- Metal 4 & MTLTensor public MTLDevice methods (Stage 3b) ----
- (MTLSizeAndAlign)tensorSizeAndAlignWithDescriptor:(MTLTensorDescriptor*)d {
    if (!d) return MTLSizeAndAlign{0u, 64u};
    std::array<int64_t, snapmetal::mtl4::kMaxTensorRank> dims{};
    size_t rank = 0u;
    uint64_t sz = 0u, al = 64u;
    if (!snap_extract_extents(d.dimensions, &dims, &rank) ||
        !snapmetal::mtl4::compute_tensor_layout(dims.data(), rank,
                                                static_cast<int64_t>(d.dataType),
                                                &sz, &al, nullptr)) {
        return MTLSizeAndAlign{0u, 64u};
    }
    return MTLSizeAndAlign{static_cast<NSUInteger>(sz), static_cast<NSUInteger>(al)};
}
- (nullable id<MTLTensor>)newTensorWithDescriptor:(MTLTensorDescriptor*)d error:(NSError**)error {
    if (!d) { if (error) *error = make_mtl_error(@"nil MTLTensorDescriptor"); return nil; }
    const MTLSizeAndAlign sa = [self tensorSizeAndAlignWithDescriptor:d];
    if (sa.size == 0u) {
        if (error) *error = make_mtl_error(@"Unsupported tensor data type or dimensions");
        return nil;
    }
    id<MTLBuffer> buf = [self newBufferWithLength:sa.size options:d.resourceOptions];
    if (!buf) {
        if (error) *error = make_mtl_error(@"Failed to allocate tensor backing buffer");
        return nil;
    }
    return [buf newTensorWithDescriptor:d offset:0u error:error];
}
- (nullable id<MTLTensor>)newTensorWithDescriptor:(MTLTensorDescriptor*)d
                                      attachments:(MTLTensorBufferAttachments*)attachments
                                            error:(NSError**)error {
    if (!d || !attachments) {
        if (error) *error = make_mtl_error(@"nil tensor descriptor or attachments");
        return nil;
    }
    id<MTLBuffer> buf = [attachments bufferForPlane:MTLTensorPlaneTypeData];
    const NSUInteger off = [attachments offsetForPlane:MTLTensorPlaneTypeData];
    if (!buf) {
        if (error) *error = make_mtl_error(@"Missing data-plane buffer attachment");
        return nil;
    }
    return [buf newTensorWithDescriptor:d offset:off error:error];
}
- (nullable id<MTL4CommandAllocator>)newCommandAllocator {
    return [self newCommandAllocatorWithDescriptor:nil error:nil];
}
- (nullable id<MTL4CommandAllocator>)newCommandAllocatorWithDescriptor:(MTL4CommandAllocatorDescriptor*)d
                                                                 error:(NSError**)error {
    SnapMTL4CommandAllocator* a = [SnapMTL4CommandAllocator new];
    a->_label = (d && d.label) ? [d.label copy] : nil;
    if (error) *error = nil;
    return (id<MTL4CommandAllocator>)a;
}
- (nullable id<MTL4CommandQueue>)newMTL4CommandQueue {
    return [self newMTL4CommandQueueWithDescriptor:nil error:nil];
}
- (nullable id<MTL4CommandQueue>)newMTL4CommandQueueWithDescriptor:(MTL4CommandQueueDescriptor*)d
                                                             error:(NSError**)error {
    id<MTLCommandQueue> base = [self newCommandQueue];
    if (![base isKindOfClass:[SnapMTLCommandQueue class]]) {
        if (error) *error = make_mtl_error(@"Failed to create underlying command queue");
        return nil;
    }
    SnapMTL4CommandQueue* q4 = [SnapMTL4CommandQueue new];
    q4->_inner = (SnapMTLCommandQueue*)base;
    q4->_label = (d && d.label) ? [d.label copy] : nil;
    q4->_feedbackQueue = d ? d.feedbackQueue : nil;
    if (error) *error = nil;
    return (id<MTL4CommandQueue>)q4;
}
- (nullable id<MTL4CommandBuffer>)newCommandBuffer {
    if (!gDevice) return nil;
    SnapMTL4CommandBuffer* cb4 = [SnapMTL4CommandBuffer new];
    SnapMTLCommandQueue* q = [SnapMTLCommandQueue new];
    q->_q = gDevice->new_command_queue();
    if (!q->_q) return nil;
    cb4->_inner = (SnapMTLCommandBuffer*)[q commandBuffer];
    return (id<MTL4CommandBuffer>)cb4;
}
- (nullable id<MTL4ArgumentTable>)newArgumentTableWithDescriptor:(MTL4ArgumentTableDescriptor*)d
                                                           error:(NSError**)error {
    if (!d) { if (error) *error = make_mtl_error(@"nil MTL4ArgumentTableDescriptor"); return nil; }
    SnapMTL4ArgumentTable* tbl = [SnapMTL4ArgumentTable new];
    tbl->_label = d.label ? [d.label copy] : nil;
    tbl->_maxBuf = std::min<NSUInteger>(d.maxBufferBindCount, 32u);
    tbl->_maxTex = std::min<NSUInteger>(d.maxTextureBindCount, 128u);
    tbl->_maxSamp = std::min<NSUInteger>(d.maxSamplerStateBindCount, 16u);
    if (error) *error = nil;
    return (id<MTL4ArgumentTable>)tbl;
}
- (nullable id<MTLTextureViewPool>)newTextureViewPoolWithDescriptor:(MTLResourceViewPoolDescriptor*)d
                                                              error:(NSError**)error {
    if (!d) { if (error) *error = make_mtl_error(@"nil MTLResourceViewPoolDescriptor"); return nil; }
    SnapMTLTextureViewPool* p = [SnapMTLTextureViewPool new];
    p->_label = d.label ? [d.label copy] : nil;
    p->_count = d.resourceViewCount;
    p->_slots.assign(static_cast<size_t>(d.resourceViewCount), 0ull);
    if (error) *error = nil;
    return (id<MTLTextureViewPool>)p;
}
- (nullable id<MTL4Compiler>)newCompilerWithDescriptor:(MTL4CompilerDescriptor*)d
                                                 error:(NSError**)error {
    SnapMTL4Compiler* c = [SnapMTL4Compiler new];
    c->_label = (d && d.label) ? [d.label copy] : nil;
    c->_serializer = d ? d.pipelineDataSetSerializer : nil;
    if (error) *error = nil;
    return (id<MTL4Compiler>)c;
}
- (nullable id<MTL4Archive>)newArchiveWithURL:(NSURL*)url error:(NSError**)error {
    if (!url) { if (error) *error = make_mtl_error(@"nil archive URL"); return nil; }
    SnapMTL4Archive* a = [SnapMTL4Archive new];
    a->_url = [url copy];
    a->_compiler = [SnapMTL4Compiler new];
    if (gDevice && url.isFileURL && url.path.UTF8String) {
        std::string berr;
        auto ba = gDevice->new_binary_archive(url.path.UTF8String, "mtl4_archive", &berr);
        if (ba) a->_ba = std::move(ba);
    }
    if (error) *error = nil;
    return (id<MTL4Archive>)a;
}
- (nullable id<MTLBuffer>)newBufferWithLength:(NSUInteger)length
                                      options:(MTLResourceOptions)options
                      placementSparsePageSize:(MTLSparsePageSize)placementSparsePageSize {
    (void)length; (void)options; (void)placementSparsePageSize;
    // Honest: matches supportsPlacementSparse = NO (kernel lacks multi-VA page aliasing).
    return nil;
}
- (nullable id<MTL4CounterHeap>)newCounterHeapWithDescriptor:(MTL4CounterHeapDescriptor*)d
                                                       error:(NSError**)error {
    if (!d) { if (error) *error = make_mtl_error(@"nil MTL4CounterHeapDescriptor"); return nil; }
    SnapMTL4CounterHeap* h = [SnapMTL4CounterHeap new];
    h->_store = std::make_unique<snapmetal::mtl4::TimestampCounterHeap>(
        static_cast<int64_t>(d.type), static_cast<size_t>(d.count));
    if (error) *error = nil;
    return (id<MTL4CounterHeap>)h;
}
- (NSUInteger)sizeOfCounterHeapEntry:(MTL4CounterHeapType)type {
    return (type == MTL4CounterHeapTypeTimestamp) ? sizeof(MTL4TimestampHeapEntry) : 0u;
}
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
- (id<MTL4PipelineDataSetSerializer>)newPipelineDataSetSerializerWithDescriptor:(MTL4PipelineDataSetSerializerDescriptor*)d {
    SnapMTL4PipelineDataSetSerializer* s = [SnapMTL4PipelineDataSetSerializer new];
    s->_config = d ? d.configuration : MTL4PipelineDataSetSerializerConfigurationCaptureDescriptors;
    if (gDevice && (s->_config & MTL4PipelineDataSetSerializerConfigurationCaptureBinaries)) {
        std::string berr;
        s->_ba = gDevice->new_binary_archive("", "mtl4_dataset", &berr);
    }
    return (id<MTL4PipelineDataSetSerializer>)s;
}
// Optional shader-sample telemetry buffer SPIs referenced by AppleMetalGLRenderer.
// SnapMetal does not emit hardware shader-sample records, so report unmapped safely.
- (BOOL)mapShaderSampleBufferWithBuffer:(void*)buf
                               capacity:(size_t)capacity
                                   size:(size_t)size {
    (void)buf;
    (void)capacity;
    (void)size;
    return NO;
}
- (void)unmapShaderSampleBuffer {}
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

// Shared by the device plugin entry point and the host harness.
static void snap_register_wrapper_classes() {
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
}

/// Creates the MTLDevice object (`gDeviceObject`) for the already opened `gDevice`.
static bool snap_create_device_object() {
    Class base = objc_getClass("_MTLDevice");
    if (!base) base = [NSObject class];
    Class cls = objc_allocateClassPair(base, "SnapMetalDevice", 0);
    if (!cls) return false;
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
    if (!gDeviceObject) return false;
    if ([gDeviceObject respondsToSelector:@selector(initLimits)]) {
        [gDeviceObject initLimits];
    }
    if ([gDeviceObject respondsToSelector:@selector(initFeatureQueries)]) {
        [gDeviceObject initFeatureQueries];
    }
    if ([gDeviceObject respondsToSelector:@selector(initGPUFamilySupport)]) {
        [gDeviceObject initGPUFamilySupport];
    }
    return true;
}

#if defined(SNAPMETAL_HOST_HARNESS)
// Host test entry (macOS, mock KMD): the same Objective-C device object the plugin hands to Metal,
// over SnapDevice::open_mock(), so system frameworks (MPS ...) and tests can drive the bundle's
// Metal layer on the build machine. Never compiled into the device build.
extern "C" id snapmetal_host_harness_device(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        snap_register_wrapper_classes();
        auto owned = snapmetal::runtime::SnapDevice::open_mock();
        if (!owned) return;
        gDevice = owned.release();
        (void)snap_create_device_object();
    });
    return gDeviceObject;
}
extern "C" void* snapmetal_host_harness_runtime(void) { return gDevice; }
/// Copies the bytes SnapMetal holds for one level / slice of a 4-byte-per-pixel texture (what the
/// GPU would sample), `width * 4` bytes per row. False if `tex` is not such a SnapMetal texture.
extern "C" bool snapmetal_host_harness_read_rgba8(id tex, uint32_t level, uint32_t slice, uint8_t* out,
                                                  uint32_t out_pitch, int* out_srgb) {
    if (!tex || ![tex isKindOfClass:[SnapMTLTexture class]] || !out) return false;
    const auto& t = ((SnapMTLTexture*)tex)->_tex;
    if (!t || snapmetal::gmem::pixel_format_cpp(t->snap_format) != 4u || t->is_tile3()) return false;
    if (level >= t->effective_mip_levels() || slice >= t->total_slices()) return false;
    const auto* base = static_cast<const uint8_t*>(t->cpu_base());
    if (!base) return false;
    const uint32_t w = t->mip_width(level);
    const uint32_t h = t->mip_height(level);
    const size_t off = static_cast<size_t>(t->mip_offset(level, slice));
    const size_t pitch = static_cast<size_t>(t->mip_pitch(level));
    if (out_pitch < w * 4u || off + (static_cast<size_t>(h) - 1u) * pitch + w * 4u > t->backing_bytes()) return false;
    for (uint32_t y = 0u; y < h; ++y) {
        std::memcpy(out + static_cast<size_t>(y) * out_pitch, base + off + static_cast<size_t>(y) * pitch, w * 4u);
    }
    if (out_srgb) *out_srgb = t->srgb ? 1 : 0;
    return true;
}
#endif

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
        snap_register_wrapper_classes();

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
        snapmetal_install_maps_layer_probe();

        if (!snap_create_device_object()) return;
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
