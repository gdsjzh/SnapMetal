// Xiaomi 14 (houji, 1200x2670 @3x = 400x890 pt) Display R-Corner & Compact Dynamic Island Hooks
// Compiled with -fno-objc-arc for exact MRC/ABI control over objc_msgSend trampolines.
//
// Why this exists (100% verified on iOS 27 24A446 ARM64e):
//  1. MobileGestalt parses ADT display-corner-radius = 124/3 (41.333 pt) cleanly,
//     but +[UISDeviceContext(SpringBoard) sb_defaultContext] unconditionally overwrites
//     UISDeviceContextDeviceCornerRadiusKey with SBHDisplayCornerRadiusForScreenType(21) = 55.0 pt.
//  2. SBUISystemApertureLayoutMetrics hardcodes inert island width = 125.33 pt (subtype 2556) or
//     94.67 pt (iPhone 18 Pro) and height = 36.67 pt, top inset = 11.33 pt (34 px), while
//     +[UISDisplaySingleRectShape(SpringBoard) sb_displayShapeForScreenType:21] hardcodes
//     x=402 px (3.5 pt off-center on 1200 px screen), y=34 px, w=375 px, h=110 px.
//  3. Hooking these 7 selectors in SpringBoard (and UIScreen corner radius guard in UIKit clients)
//     aligns R-corners, app-open animations, Dynamic Island pill, privacy dot, and Status Bar
//     cleanly across the entire OS. Optional overrides in /private/var/preferences/com.apple.springboard.plist
//     (or /private/var/mobile/Library/Preferences/com.apple.springboard.plist):
//       HoujiDisplayCornerRadiusPt (default 41.333333 = 124 px)
//       HoujiIslandWidthPt         (default 78.0      = 234 px, smaller than iPhone 18 Pro's 284 px)
//       HoujiIslandHeightPt        (default 36.666667 = 110 px, full native thickness)
//       HoujiIslandTopInsetPt      (default 9.333333  = 28 px, 6 px higher than 34 px default)
//  4. Channel B (iOS 26/27 Solarium concentric / secondary-screen corners): SpringBoard pushes
//     55.0 pt into FBSSceneSettings.cornerRadiusConfiguration via 7 calls to
//     _SBHDisplayCornerMetricsForScreenType(21) -> -[BSCornerRadiusConfiguration sbh_initWithCornerMetrics:].
//     UIKitCore's UIWindowScene._UICornerProvider reads that for _UIParallaxTransitionCardView,
//     UISheetPresentationController / UIDropShadowView, hosted Settings subpages, popovers, and
//     SwiftUI ConcentricRectangle. Hooking sbh_initWithCornerMetrics: + SBSceneSettingsUpdater
//     + sweeping early FBSceneManager scenes fixes secondary screens across every system & 3rd-party app.

#import <CoreFoundation/CoreFoundation.h>
#import <CoreGraphics/CGGeometry.h>
#import <Foundation/Foundation.h>
#import <dispatch/dispatch.h>
#import <objc/message.h>
#import <objc/runtime.h>
#import <os/log.h>

#include "houji_display_hooks.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <mach-o/loader.h>
#include <notify.h>
#include <stdlib.h>
#include <unistd.h>

namespace {

// Defaults (exact @3x pixel-snapped points for Xiaomi 14 1200x2670 = 400x890 pt)
constexpr double kDefaultScreenWidthPt = 400.0;
constexpr double kDefaultCornerRadiusPt = 124.0 / 3.0;    // 41.333333 pt = 124 px
constexpr double kDefaultIslandWidthPt = 78.0;            // 234 px (< iPhone 18 Pro 284 px)
constexpr double kDefaultIslandHeightPt = 110.0 / 3.0;    // 36.666667 pt = 110 px (full native thickness)
constexpr double kDefaultIslandTopInsetPt = 28.0 / 3.0;   // 9.333333 pt = 28 px (6 px above 34 px default)
constexpr NSUInteger kHoujiScreenType = 21u;              // SBHScreenType matched by 400x890

// ARM64 HFA layout of SBHCornerMetrics verified in SpringBoardHome 0x1c4f91b8c (passed in d0..d3)
struct SBHCornerMetrics {
    CGFloat topLeft;
    CGFloat bottomLeft;
    CGFloat bottomRight;
    CGFloat topRight;
};

// 24A446 SpringBoard.framework/SpringBoard LC_UUID and unslid _SBScreenDisplayCornerRadius offset
constexpr uint8_t kSpringBoard24A446Uuid[16] = {
    0xa6, 0x5b, 0x93, 0x09, 0x2a, 0x11, 0x3a, 0x22,
    0x85, 0xb3, 0xc5, 0x7f, 0x56, 0x63, 0x78, 0xb0,
};
constexpr uintptr_t kSpringBoard24A446CornerRadiusOffset = 0x4c3ed110ULL;

double gCornerRadiusPt = kDefaultCornerRadiusPt;
double gIslandWidthPt = kDefaultIslandWidthPt;
double gIslandHeightPt = kDefaultIslandHeightPt;
double gIslandTopInsetPt = kDefaultIslandTopInsetPt;

std::atomic<bool> gHookedDefaultContext{false};
std::atomic<bool> gHookedAppSupportContext{false};
std::atomic<bool> gHookedApertureMetrics{false};
std::atomic<bool> gHookedDisplayShape{false};
std::atomic<bool> gHookedCornerMetrics{false};
std::atomic<bool> gHookedBsCornerInit{false};
std::atomic<bool> gHookedSceneSettingsUpdater{false};
std::atomic<bool> gRefreshedEarlyScenes{false};
std::atomic<bool> gScheduledApertureRefresh{false};
std::atomic<bool> gHookedUIScreen{false};
std::atomic<bool> gHookedUIScreenPublicCorner{false};
std::atomic<bool> gHookedUIScreenScreenCorner{false};
std::atomic<bool> gHookedExclusionArea{false};
std::atomic<bool> gHookedCADisplayCorner{false};
std::atomic<bool> gHookedCAWindowServerDisplayCorner{false};
std::atomic<bool> gHookedClassicMode{false};
std::atomic<bool> gHookedBezelEffects{false};
std::atomic<bool> gHookedVolumeHudRightEdge{false};
std::atomic<bool> gPatchedSbCornerStatic{false};
std::atomic<bool> gStartedBackboardOrientBridge{false};
std::atomic<int32_t> gLastOrientSent{0};
std::atomic<bool> gOrientDispatchInFlight{false};

using FnId0 = id (*)(id, SEL);
using FnIdU = id (*)(id, SEL, NSUInteger);
using FnIdCornerMetrics = id (*)(id, SEL, SBHCornerMetrics);
using FnId4F = id (*)(id, SEL, CGFloat, CGFloat, CGFloat, CGFloat);
using FnVoidId = void (*)(id, SEL, id);
using FnDouble0 = CGFloat (*)(id, SEL);
using FnSize0 = CGSize (*)(id, SEL);
using FnRect0 = CGRect (*)(id, SEL);
using FnAxis0 = NSInteger (*)(id, SEL);
using FnElasticCenter = CGPoint (*)(id, SEL, NSInteger, CGSize, CGRect);

FnId0 gOrigSbDefaultContext = nullptr;
FnId0 gOrigMainDeviceContext = nullptr;
FnIdU gOrigDisplayShapeForScreenType = nullptr;
FnId0 gOrigThisDeviceDisplayShape = nullptr;
FnIdCornerMetrics gOrigSbhInitWithCornerMetrics = nullptr;
FnId4F gOrigBsCornerInit = nullptr;
FnVoidId gOrigSetCornerRadiusConfiguration = nullptr;
FnDouble0 gOrigUIScreenCornerRadius = nullptr;
FnDouble0 gOrigUIScreenCornerRadiusIgnoringZoom = nullptr;
FnDouble0 gOrigUIScreenPublicDisplayCornerRadius = nullptr;
FnDouble0 gOrigUIScreenScreenCornerRadius = nullptr;
FnId0 gOrigUIScreenExclusionArea = nullptr;
FnDouble0 gOrigCADisplayCornerRadius = nullptr;
FnDouble0 gOrigCAWindowServerDisplayCornerRadius = nullptr;
FnElasticCenter gOrigElasticCenter = nullptr;

thread_local bool tInBsCornerInit = false;

BOOL swizzled_deviceSupportsHWButtonBezelEffects(id, SEL) {
    return YES;
}

NSUInteger swizzled_volumeAttachmentIgnoredOrientations(id, SEL) {
    // Stock iPhone (left-edge volume buttons) returns 8 (LandscapeRight).
    // Xiaomi 14 has all 3 physical buttons on the RIGHT edge -> mirror to 16 (LandscapeLeft).
    return 16u;
}

CGPoint swizzled_elasticCenterForState(id self, SEL _cmd, NSInteger state, CGSize sliderSize, CGRect bounds) {
    CGPoint pt = gOrigElasticCenter ? gOrigElasticCenter(self, _cmd, state, sliderSize, bounds) : CGPoint{0.0, 0.0};
    static Class sVolCls = nil;
    if (!sVolCls) sVolCls = objc_getClass("SBElasticVolumeViewController");
    if (sVolCls && [self isKindOfClass:sVolCls]) {
        SEL axisSel = sel_registerName("axis");
        if ([self respondsToSelector:axisSel] &&
            ((FnAxis0)objc_msgSend)(self, axisSel) == 2) {
            // Mirror portrait Volume HUD center (both offscreen state 0 and onscreen states 1..3)
            // from LEFT edge to RIGHT edge so it aligns with Xiaomi 14's right-side volume rocker
            // and moves smoothly leftward in lockstep with DropletUI's right-edge bezel bulge.
            pt.x = bounds.origin.x + bounds.size.width - pt.x;
        }
    }
    return pt;
}

BOOL swizzled_isClassic(id, SEL) {
    return NO;
}

long long swizzled_classicModeNone(id, SEL) {
    return 0;
}

long long swizzled_classicModeForExt(id, SEL, id) {
    return 0;
}

BOOL swizzled_classicAppFullScreen(id, SEL) {
    return YES;
}

double clampDouble(double v, double lo, double hi) {
    if (std::isnan(v) || std::isinf(v)) return lo;
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

double snapTo3xPt(double pt) {
    return std::round(pt * 3.0) / 3.0;
}

bool readPrefDouble(NSDictionary *dict, NSString *key, double *outVal) {
    if (!dict || !key || !outVal) return false;
    id obj = [dict objectForKey:key];
    if ([obj isKindOfClass:[NSNumber class]]) {
        *outVal = [(NSNumber *)obj doubleValue];
        return true;
    }
    return false;
}

void loadDisplayConfigOnce() {
    static dispatch_once_t sCfgOnce;
    dispatch_once(&sCfgOnce, ^{
        double corner = kDefaultCornerRadiusPt;
        using FnMgGetFloat32 = float (*)(CFStringRef, float);
        static const FnMgGetFloat32 fnMgFloat =
            reinterpret_cast<FnMgGetFloat32>(dlsym(RTLD_DEFAULT, "MGGetFloat32Answer"));
        if (fnMgFloat) {
            const float mgR = fnMgFloat(CFSTR("DeviceCornerRadius"), 0.0f);
            if (mgR >= 10.0f && mgR <= 50.0f) {
                corner = static_cast<double>(mgR);
            }
        }

        double islandW = kDefaultIslandWidthPt;
        double islandH = kDefaultIslandHeightPt;
        double islandY = kDefaultIslandTopInsetPt;

        const char *prog = getprogname();
        const bool canReadSbPrefs =
            prog && (std::strcmp(prog, "SpringBoard") == 0 || std::strcmp(prog, "backboardd") == 0);
        NSArray *paths = canReadSbPrefs ? @[
            @"/private/var/preferences/com.apple.springboard.plist",
            @"/private/var/mobile/Library/Preferences/com.apple.springboard.plist",
        ] : @[];
        for (NSString *path in paths) {
            NSDictionary *prefs = [NSDictionary dictionaryWithContentsOfFile:path];
            if (![prefs isKindOfClass:[NSDictionary class]]) continue;
            double v = 0.0;
            if (readPrefDouble(prefs, @"HoujiDisplayCornerRadiusPt", &v)) {
                corner = clampDouble(v, 10.0, 62.0);
            }
            if (readPrefDouble(prefs, @"HoujiIslandWidthPt", &v)) {
                islandW = snapTo3xPt(clampDouble(v, 54.0, 140.0));
            }
            if (readPrefDouble(prefs, @"HoujiIslandHeightPt", &v)) {
                islandH = snapTo3xPt(clampDouble(v, 28.0, 44.0));
            }
            if (readPrefDouble(prefs, @"HoujiIslandTopInsetPt", &v)) {
                islandY = snapTo3xPt(clampDouble(v, 2.0, 24.0));
            }
        }

        gCornerRadiusPt = corner;
        gIslandWidthPt = islandW;
        gIslandHeightPt = islandH;
        gIslandTopInsetPt = islandY;
    });
}

NSString *resolveCornerRadiusKey() {
    static NSString *sKey = nil;
    static dispatch_once_t sKeyOnce;
    dispatch_once(&sKeyOnce, ^{
        NSString *const *sym =
            reinterpret_cast<NSString *const *>(dlsym(RTLD_DEFAULT, "UISDeviceContextDeviceCornerRadiusKey"));
        if (sym && *sym) {
            sKey = [*sym retain];
        } else {
            sKey = [@"UISDeviceContextDeviceCornerRadiusKey" retain];
        }
    });
    return sKey;
}

id applyCornerRadiusToDeviceContext(id ctx) {
    if (!ctx) return nil;
    NSString *key = resolveCornerRadiusKey();
    if (!key) return ctx;
    SEL setSel = sel_registerName("setDeviceInfoValue:forKey:");
    NSNumber *radiusNum = [NSNumber numberWithDouble:gCornerRadiusPt];
    if ([ctx respondsToSelector:setSel]) {
        ((void (*)(id, SEL, id, id))objc_msgSend)(ctx, setSel, radiusNum, key);
        return ctx;
    }
    SEL mutCopySel = sel_registerName("mutableCopy");
    if ([ctx respondsToSelector:mutCopySel]) {
        id mctx = ((id (*)(id, SEL))objc_msgSend)(ctx, mutCopySel);
        if (mctx && [mctx respondsToSelector:setSel]) {
            ((void (*)(id, SEL, id, id))objc_msgSend)(mctx, setSel, radiusNum, key);
            return [mctx autorelease];
        }
        [mctx release];
    }
    return ctx;
}

id swizzled_sb_defaultContext(id self, SEL _cmd) {
    id ctx = gOrigSbDefaultContext ? gOrigSbDefaultContext(self, _cmd) : nil;
    return applyCornerRadiusToDeviceContext(ctx);
}

id swizzled_main_deviceContext(id self, SEL _cmd) {
    id ctx = gOrigMainDeviceContext ? gOrigMainDeviceContext(self, _cmd) : nil;
    return applyCornerRadiusToDeviceContext(ctx);
}

CGSize swizzled_sensorRegionSize(id, SEL) {
    return CGSizeMake(gIslandWidthPt, gIslandHeightPt);
}

CGFloat swizzled_minimumScreenEdgeInset(id, SEL) {
    return static_cast<CGFloat>(gIslandTopInsetPt);
}

CGRect swizzled_interSensorRegionInWindowSpace(id self, SEL) {
    double screenW = kDefaultScreenWidthPt;
    SEL nativeSizeSel = sel_registerName("_deviceNativeScreenSizeInPoints");
    if ([self respondsToSelector:nativeSizeSel]) {
        const CGSize sz = ((CGSize (*)(id, SEL))objc_msgSend)(self, nativeSizeSel);
        if (sz.width >= 300.0 && sz.width <= 600.0) {
            screenW = sz.width;
        }
    }
    const double interW = snapTo3xPt(std::fmax(12.0, gIslandWidthPt * 0.30));
    const double x = snapTo3xPt((screenW - interW) * 0.5);
    return CGRectMake(x, gIslandTopInsetPt, interW, gIslandHeightPt);
}

id sharedCustomDisplayShape(Class shapeCls) {
    static id sCustomShape = nil;
    static dispatch_once_t sShapeOnce;
    if (shapeCls) {
        dispatch_once(&sShapeOnce, ^{
            const double x = snapTo3xPt((kDefaultScreenWidthPt - gIslandWidthPt) * 0.5);
            const CGRect rect = CGRectMake(x, gIslandTopInsetPt, gIslandWidthPt, gIslandHeightPt);
            id raw = ((id (*)(id, SEL))objc_msgSend)((id)shapeCls, sel_registerName("alloc"));
            if (raw) {
                sCustomShape = ((id (*)(id, SEL, CGRect))objc_msgSend)(
                    raw, sel_registerName("initWithRect:"), rect);
            }
        });
    }
    return sCustomShape;
}

id swizzled_sb_displayShapeForScreenType(id self, SEL _cmd, NSUInteger screenType) {
    if (screenType == kHoujiScreenType) {
        id custom = sharedCustomDisplayShape((Class)self);
        if (custom) return custom;
    }
    return gOrigDisplayShapeForScreenType ? gOrigDisplayShapeForScreenType(self, _cmd, screenType) : nil;
}

id swizzled_sb_thisDeviceDisplayShape(id self, SEL _cmd) {
    id custom = sharedCustomDisplayShape((Class)self);
    if (custom) return custom;
    return gOrigThisDeviceDisplayShape ? gOrigThisDeviceDisplayShape(self, _cmd) : nil;
}

bool isStockDisplayCornerRadius(CGFloat r) {
    const double d = static_cast<double>(r);
    // Clamp only stock iPhone display corner radii ([46, 70] pt, e.g. 47.33/48/55/62 pt)
    // while leaving normal UI element radii (e.g. 8/12/20 pt) completely untouched.
    return d >= 46.0 && d <= 70.0 && std::fabs(d - gCornerRadiusPt) > 0.25;
}

CGFloat fixCornerValue(CGFloat r) {
    return isStockDisplayCornerRadius(r) ? static_cast<CGFloat>(gCornerRadiusPt) : r;
}

id clampedCornerRadiusConfigIfNeeded(id cfg) {
    if (!cfg) return nil;
    SEL selTL = sel_registerName("topLeft");
    SEL selBL = sel_registerName("bottomLeft");
    SEL selBR = sel_registerName("bottomRight");
    SEL selTR = sel_registerName("topRight");
    if (![cfg respondsToSelector:selTL] || ![cfg respondsToSelector:selBL] ||
        ![cfg respondsToSelector:selBR] || ![cfg respondsToSelector:selTR]) {
        return cfg;
    }
    const CGFloat tl = ((CGFloat (*)(id, SEL))objc_msgSend)(cfg, selTL);
    const CGFloat bl = ((CGFloat (*)(id, SEL))objc_msgSend)(cfg, selBL);
    const CGFloat br = ((CGFloat (*)(id, SEL))objc_msgSend)(cfg, selBR);
    const CGFloat tr = ((CGFloat (*)(id, SEL))objc_msgSend)(cfg, selTR);
    if (!isStockDisplayCornerRadius(tl) && !isStockDisplayCornerRadius(bl) &&
        !isStockDisplayCornerRadius(br) && !isStockDisplayCornerRadius(tr)) {
        return cfg;
    }
    Class cls = objc_getClass("BSCornerRadiusConfiguration");
    SEL initSel = sel_registerName("initWithTopLeft:bottomLeft:bottomRight:topRight:");
    if (!cls || ![cls instancesRespondToSelector:initSel]) return cfg;
    id raw = ((id (*)(id, SEL))objc_msgSend)((id)cls, sel_registerName("alloc"));
    if (!raw) return cfg;
    id rebuilt = ((id (*)(id, SEL, CGFloat, CGFloat, CGFloat, CGFloat))objc_msgSend)(
        raw, initSel, fixCornerValue(tl), fixCornerValue(bl), fixCornerValue(br), fixCornerValue(tr));
    return rebuilt ? [rebuilt autorelease] : cfg;
}

id swizzled_bsCornerInit(id self, SEL _cmd, CGFloat tl, CGFloat bl, CGFloat br, CGFloat tr) {
    if (tInBsCornerInit) {
        return gOrigBsCornerInit ? gOrigBsCornerInit(self, _cmd, tl, bl, br, tr) : nil;
    }
    tInBsCornerInit = true;
    tl = fixCornerValue(tl);
    bl = fixCornerValue(bl);
    br = fixCornerValue(br);
    tr = fixCornerValue(tr);
    id res = gOrigBsCornerInit ? gOrigBsCornerInit(self, _cmd, tl, bl, br, tr) : nil;
    tInBsCornerInit = false;
    return res;
}

id swizzled_sbh_initWithCornerMetrics(id self, SEL _cmd, SBHCornerMetrics m) {
    m.topLeft = fixCornerValue(m.topLeft);
    m.bottomLeft = fixCornerValue(m.bottomLeft);
    m.bottomRight = fixCornerValue(m.bottomRight);
    m.topRight = fixCornerValue(m.topRight);
    return gOrigSbhInitWithCornerMetrics ? gOrigSbhInitWithCornerMetrics(self, _cmd, m) : nil;
}

void swizzled_setCornerRadiusConfiguration(id self, SEL _cmd, id cfg) {
    id fixed = clampedCornerRadiusConfigIfNeeded(cfg);
    if (gOrigSetCornerRadiusConfiguration) {
        gOrigSetCornerRadiusConfiguration(self, _cmd, fixed);
    }
}

void scheduleEarlyScenesCornerRadiusSweep() {
    if (gRefreshedEarlyScenes.exchange(true, std::memory_order_acq_rel)) return;
    dispatch_async(dispatch_get_main_queue(), ^{
        @autoreleasepool {
            Class mgrCls = objc_getClass("FBSceneManager");
            SEL sharedSel = sel_registerName("sharedInstance");
            if (!mgrCls || ![mgrCls respondsToSelector:sharedSel]) return;
            id mgr = ((id (*)(id, SEL))objc_msgSend)((id)mgrCls, sharedSel);
            SEL scenesSel = sel_registerName("scenes");
            if (!mgr || ![mgr respondsToSelector:scenesSel]) return;
            id scenesObj = ((id (*)(id, SEL))objc_msgSend)(mgr, scenesSel);
            if (![scenesObj respondsToSelector:@selector(countByEnumeratingWithState:objects:count:)]) return;

            SEL settingsSel = sel_registerName("settings");
            SEL cornerSel = sel_registerName("cornerRadiusConfiguration");
            SEL setCornerSel = sel_registerName("setCornerRadiusConfiguration:");
            SEL updateSel = sel_registerName("updateSettingsWithBlock:");
            unsigned updated = 0u;

            for (id scene in scenesObj) {
                if (![scene respondsToSelector:settingsSel] || ![scene respondsToSelector:updateSel]) continue;
                id settings = ((id (*)(id, SEL))objc_msgSend)(scene, settingsSel);
                if (!settings || ![settings respondsToSelector:cornerSel]) continue;
                id curCfg = ((id (*)(id, SEL))objc_msgSend)(settings, cornerSel);
                id fixedCfg = clampedCornerRadiusConfigIfNeeded(curCfg);
                if (!fixedCfg || fixedCfg == curCfg) continue;
                ((void (*)(id, SEL, void (^)(id)))objc_msgSend)(scene, updateSel, ^(id mutableSettings) {
                    if (mutableSettings && [mutableSettings respondsToSelector:setCornerSel]) {
                        ((void (*)(id, SEL, id))objc_msgSend)(mutableSettings, setCornerSel, fixedCfg);
                    }
                });
                updated++;
            }
            if (updated > 0u) {
                os_log(OS_LOG_DEFAULT,
                       "H27-DISPLAY-HOOK: refreshed %u early FBScene cornerRadiusConfigurations -> %.3f pt",
                       updated, gCornerRadiusPt);
            }
        }
    });
}

id extractApertureVCFromControllerOrProxy(id obj) {
    if (!obj) return nil;
    SEL ctrlSel = sel_registerName("controller");
    if ([obj respondsToSelector:ctrlSel]) {
        id unwrapped = ((id (*)(id, SEL))objc_msgSend)(obj, ctrlSel);
        if (unwrapped) obj = unwrapped;
    }
    Ivar vcIvar = class_getInstanceVariable(object_getClass(obj), "_systemApertureViewController");
    if (!vcIvar) return nil;
    return object_getIvar(obj, vcIvar);
}

void collectUniqueApertureVC(id vc, id *outList, unsigned *count, unsigned maxCount) {
    if (!vc || !outList || !count || *count >= maxCount) return;
    for (unsigned i = 0u; i < *count; ++i) {
        if (outList[i] == vc) return;
    }
    outList[(*count)++] = vc;
}

void refreshSystemApertureControllersOnMain(unsigned attempt) {
    @autoreleasepool {
        Class appCls = objc_getClass("UIApplication");
        SEL sharedSel = sel_registerName("sharedApplication");
        if (!appCls || ![appCls respondsToSelector:sharedSel]) {
            if (attempt < 4u) {
                dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(1500000000LL * (attempt + 1u))),
                               dispatch_get_main_queue(), ^{
                                   refreshSystemApertureControllersOnMain(attempt + 1u);
                               });
            }
            return;
        }
        id app = ((id (*)(id, SEL))objc_msgSend)((id)appCls, sharedSel);
        if (!app) {
            if (attempt < 4u) {
                dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(1500000000LL * (attempt + 1u))),
                               dispatch_get_main_queue(), ^{
                                   refreshSystemApertureControllersOnMain(attempt + 1u);
                               });
            }
            return;
        }

        id vcs[16] = {};
        unsigned vcCount = 0u;

        // Path A: [UIApplication.sharedApplication embeddedDisplayWindowScene].systemApertureController
        SEL wsSel = sel_registerName("embeddedDisplayWindowScene");
        SEL sacSel = sel_registerName("systemApertureController");
        if ([app respondsToSelector:wsSel]) {
            id ws = ((id (*)(id, SEL))objc_msgSend)(app, wsSel);
            if (ws && [ws respondsToSelector:sacSel]) {
                id ctrl = ((id (*)(id, SEL))objc_msgSend)(ws, sacSel);
                collectUniqueApertureVC(extractApertureVCFromControllerOrProxy(ctrl), vcs, &vcCount, 16u);
            }
        }

        // Path B: [UIApplication.sharedApplication systemApertureCoordinator]->_windowSceneToControllerProxies
        SEL coordSel = sel_registerName("systemApertureCoordinator");
        if ([app respondsToSelector:coordSel]) {
            id coord = ((id (*)(id, SEL))objc_msgSend)(app, coordSel);
            if (coord) {
                Ivar mapIvar =
                    class_getInstanceVariable(object_getClass(coord), "_windowSceneToControllerProxies");
                id map = mapIvar ? object_getIvar(coord, mapIvar) : nil;
                SEL enumSel = sel_registerName("objectEnumerator");
                if (map && [map respondsToSelector:enumSel]) {
                    id enumerator = ((id (*)(id, SEL))objc_msgSend)(map, enumSel);
                    SEL nextSel = sel_registerName("nextObject");
                    if (enumerator && [enumerator respondsToSelector:nextSel]) {
                        while (id proxy = ((id (*)(id, SEL))objc_msgSend)(enumerator, nextSel)) {
                            collectUniqueApertureVC(
                                extractApertureVCFromControllerOrProxy(proxy), vcs, &vcCount, 16u);
                        }
                    }
                }
            }
        }

        SEL invSel = sel_registerName("_invalidatePreferencesForReason:");
        SEL updSel = sel_registerName("_updatePreferencesIfNecessary");
        SEL viewSel = sel_registerName("view");
        SEL needsSel = sel_registerName("setNeedsLayout");
        SEL layoutSel = sel_registerName("layoutIfNeeded");
        unsigned refreshed = 0u;
        unsigned stackPending = 0u;

        for (unsigned i = 0u; i < vcCount; ++i) {
            id vc = vcs[i];
            if (![vc respondsToSelector:invSel] || ![vc respondsToSelector:updSel]) continue;
            // Verify _preferencesStack is already initialized (viewDidLoad completed); otherwise retry.
            Ivar stackIvar = class_getInstanceVariable(object_getClass(vc), "_preferencesStack");
            if (stackIvar && object_getIvar(vc, stackIvar) == nil) {
                stackPending++;
                continue;
            }
            ((void (*)(id, SEL, unsigned int))objc_msgSend)(vc, invSel, 0x8u);
            ((void (*)(id, SEL))objc_msgSend)(vc, updSel);
            if ([vc respondsToSelector:viewSel]) {
                id view = ((id (*)(id, SEL))objc_msgSend)(vc, viewSel);
                if (view) {
                    if ([view respondsToSelector:needsSel]) {
                        ((void (*)(id, SEL))objc_msgSend)(view, needsSel);
                    }
                    if ([view respondsToSelector:layoutSel]) {
                        ((void (*)(id, SEL))objc_msgSend)(view, layoutSel);
                    }
                }
            }
            refreshed++;
        }

        if (refreshed > 0u) {
            os_log(OS_LOG_DEFAULT,
                   "H27-DISPLAY-HOOK: refreshed %u SBSystemApertureViewController(s) (attempt=%u) "
                   "-> %.2fx%.3fpt@y=%.2fpt",
                   refreshed, attempt, gIslandWidthPt, gIslandHeightPt, gIslandTopInsetPt);
        }

        // Retry if SB-systemAperture has not finished initial setup yet (early-load path).
        if ((refreshed == 0u || stackPending > 0u) && attempt < 4u) {
            const int64_t delayNs = (attempt == 0u) ? 1500000000LL : (2000000000LL * attempt);
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, delayNs), dispatch_get_main_queue(), ^{
                refreshSystemApertureControllersOnMain(attempt + 1u);
            });
        }
    }
}

void scheduleSystemApertureRefresh() {
    if (gScheduledApertureRefresh.exchange(true, std::memory_order_acq_rel)) return;
    dispatch_async(dispatch_get_main_queue(), ^{
        refreshSystemApertureControllersOnMain(0u);
    });
}

CGFloat swizzled_uiScreenCornerRadius(id self, SEL _cmd) {
    const CGFloat r = gOrigUIScreenCornerRadius ? gOrigUIScreenCornerRadius(self, _cmd) : 0.0;
    return fixCornerValue(r);
}

CGFloat swizzled_uiScreenCornerRadiusIgnoringZoom(id self, SEL _cmd) {
    const CGFloat r =
        gOrigUIScreenCornerRadiusIgnoringZoom ? gOrigUIScreenCornerRadiusIgnoringZoom(self, _cmd) : 0.0;
    return fixCornerValue(r);
}

CGFloat swizzled_uiScreenPublicDisplayCornerRadius(id self, SEL _cmd) {
    const CGFloat r =
        gOrigUIScreenPublicDisplayCornerRadius ? gOrigUIScreenPublicDisplayCornerRadius(self, _cmd) : 0.0;
    return fixCornerValue(r);
}

CGFloat swizzled_uiScreenScreenCornerRadius(id self, SEL _cmd) {
    const CGFloat r =
        gOrigUIScreenScreenCornerRadius ? gOrigUIScreenScreenCornerRadius(self, _cmd) : 0.0;
    return fixCornerValue(r);
}

CGFloat swizzled_caDisplayCornerRadius(id self, SEL _cmd) {
    const CGFloat r = gOrigCADisplayCornerRadius ? gOrigCADisplayCornerRadius(self, _cmd) : 0.0;
    return fixCornerValue(r);
}

CGFloat swizzled_caWindowServerDisplayCornerRadius(id self, SEL _cmd) {
    const CGFloat r = gOrigCAWindowServerDisplayCornerRadius
                          ? gOrigCAWindowServerDisplayCornerRadius(self, _cmd)
                          : 0.0;
    return fixCornerValue(r);
}

id swizzled_uiScreenExclusionArea(id self, SEL _cmd) {
    id orig = gOrigUIScreenExclusionArea ? gOrigUIScreenExclusionArea(self, _cmd) : nil;
    if (!orig) return nil;
    Class singleRectCls = objc_getClass("UISDisplaySingleRectShape");
    if (singleRectCls && [orig isKindOfClass:singleRectCls]) {
        SEL rectSel = sel_registerName("rect");
        if ([orig respondsToSelector:rectSel]) {
            const CGRect r = ((CGRect (*)(id, SEL))objc_msgSend)(orig, rectSel);
            if (r.size.width > 100.0) {
                id custom = sharedCustomDisplayShape(singleRectCls);
                if (custom) return custom;
            }
        }
    }
    return orig;
}

bool machHeaderMatchesUuid(const struct mach_header_64 *mh, const uint8_t expected[16]) {
    if (!mh || mh->magic != MH_MAGIC_64) return false;
    const uint8_t *cursor = reinterpret_cast<const uint8_t *>(mh) + sizeof(struct mach_header_64);
    for (uint32_t i = 0; i < mh->ncmds; ++i) {
        const auto *lc = reinterpret_cast<const struct load_command *>(cursor);
        if (lc->cmdsize < sizeof(struct load_command)) break;
        if (lc->cmd == LC_UUID && lc->cmdsize >= sizeof(struct uuid_command)) {
            const auto *uc = reinterpret_cast<const struct uuid_command *>(lc);
            return std::memcmp(uc->uuid, expected, 16) == 0;
        }
        cursor += lc->cmdsize;
    }
    return false;
}

void patchCachedSpringBoardCornerRadiusIfAlreadyInitialized() {
    if (gPatchedSbCornerStatic.load(std::memory_order_acquire)) return;
    const uint32_t count = _dyld_image_count();
    for (uint32_t i = 0; i < count; ++i) {
        const char *name = _dyld_get_image_name(i);
        if (!name || !std::strstr(name, "/SpringBoard.framework/SpringBoard")) continue;
        const auto *mh = reinterpret_cast<const struct mach_header_64 *>(_dyld_get_image_header(i));
        if (!machHeaderMatchesUuid(mh, kSpringBoard24A446Uuid)) break;
        auto *cachedRadius =
            reinterpret_cast<double *>(reinterpret_cast<uintptr_t>(mh) + kSpringBoard24A446CornerRadiusOffset);
        const double oldVal = *cachedRadius;
        if (std::fabs(oldVal - 55.0) < 0.05 || std::fabs(oldVal - 62.0) < 0.05) {
            *cachedRadius = gCornerRadiusPt;
            gPatchedSbCornerStatic.store(true, std::memory_order_release);
            os_log(OS_LOG_DEFAULT,
                   "H27-DISPLAY-HOOK: updated cached _SBScreenDisplayCornerRadius %.2f -> %.3f pt",
                   oldVal, gCornerRadiusPt);
        }
        break;
    }
}

void installSystemApertureAndShapeHooks() {
    if (!gHookedApertureMetrics.load(std::memory_order_acquire)) {
        if (Class cls = objc_getClass("SBUISystemApertureLayoutMetrics")) {
            Method mSize = class_getInstanceMethod(cls, sel_registerName("sensorRegionSize"));
            Method mInset = class_getInstanceMethod(cls, sel_registerName("_minimumScreenEdgeInset"));
            Method mInter = class_getInstanceMethod(cls, sel_registerName("interSensorRegionInWindowSpace"));
            if (mSize && mInset) {
                if (!gHookedApertureMetrics.exchange(true, std::memory_order_acq_rel)) {
                    method_setImplementation(mSize, reinterpret_cast<IMP>(swizzled_sensorRegionSize));
                    method_setImplementation(mInset, reinterpret_cast<IMP>(swizzled_minimumScreenEdgeInset));
                    if (mInter) {
                        method_setImplementation(
                            mInter, reinterpret_cast<IMP>(swizzled_interSensorRegionInWindowSpace));
                    }
                }
            }
        }
    }

    if (!gHookedDisplayShape.load(std::memory_order_acquire)) {
        if (Class cls = objc_getClass("UISDisplaySingleRectShape")) {
            Method mByType = class_getClassMethod(cls, sel_registerName("sb_displayShapeForScreenType:"));
            Method mThis = class_getClassMethod(cls, sel_registerName("sb_thisDeviceDisplayShape"));
            if (mByType || mThis) {
                if (!gHookedDisplayShape.exchange(true, std::memory_order_acq_rel)) {
                    if (mByType) {
                        gOrigDisplayShapeForScreenType = reinterpret_cast<FnIdU>(
                            method_setImplementation(
                                mByType, reinterpret_cast<IMP>(swizzled_sb_displayShapeForScreenType)));
                    }
                    if (mThis) {
                        gOrigThisDeviceDisplayShape = reinterpret_cast<FnId0>(
                            method_setImplementation(
                                mThis, reinterpret_cast<IMP>(swizzled_sb_thisDeviceDisplayShape)));
                    }
                }
            }
        }
    }
}

void installSpringBoardHooks() {
    if (!gHookedDefaultContext.load(std::memory_order_acquire)) {
        if (Class cls = objc_getClass("UISDeviceContext")) {
            if (Method m = class_getClassMethod(cls, sel_registerName("sb_defaultContext"))) {
                if (!gHookedDefaultContext.exchange(true, std::memory_order_acq_rel)) {
                    gOrigSbDefaultContext = reinterpret_cast<FnId0>(
                        method_setImplementation(m, reinterpret_cast<IMP>(swizzled_sb_defaultContext)));
                }
            }
        }
    }

    if (!gHookedAppSupportContext.load(std::memory_order_acquire)) {
        if (Class cls = objc_getClass("SBApplicationSupportServiceRequestContext")) {
            if (Method m = class_getInstanceMethod(cls, sel_registerName("_main_deviceContext"))) {
                if (!gHookedAppSupportContext.exchange(true, std::memory_order_acq_rel)) {
                    gOrigMainDeviceContext = reinterpret_cast<FnId0>(method_getImplementation(m));
                    std::atomic_thread_fence(std::memory_order_release);
                    method_setImplementation(m, reinterpret_cast<IMP>(swizzled_main_deviceContext));
                }
            }
        }
    }

    installSystemApertureAndShapeHooks();

    if (!gHookedCornerMetrics.load(std::memory_order_acquire)) {
        if (Class cls = objc_getClass("BSCornerRadiusConfiguration")) {
            if (Method m = class_getInstanceMethod(cls, sel_registerName("sbh_initWithCornerMetrics:"))) {
                if (!gHookedCornerMetrics.exchange(true, std::memory_order_acq_rel)) {
                    gOrigSbhInitWithCornerMetrics = reinterpret_cast<FnIdCornerMetrics>(method_getImplementation(m));
                    std::atomic_thread_fence(std::memory_order_release);
                    method_setImplementation(m, reinterpret_cast<IMP>(swizzled_sbh_initWithCornerMetrics));
                }
            }
        }
    }

    if (!gHookedSceneSettingsUpdater.load(std::memory_order_acquire)) {
        if (Class cls = objc_getClass("SBSceneSettingsUpdater")) {
            if (Method m = class_getInstanceMethod(cls, sel_registerName("setCornerRadiusConfiguration:"))) {
                if (!gHookedSceneSettingsUpdater.exchange(true, std::memory_order_acq_rel)) {
                    gOrigSetCornerRadiusConfiguration = reinterpret_cast<FnVoidId>(method_getImplementation(m));
                    std::atomic_thread_fence(std::memory_order_release);
                    method_setImplementation(m, reinterpret_cast<IMP>(swizzled_setCornerRadiusConfiguration));
                }
            }
        }
    }

    if (!gHookedClassicMode.load(std::memory_order_acquire)) {
        if (Class sbAppCls = objc_getClass("SBApplication")) {
            if (!gHookedClassicMode.exchange(true, std::memory_order_acq_rel)) {
                if (Method m = class_getInstanceMethod(sbAppCls, sel_registerName("isClassic"))) {
                    method_setImplementation(m, reinterpret_cast<IMP>(swizzled_isClassic));
                }
                if (Method m = class_getInstanceMethod(sbAppCls, sel_registerName("_classicMode"))) {
                    method_setImplementation(m, reinterpret_cast<IMP>(swizzled_classicModeNone));
                }
                if (Method m = class_getInstanceMethod(sbAppCls, sel_registerName("classicMode"))) {
                    method_setImplementation(m, reinterpret_cast<IMP>(swizzled_classicModeNone));
                }
                if (Method m = class_getInstanceMethod(
                        sbAppCls, sel_registerName("_classicModeForHostingExtensionContainedInApplication:"))) {
                    method_setImplementation(m, reinterpret_cast<IMP>(swizzled_classicModeForExt));
                }
                if (Method m = class_getInstanceMethod(sbAppCls, sel_registerName("classicAppFullScreen"))) {
                    method_setImplementation(m, reinterpret_cast<IMP>(swizzled_classicAppFullScreen));
                }
            }
        }
    }

    if (!gHookedBezelEffects.load(std::memory_order_acquire)) {
        if (Class platCls = objc_getClass("SBPlatformController")) {
            if (Method m = class_getInstanceMethod(platCls, sel_registerName("deviceSupportsHWButtonBezelEffects"))) {
                if (!gHookedBezelEffects.exchange(true, std::memory_order_acq_rel)) {
                    method_setImplementation(m, reinterpret_cast<IMP>(swizzled_deviceSupportsHWButtonBezelEffects));
                }
            }
        }
    }

    if (!gHookedVolumeHudRightEdge.load(std::memory_order_acquire)) {
        Class valCls = objc_getClass("SBElasticValueViewController");
        Class volCls = objc_getClass("SBElasticVolumeViewController");
        Method mCenter = valCls ? class_getInstanceMethod(valCls, sel_registerName("centerForState:sliderSize:bounds:")) : nullptr;
        Method mOrient = volCls ? class_getInstanceMethod(volCls, sel_registerName("attachmentIgnoredOrientations")) : nullptr;
        if (mCenter) {
            if (!gHookedVolumeHudRightEdge.exchange(true, std::memory_order_acq_rel)) {
                gOrigElasticCenter = reinterpret_cast<FnElasticCenter>(method_getImplementation(mCenter));
                std::atomic_thread_fence(std::memory_order_release);
                method_setImplementation(mCenter, reinterpret_cast<IMP>(swizzled_elasticCenterForState));
                if (mOrient) {
                    method_setImplementation(mOrient, reinterpret_cast<IMP>(swizzled_volumeAttachmentIgnoredOrientations));
                }
            }
        }
    }

    patchCachedSpringBoardCornerRadiusIfAlreadyInitialized();
    scheduleEarlyScenesCornerRadiusSweep();
    scheduleSystemApertureRefresh();
}

bool isBackboarddProcess();

namespace {

using IoObjectDyn = uint32_t;
using IoIteratorDyn = uint32_t;
using IoRegistryEntryDyn = uint32_t;

struct BackboardIoKitApi {
    CFMutableDictionaryRef (*serviceMatching)(const char *);
    int (*getMatchingServices)(uint32_t, CFDictionaryRef, IoIteratorDyn *);
    IoObjectDyn (*iteratorNext)(IoIteratorDyn);
    CFTypeRef (*createCFProperty)(IoRegistryEntryDyn, CFStringRef, CFAllocatorRef, uint32_t);
    int (*objectRelease)(IoObjectDyn);
    bool resolved;
};

BackboardIoKitApi gOrientIoKit{};
IoRegistryEntryDyn gOrientAccelService = 0u;

bool ensureOrientIoKitResolved() {
    if (gOrientIoKit.resolved) return true;
    void *h = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_LAZY | RTLD_LOCAL);
    if (!h) return false;
    gOrientIoKit.serviceMatching =
        reinterpret_cast<CFMutableDictionaryRef (*)(const char *)>(dlsym(h, "IOServiceMatching"));
    gOrientIoKit.getMatchingServices =
        reinterpret_cast<int (*)(uint32_t, CFDictionaryRef, IoIteratorDyn *)>(
            dlsym(h, "IOServiceGetMatchingServices"));
    gOrientIoKit.iteratorNext =
        reinterpret_cast<IoObjectDyn (*)(IoIteratorDyn)>(dlsym(h, "IOIteratorNext"));
    gOrientIoKit.createCFProperty =
        reinterpret_cast<CFTypeRef (*)(IoRegistryEntryDyn, CFStringRef, CFAllocatorRef, uint32_t)>(
            dlsym(h, "IORegistryEntryCreateCFProperty"));
    gOrientIoKit.objectRelease =
        reinterpret_cast<int (*)(IoObjectDyn)>(dlsym(h, "IOObjectRelease"));
    gOrientIoKit.resolved =
        gOrientIoKit.serviceMatching && gOrientIoKit.getMatchingServices &&
        gOrientIoKit.iteratorNext && gOrientIoKit.createCFProperty && gOrientIoKit.objectRelease;
    return gOrientIoKit.resolved;
}

bool readOrientFromService(IoRegistryEntryDyn svc, int32_t *outOrient) {
    if (!svc || !outOrient) return false;
    CFTypeRef prop = gOrientIoKit.createCFProperty(svc, CFSTR("HoujiDeviceOrientation"), kCFAllocatorDefault, 0u);
    if (!prop) return false;
    bool ok = false;
    if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
        int32_t v = 0;
        if (CFNumberGetValue(static_cast<CFNumberRef>(prop), kCFNumberSInt32Type, &v) && v >= 1 && v <= 4) {
            *outOrient = v;
            ok = true;
        }
    }
    CFRelease(prop);
    return ok;
}

bool pollKernelDeviceOrientation(int32_t *outOrient) {
    if (!ensureOrientIoKitResolved()) return false;
    if (gOrientAccelService != 0u) {
        if (readOrientFromService(gOrientAccelService, outOrient)) return true;
        gOrientIoKit.objectRelease(gOrientAccelService);
        gOrientAccelService = 0u;
    }
    CFMutableDictionaryRef matching = gOrientIoKit.serviceMatching("HoujiSensorsHidNative");
    if (!matching) return false;
    IoIteratorDyn iter = 0u;
    if (gOrientIoKit.getMatchingServices(0u, matching, &iter) != 0 || iter == 0u) {
        return false;
    }
    bool found = false;
    while (IoObjectDyn svc = gOrientIoKit.iteratorNext(iter)) {
        if (readOrientFromService(svc, outOrient)) {
            gOrientAccelService = svc; /* keep retained for fast steady-state polling */
            found = true;
            break;
        }
        gOrientIoKit.objectRelease(svc);
    }
    gOrientIoKit.objectRelease(iter);
    return found;
}

void pollAndDispatchBackboardOrientation() {
    int32_t orient = 0;
    if (!pollKernelDeviceOrientation(&orient)) return;
    if (orient == gLastOrientSent.load(std::memory_order_acquire)) return;
    if (gOrientDispatchInFlight.exchange(true, std::memory_order_acq_rel)) return;
    dispatch_async(dispatch_get_main_queue(), ^{
        @autoreleasepool {
            Class cls = objc_getClass("BKHIDSystemInterface");
            SEL sharedSel = sel_registerName("sharedInstance");
            SEL recvSel = sel_registerName("hidSystem:receivedUpdatedDeviceOrientation:");
            if (cls && [cls respondsToSelector:sharedSel]) {
                id iface = ((id (*)(id, SEL))objc_msgSend)((id)cls, sharedSel);
                if (iface && [iface respondsToSelector:recvSel]) {
                    ((void (*)(id, SEL, id, long long))objc_msgSend)(
                        iface, recvSel, nil, static_cast<long long>(orient));
                    gLastOrientSent.store(orient, std::memory_order_release);
                    os_log(OS_LOG_DEFAULT, "H27-ORIENT: -> %d", orient);
                }
            }
        }
        gOrientDispatchInFlight.store(false, std::memory_order_release);
    });
}

void startBackboardOrientationBridgeOnce() {
    if (!isBackboarddProcess()) return;
    if (gStartedBackboardOrientBridge.exchange(true, std::memory_order_acq_rel)) return;

    dispatch_queue_attr_t attr =
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);
    dispatch_queue_t q = dispatch_queue_create("org.houji.backboardd.orientation", attr);
    if (!q) return;

    dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, q);
    if (!timer) {
        dispatch_release(q);
        return;
    }

    constexpr uint64_t kPollNs = 150ULL * NSEC_PER_MSEC;
    constexpr uint64_t kLeewayNs = 30ULL * NSEC_PER_MSEC;
    // Wait 3 s after backboardd start so BKHIDSystemInterface + kernel sensors settle first.
    dispatch_source_set_timer(
        timer, dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(3ULL * NSEC_PER_SEC)),
        kPollNs, kLeewayNs);
    dispatch_source_set_event_handler(timer, ^{
        pollAndDispatchBackboardOrientation();
    });

    // Zero CPU & zero wakeups while display is blanked: pause timer on screen-off, resume on wake.
    int blankTok = NOTIFY_TOKEN_INVALID;
    (void)notify_register_dispatch("com.apple.springboard.hasBlankedScreen", &blankTok, q, ^(int tok) {
        uint64_t blanked = 0ULL;
        (void)notify_get_state(tok, &blanked);
        if (blanked != 0ULL) {
            dispatch_source_set_timer(timer, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER, 0ULL);
        } else {
            dispatch_source_set_timer(
                timer, dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(kPollNs)),
                kPollNs, kLeewayNs);
            pollAndDispatchBackboardOrientation();
        }
    });

    dispatch_resume(timer);
}

} // namespace

void installUIScreenCornerGuard() {
    if (Class cls = objc_getClass("UIScreen")) {
        if (!gHookedUIScreen.load(std::memory_order_acquire)) {
            Method m1 = class_getInstanceMethod(cls, sel_registerName("_displayCornerRadius"));
            Method m2 = class_getInstanceMethod(cls, sel_registerName("_displayCornerRadiusIgnoringZoom"));
            if (m1 || m2) {
                if (!gHookedUIScreen.exchange(true, std::memory_order_acq_rel)) {
                    if (m1) {
                        gOrigUIScreenCornerRadius = reinterpret_cast<FnDouble0>(method_getImplementation(m1));
                        std::atomic_thread_fence(std::memory_order_release);
                        method_setImplementation(m1, reinterpret_cast<IMP>(swizzled_uiScreenCornerRadius));
                    }
                    if (m2) {
                        gOrigUIScreenCornerRadiusIgnoringZoom = reinterpret_cast<FnDouble0>(method_getImplementation(m2));
                        std::atomic_thread_fence(std::memory_order_release);
                        method_setImplementation(
                            m2, reinterpret_cast<IMP>(swizzled_uiScreenCornerRadiusIgnoringZoom));
                    }
                }
            }
        }
        if (!gHookedUIScreenPublicCorner.load(std::memory_order_acquire)) {
            if (Method mPub = class_getInstanceMethod(cls, sel_registerName("displayCornerRadius"))) {
                if (!gHookedUIScreenPublicCorner.exchange(true, std::memory_order_acq_rel)) {
                    gOrigUIScreenPublicDisplayCornerRadius = reinterpret_cast<FnDouble0>(method_getImplementation(mPub));
                    std::atomic_thread_fence(std::memory_order_release);
                    method_setImplementation(
                        mPub, reinterpret_cast<IMP>(swizzled_uiScreenPublicDisplayCornerRadius));
                }
            }
        }
        if (!gHookedUIScreenScreenCorner.load(std::memory_order_acquire)) {
            if (Method mScr = class_getInstanceMethod(cls, sel_registerName("_screenCornerRadius"))) {
                if (!gHookedUIScreenScreenCorner.exchange(true, std::memory_order_acq_rel)) {
                    gOrigUIScreenScreenCornerRadius = reinterpret_cast<FnDouble0>(method_getImplementation(mScr));
                    std::atomic_thread_fence(std::memory_order_release);
                    method_setImplementation(
                        mScr, reinterpret_cast<IMP>(swizzled_uiScreenScreenCornerRadius));
                }
            }
        }
        if (!gHookedExclusionArea.load(std::memory_order_acquire)) {
            if (Method mEx = class_getInstanceMethod(cls, sel_registerName("_exclusionArea"))) {
                if (!gHookedExclusionArea.exchange(true, std::memory_order_acq_rel)) {
                    gOrigUIScreenExclusionArea = reinterpret_cast<FnId0>(method_getImplementation(mEx));
                    std::atomic_thread_fence(std::memory_order_release);
                    method_setImplementation(mEx, reinterpret_cast<IMP>(swizzled_uiScreenExclusionArea));
                }
            }
        }
    }

    if (!gHookedBsCornerInit.load(std::memory_order_acquire)) {
        if (Class bsCls = objc_getClass("BSCornerRadiusConfiguration")) {
            if (Method mInit = class_getInstanceMethod(
                    bsCls, sel_registerName("initWithTopLeft:bottomLeft:bottomRight:topRight:"))) {
                if (!gHookedBsCornerInit.exchange(true, std::memory_order_acq_rel)) {
                    gOrigBsCornerInit = reinterpret_cast<FnId4F>(method_getImplementation(mInit));
                    std::atomic_thread_fence(std::memory_order_release);
                    method_setImplementation(mInit, reinterpret_cast<IMP>(swizzled_bsCornerInit));
                }
            }
        }
    }

    if (isBackboarddProcess()) {
        if (!gHookedCADisplayCorner.load(std::memory_order_acquire)) {
            if (Class caCls = objc_getClass("CADisplay")) {
                if (Method mCa = class_getInstanceMethod(caCls, sel_registerName("displayCornerRadius"))) {
                    if (!gHookedCADisplayCorner.exchange(true, std::memory_order_acq_rel)) {
                        gOrigCADisplayCornerRadius = reinterpret_cast<FnDouble0>(method_getImplementation(mCa));
                        std::atomic_thread_fence(std::memory_order_release);
                        method_setImplementation(mCa, reinterpret_cast<IMP>(swizzled_caDisplayCornerRadius));
                    }
                }
            }
        }

        if (!gHookedCAWindowServerDisplayCorner.load(std::memory_order_acquire)) {
            if (Class cawCls = objc_getClass("CAWindowServerDisplay")) {
                if (Method mCaw = class_getInstanceMethod(cawCls, sel_registerName("displayCornerRadius"))) {
                    if (!gHookedCAWindowServerDisplayCorner.exchange(true, std::memory_order_acq_rel)) {
                        gOrigCAWindowServerDisplayCornerRadius = reinterpret_cast<FnDouble0>(method_getImplementation(mCaw));
                        std::atomic_thread_fence(std::memory_order_release);
                        method_setImplementation(
                            mCaw, reinterpret_cast<IMP>(swizzled_caWindowServerDisplayCornerRadius));
                    }
                }
            }
        }

        startBackboardOrientationBridgeOnce();
    }
}

bool isSpringBoardProcess() {
    const char *prog = getprogname();
    return prog && std::strcmp(prog, "SpringBoard") == 0;
}

bool isBackboarddProcess() {
    const char *prog = getprogname();
    return prog && std::strcmp(prog, "backboardd") == 0;
}

bool isInCallServiceProcess() {
    const char *prog = getprogname();
    return prog && std::strcmp(prog, "InCallService") == 0;
}

bool shouldSkipDisplayHooksForProcess() {
    const char *prog = getprogname();
    if (!prog || prog[0] == '\0') return false;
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
        if (std::strcmp(prog, name) == 0) return true;
    }
    return false;
}

void logDisplayHookSummaryOnce() {
    static std::atomic<bool> sLogged{false};
    const bool anyHooked =
        gHookedDefaultContext.load(std::memory_order_acquire) ||
        gHookedAppSupportContext.load(std::memory_order_acquire) ||
        gHookedApertureMetrics.load(std::memory_order_acquire) ||
        gHookedDisplayShape.load(std::memory_order_acquire) ||
        gHookedCornerMetrics.load(std::memory_order_acquire) ||
        gHookedBsCornerInit.load(std::memory_order_acquire) ||
        gHookedSceneSettingsUpdater.load(std::memory_order_acquire) ||
        gHookedUIScreen.load(std::memory_order_acquire) ||
        gHookedUIScreenPublicCorner.load(std::memory_order_acquire) ||
        gHookedUIScreenScreenCorner.load(std::memory_order_acquire) ||
        gHookedExclusionArea.load(std::memory_order_acquire) ||
        gHookedCADisplayCorner.load(std::memory_order_acquire) ||
        gHookedCAWindowServerDisplayCorner.load(std::memory_order_acquire) ||
        gHookedClassicMode.load(std::memory_order_acquire) ||
        gHookedBezelEffects.load(std::memory_order_acquire) ||
        gHookedVolumeHudRightEdge.load(std::memory_order_acquire);
    if (!anyHooked || sLogged.exchange(true, std::memory_order_acq_rel)) return;
    const char *proc = getprogname();
    os_log(OS_LOG_DEFAULT,
           "H27-DISPLAY-HOOK: proc=%s corner=%.2f hooked=ctx:%d,app:%d,apt:%d,shp:%d,cr:%d,bi:%d,"
           "su:%d,scr:%d,scrp:%d,scrs:%d,ex:%d,cad:%d,caw:%d,cls:%d,bzl:%d,vh:%d island=%.2fx%.3f@y=%.2f",
           proc ? proc : "?", gCornerRadiusPt,
           (int)gHookedDefaultContext.load(), (int)gHookedAppSupportContext.load(),
           (int)gHookedApertureMetrics.load(), (int)gHookedDisplayShape.load(),
           (int)gHookedCornerMetrics.load(), (int)gHookedBsCornerInit.load(),
           (int)gHookedSceneSettingsUpdater.load(),
           (int)gHookedUIScreen.load(), (int)gHookedUIScreenPublicCorner.load(),
           (int)gHookedUIScreenScreenCorner.load(), (int)gHookedExclusionArea.load(),
           (int)gHookedCADisplayCorner.load(), (int)gHookedCAWindowServerDisplayCorner.load(),
           (int)gHookedClassicMode.load(),
           (int)gHookedBezelEffects.load(), (int)gHookedVolumeHudRightEdge.load(),
           gIslandWidthPt, gIslandHeightPt, gIslandTopInsetPt);
}

} // namespace

#if defined(HOUJI_DISPLAY_DYLIB)
extern "C" __attribute__((visibility("default"))) volatile int houji_display_dylib_active = 0;
#endif

#if defined(HOUJI_DISPLAY_DYLIB)
namespace {
std::atomic<bool> gDeferSpringBoardUIScreenHook{false};
} // namespace
#endif

extern "C" __attribute__((visibility("default"))) void houji_install_display_hooks(void) {
    if (shouldSkipDisplayHooksForProcess()) return;
#if !defined(HOUJI_DISPLAY_DYLIB)
    // If libhouji_display.dylib already loaded early via DYLD_INSERT_LIBRARIES, defer to it
    // instead of double-swizzling the same ObjC selectors.
    if (auto *flag = reinterpret_cast<volatile int *>(dlsym(RTLD_DEFAULT, "houji_display_dylib_active"))) {
        if (*flag != 0) return;
    }
    // Avoid touching UIKit/CoreAnimation inside non-UI processes loaded via NativeAdrenoMetal.
    if (!isSpringBoardProcess() && !isBackboarddProcess() && !isInCallServiceProcess() &&
        !objc_getClass("UIApplication")) {
        return;
    }
#endif
    @autoreleasepool {
        loadDisplayConfigOnce();
        if (isSpringBoardProcess()) {
            installSpringBoardHooks();
#if defined(HOUJI_DISPLAY_DYLIB)
            if (!gDeferSpringBoardUIScreenHook.load(std::memory_order_acquire)) {
                installUIScreenCornerGuard();
            }
#else
            installUIScreenCornerGuard();
#endif
            logDisplayHookSummaryOnce();
        } else {
            // Lightweight R-corner & cutout guard for UIKit apps, plus System Aperture geometry
            // for UIKit/SpringBoardUIServices clients such as InCallService.
            installUIScreenCornerGuard();
            installSystemApertureAndShapeHooks();
            logDisplayHookSummaryOnce();
        }
    }
}

#if defined(HOUJI_DISPLAY_DYLIB)
namespace {
void onDyldImageAdded(const struct mach_header *, intptr_t) {
    if (shouldSkipDisplayHooksForProcess()) return;
    if (isSpringBoardProcess()) {
        if (gHookedDefaultContext.load(std::memory_order_acquire) &&
            gHookedAppSupportContext.load(std::memory_order_acquire) &&
            gHookedApertureMetrics.load(std::memory_order_acquire) &&
            gHookedDisplayShape.load(std::memory_order_acquire) &&
            gHookedCornerMetrics.load(std::memory_order_acquire) &&
            gHookedBsCornerInit.load(std::memory_order_acquire) &&
            gHookedSceneSettingsUpdater.load(std::memory_order_acquire) &&
            gHookedClassicMode.load(std::memory_order_acquire) &&
            gHookedBezelEffects.load(std::memory_order_acquire) &&
            gHookedVolumeHudRightEdge.load(std::memory_order_acquire) &&
            (gDeferSpringBoardUIScreenHook.load(std::memory_order_acquire) ||
             gHookedUIScreen.load(std::memory_order_acquire))) {
            return;
        }
        houji_install_display_hooks();
    } else if (isInCallServiceProcess()) {
        if (gHookedApertureMetrics.load(std::memory_order_acquire) &&
            gHookedDisplayShape.load(std::memory_order_acquire) &&
            gHookedUIScreen.load(std::memory_order_acquire) &&
            gHookedBsCornerInit.load(std::memory_order_acquire) &&
            gHookedExclusionArea.load(std::memory_order_acquire)) {
            return;
        }
        houji_install_display_hooks();
    } else {
        // backboardd and apps that load UIKitCore / BaseBoard / QuartzCore after ctor.
        if (gHookedUIScreen.load(std::memory_order_acquire) &&
            gHookedBsCornerInit.load(std::memory_order_acquire) &&
            (!isBackboarddProcess() || gHookedCADisplayCorner.load(std::memory_order_acquire))) {
            return;
        }
        houji_install_display_hooks();
    }
}

__attribute__((constructor)) void houji_display_dylib_ctor(void) {
    if (shouldSkipDisplayHooksForProcess()) return;
    houji_display_dylib_active = 1;
    if (isSpringBoardProcess()) {
        // Never touch UIScreen inside dyld constructors before UIKitCore/SpringBoard static
        // initializers finish (causes SIGABRT in installUIScreenCornerGuard on first boot).
        gDeferSpringBoardUIScreenHook.store(true, std::memory_order_release);
        houji_install_display_hooks();
        _dyld_register_func_for_add_image(onDyldImageAdded);
        dispatch_async(dispatch_get_main_queue(), ^{
            gDeferSpringBoardUIScreenHook.store(false, std::memory_order_release);
            houji_install_display_hooks();
        });
        return;
    }
    houji_install_display_hooks();
    if (isInCallServiceProcess() || isBackboarddProcess()) {
        _dyld_register_func_for_add_image(onDyldImageAdded);
    }
}
} // namespace
#endif
