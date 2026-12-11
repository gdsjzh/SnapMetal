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

#import <CoreGraphics/CGGeometry.h>
#import <Foundation/Foundation.h>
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
#include <stdlib.h>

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
std::atomic<bool> gHookedSceneSettingsUpdater{false};
std::atomic<bool> gRefreshedEarlyScenes{false};
std::atomic<bool> gScheduledApertureRefresh{false};
std::atomic<bool> gHookedUIScreen{false};
std::atomic<bool> gHookedExclusionArea{false};
std::atomic<bool> gPatchedSbCornerStatic{false};

using FnId0 = id (*)(id, SEL);
using FnIdU = id (*)(id, SEL, NSUInteger);
using FnIdCornerMetrics = id (*)(id, SEL, SBHCornerMetrics);
using FnVoidId = void (*)(id, SEL, id);
using FnDouble0 = CGFloat (*)(id, SEL);
using FnSize0 = CGSize (*)(id, SEL);
using FnRect0 = CGRect (*)(id, SEL);

FnId0 gOrigSbDefaultContext = nullptr;
FnId0 gOrigMainDeviceContext = nullptr;
FnIdU gOrigDisplayShapeForScreenType = nullptr;
FnId0 gOrigThisDeviceDisplayShape = nullptr;
FnIdCornerMetrics gOrigSbhInitWithCornerMetrics = nullptr;
FnVoidId gOrigSetCornerRadiusConfiguration = nullptr;
FnDouble0 gOrigUIScreenCornerRadius = nullptr;
FnDouble0 gOrigUIScreenCornerRadiusIgnoringZoom = nullptr;
FnId0 gOrigUIScreenExclusionArea = nullptr;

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

        NSArray *paths = @[
            @"/private/var/preferences/com.apple.springboard.plist",
            @"/private/var/mobile/Library/Preferences/com.apple.springboard.plist",
        ];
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

CGFloat fixCornerValue(CGFloat r) {
    return (r > 50.0) ? static_cast<CGFloat>(gCornerRadiusPt) : r;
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
    if (tl <= 50.0 && bl <= 50.0 && br <= 50.0 && tr <= 50.0) {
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
    if (r > 50.0) return static_cast<CGFloat>(gCornerRadiusPt);
    return r;
}

CGFloat swizzled_uiScreenCornerRadiusIgnoringZoom(id self, SEL _cmd) {
    const CGFloat r =
        gOrigUIScreenCornerRadiusIgnoringZoom ? gOrigUIScreenCornerRadiusIgnoringZoom(self, _cmd) : 0.0;
    if (r > 50.0) return static_cast<CGFloat>(gCornerRadiusPt);
    return r;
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
        if (std::fabs(*cachedRadius - 55.0) < 0.05) {
            *cachedRadius = gCornerRadiusPt;
            gPatchedSbCornerStatic.store(true, std::memory_order_release);
            os_log(OS_LOG_DEFAULT,
                   "H27-DISPLAY-HOOK: updated cached _SBScreenDisplayCornerRadius 55.0 -> %.3f pt",
                   gCornerRadiusPt);
        }
        break;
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
                    gOrigMainDeviceContext = reinterpret_cast<FnId0>(
                        method_setImplementation(m, reinterpret_cast<IMP>(swizzled_main_deviceContext)));
                }
            }
        }
    }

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

    if (!gHookedCornerMetrics.load(std::memory_order_acquire)) {
        if (Class cls = objc_getClass("BSCornerRadiusConfiguration")) {
            if (Method m = class_getInstanceMethod(cls, sel_registerName("sbh_initWithCornerMetrics:"))) {
                if (!gHookedCornerMetrics.exchange(true, std::memory_order_acq_rel)) {
                    gOrigSbhInitWithCornerMetrics = reinterpret_cast<FnIdCornerMetrics>(
                        method_setImplementation(m, reinterpret_cast<IMP>(swizzled_sbh_initWithCornerMetrics)));
                }
            }
        }
    }

    if (!gHookedSceneSettingsUpdater.load(std::memory_order_acquire)) {
        if (Class cls = objc_getClass("SBSceneSettingsUpdater")) {
            if (Method m = class_getInstanceMethod(cls, sel_registerName("setCornerRadiusConfiguration:"))) {
                if (!gHookedSceneSettingsUpdater.exchange(true, std::memory_order_acq_rel)) {
                    gOrigSetCornerRadiusConfiguration = reinterpret_cast<FnVoidId>(
                        method_setImplementation(m, reinterpret_cast<IMP>(swizzled_setCornerRadiusConfiguration)));
                }
            }
        }
    }

    patchCachedSpringBoardCornerRadiusIfAlreadyInitialized();
    scheduleEarlyScenesCornerRadiusSweep();
    scheduleSystemApertureRefresh();
}

void installUIScreenCornerGuard() {
    if (Class cls = objc_getClass("UIScreen")) {
        if (!gHookedUIScreen.load(std::memory_order_acquire)) {
            Method m1 = class_getInstanceMethod(cls, sel_registerName("_displayCornerRadius"));
            Method m2 = class_getInstanceMethod(cls, sel_registerName("_displayCornerRadiusIgnoringZoom"));
            if (m1 || m2) {
                if (!gHookedUIScreen.exchange(true, std::memory_order_acq_rel)) {
                    if (m1) {
                        gOrigUIScreenCornerRadius = reinterpret_cast<FnDouble0>(
                            method_setImplementation(m1, reinterpret_cast<IMP>(swizzled_uiScreenCornerRadius)));
                    }
                    if (m2) {
                        gOrigUIScreenCornerRadiusIgnoringZoom = reinterpret_cast<FnDouble0>(
                            method_setImplementation(
                                m2, reinterpret_cast<IMP>(swizzled_uiScreenCornerRadiusIgnoringZoom)));
                    }
                }
            }
        }
        if (!gHookedExclusionArea.load(std::memory_order_acquire)) {
            if (Method mEx = class_getInstanceMethod(cls, sel_registerName("_exclusionArea"))) {
                if (!gHookedExclusionArea.exchange(true, std::memory_order_acq_rel)) {
                    gOrigUIScreenExclusionArea = reinterpret_cast<FnId0>(
                        method_setImplementation(mEx, reinterpret_cast<IMP>(swizzled_uiScreenExclusionArea)));
                }
            }
        }
    }
}

bool isSpringBoardProcess() {
    const char *prog = getprogname();
    return prog && std::strcmp(prog, "SpringBoard") == 0;
}

} // namespace

#if defined(HOUJI_DISPLAY_DYLIB)
extern "C" __attribute__((visibility("default"))) volatile int houji_display_dylib_active = 0;
#endif

extern "C" __attribute__((visibility("default"))) void houji_install_display_hooks(void) {
#if !defined(HOUJI_DISPLAY_DYLIB)
    // If libhouji_display.dylib already loaded early via DYLD_INSERT_LIBRARIES, defer to it
    // instead of double-swizzling the same ObjC selectors.
    if (auto *flag = reinterpret_cast<volatile int *>(dlsym(RTLD_DEFAULT, "houji_display_dylib_active"))) {
        if (*flag != 0) return;
    }
#endif
    @autoreleasepool {
        loadDisplayConfigOnce();
        if (isSpringBoardProcess()) {
            installSpringBoardHooks();
            installUIScreenCornerGuard();
            static std::atomic<bool> sLogged{false};
            if (!sLogged.exchange(true, std::memory_order_acq_rel)) {
                os_log(OS_LOG_DEFAULT,
                       "H27-DISPLAY-HOOK: SpringBoard active R=%.3fpt island=%.2fx%.3fpt@y=%.2fpt "
                       "(ctx=%d app=%d apt=%d shp=%d cr=%d su=%d scr=%d ex=%d)",
                       gCornerRadiusPt, gIslandWidthPt, gIslandHeightPt, gIslandTopInsetPt,
                       (int)gHookedDefaultContext.load(), (int)gHookedAppSupportContext.load(),
                       (int)gHookedApertureMetrics.load(), (int)gHookedDisplayShape.load(),
                       (int)gHookedCornerMetrics.load(), (int)gHookedSceneSettingsUpdater.load(),
                       (int)gHookedUIScreen.load(), (int)gHookedExclusionArea.load());
            }
        } else {
            // Lightweight R-corner & cutout guard for UIKit apps (no-op on backboardd / non-UIKit daemons).
            installUIScreenCornerGuard();
        }
    }
}

#if defined(HOUJI_DISPLAY_DYLIB)
namespace {
void onDyldImageAdded(const struct mach_header *, intptr_t) {
    if (!isSpringBoardProcess()) return;
    if (gHookedDefaultContext.load(std::memory_order_acquire) &&
        gHookedAppSupportContext.load(std::memory_order_acquire) &&
        gHookedApertureMetrics.load(std::memory_order_acquire) &&
        gHookedDisplayShape.load(std::memory_order_acquire) &&
        gHookedCornerMetrics.load(std::memory_order_acquire) &&
        gHookedSceneSettingsUpdater.load(std::memory_order_acquire) &&
        gHookedUIScreen.load(std::memory_order_acquire)) {
        return;
    }
    houji_install_display_hooks();
}

__attribute__((constructor)) void houji_display_dylib_ctor(void) {
    houji_display_dylib_active = 1;
    houji_install_display_hooks();
    if (isSpringBoardProcess()) {
        _dyld_register_func_for_add_image(onDyldImageAdded);
    }
}
} // namespace
#endif
