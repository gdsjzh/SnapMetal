#pragma once

#ifdef __cplusplus
extern "C" {
#endif

/// Installs idempotent Xiaomi 14 (houji) display corner-radius (41.333 pt / 124 px) and
/// compact raised Dynamic Island (78.0 x 31.333 pt @ y=8.0 pt) ObjC runtime hooks.
/// Safe to invoke both early (via DYLD_INSERT_LIBRARIES on SpringBoard) and late
/// (from NativeAdrenoMetal.bundle constructor as fallback).
void houji_install_display_hooks(void);

#ifdef __cplusplus
}
#endif
