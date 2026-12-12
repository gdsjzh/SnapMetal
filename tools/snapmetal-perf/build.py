#!/usr/bin/env python3
"""Build SnapMetalPerf.ipa (arm64e iOS 27 full-scene 120Hz UI stutter/hitch & thermal/power profiler)."""
import os
import plistlib
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))
from snapmetal_toolchain import resolve_developer_dir  # noqa: E402
OUT_IPA = HERE / "SnapMetalPerf.ipa"
DEV_DIR = resolve_developer_dir()
ENV = dict(os.environ, DEVELOPER_DIR=DEV_DIR)

INFO_PLIST = {
    "CFBundleDevelopmentRegion": "zh_CN",
    "CFBundleDisplayName": "性能体检",
    "CFBundleExecutable": "SnapMetalPerf",
    "CFBundleIdentifier": "org.snapmetal.perf",
    "CFBundleInfoDictionaryVersion": "6.0",
    "CFBundleName": "SnapMetalPerf",
    "CFBundlePackageType": "APPL",
    "CFBundleShortVersionString": "1.0",
    "CFBundleVersion": "1",
    "LSRequiresIPhoneOS": True,
    "MinimumOSVersion": "27.0",
    "UIDeviceFamily": [1],
    "UILaunchScreen": {},
    "UIRequiresFullScreen": True,
    "UIFileSharingEnabled": True,
    "LSSupportsOpeningDocumentsInPlace": True,
    # CRITICAL for true 120.66Hz ProMotion CADisplayLink cadence on iPhone/Houji!
    "CADisableMinimumFrameDurationOnPhone": True,
    "UIApplicationSceneManifest": {
        "UIApplicationSupportsMultipleScenes": False,
        "UISceneConfigurations": {
            "UIWindowSceneSessionRoleApplication": [
                {
                    "UISceneConfigurationName": "Default Configuration",
                    "UISceneDelegateClassName": "PerfSceneDelegate",
                }
            ]
        },
    },
}

ENTITLEMENTS = {
    "application-identifier": "SNAPM00000.org.snapmetal.perf",
    "get-task-allow": True,
    "com.apple.private.security.no-sandbox": True,
    "com.apple.security.iokit-user-client-class": [
        "IOSurfaceRootUserClient",
        "AGXDeviceUserClient",
    ],
}


def main():
    sdk = subprocess.check_output(["xcrun", "--sdk", "iphoneos", "--show-sdk-path"], text=True, env=ENV).strip()
    clangxx = subprocess.check_output(["xcrun", "--sdk", "iphoneos", "--find", "clang++"], text=True, env=ENV).strip()

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        app_dir = td_path / "Payload" / "SnapMetalPerf.app"
        app_dir.mkdir(parents=True)

        # Pre-compile shaders.metal -> default.metallib using macOS Metal framework
        metallib_path = app_dir / "default.metallib"
        helper_m = td_path / "emit_metallib.m"
        helper_bin = td_path / "emit_metallib"
        helper_m.write_text(
            '#import <Foundation/Foundation.h>\n'
            '#import <Metal/Metal.h>\n'
            '@interface NSObject (SnapMetalEmit)\n'
            '- (BOOL)serializeToURL:(NSURL *)url error:(NSError **)err;\n'
            '@end\n'
            'int main(int argc, char **argv) {\n'
            '    @autoreleasepool {\n'
            '        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();\n'
            '        NSError *err = nil;\n'
            '        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]] encoding:NSUTF8StringEncoding error:&err];\n'
            '        if (!src) { fprintf(stderr, "read err: %s\\n", err.description.UTF8String); return 1; }\n'
            '        MTLCompileOptions *opts = [MTLCompileOptions new];\n'
            '        opts.languageVersion = MTLLanguageVersion3_0;\n'
            '        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];\n'
            '        if (!lib) { fprintf(stderr, "compile err: %s\\n", err.description.UTF8String); return 2; }\n'
            '        if (![(id)lib serializeToURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]] error:&err]) {\n'
            '            fprintf(stderr, "serialize err: %s\\n", err.description.UTF8String); return 3;\n'
            '        }\n'
            '        return 0;\n'
            '    }\n'
            '}\n'
        )
        subprocess.run(
            ["/usr/bin/clang", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal",
             str(helper_m), "-o", str(helper_bin)],
            check=True,
        )
        subprocess.run([str(helper_bin), str(HERE / "shaders.metal"), str(metallib_path)], check=True)
        (app_dir / "shaders.metal").write_bytes((HERE / "shaders.metal").read_bytes())

        exe = app_dir / "SnapMetalPerf"
        subprocess.run(
            [
                clangxx,
                "-target", "arm64e-apple-ios27.0",
                "-isysroot", sdk,
                "-O2",
                "-std=c++20",
                "-fobjc-arc",
                "-x", "objective-c++",
                "-Wall", "-Wextra",
                "-Wno-deprecated-declarations",
                "-Wno-unused-parameter",
                "-framework", "UIKit",
                "-framework", "Foundation",
                "-framework", "CoreGraphics",
                "-framework", "QuartzCore",
                "-framework", "IOSurface",
                "-framework", "Metal",
                str(HERE / "main.mm"),
                "-o", str(exe),
            ],
            check=True,
            env=ENV,
        )

        with (app_dir / "Info.plist").open("wb") as f:
            plistlib.dump(INFO_PLIST, f)

        ent_file = td_path / "entitlements.plist"
        with ent_file.open("wb") as f:
            plistlib.dump(ENTITLEMENTS, f)

        subprocess.run(
            [
                "codesign", "--force", "--sign", "-", "--pagesize", "4096",
                "--identifier", "org.snapmetal.perf",
                "--entitlements", str(ent_file),
                str(app_dir),
            ],
            check=True,
        )
        subprocess.run(["codesign", "--verify", "--strict", str(app_dir)], check=True)

        with zipfile.ZipFile(OUT_IPA, "w", zipfile.ZIP_DEFLATED) as zf:
            for dp, _, fns in os.walk(td_path / "Payload"):
                for fn in fns:
                    fp = Path(dp) / fn
                    zf.write(fp, str(fp.relative_to(td_path)))

    print(f"Built {OUT_IPA} ({OUT_IPA.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
