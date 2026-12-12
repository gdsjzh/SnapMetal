#!/usr/bin/env python3
"""Build, sign, and package the pure-SnapMetal M1 hardware probe bundle
(ZERO Vulkan / Turnip / metal2vulkan / AdrenoMetal).

--bundle-only needs only Xcode 27+. The default mode also writes owner-trust.bundle and needs the
same two external inputs as build-and-package-snapmetal.py (inputs/apple-trust.bundle and
third_party/unixnu/trust-append-module.py); see docs/06-build-and-usage.md.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from snapmetal_toolchain import resolve_developer_dir  # noqa: E402

SNAPMETAL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = SNAPMETAL_ROOT / 'out/snapmetal-m1-probe'
DEFAULT_APPLE_TRUST = SNAPMETAL_ROOT / 'inputs/apple-trust.bundle'
DEFAULT_TRUST_APPENDER = SNAPMETAL_ROOT / 'third_party/unixnu/trust-append-module.py'

INFO_PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
\t<key>CFBundleExecutable</key>
\t<string>NativeAdrenoMetal</string>
\t<key>CFBundleIdentifier</key>
\t<string>org.blu-sharky.NativeAdrenoMetal</string>
\t<key>CFBundlePackageType</key>
\t<string>BNDL</string>
\t<key>CFBundleShortVersionString</key>
\t<string>1</string>
\t<key>CFBundleVersion</key>
\t<string>1</string>
\t<key>MinimumOSVersion</key>
\t<string>27.0</string>
\t<key>NSPrincipalClass</key>
\t<string>NativeAdrenoMetalDevice</string>
</dict>
</plist>
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def extract_cdhash(binary: Path) -> str:
    res = subprocess.run(
        ['codesign', '--display', '--verbose=4', str(binary)],
        capture_output=True, text=True, check=True,
    )
    m = re.search(r'^CDHash=([0-9a-f]{40})$', res.stderr, re.M)
    if not m:
        raise RuntimeError(f'CDHash not found in codesign output for {binary}:\n{res.stderr}')
    if 'Page size=4096' not in res.stderr:
        raise RuntimeError(f'Expected 4096-byte signature page size for {binary}:\n{res.stderr}')
    return m.group(1)


def pack_ngpuadd2(entries: list[tuple[str, int, bytes]], out_path: Path) -> None:
    body = bytearray()
    for name, mode, data in entries:
        name_bytes = name.encode('utf-8') + b'\0'
        if len(name_bytes) > 160:
            raise ValueError(f'entry name too long: {name}')
        packed = zlib.compress(data, 9)
        body += struct.pack('<IIQQ', len(name_bytes), mode, len(data), len(packed))
        body += name_bytes + bytes((-len(name_bytes)) % 8)
        body += packed + bytes((-len(packed)) % 8)
    header = b'NGPUADD2' + struct.pack('<IIQ', len(entries), 0, 24 + len(body))
    out_path.write_bytes(header + body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT,
                        help='Output directory (default: ./out/snapmetal-m1-probe). It is deleted and recreated.')
    parser.add_argument('--developer-dir', default=None,
                        help='Xcode developer dir (default: $DEVELOPER_DIR, xcode-select, /Applications/Xcode*.app)')
    parser.add_argument('--bundle-only', action='store_true',
                        help='Skip owner-trust.bundle / runtime-assets.json (no external inputs needed)')
    parser.add_argument('--apple-trust', type=Path, default=DEFAULT_APPLE_TRUST)
    parser.add_argument('--trust-appender', type=Path, default=DEFAULT_TRUST_APPENDER)
    args = parser.parse_args()

    if not args.bundle_only:
        for label, path, fix in (
                ('apple-trust.bundle', args.apple_trust, 'python3 scripts/make-apple-trust-bundle.py --ipsw <IPSW>'),
                ('trust-append-module.py', args.trust_appender, 'python3 scripts/fetch-unixnu-tools.py')):
            if not path.is_file():
                raise SystemExit(f'{label} not found: {path}\n  -> {fix}  (or use --bundle-only)')

    out_dir = args.output.resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env['DEVELOPER_DIR'] = resolve_developer_dir(args.developer_dir)
    sdk = subprocess.check_output(
        ['xcrun', '--sdk', 'iphoneos', '--show-sdk-path'], text=True, env=env
    ).strip()
    clangxx = subprocess.check_output(
        ['xcrun', '--sdk', 'iphoneos', '--find', 'clang++'], text=True, env=env
    ).strip()

    addons_root = out_dir / 'addon-staging/addons'
    bundle_dir = addons_root / 'NativeAdrenoMetal.bundle'
    bundle_dir.mkdir(parents=True, exist_ok=True)

    common_flags = [
        clangxx,
        '-target', 'arm64e-apple-ios27.0',
        '-isysroot', sdk,
        '-O2',
        '-std=c++20',
        '-Wall', '-Wextra', '-Werror', '-Wpedantic',
        '-DSNAPMETAL_WITH_IOKIT=1',
        '-I' + str(SNAPMETAL_ROOT / 'include'),
    ]

    obj_dir = out_dir / 'obj'
    obj_dir.mkdir(parents=True, exist_ok=True)

    core_srcs = [
        SNAPMETAL_ROOT / 'src/a750_context.cpp',
        SNAPMETAL_ROOT / 'src/gmem_planner.cpp',
        SNAPMETAL_ROOT / 'src/ir3_isa.cpp',
        SNAPMETAL_ROOT / 'src/kmd_houji.cpp',
        SNAPMETAL_ROOT / 'src/m1_probe_runner.cpp',
        SNAPMETAL_ROOT / 'src/pm4_encoder.cpp',
    ]
    core_objs = []
    for src in core_srcs:
        obj = obj_dir / (src.stem + '.o')
        subprocess.run([*common_flags, '-fPIC', '-c', str(src), '-o', str(obj)], check=True, env=env)
        core_objs.append(str(obj))

    mm_obj = obj_dir / 'snapmetal_m1_bundle.o'
    subprocess.run([
        *common_flags,
        '-fobjc-arc',
        '-x', 'objective-c++',
        '-c', str(SNAPMETAL_ROOT / 'src/ios/snapmetal_m1_bundle.mm'),
        '-o', str(mm_obj),
    ], check=True, env=env)

    # Export snapmetal_m1_run_for_service from libsnapmetal.dylib (no ObjC class duplication).
    dylib_path = bundle_dir / 'libsnapmetal.dylib'
    subprocess.run([
        clangxx,
        '-target', 'arm64e-apple-ios27.0',
        '-isysroot', sdk,
        '-dynamiclib',
        '-install_name', '@loader_path/libsnapmetal.dylib',
        '-o', str(dylib_path),
        *core_objs,
    ], check=True, env=env)

    # Compile bundle executable cleanly linking @loader_path/libsnapmetal.dylib.
    bundle_exe = bundle_dir / 'NativeAdrenoMetal'
    subprocess.run([
        clangxx,
        '-target', 'arm64e-apple-ios27.0',
        '-isysroot', sdk,
        '-bundle',
        '-Wl,-U,_OBJC_CLASS_$__MTLDevice',
        '-Wl,-U,_OBJC_METACLASS_$__MTLDevice',
        '-o', str(bundle_exe),
        str(mm_obj),
        str(dylib_path),
        '-framework', 'Foundation',
        '-framework', 'Metal',
        '-framework', 'CoreFoundation',
    ], check=True, env=env)

    # Verify zero forbidden dependencies & no macOS /Versions/A/IOKit paths.
    for bin_path in (dylib_path, bundle_exe):
        otool_out = subprocess.check_output(['otool', '-L', str(bin_path)], text=True)
        for bad in ('Versions/A/IOKit', 'vulkan', 'freedreno', 'moltenvk', 'metal2vulkan'):
            if bad.lower() in otool_out.lower():
                raise RuntimeError(f'Forbidden dependency "{bad}" in {bin_path}:\n{otool_out}')

    (bundle_dir / 'Info.plist').write_text(INFO_PLIST)
    (addons_root / 'NativeAdrenoMetal.publish').write_text('1\n')

    # Ad-hoc sign with 4096-byte signature pages matching iOS 27 AMFI expectations.
    subprocess.run([
        'codesign', '--force', '--sign', '-', '--pagesize', '4096',
        '--identifier', 'org.snapmetal.libsnapmetal', str(dylib_path),
    ], check=True)
    subprocess.run(['codesign', '--verify', '--strict', str(dylib_path)], check=True)

    subprocess.run([
        'codesign', '--force', '--sign', '-', '--pagesize', '4096',
        '--identifier', 'org.blu-sharky.NativeAdrenoMetal', str(bundle_dir),
    ], check=True)
    subprocess.run(['codesign', '--verify', '--strict', str(bundle_exe)], check=True)

    cdhash_dylib = extract_cdhash(dylib_path)
    cdhash_bundle = extract_cdhash(bundle_exe)
    cdhashes = sorted([cdhash_dylib, cdhash_bundle])
    if len(set(cdhashes)) != 2:
        raise RuntimeError('Expected two distinct CDHashes for dylib and bundle')

    # Pack NGPUADD2 gpuaddon.bin with exact file tree under addons/.
    pack_paths = sorted(p for p in addons_root.rglob('*') if p.is_file())
    entries = []
    for p in pack_paths:
        rel = 'addons/' + p.relative_to(addons_root).as_posix()
        mode = 0o755 if p in (dylib_path, bundle_exe) else 0o644
        entries.append((rel, mode, p.read_bytes()))
    addon_bin = out_dir / 'gpuaddon.bin'
    pack_ngpuadd2(entries, addon_bin)

    if args.bundle_only:
        shutil.rmtree(obj_dir)
        print(json.dumps({'passed': True, 'mode': 'bundle-only', 'output': str(out_dir),
                          'addon_bytes': addon_bin.stat().st_size, 'cdhashes': cdhashes}, indent=2))
        return

    # Append our 2 exact CDHashes onto the original Apple trust modules -> owner-trust.bundle.
    trust_bundle = out_dir / 'owner-trust.bundle'
    subprocess.run([
        sys.executable, str(args.trust_appender),
        str(args.apple_trust), str(trust_bundle), *cdhashes,
    ], check=True)

    # Write build.py-compatible runtime-assets.json inside out_dir.
    manifest = {
        'passed': True,
        'stage': 'D5 native GPU runtime assets',
        'target': 'houji',
        'system': {
            'product': 'iPhone17,1',
            'build': '24A446',
            'os': 'ios27',
            'arch': 'arm64e',
        },
        'addon': {
            'path': str(addon_bin),
            'sha256': sha256_file(addon_bin),
        },
        'trust': {
            'path': str(trust_bundle),
            'sha256': sha256_file(trust_bundle),
        },
        'code': {
            'addons/NativeAdrenoMetal.bundle/NativeAdrenoMetal': {
                'sha256': sha256_file(bundle_exe),
                'cdhash': cdhash_bundle,
            },
            'addons/NativeAdrenoMetal.bundle/libsnapmetal.dylib': {
                'sha256': sha256_file(dylib_path),
                'cdhash': cdhash_dylib,
            },
        },
        'exact_added_cdhashes': cdhashes,
        'original_trust_modules_unchanged': True,
        'original_System_and_Data_modified': False,
        'runtime_qualified': False,
        'bootable_payload': False,
        'snapmetal_probe': True,
    }
    (out_dir / 'runtime-assets.json').write_text(json.dumps(manifest, indent=2) + '\n')
    shutil.rmtree(obj_dir)
    print(json.dumps({
        'passed': True,
        'output': str(out_dir),
        'addon_bytes': addon_bin.stat().st_size,
        'cdhashes': cdhashes,
    }, indent=2))


if __name__ == '__main__':
    main()
