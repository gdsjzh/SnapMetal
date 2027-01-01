#!/usr/bin/env python3
"""Build, sign, and package the pure-SnapMetal iOS 27 NativeAdrenoMetal.bundle + gpuaddon.bin
(ZERO Vulkan / Turnip / metal2vulkan / AdrenoMetal).

Modes:
  --bundle-only   compile, link, ad-hoc sign and pack gpuaddon.bin. Needs only Xcode 27+.
  (default)       additionally append the CDHashes to Apple's trust caches -> owner-trust.bundle
                  and write runtime-assets.json. Needs two inputs that are not in this repository:
                    inputs/apple-trust.bundle           scripts/make-apple-trust-bundle.py (from the IPSW)
                    third_party/unixnu/trust-append-module.py   scripts/fetch-unixnu-tools.py
                  Optional: --vpu33-firmware (Qualcomm video firmware from the device).
  --workspace DIR legacy UniXNU workspace layout (ios27-baseline/...) for all of the above.

Run  python3 scripts/preflight.py --full  to check every input before building.
"""
import argparse
import concurrent.futures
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
DEFAULT_APPLE_TRUST = SNAPMETAL_ROOT / 'inputs/apple-trust.bundle'
DEFAULT_TRUST_APPENDER = SNAPMETAL_ROOT / 'third_party/unixnu/trust-append-module.py'
DEFAULT_CLIENTS = SNAPMETAL_ROOT / 'config/NativeAdrenoMetal.clients'
VPU33_ARCHIVE_PATH = 'firmware/qcom/sm8650/houji/vpu33_4v.mbn'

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
    parser.add_argument(
        '--workspace',
        type=Path,
        default=Path(os.environ['SNAPMETAL_WORKSPACE_ROOT']) if os.environ.get('SNAPMETAL_WORKSPACE_ROOT') else None,
        help='Optional legacy UniXNU/iOS27 workspace root (default: $SNAPMETAL_WORKSPACE_ROOT, else unused)',
    )
    parser.add_argument(
        '--output',
        type=Path,
        default=None,
        help='Output directory (default: ./build-bundle with --bundle-only, ./out/snapmetal-full otherwise, '
             'or <workspace>/ios27-baseline/runtime/command-inputs/24-snapmetal-full with --workspace)',
    )
    parser.add_argument(
        '--bundle-only',
        action='store_true',
        help='Build, verify, and ad-hoc sign NativeAdrenoMetal.bundle + libsnapmetal.dylib without requiring a UniXNU trustcache workspace',
    )
    parser.add_argument('--developer-dir', default=None,
                        help='Xcode developer dir (default: $DEVELOPER_DIR, xcode-select, /Applications/Xcode*.app)')
    parser.add_argument('--ios-target', default=os.environ.get('SNAPMETAL_IOS_TARGET', 'arm64e-apple-ios27.0'))
    parser.add_argument('--apple-trust', type=Path, default=None,
                        help='Base apple-trust.bundle (default: inputs/apple-trust.bundle; see scripts/make-apple-trust-bundle.py)')
    parser.add_argument('--trust-appender', type=Path, default=None,
                        help='trust-append-module.py (default: third_party/unixnu/; see scripts/fetch-unixnu-tools.py)')
    parser.add_argument('--clients', type=Path, default=None,
                        help='NativeAdrenoMetal.clients allowlist (default: config/NativeAdrenoMetal.clients)')
    parser.add_argument(
        '--vpu33-firmware',
        type=Path,
        default=Path(os.environ['SNAPMETAL_VPU33_FIRMWARE']) if 'SNAPMETAL_VPU33_FIRMWARE' in os.environ else None,
        help='Optional path to VPU33 firmware (vpu33_4v.mbn) to pack into gpuaddon.bin',
    )
    parser.add_argument(
        '--no-vpu33',
        action='store_true',
        help='Skip packing vpu33_4v.mbn into gpuaddon.bin',
    )
    parser.add_argument(
        '--framefix',
        type=int,
        default=1,
        help='Default SNAPMETAL_FRAMEFIX_DEFAULT bitmask (default: 1)',
    )
    args = parser.parse_args()

    workspace_root = args.workspace.resolve() if args.workspace else None

    def pick(explicit, legacy_rel, default):
        # explicit flag > legacy workspace file (if present) > repository default
        if explicit is not None:
            return explicit.resolve()
        if workspace_root is not None and (workspace_root / legacy_rel).is_file():
            return workspace_root / legacy_rel
        return default

    apple_trust = pick(args.apple_trust,
                       'ios27-baseline/runtime/command-inputs/22-gpu-runtime-r2507-opt-008/apple-trust.bundle',
                       DEFAULT_APPLE_TRUST)
    trust_appender = pick(args.trust_appender, 'ios27-baseline/xnu-tree/scripts/trust-append-module.py',
                          DEFAULT_TRUST_APPENDER)
    clients_source = pick(args.clients, 'houji-sys/graphics/metal/NativeAdrenoMetal.clients', DEFAULT_CLIENTS)
    if args.output is not None:
        out_dir = args.output.resolve()
    elif args.bundle_only:
        out_dir = (SNAPMETAL_ROOT / 'build-bundle').resolve()
    elif workspace_root is not None:
        out_dir = (workspace_root / 'ios27-baseline/runtime/command-inputs/24-snapmetal-full').resolve()
    else:
        out_dir = (SNAPMETAL_ROOT / 'out/snapmetal-full').resolve()

    if not args.bundle_only:
        # Fail before compiling if an external input of the full package is missing.
        missing = []
        if not apple_trust.is_file():
            missing.append(f'  apple-trust.bundle: {apple_trust}\n'
                           '    -> python3 scripts/make-apple-trust-bundle.py --ipsw <iPhone17,1 24A446 IPSW>'
                           ' (or pass --apple-trust)')
        if not trust_appender.is_file():
            missing.append(f'  trust-append-module.py: {trust_appender}\n'
                           '    -> python3 scripts/fetch-unixnu-tools.py (or pass --trust-appender)')
        if missing:
            raise SystemExit('Full package inputs are missing (use --bundle-only to skip the trust bundle):\n'
                             + '\n'.join(missing))

    vpu33_bytes = None
    vpu33_sha256 = None
    if not args.no_vpu33 and not args.bundle_only and args.vpu33_firmware is not None:
        vpu33_path = args.vpu33_firmware.resolve()
        if not vpu33_path.is_file():
            raise FileNotFoundError(
                f'VPU33 firmware not found: {vpu33_path} '
                '(pass --vpu33-firmware <path> or --no-vpu33)'
            )
        vpu33_bytes = vpu33_path.read_bytes()
        vpu33_sha256 = hashlib.sha256(vpu33_bytes).hexdigest()

    out_dir.mkdir(parents=True, exist_ok=True)
    # Clean ONLY known generated build artifacts so unrelated *-backup.bin files
    # (e.g. gpuaddon-v34-backup.bin) in out_dir are always preserved!
    for artifact_name in (
        'addon-staging',
        'obj',
        'gpuaddon.bin',
        'owner-trust.bundle',
        'runtime-assets.json',
    ):
        artifact_path = out_dir / artifact_name
        if artifact_path.is_dir():
            shutil.rmtree(artifact_path)
        elif artifact_path.exists() or artifact_path.is_symlink():
            artifact_path.unlink()

    developer_dir = resolve_developer_dir(args.developer_dir)
    env = dict(os.environ)
    env['DEVELOPER_DIR'] = developer_dir
    sdk = subprocess.check_output(
        ['xcrun', '--sdk', 'iphoneos', '--show-sdk-path'], text=True, env=env
    ).strip()
    clangxx = subprocess.check_output(
        ['xcrun', '--sdk', 'iphoneos', '--find', 'clang++'], text=True, env=env
    ).strip()

    addons_root = out_dir / 'addon-staging/addons'
    bundle_dir = addons_root / 'NativeAdrenoMetal.bundle'
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # Everything that decides what a compiled shader looks like: part of the on-device cache version.
    fp = hashlib.sha256()
    for src in sorted([*(SNAPMETAL_ROOT / 'src/compiler').glob('*.cpp'),
                       *(SNAPMETAL_ROOT / 'src/compiler').glob('*.inc'),
                       SNAPMETAL_ROOT / 'src/ir3_isa.cpp',
                       *(SNAPMETAL_ROOT / 'include/snapmetal').glob('ir3_*.hpp'),
                       SNAPMETAL_ROOT / 'include/snapmetal/snap_ir.hpp',
                       SNAPMETAL_ROOT / 'include/snapmetal/bitcode_air_reader.hpp',
                       SNAPMETAL_ROOT / 'include/snapmetal/metallib_reader.hpp',
                       SNAPMETAL_ROOT / 'include/snapmetal/dag_parser.hpp',
                       SNAPMETAL_ROOT / 'src/runtime.cpp']):
        fp.update(src.name.encode() + b'\0' + src.read_bytes())
    fingerprint_flag = '-DSNAPMETAL_COMPILER_FINGERPRINT=%du' % (int(fp.hexdigest()[:8], 16) | 1)
    print('shader cache version:', fingerprint_flag)

    common_flags = [
        clangxx,
        '-target', args.ios_target,
        '-isysroot', sdk,
        '-O3',
        '-DNDEBUG',
        '-std=c++20',
        '-Wall', '-Wextra', '-Werror', '-Wpedantic',
        '-DSNAPMETAL_WITH_IOKIT=1',
        '-DSNAPMETAL_FRAMEFIX_DEFAULT=%du' % args.framefix,
        fingerprint_flag,
        '-I' + str(SNAPMETAL_ROOT / 'include'),
    ]

    obj_dir = out_dir / 'obj'
    obj_dir.mkdir(parents=True, exist_ok=True)

    core_srcs = [
        SNAPMETAL_ROOT / 'src/a750_3d.cpp',
        SNAPMETAL_ROOT / 'src/a750_context.cpp',
        SNAPMETAL_ROOT / 'src/apple8_engines.cpp',
        SNAPMETAL_ROOT / 'src/compiler/bitcode_air_reader.cpp',
        SNAPMETAL_ROOT / 'src/compiler/dag_parser.cpp',
        SNAPMETAL_ROOT / 'src/compiler/ir3_codegen.cpp',
        SNAPMETAL_ROOT / 'src/compiler/metallib_reader.cpp',
        SNAPMETAL_ROOT / 'src/compiler/snap_ir.cpp',
        SNAPMETAL_ROOT / 'src/forensic_probe.cpp',
        SNAPMETAL_ROOT / 'src/gmem_planner.cpp',
        SNAPMETAL_ROOT / 'src/gpu_bvh8_builder.cpp',
        SNAPMETAL_ROOT / 'src/ir3_isa.cpp',
        SNAPMETAL_ROOT / 'src/kmd_houji.cpp',
        SNAPMETAL_ROOT / 'src/m1_probe_runner.cpp',
        SNAPMETAL_ROOT / 'src/pm4_encoder.cpp',
        SNAPMETAL_ROOT / 'src/runtime.cpp',
    ]
    core_objs = [str(obj_dir / (src.stem + '.o')) for src in core_srcs]
    mm_obj = obj_dir / 'snapmetal_metal_bundle.o'
    compile_jobs = [
        [
            *common_flags,
            *(['-O1'] if src.name == 'ir3_codegen.cpp' else []),
            '-fPIC', '-c', str(src), '-o', str(obj_dir / (src.stem + '.o')),
        ]
        for src in core_srcs
    ]
    compile_jobs.append([
        clangxx,
        '-target', args.ios_target,
        '-isysroot', sdk,
        '-O3',
        '-DNDEBUG',
        '-std=c++20',
        '-Wall', '-Wextra', '-Werror',
        '-Wprotocol', '-Wmethod-signatures', '-Woverriding-method-mismatch',
        '-Wno-deprecated-declarations',
        '-DSNAPMETAL_WITH_IOKIT=1',
        fingerprint_flag,
        '-I' + str(SNAPMETAL_ROOT / 'include'),
        '-I' + str(SNAPMETAL_ROOT / 'src/ios'),
        '-fobjc-arc',
        '-x', 'objective-c++',
        '-c', str(SNAPMETAL_ROOT / 'src/ios/snapmetal_metal_bundle.mm'),
        '-o', str(mm_obj),
    ])
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        list(ex.map(lambda cmd: subprocess.run(cmd, check=True, env=env), compile_jobs))

    display_bundle_obj = obj_dir / 'houji_display_hooks_bundle.o'
    subprocess.run([
        clangxx,
        '-target', 'arm64e-apple-ios27.0',
        '-isysroot', sdk,
        '-O3',
        '-DNDEBUG',
        '-std=c++20',
        '-Wall', '-Wextra', '-Werror',
        '-Wno-deprecated-declarations',
        '-I' + str(SNAPMETAL_ROOT / 'src/ios'),
        '-fno-objc-arc',
        '-fPIC',
        '-x', 'objective-c++',
        '-c', str(SNAPMETAL_ROOT / 'src/ios/houji_display_hooks.mm'),
        '-o', str(display_bundle_obj),
    ], check=True, env=env)

    display_dylib_obj = obj_dir / 'houji_display_hooks_dylib.o'
    subprocess.run([
        clangxx,
        '-target', 'arm64e-apple-ios27.0',
        '-isysroot', sdk,
        '-O3',
        '-DNDEBUG',
        '-std=c++20',
        '-Wall', '-Wextra', '-Werror',
        '-Wno-deprecated-declarations',
        '-DHOUJI_DISPLAY_DYLIB=1',
        '-I' + str(SNAPMETAL_ROOT / 'src/ios'),
        '-fno-objc-arc',
        '-fPIC',
        '-x', 'objective-c++',
        '-c', str(SNAPMETAL_ROOT / 'src/ios/houji_display_hooks.mm'),
        '-o', str(display_dylib_obj),
    ], check=True, env=env)

    dylib_path = bundle_dir / 'libsnapmetal.dylib'
    subprocess.run([
        clangxx,
        '-target', args.ios_target,
        '-isysroot', sdk,
        '-dynamiclib',
        '-install_name', '@loader_path/libsnapmetal.dylib',
        '-o', str(dylib_path),
        *core_objs,
    ], check=True, env=env)

    display_dylib_path = bundle_dir / 'libhouji_display.dylib'
    subprocess.run([
        clangxx,
        '-target', 'arm64e-apple-ios27.0',
        '-isysroot', sdk,
        '-dynamiclib',
        '-install_name', '/System/Library/Extensions/NativeAdrenoMetal.bundle/libhouji_display.dylib',
        '-o', str(display_dylib_path),
        str(display_dylib_obj),
        '-framework', 'Foundation',
        '-framework', 'CoreFoundation',
    ], check=True, env=env)

    bundle_exe = bundle_dir / 'NativeAdrenoMetal'
    subprocess.run([
        clangxx,
        '-target', args.ios_target,
        '-isysroot', sdk,
        '-bundle',
        '-Wl,-U,_OBJC_CLASS_$__MTLDevice',
        '-Wl,-U,_OBJC_METACLASS_$__MTLDevice',
        '-o', str(bundle_exe),
        str(mm_obj),
        str(display_bundle_obj),
        str(dylib_path),
        '-framework', 'Foundation',
        '-framework', 'Metal',
        '-framework', 'IOSurface',
        '-framework', 'CoreFoundation',
    ], check=True, env=env)

    for bin_path in (dylib_path, display_dylib_path, bundle_exe):
        otool_out = subprocess.check_output(['otool', '-L', str(bin_path)], text=True)
        for bad in ('Versions/A/IOKit', 'vulkan', 'freedreno', 'turnip', 'moltenvk', 'metal2vulkan'):
            if bad.lower() in otool_out.lower():
                raise RuntimeError(f'Forbidden dependency "{bad}" in {bin_path}:\n{otool_out}')

    (bundle_dir / 'Info.plist').write_text(INFO_PLIST)
    (addons_root / 'NativeAdrenoMetal.publish').write_text('1\n')
    clients_text = (
        clients_source.read_text() if clients_source.is_file()
        else 'backboardd\niconservicesagent\nPosterBoard\nSBRendererService\n'
    )
    (addons_root / 'NativeAdrenoMetal.clients').write_text(clients_text)

    subprocess.run([
        'codesign', '--force', '--sign', '-', '--pagesize', '4096',
        '--identifier', 'org.snapmetal.libsnapmetal', str(dylib_path),
    ], check=True)
    subprocess.run(['codesign', '--verify', '--strict', str(dylib_path)], check=True)

    subprocess.run([
        'codesign', '--force', '--sign', '-', '--pagesize', '4096',
        '--identifier', 'org.houji.display-hooks', str(display_dylib_path),
    ], check=True)
    subprocess.run(['codesign', '--verify', '--strict', str(display_dylib_path)], check=True)

    subprocess.run([
        'codesign', '--force', '--sign', '-', '--pagesize', '4096',
        '--identifier', 'org.blu-sharky.NativeAdrenoMetal', str(bundle_dir),
    ], check=True)
    subprocess.run(['codesign', '--verify', '--strict', str(bundle_exe)], check=True)

    cdhash_dylib = extract_cdhash(dylib_path)
    cdhash_display = extract_cdhash(display_dylib_path)
    cdhash_bundle = extract_cdhash(bundle_exe)
    cdhashes = sorted([cdhash_dylib, cdhash_display, cdhash_bundle])
    if len(set(cdhashes)) != 3:
        raise RuntimeError('Expected three distinct CDHashes for dylib, display dylib, and bundle')

    pack_paths = sorted(p for p in addons_root.rglob('*') if p.is_file())
    entries = []
    for p in pack_paths:
        rel = 'addons/' + p.relative_to(addons_root).as_posix()
        mode = 0o755 if p in (dylib_path, display_dylib_path, bundle_exe) else 0o644
        entries.append((rel, mode, p.read_bytes()))
    if vpu33_bytes is not None:
        entries.append((VPU33_ARCHIVE_PATH, 0o644, vpu33_bytes))
    entries.sort(key=lambda item: item[0])
    addon_bin = out_dir / 'gpuaddon.bin'
    pack_ngpuadd2(entries, addon_bin)

    if args.bundle_only:
        shutil.rmtree(obj_dir)
        print(json.dumps({
            'passed': True,
            'mode': 'bundle-only',
            'output': str(out_dir),
            'bundle': str(bundle_dir),
            'gpuaddon': str(addon_bin),
            'cdhashes': cdhashes,
        }, indent=2))
        return

    trust_bundle = out_dir / 'owner-trust.bundle'
    subprocess.run([
        sys.executable, str(trust_appender),
        str(apple_trust), str(trust_bundle), *cdhashes,
    ], check=True)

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
            'addons/NativeAdrenoMetal.bundle/libhouji_display.dylib': {
                'sha256': sha256_file(display_dylib_path),
                'cdhash': cdhash_display,
            },
        },
        'exact_added_cdhashes': cdhashes,
        'original_trust_modules_unchanged': True,
        'original_System_and_Data_modified': False,
        'runtime_qualified': False,
        'bootable_payload': False,
        'snapmetal_full': True,
    }
    if vpu33_sha256 is not None and vpu33_bytes is not None:
        manifest['firmware'] = {
            VPU33_ARCHIVE_PATH: {
                'sha256': vpu33_sha256,
                'size': len(vpu33_bytes),
            },
        }
    (out_dir / 'runtime-assets.json').write_text(json.dumps(manifest, indent=2) + '\n')
    shutil.rmtree(obj_dir)
    print(json.dumps({
        'passed': True,
        'output': str(out_dir),
        'gpuaddon': str(addon_bin),
        'owner_trust': str(trust_bundle),
        'cdhashes': cdhashes,
        'vpu33_sha256': vpu33_sha256,
    }, indent=2))


if __name__ == '__main__':
    main()
