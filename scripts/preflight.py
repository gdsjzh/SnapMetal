#!/usr/bin/env python3
"""Check the host toolchain and external inputs before building SnapMetal.

  python3 scripts/preflight.py            # host CMake build + ctest
  python3 scripts/preflight.py --ios      # + iOS arm64e cross builds (bundle, probe, Diag/Perf apps)
  python3 scripts/preflight.py --full     # + full runtime-assets package (owner-trust.bundle)

Every failed check prints what is missing and how to get it. Exit status is non-zero if a
required check fails. Nothing is downloaded or modified.
"""
import argparse
import hashlib
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))

MIN_CMAKE = (3, 20)
# snapmetal-airc / m2 / m3 tests; the runtime itself never links LLVM. src/compiler/air_frontend.cpp
# uses llvm::UncondBrInst / CondBrInst, which LLVM 18 (Ubuntu 24.04) does not have; verified with 23.1.5.
MIN_LLVM = 23
APPLE_TRUST_24A446 = '8f0735dde9be6efc4db36ce45de0d44b94030bc11b22daed52879da8a3a937f3'

failures = 0


def report(ok, label, detail='', fix='', required=True):
    global failures
    tag = 'ok  ' if ok else ('FAIL' if required else 'warn')
    print(f'[{tag}] {label}' + (f': {detail}' if detail else ''))
    if not ok and fix:
        for line in fix.splitlines():
            print(f'       -> {line}')
    if not ok and required:
        failures += 1


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def version_tuple(text):
    m = re.search(r'(\d+)\.(\d+)(?:\.(\d+))?', text or '')
    return tuple(int(x or 0) for x in m.groups()) if m else None


def check_host():
    print('== Host build (CMake + ctest)')
    report(True, 'host', f'{platform.system()} {platform.release()} {platform.machine()}, Python {platform.python_version()}')
    cmake = run(['cmake', '--version'])
    v = version_tuple(cmake)
    report(bool(v and v[:2] >= MIN_CMAKE), 'cmake >= 3.20', cmake.splitlines()[0] if cmake else 'not found',
           'brew install cmake  (or your distribution package)')
    cxx = shutil.which('c++') or shutil.which('clang++') or shutil.which('g++')
    cxx_ver = run([cxx, '--version']) if cxx else None
    report(bool(cxx_ver), 'C++20 compiler', cxx_ver.splitlines()[0] if cxx_ver else 'not found',
           'Install Xcode Command Line Tools (xcode-select --install) or clang >= 15')
    llvm_config = None
    for cand in ('/opt/homebrew/opt/llvm/bin/llvm-config', '/usr/local/opt/llvm/bin/llvm-config'):
        if Path(cand).is_file():
            llvm_config = cand
            break
    llvm_config = llvm_config or shutil.which('llvm-config')
    lv = run([llvm_config, '--version']) if llvm_config else None
    major = int(lv.split('.')[0]) if lv and lv.split('.')[0].isdigit() else 0
    report(major >= MIN_LLVM, f'llvm-config (LLVM >= {MIN_LLVM}, optional)',
           f'{llvm_config} {lv}' if lv else 'not found',
           'brew install llvm   (Linux: LLVM 23 from apt.llvm.org; distribution LLVM 18 is too old)\n'
           'or configure with -DSNAPMETAL_BUILD_COMPILER=OFF (6 of 8 test suites, no LLVM needed)',
           required=False)


def check_ios():
    print('== iOS arm64e cross builds')
    is_mac = platform.system() == 'Darwin'
    report(is_mac, 'macOS host', platform.system(), 'The iOS targets need Xcode, which only runs on macOS.')
    if not is_mac:
        return
    from snapmetal_toolchain import resolve_developer_dir, MIN_IOS_SDK
    try:
        dev = resolve_developer_dir()
        env_sdk = run(['env', f'DEVELOPER_DIR={dev}', 'xcrun', '--sdk', 'iphoneos', '--show-sdk-version'])
        xcode = run(['env', f'DEVELOPER_DIR={dev}', 'xcodebuild', '-version']) or ''
        report(True, f'Xcode with iPhoneOS SDK >= {MIN_IOS_SDK[0]}.{MIN_IOS_SDK[1]}',
               f'{dev} ({" ".join(xcode.split())}, SDK {env_sdk})')
    except SystemExit as e:
        report(False, 'Xcode with iPhoneOS SDK >= 27.0', 'not found', str(e))
    for tool in ('codesign', 'otool'):
        report(bool(shutil.which(tool)), tool, shutil.which(tool) or 'not found', 'xcode-select --install')
    metal = run(['system_profiler', 'SPDisplaysDataType'])
    report(bool(metal and 'Metal' in metal), 'host Metal GPU (SnapMetalDiag/Perf compile shaders.metal on the host)',
           'present' if metal and 'Metal' in metal else 'not detected',
           'tools/*/build.py compile default.metallib with the host Metal framework', required=False)


def check_full():
    print('== Full runtime-assets package (owner-trust.bundle)')
    import importlib.util
    spec = importlib.util.spec_from_file_location('fetch', ROOT / 'scripts/fetch-unixnu-tools.py')
    fetch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fetch)
    for upstream, (name, digest) in fetch.FILES.items():
        p = fetch.DEST / name
        ok = p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == digest
        report(ok, f'third_party/unixnu/{name} (UniXNU @ {fetch.COMMIT[:12]})',
               'verified' if ok else ('sha256 mismatch' if p.is_file() else 'missing'),
               'python3 scripts/fetch-unixnu-tools.py')
    trust = ROOT / 'inputs/apple-trust.bundle'
    if trust.is_file():
        h = hashlib.sha256(trust.read_bytes()).hexdigest()
        report(True, 'inputs/apple-trust.bundle', h[:16] + '...')
        report(h == APPLE_TRUST_24A446, 'apple-trust.bundle is the iPhone17,1 24A446 bundle', h[:16] + '...',
               'Fine for other iOS builds; the reference device image used 24A446.', required=False)
    else:
        report(False, 'inputs/apple-trust.bundle (Apple trust caches, not distributed)', 'missing',
               'python3 scripts/make-apple-trust-bundle.py --ipsw <iPhone17,1_27.0.1_24A446_Restore.ipsw>\n'
               'or pass --apple-trust <path> to build-and-package-snapmetal.py')
    report(True, 'vpu33_4v.mbn (Qualcomm video firmware, optional)',
           'pass --vpu33-firmware <path> only if your kernel loads it from gpuaddon.bin', required=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--ios', action='store_true', help='also check the iOS cross-build toolchain')
    parser.add_argument('--full', action='store_true', help='also check the full-package external inputs')
    args = parser.parse_args()
    check_host()
    if args.ios or args.full:
        check_ios()
    if args.full:
        check_full()
    print('preflight:', 'OK' if failures == 0 else f'{failures} required check(s) failed')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
