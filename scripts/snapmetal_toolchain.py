"""Shared host-toolchain helpers for the SnapMetal iOS build scripts.

The iOS build needs an Xcode whose iPhoneOS SDK is at least 27.0: the Metal driver bundle
implements the iOS 27 MTLDevice protocol surface and is compiled with -Werror, so an older
SDK fails to compile it. Command Line Tools alone do not ship an iPhoneOS SDK.

Resolution order for the developer directory:
  1. --developer-dir / $DEVELOPER_DIR (used as given)
  2. `xcode-select -p`, if it contains an iPhoneOS SDK
  3. /Applications/Xcode-beta.app, /Applications/Xcode.app
"""
import os
import subprocess
from pathlib import Path

MIN_IOS_SDK = (27, 0)
CANDIDATES = (
    '/Applications/Xcode-beta.app/Contents/Developer',
    '/Applications/Xcode.app/Contents/Developer',
)


def _sdk_version(developer_dir):
    env = dict(os.environ, DEVELOPER_DIR=developer_dir)
    try:
        out = subprocess.run(['xcrun', '--sdk', 'iphoneos', '--show-sdk-version'],
                             capture_output=True, text=True, env=env, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    parts = []
    for p in out.split('.')[:2]:
        parts.append(int(p) if p.isdigit() else 0)
    return tuple(parts + [0] * (2 - len(parts)))


def resolve_developer_dir(explicit=None):
    """Return a developer dir whose iPhoneOS SDK is new enough, or raise SystemExit with advice."""
    if explicit:
        candidates = [explicit]
    elif os.environ.get('DEVELOPER_DIR'):
        candidates = [os.environ['DEVELOPER_DIR']]
    else:
        candidates = []
        try:
            selected = subprocess.run(['xcode-select', '-p'], capture_output=True, text=True,
                                      check=True).stdout.strip()
            if selected:
                candidates.append(selected)
        except (OSError, subprocess.CalledProcessError):
            pass
        candidates += [c for c in CANDIDATES if c not in candidates]
    seen = []
    for cand in candidates:
        if not Path(cand).is_dir():
            seen.append(f'{cand}: not found')
            continue
        ver = _sdk_version(cand)
        if ver is None:
            seen.append(f'{cand}: no iPhoneOS SDK')
            continue
        if ver < MIN_IOS_SDK:
            seen.append(f'{cand}: iPhoneOS SDK {ver[0]}.{ver[1]} < {MIN_IOS_SDK[0]}.{MIN_IOS_SDK[1]}')
            continue
        return cand
    raise SystemExit(
        'No Xcode with an iPhoneOS SDK >= %d.%d was found.\n  %s\n'
        'Install Xcode 27 (or newer) and pass --developer-dir /path/to/Xcode.app/Contents/Developer '
        'or set DEVELOPER_DIR. Command Line Tools alone cannot build the iOS targets.'
        % (MIN_IOS_SDK[0], MIN_IOS_SDK[1], '\n  '.join(seen) or '(no candidates)'))


if __name__ == '__main__':
    import sys
    print(resolve_developer_dir(sys.argv[1] if len(sys.argv) > 1 else None))
