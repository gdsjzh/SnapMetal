#!/usr/bin/env python3
"""Fetch the two UniXNU trust-cache helpers used by the full runtime-assets package.

The files are third-party (UniXNU, BSD-2-Clause-Patent) and are not stored in this
repository. They are downloaded from a pinned commit and verified by SHA-256:

  scripts/trust-append-module.py  append one module with the SnapMetal CDHashes to a trust bundle
  scripts/bundle-ipsw-trust.py    bundle the unmodified IPSW trust caches into apple-trust.bundle

Output: third_party/unixnu/ (git-ignored). Run once after cloning:

  python3 scripts/fetch-unixnu-tools.py           # download + verify
  python3 scripts/fetch-unixnu-tools.py --check   # verify only, no network
"""
import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'third_party/unixnu'
REPO = 'UniXNU/UniXNU'
COMMIT = '9bfc45a7d77109f629eba466d343becd136188de'
FILES = {
    # upstream path                   : (local name, sha256)
    'scripts/trust-append-module.py': ('trust-append-module.py',
                                       '5de6c87ea926e2c9b6eefba8ecf643dec656e693d24aa51d7c06f7fb0e57fa4d'),
    'scripts/bundle-ipsw-trust.py':   ('bundle-ipsw-trust.py',
                                       'e45464ce5b98c4f7cb66dc3ce7f86aac2c479f2dab6bb403619519d81ee71bb5'),
    'LICENSE':                        ('LICENSE',
                                       '5b1d3d911103cb0f41641ec0964c5ac1f7e229f57aa072b6ac38bae913a1307b'),
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def check():
    ok = True
    for upstream, (name, digest) in FILES.items():
        path = DEST / name
        if not path.is_file():
            print(f'missing  {path.relative_to(ROOT)}')
            ok = False
        elif sha256(path.read_bytes()) != digest:
            print(f'MISMATCH {path.relative_to(ROOT)}')
            ok = False
        else:
            print(f'ok       {path.relative_to(ROOT)}')
    return ok


def download(upstream):
    """Try raw.githubusercontent.com, then the GitHub contents API (some networks block the former).
    Honours https_proxy / HTTPS_PROXY."""
    sources = (
        (f'https://raw.githubusercontent.com/{REPO}/{COMMIT}/{upstream}', {}),
        (f'https://api.github.com/repos/{REPO}/contents/{upstream}?ref={COMMIT}',
         {'Accept': 'application/vnd.github.raw', 'User-Agent': 'snapmetal-fetch'}),
    )
    errors = []
    for url, headers in sources:
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                return url, r.read()
        except OSError as e:
            errors.append(f'  {url}: {e}')
    sys.exit(f'could not download {upstream}:\n' + '\n'.join(errors)
             + '\nSet https_proxy if you need a proxy, or download the file by hand into '
               f'{DEST.relative_to(ROOT)}/ and run with --check.')


def fetch():
    DEST.mkdir(parents=True, exist_ok=True)
    for upstream, (name, digest) in FILES.items():
        path = DEST / name
        if path.is_file() and sha256(path.read_bytes()) == digest:
            print(f'ok       {path.relative_to(ROOT)} (cached)')
            continue
        url, data = download(upstream)
        got = sha256(data)
        if got != digest:
            sys.exit(f'{url}: sha256 {got} != pinned {digest}')
        path.write_bytes(data)
        if name.endswith('.py'):
            os.chmod(path, 0o755)
        print(f'fetched  {path.relative_to(ROOT)}  ({REPO}@{COMMIT[:12]})')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--check', action='store_true', help='verify existing files only (no network)')
    args = parser.parse_args()
    if args.check:
        sys.exit(0 if check() else 1)
    fetch()


if __name__ == '__main__':
    main()
