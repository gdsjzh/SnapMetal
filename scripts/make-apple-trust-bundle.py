#!/usr/bin/env python3
"""Create apple-trust.bundle (Apple's unmodified IPSW trust caches) for the full package.

apple-trust.bundle is Apple data and is NOT distributed with SnapMetal. Build it yourself from
the iOS IPSW of the target system. For the reference device (iPhone17,1 userspace, iOS 27.0.1
24A446) the three trust caches and the resulting bundle are pinned by SHA-256 below, so a
correct input reproduces the exact bundle the v0.2 device image was built with.

  # from the IPSW file itself (the .trustcache members are read from the zip, nothing else is unpacked)
  python3 scripts/make-apple-trust-bundle.py --ipsw iPhone17,1_27.0.1_24A446_Restore.ipsw

  # or from a directory that already contains the three .trustcache files
  python3 scripts/make-apple-trust-bundle.py --dir /path/to/trustcaches

Output: inputs/apple-trust.bundle (git-ignored). Requires the UniXNU helper fetched by
scripts/fetch-unixnu-tools.py (bundle-ipsw-trust.py does the actual bundling).

Other iOS builds: pass the trust caches explicitly, static (system volume) first, with
--files A B C --no-verify. The module order matters: module 0 is the static trust cache.
"""
import argparse
import hashlib
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLER = ROOT / 'third_party/unixnu/bundle-ipsw-trust.py'
DEFAULT_OUT = ROOT / 'inputs/apple-trust.bundle'

# iPhone17,1 iOS 27.0.1 (24A446), BuildManifest.plist sha256
# b5dd5d8702b0ed0b35e74d91ce872be227e04a135f21a2c3e776827906440375. Module order = list order.
TRUSTCACHES_24A446 = [
    ('043-70165-666.dmg.aea.trustcache', '80b0364868ad73891fa1b1478617aed59d781425e8397c7dd969914afc0536e4'),
    ('043-69419-713.dmg.aea.trustcache', '51519177c5288f5e71c9473f8a0e49f739b947acf1da30abb2993fb629f13b77'),
    ('043-69297-793.dmg.trustcache',     '821af680e62806b57e777f65a97c88a696eb0ce6f87d9aebf91570380de527d7'),
]
BUNDLE_SHA256_24A446 = '8f0735dde9be6efc4db36ce45de0d44b94030bc11b22daed52879da8a3a937f3'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def from_ipsw(ipsw, workdir):
    out = []
    with zipfile.ZipFile(ipsw) as z:
        names = {Path(n).name: n for n in z.namelist() if n.endswith('.trustcache')}
        for name, _ in TRUSTCACHES_24A446:
            if name not in names:
                sys.exit(f'{ipsw}: {name} not found (members: {sorted(names)}). '
                         'Is this the iPhone17,1 24A446 IPSW? For other builds use --files ... --no-verify.')
            dst = workdir / name
            dst.write_bytes(z.read(names[name]))
            out.append(dst)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument('--ipsw', type=Path, help='iOS IPSW (zip) of the target system')
    src.add_argument('--dir', type=Path, help='directory containing the .trustcache files')
    src.add_argument('--files', type=Path, nargs='+', help='explicit trust caches, static first')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--no-verify', action='store_true',
                        help='do not require the pinned 24A446 hashes (for other iOS builds)')
    args = parser.parse_args()

    if not BUNDLER.is_file():
        sys.exit(f'{BUNDLER.relative_to(ROOT)} is missing: run  python3 scripts/fetch-unixnu-tools.py')

    with tempfile.TemporaryDirectory() as td:
        if args.ipsw:
            files = from_ipsw(args.ipsw, Path(td))
        elif args.dir:
            files = [args.dir / name for name, _ in TRUSTCACHES_24A446]
        else:
            files = list(args.files)
        for f in files:
            if not f.is_file():
                sys.exit(f'missing trust cache: {f}')
        if not args.no_verify:
            if len(files) != len(TRUSTCACHES_24A446):
                sys.exit('expected exactly the three 24A446 trust caches (or pass --no-verify)')
            for f, (name, digest) in zip(files, TRUSTCACHES_24A446):
                got = sha256(f)
                if got != digest:
                    sys.exit(f'{f}: sha256 {got} does not match pinned {name} {digest}')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(BUNDLER), str(args.output), *map(str, files)], check=True)

    got = sha256(args.output)
    if not args.no_verify and got != BUNDLE_SHA256_24A446:
        sys.exit(f'{args.output}: sha256 {got} != expected {BUNDLE_SHA256_24A446}')
    print(f'{args.output}  sha256 {got}')


if __name__ == '__main__':
    main()
