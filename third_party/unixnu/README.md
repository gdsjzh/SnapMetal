# third_party/unixnu

Two helper scripts from [UniXNU/UniXNU](https://github.com/UniXNU/UniXNU), used only by the
**full** runtime-assets package (`scripts/build-and-package-snapmetal.py` without `--bundle-only`).
They are not stored in this repository; fetch them with:

```sh
python3 scripts/fetch-unixnu-tools.py          # download + verify
python3 scripts/fetch-unixnu-tools.py --check  # verify only
```

| File | Upstream path | SHA-256 |
| --- | --- | --- |
| `trust-append-module.py` | `scripts/trust-append-module.py` | `5de6c87ea926e2c9b6eefba8ecf643dec656e693d24aa51d7c06f7fb0e57fa4d` |
| `bundle-ipsw-trust.py` | `scripts/bundle-ipsw-trust.py` | `e45464ce5b98c4f7cb66dc3ce7f86aac2c479f2dab6bb403619519d81ee71bb5` |
| `LICENSE` | `LICENSE` | `5b1d3d911103cb0f41641ec0964c5ac1f7e229f57aa072b6ac38bae913a1307b` |

- Pinned commit: `9bfc45a7d77109f629eba466d343becd136188de` (the commit that last changed both scripts).
- License: BSD-2-Clause-Patent, Copyright (c) 2026 UniXNU contributors (see the fetched `LICENSE`).
- `trust-append-module.py` copies a trust bundle unchanged and appends one version-2 module holding the
  SnapMetal CDHashes; `bundle-ipsw-trust.py` packs Apple's unmodified IPSW trust caches into
  `apple-trust.bundle` (wrapped by `scripts/make-apple-trust-bundle.py`).
