#!/usr/bin/env python3
"""Parse SnapMetal V17 multi-page forensic probe telemetry from houji kernel.raw."""

import argparse
import collections
import re
import sys
from pathlib import Path

ROW_RE = re.compile(r"H27-METAL-ROW:\s+\[(\d{2})\]\s*(.*)")
HB_RE = re.compile(r"SM-HB\s+seq=(\d+)\s+pid=(\d+)(?:\s+pg=(\d+)/(\d+)\s+cap=(\d+))?")
SIL_RE = re.compile(r"\[([.:\-=+*#@?]{8}/[.:\-=+*#@?]{8}/[.:\-=+*#@?]{8}/[.:\-=+*#@?]{8})\]")


def parse_snapshots(raw_bytes: bytes):
    text = raw_bytes.decode("latin1", errors="ignore")
    snapshots = []
    cur = {}
    prev_idx = -1
    for line in text.splitlines():
        m = ROW_RE.search(line)
        if not m:
            continue
        idx = int(m.group(1))
        val = m.group(2).rstrip()
        if cur and idx <= prev_idx:
            snapshots.append(cur)
            cur = {}
        cur[idx] = val
        prev_idx = idx
    if cur:
        snapshots.append(cur)
    return snapshots


def format_silhouette(s: str) -> str:
    rows = s.split("/")
    return "\n".join(f"      |{r}|" for r in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("kernel_raw", type=Path, help="Path to kernel.raw from collect-usb-log.py")
    ap.add_argument("--all-snapshots", action="store_true", help="Print every raw snapshot window")
    ap.add_argument("--visual", action="store_true", default=True, help="Expand 8x4 silhouettes")
    args = ap.parse_args()

    raw = args.kernel_raw.read_bytes()
    snaps = parse_snapshots(raw)
    print(f"=== SnapMetal Forensic Probe Report: {args.kernel_raw} ({len(raw):,} bytes, {len(snaps)} snapshots) ===")
    if not snaps:
        print("No H27-METAL-ROW entries found.")
        return 1

    latest_stat = snaps[-1].get(0, "")
    latest_errc = snaps[-1].get(1, "")
    latest_last = snaps[-1].get(2, "")
    latest_err2 = snaps[-1].get(46, "")
    print(f"LATEST STAT : {latest_stat}")
    print(f"LATEST ERRC : {latest_errc}")
    print(f"LATEST ERR2 : {latest_err2}")
    print(f"LATEST LAST : {latest_last}")

    # Collect pages across all snapshots (keeping latest unique set per page + all distinct frames).
    by_page = collections.defaultdict(list)
    seen_pipes = collections.OrderedDict()
    seen_frames = collections.OrderedDict()
    seen_pixels = collections.OrderedDict()
    seen_geoms = collections.OrderedDict()
    latest_p4 = []
    latest_p5 = []
    anomalies = []

    for si, snap in enumerate(snaps):
        hb = snap.get(47, "")
        hm = HB_RE.search(hb)
        pg = int(hm.group(3)) if (hm and hm.group(3) is not None) else -1
        cap = int(hm.group(5)) if (hm and hm.group(5) is not None) else -1
        body = [snap[r] for r in range(4, 46) if r in snap and snap[r].strip()]
        if pg >= 0:
            by_page[pg].append((si, cap, body))

        if pg == 0:
            for row in body:
                if (row.startswith("P0 P") and not row.startswith("P0 PIPES")) or row.startswith("P0 CS"):
                    pid_tok = row.split()[1]
                    seen_pipes[pid_tok] = row
        elif pg == 1 and body:
            seen_frames[body[0]] = body
        elif pg == 2 and body:
            seen_pixels[body[0]] = body
            for row in body:
                nm = re.search(r"nz(\d+)/(\d+)", row)
                if nm:
                    top_nz, bot_nz = int(nm.group(1)), int(nm.group(2))
                    if (top_nz >= 6 and bot_nz == 0) or (bot_nz >= 6 and top_nz == 0):
                        anomalies.append(f"[HALF-CUT PIXELS] {row}")
        elif pg == 3 and body:
            seen_geoms[body[0]] = body
            for row in body:
                if " RST " in row:
                    anomalies.append(f"[PRIMITIVE-RESTART] {row}")
        elif pg == 4 and body:
            latest_p4 = body
        elif pg == 5 and body:
            latest_p5 = body

    print("\n--- PAGE COVERAGE ---")
    for p in range(6):
        print(f"  Page {p}: {len(by_page[p])} snapshot(s)")

    if anomalies:
        print(f"\n=== AUTO-DETECTED ANOMALIES ({len(anomalies)}) ===")
        for a in dict.fromkeys(anomalies):
            print(" ", a)

    print(f"\n=== PAGE 0: UNIQUE PIPELINES ({len(seen_pipes)}) ===")
    for row in seen_pipes.values():
        print(" ", row)

    print(f"\n=== PAGE 4: METAL API / FORMAT / BLEND / IOSURFACE AUDIT ===")
    for row in latest_p4:
        print(" ", row)

    print(f"\n=== PAGE 1: CAPTURED FRAME TIMELINES ({len(seen_frames)} unique frames) ===")
    for hdr, rows in seen_frames.items():
        print(f"\n  [{hdr}]")
        for row in rows[1:]:
            print("   ", row)

    print(f"\n=== PAGE 2: PIXEL GRIDS & 8x4 SILHOUETTES ({len(seen_pixels)} unique frames) ===")
    for hdr, rows in seen_pixels.items():
        print(f"\n  [{hdr}]")
        for row in rows[1:]:
            print("   ", row)
            if args.visual:
                sm = SIL_RE.search(row)
                if sm:
                    print(format_silhouette(sm.group(1)))

    print(f"\n=== PAGE 3: GEOMETRY / INDEX / VERTEX / UBO DUMPS ({len(seen_geoms)} unique frames) ===")
    for hdr, rows in seen_geoms.items():
        print(f"\n  [{hdr}]")
        for row in rows[1:]:
            print("   ", row)

    print(f"\n=== PAGE 5: ERRORS & RECENT COMMITS ===")
    for row in latest_p5:
        print(" ", row)

    if args.all_snapshots:
        print("\n=== ALL RAW SNAPSHOTS ===")
        for si, snap in enumerate(snaps):
            print(f"\n--- Snapshot #{si} ({snap.get(47, '')}) ---")
            for r in sorted(snap):
                print(f"  [{r:02d}] {snap[r]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
