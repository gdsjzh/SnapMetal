#!/usr/bin/env python3
"""Rebuild the AIR bitcode of shaders SnapMetal could not compile from `H27-SM-AIR` log lines.

SnapMetal writes the input bitcode of every function that fails to compile to the unified log,
base64 in pieces (SnapDevice::dump_failed_air). Collect the log on the host, e.g.

    log show --last 30m --predicate 'eventMessage CONTAINS "H27-SM-AIR"' > air.txt
    log show some.logarchive --predicate 'eventMessage CONTAINS "H27-SM-AIR"' > air.txt

and run

    scripts/snapmetal-air-from-log.py air.txt -o out_dir [--metallib]

For every dumped function this writes `<fn>.<hash>.air` (the LLVM bitcode exactly as the driver
got it: assign it to SnapFunction::bitcode, or pass it to compiler::BitcodeAirReader::
load_from_memory with target_function = fn and the function constants below) and
`<fn>.<hash>.txt` (process, stage, function constants as `<index>|@<name>:<value bytes in hex>`,
the compile error). With --metallib it also runs `xcrun metallib` to wrap the
bitcode into `<fn>.<hash>.metallib` (needs Xcode; failure is reported, not fatal).

Linked functions (`H27-SM-AIRLINK`) go to `links.json`; their bitcode is dumped like any other
function, so `<entry>.<h>.air` sits next to it. Any other text in the input is ignored, so a whole `log show` dump works. Exit status is 0 only if
every function seen was rebuilt completely and its hash matched.
"""
import argparse
import base64
import os
import re
import subprocess
import sys

LINE = re.compile(r"H27-SM-AIR: fn=(\S+) h=([0-9a-f]{16}) n=(\d+) i=(hdr|end|\d+)(?: (.*))?$")
# H27-SM-AIRLINK (SnapDevice::dump_linked_air): what a failed function was linked with.
LINK = re.compile(r"H27-SM-AIRLINK: parent=(\S+) ph=([0-9a-f]{16}) ref=(\S+) entry=(\S+) h=([0-9a-f]{16}) "
                  r"stitched=([01])(?: roots=(\S+) part=(\d+)/(\d+) nodes=(\S*))?")


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.+-]", "_", name)[:96] or "fn"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", default="-", help="text from `log show` (default: stdin)")
    ap.add_argument("-o", "--out", default="air-out", help="output directory (default: air-out)")
    ap.add_argument("--metallib", action="store_true", help="also wrap each .air into a .metallib")
    ap.add_argument("--sdk", default="iphoneos", help="SDK for xcrun metallib (default: iphoneos)")
    args = ap.parse_args()

    src = sys.stdin if args.log == "-" else open(args.log, "r", errors="replace")
    # hash -> record. The same bitcode is written once; later headers (another function name or
    # other function constants over the same bitcode) say skip=dup and only add a header.
    recs = {}
    links = {}  # (parent hash, ref, entry) -> link record; graphs come in parts
    for raw in src:
        lm = LINK.search(raw.rstrip("\r\n"))
        if lm:
            parent, ph, ref, entry, h, st, roots, part, parts, nodes = lm.groups()
            k = (ph, ref, entry)
            r = links.setdefault(k, {"parent": parent, "parent_h": ph, "ref": ref, "entry": entry, "h": h,
                                     "stitched": st == "1", "roots": roots or "", "parts": {}, "nparts": 0})
            if part is not None:
                r["parts"][int(part)] = nodes or ""
                r["nparts"] = int(parts)
            continue
        m = LINE.search(raw.rstrip("\r\n"))
        if not m:
            continue
        fn, h, n, idx, rest = m.group(1), m.group(2), int(m.group(3)), m.group(4), m.group(5) or ""
        r = recs.setdefault(h, {"fn": fn, "n": 0, "chunks": {}, "headers": [], "end": False})
        if idx == "hdr":
            r["headers"].append(f"fn={fn} {rest}")
            if n:
                r["n"], r["fn"] = n, fn
        elif idx == "end":
            r["end"] = True
        else:
            pm = re.match(r"b64=([A-Za-z0-9+/=]*)", rest)
            if not pm:
                continue
            r["n"] = max(r["n"], n)
            # A line can show up twice (two log sources merged); keep the first complete copy.
            r["chunks"].setdefault(int(idx), pm.group(1))
    if src is not sys.stdin:
        src.close()

    if not recs:
        print("no H27-SM-AIR lines found", file=sys.stderr)
        return 1
    os.makedirs(args.out, exist_ok=True)
    if links:
        # links.json: per linked function, its reference name, the .air file holding its bitcode
        # (by content hash), and for a stitched function its graph: nodes "index:func|inN:args:deps".
        out = []
        for r in links.values():
            if r["nparts"] and len(r["parts"]) != r["nparts"]:
                print(f"BAD   link {r['ref']} of {r['parent']}: graph {len(r['parts'])}/{r['nparts']} parts")
            r["nodes"] = "".join(r["parts"][i] for i in sorted(r["parts"]))
            del r["parts"]
            out.append(r)
        import json
        with open(os.path.join(args.out, "links.json"), "w") as f:
            json.dump(out, f, indent=1)
        with open(os.path.join(args.out, "links.tsv"), "w") as f:
            for r in out:
                f.write("\t".join([r["parent_h"], r["ref"], r["entry"], r["h"], "1" if r["stitched"] else "0",
                                   r["roots"] or "-", r["nodes"] or "-"]) + "\n")
        print(f"links: {len(out)} -> {os.path.join(args.out, 'links.json')}")
    bad = 0
    for h, r in sorted(recs.items(), key=lambda kv: kv[1]["fn"]):
        base = os.path.join(args.out, f"{safe_name(r['fn'])}.{h}")
        with open(base + ".txt", "w") as f:
            f.write("\n".join(r["headers"]) + "\n")
        if r["n"] == 0:
            why = "no payload"
            for hd in r["headers"]:
                sm = re.search(r"skip=(\S+)", hd)
                if sm:
                    why = "skip=" + sm.group(1)
            print(f"SKIP  {r['fn']} h={h}: {why} (header only -> {base}.txt)")
            bad += 1
            continue
        missing = [i for i in range(r["n"]) if i not in r["chunks"]]
        if missing:
            print(f"BAD   {r['fn']} h={h}: {len(missing)}/{r['n']} pieces missing "
                  f"(first {missing[:8]}), end={'yes' if r['end'] else 'no'}")
            bad += 1
            continue
        try:
            data = b"".join(base64.b64decode(r["chunks"][i], validate=True) for i in range(r["n"]))
        except Exception as e:  # noqa: BLE001 - report and go on with the other functions
            print(f"BAD   {r['fn']} h={h}: base64: {e}")
            bad += 1
            continue
        got = f"{fnv1a64(data):016x}"
        if got != h:
            print(f"BAD   {r['fn']} h={h}: content hash is {got} ({len(data)} bytes)")
            bad += 1
            continue
        with open(base + ".air", "wb") as f:
            f.write(data)
        note = ""
        if args.metallib:
            cp = subprocess.run(["xcrun", "-sdk", args.sdk, "metallib", base + ".air", "-o", base + ".metallib"],
                                capture_output=True, text=True)
            note = " + .metallib" if cp.returncode == 0 else f" (metallib failed: {cp.stderr.strip()[:120]})"
        print(f"OK    {r['fn']} h={h}: {len(data)} bytes, {r['n']} pieces -> {base}.air{note}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
