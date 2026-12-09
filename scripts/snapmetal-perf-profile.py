#!/usr/bin/env python3
"""Houji iOS 27 Full-Scene Stutter, Hitch & Thermal/Power Correlator.

Pairs with SnapMetalPerf.ipa (on-device 120Hz full-scene UI benchmark & global monitor)
AND works standalone on ANY live iOS 27 USB session or saved syslog file!

Modes:
  1. Live USB capture + auto-report:
       python3 scripts/snapmetal-perf-profile.py --seconds 90 --save-log /tmp/perf_run.log --report /tmp/perf_report.md
  2. Offline analysis of any captured syslog:
       python3 scripts/snapmetal-perf-profile.py --analyze /path/to/live.log --report /tmp/perf_report.md
"""
from __future__ import annotations

import argparse
import collections
import datetime
import importlib.util
import os
import re
import signal
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Timestamp & Log Parsing Helpers
# ---------------------------------------------------------------------------
SYSLOG_TS_RE = re.compile(
    r"^(?:[A-Z][a-z]{2}\s+\d+\s+(\d{2}):(\d{2}):(\d{2})|(\d{4}-\d{2}-\d{2})\s+(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?)"
)
SYSLOG_PROC_RE = re.compile(r"^\S+\s+\d+\s+\d{2}:\d{2}:\d{2}\s+\S+\s+([A-Za-z0-9_.\-+]+)(?:\([^)]*\))?\[\d+\]")

# Kernel / SnapMetal structured patterns
SLOWP_LINE_RE = re.compile(r"SLOWP\s+(\S+)\s+(.*)")
SLOWP_ITEM_RE = re.compile(
    r"p\d+:(\d+)x(\d+)/([A-Z]+)/d(\d+)/([^=\s]+)=([0-9.]+)(?:ms)?"
)
SMSLOW_RE = re.compile(
    r"(?:SM-SLOW|SM-STALL)\s+(\S+)\s+(rpipe|cpipe|tpipe|boalloc|waitcb|commit|blit|submit|sync|stall|[a-z0-9_]+)\s+([0-9.]+)ms(?:\s+([^\r\n]+))?"
)
PEAK_RE = re.compile(
    r"PEAK\s+(\S+).*?\bg=([0-9.]+).*?\be=([0-9.]+)"
)
CPU_HOT_RE = re.compile(
    r"H27-CPU-HOT.*?((?:pc|PC)=0x[0-9a-fA-F]+|cpu\d+[^\r\n]*)"
)
OCC_DROP_RE = re.compile(r"cs barrier occupancy exceeded:\s*(\S+)")

# SnapMetalPerf structured patterns
HP_SCENE_RE = re.compile(r"(?:SNAPMETAL-PERF|HOUJI-PERF):\s+SCENE-DONE\s+(.*)")
HP_HITCH_RE = re.compile(r"(?:SNAPMETAL-PERF|HOUJI-PERF):\s+HITCH\s+(.*)")
HP_SYS_RE = re.compile(r"(?:SNAPMETAL-PERF|HOUJI-PERF):\s+SYS\s+(.*)")
HP_S06_RE = re.compile(r"(?:SNAPMETAL-PERF|HOUJI-PERF):\s+S06-CHURN\s+dim=(\d+x\d+)\s+ms=([0-9.]+)")
HP_COLD_RE = re.compile(r"(?:SNAPMETAL-PERF|HOUJI-PERF):\s+COLD-CPIPE\s+name=(\S+)\s+ms=([0-9.]+)\s+maxTG=(\d+)")


def parse_ts_sec(line: str) -> float | None:
    m = SYSLOG_TS_RE.match(line)
    if not m:
        return None
    if m.group(1) is not None:
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
    frac = float("0." + m.group(8)) if m.group(8) else 0.0
    return int(m.group(5)) * 3600 + int(m.group(6)) * 60 + int(m.group(7)) + frac


def parse_kv(blob: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in blob.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def strip_unit(v: str) -> float:
    m = re.match(r"[-+]?[0-9]*\.?[0-9]+", v or "")
    return float(m.group(0)) if m else 0.0


@dataclass
class TimedEvent:
    ts: float | None
    line_no: int
    kind: str
    summary: str
    ms: float = 0.0


@dataclass
class PerfReportData:
    total_lines: int = 0
    proc_log_counts: collections.Counter = field(default_factory=collections.Counter)
    scenes: list[dict[str, str]] = field(default_factory=list)
    hitches: list[tuple[float | None, int, dict[str, str]]] = field(default_factory=list)
    sys_samples: list[dict[str, str]] = field(default_factory=list)
    s06_churns: list[tuple[str, float]] = field(default_factory=list)
    cold_cpipes: list[tuple[str, float, int]] = field(default_factory=list)

    # Kernel/GPU telemetry
    slowp_events: list[tuple[float | None, int, str, str, str, int, str, float]] = field(default_factory=list)
    smslow_events: list[tuple[float | None, int, str, str, float, str]] = field(default_factory=list)
    peak_events: list[tuple[float | None, int, str, float, float]] = field(default_factory=list)
    occ_drops: collections.Counter = field(default_factory=collections.Counter)
    cpu_hot_hits: collections.Counter = field(default_factory=collections.Counter)
    jetsam_lines: int = 0
    crash_lines: int = 0
    analytics_limit_lines: int = 0
    gpu_fault_lines: list[str] = field(default_factory=list)

    # Timeline index of major GPU/driver events for hitch cross-correlation
    gpu_timeline: list[TimedEvent] = field(default_factory=list)


def feed_line(data: PerfReportData, line: str, line_no: int, live_echo: bool = False) -> None:
    data.total_lines += 1
    ts = parse_ts_sec(line)

    pm = SYSLOG_PROC_RE.match(line)
    if pm:
        data.proc_log_counts[pm.group(1)] += 1

    # 1. SnapMetalPerf app structured events
    if "(?:SNAPMETAL-PERF|HOUJI-PERF):" in line:
        if live_echo and ("SCENE-DONE" in line or "HITCH" in line or "SUITE-" in line or "GLOBAL-MON" in line):
            idx = line.find("(?:SNAPMETAL-PERF|HOUJI-PERF):")
            print(f"  [APP] {line[idx:].strip()}", flush=True)
        m = HP_SCENE_RE.search(line)
        if m:
            data.scenes.append(parse_kv(m.group(1)))
            return
        m = HP_HITCH_RE.search(line)
        if m:
            data.hitches.append((ts, line_no, parse_kv(m.group(1))))
            return
        m = HP_SYS_RE.search(line)
        if m:
            data.sys_samples.append(parse_kv(m.group(1)))
            return
        m = HP_S06_RE.search(line)
        if m:
            data.s06_churns.append((m.group(1), float(m.group(2))))
            return
        m = HP_COLD_RE.search(line)
        if m:
            data.cold_cpipes.append((m.group(1), float(m.group(2)), int(m.group(3))))
            return

    # 2. SnapMetal SLOWP / SM-SLOW / SM-STALL / PEAK / occupancy drops
    sm_line = SLOWP_LINE_RE.search(line)
    if sm_line:
        proc, rest = sm_line.group(1), sm_line.group(2)
        for m in SLOWP_ITEM_RE.finditer(rest):
            w, h, path, draws, sh, ms = (
                m.group(1), m.group(2), m.group(3), int(m.group(4)), m.group(5), float(m.group(6))
            )
            dim = f"{w}x{h}"
            data.slowp_events.append((ts, line_no, proc, dim, path, draws, sh, ms))
            data.gpu_timeline.append(TimedEvent(ts, line_no, f"SLOWP/{path}", f"{proc} {dim}/{path}/d{draws}/{sh}={ms:.1f}ms", ms))
            if live_echo and ms >= 10.0:
                print(f"  [GPU] SLOWP {proc} {dim}/{path}/d{draws}/{sh}={ms:.1f}ms", flush=True)

    for m in SMSLOW_RE.finditer(line):
        proc, kind, ms, detail = m.group(1), m.group(2), float(m.group(3)), (m.group(4) or "").strip()[:48]
        data.smslow_events.append((ts, line_no, proc, kind, ms, detail))
        data.gpu_timeline.append(TimedEvent(ts, line_no, f"SM-SLOW:{kind}", f"{proc} {kind} {ms:.1f}ms {detail}", ms))
        if live_echo and ms >= 15.0:
            print(f"  [DRV] SM-SLOW {proc} {kind} {ms:.1f}ms {detail}", flush=True)

    for m in PEAK_RE.finditer(line):
        proc, gms, ems = m.group(1), float(m.group(2)), float(m.group(3))
        data.peak_events.append((ts, line_no, proc, gms, ems))
        if gms >= 16.0 or ems >= 16.0:
            data.gpu_timeline.append(TimedEvent(ts, line_no, "PEAK", f"{proc} g={gms:.1f}ms e={ems:.1f}ms", max(gms, ems)))

    m = OCC_DROP_RE.search(line)
    if m:
        data.occ_drops[m.group(1)] += 1
        data.gpu_timeline.append(TimedEvent(ts, line_no, "OCC-DROP", f"cs barrier dropped: {m.group(1)}", 0.0))

    if "H27-CPU-HOT" in line:
        m = CPU_HOT_RE.search(line)
        data.cpu_hot_hits[m.group(1)[:64] if m else "H27-CPU-HOT"] += 1

    if "memorystatus:" in line or "jetsam" in line.lower():
        data.jetsam_lines += 1
    if "ReportCrash" in line or "EXC_RESOURCE" in line or "Saved crash" in line:
        data.crash_lines += 1
    if "Log limit exceeded" in line:
        data.analytics_limit_lines += 1
    if ("GPU FAULT" in line or "GMU FAULT" in line or "GPU HANG" in line or "CP_PROTECT" in line) and len(data.gpu_fault_lines) < 20:
        data.gpu_fault_lines.append(line.strip()[:180])


# ---------------------------------------------------------------------------
# Report Generator (Console + Markdown)
# ---------------------------------------------------------------------------
def build_markdown_report(data: PerfReportData, source_label: str) -> str:
    out: list[str] = []
    out.append(f"# Houji iOS 27 全场景性能与发热归因报告")
    out.append(f"- **数据源**: `{source_label}` | 总日志行数: **{data.total_lines:,}** | 生成时间: `{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`")
    out.append("")

    # Section 1: SnapMetalPerf 10-Scene Summary
    if data.scenes:
        out.append("## 1. SnapMetalPerf 全场景 120Hz 体检成绩单")
        out.append("| 场景 | 评级 | FPS | P50 | P99 | Max | Hitch(ms/s) | >16ms / >33ms | 卡顿归因(AppCPU/GPU/合成) | 功耗 / 温度 | 最耗电进程 | 备注 |")
        out.append("|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|")
        for s in data.scenes:
            out.append(
                f"| `{s.get('id','?')}` | **{s.get('grade','?')}** | {s.get('fps','-')} | {s.get('p50','-')} | "
                f"{s.get('p99','-')} | {s.get('max','-')} | {s.get('hitch_ms_s','-')} | "
                f"{s.get('h16','0')} / {s.get('h33','0')} | "
                f"{s.get('app_cpu','0')} / {s.get('gpu_wait','0')} / {s.get('comp','0')} | "
                f"{s.get('avg_W','-')}W / {s.get('temp','-')} | `{s.get('top','-')}` | {s.get('notes','')} |"
            )
        out.append("")

    # Section 2: Hitch Cross-Correlation (App >12.5ms Hitch <-> Concurrent Kernel GPU/Driver Event!)
    if data.hitches:
        out.append("## 2. 卡顿逐毫秒交叉归因 (App HITCH <-> 内核 SLOWP / SM-SLOW / PEAK)")
        cause_cnt = collections.Counter()
        correlated_rows = []
        for ts, lno, kv in data.hitches:
            cause = kv.get("cause", "?")
            cause_cnt[cause] += 1
            matches = []
            for ev in data.gpu_timeline:
                near = False
                if ts is not None and ev.ts is not None and abs(ev.ts - ts) <= 1.2:
                    near = True
                elif abs(ev.line_no - lno) <= 25:
                    near = True
                if near:
                    matches.append(f"{ev.kind}({ev.summary})")
            correlated_rows.append((strip_unit(kv.get("dt", "0")), kv, matches[:2]))
        out.append(f"- 总捕获卡顿帧 (>12.5ms): **{len(data.hitches)}** — 归因分布: " +
                   ", ".join(f"**{k}={v}**" for k, v in cause_cnt.most_common()))
        correlated_rows.sort(key=lambda x: x[0], reverse=True)
        out.append("")
        out.append("| 严重度 dt | 场景 | 主线程 rl | GPU等待 | App判定 | 功耗/温度 | 同步捕获到的内核/GPU事件 |")
        out.append("|---:|---|---:|---:|---|---|---|")
        for dt, kv, matches in correlated_rows[:25]:
            ev_str = "; ".join(matches) if matches else "*(无同秒内核SLOWP — 重点检查 VSync/主线程/调度)*"
            out.append(
                f"| **{dt:.1f}ms** | `{kv.get('scene','?')}` | {kv.get('rl','-')} | {kv.get('gpu','-')} | "
                f"`{kv.get('cause','?')}` | {kv.get('W','-')} / {kv.get('T','-')} | {ev_str} |"
            )
        out.append("")

    # Section 3: GPU SLOWP & Sysmem Fallback Traps
    out.append("## 3. GPU 慢渲染通道 (SLOWP) & Sysmem 回退陷阱")
    if data.slowp_events:
        by_key: dict[tuple[str, str, str, str], list[float]] = collections.defaultdict(list)
        sysmem_cnt = 0
        for _, _, proc, dim, path, draws, sh, ms in data.slowp_events:
            by_key[(proc, dim, path, sh)].append(ms)
            if path.startswith("S"):
                sysmem_cnt += 1
        out.append(f"- 捕获 `SLOWP` 总数: **{len(data.slowp_events)}** (其中 **Sysmem 回退 `/S`·`/SF` = {sysmem_cnt} 次**, 这是最常见全屏模糊/离屏卡顿元凶!)")
        ranked = sorted(by_key.items(), key=lambda kv: (max(kv[1]), len(kv[1])), reverse=True)
        out.append("| 进程 | 分辨率 | 路径 | Shader | 次数 | 均值 ms | 峰值 ms |")
        out.append("|---|---|---|---|---:|---:|---:|")
        for (proc, dim, path, sh), vals in ranked[:15]:
            tag = f"⚠️ **Sysmem({path})**" if path.startswith("S") else path
            out.append(f"| `{proc}` | `{dim}` | {tag} | `{sh}` | {len(vals)} | {statistics.mean(vals):.1f} | **{max(vals):.1f}** |")
    else:
        out.append("- 未捕获到 `SLOWP` 慢渲染通道。")
    out.append("")

    # Section 4: Driver CPU Stalls (SM-SLOW: rpipe / cpipe / boalloc / waitcb)
    out.append("## 4. SnapMetal 驱动/编译/内存分配卡顿 (SM-SLOW)")
    if data.smslow_events:
        by_kind: dict[str, list[tuple[float, str, str]]] = collections.defaultdict(list)
        for _, _, proc, kind, ms, detail in data.smslow_events:
            by_kind[kind].append((ms, proc, detail))
        out.append("| 类型 | 次数 | 均值 ms | P95 ms | 峰值 ms | 最慢触发源 |")
        out.append("|---|---:|---:|---:|---:|---|")
        for kind, items in sorted(by_kind.items(), key=lambda kv: max(x[0] for x in kv[1]), reverse=True):
            vals = sorted(x[0] for x in items)
            worst = max(items, key=lambda x: x[0])
            p95 = vals[min(len(vals) - 1, int(0.95 * (len(vals) - 1)))]
            out.append(f"| `{kind}` | {len(vals)} | {statistics.mean(vals):.1f} | {p95:.1f} | **{worst[0]:.1f}** | `{worst[1]} {worst[2]}` |")
    else:
        out.append("- 未捕获到 `SM-SLOW` 驱动卡顿事件。")
    if data.occ_drops:
        out.append("")
        out.append("### ⚠️ Compute Barrier 占用率丢弃 (`cs barrier occupancy exceeded`)")
        for k, cnt in data.occ_drops.most_common():
            out.append(f"- `{k}`: **{cnt} 次** (会导致毛玻璃/backdrop 黑块!)")
    else:
        out.append("- `cs barrier occupancy exceeded` 丢弃次数: **0** (1024线程屏障占用率健康!)")
    out.append("")

    # Section 5: Frame PEAK (GPU vs Encode)
    if data.peak_events:
        out.append("## 5. 帧提交峰值 (PEAK: GPU执行 `g` vs CPU编码 `e`)")
        by_proc: dict[str, tuple[list[float], list[float]]] = collections.defaultdict(lambda: ([], []))
        for _, _, proc, gms, ems in data.peak_events:
            by_proc[proc][0].append(gms)
            by_proc[proc][1].append(ems)
        out.append("| 进程 | 采样数 | GPU均值/峰值 (ms) | 编码均值/峰值 (ms) |")
        out.append("|---|---:|---:|---:|")
        for proc, (gs, es) in sorted(by_proc.items(), key=lambda kv: max(max(kv[1][0]), max(kv[1][1])), reverse=True)[:10]:
            out.append(f"| `{proc}` | {len(gs)} | {statistics.mean(gs):.1f} / **{max(gs):.1f}** | {statistics.mean(es):.1f} / **{max(es):.1f}** |")
        out.append("")

    # Section 6: Thermal, Power & Heat Offenders
    out.append("## 6. 发热、功耗与后台 CPU 元凶分析")
    if data.sys_samples:
        ws = [strip_unit(s.get("W", "0")) for s in data.sys_samples if "W" in s]
        ts_c = [strip_unit(s.get("T", "0")) for s in data.sys_samples if "T" in s and strip_unit(s.get("T", "0")) > 5.0]
        cpus = [strip_unit(s.get("cpu", "0")) for s in data.sys_samples if "cpu" in s]
        out.append(
            f"- 实时硬件采样 **{len(data.sys_samples)} 秒**: "
            f"功耗 均值 **{statistics.mean(ws):.2f}W** / 峰值 **{max(ws):.2f}W** | "
            + (f"电池温度 **{ts_c[0]:.1f}°C -> 峰值 {max(ts_c):.1f}°C** | " if ts_c else "")
            + f"8核总CPU 均值 **{statistics.mean(cpus):.0f}%** / 峰值 **{max(cpus):.0f}%**"
        )
        # Aggregate per-process CPU from SYS top=...
        proc_cpu: dict[str, list[float]] = collections.defaultdict(list)
        for s in data.sys_samples:
            top_str = s.get("top", "")
            for item in top_str.split(","):
                m = re.match(r"([^:]+):([0-9.]+)%", item)
                if m:
                    proc_cpu[m.group(1)].append(float(m.group(2)))
        if proc_cpu:
            out.append("")
            out.append("### Top 发热/耗电进程 (来自 SnapMetalPerf 1Hz 真实进程 CPU% 采样)")
            out.append("| 进程 | 上榜秒数 | 均值 CPU% | 峰值 CPU% |")
            out.append("|---|---:|---:|---:|")
            for pname, vals in sorted(proc_cpu.items(), key=lambda kv: sum(kv[1]), reverse=True)[:12]:
                out.append(f"| `{pname}` | {len(vals)} | {statistics.mean(vals):.1f}% | **{max(vals):.1f}%** |")
    else:
        out.append("- *(离线日志不含 SnapMetalPerf 1Hz SYS 功耗采样；在真机运行 SnapMetalPerf 或全局监控模式后将展示真实 W/°C/8核/Top-12 进程表)*")

    out.append("")
    out.append("### 系统后台异常 & 日志/崩溃风暴检测")
    out.append(f"- `osanalyticshelper` / `Log limit exceeded` 爆发次数: **{data.analytics_limit_lines}**")
    out.append(f"- `ReportCrash` / `EXC_RESOURCE` 崩溃告警行数: **{data.crash_lines}**")
    out.append(f"- `memorystatus` / Jetsam 杀进程行数: **{data.jetsam_lines}**")
    if data.cpu_hot_hits:
        out.append("- 内核 `H27-CPU-HOT` 热点 Top 5: " + ", ".join(f"`{k}`(x{v})" for k, v in data.cpu_hot_hits.most_common(5)))
    if data.proc_log_counts:
        top_spam = ", ".join(f"`{p}`({c:,}行)" for p, c in data.proc_log_counts.most_common(8))
        out.append(f"- Syslog 刷屏大户 Top 8 (高频写日志本身消耗大量CPU): {top_spam}")
    if data.gpu_fault_lines:
        out.append(f"- ⚠️ GPU/GMU Fault 行数: **{len(data.gpu_fault_lines)}** (首条: `{data.gpu_fault_lines[0]}`)")
    else:
        out.append("- GPU / GMU / CP_PROTECT 硬件异常: **0**")
    out.append("")

    # Section 7: Ranked Automated Actionable Conclusions
    out.append("## 7. 自动诊断结论与优先修复清单")
    recs: list[str] = []
    if data.occ_drops:
        recs.append("🔴 **[渲染/黑块]** 存在 `cs barrier occupancy exceeded` 丢弃 — 升级到本次 V35.13 `boot.img` 即可清零。")
    sysmem_slowp = [e for e in data.slowp_events if e[4].startswith("S") and e[7] >= 8.0]
    if sysmem_slowp:
        dims = collections.Counter(f"{e[2]} {e[3]}/{e[4]}/{e[6]}" for e in sysmem_slowp).most_common(3)
        recs.append(f"🟠 **[全屏卡顿]** 捕获 **{len(sysmem_slowp)}** 次 >=8ms Sysmem(`/S`·`/SF`)回退慢渲染 (Top: {', '.join(f'{k} x{v}' for k,v in dims)}) — 需排查为何这些奇数尺寸/离屏 Pass 回退到 Sysmem 而非 GMEM/VSC。")
    bo_slow = [e for e in data.smslow_events if e[3] == "boalloc" and e[4] >= 15.0]
    if bo_slow:
        recs.append(f"🟠 **[切页/弹窗卡顿]** `boalloc` 出现 **{len(bo_slow)}** 次 >15ms 峰值 (最高 **{max(e[4] for e in bo_slow):.1f}ms**) — 需加大/预热 GPU BO Pool 复用桶并检查大块 SMMU map。")
    pipe_slow = [e for e in data.smslow_events if e[3] in ("rpipe", "cpipe") and e[4] >= 15.0]
    if pipe_slow:
        recs.append(f"🟠 **[首次触发卡顿]** 冷管线编译 `rpipe`/`cpipe` 出现 **{len(pipe_slow)}** 次 >15ms (最高 **{max(e[4] for e in pipe_slow):.1f}ms**) — 确认 V35.13 DCACHE 命中率及预热常用 QuartzCore 变体。")
    if data.proc_log_counts:
        top_p, top_n = data.proc_log_counts.most_common(1)[0]
        if top_n >= 50000:
            recs.append(f"🔥 **[Syslog刷屏发热]** 进程 `{top_p}` 疯狂刷屏 **{top_n:,} 行**日志 (占全部日志 {100.0*top_n/max(1,data.total_lines):.1f}%)，仅写日志/IPC就会持续烧 CPU 发热，优先排查该进程死循环报错！")
    if data.analytics_limit_lines >= 5 or data.crash_lines >= 20:
        recs.append(f"🔥 **[严重发热元凶]** 后台 `osanalyticshelper`/`ReportCrash` 崩溃分析风暴 (limit={data.analytics_limit_lines}, crash={data.crash_lines}) 持续拉高 CPU 与功耗，需查明反复崩溃的后台守护进程并止血。")
    if data.jetsam_lines >= 20:
        recs.append(f"🟡 **[内存抖动/卡顿]** 出现 **{data.jetsam_lines}** 条 Jetsam 内存压缩/杀进程事件，触发同步换页与重载卡顿。")
    if not recs:
        recs.append("🟢 未检测到明显 GPU/驱动异常；若仍有体感掉帧，请检查上方 App 主线程 `rl` 与合成器 VSync 曲线。")
    for r in recs:
        out.append(f"- {r}")

    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Live USB Syslog Capture (via libimobiledevice idevicesyslog)
# ---------------------------------------------------------------------------
def run_live_capture(seconds: int, udid: str | None, save_log: Path | None, quiet: bool) -> PerfReportData:
    import select
    import subprocess
    cmd = ["idevicesyslog"]
    if udid:
        cmd += ["-u", udid]
    print(f"[SnapMetalPerf] Starting live USB syslog capture via idevicesyslog for {seconds}s (Ctrl-C to stop early)...", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    stop_flag = False
    def _sigint(signum, frame):
        nonlocal stop_flag
        stop_flag = True
    prev_handler = signal.signal(signal.SIGINT, _sigint)

    data = PerfReportData()
    t_end = time.monotonic() + max(1, seconds)
    log_fp = save_log.open("wb") if save_log else None
    line_no = 0
    try:
        assert proc.stdout is not None
        while not stop_flag and time.monotonic() < t_end:
            rdy, _, _ = select.select([proc.stdout], [], [], 0.5)
            if not rdy:
                if proc.poll() is not None:
                    break
                continue
            raw_line = proc.stdout.readline()
            if not raw_line:
                break
            if log_fp:
                log_fp.write(raw_line)
            clean = raw_line.replace(b"\x00", b"").rstrip(b"\r\n")
            if not clean:
                continue
            line_no += 1
            feed_line(data, clean.decode("utf-8", errors="replace"), line_no, live_echo=not quiet)
    finally:
        signal.signal(signal.SIGINT, prev_handler)
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
        if log_fp:
            log_fp.close()
    return data


def run_offline_analyze(log_path: Path) -> PerfReportData:
    data = PerfReportData()
    with log_path.open("rb") as fp:
        for line_no, raw_line in enumerate(fp, start=1):
            text = raw_line.replace(b"\x00", b"").decode("utf-8", errors="replace").rstrip("\r\n")
            if text:
                feed_line(data, text, line_no, live_echo=False)
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--analyze", type=Path, help="Analyze an existing syslog capture file offline")
    ap.add_argument("--seconds", type=int, default=90, help="Live USB capture duration in seconds (default: 90)")
    ap.add_argument("--udid", type=str, default=None, help="Target USB UDID")
    ap.add_argument("--save-log", type=Path, default=None, help="Save raw live syslog stream to file")
    ap.add_argument("--report", type=Path, default=None, help="Write Markdown diagnosis report to file")
    ap.add_argument("--quiet", action="store_true", help="Suppress real-time per-event stdout echo during capture")
    args = ap.parse_args()

    if args.analyze:
        if not args.analyze.is_file():
            print(f"error: log file not found: {args.analyze}", file=sys.stderr)
            return 2
        data = run_offline_analyze(args.analyze)
        src_label = str(args.analyze)
    else:
        data = run_live_capture(args.seconds, args.udid, args.save_log, args.quiet)
        src_label = f"USB live ({args.seconds}s)" + (f" -> {args.save_log}" if args.save_log else "")

    md = build_markdown_report(data, src_label)
    print("\n" + md)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(md, encoding="utf-8")
        print(f"[SnapMetalPerf] 报告已保存至: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
