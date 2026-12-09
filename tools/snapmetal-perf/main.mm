// SnapMetalPerf — Full-Scene 120Hz iOS 27 UI Stutter/Hitch & Thermal/Power Diagnostic App
// Built for Xiaomi 14 (houji, SM8650, Adreno 750, 1200x2670 @ 120.66Hz, Native iOS 27).
//
// Captures & attributes EVERY real-world source of mysterious UI stutters and heat:
//   S01: 120Hz Rich Feed High-Speed Inertial Scroll (UITableView + badges/shadows/SF Symbols)
//   S02: Multi-Layer Live Blur & Liquid Glass Overlap Slide (6x UIVisualEffectView + CABackdrop + UIGlassEffect)
//   S03: Control Center / Notification Center Dynamic Variable-Blur Pull (animated radius 0..28 + spring)
//   S04: Offscreen Rendering, Dynamic Shadow (no shadowPath), Masks & 32-Card 3D Transform Storm (VSC binning)
//   S05: CJK + Emoji + SF Symbols Cold Glyph Rasterization & Dynamic Typography Storm (CoreText / font atlas)
//   S06: Full-Screen 1200x2670 & Odd 1202x2672 IOSurface / Metal Texture / CGImage Decode Churn (boalloc/Sysmem)
//   S07: UIKit Navigation Push/Pop & Interactive Sheet Transition Stress (AutoLayout + backdrop snapshot)
//   S08: Metal Cold Pipeline Compile (rpipe/cpipe) + 1024-Thread Compute Barrier + CAMetalLayer Backpressure
//   S09: Interactive Touch-to-Photon & HID Input Cadence / Scroll-Fling Jitter Bench
//   S10: Sustained Mixed UI+Glass+Metal Thermal, Power (Watts/C) & 8-Core P/E DVFS Throttle Ramp
//   Mode B: System-Wide Background Telemetry Monitor (logs 1Hz Battery/Watts/Temp/8-core CPU/Top-12 Procs/VM
//           via os_log("SNAPMETAL-PERF: ...") while user swipes SpringBoard / CC / NC / Today / Settings!)

#import <UIKit/UIKit.h>
#import <QuartzCore/QuartzCore.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurfaceRef.h>
#import <os/log.h>
#import <mach/mach.h>
#import <mach/mach_time.h>
#import <mach/processor_info.h>
#import <sys/sysctl.h>
#import <dlfcn.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

// ============================================================================
// 1. Exact XNU Darwin arm64 ABI for proc_listpids / proc_pidinfo (no libproc.h in iOS SDK)
// ============================================================================
namespace {

constexpr int kSnapPerfMaxComLen = 16;
constexpr uint32_t kSnapPerfProcAllPids = 1u;
constexpr int kSnapPerfProcPidTaskAllInfo = 2;

struct SnapPerfProcBsdInfo {
    uint32_t pbi_flags;
    uint32_t pbi_status;
    uint32_t pbi_xstatus;
    uint32_t pbi_pid;
    uint32_t pbi_ppid;
    uid_t pbi_uid;
    gid_t pbi_gid;
    uid_t pbi_ruid;
    gid_t pbi_rgid;
    uid_t pbi_svuid;
    gid_t pbi_svgid;
    uint32_t rfu_1;
    char pbi_comm[kSnapPerfMaxComLen];
    char pbi_name[2 * kSnapPerfMaxComLen];
    uint32_t pbi_nfiles;
    uint32_t pbi_pgid;
    uint32_t pbi_pjobc;
    uint32_t e_tdev;
    uint32_t e_tpgid;
    int32_t pbi_nice;
    uint64_t pbi_start_tvsec;
    uint64_t pbi_start_tvusec;
};

struct SnapPerfProcTaskInfo {
    uint64_t pti_virtual_size;
    uint64_t pti_resident_size;
    uint64_t pti_total_user;
    uint64_t pti_total_system;
    uint64_t pti_threads_user;
    uint64_t pti_threads_system;
    int32_t pti_policy;
    int32_t pti_faults;
    int32_t pti_pageins;
    int32_t pti_cow_faults;
    int32_t pti_messages_sent;
    int32_t pti_messages_received;
    int32_t pti_syscalls_mach;
    int32_t pti_syscalls_unix;
    int32_t pti_csw;
    int32_t pti_threadnum;
    int32_t pti_numrunning;
    int32_t pti_priority;
};

struct SnapPerfProcTaskAllInfo {
    SnapPerfProcBsdInfo pbsd;
    SnapPerfProcTaskInfo ptinfo;
};

static_assert(sizeof(SnapPerfProcBsdInfo) == 136, "SnapPerfProcBsdInfo ABI mismatch");
static_assert(sizeof(SnapPerfProcTaskInfo) == 96, "SnapPerfProcTaskInfo ABI mismatch");
static_assert(sizeof(SnapPerfProcTaskAllInfo) == 232, "SnapPerfProcTaskAllInfo ABI mismatch");

using FnProcListPids = int (*)(uint32_t type, uint32_t typeinfo, void* buffer, int buffersize);
using FnProcPidInfo = int (*)(int pid, int flavor, uint64_t arg, void* buffer, int buffersize);

// Dynamic IOKit loader for real IOPMPowerSource battery/watts/temperature telemetry
using IoObjT = uint32_t;
using FnIoServiceMatching = CFMutableDictionaryRef (*)(const char* name);
using FnIoServiceGetMatchingService = IoObjT (*)(mach_port_t mainPort, CFDictionaryRef matching);
using FnIoRegCreateCFProps = kern_return_t (*)(IoObjT entry, CFMutableDictionaryRef* props, CFAllocatorRef alloc, uint32_t opts);
using FnIoObjectRelease = kern_return_t (*)(IoObjT obj);

static double now_sec() noexcept {
    static mach_timebase_info_data_t tb{0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    uint64_t t = mach_absolute_time();
    return static_cast<double>(t) * static_cast<double>(tb.numer) / static_cast<double>(tb.denom) * 1e-9;
}

static uint64_t mach_ticks_to_ns(uint64_t ticks) noexcept {
    static mach_timebase_info_data_t tb{0, 0};
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (ticks * static_cast<uint64_t>(tb.numer)) / static_cast<uint64_t>(tb.denom);
}

static void perf_log(NSString* msg) {
    os_log(OS_LOG_DEFAULT, "SNAPMETAL-PERF: %{public}@", msg);
}

// ============================================================================
// 2. Real Hardware Telemetry Sampler (Power/Temp, 8-Core CPU, Top-12 Procs, VM)
// ============================================================================
struct ProcCpuEntry {
    int pid = 0;
    std::string name;
    double cpu_pct = 0.0;
    double rss_mb = 0.0;
    int threads = 0;
    int faults_delta = 0;
};

struct TelemetrySnapshot {
    double timestamp = 0.0;
    bool battery_valid = false;
    int voltage_mv = 0;
    int current_ma = 0;
    double watts = 0.0;
    double temp_c = 0.0;
    int soc_pct = -1;
    bool is_charging = false;
    int thermal_state = 0;

    int num_cpus = 0;
    std::array<double, 16> core_pct{};
    double total_cpu_pct = 0.0; // sum across all cores (0..800%)

    double mem_free_mb = 0.0;
    double mem_active_mb = 0.0;
    double mem_wired_mb = 0.0;
    double mem_comp_mb = 0.0;
    double vm_faults_per_sec = 0.0;
    double vm_pageins_per_sec = 0.0;

    std::vector<ProcCpuEntry> top_procs;
};

class HardwareTelemetry {
public:
    HardwareTelemetry() {
        proc_listpids_ = reinterpret_cast<FnProcListPids>(dlsym(RTLD_DEFAULT, "proc_listpids"));
        proc_pidinfo_ = reinterpret_cast<FnProcPidInfo>(dlsym(RTLD_DEFAULT, "proc_pidinfo"));
        iokit_handle_ = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_LAZY);
        if (iokit_handle_) {
            io_matching_ = reinterpret_cast<FnIoServiceMatching>(dlsym(iokit_handle_, "IOServiceMatching"));
            io_get_svc_ = reinterpret_cast<FnIoServiceGetMatchingService>(dlsym(iokit_handle_, "IOServiceGetMatchingService"));
            io_create_props_ = reinterpret_cast<FnIoRegCreateCFProps>(dlsym(iokit_handle_, "IORegistryEntryCreateCFProperties"));
            io_release_ = reinterpret_cast<FnIoObjectRelease>(dlsym(iokit_handle_, "IOObjectRelease"));
        }
        // Prime baseline counters
        sample();
    }

    TelemetrySnapshot sample() {
        TelemetrySnapshot snap{};
        const double now = now_sec();
        snap.timestamp = now;
        const double dt = (prev_ts_ > 0.0) ? std::max(0.05, now - prev_ts_) : 0.0;
        snap.thermal_state = static_cast<int>(NSProcessInfo.processInfo.thermalState);

        sample_battery(snap);
        sample_cpus(snap);
        sample_vm(snap, dt);
        sample_procs(snap, dt, now);

        const double now_end = now_sec();
        if ((now_end - now) > 0.5 || dt > 3.0) {
            // Process was suspended mid-sample (e.g. RunningBoard background freeze):
            // discard inflated CPU% deltas on this tick and reset clean baseline at now_end.
            snap.top_procs.clear();
        }
        prev_ts_ = now_end;
        last_snap_ = snap;
        return snap;
    }

    const TelemetrySnapshot& latest() const noexcept { return last_snap_; }

private:
    void sample_battery(TelemetrySnapshot& snap) {
        if (!io_matching_ || !io_get_svc_ || !io_create_props_ || !io_release_) return;
        CFMutableDictionaryRef match = io_matching_("IOPMPowerSource");
        if (!match) return;
        IoObjT svc = io_get_svc_(0, match); // kIOMainPortDefault = 0
        if (!svc) return;
        CFMutableDictionaryRef props = nullptr;
        if (io_create_props_(svc, &props, kCFAllocatorDefault, 0) == KERN_SUCCESS && props) {
            NSDictionary* dict = (__bridge_transfer NSDictionary*)props;
            NSNumber* vNum = dict[@"Voltage"];
            NSNumber* iNum = dict[@"InstantAmperage"] ?: dict[@"Amperage"];
            NSNumber* tNum = dict[@"Temperature"];
            NSNumber* cNum = dict[@"CurrentCapacity"];
            NSNumber* chgNum = dict[@"IsCharging"];
            if (vNum) {
                snap.battery_valid = true;
                snap.voltage_mv = [vNum intValue];
                snap.current_ma = iNum ? [iNum intValue] : 0;
                snap.watts = std::fabs(static_cast<double>(snap.voltage_mv) * static_cast<double>(snap.current_ma)) * 1e-6;
                if (tNum) {
                    int rawT = [tNum intValue];
                    // IOPMPowerSource reports centi-Celsius (e.g. 3450 -> 34.50 C) or deci-Kelvin
                    if (rawT > 2000 && rawT < 10000) snap.temp_c = rawT / 100.0;
                    else if (rawT > 25000) snap.temp_c = rawT / 100.0 - 273.15;
                    else snap.temp_c = rawT / 10.0;
                }
                if (cNum) snap.soc_pct = [cNum intValue];
                if (chgNum) snap.is_charging = [chgNum boolValue];
            }
        }
        io_release_(svc);
    }

    void sample_cpus(TelemetrySnapshot& snap) {
        natural_t num_cpus = 0;
        processor_info_array_t cpu_info = nullptr;
        mach_msg_type_number_t info_cnt = 0;
        if (host_processor_info(mach_host_self(), PROCESSOR_CPU_LOAD_INFO,
                                &num_cpus, &cpu_info, &info_cnt) != KERN_SUCCESS || !cpu_info) {
            return;
        }
        snap.num_cpus = static_cast<int>(std::min<natural_t>(num_cpus, 16));
        if (prev_cpu_ticks_.size() < static_cast<size_t>(snap.num_cpus) * CPU_STATE_MAX) {
            prev_cpu_ticks_.assign(static_cast<size_t>(snap.num_cpus) * CPU_STATE_MAX, 0u);
            has_prev_cpu_ = false;
        }
        double sum_pct = 0.0;
        for (int i = 0; i < snap.num_cpus; ++i) {
            const uint32_t u = static_cast<uint32_t>(cpu_info[i * CPU_STATE_MAX + CPU_STATE_USER]);
            const uint32_t s = static_cast<uint32_t>(cpu_info[i * CPU_STATE_MAX + CPU_STATE_SYSTEM]);
            const uint32_t n = static_cast<uint32_t>(cpu_info[i * CPU_STATE_MAX + CPU_STATE_NICE]);
            const uint32_t id = static_cast<uint32_t>(cpu_info[i * CPU_STATE_MAX + CPU_STATE_IDLE]);
            if (has_prev_cpu_) {
                const uint32_t du = u - prev_cpu_ticks_[i * CPU_STATE_MAX + CPU_STATE_USER];
                const uint32_t ds = s - prev_cpu_ticks_[i * CPU_STATE_MAX + CPU_STATE_SYSTEM];
                const uint32_t dn = n - prev_cpu_ticks_[i * CPU_STATE_MAX + CPU_STATE_NICE];
                const uint32_t did = id - prev_cpu_ticks_[i * CPU_STATE_MAX + CPU_STATE_IDLE];
                const uint32_t tot = du + ds + dn + did;
                if (tot > 0u) {
                    double pct = 100.0 * static_cast<double>(du + ds + dn) / static_cast<double>(tot);
                    snap.core_pct[i] = pct;
                    sum_pct += pct;
                }
            }
            prev_cpu_ticks_[i * CPU_STATE_MAX + CPU_STATE_USER] = u;
            prev_cpu_ticks_[i * CPU_STATE_MAX + CPU_STATE_SYSTEM] = s;
            prev_cpu_ticks_[i * CPU_STATE_MAX + CPU_STATE_NICE] = n;
            prev_cpu_ticks_[i * CPU_STATE_MAX + CPU_STATE_IDLE] = id;
        }
        snap.total_cpu_pct = sum_pct;
        has_prev_cpu_ = true;
        vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(cpu_info),
                      static_cast<vm_size_t>(info_cnt) * sizeof(integer_t));
    }

    void sample_vm(TelemetrySnapshot& snap, double dt) {
        vm_statistics64_data_t vm{};
        // Cap to 62 (XNU 25.5 HOST_VM_INFO64_COUNT) to avoid iOS 27 SDK count=104 kernel warnings.
        mach_msg_type_number_t count = std::min<mach_msg_type_number_t>(HOST_VM_INFO64_COUNT, 62u);
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                              reinterpret_cast<host_info64_t>(&vm), &count) != KERN_SUCCESS) {
            return;
        }
        const double pg_mb = static_cast<double>(vm_kernel_page_size) / (1024.0 * 1024.0);
        snap.mem_free_mb = static_cast<double>(vm.free_count) * pg_mb;
        snap.mem_active_mb = static_cast<double>(vm.active_count) * pg_mb;
        snap.mem_wired_mb = static_cast<double>(vm.wire_count) * pg_mb;
        snap.mem_comp_mb = static_cast<double>(vm.compressor_page_count) * pg_mb;
        if (has_prev_vm_ && dt > 0.0) {
            snap.vm_faults_per_sec = static_cast<double>(vm.faults - prev_faults_) / dt;
            snap.vm_pageins_per_sec = static_cast<double>(vm.pageins - prev_pageins_) / dt;
        }
        prev_faults_ = vm.faults;
        prev_pageins_ = vm.pageins;
        has_prev_vm_ = true;
    }

    void sample_procs(TelemetrySnapshot& snap, double dt, double start_ts) {
        if (!proc_listpids_ || !proc_pidinfo_) return;
        int bytes = proc_listpids_(kSnapPerfProcAllPids, 0u, nullptr, 0);
        if (bytes <= 0) return;
        std::vector<int> pids(static_cast<size_t>(bytes / sizeof(int)) + 64u, 0);
        bytes = proc_listpids_(kSnapPerfProcAllPids, 0u, pids.data(), static_cast<int>(pids.size() * sizeof(int)));
        if (bytes <= 0) return;
        const size_t n_pids = static_cast<size_t>(bytes) / sizeof(int);

        std::unordered_map<int, std::pair<uint64_t, int32_t>> cur_times;
        cur_times.reserve(n_pids);
        std::vector<ProcCpuEntry> entries;
        entries.reserve(n_pids);
        const bool dt_valid = (dt > 0.0 && dt <= 3.0);

        for (size_t i = 0; i < n_pids; ++i) {
            int pid = pids[i];
            if (pid <= 0) continue;
            SnapPerfProcTaskAllInfo info{};
            int ret = proc_pidinfo_(pid, kSnapPerfProcPidTaskAllInfo, 0ull, &info, static_cast<int>(sizeof(info)));
            if (ret != static_cast<int>(sizeof(info))) continue;
            const uint64_t tot_ns = mach_ticks_to_ns(info.ptinfo.pti_total_user + info.ptinfo.pti_total_system);
            cur_times[pid] = {tot_ns, info.ptinfo.pti_faults};

            if (dt_valid && (now_sec() - start_ts) <= 0.5) {
                auto it = prev_proc_times_.find(pid);
                if (it != prev_proc_times_.end() && tot_ns >= it->second.first) {
                    const double cpu_sec = static_cast<double>(tot_ns - it->second.first) * 1e-9;
                    const double pct = std::min(800.0, 100.0 * cpu_sec / dt);
                    const int dfaults = info.ptinfo.pti_faults - it->second.second;
                    if (pct >= 0.3 || info.ptinfo.pti_resident_size >= 64ull * 1024ull * 1024ull) {
                        ProcCpuEntry e{};
                        e.pid = pid;
                        const char* raw_nm = info.pbsd.pbi_name[0] ? info.pbsd.pbi_name : info.pbsd.pbi_comm;
                        e.name = std::string(raw_nm, strnlen(raw_nm, sizeof(info.pbsd.pbi_name)));
                        e.cpu_pct = pct;
                        e.rss_mb = static_cast<double>(info.ptinfo.pti_resident_size) / (1024.0 * 1024.0);
                        e.threads = info.ptinfo.pti_threadnum;
                        e.faults_delta = dfaults;
                        entries.push_back(std::move(e));
                    }
                }
            }
        }
        prev_proc_times_ = std::move(cur_times);
        std::sort(entries.begin(), entries.end(), [](const ProcCpuEntry& a, const ProcCpuEntry& b) {
            return a.cpu_pct > b.cpu_pct;
        });
        if (entries.size() > 12u) entries.resize(12u);
        snap.top_procs = std::move(entries);
    }

    FnProcListPids proc_listpids_ = nullptr;
    FnProcPidInfo proc_pidinfo_ = nullptr;
    void* iokit_handle_ = nullptr;
    FnIoServiceMatching io_matching_ = nullptr;
    FnIoServiceGetMatchingService io_get_svc_ = nullptr;
    FnIoRegCreateCFProps io_create_props_ = nullptr;
    FnIoObjectRelease io_release_ = nullptr;

    double prev_ts_ = 0.0;
    std::vector<uint32_t> prev_cpu_ticks_;
    bool has_prev_cpu_ = false;
    uint64_t prev_faults_ = 0, prev_pageins_ = 0;
    bool has_prev_vm_ = false;
    std::unordered_map<int, std::pair<uint64_t, int32_t>> prev_proc_times_;
    TelemetrySnapshot last_snap_{};
};

// ============================================================================
// 3. Per-Frame 120Hz Pacing, Main-RunLoop Busy Slicer & Hitch Attribution
// ============================================================================
struct SceneResult {
    std::string scene_id;
    std::string title;
    double duration_s = 0.0;
    int frames = 0;
    double fps = 0.0;
    double p50_ms = 0.0;
    double p90_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    double max_ms = 0.0;
    double hitch_rate_ms_per_s = 0.0;
    int h10 = 0; // > 9.5ms (dropped 120Hz frame)
    int h16 = 0; // > 16.6ms (visible hitch)
    int h33 = 0; // > 33.3ms (severe stutter)
    int h80 = 0; // > 80.0ms (freeze)
    int cause_app_cpu = 0;
    int cause_gpu_wait = 0;
    int cause_compositor = 0;
    double avg_rl_ms = 0.0;
    double max_rl_ms = 0.0;
    double avg_gpu_ms = 0.0;
    double max_gpu_ms = 0.0;
    double avg_watts = 0.0;
    double peak_watts = 0.0;
    double end_temp_c = 0.0;
    double avg_cpu_pct = 0.0;
    std::string top_offender;
    std::string extra_notes;
    std::string grade; // "PASS", "WARN", "FAIL"
};

struct FrameStatsTracker {
    std::string scene_id;
    std::string title;
    double start_ts = 0.0;
    double last_frame_ts = 0.0;
    std::vector<double> dts_ms;
    std::vector<double> rl_ms;
    std::vector<double> gpu_ms;
    int h10 = 0, h16 = 0, h33 = 0, h80 = 0;
    int cause_app_cpu = 0, cause_gpu_wait = 0, cause_compositor = 0;
    double hitch_total_ms = 0.0;
    double watts_sum = 0.0, watts_peak = 0.0;
    double cpu_sum = 0.0;
    int telem_samples = 0;
    double end_temp_c = 0.0;
    std::map<std::string, double> proc_cpu_accum;
    int hitch_logs_emitted = 0;
    std::string extra_notes;

    // Main runloop tracking (updated by CFRunLoopObserver)
    double cur_rl_enter_ts = 0.0;
    double frame_rl_busy_accum_ms = 0.0;
    double pending_gpu_wait_ms = 0.0;

    void reset(const std::string& sid, const std::string& ttl) {
        scene_id = sid;
        title = ttl;
        start_ts = now_sec();
        last_frame_ts = 0.0;
        dts_ms.clear(); dts_ms.reserve(4096);
        rl_ms.clear(); rl_ms.reserve(4096);
        gpu_ms.clear(); gpu_ms.reserve(4096);
        h10 = h16 = h33 = h80 = 0;
        cause_app_cpu = cause_gpu_wait = cause_compositor = 0;
        hitch_total_ms = 0.0;
        watts_sum = watts_peak = cpu_sum = 0.0;
        telem_samples = 0;
        end_temp_c = 0.0;
        proc_cpu_accum.clear();
        hitch_logs_emitted = 0;
        extra_notes.clear();
        frame_rl_busy_accum_ms = 0.0;
        pending_gpu_wait_ms = 0.0;
    }

    void record_telemetry(const TelemetrySnapshot& s) {
        if (s.battery_valid) {
            watts_sum += s.watts;
            watts_peak = std::max(watts_peak, s.watts);
            end_temp_c = s.temp_c;
        }
        cpu_sum += s.total_cpu_pct;
        ++telem_samples;
        for (const auto& p : s.top_procs) {
            proc_cpu_accum[p.name] += p.cpu_pct;
        }
    }

    void on_display_link(double link_ts, const TelemetrySnapshot& latest_telem) {
        // Flush any in-flight RunLoop busy interval BEFORE reading frame_rl_busy_accum_ms so a
        // main-thread hang (>8.3ms) that causes non-sleeping RunLoop re-entry into the next
        // CADisplayLink callback is attributed to THIS frame (APP_CPU), never leaked to next frame!
        const double now = now_sec();
        if (cur_rl_enter_ts > 0.0) {
            const double inflight = (now - cur_rl_enter_ts) * 1000.0;
            if (inflight > 0.0 && inflight < 2000.0) {
                frame_rl_busy_accum_ms += inflight;
            }
            cur_rl_enter_ts = now;
        }
        if (last_frame_ts > 0.0) {
            const double dt_ms = (link_ts - last_frame_ts) * 1000.0;
            if (dt_ms > 1.0 && dt_ms < 2000.0) {
                const double rl = frame_rl_busy_accum_ms;
                const double gw = pending_gpu_wait_ms;
                dts_ms.push_back(dt_ms);
                rl_ms.push_back(rl);
                gpu_ms.push_back(gw);

                if (dt_ms > 9.5) {
                    ++h10;
                    hitch_total_ms += std::max(0.0, dt_ms - 8.333);
                }
                if (dt_ms > 16.6) ++h16;
                if (dt_ms > 33.3) ++h33;
                if (dt_ms > 80.0) ++h80;

                if (dt_ms > 12.5) {
                    const char* cause = "COMPOSITOR_OR_VSYNC";
                    if (gw >= 0.45 * dt_ms && gw >= 4.0) {
                        cause = "GPU_WAIT";
                        ++cause_gpu_wait;
                    } else if (rl >= 0.50 * dt_ms && rl >= 5.0) {
                        cause = "APP_CPU";
                        ++cause_app_cpu;
                    } else {
                        ++cause_compositor;
                    }
                    if (hitch_logs_emitted < 45) {
                        ++hitch_logs_emitted;
                        std::string top2;
                        for (size_t k = 0; k < latest_telem.top_procs.size() && k < 2; ++k) {
                            if (k > 0) top2 += ",";
                            char tb[64];
                            snprintf(tb, sizeof(tb), "%s:%.0f%%",
                                     latest_telem.top_procs[k].name.c_str(),
                                     latest_telem.top_procs[k].cpu_pct);
                            top2 += tb;
                        }
                        perf_log([NSString stringWithFormat:
                                  @"HITCH scene=%s dt=%.1fms rl=%.1fms gpu=%.1fms cause=%s W=%.2fW T=%.1fC cpu=%.0f%% top=%s",
                                  scene_id.c_str(), dt_ms, rl, gw, cause,
                                  latest_telem.watts, latest_telem.temp_c, latest_telem.total_cpu_pct,
                                  top2.empty() ? "n/a" : top2.c_str()]);
                    }
                }
            }
        }
        last_frame_ts = link_ts;
        frame_rl_busy_accum_ms = 0.0;
        pending_gpu_wait_ms = 0.0;
    }

    SceneResult finalize() const {
        SceneResult r{};
        r.scene_id = scene_id;
        r.title = title;
        r.duration_s = std::max(0.1, now_sec() - start_ts);
        r.frames = static_cast<int>(dts_ms.size());
        r.fps = r.frames / r.duration_s;
        r.h10 = h10; r.h16 = h16; r.h33 = h33; r.h80 = h80;
        r.cause_app_cpu = cause_app_cpu;
        r.cause_gpu_wait = cause_gpu_wait;
        r.cause_compositor = cause_compositor;
        r.hitch_rate_ms_per_s = hitch_total_ms / r.duration_s;
        r.extra_notes = extra_notes;

        if (!dts_ms.empty()) {
            std::vector<double> s = dts_ms;
            std::sort(s.begin(), s.end());
            auto pct = [&](double q) {
                size_t idx = std::min(s.size() - 1, static_cast<size_t>(q * (s.size() - 1)));
                return s[idx];
            };
            r.p50_ms = pct(0.50);
            r.p90_ms = pct(0.90);
            r.p95_ms = pct(0.95);
            r.p99_ms = pct(0.99);
            r.max_ms = s.back();
        }
        if (!rl_ms.empty()) {
            double sum = 0.0, mx = 0.0;
            for (double v : rl_ms) { sum += v; mx = std::max(mx, v); }
            r.avg_rl_ms = sum / rl_ms.size();
            r.max_rl_ms = mx;
        }
        if (!gpu_ms.empty()) {
            double sum = 0.0, mx = 0.0;
            for (double v : gpu_ms) { sum += v; mx = std::max(mx, v); }
            r.avg_gpu_ms = sum / gpu_ms.size();
            r.max_gpu_ms = mx;
        }
        if (telem_samples > 0) {
            r.avg_watts = watts_sum / telem_samples;
            r.peak_watts = watts_peak;
            r.end_temp_c = end_temp_c;
            r.avg_cpu_pct = cpu_sum / telem_samples;
        }
        double best_p = 0.0;
        for (const auto& kv : proc_cpu_accum) {
            double avgp = kv.second / std::max(1, telem_samples);
            if (avgp > best_p) {
                best_p = avgp;
                char buf[96];
                snprintf(buf, sizeof(buf), "%s(%.0f%%)", kv.first.c_str(), avgp);
                r.top_offender = buf;
            }
        }
        if (r.h33 > 0 || r.hitch_rate_ms_per_s > 45.0 || r.fps < 75.0) r.grade = "FAIL";
        else if (r.h16 > 2 || r.hitch_rate_ms_per_s > 12.0 || r.fps < 105.0) r.grade = "WARN";
        else r.grade = "PASS";
        return r;
    }
};

struct PerfUniforms {
    float time;
    float radius;
    float aspect;
    float mode;
    float tint[4];
};

// Helper to create procedural vibrant UIImage for S01/S06 decode churn
static UIImage* make_procedural_image(int w, int h, uint32_t seed) {
    const size_t bpr = static_cast<size_t>(w) * 4u;
    std::vector<uint8_t> buf(bpr * static_cast<size_t>(h));
    for (int y = 0; y < h; ++y) {
        uint8_t* row = buf.data() + static_cast<size_t>(y) * bpr;
        for (int x = 0; x < w; ++x) {
            row[x * 4 + 0] = static_cast<uint8_t>((x * 3 + seed * 37) & 0xff);
            row[x * 4 + 1] = static_cast<uint8_t>((y * 5 + seed * 73) & 0xff);
            row[x * 4 + 2] = static_cast<uint8_t>(((x ^ y) * 2 + seed * 19) & 0xff);
            row[x * 4 + 3] = 255u;
        }
    }
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(buf.data(), w, h, 8, bpr, cs,
                                             static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) |
                                             static_cast<uint32_t>(kCGBitmapByteOrder32Big));
    CGImageRef cg = ctx ? CGBitmapContextCreateImage(ctx) : nullptr;
    UIImage* img = cg ? [UIImage imageWithCGImage:cg] : nil;
    if (cg) CGImageRelease(cg);
    if (ctx) CGContextRelease(ctx);
    if (cs) CGColorSpaceRelease(cs);
    return img;
}

} // namespace

// ============================================================================
// 4. Interactive Touch-to-Photon Canvas (Scene S09)
// ============================================================================
@interface TouchBenchView : UIView
@property (nonatomic, strong) UILabel* infoLabel;
@property (nonatomic, strong) UIView* puckView;
@property (nonatomic, assign) double lastTouchTs;
@property (nonatomic, assign) int touchSamples;
@property (nonatomic, assign) double sumTouchHz;
@property (nonatomic, assign) double sumTouchLagMs;
@property (nonatomic, assign) double maxTouchGapMs;
@property (nonatomic, assign) int inputGapsOver12ms;
@property (nonatomic, assign) CGPoint lastPt;
@end

@implementation TouchBenchView
- (instancetype)initWithFrame:(CGRect)frame {
    if ((self = [super initWithFrame:frame])) {
        self.backgroundColor = [UIColor colorWithRed:0.06 green:0.08 blue:0.13 alpha:1.0];
        self.multipleTouchEnabled = YES;
        self.layer.cornerRadius = 16;
        self.clipsToBounds = YES;

        _puckView = [[UIView alloc] initWithFrame:CGRectMake(100, 140, 72, 72)];
        _puckView.layer.cornerRadius = 36;
        _puckView.backgroundColor = [UIColor colorWithRed:0.20 green:0.85 blue:1.0 alpha:0.92];
        _puckView.layer.borderColor = UIColor.whiteColor.CGColor;
        _puckView.layer.borderWidth = 3.0;
        [self addSubview:_puckView];

        _infoLabel = [[UILabel alloc] initWithFrame:CGRectMake(12, 12, frame.size.width - 24, 96)];
        _infoLabel.numberOfLines = 0;
        _infoLabel.font = [UIFont monospacedSystemFontOfSize:13 weight:UIFontWeightSemibold];
        _infoLabel.textColor = UIColor.whiteColor;
        _infoLabel.text = @"👆 请在这里快速画圈/左右狂滑测试真实触控采样率与跟手延迟!\n(自动模式下会模拟弹簧追踪, 你随时可以用手指直接拖动)";
        [self addSubview:_infoLabel];
    }
    return self;
}

- (void)handleTouches:(NSSet<UITouch*>*)touches withEvent:(UIEvent*)event {
    UITouch* t = touches.anyObject;
    if (!t) return;
    CGPoint pt = [t locationInView:self];
    _puckView.center = pt;
    _lastPt = pt;

    NSArray<UITouch*>* coalesced = event ? [event coalescedTouchesForTouch:t] : @[t];
    for (UITouch* ct in coalesced) {
        double ts = ct.timestamp;
        if (_lastTouchTs > 0.0) {
            double gapMs = (ts - _lastTouchTs) * 1000.0;
            if (gapMs > 0.5 && gapMs < 500.0) {
                ++_touchSamples;
                _sumTouchHz += (1000.0 / gapMs);
                _maxTouchGapMs = std::max(_maxTouchGapMs, gapMs);
                if (gapMs > 12.5) ++_inputGapsOver12ms;
            }
        }
        double ageMs = (CACurrentMediaTime() - ts) * 1000.0;
        if (ageMs >= 0.0 && ageMs < 200.0) _sumTouchLagMs += ageMs;
        _lastTouchTs = ts;
    }
    double avgHz = (_touchSamples > 0) ? (_sumTouchHz / _touchSamples) : 0.0;
    double avgLag = (_touchSamples > 0) ? (_sumTouchLagMs / _touchSamples) : 0.0;
    _infoLabel.text = [NSString stringWithFormat:
                       @"👆 触控实时统计 (样本=%d)\n平均采样率: %.1f Hz | 触控->UI延迟: %.2f ms\n最大输入间隔: %.1f ms | >12.5ms卡顿断层: %d 次",
                       _touchSamples, avgHz, avgLag, _maxTouchGapMs, _inputGapsOver12ms];
}

- (void)touchesBegan:(NSSet<UITouch*>*)touches withEvent:(UIEvent*)event { _lastTouchTs = 0; [self handleTouches:touches withEvent:event]; }
- (void)touchesMoved:(NSSet<UITouch*>*)touches withEvent:(UIEvent*)event { [self handleTouches:touches withEvent:event]; }
- (void)touchesEnded:(NSSet<UITouch*>*)touches withEvent:(UIEvent*)event { _lastTouchTs = 0; }
@end

// ============================================================================
// 5. Scene S01 Rich Feed Table Delegate
// ============================================================================
@interface PerfFeedHelper : NSObject <UITableViewDataSource, UITableViewDelegate>
@property (nonatomic, strong) NSArray<UIImage*>* thumbs;
@property (nonatomic, assign) BOOL dynamicShadows;
@end

@implementation PerfFeedHelper
- (NSInteger)tableView:(UITableView*)tv numberOfRowsInSection:(NSInteger)section { return 160; }
- (CGFloat)tableView:(UITableView*)tv heightForRowAtIndexPath:(NSIndexPath*)ip { return 92.0; }
- (UITableViewCell*)tableView:(UITableView*)tv cellForRowAtIndexPath:(NSIndexPath*)ip {
    UITableViewCell* cell = [tv dequeueReusableCellWithIdentifier:@"FeedCell"];
    if (!cell) {
        cell = [[UITableViewCell alloc] initWithStyle:UITableViewCellStyleSubtitle reuseIdentifier:@"FeedCell"];
        cell.backgroundColor = UIColor.clearColor;
        cell.selectionStyle = UITableViewCellSelectionStyleNone;
        UIView* card = [[UIView alloc] initWithFrame:CGRectMake(10, 5, tv.bounds.size.width - 20, 82)];
        card.tag = 100;
        card.backgroundColor = [UIColor colorWithRed:0.14 green:0.16 blue:0.22 alpha:0.96];
        card.layer.cornerRadius = 14;
        [cell.contentView addSubview:card];

        UIImageView* av = [[UIImageView alloc] initWithFrame:CGRectMake(10, 11, 60, 60)];
        av.tag = 101;
        av.layer.cornerRadius = 12;
        av.clipsToBounds = YES;
        [card addSubview:av];

        UILabel* title = [[UILabel alloc] initWithFrame:CGRectMake(80, 10, card.bounds.size.width - 135, 22)];
        title.tag = 102;
        title.font = [UIFont systemFontOfSize:15 weight:UIFontWeightBold];
        title.textColor = UIColor.whiteColor;
        [card addSubview:title];

        UILabel* sub = [[UILabel alloc] initWithFrame:CGRectMake(80, 34, card.bounds.size.width - 92, 38)];
        sub.tag = 103;
        sub.font = [UIFont systemFontOfSize:12];
        sub.textColor = [UIColor colorWithWhite:0.78 alpha:1.0];
        sub.numberOfLines = 2;
        [card addSubview:sub];

        UIImageView* icon = [[UIImageView alloc] initWithFrame:CGRectMake(card.bounds.size.width - 42, 12, 28, 28)];
        icon.tag = 104;
        icon.tintColor = [UIColor systemCyanColor];
        [card addSubview:icon];
    }
    UIView* card = [cell.contentView viewWithTag:100];
    UIImageView* av = (UIImageView*)[card viewWithTag:101];
    UILabel* title = (UILabel*)[card viewWithTag:102];
    UILabel* sub = (UILabel*)[card viewWithTag:103];
    UIImageView* icon = (UIImageView*)[card viewWithTag:104];
    int idx = (int)ip.row;
    if (_thumbs.count > 0) av.image = _thumbs[idx % _thumbs.count];
    title.text = [NSString stringWithFormat:@"第 %d 条动态 · 120Hz 流畅度压力卡片 🚀✨", idx + 1];
    sub.text = [NSString stringWithFormat:@"实时检验阴影/圆角/富文本/图标混合排版与惯性滚动掉帧 · 帧序号 #%d", idx * 7 + 13];
    NSArray<NSString*>* syms = @[@"flame.fill", @"bolt.fill", @"sparkles", @"cpu.fill", @"gauge.high", @"waveform.path.ecg"];
    icon.image = [UIImage systemImageNamed:syms[idx % syms.count]];
    if (_dynamicShadows) {
        card.layer.shadowColor = UIColor.blackColor.CGColor;
        card.layer.shadowOpacity = 0.45f;
        card.layer.shadowRadius = 8.0f;
        card.layer.shadowOffset = CGSizeMake(0, 4);
    } else {
        card.layer.shadowOpacity = 0.0f;
    }
    return cell;
}
@end

// ============================================================================
// 6. Main Controller: Full-Scene Stutter & Thermal Profiler
// ============================================================================
@interface PerfMainVC : UIViewController {
    HardwareTelemetry _telem;
    FrameStatsTracker _tracker;
    std::vector<SceneResult> _results;
    CFRunLoopObserverRef _rlObserver;
    std::vector<std::string> _thermalTimeline;
}
@property (nonatomic, strong) UILabel* hudLabel;
@property (nonatomic, strong) UIView* stageView;
@property (nonatomic, strong) UITextView* reportView;
@property (nonatomic, strong) UIStackView* buttonBar;
@property (nonatomic, strong) UIButton* btnAutoAll;
@property (nonatomic, strong) UIButton* btnGlobalMon;
@property (nonatomic, strong) UIButton* btnTouch;
@property (nonatomic, strong) UIButton* btnThermal45;
@property (nonatomic, strong) CADisplayLink* displayLink;
@property (nonatomic, strong) NSTimer* telemTimer;

@property (nonatomic, assign) int activeScene; // 0=idle, 1..10=scene
@property (nonatomic, assign) double sceneDuration;
@property (nonatomic, assign) double sceneStartTime;
@property (nonatomic, assign) BOOL autoSuiteRunning;
@property (nonatomic, assign) BOOL globalMonitorActive;
@property (nonatomic, assign) UIBackgroundTaskIdentifier bgTaskId;

// Scene resources
@property (nonatomic, strong) UITableView* feedTable;
@property (nonatomic, strong) PerfFeedHelper* feedHelper;
@property (nonatomic, strong) NSMutableArray<UIView*>* animViews;
@property (nonatomic, strong) CALayer* dynamicBackdropLayer;
@property (nonatomic, strong) UIView* dynamicSheetView;
@property (nonatomic, strong) NSMutableArray<UILabel*>* glyphLabels;
@property (nonatomic, strong) TouchBenchView* touchBench;
@property (nonatomic, strong) CAMetalLayer* metalLayer;
@property (nonatomic, strong) id<MTLDevice> mtlDev;
@property (nonatomic, strong) id<MTLCommandQueue> mtlQueue;
@property (nonatomic, strong) id<MTLLibrary> mtlLib;
@property (nonatomic, strong) id<MTLRenderPipelineState> mtlGradPipe;
@property (nonatomic, strong) id<MTLRenderPipelineState> mtlBlurPipe;
@property (nonatomic, strong) id<MTLRenderPipelineState> mtlGlassPipe;
@property (nonatomic, strong) id<MTLComputePipelineState> mtlCs1024Pipe;
@property (nonatomic, strong) id<MTLTexture> mtlScratchTex;
@property (nonatomic, strong) id<MTLTexture> mtlScratchOut;
@property (nonatomic, strong) id<MTLTexture> mtlOffscreenOut;
@property (nonatomic, assign) BOOL iosurfaceDenied;
@property (nonatomic, assign) BOOL metalDrawableDenied;
@property (nonatomic, strong) id<MTLSamplerState> mtlLinSmp;
@property (nonatomic, assign) int frameCounter;
@property (nonatomic, assign) double s06AllocSumMs;
@property (nonatomic, assign) double s06AllocMaxMs;
@property (nonatomic, assign) int s06AllocCount;
@property (nonatomic, strong) UINavigationController* subNav;
@property (nonatomic, assign) int s07Phase;
@property (nonatomic, assign) double s07LastSwitch;
@end

static void perf_runloop_cb(CFRunLoopObserverRef obs, CFRunLoopActivity activity, void* info) {
    (void)obs;
    auto* tr = reinterpret_cast<FrameStatsTracker*>(info);
    if (!tr) return;
    const double t = now_sec();
    if (activity == kCFRunLoopAfterWaiting || activity == kCFRunLoopEntry) {
        tr->cur_rl_enter_ts = t;
    } else if (activity == kCFRunLoopBeforeWaiting || activity == kCFRunLoopExit) {
        if (tr->cur_rl_enter_ts > 0.0) {
            double busy = (t - tr->cur_rl_enter_ts) * 1000.0;
            if (busy > 0.0 && busy < 2000.0) tr->frame_rl_busy_accum_ms += busy;
            tr->cur_rl_enter_ts = 0.0;
        }
    }
}

@implementation PerfMainVC

- (void)viewDidLoad {
    [super viewDidLoad];
    self.view.backgroundColor = [UIColor colorWithRed:0.05 green:0.06 blue:0.09 alpha:1.0];
    _bgTaskId = UIBackgroundTaskInvalid;
    _animViews = [NSMutableArray array];
    _glyphLabels = [NSMutableArray array];

    [self setupMetal];
    [self setupUI];
    [self installRunLoopObserver];
    [self startTimers];

    perf_log(@"APP-READY SnapMetalPerf v1.0 120Hz Full-Scene UI Stutter & Thermal Profiler");
}

- (void)dealloc {
    if (_rlObserver) {
        CFRunLoopRemoveObserver(CFRunLoopGetMain(), _rlObserver, kCFRunLoopCommonModes);
        CFRelease(_rlObserver);
        _rlObserver = nullptr;
    }
    [_displayLink invalidate];
    [_telemTimer invalidate];
}

- (void)setupMetal {
    _mtlDev = MTLCreateSystemDefaultDevice();
    if (!_mtlDev) return;
    _mtlQueue = [_mtlDev newCommandQueue];
    NSString* mlPath = [[NSBundle mainBundle] pathForResource:@"default" ofType:@"metallib"];
    if (mlPath) {
        NSError* err = nil;
        _mtlLib = [_mtlDev newLibraryWithURL:[NSURL fileURLWithPath:mlPath] error:&err];
    }
    MTLSamplerDescriptor* sd = [MTLSamplerDescriptor new];
    sd.minFilter = MTLSamplerMinMagFilterLinear;
    sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    _mtlLinSmp = [_mtlDev newSamplerStateWithDescriptor:sd];
}

- (void)ensureMetalPipelines {
    if (!_mtlDev || !_mtlLib || _mtlGradPipe) return;
    id<MTLFunction> vs = [_mtlLib newFunctionWithName:@"perf_vs_fullscreen"];
    auto make_rp = [&](NSString* fsName) -> id<MTLRenderPipelineState> {
        id<MTLFunction> fs = [_mtlLib newFunctionWithName:fsName];
        if (!vs || !fs) return nil;
        MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = vs;
        d.fragmentFunction = fs;
        d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        NSError* e = nil;
        return [_mtlDev newRenderPipelineStateWithDescriptor:d error:&e];
    };
    _mtlGradPipe = make_rp(@"perf_fs_gradient");
    _mtlBlurPipe = make_rp(@"perf_fs_blur9");
    _mtlGlassPipe = make_rp(@"perf_fs_glass_lens");
    id<MTLFunction> cs = [_mtlLib newFunctionWithName:@"perf_cs_copy_1024"];
    if (cs) {
        NSError* e = nil;
        _mtlCs1024Pipe = [_mtlDev newComputePipelineStateWithFunction:cs error:&e];
    }
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:384 height:384 mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    _mtlScratchTex = [_mtlDev newTextureWithDescriptor:td];
    _mtlScratchOut = [_mtlDev newTextureWithDescriptor:td];
}

- (void)setupUI {
    const CGFloat W = self.view.bounds.size.width;
    const CGFloat H = self.view.bounds.size.height;
    const CGFloat topY = 50.0;

    // 1. Live HUD header
    _hudLabel = [[UILabel alloc] initWithFrame:CGRectMake(10, topY, W - 20, 62)];
    _hudLabel.backgroundColor = [UIColor colorWithRed:0.11 green:0.13 blue:0.19 alpha:0.95];
    _hudLabel.layer.cornerRadius = 12;
    _hudLabel.clipsToBounds = YES;
    _hudLabel.numberOfLines = 3;
    _hudLabel.font = [UIFont monospacedSystemFontOfSize:11.5 weight:UIFontWeightSemibold];
    _hudLabel.textColor = [UIColor colorWithRed:0.45 green:0.95 blue:0.75 alpha:1.0];
    _hudLabel.text = @" SnapMetalPerf 120Hz 全场景性能与发热体检\n 等待开始... 点击下方【一键全场景体检】或【全局监控】";
    [self.view addSubview:_hudLabel];

    // 2. Action buttons (2x2 grid)
    auto makeBtn = [&](NSString* title, UIColor* bg, SEL act) -> UIButton* {
        UIButton* b = [UIButton buttonWithType:UIButtonTypeSystem];
        [b setTitle:title forState:UIControlStateNormal];
        [b setTitleColor:UIColor.whiteColor forState:UIControlStateNormal];
        b.titleLabel.font = [UIFont systemFontOfSize:13 weight:UIFontWeightBold];
        b.backgroundColor = bg;
        b.layer.cornerRadius = 10;
        [b addTarget:self action:act forControlEvents:UIControlEventTouchUpInside];
        return b;
    };
    _btnAutoAll = makeBtn(@"🚀 一键全场景体检(S01-10)", [UIColor colorWithRed:0.10 green:0.48 blue:0.92 alpha:1.0], @selector(onTapAutoAll));
    _btnGlobalMon = makeBtn(@"🌍 全局后台监控(切桌面测)", [UIColor colorWithRed:0.14 green:0.62 blue:0.44 alpha:1.0], @selector(onTapGlobalMon));
    _btnTouch = makeBtn(@"👆 触摸延迟/跟手测试(S09)", [UIColor colorWithRed:0.55 green:0.30 blue:0.86 alpha:1.0], @selector(onTapTouch));
    _btnThermal45 = makeBtn(@"🔥 45秒深度发热烤机(S10)", [UIColor colorWithRed:0.84 green:0.32 blue:0.18 alpha:1.0], @selector(onTapThermal45));

    const CGFloat bw = (W - 28) * 0.5;
    _btnAutoAll.frame = CGRectMake(10, topY + 68, bw, 38);
    _btnGlobalMon.frame = CGRectMake(18 + bw, topY + 68, bw, 38);
    _btnTouch.frame = CGRectMake(10, topY + 112, bw, 36);
    _btnThermal45.frame = CGRectMake(18 + bw, topY + 112, bw, 36);
    [self.view addSubview:_btnAutoAll];
    [self.view addSubview:_btnGlobalMon];
    [self.view addSubview:_btnTouch];
    [self.view addSubview:_btnThermal45];

    // Quick individual scene strip (S01..S08)
    UIScrollView* strip = [[UIScrollView alloc] initWithFrame:CGRectMake(10, topY + 154, W - 20, 32)];
    strip.showsHorizontalScrollIndicator = NO;
    NSArray<NSString*>* labels = @[@"S01列表", @"S02毛玻璃", @"S03可变模糊", @"S04离屏3D", @"S05文字字形", @"S06大图分配", @"S07页面转场", @"S08管线编译"];
    CGFloat sx = 0;
    for (int i = 0; i < (int)labels.count; ++i) {
        UIButton* sb = [UIButton buttonWithType:UIButtonTypeSystem];
        sb.frame = CGRectMake(sx, 0, 74, 30);
        sb.tag = i + 1;
        [sb setTitle:labels[i] forState:UIControlStateNormal];
        [sb setTitleColor:UIColor.whiteColor forState:UIControlStateNormal];
        sb.titleLabel.font = [UIFont systemFontOfSize:11.5 weight:UIFontWeightSemibold];
        sb.backgroundColor = [UIColor colorWithRed:0.19 green:0.22 blue:0.30 alpha:1.0];
        sb.layer.cornerRadius = 8;
        [sb addTarget:self action:@selector(onTapSingleScene:) forControlEvents:UIControlEventTouchUpInside];
        [strip addSubview:sb];
        sx += 78;
    }
    strip.contentSize = CGSizeMake(sx, 32);
    [self.view addSubview:strip];

    // 3. Active Stage View (upper half) + Live Report View (lower half)
    const CGFloat stageY = topY + 192;
    const CGFloat availH = H - stageY - 18;
    const CGFloat stageH = std::floor(availH * 0.56);
    _stageView = [[UIView alloc] initWithFrame:CGRectMake(10, stageY, W - 20, stageH)];
    _stageView.backgroundColor = [UIColor colorWithRed:0.08 green:0.10 blue:0.15 alpha:1.0];
    _stageView.layer.cornerRadius = 16;
    _stageView.clipsToBounds = YES;
    [self.view addSubview:_stageView];

    _reportView = [[UITextView alloc] initWithFrame:CGRectMake(10, stageY + stageH + 8, W - 20, availH - stageH - 8)];
    _reportView.backgroundColor = [UIColor colorWithRed:0.07 green:0.08 blue:0.11 alpha:1.0];
    _reportView.layer.cornerRadius = 12;
    _reportView.editable = NO;
    _reportView.font = [UIFont monospacedSystemFontOfSize:10.8 weight:UIFontWeightRegular];
    _reportView.textColor = [UIColor colorWithWhite:0.92 alpha:1.0];
    _reportView.text = @"【使用指南】\n"
                       @"1) 点击【一键全场景体检】自动连测 10 大 UI/渲染/分配/文字/转场/发热场景 (~75秒)，精准定位每处卡顿属于 App主线程 / GPU等待 / 合成器掉帧！\n"
                       @"2) 点击【全局后台监控】后切回桌面/下拉控制中心/通知中心/滑设置/开App库，后台每秒记录真实功耗(W)、电池温度(°C)、8核负载与 Top-12 发热进程！\n"
                       @"3) 接上 Mac 运行 scripts/snapmetal-perf-profile.py 即可自动把每次 >16.6ms 卡顿与内核 SLOWP/PEAK/rpipe/boalloc 逐毫秒对齐生成诊断报告！\n";
    [self.view addSubview:_reportView];
}

- (void)installRunLoopObserver {
    CFRunLoopObserverContext ctx{0, &_tracker, nullptr, nullptr, nullptr};
    // Use order = INT_MAX so kCFRunLoopBeforeWaiting fires AFTER CA::Transaction commit (order
    // 2,000,000), capturing CoreText rasterization & CALayer display inside APP_CPU!
    _rlObserver = CFRunLoopObserverCreate(
        kCFAllocatorDefault,
        kCFRunLoopEntry | kCFRunLoopAfterWaiting | kCFRunLoopBeforeWaiting | kCFRunLoopExit,
        true, INT_MAX, perf_runloop_cb, &ctx);
    if (_rlObserver) {
        CFRunLoopAddObserver(CFRunLoopGetMain(), _rlObserver, kCFRunLoopCommonModes);
    }
}

- (void)startTimers {
    _displayLink = [CADisplayLink displayLinkWithTarget:self selector:@selector(onDisplayLink:)];
    _displayLink.preferredFrameRateRange = CAFrameRateRangeMake(80, 120, 120);
    [_displayLink addToRunLoop:[NSRunLoop mainRunLoop] forMode:NSRunLoopCommonModes];

    _telemTimer = [NSTimer scheduledTimerWithTimeInterval:1.0
                                                   target:self
                                                 selector:@selector(onTelemetryTick)
                                                 userInfo:nil
                                                  repeats:YES];
    [[NSRunLoop mainRunLoop] addTimer:_telemTimer forMode:NSRunLoopCommonModes];
}

// ============================================================================
// 7. Button Handlers
// ============================================================================
- (void)onTapAutoAll {
    if (_autoSuiteRunning) {
        _autoSuiteRunning = NO;
        [self stopActiveScene];
        [self appendReport:@"⏹ 已手动停止全场景体检\n"];
        return;
    }
    _results.clear();
    _thermalTimeline.clear();
    _autoSuiteRunning = YES;
    _reportView.text = @"🚀 开始全场景 120Hz 性能与发热体检 (S01 → S10)...\n";
    perf_log(@"SUITE-START scenes=10");
    [self startScene:1 duration:5.0];
}

- (void)onTapSingleScene:(UIButton*)sender {
    _autoSuiteRunning = NO;
    int sc = (int)sender.tag;
    [self startScene:sc duration:6.0];
}

- (void)onTapTouch {
    _autoSuiteRunning = NO;
    [self startScene:9 duration:30.0];
}

- (void)onTapThermal45 {
    _autoSuiteRunning = NO;
    _thermalTimeline.clear();
    [self startScene:10 duration:45.0];
}

- (void)onTapGlobalMon {
    _globalMonitorActive = !_globalMonitorActive;
    if (_globalMonitorActive) {
        [_btnGlobalMon setTitle:@"⏹ 停止全局监控 (正在记录)" forState:UIControlStateNormal];
        _btnGlobalMon.backgroundColor = [UIColor colorWithRed:0.80 green:0.18 blue:0.25 alpha:1.0];
        if (_bgTaskId == UIBackgroundTaskInvalid) {
            __weak PerfMainVC* weakSelf = self;
            _bgTaskId = [[UIApplication sharedApplication] beginBackgroundTaskWithName:@"SnapMetalPerfGlobalMon" expirationHandler:^{
                PerfMainVC* strongSelf = weakSelf;
                if (strongSelf && strongSelf.bgTaskId != UIBackgroundTaskInvalid) {
                    [[UIApplication sharedApplication] endBackgroundTask:strongSelf.bgTaskId];
                    strongSelf.bgTaskId = UIBackgroundTaskInvalid;
                }
            }];
        }
        perf_log(@"GLOBAL-MON-START user_can_swipe_springboard_cc_nc_settings");
        [self appendReport:@"🌍 全局后台监控已启动！现在请直接上滑切回桌面、下拉控制中心/通知中心、打开设置随便滑动，App 与 Mac 脚本正在实时抓取全部卡顿与发热进程！\n"];
    } else {
        [_btnGlobalMon setTitle:@"🌍 全局后台监控(切桌面测)" forState:UIControlStateNormal];
        _btnGlobalMon.backgroundColor = [UIColor colorWithRed:0.14 green:0.62 blue:0.44 alpha:1.0];
        if (_bgTaskId != UIBackgroundTaskInvalid) {
            [[UIApplication sharedApplication] endBackgroundTask:_bgTaskId];
            _bgTaskId = UIBackgroundTaskInvalid;
        }
        perf_log(@"GLOBAL-MON-STOP");
        [self appendReport:@"⏹ 全局后台监控已停止。\n"];
    }
}

// ============================================================================
// 8. Telemetry 1Hz Sampler & HUD Updater
// ============================================================================
- (void)onTelemetryTick {
    TelemetrySnapshot s = _telem.sample();
    if (_activeScene > 0) {
        _tracker.record_telemetry(s);
    }

    // Build compact per-core & top-5 proc strings
    char cores[128] = {0};
    int cp = 0;
    for (int i = 0; i < s.num_cpus && i < 8; ++i) {
        cp += snprintf(cores + cp, sizeof(cores) - cp, "%s%.0f", (i ? "," : ""), s.core_pct[i]);
    }
    std::string top5;
    for (size_t i = 0; i < s.top_procs.size() && i < 5; ++i) {
        if (i) top5 += ",";
        char b[80];
        snprintf(b, sizeof(b), "%s:%.1f%%(%.0fM)", s.top_procs[i].name.c_str(), s.top_procs[i].cpu_pct, s.top_procs[i].rss_mb);
        top5 += b;
    }

    if (_activeScene == 10) {
        char line[256];
        double curFps = (_tracker.dts_ms.size() > 10)
            ? (1000.0 / std::max(1.0, _tracker.dts_ms.back())) : 0.0;
        snprintf(line, sizeof(line), "t=%2ds fps=%.0f W=%.2fW T=%.1fC cpu=%.0f%% c=[%s] top=%s",
                 (int)(now_sec() - _sceneStartTime), curFps, s.watts, s.temp_c,
                 s.total_cpu_pct, cores, top5.c_str());
        _thermalTimeline.push_back(line);
    }

    if (_globalMonitorActive || _activeScene > 0) {
        perf_log([NSString stringWithFormat:
                  @"SYS scene=S%02d W=%.2fW mV=%d mA=%d T=%.1fC soc=%d%% therm=%d cpu=%.0f%% cores=[%s] free=%.0fM comp=%.0fM flt=%.0f/s top=%s",
                  _activeScene, s.watts, s.voltage_mv, s.current_ma, s.temp_c, s.soc_pct, s.thermal_state,
                  s.total_cpu_pct, cores, s.mem_free_mb, s.mem_comp_mb, s.vm_faults_per_sec,
                  top5.empty() ? "none" : top5.c_str()]);
    }

    // Update live HUD
    double curFps = 0.0, curP99 = 0.0;
    if (_activeScene > 0 && !_tracker.dts_ms.empty()) {
        size_t n = std::min<size_t>(_tracker.dts_ms.size(), 120u);
        std::vector<double> tail(_tracker.dts_ms.end() - n, _tracker.dts_ms.end());
        double avg = 0; for (double v : tail) avg += v; avg /= tail.size();
        curFps = 1000.0 / std::max(1.0, avg);
        std::sort(tail.begin(), tail.end());
        curP99 = tail[(size_t)(0.99 * (tail.size() - 1))];
    }
    NSString* top1 = (!s.top_procs.empty())
        ? [NSString stringWithFormat:@"%s %.0f%%", s.top_procs[0].name.c_str(), s.top_procs[0].cpu_pct]
        : @"--";
    _hudLabel.text = [NSString stringWithFormat:
                      @" 场景:S%02d | FPS:%5.1f | P99:%4.1fms | 掉帧>16ms:%d\n"
                      @" 功耗:%.2fW(%dmA) | 温度:%.1f°C | 电量:%d%% | 热状态:%d\n"
                      @" 8核CPU:%4.0f%% [%s] | 最耗电:%@",
                      _activeScene, curFps, curP99, _tracker.h16,
                      s.watts, s.current_ma, s.temp_c, s.soc_pct, s.thermal_state,
                      s.total_cpu_pct, cores, top1];
}

// ============================================================================
// 9. Scene Lifecycle Setup (S01..S10)
// ============================================================================
- (void)clearStage {
    if (_subNav) {
        [_subNav willMoveToParentViewController:nil];
        [_subNav.view removeFromSuperview];
        [_subNav removeFromParentViewController];
        _subNav = nil;
    }
    for (UIView* v in _stageView.subviews) [v removeFromSuperview];
    for (CALayer* l in [_stageView.layer.sublayers copy]) [l removeFromSuperlayer];
    [_animViews removeAllObjects];
    [_glyphLabels removeAllObjects];
    _feedTable = nil;
    _feedHelper = nil;
    _dynamicBackdropLayer = nil;
    _dynamicSheetView = nil;
    _touchBench = nil;
    _metalLayer = nil;
}

- (void)stopActiveScene {
    if (_activeScene > 0) {
        SceneResult res = _tracker.finalize();
        if (_activeScene == 6 && _s06AllocCount > 0) {
            char b[128];
            snprintf(b, sizeof(b), "alloc_avg=%.1fms alloc_max=%.1fms n=%d",
                     _s06AllocSumMs / _s06AllocCount, _s06AllocMaxMs, _s06AllocCount);
            res.extra_notes = b;
        } else if (_activeScene == 9 && _touchBench && _touchBench.touchSamples > 0) {
            char b[128];
            snprintf(b, sizeof(b), "touch_hz=%.1f lag=%.1fms maxGap=%.1fms gaps12=%d",
                     _touchBench.sumTouchHz / _touchBench.touchSamples,
                     _touchBench.sumTouchLagMs / _touchBench.touchSamples,
                     _touchBench.maxTouchGapMs, _touchBench.inputGapsOver12ms);
            res.extra_notes = b;
        }
        _results.push_back(res);

        NSString* titleStr = [NSString stringWithUTF8String:res.title.c_str()] ?: @"";
        NSString* line = [NSString stringWithFormat:
                          @"[%s] %s (%@): FPS=%.1f P50=%.1f P99=%.1f Max=%.1fms | Hitch=%.1fms/s (>10:%d >16:%d >33:%d) | 归因(CPU:%d GPU:%d 合成:%d) | %.2fW %.1f°C %s %s\n",
                          res.grade.c_str(), res.scene_id.c_str(), titleStr,
                          res.fps, res.p50_ms, res.p99_ms, res.max_ms,
                          res.hitch_rate_ms_per_s, res.h10, res.h16, res.h33,
                          res.cause_app_cpu, res.cause_gpu_wait, res.cause_compositor,
                          res.avg_watts, res.end_temp_c,
                          res.top_offender.c_str(), res.extra_notes.c_str()];
        [self appendReport:line];
        perf_log([NSString stringWithFormat:
                  @"SCENE-DONE id=%s grade=%s fps=%.1f p50=%.1f p95=%.1f p99=%.1f max=%.1f hitch_ms_s=%.1f h10=%d h16=%d h33=%d h80=%d app_cpu=%d gpu_wait=%d comp=%d avg_rl=%.1f max_rl=%.1f avg_W=%.2f peak_W=%.2f temp=%.1fC cpu=%.0f%% top=%s notes=%s",
                  res.scene_id.c_str(), res.grade.c_str(), res.fps, res.p50_ms, res.p95_ms, res.p99_ms, res.max_ms,
                  res.hitch_rate_ms_per_s, res.h10, res.h16, res.h33, res.h80,
                  res.cause_app_cpu, res.cause_gpu_wait, res.cause_compositor,
                  res.avg_rl_ms, res.max_rl_ms, res.avg_watts, res.peak_watts, res.end_temp_c,
                  res.avg_cpu_pct, res.top_offender.c_str(), res.extra_notes.c_str()]);
    }
    _activeScene = 0;
    [self clearStage];
}

- (void)startScene:(int)sceneId duration:(double)dur {
    [self clearStage];
    _activeScene = sceneId;
    _sceneDuration = dur;
    _sceneStartTime = now_sec();
    _frameCounter = 0;

    static const char* kIds[] = {"", "S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S09", "S10"};
    static const char* kNames[] = {
        "",
        "120Hz复杂信息流滚动",
        "多层毛玻璃/液态玻璃滑动",
        "控制中心动态可变模糊下拉",
        "离屏渲染/无Path阴影/3D卡片风暴",
        "CJK/Emoji/SF冷字形光栅化",
        "全屏1200x2670与1202x2672大图分配",
        "UIKit Push/Pop与Sheet转场",
        "Metal冷编译与1024线程屏障",
        "触控延迟与跟手交互",
        "持续混合负载发热与降频曲线"
    };
    _tracker.reset(kIds[sceneId], kNames[sceneId]);
    NSString* scTitle = [NSString stringWithUTF8String:kNames[sceneId]] ?: @"";
    perf_log([NSString stringWithFormat:@"SCENE-START id=%s title=%@ dur=%.0fs", kIds[sceneId], scTitle, dur]);

    const CGRect B = _stageView.bounds;

    if (sceneId == 1) {
        // S01: Rich 120Hz feed scroll
        _feedHelper = [PerfFeedHelper new];
        NSMutableArray* imgs = [NSMutableArray array];
        for (uint32_t i = 0; i < 8; ++i) {
            UIImage* im = make_procedural_image(96, 96, i + 1);
            if (im) [imgs addObject:im];
        }
        _feedHelper.thumbs = imgs;
        _feedHelper.dynamicShadows = NO;
        _feedTable = [[UITableView alloc] initWithFrame:B style:UITableViewStylePlain];
        _feedTable.backgroundColor = UIColor.clearColor;
        _feedTable.separatorStyle = UITableViewCellSeparatorStyleNone;
        _feedTable.dataSource = _feedHelper;
        _feedTable.delegate = _feedHelper;
        [_stageView addSubview:_feedTable];
    } else if (sceneId == 2) {
        // S02: Multi-layer live blur & Liquid Glass sliding over vibrant moving stripes
        [self buildVibrantAnimatedBackdropIn:_stageView];
        NSArray<NSNumber*>* styles = @[
            @(UIBlurEffectStyleSystemUltraThinMaterial),
            @(UIBlurEffectStyleSystemThinMaterial),
            @(UIBlurEffectStyleSystemMaterial),
            @(UIBlurEffectStyleSystemThickMaterial),
            @(UIBlurEffectStyleLight),
            @(UIBlurEffectStyleDark),
        ];
        for (int i = 0; i < 6; ++i) {
            UIVisualEffect* eff = [UIBlurEffect effectWithStyle:(UIBlurEffectStyle)[styles[i] integerValue]];
            // Test iOS 26/27 UIGlassEffect on card #5 if present!
            if (i == 5) {
                Class glassCls = NSClassFromString(@"UIGlassEffect");
                if (glassCls && [glassCls respondsToSelector:@selector(effectWithStyle:)]) {
                    typedef id (*GlassFn)(id, SEL, NSInteger);
                    id g = ((GlassFn)[glassCls methodForSelector:@selector(effectWithStyle:)])(glassCls, @selector(effectWithStyle:), 0);
                    if (g) eff = (UIVisualEffect*)g;
                }
            }
            UIVisualEffectView* ve = [[UIVisualEffectView alloc] initWithEffect:eff];
            ve.frame = CGRectMake(14 + (i % 3) * (B.size.width * 0.30), 20 + (i / 3) * (B.size.height * 0.42),
                                  B.size.width * 0.36, B.size.height * 0.38);
            ve.layer.cornerRadius = 22;
            ve.clipsToBounds = YES;
            ve.layer.borderColor = [UIColor colorWithWhite:1.0 alpha:0.35].CGColor;
            ve.layer.borderWidth = 1.0;
            UILabel* tag = [[UILabel alloc] initWithFrame:ve.bounds];
            tag.textAlignment = NSTextAlignmentCenter;
            tag.font = [UIFont systemFontOfSize:13 weight:UIFontWeightBold];
            tag.textColor = UIColor.whiteColor;
            tag.text = (i == 5) ? @"Liquid Glass" : [NSString stringWithFormat:@"Blur #%d", i + 1];
            [ve.contentView addSubview:tag];
            [_stageView addSubview:ve];
            [_animViews addObject:ve];
        }
    } else if (sceneId == 3) {
        // S03: Control Center / Notification Center dynamic variable-blur pull
        [self buildVibrantAnimatedBackdropIn:_stageView];
        Class bdCls = NSClassFromString(@"CABackdropLayer");
        Class filtCls = NSClassFromString(@"CAFilter");
        if (bdCls && filtCls) {
            CALayer* bd = [bdCls layer];
            bd.frame = B;
            id blurF = [filtCls performSelector:@selector(filterWithType:) withObject:@"gaussianBlur"];
            if (blurF) {
                [blurF setValue:@(0.0) forKey:@"inputRadius"];
                [blurF setValue:@(YES) forKey:@"inputNormalizeEdges"];
                bd.filters = @[blurF];
            }
            [_stageView.layer addSublayer:bd];
            _dynamicBackdropLayer = bd;
        }
        // Control Center style tile grid sliding down with spring scale
        _dynamicSheetView = [[UIView alloc] initWithFrame:B];
        _dynamicSheetView.backgroundColor = [UIColor colorWithWhite:0.0 alpha:0.18];
        for (int i = 0; i < 8; ++i) {
            UIVisualEffectView* tile = [[UIVisualEffectView alloc] initWithEffect:[UIBlurEffect effectWithStyle:UIBlurEffectStyleSystemThinMaterialDark]];
            CGFloat tw = (B.size.width - 42) * 0.25;
            CGFloat th = 68;
            tile.frame = CGRectMake(12 + (i % 4) * (tw + 6), 28 + (i / 4) * (th + 10), tw, th);
            tile.layer.cornerRadius = 18;
            tile.clipsToBounds = YES;
            [_dynamicSheetView addSubview:tile];
            [_animViews addObject:tile];
        }
        [_stageView addSubview:_dynamicSheetView];
    } else if (sceneId == 4) {
        // S04: Offscreen rendering + dynamic shadow (NO shadowPath!) + 32 3D perspective cards
        for (int i = 0; i < 32; ++i) {
            UIView* card = [[UIView alloc] initWithFrame:CGRectMake(0, 0, 128, 168)];
            card.center = CGPointMake(B.size.width * 0.5, B.size.height * 0.5);
            card.backgroundColor = [UIColor colorWithHue:(i / 32.0) saturation:0.78 brightness:0.85 alpha:0.86];
            card.layer.cornerRadius = 18;
            // Deliberately omit shadowPath to trigger CoreAnimation offscreen shadow pass!
            card.layer.shadowColor = UIColor.blackColor.CGColor;
            card.layer.shadowOpacity = 0.55f;
            card.layer.shadowRadius = 10.0f;
            card.layer.shadowOffset = CGSizeMake(0, 6);
            if ((i % 4) == 0) {
                // CAShapeLayer mask forces offscreen mask render target!
                CAShapeLayer* mask = [CAShapeLayer layer];
                mask.path = [UIBezierPath bezierPathWithRoundedRect:card.bounds cornerRadius:24].CGPath;
                card.layer.mask = mask;
            }
            UILabel* lbl = [[UILabel alloc] initWithFrame:CGRectInset(card.bounds, 8, 8)];
            lbl.textColor = UIColor.whiteColor;
            lbl.font = [UIFont systemFontOfSize:14 weight:UIFontWeightHeavy];
            lbl.text = [NSString stringWithFormat:@"3D #%d\nOffscreen", i + 1];
            lbl.numberOfLines = 2;
            [card addSubview:lbl];
            [_stageView addSubview:card];
            [_animViews addObject:card];
        }
    } else if (sceneId == 5) {
        // S05: CJK + Emoji + SF Symbols Cold Glyph Rasterization Storm
        for (int r = 0; r < 10; ++r) {
            UILabel* l = [[UILabel alloc] initWithFrame:CGRectMake(8, 6 + r * (B.size.height / 10.0), B.size.width - 16, B.size.height / 10.0 - 2)];
            l.textColor = UIColor.whiteColor;
            l.adjustsFontSizeToFitWidth = NO;
            [_stageView addSubview:l];
            [_glyphLabels addObject:l];
        }
    } else if (sceneId == 6) {
        // S06: Full-screen 1200x2670 & odd 1202x2672 IOSurface + Metal texture + CGImage churn
        _s06AllocSumMs = 0.0; _s06AllocMaxMs = 0.0; _s06AllocCount = 0;
        [self ensureMetalPipelines];
        UIImageView* iv = [[UIImageView alloc] initWithFrame:B];
        iv.contentMode = UIViewContentModeScaleAspectFill;
        [_stageView addSubview:iv];
        [_animViews addObject:iv];
        UILabel* note = [[UILabel alloc] initWithFrame:CGRectMake(12, 12, B.size.width - 24, 54)];
        note.numberOfLines = 2;
        note.font = [UIFont monospacedSystemFontOfSize:12 weight:UIFontWeightBold];
        note.textColor = UIColor.yellowColor;
        note.backgroundColor = [UIColor colorWithWhite:0 alpha:0.55];
        note.text = @" 正在压力分配/渲染/释放 1200x2670 & 1202x2672 IOSurface + UBWC 纹理 + 大图解码...";
        [_stageView addSubview:note];
    } else if (sceneId == 7) {
        // S07: UIKit Push/Pop & Sheet Transition Stress
        UIViewController* root = [UIViewController new];
        root.title = @"设置根页面 (S07)";
        root.view.backgroundColor = [UIColor colorWithRed:0.10 green:0.12 blue:0.18 alpha:1.0];
        UIVisualEffectView* card = [[UIVisualEffectView alloc] initWithEffect:[UIBlurEffect effectWithStyle:UIBlurEffectStyleSystemMaterialDark]];
        card.frame = CGRectMake(16, 70, B.size.width - 32, 140);
        card.layer.cornerRadius = 16; card.clipsToBounds = YES;
        [root.view addSubview:card];
        _subNav = [[UINavigationController alloc] initWithRootViewController:root];
        [self addChildViewController:_subNav];
        _subNav.view.frame = B;
        [_stageView addSubview:_subNav.view];
        [_subNav didMoveToParentViewController:self];
        _s07Phase = 0;
        _s07LastSwitch = now_sec();
    } else if (sceneId == 8) {
        // S08: Cold Metal pipeline compilation (rpipe/cpipe) + 1024-thread compute + CAMetalLayer 120Hz
        [self ensureMetalPipelines];
        _metalLayer = [CAMetalLayer layer];
        _metalLayer.device = _mtlDev;
        _metalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        _metalLayer.framebufferOnly = YES;
        _metalLayer.frame = B;
        _metalLayer.drawableSize = CGSizeMake(B.size.width * UIScreen.mainScreen.scale,
                                              B.size.height * UIScreen.mainScreen.scale);
        [_stageView.layer addSublayer:_metalLayer];
        // Immediately benchmark cold pipeline specializations (measures real rpipe/cpipe freeze!)
        [self runColdPipelineBench];
    } else if (sceneId == 9) {
        // S09: Interactive Touch-to-Photon & HID Cadence Bench
        _touchBench = [[TouchBenchView alloc] initWithFrame:B];
        [_stageView addSubview:_touchBench];
    } else if (sceneId == 10) {
        // S10: Sustained Mixed Thermal & DVFS Throttle Ramp (Metal + Live Glass + Scrolling Cards!)
        [self ensureMetalPipelines];
        _metalLayer = [CAMetalLayer layer];
        _metalLayer.device = _mtlDev;
        _metalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        _metalLayer.framebufferOnly = YES;
        _metalLayer.frame = B;
        _metalLayer.drawableSize = CGSizeMake(B.size.width * UIScreen.mainScreen.scale,
                                              B.size.height * UIScreen.mainScreen.scale);
        [_stageView.layer addSublayer:_metalLayer];
        for (int i = 0; i < 4; ++i) {
            UIVisualEffectView* ve = [[UIVisualEffectView alloc] initWithEffect:[UIBlurEffect effectWithStyle:UIBlurEffectStyleSystemMaterial]];
            ve.frame = CGRectMake(14 + (i % 2) * (B.size.width * 0.45), 18 + (i / 2) * (B.size.height * 0.45),
                                  B.size.width * 0.44, B.size.height * 0.38);
            ve.layer.cornerRadius = 20; ve.clipsToBounds = YES;
            [_stageView addSubview:ve];
            [_animViews addObject:ve];
        }
    }
}

- (void)buildVibrantAnimatedBackdropIn:(UIView*)host {
    const CGRect B = host.bounds;
    CAGradientLayer* gl = [CAGradientLayer layer];
    gl.frame = B;
    gl.colors = @[
        (id)[UIColor colorWithRed:0.95 green:0.20 blue:0.35 alpha:1.0].CGColor,
        (id)[UIColor colorWithRed:0.98 green:0.70 blue:0.12 alpha:1.0].CGColor,
        (id)[UIColor colorWithRed:0.10 green:0.85 blue:0.45 alpha:1.0].CGColor,
        (id)[UIColor colorWithRed:0.12 green:0.55 blue:0.98 alpha:1.0].CGColor,
        (id)[UIColor colorWithRed:0.75 green:0.22 blue:0.95 alpha:1.0].CGColor,
    ];
    gl.startPoint = CGPointMake(0, 0);
    gl.endPoint = CGPointMake(1, 1);
    [host.layer addSublayer:gl];
    // High-contrast moving bars behind the glass so blur quality & 120Hz motion are unmistakably visible
    for (int i = 0; i < 6; ++i) {
        UIView* bar = [[UIView alloc] initWithFrame:CGRectMake(0, i * 52, B.size.width, 22)];
        bar.backgroundColor = (i % 2 == 0) ? [UIColor colorWithWhite:1.0 alpha:0.78] : [UIColor colorWithRed:0.05 green:0.05 blue:0.10 alpha:0.82];
        bar.tag = 900 + i;
        [host addSubview:bar];
    }
}

- (void)runColdPipelineBench {
    if (!_mtlDev || !_mtlLib) return;
    id<MTLFunction> vs = [_mtlLib newFunctionWithName:@"perf_vs_fullscreen"];
    double maxCompileMs = 0.0, sumCompileMs = 0.0;
    int compiled = 0;
    for (uint32_t style = 1; style <= 4; ++style) {
        double t0 = now_sec();
        MTLFunctionConstantValues* fcv = [MTLFunctionConstantValues new];
        [fcv setConstantValue:&style type:MTLDataTypeUInt atIndex:0];
        NSError* e = nil;
        id<MTLFunction> fs = [_mtlLib newFunctionWithName:@"perf_fs_specialized" constantValues:fcv error:&e];
        if (vs && fs) {
            MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = vs;
            d.fragmentFunction = fs;
            d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
            id<MTLRenderPipelineState> p = [_mtlDev newRenderPipelineStateWithDescriptor:d error:&e];
            (void)p;
        }
        double dt = (now_sec() - t0) * 1000.0;
        maxCompileMs = std::max(maxCompileMs, dt);
        sumCompileMs += dt;
        ++compiled;
    }
    // Also time compute pipeline compile (16x16 & 32x32=1024 barrier)
    for (NSString* cname in @[@"perf_cs_blur16", @"perf_cs_copy_1024"]) {
        double t0 = now_sec();
        id<MTLFunction> fn = [_mtlLib newFunctionWithName:cname];
        NSError* e = nil;
        id<MTLComputePipelineState> cp = fn ? [_mtlDev newComputePipelineStateWithFunction:fn error:&e] : nil;
        double dt = (now_sec() - t0) * 1000.0;
        maxCompileMs = std::max(maxCompileMs, dt);
        sumCompileMs += dt;
        ++compiled;
        if (cp) {
            perf_log([NSString stringWithFormat:@"COLD-CPIPE name=%@ ms=%.1f maxTG=%lu",
                      cname, dt, (unsigned long)cp.maxTotalThreadsPerThreadgroup]);
        }
    }
    char note[128];
    snprintf(note, sizeof(note), "cold_pipe_n=%d avg=%.1fms max=%.1fms", compiled, sumCompileMs / std::max(1, compiled), maxCompileMs);
    _tracker.extra_notes = note;
}

// ============================================================================
// 10. Per-Frame 120Hz Driver (CADisplayLink)
// ============================================================================
- (void)onDisplayLink:(CADisplayLink*)link {
    if (_activeScene == 0) return;
    _tracker.on_display_link(link.timestamp, _telem.latest());
    ++_frameCounter;
    const double elapsed = now_sec() - _sceneStartTime;
    const CGRect B = _stageView.bounds;

    switch (_activeScene) {
        case 1: { // 120Hz inertial list scroll
            if (_feedTable) {
                CGFloat maxY = std::max<CGFloat>(1.0, _feedTable.contentSize.height - B.size.height);
                CGFloat pos = (0.5 - 0.5 * std::cos(elapsed * 2.4)) * maxY;
                _feedTable.contentOffset = CGPointMake(0, pos);
            }
            break;
        }
        case 2: { // Multi-layer live blur & Liquid Glass slide
            for (UIView* v in _stageView.subviews) {
                if (v.tag >= 900 && v.tag < 910) {
                    int idx = (int)(v.tag - 900);
                    CGRect f = v.frame;
                    f.origin.y = std::fmod(idx * 55.0 + elapsed * 140.0, B.size.height + 40.0) - 20.0;
                    v.frame = f;
                }
            }
            for (int i = 0; i < (int)_animViews.count; ++i) {
                UIView* ve = _animViews[i];
                CGFloat ph = elapsed * (1.8 + 0.35 * i) + i * 1.1;
                CGFloat dx = 22.0 * std::sin(ph);
                CGFloat dy = 16.0 * std::cos(ph * 0.85);
                CGFloat sc = 0.92 + 0.12 * std::sin(ph * 1.3);
                ve.transform = CGAffineTransformScale(CGAffineTransformMakeTranslation(dx, dy), sc, sc);
            }
            break;
        }
        case 3: { // Control Center dynamic variable-blur pull
            double p = 0.5 - 0.5 * std::cos(elapsed * 2.2); // smooth 0 -> 1 -> 0 pull
            if (_dynamicBackdropLayer) {
                [_dynamicBackdropLayer setValue:@(p * 28.0) forKeyPath:@"filters.gaussianBlur.inputRadius"];
            }
            if (_dynamicSheetView) {
                _dynamicSheetView.alpha = 0.25 + 0.75 * p;
                _dynamicSheetView.transform = CGAffineTransformMakeTranslation(0, (1.0 - p) * -45.0);
                for (int i = 0; i < (int)_animViews.count; ++i) {
                    CGFloat sc = 0.80 + 0.20 * p;
                    _animViews[i].transform = CGAffineTransformMakeScale(sc, sc);
                }
            }
            break;
        }
        case 4: { // 32-card 3D perspective + offscreen shadow storm
            for (int i = 0; i < (int)_animViews.count; ++i) {
                UIView* card = _animViews[i];
                double ang = elapsed * 1.6 + i * (2.0 * M_PI / 32.0);
                CATransform3D t = CATransform3DIdentity;
                t.m34 = -1.0 / 600.0;
                t = CATransform3DTranslate(t, std::cos(ang) * (B.size.width * 0.34),
                                           std::sin(ang * 1.3) * (B.size.height * 0.30),
                                           std::sin(ang) * 90.0);
                t = CATransform3DRotate(t, ang * 0.8, 0.3, 1.0, 0.2);
                card.layer.transform = t;
            }
            break;
        }
        case 5: { // CJK + Emoji + SF Symbols Cold Glyph Rasterization Storm
            if ((_frameCounter % 2) == 0) {
                static const wchar_t kBaseCjk = 0x4E00;
                static NSArray<NSString*>* kEmojis = @[@"🔥",@"🚀",@"⚡",@"🎯",@"🌈",@"🧊",@"📱",@"🎨",@"💎",@"🧠",@"🌊",@"🎵",@"🏆",@"🍀",@"🦊",@"🐉"];
                for (int r = 0; r < (int)_glyphLabels.count; ++r) {
                    NSMutableString* s = [NSMutableString stringWithCapacity:48];
                    uint32_t seed = static_cast<uint32_t>(_frameCounter * 17 + r * 31);
                    for (int k = 0; k < 14; ++k) {
                        unichar ch = static_cast<unichar>(kBaseCjk + ((seed + k * 97) % 18000));
                        [s appendFormat:@"%C", ch];
                    }
                    [s appendString:kEmojis[seed % kEmojis.count]];
                    [s appendString:kEmojis[(seed + 5) % kEmojis.count]];
                    UILabel* l = _glyphLabels[r];
                    l.font = [UIFont systemFontOfSize:(13.0 + ((_frameCounter + r) % 11)) weight:UIFontWeightMedium];
                    l.text = s;
                }
            }
            break;
        }
        case 6: { // Full-screen 1200x2670 & odd 1202x2672 IOSurface + Metal + CGImage decode churn
            if ((_frameCounter % 12) == 1 && _mtlDev && _mtlQueue) {
                double t0 = now_sec();
                const BOOL oddTrap = ((_frameCounter / 12) % 2 == 1);
                const int iw = oddTrap ? 1202 : 1200;
                const int ih = oddTrap ? 2672 : 2670;
                // 1. IOSurface (or Private Metal texture fallback if System Policy denies IOSurfaceRoot)
                MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                              width:iw height:ih mipmapped:NO];
                td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                IOSurfaceRef surf = nullptr;
                id<MTLTexture> tex = nil;
                if (!_iosurfaceDenied) {
                    NSDictionary* surfProps = @{
                        (__bridge NSString*)kIOSurfaceWidth: @(iw),
                        (__bridge NSString*)kIOSurfaceHeight: @(ih),
                        (__bridge NSString*)kIOSurfaceBytesPerElement: @(4),
                        (__bridge NSString*)kIOSurfacePixelFormat: @(0x42475241), // 'BGRA'
                    };
                    surf = IOSurfaceCreate((__bridge CFDictionaryRef)surfProps);
                    if (surf) {
                        tex = [_mtlDev newTextureWithDescriptor:td iosurface:surf plane:0];
                    } else {
                        _iosurfaceDenied = YES;
                    }
                }
                if (!tex) {
                    td.storageMode = MTLStorageModePrivate;
                    tex = [_mtlDev newTextureWithDescriptor:td];
                }
                if (tex && _mtlGradPipe) {
                    id<MTLCommandBuffer> cb = [_mtlQueue commandBuffer];
                    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    rp.colorAttachments[0].texture = tex;
                    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                    id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                    [re setRenderPipelineState:_mtlGradPipe];
                    PerfUniforms u{(float)elapsed, 2.0f, 1.0f, 0.0f, {1,1,1,1}};
                    [re setFragmentBytes:&u length:sizeof(u) atIndex:0];
                    [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    [re endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
                if (surf) CFRelease(surf);
                // 2. Fresh 600x400 procedural CGImage upload into UIImageView
                if (_animViews.count > 0 && [_animViews[0] isKindOfClass:[UIImageView class]]) {
                    ((UIImageView*)_animViews[0]).image = make_procedural_image(600, 400, (uint32_t)_frameCounter);
                }
                double ms = (now_sec() - t0) * 1000.0;
                _tracker.pending_gpu_wait_ms += ms;
                _s06AllocSumMs += ms;
                _s06AllocMaxMs = std::max(_s06AllocMaxMs, ms);
                ++_s06AllocCount;
                perf_log([NSString stringWithFormat:@"S06-CHURN dim=%dx%d ms=%.1f", iw, ih, ms]);
            }
            break;
        }
        case 7: { // UIKit Push/Pop & Sheet Transition Stress
            if (_subNav && (now_sec() - _s07LastSwitch) >= 0.85) {
                _s07LastSwitch = now_sec();
                ++_s07Phase;
                if ((_s07Phase % 2) == 1) {
                    UIViewController* child = [UIViewController new];
                    child.title = [NSString stringWithFormat:@"子页面 #%d", _s07Phase];
                    child.view.backgroundColor = [UIColor colorWithHue:((_s07Phase * 37) % 100) / 100.0 saturation:0.55 brightness:0.25 alpha:1.0];
                    UIVisualEffectView* ve = [[UIVisualEffectView alloc] initWithEffect:[UIBlurEffect effectWithStyle:UIBlurEffectStyleSystemUltraThinMaterialDark]];
                    ve.frame = CGRectMake(16, 70, B.size.width - 32, 160);
                    ve.layer.cornerRadius = 18; ve.clipsToBounds = YES;
                    [child.view addSubview:ve];
                    [_subNav pushViewController:child animated:YES];
                } else {
                    [_subNav popViewControllerAnimated:YES];
                }
            }
            break;
        }
        case 8:
        case 10: { // Metal 120Hz render + 1024-thread compute + Glass overlay
            if (_mtlQueue && _mtlGradPipe && _mtlGlassPipe && _mtlScratchTex && _mtlScratchOut) {
                double tg0 = now_sec();
                id<CAMetalDrawable> drawable = (!_metalDrawableDenied && _metalLayer) ? [_metalLayer nextDrawable] : nil;
                id<MTLTexture> targetTex = drawable ? drawable.texture : nil;
                if (!targetTex) {
                    _metalDrawableDenied = YES;
                    if (!_mtlOffscreenOut && _mtlDev) {
                        MTLTextureDescriptor* otd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                                       width:1110 height:981 mipmapped:NO];
                        otd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                        otd.storageMode = MTLStorageModePrivate;
                        _mtlOffscreenOut = [_mtlDev newTextureWithDescriptor:otd];
                    }
                    targetTex = _mtlOffscreenOut;
                }
                if (targetTex) {
                    id<MTLCommandBuffer> cb = [_mtlQueue commandBuffer];
                    PerfUniforms u{(float)elapsed, 3.5f, (float)(B.size.width / std::max<CGFloat>(1.0, B.size.height)), 0.0f, {0.95f, 0.95f, 1.0f, 1.0f}};
                    // Pass 1: render vibrant pattern into scratch texture
                    {
                        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
                        rp.colorAttachments[0].texture = _mtlScratchTex;
                        rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                        [re setRenderPipelineState:_mtlGradPipe];
                        [re setFragmentBytes:&u length:sizeof(u) atIndex:0];
                        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        [re endEncoding];
                    }
                    // Pass 2: 32x32=1024-thread barrier compute pass
                    if (_mtlCs1024Pipe) {
                        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                        [ce setComputePipelineState:_mtlCs1024Pipe];
                        [ce setTexture:_mtlScratchTex atIndex:0];
                        [ce setTexture:_mtlScratchOut atIndex:1];
                        [ce dispatchThreadgroups:MTLSizeMake(384 / 32, 384 / 32, 1)
                           threadsPerThreadgroup:MTLSizeMake(32, 32, 1)];
                        [ce endEncoding];
                    }
                    // Pass 3: Glass refraction lens pass to CAMetalLayer drawable (or offscreen RT fallback)
                    {
                        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
                        rp.colorAttachments[0].texture = targetTex;
                        rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                        [re setRenderPipelineState:_mtlGlassPipe];
                        [re setFragmentTexture:(_mtlCs1024Pipe ? _mtlScratchOut : _mtlScratchTex) atIndex:0];
                        [re setFragmentSamplerState:_mtlLinSmp atIndex:0];
                        [re setFragmentBytes:&u length:sizeof(u) atIndex:0];
                        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        [re endEncoding];
                    }
                    if (drawable) [cb presentDrawable:drawable];
                    [cb commit];
                    _tracker.pending_gpu_wait_ms += (now_sec() - tg0) * 1000.0;
                }
            }
            if (_activeScene == 10) {
                for (int i = 0; i < (int)_animViews.count; ++i) {
                    CGFloat ph = elapsed * 2.1 + i * 1.4;
                    _animViews[i].transform = CGAffineTransformMakeTranslation(18.0 * std::sin(ph), 14.0 * std::cos(ph));
                }
            }
            break;
        }
        case 9: { // Touch bench: animate puck if user isn't currently touching
            if (_touchBench && _touchBench.touchSamples == 0) {
                CGFloat cx = B.size.width * 0.5 + B.size.width * 0.32 * std::sin(elapsed * 3.0);
                CGFloat cy = B.size.height * 0.58 + B.size.height * 0.25 * std::cos(elapsed * 2.3);
                _touchBench.puckView.center = CGPointMake(cx, cy);
            }
            break;
        }
        default: break;
    }

    // Check scene completion
    if (elapsed >= _sceneDuration) {
        int finished = _activeScene;
        [self stopActiveScene];
        if (_autoSuiteRunning) {
            if (finished < 10) {
                double nextDur = (finished + 1 == 10) ? 20.0 : ((finished + 1 == 9) ? 4.0 : 5.5);
                [self startScene:(finished + 1) duration:nextDur];
            } else {
                _autoSuiteRunning = NO;
                [self finishSuiteAndWriteReport];
            }
        } else if (finished == 10) {
            [self writeJsonReport];
        }
    }
}

// ============================================================================
// 11. Final Summary Diagnosis & JSON Report Export
// ============================================================================
- (void)appendReport:(NSString*)text {
    _reportView.text = [_reportView.text stringByAppendingString:text];
    if (_reportView.text.length > 0) {
        [_reportView scrollRangeToVisible:NSMakeRange(_reportView.text.length - 1, 1)];
    }
}

- (void)finishSuiteAndWriteReport {
    int passN = 0, warnN = 0, failN = 0;
    int totAppCpu = 0, totGpuWait = 0, totComp = 0;
    double peakW = 0.0, peakT = 0.0;
    for (const auto& r : _results) {
        if (r.grade == "PASS") ++passN;
        else if (r.grade == "WARN") ++warnN;
        else ++failN;
        totAppCpu += r.cause_app_cpu;
        totGpuWait += r.cause_gpu_wait;
        totComp += r.cause_compositor;
        peakW = std::max(peakW, r.peak_watts);
        peakT = std::max(peakT, r.end_temp_c);
    }
    NSString* summary = [NSString stringWithFormat:
                         @"\n================ 全场景体检总结 ================\n"
                         @"结果: PASS=%d  WARN=%d  FAIL=%d\n"
                         @"总卡顿归因: App主线程=%d | GPU/分配等待=%d | 合成器/VSync=%d\n"
                         @"峰值功耗: %.2fW | 最高电池温度: %.1f°C\n"
                         @"报告已写入 Documents/snapmetal_perf_report.json 与 /tmp/snapmetal_perf_report.json\n",
                         passN, warnN, failN, totAppCpu, totGpuWait, totComp, peakW, peakT];
    [self appendReport:summary];
    perf_log([NSString stringWithFormat:
              @"SUITE-DONE pass=%d warn=%d fail=%d app_cpu=%d gpu_wait=%d comp=%d peak_W=%.2f peak_T=%.1fC",
              passN, warnN, failN, totAppCpu, totGpuWait, totComp, peakW, peakT]);
    [self writeJsonReport];
}

- (void)writeJsonReport {
    NSMutableArray* scArr = [NSMutableArray array];
    for (const auto& r : _results) {
        [scArr addObject:@{
            @"id": @(r.scene_id.c_str()),
            @"title": @(r.title.c_str()),
            @"grade": @(r.grade.c_str()),
            @"fps": @(r.fps),
            @"p50_ms": @(r.p50_ms),
            @"p95_ms": @(r.p95_ms),
            @"p99_ms": @(r.p99_ms),
            @"max_ms": @(r.max_ms),
            @"hitch_ms_per_s": @(r.hitch_rate_ms_per_s),
            @"h10": @(r.h10), @"h16": @(r.h16), @"h33": @(r.h33), @"h80": @(r.h80),
            @"cause_app_cpu": @(r.cause_app_cpu),
            @"cause_gpu_wait": @(r.cause_gpu_wait),
            @"cause_compositor": @(r.cause_compositor),
            @"avg_rl_ms": @(r.avg_rl_ms),
            @"max_rl_ms": @(r.max_rl_ms),
            @"avg_watts": @(r.avg_watts),
            @"peak_watts": @(r.peak_watts),
            @"end_temp_c": @(r.end_temp_c),
            @"avg_cpu_pct": @(r.avg_cpu_pct),
            @"top_offender": @(r.top_offender.c_str()),
            @"extra_notes": @(r.extra_notes.c_str()),
        }];
    }
    NSMutableArray* tlArr = [NSMutableArray array];
    for (const auto& l : _thermalTimeline) [tlArr addObject:@(l.c_str())];
    NSDictionary* root = @{
        @"app": @"SnapMetalPerf",
        @"version": @"1.0",
        @"device": @"Xiaomi 14 (houji, SM8650, Adreno 750, iOS 27)",
        @"scenes": scArr,
        @"thermal_timeline": tlArr,
    };
    NSError* err = nil;
    NSData* data = [NSJSONSerialization dataWithJSONObject:root options:NSJSONWritingPrettyPrinted error:&err];
    if (data) {
        [data writeToFile:@"/tmp/snapmetal_perf_report.json" atomically:YES];
        NSArray<NSString*>* docs = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES);
        if (docs.count > 0) {
            [data writeToFile:[docs[0] stringByAppendingPathComponent:@"snapmetal_perf_report.json"] atomically:YES];
        }
    }
}

@end

// ============================================================================
// 12. Scene & App Delegates
// ============================================================================
@interface PerfSceneDelegate : UIResponder <UIWindowSceneDelegate>
@property (nonatomic, strong) UIWindow* window;
@end

@implementation PerfSceneDelegate
- (void)scene:(UIScene*)scene willConnectToSession:(UISceneSession*)session options:(UISceneConnectionOptions*)opts {
    if (![scene isKindOfClass:[UIWindowScene class]]) return;
    UIWindowScene* ws = (UIWindowScene*)scene;
    _window = [[UIWindow alloc] initWithWindowScene:ws];
    _window.rootViewController = [PerfMainVC new];
    [_window makeKeyAndVisible];
}
@end

@interface PerfAppDelegate : UIResponder <UIApplicationDelegate>
@end

@implementation PerfAppDelegate
- (UISceneConfiguration*)application:(UIApplication*)application
    configurationForConnectingSceneSession:(UISceneSession*)connectingSceneSession
                                   options:(UISceneConnectionOptions*)options {
    return [[UISceneConfiguration alloc] initWithName:@"Default Configuration" sessionRole:connectingSceneSession.role];
}
@end

int main(int argc, char* argv[]) {
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass([PerfAppDelegate class]));
    }
}
