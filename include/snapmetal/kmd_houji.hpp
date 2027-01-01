#pragma once

#include <atomic>
#include <cstdint>
#include <cstddef>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace snapmetal::kmd {

/// Byte-exact Xiaomi 14 (houji) NativeAdreno KMD ABI v2 wire protocol.
inline constexpr uint32_t kAbiVersion = 2u;
inline constexpr uint32_t kMaxSubmitBuffers = 128u;
inline constexpr uint32_t kOpenType = 0x4147u;
inline constexpr uint32_t kHandoffOpenType = 0x4148u;
inline constexpr uint32_t kHandoffMethodBase = 0x7000u;
inline constexpr uint32_t kHandoffMethodMode = 0x7000u;
inline constexpr uint32_t kHandoffMethodPresent = 0x7001u;
inline constexpr uint32_t kHandoffMethodWaitSwap = 0x7002u;
inline constexpr uint32_t kHandoffMethodCompleteSwap = 0x7003u;
inline constexpr uint32_t kScanoutMemoryType = 0x5343u;
inline constexpr uint32_t kScanoutMapOptions = 0x00000101u; // kIOMapAnywhere | kIOMapInhibitCache
inline constexpr uint32_t kMetadataBytes = 64u;
inline constexpr uint32_t kNoteWords = 30u;
inline constexpr uint32_t kNoteKindStutter = 3u;
inline constexpr uint32_t kNoteCountStutter = 14u;

enum Method : uint32_t {
    kMethodQuery = 1,
    kMethodBoAlloc = 2,
    kMethodBoMap = 3,
    kMethodBoFree = 4,
    kMethodSubmit = 5,
    kMethodWaitFence = 6,
    kMethodGetTimestamp = 7,
    kMethodGetStatus = 8,
    kMethodSetMetadata = 9,
    kMethodGetMetadata = 10,
    kMethodCreateQueue = 11,
    kMethodCloseQueue = 12,
    kMethodBoCpuMap = 13,
    kMethodBoCpuUnmap = 14,
    kMethodGetDeviceInfo = 15,
    kMethodBoImport = 16,
    kMethodSetPriority = 17,
    kMethodNote = 18,
};

enum ParamsFlags : uint32_t {
    kParamsHostImport = 1u,    ///< Matches kernel NativeAdrenoParamsHostImport
    kParamsSubmitBatch = 2u,   ///< Matches kernel NativeAdrenoParamsSubmitBatch
    kParamsMemoryPressure = 4u,
};

enum DeviceFlags : uint32_t {
    kDeviceClientIova = 1u,
    kDeviceCachedCoherent = 2u,
};

struct AbiParams {
    uint32_t abi_version = 0;
    uint32_t input_bits = 0;
    uint32_t output_bits = 0;
    uint32_t flags = 0;
    uint64_t max_bo_bytes = 0;
};

struct AbiBoAlloc {
    uint64_t bytes = 0;
    uint32_t align_log2 = 12;
    uint32_t contiguous = 0;
};

struct AbiBoAllocReply {
    uint64_t handle = 0;
};

struct AbiBoImport {
    uint64_t address = 0;
    uint64_t bytes = 0;
};

struct AbiBoMap {
    uint64_t handle = 0;
    uint64_t iova = 0;
    uint32_t permissions = 0;
    uint32_t writeback = 0;
    uint32_t shareability = 0;
    uint32_t reserved = 0;
};

struct AbiBoMapReply {
    uint64_t iova = 0;
};

struct AbiBoFree {
    uint64_t handle = 0;
};

struct AbiSubmitBuffer {
    uint64_t handle = 0;
    uint64_t iova = 0;
    uint64_t bytes = 0;
};

struct AbiSubmit {
    uint32_t buffer_count = 0;
    uint32_t reserved = 0;
    uint64_t queue = 0;
    uint64_t wait_fence = 0;
    uint64_t wait_timeout_ns = 0;
    AbiSubmitBuffer buffers[kMaxSubmitBuffers]{};
};

struct AbiSubmitReply {
    uint64_t fence = 0;
};

struct AbiWaitFence {
    uint64_t fence = 0;
    uint64_t timeout_ns = 0;
};

struct AbiTimestamp {
    uint64_t ticks = 0;
};

struct AbiStatus {
    uint64_t faults = 0;
    uint64_t suspends = 0;
};

struct GpuPoolStatus {
    uint32_t total_mib = 0;
    uint32_t free_mib = 0;
    bool memory_pressure = false;
};

[[nodiscard]] inline GpuPoolStatus decode_pool_status_from_abi(
    uint32_t device_info_reserved,
    uint32_t params_flags) noexcept {
    GpuPoolStatus st{};
    if (device_info_reserved != 0u) {
        st.total_mib = device_info_reserved >> 16u;
        st.free_mib = device_info_reserved & 0xffffu;
    }
    st.memory_pressure = (params_flags & kParamsMemoryPressure) != 0u;
    return st;
}

struct AbiMetadata {
    uint64_t handle = 0;
    uint32_t bytes = 0;
    uint32_t reserved = 0;
    char text[kMetadataBytes]{};
};

struct AbiQueue {
    uint64_t queue = 0;
};

struct AbiQueueReply {
    uint64_t queue = 0;
};

struct AbiBoCpuMap {
    uint64_t handle = 0;
};

struct AbiBoCpuMapReply {
    uint32_t token = 0;
    uint32_t reserved = 0;
    uint64_t bytes = 0;
};

struct AbiBoCpuUnmap {
    uint64_t handle = 0;
    uint32_t token = 0;
    uint32_t reserved = 0;
};

struct AbiPriority {
    uint32_t foreground = 1;
    uint32_t background = 3;
};

struct AbiNote {
    uint32_t kind = 0;
    uint32_t count = 0;
    uint32_t words[kNoteWords]{};
};

struct AbiDeviceInfo {
    uint32_t chip_id = 0;
    uint32_t gmem_bytes = 0;
    uint64_t gmem_base = 0;
    uint64_t uche_trap_base = 0;
    uint64_t va_start = 0;
    uint64_t va_size = 0;
    uint32_t highest_bank_bit = 0;
    uint32_t ubwc_swizzle = 0;
    uint32_t macrotile_mode = 0;
    uint32_t ubwc_version = 0;
    uint32_t flags = 0;
    uint32_t reserved = 0;
};

static_assert(sizeof(AbiDeviceInfo) == 64);
static_assert(sizeof(AbiParams) == 24);
static_assert(sizeof(AbiBoAlloc) == 16);
static_assert(sizeof(AbiBoMap) == 32);
static_assert(sizeof(AbiBoImport) == 16);
static_assert(sizeof(AbiSubmitBuffer) == 24);
static_assert(sizeof(AbiSubmit) == 32 + 24 * kMaxSubmitBuffers);
static_assert(sizeof(AbiBoCpuMap) == 8);
static_assert(sizeof(AbiBoCpuMapReply) == 16);
static_assert(sizeof(AbiBoCpuUnmap) == 16);
static_assert(sizeof(AbiQueue) == 8);
static_assert(sizeof(AbiQueueReply) == 8);
static_assert(sizeof(AbiMetadata) == 80);
static_assert(sizeof(AbiWaitFence) == 16);
static_assert(sizeof(AbiTimestamp) == 8);
static_assert(sizeof(AbiStatus) == 16);

/// First-fit coalescing GPU virtual-address range allocator for client-selected IOVAs.
class GpuVaAllocator {
public:
    GpuVaAllocator(uint64_t base, uint64_t size) noexcept;

    /// Allocates `size` bytes aligned to `align` (must be power of two >= 4096). Returns 0 on failure.
    [[nodiscard]] uint64_t alloc(uint64_t size, uint64_t align = 4096) noexcept;

    /// Returns a previously allocated [iova, iova + size) range and coalesces adjacent free spans.
    bool free(uint64_t iova, uint64_t size) noexcept;

    [[nodiscard]] uint64_t free_bytes() const noexcept;

private:
    struct Range {
        uint64_t start;
        uint64_t size;
    };
    uint64_t base_ = 0;
    uint64_t total_size_ = 0;
    std::vector<Range> free_list_;
};

/// Abstract KMD transport separating hardware IOKit submission from host unit tests.
class KmdTransport {
public:
    virtual ~KmdTransport() = default;

    virtual bool query(AbiParams* out) = 0;
    virtual bool get_device_info(AbiDeviceInfo* out) = 0;
    virtual bool bo_alloc(const AbiBoAlloc& req, AbiBoAllocReply* out) = 0;
    virtual bool bo_import(const AbiBoImport& req, AbiBoAllocReply* out) = 0;
    virtual bool bo_map(const AbiBoMap& req, AbiBoMapReply* out) = 0;
    virtual bool bo_cpu_map(uint64_t handle,
                            void** out_ptr,
                            uint64_t* out_bytes,
                            uint32_t* out_token) = 0;
    virtual bool bo_cpu_unmap(uint64_t handle, uint32_t token, void* ptr) = 0;
    [[nodiscard]] virtual bool bo_cpu_map_is_cacheable() const noexcept { return false; }
    /// True iff this thread's last successful bo_cpu_map() is known to be Normal memory: the Copyback view
    /// of a single physical range. A multi-range view of KMD pool pages (outside XNU-managed DRAM) faults
    /// page by page as VM_WIMG_IO, i.e. Device memory, whatever cache mode was asked for.
    [[nodiscard]] virtual bool last_bo_cpu_map_normal() const noexcept { return true; }
    virtual bool bo_free(uint64_t handle) = 0;
    virtual bool submit(const AbiSubmit& req, AbiSubmitReply* out) = 0;
    virtual bool wait_fence(const AbiWaitFence& req) = 0;
    virtual bool get_timestamp(AbiTimestamp* out) = 0;
    virtual bool set_priority(uint32_t foreground, uint32_t background) {
        (void)foreground;
        (void)background;
        return true;
    }
    virtual bool note(const AbiNote& req) {
        (void)req;
        return false;
    }
    [[nodiscard]] virtual int32_t last_status() const noexcept { return 0; }
    [[nodiscard]] virtual GpuPoolStatus read_pool_status() const noexcept { return {}; }
};

/// Returns unified-clock monotonic ticks (`mach_absolute_time()` on Darwin, ns steady_clock on host).
[[nodiscard]] uint64_t mach_now_ticks() noexcept;

/// Encodes and emits a `NativeAdrenoNoteStutter` (`kind=3`, `count=14`) event on `kmd`.
bool send_stutter_event(KmdTransport* kmd,
                        uint64_t ts_mach,
                        uint32_t dur_us,
                        uint32_t a,
                        uint32_t b,
                        uint32_t c,
                        uint32_t d,
                        uint8_t layer,
                        uint8_t ev,
                        uint8_t flags,
                        const char* tag) noexcept;

/// Host-side deterministic Adreno 750 mock KMD transport implementing ABI v2 validation
/// and CP_MEM_WRITE PM4 execution into CPU-mapped BO memory.
class MockKmdTransport final : public KmdTransport {
public:
    MockKmdTransport();

    bool query(AbiParams* out) override;
    bool get_device_info(AbiDeviceInfo* out) override;
    bool bo_alloc(const AbiBoAlloc& req, AbiBoAllocReply* out) override;
    bool bo_import(const AbiBoImport& req, AbiBoAllocReply* out) override;
    bool bo_map(const AbiBoMap& req, AbiBoMapReply* out) override;
    bool bo_cpu_map(uint64_t handle,
                    void** out_ptr,
                    uint64_t* out_bytes,
                    uint32_t* out_token) override;
    bool bo_cpu_unmap(uint64_t handle, uint32_t token, void* ptr) override;
    bool bo_free(uint64_t handle) override;
    bool submit(const AbiSubmit& req, AbiSubmitReply* out) override;
    bool wait_fence(const AbiWaitFence& req) override;
    bool get_timestamp(AbiTimestamp* out) override;
    bool note(const AbiNote& req) override;
    [[nodiscard]] GpuPoolStatus read_pool_status() const noexcept override;
    [[nodiscard]] std::vector<AbiNote> mock_notes() const {
        std::lock_guard<std::mutex> lock(mock_mu_);
        return notes_;
    }
    void set_mock_pool_status(uint32_t total_mib,
                              uint32_t free_mib,
                              bool pressure = false) noexcept;

    [[nodiscard]] uint64_t submitted_batches() const noexcept {
        std::lock_guard<std::mutex> lock(mock_mu_);
        return submitted_batches_;
    }
    /// CPU views handed out and not unmapped: how many, and the address space they stand for.
    [[nodiscard]] uint64_t mock_live_cpu_views() const noexcept {
        std::lock_guard<std::mutex> lock(mock_mu_);
        uint64_t n = 0u;
        for (const auto& kv : bos_) n += (kv.second.cpu_token != 0u) ? 1u : 0u;
        return n;
    }
    [[nodiscard]] uint64_t mock_live_cpu_view_bytes() const noexcept {
        std::lock_guard<std::mutex> lock(mock_mu_);
        uint64_t n = 0u;
        for (const auto& kv : bos_) n += (kv.second.cpu_token != 0u) ? kv.second.bytes : 0u;
        return n;
    }
    [[nodiscard]] uint64_t mock_live_bos() const noexcept {
        std::lock_guard<std::mutex> lock(mock_mu_);
        return bos_.size();
    }
    /// Fault injection: the next views are reported as not Normal memory, or cannot be made.
    void set_mock_cpu_map_normal(bool normal) noexcept { mock_cpu_map_normal_ = normal; }
    void set_mock_cpu_map_fail(bool fail) noexcept { mock_cpu_map_fail_ = fail; }
    [[nodiscard]] bool last_bo_cpu_map_normal() const noexcept override { return mock_cpu_map_normal_; }
    [[nodiscard]] uint64_t last_fence() const noexcept {
        std::lock_guard<std::mutex> lock(mock_mu_);
        return next_fence_ - 1u;
    }
    bool mock_read_gpu_va(uint64_t iova, void* out_buf, size_t bytes) const {
        return read_gpu_va(iova, out_buf, bytes);
    }

private:
    struct BoEntry {
        uint64_t bytes = 0;
        uint64_t mapped_iova = 0;
        bool imported = false;
        uint32_t cpu_token = 0;
        std::vector<uint8_t> backing;
    };

    bool write_gpu_va(uint64_t iova, const uint32_t* words, size_t dword_count);
    bool read_gpu_va(uint64_t iova, void* out_buf, size_t bytes) const;
    bool write_gpu_va_bytes(uint64_t iova, const void* src_buf, size_t bytes);
    mutable std::vector<AbiNote> notes_;
    void simulate_a2d_blit(const std::unordered_map<uint16_t, uint32_t>& regs);
    void simulate_compute_dispatch(const std::unordered_map<uint16_t, uint32_t>& regs,
                                   const std::vector<uint32_t>& const_ram);
    void simulate_pm4_ib(const BoEntry& bo, uint64_t ib_iova, uint64_t bytes);

    mutable std::mutex mock_mu_;
    uint64_t next_handle_ = 1u;
    uint64_t next_fence_ = 1u;
    uint64_t timestamp_ticks_ = 1000u;
    uint64_t submitted_batches_ = 0;
    GpuPoolStatus mock_pool_status_{};
    std::atomic<bool> mock_cpu_map_normal_{true};
    std::atomic<bool> mock_cpu_map_fail_{false};
    std::unordered_map<uint64_t, BoEntry> bos_;
};

#ifdef SNAPMETAL_WITH_IOKIT
/// Creates the live Darwin IOKit transport by discovering `IOAcceleratorES` (open_type=0x4147).
std::unique_ptr<KmdTransport> create_iokit_kmd_transport();

/// Creates the live Darwin IOKit transport from an existing `IOService` port passed by CoreAnimation/Metal.
std::unique_ptr<KmdTransport> create_iokit_kmd_transport_from_service(uint32_t service_port);

/// Emits an unmistakable kernel USB-log progress marker (`H27-GPU-MARK`) via open_type `0x4147xxxx`.
void emit_iokit_marker(uint32_t service_port, uint16_t code) noexcept;
#endif

/// Writes one printable text row (row 0..47, up to 94 chars) into the kernel's
/// `native_adreno_metal_rows` ring via `0xC000|row` + `0x8000` marker pairs (`H27-METAL-ROW`).
void emit_iokit_metal_row(uint32_t service_port, uint8_t row, const char* text) noexcept;

/// Reads live `HoujiProbeMode` (0..7) published by the kernel on `AGXAccelerator` / `IOResources`.
uint32_t read_iokit_probe_mode(uint32_t service_port) noexcept;

} // namespace snapmetal::kmd
