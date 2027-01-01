#pragma once

#include "snapmetal/a750_3d.hpp"
#include "snapmetal/a750_context.hpp"
#include "snapmetal/apple8_engines.hpp"
#include "snapmetal/gpu_bvh8_builder.hpp"
#include "snapmetal/bitcode_air_reader.hpp"
#include "snapmetal/forensic_probe.hpp"
#include "snapmetal/gmem_planner.hpp"
#include "snapmetal/kmd_houji.hpp"
#include "snapmetal/metal_state.hpp"
#include "snapmetal/metallib_reader.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace snapmetal::runtime {

/// On-disk compiled-shader cache format/compiler revision. Bump whenever compiler output for an
/// unchanged AIR function can change, so devices holding an older cache recompile instead of
/// reusing stale IR3. Tests read this constant instead of repeating the number.
/// One pass of an over-budget frame, as written to the unified log (`H27-SM-PASS`).
struct FramePassStat {
    uint32_t index = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint16_t bins = 0;         ///< GMEM bins of the plan (0 for sysmem and compute passes)
    uint16_t bins_emitted = 0; ///< bins left after the CPU-side dirty-rect skip
    uint16_t fb_flushes = 0;   ///< CCU->GMEM flushes emitted before fb_fetch segments, summed over bins
    uint16_t fb_flush_skips = 0; ///< such flushes left out because the bin's unflushed writes lie elsewhere
    uint8_t color_count = 0;
    uint8_t flags = 0;         ///< bit0=GMEM bit1=fb_fetch bit2=any Load bit3=depth/stencil bit5=tile shader bit6=VSC bit7=compute
    uint8_t load0 = 0;         ///< gmem::LoadAction of color 0
    uint8_t store0 = 0;        ///< gmem::StoreAction of color 0
    uint16_t fmt0 = 0;         ///< MTLPixelFormat of color 0 / 1
    uint16_t fmt1 = 0;
    uint32_t draws = 0;        ///< draws, or dispatches for a compute pass
    bool has_hw_us = false;
    uint32_t hw_us = 0;        ///< GPU ALWAYSON-counter time between the pass's first and last command
    char fs[14]{};             ///< last fragment / compute function of the pass
    /// Detail fields (`vp= sc= tex=`), written only when `has_detail`: the viewport and scissor in
    /// force at the end of the pass, how many times the viewport was set, and the fragment textures
    /// bound at the end (count, and size / MTLPixelFormat of the lowest bound slot).
    bool has_detail = false;
    int32_t vp[4]{};           ///< x, y, w, h (rounded)
    uint16_t vp_sets = 0;
    uint32_t sc[4]{};          ///< x, y, w, h; all zero when no scissor was set
    uint8_t tex_count = 0;
    uint16_t tex_w = 0, tex_h = 0, tex_fmt = 0;
};
/// One buffer argument of a slow compute dispatch, for the `H27-SM-CSARG` dump.
struct CsArgView {
    uint32_t slot = 0;
    bool is_inline = false;       ///< set with setBytes (copied at dispatch time)
    uint64_t length = 0;          ///< buffer length, or inline byte count
    uint64_t offset = 0;
    const uint8_t* data = nullptr; ///< first `data_bytes` bytes at `offset`, or null when not readable
    uint32_t data_bytes = 0;
};
/// Lines of one `H27-SM-CSARG` dump: a header (`fn= cb= us= wh= groups= local= args=`) and one
/// line per bound buffer (`fn= cb= arg=<slot> kind=buf|inline len= off= hex=<up to 64 bytes>|-`).
std::vector<std::string> format_cs_arg_dump(const char* proc, const char* fn, uint64_t cb, uint64_t gpu_us,
                                            uint32_t w, uint32_t h, const uint32_t groups[3],
                                            const uint32_t local[3], const std::vector<CsArgView>& args);

/// Lines of one `H27-SM-AIR` dump: the AIR bitcode of a function that failed to compile, for
/// scripts/snapmetal-air-from-log.py to turn back into a file. Line 0 is the header
/// (`fn= h= n= i=hdr proc= stage= bytes= fc= err=`), then `n` payload lines
/// (`fn= h= n= i=<k> b64=<at most 696 chars>`), then `i=end`. `h` is the FNV-1a 64 of the
/// bitcode. With `with_payload` false only the header is produced (payload already dumped, or
/// larger than the cap: then the header says `skip=`).
std::vector<std::string> format_air_dump_lines(const char* proc,
                                               const char* stage,
                                               const std::string& fn_name,
                                               const uint8_t* bitcode,
                                               size_t bitcode_bytes,
                                               const std::vector<compiler::FunctionConstantOverride>& constants,
                                               const std::string& reason,
                                               bool with_payload,
                                               const char* skip_reason);
[[nodiscard]] uint64_t air_dump_content_hash(const uint8_t* data, size_t bytes) noexcept;

/// `key=value` text of one frame header (`H27-SM-FRAME`) and one pass (`H27-SM-PASS`); `cb` joins them.
std::string format_frame_header(const char* proc, uint64_t cb, uint64_t gpu_us, uint64_t enc_us,
                                uint64_t dcache_us, uint32_t passes, uint32_t listed,
                                uint32_t draws, uint32_t dispatches, uint64_t sm_cpu_us = 0u);
std::string format_frame_pass(const char* proc, uint64_t cb, const FramePassStat& p);

/// Version of compiled shaders kept on disk. Device builds take it from a hash of the compiler sources
/// (SNAPMETAL_COMPILER_FINGERPRINT, set by scripts/build-and-package-snapmetal.py): a number bumped by
/// hand was forgotten for nine compiler changes, and devices kept running the shaders built before them.
#if defined(SNAPMETAL_COMPILER_FINGERPRINT)
inline constexpr uint32_t kShaderDiskCacheVersion = SNAPMETAL_COMPILER_FINGERPRINT;
#elif defined(SNAPMETAL_WITH_IOKIT)
#error "device builds need -DSNAPMETAL_COMPILER_FINGERPRINT (scripts/build-and-package-snapmetal.py)"
#else
inline constexpr uint32_t kShaderDiskCacheVersion = 3528u; // host tests
#endif


/// Zero-heap-allocation flat set for tracking <= 32 BO handles per command buffer,
/// promoting to an open-addressed power-of-2 linear-probing hash table (load factor <= 0.5)
/// on overflow for O(1) insert/count/erase.
class SmallHandleSet {
public:
    static constexpr size_t kInlineCap = 32u;

    bool insert(uint64_t v) {
        if (!using_overflow_) {
            for (size_t i = 0u; i < inline_count_; ++i) {
                if (inline_buf_[i] == v) return false;
            }
            if (inline_count_ < kInlineCap) {
                inline_buf_[inline_count_++] = v;
                return true;
            }
            promote_to_overflow();
        }
        if ((overflow_->live + overflow_->tombs) * 2u >= overflow_->cap) {
            overflow_->rehash((overflow_->live * 4u >= overflow_->cap) ? (overflow_->cap * 2u)
                                                                       : overflow_->cap);
        }
        return overflow_->insert_raw(v);
    }

    [[nodiscard]] bool count(uint64_t v) const noexcept {
        if (!using_overflow_) {
            for (size_t i = 0u; i < inline_count_; ++i) {
                if (inline_buf_[i] == v) return true;
            }
            return false;
        }
        return overflow_->find_slot(v) != kNotFound;
    }

    [[nodiscard]] bool empty() const noexcept {
        return using_overflow_ ? (overflow_->live == 0u) : (inline_count_ == 0u);
    }

    [[nodiscard]] size_t size() const noexcept {
        return using_overflow_ ? overflow_->live : inline_count_;
    }

    void erase(uint64_t v) noexcept {
        if (!using_overflow_) {
            for (size_t i = 0u; i < inline_count_; ++i) {
                if (inline_buf_[i] == v) {
                    inline_buf_[i] = inline_buf_[--inline_count_];
                    return;
                }
            }
            return;
        }
        const size_t idx = overflow_->find_slot(v);
        if (idx != kNotFound) {
            overflow_->states[idx] = kTomb;
            --overflow_->live;
            ++overflow_->tombs;
        }
    }

    void clear() noexcept {
        inline_count_ = 0u;
        using_overflow_ = false;
        if (overflow_) overflow_->clear_raw();
    }

private:
    static constexpr uint8_t kEmpty = 0u;
    static constexpr uint8_t kFull = 1u;
    static constexpr uint8_t kTomb = 2u;
    static constexpr size_t kNotFound = ~static_cast<size_t>(0u);

    static constexpr uint64_t mix64(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27u)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31u);
    }

    struct HashTable {
        std::vector<uint64_t> keys;
        std::vector<uint8_t> states;
        size_t cap = 0u;
        size_t live = 0u;
        size_t tombs = 0u;

        explicit HashTable(size_t initial_cap)
            : keys(initial_cap, 0u), states(initial_cap, kEmpty), cap(initial_cap) {}

        void clear_raw() noexcept {
            if (live != 0u || tombs != 0u) {
                std::fill(states.begin(), states.end(), kEmpty);
                live = 0u;
                tombs = 0u;
            }
        }

        size_t find_slot(uint64_t v) const noexcept {
            const size_t mask = cap - 1u;
            size_t idx = static_cast<size_t>(mix64(v)) & mask;
            while (true) {
                const uint8_t st = states[idx];
                if (st == kEmpty) return kNotFound;
                if (st == kFull && keys[idx] == v) return idx;
                idx = (idx + 1u) & mask;
            }
        }

        bool insert_raw(uint64_t v) noexcept {
            const size_t mask = cap - 1u;
            size_t idx = static_cast<size_t>(mix64(v)) & mask;
            size_t first_tomb = kNotFound;
            while (true) {
                const uint8_t st = states[idx];
                if (st == kEmpty) {
                    const size_t dst = (first_tomb != kNotFound) ? first_tomb : idx;
                    if (first_tomb != kNotFound) --tombs;
                    keys[dst] = v;
                    states[dst] = kFull;
                    ++live;
                    return true;
                }
                if (st == kFull && keys[idx] == v) return false;
                if (st == kTomb && first_tomb == kNotFound) first_tomb = idx;
                idx = (idx + 1u) & mask;
            }
        }

        void rehash(size_t new_cap) {
            std::vector<uint64_t> old_keys = std::move(keys);
            std::vector<uint8_t> old_states = std::move(states);
            const size_t old_cap = cap;
            keys.assign(new_cap, 0u);
            states.assign(new_cap, kEmpty);
            cap = new_cap;
            live = 0u;
            tombs = 0u;
            for (size_t i = 0u; i < old_cap; ++i) {
                if (old_states[i] == kFull) {
                    (void)insert_raw(old_keys[i]);
                }
            }
        }
    };

    void promote_to_overflow() {
        if (!overflow_) {
            overflow_ = std::make_unique<HashTable>(128u);
        } else {
            overflow_->clear_raw();
        }
        for (size_t i = 0u; i < inline_count_; ++i) {
            (void)overflow_->insert_raw(inline_buf_[i]);
        }
        inline_count_ = 0u;
        using_overflow_ = true;
    }

    uint64_t inline_buf_[kInlineCap]{};
    size_t inline_count_ = 0u;
    bool using_overflow_ = false;
    std::unique_ptr<HashTable> overflow_;
};

class SnapDevice;
struct SnapBinaryArchive;
struct SnapDynamicLibrary;
struct SnapPipelineLibrary;
struct SnapArgumentEncoder;
struct SnapMeshPipelineDesc;
struct SnapMeshPipeline;
struct SnapAccelerationStructure;
struct SnapVisibleFunctionTable;
struct SnapIntersectionFunctionTable;
struct SnapIndirectCommandBuffer;
struct SnapCounterSampleBuffer;
struct SnapRasterizationRateMap;
struct SnapResidencySet;
struct SnapSparseTexture;

/// RAII guard that automatically frees a device-wide bindless descriptor slot on destruction,
/// safely tolerating resource teardown after `SnapDevice` destruction via `alive_token`.
struct BindlessSlotGuard {
    SnapDevice* device = nullptr;
    std::weak_ptr<std::atomic<bool>> alive_token;
    uint32_t slot = 0u;
    ~BindlessSlotGuard() noexcept;
};

/// Who a live BO belongs to, for the `H27-SM-VO` accounting line. A BO is counted in exactly one
/// class from the moment alloc_gpu_bo / import returns it until its last reference is dropped.
enum class BoOrigin : uint8_t {
    Internal = 0, ///< runtime-owned (shader ISA, descriptors, LRZ, blit temporaries, ...)
    BufShared,    ///< MTLBuffer made by the device, Shared / Managed storage
    BufPrivate,   ///< MTLBuffer made by the device, Private storage
    Texture,      ///< MTLTexture made by the device
    HeapRes,      ///< buffer / texture made through an MTLHeap, not aliasable
    HeapAliased,  ///< heap resource after makeAliasable, object still alive
    CbIb,         ///< command buffer IB BO
    CbStage,      ///< command buffer stage BO
    CbScratch,    ///< command buffer scratch UBO / GMEM shadow BO
    Released,     ///< the client released the Metal object, something else still references the BO
    Import,       ///< client memory / IOSurface imported into the KMD
    Count,
};
inline constexpr size_t kBoOriginCount = static_cast<size_t>(BoOrigin::Count);

struct SnapTexture;

struct TextureShadowState {
    std::mutex mu;
    std::shared_ptr<SnapTexture> shadow;
    uint32_t last_iosurf_seed = 0u;
    bool has_iosurf_seed = false;
    uint64_t last_cpu_gen = 0u;
    uint64_t last_gpu_gen = 0u;
    uint32_t last_rotation = 0u;
    uint32_t last_base_offset = 0u;
    bool cross_cb_clean = false;
    bool initialized = false;
};

struct GpuBo {
    uint64_t handle = 0;
    uint64_t gpu_va = 0;
    uint64_t bytes = 0;
    void* cpu_ptr = nullptr;
    uint32_t cpu_token = 0;
    bool imported = false;
    bool mapped_cpu = false;
    bool anon_mmap = false;
    bool gpu_writable = true;
    bool gpu_coherent = false;
    bool gpu_llcc_cached = false; ///< True iff mapped wb=2,sh=2 (MAIR0[2]=0xf4, SM8650 LLCC_GPU scid=9).
    bool cpu_writable_noncoherent = false;
    bool immutable_flushed = false;
    bool recycled_from_pool = false;
    std::function<void()> deallocator;
    std::shared_ptr<void> host_pin;
    bool needs_initial_clear = false;
    bool cpu_mapped_wb = false; ///< True iff KMD bo_cpu_map mapped CPU as Normal WB Copyback (0x301).
    bool cpu_view_normal = false; ///< cpu_ptr is Normal memory (or the client's own pages): safe to hand to clients.
    uint64_t logical_bytes = 0; ///< Optional logical buffer length (<= bytes) to avoid flushing quantized slack.
    bool is_display_scanout = false;
    bool is_planar_yuv = false; ///< True for multi-plane / YUV video IOSurfaces (420v/420f/x420/y420)
    bool ro_alias_fallback = false; ///< True when RO import fell back from WB+ISH to NC+OSH due to producer GPU-writable alias.
    bool host_pin_is_iosurface_ref = false; ///< True iff host_pin holds a retained Apple IOSurfaceRef.
    mutable std::atomic<bool> cpu_dirtied{false}; ///< True once CPU touches non-coherent pages; flushed via EL0 dc cvac/civac before GPU use.
    mutable std::atomic<bool> gpu_wrote_uninvalidated{false}; ///< True if GPU wrote BO while CPU had not yet accessed contents(); lazily invalidated in contents().
    mutable std::atomic<bool> cpu_modified_since_gpu{false}; ///< True once CPU writes pages since last CCU invalidate.
    mutable std::atomic<bool> cpu_accessed_since_alloc{false}; ///< True once CPU has accessed/read/written this BO.
    mutable std::atomic<uint64_t> cpu_written_hi{0u}; ///< High-water byte offset touched by CPU writes since alloc/recycle.
    mutable std::atomic<uint32_t> last_flushed_seed{0u};
    mutable std::atomic<bool> has_flushed_seed{false};
    mutable std::atomic<uint32_t> display_rt_gpu_writes{0u}; ///< Completed GPU write CBs on imported RT; >=16 proves persistent swapchain vs snapshot.
    mutable std::atomic<bool> ever_cpu_waited{false}; ///< True once any CB writing this BO waited synchronously (e.g. SplashBoard snapshot); disables scanout civac skips permanently.
    mutable std::atomic<bool> needs_iosurf_flush{false};
    mutable std::atomic<uint32_t> pending_iosurf_seed{0u};
    mutable std::atomic<bool> pending_iosurf_seed_valid{false};
    mutable std::atomic<uint64_t> cpu_dirty_gen{0u};
    mutable std::atomic<uint64_t> gpu_write_gen{0u};
    uint64_t pool_pushed_ns = 0; ///< Monotonic timestamp when pushed into free_bo_pool_ for idle tail eviction.
    std::atomic<uint32_t> active_gpu_uses{0};
    std::atomic<uint32_t> active_gpu_writes{0};
    std::atomic<uint32_t> submitted_gpu_uses{0};
    std::atomic<uint32_t> submitted_gpu_writes{0};
    std::atomic<bool> reback_in_progress{false};
    /// Persistent upright RT shadow attached directly to display scanout IOSurface BOs so
    /// backboardd landscape frames reuse the shadow across per-frame MTLTexture re-wraps.
    std::shared_ptr<TextureShadowState> scanout_rt_shadow = nullptr;

    /// Owned KMD BO whose CPU view has not been created. A BO nobody reads or writes from the CPU
    /// (most textures, Private buffers) costs no process address space; cpu() creates the view on the
    /// first CPU access and it then stays for the BO's life. While this is set, `cpu_ptr`,
    /// `cpu_token`, `mapped_cpu`, `cpu_mapped_wb` and `cpu_view_normal` are not yet valid.
    mutable std::atomic<bool> cpu_view_deferred{false};
    SnapDevice* view_owner = nullptr; ///< Device that creates the deferred view (set with cpu_view_deferred).
    /// BoOrigin this BO is currently counted under (SnapDevice::set_bo_origin); 0xff = not counted.
    std::atomic<uint8_t> origin{0xffu};
    // v84 single-shot provenance & cache-maintenance forensics (zero overhead).
    uint8_t src_kind = 0u;      ///< 1=KmdWc, 2=KmdWb, 3=AnonMmap, 4=Iosurf, 5=NoCopy, 6=NoCopyFallback, 7=NewBuf
    uint8_t nc_flags = 0u;      ///< bit0=page_aligned, bit1=import_failed, bit2=did_modify_cleared, bit3=kmd_ro_assumed
    uint8_t last_kmd_wb = 0u;
    uint8_t last_kmd_sh = 0u;
    uint8_t last_kmd_perm = 0u;
    mutable std::atomic<uint8_t> last_clean_op{0u}; ///< 0=none,1=cvac,2=civac,3=skip_not_dirty,4=skip_imm,5=skip_scanout,6=skip_seed
    int32_t last_import_kr = 0;
    mutable std::atomic<uint32_t> last_clean_bytes{0u};

    /// CPU address of the BO, creating a deferred view first. Null only if the BO has no CPU
    /// mapping and one cannot be made.
    [[nodiscard]] void* cpu() const noexcept {
        if (!cpu_view_deferred.load(std::memory_order_acquire)) return cpu_ptr;
        return materialize_cpu_view();
    }
    /// CPU address if a view exists now, without creating one: for cache maintenance and
    /// bookkeeping, which have nothing to do for memory this process never mapped.
    [[nodiscard]] void* cpu_if_mapped() const noexcept {
        return cpu_view_deferred.load(std::memory_order_acquire) ? nullptr : cpu_ptr;
    }
    [[nodiscard]] void* materialize_cpu_view() const noexcept;

    [[nodiscard]] bool needs_cpu_cache_maint() const noexcept {
        if (cpu_view_deferred.load(std::memory_order_acquire)) return false;
        return (cpu_mapped_wb || anon_mmap || imported) && !gpu_coherent;
    }
    void note_cpu_write(uint64_t end_bytes) const noexcept {
        const uint64_t clamped = (bytes > 0u && end_bytes > bytes) ? bytes : end_bytes;
        uint64_t prev = cpu_written_hi.load(std::memory_order_relaxed);
        while (clamped > prev &&
               !cpu_written_hi.compare_exchange_weak(prev, clamped, std::memory_order_release,
                                                     std::memory_order_relaxed)) {
        }
    }
    /// True iff `cpu_ptr` is guaranteed to remain mapped in this process's VA space for the
    /// entire lifetime of this GpuBo (including asynchronous worker-thread completion).
    /// Unowned `new_buffer_no_copy()` imports (`imported && !anon_mmap && !host_pin`) may be
    /// `vm_deallocate`d by the caller (e.g. CoreAnimation Shmem) before async completion runs.
    [[nodiscard]] bool va_guaranteed_live_async() const noexcept {
        return !imported || anon_mmap || (host_pin != nullptr);
    }
};

struct SnapBuffer {
    SnapDevice* device = nullptr;
    std::shared_ptr<GpuBo> bo;
    uint64_t offset = 0;
    uint64_t length = 0;
    uint32_t resource_options = 0;

    [[nodiscard]] uint64_t gpu_address() const noexcept {
        return (bo && bo->handle != 0u && bo->gpu_va != 0u) ? (bo->gpu_va + offset) : 0u;
    }
    [[nodiscard]] uint64_t gpu_resource_id() const noexcept {
        return gpu_address();
    }
    [[nodiscard]] void* contents() const noexcept {
        if (bo && bo->cpu()) {
            void* ptr = static_cast<uint8_t*>(bo->cpu()) + offset;
            if (bo->needs_cpu_cache_maint()) {
                if (bo->gpu_wrote_uninvalidated.exchange(false, std::memory_order_acq_rel)) {
                    const size_t inval_len =
                        (length > 0u && offset <= bo->bytes)
                            ? static_cast<size_t>(std::min<uint64_t>(length, bo->bytes - offset))
                            : static_cast<size_t>(bo->bytes);
                    invalidate_range_for_cpu(ptr, inval_len);
                }
                bo->cpu_dirtied = true;
            }
            bo->cpu_accessed_since_alloc.store(true, std::memory_order_release);
            bo->cpu_dirty_gen.fetch_add(1u, std::memory_order_release);
            return ptr;
        }
        return nullptr;
    }
    /// Called by external ObjC `-[MTLBuffer contents]`: in addition to lazy GPU-write
    /// invalidation and `cpu_dirtied = true`, persistently arms `cpu_writable_noncoherent`
    /// on MTLStorageModeShared buffers because Metal permits apps to cache the returned
    /// pointer across frames without re-calling `contents` or `didModifyRange:`.
    [[nodiscard]] void* external_contents() const noexcept {
        void* ptr = contents();
        if (ptr && bo) {
            const uint32_t smode = (resource_options >> 4u) & 0xfu;
            if (smode == 0u /* MTLStorageModeShared */ && bo->needs_cpu_cache_maint()) {
                bo->cpu_writable_noncoherent = true;
            }
            if (!bo->cpu_view_normal && smode != 2u /* MTLStorageModePrivate */) {
                report_unsafe_cpu_view(*this);
            }
        }
        return ptr;
    }
    static void invalidate_range_for_cpu(void* ptr, size_t bytes) noexcept;
    /// A client got a pointer that may be Device memory (new_buffer() should make this impossible).
    static void report_unsafe_cpu_view(const SnapBuffer& buf) noexcept;
};

struct TextureDescriptor {
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t depth = 1;
    uint32_t mip_levels = 1;
    uint32_t array_length = 1;
    uint32_t sample_count = 1;
    uint32_t pixel_format = 80; // MTLPixelFormatBGRA8Unorm
    uint32_t texture_type = 2;  // MTLTextureType2D
    uint32_t usage = 1;
    uint32_t resource_options = 0;
    bool framebuffer_only = false;
    bool is_drawable = false;
    bool is_display_scanout = false;
    bool is_planar_yuv = false; ///< True for multi-plane / YUV video IOSurfaces (420v/420f/x420/y420)
    bool is_iosurface_ref_pin = false;
    /// Forces linear layout (`!ubwc && !tile3_macro`) for internal copy/rotate/XR10 shadows.
    bool force_linear = false;
    /// Orientation of the stored pixels of an IOSurface-backed texture relative to what the client
    /// draws and samples (CoreAnimation's rotated surfaces): 0 none, 1 / 3 a quarter turn (stored
    /// width and height are swapped), 2 a half turn. `width` / `height` are always the client's.
    uint32_t rotation = 0;
    uint32_t swizzle_packed = 0;
    /// YCbCr conversion flags for MTLPixelFormatYCBCR8_420_2P (500/520):
    /// bit 0 = video range (1 = '420v' 16..235/240, 0 = '420f' full 0..255);
    /// bits [2:1] = matrix (0 = BT.601, 1 = BT.709, 2 = BT.2020).
    uint8_t ycbcr_flags = 0u;
};

/// The texture's memory is stored rotated: the GPU reads and writes it through an unrotated shadow.
[[nodiscard]] inline constexpr bool texture_is_rotated(const TextureDescriptor& d) noexcept {
    return d.rotation >= 1u && d.rotation <= 3u;
}
/// Quarter turns: the stored image is `height` wide and `width` high.
[[nodiscard]] inline constexpr bool texture_rotation_swaps_axes(const TextureDescriptor& d) noexcept {
    return d.rotation == 1u || d.rotation == 3u;
}

struct SnapTexture {
    SnapDevice* device = nullptr;
    std::shared_ptr<GpuBo> bo;
    std::shared_ptr<SnapBuffer> parent_buffer;
    std::shared_ptr<SnapTexture> parent_texture;
    bool has_views = false;
    TextureDescriptor desc{};
    gmem::PixelFormat snap_format = gmem::PixelFormat::BGRA8Unorm;
    bool srgb = false;
    bool force_opaque_alpha = false;
    bool needs_initial_clear = false;
    /// `rotation` the client's descriptor asked for. `desc.rotation` is non-zero only where the
    /// driver honours it: an IOSurface-backed, uncompressed, 4-byte-per-pixel texture.
    uint32_t declared_rotation = 0u;
    bool is_memoryless = false; ///< True for MTLStorageModeMemoryless (0 B DRAM; resides in on-chip GMEM).
    bool ubwc = false;
    bool tile3_macro = false;   ///< True for uncompressed TILE6_3 macro-tiled layout (e.g. Private ShaderWrite 2D textures).
    bool ubwc_recompress_eligible = false; ///< May re-enter UBWC on next full Clear/DontCare RP begin (not CPU-accessed/viewed).
    bool cpu_accessed_linear = false;      ///< True once CPU replace_region/get_bytes converted/touched this texture.
    a750::UbwcLayout ubwc_layout{};
    a750::UbwcLayout ubwc_orig_layout{};
    a750::LrzBufferLayout lrz_layout{};
    std::shared_ptr<GpuBo> lrz_bo;
    std::shared_ptr<GpuBo> lrz_fc_bo;
    bool lrz_populated = false;
    int8_t lrz_populated_dir = 0;
    uint32_t lrz_populated_w = 0u;
    uint32_t lrz_populated_h = 0u;
    uint8_t lrz_populated_msaa = 0u;
    uint32_t cached_tex_desc[16]{};
    bool cached_tex_desc_valid = false;
    uint32_t bytes_per_row = 0;
    uint32_t base_offset = 0;
    uint32_t stencil_offset = 0;
    uint32_t stencil_bytes_per_row = 0;
    uint64_t stencil_layer_stride = 0;
    uint64_t backing_total_bytes = 0;
    a750::LinearMipLayout mip_layout{};
    bool is_iosurface = false;
    void* iosurface_base = nullptr;
    size_t iosurface_alloc_bytes = 0;
    uint32_t iosurface_plane = 0;
    uint32_t iosurface_plane_count = 0;
    uint32_t iosurface_4cc = 0;
    uint32_t iosurface_id = 0;
    uint32_t alpha_plane_offset = 0;
    uint32_t alpha_plane_pitch = 0;
    uint32_t xray_id = 0;
    std::shared_ptr<void> host_pin; // Optional host retention (e.g. CFRetain(IOSurfaceRef))
    using SampleShadowState = TextureShadowState;
    std::shared_ptr<SampleShadowState> sample_shadow;
    std::shared_ptr<SampleShadowState> rt_shadow;
    uint32_t bindless_slot = 0u;
    std::shared_ptr<BindlessSlotGuard> bindless_guard;
    std::shared_ptr<apple8::SparseTextureTable> sparse_table;

    [[nodiscard]] uint64_t gpu_resource_id() const noexcept {
        return (bindless_slot != 0u)
                   ? apple8::make_resource_id(bindless_slot, apple8::ResourceTag::Texture)
                   : 0ull;
    }
    [[nodiscard]] uint32_t total_slices() const noexcept {
        const uint32_t arr = std::max(1u, desc.array_length);
        return (desc.texture_type == 5u || desc.texture_type == 6u) ? (arr * 6u) : arr;
    }
    [[nodiscard]] bool is_tile3() const noexcept {
        return ubwc || tile3_macro;
    }
    [[nodiscard]] uint64_t flag_gpu_address() const noexcept {
        return (ubwc && bo && bo->handle != 0u && bo->gpu_va != 0u) ? bo->gpu_va : 0ull;
    }
    void bake_cached_tex_desc() noexcept;

    void init_mip_layout(uint32_t explicit_pitch0 = 0u) noexcept;
    [[nodiscard]] uint32_t mip_width(uint32_t level) const noexcept {
        if (level < mip_layout.mip_levels && mip_layout.width[level] != 0u) {
            return mip_layout.width[level];
        }
        return std::max(1u, desc.width >> level);
    }
    [[nodiscard]] uint32_t mip_height(uint32_t level) const noexcept {
        if (level < mip_layout.mip_levels && mip_layout.height[level] != 0u) {
            return mip_layout.height[level];
        }
        return std::max(1u, desc.height >> level);
    }
    /// Physical stored dimensions in memory (swapped relative to logical `desc.width/height`
    /// on quarter-turn rotated IOSurfaces, matching Apple Silicon TPL1/UAV/Blit coordinates).
    [[nodiscard]] uint32_t stored_width(uint32_t level = 0u) const noexcept {
        return texture_rotation_swaps_axes(desc) ? mip_height(level) : mip_width(level);
    }
    [[nodiscard]] uint32_t stored_height(uint32_t level = 0u) const noexcept {
        return texture_rotation_swaps_axes(desc) ? mip_width(level) : mip_height(level);
    }
    [[nodiscard]] uint32_t mip_pitch(uint32_t level) const noexcept {
        if (level < mip_layout.mip_levels && mip_layout.pitch[level] != 0u) {
            return mip_layout.pitch[level];
        }
        if (level == 0u && bytes_per_row != 0u) return bytes_per_row;
        const uint32_t bpp = std::max(1u, gmem::pixel_format_cpp(snap_format));
        const uint32_t palign = std::max<uint32_t>(64u, 16u * bpp);
        const uint32_t p0 = bytes_per_row ? bytes_per_row : (desc.width * bpp);
        return static_cast<uint32_t>((std::max(1u, p0 >> level) + (palign - 1u)) & ~(palign - 1u));
    }
    [[nodiscard]] bool is_3d() const noexcept {
        return desc.texture_type == 7u; // MTLTextureType3D
    }
    [[nodiscard]] bool is_whole_backing_texture() const noexcept {
        return !parent_texture && !parent_buffer &&
               (base_offset == 0u || (ubwc && base_offset == ubwc_layout.flag_total_bytes));
    }
    [[nodiscard]] bool covers_entire_backing_bo(uint32_t lvl,
                                                uint32_t sl,
                                                uint32_t x,
                                                uint32_t y,
                                                uint32_t z,
                                                uint32_t w,
                                                uint32_t h,
                                                uint32_t d) const noexcept {
        return is_whole_backing_texture() &&
               lvl == 0u && sl == 0u &&
               effective_mip_levels() == 1u && total_slices() == 1u &&
               x == 0u && y == 0u && z == 0u &&
               w == stored_width(0u) && h == stored_height(0u) && d == std::max(1u, desc.depth);
    }
    [[nodiscard]] uint64_t mip_plane_stride(uint32_t level) const noexcept {
        if (level < mip_layout.mip_levels && mip_layout.slice_stride[level] != 0u) {
            return mip_layout.slice_stride[level];
        }
        return static_cast<uint64_t>(mip_pitch(level)) * mip_height(level);
    }
    [[nodiscard]] uint64_t mip_level_bytes(uint32_t level) const noexcept {
        if (level < mip_layout.mip_levels && mip_layout.level_bytes[level] != 0u) {
            return mip_layout.level_bytes[level];
        }
        return mip_plane_stride(level);
    }
    [[nodiscard]] uint64_t layer_stride_bytes() const noexcept {
        if (mip_layout.layer_stride != 0u) return mip_layout.layer_stride;
        return static_cast<uint64_t>(mip_pitch(0u)) * std::max(1u, desc.height) *
               std::max(1u, desc.depth);
    }
    [[nodiscard]] uint64_t mip_offset(uint32_t level, uint32_t slice = 0u) const noexcept {
        const uint64_t lvl_off = (level < mip_layout.mip_levels) ? mip_layout.offset[level] : 0u;
        return static_cast<uint64_t>(slice) * layer_stride_bytes() + lvl_off;
    }
    [[nodiscard]] uint32_t effective_mip_levels() const noexcept {
        const uint32_t declared = std::max(1u, desc.mip_levels);
        const uint32_t mips =
            (mip_layout.mip_levels > 0u) ? std::min(declared, mip_layout.mip_levels) : 1u;
        const size_t limit = backing_bytes();
        if (limit == 0u) return 1u;
        uint32_t backed = 1u;
        for (uint32_t l = 1u; l < mips; ++l) {
            const uint64_t end = mip_layout.offset[l] + mip_layout.level_bytes[l];
            if (end <= limit) backed = l + 1u;
            else break;
        }
        return backed;
    }

    [[nodiscard]] uint64_t gpu_address() const noexcept {
        return (bo && bo->handle != 0u && bo->gpu_va != 0u) ? (bo->gpu_va + base_offset) : 0u;
    }
    [[nodiscard]] uint64_t stencil_gpu_address() const noexcept {
        if (!bo || bo->handle == 0u || bo->gpu_va == 0u) return 0u;
        if (snap_format == gmem::PixelFormat::Depth32Float_Stencil8 ||
            snap_format == gmem::PixelFormat::X32_Stencil8) {
            return (stencil_bytes_per_row != 0u) ? (bo->gpu_va + base_offset + stencil_offset) : 0u;
        }
        return bo->gpu_va + base_offset;
    }
    [[nodiscard]] uint32_t stencil_pitch_bytes() const noexcept {
        return (stencil_bytes_per_row != 0u) ? stencil_bytes_per_row : bytes_per_row;
    }
    [[nodiscard]] void* cpu_base() const noexcept {
        if (iosurface_base) return static_cast<uint8_t*>(iosurface_base) + base_offset;
        return (bo && bo->cpu()) ? static_cast<uint8_t*>(bo->cpu()) + base_offset : nullptr;
    }
    [[nodiscard]] size_t backing_bytes() const noexcept {
        if (is_iosurface) {
            return (iosurface_alloc_bytes > base_offset) ? (iosurface_alloc_bytes - base_offset) : 0u;
        }
        return (bo && bo->bytes > base_offset) ? static_cast<size_t>(bo->bytes - base_offset) : 0u;
    }

    bool replace_region(uint32_t x,
                        uint32_t y,
                        uint32_t z,
                        uint32_t w,
                        uint32_t h,
                        uint32_t d,
                        uint32_t mip_level,
                        uint32_t slice,
                        const void* src_bytes,
                        uint32_t src_bytes_per_row,
                        uint32_t src_bytes_per_image) noexcept;

    bool ensure_linear_for_cpu_access(bool preserve_contents) noexcept;

    bool replace_region_impl(uint32_t x,
                        uint32_t y,
                        uint32_t z,
                        uint32_t w,
                        uint32_t h,
                        uint32_t d,
                        uint32_t mip_level,
                        uint32_t slice,
                        const void* src_bytes,
                        uint32_t src_bytes_per_row,
                        uint32_t src_bytes_per_image) noexcept;

    bool get_bytes(void* dst_bytes,
                   uint32_t dst_bytes_per_row,
                   uint32_t dst_bytes_per_image,
                   uint32_t x,
                   uint32_t y,
                   uint32_t z,
                   uint32_t w,
                   uint32_t h,
                   uint32_t d,
                   uint32_t mip_level,
                   uint32_t slice) const noexcept;
};

struct SnapSampler {
    a750::SamplerDesc desc{};
    uint32_t encoded_dwords[4]{};
    SnapDevice* device = nullptr;
    uint32_t bindless_slot = 0u;
    std::shared_ptr<BindlessSlotGuard> bindless_guard;

    [[nodiscard]] uint64_t gpu_resource_id() const noexcept {
        return (bindless_slot != 0u)
                   ? apple8::make_resource_id(bindless_slot, apple8::ResourceTag::Sampler)
                   : 0ull;
    }
};

struct SnapDepthStencil {
    bool depth_write = false;
    a750::CompareFunc depth_compare = a750::CompareFunc::Always;
    bool stencil_enable = false;
    a750::StencilFaceState front_stencil{};
    a750::StencilFaceState back_stencil{};
};

struct SnapLibrary {
    compiler::MetallibArchive archive;
    std::string origin; ///< where it came from (file name, "data", "msl-src"), for diagnostics
};

struct SnapFunction {
    std::shared_ptr<SnapLibrary> library;
    std::string name;
    std::string specialized_name;
    compiler::ShaderStage stage = compiler::ShaderStage::Compute;
    std::vector<uint8_t> bitcode;
    std::shared_ptr<const compiler::ByteBlob> bitcode_ref;
    size_t bitcode_offset = 0u;
    size_t bitcode_len = 0u;
    std::vector<compiler::FunctionConstantOverride> constant_overrides;
    bool is_stitched = false;
    std::vector<compiler::StitchGraphNodeSpec> stitch_nodes;
    uint32_t stitch_root = 0;
    std::vector<uint32_t> stitch_roots;
    std::vector<std::shared_ptr<SnapFunction>> stitch_blocks;
    /// A stitched graph that is itself a kernel (its inputs are bound buffers, textures, samplers
    /// and thread positions): `bitcode` is the stitched-kernel wrapper, which calls the graph.
    bool stitch_is_kernel = false;

    struct CachedBitcodeHash {
        mutable std::atomic<uint64_t> hash{0u};
        mutable std::atomic<size_t> size{0u};
        mutable std::atomic<bool> valid{false};
        mutable uint8_t sha256[32]{};
        mutable std::atomic<bool> sha256_valid{false};
        mutable std::atomic_flag sha256_lock = ATOMIC_FLAG_INIT;
        CachedBitcodeHash() = default;
        CachedBitcodeHash(const CachedBitcodeHash& o) noexcept
            : hash(o.hash.load(std::memory_order_relaxed)),
              size(o.size.load(std::memory_order_relaxed)),
              valid(o.valid.load(std::memory_order_relaxed)),
              sha256_valid(o.sha256_valid.load(std::memory_order_acquire)) {
            if (sha256_valid.load(std::memory_order_relaxed)) {
                std::memcpy(sha256, o.sha256, sizeof(sha256));
            }
        }
        CachedBitcodeHash& operator=(const CachedBitcodeHash& o) noexcept {
            hash.store(o.hash.load(std::memory_order_relaxed), std::memory_order_relaxed);
            size.store(o.size.load(std::memory_order_relaxed), std::memory_order_relaxed);
            valid.store(o.valid.load(std::memory_order_relaxed), std::memory_order_relaxed);
            if (o.sha256_valid.load(std::memory_order_acquire)) {
                while (sha256_lock.test_and_set(std::memory_order_acquire)) {}
                std::memcpy(sha256, o.sha256, sizeof(sha256));
                sha256_valid.store(true, std::memory_order_release);
                sha256_lock.clear(std::memory_order_release);
            } else {
                sha256_valid.store(false, std::memory_order_release);
            }
            return *this;
        }
    };
    CachedBitcodeHash cached_bitcode_hash;

    [[nodiscard]] const uint8_t* bitcode_data() const noexcept {
        if (bitcode_ref) {
            if (bitcode_len > 0u && bitcode_offset + bitcode_len <= bitcode_ref->size()) {
                return bitcode_ref->data() + bitcode_offset;
            }
            if (!bitcode_ref->empty()) return bitcode_ref->data();
        }
        if (!bitcode.empty()) return bitcode.data();
        if (library) {
            const auto* e = library->archive.find(name);
            if (!e && library->archive.entries.size() == 1u) e = &library->archive.entries[0];
            if (e) return library->archive.entry_bitcode_data(*e);
        }
        return nullptr;
    }
    [[nodiscard]] size_t bitcode_size() const noexcept {
        if (bitcode_ref) {
            if (bitcode_len > 0u && bitcode_offset + bitcode_len <= bitcode_ref->size()) {
                return bitcode_len;
            }
            if (!bitcode_ref->empty()) return bitcode_ref->size();
        }
        if (!bitcode.empty()) return bitcode.size();
        if (library) {
            const auto* e = library->archive.find(name);
            if (!e && library->archive.entries.size() == 1u) e = &library->archive.entries[0];
            if (e) return library->archive.entry_bitcode_size(*e);
        }
        return 0u;
    }
    [[nodiscard]] uint64_t bitcode_hash64() const noexcept {
        const size_t n = bitcode_size();
        if (cached_bitcode_hash.valid.load(std::memory_order_acquire) &&
            cached_bitcode_hash.size.load(std::memory_order_relaxed) == n) {
            return cached_bitcode_hash.hash.load(std::memory_order_relaxed);
        }
        uint64_t h = 14695981039346656037ull;
        bool used_entry_hash = false;
        if (library) {
            const auto* e = library->archive.find(name);
            if (!e && library->archive.entries.size() == 1u) e = &library->archive.entries[0];
            if (e) {
                uint64_t acc = 0ull;
                for (uint8_t b : e->hash) acc |= b;
                if (acc != 0ull) {
                    std::memcpy(&h, e->hash.data(), sizeof(h));
                    used_entry_hash = true;
                }
            }
        }
        if (!used_entry_hash) {
            const uint8_t* p = bitcode_data();
            if (p && n > 0u) {
                for (size_t i = 0u; i < n; ++i) {
                    h ^= static_cast<uint64_t>(p[i]);
                    h *= 1099511628211ull;
                }
            }
        }
        cached_bitcode_hash.hash.store(h, std::memory_order_relaxed);
        cached_bitcode_hash.size.store(n, std::memory_order_relaxed);
        cached_bitcode_hash.valid.store(true, std::memory_order_release);
        return h;
    }
};

struct SnapRenderPipelineDesc {
    std::shared_ptr<SnapFunction> vertex_fn;
    std::shared_ptr<SnapFunction> fragment_fn;
    std::vector<std::pair<std::string, std::shared_ptr<SnapFunction>>> linked_vertex_functions;
    std::vector<std::pair<std::string, std::shared_ptr<SnapFunction>>> linked_fragment_functions;
    std::vector<a750::VertexAttributeDesc> vertex_attrs;
    std::vector<a750::VertexBufferLayoutDesc> vertex_layouts;
    uint32_t color_formats[gmem::kMaxColorAttachments]{};
    a750::ColorBlendState color_blends[gmem::kMaxColorAttachments]{};
    uint32_t color_target_count = 1;
    uint32_t depth_pixel_format = 0;
    uint32_t raster_sample_count = 1;
    // Apple4-Apple8 / Metal 3 pipeline state extensions
    bool alpha_to_coverage = false;
    bool alpha_to_one = false;
    bool rasterization_enabled = true;
    uint32_t max_vertex_amplification_count = 1u;
    uint32_t input_primitive_topology = 3u; ///< MTLPrimitiveTopologyClass (1=Point,2=Line,3=Triangle)
    apple8::PatchType tess_patch_type = apple8::PatchType::None;
    apple8::PartitionMode tess_partition_mode = apple8::PartitionMode::Pow2;
    apple8::Winding tess_winding = apple8::Winding::Clockwise;
    apple8::TessFactorStepFunction tess_factor_step_fn = apple8::TessFactorStepFunction::Constant;
    uint32_t max_tessellation_factor = 16u;
    uint32_t tess_control_point_index_type = 0u; ///< 0=None, 1=UInt16, 2=UInt32
    bool tess_factor_scale_enabled = false;
    bool support_indirect_command_buffers = false;
    bool fail_on_binary_archive_miss = false;
    bool opengl_mode = false;
    std::vector<std::shared_ptr<SnapBinaryArchive>> binary_archives;
    std::vector<std::shared_ptr<SnapDynamicLibrary>> preloaded_libraries;
};

struct SnapRenderPipeline {
    uint32_t pipe_id = 0;
    compiler::CompiledShader vs;
    compiler::CompiledShader fs;
    std::shared_ptr<GpuBo> vs_bo;
    std::shared_ptr<GpuBo> fs_bo;
    std::shared_ptr<GpuBo> vs_const_bo;
    uint64_t vs_const_gpu_va = 0ull;
    std::shared_ptr<GpuBo> fs_const_bo;
    uint64_t fs_const_gpu_va = 0ull;
    /// Pre-baked immutable VFD + VPC + VS/FS shader state BO emitted via CP_SET_DRAW_STATE (4 dw vs ~170 dw!).
    /// Packs both full GMEM/SYSMEM state (`offset=0`, Group 0) and VS-only VSC BINNING state (`sds_binning_offset`, Group 1).
    std::shared_ptr<GpuBo> sds_core_bo;
    uint64_t sds_core_va = 0;
    uint16_t sds_core_dwords = 0;
    uint64_t sds_core_sysmem_va = 0;
    uint16_t sds_core_sysmem_dwords = 0;
    uint16_t sds_binning_offset = 0;
    uint16_t sds_binning_dwords = 0;
    a750::GraphicsPipelineDesc hw_desc{};
    std::vector<a750::VertexAttributeDesc> owned_attrs;
    std::vector<a750::VertexBufferLayoutDesc> owned_layouts;
    uint32_t color_formats[gmem::kMaxColorAttachments]{};
    a750::ColorBlendState color_blends[gmem::kMaxColorAttachments]{};
    uint32_t color_target_count = 1;
    // Apple4-Apple8 / Metal 3 extensions
    uint32_t bindless_slot = 0u;
    std::shared_ptr<BindlessSlotGuard> bindless_guard;
    apple8::PatchType tess_patch_type = apple8::PatchType::None;
    apple8::PartitionMode tess_partition_mode = apple8::PartitionMode::Pow2;
    apple8::Winding tess_winding = apple8::Winding::Clockwise;
    apple8::TessFactorStepFunction tess_factor_step_fn = apple8::TessFactorStepFunction::Constant;
    uint32_t max_tessellation_factor = 16u;
    uint32_t tess_control_point_index_type = 0u;
    bool tess_factor_scale_enabled = false;
    uint32_t max_vertex_amplification_count = 1u;
    bool support_indirect_command_buffers = false;
    bool opengl_mode = false;
    bool is_blur_or_glass = false;
    /// Verified QuartzCore 2D compositor vertex shader kind for exact screen-space bbox tightening:
    /// 1 = fixed_vert_lp{h,f}_spc (VFD loc 0 pos * col-major mat4 @ vs_args_[2])
    /// 2 = fixed_vert_lp{h,f}_gen (u16 layout @ vs_args_[0]+2, verts @ vs_args_[1], mat4 @ vs_args_[2])
    uint8_t fixed_vert_kind = 0u;
    /// The functions it was built from (not kept alive), for the `H27-SM-PDRAW` AIR dump.
    std::weak_ptr<SnapFunction> vertex_fn_ref;
    std::weak_ptr<SnapFunction> fragment_fn_ref;

    [[nodiscard]] uint64_t gpu_resource_id() const noexcept {
        return (bindless_slot != 0u)
                   ? apple8::make_resource_id(bindless_slot, apple8::ResourceTag::RenderPipeline)
                   : static_cast<uint64_t>(pipe_id);
    }
};

struct SnapComputePipeline {
    uint32_t pipe_id = 0;
    compiler::CompiledShader cs;
    std::shared_ptr<GpuBo> cs_bo;
    uint64_t cs_gpu_va = 0;
    std::shared_ptr<GpuBo> cs_const_bo;
    uint64_t cs_const_gpu_va = 0ull;
    uint32_t bindless_slot = 0u;
    std::shared_ptr<BindlessSlotGuard> bindless_guard;
    bool support_indirect_command_buffers = false;
    bool opengl_mode = false;
    bool is_blur_or_glass = false;
    uint32_t max_total_threads_per_threadgroup = 1024u;
    /// The function it was built from (not kept alive), for the H27-SM-CSDISP AIR dump.
    std::weak_ptr<SnapFunction> fn_ref;

    [[nodiscard]] uint64_t gpu_va() const noexcept {
        return (cs_gpu_va != 0ull) ? cs_gpu_va : (cs_bo ? cs_bo->gpu_va : 0ull);
    }

    [[nodiscard]] uint32_t thread_execution_width() const noexcept {
        return cs.uses_simd_ops ? 32u : 64u;
    }
    [[nodiscard]] uint64_t gpu_resource_id() const noexcept {
        return (bindless_slot != 0u)
                   ? apple8::make_resource_id(bindless_slot, apple8::ResourceTag::ComputePipeline)
                   : static_cast<uint64_t>(pipe_id);
    }
};

struct SnapMeshPipelineDesc {
    std::shared_ptr<SnapFunction> object_fn;
    std::shared_ptr<SnapFunction> mesh_fn;
    std::shared_ptr<SnapFunction> fragment_fn;
    std::vector<std::pair<std::string, std::shared_ptr<SnapFunction>>> linked_object_functions;
    std::vector<std::pair<std::string, std::shared_ptr<SnapFunction>>> linked_mesh_functions;
    std::vector<std::pair<std::string, std::shared_ptr<SnapFunction>>> linked_fragment_functions;
    uint32_t color_formats[gmem::kMaxColorAttachments]{};
    a750::ColorBlendState color_blends[gmem::kMaxColorAttachments]{};
    uint32_t color_target_count = 1u;
    uint32_t depth_pixel_format = 0u;
    uint32_t raster_sample_count = 1u;
    bool alpha_to_coverage = false;
    bool alpha_to_one = false;
    bool rasterization_enabled = true;
    uint32_t payload_memory_length = 0u;
    uint32_t max_total_threads_per_object_threadgroup = 1024u;
    uint32_t max_total_threads_per_mesh_threadgroup = 1024u;
    uint32_t max_vertices_per_mesh_grid = 256u;
    uint32_t max_primitives_per_mesh_grid = 256u;
    uint32_t mesh_topology = 2u; ///< 0=Point, 1=Line, 2=Triangle
    bool fail_on_binary_archive_miss = false;
    std::vector<std::shared_ptr<SnapBinaryArchive>> binary_archives;
    std::vector<std::shared_ptr<SnapDynamicLibrary>> preloaded_libraries;
};

struct SnapMeshPipeline {
    uint32_t pipe_id = 0u;
    bool has_object_shader = false;
    compiler::CompiledShader object_shader;
    compiler::CompiledShader mesh_shader;
    compiler::CompiledShader fs;
    std::shared_ptr<GpuBo> object_bo;
    std::shared_ptr<GpuBo> mesh_bo;
    std::shared_ptr<GpuBo> fs_bo;
    std::shared_ptr<GpuBo> object_const_bo;
    uint64_t object_const_gpu_va = 0ull;
    std::shared_ptr<GpuBo> mesh_const_bo;
    uint64_t mesh_const_gpu_va = 0ull;
    std::shared_ptr<GpuBo> fs_const_bo;
    uint64_t fs_const_gpu_va = 0ull;
    std::shared_ptr<SnapRenderPipeline> raster_rpipe;
    uint32_t payload_memory_length = 0u;
    uint32_t max_total_threads_per_object_threadgroup = 1024u;
    uint32_t max_total_threads_per_mesh_threadgroup = 1024u;
    uint32_t max_vertices_per_mesh_grid = 256u;
    uint32_t max_primitives_per_mesh_grid = 256u;
    uint32_t mesh_topology = 2u;
    uint32_t bindless_slot = 0u;
    std::shared_ptr<BindlessSlotGuard> bindless_guard;

    [[nodiscard]] uint64_t gpu_resource_id() const noexcept {
        return (bindless_slot != 0u)
                   ? apple8::make_resource_id(bindless_slot, apple8::ResourceTag::RenderPipeline)
                   : static_cast<uint64_t>(pipe_id);
    }
};

struct SnapArgumentEncoder {
    SnapDevice* device = nullptr;
    apple8::ArgumentBufferLayout layout;
    std::shared_ptr<SnapBuffer> bound_buffer;
    uint64_t bound_offset = 0u;

    [[nodiscard]] uint64_t encoded_length() const noexcept { return layout.encoded_length(); }
    [[nodiscard]] uint64_t alignment() const noexcept { return layout.alignment(); }
    void set_argument_buffer(const std::shared_ptr<SnapBuffer>& buf, uint64_t offset = 0u) noexcept {
        bound_buffer = buf;
        bound_offset = offset;
    }
    bool encode_buffer(uint32_t index, const std::shared_ptr<SnapBuffer>& buf, uint64_t offset = 0u) noexcept;
    bool encode_texture(uint32_t index, const std::shared_ptr<SnapTexture>& tex) noexcept;
    bool encode_sampler(uint32_t index, const std::shared_ptr<SnapSampler>& samp) noexcept;
    bool encode_resource_id(uint32_t index, uint64_t raw_rid) noexcept;
    bool encode_render_pipeline(uint32_t index, const std::shared_ptr<SnapRenderPipeline>& rpipe) noexcept;
    bool encode_compute_pipeline(uint32_t index, const std::shared_ptr<SnapComputePipeline>& cpipe) noexcept;
    bool encode_icb(uint32_t index, const std::shared_ptr<SnapIndirectCommandBuffer>& icb) noexcept;
    bool encode_visible_function_table(uint32_t index, const std::shared_ptr<SnapVisibleFunctionTable>& vft) noexcept;
    bool encode_intersection_function_table(uint32_t index, const std::shared_ptr<SnapIntersectionFunctionTable>& ift) noexcept;
    bool encode_acceleration_structure(uint32_t index, const std::shared_ptr<SnapAccelerationStructure>& as) noexcept;
    [[nodiscard]] void* constant_data_ptr(uint32_t index) noexcept;
};

struct SnapAccelerationStructure {
    SnapDevice* device = nullptr;
    std::shared_ptr<GpuBo> bo;
    uint64_t size = 0u;
    bool is_tlas = false;
    apple8::GpuBvh8LevelPlan bvh_level_plan{};
    uint32_t bindless_slot = 0u;
    std::shared_ptr<BindlessSlotGuard> bindless_guard;

    [[nodiscard]] uint64_t gpu_address() const noexcept {
        return (bo && bo->handle != 0u && bo->gpu_va != 0u) ? bo->gpu_va : 0ull;
    }
    [[nodiscard]] uint64_t gpu_resource_id() const noexcept {
        return (bindless_slot != 0u)
                   ? apple8::make_resource_id(bindless_slot, apple8::ResourceTag::AccelerationStructure)
                   : 0ull;
    }
    [[nodiscard]] void* cpu_ptr() const noexcept {
        return bo ? bo->cpu() : nullptr;
    }
    [[nodiscard]] const apple8::AccelStructHeader* header_cpu() const noexcept {
        return (bo && bo->cpu() && size >= sizeof(apple8::AccelStructHeader))
                   ? static_cast<const apple8::AccelStructHeader*>(bo->cpu())
                   : nullptr;
    }
    [[nodiscard]] apple8::AccelStructHeader* header_cpu() noexcept {
        return (bo && bo->cpu() && size >= sizeof(apple8::AccelStructHeader))
                   ? static_cast<apple8::AccelStructHeader*>(bo->cpu())
                   : nullptr;
    }
    [[nodiscard]] uint64_t compacted_size() const noexcept {
        const void* p = (bo && bo->cpu()) ? bo->cpu() : nullptr;
        return p ? apple8::RaytracingAccelStructEngine::compacted_size(p) : 0ull;
    }
};

struct SnapVisibleFunctionTable {
    SnapDevice* device = nullptr;
    apple8::FunctionTableStore store{apple8::FunctionTableStore::Kind::Visible, 0u};
    std::shared_ptr<GpuBo> table_bo;
    uint32_t bindless_slot = 0u;
    std::shared_ptr<BindlessSlotGuard> bindless_guard;

    void set_function(uint32_t index, uint32_t fn_handle_id);
    void set_functions(uint32_t start_index, const uint32_t* fn_handle_ids, uint32_t count);
    void sync_to_gpu() noexcept;
    [[nodiscard]] uint64_t gpu_address() const noexcept {
        return (table_bo && table_bo->gpu_va != 0u) ? table_bo->gpu_va : 0ull;
    }
    [[nodiscard]] uint64_t gpu_resource_id() const noexcept {
        return (bindless_slot != 0u)
                   ? apple8::make_resource_id(bindless_slot, apple8::ResourceTag::VisibleFunctionTable)
                   : 0ull;
    }
};

struct SnapIntersectionFunctionTable {
    SnapDevice* device = nullptr;
    apple8::FunctionTableStore store{apple8::FunctionTableStore::Kind::Intersection, 0u};
    std::shared_ptr<GpuBo> table_bo;
    uint32_t bindless_slot = 0u;
    std::shared_ptr<BindlessSlotGuard> bindless_guard;

    void set_function(uint32_t index, uint32_t fn_handle_id);
    void set_functions(uint32_t start_index, const uint32_t* fn_handle_ids, uint32_t count);
    void set_opaque_triangle_intersection_function(uint32_t index);
    void set_opaque_triangle_intersection_function_range(uint32_t start_index, uint32_t count);
    void set_opaque_bounding_box_intersection_function(uint32_t index);
    void set_opaque_curve_intersection_function(uint32_t index);
    void set_buffer(uint32_t slot, const std::shared_ptr<SnapBuffer>& buf, uint64_t offset = 0u);
    void set_visible_function_table(uint32_t slot, const std::shared_ptr<SnapVisibleFunctionTable>& vft);
    void sync_to_gpu() noexcept;
    [[nodiscard]] uint64_t gpu_address() const noexcept {
        return (table_bo && table_bo->gpu_va != 0u) ? table_bo->gpu_va : 0ull;
    }
    [[nodiscard]] uint64_t gpu_resource_id() const noexcept {
        return (bindless_slot != 0u)
                   ? apple8::make_resource_id(bindless_slot, apple8::ResourceTag::IntersectionFunctionTable)
                   : 0ull;
    }
};

struct SnapIndirectCommandBuffer {
    SnapDevice* device = nullptr;
    apple8::IndirectCommandBufferStore store;
    std::shared_ptr<GpuBo> bo;
    uint32_t bindless_slot = 0u;
    std::shared_ptr<BindlessSlotGuard> bindless_guard;

    [[nodiscard]] uint32_t size() const noexcept { return store.max_command_count(); }
    [[nodiscard]] uint64_t gpu_address() const noexcept {
        return (bo && bo->handle != 0u && bo->gpu_va != 0u) ? bo->gpu_va : 0ull;
    }
    [[nodiscard]] uint64_t gpu_resource_id() const noexcept {
        return (bindless_slot != 0u)
                   ? apple8::make_resource_id(bindless_slot, apple8::ResourceTag::IndirectCommandBuffer)
                   : 0ull;
    }
    void reset_range(uint32_t start, uint32_t count);
    bool set_render_command(uint32_t index, const apple8::IndirectRenderCmd& cmd);
    bool set_compute_command(uint32_t index, const apple8::IndirectComputeCmd& cmd);
    bool get_render_command(uint32_t index, apple8::IndirectRenderCmd* out_cmd) const;
    bool get_compute_command(uint32_t index, apple8::IndirectComputeCmd* out_cmd) const;
};

struct SnapTilePipelineDesc;

struct SnapBinaryArchive {
    SnapDevice* device = nullptr;
    std::string label;
    apple8::BinaryArchiveStore store;

    bool add_render_pipeline(const SnapRenderPipelineDesc& desc, std::string* out_err = nullptr);
    bool add_compute_pipeline(
        const std::shared_ptr<SnapFunction>& fn,
        const std::vector<std::pair<std::string, std::shared_ptr<SnapFunction>>>& linked = {},
        std::string* out_err = nullptr,
        const std::vector<std::shared_ptr<SnapDynamicLibrary>>& preloaded = {});
    bool add_tile_pipeline(const SnapTilePipelineDesc& desc, std::string* out_err = nullptr);
    bool add_mesh_pipeline(const SnapMeshPipelineDesc& desc, std::string* out_err = nullptr);
    bool serialize_to_file(const std::string& path, std::string* out_err = nullptr) const {
        return store.serialize_to_file(path, out_err);
    }
    bool load_from_file(const std::string& path, std::string* out_err = nullptr) {
        return store.load_from_file(path, out_err);
    }
};

struct SnapDynamicLibrary {
    SnapDevice* device = nullptr;
    apple8::DynamicLibraryStore store;
    std::shared_ptr<SnapLibrary> source_library;

    [[nodiscard]] const std::string& install_name() const noexcept { return store.install_name(); }
    [[nodiscard]] const std::string& label() const noexcept { return store.label(); }
    [[nodiscard]] std::shared_ptr<SnapFunction> new_function(const std::string& name) const;
    bool serialize_to_file(const std::string& path, std::string* out_err = nullptr) const {
        return store.serialize_to_file(path, out_err);
    }
};

struct SnapPipelineLibrary {
    SnapDevice* device = nullptr;
    apple8::PipelineLibraryStore store;
    std::string file_path;

    [[nodiscard]] std::vector<std::string> pipeline_names() const { return store.pipeline_names(); }
    void set_disable_runtime_compilation(bool v) noexcept { store.set_disable_runtime_compilation(v); }
    [[nodiscard]] bool disable_runtime_compilation() const noexcept {
        return store.disable_runtime_compilation();
    }
};

struct SnapCounterSampleBuffer {
    struct SampledStats {
        uint64_t primitives = 0u;
        uint64_t vertex_invocations = 0u;
        uint64_t fragment_invocations = 0u;
        uint64_t compute_invocations = 0u;
    };

    SnapDevice* device = nullptr;
    apple8::CounterSampleBufferStore store;
    std::shared_ptr<GpuBo> gpu_ts_bo; ///< 64-bit 19.2 MHz CP_ALWAYS_ON_COUNTER ticks per sample
    std::vector<uint8_t> gpu_sampled_mask;
    std::vector<SampledStats> gpu_sampled_stats;
    mutable std::mutex mask_mu_;

    [[nodiscard]] uint32_t sample_count() const noexcept { return store.sample_count(); }
    [[nodiscard]] uint64_t sample_gpu_va(uint32_t index) const noexcept {
        if (!gpu_ts_bo || gpu_ts_bo->gpu_va == 0u || index >= sample_count()) return 0ull;
        return gpu_ts_bo->gpu_va + static_cast<uint64_t>(index) * sizeof(uint64_t);
    }
    void mark_gpu_sampled(uint32_t index,
                          uint64_t primitives = 0u,
                          uint64_t vertex_invocations = 0u,
                          uint64_t fragment_invocations = 0u,
                          uint64_t compute_invocations = 0u) noexcept {
        std::lock_guard<std::mutex> lock(mask_mu_);
        if (index < gpu_sampled_mask.size()) {
            gpu_sampled_mask[index] = 1u;
            if (index < gpu_sampled_stats.size()) {
                gpu_sampled_stats[index] =
                    SampledStats{primitives, vertex_invocations, fragment_invocations,
                                 compute_invocations};
            }
        }
    }
    size_t resolve_range(uint32_t start, uint32_t count, void* dst, size_t dst_bytes);
};

struct SnapRasterizationRateMap {
    SnapDevice* device = nullptr;
    apple8::RasterizationRateMapEngine engine;
    std::shared_ptr<GpuBo> param_bo;

    [[nodiscard]] apple8::Size3D screen_size() const noexcept { return engine.screen_size(); }
    [[nodiscard]] uint32_t layer_count() const noexcept { return engine.layer_count(); }
    [[nodiscard]] apple8::Size3D physical_granularity() const noexcept {
        return engine.physical_granularity();
    }
    [[nodiscard]] apple8::Size3D physical_size_for_layer(uint32_t layer) const noexcept {
        return engine.physical_size_for_layer(layer);
    }
    [[nodiscard]] apple8::RasterizationRateMapEngine::Float2 map_screen_to_physical(
        uint32_t layer, float sx, float sy) const noexcept {
        return engine.map_screen_to_physical(layer, sx, sy);
    }
    [[nodiscard]] apple8::RasterizationRateMapEngine::Float2 map_physical_to_screen(
        uint32_t layer, float px, float py) const noexcept {
        return engine.map_physical_to_screen(layer, px, py);
    }
    [[nodiscard]] apple8::SizeAndAlign parameter_buffer_size_and_align() const noexcept {
        return engine.parameter_buffer_size_and_align();
    }
    bool copy_parameter_data_to_buffer(const std::shared_ptr<SnapBuffer>& dst,
                                       uint64_t offset = 0u) const noexcept;
};

struct SnapResidencySet {
    SnapDevice* device = nullptr;
    apple8::ResidencySetEngine engine;
    mutable std::mutex bo_mu_;
    std::unordered_map<uint64_t, std::shared_ptr<GpuBo>> staged_bos_;
    std::vector<std::shared_ptr<GpuBo>> committed_bos_;

    explicit SnapResidencySet(SnapDevice* dev = nullptr, std::string label = {})
        : device(dev), engine(std::move(label)) {}

    void add_allocation(uint64_t alloc_id, uint64_t byte_size) {
        engine.add_allocation(alloc_id, byte_size);
    }
    void add_bo(uint64_t alloc_id, const std::shared_ptr<GpuBo>& bo, uint64_t byte_size) {
        if (bo && alloc_id != 0u) {
            std::lock_guard<std::mutex> lock(bo_mu_);
            staged_bos_[alloc_id] = bo;
        }
        engine.add_allocation(alloc_id, byte_size);
    }
    void add_buffer(const std::shared_ptr<SnapBuffer>& buf) {
        if (buf && buf->bo) {
            if (buf->bo->handle != 0u) {
                std::lock_guard<std::mutex> lock(bo_mu_);
                staged_bos_[buf->bo->handle] = buf->bo;
            }
            engine.add_allocation(buf->bo->handle, buf->length);
        }
    }
    void add_texture(const std::shared_ptr<SnapTexture>& tex) {
        if (tex && tex->bo) {
            if (tex->bo->handle != 0u) {
                std::lock_guard<std::mutex> lock(bo_mu_);
                staged_bos_[tex->bo->handle] = tex->bo;
            }
            engine.add_allocation(tex->bo->handle, tex->backing_bytes());
        }
    }
    void remove_allocation(uint64_t alloc_id) {
        {
            std::lock_guard<std::mutex> lock(bo_mu_);
            staged_bos_.erase(alloc_id);
        }
        engine.remove_allocation(alloc_id);
    }
    void remove_all_allocations() {
        {
            std::lock_guard<std::mutex> lock(bo_mu_);
            staged_bos_.clear();
        }
        engine.remove_all_allocations();
    }
    void commit() {
        {
            std::lock_guard<std::mutex> lock(bo_mu_);
            committed_bos_.clear();
            committed_bos_.reserve(staged_bos_.size());
            for (const auto& kv : staged_bos_) {
                if (kv.second) committed_bos_.push_back(kv.second);
            }
        }
        engine.commit();
    }
    [[nodiscard]] std::vector<std::shared_ptr<GpuBo>> committed_bos_snapshot() const {
        std::lock_guard<std::mutex> lock(bo_mu_);
        return committed_bos_;
    }
    void request_residency() noexcept { engine.request_residency(); }
    void end_residency() noexcept { engine.end_residency(); }
    [[nodiscard]] uint64_t allocated_size() const noexcept { return engine.allocated_size(); }
    [[nodiscard]] size_t committed_count() const noexcept { return engine.committed_count(); }
    [[nodiscard]] bool is_resident() const noexcept { return engine.is_resident(); }
};

struct SnapSparseTexture {
    std::shared_ptr<SnapTexture> texture;
    apple8::SparseTextureTable table;

    [[nodiscard]] apple8::Size3D tile_size() const noexcept { return table.tile_size(); }
    [[nodiscard]] uint32_t first_mipmap_in_tail() const noexcept {
        return table.first_mipmap_in_tail();
    }
    [[nodiscard]] uint64_t tail_size_in_bytes() const noexcept {
        return table.tail_size_in_bytes();
    }
    bool map_tile_region(uint32_t mip_level,
                         uint32_t slice,
                         const apple8::Region3D& tile_region,
                         uint64_t heap_id,
                         uint64_t heap_offset,
                         uint64_t heap_gpu_va) {
        return table.map_tile_region(mip_level, slice, tile_region, heap_id, heap_offset, heap_gpu_va);
    }
    bool unmap_tile_region(uint32_t mip_level,
                           uint32_t slice,
                           const apple8::Region3D& tile_region) {
        return table.unmap_tile_region(mip_level, slice, tile_region);
    }
};

struct SnapTilePipelineDesc {
    std::shared_ptr<SnapFunction> tile_fn;
    std::vector<std::pair<std::string, std::shared_ptr<SnapFunction>>> linked_functions;
    uint32_t color_formats[gmem::kMaxColorAttachments]{};
    uint32_t color_target_count = 1;
    uint32_t raster_sample_count = 1;
    bool threadgroup_size_matches_tile_size = true;
    uint32_t max_total_threads_per_threadgroup = 1024;
    bool fail_on_binary_archive_miss = false;
    std::vector<std::shared_ptr<SnapBinaryArchive>> binary_archives;
    std::vector<std::shared_ptr<SnapDynamicLibrary>> preloaded_libraries;
};

struct SnapTilePipeline {
    uint32_t pipe_id = 0;
    compiler::CompiledShader tile_shader;
    std::shared_ptr<GpuBo> tile_bo;
    uint64_t tile_gpu_va = 0;
    std::shared_ptr<GpuBo> tile_const_bo;
    uint64_t tile_const_gpu_va = 0ull;
    uint32_t raster_sample_count = 1;
    bool threadgroup_size_matches_tile_size = true;
    uint32_t max_total_threads_per_threadgroup = 1024;
    uint32_t imageblock_bytes_per_sample = 0;
    bool is_blur_or_glass = false;

    [[nodiscard]] uint64_t gpu_va() const noexcept {
        return (tile_gpu_va != 0ull) ? tile_gpu_va : (tile_bo ? tile_bo->gpu_va : 0ull);
    }

    [[nodiscard]] uint32_t thread_execution_width() const noexcept {
        return tile_shader.uses_simd_ops ? 32u : 64u;
    }
};

struct SnapFence {
    uint64_t fence_id = 0;
    std::atomic<uint64_t> generation{0};
};

class SnapDevice;

struct SnapSharedEvent {
    enum class Origin : uint8_t {
        LocalOnly = 0,        // Plain MTLEvent / unbacked local event (no IOSurfaceSharedEvent)
        LocalOwned = 1,       // Created locally via newSharedEvent[WithOptions:] (backed by IOSurfaceSharedEvent)
        ImportedExternal = 2, // Imported from external mach_port / MTLSharedEventHandle
    };

    std::mutex mu;
    std::condition_variable cv;
    uint64_t signaled_value = 0;
    uint64_t last_local_signaled_value = 0;
    std::function<void(uint64_t)> on_signal;
    std::function<uint64_t()> external_value;
    std::function<bool(uint64_t, uint64_t)> external_wait;
    uint64_t last_timeout_observed_val = 0;
    uint32_t consecutive_timeouts = 0;
    Origin origin = Origin::LocalOnly;
    bool ever_externally_signaled = false;
    std::atomic<uint32_t> pending_local_signals{0};
    /// v50: highest value whose signaling CB (this process, same KMD client) has already been
    /// written to the GPU ring with no trailing CPU work. SnapMetal submits every CB of a client on
    /// queue 0 and the KMD runs a client's submissions in FIFO order, so a later GPU consumer from
    /// the same client is ordered after that work without any CPU (or GPU) wait.
    uint64_t ring_submitted_value = 0;   // guarded by mu
    const void* ring_submitter = nullptr; // SnapDevice that submitted it; guarded by mu
    /// v50: successful cross-process waits (EWMA of the time actually spent waiting, in us).
    uint64_t ok_wait_ewma_us = 0;        // guarded by mu
    uint32_t ok_wait_n = 0;              // guarded by mu

    void set_signaled_value(uint64_t v) noexcept;
    [[nodiscard]] uint64_t current_signaled_value() noexcept;
    [[nodiscard]] bool is_signaled(uint64_t v) noexcept { return current_signaled_value() >= v; }
    [[nodiscard]] bool has_external_backing() noexcept;
    [[nodiscard]] bool should_fast_skip_gpu_wait(uint64_t v, SnapDevice* dev = nullptr) noexcept;
    bool wait_until(uint64_t v, uint64_t timeout_ms) noexcept;
    bool wait_for_gpu_queue(uint64_t v, uint64_t requested_timeout_ms,
                            SnapDevice* dev = nullptr,
                            bool* out_timed_out = nullptr) noexcept;
    bool wait_for_gpu_queue(uint64_t v, uint64_t requested_timeout_ms,
                            bool* out_timed_out) noexcept {
        return wait_for_gpu_queue(v, requested_timeout_ms, nullptr, out_timed_out);
    }
    /// Records that a CB signaling `v` was submitted to the ring by `submitter` (see above).
    void note_ring_submitted(uint64_t v, const void* submitter) noexcept;
    /// True when a GPU consumer submitted by `submitter` is already ordered after the work that
    /// signals `v` (same client, FIFO ring) -> the wait can be skipped entirely.
    [[nodiscard]] bool ring_ordered_before(uint64_t v, const void* submitter) noexcept;
    /// Wait cap (ms) for a proven cross-process producer. `consec` = consecutive timeouts so far,
    /// `ok_n` / `ok_ewma_us` = history of successful waits. Pure; unit-tested.
    [[nodiscard]] static uint64_t external_wait_cap_ms(uint32_t consec, uint32_t ok_n,
                                                       uint64_t ok_ewma_us) noexcept;
    /// EWMA update (1/8 weight) used for ok_wait_ewma_us. Pure; unit-tested.
    [[nodiscard]] static uint64_t ewma_update_us(uint64_t prev, uint32_t n, uint64_t sample_us) noexcept;
};

struct RenderPassAttachmentInput {
    std::shared_ptr<SnapTexture> texture;
    std::shared_ptr<SnapTexture> resolve_texture;
    uint32_t level = 0;
    uint32_t slice = 0;
    uint32_t depth_plane = 0;
    uint32_t resolve_level = 0;
    uint32_t resolve_slice = 0;
    uint32_t resolve_depth_plane = 0;
    gmem::LoadAction load = gmem::LoadAction::DontCare;
    gmem::StoreAction store = gmem::StoreAction::Store;
    float clear_rgba[4] = {0.0f, 0.0f, 0.0f, 1.0f};
    uint8_t clear_stencil = 0u;
};

struct RenderPassBeginDesc {
    uint32_t width = 0;
    uint32_t height = 0;
    RenderPassAttachmentInput colors[gmem::kMaxColorAttachments]{};
    RenderPassAttachmentInput depth{};
    RenderPassAttachmentInput stencil{};
    uint32_t tile_width = 0;
    uint32_t tile_height = 0;
    uint32_t imageblock_sample_length = 0;
    uint32_t threadgroup_memory_length = 0;
    // Apple4-Apple8 / Metal 3 extensions
    uint32_t render_target_array_length = 1u;
    std::shared_ptr<SnapBuffer> visibility_result_buffer;
    std::vector<a750::SamplePosition> sample_positions;
    std::shared_ptr<SnapRasterizationRateMap> rasterization_rate_map;
    bool opengl_mode = false;
};

struct TelemetrySnapshot {
    uint64_t commits = 0;
    uint64_t commit_failures = 0;
    uint64_t gpu_completed = 0;
    uint64_t passes = 0;
    uint64_t draws = 0;
    uint64_t dispatches = 0;
    uint64_t blits = 0;
    uint64_t pipelines = 0;
    uint64_t surface_textures = 0;
    uint64_t problems = 0;
    std::string last_error;
};

enum class SnapErrorCode : uint16_t {
    None = 0u,
    FuncMissing = 0x68e0u,
    PipeBadDesc = 0x68e1u,
    PipeVsDecode = 0x68e2u,
    PipeVsCodegen = 0x68e3u,
    PipeFsDecode = 0x68e4u,
    PipeFsCodegen = 0x68e5u,
    PipeCsCompile = 0x68e6u,
    PipeBoUpload = 0x68e7u,
    StageOverflow = 0x68e8u,
    SlotOverflow = 0x68e9u,
    ZeroGpuVa = 0x68eau,
    RenderPassFail = 0x68ebu,
    ComputeDispatchFail = 0x68ecu,
    BlitFail = 0x68edu,
    ShaderRegPressure = 0x68eeu,
    TexDescBindFail = 0x68efu,
    NoService = 0x68f1u,
    OpenIokit = 0x68f2u,
    MissingSelector = 0x68f3u,
    BoMap = 0x68f4u,
    PipeCompile = 0x68f5u,
    IosurfaceTex = 0x68f6u,
    KmdSubmit = 0x68f7u,
    WaitFence = 0x68f8u,
    Pm4Overflow = 0x68f9u,
    LibLoad = 0x68fau,
    UnsupportedFmt = 0x68fbu,
    DrawSkip = 0x68fcu,
    GopOpen = 0x68fdu,
    GopSwap = 0x68feu,
    GopPresent = 0x68ffu,
};

[[nodiscard]] const char* snap_error_name(SnapErrorCode code) noexcept;

struct ErrorRecord {
    SnapErrorCode code = SnapErrorCode::None;
    int32_t kr = 0;
    uint32_t count = 0;
    std::string detail;
};

class SnapCommandBuffer;

class SnapCommandQueue : public std::enable_shared_from_this<SnapCommandQueue> {
public:
    explicit SnapCommandQueue(SnapDevice* dev) : device_(dev) {}
    ~SnapCommandQueue();

    [[nodiscard]] std::shared_ptr<SnapCommandBuffer> create_command_buffer();
    [[nodiscard]] SnapDevice* device() const noexcept { return device_; }

    /// Reserves a FIFO completion slot in exact submission order (initially not ready until
    /// scheduled handlers finish), then `release_async_slot()` unblocks the worker to wait its fence.
    /// Returns true if queued asynchronously, false if queue is shutting down (caller finishes inline).
    bool reserve_async_slot(std::shared_ptr<SnapCommandBuffer> cb, bool has_trailing_cpu_ops);
    void release_async_slot(const SnapCommandBuffer* cb);

    /// Serializes KMD submit + FIFO slot reservation per queue so multi-threaded commits on the
    /// same queue execute completion handlers in exact submission order.
    [[nodiscard]] std::mutex& submit_mutex() noexcept { return submit_mu_; }

    /// Returns true when any in-flight async CB on this queue has pending trailing CPU ops.
    [[nodiscard]] bool has_pending_cpu_ops() const noexcept {
        return pending_cpu_cbs_.load(std::memory_order_acquire) != 0u;
    }

    /// Enqueues a CB whose `wait_events_` are not yet satisfied (or that follows another deferred CB
    /// on this queue) onto the FIFO deferred-submission worker so `commit()` stays non-blocking.
    bool enqueue_deferred_submit(std::shared_ptr<SnapCommandBuffer> cb);
    [[nodiscard]] bool has_deferred_submits() const noexcept {
        return deferred_count_.load(std::memory_order_acquire) != 0u;
    }
    /// Waits up to `timeout_ms` for previously queued deferred submits on this queue to reach KMD.
    void wait_deferred_submits_drained(uint64_t timeout_ms = 50u) noexcept;

    /// Waits until every command buffer submitted on this queue has completed.
    void wait_idle();

    /// Stops and joins the completion worker cleanly (called on teardown).
    void shutdown();

    [[nodiscard]] uint64_t last_gpu_end_ns() const noexcept {
        return last_gpu_end_ns_.load(std::memory_order_acquire);
    }
    void record_gpu_end_ns(uint64_t ns) noexcept {
        uint64_t prev = last_gpu_end_ns_.load(std::memory_order_relaxed);
        while (ns > prev && !last_gpu_end_ns_.compare_exchange_weak(
                                prev, ns, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        }
    }

private:
    void deferred_submit_loop();
    void worker_loop();

    SnapDevice* device_ = nullptr;
    std::mutex submit_mu_;
    std::mutex deferred_mu_;
    std::condition_variable deferred_cv_;
    std::condition_variable deferred_idle_cv_;
    std::deque<std::shared_ptr<SnapCommandBuffer>> deferred_submits_;
    std::atomic<uint32_t> deferred_count_{0};
    bool deferred_busy_ = false;
    bool deferred_stopping_ = false;
    bool* deferred_destroyed_flag_ = nullptr;
    std::thread deferred_worker_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable idle_cv_;
    struct PendingEntry {
        std::shared_ptr<SnapCommandBuffer> cb;
        bool has_cpu_ops = false;
        bool ready = false;
    };
    std::deque<PendingEntry> pending_;
    std::atomic<uint32_t> pending_cpu_cbs_{0};
    std::atomic<uint64_t> last_gpu_end_ns_{0};
    bool busy_ = false;
    bool stopping_ = false;
    bool* worker_destroyed_flag_ = nullptr;
    std::thread worker_;
};

class SnapCommandBuffer : public std::enable_shared_from_this<SnapCommandBuffer> {
public:
    explicit SnapCommandBuffer(SnapDevice* dev, std::weak_ptr<SnapCommandQueue> queue = {});
    ~SnapCommandBuffer();

    void rebind_queue(const std::shared_ptr<SnapCommandQueue>& q) noexcept { queue_ = q; }

    bool begin_render_pass(const RenderPassBeginDesc& pass);
    void render_set_pipeline(const std::shared_ptr<SnapRenderPipeline>& p);
    void note_draw_fs_stats() noexcept;
    void render_set_viewport(const a750::ViewportDesc& vp);
    void render_set_viewports(const a750::ViewportDesc* vps, uint32_t count);
    void render_set_scissor(const a750::ScissorRect& sc);
    void render_set_scissors(const a750::ScissorRect* scs, uint32_t count);
    void render_set_cull_mode(a750::CullMode cull);
    void render_set_front_face(a750::FrontFace ff);
    void render_set_triangle_fill_mode(a750::FillMode mode);
    void render_set_depth_bias(float bias, float slope_scale, float clamp);
    void render_set_depth_clip_clamp(bool clamp);
    void render_set_viewport_transform_enabled(bool enabled);
    void render_set_depth_test_bounds(float min_bound, float max_bound);
    void render_set_color_attachment_map(const uint32_t* physical_for_logical, uint32_t count);
    void render_set_sample_positions(const a750::SamplePosition* positions, uint32_t count);
    void render_set_vertex_amplification_count(uint32_t count,
                                               const uint32_t* view_mappings = nullptr,
                                               const uint32_t* rt_array_mappings = nullptr);
    void render_set_visibility_result_mode(uint32_t mode, uint64_t offset);
    void render_set_imageblock_width_height(uint32_t width, uint32_t height);
    void render_set_blend_color(float r, float g, float b, float a);
    void render_set_depth_stencil(const std::shared_ptr<SnapDepthStencil>& ds);
    void render_set_stencil_ref(uint8_t front_ref, uint8_t back_ref);
    void render_set_color_store_action(uint32_t index, gmem::StoreAction action);
    void render_set_depth_store_action(gmem::StoreAction action);
    void render_set_stencil_store_action(gmem::StoreAction action);
    void render_set_vertex_buffer(uint32_t index,
                                  const std::shared_ptr<SnapBuffer>& buf,
                                  uint64_t offset,
                                  uint32_t dynamic_stride = 0u);
    void render_set_vertex_buffer_offset(uint32_t index,
                                         uint64_t offset,
                                         uint32_t dynamic_stride = 0u,
                                         bool update_stride = false);
    void render_set_vertex_bytes(uint32_t index,
                                 const void* bytes,
                                 size_t len,
                                 uint32_t dynamic_stride = 0u);
    void render_set_fragment_buffer(uint32_t index, const std::shared_ptr<SnapBuffer>& buf, uint64_t offset);
    void render_set_fragment_buffer_offset(uint32_t index, uint64_t offset);
    void render_set_fragment_bytes(uint32_t index, const void* bytes, size_t len);
    void render_set_vertex_texture(uint32_t index, const std::shared_ptr<SnapTexture>& tex);
    void render_set_vertex_sampler(uint32_t index, const std::shared_ptr<SnapSampler>& samp);
    void render_set_fragment_texture(uint32_t index, const std::shared_ptr<SnapTexture>& tex);
    void render_set_fragment_sampler(uint32_t index, const std::shared_ptr<SnapSampler>& samp);
    void render_draw(a750::PrimitiveTopology topo, uint32_t vstart, uint32_t vcount, uint32_t inst_count, uint32_t base_inst);
    void render_draw_indexed(a750::PrimitiveTopology topo, a750::IndexType itype, const std::shared_ptr<SnapBuffer>& ibuf, uint64_t ib_offset, uint32_t index_count, uint32_t inst_count, int32_t base_vertex, uint32_t base_inst);
    void render_draw_indirect(a750::PrimitiveTopology topo,
                              const std::shared_ptr<SnapBuffer>& indirect_buf,
                              uint64_t indirect_offset);
    void render_draw_indexed_indirect(a750::PrimitiveTopology topo,
                                      a750::IndexType itype,
                                      const std::shared_ptr<SnapBuffer>& ibuf,
                                      uint64_t ib_offset,
                                      const std::shared_ptr<SnapBuffer>& indirect_buf,
                                      uint64_t indirect_offset);
    // Patch tessellation (Apple5+)
    void render_set_tessellation_factor_buffer(const std::shared_ptr<SnapBuffer>& buf,
                                               uint64_t offset,
                                               uint32_t instance_stride);
    void render_set_tessellation_factor_scale(float scale);
    void render_draw_patches(uint32_t num_control_points,
                             uint32_t patch_start,
                             uint32_t patch_count,
                             const std::shared_ptr<SnapBuffer>& patch_index_buf,
                             uint64_t patch_index_offset,
                             uint32_t inst_count,
                             uint32_t base_inst);
    void render_draw_indexed_patches(uint32_t num_control_points,
                                     uint32_t patch_start,
                                     uint32_t patch_count,
                                     const std::shared_ptr<SnapBuffer>& patch_index_buf,
                                     uint64_t patch_index_offset,
                                     const std::shared_ptr<SnapBuffer>& cp_index_buf,
                                     uint64_t cp_index_offset,
                                     uint32_t inst_count,
                                     uint32_t base_inst);
    // Object + Mesh shader pipeline (Apple7/8 / Metal 3)
    void render_set_mesh_pipeline(const std::shared_ptr<SnapMeshPipeline>& p);
    void render_set_object_buffer(uint32_t index, const std::shared_ptr<SnapBuffer>& buf, uint64_t offset);
    void render_set_object_buffer_offset(uint32_t index, uint64_t offset);
    void render_set_object_bytes(uint32_t index, const void* bytes, size_t len);
    void render_set_object_texture(uint32_t index, const std::shared_ptr<SnapTexture>& tex);
    void render_set_object_sampler(uint32_t index, const std::shared_ptr<SnapSampler>& samp);
    void render_set_object_threadgroup_memory_length(uint32_t bytes, uint32_t index);
    void render_set_mesh_buffer(uint32_t index, const std::shared_ptr<SnapBuffer>& buf, uint64_t offset);
    void render_set_mesh_buffer_offset(uint32_t index, uint64_t offset);
    void render_set_mesh_bytes(uint32_t index, const void* bytes, size_t len);
    void render_set_mesh_texture(uint32_t index, const std::shared_ptr<SnapTexture>& tex);
    void render_set_mesh_sampler(uint32_t index, const std::shared_ptr<SnapSampler>& samp);
    void render_draw_mesh_threadgroups(uint32_t groups_x, uint32_t groups_y, uint32_t groups_z,
                                       uint32_t obj_tg_x, uint32_t obj_tg_y, uint32_t obj_tg_z,
                                       uint32_t mesh_tg_x, uint32_t mesh_tg_y, uint32_t mesh_tg_z);
    void render_draw_mesh_threads(uint32_t threads_x, uint32_t threads_y, uint32_t threads_z,
                                  uint32_t obj_tg_x, uint32_t obj_tg_y, uint32_t obj_tg_z,
                                  uint32_t mesh_tg_x, uint32_t mesh_tg_y, uint32_t mesh_tg_z);
    void render_draw_mesh_threadgroups_indirect(const std::shared_ptr<SnapBuffer>& indirect_buf,
                                                uint64_t indirect_offset,
                                                uint32_t obj_tg_x, uint32_t obj_tg_y, uint32_t obj_tg_z,
                                                uint32_t mesh_tg_x, uint32_t mesh_tg_y, uint32_t mesh_tg_z);
    // Hardware Ray Tracing resource bindings in Render
    void render_set_vertex_acceleration_structure(uint32_t index, const std::shared_ptr<SnapAccelerationStructure>& as);
    void render_set_fragment_acceleration_structure(uint32_t index, const std::shared_ptr<SnapAccelerationStructure>& as);
    void render_set_vertex_visible_function_table(uint32_t index, const std::shared_ptr<SnapVisibleFunctionTable>& vft);
    void render_set_fragment_visible_function_table(uint32_t index, const std::shared_ptr<SnapVisibleFunctionTable>& vft);
    void render_set_vertex_intersection_function_table(uint32_t index, const std::shared_ptr<SnapIntersectionFunctionTable>& ift);
    void render_set_fragment_intersection_function_table(uint32_t index, const std::shared_ptr<SnapIntersectionFunctionTable>& ift);
    // Render ICB execution & GPU Counter sampling
    void render_execute_commands_in_buffer(const std::shared_ptr<SnapIndirectCommandBuffer>& icb,
                                           uint32_t start,
                                           uint32_t count);
    void render_sample_counters_in_buffer(const std::shared_ptr<SnapCounterSampleBuffer>& csb,
                                          uint32_t sample_index,
                                          bool barrier = true);
    void render_set_tile_pipeline(const std::shared_ptr<SnapTilePipeline>& p);
    void render_set_tile_buffer(uint32_t index, const std::shared_ptr<SnapBuffer>& buf, uint64_t offset);
    void render_set_tile_buffer_offset(uint32_t index, uint64_t offset);
    void render_set_tile_bytes(uint32_t index, const void* bytes, size_t len);
    void render_set_tile_texture(uint32_t index, const std::shared_ptr<SnapTexture>& tex);
    void render_set_tile_sampler(uint32_t index, const std::shared_ptr<SnapSampler>& samp);
    void render_set_threadgroup_memory_length(uint32_t bytes, uint32_t offset, uint32_t index);
    void render_dispatch_threads_per_tile(uint32_t width, uint32_t height,
                                          bool has_region = false,
                                          uint32_t rx = 0, uint32_t ry = 0,
                                          uint32_t rw = 0, uint32_t rh = 0);
    void render_update_fence(const std::shared_ptr<SnapFence>& fence);
    void render_wait_fence(const std::shared_ptr<SnapFence>& fence);
    void render_memory_barrier();
    bool end_render_pass();

    bool begin_compute_pass(bool concurrent = false);
    void compute_set_pipeline(const std::shared_ptr<SnapComputePipeline>& p);
    void compute_set_buffer(uint32_t index, const std::shared_ptr<SnapBuffer>& buf, uint64_t offset);
    void compute_set_buffer_offset(uint32_t index, uint64_t offset);
    void compute_set_bytes(uint32_t index, const void* bytes, size_t len);
    void compute_set_texture(uint32_t index, const std::shared_ptr<SnapTexture>& tex);
    void compute_set_sampler(uint32_t index, const std::shared_ptr<SnapSampler>& samp);
    void compute_set_acceleration_structure(uint32_t index, const std::shared_ptr<SnapAccelerationStructure>& as);
    void compute_set_visible_function_table(uint32_t index, const std::shared_ptr<SnapVisibleFunctionTable>& vft);
    void compute_set_intersection_function_table(uint32_t index, const std::shared_ptr<SnapIntersectionFunctionTable>& ift);
    void compute_set_threadgroup_memory_length(uint32_t bytes, uint32_t index);
    void compute_set_imageblock_width_height(uint32_t width, uint32_t height);
    void compute_set_stage_in_region(uint32_t x, uint32_t y, uint32_t z,
                                     uint32_t width, uint32_t height, uint32_t depth);
    void compute_dispatch(uint32_t groups_x, uint32_t groups_y, uint32_t groups_z, uint32_t local_x, uint32_t local_y, uint32_t local_z);
    void compute_dispatch_threads(uint32_t grid_x, uint32_t grid_y, uint32_t grid_z, uint32_t local_x, uint32_t local_y, uint32_t local_z);
    void compute_dispatch_indirect(const std::shared_ptr<SnapBuffer>& indirect_buf,
                                   uint64_t indirect_offset,
                                   uint32_t local_x,
                                   uint32_t local_y,
                                   uint32_t local_z);
    void compute_execute_commands_in_buffer(const std::shared_ptr<SnapIndirectCommandBuffer>& icb,
                                            uint32_t start,
                                            uint32_t count);
    void compute_sample_counters_in_buffer(const std::shared_ptr<SnapCounterSampleBuffer>& csb,
                                           uint32_t sample_index,
                                           bool barrier = true);
    void compute_update_fence(const std::shared_ptr<SnapFence>& fence);
    void compute_wait_fence(const std::shared_ptr<SnapFence>& fence);
    void compute_memory_barrier();
    bool end_compute_pass();

    bool begin_blit_pass();
    void blit_copy_buffer(const std::shared_ptr<SnapBuffer>& src, uint64_t src_off, const std::shared_ptr<SnapBuffer>& dst, uint64_t dst_off, uint64_t size);
    void blit_fill_buffer(const std::shared_ptr<SnapBuffer>& dst, uint64_t offset, uint64_t length, uint8_t value);
    void blit_copy_texture(const std::shared_ptr<SnapTexture>& src, const std::shared_ptr<SnapTexture>& dst);
    void blit_copy_texture_region(const std::shared_ptr<SnapTexture>& src,
                                  uint32_t src_slice,
                                  uint32_t src_level,
                                  uint32_t src_x,
                                  uint32_t src_y,
                                  uint32_t width,
                                  uint32_t height,
                                  const std::shared_ptr<SnapTexture>& dst,
                                  uint32_t dst_slice,
                                  uint32_t dst_level,
                                  uint32_t dst_x,
                                  uint32_t dst_y);
    void blit_copy_buffer_to_texture(const std::shared_ptr<SnapBuffer>& src,
                                     uint64_t src_offset,
                                     uint32_t src_bytes_per_row,
                                     uint32_t src_bytes_per_image,
                                     uint32_t width,
                                     uint32_t height,
                                     uint32_t depth,
                                     const std::shared_ptr<SnapTexture>& dst,
                                     uint32_t dst_slice,
                                     uint32_t dst_level,
                                     uint32_t dst_x,
                                     uint32_t dst_y,
                                     uint32_t dst_z,
                                     uint32_t blit_options = 0u);
    void blit_copy_texture_to_buffer(const std::shared_ptr<SnapTexture>& src,
                                     uint32_t src_slice,
                                     uint32_t src_level,
                                     uint32_t src_x,
                                     uint32_t src_y,
                                     uint32_t src_z,
                                     uint32_t width,
                                     uint32_t height,
                                     uint32_t depth,
                                     const std::shared_ptr<SnapBuffer>& dst,
                                     uint64_t dst_offset,
                                     uint32_t dst_bytes_per_row,
                                     uint32_t dst_bytes_per_image,
                                     uint32_t blit_options = 0u);
    void blit_generate_mipmaps(const std::shared_ptr<SnapTexture>& tex);
    /// Directly emits GPU 3D bilinear mipmap generation passes into the PM4 stream.
    bool emit_gpu_generate_mipmaps(const std::shared_ptr<SnapTexture>& tex);
    void blit_update_fence(const std::shared_ptr<SnapFence>& fence);
    void blit_wait_fence(const std::shared_ptr<SnapFence>& fence);
    void blit_reset_commands_in_buffer(const std::shared_ptr<SnapIndirectCommandBuffer>& icb,
                                       uint32_t start,
                                       uint32_t count);
    void blit_copy_commands_in_buffer(const std::shared_ptr<SnapIndirectCommandBuffer>& src,
                                      uint32_t src_start,
                                      const std::shared_ptr<SnapIndirectCommandBuffer>& dst,
                                      uint32_t dst_start,
                                      uint32_t count);
    void blit_sample_counters_in_buffer(const std::shared_ptr<SnapCounterSampleBuffer>& csb,
                                        uint32_t sample_index,
                                        bool barrier = true);
    void blit_resolve_counters(const std::shared_ptr<SnapCounterSampleBuffer>& csb,
                               uint32_t start,
                               uint32_t count,
                               const std::shared_ptr<SnapBuffer>& dst_buf,
                               uint64_t dst_offset);
    bool end_blit_pass();

    // Acceleration Structure Command Encoder (Apple6-Apple8 Hardware Ray Tracing)
    bool begin_accel_struct_pass();
    bool accel_build_blas(const std::shared_ptr<SnapAccelerationStructure>& dst_as,
                          const apple8::BlasBuildDesc& desc,
                          const std::shared_ptr<SnapBuffer>& scratch_buf = nullptr,
                          uint64_t scratch_offset = 0u);
    bool accel_build_tlas(const std::shared_ptr<SnapAccelerationStructure>& dst_as,
                          const apple8::TlasBuildDesc& desc,
                          const std::shared_ptr<SnapBuffer>& scratch_buf = nullptr,
                          uint64_t scratch_offset = 0u);
    bool accel_refit_blas(const std::shared_ptr<SnapAccelerationStructure>& src_as,
                          const std::shared_ptr<SnapAccelerationStructure>& dst_as,
                          const apple8::BlasBuildDesc& desc,
                          const std::shared_ptr<SnapBuffer>& scratch_buf = nullptr,
                          uint64_t scratch_offset = 0u);
    bool accel_copy(const std::shared_ptr<SnapAccelerationStructure>& src_as,
                    const std::shared_ptr<SnapAccelerationStructure>& dst_as);
    bool accel_copy_and_compact(const std::shared_ptr<SnapAccelerationStructure>& src_as,
                                const std::shared_ptr<SnapAccelerationStructure>& dst_as);
    bool accel_write_compacted_size(const std::shared_ptr<SnapAccelerationStructure>& src_as,
                                    const std::shared_ptr<SnapBuffer>& dst_buf,
                                    uint64_t dst_offset);
    void accel_update_fence(const std::shared_ptr<SnapFence>& fence);
    void accel_wait_fence(const std::shared_ptr<SnapFence>& fence);
    void accel_sample_counters_in_buffer(const std::shared_ptr<SnapCounterSampleBuffer>& csb,
                                         uint32_t sample_index,
                                         bool barrier = true);
    bool end_accel_struct_pass();

    void use_residency_set(const std::shared_ptr<SnapResidencySet>& rs);

    void encode_signal_event(const std::shared_ptr<SnapSharedEvent>& ev, uint64_t value);
    void track_buffer(const std::shared_ptr<SnapBuffer>& buf);
    void track_texture(const std::shared_ptr<SnapTexture>& tex);
    void track_bo(const std::shared_ptr<GpuBo>& bo);
    void note_gpu_write_bo(const std::shared_ptr<GpuBo>& bo);
    void note_use_resource_bo(const std::shared_ptr<GpuBo>& bo,
                              bool is_read,
                              bool is_write,
                              bool is_compute);
    void encode_wait_event(const std::shared_ptr<SnapSharedEvent>& ev, uint64_t value,
                           uint32_t timeout_ms = 64u);
    void add_scheduled_handler(std::function<void()> fn);
    void add_completed_handler(std::function<void()> fn);

    bool commit();
    bool execute_deferred_submit();
    bool wait_until_scheduled();
    bool wait_until_completed();

    /// Executes fence wait, trailing CPU blits, shared-event signals, BO recycling, and completion
    /// handlers (called on the queue worker thread for async GPU commits, or inline otherwise).
    /// `prev_gpu_end_ns` is the prior CB's true completion timestamp from the queue worker so
    /// pipelined CBs never double-count the previous CB's GPU time in `GPUStartTime..GPUEndTime`.
    bool finish_completion(uint64_t prev_gpu_end_ns = 0ull);

    [[nodiscard]] uint32_t status() const noexcept { return status_.load(std::memory_order_acquire); }
    [[nodiscard]] double kernel_start_time() const noexcept;
    [[nodiscard]] double kernel_end_time() const noexcept;
    [[nodiscard]] double gpu_start_time() const noexcept;
    [[nodiscard]] double gpu_end_time() const noexcept;
    [[nodiscard]] uint64_t gpu_end_ns_raw() const noexcept {
        return gpu_end_ns_.load(std::memory_order_acquire);
    }
    [[nodiscard]] std::string error_message() const {
        std::lock_guard<std::mutex> lock(error_mu_);
        return error_msg_;
    }
    [[nodiscard]] size_t ib_size_dwords() const noexcept { return pm4_.size_dwords(); }
    [[nodiscard]] const std::vector<uint32_t>& ib_dwords() const noexcept { return ib_dwords_; }
    [[nodiscard]] const std::shared_ptr<GpuBo>& stage_bo() const noexcept { return stage_bo_; }
    [[nodiscard]] const std::shared_ptr<GpuBo>& ib_bo() const noexcept { return ib_bo_; }
    /// Tests: take the stage / IB BO the way encoding and commit do.
    uint64_t stage_bytes_for_test(const void* data, size_t bytes) noexcept { return stage_bytes(data, bytes, 64u); }
    bool ensure_ib_bo_for_test(size_t bytes) { return ensure_ib_bo_capacity(bytes); }
    /// The command buffer's main PM4 stream so far.
    [[nodiscard]] std::vector<uint32_t> pm4_words_for_test() const {
        return std::vector<uint32_t>(pm4_.data(), pm4_.data() + pm4_.size_dwords());
    }
    [[nodiscard]] uint32_t cb_ckpt_slot_offset() const noexcept { return cb_ckpt_slot_off_; }
    [[nodiscard]] uint64_t cb_ckpt_gpu_va() const noexcept;
    [[nodiscard]] void* cb_ckpt_cpu_ptr() const noexcept;
    [[nodiscard]] uint32_t xr10_skipped_unpacks_for_test() const noexcept {
        return cb_xr10_skipped_unpacks_;
    }
    [[nodiscard]] size_t pending_xr10_copybacks_for_test() const noexcept {
        return cb_pending_xr10_copybacks_.size();
    }
    [[nodiscard]] const a750::RenderPassTargetDesc& active_hw_pass_for_test() const noexcept {
        return active_hw_pass_;
    }
    [[nodiscard]] const std::vector<std::shared_ptr<GpuBo>>& tracked_bos_for_test() const noexcept {
        return tracked_bos_;
    }
    [[nodiscard]] const std::vector<std::shared_ptr<GpuBo>>& gpu_write_bos_for_test() const noexcept {
        return gpu_write_bos_;
    }
    void track_bo_for_test(const std::shared_ptr<GpuBo>& bo) { track_bo(bo); }
    void note_gpu_write_bo_for_test(const std::shared_ptr<GpuBo>& bo) { note_gpu_write_bo(bo); }
    [[nodiscard]] uint32_t vsc_passes_for_test() const noexcept {
        return cb_vsc_passes_;
    }
    /// Host tests replay the inline GPU copies (rotate / XR10 / raw) a command buffer emits: each
    /// one is logged here, in emission order, once the log is switched on. `mode` is the
    /// InlineCopyMode value (7 / 8 / 9 = rotate 90 / 270 / 180).
    struct InlineCopyRecord {
        uint8_t mode = 0u;
        uint64_t src_va = 0u, dst_va = 0u;
        uint32_t width = 0u, height = 0u, src_pitch = 0u, dst_pitch = 0u;
        uint8_t turn = 0u; ///< rotated surface: 7 / 8 / 9 as above, with `mode` = 7..9 or an XR10 conversion
        uint32_t cpp = 0u;
        uint32_t params[16]{}; ///< the kernel's constants, for copies that use the turned kernels
    };
    void enable_inline_copy_log_for_test() noexcept { inline_copy_log_on_ = true; }
    [[nodiscard]] std::vector<InlineCopyRecord>& inline_copy_log_for_test() noexcept { return inline_copy_log_; }
    /// What a draw sampling `tex` binds (the texture itself, or its upright / unpacked shadow).
    [[nodiscard]] std::shared_ptr<SnapTexture> resolve_sample_texture_for_test(const std::shared_ptr<SnapTexture>& tex) {
        return resolve_tpl1_sample_texture(tex);
    }
    [[nodiscard]] size_t pending_rot_copybacks_for_test() const noexcept { return cb_pending_rot_copybacks_.size(); }
    [[nodiscard]] uint32_t rot_skipped_unpacks_for_test() const noexcept { return cb_rot_skipped_unpacks_; }
    [[nodiscard]] uint32_t cpu_blit_mask_for_test() const noexcept { return cb_cpu_blit_mask_; }
    /// The `H27-SM-ROT` draw line for the state bound right now (what a draw call would log).
    void rot_diag_note_draw_for_test(uint32_t first, uint32_t count) {
        if (rot_diag_on_) rot_diag_note_draw("draw", first, count, 1u, 0, false);
        else if (rot_diag_watch_) rot_diag_check_draw("draw", first, count, 1u, 0, false);
    }
    [[nodiscard]] bool rot_diag_on_for_test() const noexcept { return rot_diag_on_; }
    /// InlineCopyMode values used to unpack / pack a texture of this rotation.
    static void rot_copy_modes_for_test(uint32_t rotation, uint8_t* unpack, uint8_t* pack) noexcept {
        if (unpack) *unpack = static_cast<uint8_t>(rot_unpack_mode(rotation));
        if (pack) *pack = static_cast<uint8_t>(rot_pack_mode(rotation));
    }
    void add_precommit_ns(uint64_t ns) noexcept { cb_precommit_ns_ += ns; }

private:
    void note_encode_start() noexcept;
    enum class FlushState : uint8_t {
        Ok = 0,
        ClippedSkip = 1,
        Error = 2,
    };
    bool init_arena();
    bool ensure_ib_bo_capacity(size_t need_bytes);
    uint64_t stage_bytes(const void* data, size_t bytes, size_t align = 64u) noexcept;
    uint64_t stage_bytes_zero_padded(const void* data, size_t bytes, size_t pad_align = 64u,
                                     size_t* out_padded_len = nullptr) noexcept;
    void track_iosurface(void* base, size_t bytes);
    void flush_tracked_for_gpu() noexcept;
    void flush_tracked_for_cpu() noexcept;
    bool flush_ccu_to_uche_if_needed(bool force_all = false) noexcept;
    enum CpuBlitReasonBit : uint32_t {
        kCpuBlitVisibility = 1u << 0u,
        kCpuBlitCopyTex = 1u << 1u,
        kCpuBlitBufToTex = 1u << 2u,
        kCpuBlitTexToBuf = 1u << 3u,
        kCpuBlitCopyBuf = 1u << 4u,
        kCpuBlitFillBuf = 1u << 5u,
        kCpuBlitGenMipmaps = 1u << 6u,
        kCpuBlitResolveCounters = 1u << 7u,
        kCpuBlitAccelBuild = 1u << 8u,
        kCpuBlitAccelCopy = 1u << 9u,
        kCpuBlitOther = 1u << 10u,
    };
    void seal_open_gpu_segment(bool is_final_cb_end = false);
    void enqueue_cpu_blit_op(std::function<void()> fn, uint32_t reason_bit = kCpuBlitOther);
    bool try_compute_fixed_vert_bbox(a750::PrimitiveTopology topo,
                                     uint32_t first_vertex,
                                     uint32_t count,
                                     uint32_t inst_count,
                                     uint32_t base_inst,
                                     bool indexed,
                                     const std::shared_ptr<SnapBuffer>& ibuf,
                                     uint64_t ib_offset,
                                     bool index_u32,
                                     int32_t base_vertex,
                                     uint32_t out_rect[4]) const noexcept;
    FlushState flush_render_state_and_descriptors(const uint32_t* draw_bbox_px = nullptr);
    bool flush_render_state_and_descriptors_impl(const uint32_t* draw_bbox_px = nullptr);
    bool rebegin_split_render_pass();
    bool flush_single_draw_if_live();
    bool flush_pending_rot_copybacks(bool at_cb_end = false);
    bool flush_pending_xr10_copybacks(bool at_cb_end = false);
    void invalidate_xr10_bo(const std::shared_ptr<GpuBo>& bo, bool invalidate_valid = true) noexcept;

    void release_gpu_use_counters() noexcept;
    void release_runtime_resources() noexcept;
    bool wait_fence_with_budget(uint64_t fence, bool is_compute_heavy, bool* out_timed_out = nullptr) noexcept;
    void quarantine_cb_bos(uint64_t fence, bool ensure_submitted_inc) noexcept;
    void set_error_message(std::string msg) noexcept;

    SnapDevice* device_ = nullptr;
    std::weak_ptr<SnapCommandQueue> queue_;
    std::shared_ptr<GpuBo> ib_bo_;
    std::shared_ptr<GpuBo> stage_bo_;
    size_t stage_cursor_ = 0;
    size_t stage_retired_bytes_ = 0; ///< bytes staged in stage BOs this command buffer already filled
    bool ensure_stage_bo(size_t need_bytes) noexcept;
    /// Size of the next stage BO when the current one is full: doubling, up to the 2 MiB chunk.
    [[nodiscard]] size_t next_stage_chunk_bytes() const noexcept {
        const size_t cur = stage_bo_ ? static_cast<size_t>(stage_bo_->bytes) : 0u;
        return std::min<size_t>(2u * 1024u * 1024u, std::max<size_t>(cur * 2u, 64u * 1024u));
    }

    std::vector<uint32_t> ib_dwords_;
    Pm4Stream pm4_;
    bool in_render_ = false;
    bool in_compute_ = false;
    bool in_blit_ = false;
    bool in_accel_struct_ = false;
    bool preamble_emitted_ = false;
    bool static_3d_emitted_ = false;
    bool cb_bv_preamble_emitted_ = false;
    bool cb_bv_3d_initialized_ = false;
    bool cb_used_concurrent_binning_ = false;
    bool cb_had_br_work_since_bv_sync_ = false;
    bool prev_pass_had_shader_store_ = false;
    bool pass_vs_reads_gpu_written_bo_ = false;
    bool pass_needs_pre_uche_inval_ = false;
    bool pass_vs_reads_uche_stale_bo_ = false;
    uint32_t cb_vsc_unsynced_passes_ = 0u;
    bool pass_had_shader_store_ = false;
    bool pass_has_vs_uav_store_ = false;
    bool pass_had_a2d_clear_ = false;
    a750::A750GraphicsEncoder::VscSdsRewriteState vsc_bin_sds_state_{};
    a750::A750GraphicsEncoder::VscSdsRewriteState vsc_tile_sds_state_{};
    std::vector<std::pair<uint64_t, uint32_t>> vsc_tile_segs_scratch_;
    bool seg_needs_uche_flush_ = false;
    SmallHandleSet ccu_dirty_color_bos_;
    SmallHandleSet ccu_dirty_depth_bos_;
    SmallHandleSet uche_stale_rt_bos_;
    struct CbBoCleanRange {
        uint64_t handle = 0ull;
        uint64_t lo = 0ull;
        uint64_t hi = 0ull;
        bool full_needed = false;
    };
    std::vector<CbBoCleanRange> cb_bo_clean_ranges_;
    bool cb_has_indirect_bo_access_ = false;
    void note_bo_read_range(const std::shared_ptr<GpuBo>& bo,
                            uint64_t lo,
                            uint64_t hi,
                            bool full_needed = false) noexcept {
        if (!bo || bo->handle == 0u || !bo->cpu_writable_noncoherent || bo->imported) return;
        const uint64_t limit = (bo->logical_bytes > 0u && bo->logical_bytes < bo->bytes)
                                   ? bo->logical_bytes
                                   : bo->bytes;
        if (limit == 0u) return;
        if (lo > limit) lo = limit;
        if (hi > limit) hi = limit;
        if (!full_needed && lo >= hi) return;
        for (auto& r : cb_bo_clean_ranges_) {
            if (r.handle == bo->handle) {
                if (full_needed) {
                    r.full_needed = true;
                    r.lo = 0u;
                    r.hi = limit;
                } else if (!r.full_needed) {
                    if (lo < r.lo) r.lo = lo;
                    if (hi > r.hi) r.hi = hi;
                }
                return;
            }
        }
        cb_bo_clean_ranges_.push_back(CbBoCleanRange{
            bo->handle, full_needed ? 0u : lo, full_needed ? limit : hi, full_needed});
    }
    bool invalidate_uche_if_any_stale() noexcept;
    bool ensure_texture_decompressed_for_uav(const std::shared_ptr<SnapTexture>& tex,
                                             bool is_write = true) noexcept;
    // Per-CB unpacked plane deduplication keyed by (bo_handle, base_offset) so Plane 0 (Y) and
    // Plane 1 (UV) of 2-plane video IOSurfaces sharing one BO handle never alias each other!
    struct PlaneKey {
        uint64_t bo_handle = 0ull;
        uint32_t base_offset = 0u;
    };
    std::vector<PlaneKey> ccu_unpacked_planes_;
    [[nodiscard]] bool is_plane_unpacked(uint64_t bo_h, uint32_t base_off) const noexcept {
        for (const auto& k : ccu_unpacked_planes_) {
            if (k.bo_handle == bo_h && k.base_offset == base_off) return true;
        }
        return false;
    }
    void mark_plane_unpacked(uint64_t bo_h, uint32_t base_off) {
        if (!is_plane_unpacked(bo_h, base_off)) {
            ccu_unpacked_planes_.push_back(PlaneKey{bo_h, base_off});
        }
    }
    void erase_unpacked_bo(uint64_t bo_h) noexcept {
        for (size_t i = 0u; i < ccu_unpacked_planes_.size();) {
            if (ccu_unpacked_planes_[i].bo_handle == bo_h) {
                ccu_unpacked_planes_[i] = ccu_unpacked_planes_.back();
                ccu_unpacked_planes_.pop_back();
            } else {
                ++i;
            }
        }
    }
    void clear_unpacked_planes() noexcept { ccu_unpacked_planes_.clear(); }
    std::vector<std::shared_ptr<GpuBo>> gpu_write_bos_;
    SmallHandleSet gpu_write_bo_handles_;

    // Segmented Pass IB2 Recorder for FlexRender GMEM + In-Bin Apple Tile Shaders:
    bool pass_buffered_ = false;
    bool pass_needs_pre_ccu_flush_ = false;
    bool pass_has_fb_fetch_ = false;
    uint8_t pass_fb_fetch_mask_ = 0u;
    uint8_t pass_color_written_mask_ = 0u;
    bool pass_has_dual_src_ = false;
    bool pass_uses_depth_ = false;
    bool pass_uses_stencil_ = false;
    bool pass_has_frag_uav_store_ = false;
    bool cb_writes_iosurface_rt_ = false;
    bool pass_has_rog_ = false;
    bool pass_has_explicit_ib_ = false;
    bool pass_has_tile_shader_ = false;
    uint8_t pass_tile_color_mask_ = 0u;
    bool pass_tile_unknown_color_ = false;
    bool pass_has_memoryless_ = false;
    bool pass_uses_tile_consts_ = false;
    bool pass_uses_vsc_ = false;
    const char* pass_blur_fs_name_ = nullptr;
    uint32_t pass_blur_pipe_id_ = 0u;
    bool pass_blur_is_tile_ = false;
    const char* pass_heaviest_fs_name_ = nullptr;
    uint32_t pass_heaviest_fs_il_ = 0u;
    bool pass_dirty_valid_ = false;
    uint32_t pass_dirty_x0_ = 0u;
    uint32_t pass_dirty_y0_ = 0u;
    uint32_t pass_dirty_x1_ = 0u;
    uint32_t pass_dirty_y1_ = 0u;
    /// Per-RT 8x8 tile-grid dirty tracking since the last fb_fetch barrier so opposite-corner /
    /// disjoint UI cards never expand a single union AABB to fullscreen and skip redundant WFIs!
    uint8_t pass_fb_dirty_rt_mask_ = 0u;
    std::array<uint64_t, gmem::kMaxColorAttachments> pass_fb_dirty_grid_{};
    uint8_t pass_fb_noncoh_dirty_rt_mask_ = 0u;
    std::array<uint64_t, gmem::kMaxColorAttachments> pass_fb_noncoh_dirty_grid_{};
    bool last_pass_was_gmem_ = false;
    bool sds_active_ = false;
    bool pass_used_sds_ = false;
    bool pass_all_draws_have_binning_sds_ = true;
    bool pass_had_vs_store_ = false;
    bool ccu_needs_invalidate_ = false;
    struct UnalignedRtShadow {
        uint32_t att_idx = 0;
        bool is_resolve = false;
        std::shared_ptr<SnapTexture> real_tex;
        uint32_t real_level = 0;
        uint32_t real_slice = 0;
        uint32_t real_depth_plane = 0;
        std::shared_ptr<SnapTexture> shadow_tex;
        bool xr10_conv = false;
        bool ycbcr_2p_conv = false;
    };
    struct UavShadowCopyback {
        std::shared_ptr<SnapTexture> real_tex;
        std::shared_ptr<SnapTexture> shadow_tex;
        bool is_raw_xr10 = false;
        bool is_2p_ycbcr = false;
    };
    std::vector<UnalignedRtShadow> pass_unaligned_shadows_;
    std::vector<UavShadowCopyback> pass_tile_uav_shadows_;
    /// Rotated surfaces whose shadow holds this command buffer's live pixels: BO handle -> the
    /// wrapper object whose shadow it is. Several wrappers of one IOSurface share the BO and each
    /// has a shadow of its own, so "the BO was unpacked" says nothing about another wrapper's shadow.
    struct RotOwnerEntry {
        uint64_t bo_handle = 0ull;
        uint32_t base_offset = 0u;
        const SnapTexture* tex = nullptr;
    };
    std::vector<RotOwnerEntry> cb_rot_shadow_owner_;
    [[nodiscard]] const SnapTexture* rot_shadow_owner(uint64_t bo_handle, uint32_t base_offset = 0u) const noexcept {
        for (const auto& e : cb_rot_shadow_owner_) {
            if (e.bo_handle == bo_handle && e.base_offset == base_offset) return e.tex;
        }
        return nullptr;
    }
    void set_rot_shadow_owner(uint64_t bo_handle, const SnapTexture* tex, uint32_t base_offset = 0u) {
        for (auto& e : cb_rot_shadow_owner_) {
            if (e.bo_handle == bo_handle && e.base_offset == base_offset) {
                e.tex = tex;
                return;
            }
        }
        cb_rot_shadow_owner_.push_back(RotOwnerEntry{bo_handle, base_offset, tex});
    }
    void clear_rot_shadow_owner(uint64_t bo_handle, uint32_t base_offset = 0u) noexcept {
        for (auto& e : cb_rot_shadow_owner_) {
            if (e.bo_handle == bo_handle && e.base_offset == base_offset) {
                e = cb_rot_shadow_owner_.back();
                cb_rot_shadow_owner_.pop_back();
                return;
            }
        }
    }
    /// Call before `tex` reads or replaces its BO's contents: if another wrapper object of the same
    /// BO has a rotated shadow that is newer than the BO (write-back still pending), the write-back
    /// is emitted first, and that wrapper stops being the BO's shadow owner. Costs nothing unless a
    /// rotated shadow of this BO is live in this command buffer.
    void sync_rot_bo_for(const SnapTexture* tex);
    /// Call before physical unrotated GPU/CPU access (TPL1 sample, UAV read/write, Blit) to a
    /// texture whose BO may have a pending rotated RT copyback. Always flushes any pending
    /// copyback matching `(bo, base_offset)` — including `tex` itself — so physical DRAM holds
    /// the latest rendered pixels. If `is_write` is true (or another wrapper owns the RT shadow),
    /// invalidates the cached RT shadow owner; read-only self-sampling preserves `rt_shadow` so
    /// a subsequent `LoadAction::Load` render pass avoids redundant unpack.
    void flush_rot_bo_for_physical_access(const SnapTexture* tex, bool is_write);
    struct PendingRotCopyback {
        std::shared_ptr<SnapTexture> real_tex;
        std::shared_ptr<SnapTexture> shadow_tex;
        bool dirty_valid = false;
        uint32_t dirty_x0 = 0u;
        uint32_t dirty_y0 = 0u;
        uint32_t dirty_x1 = 0u;
        uint32_t dirty_y1 = 0u;
    };
    std::vector<PendingRotCopyback> cb_pending_rot_copybacks_;
    SmallHandleSet cb_xr10_shadow_valid_;
    struct PendingXr10Copyback {
        std::shared_ptr<SnapTexture> real_tex;
        std::shared_ptr<SnapTexture> shadow_tex;
    };
    std::vector<PendingXr10Copyback> cb_pending_xr10_copybacks_;
    enum class InlineCopyMode : uint8_t {
        RawCopy = 0,
        Xr10Bgra64Unpack = 1,
        Xr10Bgra64Pack = 2,
        Xr10Bgr32Unpack = 3,
        Xr10Bgr32Pack = 4,
        Xr10Bgr32A8Unpack = 5,
        Xr10Bgr32A8Pack = 6,
        Rotate90 = 7,
        Rotate270 = 8,
        Rotate180 = 9,
        Nv12ToRgba8Unpack = 10,
        P010ToRgba8Unpack = 11,
        Nv12ToRgb2pUnpack = 12,
        P010ToRgb2pUnpack = 13,
        Rgb2pToNv12Pack = 14,
        Rgba8ToNv12Pack = 15,
        Rgb2pToP010Pack = 16,
        Rgba8ToP010Pack = 17,
    };
    /// Copy that brings a rotated texture's stored pixels into its upright shadow, and its inverse.
    [[nodiscard]] static InlineCopyMode rot_unpack_mode(uint32_t rotation) noexcept {
        return rotation == 2u ? InlineCopyMode::Rotate180
                              : (rotation == 3u ? InlineCopyMode::Rotate270 : InlineCopyMode::Rotate90);
    }
    [[nodiscard]] static InlineCopyMode rot_pack_mode(uint32_t rotation) noexcept {
        return rotation == 2u ? InlineCopyMode::Rotate180
                              : (rotation == 3u ? InlineCopyMode::Rotate90 : InlineCopyMode::Rotate270);
    }
    struct PendingComputeCopy {
        std::shared_ptr<GpuBo> src_bo;
        std::shared_ptr<GpuBo> dst_bo;
        uint64_t src_va = 0u;
        uint64_t dst_va = 0u;
        uint32_t width = 0u;
        uint32_t height = 0u;
        uint32_t src_pitch = 0u;
        uint32_t dst_pitch = 0u;
        uint32_t cpp = 0u;
        uint32_t alpha_plane_offset = 0u;
        uint32_t alpha_plane_pitch = 0u;
        InlineCopyMode mode = InlineCopyMode::RawCopy;
        InlineCopyMode turn = InlineCopyMode::RawCopy; ///< Rotate90 / 270 / 180 for a rotated surface
        bool ext_srgb = false;
        uint8_t ycbcr_flags = 0u;
        /// Optional sub-rectangle origin & full logical dimensions for partial rotate pack.
        uint32_t src_x0 = 0u;
        uint32_t src_y0 = 0u;
        uint32_t full_width = 0u;
        uint32_t full_height = 0u;
    };
    /// Fills in mode / turn / alpha plane / sRGB flag of a copy between a rotated surface and its shadow.
    static void set_rotated_copy(PendingComputeCopy& op, const SnapTexture& stored, bool unpack) noexcept;
    static void fill_turned_copy_params(const PendingComputeCopy& op, uint32_t out[8]) noexcept;
    std::vector<PendingComputeCopy> pass_pre_compute_copies_;
    bool inline_copy_log_on_ = false;
    std::vector<InlineCopyRecord> inline_copy_log_;
    // `H27-SM-ROT` capture (SnapDevice::rot_diag_*): lines collected while encoding, written out
    // after commit.
    bool rot_diag_on_ = false;
    uint32_t rot_diag_trigger_ = 0u;
    uint32_t rot_diag_cb_ = 0u;
    uint32_t rot_diag_pass_ = 0u;
    uint32_t rot_diag_draw_ = 0u;
    uint32_t rot_diag_dropped_ = 0u;
    std::vector<std::string> rot_diag_lines_;
    void rot_diag_line(std::string line);
    void rot_diag_begin_pass(const RenderPassBeginDesc& client_pass);
    void rot_diag_note_draw(const char* kind, uint32_t first, uint32_t count, uint32_t inst_count,
                            int32_t base_vertex, bool skipped);
    void rot_diag_event(const char* ev, const SnapTexture* real, const SnapTexture* other);
    static std::string rot_diag_tex(const SnapTexture* t, bool owner);
    // Pre-roll: in a portrait scan-out pass while no capture runs, a draw that samples a
    // landscape-shaped texture about the size of the screen (or a rotated one) starts recording this
    // command buffer from that draw on; it is held by the device (SnapDevice::rot_diag_keep_preroll)
    // and only written out when the orientation then changes.
    bool rot_diag_watch_ = false;
    bool rot_diag_preroll_ = false;
    bool rot_diag_present_ = false; ///< this capture is an H27-SM-PDRAW one
    // `H27-SM-CSDISP` (SnapDevice::disp_diag_*): per-dispatch GPU time of a sampled command buffer.
    struct DispDiagRec {
        std::string name;
        uint32_t groups[3]{};
        uint32_t local[3]{};
        uint32_t private_bytes = 0u;
        bool private_in_buffer = false;
        uint32_t batches = 1u;
        uint32_t instrlen = 0u;
        uint32_t full_regs = 0u;
        uint32_t half_regs = 0u;
        std::weak_ptr<SnapFunction> fn;
    };
    int8_t disp_diag_state_ = -1; ///< -1 undecided, 0 not sampled, 1 sampled
    std::shared_ptr<GpuBo> disp_diag_bo_;
    std::vector<DispDiagRec> disp_diag_recs_;
    void disp_diag_report(uint64_t cb_gpu_us);
public:
    [[nodiscard]] size_t disp_diag_count_for_test() const noexcept { return disp_diag_recs_.size(); }
    /// Fills the sampled dispatches' timestamps (microseconds apart) and writes the report.
    void disp_diag_report_for_test(const std::vector<uint64_t>& us, uint64_t cb_gpu_us) {
        if (!disp_diag_bo_ || !disp_diag_bo_->cpu()) return;
        auto* base = static_cast<uint8_t*>(disp_diag_bo_->cpu());
        for (size_t i = 0u; i < us.size() && i < disp_diag_recs_.size(); ++i) {
            const uint64_t t0 = 1000u, t1 = t0 + us[i] * 192u / 10u; // 19.2 MHz always-on counter
            std::memcpy(base + i * 16u, &t0, 8u);
            std::memcpy(base + i * 16u + 8u, &t1, 8u);
        }
        disp_diag_report(cb_gpu_us);
    }
private:
    void rot_diag_pass_line(const RenderPassBeginDesc& client_pass);
    void present_diag_begin_pass(const RenderPassBeginDesc& client_pass);
    bool rot_diag_cb_scanout_ = false;
    uint32_t rot_diag_watch_w_ = 0u;
    uint32_t rot_diag_watch_h_ = 0u;
    const SnapTexture* rot_diag_watch_c0_ = nullptr;
    void rot_diag_check_draw(const char* kind, uint32_t first, uint32_t count, uint32_t inst_count,
                             int32_t base_vertex, bool skipped);
    struct PendingUavClear {
        std::shared_ptr<SnapTexture> tex;
        bool cpu_zero_safe_at_bind = false;
    };
    std::vector<PendingUavClear> pass_pending_uav_clears_;
    struct PendingIndirectBaseCopy {
        uint64_t src_va = 0ull;
        uint64_t dst_va = 0ull;
    };
    std::vector<PendingIndirectBaseCopy> pass_pending_indirect_base_copies_;
    bool emit_pending_indirect_base_copies();
    uint8_t pass_ubwc_dontcare_init_mask_ = 0u;
    uint8_t pass_ubwc_recycled_mask_ = 0u;
    uint8_t pass_draw0_fullscreen_opaque_mask_ = 0u;
    std::shared_ptr<GpuBo> cb_scratch_shadow_bo_;
    std::shared_ptr<GpuBo> cb_scratch_ubo_bo_;
    /// Private memory of compute kernels kept in a buffer (CompiledShader::private_mem_in_buffer): one
    /// buffer per command buffer, reused by every such dispatch and every batch of one; each finishes
    /// (flush + wait for idle) before the next starts.
    std::shared_ptr<GpuBo> cb_private_bo_;
    std::shared_ptr<GpuBo> cb_private_slot_map_bo_; ///< group slot bitmap of cb_private_bo_ (zeroed)
    uint32_t cb_private_slot_map_zeroed_words_ = 0u; ///< bitmap words already zeroed in this CB
    size_t cb_scratch_ubo_cursor_ = 0u;
    std::vector<std::shared_ptr<GpuBo>> extra_scratch_ubo_bos_;
    uint32_t pass_total_verts_ = 0;
    uint32_t pass_max_ib_bytes_ = 0;
    uint8_t pass_msaa_samples_ = 1;
    struct FbFetchPatch {
        std::shared_ptr<GpuBo> stage_bo;
        size_t byte_offset = 0;
        uint8_t fb_rt = 0;
    };
    std::vector<FbFetchPatch> pass_fb_fetch_patches_;
    a750::RenderPassTargetDesc active_hw_pass_{};
    gmem::GmemPlan active_gmem_plan_{};
    std::vector<uint32_t> pass_ib2_dwords_;
    std::vector<uint32_t> skip_bin_buf_;
    std::vector<std::pair<void*, size_t>> sync_inval_no_copy_ranges_;
    std::vector<std::pair<std::shared_ptr<GpuBo>, bool>> sync_inval_skipped_bos_;
    Pm4Stream pass_pm4_{nullptr, 0};
    bool ensure_pm4_space(size_t extra_dwords);
    bool ensure_pass_pm4_space(size_t extra_dwords);
    bool ensure_active_render_pm4_space(size_t extra_dwords) {
        return pass_buffered_ ? ensure_pass_pm4_space(extra_dwords) : ensure_pm4_space(extra_dwords);
    }
    Pm4Stream& active_render_pm4() noexcept { return pass_buffered_ ? pass_pm4_ : pm4_; }
    size_t open_gfx_seg_start_ = 0;
    bool open_gfx_seg_needs_fb_barrier_ = false;
    bool open_gfx_seg_needs_gmem_fb_barrier_ = false;
    bool open_gfx_seg_bbox_valid_ = false;
    uint32_t open_gfx_seg_x0_ = 0u;
    uint32_t open_gfx_seg_y0_ = 0u;
    uint32_t open_gfx_seg_x1_ = 0u;
    uint32_t open_gfx_seg_y1_ = 0u;
    bool open_gfx_seg_fb_bbox_valid_ = false;
    bool open_gfx_seg_fb_bbox_unbounded_ = false;
    uint32_t open_gfx_seg_fb_x0_ = 0u;
    uint32_t open_gfx_seg_fb_y0_ = 0u;
    uint32_t open_gfx_seg_fb_x1_ = 0u;
    uint32_t open_gfx_seg_fb_y1_ = 0u;
    std::array<uint64_t, gmem::kMaxColorAttachments> open_gfx_seg_fb_cells_{};
    std::array<uint64_t, gmem::kMaxColorAttachments> open_gfx_seg_written_cells_{};
    std::array<uint64_t, gmem::kMaxColorAttachments> open_gfx_seg_noncoh_cells_{};
    uint8_t open_gfx_seg_written_rt_mask_ = 0u;
    uint8_t open_gfx_seg_noncoh_rt_mask_ = 0u;
    uint8_t open_gfx_seg_fb_fetch_mask_ = 0u;
    bool open_gfx_seg_had_shader_store_ = false;
    uint8_t cur_single_prim_mode_ = 0xffu;

    std::shared_ptr<SnapTilePipeline> cur_tpipe_;
    struct BoundArg {
        std::shared_ptr<SnapBuffer> buf;
        uint64_t offset = 0;
        uint64_t inline_gpu_va = 0;
        uint64_t inline_len = 0;
        uint32_t dynamic_stride = 0;
    };
    BoundArg tile_args_[kMaxBufferSlots]{};
    std::shared_ptr<SnapTexture> tile_tex_[kMaxTextureSlots]{};
    std::shared_ptr<SnapSampler> tile_samp_[kMaxSamplerSlots]{};
    uint32_t tile_tg_mem_bytes_[8]{};

    struct TileSegmentPayload {
        std::shared_ptr<SnapTilePipeline> tpipe;
        std::array<BoundArg, kMaxBufferSlots> args{};
        std::array<std::shared_ptr<SnapTexture>, kMaxTextureSlots> tex{};
        std::array<std::shared_ptr<SnapSampler>, kMaxSamplerSlots> samp{};
        uint32_t tg_mem_bytes = 0;
        uint32_t threads_w = 16;
        uint32_t threads_h = 16;
        bool has_region = false;
        uint32_t rx = 0, ry = 0, rw = 0, rh = 0;
    };
    struct PassSegment {
        bool is_tile = false;
        bool is_barrier = false;
        bool needs_sysmem_fb_barrier = false;
        bool needs_gmem_fb_barrier = false;
        bool had_shader_store = false;
        bool bbox_valid = false;
        uint32_t x0 = 0u;
        uint32_t y0 = 0u;
        uint32_t x1 = 0u;
        uint32_t y1 = 0u;
        bool fb_bbox_valid = false;
        bool fb_bbox_unbounded = false;
        uint32_t fb_x0 = 0u;
        uint32_t fb_y0 = 0u;
        uint32_t fb_x1 = 0u;
        uint32_t fb_y1 = 0u;
        std::array<uint64_t, gmem::kMaxColorAttachments> fb_fetch_cells{};
        std::array<uint64_t, gmem::kMaxColorAttachments> written_cells{};
        std::array<uint64_t, gmem::kMaxColorAttachments> noncoh_written_cells{};
        uint8_t written_rt_mask = 0u;
        uint8_t noncoh_written_rt_mask = 0u;
        uint8_t fb_fetch_mask = 0u;
        size_t gfx_dw_start = 0;
        size_t gfx_dw_count = 0;
        std::unique_ptr<TileSegmentPayload> tile; // Allocated only when is_tile == true!
    };
    std::vector<PassSegment> pass_segs_;
    struct StagedSeg {
        bool is_tile = false;
        bool is_barrier = false;
        bool needs_fb_barrier = false;
        bool had_shader_store = false;
        bool bbox_valid = false;
        uint32_t x0 = 0u;
        uint32_t y0 = 0u;
        uint32_t x1 = 0u;
        uint32_t y1 = 0u;
        bool fb_bbox_valid = false;
        bool fb_bbox_unbounded = false;
        uint32_t fb_x0 = 0u;
        uint32_t fb_y0 = 0u;
        uint32_t fb_x1 = 0u;
        uint32_t fb_y1 = 0u;
        std::array<uint64_t, gmem::kMaxColorAttachments> fb_fetch_cells{};
        std::array<uint64_t, gmem::kMaxColorAttachments> written_cells{};
        std::array<uint64_t, gmem::kMaxColorAttachments> noncoh_written_cells{};
        uint8_t written_rt_mask = 0u;
        uint8_t noncoh_written_rt_mask = 0u;
        uint8_t fb_fetch_mask = 0u;
        size_t orig_seg_idx = 0;
        size_t gfx_dw_start = 0;
        uint64_t ib2_va = 0;
        uint32_t ib2_dwords = 0;
    };
    struct InlineSpan { size_t src_start; size_t src_len; size_t ib1_base; };
    struct PreStagedTile {
        bool valid = false;
        uint32_t local_x = 16u;
        uint32_t local_y = 16u;
        uint32_t metal_tile_w = 32u;
        uint32_t metal_tile_h = 32u;
        uint32_t groups_x = 1u;
        uint32_t groups_y = 1u;
        uint32_t vec4s = 0u;
        uint32_t total_const_vec4s = 0u;
        uint64_t static_ubo0_va = 0ull; // Non-zero when !ts.uses_tile_consts (invariant across bins!)
        uint64_t tex_descs_va = 0ull;
        uint64_t samp_descs_va = 0ull;
        uint32_t tex_count = 0u;
        uint32_t samp_count = 0u;
        uint64_t uav_descs_va = 0ull;
        uint32_t uav_count = 0u;
        uint64_t dyn_mip_uav_base_va = 0ull;
        uint8_t wb_rt_mask = 0u; // Active GMEM RTs written via stib.b -> Linear scratch -> RB blit
        std::array<uint64_t, gmem::kMaxColorAttachments> wb_gmem_tex_va{};
        std::array<uint64_t, gmem::kMaxColorAttachments> wb_scratch_uav_va{};
        std::array<uint64_t, gmem::kMaxColorAttachments> wb_scratch_tex_va{};
        uint64_t wb_precopy_ubo_va = 0ull;
        uint32_t wb_precopy_ubo_vec4s = 0u;
        std::array<a750::ComputeUboBinding, a750::ComputeDispatchDesc::kMaxExtraUbos> extra_ubos{};
        uint32_t extra_ubo_count = 0u;
        std::vector<uint32_t> base_c_dw; // Template UBO #0 dwords (patch bin_x0/bin_y0 per bin)
    };
    /// Reusable per-CB scratch vectors (cleared without deallocating capacity across passes/bins).
    std::vector<StagedSeg> staged_segs_scratch_;
    std::vector<uint32_t> unres_ib2_scratch_;
    std::vector<uint32_t> vsc_bin_ib2_scratch_;
    std::vector<PreStagedTile> prestaged_tiles_scratch_;
    std::vector<InlineSpan> inline_spans_scratch_;

    [[nodiscard]] bool should_use_vsc_for_pass(const gmem::GmemPlan& plan) const noexcept;
    void seal_open_gfx_segment() noexcept;
    void emit_gpu_fence_barrier_pm4(Pm4Stream& dst) noexcept;
    uint64_t stage_dynamic_mip_uav_table(const compiler::CompiledShader& sh,
                                         const std::shared_ptr<SnapTexture>* texs,
                                         const std::shared_ptr<SnapTexture>* resolved_uav_tex,
                                         uint64_t zva,
                                         bool* used_zero_guard) noexcept;
    void emit_compute_dispatch_core(const compiler::CompiledShader& cs,
                                    uint64_t cs_gpu_va,
                                    const BoundArg* args,
                                    const std::shared_ptr<SnapTexture>* texs,
                                    const std::shared_ptr<SnapSampler>* samps,
                                    const uint32_t* tg_mem_bytes,
                                    uint32_t groups_x, uint32_t groups_y, uint32_t groups_z,
                                    uint32_t local_x, uint32_t local_y, uint32_t local_z,
                                    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                    uint64_t indirect_iova = 0ull,
                                    const uint32_t* mesh_const_dwords = nullptr,
                                    uint64_t cs_const_gpu_va = 0ull,
                                    const std::shared_ptr<GpuBo>* cs_const_bo = nullptr);
    void emit_compute_dispatch_impl(uint32_t groups_x, uint32_t groups_y, uint32_t groups_z,
                                    uint32_t local_x, uint32_t local_y, uint32_t local_z,
                                    uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                    uint64_t indirect_iova = 0ull);
    void render_draw_patches_impl(uint32_t num_control_points,
                                  uint32_t patch_start,
                                  uint32_t patch_count,
                                  const std::shared_ptr<SnapBuffer>& patch_index_buf,
                                  uint64_t patch_index_offset,
                                  const std::shared_ptr<SnapBuffer>& cp_index_buf,
                                  uint64_t cp_index_offset,
                                  uint32_t inst_count,
                                  uint32_t base_inst);
    void render_draw_mesh_impl(uint32_t groups_x, uint32_t groups_y, uint32_t groups_z,
                               uint32_t obj_tg_x, uint32_t obj_tg_y, uint32_t obj_tg_z,
                               uint32_t mesh_tg_x, uint32_t mesh_tg_y, uint32_t mesh_tg_z,
                               uint64_t indirect_iova,
                               uint32_t est_mesh_groups);
    void emit_pending_mesh_prepass_dispatches();
    bool emit_pending_uav_clears();
    void emit_visibility_query_resolve();
    bool emit_recorded_pass_sysmem();
    bool emit_recorded_pass_gmem();
    bool emit_sysmem_3d_clear_colors(Pm4Stream& dst,
                                     const a750::RenderPassTargetDesc& hw_pass,
                                     uint32_t color_clear_mask,
                                     bool clear_depth = false);
    bool emit_gmem_clear_ubwc_texture_zero(const std::shared_ptr<SnapTexture>& t,
                                           uint32_t lvl,
                                           uint32_t sl);
    bool emit_cb_preamble(bool stay_on_both = false);
    bool emit_cb_3d_static_init();
    void zero_recorded_pass_lrz_patches() noexcept;
    bool ensure_3d_ready_for_blit();
    void init_tex_on_gpu_if_needed(const std::shared_ptr<SnapTexture>& t,
                                   uint32_t lvl,
                                   uint32_t sl,
                                   bool full_overwrite);
    bool emit_sysmem_3d_copy_2d(uint64_t src_va, uint32_t src_pitch,
                                uint64_t dst_va, uint32_t dst_pitch,
                                uint32_t width, uint32_t height,
                                gmem::PixelFormat fmt,
                                a750::TileMode src_tile, a750::TileMode dst_tile,
                                uint32_t src_w = 0u, uint32_t src_h = 0u,
                                uint32_t src_x = 0u, uint32_t src_y = 0u,
                                uint32_t dst_w = 0u, uint32_t dst_h = 0u,
                                uint32_t dst_x = 0u, uint32_t dst_y = 0u,
                                bool src_ubwc = false, const a750::UbwcLayout* src_ubwc_l = nullptr,
                                uint64_t src_flag_va = 0ull,
                                bool dst_ubwc = false, const a750::UbwcLayout* dst_ubwc_l = nullptr,
                                uint64_t dst_flag_va = 0ull,
                                bool flush_end = true,
                                bool dst_bo_needs_fresh_ccu = false,
                                uint32_t src_swizzle_packed = 0u);
    bool emit_inline_compute_copy_batch(const std::vector<PendingComputeCopy>& ops,
                                        bool trailing_draws_follow = true);
    bool emit_or_queue_compute_copy(const PendingComputeCopy& op);
    bool emit_gpu_buffer_copy(const std::shared_ptr<SnapBuffer>& src,
                              uint64_t src_off,
                              const std::shared_ptr<SnapBuffer>& dst,
                              uint64_t dst_off,
                              uint64_t size);
    bool emit_gpu_buffer_fill(const std::shared_ptr<SnapBuffer>& dst,
                              uint64_t offset,
                              uint64_t length,
                              uint8_t value);
    std::shared_ptr<SnapTexture> resolve_tpl1_sample_texture(
        const std::shared_ptr<SnapTexture>& tex,
        bool skip_initial_unpack = false);
    std::shared_ptr<SnapTexture> resolve_uav_shadow_texture(
        const std::shared_ptr<SnapTexture>& tex,
        std::vector<UavShadowCopyback>* out_copybacks,
        bool needs_initial_read = true);
    bool emit_uav_shadow_copybacks(const std::vector<UavShadowCopyback>& copybacks);
    uint64_t alloc_scratch_ubo_slice(size_t bytes, std::shared_ptr<GpuBo>* out_bo);
    bool emit_in_bin_gmem_load_3d(Pm4Stream& dst,
                                  uint32_t att_idx,
                                  uint32_t active_rt_end,
                                  const SnapRenderPipeline& copy_pipe,
                                  uint64_t tex_va,
                                  uint64_t samp_va,
                                  uint64_t vs_ubo0_va,
                                  uint32_t vs_ubo0_vec4s,
                                  uint64_t fs_ubo0_va,
                                  uint32_t fs_ubo0_vec4s,
                                  uint32_t bin_x0, uint32_t bin_y0,
                                  uint32_t bin_clip_w, uint32_t bin_clip_h,
                                  const a750::ViewportDesc* custom_vp = nullptr);
    bool emit_in_bin_gmem_load_depth_3d(Pm4Stream& dst,
                                        uint32_t active_rt_end,
                                        const SnapRenderPipeline& depth_pipe,
                                        uint64_t tex_va,
                                        uint64_t samp_va,
                                        uint64_t vs_ubo0_va,
                                        uint32_t vs_ubo0_vec4s,
                                        uint64_t fs_ubo0_va,
                                        uint32_t fs_ubo0_vec4s,
                                        uint32_t bin_x0, uint32_t bin_y0,
                                        uint32_t bin_clip_w, uint32_t bin_clip_h,
                                        const a750::ViewportDesc* custom_vp = nullptr);
    bool emit_in_bin_gmem_load_stencil_3d(Pm4Stream& dst,
                                          uint32_t active_rt_end,
                                          const SnapRenderPipeline& stencil_pipe,
                                          uint64_t tex_va,
                                          uint64_t samp_va,
                                          uint64_t vs_ubo0_va,
                                          uint32_t vs_ubo0_vec4s,
                                          uint32_t bin_x0, uint32_t bin_y0,
                                          uint32_t bin_clip_w, uint32_t bin_clip_h,
                                          const a750::ViewportDesc* custom_vp = nullptr);
    bool prestage_in_bin_tile_dispatch(const PassSegment& seg,
                                       uint32_t bin_w, uint32_t bin_h,
                                       uint64_t ib_gmem_va, uint32_t ib_stride,
                                       uint64_t rog_va,
                                       PreStagedTile* out);
    bool emit_in_bin_tile_dispatch(const PassSegment& seg,
                                   const PreStagedTile* prestaged,
                                   uint32_t bin_x0, uint32_t bin_y0,
                                   uint32_t bin_w, uint32_t bin_h,
                                   uint64_t ib_gmem_va, uint32_t ib_stride,
                                   uint64_t rog_va,
                                   uint32_t* bin_cs_instrlen_rolled = nullptr);
    uint64_t resolve_promoted_ubo_va(const BoundArg& arg, uint32_t need_bytes,
                                     uint64_t zva, bool* used_zero);

    std::shared_ptr<SnapRenderPipeline> cur_rpipe_;
    std::shared_ptr<SnapDepthStencil> cur_ds_;
    bool ds_dirty_ = false;
    uint8_t cur_stencil_front_ref_ = 0u;
    uint8_t cur_stencil_back_ref_ = 0u;
    bool stencil_ref_dirty_ = false;
    a750::CullMode cur_cull_ = a750::CullMode::None;
    a750::FrontFace cur_ff_ = a750::FrontFace::Clockwise;
    a750::FillMode cur_fill_mode_ = a750::FillMode::Fill;
    bool fill_mode_dirty_ = false;
    float cur_depth_bias_ = 0.0f;
    float cur_depth_slope_scale_ = 0.0f;
    float cur_depth_bias_clamp_ = 0.0f;
    bool depth_bias_dirty_ = false;
    bool cur_depth_clip_clamp_ = false;
    bool cur_viewport_transform_enabled_ = true;
    bool cur_pass_opengl_mode_ = false;
    bool cur_opengl_mode_ = false;
    bool has_depth_test_bounds_ = false;
    float cur_depth_test_min_bound_ = 0.0f;
    float cur_depth_test_max_bound_ = 1.0f;
    bool has_color_attachment_map_ = false;
    uint32_t cur_color_attachment_map_[8] = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
    bool raster_dirty_ = false;
    bool cur_sample_pos_enabled_ = false;
    uint32_t cur_sample_pos_count_ = 0u;
    a750::SamplePosition cur_sample_pos_[8]{};
    bool sample_pos_dirty_ = false;
    uint32_t cur_multiview_count_ = 1u;
    uint32_t cur_multiview_mask_ = 0u;
    uint32_t cur_amp_id_ = 0u;
    uint32_t cur_draw_base_vertex_ = 0u;
    uint32_t cur_draw_base_instance_ = 0u;
    bool draw_base_consts_dirty_ = false;
    uint32_t cur_view_mappings_[16]{};
    uint32_t cur_rt_array_mappings_[16]{};
    bool multiview_dirty_ = false;
    bool vb_stride_dirty_ = false;
    uint32_t cur_vis_mode_ = 0u;
    uint64_t cur_vis_offset_ = 0u;
    uint64_t cur_vis_scratch_iova_ = 0u;
    bool cur_vis_active_ = false;
    uint32_t cb_vis_next_slot_ = 0u;
    std::shared_ptr<GpuBo> vis_query_scratch_bo_;
    struct VisQueryEntry {
        uint64_t dst_offset = 0u;
        uint32_t scratch_slot = 0u;
        bool boolean_mode = false;
    };
    std::vector<VisQueryEntry> pass_vis_queries_;
    uint32_t cur_imageblock_w_ = 0u;
    uint32_t cur_imageblock_h_ = 0u;
    float cur_blend_color_[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool blend_color_dirty_ = false;
    RenderPassBeginDesc active_pass_{};
    a750::ViewportDesc cur_vp_{};
    a750::ViewportDesc cur_vps_[16]{};
    uint32_t cur_vp_count_ = 1u;
    a750::ScissorRect cur_sc_{};
    a750::ScissorRect cur_scs_[16]{};
    uint32_t cur_sc_count_ = 1u;
    bool has_vp_ = false;
    bool has_sc_ = false;
    MetalRenderStateTracker tracker_;

    // Tessellation state
    std::shared_ptr<SnapBuffer> tess_factor_buf_;
    uint64_t tess_factor_offset_ = 0u;
    uint32_t tess_factor_instance_stride_ = 0u;
    float tess_factor_scale_ = 1.0f;
    uint64_t cur_tess_verts_va_ = 0u;
    uint32_t cur_tess_stride_ = 0u;
    uint32_t cur_tess_cp_count_ = 0u;
    uint32_t cur_tess_base_patch_ = 0u;
    std::shared_ptr<SnapBuffer> cur_tess_cp_index_buf_;
    uint64_t cur_tess_cp_index_offset_ = 0u;
    bool cur_tess_active_ = false;

    // Mesh / Object shader state
    std::shared_ptr<SnapMeshPipeline> cur_mpipe_;
    BoundArg obj_args_[kMaxBufferSlots]{};
    std::shared_ptr<SnapTexture> obj_tex_[kMaxTextureSlots]{};
    std::shared_ptr<SnapSampler> obj_samp_[kMaxSamplerSlots]{};
    uint32_t obj_tg_mem_bytes_[8]{};
    BoundArg mesh_args_[kMaxBufferSlots]{};
    std::shared_ptr<SnapTexture> mesh_tex_[kMaxTextureSlots]{};
    std::shared_ptr<SnapSampler> mesh_samp_[kMaxSamplerSlots]{};
    struct PendingMeshPrepass {
        std::shared_ptr<SnapMeshPipeline> mpipe;
        std::shared_ptr<GpuBo> staging_bo;
        apple8::MeshStagingLayout layout{};
        std::array<BoundArg, kMaxBufferSlots> obj_args{};
        std::array<std::shared_ptr<SnapTexture>, kMaxTextureSlots> obj_tex{};
        std::array<std::shared_ptr<SnapSampler>, kMaxSamplerSlots> obj_samp{};
        std::array<uint32_t, 8> obj_tg_mem{};
        std::array<BoundArg, kMaxBufferSlots> mesh_args{};
        std::array<std::shared_ptr<SnapTexture>, kMaxTextureSlots> mesh_tex{};
        std::array<std::shared_ptr<SnapSampler>, kMaxSamplerSlots> mesh_samp{};
        uint32_t groups_x = 1u;
        uint32_t groups_y = 1u;
        uint32_t groups_z = 1u;
        uint32_t obj_tg_x = 1u;
        uint32_t obj_tg_y = 1u;
        uint32_t obj_tg_z = 1u;
        uint32_t mesh_tg_x = 1u;
        uint32_t mesh_tg_y = 1u;
        uint32_t mesh_tg_z = 1u;
        uint64_t indirect_iova = 0ull;
    };
    std::vector<PendingMeshPrepass> pass_pre_mesh_dispatches_;
    std::vector<std::shared_ptr<SnapResidencySet>> active_residency_sets_;

    BoundArg vs_args_[kMaxBufferSlots]{};
    BoundArg fs_args_[kMaxBufferSlots]{};
    std::shared_ptr<SnapTexture> vs_tex_[kMaxTextureSlots]{};
    std::shared_ptr<SnapSampler> vs_samp_[kMaxSamplerSlots]{};
    std::shared_ptr<SnapTexture> fs_tex_[kMaxTextureSlots]{};
    std::shared_ptr<SnapSampler> fs_samp_[kMaxSamplerSlots]{};
    uint32_t vs_arg_mask_ = 0u;
    uint32_t fs_arg_mask_ = 0u;
    uint32_t vs_tex_mask_ = 0u;
    uint32_t fs_tex_mask_ = 0u;
    uint64_t last_vs_sva_ = 0u;
    uint64_t last_fs_sva_ = 0u;
    uint32_t last_vs_ns_ = 0u;
    uint32_t last_fs_ns_ = 0u;
    uint32_t last_vs_tex_bound_mask_ = 0u;
    uint32_t last_fs_tex_bound_mask_ = 0u;

    std::shared_ptr<SnapComputePipeline> cur_cpipe_;
    BoundArg cs_args_[kMaxBufferSlots]{};
    std::shared_ptr<SnapTexture> cs_tex_[kMaxTextureSlots]{};
    std::shared_ptr<SnapSampler> cs_samp_[kMaxSamplerSlots]{};
    uint32_t cs_tg_mem_bytes_[8]{};
    uint32_t cs_imageblock_w_ = 0u;
    uint32_t cs_imageblock_h_ = 0u;
    uint32_t cs_ps_instrlen_rolled_ = 0u;
    /// Reusable compute UAV scratch + invariant CS pipeline register dedup cache.
    std::vector<UavShadowCopyback> cs_uav_copybacks_scratch_;
    std::array<std::shared_ptr<SnapTexture>, kMaxTextureSlots> cs_resolved_uav_tex_scratch_{};
    uint32_t cs_resolved_uav_mask_ = 0u;
    bool cs_pipe_cache_valid_ = false;
    uint64_t cs_last_gpu_va_ = 0ull;
    uint32_t cs_last_instrlen_ = 0u;
    uint32_t cs_last_full_regs_ = 0u;
    uint32_t cs_last_half_regs_ = 0u;
    uint32_t cs_last_constlen_ = 0u;
    uint32_t cs_last_shared_bytes_ = 0u;
    uint32_t cs_last_local_x_ = 0u;
    uint32_t cs_last_local_y_ = 0u;
    uint32_t cs_last_local_z_ = 0u;
    uint32_t cs_last_pvt_bytes_ = 0u;
    uint8_t cs_last_flags_ = 0u;
    void invalidate_cs_pipe_cache() noexcept { cs_pipe_cache_valid_ = false; }
    a750::GraphicsPipelineDesc hw_pipe_scratch_{};
    SmallHandleSet cs_written_bos_;
    bool cs_has_pending_writes_ = false;
    bool cs_use_resource_hazard_ = false;
    bool cs_concurrent_ = false;
    bool cs_prev_had_global_store_ = false;
    bool cs_has_stage_in_region_ = false;
    apple8::Region3D cs_stage_in_region_{};
    bool cb_has_deferred_accel_ = false;
    uint32_t cb_ts_slot_off_ = 0u;
    uint32_t cb_ts_count_ = 0u;
    int32_t cb_cs_brief_idx_ = -1;
    int32_t cb_deferred_sysmem_ts_idx_ = -1;

    std::vector<std::shared_ptr<GpuBo>> tracked_bos_;
    SmallHandleSet tracked_bo_handles_;
    uint64_t last_tracked_non_iosurf_handle_ = 0u;
    bool committed_tracked_ = false;
    bool gpu_uses_released_ = false;
    std::vector<std::shared_ptr<GpuBo>> extra_stage_bos_;
    const void* last_logged_pipe_ptr_ = nullptr;
    bool dirty_diag_flush_ = false;
    uint32_t cb_draws_ = 0;
    uint32_t cb_dispatches_ = 0;
    bool cb_has_gfx_buf_store_ = false;
    bool cb_has_real_tex_ = false;
    bool cb_has_new_pipe_ = false;
    uint32_t cb_last_pipe_id_ = 0;
    const char* cb_last_vs_name_ = "";
    const char* cb_last_fs_name_ = "";
    const char* cb_last_cs_name_ = "";
    uint32_t cb_last_vt_ = 0;
    uint32_t cb_last_ft_ = 0;
    uint32_t cb_last_fstb_ = 0;
    uint32_t cb_last_zld_ = 0;
    uint32_t cb_passes_ = 0;
    uint32_t cb_depth_passes_ = 0;
    uint32_t cb_mrt_passes_ = 0;
    uint32_t cb_gmem_passes_ = 0;
    uint32_t cb_tile_passes_ = 0;
    uint32_t cb_fb_passes_ = 0;
    uint32_t cb_load_passes_ = 0;
    uint32_t cb_vsc_passes_ = 0;
    uint32_t cb_vsc_num_pipes_ = 0;
    uint32_t cb_vsc_pw_ = 0;
    uint32_t cb_vsc_ph_ = 0;
    uint32_t cb_vsc_segs_ = 0;
    uint32_t cb_vsc_seg_dw_[4]{};
    uint32_t cb_uav_draws_ = 0;
    uint32_t cb_xr10_ops_ = 0;
    uint32_t cb_xr10_skipped_unpacks_ = 0;
    uint32_t cb_rot_skipped_unpacks_ = 0;
    uint32_t cb_cpu_blit_mask_ = 0u;
    uint64_t cb_dcache_flush_us_ = 0;
    uint64_t cb_snap_cpu_ns_ = 0;
    uint64_t cb_encode_start_ns_ = 0;
    uint64_t cb_begin_pass_ns_ = 0;
    uint64_t cb_draw_ns_ = 0;
    uint64_t cb_end_pass_ns_ = 0;
    uint64_t cb_comp_ns_ = 0;
    uint64_t cb_blit_ns_ = 0;
    uint64_t cb_precommit_ns_ = 0;
    uint64_t cb_evwait_ns_ = 0;
    uint64_t cb_cpublit_ns_ = 0;
    uint64_t cb_kmd_sub_ns_ = 0;
    uint32_t cb_decomp_cnt_ = 0u;
    uint64_t cb_enc_pso_ns_ = 0;
    uint64_t cb_enc_res_ns_ = 0;
    uint64_t cb_enc_wait_ns_ = 0;
    uint64_t cb_tls_start_pso_ns_ = 0;
    uint64_t cb_tls_start_res_ns_ = 0;
    uint64_t cb_tls_start_wait_ns_ = 0;
    std::thread::id cb_enc_tid_{};
    uint8_t cb_max_msaa_ = 1;
    uint32_t cb_max_fm_ = 0;
    uint32_t cb_any_fstb_ = 0;
    uint32_t cb_any_zld_ = 0;
    uint64_t cb_last_ubo_va_ = 0;
    uint64_t cb_last_vs_ubo_va_ = 0;
    uint64_t cb_last_tva_ = 0;
    uint64_t cb_last_sva_ = 0;
    uint32_t cb_last_vsb_ = 0;
    uint32_t cb_last_fsb_ = 0;
    bool cb_has_ckpt_ = false;
    bool cb_pass_ckpt_ = false;
    uint32_t cb_ckpt_slot_off_ = 0;
    uint32_t cb_ckpt_ops_ = 0;
    bool pass_split_pending_rebegin_ = false;
    uint32_t pass_total_draws_ = 0;
    bool pass_lrz_valid_ = false;
    bool pass_lrz_loaded_from_prev_ = false;
    bool pass_lrz_fc_enable_ = false;
    bool pass_lrz_write_disabled_ = false;
    bool pass_lrz_had_write_ = false;
    bool pass_lrz_color_written_with_z_test_ = false;
    bool pass_lrz_stencil_tag_seen_ = false;
    bool pass_lrz_stencil_tag_incompat_ = false;
    uint8_t pass_lrz_stencil_tag_wmask_ = 0u;
    int8_t pass_lrz_dir_state_ = 0; // 0=unset, 1=LESS/LEQUAL, 2=GREATER/GEQUAL
    uint32_t cur_lrz_cntl_ = 0u;
    uint32_t cur_lrz_cntl2_ = 0u;
    bool cur_rb_lrz_enable_ = false;
    std::vector<uint32_t> pass_lrz_patch_offsets_;
    std::vector<std::pair<uint64_t, uint64_t>> pass_fb_fetch_sds_patches_;
    struct PassDiagInfo {
        uint32_t pass_idx = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t mrt_count = 0;
        uint32_t c0_fmt = 0;
        uint32_t c0_load = 0;
        uint32_t c0_pitch = 0;
        uint64_t c0_va = 0;
        uint64_t c0_bytes = 0;
        uint64_t c1_va = 0;
        uint64_t c2_va = 0;
        uint64_t z_va = 0;
        uint64_t s_va = 0;
        uint32_t last_pipe_id = 0;
        uint32_t draws = 0;
        uint32_t d_load = 0;
        uint32_t s_load = 0;
    };
    struct DrawDiagInfo {
        bool is_compute = false;
        uint32_t op_idx = 0;
        uint32_t pass_idx = 0;
        uint32_t pipe_id = 0;
        uint32_t topo = 0;
        uint32_t vcount = 0;
        uint32_t inst_count = 1;
        uint32_t rt_w = 0;
        uint32_t rt_h = 0;
        uint32_t rt_fmt = 0;
        uint32_t mrt_count = 0;
        bool depth_en = false;
        bool stencil_en = false;
        uint32_t fm = 0;
        uint32_t fb_fetch_mask = 0;
        bool indexed = false;
        uint32_t vsb = 0;
        uint32_t fsb = 0;
        uint32_t fst = 0;
        uint32_t vfi = 0;
        uint32_t ffi = 0;
        uint32_t fl = 0;
        uint32_t hl = 0;
        bool t128 = false;
        uint32_t zld = 0;
        uint32_t tg_x = 0, tg_y = 0, tg_z = 0;
        uint32_t lt_x = 0, lt_y = 0, lt_z = 0;
        uint32_t cs_shared_bytes = 0;
        uint32_t cs_bs = 0;
        uint64_t rt_va = 0;
        uint64_t ib_va = 0;
        std::string vs_name;
        std::string fs_name;
    };
    std::vector<PassDiagInfo> cb_pass_diags_;
    std::vector<DrawDiagInfo> cb_draw_diags_;
    struct CbPassBrief {
        uint32_t pass_idx = 0;
        size_t ib_start_dw = 0;
        size_t ib_end_dw = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint16_t bins_x = 0;
        uint16_t bins_y = 0;
        uint8_t color_cnt = 0;
        uint8_t flags = 0; // bit0=G, bit1=F, bit2=L, bit3=Z, bit4=B, bit5=T, bit6=V, bit7=C
        int8_t ts_idx = -1;
        uint16_t f0 = 0;
        uint16_t f1 = 0;
        uint16_t f2 = 0;
        uint32_t draws = 0;
        uint32_t verts = 0;
        uint64_t ib2_va = 0;
        char fs_short[7]{};
        uint16_t bins_emitted = 0;
        uint16_t fb_flushes = 0;
        uint16_t fb_flush_skips = 0;
        uint8_t load0 = 0;
        uint8_t store0 = 0;
        char fs_name[14]{};
        int32_t vp[4]{};
        uint16_t vp_sets = 0;
        uint32_t sc[4]{};
        uint8_t tex_count = 0;
        uint16_t tex_w = 0, tex_h = 0, tex_fmt = 0;
    };
    uint16_t pass_vp_sets_ = 0;
    /// Buffer arguments of the compute passes whose kernel the device has flagged as slow
    /// (SnapDevice::want_cs_arg_capture), kept until completion for `H27-SM-CSARG`.
    struct CsArgSnap {
        uint32_t slot = 0;
        std::shared_ptr<SnapBuffer> buf;
        uint64_t offset = 0;
        uint64_t length = 0;
        uint32_t inline_n = 0;
        bool is_inline = false;
        uint8_t inline_bytes[64]{};
    };
    struct CsArgSnapSet {
        uint32_t brief_idx = 0;
        uint32_t groups[3]{};
        uint32_t local[3]{};
        std::vector<CsArgSnap> args;
    };
    std::vector<CsArgSnapSet> cb_cs_arg_snaps_;
    void capture_cs_args(uint32_t brief_idx, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t lx, uint32_t ly,
                         uint32_t lz);
    uint16_t pass_bins_emitted_ = 0;
    uint32_t pass_fb_flushes_ = 0;
    uint32_t pass_fb_flush_skips_ = 0;
    static std::string format_pass_brief(const CbPassBrief& b);
    std::vector<CbPassBrief> cb_pass_briefs_;
    uint64_t pass_last_ib2_va_ = 0;
    uint64_t cb_submit_ib_va_ = 0;
    struct CbDrawBrief {
        uint8_t pass_idx = 0;
        uint8_t draw_in_pass = 0;
        uint32_t pass_dw_offset = 0;
        uint32_t pipe_id = 0;
        uint32_t vcount = 0;
        uint8_t fb_mask = 0;
        uint8_t fs_full = 0;
        uint8_t fs_half = 0;
        uint8_t fs_flags = 0; // bit0=z, bit1=st, bit2=idx, bit3=unlow, bit4=ep, bit5=wdepth
        uint16_t fs_ins = 0;
        char fs_short[14]{};
    };
    std::vector<CbDrawBrief> cb_draw_briefs_;
    struct PassDrawMark {
        size_t pass_dw_offset = 0;
        uint32_t pipe_id = 0;
        uint32_t vcount = 0;
        uint8_t fb_mask = 0;
        bool writes_depth = false;
        bool z_en = false;
        bool st_en = false;
        bool indexed = false;
        uint8_t rt_cnt = 0;
        uint16_t omask = 0;
        uint16_t wmask3 = 0;
        uint8_t bmask3 = 0;
        uint16_t fs_ins = 0;
        uint8_t fs_full = 0;
        uint8_t fs_half = 0;
        uint8_t fs_bs = 0;
        uint8_t fs_tex = 0;
        uint8_t fs_samp = 0;
        uint8_t fs_pu = 0;
        uint8_t fs_flags = 0; // bit0=bary, bit1=deriv, bit2=ep, bit3=unlow
        uint8_t topo = 0;
        uint16_t sc_x0 = 0;
        uint16_t sc_y0 = 0;
        uint16_t sc_x1 = 0;
        uint16_t sc_y1 = 0;
        std::string fs_name;
    };
    std::vector<PassDrawMark> pass_draw_marks_;
    std::vector<std::string> cb_hang_draw_rows_;
    std::vector<std::shared_ptr<SnapTexture>> xray_color_targets_;
    struct XrayTexSample {
        std::shared_ptr<SnapTexture> tex;
        uint32_t enc_seed = 0;
        uint8_t slot = 0;
    };
    struct XrayPassSummary {
        uint8_t pass_idx = 0;
        char path_ch = 'G';
        uint8_t load = 0;
        uint8_t store = 0;
        uint8_t fb_mask = 0;
        uint8_t dst_ubwc = 0;
        uint8_t dst_recycled = 0;
        uint8_t in_count = 0;
        uint16_t w = 0;
        uint16_t h = 0;
        uint16_t f0 = 0;
        uint16_t draws = 0;
        uint32_t dst_is = 0;
        uint32_t dst_seed = 0;
        uint32_t dst_bo_h = 0;
        uint32_t dst_bo_va_lo = 0;
        uint32_t dst_p1_off = 0;
        uint32_t dst_4cc = 0;
        char shader[16]{};
        std::shared_ptr<SnapTexture> dst0;
        XrayTexSample ins[3]{};
    };
    std::vector<XrayPassSummary> xray_passes_;
    std::vector<std::shared_ptr<SnapTexture>> cb_large_sampled_tex_;
    std::vector<std::shared_ptr<SnapTexture>> cb_large_rt_tex_;
    struct BboCand {
        std::shared_ptr<SnapTexture> dst;
        std::shared_ptr<SnapTexture> src;
        uint32_t cy0 = 0u;
    };
    std::vector<BboCand> cb_bbo_cands_;
    std::unique_ptr<ForensicFrameCapture> probe_cap_;
    void record_probe_draw(a750::PrimitiveTopology topo,
                           bool indexed,
                           bool index_u32,
                           const std::shared_ptr<SnapBuffer>& ibuf,
                           uint64_t ib_offset,
                           uint32_t count,
                           uint32_t inst_count,
                           int32_t base_vertex,
                           uint32_t base_inst) noexcept;
    void reset_ckpt_bo_for_submit() noexcept;
    void report_gpu_hang_and_abort(const char* where,
                                   uint64_t fence,
                                   int32_t kr,
                                   size_t ib_dwords) noexcept;
    struct SurfaceRange {
        void* base;
        size_t bytes;
    };
    std::vector<SurfaceRange> tracked_surfaces_;

    struct ExecStep {
        bool is_cpu = false;
        size_t gpu_dword_offset = 0;
        size_t gpu_dword_count = 0;
        std::function<void()> cpu_fn;
    };
    std::vector<ExecStep> exec_steps_;
    size_t open_gpu_seg_start_ = 0;
    std::vector<std::function<void()>> trailing_cpu_ops_;
    struct WaitEventEntry {
        std::shared_ptr<SnapSharedEvent> ev;
        uint64_t value = 0;
        uint32_t timeout_ms = 64u;
    };
    std::vector<WaitEventEntry> wait_events_;
    std::vector<std::pair<std::shared_ptr<SnapSharedEvent>, uint64_t>> signal_events_;
    bool registered_pending_signals_ = false;
    void register_pending_signals() noexcept;
    void unregister_pending_signals() noexcept;
    std::vector<std::function<void()>> scheduled_handlers_;
    std::vector<std::function<void()>> completed_handlers_;

    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint32_t> status_{0}; // 0=NotEnqueued, 2=Committed, 3=Scheduled, 4=Completed, 5=Error
    std::atomic<uint64_t> kernel_start_ns_{0};
    std::atomic<uint64_t> kernel_end_ns_{0};
    std::atomic<uint64_t> gpu_start_ns_{0};
    std::atomic<uint64_t> gpu_end_ns_{0};
    bool completion_done_ = false;
    bool fence_completed_ = false;
    std::thread::id completion_tid_{};
    uint64_t fence_id_ = 0;
    std::shared_ptr<SnapTexture> last_rt_;
    mutable std::mutex error_mu_;
    std::string error_msg_;
};

class SnapDevice {
public:
    explicit SnapDevice(std::unique_ptr<kmd::KmdTransport> kmd, uint32_t service_port = 0);
    ~SnapDevice();

    [[nodiscard]] static std::unique_ptr<SnapDevice> open_iokit(uint32_t service_port);
    [[nodiscard]] static std::unique_ptr<SnapDevice> open_mock();

    [[nodiscard]] bool valid() const noexcept { return valid_; }
    [[nodiscard]] const kmd::AbiParams& params() const noexcept { return params_; }
    [[nodiscard]] const kmd::AbiDeviceInfo& info() const noexcept { return info_; }
    [[nodiscard]] uint32_t service_port() const noexcept { return service_port_; }
    [[nodiscard]] kmd::KmdTransport* kmd() const noexcept { return kmd_.get(); }
    [[nodiscard]] const std::shared_ptr<GpuBo>& safe_zero_bo() const noexcept { return safe_zero_bo_; }
    [[nodiscard]] uint64_t safe_zero_gpu_va() const noexcept {
        return safe_zero_bo_ ? safe_zero_bo_->gpu_va : 0ull;
    }
    [[nodiscard]] const std::shared_ptr<GpuBo>& safe_sink_bo() const noexcept {
        return safe_sink_bo_ ? safe_sink_bo_ : safe_zero_bo_;
    }
    [[nodiscard]] uint64_t safe_sink_gpu_va() const noexcept {
        if (safe_sink_bo_) return safe_sink_bo_->gpu_va;
        return safe_zero_bo_ ? safe_zero_bo_->gpu_va : 0ull;
    }
    [[nodiscard]] const std::shared_ptr<GpuBo>& safe_tex_desc_bo() const noexcept {
        return safe_tex_desc_bo_;
    }
    [[nodiscard]] uint64_t safe_tex_desc_gpu_va() const noexcept {
        return safe_tex_desc_bo_ ? safe_tex_desc_bo_->gpu_va : 0ull;
    }
    [[nodiscard]] const std::shared_ptr<GpuBo>& safe_samp_desc_bo() const noexcept {
        return safe_samp_desc_bo_;
    }
    [[nodiscard]] uint64_t safe_samp_desc_gpu_va() const noexcept {
        return safe_samp_desc_bo_ ? safe_samp_desc_bo_->gpu_va : 0ull;
    }
    [[nodiscard]] const std::shared_ptr<GpuBo>& diag_ckpt_bo() const noexcept {
        return diag_ckpt_bo_;
    }
    [[nodiscard]] uint64_t diag_ckpt_gpu_va() const noexcept {
        return diag_ckpt_bo_ ? diag_ckpt_bo_->gpu_va : 0ull;
    }
    [[nodiscard]] const std::shared_ptr<GpuBo>& pass_ts_bo() const noexcept {
        return pass_ts_bo_;
    }
    [[nodiscard]] uint64_t pass_ts_gpu_va() const noexcept {
        return pass_ts_bo_ ? pass_ts_bo_->gpu_va : 0ull;
    }
    [[nodiscard]] uint32_t alloc_pass_ts_slot_offset() noexcept {
        return (pass_ts_slot_seq_.fetch_add(1u, std::memory_order_relaxed) & 63u) * 512u;
    }
    /// Live allocated GPU memory in bytes across all active device BOs.
    [[nodiscard]] uint64_t current_allocated_size() const noexcept {
        return allocated_bytes_.load(std::memory_order_acquire);
    }
    /// Device-wide Bindless Tier 2 descriptor heap (`16,384` x 64B slots = 1 MiB).
    [[nodiscard]] apple8::BindlessDescriptorHeap& bindless_heap() noexcept { return bindless_heap_; }
    [[nodiscard]] const apple8::BindlessDescriptorHeap& bindless_heap() const noexcept {
        return bindless_heap_;
    }
    [[nodiscard]] const std::shared_ptr<GpuBo>& bindless_heap_bo() const noexcept {
        return bindless_heap_bo_;
    }
    [[nodiscard]] uint64_t bindless_heap_gpu_va() const noexcept {
        return bindless_heap_bo_ ? bindless_heap_bo_->gpu_va : 0ull;
    }
    uint32_t alloc_bindless_texture_slot(const uint32_t dwords[16],
                                         std::shared_ptr<BindlessSlotGuard>* out_guard);
    void update_bindless_texture_slot(uint32_t slot, const uint32_t dwords[16]) noexcept;
    uint32_t alloc_bindless_sampler_slot(const uint32_t dwords[4],
                                         std::shared_ptr<BindlessSlotGuard>* out_guard);
    uint32_t alloc_bindless_raw_slot(const void* bytes,
                                     size_t byte_count,
                                     std::shared_ptr<BindlessSlotGuard>* out_guard);
    void free_bindless_slot(uint32_t slot) noexcept;
    void flush_bindless_heap_if_dirty() noexcept;
    [[nodiscard]] std::shared_ptr<SnapTexture> lookup_texture_by_resource_id(uint64_t rid) const;
    [[nodiscard]] std::shared_ptr<SnapSampler> lookup_sampler_by_resource_id(uint64_t rid) const;
    [[nodiscard]] std::shared_ptr<SnapAccelerationStructure> lookup_accel_by_resource_id(
        uint64_t rid) const;
    [[nodiscard]] std::shared_ptr<SnapVisibleFunctionTable> lookup_vft_by_resource_id(
        uint64_t rid) const;
    [[nodiscard]] std::shared_ptr<SnapIntersectionFunctionTable> lookup_ift_by_resource_id(
        uint64_t rid) const;
    [[nodiscard]] uint32_t alloc_ckpt_slot_offset() noexcept {
        return (ckpt_slot_seq_.fetch_add(1u, std::memory_order_relaxed) & 63u) * 64u;
    }
    [[nodiscard]] static bool is_non_backboard_client() noexcept;

    enum class AnonMapMode : uint8_t {
        CoherentRo = 0, // GPU read-only (IB, stage, shader ISA, safe descriptors): perm=1, wb=1, sh=3
        CoherentRw = 1, // CPU-written buffer (VB/IB/UBO, never RT): perm=3, wb=1, sh=3
        NonCoherentRw = 2, // GPU-written render target / depth / ckpt: perm=3, wb=0, sh=2
        PrivateLlccRw = 3, // Strictly GPU-only private BO: perm=3, wb=2, sh=2 (LLCC_GPU scid=9)
    };

    /// cpu_exposed: cpu_ptr will be handed to a client (MTLBuffer contents) and must be Normal memory.
    std::shared_ptr<GpuBo> alloc_gpu_bo(uint64_t size,
                                        uint64_t align = 4096u,
                                        bool zero_if_recycled = true,
                                        AnonMapMode anon_mode = AnonMapMode::NonCoherentRw,
                                        bool cpu_exposed = false,
                                        bool cpu_deferrable = false);
    /// Writes the AIR bitcode of a function that failed to compile to the unified log
    /// (`H27-SM-AIR`), once per distinct bitcode, so it can be brought back to the host. On by
    /// default; SNAPMETAL_AIR_DUMP=0 turns it off, SNAPMETAL_AIR_DUMP_MAX_KB sets the per-function
    /// cap (2048; 8 MiB a process). Synchronous, about 1.5 ms per 522 bytes, so the lines are out before a caller
    /// that aborts on the failure gets to do so. Returns the number of lines written (0 on the
    /// host unless `force_for_test`, where the lines are only counted).
    size_t dump_failed_air(const char* stage, const SnapFunction* fn, const std::string& reason,
                           bool force_for_test = false) noexcept;
    /// With a failed function, everything it was linked with (`H27-SM-AIRLINK` lines, and each linked
    /// function's bitcode through dump_failed_air with stage "link"): reference name, entry, and for
    /// a stitched function its graph and blocks, recursively. With the kernel's own lines that is the
    /// whole input of the compile. Returns the number of lines written (counted on the host when forced).
    size_t dump_linked_air(const SnapFunction* parent,
                           const std::vector<std::pair<std::string, std::shared_ptr<SnapFunction>>>& linked,
                           bool force_for_test = false) noexcept;
    std::mutex air_dump_mu_;
    std::vector<uint64_t> air_dump_payload_hashes_; ///< bitcode already written
    std::vector<uint64_t> air_dump_header_keys_;    ///< (bitcode, name, constants) already announced
    uint64_t air_dump_budget_used_ = 0u;            ///< bitcode bytes written by this process
    /// Slow compute kernels (`H27-SM-CSARG`): the first time a compute pass of an application
    /// takes 20 ms or more its kernel name is flagged; the next command buffer that dispatches that
    /// kernel keeps its buffer arguments, and if it is slow again they are written to the log,
    /// once per kernel (at most 16 kernels per process). Nothing is kept for other kernels.
    [[nodiscard]] bool want_cs_arg_capture(const char* fn) noexcept;
    /// Flags `fn` as slow. Returns true if the caller holds a capture and should dump it now.
    [[nodiscard]] bool note_slow_cs(const char* fn, bool have_capture) noexcept;
    std::atomic<uint32_t> slow_cs_pending_{0u};
    std::mutex slow_cs_mu_;
    std::vector<std::pair<std::string, bool>> slow_cs_; ///< kernel name (13 chars), dumped
    /// Whether this command buffer's passes should go to the unified log although the frame is
    /// within budget: an application process that has reported an error gets one frame with at
    /// least 4 passes every 5 s, 24 in total (`H27-SM-FRAME` / `H27-SM-PASS` with `vp= sc= tex=`).
    [[nodiscard]] bool take_detail_frame_slot(uint32_t passes, uint64_t now_ns, bool force_for_test = false) noexcept;
    std::atomic<uint32_t> detail_frames_logged_{0u};
    std::atomic<uint64_t> last_detail_frame_ns_{0u};
    /// Per-process census of compressed / software-decoded texture formats and how they are
    /// uploaded (`H27-SM-TEXFMT`), logged at the 1st, 4th, 16th ... event of each format.
    enum class TexEvent : uint8_t { Create, ReplaceFull, ReplacePart, BlitFromBuffer, BlitFromTexture, Fail, Count };
    struct TexFmtCensus {
        uint64_t n[static_cast<size_t>(TexEvent::Count)]{};
        uint32_t first_w = 0, first_h = 0, first_mips = 0;
    };
    /// Returns the line to log (empty if this event is not a reporting point); also writes it to
    /// the unified log on the device.
    std::string note_tex_event(const SnapTexture& tex, TexEvent ev, uint32_t w, uint32_t h, uint32_t level,
                               uint32_t bytes_per_row) noexcept;
    std::mutex tex_census_mu_;
    std::unordered_map<uint32_t, TexFmtCensus> tex_census_;
    /// Moves a live BO to another accounting class (`H27-SM-VO`). Null-safe, thread-safe.
    void set_bo_origin(GpuBo* bo, BoOrigin origin) noexcept;
    void set_bo_origin(const std::shared_ptr<GpuBo>& bo, BoOrigin origin) noexcept {
        set_bo_origin(bo.get(), origin);
    }
    /// Removes a BO from the accounting (its last reference is gone).
    void drop_bo_origin(GpuBo* bo) noexcept;
    /// Live BO count / bytes per BoOrigin.
    std::atomic<uint64_t> stat_origin_count[kBoOriginCount]{};
    std::atomic<uint64_t> stat_origin_bytes[kBoOriginCount]{};
    /// Live MTLHeap objects and the sizes they were created with (kept by the Metal bundle).
    /// `H27-SM-ROT`: when the compositor starts rendering to a scan-out surface whose rotation
    /// differs from the previous scan-out target's (the display orientation changed), the next 3
    /// command buffers log every render pass (attachments) and every draw (viewport, scissor,
    /// fragment textures, the start of the vertex data), plus the rotated-shadow events. On by
    /// default in backboardd only (SNAPMETAL_ROT_DIAG=0 turns it off), at most 8 captures per boot.
    [[nodiscard]] bool rot_diag_enabled() const noexcept { return rot_diag_enabled_; }
    void set_rot_diag_for_test(bool on) noexcept { rot_diag_enabled_ = on; }
    /// Called with the rotation of each scan-out render target; starts a capture on a change.
    void rot_diag_observe_scanout_target(uint32_t rotation) noexcept;
    /// One of the capture's command buffers, if any are left: returns the trigger number (0 = none).
    [[nodiscard]] uint32_t rot_diag_take_cb(uint32_t* out_cb_serial) noexcept;
    /// Writes a command buffer's lines to the unified log from a helper thread, paced so the log
    /// daemon keeps up; on the host they are kept for tests.
    void rot_diag_emit(std::vector<std::string>&& lines, const char* tag = "H27-SM-ROT") noexcept;
    /// `H27-SM-PDRAW`, by hand: in an app (not the compositor), a Volume-Down press captures the next
    /// command buffer from its next render pass on, and the whole one after it: draw lines add the
    /// vertex function, samplers, and the first 64 bytes of the bound vertex / fragment buffers; the AIR
    /// of both functions is written once (H27-SM-AIR, stage pvs / pfs). SNAPMETAL_PRESENT_DIAG=0 turns
    /// it off.
    [[nodiscard]] bool present_diag_enabled() const noexcept { return present_diag_enabled_; }
    void set_present_diag_for_test(bool on) noexcept { present_diag_enabled_ = on; }
    void present_diag_observe_drawable() noexcept;
    void present_diag_arm() noexcept; ///< (a Volume-Down press, or a test)
    [[nodiscard]] uint32_t present_diag_take_cb(uint32_t* out_cb_serial) noexcept;
    /// `H27-SM-CSDISP`, by hand: a Volume-Down press (the kernel's capture counter) makes the app's
    /// next 8 compute command buffers bracket each dispatch with wait-for-idle timestamps; each one's
    /// GPU time, groups, private memory and registers are written out, with the AIR of the 3 slowest
    /// kernels (H27-SM-AIR stage "slow"). Nothing runs until a press. SNAPMETAL_DISP_DIAG=0 turns it off.
    [[nodiscard]] bool disp_diag_enabled() const noexcept { return disp_diag_enabled_; }
    void set_disp_diag_for_test(bool on) noexcept {
        disp_diag_enabled_ = on;
        diag_lines_to_host_ = true; // keep the lines for the test even on a device-mode mock
    }
    [[nodiscard]] uint32_t error_count_for_test(SnapErrorCode code) {
        std::lock_guard<std::mutex> lock(diag_mu_);
        const uint32_t raw = static_cast<uint32_t>(code);
        return (raw >= 0x68e0u && raw < 0x68e0u + error_counts_.size()) ? error_counts_[raw - 0x68e0u] : 0u;
    }
    [[nodiscard]] std::string last_error_for_test() {
        std::lock_guard<std::mutex> lock(diag_mu_);
        return last_error_;
    }
    void disp_diag_arm_for_test(int32_t cbs) noexcept { disp_diag_cbs_left_.store(cbs, std::memory_order_relaxed); }
    bool diag_lines_to_host_ = false;
    /// Polls the Volume-Down capture counter (at most every 80 ms); a new press arms 8 command buffers
    /// (and an H27-SM-PDRAW capture).
    void disp_diag_poll_press() noexcept;
    [[nodiscard]] bool disp_diag_take_cb() noexcept {
        int32_t left = disp_diag_cbs_left_.load(std::memory_order_acquire);
        while (left > 0) {
            if (disp_diag_cbs_left_.compare_exchange_weak(left, left - 1, std::memory_order_acq_rel)) return true;
        }
        return false;
    }
    void disp_diag_emit(std::vector<std::string>&& lines) noexcept { rot_diag_emit(std::move(lines), "H27-SM-CSDISP"); }
    bool disp_diag_enabled_ = false;
    std::atomic<int32_t> disp_diag_cbs_left_{0};
    std::atomic<uint32_t> disp_diag_press_seen_{0u};
    std::atomic<uint64_t> disp_diag_last_poll_ns_{0u};
    /// Writes the AIR of a pipeline's two functions once per pipeline (at most 24 per process).
    void present_diag_dump_air(const SnapRenderPipeline& p) noexcept;
    std::vector<uint32_t> present_diag_dumped_;
    bool present_diag_enabled_ = false;
    std::atomic<uint32_t> present_diag_drawables_{0u};
    std::atomic<uint32_t> present_diag_triggers_{0u};
    std::atomic<int32_t> present_diag_cb_budget_{0};
    [[nodiscard]] std::vector<std::string> rot_diag_lines_for_test();
    /// Pre-roll (SnapCommandBuffer::rot_diag_check_draw): a recorded command buffer is kept (the last
    /// 4 in a row); a scan-out command buffer without such a draw drops them; an orientation change
    /// writes them out ahead of its own capture. Returns the serial for a new pre-roll buffer.
    [[nodiscard]] uint32_t rot_diag_preroll_serial() noexcept {
        return rot_diag_cb_serial_.fetch_add(1u, std::memory_order_relaxed) + 1u;
    }
    void rot_diag_keep_preroll(std::vector<std::string>&& lines) noexcept;
    void rot_diag_drop_preroll() noexcept;
    bool rot_diag_enabled_ = false;
    std::deque<std::vector<std::string>> rot_diag_preroll_;
    std::atomic<uint32_t> rot_diag_preroll_count_{0u};
    std::atomic<int32_t> rot_diag_last_scanout_rot_{-1};
    std::atomic<uint32_t> rot_diag_triggers_{0u};
    std::atomic<int32_t> rot_diag_cb_budget_{0};
    std::atomic<uint32_t> rot_diag_cb_serial_{0u};
    std::mutex rot_diag_mu_;
    std::vector<std::string> rot_diag_host_lines_;
    /// An entry point that would touch a rotated surface's stored pixels in the client's coordinates
    /// refuses and reports (`H27-SM-ERR ... rot bypass:<entry>`), once per entry kind.
    void report_rot_bypass(const char* entry, const SnapTexture& tex) noexcept;
    /// Rotated write-backs emitted early because another wrapper of the same BO was about to use it.
    std::atomic<uint64_t> stat_rot_cross_flushes{0};
    std::atomic<uint64_t> stat_heaps_live{0};
    std::atomic<uint64_t> stat_heaps_declared_bytes{0};
    /// Live Metal buffer / texture wrapper objects (kept by the Metal bundle).
    std::atomic<uint64_t> stat_obj_buffers_live{0};
    std::atomic<uint64_t> stat_obj_textures_live{0};
    /// Command buffer life cycle, cumulative: destroyed[0] = never committed, [1] = committed but
    /// not finished, [2] = finished. Live counts per phase follow by subtraction.
    std::atomic<uint64_t> stat_cb_created{0};
    std::atomic<uint64_t> stat_cb_committed{0};
    std::atomic<uint64_t> stat_cb_finished{0};
    std::atomic<uint64_t> stat_cb_destroyed[3]{};
    std::atomic<uint64_t> cb_live_reported_{0u}; ///< last power-of-two live count reported
    std::atomic<uint64_t> last_vo_err_ns_{0u};
    /// `key=value` text of the `H27-SM-VO` line (who owns the live BOs). `pool_bytes` is the free
    /// pool size, or UINT64_MAX when the caller cannot take mu_ to read it.
    [[nodiscard]] std::string format_vm_origins(uint64_t pool_bytes) const;
    /// Writes `H27-SM-VO` to the unified log. `why`: "step" (with SM-VM), "cb" (live command
    /// buffers doubled), "err" (a BO allocation failed).
    void report_vm_origins(const char* why, bool may_lock_mu) noexcept;
    void note_cb_created() noexcept;
    /// Creates the CPU view of a BO allocated with cpu_deferrable (GpuBo::cpu()). Returns the
    /// address, or null if the KMD cannot map it. Thread-safe; the view stays until the BO dies.
    void* materialize_bo_cpu_view(const GpuBo* bo) noexcept;
    bool reback_deferred_bo_locked(GpuBo* bo, void* device_view, uint32_t token) noexcept;
    /// Whether BOs nobody may read from the CPU right away (textures, Private buffers) are
    /// allocated without a CPU view. SNAPMETAL_LAZY_CPU_VIEW=0/1 overrides the default, which is
    /// on for every process except backboardd (the address-space exhaustion this removes was
    /// seen in apps; backboardd keeps eager views until it has been A/B tested on the device).
    /// What recent command buffers staged, for sizing the next one's first stage BO: the largest
    /// recent total, decaying by 1/8 per command buffer that used less.
    [[nodiscard]] uint64_t stage_bytes_hint() const noexcept {
        return stage_bytes_hint_.load(std::memory_order_relaxed);
    }
    void note_stage_bytes_used(uint64_t used) noexcept {
        uint64_t prev = stage_bytes_hint_.load(std::memory_order_relaxed);
        const uint64_t next = std::max<uint64_t>(used, prev - (prev >> 3u));
        stage_bytes_hint_.store(next, std::memory_order_relaxed);
    }
    [[nodiscard]] bool lazy_cpu_view_enabled() const noexcept { return lazy_cpu_view_enabled_; }
    void set_lazy_cpu_view_for_test(bool on) noexcept { lazy_cpu_view_enabled_ = on; }
    /// Compute / tile functions that cannot be compiled are replaced by a function that does
    /// nothing (still the default, see SnapDevice's constructor) or, with
    /// SNAPMETAL_CS_NOOP_FALLBACK=0, fail their pipeline with an error as Metal does.
    /// Frame-time changes that are A/B tested on the device. backboardd takes no environment, so
    /// the default is a build setting (SNAPMETAL_FRAMEFIX_DEFAULT, see
    /// scripts/build-and-package-snapmetal.py --framefix); SNAPMETAL_FRAMEFIX=<mask> overrides it.
    ///   bit 0: a GMEM bin flushes CCU->GMEM before an fb_fetch segment only if the segment reads
    ///          grid cells written in that bin since its last flush (was: if anything was drawn).
    ///   bit 1: passes without depth/stencil also use the 384 KiB of GMEM below the colour cache
    ///          that the depth cache is given (fewer bins). No hardware evidence that this is safe.
    ///   bit 2: that flush waits for idle once (flush, invalidate, wait) instead of twice (flush,
    ///          wait, invalidate, wait). No hardware evidence that this is safe.
    enum : uint32_t { kFramefixFbCellFlush = 1u, kFramefixNoDepthGmem = 2u, kFramefixFbOneWfi = 4u };
    /// fb_fetch flushes emitted / left out by bit 0, summed over bins and passes (GMEM path).
    std::atomic<uint64_t> stat_fb_bin_flushes{0};
    std::atomic<uint64_t> stat_fb_bin_flush_skips{0};
    [[nodiscard]] bool framefix(uint32_t bit) const noexcept { return (framefix_mask_ & bit) != 0u; }
    void set_framefix_for_test(uint32_t mask) noexcept { framefix_mask_ = mask; }
    [[nodiscard]] uint32_t framefix_mask() const noexcept { return framefix_mask_; }
    [[nodiscard]] bool cs_noop_fallback_enabled() const noexcept { return cs_noop_fallback_; }
    void set_cs_noop_fallback_for_test(bool on) noexcept { cs_noop_fallback_ = on; }
    void set_private_memory_for_test(bool on) noexcept { private_memory_enabled_ = on; }
    /// SnapIR of the rotate copy kernel `kind` (0 = 90, 1 = 270, 2 = 180); host only.
    [[nodiscard]] const compiler::SnapFunction* rotate_copy_ir_for_test(uint32_t kind, bool turned = false) {
        auto pipes = get_or_create_unaligned_copy_pipelines(turned);
        return (pipes && kind < pipes->rotate_ir_for_test.size()) ? &pipes->rotate_ir_for_test[kind] : nullptr;
    }
    /// Per-fiber private memory switch (parsed once from `SNAPMETAL_PVT_MEM`, default 0 = off):
    ///   0 = off (existing safe_sink_gpu_va() + register-only private arrays / 48-vec4 cap)
    ///   1 = conservative CS register plumbing / bounds-check hook (gated on verified HW bitfields)
    ///   2 = large-array backing hook (gated on verified Cat6 ldp/stp encodings)
    ///   3 = register-spill hook (gated on verified Cat6 ldp/stp encodings)
    [[nodiscard]] uint32_t pvt_mem_mode() const noexcept { return pvt_mem_mode_; }
    void set_pvt_mem_mode_for_test(uint32_t mode) noexcept {
        pvt_mem_mode_ = std::min<uint32_t>(mode, 3u);
    }
    [[nodiscard]] bool pvt_mem_selftest_enabled() const noexcept { return pvt_mem_selftest_enabled_; }
    /// Runs the one-shot per-process `H27-SM-SELFTEST` runner when `SNAPMETAL_PVT_MEM_SELFTEST=1`
    /// (or when `force_for_test` is true). Returns the emitted `H27-SM-SELFTEST: ...` line, or an
    /// empty string if disabled or already executed.
    std::string run_pvt_mem_selftest(bool force_for_test = false);
    [[nodiscard]] bool hw_rt_selftest_enabled() const noexcept { return hw_rt_selftest_enabled_; }
    /// Opt-in Adreno 750 hardware `ray_intersection` (`0x0e`) silicon self-test gated by
    /// `SNAPMETAL_RT_SELFTEST=1` (default 0; never runs unconditionally at boot).
    std::string run_hw_rt_selftest(bool force_for_test = false);
    /// Allocates an immutable `CoherentRo` shader BO, copies `data`, flushes CPU caches to DRAM,
    /// and marks the BO `immutable_flushed = true` / `cpu_writable_noncoherent = false`.
    std::shared_ptr<GpuBo> upload_immutable_shader_bo(const void* data, size_t bytes);
    std::atomic<uint64_t> stat_cs_build_refused{0};
    std::atomic<uint64_t> stat_cs_noop_substituted{0};
    /// Compute pipelines built with private memory (registers did not hold them).
    std::atomic<uint64_t> stat_cs_private_memory{0};
    /// Compute dispatches whose private memory lives in a buffer (one group-slot buffer each).
    std::atomic<uint64_t> stat_private_batches{0};
    /// Stitched kernel graphs (Core Image) compiled through the stitched-kernel wrapper.
    std::atomic<uint64_t> stat_cs_stitched_kernels{0};
    std::shared_ptr<GpuBo> import_host_memory(void* base_addr,
                                              size_t size_bytes,
                                              std::function<void()> deallocator = {},
                                              uint32_t iosurface_id = 0u,
                                              std::shared_ptr<void> host_pin = {},
                                              bool gpu_writable = true);
    void release_bo(GpuBo* bo) noexcept;
    bool flush_noncoherent_bo(const GpuBo* bo) noexcept;
    bool flush_noncoherent_range(const GpuBo* bo,
                                 const void* addr,
                                 size_t bytes,
                                 bool invalidate,
                                 bool barrier = true) noexcept;
    bool flush_noncoherent_anon_bo(const GpuBo* bo) noexcept { return flush_noncoherent_bo(bo); }

    std::shared_ptr<GpuBo> acquire_pooled_bo(uint64_t min_bytes,
                                             AnonMapMode anon_mode = AnonMapMode::NonCoherentRw);
    void recycle_pooled_bo(std::shared_ptr<GpuBo> bo);
    void trim_idle_bo_pool(uint64_t keep_bytes) noexcept;
    [[nodiscard]] bool env_enable_sds() const noexcept;
    [[nodiscard]] bool env_enable_ubwc() const noexcept;
    [[nodiscard]] bool env_concurrent_resolve() const noexcept;
    [[nodiscard]] bool env_concurrent_binning() const noexcept;
    [[nodiscard]] bool env_enable_lrz() const noexcept;
    [[nodiscard]] bool env_fb_coh_skip() const noexcept;
    [[nodiscard]] bool env_subpass_fence() const noexcept;
    [[nodiscard]] bool env_gmem_vsc() const noexcept;
    [[nodiscard]] int8_t env_vsc_mode() const noexcept; // 0=auto, 1=force_on, 2=force_off
    [[nodiscard]] bool env_force_sysmem() const noexcept;
    [[nodiscard]] int8_t env_gmem_mode() const noexcept;
    [[nodiscard]] bool env_pass_ckpt() const noexcept;
    std::vector<uint32_t> acquire_ib_scratch();
    void recycle_ib_scratch(std::vector<uint32_t>&& buf) noexcept;
    std::vector<uint32_t> acquire_pass_ib_scratch();
    void recycle_pass_ib_scratch(std::vector<uint32_t>&& buf) noexcept;

    std::shared_ptr<SnapBuffer> new_buffer(uint64_t length, uint32_t options, const void* init_bytes = nullptr);
    std::shared_ptr<SnapBuffer> new_buffer_no_copy(void* pointer,
                                                   uint64_t length,
                                                   uint32_t options,
                                                   std::function<void()> deallocator = {},
                                                   uint32_t iosurface_id = 0u,
                                                   std::shared_ptr<void> host_pin = {},
                                                   bool host_pin_is_iosurface_ref = false);
    std::shared_ptr<SnapTexture> new_texture(const TextureDescriptor& desc);
    std::shared_ptr<SnapTexture> new_texture_on_iosurface(const TextureDescriptor& desc,
                                                          void* base_addr,
                                                          size_t alloc_bytes,
                                                          size_t plane_offset,
                                                          size_t bytes_per_row,
                                                          uint32_t iosurface_plane = 0u,
                                                          uint32_t iosurface_plane_count = 0u,
                                                          uint32_t iosurface_4cc = 0u,
                                                          uint32_t iosurface_id = 0u,
                                                          std::shared_ptr<void> host_pin = {},
                                                          size_t plane1_offset = 0u,
                                                          size_t plane1_bytes_per_row = 0u);
    std::shared_ptr<SnapTexture> new_texture_view(const std::shared_ptr<SnapTexture>& parent,
                                                  uint32_t pixel_format,
                                                  uint32_t texture_type,
                                                  uint32_t level_offset,
                                                  uint32_t slice_offset,
                                                  uint32_t mip_levels,
                                                  uint32_t array_len,
                                                  uint32_t swizzle_packed);
    std::shared_ptr<SnapSampler> new_sampler(const a750::SamplerDesc& desc);
    /// `owner` (optional, v50): keeps `data` alive for the library's lifetime so the metallib is
    /// borrowed instead of copied (see compiler::ByteBlob).
    std::shared_ptr<SnapLibrary> new_library(const uint8_t* data, size_t size, std::string* out_err,
                                             std::shared_ptr<const void> owner = nullptr);
    std::shared_ptr<SnapRenderPipeline> new_render_pipeline(const SnapRenderPipelineDesc& desc,
                                                            std::string* out_err);
    std::shared_ptr<SnapComputePipeline> new_compute_pipeline(
        const std::shared_ptr<SnapFunction>& fn,
        std::string* out_err,
        const std::vector<std::pair<std::string, std::shared_ptr<SnapFunction>>>& linked_fns = {},
        const std::vector<std::shared_ptr<SnapBinaryArchive>>& binary_archives = {},
        const std::vector<std::shared_ptr<SnapDynamicLibrary>>& preloaded_libraries = {},
        bool fail_on_binary_archive_miss = false,
        bool support_indirect_command_buffers = false,
        uint32_t max_total_threads_per_threadgroup = 0u);
    std::shared_ptr<SnapTilePipeline> new_tile_pipeline(const SnapTilePipelineDesc& desc,
                                                        std::string* out_err);
    std::shared_ptr<SnapMeshPipeline> new_mesh_render_pipeline(const SnapMeshPipelineDesc& desc,
                                                               std::string* out_err);
    std::shared_ptr<SnapArgumentEncoder> new_argument_encoder(
        const std::vector<apple8::ArgumentFieldDesc>& descs);
    std::shared_ptr<SnapAccelerationStructure> new_acceleration_structure(uint64_t size,
                                                                          bool is_tlas = false);
    [[nodiscard]] apple8::AccelStructSizes acceleration_structure_sizes(
        const apple8::BlasBuildDesc& desc) const noexcept;
    [[nodiscard]] apple8::AccelStructSizes acceleration_structure_sizes(
        const apple8::TlasBuildDesc& desc) const noexcept;
    [[nodiscard]] std::shared_ptr<apple8::GpuBvh8Builder> get_or_create_gpu_bvh8_builder();
    std::shared_ptr<SnapVisibleFunctionTable> new_visible_function_table(uint32_t function_count);
    std::shared_ptr<SnapIntersectionFunctionTable> new_intersection_function_table(
        uint32_t function_count);
    std::shared_ptr<SnapIndirectCommandBuffer> new_indirect_command_buffer(
        const apple8::IndirectCommandBufferDesc& desc);
    std::shared_ptr<SnapBinaryArchive> new_binary_archive(const std::string& path = {},
                                                          const std::string& label = {},
                                                          std::string* out_err = nullptr);
    std::shared_ptr<SnapDynamicLibrary> new_dynamic_library(const std::shared_ptr<SnapLibrary>& lib,
                                                            const std::string& install_name = {},
                                                            std::string* out_err = nullptr);
    std::shared_ptr<SnapDynamicLibrary> new_dynamic_library_from_file(const std::string& path,
                                                                      std::string* out_err = nullptr);
    std::shared_ptr<SnapPipelineLibrary> new_pipeline_library(const std::string& path = {},
                                                              const std::string& label = {},
                                                              std::string* out_err = nullptr);
    std::shared_ptr<SnapCounterSampleBuffer> new_counter_sample_buffer(
        uint32_t sample_count,
        apple8::CounterSampleBufferStore::CounterSetKind kind =
            apple8::CounterSampleBufferStore::CounterSetKind::Timestamp,
        const std::string& label = {});
    void sample_timestamps(uint64_t* out_cpu_ns, uint64_t* out_gpu_ns) noexcept;
    std::shared_ptr<SnapRasterizationRateMap> new_rasterization_rate_map(
        const apple8::RasterizationRateMapEngine::MapDesc& desc);
    std::shared_ptr<SnapResidencySet> new_residency_set(const std::string& label = {});
    std::shared_ptr<SnapSparseTexture> new_sparse_texture(const TextureDescriptor& desc);
    [[nodiscard]] apple8::Size3D sparse_tile_size_for_format(uint32_t mtl_pixel_format,
                                                             uint32_t sample_count = 1u,
                                                             bool is_3d = false) const noexcept;
    static void get_default_sample_positions(uint32_t sample_count,
                                             a750::SamplePosition* out_positions) noexcept;
    [[nodiscard]] std::shared_ptr<SnapRenderPipeline> lookup_render_pipeline(uint64_t pipe_id) const;
    [[nodiscard]] std::shared_ptr<SnapComputePipeline> lookup_compute_pipeline(uint64_t pipe_id) const;
    [[nodiscard]] std::shared_ptr<SnapMeshPipeline> lookup_mesh_pipeline(uint64_t pipe_id) const;
    [[nodiscard]] std::shared_ptr<GpuBo> lookup_bo_containing_va(uint64_t gpu_va) const;
    [[nodiscard]] std::shared_ptr<GpuBo> lookup_bo_containing_cpu_ptr(const void* cpu_ptr) const;
    /// Helper for `SnapBinaryArchive` to compile and archive a single stage shader blob.
    bool compile_and_archive_shader(
        const std::shared_ptr<SnapFunction>& fn,
        compiler::ShaderStage stage,
        const std::vector<std::pair<std::string, std::shared_ptr<SnapFunction>>>& linked_fns,
        const std::vector<std::shared_ptr<SnapDynamicLibrary>>& preloaded_libraries,
        apple8::BinaryArchiveStore* dst_archive,
        std::string* out_err);
    std::shared_ptr<SnapFence> new_fence();
    std::shared_ptr<SnapCommandQueue> new_command_queue();
    bool set_gpu_priority(uint32_t foreground, uint32_t background) noexcept;
    bool alloc_coherent_ro_slab(const void* data,
                                size_t bytes,
                                size_t align,
                                std::shared_ptr<GpuBo>* out_bo,
                                uint64_t* out_gpu_va);
    /// Lazy 16 KiB device-wide zero-initialized ROG pixel spinlock table (4096 x u32).
    [[nodiscard]] std::shared_ptr<GpuBo> get_or_alloc_rog_lock_bo();
    static constexpr uint32_t kVscSlotCount = 4u;
    /// Lazy 32-pipe VSC visibility stream buffers for heavy-geometry GMEM binning.
    [[nodiscard]] bool get_or_alloc_vsc_buffers(a750::VscBinningBuffers* out_vsc,
                                                std::shared_ptr<GpuBo>* out_draw_bo,
                                                std::shared_ptr<GpuBo>* out_prim_bo,
                                                std::shared_ptr<GpuBo>* out_size_bo,
                                                std::shared_ptr<GpuBo>* out_vis_scratch_bo = nullptr,
                                                int32_t preferred_slot = -1);
    std::string format_vsc_hang_snapshot();
    void wait_idle();
    void wait_bo_idle(const GpuBo* bo, bool writes_only = false);
    void notify_bo_idle() noexcept;
    [[nodiscard]] uint64_t compute_gpu_event_wait_budget_ms(SnapSharedEvent::Origin origin,
                                                            uint64_t requested_ms,
                                                            bool consume_probe_slot = true) noexcept;
    void note_gpu_event_wait_outcome(SnapSharedEvent::Origin origin,
                                     bool succeeded,
                                     bool waited) noexcept;

    static bool map_mtl_pixel_format(uint32_t mtl_fmt,
                                     gmem::PixelFormat* out_fmt,
                                     bool* out_srgb,
                                     uint32_t* out_bpp) noexcept;
    static bool map_offscreen_mtl_pixel_format(uint32_t mtl_fmt,
                                               gmem::PixelFormat* out_fmt,
                                               bool* out_srgb,
                                               uint32_t* out_bpp) noexcept;
    static bool is_compressed_format(gmem::PixelFormat fmt) noexcept;
    static void compressed_block_dims(gmem::PixelFormat fmt, uint32_t* out_bw, uint32_t* out_bh) noexcept;
    static bool force_dcache_flush_enabled() noexcept;
    static void dcache_clean_poc(const void* addr, size_t bytes, bool barrier = true) noexcept;
    static void dcache_clean_invalidate_poc(const void* addr, size_t bytes, bool barrier = true) noexcept;
    static void dcache_pre_clean_barrier() noexcept;
    static void dcache_sync_poc() noexcept;
    static void dcache_flush(void* addr, size_t bytes) noexcept;
    static void force_dcache_flush(const void* addr, size_t bytes) noexcept;
    static uint32_t query_iosurface_seed(const void* iosurface_ref) noexcept;
    void emit_marker(uint16_t code) noexcept;
    void report_slow_op(uint8_t op_id, const char* op_name, uint64_t elapsed_ms,
                        const char* detail = nullptr, uint64_t arg = 0u) noexcept;
    void record_cb_perf(uint64_t gpu_us, uint64_t enc_us, uint64_t dcache_us,
                        uint32_t passes, uint32_t gmem_p, uint32_t vsc_p, uint32_t tile_p,
                        uint32_t fb_p, uint32_t draws, uint32_t dispatches,
                        uint32_t xr10_ops, uint32_t xr10_skip,
                        const char* top_shader,
                        const char* slow_passes = nullptr,
                        uint64_t hw_us = 0ull) noexcept;
    void record_blur_shader(uint32_t pipe_id, const char* name, char path_ch, bool fb_fetch,
                            uint16_t fmt, uint16_t w, uint16_t h) noexcept;
    void flush_shader_disk_cache() noexcept;
    void emit_client_diag_row(const char* tag = nullptr, const char* extra = nullptr) noexcept;
    void note_error(const std::string& msg) noexcept;
    void record_error(SnapErrorCode code, int32_t kr, const std::string& detail) noexcept;
    void set_gop_status_row(const std::string& line) noexcept;
    void set_pixel_probe_row(const std::string& line) noexcept;
    void set_last_pipe_row(const std::string& line) noexcept;
    void set_last_bind_row(const std::string& line) noexcept;
    void set_last_draw_row(const std::string& line) noexcept;
    void set_first_draw_row(const std::string& line) noexcept;
    void append_commit_row(const std::string& row) noexcept;
    void append_pipe_trace(uint32_t pipe_id, const std::string& row) noexcept;
    void set_ckpt_row(size_t idx, const std::string& row) noexcept;
    void set_isa_dump_row(size_t idx, const std::string& row) noexcept;
    [[nodiscard]] std::string last_pipe_row() const {
        std::lock_guard<std::mutex> lock(diag_mu_);
        return last_pipe_row_;
    }
    [[nodiscard]] std::string last_bind_row() const {
        std::lock_guard<std::mutex> lock(diag_mu_);
        return last_bind_row_;
    }
    [[nodiscard]] std::string last_draw_row() const {
        std::lock_guard<std::mutex> lock(diag_mu_);
        return last_draw_row_;
    }
    [[nodiscard]] std::string first_draw_row() const {
        std::lock_guard<std::mutex> lock(diag_mu_);
        return first_draw_row_;
    }
    void flush_diag_rows(bool force = false) noexcept;

    [[nodiscard]] TelemetrySnapshot snapshot_telemetry() const;
    [[nodiscard]] std::vector<ErrorRecord> snapshot_errors() const;
    [[nodiscard]] ForensicProbe& probe() noexcept { return probe_; }
    [[nodiscard]] const ForensicProbe& probe() const noexcept { return probe_; }

    struct UnalignedCopyPipelines {
        std::shared_ptr<SnapComputePipeline> copy_u8;
        std::shared_ptr<SnapComputePipeline> copy_u16;
        std::shared_ptr<SnapComputePipeline> copy_u32;
        std::shared_ptr<SnapComputePipeline> copy_u64;  ///< turned set only
        std::shared_ptr<SnapComputePipeline> copy_u128; ///< turned set only
        std::shared_ptr<SnapComputePipeline> xr10_bgra64_unpack;
        std::shared_ptr<SnapComputePipeline> xr10_bgra64_pack;
        std::shared_ptr<SnapComputePipeline> xr10_bgr32_unpack;
        std::shared_ptr<SnapComputePipeline> xr10_bgr32_pack;
        std::shared_ptr<SnapComputePipeline> xr10_bgr32_a8_unpack;
        std::shared_ptr<SnapComputePipeline> xr10_bgr32_a8_pack;
        std::shared_ptr<SnapComputePipeline> rotate90_u32;
        std::shared_ptr<SnapComputePipeline> rotate270_u32;
        std::shared_ptr<SnapComputePipeline> rotate180_u32;
        std::shared_ptr<SnapComputePipeline> nv12_to_rgba8_unpack;
        std::shared_ptr<SnapComputePipeline> p010_to_rgba8_unpack;
        std::shared_ptr<SnapComputePipeline> nv12_to_rgb2p_unpack;
        std::shared_ptr<SnapComputePipeline> p010_to_rgb2p_unpack;
        std::shared_ptr<SnapComputePipeline> rgb2p_to_nv12_pack;
        std::shared_ptr<SnapComputePipeline> rgba8_to_nv12_pack;
        std::shared_ptr<SnapComputePipeline> rgb2p_to_p010_pack;
        std::shared_ptr<SnapComputePipeline> rgba8_to_p010_pack;
        /// SnapIR of the three rotate kernels (90, 270, 180), or of the turned set in build order
        /// (XR10 modes 1..6, then 1 / 2 / 8 / 16-byte copies). Host only, so tests can execute them.
        std::vector<compiler::SnapFunction> rotate_ir_for_test;
        /// SnapIR of the 4 YCbCr 2-plane pack kernels (Rgb2pToNv12, Rgba8ToNv12, Rgb2pToP010, Rgba8ToP010).
        std::vector<compiler::SnapFunction> ycbcr_pack_ir_for_test;
    };
    std::shared_ptr<SnapRenderPipeline> get_or_create_mipmap_pipeline();
    std::shared_ptr<SnapRenderPipeline> get_or_create_depth_unresolve_pipeline();
    std::shared_ptr<SnapRenderPipeline> get_or_create_stencil_unresolve_pipeline();
    std::shared_ptr<SnapRenderPipeline> get_or_create_clear_pipeline();
    std::shared_ptr<SnapTilePipeline> get_or_create_gmem_tile_precopy_pipeline();
    std::shared_ptr<GpuBo> get_or_alloc_tile_wb_scratch_bo(uint64_t min_bytes);
    struct BufferBlitPipelines {
        std::shared_ptr<SnapComputePipeline> copy_pipe;
        std::shared_ptr<SnapComputePipeline> fill_pipe;
    };
    std::shared_ptr<UnalignedCopyPipelines> get_or_create_unaligned_copy_pipelines(bool turned = false);
    std::shared_ptr<BufferBlitPipelines> get_or_create_buffer_blit_pipelines();
    std::shared_ptr<SnapComputePipeline> get_or_create_vis_resolve_pipeline();
    std::shared_ptr<SnapTexture::SampleShadowState> get_or_create_sample_shadow(
        const std::shared_ptr<SnapTexture>& tex);
    std::shared_ptr<SnapTexture::SampleShadowState> get_or_create_rt_shadow(
        const std::shared_ptr<SnapTexture>& tex);

    std::atomic<uint64_t> stat_commits{0};
    std::atomic<uint64_t> stat_completed_commits{0};
    std::atomic<uint64_t> stat_commit_failures{0};
    std::atomic<uint64_t> stat_deferred_submits{0};
    std::atomic<uint64_t> stat_compositor_sync_submits{0};
    // v50 encodeWaitForEvent telemetry (EVW row): ring-order skips, waits that succeeded / timed
    // out on the CPU, and the time spent in successful waits.
    std::atomic<uint64_t> stat_evw_ring_skips{0};
    std::atomic<uint64_t> stat_evw_ok{0};
    std::atomic<uint64_t> stat_evw_timeouts{0};
    std::atomic<uint64_t> stat_evw_ok_us{0};
    std::atomic<uint64_t> stat_evw_ok_us_max{0};
    std::atomic<uint64_t> stat_evw_to_ms{0};
    [[nodiscard]] bool is_low_jetsam_daemon() const noexcept { return is_low_jetsam_daemon_; }
    [[nodiscard]] bool is_backboard_compositor() const noexcept { return is_backboard_compositor_; }
    void set_backboard_compositor_for_test(bool v) noexcept { is_backboard_compositor_ = v; }
    [[nodiscard]] static bool is_wallpaper_poster_name(const char* name) noexcept;
    [[nodiscard]] static uint64_t default_poster_interval_ns() noexcept;

    enum class XrayRole : uint8_t {
        None = 0, Compass = 1, Backboard = 2, WebKit = 3, VoiceMemos = 4, Photos = 5, Bili = 6,
        Producer = 7
    };
    [[nodiscard]] XrayRole xray_role() const noexcept { return xray_role_; }
    [[nodiscard]] bool is_maps_process() const noexcept { return is_maps_; }
    [[nodiscard]] bool is_producer_process() const noexcept { return is_producer_; }
    [[nodiscard]] bool maps_in_init_window() const noexcept;
    void note_maps_stutter(uint8_t ev, uint8_t flags, uint32_t dur_us,
                           uint32_t a, uint32_t b, uint32_t c, uint32_t d,
                           const char* tag) noexcept;
    void note_bb_stutter(uint8_t ev, uint8_t flags, uint32_t dur_us,
                         uint32_t a, uint32_t b, uint32_t c, uint32_t d,
                         const char* tag) noexcept;
    [[nodiscard]] uint32_t live_probe_mode() const noexcept {
        return live_probe_mode_.load(std::memory_order_relaxed);
    }
    uint32_t poll_live_probe_mode() noexcept;
    void set_live_probe_mode_for_test(uint32_t mode) noexcept {
        live_probe_mode_.store(mode & 7u, std::memory_order_relaxed);
    }
    // Round-2 pairwise bisection matrix over pillars {S(SYSMEM+NO_VSC+NO_SKIP+NO_SDS), B(FULL_BARRIER),
    // U(NO_UBWC_POOL), W(SYNC_CB)}:
    //   0: BASE     1: ALL_SAFE (S+B+U+W)   2: S+B   3: S+U   4: S+W   5: B+U   6: B+W   7: U+W
    [[nodiscard]] bool probe_full_barriers() const noexcept {
        const uint32_t m = live_probe_mode();
        return m == 1u || m == 2u || m == 5u || m == 6u;
    }
    [[nodiscard]] bool probe_no_bo_pool() const noexcept {
        const uint32_t m = live_probe_mode();
        return m == 1u || m == 3u || m == 5u || m == 7u;
    }
    [[nodiscard]] bool probe_sync_cb() const noexcept {
        const uint32_t m = live_probe_mode();
        return m == 1u || m == 4u || m == 6u || m == 7u;
    }
    [[nodiscard]] bool probe_no_bin_skip_or_bottom() const noexcept {
        const uint32_t m = live_probe_mode();
        return m == 1u || m == 2u || m == 3u || m == 4u;
    }
    void xray_log(const char* fmt, ...) noexcept;
    [[nodiscard]] uint32_t alloc_xray_tex_id() noexcept {
        return xray_tex_seq_.fetch_add(1u, std::memory_order_relaxed) + 1u;
    }
    void xray_log_bb_buffer_texture(const std::shared_ptr<SnapTexture>& t,
                                    uint32_t iosurface_id,
                                    uint32_t iosurface_4cc) noexcept;
    struct RowProfile {
        bool valid = false;
        char mask[11] = "----------";
        uint16_t first_nz_y = 999u;
        uint32_t p16 = 0u;
        uint32_t p256 = 0u;
    };
    RowProfile xray_profile_texture_rows(const SnapTexture* t,
                                         bool allow_inval,
                                         bool async_ctx,
                                         uint32_t cy0_override = 0u) noexcept;
    void xray_log_bb_tex_create(const std::shared_ptr<SnapTexture>& t,
                                bool is_iosurf_path) noexcept;
    bool xray_should_log_bbf(uint64_t bo_h, uint32_t base_off, uint32_t seed) noexcept;
    bool xray_should_log_prd(uint64_t id_or_bo) noexcept;
    void xray_note_bb_pre_fnz(uint64_t bo_h, uint32_t base_off, uint32_t seed,
                              uint16_t pre_fnz) noexcept;
    [[nodiscard]] int32_t xray_lookup_bb_pre_fnz(uint64_t bo_h, uint32_t base_off,
                                                 uint32_t seed) noexcept;
    void xray_note_prd_hole() noexcept;
    bool xray_should_log_bb_surface(uint32_t surf_id, uint32_t seed) noexcept;
    bool xray_should_log_bb_use(uint32_t surf_id, uint32_t seed) noexcept;
    void xray_inspect_texture_memory(const char* tag, const std::shared_ptr<SnapTexture>& t) noexcept;
    struct XrayBlackScan {
        bool valid = false;
        bool is_ubwc = false;
        uint32_t sharp_rows = 0;
        uint32_t nonblack_rows = 0;
        uint32_t max_run = 0;
        uint32_t x0 = 0;
        uint32_t x1 = 0;
        uint32_t y0 = 0;
        uint32_t y1 = 0;
        uint32_t a0_pct = 0;
        uint16_t crc_t = 0;
        uint16_t crc_m = 0;
        uint16_t crc_b = 0;
    };
    XrayBlackScan xray_scan_texture(const std::shared_ptr<SnapTexture>& t) noexcept;
    uint32_t poll_diag_capture_seq() noexcept;
    std::atomic<uint32_t> xray_tex_seq_{0};
    std::atomic<uint32_t> xray_ctex_cnt_{0};
    std::atomic<uint32_t> xray_crep_cnt_{0};
    std::atomic<uint32_t> xray_brep_cnt_{0};
    std::atomic<uint32_t> xray_cblt_cnt_{0};
    std::atomic<uint32_t> xray_crp_cnt_{0};
    std::atomic<uint32_t> xray_cmem_cnt_{0};
    std::atomic<uint32_t> xray_wk_cb_cnt_{0};
    std::atomic<uint32_t> xray_wk_is_cnt_{0};
    std::atomic<uint32_t> xray_err_cnt_{0};
    std::atomic<uint32_t> xray_bb_fail_cnt_{0};
    std::atomic<uint32_t> xray_bbd_cnt_{0};
    std::atomic<uint32_t> xray_bbo_cnt_{0};
    std::atomic<uint32_t> xray_prd_hole_cnt_{0};
    std::atomic<uint64_t> bb_last_frame_end_ns_{0ull};
    std::atomic<uint64_t> xray_lg_last_ns_{0ull};
    std::atomic<uint32_t> diag_cap_seq_seen_{0u};
    std::atomic<uint64_t> diag_cap_last_poll_ns_{0ull};
    std::atomic<uint64_t> xray_hit_last_ns_{0ull};
    std::atomic<uint32_t> xray_hit_cnt_{0u};
    std::atomic<uint32_t> xray_wk_trace_cnt_{0u};
    std::atomic<uint64_t> stat_gpu_completed{0};
    std::atomic<uint64_t> stat_passes{0};
    std::atomic<uint64_t> stat_gmem_passes{0};
    std::atomic<uint64_t> stat_vsc_passes{0};
    std::atomic<uint64_t> stat_draws{0};
    std::atomic<uint64_t> stat_dispatches{0};
    std::atomic<uint64_t> stat_blits{0};
    std::atomic<uint64_t> stat_pipelines{0};
    std::atomic<uint64_t> stat_surface_textures{0};
    std::atomic<uint64_t> stat_problems{0};
    std::atomic<uint64_t> stat_bo_pool_hits{0};
    std::atomic<uint64_t> stat_bo_pool_misses{0};
    // v50 BO telemetry (folded into the EVW row): >= 8 MiB hits / misses, kernel bo_alloc
    // failures, and OOM requests served by a larger pooled BO instead of a pool drain.
    std::atomic<uint64_t> stat_bo_big_hits{0};
    std::atomic<uint64_t> stat_bo_big_misses{0};
    std::atomic<uint64_t> stat_bo_kmd_alloc_fail{0};
    std::atomic<uint64_t> stat_bo_oom_reuse{0};
    // v50 instruction-cache pressure probe (EVW row `fs=`): binds / draws of fragment shaders with
    // instrlen > kBigFsInstrlen (128-byte blocks; > 2032 instructions) vs all draws, plus the
    // largest such shader of the window. Tests the "CA draws with the ~19k-instruction generic
    // fixed_frag until the specialized pipeline is compiled" hypothesis on device.
    static constexpr uint32_t kBigFsInstrlen = 127u;
    std::atomic<uint64_t> stat_bigfs_binds{0};
    std::atomic<uint64_t> stat_bigfs_draws{0};
    std::atomic<uint64_t> stat_all_draws{0};
    std::atomic<uint32_t> stat_bigfs_max_il{0};
    char bigfs_name_[16]{}; // guarded by perf_mu_
    void note_big_fs_bind(uint32_t instrlen, const char* name) noexcept;
    /// Owned BO CPU views (total / not proven Normal: multi-range, Device on pool pages), client BOs moved
    /// to anon_mmap because their owned view was not Normal, and client pointers without a Normal view.
    std::atomic<uint64_t> stat_cpu_views{0};
    std::atomic<uint64_t> stat_cpu_views_not_normal{0};
    std::atomic<uint64_t> last_not_normal_ns_{0};
    std::atomic<uint64_t> stat_cpu_views_exposed_anon{0};
    std::atomic<uint64_t> stat_cpu_views_unsafe{0};
    /// Deferred CPU views: BOs allocated without one, views created (or the BO moved onto
    /// anonymous memory) on first CPU access, of those the ones whose KMD view was not Normal
    /// memory, and CPU accesses that could get no mapping at all.
    std::atomic<uint64_t> stat_cpu_views_deferred{0};
    std::atomic<uint64_t> stat_cpu_views_materialized{0};
    std::atomic<uint64_t> stat_cpu_views_lazy_not_normal{0};
    std::atomic<uint64_t> stat_cpu_views_lazy_failed{0};
    /// Address space held by KMD-owned BO views right now, and KMD unmap calls that failed (the
    /// view's address range is then never returned).
    std::atomic<uint64_t> stat_cpu_view_live_bytes{0};
    std::atomic<uint64_t> stat_cpu_view_live_count{0};
    std::atomic<uint64_t> stat_cpu_view_unmap_failed{0};
    void report_cpu_views(bool force) noexcept;
    /// Process address space held by this device's BOs. Every BO, Private ones included, has a CPU
    /// mapping (an IOKit view or an anonymous mapping imported into the KMD), so live BO bytes are
    /// process VA as well as GPU memory. `stat_anon_unmap_skipped_*` counts anonymous mappings kept
    /// mapped because the KMD refused bo_free (the kernel may still reference the pages): that
    /// address space is never returned.
    std::atomic<uint64_t> stat_anon_live_bytes{0};
    std::atomic<uint64_t> stat_anon_live_count{0};
    std::atomic<uint64_t> stat_anon_unmap_skipped_bytes{0};
    std::atomic<uint64_t> stat_anon_unmap_skipped_count{0};
    std::atomic<uint64_t> stat_bo_live_count{0};
    /// Emits `SM-VM` on Row 42 each time live BO bytes pass a new 256 MiB high-water mark.
    void report_vm_usage() noexcept;
    std::atomic<uint64_t> vm_usage_reported_step_{0u};
    std::atomic<uint32_t> os_err_log_count_{0u}; ///< distinct errors already sent to the unified log
    std::atomic<uint64_t> last_frame_log_ns_{0u}; ///< rate limit for H27-SM-FRAME (at most 3 frames/s)
    std::atomic<uint64_t> stat_shader_cache_hits{0};
    std::atomic<uint64_t> stat_el0_dcache_maint_calls{0};
    std::atomic<uint64_t> stat_stage_dcache_cleans{0};
    std::atomic<uint64_t> stat_sf_pre_ccu_flushes{0};
    std::atomic<uint64_t> stat_uav_view_clear_skipped{0};
    std::atomic<uint32_t> max_submitted_pipe_id_{0};
    std::atomic<bool> seen_real_tex_commit_{false};
    std::atomic<bool> seen_compute_commit_{false};
    std::atomic<uint32_t> diag_pause_count_{0};

private:
    bool init();
    void destroy_bo_locked(GpuBo* bo) noexcept;
    void destroy_bo_unlocked(GpuBo* bo) noexcept;
    void drain_bo_pool_locked() noexcept;
    void pop_bo_pool_locked(std::vector<GpuBo*>& out) noexcept;
    void recycle_or_destroy_bo(GpuBo* bo) noexcept;
    std::shared_ptr<GpuBo> alloc_gpu_bo_impl(uint64_t size, uint64_t align, bool zero_if_recycled,
                                             AnonMapMode anon_mode, bool cpu_exposed,
                                             bool cpu_deferrable);

    std::unique_ptr<kmd::KmdTransport> kmd_;
    uint32_t service_port_ = 0;
    kmd::AbiParams params_{};
    kmd::AbiDeviceInfo info_{};
    bool valid_ = false;
    bool cached_enable_sds_ = false;
    bool cached_enable_ubwc_ = true;
    bool cached_ubwc_unrestricted_ = false;
    bool cached_concurrent_resolve_ = true;
    bool cached_concurrent_binning_ = true;
    bool cached_enable_lrz_ = true;
    bool cached_fb_coh_skip_ = true;
    bool cached_subpass_fence_ = true;
    int8_t cached_vsc_mode_ = 0; // 0=auto, 1=force_on, 2=force_off
    bool cached_force_sysmem_ = false;
    int8_t cached_gmem_mode_ = 0; // 0=auto, 1=off/required, 2=always
    bool cached_pass_ckpt_ = false;

    std::mutex mu_;
    std::unique_ptr<kmd::GpuVaAllocator> va_alloc_;
    struct CachedCompiledShader {
        compiler::CompiledShader isa;
        std::shared_ptr<GpuBo> bo;
        uint64_t gpu_va = 0;
        std::shared_ptr<GpuBo> const_bo;
        uint64_t const_gpu_va = 0ull;
        compiler::AirModuleReflection refl;
    };
    std::mutex ro_slab_mu_;
    std::shared_ptr<GpuBo> ro_slab_bo_;
    size_t ro_slab_cursor_ = 0u;
    // GPU-fence-safe small-buffer slab sub-allocator (<= 16 KiB Shared & Private MTLBuffers):
    // eliminates 21-25 ms KMD bo_alloc/bo_map/bo_cpu_map stalls on 576B..16KiB buffers!
    static constexpr size_t kSmallBufClasses = 7u; // 256, 512, 1024, 2048, 4096, 8192, 16384 B
    struct SmallBufSlab {
        std::shared_ptr<GpuBo> bo;
        uint32_t slot_bytes = 0u;
        uint32_t slot_count = 0u;
        uint32_t bump_cursor = 0u;
        std::vector<uint32_t> free_slots;
        std::vector<std::pair<uint32_t, uint64_t>> quarantined; // (slot_idx, commit_seq_at_free)
    };
    std::mutex small_buf_mu_;
    std::vector<std::shared_ptr<SmallBufSlab>> small_buf_slabs_[2][kSmallBufClasses]; // [0=Shared,1=Private]
    bool alloc_small_buf_slot(uint64_t alloc_len, bool is_private,
                              std::shared_ptr<GpuBo>* out_bo, uint64_t* out_offset,
                              std::shared_ptr<SmallBufSlab>* out_slab, uint32_t* out_slot_idx);
    void release_small_buf_slot(const std::shared_ptr<SmallBufSlab>& slab, uint32_t slot_idx) noexcept;
    std::unordered_map<std::string, std::shared_ptr<CachedCompiledShader>> compiled_shader_cache_;
    std::unordered_map<std::string, std::shared_ptr<SnapRenderPipeline>> rpipe_cache_;
    std::unordered_map<std::string, std::shared_ptr<SnapComputePipeline>> cpipe_cache_;
    std::unordered_map<std::string, std::shared_ptr<SnapTilePipeline>> tpipe_cache_;
    std::shared_ptr<SnapRenderPipeline> mipmap_rpipe_;
    std::shared_ptr<SnapRenderPipeline> depth_unres_rpipe_;
    std::shared_ptr<SnapRenderPipeline> stencil_unres_rpipe_;
    std::shared_ptr<SnapTilePipeline> tile_precopy_pipe_;
    std::shared_ptr<SnapRenderPipeline> clear_rpipe_;
    std::shared_ptr<UnalignedCopyPipelines> unaligned_copy_pipes_;
    /// XR10-converting and non-32-bit copies for rotated surfaces, compiled on first use.
    std::shared_ptr<UnalignedCopyPipelines> turned_copy_pipes_;
    std::shared_ptr<BufferBlitPipelines> buffer_blit_pipes_;
    std::shared_ptr<SnapComputePipeline> vis_resolve_pipe_;
    std::shared_ptr<apple8::GpuBvh8Builder> gpu_bvh8_builder_;
    std::mutex sample_shadow_mu_;
    uint64_t pool_max_bo_bytes_ = 32ull * 1024ull * 1024ull;
    uint64_t pool_max_total_bytes_ = 96ull * 1024ull * 1024ull;
    size_t pool_max_entries_ = 128u;
    uint64_t pool_idle_keep_floor_ = 64ull * 1024ull * 1024ull;
    /// v50: full-screen-class residency. The most recently pooled BOs of >= pool_sticky_min_bytes_,
    /// up to pool_sticky_budget_bytes_ in total, are evicted last (after every smaller/older BO)
    /// and never by the 60 s idle TTL, so 12-26 MB render targets stop round-tripping through the
    /// kernel allocator (45-370 ms per miss on device).
    uint64_t pool_sticky_min_bytes_ = 8ull * 1024ull * 1024ull;
    uint64_t pool_sticky_budget_bytes_ = 0u;
    uint64_t import_lru_max_bytes_ = 160ull * 1024ull * 1024ull;
    size_t import_lru_max_entries_ = 128u;
    bool is_low_jetsam_daemon_ = false;
    bool is_backboard_compositor_ = false;
    std::string shader_disk_cache_dir_;
    bool shader_disk_cache_enabled_ = false;
    std::atomic<uint32_t> disk_cache_entry_count_{0u};
    struct PendingDiskCacheWrite {
        std::string hex_key;
        std::vector<uint8_t> blob;
    };
    std::mutex disk_cache_mu_;
    std::condition_variable disk_cache_cv_;
    std::deque<PendingDiskCacheWrite> disk_cache_queue_;
    std::thread disk_cache_thread_;
    bool disk_cache_stopping_ = false;
    bool disk_cache_writing_ = false;
    std::atomic<uint64_t> last_slow_marker_ns_{0u};
    std::atomic<uint64_t> last_cpu_view_row_ns_{0u};
    bool lazy_cpu_view_enabled_ = false;
    std::atomic<uint64_t> stage_bytes_hint_{0u};
    uint32_t framefix_mask_ = 0u;
    bool cs_noop_fallback_ = true; ///< unbuildable kernels become no-ops; SNAPMETAL_CS_NOOP_FALLBACK=0 refuses them
    bool private_memory_enabled_ = true; ///< kernels registers cannot hold get private memory; SNAPMETAL_PRIVATE_MEMORY=0 turns it off
    uint32_t pvt_mem_mode_ = 0u; ///< SNAPMETAL_PVT_MEM (default 0 = off)
    bool pvt_mem_selftest_enabled_ = false; ///< SNAPMETAL_PVT_MEM_SELFTEST=1
    std::atomic<bool> pvt_mem_selftest_ran_{false};
    bool hw_rt_selftest_enabled_ = false; ///< SNAPMETAL_RT_SELFTEST=1 (default 0)
    std::atomic<bool> hw_rt_selftest_ran_{false};
    std::unordered_map<std::string, std::string> cs_failed_cache_; ///< kernel key -> error text (guarded by mu_)
    std::mutex cpu_view_mu_; ///< serializes creation of deferred CPU views
    bool try_load_shader_disk_cache(const std::string& hex_key,
                                    compiler::CompiledShader* out_isa,
                                    compiler::AirModuleReflection* out_refl) noexcept;
    void store_shader_disk_cache(const std::string& hex_key,
                                 const compiler::CompiledShader& isa,
                                 const compiler::AirModuleReflection* refl) noexcept;
    void stop_shader_disk_cache_writer() noexcept;
    void enqueue_async_bo_release(std::vector<std::shared_ptr<GpuBo>>&& bos) noexcept;
    void stop_bo_reaper() noexcept;
    void init_process_memory_limits() noexcept;
    void init_shader_disk_cache() noexcept;
    struct PendingBoReap {
        uint64_t required_fence = 0u;
        std::shared_ptr<GpuBo> bo;
    };
    std::mutex bo_reaper_mu_;
    std::condition_variable bo_reaper_cv_;
    std::deque<PendingBoReap> bo_reaper_queue_;
    std::thread bo_reaper_thread_;
    bool bo_reaper_stopping_ = false;
    std::atomic<uint64_t> next_fence_id_{1u};
    std::atomic<uint64_t> last_submitted_fence_{0u};
    std::atomic<uint64_t> last_completed_fence_{0u};
public:
    void note_fence_submitted(uint64_t fence) noexcept {
        if (fence == 0u) return;
        uint64_t cur = last_submitted_fence_.load(std::memory_order_relaxed);
        while (fence > cur &&
               !last_submitted_fence_.compare_exchange_weak(cur, fence, std::memory_order_acq_rel,
                                                            std::memory_order_relaxed)) {}
    }
    void note_fence_completed(uint64_t fence) noexcept {
        if (fence == 0u) return;
        uint64_t cur = last_completed_fence_.load(std::memory_order_relaxed);
        bool advanced = false;
        while (fence > cur) {
            if (last_completed_fence_.compare_exchange_weak(cur, fence, std::memory_order_acq_rel,
                                                            std::memory_order_relaxed)) {
                advanced = true;
                break;
            }
        }
        if (advanced) bo_reaper_cv_.notify_one();
    }
    enum class PoolRole : uint8_t { LowJetsam = 0, Backboard = 1, SpringBoard = 2, RegularApp = 3 };
    enum class DynamicPoolTier : uint8_t { Relaxed = 0, Normal = 1, Tight = 2, Critical = 3 };
    struct DynamicPoolPolicy {
        DynamicPoolTier tier = DynamicPoolTier::Normal;
        uint64_t max_total_bytes = 0u;
        uint64_t sticky_budget_bytes = 0u;
        uint64_t idle_keep_floor = 0u;
        uint64_t idle_tail_age_ns = 15000000000ull;
        uint32_t max_stale_evict = 2u;
    };
    [[nodiscard]] static DynamicPoolPolicy compute_dynamic_pool_policy(
        PoolRole role,
        bool large_va,
        uint32_t free_mib,
        uint32_t total_mib,
        uint32_t os_pressure,
        bool local_pressure,
        bool kmd_pressure,
        DynamicPoolTier prev_tier) noexcept;
    void refresh_dynamic_pool_policy_for_test(uint64_t now_ns) noexcept {
        refresh_dynamic_pool_policy(now_ns, /*force=*/true);
    }
    [[nodiscard]] DynamicPoolTier current_pool_tier_for_test() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return dynamic_pool_tier_;
    }
    [[nodiscard]] uint64_t pool_bytes_for_test() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return free_bo_pool_bytes_;
    }
private:
    PoolRole pool_role_ = PoolRole::RegularApp;
    bool pool_large_va_ = true;
    bool pool_policy_pinned_for_test_ = false;
    DynamicPoolTier dynamic_pool_tier_ = DynamicPoolTier::Normal;
    uint64_t pool_idle_tail_age_ns_ = 15000000000ull;
    uint32_t pool_max_stale_evict_ = 2u;
    std::atomic<uint64_t> last_pool_policy_refresh_ns_{0u};
    std::atomic<uint64_t> local_pool_pressure_until_ns_{0u};
    std::atomic<uint64_t> critical_pool_pressure_until_ns_{0u};
    std::atomic<uint64_t> last_pool_activity_ns_{0u};
    std::atomic<bool> pool_has_entries_{false};
    void refresh_dynamic_pool_policy(uint64_t now_ns, bool force = false) noexcept;
    void note_local_pool_pressure(uint64_t now_ns, bool critical) noexcept;
    void reap_pressured_or_stale_pool_bos(uint64_t now_ns) noexcept;
    void ensure_bo_reaper_started_locked() noexcept;
    std::shared_ptr<GpuBo> rog_lock_bo_;
    struct VscBufferSlot {
        std::shared_ptr<GpuBo> draw_bo;
        std::shared_ptr<GpuBo> prim_bo;
        std::shared_ptr<GpuBo> size_bo;
        std::shared_ptr<GpuBo> vis_scratch_bo;
    };
    VscBufferSlot vsc_slots_[kVscSlotCount]{};
    std::atomic<uint32_t> vsc_slot_cursor_{0u};
    std::shared_ptr<GpuBo> vsc_draw_bo_;
    std::shared_ptr<GpuBo> vsc_prim_bo_;
    std::shared_ptr<GpuBo> vsc_size_bo_;
    std::shared_ptr<GpuBo> vsc_vis_scratch_bo_;
    std::shared_ptr<GpuBo> tile_wb_scratch_bo_;
    std::shared_ptr<GpuBo> bindless_heap_bo_;
    apple8::BindlessDescriptorHeap bindless_heap_{apple8::kDefaultBindlessSlots};
    mutable std::mutex bindless_obj_mu_;
    std::unordered_map<uint32_t, std::weak_ptr<SnapTexture>> bindless_textures_;
    std::unordered_map<uint32_t, std::weak_ptr<SnapSampler>> bindless_samplers_;
    std::unordered_map<uint32_t, std::weak_ptr<SnapAccelerationStructure>> bindless_accels_;
    std::unordered_map<uint32_t, std::weak_ptr<SnapVisibleFunctionTable>> bindless_vfts_;
    std::unordered_map<uint32_t, std::weak_ptr<SnapIntersectionFunctionTable>> bindless_ifts_;
    void register_bindless_texture(uint32_t slot, const std::shared_ptr<SnapTexture>& tex) noexcept;
    void register_bindless_sampler(uint32_t slot, const std::shared_ptr<SnapSampler>& samp) noexcept;
    void register_bindless_accel(uint32_t slot,
                                 const std::shared_ptr<SnapAccelerationStructure>& as) noexcept;
    void register_bindless_vft(uint32_t slot,
                               const std::shared_ptr<SnapVisibleFunctionTable>& vft) noexcept;
    void register_bindless_ift(uint32_t slot,
                               const std::shared_ptr<SnapIntersectionFunctionTable>& ift) noexcept;
    std::shared_ptr<std::atomic<bool>> alive_token_{std::make_shared<std::atomic<bool>>(true)};
    std::atomic<uint64_t> allocated_bytes_{0u};
    mutable std::mutex pipe_registry_mu_;
    std::unordered_map<uint64_t, std::weak_ptr<SnapRenderPipeline>> rpipe_by_id_;
    std::unordered_map<uint64_t, std::weak_ptr<SnapComputePipeline>> cpipe_by_id_;
    std::unordered_map<uint64_t, std::weak_ptr<SnapMeshPipeline>> mpipe_by_id_;
    mutable std::mutex bo_va_mu_;
    std::map<uint64_t, std::weak_ptr<GpuBo>> active_bos_by_va_;
    std::map<uintptr_t, std::weak_ptr<GpuBo>> active_bos_by_cpu_;
    void register_active_bo(const std::shared_ptr<GpuBo>& bo) noexcept;
    void unregister_active_bo(uint64_t gpu_va, const void* cpu_ptr) noexcept;
    void force_unregister_active_bo(uint64_t gpu_va, const GpuBo* target) noexcept;
    std::shared_ptr<GpuBo> mesh_passthrough_vs_bo_;
    compiler::CompiledShader mesh_passthrough_vs_isa_;
    bool mesh_passthrough_vs_ready_ = false;
    bool ensure_mesh_passthrough_vs() noexcept;
    std::shared_ptr<GpuBo> gpu_ts_query_bo_;
    std::shared_ptr<SnapCommandQueue> internal_ts_queue_;
    std::atomic<bool> ts_calibrated_{false};
    std::atomic<int64_t> ts_gpu_offset_ns_{0};
    std::mutex ts_calib_mu_;
    std::atomic<uint32_t> local_ext_event_consec_timeouts_{0u};
    std::atomic<uint32_t> local_ext_event_skip_counter_{0u};
    std::atomic<uint32_t> imported_ext_event_consec_timeouts_{0u};
    std::atomic<uint32_t> imported_ext_event_skip_counter_{0u};
    std::mutex ib_scratch_mu_;
    std::vector<std::vector<uint32_t>> ib_scratch_pool_;
    std::vector<std::vector<uint32_t>> pass_ib_scratch_pool_;
    std::deque<GpuBo*> free_bo_pool_;
public:
    /// v50: index of the pool entry to evict next: the oldest entry that is not protected by the
    /// sticky full-screen budget (see pool_sticky_*), or the oldest entry if all are protected.
    /// `protected_out` (optional) receives whether the returned victim was protected. Pure.
    [[nodiscard]] static size_t pick_pool_victim(const std::deque<GpuBo*>& pool,
                                                 uint64_t sticky_min_bytes,
                                                 uint64_t sticky_budget_bytes,
                                                 bool* protected_out = nullptr) noexcept;
    void set_pool_policy_for_test(uint64_t max_bo, uint64_t max_total, size_t max_entries,
                                  uint64_t idle_floor, uint64_t sticky_min,
                                  uint64_t sticky_budget) noexcept {
        pool_policy_pinned_for_test_ = true;
        pool_max_bo_bytes_ = max_bo;
        pool_max_total_bytes_ = max_total;
        pool_max_entries_ = max_entries;
        pool_idle_keep_floor_ = idle_floor;
        pool_sticky_min_bytes_ = sticky_min;
        pool_sticky_budget_bytes_ = sticky_budget;
    }
    [[nodiscard]] size_t pool_entry_count_for_test() noexcept {
        std::lock_guard<std::mutex> lock(mu_);
        return free_bo_pool_.size();
    }
    struct QuarantinedBatch {
        uint64_t fence_id = 0;
        std::vector<std::shared_ptr<GpuBo>> bos;
        std::vector<std::shared_ptr<GpuBo>> write_bos;
        std::vector<std::shared_ptr<GpuBo>> pin_only_bos;
    };
    void quarantine_in_flight_bos(uint64_t fence_id,
                                  std::vector<std::shared_ptr<GpuBo>> bos,
                                  std::vector<std::shared_ptr<GpuBo>> write_bos,
                                  std::vector<std::shared_ptr<GpuBo>> pin_only_bos = {}) noexcept;
    void reap_quarantined_batches(uint64_t completed_fence, bool force_all = false) noexcept;
    [[nodiscard]] size_t quarantined_batch_count_for_test() noexcept {
        std::lock_guard<std::mutex> lock(quarantine_mu_);
        return quarantined_batches_.size();
    }
private:
    std::mutex quarantine_mu_;
    std::deque<QuarantinedBatch> quarantined_batches_;
    uint64_t free_bo_pool_bytes_ = 0;
    struct ImportCacheKey {
        uint64_t addr = 0;
        uint64_t bytes = 0;
        uint32_t iosurface_id = 0;
        bool operator==(const ImportCacheKey& o) const noexcept {
            return addr == o.addr && bytes == o.bytes && iosurface_id == o.iosurface_id;
        }
    };
    struct ImportCacheKeyHash {
        size_t operator()(const ImportCacheKey& k) const noexcept {
            uint64_t h = k.addr ^ (k.bytes * 0x9e3779b97f4a7c15ull) ^
                         (static_cast<uint64_t>(k.iosurface_id) << 32u);
            h ^= (h >> 33u);
            h *= 0xff51afd7ed558ccdull;
            h ^= (h >> 33u);
            return static_cast<size_t>(h);
        }
    };
    std::unordered_map<ImportCacheKey, std::weak_ptr<GpuBo>, ImportCacheKeyHash> import_bo_cache_;
    struct ImportLruNode {
        ImportCacheKey key;
        std::shared_ptr<GpuBo> bo;
    };
    std::list<ImportLruNode> import_lru_list_;
    std::unordered_map<ImportCacheKey, std::list<ImportLruNode>::iterator, ImportCacheKeyHash> import_lru_map_;
    uint64_t import_lru_bytes_ = 0;
    void evict_import_lru_locked(uint64_t max_bytes,
                                 size_t max_entries,
                                 std::vector<std::shared_ptr<GpuBo>>& out_evicted) noexcept;
    std::vector<std::weak_ptr<SnapCommandQueue>> queues_;
    std::mutex bo_idle_mu_;
    std::condition_variable bo_idle_cv_;
    std::atomic<bool> cpu_map_blocked_{false};
    std::atomic<bool> owned_coherent_ro_rejected_{false};
    std::atomic<uint32_t> ckpt_slot_seq_{0};
    std::atomic<uint32_t> pass_ts_slot_seq_{0};
    bool shutting_down_ = false;
    std::shared_ptr<GpuBo> safe_zero_bo_;
    std::shared_ptr<GpuBo> safe_sink_bo_;
    std::shared_ptr<GpuBo> safe_tex_desc_bo_;
    std::shared_ptr<GpuBo> safe_samp_desc_bo_;
    std::shared_ptr<GpuBo> diag_ckpt_bo_;
    std::shared_ptr<GpuBo> pass_ts_bo_;

    mutable std::mutex diag_mu_;
    mutable std::mutex diag_emit_mu_;
    std::string last_error_;
    std::string gop_status_row_{"state=INIT"};
    std::string pixel_probe_row_{"NONE"};
    std::string last_pipe_row_{"NONE"};
    std::string last_bind_row_{"NONE"};
    std::string last_draw_row_{"NONE"};
    std::string first_draw_row_{};
    std::array<std::string, 16> commit_rows_{};
    size_t commit_row_cursor_ = 0;
    std::array<std::string, 8> pipe_trace_rows_{};
    std::array<uint32_t, 8> pipe_trace_ids_{};
    size_t pipe_trace_cursor_ = 0;
    std::array<std::string, 8> isa_dump_rows_{};
    std::atomic<bool> dumped_fs_ldg_isa_{false};
    std::array<std::string, 4> ckpt_rows_{};
    std::array<uint32_t, 32> error_counts_{};
    std::vector<ErrorRecord> error_ring_;
    size_t error_ring_next_ = 0;
    std::chrono::steady_clock::time_point last_diag_flush_{};
    uint64_t diag_hb_seq_ = 0;
    struct BlurWindowSlot {
        uint32_t pipe_id = 0;
        uint32_t hits = 0;
        uint16_t fmt = 0;
        uint16_t w = 0;
        uint16_t h = 0;
        char path_ch = 'G';
        bool fb_fetch = false;
        char name[24]{};
    };
    struct IdleShaderSlot {
        uint32_t hits = 0;
        uint32_t draws = 0;
        char name[24]{};
    };
    struct PerfWindow {
        uint64_t window_start_ns = 0;
        uint64_t cbs = 0;
        uint64_t sum_gpu_us = 0;
        uint64_t max_gpu_us = 0;
        uint64_t sum_enc_us = 0;
        uint64_t max_enc_us = 0;
        uint64_t sum_dcache_us = 0;
        uint64_t over_8ms = 0;
        uint64_t passes = 0;
        uint64_t gmem_p = 0;
        uint64_t vsc_p = 0;
        uint64_t tile_p = 0;
        uint64_t fb_p = 0;
        uint64_t draws = 0;
        uint64_t dispatches = 0;
        uint64_t xr10_ops = 0;
        uint64_t xr10_skip = 0;
        uint64_t peak_score_us = 0;
        uint64_t last_peak_emit_ns = 0;
        uint32_t blur_slot_count = 0;
        BlurWindowSlot blur_slots[6]{};
        uint32_t idle_slot_count = 0;
        IdleShaderSlot idle_slots[4]{};
    };
    std::mutex perf_mu_;
    PerfWindow perf_win_{};
    bool idle120_reported_ = false;
    uint64_t last_slow44_ns_ = 0;
    uint64_t last_slow44_ms_ = 0;
    XrayRole xray_role_ = XrayRole::None;
    bool is_maps_ = false;
    bool is_producer_ = false;
    uint64_t init_ns_ = 0ull;
    int32_t dcache_fail_errno_ = 0;
    std::string dcache_fail_path_;
    std::mutex xray_mu_;
    uint32_t xray_row_cursor_ = 0;
    uint32_t xray_line_seq_ = 0;
    uint32_t xray_bb_is_total_ = 0;
    uint32_t xray_bb_use_total_ = 0;
    uint32_t xray_bbi_total_ = 0;
    uint32_t xray_bbf_total_ = 0;
    uint32_t xray_prd_total_ = 0;
    std::array<uint64_t, 64> xray_bb_is_seen_{};
    size_t xray_bb_is_pos_ = 0;
    std::array<uint64_t, 64> xray_bb_use_seen_{};
    size_t xray_bb_use_pos_ = 0;
    std::array<uint64_t, 64> xray_bbi_seen_{};
    size_t xray_bbi_pos_ = 0;
    std::array<uint64_t, 64> xray_bbf_seen_{};
    size_t xray_bbf_pos_ = 0;
    std::array<uint64_t, 32> xray_prd_seen_{};
    size_t xray_prd_pos_ = 0;
    struct BbPreFnzEntry {
        uint64_t key = 0ull;
        uint16_t fnz = 999u;
        bool valid = false;
    };
    std::array<BbPreFnzEntry, 64> xray_bb_prefnz_{};
    size_t xray_bb_prefnz_pos_ = 0;
    std::atomic<uint32_t> live_probe_mode_{0u};
    std::atomic<uint64_t> live_probe_last_poll_ns_{0ull};
    ForensicProbe probe_;
};

} // namespace snapmetal::runtime
