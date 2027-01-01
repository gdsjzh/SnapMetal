#include "snapmetal/kmd_houji.hpp"
#include "snapmetal/a750_hw.hpp"
#include "snapmetal/a750_regs.hpp"
#include "snapmetal/ir3_isa.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>

#ifdef SNAPMETAL_WITH_IOKIT
#include <dlfcn.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <unistd.h>
#endif

namespace snapmetal::kmd {

namespace {

constexpr bool is_power_of_two(uint64_t x) noexcept {
    return x != 0 && (x & (x - 1u)) == 0;
}

constexpr uint64_t align_up_u64(uint64_t val, uint64_t align) noexcept {
    return (val + align - 1u) & ~(align - 1u);
}

} // namespace

GpuVaAllocator::GpuVaAllocator(uint64_t base, uint64_t size) noexcept
    : base_(base), total_size_(size) {
    if (size > 0) {
        free_list_.push_back(Range{base, size});
    }
}

uint64_t GpuVaAllocator::alloc(uint64_t size, uint64_t align) noexcept {
    if (size == 0 || !is_power_of_two(align) || align < 4096u) {
        return 0;
    }
    const uint64_t aligned_size = align_up_u64(size, 4096u);

    for (size_t i = 0; i < free_list_.size(); ++i) {
        const Range r = free_list_[i];
        const uint64_t cand = align_up_u64(r.start, align);
        if (cand < r.start || cand - r.start > r.size) {
            continue;
        }
        const uint64_t prefix = cand - r.start;
        if (r.size - prefix < aligned_size) {
            continue;
        }
        const uint64_t suffix = (r.size - prefix) - aligned_size;
        const uint64_t suffix_start = cand + aligned_size;

        free_list_.erase(free_list_.begin() + static_cast<ptrdiff_t>(i));
        if (suffix > 0) {
            free_list_.insert(free_list_.begin() + static_cast<ptrdiff_t>(i),
                              Range{suffix_start, suffix});
        }
        if (prefix > 0) {
            free_list_.insert(free_list_.begin() + static_cast<ptrdiff_t>(i),
                              Range{r.start, prefix});
        }
        return cand;
    }
    return 0;
}

bool GpuVaAllocator::free(uint64_t iova, uint64_t size) noexcept {
    if (iova < base_ || size == 0 || (iova & 4095u) != 0) {
        return false;
    }
    const uint64_t aligned_size = align_up_u64(size, 4096u);
    if (iova - base_ > total_size_ || aligned_size > total_size_ - (iova - base_)) {
        return false;
    }

    auto it = std::lower_bound(
        free_list_.begin(), free_list_.end(), iova,
        [](const Range& r, uint64_t addr) { return r.start < addr; });

    if (it != free_list_.end() && iova + aligned_size > it->start) {
        return false;
    }
    if (it != free_list_.begin()) {
        auto prev = it - 1;
        if (prev->start + prev->size > iova) {
            return false;
        }
    }

    it = free_list_.insert(it, Range{iova, aligned_size});

    if (it + 1 != free_list_.end() && it->start + it->size == (it + 1)->start) {
        it->size += (it + 1)->size;
        free_list_.erase(it + 1);
    }
    if (it != free_list_.begin()) {
        auto prev = it - 1;
        if (prev->start + prev->size == it->start) {
            prev->size += it->size;
            free_list_.erase(it);
        }
    }
    return true;
}

uint64_t GpuVaAllocator::free_bytes() const noexcept {
    uint64_t sum = 0;
    for (const auto& r : free_list_) {
        sum += r.size;
    }
    return sum;
}

MockKmdTransport::MockKmdTransport() = default;

bool MockKmdTransport::query(AbiParams* out) {
    if (!out) {
        return false;
    }
    out->abi_version = kAbiVersion;
    out->input_bits = 48u;
    out->output_bits = 40u;
    out->flags = kParamsHostImport | kParamsSubmitBatch;
    out->max_bo_bytes = 512ull * 1024ull * 1024ull;
    return true;
}

bool MockKmdTransport::get_device_info(AbiDeviceInfo* out) {
    if (!out) {
        return false;
    }
    out->chip_id = a750::kChipId;
    out->gmem_bytes = a750::kGmemBytes;
    out->gmem_base = 0x0000010000000000ull;
    out->uche_trap_base = 0x0000010000400000ull;
    out->va_start = 0x0000020000000000ull;
    out->va_size = 4ull * 1024ull * 1024ull * 1024ull;
    out->highest_bank_bit = a750::kHighestBankBit;
    out->ubwc_swizzle = 0x7u;
    out->macrotile_mode = 1u;
    out->ubwc_version = 4u;
    out->flags = kDeviceClientIova;
    out->reserved = 0u;
    return true;
}

bool MockKmdTransport::bo_alloc(const AbiBoAlloc& req, AbiBoAllocReply* out) {
    if (!out || req.bytes == 0 || (req.bytes & 4095u) != 0 || req.align_log2 < 12u || req.align_log2 > 24u) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mock_mu_);
    const uint64_t handle = next_handle_++;
    BoEntry entry{};
    entry.bytes = req.bytes;
    entry.backing.assign(static_cast<size_t>(req.bytes), 0u);
    bos_.emplace(handle, std::move(entry));
    out->handle = handle;
    return true;
}

bool MockKmdTransport::bo_import(const AbiBoImport& req, AbiBoAllocReply* out) {
    if (!out || req.address == 0 || (req.address & 4095u) != 0 || req.bytes == 0 || (req.bytes & 4095u) != 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mock_mu_);
    const uint64_t handle = next_handle_++;
    BoEntry entry{};
    entry.bytes = req.bytes;
    entry.imported = true;
    bos_.emplace(handle, std::move(entry));
    out->handle = handle;
    return true;
}

bool MockKmdTransport::bo_map(const AbiBoMap& req, AbiBoMapReply* out) {
    if (!out || req.reserved != 0 || (req.permissions & 1u) == 0 || (req.permissions & ~3u) != 0 ||
        req.writeback > 2u || (req.shareability != 2u && req.shareability != 3u) ||
        (req.iova & 4095u) != 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mock_mu_);
    auto it = bos_.find(req.handle);
    if (it == bos_.end()) {
        return false;
    }
    it->second.mapped_iova = req.iova;
    out->iova = req.iova;
    return true;
}

bool MockKmdTransport::bo_cpu_map(uint64_t handle,
                                  void** out_ptr,
                                  uint64_t* out_bytes,
                                  uint32_t* out_token) {
    if (!out_ptr || !out_bytes || !out_token || mock_cpu_map_fail_.load(std::memory_order_relaxed)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mock_mu_);
    auto it = bos_.find(handle);
    if (it == bos_.end() || it->second.imported || it->second.backing.empty()) {
        return false;
    }
    it->second.cpu_token = static_cast<uint32_t>(handle);
    *out_ptr = it->second.backing.data();
    *out_bytes = it->second.bytes;
    *out_token = it->second.cpu_token;
    return true;
}

bool MockKmdTransport::bo_cpu_unmap(uint64_t handle, uint32_t token, void* ptr) {
    std::lock_guard<std::mutex> lock(mock_mu_);
    auto it = bos_.find(handle);
    if (it == bos_.end() || it->second.cpu_token != token || it->second.backing.data() != ptr) {
        return false;
    }
    it->second.cpu_token = 0u;
    return true;
}

bool MockKmdTransport::bo_free(uint64_t handle) {
    std::lock_guard<std::mutex> lock(mock_mu_);
    return bos_.erase(handle) > 0;
}

bool MockKmdTransport::write_gpu_va(uint64_t iova, const uint32_t* words, size_t dword_count) {
    return write_gpu_va_bytes(iova, words, dword_count * sizeof(uint32_t));
}

bool MockKmdTransport::write_gpu_va_bytes(uint64_t iova, const void* src_buf, size_t bytes) {
    for (auto& [handle, entry] : bos_) {
        (void)handle;
        if (entry.mapped_iova == 0 || entry.backing.empty()) {
            continue;
        }
        if (iova >= entry.mapped_iova &&
            iova - entry.mapped_iova <= entry.bytes &&
            bytes <= entry.bytes - (iova - entry.mapped_iova)) {
            const size_t offset = static_cast<size_t>(iova - entry.mapped_iova);
            std::memcpy(entry.backing.data() + offset, src_buf, bytes);
            return true;
        }
    }
    return false;
}

bool MockKmdTransport::read_gpu_va(uint64_t iova, void* out_buf, size_t bytes) const {
    for (const auto& [handle, entry] : bos_) {
        (void)handle;
        if (entry.mapped_iova == 0 || entry.backing.empty()) {
            continue;
        }
        if (iova >= entry.mapped_iova &&
            iova - entry.mapped_iova <= entry.bytes &&
            bytes <= entry.bytes - (iova - entry.mapped_iova)) {
            const size_t offset = static_cast<size_t>(iova - entry.mapped_iova);
            std::memcpy(out_buf, entry.backing.data() + offset, bytes);
            return true;
        }
    }
    return false;
}

void MockKmdTransport::simulate_a2d_blit(const std::unordered_map<uint16_t, uint32_t>& regs) {
    auto get_reg = [&](uint16_t r) -> uint32_t {
        auto it = regs.find(r);
        return (it != regs.end()) ? it->second : 0u;
    };
    const uint64_t dst_iova =
        static_cast<uint64_t>(get_reg(a750::regs::kRbA2dDestBufferBaseLo)) |
        (static_cast<uint64_t>(get_reg(a750::regs::kRbA2dDestBufferBaseLo + 1u)) << 32);
    const uint32_t pitch = get_reg(a750::regs::kRbA2dDestBufferPitch) << 6;
    const uint32_t tl = get_reg(a750::regs::kGrasA2dDestTl);
    const uint32_t br = get_reg(a750::regs::kGrasA2dDestBr);
    const uint32_t x1 = tl & 0x3fffu;
    const uint32_t y1 = (tl >> 16) & 0x3fffu;
    const uint32_t x2 = br & 0x3fffu;
    const uint32_t y2 = (br >> 16) & 0x3fffu;
    if (dst_iova == 0 || pitch == 0 || x2 < x1 || y2 < y1) {
        return;
    }

    const uint32_t r = get_reg(a750::regs::kRbA2dClearColorDw0) & 0xffu;
    const uint32_t g = get_reg(a750::regs::kRbA2dClearColorDw0 + 1u) & 0xffu;
    const uint32_t b = get_reg(a750::regs::kRbA2dClearColorDw0 + 2u) & 0xffu;
    const uint32_t a = get_reg(a750::regs::kRbA2dClearColorDw0 + 3u) & 0xffu;
    const uint32_t packed = r | (g << 8) | (b << 16) | (a << 24);

    for (uint32_t y = y1; y <= y2; ++y) {
        for (uint32_t x = x1; x <= x2; ++x) {
            const uint64_t px_va = dst_iova + static_cast<uint64_t>(y) * pitch +
                                   static_cast<uint64_t>(x) * sizeof(uint32_t);
            (void)write_gpu_va(px_va, &packed, 1u);
        }
    }
}

void MockKmdTransport::simulate_compute_dispatch(
    const std::unordered_map<uint16_t, uint32_t>& regs,
    const std::vector<uint32_t>& const_ram) {
    auto get_reg = [&](uint16_t r) -> uint32_t {
        auto it = regs.find(r);
        return (it != regs.end()) ? it->second : 0u;
    };
    const uint64_t shader_iova =
        static_cast<uint64_t>(get_reg(a750::regs::kSpCsBaseLo)) |
        (static_cast<uint64_t>(get_reg(a750::regs::kSpCsBaseLo + 1u)) << 32);
    const uint32_t instrlen = get_reg(a750::regs::kSpCsInstrSize);
    if (shader_iova == 0 || instrlen == 0) {
        return;
    }

    const size_t insn_count = static_cast<size_t>(instrlen) * 16u;
    std::vector<ir3::Insn> code(insn_count);
    if (!read_gpu_va(shader_iova, code.data(), insn_count * sizeof(ir3::Insn))) {
        return;
    }

    // Minimal single-wavefront Adreno 750 IR3 VM supporting M1/M2 compute validation.
    std::array<uint32_t, 256> full_regs{};
    std::array<uint16_t, 256> half_regs{};

    auto write_reg = [&](uint8_t id, bool is_half, uint32_t val) {
        if (is_half) {
            half_regs[id] = static_cast<uint16_t>(val & 0xffffu);
        } else {
            full_regs[id] = val;
        }
    };
    auto read_reg = [&](uint8_t id, bool is_half) -> uint32_t {
        return is_half ? static_cast<uint32_t>(half_regs[id]) : full_regs[id];
    };
    auto eval_msrc_u32 = [&](uint16_t bits, bool full, bool is_float = false) -> uint32_t {
        const uint8_t mod = static_cast<uint8_t>((bits >> 14) & 0x3u);
        const uint8_t tag = static_cast<uint8_t>((bits >> 11) & 0x7u);
        uint32_t val = 0u;
        if (tag == 0u) {
            val = read_reg(static_cast<uint8_t>(bits & 0xffu), !full);
        } else if (tag == 2u || tag == 3u) {
            const uint16_t cid = bits & 0x7ffu;
            val = (cid < const_ram.size()) ? const_ram[cid] : 0u;
        } else if (tag == 4u) {
            int32_t simm = static_cast<int32_t>(bits & 0x7ffu);
            if (simm & 0x400) simm |= ~0x7ff;
            val = static_cast<uint32_t>(simm);
        }
        if (is_float && full && mod != 0u) {
            if (mod == 1u) val ^= 0x80000000u;
            else if (mod == 2u) val &= 0x7fffffffu;
            else if (mod == 3u) val |= 0x80000000u;
        }
        return val;
    };

    for (size_t pc = 0; pc < code.size(); ++pc) {
        const ir3::Insn w = code[pc];
        const ir3::Category cat = ir3::decode_category(w);

        if (cat == ir3::Category::Cat0) {
            const bool opc_hi = ((w >> 49) & 1ull) != 0ull;
            const uint8_t opc = static_cast<uint8_t>((w >> 55) & 0xfu);
            if (!opc_hi && opc == 0x6u) { // end
                break;
            }
            if (opc_hi && opc == 0x7u) { // shps #rel: skip early preamble (UBO already loaded)
                const int32_t rel = static_cast<int32_t>(static_cast<uint32_t>(w & 0xffffffffull));
                if (rel > 0) {
                    pc += static_cast<size_t>(rel) - 1u;
                }
            }
            continue;
        }

        if (cat == ir3::Category::Cat1) {
            const uint8_t dst = static_cast<uint8_t>((w >> 32) & 0xffu);
            const uint8_t st = static_cast<uint8_t>((w >> 50) & 0x7u);
            const uint8_t dt = static_cast<uint8_t>((w >> 46) & 0x7u);
            const uint8_t form = static_cast<uint8_t>((w >> 53) & 0x3u);
            const uint32_t rpt = static_cast<uint32_t>((w >> 40) & 0x3u);
            const bool src_r = (rpt > 0u) && (((w >> 43) & 1ull) != 0ull);
            const bool src_half = (st == 0 || st == 2 || st == 4 || st == 6);
            const bool dst_half = (dt == 0 || dt == 2 || dt == 4 || dt == 6);
            for (uint32_t lane = 0u; lane <= rpt; ++lane) {
                uint32_t val = 0u;
                if (form == 2u) {
                    val = static_cast<uint32_t>(w & 0xffffffffu);
                } else if (form == 1u) {
                    const uint16_t cid =
                        static_cast<uint16_t>((w & 0x7ffu) + (src_r ? lane : 0u));
                    val = (cid < const_ram.size()) ? const_ram[cid] : 0u;
                } else if (form == 0u) {
                    const uint8_t sreg =
                        static_cast<uint8_t>((w & 0xffu) + (src_r ? lane : 0u));
                    val = read_reg(sreg, src_half);
                }
                write_reg(static_cast<uint8_t>(dst + lane), dst_half, val);
            }
            continue;
        }

        if (cat == ir3::Category::Cat2) {
            const uint8_t opc = static_cast<uint8_t>((w >> 53) & 0x3fu);
            const bool full = (w & (1ull << 52)) != 0;
            const bool dst_conv = (w & (1ull << 46)) != 0;
            const uint8_t dst = static_cast<uint8_t>((w >> 32) & 0xffu);
            const bool dst_half = (full == dst_conv);
            const uint32_t rpt = static_cast<uint32_t>((w >> 40) & 0x3u);
            const bool src1_r = (rpt > 0u) && (((w >> 43) & 1ull) != 0ull);
            const bool src2_r = (rpt > 0u) && (((w >> 51) & 1ull) != 0ull);
            const bool is_flt_op = (opc == 0x00 || opc == 0x01 || opc == 0x02 || opc == 0x03 ||
                                    opc == 0x05 || opc == 0x06);
            auto lane_msrc = [](uint16_t bits, bool inc, uint32_t lane) -> uint16_t {
                if (!inc || lane == 0u) return bits;
                const uint8_t tag = static_cast<uint8_t>((bits >> 11) & 0x7u);
                if (tag == 0u) {
                    return static_cast<uint16_t>((bits & ~0xffu) | ((bits + lane) & 0xffu));
                }
                if (tag == 2u || tag == 3u) {
                    return static_cast<uint16_t>((bits & ~0x7ffu) | ((bits + lane) & 0x7ffu));
                }
                return bits;
            };
            auto as_f = [](uint32_t u) -> float {
                float f = 0.0f;
                std::memcpy(&f, &u, sizeof(f));
                return f;
            };
            auto from_f = [](float f) -> uint32_t {
                uint32_t u = 0;
                std::memcpy(&u, &f, sizeof(u));
                return u;
            };
            const uint16_t s1_raw = static_cast<uint16_t>(w & 0xffffu);
            const uint16_t s2_raw = static_cast<uint16_t>((w >> 16) & 0xffffu);
            for (uint32_t lane = 0u; lane <= rpt; ++lane) {
                const uint32_t a = eval_msrc_u32(lane_msrc(s1_raw, src1_r, lane), full, is_flt_op);
                const uint32_t b = eval_msrc_u32(lane_msrc(s2_raw, src2_r, lane), full, is_flt_op);
                uint32_t res = 0u;
                switch (opc) {
                    case 0x00: res = full ? from_f(as_f(a) + as_f(b)) : (a + b); break; // add.f
                    case 0x03: res = full ? from_f(as_f(a) * as_f(b)) : (a * b); break; // mul.f
                    case 0x10:
                    case 0x11: res = a + b; break;
                    case 0x12:
                    case 0x13: res = a - b; break;
                    case 0x1c: res = a & b; break;
                    case 0x1d: res = a | b; break;
                    case 0x1e: res = ~a; break;
                    case 0x1f: res = a ^ b; break;
                    case 0x30: res = (a & 0xffffffu) * (b & 0xffffffu); break; // mul.u24
                    case 0x31: {
                        int32_t sa = static_cast<int32_t>(a << 8) >> 8;
                        int32_t sb = static_cast<int32_t>(b << 8) >> 8;
                        res = static_cast<uint32_t>(sa * sb);
                        break;
                    }
                    case 0x36: res = a << (b & 31u); break;
                    case 0x37: res = a >> (b & 31u); break;
                    case 0x38: res = static_cast<uint32_t>(static_cast<int32_t>(a) >> (b & 31u)); break;
                    default: break;
                }
                write_reg(static_cast<uint8_t>(dst + lane), dst_half, res);
            }
            continue;
        }

        if (cat == ir3::Category::Cat3) {
            const uint8_t opc = static_cast<uint8_t>((w >> 55) & 0xfu);
            const uint8_t dst = static_cast<uint8_t>((w >> 32) & 0xffu);
            const uint32_t rpt = static_cast<uint32_t>((w >> 40) & 0x3u);
            const bool src1_r = (rpt > 0u) && (((w >> 43) & 1ull) != 0ull);
            const bool src2_r = (rpt > 0u) && (((w >> 15) & 1ull) != 0ull);
            const bool src3_r = (rpt > 0u) && (((w >> 29) & 1ull) != 0ull);
            const bool s1_const = (w & (1ull << 12)) != 0ull;
            const bool s3_const = ((w >> 16) & (1ull << 12)) != 0ull;
            for (uint32_t lane = 0u; lane <= rpt; ++lane) {
                const uint32_t v1 = s1_const
                                        ? ((((w & 0x7ffu) + (src1_r ? lane : 0u)) < const_ram.size())
                                               ? const_ram[(w & 0x7ffu) + (src1_r ? lane : 0u)]
                                               : 0u)
                                        : full_regs[static_cast<uint8_t>((w & 0xffu) +
                                                                         (src1_r ? lane : 0u))];
                const uint32_t v2 = full_regs[static_cast<uint8_t>(((w >> 47) & 0xffu) +
                                                                   (src2_r ? lane : 0u))];
                const uint32_t s3_raw = static_cast<uint32_t>((w >> 16) & 0x1fffu);
                const uint32_t v3 = s3_const
                                        ? ((((s3_raw & 0x7ffu) + (src3_r ? lane : 0u)) <
                                            const_ram.size())
                                               ? const_ram[(s3_raw & 0x7ffu) +
                                                           (src3_r ? lane : 0u)]
                                               : 0u)
                                        : full_regs[static_cast<uint8_t>((s3_raw & 0xffu) +
                                                                         (src3_r ? lane : 0u))];
                const uint8_t dl = static_cast<uint8_t>(dst + lane);
                if (opc == 0x4u) { // mad.u24
                    full_regs[dl] = (v1 & 0xffffffu) * (v2 & 0xffffffu) + v3;
                } else if (opc == 0x7u) { // mad.f32
                    float f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
                    std::memcpy(&f1, &v1, 4);
                    std::memcpy(&f2, &v2, 4);
                    std::memcpy(&f3, &v3, 4);
                    float out = f1 * f2 + f3;
                    std::memcpy(&full_regs[dl], &out, 4);
                }
            }
            continue;
        }

        if (cat == ir3::Category::Cat6) {
            const uint8_t opc = static_cast<uint8_t>((w >> 54) & 0x1fu);
            const uint8_t sz = static_cast<uint8_t>((w >> 24) & 0x7u);
            if (opc == 0x00u && (w & (1ull << 23)) != 0 && (w & (1ull << 22)) == 0 &&
                sz > 0 && sz <= 4u) { // ldg (bit23=1 distinguishes from ldc.k)
                const uint8_t dst = static_cast<uint8_t>((w >> 32) & 0xffu);
                const uint8_t src1 = static_cast<uint8_t>((w >> 14) & 0xffu);
                int32_t off = static_cast<int32_t>((w >> 1) & 0x1fffu);
                if (off & 0x1000) off |= ~0x1fff;
                const uint64_t addr =
                    (static_cast<uint64_t>(full_regs[src1]) |
                     (static_cast<uint64_t>(full_regs[src1 + 1u]) << 32)) +
                    static_cast<int64_t>(off);
                uint32_t tmp[4]{};
                if (read_gpu_va(addr, tmp, sz * sizeof(uint32_t))) {
                    for (uint8_t k = 0; k < sz; ++k) {
                        full_regs[dst + k] = tmp[k];
                    }
                }
            } else if (opc == 0x03u && (w & (1ull << 52)) == 0 && sz > 0 && sz <= 4u) { // stg
                const uint8_t src1 = static_cast<uint8_t>((w >> 41) & 0xffu);
                const uint8_t src3 = static_cast<uint8_t>((w >> 1) & 0xffu);
                int32_t off = static_cast<int32_t>(((w >> 32) & 0xffu) | (((w >> 9) & 0x1fu) << 8));
                if (off & 0x1000) off |= ~0x1fff;
                const uint64_t addr =
                    (static_cast<uint64_t>(full_regs[src1]) |
                     (static_cast<uint64_t>(full_regs[src1 + 1u]) << 32)) +
                    static_cast<int64_t>(off);
                uint32_t tmp[4]{};
                for (uint8_t k = 0; k < sz; ++k) {
                    tmp[k] = full_regs[src3 + k];
                }
                (void)write_gpu_va(addr, tmp, sz);
            }
        }
    }
}

void MockKmdTransport::simulate_pm4_ib(const BoEntry& bo, uint64_t ib_iova, uint64_t bytes) {
    if (bo.backing.empty() || ib_iova < bo.mapped_iova) {
        return;
    }
    const size_t offset = static_cast<size_t>(ib_iova - bo.mapped_iova);
    const size_t dwords = static_cast<size_t>(bytes / sizeof(uint32_t));
    std::vector<uint32_t> words(dwords);
    std::memcpy(words.data(), bo.backing.data() + offset, static_cast<size_t>(bytes));

    std::unordered_map<uint16_t, uint32_t> regs;
    std::vector<uint32_t> const_ram(512u, 0u);

    size_t i = 0;
    while (i < words.size()) {
        const uint32_t hdr = words[i];
        if ((hdr & 0xf0000000u) == a750::kPktType4) {
            const uint32_t cnt = hdr & 0x7fu;
            const uint16_t base_reg = static_cast<uint16_t>((hdr >> 8) & 0x7ffffu);
            if (i + 1u + cnt <= words.size()) {
                for (uint32_t k = 0; k < cnt; ++k) {
                    regs[static_cast<uint16_t>(base_reg + k)] = words[i + 1u + k];
                }
            }
            i += 1u + cnt;
        } else if ((hdr & 0xf0000000u) == a750::kPktType7) {
            const uint32_t cnt = hdr & 0x7fffu;
            const uint32_t op = (hdr >> 16) & 0x7fu;
            if (op == static_cast<uint32_t>(a750::Pm4Opcode::CP_MEM_WRITE) &&
                cnt >= 3u && i + 1u + cnt <= words.size()) {
                const uint64_t dst = static_cast<uint64_t>(words[i + 1u]) |
                                     (static_cast<uint64_t>(words[i + 2u]) << 32);
                (void)write_gpu_va(dst, &words[i + 3u], cnt - 2u);
            } else if (op == static_cast<uint32_t>(a750::Pm4Opcode::CP_LOAD_STATE6_FRAG) &&
                       cnt >= 3u && i + 1u + cnt <= words.size()) {
                const uint32_t w0 = words[i + 1u];
                const uint32_t state_type = (w0 >> 14) & 0x3u;
                const uint32_t state_block = (w0 >> 18) & 0xfu;
                const uint32_t dst_off_vec4 = w0 & 0x3fffu;
                if (state_type == 1u /* ST6_CONSTANTS */ && state_block == 0xdu) {
                    const uint32_t dwords_cnt = cnt - 3u;
                    const uint32_t dst_idx = dst_off_vec4 * 4u;
                    if (dst_idx + dwords_cnt > const_ram.size()) {
                        const_ram.resize(dst_idx + dwords_cnt, 0u);
                    }
                    for (uint32_t k = 0; k < dwords_cnt; ++k) {
                        const_ram[dst_idx + k] = words[i + 4u + k];
                    }
                } else if (state_type == 2u /* ST6_UBO */ && state_block == 0xdu && cnt >= 5u) {
                    const uint64_t ubo_va =
                        static_cast<uint64_t>(words[i + 4u]) |
                        ((static_cast<uint64_t>(words[i + 5u]) & 0x1ffffull) << 32u);
                    const uint32_t ubo_vec4s = (words[i + 5u] >> 17u) & 0x7fffu;
                    const uint32_t dwords_cnt = ubo_vec4s * 4u;
                    if (dwords_cnt > 0u) {
                        if (dwords_cnt > const_ram.size()) {
                            const_ram.resize(dwords_cnt, 0u);
                        }
                        (void)read_gpu_va(ubo_va, const_ram.data(),
                                          static_cast<size_t>(dwords_cnt) * sizeof(uint32_t));
                    }
                }
            } else if (op == static_cast<uint32_t>(a750::Pm4Opcode::CP_BLIT)) {
                simulate_a2d_blit(regs);
            } else if (op == static_cast<uint32_t>(a750::Pm4Opcode::CP_EXEC_CS)) {
                simulate_compute_dispatch(regs, const_ram);
            }
            i += 1u + cnt;
        } else {
            break;
        }
    }
}

bool MockKmdTransport::submit(const AbiSubmit& req, AbiSubmitReply* out) {
    if (!out || req.reserved != 0 || req.buffer_count == 0 || req.buffer_count > kMaxSubmitBuffers) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mock_mu_);
    for (uint32_t i = 0; i < req.buffer_count; ++i) {
        const auto& b = req.buffers[i];
        auto it = bos_.find(b.handle);
        if (it == bos_.end() || b.bytes == 0 || (b.bytes & 3u) != 0 || it->second.mapped_iova == 0) {
            return false;
        }
        if (b.iova < it->second.mapped_iova ||
            b.iova - it->second.mapped_iova > it->second.bytes ||
            b.bytes > it->second.bytes - (b.iova - it->second.mapped_iova)) {
            return false;
        }
        simulate_pm4_ib(it->second, b.iova, b.bytes);
    }
    ++submitted_batches_;
    out->fence = next_fence_++;
    timestamp_ticks_ += 19200u;
    return true;
}

bool MockKmdTransport::wait_fence(const AbiWaitFence& req) {
    std::lock_guard<std::mutex> lock(mock_mu_);
    return req.fence != 0 && req.fence < next_fence_;
}

bool MockKmdTransport::get_timestamp(AbiTimestamp* out) {
    if (!out) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mock_mu_);
    out->ticks = timestamp_ticks_;
    return true;
}

bool MockKmdTransport::note(const AbiNote& req) {
    std::lock_guard<std::mutex> lock(mock_mu_);
    notes_.push_back(req);
    return true;
}

GpuPoolStatus MockKmdTransport::read_pool_status() const noexcept {
    std::lock_guard<std::mutex> lock(mock_mu_);
    return mock_pool_status_;
}

void MockKmdTransport::set_mock_pool_status(uint32_t total_mib,
                                            uint32_t free_mib,
                                            bool pressure) noexcept {
    std::lock_guard<std::mutex> lock(mock_mu_);
    mock_pool_status_.total_mib = total_mib;
    mock_pool_status_.free_mib = free_mib;
    mock_pool_status_.memory_pressure = pressure;
}

#ifdef SNAPMETAL_WITH_IOKIT

namespace {

using FnIOServiceOpen = kern_return_t (*)(uint32_t service, task_port_t owningTask,
                                          uint32_t type, uint32_t* connect);
using FnIOServiceClose = kern_return_t (*)(uint32_t connect);
using FnIOConnectCallStructMethod = kern_return_t (*)(uint32_t connection, uint32_t selector,
                                                      const void* inputStruct, size_t inputStructCnt,
                                                      void* outputStruct, size_t* outputStructCnt);
using FnIOConnectMapMemory64 = kern_return_t (*)(uint32_t connect, uint32_t memoryType,
                                                 task_port_t intoTask, mach_vm_address_t* atAddress,
                                                 mach_vm_size_t* ofSize, uint32_t options);
using FnIOConnectUnmapMemory64 = kern_return_t (*)(uint32_t connect, uint32_t memoryType,
                                                   task_port_t fromTask, mach_vm_address_t atAddress);
using FnIOServiceGetMatchingService = uint32_t (*)(uint32_t mainPort, const void* matching);
using FnIOServiceMatching = const void* (*)(const char* name);
using FnIOObjectRetain = kern_return_t (*)(uint32_t object);
using FnIOObjectRelease = kern_return_t (*)(uint32_t object);
using FnIORegistryEntryGetProperty = kern_return_t (*)(uint32_t entry, const char* propertyName,
                                                       char* buffer, uint32_t* size);
using FnIORegistryEntryFromPath = uint32_t (*)(uint32_t mainPort, const char* path);

struct IoKitApi {
    void* lib = nullptr;
    FnIOServiceOpen service_open = nullptr;
    FnIOServiceClose service_close = nullptr;
    FnIOConnectCallStructMethod call_struct = nullptr;
    FnIOConnectMapMemory64 map_mem64 = nullptr;
    FnIOConnectUnmapMemory64 unmap_mem64 = nullptr;
    FnIOServiceGetMatchingService get_matching = nullptr;
    FnIOServiceMatching matching = nullptr;
    FnIOObjectRetain retain_obj = nullptr;
    FnIOObjectRelease release_obj = nullptr;
    FnIORegistryEntryGetProperty reg_get_prop = nullptr;
    FnIORegistryEntryFromPath reg_from_path = nullptr;
    bool ok = false;
};

const IoKitApi& iokit_api() {
    static const IoKitApi api = []() {
        IoKitApi a{};
        a.lib = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_NOW | RTLD_LOCAL);
        if (!a.lib) {
            a.lib = dlopen("/System/Library/Frameworks/IOKit.framework/Versions/A/IOKit",
                           RTLD_NOW | RTLD_LOCAL);
        }
        if (!a.lib) {
            return a;
        }
        a.service_open = reinterpret_cast<FnIOServiceOpen>(dlsym(a.lib, "IOServiceOpen"));
        a.service_close = reinterpret_cast<FnIOServiceClose>(dlsym(a.lib, "IOServiceClose"));
        a.call_struct = reinterpret_cast<FnIOConnectCallStructMethod>(
            dlsym(a.lib, "IOConnectCallStructMethod"));
        a.map_mem64 =
            reinterpret_cast<FnIOConnectMapMemory64>(dlsym(a.lib, "IOConnectMapMemory64"));
        a.unmap_mem64 =
            reinterpret_cast<FnIOConnectUnmapMemory64>(dlsym(a.lib, "IOConnectUnmapMemory64"));
        a.get_matching = reinterpret_cast<FnIOServiceGetMatchingService>(
            dlsym(a.lib, "IOServiceGetMatchingService"));
        a.matching = reinterpret_cast<FnIOServiceMatching>(dlsym(a.lib, "IOServiceMatching"));
        a.retain_obj = reinterpret_cast<FnIOObjectRetain>(dlsym(a.lib, "IOObjectRetain"));
        a.release_obj = reinterpret_cast<FnIOObjectRelease>(dlsym(a.lib, "IOObjectRelease"));
        a.reg_get_prop = reinterpret_cast<FnIORegistryEntryGetProperty>(
            dlsym(a.lib, "IORegistryEntryGetProperty"));
        a.reg_from_path = reinterpret_cast<FnIORegistryEntryFromPath>(
            dlsym(a.lib, "IORegistryEntryFromPath"));
        a.ok = (a.service_open && a.service_close && a.call_struct && a.map_mem64 && a.unmap_mem64);
        return a;
    }();
    return api;
}

inline constexpr uint32_t kSnapIoMapAnywhere = 0x00000001u;
// XNU IOKit cache modes (IOMapTypes.h): 0x100=Inhibit (Device-nGnRnE), 0x200=WriteThru,
// 0x300=Copyback (Normal WB), 0x400=WriteCombine (Normal-NC in this MAIR), 0x500=CopybackInner.
inline constexpr uint32_t kSnapIoMapCopybackCache = 0x00000300u;
inline constexpr uint32_t kSnapIoMapCacheMask = 0x00000700u;
inline thread_local bool g_last_cpu_map_normal = true;

// A physically contiguous device-pager object (one-range view) is block-mapped with the object's WIMG,
// i.e. the cache mode asked for, and vm_map_region_walk() reports it as SM_EMPTY. A multi-range view
// faults page by page through pmap_cache_attributes(): VM_WIMG_IO for pool pages XNU does not manage.
bool cpu_view_single_range(mach_vm_address_t address, mach_vm_size_t length) noexcept {
    vm_address_t region = static_cast<vm_address_t>(address);
    vm_size_t size = 0;
    natural_t depth = 0;
    vm_region_submap_short_info_data_64_t info{};
    mach_msg_type_number_t count = VM_REGION_SUBMAP_SHORT_INFO_COUNT_64;
    if (vm_region_recurse_64(mach_task_self(), &region, &size, &depth,
                             reinterpret_cast<vm_region_recurse_info_t>(&info), &count) != KERN_SUCCESS) {
        return false;
    }
    return !info.is_submap && region <= address &&
           address + length <= static_cast<mach_vm_address_t>(region) + size &&
           (info.share_mode == SM_EMPTY ||
            (info.external_pager == 0 &&
             (info.share_mode == SM_SHARED || info.share_mode == SM_PRIVATE ||
              info.share_mode == SM_COW)));
}
inline constexpr kern_return_t kSnapIoReturnNotOpen = static_cast<kern_return_t>(0xe00002cdu);
inline constexpr kern_return_t kSnapIoReturnNotPermitted = static_cast<kern_return_t>(0xe00002e2u);
inline constexpr kern_return_t kSnapIoReturnUnsupported = static_cast<kern_return_t>(0xe00002c7u);
inline constexpr uint32_t kSnapTunnelMagic = 0x4e544e4cu; // "NTNL"
inline constexpr uint32_t kSnapTunnelProbe = 0xffffffffu;

} // namespace

class IOKitKmdTransport final : public KmdTransport {
public:
    IOKitKmdTransport() = default;
    ~IOKitKmdTransport() override { close(); }

    bool open();
    bool open_service(uint32_t service_port);
    void close();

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
    [[nodiscard]] bool bo_cpu_map_is_cacheable() const noexcept override {
        // Treat every BO view as CPU-cacheable for maintenance purposes (dc cvac/civac on a
        // non-cacheable view is harmless); last_bo_cpu_map_normal() tells whether it is Normal at all.
        return true;
    }
    [[nodiscard]] bool last_bo_cpu_map_normal() const noexcept override { return g_last_cpu_map_normal; }
    bool bo_free(uint64_t handle) override;
    bool submit(const AbiSubmit& req, AbiSubmitReply* out) override;
    bool wait_fence(const AbiWaitFence& req) override;
    bool get_timestamp(AbiTimestamp* out) override;
    bool set_priority(uint32_t foreground, uint32_t background) override;
    bool note(const AbiNote& req) override;
    [[nodiscard]] GpuPoolStatus read_pool_status() const noexcept override;
    [[nodiscard]] int32_t last_status() const noexcept override {
        return last_status_.load(std::memory_order_relaxed);
    }

private:
    void probe_tunnel_selector() const;
    kern_return_t call(uint32_t method,
                       const void* in,
                       size_t in_size,
                       void* out,
                       size_t out_size) const;

    uint32_t conn_ = 0;
    uint32_t service_port_ = 0;
    mutable std::atomic<int32_t> last_status_{0};
    mutable std::atomic<int32_t> tunnel_selector_{-1};
    mutable std::atomic<bool> tunnel_probed_{false};
    mutable std::atomic<bool> prop_denied_{false};
    mutable std::mutex tunnel_mu_;
    AbiParams params_{};
};

bool IOKitKmdTransport::open_service(uint32_t service_port) {
    const IoKitApi& api = iokit_api();
    if (!api.ok || !service_port) {
        last_status_.store(static_cast<int32_t>(kSnapIoReturnNotOpen), std::memory_order_relaxed);
        return false;
    }
    uint32_t open_type = kOpenType;
    if (const char* type_env = std::getenv("SNAPMETAL_KMD_OPEN_TYPE"); type_env && *type_env) {
        open_type = static_cast<uint32_t>(std::strtoul(type_env, nullptr, 0));
    }
    const kern_return_t kr = api.service_open(service_port, mach_task_self(), open_type, &conn_);
    last_status_.store(static_cast<int32_t>(kr), std::memory_order_relaxed);
    if (kr != KERN_SUCCESS || !conn_) {
        conn_ = 0;
        return false;
    }
    if (!query(&params_) || params_.abi_version != kAbiVersion) {
        close();
        return false;
    }
    AbiPriority prio{};
#if defined(__APPLE__)
    if (const char* prog = getprogname()) {
        // Reserve high-priority ring 0 for the system display compositor (`backboardd` / `SpringBoard`)
        // under kernel `preempt.mode=2`; wallpaper/background extensions stay on normal ring 1!
        if (std::strcmp(prog, "backboardd") == 0 || std::strcmp(prog, "SpringBoard") == 0) {
            prio.foreground = 0u;
            prio.background = 0u;
        }
    }
#endif
    (void)call(kMethodSetPriority, &prio, sizeof(prio), nullptr, 0);
    if (api.retain_obj && api.release_obj && api.retain_obj(service_port) == KERN_SUCCESS) {
        service_port_ = service_port;
    }
    return true;
}

bool IOKitKmdTransport::open() {
    const IoKitApi& api = iokit_api();
    if (!api.ok || !api.get_matching || !api.matching || !api.release_obj) {
        return false;
    }
    const char* service_name = std::getenv("SNAPMETAL_KMD_SERVICE");
    if (!service_name || !*service_name) {
        service_name = "IOAcceleratorES";
    }
    const uint32_t service = api.get_matching(0u /* kIOMainPortDefault */, api.matching(service_name));
    if (!service) {
        return false;
    }
    const bool ok = open_service(service);
    api.release_obj(service);
    return ok;
}

void IOKitKmdTransport::close() {
    const IoKitApi& api = iokit_api();
    if (conn_) {
        if (api.service_close) {
            api.service_close(conn_);
        }
        conn_ = 0;
    }
    if (service_port_) {
        if (api.release_obj) {
            api.release_obj(service_port_);
        }
        service_port_ = 0;
    }
    tunnel_selector_.store(-1, std::memory_order_relaxed);
    tunnel_probed_.store(false, std::memory_order_relaxed);
}

void IOKitKmdTransport::probe_tunnel_selector() const {
    if (tunnel_probed_.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lock(tunnel_mu_);
    if (tunnel_probed_.load(std::memory_order_relaxed)) {
        return;
    }
    const IoKitApi& api = iokit_api();
    if (conn_ && api.call_struct) {
        const uint32_t probe_hdr[2] = {kSnapTunnelMagic, kSnapTunnelProbe};
        // Check commonly admitted selectors first (1, 2, 0), then scan 3..255.
        static constexpr uint32_t kFastOrder[3] = {1u, 2u, 0u};
        for (uint32_t s : kFastOrder) {
            if (api.call_struct(conn_, s, probe_hdr, sizeof(probe_hdr), nullptr, nullptr) ==
                KERN_SUCCESS) {
                tunnel_selector_.store(static_cast<int32_t>(s), std::memory_order_release);
                tunnel_probed_.store(true, std::memory_order_release);
                return;
            }
        }
        for (uint32_t s = 3u; s < 256u; ++s) {
            if (api.call_struct(conn_, s, probe_hdr, sizeof(probe_hdr), nullptr, nullptr) ==
                KERN_SUCCESS) {
                tunnel_selector_.store(static_cast<int32_t>(s), std::memory_order_release);
                tunnel_probed_.store(true, std::memory_order_release);
                return;
            }
        }
    }
    tunnel_probed_.store(true, std::memory_order_release);
}

kern_return_t IOKitKmdTransport::call(uint32_t method,
                                      const void* in,
                                      size_t in_size,
                                      void* out,
                                      size_t out_size) const {
    const IoKitApi& api = iokit_api();
    if (!conn_ || !api.call_struct) {
        last_status_.store(static_cast<int32_t>(kSnapIoReturnNotOpen), std::memory_order_relaxed);
        return kSnapIoReturnNotOpen;
    }
    auto call_tunneled = [&](uint32_t sel) -> kern_return_t {
        if (in_size > sizeof(AbiSubmit)) {
            return kSnapIoReturnUnsupported;
        }
        uint8_t buf[8u + sizeof(AbiSubmit)];
        const uint32_t hdr[2] = {kSnapTunnelMagic, method};
        std::memcpy(buf, hdr, sizeof(hdr));
        if (in && in_size > 0u) {
            std::memcpy(buf + sizeof(hdr), in, in_size);
        }
        size_t out_len = out_size;
        return api.call_struct(conn_, sel, buf, sizeof(hdr) + in_size, out,
                               out ? &out_len : nullptr);
    };

    int32_t tsel = tunnel_selector_.load(std::memory_order_acquire);
    if (tsel >= 0) {
        const kern_return_t kr = call_tunneled(static_cast<uint32_t>(tsel));
        last_status_.store(static_cast<int32_t>(kr), std::memory_order_relaxed);
        return kr;
    }

    size_t out_len = out_size;
    kern_return_t kr =
        api.call_struct(conn_, method, in, in_size, out, out ? &out_len : nullptr);
    if (kr == kSnapIoReturnNotPermitted || kr == kSnapIoReturnUnsupported) {
        probe_tunnel_selector();
        tsel = tunnel_selector_.load(std::memory_order_acquire);
        if (tsel >= 0) {
            kr = call_tunneled(static_cast<uint32_t>(tsel));
        }
    }
    last_status_.store(static_cast<int32_t>(kr), std::memory_order_relaxed);
    return kr;
}

bool IOKitKmdTransport::query(AbiParams* out) {
    return out && call(kMethodQuery, nullptr, 0, out, sizeof(*out)) == KERN_SUCCESS;
}

bool IOKitKmdTransport::get_device_info(AbiDeviceInfo* out) {
    return out && call(kMethodGetDeviceInfo, nullptr, 0, out, sizeof(*out)) == KERN_SUCCESS;
}

bool IOKitKmdTransport::bo_alloc(const AbiBoAlloc& req, AbiBoAllocReply* out) {
    return out && call(kMethodBoAlloc, &req, sizeof(req), out, sizeof(*out)) == KERN_SUCCESS;
}

bool IOKitKmdTransport::bo_import(const AbiBoImport& req, AbiBoAllocReply* out) {
    return out && call(kMethodBoImport, &req, sizeof(req), out, sizeof(*out)) == KERN_SUCCESS;
}

bool IOKitKmdTransport::bo_map(const AbiBoMap& req, AbiBoMapReply* out) {
    return out && call(kMethodBoMap, &req, sizeof(req), out, sizeof(*out)) == KERN_SUCCESS;
}

bool IOKitKmdTransport::bo_cpu_map(uint64_t handle,
                                   void** out_ptr,
                                   uint64_t* out_bytes,
                                   uint32_t* out_token) {
    const IoKitApi& api = iokit_api();
    if (!api.map_mem64 || !out_ptr || !out_bytes || !out_token) {
        return false;
    }
    const AbiBoCpuMap req{handle};
    AbiBoCpuMapReply reply{};
    if (call(kMethodBoCpuMap, &req, sizeof(req), &reply, sizeof(reply)) != KERN_SUCCESS) {
        return false;
    }

    mach_vm_address_t address = 0;
    mach_vm_size_t length = 0;
    // Ask for Copyback (0x301), then the default cache mode (IOUserClient::mapClientMemory64 lets the
    // user's cache bits replace the kernel's). XNU can only apply the mode to a one-range view or to pages
    // it manages; on KMD pool pages a multi-range view, and the default-mode fallback, are Device memory,
    // where unaligned stores and DC ZVA raise EXC_ARM_DA_ALIGN. last_bo_cpu_map_normal() reports which.
    static constexpr uint32_t kMapOptions[2] = {
        kSnapIoMapAnywhere | kSnapIoMapCopybackCache,
        kSnapIoMapAnywhere,
    };
    kern_return_t map_kr = kSnapIoReturnNotOpen;
    bool copyback = false;
    for (uint32_t options : kMapOptions) {
        address = 0;
        length = 0;
        map_kr = api.map_mem64(conn_, reply.token, mach_task_self(), &address, &length, options);
        if (map_kr == KERN_SUCCESS && address != 0) {
            copyback = (options & kSnapIoMapCacheMask) == kSnapIoMapCopybackCache;
            break;
        }
    }
    if (map_kr != KERN_SUCCESS || address == 0) {
        const AbiBoCpuUnmap undo{handle, reply.token, 0u};
        (void)call(kMethodBoCpuUnmap, &undo, sizeof(undo), nullptr, 0);
        // Preserve map_kr AFTER undo call so callers see the real IOConnectMapMemory64 error.
        last_status_.store(static_cast<int32_t>(map_kr), std::memory_order_relaxed);
        return false;
    }
    g_last_cpu_map_normal = copyback && cpu_view_single_range(address, length);
    last_status_.store(static_cast<int32_t>(map_kr), std::memory_order_relaxed);
    *out_ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(address));
    *out_bytes = static_cast<uint64_t>(length);
    *out_token = reply.token;
    return true;
}

bool IOKitKmdTransport::bo_cpu_unmap(uint64_t handle, uint32_t token, void* ptr) {
    const IoKitApi& api = iokit_api();
    bool ok = true;
    if (ptr && conn_ && api.unmap_mem64) {
        ok = (api.unmap_mem64(
                  conn_, token, mach_task_self(),
                  static_cast<mach_vm_address_t>(reinterpret_cast<uintptr_t>(ptr))) == KERN_SUCCESS);
    }
    const AbiBoCpuUnmap req{handle, token, 0u};
    return call(kMethodBoCpuUnmap, &req, sizeof(req), nullptr, 0) == KERN_SUCCESS && ok;
}

bool IOKitKmdTransport::bo_free(uint64_t handle) {
    const AbiBoFree req{handle};
    return call(kMethodBoFree, &req, sizeof(req), nullptr, 0) == KERN_SUCCESS;
}

bool IOKitKmdTransport::submit(const AbiSubmit& req, AbiSubmitReply* out) {
    return out && call(kMethodSubmit, &req, sizeof(req), out, sizeof(*out)) == KERN_SUCCESS;
}

bool IOKitKmdTransport::wait_fence(const AbiWaitFence& req) {
    return call(kMethodWaitFence, &req, sizeof(req), nullptr, 0) == KERN_SUCCESS;
}

bool IOKitKmdTransport::get_timestamp(AbiTimestamp* out) {
    return out && call(kMethodGetTimestamp, nullptr, 0, out, sizeof(*out)) == KERN_SUCCESS;
}

GpuPoolStatus IOKitKmdTransport::read_pool_status() const noexcept {
    GpuPoolStatus st{};
    const IoKitApi& api = iokit_api();
    if (!prop_denied_.load(std::memory_order_relaxed) &&
        api.reg_get_prop && api.reg_from_path) {
        static uint32_t res_port = api.reg_from_path(0u, "IOService:/IOResources");
        if (!res_port) {
            prop_denied_.store(true, std::memory_order_relaxed);
        } else {
            uint32_t packed = 0u;
            uint32_t sz = sizeof(packed);
            const kern_return_t kr = api.reg_get_prop(
                res_port, "HoujiGpuPoolState", reinterpret_cast<char*>(&packed), &sz);
            if (kr == KERN_SUCCESS && sz >= sizeof(packed)) {
                st.total_mib = packed >> 16u;
                st.free_mib = packed & 0xffffu;
            } else {
                prop_denied_.store(true, std::memory_order_relaxed);
            }
        }
    }
    if (conn_ && (st.total_mib == 0u || st.free_mib <= 48u)) {
        AbiParams p{};
        if (call(kMethodQuery, nullptr, 0, &p, sizeof(p)) == KERN_SUCCESS) {
            st.memory_pressure = (p.flags & kParamsMemoryPressure) != 0u;
        }
    }
    return st;
}

bool IOKitKmdTransport::set_priority(uint32_t foreground, uint32_t background) {
    AbiPriority prio{};
    prio.foreground = std::min<uint32_t>(foreground, 3u);
    prio.background = std::min<uint32_t>(background, 3u);
    return call(kMethodSetPriority, &prio, sizeof(prio), nullptr, 0) == KERN_SUCCESS;
}

bool IOKitKmdTransport::note(const AbiNote& req) {
    return call(kMethodNote, &req, sizeof(req), nullptr, 0) == KERN_SUCCESS;
}

std::unique_ptr<KmdTransport> create_iokit_kmd_transport() {
    auto transport = std::make_unique<IOKitKmdTransport>();
    if (!transport->open()) {
        return nullptr;
    }
    return transport;
}

std::unique_ptr<KmdTransport> create_iokit_kmd_transport_from_service(uint32_t service_port) {
    auto transport = std::make_unique<IOKitKmdTransport>();
    if (!transport->open_service(service_port)) {
        return nullptr;
    }
    return transport;
}

void emit_iokit_marker(uint32_t service_port, uint16_t code) noexcept {
    if (!service_port || code == 0) {
        return;
    }
    const IoKitApi& api = iokit_api();
    if (!api.service_open) {
        return;
    }
    uint32_t dummy = 0;
    const uint32_t open_type = (kOpenType << 16) | static_cast<uint32_t>(code);
    (void)api.service_open(service_port, mach_task_self(), open_type, &dummy);
    if (dummy && api.service_close) {
        api.service_close(dummy);
    }
}

void emit_iokit_metal_row(uint32_t service_port, uint8_t row, const char* text) noexcept {
    if (!service_port || row >= 48u || !text) {
        return;
    }
    static std::mutex row_mu;
    std::lock_guard<std::mutex> lock(row_mu);
    emit_iokit_marker(service_port, static_cast<uint16_t>(0xC000u | (row & 0x3fu)));

    constexpr size_t kMaxChars = 94u;
    auto sanitize = [](unsigned char ch) -> uint8_t {
        if (ch >= 0x20u && ch <= 0x7eu) {
            return static_cast<uint8_t>(ch);
        }
        return static_cast<uint8_t>(' ');
    };
    size_t i = 0;
    bool sent_null = false;
    while (i < kMaxChars && text[i] != '\0') {
        const uint8_t c0 = sanitize(static_cast<unsigned char>(text[i]));
        uint8_t c1 = 0u;
        if (i + 1u < kMaxChars && text[i + 1u] != '\0') {
            c1 = sanitize(static_cast<unsigned char>(text[i + 1u]));
        } else {
            sent_null = true;
        }
        const uint16_t packed = static_cast<uint16_t>(
            0x8000u | ((static_cast<uint16_t>(c0) & 0x7fu) << 7u) |
            (static_cast<uint16_t>(c1) & 0x7fu));
        emit_iokit_marker(service_port, packed);
        i += 2u;
    }
    // Always terminate with an explicit 0x8000 NUL pair (including odd-length and empty rows)
    // so the kernel never retains stale trailing characters from an earlier longer row.
    (void)sent_null;
    emit_iokit_marker(service_port, 0x8000u);
}

uint32_t read_iokit_probe_mode(uint32_t service_port) noexcept {
    const IoKitApi& api = iokit_api();
    if (!api.reg_get_prop) {
        return 0u;
    }
    static std::atomic<bool> denied_svc{false};
    static std::atomic<bool> denied_res{false};
    auto is_perm_denied = [](kern_return_t kr) noexcept -> bool {
        // kIOReturnNotPermitted (0xe00002c1), kIOReturnNotPrivileged (0xe00002c2),
        // kIOReturnUnsupported (0xe00002c7), or KERN_NO_ACCESS (8).
        return kr == static_cast<kern_return_t>(0xe00002c1u) ||
               kr == static_cast<kern_return_t>(0xe00002c2u) ||
               kr == static_cast<kern_return_t>(0xe00002c7u) ||
               kr == KERN_NO_ACCESS;
    };
    static const bool is_unprivileged = (geteuid() != 0);
    auto try_entry = [&](uint32_t entry, std::atomic<bool>& denied_flag, uint32_t* out_mode) -> bool {
        if (!entry || denied_flag.load(std::memory_order_relaxed)) return false;
        uint32_t val = 0u;
        uint32_t sz = sizeof(val);
        const kern_return_t kr =
            api.reg_get_prop(entry, "HoujiProbeMode", reinterpret_cast<char*>(&val), &sz);
        if (kr == KERN_SUCCESS && sz >= sizeof(val)) {
            *out_mode = val;
            return true;
        }
        // In sandboxed third-party apps (euid != 0), Seatbelt denies HoujiProbeMode and may
        // surface either NotPermitted/NotPrivileged or NotFound/error — latch off on first miss
        // to eliminate the 12 Hz Seatbelt denial storm (714+ denials/min in ZZZ/GB7)!
        if (is_perm_denied(kr) || is_unprivileged) {
            denied_flag.store(true, std::memory_order_relaxed);
        }
        return false;
    };
    uint32_t mode = 0u;
    if (service_port != 0u && try_entry(service_port, denied_svc, &mode)) {
        return mode;
    }
    if (api.reg_from_path && !denied_res.load(std::memory_order_relaxed)) {
        static uint32_t res_port = api.reg_from_path(0u, "IOService:/IOResources");
        if (res_port == 0u) {
            denied_res.store(true, std::memory_order_relaxed);
        } else if (try_entry(res_port, denied_res, &mode)) {
            return mode;
        }
    }
    return 0u;
}

#else

void emit_iokit_metal_row(uint32_t service_port, uint8_t row, const char* text) noexcept {
    (void)service_port;
    (void)row;
    (void)text;
}

uint32_t read_iokit_probe_mode(uint32_t service_port) noexcept {
    (void)service_port;
    return 0u;
}

#endif

uint64_t mach_now_ticks() noexcept {
#if defined(SNAPMETAL_WITH_IOKIT)
    return mach_absolute_time();
#else
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
#endif
}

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
                        const char* tag) noexcept {
    if (!kmd) return false;
    AbiNote n{};
    n.kind = kNoteKindStutter;
    n.count = kNoteCountStutter;
    n.words[0] = static_cast<uint32_t>(ts_mach & 0xffffffffull);
    n.words[1] = static_cast<uint32_t>(ts_mach >> 32u);
    n.words[2] = dur_us;
    n.words[3] = a;
    n.words[4] = b;
    n.words[5] = c;
    n.words[6] = d;
    n.words[7] = static_cast<uint32_t>(layer) |
                 (static_cast<uint32_t>(ev) << 8u) |
                 (static_cast<uint32_t>(flags) << 16u);
    if (tag && tag[0] != '\0') {
        const size_t tlen = std::min<size_t>(std::strlen(tag), 24u);
        std::memcpy(&n.words[8], tag, tlen);
    }
    return kmd->note(n);
}

} // namespace snapmetal::kmd
