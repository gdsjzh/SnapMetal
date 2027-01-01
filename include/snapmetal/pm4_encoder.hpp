#pragma once

#include "snapmetal/a750_hw.hpp"

#include <cstdint>
#include <cstddef>
#include <cstring>

namespace snapmetal {

/// Computes the odd-parity bit used in Adreno A5xx/A6xx/A7xx PKT4/PKT7 headers.
[[nodiscard]] constexpr uint32_t odd_parity_bit(uint32_t val) noexcept {
    val ^= val >> 16;
    val ^= val >> 8;
    val ^= val >> 4;
    val &= 0xfu;
    return (~0x6996u >> val) & 1u;
}

/// Encodes a CP_TYPE4_PKT header writing `count` contiguous registers from `reg`.
[[nodiscard]] constexpr uint32_t pkt4_hdr(uint16_t reg, uint16_t count) noexcept {
    return a750::kPktType4 |
           static_cast<uint32_t>(count & 0x7fu) |
           (odd_parity_bit(count & 0x7fu) << 7) |
           (static_cast<uint32_t>(reg) << 8) |
           (odd_parity_bit(reg) << 27);
}

/// Encodes a CP_TYPE7_PKT header for `op` with `payload_dwords` trailing dwords.
[[nodiscard]] constexpr uint32_t pkt7_hdr(a750::Pm4Opcode op, uint16_t payload_dwords) noexcept {
    const uint32_t opcode = static_cast<uint32_t>(op) & 0x7fu;
    const uint32_t cnt = static_cast<uint32_t>(payload_dwords) & 0x7fffu;
    return a750::kPktType7 |
           cnt |
           (odd_parity_bit(cnt) << 15) |
           (opcode << 16) |
           (odd_parity_bit(opcode) << 23);
}

/// Zero-allocation PM4 command encoder writing directly into a caller-owned dword buffer.
class Pm4Stream {
public:
    Pm4Stream(uint32_t* buffer, size_t capacity_dwords) noexcept
        : buffer_(buffer), capacity_(capacity_dwords) {}

    [[nodiscard]] bool overflowed() const noexcept { return overflowed_; }
    [[nodiscard]] size_t size_dwords() const noexcept { return size_; }
    [[nodiscard]] size_t capacity_dwords() const noexcept { return capacity_; }
    [[nodiscard]] size_t size_bytes() const noexcept { return size_ * sizeof(uint32_t); }
    [[nodiscard]] const uint32_t* data() const noexcept { return buffer_; }
    [[nodiscard]] uint32_t wfi_count() const noexcept { return wfi_count_; }
    [[nodiscard]] uint32_t uche_inval_count() const noexcept { return uche_inval_count_; }

    void reset() noexcept {
        size_ = 0;
        overflowed_ = false;
        wfi_count_ = 0u;
        uche_inval_count_ = 0u;
    }

    void rebind_grown(uint32_t* new_buffer, size_t new_capacity_dwords) noexcept {
        buffer_ = new_buffer;
        capacity_ = new_capacity_dwords;
    }

    bool emit_raw(uint32_t word) noexcept;
    bool emit_raw_block(const uint32_t* words, size_t count) noexcept {
        if (count == 0u) return true;
        if (!words || !ensure_space(count)) return false;
        std::memcpy(buffer_ + size_, words, count * sizeof(uint32_t));
        size_ += count;
        return true;
    }
    bool emit_u64(uint64_t value) noexcept;

    bool emit_reg(uint16_t reg, uint32_t val) noexcept;
    bool emit_reg64(uint16_t reg, uint64_t val) noexcept;
    bool emit_regs(uint16_t base_reg, const uint32_t* vals, uint16_t count) noexcept;

    bool emit_pkt7(a750::Pm4Opcode op, uint16_t payload_dwords) noexcept;
    bool emit_nop(uint16_t payload_dwords = 0) noexcept;
    bool emit_wait_for_idle() noexcept;
    bool emit_wait_for_me() noexcept;
    bool emit_wait_mem_writes() noexcept;
    bool emit_thread_control(a750::CpThread thread,
                             bool sync_threads = false,
                             bool concurrent_bin_disable = false) noexcept;
    bool emit_bv_br_count_ops(a750::PipeCountOp op, uint32_t br_offset = 0u) noexcept;
    bool emit_indirect_buffer(uint64_t iova, uint32_t dwords) noexcept;
    bool emit_set_marker(a750::RenderMode mode) noexcept;
    bool emit_set_marker_flags(a750::RenderMode mode, uint32_t extra_flags) noexcept;
    bool emit_set_mode(uint32_t mode) noexcept;
    bool emit_set_visibility_override(uint32_t enable) noexcept;
    bool emit_skip_ib2_enable_global(uint32_t enable) noexcept;
    bool emit_skip_ib2_enable_local(uint32_t enable) noexcept;
    bool emit_event_write(uint32_t event_type, uint64_t addr = 0, uint32_t payload = 0) noexcept;
    bool emit_event_write7(a750::A7xxEvent event,
                           uint64_t addr = 0,
                           uint32_t payload = 0,
                           bool write_enabled = false) noexcept;
    bool emit_event_write7_flags(a750::A7xxEvent event, uint32_t extra_w0_bits) noexcept;
    bool emit_mem_write(uint64_t iova, const uint32_t* vals, uint16_t count) noexcept;
    bool emit_reg_to_mem(uint16_t reg, uint64_t iova, uint32_t count = 1) noexcept;
    bool emit_set_pseudo_reg(const uint32_t* ids, const uint64_t* addrs, uint32_t count) noexcept;
    bool emit_mem_to_scratch_mem(uint32_t count, uint32_t scratch_offset, uint64_t src_iova) noexcept;
    bool emit_reg_test_scratch(uint32_t scratch_offset,
                               uint32_t bit_index,
                               uint32_t pred_bit = 0u) noexcept;
    bool emit_cond_reg_exec_pred(uint32_t pred_bit, uint32_t skip_dwords) noexcept;
    bool emit_draw_indx_offset(uint32_t prim_type,
                               uint32_t source_select,
                               uint32_t num_instances,
                               uint32_t num_indices) noexcept;
    bool emit_draw_indirect(uint32_t prim_type,
                            uint64_t indirect_iova,
                            uint32_t vis_cull = 0u) noexcept;
    bool emit_draw_indx_indirect(uint32_t prim_type,
                                 uint32_t index_size,
                                 uint64_t index_iova,
                                 uint32_t max_indices,
                                 uint64_t indirect_iova,
                                 uint32_t vis_cull = 0u) noexcept;
    bool emit_draw_indirect_multi(uint32_t prim_type,
                                  uint32_t subop_mode,
                                  uint32_t draw_count,
                                  uint64_t indirect_iova,
                                  uint32_t stride,
                                  uint64_t index_iova = 0,
                                  uint32_t max_indices = 0,
                                  uint32_t index_size = 0,
                                  uint64_t count_iova = 0,
                                  uint32_t dst_off = 0,
                                  uint32_t vis_cull = 0) noexcept;
    bool emit_exec_cs(uint32_t groups_x, uint32_t groups_y, uint32_t groups_z) noexcept;
    bool emit_exec_cs_indirect(uint64_t indirect_iova,
                               uint32_t local_x,
                               uint32_t local_y,
                               uint32_t local_z) noexcept;
    bool emit_blit(uint32_t blit_op) noexcept;
    bool emit_cp_blit(a750::CpBlitOp op) noexcept;
    bool emit_set_draw_state(uint32_t group_id,
                             uint32_t enable_mask,
                             uint64_t iova,
                             uint16_t dwords,
                             bool load_immed = true) noexcept;
    bool emit_set_bin_data5(uint32_t vsc_size,
                            uint32_t vsc_n,
                            uint64_t draw_stream_iova,
                            uint64_t size_iova,
                            uint64_t prim_stream_iova,
                            uint16_t vsc_mask = 1u) noexcept;
    bool emit_set_bin_data5_offset(uint32_t vsc_size,
                                   uint32_t vsc_n,
                                   uint32_t abs_mask,
                                   uint32_t draw_off,
                                   uint32_t size_off,
                                   uint32_t prim_off) noexcept;
    bool emit_cond_exec(uint64_t addr, uint32_t ref_val, uint32_t skip_dwords) noexcept;

private:
    bool ensure_space(size_t needed_dwords) noexcept;

    uint32_t* buffer_ = nullptr;
    size_t capacity_ = 0;
    size_t size_ = 0;
    uint32_t wfi_count_ = 0;
    uint32_t uche_inval_count_ = 0;
    bool overflowed_ = false;
};

} // namespace snapmetal
