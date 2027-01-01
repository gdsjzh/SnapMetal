#include "snapmetal/pm4_encoder.hpp"

namespace snapmetal {

bool Pm4Stream::ensure_space(size_t needed_dwords) noexcept {
    if (overflowed_ || !buffer_ || needed_dwords > (capacity_ - size_)) {
        overflowed_ = true;
        return false;
    }
    return true;
}

bool Pm4Stream::emit_raw(uint32_t word) noexcept {
    if (!ensure_space(1)) {
        return false;
    }
    buffer_[size_++] = word;
    return true;
}

bool Pm4Stream::emit_u64(uint64_t value) noexcept {
    if (!ensure_space(2)) {
        return false;
    }
    buffer_[size_++] = static_cast<uint32_t>(value & 0xffffffffull);
    buffer_[size_++] = static_cast<uint32_t>(value >> 32);
    return true;
}

bool Pm4Stream::emit_reg(uint16_t reg, uint32_t val) noexcept {
    return emit_regs(reg, &val, 1);
}

bool Pm4Stream::emit_reg64(uint16_t reg, uint64_t val) noexcept {
    const uint32_t words[2] = {
        static_cast<uint32_t>(val & 0xffffffffull),
        static_cast<uint32_t>(val >> 32),
    };
    return emit_regs(reg, words, 2);
}

bool Pm4Stream::emit_regs(uint16_t base_reg, const uint32_t* vals, uint16_t count) noexcept {
    if (count == 0 || count >= 0x7fu || base_reg == 0 || !vals) {
        overflowed_ = true;
        return false;
    }
    if (!ensure_space(1u + count)) {
        return false;
    }
    buffer_[size_++] = pkt4_hdr(base_reg, count);
    for (uint16_t i = 0; i < count; ++i) {
        buffer_[size_++] = vals[i];
    }
    return true;
}

bool Pm4Stream::emit_pkt7(a750::Pm4Opcode op, uint16_t payload_dwords) noexcept {
    if (!ensure_space(1u + payload_dwords)) {
        return false;
    }
    buffer_[size_++] = pkt7_hdr(op, payload_dwords);
    return true;
}

bool Pm4Stream::emit_nop(uint16_t payload_dwords) noexcept {
    if (!ensure_space(1u + payload_dwords)) {
        return false;
    }
    buffer_[size_++] = pkt7_hdr(a750::Pm4Opcode::CP_NOP, payload_dwords);
    for (uint16_t i = 0; i < payload_dwords; ++i) {
        buffer_[size_++] = 0u;
    }
    return true;
}

bool Pm4Stream::emit_wait_for_idle() noexcept {
    if (emit_pkt7(a750::Pm4Opcode::CP_WAIT_FOR_IDLE, 0)) {
        ++wfi_count_;
        return true;
    }
    return false;
}

bool Pm4Stream::emit_wait_for_me() noexcept {
    return emit_pkt7(a750::Pm4Opcode::CP_WAIT_FOR_ME, 0);
}

bool Pm4Stream::emit_wait_mem_writes() noexcept {
    return emit_pkt7(a750::Pm4Opcode::CP_WAIT_MEM_WRITES, 0);
}

bool Pm4Stream::emit_thread_control(a750::CpThread thread,
                                      bool sync_threads,
                                      bool concurrent_bin_disable) noexcept {
    if (!ensure_space(2)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_THREAD_CONTROL, 1);
    const uint32_t word0 =
        (static_cast<uint32_t>(thread) & 0x3u) |
        (concurrent_bin_disable ? (1u << 27) : 0u) |
        (sync_threads ? (1u << 31) : 0u);
    emit_raw(word0);
    return true;
}

bool Pm4Stream::emit_bv_br_count_ops(a750::PipeCountOp op, uint32_t br_offset) noexcept {
    // Per Mesa Turnip tu_cmd_buffer.cc & adreno_pm4.xml: PIPE_SET_BR_OFFSET takes 2 payload
    // dwords (op, br_offset); ClearBvBr / BrWaitForBv / BvWaitForBr take 1 payload dword.
    const bool has_offset = (op == a750::PipeCountOp::SetBrOffset);
    const uint16_t cnt = has_offset ? 2u : 1u;
    if (!ensure_space(1u + cnt)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_BV_BR_COUNT_OPS, cnt);
    emit_raw(static_cast<uint32_t>(op) & 0xfu);
    if (has_offset) {
        emit_raw(br_offset & 0xffffu);
    }
    return true;
}

bool Pm4Stream::emit_indirect_buffer(uint64_t iova, uint32_t dwords) noexcept {
    if (!ensure_space(4)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_INDIRECT_BUFFER, 3);
    emit_u64(iova);
    emit_raw(dwords);
    return true;
}

bool Pm4Stream::emit_set_marker(a750::RenderMode mode) noexcept {
    if (!ensure_space(2)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_SET_MARKER, 1);
    emit_raw(static_cast<uint32_t>(mode) & 0xfu);
    return true;
}

bool Pm4Stream::emit_set_marker_flags(a750::RenderMode mode, uint32_t extra_flags) noexcept {
    if (!ensure_space(2)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_SET_MARKER, 1);
    emit_raw((static_cast<uint32_t>(mode) & 0xfu) | extra_flags);
    return true;
}

bool Pm4Stream::emit_set_mode(uint32_t mode) noexcept {
    if (!ensure_space(2)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_SET_MODE, 1);
    emit_raw(mode);
    return true;
}

bool Pm4Stream::emit_set_visibility_override(uint32_t enable) noexcept {
    if (!ensure_space(2)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_SET_VISIBILITY_OVERRIDE, 1);
    emit_raw(enable & 0x1u);
    return true;
}

bool Pm4Stream::emit_skip_ib2_enable_global(uint32_t enable) noexcept {
    if (!ensure_space(2)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_SKIP_IB2_ENABLE_GLOBAL, 1);
    emit_raw(enable & 0x1u);
    return true;
}

bool Pm4Stream::emit_skip_ib2_enable_local(uint32_t enable) noexcept {
    if (!ensure_space(2)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_SKIP_IB2_ENABLE_LOCAL, 1);
    emit_raw(enable & 0x1u);
    return true;
}

bool Pm4Stream::emit_event_write(uint32_t event_type, uint64_t addr, uint32_t payload) noexcept {
    const uint16_t cnt = (addr != 0) ? 4 : 1;
    if (!ensure_space(1u + cnt)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_EVENT_WRITE7, cnt);
    emit_raw(event_type);
    if (addr != 0) {
        emit_u64(addr);
        emit_raw(payload);
    }
    return true;
}

bool Pm4Stream::emit_event_write7(a750::A7xxEvent event,
                                  uint64_t addr,
                                  uint32_t payload,
                                  bool write_enabled) noexcept {
    const uint16_t cnt = write_enabled ? 4u : 1u;
    if (!ensure_space(1u + cnt)) {
        return false;
    }
    uint32_t w0 = static_cast<uint32_t>(event) & 0xffu;
    if (write_enabled) {
        w0 |= (1u << 27); // WRITE_ENABLED, EV_WRITE_USER_32B=0, EV_DST_RAM=0
    }
    emit_pkt7(a750::Pm4Opcode::CP_EVENT_WRITE7, cnt);
    emit_raw(w0);
    if (write_enabled) {
        emit_u64(addr);
        emit_raw(payload);
    }
    if (event == a750::A7xxEvent::CacheInvalidate7) {
        ++uche_inval_count_;
    }
    return true;
}

bool Pm4Stream::emit_event_write7_flags(a750::A7xxEvent event, uint32_t extra_w0_bits) noexcept {
    if (!ensure_space(2u)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_EVENT_WRITE7, 1u);
    emit_raw((static_cast<uint32_t>(event) & 0xffu) | extra_w0_bits);
    if (event == a750::A7xxEvent::CacheInvalidate7) {
        ++uche_inval_count_;
    }
    return true;
}

bool Pm4Stream::emit_mem_write(uint64_t iova, const uint32_t* vals, uint16_t count) noexcept {
    if (count == 0 || !vals || count > 0x7ffdu) {
        overflowed_ = true;
        return false;
    }
    const uint16_t payload = static_cast<uint16_t>(2u + count);
    if (!ensure_space(1u + payload)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_MEM_WRITE, payload);
    emit_u64(iova);
    for (uint16_t i = 0; i < count; ++i) {
        emit_raw(vals[i]);
    }
    return true;
}

bool Pm4Stream::emit_reg_to_mem(uint16_t reg, uint64_t iova, uint32_t count) noexcept {
    if (!ensure_space(4)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_REG_TO_MEM, 3);
    // Word 0 encodes source register in low 18 bits and optional 64-bit/loop flags.
    const uint32_t ctrl = static_cast<uint32_t>(reg & 0x3ffffu) |
                          ((count > 1u ? (count & 0xfffu) : 0u) << 18);
    emit_raw(ctrl);
    emit_u64(iova);
    return true;
}

bool Pm4Stream::emit_set_pseudo_reg(const uint32_t* ids,
                                    const uint64_t* addrs,
                                    uint32_t count) noexcept {
    if (count == 0u || !ids || !addrs || count > 0x2aaau) {
        return false;
    }
    const uint16_t payload = static_cast<uint16_t>(count * 3u);
    if (!ensure_space(1u + payload)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_SET_PSEUDO_REG, payload);
    for (uint32_t i = 0u; i < count; ++i) {
        emit_raw(ids[i]);
        emit_u64(addrs[i]);
    }
    return true;
}

bool Pm4Stream::emit_mem_to_scratch_mem(uint32_t count,
                                        uint32_t scratch_offset,
                                        uint64_t src_iova) noexcept {
    if (count == 0u || src_iova == 0ull) {
        return false;
    }
    if (!ensure_space(5u)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_MEM_TO_SCRATCH_MEM, 4u);
    emit_raw(count & 0x3fu);
    emit_raw(scratch_offset & 0x3fu);
    emit_u64(src_iova);
    return true;
}

bool Pm4Stream::emit_reg_test_scratch(uint32_t scratch_offset,
                                      uint32_t bit_index,
                                      uint32_t pred_bit) noexcept {
    if (!ensure_space(2u)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_REG_TEST, 1u);
    const uint32_t w0 = (scratch_offset & 0x3ffffu) |
                        (1u << 18u) /* SOURCE_SCRATCH_MEM */ |
                        ((bit_index & 31u) << 20u) |
                        ((pred_bit & 31u) << 26u);
    emit_raw(w0);
    return true;
}

bool Pm4Stream::emit_cond_reg_exec_pred(uint32_t pred_bit, uint32_t skip_dwords) noexcept {
    if (!ensure_space(3u)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_COND_REG_EXEC, 2u);
    const uint32_t w0 = (1u << 28u) /* MODE=PRED_TEST(1) */ | ((pred_bit & 31u) << 18u);
    emit_raw(w0);
    emit_raw(skip_dwords & 0xffffffu);
    return true;
}

bool Pm4Stream::emit_draw_indx_offset(uint32_t prim_type,
                                      uint32_t source_select,
                                      uint32_t num_instances,
                                      uint32_t num_indices) noexcept {
    if (!ensure_space(4)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_DRAW_INDX_OFFSET, 3);
    const uint32_t draw_initiator = (prim_type & 0x3fu) | ((source_select & 0x3u) << 6);
    emit_raw(draw_initiator);
    emit_raw(num_instances);
    emit_raw(num_indices);
    return true;
}

bool Pm4Stream::emit_draw_indirect(uint32_t prim_type,
                                   uint64_t indirect_iova,
                                   uint32_t vis_cull) noexcept {
    if (indirect_iova == 0ull) {
        return false;
    }
    if (!ensure_space(4u)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_DRAW_INDIRECT, 3u);
    const uint32_t draw_initiator = (prim_type & 0x3fu) |
                                    (2u << 6u) /* DI_SRC_SEL_AUTO_INDEX */ |
                                    ((vis_cull & 0x3u) << 8u);
    emit_raw(draw_initiator);
    emit_u64(indirect_iova);
    return true;
}

bool Pm4Stream::emit_draw_indx_indirect(uint32_t prim_type,
                                        uint32_t index_size,
                                        uint64_t index_iova,
                                        uint32_t max_indices,
                                        uint64_t indirect_iova,
                                        uint32_t vis_cull) noexcept {
    if (index_iova == 0ull || indirect_iova == 0ull) {
        return false;
    }
    if (!ensure_space(7u)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_DRAW_INDX_INDIRECT, 6u);
    const uint32_t draw_initiator = (prim_type & 0x3fu) |
                                    (0u << 6u) /* DI_SRC_SEL_DMA */ |
                                    ((vis_cull & 0x3u) << 8u) |
                                    ((index_size & 0x3u) << 10u);
    emit_raw(draw_initiator);
    emit_u64(index_iova);
    emit_raw(max_indices);
    emit_u64(indirect_iova);
    return true;
}

bool Pm4Stream::emit_draw_indirect_multi(uint32_t prim_type,
                                         uint32_t subop_mode,
                                         uint32_t draw_count,
                                         uint64_t indirect_iova,
                                         uint32_t stride,
                                         uint64_t index_iova,
                                         uint32_t max_indices,
                                         uint32_t index_size,
                                         uint64_t count_iova,
                                         uint32_t dst_off,
                                         uint32_t vis_cull) noexcept {
    if (indirect_iova == 0ull) {
        return false;
    }
    uint16_t payload = 0u;
    bool is_indexed = false;
    bool has_indirect_count = false;
    switch (subop_mode) {
    case 0x2u: // INDIRECT_OP_NORMAL
        payload = 6u;
        break;
    case 0x4u: // INDIRECT_OP_INDEXED
        payload = 9u;
        is_indexed = true;
        break;
    case 0x6u: // INDIRECT_OP_INDIRECT_COUNT
        payload = 8u;
        has_indirect_count = true;
        break;
    case 0x7u: // INDIRECT_OP_INDIRECT_COUNT_INDEXED
        payload = 11u;
        is_indexed = true;
        has_indirect_count = true;
        break;
    default:
        return false;
    }
    if (is_indexed && index_iova == 0ull) {
        return false;
    }
    if (has_indirect_count && count_iova == 0ull) {
        return false;
    }
    const size_t total_dwords = (has_indirect_count ? 1u : 0u) + 1u + payload;
    if (!ensure_space(total_dwords)) {
        return false;
    }
    // Adreno A6XX/A7XX requires CP_WAIT_FOR_ME before indirect-count multi-draw modes (0x6 / 0x7).
    if (has_indirect_count) {
        emit_wait_for_me();
    }
    const uint32_t draw_initiator = (prim_type & 0x3fu) |
                                    ((is_indexed ? 0u : 2u) << 6u) |
                                    ((vis_cull & 0x3u) << 8u) |
                                    (is_indexed ? ((index_size & 0x3u) << 10u) : 0u);
    const uint32_t op_word = (subop_mode & 0xfu) | ((dst_off & 0x3fffu) << 8u);
    emit_pkt7(a750::Pm4Opcode::CP_DRAW_INDIRECT_MULTI, payload);
    emit_raw(draw_initiator);
    emit_raw(op_word);
    emit_raw(draw_count);
    if (is_indexed) {
        emit_u64(index_iova);
        emit_raw(max_indices);
    }
    emit_u64(indirect_iova);
    if (has_indirect_count) {
        emit_u64(count_iova);
    }
    emit_raw(stride);
    return true;
}

bool Pm4Stream::emit_exec_cs(uint32_t groups_x, uint32_t groups_y, uint32_t groups_z) noexcept {
    if (!ensure_space(5)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_EXEC_CS, 4);
    emit_raw(0u);
    emit_raw(groups_x);
    emit_raw(groups_y);
    emit_raw(groups_z);
    return true;
}

bool Pm4Stream::emit_exec_cs_indirect(uint64_t indirect_iova,
                                      uint32_t local_x,
                                      uint32_t local_y,
                                      uint32_t local_z) noexcept {
    if (indirect_iova == 0ull || local_x == 0u || local_y == 0u || local_z == 0u) {
        return false;
    }
    if (!ensure_space(5u)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_EXEC_CS_INDIRECT, 4u);
    emit_raw(0u);
    emit_u64(indirect_iova);
    const uint32_t local_xyz = (((local_x - 1u) & 0x3ffu) << 2u) |
                               (((local_y - 1u) & 0x3ffu) << 12u) |
                               (((local_z - 1u) & 0x3ffu) << 22u);
    emit_raw(local_xyz);
    return true;
}

bool Pm4Stream::emit_blit(uint32_t blit_op) noexcept {
    if (!ensure_space(2)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_BLIT, 1);
    emit_raw(blit_op);
    return true;
}

bool Pm4Stream::emit_cp_blit(a750::CpBlitOp op) noexcept {
    return emit_blit(static_cast<uint32_t>(op) & 0xfu);
}

bool Pm4Stream::emit_set_draw_state(uint32_t group_id,
                                    uint32_t enable_mask,
                                    uint64_t iova,
                                    uint16_t dwords,
                                    bool load_immed) noexcept {
    if (!ensure_space(4)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_SET_DRAW_STATE, 3);
    // A6XX/A7XX CP_SET_DRAW_STATE__0 verified spec layout:
    //   [15:0]  COUNT
    //   [16]    DIRTY (0x00010000)
    //   [17]    DISABLE (0x00020000)
    //   [18]    DISABLE_ALL_GROUPS (0x00040000)
    //   [19]    LOAD_IMMED (0x00080000)
    //   [20]    BINNING (0x00100000)
    //   [21]    GMEM    (0x00200000)
    //   [22]    SYSMEM  (0x00400000)
    //   [28:24] GROUP_ID
    uint32_t hdr = 0u;
    if (dwords == 0u && enable_mask == 0u && iova == 0ull) {
        hdr = (1u << 18u) /* DISABLE_ALL_GROUPS */ | ((group_id & 0x1fu) << 24u);
    } else if (dwords == 0u || iova == 0ull) {
        hdr = (1u << 17u) /* DISABLE */ | ((group_id & 0x1fu) << 24u);
    } else {
        hdr = (static_cast<uint32_t>(dwords) & 0xffffu) |
              (1u << 16u) /* DIRTY */ |
              (load_immed ? (1u << 19u) /* LOAD_IMMED */ : 0u) |
              ((enable_mask & 0x7u) << 20u) /* BINNING | GMEM | SYSMEM */ |
              ((group_id & 0x1fu) << 24u);
    }
    emit_raw(hdr);
    emit_u64(iova);
    return true;
}

bool Pm4Stream::emit_set_bin_data5(uint32_t vsc_size,
                                   uint32_t vsc_n,
                                   uint64_t draw_stream_iova,
                                   uint64_t size_iova,
                                   uint64_t prim_stream_iova,
                                   uint16_t vsc_mask) noexcept {
    // A7XX `CP_SET_BIN_DATA5` (NO_ABS_MASK): word0 + 5 x 64-bit addresses = 11 payload dwords.
    if (!ensure_space(12)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_SET_BIN_DATA5, 11);
    const uint32_t w0 = static_cast<uint32_t>(vsc_mask & 0xffffu) |
                        ((vsc_size & 0x3fu) << 16) |
                        ((vsc_n & 0x1fu) << 22);
    emit_raw(w0);
    emit_u64(draw_stream_iova);
    emit_u64(size_iova);
    emit_u64(prim_stream_iova);
    emit_u64(0ull);
    emit_u64(0ull);
    return true;
}

bool Pm4Stream::emit_set_bin_data5_offset(uint32_t vsc_size,
                                          uint32_t vsc_n,
                                          uint32_t abs_mask,
                                          uint32_t draw_off,
                                          uint32_t size_off,
                                          uint32_t prim_off) noexcept {
    // Per adreno_pm4.xml: use universal 4-dword NO_ABS_MASK (`VSC_MASK=1` starting at `VSC_N`)
    // for single-bin tiles (works across all A6XX/A7XX/A750 without bin-merging mode), and 5-dword
    // `ABS_MASK[28]=1` only when merging multiple bins.
    const bool single_bin_mask = (abs_mask == 0u) || (abs_mask == (1u << (vsc_n & 31u)));
    if (single_bin_mask) {
        if (!ensure_space(5u)) {
            return false;
        }
        emit_pkt7(a750::Pm4Opcode::CP_SET_BIN_DATA5_OFFSET, 4u);
        const uint32_t w0 = 1u /* VSC_MASK=1 (single bin at VSC_N) */ |
                            ((vsc_size & 0x3fu) << 16u) |
                            ((vsc_n & 0x1fu) << 22u);
        emit_raw(w0);
        emit_raw(draw_off);
        emit_raw(size_off);
        emit_raw(prim_off);
        return true;
    }
    if (!ensure_space(6u)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_SET_BIN_DATA5_OFFSET, 5u);
    const uint32_t w0 = ((vsc_size & 0x3fu) << 16u) |
                        ((vsc_n & 0x1fu) << 22u) |
                        (1u << 28u) /* ABS_MASK=1 */;
    emit_raw(w0);
    emit_raw(abs_mask);
    emit_raw(draw_off);
    emit_raw(size_off);
    emit_raw(prim_off);
    return true;
}

bool Pm4Stream::emit_cond_exec(uint64_t addr, uint32_t ref_val, uint32_t skip_dwords) noexcept {
    // A6XX/A7XX CP_COND_EXEC (0x44): 6 payload dwords:
    //   [0..1] BOOL_ADDR (lo/hi)
    //   [2..3] TIMESTAMP_ADDR (lo/hi, reuses `addr` to avoid SMMU fault on null)
    //   [4]    ACTIVE_TIMESTAMP (ref_val)
    //   [5]    DWORDS (skip_dwords)
    if (!ensure_space(7u)) {
        return false;
    }
    emit_pkt7(a750::Pm4Opcode::CP_COND_EXEC, 6u);
    emit_u64(addr);
    emit_u64(addr);
    emit_raw(ref_val);
    emit_raw(skip_dwords);
    return true;
}

} // namespace snapmetal
