#pragma once

#include <cstdint>
#include <cstring>

namespace snapmetal {

inline constexpr uint32_t kMaxBufferSlots = 31u;
inline constexpr uint32_t kMaxTextureSlots = 32u;
inline constexpr uint32_t kMaxSamplerSlots = 16u;
inline constexpr uint32_t kMaxViewportSlots = 16u;
inline constexpr uint32_t kMaxScissorSlots = 16u;
inline constexpr uint32_t kMaxSamplePositions = 8u;
inline constexpr uint32_t kMaxBindlessBases = 8u;

/// Bitmask of dirty Metal encoder state flushed incrementally at draw time.
enum RenderDirtyBit : uint32_t {
    kDirtyPipeline = 1u << 0,
    kDirtyViewport = 1u << 1,
    kDirtyScissor = 1u << 2,
    kDirtyVertexBuffers = 1u << 3,
    kDirtyFragmentBuffers = 1u << 4,
    kDirtyVertexTextures = 1u << 5,
    kDirtyFragmentTextures = 1u << 6,
    kDirtySamplers = 1u << 7,
    kDirtyDepthStencil = 1u << 8,
    kDirtyBlendColor = 1u << 9,
    kDirtyCullWinding = 1u << 10,
    kDirtyFillMode = 1u << 11,
    kDirtyDepthBias = 1u << 12,
    kDirtySamplePositions = 1u << 13,
    kDirtyMultiview = 1u << 14,
    kDirtyBindlessBases = 1u << 15,
    kDirtyVisibilityMode = 1u << 16,
};

struct Viewport {
    double origin_x = 0.0;
    double origin_y = 0.0;
    double width = 0.0;
    double height = 0.0;
    double znear = 0.0;
    double zfar = 1.0;

    bool operator==(const Viewport& o) const noexcept {
        return origin_x == o.origin_x && origin_y == o.origin_y &&
               width == o.width && height == o.height &&
               znear == o.znear && zfar == o.zfar;
    }
};

struct ScissorRect {
    uint32_t x = 0;
    uint32_t y = 0;
    uint32_t width = 0;
    uint32_t height = 0;

    bool operator==(const ScissorRect& o) const noexcept {
        return x == o.x && y == o.y && width == o.width && height == o.height;
    }
};

struct BufferBinding {
    uint64_t gpu_va = 0;
    uint64_t offset = 0;
    uint32_t size = 0;

    bool operator==(const BufferBinding& o) const noexcept {
        return gpu_va == o.gpu_va && offset == o.offset && size == o.size;
    }
};

struct SamplePositionState {
    float x = 0.5f;
    float y = 0.5f;

    bool operator==(const SamplePositionState& o) const noexcept {
        return x == o.x && y == o.y;
    }
};

struct DepthBiasState {
    float bias = 0.0f;
    float slope_scale = 0.0f;
    float clamp = 0.0f;

    bool operator==(const DepthBiasState& o) const noexcept {
        return bias == o.bias && slope_scale == o.slope_scale && clamp == o.clamp;
    }
};

struct BindlessBaseBinding {
    uint64_t gpu_va = 0;
    uint8_t desc_size = 3u;

    bool operator==(const BindlessBaseBinding& o) const noexcept {
        return gpu_va == o.gpu_va && desc_size == o.desc_size;
    }
};

struct VisibilityQueryState {
    uint8_t mode = 0u; ///< 0=Disabled, 1=Boolean, 2=Counting
    uint64_t offset = 0u;

    bool operator==(const VisibilityQueryState& o) const noexcept {
        return mode == o.mode && offset == o.offset;
    }
};

/// Zero-lock, zero-allocation Metal render encoder state tracker.
/// Suppresses redundant state emissions between draws so PM4 output contains only true deltas.
class MetalRenderStateTracker {
public:
    void set_pipeline(uint64_t pipeline_id) noexcept {
        if (pipeline_id_ != pipeline_id) {
            pipeline_id_ = pipeline_id;
            dirty_ |= kDirtyPipeline;
        }
    }

    void set_viewport(const Viewport& vp) noexcept {
        set_viewports(&vp, 1u);
    }

    void set_viewports(const Viewport* vps, uint32_t count) noexcept {
        if (!vps || count == 0u) return;
        const uint32_t n = (count > kMaxViewportSlots) ? kMaxViewportSlots : count;
        bool changed = (viewport_count_ != n);
        for (uint32_t i = 0u; i < n; ++i) {
            if (!(viewports_[i] == vps[i])) {
                viewports_[i] = vps[i];
                changed = true;
            }
        }
        if (changed) {
            viewport_count_ = n;
            viewport_ = viewports_[0];
            dirty_ |= kDirtyViewport;
        }
    }

    void set_scissor(const ScissorRect& sc) noexcept {
        set_scissors(&sc, 1u);
    }

    void set_scissors(const ScissorRect* scs, uint32_t count) noexcept {
        if (!scs || count == 0u) return;
        const uint32_t n = (count > kMaxScissorSlots) ? kMaxScissorSlots : count;
        bool changed = (scissor_count_ != n);
        for (uint32_t i = 0u; i < n; ++i) {
            if (!(scissors_[i] == scs[i])) {
                scissors_[i] = scs[i];
                changed = true;
            }
        }
        if (changed) {
            scissor_count_ = n;
            scissor_ = scissors_[0];
            dirty_ |= kDirtyScissor;
        }
    }

    void set_fill_mode(uint8_t mode) noexcept {
        if (fill_mode_ != mode) {
            fill_mode_ = mode;
            dirty_ |= kDirtyFillMode;
        }
    }

    void set_depth_bias(float bias, float slope_scale, float clamp) noexcept {
        const DepthBiasState next{bias, slope_scale, clamp};
        if (!(depth_bias_ == next)) {
            depth_bias_ = next;
            dirty_ |= kDirtyDepthBias;
        }
    }

    void set_sample_positions(bool enabled,
                              const SamplePositionState* positions,
                              uint32_t count) noexcept {
        const uint32_t n = (enabled && positions)
                               ? ((count > kMaxSamplePositions) ? kMaxSamplePositions : count)
                               : 0u;
        bool changed = (sample_positions_enabled_ != enabled) || (sample_position_count_ != n);
        for (uint32_t i = 0u; i < n; ++i) {
            if (!(sample_positions_[i] == positions[i])) {
                sample_positions_[i] = positions[i];
                changed = true;
            }
        }
        if (changed) {
            sample_positions_enabled_ = enabled;
            sample_position_count_ = n;
            dirty_ |= kDirtySamplePositions;
        }
    }

    void set_multiview(uint32_t count, uint32_t mask) noexcept {
        if (multiview_count_ != count || multiview_mask_ != mask) {
            multiview_count_ = count;
            multiview_mask_ = mask;
            dirty_ |= kDirtyMultiview;
        }
    }

    void set_bindless_base(uint32_t set_idx, uint64_t gpu_va, uint8_t desc_size = 3u) noexcept {
        if (set_idx >= kMaxBindlessBases) return;
        const BindlessBaseBinding next{gpu_va, desc_size};
        if (!(bindless_bases_[set_idx] == next)) {
            bindless_bases_[set_idx] = next;
            bindless_dirty_ |= (1u << set_idx);
            dirty_ |= kDirtyBindlessBases;
        }
    }

    void set_visibility_mode(uint8_t mode, uint64_t offset) noexcept {
        const VisibilityQueryState next{mode, offset};
        if (!(visibility_ == next)) {
            visibility_ = next;
            dirty_ |= kDirtyVisibilityMode;
        }
    }

    void set_vertex_buffer(uint32_t slot, uint64_t gpu_va, uint64_t offset, uint32_t size) noexcept {
        if (slot >= kMaxBufferSlots) return;
        const BufferBinding next{gpu_va, offset, size};
        if (!(v_buffers_[slot] == next)) {
            v_buffers_[slot] = next;
            v_buf_dirty_ |= (1u << slot);
            dirty_ |= kDirtyVertexBuffers;
        }
    }

    void set_fragment_buffer(uint32_t slot, uint64_t gpu_va, uint64_t offset, uint32_t size) noexcept {
        if (slot >= kMaxBufferSlots) return;
        const BufferBinding next{gpu_va, offset, size};
        if (!(f_buffers_[slot] == next)) {
            f_buffers_[slot] = next;
            f_buf_dirty_ |= (1u << slot);
            dirty_ |= kDirtyFragmentBuffers;
        }
    }

    void set_vertex_texture(uint32_t slot, uint64_t tex_id) noexcept {
        if (slot >= kMaxTextureSlots) return;
        if (v_textures_[slot] != tex_id) {
            v_textures_[slot] = tex_id;
            v_tex_dirty_ |= (1u << slot);
            dirty_ |= kDirtyVertexTextures;
        }
    }

    void set_vertex_sampler(uint32_t slot, uint64_t sampler_id) noexcept {
        if (slot >= kMaxSamplerSlots) return;
        if (v_samplers_[slot] != sampler_id) {
            v_samplers_[slot] = sampler_id;
            v_samp_dirty_ |= (1u << slot);
            dirty_ |= kDirtySamplers;
        }
    }

    void set_fragment_texture(uint32_t slot, uint64_t tex_id) noexcept {
        if (slot >= kMaxTextureSlots) return;
        if (f_textures_[slot] != tex_id) {
            f_textures_[slot] = tex_id;
            f_tex_dirty_ |= (1u << slot);
            dirty_ |= kDirtyFragmentTextures;
        }
    }

    void set_fragment_sampler(uint32_t slot, uint64_t sampler_id) noexcept {
        if (slot >= kMaxSamplerSlots) return;
        if (f_samplers_[slot] != sampler_id) {
            f_samplers_[slot] = sampler_id;
            f_samp_dirty_ |= (1u << slot);
            dirty_ |= kDirtySamplers;
        }
    }

    /// Consumes and clears dirty masks at draw time, returning the snapshot of dirty groups.
    [[nodiscard]] uint32_t consume_dirty_groups(uint32_t* out_f_buf_mask = nullptr,
                                                uint32_t* out_f_tex_mask = nullptr,
                                                uint32_t* out_f_samp_mask = nullptr,
                                                uint32_t* out_bindless_mask = nullptr) noexcept {
        const uint32_t groups = dirty_;
        if (out_f_buf_mask) *out_f_buf_mask = f_buf_dirty_;
        if (out_f_tex_mask) *out_f_tex_mask = f_tex_dirty_;
        if (out_f_samp_mask) *out_f_samp_mask = f_samp_dirty_;
        if (out_bindless_mask) *out_bindless_mask = bindless_dirty_;
        dirty_ = 0;
        v_buf_dirty_ = 0;
        f_buf_dirty_ = 0;
        v_tex_dirty_ = 0;
        f_tex_dirty_ = 0;
        v_samp_dirty_ = 0;
        f_samp_dirty_ = 0;
        bindless_dirty_ = 0;
        return groups;
    }

    void reset() noexcept {
        dirty_ = 0u;
        v_buf_dirty_ = 0u;
        f_buf_dirty_ = 0u;
        v_tex_dirty_ = 0u;
        f_tex_dirty_ = 0u;
        v_samp_dirty_ = 0u;
        f_samp_dirty_ = 0u;
        bindless_dirty_ = 0u;
        pipeline_id_ = 0u;
        viewport_ = Viewport{};
        viewport_count_ = 1u;
        for (auto& v : viewports_) v = Viewport{};
        scissor_ = ScissorRect{};
        scissor_count_ = 1u;
        for (auto& sc : scissors_) sc = ScissorRect{};
        fill_mode_ = 0u;
        depth_bias_ = DepthBiasState{};
        sample_positions_enabled_ = false;
        sample_position_count_ = 0u;
        for (auto& sp : sample_positions_) sp = SamplePositionState{};
        multiview_count_ = 1u;
        multiview_mask_ = 0u;
        for (auto& bb : bindless_bases_) bb = BindlessBaseBinding{};
        visibility_ = VisibilityQueryState{};
        for (auto& b : v_buffers_) b = BufferBinding{};
        for (auto& b : f_buffers_) b = BufferBinding{};
        std::memset(v_textures_, 0, sizeof(v_textures_));
        std::memset(f_textures_, 0, sizeof(f_textures_));
        std::memset(v_samplers_, 0, sizeof(v_samplers_));
        std::memset(f_samplers_, 0, sizeof(f_samplers_));
    }

    [[nodiscard]] uint32_t peek_dirty_groups() const noexcept { return dirty_; }
    [[nodiscard]] uint64_t pipeline() const noexcept { return pipeline_id_; }
    [[nodiscard]] uint32_t viewport_count() const noexcept { return viewport_count_; }
    [[nodiscard]] const Viewport* viewports() const noexcept { return viewports_; }
    [[nodiscard]] uint32_t scissor_count() const noexcept { return scissor_count_; }
    [[nodiscard]] const ScissorRect* scissors() const noexcept { return scissors_; }
    [[nodiscard]] uint8_t fill_mode() const noexcept { return fill_mode_; }
    [[nodiscard]] const DepthBiasState& depth_bias() const noexcept { return depth_bias_; }
    [[nodiscard]] bool sample_positions_enabled() const noexcept { return sample_positions_enabled_; }
    [[nodiscard]] uint32_t sample_position_count() const noexcept { return sample_position_count_; }
    [[nodiscard]] const SamplePositionState* sample_positions() const noexcept { return sample_positions_; }
    [[nodiscard]] uint32_t multiview_count() const noexcept { return multiview_count_; }
    [[nodiscard]] uint32_t multiview_mask() const noexcept { return multiview_mask_; }
    [[nodiscard]] uint32_t peek_bindless_dirty_mask() const noexcept { return bindless_dirty_; }
    [[nodiscard]] const BindlessBaseBinding& bindless_base(uint32_t idx) const noexcept {
        return bindless_bases_[idx < kMaxBindlessBases ? idx : 0u];
    }
    [[nodiscard]] const VisibilityQueryState& visibility_state() const noexcept { return visibility_; }

private:
    uint32_t dirty_ = 0;
    uint32_t v_buf_dirty_ = 0;
    uint32_t f_buf_dirty_ = 0;
    uint32_t v_tex_dirty_ = 0;
    uint32_t f_tex_dirty_ = 0;
    uint32_t v_samp_dirty_ = 0;
    uint32_t f_samp_dirty_ = 0;
    uint32_t bindless_dirty_ = 0;

    uint64_t pipeline_id_ = 0;
    Viewport viewport_{};
    uint32_t viewport_count_ = 1u;
    Viewport viewports_[kMaxViewportSlots]{};
    ScissorRect scissor_{};
    uint32_t scissor_count_ = 1u;
    ScissorRect scissors_[kMaxScissorSlots]{};
    uint8_t fill_mode_ = 0u;
    DepthBiasState depth_bias_{};
    bool sample_positions_enabled_ = false;
    uint32_t sample_position_count_ = 0u;
    SamplePositionState sample_positions_[kMaxSamplePositions]{};
    uint32_t multiview_count_ = 1u;
    uint32_t multiview_mask_ = 0u;
    BindlessBaseBinding bindless_bases_[kMaxBindlessBases]{};
    VisibilityQueryState visibility_{};
    BufferBinding v_buffers_[kMaxBufferSlots]{};
    BufferBinding f_buffers_[kMaxBufferSlots]{};
    uint64_t v_textures_[kMaxTextureSlots]{};
    uint64_t f_textures_[kMaxTextureSlots]{};
    uint64_t v_samplers_[kMaxSamplerSlots]{};
    uint64_t f_samplers_[kMaxSamplerSlots]{};
};

} // namespace snapmetal
