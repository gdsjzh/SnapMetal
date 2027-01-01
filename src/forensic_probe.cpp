#include "snapmetal/forensic_probe.hpp"
#include "snapmetal/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace snapmetal::runtime {

namespace {

constexpr size_t kMaxRowLen = 94u;

std::string clip_row(const std::string& s) {
    if (s.size() <= kMaxRowLen) return s;
    return s.substr(0u, kMaxRowLen);
}

float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16u;
    const uint32_t exp = (h >> 10u) & 0x1fu;
    const uint32_t frac = h & 0x3ffu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            float v = static_cast<float>(frac) * (1.0f / 16777216.0f);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (frac << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (frac << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4u);
    return out;
}

const char* topo_tag(uint8_t t) noexcept {
    switch (static_cast<a750::PrimitiveTopology>(t)) {
    case a750::PrimitiveTopology::PointList: return "PT";
    case a750::PrimitiveTopology::LineList: return "LL";
    case a750::PrimitiveTopology::LineStrip: return "LS";
    case a750::PrimitiveTopology::TriangleList: return "TL";
    case a750::PrimitiveTopology::TriangleFan: return "TF";
    case a750::PrimitiveTopology::TriangleStrip: return "TS";
    default: return "??";
    }
}

const char* cull_tag(uint8_t c) noexcept {
    switch (static_cast<a750::CullMode>(c)) {
    case a750::CullMode::None: return "N";
    case a750::CullMode::Front: return "F";
    case a750::CullMode::Back: return "B";
    default: return "?";
    }
}

const char* load_tag(uint32_t l) noexcept {
    switch (static_cast<gmem::LoadAction>(l)) {
    case gmem::LoadAction::DontCare: return "X";
    case gmem::LoadAction::Load: return "L";
    case gmem::LoadAction::Clear: return "C";
    default: return "?";
    }
}

const char* vfmt_tag(a750::VertexFormat vf) noexcept {
    switch (vf) {
    case a750::VertexFormat::Float1: return "f1";
    case a750::VertexFormat::Float2: return "f2";
    case a750::VertexFormat::Float3: return "f3";
    case a750::VertexFormat::Float4: return "f4";
    case a750::VertexFormat::Half1: return "h1";
    case a750::VertexFormat::Half2: return "h2";
    case a750::VertexFormat::Half3: return "h3";
    case a750::VertexFormat::Half4: return "h4";
    case a750::VertexFormat::UChar4Norm: return "ub4n";
    case a750::VertexFormat::UChar4NormBgra: return "bgra";
    case a750::VertexFormat::UChar4: return "ub4";
    case a750::VertexFormat::UShort2Norm: return "us2n";
    case a750::VertexFormat::UShort4Norm: return "us4n";
    case a750::VertexFormat::Short2Norm: return "s2n";
    case a750::VertexFormat::Short4Norm: return "s4n";
    case a750::VertexFormat::UShort2: return "us2";
    case a750::VertexFormat::UShort4: return "us4";
    case a750::VertexFormat::Short2: return "s2";
    case a750::VertexFormat::Short4: return "s4";
    case a750::VertexFormat::UInt1: return "u1";
    case a750::VertexFormat::UInt2: return "u2";
    case a750::VertexFormat::Int1: return "i1";
    case a750::VertexFormat::Int2: return "i2";
    default: return "vf";
    }
}

std::string fourcc_str(uint32_t fcc) {
    if (fcc == 0u) return "-";
    char b[5]{};
    for (int i = 0; i < 4; ++i) {
        const unsigned char c = static_cast<unsigned char>((fcc >> (24 - i * 8)) & 0xffu);
        b[i] = (c >= 0x20u && c <= 0x7eu) ? static_cast<char>(c) : '?';
    }
    return std::string(b);
}

std::string shorten_shader_name(const std::string& name, size_t max_len) {
    std::string s = name;
    auto erase_all = [&](const char* tok) {
        const size_t n = std::strlen(tok);
        size_t pos = 0;
        while ((pos = s.find(tok, pos)) != std::string::npos) {
            s.erase(pos, n);
        }
    };
    erase_all("_lph_cph");
    erase_all("_lph_spc");
    erase_all("_lph");
    erase_all("background_");
    if (s.size() > max_len) s.resize(max_len);
    return s;
}

std::string format_fc_list(const std::vector<compiler::FunctionConstantOverride>& fcs) {
    std::string out;
    uint32_t shown = 0u;
    for (const auto& fc : fcs) {
        uint64_t val = 0ull;
        const size_t n = std::min<size_t>(fc.bytes.size(), 8u);
        for (size_t i = 0u; i < n; ++i) {
            val |= static_cast<uint64_t>(fc.bytes[i]) << (i * 8u);
        }
        if (val == 0ull) continue;
        if (!out.empty()) out += ',';
        char buf[48]{};
        if (!fc.by_index && !fc.name.empty()) {
            const std::string tag = fc.name.size() > 10u ? fc.name.substr(0u, 10u) : fc.name;
            if (val <= 0xffffull) {
                std::snprintf(buf, sizeof(buf), "%s=%llu", tag.c_str(),
                              static_cast<unsigned long long>(val));
            } else {
                std::snprintf(buf, sizeof(buf), "%s=0x%llx", tag.c_str(),
                              static_cast<unsigned long long>(val & 0xffffffffull));
            }
        } else if (val <= 0xffffull) {
            std::snprintf(buf, sizeof(buf), "%u:%llu", fc.index,
                          static_cast<unsigned long long>(val));
        } else {
            std::snprintf(buf, sizeof(buf), "%u:0x%llx", fc.index,
                          static_cast<unsigned long long>(val & 0xffffffffull));
        }
        out += buf;
        if (++shown >= 5u) break;
    }
    return out.empty() ? std::string("0") : out;
}

char level_glyph(float v) noexcept {
    static constexpr char kRamp[] = ".:-=+*#@";
    if (!(v > 0.001f)) return '.';
    const int idx = std::clamp(static_cast<int>(v * 7.99f), 1, 7);
    return kRamp[idx];
}

// Reads a single pixel intensity [0..1] + packed raw 32-bit sample safely.
bool sample_linear_pixel(const uint8_t* base,
                         size_t limit,
                         size_t pitch,
                         gmem::PixelFormat fmt,
                         uint32_t x,
                         uint32_t y,
                         float* out_intensity,
                         uint32_t* out_raw) noexcept {
    const uint32_t bpp = gmem::pixel_format_cpp(fmt);
    if (bpp == 0u || !base) return false;
    const size_t off = static_cast<size_t>(y) * pitch + static_cast<size_t>(x) * bpp;
    if (off + bpp > limit) return false;

    if (bpp == 1u) {
        const uint8_t v = base[off];
        *out_raw = v;
        *out_intensity = static_cast<float>(v) / 255.0f;
        return true;
    }
    if (bpp == 2u) {
        uint16_t raw = 0u;
        std::memcpy(&raw, base + off, 2u);
        *out_raw = raw;
        if (fmt == gmem::PixelFormat::R16Float) {
            *out_intensity = std::clamp(std::fabs(fp16_to_f32(raw)), 0.0f, 1.0f);
        } else if (fmt == gmem::PixelFormat::RG8Unorm) {
            const uint8_t r = static_cast<uint8_t>(raw & 0xffu);
            const uint8_t g = static_cast<uint8_t>((raw >> 8u) & 0xffu);
            *out_intensity = static_cast<float>(std::max(r, g)) / 255.0f;
        } else {
            *out_intensity = raw ? 1.0f : 0.0f;
        }
        return true;
    }
    if (bpp == 4u) {
        uint32_t raw = 0u;
        std::memcpy(&raw, base + off, 4u);
        *out_raw = raw;
        if (fmt == gmem::PixelFormat::BGR10XR || fmt == gmem::PixelFormat::RGB10A2Unorm) {
            const uint32_t c0 = raw & 0x3ffu;
            const uint32_t c1 = (raw >> 10u) & 0x3ffu;
            const uint32_t c2 = (raw >> 20u) & 0x3ffu;
            if (fmt == gmem::PixelFormat::BGR10XR) {
                // XR10 bias=384, range 0..1 maps to 384..894; treat raw==0 as empty.
                if (raw == 0u) {
                    *out_intensity = 0.0f;
                } else {
                    auto xr = [](uint32_t u) -> float {
                        return std::clamp((static_cast<float>(u) - 384.0f) / 510.0f, 0.0f, 1.0f);
                    };
                    const float m = std::max({xr(c0), xr(c1), xr(c2)});
                    *out_intensity = (m > 0.001f) ? m : 0.15f;
                }
            } else {
                *out_intensity = static_cast<float>(std::max({c0, c1, c2})) / 1023.0f;
            }
        } else if (fmt == gmem::PixelFormat::R32Float) {
            float fv = 0.0f;
            std::memcpy(&fv, &raw, 4u);
            *out_intensity = std::clamp(std::fabs(fv), 0.0f, 1.0f);
        } else {
            const uint8_t b0 = static_cast<uint8_t>(raw & 0xffu);
            const uint8_t b1 = static_cast<uint8_t>((raw >> 8u) & 0xffu);
            const uint8_t b2 = static_cast<uint8_t>((raw >> 16u) & 0xffu);
            const uint8_t b3 = static_cast<uint8_t>((raw >> 24u) & 0xffu);
            // Measure max RGB (or alpha if RGB==0 && alpha>0) so transparent black is '.'
            // while opaque black still registers subtly as ':' when alpha>0!
            const uint8_t mrgb = std::max({b0, b1, b2});
            if (mrgb > 0u) {
                *out_intensity = static_cast<float>(mrgb) / 255.0f;
            } else if (b3 > 0u) {
                *out_intensity = 0.13f; // opaque black (non-zero alpha)
            } else {
                *out_intensity = 0.0f;
            }
        }
        return true;
    }
    if (bpp == 8u) {
        uint16_t h[4]{};
        std::memcpy(h, base + off, 8u);
        *out_raw = static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[3]) << 16u);
        if (fmt == gmem::PixelFormat::RGBA16Float) {
            const float mr = std::max({std::fabs(fp16_to_f32(h[0])), std::fabs(fp16_to_f32(h[1])),
                                       std::fabs(fp16_to_f32(h[2]))});
            const float ma = std::fabs(fp16_to_f32(h[3]));
            *out_intensity = (mr > 0.001f) ? std::clamp(mr, 0.0f, 1.0f)
                                           : ((ma > 0.001f) ? 0.13f : 0.0f);
        } else {
            const uint16_t m = std::max({h[0], h[1], h[2], h[3]});
            *out_intensity = static_cast<float>(m) / 65535.0f;
        }
        return true;
    }
    if (bpp == 16u) {
        float f[4]{};
        std::memcpy(f, base + off, 16u);
        uint32_t r0 = 0u;
        std::memcpy(&r0, &f[0], 4u);
        *out_raw = r0;
        const float m = std::max({std::fabs(f[0]), std::fabs(f[1]), std::fabs(f[2]), std::fabs(f[3])});
        *out_intensity = std::clamp(m, 0.0f, 1.0f);
        return true;
    }
    return false;
}

} // namespace

ProbePixelSummary probe_texture_region(const SnapTexture& tex,
                                       uint32_t rx,
                                       uint32_t ry,
                                       uint32_t rw,
                                       uint32_t rh,
                                       uint32_t mip_level) noexcept {
    ProbePixelSummary out{};
    out.width = tex.mip_width(mip_level);
    out.height = tex.mip_height(mip_level);
    out.mtl_fmt = tex.desc.pixel_format;
    out.bpr = tex.mip_pitch(mip_level);
    out.plane = tex.iosurface_plane;
    out.planes = tex.iosurface_plane_count;
    out.fourcc = tex.iosurface_4cc;
    out.swizzle = tex.desc.swizzle_packed;
    out.mips = tex.desc.mip_levels;

    if (tex.desc.pixel_format == 252u || tex.desc.pixel_format == 253u ||
        tex.desc.pixel_format == 260u) {
        out.is_tiled = true;
        return out;
    }
    const auto* base = static_cast<const uint8_t*>(tex.cpu_base());
    const size_t limit = tex.backing_bytes();
    const uint64_t mip_off = tex.mip_offset(mip_level, 0u);
    if (!base || limit == 0u || mip_off >= limit || out.width == 0u || out.height == 0u ||
        out.bpr == 0u) {
        return out;
    }
    const uint8_t* mptr = base + mip_off;
    const size_t mlim = limit - static_cast<size_t>(mip_off);

    if (rx >= out.width || ry >= out.height || rw == 0u || rh == 0u) return out;
    const uint32_t cw = std::min(rw, out.width - rx);
    const uint32_t ch = std::min(rh, out.height - ry);

    size_t gpos = 0u;
    for (uint32_t row = 0u; row < 4u; ++row) {
        if (row > 0u) out.grid[gpos++] = '/';
        const uint32_t py = ry + ((2u * row + 1u) * ch) / 8u;
        for (uint32_t col = 0u; col < 8u; ++col) {
            const uint32_t px = rx + ((2u * col + 1u) * cw) / 16u;
            float inten = 0.0f;
            uint32_t raw = 0u;
            if (sample_linear_pixel(mptr, mlim, out.bpr, tex.snap_format, px, py, &inten, &raw)) {
                out.grid[gpos++] = level_glyph(inten);
                const bool nz = (inten > 0.001f);
                if (nz) {
                    if (row < 2u) ++out.top_nz;
                    else ++out.bot_nz;
                }
                if (row == 0u && col == 4u) out.p_top = raw;
                if (row == 2u && col == 4u) out.p_ctr = raw;
                if (row == 3u && col == 4u) out.p_bot = raw;
            } else {
                out.grid[gpos++] = '?';
            }
        }
    }
    out.grid[gpos] = '\0';
    out.valid = true;
    return out;
}

ProbePixelSummary probe_texture_grid(const SnapTexture& tex, uint32_t mip_level) noexcept {
    return probe_texture_region(tex, 0u, 0u, tex.mip_width(mip_level), tex.mip_height(mip_level),
                                mip_level);
}

std::string probe_hex_bytes(const void* ptr, size_t avail, size_t max_bytes) noexcept {
    if (!ptr || avail == 0u || max_bytes == 0u) return "-";
    const auto* p = static_cast<const uint8_t*>(ptr);
    const size_t n = std::min(avail, max_bytes);
    std::string out;
    out.reserve(n * 2u);
    static constexpr char kHex[] = "0123456789abcdef";
    for (size_t i = 0u; i < n; ++i) {
        out.push_back(kHex[(p[i] >> 4u) & 0xfu]);
        out.push_back(kHex[p[i] & 0xfu]);
    }
    return out;
}

void probe_decode_vertices(const void* vb_ptr,
                           size_t vb_avail,
                           uint32_t stride,
                           a750::VertexFormat pos_fmt,
                           uint32_t attr_off,
                           uint32_t count,
                           int32_t base_vertex,
                           std::string* out_summary,
                           std::string* out_hex) noexcept {
    if (out_summary) out_summary->clear();
    if (out_hex) out_hex->clear();
    if (!vb_ptr || vb_avail == 0u) return;

    const auto* base = static_cast<const uint8_t*>(vb_ptr);
    if (out_hex) {
        *out_hex = probe_hex_bytes(base, vb_avail, 20u);
    }
    if (!out_summary || stride == 0u) return;

    auto read_xy = [&](const uint8_t* p, size_t rem, float* x, float* y) -> bool {
        switch (pos_fmt) {
        case a750::VertexFormat::Float2:
        case a750::VertexFormat::Float3:
        case a750::VertexFormat::Float4:
            if (rem < 8u) return false;
            std::memcpy(x, p, 4u);
            std::memcpy(y, p + 4u, 4u);
            return true;
        case a750::VertexFormat::Half2:
        case a750::VertexFormat::Half3:
        case a750::VertexFormat::Half4: {
            if (rem < 4u) return false;
            uint16_t h0 = 0, h1 = 0;
            std::memcpy(&h0, p, 2u);
            std::memcpy(&h1, p + 2u, 2u);
            *x = fp16_to_f32(h0);
            *y = fp16_to_f32(h1);
            return true;
        }
        case a750::VertexFormat::Short2:
        case a750::VertexFormat::Short4: {
            if (rem < 4u) return false;
            int16_t s0 = 0, s1 = 0;
            std::memcpy(&s0, p, 2u);
            std::memcpy(&s1, p + 2u, 2u);
            *x = static_cast<float>(s0);
            *y = static_cast<float>(s1);
            return true;
        }
        case a750::VertexFormat::Short2Norm:
        case a750::VertexFormat::Short4Norm: {
            if (rem < 4u) return false;
            int16_t s0 = 0, s1 = 0;
            std::memcpy(&s0, p, 2u);
            std::memcpy(&s1, p + 2u, 2u);
            *x = std::max(-1.0f, static_cast<float>(s0) / 32767.0f);
            *y = std::max(-1.0f, static_cast<float>(s1) / 32767.0f);
            return true;
        }
        case a750::VertexFormat::UShort2:
        case a750::VertexFormat::UShort4: {
            if (rem < 4u) return false;
            uint16_t u0 = 0, u1 = 0;
            std::memcpy(&u0, p, 2u);
            std::memcpy(&u1, p + 2u, 2u);
            *x = static_cast<float>(u0);
            *y = static_cast<float>(u1);
            return true;
        }
        case a750::VertexFormat::UShort2Norm:
        case a750::VertexFormat::UShort4Norm: {
            if (rem < 4u) return false;
            uint16_t u0 = 0, u1 = 0;
            std::memcpy(&u0, p, 2u);
            std::memcpy(&u1, p + 2u, 2u);
            *x = static_cast<float>(u0) / 65535.0f;
            *y = static_cast<float>(u1) / 65535.0f;
            return true;
        }
        default:
            return false;
        }
    };

    const uint32_t max_v = std::min<uint32_t>(count, 48u);
    float min_x = 1e30f, max_x = -1e30f, min_y = 1e30f, max_y = -1e30f;
    uint32_t valid_v = 0u;
    std::string pts;
    for (uint32_t i = 0u; i < max_v; ++i) {
        const int64_t vi = static_cast<int64_t>(i) + base_vertex;
        if (vi < 0) continue;
        const size_t off = static_cast<size_t>(vi) * stride + attr_off;
        if (off >= vb_avail) break;
        float vx = 0.0f, vy = 0.0f;
        if (!read_xy(base + off, vb_avail - off, &vx, &vy)) break;
        if (std::isfinite(vx) && std::isfinite(vy)) {
            min_x = std::min(min_x, vx);
            max_x = std::max(max_x, vx);
            min_y = std::min(min_y, vy);
            max_y = std::max(max_y, vy);
            if (valid_v < 4u) {
                char pb[32]{};
                std::snprintf(pb, sizeof(pb), "%s(%.2g,%.2g)", valid_v ? "," : "", vx, vy);
                pts += pb;
            }
            ++valid_v;
        }
    }
    if (valid_v > 0u) {
        char buf[96]{};
        std::snprintf(buf, sizeof(buf), "%s@%u/%u bb=[%.2g..%.2g,%.2g..%.2g] %s",
                      vfmt_tag(pos_fmt), attr_off, stride, min_x, max_x, min_y, max_y,
                      pts.c_str());
        *out_summary = buf;
    }
}

void ForensicProbe::record_pixel_format(uint32_t mtl_fmt, uint8_t usage_bit) noexcept {
    if (!detailed_hist_enabled_.load(std::memory_order_relaxed)) return;
    std::lock_guard<std::mutex> lock(mu_);
    auto& e = fmt_hist_[mtl_fmt];
    ++e.first;
    e.second |= usage_bit;
}

void ForensicProbe::record_iosurface_info(uint32_t fourcc,
                                          uint32_t planes,
                                          uint32_t plane,
                                          uint32_t mtl_fmt,
                                          uint32_t w,
                                          uint32_t h,
                                          uint32_t bpr,
                                          size_t alloc_sz) noexcept {
    if (!detailed_hist_enabled_.load(std::memory_order_relaxed)) return;
    char key[96]{};
    std::snprintf(key, sizeof(key), "%s p=%u/%u f=%u %ux%u bpr=%u sz=%zuK",
                  fourcc_str(fourcc).c_str(), plane, planes, mtl_fmt, w, h, bpr,
                  alloc_sz / 1024u);
    std::lock_guard<std::mutex> lock(mu_);
    if (iosurf_hist_.size() < 64u || iosurf_hist_.count(key)) {
        ++iosurf_hist_[key];
    }
}

void ForensicProbe::record_vertex_format(uint32_t mtl_vtx_fmt) noexcept {
    if (!detailed_hist_enabled_.load(std::memory_order_relaxed)) return;
    std::lock_guard<std::mutex> lock(mu_);
    ++vtx_fmt_hist_[mtl_vtx_fmt];
}

void ForensicProbe::record_blend_state(const a750::ColorBlendState& bl) noexcept {
    if (!detailed_hist_enabled_.load(std::memory_order_relaxed)) return;
    char key[64]{};
    std::snprintf(key, sizeof(key), "e%u:%u/%u/%u,%u/%u/%u w%x",
                  bl.blend_enable ? 1u : 0u, static_cast<unsigned>(bl.src_rgb),
                  static_cast<unsigned>(bl.dst_rgb), static_cast<unsigned>(bl.op_rgb),
                  static_cast<unsigned>(bl.src_alpha), static_cast<unsigned>(bl.dst_alpha),
                  static_cast<unsigned>(bl.op_alpha), static_cast<unsigned>(bl.write_mask));
    std::lock_guard<std::mutex> lock(mu_);
    if (blend_hist_.size() < 48u || blend_hist_.count(key)) {
        ++blend_hist_[key];
    }
}

void ForensicProbe::record_unrecognized_selector(const char* sel) noexcept {
    hit(ApiHitKind::UnrecognizedSelector);
    if (!sel || !*sel) return;
    std::lock_guard<std::mutex> lock(mu_);
    if (unrec_sel_hist_.size() < 24u || unrec_sel_hist_.count(sel)) {
        ++unrec_sel_hist_[sel];
    }
}

void ForensicProbe::record_render_pipeline(
    const SnapRenderPipeline& pipe,
    const std::vector<compiler::FunctionConstantOverride>& vs_fc,
    const std::vector<compiler::FunctionConstantOverride>& fs_fc,
    uint32_t depth_fmt) noexcept {
    ProbePipeEntry e{};
    e.pipe_id = pipe.pipe_id;
    e.is_compute = false;
    e.vs_name = pipe.vs.name;
    e.fs_name = pipe.fs.name;
    e.fc_summary = format_fc_list(fs_fc);
    if (e.fc_summary == "0" && !vs_fc.empty()) {
        const std::string vfc = format_fc_list(vs_fc);
        if (vfc != "0") e.fc_summary = "v(" + vfc + ")";
    }
    e.rt0_fmt = pipe.color_formats[0];
    e.mrt_count = pipe.color_target_count;
    e.depth_fmt = depth_fmt;
    const auto& b0 = pipe.color_blends[0];
    e.blend_en = b0.blend_enable;
    e.src_rgb = static_cast<uint8_t>(b0.src_rgb);
    e.dst_rgb = static_cast<uint8_t>(b0.dst_rgb);
    e.op_rgb = static_cast<uint8_t>(b0.op_rgb);
    e.src_a = static_cast<uint8_t>(b0.src_alpha);
    e.dst_a = static_cast<uint8_t>(b0.dst_alpha);
    e.op_a = static_cast<uint8_t>(b0.op_alpha);
    e.write_mask = b0.write_mask;
    for (size_t i = 0u; i < pipe.owned_attrs.size() && i < 4u; ++i) {
        if (i > 0u) e.va_summary += ',';
        e.va_summary += vfmt_tag(pipe.owned_attrs[i].format);
        if (pipe.owned_attrs[i].instanced) e.va_summary += 'i';
    }
    e.vs_insns = static_cast<uint32_t>(pipe.vs.code.size());
    e.fs_insns = static_cast<uint32_t>(pipe.fs.code.size());
    e.full_regs = pipe.fs.full_reg_footprint;
    e.half_regs = pipe.fs.half_reg_footprint;
    e.tex_count = pipe.fs.tex_count;
    e.uses_kill = pipe.fs.uses_kill;
    e.fb_fetch_mask = pipe.fs.fb_fetch_mask;

    record_blend_state(b0);
    std::lock_guard<std::mutex> lock(mu_);
    if (pipes_.size() < 256u) {
        pipes_[pipe.pipe_id] = std::move(e);
    }
}

void ForensicProbe::record_compute_pipeline(const SnapComputePipeline& pipe) noexcept {
    ProbePipeEntry e{};
    e.pipe_id = pipe.pipe_id;
    e.is_compute = true;
    e.fs_name = pipe.cs.name;
    e.fs_insns = static_cast<uint32_t>(pipe.cs.code.size());
    e.full_regs = pipe.cs.full_reg_footprint;
    e.half_regs = pipe.cs.half_reg_footprint;
    e.tex_count = pipe.cs.tex_count;
    std::lock_guard<std::mutex> lock(mu_);
    if (pipes_.size() < 256u) {
        pipes_[pipe.pipe_id] = std::move(e);
    }
}

void ForensicProbe::count_pipeline_draw(uint32_t pipe_id) noexcept {
    if (pipe_id < kMaxFastPipeCounters) {
        pipe_draw_counts_[pipe_id].fetch_add(1u, std::memory_order_relaxed);
        return;
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (auto it = pipes_.find(pipe_id); it != pipes_.end()) {
        ++it->second.draw_count;
    }
}

bool ForensicProbe::should_start_capture(uint64_t commit_seq) noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    const auto now = std::chrono::steady_clock::now();
    // Always capture early frames (Lock Screen!) and then 1 snapshot every 8.0 seconds.
    const bool early = (captured_frames_.load(std::memory_order_relaxed) < 2u &&
                        (commit_seq == 0u || commit_seq == 6u));
    const bool due = (last_capture_at_.time_since_epoch().count() == 0) ||
                     ((now - last_capture_at_) >= std::chrono::milliseconds(8000));
    if (!early && !due) return false;
    last_capture_at_ = now;
    return true;
}

void ForensicProbe::finalize_frame_capture(ForensicFrameCapture&& cap) noexcept {
    if (cap.passes.empty() && cap.draws.empty() && cap.blits.empty()) return;

    // Build Page 1 (Pass/Draw/Blit Timeline), Page 2 (Pixel Grids & Silhouettes), Page 3 (Geom).
    std::vector<std::string> p1;
    std::vector<std::string> p2;
    std::vector<std::string> p3;

    {
        char hdr[96]{};
        std::snprintf(hdr, sizeof(hdr), "P1 FRAME c=%llu passes=%zu draws=%zu blits=%zu texs=%zu",
                      static_cast<unsigned long long>(cap.commit_seq), cap.passes.size(),
                      cap.draws.size(), cap.blits.size(), cap.bound_textures.size());
        p1.push_back(clip_row(hdr));
    }
    // Emit passes + draws grouped in submission order (up to 41 rows).
    size_t next_draw = 0u;
    for (const auto& ps : cap.passes) {
        if (p1.size() >= kRowsPerPage) break;
        char row[96]{};
        std::snprintf(row, sizeof(row),
                      "P1 R%02u %ux%u f=%u m=%u ld=%s z=%u/%s s=%u/%s clr=%02x%02x%02x%02x",
                      ps.pass_idx, ps.width, ps.height, ps.rt0_mtl_fmt, ps.mrt_count,
                      load_tag(ps.load_act), ps.depth_fmt, load_tag(ps.depth_load),
                      ps.stencil_fmt, load_tag(ps.stencil_load), ps.clear_rgba8[0],
                      ps.clear_rgba8[1], ps.clear_rgba8[2], ps.clear_rgba8[3]);
        p1.push_back(clip_row(row));
        uint32_t draws_in_pass = 0u;
        while (next_draw < cap.draws.size() && cap.draws[next_draw].pass_idx == ps.pass_idx) {
            const auto& d = cap.draws[next_draw++];
            if (p1.size() >= kRowsPerPage) break;
            if (draws_in_pass >= 10u && d.count <= 6u && !d.st_test && !d.z_test) continue;
            ++draws_in_pass;
            char dr[128]{};
            const char* ix = d.indexed ? (d.index_u32 ? "i32" : "i16") : "v";
            const bool sub_sc = (d.sc_x != 0u || d.sc_y != 0u || d.sc_w != ps.width ||
                                 d.sc_h != ps.height);
            const bool sub_vp = (d.vp_x != 0 || d.vp_y != 0 ||
                                 d.vp_w != static_cast<int32_t>(ps.width) ||
                                 d.vp_h != static_cast<int32_t>(ps.height));
            char scs[36]{};
            if (sub_sc) {
                std::snprintf(scs, sizeof(scs), " sc=%u,%u,%u,%u", d.sc_x, d.sc_y, d.sc_w, d.sc_h);
            } else if (sub_vp) {
                std::snprintf(scs, sizeof(scs), " vp=%d,%d,%d,%d", d.vp_x, d.vp_y, d.vp_w, d.vp_h);
            }
            std::snprintf(dr, sizeof(dr),
                          "P1 D%02u P%u %.10s %s %sx%u n%u bv%d cu=%s/%s ds=%u%u/%u:%x ft=%x%s",
                          d.draw_idx, d.pipe_id, shorten_shader_name(d.fs_name, 10u).c_str(),
                          topo_tag(d.topo), ix, d.count, d.inst, d.base_vertex, cull_tag(d.cull),
                          d.front_face ? "CW" : "CC", d.z_test ? 1u : 0u, d.z_write ? 1u : 0u,
                          d.st_test ? 1u : 0u, static_cast<unsigned>(d.st_ref), d.fst_mask, scs);
            p1.push_back(clip_row(dr));
        }
    }
    for (const auto& bl : cap.blits) {
        if (p1.size() >= kRowsPerPage) break;
        char br[96]{};
        std::snprintf(br, sizeof(br),
                      "P1 BL %s %ux%u@%u(%u,%u)->%ux%u@%u(%u,%u) %ux%u lv%u->%u",
                      bl.kind.c_str(), bl.sw, bl.sh, bl.sfmt, bl.sx, bl.sy, bl.dw, bl.dh, bl.dfmt,
                      bl.dx, bl.dy, bl.w, bl.h, bl.sl, bl.dl);
        p1.push_back(clip_row(br));
    }

    // Page 2: Pixel-level grids + 8x4 ASCII silhouettes of RTs (incl. scanout zones) + bound TXs.
    {
        char hdr[96]{};
        std::snprintf(hdr, sizeof(hdr), "P2 PIXELS c=%llu rts=%zu txs=%zu (8x4 top/bot nz)",
                      static_cast<unsigned long long>(cap.commit_seq), cap.passes.size(),
                      cap.bound_textures.size());
        p2.push_back(clip_row(hdr));
    }
    std::unordered_map<uint64_t, bool> probed_rt;
    std::shared_ptr<SnapTexture> scanout_tex;
    for (const auto& ps : cap.passes) {
        if (!ps.rt0_tex || p2.size() >= 22u) continue;
        const uint64_t k = reinterpret_cast<uintptr_t>(ps.rt0_tex.get());
        if (ps.width >= 1000u && ps.height >= 2000u && !scanout_tex) {
            scanout_tex = ps.rt0_tex;
        }
        if (probed_rt.count(k)) continue;
        probed_rt[k] = true;
        const ProbePixelSummary g = probe_texture_grid(*ps.rt0_tex);
        char row[128]{};
        if (g.valid) {
            std::snprintf(row, sizeof(row), "P2 RT%02u %ux%u f%u nz%u/%u [%s] %06x",
                          ps.pass_idx, g.width, g.height, g.mtl_fmt, g.top_nz, g.bot_nz, g.grid,
                          g.p_ctr & 0xffffffu);
        } else {
            std::snprintf(row, sizeof(row), "P2 RT%02u %ux%u f%u %s", ps.pass_idx, ps.width,
                          ps.height, ps.rt0_mtl_fmt, g.is_tiled ? "TILE3" : "UNREADABLE");
        }
        p2.push_back(clip_row(row));
    }
    if (scanout_tex && p2.size() + 5u <= kRowsPerPage) {
        struct Zone {
            const char* name;
            uint32_t x, y, w, h;
        };
        const uint32_t sw = scanout_tex->desc.width;
        const uint32_t sh = scanout_tex->desc.height;
        const Zone zones[5] = {
            {"Z-CLK", sw / 6u, sh * 10u / 100u, sw * 2u / 3u, sh * 20u / 100u},
            {"Z-WDG", sw / 16u, sh * 8u / 100u, sw * 7u / 8u, sh * 22u / 100u},
            {"Z-IC1", sw / 16u, sh * 32u / 100u, sw * 7u / 8u, sh * 10u / 100u},
            {"Z-IC2", sw / 16u, sh * 45u / 100u, sw * 7u / 8u, sh * 10u / 100u},
            {"Z-DCK", sw / 16u, sh * 84u / 100u, sw * 7u / 8u, sh * 10u / 100u},
        };
        for (const auto& z : zones) {
            if (p2.size() >= kRowsPerPage) break;
            const ProbePixelSummary g = probe_texture_region(*scanout_tex, z.x, z.y, z.w, z.h);
            if (!g.valid) continue;
            char row[128]{};
            std::snprintf(row, sizeof(row), "P2 %s nz%u/%u [%s] t=%06x b=%06x", z.name,
                          g.top_nz, g.bot_nz, g.grid, g.p_top & 0xffffffu, g.p_bot & 0xffffffu);
            p2.push_back(clip_row(row));
        }
    }
    for (const auto& tr : cap.bound_textures) {
        if (!tr.tex || p2.size() >= kRowsPerPage) break;
        const ProbePixelSummary g = probe_texture_grid(*tr.tex);
        char row[128]{};
        if (g.valid) {
            std::snprintf(row, sizeof(row),
                          "P2 TX%u %ux%u f%u p%u/%u %.4s nz%u/%u [%s]", tr.slot, g.width,
                          g.height, g.mtl_fmt, g.plane, g.planes, fourcc_str(g.fourcc).c_str(),
                          g.top_nz, g.bot_nz, g.grid);
        } else {
            std::snprintf(row, sizeof(row), "P2 TX%u %ux%u f%u p%u/%u %s", tr.slot,
                          tr.tex->desc.width, tr.tex->desc.height, tr.tex->desc.pixel_format,
                          tr.tex->iosurface_plane, tr.tex->iosurface_plane_count,
                          g.is_tiled ? "TILE3" : "UNREAD");
        }
        p2.push_back(clip_row(row));
    }

    // Page 3: Geometry, Index, Vertex & Uniform raw dumps for interesting draws.
    {
        char hdr[96]{};
        std::snprintf(hdr, sizeof(hdr), "P3 GEOM c=%llu dumps=%u (idx/vb/ubo)",
                      static_cast<unsigned long long>(cap.commit_seq), cap.geom_dumps);
        p3.push_back(clip_row(hdr));
    }
    for (const auto& d : cap.draws) {
        if (!d.has_geom_dump || p3.size() >= kRowsPerPage) continue;
        if (d.indexed && !d.indices_sample.empty()) {
            std::string ix = "P3 D" + std::to_string(d.draw_idx) + " P" +
                             std::to_string(d.pipe_id) + " " + topo_tag(d.topo) + " x" +
                             std::to_string(d.count) + (d.has_restart_idx ? " RST" : "") + " [";
            for (size_t i = 0u; i < d.indices_sample.size(); ++i) {
                if (i > 0u) ix += ',';
                ix += std::to_string(d.indices_sample[i]);
            }
            ix += ']';
            p3.push_back(clip_row(ix));
        }
        if (p3.size() < kRowsPerPage && !d.vb_summary.empty()) {
            p3.push_back(clip_row("P3 D" + std::to_string(d.draw_idx) + " VB " + d.vb_summary));
        }
        if (p3.size() < kRowsPerPage && (!d.vb_hex.empty() || !d.fs_ubo_hex.empty())) {
            p3.push_back(clip_row("P3 D" + std::to_string(d.draw_idx) + " H vb=" + d.vb_hex +
                                  " fu=" + d.fs_ubo_hex));
        }
    }

    std::lock_guard<std::mutex> lock(mu_);
    // Prefer richer frames (more draws/passes), always update after 8s so new screens appear.
    cached_page1_frame_ = std::move(p1);
    cached_page2_pixels_ = std::move(p2);
    cached_page3_geom_ = std::move(p3);
    last_cap_draws_ = static_cast<uint32_t>(cap.draws.size());
    last_cap_passes_ = static_cast<uint32_t>(cap.passes.size());
    last_capture_at_ = std::chrono::steady_clock::now();
    captured_frames_.fetch_add(1u, std::memory_order_relaxed);
}

void ForensicProbe::render_specific_page(
    uint32_t page,
    std::array<std::string, kRowsPerPage>* out_rows,
    const std::vector<std::string>& error_rows,
    const std::array<std::string, 6>& summary_rows,
    const std::array<std::string, 16>& commit_rows) const noexcept {
    if (!out_rows) return;
    for (auto& r : *out_rows) r.clear();

    size_t cur = 0u;
    auto push = [&](const std::string& s) {
        if (cur < kRowsPerPage) (*out_rows)[cur++] = clip_row(s);
    };

    const uint32_t pg = page % kNumPages;
    std::lock_guard<std::mutex> lock(mu_);

    if (pg == 0u) {
        char hdr[96]{};
        std::snprintf(hdr, sizeof(hdr), "P0 PIPES total=%zu (non-fixed first, then top draws)",
                      pipes_.size());
        push(hdr);
        std::vector<const ProbePipeEntry*> list;
        list.reserve(pipes_.size());
        for (const auto& [id, p] : pipes_) {
            (void)id;
            list.push_back(&p);
        }
        auto pipe_draws = [&](const ProbePipeEntry* p) noexcept -> uint64_t {
            if (!p) return 0u;
            if (p->pipe_id < kMaxFastPipeCounters) {
                return pipe_draw_counts_[p->pipe_id].load(std::memory_order_relaxed);
            }
            return p->draw_count;
        };
        std::sort(list.begin(), list.end(), [&](const ProbePipeEntry* a, const ProbePipeEntry* b) {
            const bool af = !a->is_compute && a->fs_name.find("fixed_frag") == 0u;
            const bool bf = !b->is_compute && b->fs_name.find("fixed_frag") == 0u;
            if (af != bf) return !af; // non-fixed shaders first!
            const uint64_t da = pipe_draws(a);
            const uint64_t db = pipe_draws(b);
            if (da != db) return da > db;
            return a->pipe_id < b->pipe_id;
        });
        for (const ProbePipeEntry* p : list) {
            if (cur >= kRowsPerPage) break;
            const uint64_t dc = pipe_draws(p);
            char row[140]{};
            if (p->is_compute) {
                std::snprintf(row, sizeof(row), "P0 CS%u d=%llu %.24s ci=%u r=%u/%u t=%u",
                              p->pipe_id, static_cast<unsigned long long>(dc),
                              p->fs_name.c_str(), p->fs_insns, p->full_regs, p->half_regs,
                              p->tex_count);
            } else {
                std::snprintf(row, sizeof(row),
                              "P0 P%u d=%llu %.14s fc=%.14s f%u b%u:%u/%u w%x z%u va=%.10s fi%u t%u",
                              p->pipe_id, static_cast<unsigned long long>(dc),
                              shorten_shader_name(p->fs_name, 14u).c_str(),
                              p->fc_summary.c_str(), p->rt0_fmt, p->blend_en ? 1u : 0u,
                              static_cast<unsigned>(p->src_rgb), static_cast<unsigned>(p->dst_rgb),
                              static_cast<unsigned>(p->write_mask), p->depth_fmt,
                              p->va_summary.c_str(), p->fs_insns, p->tex_count);
            }
            push(row);
        }
    } else if (pg == 1u) {
        if (cached_page1_frame_.empty()) {
            push("P1 FRAME awaiting first snapshot commit");
        } else {
            for (const auto& s : cached_page1_frame_) push(s);
        }
    } else if (pg == 2u) {
        if (cached_page2_pixels_.empty()) {
            push("P2 PIXELS awaiting first snapshot commit");
        } else {
            for (const auto& s : cached_page2_pixels_) push(s);
        }
    } else if (pg == 3u) {
        if (cached_page3_geom_.empty()) {
            push("P3 GEOM awaiting first snapshot commit");
        } else {
            for (const auto& s : cached_page3_geom_) push(s);
        }
    } else if (pg == 4u) {
        auto h = [&](ApiHitKind k) -> unsigned long long {
            return static_cast<unsigned long long>(hit_count(k));
        };
        char row[128]{};
        std::snprintf(row, sizeof(row),
                      "P4 IOS 2p=%llu p1=%llu pq=%llu VIEW tot=%llu swz=%llu cast=%llu m=%llu s=%llu",
                      h(ApiHitKind::Iosurface2Plane), h(ApiHitKind::IosurfacePlane1),
                      h(ApiHitKind::IosurfacePlaneGetter), h(ApiHitKind::TexViewTotal),
                      h(ApiHitKind::TexViewSwizzle), h(ApiHitKind::TexViewFormatCast),
                      h(ApiHitKind::TexViewMipSubrange), h(ApiHitKind::TexViewSliceSubrange));
        push(row);
        std::snprintf(row, sizeof(row),
                      "P4 REP tot=%llu org=%llu mip=%llu 3d=%llu BL t2t=%llu reg=%llu b2t=%llu t2b=%llu mip=%llu",
                      h(ApiHitKind::ReplaceRegionTotal), h(ApiHitKind::ReplaceRegionOriginNZ),
                      h(ApiHitKind::ReplaceRegionMipNZ), h(ApiHitKind::ReplaceRegion3D),
                      h(ApiHitKind::BlitTexToTex), h(ApiHitKind::BlitTexRegion),
                      h(ApiHitKind::BlitBufToTex), h(ApiHitKind::BlitTexToBuf),
                      h(ApiHitKind::BlitGenMips));
        push(row);
        std::snprintf(row, sizeof(row),
                      "P4 RST sc=%llu/%llu vp=%llu/%llu cuF=%llu cuB=%llu cw=%llu dcl=%llu bias=%llu wire=%llu",
                      h(ApiHitKind::ScissorSubRect), h(ApiHitKind::ScissorMulti),
                      h(ApiHitKind::ViewportSubRect), h(ApiHitKind::ViewportMulti),
                      h(ApiHitKind::CullFront), h(ApiHitKind::CullBack),
                      h(ApiHitKind::FrontFaceCW), h(ApiHitKind::DepthClipClamp),
                      h(ApiHitKind::DepthBias), h(ApiHitKind::TriangleFillLines));
        push(row);
        std::snprintf(row, sizeof(row),
                      "P4 DS zt=%llu zw=%llu zaw=%llu st=%llu ref=%llu 2s=%llu BL en=%llu dual=%llu cc=%llu wm=%llu op=%llu",
                      h(ApiHitKind::DepthTestActive), h(ApiHitKind::DepthWriteActive),
                      h(ApiHitKind::DepthAlwaysWrite), h(ApiHitKind::StencilTestActive),
                      h(ApiHitKind::StencilRefNZ), h(ApiHitKind::StencilRefTwoSided),
                      h(ApiHitKind::BlendEnabled), h(ApiHitKind::BlendDualSource),
                      h(ApiHitKind::BlendConstColor), h(ApiHitKind::BlendPartialWriteMask),
                      h(ApiHitKind::BlendNonAddOp));
        push(row);
        std::snprintf(row, sizeof(row),
                      "P4 DR ts=%llu tl=%llu lp=%llu in=%llu bv=%llu bi=%llu u32=%llu rst=%llu ind=%llu",
                      h(ApiHitKind::DrawTriangleStrip), h(ApiHitKind::DrawTriangleList),
                      h(ApiHitKind::DrawLineOrPoint), h(ApiHitKind::DrawInstanced),
                      h(ApiHitKind::DrawBaseVertexNZ), h(ApiHitKind::DrawBaseInstanceNZ),
                      h(ApiHitKind::DrawIndexUint32), h(ApiHitKind::DrawIndexRestart),
                      h(ApiHitKind::DrawIndirect));
        push(row);
        std::snprintf(row, sizeof(row),
                      "P4 EXT a2c=%llu ms=%llu 3d=%llu ar=%llu cb=%llu til=%llu bar=%llu stA=%llu cs=%llu sel=%llu",
                      h(ApiHitKind::AlphaToCoverage), h(ApiHitKind::MsaaSamplesGt1),
                      h(ApiHitKind::Tex3D), h(ApiHitKind::TexArray), h(ApiHitKind::TexCube),
                      h(ApiHitKind::TileShaderCall), h(ApiHitKind::MemoryOrTexBarrier),
                      h(ApiHitKind::StoreActionChange), h(ApiHitKind::ComputeDispatch),
                      h(ApiHitKind::UnrecognizedSelector));
        push(row);

        // PixelFormat histogram (packed 4 per row).
        std::vector<std::pair<uint32_t, std::pair<uint64_t, uint8_t>>> fmts(fmt_hist_.begin(),
                                                                            fmt_hist_.end());
        std::sort(fmts.begin(), fmts.end(),
                  [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
        std::string fline = "P4 FMTS";
        for (const auto& [f, cu] : fmts) {
            char b[28]{};
            std::snprintf(b, sizeof(b), " %u:%llu(m%x)", f,
                          static_cast<unsigned long long>(cu.first),
                          static_cast<unsigned>(cu.second));
            if (fline.size() + std::strlen(b) > kMaxRowLen) {
                push(fline);
                fline = "P4 FMTS";
                if (cur >= 14u) break;
            }
            fline += b;
        }
        if (fline != "P4 FMTS") push(fline);

        // VertexFormat histogram.
        std::vector<std::pair<uint32_t, uint64_t>> vfs(vtx_fmt_hist_.begin(), vtx_fmt_hist_.end());
        std::sort(vfs.begin(), vfs.end(),
                  [](const auto& a, const auto& b) { return a.second > b.second; });
        std::string vline = "P4 VFMT";
        for (const auto& [vf, cnt] : vfs) {
            char b[24]{};
            std::snprintf(b, sizeof(b), " %u:%llu", vf, static_cast<unsigned long long>(cnt));
            if (vline.size() + std::strlen(b) > kMaxRowLen) {
                push(vline);
                vline = "P4 VFMT";
                if (cur >= 18u) break;
            }
            vline += b;
        }
        if (vline != "P4 VFMT") push(vline);

        // Blend combinations.
        std::vector<std::pair<std::string, uint64_t>> bls(blend_hist_.begin(), blend_hist_.end());
        std::sort(bls.begin(), bls.end(),
                  [](const auto& a, const auto& b) { return a.second > b.second; });
        std::string bline = "P4 BLND";
        for (const auto& [bk, cnt] : bls) {
            char b[48]{};
            std::snprintf(b, sizeof(b), " %s(%llu)", bk.c_str(),
                          static_cast<unsigned long long>(cnt));
            if (bline.size() + std::strlen(b) > kMaxRowLen) {
                push(bline);
                bline = "P4 BLND";
                if (cur >= 24u) break;
            }
            bline += b;
        }
        if (bline != "P4 BLND") push(bline);

        // IOSurface 4CC & 2-plane table.
        std::vector<std::pair<std::string, uint64_t>> iss(iosurf_hist_.begin(), iosurf_hist_.end());
        std::sort(iss.begin(), iss.end(),
                  [](const auto& a, const auto& b) { return a.second > b.second; });
        for (const auto& [ik, cnt] : iss) {
            if (cur >= kRowsPerPage - 2u) break;
            char b[112]{};
            std::snprintf(b, sizeof(b), "P4 SURF x%llu %s",
                          static_cast<unsigned long long>(cnt), ik.c_str());
            push(b);
        }
        for (const auto& [sk, cnt] : unrec_sel_hist_) {
            if (cur >= kRowsPerPage) break;
            char b[112]{};
            std::snprintf(b, sizeof(b), "P4 UNREC x%llu %.70s",
                          static_cast<unsigned long long>(cnt), sk.c_str());
            push(b);
        }
    } else {
        // Page 5: Errors, classic SM-PIX/PIPE/BIND/DRAW/D0, and recent commits.
        push("P5 ERRS & COMMITS");
        for (size_t i = 0u; i < error_rows.size() && i < 14u; ++i) {
            if (!error_rows[i].empty()) push("P5 " + error_rows[i]);
        }
        for (const auto& sr : summary_rows) {
            if (!sr.empty()) push("P5 " + sr);
        }
        for (const auto& cr : commit_rows) {
            if (!cr.empty()) push("P5 " + cr);
        }
    }
}

uint32_t ForensicProbe::select_and_render_page(
    std::array<std::string, kRowsPerPage>* out_rows,
    const std::vector<std::string>& error_rows,
    const std::array<std::string, 6>& summary_rows,
    const std::array<std::string, 16>& commit_rows,
    bool force_advance) noexcept {
    uint32_t chosen = 0u;
    {
        std::lock_guard<std::mutex> lock(mu_);
        const auto now = std::chrono::steady_clock::now();
        if (last_page_flip_at_.time_since_epoch().count() == 0) {
            last_page_flip_at_ = now;
            current_page_ = 0u;
        } else if (force_advance ||
                   (now - last_page_flip_at_) >= std::chrono::milliseconds(11500)) {
            current_page_ = (current_page_ + 1u) % kNumPages;
            last_page_flip_at_ = now;
        }
        chosen = current_page_;
    }
    render_specific_page(chosen, out_rows, error_rows, summary_rows, commit_rows);
    return chosen;
}

} // namespace snapmetal::runtime
