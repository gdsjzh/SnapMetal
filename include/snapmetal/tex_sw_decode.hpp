#pragma once

#include <memory>
#include <new>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace snapmetal::runtime {

// Apple Metal PVRTC1 pixel formats (160..167):
//   160 PVRTC_RGB_2BPP       (8x4, 8B/blk, linear, opaque RGB)
//   161 PVRTC_RGB_2BPP_sRGB  (8x4, 8B/blk, sRGB,   opaque RGB)
//   162 PVRTC_RGB_4BPP       (4x4, 8B/blk, linear, opaque RGB)
//   163 PVRTC_RGB_4BPP_sRGB  (4x4, 8B/blk, sRGB,   opaque RGB)
//   164 PVRTC_RGBA_2BPP      (8x4, 8B/blk, linear, RGBA)
//   165 PVRTC_RGBA_2BPP_sRGB (8x4, 8B/blk, sRGB,   RGBA)
//   166 PVRTC_RGBA_4BPP      (4x4, 8B/blk, linear, RGBA)
//   167 PVRTC_RGBA_4BPP_sRGB (4x4, 8B/blk, sRGB,   RGBA)
// Apple Metal 4:2:2 packed pixel formats (240..241):
//   240 GBGR422 ([G0, B, G1, R], 2x1 macropixel, 4B/pair, opaque)
//   241 BGRG422 ([B, G0, R, G1], 2x1 macropixel, 4B/pair, opaque)

inline constexpr bool is_pvrtc_mtl_format(uint32_t mtl_fmt) noexcept {
    return mtl_fmt >= 160u && mtl_fmt <= 167u;
}

inline constexpr bool is_pvrtc_2bpp_mtl_format(uint32_t mtl_fmt) noexcept {
    return mtl_fmt == 160u || mtl_fmt == 161u || mtl_fmt == 164u || mtl_fmt == 165u;
}

inline constexpr bool is_pvrtc_srgb_mtl_format(uint32_t mtl_fmt) noexcept {
    return mtl_fmt == 161u || mtl_fmt == 163u || mtl_fmt == 165u || mtl_fmt == 167u;
}

inline constexpr bool is_pvrtc_opaque_rgb_mtl_format(uint32_t mtl_fmt) noexcept {
    return mtl_fmt >= 160u && mtl_fmt <= 163u;
}

inline constexpr bool is_422_mtl_format(uint32_t mtl_fmt) noexcept {
    return mtl_fmt == 240u || mtl_fmt == 241u;
}

inline constexpr bool is_sw_decoded_mtl_format(uint32_t mtl_fmt) noexcept {
    return is_pvrtc_mtl_format(mtl_fmt) || is_422_mtl_format(mtl_fmt);
}

inline constexpr bool is_rgbx_mtl_format(uint32_t mtl_fmt) noexcept {
    return (mtl_fmt >= 300u && mtl_fmt <= 304u) ||
           (mtl_fmt >= 313u && mtl_fmt <= 315u) ||
           (mtl_fmt >= 323u && mtl_fmt <= 325u);
}

inline constexpr bool is_force_opaque_mtl_format(uint32_t mtl_fmt) noexcept {
    return mtl_fmt == 554u || mtl_fmt == 555u || is_rgbx_mtl_format(mtl_fmt) ||
           is_pvrtc_opaque_rgb_mtl_format(mtl_fmt) || is_422_mtl_format(mtl_fmt);
}

inline constexpr bool sw_decoded_external_layout(uint32_t mtl_fmt,
                                                 uint32_t* out_bw,
                                                 uint32_t* out_bh,
                                                 uint32_t* out_bytes_per_block) noexcept {
    if (is_pvrtc_mtl_format(mtl_fmt)) {
        if (out_bw) *out_bw = is_pvrtc_2bpp_mtl_format(mtl_fmt) ? 8u : 4u;
        if (out_bh) *out_bh = 4u;
        if (out_bytes_per_block) *out_bytes_per_block = 8u;
        return true;
    }
    if (is_422_mtl_format(mtl_fmt)) {
        if (out_bw) *out_bw = 2u;
        if (out_bh) *out_bh = 1u;
        if (out_bytes_per_block) *out_bytes_per_block = 4u;
        return true;
    }
    return false;
}

namespace tex_sw_detail {

struct Rgba8i {
    int32_t r, g, b, a;
};

inline uint32_t load_le32(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
           (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

inline int32_t wrap_coord(int32_t c, uint32_t dim) noexcept {
    const int32_t d = static_cast<int32_t>(dim);
    int32_t r = c % d;
    if (r < 0) r += d;
    return r;
}

// Morton / Z-order block index per PVRTC1 / Khronos Data Format Specification:
// y bits go to even positions (LSB first), x bits go to odd positions.
inline uint32_t pvrtc_twiddle_index(uint32_t bx, uint32_t by, uint32_t gw, uint32_t gh) noexcept {
    bx %= gw;
    by %= gh;
    if ((gw & (gw - 1u)) != 0u || (gh & (gh - 1u)) != 0u) {
        return by * gw + bx;
    }
    const uint32_t min_dim = std::min(gw, gh);
    uint32_t idx = 0u;
    uint32_t bit = 1u;
    uint32_t shift = 0u;
    while (bit < min_dim) {
        if (by & bit) idx |= (1u << shift);
        if (bx & bit) idx |= (1u << (shift + 1u));
        bit <<= 1u;
        shift += 2u;
    }
    if (gw > gh) {
        idx |= ((bx >> (shift / 2u)) << shift);
    } else if (gh > gw) {
        idx |= ((by >> (shift / 2u)) << shift);
    }
    return idx;
}

/// The two colours of a PVRTC1 block the way the hardware holds them before interpolating:
/// 5 bits per colour channel and 4 bits of alpha, whatever the stored precision was
/// (opaque A is 5:5:4, opaque B 5:5:5, translucent A 3:4:4:3, translucent B 3:4:4:4).
/// `out` is A.r, A.g, A.b, A.a, B.r, B.g, B.b, B.a.
inline void pvrtc_unpack_colors(uint32_t c, uint8_t out[8]) noexcept {
    auto x4to5 = [](uint32_t v) { return static_cast<uint8_t>((v << 1u) | (v >> 3u)); };
    if ((c & 0x8000u) != 0u) {
        out[0] = static_cast<uint8_t>((c >> 10u) & 0x1fu);
        out[1] = static_cast<uint8_t>((c >> 5u) & 0x1fu);
        out[2] = x4to5((c >> 1u) & 0x0fu);
        out[3] = 15u;
    } else {
        const uint32_t b3 = (c >> 1u) & 0x07u;
        out[0] = x4to5((c >> 8u) & 0x0fu);
        out[1] = x4to5((c >> 4u) & 0x0fu);
        out[2] = static_cast<uint8_t>((b3 << 2u) | (b3 >> 1u));
        out[3] = static_cast<uint8_t>(((c >> 12u) & 0x07u) << 1u);
    }
    if ((c & 0x80000000u) != 0u) {
        out[4] = static_cast<uint8_t>((c >> 26u) & 0x1fu);
        out[5] = static_cast<uint8_t>((c >> 21u) & 0x1fu);
        out[6] = static_cast<uint8_t>((c >> 16u) & 0x1fu);
        out[7] = 15u;
    } else {
        out[4] = x4to5((c >> 24u) & 0x0fu);
        out[5] = x4to5((c >> 20u) & 0x0fu);
        out[6] = x4to5((c >> 16u) & 0x0fu);
        out[7] = static_cast<uint8_t>(((c >> 28u) & 0x07u) << 1u);
    }
}

} // namespace tex_sw_detail

/// Decode a full PVRTC1 mip level (blocks in Morton order over a gw x gh grid) into RGBA8, bit-exact with
/// Apple's hardware decode (checked pixel by pixel on random block data, all four formats, every
/// mip level down to 1x1: tests/test_snapmetal_bundle_host.mm). The steps that decide the low bits:
///   - block colours are widened to 5:5:5:4 first and interpolated bilinearly at that precision
///     (colour sits at the block centre, the block grid wraps), then scaled to 8 bits by bit
///     replication of the weighted sum;
///   - A and B are mixed with weights in eighths and the result is truncated, not rounded;
///   - 4bpp, mode bit set: modulation 2 means "A/B half and half, alpha 0" (punch-through);
///   - 2bpp, mode bit clear: one bit per pixel (0 or 8 eighths). Mode bit set: every other pixel
///     in a checkerboard has 2 bits (0, 3, 5, 8 eighths); the rest take the mean of their four
///     neighbours, or only the horizontal / only the vertical pair. Bit 0 of the modulation word
///     picks the two-neighbour variants and then bit 20 picks vertical; the two stored pixels
///     that lend those flag bits are left with one bit of value (their high bit, doubled).
inline void decode_pvrtc_grid_to_rgba8(const uint8_t* src,
                                       uint8_t* dst,
                                       uint32_t dst_pitch,
                                       uint32_t width,
                                       uint32_t height,
                                       bool is_2bpp,
                                       bool force_opaque,
                                       uint32_t gw,
                                       uint32_t gh) noexcept {
    if (!src || !dst || width == 0u || height == 0u || gw == 0u || gh == 0u) return;
    const uint32_t bw = is_2bpp ? 8u : 4u;
    const uint32_t bh = 4u;
    const size_t blocks = static_cast<size_t>(gw) * gh;

    // Blocks in raster order: colours, modulation word, mode bit.
    std::unique_ptr<uint8_t[]> cols(new (std::nothrow) uint8_t[blocks * 8u]);
    std::unique_ptr<uint32_t[]> mods(new (std::nothrow) uint32_t[blocks]);
    std::unique_ptr<uint8_t[]> modes(new (std::nothrow) uint8_t[blocks]);
    if (!cols || !mods || !modes) return;
    for (uint32_t by = 0u; by < gh; ++by) {
        for (uint32_t bx = 0u; bx < gw; ++bx) {
            const size_t tw = tex_sw_detail::pvrtc_twiddle_index(bx, by, gw, gh);
            const size_t bi = static_cast<size_t>(by) * gw + bx;
            const uint32_t c = tex_sw_detail::load_le32(src + tw * 8u + 4u);
            tex_sw_detail::pvrtc_unpack_colors(c, &cols[bi * 8u]);
            mods[bi] = tex_sw_detail::load_le32(src + tw * 8u);
            modes[bi] = static_cast<uint8_t>(c & 1u);
        }
    }

    // 2bpp: modulation weight (eighths) of every pixel of the block grid; the pixels that are
    // interpolated from their neighbours are marked first and resolved when they are needed.
    static constexpr uint8_t kWeights[4] = {0u, 3u, 5u, 8u};
    constexpr uint8_t kInterpHV = 0x80u, kInterpH = 0x81u, kInterpV = 0x82u;
    const uint32_t vw = gw * bw;
    const uint32_t vh = gh * bh;
    std::unique_ptr<uint8_t[]> wgrid;
    if (is_2bpp) {
        wgrid.reset(new (std::nothrow) uint8_t[static_cast<size_t>(vw) * vh]);
        if (!wgrid) return;
        for (uint32_t by = 0u; by < gh; ++by) {
            for (uint32_t bx = 0u; bx < gw; ++bx) {
                const size_t bi = static_cast<size_t>(by) * gw + bx;
                uint32_t m = mods[bi];
                uint8_t interp = kInterpHV;
                if (modes[bi] != 0u) {
                    if ((m & 1u) != 0u) {
                        interp = ((m >> 20u) & 1u) ? kInterpV : kInterpH;
                        m = (m & ~(1u << 20u)) | (((m >> 21u) & 1u) << 20u);
                    }
                    m = (m & ~1u) | ((m >> 1u) & 1u);
                }
                for (uint32_t ly = 0u; ly < 4u; ++ly) {
                    uint8_t* wrow = &wgrid[static_cast<size_t>(by * 4u + ly) * vw + bx * 8u];
                    for (uint32_t lx = 0u; lx < 8u; ++lx) {
                        if (modes[bi] == 0u) {
                            wrow[lx] = ((m >> (ly * 8u + lx)) & 1u) ? 8u : 0u;
                        } else if (((lx ^ ly) & 1u) == 0u) {
                            wrow[lx] = kWeights[(m >> ((ly * 4u + (lx >> 1u)) * 2u)) & 3u];
                        } else {
                            wrow[lx] = interp;
                        }
                    }
                }
            }
        }
    }

    const int32_t ibw = static_cast<int32_t>(bw);
    for (uint32_t y = 0u; y < height; ++y) {
        uint8_t* row = dst + static_cast<size_t>(y) * dst_pitch;
        const int32_t sy = static_cast<int32_t>(y) - 2;
        const int32_t by0_raw = (sy >= 0) ? (sy / 4) : -1;
        const int32_t fy = sy - by0_raw * 4;
        const uint32_t by0 = static_cast<uint32_t>(tex_sw_detail::wrap_coord(by0_raw, gh));
        const uint32_t by1 = (by0 + 1u) % gh;
        for (uint32_t x = 0u; x < width; ++x) {
            const int32_t sx = static_cast<int32_t>(x) - ibw / 2;
            const int32_t bx0_raw = (sx >= 0) ? (sx / ibw) : -1;
            const int32_t fx = sx - bx0_raw * ibw;
            const uint32_t bx0 = static_cast<uint32_t>(tex_sw_detail::wrap_coord(bx0_raw, gw));
            const uint32_t bx1 = (bx0 + 1u) % gw;
            const uint8_t* c00 = &cols[(static_cast<size_t>(by0) * gw + bx0) * 8u];
            const uint8_t* c10 = &cols[(static_cast<size_t>(by0) * gw + bx1) * 8u];
            const uint8_t* c01 = &cols[(static_cast<size_t>(by1) * gw + bx0) * 8u];
            const uint8_t* c11 = &cols[(static_cast<size_t>(by1) * gw + bx1) * 8u];
            const uint32_t w00 = static_cast<uint32_t>((ibw - fx) * (4 - fy));
            const uint32_t w10 = static_cast<uint32_t>(fx * (4 - fy));
            const uint32_t w01 = static_cast<uint32_t>((ibw - fx) * fy);
            const uint32_t w11 = static_cast<uint32_t>(fx * fy);
            // Weighted sums: 5-bit colour x16 (4bpp) or x32 (2bpp), 4-bit alpha likewise.
            uint32_t ab[8];
            for (uint32_t ch = 0u; ch < 8u; ++ch) {
                const uint32_t v = c00[ch] * w00 + c10[ch] * w10 + c01[ch] * w01 + c11[ch] * w11;
                const bool alpha = (ch & 3u) == 3u;
                if (is_2bpp) {
                    ab[ch] = alpha ? ((v >> 1u) + (v >> 5u)) : ((v >> 2u) + (v >> 7u));
                } else {
                    ab[ch] = alpha ? (v + (v >> 4u)) : ((v >> 1u) + (v >> 6u));
                }
            }

            uint32_t weight = 0u;
            bool punchthrough = false;
            if (is_2bpp) {
                const uint8_t wv = wgrid[static_cast<size_t>(y) * vw + x];
                if (wv < 0x80u) {
                    weight = wv;
                } else {
                    auto at = [&](int32_t px, int32_t py) -> uint32_t {
                        const uint32_t wx = static_cast<uint32_t>(tex_sw_detail::wrap_coord(px, vw));
                        const uint32_t wy = static_cast<uint32_t>(tex_sw_detail::wrap_coord(py, vh));
                        const uint8_t n = wgrid[static_cast<size_t>(wy) * vw + wx];
                        return n < 0x80u ? n : 0u; // neighbours of an interpolated pixel are stored ones
                    };
                    const int32_t ix = static_cast<int32_t>(x);
                    const int32_t iy = static_cast<int32_t>(y);
                    if (wv == kInterpHV) {
                        weight = (at(ix, iy - 1) + at(ix, iy + 1) + at(ix - 1, iy) + at(ix + 1, iy) + 2u) >> 2u;
                    } else if (wv == kInterpH) {
                        weight = (at(ix - 1, iy) + at(ix + 1, iy) + 1u) >> 1u;
                    } else {
                        weight = (at(ix, iy - 1) + at(ix, iy + 1) + 1u) >> 1u;
                    }
                }
            } else {
                const size_t bi = static_cast<size_t>(y >> 2u) * gw + (x >> 2u);
                const uint32_t mod = (mods[bi] >> (((y & 3u) * 4u + (x & 3u)) * 2u)) & 3u;
                if (modes[bi] != 0u) {
                    weight = (mod == 0u) ? 0u : ((mod == 3u) ? 8u : 4u);
                    punchthrough = (mod == 2u);
                } else {
                    weight = kWeights[mod];
                }
            }

            uint8_t* dp = row + static_cast<size_t>(x) * 4u;
            dp[0] = static_cast<uint8_t>((ab[0] * (8u - weight) + ab[4] * weight) >> 3u);
            dp[1] = static_cast<uint8_t>((ab[1] * (8u - weight) + ab[5] * weight) >> 3u);
            dp[2] = static_cast<uint8_t>((ab[2] * (8u - weight) + ab[6] * weight) >> 3u);
            dp[3] = force_opaque
                        ? 255u
                        : (punchthrough ? 0u
                                        : static_cast<uint8_t>((ab[3] * (8u - weight) + ab[7] * weight) >> 3u));
        }
    }
}

inline void decode_pvrtc_to_rgba8(const uint8_t* src,
                                  uint8_t* dst,
                                  uint32_t dst_pitch,
                                  uint32_t width,
                                  uint32_t height,
                                  bool is_2bpp,
                                  bool force_opaque) noexcept {
    // The block grid is as many blocks as the level covers, down to a single block that wraps
    // onto itself (4bpp 4x4 and below, 2bpp 8x4 and below). The data of such a level is still
    // 32 bytes (Metal's minimum), of which only the first block(s) are used.
    const uint32_t bw = is_2bpp ? 8u : 4u;
    const uint32_t gw = std::max(1u, (width + bw - 1u) / bw);
    const uint32_t gh = std::max(1u, (height + 3u) / 4u);
    decode_pvrtc_grid_to_rgba8(src, dst, dst_pitch, width, height, is_2bpp, force_opaque, gw, gh);
}

/// Decode one row of GBGR422 (240: [G0, B, G1, R]) or BGRG422 (241: [B, G0, R, G1]) to RGBA8.
/// Handles trailing odd pixel width safely without writing past `width * 4` bytes.
inline void decode_422_row_to_rgba8(const uint8_t* src,
                                    uint8_t* dst,
                                    uint32_t width,
                                    uint32_t mtl_fmt) noexcept {
    if (!src || !dst || width == 0u) return;
    const bool is_bgrg = (mtl_fmt == 241u);
    const uint32_t pairs = (width + 1u) / 2u;
    for (uint32_t i = 0u; i < pairs; ++i) {
        const uint8_t* sp = src + static_cast<size_t>(i) * 4u;
        uint8_t g0, b, g1, r;
        if (is_bgrg) {
            b = sp[0];
            g0 = sp[1];
            r = sp[2];
            g1 = sp[3];
        } else {
            g0 = sp[0];
            b = sp[1];
            g1 = sp[2];
            r = sp[3];
        }
        uint8_t* dp0 = dst + static_cast<size_t>(i) * 8u;
        dp0[0] = r;
        dp0[1] = g0;
        dp0[2] = b;
        dp0[3] = 255u;
        if (i * 2u + 1u < width) {
            dp0[4] = r;
            dp0[5] = g1;
            dp0[6] = b;
            dp0[7] = 255u;
        }
    }
}

/// Encode one row of RGBA8 back to GBGR422 (240) or BGRG422 (241).
/// Uses `(c0 + c1 + 1) >> 1` rounding for shared chroma channels; safe for trailing odd width.
inline void encode_rgba8_row_to_422(const uint8_t* src,
                                    uint8_t* dst,
                                    uint32_t width,
                                    uint32_t mtl_fmt) noexcept {
    if (!src || !dst || width == 0u) return;
    const bool is_bgrg = (mtl_fmt == 241u);
    const uint32_t pairs = (width + 1u) / 2u;
    for (uint32_t i = 0u; i < pairs; ++i) {
        const uint8_t* sp0 = src + static_cast<size_t>(i) * 8u;
        const uint8_t* sp1 = (i * 2u + 1u < width) ? (sp0 + 4u) : sp0;
        const uint8_t r = static_cast<uint8_t>((static_cast<uint32_t>(sp0[0]) + sp1[0] + 1u) >> 1u);
        const uint8_t g0 = sp0[1];
        const uint8_t g1 = sp1[1];
        const uint8_t b = static_cast<uint8_t>((static_cast<uint32_t>(sp0[2]) + sp1[2] + 1u) >> 1u);
        uint8_t* dp = dst + static_cast<size_t>(i) * 4u;
        if (is_bgrg) {
            dp[0] = b;
            dp[1] = g0;
            dp[2] = r;
            dp[3] = g1;
        } else {
            dp[0] = g0;
            dp[1] = b;
            dp[2] = g1;
            dp[3] = r;
        }
    }
}

/// Convert a float [0,1] scalar to an 8-bit sRGB code value.
inline uint8_t linear_to_srgb_u8(float x) noexcept {
    const float c = std::clamp(x, 0.0f, 1.0f);
    const float s = (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    return static_cast<uint8_t>(std::clamp(std::lround(s * 255.0f), 0l, 255l));
}

/// Convert a float value to IEEE-754 binary16 (half) bits.
inline uint16_t float_to_half_bits(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, 4u);
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xffu) - 127;
    uint32_t mant = bits & 0x7fffffu;
    if (exp > 15) {
        if (exp == 128 && mant != 0u) return static_cast<uint16_t>(sign | 0x7e00u);
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    if (exp <= -15) {
        if (exp < -24) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = -14 - exp;
        const uint32_t sub = (mant >> shift) + ((mant >> (shift - 1)) & 1u);
        return static_cast<uint16_t>(sign | (sub >> 13u));
    }
    const uint32_t hexp = static_cast<uint32_t>(exp + 15) << 10u;
    const uint32_t hmant = (mant + 0x1000u) >> 13u;
    if (hmant >= 0x400u) return static_cast<uint16_t>(sign | (hexp + 0x400u));
    return static_cast<uint16_t>(sign | hexp | hmant);
}

/// Pack an RGBA double color into a single pixel for common uncompressed Metal pixel formats.
/// Returns the number of bytes written (0 if the pixel format is unsupported/compressed).
inline size_t pack_clear_color_pixel(uint32_t mtl_fmt,
                                     double r,
                                     double g,
                                     double b,
                                     double a,
                                     uint8_t out[16]) noexcept {
    if (!out) return 0u;
    auto unorm8 = [](double v) noexcept -> uint8_t {
        return static_cast<uint8_t>(std::clamp(std::lround(std::clamp(v, 0.0, 1.0) * 255.0), 0l, 255l));
    };
    auto unorm16 = [](double v) noexcept -> uint16_t {
        return static_cast<uint16_t>(
            std::clamp(std::lround(std::clamp(v, 0.0, 1.0) * 65535.0), 0l, 65535l));
    };
    auto snorm8 = [](double v) noexcept -> int8_t {
        return static_cast<int8_t>(std::clamp(std::lround(std::clamp(v, -1.0, 1.0) * 127.0), -127l, 127l));
    };
    auto snorm16 = [](double v) noexcept -> int16_t {
        return static_cast<int16_t>(
            std::clamp(std::lround(std::clamp(v, -1.0, 1.0) * 32767.0), -32767l, 32767l));
    };
    auto put16 = [&](size_t off, uint16_t v) noexcept { std::memcpy(out + off, &v, 2u); };
    auto put32 = [&](size_t off, uint32_t v) noexcept { std::memcpy(out + off, &v, 4u); };
    auto putf = [&](size_t off, double v) noexcept {
        const float fv = static_cast<float>(v);
        std::memcpy(out + off, &fv, 4u);
    };
    auto puth = [&](size_t off, double v) noexcept {
        put16(off, float_to_half_bits(static_cast<float>(v)));
    };

    switch (mtl_fmt) {
    case 10u: // R8Unorm
        out[0] = unorm8(r);
        return 1u;
    case 11u: // R8Unorm_sRGB
        out[0] = linear_to_srgb_u8(static_cast<float>(r));
        return 1u;
    case 12u: // R8Snorm
        out[0] = static_cast<uint8_t>(snorm8(r));
        return 1u;
    case 13u: // R8Uint
        out[0] = static_cast<uint8_t>(std::clamp(std::llround(r), 0ll, 255ll));
        return 1u;
    case 14u: // R8Sint
        out[0] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(std::llround(r), -128ll, 127ll)));
        return 1u;
    case 20u: // R16Unorm
        put16(0u, unorm16(r));
        return 2u;
    case 22u: // R16Snorm
        put16(0u, static_cast<uint16_t>(snorm16(r)));
        return 2u;
    case 23u: // R16Uint
        put16(0u, static_cast<uint16_t>(std::clamp(std::llround(r), 0ll, 65535ll)));
        return 2u;
    case 24u: // R16Sint
        put16(0u, static_cast<uint16_t>(static_cast<int16_t>(std::clamp(std::llround(r), -32768ll, 32767ll))));
        return 2u;
    case 25u: // R16Float
        puth(0u, r);
        return 2u;
    case 30u: // RG8Unorm
        out[0] = unorm8(r);
        out[1] = unorm8(g);
        return 2u;
    case 31u: // RG8Unorm_sRGB
        out[0] = linear_to_srgb_u8(static_cast<float>(r));
        out[1] = linear_to_srgb_u8(static_cast<float>(g));
        return 2u;
    case 32u: // RG8Snorm
        out[0] = static_cast<uint8_t>(snorm8(r));
        out[1] = static_cast<uint8_t>(snorm8(g));
        return 2u;
    case 33u: // RG8Uint
        out[0] = static_cast<uint8_t>(std::clamp(std::llround(r), 0ll, 255ll));
        out[1] = static_cast<uint8_t>(std::clamp(std::llround(g), 0ll, 255ll));
        return 2u;
    case 34u: // RG8Sint
        out[0] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(std::llround(r), -128ll, 127ll)));
        out[1] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(std::llround(g), -128ll, 127ll)));
        return 2u;
    case 53u: // R32Uint
        put32(0u, static_cast<uint32_t>(std::clamp(std::llround(r), 0ll, 0xffffffffll)));
        return 4u;
    case 54u: // R32Sint
        put32(0u, static_cast<uint32_t>(static_cast<int32_t>(std::clamp(std::llround(r), -2147483648ll, 2147483647ll))));
        return 4u;
    case 55u: // R32Float
    case 252u: // Depth32Float
        putf(0u, r);
        return 4u;
    case 60u: // RG16Unorm
        put16(0u, unorm16(r));
        put16(2u, unorm16(g));
        return 4u;
    case 62u: // RG16Snorm
        put16(0u, static_cast<uint16_t>(snorm16(r)));
        put16(2u, static_cast<uint16_t>(snorm16(g)));
        return 4u;
    case 63u: // RG16Uint
        put16(0u, static_cast<uint16_t>(std::clamp(std::llround(r), 0ll, 65535ll)));
        put16(2u, static_cast<uint16_t>(std::clamp(std::llround(g), 0ll, 65535ll)));
        return 4u;
    case 64u: // RG16Sint
        put16(0u, static_cast<uint16_t>(static_cast<int16_t>(std::clamp(std::llround(r), -32768ll, 32767ll))));
        put16(2u, static_cast<uint16_t>(static_cast<int16_t>(std::clamp(std::llround(g), -32768ll, 32767ll))));
        return 4u;
    case 65u: // RG16Float
        puth(0u, r);
        puth(2u, g);
        return 4u;
    case 70u: // RGBA8Unorm
    case 300u: // RGBX8Unorm
        out[0] = unorm8(r); out[1] = unorm8(g); out[2] = unorm8(b);
        out[3] = (mtl_fmt == 300u) ? 255u : unorm8(a);
        return 4u;
    case 71u: // RGBA8Unorm_sRGB
    case 301u: // RGBX8Unorm_sRGB
        out[0] = linear_to_srgb_u8(static_cast<float>(r));
        out[1] = linear_to_srgb_u8(static_cast<float>(g));
        out[2] = linear_to_srgb_u8(static_cast<float>(b));
        out[3] = (mtl_fmt == 301u) ? 255u : unorm8(a);
        return 4u;
    case 72u: // RGBA8Snorm
    case 302u: // RGBX8Snorm
        out[0] = static_cast<uint8_t>(snorm8(r)); out[1] = static_cast<uint8_t>(snorm8(g));
        out[2] = static_cast<uint8_t>(snorm8(b));
        out[3] = (mtl_fmt == 302u) ? 127u : static_cast<uint8_t>(snorm8(a));
        return 4u;
    case 73u: // RGBA8Uint
    case 303u: // RGBX8Uint
        out[0] = static_cast<uint8_t>(std::clamp(std::llround(r), 0ll, 255ll));
        out[1] = static_cast<uint8_t>(std::clamp(std::llround(g), 0ll, 255ll));
        out[2] = static_cast<uint8_t>(std::clamp(std::llround(b), 0ll, 255ll));
        out[3] = (mtl_fmt == 303u) ? 1u : static_cast<uint8_t>(std::clamp(std::llround(a), 0ll, 255ll));
        return 4u;
    case 74u: // RGBA8Sint
    case 304u: // RGBX8Sint
        out[0] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(std::llround(r), -128ll, 127ll)));
        out[1] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(std::llround(g), -128ll, 127ll)));
        out[2] = static_cast<uint8_t>(static_cast<int8_t>(std::clamp(std::llround(b), -128ll, 127ll)));
        out[3] = (mtl_fmt == 304u) ? 1u : static_cast<uint8_t>(static_cast<int8_t>(std::clamp(std::llround(a), -128ll, 127ll)));
        return 4u;
    case 80u: // BGRA8Unorm
        out[0] = unorm8(b); out[1] = unorm8(g); out[2] = unorm8(r); out[3] = unorm8(a);
        return 4u;
    case 81u: // BGRA8Unorm_sRGB
        out[0] = linear_to_srgb_u8(static_cast<float>(b));
        out[1] = linear_to_srgb_u8(static_cast<float>(g));
        out[2] = linear_to_srgb_u8(static_cast<float>(r));
        out[3] = unorm8(a);
        return 4u;
    case 90u: { // RGB10A2Unorm
        const uint32_t ri = static_cast<uint32_t>(std::clamp(std::lround(std::clamp(r, 0.0, 1.0) * 1023.0), 0l, 1023l));
        const uint32_t gi = static_cast<uint32_t>(std::clamp(std::lround(std::clamp(g, 0.0, 1.0) * 1023.0), 0l, 1023l));
        const uint32_t bi = static_cast<uint32_t>(std::clamp(std::lround(std::clamp(b, 0.0, 1.0) * 1023.0), 0l, 1023l));
        const uint32_t ai = static_cast<uint32_t>(std::clamp(std::lround(std::clamp(a, 0.0, 1.0) * 3.0), 0l, 3l));
        put32(0u, ri | (gi << 10u) | (bi << 20u) | (ai << 30u));
        return 4u;
    }
    case 94u: { // BGR10A2Unorm
        const uint32_t ri = static_cast<uint32_t>(std::clamp(std::lround(std::clamp(r, 0.0, 1.0) * 1023.0), 0l, 1023l));
        const uint32_t gi = static_cast<uint32_t>(std::clamp(std::lround(std::clamp(g, 0.0, 1.0) * 1023.0), 0l, 1023l));
        const uint32_t bi = static_cast<uint32_t>(std::clamp(std::lround(std::clamp(b, 0.0, 1.0) * 1023.0), 0l, 1023l));
        const uint32_t ai = static_cast<uint32_t>(std::clamp(std::lround(std::clamp(a, 0.0, 1.0) * 3.0), 0l, 3l));
        put32(0u, bi | (gi << 10u) | (ri << 20u) | (ai << 30u));
        return 4u;
    }
    case 103u: // RG32Uint
        put32(0u, static_cast<uint32_t>(std::clamp(std::llround(r), 0ll, 0xffffffffll)));
        put32(4u, static_cast<uint32_t>(std::clamp(std::llround(g), 0ll, 0xffffffffll)));
        return 8u;
    case 104u: // RG32Sint
        put32(0u, static_cast<uint32_t>(static_cast<int32_t>(std::clamp(std::llround(r), -2147483648ll, 2147483647ll))));
        put32(4u, static_cast<uint32_t>(static_cast<int32_t>(std::clamp(std::llround(g), -2147483648ll, 2147483647ll))));
        return 8u;
    case 105u: // RG32Float
        putf(0u, r); putf(4u, g);
        return 8u;
    case 110u: // RGBA16Unorm
        put16(0u, unorm16(r)); put16(2u, unorm16(g)); put16(4u, unorm16(b)); put16(6u, unorm16(a));
        return 8u;
    case 112u: // RGBA16Snorm
        put16(0u, static_cast<uint16_t>(snorm16(r))); put16(2u, static_cast<uint16_t>(snorm16(g)));
        put16(4u, static_cast<uint16_t>(snorm16(b))); put16(6u, static_cast<uint16_t>(snorm16(a)));
        return 8u;
    case 113u: // RGBA16Uint
    case 313u: // RGBX16Uint
        put16(0u, static_cast<uint16_t>(std::clamp(std::llround(r), 0ll, 65535ll)));
        put16(2u, static_cast<uint16_t>(std::clamp(std::llround(g), 0ll, 65535ll)));
        put16(4u, static_cast<uint16_t>(std::clamp(std::llround(b), 0ll, 65535ll)));
        put16(6u, (mtl_fmt == 313u) ? 1u : static_cast<uint16_t>(std::clamp(std::llround(a), 0ll, 65535ll)));
        return 8u;
    case 114u: // RGBA16Sint
    case 314u: // RGBX16Sint
        put16(0u, static_cast<uint16_t>(static_cast<int16_t>(std::clamp(std::llround(r), -32768ll, 32767ll))));
        put16(2u, static_cast<uint16_t>(static_cast<int16_t>(std::clamp(std::llround(g), -32768ll, 32767ll))));
        put16(4u, static_cast<uint16_t>(static_cast<int16_t>(std::clamp(std::llround(b), -32768ll, 32767ll))));
        put16(6u, (mtl_fmt == 314u) ? 1u : static_cast<uint16_t>(static_cast<int16_t>(std::clamp(std::llround(a), -32768ll, 32767ll))));
        return 8u;
    case 115u: // RGBA16Float
    case 315u: // RGBX16Float
        puth(0u, r); puth(2u, g); puth(4u, b); puth(6u, (mtl_fmt == 315u) ? 1.0 : a);
        return 8u;
    case 123u: // RGBA32Uint
    case 323u: // RGBX32Uint
        put32(0u, static_cast<uint32_t>(std::clamp(std::llround(r), 0ll, 0xffffffffll)));
        put32(4u, static_cast<uint32_t>(std::clamp(std::llround(g), 0ll, 0xffffffffll)));
        put32(8u, static_cast<uint32_t>(std::clamp(std::llround(b), 0ll, 0xffffffffll)));
        put32(12u, (mtl_fmt == 323u) ? 1u : static_cast<uint32_t>(std::clamp(std::llround(a), 0ll, 0xffffffffll)));
        return 16u;
    case 124u: // RGBA32Sint
    case 324u: // RGBX32Sint
        put32(0u, static_cast<uint32_t>(static_cast<int32_t>(std::clamp(std::llround(r), -2147483648ll, 2147483647ll))));
        put32(4u, static_cast<uint32_t>(static_cast<int32_t>(std::clamp(std::llround(g), -2147483648ll, 2147483647ll))));
        put32(8u, static_cast<uint32_t>(static_cast<int32_t>(std::clamp(std::llround(b), -2147483648ll, 2147483647ll))));
        put32(12u, (mtl_fmt == 324u) ? 1u : static_cast<uint32_t>(static_cast<int32_t>(std::clamp(std::llround(a), -2147483648ll, 2147483647ll))));
        return 16u;
    case 125u: // RGBA32Float
    case 325u: // RGBX32Float
        putf(0u, r); putf(4u, g); putf(8u, b); putf(12u, (mtl_fmt == 325u) ? 1.0 : a);
        return 16u;
    case 250u: // Depth16Unorm
        put16(0u, unorm16(r));
        return 2u;
    case 253u: // Stencil8
        out[0] = static_cast<uint8_t>(std::clamp(std::llround(r), 0ll, 255ll));
        return 1u;
    default:
        return 0u;
    }
}

/// Zero-fill a caller-supplied texture access counter buffer region safely.
/// Returns the number of bytes zeroed.
inline size_t zero_texture_access_counters_buffer(void* dst_base,
                                                  size_t dst_length,
                                                  size_t offset,
                                                  uint32_t reg_w,
                                                  uint32_t reg_h,
                                                  uint32_t reg_d) noexcept {
    if (!dst_base || offset >= dst_length) return 0u;
    const size_t elems = static_cast<size_t>(std::max(1u, reg_w)) *
                         static_cast<size_t>(std::max(1u, reg_h)) *
                         static_cast<size_t>(std::max(1u, reg_d));
    const size_t max_bytes = dst_length - offset;
    const size_t want_bytes = (elems <= (SIZE_MAX / sizeof(uint32_t)))
                                  ? (elems * sizeof(uint32_t))
                                  : max_bytes;
    const size_t n = std::min(want_bytes, max_bytes);
    std::memset(static_cast<uint8_t*>(dst_base) + offset, 0, n);
    return n;
}

} // namespace snapmetal::runtime
