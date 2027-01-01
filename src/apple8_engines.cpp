#include "snapmetal/apple8_engines.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <ctime>
#include <fstream>
#include <limits>
#include <numeric>
#include <utility>

namespace snapmetal::apple8 {

namespace {

[[nodiscard]] constexpr uint64_t align_up_u64(uint64_t val, uint64_t align) noexcept {
    if (align <= 1u) return val;
    return (val + (align - 1u)) & ~(align - 1u);
}

[[nodiscard]] constexpr uint32_t div_ceil_u32(uint32_t a, uint32_t b) noexcept {
    return (b == 0u) ? 0u : ((a + b - 1u) / b);
}

// ============================================================================
// Pure C++20 Little-Endian Binary Reader / Writer Helpers
// ============================================================================

class ByteWriter {
public:
    explicit ByteWriter(std::vector<uint8_t>& dst) : dst_(dst) {}

    void write_u8(uint8_t v) { dst_.push_back(v); }

    void write_u32(uint32_t v) {
        dst_.push_back(static_cast<uint8_t>(v & 0xffu));
        dst_.push_back(static_cast<uint8_t>((v >> 8u) & 0xffu));
        dst_.push_back(static_cast<uint8_t>((v >> 16u) & 0xffu));
        dst_.push_back(static_cast<uint8_t>((v >> 24u) & 0xffu));
    }

    void write_u64(uint64_t v) {
        write_u32(static_cast<uint32_t>(v & 0xffffffffull));
        write_u32(static_cast<uint32_t>(v >> 32u));
    }

    void write_bytes(const void* data, size_t len) {
        if (len == 0u) return;
        const auto* p = static_cast<const uint8_t*>(data);
        dst_.insert(dst_.end(), p, p + len);
    }

    void write_string(const std::string& s) {
        write_u32(static_cast<uint32_t>(s.size()));
        write_bytes(s.data(), s.size());
    }

private:
    std::vector<uint8_t>& dst_;
};

class ByteReader {
public:
    ByteReader(const uint8_t* data, size_t size) : data_(data), size_(size) {}

    [[nodiscard]] size_t remaining() const noexcept { return size_ - pos_; }

    bool read_u8(uint8_t* out) noexcept {
        if (remaining() < 1u) return false;
        *out = data_[pos_++];
        return true;
    }

    bool read_u32(uint32_t* out) noexcept {
        if (remaining() < 4u) return false;
        *out = static_cast<uint32_t>(data_[pos_]) |
               (static_cast<uint32_t>(data_[pos_ + 1u]) << 8u) |
               (static_cast<uint32_t>(data_[pos_ + 2u]) << 16u) |
               (static_cast<uint32_t>(data_[pos_ + 3u]) << 24u);
        pos_ += 4u;
        return true;
    }

    bool read_u64(uint64_t* out) noexcept {
        uint32_t lo = 0u, hi = 0u;
        if (!read_u32(&lo) || !read_u32(&hi)) return false;
        *out = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
        return true;
    }

    bool read_bytes(void* dst, size_t len) noexcept {
        if (remaining() < len) return false;
        if (len > 0u) {
            std::memcpy(dst, data_ + pos_, len);
            pos_ += len;
        }
        return true;
    }

    bool read_string(std::string* out, size_t max_len = 64u * 1024u * 1024u) {
        uint32_t len = 0u;
        if (!read_u32(&len)) return false;
        if (len > max_len || remaining() < len) return false;
        out->assign(reinterpret_cast<const char*>(data_ + pos_), len);
        pos_ += len;
        return true;
    }

private:
    const uint8_t* data_ = nullptr;
    size_t size_ = 0u;
    size_t pos_ = 0u;
};

// ============================================================================
// Internal 3D Vector & AABB Helpers for BVH2
// ============================================================================

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    [[nodiscard]] float operator[](int axis) const noexcept {
        return (axis == 0) ? x : ((axis == 1) ? y : z);
    }
    [[nodiscard]] float& operator[](int axis) noexcept {
        return (axis == 0) ? x : ((axis == 1) ? y : z);
    }
};

[[nodiscard]] inline Vec3 operator-(const Vec3& a, const Vec3& b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}
[[nodiscard]] inline float dot3(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
[[nodiscard]] inline Vec3 cross3(const Vec3& a, const Vec3& b) noexcept {
    return {a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}

struct Aabb {
    Vec3 bmin{std::numeric_limits<float>::infinity(),
              std::numeric_limits<float>::infinity(),
              std::numeric_limits<float>::infinity()};
    Vec3 bmax{-std::numeric_limits<float>::infinity(),
              -std::numeric_limits<float>::infinity(),
              -std::numeric_limits<float>::infinity()};

    void expand(const Vec3& p) noexcept {
        bmin.x = std::min(bmin.x, p.x);
        bmin.y = std::min(bmin.y, p.y);
        bmin.z = std::min(bmin.z, p.z);
        bmax.x = std::max(bmax.x, p.x);
        bmax.y = std::max(bmax.y, p.y);
        bmax.z = std::max(bmax.z, p.z);
    }

    void expand(const Aabb& o) noexcept {
        if (!o.valid()) return;
        bmin.x = std::min(bmin.x, o.bmin.x);
        bmin.y = std::min(bmin.y, o.bmin.y);
        bmin.z = std::min(bmin.z, o.bmin.z);
        bmax.x = std::max(bmax.x, o.bmax.x);
        bmax.y = std::max(bmax.y, o.bmax.y);
        bmax.z = std::max(bmax.z, o.bmax.z);
    }

    [[nodiscard]] bool valid() const noexcept {
        return bmin.x <= bmax.x && bmin.y <= bmax.y && bmin.z <= bmax.z;
    }

    [[nodiscard]] float half_area() const noexcept {
        if (!valid()) return 0.0f;
        const float dx = std::max(0.0f, bmax.x - bmin.x);
        const float dy = std::max(0.0f, bmax.y - bmin.y);
        const float dz = std::max(0.0f, bmax.z - bmin.z);
        return dx * dy + dy * dz + dz * dx;
    }

    [[nodiscard]] Vec3 centroid() const noexcept {
        return {(bmin.x + bmax.x) * 0.5f,
                (bmin.y + bmax.y) * 0.5f,
                (bmin.z + bmax.z) * 0.5f};
    }
};

struct BvhBuildItem {
    Aabb bounds{};
    Vec3 centroid{};
    uint32_t orig_index = 0u;
};

constexpr uint32_t kSahBins = 12u;

uint32_t build_bvh2_recursive(std::vector<Bvh2Node>& nodes,
                              std::vector<BvhBuildItem>& items,
                              uint32_t start,
                              uint32_t end,
                              uint32_t leaf_target,
                              uint32_t leaf_hard_cap) {
    const uint32_t node_idx = static_cast<uint32_t>(nodes.size());
    nodes.emplace_back();

    Aabb node_box{};
    Aabb cent_box{};
    for (uint32_t i = start; i < end; ++i) {
        node_box.expand(items[i].bounds);
        cent_box.expand(items[i].centroid);
    }

    if (!node_box.valid()) {
        node_box.bmin = {0.0f, 0.0f, 0.0f};
        node_box.bmax = {0.0f, 0.0f, 0.0f};
    }

    nodes[node_idx].bmin[0] = node_box.bmin.x;
    nodes[node_idx].bmin[1] = node_box.bmin.y;
    nodes[node_idx].bmin[2] = node_box.bmin.z;
    nodes[node_idx].bmax[0] = node_box.bmax.x;
    nodes[node_idx].bmax[1] = node_box.bmax.y;
    nodes[node_idx].bmax[2] = node_box.bmax.z;

    const uint32_t count = end - start;
    if (count <= leaf_target) {
        nodes[node_idx].left_or_first_prim = start;
        nodes[node_idx].right_or_prim_count = kBvhLeafFlag | count;
        return node_idx;
    }

    const float parent_area = node_box.half_area();
    int best_axis = -1;
    uint32_t best_split = 0u;
    float best_cost = std::numeric_limits<float>::infinity();

    struct SahBin {
        Aabb box{};
        uint32_t count = 0u;
    };

    if (parent_area > 0.0f) {
        for (int axis = 0; axis < 3; ++axis) {
            const float cmin = cent_box.bmin[axis];
            const float cmax = cent_box.bmax[axis];
            const float extent = cmax - cmin;
            if (extent <= 1e-7f) continue;

            SahBin bins[kSahBins]{};
            const float inv_extent = static_cast<float>(kSahBins) / extent;
            for (uint32_t i = start; i < end; ++i) {
                float norm = (items[i].centroid[axis] - cmin) * inv_extent;
                uint32_t b = (norm <= 0.0f) ? 0u : static_cast<uint32_t>(norm);
                if (b >= kSahBins) b = kSahBins - 1u;
                bins[b].box.expand(items[i].bounds);
                bins[b].count += 1u;
            }

            Aabb left_box[kSahBins - 1u]{};
            uint32_t left_cnt[kSahBins - 1u]{};
            Aabb accum_l{};
            uint32_t cnt_l = 0u;
            for (uint32_t b = 0u; b < kSahBins - 1u; ++b) {
                accum_l.expand(bins[b].box);
                cnt_l += bins[b].count;
                left_box[b] = accum_l;
                left_cnt[b] = cnt_l;
            }

            Aabb accum_r{};
            uint32_t cnt_r = 0u;
            for (uint32_t b = kSahBins - 1u; b > 0u; --b) {
                accum_r.expand(bins[b].box);
                cnt_r += bins[b].count;
                const uint32_t split = b - 1u;
                if (left_cnt[split] == 0u || cnt_r == 0u) continue;
                const float cost =
                    0.5f + (left_box[split].half_area() * static_cast<float>(left_cnt[split]) +
                            accum_r.half_area() * static_cast<float>(cnt_r)) /
                               parent_area;
                if (cost < best_cost) {
                    best_cost = cost;
                    best_axis = axis;
                    best_split = split;
                }
            }
        }
    }

    const float leaf_cost = static_cast<float>(count);
    uint32_t mid = start;

    if (best_axis >= 0 && (best_cost < leaf_cost || count > leaf_hard_cap)) {
        const float cmin = cent_box.bmin[best_axis];
        const float extent = cent_box.bmax[best_axis] - cmin;
        const float inv_extent = static_cast<float>(kSahBins) / extent;
        auto it = std::partition(items.begin() + static_cast<std::ptrdiff_t>(start),
                                 items.begin() + static_cast<std::ptrdiff_t>(end),
                                 [best_axis, best_split, cmin, inv_extent](const BvhBuildItem& item) {
                                     float norm = (item.centroid[best_axis] - cmin) * inv_extent;
                                     uint32_t b = (norm <= 0.0f) ? 0u : static_cast<uint32_t>(norm);
                                     if (b >= kSahBins) b = kSahBins - 1u;
                                     return b <= best_split;
                                 });
        mid = static_cast<uint32_t>(it - items.begin());
    }

    // Fallback to median split if SAH did not find a valid partition and count exceeds leaf cap.
    if (mid <= start || mid >= end) {
        if (count <= leaf_hard_cap) {
            nodes[node_idx].left_or_first_prim = start;
            nodes[node_idx].right_or_prim_count = kBvhLeafFlag | count;
            return node_idx;
        }
        int split_axis = 0;
        const float ex = cent_box.bmax.x - cent_box.bmin.x;
        const float ey = cent_box.bmax.y - cent_box.bmin.y;
        const float ez = cent_box.bmax.z - cent_box.bmin.z;
        if (ey > ex && ey >= ez) split_axis = 1;
        else if (ez > ex && ez > ey) split_axis = 2;

        mid = start + (count / 2u);
        std::nth_element(items.begin() + static_cast<std::ptrdiff_t>(start),
                         items.begin() + static_cast<std::ptrdiff_t>(mid),
                         items.begin() + static_cast<std::ptrdiff_t>(end),
                         [split_axis](const BvhBuildItem& a, const BvhBuildItem& b) {
                             return a.centroid[split_axis] < b.centroid[split_axis];
                         });
    }

    const uint32_t left =
        build_bvh2_recursive(nodes, items, start, mid, leaf_target, leaf_hard_cap);
    const uint32_t right =
        build_bvh2_recursive(nodes, items, mid, end, leaf_target, leaf_hard_cap);
    nodes[node_idx].left_or_first_prim = left;
    nodes[node_idx].right_or_prim_count = right;
    return node_idx;
}

void unpack_affine_matrix(const float m[12],
                          bool column_major,
                          float row_major[12]) noexcept {
    if (column_major) {
        // MTLPackedFloat4x3: col0=(0,1,2), col1=(3,4,5), col2=(6,7,8), trans=(9,10,11)
        row_major[0] = m[0]; row_major[1] = m[3]; row_major[2] = m[6];  row_major[3] = m[9];
        row_major[4] = m[1]; row_major[5] = m[4]; row_major[6] = m[7];  row_major[7] = m[10];
        row_major[8] = m[2]; row_major[9] = m[5]; row_major[10] = m[8]; row_major[11] = m[11];
    } else {
        std::memcpy(row_major, m, 12u * sizeof(float));
    }
}

[[nodiscard]] Vec3 apply_affine_point(const float rm[12], const Vec3& p) noexcept {
    return {
        rm[0] * p.x + rm[1] * p.y + rm[2] * p.z + rm[3],
        rm[4] * p.x + rm[5] * p.y + rm[6] * p.z + rm[7],
        rm[8] * p.x + rm[9] * p.y + rm[10] * p.z + rm[11],
    };
}

[[nodiscard]] Vec3 apply_affine_dir(const float rm[12], const Vec3& d) noexcept {
    return {
        rm[0] * d.x + rm[1] * d.y + rm[2] * d.z,
        rm[4] * d.x + rm[5] * d.y + rm[6] * d.z,
        rm[8] * d.x + rm[9] * d.y + rm[10] * d.z,
    };
}

void invert_affine_3x4(const float rm[12], float inv_rm[12]) noexcept {
    const double a00 = rm[0], a01 = rm[1], a02 = rm[2],  tx = rm[3];
    const double a10 = rm[4], a11 = rm[5], a12 = rm[6],  ty = rm[7];
    const double a20 = rm[8], a21 = rm[9], a22 = rm[10], tz = rm[11];

    const double c00 = a11 * a22 - a12 * a21;
    const double c01 = a12 * a20 - a10 * a22;
    const double c02 = a10 * a21 - a11 * a20;
    const double det = a00 * c00 + a01 * c01 + a02 * c02;

    if (std::fabs(det) < 1e-12) {
        // Singular matrix fallback: safe identity inverse (no NaN/Inf).
        inv_rm[0] = 1.0f; inv_rm[1] = 0.0f; inv_rm[2] = 0.0f;  inv_rm[3] = static_cast<float>(-tx);
        inv_rm[4] = 0.0f; inv_rm[5] = 1.0f; inv_rm[6] = 0.0f;  inv_rm[7] = static_cast<float>(-ty);
        inv_rm[8] = 0.0f; inv_rm[9] = 0.0f; inv_rm[10] = 1.0f; inv_rm[11] = static_cast<float>(-tz);
        return;
    }

    const double inv_det = 1.0 / det;
    const double m00 = c00 * inv_det;
    const double m01 = (a02 * a21 - a01 * a22) * inv_det;
    const double m02 = (a01 * a12 - a02 * a11) * inv_det;

    const double m10 = c01 * inv_det;
    const double m11 = (a00 * a22 - a02 * a20) * inv_det;
    const double m12 = (a02 * a10 - a00 * a12) * inv_det;

    const double m20 = c02 * inv_det;
    const double m21 = (a01 * a20 - a00 * a21) * inv_det;
    const double m22 = (a00 * a11 - a01 * a10) * inv_det;

    inv_rm[0] = static_cast<float>(m00);
    inv_rm[1] = static_cast<float>(m01);
    inv_rm[2] = static_cast<float>(m02);
    inv_rm[3] = static_cast<float>(-(m00 * tx + m01 * ty + m02 * tz));

    inv_rm[4] = static_cast<float>(m10);
    inv_rm[5] = static_cast<float>(m11);
    inv_rm[6] = static_cast<float>(m12);
    inv_rm[7] = static_cast<float>(-(m10 * tx + m11 * ty + m12 * tz));

    inv_rm[8] = static_cast<float>(m20);
    inv_rm[9] = static_cast<float>(m21);
    inv_rm[10] = static_cast<float>(m22);
    inv_rm[11] = static_cast<float>(-(m20 * tx + m21 * ty + m22 * tz));
}

[[nodiscard]] Vec3 read_blas_vertex(const BlasGeometryDesc& g, uint32_t vidx) noexcept {
    if (!g.vertex_data) return {};
    const uint8_t* ptr = static_cast<const uint8_t*>(g.vertex_data) +
                         static_cast<size_t>(vidx) * g.vertex_stride;
    Vec3 p{};
    switch (g.vertex_format) {
    case BlasVertexFormat::Float3:
    case BlasVertexFormat::Float4: {
        float f[3]{};
        std::memcpy(f, ptr, sizeof(f));
        p = {f[0], f[1], f[2]};
        break;
    }
    case BlasVertexFormat::Float2: {
        float f[2]{};
        std::memcpy(f, ptr, sizeof(f));
        p = {f[0], f[1], 0.0f};
        break;
    }
    case BlasVertexFormat::Half3:
    case BlasVertexFormat::Half4: {
        uint16_t h[3]{};
        std::memcpy(h, ptr, sizeof(h));
        p = {half_to_float(h[0]), half_to_float(h[1]), half_to_float(h[2])};
        break;
    }
    case BlasVertexFormat::Half2: {
        uint16_t h[2]{};
        std::memcpy(h, ptr, sizeof(h));
        p = {half_to_float(h[0]), half_to_float(h[1]), 0.0f};
        break;
    }
    }
    if (g.transform_3x4) {
        float rm[12]{};
        unpack_affine_matrix(g.transform_3x4, g.transform_column_major, rm);
        p = apply_affine_point(rm, p);
    }
    return p;
}

bool extract_blas_primitive(const BlasGeometryDesc& g,
                            uint32_t geom_index,
                            uint32_t prim_index,
                            BvhTriangle* out_tri,
                            Aabb* out_box,
                            float out_raw_coords[3][3] = nullptr) noexcept {
    BvhTriangle t{};
    t.geom_index = geom_index;
    t.prim_index = prim_index;
    t.mask_and_flags = static_cast<uint32_t>(g.mask);
    if (g.opaque) t.mask_and_flags |= kBvhPrimOpaque;
    if (g.allow_duplicate_anyhit) t.mask_and_flags |= kBvhPrimAllowDuplicateAnyHit;

    Aabb box{};
    if (g.type == BlasGeometryType::BoundingBoxes) {
        if (!g.vertex_data) return false;
        const uint32_t stride = (g.vertex_stride >= 24u) ? g.vertex_stride : 24u;
        const uint8_t* ptr = static_cast<const uint8_t*>(g.vertex_data) +
                             static_cast<size_t>(prim_index) * stride;
        float vals[6]{};
        std::memcpy(vals, ptr, sizeof(vals));
        Vec3 bmin{vals[0], vals[1], vals[2]};
        Vec3 bmax{vals[3], vals[4], vals[5]};
        if (g.transform_3x4) {
            float rm[12]{};
            unpack_affine_matrix(g.transform_3x4, g.transform_column_major, rm);
            for (int corner = 0; corner < 8; ++corner) {
                Vec3 c{(corner & 1) ? bmax.x : bmin.x,
                       (corner & 2) ? bmax.y : bmin.y,
                       (corner & 4) ? bmax.z : bmin.z};
                box.expand(apply_affine_point(rm, c));
            }
            bmin = box.bmin;
            bmax = box.bmax;
        } else {
            box.expand(bmin);
            box.expand(bmax);
        }
        t.v0[0] = bmin.x; t.v0[1] = bmin.y; t.v0[2] = bmin.z;
        t.e1[0] = bmax.x; t.e1[1] = bmax.y; t.e1[2] = bmax.z;
        t.e2[0] = 0.0f;   t.e2[1] = 0.0f;   t.e2[2] = 0.0f;
        t.mask_and_flags |= kBvhPrimIsAabb;
        if (out_raw_coords) {
            out_raw_coords[0][0] = bmin.x; out_raw_coords[0][1] = bmin.y; out_raw_coords[0][2] = bmin.z;
            out_raw_coords[1][0] = bmax.x; out_raw_coords[1][1] = bmax.y; out_raw_coords[1][2] = bmax.z;
            out_raw_coords[2][0] = 0.0f;   out_raw_coords[2][1] = 0.0f;   out_raw_coords[2][2] = 0.0f;
        }
    } else {
        if (!g.vertex_data) return false;
        uint32_t i0 = prim_index * 3u;
        uint32_t i1 = i0 + 1u;
        uint32_t i2 = i0 + 2u;
        if (g.index_type == BlasIndexType::Uint16) {
            if (!g.index_data) return false;
            const auto* idx16 = static_cast<const uint16_t*>(g.index_data);
            i0 = idx16[prim_index * 3u + 0u];
            i1 = idx16[prim_index * 3u + 1u];
            i2 = idx16[prim_index * 3u + 2u];
        } else if (g.index_type == BlasIndexType::Uint32) {
            if (!g.index_data) return false;
            const auto* idx32 = static_cast<const uint32_t*>(g.index_data);
            i0 = idx32[prim_index * 3u + 0u];
            i1 = idx32[prim_index * 3u + 1u];
            i2 = idx32[prim_index * 3u + 2u];
        }
        if (g.vertex_count > 0u &&
            (i0 >= g.vertex_count || i1 >= g.vertex_count || i2 >= g.vertex_count)) {
            return false;
        }
        const Vec3 v0 = read_blas_vertex(g, i0);
        const Vec3 v1 = read_blas_vertex(g, i1);
        const Vec3 v2 = read_blas_vertex(g, i2);
        const Vec3 e1 = v1 - v0;
        const Vec3 e2 = v2 - v0;
        t.v0[0] = v0.x; t.v0[1] = v0.y; t.v0[2] = v0.z;
        t.e1[0] = e1.x; t.e1[1] = e1.y; t.e1[2] = e1.z;
        t.e2[0] = e2.x; t.e2[1] = e2.y; t.e2[2] = e2.z;
        box.expand(v0);
        box.expand(v1);
        box.expand(v2);
        if (out_raw_coords) {
            out_raw_coords[0][0] = v0.x; out_raw_coords[0][1] = v0.y; out_raw_coords[0][2] = v0.z;
            out_raw_coords[1][0] = v1.x; out_raw_coords[1][1] = v1.y; out_raw_coords[1][2] = v1.z;
            out_raw_coords[2][0] = v2.x; out_raw_coords[2][1] = v2.y; out_raw_coords[2][2] = v2.z;
        }
    }

    *out_tri = t;
    if (out_box) *out_box = box;
    return true;
}

[[nodiscard]] bool intersect_ray_aabb(const Vec3& orig,
                                      const Vec3& dir,
                                      const Vec3& inv_dir,
                                      const float bmin[3],
                                      const float bmax[3],
                                      float tmin,
                                      float tmax,
                                      float* out_tnear) noexcept {
    float t0 = tmin;
    float t1 = tmax;
    for (int a = 0; a < 3; ++a) {
        if (std::fabs(dir[a]) <= 1e-30f) {
            if (orig[a] < bmin[a] || orig[a] > bmax[a]) return false;
            continue;
        }
        const float d0 = (bmin[a] - orig[a]) * inv_dir[a];
        const float d1 = (bmax[a] - orig[a]) * inv_dir[a];
        const float near_a = std::min(d0, d1);
        const float far_a = std::max(d0, d1);
        t0 = std::max(t0, near_a);
        t1 = std::min(t1, far_a);
        if (t1 < t0) return false;
    }
    if (out_tnear) *out_tnear = t0;
    return true;
}

[[nodiscard]] Vec3 safe_inv_dir(const Vec3& dir) noexcept {
    constexpr float kInf = 1e30f;
    return {
        (std::fabs(dir.x) > 1e-30f) ? (1.0f / dir.x) : ((dir.x < 0.0f) ? -kInf : kInf),
        (std::fabs(dir.y) > 1e-30f) ? (1.0f / dir.y) : ((dir.y < 0.0f) ? -kInf : kInf),
        (std::fabs(dir.z) > 1e-30f) ? (1.0f / dir.z) : ((dir.z < 0.0f) ? -kInf : kInf),
    };
}

// ============================================================================
// Adreno 750 Hardware BVH8 Quantization & BVH2->BVH8 Collapse Helpers
// ============================================================================

[[nodiscard]] inline uint32_t f32_to_bits(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

[[nodiscard]] inline float bits_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

/// Converts FP32 to bfloat16 rounded strictly toward -infinity so `bf16_to_float(out) <= x`.
[[nodiscard]] uint16_t float_to_bf16_round_down(float x) noexcept {
    if (x == 0.0f) return 0x0000u; // Normalize -0.0f -> +0.0f
    const uint32_t bits = f32_to_bits(x);
    uint16_t hi = static_cast<uint16_t>(bits >> 16u);
    if (!std::isfinite(x)) return hi;
    if ((bits & 0x0000ffffu) == 0u) return hi; // Already exact in bfloat16
    if ((bits & 0x80000000u) == 0u) {
        // Positive: truncating low 16 bits moves toward 0 == toward -inf.
        return hi;
    }
    // Negative with non-zero low 16 bits: increment magnitude by 1 bf16 ULP toward -inf.
    if (hi < 0xff80u) ++hi;
    return hi;
}

[[nodiscard]] inline float bf16_to_float(uint16_t bf16) noexcept {
    return bits_to_f32(static_cast<uint32_t>(bf16) << 16u);
}

struct alignas(64) HwBvh8RawNode {
    uint8_t bytes[64]{};
};
static_assert(sizeof(HwBvh8RawNode) == 64u, "HwBvh8RawNode must be 64 bytes");

void quantize_hw_bvh8_internal_node(HwBvh8InternalNode* out,
                                    uint32_t first_child_id,
                                    const Aabb child_boxes[8],
                                    uint32_t child_count,
                                    bool is_tlas) noexcept {
    std::memset(static_cast<void*>(out), 0, sizeof(HwBvh8InternalNode));
    out->id = first_child_id;
    out->child_count = static_cast<uint8_t>(std::min<uint32_t>(child_count, 8u));
    out->type_flags = is_tlas ? static_cast<uint16_t>(kHwNodeTypeTlas >> 16u) : 0u;

    // Mark unused slots strictly inverted (`min = 0xff, max = 0x00`) per A750 HW spec.
    for (uint32_t c = out->child_count; c < 8u; ++c) {
        for (int a = 0; a < 3; ++a) {
            out->mantissas[c][0][a] = 0xffu;
            out->mantissas[c][1][a] = 0x00u;
        }
    }

    if (out->child_count == 0u) {
        out->exponents[0] = 8u;
        out->exponents[1] = 8u;
        out->exponents[2] = 8u;
        return;
    }

    Aabb parent_box{};
    for (uint32_t c = 0u; c < out->child_count; ++c) {
        parent_box.expand(child_boxes[c]);
    }
    if (!parent_box.valid()) {
        parent_box.bmin = {0.0f, 0.0f, 0.0f};
        parent_box.bmax = {0.0f, 0.0f, 0.0f};
    }

    for (int a = 0; a < 3; ++a) {
        const uint16_t base_bf16 = float_to_bf16_round_down(parent_box.bmin[a]);
        const float base_f = bf16_to_float(base_bf16);
        out->bases[a] = base_bf16;

        const double span = static_cast<double>(parent_box.bmax[a]) - static_cast<double>(base_f);
        int exp_i = 8; // Minimum normal power-of-2 step: 2^(8 - 134) = 2^-126 (avoids subnormals/FTZ)
        if (span > 0.0) {
            int raw_e = 0;
            (void)std::frexp(span, &raw_e);
            exp_i = std::clamp(raw_e + 126, 8, 254);
            while (exp_i < 254 &&
                   (base_f + 255.0f * std::ldexp(1.0f, exp_i - 134)) < parent_box.bmax[a]) {
                ++exp_i;
            }
        }
        out->exponents[a] = static_cast<uint8_t>(exp_i);

        const float scale_f = std::ldexp(1.0f, exp_i - 134);
        const double step_d = static_cast<double>(scale_f);

        for (uint32_t c = 0u; c < out->child_count; ++c) {
            const float cmin = child_boxes[c].bmin[a];
            const float cmax = child_boxes[c].bmax[a];

            const double dmin = static_cast<double>(cmin) - static_cast<double>(base_f);
            int qmin = (dmin <= 0.0) ? 0 : static_cast<int>(std::floor(dmin / step_d));
            qmin = std::clamp(qmin, 0, 255);
            while (qmin > 0 && (base_f + static_cast<float>(qmin) * scale_f) > cmin) {
                --qmin;
            }

            const double dmax = static_cast<double>(cmax) - static_cast<double>(base_f);
            int qmax = (dmax <= 0.0) ? 0 : static_cast<int>(std::ceil(dmax / step_d));
            qmax = std::clamp(qmax, 0, 255);
            while (qmax < 255 && (base_f + static_cast<float>(qmax) * scale_f) < cmax) {
                ++qmax;
            }
            if (qmax < qmin) qmax = qmin;

            out->mantissas[c][0][a] = static_cast<uint8_t>(qmin);
            out->mantissas[c][1][a] = static_cast<uint8_t>(qmax);
        }
    }
}

void build_hw_bvh8_from_bvh2(
    const std::vector<Bvh2Node>& bvh2_nodes,
    uint32_t prim_count,
    bool is_tlas,
    const std::function<Aabb(uint32_t prim_idx)>& get_prim_box,
    const std::function<void(uint32_t prim_idx, HwBvh8LeafNode* out_leaf)>& fill_leaf,
    std::vector<HwBvh8RawNode>* out_hw_nodes) {
    out_hw_nodes->clear();

    if (prim_count == 0u || bvh2_nodes.empty()) {
        HwBvh8InternalNode empty_root{};
        Aabb dummy[8]{};
        quantize_hw_bvh8_internal_node(&empty_root, 0u, dummy, 0u, is_tlas);
        HwBvh8RawNode raw{};
        std::memcpy(raw.bytes, &empty_root, sizeof(empty_root));
        out_hw_nodes->push_back(raw);
        return;
    }

    if (prim_count == 1u) {
        HwBvh8LeafNode leaf{};
        fill_leaf(0u, &leaf);
        HwBvh8RawNode raw{};
        std::memcpy(raw.bytes, &leaf, sizeof(leaf));
        out_hw_nodes->push_back(raw);
        return;
    }

    struct CollapseItem {
        enum class Kind : uint8_t { Bvh2Subtree, PrimRange, SinglePrim };
        Kind kind = Kind::Bvh2Subtree;
        uint32_t bvh2_node = 0u;
        uint32_t prim_start = 0u;
        uint32_t prim_count = 0u;
        Aabb bounds{};
    };

    auto box_of_bvh2 = [&](uint32_t ni) noexcept -> Aabb {
        Aabb b{};
        b.bmin = {bvh2_nodes[ni].bmin[0], bvh2_nodes[ni].bmin[1], bvh2_nodes[ni].bmin[2]};
        b.bmax = {bvh2_nodes[ni].bmax[0], bvh2_nodes[ni].bmax[1], bvh2_nodes[ni].bmax[2]};
        return b;
    };

    auto box_of_range = [&](uint32_t start, uint32_t cnt) -> Aabb {
        Aabb b{};
        for (uint32_t k = 0u; k < cnt; ++k) b.expand(get_prim_box(start + k));
        return b;
    };

    auto make_bvh2_item = [&](uint32_t ni) -> CollapseItem {
        CollapseItem it{};
        const Bvh2Node& n = bvh2_nodes[ni];
        if (n.is_leaf()) {
            const uint32_t first = n.first_prim();
            const uint32_t cnt = n.prim_count();
            if (cnt <= 1u) {
                it.kind = CollapseItem::Kind::SinglePrim;
                it.prim_start = first;
                it.prim_count = 1u;
                it.bounds = get_prim_box(first);
            } else {
                it.kind = CollapseItem::Kind::PrimRange;
                it.prim_start = first;
                it.prim_count = cnt;
                it.bounds = box_of_bvh2(ni);
            }
        } else {
            it.kind = CollapseItem::Kind::Bvh2Subtree;
            it.bvh2_node = ni;
            it.bounds = box_of_bvh2(ni);
        }
        return it;
    };

    auto expand_slot_delta = [](const CollapseItem& it) noexcept -> uint32_t {
        if (it.kind == CollapseItem::Kind::SinglePrim) return UINT32_MAX;
        if (it.kind == CollapseItem::Kind::Bvh2Subtree) return 1u; // 1 -> 2
        if (it.prim_count <= 8u) return it.prim_count - 1u;        // 1 -> cnt leaves
        return 1u;                                                  // split range in half
    };

    auto expand_into = [&](const CollapseItem& it, std::vector<CollapseItem>& dst) {
        if (it.kind == CollapseItem::Kind::Bvh2Subtree) {
            const Bvh2Node& n = bvh2_nodes[it.bvh2_node];
            dst.push_back(make_bvh2_item(n.left_child()));
            dst.push_back(make_bvh2_item(n.right_child()));
        } else if (it.kind == CollapseItem::Kind::PrimRange) {
            if (it.prim_count <= 8u) {
                for (uint32_t k = 0u; k < it.prim_count; ++k) {
                    CollapseItem leaf_it{};
                    leaf_it.kind = CollapseItem::Kind::SinglePrim;
                    leaf_it.prim_start = it.prim_start + k;
                    leaf_it.prim_count = 1u;
                    leaf_it.bounds = get_prim_box(leaf_it.prim_start);
                    dst.push_back(leaf_it);
                }
            } else {
                const uint32_t half = it.prim_count / 2u;
                CollapseItem a{};
                a.kind = (half == 1u) ? CollapseItem::Kind::SinglePrim
                                      : CollapseItem::Kind::PrimRange;
                a.prim_start = it.prim_start;
                a.prim_count = half;
                a.bounds = box_of_range(a.prim_start, a.prim_count);

                CollapseItem b{};
                b.kind = ((it.prim_count - half) == 1u) ? CollapseItem::Kind::SinglePrim
                                                        : CollapseItem::Kind::PrimRange;
                b.prim_start = it.prim_start + half;
                b.prim_count = it.prim_count - half;
                b.bounds = box_of_range(b.prim_start, b.prim_count);
                dst.push_back(a);
                dst.push_back(b);
            }
        }
    };

    out_hw_nodes->reserve(static_cast<size_t>(prim_count) * 2u);
    out_hw_nodes->emplace_back(); // Slot 0 = root

    struct QueueEntry {
        uint32_t hw_idx = 0u;
        CollapseItem item{};
    };
    std::vector<QueueEntry> queue;
    queue.reserve(static_cast<size_t>(prim_count) * 2u);
    queue.push_back({0u, make_bvh2_item(0u)});

    for (size_t q_head = 0u; q_head < queue.size(); ++q_head) {
        const uint32_t hw_idx = queue[q_head].hw_idx;
        const CollapseItem item = queue[q_head].item;

        if (item.kind == CollapseItem::Kind::SinglePrim) {
            HwBvh8LeafNode leaf{};
            fill_leaf(item.prim_start, &leaf);
            std::memcpy((*out_hw_nodes)[hw_idx].bytes, &leaf, sizeof(leaf));
            continue;
        }

        // Expand root item into initial children, then greedily expand the largest-surface-area
        // child until 8 children are reached or all remaining children are leaves / cannot fit.
        std::vector<CollapseItem> children;
        children.reserve(8u);
        expand_into(item, children);

        while (children.size() < 8u) {
            int best_i = -1;
            float best_area = -1.0f;
            for (size_t i = 0u; i < children.size(); ++i) {
                const uint32_t delta = expand_slot_delta(children[i]);
                if (delta == UINT32_MAX || children.size() + delta > 8u) continue;
                const float area = children[i].bounds.half_area();
                if (area > best_area) {
                    best_area = area;
                    best_i = static_cast<int>(i);
                }
            }
            if (best_i < 0) break;

            const CollapseItem to_expand = children[static_cast<size_t>(best_i)];
            children.erase(children.begin() + best_i);
            expand_into(to_expand, children);
        }

        const uint32_t child_count = static_cast<uint32_t>(children.size());
        const uint32_t first_child_id = static_cast<uint32_t>(out_hw_nodes->size());
        out_hw_nodes->resize(out_hw_nodes->size() + child_count);

        Aabb child_boxes[8]{};
        for (uint32_t c = 0u; c < child_count; ++c) {
            child_boxes[c] = children[c].bounds;
            queue.push_back({first_child_id + c, children[c]});
        }

        HwBvh8InternalNode internal{};
        quantize_hw_bvh8_internal_node(&internal, first_child_id, child_boxes, child_count, is_tlas);
        std::memcpy((*out_hw_nodes)[hw_idx].bytes, &internal, sizeof(internal));
    }
}

// ============================================================================
// Tessellation Helper Routines
// ============================================================================

inline void emit_tri(std::vector<uint32_t>& indices,
                     uint32_t a,
                     uint32_t b,
                     uint32_t c,
                     Winding winding) {
    if (winding == Winding::CounterClockwise) {
        indices.push_back(a);
        indices.push_back(b);
        indices.push_back(c);
    } else {
        indices.push_back(a);
        indices.push_back(c);
        indices.push_back(b);
    }
}

/// Watertight, crack-free 1D strip stitcher between an outer edge (`M >= 1` segments,
/// `M + 1` vertices) and a parallel inner edge (`K >= 0` segments, `K + 1` vertices).
/// Both `outer_t` and `inner_t` must be monotonically non-decreasing in `[0, 1]`.
void stitch_edge_strip(std::vector<uint32_t>& indices,
                       const std::vector<uint32_t>& outer_verts,
                       const std::vector<float>& outer_t,
                       const std::vector<uint32_t>& inner_verts,
                       const std::vector<float>& inner_t,
                       Winding winding) {
    if (outer_verts.size() < 2u || inner_verts.empty()) return;
    const size_t M = outer_verts.size() - 1u;
    const size_t K = inner_verts.size() - 1u;

    size_t oi = 0u;
    size_t ii = 0u;
    while (oi < M || ii < K) {
        if (ii == K) {
            emit_tri(indices, outer_verts[oi], outer_verts[oi + 1u], inner_verts[ii], winding);
            ++oi;
        } else if (oi == M) {
            emit_tri(indices, outer_verts[oi], inner_verts[ii + 1u], inner_verts[ii], winding);
            ++ii;
        } else {
            const float mid_o = outer_t[oi] + outer_t[oi + 1u];
            const float mid_i = inner_t[ii] + inner_t[ii + 1u];
            if (mid_o <= mid_i) {
                emit_tri(indices, outer_verts[oi], outer_verts[oi + 1u], inner_verts[ii], winding);
                ++oi;
            } else {
                emit_tri(indices, outer_verts[oi], inner_verts[ii + 1u], inner_verts[ii], winding);
                ++ii;
            }
        }
    }
}

void tessellate_single_quad(uint32_t patch_id,
                            const float edge_raw[4],
                            const float inside_raw[2],
                            float max_factor,
                            PartitionMode mode,
                            Winding winding,
                            std::vector<TessellatedVertex>& verts,
                            std::vector<uint32_t>& indices) {
    // edge[0]: u=0 (left, v: 0->1), edge[1]: v=0 (bottom, u: 0->1),
    // edge[2]: u=1 (right, v: 0->1), edge[3]: v=1 (top, u: 0->1).
    std::vector<float> e_coords[4];
    uint32_t e_segs[4]{};
    for (int e = 0; e < 4; ++e) {
        e_segs[e] = ComputeTessellationEngine::compute_edge_subdivisions(
            edge_raw[e], max_factor, mode, &e_coords[e]);
    }

    std::vector<float> in_u_coords, in_v_coords;
    uint32_t nu = ComputeTessellationEngine::compute_edge_subdivisions(
        inside_raw[0], max_factor, mode, &in_u_coords);
    uint32_t nv = ComputeTessellationEngine::compute_edge_subdivisions(
        inside_raw[1], max_factor, mode, &in_v_coords);

    const bool all_unit = (nu == 1u && nv == 1u && e_segs[0] == 1u && e_segs[1] == 1u &&
                           e_segs[2] == 1u && e_segs[3] == 1u);
    if (all_unit) {
        const uint32_t base = static_cast<uint32_t>(verts.size());
        verts.push_back(TessellatedVertex{patch_id, 0.0f, 0.0f, 0.0f});
        verts.push_back(TessellatedVertex{patch_id, 1.0f, 0.0f, 0.0f});
        verts.push_back(TessellatedVertex{patch_id, 1.0f, 1.0f, 0.0f});
        verts.push_back(TessellatedVertex{patch_id, 0.0f, 1.0f, 0.0f});
        emit_tri(indices, base + 0u, base + 1u, base + 2u, winding);
        emit_tri(indices, base + 0u, base + 2u, base + 3u, winding);
        return;
    }

    // Ensure at least 1 interior ring point along each axis whenever any subdivision occurs.
    if (nu < 2u) {
        nu = 2u;
        in_u_coords = {0.0f, 0.5f, 1.0f};
    }
    if (nv < 2u) {
        nv = 2u;
        in_v_coords = {0.0f, 0.5f, 1.0f};
    }

    // 1. Allocate the 4 shared outer corners: c00=(0,0), c10=(1,0), c11=(1,1), c01=(0,1).
    const uint32_t c00 = static_cast<uint32_t>(verts.size());
    verts.push_back(TessellatedVertex{patch_id, 0.0f, 0.0f, 0.0f});
    const uint32_t c10 = static_cast<uint32_t>(verts.size());
    verts.push_back(TessellatedVertex{patch_id, 1.0f, 0.0f, 0.0f});
    const uint32_t c11 = static_cast<uint32_t>(verts.size());
    verts.push_back(TessellatedVertex{patch_id, 1.0f, 1.0f, 0.0f});
    const uint32_t c01 = static_cast<uint32_t>(verts.size());
    verts.push_back(TessellatedVertex{patch_id, 0.0f, 1.0f, 0.0f});

    // 2. Allocate outer edge interior vertices along CCW boundary:
    //    bottom (edge[1]: c00 -> c10), right (edge[2]: c10 -> c11),
    //    top (edge[3]: c11 -> c01), left (edge[0]: c01 -> c00).
    auto build_outer_edge = [&](uint32_t v_start,
                                uint32_t v_end,
                                const std::vector<float>& coords,
                                bool reverse,
                                auto make_uv) {
        const size_t n = coords.size();
        std::vector<uint32_t> edge_v(n);
        std::vector<float> edge_t(n);
        edge_v[0] = v_start;
        edge_t[0] = 0.0f;
        edge_v[n - 1u] = v_end;
        edge_t[n - 1u] = 1.0f;
        for (size_t k = 1u; k + 1u < n; ++k) {
            const float param = reverse ? (1.0f - coords[n - 1u - k]) : coords[k];
            const auto uv = make_uv(param);
            edge_v[k] = static_cast<uint32_t>(verts.size());
            edge_t[k] = param;
            verts.push_back(TessellatedVertex{patch_id, uv.first, uv.second, 0.0f});
        }
        return std::make_pair(std::move(edge_v), std::move(edge_t));
    };

    const auto [bot_v, bot_t] = build_outer_edge(
        c00, c10, e_coords[1], false, [](float t) { return std::make_pair(t, 0.0f); });
    const auto [right_v, right_t] = build_outer_edge(
        c10, c11, e_coords[2], false, [](float t) { return std::make_pair(1.0f, t); });
    const auto [top_v, top_t] = build_outer_edge(
        c11, c01, e_coords[3], true, [](float t) { return std::make_pair(1.0f - t, 1.0f); });
    const auto [left_v, left_t] = build_outer_edge(
        c01, c00, e_coords[0], true, [](float t) { return std::make_pair(0.0f, 1.0f - t); });

    // 3. Allocate interior grid `(nu - 1) x (nv - 1)` for `i in [1..nu-1], j in [1..nv-1]`.
    const uint32_t iw = nu - 1u;
    const uint32_t ih = nv - 1u;
    const uint32_t inner_base = static_cast<uint32_t>(verts.size());
    for (uint32_t j = 0u; j < ih; ++j) {
        const float v = in_v_coords[j + 1u];
        for (uint32_t i = 0u; i < iw; ++i) {
            const float u = in_u_coords[i + 1u];
            verts.push_back(TessellatedVertex{patch_id, u, v, 0.0f});
        }
    }
    auto inner_idx = [inner_base, iw](uint32_t i, uint32_t j) noexcept {
        return inner_base + j * iw + i;
    };

    // 4. Triangulate interior quads.
    for (uint32_t j = 0u; j + 1u < ih; ++j) {
        for (uint32_t i = 0u; i + 1u < iw; ++i) {
            const uint32_t v00 = inner_idx(i, j);
            const uint32_t v10 = inner_idx(i + 1u, j);
            const uint32_t v11 = inner_idx(i + 1u, j + 1u);
            const uint32_t v01 = inner_idx(i, j + 1u);
            emit_tri(indices, v00, v10, v11, winding);
            emit_tri(indices, v00, v11, v01, winding);
        }
    }

    // 5. Stitch the 4 outer edges against the 4 sides of the interior grid boundary.
    // Bottom side: inner row j = 0, i = 0 .. iw - 1
    {
        std::vector<uint32_t> iv(iw);
        std::vector<float> it(iw);
        for (uint32_t i = 0u; i < iw; ++i) {
            iv[i] = inner_idx(i, 0u);
            it[i] = in_u_coords[i + 1u];
        }
        stitch_edge_strip(indices, bot_v, bot_t, iv, it, winding);
    }
    // Right side: inner col i = iw - 1, j = 0 .. ih - 1
    {
        std::vector<uint32_t> iv(ih);
        std::vector<float> it(ih);
        for (uint32_t j = 0u; j < ih; ++j) {
            iv[j] = inner_idx(iw - 1u, j);
            it[j] = in_v_coords[j + 1u];
        }
        stitch_edge_strip(indices, right_v, right_t, iv, it, winding);
    }
    // Top side: inner row j = ih - 1, i = iw - 1 down to 0 (parameter = 1 - u)
    {
        std::vector<uint32_t> iv(iw);
        std::vector<float> it(iw);
        for (uint32_t k = 0u; k < iw; ++k) {
            const uint32_t i = (iw - 1u) - k;
            iv[k] = inner_idx(i, ih - 1u);
            it[k] = 1.0f - in_u_coords[i + 1u];
        }
        stitch_edge_strip(indices, top_v, top_t, iv, it, winding);
    }
    // Left side: inner col i = 0, j = ih - 1 down to 0 (parameter = 1 - v)
    {
        std::vector<uint32_t> iv(ih);
        std::vector<float> it(ih);
        for (uint32_t k = 0u; k < ih; ++k) {
            const uint32_t j = (ih - 1u) - k;
            iv[k] = inner_idx(0u, j);
            it[k] = 1.0f - in_v_coords[j + 1u];
        }
        stitch_edge_strip(indices, left_v, left_t, iv, it, winding);
    }
}

void tessellate_single_triangle(uint32_t patch_id,
                                const float edge_raw[3],
                                float inside_raw,
                                float max_factor,
                                PartitionMode mode,
                                Winding winding,
                                std::vector<TessellatedVertex>& verts,
                                std::vector<uint32_t>& indices) {
    // Metal triangle domain corners (CCW in (u,v)):
    //   A = (0, 0, 1), B = (1, 0, 0), C = (0, 1, 0)
    //   side 0 (A -> B): v == 0 -> edge[1]
    //   side 1 (B -> C): w == 0 -> edge[2]
    //   side 2 (C -> A): u == 0 -> edge[0]
    std::vector<float> e_coords[3];
    uint32_t e_segs[3]{};
    for (int e = 0; e < 3; ++e) {
        e_segs[e] = ComputeTessellationEngine::compute_edge_subdivisions(
            edge_raw[e], max_factor, mode, &e_coords[e]);
    }

    std::vector<float> in_coords;
    uint32_t n_in = ComputeTessellationEngine::compute_edge_subdivisions(
        inside_raw, max_factor, mode, &in_coords);

    if (n_in == 1u && e_segs[0] == 1u && e_segs[1] == 1u && e_segs[2] == 1u) {
        const uint32_t base = static_cast<uint32_t>(verts.size());
        verts.push_back(TessellatedVertex{patch_id, 0.0f, 0.0f, 1.0f});
        verts.push_back(TessellatedVertex{patch_id, 1.0f, 0.0f, 0.0f});
        verts.push_back(TessellatedVertex{patch_id, 0.0f, 1.0f, 0.0f});
        emit_tri(indices, base + 0u, base + 1u, base + 2u, winding);
        return;
    }

    if (n_in < 2u) {
        n_in = 2u;
        in_coords = {0.0f, 0.5f, 1.0f};
    }

    struct Ring {
        std::vector<uint32_t> side_v[3];
        std::vector<float> side_t[3];
    };

    auto push_bary = [&](float u, float v, float w) -> uint32_t {
        const uint32_t id = static_cast<uint32_t>(verts.size());
        verts.push_back(TessellatedVertex{patch_id, u, v, w});
        return id;
    };

    const uint32_t num_inner_rings = n_in / 2u;
    std::vector<Ring> rings(num_inner_rings + 1u);

    // Ring 0 (outer boundary): corners A, B, C + 3 independent edge subdivisions.
    const uint32_t vA = push_bary(0.0f, 0.0f, 1.0f);
    const uint32_t vB = push_bary(1.0f, 0.0f, 0.0f);
    const uint32_t vC = push_bary(0.0f, 1.0f, 0.0f);

    const uint32_t corner_ids[3] = {vA, vB, vC};
    const int side_edge_map[3] = {1, 2, 0}; // side 0 -> edge[1], side 1 -> edge[2], side 2 -> edge[0]
    const float corner_bary[3][3] = {
        {0.0f, 0.0f, 1.0f}, // A
        {1.0f, 0.0f, 0.0f}, // B
        {0.0f, 1.0f, 0.0f}, // C
    };

    for (int s = 0; s < 3; ++s) {
        const int e = side_edge_map[s];
        const auto& ec = e_coords[e];
        const size_t n = ec.size();
        rings[0].side_v[s].resize(n);
        rings[0].side_t[s].resize(n);
        rings[0].side_v[s][0] = corner_ids[s];
        rings[0].side_t[s][0] = 0.0f;
        rings[0].side_v[s][n - 1u] = corner_ids[(s + 1) % 3];
        rings[0].side_t[s][n - 1u] = 1.0f;
        const float* p0 = corner_bary[s];
        const float* p1 = corner_bary[(s + 1) % 3];
        for (size_t k = 1u; k + 1u < n; ++k) {
            const float t = ec[k];
            const float u = p0[0] * (1.0f - t) + p1[0] * t;
            const float v = p0[1] * (1.0f - t) + p1[1] * t;
            const float w = std::max(0.0f, 1.0f - u - v);
            rings[0].side_v[s][k] = push_bary(u, v, w);
            rings[0].side_t[s][k] = t;
        }
    }

    // Concentric inner rings r = 1 .. num_inner_rings.
    for (uint32_t r = 1u; r <= num_inner_rings; ++r) {
        const uint32_t segs = n_in - 2u * r;
        if (segs == 0u) {
            // Even `n_in`: innermost ring is the single centroid point (1/3, 1/3, 1/3).
            const uint32_t vc = push_bary(1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f);
            for (int s = 0; s < 3; ++s) {
                rings[r].side_v[s] = {vc};
                rings[r].side_t[s] = {0.5f};
            }
            continue;
        }

        const float t_inset = in_coords[r];
        const float d = (2.0f / 3.0f) * t_inset;
        const float peak = 1.0f - 2.0f * d;
        const float rc[3][3] = {
            {d, d, peak}, // inner A
            {peak, d, d}, // inner B
            {d, peak, d}, // inner C
        };
        const uint32_t rc_id[3] = {
            push_bary(rc[0][0], rc[0][1], rc[0][2]),
            push_bary(rc[1][0], rc[1][1], rc[1][2]),
            push_bary(rc[2][0], rc[2][1], rc[2][2]),
        };

        const float span_t = std::max(1e-6f, in_coords[n_in - r] - in_coords[r]);
        for (int s = 0; s < 3; ++s) {
            rings[r].side_v[s].resize(segs + 1u);
            rings[r].side_t[s].resize(segs + 1u);
            rings[r].side_v[s][0] = rc_id[s];
            rings[r].side_t[s][0] = 0.0f;
            rings[r].side_v[s][segs] = rc_id[(s + 1) % 3];
            rings[r].side_t[s][segs] = 1.0f;
            const float* p0 = rc[s];
            const float* p1 = rc[(s + 1) % 3];
            for (uint32_t k = 1u; k < segs; ++k) {
                const float local_t = (in_coords[r + k] - in_coords[r]) / span_t;
                const float u = p0[0] * (1.0f - local_t) + p1[0] * local_t;
                const float v = p0[1] * (1.0f - local_t) + p1[1] * local_t;
                const float w = std::max(0.0f, 1.0f - u - v);
                rings[r].side_v[s][k] = push_bary(u, v, w);
                rings[r].side_t[s][k] = local_t;
            }
        }
    }

    // Stitch every adjacent ring pair along all 3 sides.
    for (uint32_t r = 0u; r < num_inner_rings; ++r) {
        const bool inner_is_point = (rings[r + 1u].side_v[0].size() == 1u);
        for (int s = 0; s < 3; ++s) {
            if (inner_is_point) {
                stitch_edge_strip(indices,
                                  rings[r].side_v[s],
                                  rings[r].side_t[s],
                                  rings[r + 1u].side_v[s],
                                  rings[r + 1u].side_t[s],
                                  winding);
            } else {
                // Map inner ring parameter `[0, 1]` into `(t_in, 1 - t_in)` so strip diagonals stay symmetric.
                const float margin = 0.15f;
                const auto& raw_it = rings[r + 1u].side_t[s];
                std::vector<float> mapped_it(raw_it.size());
                for (size_t k = 0u; k < raw_it.size(); ++k) {
                    mapped_it[k] = margin + raw_it[k] * (1.0f - 2.0f * margin);
                }
                stitch_edge_strip(indices,
                                  rings[r].side_v[s],
                                  rings[r].side_t[s],
                                  rings[r + 1u].side_v[s],
                                  mapped_it,
                                  winding);
            }
        }
    }

    // Odd `n_in`: emit the innermost center triangle (segs == 1).
    if ((n_in & 1u) != 0u) {
        const auto& last = rings[num_inner_rings];
        emit_tri(indices, last.side_v[0][0], last.side_v[1][0], last.side_v[2][0], winding);
    }
}

} // namespace

// ============================================================================
// Common Utility Implementations (IEEE 754 FP16 & FIPS 180-4 SHA-256)
// ============================================================================

float half_to_float(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp = (h >> 10u) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t bits = 0u;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Subnormal half -> normalized float32
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1u;
                --e;
            }
            m &= 0x03ffu;
            bits = sign | (e << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13u);
        if (mant != 0u) bits |= 0x00400000u; // preserve quiet NaN payload
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23u) | (mant << 13u);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint16_t float_to_half(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16u) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xffu) - 127;
    const uint32_t mant = bits & 0x007fffffu;

    if (exp == 128) {
        // Inf / NaN
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7c00u);
        return static_cast<uint16_t>(sign | 0x7e00u | static_cast<uint16_t>(mant >> 13u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7c00u); // overflow to Inf
    }
    if (exp < -24) {
        return sign; // underflow to signed zero
    }
    if (exp < -14) {
        // Subnormal half with round-to-nearest-even
        const uint32_t full_m = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        uint32_t half_m = full_m >> shift;
        const uint32_t rem = full_m & ((1u << shift) - 1u);
        const uint32_t half_bit = 1u << (shift - 1u);
        if (rem > half_bit || (rem == half_bit && (half_m & 1u) != 0u)) {
            ++half_m;
        }
        return static_cast<uint16_t>(sign | half_m);
    }

    uint32_t h_exp = static_cast<uint32_t>(exp + 15);
    uint32_t h_mant = mant >> 13u;
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u) != 0u)) {
        ++h_mant;
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            ++h_exp;
            if (h_exp >= 31u) return static_cast<uint16_t>(sign | 0x7c00u);
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10u) | h_mant);
}

std::array<uint8_t, 32> sha256(const void* data, size_t size) noexcept {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };

    auto rotr = [](uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    };

    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };

    auto compress = [&](const uint8_t block[64]) noexcept {
        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24u) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16u) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8u) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    };

    const auto* bytes = static_cast<const uint8_t*>(data);
    size_t pos = 0u;
    while (pos + 64u <= size) {
        compress(bytes + pos);
        pos += 64u;
    }

    uint8_t tail[128]{};
    const size_t rem = size - pos;
    if (rem > 0u && bytes != nullptr) {
        std::memcpy(tail, bytes + pos, rem);
    }
    tail[rem] = 0x80u;
    const size_t pad_blocks = (rem + 1u + 8u <= 64u) ? 1u : 2u;
    const size_t total_tail = pad_blocks * 64u;
    const uint64_t bit_len = static_cast<uint64_t>(size) * 8ull;
    for (int i = 0; i < 8; ++i) {
        tail[total_tail - 1u - static_cast<size_t>(i)] =
            static_cast<uint8_t>((bit_len >> (static_cast<uint32_t>(i) * 8u)) & 0xffu);
    }
    compress(tail);
    if (pad_blocks == 2u) compress(tail + 64u);

    std::array<uint8_t, 32> digest{};
    for (int i = 0; i < 8; ++i) {
        digest[static_cast<size_t>(i) * 4u + 0u] = static_cast<uint8_t>((state[i] >> 24u) & 0xffu);
        digest[static_cast<size_t>(i) * 4u + 1u] = static_cast<uint8_t>((state[i] >> 16u) & 0xffu);
        digest[static_cast<size_t>(i) * 4u + 2u] = static_cast<uint8_t>((state[i] >> 8u) & 0xffu);
        digest[static_cast<size_t>(i) * 4u + 3u] = static_cast<uint8_t>(state[i] & 0xffu);
    }
    return digest;
}

std::array<uint8_t, 32> sha256_string(const std::string& s) noexcept {
    return sha256(s.data(), s.size());
}

// ============================================================================
// 1. BindlessDescriptorHeap & ArgumentBufferLayout Implementation
// ============================================================================

SizeAndAlign metal_data_type_size_and_align(MetalDataType type) noexcept {
    switch (type) {
    case MetalDataType::Bool:
    case MetalDataType::Char:
    case MetalDataType::UChar:
    case MetalDataType::R8Unorm:
    case MetalDataType::R8Snorm:
        return {1u, 1u};
    case MetalDataType::Bool2:
    case MetalDataType::Char2:
    case MetalDataType::UChar2:
    case MetalDataType::Short:
    case MetalDataType::UShort:
    case MetalDataType::Half:
    case MetalDataType::BFloat:
    case MetalDataType::R16Unorm:
    case MetalDataType::R16Snorm:
    case MetalDataType::RG8Unorm:
    case MetalDataType::RG8Snorm:
        return {2u, 2u};
    case MetalDataType::Bool3:
    case MetalDataType::Bool4:
    case MetalDataType::Char3:
    case MetalDataType::Char4:
    case MetalDataType::UChar3:
    case MetalDataType::UChar4:
    case MetalDataType::Short2:
    case MetalDataType::UShort2:
    case MetalDataType::Half2:
    case MetalDataType::BFloat2:
    case MetalDataType::Int:
    case MetalDataType::UInt:
    case MetalDataType::Float:
    case MetalDataType::RG16Unorm:
    case MetalDataType::RG16Snorm:
    case MetalDataType::RGBA8Unorm:
    case MetalDataType::RGBA8Unorm_sRGB:
    case MetalDataType::RGBA8Snorm:
    case MetalDataType::RGB10A2Unorm:
    case MetalDataType::RG11B10Float:
    case MetalDataType::RGB9E5Float:
        return {4u, 4u};
    case MetalDataType::Short3:
    case MetalDataType::Short4:
    case MetalDataType::UShort3:
    case MetalDataType::UShort4:
    case MetalDataType::Half3:
    case MetalDataType::Half4:
    case MetalDataType::BFloat3:
    case MetalDataType::BFloat4:
    case MetalDataType::Int2:
    case MetalDataType::UInt2:
    case MetalDataType::Float2:
    case MetalDataType::Long:
    case MetalDataType::ULong:
    case MetalDataType::RGBA16Unorm:
    case MetalDataType::RGBA16Snorm:
    case MetalDataType::Pointer:
    case MetalDataType::Texture:
    case MetalDataType::Sampler:
    case MetalDataType::RenderPipeline:
    case MetalDataType::ComputePipeline:
    case MetalDataType::IndirectCommandBuffer:
    case MetalDataType::VisibleFunctionTable:
    case MetalDataType::IntersectionFunctionTable:
    case MetalDataType::PrimitiveAccelerationStructure:
    case MetalDataType::InstanceAccelerationStructure:
    case MetalDataType::DepthStencilState:
        return {8u, 8u};
    case MetalDataType::Int3:
    case MetalDataType::Int4:
    case MetalDataType::UInt3:
    case MetalDataType::UInt4:
    case MetalDataType::Float3:
    case MetalDataType::Float4:
    case MetalDataType::Long2:
    case MetalDataType::ULong2:
        return {16u, 16u};
    case MetalDataType::Long3:
    case MetalDataType::Long4:
    case MetalDataType::ULong3:
    case MetalDataType::ULong4:
        return {32u, 32u};
    // Float matrices (C columns of FloatR)
    case MetalDataType::Float2x2: return {16u, 8u};
    case MetalDataType::Float2x3: return {32u, 16u};
    case MetalDataType::Float2x4: return {32u, 16u};
    case MetalDataType::Float3x2: return {24u, 8u};
    case MetalDataType::Float3x3: return {48u, 16u};
    case MetalDataType::Float3x4: return {48u, 16u};
    case MetalDataType::Float4x2: return {32u, 8u};
    case MetalDataType::Float4x3: return {64u, 16u};
    case MetalDataType::Float4x4: return {64u, 16u};
    // Half matrices (C columns of HalfR)
    case MetalDataType::Half2x2: return {8u, 4u};
    case MetalDataType::Half2x3: return {16u, 8u};
    case MetalDataType::Half2x4: return {16u, 8u};
    case MetalDataType::Half3x2: return {12u, 4u};
    case MetalDataType::Half3x3: return {24u, 8u};
    case MetalDataType::Half3x4: return {24u, 8u};
    case MetalDataType::Half4x2: return {16u, 4u};
    case MetalDataType::Half4x3: return {32u, 8u};
    case MetalDataType::Half4x4: return {32u, 8u};
    case MetalDataType::None:
    case MetalDataType::Struct:
    case MetalDataType::Array:
    default:
        return {8u, 8u};
    }
}

bool ArgumentBufferLayout::build(const std::vector<ArgumentFieldDesc>& descriptors) {
    fields_.clear();
    encoded_length_ = 0u;
    alignment_ = 1u;

    if (descriptors.empty()) return true;

    std::vector<ArgumentFieldDesc> sorted = descriptors;
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](const ArgumentFieldDesc& a, const ArgumentFieldDesc& b) {
                         return a.index < b.index;
                     });

    uint64_t cursor = 0u;
    uint64_t max_align = 1u;
    fields_.reserve(sorted.size());

    for (const auto& d : sorted) {
        SizeAndAlign sa = metal_data_type_size_and_align(d.data_type);
        if (d.explicit_element_size > 0u) {
            sa.size = d.explicit_element_size;
        }
        if (d.constant_block_alignment > 0u) {
            sa.align = std::max<uint64_t>(sa.align, d.constant_block_alignment);
        }
        const uint64_t stride =
            (d.explicit_element_stride > 0u) ? static_cast<uint64_t>(d.explicit_element_stride)
                                             : align_up_u64(sa.size, sa.align);
        const uint32_t count = std::max<uint32_t>(1u, d.array_length);
        const uint64_t offset =
            (d.explicit_byte_offset != UINT64_MAX) ? d.explicit_byte_offset
                                                   : align_up_u64(cursor, sa.align);

        ArgumentFieldLayout fl{};
        fl.index = d.index;
        fl.count = count;
        fl.data_type = d.data_type;
        fl.byte_offset = offset;
        fl.element_size = sa.size;
        fl.element_stride = stride;
        fl.alignment = sa.align;
        fields_.push_back(fl);

        const uint64_t end = offset + stride * static_cast<uint64_t>(count);
        if (end > cursor) cursor = end;
        max_align = std::max(max_align, sa.align);
    }

    alignment_ = max_align;
    encoded_length_ = align_up_u64(cursor, max_align);
    return true;
}

bool ArgumentBufferLayout::resolve_index(uint32_t index,
                                         uint64_t* out_offset,
                                         uint64_t* out_size,
                                         MetalDataType* out_type) const noexcept {
    if (!out_offset) return false;
    for (const auto& f : fields_) {
        if (index >= f.index && index < f.index + f.count) {
            const uint32_t elem = index - f.index;
            *out_offset = f.byte_offset + static_cast<uint64_t>(elem) * f.element_stride;
            if (out_size) *out_size = f.element_size;
            if (out_type) *out_type = f.data_type;
            return true;
        }
    }
    return false;
}

bool ArgumentBufferLayout::encode_argument_field(void* arg_buf_cpu,
                                                 size_t arg_buf_bytes,
                                                 uint32_t index,
                                                 const void* payload,
                                                 size_t payload_bytes) const noexcept {
    if (!arg_buf_cpu || (!payload && payload_bytes > 0u)) return false;
    uint64_t offset = 0u;
    uint64_t elem_size = 0u;
    if (!resolve_index(index, &offset, &elem_size, nullptr)) return false;
    if (offset + elem_size > arg_buf_bytes) return false;

    auto* dst = static_cast<uint8_t*>(arg_buf_cpu) + offset;
    const size_t copy_bytes = std::min<size_t>(payload_bytes, static_cast<size_t>(elem_size));
    if (copy_bytes > 0u) {
        std::memcpy(dst, payload, copy_bytes);
    }
    if (copy_bytes < elem_size) {
        std::memset(dst + copy_bytes, 0, static_cast<size_t>(elem_size) - copy_bytes);
    }
    return true;
}

bool ArgumentBufferLayout::encode_buffer(void* arg_buf_cpu,
                                         size_t arg_buf_bytes,
                                         uint32_t index,
                                         uint64_t gpu_va_plus_offset) const noexcept {
    return encode_argument_field(arg_buf_cpu, arg_buf_bytes, index,
                                 &gpu_va_plus_offset, sizeof(gpu_va_plus_offset));
}

bool ArgumentBufferLayout::encode_resource_id(void* arg_buf_cpu,
                                              size_t arg_buf_bytes,
                                              uint32_t index,
                                              uint32_t slot_id,
                                              ResourceTag tag) const noexcept {
    const GpuResourceId rid{slot_id, static_cast<uint32_t>(tag)};
    return encode_argument_field(arg_buf_cpu, arg_buf_bytes, index, &rid, sizeof(rid));
}

bool ArgumentBufferLayout::encode_resource_id(void* arg_buf_cpu,
                                              size_t arg_buf_bytes,
                                              uint32_t index,
                                              uint64_t raw_resource_id) const noexcept {
    return encode_argument_field(arg_buf_cpu, arg_buf_bytes, index,
                                 &raw_resource_id, sizeof(raw_resource_id));
}

void* ArgumentBufferLayout::constant_data_ptr(void* arg_buf_cpu,
                                              size_t arg_buf_bytes,
                                              uint32_t index) const noexcept {
    if (!arg_buf_cpu) return nullptr;
    uint64_t offset = 0u;
    uint64_t elem_size = 0u;
    if (!resolve_index(index, &offset, &elem_size, nullptr)) return nullptr;
    if (offset + elem_size > arg_buf_bytes) return nullptr;
    return static_cast<uint8_t*>(arg_buf_cpu) + offset;
}

BindlessDescriptorHeap::BindlessDescriptorHeap(uint32_t slot_capacity)
    : capacity_(std::max<uint32_t>(2u, slot_capacity)),
      in_use_(capacity_, 0u),
      shadow_storage_(static_cast<size_t>(capacity_) * kBindlessSlotBytes, 0u) {
    // Slot 0 is permanently reserved as null MTLResourceID.
    in_use_[0] = 1u;
}

void BindlessDescriptorHeap::attach_backing(void* cpu_ptr,
                                            uint64_t gpu_va,
                                            uint32_t slot_capacity) {
    std::lock_guard<std::mutex> lock(mu_);
    const uint32_t new_cap = (slot_capacity >= 2u) ? slot_capacity : capacity_;
    if (new_cap != capacity_) {
        capacity_ = new_cap;
        in_use_.resize(capacity_, 0u);
        in_use_[0] = 1u;
        if (next_fresh_slot_ > capacity_) next_fresh_slot_ = capacity_;
        free_list_.erase(std::remove_if(free_list_.begin(), free_list_.end(),
                                        [new_cap](uint32_t s) { return s == 0u || s >= new_cap; }),
                         free_list_.end());
    }

    backing_gpu_va_ = gpu_va;
    if (cpu_ptr != nullptr) {
        auto* dst = static_cast<uint8_t*>(cpu_ptr);
        const size_t dst_bytes = static_cast<size_t>(capacity_) * kBindlessSlotBytes;
        std::memset(dst, 0, dst_bytes);
        if (!shadow_storage_.empty()) {
            const size_t copy_bytes = std::min(shadow_storage_.size(), dst_bytes);
            std::memcpy(dst, shadow_storage_.data(), copy_bytes);
            shadow_storage_.clear();
            shadow_storage_.shrink_to_fit();
            dirty_min_ = 0u;
            dirty_max_ = copy_bytes;
        } else {
            // Ensure slot 0 is marked dirty at least once for initial zeroing.
            dirty_min_ = std::min<uint64_t>(dirty_min_, 0u);
            dirty_max_ = std::max<uint64_t>(dirty_max_, kBindlessSlotBytes);
        }
        backing_cpu_ = dst;
    } else {
        backing_cpu_ = nullptr;
        shadow_storage_.resize(static_cast<size_t>(capacity_) * kBindlessSlotBytes, 0u);
    }
}

uint8_t* BindlessDescriptorHeap::slot_ptr_locked(uint32_t slot) noexcept {
    const size_t off = static_cast<size_t>(slot) * kBindlessSlotBytes;
    if (backing_cpu_) return backing_cpu_ + off;
    if (off + kBindlessSlotBytes <= shadow_storage_.size()) return shadow_storage_.data() + off;
    return nullptr;
}

const uint8_t* BindlessDescriptorHeap::slot_ptr_locked(uint32_t slot) const noexcept {
    const size_t off = static_cast<size_t>(slot) * kBindlessSlotBytes;
    if (backing_cpu_) return backing_cpu_ + off;
    if (off + kBindlessSlotBytes <= shadow_storage_.size()) return shadow_storage_.data() + off;
    return nullptr;
}

void BindlessDescriptorHeap::mark_slot_dirty_locked(uint32_t slot) noexcept {
    const uint64_t start = static_cast<uint64_t>(slot) * kBindlessSlotBytes;
    const uint64_t end = start + kBindlessSlotBytes;
    if (start < dirty_min_) dirty_min_ = start;
    if (end > dirty_max_) dirty_max_ = end;
}

uint32_t BindlessDescriptorHeap::allocate_slot() {
    std::lock_guard<std::mutex> lock(mu_);
    uint32_t slot = 0u;
    if (!free_list_.empty()) {
        slot = free_list_.back();
        free_list_.pop_back();
    } else if (next_fresh_slot_ < capacity_) {
        slot = next_fresh_slot_++;
    } else {
        return 0u;
    }
    in_use_[slot] = 1u;
    ++allocated_count_;
    return slot;
}

bool BindlessDescriptorHeap::free_slot(uint32_t slot) {
    std::lock_guard<std::mutex> lock(mu_);
    if (slot == 0u || slot >= capacity_ || in_use_[slot] == 0u) return false;
    in_use_[slot] = 0u;
    if (allocated_count_ > 0u) --allocated_count_;
    if (uint8_t* p = slot_ptr_locked(slot)) {
        std::memset(p, 0, kBindlessSlotBytes);
        mark_slot_dirty_locked(slot);
    }
    free_list_.push_back(slot);
    return true;
}

bool BindlessDescriptorHeap::write_texture_descriptor(uint32_t slot,
                                                      const uint32_t dwords[16]) {
    if (!dwords) return false;
    return write_raw_descriptor(slot, dwords, 16u * sizeof(uint32_t));
}

bool BindlessDescriptorHeap::write_sampler_descriptor(uint32_t slot,
                                                      const uint32_t dwords[4]) {
    if (!dwords) return false;
    return write_raw_descriptor(slot, dwords, 4u * sizeof(uint32_t));
}

bool BindlessDescriptorHeap::write_ubo_descriptor(uint32_t slot,
                                                  uint64_t gpu_va,
                                                  uint32_t vec4_count) {
    // Matches A6XX/A7XX ST6_UBO descriptor:
    //   dw[0] = BASE_LO
    //   dw[1] = (BASE_HI & 0x1ffff) | ((vec4_count & 0x7fff) << 17)
    const uint32_t ubo_dw[2] = {
        static_cast<uint32_t>(gpu_va & 0xffffffffull),
        static_cast<uint32_t>((gpu_va >> 32u) & 0x1ffffull) |
            ((vec4_count & 0x7fffu) << 17u),
    };
    return write_raw_descriptor(slot, ubo_dw, sizeof(ubo_dw));
}

bool BindlessDescriptorHeap::write_raw_descriptor(uint32_t slot,
                                                  const void* bytes,
                                                  size_t byte_count) {
    std::lock_guard<std::mutex> lock(mu_);
    if (slot == 0u || slot >= capacity_ || byte_count > kBindlessSlotBytes) return false;
    if (byte_count > 0u && !bytes) return false;
    uint8_t* dst = slot_ptr_locked(slot);
    if (!dst) return false;
    if (byte_count > 0u) {
        std::memcpy(dst, bytes, byte_count);
    }
    if (byte_count < kBindlessSlotBytes) {
        std::memset(dst + byte_count, 0, kBindlessSlotBytes - byte_count);
    }
    mark_slot_dirty_locked(slot);
    return true;
}

bool BindlessDescriptorHeap::read_descriptor(uint32_t slot, uint32_t out_dwords[16]) const {
    if (!out_dwords) return false;
    std::lock_guard<std::mutex> lock(mu_);
    if (slot >= capacity_) return false;
    const uint8_t* src = slot_ptr_locked(slot);
    if (!src) return false;
    std::memcpy(out_dwords, src, kBindlessSlotBytes);
    return true;
}

BindlessDescriptorHeap::DirtyRange BindlessDescriptorHeap::consume_dirty_range() {
    std::lock_guard<std::mutex> lock(mu_);
    if (dirty_min_ >= dirty_max_) return {};
    DirtyRange r{dirty_min_, dirty_max_ - dirty_min_};
    dirty_min_ = UINT64_MAX;
    dirty_max_ = 0u;
    return r;
}

BindlessDescriptorHeap::DirtyRange BindlessDescriptorHeap::peek_dirty_range() const {
    std::lock_guard<std::mutex> lock(mu_);
    if (dirty_min_ >= dirty_max_) return {};
    return {dirty_min_, dirty_max_ - dirty_min_};
}

uint64_t BindlessDescriptorHeap::base_gpu_va() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return backing_gpu_va_;
}

uint64_t BindlessDescriptorHeap::encoded_bindless_base_reg() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return encode_bindless_base_reg(backing_gpu_va_);
}

uint32_t BindlessDescriptorHeap::capacity() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return capacity_;
}

uint32_t BindlessDescriptorHeap::allocated_count() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return allocated_count_;
}

bool BindlessDescriptorHeap::is_slot_allocated(uint32_t slot) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return slot > 0u && slot < capacity_ && in_use_[slot] != 0u;
}

// ============================================================================
// 2. IndirectCommandBufferStore Implementation
// ============================================================================

IndirectCommandBufferStore::IndirectCommandBufferStore(const IndirectCommandBufferDesc& desc) {
    configure(desc);
}

void IndirectCommandBufferStore::configure(const IndirectCommandBufferDesc& desc) {
    desc_ = desc;
    const uint32_t n = desc_.max_command_count;
    cpu_render_cmds_.assign(n, IndirectRenderCmd{});
    cpu_compute_cmds_.assign(n, IndirectComputeCmd{});
    if (!backing_slots_) {
        shadow_slots_.assign(n, GpuIcbSlot{});
    } else if (n > 0u) {
        std::memset(static_cast<void*>(backing_slots_), 0, static_cast<size_t>(n) * kIcbSlotStrideBytes);
    }
}

void IndirectCommandBufferStore::attach_backing(void* cpu_ptr, uint64_t gpu_va) {
    backing_gpu_va_ = gpu_va;
    const uint32_t n = desc_.max_command_count;
    if (cpu_ptr != nullptr) {
        auto* dst = static_cast<GpuIcbSlot*>(cpu_ptr);
        if (n > 0u) {
            std::memset(static_cast<void*>(dst), 0, static_cast<size_t>(n) * kIcbSlotStrideBytes);
            if (!shadow_slots_.empty()) {
                const size_t count = std::min<size_t>(shadow_slots_.size(), n);
                std::memcpy(static_cast<void*>(dst), shadow_slots_.data(), count * kIcbSlotStrideBytes);
                shadow_slots_.clear();
                shadow_slots_.shrink_to_fit();
            }
        }
        backing_slots_ = dst;
    } else {
        backing_slots_ = nullptr;
        shadow_slots_.assign(n, GpuIcbSlot{});
    }
}

GpuIcbSlot* IndirectCommandBufferStore::gpu_slot_ptr(uint32_t index) noexcept {
    if (index >= desc_.max_command_count) return nullptr;
    if (backing_slots_) return backing_slots_ + index;
    if (index < shadow_slots_.size()) return &shadow_slots_[index];
    return nullptr;
}

const GpuIcbSlot* IndirectCommandBufferStore::gpu_slot_ptr(uint32_t index) const noexcept {
    if (index >= desc_.max_command_count) return nullptr;
    if (backing_slots_) return backing_slots_ + index;
    if (index < shadow_slots_.size()) return &shadow_slots_[index];
    return nullptr;
}

void IndirectCommandBufferStore::reset_range(uint32_t start, uint32_t count) {
    if (start >= desc_.max_command_count || count == 0u) return;
    const uint32_t end = std::min<uint32_t>(desc_.max_command_count, start + count);
    for (uint32_t i = start; i < end; ++i) {
        cpu_render_cmds_[i] = IndirectRenderCmd{};
        cpu_compute_cmds_[i] = IndirectComputeCmd{};
        if (GpuIcbSlot* slot = gpu_slot_ptr(i)) {
            std::memset(static_cast<void*>(slot), 0, sizeof(GpuIcbSlot));
        }
    }
}

bool IndirectCommandBufferStore::copy_range(const IndirectCommandBufferStore& src,
                                            uint32_t src_start,
                                            uint32_t dst_start,
                                            uint32_t count) {
    if (count == 0u) return true;
    if (src_start + count > src.desc_.max_command_count) return false;
    if (dst_start + count > desc_.max_command_count) return false;

    const bool reverse = (&src == this) && (dst_start > src_start) && (dst_start < src_start + count);
    for (uint32_t step = 0u; step < count; ++step) {
        const uint32_t k = reverse ? (count - 1u - step) : step;
        const uint32_t si = src_start + k;
        const uint32_t di = dst_start + k;
        cpu_render_cmds_[di] = src.cpu_render_cmds_[si];
        cpu_compute_cmds_[di] = src.cpu_compute_cmds_[si];
        const GpuIcbSlot* s_slot = src.gpu_slot_ptr(si);
        GpuIcbSlot* d_slot = gpu_slot_ptr(di);
        if (s_slot && d_slot) {
            std::memcpy(static_cast<void*>(d_slot), s_slot, sizeof(GpuIcbSlot));
        }
    }
    return true;
}

void IndirectCommandBufferStore::encode_render_slot(const IndirectRenderCmd& cmd,
                                                    GpuIcbSlot* out_slot,
                                                    bool mark_cpu_mirrored) noexcept {
    if (!out_slot) return;
    std::memset(static_cast<void*>(out_slot), 0, sizeof(GpuIcbSlot));
    out_slot->cmd_kind = cmd.cmd_kind;
    uint32_t flags = mark_cpu_mirrored ? kIcbFlagCpuMirrored : 0u;
    if (cmd.has_pipeline) flags |= kIcbFlagHasPipeline;
    out_slot->flags = flags;
    out_slot->pipeline_id = cmd.pipeline_id;
    out_slot->arg0 = cmd.primitive_type;
    out_slot->arg1 = cmd.vertex_count;
    out_slot->arg2 = cmd.instance_count;
    out_slot->arg3 = cmd.vertex_start;
    out_slot->arg4 = cmd.base_instance;
    std::memcpy(&out_slot->arg5, &cmd.base_vertex, sizeof(uint32_t));

    if (cmd.cmd_kind == kIcbCmdDrawPatches || cmd.cmd_kind == kIcbCmdDrawIndexedPatches) {
        out_slot->primary_va = cmd.patch_index_buffer_va + cmd.patch_index_buffer_offset;
        out_slot->secondary_va =
            cmd.control_point_index_buffer_va + cmd.control_point_index_buffer_offset;
        out_slot->aux0 = (cmd.index_type & 0xffu) | ((cmd.patch_control_point_count & 0xffffu) << 8u);
        out_slot->aux1 = cmd.tess_factor_stride;
        out_slot->tess_factor_va = cmd.tess_factor_buffer_va + cmd.tess_factor_offset;
        out_slot->tess_factor_scale = cmd.tess_factor_scale;
    } else if (cmd.cmd_kind == kIcbCmdDrawMeshThreadgroups ||
               cmd.cmd_kind == kIcbCmdDrawMeshThreads) {
        out_slot->arg0 = cmd.mesh_grid_x;
        out_slot->arg1 = cmd.mesh_grid_y;
        out_slot->arg2 = cmd.mesh_grid_z;
        out_slot->arg3 = cmd.object_tg_x;
        out_slot->arg4 = cmd.object_tg_y;
        out_slot->arg5 = cmd.object_tg_z;
        out_slot->ext_mesh[0] = cmd.mesh_tg_x;
        out_slot->ext_mesh[1] = cmd.mesh_tg_y;
        out_slot->ext_mesh[2] = cmd.mesh_tg_z;
    } else {
        out_slot->primary_va = cmd.index_buffer_va + cmd.index_buffer_offset;
        out_slot->aux0 = cmd.index_type & 0xffu;
    }

    uint32_t vmask = 0u;
    uint32_t fmask = 0u;
    for (uint32_t i = 0u; i < kIcbGpuInlineRenderBuffers; ++i) {
        if (cmd.vertex_buffers[i].bound) {
            vmask |= (1u << i);
            out_slot->payload.render.vertex_buf_va[i] = cmd.vertex_buffers[i].effective_va();
        }
        if (cmd.fragment_buffers[i].bound) {
            fmask |= (1u << i);
            out_slot->payload.render.fragment_buf_va[i] = cmd.fragment_buffers[i].effective_va();
        }
    }
    out_slot->buf_mask_a = vmask;
    out_slot->buf_mask_b = fmask;
}

void IndirectCommandBufferStore::decode_render_slot(const GpuIcbSlot& slot,
                                                    IndirectRenderCmd* out_cmd) noexcept {
    if (!out_cmd) return;
    IndirectRenderCmd cmd{};
    cmd.cmd_kind = slot.cmd_kind;
    cmd.pipeline_id = slot.pipeline_id;
    cmd.has_pipeline = (slot.flags & kIcbFlagHasPipeline) != 0u;
    cmd.primitive_type = slot.arg0;
    cmd.vertex_count = slot.arg1;
    cmd.instance_count = slot.arg2;
    cmd.vertex_start = slot.arg3;
    cmd.base_instance = slot.arg4;
    std::memcpy(&cmd.base_vertex, &slot.arg5, sizeof(int32_t));

    if (cmd.cmd_kind == kIcbCmdDrawPatches || cmd.cmd_kind == kIcbCmdDrawIndexedPatches) {
        cmd.patch_index_buffer_va = slot.primary_va;
        cmd.control_point_index_buffer_va = slot.secondary_va;
        cmd.index_type = slot.aux0 & 0xffu;
        cmd.patch_control_point_count = (slot.aux0 >> 8u) & 0xffffu;
        cmd.tess_factor_stride = slot.aux1;
        cmd.tess_factor_buffer_va = slot.tess_factor_va;
        cmd.tess_factor_scale = slot.tess_factor_scale;
    } else if (cmd.cmd_kind == kIcbCmdDrawMeshThreadgroups ||
               cmd.cmd_kind == kIcbCmdDrawMeshThreads) {
        cmd.mesh_grid_x = slot.arg0;
        cmd.mesh_grid_y = slot.arg1;
        cmd.mesh_grid_z = slot.arg2;
        cmd.object_tg_x = slot.arg3;
        cmd.object_tg_y = slot.arg4;
        cmd.object_tg_z = slot.arg5;
        cmd.mesh_tg_x = slot.ext_mesh[0];
        cmd.mesh_tg_y = slot.ext_mesh[1];
        cmd.mesh_tg_z = slot.ext_mesh[2];
    } else {
        cmd.index_buffer_va = slot.primary_va;
        cmd.index_type = slot.aux0 & 0xffu;
    }

    for (uint32_t i = 0u; i < kIcbGpuInlineRenderBuffers; ++i) {
        if ((slot.buf_mask_a & (1u << i)) != 0u) {
            cmd.vertex_buffers[i].gpu_va = slot.payload.render.vertex_buf_va[i];
            cmd.vertex_buffers[i].offset = 0u;
            cmd.vertex_buffers[i].bound = true;
        }
        if ((slot.buf_mask_b & (1u << i)) != 0u) {
            cmd.fragment_buffers[i].gpu_va = slot.payload.render.fragment_buf_va[i];
            cmd.fragment_buffers[i].offset = 0u;
            cmd.fragment_buffers[i].bound = true;
        }
    }
    *out_cmd = std::move(cmd);
}

void IndirectCommandBufferStore::encode_compute_slot(const IndirectComputeCmd& cmd,
                                                     GpuIcbSlot* out_slot,
                                                     bool mark_cpu_mirrored) noexcept {
    if (!out_slot) return;
    std::memset(static_cast<void*>(out_slot), 0, sizeof(GpuIcbSlot));
    out_slot->cmd_kind = cmd.cmd_kind;
    uint32_t flags = kIcbFlagIsCompute | (mark_cpu_mirrored ? kIcbFlagCpuMirrored : 0u);
    if (cmd.has_pipeline) flags |= kIcbFlagHasPipeline;
    if (cmd.barrier) flags |= kIcbFlagBarrier;
    if (cmd.has_stage_in_region) flags |= kIcbFlagHasStageInRegion;
    out_slot->flags = flags;
    out_slot->pipeline_id = cmd.pipeline_id;
    out_slot->arg0 = cmd.grid_x;
    out_slot->arg1 = cmd.grid_y;
    out_slot->arg2 = cmd.grid_z;
    out_slot->arg3 = cmd.tg_x;
    out_slot->arg4 = cmd.tg_y;
    out_slot->arg5 = cmd.tg_z;
    out_slot->stage_in_origin[0] = cmd.stage_in_region.origin.x;
    out_slot->stage_in_origin[1] = cmd.stage_in_region.origin.y;
    out_slot->stage_in_origin[2] = cmd.stage_in_region.origin.z;
    out_slot->stage_in_size[0] = cmd.stage_in_region.size.width;
    out_slot->stage_in_size[1] = cmd.stage_in_region.size.height;
    out_slot->stage_in_size[2] = cmd.stage_in_region.size.depth;

    uint32_t kmask = 0u;
    uint32_t tgmask = 0u;
    for (uint32_t i = 0u; i < kIcbMaxBufferBindings; ++i) {
        if (cmd.kernel_buffers[i].bound) {
            kmask |= (1u << i);
            out_slot->payload.compute.kernel_buf_va[i] = cmd.kernel_buffers[i].effective_va();
        }
        if (cmd.threadgroup_mem_lengths[i] > 0u) {
            tgmask |= (1u << i);
            out_slot->payload.compute.tg_mem_lengths[i] = cmd.threadgroup_mem_lengths[i];
        }
    }
    out_slot->buf_mask_a = kmask;
    out_slot->buf_mask_b = tgmask;
}

void IndirectCommandBufferStore::decode_compute_slot(const GpuIcbSlot& slot,
                                                     IndirectComputeCmd* out_cmd) noexcept {
    if (!out_cmd) return;
    IndirectComputeCmd cmd{};
    cmd.cmd_kind = slot.cmd_kind;
    cmd.pipeline_id = slot.pipeline_id;
    cmd.has_pipeline = (slot.flags & kIcbFlagHasPipeline) != 0u;
    cmd.barrier = (slot.flags & kIcbFlagBarrier) != 0u;
    cmd.has_stage_in_region = (slot.flags & kIcbFlagHasStageInRegion) != 0u;
    cmd.grid_x = slot.arg0;
    cmd.grid_y = slot.arg1;
    cmd.grid_z = slot.arg2;
    cmd.tg_x = slot.arg3;
    cmd.tg_y = slot.arg4;
    cmd.tg_z = slot.arg5;
    cmd.stage_in_region.origin = {slot.stage_in_origin[0], slot.stage_in_origin[1],
                                  slot.stage_in_origin[2]};
    cmd.stage_in_region.size = {slot.stage_in_size[0], slot.stage_in_size[1],
                                slot.stage_in_size[2]};
    for (uint32_t i = 0u; i < kIcbMaxBufferBindings; ++i) {
        if ((slot.buf_mask_a & (1u << i)) != 0u) {
            cmd.kernel_buffers[i].gpu_va = slot.payload.compute.kernel_buf_va[i];
            cmd.kernel_buffers[i].offset = 0u;
            cmd.kernel_buffers[i].bound = true;
        }
        if ((slot.buf_mask_b & (1u << i)) != 0u) {
            cmd.threadgroup_mem_lengths[i] = slot.payload.compute.tg_mem_lengths[i];
        }
    }
    *out_cmd = std::move(cmd);
}

bool IndirectCommandBufferStore::set_render_command(uint32_t index, const IndirectRenderCmd& cmd) {
    if (index >= desc_.max_command_count) return false;
    cpu_render_cmds_[index] = cmd;
    if (GpuIcbSlot* slot = gpu_slot_ptr(index)) {
        encode_render_slot(cmd, slot, true);
    }
    return true;
}

bool IndirectCommandBufferStore::set_compute_command(uint32_t index, const IndirectComputeCmd& cmd) {
    if (index >= desc_.max_command_count) return false;
    cpu_compute_cmds_[index] = cmd;
    if (GpuIcbSlot* slot = gpu_slot_ptr(index)) {
        encode_compute_slot(cmd, slot, true);
    }
    return true;
}

bool IndirectCommandBufferStore::get_render_command(uint32_t index,
                                                    IndirectRenderCmd* out_cmd) const {
    if (!out_cmd || index >= desc_.max_command_count) return false;
    const GpuIcbSlot* slot = gpu_slot_ptr(index);
    if (slot && (slot->flags & kIcbFlagCpuMirrored) == 0u) {
        // GPU-encoded slot (or cleared slot): decode directly from GPU backing buffer.
        decode_render_slot(*slot, out_cmd);
        return true;
    }
    *out_cmd = cpu_render_cmds_[index];
    return true;
}

bool IndirectCommandBufferStore::get_compute_command(uint32_t index,
                                                     IndirectComputeCmd* out_cmd) const {
    if (!out_cmd || index >= desc_.max_command_count) return false;
    const GpuIcbSlot* slot = gpu_slot_ptr(index);
    if (slot && (slot->flags & kIcbFlagCpuMirrored) == 0u) {
        decode_compute_slot(*slot, out_cmd);
        return true;
    }
    *out_cmd = cpu_compute_cmds_[index];
    return true;
}

// ============================================================================
// 3. ComputeTessellationEngine Implementation
// ============================================================================

uint32_t ComputeTessellationEngine::compute_edge_subdivisions(float raw_factor,
                                                              float max_factor,
                                                              PartitionMode mode,
                                                              std::vector<float>* out_coords) {
    const float max_tf = std::clamp(max_factor, 1.0f, 64.0f);
    float f = std::isnan(raw_factor) ? 1.0f : raw_factor;

    uint32_t segs = 1u;
    std::vector<float> coords;

    switch (mode) {
    case PartitionMode::Pow2: {
        f = std::clamp(f, 1.0f, max_tf);
        segs = 1u;
        while (static_cast<float>(segs) < f && (segs * 2u) <= static_cast<uint32_t>(max_tf)) {
            segs <<= 1u;
        }
        coords.resize(segs + 1u);
        for (uint32_t k = 0u; k <= segs; ++k) {
            coords[k] = static_cast<float>(k) / static_cast<float>(segs);
        }
        coords[0] = 0.0f;
        coords[segs] = 1.0f;
        break;
    }
    case PartitionMode::Integer: {
        f = std::clamp(f, 1.0f, max_tf);
        segs = static_cast<uint32_t>(std::ceil(f));
        segs = std::clamp<uint32_t>(segs, 1u, static_cast<uint32_t>(std::floor(max_tf)));
        if (segs < 1u) segs = 1u;
        coords.resize(segs + 1u);
        for (uint32_t k = 0u; k <= segs; ++k) {
            coords[k] = static_cast<float>(k) / static_cast<float>(segs);
        }
        coords[0] = 0.0f;
        coords[segs] = 1.0f;
        break;
    }
    case PartitionMode::FractionalEven: {
        const float max_even = std::max(2.0f, std::floor(max_tf * 0.5f) * 2.0f);
        f = std::clamp(f, 2.0f, max_even);
        segs = static_cast<uint32_t>(std::ceil(f * 0.5f)) * 2u;
        if (segs < 2u) segs = 2u;
        coords.resize(segs + 1u);
        coords[0] = 0.0f;
        coords[segs] = 1.0f;
        const uint32_t half = segs / 2u;
        coords[half] = 0.5f;
        const float long_step = 1.0f / f;
        for (uint32_t k = 1u; k < half; ++k) {
            const float t = std::min(0.5f, static_cast<float>(k) * long_step);
            coords[k] = t;
            coords[segs - k] = 1.0f - t;
        }
        break;
    }
    case PartitionMode::FractionalOdd: {
        float max_odd = std::floor(max_tf);
        if (static_cast<uint32_t>(max_odd) % 2u == 0u && max_odd > 1.0f) max_odd -= 1.0f;
        f = std::clamp(f, 1.0f, std::max(1.0f, max_odd));
        if (f <= 1.0f) {
            segs = 1u;
            coords = {0.0f, 1.0f};
        } else {
            segs = static_cast<uint32_t>(std::ceil((f + 1.0f) * 0.5f)) * 2u - 1u;
            if (segs < 3u) segs = 3u;
            coords.resize(segs + 1u);
            coords[0] = 0.0f;
            coords[segs] = 1.0f;
            const uint32_t m = (segs - 1u) / 2u;
            const float long_step = 1.0f / f;
            for (uint32_t k = 1u; k < m; ++k) {
                const float t = std::min(0.5f, static_cast<float>(k) * long_step);
                coords[k] = t;
                coords[segs - k] = 1.0f - t;
            }
            const float t_mid = std::clamp(0.5f - 0.5f * long_step, 0.0f, 0.5f);
            coords[m] = t_mid;
            coords[segs - m] = 1.0f - t_mid;
        }
        break;
    }
    }

    if (out_coords) *out_coords = std::move(coords);
    return segs;
}

bool ComputeTessellationEngine::tessellate_patches(const TessellationRequest& req,
                                                   TessellationResult* out_result) {
    if (!out_result) return false;
    *out_result = TessellationResult{};

    if (req.patch_type == PatchType::None || req.patch_count == 0u || req.instance_count == 0u) {
        return true;
    }
    if (!req.factor_buffer_cpu) return false;

    const bool is_quad = (req.patch_type == PatchType::Quad);
    const size_t default_elem_bytes =
        is_quad ? sizeof(QuadTessFactorsHalf) : sizeof(TriangleTessFactorsHalf);
    const size_t patch_stride =
        (req.factor_patch_stride > 0u) ? static_cast<size_t>(req.factor_patch_stride)
                                       : default_elem_bytes;
    const size_t inst_stride =
        (req.factor_instance_stride > 0u) ? static_cast<size_t>(req.factor_instance_stride)
                                          : default_elem_bytes;

    const bool varies_per_instance =
        (req.factor_step_function == TessFactorStepFunction::PerInstance ||
         req.factor_step_function == TessFactorStepFunction::PerPatchAndPerInstance);
    const uint32_t tess_instances = varies_per_instance ? req.instance_count : 1u;

    const auto* factor_bytes = static_cast<const uint8_t*>(req.factor_buffer_cpu);

    auto resolve_patch_id = [&](uint32_t local_patch_idx) -> uint32_t {
        const uint32_t idx = req.patch_start + local_patch_idx;
        if (!req.patch_index_buffer_cpu) return idx;
        const auto* ib = static_cast<const uint8_t*>(req.patch_index_buffer_cpu) +
                         req.patch_index_buffer_offset;
        if (req.patch_index_is_uint32) {
            const size_t off = req.patch_index_buffer_offset + static_cast<size_t>(idx) * 4u;
            if (off + 4u > req.patch_index_buffer_bytes) return idx;
            uint32_t val = 0u;
            std::memcpy(&val, ib + static_cast<size_t>(idx) * 4u, 4u);
            return val;
        }
        const size_t off = req.patch_index_buffer_offset + static_cast<size_t>(idx) * 2u;
        if (off + 2u > req.patch_index_buffer_bytes) return idx;
        uint16_t val = 0u;
        std::memcpy(&val, ib + static_cast<size_t>(idx) * 2u, 2u);
        return static_cast<uint32_t>(val);
    };

    auto factor_offset_for = [&](uint32_t patch_id, uint32_t inst_idx) -> size_t {
        const size_t eff_inst = static_cast<size_t>(req.base_instance + inst_idx);
        switch (req.factor_step_function) {
        case TessFactorStepFunction::Constant:
            return req.factor_buffer_offset;
        case TessFactorStepFunction::PerPatch:
            return req.factor_buffer_offset + static_cast<size_t>(patch_id) * patch_stride;
        case TessFactorStepFunction::PerInstance:
            return req.factor_buffer_offset + eff_inst * inst_stride;
        case TessFactorStepFunction::PerPatchAndPerInstance:
            return req.factor_buffer_offset + eff_inst * inst_stride +
                   static_cast<size_t>(patch_id) * patch_stride;
        }
        return req.factor_buffer_offset;
    };

    out_result->per_instance_draws.reserve(tess_instances);

    for (uint32_t inst = 0u; inst < tess_instances; ++inst) {
        const uint32_t inst_index_start = static_cast<uint32_t>(out_result->indices.size());

        for (uint32_t p = 0u; p < req.patch_count; ++p) {
            const uint32_t patch_id = resolve_patch_id(p);
            const size_t foff = factor_offset_for(patch_id, inst);
            if (foff + default_elem_bytes > req.factor_buffer_bytes) {
                ++out_result->culled_patch_count;
                continue;
            }

            if (is_quad) {
                QuadTessFactorsHalf qf{};
                std::memcpy(&qf, factor_bytes + foff, sizeof(qf));
                float ef[4]{};
                bool discard = false;
                for (int i = 0; i < 4; ++i) {
                    ef[i] = half_to_float(qf.edge[i]) * req.factor_scale;
                    if (!(ef[i] > 0.0f)) discard = true; // <= 0 or NaN discards patch per Metal spec
                }
                if (discard) {
                    ++out_result->culled_patch_count;
                    continue;
                }
                float inf[2] = {
                    half_to_float(qf.inside[0]) * req.factor_scale,
                    half_to_float(qf.inside[1]) * req.factor_scale,
                };
                tessellate_single_quad(patch_id, ef, inf, req.max_tessellation_factor,
                                       req.partition_mode, req.winding,
                                       out_result->vertices, out_result->indices);
                ++out_result->active_patch_count;
            } else {
                TriangleTessFactorsHalf tf{};
                std::memcpy(&tf, factor_bytes + foff, sizeof(tf));
                float ef[3]{};
                bool discard = false;
                for (int i = 0; i < 3; ++i) {
                    ef[i] = half_to_float(tf.edge[i]) * req.factor_scale;
                    if (!(ef[i] > 0.0f)) discard = true;
                }
                if (discard) {
                    ++out_result->culled_patch_count;
                    continue;
                }
                const float inf = half_to_float(tf.inside) * req.factor_scale;
                tessellate_single_triangle(patch_id, ef, inf, req.max_tessellation_factor,
                                           req.partition_mode, req.winding,
                                           out_result->vertices, out_result->indices);
                ++out_result->active_patch_count;
            }
        }

        const uint32_t inst_index_count =
            static_cast<uint32_t>(out_result->indices.size()) - inst_index_start;
        DrawIndexedIndirectArgs draw{};
        draw.index_count = inst_index_count;
        draw.instance_count = varies_per_instance ? 1u : req.instance_count;
        draw.index_start = inst_index_start;
        draw.base_vertex = 0;
        draw.base_instance = req.base_instance + inst;
        out_result->per_instance_draws.push_back(draw);
    }

    if (!varies_per_instance && !out_result->per_instance_draws.empty()) {
        out_result->draw_args = out_result->per_instance_draws[0];
    } else {
        out_result->draw_args.index_count = static_cast<uint32_t>(out_result->indices.size());
        out_result->draw_args.instance_count = 1u;
        out_result->draw_args.index_start = 0u;
        out_result->draw_args.base_vertex = 0;
        out_result->draw_args.base_instance = req.base_instance;
    }

    return true;
}

void ComputeTessellationEngine::build_tess_const_vec4(uint64_t patch_verts_gpu_va,
                                                      uint32_t patch_vertex_stride,
                                                      uint32_t patch_cp_count,
                                                      uint32_t out_dwords[4]) noexcept {
    if (!out_dwords) return;
    out_dwords[0] = static_cast<uint32_t>(patch_verts_gpu_va & 0xffffffffull);
    out_dwords[1] = static_cast<uint32_t>(patch_verts_gpu_va >> 32u);
    out_dwords[2] = patch_vertex_stride;
    out_dwords[3] = patch_cp_count;
}

void ComputeTessellationEngine::estimate_max_output(PatchType patch_type,
                                                    uint32_t total_patches,
                                                    float max_tessellation_factor,
                                                    uint32_t* out_max_vertices,
                                                    uint32_t* out_max_indices) noexcept {
    const uint32_t max_n = std::clamp<uint32_t>(
        static_cast<uint32_t>(std::ceil(std::clamp(max_tessellation_factor, 1.0f, 64.0f))),
        1u, 64u);
    uint64_t verts_per_patch = 0u;
    uint64_t tris_per_patch = 0u;
    if (patch_type == PatchType::Quad) {
        const uint64_t side = static_cast<uint64_t>(max_n) + 1u;
        verts_per_patch = side * side;
        tris_per_patch = 2ull * max_n * max_n;
    } else if (patch_type == PatchType::Triangle) {
        // Concentric rings worst-case upper bound: ((N+1)*(N+2))/2 verts, N^2 + 3*N tris.
        verts_per_patch = (static_cast<uint64_t>(max_n + 1u) * (max_n + 2u)) / 2u + 4u;
        tris_per_patch = static_cast<uint64_t>(max_n) * max_n + 3ull * max_n + 2u;
    }
    const uint64_t total_v = verts_per_patch * total_patches;
    const uint64_t total_i = tris_per_patch * 3ull * total_patches;
    if (out_max_vertices) {
        *out_max_vertices = static_cast<uint32_t>(std::min<uint64_t>(total_v, UINT32_MAX));
    }
    if (out_max_indices) {
        *out_max_indices = static_cast<uint32_t>(std::min<uint64_t>(total_i, UINT32_MAX));
    }
}

TessellationGpuJobDesc ComputeTessellationEngine::build_gpu_job_desc(
    const TessellationRequest& req,
    uint64_t factor_buffer_va,
    uint64_t patch_index_buffer_va,
    uint64_t out_vertices_va,
    uint64_t out_indices_va,
    uint64_t out_indirect_args_va) noexcept {
    TessellationGpuJobDesc job{};
    job.factor_buffer_va = factor_buffer_va + req.factor_buffer_offset;
    job.patch_index_buffer_va =
        (patch_index_buffer_va != 0u) ? (patch_index_buffer_va + req.patch_index_buffer_offset) : 0u;
    job.out_vertices_va = out_vertices_va;
    job.out_indices_va = out_indices_va;
    job.out_indirect_args_va = out_indirect_args_va;
    job.patch_type = static_cast<uint32_t>(req.patch_type);
    job.partition_mode = static_cast<uint32_t>(req.partition_mode);
    job.winding = static_cast<uint32_t>(req.winding);
    job.factor_step_function = static_cast<uint32_t>(req.factor_step_function);
    job.patch_start = req.patch_start;
    job.patch_count = req.patch_count;
    job.instance_count = req.instance_count;
    job.base_instance = req.base_instance;
    const uint32_t def_stride = (req.patch_type == PatchType::Quad) ? 12u : 8u;
    job.factor_patch_stride = (req.factor_patch_stride > 0u) ? req.factor_patch_stride : def_stride;
    job.factor_instance_stride =
        (req.factor_instance_stride > 0u) ? req.factor_instance_stride : def_stride;
    job.max_tessellation_factor = std::clamp(req.max_tessellation_factor, 1.0f, 64.0f);
    job.factor_scale = req.factor_scale;
    job.patch_index_is_uint32 = req.patch_index_is_uint32 ? 1u : 0u;

    const bool varies_per_inst =
        (req.factor_step_function == TessFactorStepFunction::PerInstance ||
         req.factor_step_function == TessFactorStepFunction::PerPatchAndPerInstance);
    const uint32_t total_patches =
        req.patch_count * (varies_per_inst ? std::max(1u, req.instance_count) : 1u);
    estimate_max_output(req.patch_type, total_patches, job.max_tessellation_factor,
                        &job.max_output_vertices, &job.max_output_indices);
    return job;
}

// ============================================================================
// 4. MeshShaderEngine Implementation
// ============================================================================

MeshStagingLayout MeshStagingLayout::compute(const MeshStagingSpec& spec) noexcept {
    MeshStagingLayout l{};
    const uint32_t groups = std::max(1u, spec.mesh_group_count);
    const uint32_t max_v_per = std::max(1u, spec.max_vertices);
    const uint32_t max_p_per = std::max(1u, spec.max_primitives);
    // Match bitcode_air_reader.cpp vertex (128B) and primitive (64B) output record strides.
    const uint32_t v_stride = std::max(128u, spec.vertex_stride);
    const uint32_t p_stride = std::max(64u, spec.primitive_stride);
    const uint32_t ipp = std::clamp(spec.indices_per_primitive, 1u, 3u);

    l.total_max_vertices = static_cast<uint32_t>(
        std::min<uint64_t>(static_cast<uint64_t>(max_v_per) * groups, UINT32_MAX));
    l.total_max_primitives = static_cast<uint32_t>(
        std::min<uint64_t>(static_cast<uint64_t>(max_p_per) * groups, UINT32_MAX));
    l.indices_per_primitive = ipp;

    uint64_t cursor = 0u;
    l.object_header_offset = cursor;
    l.object_header_bytes = align_up_u64(sizeof(ObjectDispatchHeader), 64u);
    cursor += l.object_header_bytes;

    l.header_offset = cursor;
    l.header_bytes = align_up_u64(sizeof(MeshOutputHeader), 64u);
    cursor += l.header_bytes;

    l.verts_offset = cursor;
    l.verts_bytes = align_up_u64(static_cast<uint64_t>(l.total_max_vertices) * v_stride, 64u);
    cursor += l.verts_bytes;

    l.prims_offset = cursor;
    l.prims_bytes = align_up_u64(static_cast<uint64_t>(l.total_max_primitives) * p_stride, 64u);
    cursor += l.prims_bytes;

    l.indices_offset = cursor;
    l.indices_bytes = align_up_u64(
        static_cast<uint64_t>(l.total_max_primitives) * ipp * sizeof(uint32_t), 64u);
    cursor += l.indices_bytes;

    l.payload_offset = cursor;
    l.payload_bytes =
        (spec.payload_bytes > 0u)
            ? align_up_u64(static_cast<uint64_t>(spec.payload_bytes) * groups, 64u)
            : 64u;
    cursor += l.payload_bytes;

    l.total_bytes = align_up_u64(cursor, 256u);
    return l;
}

void MeshStagingLayout::build_mesh_const_vec4s(uint64_t staging_base_gpu_va,
                                               uint32_t out_dwords[12]) const noexcept {
    if (!out_dwords) return;
    const uint64_t verts_va = staging_base_gpu_va + verts_offset;
    const uint64_t prims_va = staging_base_gpu_va + prims_offset;
    const uint64_t idx_va = staging_base_gpu_va + indices_offset;
    const uint64_t indir_va = staging_base_gpu_va + header_offset;
    const uint64_t payload_va = staging_base_gpu_va + payload_offset;

    // Matches CompiledShader::mesh_const_vec4 ABI:
    //   vec4[0] = [verts_lo, verts_hi, prims_lo, prims_hi]
    //   vec4[1] = [idx_lo, idx_hi, indir_lo, indir_hi]
    //   vec4[2] = [payload_lo, payload_hi, max_v, max_p]
    out_dwords[0] = static_cast<uint32_t>(verts_va & 0xffffffffull);
    out_dwords[1] = static_cast<uint32_t>(verts_va >> 32u);
    out_dwords[2] = static_cast<uint32_t>(prims_va & 0xffffffffull);
    out_dwords[3] = static_cast<uint32_t>(prims_va >> 32u);

    out_dwords[4] = static_cast<uint32_t>(idx_va & 0xffffffffull);
    out_dwords[5] = static_cast<uint32_t>(idx_va >> 32u);
    out_dwords[6] = static_cast<uint32_t>(indir_va & 0xffffffffull);
    out_dwords[7] = static_cast<uint32_t>(indir_va >> 32u);

    out_dwords[8] = static_cast<uint32_t>(payload_va & 0xffffffffull);
    out_dwords[9] = static_cast<uint32_t>(payload_va >> 32u);
    out_dwords[10] = total_max_vertices;
    out_dwords[11] = total_max_primitives;
}

void MeshStagingLayout::build_object_const_vec4s(uint64_t staging_base_gpu_va,
                                                 uint32_t out_dwords[12]) const noexcept {
    if (!out_dwords) return;
    build_mesh_const_vec4s(staging_base_gpu_va, out_dwords);
    // Object stage: point `MeshOutIndirectPtr` (`v1.zw`) to `staging_base + object_header_offset`
    // (+0) so `air.set_threadgroups_per_grid_mesh_properties` writes `ObjectDispatchHeader`
    // directly for the subsequent Mesh-stage `CP_EXEC_CS_INDIRECT`.
    const uint64_t obj_indir_va = staging_base_gpu_va + object_header_offset;
    out_dwords[6] = static_cast<uint32_t>(obj_indir_va & 0xffffffffull);
    out_dwords[7] = static_cast<uint32_t>(obj_indir_va >> 32u);
}

std::array<uint32_t, 12> MeshStagingLayout::build_object_const_vec4s(
    uint64_t staging_base_gpu_va) const noexcept {
    std::array<uint32_t, 12> dwords{};
    build_object_const_vec4s(staging_base_gpu_va, dwords.data());
    return dwords;
}

void MeshStagingLayout::init_staging_headers(void* staging_cpu,
                                             uint32_t topology,
                                             uint32_t mesh_groups_x,
                                             uint32_t mesh_groups_y,
                                             uint32_t mesh_groups_z) const noexcept {
    if (!staging_cpu) return;
    auto* base = static_cast<uint8_t*>(staging_cpu);

    ObjectDispatchHeader obj{};
    obj.mesh_groups_x = mesh_groups_x;
    obj.mesh_groups_y = mesh_groups_y;
    obj.mesh_groups_z = mesh_groups_z;
    obj.payload_bytes = static_cast<uint32_t>(std::min<uint64_t>(payload_bytes, UINT32_MAX));
    std::memcpy(base + object_header_offset, &obj, sizeof(obj));

    MeshOutputHeader mesh{};
    mesh.topology = topology;
    mesh.draw_args[0] = 0u;
    mesh.draw_args[1] = 1u;
    mesh.draw_args[2] = 0u;
    mesh.draw_args[3] = 0u;
    mesh.draw_args[4] = 0u;
    std::memcpy(base + header_offset, &mesh, sizeof(mesh));
}

void MeshStagingLayout::finalize_draw_args(MeshOutputHeader* hdr,
                                           uint32_t indices_per_prim) noexcept {
    if (!hdr) return;
    const uint32_t ipp = std::clamp(indices_per_prim, 1u, 3u);
    hdr->index_count = hdr->primitive_count * ipp;
    hdr->draw_args[0] = hdr->index_count;
    hdr->draw_args[1] = (hdr->index_count > 0u) ? 1u : 0u;
    hdr->draw_args[2] = 0u;
    hdr->draw_args[3] = 0u;
    hdr->draw_args[4] = 0u;
}

// ============================================================================
// 5. RaytracingAccelStructEngine & FunctionTableStore Implementation
// ============================================================================

AccelStructSizes RaytracingAccelStructEngine::compute_primitive_sizes(
    const BlasBuildDesc& desc) noexcept {
    uint64_t total_prims = 0u;
    for (const auto& g : desc.geometries) {
        total_prims += g.primitive_count;
    }
    const uint32_t max_nodes =
        (total_prims == 0u) ? 1u
                            : static_cast<uint32_t>(std::min<uint64_t>(2u * total_prims - 1u, UINT32_MAX));
    const uint64_t prims_off = AccelStructHeader::prims_byte_offset(max_nodes);
    const uint64_t hw_bvh_off = align_up_u64(prims_off + total_prims * sizeof(BvhTriangle), 64u);
    const uint64_t max_hw_nodes = (total_prims == 0u) ? 1ull : (2ull * total_prims - 1ull);
    const uint64_t accel = align_up_u64(hw_bvh_off + max_hw_nodes * sizeof(HwBvh8RawNode), 64u);
    const uint64_t build_scratch = align_up_u64(std::max<uint64_t>(256u, total_prims * 128u), 64u);
    const uint64_t update_scratch =
        align_up_u64(std::max<uint64_t>(64u, static_cast<uint64_t>(max_nodes) * 32u), 64u);
    return {accel, build_scratch, update_scratch};
}

AccelStructSizes RaytracingAccelStructEngine::compute_instance_sizes(
    const TlasBuildDesc& desc) noexcept {
    const uint64_t total_inst = desc.instances.size();
    const uint32_t max_nodes =
        (total_inst == 0u) ? 1u
                           : static_cast<uint32_t>(std::min<uint64_t>(2u * total_inst - 1u, UINT32_MAX));
    const uint64_t inst_off = AccelStructHeader::prims_byte_offset(max_nodes);
    const uint64_t hw_bvh_off = align_up_u64(inst_off + total_inst * sizeof(BvhInstance), 64u);
    const uint64_t max_hw_nodes = (total_inst == 0u) ? 1ull : (2ull * total_inst - 1ull);
    const uint64_t hw_inst_off =
        align_up_u64(hw_bvh_off + max_hw_nodes * sizeof(HwBvh8RawNode), 64u);
    const uint64_t accel =
        align_up_u64(hw_inst_off + total_inst * sizeof(HwBvh8InstanceDesc), 64u);
    const uint64_t build_scratch = align_up_u64(std::max<uint64_t>(256u, total_inst * 128u), 64u);
    const uint64_t update_scratch =
        align_up_u64(std::max<uint64_t>(64u, static_cast<uint64_t>(max_nodes) * 32u), 64u);
    return {accel, build_scratch, update_scratch};
}

bool RaytracingAccelStructEngine::build_blas(const BlasBuildDesc& desc,
                                             void* dst_cpu,
                                             uint64_t dst_gpu_va,
                                             uint64_t dst_capacity_bytes) {
    if (!dst_cpu || dst_capacity_bytes < sizeof(AccelStructHeader) + sizeof(Bvh2Node)) {
        return false;
    }

    uint64_t total_prims = 0u;
    for (const auto& g : desc.geometries) total_prims += g.primitive_count;

    struct RawBlasPrim {
        BvhTriangle tri{};
        float coords[3][3]{};
        Aabb box{};
    };

    std::vector<RawBlasPrim> raw_prims;
    std::vector<BvhBuildItem> items;
    raw_prims.reserve(static_cast<size_t>(total_prims));
    items.reserve(static_cast<size_t>(total_prims));

    bool all_opaque = true;
    bool all_non_opaque = true;
    bool all_aabb = true;

    for (uint32_t gi = 0u; gi < static_cast<uint32_t>(desc.geometries.size()); ++gi) {
        const auto& g = desc.geometries[gi];
        for (uint32_t pi = 0u; pi < g.primitive_count; ++pi) {
            RawBlasPrim rp{};
            if (!extract_blas_primitive(g, gi, pi, &rp.tri, &rp.box, rp.coords)) return false;
            if (g.opaque) all_non_opaque = false;
            else all_opaque = false;
            if (g.type != BlasGeometryType::BoundingBoxes) all_aabb = false;

            BvhBuildItem item{};
            item.bounds = rp.box;
            item.centroid = rp.box.centroid();
            item.orig_index = static_cast<uint32_t>(raw_prims.size());
            raw_prims.push_back(rp);
            items.push_back(item);
        }
    }

    std::vector<Bvh2Node> nodes;
    if (items.empty()) {
        Bvh2Node empty_root{};
        empty_root.left_or_first_prim = 0u;
        empty_root.right_or_prim_count = kBvhLeafFlag | 0u;
        nodes.push_back(empty_root);
    } else {
        nodes.reserve(items.size() * 2u);
        const uint32_t leaf_target = desc.prefer_fast_build ? 4u : 2u;
        build_bvh2_recursive(nodes, items, 0u, static_cast<uint32_t>(items.size()),
                             leaf_target, 8u);
    }

    const uint32_t prim_count = static_cast<uint32_t>(items.size());

    // Collapse SAH BVH2 top-down into native Adreno 750 8-wide quantized HW BVH8!
    std::vector<HwBvh8RawNode> hw_nodes;
    build_hw_bvh8_from_bvh2(
        nodes,
        prim_count,
        /*is_tlas=*/false,
        [&](uint32_t ordered_idx) -> Aabb {
            return raw_prims[items[ordered_idx].orig_index].box;
        },
        [&](uint32_t ordered_idx, HwBvh8LeafNode* out_leaf) {
            const RawBlasPrim& rp = raw_prims[items[ordered_idx].orig_index];
            *out_leaf = HwBvh8LeafNode{};
            out_leaf->id = rp.tri.prim_index;
            out_leaf->geometry_id = rp.tri.geom_index;
            std::memcpy(out_leaf->coords, rp.coords, sizeof(rp.coords));
            uint32_t tf = kHwNodeTypeLeaf;
            if ((rp.tri.mask_and_flags & kBvhPrimOpaque) == 0u) tf |= kHwNodeTypeNonOpaque;
            if ((rp.tri.mask_and_flags & kBvhPrimIsAabb) != 0u) tf |= kHwNodeTypeAabb;
            out_leaf->type_flags = tf;
        },
        &hw_nodes);

    const uint32_t node_count = static_cast<uint32_t>(nodes.size());
    const uint32_t hw_node_count = static_cast<uint32_t>(hw_nodes.size());
    const uint64_t nodes_off = AccelStructHeader::nodes_byte_offset();
    const uint64_t prims_off = AccelStructHeader::prims_byte_offset(node_count);
    const uint64_t hw_bvh_off =
        align_up_u64(prims_off + static_cast<uint64_t>(prim_count) * sizeof(BvhTriangle), 64u);
    const uint64_t total_bytes =
        align_up_u64(hw_bvh_off + static_cast<uint64_t>(hw_node_count) * sizeof(HwBvh8RawNode), 64u);
    if (total_bytes > dst_capacity_bytes) return false;

    auto* base = static_cast<uint8_t*>(dst_cpu);
    std::memset(base, 0, static_cast<size_t>(total_bytes));

    uint32_t hw_inst_flags = 0u;
    if (prim_count > 0u) {
        if (all_opaque) hw_inst_flags |= kHwInstanceAllOpaque;
        else if (all_non_opaque) hw_inst_flags |= kHwInstanceAllNonOpaque;
        if (all_aabb) hw_inst_flags |= kHwInstanceAllAabb;
    }

    AccelStructHeader hdr{};
    hdr.magic = kAccelStructMagic;
    hdr.is_tlas = 0u;
    hdr.node_count = node_count;
    hdr.prim_count = prim_count;
    hdr.nodes_gpu_va = dst_gpu_va + nodes_off;
    hdr.prims_or_instances_gpu_va = dst_gpu_va + prims_off;
    hdr.root_bmin[0] = nodes[0].bmin[0];
    hdr.root_bmin[1] = nodes[0].bmin[1];
    hdr.root_bmin[2] = nodes[0].bmin[2];
    hdr.root_bmax[0] = nodes[0].bmax[0];
    hdr.root_bmax[1] = nodes[0].bmax[1];
    hdr.root_bmax[2] = nodes[0].bmax[2];
    hdr.total_bytes = total_bytes;

    hdr.hw_bvh_gpu_va = dst_gpu_va + hw_bvh_off;
    hdr.hw_instances_gpu_va = 0u;
    hdr.hw_node_count = hw_node_count;
    hdr.hw_instance_count = 0u;
    hdr.hw_instance_flags = hw_inst_flags;
    hdr.has_hw_bvh8 = 1u;
    hdr.hw_bvh_byte_offset = hw_bvh_off;
    hdr.hw_instances_byte_offset = 0u;

    std::memcpy(base, &hdr, sizeof(hdr));
    std::memcpy(base + nodes_off, nodes.data(), node_count * sizeof(Bvh2Node));

    auto* dst_prims = reinterpret_cast<BvhTriangle*>(base + prims_off);
    for (uint32_t i = 0u; i < prim_count; ++i) {
        dst_prims[i] = raw_prims[items[i].orig_index].tri;
    }
    if (hw_node_count > 0u) {
        std::memcpy(base + hw_bvh_off, hw_nodes.data(), hw_node_count * sizeof(HwBvh8RawNode));
    }
    return true;
}

bool RaytracingAccelStructEngine::build_tlas(const TlasBuildDesc& desc,
                                             void* dst_cpu,
                                             uint64_t dst_gpu_va,
                                             uint64_t dst_capacity_bytes) {
    if (!dst_cpu || dst_capacity_bytes < sizeof(AccelStructHeader) + sizeof(Bvh2Node)) {
        return false;
    }

    struct RawTlasInst {
        BvhInstance bvh2_inst{};
        HwBvh8InstanceDesc hw_desc{};
        Aabb world_box{};
        uint32_t cull_mask_and_flags = 0u;
    };

    std::vector<RawTlasInst> raw_insts;
    std::vector<BvhBuildItem> items;
    raw_insts.reserve(desc.instances.size());
    items.reserve(desc.instances.size());

    for (const auto& inst : desc.instances) {
        if (inst.mask == 0u || inst.blas_gpu_va == 0u) continue;
        float rm[12]{};
        unpack_affine_matrix(inst.transform_4x3, inst.transform_column_major, rm);

        Aabb world_box{};
        if (inst.blas_cpu && inst.blas_cpu->magic == kAccelStructMagic &&
            inst.blas_cpu->prim_count > 0u) {
            const Vec3 lmin{inst.blas_cpu->root_bmin[0], inst.blas_cpu->root_bmin[1],
                            inst.blas_cpu->root_bmin[2]};
            const Vec3 lmax{inst.blas_cpu->root_bmax[0], inst.blas_cpu->root_bmax[1],
                            inst.blas_cpu->root_bmax[2]};
            for (int c = 0; c < 8; ++c) {
                const Vec3 corner{(c & 1) ? lmax.x : lmin.x,
                                  (c & 2) ? lmax.y : lmin.y,
                                  (c & 4) ? lmax.z : lmin.z};
                world_box.expand(apply_affine_point(rm, corner));
            }
        } else {
            const Vec3 origin = apply_affine_point(rm, {0.0f, 0.0f, 0.0f});
            world_box.expand(origin);
        }

        RawTlasInst ri{};
        ri.world_box = world_box;

        invert_affine_3x4(rm, ri.bvh2_inst.inv_transform_3x4);
        ri.bvh2_inst.blas_gpu_va = inst.blas_gpu_va;
        ri.bvh2_inst.instance_id = inst.instance_id;
        ri.bvh2_inst.mask_and_options =
            static_cast<uint32_t>(inst.mask) |
            (static_cast<uint32_t>(inst.options) << 8u) |
            (static_cast<uint32_t>(inst.intersection_fn_table_offset) << 16u);

        uint32_t hw_flags = (inst.blas_cpu && inst.blas_cpu->magic == kAccelStructMagic)
                                ? inst.blas_cpu->hw_instance_flags
                                : 0u;
        // Metal MTLAccelerationStructureInstanceOptions: bit 2 = Opaque, bit 3 = NonOpaque
        if ((inst.options & (1u << 2u)) != 0u) {
            hw_flags = (hw_flags & ~kHwInstanceAllNonOpaque) | kHwInstanceAllOpaque;
        } else if ((inst.options & (1u << 3u)) != 0u) {
            hw_flags = (hw_flags & ~kHwInstanceAllOpaque) | kHwInstanceAllNonOpaque;
        }

        const uint64_t blas_hw_off =
            (inst.blas_cpu && inst.blas_cpu->magic == kAccelStructMagic &&
             inst.blas_cpu->has_hw_bvh8 != 0u)
                ? inst.blas_cpu->hw_bvh_byte_offset
                : 0ull;

        ri.hw_desc.blas_bvh_gpu_va = inst.blas_gpu_va + blas_hw_off;
        ri.hw_desc.custom_instance_index = inst.instance_id;
        ri.hw_desc.sbt_offset_and_flags =
            (static_cast<uint32_t>(inst.intersection_fn_table_offset) & 0x00ffffffu) |
            ((hw_flags & 0xffu) << 24u);
        std::memcpy(ri.hw_desc.wto_matrix, ri.bvh2_inst.inv_transform_3x4, sizeof(ri.hw_desc.wto_matrix));
        ri.hw_desc.bvh_offset = static_cast<uint32_t>(blas_hw_off);
        std::memcpy(ri.hw_desc.otw_matrix, rm, sizeof(ri.hw_desc.otw_matrix));

        ri.cull_mask_and_flags =
            ((static_cast<uint32_t>(inst.mask) & 0xffu) << 8u) | (hw_flags & 0xffu);

        BvhBuildItem item{};
        item.bounds = world_box;
        item.centroid = world_box.centroid();
        item.orig_index = static_cast<uint32_t>(raw_insts.size());
        raw_insts.push_back(ri);
        items.push_back(item);
    }

    std::vector<Bvh2Node> nodes;
    if (items.empty()) {
        Bvh2Node empty_root{};
        empty_root.left_or_first_prim = 0u;
        empty_root.right_or_prim_count = kBvhLeafFlag | 0u;
        nodes.push_back(empty_root);
    } else {
        nodes.reserve(items.size() * 2u);
        build_bvh2_recursive(nodes, items, 0u, static_cast<uint32_t>(items.size()), 1u, 4u);
    }

    const uint32_t inst_count = static_cast<uint32_t>(items.size());

    // Collapse SAH BVH2 top-down into native Adreno 750 8-wide quantized HW BVH8 TLAS!
    std::vector<HwBvh8RawNode> hw_nodes;
    build_hw_bvh8_from_bvh2(
        nodes,
        inst_count,
        /*is_tlas=*/true,
        [&](uint32_t ordered_idx) -> Aabb {
            return raw_insts[items[ordered_idx].orig_index].world_box;
        },
        [&](uint32_t ordered_idx, HwBvh8LeafNode* out_leaf) {
            const RawTlasInst& ri = raw_insts[items[ordered_idx].orig_index];
            *out_leaf = HwBvh8LeafNode{};
            out_leaf->id = ordered_idx; // Index into HwBvh8InstanceDesc[]
            out_leaf->geometry_id = ri.hw_desc.custom_instance_index;
            out_leaf->coords[0][0] = ri.world_box.bmin.x;
            out_leaf->coords[0][1] = ri.world_box.bmin.y;
            out_leaf->coords[0][2] = ri.world_box.bmin.z;
            out_leaf->coords[1][0] = ri.world_box.bmax.x;
            out_leaf->coords[1][1] = ri.world_box.bmax.y;
            out_leaf->coords[1][2] = ri.world_box.bmax.z;
            out_leaf->coords[2][0] = bits_to_f32(ri.cull_mask_and_flags);
            out_leaf->coords[2][1] = 0.0f;
            out_leaf->coords[2][2] = 0.0f;
            out_leaf->type_flags = kHwNodeTypeTlas | kHwNodeTypeLeaf;
        },
        &hw_nodes);

    const uint32_t node_count = static_cast<uint32_t>(nodes.size());
    const uint32_t hw_node_count = static_cast<uint32_t>(hw_nodes.size());
    const uint64_t nodes_off = AccelStructHeader::nodes_byte_offset();
    const uint64_t inst_off = AccelStructHeader::prims_byte_offset(node_count);
    const uint64_t hw_bvh_off =
        align_up_u64(inst_off + static_cast<uint64_t>(inst_count) * sizeof(BvhInstance), 64u);
    const uint64_t hw_inst_off =
        align_up_u64(hw_bvh_off + static_cast<uint64_t>(hw_node_count) * sizeof(HwBvh8RawNode), 64u);
    const uint64_t total_bytes =
        align_up_u64(hw_inst_off + static_cast<uint64_t>(inst_count) * sizeof(HwBvh8InstanceDesc), 64u);
    if (total_bytes > dst_capacity_bytes) return false;

    auto* base = static_cast<uint8_t*>(dst_cpu);
    std::memset(base, 0, static_cast<size_t>(total_bytes));

    AccelStructHeader hdr{};
    hdr.magic = kAccelStructMagic;
    hdr.is_tlas = 1u;
    hdr.node_count = node_count;
    hdr.prim_count = inst_count;
    hdr.nodes_gpu_va = dst_gpu_va + nodes_off;
    hdr.prims_or_instances_gpu_va = dst_gpu_va + inst_off;
    hdr.root_bmin[0] = nodes[0].bmin[0];
    hdr.root_bmin[1] = nodes[0].bmin[1];
    hdr.root_bmin[2] = nodes[0].bmin[2];
    hdr.root_bmax[0] = nodes[0].bmax[0];
    hdr.root_bmax[1] = nodes[0].bmax[1];
    hdr.root_bmax[2] = nodes[0].bmax[2];
    hdr.total_bytes = total_bytes;

    hdr.hw_bvh_gpu_va = dst_gpu_va + hw_bvh_off;
    hdr.hw_instances_gpu_va = dst_gpu_va + hw_inst_off;
    hdr.hw_node_count = hw_node_count;
    hdr.hw_instance_count = inst_count;
    hdr.hw_instance_flags = 0u;
    hdr.has_hw_bvh8 = 1u;
    hdr.hw_bvh_byte_offset = hw_bvh_off;
    hdr.hw_instances_byte_offset = hw_inst_off;

    std::memcpy(base, &hdr, sizeof(hdr));
    std::memcpy(base + nodes_off, nodes.data(), node_count * sizeof(Bvh2Node));

    auto* dst_insts = reinterpret_cast<BvhInstance*>(base + inst_off);
    auto* dst_hw_insts = reinterpret_cast<HwBvh8InstanceDesc*>(base + hw_inst_off);
    for (uint32_t i = 0u; i < inst_count; ++i) {
        const RawTlasInst& ri = raw_insts[items[i].orig_index];
        dst_insts[i] = ri.bvh2_inst;
        dst_hw_insts[i] = ri.hw_desc;
    }
    if (hw_node_count > 0u) {
        std::memcpy(base + hw_bvh_off, hw_nodes.data(), hw_node_count * sizeof(HwBvh8RawNode));
    }
    return true;
}

bool RaytracingAccelStructEngine::refit_blas(const BlasBuildDesc& desc,
                                             void* accel_cpu,
                                             uint64_t accel_gpu_va) {
    if (!accel_cpu) return false;
    auto* hdr = static_cast<AccelStructHeader*>(accel_cpu);
    uint64_t desc_prims = 0u;
    for (const auto& g : desc.geometries) desc_prims += g.primitive_count;

    if (hdr->magic != kAccelStructMagic || hdr->is_tlas != 0u ||
        hdr->node_count == 0u || hdr->prim_count != desc_prims) {
        return build_blas(desc, accel_cpu, accel_gpu_va);
    }

    auto* base = static_cast<uint8_t*>(accel_cpu);
    auto* nodes = reinterpret_cast<Bvh2Node*>(base + AccelStructHeader::nodes_byte_offset());
    auto* prims = reinterpret_cast<BvhTriangle*>(
        base + AccelStructHeader::prims_byte_offset(hdr->node_count));

    // 1. Refresh every BVH2 primitive in-place using stored `(geom_index, prim_index)`.
    std::vector<Aabb> prim_boxes(hdr->prim_count);
    for (uint32_t i = 0u; i < hdr->prim_count; ++i) {
        const uint32_t gi = prims[i].geom_index;
        const uint32_t pi = prims[i].prim_index;
        if (gi >= desc.geometries.size() || pi >= desc.geometries[gi].primitive_count) {
            return build_blas(desc, accel_cpu, accel_gpu_va);
        }
        BvhTriangle updated{};
        if (!extract_blas_primitive(desc.geometries[gi], gi, pi, &updated, &prim_boxes[i])) {
            return false;
        }
        prims[i] = updated;
    }

    // 2. Bottom-up BVH2 AABB refit (DFS pre-order guarantees children indices > parent index).
    for (uint32_t ni = hdr->node_count; ni-- > 0u;) {
        Bvh2Node& n = nodes[ni];
        Aabb box{};
        if (n.is_leaf()) {
            const uint32_t first = n.first_prim();
            const uint32_t cnt = n.prim_count();
            for (uint32_t k = 0u; k < cnt; ++k) {
                box.expand(prim_boxes[first + k]);
            }
        } else {
            const Bvh2Node& lc = nodes[n.left_child()];
            const Bvh2Node& rc = nodes[n.right_child()];
            box.expand(Vec3{lc.bmin[0], lc.bmin[1], lc.bmin[2]});
            box.expand(Vec3{lc.bmax[0], lc.bmax[1], lc.bmax[2]});
            box.expand(Vec3{rc.bmin[0], rc.bmin[1], rc.bmin[2]});
            box.expand(Vec3{rc.bmax[0], rc.bmax[1], rc.bmax[2]});
        }
        if (!box.valid()) {
            box.bmin = {0.0f, 0.0f, 0.0f};
            box.bmax = {0.0f, 0.0f, 0.0f};
        }
        n.bmin[0] = box.bmin.x; n.bmin[1] = box.bmin.y; n.bmin[2] = box.bmin.z;
        n.bmax[0] = box.bmax.x; n.bmax[1] = box.bmax.y; n.bmax[2] = box.bmax.z;
    }

    // 3. Bottom-up Adreno 750 HW BVH8 refit & conservative re-quantization (BFS topological order).
    if (hdr->has_hw_bvh8 != 0u && hdr->hw_node_count > 0u && hdr->hw_bvh_byte_offset >= sizeof(AccelStructHeader)) {
        auto* hw_nodes = reinterpret_cast<HwBvh8RawNode*>(base + hdr->hw_bvh_byte_offset);
        std::vector<Aabb> hw_boxes(hdr->hw_node_count);
        for (uint32_t ni = hdr->hw_node_count; ni-- > 0u;) {
            uint32_t type_word = 0u;
            std::memcpy(&type_word, hw_nodes[ni].bytes + 60u, sizeof(type_word));
            if ((type_word & kHwNodeTypeLeaf) != 0u) {
                HwBvh8LeafNode leaf{};
                std::memcpy(&leaf, hw_nodes[ni].bytes, sizeof(leaf));
                const uint32_t gi = leaf.geometry_id;
                const uint32_t pi = leaf.id;
                if (gi >= desc.geometries.size() || pi >= desc.geometries[gi].primitive_count) {
                    return build_blas(desc, accel_cpu, accel_gpu_va);
                }
                BvhTriangle tmp_tri{};
                Aabb leaf_box{};
                float raw_coords[3][3]{};
                if (!extract_blas_primitive(desc.geometries[gi], gi, pi, &tmp_tri, &leaf_box,
                                            raw_coords)) {
                    return false;
                }
                std::memcpy(leaf.coords, raw_coords, sizeof(raw_coords));
                std::memcpy(hw_nodes[ni].bytes, &leaf, sizeof(leaf));
                hw_boxes[ni] = leaf_box;
            } else {
                HwBvh8InternalNode internal{};
                std::memcpy(&internal, hw_nodes[ni].bytes, sizeof(internal));
                Aabb child_boxes[8]{};
                Aabb parent_box{};
                const uint32_t cnt = std::min<uint32_t>(internal.child_count, 8u);
                for (uint32_t c = 0u; c < cnt; ++c) {
                    const uint32_t cid = internal.id + c;
                    if (cid < hdr->hw_node_count) {
                        child_boxes[c] = hw_boxes[cid];
                        parent_box.expand(child_boxes[c]);
                    }
                }
                quantize_hw_bvh8_internal_node(&internal, internal.id, child_boxes, cnt,
                                               /*is_tlas=*/false);
                std::memcpy(hw_nodes[ni].bytes, &internal, sizeof(internal));
                hw_boxes[ni] = parent_box;
            }
        }
    }

    hdr->root_bmin[0] = nodes[0].bmin[0];
    hdr->root_bmin[1] = nodes[0].bmin[1];
    hdr->root_bmin[2] = nodes[0].bmin[2];
    hdr->root_bmax[0] = nodes[0].bmax[0];
    hdr->root_bmax[1] = nodes[0].bmax[1];
    hdr->root_bmax[2] = nodes[0].bmax[2];
    if (accel_gpu_va != 0u) {
        hdr->nodes_gpu_va = accel_gpu_va + AccelStructHeader::nodes_byte_offset();
        hdr->prims_or_instances_gpu_va =
            accel_gpu_va + AccelStructHeader::prims_byte_offset(hdr->node_count);
        if (hdr->has_hw_bvh8 != 0u) {
            hdr->hw_bvh_gpu_va = accel_gpu_va + hdr->hw_bvh_byte_offset;
        }
    }
    return true;
}

uint64_t RaytracingAccelStructEngine::compacted_size(const void* src_cpu) noexcept {
    if (!src_cpu) return 0u;
    const auto* hdr = static_cast<const AccelStructHeader*>(src_cpu);
    if (hdr->magic != kAccelStructMagic) return 0u;
    if (hdr->node_count == 0u && hdr->has_hw_bvh8 != 0u) {
        uint64_t end = align_up_u64(sizeof(AccelStructHeader), 64u);
        end = align_up_u64(end + static_cast<uint64_t>(hdr->hw_node_count) * sizeof(HwBvh8RawNode),
                           64u);
        if (hdr->is_tlas != 0u) {
            end = align_up_u64(
                end + static_cast<uint64_t>(hdr->hw_instance_count) * sizeof(HwBvh8InstanceDesc),
                64u);
        }
        return end;
    }
    const uint64_t prims_off = AccelStructHeader::prims_byte_offset(hdr->node_count);
    const size_t elem_size = (hdr->is_tlas != 0u) ? sizeof(BvhInstance) : sizeof(BvhTriangle);
    uint64_t end = align_up_u64(prims_off + static_cast<uint64_t>(hdr->prim_count) * elem_size, 64u);
    if (hdr->has_hw_bvh8 != 0u) {
        end = align_up_u64(end + static_cast<uint64_t>(hdr->hw_node_count) * sizeof(HwBvh8RawNode),
                           64u);
        if (hdr->is_tlas != 0u) {
            end = align_up_u64(
                end + static_cast<uint64_t>(hdr->hw_instance_count) * sizeof(HwBvh8InstanceDesc),
                64u);
        }
    }
    return end;
}

bool RaytracingAccelStructEngine::copy_and_compact(const void* src_cpu,
                                                   void* dst_cpu,
                                                   uint64_t dst_gpu_va,
                                                   uint64_t dst_capacity_bytes) noexcept {
    if (!src_cpu || !dst_cpu) return false;
    const auto* src_hdr = static_cast<const AccelStructHeader*>(src_cpu);
    if (src_hdr->magic != kAccelStructMagic) return false;

    const uint64_t compact_bytes = compacted_size(src_cpu);
    if (compact_bytes == 0u || compact_bytes > dst_capacity_bytes) return false;

    const auto* src_base = static_cast<const uint8_t*>(src_cpu);
    auto* dst_base = static_cast<uint8_t*>(dst_cpu);

    const uint64_t nodes_off = AccelStructHeader::nodes_byte_offset();
    const uint64_t dst_prims_off = AccelStructHeader::prims_byte_offset(src_hdr->node_count);
    uint64_t src_prims_off = dst_prims_off;
    if (src_hdr->nodes_gpu_va != 0u &&
        src_hdr->prims_or_instances_gpu_va >= src_hdr->nodes_gpu_va) {
        src_prims_off = nodes_off + (src_hdr->prims_or_instances_gpu_va - src_hdr->nodes_gpu_va);
    }

    const size_t nodes_bytes = static_cast<size_t>(src_hdr->node_count) * sizeof(Bvh2Node);
    const size_t elem_size = (src_hdr->is_tlas != 0u) ? sizeof(BvhInstance) : sizeof(BvhTriangle);
    const size_t prims_bytes = static_cast<size_t>(src_hdr->prim_count) * elem_size;

    const uint64_t dst_hw_bvh_off = align_up_u64(dst_prims_off + prims_bytes, 64u);
    const size_t hw_nodes_bytes =
        (src_hdr->has_hw_bvh8 != 0u)
            ? (static_cast<size_t>(src_hdr->hw_node_count) * sizeof(HwBvh8RawNode))
            : 0u;
    const uint64_t dst_hw_inst_off = align_up_u64(dst_hw_bvh_off + hw_nodes_bytes, 64u);
    const size_t hw_inst_bytes =
        (src_hdr->has_hw_bvh8 != 0u && src_hdr->is_tlas != 0u)
            ? (static_cast<size_t>(src_hdr->hw_instance_count) * sizeof(HwBvh8InstanceDesc))
            : 0u;

    const uint64_t src_hw_bvh_off = src_hdr->hw_bvh_byte_offset;
    const uint64_t src_hw_inst_off = src_hdr->hw_instances_byte_offset;

    AccelStructHeader dst_hdr = *src_hdr;
    dst_hdr.nodes_gpu_va = dst_gpu_va + nodes_off;
    dst_hdr.prims_or_instances_gpu_va = dst_gpu_va + dst_prims_off;
    if (dst_hdr.has_hw_bvh8 != 0u) {
        dst_hdr.hw_bvh_byte_offset = dst_hw_bvh_off;
        dst_hdr.hw_bvh_gpu_va = dst_gpu_va + dst_hw_bvh_off;
        if (dst_hdr.is_tlas != 0u) {
            dst_hdr.hw_instances_byte_offset = dst_hw_inst_off;
            dst_hdr.hw_instances_gpu_va = dst_gpu_va + dst_hw_inst_off;
        }
    }
    dst_hdr.total_bytes = compact_bytes;

    if (src_base == dst_base) {
        if (src_prims_off != dst_prims_off && prims_bytes > 0u) {
            std::memmove(dst_base + dst_prims_off, src_base + src_prims_off, prims_bytes);
        }
        if (hw_nodes_bytes > 0u && src_hw_bvh_off != dst_hw_bvh_off) {
            std::memmove(dst_base + dst_hw_bvh_off, src_base + src_hw_bvh_off, hw_nodes_bytes);
        }
        if (hw_inst_bytes > 0u && src_hw_inst_off != dst_hw_inst_off) {
            std::memmove(dst_base + dst_hw_inst_off, src_base + src_hw_inst_off, hw_inst_bytes);
        }
        std::memcpy(dst_base, &dst_hdr, sizeof(dst_hdr));
        return true;
    }

    std::memset(dst_base, 0, static_cast<size_t>(compact_bytes));
    std::memcpy(dst_base, &dst_hdr, sizeof(dst_hdr));
    if (nodes_bytes > 0u) {
        std::memcpy(dst_base + nodes_off, src_base + nodes_off, nodes_bytes);
    }
    if (prims_bytes > 0u) {
        std::memcpy(dst_base + dst_prims_off, src_base + src_prims_off, prims_bytes);
    }
    if (hw_nodes_bytes > 0u) {
        std::memcpy(dst_base + dst_hw_bvh_off, src_base + src_hw_bvh_off, hw_nodes_bytes);
    }
    if (hw_inst_bytes > 0u) {
        std::memcpy(dst_base + dst_hw_inst_off, src_base + src_hw_inst_off, hw_inst_bytes);
    }
    return true;
}

bool RaytracingAccelStructEngine::dequantize_hw_bvh8_child_aabb(
    const HwBvh8InternalNode& node,
    uint32_t child_idx,
    float out_bmin[3],
    float out_bmax[3]) noexcept {
    if (child_idx >= 8u || !out_bmin || !out_bmax) return false;
    for (int a = 0; a < 3; ++a) {
        const uint8_t mmin = node.mantissas[child_idx][0][a];
        const uint8_t mmax = node.mantissas[child_idx][1][a];
        if (mmin > mmax) return false; // Unused/empty slot (`0xff > 0x00`)
        const float base_f = bf16_to_float(node.bases[a]);
        const float scale_f = std::ldexp(1.0f, static_cast<int>(node.exponents[a]) - 127 - 7);
        out_bmin[a] = base_f + static_cast<float>(mmin) * scale_f;
        out_bmax[a] = base_f + static_cast<float>(mmax) * scale_f;
    }
    return true;
}

HwRayIntersectionResult RaytracingAccelStructEngine::emulate_hw_ray_intersection(
    const void* hw_bvh_nodes,
    uint32_t hw_node_count,
    uint32_t node_id,
    const float origin[3],
    const float dir[3],
    float tmin,
    float tmax,
    uint32_t cull_mask) noexcept {
    HwRayIntersectionResult res{};
    if (!hw_bvh_nodes || node_id >= hw_node_count || !origin || !dir) return res;

    const auto* node_bytes =
        static_cast<const uint8_t*>(hw_bvh_nodes) + static_cast<size_t>(node_id) * 64u;
    uint32_t type_word = 0u;
    std::memcpy(&type_word, node_bytes + 60u, sizeof(type_word));

    const bool is_tlas = (type_word & kHwNodeTypeTlas) != 0u;
    const bool is_leaf = (type_word & kHwNodeTypeLeaf) != 0u;
    const bool is_non_opaque = (type_word & kHwNodeTypeNonOpaque) != 0u;
    const bool is_aabb = (type_word & kHwNodeTypeAabb) != 0u;

    const Vec3 ro{origin[0], origin[1], origin[2]};
    const Vec3 rd{dir[0], dir[1], dir[2]};
    const Vec3 inv_rd = safe_inv_dir(rd);

    if (!is_leaf) {
        HwBvh8InternalNode in{};
        std::memcpy(&in, node_bytes, sizeof(in));
        res.is_leaf = false;

        uint32_t hit_offsets[8]{};
        float hit_ts[8]{};
        uint32_t hit_cnt = 0u;

        // Test all 8 child slots (unused slots have min=0xff > max=0x00 and fail cleanly).
        for (uint32_t c = 0u; c < 8u; ++c) {
            float cmin[3]{}, cmax[3]{};
            if (!dequantize_hw_bvh8_child_aabb(in, c, cmin, cmax)) continue;
            if (c >= in.child_count) continue;
            const uint32_t cid = in.id + c;
            if (cid >= hw_node_count) continue;
            float tnear = 0.0f;
            if (intersect_ray_aabb(ro, rd, inv_rd, cmin, cmax, tmin, tmax, &tnear)) {
                hit_offsets[hit_cnt] = c;
                hit_ts[hit_cnt] = tnear;
                ++hit_cnt;
            }
        }

        // Order intersected children near-to-far (insertion sort on <= 8 elements).
        for (uint32_t i = 1u; i < hit_cnt; ++i) {
            const uint32_t key_off = hit_offsets[i];
            const float key_t = hit_ts[i];
            uint32_t j = i;
            while (j > 0u && hit_ts[j - 1u] > key_t) {
                hit_offsets[j] = hit_offsets[j - 1u];
                hit_ts[j] = hit_ts[j - 1u];
                --j;
            }
            hit_offsets[j] = key_off;
            hit_ts[j] = key_t;
        }

        // Exact Adreno 750 silicon internal-node output encoding:
        //   r0 (`status`): status[7:4] = hit_cnt, bit 8 = kHwIsectTlas
        //   r1: base_child_id (`in.id`)
        //   r2: 0
        //   r3: packed 3-bit child offsets << (8 + k*3), k = 0..hit_cnt-1 (near-to-far)
        //   r4: 0
        uint32_t packed_offsets = 0u;
        for (uint32_t k = 0u; k < hit_cnt; ++k) {
            packed_offsets |= (hit_offsets[k] & 0x7u) << (8u + k * 3u);
        }
        const uint32_t status =
            (is_tlas ? kHwIsectTlas : 0u) | ((hit_cnt & 0xfu) << kHwIsectCountShift);

        res.flags = status;
        res.hw_regs[0] = status;
        res.hw_regs[1] = in.id;
        res.hw_regs[2] = 0u;
        res.hw_regs[3] = packed_offsets;
        res.hw_regs[4] = 0u;

        res.hit_child_count = hit_cnt;
        res.hit = (hit_cnt > 0u);
        for (uint32_t i = 0u; i < hit_cnt; ++i) {
            res.hit_child_ids[i] = in.id + hit_offsets[i];
            res.hit_child_t[i] = hit_ts[i];
        }
        return res;
    }

    // Leaf node (BLAS triangle, BLAS AABB, or TLAS instance box).
    // Exact Adreno 750 silicon leaf encoding:
    //   - Always sets kHwIsectLeaf (and TLAS/NonOpaque/AABB flags);
    //   - On hit:  status[7:4] = count = 1, r1 = leaf.id, r2 = bits(t), r3 = bits(u), r4 = bits(v);
    //   - On miss: status[7:4] = count = 0, r1..r4 = 0.
    HwBvh8LeafNode leaf{};
    std::memcpy(&leaf, node_bytes, sizeof(leaf));
    res.is_leaf = true;
    uint32_t status = kHwIsectLeaf | (is_tlas ? kHwIsectTlas : 0u) |
                      (is_non_opaque ? kHwIsectNonOpaque : 0u) | (is_aabb ? kHwIsectAabb : 0u);
    res.flags = status;
    res.hw_regs[0] = status;

    if (is_tlas) {
        const uint32_t cull_mask_and_flags = f32_to_bits(leaf.coords[2][0]);
        const uint32_t inst_mask = (cull_mask_and_flags >> 8u) & 0xffu;
        if ((inst_mask & cull_mask) == 0u) return res;
        float tnear = 0.0f;
        if (intersect_ray_aabb(ro, rd, inv_rd, leaf.coords[0], leaf.coords[1], tmin, tmax, &tnear)) {
            status |= (1u << kHwIsectCountShift);
            res.flags = status;
            res.hit = true;
            res.t = tnear;
            res.id = leaf.id;
            res.geometry_id = leaf.geometry_id;
            res.front_facing = true;
            res.hw_regs[0] = status;
            res.hw_regs[1] = leaf.id;
            res.hw_regs[2] = f32_to_bits(tnear);
            res.hw_regs[3] = 0u;
            res.hw_regs[4] = 0u;
        }
        return res;
    }

    if (is_aabb) {
        float tnear = 0.0f;
        if (intersect_ray_aabb(ro, rd, inv_rd, leaf.coords[0], leaf.coords[1], tmin, tmax, &tnear)) {
            status |= (1u << kHwIsectCountShift);
            res.flags = status;
            res.hit = true;
            res.t = tnear;
            res.id = leaf.id;
            res.geometry_id = leaf.geometry_id;
            res.front_facing = true;
            res.hw_regs[0] = status;
            res.hw_regs[1] = leaf.id;
            res.hw_regs[2] = f32_to_bits(tnear);
            res.hw_regs[3] = 0u;
            res.hw_regs[4] = 0u;
        }
        return res;
    }

    // Triangle leaf: Möller-Trumbore intersection against raw FP32 vertices coords[0..2]
    const Vec3 v0{leaf.coords[0][0], leaf.coords[0][1], leaf.coords[0][2]};
    const Vec3 v1{leaf.coords[1][0], leaf.coords[1][1], leaf.coords[1][2]};
    const Vec3 v2{leaf.coords[2][0], leaf.coords[2][1], leaf.coords[2][2]};
    const Vec3 e1 = v1 - v0;
    const Vec3 e2 = v2 - v0;
    const Vec3 pvec = cross3(rd, e2);
    const float det = dot3(e1, pvec);
    if (std::fabs(det) < 1e-8f) return res;
    const float inv_det = 1.0f / det;
    const Vec3 tvec = ro - v0;
    const float u = dot3(tvec, pvec) * inv_det;
    if (u < 0.0f || u > 1.0f) return res;
    const Vec3 qvec = cross3(tvec, e1);
    const float v = dot3(rd, qvec) * inv_det;
    if (v < 0.0f || (u + v) > 1.0f) return res;
    const float t = dot3(e2, qvec) * inv_det;
    if (t < tmin || t > tmax) return res;

    res.front_facing = (det > 0.0f);
    if (!res.front_facing) status |= kHwIsectBackFace;
    status |= (1u << kHwIsectCountShift);
    res.flags = status;
    res.hit = true;
    res.t = t;
    res.bary_u = u;
    res.bary_v = v;
    res.id = leaf.id;
    res.geometry_id = leaf.geometry_id;
    res.hw_regs[0] = status;
    res.hw_regs[1] = leaf.id;
    res.hw_regs[2] = f32_to_bits(t);
    res.hw_regs[3] = f32_to_bits(u);
    res.hw_regs[4] = f32_to_bits(v);
    return res;
}

RayHit RaytracingAccelStructEngine::trace_ray_hw_bvh8(const AccelStructHeader* accel,
                                                      const float origin[3],
                                                      const float dir[3],
                                                      float tmin,
                                                      float tmax,
                                                      uint32_t mask,
                                                      const BlasResolver& blas_resolver,
                                                      bool accept_any_hit) noexcept {
    RayHit best{};
    best.t = tmax;
    if (!accel || accel->magic != kAccelStructMagic || accel->has_hw_bvh8 == 0u ||
        accel->hw_node_count == 0u || accel->prim_count == 0u || !origin || !dir) {
        return best;
    }

    const auto* base = reinterpret_cast<const uint8_t*>(accel);
    const auto* hw_nodes_bytes = base + accel->hw_bvh_byte_offset;
    const auto* hw_insts =
        (accel->is_tlas != 0u && accel->hw_instance_count > 0u)
            ? reinterpret_cast<const HwBvh8InstanceDesc*>(base + accel->hw_instances_byte_offset)
            : nullptr;

    const Vec3 ro{origin[0], origin[1], origin[2]};
    const Vec3 rd{dir[0], dir[1], dir[2]};

    uint32_t stack[256]{};
    int sp = 0;
    stack[sp++] = 0u;

    while (sp > 0) {
        const uint32_t cur_node_id = stack[--sp];

        const HwRayIntersectionResult r = emulate_hw_ray_intersection(
            hw_nodes_bytes, accel->hw_node_count, cur_node_id, origin, dir, tmin, best.t, mask);

        // Decode exact Adreno 750 silicon output registers `hw_regs[0..4]`:
        const uint32_t status = r.hw_regs[0];
        const uint32_t count = (status & kHwIsectCountMask) >> kHwIsectCountShift;
        const bool is_leaf = (status & kHwIsectLeaf) != 0u;

        if (!is_leaf) {
            // Internal node: r1 = base_child_id, r3 = packed 3-bit child offsets << (8 + k*3).
            // Push farthest child first so nearest child is popped next.
            const uint32_t base_child_id = r.hw_regs[1];
            const uint32_t packed_offsets = r.hw_regs[3];
            const uint32_t hit_cnt = std::min<uint32_t>(count, 8u);
            for (uint32_t k = hit_cnt; k-- > 0u;) {
                const uint32_t child_off = (packed_offsets >> (8u + k * 3u)) & 0x7u;
                const uint32_t child_id = base_child_id + child_off;
                if (sp < 256) {
                    stack[sp++] = child_id;
                }
            }
            continue;
        }

        // Leaf node: count == 1 on hit, count == 0 on miss.
        if (count == 0u) continue;

        const uint32_t hit_id = r.hw_regs[1];
        const float hit_t = bits_to_f32(r.hw_regs[2]);
        const float hit_u = bits_to_f32(r.hw_regs[3]);
        const float hit_v = bits_to_f32(r.hw_regs[4]);
        const bool is_tlas_leaf = (status & kHwIsectTlas) != 0u;
        const bool front_facing = (status & kHwIsectBackFace) == 0u;

        if (accel->is_tlas == 0u && !is_tlas_leaf) {
            if (hit_t >= tmin && hit_t <= best.t) {
                uint32_t geom_id = 0u;
                std::memcpy(&geom_id,
                            hw_nodes_bytes + static_cast<size_t>(cur_node_id) * 64u +
                                offsetof(HwBvh8LeafNode, geometry_id),
                            sizeof(geom_id));
                best.hit = true;
                best.t = hit_t;
                best.u = hit_u;
                best.v = hit_v;
                best.geom_index = geom_id;
                best.prim_index = hit_id;
                best.front_facing = front_facing;
                if (accept_any_hit) return best;
            }
        } else if (accel->is_tlas != 0u && is_tlas_leaf) {
            if (!hw_insts || hit_id >= accel->hw_instance_count || !blas_resolver) continue;
            const HwBvh8InstanceDesc& inst = hw_insts[hit_id];
            const AccelStructHeader* blas = blas_resolver(inst.blas_bvh_gpu_va);
            if (!blas && inst.bvh_offset > 0u && inst.blas_bvh_gpu_va >= inst.bvh_offset) {
                blas = blas_resolver(inst.blas_bvh_gpu_va - inst.bvh_offset);
            }
            if (!blas) continue;

            const Vec3 obj_o = apply_affine_point(inst.wto_matrix, ro);
            const Vec3 obj_d = apply_affine_dir(inst.wto_matrix, rd);
            const float oo[3] = {obj_o.x, obj_o.y, obj_o.z};
            const float od[3] = {obj_d.x, obj_d.y, obj_d.z};

            const RayHit sub =
                trace_ray_hw_bvh8(blas, oo, od, tmin, best.t, 0xffu, {}, accept_any_hit);
            if (sub.hit && sub.t <= best.t) {
                best = sub;
                best.instance_id = inst.custom_instance_index;
                if (accept_any_hit) return best;
            }
        }
    }

    return best;
}

RayHit RaytracingAccelStructEngine::trace_ray(const AccelStructHeader* accel,
                                              const float origin[3],
                                              const float dir[3],
                                              float tmin,
                                              float tmax,
                                              uint32_t mask,
                                              const BlasResolver& blas_resolver,
                                              bool accept_any_hit) noexcept {
    RayHit best{};
    best.t = tmax;
    if (!accel || accel->magic != kAccelStructMagic || accel->node_count == 0u ||
        accel->prim_count == 0u || !origin || !dir) {
        return best;
    }

    const auto* base = reinterpret_cast<const uint8_t*>(accel);
    const auto* nodes = reinterpret_cast<const Bvh2Node*>(base + AccelStructHeader::nodes_byte_offset());
    const uint64_t prims_off = AccelStructHeader::prims_byte_offset(accel->node_count);

    const Vec3 ro{origin[0], origin[1], origin[2]};
    const Vec3 rd{dir[0], dir[1], dir[2]};
    const Vec3 inv_rd = safe_inv_dir(rd);

    float root_tnear = 0.0f;
    if (!intersect_ray_aabb(ro, rd, inv_rd, nodes[0].bmin, nodes[0].bmax, tmin, best.t, &root_tnear)) {
        return best;
    }

    uint32_t stack[128]{};
    int sp = 0;
    stack[sp++] = 0u;

    while (sp > 0) {
        const uint32_t ni = stack[--sp];
        const Bvh2Node& node = nodes[ni];

        if (node.is_leaf()) {
            const uint32_t first = node.first_prim();
            const uint32_t cnt = node.prim_count();
            if (accel->is_tlas == 0u) {
                const auto* prims = reinterpret_cast<const BvhTriangle*>(base + prims_off);
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const BvhTriangle& tri = prims[first + k];
                    if ((tri.mask_and_flags & mask) == 0u) continue;

                    if ((tri.mask_and_flags & kBvhPrimIsAabb) != 0u) {
                        float t_aabb = 0.0f;
                        if (intersect_ray_aabb(ro, rd, inv_rd, tri.v0, tri.e1, tmin, best.t, &t_aabb)) {
                            best.hit = true;
                            best.t = t_aabb;
                            best.u = 0.0f;
                            best.v = 0.0f;
                            best.geom_index = tri.geom_index;
                            best.prim_index = tri.prim_index;
                            best.front_facing = true;
                            if (accept_any_hit) return best;
                        }
                        continue;
                    }

                    const Vec3 v0{tri.v0[0], tri.v0[1], tri.v0[2]};
                    const Vec3 e1{tri.e1[0], tri.e1[1], tri.e1[2]};
                    const Vec3 e2{tri.e2[0], tri.e2[1], tri.e2[2]};
                    const Vec3 pvec = cross3(rd, e2);
                    const float det = dot3(e1, pvec);
                    if (std::fabs(det) < 1e-8f) continue;
                    const float inv_det = 1.0f / det;
                    const Vec3 tvec = ro - v0;
                    const float u = dot3(tvec, pvec) * inv_det;
                    if (u < 0.0f || u > 1.0f) continue;
                    const Vec3 qvec = cross3(tvec, e1);
                    const float v = dot3(rd, qvec) * inv_det;
                    if (v < 0.0f || (u + v) > 1.0f) continue;
                    const float t = dot3(e2, qvec) * inv_det;
                    if (t < tmin || t > best.t) continue;

                    best.hit = true;
                    best.t = t;
                    best.u = u;
                    best.v = v;
                    best.geom_index = tri.geom_index;
                    best.prim_index = tri.prim_index;
                    best.front_facing = (det > 0.0f);
                    if (accept_any_hit) return best;
                }
            } else {
                const auto* insts = reinterpret_cast<const BvhInstance*>(base + prims_off);
                for (uint32_t k = 0u; k < cnt; ++k) {
                    const BvhInstance& inst = insts[first + k];
                    if ((inst.mask_and_options & mask) == 0u) continue;
                    if (!blas_resolver) continue;
                    const AccelStructHeader* blas = blas_resolver(inst.blas_gpu_va);
                    if (!blas) continue;

                    const Vec3 obj_o = apply_affine_point(inst.inv_transform_3x4, ro);
                    const Vec3 obj_d = apply_affine_dir(inst.inv_transform_3x4, rd);
                    const float oo[3] = {obj_o.x, obj_o.y, obj_o.z};
                    const float od[3] = {obj_d.x, obj_d.y, obj_d.z};

                    const RayHit sub = trace_ray(blas, oo, od, tmin, best.t, 0xffu,
                                                 {}, accept_any_hit);
                    if (sub.hit && sub.t <= best.t) {
                        best = sub;
                        best.instance_id = inst.instance_id;
                        if (accept_any_hit) return best;
                    }
                }
            }
            continue;
        }

        const uint32_t lc = node.left_child();
        const uint32_t rc = node.right_child();
        float tl = 0.0f, tr = 0.0f;
        const bool hit_l =
            intersect_ray_aabb(ro, rd, inv_rd, nodes[lc].bmin, nodes[lc].bmax, tmin, best.t, &tl);
        const bool hit_r =
            intersect_ray_aabb(ro, rd, inv_rd, nodes[rc].bmin, nodes[rc].bmax, tmin, best.t, &tr);

        if (hit_l && hit_r) {
            // Push farther child first so nearer child is popped first.
            if (tl <= tr) {
                if (sp < 126) { stack[sp++] = rc; stack[sp++] = lc; }
            } else {
                if (sp < 126) { stack[sp++] = lc; stack[sp++] = rc; }
            }
        } else if (hit_l) {
            if (sp < 127) stack[sp++] = lc;
        } else if (hit_r) {
            if (sp < 127) stack[sp++] = rc;
        }
    }

    return best;
}

FunctionTableStore::FunctionTableStore(Kind kind, uint32_t function_count)
    : kind_(kind), func_ids_(function_count, kFnHandleNull) {}

void FunctionTableStore::resize(uint32_t function_count) {
    func_ids_.assign(function_count, kFnHandleNull);
}

void FunctionTableStore::set_function(uint32_t index, uint32_t func_handle_id) {
    if (index >= func_ids_.size()) return;
    func_ids_[index] = func_handle_id;
}

void FunctionTableStore::set_functions(uint32_t start_index,
                                       const uint32_t* func_handle_ids,
                                       uint32_t count) {
    if (!func_handle_ids) return;
    for (uint32_t i = 0u; i < count; ++i) {
        if (start_index + i >= func_ids_.size()) break;
        func_ids_[start_index + i] = func_handle_ids[i];
    }
}

void FunctionTableStore::set_opaque_triangle_intersection_function(uint32_t index) {
    set_function(index, kFnHandleOpaqueTriangle);
}

void FunctionTableStore::set_opaque_triangle_intersection_function_range(uint32_t start_index,
                                                                         uint32_t count) {
    for (uint32_t i = 0u; i < count; ++i) {
        if (start_index + i >= func_ids_.size()) break;
        func_ids_[start_index + i] = kFnHandleOpaqueTriangle;
    }
}

void FunctionTableStore::set_opaque_bounding_box_intersection_function(uint32_t index) {
    set_function(index, kFnHandleOpaqueBoundingBox);
}

void FunctionTableStore::set_opaque_curve_intersection_function(uint32_t index) {
    set_function(index, kFnHandleOpaqueCurve);
}

void FunctionTableStore::set_buffer(uint32_t slot, uint64_t gpu_va, uint64_t offset) {
    if (slot >= kMaxBoundBuffers) return;
    buffers_[slot] = BufferBinding{gpu_va, offset, gpu_va != 0u};
}

void FunctionTableStore::set_visible_function_table(uint32_t slot, uint64_t vft_resource_id) {
    if (slot >= kMaxBoundBuffers) return;
    vft_bindings_[slot] = vft_resource_id;
}

uint32_t FunctionTableStore::function_at(uint32_t index) const noexcept {
    return (index < func_ids_.size()) ? func_ids_[index] : kFnHandleNull;
}

FunctionTableStore::BufferBinding FunctionTableStore::buffer_at(uint32_t slot) const noexcept {
    return (slot < kMaxBoundBuffers) ? buffers_[slot] : BufferBinding{};
}

uint64_t FunctionTableStore::visible_table_at(uint32_t slot) const noexcept {
    return (slot < kMaxBoundBuffers) ? vft_bindings_[slot] : 0u;
}

bool FunctionTableStore::serialize_func_ids(void* dst_cpu, size_t dst_bytes) const noexcept {
    const size_t req = gpu_func_id_table_bytes();
    if (req == 0u) return true;
    if (!dst_cpu || dst_bytes < req) return false;
    std::memcpy(dst_cpu, func_ids_.data(), req);
    return true;
}

size_t FunctionTableStore::gpu_full_table_bytes() const noexcept {
    // 16B header @ 0 + 31*8B buffer VAs @ 16 + 31*8B VFT resource IDs @ 264 + N*4B func_ids @ 512
    static_assert(kGpuTableHeaderBytes == kGpuTableBuffersOffset,
                  "GPU table header size must match kGpuTableBuffersOffset");
    static_assert(kGpuTableBuffersOffset + kMaxBoundBuffers * sizeof(uint64_t) * 2u ==
                      kGpuTableFuncIdsOffset,
                  "GPU table layout must place func_ids at kGpuTableFuncIdsOffset (512)");
    return kGpuTableFuncIdsOffset + func_ids_.size() * sizeof(uint32_t);
}

bool FunctionTableStore::serialize_full_gpu_table(void* dst_cpu, size_t dst_bytes) const noexcept {
    const size_t req = gpu_full_table_bytes();
    if (!dst_cpu || dst_bytes < req) return false;
    auto* base = static_cast<uint8_t*>(dst_cpu);
    const uint32_t hdr[4] = {
        static_cast<uint32_t>(func_ids_.size()),
        static_cast<uint32_t>(kind_),
        kMaxBoundBuffers,
        0u,
    };
    static_assert(sizeof(hdr) == kGpuTableHeaderBytes,
                  "FunctionTableStore GPU header must be exactly 16 bytes");
    std::memcpy(base, hdr, sizeof(hdr));

    auto* buf_dst = base + kGpuTableBuffersOffset;
    for (uint32_t i = 0u; i < kMaxBoundBuffers; ++i) {
        const uint64_t va = buffers_[i].bound ? (buffers_[i].gpu_va + buffers_[i].offset) : 0u;
        std::memcpy(buf_dst + static_cast<size_t>(i) * sizeof(va), &va, sizeof(va));
    }
    auto* vft_dst = base + kGpuTableVftBindingsOffset;
    for (uint32_t i = 0u; i < kMaxBoundBuffers; ++i) {
        const uint64_t rid = vft_bindings_[i];
        std::memcpy(vft_dst + static_cast<size_t>(i) * sizeof(rid), &rid, sizeof(rid));
    }
    if (!func_ids_.empty()) {
        std::memcpy(base + kGpuTableFuncIdsOffset, func_ids_.data(),
                    func_ids_.size() * sizeof(uint32_t));
    }
    return true;
}

// ============================================================================
// 6. Metal 3 Support Engines Implementation
// ============================================================================

size_t BinaryArchiveStore::KeyHash::operator()(const std::array<uint8_t, 32>& k) const noexcept {
    size_t h = 0u;
    std::memcpy(&h, k.data(), sizeof(h));
    size_t h2 = 0u;
    std::memcpy(&h2, k.data() + 8u, sizeof(h2));
    return h ^ (h2 * 0x9e3779b97f4a7c15ull);
}

bool BinaryArchiveStore::add_entry(const std::array<uint8_t, 32>& key,
                                   const std::vector<uint8_t>& blob,
                                   EntryKind kind,
                                   std::string label) {
    std::lock_guard<std::mutex> lock(mu_);
    Record rec{};
    rec.key = key;
    rec.kind = kind;
    rec.label = std::move(label);
    rec.blob = blob;
    entries_[key] = std::move(rec);
    return true;
}

bool BinaryArchiveStore::add_entry(const std::string& key_text,
                                   const std::vector<uint8_t>& blob,
                                   EntryKind kind,
                                   std::string label) {
    return add_entry(sha256_string(key_text), blob, kind,
                     label.empty() ? key_text : std::move(label));
}

bool BinaryArchiveStore::find_entry(const std::array<uint8_t, 32>& key,
                                    std::vector<uint8_t>* out_blob,
                                    EntryKind* out_kind,
                                    std::string* out_label) const {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = entries_.find(key);
    if (it == entries_.end()) return false;
    if (out_blob) *out_blob = it->second.blob;
    if (out_kind) *out_kind = it->second.kind;
    if (out_label) *out_label = it->second.label;
    return true;
}

bool BinaryArchiveStore::find_entry(const std::string& key_text,
                                    std::vector<uint8_t>* out_blob,
                                    EntryKind* out_kind,
                                    std::string* out_label) const {
    return find_entry(sha256_string(key_text), out_blob, out_kind, out_label);
}

bool BinaryArchiveStore::has_entry(const std::array<uint8_t, 32>& key) const {
    std::lock_guard<std::mutex> lock(mu_);
    return entries_.find(key) != entries_.end();
}

size_t BinaryArchiveStore::entry_count() const {
    std::lock_guard<std::mutex> lock(mu_);
    return entries_.size();
}

void BinaryArchiveStore::clear() {
    std::lock_guard<std::mutex> lock(mu_);
    entries_.clear();
}

bool BinaryArchiveStore::serialize_to_bytes(std::vector<uint8_t>* out_bytes) const {
    if (!out_bytes) return false;
    std::lock_guard<std::mutex> lock(mu_);

    // Deterministic entry order sorted by SHA-256 key.
    std::vector<const Record*> ordered;
    ordered.reserve(entries_.size());
    for (const auto& kv : entries_) ordered.push_back(&kv.second);
    std::sort(ordered.begin(), ordered.end(),
              [](const Record* a, const Record* b) { return a->key < b->key; });

    std::vector<uint8_t> payload;
    ByteWriter pw(payload);
    for (const Record* r : ordered) {
        pw.write_bytes(r->key.data(), r->key.size());
        pw.write_u32(static_cast<uint32_t>(r->kind));
        pw.write_string(r->label);
        pw.write_u64(static_cast<uint64_t>(r->blob.size()));
        pw.write_bytes(r->blob.data(), r->blob.size());
    }

    const auto payload_hash = sha256(payload.data(), payload.size());

    out_bytes->clear();
    out_bytes->reserve(16u + 32u + payload.size());
    ByteWriter w(*out_bytes);
    w.write_u32(kMagic);
    w.write_u32(kVersion);
    w.write_u32(static_cast<uint32_t>(ordered.size()));
    w.write_u32(0u); // flags
    w.write_bytes(payload_hash.data(), payload_hash.size());
    w.write_bytes(payload.data(), payload.size());
    return true;
}

bool BinaryArchiveStore::load_from_bytes(const uint8_t* data,
                                         size_t size,
                                         std::string* out_error) {
    if (!data || size < 48u) {
        if (out_error) *out_error = "BinaryArchive too small";
        return false;
    }

    ByteReader r(data, size);
    uint32_t magic = 0u, version = 0u, count = 0u, flags = 0u;
    std::array<uint8_t, 32> expected_hash{};
    if (!r.read_u32(&magic) || !r.read_u32(&version) || !r.read_u32(&count) ||
        !r.read_u32(&flags) || !r.read_bytes(expected_hash.data(), expected_hash.size())) {
        if (out_error) *out_error = "Truncated BinaryArchive header";
        return false;
    }
    (void)flags;
    if (magic != kMagic) {
        if (out_error) *out_error = "Invalid SMBA magic";
        return false;
    }
    if (version != kVersion) {
        if (out_error) *out_error = "Unsupported SMBA version";
        return false;
    }

    const size_t payload_offset = 48u;
    const auto actual_hash = sha256(data + payload_offset, size - payload_offset);
    if (actual_hash != expected_hash) {
        if (out_error) *out_error = "SMBA integrity SHA-256 mismatch";
        return false;
    }

    std::unordered_map<std::array<uint8_t, 32>, Record, KeyHash> parsed;
    parsed.reserve(count);

    for (uint32_t i = 0u; i < count; ++i) {
        Record rec{};
        uint32_t kind_u32 = 0u;
        uint64_t blob_len = 0u;
        if (!r.read_bytes(rec.key.data(), rec.key.size()) || !r.read_u32(&kind_u32) ||
            !r.read_string(&rec.label) || !r.read_u64(&blob_len)) {
            if (out_error) *out_error = "Truncated SMBA entry header";
            return false;
        }
        if (blob_len > r.remaining()) {
            if (out_error) *out_error = "Truncated SMBA entry blob";
            return false;
        }
        rec.kind = static_cast<EntryKind>(kind_u32);
        rec.blob.resize(static_cast<size_t>(blob_len));
        if (!r.read_bytes(rec.blob.data(), rec.blob.size())) {
            if (out_error) *out_error = "Failed reading SMBA blob";
            return false;
        }
        parsed[rec.key] = std::move(rec);
    }

    std::lock_guard<std::mutex> lock(mu_);
    for (auto& kv : parsed) {
        entries_[kv.first] = std::move(kv.second);
    }
    return true;
}

bool BinaryArchiveStore::serialize_to_file(const std::string& path,
                                           std::string* out_error) const {
    std::vector<uint8_t> bytes;
    if (!serialize_to_bytes(&bytes)) {
        if (out_error) *out_error = "Failed to serialize SMBA";
        return false;
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (out_error) *out_error = "Failed to open file for writing: " + path;
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    if (!ofs.good()) {
        if (out_error) *out_error = "Failed writing SMBA bytes to: " + path;
        return false;
    }
    return true;
}

bool BinaryArchiveStore::load_from_file(const std::string& path, std::string* out_error) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (out_error) *out_error = "Failed to open file for reading: " + path;
        return false;
    }
    const std::streamoff sz = ifs.tellg();
    if (sz < 0) {
        if (out_error) *out_error = "Failed determining file size: " + path;
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    if (sz > 0) {
        ifs.read(reinterpret_cast<char*>(bytes.data()), sz);
        if (!ifs) {
            if (out_error) *out_error = "Failed reading file: " + path;
            return false;
        }
    }
    return load_from_bytes(bytes.data(), bytes.size(), out_error);
}

// ---- DynamicLibraryStore ----

void DynamicLibraryStore::set_install_name(std::string install_name) {
    install_name_ = std::move(install_name);
}

void DynamicLibraryStore::add_exported_function(compiler::MetallibEntry entry) {
    if (entry.name.empty()) return;
    const std::string name = entry.name;
    exports_[name] = std::move(entry);
}

const compiler::MetallibEntry* DynamicLibraryStore::find_exported_function(
    const std::string& name) const noexcept {
    const auto it = exports_.find(name);
    return (it != exports_.end()) ? &it->second : nullptr;
}

std::vector<std::string> DynamicLibraryStore::exported_function_names() const {
    std::vector<std::string> names;
    names.reserve(exports_.size());
    for (const auto& kv : exports_) names.push_back(kv.first);
    std::sort(names.begin(), names.end());
    return names;
}

bool DynamicLibraryStore::serialize_to_file(const std::string& path,
                                            std::string* out_error) const {
    std::vector<uint8_t> archive_bytes;
    if (!archive_.serialize_to_bytes(&archive_bytes)) {
        if (out_error) *out_error = "Failed serializing embedded binary archive";
        return false;
    }

    std::vector<std::string> names = exported_function_names();
    std::vector<uint8_t> buf;
    ByteWriter w(buf);
    w.write_u32(kMagic);
    w.write_u32(kVersion);
    w.write_string(install_name_);
    w.write_string(label_);
    w.write_u32(static_cast<uint32_t>(names.size()));
    for (const auto& name : names) {
        const auto& e = exports_.at(name);
        const uint8_t* bc_ptr = entry_bitcode_data(e);
        const size_t bc_sz = entry_bitcode_size(e);
        w.write_string(e.name);
        w.write_u8(static_cast<uint8_t>(e.stage));
        w.write_u8(e.raw_type);
        w.write_bytes(e.hash.data(), e.hash.size());
        w.write_u64(static_cast<uint64_t>(bc_sz));
        if (bc_ptr && bc_sz > 0u) {
            w.write_bytes(bc_ptr, bc_sz);
        }
    }
    w.write_u64(static_cast<uint64_t>(archive_bytes.size()));
    w.write_bytes(archive_bytes.data(), archive_bytes.size());

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (out_error) *out_error = "Failed opening dynamic library file for write: " + path;
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    if (!ofs.good()) {
        if (out_error) *out_error = "Failed writing dynamic library file: " + path;
        return false;
    }
    return true;
}

bool DynamicLibraryStore::load_from_file(const std::string& path, std::string* out_error) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (out_error) *out_error = "Failed opening dynamic library file: " + path;
        return false;
    }
    const std::streamoff sz = ifs.tellg();
    if (sz < 8) {
        if (out_error) *out_error = "Dynamic library file too small";
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    if (!ifs) {
        if (out_error) *out_error = "Failed reading dynamic library file";
        return false;
    }

    ByteReader r(buf.data(), buf.size());
    uint32_t magic = 0u;
    if (!r.read_u32(&magic)) {
        if (out_error) *out_error = "Truncated dynamic library header";
        return false;
    }

    // Support native Apple MTLB dynamic libraries (e.g. CoreImage.metallib, MTLB type=2,
    // raw_type=3) and universal fat 0xCAFEBABE / 0xCAFEBABF containers in addition to SMDL.
    if (magic != kMagic) {
        const bool is_mtlb = (buf[0] == 'M' && buf[1] == 'T' && buf[2] == 'L' && buf[3] == 'B');
        const bool is_fat = (buf[0] == 0xcau && buf[1] == 0xfeu && buf[2] == 0xbau &&
                             (buf[3] == 0xbeu || buf[3] == 0xbfu));
        const bool is_macho = (magic == 0xfeedfacfu);
        if (!is_mtlb && !is_fat && !is_macho) {
            if (out_error) *out_error = "Invalid SMDL or MTLB dynamic library magic";
            return false;
        }
        compiler::MetallibArchive arch{};
        std::string parse_err;
        if (!compiler::MetallibReader::parse_zero_copy(buf.data(), buf.size(), &arch, &parse_err)) {
            if (out_error) {
                *out_error = parse_err.empty() ? "Failed parsing MTLB dynamic library" : parse_err;
            }
            return false;
        }
        std::unordered_map<std::string, compiler::MetallibEntry> loaded;
        loaded.reserve(arch.entries.size());
        for (auto& e : arch.entries) {
            if (e.name.empty()) continue;
            std::string key = e.name;
            loaded[std::move(key)] = std::move(e);
        }
        install_name_ = !arch.install_name.empty() ? std::move(arch.install_name) : path;
        label_.clear();
        exports_ = std::move(loaded);
        backing_blob_ = std::move(arch.backing_blob);
        archive_.clear();
        return true;
    }

    uint32_t version = 0u, fn_count = 0u;
    std::string inst_name, lbl;
    if (!r.read_u32(&version) || !r.read_string(&inst_name) ||
        !r.read_string(&lbl) || !r.read_u32(&fn_count)) {
        if (out_error) *out_error = "Truncated SMDL header";
        return false;
    }
    if (version != kVersion) {
        if (out_error) *out_error = "Invalid SMDL magic or version";
        return false;
    }

    std::unordered_map<std::string, compiler::MetallibEntry> loaded;
    loaded.reserve(fn_count);
    for (uint32_t i = 0u; i < fn_count; ++i) {
        compiler::MetallibEntry e{};
        uint8_t stage_u8 = 0u;
        uint64_t bc_len = 0u;
        if (!r.read_string(&e.name) || !r.read_u8(&stage_u8) || !r.read_u8(&e.raw_type) ||
            !r.read_bytes(e.hash.data(), e.hash.size()) || !r.read_u64(&bc_len) ||
            bc_len > r.remaining()) {
            if (out_error) *out_error = "Truncated SMDL function entry";
            return false;
        }
        e.stage = static_cast<compiler::ShaderStage>(stage_u8);
        e.bitcode.resize(static_cast<size_t>(bc_len));
        if (!r.read_bytes(e.bitcode.data(), e.bitcode.size())) return false;
        const std::string key = e.name;
        loaded[key] = std::move(e);
    }

    uint64_t arch_len = 0u;
    if (!r.read_u64(&arch_len) || arch_len > r.remaining()) {
        if (out_error) *out_error = "Truncated SMDL archive trailer";
        return false;
    }
    std::vector<uint8_t> arch_bytes(static_cast<size_t>(arch_len));
    if (!r.read_bytes(arch_bytes.data(), arch_bytes.size())) return false;

    BinaryArchiveStore loaded_arch;
    if (!loaded_arch.load_from_bytes(arch_bytes.data(), arch_bytes.size(), out_error)) {
        return false;
    }

    install_name_ = std::move(inst_name);
    label_ = std::move(lbl);
    exports_ = std::move(loaded);
    backing_blob_.reset();
    archive_.clear();
    (void)archive_.load_from_bytes(arch_bytes.data(), arch_bytes.size(), nullptr);
    return true;
}

// ---- PipelineLibraryStore ----

bool PipelineLibraryStore::add_pipeline_blob(const std::string& pipeline_name,
                                             const std::vector<uint8_t>& blob,
                                             BinaryArchiveStore::EntryKind kind) {
    if (pipeline_name.empty()) return false;
    std::lock_guard<std::mutex> lock(mu_);
    if (!archive_.add_entry(pipeline_name, blob, kind, pipeline_name)) return false;
    if (std::find(names_.begin(), names_.end(), pipeline_name) == names_.end()) {
        names_.push_back(pipeline_name);
    }
    return true;
}

bool PipelineLibraryStore::find_pipeline_blob(const std::string& pipeline_name,
                                              std::vector<uint8_t>* out_blob,
                                              BinaryArchiveStore::EntryKind* out_kind) const {
    return archive_.find_entry(pipeline_name, out_blob, out_kind, nullptr);
}

std::vector<std::string> PipelineLibraryStore::pipeline_names() const {
    std::lock_guard<std::mutex> lock(mu_);
    return names_;
}

bool PipelineLibraryStore::serialize_to_file(const std::string& path,
                                             std::string* out_error) const {
    return archive_.serialize_to_file(path, out_error);
}

bool PipelineLibraryStore::load_from_file(const std::string& path, std::string* out_error) {
    return archive_.load_from_file(path, out_error);
}

// ---- CounterSampleBufferStore ----

CounterSampleBufferStore::CounterSampleBufferStore(uint32_t sample_count,
                                                   CounterSetKind kind,
                                                   std::string label) {
    init(sample_count, kind, std::move(label));
}

void CounterSampleBufferStore::init(uint32_t sample_count,
                                    CounterSetKind kind,
                                    std::string label) {
    std::lock_guard<std::mutex> lock(mu_);
    kind_ = kind;
    label_ = std::move(label);
    samples_.assign(sample_count, SampleRecord{});
    stage_util_.assign(sample_count, StageUtilizationResult{});
    statistics_.assign(sample_count, StatisticResult{});
    explicit_mask_.assign(sample_count, 0u);
}

uint64_t CounterSampleBufferStore::now_monotonic_ns() noexcept {
    struct timespec ts{};
#if defined(__APPLE__) && defined(CLOCK_UPTIME_RAW)
    if (clock_gettime(CLOCK_UPTIME_RAW, &ts) == 0) {
        return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull +
               static_cast<uint64_t>(ts.tv_nsec);
    }
#endif
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull +
               static_cast<uint64_t>(ts.tv_nsec);
    }
    return 0u;
}

bool CounterSampleBufferStore::sample_now(uint32_t index) {
    return record_sample(index, now_monotonic_ns());
}

bool CounterSampleBufferStore::record_sample(uint32_t index,
                                             uint64_t timestamp_ns,
                                             uint64_t primitives,
                                             uint64_t vertex_invocations,
                                             uint64_t fragment_invocations,
                                             uint64_t compute_invocations) {
    std::lock_guard<std::mutex> lock(mu_);
    if (index >= samples_.size()) return false;
    SampleRecord& s = samples_[index];
    s.timestamp_ns = timestamp_ns;
    const bool has_explicit_counts = (primitives != 0u || vertex_invocations != 0u ||
                                      fragment_invocations != 0u || compute_invocations != 0u);
    if (has_explicit_counts || (explicit_mask_[index] & 0x2u) == 0u) {
        s.primitives = primitives;
        s.vertex_invocations = vertex_invocations;
        s.fragment_invocations = fragment_invocations;
        s.compute_invocations = compute_invocations;
        s.clip_invocations = primitives;
        s.clip_primitives = primitives;
    }
    s.valid = true;

    // Populate sensible non-zero StageUtilization cycles (~1 GHz A750 clock => ~1 cycle/ns,
    // keeping cumulative monotonicity so `sample[end].totalCycles - sample[start].totalCycles`
    // equals the elapsed timestamp delta) unless overridden via `record_stage_utilization()`.
    if ((explicit_mask_[index] & 0x1u) == 0u) {
        const uint64_t total_cycles =
            (timestamp_ns != kCounterErrorValue && timestamp_ns > 0u) ? timestamp_ns : 1u;
        StageUtilizationResult util{};
        util.totalCycles = total_cycles;
        util.vertexCycles = (s.vertex_invocations > 0u)
                                ? std::min(total_cycles, s.vertex_invocations)
                                : std::max<uint64_t>(1u, total_cycles / 4u);
        util.tessellationCycles = 0u;
        util.postTessellationVertexCycles = 0u;
        util.fragmentCycles = (s.fragment_invocations > 0u)
                                  ? std::min(total_cycles, s.fragment_invocations)
                                  : std::max<uint64_t>(1u, total_cycles / 2u);
        util.renderTargetCycles = (s.fragment_invocations > 0u)
                                      ? std::min(total_cycles, std::max<uint64_t>(1u, s.fragment_invocations / 4u))
                                      : std::max<uint64_t>(1u, total_cycles / 8u);
        util.vertexCycles = std::min(util.vertexCycles, total_cycles);
        util.fragmentCycles = std::min(util.fragmentCycles, total_cycles);
        util.renderTargetCycles = std::min(util.renderTargetCycles, total_cycles);
        stage_util_[index] = util;
    }

    // Populate exact 8-field `MTLCounterResultStatistic` payload unless overridden via
    // `record_statistic()` and called with timestamp-only defaults.
    if (has_explicit_counts || (explicit_mask_[index] & 0x2u) == 0u) {
        StatisticResult stat{};
        stat.tessellationInputPatches = 0u;
        stat.vertexInvocations = s.vertex_invocations;
        stat.postTessellationVertexInvocations = 0u;
        stat.clipperInvocations = s.clip_invocations;
        stat.clipperPrimitivesOut = s.clip_primitives;
        stat.fragmentInvocations = s.fragment_invocations;
        stat.fragmentsPassed = s.fragment_invocations;
        stat.computeKernelInvocations = s.compute_invocations;
        statistics_[index] = stat;
    }
    return true;
}

bool CounterSampleBufferStore::record_stage_utilization(uint32_t index,
                                                        const StageUtilizationResult& util) {
    std::lock_guard<std::mutex> lock(mu_);
    if (index >= samples_.size()) return false;
    stage_util_[index] = util;
    explicit_mask_[index] |= 0x1u;
    if (!samples_[index].valid) {
        samples_[index].timestamp_ns = now_monotonic_ns();
        samples_[index].valid = true;
    }
    return true;
}

bool CounterSampleBufferStore::record_statistic(uint32_t index, const StatisticResult& stat) {
    std::lock_guard<std::mutex> lock(mu_);
    if (index >= samples_.size()) return false;
    statistics_[index] = stat;
    explicit_mask_[index] |= 0x2u;
    SampleRecord& s = samples_[index];
    s.primitives = stat.clipperInvocations;
    s.vertex_invocations = stat.vertexInvocations;
    s.fragment_invocations = stat.fragmentInvocations;
    s.compute_invocations = stat.computeKernelInvocations;
    s.clip_invocations = stat.clipperInvocations;
    s.clip_primitives = stat.clipperPrimitivesOut;
    if (!s.valid) {
        s.timestamp_ns = now_monotonic_ns();
        s.valid = true;
    }
    return true;
}

size_t CounterSampleBufferStore::resolved_stride_bytes() const noexcept {
    switch (kind_) {
    case CounterSetKind::Timestamp:        return sizeof(TimestampResult);        // 8B  (MTLCounterResultTimestamp)
    case CounterSetKind::StageUtilization: return sizeof(StageUtilizationResult); // 48B (MTLCounterResultStageUtilization)
    case CounterSetKind::Statistic:        return sizeof(StatisticResult);        // 64B (MTLCounterResultStatistic)
    }
    return sizeof(TimestampResult);
}

size_t CounterSampleBufferStore::resolved_bytes_for_count(uint32_t count) const noexcept {
    return static_cast<size_t>(count) * resolved_stride_bytes();
}

size_t CounterSampleBufferStore::resolve_range(uint32_t start,
                                               uint32_t count,
                                               void* dst,
                                               size_t dst_bytes) const {
    if (!dst || count == 0u) return 0u;
    std::lock_guard<std::mutex> lock(mu_);
    if (start >= samples_.size() || start + count > samples_.size()) return 0u;
    const size_t stride = resolved_stride_bytes();
    const size_t total = static_cast<size_t>(count) * stride;
    if (dst_bytes < total) return 0u;

    auto* out = static_cast<uint8_t*>(dst);
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t idx = start + i;
        const SampleRecord& s = samples_[idx];
        if (kind_ == CounterSetKind::Timestamp) {
            const TimestampResult r{s.valid ? s.timestamp_ns : kCounterErrorValue};
            std::memcpy(out, &r, sizeof(r));
        } else if (kind_ == CounterSetKind::StageUtilization) {
            const StageUtilizationResult r =
                s.valid ? stage_util_[idx] : StageUtilizationResult{};
            std::memcpy(out, &r, sizeof(r));
        } else {
            const StatisticResult r =
                s.valid ? statistics_[idx] : StatisticResult{};
            std::memcpy(out, &r, sizeof(r));
        }
        out += stride;
    }
    return total;
}

uint32_t CounterSampleBufferStore::sample_count() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return static_cast<uint32_t>(samples_.size());
}

CounterSampleBufferStore::SampleRecord CounterSampleBufferStore::get_record(uint32_t index) const {
    std::lock_guard<std::mutex> lock(mu_);
    return (index < samples_.size()) ? samples_[index] : SampleRecord{};
}

// ---- RasterizationRateMapEngine ----

RasterizationRateMapEngine::CompiledAxis RasterizationRateMapEngine::build_axis(
    uint32_t screen_dim,
    const std::vector<float>& rates) {
    CompiledAxis axis{};
    const uint32_t dim = std::max(1u, screen_dim);
    const size_t n = rates.empty() ? 1u : rates.size();

    axis.screen_knots.resize(n + 1u);
    axis.physical_knots.resize(n + 1u);
    axis.screen_knots[0] = 0.0f;
    axis.physical_knots[0] = 0.0f;

    for (size_t i = 0u; i < n; ++i) {
        const float r_raw = rates.empty() ? 1.0f : rates[i];
        const float r = std::isnan(r_raw) ? 1.0f : std::clamp(r_raw, kMinEffectiveRate, 1.0f);
        const float s_next = (static_cast<float>(i + 1u) * static_cast<float>(dim)) /
                             static_cast<float>(n);
        const float s_prev = axis.screen_knots[i];
        axis.screen_knots[i + 1u] = (i + 1u == n) ? static_cast<float>(dim) : s_next;
        axis.physical_knots[i + 1u] = axis.physical_knots[i] + (axis.screen_knots[i + 1u] - s_prev) * r;
    }

    const float total_phys = axis.physical_knots[n];
    axis.physical_dim = std::max(1u, static_cast<uint32_t>(std::ceil(total_phys)));
    return axis;
}

float RasterizationRateMapEngine::forward_map(const CompiledAxis& axis, float s) noexcept {
    const size_t n = axis.screen_knots.size() - 1u;
    if (n == 0u) return s;
    if (s <= axis.screen_knots[0]) return axis.physical_knots[0];
    if (s >= axis.screen_knots[n]) return axis.physical_knots[n];

    const auto it = std::upper_bound(axis.screen_knots.begin(), axis.screen_knots.end(), s);
    size_t idx = (it == axis.screen_knots.begin()) ? 0u : static_cast<size_t>((it - axis.screen_knots.begin()) - 1);
    if (idx >= n) idx = n - 1u;

    const float s0 = axis.screen_knots[idx];
    const float s1 = axis.screen_knots[idx + 1u];
    const float span = s1 - s0;
    const float t = (span > 0.0f) ? ((s - s0) / span) : 0.0f;
    return axis.physical_knots[idx] + t * (axis.physical_knots[idx + 1u] - axis.physical_knots[idx]);
}

float RasterizationRateMapEngine::inverse_map(const CompiledAxis& axis, float p) noexcept {
    const size_t n = axis.physical_knots.size() - 1u;
    if (n == 0u) return p;
    if (p <= axis.physical_knots[0]) return axis.screen_knots[0];
    if (p >= axis.physical_knots[n]) return axis.screen_knots[n];

    const auto it = std::upper_bound(axis.physical_knots.begin(), axis.physical_knots.end(), p);
    size_t idx = (it == axis.physical_knots.begin()) ? 0u : static_cast<size_t>((it - axis.physical_knots.begin()) - 1);
    if (idx >= n) idx = n - 1u;

    const float p0 = axis.physical_knots[idx];
    const float p1 = axis.physical_knots[idx + 1u];
    const float span = p1 - p0;
    const float t = (span > 0.0f) ? ((p - p0) / span) : 0.0f;
    return axis.screen_knots[idx] + t * (axis.screen_knots[idx + 1u] - axis.screen_knots[idx]);
}

bool RasterizationRateMapEngine::init(const MapDesc& desc) {
    if (desc.layers.empty() || desc.layers.size() > kMaxLayers) return false;
    screen_size_ = {
        std::max(1u, desc.screen_size.width),
        std::max(1u, desc.screen_size.height),
        1u,
    };
    label_ = desc.label;
    layers_.clear();
    layers_.reserve(desc.layers.size());
    // Every zone renders at full rate. Metal's rates are the least quality a zone gets; nothing
    // here scales the rasterizer per zone, so a map that gave a smaller physical size would have
    // the application render a screen-sized frame into a smaller target. The shaders' coordinate
    // mapping (air.map_*_coordinates) is the identity to match.
    for (size_t i = 0u; i < desc.layers.size(); ++i) {
        CompiledLayer cl{};
        cl.x = build_axis(screen_size_.width, {});
        cl.y = build_axis(screen_size_.height, {});
        layers_.push_back(std::move(cl));
    }
    return true;
}

Size3D RasterizationRateMapEngine::physical_size_for_layer(uint32_t layer) const noexcept {
    if (layer >= layers_.size()) return screen_size_;
    return {layers_[layer].x.physical_dim, layers_[layer].y.physical_dim, 1u};
}

RasterizationRateMapEngine::Float2 RasterizationRateMapEngine::map_screen_to_physical(
    uint32_t layer,
    float screen_x,
    float screen_y) const noexcept {
    if (layer >= layers_.size()) return {screen_x, screen_y};
    return {forward_map(layers_[layer].x, screen_x),
            forward_map(layers_[layer].y, screen_y)};
}

RasterizationRateMapEngine::Float2 RasterizationRateMapEngine::map_physical_to_screen(
    uint32_t layer,
    float physical_x,
    float physical_y) const noexcept {
    if (layer >= layers_.size()) return {physical_x, physical_y};
    return {inverse_map(layers_[layer].x, physical_x),
            inverse_map(layers_[layer].y, physical_y)};
}

SizeAndAlign RasterizationRateMapEngine::parameter_buffer_size_and_align() const noexcept {
    // GPU-readable VRR parameter table:
    //   Header (16B): [screen_w, screen_h, layer_count, flags]
    //   Per layer:
    //     LayerHeader (16B): [phys_w, phys_h, x_knots_count, y_knots_count]
    //     float screen_x[x_knots], float phys_x[x_knots]
    //     float screen_y[y_knots], float phys_y[y_knots]
    uint64_t bytes = 16u;
    for (const auto& l : layers_) {
        bytes += 16u;
        bytes += static_cast<uint64_t>(l.x.screen_knots.size()) * 2u * sizeof(float);
        bytes += static_cast<uint64_t>(l.y.screen_knots.size()) * 2u * sizeof(float);
        bytes = align_up_u64(bytes, 16u);
    }
    return {align_up_u64(bytes, 16u), 16u};
}

bool RasterizationRateMapEngine::copy_parameter_data_to_buffer(void* dst_cpu,
                                                               size_t dst_bytes) const noexcept {
    const SizeAndAlign sa = parameter_buffer_size_and_align();
    if (!dst_cpu || dst_bytes < sa.size) return false;
    auto* base = static_cast<uint8_t*>(dst_cpu);
    std::memset(base, 0, static_cast<size_t>(sa.size));

    uint64_t pos = 0u;
    const uint32_t hdr[4] = {
        screen_size_.width,
        screen_size_.height,
        static_cast<uint32_t>(layers_.size()),
        0x56525231u, // "VRR1"
    };
    std::memcpy(base + pos, hdr, sizeof(hdr));
    pos += 16u;

    for (const auto& l : layers_) {
        const uint32_t lhdr[4] = {
            l.x.physical_dim,
            l.y.physical_dim,
            static_cast<uint32_t>(l.x.screen_knots.size()),
            static_cast<uint32_t>(l.y.screen_knots.size()),
        };
        std::memcpy(base + pos, lhdr, sizeof(lhdr));
        pos += 16u;

        const size_t xbytes = l.x.screen_knots.size() * sizeof(float);
        std::memcpy(base + pos, l.x.screen_knots.data(), xbytes);
        pos += xbytes;
        std::memcpy(base + pos, l.x.physical_knots.data(), xbytes);
        pos += xbytes;

        const size_t ybytes = l.y.screen_knots.size() * sizeof(float);
        std::memcpy(base + pos, l.y.screen_knots.data(), ybytes);
        pos += ybytes;
        std::memcpy(base + pos, l.y.physical_knots.data(), ybytes);
        pos += ybytes;

        pos = align_up_u64(pos, 16u);
    }
    return true;
}

// ---- ResidencySetEngine ----

ResidencySetEngine::ResidencySetEngine(std::string label) : label_(std::move(label)) {}

void ResidencySetEngine::add_allocation(uint64_t alloc_id, uint64_t byte_size) {
    if (alloc_id == 0u) return;
    std::lock_guard<std::mutex> lock(mu_);
    pending_remove_.erase(
        std::remove(pending_remove_.begin(), pending_remove_.end(), alloc_id),
        pending_remove_.end());
    pending_add_[alloc_id] = byte_size;
}

void ResidencySetEngine::remove_allocation(uint64_t alloc_id) {
    if (alloc_id == 0u) return;
    std::lock_guard<std::mutex> lock(mu_);
    pending_add_.erase(alloc_id);
    if (std::find(pending_remove_.begin(), pending_remove_.end(), alloc_id) ==
        pending_remove_.end()) {
        pending_remove_.push_back(alloc_id);
    }
}

void ResidencySetEngine::remove_all_allocations() {
    std::lock_guard<std::mutex> lock(mu_);
    pending_add_.clear();
    pending_remove_.clear();
    pending_clear_all_ = true;
}

void ResidencySetEngine::commit() {
    std::lock_guard<std::mutex> lock(mu_);
    if (pending_clear_all_) {
        committed_.clear();
        committed_bytes_ = 0u;
        pending_clear_all_ = false;
    }
    for (uint64_t id : pending_remove_) {
        const auto it = committed_.find(id);
        if (it != committed_.end()) {
            committed_bytes_ = (committed_bytes_ >= it->second) ? (committed_bytes_ - it->second) : 0u;
            committed_.erase(it);
        }
    }
    pending_remove_.clear();

    for (const auto& kv : pending_add_) {
        const auto it = committed_.find(kv.first);
        if (it != committed_.end()) {
            committed_bytes_ = (committed_bytes_ >= it->second) ? (committed_bytes_ - it->second) : 0u;
            it->second = kv.second;
            committed_bytes_ += kv.second;
        } else {
            committed_[kv.first] = kv.second;
            committed_bytes_ += kv.second;
        }
    }
    pending_add_.clear();
}

void ResidencySetEngine::request_residency() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    ++residency_refcount_;
}

void ResidencySetEngine::end_residency() noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    if (residency_refcount_ > 0u) --residency_refcount_;
}

uint64_t ResidencySetEngine::allocated_size() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return committed_bytes_;
}

size_t ResidencySetEngine::committed_count() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return committed_.size();
}

bool ResidencySetEngine::contains_committed(uint64_t alloc_id) const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return committed_.find(alloc_id) != committed_.end();
}

std::vector<uint64_t> ResidencySetEngine::committed_allocations() const {
    std::lock_guard<std::mutex> lock(mu_);
    std::vector<uint64_t> out;
    out.reserve(committed_.size());
    for (const auto& kv : committed_) out.push_back(kv.first);
    std::sort(out.begin(), out.end());
    return out;
}

bool ResidencySetEngine::is_resident() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return residency_refcount_ > 0u;
}

// ---- SparseTextureTable ----

namespace {

bool compressed_block_info(uint32_t mtl_fmt,
                           uint32_t* out_bw,
                           uint32_t* out_bh,
                           uint32_t* out_block_bytes) noexcept {
    switch (mtl_fmt) {
    // 8B / 4x4 block formats (EAC R11, ETC2 RGB8 / RGB8A1)
    case 170u: case 172u: case 180u: case 181u: case 182u: case 183u:
        *out_bw = 4u; *out_bh = 4u; *out_block_bytes = 8u; return true;
    // 16B / 4x4 block formats (EAC RG11, EAC RGBA8, ASTC 4x4)
    case 174u: case 176u: case 178u: case 179u: case 186u: case 204u:
        *out_bw = 4u; *out_bh = 4u; *out_block_bytes = 16u; return true;
    case 187u: case 205u: *out_bw = 5u;  *out_bh = 4u;  *out_block_bytes = 16u; return true;
    case 188u: case 206u: *out_bw = 5u;  *out_bh = 5u;  *out_block_bytes = 16u; return true;
    case 189u: case 207u: *out_bw = 6u;  *out_bh = 5u;  *out_block_bytes = 16u; return true;
    case 190u: case 208u: *out_bw = 6u;  *out_bh = 6u;  *out_block_bytes = 16u; return true;
    case 192u: case 209u: *out_bw = 8u;  *out_bh = 5u;  *out_block_bytes = 16u; return true;
    case 193u: case 210u: *out_bw = 8u;  *out_bh = 6u;  *out_block_bytes = 16u; return true;
    case 194u: case 211u: *out_bw = 8u;  *out_bh = 8u;  *out_block_bytes = 16u; return true;
    case 195u: case 212u: *out_bw = 10u; *out_bh = 5u;  *out_block_bytes = 16u; return true;
    case 196u: case 213u: *out_bw = 10u; *out_bh = 6u;  *out_block_bytes = 16u; return true;
    case 197u: case 214u: *out_bw = 10u; *out_bh = 8u;  *out_block_bytes = 16u; return true;
    case 198u: case 215u: *out_bw = 10u; *out_bh = 10u; *out_block_bytes = 16u; return true;
    case 199u: case 216u: *out_bw = 12u; *out_bh = 10u; *out_block_bytes = 16u; return true;
    case 200u: case 217u: *out_bw = 12u; *out_bh = 12u; *out_block_bytes = 16u; return true;
    // BC formats (optional Metal 3 macOS/Apple8 compatibility)
    case 130u: case 131u: case 140u: case 141u:
        *out_bw = 4u; *out_bh = 4u; *out_block_bytes = 8u; return true;
    case 132u: case 133u: case 134u: case 135u:
    case 142u: case 143u: case 150u: case 151u: case 152u: case 153u:
        *out_bw = 4u; *out_bh = 4u; *out_block_bytes = 16u; return true;
    default:
        return false;
    }
}

uint32_t uncompressed_bpp_for_mtl_format(uint32_t mtl_fmt) noexcept {
    // Handle sRGB & extra Apple MTLPixelFormat enum IDs not listed in gmem::PixelFormat first.
    switch (mtl_fmt) {
    case 11u:  return 1u;  // R8Unorm_sRGB
    case 31u:  return 2u;  // RG8Unorm_sRGB
    case 71u:  return 4u;  // RGBA8Unorm_sRGB
    case 81u:  return 4u;  // BGRA8Unorm_sRGB
    case 91u:  return 4u;  // RGB9E5Float
    case 124u: return 16u; // RGBA32Sint
    case 255u: return 4u;  // Depth24Unorm_Stencil8
    case 261u: return 8u;  // X32_Stencil8
    default: break;
    }
    const uint32_t cpp = gmem::pixel_format_cpp(static_cast<gmem::PixelFormat>(mtl_fmt));
    return (cpp > 0u) ? cpp : 4u;
}

} // namespace

Size3D SparseTextureTable::tile_size_for_mtl_format(uint32_t mtl_pixel_format,
                                                    uint32_t sample_count,
                                                    bool is_3d) noexcept {
    uint32_t bw = 1u, bh = 1u, block_bytes = 0u;
    if (compressed_block_info(mtl_pixel_format, &bw, &bh, &block_bytes)) {
        // 64 KiB = 4096 x 16B blocks (64x64 blocks) or 8192 x 8B blocks (128x64 blocks).
        const uint32_t blocks_w = (block_bytes <= 8u) ? 128u : 64u;
        const uint32_t blocks_h = 64u;
        return {blocks_w * bw, blocks_h * bh, 1u};
    }

    const uint32_t cpp = uncompressed_bpp_for_mtl_format(mtl_pixel_format);
    if (is_3d) {
        switch (cpp) {
        case 1u:  return {64u, 32u, 32u};
        case 2u:  return {32u, 32u, 32u};
        case 4u:  return {32u, 32u, 16u};
        case 8u:  return {32u, 16u, 16u};
        case 16u: return {16u, 16u, 16u};
        default:  return {32u, 32u, 16u};
        }
    }

    // 2D 64 KiB sparse tile dimensions scaled by effective bytes per pixel = cpp * samples.
    const uint32_t samples = std::max(1u, sample_count);
    const uint32_t eff_bpp = cpp * samples;
    switch (eff_bpp) {
    case 1u:   return {256u, 256u, 1u};
    case 2u:   return {256u, 128u, 1u};
    case 4u:   return {128u, 128u, 1u};
    case 8u:   return {128u, 64u, 1u};
    case 16u:  return {64u, 64u, 1u};
    case 32u:  return {64u, 32u, 1u};
    case 64u:  return {32u, 32u, 1u};
    case 128u: return {32u, 16u, 1u};
    default: {
        // General power-of-two factorization of `65536 / eff_bpp` with w >= h.
        const uint32_t texels = std::max(1u, kSparseTileBytes / std::max(1u, eff_bpp));
        uint32_t w = 1u, h = 1u;
        uint32_t rem = texels;
        bool grow_w = true;
        while (rem >= 2u) {
            if (grow_w) w <<= 1u;
            else h <<= 1u;
            rem >>= 1u;
            grow_w = !grow_w;
        }
        return {w, h, 1u};
    }
    }
}

Size3D SparseTextureTable::tile_size_for_format(gmem::PixelFormat fmt,
                                                uint32_t sample_count,
                                                bool is_3d) noexcept {
    return tile_size_for_mtl_format(static_cast<uint32_t>(fmt), sample_count, is_3d);
}

Region3D SparseTextureTable::pixel_region_to_tile_region(const Region3D& pixel_region,
                                                         const Size3D& tile_size) noexcept {
    const uint32_t tw = std::max(1u, tile_size.width);
    const uint32_t th = std::max(1u, tile_size.height);
    const uint32_t td = std::max(1u, tile_size.depth);

    const uint32_t tx0 = pixel_region.origin.x / tw;
    const uint32_t ty0 = pixel_region.origin.y / th;
    const uint32_t tz0 = pixel_region.origin.z / td;

    const uint32_t tx1 = (pixel_region.size.width > 0u)
                             ? div_ceil_u32(pixel_region.origin.x + pixel_region.size.width, tw)
                             : tx0;
    const uint32_t ty1 = (pixel_region.size.height > 0u)
                             ? div_ceil_u32(pixel_region.origin.y + pixel_region.size.height, th)
                             : ty0;
    const uint32_t tz1 = (pixel_region.size.depth > 0u)
                             ? div_ceil_u32(pixel_region.origin.z + pixel_region.size.depth, td)
                             : tz0;

    return Region3D{
        Origin3D{tx0, ty0, tz0},
        Size3D{tx1 - tx0, ty1 - ty0, tz1 - tz0},
    };
}

Region3D SparseTextureTable::tile_region_to_pixel_region(const Region3D& tile_region,
                                                         const Size3D& tile_size,
                                                         const Size3D& mip_size) noexcept {
    const uint32_t px0 = std::min(tile_region.origin.x * tile_size.width, mip_size.width);
    const uint32_t py0 = std::min(tile_region.origin.y * tile_size.height, mip_size.height);
    const uint32_t pz0 = std::min(tile_region.origin.z * tile_size.depth, mip_size.depth);

    const uint32_t px1 = std::min(
        (tile_region.origin.x + tile_region.size.width) * tile_size.width, mip_size.width);
    const uint32_t py1 = std::min(
        (tile_region.origin.y + tile_region.size.height) * tile_size.height, mip_size.height);
    const uint32_t pz1 = std::min(
        (tile_region.origin.z + tile_region.size.depth) * tile_size.depth, mip_size.depth);

    return Region3D{
        Origin3D{px0, py0, pz0},
        Size3D{px1 - px0, py1 - py0, pz1 - pz0},
    };
}

size_t SparseTextureTable::TileKeyHash::operator()(const TileKey& k) const noexcept {
    uint64_t h = static_cast<uint64_t>(k.mip) * 0x9e3779b97f4a7c15ull;
    h ^= static_cast<uint64_t>(k.slice) + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
    h ^= static_cast<uint64_t>(k.x) + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
    h ^= static_cast<uint64_t>(k.y) + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
    h ^= static_cast<uint64_t>(k.z) + 0x9e3779b97f4a7c15ull + (h << 6u) + (h >> 2u);
    return static_cast<size_t>(h);
}

void SparseTextureTable::init(uint32_t width,
                              uint32_t height,
                              uint32_t depth,
                              uint32_t mip_levels,
                              uint32_t array_layers,
                              gmem::PixelFormat format,
                              uint32_t sample_count,
                              bool is_3d) {
    std::lock_guard<std::mutex> lock(mu_);
    base_size_ = {std::max(1u, width), std::max(1u, height), std::max(1u, depth)};
    mip_levels_ = std::max(1u, mip_levels);
    array_layers_ = std::max(1u, array_layers);
    sample_count_ = std::max(1u, sample_count);
    is_3d_ = is_3d;
    tile_size_ = tile_size_for_format(format, sample_count_, is_3d_);
    mapped_tiles_.clear();

    first_mip_in_tail_ = mip_levels_;
    tail_size_bytes_ = 0u;
    total_tiles_ = 0u;

    for (uint32_t m = 0u; m < mip_levels_; ++m) {
        const uint32_t mw = std::max(1u, base_size_.width >> m);
        const uint32_t mh = std::max(1u, base_size_.height >> m);
        const uint32_t md = is_3d_ ? std::max(1u, base_size_.depth >> m) : 1u;
        if (mw < tile_size_.width || mh < tile_size_.height ||
            (is_3d_ && md < tile_size_.depth)) {
            first_mip_in_tail_ = m;
            tail_size_bytes_ = kSparseTileBytes;
            total_tiles_ += array_layers_; // 1 tail tile per slice
            break;
        }
        const uint64_t tiles_m = static_cast<uint64_t>(div_ceil_u32(mw, tile_size_.width)) *
                                 static_cast<uint64_t>(div_ceil_u32(mh, tile_size_.height)) *
                                 static_cast<uint64_t>(div_ceil_u32(md, tile_size_.depth));
        total_tiles_ += tiles_m * array_layers_;
    }
}

Size3D SparseTextureTable::tile_grid_for_mip(uint32_t mip_level) const noexcept {
    if (mip_level >= mip_levels_) return {0u, 0u, 0u};
    const uint32_t mw = std::max(1u, base_size_.width >> mip_level);
    const uint32_t mh = std::max(1u, base_size_.height >> mip_level);
    const uint32_t md = is_3d_ ? std::max(1u, base_size_.depth >> mip_level) : 1u;
    return {
        div_ceil_u32(mw, tile_size_.width),
        div_ceil_u32(mh, tile_size_.height),
        div_ceil_u32(md, tile_size_.depth),
    };
}

bool SparseTextureTable::map_tile_region(uint32_t mip_level,
                                         uint32_t slice,
                                         const Region3D& tile_region,
                                         uint64_t heap_id,
                                         uint64_t heap_base_offset,
                                         uint64_t heap_base_gpu_va) {
    std::lock_guard<std::mutex> lock(mu_);
    if (mip_level >= mip_levels_ || slice >= array_layers_) return false;
    const Size3D grid = tile_grid_for_mip(mip_level);
    if (tile_region.origin.x + tile_region.size.width > grid.width ||
        tile_region.origin.y + tile_region.size.height > grid.height ||
        tile_region.origin.z + tile_region.size.depth > grid.depth) {
        return false;
    }

    uint64_t tile_idx = 0u;
    for (uint32_t z = 0u; z < tile_region.size.depth; ++z) {
        for (uint32_t y = 0u; y < tile_region.size.height; ++y) {
            for (uint32_t x = 0u; x < tile_region.size.width; ++x) {
                const TileKey key{mip_level, slice,
                                  tile_region.origin.x + x,
                                  tile_region.origin.y + y,
                                  tile_region.origin.z + z};
                const uint64_t off_delta = tile_idx * kSparseTileBytes;
                mapped_tiles_[key] = TileMapping{
                    heap_id,
                    heap_base_offset + off_delta,
                    (heap_base_gpu_va != 0u) ? (heap_base_gpu_va + off_delta) : 0u,
                    true,
                };
                ++tile_idx;
            }
        }
    }
    return true;
}

bool SparseTextureTable::unmap_tile_region(uint32_t mip_level,
                                           uint32_t slice,
                                           const Region3D& tile_region) {
    std::lock_guard<std::mutex> lock(mu_);
    if (mip_level >= mip_levels_ || slice >= array_layers_) return false;
    for (uint32_t z = 0u; z < tile_region.size.depth; ++z) {
        for (uint32_t y = 0u; y < tile_region.size.height; ++y) {
            for (uint32_t x = 0u; x < tile_region.size.width; ++x) {
                const TileKey key{mip_level, slice,
                                  tile_region.origin.x + x,
                                  tile_region.origin.y + y,
                                  tile_region.origin.z + z};
                mapped_tiles_.erase(key);
            }
        }
    }
    return true;
}

SparseTextureTable::TileMapping SparseTextureTable::lookup_tile(uint32_t mip_level,
                                                                uint32_t slice,
                                                                uint32_t tile_x,
                                                                uint32_t tile_y,
                                                                uint32_t tile_z) const {
    std::lock_guard<std::mutex> lock(mu_);
    const TileKey key{mip_level, slice, tile_x, tile_y, tile_z};
    const auto it = mapped_tiles_.find(key);
    return (it != mapped_tiles_.end()) ? it->second : TileMapping{};
}

uint64_t SparseTextureTable::mapped_tile_count() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return mapped_tiles_.size();
}

} // namespace snapmetal::apple8
