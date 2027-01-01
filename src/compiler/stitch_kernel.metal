// Entry for a stitched kernel graph (MTLFunctionStitchingGraph whose inputs are bound resources and
// built-ins): every resource a graph can name, passed in a fixed order to the graph, which the
// runtime links in as `__snap_stitch_graph`.
#include <metal_stdlib>
using namespace metal;

[[visible]] void __snap_stitch_graph(
    constant uchar* b0, constant uchar* b1, constant uchar* b2, constant uchar* b3,
    constant uchar* b4, constant uchar* b5, constant uchar* b6, constant uchar* b7,
    texture2d<float, access::write> t0, texture2d<float> t1, texture2d<float> t2, texture2d<float> t3,
    texture2d<float> t4, texture2d<float> t5, texture2d<float> t6, texture2d<float> t7,
    texture2d<float> t8, texture2d<float> t9, texture2d<float> t10, texture2d<float> t11,
    texture2d<float> t12, texture2d<float> t13, texture2d<float> t14, texture2d<float> t15,
    sampler s0, sampler s1, sampler s2, sampler s3,
    sampler s4, sampler s5, sampler s6, sampler s7,
    sampler s8, sampler s9, sampler s10, sampler s11,
    sampler s12, sampler s13, sampler s14, sampler s15,
    threadgroup uchar* g0, threadgroup uchar* g1,
    uint3 tpig, uint3 tpitg);

[[kernel]] void __snap_stitch_kernel(
    constant uchar* b0 [[buffer(0)]], constant uchar* b1 [[buffer(1)]],
    constant uchar* b2 [[buffer(2)]], constant uchar* b3 [[buffer(3)]],
    constant uchar* b4 [[buffer(4)]], constant uchar* b5 [[buffer(5)]],
    constant uchar* b6 [[buffer(6)]], constant uchar* b7 [[buffer(7)]],
    texture2d<float, access::write> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]],
    texture2d<float> t2 [[texture(2)]], texture2d<float> t3 [[texture(3)]],
    texture2d<float> t4 [[texture(4)]], texture2d<float> t5 [[texture(5)]],
    texture2d<float> t6 [[texture(6)]], texture2d<float> t7 [[texture(7)]],
    texture2d<float> t8 [[texture(8)]], texture2d<float> t9 [[texture(9)]],
    texture2d<float> t10 [[texture(10)]], texture2d<float> t11 [[texture(11)]],
    texture2d<float> t12 [[texture(12)]], texture2d<float> t13 [[texture(13)]],
    texture2d<float> t14 [[texture(14)]], texture2d<float> t15 [[texture(15)]],
    sampler s0 [[sampler(0)]], sampler s1 [[sampler(1)]],
    sampler s2 [[sampler(2)]], sampler s3 [[sampler(3)]],
    sampler s4 [[sampler(4)]], sampler s5 [[sampler(5)]],
    sampler s6 [[sampler(6)]], sampler s7 [[sampler(7)]],
    sampler s8 [[sampler(8)]], sampler s9 [[sampler(9)]],
    sampler s10 [[sampler(10)]], sampler s11 [[sampler(11)]],
    sampler s12 [[sampler(12)]], sampler s13 [[sampler(13)]],
    sampler s14 [[sampler(14)]], sampler s15 [[sampler(15)]],
    threadgroup uchar* g0 [[threadgroup(0)]], threadgroup uchar* g1 [[threadgroup(1)]],
    uint3 tpig [[thread_position_in_grid]], uint3 tpitg [[thread_position_in_threadgroup]]) {
    __snap_stitch_graph(b0, b1, b2, b3, b4, b5, b6, b7,
                        t0, t1, t2, t3, t4, t5, t6, t7,
                        t8, t9, t10, t11, t12, t13, t14, t15,
                        s0, s1, s2, s3, s4, s5, s6, s7,
                        s8, s9, s10, s11, s12, s13, s14, s15,
                        g0, g1, tpig, tpitg);
}
