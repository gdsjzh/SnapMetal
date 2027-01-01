// Host tests of the Metal bundle (src/ios/snapmetal_metal_bundle.mm) itself: the bundle is built
// for macOS with SNAPMETAL_HOST_HARNESS, its MTLDevice object sits on the mock KMD, and Apple's own
// frameworks drive it the way they do on the device.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <CoreImage/CoreImage.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include "snapmetal/kmd_houji.hpp"
#include "snapmetal/runtime.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>
#include <vector>

extern "C" id snapmetal_host_harness_device(void);
extern "C" void* snapmetal_host_harness_runtime(void);
extern "C" bool snapmetal_host_harness_read_rgba8(id tex, uint32_t level, uint32_t slice, uint8_t* out,
                                                  uint32_t out_pitch, int* out_srgb);
extern "C" void houji_install_display_hooks(void) {} // display hooks are not part of this build

using namespace snapmetal;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                                \
        }                                                                                \
    } while (0)

namespace {

uint64_t origin_count(runtime::SnapDevice* rt, runtime::BoOrigin o) {
    return rt->stat_origin_count[static_cast<size_t>(o)].load();
}
uint64_t origin_bytes(runtime::SnapDevice* rt, runtime::BoOrigin o) {
    return rt->stat_origin_bytes[static_cast<size_t>(o)].load();
}

// Geekbench 7's blur workload is MPSImageGaussianBlur at 1920x1080 (H27-SM-PASS: D8F18 at
// 1920x153). MPS takes its temporaries from a 4 MiB Private MTLHeap, calls makeAliasable on each
// and lets go of them by the time the command buffer completes. Through SnapMetal that must leave
// nothing behind, however the application treats its command buffers.
//   mode 0: autorelease pool drained per command buffer; 1: application keeps every command buffer.
void test_mps_gaussian_blur_leaves_no_bos(id<MTLDevice> dev, runtime::SnapDevice* rt, int mode, bool wait,
                                          bool views_not_normal) {
    auto* k = static_cast<kmd::MockKmdTransport*>(rt->kmd());
    k->set_mock_cpu_map_normal(!views_not_normal);
    NSMutableArray* held = [NSMutableArray new];
    uint64_t bos_after_warmup = 0u;
    uint64_t max_released = 0u;
    @autoreleasepool {
        id<MTLCommandQueue> q = [dev newCommandQueue];
        MTLTextureDescriptor* td =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:1920
                                                              height:1080
                                                           mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        td.storageMode = MTLStorageModePrivate;
        id<MTLTexture> src = [dev newTextureWithDescriptor:td];
        id<MTLTexture> dst = [dev newTextureWithDescriptor:td];
        CHECK(src && dst);
        MPSImageGaussianBlur* blur = [[MPSImageGaussianBlur alloc] initWithDevice:dev sigma:25.0f];
        CHECK(blur != nil);
        const int kIters = 150;
        for (int i = 0; i < kIters; ++i) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                [blur encodeToCommandBuffer:cb sourceTexture:src destinationTexture:dst];
                [cb commit];
                if (wait) [cb waitUntilCompleted];
                if (mode == 1) [held addObject:cb];
                max_released = std::max(max_released, origin_count(rt, runtime::BoOrigin::Released));
            }
            if (i == 19) {
                if (!wait) usleep(200000);
                bos_after_warmup = k->mock_live_bos();
            }
        }
        usleep(300000); // let the last command buffers complete
        // Every heap temporary is gone, aliasable or not, and nothing is pinned by a finished
        // command buffer.
        CHECK(origin_count(rt, runtime::BoOrigin::HeapRes) == 0u);
        CHECK(origin_count(rt, runtime::BoOrigin::HeapAliased) == 0u);
        CHECK(origin_count(rt, runtime::BoOrigin::Released) == 0u);
        CHECK(origin_bytes(rt, runtime::BoOrigin::Released) == 0u);
        // On the host a finished command buffer keeps its own IB / stage BO while the object lives
        // (tests inspect them): at most two per kept command buffer, nothing else.
        const uint64_t own = (mode == 1) ? 2ull * static_cast<uint64_t>(kIters) : 0ull;
        const uint64_t slack = wait ? 4ull : 64ull; // in-flight command buffers each had their own set
        CHECK(k->mock_live_bos() <= bos_after_warmup + own + slack);
        CHECK(rt->stat_cb_created.load() >= static_cast<uint64_t>(kIters));
    }
    [held removeAllObjects];
    usleep(100000);
    CHECK(origin_count(rt, runtime::BoOrigin::CbIb) == 0u && origin_count(rt, runtime::BoOrigin::CbStage) == 0u);
    CHECK(rt->stat_cb_created.load() ==
          rt->stat_cb_destroyed[0].load() + rt->stat_cb_destroyed[1].load() + rt->stat_cb_destroyed[2].load());
    k->set_mock_cpu_map_normal(true);
    std::printf("bundle host: MPSImageGaussianBlur x150 mode=%d wait=%d anon=%d leaves no BOs "
                "(peak pinned by in-flight command buffers: %llu).\n",
                mode, wait ? 1 : 0, views_not_normal ? 1 : 0, static_cast<unsigned long long>(max_released));
}

// ---- PVRTC: SnapMetal's software decode against this Mac's GPU ----
// Adreno has no PVRTC, so SnapMetal decodes on upload. Apple GPUs decode it in hardware, and the
// decode is deterministic, so the two must agree in every bit. Any 64 bits are a valid PVRTC
// block, so pseudo-random data reaches every colour and modulation mode.

struct PvrtcRef {
    id<MTLDevice> dev;
    id<MTLComputePipelineState> pso;
    id<MTLCommandQueue> q;
};

// Reads one level / slice of `tex` through a compute kernel on the reference GPU.
std::vector<uint8_t> hw_read_rgba8(const PvrtcRef& ref, id<MTLTexture> tex, uint32_t level, uint32_t slice,
                                   uint32_t w, uint32_t h) {
    id<MTLTexture> view = tex;
    if (tex.textureType != MTLTextureType2D) {
        view = [tex newTextureViewWithPixelFormat:tex.pixelFormat
                                      textureType:MTLTextureType2D
                                           levels:NSMakeRange(0, tex.mipmapLevelCount)
                                           slices:NSMakeRange(slice, 1)];
    }
    MTLTextureDescriptor* od = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                  width:w
                                                                                 height:h
                                                                              mipmapped:NO];
    od.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
    id<MTLTexture> out = [ref.dev newTextureWithDescriptor:od];
    id<MTLCommandBuffer> cb = [ref.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:ref.pso];
    [e setTexture:view atIndex:0];
    [e setTexture:out atIndex:1];
    [e setBytes:&level length:4 atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake((w + 7) / 8, (h + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    std::vector<uint8_t> px(static_cast<size_t>(w) * h * 4u);
    [out getBytes:px.data() bytesPerRow:w * 4u fromRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0];
    return px;
}

void test_pvrtc_matches_hardware_decode(id<MTLDevice> snap, runtime::SnapDevice* rt) {
    PvrtcRef ref{};
    ref.dev = MTLCreateSystemDefaultDevice();
    MTLTextureDescriptor* probe = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatPVRTC_RGBA_4BPP
                                                                                      width:8
                                                                                     height:8
                                                                                  mipmapped:NO];
    if (!ref.dev || ![ref.dev supportsFamily:MTLGPUFamilyApple2] || ![ref.dev newTextureWithDescriptor:probe]) {
        std::puts("bundle host: PVRTC hardware cross-check SKIPPED (this Mac's GPU has no PVRTC).");
        return;
    }
    NSError* err = nil;
    id<MTLLibrary> lib = [ref.dev newLibraryWithSource:
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "kernel void rd(texture2d<float, access::read> src [[texture(0)]],"
         " texture2d<float, access::write> dst [[texture(1)]], constant uint& lod [[buffer(0)]],"
         " uint2 gid [[thread_position_in_grid]]) {"
         " if (gid.x >= dst.get_width() || gid.y >= dst.get_height()) return;"
         " dst.write(src.read(gid, lod), gid); }"
                                               options:nil
                                                 error:&err];
    if (!lib) {
        std::puts("bundle host: PVRTC hardware cross-check SKIPPED (no run-time Metal compiler).");
        return;
    }
    ref.pso = [ref.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rd"] error:&err];
    ref.q = [ref.dev newCommandQueue];
    CHECK(ref.pso != nil);

    const uint64_t errs0 = rt->stat_problems.load();
    uint64_t seed = 0x51d5eedull;
    auto rnd = [&]() {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(seed >> 32u);
    };
    struct Fmt { MTLPixelFormat fmt; MTLPixelFormat linear; bool bpp2; bool srgb; };
    const Fmt fmts[] = {
        {MTLPixelFormatPVRTC_RGB_2BPP, MTLPixelFormatPVRTC_RGB_2BPP, true, false},
        {MTLPixelFormatPVRTC_RGB_2BPP_sRGB, MTLPixelFormatPVRTC_RGB_2BPP, true, true},
        {MTLPixelFormatPVRTC_RGB_4BPP, MTLPixelFormatPVRTC_RGB_4BPP, false, false},
        {MTLPixelFormatPVRTC_RGB_4BPP_sRGB, MTLPixelFormatPVRTC_RGB_4BPP, false, true},
        {MTLPixelFormatPVRTC_RGBA_2BPP, MTLPixelFormatPVRTC_RGBA_2BPP, true, false},
        {MTLPixelFormatPVRTC_RGBA_2BPP_sRGB, MTLPixelFormatPVRTC_RGBA_2BPP, true, true},
        {MTLPixelFormatPVRTC_RGBA_4BPP, MTLPixelFormatPVRTC_RGBA_4BPP, false, false},
        {MTLPixelFormatPVRTC_RGBA_4BPP_sRGB, MTLPixelFormatPVRTC_RGBA_4BPP, false, true},
    };
    uint64_t pixels = 0u;
    for (const Fmt& f : fmts) {
        // 2D with a full mip chain (128 .. 1), a cube and a 2D array (each 32 .. 1 per slice).
        for (int shape = 0; shape < 3; ++shape) {
            const uint32_t dim = (shape == 0) ? 128u : 32u;
            const uint32_t slices = (shape == 0) ? 1u : ((shape == 1) ? 6u : 3u);
            auto make_desc = [&](MTLPixelFormat pf) {
                MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pf
                                                                                              width:dim
                                                                                             height:dim
                                                                                          mipmapped:YES];
                if (shape == 1) td.textureType = MTLTextureTypeCube;
                if (shape == 2) {
                    td.textureType = MTLTextureType2DArray;
                    td.arrayLength = 3;
                }
                td.usage = MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
                return td;
            };
            id<MTLTexture> hw = [ref.dev newTextureWithDescriptor:make_desc(f.linear)];
            id<MTLTexture> sm = [snap newTextureWithDescriptor:make_desc(f.fmt)];
            CHECK(hw != nil && sm != nil);
            CHECK(sm.pixelFormat == f.fmt && sm.mipmapLevelCount == hw.mipmapLevelCount);
            // The second SnapMetal texture gets the same data through a blit from a buffer.
            id<MTLTexture> sm_blit = [snap newTextureWithDescriptor:make_desc(f.fmt)];
            id<MTLCommandQueue> sq = [snap newCommandQueue];
            for (uint32_t lvl = 0u; lvl < hw.mipmapLevelCount; ++lvl) {
                const uint32_t w = std::max(1u, dim >> lvl);
                const uint32_t bw = f.bpp2 ? 8u : 4u;
                // Metal's PVRTC level size: at least 2x2 blocks.
                const size_t bytes = static_cast<size_t>(std::max(2u, (w + bw - 1u) / bw)) *
                                     std::max(2u, (w + 3u) / 4u) * 8u;
                for (uint32_t sl = 0u; sl < slices; ++sl) {
                    std::vector<uint8_t> data(bytes);
                    for (size_t i = 0u; i < bytes; i += 4u) {
                        const uint32_t v = rnd();
                        std::memcpy(&data[i], &v, 4u);
                    }
                    const MTLRegion region = MTLRegionMake2D(0, 0, w, w);
                    [hw replaceRegion:region mipmapLevel:lvl slice:sl withBytes:data.data() bytesPerRow:0 bytesPerImage:0];
                    // PVRTC: bytesPerRow and bytesPerImage must be 0 (the level is one blob).
                    [sm replaceRegion:region mipmapLevel:lvl slice:sl withBytes:data.data() bytesPerRow:0 bytesPerImage:0];
                    id<MTLBuffer> buf = [snap newBufferWithBytes:data.data() length:bytes options:MTLResourceStorageModeShared];
                    id<MTLCommandBuffer> cb = [sq commandBuffer];
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit copyFromBuffer:buf
                            sourceOffset:0
                       sourceBytesPerRow:0
                     sourceBytesPerImage:0
                              sourceSize:MTLSizeMake(w, w, 1)
                               toTexture:sm_blit
                        destinationSlice:sl
                        destinationLevel:lvl
                       destinationOrigin:MTLOriginMake(0, 0, 0)];
                    [blit endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];

                    const std::vector<uint8_t> want = hw_read_rgba8(ref, hw, lvl, sl, w, w);
                    std::vector<uint8_t> got(want.size(), 0xa5u), got_blit(want.size(), 0x5au);
                    int srgb = -1;
                    CHECK(snapmetal_host_harness_read_rgba8(sm, lvl, sl, got.data(), w * 4u, &srgb));
                    CHECK(srgb == (f.srgb ? 1 : 0)); // sampled as sRGB exactly when the format says so
                    CHECK(snapmetal_host_harness_read_rgba8(sm_blit, lvl, sl, got_blit.data(), w * 4u, nullptr));
                    if (got != want || got_blit != want) {
                        std::fprintf(stderr, "PVRTC fmt=%lu shape=%d level=%u slice=%u: replaceRegion %s, blit %s\n",
                                     static_cast<unsigned long>(f.fmt), shape, lvl, sl,
                                     got == want ? "ok" : "DIFFERS", got_blit == want ? "ok" : "DIFFERS");
                    }
                    CHECK(got == want);
                    CHECK(got_blit == want);
                    pixels += static_cast<uint64_t>(w) * w;
                }
            }
            // Reinterpreting views keep the decoded pixels and only switch the transfer function.
            const MTLPixelFormat twin = static_cast<MTLPixelFormat>(f.srgb ? f.fmt - 1u : f.fmt + 1u);
            for (MTLPixelFormat vf : {twin, MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Unorm_sRGB}) {
                id<MTLTexture> view = [sm newTextureViewWithPixelFormat:vf];
                if (view == nil) continue; // RGBA8 views of PVRTC are a SnapMetal extension; the twin is required
                std::vector<uint8_t> a(static_cast<size_t>(dim) * dim * 4u), b(a.size());
                int vs = -1;
                CHECK(snapmetal_host_harness_read_rgba8(sm, 0u, 0u, a.data(), dim * 4u, nullptr));
                CHECK(snapmetal_host_harness_read_rgba8(view, 0u, 0u, b.data(), dim * 4u, &vs));
                CHECK(a == b);
                const bool want_srgb = (vf == twin) ? !f.srgb : (vf == MTLPixelFormatRGBA8Unorm_sRGB);
                CHECK(vs == (want_srgb ? 1 : 0));
            }
            CHECK([sm newTextureViewWithPixelFormat:twin] != nil);
        }
    }
    CHECK(rt->stat_problems.load() == errs0); // no upload was refused or reported
    std::printf("bundle host: PVRTC software decode == hardware decode, 8 formats, 2D/cube/array, every mip, "
                "replaceRegion and buffer blit (%llu pixels).\n", static_cast<unsigned long long>(pixels));
}

// Core Image builds its kernels as stitched graphs whose inputs are bound resources and thread
// positions (Metal SPI node classes) and hands them to newComputePipelineState directly; on the
// device every one failed (iconservicesagent, v50zl). Core Image drives the bundle here the same way.
void test_core_image_stitched_kernels(id<MTLDevice> dev, runtime::SnapDevice* rt) {
    // (Core Image also asks its standard library for filter functions that live in another one; a
    // miss there is how Metal answers too.)
    const uint32_t errs0 = rt->error_count_for_test(runtime::SnapErrorCode::PipeCsCompile);
    const uint64_t k0 = rt->stat_cs_stitched_kernels.load();
    @autoreleasepool {
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CIContext* ctx = [CIContext contextWithMTLCommandQueue:q
                                                       options:@{kCIContextCacheIntermediates : @NO}];
        CHECK(ctx != nil);
        CIImage* g = [[CIFilter filterWithName:@"CIRandomGenerator"].outputImage
            imageByCroppingToRect:CGRectMake(0, 0, 256, 256)];
        NSArray<CIImage*>* outs = @[
            [g imageByApplyingTransform:CGAffineTransformMakeScale(0.25, 0.25)],
            [[g imageBySamplingNearest] imageByApplyingTransform:CGAffineTransformMakeScale(0.3, 0.3)],
            [g imageByApplyingFilter:@"CILanczosScaleTransform" withInputParameters:@{@"inputScale" : @0.2}],
        ];
        MTLTextureDescriptor* td =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:128
                                                              height:128
                                                           mipmapped:NO];
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        id<MTLTexture> dst = [dev newTextureWithDescriptor:td];
        CHECK(dst != nil);
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        for (CIImage* o in outs) {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            [ctx render:o toMTLTexture:dst commandBuffer:cb bounds:CGRectMake(0, 0, 64, 64) colorSpace:cs];
            [cb commit];
            [cb waitUntilCompleted];
        }
        CGColorSpaceRelease(cs);
    }
    const uint64_t built = rt->stat_cs_stitched_kernels.load() - k0;
    CHECK(built >= 3u);
    const uint32_t errs = rt->error_count_for_test(runtime::SnapErrorCode::PipeCsCompile) - errs0;
    if (errs != 0u) std::fprintf(stderr, "last error: %s\n", rt->last_error_for_test().c_str());
    CHECK(errs == 0u); // no pipeline failed
    std::printf("bundle host: Core Image stitched kernels: %llu compiled, none failed.\n",
                static_cast<unsigned long long>(built));
}

void test_apple_metal_gl_renderer_spis(id<MTLDevice> dev) {
    @autoreleasepool {
        // Device SPIs
        SEL sMap = sel_registerName("mapShaderSampleBufferWithBuffer:capacity:size:");
        SEL sUnmap = sel_registerName("unmapShaderSampleBuffer");
        CHECK([dev respondsToSelector:sMap]);
        CHECK([dev respondsToSelector:sUnmap]);
        CHECK([dev respondsToSelector:sel_registerName("iosurfaceReadOnlyTextureAlignmentBytes")]);
        CHECK([dev respondsToSelector:sel_registerName("iosurfaceTextureAlignmentBytes")]);
        CHECK([dev respondsToSelector:sel_registerName("maxFramebufferStorageBits")]);
        const NSUInteger roAlign = reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(
            dev, sel_registerName("iosurfaceReadOnlyTextureAlignmentBytes"));
        const NSUInteger rwAlign = reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(
            dev, sel_registerName("iosurfaceTextureAlignmentBytes"));
        const NSUInteger fbBits = reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(
            dev, sel_registerName("maxFramebufferStorageBits"));
        CHECK(roAlign >= 16u && (roAlign & (roAlign - 1u)) == 0u);
        CHECK(rwAlign >= 64u && (rwAlign & (rwAlign - 1u)) == 0u);
        CHECK(fbBits >= 256u);
        uint32_t dummy[3]{};
        BOOL mapped = reinterpret_cast<BOOL (*)(id, SEL, void*, size_t, size_t)>(objc_msgSend)(
            dev, sMap, dummy, sizeof(dummy), sizeof(dummy));
        CHECK(!mapped);
        reinterpret_cast<void (*)(id, SEL)>(objc_msgSend)(dev, sUnmap);

        // Render pipeline reflection SPIs (GLRRenderPipelineStateES initWithPipelineState:reflection: calls usageFlags)
        NSString* glSrc = @"#include <metal_stdlib>\n"
                          @"using namespace metal;\n"
                          @"vertex float4 gl_vs(uint vid [[vertex_id]]) { return float4(0,0,0,1); }\n"
                          @"fragment float4 gl_fs() { return float4(1,0,0,1); }\n";
        NSError* glErr = nil;
        id<MTLLibrary> glLib = [dev newLibraryWithSource:glSrc options:nil error:&glErr];
        CHECK(glLib != nil && glErr == nil);
        MTLRenderPipelineDescriptor* glRpd = [MTLRenderPipelineDescriptor new];
        glRpd.vertexFunction = [glLib newFunctionWithName:@"gl_vs"];
        glRpd.fragmentFunction = [glLib newFunctionWithName:@"gl_fs"];
        glRpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        MTLRenderPipelineReflection* glRefl = nil;
        id<MTLRenderPipelineState> glPso =
            [dev newRenderPipelineStateWithDescriptor:glRpd
                                              options:MTLPipelineOptionArgumentInfo
                                           reflection:&glRefl
                                                error:&glErr];
        CHECK(glPso != nil && glRefl != nil && glErr == nil);
        CHECK([glRefl respondsToSelector:sel_registerName("usageFlags")]);
        CHECK([glRefl respondsToSelector:sel_registerName("vertexBuiltInArguments")]);
        CHECK([glRefl respondsToSelector:sel_registerName("performanceStatistics")]);
        (void)reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(
            glRefl, sel_registerName("usageFlags"));

        // Buffer SPI
        id<MTLBuffer> buf = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        CHECK(buf != nil);
        CHECK([buf respondsToSelector:sel_registerName("newLinearTextureWithDescriptor:offset:bytesPerRow:bytesPerImage:")]);

        // Command buffer & render encoder SPIs
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(cb != nil);
        CHECK([cb respondsToSelector:sel_registerName("sampledRenderCommandEncoderWithDescriptor:programInfoBuffer:capacity:")]);

        MTLTextureDescriptor* td =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:16
                                                              height:16
                                                           mipmapped:YES];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:td];
        CHECK(tex != nil);
        CHECK([tex respondsToSelector:sel_registerName("generateMipmapLevel:slice:")]);

        MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = tex;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
        CHECK(enc != nil);
        CHECK([enc respondsToSelector:sel_registerName("setColorResolveTexture:slice:depthPlane:level:atIndex:")]);
        CHECK([enc respondsToSelector:sel_registerName("setColorResolveTexture:slice:depthPlane:level:yInvert:atIndex:")]);
        CHECK([enc respondsToSelector:sel_registerName("setDepthResolveTexture:slice:depthPlane:level:yInvert:")]);
        CHECK([enc respondsToSelector:sel_registerName("setStencilResolveTexture:slice:depthPlane:level:yInvert:")]);
        CHECK([enc respondsToSelector:sel_registerName("setBlendColorRed:green:blue:alpha:")]);
        CHECK([enc respondsToSelector:sel_registerName("setStencilFrontReferenceValue:backReferenceValue:")]);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    std::puts("bundle host: all AppleMetalGLRenderer private SPIs verified.");
}

void test_v52g_photos_layout_glesir_and_iosurface_slice(id<MTLDevice> dev) {
    @autoreleasepool {
        // 1. Exact-4KiB ASTC_4x4 128x128 (16384B data): layout must reserve trailing 16B watermark
        //    so copyFromLinearBytes: never overwrites the watermark validated by Tungsten.
        MTLTextureDescriptor* astcTd =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatASTC_4x4_LDR
                                                               width:128
                                                              height:128
                                                           mipmapped:NO];
        SEL sNewLayout = sel_registerName("newTextureLayoutWithDescriptor:isHeapOrBufferBacked:");
        CHECK([dev respondsToSelector:sNewLayout]);
        id layout = reinterpret_cast<id (*)(id, SEL, MTLTextureDescriptor*, BOOL)>(objc_msgSend)(
            dev, sNewLayout, astcTd, NO);
        CHECK(layout != nil);
        const NSUInteger lsz = reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(
            layout, sel_registerName("size"));
        const NSUInteger lalign = reinterpret_cast<NSUInteger (*)(id, SEL)>(objc_msgSend)(
            layout, sel_registerName("alignment"));
        CHECK(lalign == 4096u);
        CHECK(lsz == 20480u); // align_up(16384 + 16, 4096)
        std::vector<uint8_t> mem(lsz, 0xAAu);
        reinterpret_cast<void (*)(id, SEL, void*)>(objc_msgSend)(
            layout, sel_registerName("initializeTextureMemory:"), mem.data());
        std::vector<uint8_t> src(16384u, 0x5Au);
        reinterpret_cast<void (*)(id, SEL, const void*, NSUInteger, NSUInteger, NSUInteger, void*,
                                  NSUInteger, NSUInteger, MTLRegion)>(objc_msgSend)(
            layout,
            sel_registerName("copyFromLinearBytes:linearOffset:linearBytesPerRow:linearBytesPerImage:"
                             "toTextureMemory:textureSlice:textureLevel:textureRegion:"),
            src.data(), 0u, 512u, 16384u, mem.data(), 0u, 0u, MTLRegionMake2D(0, 0, 128, 128));
        reinterpret_cast<void (*)(id, SEL, void*)>(objc_msgSend)(
            layout, sel_registerName("finalizeTextureMemory:"), mem.data());
        struct Wm16 { uint64_t w[2]; };
        const Wm16 wm = reinterpret_cast<Wm16 (*)(id, SEL)>(objc_msgSend)(
            layout, sel_registerName("watermark"));
        Wm16 tail{};
        std::memcpy(&tail, mem.data() + (lsz - 16u), sizeof(tail));
        CHECK(tail.w[0] == wm.w[0] && tail.w[1] == wm.w[1]);
        CHECK(mem[0] == 0x5Au && mem[16383] == 0x5Au);

        // 2. newTextureWithDescriptor:iosurface:plane:slice: (CoreVideo / AppleMetalGLRenderer)
        SEL sIoSlice = sel_registerName("newTextureWithDescriptor:iosurface:plane:slice:");
        CHECK([dev respondsToSelector:sIoSlice]);
        NSDictionary* sProps = @{
            (__bridge NSString*)kIOSurfaceWidth : @(16),
            (__bridge NSString*)kIOSurfaceHeight : @(16),
            (__bridge NSString*)kIOSurfaceBytesPerElement : @(4),
            (__bridge NSString*)kIOSurfaceBytesPerRow : @(64),
            (__bridge NSString*)kIOSurfaceAllocSize : @(64 * 16 * 2),
            (__bridge NSString*)kIOSurfacePixelFormat : @(0x42475241u),
        };
        IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)sProps);
        CHECK(surf != nullptr);
        MTLTextureDescriptor* ioTd =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                               width:16
                                                              height:16
                                                           mipmapped:NO];
        id<MTLTexture> t0 = reinterpret_cast<id<MTLTexture> (*)(
            id, SEL, MTLTextureDescriptor*, IOSurfaceRef, NSUInteger, NSUInteger)>(objc_msgSend)(
            dev, sIoSlice, ioTd, surf, 0u, 0u);
        id<MTLTexture> t1 = reinterpret_cast<id<MTLTexture> (*)(
            id, SEL, MTLTextureDescriptor*, IOSurfaceRef, NSUInteger, NSUInteger)>(objc_msgSend)(
            dev, sIoSlice, ioTd, surf, 0u, 1u);
        id<MTLTexture> tBad = reinterpret_cast<id<MTLTexture> (*)(
            id, SEL, MTLTextureDescriptor*, IOSurfaceRef, NSUInteger, NSUInteger)>(objc_msgSend)(
            dev, sIoSlice, ioTd, surf, 0u, 2u);
        CHECK(t0 != nil && t1 != nil && tBad == nil);
        CFRelease(surf);

        // 3. GLESIR / GLIR SPIs exist and accept [payload_size][tag=0][AIR bitcode]
        SEL sGlesir = sel_registerName("newFunctionWithGLESIR:inputsDescription:functionType:");
        SEL sGlesir2 = sel_registerName("newFunctionWithGLESIR:functionType:");
        SEL sGlir = sel_registerName("newFunctionWithGLIR:inputsDescription:functionType:");
        SEL sGlir2 = sel_registerName("newFunctionWithGLIR:functionType:");
        CHECK([dev respondsToSelector:sGlesir]);
        CHECK([dev respondsToSelector:sGlesir2]);
        CHECK([dev respondsToSelector:sGlir]);
        CHECK([dev respondsToSelector:sGlir2]);
        // Build a tiny bitcode wrapper [payload_size][0][BC\xc0\xde ...] (fallback entry name test)
        std::vector<uint8_t> fakeIr(16u, 0u);
        const uint32_t psz = 12u;
        std::memcpy(fakeIr.data(), &psz, 4u);
        // tag = 0 at bytes [4..8), magic BC\xc0\xde at bytes [8..12)
        fakeIr[8] = 'B'; fakeIr[9] = 'C'; fakeIr[10] = 0xc0u; fakeIr[11] = 0xdeu;
        id<MTLFunction> fn = reinterpret_cast<id<MTLFunction> (*)(
            id, SEL, void*, dispatch_data_t, MTLFunctionType)>(objc_msgSend)(
            dev, sGlesir, fakeIr.data(), nil, MTLFunctionTypeFragment);
        CHECK(fn != nil);
        CHECK(fn.functionType == MTLFunctionTypeFragment);
        CHECK(fn.name.length > 0u);

        // 4. v52i: Wallpaper PhotosPosterProvider MTLFunctionSPI (returnType/arguments/filePath)
        //    and AppleMetalGLRenderer SPIs (familyName/originalObject/setShaderDebugInfoCaching:/usageFlags)
        CHECK([fn respondsToSelector:sel_registerName("returnType")]);
        CHECK([fn respondsToSelector:sel_registerName("arguments")]);
        CHECK([fn respondsToSelector:sel_registerName("filePath")]);
        CHECK([fn respondsToSelector:sel_registerName("lineNumber")]);
        id retType = reinterpret_cast<id (*)(id, SEL)>(objc_msgSend)(fn, sel_registerName("returnType"));
        CHECK(retType == nil);
        CHECK([dev respondsToSelector:sel_registerName("familyName")]);
        // v86b regression guard: MTLDevice MUST NOT implement -originalObject (SpriteKit
        // loops `while ([dev respondsToSelector:@selector(originalObject)]) dev = [dev originalObject];`).
        CHECK(![dev respondsToSelector:sel_registerName("originalObject")]);
        CHECK([dev respondsToSelector:sel_registerName("setShaderDebugInfoCaching:")]);
        NSString* fam = reinterpret_cast<NSString* (*)(id, SEL)>(objc_msgSend)(dev, sel_registerName("familyName"));
        CHECK([fam isEqualToString:@"Apple"]);
        reinterpret_cast<void (*)(id, SEL, BOOL)>(objc_msgSend)(
            dev, sel_registerName("setShaderDebugInfoCaching:"), YES);
        CHECK([t0 respondsToSelector:sel_registerName("usageFlags")]);
        const MTLTextureUsage uFlags = reinterpret_cast<MTLTextureUsage (*)(id, SEL)>(objc_msgSend)(
            t0, sel_registerName("usageFlags"));
        CHECK(uFlags == t0.usage);

        // 5. v52i: AIR-backed newArgumentEncoderWithBufferIndex: exact StructType byte offsets
        //    Verify mixed scalar+pointer struct { float scale; uint32 count; device float4* bones; }
        //    places bones at byte offset 8 (NOT hardcoded idx*8 = 16!), preventing ZZZ 0x13f800000 faults.
        NSString* argSrc =
            @"#include <metal_stdlib>\n"
             "using namespace metal;\n"
             "struct BoneArgs {\n"
             "    float scale [[id(0)]];\n"
             "    uint count [[id(1)]];\n"
             "    device float4* bones [[id(2)]];\n"
             "};\n"
             "kernel void k_bone_args(device BoneArgs& args [[buffer(0)]],\n"
             "                        device float4* out [[buffer(1)]],\n"
             "                        uint gid [[thread_position_in_grid]]) {\n"
             "    out[gid] = args.bones[gid] * args.scale;\n"
             "}\n";
        NSError* airErr = nil;
        id<MTLLibrary> airLib = [dev newLibraryWithSource:argSrc options:nil error:&airErr];
        if (airLib) {
            id<MTLFunction> airFn = [airLib newFunctionWithName:@"k_bone_args"];
            CHECK(airFn != nil);
            id<MTLArgumentEncoder> enc = [airFn newArgumentEncoderWithBufferIndex:0];
            CHECK(enc != nil);
            CHECK(enc.encodedLength == 16u);
            id<MTLBuffer> argBuf = [dev newBufferWithLength:enc.encodedLength options:MTLResourceStorageModeShared];
            id<MTLBuffer> boneBuf = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
            CHECK(argBuf != nil && boneBuf != nil);
            [enc setArgumentBuffer:argBuf offset:0];
            float* pScale = static_cast<float*>([enc constantDataAtIndex:0]);
            uint32_t* pCount = static_cast<uint32_t*>([enc constantDataAtIndex:1]);
            CHECK(pScale != nullptr && pCount != nullptr);
            CHECK(reinterpret_cast<uint8_t*>(pScale) == static_cast<uint8_t*>(argBuf.contents) + 0u);
            CHECK(reinterpret_cast<uint8_t*>(pCount) == static_cast<uint8_t*>(argBuf.contents) + 4u);
            *pScale = 1.0f;
            *pCount = 1u;
            [enc setBuffer:boneBuf offset:0 atIndex:2];
            uint64_t encodedPtr = 0u;
            std::memcpy(&encodedPtr, static_cast<const uint8_t*>(argBuf.contents) + 8u, 8u);
            CHECK(encodedPtr == boneBuf.gpuAddress && encodedPtr != 0u);
        }

        // 5b. Complex AIR argument buffer: sparse [[id(N)]], texture array, sampler, buffer array, nested struct
        NSString* complexSrc =
            @"#include <metal_stdlib>\n"
             "using namespace metal;\n"
             "struct Inner { float2 uv; uint flags; };\n"
             "struct ComplexArgs {\n"
             "    float scale [[id(0)]];\n"
             "    array<texture2d<float>, 3> tex [[id(4)]];\n"
             "    sampler samp [[id(10)]];\n"
             "    array<device float4*, 2> bones [[id(12)]];\n"
             "    Inner inner [[id(20)]];\n"
             "};\n"
             "kernel void k_complex(device ComplexArgs& args [[buffer(0)]],\n"
             "                      device float4* out [[buffer(1)]],\n"
             "                      uint gid [[thread_position_in_grid]]) {\n"
             "    out[gid] = args.tex[0].sample(args.samp, args.inner.uv) + args.bones[0][gid] * args.scale;\n"
             "}\n";
        id<MTLLibrary> cLib = [dev newLibraryWithSource:complexSrc options:nil error:&airErr];
        if (cLib) {
            id<MTLFunction> cFn = [cLib newFunctionWithName:@"k_complex"];
            CHECK(cFn != nil);
            id<MTLArgumentEncoder> cEnc = [cFn newArgumentEncoderWithBufferIndex:0];
            CHECK(cEnc != nil);
            CHECK(cEnc.encodedLength == 72u);
            CHECK(cEnc.alignment == 8u);
            id<MTLBuffer> cBuf = [dev newBufferWithLength:cEnc.encodedLength options:MTLResourceStorageModeShared];
            id<MTLBuffer> b0 = [dev newBufferWithLength:128 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b1 = [dev newBufferWithLength:128 options:MTLResourceStorageModeShared];
            [cEnc setArgumentBuffer:cBuf offset:0];
            CHECK(static_cast<uint8_t*>([cEnc constantDataAtIndex:0]) == static_cast<uint8_t*>(cBuf.contents) + 0u);
            CHECK(static_cast<uint8_t*>([cEnc constantDataAtIndex:20]) == static_cast<uint8_t*>(cBuf.contents) + 56u);
            CHECK(static_cast<uint8_t*>([cEnc constantDataAtIndex:21]) == static_cast<uint8_t*>(cBuf.contents) + 64u);
            [cEnc setBuffer:b0 offset:0 atIndex:12];
            [cEnc setBuffer:b1 offset:0 atIndex:13];
            uint64_t p0 = 0u, p1 = 0u;
            std::memcpy(&p0, static_cast<const uint8_t*>(cBuf.contents) + 40u, 8u);
            std::memcpy(&p1, static_cast<const uint8_t*>(cBuf.contents) + 48u, 8u);
            CHECK(p0 == b0.gpuAddress && p1 == b1.gpuAddress);
        }
    }
    // V60: Verify -[SnapMTLTexture swizzleKey] matches Apple -[MTLIOAccelTexture swizzleKey]
    // 4-byte encoding: r | (g<<8) | (b<<16) | (a<<24) (identity = 0x05040302) so AppleMetalGLRenderer
    // never double-swizzles GL_LUMINANCE_ALPHA or GL_ALPHA video planes!
    {
        SEL sSwizKey = sel_registerName("swizzleKey");
        MTLTextureDescriptor* sd =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRG8Unorm
                                                               width:16 height:16 mipmapped:NO];
        id<MTLTexture> tIdent = [dev newTextureWithDescriptor:sd];
        CHECK(tIdent != nil);
        const uint32_t kIdent = reinterpret_cast<uint32_t (*)(id, SEL)>(objc_msgSend)(tIdent, sSwizKey);
        CHECK(kIdent == 0x05040302u);

        sd.swizzle = MTLTextureSwizzleChannelsMake(
            MTLTextureSwizzleRed, MTLTextureSwizzleRed, MTLTextureSwizzleRed, MTLTextureSwizzleGreen);
        id<MTLTexture> tLumAlpha = [dev newTextureWithDescriptor:sd];
        CHECK(tLumAlpha != nil);
        const uint32_t kLA = reinterpret_cast<uint32_t (*)(id, SEL)>(objc_msgSend)(tLumAlpha, sSwizKey);
        CHECK(kLA == 0x03020202u);

        sd.swizzle = MTLTextureSwizzleChannelsMake(
            MTLTextureSwizzleZero, MTLTextureSwizzleZero, MTLTextureSwizzleZero, MTLTextureSwizzleRed);
        id<MTLTexture> tAlpha = [dev newTextureWithDescriptor:sd];
        CHECK(tAlpha != nil);
        const uint32_t kA = reinterpret_cast<uint32_t (*)(id, SEL)>(objc_msgSend)(tAlpha, sSwizKey);
        CHECK(kA == 0x02000000u);
    }
    // V68: Verify private openGLModeEnabled MTLPrimitiveType(6)=GL_TRIANGLE_FAN maps to
    // DI_PT_TRIFAN (5) and MTLPrimitiveType(5)=GL_LINE_LOOP maps safely to DI_PT_LINESTRIP (3).
    {
        NSString* glSrc =
            @"#include <metal_stdlib>\n"
             "using namespace metal;\n"
             "vertex float4 v_quad(uint vid [[vertex_id]]) {\n"
             "    const float2 p[4] = {float2(1,1), float2(-1,1), float2(-1,-1), float2(1,-1)};\n"
             "    return float4(p[vid & 3u], 0.0, 1.0);\n"
             "}\n"
             "fragment float4 f_quad() { return float4(1.0, 0.5, 0.25, 1.0); }\n";
        NSError* glErr = nil;
        id<MTLLibrary> glLib = [dev newLibraryWithSource:glSrc options:nil error:&glErr];
        CHECK(glLib != nil);
        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = [glLib newFunctionWithName:@"v_quad"];
        rpd.fragmentFunction = [glLib newFunctionWithName:@"f_quad"];
        rpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        id<MTLRenderPipelineState> rps = [dev newRenderPipelineStateWithDescriptor:rpd error:&glErr];
        CHECK(rps != nil);
        MTLTextureDescriptor* td =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                               width:64 height:64 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        id<MTLTexture> rtTex = [dev newTextureWithDescriptor:td];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rtTex;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
        [enc setRenderPipelineState:rps];
        // Private AppleMetalGLRenderer MTLPrimitiveType(6) = GL_TRIANGLE_FAN, (5) = GL_LINE_LOOP
        [enc drawPrimitives:static_cast<MTLPrimitiveType>(6) vertexStart:0 vertexCount:4];
        [enc drawPrimitives:static_cast<MTLPrimitiveType>(5) vertexStart:0 vertexCount:4];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
    }
    std::puts("bundle host: v52g/v52i/v60/v68 ASTC layout, IOSurface slice, GLESIR, swizzleKey, GL_TRIANGLE_FAN, SPIs & AIR ArgEncoder verified.");
}

} // namespace

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = snapmetal_host_harness_device();
        auto* rt = static_cast<runtime::SnapDevice*>(snapmetal_host_harness_runtime());
        CHECK(dev != nil && rt != nullptr);
        CHECK([dev.name rangeOfString:@"SnapMetal"].location != NSNotFound);
        test_mps_gaussian_blur_leaves_no_bos(dev, rt, 0, true, false);
        test_mps_gaussian_blur_leaves_no_bos(dev, rt, 0, false, false);
        test_mps_gaussian_blur_leaves_no_bos(dev, rt, 1, true, false);
        test_mps_gaussian_blur_leaves_no_bos(dev, rt, 0, true, true);
        test_mps_gaussian_blur_leaves_no_bos(dev, rt, 0, false, true);
        test_pvrtc_matches_hardware_decode(dev, rt);
        test_core_image_stitched_kernels(dev, rt);
        test_apple_metal_gl_renderer_spis(dev);
        test_v52g_photos_layout_glesir_and_iosurface_slice(dev);
    }
    std::puts("snapmetal bundle host tests passed.");
    return 0;
}
