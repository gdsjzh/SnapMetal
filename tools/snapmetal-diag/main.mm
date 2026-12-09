// SnapMetalDiag — On-Device Adreno 750 Hardware Metal Blur & Liquid Glass Test Suite
// Runs real Metal rendering/compute/tile/fb_fetch/QuartzCore tests on Xiaomi 14 Adreno 750
// and logs every PASS/FAIL + exact RGBA pixel readbacks to NSLog (captured live via USB syslog_relay).

#import <UIKit/UIKit.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurfaceRef.h>
#import <os/log.h>
#import <cmath>
#import <cstdint>
#import <cstdio>
#import <vector>

namespace {

struct RGBA {
    float r = 0, g = 0, b = 0, a = 0;
};

static float fp16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1fu;
    uint32_t m = h & 0x3ffu;
    uint32_t bits = 0;
    if (e == 0) {
        if (m == 0) bits = s;
        else {
            float v = (float)m * (1.0f / 16777216.0f);
            return s ? -v : v;
        }
    } else if (e == 31) {
        bits = s | 0x7f800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0;
    memcpy(&out, &bits, 4);
    return out;
}

static float xr10_to_f32(uint32_t u10) {
    // Apple XR10: (val - 384) / 510.0
    return ((float)u10 - 384.0f) / 510.0f;
}

static RGBA read_pixel(id<MTLTexture> tex, NSUInteger x, NSUInteger y, NSUInteger mip = 0) {
    MTLPixelFormat fmt = tex.pixelFormat;
    MTLRegion reg = MTLRegionMake2D(x, y, 1, 1);
    RGBA out{};
    if (fmt == MTLPixelFormatBGRA8Unorm || fmt == MTLPixelFormatBGRA8Unorm_sRGB) {
        uint8_t px[4] = {};
        [tex getBytes:px bytesPerRow:4 fromRegion:reg mipmapLevel:mip];
        out = {px[2] / 255.0f, px[1] / 255.0f, px[0] / 255.0f, px[3] / 255.0f};
    } else if (fmt == MTLPixelFormatRGBA8Unorm) {
        uint8_t px[4] = {};
        [tex getBytes:px bytesPerRow:4 fromRegion:reg mipmapLevel:mip];
        out = {px[0] / 255.0f, px[1] / 255.0f, px[2] / 255.0f, px[3] / 255.0f};
    } else if (fmt == MTLPixelFormatRGBA16Float) {
        uint16_t px[4] = {};
        [tex getBytes:px bytesPerRow:8 fromRegion:reg mipmapLevel:mip];
        out = {fp16_to_f32(px[0]), fp16_to_f32(px[1]), fp16_to_f32(px[2]), fp16_to_f32(px[3])};
    } else if (fmt == MTLPixelFormatBGRA10_XR || fmt == MTLPixelFormatBGRA10_XR_sRGB) {
        uint64_t raw = 0;
        [tex getBytes:&raw bytesPerRow:8 fromRegion:reg mipmapLevel:mip];
        // BGRA10_XR: 64-bit packed: bits [6..15]=B, [22..31]=G, [38..47]=R, [54..63]=A
        uint32_t b10 = (raw >> 6) & 0x3ffu;
        uint32_t g10 = (raw >> 22) & 0x3ffu;
        uint32_t r10 = (raw >> 38) & 0x3ffu;
        uint32_t a10 = (raw >> 54) & 0x3ffu;
        out = {xr10_to_f32(r10), xr10_to_f32(g10), xr10_to_f32(b10), xr10_to_f32(a10)};
    } else if (fmt == MTLPixelFormatBGR10_XR || fmt == MTLPixelFormatBGR10_XR_sRGB) {
        uint32_t raw = 0;
        [tex getBytes:&raw bytesPerRow:4 fromRegion:reg mipmapLevel:mip];
        uint32_t b10 = raw & 0x3ffu;
        uint32_t g10 = (raw >> 10) & 0x3ffu;
        uint32_t r10 = (raw >> 20) & 0x3ffu;
        out = {xr10_to_f32(r10), xr10_to_f32(g10), xr10_to_f32(b10), 1.0f};
    }
    return out;
}

static bool close4(RGBA got, RGBA exp, float tol = 0.04f) {
    if (!std::isfinite(got.r) || !std::isfinite(got.g) || !std::isfinite(got.b) || !std::isfinite(got.a))
        return false;
    return std::fabs(got.r - exp.r) <= tol && std::fabs(got.g - exp.g) <= tol &&
           std::fabs(got.b - exp.b) <= tol && std::fabs(got.a - exp.a) <= tol;
}

static id<MTLTexture> make_tex(id<MTLDevice> dev, MTLPixelFormat fmt, NSUInteger w, NSUInteger h,
                               NSUInteger mips = 1,
                               MTLTextureUsage usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                               MTLStorageMode storage = MTLStorageModeShared) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:(mips > 1)];
    d.mipmapLevelCount = mips;
    d.usage = usage;
    d.storageMode = storage;
    return [dev newTextureWithDescriptor:d];
}

static RGBA read_private_pixel(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLTexture> tex, NSUInteger x, NSUInteger y) {
    if (!tex) return {};
    NSUInteger bpr = 256; // aligned
    id<MTLBuffer> buf = [dev newBufferWithLength:bpr options:MTLResourceStorageModeShared];
    memset(buf.contents, 0, bpr);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromTexture:tex sourceSlice:0 sourceLevel:0
           sourceOrigin:MTLOriginMake(x, y, 0) sourceSize:MTLSizeMake(1, 1, 1)
               toBuffer:buf destinationOffset:0 destinationBytesPerRow:bpr destinationBytesPerImage:bpr];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    RGBA out{};
    if (tex.pixelFormat == MTLPixelFormatBGRA8Unorm || tex.pixelFormat == MTLPixelFormatBGRA8Unorm_sRGB) {
        const uint8_t *p = (const uint8_t *)buf.contents;
        out = {p[2] / 255.0f, p[1] / 255.0f, p[0] / 255.0f, p[3] / 255.0f};
    } else if (tex.pixelFormat == MTLPixelFormatRGBA16Float) {
        const uint16_t *p = (const uint16_t *)buf.contents;
        out = {fp16_to_f32(p[0]), fp16_to_f32(p[1]), fp16_to_f32(p[2]), fp16_to_f32(p[3])};
    }
    return out;
}

static id<MTLSamplerState> make_linear_sampler(id<MTLDevice> dev) {
    MTLSamplerDescriptor *sd = [[MTLSamplerDescriptor alloc] init];
    sd.minFilter = MTLSamplerMinMagFilterLinear;
    sd.magFilter = MTLSamplerMinMagFilterLinear;
    sd.mipFilter = MTLSamplerMipFilterLinear;
    sd.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sd.tAddressMode = MTLSamplerAddressModeClampToEdge;
    return [dev newSamplerStateWithDescriptor:sd];
}

} // namespace

@interface DiagVC : UIViewController
@property (nonatomic, strong) UITextView *logView;
@property (nonatomic, strong) UILabel *summaryLabel;
@end

@implementation DiagVC

- (void)viewDidLoad {
    [super viewDidLoad];
    self.title = @"SnapMetal A750 Diag";
    self.view.backgroundColor = [UIColor systemBackgroundColor];

    // Live 4-lens Glass/Blur visual test banner at top:
    //   1. Light (UIBlurEffectStyleLight)
    //   2. SysMat (UIBlurEffectStyleSystemMaterial)
    //   3. CABlur (Raw CABackdropLayer + CAFilter gaussianBlur)
    //   4. CARaw (Raw CABackdropLayer, NO filter — pure backdrop capture!)
    UIView *banner = [[UIView alloc] init];
    banner.translatesAutoresizingMaskIntoConstraints = NO;
    banner.clipsToBounds = YES;
    banner.layer.cornerRadius = 16;
    [self.view addSubview:banner];

    CAGradientLayer *grad = [CAGradientLayer layer];
    grad.colors = @[
        (id)[UIColor systemRedColor].CGColor,
        (id)[UIColor systemOrangeColor].CGColor,
        (id)[UIColor systemGreenColor].CGColor,
        (id)[UIColor systemBlueColor].CGColor,
    ];
    grad.startPoint = CGPointMake(0, 0);
    grad.endPoint = CGPointMake(1, 0);
    grad.frame = CGRectMake(0, 0, 500, 110);
    [banner.layer addSublayer:grad];

    UIStackView *lensRow = [[UIStackView alloc] init];
    lensRow.translatesAutoresizingMaskIntoConstraints = NO;
    lensRow.axis = UILayoutConstraintAxisHorizontal;
    lensRow.distribution = UIStackViewDistributionFillEqually;
    lensRow.spacing = 6;
    [banner addSubview:lensRow];

    auto add_blur_lens = [&](UIBlurEffectStyle style, NSString *title) {
        UIVisualEffectView *v = [[UIVisualEffectView alloc] initWithEffect:[UIBlurEffect effectWithStyle:style]];
        v.layer.cornerRadius = 10;
        v.clipsToBounds = YES;
        UILabel *l = [[UILabel alloc] init];
        l.translatesAutoresizingMaskIntoConstraints = NO;
        l.text = title;
        l.font = [UIFont boldSystemFontOfSize:11];
        l.textAlignment = NSTextAlignmentCenter;
        [v.contentView addSubview:l];
        [NSLayoutConstraint activateConstraints:@[
            [l.centerXAnchor constraintEqualToAnchor:v.contentView.centerXAnchor],
            [l.centerYAnchor constraintEqualToAnchor:v.contentView.centerYAnchor],
        ]];
        [lensRow addArrangedSubview:v];
    };
    add_blur_lens(UIBlurEffectStyleLight, @"1:Light");
    add_blur_lens(UIBlurEffectStyleSystemMaterial, @"2:SysMat");

    auto add_ca_backdrop_lens = [&](BOOL withBlur, NSString *title) {
        UIView *host = [[UIView alloc] init];
        host.layer.cornerRadius = 10;
        host.clipsToBounds = YES;
        host.backgroundColor = [UIColor clearColor];
        Class bdCls = NSClassFromString(@"CABackdropLayer");
        if (bdCls) {
            CALayer *bd = [[bdCls alloc] init];
            bd.frame = CGRectMake(0, 0, 120, 72);
            if (withBlur) {
                Class fltCls = NSClassFromString(@"CAFilter");
                SEL fSel = NSSelectorFromString(@"filterWithType:");
                if (fltCls && [fltCls respondsToSelector:fSel]) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Warc-performSelector-leaks"
                    id blurFlt = [fltCls performSelector:fSel withObject:@"gaussianBlur"];
#pragma clang diagnostic pop
                    if (blurFlt) {
                        [blurFlt setValue:@(8.0) forKey:@"inputRadius"];
                        [blurFlt setValue:@YES forKey:@"inputNormalizeEdges"];
                        bd.filters = @[blurFlt];
                    }
                }
            }
            [host.layer addSublayer:bd];
        }
        UILabel *l = [[UILabel alloc] init];
        l.translatesAutoresizingMaskIntoConstraints = NO;
        l.text = title;
        l.textColor = [UIColor whiteColor];
        l.font = [UIFont boldSystemFontOfSize:11];
        l.textAlignment = NSTextAlignmentCenter;
        l.backgroundColor = [[UIColor blackColor] colorWithAlphaComponent:0.35];
        l.layer.cornerRadius = 4;
        l.clipsToBounds = YES;
        [host addSubview:l];
        [NSLayoutConstraint activateConstraints:@[
            [l.centerXAnchor constraintEqualToAnchor:host.centerXAnchor],
            [l.centerYAnchor constraintEqualToAnchor:host.centerYAnchor],
        ]];
        [lensRow addArrangedSubview:host];
    };
    add_ca_backdrop_lens(YES, @"3:CABlur");
    add_ca_backdrop_lens(NO, @"4:CARaw");

    self.summaryLabel = [[UILabel alloc] init];
    self.summaryLabel.translatesAutoresizingMaskIntoConstraints = NO;
    self.summaryLabel.font = [UIFont boldSystemFontOfSize:16];
    self.summaryLabel.text = @"Running Adreno 750 Metal Hardware Tests...";
    [self.view addSubview:self.summaryLabel];

    UIButton *rerunBtn = [UIButton buttonWithType:UIButtonTypeSystem];
    rerunBtn.translatesAutoresizingMaskIntoConstraints = NO;
    [rerunBtn setTitle:@"重新跑全部测试" forState:UIControlStateNormal];
    rerunBtn.titleLabel.font = [UIFont boldSystemFontOfSize:15];
    rerunBtn.backgroundColor = [UIColor systemBlueColor];
    [rerunBtn setTitleColor:[UIColor whiteColor] forState:UIControlStateNormal];
    rerunBtn.layer.cornerRadius = 10;
    [rerunBtn addTarget:self action:@selector(runAllTests) forControlEvents:UIControlEventTouchUpInside];
    [self.view addSubview:rerunBtn];

    self.logView = [[UITextView alloc] init];
    self.logView.translatesAutoresizingMaskIntoConstraints = NO;
    self.logView.editable = NO;
    self.logView.font = [UIFont monospacedSystemFontOfSize:11 weight:UIFontWeightRegular];
    self.logView.backgroundColor = [UIColor secondarySystemBackgroundColor];
    self.logView.layer.cornerRadius = 10;
    [self.view addSubview:self.logView];

    UILayoutGuide *safe = self.view.safeAreaLayoutGuide;
    [NSLayoutConstraint activateConstraints:@[
        [banner.topAnchor constraintEqualToAnchor:safe.topAnchor constant:8],
        [banner.leadingAnchor constraintEqualToAnchor:safe.leadingAnchor constant:12],
        [banner.trailingAnchor constraintEqualToAnchor:safe.trailingAnchor constant:-12],
        [banner.heightAnchor constraintEqualToConstant:92],

        [lensRow.topAnchor constraintEqualToAnchor:banner.topAnchor constant:12],
        [lensRow.bottomAnchor constraintEqualToAnchor:banner.bottomAnchor constant:-12],
        [lensRow.leadingAnchor constraintEqualToAnchor:banner.leadingAnchor constant:10],
        [lensRow.trailingAnchor constraintEqualToAnchor:banner.trailingAnchor constant:-10],

        [self.summaryLabel.topAnchor constraintEqualToAnchor:banner.bottomAnchor constant:10],
        [self.summaryLabel.leadingAnchor constraintEqualToAnchor:safe.leadingAnchor constant:12],
        [self.summaryLabel.trailingAnchor constraintEqualToAnchor:safe.trailingAnchor constant:-12],

        [rerunBtn.topAnchor constraintEqualToAnchor:self.summaryLabel.bottomAnchor constant:8],
        [rerunBtn.leadingAnchor constraintEqualToAnchor:safe.leadingAnchor constant:12],
        [rerunBtn.trailingAnchor constraintEqualToAnchor:safe.trailingAnchor constant:-12],
        [rerunBtn.heightAnchor constraintEqualToConstant:40],

        [self.logView.topAnchor constraintEqualToAnchor:rerunBtn.bottomAnchor constant:8],
        [self.logView.leadingAnchor constraintEqualToAnchor:safe.leadingAnchor constant:12],
        [self.logView.trailingAnchor constraintEqualToAnchor:safe.trailingAnchor constant:-12],
        [self.logView.bottomAnchor constraintEqualToAnchor:safe.bottomAnchor constant:-8],
    ]];

    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(0.4 * NSEC_PER_SEC)), dispatch_get_main_queue(), ^{
        [self runAllTests];
    });
}

- (void)runAllTests {
    self.summaryLabel.text = @"Running...";
    self.logView.text = @"";
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        NSMutableString *out = [NSMutableString string];
        int passCnt = 0, failCnt = 0;

        auto emit = [&](NSString *line) {
            os_log(OS_LOG_DEFAULT, "SNAPMETAL-HW-TEST: %{public}s", line.UTF8String);
            [out appendFormat:@"%@\n", line];
        };
        auto record = [&](const char *name, bool ok, NSString *detail) {
            if (ok) ++passCnt; else ++failCnt;
            emit([NSString stringWithFormat:@"[%s] %-34s %@", ok ? "PASS" : "FAIL", name, detail]);
        };

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        emit([NSString stringWithFormat:@"DEVICE: %@ (apple8=%d)", dev ? dev.name : @"NIL",
              dev ? [dev supportsFamily:MTLGPUFamilyApple8] : 0]);
        if (!dev) {
            record("T00_DeviceInit", false, @"MTLCreateSystemDefaultDevice() returned nil!");
            dispatch_async(dispatch_get_main_queue(), ^{
                self.summaryLabel.text = @"FAIL: No Metal Device";
                self.logView.text = out;
            });
            return;
        }

        id<MTLCommandQueue> q = [dev newCommandQueue];
        NSError *err = nil;
        id<MTLLibrary> lib = [dev newDefaultLibrary];
        if (!lib) {
            NSURL *mslURL = [[NSBundle mainBundle] URLForResource:@"shaders" withExtension:@"metal"];
            if (mslURL) {
                NSString *src = [NSString stringWithContentsOfURL:mslURL encoding:NSUTF8StringEncoding error:&err];
                if (src) {
                    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
                    opts.languageVersion = MTLLanguageVersion3_0;
                    lib = [dev newLibraryWithSource:src options:opts error:&err];
                }
            }
        }
        emit([NSString stringWithFormat:@"LIB: %@ err=%@", lib ? @"OK" : @"NIL", err]);
        if (!lib) {
            record("T00_DefaultLib", false, [NSString stringWithFormat:@"%@", err]);
            dispatch_async(dispatch_get_main_queue(), ^{
                self.summaryLabel.text = @"FAIL: No metallib";
                self.logView.text = out;
            });
            return;
        }

        id<MTLSamplerState> linSmp = make_linear_sampler(dev);
        id<MTLFunction> fVs = [lib newFunctionWithName:@"vs_fullscreen"];
        id<MTLFunction> fSolid = [lib newFunctionWithName:@"fs_solid_color"];
        id<MTLFunction> fGrad = [lib newFunctionWithName:@"fs_gradient"];
        id<MTLFunction> fSamp = [lib newFunctionWithName:@"fs_sample_tex"];
        id<MTLFunction> fSampLod = [lib newFunctionWithName:@"fs_sample_lod"];
        id<MTLFunction> fFbMul = [lib newFunctionWithName:@"fs_fb_fetch_mul"];
        id<MTLFunction> fCsWrite = [lib newFunctionWithName:@"cs_write_solid"];
        id<MTLFunction> fCsBlur = [lib newFunctionWithName:@"cs_box_blur_3x3"];
        id<MTLFunction> fCsBar = [lib newFunctionWithName:@"cs_threadgroup_bar"];
        id<MTLFunction> fCsQuad = [lib newFunctionWithName:@"cs_quad_simd_test"];
        id<MTLFunction> fTsImg = [lib newFunctionWithName:@"ts_imageblock_scale"];

        auto make_rps = [&](id<MTLFunction> fs, MTLPixelFormat fmt) -> id<MTLRenderPipelineState> {
            MTLRenderPipelineDescriptor *d = [[MTLRenderPipelineDescriptor alloc] init];
            d.vertexFunction = fVs;
            d.fragmentFunction = fs;
            d.colorAttachments[0].pixelFormat = fmt;
            NSError *pe = nil;
            id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&pe];
            if (!p) emit([NSString stringWithFormat:@"RPS err(%@ fmt=%lu): %@", fs.name, (unsigned long)fmt, pe]);
            return p;
        };
        auto make_cps = [&](id<MTLFunction> cs) -> id<MTLComputePipelineState> {
            NSError *pe = nil;
            id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:cs error:&pe];
            if (!p) emit([NSString stringWithFormat:@"CPS err(%@): %@", cs.name, pe]);
            return p;
        };

        // ---- T01..T04: Basic Gfx Render across BGRA8 / RGBA16F / BGRA10_XR / BGR10_XR ----
        struct FmtCase { const char *name; MTLPixelFormat fmt; };
        FmtCase fmts[] = {
            {"T01_Gfx_BGRA8_128", MTLPixelFormatBGRA8Unorm},
            {"T02_Gfx_RGBA16F_128", MTLPixelFormatRGBA16Float},
            {"T03_Gfx_BGRA10XR_128", MTLPixelFormatBGRA10_XR},
            {"T04_Gfx_BGR10XR_128", MTLPixelFormatBGR10_XR},
        };
        const RGBA solidCol = {0.80f, 0.40f, 0.20f, 1.0f};
        for (const auto &fc : fmts) {
            id<MTLTexture> tex = make_tex(dev, fc.fmt, 128, 128);
            id<MTLRenderPipelineState> p = make_rps(fSolid, fc.fmt);
            if (!tex || !p) { record(fc.name, false, @"nil tex/rps"); continue; }
            id<MTLCommandBuffer> cb = [q commandBuffer];
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = tex;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            [enc setRenderPipelineState:p];
            [enc setFragmentBytes:&solidCol length:sizeof(solidCol) atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            RGBA px = read_pixel(tex, 64, 64);
            record(fc.name, close4(px, solidCol, 0.05f),
                   [NSString stringWithFormat:@"got=(%.3f,%.3f,%.3f,%.3f) exp=(0.80,0.40,0.20,1.00)", px.r, px.g, px.b, px.a]);
        }

        // ---- T05..T07: Compute UAV Write across BGRA8 / RGBA16F / BGRA10_XR ----
        id<MTLComputePipelineState> cpsWrite = make_cps(fCsWrite);
        id<MTLComputePipelineState> cpsBlur = make_cps(fCsBlur);
        id<MTLComputePipelineState> cpsBar = make_cps(fCsBar);
        id<MTLComputePipelineState> cpsQuad = make_cps(fCsQuad);

        FmtCase csFmts[] = {
            {"T05_CS_Write_BGRA8_128", MTLPixelFormatBGRA8Unorm},
            {"T06_CS_Write_RGBA16F_128", MTLPixelFormatRGBA16Float},
            {"T07_CS_Write_BGRA10XR_128", MTLPixelFormatBGRA10_XR},
        };
        for (const auto &fc : csFmts) {
            id<MTLTexture> tex = make_tex(dev, fc.fmt, 128, 128);
            if (!tex || !cpsWrite) { record(fc.name, false, @"nil tex/cps"); continue; }
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:cpsWrite];
            [ce setTexture:tex atIndex:0];
            [ce setBytes:&solidCol length:sizeof(solidCol) atIndex:0];
            [ce dispatchThreads:MTLSizeMake(128, 128, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            RGBA px = read_pixel(tex, 64, 64);
            record(fc.name, close4(px, solidCol, 0.05f),
                   [NSString stringWithFormat:@"got=(%.3f,%.3f,%.3f,%.3f)", px.r, px.g, px.b, px.a]);
        }

        // ---- T08: Multi-Mip UAV Write + Sample Chain (RGBA16Float 4 mips via TextureView) ----
        {
            id<MTLTexture> mipTex = make_tex(dev, MTLPixelFormatRGBA16Float, 128, 128, 4);
            id<MTLTexture> v0 = [mipTex newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float textureType:MTLTextureType2D levels:NSMakeRange(0, 1) slices:NSMakeRange(0, 1)];
            id<MTLTexture> v1 = [mipTex newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float textureType:MTLTextureType2D levels:NSMakeRange(1, 1) slices:NSMakeRange(0, 1)];
            id<MTLTexture> v2 = [mipTex newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float textureType:MTLTextureType2D levels:NSMakeRange(2, 1) slices:NSMakeRange(0, 1)];
            id<MTLTexture> v3 = [mipTex newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float textureType:MTLTextureType2D levels:NSMakeRange(3, 1) slices:NSMakeRange(0, 1)];
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:cpsWrite];
            [ce setTexture:v0 atIndex:0];
            [ce setBytes:&solidCol length:sizeof(solidCol) atIndex:0];
            [ce dispatchThreads:MTLSizeMake(128, 128, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [ce endEncoding];

            id<MTLTexture> views[4] = {v0, v1, v2, v3};
            NSUInteger dims[4] = {128, 64, 32, 16};
            for (int m = 1; m < 4; ++m) {
                id<MTLComputeCommandEncoder> c2 = [cb computeCommandEncoder];
                [c2 setComputePipelineState:cpsBlur];
                [c2 setTexture:views[m - 1] atIndex:0];
                [c2 setTexture:views[m] atIndex:1];
                [c2 setSamplerState:linSmp atIndex:0];
                [c2 dispatchThreads:MTLSizeMake(dims[m], dims[m], 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [c2 endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            RGBA p0 = read_pixel(mipTex, 64, 64, 0);
            RGBA p1 = read_pixel(mipTex, 32, 32, 1);
            RGBA p2 = read_pixel(mipTex, 16, 16, 2);
            RGBA p3 = read_pixel(mipTex, 8, 8, 3);
            bool ok = close4(p0, solidCol) && close4(p1, solidCol) && close4(p2, solidCol) && close4(p3, solidCol);
            record("T08_CS_MultiMip_View_4Levels", ok,
                   [NSString stringWithFormat:@"m0=(%.2f,%.2f,%.2f) m1=(%.2f,%.2f,%.2f) m2=(%.2f,%.2f,%.2f) m3=(%.2f,%.2f,%.2f)",
                    p0.r, p0.g, p0.b, p1.r, p1.g, p1.b, p2.r, p2.g, p2.b, p3.r, p3.g, p3.b]);
        }

        // ---- T09: Threadgroup Local Memory + Barrier ----
        {
            id<MTLTexture> src = make_tex(dev, MTLPixelFormatRGBA16Float, 128, 128);
            id<MTLTexture> dst = make_tex(dev, MTLPixelFormatRGBA16Float, 128, 128);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:cpsWrite];
            [ce setTexture:src atIndex:0];
            [ce setBytes:&solidCol length:sizeof(solidCol) atIndex:0];
            [ce dispatchThreads:MTLSizeMake(128, 128, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [ce endEncoding];

            id<MTLComputeCommandEncoder> c2 = [cb computeCommandEncoder];
            [c2 setComputePipelineState:cpsBar];
            [c2 setTexture:src atIndex:0];
            [c2 setTexture:dst atIndex:1];
            [c2 dispatchThreads:MTLSizeMake(128, 128, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [c2 endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            RGBA px = read_pixel(dst, 64, 64);
            record("T09_CS_Threadgroup_Bar", close4(px, solidCol),
                   [NSString stringWithFormat:@"got=(%.3f,%.3f,%.3f,%.3f)", px.r, px.g, px.b, px.a]);
        }

        // ---- T10: Quad / SIMD Shuffle ----
        if (cpsQuad) {
            id<MTLBuffer> buf = [dev newBufferWithLength:64 * sizeof(float) * 4 options:MTLResourceStorageModeShared];
            memset(buf.contents, 0, buf.length);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:cpsQuad];
            [ce setBuffer:buf offset:0 atIndex:0];
            [ce dispatchThreads:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const float *p = (const float *)buf.contents;
            RGBA q0 = {p[0], p[1], p[2], p[3]};
            RGBA q5 = {p[20], p[21], p[22], p[23]};
            bool ok = std::fabs(q0.r - 1.0f) < 0.02f && std::fabs(q0.g - 0.1f) < 0.02f && q0.b >= 0.98f &&
                      std::fabs(q5.r - 1.0f) < 0.02f && std::fabs(q5.a - 1.0f) < 0.02f;
            record("T10_CS_QuadSimd_Shuffle", ok,
                   [NSString stringWithFormat:@"t0=(qsum=%.2f,b0=%.2f,ssum=%.2f,qidx=%.0f) t5=(%.2f,%.2f,%.2f,qidx=%.0f)",
                    q0.r, q0.g, q0.b, q0.a, q5.r, q5.g, q5.b, q5.a]);
        }

        // ---- T11..T13: Multi-Pass RenderPass -> Compute Blur -> RenderPass (128 BGRA8, 128 RGBA16F, 1200x2670 VSC+GMEM!) ----
        struct MpCase { const char *name; MTLPixelFormat fmt; NSUInteger w, h; bool useBlit; };
        MpCase mpCases[] = {
            {"T11_MP_RP_CS_RP_BGRA8_128", MTLPixelFormatBGRA8Unorm, 128, 128, false},
            {"T12_MP_RP_CS_RP_RGBA16F_128", MTLPixelFormatRGBA16Float, 128, 128, false},
            {"T13_MP_RP_CS_RP_1200x2670_VSC", MTLPixelFormatBGRA8Unorm, 1200, 2670, false},
            {"T14_MP_RP_BLIT_CS_RP_1200x2670", MTLPixelFormatBGRA8Unorm, 1200, 2670, true},
        };
        for (const auto &mc : mpCases) {
            id<MTLTexture> texA = make_tex(dev, mc.fmt, mc.w, mc.h);
            id<MTLTexture> texCopy = mc.useBlit ? make_tex(dev, mc.fmt, mc.w, mc.h) : nil;
            id<MTLTexture> texB = make_tex(dev, MTLPixelFormatRGBA16Float, mc.w / 2, mc.h / 2);
            id<MTLTexture> texC = make_tex(dev, mc.fmt, mc.w, mc.h);
            id<MTLRenderPipelineState> rpsSolid = make_rps(fSolid, mc.fmt);
            id<MTLRenderPipelineState> rpsSamp = make_rps(fSamp, mc.fmt);
            if (!texA || !texB || !texC || !rpsSolid || !rpsSamp) { record(mc.name, false, @"alloc failed"); continue; }

            id<MTLCommandBuffer> cb = [q commandBuffer];
            // Pass 1: Render solid color to texA
            {
                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = texA;
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
                [enc setRenderPipelineState:rpsSolid];
                [enc setFragmentBytes:&solidCol length:sizeof(solidCol) atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [enc endEncoding];
            }
            if (mc.useBlit) {
                id<MTLBlitCommandEncoder> be = [cb blitCommandEncoder];
                [be copyFromTexture:texA sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0,0,0)
                         sourceSize:MTLSizeMake(mc.w, mc.h, 1)
                          toTexture:texCopy destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0,0,0)];
                [be endEncoding];
            }
            // Pass 2: Compute 3x3 blur -> texB
            {
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:cpsBlur];
                [ce setTexture:(mc.useBlit ? texCopy : texA) atIndex:0];
                [ce setTexture:texB atIndex:1];
                [ce setSamplerState:linSmp atIndex:0];
                [ce dispatchThreads:MTLSizeMake(mc.w / 2, mc.h / 2, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [ce endEncoding];
            }
            // Pass 3: Sample texB -> texC
            {
                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = texC;
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
                [enc setRenderPipelineState:rpsSamp];
                [enc setFragmentTexture:texB atIndex:0];
                [enc setFragmentSamplerState:linSmp atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [enc endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            RGBA pA = read_pixel(texA, mc.w / 2, mc.h / 2);
            RGBA pB = read_pixel(texB, mc.w / 4, mc.h / 4);
            RGBA pC = read_pixel(texC, mc.w / 2, mc.h / 2);
            bool ok = close4(pA, solidCol, 0.05f) && close4(pB, solidCol, 0.05f) && close4(pC, solidCol, 0.05f);
            record(mc.name, ok,
                   [NSString stringWithFormat:@"A=(%.2f,%.2f,%.2f) B=(%.2f,%.2f,%.2f) C=(%.2f,%.2f,%.2f)",
                    pA.r, pA.g, pA.b, pB.r, pB.g, pB.b, pC.r, pC.g, pC.b]);
        }

        // ---- T15 & T16: GMEM fb_fetch ([[color(0)]]) Clear & LoadActionLoad @ 1200x2670 VSC! ----
        {
            const RGBA scale = {0.5f, 1.0f, 2.0f, 1.0f};
            const RGBA exp = {0.40f, 0.40f, 0.40f, 1.0f};
            id<MTLRenderPipelineState> rpsFb = make_rps(fFbMul, MTLPixelFormatBGRA8Unorm);
            id<MTLRenderPipelineState> rpsSol = make_rps(fSolid, MTLPixelFormatBGRA8Unorm);

            // T15: Single pass Clear + fb_fetch @ 128x128
            id<MTLTexture> t1 = make_tex(dev, MTLPixelFormatBGRA8Unorm, 128, 128);
            id<MTLCommandBuffer> cb1 = [q commandBuffer];
            MTLRenderPassDescriptor *rp1 = [MTLRenderPassDescriptor renderPassDescriptor];
            rp1.colorAttachments[0].texture = t1;
            rp1.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp1.colorAttachments[0].clearColor = MTLClearColorMake(0.8, 0.4, 0.2, 1.0);
            rp1.colorAttachments[0].storeAction = MTLStoreActionStore;
            id<MTLRenderCommandEncoder> e1 = [cb1 renderCommandEncoderWithDescriptor:rp1];
            [e1 setRenderPipelineState:rpsFb];
            [e1 setFragmentBytes:&scale length:sizeof(scale) atIndex:0];
            [e1 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [e1 endEncoding];
            [cb1 commit];
            [cb1 waitUntilCompleted];
            RGBA px1 = read_pixel(t1, 64, 64);
            record("T15_FbFetch_Clear_128", close4(px1, exp, 0.05f),
                   [NSString stringWithFormat:@"got=(%.3f,%.3f,%.3f,%.3f) exp=(0.40,0.40,0.40,1.00)", px1.r, px1.g, px1.b, px1.a]);

            // T16: 2-pass LoadActionLoad + fb_fetch @ 1200x2670 VSC+GMEM!
            id<MTLTexture> t2 = make_tex(dev, MTLPixelFormatBGRA8Unorm, 1200, 2670);
            id<MTLCommandBuffer> cb2 = [q commandBuffer];
            {
                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = t2;
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> e = [cb2 renderCommandEncoderWithDescriptor:rp];
                [e setRenderPipelineState:rpsSol];
                [e setFragmentBytes:&solidCol length:sizeof(solidCol) atIndex:0];
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [e endEncoding];
            }
            {
                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = t2;
                rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> e = [cb2 renderCommandEncoderWithDescriptor:rp];
                [e setRenderPipelineState:rpsFb];
                [e setFragmentBytes:&scale length:sizeof(scale) atIndex:0];
                [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [e endEncoding];
            }
            [cb2 commit];
            [cb2 waitUntilCompleted];
            RGBA px2 = read_pixel(t2, 600, 1335);
            record("T16_FbFetch_Load_1200x2670_VSC", close4(px2, exp, 0.05f),
                   [NSString stringWithFormat:@"got=(%.3f,%.3f,%.3f,%.3f) exp=(0.40,0.40,0.40,1.00)", px2.r, px2.g, px2.b, px2.a]);
        }

        // ---- T17: In-Bin Tile Shader + Imageblock (RGBA16Float) ----
        {
            MTLTileRenderPipelineDescriptor *td = [[MTLTileRenderPipelineDescriptor alloc] init];
            td.tileFunction = fTsImg;
            td.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
            td.threadgroupSizeMatchesTileSize = YES;
            NSError *te = nil;
            id<MTLRenderPipelineState> tps = [dev newRenderPipelineStateWithTileDescriptor:td options:0 reflection:nil error:&te];
            id<MTLRenderPipelineState> rpsSol = make_rps(fSolid, MTLPixelFormatRGBA16Float);
            if (!tps || !rpsSol) {
                record("T17_TileShader_Imageblock", false, [NSString stringWithFormat:@"tps err=%@", te]);
            } else {
                id<MTLTexture> tex = make_tex(dev, MTLPixelFormatRGBA16Float, 128, 128);
                id<MTLBuffer> avgBuf = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
                memset(avgBuf.contents, 0, 16);
                id<MTLCommandBuffer> cb = [q commandBuffer];
                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = tex;
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                rp.tileWidth = 16;
                rp.tileHeight = 16;
                rp.imageblockSampleLength = 8;
                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
                [enc setRenderPipelineState:rpsSol];
                [enc setFragmentBytes:&solidCol length:sizeof(solidCol) atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                [enc setRenderPipelineState:tps];
                [enc setTileBuffer:avgBuf offset:0 atIndex:0];
                [enc dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                RGBA px = read_pixel(tex, 64, 64);
                const float *av = (const float *)avgBuf.contents;
                RGBA expPx = {0.40f, 0.40f, 0.40f, 1.0f};
                RGBA gotAv = {av[0], av[1], av[2], av[3]};
                bool ok = close4(px, expPx, 0.05f) && close4(gotAv, solidCol, 0.05f);
                record("T17_TileShader_Imageblock", ok,
                       [NSString stringWithFormat:@"img=(%.2f,%.2f,%.2f,%.2f) avg=(%.2f,%.2f,%.2f,%.2f)",
                        px.r, px.g, px.b, px.a, gotAv.r, gotAv.g, gotAv.b, gotAv.a]);
            }
        }

        // ---- P01..P03: Half-precision (f16) stib.b / isam.f16 / sam.f16 probes ----
        {
            id<MTLComputePipelineState> cpsW16 = make_cps([lib newFunctionWithName:@"cs_write_f16"]);
            id<MTLComputePipelineState> cpsRW16 = make_cps([lib newFunctionWithName:@"cs_read_write_f16"]);
            id<MTLComputePipelineState> cpsSW16 = make_cps([lib newFunctionWithName:@"cs_sample_write_f16"]);
            auto run_w16 = [&](const char *name, MTLPixelFormat fmt, MTLStorageMode sm) {
                id<MTLTexture> tex = make_tex(dev, fmt, 128, 128, 1,
                    MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, sm);
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:cpsW16];
                [ce setTexture:tex atIndex:0];
                [ce setBytes:&solidCol length:sizeof(solidCol) atIndex:0];
                [ce dispatchThreads:MTLSizeMake(128, 128, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [ce endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                RGBA px = (sm == MTLStorageModePrivate) ? read_private_pixel(dev, q, tex, 64, 64) : read_pixel(tex, 64, 64);
                record(name, close4(px, solidCol, 0.04f),
                       [NSString stringWithFormat:@"got=(%.3f,%.3f,%.3f,%.3f)", px.r, px.g, px.b, px.a]);
            };
            if (cpsW16) {
                run_w16("P01_CS_WriteF16_Shared_BGRA8", MTLPixelFormatBGRA8Unorm, MTLStorageModeShared);
                run_w16("P02_CS_WriteF16_Shared_RGBA16F", MTLPixelFormatRGBA16Float, MTLStorageModeShared);
                run_w16("P03_CS_WriteF16_PrivUBWC_BGRA8", MTLPixelFormatBGRA8Unorm, MTLStorageModePrivate);
                run_w16("P04_CS_WriteF16_PrivUBWC_R16F", MTLPixelFormatRGBA16Float, MTLStorageModePrivate);
            }
            if (cpsRW16) {
                id<MTLTexture> src = make_tex(dev, MTLPixelFormatRGBA16Float, 128, 128);
                id<MTLTexture> dst = make_tex(dev, MTLPixelFormatRGBA16Float, 128, 128);
                id<MTLCommandBuffer> cb = [q commandBuffer];
                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = src;
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].clearColor = MTLClearColorMake(0.8, 0.4, 0.2, 1.0);
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                [re endEncoding];
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:cpsRW16];
                [ce setTexture:src atIndex:0];
                [ce setTexture:dst atIndex:1];
                [ce dispatchThreads:MTLSizeMake(128, 128, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [ce endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                RGBA px = read_pixel(dst, 64, 64);
                record("P05_CS_ReadWriteF16_R16F", close4(px, solidCol, 0.04f),
                       [NSString stringWithFormat:@"got=(%.3f,%.3f,%.3f,%.3f)", px.r, px.g, px.b, px.a]);
            }
            // P06 & P07: Full Private UBWC Tile3 pipeline: RP(Draw) -> CS(f16 sample+write Private) -> RP(Sample Private)
            auto run_priv_pipe = [&](const char *name, MTLPixelFormat fmt, NSUInteger W, NSUInteger H) {
                id<MTLRenderPipelineState> rpsSol = make_rps(fSolid, fmt);
                id<MTLRenderPipelineState> rpsSmp = make_rps(fSamp, fmt);
                id<MTLTexture> tA = make_tex(dev, fmt, W, H, 1,
                    MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModePrivate);
                id<MTLTexture> tB = make_tex(dev, fmt, W, H, 1,
                    MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModePrivate);
                id<MTLTexture> tC = make_tex(dev, fmt, W, H, 1,
                    MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, MTLStorageModeShared);
                id<MTLCommandBuffer> cb = [q commandBuffer];
                {
                    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    rp.colorAttachments[0].texture = tA;
                    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                    rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                    id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                    [re setRenderPipelineState:rpsSol];
                    [re setFragmentBytes:&solidCol length:sizeof(solidCol) atIndex:0];
                    [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    [re endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                    [ce setComputePipelineState:cpsSW16];
                    [ce setTexture:tA atIndex:0];
                    [ce setTexture:tB atIndex:1];
                    [ce setSamplerState:linSmp atIndex:0];
                    [ce dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [ce endEncoding];
                }
                {
                    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    rp.colorAttachments[0].texture = tC;
                    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                    rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                    id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                    [re setRenderPipelineState:rpsSmp];
                    [re setFragmentTexture:tB atIndex:0];
                    [re setFragmentSamplerState:linSmp atIndex:0];
                    [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    [re endEncoding];
                }
                [cb commit];
                [cb waitUntilCompleted];
                RGBA pA = read_private_pixel(dev, q, tA, W/2, H/2);
                RGBA pB = read_private_pixel(dev, q, tB, W/2, H/2);
                RGBA pC = read_pixel(tC, W/2, H/2);
                bool ok = close4(pA, solidCol, 0.05f) && close4(pB, solidCol, 0.05f) && close4(pC, solidCol, 0.05f);
                record(name, ok, [NSString stringWithFormat:@"A=(%.2f,%.2f,%.2f) B=(%.2f,%.2f,%.2f) C=(%.2f,%.2f,%.2f)",
                                  pA.r, pA.g, pA.b, pB.r, pB.g, pB.b, pC.r, pC.g, pC.b]);
            };
            if (cpsSW16) {
                run_priv_pipe("P06_PrivUBWC_RP_CSF16_RP_BGRA8", MTLPixelFormatBGRA8Unorm, 128, 128);
                run_priv_pipe("P07_PrivUBWC_RP_CSF16_RP_R16F", MTLPixelFormatRGBA16Float, 128, 128);
                run_priv_pipe("P08_PrivUBWC_1200x2670_VSC", MTLPixelFormatBGRA8Unorm, 1200, 2670);
            }
        }

        // ---- P09 & P10: Tile Shader Raw Hex Dump (f16) + Float32 Tile Shader ----
        {
            id<MTLFunction> fRaw = [lib newFunctionWithName:@"ts_imageblock_raw_dbg"];
            id<MTLFunction> fF32 = [lib newFunctionWithName:@"ts_imageblock_f32"];
            if (fRaw) {
                MTLTileRenderPipelineDescriptor *td = [[MTLTileRenderPipelineDescriptor alloc] init];
                td.tileFunction = fRaw;
                td.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
                td.threadgroupSizeMatchesTileSize = YES;
                NSError *te = nil;
                id<MTLRenderPipelineState> tps = [dev newRenderPipelineStateWithTileDescriptor:td options:0 reflection:nil error:&te];
                id<MTLRenderPipelineState> rpsSol = make_rps(fSolid, MTLPixelFormatRGBA16Float);
                if (tps && rpsSol) {
                    id<MTLTexture> tex = make_tex(dev, MTLPixelFormatRGBA16Float, 128, 128);
                    id<MTLBuffer> dbg = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
                    memset(dbg.contents, 0x5A, 64);
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    rp.colorAttachments[0].texture = tex;
                    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                    rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                    rp.tileWidth = 16; rp.tileHeight = 16; rp.imageblockSampleLength = 8;
                    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
                    [enc setRenderPipelineState:rpsSol];
                    [enc setFragmentBytes:&solidCol length:sizeof(solidCol) atIndex:0];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    [enc setRenderPipelineState:tps];
                    [enc setTileBuffer:dbg offset:0 atIndex:0];
                    [enc dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    RGBA px0 = read_pixel(tex, 0, 0);
                    RGBA px64 = read_pixel(tex, 64, 64);
                    const uint32_t *d = (const uint32_t *)dbg.contents;
                    RGBA expW = {0.25f, 0.50f, 0.75f, 1.0f};
                    record("P09_Tile_RawDbg_F16", close4(px64, expW, 0.05f),
                           [NSString stringWithFormat:@"p0=(%.2f,%.2f,%.2f) p64=(%.2f,%.2f,%.2f) d0=%08x d1=%08x tg=%ux%u id=%u,%u m=%08x f=%08x",
                            px0.r, px0.g, px0.b, px64.r, px64.g, px64.b, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]);
                }
            }
            if (fF32) {
                MTLTileRenderPipelineDescriptor *td = [[MTLTileRenderPipelineDescriptor alloc] init];
                td.tileFunction = fF32;
                td.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
                td.threadgroupSizeMatchesTileSize = YES;
                NSError *te = nil;
                id<MTLRenderPipelineState> tps = [dev newRenderPipelineStateWithTileDescriptor:td options:0 reflection:nil error:&te];
                id<MTLRenderPipelineState> rpsSol = make_rps(fSolid, MTLPixelFormatBGRA8Unorm);
                if (tps && rpsSol) {
                    id<MTLTexture> tex = make_tex(dev, MTLPixelFormatBGRA8Unorm, 128, 128);
                    id<MTLBuffer> outBuf = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
                    memset(outBuf.contents, 0, 16);
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    rp.colorAttachments[0].texture = tex;
                    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                    rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                    rp.tileWidth = 16; rp.tileHeight = 16; rp.imageblockSampleLength = 16;
                    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
                    [enc setRenderPipelineState:rpsSol];
                    [enc setFragmentBytes:&solidCol length:sizeof(solidCol) atIndex:0];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    [enc setRenderPipelineState:tps];
                    [enc setTileBuffer:outBuf offset:0 atIndex:0];
                    [enc dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    RGBA px0 = read_pixel(tex, 0, 0);
                    RGBA px64 = read_pixel(tex, 64, 64);
                    const float *s = (const float *)outBuf.contents;
                    RGBA expPx = {0.40f, 0.40f, 0.40f, 1.0f};
                    record("P10_Tile_F32_BGRA8", close4(px64, expPx, 0.05f),
                           [NSString stringWithFormat:@"p0=(%.2f,%.2f,%.2f) p64=(%.2f,%.2f,%.2f) read=(%.2f,%.2f,%.2f,%.2f)",
                            px0.r, px0.g, px0.b, px64.r, px64.g, px64.b, s[0], s[1], s[2], s[3]]);
                }
            }
        }

        // ---- Q01..Q05: DRAM ldib.b (f16/f32), stl.u16/ldl.u16, and Tile DRAM UAV vs GMEM ----
        {
            // Q01: DRAM ldib.b.f16 (Shared Linear + Private UBWC)
            id<MTLComputePipelineState> cpsLd16 = make_cps([lib newFunctionWithName:@"cs_ldib_dram_f16"]);
            if (cpsLd16) {
                for (int isPriv = 0; isPriv < 2; ++isPriv) {
                    MTLStorageMode sm = isPriv ? MTLStorageModePrivate : MTLStorageModeShared;
                    id<MTLTexture> tex = make_tex(dev, MTLPixelFormatRGBA16Float, 128, 128, 1,
                        MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite, sm);
                    id<MTLBuffer> dbg = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
                    memset(dbg.contents, 0x5A, 16);
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    rp.colorAttachments[0].texture = tex;
                    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.8, 0.4, 0.2, 1.0);
                    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                    id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                    [re endEncoding];
                    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                    [ce setComputePipelineState:cpsLd16];
                    [ce setTexture:tex atIndex:0];
                    [ce setBuffer:dbg offset:0 atIndex:0];
                    [ce dispatchThreads:MTLSizeMake(128, 128, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [ce endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    RGBA px = isPriv ? read_private_pixel(dev, q, tex, 64, 64) : read_pixel(tex, 64, 64);
                    const uint32_t *d = (const uint32_t *)dbg.contents;
                    RGBA expPx = {0.40f, 0.40f, 0.40f, 1.0f};
                    record(isPriv ? "Q01b_LDIB_DRAM_F16_PrivUBWC" : "Q01a_LDIB_DRAM_F16_Shared",
                           close4(px, expPx, 0.05f),
                           [NSString stringWithFormat:@"out=(%.2f,%.2f,%.2f,%.2f) raw=%08x_%08x",
                            px.r, px.g, px.b, px.a, d[0], d[1]]);
                }
            }
            // Q02: DRAM ldib.b.f32 (Shared Linear BGRA8)
            id<MTLComputePipelineState> cpsLd32 = make_cps([lib newFunctionWithName:@"cs_ldib_dram_f32"]);
            if (cpsLd32) {
                id<MTLTexture> tex = make_tex(dev, MTLPixelFormatBGRA8Unorm, 128, 128);
                id<MTLBuffer> dbg = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
                memset(dbg.contents, 0, 16);
                id<MTLCommandBuffer> cb = [q commandBuffer];
                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = tex;
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].clearColor = MTLClearColorMake(0.8, 0.4, 0.2, 1.0);
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                [re endEncoding];
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:cpsLd32];
                [ce setTexture:tex atIndex:0];
                [ce setBuffer:dbg offset:0 atIndex:0];
                [ce dispatchThreads:MTLSizeMake(128, 128, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [ce endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                RGBA px = read_pixel(tex, 64, 64);
                const float *f = (const float *)dbg.contents;
                RGBA expPx = {0.40f, 0.40f, 0.40f, 1.0f};
                record("Q02_LDIB_DRAM_F32_BGRA8", close4(px, expPx, 0.05f),
                       [NSString stringWithFormat:@"out=(%.2f,%.2f,%.2f) rd=(%.2f,%.2f,%.2f,%.2f)",
                        px.r, px.g, px.b, f[0], f[1], f[2], f[3]]);
            }
            // Q03: stl.u16 + bar + ldl.u16
            id<MTLComputePipelineState> cpsU16 = make_cps([lib newFunctionWithName:@"cs_stl_ldl_u16"]);
            if (cpsU16) {
                id<MTLTexture> src = make_tex(dev, MTLPixelFormatRGBA16Float, 128, 128);
                id<MTLTexture> dst = make_tex(dev, MTLPixelFormatRGBA16Float, 128, 128);
                id<MTLCommandBuffer> cb = [q commandBuffer];
                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = src;
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].clearColor = MTLClearColorMake(0.8, 0.4, 0.2, 1.0);
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                [re endEncoding];
                id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                [ce setComputePipelineState:cpsU16];
                [ce setTexture:src atIndex:0];
                [ce setTexture:dst atIndex:1];
                [ce dispatchThreads:MTLSizeMake(128, 128, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [ce endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                RGBA px = read_pixel(dst, 64, 64);
                record("Q03_CS_STL_LDL_U16", close4(px, solidCol, 0.05f),
                       [NSString stringWithFormat:@"got=(%.3f,%.3f,%.3f,%.3f)", px.r, px.g, px.b, px.a]);
            }
            // Q04: Tile Shader writing to DRAM texture (u#8) vs GMEM (u#0)
            id<MTLFunction> fTDram = [lib newFunctionWithName:@"ts_dram_write_test"];
            if (fTDram) {
                MTLTileRenderPipelineDescriptor *td = [[MTLTileRenderPipelineDescriptor alloc] init];
                td.tileFunction = fTDram;
                td.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
                td.threadgroupSizeMatchesTileSize = YES;
                NSError *te = nil;
                id<MTLRenderPipelineState> tps = [dev newRenderPipelineStateWithTileDescriptor:td options:0 reflection:nil error:&te];
                if (tps) {
                    id<MTLTexture> rt = make_tex(dev, MTLPixelFormatBGRA8Unorm, 128, 128);
                    id<MTLTexture> dramOut = make_tex(dev, MTLPixelFormatBGRA8Unorm, 128, 128);
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    rp.colorAttachments[0].texture = rt;
                    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.8, 0.4, 0.2, 1.0);
                    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                    rp.tileWidth = 16; rp.tileHeight = 16;
                    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
                    [enc setRenderPipelineState:tps];
                    [enc setTileTexture:dramOut atIndex:0];
                    [enc dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    RGBA px = read_pixel(dramOut, 64, 64);
                    RGBA expW = {0.25f, 0.50f, 0.75f, 1.0f};
                    record("Q04_Tile_WriteDRAM_U8", close4(px, expW, 0.05f),
                           [NSString stringWithFormat:@"dramOut=(%.2f,%.2f,%.2f,%.2f)", px.r, px.g, px.b, px.a]);
                }
            }
            // Q05: Tile Shader writing constant to GMEM after Clear-only (no draw!)
            id<MTLFunction> fTClr = [lib newFunctionWithName:@"ts_imageblock_clear_write"];
            if (fTClr) {
                MTLTileRenderPipelineDescriptor *td = [[MTLTileRenderPipelineDescriptor alloc] init];
                td.tileFunction = fTClr;
                td.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
                td.threadgroupSizeMatchesTileSize = YES;
                NSError *te = nil;
                id<MTLRenderPipelineState> tps = [dev newRenderPipelineStateWithTileDescriptor:td options:0 reflection:nil error:&te];
                if (tps) {
                    id<MTLTexture> rt = make_tex(dev, MTLPixelFormatBGRA8Unorm, 128, 128);
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    rp.colorAttachments[0].texture = rt;
                    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.8, 0.4, 0.2, 1.0);
                    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                    rp.tileWidth = 16; rp.tileHeight = 16;
                    id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
                    [enc setRenderPipelineState:tps];
                    [enc dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    RGBA px = read_pixel(rt, 64, 64);
                    RGBA expW = {0.25f, 0.50f, 0.75f, 1.0f};
                    record("Q05_Tile_ClearOnly_WriteGMEM", close4(px, expW, 0.05f),
                           [NSString stringWithFormat:@"rt=(%.2f,%.2f,%.2f,%.2f)", px.r, px.g, px.b, px.a]);
                }
            }
        }

        // ---- T18..P12: REAL iOS 27 QuartzCore.framework/default.metallib on Real Adreno 750! ----
        {
            NSURL *qcURL = [NSURL fileURLWithPath:@"/System/Library/Frameworks/QuartzCore.framework/default.metallib"];
            NSError *qerr = nil;
            id<MTLLibrary> qcLib = [dev newLibraryWithURL:qcURL error:&qerr];
            if (!qcLib) {
                record("T18_Load_QuartzCore_Metallib", false, [NSString stringWithFormat:@"%@", qerr]);
            } else {
                record("T18_Load_QuartzCore_Metallib", true,
                       [NSString stringWithFormat:@"loaded %lu functions", (unsigned long)qcLib.functionNames.count]);

                // P11: Real QC compute_simd_blur_5 with EXACT struct layout + buffer(1) half[5] weights!
                id<MTLFunction> fSimd = [qcLib newFunctionWithName:@"compute_simd_blur_5"];
                if (fSimd) {
                    id<MTLComputePipelineState> cps = make_cps(fSimd);
                    if (!cps) {
                        record("P11_QC_compute_simd_blur_5", false, @"cps nil");
                    } else {
                        id<MTLTexture> src = make_tex(dev, MTLPixelFormatRGBA16Float, 128, 128);
                        id<MTLTexture> dst = make_tex(dev, MTLPixelFormatRGBA16Float, 128, 128);
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                        rp.colorAttachments[0].texture = src;
                        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.8, 0.4, 0.2, 1.0);
                        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                        [re endEncoding];
                        // Exact SnapIR layout of compute_simd_blur_5 buffer(0):
                        // off0: u16 src_x0, u16 src_y0; off4: pad; off8: u16 step_x, u16 step_y;
                        // off12: u16 tile_x, u16 tile_y; off16: u16 is_vert; off18: f16 scale (0x3c00 = 1.0h)
                        uint16_t b0[16] = {0, 0, 0, 0, 32, 0, 32, 32, 0, 0x3c00, 0, 0, 0, 0, 0, 0};
                        // buffer(1): half weights[5] = {0.2, 0.2, 0.2, 0.2, 0.2} (0x3266)
                        uint16_t b1[8] = {0x3266, 0x3266, 0x3266, 0x3266, 0x3266, 0, 0, 0};
                        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                        [ce setComputePipelineState:cps];
                        [ce setTexture:src atIndex:0];
                        [ce setTexture:dst atIndex:1];
                        [ce setSamplerState:linSmp atIndex:0];
                        [ce setBytes:b0 length:sizeof(b0) atIndex:0];
                        [ce setBytes:b1 length:sizeof(b1) atIndex:1];
                        [ce dispatchThreadgroups:MTLSizeMake(4, 4, 1) threadsPerThreadgroup:MTLSizeMake(32, 32, 1)];
                        [ce endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        RGBA px = read_pixel(dst, 64, 64);
                        record("P11_QC_compute_simd_blur_5", close4(px, solidCol, 0.08f),
                               [NSString stringWithFormat:@"got=(%.3f,%.3f,%.3f,%.3f)", px.r, px.g, px.b, px.a]);
                    }
                }

                // P12: Real QC tile_average_luma on 128x128 BGRA8 solid (0.8, 0.4, 0.2, 1.0)!
                id<MTLFunction> fLuma = [qcLib newFunctionWithName:@"tile_average_luma"];
                if (fLuma) {
                    MTLTileRenderPipelineDescriptor *td = [[MTLTileRenderPipelineDescriptor alloc] init];
                    td.tileFunction = fLuma;
                    td.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
                    td.threadgroupSizeMatchesTileSize = NO;
                    NSError *te = nil;
                    id<MTLRenderPipelineState> tps = [dev newRenderPipelineStateWithTileDescriptor:td options:0 reflection:nil error:&te];
                    id<MTLRenderPipelineState> rpsSol = make_rps(fSolid, MTLPixelFormatBGRA8Unorm);
                    if (!tps || !rpsSol) {
                        record("P12_QC_tile_average_luma", false, [NSString stringWithFormat:@"tps err=%@", te]);
                    } else {
                        id<MTLTexture> tex = make_tex(dev, MTLPixelFormatBGRA8Unorm, 128, 128);
                        id<MTLBuffer> lumaOut = [dev newBufferWithLength:2048 options:MTLResourceStorageModeShared];
                        memset(lumaOut.contents, 0, 2048);
                        uint16_t lumaArgs[8] = {128, 128, 4, 0, 0, 0, 0, 0};
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                        rp.colorAttachments[0].texture = tex;
                        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                        rp.tileWidth = 32; rp.tileHeight = 32;
                        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
                        RGBA redCol = {1.0f, 0.0f, 0.0f, 1.0f};
                        [enc setRenderPipelineState:rpsSol];
                        [enc setFragmentBytes:&redCol length:sizeof(redCol) atIndex:0];
                        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        [enc setRenderPipelineState:tps];
                        [enc setTileBytes:lumaArgs length:sizeof(lumaArgs) atIndex:0];
                        [enc setTileBuffer:lumaOut offset:0 atIndex:2];
                        [enc dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        const float *lo = (const float *)lumaOut.contents;
                        // Pure red (1,0,0) luma = 0.2126*128=27.2 (BT.709) or 0.299*128=38.3 (BT.601);
                        // stale Q05 (0.25,0.50,0.75) produces 59.75 -> catches stale disjoint GMEM!
                        bool ok = std::isfinite(lo[0]) && lo[0] > 18.0f && lo[0] < 45.0f &&
                                  std::isfinite(lo[1]) && lo[1] > 100.0f;
                        record("P12_QC_tile_average_luma", ok,
                               [NSString stringWithFormat:@"s0=(l=%.2f,a=%.2f) s1=(%.2f,%.2f) t1=(%.2f,%.2f)",
                                lo[0], lo[1], lo[2], lo[3], lo[16], lo[17]]);
                    }
                }

                // P13: Real QC tile_downsample_4 reading GMEM orange (0.8,0.4,0.2,1.0) -> 32x32 output texture!
                id<MTLFunction> fTds4 = [qcLib newFunctionWithName:@"tile_downsample_4"];
                if (fTds4) {
                    MTLTileRenderPipelineDescriptor *td = [[MTLTileRenderPipelineDescriptor alloc] init];
                    td.tileFunction = fTds4;
                    td.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
                    td.threadgroupSizeMatchesTileSize = NO;
                    NSError *te = nil;
                    id<MTLRenderPipelineState> tps = [dev newRenderPipelineStateWithTileDescriptor:td options:0 reflection:nil error:&te];
                    id<MTLRenderPipelineState> rpsSol = make_rps(fSolid, MTLPixelFormatBGRA8Unorm);
                    if (!tps || !rpsSol) {
                        record("P13_QC_tile_downsample_4", false, [NSString stringWithFormat:@"tps err=%@", te]);
                    } else {
                        id<MTLTexture> rt = make_tex(dev, MTLPixelFormatBGRA8Unorm, 128, 128);
                        id<MTLTexture> dst = make_tex(dev, MTLPixelFormatBGRA8Unorm, 32, 32);
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        {
                            MTLRenderPassDescriptor *rp0 = [MTLRenderPassDescriptor renderPassDescriptor];
                            rp0.colorAttachments[0].texture = dst;
                            rp0.colorAttachments[0].loadAction = MTLLoadActionClear;
                            rp0.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
                            rp0.colorAttachments[0].storeAction = MTLStoreActionStore;
                            [[cb renderCommandEncoderWithDescriptor:rp0] endEncoding];
                        }
                        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                        rp.colorAttachments[0].texture = rt;
                        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                        rp.tileWidth = 32; rp.tileHeight = 32;
                        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
                        RGBA col = {0.8f, 0.4f, 0.2f, 1.0f};
                        [enc setRenderPipelineState:rpsSol];
                        [enc setFragmentBytes:&col length:sizeof(col) atIndex:0];
                        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        [enc setRenderPipelineState:tps];
                        uint16_t edr_scale = 0x3c00; // 1.0h (required by QuartzCore tile_downsample_4 arg(6))
                        uint16_t offset[2] = {0, 0}; // output tile offset (arg(9))
                        [enc setTileBytes:&edr_scale length:sizeof(edr_scale) atIndex:6];
                        [enc setTileBytes:offset length:sizeof(offset) atIndex:9];
                        [enc setTileTexture:dst atIndex:0];
                        [enc dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        RGBA px = read_pixel(dst, 16, 16);
                        bool ok = fabsf(px.r - 0.8f) < 0.08f && fabsf(px.g - 0.4f) < 0.08f &&
                                  fabsf(px.b - 0.2f) < 0.08f && fabsf(px.a - 1.0f) < 0.08f;
                        record("P13_QC_tile_downsample_4", ok,
                               [NSString stringWithFormat:@"got=(%.3f,%.3f,%.3f,%.3f)", px.r, px.g, px.b, px.a]);
                    }
                }

                // ---- R01..R08: Real QuartzCore Blur & Glass Pipeline on Real Adreno 750! ----
                auto f32_to_f16 = [](float v) -> uint16_t {
                    __fp16 h = (__fp16)v;
                    uint16_t u = 0; memcpy(&u, &h, 2); return u;
                };
                auto make_blur_ubo = [&](uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh,
                                         uint32_t lx, uint32_t ly, uint32_t blend_fn) {
                    std::vector<uint8_t> buf(192, 0u);
                    for (int i = 0; i < 8; ++i) {
                        float ox = (float)i + 0.5f, oy = 0.0f;
                        memcpy(buf.data() + i * 8, &ox, 4);
                        memcpy(buf.data() + i * 8 + 4, &oy, 4);
                    }
                    const float ws[8] = {0.20f, 0.15f, 0.08f, 0.05f, 0.02f, 0.0f, 0.0f, 0.0f};
                    memcpy(buf.data() + 64, ws, 32);
                    const int32_t bounds[4] = {0, 0, (int32_t)dw, (int32_t)dh};
                    memcpy(buf.data() + 96, bounds, 16);
                    const uint16_t gs[2] = {(uint16_t)lx, (uint16_t)ly};
                    memcpy(buf.data() + 112, gs, 4);
                    const uint16_t hdiv = f32_to_f16(0.0f), hedr = f32_to_f16(1.0f);
                    memcpy(buf.data() + 116, &hdiv, 2);
                    memcpy(buf.data() + 118, &hedr, 2);
                    const float sc[2] = {1.0f / (float)dw, 1.0f / (float)dh};
                    const float off[2] = {0.0f, 0.0f};
                    const float tmat[4] = {1.0f, 1.0f, 0.0f, 0.0f};
                    const float ssz[2] = {(float)sw, (float)sh};
                    memcpy(buf.data() + 120, sc, 8);
                    memcpy(buf.data() + 128, off, 8);
                    memcpy(buf.data() + 144, tmat, 16);
                    memcpy(buf.data() + 160, ssz, 8);
                    buf[176] = 1u;
                    memcpy(buf.data() + 180, &blend_fn, 4);
                    return buf;
                };
                auto run_qc_blur_tg = [&](const char *label, NSString *kname, uint32_t sw, uint32_t sh,
                                          uint32_t dw, uint32_t dh, uint32_t tgW, uint32_t tgH, bool preinit) {
                    id<MTLFunction> fn = [qcLib newFunctionWithName:kname];
                    id<MTLComputePipelineState> cps = fn ? make_cps(fn) : nil;
                    if (!cps) { record(label, false, @"cps nil"); return; }
                    id<MTLTexture> src = make_tex(dev, MTLPixelFormatBGRA8Unorm, sw, sh);
                    id<MTLTexture> dst = make_tex(dev, MTLPixelFormatBGRA8Unorm, dw, dh);
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    {
                        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                        rp.colorAttachments[0].texture = src;
                        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.8, 0.4, 0.2, 1.0);
                        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                        [re endEncoding];
                    }
                    if (preinit) {
                        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                        rp.colorAttachments[0].texture = dst;
                        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
                        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                        [re endEncoding];
                    }
                    auto ubo = make_blur_ubo(sw, sh, dw, dh, tgW, tgH, 63u);
                    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                    [ce setComputePipelineState:cps];
                    [ce setTexture:src atIndex:0];
                    [ce setTexture:dst atIndex:1];
                    [ce setSamplerState:linSmp atIndex:0];
                    [ce setBytes:ubo.data() length:ubo.size() atIndex:0];
                    [ce setImageblockWidth:tgW height:tgH];
                    [ce dispatchThreadgroups:MTLSizeMake((dw + tgW - 1) / tgW, (dh + tgH - 1) / tgH, 1)
                       threadsPerThreadgroup:MTLSizeMake(tgW, tgH, 1)];
                    [ce endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    RGBA px = read_pixel(dst, dw / 2, dh / 2);
                    bool nonBlack = (px.r > 0.2f && px.g > 0.1f && px.a > 0.5f);
                    record(label, nonBlack,
                           [NSString stringWithFormat:@"got=(%.3f,%.3f,%.3f,%.3f) maxTG=%lu",
                            px.r, px.g, px.b, px.a, (unsigned long)cps.maxTotalThreadsPerThreadgroup]);
                };
                auto run_qc_blur = [&](const char *label, NSString *kname, uint32_t sw, uint32_t sh,
                                       uint32_t dw, uint32_t dh, bool preinit) {
                    run_qc_blur_tg(label, kname, sw, sh, dw, dh, 8, 8, preinit);
                };
                run_qc_blur("R01_QC_blur_copy_compute",     @"blur_copy_compute",            32, 32, 32, 32, false);
                run_qc_blur("R02_QC_downsample_8_compute",  @"downsample_8_compute",         64, 64,  8,  8, true);
                run_qc_blur_tg("R02b_QC_downsample_8_1024", @"downsample_8_compute",        256, 256, 32, 32, 32, 32, true);
                run_qc_blur("R03_QC_narrow_blur_23",        @"narrow_blur_23_compute",       32, 32, 32, 32, false);
                run_qc_blur("R04_QC_narrow_blur_23_final",  @"narrow_blur_23_compute_final", 32, 32, 32, 32, true);
                run_qc_blur_tg("R04b_QC_narrow_blur_27_1024", @"narrow_blur_27_compute_final", 64, 64, 64, 64, 32, 32, true);

                // R05 / R05b / R05c: Real QC backdrop_capture_compute_tile_{lph,lpf} at 16x16 & 32x32=1024!
                auto run_qc_backdrop_capture = [&](const char *label, NSString *kname, uint32_t tgW, uint32_t tgH) {
                    id<MTLFunction> fRaw = [qcLib newFunctionWithName:kname];
                    if (!fRaw) { record(label, false, @"fn nil"); return; }
                    MTLFunctionConstantValues *fcv = [[MTLFunctionConstantValues alloc] init];
                    NSDictionary<NSString *, MTLFunctionConstant *> *dict = fRaw.functionConstantsDictionary;
                    std::pair<uint32_t, uint32_t> fcs[] = {
                        {15,1},{28,2},{29,63},{32,1},{35,1},{51,1},{53,1},{68,1},{69,0},{70,0}
                    };
                    for (NSString *k in dict) {
                        MTLFunctionConstant *fc = dict[k];
                        uint32_t val = 0;
                        for (auto &kv : fcs) if (kv.first == fc.index) val = kv.second;
                        if (fc.type == MTLDataTypeBool) { bool b = val != 0; [fcv setConstantValue:&b type:MTLDataTypeBool atIndex:fc.index]; }
                        else if (fc.type == MTLDataTypeUInt) { [fcv setConstantValue:&val type:MTLDataTypeUInt atIndex:fc.index]; }
                        else if (fc.type == MTLDataTypeInt) { int32_t iv = (int32_t)val; [fcv setConstantValue:&iv type:MTLDataTypeInt atIndex:fc.index]; }
                        else if (fc.type == MTLDataTypeUShort) { uint16_t sv = (uint16_t)val; [fcv setConstantValue:&sv type:MTLDataTypeUShort atIndex:fc.index]; }
                        else if (fc.type == MTLDataTypeUChar) { uint8_t cv = (uint8_t)val; [fcv setConstantValue:&cv type:MTLDataTypeUChar atIndex:fc.index]; }
                    }
                    NSError *fe = nil;
                    id<MTLFunction> fSpec = [qcLib newFunctionWithName:kname constantValues:fcv error:&fe];
                    id<MTLComputePipelineState> cps = fSpec ? make_cps(fSpec) : nil;
                    if (!cps) {
                        record(label, false, [NSString stringWithFormat:@"spec/cps err=%@ fc=%lu", fe, (unsigned long)dict.count]);
                        return;
                    }
                    const uint32_t sz = std::max<uint32_t>(32u, tgW);
                    id<MTLTexture> src = make_tex(dev, MTLPixelFormatBGRA8Unorm, sz, sz);
                    id<MTLTexture> dst = make_tex(dev, MTLPixelFormatBGRA8Unorm, sz, sz);
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    for (id<MTLTexture> t in @[src, dst]) {
                        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                        rp.colorAttachments[0].texture = t;
                        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                        rp.colorAttachments[0].clearColor = (t == src) ? MTLClearColorMake(0.8, 0.4, 0.2, 1.0) : MTLClearColorMake(0, 0, 0, 0);
                        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                        [[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
                    }
                    std::vector<uint8_t> pb(256, 0u);
                    uint32_t hdr[4] = {0, 0, 1, 0}; memcpy(pb.data(), hdr, 16);
                    uint32_t r32[20]{}; r32[8]=0; r32[9]=0; r32[10]=sz; r32[11]=sz;
                    float f1=1.0f, f05=0.5f; memcpy(&r32[0], &f1, 4); memcpy(&r32[1], &f05, 4);
                    memcpy(pb.data() + 16, r32, 80);
                    std::vector<uint8_t> ub(512, 0u);
                    float *uf = (float *)ub.data();
                    for (int i = 0; i < 128; ++i) uf[i] = 0.25f + 0.05f * (i % 7);
                    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                    [ce setComputePipelineState:cps];
                    for (int i = 0; i < 12; ++i) {
                        [ce setTexture:(i == 1 ? dst : src) atIndex:i];
                        [ce setSamplerState:linSmp atIndex:i];
                    }
                    [ce setBytes:pb.data() length:pb.size() atIndex:0];
                    [ce setBytes:ub.data() length:ub.size() atIndex:2];
                    [ce setImageblockWidth:tgW height:tgH];
                    [ce dispatchThreadgroups:MTLSizeMake(sz / tgW, sz / tgH, 1)
                       threadsPerThreadgroup:MTLSizeMake(tgW, tgH, 1)];
                    [ce endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    RGBA px = read_pixel(dst, 8, 8);
                    bool nonBlack = (px.r > 0.05f || px.g > 0.05f || px.b > 0.05f || px.a > 0.05f) && (dict.count > 0);
                    record(label, nonBlack,
                           [NSString stringWithFormat:@"got(8,8)=(%.3f,%.3f,%.3f,%.3f) fc=%lu maxTG=%lu",
                            px.r, px.g, px.b, px.a, (unsigned long)dict.count, (unsigned long)cps.maxTotalThreadsPerThreadgroup]);
                };
                run_qc_backdrop_capture("R05_QC_backdrop_capture_lph",      @"backdrop_capture_compute_tile_lph", 16, 16);
                run_qc_backdrop_capture("R05b_QC_backdrop_capture_lph_1024",@"backdrop_capture_compute_tile_lph", 32, 32);
                run_qc_backdrop_capture("R05c_QC_backdrop_capture_lpf_1024",@"backdrop_capture_compute_tile_lpf", 32, 32);

                // R06: Custom Fragment UAV write (tests SP_GFX_UAV_BASE / CP_LOAD_STATE6 SB6_IBO=0xe!)
                {
                    id<MTLFunction> fUav = [lib newFunctionWithName:@"fs_uav_write"];
                    id<MTLRenderPipelineState> rpsUav = fUav ? make_rps(fUav, MTLPixelFormatBGRA8Unorm) : nil;
                    if (!rpsUav) {
                        record("R06_Frag_UAV_Write_BGRA8", false, @"rpsUav nil");
                    } else {
                        id<MTLTexture> rt = make_tex(dev, MTLPixelFormatBGRA8Unorm, 128, 128);
                        id<MTLTexture> uavOut = make_tex(dev, MTLPixelFormatBGRA8Unorm, 128, 128);
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                        rp.colorAttachments[0].texture = rt;
                        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.8, 0.4, 0.2, 1.0);
                        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                        [re setRenderPipelineState:rpsUav];
                        [re setFragmentTexture:uavOut atIndex:0];
                        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        [re endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        RGBA px = read_pixel(uavOut, 64, 64);
                        record("R06_Frag_UAV_Write_BGRA8", close4(px, solidCol, 0.05f),
                               [NSString stringWithFormat:@"uavOut=(%.3f,%.3f,%.3f,%.3f)", px.r, px.g, px.b, px.a]);
                    }
                }

                // ---- S01..S11: Isolate EXACT cause of Black UIVisualEffectView & GMEM Tile Bug! ----
                {
                    id<MTLFunction> fVoidU0 = [lib newFunctionWithName:@"fs_void_uav_u0"];
                    id<MTLFunction> fVoidU3 = [lib newFunctionWithName:@"fs_void_uav_u3"];
                    id<MTLRenderPipelineState> rpsVoidU0 = fVoidU0 ? make_rps(fVoidU0, MTLPixelFormatBGRA8Unorm) : nil;
                    id<MTLRenderPipelineState> rpsVoidU3 = fVoidU3 ? make_rps(fVoidU3, MTLPixelFormatBGRA8Unorm) : nil;
                    id<MTLRenderPipelineState> rpsSolB = make_rps(fSolid, MTLPixelFormatBGRA8Unorm);
                    id<MTLRenderPipelineState> rpsFbB = make_rps(fFbMul, MTLPixelFormatBGRA8Unorm);

                    auto run_void_uav = [&](const char *name, id<MTLRenderPipelineState> rps,
                                            NSUInteger w, NSUInteger h, NSUInteger uSlot, bool privDst) {
                        if (!rps || !rpsSolB) { record(name, false, @"rps nil"); return; }
                        id<MTLTexture> rt = make_tex(dev, MTLPixelFormatBGRA8Unorm, w, h);
                        id<MTLTexture> dst = make_tex(dev, MTLPixelFormatBGRA8Unorm, w, h, 1,
                                                      MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                                                      privDst ? MTLStorageModePrivate : MTLStorageModeShared);
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        // Clear dst to 0 first
                        {
                            MTLRenderPassDescriptor *rp0 = [MTLRenderPassDescriptor renderPassDescriptor];
                            rp0.colorAttachments[0].texture = dst;
                            rp0.colorAttachments[0].loadAction = MTLLoadActionClear;
                            rp0.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
                            rp0.colorAttachments[0].storeAction = MTLStoreActionStore;
                            [[cb renderCommandEncoderWithDescriptor:rp0] endEncoding];
                        }
                        // Render solidCol into rt, then run void UAV FS in SAME pass (mirrors backboardd SF/d7!)
                        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                        rp.colorAttachments[0].texture = rt;
                        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                        [re setRenderPipelineState:rpsSolB];
                        [re setFragmentBytes:&solidCol length:sizeof(solidCol) atIndex:0];
                        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        [re setRenderPipelineState:rps];
                        [re setFragmentTexture:dst atIndex:uSlot];
                        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        [re endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        RGBA px = privDst ? read_private_pixel(dev, q, dst, w / 2, h / 2) : read_pixel(dst, w / 2, h / 2);
                        record(name, close4(px, solidCol, 0.05f),
                               [NSString stringWithFormat:@"dst=(%.3f,%.3f,%.3f,%.3f)", px.r, px.g, px.b, px.a]);
                    };
                    run_void_uav("S01_Frag_Void_UAV_U0_GMEM",     rpsVoidU0, 128, 128, 0, false);
                    run_void_uav("S02_Frag_Void_UAV_U3_GMEM",     rpsVoidU3, 128, 128, 3, false);
                    run_void_uav("S03_Frag_Void_UAV_U3_Sysmem",   rpsVoidU3, 1200, 2670, 3, false);
                    run_void_uav("S04_Frag_Void_UAV_U3_PrivUBWC", rpsVoidU3, 1200, 2670, 3, true);

                    // S05: Non-void fb_fetch in SYSMEM (1200x2670, 2 draws -> forces SF!)
                    if (rpsSolB && rpsFbB) {
                        id<MTLTexture> rt = make_tex(dev, MTLPixelFormatBGRA8Unorm, 1200, 2670);
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                        rp.colorAttachments[0].texture = rt;
                        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                        id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                        [re setRenderPipelineState:rpsSolB];
                        [re setFragmentBytes:&solidCol length:sizeof(solidCol) atIndex:0];
                        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        RGBA scale = {0.5f, 1.0f, 2.0f, 1.0f};
                        [re setRenderPipelineState:rpsFbB];
                        [re setFragmentBytes:&scale length:sizeof(scale) atIndex:0];
                        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                        [re endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        RGBA px = read_pixel(rt, 600, 1335);
                        RGBA expFb = {0.40f, 0.40f, 0.40f, 1.0f};
                        record("S05_Sysmem_FbFetch_1200x2670", close4(px, expFb, 0.05f),
                               [NSString stringWithFormat:@"got=(%.3f,%.3f,%.3f,%.3f)", px.r, px.g, px.b, px.a]);
                    }

                    // S06 & S07: REAL QuartzCore std_vert1_lph + inplace_copy_lph in GMEM (128x128) & Sysmem (1200x2670)!
                    id<MTLFunction> fQcVs = [qcLib newFunctionWithName:@"std_vert1_lph"];
                    id<MTLFunction> fQcIc = [qcLib newFunctionWithName:@"inplace_copy_lph"];
                    if (fQcVs && fQcIc) {
                        MTLVertexDescriptor *vd = [MTLVertexDescriptor vertexDescriptor];
                        vd.attributes[0].format = MTLVertexFormatFloat4; vd.attributes[0].offset = 0; vd.attributes[0].bufferIndex = 0;
                        vd.attributes[1].format = MTLVertexFormatFloat2; vd.attributes[1].offset = 16; vd.attributes[1].bufferIndex = 0;
                        vd.attributes[3].format = MTLVertexFormatFloat4; vd.attributes[3].offset = 24; vd.attributes[3].bufferIndex = 0;
                        vd.layouts[0].stride = 40;
                        MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
                        pd.vertexFunction = fQcVs;
                        pd.fragmentFunction = fQcIc;
                        pd.vertexDescriptor = vd;
                        pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
                        NSError *pe = nil;
                        id<MTLRenderPipelineState> rpsIc = [dev newRenderPipelineStateWithDescriptor:pd error:&pe];
                        if (!rpsIc) {
                            record("S06_QC_inplace_copy_GMEM", false, [NSString stringWithFormat:@"err=%@", pe]);
                        } else {
                            auto run_qc_ic = [&](const char *name, NSUInteger w, NSUInteger h, bool privDst) {
                                id<MTLTexture> rt = make_tex(dev, MTLPixelFormatBGRA8Unorm, w, h);
                                id<MTLTexture> dst = make_tex(dev, MTLPixelFormatBGRA8Unorm, w, h, 1,
                                                              MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                                                              privDst ? MTLStorageModePrivate : MTLStorageModeShared);
                                struct Vtx { float p[4]; float uv[2]; float c[4]; };
                                float fw = (float)w, fh = (float)h;
                                Vtx quad[6] = {
                                    {{-1,-1,0,1},{0,fh},{1,1,1,1}}, {{ 1,-1,0,1},{fw,fh},{1,1,1,1}}, {{-1, 1,0,1},{0,0},{1,1,1,1}},
                                    {{ 1,-1,0,1},{fw,fh},{1,1,1,1}}, {{ 1, 1,0,1},{fw,0},{1,1,1,1}}, {{-1, 1,0,1},{0,0},{1,1,1,1}},
                                };
                                float mvp[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
                                float uvx[4] = {1, 1, 0, 0};
                                id<MTLCommandBuffer> cb = [q commandBuffer];
                                {
                                    MTLRenderPassDescriptor *rp0 = [MTLRenderPassDescriptor renderPassDescriptor];
                                    rp0.colorAttachments[0].texture = dst;
                                    rp0.colorAttachments[0].loadAction = MTLLoadActionClear;
                                    rp0.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
                                    rp0.colorAttachments[0].storeAction = MTLStoreActionStore;
                                    [[cb renderCommandEncoderWithDescriptor:rp0] endEncoding];
                                }
                                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                                rp.colorAttachments[0].texture = rt;
                                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                                rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                                id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                                [re setRenderPipelineState:rpsSolB];
                                [re setFragmentBytes:&solidCol length:sizeof(solidCol) atIndex:0];
                                [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                                [re setRenderPipelineState:rpsIc];
                                [re setVertexBytes:quad length:sizeof(quad) atIndex:0];
                                [re setVertexBytes:mvp length:sizeof(mvp) atIndex:2];
                                [re setVertexBytes:uvx length:sizeof(uvx) atIndex:3];
                                [re setFragmentTexture:dst atIndex:3];
                                [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                                [re endEncoding];
                                [cb commit];
                                [cb waitUntilCompleted];
                                RGBA px = privDst ? read_private_pixel(dev, q, dst, w / 2, h / 2) : read_pixel(dst, w / 2, h / 2);
                                record(name, close4(px, solidCol, 0.05f),
                                       [NSString stringWithFormat:@"dst=(%.3f,%.3f,%.3f,%.3f)", px.r, px.g, px.b, px.a]);
                            };
                            run_qc_ic("S06_QC_inplace_copy_GMEM",   128, 128, false);
                            run_qc_ic("S07_QC_inplace_copy_Sysmem", 1200, 2670, true);
                        }
                    }

                    // S08: Long compute shader (>3600 insns, instrlen > 225, forward jump >3200 insns)
                    id<MTLFunction> fLong = [lib newFunctionWithName:@"cs_long_jump_test"];
                    id<MTLComputePipelineState> cpsLong = fLong ? make_cps(fLong) : nil;
                    if (cpsLong) {
                        id<MTLTexture> dst = make_tex(dev, MTLPixelFormatBGRA8Unorm, 64, 64);
                        uint32_t skipFlag = 1u;
                        id<MTLCommandBuffer> cb = [q commandBuffer];
                        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                        [ce setComputePipelineState:cpsLong];
                        [ce setTexture:dst atIndex:0];
                        [ce setBytes:&skipFlag length:4 atIndex:0];
                        [ce dispatchThreads:MTLSizeMake(64, 64, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        [ce endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        RGBA px = read_pixel(dst, 32, 32);
                        record("S08_CS_LongJump_4000Insns", close4(px, solidCol, 0.05f),
                               [NSString stringWithFormat:@"got=(%.3f,%.3f,%.3f,%.3f)", px.r, px.g, px.b, px.a]);
                    }

                    // S09: Tile Shader stib.b -> SAME-PASS fs_fb_fetch_mul (isaml from GMEM 0x01000000!)
                    id<MTLFunction> fTClr2 = [lib newFunctionWithName:@"ts_imageblock_clear_write"];
                    if (fTClr2 && rpsFbB) {
                        MTLTileRenderPipelineDescriptor *td = [[MTLTileRenderPipelineDescriptor alloc] init];
                        td.tileFunction = fTClr2;
                        td.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
                        td.threadgroupSizeMatchesTileSize = YES;
                        NSError *te = nil;
                        id<MTLRenderPipelineState> tps = [dev newRenderPipelineStateWithTileDescriptor:td options:0 reflection:nil error:&te];
                        if (tps) {
                            id<MTLTexture> rt = make_tex(dev, MTLPixelFormatBGRA8Unorm, 128, 128);
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                            rp.colorAttachments[0].texture = rt;
                            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                            rp.colorAttachments[0].clearColor = MTLClearColorMake(0.8, 0.4, 0.2, 1.0);
                            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                            rp.tileWidth = 16; rp.tileHeight = 16;
                            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
                            [enc setRenderPipelineState:tps];
                            [enc dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
                            RGBA idScale = {1.0f, 1.0f, 1.0f, 1.0f};
                            [enc setRenderPipelineState:rpsFbB];
                            [enc setFragmentBytes:&idScale length:sizeof(idScale) atIndex:0];
                            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            RGBA px = read_pixel(rt, 64, 64);
                            RGBA expW = {0.25f, 0.50f, 0.75f, 1.0f};
                            record("S09_TileWrite_Then_FbFetch", close4(px, expW, 0.05f),
                                   [NSString stringWithFormat:@"fbRead=(%.2f,%.2f,%.2f,%.2f)", px.r, px.g, px.b, px.a]);
                        }
                    }

                    // S10: Two tile shaders in same pass (Write constant -> Read back in same pass!)
                    id<MTLFunction> fTClr3 = [lib newFunctionWithName:@"ts_imageblock_clear_write"];
                    id<MTLFunction> fTF32_2 = [lib newFunctionWithName:@"ts_imageblock_f32"];
                    if (fTClr3 && fTF32_2) {
                        MTLTileRenderPipelineDescriptor *td1 = [[MTLTileRenderPipelineDescriptor alloc] init];
                        td1.tileFunction = fTClr3; td1.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
                        td1.threadgroupSizeMatchesTileSize = YES;
                        MTLTileRenderPipelineDescriptor *td2 = [[MTLTileRenderPipelineDescriptor alloc] init];
                        td2.tileFunction = fTF32_2; td2.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
                        td2.threadgroupSizeMatchesTileSize = YES;
                        id<MTLRenderPipelineState> tps1 = [dev newRenderPipelineStateWithTileDescriptor:td1 options:0 reflection:nil error:nil];
                        id<MTLRenderPipelineState> tps2 = [dev newRenderPipelineStateWithTileDescriptor:td2 options:0 reflection:nil error:nil];
                        if (tps1 && tps2) {
                            id<MTLTexture> rt = make_tex(dev, MTLPixelFormatBGRA8Unorm, 128, 128);
                            id<MTLBuffer> smpBuf = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
                            memset(smpBuf.contents, 0, 64);
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                            rp.colorAttachments[0].texture = rt;
                            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                            rp.colorAttachments[0].clearColor = MTLClearColorMake(0.8, 0.4, 0.2, 1.0);
                            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                            rp.tileWidth = 16; rp.tileHeight = 16;
                            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
                            [enc setRenderPipelineState:tps1];
                            [enc dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
                            [enc setRenderPipelineState:tps2];
                            [enc setTileBuffer:smpBuf offset:0 atIndex:0];
                            [enc dispatchThreadsPerTile:MTLSizeMake(16, 16, 1)];
                            [enc endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            const float *rf = (const float *)smpBuf.contents;
                            RGBA px = read_pixel(rt, 64, 64);
                            record("S10_Tile_WriteRead_SamePass",
                                   fabsf(rf[0]-0.25f)<0.05f && fabsf(rf[1]-0.50f)<0.05f && fabsf(px.r-0.125f)<0.05f,
                                   [NSString stringWithFormat:@"tileRd=(%.2f,%.2f,%.2f,%.2f) rt=(%.2f,%.2f,%.2f,%.2f)",
                                    rf[0], rf[1], rf[2], rf[3], px.r, px.g, px.b, px.a]);
                        }
                    }

                    // ---- S11..S17: Exact Black UIVisualEffectView Isolation (P107 SF/VF + P184 downsample_4 + UBWC/IOSurface RT!) ----
                    {
                        id<MTLFunction> fQcVs2 = [qcLib newFunctionWithName:@"std_vert1_lph"];
                        id<MTLFunction> fQcIc2 = [qcLib newFunctionWithName:@"inplace_copy_lph"];
                        id<MTLFunction> fQcDs4 = [qcLib newFunctionWithName:@"downsample_4_frag_lph"];
                        MTLVertexDescriptor *vdQc = [MTLVertexDescriptor vertexDescriptor];
                        vdQc.attributes[0].format = MTLVertexFormatFloat4; vdQc.attributes[0].offset = 0; vdQc.attributes[0].bufferIndex = 0;
                        vdQc.attributes[1].format = MTLVertexFormatFloat2; vdQc.attributes[1].offset = 16; vdQc.attributes[1].bufferIndex = 0;
                        vdQc.attributes[3].format = MTLVertexFormatFloat4; vdQc.attributes[3].offset = 24; vdQc.attributes[3].bufferIndex = 0;
                        vdQc.layouts[0].stride = 40;
                        auto make_qc_rps = [&](id<MTLFunction> fs) -> id<MTLRenderPipelineState> {
                            if (!fQcVs2 || !fs) return nil;
                            MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
                            pd.vertexFunction = fQcVs2;
                            pd.fragmentFunction = fs;
                            pd.vertexDescriptor = vdQc;
                            pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
                            return [dev newRenderPipelineStateWithDescriptor:pd error:nil];
                        };
                        id<MTLRenderPipelineState> rpsIc2 = make_qc_rps(fQcIc2);
                        id<MTLRenderPipelineState> rpsDs4 = make_qc_rps(fQcDs4);
                        struct QcVtx { float p[4]; float uv[2]; float c[4]; };
                        float mvpId[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
                        float uvxId[4] = {1, 1, 0, 0};

                        // Helper for downsample_4_frag_lph buffers:
                        // buffer(1) (UBO 1, c4..c11): 4 float2 UV offsets (32B) + 4 half weights packed in 2 u32s at offset 64!
                        // buffer(6) (UBO 2, c12): half scale (1.0h = 0x3c00) at offset 0!
                        std::vector<uint8_t> ds4B1(128, 0u);
                        uint16_t hQuarter = f32_to_f16(0.25f);
                        uint32_t wPair = (uint32_t)hQuarter | ((uint32_t)hQuarter << 16);
                        memcpy(ds4B1.data() + 64, &wPair, 4);
                        memcpy(ds4B1.data() + 68, &wPair, 4);
                        std::vector<uint8_t> ds4B6(64, 0u);
                        uint16_t hOne = f32_to_f16(1.0f);
                        memcpy(ds4B6.data(), &hOne, 2);

                        // S11: Real QuartzCore downsample_4_frag_lph (214x44 GF reading Private UBWC src!)
                        if (rpsDs4) {
                            id<MTLTexture> src = make_tex(dev, MTLPixelFormatBGRA8Unorm, 856, 176, 1,
                                                          MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                                                          MTLStorageModePrivate);
                            id<MTLTexture> dst = make_tex(dev, MTLPixelFormatBGRA8Unorm, 214, 44, 1,
                                                          MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                                                          MTLStorageModePrivate);
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            {
                                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                                rp.colorAttachments[0].texture = src;
                                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                                rp.colorAttachments[0].clearColor = MTLClearColorMake(0.8, 0.4, 0.2, 1.0);
                                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                                [[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
                            }
                            {
                                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                                rp.colorAttachments[0].texture = dst;
                                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                                rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
                                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                                QcVtx quad[6] = {
                                    {{-1,-1,0,1},{0,1},{1,1,1,1}}, {{ 1,-1,0,1},{1,1},{1,1,1,1}}, {{-1, 1,0,1},{0,0},{1,1,1,1}},
                                    {{ 1,-1,0,1},{1,1},{1,1,1,1}}, {{ 1, 1,0,1},{1,0},{1,1,1,1}}, {{-1, 1,0,1},{0,0},{1,1,1,1}},
                                };
                                id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                                [re setRenderPipelineState:rpsDs4];
                                [re setVertexBytes:quad length:sizeof(quad) atIndex:0];
                                [re setVertexBytes:mvpId length:sizeof(mvpId) atIndex:2];
                                [re setVertexBytes:uvxId length:sizeof(uvxId) atIndex:3];
                                [re setFragmentTexture:src atIndex:3];
                                [re setFragmentSamplerState:linSmp atIndex:0];
                                [re setFragmentBytes:ds4B1.data() length:ds4B1.size() atIndex:1];
                                [re setFragmentBytes:ds4B6.data() length:ds4B6.size() atIndex:6];
                                [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                                [re endEncoding];
                            }
                            [cb commit];
                            [cb waitUntilCompleted];
                            RGBA px = read_private_pixel(dev, q, dst, 107, 22);
                            record("S11_QC_downsample_4_frag_lph", close4(px, solidCol, 0.05f),
                                   [NSString stringWithFormat:@"dst=(%.3f,%.3f,%.3f,%.3f)", px.r, px.g, px.b, px.a]);
                        }

                        // S12: Real QC inplace_copy_lph in 1200x2670 VSC (VF, 8 draws -> forces VSC + SDS Group 6!)
                        // S13: Real QC inplace_copy_lph on Private UBWC Tile3 RT in 1200x2670 Sysmem (SF)!
                        // S15: Real QC inplace_copy_lph on IOSurface-backed BGRA8 RT in 1200x2670 Sysmem (SF)!
                        auto run_ic_variant = [&](const char *name, id<MTLTexture> rt, int extraDraws, bool runDs4Chain) {
                            if (!rpsIc2 || !rpsSolB || !rt) { record(name, false, @"nil"); return; }
                            NSUInteger w = rt.width, h = rt.height;
                            id<MTLTexture> bdTex = make_tex(dev, MTLPixelFormatBGRA8Unorm, w, h, 1,
                                                            MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                                                            MTLStorageModePrivate);
                            id<MTLTexture> dsTex = runDs4Chain
                                ? make_tex(dev, MTLPixelFormatBGRA8Unorm, 214, 44, 1,
                                           MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                                           MTLStorageModePrivate)
                                : nil;
                            float fw = (float)w, fh = (float)h;
                            QcVtx quad[6] = {
                                {{-1,-1,0,1},{0,fh},{1,1,1,1}}, {{ 1,-1,0,1},{fw,fh},{1,1,1,1}}, {{-1, 1,0,1},{0,0},{1,1,1,1}},
                                {{ 1,-1,0,1},{fw,fh},{1,1,1,1}}, {{ 1, 1,0,1},{fw,0},{1,1,1,1}}, {{-1, 1,0,1},{0,0},{1,1,1,1}},
                            };
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            {
                                MTLRenderPassDescriptor *rp0 = [MTLRenderPassDescriptor renderPassDescriptor];
                                rp0.colorAttachments[0].texture = bdTex;
                                rp0.colorAttachments[0].loadAction = MTLLoadActionClear;
                                rp0.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
                                rp0.colorAttachments[0].storeAction = MTLStoreActionStore;
                                [[cb renderCommandEncoderWithDescriptor:rp0] endEncoding];
                            }
                            {
                                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                                rp.colorAttachments[0].texture = rt;
                                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                                rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                                id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                                [re setRenderPipelineState:rpsSolB];
                                [re setFragmentBytes:&solidCol length:sizeof(solidCol) atIndex:0];
                                for (int k = 0; k < extraDraws; ++k) {
                                    [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                                }
                                [re setRenderPipelineState:rpsIc2];
                                [re setVertexBytes:quad length:sizeof(quad) atIndex:0];
                                [re setVertexBytes:mvpId length:sizeof(mvpId) atIndex:2];
                                [re setVertexBytes:uvxId length:sizeof(uvxId) atIndex:3];
                                [re setFragmentTexture:bdTex atIndex:3];
                                [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                                [re endEncoding];
                            }
                            if (runDs4Chain && rpsDs4 && dsTex) {
                                MTLRenderPassDescriptor *rp2 = [MTLRenderPassDescriptor renderPassDescriptor];
                                rp2.colorAttachments[0].texture = dsTex;
                                rp2.colorAttachments[0].loadAction = MTLLoadActionClear;
                                rp2.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0);
                                rp2.colorAttachments[0].storeAction = MTLStoreActionStore;
                                QcVtx quadN[6] = {
                                    {{-1,-1,0,1},{0,1},{1,1,1,1}}, {{ 1,-1,0,1},{1,1},{1,1,1,1}}, {{-1, 1,0,1},{0,0},{1,1,1,1}},
                                    {{ 1,-1,0,1},{1,1},{1,1,1,1}}, {{ 1, 1,0,1},{1,0},{1,1,1,1}}, {{-1, 1,0,1},{0,0},{1,1,1,1}},
                                };
                                id<MTLRenderCommandEncoder> re2 = [cb renderCommandEncoderWithDescriptor:rp2];
                                [re2 setRenderPipelineState:rpsDs4];
                                [re2 setVertexBytes:quadN length:sizeof(quadN) atIndex:0];
                                [re2 setVertexBytes:mvpId length:sizeof(mvpId) atIndex:2];
                                [re2 setVertexBytes:uvxId length:sizeof(uvxId) atIndex:3];
                                [re2 setFragmentTexture:bdTex atIndex:3];
                                [re2 setFragmentSamplerState:linSmp atIndex:0];
                                [re2 setFragmentBytes:ds4B1.data() length:ds4B1.size() atIndex:1];
                                [re2 setFragmentBytes:ds4B6.data() length:ds4B6.size() atIndex:6];
                                [re2 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                                [re2 endEncoding];
                            }
                            [cb commit];
                            [cb waitUntilCompleted];
                            RGBA px = runDs4Chain
                                ? read_private_pixel(dev, q, dsTex, 107, 22)
                                : read_private_pixel(dev, q, bdTex, w / 2, h / 2);
                            record(name, close4(px, solidCol, 0.05f),
                                   [NSString stringWithFormat:@"got=(%.3f,%.3f,%.3f,%.3f)", px.r, px.g, px.b, px.a]);
                        };

                        id<MTLTexture> rtShared1200 = make_tex(dev, MTLPixelFormatBGRA8Unorm, 1200, 2670);
                        id<MTLTexture> rtPriv1200 = make_tex(dev, MTLPixelFormatBGRA8Unorm, 1200, 2670, 1,
                                                             MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                                                             MTLStorageModePrivate);
                        run_ic_variant("S12_QC_inplace_copy_VSC_d8",        rtShared1200, 8, false);
                        run_ic_variant("S13_PrivUBWC_RT_Sysmem_Inplace",    rtPriv1200,   1, false);
                        run_ic_variant("S16_QC_Inplace_Then_Ds4_SameCB",    rtPriv1200,   1, true);

                        // S14 & S17: Private UBWC RT + fb_fetch in Sysmem (SF, 1 draw) and VSC (VF, 8 draws)!
                        auto run_priv_fb = [&](const char *name, int extraDraws) {
                            if (!rpsSolB || !rpsFbB) { record(name, false, @"nil"); return; }
                            id<MTLTexture> rt = make_tex(dev, MTLPixelFormatBGRA8Unorm, 1200, 2670, 1,
                                                         MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                                                         MTLStorageModePrivate);
                            id<MTLCommandBuffer> cb = [q commandBuffer];
                            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                            rp.colorAttachments[0].texture = rt;
                            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                            rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
                            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                            [re setRenderPipelineState:rpsSolB];
                            [re setFragmentBytes:&solidCol length:sizeof(solidCol) atIndex:0];
                            for (int k = 0; k < extraDraws; ++k) {
                                [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                            }
                            RGBA scale = {0.5f, 1.0f, 2.0f, 1.0f};
                            [re setRenderPipelineState:rpsFbB];
                            [re setFragmentBytes:&scale length:sizeof(scale) atIndex:0];
                            [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                            [re endEncoding];
                            [cb commit];
                            [cb waitUntilCompleted];
                            RGBA px = read_private_pixel(dev, q, rt, 600, 1335);
                            RGBA expFb = {0.40f, 0.40f, 0.40f, 1.0f};
                            record(name, close4(px, expFb, 0.05f),
                                   [NSString stringWithFormat:@"got=(%.3f,%.3f,%.3f,%.3f)", px.r, px.g, px.b, px.a]);
                        };
                        run_priv_fb("S14_PrivUBWC_RT_Sysmem_FbFetch", 1);
                        run_priv_fb("S17_PrivUBWC_RT_VSC_FbFetch_d8", 8);

                        // S15: IOSurface-backed BGRA8 RT (exact backboardd main display IOSurface!) + inplace_copy_lph
                        NSDictionary *surfProps = @{
                            (id)kIOSurfaceWidth: @(1200),
                            (id)kIOSurfaceHeight: @(2670),
                            (id)kIOSurfaceBytesPerElement: @(4),
                            (id)kIOSurfaceBytesPerRow: @(1200 * 4),
                            (id)kIOSurfacePixelFormat: @((uint32_t)'BGRA'),
                        };
                        IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)surfProps);
                        if (surf) {
                            MTLTextureDescriptor *sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                                          width:1200 height:2670 mipmapped:NO];
                            sd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
                            sd.storageMode = MTLStorageModeShared;
                            id<MTLTexture> rtSurf = [dev newTextureWithDescriptor:sd iosurface:surf plane:0];
                            run_ic_variant("S15_IOSurface_RT_Sysmem_Inplace", rtSurf, 1, false);
                            CFRelease(surf);
                        } else {
                            record("S15_IOSurface_RT_Sysmem_Inplace", false, @"IOSurfaceCreate nil");
                        }
                    }
                }
            }
        }

        NSString *sum = [NSString stringWithFormat:@"SUMMARY: PASS=%d FAIL=%d", passCnt, failCnt];
        emit(sum);
        NSString *docs = NSSearchPathForDirectoriesInDomains(NSDocumentDirectory, NSUserDomainMask, YES).firstObject;
        if (docs) {
            [out writeToFile:[docs stringByAppendingPathComponent:@"diag_results.txt"]
                  atomically:YES encoding:NSUTF8StringEncoding error:nil];
        }
        dispatch_async(dispatch_get_main_queue(), ^{
            self.summaryLabel.textColor = (failCnt == 0) ? [UIColor systemGreenColor] : [UIColor systemRedColor];
            self.summaryLabel.text = sum;
            self.logView.text = out;
        });
    });
}

@end

@interface DiagSceneDelegate : UIResponder <UIWindowSceneDelegate>
@property (nonatomic, strong) UIWindow *window;
@end

@implementation DiagSceneDelegate
- (void)scene:(UIScene *)scene willConnectToSession:(UISceneSession *)session options:(UISceneConnectionOptions *)opts {
    if (![scene isKindOfClass:[UIWindowScene class]]) return;
    UIWindowScene *ws = (UIWindowScene *)scene;
    self.window = [[UIWindow alloc] initWithWindowScene:ws];
    self.window.rootViewController = [[UINavigationController alloc] initWithRootViewController:[[DiagVC alloc] init]];
    [self.window makeKeyAndVisible];
}
@end

@interface DiagAppDelegate : UIResponder <UIApplicationDelegate>
@end

@implementation DiagAppDelegate
- (BOOL)application:(UIApplication *)app didFinishLaunchingWithOptions:(NSDictionary *)opts {
    return YES;
}
- (UISceneConfiguration *)application:(UIApplication *)application
configurationForConnectingSceneSession:(UISceneSession *)connectingSceneSession
                              options:(UISceneConnectionOptions *)options {
    UISceneConfiguration *cfg = [[UISceneConfiguration alloc] initWithName:@"Default Configuration"
                                                              sessionRole:connectingSceneSession.role];
    cfg.delegateClass = [DiagSceneDelegate class];
    return cfg;
}
@end

int main(int argc, char *argv[]) {
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass([DiagAppDelegate class]));
    }
}
