// LumaModels — the six on-device models and when they run (MRC).
//
// Models (training/hf):
//   LumaVision.mlmodelc  one CLIP ViT-B/32 pass with five heads: scene,
//                        aesthetic, composition, lighting, portrait
//   LumaDepth.mlmodelc   Depth Anything V2 Small, relative disparity
//
// Where each one feeds Luma 0.12 (only features the app already has):
//   scene        viewfinder frames: decides the keyword group of the app's
//                classification (LumaFix.m, -[VNClassifyImageRequest results])
//   aesthetic, composition, lighting, portrait
//                still analysis (burst pick, "审美复核" crop review): the app's
//                -[VNImageAestheticsScoresObservation overallScore] becomes a
//                fusion of Apple's score with these heads
//   portrait     still analysis: -[VNFaceObservation faceCaptureQuality] is
//                lowered for faces whose eyes the model sees closed (burst pick,
//                "可能有人闭眼")
//   depth        portrait render: a photo without camera disparity gets an
//                estimated one from -[CIImage initWithData:options:], and a
//                person matte from Vision, so Bokeh.still can blur by depth
//                instead of "未取得景深，保留背景"
//
// Scheduling:
//   * models load lazily on one serial queue; LumaVision is warmed at launch,
//     LumaDepth a few seconds later at background priority; a memory warning
//     drops LumaDepth until the next portrait render;
//   * viewfinder frames run LumaVision at most every 0.2 s (0.35 s when the
//     device is warm, 1 s when hot, never when critical; doubled in Low Power
//     Mode); frames in between reuse the last result for up to 1.5 s;
//   * still analysis always runs (it is two or three frames per shot);
//   * any failure falls back to the app's own behaviour.

#import <CoreImage/CoreImage.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <ImageIO/ImageIO.h>
#import <Vision/Vision.h>
#import <objc/runtime.h>
#import <os/lock.h>

#include <math.h>

#import "LumaFixCommon.h"
#import "LumaModels.h"

#if __has_feature(objc_arc)
#error "LumaModels.m must be compiled with -fno-objc-arc"
#endif

enum { kScenes = 18, kPortraitScene = 0, kGroupScene = 1 };
enum { kDepthW = 518, kDepthH = 392 };

typedef struct {
    float scene[kScenes];
    float aesthetic[3];    // AVA score, preference, z
    float composition[8];  // z: crop, AADB overall, thirds, balance, symmetry, repetition, object, DoF
    float lighting[14];    // z: AADB light, SPAQ MOS, brightness, colour, contrast, noise, sharpness, KonIQ; 6 probs
    float portrait[2];     // z: portrait aesthetics; P(eyes open)
} LMVision;

#pragma mark - Model store

static dispatch_queue_t gLoadQueue;
static VNCoreMLModel *gVision;  // guarded by gLoadQueue for writes; read with gStoreLock
static MLModel *gDepth;
static os_unfair_lock gStoreLock = OS_UNFAIR_LOCK_INIT;
static BOOL gVisionFailed, gDepthFailed;

static NSURL *Bundled(NSString *name) {
    return [[NSBundle mainBundle] URLForResource:name withExtension:@"mlmodelc"];
}

BOOL LMVisionBundled(void) { return Bundled(@"LumaVision") != nil; }
BOOL LMDepthBundled(void) { return Bundled(@"LumaDepth") != nil; }

static MLModel *LoadML(NSString *name, MLComputeUnits units) {
    NSURL *url = Bundled(name);
    if (!url) return nil;
    MLModelConfiguration *config = [[[MLModelConfiguration alloc] init] autorelease];
    config.computeUnits = units;
    NSError *error = nil;
    CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
    MLModel *model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
    if (!model) os_log_error(gLumaLog, "LumaFix: %{public}@ failed to load: %{public}@", name, error);
    else os_log(gLumaLog, "LumaFix: %{public}@ loaded in %.0f ms", name, (CFAbsoluteTimeGetCurrent() - t0) * 1000);
    return model;
}

static void LoadVisionLocked(void) {  // on gLoadQueue
    if (gVision || gVisionFailed) return;
    MLModel *ml = LoadML(@"LumaVision", MLComputeUnitsAll);
    NSError *error = nil;
    VNCoreMLModel *vn = ml ? [VNCoreMLModel modelForMLModel:ml error:&error] : nil;
    os_unfair_lock_lock(&gStoreLock);
    if (vn) gVision = [vn retain];
    else gVisionFailed = YES;
    os_unfair_lock_unlock(&gStoreLock);
}

static void LoadDepthLocked(void) {
    if (gDepth || gDepthFailed) return;
    MLModel *ml = LoadML(@"LumaDepth", MLComputeUnitsAll);
    os_unfair_lock_lock(&gStoreLock);
    if (ml) gDepth = [ml retain];
    else gDepthFailed = YES;
    os_unfair_lock_unlock(&gStoreLock);
}

/// The loaded model, or nil. With `wait` NO a missing model starts loading in
/// the background and the caller carries on without it.
static VNCoreMLModel *VisionModel(BOOL wait) {
    os_unfair_lock_lock(&gStoreLock);
    VNCoreMLModel *m = [[gVision retain] autorelease];
    BOOL failed = gVisionFailed;
    os_unfair_lock_unlock(&gStoreLock);
    if (m || failed || !LMVisionBundled()) return m;
    if (wait) dispatch_sync(gLoadQueue, ^{ LoadVisionLocked(); });
    else dispatch_async(gLoadQueue, ^{ LoadVisionLocked(); });
    os_unfair_lock_lock(&gStoreLock);
    m = [[gVision retain] autorelease];
    os_unfair_lock_unlock(&gStoreLock);
    return m;
}

static MLModel *DepthModel(void) {  // portrait renders wait: they are off the viewfinder path
    os_unfair_lock_lock(&gStoreLock);
    MLModel *m = [[gDepth retain] autorelease];
    BOOL failed = gDepthFailed;
    os_unfair_lock_unlock(&gStoreLock);
    if (m || failed || !LMDepthBundled()) return m;
    dispatch_sync(gLoadQueue, ^{ LoadDepthLocked(); });
    os_unfair_lock_lock(&gStoreLock);
    m = [[gDepth retain] autorelease];
    os_unfair_lock_unlock(&gStoreLock);
    return m;
}

static void DropDepth(void) {
    dispatch_async(gLoadQueue, ^{
        os_unfair_lock_lock(&gStoreLock);
        MLModel *old = gDepth;
        gDepth = nil;
        os_unfair_lock_unlock(&gStoreLock);
        if (old) os_log(gLumaLog, "LumaFix: memory warning, LumaDepth unloaded");
        [old release];
    });
}

#pragma mark - Scheduling

static os_unfair_lock gCacheLock = OS_UNFAIR_LOCK_INIT;
static CFAbsoluteTime gLastLive, gLastSceneAt;
static float gLastScene[kScenes];
static const double kSceneReuse = 1.5;

static double LiveInterval(void) {
    NSProcessInfo *p = [NSProcessInfo processInfo];
    double s;
    switch (p.thermalState) {
        case NSProcessInfoThermalStateNominal: s = 0.2; break;
        case NSProcessInfoThermalStateFair: s = 0.35; break;
        case NSProcessInfoThermalStateSerious: s = 1.0; break;
        default: return INFINITY;
    }
    return p.isLowPowerModeEnabled ? 2 * s : s;
}

/// Claims the next viewfinder slot if it is due.
static BOOL LiveDue(void) {
    CFAbsoluteTime now = CFAbsoluteTimeGetCurrent();
    double interval = LiveInterval();
    BOOL due = NO;
    os_unfair_lock_lock(&gCacheLock);
    if (isfinite(interval) && now - gLastLive >= interval) {
        gLastLive = now;
        due = YES;
    }
    os_unfair_lock_unlock(&gCacheLock);
    return due;
}

#pragma mark - Output parsing

static BOOL CopyOutput(NSArray *results, NSString *name, float *dst, NSUInteger n) {
    for (id o in results) {
        if (![o isKindOfClass:[VNCoreMLFeatureValueObservation class]]) continue;
        VNCoreMLFeatureValueObservation *f = o;
        if (![f.featureName isEqualToString:name]) continue;
        MLMultiArray *a = f.featureValue.multiArrayValue;
        if (!a || (NSUInteger)a.count < n) return NO;
        for (NSUInteger i = 0; i < n; i++) {
            float v = a[i].floatValue;
            if (!isfinite(v)) return NO;
            dst[i] = v;
        }
        return YES;
    }
    return NO;
}

static BOOL ParseVision(NSArray *results, LMVision *out) {
    return CopyOutput(results, @"scene", out->scene, kScenes) &&
           CopyOutput(results, @"aesthetic", out->aesthetic, 3) &&
           CopyOutput(results, @"composition", out->composition, 8) &&
           CopyOutput(results, @"lighting", out->lighting, 14) &&
           CopyOutput(results, @"portrait", out->portrait, 2);
}

#pragma mark - Scene (viewfinder)

static const void *kSceneKey = &kSceneKey;

const float *LMSceneProbabilities(id classifyRequest) {
    NSData *d = objc_getAssociatedObject(classifyRequest, kSceneKey);
    if (d.length == sizeof(float) * kScenes) return d.bytes;
    static _Thread_local float copy[kScenes];
    BOOL fresh = NO;
    os_unfair_lock_lock(&gCacheLock);
    if (gLastSceneAt > 0 && CFAbsoluteTimeGetCurrent() - gLastSceneAt < kSceneReuse) {
        memcpy(copy, gLastScene, sizeof copy);
        fresh = YES;
    }
    os_unfair_lock_unlock(&gCacheLock);
    return fresh ? copy : NULL;
}

static void StoreScene(id classify, const LMVision *v) {
    NSData *d = [NSData dataWithBytes:v->scene length:sizeof v->scene];
    objc_setAssociatedObject(classify, kSceneKey, d, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    os_unfair_lock_lock(&gCacheLock);
    memcpy(gLastScene, v->scene, sizeof gLastScene);
    gLastSceneAt = CFAbsoluteTimeGetCurrent();
    os_unfair_lock_unlock(&gCacheLock);
}

#pragma mark - Aesthetic fusion (still analysis)

static const void *kScoreKey = &kScoreKey;
static IMP gOverallScore;

/// Apple's overallScore is about -1...1 and the app compares candidates with a
/// 0.04 margin, so the fusion stays on that scale: a weighted z of the heads,
/// squashed with tanh, blended 60/40 with Apple's own score.
static float FusedScore(float apple, const LMVision *v) {
    double zA = v->aesthetic[2];
    double zC = 0.6 * v->composition[0] + 0.4 * v->composition[1];
    double zL = 0.4 * v->lighting[0] + 0.3 * v->lighting[1] + 0.3 * v->lighting[7];
    double people = v->scene[kPortraitScene] + v->scene[kGroupScene];
    double z = people > 0.5 ? 0.30 * zA + 0.25 * zC + 0.20 * zL + 0.25 * v->portrait[0]
                            : 0.40 * zA + 0.35 * zC + 0.25 * zL;
    double ours = tanh(z / 2.0);
    return isfinite(apple) ? (float)(0.4 * apple + 0.6 * ours) : (float)ours;
}

static float OriginalOverall(id obs) {
    return ((float (*)(id, SEL))gOverallScore)(obs, @selector(overallScore));
}

static void AttachScores(VNRequest *aesthetics, const LMVision *v) {
    for (id obs in aesthetics.results) {
        float fused = FusedScore(OriginalOverall(obs), v);
        objc_setAssociatedObject(obs, kScoreKey, @(fused), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
}

// Only observations of the app's own requests carry the key, so no FROM_APP
// check is needed (and the Swift overlay would hide the caller anyway).
static float Luma_overallScore(id self, SEL _cmd) {
    NSNumber *fused = objc_getAssociatedObject(self, kScoreKey);
    return fused ? fused.floatValue : OriginalOverall(self);
}

#pragma mark - Faces (still analysis)

static const void *kFaceKey = &kFaceKey;
static IMP gFaceQuality;
static const NSUInteger kMaxFaces = 4;

static NSNumber *OriginalFaceQuality(id face) {
    return ((NSNumber * (*)(id, SEL)) gFaceQuality)(face, @selector(faceCaptureQuality));
}

static CGRect PaddedFace(CGRect b) {  // like the training crop: face box x1.3, clamped
    CGFloat cx = CGRectGetMidX(b), cy = CGRectGetMidY(b);
    CGFloat w = b.size.width * 1.3, h = b.size.height * 1.3;
    CGRect r = CGRectMake(cx - w / 2, cy - h / 2, w, h);
    return CGRectIntersection(r, CGRectMake(0, 0, 1, 1));
}

static void RefineFaces(VNRequest *qualityRequest, BOOL (^perform)(NSArray *, NSError **)) {
    VNCoreMLModel *model = VisionModel(NO);
    NSArray *faces = qualityRequest.results;
    if (!model || faces.count == 0) return;
    NSArray *sorted = [faces sortedArrayUsingComparator:^NSComparisonResult(VNFaceObservation *a, VNFaceObservation *b) {
        CGFloat sa = a.boundingBox.size.width * a.boundingBox.size.height;
        CGFloat sb = b.boundingBox.size.width * b.boundingBox.size.height;
        return sa > sb ? NSOrderedAscending : sa < sb ? NSOrderedDescending : NSOrderedSame;
    }];
    NSMutableArray *requests = [NSMutableArray array];
    NSMutableArray *targets = [NSMutableArray array];
    for (VNFaceObservation *face in sorted) {
        if (requests.count == kMaxFaces) break;
        if (![face isKindOfClass:[VNFaceObservation class]] || !OriginalFaceQuality(face)) continue;
        CGRect roi = PaddedFace(face.boundingBox);
        if (roi.size.width <= 0.01 || roi.size.height <= 0.01) continue;
        VNCoreMLRequest *r = [[[VNCoreMLRequest alloc] initWithModel:model] autorelease];
        r.imageCropAndScaleOption = VNImageCropAndScaleOptionScaleFit;
        r.regionOfInterest = roi;
        [requests addObject:r];
        [targets addObject:face];
    }
    if (requests.count == 0) return;
    NSError *error = nil;
    if (!perform(requests, &error)) return;
    for (NSUInteger i = 0; i < requests.count; i++) {
        float portrait[2];
        if (!CopyOutput(((VNRequest *)requests[i]).results, @"portrait", portrait, 2)) continue;
        VNFaceObservation *face = targets[i];
        float q = OriginalFaceQuality(face).floatValue;
        // Closed eyes pull the quality down hard; open eyes leave Apple's value.
        float fused = q * (0.25f + 0.75f * portrait[1]);
        objc_setAssociatedObject(face, kFaceKey, @(fused), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
}

static NSNumber *Luma_faceQuality(id self, SEL _cmd) {
    NSNumber *fused = objc_getAssociatedObject(self, kFaceKey);
    return fused ?: OriginalFaceQuality(self);
}

#pragma mark - The pass

BOOL LMPerform(id handler, NSArray *requests, NSError **error, BOOL (^perform)(NSArray *, NSError **)) {
    Class aestheticsClass = NSClassFromString(@"VNCalculateImageAestheticsScoresRequest");
    VNRequest *classify = nil, *aesthetics = nil, *faces = nil;
    for (id r in requests) {
        if ([r isKindOfClass:[VNClassifyImageRequest class]]) classify = r;
        else if (aestheticsClass && [r isKindOfClass:aestheticsClass]) aesthetics = r;
        else if ([r isKindOfClass:[VNDetectFaceCaptureQualityRequest class]]) faces = r;
    }
    VNCoreMLRequest *vision = nil;
    if (aesthetics || (classify && LiveDue())) {
        VNCoreMLModel *model = VisionModel(NO);
        if (model) {
            vision = [[[VNCoreMLRequest alloc] initWithModel:model] autorelease];
            vision.imageCropAndScaleOption = VNImageCropAndScaleOptionScaleFit;
            requests = [requests arrayByAddingObject:vision];
        }
    }
    BOOL ok = perform(requests, error);
    if (ok && vision) {
        LMVision v;
        if (ParseVision(vision.results, &v)) {
            if (classify) StoreScene(classify, &v);
            if (aesthetics && gOverallScore) AttachScores(aesthetics, &v);
        }
    }
    if (ok && faces && gFaceQuality) RefineFaces(faces, perform);
    return ok;
}

#pragma mark - Depth for the portrait render

static IMP gCIInitData;
static CIContext *gDepthContext;

static CIImage *MainImage(NSData *data, NSDictionary *options) {
    NSMutableDictionary *o = [[options mutableCopy] autorelease];
    [o removeObjectForKey:kCIImageAuxiliaryDisparity];
    [o removeObjectForKey:kCIImageAuxiliaryDepth];
    [o removeObjectForKey:kCIImageAuxiliaryPortraitEffectsMatte];
    // From the dylib: the hook sees a non-app caller and passes straight through.
    return [[[CIImage alloc] initWithData:data options:o] autorelease];
}

static CVPixelBufferRef NewBuffer(size_t w, size_t h, OSType format) {
    NSDictionary *attrs = @{(id)kCVPixelBufferIOSurfacePropertiesKey : @{}};
    CVPixelBufferRef pb = NULL;
    if (CVPixelBufferCreate(kCFAllocatorDefault, w, h, format, (CFDictionaryRef)attrs, &pb) != kCVReturnSuccess)
        return NULL;
    return pb;
}

/// Estimated disparity for `main` (relative, nearest = 1, far = 0), in the
/// main image's orientation and extent origin, at the model's resolution.
static CIImage *EstimatedDisparity(CIImage *main) {
    MLModel *model = DepthModel();
    CGRect ext = main.extent;
    if (!model || CGRectIsEmpty(ext) || CGRectIsInfinite(ext)) return nil;
    BOOL portrait = ext.size.height > ext.size.width;
    CIImage *input = [main imageByApplyingTransform:CGAffineTransformMakeTranslation(-ext.origin.x, -ext.origin.y)];
    if (portrait) input = [input imageByApplyingCGOrientation:kCGImagePropertyOrientationRight];
    CGRect inExt = input.extent;
    input = [input imageByApplyingTransform:CGAffineTransformMakeTranslation(-inExt.origin.x, -inExt.origin.y)];
    input = [input imageByApplyingTransform:CGAffineTransformMakeScale(kDepthW / inExt.size.width,
                                                                       kDepthH / inExt.size.height)];

    CVPixelBufferRef rgb = NewBuffer(kDepthW, kDepthH, kCVPixelFormatType_32BGRA);
    if (!rgb) return nil;
    CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    [gDepthContext render:input toCVPixelBuffer:rgb bounds:CGRectMake(0, 0, kDepthW, kDepthH) colorSpace:srgb];
    CGColorSpaceRelease(srgb);

    NSError *error = nil;
    MLDictionaryFeatureProvider *fp = [[[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{@"image" : [MLFeatureValue featureValueWithPixelBuffer:rgb]} error:&error] autorelease];
    CVPixelBufferRelease(rgb);
    id<MLFeatureProvider> out = fp ? [model predictionFromFeatures:fp error:&error] : nil;
    MLMultiArray *d = [out featureValueForName:@"disparity"].multiArrayValue;
    if (!d || d.count < kDepthW * kDepthH) {
        os_log_error(gLumaLog, "LumaFix: depth prediction failed: %{public}@", error);
        return nil;
    }
    CVPixelBufferRef disp = NewBuffer(kDepthW, kDepthH, kCVPixelFormatType_DisparityFloat32);
    if (!disp) return nil;
    CVPixelBufferLockBaseAddress(disp, 0);
    uint8_t *base = CVPixelBufferGetBaseAddress(disp);
    size_t stride = CVPixelBufferGetBytesPerRow(disp);
    __block BOOL finite = YES;
    // Half-precision outputs can have padded rows: index with the array's strides.
    NSUInteger dims = d.shape.count;
    NSInteger sy = dims >= 2 ? d.strides[dims - 2].integerValue : kDepthW;
    NSInteger sx = dims >= 1 ? d.strides[dims - 1].integerValue : 1;
    if (dims < 2 || d.shape[dims - 2].integerValue != kDepthH || d.shape[dims - 1].integerValue != kDepthW) {
        CVPixelBufferUnlockBaseAddress(disp, 0);
        CVPixelBufferRelease(disp);
        os_log_error(gLumaLog, "LumaFix: unexpected depth shape %{public}@", d.shape);
        return nil;
    }
    [d getBytesWithHandler:^(const void *bytes, NSInteger size) {
        for (int y = 0; y < kDepthH; y++) {
            float *row = (float *)(base + y * stride);
            for (int x = 0; x < kDepthW; x++) {
                NSInteger i = (NSInteger)y * sy + (NSInteger)x * sx;
                float v = d.dataType == MLMultiArrayDataTypeFloat16
                              ? (float)((const _Float16 *)bytes)[i]
                              : d.dataType == MLMultiArrayDataTypeDouble ? (float)((const double *)bytes)[i]
                                                                         : ((const float *)bytes)[i];
                if (!isfinite(v)) { finite = NO; v = 0; }
                row[x] = v;
            }
        }
    }];
    CVPixelBufferUnlockBaseAddress(disp, 0);
    CIImage *map = [CIImage imageWithCVPixelBuffer:disp];
    CVPixelBufferRelease(disp);
    if (!finite || !map) return nil;
    if (portrait) map = [map imageByApplyingCGOrientation:kCGImagePropertyOrientationLeft];
    CGRect m = map.extent;
    return [map imageByApplyingTransform:CGAffineTransformMakeTranslation(-m.origin.x, -m.origin.y)];
}

/// Vision person matte when the photo has a person but no matte of its own.
static CIImage *EstimatedMatte(CIImage *main) {
    VNGeneratePersonSegmentationRequest *r = [[[VNGeneratePersonSegmentationRequest alloc] init] autorelease];
    r.qualityLevel = VNGeneratePersonSegmentationRequestQualityLevelAccurate;
    r.outputPixelFormat = kCVPixelFormatType_OneComponent8;
    VNImageRequestHandler *h = [[[VNImageRequestHandler alloc] initWithCIImage:main options:@{}] autorelease];
    NSError *error = nil;
    if (![h performRequests:@[ r ] error:&error]) return nil;
    VNPixelBufferObservation *o = r.results.firstObject;
    if (!o.pixelBuffer) return nil;
    CIImage *matte = [CIImage imageWithCVPixelBuffer:o.pixelBuffer];
    // Coverage: no person (or a sliver) keeps the app's own fallback.
    CIFilter *avg = [CIFilter filterWithName:@"CIAreaAverage"];
    [avg setValue:matte forKey:kCIInputImageKey];
    [avg setValue:[CIVector vectorWithCGRect:matte.extent] forKey:kCIInputExtentKey];
    float px[4] = {0, 0, 0, 0};
    [gDepthContext render:avg.outputImage toBitmap:px rowBytes:sizeof px bounds:CGRectMake(0, 0, 1, 1)
                   format:kCIFormatRGBAf colorSpace:NULL];
    if (!(px[0] >= 0.01f)) return nil;
    return matte;
}

static id Luma_ciInitWithData(id self, SEL _cmd, NSData *data, NSDictionary *options) {
    typedef id (*Fn)(id, SEL, NSData *, NSDictionary *);
    BOOL fromApp = FROM_APP;
    BOOL disparity = fromApp && [options[kCIImageAuxiliaryDisparity] boolValue];
    BOOL matte = fromApp && [options[kCIImageAuxiliaryPortraitEffectsMatte] boolValue];
    id result = ((Fn)gCIInitData)(self, _cmd, data, options);  // consumes self
    if (result || !(disparity || matte) || data.length == 0) return result;
    @autoreleasepool {
        CIImage *main = MainImage(data, options);
        CIImage *made = nil;
        if (main) made = disparity ? EstimatedDisparity(main) : EstimatedMatte(main);
        if (made) {
            os_log(gLumaLog, "LumaFix: estimated %{public}s for a photo without one",
                   disparity ? "disparity" : "person matte");
            return [made retain];  // init returns +1
        }
    }
    return nil;
}

#pragma mark - Self test (LUMAFIX_SELFTEST=1, simulator CI)

static CGImageRef TestImage(void) {
    size_t w = 640, h = 480;
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef c = CGBitmapContextCreate(NULL, w, h, 8, 0, cs, (CGBitmapInfo)kCGImageAlphaPremultipliedLast);
    CGColorSpaceRelease(cs);
    if (!c) return NULL;
    for (size_t y = 0; y < h; y += 8) {  // sky gradient, ground, a "sun"
        CGFloat t = (CGFloat)y / h;
        CGContextSetRGBFillColor(c, 0.2 + 0.6 * t, 0.4 + 0.3 * t, 0.9 - 0.5 * t, 1);
        CGContextFillRect(c, CGRectMake(0, y, w, 8));
    }
    CGContextSetRGBFillColor(c, 0.25, 0.35, 0.15, 1);
    CGContextFillRect(c, CGRectMake(0, 0, w, h * 0.35));
    CGContextSetRGBFillColor(c, 1, 0.8, 0.3, 1);
    CGContextFillEllipseInRect(c, CGRectMake(w * 0.6, h * 0.6, 80, 80));
    CGImageRef img = CGBitmapContextCreateImage(c);
    CGContextRelease(c);
    return img;
}

static void SelfTest(void) {
    CGImageRef img = TestImage();
    if (!img) return;
    VNCoreMLModel *model = VisionModel(YES);
    if (model) {
        VNCoreMLRequest *r = [[[VNCoreMLRequest alloc] initWithModel:model] autorelease];
        r.imageCropAndScaleOption = VNImageCropAndScaleOptionScaleFit;
        VNImageRequestHandler *h = [[[VNImageRequestHandler alloc] initWithCGImage:img options:@{}] autorelease];
        NSError *error = nil;
        LMVision v;
        CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
        BOOL ok = [h performRequests:@[ r ] error:&error] && ParseVision(r.results, &v);
        double ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000;
        if (ok) {
            int top = 0;
            for (int i = 1; i < kScenes; i++) if (v.scene[i] > v.scene[top]) top = i;
            os_log(gLumaLog, "LumaFix selftest: vision ok %.0f ms, scene #%d %.2f, aesthetic %.2f, crop z %.2f, "
                   "light z %.2f, portrait z %.2f, eyes %.2f, fused(apple 0) %.3f", ms, top, v.scene[top],
                   v.aesthetic[0], v.composition[0], v.lighting[0], v.portrait[0], v.portrait[1], FusedScore(0, &v));
        } else {
            os_log_error(gLumaLog, "LumaFix selftest: vision FAILED: %{public}@", error);
        }
    }
    NSMutableData *jpeg = [NSMutableData data];
    CGImageDestinationRef dst = CGImageDestinationCreateWithData((CFMutableDataRef)jpeg, CFSTR("public.jpeg"), 1, NULL);
    if (dst) {
        CGImageDestinationAddImage(dst, img, NULL);
        CGImageDestinationFinalize(dst);
        CFRelease(dst);
    }
    CIImage *main = MainImage(jpeg, @{kCIImageApplyOrientationProperty : @YES});
    CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
    CIImage *disp = main ? EstimatedDisparity(main) : nil;
    double ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000;
    if (disp) {
        CIFilter *mm = [CIFilter filterWithName:@"CIAreaMinMaxRed"];
        [mm setValue:disp forKey:kCIInputImageKey];
        [mm setValue:[CIVector vectorWithCGRect:disp.extent] forKey:kCIInputExtentKey];
        float px[4] = {0, 0, 0, 0};
        [gDepthContext render:mm.outputImage toBitmap:px rowBytes:sizeof px bounds:CGRectMake(0, 0, 1, 1)
                       format:kCIFormatRGBAf colorSpace:NULL];
        os_log(gLumaLog, "LumaFix selftest: depth ok %.0f ms, %.0fx%.0f, min %.3f max %.3f", ms,
               disp.extent.size.width, disp.extent.size.height, px[0], px[1]);
    } else if (LMDepthBundled()) {
        os_log_error(gLumaLog, "LumaFix selftest: depth FAILED");
    }
    CIImage *matte = main ? EstimatedMatte(main) : nil;
    os_log(gLumaLog, "LumaFix selftest: matte on a landscape %{public}s", matte ? "found a person (unexpected)" : "none (expected)");
    CGImageRelease(img);
}

#pragma mark - Install

void LMInstall(void) {
    gLoadQueue = dispatch_queue_create("com.example.LumaFix.models", DISPATCH_QUEUE_SERIAL);
    CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    gDepthContext = [[CIContext contextWithOptions:@{kCIContextWorkingColorSpace : (id)srgb,
                                                     kCIContextCacheIntermediates : @NO}] retain];
    CGColorSpaceRelease(srgb);

    Class aesthetics = NSClassFromString(@"VNImageAestheticsScoresObservation");
    if (aesthetics) gOverallScore = LumaHook(aesthetics, @selector(overallScore), (IMP)Luma_overallScore);
    gFaceQuality = LumaHook([VNFaceObservation class], @selector(faceCaptureQuality), (IMP)Luma_faceQuality);
    if (LMDepthBundled())
        gCIInitData = LumaHook([CIImage class], @selector(initWithData:options:), (IMP)Luma_ciInitWithData);

    [[NSNotificationCenter defaultCenter] addObserverForName:@"UIApplicationDidReceiveMemoryWarningNotification"
                                                      object:nil queue:nil
                                                  usingBlock:^(NSNotification *n) { DropDepth(); }];
    if (LMVisionBundled())
        dispatch_async(gLoadQueue, ^{ LoadVisionLocked(); });
    if (LMDepthBundled())
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 4 * NSEC_PER_SEC),
                       dispatch_get_global_queue(QOS_CLASS_BACKGROUND, 0), ^{
                           dispatch_async(gLoadQueue, ^{ LoadDepthLocked(); });
                       });
    os_log(gLumaLog, "LumaFix models: vision=%d depth=%d aestheticFusion=%d faces=%d depthHook=%d",
           LMVisionBundled(), LMDepthBundled(), gOverallScore != NULL, gFaceQuality != NULL, gCIInitData != NULL);
    if (getenv("LUMAFIX_SELFTEST"))
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC),
                       dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ @autoreleasepool { SelfTest(); } });
}
