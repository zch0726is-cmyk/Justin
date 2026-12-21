// LumaModels — the six on-device models, when they run, and what they feed (MRC).
//
// Models (training/hf):
//   LumaVision.mlmodelc  one CLIP ViT-B/32 pass with five heads: scene,
//                        aesthetic, composition, lighting, portrait
//   LumaDepth.mlmodelc   Depth Anything V2 Small, relative disparity
//
// What each one feeds in Luma 0.12 (only features the app already has):
//   scene        viewfinder: the keyword group of the app's classification
//                (LumaFix.m, -[VNClassifyImageRequest results]), smoothed over
//                frames with hysteresis (LumaPolicy.c)
//   aesthetic, composition, lighting, portrait
//                still analysis (burst pick, "审美复核" crop review): the app's
//                -[VNImageAestheticsScoresObservation overallScore] becomes a
//                fusion of Apple's score with these heads (luma_fused_score)
//   portrait     still analysis: -[VNFaceObservation faceCaptureQuality] is
//                lowered for faces whose eyes the model sees closed
//   depth        portrait render: a photo without camera disparity gets an
//                estimated one from -[CIImage initWithData:options:], refined
//                to the photo's edges, plus a person matte from Vision
//
// Architecture:
//   * Viewfinder passes never block the app. The app builds each analysis
//     handler from a CGImage (VisionGuide.read); the handler hook keeps that
//     image, and when a pass is due LumaVision runs on it on its own queue
//     while the app's requests run. One pass in flight; frames that arrive
//     meanwhile are skipped (latest frame wins). The scene hook reads the
//     smoothed result, so a decision is never more than one pass old.
//   * Scheduling (luma_sched): every 0.2 s at most; 0.35 s when the device is
//     warm, 1 s when hot, never when critical; doubled in Low Power Mode; and
//     never more than ~1/3 of the time by measured latency, so slow devices
//     slow down instead of stuttering.
//   * Circuit breakers: three failures in a row turn a path off for 30 s,
//     then 60 s, ... up to 5 min; the app then works exactly as 0.12.
//   * Memory: LumaVision is loaded and warmed (one prediction, so the first
//     real frame does not pay for compilation) at launch, and released 30 s
//     after the app goes to the background. LumaDepth loads only when it is
//     likely needed: after a capture, or when people fill the viewfinder; it
//     is released after 2 min unused, in the background and on a memory
//     warning. Depth and matte results are cached for re-renders (changing
//     the look re-reads the same photo).
//   * Stats line every 30 s while active ("LumaFix stats: ...").

#import <CoreImage/CoreImage.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <ImageIO/ImageIO.h>
#import <Vision/Vision.h>
#import <objc/runtime.h>
#import <os/lock.h>

#include <math.h>
#include <stdatomic.h>
#include <time.h>
#include <unistd.h>

#import "LumaFixCommon.h"
#import "LumaModels.h"
#import "LumaLens.h"
#import "LumaPolicy.h"

#if __has_feature(objc_arc)
#error "LumaModels.m must be compiled with -fno-objc-arc"
#endif

enum { kDepthW = 518, kDepthH = 392, kRefineLongSide = 1024, kCacheEntries = 4 };
static const double kDepthIdle = 120, kBackgroundRelease = 30, kStatsEvery = 30;

static double Now(void) { return (double)clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1e9; }

#pragma mark - Policy state (gPolicyLock)

static os_unfair_lock gPolicyLock = OS_UNFAIR_LOCK_INIT;
static luma_sched gLive, gStill, gFaces, gDepthSched;
static luma_tracker gTracker;
static unsigned gDepthCacheHits, gStatsLogged;

#pragma mark - Model store

static dispatch_queue_t gLoadQueue;  // loads, unloads, timers
static dispatch_queue_t gLiveQueue;  // viewfinder passes
static os_unfair_lock gStoreLock = OS_UNFAIR_LOCK_INIT;
static VNCoreMLModel *gVision;
static MLModel *gDepth;
static BOOL gVisionFailed, gDepthFailed;
static double gDepthLastUse;
static atomic_int gDepthLoading, gBackgroundGeneration;

static NSURL *Bundled(NSString *name) {
    return [[NSBundle mainBundle] URLForResource:name withExtension:@"mlmodelc"];
}

// Asked on every Vision call from the app: look the bundle up once.
BOOL LMVisionBundled(void) {
    static BOOL bundled;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ bundled = Bundled(@"LumaVision") != nil; });
    return bundled;
}

BOOL LMDepthBundled(void) {
    static BOOL bundled;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ bundled = Bundled(@"LumaDepth") != nil; });
    return bundled;
}

static MLModel *LoadML(NSString *name) {
    NSURL *url = Bundled(name);
    if (!url) return nil;
    MLModelConfiguration *config = [[[MLModelConfiguration alloc] init] autorelease];
    config.computeUnits = MLComputeUnitsAll;  // Neural Engine where available
    NSError *error = nil;
    double t0 = Now();
    MLModel *model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
    if (!model) os_log_error(gLumaLog, "LumaFix: %{public}@ failed to load: %{public}@", name, error);
    else os_log(gLumaLog, "LumaFix: %{public}@ loaded in %.0f ms", name, (Now() - t0) * 1000);
    return model;
}

static BOOL RunVision(VNCoreMLModel *model, CGImageRef image, LumaVisionOut *out);

static CGImageRef NewGrayImage(size_t w, size_t h, CGFloat level) {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef c = CGBitmapContextCreate(NULL, w, h, 8, 0, cs, (CGBitmapInfo)kCGImageAlphaPremultipliedLast);
    CGColorSpaceRelease(cs);
    if (!c) return NULL;
    CGContextSetRGBFillColor(c, level, level, level, 1);
    CGContextFillRect(c, CGRectMake(0, 0, w, h));
    CGImageRef img = CGBitmapContextCreateImage(c);
    CGContextRelease(c);
    return img;
}

static void LoadVisionLocked(void) {  // on gLoadQueue
    os_unfair_lock_lock(&gStoreLock);
    BOOL skip = gVision || gVisionFailed;
    os_unfair_lock_unlock(&gStoreLock);
    if (skip) return;
    MLModel *ml = LoadML(@"LumaVision");
    NSError *error = nil;
    VNCoreMLModel *vn = ml ? [VNCoreMLModel modelForMLModel:ml error:&error] : nil;
    if (vn) {  // warm-up: the first prediction compiles the compute plan
        CGImageRef gray = NewGrayImage(64, 64, 0.5);
        LumaVisionOut v;
        double t0 = Now();
        BOOL ok = gray && RunVision(vn, gray, &v);
        if (gray) CGImageRelease(gray);
        os_log(gLumaLog, "LumaFix: LumaVision warm-up %{public}s in %.0f ms", ok ? "done" : "FAILED",
               (Now() - t0) * 1000);
    }
    os_unfair_lock_lock(&gStoreLock);
    if (vn) gVision = [vn retain];
    else gVisionFailed = YES;
    os_unfair_lock_unlock(&gStoreLock);
}

static void LoadDepthLocked(void) {  // on gLoadQueue
    os_unfair_lock_lock(&gStoreLock);
    BOOL skip = gDepth || gDepthFailed;
    os_unfair_lock_unlock(&gStoreLock);
    if (!skip) {
        MLModel *ml = LoadML(@"LumaDepth");
        os_unfair_lock_lock(&gStoreLock);
        if (ml) {
            gDepth = [ml retain];
            gDepthLastUse = Now();
        } else {
            gDepthFailed = YES;
        }
        os_unfair_lock_unlock(&gStoreLock);
    }
    atomic_store(&gDepthLoading, 0);
}

/// The loaded model, or nil. A model that is not loaded yet starts loading in
/// the background and the caller carries on without it (or waits, for the
/// self-test).
static VNCoreMLModel *VisionModel(BOOL wait) {
    os_unfair_lock_lock(&gStoreLock);
    VNCoreMLModel *m = [[gVision retain] autorelease];
    BOOL failed = gVisionFailed;
    os_unfair_lock_unlock(&gStoreLock);
    if (m || failed || !LMVisionBundled()) return m;
    if (wait) {
        dispatch_sync(gLoadQueue, ^{ LoadVisionLocked(); });
        os_unfair_lock_lock(&gStoreLock);
        m = [[gVision retain] autorelease];
        os_unfair_lock_unlock(&gStoreLock);
    } else {
        dispatch_async(gLoadQueue, ^{ LoadVisionLocked(); });
    }
    return m;
}

static void PrefetchDepth(void) {
    if (!LMDepthBundled()) return;
    os_unfair_lock_lock(&gStoreLock);
    BOOL needed = !gDepth && !gDepthFailed;
    os_unfair_lock_unlock(&gStoreLock);
    if (needed && atomic_exchange(&gDepthLoading, 1) == 0) dispatch_async(gLoadQueue, ^{ LoadDepthLocked(); });
}

static MLModel *DepthModel(void) {  // portrait renders wait: they are off the viewfinder path
    if (!LMDepthBundled()) return nil;
    os_unfair_lock_lock(&gStoreLock);
    MLModel *m = [[gDepth retain] autorelease];
    BOOL failed = gDepthFailed;
    os_unfair_lock_unlock(&gStoreLock);
    if (m || failed) return m;
    atomic_store(&gDepthLoading, 1);
    dispatch_sync(gLoadQueue, ^{ LoadDepthLocked(); });
    os_unfair_lock_lock(&gStoreLock);
    m = [[gDepth retain] autorelease];
    os_unfair_lock_unlock(&gStoreLock);
    return m;
}

static void ClearDepthCache(void);

static void DropDepth(const char *why) {
    dispatch_async(gLoadQueue, ^{
        os_unfair_lock_lock(&gStoreLock);
        MLModel *old = gDepth;
        gDepth = nil;
        os_unfair_lock_unlock(&gStoreLock);
        if (old) os_log(gLumaLog, "LumaFix: LumaDepth released (%{public}s)", why);
        [old release];
    });
    ClearDepthCache();
}

static void DropVision(void) {
    dispatch_async(gLoadQueue, ^{
        os_unfair_lock_lock(&gStoreLock);
        VNCoreMLModel *old = gVision;
        gVision = nil;
        os_unfair_lock_unlock(&gStoreLock);
        if (old) os_log(gLumaLog, "LumaFix: LumaVision released (background)");
        [old release];
    });
}

#pragma mark - Running LumaVision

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

static BOOL ParseVision(NSArray *results, LumaVisionOut *out) {
    BOOL ok = CopyOutput(results, @"scene", out->scene, LUMA_SCENES) &&
              CopyOutput(results, @"aesthetic", out->aesthetic, 3) &&
              CopyOutput(results, @"composition", out->composition, 8) &&
              CopyOutput(results, @"lighting", out->lighting, 14) &&
              CopyOutput(results, @"portrait", out->portrait, 2);
    // Optional (models exported before the framing head have none).
    if (ok && !CopyOutput(results, @"framing", out->framing, 4))
        for (int i = 0; i < 4; i++) out->framing[i] = NAN;
    return ok;
}

static VNCoreMLRequest *VisionRequest(VNCoreMLModel *model) {
    VNCoreMLRequest *r = [[[VNCoreMLRequest alloc] initWithModel:model] autorelease];
    r.imageCropAndScaleOption = VNImageCropAndScaleOptionScaleFit;  // whole frame, as trained
    return r;
}

/// One pass on an image of our own (from the dylib, so the hooks pass it through).
static BOOL RunVision(VNCoreMLModel *model, CGImageRef image, LumaVisionOut *out) {
    VNCoreMLRequest *r = VisionRequest(model);
    VNImageRequestHandler *h = [[[VNImageRequestHandler alloc] initWithCGImage:image options:@{}] autorelease];
    NSError *error = nil;
    return [h performRequests:@[ r ] error:&error] && ParseVision(r.results, out);
}

#pragma mark - Viewfinder (asynchronous)

static const void *kFrameKey = &kFrameKey;
static IMP gHandlerInitCG;

/// Keeps the CGImage of each handler the app makes, for the viewfinder pass.
static os_unfair_lock gLatestLock = OS_UNFAIR_LOCK_INIT;
static CGImageRef gLatestFrame;  // the app's latest viewfinder frame (for tap-to-compose)

static id Luma_handlerInitCG(id self, SEL _cmd, CGImageRef image, NSDictionary *options) {
    BOOL fromApp = FROM_APP;
    id handler = ((id(*)(id, SEL, CGImageRef, NSDictionary *))gHandlerInitCG)(self, _cmd, image, options);
    if (handler && fromApp && image) {
        objc_setAssociatedObject(handler, kFrameKey, (id)image, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
        // viewfinder frames are small; full-size stills (12 MP and up) are not frames
        if (MAX(CGImageGetWidth(image), CGImageGetHeight(image)) <= 2000) {
            CGImageRetain(image);
            os_unfair_lock_lock(&gLatestLock);
            CGImageRef old = gLatestFrame;
            gLatestFrame = image;
            os_unfair_lock_unlock(&gLatestLock);
            if (old) CGImageRelease(old);
        }
    }
    return handler;
}

CGImageRef LMCopyLatestFrame(void) {
    os_unfair_lock_lock(&gLatestLock);
    CGImageRef f = gLatestFrame ? CGImageRetain(gLatestFrame) : NULL;
    os_unfair_lock_unlock(&gLatestLock);
    return f;
}

static void ReleaseLiveSlot(void) {
    os_unfair_lock_lock(&gPolicyLock);
    gLive.in_flight = 0;
    os_unfair_lock_unlock(&gPolicyLock);
}

static void SubmitLive(CGImageRef frame) {
    double now = Now();
    NSProcessInfo *p = [NSProcessInfo processInfo];
    int thermal = (int)p.thermalState, lowPower = p.isLowPowerModeEnabled;
    os_unfair_lock_lock(&gPolicyLock);
    int go = luma_sched_begin_live(&gLive, now, thermal, lowPower);
    os_unfair_lock_unlock(&gPolicyLock);
    if (!go) return;
    VNCoreMLModel *model = VisionModel(NO);
    if (!model) {  // still loading: give the slot back
        ReleaseLiveSlot();
        return;
    }
    [model retain];
    CGImageRetain(frame);
    dispatch_async(gLiveQueue, ^{
        @autoreleasepool {
            LumaVisionOut v;
            BOOL ok = RunVision(model, frame, &v);
            CGImageRelease(frame);
            [model release];
            float people = 0;
            os_unfair_lock_lock(&gPolicyLock);
            luma_sched_end(&gLive, now, Now(), ok);
            if (ok) {
                luma_tracker_update(&gTracker, v.scene, now);
                people = luma_tracker_people(&gTracker, now);
            }
            os_unfair_lock_unlock(&gPolicyLock);
            if (ok) LLObserve(v.framing);
            if (people > 0.6f) PrefetchDepth();  // a portrait is likely next
        }
    });
}

BOOL LMRunVisionOnImage(CGImageRef image, LumaVisionOut *out) {
    VNCoreMLModel *model = VisionModel(NO);
    if (!model || !image) return NO;
    [model retain];
    BOOL ok;
    @autoreleasepool {
        ok = RunVision(model, image, out);
    }
    [model release];
    return ok;
}

int LMSceneDecision(void) {
    os_unfair_lock_lock(&gPolicyLock);
    int d = luma_tracker_decision(&gTracker, Now());
    os_unfair_lock_unlock(&gPolicyLock);
    return d;
}

#pragma mark - Aesthetic fusion (still analysis)

static const void *kScoreKey = &kScoreKey;
static IMP gOverallScore;

static float OriginalOverall(id obs) {
    return ((float (*)(id, SEL))gOverallScore)(obs, @selector(overallScore));
}

static void AttachScores(VNRequest *aesthetics, const LumaVisionOut *v) {
    for (id obs in aesthetics.results) {
        float fused = luma_fused_score(OriginalOverall(obs), v);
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
    return CGRectIntersection(CGRectMake(cx - w / 2, cy - h / 2, w, h), CGRectMake(0, 0, 1, 1));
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
        // Small faces: the eyes are a few pixels, the head would only guess.
        if (!luma_face_eligible(face.boundingBox.size.width, face.boundingBox.size.height)) continue;
        VNCoreMLRequest *r = VisionRequest(model);
        r.regionOfInterest = PaddedFace(face.boundingBox);
        [requests addObject:r];
        [targets addObject:face];
    }
    if (requests.count == 0) return;
    double t0 = Now();
    os_unfair_lock_lock(&gPolicyLock);
    int go = luma_sched_begin_demand(&gFaces, t0);
    os_unfair_lock_unlock(&gPolicyLock);
    if (!go) return;
    NSError *error = nil;
    BOOL ok = perform(requests, &error);
    for (NSUInteger i = 0; ok && i < requests.count; i++) {
        float portrait[2];
        if (!CopyOutput(((VNRequest *)requests[i]).results, @"portrait", portrait, 2)) continue;
        VNFaceObservation *face = targets[i];
        float fused = luma_face_quality(OriginalFaceQuality(face).floatValue, portrait[1]);
        objc_setAssociatedObject(face, kFaceKey, @(fused), OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    }
    os_unfair_lock_lock(&gPolicyLock);
    luma_sched_end(&gFaces, t0, Now(), ok);
    os_unfair_lock_unlock(&gPolicyLock);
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
    double started = Now();

    // Viewfinder: on the handler's own frame, in parallel with the app's requests.
    VNCoreMLRequest *inlineLive = nil;
    if (classify && !aesthetics) {
        CGImageRef frame = (CGImageRef)objc_getAssociatedObject(handler, kFrameKey);
        if (frame) {
            SubmitLive(frame);
        } else {  // a handler we did not see being made: run inline, still scheduled
            NSProcessInfo *p = [NSProcessInfo processInfo];
            os_unfair_lock_lock(&gPolicyLock);
            int go = luma_sched_begin_live(&gLive, started, (int)p.thermalState, p.isLowPowerModeEnabled);
            os_unfair_lock_unlock(&gPolicyLock);
            VNCoreMLModel *model = go ? VisionModel(NO) : nil;
            if (model) inlineLive = VisionRequest(model);
            else if (go) ReleaseLiveSlot();
        }
    }
    // Still analysis: the score is read right after this call, so inline.
    VNCoreMLRequest *still = nil;
    if (aesthetics && gOverallScore) {
        os_unfair_lock_lock(&gPolicyLock);
        int go = luma_sched_begin_demand(&gStill, started);
        os_unfair_lock_unlock(&gPolicyLock);
        VNCoreMLModel *model = go ? VisionModel(NO) : nil;
        if (model) still = VisionRequest(model);
        PrefetchDepth();  // a photo was taken: the portrait render may follow
    }
    if (inlineLive) requests = [requests arrayByAddingObject:inlineLive];
    if (still) requests = [requests arrayByAddingObject:still];

    BOOL ok = perform(requests, error);

    LumaVisionOut v;
    if (inlineLive) {
        BOOL parsed = ok && ParseVision(inlineLive.results, &v);
        os_unfair_lock_lock(&gPolicyLock);
        luma_sched_end(&gLive, started, Now(), parsed);
        if (parsed) luma_tracker_update(&gTracker, v.scene, started);
        os_unfair_lock_unlock(&gPolicyLock);
        if (parsed) LLObserve(v.framing);
    }
    if (still) {
        BOOL parsed = ok && ParseVision(still.results, &v);
        if (parsed) AttachScores(aesthetics, &v);
        os_unfair_lock_lock(&gPolicyLock);
        luma_sched_end(&gStill, started, Now(), parsed);
        os_unfair_lock_unlock(&gPolicyLock);
    }
    if (ok && faces && gFaceQuality) RefineFaces(faces, perform);
    return ok;
}

#pragma mark - Depth for the portrait render

static IMP gCIInitData;
static CIContext *gDepthContext;  // sRGB, for the model input
static CIContext *gRawContext;    // no colour management: disparity values pass through untouched

static CIImage *MainImage(NSData *data, NSDictionary *options) {
    NSMutableDictionary *o = options ? [[options mutableCopy] autorelease] : [NSMutableDictionary dictionary];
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

/// The model's output copied into a DisparityFloat32 buffer (strides respected:
/// half-precision outputs can have padded rows).
static CIImage *DisparityImage(MLMultiArray *d) {
    NSUInteger dims = d.shape.count;
    if (dims < 2 || d.shape[dims - 2].integerValue != kDepthH || d.shape[dims - 1].integerValue != kDepthW) {
        os_log_error(gLumaLog, "LumaFix: unexpected depth shape %{public}@", d.shape);
        return nil;
    }
    NSInteger sy = d.strides[dims - 2].integerValue, sx = d.strides[dims - 1].integerValue;
    CVPixelBufferRef disp = NewBuffer(kDepthW, kDepthH, kCVPixelFormatType_DisparityFloat32);
    if (!disp) return nil;
    CVPixelBufferLockBaseAddress(disp, 0);
    uint8_t *base = CVPixelBufferGetBaseAddress(disp);
    size_t stride = CVPixelBufferGetBytesPerRow(disp);
    MLMultiArrayDataType type = d.dataType;
    __block BOOL finite = YES;
    [d getBytesWithHandler:^(const void *bytes, NSInteger size) {
        for (int y = 0; y < kDepthH; y++) {
            float *row = (float *)(base + y * stride);
            for (int x = 0; x < kDepthW; x++) {
                NSInteger i = (NSInteger)y * sy + (NSInteger)x * sx;
                float v = type == MLMultiArrayDataTypeFloat16 ? (float)((const _Float16 *)bytes)[i]
                        : type == MLMultiArrayDataTypeDouble  ? (float)((const double *)bytes)[i]
                                                              : ((const float *)bytes)[i];
                if (!isfinite(v)) { finite = NO; v = 0; }
                row[x] = v;
            }
        }
    }];
    CVPixelBufferUnlockBaseAddress(disp, 0);
    CIImage *map = finite ? [CIImage imageWithCVPixelBuffer:disp] : nil;
    CVPixelBufferRelease(disp);
    return map;
}

/// Upsamples the disparity to (at most) 1024 px on the long side, guided by the
/// photo, so the blur follows the subject's real edges instead of the model's
/// 518 x 392 grid. Returns nil if anything fails (the coarse map is used then).
static CIImage *RefineToEdges(CIImage *coarse, CIImage *main) {
    CGRect ext = main.extent;
    double scale = fmin(1.0, kRefineLongSide / fmax(ext.size.width, ext.size.height));
    size_t gw = (size_t)lround(ext.size.width * scale), gh = (size_t)lround(ext.size.height * scale);
    CIFilter *up = [CIFilter filterWithName:@"CIEdgePreserveUpsampleFilter"];
    if (!up || gw < 8 || gh < 8) return nil;
    CIImage *guide = [main imageByApplyingTransform:CGAffineTransformMakeTranslation(-ext.origin.x, -ext.origin.y)];
    guide = [guide imageByApplyingFilter:@"CILanczosScaleTransform"
                     withInputParameters:@{kCIInputScaleKey : @(scale), kCIInputAspectRatioKey : @1.0}];
    guide = [[guide imageByClampingToExtent] imageByCroppingToRect:CGRectMake(0, 0, gw, gh)];
    [up setValue:guide forKey:kCIInputImageKey];
    [up setValue:coarse forKey:@"inputSmallImage"];
    CIImage *fine = up.outputImage;
    if (!fine) return nil;

    size_t rowBytes = gw * 4 * sizeof(float);
    float *rgba = malloc(rowBytes * gh);
    CVPixelBufferRef disp = rgba ? NewBuffer(gw, gh, kCVPixelFormatType_DisparityFloat32) : NULL;
    if (!disp) {
        free(rgba);
        return nil;
    }
    [gRawContext render:fine toBitmap:rgba rowBytes:rowBytes bounds:CGRectMake(0, 0, gw, gh)
                 format:kCIFormatRGBAf colorSpace:NULL];
    CVPixelBufferLockBaseAddress(disp, 0);
    uint8_t *base = CVPixelBufferGetBaseAddress(disp);
    size_t stride = CVPixelBufferGetBytesPerRow(disp);
    BOOL finite = YES;
    float lo = INFINITY, hi = -INFINITY;
    for (size_t y = 0; y < gh; y++) {
        float *row = (float *)(base + y * stride);
        const float *src = rgba + y * gw * 4;
        for (size_t x = 0; x < gw; x++) {
            float v = src[4 * x];
            if (!isfinite(v)) { finite = NO; v = 0; }
            v = v < 0 ? 0 : v > 1 ? 1 : v;  // the guided filter can overshoot a little
            lo = fminf(lo, v);
            hi = fmaxf(hi, v);
            row[x] = v;
        }
    }
    CVPixelBufferUnlockBaseAddress(disp, 0);
    free(rgba);
    // A flat result means the render did not happen: keep the coarse map.
    CIImage *map = (finite && hi - lo > 1e-3f) ? [CIImage imageWithCVPixelBuffer:disp] : nil;
    CVPixelBufferRelease(disp);
    return map;
}

/// Estimated disparity for `main` (relative, nearest = 1, far = 0), in the
/// main image's orientation, extent origin at 0.
static CIImage *EstimatedDisparity(CIImage *main) {
    CGRect ext = main.extent;
    if (CGRectIsEmpty(ext) || CGRectIsInfinite(ext)) return nil;
    double t0 = Now();
    os_unfair_lock_lock(&gPolicyLock);
    int go = luma_sched_begin_demand(&gDepthSched, t0);
    os_unfair_lock_unlock(&gPolicyLock);
    MLModel *model = go ? DepthModel() : nil;
    if (!model) return nil;
    os_unfair_lock_lock(&gStoreLock);
    gDepthLastUse = Now();
    os_unfair_lock_unlock(&gStoreLock);

    BOOL portrait = ext.size.height > ext.size.width;
    CIImage *input = [main imageByApplyingTransform:CGAffineTransformMakeTranslation(-ext.origin.x, -ext.origin.y)];
    if (portrait) input = [input imageByApplyingCGOrientation:kCGImagePropertyOrientationRight];
    CGRect inExt = input.extent;
    input = [input imageByApplyingTransform:CGAffineTransformMakeTranslation(-inExt.origin.x, -inExt.origin.y)];
    input = [input imageByApplyingTransform:CGAffineTransformMakeScale(kDepthW / inExt.size.width,
                                                                       kDepthH / inExt.size.height)];
    CIImage *map = nil;
    CVPixelBufferRef rgb = NewBuffer(kDepthW, kDepthH, kCVPixelFormatType_32BGRA);
    if (rgb) {
        CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        [gDepthContext render:input toCVPixelBuffer:rgb bounds:CGRectMake(0, 0, kDepthW, kDepthH) colorSpace:srgb];
        CGColorSpaceRelease(srgb);
        NSError *error = nil;
        MLDictionaryFeatureProvider *fp = [[[MLDictionaryFeatureProvider alloc]
            initWithDictionary:@{@"image" : [MLFeatureValue featureValueWithPixelBuffer:rgb]} error:&error] autorelease];
        CVPixelBufferRelease(rgb);
        id<MLFeatureProvider> out = fp ? [model predictionFromFeatures:fp error:&error] : nil;
        MLMultiArray *d = [out featureValueForName:@"disparity"].multiArrayValue;
        if (d) map = DisparityImage(d);
        else os_log_error(gLumaLog, "LumaFix: depth prediction failed: %{public}@", error);
    }
    if (map) {
        if (portrait) map = [map imageByApplyingCGOrientation:kCGImagePropertyOrientationLeft];
        CGRect m = map.extent;
        map = [map imageByApplyingTransform:CGAffineTransformMakeTranslation(-m.origin.x, -m.origin.y)];
        CIImage *fine = RefineToEdges(map, main);
        if (fine) map = fine;
    }
    os_unfair_lock_lock(&gPolicyLock);
    luma_sched_end(&gDepthSched, t0, Now(), map != nil);
    os_unfair_lock_unlock(&gPolicyLock);
    return map;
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
    [gRawContext render:avg.outputImage toBitmap:px rowBytes:sizeof px bounds:CGRectMake(0, 0, 1, 1)
                 format:kCIFormatRGBAf colorSpace:NULL];
    return px[0] >= 0.01f ? matte : nil;
}

#pragma mark - Depth / matte cache (re-renders of the same photo)

static os_unfair_lock gCacheLock = OS_UNFAIR_LOCK_INIT;
static NSMutableArray *gCache;  // of @[key, kind, image], newest last

/// Content fingerprint: the app may wrap the same photo in a new NSData.
static uint64_t Fingerprint(NSData *data) {
    uint64_t h = 1469598103934665603ULL ^ (uint64_t)data.length;
    const uint8_t *b = data.bytes;
    NSUInteger n = data.length, win = 4096;
    NSUInteger starts[3] = {0, n > win ? (n - win) / 2 : 0, n > win ? n - win : 0};
    for (int k = 0; k < 3; k++)
        for (NSUInteger i = starts[k]; i < starts[k] + win && i < n; i++) h = (h ^ b[i]) * 1099511628211ULL;
    return h;
}

static CIImage *CacheGet(uint64_t key, int kind) {
    CIImage *found = nil;
    os_unfair_lock_lock(&gCacheLock);
    for (NSArray *e in gCache)
        if ([e[0] unsignedLongLongValue] == key && [e[1] intValue] == kind) found = [[e[2] retain] autorelease];
    os_unfair_lock_unlock(&gCacheLock);
    return found;
}

static void CachePut(uint64_t key, int kind, CIImage *image) {
    NSArray *entry = @[ @(key), @(kind), image ];
    os_unfair_lock_lock(&gCacheLock);
    if (!gCache) gCache = [[NSMutableArray alloc] init];
    [gCache addObject:entry];
    while (gCache.count > kCacheEntries) [gCache removeObjectAtIndex:0];
    os_unfair_lock_unlock(&gCacheLock);
}

static void ClearDepthCache(void) {
    os_unfair_lock_lock(&gCacheLock);
    [gCache removeAllObjects];
    os_unfair_lock_unlock(&gCacheLock);
}

enum { kKindDisparity = 1, kKindMatte = 2 };

static CIImage *Estimate(NSData *data, NSDictionary *options, int kind) {
    uint64_t key = Fingerprint(data);
    CIImage *made = CacheGet(key, kind);
    if (made) {
        os_unfair_lock_lock(&gPolicyLock);
        gDepthCacheHits++;
        os_unfair_lock_unlock(&gPolicyLock);
        return made;
    }
    CIImage *main = MainImage(data, options);
    if (!main) return nil;
    made = kind == kKindDisparity ? EstimatedDisparity(main) : EstimatedMatte(main);
    if (made) CachePut(key, kind, made);
    return made;
}

static id Luma_ciInitWithData(id self, SEL _cmd, NSData *data, NSDictionary *options) {
    typedef id (*Fn)(id, SEL, NSData *, NSDictionary *);
    BOOL fromApp = FROM_APP;
    BOOL disparity = fromApp && [options[kCIImageAuxiliaryDisparity] boolValue];
    BOOL matte = fromApp && [options[kCIImageAuxiliaryPortraitEffectsMatte] boolValue];
    id result = ((Fn)gCIInitData)(self, _cmd, data, options);  // consumes self
    if (result || !(disparity || matte) || data.length == 0) return result;
    @autoreleasepool {
        CIImage *made = Estimate(data, options, disparity ? kKindDisparity : kKindMatte);
        if (made) {
            os_log(gLumaLog, "LumaFix: estimated %{public}s (%.0fx%.0f) for a photo without one",
                   disparity ? "disparity" : "person matte", made.extent.size.width, made.extent.size.height);
            return [made retain];  // init returns +1
        }
    }
    return nil;
}

#pragma mark - Lifecycle, stats

static void LogStats(BOOL force) {
    os_unfair_lock_lock(&gPolicyLock);
    unsigned total = gLive.runs + gStill.runs + gFaces.runs + gDepthSched.runs + gLive.failures;
    BOOL changed = total != gStatsLogged;
    gStatsLogged = total;
    luma_sched l = gLive, s = gStill, f = gFaces, d = gDepthSched;
    unsigned hits = gDepthCacheHits;
    int decision = luma_tracker_decision(&gTracker, Now());
    os_unfair_lock_unlock(&gPolicyLock);
    if (!changed && !force) return;
    NSProcessInfo *p = [NSProcessInfo processInfo];
    double interval = luma_sched_interval(&l, (int)p.thermalState, p.isLowPowerModeEnabled);
    unsigned holds, switches;
    int lens;
    LLStats(&holds, &switches, &lens);
    os_log(gLumaLog,
           "LumaFix stats: live %u runs %.0f ms (interval %.0f ms, skipped %u busy %u early, %u failed), "
           "scene group %d; still %u %.0f ms; faces %u %.0f ms; depth %u %.0f ms, %u cache hits; "
           "lens %d (%u switches, %u holds); thermal %ld lowPower %d",
           l.runs, l.latency * 1000, interval * 1000, l.skipped_busy, l.skipped_early, l.failures, decision,
           s.runs, s.latency * 1000, f.runs, f.latency * 1000, d.runs, d.latency * 1000, hits, lens, switches,
           holds, (long)p.thermalState, (int)p.isLowPowerModeEnabled);
}

static void StartTimers(void) {
    dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, gLoadQueue);
    dispatch_source_set_timer(timer, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(kStatsEvery * NSEC_PER_SEC)),
                              (uint64_t)(kStatsEvery * NSEC_PER_SEC), 5 * NSEC_PER_SEC);
    dispatch_source_set_event_handler(timer, ^{
        LogStats(NO);
        os_unfair_lock_lock(&gStoreLock);
        BOOL idle = gDepth && Now() - gDepthLastUse > kDepthIdle;
        os_unfair_lock_unlock(&gStoreLock);
        if (idle) DropDepth("unused for 2 min");
    });
    dispatch_resume(timer);  // lives as long as the app
}

static void ObserveLifecycle(void) {
    NSNotificationCenter *nc = [NSNotificationCenter defaultCenter];
    [nc addObserverForName:@"UIApplicationDidReceiveMemoryWarningNotification" object:nil queue:nil
                usingBlock:^(NSNotification *n) { DropDepth("memory warning"); }];
    [nc addObserverForName:@"UIApplicationDidEnterBackgroundNotification" object:nil queue:nil
                usingBlock:^(NSNotification *n) {
                    DropDepth("background");
                    os_unfair_lock_lock(&gPolicyLock);
                    luma_tracker_reset(&gTracker);
                    os_unfair_lock_unlock(&gPolicyLock);
                    LLReset();
                    int generation = atomic_fetch_add(&gBackgroundGeneration, 1) + 1;
                    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(kBackgroundRelease * NSEC_PER_SEC)),
                                   gLoadQueue, ^{
                                       if (atomic_load(&gBackgroundGeneration) == generation) DropVision();
                                   });
                }];
    [nc addObserverForName:@"UIApplicationWillEnterForegroundNotification" object:nil queue:nil
                usingBlock:^(NSNotification *n) {
                    atomic_fetch_add(&gBackgroundGeneration, 1);  // cancels a pending release
                    if (LMVisionBundled()) dispatch_async(gLoadQueue, ^{ LoadVisionLocked(); });
                }];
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
        LumaVisionOut v;
        double t0 = Now();
        BOOL ok = RunVision(model, img, &v);
        double ms = (Now() - t0) * 1000;
        if (ok) {
            int top = 0;
            for (int i = 1; i < LUMA_SCENES; i++) if (v.scene[i] > v.scene[top]) top = i;
            os_log(gLumaLog, "LumaFix selftest: vision ok %.0f ms, scene #%d %.2f, aesthetic %.2f, crop z %.2f, "
                   "light z %.2f, portrait z %.2f, eyes %.2f, fused(apple 0) %.3f, framing view %.2f zoom %.2f "
                   "wider %.2f tighter %.2f", ms, top, v.scene[top],
                   v.aesthetic[0], v.composition[0], v.lighting[0], v.portrait[0], v.portrait[1],
                   luma_fused_score(0, &v), v.framing[0], v.framing[1], v.framing[2], v.framing[3]);
            if (!isfinite(v.framing[0])) os_log_error(gLumaLog, "LumaFix selftest: framing FAILED (no output)");
        } else {
            os_log_error(gLumaLog, "LumaFix selftest: vision FAILED");
        }
        // Viewfinder: 30 fps for 3 s through the asynchronous path (long enough for two passes even when
        // the simulator's CPU makes a pass take ~0.4 s and the scheduler waits 3x that between passes).
        os_unfair_lock_lock(&gPolicyLock);
        unsigned before = gLive.runs;
        os_unfair_lock_unlock(&gPolicyLock);
        double start = Now();
        for (int f = 0; f < 90; f++) {
            SubmitLive(img);
            double wait = start + (f + 1) / 30.0 - Now();
            if (wait > 0) usleep((useconds_t)(wait * 1e6));
        }
        dispatch_sync(gLiveQueue, ^{});
        os_unfair_lock_lock(&gPolicyLock);
        unsigned runs = gLive.runs - before, busy = gLive.skipped_busy;
        double lat = gLive.latency;
        int decision = luma_tracker_decision(&gTracker, Now());
        os_unfair_lock_unlock(&gPolicyLock);
        if (runs >= 2)
            os_log(gLumaLog, "LumaFix selftest: live ok, %u passes for 90 frames, %.0f ms each, %u skipped busy, "
                   "scene group %d", runs, lat * 1000, busy, decision);
        else
            os_log_error(gLumaLog, "LumaFix selftest: live FAILED, %u passes for 90 frames", runs);
    }
    NSMutableData *jpeg = [NSMutableData data];
    CGImageDestinationRef dst = CGImageDestinationCreateWithData((CFMutableDataRef)jpeg, CFSTR("public.jpeg"), 1, NULL);
    if (dst) {
        CGImageDestinationAddImage(dst, img, NULL);
        CGImageDestinationFinalize(dst);
        CFRelease(dst);
    }
    NSDictionary *opts = @{kCIImageApplyOrientationProperty : @YES, kCIImageAuxiliaryDisparity : @YES};
    if (LMDepthBundled()) {
        double t0 = Now();
        CIImage *disp = Estimate(jpeg, opts, kKindDisparity);
        double ms = (Now() - t0) * 1000;
        t0 = Now();
        CIImage *again = Estimate(jpeg, opts, kKindDisparity);
        double ms2 = (Now() - t0) * 1000;
        if (disp) {
            CIFilter *mm = [CIFilter filterWithName:@"CIAreaMinMaxRed"];
            [mm setValue:disp forKey:kCIInputImageKey];
            [mm setValue:[CIVector vectorWithCGRect:disp.extent] forKey:kCIInputExtentKey];
            float px[4] = {0, 0, 0, 0};
            [gRawContext render:mm.outputImage toBitmap:px rowBytes:sizeof px bounds:CGRectMake(0, 0, 1, 1)
                         format:kCIFormatRGBAf colorSpace:NULL];
            os_log(gLumaLog, "LumaFix selftest: depth ok %.0f ms, %.0fx%.0f (refined to the photo), min %.3f "
                   "max %.3f; cached re-read %.1f ms %{public}s", ms, disp.extent.size.width,
                   disp.extent.size.height, px[0], px[1], ms2, again == disp ? "hit" : "MISS");
            if (again != disp) os_log_error(gLumaLog, "LumaFix selftest: depth cache FAILED");
        } else {
            os_log_error(gLumaLog, "LumaFix selftest: depth FAILED");
        }
    }
    CIImage *main = MainImage(jpeg, @{kCIImageApplyOrientationProperty : @YES});
    CIImage *matte = main ? EstimatedMatte(main) : nil;
    os_log(gLumaLog, "LumaFix selftest: matte on a landscape %{public}s",
           matte ? "found a person (unexpected)" : "none (expected)");
    CGImageRelease(img);
    LogStats(YES);
}

#pragma mark - Install

void LMInstall(void) {
    gLoadQueue = dispatch_queue_create("com.example.LumaFix.models", DISPATCH_QUEUE_SERIAL);
    gLiveQueue = dispatch_queue_create("com.example.LumaFix.live",
                                       dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,
                                                                               QOS_CLASS_UTILITY, 0));
    luma_tracker_reset(&gTracker);
    CGColorSpaceRef srgb = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    gDepthContext = [[CIContext contextWithOptions:@{kCIContextWorkingColorSpace : (id)srgb,
                                                     kCIContextCacheIntermediates : @NO}] retain];
    CGColorSpaceRelease(srgb);
    gRawContext = [[CIContext contextWithOptions:@{kCIContextWorkingColorSpace : [NSNull null],
                                                   kCIContextOutputColorSpace : [NSNull null],
                                                   kCIContextWorkingFormat : @(kCIFormatRGBAf),
                                                   kCIContextCacheIntermediates : @NO}] retain];

    if (LMVisionBundled()) {
        Class aesthetics = NSClassFromString(@"VNImageAestheticsScoresObservation");
        if (aesthetics) gOverallScore = LumaHook(aesthetics, @selector(overallScore), (IMP)Luma_overallScore);
        gFaceQuality = LumaHook([VNFaceObservation class], @selector(faceCaptureQuality), (IMP)Luma_faceQuality);
        gHandlerInitCG = LumaHook([VNImageRequestHandler class], @selector(initWithCGImage:options:),
                                  (IMP)Luma_handlerInitCG);
        dispatch_async(gLoadQueue, ^{ LoadVisionLocked(); });
    }
    if (LMDepthBundled())
        gCIInitData = LumaHook([CIImage class], @selector(initWithData:options:), (IMP)Luma_ciInitWithData);
    ObserveLifecycle();
    StartTimers();
    os_log(gLumaLog, "LumaFix models: vision=%d depth=%d aestheticFusion=%d faces=%d asyncLive=%d depthHook=%d",
           LMVisionBundled(), LMDepthBundled(), gOverallScore != NULL, gFaceQuality != NULL, gHandlerInitCG != NULL,
           gCIInitData != NULL);
    if (getenv("LUMAFIX_SELFTEST"))
        dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 2 * NSEC_PER_SEC),
                       dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^{ @autoreleasepool { SelfTest(); } });
}
